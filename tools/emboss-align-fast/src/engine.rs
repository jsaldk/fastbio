//! Batch scheduler: decides per pair between the exact integer kernels
//! (SIMD / GPU) and the literal float port, runs everything multithreaded
//! with blocking (never spinning) synchronisation and returns results in
//! input order.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

use crate::align::Aln;
use crate::gpu::Gpu;
use crate::kernels::{self, IntParams, NeedleBorders, Query, WaterBorders};
use crate::matrix::{is_multiple, Matrix};
use crate::reference;
use crate::report::Program;
use crate::simd::{self, Isa};

#[derive(Clone, Copy, Debug)]
pub struct AlignParams {
    pub program: Program,
    /// already passed through ajRoundFloat(x, 8)
    pub gapopen: f32,
    pub gapextend: f32,
    pub endopen: f32,
    pub endextend: f32,
    pub endweight: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Auto,
    Cuda,
    Cpu,
}

pub struct Engine<'m> {
    pub matrix: &'m Matrix,
    pub params: AlignParams,
    pub int: Option<IntParams>,
    pub isa: Isa,
    pub threads: usize,
    pub device: Device,
    /// opened eagerly for Device::Cuda, lazily (first big batch) for Auto
    gpu: OnceLock<Option<Gpu>>,
    pub gpu_min_cells: u64,
    pub mem_budget: usize,
    /// use the 16-bit SIMD kernels for batches proven to fit (EAF_NO_I16=1 disables)
    pub allow_i16: bool,
}

/// Exact replay in i32 is valid while every intermediate value stays far
/// below 2^24 (float mantissa) in scaled units.
const EXACT_LIMIT: i64 = 1 << 24;
/// Above this much trace per batch we fall back to single-lane batches.
const MAX_BATCH_TRACE: usize = 256 << 20;

impl<'m> Engine<'m> {
    pub fn new(matrix: &'m Matrix, params: AlignParams, threads: usize, device: Device) -> Result<Engine<'m>, String> {
        let int = int_params(matrix, &params);
        let isa = Isa::detect();
        let gpu = OnceLock::new();
        if device == Device::Cuda {
            let g = Gpu::open().map_err(|e| format!("--device cuda: {}", e))?;
            let _ = gpu.set(Some(g));
        }
        // Auto mode: the GPU (plus ~0.3 s CUDA start-up) only pays off once the
        // batch is worth about a second of work for every CPU thread.
        let gpu_min_cells = std::env::var("EAF_GPU_MIN_CELLS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(threads.max(1) as u64 * 1_000_000_000);
        let mem_budget = std::env::var("EAF_MEM_BUDGET_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|mb| mb << 20)
            .unwrap_or(8usize << 30);
        let allow_i16 = std::env::var("EAF_NO_I16").map(|v| v.is_empty() || v == "0").unwrap_or(true);
        Ok(Engine { matrix, params, int, isa, threads: threads.max(1), device, gpu, gpu_min_cells, mem_budget, allow_i16 })
    }

    /// GPU for a batch of `cells` exact DP cells, if the device policy wants one.
    /// Auto only pays the CUDA start-up cost (~0.2-0.5 s) for big batches.
    fn gpu_for(&self, cells: u64) -> Option<&Gpu> {
        match self.device {
            Device::Cpu => None,
            Device::Cuda => self.gpu.get().and_then(|g| g.as_ref()),
            Device::Auto => {
                if cells < self.gpu_min_cells {
                    return None;
                }
                self.gpu.get_or_init(|| Gpu::open().ok()).as_ref()
            }
        }
    }

    pub fn gpu_describe(&self) -> Option<String> {
        self.gpu.get().and_then(|g| g.as_ref()).map(|g| g.describe())
    }

    fn sub_f(&self) -> impl Fn(u8, u8) -> f32 + '_ {
        move |a, b| self.matrix.score_codes(a, b)
    }

    fn exact_ok(&self, lena: usize, lenb: usize) -> bool {
        match self.int {
            None => false,
            Some(p) => {
                let per = (self.matrix.max_abs() as f64 * p.scale as f64) as i64
                    + (p.go + p.ge + p.ego + p.ege) as i64
                    + 1;
                (lena as i64 + lenb as i64 + 4) * per < EXACT_LIMIT
            }
        }
    }

    pub fn reference_one(&self, a: &[u8], b: &[u8]) -> Aln {
        let p = &self.params;
        let sub = self.sub_f();
        match p.program {
            Program::Needle => {
                reference::needle(a, b, &sub, p.gapopen, p.gapextend, p.endopen, p.endextend, p.endweight)
            }
            Program::Water => reference::water(a, b, &sub, p.gapopen, p.gapextend),
        }
    }

    /// Aligns `a` against every sequence in `bs` (matrix codes). Results are
    /// in input order.
    pub fn align_many(&self, a: &[u8], bs: &[&[u8]]) -> Vec<Aln> {
        let n = bs.len();
        let mut results: Vec<Option<Aln>> = vec![None; n];
        let mut exact: Vec<usize> = Vec::new();
        let mut slow: Vec<usize> = Vec::new();
        for (i, b) in bs.iter().enumerate() {
            if self.exact_ok(a.len(), b.len()) {
                exact.push(i);
            } else {
                slow.push(i);
            }
        }
        let p = match self.int {
            Some(p) => p,
            None => IntParams { scale: 1, go: 0, ge: 0, ego: 0, ege: 0, thr: 0 },
        };
        let s = p.scale;
        let mat = self.matrix;
        let q = Query::new(a, &|x, y| (mat.score_codes(x, y) * s as f32) as i32, mat.size);

        // GPU takes the exact pairs when the device policy says so.
        let cells: u64 = exact.iter().map(|&k| (a.len() * bs[k].len()) as u64).sum();
        if let (Some(gpu), false) = (self.gpu_for(cells), exact.is_empty()) {
            let t0 = std::time::Instant::now();
            match gpu.align(self.params.program, &q, bs, &exact, &p) {
                Ok(alns) => {
                    for (k, aln) in exact.iter().zip(alns) {
                        results[*k] = Some(aln);
                    }
                    exact.clear();
                    prof_add(0, t0.elapsed().as_nanos() as u64);
                }
                Err(e) if self.device == Device::Cuda => {
                    eprintln!("emboss-align-fast: CUDA backend failed: {}", e);
                    std::process::exit(1);
                }
                Err(e) => {
                    eprintln!("emboss-align-fast: CUDA backend failed ({}); continuing on CPU", e);
                }
            }
        }

        // Build CPU work units: lane batches of similar length; 16-bit lanes
        // (twice the pairs per vector) when the batch provably fits.
        exact.sort_by(|&x, &y| bs[y].len().cmp(&bs[x].len()).then(x.cmp(&y)));
        let lanes = self.isa.lanes();
        let lanes16 = if self.allow_i16 { self.isa.lanes16() } else { None };
        let lena = a.len();
        let range = if lanes16.is_some() { Some(Range16::new(&q, &p, self.params.program)) } else { None };
        let mut units: Vec<Unit> = Vec::new();
        let mut i = 0;
        while i < exact.len() {
            let maxlenb = bs[exact[i]].len();
            if lena * maxlenb * lanes > MAX_BATCH_TRACE {
                units.push(Unit { isa: Isa::Scalar, wide: false, idx: vec![exact[i]] });
                i += 1;
                continue;
            }
            if let (Some(l16), Some(r)) = (lanes16, &range) {
                let j = (i + l16).min(exact.len());
                if j - i > lanes && lena * maxlenb * l16 <= MAX_BATCH_TRACE && r.fits(&q, bs, &exact[i..j]) {
                    units.push(Unit { isa: self.isa, wide: true, idx: exact[i..j].to_vec() });
                    i = j;
                    continue;
                }
            }
            let j = (i + lanes).min(exact.len());
            units.push(Unit { isa: self.isa, wide: false, idx: exact[i..j].to_vec() });
            i = j;
        }
        for &k in &slow {
            units.push(Unit { isa: Isa::Scalar, wide: false, idx: vec![usize::MAX, k] });
        }

        let next = AtomicUsize::new(0);
        let out: Mutex<Vec<(usize, Aln)>> = Mutex::new(Vec::with_capacity(n));
        let mem = MemGate::new(self.mem_budget);
        let nthreads = self.threads.min(units.len()).max(1);
        std::thread::scope(|sc| {
            for _ in 0..nthreads {
                sc.spawn(|| {
                    let mut scratch = BatchScratch::default();
                    let mut local: Vec<(usize, Aln)> = Vec::new();
                    loop {
                        let u = next.fetch_add(1, Ordering::Relaxed);
                        if u >= units.len() {
                            break;
                        }
                        let Unit { isa, wide, ref idx } = units[u];
                        local.clear();
                        if idx[0] == usize::MAX {
                            let k = idx[1];
                            local.push((k, self.reference_one(a, bs[k])));
                        } else {
                            let l = if wide {
                                isa.lanes16().unwrap()
                            } else if idx.len() == 1 && isa == Isa::Scalar {
                                1
                            } else {
                                isa.lanes()
                            };
                            let need = lena * bs[idx[0]].len() * l;
                            let _g = mem.acquire(need);
                            self.run_batch(isa, wide, l, &q, bs, idx, &p, &mut scratch, &mut local);
                        }
                        out.lock().unwrap().extend(local.drain(..));
                    }
                });
            }
        });
        for (k, aln) in out.into_inner().unwrap() {
            results[k] = Some(aln);
        }
        results.into_iter().map(|r| r.expect("missing result")).collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn run_batch(
        &self, isa: Isa, wide: bool, lanes: usize, q: &Query, bs: &[&[u8]], idx: &[usize],
        p: &IntParams, sc: &mut BatchScratch, out: &mut Vec<(usize, Aln)>,
    ) {
        let pad: &[u8] = &[0u8];
        let mut lane_b: Vec<&[u8]> = Vec::with_capacity(lanes);
        for &k in idx {
            lane_b.push(bs[k]);
        }
        while lane_b.len() < lanes {
            lane_b.push(pad);
        }
        let maxlenb = lane_b.iter().map(|b| b.len()).max().unwrap();
        sc.lenb.clear();
        for b in &lane_b {
            sc.lenb.push(b.len() as i32);
        }
        let t0 = std::time::Instant::now();
        if wide {
            kernels::build_profile16_into(q, &lane_b, lanes, maxlenb, &mut sc.prof16);
        } else {
            kernels::build_profile_into(q, &lane_b, lanes, maxlenb, &mut sc.prof);
        }
        let lena = q.codes.len();
        let tlen = lena * maxlenb * lanes;
        // Every interior cell (y >= 1, x >= 1) is overwritten unconditionally;
        // needle_borders explicitly writes row 0 and col 0.
        if sc.trace.len() < tlen {
            sc.trace.resize(tlen, 0);
        }
        let trace = &mut sc.trace[..tlen];
        match self.params.program {
            Program::Needle => {
                kernels::needle_borders_into(q, &lane_b, lanes, maxlenb, p, trace, &mut sc.nb, &mut sc.border_i32);
                if wide {
                    simd::needle_inner16_into(
                        isa, q, &sc.prof16, &sc.lenb, maxlenb, &sc.nb, p, trace,
                        &mut sc.fin, &mut sc.col0_16, &mut sc.row0_16, &mut sc.dp_work,
                    );
                } else if isa == Isa::Scalar {
                    let v = kernels::needle_inner_scalar(q, &sc.prof, &sc.lenb, lanes, maxlenb, &sc.nb, p, trace);
                    sc.fin.clear();
                    for row in v {
                        sc.fin.extend_from_slice(&row);
                    }
                } else {
                    simd::needle_inner_into(
                        isa, q, &sc.prof, &sc.lenb, maxlenb, &sc.nb, p, trace,
                        &mut sc.fin, &mut sc.dp_work,
                    );
                }
                let t1 = std::time::Instant::now();
                prof_add(0, (t1 - t0).as_nanos() as u64);
                for (l, &k) in idx.iter().enumerate() {
                    let lb = bs[k].len();
                    let f = if lena == 1 {
                        let x = lb - 1;
                        [sc.nb.row0[(x * 3) * lanes + l], sc.nb.row0[(x * 3 + 1) * lanes + l], sc.nb.row0[(x * 3 + 2) * lanes + l]]
                    } else if lb == 1 {
                        let y = lena - 1;
                        [sc.nb.col0[(y * 3) * lanes + l], sc.nb.col0[(y * 3 + 1) * lanes + l], sc.nb.col0[(y * 3 + 2) * lanes + l]]
                    } else {
                        [sc.fin[l * 3], sc.fin[l * 3 + 1], sc.fin[l * 3 + 2]]
                    };
                    let ops = kernels::needle_traceback(trace, lanes, l, maxlenb, lena, lb);
                    out.push((k, kernels::finish_needle(kernels::needle_score(f), p, ops)));
                }
                prof_add(1, t1.elapsed().as_nanos() as u64);
            }
            Program::Water => {
                kernels::water_borders_into(q, &lane_b, lanes, maxlenb, p, &mut sc.wb, &mut sc.border_i32, &mut sc.border_u8);
                if wide {
                    simd::water_inner16_into(
                        isa, q, &sc.prof16, &sc.lenb, maxlenb, &mut sc.wb, p, trace,
                        &mut sc.ret, &mut sc.row_h16, &mut sc.col_h16, &mut sc.maxa0_16, &mut sc.dp_work,
                    );
                } else if isa == Isa::Scalar {
                    let v = kernels::water_inner_scalar(q, &sc.prof, &sc.lenb, lanes, maxlenb, &mut sc.wb, p, trace);
                    sc.ret.clear();
                    sc.ret.extend_from_slice(&v);
                } else {
                    simd::water_inner_into(
                        isa, q, &sc.prof, &sc.lenb, maxlenb, &mut sc.wb, p, trace,
                        &mut sc.ret, &mut sc.dp_work,
                    );
                }
                let t1 = std::time::Instant::now();
                prof_add(0, (t1 - t0).as_nanos() as u64);
                for (l, &k) in idx.iter().enumerate() {
                    let (s1, s2, ops) = kernels::water_traceback(trace, lanes, l, maxlenb, lena, &sc.wb, p);
                    out.push((k, kernels::finish_water(sc.ret[l], p, s1, s2, ops)));
                }
                prof_add(1, t1.elapsed().as_nanos() as u64);
            }
        }
    }
}

#[derive(Default)]
struct BatchScratch {
    prof: Vec<i32>,
    prof16: Vec<i16>,
    trace: Vec<u8>,
    lenb: Vec<i32>,
    nb: NeedleBorders,
    wb: WaterBorders,
    col0_16: Vec<i16>,
    row0_16: Vec<i16>,
    row_h16: Vec<i16>,
    col_h16: Vec<i16>,
    maxa0_16: Vec<i16>,
    dp_work: Vec<u8>,
    fin: Vec<i32>,
    ret: Vec<i32>,
    border_i32: Vec<i32>,
    border_u8: Vec<u8>,
}

struct Unit {
    isa: Isa,
    /// 16-bit lanes
    wide: bool,
    /// pair indices, or [usize::MAX, k] for the literal float port
    idx: Vec<usize>,
}

/// Proof that a batch fits the 16-bit kernels (all in scaled units).
///
/// Upper bound: every M/IX/IY/H value is at most the best ungapped sum,
/// U = min(sum over a of the row maximum, sum over b of the column maximum)
/// (gap penalties are >= 0). Lower bounds: needle values are bounded by the
/// all-gap paths from the borders, LB = go + ego + |go - ego| +
/// (lena + lenb) * max(ge, ege) + |smin|; water clamps H at 0, so E >= -go
/// and F >= -go - ge. The kernels also form differences such as IX' - IX and
/// subtract one more penalty, hence the extra slack terms.
struct Range16 {
    needle: bool,
    lena: usize,
    /// sum over a of max(0, row maximum)
    qsum: i64,
    /// per matrix code: max(0, max over the rows of a)
    colmax: Vec<i64>,
    smin: i64,
    go: i64,
    ge: i64,
    ego: i64,
    ege: i64,
}

const I16_LIMIT: i64 = 32000;

impl Range16 {
    fn new(q: &Query, p: &IntParams, program: Program) -> Range16 {
        let rowmax: Vec<i64> = q.rows.iter().map(|r| r.iter().copied().max().unwrap_or(0).max(0) as i64).collect();
        let qsum = q.arow.iter().map(|&r| rowmax[r as usize]).sum();
        let colmax = (0..q.msize).map(|c| q.rows.iter().map(|r| r[c] as i64).max().unwrap_or(0).max(0)).collect();
        let smin = q.rows.iter().flat_map(|r| r.iter().copied()).min().unwrap_or(0).min(0) as i64;
        Range16 {
            needle: program == Program::Needle,
            lena: q.codes.len(),
            qsum,
            colmax,
            smin,
            go: p.go as i64,
            ge: p.ge as i64,
            ego: p.ego as i64,
            ege: p.ege as i64,
        }
    }

    fn fits(&self, _q: &Query, bs: &[&[u8]], idx: &[usize]) -> bool {
        let maxlenb = idx.iter().map(|&k| bs[k].len()).max().unwrap_or(0);
        if self.lena >= I16_LIMIT as usize || maxlenb >= I16_LIMIT as usize {
            return false;
        }
        let mut u = 0i64;
        for &k in idx {
            let bsum: i64 = bs[k].iter().map(|&c| self.colmax[c as usize]).sum();
            u = u.max(bsum.min(self.qsum));
        }
        let need = if self.needle {
            let lb = self.go
                + self.ego
                + (self.go - self.ego).abs()
                + (self.lena + maxlenb) as i64 * self.ge.max(self.ege)
                + self.smin.abs();
            u + lb + self.go.max(self.ego) + self.ge.max(self.ege) + 64
        } else {
            u + self.go + self.ge + self.smin.abs() + 64
        };
        need < I16_LIMIT
    }
}

pub static PROF: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];
pub fn prof_add(i: usize, ns: u64) {
    PROF[i].fetch_add(ns, Ordering::Relaxed);
}

pub fn int_params(matrix: &Matrix, p: &AlignParams) -> Option<IntParams> {
    let msc = matrix.dyadic_scale()?;
    let (ego, ege) = match (p.program, p.endweight) {
        (Program::Needle, true) => (p.endopen, p.endextend),
        _ => (0.0, 0.0),
    };
    let mut s = msc;
    while s <= 64 {
        if [p.gapopen, p.gapextend, ego, ege].iter().all(|&v| is_multiple(v as f64, s)) {
            let sc = |v: f32| (v as f64 * s as f64) as i32;
            return Some(IntParams {
                scale: s as i32,
                go: sc(p.gapopen),
                ge: sc(p.gapextend),
                ego: sc(ego),
                ege: sc(ege),
                thr: 32 * s as i32,
            });
        }
        s *= 2;
    }
    None
}

/// Byte budget gate: blocks (no spinning) until the requested trace memory
/// fits; a single oversized request is always admitted when idle.
struct MemGate {
    used: Mutex<usize>,
    cv: Condvar,
    budget: usize,
}

struct MemGuard<'a> {
    gate: &'a MemGate,
    n: usize,
}

impl MemGate {
    fn new(budget: usize) -> MemGate {
        MemGate { used: Mutex::new(0), cv: Condvar::new(), budget }
    }
    fn acquire(&self, n: usize) -> MemGuard<'_> {
        let mut u = self.used.lock().unwrap();
        while *u > 0 && *u + n > self.budget {
            u = self.cv.wait(u).unwrap();
        }
        *u += n;
        MemGuard { gate: self, n }
    }
}

impl Drop for MemGuard<'_> {
    fn drop(&mut self) {
        let mut u = self.gate.used.lock().unwrap();
        *u -= self.n;
        self.gate.cv.notify_all();
    }
}
