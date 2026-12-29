//! Batch scheduler: decides per pair between the exact integer kernels
//! (SIMD / GPU) and the literal float port, runs everything multithreaded
//! with blocking (never spinning) synchronisation and returns results in
//! input order.

use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, OnceLock};

use crate::align::{Aln, Op};
use crate::gpu::Gpu;
use crate::kernels::{self, IntParams, NeedleBorders, Query, WaterBorders};
use crate::matrix::{is_multiple, Matrix};
use crate::reference;
use crate::report::{self, Program, ReportCtx, ReportScratch};
use crate::seqio::{self, FastaReader, Seq, SeqType};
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
/// Release oversized per-thread trace allocations after outlier long batches.
const TRACE_KEEP_CAP: usize = 4 << 20;
/// Release oversized recycled formatting buffers after outlier windows.
const OUT_BUF_KEEP_CAP: usize = 8 << 20;

/// Reusable window of target sequences and their flat encoded matrix codes.
#[derive(Default)]
pub struct WindowBuf {
    pub seqs: Vec<Seq>,
    pub count: usize,
    pub code_arena: Vec<u8>,
    pub code_ranges: Vec<(usize, usize)>,
}

impl WindowBuf {
    pub fn clear(&mut self) {
        self.count = 0;
        self.code_arena.clear();
        self.code_ranges.clear();
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    pub fn codes_of(&self, k: usize) -> &[u8] {
        let (s, e) = self.code_ranges[k];
        &self.code_arena[s..e]
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fill_from_reader(
        &mut self,
        reader: &mut FastaReader,
        bpath: &str,
        btype: SeqType,
        mat: &Matrix,
        counter: &mut u32,
        max_seqs: usize,
        max_bytes: usize,
    ) -> Result<usize, String> {
        self.clear();
        let mut total_bytes = 0usize;
        while self.count < max_seqs && (self.count == 0 || total_bytes < max_bytes) {
            if self.count == self.seqs.len() {
                self.seqs.push(Seq { name: String::new(), seq: Vec::new() });
            }
            let slot = &mut self.seqs[self.count];
            if !reader.read_next_into(slot, counter)? {
                break;
            }
            seqio::check_type(slot, btype)
                .map_err(|e| format!("Error: {}\nError: Unable to read sequence '{}'", e, bpath))?;
            if slot.seq.is_empty() {
                return Err(format!("Error: Sequence '{}' is empty", slot.name));
            }
            let start = self.code_arena.len();
            self.code_arena.reserve(slot.seq.len());
            for &c in &slot.seq {
                self.code_arena.push(mat.code(c));
            }
            let end = self.code_arena.len();
            self.code_ranges.push((start, end));
            total_bytes += end - start;
            if slot.seq.capacity() > 262_144 && slot.seq.len() * 4 < slot.seq.capacity() {
                slot.seq.shrink_to_fit();
            }
            self.count += 1;
        }
        Ok(self.count)
    }
}

#[inline]
pub fn prof_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("EAF_PROFILE").is_some())
}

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

    /// Whether the device policy selects a GPU for an estimated cell count.
    pub fn has_gpu_for(&self, est_cells: u64) -> bool {
        self.gpu_for(est_cells).is_some()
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

        let units = self.build_units(&q, bs, &mut exact, &slow);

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
                            let need = q.codes.len() * bs[idx[0]].len() * l;
                            let _g = mem.acquire(need);
                            self.run_batch_cb(isa, wide, l, &q, bs, idx, &p, &mut scratch, |k, score, s1, s2, ops| {
                                local.push((k, Aln { score, start1: s1, start2: s2, ops: ops.to_vec() }));
                            });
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

    fn build_units(&self, q: &Query, bs: &[&[u8]], exact: &mut [usize], slow: &[usize]) -> Vec<Unit> {
        let lanes16 = if self.allow_i16 { self.isa.lanes16() } else { None };
        let p = match self.int {
            Some(p) => p,
            None => IntParams { scale: 1, go: 0, ge: 0, ego: 0, ege: 0, thr: 0 },
        };
        let range = if lanes16.is_some() { Some(Range16::new(q, &p, self.params.program)) } else { None };
        self.build_units_with_range(q, range.as_ref(), bs, exact, slow)
    }

    fn build_units_with_range(
        &self, q: &Query, range: Option<&Range16>, bs: &[&[u8]], exact: &mut [usize], slow: &[usize],
    ) -> Vec<Unit> {
        exact.sort_by(|&x, &y| bs[y].len().cmp(&bs[x].len()).then(x.cmp(&y)));
        let lanes = self.isa.lanes();
        let lanes16 = if self.allow_i16 { self.isa.lanes16() } else { None };
        let lena = q.codes.len();
        let mut units: Vec<Unit> = Vec::new();
        let mut i = 0;
        while i < exact.len() {
            let maxlenb = bs[exact[i]].len();
            if lena * maxlenb * lanes > MAX_BATCH_TRACE {
                units.push(Unit { isa: Isa::Scalar, wide: false, idx: vec![exact[i]] });
                i += 1;
                continue;
            }
            if let (Some(l16), Some(r)) = (lanes16, range) {
                let j = (i + l16).min(exact.len());
                if j - i > lanes && lena * maxlenb * l16 <= MAX_BATCH_TRACE && r.fits(q, bs, &exact[i..j]) {
                    units.push(Unit { isa: self.isa, wide: true, idx: exact[i..j].to_vec() });
                    i = j;
                    continue;
                }
            }
            let j = (i + lanes).min(exact.len());
            units.push(Unit { isa: self.isa, wide: false, idx: exact[i..j].to_vec() });
            i = j;
        }
        for &k in slow {
            units.push(Unit { isa: Isa::Scalar, wide: false, idx: vec![usize::MAX, k] });
        }
        units
    }

    /// Streaming ordered CPU pipeline: fuses align + traceback + formatting in a
    /// persistent worker pool per window and overlaps ordered writes on a bounded
    /// background writer thread (`sync_channel(2)`).
    #[allow(clippy::too_many_arguments)]
    pub fn stream_format_cpu<F>(
        &self,
        a: &Seq,
        acodes: &[u8],
        ctx: &ReportCtx,
        header: &str,
        mut out: Box<dyn Write + Send>,
        first_window: WindowBuf,
        mut fill_next: F,
    ) -> Result<(), String>
    where
        F: FnMut(&mut WindowBuf) -> Result<usize, String>,
    {
        let p = match self.int {
            Some(p) => p,
            None => IntParams { scale: 1, go: 0, ge: 0, ego: 0, ege: 0, thr: 0 },
        };
        let s = p.scale;
        let mat = self.matrix;
        let q = Query::new(acodes, &|x, y| (mat.score_codes(x, y) * s as f32) as i32, mat.size);
        let range = if self.allow_i16 && self.isa.lanes16().is_some() {
            Some(Range16::new(&q, &p, self.params.program))
        } else {
            None
        };
        let nthreads = self.threads.max(1);
        let mem = MemGate::new(self.mem_budget);
        let prof_on = prof_enabled();

        #[derive(Clone, Copy)]
        struct Span {
            wid: usize,
            off: usize,
            len: usize,
        }
        enum WriteMsg {
            Batch { bufs: Vec<Vec<u8>>, spans: Vec<Span> },
            Finish,
        }
        struct WorkerOut {
            bytes: Vec<u8>,
            spans: Vec<(usize, usize, usize)>,
        }
        struct WindowJob {
            window: WindowBuf,
            units: Vec<Unit>,
            next_unit: AtomicUsize,
            outs: Vec<Mutex<WorkerOut>>,
        }
        struct PoolShared {
            epoch: u64,
            job: Option<Arc<WindowJob>>,
            active: usize,
            shutdown: bool,
        }

        let (write_tx, write_rx) = mpsc::sync_channel::<WriteMsg>(2);
        let (recycle_tx, recycle_rx) = mpsc::channel::<Vec<Vec<u8>>>();
        for _ in 0..3 {
            let _ = recycle_tx.send((0..nthreads).map(|_| Vec::new()).collect());
        }

        let pool_mu = Mutex::new(PoolShared { epoch: 0, job: None, active: 0, shutdown: false });
        let cv_work = Condvar::new();
        let cv_done = Condvar::new();

        let run_worker_on_job = |job: &WindowJob, tid: usize, scratch: &mut BatchScratch, rsc: &mut ReportScratch| {
            let w = &job.window;
            let mut brefs: Vec<&[u8]> = Vec::with_capacity(w.len());
            for k in 0..w.len() {
                brefs.push(w.codes_of(k));
            }
            let mut wout = job.outs[tid].lock().unwrap();
            let lena = q.codes.len();
            loop {
                let u = job.next_unit.fetch_add(1, Ordering::Relaxed);
                if u >= job.units.len() {
                    break;
                }
                let Unit { isa, wide, ref idx } = job.units[u];
                if idx[0] == usize::MAX {
                    let k = idx[1];
                    let t0 = if prof_on { Some(std::time::Instant::now()) } else { None };
                    let aln = self.reference_one(acodes, brefs[k]);
                    let t1 = if prof_on {
                        let now = std::time::Instant::now();
                        prof_add(0, (now - t0.unwrap()).as_nanos() as u64);
                        Some(now)
                    } else {
                        None
                    };
                    let start = wout.bytes.len();
                    report::write_alignment_parts_into(
                        &mut wout.bytes, ctx, &a.name, &w.seqs[k].name, &a.seq, &w.seqs[k].seq,
                        aln.score, aln.start1, aln.start2, &aln.ops, rsc,
                    );
                    if let Some(t1) = t1 {
                        prof_add(3, t1.elapsed().as_nanos() as u64);
                    }
                    let len = wout.bytes.len() - start;
                    wout.spans.push((k, start, len));
                } else {
                    let l = if wide {
                        isa.lanes16().unwrap()
                    } else if idx.len() == 1 && isa == Isa::Scalar {
                        1
                    } else {
                        isa.lanes()
                    };
                    let need = lena * brefs[idx[0]].len() * l;
                    let _g = mem.acquire(need);
                    self.run_batch_cb(isa, wide, l, &q, &brefs, idx, &p, scratch, |k, score, s1, s2, ops| {
                        let tf = if prof_on { Some(std::time::Instant::now()) } else { None };
                        let start = wout.bytes.len();
                        report::write_alignment_parts_into(
                            &mut wout.bytes, ctx, &a.name, &w.seqs[k].name, &a.seq, &w.seqs[k].seq,
                            score, s1, s2, ops, rsc,
                        );
                        if let Some(tf) = tf {
                            prof_add(3, tf.elapsed().as_nanos() as u64);
                        }
                        let len = wout.bytes.len() - start;
                        wout.spans.push((k, start, len));
                    });
                }
            }
        };

        std::thread::scope(|sc| {
            let writer = sc.spawn(move || -> Result<(), String> {
                let werr = |e: std::io::Error| format!("Error: write failed: {}", e);
                let mut wrote_header = false;
                while let Ok(msg) = write_rx.recv() {
                    match msg {
                        WriteMsg::Batch { mut bufs, spans } => {
                            if !wrote_header && !spans.is_empty() {
                                out.write_all(header.as_bytes()).map_err(werr)?;
                                wrote_header = true;
                            }
                            for sp in &spans {
                                let b = &bufs[sp.wid];
                                out.write_all(&b[sp.off..sp.off + sp.len]).map_err(werr)?;
                            }
                            for b in &mut bufs {
                                b.clear();
                                if b.capacity() > OUT_BUF_KEEP_CAP {
                                    *b = Vec::new();
                                }
                            }
                            let _ = recycle_tx.send(bufs);
                        }
                        WriteMsg::Finish => {
                            out.write_all(report::global_tail().as_bytes()).map_err(werr)?;
                            out.flush().map_err(werr)?;
                            return Ok(());
                        }
                    }
                }
                Ok(())
            });

            for tid in 1..nthreads {
                let pool_mu = &pool_mu;
                let cv_work = &cv_work;
                let cv_done = &cv_done;
                let run_worker = &run_worker_on_job;
                sc.spawn(move || {
                    let mut scratch = BatchScratch::default();
                    let mut rsc = ReportScratch::default();
                    let mut my_epoch = 0u64;
                    loop {
                        let job = {
                            let mut st = pool_mu.lock().unwrap();
                            while st.epoch == my_epoch && !st.shutdown {
                                st = cv_work.wait(st).unwrap();
                            }
                            if st.shutdown {
                                break;
                            }
                            my_epoch = st.epoch;
                            Arc::clone(st.job.as_ref().unwrap())
                        };
                        run_worker(&job, tid, &mut scratch, &mut rsc);
                        drop(job);
                        let mut st = pool_mu.lock().unwrap();
                        st.active -= 1;
                        if st.active == 0 {
                            cv_done.notify_one();
                        }
                    }
                });
            }

            let mut main_scratch = BatchScratch::default();
            let mut main_rsc = ReportScratch::default();
            let mut exact = Vec::new();
            let mut slow = Vec::new();
            let mut win = first_window;
            let mut stream_err: Option<String> = None;

            loop {
                if win.is_empty() {
                    break;
                }
                let t_win = if prof_on { Some(std::time::Instant::now()) } else { None };
                let n = win.len();
                exact.clear();
                slow.clear();
                let mut brefs: Vec<&[u8]> = Vec::with_capacity(n);
                for k in 0..n {
                    let bc = win.codes_of(k);
                    brefs.push(bc);
                    if self.exact_ok(acodes.len(), bc.len()) {
                        exact.push(k);
                    } else {
                        slow.push(k);
                    }
                }
                let units = self.build_units_with_range(&q, range.as_ref(), &brefs, &mut exact, &slow);
                drop(brefs);

                let bufs = match recycle_rx.recv() {
                    Ok(b) => b,
                    Err(_) => break,
                };
                let outs: Vec<Mutex<WorkerOut>> = bufs
                    .into_iter()
                    .map(|bytes| Mutex::new(WorkerOut { bytes, spans: Vec::with_capacity(n / nthreads + 16) }))
                    .collect();

                let job = Arc::new(WindowJob {
                    window: win,
                    units,
                    next_unit: AtomicUsize::new(0),
                    outs,
                });

                if nthreads > 1 {
                    let mut st = pool_mu.lock().unwrap();
                    st.job = Some(Arc::clone(&job));
                    st.active = nthreads - 1;
                    st.epoch += 1;
                    cv_work.notify_all();
                }

                run_worker_on_job(&job, 0, &mut main_scratch, &mut main_rsc);

                if nthreads > 1 {
                    let mut st = pool_mu.lock().unwrap();
                    while st.active > 0 {
                        st = cv_done.wait(st).unwrap();
                    }
                    st.job = None;
                }

                let job = Arc::try_unwrap(job).ok().expect("all workers released window job");
                win = job.window;

                let mut out_bufs = Vec::with_capacity(nthreads);
                let mut ordered: Vec<Span> = vec![Span { wid: 0, off: 0, len: 0 }; n];
                for (wid, m) in job.outs.into_iter().enumerate() {
                    let wo = m.into_inner().unwrap();
                    for (k, off, len) in wo.spans {
                        ordered[k] = Span { wid, off, len };
                    }
                    out_bufs.push(wo.bytes);
                }

                if let Some(t_win) = t_win {
                    prof_add(2, t_win.elapsed().as_nanos() as u64);
                }

                if write_tx.send(WriteMsg::Batch { bufs: out_bufs, spans: ordered }).is_err() {
                    break;
                }

                match fill_next(&mut win) {
                    Ok(0) => break,
                    Ok(_) => {}
                    Err(e) => {
                        stream_err = Some(e);
                        break;
                    }
                }
            }

            {
                let mut st = pool_mu.lock().unwrap();
                st.shutdown = true;
                cv_work.notify_all();
            }

            if stream_err.is_none() {
                let _ = write_tx.send(WriteMsg::Finish);
            }
            drop(write_tx);

            let write_res = writer.join().expect("writer thread panicked");
            if let Some(e) = stream_err {
                Err(e)
            } else {
                write_res
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_batch_cb<F>(
        &self, isa: Isa, wide: bool, lanes: usize, q: &Query, bs: &[&[u8]], idx: &[usize],
        p: &IntParams, sc: &mut BatchScratch, mut on_aln: F,
    ) where
        F: FnMut(usize, f32, usize, usize, &[Op]),
    {
        // Pad partial batches with the shortest real sequence in the batch (not a
        // dummy length-1 slice) so `x_mid = min(lenb) - 1` keeps tail batches in
        // the fast interior SIMD loop without violating `Range16`.
        let pad: &[u8] = bs[idx[idx.len() - 1]];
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
        let prof_on = prof_enabled();
        let t0 = if prof_on { Some(std::time::Instant::now()) } else { None };
        if wide {
            if !sc.prof.is_empty() {
                sc.prof = Vec::new();
            }
            kernels::build_profile16_into(q, &lane_b, lanes, maxlenb, &mut sc.prof16);
        } else {
            if !sc.prof16.is_empty() {
                sc.prof16 = Vec::new();
            }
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
                if let Some(t0) = t0 {
                    prof_add(0, t0.elapsed().as_nanos() as u64);
                }
                for (l, &k) in idx.iter().enumerate() {
                    let t_tb = if prof_on { Some(std::time::Instant::now()) } else { None };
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
                    kernels::needle_traceback_into(trace, lanes, l, maxlenb, lena, lb, &mut sc.ops);
                    if let Some(t_tb) = t_tb {
                        prof_add(1, t_tb.elapsed().as_nanos() as u64);
                    }
                    let score = kernels::needle_score(f) as f32 / p.scale as f32;
                    on_aln(k, score, 0, 0, &sc.ops);
                }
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
                if let Some(t0) = t0 {
                    prof_add(0, t0.elapsed().as_nanos() as u64);
                }
                for (l, &k) in idx.iter().enumerate() {
                    let t_tb = if prof_on { Some(std::time::Instant::now()) } else { None };
                    let (s1, s2) = kernels::water_traceback_into(trace, lanes, l, maxlenb, lena, &sc.wb, p, &mut sc.ops);
                    if let Some(t_tb) = t_tb {
                        prof_add(1, t_tb.elapsed().as_nanos() as u64);
                    }
                    let ret_l = sc.ret[l];
                    let score = if ret_l == kernels::NEG_INF { -f32::MAX } else { ret_l as f32 / p.scale as f32 };
                    on_aln(k, score, s1, s2, &sc.ops);
                }
            }
        }
        if sc.trace.capacity() > TRACE_KEEP_CAP {
            sc.trace = Vec::new();
        }
    }
}

#[derive(Default)]
struct BatchScratch {
    prof: Vec<i32>,
    prof16: Vec<i16>,
    trace: Vec<u8>,
    ops: Vec<Op>,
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
