//! CUDA backend, loaded at run time with `dlopen` (the binary itself never
//! links CUDA). `libdssp_fast_cuda.so` (CUDA 13) is tried first, then
//! `libdssp_fast_cuda_cu12.so` (CUDA 12, older drivers). Any failure to load
//! or initialise means "no GPU" and the CPU path runs instead.
//!
//! The GPU computes the two hot loops of every structure -- the H-bond
//! energies of all C-alpha neighbour pairs and the free-dot count of every
//! atom -- for batches of structures at once; parsing, sheets, helices and
//! output stay on CPU worker threads, which run concurrently with the GPU.
//! Results are bit-identical to the CPU path (see cuda/dssp_cuda.cu).

use crate::dssp::{Assignment, HBond};
use crate::grid::Grid;
use crate::driver::{self, prof, BatchReport, Device, Opts};
use crate::model::Protein;
use crate::simd::Kernel;
use crate::surface::{self, AtomSet, Prepared};
use crate::util::{DsspError, Result};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Mutex, OnceLock};

extern "C" {
    fn dlopen(file: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}
const RTLD_NOW: c_int = 2;

type InitFn = unsafe extern "C" fn(c_int, *const f64, *const f64, *const f64, *const f64, *mut c_char, c_int) -> *mut c_void;
type PeakFn = unsafe extern "C" fn(*mut c_void) -> usize;
type FreeFn = unsafe extern "C" fn(*mut c_void);
type HbondFn = unsafe extern "C" fn(
    *mut c_void,
    u64,
    *const f64,
    *const u8,
    *const u32,
    *const u32,
    c_int,
    *const HbStruct,
    u64,
    *const u32,
    u64,
    *const u32,
    *mut i32,
    *mut f64,
    *mut i32,
    *mut f64,
) -> c_int;
type AccFn = unsafe extern "C" fn(
    *mut c_void,
    u64,
    *const f64,
    *const f64,
    *const f64,
    *const u8,
    *const u32,
    *const u32,
    c_int,
    *const AccStruct,
    u64,
    *const u32,
    *mut u16,
) -> c_int;

#[repr(C)]
struct HbStruct {
    res_base: u64,
    cell_base: u64,
    item_base: u64,
    dims: [i32; 3],
    pad: i32,
}

#[repr(C)]
struct AccStruct {
    atom_base: u64,
    cell_base: u64,
    dims: [i32; 3],
    pad: i32,
}

pub struct Gpu {
    ctx: *mut c_void,
    peak: PeakFn,
    free: FreeFn,
    hbond: HbondFn,
    acc: AccFn,
    pub name: String,
    pub lib: String,
}
// The context is only ever used by one thread at a time (behind a Mutex).
unsafe impl Send for Gpu {}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe { (self.free)(self.ctx) }
    }
}

impl Gpu {
    pub fn peak_bytes(&self) -> usize {
        unsafe { (self.peak)(self.ctx) }
    }
}

const LIBS: [&str; 2] = ["libdssp_fast_cuda.so", "libdssp_fast_cuda_cu12.so"];

fn candidates() -> Vec<PathBuf> {
    if let Some(p) = std::env::var_os("DSSP_FAST_CUDA_LIB") {
        return vec![PathBuf::from(p)];
    }
    let mut dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        let exe = exe.canonicalize().unwrap_or(exe);
        if let Some(d) = exe.parent() {
            dirs.push(d.to_path_buf());
            dirs.push(d.join("../lib"));
            dirs.push(d.join("../lib/dssp-fast"));
        }
    }
    let mut v = Vec::new();
    for d in dirs {
        for l in LIBS {
            let p = d.join(l);
            if p.is_file() {
                v.push(p);
            }
        }
    }
    v
}

fn dots_tables() -> (Vec<f64>, Vec<f64>, [f64; 5], [f64; 5]) {
    let d = surface::dots();
    let n = surface::NDOTS;
    let mut exact = vec![0.0; 5 * 3 * n];
    let mut unit = vec![0.0; 3 * n];
    let mut k = 0;
    for slot in 0..surface::NDOTS_PAD {
        if (d.live[slot / 8] >> (slot % 8)) & 1 == 0 {
            continue;
        }
        for c in 0..5 {
            for ax in 0..3 {
                exact[(c * 3 + ax) * n + k] = d.scaled[(c * 3 + ax) * surface::NDOTS_PAD + slot];
            }
        }
        for ax in 0..3 {
            unit[ax * n + k] = d.scaled[ax * surface::NDOTS_PAD + slot] / d.radius[0];
        }
        k += 1;
    }
    assert_eq!(k, n);
    (exact, unit, d.radius, d.rr)
}

unsafe fn sym<T: Copy>(h: *mut c_void, name: &str) -> Option<T> {
    let c = CString::new(name).ok()?;
    let p = dlsym(h, c.as_ptr());
    if p.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy(&p))
    }
}

fn open(path: &Path) -> Option<Gpu> {
    let c = CString::new(path.as_os_str().as_encoded_bytes()).ok()?;
    unsafe {
        let h = dlopen(c.as_ptr(), RTLD_NOW);
        if h.is_null() {
            return None;
        }
        let f = (|| {
            let init: InitFn = sym(h, "dssp_cuda_init")?;
            let peak: PeakFn = sym(h, "dssp_cuda_peak")?;
            let free: FreeFn = sym(h, "dssp_cuda_free")?;
            let hbond: HbondFn = sym(h, "dssp_cuda_hbond")?;
            let acc: AccFn = sym(h, "dssp_cuda_acc")?;
            let dev: c_int = std::env::var("DSSP_FAST_CUDA_DEVICE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
            let (exact, unit, r1, rr) = dots_tables();
            let mut info = [0 as c_char; 256];
            let ctx = init(dev, exact.as_ptr(), unit.as_ptr(), r1.as_ptr(), rr.as_ptr(), info.as_mut_ptr(), info.len() as c_int);
            if ctx.is_null() {
                return None;
            }
            let name = CStr::from_ptr(info.as_ptr()).to_string_lossy().into_owned();
            let lib = path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            Some(Gpu { ctx, peak, free, hbond, acc, name, lib })
        })();
        if f.is_none() {
            dlclose(h);
        }
        // a loaded backend stays mapped for the life of the process
        f
    }
}

fn cuda_hidden() -> bool {
    matches!(std::env::var("CUDA_VISIBLE_DEVICES"), Ok(v) if v.trim().is_empty() || v.trim() == "-1")
}

/// The process-wide GPU backend, initialised on first use.
pub fn get() -> Option<&'static Mutex<Gpu>> {
    static G: OnceLock<Option<Mutex<Gpu>>> = OnceLock::new();
    G.get_or_init(|| {
        if cuda_hidden() {
            return None;
        }
        candidates().iter().find_map(|p| open(p)).map(Mutex::new)
    })
    .as_ref()
}

pub fn info() -> String {
    match get() {
        Some(g) => {
            let g = g.lock().unwrap();
            format!("cuda: {} [{}]", g.name, g.lib)
        }
        None if cuda_hidden() => "cuda: disabled (CUDA_VISIBLE_DEVICES is empty)".into(),
        None if candidates().is_empty() => "cuda: no backend library found next to the binary".into(),
        None => "cuda: no usable device or driver".into(),
    }
}

// ------------------------------------------------------------------ jobs

/// One structure between parsing and output.
pub struct Job {
    pub idx: usize,
    pub p: Protein,
    /// C-alpha grid (9 A cells) for the GPU neighbour search
    ca_grid: Grid,
    atoms: AtomSet,
    prep: Prepared,
    acceptor: Vec<[HBond; 2]>,
    donor: Vec<[HBond; 2]>,
    free: Vec<u32>,
    gpu_hb: bool,
    gpu_acc: bool,
}

impl Job {
    pub fn new(idx: usize, p: Protein) -> Job {
        let ca: Vec<crate::model::P3> = p.res.iter().map(|r| r.ca).collect();
        let ca_grid = Grid::new(&ca, 9.0);
        let atoms = surface::atom_set(&p);
        let prep = surface::prepare(&atoms);
        Job {
            idx,
            p,
            ca_grid,
            atoms,
            prep,
            acceptor: Vec::new(),
            donor: Vec::new(),
            free: Vec::new(),
            gpu_hb: false,
            gpu_acc: false,
        }
    }
    fn natoms(&self) -> usize {
        self.atoms.pos.len()
    }

    /// Complete the assignment; any part the GPU did not deliver is
    /// computed on the CPU here.
    pub fn finish(self, kern: Kernel) -> Result<(Protein, Assignment)> {
        let n = self.p.res.len();
        let mut a = Assignment::new(n);
        if self.gpu_hb {
            a.acceptor = self.acceptor;
            a.donor = self.donor;
        } else {
            let nb = crate::dssp::ca_neighbors(&self.p);
            crate::dssp::hbonds(&self.p, &nb, &mut a.acceptor, &mut a.donor, 0, n)?;
        }
        crate::dssp::beta_sheets(&self.p, &mut a);
        crate::dssp::alpha_helices(&self.p, &mut a);
        if self.gpu_acc {
            a.acc = (0..n).map(|r| surface::residue_acc(&self.atoms, &self.free, r)).collect();
        } else {
            a.acc = surface::accessibility_cpu(&self.p, 1, kern);
        }
        Ok((self.p, a))
    }
}

/// Run the H-bond and accessibility kernels for a batch of jobs. On a
/// backend error the jobs are left for the CPU and `Err` is returned.
fn run_jobs(g: &Gpu, jobs: &mut [Job]) -> Result<()> {
    let fail = |w: &str| DsspError(format!("cuda {w} kernel failed"));
    let t = std::time::Instant::now();
    // ---- H-bonds (C-alpha neighbour search on the GPU)
    let nres: usize = jobs.iter().map(|j| j.p.res.len()).sum();
    let mut geom = Vec::with_capacity(nres * 15);
    let mut pro = Vec::with_capacity(nres);
    let mut rcell = vec![0u32; nres];
    let mut rsid = Vec::with_capacity(nres);
    let mut hst = Vec::with_capacity(jobs.len());
    let mut cstart = Vec::new();
    let mut items = Vec::new();
    for (k, j) in jobs.iter().enumerate() {
        let base = geom.len() / 15;
        let g = &j.ca_grid;
        hst.push(HbStruct {
            res_base: base as u64,
            cell_base: cstart.len() as u64,
            item_base: items.len() as u64,
            dims: g.dims,
            pad: 0,
        });
        for r in &j.p.res {
            for v in [&r.n, &r.h, &r.c, &r.o, &r.ca] {
                geom.extend_from_slice(v);
            }
            pro.push((r.rtype == crate::model::PRO) as u8);
        }
        for c in 0..g.start.len() - 1 {
            for &it in &g.items[g.start[c] as usize..g.start[c + 1] as usize] {
                rcell[base + it as usize] = c as u32;
            }
        }
        rsid.extend(std::iter::repeat_n(k as u32, j.p.res.len()));
        cstart.extend_from_slice(&g.start);
        items.extend_from_slice(&g.items);
    }
    prof::add(8, t);
    let t = std::time::Instant::now();
    let mut ap = vec![0i32; 2 * nres];
    let mut dp = vec![0i32; 2 * nres];
    let mut ae = vec![0f64; 2 * nres];
    let mut de = vec![0f64; 2 * nres];
    let rc = unsafe {
        (g.hbond)(
            g.ctx,
            nres as u64,
            geom.as_ptr(),
            pro.as_ptr(),
            rcell.as_ptr(),
            rsid.as_ptr(),
            hst.len() as c_int,
            hst.as_ptr(),
            cstart.len() as u64,
            cstart.as_ptr(),
            items.len() as u64,
            items.as_ptr(),
            ap.as_mut_ptr(),
            ae.as_mut_ptr(),
            dp.as_mut_ptr(),
            de.as_mut_ptr(),
        )
    };
    prof::add(9, t);
    if rc < 0 {
        return Err(fail("hbond"));
    }
    // rc == 2: a NaN energy somewhere; the CPU reproduces the exact error
    if rc == 0 {
        let mut b = 0usize;
        for j in jobs.iter_mut() {
            let n = j.p.res.len();
            let hb = |p: i32, e: f64| HBond { partner: p, energy: e };
            j.acceptor = (0..n).map(|r| [hb(ap[2 * (b + r)], ae[2 * (b + r)]), hb(ap[2 * (b + r) + 1], ae[2 * (b + r) + 1])]).collect();
            j.donor = (0..n).map(|r| [hb(dp[2 * (b + r)], de[2 * (b + r)]), hb(dp[2 * (b + r) + 1], de[2 * (b + r) + 1])]).collect();
            j.gpu_hb = true;
            b += n;
        }
    }
    // ---- accessibility
    let t = std::time::Instant::now();
    let na: usize = jobs.iter().map(|j| j.natoms()).sum();
    let ncs: usize = jobs.iter().map(|j| j.prep.grid.start.len()).sum();
    let mut x = Vec::with_capacity(na);
    let mut y = Vec::with_capacity(na);
    let mut z = Vec::with_capacity(na);
    let mut cls = Vec::with_capacity(na);
    let mut cell = Vec::with_capacity(na);
    let mut sid = Vec::with_capacity(na);
    let mut cstart = Vec::with_capacity(ncs);
    let mut st = Vec::with_capacity(jobs.len());
    for (k, j) in jobs.iter().enumerate() {
        let p = &j.prep;
        st.push(AccStruct { atom_base: x.len() as u64, cell_base: cstart.len() as u64, dims: p.grid.dims, pad: 0 });
        x.extend_from_slice(&p.xs);
        y.extend_from_slice(&p.ys);
        z.extend_from_slice(&p.zs);
        cls.extend_from_slice(&p.class);
        let s = &p.grid.start;
        for c in 0..s.len() - 1 {
            for _ in s[c]..s[c + 1] {
                cell.push(c as u32);
            }
        }
        sid.extend(std::iter::repeat_n(k as u32, p.xs.len()));
        cstart.extend_from_slice(s);
    }
    prof::add(8, t);
    let t = std::time::Instant::now();
    let mut out = vec![0u16; na];
    let rc = unsafe {
        (g.acc)(
            g.ctx,
            na as u64,
            x.as_ptr(),
            y.as_ptr(),
            z.as_ptr(),
            cls.as_ptr(),
            cell.as_ptr(),
            sid.as_ptr(),
            st.len() as c_int,
            st.as_ptr(),
            cstart.len() as u64,
            cstart.as_ptr(),
            out.as_mut_ptr(),
        )
    };
    prof::add(10, t);
    if rc != 0 {
        return Err(fail("accessibility"));
    }
    let mut b = 0usize;
    for j in jobs.iter_mut() {
        let n = j.natoms();
        let cnt = &out[b..b + n];
        j.free = vec![0u32; n];
        for (s, &o) in j.prep.orig.iter().enumerate() {
            j.free[o as usize] = cnt[s] as u32;
        }
        j.gpu_acc = true;
        b += n;
    }
    Ok(())
}

fn auto_single_min_atoms() -> usize {
    std::env::var("DSSP_FAST_GPU_MIN_ATOMS").ok().and_then(|s| s.parse().ok()).unwrap_or(150_000)
}

/// `--device auto` batch policy: the GPU pays ~0.5 s of device start-up, so
/// it is used only when there is enough input per CPU thread to amortise it.
fn auto_batch_min_bytes_per_thread() -> u64 {
    std::env::var("DSSP_FAST_GPU_MIN_MB_PER_THREAD").ok().and_then(|s| s.parse::<u64>().ok()).unwrap_or(24) << 20
}

fn batch_atoms() -> usize {
    std::env::var("DSSP_FAST_GPU_BATCH_ATOMS").ok().and_then(|s| s.parse().ok()).unwrap_or(1_000_000)
}

fn warn_no_gpu(o: &Opts) {
    if o.device == Device::Cuda {
        eprintln!("dssp-fast: --device cuda requested but {}; using the CPU", info().trim_start_matches("cuda: "));
    }
}

/// Single structure on the GPU. `--device auto` uses the GPU only for very
/// large structures (the multi-threaded CPU path wins below that, since it
/// needs no device initialisation).
/// Returns the protein back (`Ok(Err(p))`) when the CPU should do the work.
pub fn compute_one(p: Protein, o: &Opts, kern: Kernel) -> Result<std::result::Result<(Protein, Assignment), Protein>> {
    let atoms: usize = p.res.iter().map(|r| 4 + r.side.len()).sum();
    if o.device == Device::Auto && atoms < auto_single_min_atoms() {
        return Ok(Err(p));
    }
    let Some(g) = get() else {
        warn_no_gpu(o);
        return Ok(Err(p));
    };
    let mut jobs = vec![Job::new(0, p)];
    if let Err(e) = run_jobs(&g.lock().unwrap(), &mut jobs) {
        eprintln!("dssp-fast: {}; continuing on the CPU", e.0);
    }
    // whatever the GPU did not deliver is computed on the CPU in finish()
    jobs.pop().unwrap().finish(kern).map(Ok)
}

/// Batch run: CPU workers parse and finish structures while one thread
/// feeds the GPU with batches of about `DSSP_FAST_GPU_BATCH_ATOMS` atoms.
pub fn run_batch(files: &[PathBuf], outdir: &Path, o: &Opts, kern: Kernel) -> Option<BatchReport> {
    let threads = o.threads.max(1).min(files.len().max(1));
    let mut order: Vec<(u64, usize)> =
        files.iter().enumerate().map(|(i, f)| (std::fs::metadata(f).map(|m| m.len()).unwrap_or(0), i)).collect();
    let total: u64 = order.iter().map(|x| x.0).sum();
    if o.device == Device::Auto && total < threads as u64 * auto_batch_min_bytes_per_thread() {
        return None;
    }
    if cuda_hidden() || candidates().is_empty() {
        warn_no_gpu(o);
        return None;
    }
    let date = crate::output::local_date();
    order.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let next = AtomicUsize::new(0);
    let okc = AtomicUsize::new(0);
    let failed = Mutex::new(Vec::new());
    let gpu_broken = AtomicBool::new(false);
    let (job_tx, job_rx) = mpsc::sync_channel::<Job>(96);
    let (done_tx, done_rx) = mpsc::channel::<Job>();
    let done_rx = Mutex::new(done_rx);
    let limit = batch_atoms();
    let init_s = Mutex::new(0.0f64);

    let finish = |job: Job| {
        let f = &files[job.idx];
        let r = (|| -> Result<()> {
            let t = std::time::Instant::now();
            let (p, a) = job.finish(kern)?;
            prof::add(2, t);
            let t = std::time::Instant::now();
            let out = driver::render(&p, &a, o.format, &date, &driver::entry_name(f))?;
            prof::add(4, t);
            let t = std::time::Instant::now();
            let r = driver::write_out(&driver::output_name(f, outdir, o.format), &out);
            prof::add(5, t);
            r
        })();
        match r {
            Ok(()) => {
                okc.fetch_add(1, Ordering::Relaxed);
            }
            Err(e) => failed.lock().unwrap().push((f.clone(), e.0)),
        }
    };

    std::thread::scope(|s| {
        // GPU feeder
        let gpu_broken = &gpu_broken;
        let init_s = &init_s;
        s.spawn(move || {
            // device initialisation overlaps with the workers' first parses
            let t0 = std::time::Instant::now();
            let gm = get();
            *init_s.lock().unwrap() = t0.elapsed().as_secs_f64();
            if gm.is_none() {
                warn_no_gpu(o);
                gpu_broken.store(true, Ordering::Relaxed);
            }
            let mut pending: Vec<Job> = Vec::new();
            let mut atoms = 0usize;
            let flush = |pending: &mut Vec<Job>| {
                if pending.is_empty() {
                    return;
                }
                let t = std::time::Instant::now();
                if let (false, Some(gm)) = (gpu_broken.load(Ordering::Relaxed), gm) {
                    let g = gm.lock().unwrap();
                    if let Err(e) = run_jobs(&g, pending) {
                        eprintln!("dssp-fast: {}; continuing on the CPU", e.0);
                        gpu_broken.store(true, Ordering::Relaxed);
                    }
                }
                prof::add(6, t);
                for j in pending.drain(..) {
                    let _ = done_tx.send(j);
                }
            };
            let mut t_idle = std::time::Instant::now();
            for job in job_rx.iter() {
                prof::add(11, t_idle);
                atoms += job.natoms();
                pending.push(job);
                if atoms >= limit {
                    flush(&mut pending);
                    atoms = 0;
                }
                t_idle = std::time::Instant::now();
            }
            flush(&mut pending);
            // done_tx dropped here: workers see the end of the stream
        });
        // CPU workers
        for _ in 0..threads {
            let job_tx = job_tx.clone();
            let (finish, done_rx, next, failed, order) = (&finish, &done_rx, &next, &failed, &order);
            s.spawn(move || {
                let mut tx = Some(job_tx);
                loop {
                    // finished GPU work first, without ever blocking on the lock
                    let ready = done_rx.try_lock().ok().and_then(|r| r.try_recv().ok());
                    if let Some(j) = ready {
                        finish(j);
                        continue;
                    }
                    if tx.is_some() {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        if k < order.len() {
                            let i = order[k].1;
                            let f = &files[i];
                            let r = (|| -> Result<Job> {
                                let t = std::time::Instant::now();
                                let data = driver::load(f)?;
                                prof::add(0, t);
                                let t = std::time::Instant::now();
                                let p = driver::parse(&data, f)?;
                                prof::add(1, t);
                                let t = std::time::Instant::now();
                                let j = Job::new(i, p);
                                prof::add(7, t);
                                Ok(j)
                            })();
                            match r {
                                Ok(j) => {
                                    let _ = tx.as_ref().unwrap().send(j);
                                }
                                Err(e) => failed.lock().unwrap().push((f.clone(), e.0)),
                            }
                            continue;
                        }
                        tx = None; // no more inputs from this worker
                    }
                    let j = done_rx.lock().unwrap().recv();
                    match j {
                        Ok(j) => finish(j),
                        Err(_) => break,
                    }
                }
            });
        }
        drop(job_tx);
    });
    let mut failed = failed.into_inner().unwrap();
    failed.sort();
    let dev = match get() {
        Some(gm) if !gpu_broken.load(Ordering::Relaxed) => {
            let g = gm.lock().unwrap();
            format!(
                "cuda:{} [{}] + cpu:{}x{}, gpu init {:.3}s, gpu buffers peak {:.1} MiB",
                g.name,
                g.lib,
                threads,
                kern.name(),
                init_s.into_inner().unwrap(),
                g.peak_bytes() as f64 / 1048576.0
            )
        }
        _ => format!("cpu:{}x{} (cuda unavailable)", threads, kern.name()),
    };
    Some(BatchReport { ok: okc.into_inner(), failed, device: dev })
}
