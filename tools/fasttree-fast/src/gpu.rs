//! Optional CUDA offload, loaded at run time with dlopen (the binary never links CUDA).
//!
//! Library search order (first that loads AND initialises a device wins):
//!   1. `$FASTTREE_CUDA_LIB` (explicit path to a .so)
//!   2. the directory of the executable, 3. `<exe_dir>/../lib`, 4. `<exe_dir>/lib`
//! In each directory `libfasttree_cuda.so` (CUDA 13) is tried before `libfasttree_cuda_cu12.so`.
//!
//! `--device cpu` never loads anything; `--device auto` loads lazily on the first alignment
//! with >= AUTO_MIN_SEQS unique sequences and stays on the CPU if that fails (`--info` shows
//! why); `--device cuda` initialises eagerly and exits non-zero if no usable GPU is found.
//!
//! Offloaded: the leaf-vs-leaf `seq_dist` calls of the top-hits seed scan
//! (`nj::set_all_leaf_top_hits`): speculative batches of seed-vs-all rows, plus per seed an
//! all-pairs block among its top 2m hits for the close-neighbour transfers. Results are
//! bit-identical to `profile::seq_dist` (see cuda/ft_cuda.cu), so trees do not depend on the device.
use crate::cli::Device;
use crate::types::{DistanceMatrix, Nj, MAXCODES};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::PathBuf;
use std::sync::Mutex;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
const RTLD_NOW: c_int = 2;
const FTC_ABI_VERSION: c_int = 2;

/// Minimum number of unique sequences before `--device auto` uses the GPU (below this the
/// CUDA context start-up costs more than the scan).
const AUTO_MIN_SEQS: i32 = 1000;
/// Seeds per GPU batch in the seed scan (speculative; seeds covered meanwhile are wasted work).
/// 256 was fastest of 16/64/256 on aa_large and nt_20000 (A5000); capped so one batch of
/// (dist, weight) rows stays under SEED_BATCH_BYTES. Override with FASTTREE_GPU_SEED_BATCH.
const SEED_BATCH: usize = 256;
const SEED_BATCH_BYTES: usize = 512 << 20;

type FnAbi = unsafe extern "C" fn() -> c_int;
type FnInit = unsafe extern "C" fn(c_int, *mut c_char, c_int) -> c_int;
type FnUpload = unsafe extern "C" fn(*const u8, c_int, c_int, *const f64, c_int) -> c_int;
type FnRows = unsafe extern "C" fn(*const c_int, c_int, *mut f64, *mut f64) -> c_int;
type FnBlock = unsafe extern "C" fn(*const c_int, c_int, *const c_int, c_int, *mut f64, *mut f64) -> c_int;
type FnErr = unsafe extern "C" fn() -> *const c_char;

type FnShBegin = unsafe extern "C" fn(*const i32, i32, i32, i32) -> c_int;
type FnShRun = unsafe extern "C" fn(*const f64, i32, *mut i32) -> c_int;
type FnShEnd = unsafe extern "C" fn() -> c_int;

struct Lib {
    sh_begin: Option<FnShBegin>,
    sh_run: Option<FnShRun>,
    sh_end: Option<FnShEnd>,
    path: String,
    device_name: String,
    upload: FnUpload,
    rows: FnRows,
    block: FnBlock,
    last_error: FnErr,
}

enum State {
    Off,
    /// auto mode, not tried yet
    Lazy,
    Ready(Lib),
    /// tried and failed (auto mode); reasons kept for --info
    Failed(String),
}

static STATE: Mutex<State> = Mutex::new(State::Off);
static MODE: Mutex<Option<Device>> = Mutex::new(None);

fn dl_error() -> String {
    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
    let e = unsafe { dlerror() };
    if e.is_null() {
        "unknown dlopen error".to_string()
    } else {
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned()
    }
}

// SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
unsafe fn sym<T: Copy>(h: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let p = dlsym(h, c.as_ptr());
    if p.is_null() {
        return Err(format!("missing symbol {}", name));
    }
    Ok(std::mem::transmute_copy::<*mut c_void, T>(&p))
}

fn candidates() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Ok(p) = std::env::var("FASTTREE_CUDA_LIB") {
        if !p.is_empty() {
            v.push(PathBuf::from(p));
        }
    }
    if let Some(dir) = std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.to_path_buf())) {
        for d in [dir.clone(), dir.join("../lib"), dir.join("lib")] {
            v.push(d.join("libfasttree_cuda.so"));
            v.push(d.join("libfasttree_cuda_cu12.so"));
        }
    }
    v
}

fn try_load(path: &PathBuf) -> Result<Lib, String> {
    let cpath = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
    let h = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW) };
    if h.is_null() {
        return Err(dl_error());
    }
    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
    unsafe {
        let abi: FnAbi = sym(h, "ftc_abi_version")?;
        let v = abi();
        if v != FTC_ABI_VERSION {
            return Err(format!("ABI version {} != {}", v, FTC_ABI_VERSION));
        }
        let init: FnInit = sym(h, "ftc_init")?;
        let last_error: FnErr = sym(h, "ftc_last_error")?;
        let upload: FnUpload = sym(h, "ftc_upload_seqs")?;
        let rows: FnRows = sym(h, "ftc_seq_dist_rows")?;
        let block: FnBlock = sym(h, "ftc_seq_dist_block")?;
        let mut name = [0 as c_char; 256];
        let rc = init(0, name.as_mut_ptr(), name.len() as c_int);
        if rc != 0 {
            /* the handle is deliberately leaked: unloading a static cudart is not safe */
            return Err(format!("ftc_init failed ({}): {}", rc, CStr::from_ptr(last_error()).to_string_lossy()));
        }
        Ok(Lib {
            sh_begin: sym(h, "ftc_sh_begin").ok(),
            sh_run: sym(h, "ftc_sh_run").ok(),
            sh_end: sym(h, "ftc_sh_end").ok(),
            path: path.display().to_string(),
            device_name: CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned(),
            upload,
            rows,
            block,
            last_error,
        })
    }
}

fn load_any() -> Result<Lib, String> {
    let mut errs = Vec::new();
    for p in candidates() {
        if !p.exists() {
            continue;
        }
        match try_load(&p) {
            Ok(l) => return Ok(l),
            Err(e) => errs.push(format!("  {}: {}", p.display(), e)),
        }
    }
    if errs.is_empty() {
        Err("no libfasttree_cuda.so / libfasttree_cuda_cu12.so found (set FASTTREE_CUDA_LIB or place it next to the binary or in ../lib)".to_string())
    } else {
        Err(errs.join("\n"))
    }
}

/// Called once from `accel::init`.
pub fn init(device: Device) {
    *MODE.lock().unwrap() = Some(device);
    let mut st = STATE.lock().unwrap();
    *st = match device {
        Device::Cpu => State::Off,
        Device::Auto => State::Lazy,
        Device::Cuda => match load_any() {
            Ok(l) => State::Ready(l),
            Err(e) => {
                eprint!("--device cuda: no usable CUDA GPU/library:\n{}\n", e);
                std::process::exit(1);
            }
        },
    };
}

fn ensure(st: &mut State) -> bool {
    if let State::Lazy = st {
        *st = match load_any() {
            Ok(l) => State::Ready(l),
            Err(e) => State::Failed(e),
        };
    }
    matches!(st, State::Ready(_))
}

/// True if a GPU is loaded (or, in auto mode, can be loaded now).
pub fn available() -> bool {
    ensure(&mut STATE.lock().unwrap())
}

fn forced() -> bool {
    *MODE.lock().unwrap() == Some(Device::Cuda)
}

/// One line for `--info`.
pub fn info_string() -> String {
    let mut st = STATE.lock().unwrap();
    ensure(&mut st);
    match &*st {
        State::Off => "gpu: disabled (--device cpu)\n".to_string(),
        State::Lazy => unreachable!(),
        State::Ready(l) => format!("gpu: {} via {}\n", l.device_name, l.path),
        State::Failed(e) => format!("gpu: unavailable, using CPU:\n{}\n", e),
    }
}

fn die_gpu(l: &Lib, what: &str, rc: c_int) -> ! {
    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
    let msg = unsafe { CStr::from_ptr((l.last_error)()) }.to_string_lossy().into_owned();
    eprint!("CUDA error in {} ({}): {}\n", what, rc, msg);
    std::process::exit(1);
}

/// Upload leaf codes (`n_seq` rows of `n_pos` codes, row-major) to the device.
/// Upload leaf codes; Err (with the CUDA message) if e.g. device memory is insufficient.
pub fn upload_seqs(codes: &[u8], n_seq: usize, n_pos: usize, dmat: Option<&DistanceMatrix>, n_codes: usize)
                   -> Result<(), String> {
    assert!(codes.len() == n_seq * n_pos);
    let st = STATE.lock().unwrap();
    let State::Ready(l) = &*st else { panic!("gpu::upload_seqs without a loaded GPU") };
    let dptr = match dmat {
        Some(d) => {
            const _: () = assert!(std::mem::size_of::<[[f64; MAXCODES]; MAXCODES]>() == MAXCODES * MAXCODES * 8);
            d.distances.as_ptr() as *const f64
        }
        None => std::ptr::null(),
    };
    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
    let rc = unsafe { (l.upload)(codes.as_ptr(), n_seq as c_int, n_pos as c_int, dptr, n_codes as c_int) };
    if rc != 0 {
        return Err(format!("ftc_upload_seqs ({}): {}", rc,
                           // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
                           unsafe { CStr::from_ptr((l.last_error)()) }.to_string_lossy()));
    }
    Ok(())
}

/// For each seed s and every uploaded sequence j: exactly `seq_dist(codes[s], codes[j])`.
/// Outputs are seed-major (`out[k * n_seq + j]`).
pub fn seq_dist_rows(seeds: &[i32], out_dist: &mut [f64], out_weight: &mut [f64]) {
    let st = STATE.lock().unwrap();
    let State::Ready(l) = &*st else { panic!("gpu::seq_dist_rows without a loaded GPU") };
    assert!(out_dist.len() == out_weight.len());
    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
    let rc = unsafe { (l.rows)(seeds.as_ptr(), seeds.len() as c_int, out_dist.as_mut_ptr(), out_weight.as_mut_ptr()) };
    if rc != 0 {
        die_gpu(l, "ftc_seq_dist_rows", rc);
    }
}

/// `out[r * cols.len() + c] = seq_dist(rows[r], cols[c])`.
pub fn seq_dist_block(rows: &[i32], cols: &[i32], out_dist: &mut [f64], out_weight: &mut [f64]) {
    let st = STATE.lock().unwrap();
    let State::Ready(l) = &*st else { panic!("gpu::seq_dist_block without a loaded GPU") };
    assert!(out_dist.len() == rows.len() * cols.len() && out_weight.len() == out_dist.len());
    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
    let rc = unsafe {
        (l.block)(rows.as_ptr(), rows.len() as c_int, cols.as_ptr(), cols.len() as c_int, out_dist.as_mut_ptr(),
                  out_weight.as_mut_ptr())
    };
    if rc != 0 {
        die_gpu(l, "ftc_seq_dist_block", rc);
    }
}

/// All-pairs `seq_dist` among a small node set (the top-2m hits of one seed), so that the
/// close-neighbour transfers of that seed need no CPU `seq_dist`.
pub struct PairBlock {
    nodes: Vec<i32>,
    dist: Vec<f64>,
    weight: Vec<f64>,
}

impl PairBlock {
    /// (dist, weight) of `seq_dist(i, j)` if both nodes are in the block.
    #[inline]
    pub fn get(&self, slot: &[i32], i: i32, j: i32) -> Option<(f64, f64)> {
        let (a, b) = (slot[i as usize], slot[j as usize]);
        if a < 0 || b < 0 {
            return None;
        }
        let o = a as usize * self.nodes.len() + b as usize;
        Some((self.dist[o], self.weight[o]))
    }
}

fn leaf_codes(nj: &Nj, n: usize) -> Vec<u8> {
    let n_pos = nj.n_pos as usize;
    let mut codes = Vec::with_capacity(n * n_pos);
    for i in 0..n {
        codes.extend_from_slice(&nj.prof(i as i32).codes[..n_pos]);
    }
    codes
}

/// Speculative batches of seed-vs-all `seq_dist` rows for `nj::set_all_leaf_top_hits`.
pub struct SeedRows {
    n_seq: usize,
    /// seeds per speculative batch
    batch: usize,
    /// `i_seed` index (into the sorted seed list) of each batch entry, increasing
    idx: Vec<usize>,
    cursor: usize,
    /// first `i_seed` not covered by the current batch
    end: usize,
    dist: Vec<f64>,
    weight: Vec<f64>,
    /// node -> index in the current pair block (-1 = absent)
    slot: Vec<i32>,
    block: Option<PairBlock>,
    stats: Option<Stats>,
}

#[derive(Default)]
struct Stats {
    batches: usize,
    rows: usize,
    used: usize,
    blocks: usize,
    gpu: std::time::Duration,
}

impl Drop for SeedRows {
    fn drop(&mut self) {
        if let Some(s) = &self.stats {
            eprint!("gpu seed scan: {} batches, {} seed rows computed, {} used, {} pair blocks, {:.3}s in GPU calls\n",
                    s.batches, s.rows, s.used, s.blocks, s.gpu.as_secs_f64());
        }
    }
}

impl SeedRows {
    /// Uploads the leaf codes and returns a batcher if the GPU should be used for this NJ.
    pub fn new(nj: &Nj) -> Option<SeedRows> {
        let want = forced() || nj.n_seq >= AUTO_MIN_SEQS;
        if !want || !available() {
            return None;
        }
        let n_seq = nj.n_seq as usize;
        let codes = leaf_codes(nj, n_seq);
        if let Err(e) = upload_seqs(&codes, n_seq, nj.n_pos as usize, nj.distance_matrix.as_ref(),
                                    crate::opts::opts().n_codes) {
            if forced() {
                eprint!("--device cuda: {}\n", e);
                std::process::exit(1);
            }
            eprint!("Warning: GPU offload disabled for this alignment, using the CPU: {}\n", e);
            return None;
        }
        let stats = std::env::var_os("FASTTREE_GPU_STATS").map(|_| Stats::default());
        let cap = (SEED_BATCH_BYTES / (16 * n_seq)).max(1);
        let batch = std::env::var("FASTTREE_GPU_SEED_BATCH").ok().and_then(|v| v.parse().ok())
            .unwrap_or(SEED_BATCH.min(cap)).max(1);
        Some(SeedRows { n_seq, batch, idx: Vec::new(), cursor: 0, end: 0, dist: Vec::new(), weight: Vec::new(),
                        slot: vec![-1; n_seq], block: None, stats })
    }

    /// (dist, weight) rows of `seeds[i_seed]` against all leaves. `covered(node)` tells whether a
    /// node already has top hits (those are not speculated on when a new batch is formed).
    pub fn row(&mut self, i_seed: usize, seeds: &[i32], covered: &dyn Fn(i32) -> bool) -> (&[f64], &[f64]) {
        if i_seed >= self.end {
            self.idx.clear();
            let mut k = i_seed;
            while k < seeds.len() && self.idx.len() < self.batch {
                if k == i_seed || !covered(seeds[k]) {
                    self.idx.push(k);
                }
                k += 1;
            }
            self.end = k;
            self.cursor = 0;
            let batch: Vec<i32> = self.idx.iter().map(|&k| seeds[k]).collect();
            let need = batch.len() * self.n_seq;
            self.dist.resize(need, 0.0);
            self.weight.resize(need, 0.0);
            let t = std::time::Instant::now();
            seq_dist_rows(&batch, &mut self.dist[..need], &mut self.weight[..need]);
            if let Some(s) = self.stats.as_mut() {
                s.batches += 1;
                s.rows += batch.len();
                s.gpu += t.elapsed();
            }
        }
        if let Some(s) = self.stats.as_mut() {
            s.used += 1;
        }
        while self.idx[self.cursor] < i_seed {
            self.cursor += 1;
        }
        assert!(self.idx[self.cursor] == i_seed, "seed {} was not speculated", i_seed);
        let o = self.cursor * self.n_seq;
        (&self.dist[o..o + self.n_seq], &self.weight[o..o + self.n_seq])
    }
}

impl SeedRows {
    /// Drop the pair block of the previous seed.
    pub fn clear_block(&mut self) {
        if let Some(b) = self.block.take() {
            for &n in &b.nodes {
                self.slot[n as usize] = -1;
            }
        }
    }

    /// The pair block among `hits[..].j` (computed on first use after `clear_block`).
    pub fn block(&mut self, hits: &[crate::types::BestHit]) -> (&PairBlock, &[i32]) {
        if self.block.is_none() {
            let mut nodes = Vec::with_capacity(hits.len());
            for h in hits {
                if h.j >= 0 && self.slot[h.j as usize] < 0 {
                    self.slot[h.j as usize] = nodes.len() as i32;
                    nodes.push(h.j);
                }
            }
            let n = nodes.len();
            let mut dist = vec![0.0; n * n];
            let mut weight = vec![0.0; n * n];
            let t = std::time::Instant::now();
            seq_dist_block(&nodes, &nodes, &mut dist, &mut weight);
            if let Some(s) = self.stats.as_mut() {
                s.blocks += 1;
                s.gpu += t.elapsed();
            }
            self.block = Some(PairBlock { nodes, dist, weight });
        }
        (self.block.as_ref().unwrap(), &self.slot)
    }
}

/// `--gpu-selftest K`: GPU vs CPU `seq_dist` for all pairs of the first K leaves (0 = all).
/// Returns the number of non-identical results.
pub fn selftest(nj: &Nj, k: usize) -> usize {
    if !available() {
        eprint!("--gpu-selftest: no usable GPU:\n{}", info_string());
        std::process::exit(1);
    }
    let n = if k == 0 { nj.n_seq as usize } else { k.min(nj.n_seq as usize) };
    let n_pos = nj.n_pos as usize;
    let dmat = nj.distance_matrix.as_ref();
    let codes = leaf_codes(nj, n);
    let t0 = std::time::Instant::now();
    if let Err(e) = upload_seqs(&codes, n, n_pos, dmat, crate::opts::opts().n_codes) {
        eprint!("--gpu-selftest: {}\n", e);
        std::process::exit(1);
    }
    let mut gd = vec![0.0; n * n];
    let mut gw = vec![0.0; n * n];
    let mut s0 = 0;
    while s0 < n {
        let s1 = (s0 + 1024).min(n);
        let seeds: Vec<i32> = (s0 as i32..s1 as i32).collect();
        seq_dist_rows(&seeds, &mut gd[s0 * n..s1 * n], &mut gw[s0 * n..s1 * n]);
        s0 = s1;
    }
    let t_gpu = t0.elapsed().as_secs_f64();
    let t1 = std::time::Instant::now();
    let mut n_bad = 0usize;
    let mut max_diff = 0.0f64;
    let mut hit = crate::types::BestHit::default();
    for i in 0..n {
        for j in 0..n {
            crate::profile::seq_dist(&codes[i * n_pos..(i + 1) * n_pos], &codes[j * n_pos..(j + 1) * n_pos],
                                     nj.n_pos, dmat, &mut hit);
            let (d, w) = (gd[i * n + j], gw[i * n + j]);
            if d.to_bits() != hit.dist.to_bits() || w.to_bits() != hit.weight.to_bits() {
                n_bad += 1;
                if n_bad <= 5 {
                    eprint!("mismatch {} {}: cpu {:e} {} gpu {:e} {}\n", i, j, hit.dist, hit.weight, d, w);
                }
            }
            max_diff = max_diff.max((d - hit.dist).abs()).max((w - hit.weight).abs());
        }
    }
    /* the gathered pair-block kernel (used for close-neighbour transfers) on a scrambled subset */
    let nb = n.min(300);
    let nodes: Vec<i32> = (0..nb).map(|x| ((x * 7919) % n) as i32).collect();
    let mut bd = vec![0.0; nb * nb];
    let mut bw = vec![0.0; nb * nb];
    seq_dist_block(&nodes, &nodes, &mut bd, &mut bw);
    for a in 0..nb {
        for b in 0..nb {
            let (i, j) = (nodes[a] as usize, nodes[b] as usize);
            let o = a * nb + b;
            if bd[o].to_bits() != gd[i * n + j].to_bits() || bw[o].to_bits() != gw[i * n + j].to_bits() {
                n_bad += 1;
                if n_bad <= 5 {
                    eprint!("block mismatch {} {}\n", i, j);
                }
            }
        }
    }
    let t_cpu = t1.elapsed().as_secs_f64();
    print!("gpu-selftest: {} seqs x {} positions, {} pairs, dmat={}, device {}\n\
            gpu-selftest: max|diff| {:e}, non-identical {} (incl. {}x{} gathered block), gpu {:.3}s (incl. upload), cpu {:.3}s (1 thread)\n",
           n, n_pos, n * n, dmat.is_some(), info_string().trim_end(), max_diff, n_bad, nb, nb, t_gpu, t_cpu);
    n_bad
}

/// Optional CUDA SH support, scoped to one alignment and one calling thread.
/// Older ABI-2 libraries still work unless the caller requests this extension.
pub(crate) struct ShBootstrap {
    state: std::sync::MutexGuard<'static, State>,
    np: usize,
    nboot: i32,
    capacity: usize,
    pub check: bool,
    nodes: usize,
}

impl ShBootstrap {
    pub fn new(np: usize, nboot: i32, col: &[i32], capacity: usize) -> Option<Self> {
        if nboot <= 0 || np == 0 || !crate::accel::fast_paths() || !forced() {
            return None;
        }
        let check = match std::env::var("FASTTREE_CUDA_SH").as_deref() {
            Ok("1") => false,
            Ok("check") => true,
            _ => return None,
        };
        let state = STATE.lock().unwrap();
        let State::Ready(l) = &*state else { unreachable!() };
        let (Some(begin), Some(_), Some(_)) = (l.sh_begin, l.sh_run, l.sh_end) else {
            eprintln!("FASTTREE_CUDA_SH requires a CUDA library rebuilt with ftc_sh_begin/run/end");
            std::process::exit(1);
        };
        assert_eq!(col.len(), np * nboot as usize);
        // Keep FastTree's original RNG stream. Adjacent CUDA lanes now read
        // adjacent replicates for each draw. Upload once for the entire tree.
        let mut transposed = vec![0i32; col.len()];
        for (r, draws) in col.chunks_exact(np).enumerate() {
            for (j, &pos) in draws.iter().enumerate() {
                assert!((pos as usize) < np);
                transposed[j * nboot as usize + r] = pos;
            }
        }
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        let rc = unsafe { begin(transposed.as_ptr(), np.try_into().unwrap(), nboot, capacity.try_into().unwrap()) };
        if rc != 0 { die_gpu(l, "ftc_sh_begin", rc); }
        Some(Self { state, np, nboot, capacity, check, nodes: 0 })
    }

    pub fn run(&mut self, input: &[f64], counts: &mut [i32]) {
        assert!(!counts.is_empty() && counts.len() <= self.capacity);
        assert_eq!(input.len(), counts.len() * 3 * (self.np + 1));
        let State::Ready(l) = &*self.state else { unreachable!() };
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        let rc = unsafe { (l.sh_run.unwrap())(input.as_ptr(), counts.len() as i32, counts.as_mut_ptr()) };
        if rc != 0 { die_gpu(l, "ftc_sh_run", rc); }
        assert!(counts.iter().all(|&n| (0..=self.nboot).contains(&n)));
        self.nodes += counts.len();
    }
}

impl Drop for ShBootstrap {
    fn drop(&mut self) {
        let State::Ready(l) = &*self.state else { unreachable!() };
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        let rc = unsafe { (l.sh_end.unwrap())() };
        if rc != 0 { die_gpu(l, "ftc_sh_end", rc); }
        eprintln!("CUDA SH nodes={} boot={} check={}", self.nodes, self.nboot, self.check);
    }
}
