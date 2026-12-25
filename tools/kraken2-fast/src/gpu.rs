//! CUDA engine loaded at runtime with `dlopen` (no link-time CUDA dependency).
//! Two builds of the kernel library ship side by side:
//! `libkraken2fast_cuda.so` (CUDA 13) and `libkraken2fast_cuda_cu12.so`
//! (CUDA 12); the first one whose runtime accepts the installed driver wins.

use crate::classify::{ClassifyOpts, CpuEngine, FragRuns, Run, Workspace, T_AMBIG, T_MATE};
use crate::db::{HashHeader, HASH_HEADER_BYTES};
use crate::scanner::ScanParams;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::{Condvar, Mutex};

/// Parameters handed to the kernel library (layout shared with k2f_cuda.cu).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct K2fParams {
    pub k: u32,
    pub l: u32,
    pub w: u32,
    pub value_bits: u32,
    pub lmer_mask: u64,
    pub spaced: u64,
    pub toggle: u64,
    pub min_hash: u64,
    pub capacity: u64,
    pub fm_magic: u64,
    pub fm_shift: u32,
    pub fm_kind: u32,
    pub marker_ambig: u32,
    pub marker_mate: u32,
}

/// Per-slot pinned host buffers (owned by the library).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct K2fSlotBufs {
    pub seq: *mut u8,
    pub frags: *mut u64,
    pub cap_off: *mut u64,
    pub runs: *mut Run,
    pub run_len: *mut u32,
    pub run_off: *mut u32,
    pub hit_groups: *mut i64,
}

impl K2fSlotBufs {
    fn null() -> Self {
        K2fSlotBufs {
            seq: std::ptr::null_mut(),
            frags: std::ptr::null_mut(),
            cap_off: std::ptr::null_mut(),
            runs: std::ptr::null_mut(),
            run_len: std::ptr::null_mut(),
            run_off: std::ptr::null_mut(),
            hit_groups: std::ptr::null_mut(),
        }
    }
}

/// Fixed per-call (= per-slot) limits: every slot's buffers are allocated once
/// at start-up, so VRAM and pinned host memory stay bounded whatever the
/// input. A fragment that alone exceeds them (multi-megabase contigs) is
/// classified by the CPU engine over the memory-mapped table instead.
const CALL_MAX_SEQ: u64 = 32 << 20; // bases
const CALL_MAX_RUNS: u64 = 8 << 20; // k-mer slots (k-mers + mate markers)
const CALL_MAX_FRAGS: u64 = 256 << 10;
/// device bytes per slot: sequence, 4 u64 + u64 + u32 + u32 + i64 per fragment,
/// scratch + compacted runs, plus the cub scan workspace
const SLOT_DEVICE_BYTES: u64 = CALL_MAX_SEQ + CALL_MAX_FRAGS * 56 + CALL_MAX_RUNS * 16 + (16 << 20);

type FnDeviceCount = unsafe extern "C" fn() -> c_int;
type FnDeviceInfo = unsafe extern "C" fn(c_int, *mut c_char, usize, *mut u64, *mut u64, *mut c_int, *mut c_int) -> c_int;
type FnCreate = unsafe extern "C" fn(c_int, *const K2fParams, c_int, *mut c_char, usize) -> *mut c_void;
type FnUpload = unsafe extern "C" fn(*mut c_void, u64, *const u32, u64) -> c_int;
type FnReserve = unsafe extern "C" fn(*mut c_void, c_int, u64, u64, u64, *mut K2fSlotBufs) -> c_int;
type FnClassify = unsafe extern "C" fn(*mut c_void, c_int, u64, u32, c_int, c_int, i64, *mut u64) -> c_int;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnHostAlloc = unsafe extern "C" fn(*mut c_void, u64) -> *mut c_void;
type FnHostFree = unsafe extern "C" fn(*mut c_void, *mut c_void);
type FnVersion = unsafe extern "C" fn() -> *const c_char;
type FnLastError = unsafe extern "C" fn(*mut c_void) -> *const c_char;

struct Lib {
    path: String,
    device_count: FnDeviceCount,
    device_info: FnDeviceInfo,
    create: FnCreate,
    upload: FnUpload,
    reserve: FnReserve,
    classify: FnClassify,
    destroy: FnDestroy,
    host_alloc: FnHostAlloc,
    host_free: FnHostFree,
    version: FnVersion,
    last_error: FnLastError,
}

unsafe fn sym<T: Copy>(h: *mut c_void, name: &str) -> Option<T> {
    let c = CString::new(name).unwrap();
    let p = libc::dlsym(h, c.as_ptr());
    if p.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy::<*mut c_void, T>(&p))
    }
}

fn candidate_dirs() -> Vec<std::path::PathBuf> {
    let mut v = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        let exe = exe.canonicalize().unwrap_or(exe);
        if let Some(d) = exe.parent() {
            v.push(d.to_path_buf());
            v.push(d.join("../lib"));
        }
    }
    v
}

fn load_lib(path: &str) -> Result<Lib, String> {
    let c = CString::new(path).unwrap();
    let h = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if h.is_null() {
        let e = unsafe { CStr::from_ptr(libc::dlerror()) }.to_string_lossy().into_owned();
        return Err(e);
    }
    unsafe {
        Ok(Lib {
            path: path.to_string(),
            device_count: sym(h, "k2f_cuda_device_count").ok_or("missing k2f_cuda_device_count")?,
            device_info: sym(h, "k2f_cuda_device_info").ok_or("missing k2f_cuda_device_info")?,
            create: sym(h, "k2f_cuda_create").ok_or("missing k2f_cuda_create")?,
            upload: sym(h, "k2f_cuda_upload_table").ok_or("missing k2f_cuda_upload_table")?,
            reserve: sym(h, "k2f_cuda_reserve").ok_or("missing k2f_cuda_reserve")?,
            classify: sym(h, "k2f_cuda_classify").ok_or("missing k2f_cuda_classify")?,
            destroy: sym(h, "k2f_cuda_destroy").ok_or("missing k2f_cuda_destroy")?,
            host_alloc: sym(h, "k2f_cuda_host_alloc").ok_or("missing k2f_cuda_host_alloc")?,
            host_free: sym(h, "k2f_cuda_host_free").ok_or("missing k2f_cuda_host_free")?,
            version: sym(h, "k2f_cuda_version").ok_or("missing k2f_cuda_version")?,
            last_error: sym(h, "k2f_cuda_last_error").ok_or("missing k2f_cuda_last_error")?,
        })
    }
}

/// Find a kernel library whose CUDA runtime works with the installed driver.
fn find_lib(log: &mut Vec<String>) -> Option<(Lib, i32)> {
    // An empty CUDA_VISIBLE_DEVICES hides every GPU; initialising the driver
    // just to count zero devices costs ~0.5 s, so skip it.
    if std::env::var_os("CUDA_VISIBLE_DEVICES").is_some_and(|v| v.is_empty()) {
        log.push("CUDA_VISIBLE_DEVICES is empty".into());
        return None;
    }
    let mut paths = Vec::new();
    if let Ok(p) = std::env::var("KRAKEN2_FAST_CUDA_LIB") {
        paths.push(p);
    }
    for d in candidate_dirs() {
        for n in ["libkraken2fast_cuda.so", "libkraken2fast_cuda_cu12.so"] {
            let p = d.join(n);
            if p.exists() {
                paths.push(p.to_string_lossy().into_owned());
            }
        }
    }
    for p in paths {
        match load_lib(&p) {
            Ok(lib) => {
                let n = unsafe { (lib.device_count)() };
                if n > 0 {
                    return Some((lib, n));
                }
                log.push(format!("{}: no usable CUDA device (code {})", p, n));
            }
            Err(e) => log.push(format!("{}: {}", p, e)),
        }
    }
    None
}

pub struct DeviceInfo {
    pub index: i32,
    pub name: String,
    pub free: u64,
    pub total: u64,
    pub cc: (i32, i32),
}

pub type ProbeDevicesResult = (Option<(String, String, Vec<DeviceInfo>)>, Vec<String>);

pub fn probe_devices() -> ProbeDevicesResult {
    let mut log = Vec::new();
    let Some((lib, n)) = find_lib(&mut log) else { return (None, log) };
    let mut devs = Vec::new();
    for i in 0..n {
        let mut name = [0 as c_char; 256];
        let (mut free, mut total, mut ma, mut mi) = (0u64, 0u64, 0, 0);
        if unsafe { (lib.device_info)(i, name.as_mut_ptr(), name.len(), &mut free, &mut total, &mut ma, &mut mi) } == 0 {
            let name = unsafe { CStr::from_ptr(name.as_ptr()) }.to_string_lossy().into_owned();
            devs.push(DeviceInfo { index: i, name, free, total, cc: (ma, mi) });
        }
    }
    let ver = unsafe { CStr::from_ptr((lib.version)()) }.to_string_lossy().into_owned();
    (Some((lib.path.clone(), ver, devs)), log)
}

pub struct GpuEngine {
    lib: Lib,
    handle: *mut c_void,
    slots: Mutex<Vec<c_int>>,
    slot_cv: Condvar,
    k: usize,
    paired: bool,
    quick: bool,
    mhg: i64,
    chunks_per_job: usize,
    pub device_name: String,
    pub device_index: i32,
    pub table_bytes: u64,
    pub lib_version: String,
}

unsafe impl Send for GpuEngine {}
unsafe impl Sync for GpuEngine {}

/// Why the GPU path was not taken (printed for `--device auto`).
pub type GpuSkip = String;

impl GpuEngine {
    /// Whether a database/option combination can run on the GPU kernels.
    pub fn supports(params: &ScanParams, opts: &ClassifyOpts) -> Result<(), GpuSkip> {
        if !params.dna || opts.translated {
            return Err("protein (translated) databases run on the CPU path".into());
        }
        if params.revcom_version == 0 {
            return Err("pre-2.0.8 (revcom v0) databases run on the CPU path".into());
        }
        if params.w > 8 {
            return Err(format!("k-l+1 = {} > 8 runs on the CPU path", params.w));
        }
        Ok(())
    }

    /// Initialise the device and stream `hash.k2d` straight into VRAM.
    pub fn new(
        hash_path: &str,
        header: &HashHeader,
        params: &ScanParams,
        opts: &ClassifyOpts,
        slots: usize,
        device: Option<i32>,
        io_threads: usize,
    ) -> Result<GpuEngine, GpuSkip> {
        Self::supports(params, opts)?;
        let mut log = Vec::new();
        let Some((lib, ndev)) = find_lib(&mut log) else {
            return Err(if log.is_empty() { "no CUDA kernel library found".into() } else { log.join("; ") });
        };
        let table_bytes = header.table_bytes();
        // pick the device with the most free memory that fits the table
        let mut best: Option<(i32, u64, String)> = None;
        for i in 0..ndev {
            if let Some(d) = device {
                if d != i {
                    continue;
                }
            }
            let mut name = [0 as c_char; 256];
            let (mut free, mut total, mut ma, mut mi) = (0u64, 0u64, 0, 0);
            if unsafe { (lib.device_info)(i, name.as_mut_ptr(), name.len(), &mut free, &mut total, &mut ma, &mut mi) } != 0 {
                continue;
            }
            let name = unsafe { CStr::from_ptr(name.as_ptr()) }.to_string_lossy().into_owned();
            if best.as_ref().map(|b| free > b.1).unwrap_or(true) {
                best = Some((i, free, name));
            }
        }
        let Some((dev, mut free, name)) = best else { return Err("no CUDA device answered".into()) };
        // KRAKEN2_FAST_GPU_MEM_LIMIT=<GiB> caps the usable VRAM (exercises the
        // larger-than-VRAM fallback on big cards)
        if let Some(gib) = std::env::var("KRAKEN2_FAST_GPU_MEM_LIMIT").ok().and_then(|v| v.parse::<f64>().ok()) {
            free = free.min((gib * (1u64 << 30) as f64) as u64);
        }
        // table + fixed per-slot working buffers + context/allocator slack
        let need = table_bytes + slots as u64 * SLOT_DEVICE_BYTES + (512u64 << 20);
        if need > free {
            return Err(format!(
                "hash table ({:.2} GiB) + working buffers ({:.2} GiB) do not fit free VRAM ({:.2} GiB) on {}",
                table_bytes as f64 / (1u64 << 30) as f64,
                (need - table_bytes) as f64 / (1u64 << 30) as f64,
                free as f64 / (1u64 << 30) as f64,
                name
            ));
        }
        let hp = K2fParams {
            k: params.k as u32,
            l: params.l as u32,
            w: params.w as u32,
            value_bits: header.value_bits as u32,
            lmer_mask: params.lmer_mask,
            spaced: if params.spaced != 0 { params.spaced } else { u64::MAX },
            toggle: params.toggle,
            min_hash: opts.min_hash_value,
            capacity: header.capacity,
            fm_magic: 0,
            fm_shift: 0,
            fm_kind: 0,
            marker_ambig: T_AMBIG,
            marker_mate: T_MATE,
        };
        let fm = crate::fastmod::FastMod::new(header.capacity);
        let hp = K2fParams { fm_magic: fm.magic, fm_shift: fm.shift, fm_kind: fm.kind, ..hp };
        let mut err = [0 as c_char; 512];
        let handle = unsafe { (lib.create)(dev, &hp, slots as c_int, err.as_mut_ptr(), err.len()) };
        if handle.is_null() {
            let e = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy().into_owned();
            return Err(format!("CUDA init failed: {}", e));
        }
        let ver = unsafe { CStr::from_ptr((lib.version)()) }.to_string_lossy().into_owned();
        let eng = GpuEngine {
            lib,
            handle,
            slots: Mutex::new((0..slots as c_int).collect()),
            slot_cv: Condvar::new(),
            k: params.k,
            paired: opts.paired,
            quick: opts.quick,
            mhg: opts.min_hit_groups,
            chunks_per_job: std::env::var("KRAKEN2_FAST_GPU_CHUNKS").ok().and_then(|v| v.parse().ok()).unwrap_or(8),
            device_name: name,
            device_index: dev,
            table_bytes,
            lib_version: ver,
        };
        for slot in 0..slots as c_int {
            let mut bufs = K2fSlotBufs::null();
            if unsafe { (eng.lib.reserve)(eng.handle, slot, CALL_MAX_SEQ, CALL_MAX_FRAGS, CALL_MAX_RUNS, &mut bufs) } != 0 {
                return Err(format!("CUDA working buffer allocation failed: {}", eng.last_error()));
            }
        }
        eng.upload(hash_path, header, io_threads)?;
        Ok(eng)
    }

    fn last_error(&self) -> String {
        unsafe { CStr::from_ptr((self.lib.last_error)(self.handle)) }.to_string_lossy().into_owned()
    }

    /// Stream the table from disk to VRAM in 64 MiB pieces (no full host
    /// copy): a loader thread reads piece i+1 with parallel `pread` into one
    /// pinned buffer while piece i is DMA-copied to the device from the other.
    fn upload(&self, path: &str, header: &HashHeader, io_threads: usize) -> Result<(), GpuSkip> {
        let f = std::fs::File::open(path).map_err(|e| format!("{}: {}", path, e))?;
        const PIECE: u64 = 16 << 20; // cells (64 MiB pinned per buffer)
        let cap = header.capacity;
        let piece_bytes = PIECE.min(cap).max(1) * 4;
        let mut pinned = Vec::new();
        for _ in 0..2 {
            let p = unsafe { (self.lib.host_alloc)(self.handle, piece_bytes) };
            if p.is_null() {
                for &q in &pinned {
                    unsafe { (self.lib.host_free)(self.handle, q as *mut c_void) };
                }
                return Err("pinned host buffer allocation failed".into());
            }
            pinned.push(p as usize);
        }
        let (full_tx, full_rx) = std::sync::mpsc::sync_channel::<(u64, u64, usize)>(1);
        let (empty_tx, empty_rx) = std::sync::mpsc::channel::<usize>();
        for &p in &pinned {
            empty_tx.send(p).unwrap();
        }
        let res = std::thread::scope(|s| {
            // owned here so an early error return unblocks the loader thread
            let empty_tx = empty_tx;
            let f = &f;
            s.spawn(move || {
                let mut cell = 0u64;
                while cell < cap {
                    let n = PIECE.min(cap - cell);
                    let Ok(buf) = empty_rx.recv() else { return };
                    let bytes = unsafe { std::slice::from_raw_parts_mut(buf as *mut u8, n as usize * 4) };
                    crate::db::parallel_pread_chunked(f, HASH_HEADER_BYTES as u64 + cell * 4, bytes, io_threads, 8 << 20).unwrap_or_else(|e| e.exit());
                    if full_tx.send((cell, n, buf)).is_err() {
                        return;
                    }
                    cell += n;
                }
            });
            for (cell, n, buf) in full_rx {
                if unsafe { (self.lib.upload)(self.handle, cell, buf as *const u32, n) } != 0 {
                    return Err(format!("table upload failed: {}", self.last_error()));
                }
                let _ = empty_tx.send(buf);
            }
            Ok(())
        });
        for p in pinned {
            unsafe { (self.lib.host_free)(self.handle, p as *mut c_void) };
        }
        res
    }

    pub fn chunks_per_job(&self) -> usize {
        self.chunks_per_job
    }

    fn acquire(&self) -> c_int {
        let mut g = self.slots.lock().unwrap();
        loop {
            if let Some(s) = g.pop() {
                return s;
            }
            g = self.slot_cv.wait(g).unwrap();
        }
    }

    fn release(&self, s: c_int) {
        self.slots.lock().unwrap().push(s);
        self.slot_cv.notify_one();
    }

    /// Same contract as `CpuEngine::run`: fragments go to the GPU in calls
    /// that fit the per-slot buffers; oversized single fragments go to `cpu`.
    pub fn run<'s>(
        &self,
        frags: &[(&'s [u8], Option<&'s [u8]>)],
        cpu: &CpuEngine,
        ws: &mut Workspace,
        runs: &mut Vec<Run>,
        out: &mut Vec<FragRuns>,
    ) {
        let k = self.k;
        let kc = |n: usize| if n >= k { n - k + 1 } else { 0 } as u64;
        let cost = |(a, b): &(&[u8], Option<&[u8]>)| {
            let sb = (a.len() + b.map(|b| b.len()).unwrap_or(0)) as u64;
            let rc = kc(a.len()) + b.map(|b| kc(b.len())).unwrap_or(0) + self.paired as u64;
            (sb, rc)
        };
        let mut i = 0;
        while i < frags.len() {
            let (sb, rc) = cost(&frags[i]);
            if sb > CALL_MAX_SEQ || rc > CALL_MAX_RUNS {
                cpu.run(&frags[i..i + 1], ws, runs, out);
                i += 1;
                continue;
            }
            let (mut j, mut seq_bytes, mut run_cap) = (i, 0u64, 0u64);
            while j < frags.len() && ((j - i) as u64) < CALL_MAX_FRAGS {
                let (sb, rc) = cost(&frags[j]);
                if sb > CALL_MAX_SEQ || rc > CALL_MAX_RUNS || seq_bytes + sb > CALL_MAX_SEQ || run_cap + rc > CALL_MAX_RUNS {
                    break;
                }
                seq_bytes += sb;
                run_cap += rc;
                j += 1;
            }
            self.call(&frags[i..j], seq_bytes, run_cap, runs, out);
            i = j;
        }
    }

    fn call(&self, frags: &[(&[u8], Option<&[u8]>)], seq_bytes: u64, run_cap: u64, runs: &mut Vec<Run>, out: &mut Vec<FragRuns>) {
        let k = self.k;
        let kc = |n: usize| if n >= k { n - k + 1 } else { 0 };
        let n = frags.len();
        let t = crate::prof::start();
        let slot = self.acquire();
        t.stop(crate::prof::GPU_WAIT);
        let t = crate::prof::start();
        let mut bufs = K2fSlotBufs::null();
        if unsafe { (self.lib.reserve)(self.handle, slot, seq_bytes.max(1), n as u64, run_cap.max(1), &mut bufs) } != 0 {
            crate::util::die_tool(71, &format!("CUDA buffer allocation failed: {}", self.last_error()));
        }
        unsafe {
            let seq = std::slice::from_raw_parts_mut(bufs.seq, seq_bytes as usize);
            let fd = std::slice::from_raw_parts_mut(bufs.frags, n * 4);
            let cap = std::slice::from_raw_parts_mut(bufs.cap_off, n);
            let (mut sp, mut cp) = (0usize, 0u64);
            for (i, (a, b)) in frags.iter().enumerate() {
                seq[sp..sp + a.len()].copy_from_slice(a);
                fd[4 * i] = sp as u64;
                fd[4 * i + 1] = a.len() as u64;
                sp += a.len();
                let bl = b.map(|b| b.len()).unwrap_or(0);
                if let Some(b) = b {
                    seq[sp..sp + bl].copy_from_slice(b);
                }
                fd[4 * i + 2] = sp as u64;
                fd[4 * i + 3] = bl as u64;
                sp += bl;
                cap[i] = cp;
                cp += (kc(a.len()) + kc(bl)) as u64 + self.paired as u64;
            }
        }
        t.stop(crate::prof::GPU_PACK);
        let t = crate::prof::start();
        let mut total = 0u64;
        let rc = unsafe {
            (self.lib.classify)(self.handle, slot, seq_bytes, n as u32, self.paired as c_int, self.quick as c_int, self.mhg, &mut total)
        };
        if rc != 0 {
            crate::util::die_tool(70, &format!("CUDA classify failed: {}", self.last_error()));
        }
        t.stop(crate::prof::GPU_CALL);
        let t = crate::prof::start();
        unsafe {
            let off = std::slice::from_raw_parts(bufs.run_off, n);
            let lens = std::slice::from_raw_parts(bufs.run_len, n);
            let hg = std::slice::from_raw_parts(bufs.hit_groups, n);
            let all = std::slice::from_raw_parts(bufs.runs, total as usize);
            let base = runs.len();
            runs.extend_from_slice(all);
            for i in 0..n {
                out.push(FragRuns { start: base + off[i] as usize, len: lens[i] as usize, hit_groups: hg[i] });
            }
        }
        self.release(slot);
        t.stop(crate::prof::GPU_UNPACK);
    }
}

impl Drop for GpuEngine {
    fn drop(&mut self) {
        unsafe { (self.lib.destroy)(self.handle) };
    }
}
