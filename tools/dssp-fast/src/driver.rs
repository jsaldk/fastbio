//! File handling, single-file and batch execution, CPU/GPU scheduling.

use crate::dssp::Assignment;
use crate::model::Protein;
use crate::simd::Kernel;
use crate::util::{err, DsspError, Result};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Format {
    Dssp,
    Mmcif,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Device {
    Auto,
    Cuda,
    Cpu,
}

#[derive(Clone, Debug)]
pub struct Opts {
    pub threads: usize,
    pub device: Device,
    pub format: Format,
    pub verbose: i32,
}

pub fn default_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// Input bytes: a read-only private file mapping (no copy out of the page
/// cache) or, for gzip input, the inflated buffer.
pub enum Input {
    Map(*mut u8, usize),
    Owned(Vec<u8>),
}

unsafe impl Send for Input {}
unsafe impl Sync for Input {}

impl std::ops::Deref for Input {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Input::Map(p, n) => unsafe { std::slice::from_raw_parts(*p, *n) },
            Input::Owned(v) => v,
        }
    }
}

impl Drop for Input {
    fn drop(&mut self) {
        if let Input::Map(p, n) = *self {
            unsafe { munmap(p as *mut std::ffi::c_void, n) };
        }
    }
}

extern "C" {
    fn mmap(addr: *mut std::ffi::c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
}

pub fn load(path: &Path) -> Result<Input> {
    use std::os::fd::AsRawFd;
    let f = std::fs::File::open(path).map_err(|_| DsspError("No such file".into()))?;
    let len = f.metadata().map(|m| m.len() as usize).unwrap_or(0);
    let d = if len > 0 && f.metadata().map(|m| m.is_file()).unwrap_or(false) {
        // PROT_READ, MAP_PRIVATE | MAP_POPULATE
        let p = unsafe { mmap(std::ptr::null_mut(), len, 1, 0x02 | 0x8000, f.as_raw_fd(), 0) };
        if p as isize == -1 {
            Input::Owned(std::fs::read(path).map_err(|_| DsspError("No such file".into()))?)
        } else {
            Input::Map(p as *mut u8, len)
        }
    } else {
        Input::Owned(std::fs::read(path).map_err(|_| DsspError("No such file".into()))?)
    };
    if crate::gz::is_gzip(&d) {
        return crate::gz::gunzip(&d).map(Input::Owned);
    }
    let name = path.to_string_lossy();
    if name.ends_with(".bz2") {
        return err("bzip2 compressed input is not supported by this build; decompress first");
    }
    Ok(d)
}

fn strip_gz(name: &str) -> &str {
    name.strip_suffix(".gz").unwrap_or(name)
}

pub fn parse(data: &[u8], path: &Path) -> Result<Protein> {
    let name = path.to_string_lossy().to_ascii_lowercase();
    let n = strip_gz(&name);
    if n.ends_with(".cif") || n.ends_with(".mmcif") || crate::cif::looks_like_cif(data) {
        crate::cif::read_cif(data)
    } else {
        crate::pdb::read_pdb(data)
    }
}

/// secondary structure + accessibility on the CPU
pub fn compute_cpu(p: &Protein, threads: usize, kern: Kernel) -> Result<Assignment> {
    let mut a = crate::dssp::assign_structure(p)?;
    a.acc = crate::surface::accessibility_cpu(p, threads, kern);
    Ok(a)
}

pub fn render(p: &Protein, a: &Assignment, fmt: Format, date: &str, entry: &str) -> Result<Vec<u8>> {
    match fmt {
        Format::Dssp => crate::output::write_dssp(p, a, date),
        Format::Mmcif => Ok(crate::cifout::write_cif(p, a, entry)),
    }
}

pub fn write_out(path: &Path, bytes: &[u8]) -> Result<()> {
    let name = path.to_string_lossy();
    if name.ends_with(".bz2") {
        return err("bzip2 compressed output is not supported by this build");
    }
    let data;
    let out: &[u8] = if name.ends_with(".gz") {
        data = crate::gz::gzip_stored(bytes);
        &data
    } else {
        bytes
    };
    std::fs::write(path, out).map_err(|_| DsspError("could not create output file".into()))
}

pub fn entry_name(path: &Path) -> String {
    let f = path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let f = strip_gz(&f).to_string();
    for ext in [".pdb", ".ent", ".cif", ".mmcif", ".brk"] {
        if f.to_ascii_lowercase().ends_with(ext) {
            return f[..f.len() - ext.len()].to_string();
        }
    }
    f
}

const INPUT_EXT: [&str; 5] = [".pdb", ".ent", ".cif", ".mmcif", ".brk"];

fn is_structure_file(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    let l = strip_gz(&l);
    INPUT_EXT.iter().any(|e| l.ends_with(e))
}

/// Inputs for batch mode: a directory (structure files inside, sorted by
/// name) or a list file (one path per line; relative paths are resolved
/// against the list's directory; '#' comments allowed).
pub fn batch_inputs(input: &Path) -> Result<Option<Vec<PathBuf>>> {
    if input.is_dir() {
        let mut v: Vec<PathBuf> = std::fs::read_dir(input)
            .map_err(|e| DsspError(format!("cannot read directory: {e}")))?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.is_file() && is_structure_file(&p.to_string_lossy()))
            .collect();
        v.sort();
        return Ok(Some(v));
    }
    let l = input.to_string_lossy().to_ascii_lowercase();
    if l.ends_with(".list") || l.ends_with(".lst") || l.ends_with(".txt") {
        let text = std::fs::read_to_string(input).map_err(|_| DsspError("No such file".into()))?;
        let base = input.parent().map(|p| p.to_path_buf()).unwrap_or_default();
        let v = text
            .lines()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty() && !s.starts_with('#'))
            .map(|s| {
                let p = PathBuf::from(s);
                if p.is_absolute() {
                    p
                } else {
                    base.join(p)
                }
            })
            .collect();
        return Ok(Some(v));
    }
    Ok(None)
}

pub struct BatchReport {
    pub ok: usize,
    pub failed: Vec<(PathBuf, String)>,
    pub device: String,
}

pub fn output_name(input: &Path, outdir: &Path, fmt: Format) -> PathBuf {
    let stem = entry_name(input);
    outdir.join(match fmt {
        Format::Dssp => format!("{stem}.dssp"),
        Format::Mmcif => format!("{stem}.dssp.cif"),
    })
}

/// Batch run on the CPU: files are processed in parallel (largest first),
/// each file single-threaded. Workers block only on a mutex-free atomic
/// counter, so oversubscribed runs (more threads than cores) cannot livelock.
pub fn run_batch_cpu(files: &[PathBuf], outdir: &Path, opts: &Opts, kern: Kernel) -> BatchReport {
    let date = crate::output::local_date();
    let mut order: Vec<(u64, usize)> =
        files.iter().enumerate().map(|(i, f)| (std::fs::metadata(f).map(|m| m.len()).unwrap_or(0), i)).collect();
    order.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let next = AtomicUsize::new(0);
    let failed = Mutex::new(Vec::new());
    let okc = AtomicUsize::new(0);
    let threads = opts.threads.max(1).min(files.len().max(1));
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut sc = crate::surface::Scratch::default();
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= order.len() {
                        break;
                    }
                    let f = &files[order[k].1];
                    let r = (|| -> Result<()> {
                        let t = std::time::Instant::now();
                        let data = load(f)?;
                        prof::add(0, t);
                        let t = std::time::Instant::now();
                        let p = parse(&data, f)?;
                        prof::add(1, t);
                        let t = std::time::Instant::now();
                        let mut a = crate::dssp::assign_structure(&p)?;
                        prof::add(2, t);
                        let t = std::time::Instant::now();
                        a.acc = crate::surface::accessibility_cpu_with_scratch(&p, 1, kern, &mut sc);
                        prof::add(3, t);
                        let t = std::time::Instant::now();
                        let out = render(&p, &a, opts.format, &date, &entry_name(f))?;
                        prof::add(4, t);
                        let t = std::time::Instant::now();
                        let r = write_out(&output_name(f, outdir, opts.format), &out);
                        prof::add(5, t);
                        r
                    })();
                    match r {
                        Ok(()) => {
                            okc.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(e) => failed.lock().unwrap().push((f.clone(), e.0)),
                    }
                }
            });
        }
    });
    let mut failed = failed.into_inner().unwrap();
    failed.sort();
    BatchReport { ok: okc.into_inner(), failed, device: format!("cpu:{}x{}", threads, kern.name()) }
}

/// single structure (CPU threads used inside the accessibility pass)
pub fn compute_single(p: Protein, opts: &Opts, kern: Kernel) -> Result<(Protein, Assignment)> {
    let p = if opts.device != Device::Cpu {
        match crate::gpu::compute_one(p, opts, kern)? {
            Ok(done) => return Ok(done),
            Err(p) => p,
        }
    } else {
        p
    };
    let a = compute_cpu(&p, opts.threads, kern)?;
    Ok((p, a))
}

pub fn run_batch(files: &[PathBuf], outdir: &Path, opts: &Opts, kern: Kernel) -> BatchReport {
    if opts.device != Device::Cpu {
        if let Some(rep) = crate::gpu::run_batch(files, outdir, opts, kern) {
            return rep;
        }
    }
    run_batch_cpu(files, outdir, opts, kern)
}

/// opt-in stage timing (DSSP_FAST_PROFILE=1), summed over worker threads
pub mod prof {
    use std::sync::atomic::{AtomicU64, Ordering};
    const N: usize = 12;
    static NS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
    pub const NAMES: [&str; N] = [
        "load", "parse", "hbond+ss", "accessibility", "render", "write", "gpu", "prep", "gpu pack", "gpu hbond", "gpu acc", "gpu idle",
    ];
    pub fn enabled() -> bool {
        static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *E.get_or_init(|| std::env::var_os("DSSP_FAST_PROFILE").is_some())
    }
    #[inline]
    pub fn add(k: usize, t: std::time::Instant) {
        if enabled() {
            NS[k].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
    pub fn report() {
        if enabled() {
            for k in 0..N {
                let v = NS[k].load(Ordering::Relaxed);
                if v > 0 {
                    eprintln!("profile {:>14}: {:9.3} thread-s", NAMES[k], v as f64 * 1e-9);
                }
            }
        }
    }
}
