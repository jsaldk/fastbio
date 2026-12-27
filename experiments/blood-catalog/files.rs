// Linux x86-64 experiment. Read immutable fixtures only.
#[path = "../../tools/fastmanifest/src/sha256.rs"]
mod sha256;
use sha256::Sha256;
use std::{env,fs,io,os::fd::AsRawFd,path::{Path, PathBuf}, process, slice};
use std::ffi::c_void;

extern "C" {
    fn mmap(p: *mut c_void, n: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
    fn munmap(p: *mut c_void, n: usize) -> i32;
}

fn inspect(path: &Path, needle: Option<&[u8]>) -> io::Result<(String, usize, Vec<String>)> {
    let file = fs::File::open(path)?;
    let len = file.metadata()?.len();
    if len > isize::MAX as u64 { return Err(io::Error::other("oversize")); }
    let n = len as usize;
    let mut sha = Sha256::new();
    let mut samples = Vec::new();
    let mut count = 0;
    if n > 0 {
        // The input fixture stays frozen until munmap. No slice escapes.
        let p = unsafe { mmap(std::ptr::null_mut(), n, 1, 2, file.as_raw_fd(), 0) };
        if p as isize == -1 || p.is_null() { return Err(io::Error::last_os_error()); }
        let bytes = unsafe { slice::from_raw_parts(p.cast::<u8>(), n) };
        sha.update(bytes);
        let elf = bytes.starts_with(b"\x7fELF");
        if let Some(key) = needle {
            for run in bytes.split(|&v| !(32..=126).contains(&v) && v != 9) {
                if run.len() >= 4 && run.windows(key.len()).any(|x| x.eq_ignore_ascii_case(key)) {
                    count += 1;
                    if count <= 5 {
                        let s = String::from_utf8_lossy(&run[..run.len().min(120)]);
                        samples.push(format!("{}{}", s, if run.len()>120 { "..." } else { "" }));
                    }
                }
            }
        }
        unsafe { munmap(p, n); }
        if needle.is_some() && elf { return Err(io::Error::other("ELF unsupported")); }
    }
    Ok((sha.finalize_hex(), count, samples))
}

fn manifest(root: &Path) -> io::Result<()> {
    use std::os::unix::fs::MetadataExt;
    if !root.symlink_metadata()?.is_dir() { return Err(io::Error::other("need directory")); }
    let mut dirs = vec![root.to_owned()];
    let mut paths: Vec<String> = vec![];
    while let Some(dir) = dirs.pop() {
        for entry in fs::read_dir(dir)? {
            let item = entry?;
            let ty = item.file_type()?;
            if ty.is_dir() { dirs.push(item.path()); }
            if ty.is_file() {
                paths.push(item.path().strip_prefix(root).unwrap().to_str()
                           .ok_or(io::Error::other("non-UTF8"))?.to_owned());
            }
        }
    }
    paths.sort();
    let mut out = String::from("size\tmtime_ns\tsha256\trelpath\n");
    for name in paths {
        let path = root.join(&name);
        let m = path.symlink_metadata()?;
        let ns = m.mtime() as i128 * 1_000_000_000 + m.mtime_nsec() as i128;
        let hash = inspect(&path, None)?.0;
        let escaped = name.replace('\\',"\\\\").replace('\t',"\\t").replace('\r',"\\r").replace('\n',"\\n");
        out.push_str(&format!("{}\t{ns}\t{hash}\t{escaped}\n", m.len()));
    }
    use std::io::Write;
    io::stdout().write_all(out.as_bytes())
}

fn main() -> io::Result<()> {
    let a: Vec<_> = env::args().skip(1).collect();
    if a.len()==4 && a[..3]==["hash","--threads","1"] {
        return manifest(Path::new(&a[3]));
    }
    if a.len()!=3 || a[0]!="--pattern" || a[1].is_empty() ||
       !a[1].bytes().all(|c| c.is_ascii_graphic() && c!=b'|' && c!=b',') { process::exit(2) }
    let path = PathBuf::from(&a[2]);
    if !path.symlink_metadata()?.is_file() { process::exit(2) }
    let (digest, leaks, samples) = inspect(&path, Some(a[1].as_bytes()))?;
    println!("SHA256         ELF64  EXTRA  LEAKS  PATH\n{}", "-".repeat(78));
    println!("{}   no     0      {leaks:<6} {}", &digest[..12], a[2]);
    for sample in samples { println!("  leak: {sample}"); }
    println!("\nsummary: files=1 symlinks_skipped=0 extra_ldd=0 leaks={leaks} status={}",
             if leaks==0 {"PASS"} else {"FAIL"});
    if leaks!=0 { process::exit(1); }
    Ok(())
}
