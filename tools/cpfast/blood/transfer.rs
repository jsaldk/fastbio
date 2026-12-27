// Linux x86-64 regular files. Build directly with rustc, without Cargo dependencies.
// Both strategies share the publication protocol, metadata checks and SHA-256 readback.
use std::env;
use std::ffi::{c_char, c_int, CString};
use std::fs::{self, File, Metadata, OpenOptions, Permissions};
use std::io::{Error, ErrorKind, Result};
use std::os::fd::{AsRawFd, IntoRawFd};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

const AT_FDCWD: i32 = -100;
const O_TMPFILE: i32 = 0x410000;
const AT_EMPTY_PATH: i32 = 0x1000;
const AT_SYMLINK_FOLLOW: i32 = 0x400;
const RENAME_NOREPLACE: u32 = 1;
const MIB: usize = 1 << 20;
const PORT: bool = cfg!(blood_backport);

#[link(name = "crypto")]
extern "C" {
    fn renameat2(a: i32, from: *const c_char, b: i32, to: *const c_char, flags: u32) -> i32;
    fn linkat(a: i32, from: *const c_char, b: i32, to: *const c_char, flags: i32) -> i32;
    fn flistxattr(fd: i32, list: *mut c_char, size: usize) -> isize;
    fn futimens(fd: i32, times: *const i64) -> i32;
    fn close(fd: i32) -> c_int;
    fn pread(fd: i32, buf: *mut u8, size: usize, offset: i64) -> isize;
    fn pwrite(fd: i32, buf: *const u8, size: usize, offset: i64) -> isize;
    fn copy_file_range(a: i32, r: *mut i64, b: i32, w: *mut i64, size: usize, flags: u32) -> isize;
    fn SHA256(input: *const u8, n: usize, digest: *mut u8) -> *mut u8;
}

fn ensure(ok: bool, msg: &'static str) -> Result<()> {
    if ok { Ok(()) } else { Err(Error::new(ErrorKind::InvalidData, msg)) }
}

fn check(rc: i32) -> Result<()> {
    if rc == 0 { Ok(()) } else { Err(Error::last_os_error()) }
}

fn same(a: &Metadata, b: &Metadata) -> bool {
    a.dev() == b.dev() && a.ino() == b.ino() && a.len() == b.len()
        && a.mode() == b.mode() && a.nlink() == b.nlink()
        && a.mtime() == b.mtime() && a.mtime_nsec() == b.mtime_nsec()
        && a.ctime() == b.ctime() && a.ctime_nsec() == b.ctime_nsec()
}

fn sha(data: &[u8]) -> Result<[u8; 32]> {
    let mut hash = [0; 32];
    let rc = unsafe { SHA256(data.as_ptr(), data.len(), hash.as_mut_ptr()) };
    ensure(!rc.is_null(), "SHA-256 unavailable")?;
    Ok(hash)
}

fn io_all(fd: i32, mut buf: &mut [u8], mut offset: u64, write: bool) -> Result<()> {
    while !buf.is_empty() {
        // Linux positional I/O borrows exactly the unprocessed portion.
        let n = unsafe {
            if write { pwrite(fd, buf.as_ptr(), buf.len(), offset as i64) }
            else { pread(fd, buf.as_mut_ptr(), buf.len(), offset as i64) }
        };
        if n < 0 {
            let e = Error::last_os_error();
            if e.kind() == ErrorKind::Interrupted { continue; }
            return Err(e);
        }
        ensure(n > 0, "zero progress")?;
        offset += n as u64;
        buf = &mut buf[n as usize..];
    }
    Ok(())
}

fn span(src: i32, dst: i32, mut pos: u64, end: u64, verify: bool) -> Result<()> {
    while !verify && pos < end {
        let (mut r, mut w) = (pos as i64, pos as i64);
        let n = unsafe { copy_file_range(src, &mut r, dst, &mut w, (end - pos) as usize, 0) };
        if n > 0 { pos += n as u64; continue; }
        if n == 0 { break; }
        let e = Error::last_os_error();
        match e.raw_os_error() {
            Some(4) => continue,
            Some(18 | 95 | 38 | 22 | 1) => break,
            _ => return Err(e),
        }
    }
    if pos == end { return Ok(()); }
    let block = if PORT { MIB } else { 128 * 1024 };
    let mut buf = vec![0; block.min((end - pos) as usize)];
    while pos < end {
        let n = buf.len().min((end - pos) as usize);
        let slice = &mut buf[..n];
        io_all(src, slice, pos, false)?;
        io_all(dst, slice, pos, true)?;
        if verify {
            let expected = sha(slice)?;
            io_all(dst, slice, pos, false)?;
            ensure(sha(slice)? == expected, "SHA-256 mismatch")?;
        }
        pos += n as u64;
    }
    Ok(())
}

fn copy(src: &File, dst: &File, size: u64, verify: bool, parallel: bool) -> Result<()> {
    let (a, b) = (src.as_raw_fd(), dst.as_raw_fd());
    if !parallel || size < 4 * MIB as u64 { return span(a, b, 0, size, verify); }
    let next = AtomicU64::new(0);
    let work = |i: u64| -> Result<()> {
        if PORT {
            let q = size / 4;
            return span(a, b, i * q, if i == 3 { size } else { (i + 1) * q }, verify);
        }
        loop {
            let step = 2 * MIB as u64;
            let pos = next.fetch_add(step, Ordering::Relaxed);
            if pos >= size { break; }
            span(a, b, pos, size.min(pos + step), verify)?;
        }
        Ok(())
    };
    thread::scope(|scope| {
        let workers: Vec<_> = (1..4).map(|i| {
            let job = &work;
            scope.spawn(move || job(i))
        }).collect();
        work(0)?;
        for w in workers { w.join().map_err(|_| Error::other("worker panicked"))??; }
        Ok(())
    })
}

fn publish(out: &File, parent: &File, leaf: &CString) -> Result<()> {
    let (fd, dir) = (out.as_raw_fd(), parent.as_raw_fd());
    let first = check(unsafe { linkat(fd, b"\0".as_ptr().cast(), dir, leaf.as_ptr(), AT_EMPTY_PATH) });
    match first {
        Err(e) if e.raw_os_error() == Some(2) => {
            let path = CString::new(format!("/proc/self/fd/{fd}"))?;
            check(unsafe { linkat(AT_FDCWD, path.as_ptr(), dir, leaf.as_ptr(), AT_SYMLINK_FOLLOW) })
        }
        result => result,
    }
}

fn run(src: &str, dst: &str, moving: bool, parallel: bool) -> Result<()> {
    ensure(!src.is_empty() && !dst.is_empty() && !dst.ends_with('/')
           && !src.contains(':') && !dst.contains(':'), "expected local regular files")?;
    let s = fs::symlink_metadata(src)?;
    ensure(s.is_file(), "not a regular file")?;
    if moving {
        let (a, b) = (CString::new(src)?, CString::new(dst)?);
        match check(unsafe { renameat2(AT_FDCWD, a.as_ptr(), AT_FDCWD, b.as_ptr(), RENAME_NOREPLACE) }) {
            Err(e) if e.raw_os_error() == Some(18) => (),
            result => return result,
        }
    }
    let input = OpenOptions::new().read(true).custom_flags(0x20000 | 0x800).open(src)?;
    ensure(same(&input.metadata()?, &s), "input changed")?;
    if moving {
        let count = unsafe { flistxattr(input.as_raw_fd(), std::ptr::null_mut(), 0) };
        ensure(count == 0 && s.nlink() == 1 && s.mode() & 0o7000 == 0, "unsafe copied move")?;
    }
    let path = Path::new(dst);
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let leaf = CString::new(path.file_name().ok_or_else(|| Error::other("missing file name"))?
                           .as_encoded_bytes())?;
    let parent = File::open(dir)?;
    let out = OpenOptions::new().read(true).write(true).mode(0o600)
        .custom_flags(O_TMPFILE).open(dir)?;
    copy(&input, &out, s.len(), moving, parallel)?;
    let times = [0i64, 1073741822, s.mtime(), s.mtime_nsec()];
    check(unsafe { futimens(out.as_raw_fd(), times.as_ptr()) })?;
    out.set_permissions(Permissions::from_mode(s.mode() & 0o777))?;
    if moving { out.sync_all()?; }
    let staged = out.metadata()?;
    ensure(staged.len() == s.len() && staged.mode() & 0o777 == s.mode() & 0o777, "incomplete stage")?;
    ensure(same(&fs::symlink_metadata(src)?, &s), "source changed")?;
    publish(&out, &parent, &leaf)?;
    if moving { parent.sync_all()?; }
    check(unsafe { close(out.into_raw_fd()) })?;
    if moving {
        let final_file = fs::symlink_metadata(dst)?;
        ensure(final_file.ino() == staged.ino() && final_file.dev() == staged.dev()
               && final_file.len() == s.len(), "destination changed")?;
        ensure(same(&fs::symlink_metadata(src)?, &s), "source changed")?;
        fs::remove_file(src)?;
    }
    Ok(())
}

fn main() {
    let args: Vec<_> = env::args().collect();
    let moving = cfg!(move_file);
    let parallel = args.len() == 4 && args[1] == "-j4";
    let i = if parallel { 2 } else { 1 };
    if args.len() != i + 2 || args[i].starts_with('-') || args[i+1].starts_with('-') {
        eprintln!("expected [-j4] SOURCE NEW_FILE (regular files only)");
        std::process::exit(2);
    }
    if let Err(e) = run(&args[i], &args[i+1], moving, parallel) {
        eprintln!("transfer failed: {e}, inspect both paths");
        std::process::exit(1);
    }
}
