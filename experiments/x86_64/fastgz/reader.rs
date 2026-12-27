// Experimental private adapter for unbuffered File or first-use stdin only.
use std::os::fd::AsFd;
use std::os::fd::AsRawFd;

unsafe extern "C" {
    fn x64_fill_block(fd: i32, buf: *mut u8, capacity: usize, written: *mut usize) -> i32;
}

fn fill_fd(reader: &mut impl AsFd, buf: &mut Vec<u8>, target: usize) -> io::Result<usize> {
    buf.clear();
    buf.reserve(target);
    let mut filled = 0;
    let fd = reader.as_fd();
    // SAFETY: fd stays borrowed and the Vec owns at least target writable bytes.
    // The syscall loop only advances by completed reads in the remaining region.
    // It reports the initialized prefix even on a subsequent error.
    let rc = unsafe { x64_fill_block(fd.as_raw_fd(), buf.as_mut_ptr(), target, &mut filled) };
    assert!(filled <= target);
    // SAFETY: all bytes before filled were initialized by successful reads.
    unsafe { buf.set_len(filled) };
    if rc < 0 {
        return Err(io::Error::from_raw_os_error(-rc));
    }
    Ok(filled)
}

pub fn compress_fd<R: AsFd + Send, W: Write>(
    reader: R,
    writer: W,
    cfg: CompressConfig,
) -> io::Result<()> {
    compress_blocks(reader, writer, cfg, fill_fd)
}

#[cfg(test)]
fn compress_stream<R: Read + Send, W: Write>(
    reader: R,
    writer: W,
    cfg: CompressConfig,
) -> io::Result<()> {
    compress_blocks(reader, writer, cfg, read_chunk)
}
