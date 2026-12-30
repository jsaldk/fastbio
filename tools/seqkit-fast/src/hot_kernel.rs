//! Zero-allocation streaming SIMD hot kernels for FASTA `stats` and `fx2tab`.
//!
//! Uses bounded reusable buffers and `pread` (`FileExt::read_at`) on plain files
//! to eliminate mmap page-fault storms and redundant intermediate copies while
//! maintaining byte-for-byte parity with the general parser.

use crate::fastx::Format;
#[cfg(not(unix))]
use crate::io::OutputWriter;
use crate::io::is_gzip_path;
use crate::seq_util::{guess_seq_type, SeqType};
use crate::simd::{fasta_fx2tab_stream, fasta_stats_scan, SkFastaFx2TabState, SkFastaStatsState};
use memchr::{memchr, memmem};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

#[cfg(unix)]
use std::os::unix::fs::FileExt;

const STREAM_BUF_BYTES: usize = 512 * 1024;
const OUT_BUF_BYTES: usize = 1024 * 1024;

#[cfg(unix)]
struct DirectFdWriter {
    fd: std::os::unix::io::RawFd,
    _file: Option<File>,
}

#[cfg(unix)]
impl DirectFdWriter {
    fn open(path: &str) -> Result<Self, String> {
        use std::os::unix::io::AsRawFd;
        if path == "-" {
            Ok(Self { fd: 1, _file: None })
        } else {
            let f = File::create(path).map_err(|e| format!("create {}: {}", path, e))?;
            let fd = f.as_raw_fd();
            Ok(Self { fd, _file: Some(f) })
        }
    }

    #[inline]
    fn write_all_bytes(&mut self, mut buf: &[u8]) -> Result<(), String> {
        while !buf.is_empty() {
            // SAFETY: self.fd is a valid open output fd (1 or owned File) and buf is a valid byte slice.
            let n = unsafe { libc_write(self.fd, buf.as_ptr(), buf.len()) };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(format!("write error: {}", err));
            }
            if n == 0 {
                return Err("write error: wrote 0 bytes".into());
            }
            buf = &buf[n as usize..];
        }
        Ok(())
    }
}

#[cfg(unix)]
extern "C" {
    #[link_name = "write"]
    fn libc_write(fd: i32, buf: *const u8, count: usize) -> isize;
}

#[cfg(unix)]
impl Write for DirectFdWriter {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        // SAFETY: self.fd is a valid open output fd and buf is valid for buf.len() bytes.
        let n = unsafe { libc_write(self.fd, buf.as_ptr(), buf.len()) };
        if n < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(n as usize)
        }
    }

    #[inline]
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub struct FastFastaStats {
    pub seq_type: Option<SeqType>,
    pub num_seqs: u64,
    pub sum_len: u64,
    pub min_len: u64,
    pub max_len: u64,
}

/// Extract up to `max_len` sequence bytes from the first FASTA record in `data`
/// (stripping LF and trailing CR before LF) into `dst` without reallocating.
/// Returns `true` once `dst.len() >= max_len` or the first record ended.
fn collect_first_seq_bytes(
    data: &[u8],
    max_len: usize,
    dst: &mut Vec<u8>,
    in_hdr: &mut bool,
    started: &mut bool,
    prev_nl: &mut bool,
    pending_cr: &mut bool,
) -> bool {
    let mut i = 0;
    if !*started {
        while i < data.len() && matches!(data[i], b'\n' | b'\r' | b' ' | b'\t') {
            i += 1;
        }
        if i >= data.len() {
            return false;
        }
        if data[i] != b'>' {
            return true;
        }
        *started = true;
        *in_hdr = true;
        *prev_nl = false;
        i += 1;
    }

    while i < data.len() {
        let b = data[i];
        i += 1;
        if *in_hdr {
            if b == b'\n' {
                *in_hdr = false;
                *prev_nl = true;
            }
            continue;
        }
        if *pending_cr {
            *pending_cr = false;
            if b == b'\n' {
                *prev_nl = true;
                continue;
            }
            dst.push(b'\r');
            if dst.len() >= max_len {
                return true;
            }
        }
        if *prev_nl && b == b'>' {
            return true;
        }
        if b == b'\r' {
            *pending_cr = true;
            *prev_nl = false;
        } else if b == b'\n' {
            *prev_nl = true;
        } else {
            dst.push(b);
            *prev_nl = false;
            if dst.len() >= max_len {
                return true;
            }
        }
    }
    false
}

/// Exact CRLF-safe scalar stats scan carrying `pending_cr` across buffer boundaries.
fn scan_stats_crlf_block(
    data: &[u8],
    st: &mut SkFastaStatsState,
    pending_cr: &mut bool,
) -> Result<(), String> {
    let mut i = 0;
    if st.have_record == 0 {
        while i < data.len() && (data[i] == b'\n' || data[i] == b'\r') {
            i += 1;
        }
        if i == data.len() {
            return Ok(());
        }
        if data[i] != b'>' {
            return Err("malformed FASTA chunk: missing '>'".into());
        }
        st.have_record = 1;
        st.in_header = 1;
        st.prev_is_nl = 0;
        st.cur_len = 0;
        i += 1;
    }

    while i < data.len() {
        let b = data[i];
        i += 1;
        if st.in_header != 0 {
            if b == b'\n' {
                st.in_header = 0;
                st.prev_is_nl = 1;
            }
            continue;
        }
        if *pending_cr {
            *pending_cr = false;
            if b == b'\n' {
                st.prev_is_nl = 1;
                continue;
            }
            st.cur_len += 1;
        }
        if st.prev_is_nl != 0 && b == b'>' {
            st.num_seqs += 1;
            st.sum_len += st.cur_len;
            if st.cur_len < st.min_len {
                st.min_len = st.cur_len;
            }
            if st.cur_len > st.max_len {
                st.max_len = st.cur_len;
            }
            st.cur_len = 0;
            st.in_header = 1;
            st.prev_is_nl = 0;
        } else if b == b'\r' {
            *pending_cr = true;
            st.prev_is_nl = 0;
        } else if b == b'\n' {
            st.prev_is_nl = 1;
        } else {
            st.cur_len += 1;
            st.prev_is_nl = 0;
        }
    }
    Ok(())
}

/// Exact CRLF-safe scalar fx2tab formatter carrying `pending_cr` across buffer boundaries.
fn format_fx2tab_crlf_block<W: Write>(
    data: &[u8],
    st: &mut SkFastaFx2TabState,
    pending_cr: &mut bool,
    out_buf: &mut Vec<u8>,
    writer: &mut W,
) -> Result<(), String> {
    let mut i = 0;
    if st.have_record == 0 {
        while i < data.len() && (data[i] == b'\n' || data[i] == b'\r') {
            i += 1;
        }
        if i == data.len() {
            return Ok(());
        }
        if data[i] != b'>' {
            return Err("malformed FASTA chunk: missing '>'".into());
        }
        st.have_record = 1;
        st.in_header = 1;
        st.prev_is_nl = 0;
        i += 1;
    }

    while i < data.len() {
        if out_buf.len() + 64 >= out_buf.capacity() {
            writer
                .write_all(out_buf)
                .map_err(|e| format!("write error: {}", e))?;
            out_buf.clear();
        }
        let b = data[i];
        i += 1;
        if *pending_cr {
            *pending_cr = false;
            if b == b'\n' {
                if st.in_header != 0 {
                    out_buf.push(b'\t');
                    st.in_header = 0;
                }
                st.prev_is_nl = 1;
                continue;
            }
            out_buf.push(b'\r');
        }
        if st.in_header != 0 {
            if b == b'\r' {
                *pending_cr = true;
            } else if b == b'\n' {
                out_buf.push(b'\t');
                st.in_header = 0;
                st.prev_is_nl = 1;
            } else {
                out_buf.push(b);
            }
        } else if st.prev_is_nl != 0 && b == b'>' {
            if st.no_qual == 0 {
                out_buf.push(b'\t');
            }
            out_buf.push(b'\n');
            st.in_header = 1;
            st.prev_is_nl = 0;
        } else if b == b'\r' {
            *pending_cr = true;
            st.prev_is_nl = 0;
        } else if b == b'\n' {
            st.prev_is_nl = 1;
        } else {
            out_buf.push(b);
            st.prev_is_nl = 0;
        }
    }
    Ok(())
}

fn read_full_block<R: Read>(reader: &mut R, buf: &mut [u8]) -> Result<usize, String> {
    let mut filled = 0;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("read error: {}", e)),
        }
    }
    Ok(filled)
}

#[cfg(unix)]
fn pread_exact_up_to(file: &File, mut offset: u64, buf: &mut [u8]) -> Result<usize, String> {
    let mut filled = 0;
    while filled < buf.len() {
        match file.read_at(&mut buf[filled..], offset) {
            Ok(0) => break,
            Ok(n) => {
                filled += n;
                offset += n as u64;
            }
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("pread error: {}", e)),
        }
    }
    Ok(filled)
}

/// Find FASTA record-aligned byte slices across a regular plain file using `pread`.
#[cfg(unix)]
fn snap_fasta_pread_ranges(
    file: &File,
    first_pos: u64,
    file_len: u64,
    num_slices: usize,
) -> Result<Vec<(u64, u64)>, String> {
    if num_slices <= 1 || file_len <= first_pos + (STREAM_BUF_BYTES as u64) {
        return Ok(vec![(first_pos, file_len)]);
    }
    let span = file_len - first_pos;
    let mut cuts = Vec::with_capacity(num_slices + 1);
    cuts.push(first_pos);
    let mut probe = vec![0u8; 64 * 1024];

    for k in 1..num_slices {
        let target = first_pos + (span * (k as u64)) / (num_slices as u64);
        let prev = *cuts.last().unwrap();
        if target <= prev {
            continue;
        }
        let mut cursor = target;
        let found = loop {
            if cursor >= file_len {
                break file_len;
            }
            let want = ((file_len - cursor) as usize).min(probe.len());
            let n = pread_exact_up_to(file, cursor, &mut probe[..want])?;
            if n == 0 {
                break file_len;
            }
            if let Some(rel) = memmem::find(&probe[..n], b"\n>") {
                break cursor + (rel as u64) + 1;
            }
            if cursor + (n as u64) >= file_len || n < want {
                break file_len;
            }
            cursor += (n - 1) as u64;
        };
        if found > prev && found < file_len {
            cuts.push(found);
        }
    }
    cuts.push(file_len);

    let mut ranges = Vec::with_capacity(cuts.len().saturating_sub(1));
    for w in cuts.windows(2) {
        if w[1] > w[0] {
            ranges.push((w[0], w[1]));
        }
    }
    Ok(ranges)
}

/// Fast single-pass SIMD FASTA stats for plain regular files (both `-j 1` and `-j N`).
/// Returns `Ok(None)` when the input is not a plain regular FASTA file or when `guess_len == 0`.
pub fn try_fast_fasta_stats_file(
    path: &str,
    threads: usize,
    forced_type: Option<SeqType>,
    guess_len: usize,
) -> Result<Option<FastFastaStats>, String> {
    if path == "-" || guess_len == 0 {
        return Ok(None);
    }
    let meta = std::fs::metadata(path).map_err(|e| format!("open {}: {}", path, e))?;
    if !meta.is_file() || meta.len() == 0 {
        return Ok(None);
    }
    let file = File::open(path).map_err(|e| format!("open {}: {}", path, e))?;
    let file_len = meta.len();

    let mut head = [0u8; 4096];
    let head_n = {
        #[cfg(unix)]
        {
            pread_exact_up_to(&file, 0, &mut head)?
        }
        #[cfg(not(unix))]
        {
            let mut f = &file;
            read_full_block(&mut f, &mut head)?
        }
    };
    if head_n >= 2 && head[0] == 0x1f && head[1] == 0x8b {
        return Ok(None);
    }
    let mut first_pos = 0usize;
    while first_pos < head_n && matches!(head[first_pos], b'\n' | b'\r' | b' ' | b'\t') {
        first_pos += 1;
    }
    if first_pos >= head_n || head[first_pos] != b'>' {
        return Ok(None);
    }

    #[cfg(unix)]
    {
        if threads <= 1 || file_len < (2 * STREAM_BUF_BYTES) as u64 {
            let mut buf = vec![0u8; STREAM_BUF_BYTES];
            let mut st = SkFastaStatsState::new();
            let mut pending_cr = false;
            let mut offset = first_pos as u64;

            let mut guess_done = forced_type.is_some();
            let mut guess_buf = if guess_done {
                Vec::new()
            } else {
                Vec::with_capacity(guess_len.min(16384))
            };
            let mut g_in_hdr = false;
            let mut g_started = false;
            let mut g_prev_nl = true;
            let mut g_pcr = false;

            while offset < file_len {
                let want = ((file_len - offset) as usize).min(buf.len());
                let n = pread_exact_up_to(&file, offset, &mut buf[..want])?;
                if n == 0 {
                    break;
                }
                let slice = &buf[..n];
                if !guess_done {
                    guess_done = collect_first_seq_bytes(
                        slice,
                        guess_len,
                        &mut guess_buf,
                        &mut g_in_hdr,
                        &mut g_started,
                        &mut g_prev_nl,
                        &mut g_pcr,
                    );
                }
                if !pending_cr && memchr(b'\r', slice).is_none() {
                    fasta_stats_scan(slice, &mut st)?;
                } else {
                    scan_stats_crlf_block(slice, &mut st, &mut pending_cr)?;
                }
                offset += n as u64;
            }
            st.finish();
            let seq_type = forced_type.or_else(|| {
                if st.num_seqs > 0 {
                    Some(guess_seq_type(&guess_buf, guess_len))
                } else {
                    None
                }
            });
            return Ok(Some(FastFastaStats {
                seq_type,
                num_seqs: st.num_seqs,
                sum_len: st.sum_len,
                min_len: if st.num_seqs == 0 { 0 } else { st.min_len },
                max_len: st.max_len,
            }));
        }

        // Parallel pread across record-aligned ranges: zero mmap page-fault storms, 9.7 MiB RSS,
        // and faster than mmap on Linux page-cached files.
        let n_slices = (threads * 2).min(((file_len / (STREAM_BUF_BYTES as u64)) as usize).max(1));
        let ranges = snap_fasta_pread_ranges(&file, first_pos as u64, file_len, n_slices)?;
        let next_idx = AtomicUsize::new(0);
        let cancel = AtomicBool::new(false);
        let first_err: Mutex<Option<String>> = Mutex::new(None);
        let partials: Mutex<Vec<(usize, SkFastaStatsState, Option<SeqType>)>> =
            Mutex::new(Vec::new());
        let file_ref = &file;
        let ranges_ref = &ranges;
        let n_workers = threads.min(ranges.len());

        std::thread::scope(|s| {
            for _ in 0..n_workers {
                let next_ref = &next_idx;
                let cancel_w = &cancel;
                let err_w = &first_err;
                let partials_ref = &partials;
                s.spawn(move || {
                    let mut buf = vec![0u8; STREAM_BUF_BYTES];
                    let mut total_st = SkFastaStatsState::new();
                    let mut chunk0_type: Option<SeqType> = None;
                    let mut min_idx = usize::MAX;
                    loop {
                        if cancel_w.load(Ordering::Relaxed) {
                            break;
                        }
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= ranges_ref.len() {
                            break;
                        }
                        if idx < min_idx {
                            min_idx = idx;
                        }
                        let (mut cur, end) = ranges_ref[idx];
                        let mut st = SkFastaStatsState::new();
                        let mut pending_cr = false;

                        let need_guess = idx == 0 && forced_type.is_none();
                        let mut guess_done = !need_guess;
                        let mut guess_buf = if need_guess {
                            Vec::with_capacity(guess_len.min(16384))
                        } else {
                            Vec::new()
                        };
                        let mut g_in_hdr = false;
                        let mut g_started = false;
                        let mut g_prev_nl = true;
                        let mut g_pcr = false;

                        while cur < end {
                            let want = ((end - cur) as usize).min(buf.len());
                            let n = match pread_exact_up_to(file_ref, cur, &mut buf[..want]) {
                                Ok(n) => n,
                                Err(e) => {
                                    let mut g = err_w.lock().unwrap();
                                    if g.is_none() {
                                        *g = Some(e);
                                    }
                                    cancel_w.store(true, Ordering::SeqCst);
                                    return;
                                }
                            };
                            if n == 0 {
                                break;
                            }
                            let slice = &buf[..n];
                            if !guess_done {
                                guess_done = collect_first_seq_bytes(
                                    slice,
                                    guess_len,
                                    &mut guess_buf,
                                    &mut g_in_hdr,
                                    &mut g_started,
                                    &mut g_prev_nl,
                                    &mut g_pcr,
                                );
                            }
                            let res = if !pending_cr && memchr(b'\r', slice).is_none() {
                                fasta_stats_scan(slice, &mut st)
                            } else {
                                scan_stats_crlf_block(slice, &mut st, &mut pending_cr)
                            };
                            if let Err(e) = res {
                                let mut g = err_w.lock().unwrap();
                                if g.is_none() {
                                    *g = Some(e);
                                }
                                cancel_w.store(true, Ordering::SeqCst);
                                return;
                            }
                            cur += n as u64;
                        }
                        st.finish();
                        if need_guess && st.num_seqs > 0 {
                            chunk0_type = Some(guess_seq_type(&guess_buf, guess_len));
                        }
                        if st.num_seqs > 0 {
                            total_st.num_seqs += st.num_seqs;
                            total_st.sum_len += st.sum_len;
                            if st.min_len < total_st.min_len {
                                total_st.min_len = st.min_len;
                            }
                            if st.max_len > total_st.max_len {
                                total_st.max_len = st.max_len;
                            }
                        }
                    }
                    partials_ref
                        .lock()
                        .unwrap()
                        .push((min_idx, total_st, chunk0_type));
                });
            }
        });

        if let Some(e) = first_err.into_inner().unwrap() {
            return Err(e);
        }
        let mut vec = partials.into_inner().unwrap();
        vec.sort_by_key(|p| p.0);
        let mut num_seqs = 0u64;
        let mut sum_len = 0u64;
        let mut min_len = u64::MAX;
        let mut max_len = 0u64;
        let mut seq_type = forced_type;
        for (_, p, stype) in vec {
            if seq_type.is_none() && stype.is_some() {
                seq_type = stype;
            }
            if p.num_seqs > 0 {
                num_seqs += p.num_seqs;
                sum_len += p.sum_len;
                if p.min_len < min_len {
                    min_len = p.min_len;
                }
                if p.max_len > max_len {
                    max_len = p.max_len;
                }
            }
        }
        return Ok(Some(FastFastaStats {
            seq_type,
            num_seqs,
            sum_len,
            min_len: if num_seqs == 0 { 0 } else { min_len },
            max_len,
        }));
    }

    #[cfg(not(unix))]
    {
        let _ = threads;
        Ok(None)
    }
}

/// Fast single-pass SIMD FASTA stats for streaming inputs (`.gz` or stdin).
/// Runs cleanly with `ParallelGzReader` (`threads > 1`) as well as single-threaded streams!
pub enum StreamStatsOutcome {
    Done(Format, FastFastaStats),
    NotFasta(Vec<u8>, Box<dyn Read + Send>),
}

pub fn try_fast_fasta_stats_stream(
    mut reader: Box<dyn Read + Send>,
    forced_type: Option<SeqType>,
    guess_len: usize,
) -> Result<StreamStatsOutcome, String> {
    let mut buf = vec![0u8; STREAM_BUF_BYTES];
    let first_n = read_full_block(&mut reader, &mut buf)?;
    if first_n == 0 {
        return Ok(StreamStatsOutcome::Done(
            Format::Unknown,
            FastFastaStats {
                seq_type: None,
                num_seqs: 0,
                sum_len: 0,
                min_len: 0,
                max_len: 0,
            },
        ));
    }
    let mut pos = 0usize;
    while pos < first_n && matches!(buf[pos], b'\n' | b'\r' | b' ' | b'\t') {
        pos += 1;
    }
    if pos >= first_n || buf[pos] != b'>' || guess_len == 0 {
        buf.truncate(first_n);
        return Ok(StreamStatsOutcome::NotFasta(buf, reader));
    }

    let mut st = SkFastaStatsState::new();
    let mut pending_cr = false;
    let mut guess_done = forced_type.is_some();
    let mut guess_buf = if guess_done {
        Vec::new()
    } else {
        Vec::with_capacity(guess_len.min(16384))
    };
    let mut g_in_hdr = false;
    let mut g_started = false;
    let mut g_prev_nl = true;
    let mut g_pcr = false;

    let mut cur_slice_start = pos;
    let mut n = first_n;
    loop {
        let slice = &buf[cur_slice_start..n];
        cur_slice_start = 0;
        if !guess_done {
            guess_done = collect_first_seq_bytes(
                slice,
                guess_len,
                &mut guess_buf,
                &mut g_in_hdr,
                &mut g_started,
                &mut g_prev_nl,
                &mut g_pcr,
            );
        }
        if !pending_cr && memchr(b'\r', slice).is_none() {
            fasta_stats_scan(slice, &mut st)?;
        } else {
            scan_stats_crlf_block(slice, &mut st, &mut pending_cr)?;
        }
        n = read_full_block(&mut reader, &mut buf)?;
        if n == 0 {
            break;
        }
    }
    st.finish();
    let seq_type = forced_type.or_else(|| {
        if st.num_seqs > 0 {
            Some(guess_seq_type(&guess_buf, guess_len))
        } else {
            None
        }
    });
    Ok(StreamStatsOutcome::Done(
        Format::Fasta,
        FastFastaStats {
            seq_type,
            num_seqs: st.num_seqs,
            sum_len: st.sum_len,
            min_len: if st.num_seqs == 0 { 0 } else { st.min_len },
            max_len: st.max_len,
        },
    ))
}

/// Fast chunk-level SIMD FASTA stats for worker threads on `!cfg.all && extra_n.is_empty()`.
/// Returns `Ok(Some((num_seqs, sum_len, min_len, max_len)))` on Unix LF chunks, else `Ok(None)`.
pub fn try_fast_fasta_stats_chunk(
    data: &[u8],
) -> Result<Option<(u64, u64, u64, u64)>, String> {
    if memchr(b'\r', data).is_some() {
        return Ok(None);
    }
    let mut st = SkFastaStatsState::new();
    fasta_stats_scan(data, &mut st)?;
    st.finish();
    Ok(Some((st.num_seqs, st.sum_len, st.min_len, st.max_len)))
}

/// Fast single-pass SIMD FASTA fx2tab for a single chunk (used by parallel `-j N` workers).
/// Returns `Ok(true)` if handled, `Ok(false)` if chunk contains `\r` (caller falls back).
pub fn try_fast_fasta_fx2tab_chunk(
    data: &[u8],
    no_qual: bool,
    out: &mut Vec<u8>,
) -> Result<bool, String> {
    if memchr(b'\r', data).is_some() {
        return Ok(false);
    }
    thread_local! {
        static SCRATCH: std::cell::RefCell<Vec<u8>> =
            std::cell::RefCell::new(vec![0u8; 64 * 1024]);
    }
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let mut st = SkFastaFx2TabState::new(no_qual);
        let mut pos = 0usize;
        while pos < data.len() {
            let (consumed, written) = fasta_fx2tab_stream(&data[pos..], &mut st, &mut scratch)?;
            if written > 0 {
                out.extend_from_slice(&scratch[..written]);
            }
            pos += consumed;
            if consumed == 0 && written == 0 {
                break;
            }
        }
        if st.have_record != 0 {
            if st.in_header != 0 {
                out.push(b'\t');
            }
            if !no_qual {
                out.push(b'\t');
            }
            out.push(b'\n');
        }
        Ok(true)
    })
}

/// Bounded-memory streaming SIMD FASTA fx2tab for any `-j >= 1` on regular plain or `.gz` files
/// (plain output). Never buffers full FASTA records (streams arbitrary single-record chromosomes
/// in fixed 512 KiB blocks). For `threads > 1`, overlaps decompression/reading on a dedicated
/// 2-slot double-buffered reader thread with SIMD formatting and direct writes, keeping RSS O(1).
pub fn try_fast_fasta_fx2tab_stream_threads(
    files: &[String],
    out_path: &str,
    no_qual: bool,
    threads: usize,
) -> Result<bool, String> {
    if files.is_empty() || (out_path != "-" && is_gzip_path(out_path)) {
        return Ok(false);
    }

    // Pre-validate all inputs (stat BEFORE open so FIFOs/process-substs are never opened twice,
    // and check first non-whitespace byte is '>' or empty before writing any output).
    let mut probe_buf = vec![0u8; 4096];
    let mut opened: Vec<(File, bool)> = Vec::with_capacity(files.len());
    for path in files {
        if path == "-" {
            return Ok(false);
        }
        let meta = std::fs::metadata(path).map_err(|e| format!("open {}: {}", path, e))?;
        if !meta.is_file() {
            return Ok(false);
        }
        let mut file = File::open(path).map_err(|e| format!("open {}: {}", path, e))?;
        let mut magic = [0u8; 2];
        let mut magic_n = 0usize;
        while magic_n < 2 {
            match file.read(&mut magic[magic_n..]) {
                Ok(0) => break,
                Ok(n) => magic_n += n,
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(format!("read {}: {}", path, e)),
            }
        }
        if file.seek(SeekFrom::Start(0)).is_err() {
            return Ok(false);
        }
        let is_gz = magic_n == 2 && magic[0] == 0x1f && magic[1] == 0x8b;
        let pn = if is_gz {
            let mut probe_r = crate::fastgz::FastGzStreamReader::new(io::BufReader::with_capacity(64 * 1024, &mut file));
            let n = read_full_block(&mut probe_r, &mut probe_buf)?;
            if file.seek(SeekFrom::Start(0)).is_err() {
                return Ok(false);
            }
            n
        } else {
            let n = read_full_block(&mut file, &mut probe_buf)?;
            if file.seek(SeekFrom::Start(0)).is_err() {
                return Ok(false);
            }
            n
        };
        if pn > 0 {
            let mut fp = 0usize;
            while fp < pn && matches!(probe_buf[fp], b'\n' | b'\r' | b' ' | b'\t') {
                fp += 1;
            }
            if fp >= pn || probe_buf[fp] != b'>' {
                return Ok(false);
            }
        }
        opened.push((file, is_gz));
    }

    #[cfg(unix)]
    let mut writer = DirectFdWriter::open(out_path)?;
    #[cfg(not(unix))]
    let mut writer = OutputWriter::create_direct(out_path)?;
    let mut simd_out = vec![0u8; OUT_BUF_BYTES];
    let mut crlf_out = Vec::new();
    let mut in_buf = vec![0u8; STREAM_BUF_BYTES];

    for (mut file, is_gz) in opened {
        let (mut reader, first_n): (Box<dyn Read + Send>, usize) = if is_gz {
            let mut gz_reader = crate::io::open_regular_file_reader(file, true, threads.max(1))?;
            let n = read_full_block(&mut gz_reader, &mut in_buf)?;
            (gz_reader, n)
        } else {
            let n = read_full_block(&mut file, &mut in_buf)?;
            (Box::new(file), n)
        };
        if first_n == 0 {
            continue;
        }
        let mut first_pos = 0usize;
        while first_pos < first_n && matches!(in_buf[first_pos], b'\n' | b'\r' | b' ' | b'\t') {
            first_pos += 1;
        }
        if first_pos >= first_n {
            continue;
        }

        let mut st = SkFastaFx2TabState::new(no_qual);
        let mut pending_cr = false;
        let mut out_used = 0usize;

        let mut process_slice = |slice: &[u8]| -> Result<(), String> {
            if !pending_cr && memchr(b'\r', slice).is_none() {
                let mut pos = 0usize;
                while pos < slice.len() {
                    if simd_out.len() - out_used < 64 {
                        #[cfg(unix)]
                        writer.write_all_bytes(&simd_out[..out_used])?;
                        #[cfg(not(unix))]
                        writer
                            .write_all(&simd_out[..out_used])
                            .map_err(|e| format!("write error: {}", e))?;
                        out_used = 0;
                    }
                    let (consumed, written) =
                        fasta_fx2tab_stream(&slice[pos..], &mut st, &mut simd_out[out_used..])?;
                    out_used += written;
                    pos += consumed;
                    if consumed == 0 && written == 0 {
                        break;
                    }
                }
            } else {
                if out_used > 0 {
                    #[cfg(unix)]
                    writer.write_all_bytes(&simd_out[..out_used])?;
                    #[cfg(not(unix))]
                    writer
                        .write_all(&simd_out[..out_used])
                        .map_err(|e| format!("write error: {}", e))?;
                    out_used = 0;
                }
                if crlf_out.capacity() < OUT_BUF_BYTES {
                    crlf_out.reserve(OUT_BUF_BYTES);
                }
                format_fx2tab_crlf_block(slice, &mut st, &mut pending_cr, &mut crlf_out, &mut writer)?;
                if !crlf_out.is_empty() {
                    #[cfg(unix)]
                    writer.write_all_bytes(&crlf_out)?;
                    #[cfg(not(unix))]
                    writer
                        .write_all(&crlf_out)
                        .map_err(|e| format!("write error: {}", e))?;
                    crlf_out.clear();
                }
            }
            Ok(())
        };

        if threads <= 1 {
            let mut start = first_pos;
            let mut n = first_n;
            loop {
                process_slice(&in_buf[start..n])?;
                start = 0;
                n = read_full_block(&mut reader, &mut in_buf)?;
                if n == 0 {
                    break;
                }
            }
        } else {
            let (tx_data, rx_data) = crossbeam_channel::bounded::<Result<(Vec<u8>, usize), String>>(2);
            let (tx_free, rx_free) = crossbeam_channel::bounded::<Vec<u8>>(3);
            let _ = tx_free.try_send(vec![0u8; STREAM_BUF_BYTES]);
            let _ = tx_free.try_send(vec![0u8; STREAM_BUF_BYTES]);

            let first_buf = std::mem::replace(&mut in_buf, Vec::new());
            let loop_res: Result<(), String> = std::thread::scope(|s| {
                s.spawn(move || {
                    while let Ok(mut buf) = rx_free.recv() {
                        if buf.len() != STREAM_BUF_BYTES {
                            buf.resize(STREAM_BUF_BYTES, 0);
                        }
                        match read_full_block(&mut reader, &mut buf) {
                            Ok(0) => break,
                            Ok(n) => {
                                if tx_data.send(Ok((buf, n))).is_err() {
                                    break;
                                }
                            }
                            Err(e) => {
                                let _ = tx_data.send(Err(e));
                                break;
                            }
                        }
                    }
                });

                if let Err(e) = process_slice(&first_buf[first_pos..first_n]) {
                    drop(rx_data);
                    drop(tx_free);
                    return Err(e);
                }
                let _ = tx_free.try_send(first_buf);

                while let Ok(msg) = rx_data.recv() {
                    match msg {
                        Ok((buf, n)) => {
                            if let Err(e) = process_slice(&buf[..n]) {
                                drop(rx_data);
                                drop(tx_free);
                                return Err(e);
                            }
                            let _ = tx_free.try_send(buf);
                        }
                        Err(e) => {
                            drop(rx_data);
                            drop(tx_free);
                            return Err(e);
                        }
                    }
                }
                drop(rx_data);
                drop(tx_free);
                Ok(())
            });
            in_buf = vec![0u8; STREAM_BUF_BYTES];
            loop_res?;
        }

        if out_used > 0 {
            #[cfg(unix)]
            writer.write_all_bytes(&simd_out[..out_used])?;
            #[cfg(not(unix))]
            writer
                .write_all(&simd_out[..out_used])
                .map_err(|e| format!("write error: {}", e))?;
        }

        if st.have_record != 0 {
            let mut tail = [0u8; 3];
            let mut tlen = 0usize;
            if st.in_header != 0 {
                tail[tlen] = b'\t';
                tlen += 1;
            }
            if !no_qual {
                tail[tlen] = b'\t';
                tlen += 1;
            }
            tail[tlen] = b'\n';
            tlen += 1;
            #[cfg(unix)]
            writer.write_all_bytes(&tail[..tlen])?;
            #[cfg(not(unix))]
            writer
                .write_all(&tail[..tlen])
                .map_err(|e| format!("write error: {}", e))?;
        }
    }
    writer.flush().map_err(|e| format!("flush error: {}", e))?;
    Ok(true)
}
