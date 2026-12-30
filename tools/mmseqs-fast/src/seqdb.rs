//! In-memory sequence database (replaces MMseqs2 `createdb` + `DBReader`).
//!
//! Entry index == MMseqs2 DB key. `createdb` (default `--shuffle 1`) distributes FASTA
//! entries round-robin over 32 splits and renumbers keys in split order; use
//! [`SeqDb::createdb_shuffled`] to reproduce that key order (easy-search query and target
//! DBs). easy-cluster / easy-linclust use `--createdb-mode 1`, which forces no shuffle.
//!
//! Headers and parsed IDs live in flat byte buffers (`hdr_buf`/`hdr_off`, `id_buf`/`id_off`)
//! to avoid millions of per-sequence `String` heap allocations and slow teardown drops.

use crate::cluster::kmermatcher::{build_lut27, translate_aa_simd};
use crate::matrix::{SubMatrix, X};
use crate::util::{effective_threads, par_for, SendPtr};
use std::io::Read;
use std::mem::MaybeUninit;
use std::sync::OnceLock;

const PARALLEL_MIN_BYTES: usize = 1 << 18;
const READ_BUF_SIZE: usize = 256 * 1024;
const CUT_SCAN_SIZE: usize = 16 * 1024;
const ENC_FLUSH_BYTES: usize = 64 * 1024;

extern "C" {
    fn mmsf_find_byte_avx2(buf: *const u8, n: usize, needle: u8) -> usize;
    fn mmsf_copy_seq_avx2(src: *const u8, n: usize, dst: *mut u8, out_len: *mut usize) -> usize;
    fn mmsf_find_byte_avx512(buf: *const u8, n: usize, needle: u8) -> usize;
    fn mmsf_copy_seq_avx512(src: *const u8, n: usize, dst: *mut u8, out_len: *mut usize) -> usize;
}

#[derive(Clone, Copy)]
enum FastaIsa {
    Scalar,
    Avx2,
    Avx512,
}

fn fasta_isa() -> FastaIsa {
    static ISA: OnceLock<FastaIsa> = OnceLock::new();
    *ISA.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vl")
            {
                return FastaIsa::Avx512;
            }
            if is_x86_feature_detected!("avx2") {
                return FastaIsa::Avx2;
            }
        }
        FastaIsa::Scalar
    })
}

#[inline]
fn find_byte(buf: &[u8], needle: u8) -> usize {
    match fasta_isa() {
        FastaIsa::Avx512 => unsafe { mmsf_find_byte_avx512(buf.as_ptr(), buf.len(), needle) },
        FastaIsa::Avx2 => unsafe { mmsf_find_byte_avx2(buf.as_ptr(), buf.len(), needle) },
        FastaIsa::Scalar => buf.iter().position(|&b| b == needle).unwrap_or(buf.len()),
    }
}

#[inline]
fn count_non_ws(src: &[u8]) -> usize {
    let mut count = 0usize;
    let mut chunks = src.chunks_exact(64);
    for ch in &mut chunks {
        let mut c = 0u32;
        for &b in ch {
            c += u32::from(b > b' ');
        }
        count += c as usize;
    }
    for &b in chunks.remainder() {
        count += usize::from(b > b' ');
    }
    count
}

#[inline]
fn copy_seq_step_uninit(src: &[u8], dst: &mut [MaybeUninit<u8>]) -> (usize, usize) {
    let step = src.len().min(dst.len());
    if step == 0 {
        return (0, 0);
    }
    let mut wrote = 0usize;
    let dst_ptr = dst.as_mut_ptr() as *mut u8;
    // SAFETY: step <= src.len() and step <= dst.len(), and wrote <= consumed <= step.
    let consumed = match fasta_isa() {
        FastaIsa::Avx512 => unsafe { mmsf_copy_seq_avx512(src.as_ptr(), step, dst_ptr, &mut wrote) },
        FastaIsa::Avx2 => unsafe { mmsf_copy_seq_avx2(src.as_ptr(), step, dst_ptr, &mut wrote) },
        FastaIsa::Scalar => {
            let mut i = 0;
            while i < step && src[i] != b'>' {
                let c = src[i];
                if c > b' ' {
                    unsafe { *dst_ptr.add(wrote) = c };
                    wrote += 1;
                }
                i += 1;
            }
            i
        }
    };
    (consumed, wrote)
}

#[inline]
fn copy_seq_until_gt(src: &[u8], dst: &mut Vec<u8>) -> usize {
    let mut pos = 0usize;
    while pos < src.len() {
        let step = (src.len() - pos).min(65536);
        let cur_len = dst.len();
        dst.reserve(step);
        let (consumed, wrote) = copy_seq_step_uninit(&src[pos..pos + step], &mut dst.spare_capacity_mut()[..step]);
        // SAFETY: copy_seq_step_uninit initialized `wrote` bytes at spare_capacity_mut()[..wrote].
        unsafe { dst.set_len(cur_len + wrote) };
        pos += consumed;
        if consumed < step || (pos < src.len() && src[pos] == b'>') {
            break;
        }
    }
    pos
}

#[inline]
fn write_uninit_bytes(dst: &mut [MaybeUninit<u8>], pos: usize, src: &[u8]) {
    let target = &mut dst[pos..pos + src.len()];
    // SAFETY: MaybeUninit<u8> has identical layout to u8; bounds checked by slicing above.
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), target.as_mut_ptr() as *mut u8, src.len());
    }
}

struct ParsedHeader<'a> {
    name: &'a [u8],
    comment: Option<&'a [u8]>,
    ascii: bool,
}

#[inline]
fn parse_header_line(hline: &[u8], entry_idx: usize) -> Result<ParsedHeader<'_>, String> {
    let name_end = hline.iter().position(|c| c.is_ascii_whitespace()).unwrap_or(hline.len());
    if name_end == 0 {
        return Err(format!("FASTA entry {entry_idx} has an empty name"));
    }
    let mut cstart = name_end;
    while cstart < hline.len() && (hline[cstart] == b' ' || hline[cstart] == b'\t') {
        cstart += 1;
    }
    let comment = if cstart < hline.len() { Some(&hline[cstart..]) } else { None };
    Ok(ParsedHeader { name: &hline[..name_end], comment, ascii: hline.is_ascii() })
}

#[inline]
fn format_non_ascii_header(h: &ParsedHeader<'_>, scratch: &mut Vec<u8>) {
    scratch.clear();
    scratch.extend_from_slice(String::from_utf8_lossy(h.name).as_bytes());
    if let Some(c) = h.comment {
        scratch.push(b' ');
        scratch.extend_from_slice(String::from_utf8_lossy(c).as_bytes());
    }
}

#[inline]
fn measure_header(h: &ParsedHeader<'_>, scratch: &mut Vec<u8>) -> (usize, usize) {
    if h.ascii {
        let hlen = h.name.len() + h.comment.map_or(0, |c| 1 + c.len());
        (hlen, parse_fasta_header_id_bytes(h.name).len())
    } else {
        format_non_ascii_header(h, scratch);
        (scratch.len(), parse_fasta_header_id_bytes(scratch).len())
    }
}

#[inline]
fn write_header_uninit(
    h: &ParsedHeader<'_>,
    scratch: &mut Vec<u8>,
    hdr_out: &mut [MaybeUninit<u8>],
    hpos: &mut usize,
    id_out: &mut [MaybeUninit<u8>],
    ipos: &mut usize,
) -> Result<(), String> {
    if h.ascii {
        let hlen = h.name.len() + h.comment.map_or(0, |c| 1 + c.len());
        let id = parse_fasta_header_id_bytes(h.name);
        if *hpos + hlen > hdr_out.len() || *ipos + id.len() > id_out.len() {
            return Err("FASTA input changed during read".into());
        }
        write_uninit_bytes(hdr_out, *hpos, h.name);
        *hpos += h.name.len();
        if let Some(c) = h.comment {
            hdr_out[*hpos].write(b' ');
            *hpos += 1;
            write_uninit_bytes(hdr_out, *hpos, c);
            *hpos += c.len();
        }
        write_uninit_bytes(id_out, *ipos, id);
        *ipos += id.len();
    } else {
        format_non_ascii_header(h, scratch);
        let id = parse_fasta_header_id_bytes(scratch);
        if *hpos + scratch.len() > hdr_out.len() || *ipos + id.len() > id_out.len() {
            return Err("FASTA input changed during read".into());
        }
        write_uninit_bytes(hdr_out, *hpos, scratch);
        *hpos += scratch.len();
        write_uninit_bytes(id_out, *ipos, id);
        *ipos += id.len();
    }
    Ok(())
}

#[inline]
fn flush_enc_chunk(
    raw: &[MaybeUninit<u8>],
    enc: &mut [MaybeUninit<u8>],
    enc_done: &mut usize,
    rpos: usize,
    lut27: &[u8; 27],
    aa2num: &[u8; 256],
) {
    let n = rpos - *enc_done;
    if n > 0 {
        // SAFETY: raw[*enc_done..rpos] was initialized before this call; translate_aa_simd only writes enc.
        unsafe {
            let src = std::slice::from_raw_parts(raw.as_ptr().add(*enc_done) as *const u8, n);
            let dst = std::slice::from_raw_parts_mut(enc.as_mut_ptr().add(*enc_done) as *mut u8, n);
            translate_aa_simd(src, dst, lut27, aa2num);
        }
        *enc_done = rpos;
    }
}

trait ChunkFeed {
    fn avail(&self) -> &[u8];
    fn consume(&mut self, n: usize);
    fn refill(&mut self) -> Result<usize, String>;
    fn next_header(&mut self) -> Result<Option<&[u8]>, String>;
}

struct SliceFeed<'a> {
    slice: &'a [u8],
    pos: usize,
}

impl<'a> ChunkFeed for SliceFeed<'a> {
    #[inline]
    fn avail(&self) -> &[u8] {
        &self.slice[self.pos..]
    }
    #[inline]
    fn consume(&mut self, n: usize) {
        self.pos += n;
    }
    #[inline]
    fn refill(&mut self) -> Result<usize, String> {
        Ok(0)
    }
    fn next_header(&mut self) -> Result<Option<&[u8]>, String> {
        if self.pos >= self.slice.len() {
            return Ok(None);
        }
        if self.slice[self.pos] != b'>' {
            return Err("input is not FASTA (expected '>')".into());
        }
        self.pos += 1;
        let hstart = self.pos;
        let nl = find_byte(&self.slice[self.pos..], b'\n');
        self.pos += nl;
        let mut hend = self.pos;
        if hend > hstart && self.slice[hend - 1] == b'\r' {
            hend -= 1;
        }
        if self.pos < self.slice.len() && self.slice[self.pos] == b'\n' {
            self.pos += 1;
        }
        Ok(Some(&self.slice[hstart..hend]))
    }
}

struct BufFeed<F> {
    buf: Vec<u8>,
    pos: usize,
    valid: usize,
    read_more: F,
}

impl<F: FnMut(&mut [u8]) -> Result<usize, String>> BufFeed<F> {
    fn new(prefix: &[u8], cap: usize, read_more: F) -> Self {
        let mut buf = vec![0u8; cap.max(prefix.len()).max(1)];
        buf[..prefix.len()].copy_from_slice(prefix);
        Self { buf, pos: 0, valid: prefix.len(), read_more }
    }
}

impl<F: FnMut(&mut [u8]) -> Result<usize, String>> ChunkFeed for BufFeed<F> {
    #[inline]
    fn avail(&self) -> &[u8] {
        &self.buf[self.pos..self.valid]
    }
    #[inline]
    fn consume(&mut self, n: usize) {
        self.pos += n;
    }
    fn refill(&mut self) -> Result<usize, String> {
        let rem = self.valid - self.pos;
        if rem > 0 && self.pos > 0 {
            self.buf.copy_within(self.pos..self.valid, 0);
        }
        self.pos = 0;
        self.valid = rem;
        if self.valid == self.buf.len() {
            // Single header line exceeded READ_BUF_SIZE; double buffer to fit the line.
            self.buf.resize(self.buf.len() * 2, 0);
        }
        let n = (self.read_more)(&mut self.buf[self.valid..])?;
        self.valid += n;
        Ok(n)
    }
    fn next_header(&mut self) -> Result<Option<&[u8]>, String> {
        if self.pos == self.valid && self.refill()? == 0 {
            return Ok(None);
        }
        if self.buf[self.pos] != b'>' {
            return Err("input is not FASTA (expected '>')".into());
        }
        self.pos += 1;
        let mut search_from = self.pos;
        loop {
            let rel = find_byte(&self.buf[search_from..self.valid], b'\n');
            let found = search_from + rel;
            if found < self.valid {
                let mut hend = found;
                if hend > self.pos && self.buf[hend - 1] == b'\r' {
                    hend -= 1;
                }
                let h0 = self.pos;
                self.pos = found + 1;
                return Ok(Some(&self.buf[h0..hend]));
            }
            let before_rem = self.valid - self.pos;
            if self.refill()? == 0 {
                let mut hend = self.valid;
                if hend > self.pos && self.buf[hend - 1] == b'\r' {
                    hend -= 1;
                }
                let h0 = self.pos;
                self.pos = self.valid;
                return Ok(Some(&self.buf[h0..hend]));
            }
            search_from = before_rem;
        }
    }
}

#[derive(Clone, Copy, Default)]
struct ChunkCounts {
    nseq: usize,
    raw_len: usize,
    hdr_len: usize,
    id_len: usize,
}

struct ChunkDst<'a> {
    raw: &'a mut [MaybeUninit<u8>],
    enc: &'a mut [MaybeUninit<u8>],
    hdr_buf: &'a mut [MaybeUninit<u8>],
    id_buf: &'a mut [MaybeUninit<u8>],
    off: &'a mut [MaybeUninit<usize>],
    len: &'a mut [MaybeUninit<u32>],
    hdr_off: &'a mut [MaybeUninit<usize>],
    id_off: &'a mut [MaybeUninit<usize>],
    r0: usize,
    h0: usize,
    i0: usize,
}

fn count_chunk<T: ChunkFeed>(feed: &mut T) -> Result<ChunkCounts, String> {
    let mut c = ChunkCounts::default();
    let mut scratch = Vec::new();
    while let Some(hline) = feed.next_header()? {
        let h = parse_header_line(hline, c.nseq)?;
        let (hlen, ilen) = measure_header(&h, &mut scratch);
        c.hdr_len += hlen;
        c.id_len += ilen;
        loop {
            if feed.avail().is_empty() && feed.refill()? == 0 {
                break;
            }
            let avail = feed.avail();
            let limit = find_byte(avail, b'>');
            c.raw_len += count_non_ws(&avail[..limit]);
            let hit_gt = limit < avail.len();
            feed.consume(limit);
            if hit_gt {
                break;
            }
        }
        c.nseq += 1;
    }
    Ok(c)
}

fn fill_chunk<T: ChunkFeed>(
    feed: &mut T,
    dst: ChunkDst<'_>,
    lut27: &[u8; 27],
    aa2num: &[u8; 256],
) -> Result<(), String> {
    let mut scratch = Vec::new();
    let (mut spos, mut rpos, mut hpos, mut ipos, mut enc_done) = (0usize, 0usize, 0usize, 0usize, 0usize);
    while let Some(hline) = feed.next_header()? {
        if spos >= dst.len.len() {
            return Err("FASTA input changed during read".into());
        }
        let h = parse_header_line(hline, spos)?;
        write_header_uninit(&h, &mut scratch, dst.hdr_buf, &mut hpos, dst.id_buf, &mut ipos)?;
        let seq_r0 = rpos;
        loop {
            if feed.avail().is_empty() && feed.refill()? == 0 {
                break;
            }
            let avail = feed.avail();
            let dst_rem = &mut dst.raw[rpos..];
            if dst_rem.is_empty() {
                let limit = find_byte(avail, b'>');
                if count_non_ws(&avail[..limit]) != 0 {
                    return Err("FASTA input changed during read".into());
                }
                let hit_gt = limit < avail.len();
                feed.consume(limit);
                if hit_gt {
                    break;
                }
                continue;
            }
            let (consumed, wrote) = copy_seq_step_uninit(avail, dst_rem);
            rpos += wrote;
            feed.consume(consumed);
            if feed.avail().first() == Some(&b'>') {
                break;
            }
        }
        dst.off[spos].write(dst.r0 + seq_r0);
        dst.len[spos].write((rpos - seq_r0) as u32);
        dst.hdr_off[spos].write(dst.h0 + hpos);
        dst.id_off[spos].write(dst.i0 + ipos);
        spos += 1;
        if rpos - enc_done >= ENC_FLUSH_BYTES {
            flush_enc_chunk(dst.raw, dst.enc, &mut enc_done, rpos, lut27, aa2num);
        }
    }
    if spos != dst.len.len() || rpos != dst.raw.len() || hpos != dst.hdr_buf.len() || ipos != dst.id_buf.len() {
        return Err("FASTA input changed during read".into());
    }
    flush_enc_chunk(dst.raw, dst.enc, &mut enc_done, rpos, lut27, aa2num);
    Ok(())
}

fn build_seqdb_from_counts<F>(counts: &[ChunkCounts], fill: F) -> Result<SeqDb, String>
where
    F: Fn(usize, ChunkDst<'_>) -> Result<(), String> + Sync,
{
    let nc = counts.len();
    let (mut st, mut rt, mut ht, mut it) = (0usize, 0usize, 0usize, 0usize);
    for c in counts {
        st += c.nseq;
        rt += c.raw_len;
        ht += c.hdr_len;
        it += c.id_len;
    }
    if st == 0 {
        return Ok(SeqDb::empty());
    }

    let mut hdr_buf: Vec<u8> = Vec::with_capacity(ht);
    let mut hdr_off: Vec<usize> = Vec::with_capacity(st + 1);
    let mut id_buf: Vec<u8> = Vec::with_capacity(it);
    let mut id_off: Vec<usize> = Vec::with_capacity(st + 1);
    let mut raw: Vec<u8> = Vec::with_capacity(rt);
    let mut enc: Vec<u8> = Vec::with_capacity(rt);
    let mut off: Vec<usize> = Vec::with_capacity(st);
    let mut len: Vec<u32> = Vec::with_capacity(st);
    hdr_off.push(0);
    id_off.push(0);

    {
        let mut raw_rem = &mut raw.spare_capacity_mut()[..rt];
        let mut enc_rem = &mut enc.spare_capacity_mut()[..rt];
        let mut hdr_rem = &mut hdr_buf.spare_capacity_mut()[..ht];
        let mut id_rem = &mut id_buf.spare_capacity_mut()[..it];
        let mut off_rem = &mut off.spare_capacity_mut()[..st];
        let mut len_rem = &mut len.spare_capacity_mut()[..st];
        let mut hdr_off_rem = &mut hdr_off.spare_capacity_mut()[..st];
        let mut id_off_rem = &mut id_off.spare_capacity_mut()[..st];

        let mut dsts = Vec::with_capacity(nc);
        let (mut r0, mut h0, mut i0) = (0usize, 0usize, 0usize);
        for c in counts {
            let (raw_c, rr) = raw_rem.split_at_mut(c.raw_len);
            raw_rem = rr;
            let (enc_c, er) = enc_rem.split_at_mut(c.raw_len);
            enc_rem = er;
            let (hdr_c, hr) = hdr_rem.split_at_mut(c.hdr_len);
            hdr_rem = hr;
            let (id_c, ir) = id_rem.split_at_mut(c.id_len);
            id_rem = ir;
            let (off_c, or) = off_rem.split_at_mut(c.nseq);
            off_rem = or;
            let (len_c, lr) = len_rem.split_at_mut(c.nseq);
            len_rem = lr;
            let (hdr_off_c, hor) = hdr_off_rem.split_at_mut(c.nseq);
            hdr_off_rem = hor;
            let (id_off_c, ior) = id_off_rem.split_at_mut(c.nseq);
            id_off_rem = ior;
            dsts.push(ChunkDst {
                raw: raw_c,
                enc: enc_c,
                hdr_buf: hdr_c,
                id_buf: id_c,
                off: off_c,
                len: len_c,
                hdr_off: hdr_off_c,
                id_off: id_off_c,
                r0,
                h0,
                i0,
            });
            r0 += c.raw_len;
            h0 += c.hdr_len;
            i0 += c.id_len;
        }

        if nc == 1 {
            fill(0, dsts.pop().unwrap())?;
        } else {
            let mut results = Vec::with_capacity(nc);
            std::thread::scope(|s| {
                let mut iter = dsts.into_iter().enumerate();
                let first = iter.next();
                let handles: Vec<_> = iter
                    .map(|(ci, dst)| {
                        let fill_ref = &fill;
                        s.spawn(move || fill_ref(ci, dst))
                    })
                    .collect();
                if let Some((ci, dst)) = first {
                    results.push(fill(ci, dst));
                }
                for h in handles {
                    results.push(h.join().expect("FASTA worker thread panicked"));
                }
            });
            for r in results {
                r?;
            }
        }
    }

    // SAFETY: every chunk verified it initialized its entire exact subslice above.
    unsafe {
        hdr_buf.set_len(ht);
        hdr_off.set_len(st + 1);
        id_buf.set_len(it);
        id_off.set_len(st + 1);
        raw.set_len(rt);
        enc.set_len(rt);
        off.set_len(st);
        len.set_len(st);
    }
    Ok(SeqDb { hdr_buf, hdr_off, id_buf, id_off, raw, enc, off, len })
}

#[cfg(unix)]
fn read_range_at(f: &std::fs::File, dst: &mut [u8], mut off: u64) -> std::io::Result<usize> {
    use std::os::unix::fs::FileExt;
    let mut got = 0usize;
    while got < dst.len() {
        match f.read_at(&mut dst[got..], off) {
            Ok(0) => break,
            Ok(n) => {
                got += n;
                off += n as u64;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(got)
}

#[cfg(unix)]
fn file_range_feed<'a>(file: &'a std::fs::File, start: u64, end: u64) -> BufFeed<impl FnMut(&mut [u8]) -> Result<usize, String> + 'a> {
    let mut next_off = start;
    let cap = READ_BUF_SIZE.min((end - start).max(1) as usize);
    BufFeed::new(&[], cap, move |dst| {
        let left = (end - next_off) as usize;
        if left == 0 {
            return Ok(0);
        }
        let want = dst.len().min(left);
        let n = read_range_at(file, &mut dst[..want], next_off).map_err(|e| format!("cannot read: {e}"))?;
        next_off += n as u64;
        Ok(n)
    })
}

#[cfg(unix)]
fn find_file_start(file: &std::fs::File, file_len: u64) -> Result<Option<u64>, String> {
    let mut buf = [0u8; 4096];
    let mut off = 0u64;
    while off < file_len {
        let want = buf.len().min((file_len - off) as usize);
        let got = read_range_at(file, &mut buf[..want], off).map_err(|e| format!("cannot read: {e}"))?;
        if got == 0 {
            break;
        }
        for (i, &b) in buf[..got].iter().enumerate() {
            if b == b'>' {
                return Ok(Some(off + i as u64));
            }
            if !b.is_ascii_whitespace() {
                return Err("input is not FASTA (expected '>')".into());
            }
        }
        off += got as u64;
    }
    Ok(None)
}

#[cfg(unix)]
fn find_file_cuts(file: &std::fs::File, start: u64, end: u64, nchunks: usize) -> Result<Vec<u64>, String> {
    let mut cuts = Vec::with_capacity(nchunks + 1);
    cuts.push(start);
    if nchunks > 1 {
        let mut scan_buf = vec![0u8; CUT_SCAN_SIZE];
        for c in 1..nchunks {
            let target = start + ((end - start) * c as u64) / nchunks as u64;
            if target <= *cuts.last().unwrap() {
                continue;
            }
            let mut p = target;
            let mut prev_nl = false;
            let mut found = end;
            'scan: while p < end {
                let want = scan_buf.len().min((end - p) as usize);
                let got = read_range_at(file, &mut scan_buf[..want], p).map_err(|e| format!("cannot read: {e}"))?;
                if got == 0 {
                    break;
                }
                if prev_nl && scan_buf[0] == b'>' {
                    found = p;
                    break 'scan;
                }
                let mut i = 0usize;
                while i < got {
                    let d = find_byte(&scan_buf[i..got], b'\n');
                    i += d;
                    if i >= got {
                        break;
                    }
                    if i + 1 < got && scan_buf[i + 1] == b'>' {
                        found = p + (i + 1) as u64;
                        break 'scan;
                    }
                    i += 1;
                }
                prev_nl = scan_buf[got - 1] == b'\n';
                p += got as u64;
            }
            if found < end && found > *cuts.last().unwrap() {
                cuts.push(found);
            }
        }
    }
    cuts.push(end);
    Ok(cuts)
}

#[cfg(unix)]
fn read_fasta_file_parallel(file: &std::fs::File, file_len: u64, m: &SubMatrix, threads: usize) -> Result<SeqDb, String> {
    let Some(start) = find_file_start(file, file_len)? else {
        return Ok(SeqDb::empty());
    };
    let threads = effective_threads(threads);
    let nchunks = if threads <= 1 || (file_len - start) < PARALLEL_MIN_BYTES as u64 { 1 } else { threads };
    let cuts = find_file_cuts(file, start, file_len, nchunks)?;
    let nc = cuts.len() - 1;

    let counts: Vec<ChunkCounts> = if nc == 1 {
        vec![count_chunk(&mut file_range_feed(file, cuts[0], cuts[1]))?]
    } else {
        let mut results: Vec<Option<Result<ChunkCounts, String>>> = (0..nc).map(|_| None).collect();
        let ptr = SendPtr(results.as_mut_ptr());
        let cuts_ref = &cuts;
        par_for(nc, nc, 1, |_, ci| {
            let p = &ptr;
            let r = count_chunk(&mut file_range_feed(file, cuts_ref[ci], cuts_ref[ci + 1]));
            // SAFETY: disjoint chunk index ci.
            unsafe { *p.0.add(ci) = Some(r) };
        });
        let mut out = Vec::with_capacity(nc);
        for r in results {
            out.push(r.unwrap()?);
        }
        out
    };

    let lut27 = build_lut27(&m.aa2num, X);
    build_seqdb_from_counts(&counts, |ci, dst| {
        fill_chunk(&mut file_range_feed(file, cuts[ci], cuts[ci + 1]), dst, &lut27, &m.aa2num)
    })
}

fn read_fasta_stream<R: Read>(prefix: &[u8], reader: &mut R, m: &SubMatrix) -> Result<SeqDb, String> {
    let mut feed = BufFeed::new(prefix, READ_BUF_SIZE, |dst| loop {
        match reader.read(dst) {
            Ok(n) => return Ok(n),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("cannot read: {e}")),
        }
    });
    loop {
        if feed.avail().is_empty() && feed.refill()? == 0 {
            return Ok(SeqDb::empty());
        }
        let b = feed.avail()[0];
        if b == b'>' {
            break;
        }
        if !b.is_ascii_whitespace() {
            return Err("input is not FASTA (expected '>')".into());
        }
        feed.consume(1);
    }

    let mut hdr_buf = Vec::new();
    let mut hdr_off = vec![0usize];
    let mut id_buf = Vec::new();
    let mut id_off = vec![0usize];
    let mut raw = Vec::new();
    let mut off = Vec::new();
    let mut len = Vec::new();
    let mut scratch = Vec::new();

    while let Some(hline) = feed.next_header()? {
        let h = parse_header_line(hline, len.len())?;
        if h.ascii {
            hdr_buf.extend_from_slice(h.name);
            if let Some(c) = h.comment {
                hdr_buf.push(b' ');
                hdr_buf.extend_from_slice(c);
            }
            id_buf.extend_from_slice(parse_fasta_header_id_bytes(h.name));
        } else {
            format_non_ascii_header(&h, &mut scratch);
            hdr_buf.extend_from_slice(&scratch);
            id_buf.extend_from_slice(parse_fasta_header_id_bytes(&scratch));
        }
        hdr_off.push(hdr_buf.len());
        id_off.push(id_buf.len());

        let r0 = raw.len();
        loop {
            if feed.avail().is_empty() && feed.refill()? == 0 {
                break;
            }
            let consumed = copy_seq_until_gt(feed.avail(), &mut raw);
            feed.consume(consumed);
            if feed.avail().first() == Some(&b'>') {
                break;
            }
        }
        off.push(r0);
        len.push((raw.len() - r0) as u32);
    }

    drop(feed);
    let enc = translate_raw_parallel(&raw, m, 1);
    Ok(SeqDb { hdr_buf, hdr_off, id_buf, id_off, raw, enc, off, len })
}

fn translate_raw_parallel(raw: &[u8], m: &SubMatrix, threads: usize) -> Vec<u8> {
    let n = raw.len();
    let mut enc: Vec<u8> = Vec::with_capacity(n);
    if n == 0 {
        return enc;
    }
    let lut27 = build_lut27(&m.aa2num, X);
    let threads = effective_threads(threads);
    let nc = if threads <= 1 || n < PARALLEL_MIN_BYTES { 1 } else { threads };
    if nc == 1 {
        // SAFETY: translate_aa_simd writes every byte in 0..n.
        unsafe {
            let dst = std::slice::from_raw_parts_mut(enc.as_mut_ptr(), n);
            translate_aa_simd(raw, dst, &lut27, &m.aa2num);
            enc.set_len(n);
        }
        return enc;
    }
    let chunk = n.div_ceil(nc);
    {
        let mut enc_rem = &mut enc.spare_capacity_mut()[..n];
        let mut slices = Vec::with_capacity(nc);
        let mut off = 0usize;
        while off < n {
            let take = chunk.min(n - off);
            let (e_c, er) = enc_rem.split_at_mut(take);
            enc_rem = er;
            slices.push((&raw[off..off + take], e_c));
            off += take;
        }
        let lut27_ref = &lut27;
        let aa2num_ref = &m.aa2num;
        std::thread::scope(|s| {
            let mut iter = slices.into_iter();
            let first = iter.next();
            let handles: Vec<_> = iter
                .map(|(src, dst)| {
                    s.spawn(move || unsafe {
                        let out = std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, src.len());
                        translate_aa_simd(src, out, lut27_ref, aa2num_ref);
                    })
                })
                .collect();
            if let Some((src, dst)) = first {
                unsafe {
                    let out = std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, src.len());
                    translate_aa_simd(src, out, lut27_ref, aa2num_ref);
                }
            }
            for h in handles {
                h.join().expect("translate worker panicked");
            }
        });
    }
    // SAFETY: disjoint slices covered 0..n completely.
    unsafe { enc.set_len(n) };
    enc
}

fn permute_var_bytes(src: &[u8], src_off: &[usize], order: &[usize], dst_off: &[usize], total: usize, par_t: usize) -> Vec<u8> {
    let mut dst: Vec<u8> = Vec::with_capacity(total);
    if total == 0 {
        return dst;
    }
    // SAFETY: disjoint ranges dst_off[k]..dst_off[k+1] cover 0..total.
    unsafe { dst.set_len(total) };
    let dp = SendPtr(dst.as_mut_ptr());
    par_for(order.len(), par_t, 2048, |_, k| {
        let i = order[k];
        let s0 = src_off[i];
        let sl = src_off[i + 1] - s0;
        let dp = &dp;
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr().add(s0), dp.0.add(dst_off[k]), sl) };
    });
    dst
}

fn permute_seq_bytes(src: &[u8], src_off: &[usize], src_len: &[u32], order: &[usize], dst_off: &[usize], total: usize, par_t: usize) -> Vec<u8> {
    let mut dst: Vec<u8> = Vec::with_capacity(total);
    if total == 0 {
        return dst;
    }
    // SAFETY: disjoint ranges dst_off[k]..dst_off[k]+src_len[order[k]] cover 0..total.
    unsafe { dst.set_len(total) };
    let dp = SendPtr(dst.as_mut_ptr());
    par_for(order.len(), par_t, 2048, |_, k| {
        let i = order[k];
        let l = src_len[i] as usize;
        let dp = &dp;
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr().add(src_off[i]), dp.0.add(dst_off[k]), l) };
    });
    dst
}

struct PermuteLayout {
    off: Vec<usize>,
    len: Vec<u32>,
    hdr_off: Vec<usize>,
    id_off: Vec<usize>,
    raw_tot: usize,
    hdr_tot: usize,
    id_tot: usize,
}

pub struct SeqDb {
    /// Concatenated full header lines without leading '>' (UTF-8).
    pub hdr_buf: Vec<u8>,
    /// Start byte offset of header `i` in `hdr_buf` (len = n + 1).
    pub hdr_off: Vec<usize>,
    /// Concatenated parsed identifiers (UTF-8).
    pub id_buf: Vec<u8>,
    /// Start byte offset of id `i` in `id_buf` (len = n + 1).
    pub id_off: Vec<usize>,
    /// Raw residue letters, concatenated.
    pub raw: Vec<u8>,
    /// Residues encoded in matrix order (A C D E F G H I K L M N P Q R S T V W Y X).
    pub enc: Vec<u8>,
    pub off: Vec<usize>,
    pub len: Vec<u32>,
}

impl SeqDb {
    pub fn empty() -> SeqDb {
        SeqDb {
            hdr_buf: Vec::new(),
            hdr_off: vec![0],
            id_buf: Vec::new(),
            id_off: vec![0],
            raw: Vec::new(),
            enc: Vec::new(),
            off: Vec::new(),
            len: Vec::new(),
        }
    }

    pub fn push_entry(&mut self, header: &str, raw_seq: &[u8], m: &SubMatrix) {
        let start = self.raw.len();
        self.raw.extend_from_slice(raw_seq);
        self.enc.extend(raw_seq.iter().map(|&c| m.aa2num[c as usize]));
        self.off.push(start);
        self.len.push(raw_seq.len() as u32);
        self.hdr_buf.extend_from_slice(header.as_bytes());
        self.hdr_off.push(self.hdr_buf.len());
        let id = parse_fasta_header_id_bytes(header.as_bytes());
        self.id_buf.extend_from_slice(id);
        self.id_off.push(self.id_buf.len());
    }

    pub fn append(&mut self, other: SeqDb) {
        let base_raw = self.raw.len();
        let base_hdr = self.hdr_buf.len();
        let base_id = self.id_buf.len();
        self.raw.extend_from_slice(&other.raw);
        self.enc.extend_from_slice(&other.enc);
        self.off.extend(other.off.iter().map(|&o| o + base_raw));
        self.len.extend_from_slice(&other.len);
        self.hdr_buf.extend_from_slice(&other.hdr_buf);
        self.hdr_off.extend(other.hdr_off[1..].iter().map(|&o| o + base_hdr));
        self.id_buf.extend_from_slice(&other.id_buf);
        self.id_off.extend(other.id_off[1..].iter().map(|&o| o + base_id));
    }

    #[inline]
    pub fn n(&self) -> usize {
        self.len.len()
    }
    #[inline]
    pub fn header_bytes(&self, i: usize) -> &[u8] {
        &self.hdr_buf[self.hdr_off[i]..self.hdr_off[i + 1]]
    }
    #[inline]
    pub fn header(&self, i: usize) -> &str {
        // SAFETY: only valid UTF-8 is appended to hdr_buf.
        unsafe { std::str::from_utf8_unchecked(self.header_bytes(i)) }
    }
    #[inline]
    pub fn id_bytes(&self, i: usize) -> &[u8] {
        &self.id_buf[self.id_off[i]..self.id_off[i + 1]]
    }
    #[inline]
    pub fn id(&self, i: usize) -> &str {
        // SAFETY: only valid UTF-8 is appended to id_buf.
        unsafe { std::str::from_utf8_unchecked(self.id_bytes(i)) }
    }
    #[inline]
    pub fn seq(&self, i: usize) -> &[u8] {
        let o = self.off[i];
        &self.enc[o..o + self.len[i] as usize]
    }
    #[inline]
    pub fn raw_seq(&self, i: usize) -> &[u8] {
        let o = self.off[i];
        &self.raw[o..o + self.len[i] as usize]
    }
    pub fn total_residues(&self) -> usize {
        self.enc.len()
    }
    pub fn max_len(&self) -> usize {
        self.len.iter().copied().max().unwrap_or(0) as usize
    }

    fn permute_layout(&self, order: &[usize]) -> PermuteLayout {
        let m = order.len();
        let mut off = Vec::with_capacity(m);
        let mut len = Vec::with_capacity(m);
        let mut hdr_off = Vec::with_capacity(m + 1);
        let mut id_off = Vec::with_capacity(m + 1);
        hdr_off.push(0usize);
        id_off.push(0usize);
        let (mut raw_tot, mut hdr_tot, mut id_tot) = (0usize, 0usize, 0usize);
        for &i in order {
            let l = self.len[i];
            off.push(raw_tot);
            len.push(l);
            raw_tot += l as usize;
            hdr_tot += self.hdr_off[i + 1] - self.hdr_off[i];
            hdr_off.push(hdr_tot);
            id_tot += self.id_off[i + 1] - self.id_off[i];
            id_off.push(id_tot);
        }
        PermuteLayout { off, len, hdr_off, id_off, raw_tot, hdr_tot, id_tot }
    }

    /// Reorder entries into the key order MMseqs2 `createdb --shuffle 1` produces:
    /// FASTA index i goes to split i % 32; keys are assigned split by split, in input order.
    pub fn createdb_shuffled(mut self) -> SeqDb {
        let n = self.n();
        const SPLITS: usize = 32;
        let mut order = Vec::with_capacity(n);
        for s in 0..SPLITS.min(n.max(1)) {
            let mut i = s;
            while i < n {
                order.push(i);
                i += SPLITS;
            }
        }
        let p = self.permute_layout(&order);
        let hdr_buf = permute_var_bytes(&self.hdr_buf, &self.hdr_off, &order, &p.hdr_off, p.hdr_tot, 1);
        drop(std::mem::take(&mut self.hdr_buf));
        drop(std::mem::take(&mut self.hdr_off));
        let id_buf = permute_var_bytes(&self.id_buf, &self.id_off, &order, &p.id_off, p.id_tot, 1);
        drop(std::mem::take(&mut self.id_buf));
        drop(std::mem::take(&mut self.id_off));
        let raw = permute_seq_bytes(&self.raw, &self.off, &self.len, &order, &p.off, p.raw_tot, 1);
        drop(std::mem::take(&mut self.raw));
        let enc = permute_seq_bytes(&self.enc, &self.off, &self.len, &order, &p.off, p.raw_tot, 1);
        drop(std::mem::take(&mut self.enc));
        SeqDb { hdr_buf, hdr_off: p.hdr_off, id_buf, id_off: p.id_off, raw, enc, off: p.off, len: p.len }
    }

    /// Consume `self` and return a database whose entry `k` is entry `order[k]` of `self`.
    /// Drops `enc` before permuting `raw` and rebuilds `enc` via SIMD after freeing `self.raw`,
    /// keeping peak RSS near 1x the steady-state `SeqDb` instead of 2x.
    pub fn into_permuted_threads(mut self, order: &[usize], m: &SubMatrix, threads: usize) -> SeqDb {
        if order.is_empty() {
            return SeqDb::empty();
        }
        let threads = effective_threads(threads);
        let par_t = if threads <= 1 || order.len() < 4096 { 1 } else { threads };
        drop(std::mem::take(&mut self.enc));

        let p = self.permute_layout(order);
        let hdr_buf = permute_var_bytes(&self.hdr_buf, &self.hdr_off, order, &p.hdr_off, p.hdr_tot, par_t);
        drop(std::mem::take(&mut self.hdr_buf));
        drop(std::mem::take(&mut self.hdr_off));

        let id_buf = permute_var_bytes(&self.id_buf, &self.id_off, order, &p.id_off, p.id_tot, par_t);
        drop(std::mem::take(&mut self.id_buf));
        drop(std::mem::take(&mut self.id_off));

        let raw = permute_seq_bytes(&self.raw, &self.off, &self.len, order, &p.off, p.raw_tot, par_t);
        drop(std::mem::take(&mut self.raw));
        drop(std::mem::take(&mut self.off));
        drop(std::mem::take(&mut self.len));

        let enc = translate_raw_parallel(&raw, m, threads);
        SeqDb { hdr_buf, hdr_off: p.hdr_off, id_buf, id_off: p.id_off, raw, enc, off: p.off, len: p.len }
    }

    /// New database whose entry k is entry `order[k]` of `self`.
    pub fn permuted(&self, order: &[usize]) -> SeqDb {
        self.permuted_threads(order, 1)
    }

    /// Parallel permutation of `self` by `order`.
    pub fn permuted_threads(&self, order: &[usize], threads: usize) -> SeqDb {
        let threads = effective_threads(threads);
        let par_t = if threads <= 1 || order.len() < 4096 { 1 } else { threads };
        let p = self.permute_layout(order);
        let hdr_buf = permute_var_bytes(&self.hdr_buf, &self.hdr_off, order, &p.hdr_off, p.hdr_tot, par_t);
        let id_buf = permute_var_bytes(&self.id_buf, &self.id_off, order, &p.id_off, p.id_tot, par_t);
        let raw = permute_seq_bytes(&self.raw, &self.off, &self.len, order, &p.off, p.raw_tot, par_t);
        let enc = permute_seq_bytes(&self.enc, &self.off, &self.len, order, &p.off, p.raw_tot, par_t);
        SeqDb { hdr_buf, hdr_off: p.hdr_off, id_buf, id_off: p.id_off, raw, enc, off: p.off, len: p.len }
    }

    pub fn read_fasta(path: &str, m: &SubMatrix) -> Result<SeqDb, String> {
        Self::read_fasta_threads(path, m, effective_threads(8))
    }

    pub fn read_fasta_threads(path: &str, m: &SubMatrix, threads: usize) -> Result<SeqDb, String> {
        let mut f = std::fs::File::open(path).map_err(|e| format!("cannot open {path}: {e}"))?;
        let mut magic = [0u8; 2];
        let mut got = 0usize;
        while got < magic.len() {
            match f.read(&mut magic[got..]) {
                Ok(0) => break,
                Ok(n) => got += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(format!("cannot read {path}: {e}")),
            }
        }
        if got == 0 {
            return Ok(SeqDb::empty());
        }
        if got == 2 && magic == [0x1f, 0x8b] {
            let hint = f.metadata().map(|md| md.len() as usize).unwrap_or(0);
            let mut comp = Vec::with_capacity(hint.saturating_add(1));
            comp.extend_from_slice(&magic);
            f.read_to_end(&mut comp).map_err(|e| format!("cannot read {path}: {e}"))?;
            let plain = crate::inflate::gunzip(&comp).map_err(|e| format!("{path}: {e}"))?;
            drop(comp);
            return Self::parse_fasta_threads(&plain, m, threads).map_err(|e| format!("{path}: {e}"));
        }

        #[cfg(unix)]
        if let Ok(md) = f.metadata() {
            if md.is_file() && md.len() >= PARALLEL_MIN_BYTES as u64 {
                return read_fasta_file_parallel(&f, md.len(), m, threads).map_err(|e| format!("{path}: {e}"));
            }
        }

        read_fasta_stream(&magic[..got], &mut f, m).map_err(|e| format!("{path}: {e}"))
    }

    pub fn parse_fasta(buf: &[u8], m: &SubMatrix) -> Result<SeqDb, String> {
        Self::parse_fasta_threads(buf, m, 1)
    }

    pub fn parse_fasta_threads(buf: &[u8], m: &SubMatrix, threads: usize) -> Result<SeqDb, String> {
        let n = buf.len();
        let mut pos = 0usize;
        while pos < n && buf[pos] != b'>' {
            if !buf[pos].is_ascii_whitespace() {
                return Err("input is not FASTA (expected '>')".into());
            }
            pos += 1;
        }
        if pos >= n {
            return Ok(SeqDb::empty());
        }
        let threads = effective_threads(threads);
        let nchunks = if threads <= 1 || n - pos < PARALLEL_MIN_BYTES { 1 } else { threads };
        let mut cuts = Vec::with_capacity(nchunks + 1);
        cuts.push(pos);
        for c in 1..nchunks {
            let target = pos + ((n - pos) * c) / nchunks;
            if target <= *cuts.last().unwrap() {
                continue;
            }
            let mut p = target;
            while p < n {
                let d = find_byte(&buf[p..], b'\n');
                p += d;
                if p + 1 < n && buf[p + 1] == b'>' {
                    p += 1;
                    break;
                }
                p = p.saturating_add(1);
            }
            if p < n && p > *cuts.last().unwrap() {
                cuts.push(p);
            }
        }
        cuts.push(n);

        let nc = cuts.len() - 1;
        let counts: Vec<ChunkCounts> = if nc == 1 {
            vec![count_chunk(&mut SliceFeed { slice: &buf[cuts[0]..cuts[1]], pos: 0 })?]
        } else {
            let mut results: Vec<Option<Result<ChunkCounts, String>>> = (0..nc).map(|_| None).collect();
            let ptr = SendPtr(results.as_mut_ptr());
            let cuts_ref = &cuts;
            par_for(nc, nc, 1, |_, ci| {
                let p = &ptr;
                let r = count_chunk(&mut SliceFeed { slice: &buf[cuts_ref[ci]..cuts_ref[ci + 1]], pos: 0 });
                // SAFETY: disjoint chunk index ci.
                unsafe { *p.0.add(ci) = Some(r) };
            });
            let mut out = Vec::with_capacity(nc);
            for r in results {
                out.push(r.unwrap()?);
            }
            out
        };

        let lut27 = build_lut27(&m.aa2num, X);
        build_seqdb_from_counts(&counts, |ci, dst| {
            fill_chunk(&mut SliceFeed { slice: &buf[cuts[ci]..cuts[ci + 1]], pos: 0 }, dst, &lut27, &m.aa2num)
        })
    }
}

/// Zero-allocation byte-slice version of MMseqs2 `Util::parseFastaHeader`.
#[inline]
pub fn parse_fasta_header_id_bytes(header: &[u8]) -> &[u8] {
    let wend = header.iter().position(|c| c.is_ascii_whitespace()).unwrap_or(header.len());
    let word = &header[..wend];
    if word.is_empty() {
        return b"";
    }
    let offset = if word.starts_with(b"consensus_") { 10 } else { 0 };
    const DBS: [(&[u8], usize); 14] = [
        (b"uc", 0), (b"cl|", 1), (b"sp|", 1), (b"tr|", 1), (b"gb|", 1), (b"ref|", 1), (b"pdb|", 1), (b"bbs|", 1),
        (b"lcl|", 1), (b"pir||", 1), (b"prf||", 1), (b"gnl|", 2), (b"pat|", 2), (b"gi|", 3),
    ];
    let rest = &word[offset..];
    for (prefix, bars) in DBS {
        if rest.starts_with(prefix) {
            let mut start = offset + prefix.len();
            if bars > 1 {
                for _ in 0..bars - 1 {
                    match word[start..].iter().position(|&b| b == b'|') {
                        Some(e) => start = start + e + 1,
                        None => return b"",
                    }
                }
            }
            let end = word[start..].iter().position(|&b| b == b'|').map(|e| start + e).unwrap_or(word.len());
            return &word[start..end];
        }
    }
    &word[offset..]
}

/// MMseqs2 `Util::parseFastaHeader` applied to the first whitespace-delimited word.
pub fn parse_fasta_header_id(header: &str) -> String {
    std::str::from_utf8(parse_fasta_header_id_bytes(header.as_bytes())).unwrap_or("").to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_db_eq(a: &SeqDb, b: &SeqDb) {
        assert_eq!(a.n(), b.n());
        assert_eq!(a.raw, b.raw);
        assert_eq!(a.enc, b.enc);
        assert_eq!(a.off, b.off);
        assert_eq!(a.len, b.len);
        assert_eq!(a.hdr_buf, b.hdr_buf);
        assert_eq!(a.hdr_off, b.hdr_off);
        assert_eq!(a.id_buf, b.id_buf);
        assert_eq!(a.id_off, b.id_off);
    }

    #[test]
    fn header_ids() {
        assert_eq!(parse_fasta_header_id("sp|P12345|ABC_HUMAN desc"), "P12345");
        assert_eq!(parse_fasta_header_id("UniRef50_A0A0 n=2"), "UniRef50_A0A0");
        assert_eq!(parse_fasta_header_id("tr|Q1|Y"), "Q1");
        assert_eq!(parse_fasta_header_id("gi|123|ref|NP_1|"), "NP_1");
    }

    #[test]
    fn shuffle_matches_createdb_rule() {
        let m = SubMatrix::blosum62(2.0, 0.0);
        let n = 100usize;
        let mut fa = String::new();
        for i in 0..n {
            fa.push_str(&format!(">s{i}\nACDE\n"));
        }
        let db = SeqDb::parse_fasta(fa.as_bytes(), &m).unwrap().createdb_shuffled();
        for i in 0..n {
            let key: usize = (0..i % 32).map(|s| (n - s).div_ceil(32)).sum::<usize>() + i / 32;
            assert_eq!(db.header(key), format!("s{i}"));
        }
    }

    #[test]
    fn parse_basic() {
        let m = SubMatrix::blosum62(2.0, 0.0);
        let db = SeqDb::parse_fasta(b">a x y\nAC\nDE\n>b\nwB*\n", &m).unwrap();
        assert_eq!(db.n(), 2);
        assert_eq!(db.header(0), "a x y");
        assert_eq!(db.seq(0), &[0, 1, 2, 3]);
        assert_eq!(db.raw_seq(1), b"wB*");
        assert_eq!(db.seq(1), &[18, 2, 20]);
    }

    #[test]
    fn parse_parallel_matches_single() {
        let m = SubMatrix::blosum62(2.0, 0.0);
        let mut fa = Vec::with_capacity(400_000);
        for i in 0..3000 {
            fa.extend_from_slice(format!(">sp|P{i:05}|NAME_{i} some desc\nACDEFGHIKLMNPQRSTVWY\nACDEFGHIKLMNPQRSTVWY\nACDEFGHIKLMNPQRSTVWY\nACDEFGHIKLMNPQRSTVWY\n").as_bytes());
        }
        let a = SeqDb::parse_fasta_threads(&fa, &m, 1).unwrap();
        let b = SeqDb::parse_fasta_threads(&fa, &m, 4).unwrap();
        assert_db_eq(&a, &b);
    }

    #[test]
    fn read_fasta_parallel_and_stream_match_parse_edge_cases() {
        let m = SubMatrix::blosum62(2.0, 0.0);
        let mut fa = Vec::with_capacity(700_000);
        fa.extend_from_slice(b"  \t\r\n");
        fa.extend_from_slice(b">sp|EMPTY|ZERO\r\n");
        fa.extend_from_slice(b">sp|P00001|TABS\t  desc  one\r\nACDE\r\nFGHI\r\n");
        fa.extend_from_slice(b">non\xffascii\xfe  comment \x80 end\nKLMN\n");
        fa.extend_from_slice(b">sp|HUGE|LONG_SEQ spanning read buffers\n");
        for _ in 0..5000 {
            fa.extend_from_slice(b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n");
        }
        for i in 0..3500 {
            fa.extend_from_slice(
                format!(">sp|Q{i:05}|SEQ_{i}   desc {i}\nACDEFGHIKLMNPQRSTVWY\nACDEFGHIKLMNPQRSTVWY\nACDEFGHIKLMNPQRSTVWY\n")
                    .as_bytes(),
            );
        }
        fa.extend_from_slice(b">tail_no_nl\nWYAC");

        let ref_db = SeqDb::parse_fasta(&fa, &m).unwrap();
        let par_mem = SeqDb::parse_fasta_threads(&fa, &m, 8).unwrap();
        assert_db_eq(&ref_db, &par_mem);

        let stream_db = read_fasta_stream(&fa[..2], &mut &fa[2..], &m).unwrap();
        assert_db_eq(&ref_db, &stream_db);

        let path = std::env::temp_dir().join(format!("mmsf_seqdb_test_{}.fa", std::process::id()));
        std::fs::write(&path, &fa).unwrap();
        let path_str = path.to_string_lossy().to_string();
        let file_1t = SeqDb::read_fasta_threads(&path_str, &m, 1).unwrap();
        let file_8t = SeqDb::read_fasta_threads(&path_str, &m, 8).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_db_eq(&ref_db, &file_1t);
        assert_db_eq(&ref_db, &file_8t);
    }

    #[test]
    fn read_fasta_errors_and_empty_inputs() {
        let m = SubMatrix::blosum62(2.0, 0.0);
        assert_eq!(SeqDb::parse_fasta(b"", &m).unwrap().n(), 0);
        assert_eq!(SeqDb::parse_fasta(b"  \n\t\r\n", &m).unwrap().n(), 0);
        assert!(SeqDb::parse_fasta(b"not fasta\n>a\nACDE\n", &m).is_err());
        assert!(SeqDb::parse_fasta(b">\nACDE\n", &m).is_err());

        let base = std::env::temp_dir();
        let pid = std::process::id();
        let p_empty = base.join(format!("mmsf_empty_{pid}.fa"));
        let p_ws = base.join(format!("mmsf_ws_{pid}.fa"));
        let p_bad = base.join(format!("mmsf_bad_{pid}.fa"));
        std::fs::write(&p_empty, b"").unwrap();
        std::fs::write(&p_ws, vec![b' '; PARALLEL_MIN_BYTES + 16]).unwrap();
        std::fs::write(&p_bad, b"XYZ\n>a\nACDE\n").unwrap();
        assert_eq!(SeqDb::read_fasta_threads(&p_empty.to_string_lossy(), &m, 4).unwrap().n(), 0);
        assert_eq!(SeqDb::read_fasta_threads(&p_ws.to_string_lossy(), &m, 4).unwrap().n(), 0);
        assert!(SeqDb::read_fasta_threads(&p_bad.to_string_lossy(), &m, 4).is_err());
        let _ = std::fs::remove_file(&p_empty);
        let _ = std::fs::remove_file(&p_ws);
        let _ = std::fs::remove_file(&p_bad);
    }

    #[test]
    fn into_permuted_threads_matches_permuted_threads() {
        let m = SubMatrix::blosum62(2.0, 0.0);
        let mut fa = Vec::with_capacity(600_000);
        for i in 0..5000 {
            fa.extend_from_slice(
                format!(">sp|P{i:05}|N_{i} desc {i}\nACDEFGHIKLMNPQRSTVWY\nWYVTSRQPNMLKIHGFEDCA\n").as_bytes(),
            );
        }
        let db = SeqDb::parse_fasta_threads(&fa, &m, 4).unwrap();
        let n = db.n();
        let mut order = Vec::with_capacity(n);
        for s in 0..32.min(n) {
            order.extend((s..n).step_by(32));
        }
        let expected = db.permuted_threads(&order, 4);
        let got_1t = SeqDb::parse_fasta_threads(&fa, &m, 4).unwrap().into_permuted_threads(&order, &m, 1);
        let got_4t = db.into_permuted_threads(&order, &m, 4);
        assert_db_eq(&expected, &got_1t);
        assert_db_eq(&expected, &got_4t);
    }

    #[test]
    fn read_fasta_gzip_and_long_header_match_parse() {
        let m = SubMatrix::blosum62(2.0, 0.0);
        let small = b">sp|G1|GZ1 desc\nACDEFGHIKLMN\n>sp|G2|GZ2\nPQRSTVWY\n";
        let mut gz = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 3];
        let n = small.len() as u16;
        gz.push(1);
        gz.extend_from_slice(&n.to_le_bytes());
        gz.extend_from_slice(&(!n).to_le_bytes());
        gz.extend_from_slice(small);
        gz.extend_from_slice(&[0u8; 4]);
        gz.extend_from_slice(&(small.len() as u32).to_le_bytes());

        let base = std::env::temp_dir();
        let pid = std::process::id();
        let p_gz = base.join(format!("mmsf_gz_{pid}.fa.gz"));
        std::fs::write(&p_gz, &gz).unwrap();
        let got_gz = SeqDb::read_fasta_threads(&p_gz.to_string_lossy(), &m, 4).unwrap();
        let _ = std::fs::remove_file(&p_gz);
        assert_db_eq(&SeqDb::parse_fasta(small, &m).unwrap(), &got_gz);

        let mut long_hdr = Vec::with_capacity(READ_BUF_SIZE + 16384);
        long_hdr.extend_from_slice(b">sp|LONGH|NAME ");
        long_hdr.resize(READ_BUF_SIZE + 4096, b'x');
        long_hdr.extend_from_slice(b"\nACDEFGHIKLMNPQRSTVWY\n>sp|NEXT|N2\nWYAC\n");
        let p_lh = base.join(format!("mmsf_lh_{pid}.fa"));
        std::fs::write(&p_lh, &long_hdr).unwrap();
        let got_lh = SeqDb::read_fasta_threads(&p_lh.to_string_lossy(), &m, 4).unwrap();
        let _ = std::fs::remove_file(&p_lh);
        assert_db_eq(&SeqDb::parse_fasta(&long_hdr, &m).unwrap(), &got_lh);
    }
}
