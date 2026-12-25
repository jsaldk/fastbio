use std::io;
use std::path::Path;

use rustc_hash::FxHashMap;

use crate::bgzf::{BgzfReader, FlatBatch};

pub const BAM_FPAIRED: u16 = 0x001;
pub const BAM_FPROPER_PAIR: u16 = 0x002;
pub const BAM_FUNMAP: u16 = 0x004;
pub const BAM_FMUNMAP: u16 = 0x008;
pub const BAM_FREVERSE: u16 = 0x010;
#[allow(dead_code)]
pub const BAM_FMREVERSE: u16 = 0x020;
pub const BAM_FREAD1: u16 = 0x040;
pub const BAM_FREAD2: u16 = 0x080;
pub const BAM_FSECONDARY: u16 = 0x100;
pub const BAM_FQCFAIL: u16 = 0x200;
pub const BAM_FDUP: u16 = 0x400;
pub const BAM_FSUPPLEMENTARY: u16 = 0x800;

pub const CIGAR_OPS: [u8; 9] = *b"MIDNSHP=X";

#[derive(Clone, Debug)]
pub struct BamHeader {
    pub text: Vec<u8>,
    pub refs: Vec<(String, u32)>,
    pub ref_map: FxHashMap<String, i32>,
}

impl BamHeader {
    pub fn new(text: Vec<u8>, refs: Vec<(String, u32)>) -> Self {
        let mut ref_map = FxHashMap::default();
        ref_map.reserve(refs.len());
        for (i, (name, _)) in refs.iter().enumerate() {
            ref_map.insert(name.clone(), i as i32);
        }
        Self {
            text,
            refs,
            ref_map,
        }
    }

    pub fn encode_bam_header(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(b"BAM\x01");
        out.extend_from_slice(&(self.text.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.text);
        out.extend_from_slice(&(self.refs.len() as u32).to_le_bytes());
        for (name, len) in &self.refs {
            let l_name = (name.len() + 1) as u32;
            out.extend_from_slice(&l_name.to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.push(0);
            out.extend_from_slice(&len.to_le_bytes());
        }
    }

    pub fn set_sort_order(&mut self, so: &str) {
        let text = std::mem::take(&mut self.text);
        let mut out = Vec::with_capacity(text.len() + 32);
        let mut found_hd = false;
        for line in text.split(|&b| b == b'\n') {
            if line.is_empty() {
                continue;
            }
            if !found_hd && line.starts_with(b"@HD\t") {
                found_hd = true;
                let mut replaced = false;
                let mut first = true;
                for field in line.split(|&b| b == b'\t') {
                    if !first {
                        out.push(b'\t');
                    }
                    first = false;
                    if field.starts_with(b"SO:") {
                        out.extend_from_slice(b"SO:");
                        out.extend_from_slice(so.as_bytes());
                        replaced = true;
                    } else {
                        out.extend_from_slice(field);
                    }
                }
                if !replaced {
                    out.extend_from_slice(b"\tSO:");
                    out.extend_from_slice(so.as_bytes());
                }
                out.push(b'\n');
            } else {
                out.extend_from_slice(line);
                out.push(b'\n');
            }
        }
        if !found_hd {
            let mut prefixed = Vec::with_capacity(out.len() + 32);
            prefixed.extend_from_slice(b"@HD\tVN:1.5\tSO:");
            prefixed.extend_from_slice(so.as_bytes());
            prefixed.push(b'\n');
            prefixed.extend_from_slice(&out);
            self.text = prefixed;
        } else {
            self.text = out;
        }
    }
}

/// Zero-copy view of a validated BAM record body (excluding leading 4-byte `block_size`).
#[derive(Clone, Copy)]
pub struct BamRecRef<'a> {
    pub raw: &'a [u8],
}

impl<'a> BamRecRef<'a> {
    #[inline(always)]
    pub fn from_validated(raw: &'a [u8]) -> Self {
        Self { raw }
    }

    #[inline]
    pub fn validate(raw: &'a [u8], n_ref: i32) -> io::Result<Self> {
        if raw.len() < 32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated BAM record (< 32 bytes)",
            ));
        }
        let tid = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        let l_read_name = raw[8] as usize;
        let n_cigar_op = u16::from_le_bytes([raw[12], raw[13]]) as usize;
        let l_seq = i32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]);
        let mtid = i32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]);

        if l_read_name == 0 || l_seq < 0 || tid < -1 || tid >= n_ref || mtid < -1 || mtid >= n_ref {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid BAM record header fields",
            ));
        }
        let l_seq_u = l_seq as usize;
        let fixed = 32usize + l_read_name + n_cigar_op * 4 + ((l_seq_u + 1) >> 1) + l_seq_u;
        if fixed > raw.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated BAM record payload",
            ));
        }
        Ok(Self { raw })
    }

    #[inline(always)]
    pub fn tid(&self) -> i32 {
        i32::from_le_bytes([self.raw[0], self.raw[1], self.raw[2], self.raw[3]])
    }

    #[inline(always)]
    pub fn pos(&self) -> i32 {
        i32::from_le_bytes([self.raw[4], self.raw[5], self.raw[6], self.raw[7]])
    }

    #[inline(always)]
    pub fn l_read_name(&self) -> usize {
        self.raw[8] as usize
    }

    #[inline(always)]
    pub fn mapq(&self) -> u8 {
        self.raw[9]
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub fn bin(&self) -> u16 {
        u16::from_le_bytes([self.raw[10], self.raw[11]])
    }

    #[inline(always)]
    pub fn n_cigar_op(&self) -> usize {
        u16::from_le_bytes([self.raw[12], self.raw[13]]) as usize
    }

    #[inline(always)]
    pub fn flag(&self) -> u16 {
        u16::from_le_bytes([self.raw[14], self.raw[15]])
    }

    #[inline(always)]
    pub fn l_seq(&self) -> usize {
        i32::from_le_bytes([self.raw[16], self.raw[17], self.raw[18], self.raw[19]]) as usize
    }

    #[inline(always)]
    pub fn mtid(&self) -> i32 {
        i32::from_le_bytes([self.raw[20], self.raw[21], self.raw[22], self.raw[23]])
    }

    #[inline(always)]
    pub fn mpos(&self) -> i32 {
        i32::from_le_bytes([self.raw[24], self.raw[25], self.raw[26], self.raw[27]])
    }

    #[inline(always)]
    pub fn tlen(&self) -> i32 {
        i32::from_le_bytes([self.raw[28], self.raw[29], self.raw[30], self.raw[31]])
    }

    #[inline(always)]
    pub fn qname(&self) -> &'a [u8] {
        let len = self.l_read_name();
        let s = &self.raw[32..32 + len];
        if s.last() == Some(&0) {
            &s[..len - 1]
        } else {
            s
        }
    }

    #[inline(always)]
    pub fn cigar_offset(&self) -> usize {
        32 + self.l_read_name()
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub fn cigar_op(&self, idx: usize) -> u32 {
        let off = self.cigar_offset() + idx * 4;
        u32::from_le_bytes([
            self.raw[off],
            self.raw[off + 1],
            self.raw[off + 2],
            self.raw[off + 3],
        ])
    }

    #[inline(always)]
    pub fn seq_offset(&self) -> usize {
        self.cigar_offset() + self.n_cigar_op() * 4
    }

    #[inline(always)]
    pub fn seq_packed(&self) -> &'a [u8] {
        let off = self.seq_offset();
        let bytes = (self.l_seq() + 1) >> 1;
        &self.raw[off..off + bytes]
    }

    #[inline(always)]
    pub fn qual_offset(&self) -> usize {
        self.seq_offset() + ((self.l_seq() + 1) >> 1)
    }

    #[inline(always)]
    pub fn qual(&self) -> &'a [u8] {
        let off = self.qual_offset();
        &self.raw[off..off + self.l_seq()]
    }

    #[inline(always)]
    pub fn aux(&self) -> &'a [u8] {
        let off = self.qual_offset() + self.l_seq();
        &self.raw[off..]
    }

    #[inline]
    pub fn ref_len(&self) -> i32 {
        if (self.flag() & BAM_FUNMAP) != 0 {
            return 1;
        }
        let n = self.n_cigar_op();
        if n == 0 {
            return 1;
        }
        let mut rlen = 0i32;
        let base = self.cigar_offset();
        for i in 0..n {
            let off = base + i * 4;
            let op_len = u32::from_le_bytes([
                self.raw[off],
                self.raw[off + 1],
                self.raw[off + 2],
                self.raw[off + 3],
            ]);
            let op = op_len & 0x0F;
            if op == 0 || op == 2 || op == 3 || op == 7 || op == 8 {
                rlen += (op_len >> 4) as i32;
            }
        }
        if rlen == 0 { 1 } else { rlen }
    }

    #[inline]
    pub fn end_pos(&self) -> i32 {
        self.pos() + self.ref_len()
    }
}

#[inline]
pub fn reg2bin(beg: i32, mut end: i32) -> u16 {
    end -= 1;
    if (beg >> 14) == (end >> 14) {
        return (((1 << 15) - 1) / 7 + (beg >> 14)) as u16;
    }
    if (beg >> 17) == (end >> 17) {
        return (((1 << 12) - 1) / 7 + (beg >> 17)) as u16;
    }
    if (beg >> 20) == (end >> 20) {
        return (((1 << 9) - 1) / 7 + (beg >> 20)) as u16;
    }
    if (beg >> 23) == (end >> 23) {
        return (((1 << 6) - 1) / 7 + (beg >> 23)) as u16;
    }
    if (beg >> 26) == (end >> 26) {
        return (1 + (beg >> 26)) as u16;
    }
    0
}

#[inline]
pub fn strnum_cmp(a: &[u8], b: &[u8]) -> std::cmp::Ordering {
    let mut i = 0;
    let mut j = 0;
    while i < a.len() && j < b.len() {
        let ca = a[i];
        let cb = b[j];
        if ca.is_ascii_digit() && cb.is_ascii_digit() {
            let i0 = i;
            let j0 = j;
            while i < a.len() && a[i] == b'0' {
                i += 1;
            }
            while j < b.len() && b[j] == b'0' {
                j += 1;
            }
            let ia = i;
            let jb = j;
            while i < a.len() && a[i].is_ascii_digit() {
                i += 1;
            }
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            let len_a = i - ia;
            let len_b = j - jb;
            if len_a != len_b {
                return len_a.cmp(&len_b);
            }
            let cmp_digits = a[ia..i].cmp(&b[jb..j]);
            if cmp_digits != std::cmp::Ordering::Equal {
                return cmp_digits;
            }
            let raw_cmp = a[i0..i].cmp(&b[j0..j]);
            if raw_cmp != std::cmp::Ordering::Equal {
                return raw_cmp;
            }
        } else {
            if ca != cb {
                return ca.cmp(&cb);
            }
            i += 1;
            j += 1;
        }
    }
    a.len().cmp(&b.len())
}

/// Zero-allocation streaming BAM reader backed by a flat reusable `FlatBatch`.
pub struct BamReader {
    bgzf: BgzfReader,
    pub header: BamHeader,
    batch: FlatBatch,
    pos: usize,
    span_idx: usize,
    scratch: Vec<u8>,
}

impl BamReader {
    pub fn open<P: AsRef<Path>>(path: P, threads: usize) -> io::Result<Self> {
        let bgzf = BgzfReader::open_path(path, threads)?;
        Self::from_bgzf(bgzf)
    }

    pub fn from_bgzf(bgzf: BgzfReader) -> io::Result<Self> {
        let mut r = Self {
            bgzf,
            header: BamHeader::new(Vec::new(), Vec::new()),
            batch: FlatBatch::new(),
            pos: 0,
            span_idx: 0,
            scratch: Vec::with_capacity(4096),
        };
        r.header = r.read_header()?;
        Ok(r)
    }

    #[allow(dead_code)]
    pub fn threads(&self) -> usize {
        self.bgzf.threads()
    }

    fn refill_batch(&mut self) -> io::Result<bool> {
        loop {
            if self.pos < self.batch.slab.len() {
                return Ok(true);
            }
            self.pos = 0;
            self.span_idx = 0;
            if !self.bgzf.fill_flat_batch(&mut self.batch, 0, None)? {
                return Ok(false);
            }
        }
    }

    #[inline]
    fn voffset_at(&mut self, slab_pos: usize) -> u64 {
        let spans = &self.batch.spans;
        while self.span_idx < spans.len() && slab_pos >= spans[self.span_idx].end {
            self.span_idx += 1;
        }
        if self.span_idx < spans.len() {
            let sp = spans[self.span_idx];
            if slab_pos >= sp.start && slab_pos < sp.end {
                return (sp.coffset << 16) | ((slab_pos - sp.start) as u64);
            }
        }
        self.bgzf.current_coffset() << 16
    }

    pub fn seek_voffset(&mut self, voff: u64) -> io::Result<()> {
        let coff = voff >> 16;
        let uoff = (voff & 0xFFFF) as usize;
        self.bgzf.seek_coffset(coff)?;
        self.batch.slab.clear();
        self.batch.spans.clear();
        self.pos = 0;
        self.span_idx = 0;
        if uoff > 0 {
            if !self.bgzf.fill_flat_batch(&mut self.batch, 0, Some(16))? {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "seek virtual offset past EOF",
                ));
            }
            if self.batch.spans.is_empty() || uoff > self.batch.spans[0].end {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "seek uoffset exceeds BGZF block length",
                ));
            }
            self.pos = uoff;
        }
        Ok(())
    }

    fn read_exact_bytes(&mut self, mut dst: &mut [u8]) -> io::Result<bool> {
        let mut read_any = false;
        while !dst.is_empty() {
            if !self.refill_batch()? {
                if !read_any {
                    return Ok(false);
                }
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "unexpected EOF inside BAM stream",
                ));
            }
            let avail = self.batch.slab.len() - self.pos;
            let take = avail.min(dst.len());
            dst[..take].copy_from_slice(&self.batch.slab[self.pos..self.pos + take]);
            self.pos += take;
            dst = &mut dst[take..];
            read_any = true;
        }
        Ok(true)
    }

    fn read_u32(&mut self) -> io::Result<u32> {
        let mut b = [0u8; 4];
        if !self.read_exact_bytes(&mut b)? {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF reading BAM header u32",
            ));
        }
        Ok(u32::from_le_bytes(b))
    }

    fn read_header(&mut self) -> io::Result<BamHeader> {
        // Read only 1-2 blocks initially so idxstats / quickcheck don't decompress the whole file!
        if !self.bgzf.fill_flat_batch(&mut self.batch, 0, Some(2))? {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "empty BAM stream",
            ));
        }
        let mut magic = [0u8; 4];
        if !self.read_exact_bytes(&mut magic)? || &magic != b"BAM\x01" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid BAM magic (expected BAM\\x01)",
            ));
        }
        let l_text = self.read_u32()? as usize;
        let mut text = vec![0u8; l_text];
        if l_text > 0 && !self.read_exact_bytes(&mut text)? {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated BAM header text",
            ));
        }
        while text.last() == Some(&0) {
            text.pop();
        }
        let n_ref = self.read_u32()? as usize;
        let mut refs = Vec::with_capacity(n_ref);
        for _ in 0..n_ref {
            let l_name = self.read_u32()? as usize;
            if l_name == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "BAM reference name length is 0",
                ));
            }
            let mut name_buf = vec![0u8; l_name];
            if !self.read_exact_bytes(&mut name_buf)? {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated BAM reference name",
                ));
            }
            if name_buf.last() == Some(&0) {
                name_buf.pop();
            }
            let name = String::from_utf8(name_buf).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "non-UTF8 BAM reference name")
            })?;
            let l_ref = self.read_u32()?;
            refs.push((name, l_ref));
        }
        Ok(BamHeader::new(text, refs))
    }

    /// Ultra-fast zero-copy next record (without virtual offset tracking).
    #[inline]
    pub fn next_record(&mut self) -> io::Result<Option<BamRecRef<'_>>> {
        if self.pos >= self.batch.slab.len() && !self.refill_batch()? {
            return Ok(None);
        }
        let n_ref = self.header.refs.len() as i32;
        let rem = self.batch.slab.len() - self.pos;
        if rem >= 4 {
            let p = self.pos;
            let bsize = u32::from_le_bytes([
                self.batch.slab[p],
                self.batch.slab[p + 1],
                self.batch.slab[p + 2],
                self.batch.slab[p + 3],
            ]) as usize;
            if rem >= 4 + bsize {
                let start = p + 4;
                let end = start + bsize;
                self.pos = end;
                return Ok(Some(BamRecRef::validate(&self.batch.slab[start..end], n_ref)?));
            }
        }

        let mut len_buf = [0u8; 4];
        if !self.read_exact_bytes(&mut len_buf)? {
            return Ok(None);
        }
        let bsize = u32::from_le_bytes(len_buf) as usize;
        self.scratch.resize(bsize, 0);
        let mut buf = std::mem::take(&mut self.scratch);
        let res = self.read_exact_bytes(&mut buf);
        self.scratch = buf;
        if !res? {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated BAM record at EOF",
            ));
        }
        Ok(Some(BamRecRef::validate(&self.scratch[..bsize], n_ref)?))
    }

    /// Zero-copy next record with exact `(beg_voff, end_voff)` for indexing and region queries.
    #[inline]
    pub fn next_record_with_voff(&mut self) -> io::Result<Option<(BamRecRef<'_>, u64, u64)>> {
        if self.pos >= self.batch.slab.len() && !self.refill_batch()? {
            return Ok(None);
        }
        let beg_voff = self.voffset_at(self.pos);
        let n_ref = self.header.refs.len() as i32;

        let rem = self.batch.slab.len() - self.pos;
        if rem >= 4 {
            let p = self.pos;
            let bsize = u32::from_le_bytes([
                self.batch.slab[p],
                self.batch.slab[p + 1],
                self.batch.slab[p + 2],
                self.batch.slab[p + 3],
            ]) as usize;
            if rem >= 4 + bsize {
                let start = p + 4;
                let end = start + bsize;
                self.pos = end;
                let end_voff = self.voffset_at(end);
                let rec = BamRecRef::validate(&self.batch.slab[start..end], n_ref)?;
                return Ok(Some((rec, beg_voff, end_voff)));
            }
        }

        let mut len_buf = [0u8; 4];
        if !self.read_exact_bytes(&mut len_buf)? {
            return Ok(None);
        }
        let bsize = u32::from_le_bytes(len_buf) as usize;
        self.scratch.resize(bsize, 0);
        let mut buf = std::mem::take(&mut self.scratch);
        let res = self.read_exact_bytes(&mut buf);
        self.scratch = buf;
        if !res? {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated BAM record at EOF",
            ));
        }
        let end_voff = self.voffset_at(self.pos);
        let rec = BamRecRef::validate(&self.scratch[..bsize], n_ref)?;
        Ok(Some((rec, beg_voff, end_voff)))
    }

    /// Double-buffered pipelined record walker using `rayon::join`:
    /// overlaps parallel BGZF decompression of batch `k+1` with caller processing of batch `k`!
    /// Zero background queues, 100% deadlock-free on error.
    pub fn for_each_record_pipelined<F>(&mut self, mut visit: F) -> io::Result<()>
    where
        F: FnMut(BamRecRef<'_>) -> io::Result<()> + Send,
    {
        let n_ref = self.header.refs.len() as i32;
        let threads = self.bgzf.threads();
        if threads <= 1 {
            while let Some(rec) = self.next_record()? {
                visit(rec)?;
            }
            return Ok(());
        }

        // First drain any bytes remaining in `self.batch` after reading header
        let mut cur_buf = std::mem::replace(&mut self.batch, FlatBatch::new());
        let mut cur_start = self.pos;
        self.pos = 0;
        self.span_idx = 0;

        let mut next_buf = FlatBatch::new();
        let mut carry: Vec<u8> = Vec::with_capacity(4096);

        let scan_slab = |slab: &[u8],
                         start_off: usize,
                         carry: &mut Vec<u8>,
                         visit: &mut F|
         -> io::Result<()> {
            let mut p = start_off;
            // Finish any straddling record carried over from previous batch
            if !carry.is_empty() {
                if carry.len() < 4 {
                    let need = 4 - carry.len();
                    let avail = slab.len() - p;
                    let take = need.min(avail);
                    carry.extend_from_slice(&slab[p..p + take]);
                    p += take;
                    if carry.len() < 4 {
                        return Ok(());
                    }
                }
                let bsize = u32::from_le_bytes([carry[0], carry[1], carry[2], carry[3]]) as usize;
                let total_need = 4 + bsize;
                let have = carry.len();
                if have < total_need {
                    let take = (total_need - have).min(slab.len() - p);
                    carry.extend_from_slice(&slab[p..p + take]);
                    p += take;
                }
                if carry.len() == total_need {
                    let rec = BamRecRef::validate(&carry[4..total_need], n_ref)?;
                    visit(rec)?;
                    carry.clear();
                } else {
                    return Ok(());
                }
            }

            // Scan complete records directly in `slab` with zero copying
            let len = slab.len();
            while p + 4 <= len {
                let bsize = u32::from_le_bytes([slab[p], slab[p + 1], slab[p + 2], slab[p + 3]]) as usize;
                let end = p + 4 + bsize;
                if end > len {
                    break;
                }
                let rec = BamRecRef::validate(&slab[p + 4..end], n_ref)?;
                visit(rec)?;
                p = end;
            }
            if p < len {
                carry.extend_from_slice(&slab[p..len]);
            }
            Ok(())
        };

        // Overlap: decompress `next_buf` while scanning `cur_buf`!
        let bgzf = &mut self.bgzf;
        loop {
            let (fill_res, scan_res) = rayon::join(
                || bgzf.fill_flat_batch(&mut next_buf, 0, None),
                || scan_slab(&cur_buf.slab, cur_start, &mut carry, &mut visit),
            );
            scan_res?;
            let got_more = fill_res?;
            cur_start = 0;
            if !got_more {
                break;
            }
            std::mem::swap(&mut cur_buf, &mut next_buf);
        }

        if !carry.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated BAM record at EOF",
            ));
        }
        Ok(())
    }

    /// Double-buffered pipelined record walker WITH exact `(beg_voff, end_voff)` for `index`!
    pub fn for_each_record_with_voff_pipelined<F>(&mut self, mut visit: F) -> io::Result<()>
    where
        F: FnMut(BamRecRef<'_>, u64, u64) -> io::Result<()> + Send,
    {
        let n_ref = self.header.refs.len() as i32;
        let threads = self.bgzf.threads();
        if threads <= 1 {
            while let Some((rec, bv, ev)) = self.next_record_with_voff()? {
                visit(rec, bv, ev)?;
            }
            return Ok(());
        }

        let mut cur_buf = std::mem::replace(&mut self.batch, FlatBatch::new());
        let mut cur_start = self.pos;
        self.pos = 0;
        self.span_idx = 0;

        let mut next_buf = FlatBatch::new();
        let mut carry: Vec<u8> = Vec::with_capacity(4096);
        let mut carry_beg_voff: u64 = 0;

        let voff_in = |spans: &[crate::bgzf::BlockSpan],
                       span_i: &mut usize,
                       pos: usize,
                       fallback_coff: u64|
         -> u64 {
            while *span_i < spans.len() && pos >= spans[*span_i].end {
                *span_i += 1;
            }
            if *span_i < spans.len() {
                let sp = spans[*span_i];
                if pos >= sp.start && pos < sp.end {
                    return (sp.coffset << 16) | ((pos - sp.start) as u64);
                }
            }
            fallback_coff << 16
        };

        let bgzf = &mut self.bgzf;
        loop {
            let after_cur_coff = bgzf.current_coffset();
            let (fill_res, scan_res) = rayon::join(
                || bgzf.fill_flat_batch(&mut next_buf, 0, None),
                || -> io::Result<()> {
                    let slab = &cur_buf.slab;
                    let spans = &cur_buf.spans;
                    let mut span_i = 0usize;
                    let mut p = cur_start;

                    if !carry.is_empty() {
                        if carry.len() < 4 {
                            let take = (4 - carry.len()).min(slab.len() - p);
                            carry.extend_from_slice(&slab[p..p + take]);
                            p += take;
                            if carry.len() < 4 {
                                return Ok(());
                            }
                        }
                        let bsize =
                            u32::from_le_bytes([carry[0], carry[1], carry[2], carry[3]]) as usize;
                        let total_need = 4 + bsize;
                        if carry.len() < total_need {
                            let take = (total_need - carry.len()).min(slab.len() - p);
                            carry.extend_from_slice(&slab[p..p + take]);
                            p += take;
                        }
                        if carry.len() == total_need {
                            let ev = voff_in(spans, &mut span_i, p, after_cur_coff);
                            let rec = BamRecRef::validate(&carry[4..total_need], n_ref)?;
                            visit(rec, carry_beg_voff, ev)?;
                            carry.clear();
                        } else {
                            return Ok(());
                        }
                    }

                    let len = slab.len();
                    while p + 4 <= len {
                        let bsize =
                            u32::from_le_bytes([slab[p], slab[p + 1], slab[p + 2], slab[p + 3]])
                                as usize;
                        let end = p + 4 + bsize;
                        if end > len {
                            break;
                        }
                        let bv = voff_in(spans, &mut span_i, p, after_cur_coff);
                        let ev = voff_in(spans, &mut span_i, end, after_cur_coff);
                        let rec = BamRecRef::validate(&slab[p + 4..end], n_ref)?;
                        visit(rec, bv, ev)?;
                        p = end;
                    }
                    if p < len {
                        carry_beg_voff = voff_in(spans, &mut span_i, p, after_cur_coff);
                        carry.extend_from_slice(&slab[p..len]);
                    }
                    Ok(())
                },
            );
            scan_res?;
            let got_more = fill_res?;
            cur_start = 0;
            if !got_more {
                break;
            }
            std::mem::swap(&mut cur_buf, &mut next_buf);
        }

        if !carry.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated BAM record at EOF",
            ));
        }
        Ok(())
    }

    /// Zero-copy parallel-ready batch: decompresses directly into internal reusable `batch.slab`,
    /// preserving any partial trailing record from the previous batch, and returns `(&[u8], &[(usize, usize)])`
    /// of ALL complete validated records in the batch with ZERO record copying!
    #[allow(clippy::type_complexity)]
    pub fn next_zero_copy_batch<'a>(
        &'a mut self,
        spans: &'a mut Vec<(usize, usize)>,
    ) -> io::Result<Option<(&'a [u8], &'a [(usize, usize)])>> {
        spans.clear();
        let n_ref = self.header.refs.len() as i32;

        loop {
            // Move unread bytes (usually 0 or 1 partial record, <500 bytes) to front of slab
            let rem = self.batch.slab.len() - self.pos;
            if self.pos > 0 && rem > 0 {
                self.batch.slab.copy_within(self.pos.., 0);
            }
            self.batch.slab.truncate(rem);
            self.pos = 0;

            // If we have less than 1 MB remaining, refill a full parallel BGZF batch right after `rem`
            let mut got_more = false;
            if rem < 1024 * 1024 {
                got_more = self.bgzf.fill_flat_batch(&mut self.batch, rem, None)?;
            }

            let total = self.batch.slab.len();
            if total == 0 {
                return Ok(None);
            }

            let mut p = 0;
            while p + 4 <= total {
                let bsize = u32::from_le_bytes([
                    self.batch.slab[p],
                    self.batch.slab[p + 1],
                    self.batch.slab[p + 2],
                    self.batch.slab[p + 3],
                ]) as usize;
                if p + 4 + bsize > total {
                    break;
                }
                let start = p + 4;
                let end = start + bsize;
                BamRecRef::validate(&self.batch.slab[start..end], n_ref)?;
                spans.push((start, end));
                p = end;
            }
            self.pos = p;

            if !spans.is_empty() {
                return Ok(Some((&self.batch.slab[..p], spans.as_slice())));
            }
            if !got_more {
                if self.pos < total {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated BAM record at EOF",
                    ));
                }
                return Ok(None);
            }
        }
    }

    /// Compatibility batch reader copying into caller slab (for `AlignmentInput`).
    pub fn next_record_batch(
        &mut self,
        max_bytes: usize,
        slab: &mut Vec<u8>,
        spans: &mut Vec<(usize, usize)>,
    ) -> io::Result<bool> {
        slab.clear();
        spans.clear();
        while slab.len() < max_bytes {
            match self.next_record()? {
                Some(rec) => {
                    let s = slab.len();
                    slab.extend_from_slice(rec.raw);
                    spans.push((s, slab.len()));
                }
                None => break,
            }
        }
        Ok(!spans.is_empty())
    }
}

#[allow(dead_code)]
pub fn is_bam_file<P: AsRef<Path>>(path: P) -> io::Result<bool> {
    use std::fs::File;
    use std::io::Read;
    let mut f = File::open(path)?;
    let mut magic = [0u8; 4];
    let n = f.read(&mut magic)?;
    if n >= 2 && magic[0] == 0x1f && magic[1] == 0x8b {
        return Ok(true);
    }
    if n == 4 && &magic == b"BAM\x01" {
        return Ok(true);
    }
    Ok(false)
}
