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
use std::sync::OnceLock;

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
fn copy_seq_until_gt(src: &[u8], dst: &mut Vec<u8>) -> usize {
    let base = dst.len();
    dst.reserve(src.len().min(65536));
    let cap = dst.capacity() - base;
    if cap >= src.len() {
        let mut wrote = 0usize;
        let consumed = match fasta_isa() {
            FastaIsa::Avx512 => unsafe { mmsf_copy_seq_avx512(src.as_ptr(), src.len(), dst.as_mut_ptr().add(base), &mut wrote) },
            FastaIsa::Avx2 => unsafe { mmsf_copy_seq_avx2(src.as_ptr(), src.len(), dst.as_mut_ptr().add(base), &mut wrote) },
            FastaIsa::Scalar => {
                let mut i = 0;
                while i < src.len() && src[i] != b'>' {
                    let c = src[i];
                    if c > b' ' {
                        unsafe { *dst.as_mut_ptr().add(base + wrote) = c };
                        wrote += 1;
                    }
                    i += 1;
                }
                i
            }
        };
        unsafe { dst.set_len(base + wrote) };
        return consumed;
    }
    // Chunked fallback for huge sequences > 64KB without over-reserving the rest of the file.
    let mut pos = 0usize;
    while pos < src.len() {
        let step = (src.len() - pos).min(65536);
        let cur_len = dst.len();
        dst.reserve(step);
        let mut wrote = 0usize;
        let consumed = match fasta_isa() {
            FastaIsa::Avx512 => unsafe { mmsf_copy_seq_avx512(src.as_ptr().add(pos), step, dst.as_mut_ptr().add(cur_len), &mut wrote) },
            FastaIsa::Avx2 => unsafe { mmsf_copy_seq_avx2(src.as_ptr().add(pos), step, dst.as_mut_ptr().add(cur_len), &mut wrote) },
            FastaIsa::Scalar => {
                let mut i = 0;
                while i < step && src[pos + i] != b'>' {
                    let c = src[pos + i];
                    if c > b' ' {
                        unsafe { *dst.as_mut_ptr().add(cur_len + wrote) = c };
                        wrote += 1;
                    }
                    i += 1;
                }
                i
            }
        };
        unsafe { dst.set_len(cur_len + wrote) };
        pos += consumed;
        if consumed < step || (pos < src.len() && src[pos] == b'>') {
            break;
        }
    }
    pos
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

    /// Reorder entries into the key order MMseqs2 `createdb --shuffle 1` produces:
    /// FASTA index i goes to split i % 32; keys are assigned split by split, in input order.
    pub fn createdb_shuffled(self) -> SeqDb {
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
        self.permuted(&order)
    }

    /// New database whose entry k is entry `order[k]` of `self`.
    pub fn permuted(&self, order: &[usize]) -> SeqDb {
        self.permuted_threads(order, 1)
    }

    /// Parallel permutation of `self` by `order`.
    pub fn permuted_threads(&self, order: &[usize], threads: usize) -> SeqDb {
        let m = order.len();
        let threads = effective_threads(threads);
        if threads <= 1 || m < 4096 {
            let mut raw_tot = 0usize;
            let mut hdr_tot = 0usize;
            let mut id_tot = 0usize;
            for &i in order {
                raw_tot += self.len[i] as usize;
                hdr_tot += self.hdr_off[i + 1] - self.hdr_off[i];
                id_tot += self.id_off[i + 1] - self.id_off[i];
            }
            let mut db = SeqDb {
                hdr_buf: Vec::with_capacity(hdr_tot),
                hdr_off: Vec::with_capacity(m + 1),
                id_buf: Vec::with_capacity(id_tot),
                id_off: Vec::with_capacity(m + 1),
                raw: Vec::with_capacity(raw_tot),
                enc: Vec::with_capacity(raw_tot),
                off: Vec::with_capacity(m),
                len: Vec::with_capacity(m),
            };
            db.hdr_off.push(0);
            db.id_off.push(0);
            for &i in order {
                db.off.push(db.raw.len());
                db.len.push(self.len[i]);
                db.raw.extend_from_slice(self.raw_seq(i));
                db.enc.extend_from_slice(self.seq(i));
                db.hdr_buf.extend_from_slice(self.header_bytes(i));
                db.hdr_off.push(db.hdr_buf.len());
                db.id_buf.extend_from_slice(self.id_bytes(i));
                db.id_off.push(db.id_buf.len());
            }
            return db;
        }

        let mut off = Vec::with_capacity(m);
        let mut len = Vec::with_capacity(m);
        let mut hdr_off = Vec::with_capacity(m + 1);
        let mut id_off = Vec::with_capacity(m + 1);
        hdr_off.push(0usize);
        id_off.push(0usize);
        let mut raw_tot = 0usize;
        let mut hdr_tot = 0usize;
        let mut id_tot = 0usize;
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
        let mut raw: Vec<u8> = Vec::with_capacity(raw_tot);
        let mut enc: Vec<u8> = Vec::with_capacity(raw_tot);
        let mut hdr_buf: Vec<u8> = Vec::with_capacity(hdr_tot);
        let mut id_buf: Vec<u8> = Vec::with_capacity(id_tot);
        // SAFETY: every byte in 0..*_tot is initialized in the disjoint par_for below.
        unsafe {
            raw.set_len(raw_tot);
            enc.set_len(raw_tot);
            hdr_buf.set_len(hdr_tot);
            id_buf.set_len(id_tot);
        }
        let raw_p = SendPtr(raw.as_mut_ptr());
        let enc_p = SendPtr(enc.as_mut_ptr());
        let hdr_p = SendPtr(hdr_buf.as_mut_ptr());
        let id_p = SendPtr(id_buf.as_mut_ptr());
        let off_ref = &off;
        let hdr_off_ref = &hdr_off;
        let id_off_ref = &id_off;
        par_for(m, threads, 2048, |_, k| {
            let i = order[k];
            let l = self.len[i] as usize;
            let dst_r = off_ref[k];
            let src_r = self.off[i];
            let rp = &raw_p;
            let ep = &enc_p;
            let hp = &hdr_p;
            let ip = &id_p;
            unsafe {
                std::ptr::copy_nonoverlapping(self.raw.as_ptr().add(src_r), rp.0.add(dst_r), l);
                std::ptr::copy_nonoverlapping(self.enc.as_ptr().add(src_r), ep.0.add(dst_r), l);
                let h0 = self.hdr_off[i];
                let hl = self.hdr_off[i + 1] - h0;
                std::ptr::copy_nonoverlapping(self.hdr_buf.as_ptr().add(h0), hp.0.add(hdr_off_ref[k]), hl);
                let i0 = self.id_off[i];
                let il = self.id_off[i + 1] - i0;
                std::ptr::copy_nonoverlapping(self.id_buf.as_ptr().add(i0), ip.0.add(id_off_ref[k]), il);
            }
        });
        SeqDb { hdr_buf, hdr_off, id_buf, id_off, raw, enc, off, len }
    }

    pub fn read_fasta(path: &str, m: &SubMatrix) -> Result<SeqDb, String> {
        Self::read_fasta_threads(path, m, effective_threads(8))
    }

    pub fn read_fasta_threads(path: &str, m: &SubMatrix, threads: usize) -> Result<SeqDb, String> {
        let mut f = std::fs::File::open(path).map_err(|e| format!("cannot open {path}: {e}"))?;
        let hint = f.metadata().map(|md| md.len() as usize).unwrap_or(0);
        let mut buf = Vec::with_capacity(hint.saturating_add(1));
        f.read_to_end(&mut buf).map_err(|e| format!("cannot read {path}: {e}"))?;
        if buf.len() >= 2 && buf[0] == 0x1f && buf[1] == 0x8b {
            buf = crate::inflate::gunzip(&buf).map_err(|e| format!("{path}: {e}"))?;
        }
        Self::parse_fasta_threads(&buf, m, threads).map_err(|e| format!("{path}: {e}"))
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
        // Only split across threads when buffer is >= 256 KB.
        let nchunks = if threads <= 1 || n - pos < (1 << 18) { 1 } else { threads };
        let mut cuts = Vec::with_capacity(nchunks + 1);
        cuts.push(pos);
        for c in 1..nchunks {
            let target = pos + ((n - pos) * c) / nchunks;
            if target <= *cuts.last().unwrap() {
                continue;
            }
            // Advance to next '\n>' boundary.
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

        struct ChunkOut {
            hdr_buf: Vec<u8>,
            hdr_off: Vec<usize>,
            id_buf: Vec<u8>,
            id_off: Vec<usize>,
            raw: Vec<u8>,
            len: Vec<u32>,
        }

        let parse_chunk = |slice: &[u8]| -> Result<ChunkOut, String> {
            let est_seqs = (slice.len() / 256).max(16);
            let mut hdr_buf = Vec::with_capacity(slice.len() / 6 + 64);
            let mut hdr_off = Vec::with_capacity(est_seqs + 1);
            let mut id_buf = Vec::with_capacity(est_seqs * 12);
            let mut id_off = Vec::with_capacity(est_seqs + 1);
            let mut raw = Vec::with_capacity(slice.len());
            let mut len = Vec::with_capacity(est_seqs);
            hdr_off.push(0);
            id_off.push(0);
            let mut p = 0usize;
            let sl = slice.len();
            while p < sl {
                debug_assert_eq!(slice[p], b'>');
                p += 1;
                let hstart = p;
                let nl = find_byte(&slice[p..], b'\n');
                p += nl;
                let mut hend = p;
                if hend > hstart && slice[hend - 1] == b'\r' {
                    hend -= 1;
                }
                let hline = &slice[hstart..hend];
                let name_end = hline.iter().position(|c| c.is_ascii_whitespace()).unwrap_or(hline.len());
                if name_end == 0 {
                    return Err(format!("FASTA entry {} has an empty name", len.len()));
                }
                let mut cstart = name_end;
                while cstart < hline.len() && (hline[cstart] == b' ' || hline[cstart] == b'\t') {
                    cstart += 1;
                }
                let h0 = hdr_buf.len();
                let name = &hline[..name_end];
                if hline.is_ascii() {
                    hdr_buf.extend_from_slice(name);
                    if cstart < hline.len() {
                        hdr_buf.push(b' ');
                        hdr_buf.extend_from_slice(&hline[cstart..]);
                    }
                } else {
                    let s1 = String::from_utf8_lossy(name);
                    hdr_buf.extend_from_slice(s1.as_bytes());
                    if cstart < hline.len() {
                        hdr_buf.push(b' ');
                        let s2 = String::from_utf8_lossy(&hline[cstart..]);
                        hdr_buf.extend_from_slice(s2.as_bytes());
                    }
                }
                let h1 = hdr_buf.len();
                hdr_off.push(h1);
                let id_slice = parse_fasta_header_id_bytes(&hdr_buf[h0..h1]);
                id_buf.extend_from_slice(id_slice);
                id_off.push(id_buf.len());

                if p < sl && slice[p] == b'\n' {
                    p += 1;
                }
                let r0 = raw.len();
                let consumed = copy_seq_until_gt(&slice[p..], &mut raw);
                p += consumed;
                len.push((raw.len() - r0) as u32);
            }
            Ok(ChunkOut { hdr_buf, hdr_off, id_buf, id_off, raw, len })
        };

        let nc = cuts.len() - 1;
        let parts: Vec<Result<ChunkOut, String>> = if nc == 1 {
            vec![parse_chunk(&buf[cuts[0]..cuts[1]])]
        } else {
            let mut results: Vec<Option<Result<ChunkOut, String>>> = (0..nc).map(|_| None).collect();
            let ptr = SendPtr(results.as_mut_ptr());
            let cuts_ref = &cuts;
            par_for(nc, nc, 1, |_, ci| {
                let p = &ptr;
                let r = parse_chunk(&buf[cuts_ref[ci]..cuts_ref[ci + 1]]);
                // SAFETY: disjoint chunk index ci.
                unsafe { *p.0.add(ci) = Some(r) };
            });
            results.into_iter().map(|o| o.unwrap()).collect()
        };
        let mut chunks = Vec::with_capacity(nc);
        for r in parts {
            chunks.push(r?);
        }

        let lut27 = build_lut27(&m.aa2num, X);
        if chunks.len() == 1 {
            let c = chunks.pop().unwrap();
            let nseq = c.len.len();
            let mut off = Vec::with_capacity(nseq);
            let mut cur = 0usize;
            for &l in &c.len {
                off.push(cur);
                cur += l as usize;
            }
            let mut enc = vec![0u8; c.raw.len()];
            translate_aa_simd(&c.raw, &mut enc, &lut27, &m.aa2num);
            return Ok(SeqDb {
                hdr_buf: c.hdr_buf,
                hdr_off: c.hdr_off,
                id_buf: c.id_buf,
                id_off: c.id_off,
                raw: c.raw,
                enc,
                off,
                len: c.len,
            });
        }

        // Compute prefix sums across chunks and assemble in parallel (with fused SIMD raw->enc!).
        let mut seq_offs = Vec::with_capacity(nc + 1);
        let mut raw_offs = Vec::with_capacity(nc + 1);
        let mut hdr_offs = Vec::with_capacity(nc + 1);
        let mut id_offs = Vec::with_capacity(nc + 1);
        let (mut st, mut rt, mut ht, mut it) = (0usize, 0usize, 0usize, 0usize);
        for c in &chunks {
            seq_offs.push(st);
            raw_offs.push(rt);
            hdr_offs.push(ht);
            id_offs.push(it);
            st += c.len.len();
            rt += c.raw.len();
            ht += c.hdr_buf.len();
            it += c.id_buf.len();
        }
        seq_offs.push(st);
        raw_offs.push(rt);
        hdr_offs.push(ht);
        id_offs.push(it);

        let mut hdr_buf: Vec<u8> = Vec::with_capacity(ht);
        let mut hdr_off: Vec<usize> = Vec::with_capacity(st + 1);
        let mut id_buf: Vec<u8> = Vec::with_capacity(it);
        let mut id_off: Vec<usize> = Vec::with_capacity(st + 1);
        let mut raw: Vec<u8> = Vec::with_capacity(rt);
        let mut enc: Vec<u8> = Vec::with_capacity(rt);
        let mut off: Vec<usize> = Vec::with_capacity(st);
        let mut len: Vec<u32> = Vec::with_capacity(st);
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
        hdr_off[0] = 0;
        id_off[0] = 0;

        let hp = SendPtr(hdr_buf.as_mut_ptr());
        let hop = SendPtr(hdr_off.as_mut_ptr());
        let ip = SendPtr(id_buf.as_mut_ptr());
        let iop = SendPtr(id_off.as_mut_ptr());
        let rp = SendPtr(raw.as_mut_ptr());
        let ep = SendPtr(enc.as_mut_ptr());
        let op = SendPtr(off.as_mut_ptr());
        let lp = SendPtr(len.as_mut_ptr());
        let chunks_ref = &chunks;
        let seq_offs_ref = &seq_offs;
        let raw_offs_ref = &raw_offs;
        let hdr_offs_ref = &hdr_offs;
        let id_offs_ref = &id_offs;
        let lut27_ref = &lut27;
        let aa2num_ref = &m.aa2num;

        par_for(nc, nc, 1, |_, ci| {
            let c = &chunks_ref[ci];
            let s0 = seq_offs_ref[ci];
            let r0 = raw_offs_ref[ci];
            let h0 = hdr_offs_ref[ci];
            let i0 = id_offs_ref[ci];
            let (hp, hop, ip, iop, rp, ep, op, lp) = (&hp, &hop, &ip, &iop, &rp, &ep, &op, &lp);
            unsafe {
                std::ptr::copy_nonoverlapping(c.hdr_buf.as_ptr(), hp.0.add(h0), c.hdr_buf.len());
                std::ptr::copy_nonoverlapping(c.id_buf.as_ptr(), ip.0.add(i0), c.id_buf.len());
                std::ptr::copy_nonoverlapping(c.raw.as_ptr(), rp.0.add(r0), c.raw.len());
                std::ptr::copy_nonoverlapping(c.len.as_ptr(), lp.0.add(s0), c.len.len());
                let enc_dst = std::slice::from_raw_parts_mut(ep.0.add(r0), c.raw.len());
                translate_aa_simd(&c.raw, enc_dst, lut27_ref, aa2num_ref);
                let mut cur_r = r0;
                for (k, &l) in c.len.iter().enumerate() {
                    *op.0.add(s0 + k) = cur_r;
                    cur_r += l as usize;
                    *hop.0.add(s0 + k + 1) = h0 + c.hdr_off[k + 1];
                    *iop.0.add(s0 + k + 1) = i0 + c.id_off[k + 1];
                }
            }
        });
        Ok(SeqDb { hdr_buf, hdr_off, id_buf, id_off, raw, enc, off, len })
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
        assert_eq!(a.n(), b.n());
        assert_eq!(a.raw, b.raw);
        assert_eq!(a.enc, b.enc);
        assert_eq!(a.hdr_buf, b.hdr_buf);
        assert_eq!(a.hdr_off, b.hdr_off);
        assert_eq!(a.id_buf, b.id_buf);
        assert_eq!(a.id_off, b.id_off);
    }
}
