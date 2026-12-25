//! Bowtie 1 (v0.12.7) stock-compatible `.ebwt` index builder, loader, and fast cache-aligned FM-index.
//!
//! File format compatibility:
//! - `<base>.1.ebwt`, `<base>.2.ebwt`: forward FM-index + SA samples
//! - `<base>.rev.1.ebwt`, `<base>.rev.2.ebwt`: per-fragment-reversed FM-index + SA samples
//! - `<base>.3.ebwt`, `<base>.4.ebwt`: reference stretch metadata + 2-bit packed unambiguous DNA

use crate::cli::BuildArgs;
use crate::sais::build_sa_dna_gt;
use crate::seqio::read_reference_sequences;
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::time::Instant;

const BOWTIE1_LINE_RATE: u32 = 6;
const BOWTIE1_LINES_PER_SIDE: u32 = 1;
const BOWTIE1_SIDE_SZ: usize = 64; // (1 << 6) * 1
const BOWTIE1_SIDE_BWT_LEN: usize = 224; // 56 * 4

/// 64-byte single-cache-line planar FM-index block covering 128 BWT rows (`row >> 7`, `row & 127`).
/// `valid` bitmask has 0 at `z_off` and padding slots, making `occ(row, c)` completely branchless.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default)]
pub struct FmBlock {
    pub occ: [u32; 4],
    pub b0: [u64; 2],
    pub b1: [u64; 2],
    pub valid: [u64; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct RStart {
    pub joined_off: u32,
    pub ref_idx: u32,
    pub ref_off: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct RefRecord {
    pub ambig_before: u32,
    pub len: u32,
    pub first: u8,
}

pub struct FmHalf {
    pub len: u32,
    pub bwt_len: u32,
    pub z_off: u32,
    pub off_rate: u32,
    pub off_mask: u32,
    pub fchr: [u32; 5],
    pub blocks: Vec<FmBlock>,
    pub sa_samples: Vec<u32>,
    pub ftab_k: u32,
    pub ftab: Vec<u32>,
    pub eftab: Vec<u32>,
    /// Fast direct lookup table for `fast_k`-mers (skipping first `fast_k` backward steps).
    /// Entry `c` gives `[fast_lo[c], fast_hi[c])` (or if using compact prefix array, `fast_lo`/`fast_hi`).
    pub fast_k: u32,
    pub fast_lo: Vec<u32>,
    pub fast_hi: Vec<u32>,
}

pub struct EbwtIndex {
    pub fwd: FmHalf,
    pub rev: FmHalf,
    pub n_pat: u32,
    pub plen: Vec<u32>,
    pub ref_names: Vec<String>,
    pub ref_short_names: Vec<String>,
    pub rstarts: Vec<RStart>,
    /// Length of each unambiguous fragment in `rstarts`, matching `rstarts.len()`.
    pub frag_lens: Vec<u32>,
    /// 2-bit LSB-packed unambiguous joined reference sequence (`.4.ebwt`).
    pub ref_packed: Vec<u8>,
}

impl FmHalf {
    /// Count occurrences of base `c` (`0..4`) strictly before row `row` (`0..=bwt_len`).
    #[inline(always)]
    pub fn occ(&self, row: u32, c: u8) -> u32 {
        let blk_idx = (row >> 7) as usize;
        let off = row & 127;
        let blk = unsafe { self.blocks.get_unchecked(blk_idx) };
        let base = blk.occ[c as usize];
        if off == 0 {
            return base;
        }
        let m0 = if (c & 1) != 0 { blk.b0[0] } else { !blk.b0[0] };
        let m1 = if (c & 2) != 0 { blk.b1[0] } else { !blk.b1[0] };
        let hit0 = m0 & m1 & blk.valid[0];
        if off <= 64 {
            let mask0 = if off == 64 { u64::MAX } else { (1u64 << off) - 1 };
            return base + (hit0 & mask0).count_ones();
        }
        let n0 = hit0.count_ones();
        let m0_1 = if (c & 1) != 0 { blk.b0[1] } else { !blk.b0[1] };
        let m1_1 = if (c & 2) != 0 { blk.b1[1] } else { !blk.b1[1] };
        let hit1 = m0_1 & m1_1 & blk.valid[1];
        let mask1 = (1u64 << (off - 64)) - 1;
        base + n0 + (hit1 & mask1).count_ones()
    }

    /// Count occurrences of all 4 bases strictly before `row` in a single cache-line fetch.
    #[inline(always)]
    pub fn occ4(&self, row: u32) -> [u32; 4] {
        let blk_idx = (row >> 7) as usize;
        let off = row & 127;
        let blk = unsafe { self.blocks.get_unchecked(blk_idx) };
        if off == 0 {
            return blk.occ;
        }
        let mask0 = if off >= 64 { u64::MAX } else { (1u64 << off) - 1 };
        let v0 = blk.valid[0] & mask0;
        let a0 = !blk.b0[0] & !blk.b1[0] & v0;
        let c0 = blk.b0[0] & !blk.b1[0] & v0;
        let g0 = !blk.b0[0] & blk.b1[0] & v0;
        let t0 = blk.b0[0] & blk.b1[0] & v0;
        if off <= 64 {
            return [
                blk.occ[0] + a0.count_ones(),
                blk.occ[1] + c0.count_ones(),
                blk.occ[2] + g0.count_ones(),
                blk.occ[3] + t0.count_ones(),
            ];
        }
        let mask1 = (1u64 << (off - 64)) - 1;
        let v1 = blk.valid[1] & mask1;
        let a1 = !blk.b0[1] & !blk.b1[1] & v1;
        let c1 = blk.b0[1] & !blk.b1[1] & v1;
        let g1 = !blk.b0[1] & blk.b1[1] & v1;
        let t1 = blk.b0[1] & blk.b1[1] & v1;
        [
            blk.occ[0] + a0.count_ones() + a1.count_ones(),
            blk.occ[1] + c0.count_ones() + c1.count_ones(),
            blk.occ[2] + g0.count_ones() + g1.count_ones(),
            blk.occ[3] + t0.count_ones() + t1.count_ones(),
        ]
    }

    #[inline(always)]
    pub fn lf_step(&self, lo: u32, hi: u32, c: u8) -> (u32, u32) {
        let f = self.fchr[c as usize];
        (f + self.occ(lo, c), f + self.occ(hi, c))
    }

    #[inline(always)]
    pub fn bwt_char(&self, row: u32) -> Option<u8> {
        let blk = unsafe { self.blocks.get_unchecked((row >> 7) as usize) };
        let off = row & 127;
        let word = (off >> 6) as usize;
        let bit = off & 63;
        if ((blk.valid[word] >> bit) & 1) == 0 {
            return None;
        }
        let lo = ((blk.b0[word] >> bit) & 1) as u8;
        let hi = ((blk.b1[word] >> bit) & 1) as u8;
        Some(lo | (hi << 1))
    }

    /// Resolve BWT row `row` to its suffix offset `sa[row]` in `0..=len`.
    #[inline]
    pub fn locate(&self, mut row: u32) -> u32 {
        let mut steps = 0u32;
        while (row & self.off_mask) != 0 {
            match self.bwt_char(row) {
                None => return steps, // hit z_off => sa[z_off] == 0
                Some(c) => {
                    row = self.fchr[c as usize] + self.occ(row, c);
                    steps += 1;
                }
            }
        }
        self.sa_samples[(row >> self.off_rate) as usize] + steps
    }

    /// Exact backward search for `pattern` (`0..4` codes) returning `(lo, hi, matched_offset)`
    /// where `matched_offset == 0` means full pattern matched, OR `matched_offset > 0` means
    /// the interval narrowed to a unique hit (`hi - lo == 1`) at suffix `pattern[matched_offset..]`
    /// with > 16 bases left, allowing immediate 1-shot locate + SIMD reference verification!
    #[inline]
    pub fn exact_range_fast(&self, pattern: &[u8]) -> (u32, u32, usize) {
        let m = pattern.len();
        if m == 0 {
            return (0, self.bwt_len, 0);
        }
        let k = self.fast_k as usize;
        let (mut lo, mut hi, mut i) = if m >= k && k > 0 {
            let mut code = 0usize;
            let start = m - k;
            for &b in &pattern[start..m] {
                if b >= 4 {
                    return (0, 0, 0);
                }
                code = (code << 2) | (b as usize);
            }
            (
                unsafe { *self.fast_lo.get_unchecked(code) },
                unsafe { *self.fast_hi.get_unchecked(code) },
                start,
            )
        } else {
            (0u32, self.bwt_len, m)
        };
        while i > 0 && lo < hi {
            if hi - lo == 1 && i > 14 {
                return (lo, hi, i);
            }
            i -= 1;
            let c = unsafe { *pattern.get_unchecked(i) };
            if c >= 4 {
                return (0, 0, 0);
            }
            let f = self.fchr[c as usize];
            lo = f + self.occ(lo, c);
            hi = f + self.occ(hi, c);
        }
        (lo, hi, 0)
    }

    /// Exact backward search for `pattern` (`0..4` codes) returning `[lo, hi)`.
    #[inline]
    pub fn exact_range(&self, pattern: &[u8]) -> (u32, u32) {
        let m = pattern.len();
        if m == 0 {
            return (0, self.bwt_len);
        }
        let k = self.fast_k as usize;
        if m >= k && k > 0 {
            let mut code = 0usize;
            let start = m - k;
            for &b in &pattern[start..m] {
                if b >= 4 {
                    return (0, 0);
                }
                code = (code << 2) | (b as usize);
            }
            let mut lo = unsafe { *self.fast_lo.get_unchecked(code) };
            let mut hi = unsafe { *self.fast_hi.get_unchecked(code) };
            let mut i = start;
            while i > 0 && lo < hi {
                i -= 1;
                let c = unsafe { *pattern.get_unchecked(i) };
                if c >= 4 {
                    return (0, 0);
                }
                let f = self.fchr[c as usize];
                lo = f + self.occ(lo, c);
                hi = f + self.occ(hi, c);
            }
            return (lo, hi);
        }
        let mut lo = 0u32;
        let mut hi = self.bwt_len;
        for &c in pattern.iter().rev() {
            if c >= 4 {
                return (0, 0);
            }
            let f = self.fchr[c as usize];
            lo = f + self.occ(lo, c);
            hi = f + self.occ(hi, c);
            if lo >= hi {
                return (0, 0);
            }
        }
        (lo, hi)
    }

    #[inline]
    pub fn ftab_range(&self, code: usize) -> (u32, u32) {
        let raw_lo = self.ftab[code];
        let lo = if raw_lo >= 0x8000_0000 {
            let ei = (!raw_lo) as usize;
            self.eftab[ei * 2 + 1]
        } else {
            raw_lo
        };
        let raw_hi = self.ftab[code + 1];
        let hi = if raw_hi >= 0x8000_0000 {
            let ei = (!raw_hi) as usize;
            self.eftab[ei * 2]
        } else {
            raw_hi
        };
        (lo, hi)
    }

    fn build_fast_lookup(&mut self) {
        // Keep fast_k = 10 (8 MB lo+hi, fits cleanly in L3 cache and matches default Bowtie 1
        // ftabChars=10 with zero expansion cost; expands ftab_k < 10 in <3 ms for small tables).
        let target_k = if self.len >= 100_000 {
            10u32
        } else {
            self.ftab_k.min(10)
        };
        let n_entries = 1usize << (2 * target_k);
        if target_k == self.ftab_k {
            let mut lo = vec![0u32; n_entries];
            let mut hi = vec![0u32; n_entries];
            for c in 0..n_entries {
                let (l, h) = self.ftab_range(c);
                lo[c] = l;
                hi[c] = h;
            }
            self.fast_k = target_k;
            self.fast_lo = lo;
            self.fast_hi = hi;
            return;
        }
        if target_k > self.ftab_k {
            // Iteratively prepend one base at a time from ftab_k up to target_k.
            let mut cur_k = self.ftab_k;
            let n0 = 1usize << (2 * cur_k);
            let mut cur_lo = vec![0u32; n0];
            let mut cur_hi = vec![0u32; n0];
            for c in 0..n0 {
                let (l, h) = self.ftab_range(c);
                cur_lo[c] = l;
                cur_hi[c] = h;
            }
            while cur_k < target_k {
                let prev_n = 1usize << (2 * cur_k);
                let next_n = prev_n * 4;
                let mut next_lo = vec![0u32; next_n];
                let mut next_hi = vec![0u32; next_n];
                let shift = 2 * cur_k;
                for suf in 0..prev_n {
                    let l = cur_lo[suf];
                    let h = cur_hi[suf];
                    if l < h {
                        let o_lo = self.occ4(l);
                        let o_hi = self.occ4(h);
                        for base in 0..4usize {
                            let code = (base << shift) | suf;
                            let f = self.fchr[base];
                            next_lo[code] = f + o_lo[base];
                            next_hi[code] = f + o_hi[base];
                        }
                    }
                }
                cur_lo = next_lo;
                cur_hi = next_hi;
                cur_k += 1;
            }
            self.fast_k = target_k;
            self.fast_lo = cur_lo;
            self.fast_hi = cur_hi;
        } else {
            // target_k < ftab_k: compute directly from fchr
            let mut lo = vec![0u32; n_entries];
            let mut hi = vec![0u32; n_entries];
            let diff = 2 * (self.ftab_k - target_k);
            let span = 1usize << diff;
            for c in 0..n_entries {
                let (l, _) = self.ftab_range(c * span);
                let (_, h) = self.ftab_range((c + 1) * span - 1);
                lo[c] = l;
                hi[c] = h;
            }
            self.fast_k = target_k;
            self.fast_lo = lo;
            self.fast_hi = hi;
        }
    }
}

impl EbwtIndex {
    /// Map a forward joined-reference coordinate `[joined_off .. joined_off + read_len)`
    /// to `(ref_idx, ref_off)` ONLY if the entire alignment lies strictly inside a single
    /// unambiguous fragment (never crossing an `N` stretch or contig boundary).
    #[inline]
    pub fn joined_to_ref(&self, joined_off: u32, read_len: u32) -> Option<(u32, u32)> {
        if self.rstarts.len() == 1 {
            let rs = unsafe { *self.rstarts.get_unchecked(0) };
            let flen = unsafe { *self.frag_lens.get_unchecked(0) };
            let intra = joined_off.checked_sub(rs.joined_off)?;
            if intra + read_len > flen {
                return None;
            }
            return Some((rs.ref_idx, rs.ref_off + intra));
        }
        let idx = self
            .rstarts
            .partition_point(|r| r.joined_off <= joined_off)
            .checked_sub(1)?;
        let rs = unsafe { *self.rstarts.get_unchecked(idx) };
        let flen = unsafe { *self.frag_lens.get_unchecked(idx) };
        let intra = joined_off - rs.joined_off;
        if intra + read_len > flen {
            return None;
        }
        Some((rs.ref_idx, rs.ref_off + intra))
    }

    /// Map a reverse-index joined offset (where each fragment is reversed in place)
    /// for a match of length `match_len` at `rev_joined_off` back to the forward
    /// joined offset of the match start!
    ///
    /// Suppose fragment `f` has `joined_off = J`, `len = F`.
    /// In the reverse index, fragment `f` occupies `[J .. J+F)` with `rev[J + t] = fwd[J + F - 1 - t]`.
    /// So a substring at `rev[rev_off .. rev_off + match_len)` corresponds to forward
    /// `[J + F - (rev_off - J + match_len) .. J + F - (rev_off - J))`!
    #[inline]
    pub fn rev_joined_to_fwd_joined(&self, rev_joined_off: u32, match_len: u32) -> Option<u32> {
        if self.rstarts.len() == 1 {
            let rs = unsafe { *self.rstarts.get_unchecked(0) };
            let flen = unsafe { *self.frag_lens.get_unchecked(0) };
            let intra = rev_joined_off.checked_sub(rs.joined_off)?;
            if intra + match_len > flen {
                return None;
            }
            return Some(rs.joined_off + flen - intra - match_len);
        }
        let idx = self
            .rstarts
            .partition_point(|r| r.joined_off <= rev_joined_off)
            .checked_sub(1)?;
        let rs = unsafe { *self.rstarts.get_unchecked(idx) };
        let flen = unsafe { *self.frag_lens.get_unchecked(idx) };
        let intra = rev_joined_off - rs.joined_off;
        if intra + match_len > flen {
            return None;
        }
        Some(rs.joined_off + flen - intra - match_len)
    }

    /// Given `(ref_idx, ref_off)` and `len`, return the forward `joined_off` if valid inside a single fragment.
    #[inline]
    pub fn ref_to_joined(&self, ref_idx: u32, ref_off: u32, len: u32) -> Option<u32> {
        if self.rstarts.len() == 1 {
            let rs = unsafe { *self.rstarts.get_unchecked(0) };
            if rs.ref_idx != ref_idx {
                return None;
            }
            let flen = unsafe { *self.frag_lens.get_unchecked(0) };
            let intra = ref_off.checked_sub(rs.ref_off)?;
            if intra + len > flen {
                return None;
            }
            return Some(rs.joined_off + intra);
        }
        // Binary search by (ref_idx, ref_off) in rstarts (which is strictly sorted by (ref_idx, ref_off))
        let idx = self
            .rstarts
            .partition_point(|r| (r.ref_idx, r.ref_off) <= (ref_idx, ref_off))
            .checked_sub(1)?;
        let rs = unsafe { *self.rstarts.get_unchecked(idx) };
        if rs.ref_idx != ref_idx {
            return None;
        }
        let flen = unsafe { *self.frag_lens.get_unchecked(idx) };
        let intra = ref_off - rs.ref_off;
        if intra + len > flen {
            return None;
        }
        Some(rs.joined_off + intra)
    }
}

fn read_u32_le(buf: &[u8], pos: &mut usize) -> io::Result<u32> {
    if *pos + 4 > buf.len() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "corrupt/truncated .ebwt file",
        ));
    }
    let v = u32::from_le_bytes([buf[*pos], buf[*pos + 1], buf[*pos + 2], buf[*pos + 3]]);
    *pos += 4;
    Ok(v)
}

fn write_u32_le<W: Write>(w: &mut W, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn read_file_all(path: &str) -> io::Result<Vec<u8>> {
    let mut f = File::open(path).map_err(|e| {
        io::Error::new(e.kind(), format!("failed to open index file '{path}': {e}"))
    })?;
    let meta = f.metadata()?;
    let mut buf = Vec::with_capacity(meta.len() as usize);
    f.read_to_end(&mut buf)?;
    Ok(buf)
}

/// Parse one half (`.1.ebwt` + `.2.ebwt`, or `.rev.1.ebwt` + `.rev.2.ebwt`) into an `FmHalf`
/// plus optional metadata (`plen`, `rstarts`, `ref_names`).
type EbwtHalfLoaded = (FmHalf, u32, Vec<u32>, Vec<RStart>, Vec<String>);

fn load_ebwt_half(
    ebwt1_path: &str,
    ebwt2_path: &str,
) -> io::Result<EbwtHalfLoaded> {
    let b1 = read_file_all(ebwt1_path)?;
    let b2 = read_file_all(ebwt2_path)?;
    let mut pos = 0usize;

    let one = read_u32_le(&b1, &mut pos)?;
    if one != 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid endianness/magic ({one}) in {ebwt1_path}"),
        ));
    }
    let len = read_u32_le(&b1, &mut pos)?;
    let line_rate = read_u32_le(&b1, &mut pos)?;
    let lines_per_side = read_u32_le(&b1, &mut pos)?;
    let off_rate = read_u32_le(&b1, &mut pos)?;
    let ftab_chars = read_u32_le(&b1, &mut pos)?;
    let flags = read_u32_le(&b1, &mut pos)?;
    if (flags as i32) >= 0 && (flags & 1) != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "colorspace .ebwt index is not supported",
        ));
    }
    let n_pat = read_u32_le(&b1, &mut pos)?;
    let mut plen = Vec::with_capacity(n_pat as usize);
    for _ in 0..n_pat {
        plen.push(read_u32_le(&b1, &mut pos)?);
    }
    let n_frag = read_u32_le(&b1, &mut pos)?;
    let mut rstarts = Vec::with_capacity(n_frag as usize);
    for _ in 0..n_frag {
        let joined_off = read_u32_le(&b1, &mut pos)?;
        let ref_idx = read_u32_le(&b1, &mut pos)?;
        let ref_off = read_u32_le(&b1, &mut pos)?;
        rstarts.push(RStart {
            joined_off,
            ref_idx,
            ref_off,
        });
    }

    let side_sz = (1usize << line_rate) * (lines_per_side as usize);
    if side_sz <= 8 || side_sz > 4096 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported ebwt side_sz={side_sz}"),
        ));
    }
    let side_bwt_bytes = side_sz - 8;
    let side_bwt_len = side_bwt_bytes * 4;
    let bwt_len = len + 1;
    let mut num_sides = (bwt_len as usize).div_ceil(side_bwt_len);
    if (num_sides & 1) == 1 {
        num_sides += 1;
    }
    let ebwt_tot_len = num_sides * side_sz;
    if pos + ebwt_tot_len + 24 > b1.len() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!("truncated BWT array in {ebwt1_path}"),
        ));
    }
    let ebwt_bytes = &b1[pos..pos + ebwt_tot_len];
    pos += ebwt_tot_len;

    let z_off = read_u32_le(&b1, &mut pos)?;
    let mut fchr = [0u32; 5];
    for slot in &mut fchr {
        *slot = read_u32_le(&b1, &mut pos)?;
    }

    let ftab_len = (1usize << (2 * ftab_chars)) + 1;
    let mut ftab = Vec::with_capacity(ftab_len);
    for _ in 0..ftab_len {
        ftab.push(read_u32_le(&b1, &mut pos)?);
    }
    let eftab_len = (ftab_chars as usize) * 2;
    let mut eftab = Vec::with_capacity(eftab_len);
    for _ in 0..eftab_len {
        eftab.push(read_u32_le(&b1, &mut pos)?);
    }

    // Parse refnames: newline-separated, terminated by NUL byte.
    let mut ref_names = Vec::with_capacity(n_pat as usize);
    let tail = &b1[pos..];
    let mut cur = Vec::new();
    for &ch in tail {
        if ch == 0 {
            break;
        }
        if ch == b'\n' {
            ref_names.push(String::from_utf8_lossy(&cur).into_owned());
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        ref_names.push(String::from_utf8_lossy(&cur).into_owned());
    }
    while ref_names.len() < n_pat as usize {
        ref_names.push(ref_names.len().to_string());
    }

    // Parse .2.ebwt SA samples.
    let mut p2 = 0usize;
    let one2 = read_u32_le(&b2, &mut p2)?;
    if one2 != 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid magic in {ebwt2_path}"),
        ));
    }
    let off_step = 1u32 << off_rate;
    let expected_sa = bwt_len.div_ceil(off_step) as usize;
    if p2 + expected_sa * 4 > b2.len() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!("truncated SA samples in {ebwt2_path}"),
        ));
    }
    let mut sa_samples = Vec::with_capacity(expected_sa);
    for _ in 0..expected_sa {
        sa_samples.push(read_u32_le(&b2, &mut p2)?);
    }

    // Convert Bowtie 1 two-sided BWT blocks into 64-byte planar 128-char `FmBlock`s!
    let n_blocks = (bwt_len as usize).div_ceil(128) + 1;
    let mut blocks = vec![FmBlock::default(); n_blocks];
    let mut cum_occ = [0u32; 4];

    // Fast byte-level BWT decoding: process sides sequentially with zero division in inner loop!
    let mut row = 0usize;
    let total_rows = bwt_len as usize;
    for side_idx in 0..num_sides {
        if row >= total_rows {
            break;
        }
        let side_base = side_idx * side_sz;
        let take = (total_rows - row).min(side_bwt_len);
        if (side_idx & 1) == 0 {
            // Even side: characters stored in reverse (index 0 at char_pos = side_bwt_len - 1)
            for in_side in 0..take {
                let blk_idx = row >> 7;
                let off = row & 127;
                if off == 0 {
                    blocks[blk_idx].occ = cum_occ;
                }
                if row as u32 != z_off {
                    let char_pos = side_bwt_len - 1 - in_side;
                    let byte_val = unsafe { *ebwt_bytes.get_unchecked(side_base + (char_pos >> 2)) };
                    let c = (byte_val >> ((char_pos & 3) << 1)) & 3;
                    let word = off >> 6;
                    let bit = 1u64 << (off & 63);
                    let blk = unsafe { blocks.get_unchecked_mut(blk_idx) };
                    blk.valid[word] |= bit;
                    if (c & 1) != 0 {
                        blk.b0[word] |= bit;
                    }
                    if (c & 2) != 0 {
                        blk.b1[word] |= bit;
                    }
                    cum_occ[c as usize] += 1;
                }
                row += 1;
            }
        } else {
            // Odd side: characters stored forward
            for in_side in 0..take {
                let blk_idx = row >> 7;
                let off = row & 127;
                if off == 0 {
                    blocks[blk_idx].occ = cum_occ;
                }
                if row as u32 != z_off {
                    let byte_val = unsafe { *ebwt_bytes.get_unchecked(side_base + (in_side >> 2)) };
                    let c = (byte_val >> ((in_side & 3) << 1)) & 3;
                    let word = off >> 6;
                    let bit = 1u64 << (off & 63);
                    let blk = unsafe { blocks.get_unchecked_mut(blk_idx) };
                    blk.valid[word] |= bit;
                    if (c & 1) != 0 {
                        blk.b0[word] |= bit;
                    }
                    if (c & 2) != 0 {
                        blk.b1[word] |= bit;
                    }
                    cum_occ[c as usize] += 1;
                }
                row += 1;
            }
        }
    }
    if (bwt_len as usize).is_multiple_of(128) {
        blocks[(bwt_len as usize) >> 7].occ = cum_occ;
    }

    let mut half = FmHalf {
        len,
        bwt_len,
        z_off,
        off_rate,
        off_mask: (1u32 << off_rate) - 1,
        fchr,
        blocks,
        sa_samples,
        ftab_k: ftab_chars,
        ftab,
        eftab,
        fast_k: 0,
        fast_lo: Vec::new(),
        fast_hi: Vec::new(),
    };
    half.build_fast_lookup();

    Ok((half, n_pat, plen, rstarts, ref_names))
}

pub fn load_index(base: &str) -> io::Result<EbwtIndex> {
    let p1 = format!("{base}.1.ebwt");
    let p2 = format!("{base}.2.ebwt");
    let pr1 = format!("{base}.rev.1.ebwt");
    let pr2 = format!("{base}.rev.2.ebwt");
    let p3 = format!("{base}.3.ebwt");
    let p4 = format!("{base}.4.ebwt");

    // Load forward and reverse halves in parallel!
    let (fwd_res, rev_res, ref_packed) = std::thread::scope(|s| {
        let h_fwd = s.spawn(|| load_ebwt_half(&p1, &p2));
        let h_rev = s.spawn(|| load_ebwt_half(&pr1, &pr2));
        let h_ref = s.spawn(|| read_file_all(&p4));
        // Validate .3.ebwt exists and has valid header
        let _ = read_file_all(&p3).and_then(|b3| {
            let mut pos = 0;
            let one = read_u32_le(&b3, &mut pos)?;
            if one != 1 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid magic in .3.ebwt",
                ));
            }
            Ok(())
        });
        (
            h_fwd.join().unwrap(),
            h_rev.join().unwrap(),
            h_ref.join().unwrap(),
        )
    });

    let (fwd, n_pat, plen, rstarts, ref_names) = fwd_res?;
    let (rev, _, _, _, _) = rev_res?;
    let ref_packed = ref_packed?;

    if fwd.len != rev.len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "forward and reverse .ebwt lengths differ",
        ));
    }
    let need_ref_bytes = ((fwd.len as usize) + 3) >> 2;
    if ref_packed.len() < need_ref_bytes {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "truncated .4.ebwt packed reference",
        ));
    }

    // Compute exact length of each fragment in rstarts.
    let mut frag_lens = Vec::with_capacity(rstarts.len());
    for i in 0..rstarts.len() {
        let next_off = if i + 1 < rstarts.len() {
            rstarts[i + 1].joined_off
        } else {
            fwd.len
        };
        frag_lens.push(next_off - rstarts[i].joined_off);
    }

    let ref_short_names: Vec<String> = ref_names
        .iter()
        .map(|s| {
            s.split(|c: char| c.is_ascii_whitespace())
                .next()
                .unwrap_or("")
                .to_string()
        })
        .collect();

    Ok(EbwtIndex {
        fwd,
        rev,
        n_pat,
        plen,
        ref_names,
        ref_short_names,
        rstarts,
        frag_lens,
        ref_packed,
    })
}

/// Build and write one half (`.1.ebwt` + `.2.ebwt` or `.rev.1.ebwt` + `.rev.2.ebwt`)
/// strictly compatible with Bowtie 0.12.7.
#[allow(clippy::too_many_arguments)]
fn build_and_write_half(
    dna: &[u8],
    ebwt1_path: &str,
    ebwt2_path: &str,
    off_rate: u32,
    ftab_chars: u32,
    plen: &[u32],
    rstarts: &[RStart],
    ref_names: &[String],
) -> io::Result<()> {
    let n = dna.len();
    if n > u32::MAX as usize - 2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "reference exceeds 32-bit Bowtie 1 index limit (4 Gbp)",
        ));
    }
    let len = n as u32;
    let bwt_len = len + 1;
    let sa = build_sa_dna_gt(dna);

    // 1. Compute fchr and z_off.
    let mut counts = [0u32; 4];
    for &b in dna {
        counts[b as usize] += 1;
    }
    let fchr = [
        0u32,
        counts[0],
        counts[0] + counts[1],
        counts[0] + counts[1] + counts[2],
        len,
    ];
    let mut z_off = 0u32;
    for (r, &s) in sa.iter().enumerate() {
        if s == 0 {
            z_off = r as u32;
            break;
        }
    }

    // 2. Pack two-sided Bowtie 1 BWT buffer (64-byte sides, 224 chars/side).
    let mut num_sides = (bwt_len as usize).div_ceil(BOWTIE1_SIDE_BWT_LEN);
    if (num_sides & 1) == 1 {
        num_sides += 1;
    }
    let mut ebwt_buf = vec![0u8; num_sides * BOWTIE1_SIDE_SZ];
    let mut cum_occ = [0u32; 4];

    for side_idx in 0..num_sides {
        let base_row = side_idx * BOWTIE1_SIDE_BWT_LEN;
        let side = &mut ebwt_buf[side_idx * BOWTIE1_SIDE_SZ..(side_idx + 1) * BOWTIE1_SIDE_SZ];
        let is_even = (side_idx & 1) == 0;

        if is_even {
            // Even side: characters stored in reverse (index 0 at char_pos=223), padded with A (0).
            // Checkpoint stored AFTER filling even side (midpoint between even and odd side!).
            for in_side in 0..BOWTIE1_SIDE_BWT_LEN {
                let row = base_row + in_side;
                let c: u8 = if row < bwt_len as usize {
                    let s = sa[row] as usize;
                    if s == 0 {
                        // z_off: store 0 (A) in BWT byte, do NOT increment cum_occ!
                        0
                    } else {
                        let ch = dna[s - 1];
                        cum_occ[ch as usize] += 1;
                        ch
                    }
                } else {
                    // Padding beyond bwt_len counts as 'A' in Bowtie 1 Occ!
                    cum_occ[0] += 1;
                    0
                };
                if c != 0 {
                    let char_pos = BOWTIE1_SIDE_BWT_LEN - 1 - in_side;
                    side[char_pos >> 2] |= c << ((char_pos & 3) << 1);
                }
            }
            // Write midpoint Occ[A, C] at end of even side; Occ[G, T] at end of next (odd) side!
            side[56..60].copy_from_slice(&cum_occ[0].to_le_bytes());
            side[60..64].copy_from_slice(&cum_occ[1].to_le_bytes());
            let odd_side =
                &mut ebwt_buf[(side_idx + 1) * BOWTIE1_SIDE_SZ..(side_idx + 2) * BOWTIE1_SIDE_SZ];
            odd_side[56..60].copy_from_slice(&cum_occ[2].to_le_bytes());
            odd_side[60..64].copy_from_slice(&cum_occ[3].to_le_bytes());
        } else {
            // Odd side: characters stored forward (index 0 at char_pos=0).
            for in_side in 0..BOWTIE1_SIDE_BWT_LEN {
                let row = base_row + in_side;
                let c: u8 = if row < bwt_len as usize {
                    let s = sa[row] as usize;
                    if s == 0 {
                        0
                    } else {
                        let ch = dna[s - 1];
                        cum_occ[ch as usize] += 1;
                        ch
                    }
                } else {
                    cum_occ[0] += 1;
                    0
                };
                if c != 0 {
                    side[in_side >> 2] |= c << ((in_side & 3) << 1);
                }
            }
        }
    }

    // 3. Build exact ftab + eftab.
    let k = ftab_chars as usize;
    let ftab_entries = 1usize << (2 * k);
    let mut ftab = vec![0u32; ftab_entries + 1];
    let mut eftab = vec![0u32; k * 2];
    let mut eftab_used = 0usize;

    // Scan SA once to record [lo, hi) for each k-mer present (skipping short suffixes sa[r] > n - k).
    let mut kmer_lo = vec![u32::MAX; ftab_entries];
    let mut kmer_hi = vec![0u32; ftab_entries];
    if n >= k {
        for (r, &s_u32) in sa.iter().enumerate() {
            let s = s_u32 as usize;
            if s + k <= n {
                let mut code = 0usize;
                for j in 0..k {
                    code = (code << 2) | (dna[s + j] as usize);
                }
                if kmer_lo[code] == u32::MAX {
                    kmer_lo[code] = r as u32;
                }
                kmer_hi[code] = (r + 1) as u32;
            }
        }
    }

    let mut cur_row = 0u32;
    for code in 0..ftab_entries {
        let lo = kmer_lo[code];
        if lo == u32::MAX {
            ftab[code] = cur_row;
        } else {
            if lo == cur_row {
                ftab[code] = cur_row;
            } else {
                // Short suffixes lie in [cur_row, lo): record pair in eftab!
                let ei = eftab_used;
                eftab_used += 1;
                if ei * 2 + 1 < eftab.len() {
                    eftab[ei * 2] = cur_row;
                    eftab[ei * 2 + 1] = lo;
                }
                ftab[code] = !(ei as u32);
            }
            cur_row = kmer_hi[code];
        }
    }
    if cur_row < bwt_len {
        let ei = eftab_used;
        if ei * 2 + 1 < eftab.len() {
            eftab[ei * 2] = cur_row;
            eftab[ei * 2 + 1] = bwt_len;
        }
        ftab[ftab_entries] = !(ei as u32);
    } else {
        ftab[ftab_entries] = cur_row;
    }

    // 4. Write .1.ebwt
    {
        let f = File::create(ebwt1_path)?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        write_u32_le(&mut w, 1)?;
        write_u32_le(&mut w, len)?;
        write_u32_le(&mut w, BOWTIE1_LINE_RATE)?;
        write_u32_le(&mut w, BOWTIE1_LINES_PER_SIDE)?;
        write_u32_le(&mut w, off_rate)?;
        write_u32_le(&mut w, ftab_chars)?;
        write_u32_le(&mut w, 0xFFFF_FFFFu32)?;
        write_u32_le(&mut w, plen.len() as u32)?;
        for &pl in plen {
            write_u32_le(&mut w, pl)?;
        }
        write_u32_le(&mut w, rstarts.len() as u32)?;
        for rs in rstarts {
            write_u32_le(&mut w, rs.joined_off)?;
            write_u32_le(&mut w, rs.ref_idx)?;
            write_u32_le(&mut w, rs.ref_off)?;
        }
        w.write_all(&ebwt_buf)?;
        write_u32_le(&mut w, z_off)?;
        for &fc in &fchr {
            write_u32_le(&mut w, fc)?;
        }
        for &v in &ftab {
            write_u32_le(&mut w, v)?;
        }
        for &v in &eftab {
            write_u32_le(&mut w, v)?;
        }
        for name in ref_names {
            w.write_all(name.as_bytes())?;
            w.write_all(b"\n")?;
        }
        w.write_all(&[0u8])?;
        w.flush()?;
    }

    // 5. Write .2.ebwt (sampled SA)
    {
        let f = File::create(ebwt2_path)?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        write_u32_le(&mut w, 1)?;
        let step = 1usize << off_rate;
        let mut r = 0usize;
        while r < bwt_len as usize {
            write_u32_le(&mut w, sa[r])?;
            r += step;
        }
        w.flush()?;
    }

    Ok(())
}

/// Execute `bowtie-build` to generate 100% stock-compatible Bowtie 0.12.7 `.ebwt` files.
pub fn run_build(args: &BuildArgs) -> io::Result<()> {
    let t0 = Instant::now();
    let raw_seqs = read_reference_sequences(&args.ref_inputs, args.cmdline_seqs)?;

    let mut fwd_dna: Vec<u8> = Vec::new();
    let mut rev_dna: Vec<u8> = Vec::new();
    let mut plen: Vec<u32> = Vec::new();
    let mut ref_names: Vec<String> = Vec::new();
    let mut rstarts: Vec<RStart> = Vec::new();
    let mut ref_recs: Vec<RefRecord> = Vec::new();

    for (name, seq) in raw_seqs {
        let mut ambig_run = 0u32;
        let mut frag_start = 0usize;
        let mut has_any_valid = false;
        let mut cur_frag: Vec<u8> = Vec::new();
        let ref_idx = plen.len() as u32;

        for (i, &ch) in seq.iter().enumerate() {
            let code = match ch & 0xDF {
                b'A' => 0u8,
                b'C' => 1u8,
                b'G' => 2u8,
                b'T' => 3u8,
                _ => {
                    if args.ntoa {
                        0u8
                    } else {
                        4u8
                    }
                }
            };
            if code < 4 {
                if cur_frag.is_empty() {
                    frag_start = i;
                }
                cur_frag.push(code);
            } else {
                if !cur_frag.is_empty() {
                    let joined_off = fwd_dna.len() as u32;
                    let first = if !has_any_valid { 1u8 } else { 0u8 };
                    has_any_valid = true;
                    rstarts.push(RStart {
                        joined_off,
                        ref_idx,
                        ref_off: frag_start as u32,
                    });
                    ref_recs.push(RefRecord {
                        ambig_before: ambig_run,
                        len: cur_frag.len() as u32,
                        first,
                    });
                    fwd_dna.extend_from_slice(&cur_frag);
                    rev_dna.extend(cur_frag.iter().rev().copied());
                    cur_frag.clear();
                    ambig_run = 1;
                } else {
                    ambig_run += 1;
                }
            }
        }
        if !cur_frag.is_empty() {
            let joined_off = fwd_dna.len() as u32;
            let first = if !has_any_valid { 1u8 } else { 0u8 };
            has_any_valid = true;
            rstarts.push(RStart {
                joined_off,
                ref_idx,
                ref_off: frag_start as u32,
            });
            ref_recs.push(RefRecord {
                ambig_before: ambig_run,
                len: cur_frag.len() as u32,
                first,
            });
            fwd_dna.extend_from_slice(&cur_frag);
            rev_dna.extend(cur_frag.iter().rev().copied());
            cur_frag.clear();
        } else if ambig_run > 0 {
            ref_recs.push(RefRecord {
                ambig_before: ambig_run,
                len: 0,
                first: 0,
            });
        }

        if has_any_valid {
            plen.push(seq.len() as u32);
            ref_names.push(name);
        }
    }

    if fwd_dna.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "reference contains zero unambiguous A/C/G/T bases",
        ));
    }

    let base = &args.ebwt_base;
    let p1 = format!("{base}.1.ebwt");
    let p2 = format!("{base}.2.ebwt");
    let pr1 = format!("{base}.rev.1.ebwt");
    let pr2 = format!("{base}.rev.2.ebwt");
    let p3 = format!("{base}.3.ebwt");
    let p4 = format!("{base}.4.ebwt");

    // Write .3.ebwt & .4.ebwt unless --noref
    if !args.noref {
        {
            let f = File::create(&p3)?;
            let mut w = BufWriter::new(f);
            write_u32_le(&mut w, 1)?;
            write_u32_le(&mut w, ref_recs.len() as u32)?;
            for rec in &ref_recs {
                write_u32_le(&mut w, rec.ambig_before)?;
                write_u32_le(&mut w, rec.len)?;
                w.write_all(&[rec.first])?;
            }
            w.flush()?;
        }
        {
            let n_bytes = (fwd_dna.len() + 3) >> 2;
            let mut packed = vec![0u8; n_bytes];
            for (i, &c) in fwd_dna.iter().enumerate() {
                packed[i >> 2] |= c << ((i & 3) << 1);
            }
            let f = File::create(&p4)?;
            let mut w = BufWriter::with_capacity(1 << 20, f);
            w.write_all(&packed)?;
            w.flush()?;
        }
    }

    if !args.justref {
        // Build forward and reverse FM-indexes in parallel!
        let (res_fwd, res_rev) = std::thread::scope(|s| {
            let h1 = s.spawn(|| {
                build_and_write_half(
                    &fwd_dna,
                    &p1,
                    &p2,
                    args.off_rate,
                    args.ftab_chars,
                    &plen,
                    &rstarts,
                    &ref_names,
                )
            });
            let h2 = s.spawn(|| {
                build_and_write_half(
                    &rev_dna,
                    &pr1,
                    &pr2,
                    args.off_rate,
                    args.ftab_chars,
                    &plen,
                    &rstarts,
                    &ref_names,
                )
            });
            (h1.join().unwrap(), h2.join().unwrap())
        });
        res_fwd?;
        res_rev?;
    }

    if !args.quiet {
        eprintln!(
            "Built Bowtie 1 index '{}' ({} bp, {} ref seqs) in {:.3}s",
            base,
            fwd_dna.len(),
            plen.len(),
            t0.elapsed().as_secs_f64()
        );
    }
    Ok(())
}
