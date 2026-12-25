use std::fs::File;
use std::io::{BufReader, Read};

pub const REF_PAD: usize = 32;
pub const SENTINEL_BASE: u8 = 5;

/// 64-byte L1-cache-line aligned BWT side matching Bowtie 2 `.1.bt2` layout.
/// Each side stores 192 bases (48 bytes = 6 x u64, 2 bits/base LSB-first)
/// followed by 4 x u32 cumulative Occ checkpoints (counts strictly before this side).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct BwtSide {
    pub words: [u64; 6],
    pub occ: [u32; 4],
}

#[derive(Debug, Clone, Copy)]
pub struct RefFragment {
    pub joined_off: u32,
    pub ref_idx: u32,
    pub ref_off: u32,
}

#[derive(Debug, Clone)]
pub struct RefSeqMeta {
    pub name: String,
    pub len: usize,
    /// Offset of this contig's base 0 inside `Bt2Index::flat_ref`.
    pub flat_off: usize,
}

pub struct FmIndex {
    pub len: u32,
    pub bwt_len: u32,
    pub off_rate: u32,
    pub ftab_chars: u32,
    pub z_off: u32,
    pub fchr: [u32; 5],
    pub sides: Vec<BwtSide>,
    pub ftab: Vec<u32>,
    pub eftab: Vec<u32>,
    pub offs: Vec<u32>,
}

impl FmIndex {
    /// Count occurrences of base `c` (0..4) strictly before `pos` in BWT (`bwt[0..pos)`).
    #[inline(always)]
    pub fn rank(&self, c: u8, pos: u32) -> u32 {
        let side_idx = (pos / 192) as usize;
        let rem = (pos % 192) as usize;
        let side = unsafe { self.sides.get_unchecked(side_idx) };
        let mut cnt = side.occ[c as usize];

        if rem > 0 {
            // XOR with xor_mask turns matching 2-bit pairs into `11`.
            const XOR_MASKS: [u64; 4] = [
                0xFFFF_FFFF_FFFF_FFFFu64, // A (00) ^ 11 = 11
                0xAAAA_AAAA_AAAA_AAAAu64, // C (01) ^ 10 = 11
                0x5555_5555_5555_5555u64, // G (10) ^ 01 = 11
                0x0000_0000_0000_0000u64, // T (11) ^ 00 = 11
            ];
            let xmask = XOR_MASKS[c as usize];
            let full_words = rem >> 5; // / 32
            let tail_bases = rem & 31;

            let mut i = 0;
            while i < full_words {
                let w = side.words[i] ^ xmask;
                let m = w & (w >> 1) & 0x5555_5555_5555_5555u64;
                cnt += m.count_ones();
                i += 1;
            }
            if tail_bases > 0 {
                let w = side.words[full_words] ^ xmask;
                let bit_mask = (1u64 << (tail_bases * 2)) - 1;
                let m = w & (w >> 1) & 0x5555_5555_5555_5555u64 & bit_mask;
                cnt += m.count_ones();
            }

            // `$` is stored as `00` (A) at z_off and must not be counted in A's rank.
            if c == 0 && (self.z_off / 192) as usize == side_idx && (self.z_off % 192) < rem as u32 {
                cnt -= 1;
            }
        }
        cnt
    }

    #[inline(always)]
    pub fn lf_step(&self, c: u8, pos: u32) -> u32 {
        self.fchr[c as usize] + self.rank(c, pos)
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub fn bwt_char(&self, pos: u32) -> u8 {
        if pos == self.z_off {
            return 4; // '$'
        }
        let side = unsafe { self.sides.get_unchecked((pos / 192) as usize) };
        let rem = (pos % 192) as usize;
        let w = side.words[rem >> 5];
        ((w >> ((rem & 31) * 2)) & 3) as u8
    }

    #[inline(always)]
    pub fn prefetch_row(&self, pos: u32) {
        let side_idx = (pos / 192) as usize;
        if side_idx < self.sides.len() {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                let ptr = self.sides.as_ptr().add(side_idx) as *const i8;
                std::arch::x86_64::_mm_prefetch(ptr, std::arch::x86_64::_MM_HINT_T0);
            }
        }
    }

    /// Resolve an initial `ftab_chars`-mer [lo, hi) SA range in O(1).
    #[inline(always)]
    pub fn ftab_range(&self, kmer_code: usize) -> (u32, u32) {
        let raw_lo = unsafe { *self.ftab.get_unchecked(kmer_code) };
        let lo = if (raw_lo as i32) < 0 {
            let idx = ((-(raw_lo as i32) - 1) as usize) * 2 + 1;
            self.eftab[idx]
        } else {
            raw_lo
        };
        let raw_hi = unsafe { *self.ftab.get_unchecked(kmer_code + 1) };
        let hi = if (raw_hi as i32) < 0 {
            let idx = ((-(raw_hi as i32) - 1) as usize) * 2;
            self.eftab[idx]
        } else {
            raw_hi
        };
        (lo, hi)
    }

    /// Fused check+LF when `hi == lo + 1`: checks if `bwt[pos] == c` on the single cache line;
    /// if mismatch (or `$`), returns `None` immediately with ZERO popcnt! Otherwise returns `Some(lf(c, pos))`.
    #[inline(always)]
    pub fn lf_if_char(&self, c: u8, pos: u32) -> Option<u32> {
        if pos == self.z_off {
            return None;
        }
        let side_idx = (pos / 192) as usize;
        let rem = (pos % 192) as usize;
        let side = unsafe { self.sides.get_unchecked(side_idx) };
        let bc = ((side.words[rem >> 5] >> ((rem & 31) * 2)) & 3) as u8;
        if bc != c {
            return None;
        }
        let mut cnt = side.occ[c as usize];
        if rem > 0 {
            const XOR_MASKS: [u64; 4] = [
                0xFFFF_FFFF_FFFF_FFFFu64,
                0xAAAA_AAAA_AAAA_AAAAu64,
                0x5555_5555_5555_5555u64,
                0x0000_0000_0000_0000u64,
            ];
            let xmask = XOR_MASKS[c as usize];
            let full_words = rem >> 5;
            let tail_bases = rem & 31;
            let mut i = 0;
            while i < full_words {
                let w = side.words[i] ^ xmask;
                cnt += (w & (w >> 1) & 0x5555_5555_5555_5555u64).count_ones();
                i += 1;
            }
            if tail_bases > 0 {
                let w = side.words[full_words] ^ xmask;
                let bit_mask = (1u64 << (tail_bases * 2)) - 1;
                cnt += (w & (w >> 1) & 0x5555_5555_5555_5555u64 & bit_mask).count_ones();
            }
            if c == 0 && (self.z_off / 192) as usize == side_idx && (self.z_off % 192) < rem as u32 {
                cnt -= 1;
            }
        }
        Some(self.fchr[c as usize] + cnt)
    }

    /// Exact backward search for `pattern` (bases in 0..4) with early-stop when
    /// SA interval width `hi - lo == 1` AND at least `min_matched` bases have been matched.
    #[inline(always)]
    pub fn exact_search_early_stop(&self, pattern: &[u8], min_matched: usize) -> (u32, u32, usize) {
        let m = pattern.len();
        let k = self.ftab_chars as usize;
        if m == 0 {
            return (0, self.bwt_len, 0);
        }
        let stop_pos = m.saturating_sub(min_matched.min(m));
        let (mut lo, mut hi, mut pos) = if m >= k {
            let mut code = 0usize;
            for &b in &pattern[m - k..m] {
                if b >= 4 {
                    return (0, 0, m);
                }
                code = (code << 2) | (b as usize);
            }
            let (l, h) = self.ftab_range(code);
            (l, h, m - k)
        } else {
            (0, self.bwt_len, m)
        };

        while pos > 0 && lo < hi {
            if hi - lo == 1 {
                if pos <= stop_pos {
                    break;
                }
                pos -= 1;
                let c = pattern[pos];
                if c >= 4 {
                    return (0, 0, pos);
                }
                match self.lf_if_char(c, lo) {
                    Some(nlo) => {
                        lo = nlo;
                        hi = nlo + 1;
                    }
                    None => return (0, 0, pos),
                }
                continue;
            }
            pos -= 1;
            let c = pattern[pos];
            if c >= 4 {
                return (0, 0, pos);
            }
            lo = self.lf_step(c, lo);
            hi = self.lf_step(c, hi);
        }
        (lo, hi, pos)
    }

    /// Exact backward search for `pattern` (bases in 0..4). Returns `[lo, hi)` SA interval.
    #[inline]
    pub fn exact_search(&self, pattern: &[u8]) -> (u32, u32) {
        let m = pattern.len();
        let k = self.ftab_chars as usize;
        if m == 0 {
            return (0, self.bwt_len);
        }
        let (mut lo, mut hi, mut pos) = if m >= k {
            let mut code = 0usize;
            for &b in &pattern[m - k..m] {
                if b >= 4 {
                    return (0, 0);
                }
                code = (code << 2) | (b as usize);
            }
            let (l, h) = self.ftab_range(code);
            (l, h, m - k)
        } else {
            (0, self.bwt_len, m)
        };

        while pos > 0 && lo < hi {
            pos -= 1;
            let c = pattern[pos];
            if c >= 4 {
                return (0, 0);
            }
            lo = self.lf_step(c, lo);
            hi = self.lf_step(c, hi);
        }
        (lo, hi)
    }

    /// Fused `bwt_char(pos)` + `lf_step(c, pos)` touching the 64-byte `BwtSide` ONCE.
    /// Returns `None` if `pos == z_off` (hit `$`), else `Some(next_row)`.
    #[inline(always)]
    pub fn step_back_one(&self, pos: u32) -> Option<u32> {
        if pos == self.z_off {
            return None;
        }
        let side_idx = (pos / 192) as usize;
        let rem = (pos % 192) as usize;
        let side = unsafe { self.sides.get_unchecked(side_idx) };
        let c = ((side.words[rem >> 5] >> ((rem & 31) * 2)) & 3) as u8;
        let mut cnt = side.occ[c as usize];

        if rem > 0 {
            const XOR_MASKS: [u64; 4] = [
                0xFFFF_FFFF_FFFF_FFFFu64,
                0xAAAA_AAAA_AAAA_AAAAu64,
                0x5555_5555_5555_5555u64,
                0x0000_0000_0000_0000u64,
            ];
            let xmask = XOR_MASKS[c as usize];
            let full_words = rem >> 5;
            let tail_bases = rem & 31;
            let mut i = 0;
            while i < full_words {
                let w = side.words[i] ^ xmask;
                cnt += (w & (w >> 1) & 0x5555_5555_5555_5555u64).count_ones();
                i += 1;
            }
            if tail_bases > 0 {
                let w = side.words[full_words] ^ xmask;
                let bit_mask = (1u64 << (tail_bases * 2)) - 1;
                cnt += (w & (w >> 1) & 0x5555_5555_5555_5555u64 & bit_mask).count_ones();
            }
            if c == 0 && (self.z_off / 192) as usize == side_idx && (self.z_off % 192) < rem as u32 {
                cnt -= 1;
            }
        }
        Some(self.fchr[c as usize] + cnt)
    }

    /// Walk back via LF-mapping until a sampled SA position is hit; returns joined coordinate.
    #[inline]
    pub fn resolve_sa(&self, mut row: u32) -> u32 {
        let mut steps = 0u32;
        let step_mask = (1u32 << self.off_rate) - 1;
        while (row & step_mask) != 0 {
            match self.step_back_one(row) {
                Some(next) => {
                    row = next;
                    steps += 1;
                }
                None => return steps,
            }
        }
        let base = unsafe { *self.offs.get_unchecked((row >> self.off_rate) as usize) };
        let res = base + steps;
        if res > self.len {
            res - (self.len + 1)
        } else {
            res
        }
    }
}

pub struct Bt2Index {
    pub fwd: FmIndex,
    pub rev: Option<FmIndex>,
    pub refs: Vec<RefSeqMeta>,
    pub rstarts: Vec<RefFragment>,
    /// Concatenated reference bases (0=A, 1=C, 2=G, 3=T, 4=N) with REF_PAD sentinel (5)
    /// padding before, between, and after every contig so SIMD loads never cross boundaries.
    pub flat_ref: Vec<u8>,
}

impl Bt2Index {
    pub fn load(prefix: &str, need_rev: bool) -> Result<Self, String> {
        let p1 = format!("{prefix}.1.bt2");
        let p2 = format!("{prefix}.2.bt2");
        let p3 = format!("{prefix}.3.bt2");
        let p4 = format!("{prefix}.4.bt2");

        let (fwd, ref_names, plen, rstarts) = load_ebwt_pair(&p1, &p2, false)?;
        let rev = if need_rev {
            let pr1 = format!("{prefix}.rev.1.bt2");
            let pr2 = format!("{prefix}.rev.2.bt2");
            let (r, _, _, _) = load_ebwt_pair(&pr1, &pr2, true)?;
            Some(r)
        } else {
            None
        };

        let (refs, flat_ref) = load_reference(&p3, &p4, &ref_names, &plen, fwd.len as usize)?;
        Ok(Self {
            fwd,
            rev,
            refs,
            rstarts,
            flat_ref,
        })
    }

    /// Map a joined non-N coordinate to `(ref_idx, ref_off_0based)`.
    #[inline]
    pub fn joined_to_ref(&self, joined_off: u32) -> (usize, usize) {
        let idx = match self.rstarts.binary_search_by_key(&joined_off, |f| f.joined_off) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let frag = &self.rstarts[idx];
        let delta = joined_off - frag.joined_off;
        (frag.ref_idx as usize, (frag.ref_off + delta) as usize)
    }

    #[inline]
    pub fn contig_slice(&self, ref_idx: usize) -> &[u8] {
        let meta = &self.refs[ref_idx];
        &self.flat_ref[meta.flat_off..meta.flat_off + meta.len]
    }
}

fn read_u32_le<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| format!("read error: {e}"))?;
    Ok(u32::from_le_bytes(b))
}

fn read_u32_vec<R: Read>(r: &mut R, n: usize) -> Result<Vec<u32>, String> {
    let mut bytes = vec![0u8; n * 4];
    r.read_exact(&mut bytes)
        .map_err(|e| format!("read error: {e}"))?;
    let mut out = Vec::with_capacity(n);
    for chunk in bytes.chunks_exact(4) {
        out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

type EbwtLoadResult = (FmIndex, Vec<String>, Vec<u32>, Vec<RefFragment>);

fn load_ebwt_pair(
    path1: &str,
    path2: &str,
    expect_rev: bool,
) -> Result<EbwtLoadResult, String> {
    let f1 = File::open(path1).map_err(|e| format!("cannot open {path1}: {e}"))?;
    let mut r1 = BufReader::with_capacity(1 << 20, f1);

    let one = read_u32_le(&mut r1)?;
    if one != 1 {
        return Err(format!("{path1}: unsupported endianness or corrupt bt2 header (one={one})"));
    }
    let len = read_u32_le(&mut r1)?;
    let line_rate = read_u32_le(&mut r1)?;
    let _lines_per_side = read_u32_le(&mut r1)?;
    let off_rate = read_u32_le(&mut r1)?;
    let ftab_chars = read_u32_le(&mut r1)?;
    let flags = read_u32_le(&mut r1)? as i32;

    if line_rate != 6 {
        return Err(format!(
            "{path1}: unsupported lineRate={line_rate} (expected 6 / 64-byte sides)"
        ));
    }
    let _ = (flags, expect_rev);

    let n_pat = read_u32_le(&mut r1)? as usize;
    let plen = read_u32_vec(&mut r1, n_pat)?;

    let n_frag = read_u32_le(&mut r1)? as usize;
    let rstarts_raw = read_u32_vec(&mut r1, n_frag * 3)?;
    let mut rstarts = Vec::with_capacity(n_frag);
    for i in 0..n_frag {
        rstarts.push(RefFragment {
            joined_off: rstarts_raw[i * 3],
            ref_idx: rstarts_raw[i * 3 + 1],
            ref_off: rstarts_raw[i * 3 + 2],
        });
    }

    let bwt_len = len + 1;
    let side_bwt_len = 192u32;
    let num_sides = bwt_len.div_ceil(side_bwt_len) as usize;
    let mut sides = Vec::with_capacity(num_sides);
    const CHUNK_SIDES: usize = 1024;
    let mut chunk_buf = vec![0u8; CHUNK_SIDES * 64];
    let mut rem_sides = num_sides;
    while rem_sides > 0 {
        let take = rem_sides.min(CHUNK_SIDES);
        let bytes = &mut chunk_buf[..take * 64];
        r1.read_exact(bytes)
            .map_err(|e| format!("{path1}: failed reading ebwt: {e}"))?;
        for s in 0..take {
            let base = s * 64;
            let mut words = [0u64; 6];
            for (w, slot) in words.iter_mut().enumerate() {
                let o = base + w * 8;
                *slot = u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
            }
            let mut occ = [0u32; 4];
            for (c, slot) in occ.iter_mut().enumerate() {
                let o = base + 48 + c * 4;
                *slot = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
            }
            sides.push(BwtSide { words, occ });
        }
        rem_sides -= take;
    }

    let z_off = read_u32_le(&mut r1)?;
    let fchr_vec = read_u32_vec(&mut r1, 5)?;
    let fchr = [fchr_vec[0], fchr_vec[1], fchr_vec[2], fchr_vec[3], fchr_vec[4]];

    let ftab_len = (1usize << (2 * ftab_chars)) + 1;
    let ftab = read_u32_vec(&mut r1, ftab_len)?;
    let eftab_len = (2 * ftab_chars) as usize;
    let eftab = read_u32_vec(&mut r1, eftab_len)?;

    let mut tail = Vec::new();
    r1.read_to_end(&mut tail)
        .map_err(|e| format!("{path1}: failed reading refnames: {e}"))?;
    let mut ref_names = Vec::with_capacity(n_pat);
    let mut cur = Vec::new();
    for &b in &tail {
        if b == 0 {
            break;
        }
        if b == b'\n' {
            let full = String::from_utf8_lossy(&cur);
            let name = full.split_whitespace().next().unwrap_or("").to_string();
            ref_names.push(name);
            cur.clear();
        } else {
            cur.push(b);
        }
    }
    if !cur.is_empty() && ref_names.len() < n_pat {
        let full = String::from_utf8_lossy(&cur);
        ref_names.push(full.split_whitespace().next().unwrap_or("").to_string());
    }
    while ref_names.len() < n_pat {
        ref_names.push(format!("ref_{}", ref_names.len()));
    }

    // Load .2.bt2 (sampled SA offsets)
    let f2 = File::open(path2).map_err(|e| format!("cannot open {path2}: {e}"))?;
    let mut r2 = BufReader::with_capacity(1 << 20, f2);
    let one2 = read_u32_le(&mut r2)?;
    if one2 != 1 {
        return Err(format!("{path2}: corrupt header (one={one2})"));
    }
    let step = 1u32 << off_rate;
    let offs_len = bwt_len.div_ceil(step) as usize;
    let offs = read_u32_vec(&mut r2, offs_len)?;

    let fm = FmIndex {
        len,
        bwt_len,
        off_rate,
        ftab_chars,
        z_off,
        fchr,
        sides,
        ftab,
        eftab,
        offs,
    };
    Ok((fm, ref_names, plen, rstarts))
}

fn load_reference(
    path3: &str,
    path4: &str,
    ref_names: &[String],
    plen: &[u32],
    joined_len: usize,
) -> Result<(Vec<RefSeqMeta>, Vec<u8>), String> {
    let f3 = File::open(path3).map_err(|e| format!("cannot open {path3}: {e}"))?;
    let mut r3 = BufReader::new(f3);
    let one3 = read_u32_le(&mut r3)?;
    if one3 != 1 {
        return Err(format!("{path3}: corrupt .3.bt2 header (one={one3})"));
    }
    let nrecs = read_u32_le(&mut r3)? as usize;
    let mut rec_bytes = vec![0u8; nrecs * 9];
    r3.read_exact(&mut rec_bytes)
        .map_err(|e| format!("{path3}: failed reading records: {e}"))?;

    let mut f4 = File::open(path4).map_err(|e| format!("cannot open {path4}: {e}"))?;
    let mut packed = Vec::with_capacity(joined_len.div_ceil(4));
    f4.read_to_end(&mut packed)
        .map_err(|e| format!("{path4}: failed reading packed ref: {e}"))?;

    let total_ref_len: usize = plen.iter().map(|&x| x as usize).sum();
    let mut flat_ref = Vec::with_capacity(total_ref_len + (plen.len() + 1) * REF_PAD);
    let mut refs = Vec::with_capacity(plen.len());

    let mut joined_pos = 0usize;
    let mut cur_ref_idx: isize = -1;
    let mut cur_ref_start = 0usize;

    for i in 0..nrecs {
        let base = i * 9;
        let ambig_off = u32::from_le_bytes(rec_bytes[base..base + 4].try_into().unwrap()) as usize;
        let run_len = u32::from_le_bytes(rec_bytes[base + 4..base + 8].try_into().unwrap()) as usize;
        let first = rec_bytes[base + 8] != 0;

        if first {
            if cur_ref_idx >= 0 {
                let cidx = cur_ref_idx as usize;
                let expected = plen[cidx] as usize;
                let actual = flat_ref.len() - cur_ref_start;
                if actual < expected {
                    flat_ref.resize(cur_ref_start + expected, 4);
                }
            }
            flat_ref.resize(flat_ref.len() + REF_PAD, SENTINEL_BASE);
            cur_ref_idx += 1;
            cur_ref_start = flat_ref.len();
            let cidx = cur_ref_idx as usize;
            refs.push(RefSeqMeta {
                name: ref_names[cidx].clone(),
                len: plen[cidx] as usize,
                flat_off: cur_ref_start,
            });
        }

        // Write ambiguous N bases
        if ambig_off > 0 {
            flat_ref.resize(flat_ref.len() + ambig_off, 4);
        }

        // Unpack `run_len` 2-bit LSB-first bases from `.4.bt2`
        if run_len > 0 {
            let end_j = joined_pos + run_len;
            flat_ref.reserve(run_len);
            while joined_pos < end_j {
                let byte = packed[joined_pos >> 2];
                let shift = (joined_pos & 3) * 2;
                flat_ref.push((byte >> shift) & 3);
                joined_pos += 1;
            }
        }
    }

    if cur_ref_idx >= 0 {
        let cidx = cur_ref_idx as usize;
        let expected = plen[cidx] as usize;
        let actual = flat_ref.len() - cur_ref_start;
        if actual < expected {
            flat_ref.resize(cur_ref_start + expected, 4);
        }
    }
    flat_ref.resize(flat_ref.len() + REF_PAD, SENTINEL_BASE);

    Ok((refs, flat_ref))
}
