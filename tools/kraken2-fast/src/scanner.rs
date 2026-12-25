//! Minimizer extraction with the exact semantics of Kraken 2.0.9-beta
//! `MinimizerScanner::NextMinimizer(&ambig_flag)` as driven by `classify`:
//! one result per k-mer (positions k-1..n-1). A k-mer is ambiguous iff it
//! contains a character outside the alphabet; otherwise its minimizer is the
//! minimum over its k-l+1 l-mers of `(canonical(lmer) & spaced) ^ toggle`,
//! returned XORed back with the toggle mask.

use crate::db::IndexOptions;
use crate::util::Fatal;

/// Per-k-mer marker for an ambiguous k-mer (minimizers are < 2^62).
pub const AMBIG_MIN: u64 = u64::MAX;

pub const DEFAULT_TOGGLE_MASK: u64 = 0xe37e28c4271b5a2d;

#[derive(Clone, Debug)]
pub struct ScanParams {
    pub k: usize,
    pub l: usize,
    pub w: usize,
    pub dna: bool,
    pub bits: u32,
    pub lmer_mask: u64,
    pub spaced: u64,
    pub toggle: u64,
    pub revcom_version: i32,
    pub lut: [u8; 256],
}

fn dna_lut() -> [u8; 256] {
    let mut t = [0xFFu8; 256];
    for (c, v) in [(b'A', 0u8), (b'C', 1), (b'G', 2), (b'T', 3)] {
        t[c as usize] = v;
        t[c.to_ascii_lowercase() as usize] = v;
    }
    t
}

fn protein_lut() -> [u8; 256] {
    let mut t = [0xFFu8; 256];
    let groups: [(&[u8], u8); 16] = [
        (b"*UO", 0x00),
        (b"A", 0x01),
        (b"NQS", 0x02),
        (b"C", 0x03),
        (b"DE", 0x04),
        (b"F", 0x05),
        (b"G", 0x06),
        (b"H", 0x07),
        (b"IL", 0x08),
        (b"K", 0x09),
        (b"P", 0x0a),
        (b"R", 0x0b),
        (b"MV", 0x0c),
        (b"T", 0x0d),
        (b"W", 0x0e),
        (b"Y", 0x0f),
    ];
    for (chars, v) in groups {
        for &c in chars {
            t[c as usize] = v;
            t[c.to_ascii_lowercase() as usize] = v;
        }
    }
    t
}

impl ScanParams {
    pub fn new(k: usize, l: usize, spaced: u64, dna: bool, toggle: u64, revcom_version: i32) -> ScanParams {
        Self::try_new(k, l, spaced, dna, toggle, revcom_version).unwrap_or_else(|e| e.exit())
    }

    pub fn try_new(k: usize, l: usize, spaced: u64, dna: bool, toggle: u64, revcom_version: i32) -> Result<ScanParams, Fatal> {
        let bits = if dna { 2 } else { 4 };
        if l > (63 / bits) as usize {
            return Err(Fatal::upstream(
                70,
                format!("l exceeds size limits for minimizer {} scanner", if dna { "nucleotide" } else { "protein" }),
            ));
        }
        if k < l || l == 0 {
            return Err(Fatal::tool(65, format!("invalid k ({}) / l ({}) combination", k, l)));
        }
        let lmer_mask = (1u64 << (l as u32 * bits)) - 1;
        Ok(ScanParams {
            k,
            l,
            w: k - l + 1,
            dna,
            bits,
            lmer_mask,
            spaced,
            toggle: toggle & lmer_mask,
            revcom_version,
            lut: if dna { dna_lut() } else { protein_lut() },
        })
    }

    pub fn from_index(o: &IndexOptions) -> ScanParams {
        Self::try_from_index(o).unwrap_or_else(|e| e.exit())
    }

    pub fn try_from_index(o: &IndexOptions) -> Result<ScanParams, Fatal> {
        Self::try_new(o.k, o.l, o.spaced_seed_mask, o.dna_db, o.toggle_mask, o.revcom_version)
    }

    /// Number of per-k-mer results for a sequence of length `n`.
    #[inline]
    pub fn kmer_count(&self, n: usize) -> usize {
        if n >= self.k {
            n - self.k + 1
        } else {
            0
        }
    }

    /// Append one entry per k-mer of `seq` to `out` (`AMBIG_MIN` or minimizer).
    pub fn scan(&self, seq: &[u8], out: &mut Vec<u64>) {
        let n = seq.len();
        if n < self.k {
            return;
        }
        out.reserve(n - self.k + 1);
        let mut dummy = Vec::new();
        self.dispatch::<false>(seq, out, &mut dummy);
    }

    /// Run-length form of `scan`: appends runs of equal per-k-mer values as
    /// `vals[j]` with exclusive end `ends[j]` (k-mer index within `seq`).
    pub fn scan_runs(&self, seq: &[u8], vals: &mut Vec<u64>, ends: &mut Vec<u32>) {
        let n = seq.len();
        if n < self.k {
            return;
        }
        let kc = n - self.k + 1;
        if kc > u32::MAX as usize {
            crate::util::die_tool(65, "sequence too long");
        }
        vals.reserve(kc);
        ends.reserve(kc);
        self.dispatch::<true>(seq, vals, ends);
    }

    fn dispatch<const RLE: bool>(&self, seq: &[u8], out: &mut Vec<u64>, ends: &mut Vec<u32>) {
        if RLE && self.dna && self.revcom_version != 0 && self.w == 5 {
            if self.spaced == 0 {
                self.scan_dna_rle_w5::<false>(seq, out, ends);
            } else {
                self.scan_dna_rle_w5::<true>(seq, out, ends);
            }
            return;
        }
        match (self.dna && self.revcom_version != 0, self.w) {
            (true, 1) => self.scan_w::<1, 1, RLE>(seq, out, ends),
            (true, 2) => self.scan_w::<2, 1, RLE>(seq, out, ends),
            (true, 3) => self.scan_w::<3, 1, RLE>(seq, out, ends),
            (true, 4) => self.scan_w::<4, 1, RLE>(seq, out, ends),
            (true, 5) => self.scan_w::<5, 1, RLE>(seq, out, ends),
            (true, 6) => self.scan_w::<6, 1, RLE>(seq, out, ends),
            (true, 7) => self.scan_w::<7, 1, RLE>(seq, out, ends),
            (true, 8) => self.scan_w::<8, 1, RLE>(seq, out, ends),
            (false, 4) if !self.dna => self.scan_w::<4, 0, RLE>(seq, out, ends),
            _ => {
                if RLE {
                    self.scan_deque_rle(seq, out, ends);
                } else {
                    self.scan_deque(seq, out)
                }
            }
        }
    }

    /// Specialized fast path for standard Kraken 2 DNA parameters (w = k - l + 1 = 5,
    /// rolling revcom, RLE output). Keeps the 4-element candidate window in registers,
    /// defers toggle XOR until run emission, and only writes to out/ends on run changes.
    fn scan_dna_rle_w5<const SPACED: bool>(&self, seq: &[u8], out: &mut Vec<u64>, ends: &mut Vec<u32>) {
        let (k, l) = (self.k, self.l);
        let lut = &self.lut;
        let mask = self.lmer_mask;
        let rshift = 2 * (l as u32 - 1);
        let spaced = self.spaced;
        let toggle = self.toggle;
        let n = seq.len();
        let base = out.len();
        let ebase = ends.len();
        let mut nr = 0usize;
        let mut prev = u64::MAX - 1;
        let mut fwd = 0u64;
        let mut rev = 0u64;
        let mut r0 = 0u64;
        let mut r1 = 0u64;
        let mut r2 = 0u64;
        let mut r3 = 0u64;
        let mut clean = 0usize;
        unsafe {
            let dst = out.as_mut_ptr().add(base);
            let edst = ends.as_mut_ptr().add(ebase);
            let p = seq.as_ptr();
            let mut i = 0usize;
            while i < n {
                // Warm-up / ambiguous region until we have k consecutive valid bases.
                while i < n && clean < k {
                    let c = *lut.get_unchecked(*p.add(i) as usize);
                    if c == 0xFF {
                        clean = 0;
                    } else {
                        clean += 1;
                        fwd = ((fwd << 2) | c as u64) & mask;
                        rev = (rev >> 2) | (((c ^ 3) as u64) << rshift);
                        let mut canon = fwd.min(rev);
                        if SPACED {
                            canon &= spaced;
                        }
                        let cand = canon ^ toggle;
                        if clean == k {
                            let m = cand.min(r0).min(r1.min(r2)).min(r3);
                            nr += (m != prev) as usize;
                            prev = m;
                            *dst.add(nr - 1) = m;
                            *edst.add(nr - 1) = (i + 2 - k) as u32;
                        }
                        r3 = r2;
                        r2 = r1;
                        r1 = r0;
                        r0 = cand;
                    }
                    if i + 1 >= k && clean < k {
                        nr += (AMBIG_MIN != prev) as usize;
                        prev = AMBIG_MIN;
                        *dst.add(nr - 1) = AMBIG_MIN;
                        *edst.add(nr - 1) = (i + 2 - k) as u32;
                    }
                    i += 1;
                }
                // Clean hot loop: no i+1>=k check, no clean>=k check, registers only,
                // branchless RLE emission with deferred toggle XOR.
                while i < n {
                    let c = *lut.get_unchecked(*p.add(i) as usize);
                    if c == 0xFF {
                        clean = 0;
                        nr += (AMBIG_MIN != prev) as usize;
                        prev = AMBIG_MIN;
                        *dst.add(nr - 1) = AMBIG_MIN;
                        *edst.add(nr - 1) = (i + 2 - k) as u32;
                        i += 1;
                        break;
                    }
                    fwd = ((fwd << 2) | c as u64) & mask;
                    rev = (rev >> 2) | (((c ^ 3) as u64) << rshift);
                    let mut canon = fwd.min(rev);
                    if SPACED {
                        canon &= spaced;
                    }
                    let cand = canon ^ toggle;
                    let m = cand.min(r0).min(r1.min(r2)).min(r3);
                    r3 = r2;
                    r2 = r1;
                    r1 = r0;
                    r0 = cand;
                    nr += (m != prev) as usize;
                    prev = m;
                    *dst.add(nr - 1) = m;
                    *edst.add(nr - 1) = (i + 2 - k) as u32;
                    i += 1;
                }
            }
            // Untoggle emitted valid runs once per run instead of once per k-mer.
            for j in 0..nr {
                let v = *dst.add(j);
                if v != AMBIG_MIN {
                    *dst.add(j) = v ^ toggle;
                }
            }
            out.set_len(base + nr);
            ends.set_len(ebase + nr);
        }
    }

    #[inline(always)]
    fn canonical(&self, fwd: u64, rev: u64) -> u64 {
        if !self.dna {
            return fwd;
        }
        if self.revcom_version == 0 {
            let rc = revcom_v0(fwd, self.l as u32);
            return fwd.min(rc);
        }
        fwd.min(rev)
    }

    /// Fixed small window: ring of the last W candidates, branch-free min.
    /// MODE 1 = DNA with rolling reverse complement, 0 = protein.
    #[inline(always)]
    fn scan_w<const W: usize, const MODE: u8, const RLE: bool>(&self, seq: &[u8], out: &mut Vec<u64>, ends: &mut Vec<u32>) {
        let (k, l) = (self.k, self.l);
        let lut = &self.lut;
        let bits = self.bits;
        let mask = self.lmer_mask;
        let rshift = 2 * (l as u32 - 1);
        let spaced = if self.spaced != 0 { self.spaced } else { u64::MAX };
        let toggle = self.toggle;
        let mut ring = [0u64; 8];
        let (mut fwd, mut rev) = (0u64, 0u64);
        let mut clean = 0usize;
        let base = out.len();
        let ebase = ends.len();
        let n = seq.len();
        let mut nr = 0usize;
        let mut prev = u64::MAX - 1;
        unsafe {
            if !RLE {
                out.set_len(base + n - k + 1);
            }
            let dst = out.as_mut_ptr().add(base);
            let edst = ends.as_mut_ptr().add(ebase);
            for (i, &ch) in seq.iter().enumerate() {
                let c = lut[ch as usize];
                if c == 0xFF {
                    clean = 0;
                } else {
                    clean += 1;
                    fwd = ((fwd << bits) | c as u64) & mask;
                    let canon = if MODE == 1 {
                        rev = (rev >> 2) | (((c ^ 3) as u64) << rshift);
                        fwd.min(rev)
                    } else {
                        fwd
                    };
                    *ring.get_unchecked_mut(i & 7) = (canon & spaced) ^ toggle;
                }
                if i + 1 >= k {
                    let v = if clean >= k {
                        let mut m = *ring.get_unchecked(i & 7);
                        let mut t = 1;
                        while t < W {
                            m = m.min(*ring.get_unchecked(i.wrapping_sub(t) & 7));
                            t += 1;
                        }
                        m ^ toggle
                    } else {
                        AMBIG_MIN
                    };
                    if RLE {
                        nr += (v != prev) as usize;
                        prev = v;
                        *dst.add(nr - 1) = v;
                        *edst.add(nr - 1) = (i + 2 - k) as u32;
                    } else {
                        *dst.add(i + 1 - k) = v;
                    }
                }
            }
            if RLE {
                out.set_len(base + nr);
                ends.set_len(ebase + nr);
            }
        }
    }

    /// General window with direct RLE emission (avoids temporary Vec allocation).
    fn scan_deque_rle(&self, seq: &[u8], out: &mut Vec<u64>, ends: &mut Vec<u32>) {
        let (k, l, w) = (self.k, self.l, self.w);
        let cap = (w + 1).next_power_of_two();
        let cmask = cap - 1;
        let mut dq_val = vec![0u64; cap];
        let mut dq_pos = vec![0usize; cap];
        let (mut head, mut tail) = (0usize, 0usize);
        let rshift = 2 * (l as u32 - 1);
        let (mut fwd, mut rev) = (0u64, 0u64);
        let mut clean = 0usize;
        let mut prev = u64::MAX - 1;
        for (i, &ch) in seq.iter().enumerate() {
            let c = self.lut[ch as usize];
            if c == 0xFF {
                clean = 0;
                head = tail;
            } else {
                clean += 1;
                fwd = ((fwd << self.bits) | c as u64) & self.lmer_mask;
                if self.dna {
                    rev = (rev >> 2) | (((c ^ 3) as u64) << rshift);
                }
                if clean >= l {
                    let mut cand = self.canonical(fwd, rev);
                    if self.spaced != 0 {
                        cand &= self.spaced;
                    }
                    cand ^= self.toggle;
                    while tail != head && dq_val[(tail - 1) & cmask] > cand {
                        tail -= 1;
                    }
                    dq_val[tail & cmask] = cand;
                    dq_pos[tail & cmask] = i;
                    tail += 1;
                    if dq_pos[head & cmask] + w <= i {
                        head += 1;
                    }
                }
            }
            if i + 1 >= k {
                let v = if clean >= k { dq_val[head & cmask] ^ self.toggle } else { AMBIG_MIN };
                let end = (i + 2 - k) as u32;
                if v != prev {
                    out.push(v);
                    ends.push(end);
                    prev = v;
                } else if let Some(last) = ends.last_mut() {
                    *last = end;
                }
            }
        }
    }

    /// General window: monotone deque (any w, any revcom version).
    fn scan_deque(&self, seq: &[u8], out: &mut Vec<u64>) {
        let (k, l, w) = (self.k, self.l, self.w);
        let cap = (w + 1).next_power_of_two();
        let cmask = cap - 1;
        let mut dq_val = vec![0u64; cap];
        let mut dq_pos = vec![0usize; cap];
        let (mut head, mut tail) = (0usize, 0usize); // [head, tail)
        let rshift = 2 * (l as u32 - 1);
        let (mut fwd, mut rev) = (0u64, 0u64);
        let mut clean = 0usize;
        for (i, &ch) in seq.iter().enumerate() {
            let c = self.lut[ch as usize];
            if c == 0xFF {
                clean = 0;
                head = tail;
            } else {
                clean += 1;
                fwd = ((fwd << self.bits) | c as u64) & self.lmer_mask;
                if self.dna {
                    rev = (rev >> 2) | (((c ^ 3) as u64) << rshift);
                }
                if clean >= l {
                    let mut cand = self.canonical(fwd, rev);
                    if self.spaced != 0 {
                        cand &= self.spaced;
                    }
                    cand ^= self.toggle;
                    while tail != head && dq_val[(tail - 1) & cmask] > cand {
                        tail -= 1;
                    }
                    dq_val[tail & cmask] = cand;
                    dq_pos[tail & cmask] = i;
                    tail += 1;
                    if dq_pos[head & cmask] + w <= i {
                        head += 1;
                    }
                }
            }
            if i + 1 >= k {
                out.push(if clean >= k { dq_val[head & cmask] ^ self.toggle } else { AMBIG_MIN });
            }
        }
    }
}

#[inline]
fn revcom_v0(kmer: u64, n: u32) -> u64 {
    let mut k = kmer;
    k = ((k & 0xCCCCCCCCCCCCCCCC) >> 2) | ((k & 0x3333333333333333) << 2);
    k = ((k & 0xF0F0F0F0F0F0F0F0) >> 4) | ((k & 0x0F0F0F0F0F0F0F0F) << 4);
    k = ((k & 0xFF00FF00FF00FF00) >> 8) | ((k & 0x00FF00FF00FF00FF) << 8);
    k = ((k & 0xFFFF0000FFFF0000) >> 16) | ((k & 0x0000FFFF0000FFFF) << 16);
    k = k.rotate_left(32);
    (!k) & ((1u64 << (n * 2)) - 1)
}

/// `TranslateToAllFrames` from `aa_translate.cc`.
pub fn translate_to_all_frames(dna: &[u8], frames: &mut [Vec<u8>; 6]) {
    const MAP: &[u8; 64] = b"KKNNRRSSTTTTIMIIEEDDGGGGAAAAVVVVQQHHRRRRPPPPLLLL**YY*WCCSSSSLLFF";
    const FWD_T: [u8; 256] = {
        let mut t = [0xFFu8; 256];
        t[b'A' as usize] = 0; t[b'a' as usize] = 0;
        t[b'G' as usize] = 1; t[b'g' as usize] = 1;
        t[b'C' as usize] = 2; t[b'c' as usize] = 2;
        t[b'T' as usize] = 3; t[b't' as usize] = 3;
        t
    };
    const REV_T: [u8; 256] = {
        let mut t = [0xFFu8; 256];
        t[b'A' as usize] = 0x30; t[b'a' as usize] = 0x30;
        t[b'G' as usize] = 0x20; t[b'g' as usize] = 0x20;
        t[b'C' as usize] = 0x10; t[b'c' as usize] = 0x10;
        t[b'T' as usize] = 0x00; t[b't' as usize] = 0x00;
        t
    };
    let max_size = dna.len() / 3 + 1;
    for f in frames.iter_mut() {
        f.clear();
        f.resize(max_size, b' ');
    }
    if dna.len() < 3 {
        return;
    }
    let (mut fwd_codon, mut rev_codon) = (0u8, 0u8);
    let mut ambig = 0i32;
    let mut frame_len = [0usize; 6];
    for (i, &ch) in dna.iter().enumerate() {
        let frame = i % 3;
        fwd_codon <<= 2;
        fwd_codon &= 0x3f;
        rev_codon >>= 2;
        if ambig > 0 {
            ambig -= 1;
        }
        let fc = FWD_T[ch as usize];
        let rc = REV_T[ch as usize];
        if fc == 0xFF {
            ambig = 3;
        } else {
            fwd_codon |= fc;
            rev_codon |= rc;
        }
        if i >= 2 {
            let ch = if ambig == 0 { MAP[fwd_codon as usize] } else { b'X' };
            frames[frame][frame_len[frame]] = ch;
            frame_len[frame] += 1;
            let ch = if ambig == 0 { MAP[rev_codon as usize] } else { b'X' };
            let idx = max_size - 1 - frame_len[frame + 3];
            frames[frame + 3][idx] = ch;
            frame_len[frame + 3] += 1;
        }
    }
    for (i, f) in frames.iter_mut().enumerate() {
        if i < 3 {
            f.truncate(frame_len[i]);
        } else {
            let drop = f.len() - frame_len[i];
            f.drain(..drop);
        }
    }
}

/// Literal port of upstream `MinimizerScanner` (queue-based), used as the
/// test oracle for the fast scanners.
#[doc(hidden)]
pub mod reference {
    use super::*;

    pub fn scan(p: &ScanParams, seq: &[u8]) -> Vec<u64> {
        let bits = p.bits as u64;
        let ambig_code: u64 = (1u64 << bits) - 1;
        let (k, l) = (p.k as isize, p.l as isize);
        let finish = seq.len();
        let mut str_pos = 0usize;
        if (finish as isize) + 1 < l {
            str_pos = finish;
        }
        let mut queue: Vec<(u64, isize)> = Vec::new();
        let mut queue_pos: isize = 0;
        let mut loaded_ch: isize = 0;
        let mut last_minimizer: u64 = !0;
        let mut last_ambig: u64 = 0;
        let mut lmer: u64 = 0;
        let mut out = Vec::new();
        let mut ambig_flag;
        'outer: loop {
            if str_pos >= finish {
                break;
            }
            let mut changed = false;
            ambig_flag = false;
            let mut ret = false;
            while !changed {
                if loaded_ch == l {
                    loaded_ch -= 1;
                }
                while loaded_ch < l && str_pos < finish {
                    loaded_ch += 1;
                    lmer <<= bits;
                    last_ambig <<= bits;
                    let code = p.lut[seq[str_pos] as usize];
                    str_pos += 1;
                    if code == 0xFF {
                        queue.clear();
                        queue_pos = 0;
                        lmer = 0;
                        loaded_ch = 0;
                        last_ambig |= ambig_code;
                    } else {
                        lmer |= code as u64;
                    }
                    lmer &= p.lmer_mask;
                    last_ambig &= p.lmer_mask;
                    ambig_flag = last_ambig != 0;
                    if str_pos as isize >= k && loaded_ch < l {
                        ret = true;
                        break;
                    }
                }
                if ret {
                    break;
                }
                if loaded_ch < l {
                    break 'outer;
                }
                let mut canon = if p.dna {
                    let rc = if p.revcom_version == 0 {
                        revcom_v0(lmer, p.l as u32)
                    } else {
                        let mut kk = lmer;
                        kk = ((kk & 0xCCCCCCCCCCCCCCCC) >> 2) | ((kk & 0x3333333333333333) << 2);
                        kk = ((kk & 0xF0F0F0F0F0F0F0F0) >> 4) | ((kk & 0x0F0F0F0F0F0F0F0F) << 4);
                        kk = ((kk & 0xFF00FF00FF00FF00) >> 8) | ((kk & 0x00FF00FF00FF00FF) << 8);
                        kk = ((kk & 0xFFFF0000FFFF0000) >> 16) | ((kk & 0x0000FFFF0000FFFF) << 16);
                        kk = kk.rotate_left(32);
                        ((!kk) >> (64 - p.l as u32 * 2)) & ((1u64 << (p.l as u32 * 2)) - 1)
                    };
                    lmer.min(rc)
                } else {
                    lmer
                };
                if p.spaced != 0 {
                    canon &= p.spaced;
                }
                let cand = canon ^ p.toggle;
                if k == l {
                    last_minimizer = cand ^ p.toggle;
                    ret = true;
                    break;
                }
                while let Some(&(v, _)) = queue.last() {
                    if v > cand {
                        queue.pop();
                    } else {
                        break;
                    }
                }
                if queue.is_empty() && queue_pos >= k - l {
                    changed = true;
                }
                queue.push((cand, queue_pos));
                if queue[0].1 < queue_pos - k + l {
                    queue.remove(0);
                    changed = true;
                }
                if queue_pos == k - l {
                    changed = true;
                }
                queue_pos += 1;
                if str_pos as isize >= k {
                    if queue_pos <= k - l {
                        ambig_flag = true;
                    }
                    break;
                }
            }
            if !ret {
                last_minimizer = queue[0].0 ^ p.toggle;
            }
            out.push(if ambig_flag { AMBIG_MIN } else { last_minimizer });
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    fn random_seq(r: &mut Rng, n: usize, alphabet: &[u8], amb_rate: u64) -> Vec<u8> {
        (0..n)
            .map(|_| {
                if r.next() % 1000 < amb_rate {
                    b"NnRX.-x "[(r.next() % 8) as usize]
                } else {
                    alphabet[(r.next() % alphabet.len() as u64) as usize]
                }
            })
            .collect()
    }

    #[test]
    fn fast_scanners_match_upstream_port() {
        let mut r = Rng(0x1234_5678_9abc_def1);
        let configs: Vec<(usize, usize, u64, bool, i32)> = vec![
            (35, 31, 0, true, 1),
            (35, 31, 0, true, 0),
            (31, 31, 0, true, 1),
            (32, 31, 0, true, 1),
            (25, 21, 0, true, 1),
            (35, 31, 0x3FFF_FFFF_FFFF_FFF3 & ((1 << 62) - 1), true, 1),
            (45, 31, 0, true, 1),
            (12, 8, 0, true, 1),
            (20, 3, 0, true, 1),
            (15, 12, 0, false, 1),
            (16, 12, 0, false, 1),
            (12, 12, 0, false, 1),
        ];
        let dna = b"ACGTacgtACGT";
        let aa = b"ACDEFGHIKLMNPQRSTVWY*UOacdeg";
        for (k, l, spaced, is_dna, rv) in configs {
            let p = ScanParams::new(k, l, spaced, is_dna, DEFAULT_TOGGLE_MASK, rv);
            for trial in 0..300 {
                let n = (r.next() % 260) as usize;
                let rate = [0, 5, 30, 200][trial % 4];
                let s = random_seq(&mut r, n, if is_dna { dna } else { aa }, rate);
                let want = reference::scan(&p, &s);
                let mut got = Vec::new();
                p.scan(&s, &mut got);
                assert_eq!(got.len(), p.kmer_count(n));
                assert_eq!(got, want, "k={} l={} dna={} rv={} seq={}", k, l, is_dna, rv, String::from_utf8_lossy(&s));
                let mut deq = Vec::new();
                p.scan_deque(&s, &mut deq);
                assert_eq!(deq, want);
                let (mut vals, mut ends) = (Vec::new(), Vec::new());
                p.scan_runs(&s, &mut vals, &mut ends);
                let mut expanded = Vec::new();
                let mut st = 0u32;
                for (v, e) in vals.iter().zip(&ends) {
                    assert!(*e > st);
                    expanded.extend(std::iter::repeat_n(*v, (*e - st) as usize));
                    st = *e;
                }
                assert_eq!(expanded, want);
                assert!(vals.windows(2).all(|w| w[0] != w[1]));
            }
        }
    }

    #[test]
    fn translation_frames() {
        let mut f: [Vec<u8>; 6] = Default::default();
        translate_to_all_frames(b"ATGAAACCCGGGTTTNAA", &mut f);
        // frame index = (codon end position) % 3, as upstream
        assert_eq!(f[2], b"MKPGFX");
        assert_eq!(f[0], b"*NPGX");
        assert_eq!(f[1].len(), 5);
        assert_eq!(f[3].len() + f[4].len() + f[5].len(), 16);
    }
}
