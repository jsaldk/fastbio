use crate::simd::{self, FullSeedScan};
use std::fs;

pub const START_WITHIN_SEQ1: u32 = 1;
pub const START_WITHIN_SEQ2: u32 = 2;
pub const STOP_WITHIN_SEQ1: u32 = 4;
pub const STOP_WITHIN_SEQ2: u32 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdapterSpecKind {
    Back,
    Front,
    Anywhere,
}

#[derive(Clone, Debug)]
pub struct RawAdapterSpec {
    pub kind: AdapterSpecKind,
    pub spec: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SingleKind {
    Back,
    NonInternalBack,
    AnchoredBack,
    Front,
    NonInternalFront,
    AnchoredFront,
    AnchoredBoth,
    Anywhere,
}

impl SingleKind {
    pub fn flags(self) -> u32 {
        match self {
            SingleKind::Back => START_WITHIN_SEQ2 | STOP_WITHIN_SEQ1 | STOP_WITHIN_SEQ2,
            SingleKind::NonInternalBack => START_WITHIN_SEQ2 | STOP_WITHIN_SEQ1,
            SingleKind::AnchoredBack => START_WITHIN_SEQ2,
            SingleKind::Front => START_WITHIN_SEQ1 | START_WITHIN_SEQ2 | STOP_WITHIN_SEQ2,
            SingleKind::NonInternalFront => START_WITHIN_SEQ1 | STOP_WITHIN_SEQ2,
            SingleKind::AnchoredFront => STOP_WITHIN_SEQ2,
            SingleKind::AnchoredBoth => 0,
            SingleKind::Anywhere => {
                START_WITHIN_SEQ1 | START_WITHIN_SEQ2 | STOP_WITHIN_SEQ1 | STOP_WITHIN_SEQ2
            }
        }
    }

    pub fn type_label(self) -> &'static str {
        match self {
            SingleKind::Back => "regular 3'",
            SingleKind::NonInternalBack => "non-internal 3'",
            SingleKind::AnchoredBack => "anchored 3'",
            SingleKind::Front => "regular 5'",
            SingleKind::NonInternalFront => "non-internal 5'",
            SingleKind::AnchoredFront => "anchored 5'",
            SingleKind::AnchoredBoth => "anchored 5'/3'",
            SingleKind::Anywhere => "variable 5'/3'",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MatchResult {
    pub a_start: usize,
    pub r_start: usize,
    pub r_stop: usize,
    pub matches: usize,
    pub errors: usize,
    /// True if trimming should remove 5' (prefix up to r_stop), false for 3' (suffix from r_start)
    pub trim_front: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct LinkedMatch {
    pub front: Option<MatchResult>,
    pub back: Option<MatchResult>,
    pub total_matches: usize,
    pub total_errors: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct DpEntry {
    cost: i32,
    matches: i32,
    origin: i32,
}

pub struct AlignerScratch {
    col: Vec<DpEntry>,
}

impl AlignerScratch {
    pub fn new() -> Self {
        Self {
            col: Vec::with_capacity(256),
        }
    }
}

/// IUPAC 4-bit nucleotide mask: A=1, C=2, G=4, T/U=8
#[inline]
pub fn iupac_mask(b: u8) -> u8 {
    match b.to_ascii_uppercase() {
        b'A' => 0b0001,
        b'C' => 0b0010,
        b'G' => 0b0100,
        b'T' | b'U' => 0b1000,
        b'R' => 0b0101,
        b'Y' => 0b1010,
        b'S' => 0b0110,
        b'W' => 0b1001,
        b'K' => 0b1100,
        b'M' => 0b0011,
        b'B' => 0b1110,
        b'D' => 0b1101,
        b'H' => 0b1011,
        b'V' => 0b0111,
        b'N' => 0b1111,
        _ => 0,
    }
}

#[inline]
fn is_plain_acgt(seq: &[u8]) -> bool {
    seq.iter()
        .all(|&b| matches!(b, b'A' | b'C' | b'G' | b'T'))
}

#[derive(Clone, Debug)]
pub struct SingleAdapter {
    pub name: String,
    pub kind: SingleKind,
    pub seq: Vec<u8>,
    pub seq_masks: Vec<u8>,
    pub n_prefix: Vec<usize>,
    pub flags: u32,
    pub min_overlap: usize,
    pub max_err_by_len: Vec<u32>,
    pub indels: bool,
    pub match_read_wildcards: bool,
    pub match_adapter_wildcards: bool,
    pub pure_acgt: bool,

    // Myers bit-parallel tables (m <= 64)
    pub peq_fwd: Option<[u64; 256]>,
    pub peq_rev: Option<[u64; 256]>,
    pub myers_flags: u32,
    pub use_myers: bool,

    // Region A (full-length internal match): K+1 equal-length disjoint long seeds (e.g. 4x 8-mer!)
    pub full_seeds_buf: Vec<u8>,
    pub full_seed_offsets: Vec<u32>,
    pub full_seed_lens: Vec<u32>,
    pub full_seed_adapt_pos: Vec<u32>,
    pub use_full_seed_scan: bool,
    pub use_core_seed_scan: bool,
    pub core_start: usize,
    pub core_end: usize,
    pub lead_n: usize,
    pub tail_all_acgt: bool,

    // Region B (partial overhang tail): Prefix Pigeonhole seeds for imperfect overhangs (len >= zero_err_limit)
    pub tail_seeds_buf: Vec<u8>,
    pub tail_seed_offsets: Vec<u32>,
    pub tail_seed_lens: Vec<u32>,
    pub use_tail_seed_prefilter: bool,

    pub zero_err_limit: usize,
    pub zero_errors_everywhere: bool,
}

impl SingleAdapter {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: String,
        kind: SingleKind,
        raw_seq: &str,
        error_rate: f64,
        min_overlap: usize,
        indels: bool,
        match_read_wildcards: bool,
        match_adapter_wildcards: bool,
    ) -> Result<Self, String> {
        let seq: Vec<u8> = raw_seq
            .bytes()
            .filter(|b| !b.is_ascii_whitespace())
            .map(|b| b.to_ascii_uppercase())
            .collect();
        let m = seq.len();
        if m == 0 {
            return Err("empty adapter sequence".into());
        }

        let mut n_prefix = vec![0usize; m + 1];
        for i in 0..m {
            n_prefix[i + 1] = n_prefix[i] + usize::from(match_adapter_wildcards && seq[i] == b'N');
        }
        if match_adapter_wildcards && n_prefix[m] == m {
            return Err("Cannot have only N wildcards in the sequence".into());
        }

        let eff_full_len = m - n_prefix[m];
        let eff_error_rate = if error_rate >= 1.0 {
            (error_rate / (eff_full_len as f64)).min(1.0)
        } else {
            error_rate
        };

        let flags = kind.flags();
        let eff_min_overlap = match kind {
            SingleKind::AnchoredBack | SingleKind::AnchoredFront | SingleKind::AnchoredBoth => m,
            _ => min_overlap.min(m).max(1),
        };

        let mut max_err_by_len = vec![0u32; m + 1];
        for (l, slot) in max_err_by_len.iter_mut().enumerate().skip(1) {
            *slot = ((l as f64) * eff_error_rate).floor() as u32;
        }

        let seq_masks: Vec<u8> = seq.iter().map(|&b| iupac_mask(b)).collect();
        let pure_acgt = is_plain_acgt(&seq) && !match_read_wildcards;
        let zero_errors_everywhere = max_err_by_len[m] == 0;

        let mut peq_fwd = None;
        let mut peq_rev = None;
        let mut use_myers = false;
        let mut myers_flags = 0u32;

        if m <= 64 {
            let mut pf = [0u64; 256];
            let mut pr = [0u64; 256];
            for ch in 0u16..256 {
                let cb = ch as u8;
                let mut mf = 0u64;
                let mut mr = 0u64;
                for i in 0..m {
                    if Self::base_matches_cfg(
                        seq[i],
                        seq_masks[i],
                        cb,
                        match_adapter_wildcards,
                        match_read_wildcards,
                    ) {
                        mf |= 1u64 << i;
                        mr |= 1u64 << (m - 1 - i);
                    }
                }
                pf[ch as usize] = mf;
                pr[ch as usize] = mr;
            }
            peq_fwd = Some(pf);
            peq_rev = Some(pr);

            match kind {
                SingleKind::Back => {
                    use_myers = true;
                    myers_flags = 1 | 2 | 4;
                }
                SingleKind::NonInternalBack => {
                    use_myers = true;
                    myers_flags = 1 | 2;
                }
                SingleKind::AnchoredBack => {
                    use_myers = true;
                    myers_flags = 1;
                }
                SingleKind::AnchoredFront => {
                    use_myers = true;
                    myers_flags = 4;
                }
                SingleKind::Front => {
                    use_myers = true;
                    myers_flags = 1 | 2 | 4 | 8;
                }
                SingleKind::NonInternalFront => {
                    use_myers = true;
                    myers_flags = 1 | 2 | 8;
                }
                SingleKind::AnchoredBoth | SingleKind::Anywhere => {
                    use_myers = false;
                }
            }
        }

        let mut zero_err_limit = m + 1;
        for (l, &e) in max_err_by_len.iter().enumerate().skip(1) {
            if e >= 1 {
                zero_err_limit = l;
                break;
            }
        }

        // Region A: K+1 equal-length disjoint long seeds across A[0..m] (for Back and Front)
        let mut full_seeds_buf = Vec::new();
        let mut full_seed_offsets = Vec::new();
        let mut full_seed_lens = Vec::new();
        let mut full_seed_adapt_pos = Vec::new();
        let mut use_full_seed_scan = false;
        let mut use_core_seed_scan = false;
        let mut core_start = 0usize;
        let mut core_end = 0usize;

        let k_max = max_err_by_len[eff_full_len] as usize;
        if pure_acgt
            && !zero_errors_everywhere
            && matches!(kind, SingleKind::Back | SingleKind::Front)
            && (1..=3).contains(&k_max)
        {
            let n_seeds = k_max + 1;
            let w = m / n_seeds;
            if w >= 4 {
                for s in 0..n_seeds {
                    let apos = s * w;
                    full_seed_offsets.push(full_seeds_buf.len() as u32);
                    full_seed_lens.push(w as u32);
                    full_seed_adapt_pos.push(apos as u32);
                    full_seeds_buf.extend_from_slice(&seq[apos..apos + w]);
                }
                use_full_seed_scan = true;
            }
        } else if !pure_acgt
            && !match_read_wildcards
            && match_adapter_wildcards
            && matches!(kind, SingleKind::Back | SingleKind::Front)
            && k_max <= 3
        {
            // Find longest contiguous pure-ACGT run inside wildcard adapter.
            // Any full-length alignment with <= k_max total errors has <= k_max errors
            // inside this core, so by Pigeonhole at least one of k_max+1 disjoint seeds
            // matches verbatim.
            let mut best_s = 0usize;
            let mut best_e = 0usize;
            let mut cur_s = 0usize;
            for (i, &b) in seq.iter().enumerate() {
                if matches!(b, b'A' | b'C' | b'G' | b'T') {
                    if i == cur_s || !matches!(seq[i - 1], b'A' | b'C' | b'G' | b'T') {
                        cur_s = i;
                    }
                    if i + 1 - cur_s > best_e - best_s {
                        best_s = cur_s;
                        best_e = i + 1;
                    }
                }
            }
            let core_len = best_e - best_s;
            let n_seeds = k_max + 1;
            let w = core_len / n_seeds;
            if (k_max == 0 && core_len >= 4) || (k_max >= 1 && w >= 4) {
                core_start = best_s;
                core_end = best_e;
                if k_max >= 1 {
                    for s in 0..n_seeds {
                        let apos = best_s + s * w;
                        full_seed_offsets.push(full_seeds_buf.len() as u32);
                        full_seed_lens.push(w as u32);
                        full_seed_adapt_pos.push(apos as u32);
                        full_seeds_buf.extend_from_slice(&seq[apos..apos + w]);
                    }
                }
                use_core_seed_scan = true;
            }
        }

        let mut lead_n = 0usize;
        while lead_n < m && match_adapter_wildcards && seq[lead_n] == b'N' {
            lead_n += 1;
        }
        let tail_all_acgt = !pure_acgt
            && !match_read_wildcards
            && match_adapter_wildcards
            && kind == SingleKind::Back
            && lead_n > 0
            && lead_n < m
            && is_plain_acgt(&seq[lead_n..]);

        // Region B: Prefix Pigeonhole seeds for imperfect partial overhangs (len in [zero_err_limit .. m-1])
        let mut tail_seeds_buf = Vec::new();
        let mut tail_seed_offsets = Vec::new();
        let mut tail_seed_lens = Vec::new();
        let mut use_tail_seed_prefilter = false;

        if (pure_acgt || tail_all_acgt)
            && !zero_errors_everywhere
            && matches!(kind, SingleKind::Back | SingleKind::Front)
            && zero_err_limit < m - lead_n
        {
            let eff_base = if tail_all_acgt { lead_n } else { 0 };
            let eff_m = m - eff_base;
            let k_ov = max_err_by_len[eff_m - 1] as usize;
            if zero_err_limit >= 6 && (1..=3).contains(&k_ov) {
                let mut trans = vec![0usize; k_ov + 1];
                for (r, tslot) in trans.iter_mut().enumerate().skip(1) {
                    for (l, &e) in max_err_by_len.iter().enumerate().take(eff_m).skip(1) {
                        if e as usize >= r {
                            *tslot = l;
                            break;
                        }
                    }
                }
                let mut intervals: Vec<(usize, usize)> = Vec::with_capacity(k_ov + 1);
                let half = trans[1] / 2;
                intervals.push((0, half));
                intervals.push((half, trans[1]));
                for r in 1..k_ov {
                    intervals.push((trans[r], trans[r + 1]));
                }
                let all_ok = intervals.len() == k_ov + 1
                    && intervals.iter().all(|&(a, b)| b > a && b - a >= 3 && b < eff_m);
                if all_ok {
                    for &(a, b) in &intervals {
                        let (sa, sb) = if kind == SingleKind::Back {
                            (eff_base + a, eff_base + b)
                        } else {
                            (m - b, m - a)
                        };
                        tail_seed_offsets.push(tail_seeds_buf.len() as u32);
                        tail_seed_lens.push((sb - sa) as u32);
                        tail_seeds_buf.extend_from_slice(&seq[sa..sb]);
                    }
                    use_tail_seed_prefilter = true;
                }
            }
        }

        Ok(Self {
            name,
            kind,
            seq,
            seq_masks,
            n_prefix,
            flags,
            min_overlap: eff_min_overlap,
            max_err_by_len,
            indels,
            match_read_wildcards,
            match_adapter_wildcards,
            pure_acgt,
            peq_fwd,
            peq_rev,
            myers_flags,
            use_myers,
            full_seeds_buf,
            full_seed_offsets,
            full_seed_lens,
            full_seed_adapt_pos,
            use_full_seed_scan,
            use_core_seed_scan,
            core_start,
            core_end,
            lead_n,
            tail_all_acgt,
            tail_seeds_buf,
            tail_seed_offsets,
            tail_seed_lens,
            use_tail_seed_prefilter,
            zero_err_limit,
            zero_errors_everywhere,
        })
    }

    #[inline]
    fn base_matches_cfg(
        a_upper: u8,
        a_mask: u8,
        r_byte: u8,
        match_adapter_wc: bool,
        match_read_wc: bool,
    ) -> bool {
        let r_upper = r_byte.to_ascii_uppercase();
        if !match_adapter_wc && !match_read_wc {
            return a_upper == r_upper;
        }
        let r_mask = iupac_mask(r_upper);
        if match_adapter_wc && match_read_wc {
            (a_mask & r_mask) != 0
        } else if match_adapter_wc {
            let r_std = match r_upper {
                b'A' => 0b0001,
                b'C' => 0b0010,
                b'G' => 0b0100,
                b'T' | b'U' => 0b1000,
                _ => 0,
            };
            (a_mask & r_std) != 0
        } else {
            let a_std = match a_upper {
                b'A' => 0b0001,
                b'C' => 0b0010,
                b'G' => 0b0100,
                b'T' | b'U' => 0b1000,
                _ => 0,
            };
            (a_std & r_mask) != 0
        }
    }

    #[inline]
    fn base_matches(&self, i: usize, r_byte: u8) -> bool {
        if self.pure_acgt {
            (r_byte & 0xDF) == self.seq[i]
        } else {
            Self::base_matches_cfg(
                self.seq[i],
                self.seq_masks[i],
                r_byte,
                self.match_adapter_wildcards,
                self.match_read_wildcards,
            )
        }
    }

    #[inline]
    fn pick_better(a: Option<MatchResult>, b: Option<MatchResult>) -> Option<MatchResult> {
        match (a, b) {
            (None, x) | (x, None) => x,
            (Some(x), Some(y)) => {
                if y.matches != x.matches {
                    if y.matches > x.matches { Some(y) } else { Some(x) }
                } else if y.errors != x.errors {
                    if y.errors < x.errors { Some(y) } else { Some(x) }
                } else {
                    let ox = (x.r_start as i32) - (x.a_start as i32);
                    let oy = (y.r_start as i32) - (y.a_start as i32);
                    if oy != ox {
                        if oy < ox { Some(y) } else { Some(x) }
                    } else if y.r_stop > x.r_stop {
                        Some(y)
                    } else {
                        Some(x)
                    }
                }
            }
        }
    }

    #[inline]
    pub fn find_match(&self, read: &[u8], scratch: &mut AlignerScratch) -> Option<MatchResult> {
        let n = read.len();
        let m = self.seq.len();
        if n == 0 {
            return None;
        }

        // ULTRA-FAST TWO-REGION PATH FOR PURE-ACGT 3' (-a) AND 5' (-g) ADAPTERS
        if self.pure_acgt {
            match self.kind {
                SingleKind::Back => {
                    return self.find_match_back_fast(read, scratch);
                }
                SingleKind::Front => {
                    return self.find_match_front_fast(read, scratch);
                }
                SingleKind::AnchoredFront => {
                    if n >= m {
                        let mut exact = true;
                        for (k, &rb) in read.iter().enumerate().take(m) {
                            if (rb & 0xDF) != self.seq[k] {
                                exact = false;
                                break;
                            }
                        }
                        if exact {
                            return Some(MatchResult {
                                a_start: 0,
                                r_start: 0,
                                r_stop: m,
                                matches: m,
                                errors: 0,
                                trim_front: true,
                            });
                        }
                    }
                    if self.zero_errors_everywhere {
                        return None;
                    }
                }
                SingleKind::AnchoredBack => {
                    if n >= m {
                        let start = n - m;
                        let mut exact = true;
                        for k in 0..m {
                            if (read[start + k] & 0xDF) != self.seq[k] {
                                exact = false;
                                break;
                            }
                        }
                        if exact {
                            return Some(MatchResult {
                                a_start: 0,
                                r_start: start,
                                r_stop: n,
                                matches: m,
                                errors: 0,
                                trim_front: false,
                            });
                        }
                    }
                    if self.zero_errors_everywhere {
                        return None;
                    }
                }
                SingleKind::NonInternalBack if self.zero_errors_everywhere => {
                    let l = simd::find_exact_3p_overhang(read, &self.seq, self.min_overlap, m);
                    return if l > 0 {
                        Some(MatchResult {
                            a_start: 0,
                            r_start: n - l,
                            r_stop: n,
                            matches: l,
                            errors: 0,
                            trim_front: false,
                        })
                    } else {
                        None
                    };
                }
                SingleKind::NonInternalFront if self.zero_errors_everywhere => {
                    let l = simd::find_exact_5p_overhang(read, &self.seq, self.min_overlap, m);
                    return if l > 0 {
                        Some(MatchResult {
                            a_start: m - l,
                            r_start: 0,
                            r_stop: l,
                            matches: l,
                            errors: 0,
                            trim_front: true,
                        })
                    } else {
                        None
                    };
                }
                _ => {}
            }
        }

        // Fast core-seed + tail-window path for IUPAC/N-wildcard 3' (-a) and 5' (-g) adapters
        if self.use_core_seed_scan {
            return self.find_match_wildcard_fast(read, scratch);
        }

        // TIER 1: Myers 64-bit bit-parallel exact rejection filter
        if self.use_myers {
            let peq = if (self.myers_flags & 8) != 0 {
                self.peq_rev.as_ref().unwrap()
            } else {
                self.peq_fwd.as_ref().unwrap()
            };
            let myers_slice = if self.kind == SingleKind::AnchoredFront {
                let lim = (m + self.max_err_by_len[m] as usize).min(n);
                &read[..lim]
            } else if matches!(self.kind, SingleKind::NonInternalBack | SingleKind::AnchoredBack) {
                let lim = m + self.max_err_by_len[m] as usize;
                if n > lim { &read[n - lim..] } else { read }
            } else if self.kind == SingleKind::NonInternalFront {
                let lim = (m + self.max_err_by_len[m] as usize).min(n);
                &read[..lim]
            } else {
                read
            };
            if !simd::myers_exists_64(
                peq,
                m as u32,
                myers_slice,
                self.min_overlap as u32,
                &self.max_err_by_len,
                self.myers_flags,
            ) {
                return None;
            }
        }

        // TIER 2: Exact Cutadapt 3.1 aligner
        if !self.indels {
            self.align_no_indels_with_flags(read, self.flags, 0)
        } else {
            self.align_ukkonen_with_flags(read, self.flags, 0, scratch)
        }
    }

    /// Two-region exact + windowed fast path for pure-ACGT regular 3' (`-a`) adapters.
    /// 100% mathematically equivalent to full-read DP (zero false negatives, exact tie-breaking).
    #[inline]
    fn find_match_back_fast(
        &self,
        read: &[u8],
        scratch: &mut AlignerScratch,
    ) -> Option<MatchResult> {
        let n = read.len();
        let m = self.seq.len();
        let k_max = self.max_err_by_len[m] as usize;

        if self.zero_errors_everywhere {
            if n >= m {
                if let Some(pos) = simd::find_exact_casei(read, &self.seq) {
                    return Some(MatchResult {
                        a_start: 0,
                        r_start: pos,
                        r_stop: pos + m,
                        matches: m,
                        errors: 0,
                        trim_front: false,
                    });
                }
            }
            let l = simd::find_exact_3p_overhang(read, &self.seq, self.min_overlap, m - 1);
            return if l > 0 {
                Some(MatchResult {
                    a_start: 0,
                    r_start: n - l,
                    r_stop: n,
                    matches: l,
                    errors: 0,
                    trim_front: false,
                })
            } else {
                None
            };
        }

        if !self.use_full_seed_scan {
            // Fallback for short/high-error adapters: exact -> Myers -> DP
            if n >= m {
                if let Some(pos) = simd::find_exact_casei(read, &self.seq) {
                    return Some(MatchResult {
                        a_start: 0,
                        r_start: pos,
                        r_stop: pos + m,
                        matches: m,
                        errors: 0,
                        trim_front: false,
                    });
                }
            }
            if self.use_myers
                && !simd::myers_exists_64(
                    self.peq_fwd.as_ref().unwrap(),
                    m as u32,
                    read,
                    self.min_overlap as u32,
                    &self.max_err_by_len,
                    self.myers_flags,
                )
            {
                return None;
            }
            return if !self.indels {
                self.align_no_indels_with_flags(read, self.flags, 0)
            } else {
                self.align_ukkonen_with_flags(read, self.flags, 0, scratch)
            };
        }

        // REGION A: Single fused AVX2/AVX-512 pass for BOTH exact full match AND K+1 long seeds!
        let mut best: Option<MatchResult> = None;
        if n + k_max >= m {
            match simd::scan_full_seeds_casei(
                read,
                &self.seq,
                &self.full_seeds_buf,
                &self.full_seed_offsets,
                &self.full_seed_lens,
                &self.full_seed_adapt_pos,
                k_max as u32,
            ) {
                FullSeedScan::Exact(pos) => {
                    // Globally optimal (m matches, 0 errors, leftmost)!
                    return Some(MatchResult {
                        a_start: 0,
                        r_start: pos,
                        r_stop: pos + m,
                        matches: m,
                        errors: 0,
                        trim_front: false,
                    });
                }
                FullSeedScan::NoHit => {}
                FullSeedScan::Window(ws, we) => {
                    let sub = &read[ws..we];
                    let full_flags = START_WITHIN_SEQ2 | STOP_WITHIN_SEQ2;
                    let may_hit = if self.use_myers {
                        simd::myers_exists_64(
                            self.peq_fwd.as_ref().unwrap(),
                            m as u32,
                            sub,
                            m as u32,
                            &self.max_err_by_len,
                            1 | 4, // start_within_seq2 | stop_within_seq2
                        )
                    } else {
                        true
                    };
                    if may_hit {
                        best = if !self.indels {
                            self.align_no_indels_with_flags(sub, full_flags, ws)
                        } else {
                            self.align_ukkonen_with_flags(sub, full_flags, ws, scratch)
                        };
                    }
                }
            }
        }

        // REGION B: Partial 3' overhang (O <= L < m, ending at j = n), strictly inside last (m - 1 + k_ov) bytes!
        // If Region A already found a full match with matches >= m - 1 and errors == 0 (impossible since exact returned)
        // or matches == m (insertion), no partial overhang of length < m can have >= m matches!
        if let Some(b) = best {
            if b.matches >= m {
                return Some(b);
            }
        }

        // B1: Ultra-fast 1-vector AVX2 check for exact 0-error 3' overhang
        let ex_ov = simd::find_exact_3p_overhang(read, &self.seq, self.min_overlap, m - 1);
        if ex_ov > 0 {
            best = Self::pick_better(
                best,
                Some(MatchResult {
                    a_start: 0,
                    r_start: n - ex_ov,
                    r_stop: n,
                    matches: ex_ov,
                    errors: 0,
                    trim_front: false,
                }),
            );
        }

        // B2: Imperfect partial 3' overhang (only possible if zero_err_limit < m, and must beat current best!)
        // If we already have an exact overhang of length ex_ov, any imperfect match must have length >= ex_ov + 1.
        // If Region A already found a match with best_m matches, any partial overhang must have length >= best_m.
        let best_floor = best
            .map(|b| if b.errors == 0 { b.matches + 1 } else { b.matches })
            .unwrap_or(0);
        let min_ov_imp = self.zero_err_limit.max(self.min_overlap).max(best_floor);
        if min_ov_imp < m {
            let k_ov = self.max_err_by_len[m - 1] as usize;
            let tail_len = (m - 1 + k_ov).min(n);
            let tail_off = n - tail_len;
            let tail = &read[tail_off..];

            let need_tail_myers = if self.use_tail_seed_prefilter {
                simd::prefilter_seeds_casei(
                    tail,
                    &self.tail_seeds_buf,
                    &self.tail_seed_offsets,
                    &self.tail_seed_lens,
                )
            } else {
                true
            };

            if need_tail_myers {
                let tail_hit = if self.use_myers {
                    simd::myers_exists_64(
                        self.peq_fwd.as_ref().unwrap(),
                        (m - 1) as u32,
                        tail,
                        min_ov_imp as u32,
                        &self.max_err_by_len,
                        1 | 2,
                    )
                } else {
                    true
                };
                if tail_hit {
                    let ov_flags = START_WITHIN_SEQ2 | STOP_WITHIN_SEQ1;
                    let cand = if !self.indels {
                        self.align_no_indels_with_flags(tail, ov_flags, tail_off)
                    } else {
                        self.align_ukkonen_with_flags(tail, ov_flags, tail_off, scratch)
                    };
                    best = Self::pick_better(best, cand);
                }
            }
        }

        best
    }

    /// Two-region exact + windowed fast path for pure-ACGT regular 5' (`-g`) adapters.
    #[inline]
    fn find_match_front_fast(
        &self,
        read: &[u8],
        scratch: &mut AlignerScratch,
    ) -> Option<MatchResult> {
        let n = read.len();
        let m = self.seq.len();
        let k_max = self.max_err_by_len[m] as usize;

        if self.zero_errors_everywhere {
            if n >= m {
                if let Some(pos) = simd::find_exact_casei(read, &self.seq) {
                    return Some(MatchResult {
                        a_start: 0,
                        r_start: pos,
                        r_stop: pos + m,
                        matches: m,
                        errors: 0,
                        trim_front: true,
                    });
                }
            }
            let l = simd::find_exact_5p_overhang(read, &self.seq, self.min_overlap, m - 1);
            return if l > 0 {
                Some(MatchResult {
                    a_start: m - l,
                    r_start: 0,
                    r_stop: l,
                    matches: l,
                    errors: 0,
                    trim_front: true,
                })
            } else {
                None
            };
        }

        if !self.use_full_seed_scan {
            if n >= m {
                if let Some(pos) = simd::find_exact_casei(read, &self.seq) {
                    return Some(MatchResult {
                        a_start: 0,
                        r_start: pos,
                        r_stop: pos + m,
                        matches: m,
                        errors: 0,
                        trim_front: true,
                    });
                }
            }
            if self.use_myers
                && !simd::myers_exists_64(
                    self.peq_rev.as_ref().unwrap(),
                    m as u32,
                    read,
                    self.min_overlap as u32,
                    &self.max_err_by_len,
                    self.myers_flags,
                )
            {
                return None;
            }
            return if !self.indels {
                self.align_no_indels_with_flags(read, self.flags, 0)
            } else {
                self.align_ukkonen_with_flags(read, self.flags, 0, scratch)
            };
        }

        // REGION A: Full-length match anywhere in read
        let mut best: Option<MatchResult> = None;
        if n + k_max >= m {
            match simd::scan_full_seeds_casei(
                read,
                &self.seq,
                &self.full_seeds_buf,
                &self.full_seed_offsets,
                &self.full_seed_lens,
                &self.full_seed_adapt_pos,
                k_max as u32,
            ) {
                FullSeedScan::Exact(pos) => {
                    return Some(MatchResult {
                        a_start: 0,
                        r_start: pos,
                        r_stop: pos + m,
                        matches: m,
                        errors: 0,
                        trim_front: true,
                    });
                }
                FullSeedScan::NoHit => {}
                FullSeedScan::Window(ws, we) => {
                    let sub = &read[ws..we];
                    let full_flags = START_WITHIN_SEQ2 | STOP_WITHIN_SEQ2;
                    let may_hit = if self.use_myers {
                        simd::myers_exists_64(
                            self.peq_fwd.as_ref().unwrap(),
                            m as u32,
                            sub,
                            m as u32,
                            &self.max_err_by_len,
                            1 | 4,
                        )
                    } else {
                        true
                    };
                    if may_hit {
                        best = if !self.indels {
                            self.align_no_indels_with_flags(sub, full_flags, ws)
                        } else {
                            self.align_ukkonen_with_flags(sub, full_flags, ws, scratch)
                        };
                    }
                }
            }
        }

        if let Some(b) = best {
            if b.matches >= m {
                return Some(b);
            }
        }

        // REGION B: Partial 5' overhang (O <= L < m, starting at r_start = 0), strictly inside first (m - 1 + k_ov) bytes!
        let ex_ov = simd::find_exact_5p_overhang(read, &self.seq, self.min_overlap, m - 1);
        if ex_ov > 0 {
            best = Self::pick_better(
                best,
                Some(MatchResult {
                    a_start: m - ex_ov,
                    r_start: 0,
                    r_stop: ex_ov,
                    matches: ex_ov,
                    errors: 0,
                    trim_front: true,
                }),
            );
        }

        let best_floor = best
            .map(|b| if b.errors == 0 { b.matches + 1 } else { b.matches })
            .unwrap_or(0);
        let min_ov_imp = self.zero_err_limit.max(self.min_overlap).max(best_floor);
        if min_ov_imp < m {
            let k_ov = self.max_err_by_len[m - 1] as usize;
            let head_len = (m - 1 + k_ov).min(n);
            let head = &read[..head_len];

            let need_head_myers = if self.use_tail_seed_prefilter {
                simd::prefilter_seeds_casei(
                    head,
                    &self.tail_seeds_buf,
                    &self.tail_seed_offsets,
                    &self.tail_seed_lens,
                )
            } else {
                true
            };

            if need_head_myers {
                let head_hit = if self.use_myers {
                    simd::myers_exists_64(
                        self.peq_rev.as_ref().unwrap(),
                        (m - 1) as u32,
                        head,
                        min_ov_imp as u32,
                        &self.max_err_by_len,
                        1 | 2 | 8, // reversed: matches suffix of A against prefix of head
                    )
                } else {
                    true
                };
                if head_hit {
                    let ov_flags = START_WITHIN_SEQ1 | STOP_WITHIN_SEQ2;
                    let cand = if !self.indels {
                        self.align_no_indels_with_flags(head, ov_flags, 0)
                    } else {
                        self.align_ukkonen_with_flags(head, ov_flags, 0, scratch)
                    };
                    best = Self::pick_better(best, cand);
                }
            }
        }

        best
    }

    /// Core-seed + windowed fast path for IUPAC/N-wildcard regular 3' (`-a`) and 5' (`-g`) adapters.
    /// Zero false negatives: any full-length match with <= k_max errors matches at least one
    /// pure-ACGT core seed verbatim by the Pigeonhole Principle; partial overhangs are strictly
    /// bounded to the trailing/leading (m - 1 + k_ov) bytes.
    #[inline]
    fn find_match_wildcard_fast(
        &self,
        read: &[u8],
        scratch: &mut AlignerScratch,
    ) -> Option<MatchResult> {
        let n = read.len();
        let m = self.seq.len();
        let is_back = self.kind == SingleKind::Back;
        let k_max = self.max_err_by_len[m - self.n_prefix[m]] as usize;

        // REGION A: Full-length match anywhere in read (STOP_WITHIN_SEQ2)
        let mut best: Option<MatchResult> = None;
        if n + k_max >= m {
            let win = if k_max == 0 {
                let core = &self.seq[self.core_start..self.core_end];
                match simd::find_exact_casei(read, core) {
                    None => None,
                    Some(pos) => {
                        if pos >= self.core_start && (pos - self.core_start) + m <= n {
                            let ws = pos - self.core_start;
                            let we = (ws + m).min(n);
                            Some((ws, we))
                        } else {
                            // Rare case where core appears too close to read boundary; fall back to full read
                            Some((0, n))
                        }
                    }
                }
            } else {
                match simd::scan_core_seeds_casei(
                    read,
                    m,
                    &self.full_seeds_buf,
                    &self.full_seed_offsets,
                    &self.full_seed_lens,
                    &self.full_seed_adapt_pos,
                    k_max as u32,
                ) {
                    FullSeedScan::NoHit => None,
                    FullSeedScan::Window(ws, we) => Some((ws, we)),
                    FullSeedScan::Exact(_) => Some((0, n)),
                }
            };

            if let Some((ws, we)) = win {
                let sub = &read[ws..we];
                let full_flags = START_WITHIN_SEQ2 | STOP_WITHIN_SEQ2;
                let may_hit = if self.use_myers {
                    simd::myers_exists_64(
                        self.peq_fwd.as_ref().unwrap(),
                        m as u32,
                        sub,
                        m as u32,
                        &self.max_err_by_len,
                        1 | 4,
                    )
                } else {
                    true
                };
                if may_hit {
                    best = if !self.indels {
                        self.align_no_indels_with_flags(sub, full_flags, ws)
                    } else {
                        self.align_ukkonen_with_flags(sub, full_flags, ws, scratch)
                    };
                }
            }
        }

        if let Some(b) = best {
            if b.matches >= m {
                return Some(b);
            }
        }

        // REGION B: Partial overhang strictly inside trailing/leading (m - 1 + k_ov) bytes
        let k_ov = self.max_err_by_len[(m - 1).saturating_sub(self.n_prefix[m - 1])] as usize;
        if is_back {
            let tail_len = (m - 1 + k_ov).min(n);
            let tail_off = n - tail_len;
            let tail = &read[tail_off..];

            if self.tail_all_acgt
                && self.use_tail_seed_prefilter
                && n >= self.lead_n
                && read[n - self.lead_n..]
                    .iter()
                    .all(|&b| matches!(b & 0xDF, b'A' | b'C' | b'G' | b'T'))
            {
                let ln = self.lead_n;
                // Trivial 0-error match of leading N's (if ln >= min_overlap)
                if ln >= self.min_overlap {
                    best = Self::pick_better(
                        best,
                        Some(MatchResult {
                            a_start: 0,
                            r_start: n - ln,
                            r_stop: n,
                            matches: ln,
                            errors: 0,
                            trim_front: false,
                        }),
                    );
                }
                // Check exact 0-error extension into seq[ln..] (wait: only if read[n-l..n-ln] are ACGT;
                // if any N appears before the match, fall through to exact DP via seed prefilter)
                let core_slice = &self.seq[ln..];
                let max_ext = (m - 1 - ln).min(n - ln);
                if max_ext >= 1 {
                    let hit = if max_ext >= 3 {
                        simd::find_exact_3p_overhang(read, core_slice, 1, max_ext)
                    } else {
                        let mut found = 0usize;
                        for l in (1..=max_ext).rev() {
                            if read[n - l..]
                                .iter()
                                .zip(&core_slice[..l])
                                .all(|(&rb, &ab)| (rb & 0xDF) == ab)
                            {
                                found = l;
                                break;
                            }
                        }
                        found
                    };
                    if hit > 0 && n >= ln + hit {
                        if read[n - ln - hit..n - hit]
                            .iter()
                            .all(|&b| matches!(b & 0xDF, b'A' | b'C' | b'G' | b'T'))
                        {
                            let tot_l = ln + hit;
                            if tot_l >= self.min_overlap {
                                best = Self::pick_better(
                                    best,
                                    Some(MatchResult {
                                        a_start: 0,
                                        r_start: n - tot_l,
                                        r_stop: n,
                                        matches: tot_l,
                                        errors: 0,
                                        trim_front: false,
                                    }),
                                );
                            }
                        } else {
                            // Leading-N region of this exact hit contained a non-ACGT char; run exact DP!
                            let ov_flags = START_WITHIN_SEQ2 | STOP_WITHIN_SEQ1;
                            let cand = if !self.indels {
                                self.align_no_indels_with_flags(tail, ov_flags, tail_off)
                            } else {
                                self.align_ukkonen_with_flags(tail, ov_flags, tail_off, scratch)
                            };
                            return Self::pick_better(best, cand);
                        }
                    }
                }
                // Check imperfect overhangs (only possible if tail contains at least one Prefix-Pigeonhole seed)
                if simd::prefilter_seeds_casei(
                    tail,
                    &self.tail_seeds_buf,
                    &self.tail_seed_offsets,
                    &self.tail_seed_lens,
                ) {
                    let ov_flags = START_WITHIN_SEQ2 | STOP_WITHIN_SEQ1;
                    let cand = if !self.indels {
                        self.align_no_indels_with_flags(tail, ov_flags, tail_off)
                    } else {
                        self.align_ukkonen_with_flags(tail, ov_flags, tail_off, scratch)
                    };
                    best = Self::pick_better(best, cand);
                }
                return best;
            }

            let tail_hit = if self.use_myers {
                simd::myers_exists_64(
                    self.peq_fwd.as_ref().unwrap(),
                    m as u32,
                    tail,
                    self.min_overlap as u32,
                    &self.max_err_by_len,
                    1 | 2,
                )
            } else {
                true
            };
            if tail_hit {
                let ov_flags = START_WITHIN_SEQ2 | STOP_WITHIN_SEQ1;
                let cand = if !self.indels {
                    self.align_no_indels_with_flags(tail, ov_flags, tail_off)
                } else {
                    self.align_ukkonen_with_flags(tail, ov_flags, tail_off, scratch)
                };
                best = Self::pick_better(best, cand);
            }
        } else {
            let head_len = (m - 1 + k_ov).min(n);
            let head = &read[..head_len];
            let head_hit = if self.use_myers {
                simd::myers_exists_64(
                    self.peq_rev.as_ref().unwrap(),
                    m as u32,
                    head,
                    self.min_overlap as u32,
                    &self.max_err_by_len,
                    1 | 2 | 8,
                )
            } else {
                true
            };
            if head_hit {
                let ov_flags = START_WITHIN_SEQ1 | STOP_WITHIN_SEQ2;
                let cand = if !self.indels {
                    self.align_no_indels_with_flags(head, ov_flags, 0)
                } else {
                    self.align_ukkonen_with_flags(head, ov_flags, 0, scratch)
                };
                best = Self::pick_better(best, cand);
            }
        }

        best
    }

    fn align_no_indels_with_flags(
        &self,
        read: &[u8],
        flags: u32,
        read_offset: usize,
    ) -> Option<MatchResult> {
        let m = self.seq.len();
        let n = read.len();
        let start_in_s1 = (flags & START_WITHIN_SEQ1) != 0;
        let start_in_s2 = (flags & START_WITHIN_SEQ2) != 0;
        let stop_in_s1 = (flags & STOP_WITHIN_SEQ1) != 0;
        let stop_in_s2 = (flags & STOP_WITHIN_SEQ2) != 0;

        let min_d: isize = if start_in_s1 {
            -((m as isize) - (self.min_overlap as isize))
        } else {
            0
        };
        let max_d: isize = if start_in_s2 {
            if stop_in_s1 {
                (n as isize) - (self.min_overlap as isize)
            } else {
                (n as isize) - (m as isize)
            }
        } else {
            0
        };

        let mut best: Option<MatchResult> = None;

        for d in min_d..=max_d {
            let a_start = if d < 0 { (-d) as usize } else { 0 };
            let r_start = if d > 0 { d as usize } else { 0 };
            if a_start > 0 && !start_in_s1 {
                continue;
            }
            if r_start > 0 && !start_in_s2 {
                continue;
            }
            let len = (m - a_start).min(n - r_start);
            if len < self.min_overlap {
                continue;
            }
            let a_stop = a_start + len;
            let r_stop = r_start + len;
            if a_stop < m && !stop_in_s1 {
                continue;
            }
            if r_stop < n && !stop_in_s2 {
                continue;
            }

            let eff_len = len - (self.n_prefix[a_stop] - self.n_prefix[a_start]);
            let max_e = self.max_err_by_len[eff_len] as usize;
            let mut errors = 0usize;
            for k in 0..len {
                if !self.base_matches(a_start + k, read[r_start + k]) {
                    errors += 1;
                    if errors > max_e {
                        break;
                    }
                }
            }
            if errors <= max_e {
                let matches = len - errors;
                let better = match best {
                    None => true,
                    Some(b) => {
                        matches > b.matches || (matches == b.matches && errors < b.errors)
                    }
                };
                if better {
                    let abs_r_start = r_start + read_offset;
                    let trim_front = match self.kind {
                        SingleKind::Front
                        | SingleKind::NonInternalFront
                        | SingleKind::AnchoredFront => true,
                        SingleKind::Anywhere => abs_r_start == 0,
                        _ => false,
                    };
                    best = Some(MatchResult {
                        a_start,
                        r_start: abs_r_start,
                        r_stop: r_stop + read_offset,
                        matches,
                        errors,
                        trim_front,
                    });
                }
            }
        }
        best
    }

    fn align_ukkonen_with_flags(
        &self,
        read: &[u8],
        flags: u32,
        read_offset: usize,
        scratch: &mut AlignerScratch,
    ) -> Option<MatchResult> {
        let m = self.seq.len();
        let n = read.len();
        let k_max = self.max_err_by_len[m - self.n_prefix[m]] as i32;

        let start_in_s1 = (flags & START_WITHIN_SEQ1) != 0;
        let start_in_s2 = (flags & START_WITHIN_SEQ2) != 0;
        let stop_in_s1 = (flags & STOP_WITHIN_SEQ1) != 0;
        let stop_in_s2 = (flags & STOP_WITHIN_SEQ2) != 0;

        if scratch.col.len() <= m {
            scratch.col.resize(
                m + 1,
                DpEntry {
                    cost: 0,
                    matches: 0,
                    origin: 0,
                },
            );
        }
        let col = &mut scratch.col;

        for (i, slot) in col.iter_mut().enumerate().take(m + 1) {
            if start_in_s1 {
                *slot = DpEntry {
                    cost: 0,
                    matches: 0,
                    origin: -(i as i32),
                };
            } else {
                *slot = DpEntry {
                    cost: i as i32,
                    matches: 0,
                    origin: 0,
                };
            }
        }

        let mut last = if start_in_s1 {
            m
        } else {
            (k_max as usize).min(m)
        };

        let mut best: Option<MatchResult> = None;
        let mut consider = |a_stop: usize, r_stop: usize, e: DpEntry| {
            let (a_start, r_start) = if e.origin < 0 {
                ((-e.origin) as usize, 0usize)
            } else {
                (0usize, e.origin as usize)
            };
            let length = a_stop.saturating_sub(a_start);
            if length < self.min_overlap {
                return;
            }
            let eff_len = length.saturating_sub(self.n_prefix[a_stop] - self.n_prefix[a_start]);
            if e.cost < 0 || (e.cost as u32) > self.max_err_by_len[eff_len] {
                return;
            }
            let matches = e.matches as usize;
            let errors = e.cost as usize;
            let abs_r_start = r_start + read_offset;
            let abs_r_stop = r_stop + read_offset;
            let abs_origin = (abs_r_start as i32) - (a_start as i32);
            let better = match best {
                None => true,
                Some(b) => {
                    if matches != b.matches {
                        matches > b.matches
                    } else if errors != b.errors {
                        errors < b.errors
                    } else {
                        let b_origin = (b.r_start as i32) - (b.a_start as i32);
                        if abs_origin != b_origin {
                            abs_origin < b_origin
                        } else {
                            abs_r_stop > b.r_stop
                        }
                    }
                }
            };
            if better {
                let trim_front = match self.kind {
                    SingleKind::Front
                    | SingleKind::NonInternalFront
                    | SingleKind::AnchoredFront => true,
                    SingleKind::Anywhere => abs_r_start == 0,
                    _ => false,
                };
                best = Some(MatchResult {
                    a_start,
                    r_start: abs_r_start,
                    r_stop: abs_r_stop,
                    matches,
                    errors,
                    trim_front,
                });
            }
        };

        for j in 1..=n {
            let r_byte = read[j - 1];
            let mut diag = col[0];

            col[0] = if start_in_s2 {
                DpEntry {
                    cost: 0,
                    matches: 0,
                    origin: j as i32,
                }
            } else {
                DpEntry {
                    cost: j as i32,
                    matches: 0,
                    origin: 0,
                }
            };

            let prev_last = last;
            let cur_last = (prev_last + 1).min(m);

            for i in 1..=cur_last {
                let left = if i <= prev_last {
                    col[i]
                } else {
                    DpEntry {
                        cost: k_max + 2,
                        matches: 0,
                        origin: 0,
                    }
                };
                let up = col[i - 1];

                let next = if self.base_matches(i - 1, r_byte) {
                    DpEntry {
                        cost: diag.cost,
                        matches: diag.matches + 1,
                        origin: diag.origin,
                    }
                } else {
                    let c_diag = diag.cost + 1;
                    let c_up = up.cost + 1;
                    let c_left = left.cost + 1;
                    if c_diag <= c_up && c_diag <= c_left {
                        DpEntry {
                            cost: c_diag,
                            matches: diag.matches,
                            origin: diag.origin,
                        }
                    } else if c_up <= c_left {
                        DpEntry {
                            cost: c_up,
                            matches: up.matches,
                            origin: up.origin,
                        }
                    } else {
                        DpEntry {
                            cost: c_left,
                            matches: left.matches,
                            origin: left.origin,
                        }
                    }
                };
                diag = left;
                col[i] = next;
            }

            let mut new_last = cur_last;
            while new_last > 0 && col[new_last].cost > k_max {
                new_last -= 1;
            }
            last = new_last;

            if stop_in_s2 && cur_last == m {
                consider(m, j, col[m]);
            }

            if !start_in_s2 && last == 0 && col[0].cost > k_max {
                return best;
            }
        }

        if stop_in_s1 {
            let max_row = if stop_in_s2 {
                last.min(m.saturating_sub(1))
            } else {
                last
            };
            for (i, &entry) in col.iter().enumerate().take(max_row + 1).skip(1) {
                consider(i, n, entry);
            }
        } else if !stop_in_s2 && last == m {
            consider(m, n, col[m]);
        }

        best
    }
}

#[derive(Clone, Debug)]
pub enum Adapter {
    Single(Box<SingleAdapter>),
    Linked {
        name: String,
        front: Box<SingleAdapter>,
        back: Box<SingleAdapter>,
        front_required: bool,
        back_required: bool,
    },
}

impl Adapter {
    pub fn name(&self) -> &str {
        match self {
            Adapter::Single(a) => &a.name,
            Adapter::Linked { name, .. } => name,
        }
    }

    pub fn build_list(
        specs: &[RawAdapterSpec],
        error_rate: f64,
        min_overlap: usize,
        indels: bool,
        match_read_wildcards: bool,
        match_adapter_wildcards: bool,
    ) -> Result<Vec<Adapter>, String> {
        let mut out = Vec::new();
        let mut idx = 1usize;

        for raw in specs {
            if let Some(path) = raw.spec.strip_prefix("file:") {
                let text = fs::read_to_string(path)
                    .map_err(|e| format!("failed to read adapter file {}: {}", path, e))?;
                let mut cur_name: Option<String> = None;
                let mut cur_seq = String::new();
                for line in text.lines() {
                    let t = line.trim();
                    if t.is_empty() {
                        continue;
                    }
                    if let Some(h) = t.strip_prefix('>') {
                        if let Some(nm) = cur_name.take() {
                            if !cur_seq.is_empty() {
                                out.push(Self::parse_one(
                                    Some(nm),
                                    raw.kind,
                                    &cur_seq,
                                    error_rate,
                                    min_overlap,
                                    indels,
                                    match_read_wildcards,
                                    match_adapter_wildcards,
                                    &mut idx,
                                )?);
                                cur_seq.clear();
                            }
                        }
                        cur_name = Some(h.split_whitespace().next().unwrap_or("").to_string());
                    } else {
                        cur_seq.push_str(t);
                    }
                }
                if let Some(nm) = cur_name {
                    if !cur_seq.is_empty() {
                        out.push(Self::parse_one(
                            Some(nm),
                            raw.kind,
                            &cur_seq,
                            error_rate,
                            min_overlap,
                            indels,
                            match_read_wildcards,
                            match_adapter_wildcards,
                            &mut idx,
                        )?);
                    }
                }
            } else {
                let (explicit_name, body) = if let Some((nm, rest)) = raw.spec.split_once('=') {
                    (Some(nm.to_string()), rest)
                } else {
                    (None, raw.spec.as_str())
                };
                out.push(Self::parse_one(
                    explicit_name,
                    raw.kind,
                    body,
                    error_rate,
                    min_overlap,
                    indels,
                    match_read_wildcards,
                    match_adapter_wildcards,
                    &mut idx,
                )?);
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn parse_one(
        explicit_name: Option<String>,
        spec_kind: AdapterSpecKind,
        body: &str,
        default_err: f64,
        default_ov: usize,
        default_indels: bool,
        match_read_wildcards: bool,
        match_adapter_wildcards: bool,
        idx: &mut usize,
    ) -> Result<Adapter, String> {
        let mut parts = body.split(';');
        let main_spec = parts.next().unwrap_or("").trim();
        let mut err = default_err;
        let mut ov = default_ov;
        let mut indels = default_indels;
        let mut anywhere_override = false;
        let mut optional_override = false;
        let mut required_override = false;

        for p in parts {
            let p = p.trim();
            if p.is_empty() {
                continue;
            }
            if p == "noindels" {
                indels = false;
            } else if p == "indels" {
                indels = true;
            } else if p == "anywhere" {
                anywhere_override = true;
            } else if p == "optional" {
                optional_override = true;
            } else if p == "required" {
                required_override = true;
            } else if let Some((k, v)) = p.split_once('=') {
                match k.trim() {
                    "e" | "max_error_rate" => {
                        err = v.trim().parse().map_err(|_| format!("invalid adapter e={}", v))?;
                    }
                    "o" | "min_overlap" => {
                        ov = v.trim().parse().map_err(|_| format!("invalid adapter o={}", v))?;
                    }
                    _ => {}
                }
            }
        }

        if let Some((left_raw, right_raw)) = main_spec.split_once("...") {
            let name = explicit_name.unwrap_or_else(|| {
                // Match Cutadapt 3.1 auto-numbering: front (k), back (k+1), linked (k+2)
                let n = (*idx + 2).to_string();
                *idx += 3;
                n
            });
            let left_trimmed = left_raw.trim();
            let right_trimmed = right_raw.trim();
            let (front_kind, front_seq, front_anchored) = parse_front_spec(left_trimmed);
            let (back_kind, back_seq, back_anchored) = parse_back_spec(right_trimmed);

            let front_required = if required_override {
                true
            } else if optional_override {
                false
            } else {
                front_anchored
            };
            let back_required = if required_override {
                true
            } else if optional_override {
                false
            } else {
                back_anchored
            };

            let front = SingleAdapter::new(
                format!("{}_5p", name),
                front_kind,
                front_seq,
                err,
                ov,
                indels,
                match_read_wildcards,
                match_adapter_wildcards,
            )?;
            let back = SingleAdapter::new(
                format!("{}_3p", name),
                back_kind,
                back_seq,
                err,
                ov,
                indels,
                match_read_wildcards,
                match_adapter_wildcards,
            )?;
            return Ok(Adapter::Linked {
                name,
                front: Box::new(front),
                back: Box::new(back),
                front_required,
                back_required,
            });
        }

        let name = explicit_name.unwrap_or_else(|| {
            let n = idx.to_string();
            *idx += 1;
            n
        });

        let eff_kind = if anywhere_override {
            AdapterSpecKind::Anywhere
        } else {
            spec_kind
        };

        let (single_kind, seq_str) = match eff_kind {
            AdapterSpecKind::Back => {
                if main_spec.starts_with('^') && main_spec.ends_with('$') {
                    (SingleKind::AnchoredBoth, &main_spec[1..main_spec.len() - 1])
                } else {
                    let (k, s, _) = parse_back_spec(main_spec);
                    (k, s)
                }
            }
            AdapterSpecKind::Front => {
                if main_spec.starts_with('^') && main_spec.ends_with('$') {
                    (SingleKind::AnchoredBoth, &main_spec[1..main_spec.len() - 1])
                } else {
                    let (k, s, _) = parse_front_spec(main_spec);
                    (k, s)
                }
            }
            AdapterSpecKind::Anywhere => (SingleKind::Anywhere, main_spec),
        };

        Ok(Adapter::Single(Box::new(SingleAdapter::new(
            name,
            single_kind,
            seq_str,
            err,
            ov,
            indels,
            match_read_wildcards,
            match_adapter_wildcards,
        )?)))
    }

    pub fn match_to(&self, read: &[u8], scratch: &mut AlignerScratch) -> Option<AdapterMatch> {
        match self {
            Adapter::Single(a) => a.find_match(read, scratch).map(AdapterMatch::Single),
            Adapter::Linked {
                front,
                back,
                front_required,
                back_required,
                ..
            } => {
                let fm = front.find_match(read, scratch);
                if *front_required && fm.is_none() {
                    return None;
                }
                let rem_offset = fm.map(|m| m.r_stop).unwrap_or(0);
                let rem = &read[rem_offset..];
                let bm = back.find_match(rem, scratch).map(|mut m| {
                    m.r_start += rem_offset;
                    m.r_stop += rem_offset;
                    m
                });
                if *back_required && bm.is_none() {
                    return None;
                }
                if fm.is_none() && bm.is_none() {
                    return None;
                }
                let total_matches =
                    fm.map(|m| m.matches).unwrap_or(0) + bm.map(|m| m.matches).unwrap_or(0);
                let total_errors =
                    fm.map(|m| m.errors).unwrap_or(0) + bm.map(|m| m.errors).unwrap_or(0);
                Some(AdapterMatch::Linked(LinkedMatch {
                    front: fm,
                    back: bm,
                    total_matches,
                    total_errors,
                }))
            }
        }
    }
}

fn parse_front_spec(s: &str) -> (SingleKind, &str, bool) {
    if let Some(rest) = s.strip_prefix('^') {
        (SingleKind::AnchoredFront, rest, true)
    } else if let Some(rest) = s.strip_prefix('X').or_else(|| s.strip_prefix('x')) {
        (SingleKind::NonInternalFront, rest, false)
    } else {
        (SingleKind::Front, s, false)
    }
}

fn parse_back_spec(s: &str) -> (SingleKind, &str, bool) {
    if let Some(rest) = s.strip_suffix('$') {
        (SingleKind::AnchoredBack, rest, true)
    } else if let Some(rest) = s.strip_suffix('X').or_else(|| s.strip_suffix('x')) {
        (SingleKind::NonInternalBack, rest, false)
    } else {
        (SingleKind::Back, s, false)
    }
}

#[derive(Clone, Copy, Debug)]
pub enum AdapterMatch {
    Single(MatchResult),
    Linked(LinkedMatch),
}

impl AdapterMatch {
    #[inline]
    pub fn matches(&self) -> usize {
        match self {
            AdapterMatch::Single(m) => m.matches,
            AdapterMatch::Linked(l) => l.total_matches,
        }
    }

    #[inline]
    pub fn errors(&self) -> usize {
        match self {
            AdapterMatch::Single(m) => m.errors,
            AdapterMatch::Linked(l) => l.total_errors,
        }
    }
}

#[inline]
pub fn find_best_adapter(
    adapters: &[Adapter],
    read: &[u8],
    scratch: &mut AlignerScratch,
) -> Option<(usize, AdapterMatch)> {
    let mut best: Option<(usize, AdapterMatch)> = None;
    for (idx, ad) in adapters.iter().enumerate() {
        if let Some(m) = ad.match_to(read, scratch) {
            let better = match best {
                None => true,
                Some((_, b)) => {
                    m.matches() > b.matches()
                        || (m.matches() == b.matches() && m.errors() < b.errors())
                }
            };
            if better {
                best = Some((idx, m));
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_5p_n_wildcard_effective_length() {
        let mut scratch = AlignerScratch::new();
        let mut read = b"GGGGCAGGAG".to_vec();
        read.extend_from_slice(&[b'A'; 40]);

        // 10-bp suffix GNGGCAGCAG has 1 N + 1 mismatch => eff_len = 9 => floor(9*0.1) = 0 allowed
        let ad_n = SingleAdapter::new(
            "1".into(),
            SingleKind::Front,
            "CCTACGGGNGGCAGCAG",
            0.1,
            3,
            true,
            false,
            true,
        )
        .unwrap();
        assert!(ad_n.find_match(&read, &mut scratch).is_none());

        // Control: replacing N with G gives eff_len = 10 => floor(10*0.1) = 1 error allowed => trims 10
        let ad_g = SingleAdapter::new(
            "1".into(),
            SingleKind::Front,
            "CCTACGGGGGGCAGCAG",
            0.1,
            3,
            true,
            false,
            true,
        )
        .unwrap();
        let m = ad_g.find_match(&read, &mut scratch).expect("expected 10bp control match");
        assert_eq!(m.r_start, 0);
        assert_eq!(m.r_stop, 10);
        assert_eq!(m.errors, 1);
    }

    #[test]
    fn test_3p_n_wildcard_effective_length_indels_and_noindels() {
        let mut scratch = AlignerScratch::new();
        let mut read = vec![b'A'; 40];
        read.extend_from_slice(b"GGGGCAGGAG");

        for indels in [true, false] {
            // 10-bp prefix GNGGCAGCAG has 1 N + 1 mismatch => eff_len = 9 => 0 err allowed => falls back to 3-bp GAG
            let ad_n = SingleAdapter::new(
                "1".into(),
                SingleKind::Back,
                "GNGGCAGCAGTTTTT",
                0.1,
                3,
                indels,
                false,
                true,
            )
            .unwrap();
            let m = ad_n.find_match(&read, &mut scratch).expect("expected 3bp fallback match");
            assert_eq!(m.r_start, 47);
            assert_eq!(m.r_stop, 50);
            assert_eq!(m.errors, 0);

            // Control: 11-bp CGNGGCAGCAG has 1 N => eff_len = 10 => 1 err allowed => trims 11? Wait: read ends with GGGGCAGGAG,
            // so prepend C before GGGGCAGGAG
            let mut read_ctrl = vec![b'A'; 40];
            read_ctrl.extend_from_slice(b"CGGGGCAGGAG");
            let ad_ctrl = SingleAdapter::new(
                "1".into(),
                SingleKind::Back,
                "CGNGGCAGCAGTTTTT",
                0.1,
                3,
                indels,
                false,
                true,
            )
            .unwrap();
            let mc = ad_ctrl
                .find_match(&read_ctrl, &mut scratch)
                .expect("expected 11bp control match");
            assert_eq!(mc.r_start, 40);
            assert_eq!(mc.r_stop, 51);
            assert_eq!(mc.errors, 1);
        }
    }

    #[test]
    fn test_non_n_iupac_wildcards_keep_effective_length() {
        let mut scratch = AlignerScratch::new();
        let mut read = vec![b'A'; 40];
        read.extend_from_slice(b"GAGGCAGGAG");

        // W matches A and IS counted toward effective_length (10 bp => 1 err allowed)
        let ad_w = SingleAdapter::new(
            "1".into(),
            SingleKind::Back,
            "GWGGCAGCAGTTTTT",
            0.1,
            3,
            true,
            false,
            true,
        )
        .unwrap();
        let mw = ad_w.find_match(&read, &mut scratch).expect("expected 10bp W match");
        assert_eq!(mw.r_start, 40);
        assert_eq!(mw.r_stop, 50);
        assert_eq!(mw.errors, 1);
    }

    #[test]
    fn test_all_n_adapter_rejected_with_wildcards() {
        let err = SingleAdapter::new(
            "1".into(),
            SingleKind::Front,
            "NNNN",
            0.1,
            3,
            true,
            false,
            true,
        );
        assert!(err.is_err());
    }
}
