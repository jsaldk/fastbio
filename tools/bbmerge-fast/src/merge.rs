use crate::cli::{Config, QTrimMode};
use crate::fastq::{FastqBatch, RecordSpan};
use crate::simd;
use crate::stats::MergeStats;

/// Precomputed Phred error probabilities 10^(-q/10) for q in 0..=63.
static PROB_ERR: [f64; 64] = {
    // Filled via const-safe lookup below; using exact values computed at runtime via LazyLock/OnceLock
    // or inline function. Actually const table with exact IEEE754 values is zero-overhead!
    [
        1.0,
        0.7943282347242815,
        0.6309573444801932,
        0.5011872336272722,
        0.3981071705534972,
        0.31622776601683794,
        0.251188643150958,
        0.19952623149688797,
        0.15848931924611134,
        0.12589254117941673,
        0.1,
        0.07943282347242814,
        0.06309573444801933,
        0.05011872336272722,
        0.039810717055349734,
        0.03162277660168379,
        0.025118864315095794,
        0.0199526231496888,
        0.015848931924611134,
        0.012589254117941675,
        0.01,
        0.007943282347242814,
        0.00630957344480193,
        0.005011872336272725,
        0.003981071705534973,
        0.0031622776601683794,
        0.0025118864315095794,
        0.001995262314968879,
        0.001584893192461114,
        0.0012589254117941675,
        0.001,
        0.0007943282347242813,
        0.000630957344480193,
        0.0005011872336272725,
        0.0003981071705534973,
        0.00031622776601683794,
        0.0002511886431509582,
        0.0001995262314968879,
        0.00015848931924611142,
        #[allow(clippy::excessive_precision)]
        0.00012589254117941661,
        0.0001,
        0.00007943282347242822,
        0.00006309573444801929,
        0.00005011872336272725,
        0.00003981071705534969,
        0.000031622776601683795,
        0.000025118864315095822,
        0.000019952623149688786,
        0.00001584893192461114,
        0.000012589254117941662,
        0.00001,
        0.000007943282347242822,
        0.000006309573444801929,
        0.000005011872336272715,
        0.000003981071705534969,
        0.000003162277660168379,
        0.0000025118864315095823,
        0.0000019952623149688787,
        0.000001584893192461114,
        0.0000012589254117941661,
        0.000001,
        0.0000007943282347242822,
        0.0000006309573444801929,
        0.0000005011872336272714,
    ]
};

#[inline]
fn prob_err(q: u8) -> f64 {
    PROB_ERR[(q as usize).min(63)]
}

#[derive(Default)]
pub struct MergeScratch {
    s1: Vec<u8>,
    q1: Vec<u8>,
    s2_rc: Vec<u8>,
    q2_rev: Vec<u8>,
    out_seq: Vec<u8>,
    out_qual: Vec<u8>,
}

#[derive(Default)]
pub struct BatchOutput {
    pub merged_buf: Vec<u8>,
    pub unmerged1_buf: Vec<u8>,
    pub unmerged2_buf: Vec<u8>,
    pub stats: MergeStats,
}

impl BatchOutput {
    pub fn clear(&mut self) {
        self.merged_buf.clear();
        self.unmerged1_buf.clear();
        self.unmerged2_buf.clear();
        self.stats = MergeStats::default();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Merged(i32),
    Ambiguous,
    NoSolution,
    TooShort,
}

/// Standard Mott quality trimming on numeric Phred array `q[0..len]`.
/// Returns `(left_start, right_end)` slice indices to keep.
fn mott_trim_bounds(q: &[u8], mode: QTrimMode, trimq: f32) -> (usize, usize) {
    let n = q.len();
    if n == 0 || mode == QTrimMode::None {
        return (0, n);
    }
    let thresh_u8 = (trimq.floor().clamp(0.0, 59.0) as u8) + 1;
    if !simd::has_low_qual(q, thresh_u8) {
        return (0, n);
    }
    let trim_prob = 10.0_f64.powf(-(trimq as f64) / 10.0);

    let mut left = 0usize;
    let mut right = n;

    if mode == QTrimMode::Left || mode == QTrimMode::Both {
        let mut s = 0.0_f64;
        let mut cut = 0usize;
        for (i, &qv) in q.iter().enumerate() {
            s += trim_prob - prob_err(qv);
            if s <= 0.0 {
                s = 0.0;
                cut = i + 1;
            }
        }
        left = cut;
    }

    if mode == QTrimMode::Right || mode == QTrimMode::Both {
        let mut s = 0.0_f64;
        let mut cut = n;
        for i in (left..n).rev() {
            s += trim_prob - prob_err(q[i]);
            if s <= 0.0 {
                s = 0.0;
                cut = i;
            }
        }
        right = cut;
    }

    if left >= right {
        (0, 0)
    } else {
        (left, right)
    }
}

/// Check average quality (via mean error probability, matching BBTools `maq`).
#[inline]
fn passes_maq(q: &[u8], maq_err_limit: f64) -> bool {
    if q.is_empty() {
        return false;
    }
    let mut sum = 0.0_f64;
    for &qv in q {
        sum += prob_err(qv);
    }
    (sum / (q.len() as f64)) <= maq_err_limit
}

const BASE_CODE_LUT: [u8; 256] = {
    let mut lut = [4u8; 256];
    lut[b'A' as usize] = 0;
    lut[b'C' as usize] = 1;
    lut[b'G' as usize] = 2;
    lut[b'T' as usize] = 3;
    lut
};

/// Fast dinucleotide/trinucleotide complexity score (0..=100) for overlap entropy check.
/// Rejects homopolymers and 2-bp tandem repeats (e.g. ACACAC...) while passing normal DNA.
fn overlap_entropy_score(seq: &[u8]) -> i32 {
    let n = seq.len();
    if n < 4 {
        return 100;
    }
    let mut di_mask: u16 = 0;
    let mut tri_mask: u64 = 0;
    let mut valid_di = 0i32;

    let mut a = BASE_CODE_LUT[seq[0] as usize];
    let mut b = BASE_CODE_LUT[seq[1] as usize];
    for &raw_c in &seq[2..] {
        let c = BASE_CODE_LUT[raw_c as usize];
        if a < 4 && b < 4 {
            valid_di += 1;
            let di = ((a << 2) | b) as usize;
            di_mask |= 1u16 << di;
            if c < 4 {
                let tri = (di << 2) | (c as usize);
                tri_mask |= 1u64 << tri;
            }
        }
        a = b;
        b = c;
    }
    if a < 4 && b < 4 {
        valid_di += 1;
        let di = ((a << 2) | b) as usize;
        di_mask |= 1u16 << di;
    }
    if valid_di == 0 {
        return 0;
    }
    let di_cnt = di_mask.count_ones() as i32;
    let tri_cnt = tri_mask.count_ones() as i32;
    let max_di = valid_di.min(16);
    let max_tri = (n as i32 - 2).clamp(1, 64);
    let di_pct = (di_cnt * 100) / max_di;
    let tri_pct = (tri_cnt * 100) / max_tri;
    // Dinucleotide repeat ACACAC has only 2/16 dinucleotides (12%) and 2/64 trinucleotides (3%)
    di_pct.min(tri_pct).max(di_pct * 2 / 3)
}

/// Evaluate expected mismatch count and log-binomial p-value on candidate overlap.
#[allow(clippy::too_many_arguments)]
fn check_efilter_pfilter(
    s1: &[u8],
    q1: &[u8],
    s2_rc: &[u8],
    q2_rev: &[u8],
    insert: i32,
    efilter: f32,
    efilter_offset: f32,
    pfilter: f32,
    ratio_mode: bool,
) -> bool {
    let l1 = s1.len() as i32;
    let l2 = s2_rc.len() as i32;
    let frag_start = if insert > l2 { insert - l2 } else { 0 };
    let frag_end = if insert < l1 { insert } else { l1 };
    let offset2 = l2 - insert;

    let mut bad = 0i32;
    let mut good = 0i32;
    let mut expected = 0.0_f64;

    for p in frag_start..frag_end {
        let idx1 = p as usize;
        let idx2 = (p + offset2) as usize;
        let b1 = s1[idx1];
        let b2 = s2_rc[idx2];

        if b1 == b'N' && b2 == b'N' {
            continue;
        }
        if b1 == b'N' || b2 == b'N' {
            if ratio_mode {
                // In ratiomode, N vs ACGT is treated conservatively as mismatch/ambiguous
                return false;
            }
            continue;
        }

        let p1 = prob_err(q1[idx1]);
        let p2 = prob_err(q2_rev[idx2]);
        let pm = p1 + p2 - p1 * p2;
        expected += pm;
        if b1 == b2 {
            good += 1;
        } else {
            bad += 1;
        }
    }

    if bad == 0 {
        return true;
    }

    if efilter > 0.0 {
        let allowed = (efilter as f64) * (expected + efilter_offset as f64);
        if (bad as f64) > allowed {
            return false;
        }
    }

    if pfilter > 0.0 && good + bad > 0 {
        // Approximate Poisson upper tail P(X >= bad | lambda = expected) when bad > expected
        let lam = expected.max(1e-9);
        if (bad as f64) > lam + 1.0 {
            // Compute log P(X = bad) via Stirling/exact loop
            let mut log_fact = 0.0_f64;
            for k in 2..=bad {
                log_fact += (k as f64).ln();
            }
            let log_p = (bad as f64) * lam.ln() - lam - log_fact;
            let p_approx = log_p.exp();
            if p_approx < (pfilter as f64) {
                return false;
            }
        }
    }

    true
}

/// Check if read-through tail matches optional provided adapter prefix (allowing 1 mismatch in first 12bp).
fn adapter_prefix_matches(tail: &[u8], adapter: &[u8]) -> bool {
    let cmp_len = tail.len().min(adapter.len()).min(16);
    if cmp_len < 6 {
        return false;
    }
    let mut mm = 0usize;
    for i in 0..cmp_len {
        if tail[i] != adapter[i] && tail[i] != b'N' {
            mm += 1;
            if mm > 1 {
                return false;
            }
        }
    }
    true
}

fn decide_merge(
    s1: &[u8],
    q1: &[u8],
    s2_rc: &[u8],
    q2_rev: &[u8],
    raw_r2_seq: &[u8],
    know_no_n: bool,
    cfg: &Config,
) -> Outcome {
    let l1 = s1.len() as i32;
    let l2 = s2_rc.len() as i32;
    if l1 < cfg.min_overlap0 || l2 < cfg.min_overlap0 {
        return Outcome::TooShort;
    }

    let min_ins0 = cfg.min_insert0.max(cfg.min_overlap0);
    let max_ins = l1 + l2 - cfg.min_overlap0;
    if max_ins < min_ins0 {
        return Outcome::NoSolution;
    }

    let bad_weight: f32 = 0.95;

    if cfg.ratio_mode {
        let res = simd::scan_overlaps_ratio(
            s1,
            s2_rc,
            min_ins0,
            max_ins,
            cfg.min_overlap0,
            cfg.max_ratio,
            cfg.ratio_margin,
            cfg.ratio_offset,
            bad_weight,
            know_no_n,
        );

        if res.best_insert >= 0 {
            let best_ov = res.best_good + res.best_bad;
            if res.best_ratio <= cfg.max_ratio {
                // Check margin against second-best alignment
                let margin_ok = if res.second_insert >= 0 {
                    res.second_ratio >= (res.best_ratio * cfg.ratio_margin).max(cfg.min_second_ratio)
                } else {
                    true
                };
                if !margin_ok {
                    return Outcome::Ambiguous;
                }
                if best_ov < cfg.min_overlap && !(res.best_bad == 0 && best_ov >= cfg.min_overlap0)
                {
                    // Short overlap: check if adapter1/adapter2 confirms read-through
                    let ada_ok = confirm_adapter(s1, raw_r2_seq, res.best_insert, cfg);
                    if !ada_ok {
                        return Outcome::TooShort;
                    }
                }
                if res.best_insert < cfg.min_insert {
                    let ada_ok = confirm_adapter(s1, raw_r2_seq, res.best_insert, cfg);
                    if !ada_ok {
                        return Outcome::TooShort;
                    }
                }
                if cfg.entropy_enabled {
                    let frag_start = if res.best_insert > l2 {
                        (res.best_insert - l2) as usize
                    } else {
                        0
                    };
                    let frag_end = (res.best_insert.min(l1)) as usize;
                    if overlap_entropy_score(&s1[frag_start..frag_end]) < cfg.min_entropy {
                        return Outcome::Ambiguous;
                    }
                }
                if res.best_bad > 0
                    && !check_efilter_pfilter(
                        s1,
                        q1,
                        s2_rc,
                        q2_rev,
                        res.best_insert,
                        cfg.efilter,
                        cfg.efilter_offset,
                        cfg.pfilter,
                        true,
                    )
                {
                    return Outcome::Ambiguous;
                }
                if !cfg.require_both {
                    return Outcome::Merged(res.best_insert);
                }
            } else if cfg.require_both {
                return Outcome::Ambiguous;
            }
        } else if cfg.require_both {
            return Outcome::NoSolution;
        }
        if !cfg.flat_mode {
            return if res.best_insert >= 0 {
                Outcome::Ambiguous
            } else {
                Outcome::NoSolution
            };
        }
    }

    if cfg.flat_mode {
        // Quality-aware flatmode scan: ignore positions where min(q1, q2) < min_q
        let min_q = cfg.min_q;
        let has_lo_q = simd::has_low_qual(q1, min_q) || simd::has_low_qual(q2_rev, min_q);
        let res = if !has_lo_q {
            simd::scan_overlaps_flat(
                s1,
                s2_rc,
                min_ins0,
                max_ins,
                cfg.min_overlap0,
                cfg.max_mismatches,
                know_no_n,
            )
        } else {
            scan_overlaps_flat_qaware(
                s1,
                q1,
                s2_rc,
                q2_rev,
                min_ins0,
                max_ins,
                cfg.min_overlap0,
                cfg.max_mismatches,
                min_q,
            )
        };
        if res.best_insert < 0 || res.best_bad > cfg.max_mismatches {
            return Outcome::NoSolution;
        }
        let eff_second = if res.second_insert >= 0 {
            res.second_bad
        } else {
            cfg.max_mismatches
        };
        if eff_second - res.best_bad < cfg.margin {
            return Outcome::Ambiguous;
        }
        let best_ov = res.best_good + res.best_bad;
        if best_ov < cfg.min_overlap {
            return Outcome::TooShort;
        }
        if res.best_insert < cfg.min_insert {
            return Outcome::TooShort;
        }
        if cfg.entropy_enabled {
            let frag_start = if res.best_insert > l2 {
                (res.best_insert - l2) as usize
            } else {
                0
            };
            let frag_end = (res.best_insert.min(l1)) as usize;
            if overlap_entropy_score(&s1[frag_start..frag_end]) < cfg.min_entropy {
                return Outcome::Ambiguous;
            }
        }
        if res.best_bad > 0
            && !check_efilter_pfilter(
                s1,
                q1,
                s2_rc,
                q2_rev,
                res.best_insert,
                cfg.efilter,
                cfg.efilter_offset,
                cfg.pfilter,
                false,
            )
        {
            return Outcome::Ambiguous;
        }
        return Outcome::Merged(res.best_insert);
    }

    Outcome::NoSolution
}

#[allow(clippy::too_many_arguments)]
fn scan_overlaps_flat_qaware(
    s1: &[u8],
    q1: &[u8],
    s2_rc: &[u8],
    q2_rev: &[u8],
    min_insert: i32,
    max_insert: i32,
    min_overlap0: i32,
    max_bad_cap: i32,
    min_q: u8,
) -> simd::BbmergeOverlapResult {
    let l1 = s1.len() as i32;
    let l2 = s2_rc.len() as i32;
    let mut best_bad = max_bad_cap + 1;
    let mut second_bad = max_bad_cap + 1;
    let mut best_insert = -1i32;
    let mut second_insert = -1i32;
    let mut best_good = 0i32;
    let mut second_good = 0i32;

    for ins in (min_insert..=max_insert).rev() {
        let frag_start = if ins > l2 { ins - l2 } else { 0 };
        let frag_end = if ins < l1 { ins } else { l1 };
        let ov = frag_end - frag_start;
        if ov < min_overlap0 {
            continue;
        }
        let off2 = l2 - ins;
        let limit = second_bad.min(max_bad_cap);
        let mut bad = 0i32;
        let mut good = 0i32;
        let mut aborted = false;

        for p in frag_start..frag_end {
            let i1 = p as usize;
            let i2 = (p + off2) as usize;
            let b1 = s1[i1];
            let b2 = s2_rc[i2];
            if b1 == b'N' || b2 == b'N' || q1[i1] < min_q || q2_rev[i2] < min_q {
                continue;
            }
            if b1 == b2 {
                good += 1;
            } else {
                bad += 1;
                if bad > limit {
                    aborted = true;
                    break;
                }
            }
        }
        if aborted || good + bad < min_overlap0 {
            continue;
        }
        if bad < best_bad || (bad == best_bad && good > best_good) {
            second_bad = best_bad;
            second_good = best_good;
            second_insert = best_insert;
            best_bad = bad;
            best_good = good;
            best_insert = ins;
        } else if bad < second_bad || (bad == second_bad && good > second_good) {
            second_bad = bad;
            second_good = good;
            second_insert = ins;
        }
    }

    simd::BbmergeOverlapResult {
        best_insert,
        best_bad,
        best_good,
        best_n: 0,
        best_ratio: if best_insert >= 0 && best_good + best_bad > 0 {
            best_bad as f32 / (best_good + best_bad) as f32
        } else {
            1e9
        },
        second_ratio: if second_insert >= 0 && second_good + second_bad > 0 {
            second_bad as f32 / (second_good + second_bad) as f32
        } else {
            1e9
        },
        second_bad,
        second_good,
        second_insert,
    }
}

fn confirm_adapter(s1: &[u8], raw_r2_seq: &[u8], insert: i32, cfg: &Config) -> bool {
    let ins = insert as usize;
    let a1_ok = match cfg.adapter1.as_deref() {
        Some(a1) if ins < s1.len() => adapter_prefix_matches(&s1[ins..], a1),
        _ => false,
    };
    let a2_ok = match cfg.adapter2.as_deref() {
        Some(a2) if ins < raw_r2_seq.len() => adapter_prefix_matches(&raw_r2_seq[ins..], a2),
        _ => false,
    };
    a1_ok || a2_ok
}

#[inline]
fn write_unmerged(
    out: &mut BatchOutput,
    batch: &FastqBatch,
    sp1: &RecordSpan,
    sp2: &RecordSpan,
    cfg: &Config,
) {
    if cfg.interleaved_outu {
        out.unmerged1_buf
            .extend_from_slice(&batch.r1_buf[sp1.raw_start as usize..sp1.raw_end as usize]);
        out.unmerged1_buf
            .extend_from_slice(&batch.r2_buf[sp2.raw_start as usize..sp2.raw_end as usize]);
    } else {
        if cfg.outu1.is_some() {
            out.unmerged1_buf
                .extend_from_slice(&batch.r1_buf[sp1.raw_start as usize..sp1.raw_end as usize]);
        }
        if cfg.outu2.is_some() {
            out.unmerged2_buf
                .extend_from_slice(&batch.r2_buf[sp2.raw_start as usize..sp2.raw_end as usize]);
        }
    }
}

pub fn process_batch(
    batch: &FastqBatch,
    cfg: &Config,
    scratch: &mut MergeScratch,
    out: &mut BatchOutput,
) {
    out.clear();
    let n = batch.len();
    let need_out = cfg.out.is_some();
    let need_outu = cfg.outu1.is_some() || cfg.outu2.is_some();
    let need_ada = cfg.outadapter.is_some();
    let maq_enabled = cfg.maq > 0.0;
    let maq_err_limit = if maq_enabled {
        10.0_f64.powf(-(cfg.maq as f64) / 10.0)
    } else {
        1.0
    };

    if need_out {
        out.merged_buf.reserve(batch.r1_buf.len());
    }

    for idx in 0..n {
        out.stats.pairs += 1;
        let sp1 = batch.r1_spans[idx];
        let sp2 = batch.r2_spans[idx];

        let raw_s1 = &batch.r1_buf[sp1.seq_start as usize..sp1.seq_end as usize];
        let raw_q1 = &batch.r1_buf[sp1.qual_start as usize..sp1.qual_end as usize];
        let raw_s2 = &batch.r2_buf[sp2.seq_start as usize..sp2.seq_end as usize];
        let raw_q2 = &batch.r2_buf[sp2.qual_start as usize..sp2.qual_end as usize];

        let l1 = raw_s1.len();
        let l2 = raw_s2.len();

        if scratch.s1.len() < l1 {
            scratch.s1.resize(l1, 0);
            scratch.q1.resize(l1, 0);
        }
        if scratch.s2_rc.len() < l2 {
            scratch.s2_rc.resize(l2, 0);
            scratch.q2_rev.resize(l2, 0);
        }

        let n1 = simd::sanitize_r1(raw_s1, raw_q1, &mut scratch.s1[..l1], &mut scratch.q1[..l1]);
        let n2 = simd::revcomp_sanitize_r2(
            raw_s2,
            raw_q2,
            &mut scratch.s2_rc[..l2],
            &mut scratch.q2_rev[..l2],
        );
        let know_no_n = !(n1 || n2);

        // Optional Mott quality trimming on working copy (R2 is reversed in s2_rc, so right-trim on R2 = left-trim on s2_rc!)
        let (r1_lo, r1_hi) = mott_trim_bounds(&scratch.q1[..l1], cfg.qtrim, cfg.trimq);
        let r2_mode = match cfg.qtrim {
            QTrimMode::None => QTrimMode::None,
            QTrimMode::Right => QTrimMode::Left,
            QTrimMode::Left => QTrimMode::Right,
            QTrimMode::Both => QTrimMode::Both,
        };
        let (r2_lo, r2_hi) = mott_trim_bounds(&scratch.q2_rev[..l2], r2_mode, cfg.trimq);

        let w_s1 = &scratch.s1[r1_lo..r1_hi];
        let w_q1 = &scratch.q1[r1_lo..r1_hi];
        let w_s2_rc = &scratch.s2_rc[r2_lo..r2_hi];
        let w_q2_rev = &scratch.q2_rev[r2_lo..r2_hi];

        if maq_enabled
            && (!passes_maq(w_q1, maq_err_limit) || !passes_maq(w_q2_rev, maq_err_limit))
        {
            out.stats.no_solution += 1;
            if need_outu {
                write_unmerged(out, batch, &sp1, &sp2, cfg);
            }
            continue;
        }

        let outcome = decide_merge(w_s1, w_q1, w_s2_rc, w_q2_rev, raw_s2, know_no_n, cfg);
        match outcome {
            Outcome::Merged(ins) => {
                let ins_usize = ins as usize;
                out.stats.joined += 1;
                out.stats.record_insert(ins_usize);
                if need_ada {
                    if ins_usize < w_s1.len() {
                        MergeStats::record_adapter(&mut out.stats.adapter1_counts, &w_s1[ins_usize..]);
                    }
                    // For R2 adapter: when insert < len(w_s2_rc), adapter is the 3' tail of R2 (forward)
                    // which corresponds to raw_s2 trimmed positions [ins_usize ..]
                    let r2_trim_left_orig = l2 - r2_hi;
                    let r2_trim_right_orig = l2 - r2_lo;
                    let r2_work_len = r2_trim_right_orig.saturating_sub(r2_trim_left_orig);
                    if ins_usize < r2_work_len {
                        let start = r2_trim_left_orig + ins_usize;
                        let end = r2_trim_right_orig;
                        if start < end && end <= raw_s2.len() {
                            MergeStats::record_adapter(
                                &mut out.stats.adapter2_counts,
                                &raw_s2[start..end],
                            );
                        }
                    }
                }
                if need_out {
                    if scratch.out_seq.len() < ins_usize {
                        scratch.out_seq.resize(ins_usize, 0);
                        scratch.out_qual.resize(ins_usize, 0);
                    }
                    simd::consensus_merge(
                        w_s1,
                        w_q1,
                        w_s2_rc,
                        w_q2_rev,
                        ins,
                        cfg.max_q,
                        &mut scratch.out_seq[..ins_usize],
                        &mut scratch.out_qual[..ins_usize],
                    );

                    out.merged_buf.push(b'@');
                    out.merged_buf.extend_from_slice(
                        &batch.r1_buf[sp1.hdr_start as usize..sp1.hdr_end as usize],
                    );
                    out.merged_buf.push(b'\n');
                    out.merged_buf.extend_from_slice(&scratch.out_seq[..ins_usize]);
                    out.merged_buf.extend_from_slice(b"\n+\n");
                    out.merged_buf.extend_from_slice(&scratch.out_qual[..ins_usize]);
                    out.merged_buf.push(b'\n');
                }
            }
            Outcome::Ambiguous => {
                out.stats.ambiguous += 1;
                if need_outu {
                    write_unmerged(out, batch, &sp1, &sp2, cfg);
                }
            }
            Outcome::NoSolution => {
                out.stats.no_solution += 1;
                if need_outu {
                    write_unmerged(out, batch, &sp1, &sp2, cfg);
                }
            }
            Outcome::TooShort => {
                out.stats.too_short += 1;
                if need_outu {
                    write_unmerged(out, batch, &sp1, &sp2, cfg);
                }
            }
        }
    }
}
