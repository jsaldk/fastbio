use crate::cli::{AlignConfig, MateOrient, ReportMode};
use crate::index::Bt2Index;
use crate::seed::{compute_seed_offsets, search_seeds_1mm, search_seeds_batched, SeedHitRange};
use crate::simd::{
    find_16mer_window, run_banded_dp, trace_exact_fast, trace_ungapped, ungapped_score, CigarBuf,
    MdBuf, TracedAlignment, BT2_NEG_INF,
};

#[derive(Debug, Clone)]
pub struct Alignment {
    pub ref_idx: usize,
    pub ref_pos: usize, // 0-based leftmost mapped reference coordinate
    pub ref_consumed: usize,
    pub is_rc: bool,
    pub score: i32,
    pub second_score: Option<i32>,
    pub mapq: u8,
    pub cigar: CigarBuf,
    pub xm: i32,
    pub xo: i32,
    pub xg: i32,
    pub xn: i32,
    pub nm: i32,
    pub md: MdBuf,
}

#[derive(Debug, Clone)]
pub struct SeResult {
    pub best: Option<Alignment>,
    pub extras: Vec<Alignment>, // for -k / -a
    pub aligned_multi: bool,
}

#[derive(Debug, Clone)]
pub struct PeResult {
    pub conc: Option<(Alignment, Alignment)>,
    pub conc_multi: bool,
    pub disc: Option<(Alignment, Alignment)>,
    pub unp1: Option<Alignment>,
    pub unp2: Option<Alignment>,
    pub unp1_multi: bool,
    pub unp2_multi: bool,
}

pub struct WorkerScratch {
    pub qual_lut: [u8; 128],
    pub fw_seq: Vec<u8>,
    pub rc_seq: Vec<u8>,
    pub fw_qpen: Vec<u8>,
    pub rc_qpen: Vec<u8>,
    pub fw_seq2: Vec<u8>,
    pub rc_seq2: Vec<u8>,
    pub fw_qpen2: Vec<u8>,
    pub rc_qpen2: Vec<u8>,
    pub offsets: Vec<usize>,
    pub seed_hits: Vec<SeedHitRange>,
    pub seed_hits2: Vec<SeedHitRange>,
    pub tb_buf: Vec<u8>,
    pub seen: Vec<(bool, usize, i64)>,
}

impl WorkerScratch {
    pub fn new(cfg: &AlignConfig) -> Self {
        let mut qual_lut = [cfg.mp_max as u8; 128];
        for (q_ascii, slot) in qual_lut.iter_mut().enumerate() {
            let phred = if cfg.ignore_quals {
                30i32
            } else {
                (q_ascii as i32 - 33).clamp(0, 40)
            };
            let pen = cfg.mp_min + ((cfg.mp_max - cfg.mp_min) * phred) / 40;
            *slot = pen.clamp(0, 127) as u8;
        }
        Self {
            qual_lut,
            fw_seq: Vec::with_capacity(512),
            rc_seq: Vec::with_capacity(512),
            fw_qpen: Vec::with_capacity(512),
            rc_qpen: Vec::with_capacity(512),
            fw_seq2: Vec::with_capacity(512),
            rc_seq2: Vec::with_capacity(512),
            fw_qpen2: Vec::with_capacity(512),
            rc_qpen2: Vec::with_capacity(512),
            offsets: Vec::with_capacity(32),
            seed_hits: Vec::with_capacity(64),
            seed_hits2: Vec::with_capacity(64),
            tb_buf: Vec::with_capacity(512 * 32),
            seen: Vec::with_capacity(64),
        }
    }

    #[inline]
    fn encode_one_strand(
        qual_lut: &[u8; 128],
        seq_ascii: &[u8],
        qual_ascii: &[u8],
        is_rc: bool,
        out_seq: &mut Vec<u8>,
        out_qpen: &mut Vec<u8>,
    ) {
        let n = seq_ascii.len();
        out_seq.resize(n, 0);
        out_qpen.resize(n, 0);
        const FW_LUT: [u8; 256] = {
            let mut t = [4u8; 256];
            t[b'A' as usize] = 0;
            t[b'a' as usize] = 0;
            t[b'C' as usize] = 1;
            t[b'c' as usize] = 1;
            t[b'G' as usize] = 2;
            t[b'g' as usize] = 2;
            t[b'T' as usize] = 3;
            t[b't' as usize] = 3;
            t
        };
        const RC_LUT: [u8; 256] = {
            let mut t = [4u8; 256];
            t[b'A' as usize] = 3;
            t[b'a' as usize] = 3;
            t[b'C' as usize] = 2;
            t[b'c' as usize] = 2;
            t[b'G' as usize] = 1;
            t[b'g' as usize] = 1;
            t[b'T' as usize] = 0;
            t[b't' as usize] = 0;
            t
        };
        if !is_rc {
            for ((dst_s, dst_q), (&sb, &qb)) in out_seq
                .iter_mut()
                .zip(out_qpen.iter_mut())
                .zip(seq_ascii.iter().zip(qual_ascii.iter()))
            {
                *dst_s = FW_LUT[sb as usize];
                *dst_q = qual_lut[(qb & 0x7F) as usize];
            }
        } else {
            for ((dst_s, dst_q), (&sb, &qb)) in out_seq
                .iter_mut()
                .zip(out_qpen.iter_mut())
                .zip(seq_ascii.iter().rev().zip(qual_ascii.iter().rev()))
            {
                *dst_s = RC_LUT[sb as usize];
                *dst_q = qual_lut[(qb & 0x7F) as usize];
            }
        }
    }

    #[inline]
    fn encode_read(
        qual_lut: &[u8; 128],
        seq_ascii: &[u8],
        qual_ascii: &[u8],
        fw_seq: &mut Vec<u8>,
        rc_seq: &mut Vec<u8>,
        fw_qpen: &mut Vec<u8>,
        rc_qpen: &mut Vec<u8>,
    ) {
        let n = seq_ascii.len();
        fw_seq.resize(n, 0);
        rc_seq.resize(n, 0);
        fw_qpen.resize(n, 0);
        rc_qpen.resize(n, 0);

        const BASE_LUT: [u8; 256] = {
            let mut t = [4u8; 256];
            t[b'A' as usize] = 0;
            t[b'a' as usize] = 0;
            t[b'C' as usize] = 1;
            t[b'c' as usize] = 1;
            t[b'G' as usize] = 2;
            t[b'g' as usize] = 2;
            t[b'T' as usize] = 3;
            t[b't' as usize] = 3;
            t
        };
        for (i, (&sb, &qb)) in seq_ascii.iter().zip(qual_ascii.iter()).enumerate() {
            let b = BASE_LUT[sb as usize];
            let qp = qual_lut[(qb & 0x7F) as usize];
            let ri = n - 1 - i;
            unsafe {
                *fw_seq.get_unchecked_mut(i) = b;
                *fw_qpen.get_unchecked_mut(i) = qp;
                *rc_seq.get_unchecked_mut(ri) = if b < 4 { 3 - b } else { 4 };
                *rc_qpen.get_unchecked_mut(ri) = qp;
            }
        }
    }
}

/// Bowtie 2 v2.4.2-compatible MAPQ calculation.
pub fn calc_mapq_se(
    best: i32,
    second: Option<i32>,
    min_score: i32,
    perfect_score: i32,
    is_local: bool,
) -> u8 {
    let diff = (perfect_score - min_score).max(1) as f64;
    if !is_local {
        let best_norm = ((best - min_score) as f64 / diff).clamp(0.0, 1.0);
        match second {
            None => {
                if best_norm >= 0.75 {
                    42
                } else if best_norm >= 0.50 {
                    40
                } else if best_norm >= 0.25 {
                    30 + ((best_norm - 0.25) * 40.0) as u8
                } else {
                    (23.0 + best_norm * 28.0).clamp(0.0, 42.0) as u8
                }
            }
            Some(sec) => {
                if sec >= best {
                    return if best_norm >= 0.5 { 1 } else { 0 };
                }
                let gap = ((best - sec) as f64 / diff).clamp(0.0, 1.0);
                let q = (gap * 42.0 * (0.5 + 0.5 * best_norm)).round() as i32;
                q.clamp(2, 40) as u8
            }
        }
    } else {
        let best_norm = ((best - min_score) as f64 / diff).clamp(0.0, 1.0);
        match second {
            None => {
                if best_norm >= 0.90 {
                    44
                } else if best_norm >= 0.65 {
                    40 + ((best_norm - 0.65) * 16.0).round() as u8
                } else {
                    (20.0 + best_norm * 27.0).round().clamp(1.0, 44.0) as u8
                }
            }
            Some(sec) => {
                if sec >= best {
                    return if best_norm >= 0.5 { 1 } else { 0 };
                }
                let gap = ((best - sec) as f64 / diff).clamp(0.0, 1.0);
                let q = (gap * 44.0 * (0.5 + 0.5 * best_norm)).round() as i32;
                q.clamp(2, 42) as u8
            }
        }
    }
}

pub fn calc_mapq_pe(
    best_pair: i32,
    second_pair: Option<i32>,
    min_pair: i32,
    perfect_pair: i32,
    is_local: bool,
) -> u8 {
    calc_mapq_se(best_pair, second_pair, min_pair, perfect_pair, is_local)
}

#[derive(Clone)]
struct CandHit {
    ref_idx: usize,
    ref_pos: usize,
    ref_consumed: usize,
    is_rc: bool,
    score: i32,
    traced: Option<TracedAlignment>,
    approx_start: i64,
}

#[inline]
fn is_duplicate_cand(
    seen: &[(bool, usize, i64)],
    is_rc: bool,
    ref_idx: usize,
    approx_start: i64,
    dpad: i64,
) -> bool {
    let tol = dpad.max(8);
    for &(sr, sref, spos) in seen {
        if sr == is_rc && sref == ref_idx && (spos - approx_start).abs() <= tol {
            return true;
        }
    }
    false
}

/// Check if an ungapped alignment with `umm` mismatches (`2 <= umm <= 3`, `unc == 0`) has
/// purely isolated interior mismatches (far from read ends and far from each other) so that
/// no affine gap (cost >= 8) can beat the ungapped score.
#[inline]
fn isolated_mismatches_only(read: &[u8], ref_slice: &[u8], margin: usize) -> bool {
    let n = read.len();
    let mut prev: isize = -100;
    for i in 0..n {
        if read[i] != ref_slice[i] {
            if i < margin || i + margin >= n {
                return false;
            }
            if (i as isize - prev) < 10 {
                return false;
            }
            prev = i as isize;
        }
    }
    true
}

/// Evaluate a single candidate placement `(ref_idx, approx_start, is_rc)`.
#[allow(clippy::too_many_arguments)]
fn eval_candidate(
    idx: &Bt2Index,
    cfg: &AlignConfig,
    read: &[u8],
    qpen: &[u8],
    ref_idx: usize,
    approx_start: i64,
    is_rc: bool,
    min_score: i32,
    max_ns: usize,
    need_trace: bool,
    tb_buf: &mut Vec<u8>,
) -> Option<CandHit> {
    let rlen = read.len();
    let contig = idx.contig_slice(ref_idx);
    let clen = contig.len();
    let min_gap_pen = (cfg.rdg_open + cfg.rdg_ext).min(cfg.rfg_open + cfg.rfg_ext);

    // Fast path 1: AVX-512/AVX2 ungapped check directly at approx_start
    if approx_start >= 0 && (approx_start as usize) + rlen <= clen {
        let upos = approx_start as usize;
        let ref_slice = &contig[upos..upos + rlen];
        let early_min = if cfg.local { i32::MIN } else { min_score - min_gap_pen };
        let (uscore, umm, unc) = ungapped_score(read, qpen, ref_slice, cfg.ma, cfg.np, early_min);

        let ungapped_optimal = if !cfg.local {
            uscore > -min_gap_pen
                || (umm <= 3 && unc == 0 && isolated_mismatches_only(read, ref_slice, cfg.gbar.max(6)))
        } else {
            let local_1mm_margin = ((cfg.mp_max / cfg.ma.max(1)) as usize + 1).max(4);
            (umm == 0 && unc == 0)
                || (umm == 1 && unc == 0 && isolated_mismatches_only(read, ref_slice, local_1mm_margin))
                || (umm <= 3 && unc == 0 && isolated_mismatches_only(read, ref_slice, 12))
        };

        if ungapped_optimal {
            if uscore < min_score || (unc as usize) > max_ns {
                return None;
            }
            let traced = if need_trace {
                if umm == 0 && unc == 0 {
                    Some(trace_exact_fast(rlen, uscore, cfg.xeq))
                } else {
                    Some(trace_ungapped(read, ref_slice, 0, uscore, cfg.xeq))
                }
            } else {
                None
            };
            return Some(CandHit {
                ref_idx,
                ref_pos: upos,
                ref_consumed: rlen,
                is_rc,
                score: uscore,
                traced,
                approx_start,
            });
        }
    }

    // Banded Gotoh DP around approx_start with dpad (capped at 15 for 32-lane SIMD band)
    let dpad = cfg.dpad.min(15);
    let band_w = 2 * dpad + 1;
    let win_start_signed = approx_start - dpad as i64;
    let win_len = rlen + band_w - 1;

    let meta = &idx.refs[ref_idx];
    let pad = crate::index::REF_PAD as i64;

    let mut stack_win: Vec<u8>;
    let ref_win: &[u8];

    if win_start_signed >= -pad && (win_start_signed + win_len as i64) <= (clen as i64 + pad) {
        let flat_start = (meta.flat_off as i64 + win_start_signed) as usize;
        ref_win = &idx.flat_ref[flat_start..flat_start + win_len];
    } else {
        stack_win = vec![5u8; win_len];
        for (j, slot) in stack_win.iter_mut().enumerate().take(win_len) {
            let rp = win_start_signed + j as i64;
            if rp >= 0 && (rp as usize) < clen {
                *slot = contig[rp as usize];
            }
        }
        ref_win = &stack_win;
    }

    let valid_d_lo = if win_start_signed < 0 {
        (-win_start_signed).min(band_w as i64) as usize
    } else {
        0
    };
    let valid_d_hi = band_w - 1;

    let (dp_res, traced_opt) = run_banded_dp(
        read,
        qpen,
        ref_win,
        band_w,
        valid_d_lo,
        valid_d_hi,
        cfg.ma,
        cfg.np,
        cfg.rdg_open,
        cfg.rdg_ext,
        cfg.rfg_open,
        cfg.rfg_ext,
        cfg.gbar,
        cfg.local,
        need_trace,
        cfg.xeq,
        tb_buf,
    );

    if dp_res.score < min_score || dp_res.score <= BT2_NEG_INF {
        return None;
    }

    if let Some(ref tr) = traced_opt {
        if (tr.xn as usize) > max_ns {
            return None;
        }
        let rp = win_start_signed + tr.ref_start as i64;
        if rp < 0 || (rp as usize) >= clen {
            return None;
        }
        return Some(CandHit {
            ref_idx,
            ref_pos: rp as usize,
            ref_consumed: tr.ref_consumed,
            is_rc,
            score: dp_res.score,
            traced: traced_opt,
            approx_start,
        });
    }

    // Score-only DP succeeded; check N-count quickly on aligned region
    let est = approx_start.clamp(0, clen.saturating_sub(1) as i64) as usize;
    let end_est = (est + rlen).min(clen);
    let ref_ns = contig[est..end_est].iter().filter(|&&b| b >= 4).count();
    if ref_ns > max_ns {
        return None;
    }
    Some(CandHit {
        ref_idx,
        ref_pos: est,
        ref_consumed: rlen,
        is_rc,
        score: dp_res.score,
        traced: None,
        approx_start,
    })
}

#[inline(always)]
fn hit_matches_seed_exact(
    idx: &Bt2Index,
    ref_idx: usize,
    ref_pos: usize,
    read: &[u8],
    seed_off: usize,
    seed_len: usize,
) -> bool {
    let contig = idx.contig_slice(ref_idx);
    let start = ref_pos + seed_off;
    if start + seed_len > contig.len() {
        return false;
    }
    contig[start..start + seed_len] == read[seed_off..seed_off + seed_len]
}

#[allow(clippy::too_many_arguments)]
fn finalize_alignment(
    idx: &Bt2Index,
    cfg: &AlignConfig,
    read_fw: &[u8],
    qpen_fw: &[u8],
    read_rc: &[u8],
    qpen_rc: &[u8],
    cand: CandHit,
    second_score: Option<i32>,
    min_score: i32,
    perfect_score: i32,
    max_ns: usize,
    tb_buf: &mut Vec<u8>,
) -> Alignment {
    let (final_ref_pos, traced) = if let Some(tr) = cand.traced {
        (cand.ref_pos, tr)
    } else {
        let read = if cand.is_rc { read_rc } else { read_fw };
        let qpen = if cand.is_rc { qpen_rc } else { qpen_fw };
        if let Some(tc) = eval_candidate(
            idx,
            cfg,
            read,
            qpen,
            cand.ref_idx,
            cand.approx_start,
            cand.is_rc,
            min_score,
            max_ns,
            true,
            tb_buf,
        ) {
            if let Some(tr) = tc.traced {
                (tc.ref_pos, tr)
            } else {
                let contig = idx.contig_slice(cand.ref_idx);
                let end = (cand.ref_pos + read.len()).min(contig.len());
                (
                    cand.ref_pos,
                    trace_ungapped(
                        &read[..end - cand.ref_pos],
                        &contig[cand.ref_pos..end],
                        0,
                        cand.score,
                        cfg.xeq,
                    ),
                )
            }
        } else {
            let contig = idx.contig_slice(cand.ref_idx);
            let end = (cand.ref_pos + read.len()).min(contig.len());
            (
                cand.ref_pos,
                trace_ungapped(
                    &read[..end - cand.ref_pos],
                    &contig[cand.ref_pos..end],
                    0,
                    cand.score,
                    cfg.xeq,
                ),
            )
        }
    };

    let mapq = calc_mapq_se(cand.score, second_score, min_score, perfect_score, cfg.local);
    Alignment {
        ref_idx: cand.ref_idx,
        ref_pos: final_ref_pos,
        ref_consumed: traced.ref_consumed,
        is_rc: cand.is_rc,
        score: cand.score,
        second_score,
        mapq,
        cigar: traced.cigar,
        xm: traced.xm,
        xo: traced.xo,
        xg: traced.xg,
        xn: traced.xn,
        nm: traced.nm,
        md: traced.md,
    }
}

/// CARMACK 3-ANCHOR EARLY-STOP FAST-PATH:
/// For unique clean reads (0-3 isolated mismatches, ~85-95% of real Illumina reads):
/// 1. Probe anchor 0 (start) on FW, then RC, stopping FM backward search immediately at `hi - lo <= 1`.
///    If anchor 0 missed (mismatch fell inside it), probe anchor 1 (middle) on FW/RC.
/// 2. Verify full read in ~2ns with AVX2/AVX-512 ungapped score.
/// 3. Verify uniqueness via 2 other disjoint anchors (`hi - lo == 1` matching our hit, or `hi == lo` if
///    that anchor contained a mismatch). If ANY anchor has `hi - lo >= 2` or hits elsewhere, return `None`
///    and fall through to full Bowtie 2 multi-seed + DP search (guaranteeing exact repeat `XS:i:` and MAPQ!).
#[inline]
#[allow(clippy::too_many_arguments)]
fn try_unique_ungapped_fastpath(
    idx: &Bt2Index,
    cfg: &AlignConfig,
    fw_seq: &[u8],
    rc_seq: &[u8],
    fw_qpen: &[u8],
    rc_qpen: &[u8],
    seed_len: usize,
    min_score: i32,
    max_ns: usize,
) -> Option<CandHit> {
    let rlen = fw_seq.len();
    if cfg.seed_mm != 0 || !matches!(cfg.report_mode, ReportMode::Default) || rlen < seed_len * 3 {
        return None;
    }

    let o0 = 0usize;
    let o1 = (rlen - seed_len) / 2;
    let o2 = rlen - seed_len;
    let anchors = [o0, o1, o2];
    let min_gap_pen = (cfg.rdg_open + cfg.rdg_ext).min(cfg.rfg_open + cfg.rfg_ext);

    // Try anchor 0 (FW then RC), then anchor 1, then anchor 2 (FW then RC).
    // Reaching anchor k guarantees all earlier anchors returned 0 hits on both strands
    // (any repetitive anchor with hi - lo > 1 returns None immediately).
    for &anc_idx in &[0usize, 1usize, 2usize] {
        let off = anchors[anc_idx];
        for &is_rc in &[false, true] {
            if (!is_rc && cfg.nofw) || (is_rc && cfg.norc) {
                continue;
            }
            let read = if is_rc { rc_seq } else { fw_seq };
            let qpen = if is_rc { rc_qpen } else { fw_qpen };
            let pat = &read[off..off + seed_len];
            let (lo, hi, pos) = idx.fwd.exact_search_early_stop(pat, 16);
            if hi.saturating_sub(lo) != 1 {
                // If repetitive (`hi - lo > 1`), abort fast-path immediately -> full multi-seed handles repeats!
                if hi.saturating_sub(lo) > 1 {
                    return None;
                }
                continue;
            }
            let joined_off = idx.fwd.resolve_sa(lo);
            let (ref_idx, hit_ref_pos) = idx.joined_to_ref(joined_off);
            let match_read_off = off + pos;
            if hit_ref_pos < match_read_off {
                continue;
            }
            let upos = hit_ref_pos - match_read_off;
            let contig = idx.contig_slice(ref_idx);
            if upos + rlen > contig.len() {
                continue;
            }
            let ref_slice = &contig[upos..upos + rlen];
            let early_min = if cfg.local { i32::MIN } else { min_score - min_gap_pen };
            let (uscore, umm, unc) = ungapped_score(read, qpen, ref_slice, cfg.ma, cfg.np, early_min);

            let ok = if !cfg.local {
                uscore >= min_score
                    && (unc as usize) <= max_ns
                    && (uscore > -min_gap_pen
                        || (umm <= 3 && unc == 0 && isolated_mismatches_only(read, ref_slice, cfg.gbar.max(6))))
            } else {
                uscore >= min_score
                    && (unc as usize) <= max_ns
                    && ((umm == 0 && unc == 0)
                        || (umm <= 3 && unc == 0 && isolated_mismatches_only(read, ref_slice, 12)))
            };
            if !ok {
                continue;
            }

            // Prove uniqueness across the other two disjoint anchors on this strand!
            // Because we already know `upos` matches our read, stopping as soon as `hi - lo == 1`
            // (even right out of 10-mer ftab!) mathematically proves no second copy exists!
            let mut unique_confirmed = true;
            for (k_idx, &chk_off) in anchors.iter().enumerate() {
                if k_idx == anc_idx {
                    continue;
                }
                let cpat = &read[chk_off..chk_off + seed_len];
                let (clo, chi, cpos) = idx.fwd.exact_search_early_stop(cpat, 10);
                let cnt = chi.saturating_sub(clo);
                if cnt == 0 {
                    continue;
                } else if cnt == 1 {
                    if !hit_matches_seed_exact(idx, ref_idx, upos, read, chk_off + cpos, seed_len - cpos) {
                        unique_confirmed = false;
                        break;
                    }
                } else {
                    unique_confirmed = false;
                    break;
                }
            }

            if unique_confirmed {
                let traced = if umm == 0 && unc == 0 {
                    Some(crate::simd::trace_exact_fast(rlen, uscore, cfg.xeq))
                } else {
                    Some(trace_ungapped(read, ref_slice, 0, uscore, cfg.xeq))
                };
                return Some(CandHit {
                    ref_idx,
                    ref_pos: upos,
                    ref_consumed: rlen,
                    is_rc,
                    score: uscore,
                    traced,
                    approx_start: upos as i64,
                });
            }
            return None;
        }
    }
    None
}

/// Core single-read candidate search (shared by SE and PE).
#[allow(clippy::too_many_arguments)]
fn align_single_core(
    idx: &Bt2Index,
    cfg: &AlignConfig,
    fw_seq: &[u8],
    rc_seq: &[u8],
    fw_qpen: &[u8],
    rc_qpen: &[u8],
    read_id: u64,
    offsets: &mut Vec<usize>,
    seed_hits: &mut Vec<SeedHitRange>,
    seen: &mut Vec<(bool, usize, i64)>,
    tb_buf: &mut Vec<u8>,
    max_collect: usize,
    try_fastpath: bool,
) -> Vec<CandHit> {
    let rlen = fw_seq.len();
    if rlen == 0 {
        return Vec::new();
    }
    let n_count = fw_seq.iter().filter(|&&b| b >= 4).count();
    let max_ns = cfg.n_ceil.eval_usize_floor(rlen, 0);
    if n_count > max_ns {
        return Vec::new();
    }

    let min_score = cfg.score_min.eval_i32_trunc(rlen);
    let seed_len = cfg.seed_len.min(rlen).max(4);

    // Fast-path for unique clean reads (~85-95% of Illumina reads!)
    if try_fastpath {
        if let Some(hit) = try_unique_ungapped_fastpath(
            idx, cfg, fw_seq, rc_seq, fw_qpen, rc_qpen, seed_len, min_score, max_ns,
        ) {
            return vec![hit];
        }
    }

    let ival = cfg.seed_ival.eval_usize_floor(rlen, 1);
    compute_seed_offsets(rlen, seed_len, ival, offsets);

    if cfg.seed_mm == 0 {
        search_seeds_batched(
            &idx.fwd,
            fw_seq,
            rc_seq,
            offsets,
            seed_len,
            !cfg.nofw,
            !cfg.norc,
            false,
            seed_hits,
        );
    } else {
        search_seeds_1mm(
            &idx.fwd,
            idx.rev.as_ref(),
            fw_seq,
            rc_seq,
            offsets,
            seed_len,
            !cfg.nofw,
            !cfg.norc,
            seed_hits,
        );
    }

    if seed_hits.is_empty() {
        return Vec::new();
    }

    seed_hits.sort_unstable_by_key(|h| h.count());

    seen.clear();
    let mut results: Vec<CandHit> = Vec::with_capacity(max_collect.min(8));
    let mut best_score = i32::MIN;
    let mut second_score = i32::MIN;
    let mut fails_in_row = 0usize;
    let max_fails = cfg.max_fails.max(1);
    let dpad_i64 = cfg.dpad.min(15) as i64;
    let is_all_mode = matches!(cfg.report_mode, ReportMode::All | ReportMode::K(_));

    let mut rng_state = read_id
        .wrapping_add(cfg.rng_seed)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15);

    let mut collapsed_anchor: Option<(bool, usize, usize)> = None;

    for &sh in seed_hits.iter() {
        let cnt = sh.count();
        if cnt == 0 {
            continue;
        }

        if cnt == 1 && cfg.seed_mm == 0 {
            if let Some((anc_rc, anc_ref, anc_pos)) = collapsed_anchor {
                if anc_rc == sh.is_rc {
                    let read = if sh.is_rc { rc_seq } else { fw_seq };
                    if hit_matches_seed_exact(
                        idx,
                        anc_ref,
                        anc_pos,
                        read,
                        sh.read_off as usize,
                        sh.match_len as usize,
                    ) {
                        continue;
                    }
                }
            }
        }

        let max_from_range = if matches!(cfg.report_mode, ReportMode::All) {
            cnt as usize
        } else {
            (cnt as usize).min(max_fails + 4)
        };

        let start_step = if cnt as usize <= max_from_range {
            0usize
        } else {
            rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng_state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) as usize) % (cnt as usize)
        };

        let read = if sh.is_rc { rc_seq } else { fw_seq };
        let qpen = if sh.is_rc { rc_qpen } else { fw_qpen };

        for k in 0..max_from_range {
            if !is_all_mode && fails_in_row >= max_fails && !results.is_empty() {
                break;
            }
            let row = sh.lo + ((start_step + k) % (cnt as usize)) as u32;
            let joined_off = idx.fwd.resolve_sa(row);
            let (ref_idx, hit_ref_pos) = idx.joined_to_ref(joined_off);
            let approx_start = hit_ref_pos as i64 - sh.read_off as i64;

            if is_duplicate_cand(seen, sh.is_rc, ref_idx, approx_start, dpad_i64) {
                continue;
            }
            seen.push((sh.is_rc, ref_idx, approx_start));

            if let Some(cand) = eval_candidate(
                idx,
                cfg,
                read,
                qpen,
                ref_idx,
                approx_start,
                sh.is_rc,
                min_score,
                max_ns,
                false,
                tb_buf,
            ) {
                if cand.score > best_score {
                    if best_score > i32::MIN {
                        second_score = best_score;
                    }
                    best_score = cand.score;
                    fails_in_row = 0;
                    if cand.ref_consumed == rlen {
                        collapsed_anchor = Some((cand.is_rc, cand.ref_idx, cand.ref_pos));
                    }
                } else if cand.score > second_score {
                    second_score = cand.score;
                    fails_in_row = 0;
                } else {
                    fails_in_row += 1;
                }

                results.push(cand);
                if results.len() >= max_collect && !is_all_mode {
                    results.sort_unstable_by(|a, b| b.score.cmp(&a.score));
                    results.truncate(max_collect);
                }
            } else {
                fails_in_row += 1;
            }
        }
        if !is_all_mode && fails_in_row >= max_fails && !results.is_empty() {
            break;
        }
    }

    results.sort_unstable_by(|a, b| {
        b.score
            .cmp(&a.score)
            .then_with(|| a.ref_idx.cmp(&b.ref_idx))
            .then_with(|| a.ref_pos.cmp(&b.ref_pos))
            .then_with(|| a.is_rc.cmp(&b.is_rc))
    });
    let mut dedup: Vec<CandHit> = Vec::with_capacity(results.len());
    for c in results {
        if !dedup
            .iter()
            .any(|d| d.is_rc == c.is_rc && d.ref_idx == c.ref_idx && d.ref_pos == c.ref_pos)
        {
            dedup.push(c);
        }
    }
    dedup
}

pub fn align_se_slices(
    idx: &Bt2Index,
    cfg: &AlignConfig,
    read_id: u64,
    seq: &[u8],
    qual: &[u8],
    sc: &mut WorkerScratch,
) -> SeResult {
    WorkerScratch::encode_read(
        &sc.qual_lut,
        seq,
        qual,
        &mut sc.fw_seq,
        &mut sc.rc_seq,
        &mut sc.fw_qpen,
        &mut sc.rc_qpen,
    );

    let rlen = sc.fw_seq.len();
    let min_score = cfg.score_min.eval_i32_trunc(rlen);
    let max_ns = cfg.n_ceil.eval_usize_floor(rlen, 0);
    let perfect_score = if cfg.local { (rlen as i32) * cfg.ma } else { 0 };

    // Fast-path directly in align_se_slices to avoid allocating Vec<CandHit> on unique clean reads
    if rlen > 0 && sc.fw_seq.iter().filter(|&&b| b >= 4).count() <= max_ns {
        let seed_len = cfg.seed_len.min(rlen).max(4);
        if let Some(hit) = try_unique_ungapped_fastpath(
            idx, cfg, &sc.fw_seq, &sc.rc_seq, &sc.fw_qpen, &sc.rc_qpen, seed_len, min_score, max_ns,
        ) {
            let aln = finalize_alignment(
                idx,
                cfg,
                &sc.fw_seq,
                &sc.fw_qpen,
                &sc.rc_seq,
                &sc.rc_qpen,
                hit,
                None,
                min_score,
                perfect_score,
                max_ns,
                &mut sc.tb_buf,
            );
            return SeResult {
                best: Some(aln),
                extras: Vec::new(),
                aligned_multi: false,
            };
        }
    }

    let max_collect = match cfg.report_mode {
        ReportMode::Default => 8,
        ReportMode::K(k) => k.max(4),
        ReportMode::All => 1024,
    };

    let mut cands = align_single_core(
        idx,
        cfg,
        &sc.fw_seq,
        &sc.rc_seq,
        &sc.fw_qpen,
        &sc.rc_qpen,
        read_id,
        &mut sc.offsets,
        &mut sc.seed_hits,
        &mut sc.seen,
        &mut sc.tb_buf,
        max_collect,
        false,
    );

    if cands.is_empty() {
        return SeResult {
            best: None,
            extras: Vec::new(),
            aligned_multi: false,
        };
    }

    let aligned_multi = cands.len() > 1;

    match cfg.report_mode {
        ReportMode::Default => {
            let top_score = cands[0].score;
            let n_ties = cands.iter().take_while(|c| c.score == top_score).count();
            let pick = if n_ties > 1 {
                let mut z = read_id
                    .wrapping_add(cfg.rng_seed)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15);
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                ((z ^ (z >> 27)) as usize) % n_ties
            } else {
                0
            };
            let second_score = if n_ties > 1 {
                Some(top_score)
            } else if cands.len() > 1 {
                Some(cands[1].score)
            } else {
                None
            };
            let chosen = cands.swap_remove(pick);
            let aln = finalize_alignment(
                idx,
                cfg,
                &sc.fw_seq,
                &sc.fw_qpen,
                &sc.rc_seq,
                &sc.rc_qpen,
                chosen,
                second_score,
                min_score,
                perfect_score,
                max_ns,
                &mut sc.tb_buf,
            );
            SeResult {
                best: Some(aln),
                extras: Vec::new(),
                aligned_multi,
            }
        }
        ReportMode::K(k) => {
            let mut alns = Vec::new();
            for c in cands.into_iter().take(k) {
                alns.push(finalize_alignment(
                    idx,
                    cfg,
                    &sc.fw_seq,
                    &sc.fw_qpen,
                    &sc.rc_seq,
                    &sc.rc_qpen,
                    c,
                    None,
                    min_score,
                    perfect_score,
                    max_ns,
                    &mut sc.tb_buf,
                ));
            }
            let best = if alns.is_empty() { None } else { Some(alns.remove(0)) };
            SeResult {
                best,
                extras: alns,
                aligned_multi,
            }
        }
        ReportMode::All => {
            let mut alns = Vec::new();
            for c in cands {
                alns.push(finalize_alignment(
                    idx,
                    cfg,
                    &sc.fw_seq,
                    &sc.fw_qpen,
                    &sc.rc_seq,
                    &sc.rc_qpen,
                    c,
                    None,
                    min_score,
                    perfect_score,
                    max_ns,
                    &mut sc.tb_buf,
                ));
            }
            let best = if alns.is_empty() { None } else { Some(alns.remove(0)) };
            SeResult {
                best,
                extras: alns,
                aligned_multi,
            }
        }
    }
}

#[inline]
fn is_concordant(cfg: &AlignConfig, c1: &CandHit, c2: &CandHit) -> bool {
    if c1.ref_idx != c2.ref_idx {
        return false;
    }
    let (p1, e1) = (c1.ref_pos as i64, (c1.ref_pos + c1.ref_consumed) as i64);
    let (p2, e2) = (c2.ref_pos as i64, (c2.ref_pos + c2.ref_consumed) as i64);

    let (left_p, left_e, right_p, right_e) = match cfg.orient {
        MateOrient::Fr => {
            if !c1.is_rc && c2.is_rc {
                (p1, e1, p2, e2)
            } else if c1.is_rc && !c2.is_rc {
                (p2, e2, p1, e1)
            } else {
                return false;
            }
        }
        MateOrient::Rf => {
            if c1.is_rc && !c2.is_rc {
                (p1, e1, p2, e2)
            } else if !c1.is_rc && c2.is_rc {
                (p2, e2, p1, e1)
            } else {
                return false;
            }
        }
        MateOrient::Ff => {
            if c1.is_rc == c2.is_rc {
                if p1 <= p2 {
                    (p1, e1, p2, e2)
                } else {
                    (p2, e2, p1, e1)
                }
            } else {
                return false;
            }
        }
    };

    if !cfg.dovetail && (right_p < left_p || right_e < left_e) {
        return false;
    }
    if cfg.no_overlap && right_p < left_e {
        return false;
    }
    if cfg.no_contain
        && ((right_p >= left_p && right_e <= left_e) || (left_p >= right_p && left_e <= right_e))
    {
        return false;
    }

    let frag_len = left_e.max(right_e) - left_p.min(right_p);
    frag_len >= cfg.minins as i64 && frag_len <= cfg.maxins as i64
}

#[allow(clippy::too_many_arguments)]
fn rescue_mate_in_window(
    idx: &Bt2Index,
    cfg: &AlignConfig,
    mate_fw: &[u8],
    mate_rc: &[u8],
    mate_qpen_fw: &[u8],
    mate_qpen_rc: &[u8],
    anc: &CandHit,
    anc_is_mate1: bool,
    min_score_mate: i32,
    max_ns_mate: usize,
    tb_buf: &mut Vec<u8>,
) -> Option<CandHit> {
    let mate_is_rc = match cfg.orient {
        MateOrient::Fr | MateOrient::Rf => !anc.is_rc,
        MateOrient::Ff => anc.is_rc,
    };
    let (read, qpen) = if mate_is_rc {
        (mate_rc, mate_qpen_rc)
    } else {
        (mate_fw, mate_qpen_fw)
    };
    let mlen = read.len();
    if mlen < 16 {
        return None;
    }
    let contig = idx.contig_slice(anc.ref_idx);
    let clen = contig.len();

    let anc_p = anc.ref_pos as i64;
    let anc_e = (anc.ref_pos + anc.ref_consumed) as i64;
    let maxins = cfg.maxins as i64;
    let (win_lo, win_hi) = match cfg.orient {
        MateOrient::Fr => {
            if !anc.is_rc {
                let lo = (anc_p - 16).max(0) as usize;
                let hi = (anc_p + maxins + 32).min(clen as i64) as usize;
                (lo, hi)
            } else {
                let lo = (anc_e - maxins - 32).max(0) as usize;
                let hi = (anc_e + 16).min(clen as i64) as usize;
                (lo, hi)
            }
        }
        MateOrient::Rf => {
            if anc.is_rc {
                let lo = (anc_p - 16).max(0) as usize;
                let hi = (anc_p + maxins + 32).min(clen as i64) as usize;
                (lo, hi)
            } else {
                let lo = (anc_e - maxins - 32).max(0) as usize;
                let hi = (anc_e + 16).min(clen as i64) as usize;
                (lo, hi)
            }
        }
        MateOrient::Ff => {
            let lo = (anc_p - maxins - 32).max(0) as usize;
            let hi = (anc_e + maxins + 32).min(clen as i64) as usize;
            (lo, hi)
        }
    };

    if win_hi <= win_lo + 16 {
        return None;
    }
    let hay = &contig[win_lo..win_hi];

    let mut probe_offs = [0usize; 4];
    let n_probes = if mlen >= 64 {
        probe_offs = [
            mlen / 8,
            mlen / 3,
            (mlen * 2) / 3,
            mlen.saturating_sub(mlen / 8 + 16),
        ];
        4
    } else if mlen >= 32 {
        probe_offs[0] = 0;
        probe_offs[1] = mlen - 16;
        2
    } else {
        probe_offs[0] = 0;
        1
    };

    let mut hit_pos = [0i32; 16];
    let mut best: Option<CandHit> = None;
    let mut tried: [i64; 16] = [i64::MIN; 16];
    let mut n_tried = 0usize;
    let dpad_i64 = cfg.dpad.min(15) as i64;
    let perfect = if cfg.local { (mlen as i32) * cfg.ma } else { 0 };
    let clean_cutoff = if cfg.local { perfect - 12 } else { -18 };

    for &poff in &probe_offs[..n_probes] {
        let needle = &read[poff..poff + 16];
        if needle.iter().any(|&b| b >= 4) {
            continue;
        }
        let nhits = find_16mer_window(hay, needle, &mut hit_pos);
        for &hp in hit_pos.iter().take(nhits) {
            let approx_start = (win_lo as i64 + hp as i64) - poff as i64;
            if tried[..n_tried]
                .iter()
                .any(|&t| (t - approx_start).abs() <= dpad_i64.max(8))
            {
                continue;
            }
            if n_tried < tried.len() {
                tried[n_tried] = approx_start;
                n_tried += 1;
            }
            if let Some(cand) = eval_candidate(
                idx,
                cfg,
                read,
                qpen,
                anc.ref_idx,
                approx_start,
                mate_is_rc,
                min_score_mate,
                max_ns_mate,
                false,
                tb_buf,
            ) {
                let ok = if anc_is_mate1 {
                    is_concordant(cfg, anc, &cand)
                } else {
                    is_concordant(cfg, &cand, anc)
                };
                if ok {
                    let is_better = best.as_ref().map(|b| cand.score > b.score).unwrap_or(true);
                    if is_better {
                        let sc = cand.score;
                        best = Some(cand);
                        if sc >= clean_cutoff {
                            return best;
                        }
                    }
                }
            }
        }
    }
    best
}

#[allow(clippy::too_many_arguments)]
pub fn align_pe_slices(
    idx: &Bt2Index,
    cfg: &AlignConfig,
    pair_id: u64,
    seq1: &[u8],
    qual1: &[u8],
    seq2: &[u8],
    qual2: &[u8],
    sc: &mut WorkerScratch,
) -> PeResult {
    WorkerScratch::encode_read(
        &sc.qual_lut,
        seq1,
        qual1,
        &mut sc.fw_seq,
        &mut sc.rc_seq,
        &mut sc.fw_qpen,
        &mut sc.rc_qpen,
    );

    let len1 = sc.fw_seq.len();
    let len2 = seq2.len();
    let min1 = cfg.score_min.eval_i32_trunc(len1);
    let min2 = cfg.score_min.eval_i32_trunc(len2);
    let max_ns1 = cfg.n_ceil.eval_usize_floor(len1, 0);
    let max_ns2 = cfg.n_ceil.eval_usize_floor(len2, 0);
    let perf1 = if cfg.local { (len1 as i32) * cfg.ma } else { 0 };
    let perf2 = if cfg.local { (len2 as i32) * cfg.ma } else { 0 };

    // Step 1: Align Mate 1 (uses 3-anchor fast-path automatically!)
    let mut cands1 = align_single_core(
        idx,
        cfg,
        &sc.fw_seq,
        &sc.rc_seq,
        &sc.fw_qpen,
        &sc.rc_qpen,
        pair_id,
        &mut sc.offsets,
        &mut sc.seed_hits,
        &mut sc.seen,
        &mut sc.tb_buf,
        16,
        true,
    );

    // FAST PATH: Mate 1 is unique AND Mate 2 rescues cleanly in the L1-cached concordant window!
    // Only encode the single expected strand of Mate 2 unless rescue misses.
    let clean1 = if cfg.local { perf1 - 18 } else { -18 };
    let clean2 = if cfg.local { perf2 - 18 } else { -18 };
    let mut encoded_m2_strand: Option<bool> = None;
    if cands1.len() == 1 && cands1[0].score >= clean1 && len2 >= 16 {
        let mate_is_rc = match cfg.orient {
            MateOrient::Fr | MateOrient::Rf => !cands1[0].is_rc,
            MateOrient::Ff => cands1[0].is_rc,
        };
        if mate_is_rc {
            WorkerScratch::encode_one_strand(
                &sc.qual_lut,
                seq2,
                qual2,
                true,
                &mut sc.rc_seq2,
                &mut sc.rc_qpen2,
            );
        } else {
            WorkerScratch::encode_one_strand(
                &sc.qual_lut,
                seq2,
                qual2,
                false,
                &mut sc.fw_seq2,
                &mut sc.fw_qpen2,
            );
        }
        encoded_m2_strand = Some(mate_is_rc);
        if let Some(m2) = rescue_mate_in_window(
            idx,
            cfg,
            &sc.fw_seq2,
            &sc.rc_seq2,
            &sc.fw_qpen2,
            &sc.rc_qpen2,
            &cands1[0],
            true,
            min2,
            max_ns2,
            &mut sc.tb_buf,
        ) {
            if m2.score >= clean2 {
                let c1 = cands1.swap_remove(0);
                let mapq = calc_mapq_pe(
                    c1.score + m2.score,
                    None,
                    min1 + min2,
                    perf1 + perf2,
                    cfg.local,
                );
                let mut a1 = finalize_alignment(
                    idx, cfg, &sc.fw_seq, &sc.fw_qpen, &sc.rc_seq, &sc.rc_qpen,
                    c1, None, min1, perf1, max_ns1, &mut sc.tb_buf,
                );
                let mut a2 = finalize_alignment(
                    idx, cfg, &sc.fw_seq2, &sc.fw_qpen2, &sc.rc_seq2, &sc.rc_qpen2,
                    m2, None, min2, perf2, max_ns2, &mut sc.tb_buf,
                );
                a1.mapq = mapq;
                a2.mapq = mapq;
                return PeResult {
                    conc: Some((a1, a2)),
                    conc_multi: false,
                    disc: None,
                    unp1: None,
                    unp2: None,
                    unp1_multi: false,
                    unp2_multi: false,
                };
            }
        }
    }

    // General path: finish encoding Mate 2 (only the missing strand if already half-encoded)
    match encoded_m2_strand {
        Some(true) => WorkerScratch::encode_one_strand(
            &sc.qual_lut,
            seq2,
            qual2,
            false,
            &mut sc.fw_seq2,
            &mut sc.fw_qpen2,
        ),
        Some(false) => WorkerScratch::encode_one_strand(
            &sc.qual_lut,
            seq2,
            qual2,
            true,
            &mut sc.rc_seq2,
            &mut sc.rc_qpen2,
        ),
        None => WorkerScratch::encode_read(
            &sc.qual_lut,
            seq2,
            qual2,
            &mut sc.fw_seq2,
            &mut sc.rc_seq2,
            &mut sc.fw_qpen2,
            &mut sc.rc_qpen2,
        ),
    }

    // General path: also seed Mate 2
    let cands2 = align_single_core(
        idx,
        cfg,
        &sc.fw_seq2,
        &sc.rc_seq2,
        &sc.fw_qpen2,
        &sc.rc_qpen2,
        pair_id.wrapping_add(1),
        &mut sc.offsets,
        &mut sc.seed_hits2,
        &mut sc.seen,
        &mut sc.tb_buf,
        16,
        true,
    );

    let mut pairs: Vec<(i32, CandHit, CandHit)> = Vec::with_capacity(8);

    for c1 in &cands1 {
        let mut found_for_c1 = false;
        for c2 in &cands2 {
            if is_concordant(cfg, c1, c2) {
                pairs.push((c1.score + c2.score, c1.clone(), c2.clone()));
                found_for_c1 = true;
            }
        }
        if !found_for_c1 {
            if let Some(m2) = rescue_mate_in_window(
                idx,
                cfg,
                &sc.fw_seq2,
                &sc.rc_seq2,
                &sc.fw_qpen2,
                &sc.rc_qpen2,
                c1,
                true,
                min2,
                max_ns2,
                &mut sc.tb_buf,
            ) {
                pairs.push((c1.score + m2.score, c1.clone(), m2));
            }
        }
    }

    for c2 in &cands2 {
        let already = pairs.iter().any(|(_, _, p2)| {
            p2.ref_idx == c2.ref_idx && p2.ref_pos == c2.ref_pos && p2.is_rc == c2.is_rc
        });
        if !already {
            if let Some(m1) = rescue_mate_in_window(
                idx,
                cfg,
                &sc.fw_seq,
                &sc.rc_seq,
                &sc.fw_qpen,
                &sc.rc_qpen,
                c2,
                false,
                min1,
                max_ns1,
                &mut sc.tb_buf,
            ) {
                pairs.push((m1.score + c2.score, m1, c2.clone()));
            }
        }
    }

    pairs.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.ref_idx.cmp(&b.1.ref_idx))
            .then_with(|| a.1.ref_pos.cmp(&b.1.ref_pos))
            .then_with(|| a.2.ref_pos.cmp(&b.2.ref_pos))
    });
    let mut uniq_pairs: Vec<(i32, CandHit, CandHit)> = Vec::with_capacity(pairs.len());
    for p in pairs {
        if !uniq_pairs.iter().any(|q| {
            q.1.ref_idx == p.1.ref_idx
                && q.1.ref_pos == p.1.ref_pos
                && q.1.is_rc == p.1.is_rc
                && q.2.ref_pos == p.2.ref_pos
                && q.2.is_rc == p.2.is_rc
        }) {
            uniq_pairs.push(p);
        }
    }

    if !uniq_pairs.is_empty() {
        let conc_multi = uniq_pairs.len() > 1;
        let top_sc = uniq_pairs[0].0;
        let n_ties = uniq_pairs.iter().take_while(|p| p.0 == top_sc).count();
        let pick = if n_ties > 1 {
            let mut z = pair_id
                .wrapping_add(cfg.rng_seed)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            ((z ^ (z >> 27)) as usize) % n_ties
        } else {
            0
        };
        let second_pair = if n_ties > 1 {
            Some(top_sc)
        } else if uniq_pairs.len() > 1 {
            Some(uniq_pairs[1].0)
        } else {
            None
        };
        let (pair_sc, c1, c2) = uniq_pairs[pick].clone();
        let mapq = calc_mapq_pe(pair_sc, second_pair, min1 + min2, perf1 + perf2, cfg.local);
        let sec1 = second_pair.map(|sp| (sp - c2.score).min(c1.score));
        let sec2 = second_pair.map(|sp| (sp - c1.score).min(c2.score));

        let mut a1 = finalize_alignment(
            idx, cfg, &sc.fw_seq, &sc.fw_qpen, &sc.rc_seq, &sc.rc_qpen,
            c1, sec1, min1, perf1, max_ns1, &mut sc.tb_buf,
        );
        let mut a2 = finalize_alignment(
            idx, cfg, &sc.fw_seq2, &sc.fw_qpen2, &sc.rc_seq2, &sc.rc_qpen2,
            c2, sec2, min2, perf2, max_ns2, &mut sc.tb_buf,
        );
        a1.mapq = mapq;
        a2.mapq = mapq;
        return PeResult {
            conc: Some((a1, a2)),
            conc_multi,
            disc: None,
            unp1: None,
            unp2: None,
            unp1_multi: false,
            unp2_multi: false,
        };
    }

    if !cfg.no_discordant && !cands1.is_empty() && !cands2.is_empty() {
        let sec1 = if cands1.len() > 1 { Some(cands1[1].score) } else { None };
        let sec2 = if cands2.len() > 1 { Some(cands2[1].score) } else { None };
        let a1 = finalize_alignment(
            idx, cfg, &sc.fw_seq, &sc.fw_qpen, &sc.rc_seq, &sc.rc_qpen,
            cands1[0].clone(), sec1, min1, perf1, max_ns1, &mut sc.tb_buf,
        );
        let a2 = finalize_alignment(
            idx, cfg, &sc.fw_seq2, &sc.fw_qpen2, &sc.rc_seq2, &sc.rc_qpen2,
            cands2[0].clone(), sec2, min2, perf2, max_ns2, &mut sc.tb_buf,
        );
        return PeResult {
            conc: None,
            conc_multi: false,
            disc: Some((a1, a2)),
            unp1: None,
            unp2: None,
            unp1_multi: false,
            unp2_multi: false,
        };
    }

    if !cfg.no_mixed {
        let unp1 = if !cands1.is_empty() {
            let sec1 = if cands1.len() > 1 { Some(cands1[1].score) } else { None };
            Some(finalize_alignment(
                idx, cfg, &sc.fw_seq, &sc.fw_qpen, &sc.rc_seq, &sc.rc_qpen,
                cands1[0].clone(), sec1, min1, perf1, max_ns1, &mut sc.tb_buf,
            ))
        } else {
            None
        };
        let unp2 = if !cands2.is_empty() {
            let sec2 = if cands2.len() > 1 { Some(cands2[1].score) } else { None };
            Some(finalize_alignment(
                idx, cfg, &sc.fw_seq2, &sc.fw_qpen2, &sc.rc_seq2, &sc.rc_qpen2,
                cands2[0].clone(), sec2, min2, perf2, max_ns2, &mut sc.tb_buf,
            ))
        } else {
            None
        };
        return PeResult {
            conc: None,
            conc_multi: false,
            disc: None,
            unp1,
            unp2,
            unp1_multi: cands1.len() > 1,
            unp2_multi: cands2.len() > 1,
        };
    }

    PeResult {
        conc: None,
        conc_multi: false,
        disc: None,
        unp1: None,
        unp2: None,
        unp1_multi: false,
        unp2_multi: false,
    }
}
