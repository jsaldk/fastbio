//! Stage 2 anchored tRNA cloverleaf structural alignment & covariance DP.
//! Evaluates canonical Type I, Type II (long variable arm: Ser/Leu/Tyr),
//! Selenocysteine (SeC 8bp acceptor), and intron-containing (canonical 37/38) tRNAs,
//! decomposes score into Primary (HMM) + Secondary (2'Str), detects pseudogenes,
//! and emits exact ASCII cloverleaf secondary structure strings (`>` / `<` / `.`).

use crate::fasta::{complement_enc, decode_base};
use crate::genetic_code::GeneticCode;
use crate::model::{
    is_canonical_pair, pair_cov_score, score_pos10, score_pos11, score_pos14, score_pos15,
    score_pos21, score_pos24, score_pos25, score_pos26, score_pos32, score_pos33, score_pos37,
    score_pos38, score_pos8, score_pos9, score_t_loop, score_t_stem_primary, ScoringParams,
};

#[derive(Debug, Clone)]
pub struct TrnaHit {
    /// 1-based inclusive start coordinate (Begin < End for '+', Begin > End for '-')
    pub begin: usize,
    /// 1-based inclusive end coordinate
    pub end: usize,
    /// True = '+' strand, False = '-' strand
    pub is_forward: bool,
    /// 0-based inclusive genomic interval [g_start .. g_end_excl) for overlap resolution
    pub g_start: usize,
    pub g_end_excl: usize,
    pub trna_type: String,
    pub anticodon: String,
    /// 1-based anticodon position within the tRNA sequence (inclusive)
    pub ac_local_start: usize,
    pub ac_local_end: usize,
    /// 1-based genomic anticodon bounds (Begin, End in strand orientation)
    pub ac_genomic_begin: usize,
    pub ac_genomic_end: usize,
    /// 1-based genomic intron bounds (0, 0 if no intron)
    pub intron_begin: usize,
    pub intron_end: usize,
    /// 1-based local intron bounds within tRNA sequence (0, 0 if no intron)
    pub intron_local_start: usize,
    pub intron_local_end: usize,
    pub total_score: f64,
    pub primary_score: f64,
    pub secondary_score: f64,
    pub is_pseudo: bool,
    pub seq_display: String,
    pub struct_str: String,
}

/// Exact mirror of Stage 1 B-box PSSM for filtering positions inside a flagged 64-bp block.
const B_FWD_LOCAL: [[i32; 5]; 11] = [
    [2, 0, 3, 0, -4],
    [-3, -5, 10, -5, -8],
    [1, -4, -5, 10, -8],
    [-5, -3, -6, 11, -8],
    [-6, 11, -6, -2, -8],
    [7, -5, 8, -5, -8],
    [10, -4, -2, -4, -8],
    [3, 0, 2, 2, -4],
    [-2, 5, -4, 7, -6],
    [-5, 10, -5, -2, -8],
    [0, 3, 0, 2, -4],
];

const B_REV_LOCAL: [[i32; 5]; 11] = [
    [2, 0, 3, 0, -4],
    [-2, -5, 10, -5, -8],
    [7, -4, 5, -2, -6],
    [2, 2, 0, 3, -4],
    [-4, -2, -4, 10, -8],
    [-5, 8, -5, 7, -8],
    [-2, -6, 11, -6, -8],
    [11, -6, -3, -5, -8],
    [10, -5, -4, 1, -8],
    [-5, 10, -5, -3, -8],
    [0, 3, 0, 2, -4],
];

const PAIR_LOCAL: [[i32; 5]; 5] = [
    [-4, -4, -4, 5, -4],
    [-4, -4, 6, -4, -4],
    [-4, 6, -4, 3, -4],
    [5, -4, 3, -4, -4],
    [-4, -4, -4, -4, -4],
];

#[inline(always)]
fn eval_b_box_fwd(enc: &[u8], p: usize) -> i32 {
    let mut s = 0;
    for k in 0..11 {
        let b = enc[p + k].min(4) as usize;
        s += B_FWD_LOCAL[k][b];
    }
    s
}

#[inline(always)]
fn eval_b_box_rev(enc: &[u8], p: usize) -> i32 {
    let mut s = 0;
    for k in 0..11 {
        let b = enc[p + k].min(4) as usize;
        s += B_REV_LOCAL[k][b];
    }
    s
}

#[inline(always)]
fn eval_t_stem_local(enc: &[u8], p: usize) -> i32 {
    if p < 3 || p + 13 >= enc.len() {
        return -20;
    }
    let mut s = 0;
    for i in 0..5 {
        let b1 = enc[p - 3 + i].min(4) as usize;
        let b2 = enc[p + 13 - i].min(4) as usize;
        s += PAIR_LOCAL[b1][b2];
    }
    s
}

#[derive(Clone, Copy)]
struct VarArmEval {
    prim: f64,
    sec: f64,
    stem_l: usize, // offset inside var
    stem_r: usize, // end exclusive inside var
    stem_len: usize,
}

fn score_var_arm(var: &[u8], type2_pen: f64) -> VarArmEval {
    let n = var.len();
    if n <= 6 {
        // Type I short variable loop (Sprinzl 44..48, canonically 4 or 5 nt)
        let mut prim = 0.0;
        let sec = 0.0;
        if n == 5 {
            prim += 1.2;
            if matches!(var[0], 0 | 2) {
                prim += 0.6; // R44
            }
            if var[1] == 2 {
                prim += 0.6; // G45
            }
            if var[2] == 2 {
                prim += 1.2; // G46
            }
            if var[3] == 3 {
                prim += 0.8; // U47
            }
            if matches!(var[4], 1 | 3) {
                prim += 1.1; // Y48
            }
        } else if n == 4 {
            prim += 1.0;
            if matches!(var[0], 0 | 2) {
                prim += 0.5;
            }
            if var[1] == 2 || var[2] == 2 {
                prim += 0.8;
            }
            if matches!(var[3], 1 | 3) {
                prim += 1.0;
            }
        } else {
            // Length 3 or 6: slightly penalized relative to canonical 4-5 nt
            prim -= 1.2;
            if n > 0 && matches!(var[n - 1], 1 | 3) {
                prim += 0.6;
            }
        }
        return VarArmEval {
            prim,
            sec,
            stem_l: 0,
            stem_r: 0,
            stem_len: 0,
        };
    }

    // Type II long variable arm (10..26 nt): find best internal hairpin stem-loop
    let mut best = VarArmEval {
        prim: -type2_pen - 2.0,
        sec: -4.0,
        stem_l: 0,
        stem_r: 0,
        stem_len: 0,
    };
    let mut best_tot = best.prim + best.sec;

    for lpad in 0..=2usize {
        for rpad in 0..=2usize {
            if lpad + rpad + 9 > n {
                continue;
            }
            let inner = n - lpad - rpad;
            for loop_len in 3..=6usize {
                if inner < loop_len + 6 {
                    continue;
                }
                let rem = inner - loop_len;
                if !rem.is_multiple_of(2) {
                    continue;
                }
                let slen = rem / 2;
                if !(3..=8).contains(&slen) {
                    continue;
                }
                let mut pair_s = 0.0;
                let mut n_wc = 0usize;
                for i in 0..slen {
                    let b1 = var[lpad + i];
                    let b2 = var[n - rpad - 1 - i];
                    if is_canonical_pair(b1, b2) {
                        n_wc += 1;
                    }
                    pair_s += pair_cov_score(b1, b2);
                }
                if n_wc < 3 {
                    continue;
                }
                let mut prim = -type2_pen;
                if matches!(var[n - 1], 1 | 3) {
                    prim += 0.9; // Y48
                }
                let sec = (0.55 * pair_s).min(9.5);
                let tot = prim + sec;
                if tot > best_tot {
                    best_tot = tot;
                    best = VarArmEval {
                        prim,
                        sec,
                        stem_l: lpad,
                        stem_r: n - rpad,
                        stem_len: slen,
                    };
                }
            }
        }
    }
    best
}

#[derive(Clone, Copy)]
struct DArmEval {
    prim: f64,
    sec: f64,
    stem_len: usize,
    bridge_shift: usize, // 0 = canonical 1-nt B26; 1..2 = extended D-AC bridge (rare archaeal tRNAs)
    valid: bool,
}

const VAR_LEN_ORDER: [usize; 21] = [
    4, 5, 3, 6, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
];

/// Score a single D-arm core of length `n` (with shift already stripped).
#[inline]
fn score_d_core(darm: &[u8], is_sec_candidate: bool, p10_11: f64, min_score: f64) -> DArmEval {
    let n = darm.len();
    let max_stem = if is_sec_candidate { 6 } else { 4 };
    let min_stem = if is_sec_candidate { 3 } else { 2 };
    let mut best = DArmEval {
        prim: -100.0,
        sec: -100.0,
        stem_len: 3,
        bridge_shift: 0,
        valid: false,
    };
    let mut best_tot = min_score;

    if !is_sec_candidate {
        let p24_25 = p10_11 + score_pos24(darm[n - 2]) + score_pos25(darm[n - 1]);
        for slen in min_stem..=max_stem {
            if n < 2 * slen + 4 {
                continue;
            }
            let loop_len = n - 2 * slen;
            if !(5..=15).contains(&loop_len) {
                continue;
            }
            let mut sec = 0.0;
            let mut n_pairs = 0usize;
            for i in 0..slen {
                let b1 = darm[i];
                let b2 = darm[n - 1 - i];
                if is_canonical_pair(b1, b2) {
                    n_pairs += 1;
                }
                sec += pair_cov_score(b1, b2);
            }
            if n_pairs < 2 {
                continue;
            }
            let mut prim = (if slen == 2 { -1.8 } else { 0.0 }) + p24_25;
            if prim + sec + 13.15 <= best_tot {
                continue;
            }
            let a14_idx = 4.min(n - 1);
            let a14_alt = 3.min(n - 1);
            let s14 = score_pos14(darm[a14_idx]).max(score_pos14(darm[a14_alt]) - 0.5);
            prim += s14;
            if a14_idx + 1 < n {
                prim += score_pos15(darm[a14_idx + 1]);
            }
            let l_start = slen + 1;
            let l_end = n - slen;
            let mut gg_s = -3.0;
            if l_end > l_start + 1 {
                for j in l_start..(l_end - 1) {
                    if darm[j] == 2 && darm[j + 1] == 2 {
                        gg_s = 5.2;
                        break;
                    }
                    if darm[j] == 2 && gg_s < 1.0 {
                        gg_s = 1.0;
                    }
                }
            }
            prim += gg_s;
            if n > slen {
                prim += score_pos21(darm[n - slen - 1]);
            }
            if (7..=11).contains(&loop_len) {
                prim += 0.8;
            } else if loop_len == 6 || loop_len == 12 {
                prim += 0.2;
            } else {
                prim -= 1.0;
            }
            let tot = prim + sec;
            if tot > best_tot {
                best_tot = tot;
                best = DArmEval {
                    prim,
                    sec,
                    stem_len: slen,
                    bridge_shift: 0,
                    valid: true,
                };
            }
        }
        return best;
    }

    for slen in min_stem..=max_stem {
        if n < 2 * slen + 4 {
            continue;
        }
        let loop_len = n - 2 * slen;
        if !(4..=10).contains(&loop_len) {
            continue;
        }
        let mut sec = 0.0;
        let mut n_pairs = 0usize;
        for i in 0..slen {
            let b1 = darm[i];
            let b2 = darm[n - 1 - i];
            if is_canonical_pair(b1, b2) {
                n_pairs += 1;
            }
            sec += pair_cov_score(b1, b2);
        }
        if n_pairs < 2 {
            continue;
        }
        let mut prim = (if slen == 2 { -1.8 } else { 0.0 }) + score_pos10(darm[0]) * 0.5;
        if n_pairs >= 4 {
            prim += 3.5;
        }
        if (4..=6).contains(&loop_len) {
            prim += 2.0;
        }
        let tot = prim + sec;
        if tot > best_tot {
            best_tot = tot;
            best = DArmEval {
                prim,
                sec,
                stem_len: slen,
                bridge_shift: 0,
                valid: true,
            };
        }
    }
    best
}

#[derive(Clone)]
struct BestFold {
    total: f64,
    prim: f64,
    sec: f64,
    start: usize,      // 0-based within oriented buffer
    end_excl: usize,   // 0-based exclusive within oriented buffer
    acc_len: usize,    // 7 or 8
    d_len: usize,
    d_stem: usize,
    d_bridge_shift: usize,
    ac5_start: usize,  // relative to start
    ac3_start: usize,  // relative to start
    intron_rel_start: usize, // relative to start (0 if none)
    intron_rel_end: usize,   // exclusive relative to start (0 if none)
    var_start: usize,  // relative to start
    var_eval: VarArmEval,
    t_rel: usize,      // relative to start
}

/// Evaluate the best cloverleaf anchored at `t_pos` (0-based start of T-stem in an oriented 5'->3' slice).
fn eval_anchor_oriented(
    buf: &[u8],
    t_pos: usize,
    max_intron_len: usize,
    params: &ScoringParams,
    gcode: &GeneticCode,
    disable_pseudo: bool,
    score_cutoff: f64,
) -> Option<BestFold> {
    // Rigid 3' block: T5(5) + Tloop(7) + T3(5) + Acc3(7) = 24 nt (25 for 8bp SeC)
    if t_pos + 24 > buf.len() || t_pos < 40 {
        return None;
    }

    let t5 = &buf[t_pos..t_pos + 5];
    let tloop = &buf[t_pos + 5..t_pos + 12];
    let t3 = &buf[t_pos + 12..t_pos + 17];
    let acc3_7 = &buf[t_pos + 17..t_pos + 24];

    // T-arm score (computed once per anchor!)
    let mut t_sec = 0.0;
    let mut t_pairs = 0usize;
    for i in 0..5 {
        if is_canonical_pair(t5[i], t3[4 - i]) {
            t_pairs += 1;
        }
        t_sec += pair_cov_score(t5[i], t3[4 - i]);
    }
    if t_pairs < 2 {
        return None;
    }
    let t_prim = score_t_loop(tloop, params.a54_bonus) + score_t_stem_primary(t5, t3);

    // Lazy variable-arm cache: avoid evaluating 17 Type II hairpins on rejected anchors.
    let mut var_cache: [Option<VarArmEval>; 21] = [None; 21];

    let max_span = (72 + max_intron_len).min(t_pos);
    let min_span = 41usize;
    if max_span < min_span {
        return None;
    }

    let mut best: Option<BestFold> = None;
    let mut best_score = score_cutoff - 1.5; // slight margin before final rounding/tail

    let scale = params.score_scale * params.custom_cm_scale;
    let base_bias = params.primary_bias + params.secondary_bias;
    let t_tot = t_prim + t_sec;
    let max_var_tot = 5.5_f64.max(10.4 - params.type2_var_penalty);
    let intronless_ac_var_max = 21.85 + max_var_tot;
    let intron_ac_var_max = 24.05 + max_var_tot;
    const MAX_D_TOT: f64 = 30.5;
    const MAX_B26: f64 = 1.4;
    let mut need_raw = best_score / scale - base_bias - t_tot;

    // Pass 1: Standard 7-bp acceptor stem (Type I, Type II, and canonical 37/38 introns)
    for span in min_span..=max_span {
        let start = t_pos - span;
        let acc5 = &buf[start..start + 7];

        // Acceptor stem 7 bp (allow soft mismatch at 1:72 for initiator fMet C1:A72!)
        let mut acc_sec = 0.0;
        let mut acc_pairs = 0usize;
        for i in 0..7 {
            let b1 = acc5[i];
            let b2 = acc3_7[6 - i];
            if is_canonical_pair(b1, b2) {
                acc_pairs += 1;
                acc_sec += pair_cov_score(b1, b2);
            } else if i == 0 {
                acc_sec -= 0.4; // initiator Met C1:A72 or minor 5' wobble
            } else {
                acc_sec += pair_cov_score(b1, b2);
            }
        }
        if acc_pairs < 4 {
            continue;
        }
        let sep_prim = score_pos8(buf[start + 7]) + score_pos9(buf[start + 8]);
        let span_intron_min = if span > 75 {
            params.intron_open_penalty + params.intron_len_penalty * ((span - 75) as f64)
        } else {
            0.0
        };
        let ac_var_max = if span >= 48 {
            intron_ac_var_max
        } else {
            intronless_ac_var_max
        };
        let min_d_needed =
            need_raw - acc_sec - sep_prim + span_intron_min - MAX_B26 - ac_var_max - 0.05;
        if min_d_needed > MAX_D_TOT {
            continue;
        }

        let d_start = start + 9;
        let max_d_len = t_pos.saturating_sub(d_start + 18).min(22);
        if max_d_len < 12 {
            continue;
        }
        let p10_11 = score_pos10(buf[d_start]) + score_pos11(buf[d_start + 1]);
        // Evaluate each unique D-arm core ONCE instead of 3x across bridge shifts 0..=2.
        let mut core_evals: [DArmEval; 11] = [DArmEval {
            prim: -100.0,
            sec: -100.0,
            stem_len: 3,
            bridge_shift: 0,
            valid: false,
        }; 11];
        for core_len in 12..=max_d_len {
            core_evals[core_len - 12] = score_d_core(
                &buf[d_start..d_start + core_len],
                false,
                p10_11,
                min_d_needed,
            );
        }

        for d_len in 12..=max_d_len {
            let mut d_ev = core_evals[d_len - 12];
            let mut best_d_tot = if d_ev.valid {
                d_ev.prim + d_ev.sec
            } else {
                min_d_needed
            };
            if d_len >= 13 {
                let c1 = core_evals[d_len - 13];
                if c1.valid {
                    let p1 = c1.prim - 1.4;
                    let t1 = p1 + c1.sec;
                    if t1 > best_d_tot {
                        best_d_tot = t1;
                        d_ev = DArmEval {
                            prim: p1,
                            sec: c1.sec,
                            stem_len: c1.stem_len,
                            bridge_shift: 1,
                            valid: true,
                        };
                    }
                }
            }
            if d_len >= 14 {
                let c2 = core_evals[d_len - 14];
                if c2.valid {
                    let p2 = c2.prim - 2.8;
                    let t2 = p2 + c2.sec;
                    if t2 > best_d_tot {
                        d_ev = DArmEval {
                            prim: p2,
                            sec: c2.sec,
                            stem_len: c2.stem_len,
                            bridge_shift: 2,
                            valid: true,
                        };
                    }
                }
            }
            if !d_ev.valid {
                continue;
            }
            let b26_pos = d_start + d_len;
            let b26_prim = score_pos26(buf[b26_pos]);
            let ac5_abs = b26_pos + 1;
            let rem_needed = need_raw - acc_sec - sep_prim - d_ev.prim - d_ev.sec - b26_prim;
            if rem_needed + span_intron_min > ac_var_max + 0.05 {
                continue;
            }

            let base_prim_d = t_prim + sep_prim + d_ev.prim + b26_prim + params.primary_bias;
            let base_sec_d = t_sec + acc_sec + d_ev.sec + params.secondary_bias;
            let pre_no_ac_var = base_prim_d + base_sec_d;

            for (vi, &var_len) in VAR_LEN_ORDER.iter().enumerate() {
                if t_pos < var_len + 36 {
                    continue;
                }
                let ac3_end_abs = t_pos - var_len;
                if ac3_end_abs < ac5_abs + 17 {
                    continue;
                }
                let ac_span = ac3_end_abs - ac5_abs;

                // Only allow intronless (ac_span == 17) or canonical intron (ac_span >= 23 && <= 17 + max_intron_len)
                let intron_len = if ac_span == 17 {
                    0usize
                } else if ac_span >= 23 && ac_span <= 17 + max_intron_len {
                    ac_span - 17
                } else {
                    continue;
                };

                // Quick anticodon-loop filter for introns before computing AC-stem pairs
                let b32 = buf[ac5_abs + 5];
                let b33 = buf[ac5_abs + 6];
                let b37 = buf[ac5_abs + 10];
                let b38 = buf[ac3_end_abs - 6];
                if intron_len > 0 && (b33 != 3 || !matches!(b37, 0 | 2)) {
                    continue;
                }

                let ac5 = &buf[ac5_abs..ac5_abs + 5];
                let ac3 = &buf[ac3_end_abs - 5..ac3_end_abs];
                let mut ac_sec = 0.0;
                let mut ac_pairs = 0usize;
                for i in 0..5 {
                    if is_canonical_pair(ac5[i], ac3[4 - i]) {
                        ac_pairs += 1;
                    }
                    ac_sec += pair_cov_score(ac5[i], ac3[4 - i]);
                }
                if ac_pairs < 3 {
                    continue;
                }

                let mut ac_prim = score_pos32(b32)
                    + score_pos33(b33)
                    + score_pos37(b37)
                    + score_pos38(b38);

                let mut intron_pen = 0.0;
                if intron_len > 0 {
                    intron_pen =
                        params.intron_open_penalty + params.intron_len_penalty * (intron_len as f64);
                    // Exact upper-bound prune before anticodon-intron scan and var_arm eval
                    if (pre_no_ac_var + ac_prim + ac_sec + 2.2 - intron_pen + max_var_tot + 0.05) * scale <= best_score {
                        continue;
                    }
                    let intr_start = ac5_abs + 11;
                    let intr_end = ac3_end_abs - 6;
                    let mut max_ac_intr = 0usize;
                    if intr_end >= intr_start + 3 {
                        for k in intr_start..=(intr_end - 3) {
                            let mut m = 0usize;
                            if is_canonical_pair(buf[ac5_abs + 7], buf[k + 2]) {
                                m += 1;
                            }
                            if is_canonical_pair(buf[ac5_abs + 8], buf[k + 1]) {
                                m += 1;
                            }
                            if is_canonical_pair(buf[ac5_abs + 9], buf[k]) {
                                m += 1;
                            }
                            if m > max_ac_intr {
                                max_ac_intr = m;
                            }
                        }
                    }
                    if max_ac_intr == 3 {
                        ac_prim += 2.2;
                    } else if max_ac_intr == 2 {
                        ac_prim += 0.8;
                    }
                } else if (pre_no_ac_var + ac_prim + ac_sec + max_var_tot + 0.05) * scale <= best_score {
                    continue;
                }

                let var_ev = match var_cache[vi] {
                    Some(ev) => ev,
                    None => {
                        let ev = score_var_arm(&buf[t_pos - var_len..t_pos], params.type2_var_penalty);
                        var_cache[vi] = Some(ev);
                        ev
                    }
                };
                if var_len > 6 && var_ev.stem_len < 3 {
                    continue;
                }

                let prim = (base_prim_d + ac_prim + var_ev.prim - intron_pen) * scale;
                let sec = (base_sec_d + ac_sec + var_ev.sec) * scale;
                let total = prim + sec;

                if total > best_score {
                    best_score = total;
                    need_raw = best_score / scale - base_bias - t_tot;
                    let tail_end = compute_tail_end(buf, t_pos + 24, params.allow_genomic_cca);
                    let (irel_s, irel_e) = if intron_len > 0 {
                        (ac5_abs + 11 - start, ac3_end_abs - 6 - start)
                    } else {
                        (0, 0)
                    };
                    best = Some(BestFold {
                        total,
                        prim,
                        sec,
                        start,
                        end_excl: tail_end,
                        acc_len: 7,
                        d_len,
                        d_stem: d_ev.stem_len,
                        d_bridge_shift: d_ev.bridge_shift,
                        ac5_start: ac5_abs - start,
                        ac3_start: ac3_end_abs - 5 - start,
                        intron_rel_start: irel_s,
                        intron_rel_end: irel_e,
                        var_start: t_pos - var_len - start,
                        var_eval: var_ev,
                        t_rel: t_pos - start,
                    });
                }
            }
        }
    }

    // Pass 2: Selenocysteine (SeC) 8-bp acceptor + 5-6bp D-stem + long variable arm + TCA anticodon
    if t_pos + 25 <= buf.len() {
        let acc3_8 = &buf[t_pos + 17..t_pos + 25];
        let sec_min_span = 54usize;
        let sec_max_span = 80usize.min(t_pos);
        for span in sec_min_span..=sec_max_span {
            let start = t_pos - span;
            let acc5 = &buf[start..start + 8];
            let mut acc_sec = 0.0;
            let mut acc_pairs = 0usize;
            for i in 0..8 {
                if is_canonical_pair(acc5[i], acc3_8[7 - i]) {
                    acc_pairs += 1;
                }
                acc_sec += pair_cov_score(acc5[i], acc3_8[7 - i]);
            }
            if acc_pairs < 6 {
                continue;
            }
            let sep_prim = score_pos8(buf[start + 8]) * 0.6 + score_pos9(buf[start + 9]) * 0.4;
            for d_len in 14..=20usize {
                if start + 10 + d_len + 27 > t_pos {
                    continue;
                }
                let ac5_abs = start + 10 + d_len + 1;
                let ac3_end_abs = ac5_abs + 17;
                if ac3_end_abs + 12 > t_pos {
                    continue;
                }
                let var_len = t_pos - ac3_end_abs;
                if !(12..=26).contains(&var_len) {
                    continue;
                }
                // Check anticodon == TCA (3, 1, 0) BEFORE expensive D-arm evaluation
                if !(buf[ac5_abs + 7] == 3 && buf[ac5_abs + 8] == 1 && buf[ac5_abs + 9] == 0) {
                    continue;
                }
                let ac5 = &buf[ac5_abs..ac5_abs + 5];
                let ac3 = &buf[ac3_end_abs - 5..ac3_end_abs];
                let mut ac_sec = 0.0;
                let mut ac_pairs = 0usize;
                for i in 0..5 {
                    if is_canonical_pair(ac5[i], ac3[4 - i]) {
                        ac_pairs += 1;
                    }
                    ac_sec += pair_cov_score(ac5[i], ac3[4 - i]);
                }
                if ac_pairs < 4 {
                    continue;
                }
                let d_ev = score_d_core(&buf[start + 10..start + 10 + d_len], true, 0.0, -1e9);
                if !d_ev.valid {
                    continue;
                }
                let var_ev = score_var_arm(&buf[ac3_end_abs..t_pos], params.type2_var_penalty);
                if var_ev.stem_len < 4 {
                    continue;
                }
                let ac_prim = score_pos32(buf[ac5_abs + 5])
                    + score_pos33(buf[ac5_abs + 6])
                    + score_pos37(buf[ac5_abs + 10])
                    + score_pos38(buf[ac3_end_abs - 6]);
                let prim = (t_prim + sep_prim + d_ev.prim + ac_prim + var_ev.prim
                    + params.sec_bonus
                    + params.primary_bias)
                    * scale;
                let sec = (t_sec + acc_sec + d_ev.sec + ac_sec + var_ev.sec + params.secondary_bias)
                    * scale;
                let total = prim + sec;
                if total > best_score {
                    best_score = total;
                    let tail_end = t_pos + 25;
                    best = Some(BestFold {
                        total,
                        prim,
                        sec,
                        start,
                        end_excl: tail_end,
                        acc_len: 8,
                        d_len,
                        d_stem: d_ev.stem_len,
                        d_bridge_shift: 0,
                        ac5_start: ac5_abs - start,
                        ac3_start: ac3_end_abs - 5 - start,
                        intron_rel_start: 0,
                        intron_rel_end: 0,
                        var_start: ac3_end_abs - start,
                        var_eval: var_ev,
                        t_rel: t_pos - start,
                    });
                }
            }
        }
    }

    let _ = (gcode, disable_pseudo);
    best
}

fn compute_tail_end(buf: &[u8], acc3_end: usize, allow_genomic_cca: bool) -> usize {
    let mut end_excl = (acc3_end + 1).min(buf.len()); // include discriminator base N73
    if allow_genomic_cca
        && end_excl + 3 <= buf.len()
        && buf[end_excl] == 1
        && buf[end_excl + 1] == 1
        && buf[end_excl + 2] == 0
    {
        end_excl += 3; // include genomically encoded CCA
    }
    end_excl
}

fn build_hit_from_fold(
    buf: &[u8],
    fold: &BestFold,
    buf_origin: usize,
    seq_len: usize,
    is_forward: bool,
    gcode: &GeneticCode,
    disable_pseudo: bool,
) -> TrnaHit {
    let tlen = fold.end_excl - fold.start;
    let slice = &buf[fold.start..fold.end_excl];

    // Build secondary structure string (`.` / `>` / `<`)
    let mut st = vec![b'.'; tlen];
    let acc3_rel = fold.t_rel + 17;
    // Acceptor stem
    for i in 0..fold.acc_len {
        let p5 = i;
        let p3 = acc3_rel + fold.acc_len - 1 - i;
        if p3 < tlen && is_canonical_pair(slice[p5], slice[p3]) {
            st[p5] = b'>';
            st[p3] = b'<';
        }
    }
    // D-stem
    let d_start = fold.acc_len + 2;
    let d_end = d_start + fold.d_len - fold.d_bridge_shift;
    for i in 0..fold.d_stem {
        let p5 = d_start + i;
        let p3 = d_end - 1 - i;
        if p3 < tlen && is_canonical_pair(slice[p5], slice[p3]) {
            st[p5] = b'>';
            st[p3] = b'<';
        }
    }
    // Anticodon stem
    for i in 0..5 {
        let p5 = fold.ac5_start + i;
        let p3 = fold.ac3_start + 4 - i;
        if p3 < tlen && is_canonical_pair(slice[p5], slice[p3]) {
            st[p5] = b'>';
            st[p3] = b'<';
        }
    }
    // Variable arm stem (Type II)
    if fold.var_eval.stem_len >= 3 {
        for i in 0..fold.var_eval.stem_len {
            let p5 = fold.var_start + fold.var_eval.stem_l + i;
            let p3 = fold.var_start + fold.var_eval.stem_r - 1 - i;
            if p3 < tlen && is_canonical_pair(slice[p5], slice[p3]) {
                st[p5] = b'>';
                st[p3] = b'<';
            }
        }
    }
    // T-stem
    for i in 0..5 {
        let p5 = fold.t_rel + i;
        let p3 = fold.t_rel + 16 - i;
        if p3 < tlen && is_canonical_pair(slice[p5], slice[p3]) {
            st[p5] = b'>';
            st[p3] = b'<';
        }
    }

    // Build display sequence (lowercase intron bases, matching tRNAscan-SE .struct format)
    let mut seq_bytes = Vec::with_capacity(tlen);
    for (idx, &b) in slice.iter().enumerate() {
        let ch = decode_base(b);
        if fold.intron_rel_end > fold.intron_rel_start
            && idx >= fold.intron_rel_start
            && idx < fold.intron_rel_end
        {
            seq_bytes.push(ch.to_ascii_lowercase());
        } else {
            seq_bytes.push(ch);
        }
    }

    let ac_rel = fold.ac5_start + 7;
    let ac_bytes = [
        decode_base(slice[ac_rel]),
        decode_base(slice[ac_rel + 1]),
        decode_base(slice[ac_rel + 2]),
    ];
    let anticodon = String::from_utf8_lossy(&ac_bytes).to_string();
    let mut trna_type = gcode.isotype_for_anticodon(&anticodon);

    // Pseudogene check (Lowe & Eddy 1997): total < 55.0 and (primary < 10.0 or secondary < 5.0)
    let is_pseudo = !disable_pseudo
        && fold.total < 55.0
        && (fold.prim < 10.0 || fold.sec < 5.0)
        && !trna_type.starts_with("SeC");
    if is_pseudo {
        trna_type = "Pseudo".to_string();
    }

    // Map oriented buffer coordinates back to 1-based genomic coordinates
    let (begin, end, g_start, g_end_excl, ac_g_beg, ac_g_end, intr_g_beg, intr_g_end) =
        if is_forward {
            let gs = buf_origin + fold.start;
            let ge = buf_origin + fold.end_excl; // exclusive
            let b1 = gs + 1;
            let e1 = ge;
            let ab = gs + ac_rel + 1;
            let ae = ab + 2;
            let (ib, ie) = if fold.intron_rel_end > fold.intron_rel_start {
                (gs + fold.intron_rel_start + 1, gs + fold.intron_rel_end)
            } else {
                (0, 0)
            };
            (b1, e1, gs, ge, ab, ae, ib, ie)
        } else {
            // Oriented reverse-complement buffer index `k` corresponds to genomic index `buf_origin - k`
            // (where buf_origin is the highest 0-based genomic index in the reversed slice).
            let hi_g = buf_origin - fold.start; // highest 0-based genomic coord (5' end on - strand)
            let lo_g = buf_origin - (fold.end_excl - 1); // lowest 0-based genomic coord (3' end on - strand)
            let b1 = hi_g + 1;
            let e1 = lo_g + 1;
            let ab = hi_g + 1 - ac_rel;
            let ae = ab - 2;
            let (ib, ie) = if fold.intron_rel_end > fold.intron_rel_start {
                (
                    hi_g + 1 - fold.intron_rel_start,
                    hi_g + 1 - (fold.intron_rel_end - 1),
                )
            } else {
                (0, 0)
            };
            let _ = seq_len;
            (b1, e1, lo_g, hi_g + 1, ab, ae, ib, ie)
        };

    let (intron_local_start, intron_local_end) = if fold.intron_rel_end > fold.intron_rel_start {
        (fold.intron_rel_start + 1, fold.intron_rel_end)
    } else {
        (0, 0)
    };

    TrnaHit {
        begin,
        end,
        is_forward,
        g_start,
        g_end_excl,
        trna_type,
        anticodon,
        ac_local_start: ac_rel + 1,
        ac_local_end: ac_rel + 3,
        ac_genomic_begin: ac_g_beg,
        ac_genomic_end: ac_g_end,
        intron_begin: intr_g_beg,
        intron_end: intr_g_end,
        intron_local_start,
        intron_local_end,
        total_score: fold.total,
        primary_score: fold.prim,
        secondary_score: fold.sec,
        is_pseudo,
        seq_display: String::from_utf8_lossy(&seq_bytes).to_string(),
        struct_str: String::from_utf8_lossy(&st).to_string(),
    }
}

/// Evaluate all Stage 1 flagged 64-bp blocks on one contig and return non-overlapping,
/// deterministically ordered tRNA hits + candidate count.
pub fn evaluate_contig_blocks(
    enc: &[u8],
    flags: &[u8],
    max_intron_len: usize,
    score_cutoff: f64,
    params: &ScoringParams,
    gcode: &GeneticCode,
    disable_pseudo: bool,
) -> (Vec<TrnaHit>, usize) {
    let seq_len = enc.len();
    if seq_len < 60 || flags.is_empty() {
        return (Vec::new(), 0);
    }

    let left_ctx = 84 + max_intron_len;
    let right_ctx = 36usize;
    let mut rev_buf: Vec<u8> = Vec::with_capacity(left_ctx + right_ctx + 16);
    let mut raw_hits: Vec<TrnaHit> = Vec::new();
    let mut candidates = 0usize;

    let max_p = seq_len.saturating_sub(11);

    for (blk, &fl) in flags.iter().enumerate() {
        if fl == 0 {
            continue;
        }
        let p_start = blk * 64;
        if p_start > max_p {
            break;
        }
        let p_end = (p_start + 64).min(max_p + 1);

        // Forward strand (+)
        if (fl & 1) != 0 {
            for p in p_start..p_end {
                let bf = eval_b_box_fwd(enc, p);
                if bf < params.b_prefilter {
                    continue;
                }
                let t_arm = bf + eval_t_stem_local(enc, p);
                if t_arm < params.t_arm_thresh {
                    continue;
                }
                if p < 3 {
                    continue;
                }
                candidates += 1;
                let t_pos = p - 3;
                let win_lo = t_pos.saturating_sub(left_ctx);
                let win_hi = (t_pos + right_ctx).min(seq_len);
                let local_t = t_pos - win_lo;
                if let Some(fold) = eval_anchor_oriented(
                    &enc[win_lo..win_hi],
                    local_t,
                    max_intron_len,
                    params,
                    gcode,
                    disable_pseudo,
                    score_cutoff,
                ) {
                    if fold.total >= score_cutoff {
                        raw_hits.push(build_hit_from_fold(
                            &enc[win_lo..win_hi],
                            &fold,
                            win_lo,
                            seq_len,
                            true,
                            gcode,
                            disable_pseudo,
                        ));
                    }
                }
            }
        }

        // Reverse strand (-)
        if (fl & 2) != 0 {
            for p in p_start..p_end {
                let br = eval_b_box_rev(enc, p);
                if br < params.b_prefilter {
                    continue;
                }
                let t_arm = br + eval_t_stem_local(enc, p);
                if t_arm < params.t_arm_thresh {
                    continue;
                }
                if p + 13 >= seq_len {
                    continue;
                }
                candidates += 1;
                // On '-' strand, Sprinzl 49 (start of T-stem) is at genomic index t_end_g = p + 13.
                // 5' upstream is larger genomic coords up to t_end_g + left_ctx.
                // 3' downstream is smaller genomic coords down to t_end_g - right_ctx.
                let t_end_g = p + 13;
                let win_hi_incl = (t_end_g + left_ctx).min(seq_len - 1);
                let win_lo = t_end_g.saturating_sub(right_ctx);
                let wlen = win_hi_incl - win_lo + 1;
                rev_buf.clear();
                rev_buf.reserve(wlen);
                for g in (win_lo..=win_hi_incl).rev() {
                    rev_buf.push(complement_enc(enc[g]));
                }
                let local_t = win_hi_incl - t_end_g;
                if let Some(fold) = eval_anchor_oriented(
                    &rev_buf,
                    local_t,
                    max_intron_len,
                    params,
                    gcode,
                    disable_pseudo,
                    score_cutoff,
                ) {
                    if fold.total >= score_cutoff {
                        raw_hits.push(build_hit_from_fold(
                            &rev_buf,
                            &fold,
                            win_hi_incl,
                            seq_len,
                            false,
                            gcode,
                            disable_pseudo,
                        ));
                    }
                }
            }
        }
    }

    // Deterministic overlap resolution: sort by score desc, then coords
    raw_hits.sort_by(|a, b| {
        b.total_score
            .total_cmp(&a.total_score)
            .then_with(|| a.g_start.cmp(&b.g_start))
            .then_with(|| a.g_end_excl.cmp(&b.g_end_excl))
            .then_with(|| b.is_forward.cmp(&a.is_forward))
    });

    let mut kept: Vec<TrnaHit> = Vec::new();
    for h in raw_hits {
        let mut overlaps = false;
        for k in &kept {
            let ov_lo = h.g_start.max(k.g_start);
            let ov_hi = h.g_end_excl.min(k.g_end_excl);
            if ov_hi > ov_lo {
                let ov = ov_hi - ov_lo;
                if h.is_forward == k.is_forward {
                    if ov >= 10 {
                        overlaps = true;
                        break;
                    }
                } else {
                    let min_len = (h.g_end_excl - h.g_start).min(k.g_end_excl - k.g_start);
                    if ov * 10 >= min_len * 4 {
                        overlaps = true;
                        break;
                    }
                }
            }
        }
        if !overlaps {
            kept.push(h);
        }
    }

    // Exact tRNAscan-SE output sort order: '+' strand ascending, then '-' strand descending
    kept.sort_by(|a, b| {
        b.is_forward
            .cmp(&a.is_forward)
            .then_with(|| {
                if a.is_forward {
                    a.begin.cmp(&b.begin)
                } else {
                    b.begin.cmp(&a.begin)
                }
            })
            .then_with(|| a.end.cmp(&b.end))
    });

    (kept, candidates)
}
