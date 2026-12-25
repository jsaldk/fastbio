use crate::params::{encode_seq, pair_type_raw, EnergyParams, FoldConfig, REV_PAIR};
use crate::simd::INF;

pub struct EvalResult {
    pub energy_dcal: i32,
    pub verbose_lines: Vec<String>,
}

/// Parse dot-bracket string into partner table (`usize::MAX` for unpaired).
pub fn parse_dot_bracket(db: &str) -> Result<Vec<usize>, String> {
    let bytes = db.as_bytes();
    let n = bytes.len();
    let mut pt = vec![usize::MAX; n];
    let mut stack = Vec::new();
    for (i, &c) in bytes.iter().enumerate() {
        match c {
            b'.' => {}
            b'(' => stack.push(i),
            b')' => {
                let open = stack
                    .pop()
                    .ok_or_else(|| format!("unmatched ')' at position {}", i + 1))?;
                pt[open] = i;
                pt[i] = open;
            }
            other => {
                return Err(format!(
                    "invalid structure character '{}' at position {}",
                    other as char,
                    i + 1
                ));
            }
        }
    }
    if let Some(open) = stack.pop() {
        return Err(format!("unmatched '(' at position {}", open + 1));
    }
    Ok(pt)
}

fn base_pair_str(seq: &[u8], i: usize, j: usize) -> String {
    let c1 = seq[i] as char;
    let c2 = seq[j] as char;
    format!("{c1}{c2}")
}

/// Optimal dangles=1 assignment for a linear list of stems `stems = [(p, q, t), ...]`
/// inside `[lo, hi]` (inclusive) where `lo..hi` are unpaired except for the stems.
/// If `is_ml`, uses `mismatch_m` and adds `ml_intern` per stem; else `mismatch_ext`.
fn best_d1_stems(
    seq: &[u8],
    params: &EnergyParams,
    stems: &[(usize, usize, u8)],
    lo: usize,
    hi: usize,
    is_ml: bool,
    closing_d5_base: Option<u8>, // for circular/ML closing stem if needed
) -> i32 {
    let _ = closing_d5_base;
    let m = stems.len();
    if m == 0 {
        return 0;
    }
    // DP over stems 0..m:
    // dp0 = best energy up to stem s where the base immediately after stem s (q_s + 1) was NOT used by stem s
    // dp1 = best energy up to stem s where base q_s + 1 WAS used as 3' dangle/mismatch by stem s
    let mut dp0 = 0i32;
    let mut dp1 = INF;

    for idx in 0..m {
        let (p, q, t) = stems[idx];
        let base_e = (if is_ml { params.ml_intern } else { 0 })
            + if t > 2 { params.terminal_au } else { 0 };

        // Check if p - 1 is free (in [lo..hi] and not paired to previous stem)
        let prev_q = if idx > 0 { Some(stems[idx - 1].1) } else { None };
        let has_left_unpaired = p > lo && prev_q.is_none_or(|pq| p > pq + 1);
        let left_shared_with_prev_d3 = prev_q.is_some_and(|pq| p == pq + 2);
        let s5 = if has_left_unpaired { seq[p - 1] as usize } else { 0 };

        let next_p = if idx + 1 < m { Some(stems[idx + 1].0) } else { None };
        let has_right_unpaired = q < hi && next_p.is_none_or(|np| q + 1 < np);
        let s3 = if has_right_unpaired { seq[q + 1] as usize } else { 0 };

        let d5 = if s5 != 0 { params.dangle5[t as usize][s5] } else { 0 };
        let d3 = if s3 != 0 { params.dangle3[t as usize][s3] } else { 0 };
        let mm = if s5 != 0 && s3 != 0 {
            if is_ml {
                params.mismatch_m[t as usize][s5][s3]
            } else {
                params.mismatch_ext[t as usize][s5][s3]
            }
        } else {
            INF
        };

        // Incoming state when we do NOT use s5: min(dp0, dp1)
        let in_no_left = dp0.min(dp1);
        // Incoming state when we DO use s5:
        // If left_shared_with_prev_d3 (exactly 1 unpaired base between prev_q and p), we CANNOT come from dp1!
        let in_use_left = if left_shared_with_prev_d3 { dp0 } else { in_no_left };

        // Transition to new_dp0 (do NOT use s3):
        let mut ndp0 = in_no_left + base_e;
        if s5 != 0 {
            ndp0 = ndp0.min(in_use_left + base_e + d5);
        }

        // Transition to new_dp1 (DO use s3):
        let mut ndp1 = INF;
        if s3 != 0 {
            ndp1 = ndp1.min(in_no_left + base_e + d3);
            if s5 != 0 && mm < INF {
                ndp1 = ndp1.min(in_use_left + base_e + mm);
            }
        }
        dp0 = ndp0;
        dp1 = ndp1;
    }
    dp0.min(dp1)
}

/// Optimal dangles=1 assignment for a multiloop with closing stem `(i, j)` (pair type `rt = rev(pair(i, j))`)
/// and inner stems `stems = [(p, q, t), ...]` inside `[i+1 .. j-1]`.
fn best_d1_multiloop(
    seq: &[u8],
    params: &EnergyParams,
    i: usize,
    j: usize,
    rt: u8,
    stems: &[(usize, usize, u8)],
) -> i32 {
    let base_close = params.ml_closing
        + params.ml_intern
        + if rt > 2 { params.terminal_au } else { 0 };

    // Try all 4 dangle choices for the closing stem (i, j) (using i+1 as 3'-dangle of closing, j-1 as 5'-dangle of closing):
    let first_p = stems[0].0;
    let last_q = stems[stems.len() - 1].1;
    let can_3 = first_p > i + 1;
    let can_5 = last_q < j - 1;
    let s3_c = if can_3 { seq[i + 1] as usize } else { 0 };
    let s5_c = if can_5 { seq[j - 1] as usize } else { 0 };

    let mut best = INF;
    // 1) closing uses neither
    best = best.min(base_close + best_d1_stems(seq, params, stems, i + 1, j - 1, true, None));
    // 2) closing uses 3' (i+1)
    if can_3 {
        let e = base_close
            + params.dangle3[rt as usize][s3_c]
            + best_d1_stems(seq, params, stems, i + 2, j - 1, true, None);
        best = best.min(e);
    }
    // 3) closing uses 5' (j-1)
    if can_5 {
        let e = base_close
            + params.dangle5[rt as usize][s5_c]
            + best_d1_stems(seq, params, stems, i + 1, j - 2, true, None);
        best = best.min(e);
    }
    // 4) closing uses both (mismatchM[rt][s5_c][s3_c])
    if can_3 && can_5 {
        let e = base_close
            + params.mismatch_m[rt as usize][s5_c][s3_c]
            + best_d1_stems(seq, params, stems, i + 2, j - 2, true, None);
        best = best.min(e);
    }
    best
}

/// Optimal dangles=1 assignment for a circular multiloop of >= 3 exterior stems wrapping around 0..n-1.
fn best_d1_circ_multiloop(
    seq: &[u8],
    params: &EnergyParams,
    stems: &[(usize, usize, u8)],
) -> i32 {
    let n = seq.len();
    let m = stems.len();
    // Unroll circularly by fixing whether stem m-1 uses its 3' dangle (base (q_{m-1}+1)%n)
    // and whether stem 0 uses its 5' dangle (base (p_0+n-1)%n).
    // Even cleaner: rotate sequence by placing cut right before stem 0!
    // Gap between stem m-1 and stem 0 has length g = (p_0 + n - q_{m-1} - 1) % n.
    let gap_last = (stems[0].0 + n - stems[m - 1].1 - 1) % n;
    let s5_0 = if gap_last >= 1 { seq[(stems[0].0 + n - 1) % n] as usize } else { 0 };
    let s3_last = if gap_last >= 1 { seq[(stems[m - 1].1 + 1) % n] as usize } else { 0 };

    // Try 2 initial states for whether last stem used its 3' dangle (only matters if gap_last == 1!)
    // Actually enumerate (first_uses_5, last_uses_3): forbidden if gap_last == 0 or (gap_last == 1 && first_uses_5 && last_uses_3)
    let mut best = INF;
    for first_u5 in [false, true] {
        if first_u5 && gap_last == 0 {
            continue;
        }
        for last_u3 in [false, true] {
            if last_u3 && gap_last == 0 {
                continue;
            }
            if gap_last == 1 && first_u5 && last_u3 {
                continue;
            }
            let mut dp0 = INF;
            let mut dp1 = INF;
            for idx in 0..m {
                let (p, q, t) = stems[idx];
                let base_e = params.ml_intern + if t > 2 { params.terminal_au } else { 0 };
                let s5 = if idx == 0 {
                    if first_u5 { s5_0 } else { 0 }
                } else {
                    let pq = stems[idx - 1].1;
                    if p > pq + 1 { seq[p - 1] as usize } else { 0 }
                };
                let left_shared = idx > 0 && p == stems[idx - 1].1 + 2;
                let s3 = if idx + 1 == m {
                    if last_u3 { s3_last } else { 0 }
                } else {
                    let np = stems[idx + 1].0;
                    if q + 1 < np { seq[q + 1] as usize } else { 0 }
                };
                let d5 = if s5 != 0 { params.dangle5[t as usize][s5] } else { 0 };
                let d3 = if s3 != 0 { params.dangle3[t as usize][s3] } else { 0 };
                let mm = if s5 != 0 && s3 != 0 {
                    params.mismatch_m[t as usize][s5][s3]
                } else {
                    INF
                };

                if idx == 0 {
                    if first_u5 {
                        dp0 = base_e + d5;
                        dp1 = if s3 != 0 && mm < INF { base_e + mm } else { INF };
                    } else {
                        dp0 = base_e;
                        dp1 = if s3 != 0 { base_e + d3 } else { INF };
                    }
                } else if idx + 1 == m {
                    let in_no = dp0.min(dp1);
                    let in_left = if left_shared { dp0 } else { in_no };
                    let mut val = INF;
                    if last_u3 {
                        val = val.min(in_no + base_e + d3);
                        if s5 != 0 && mm < INF {
                            val = val.min(in_left + base_e + mm);
                        }
                    } else {
                        val = val.min(in_no + base_e);
                        if s5 != 0 {
                            val = val.min(in_left + base_e + d5);
                        }
                    }
                    best = best.min(params.ml_closing + val);
                } else {
                    let in_no = dp0.min(dp1);
                    let in_left = if left_shared { dp0 } else { in_no };
                    let mut ndp0 = in_no + base_e;
                    if s5 != 0 {
                        ndp0 = ndp0.min(in_left + base_e + d5);
                    }
                    let mut ndp1 = INF;
                    if s3 != 0 {
                        ndp1 = ndp1.min(in_no + base_e + d3);
                        if s5 != 0 && mm < INF {
                            ndp1 = ndp1.min(in_left + base_e + mm);
                        }
                    }
                    dp0 = ndp0;
                    dp1 = ndp1;
                }
            }
        }
    }
    best
}

pub fn eval_structure(
    seq_str: &str,
    db_str: &str,
    params: &EnergyParams,
    cfg: &FoldConfig,
    verbose: bool,
) -> Result<EvalResult, String> {
    if seq_str.len() != db_str.len() {
        return Err(format!(
            "Structure and sequence differ in length ({} vs. {})",
            db_str.len(),
            seq_str.len()
        ));
    }
    let n = seq_str.len();
    let seq_raw = seq_str.as_bytes();
    let seq = encode_seq(seq_raw);
    let pt = parse_dot_bracket(db_str)?;
    let mut verbose_lines = Vec::new();

    // Collect top-level (exterior) stems
    let mut ext_stems: Vec<(usize, usize, u8)> = Vec::new();
    let mut k = 0usize;
    while k < n {
        if pt[k] != usize::MAX && pt[k] > k {
            let j = pt[k];
            let t = pair_type_raw(seq[k], seq[j]);
            ext_stems.push((k, j, t));
            k = j + 1;
        } else {
            k += 1;
        }
    }

    let mut total = 0i32;

    // Recursive helper evaluating loop closed by (i, j)
    #[allow(clippy::too_many_arguments)]
    fn eval_loop(
        i: usize,
        j: usize,
        seq_raw: &[u8],
        seq: &[u8],
        pt: &[usize],
        params: &EnergyParams,
        cfg: &FoldConfig,
        verbose: bool,
        vlines: &mut Vec<String>,
    ) -> i32 {
        let t = pair_type_raw(seq[i], seq[j]);
        // Find direct children inside (i, j)
        let mut children: Vec<(usize, usize, u8)> = Vec::new();
        let mut k = i + 1;
        let mut unpaired = 0usize;
        while k < j {
            if pt[k] != usize::MAX && pt[k] > k {
                let q = pt[k];
                children.push((k, q, pair_type_raw(seq[k], seq[q])));
                k = q + 1;
            } else {
                unpaired += 1;
                k += 1;
            }
        }
        let loop_e = if children.is_empty() {
            let e = if t == 0 {
                // Non-canonical hairpin pair fallback
                let size = j - i - 1;
                let base = if size <= 30 {
                    params.hairpin[size]
                } else {
                    params.hairpin[30] + (params.lxc * ((size as f64) / 30.0).ln()) as i32
                };
                base + params.terminal_au
            } else {
                params.e_hairpin(seq, i, j, t, cfg.no_tetra)
            };
            if verbose {
                vlines.push(format!(
                    "Hairpin  loop ({:3},{:3}) {:2}              : {:5}",
                    i + 1,
                    j + 1,
                    base_pair_str(seq_raw, i, j),
                    e
                ));
            }
            e
        } else if children.len() == 1 {
            let (p, q, t2) = children[0];
            let u1 = p - i - 1;
            let u2 = j - q - 1;
            let e = if t == 0 || t2 == 0 {
                // Non-canonical interior loop approximation (matches ViennaRNA non-pair type 7 penalty)
                let usum = u1 + u2;
                let diff = u1.abs_diff(u2) as i32;
                if usum == 0 {
                    0
                } else if u1 == 0 || u2 == 0 {
                    params.bulge[usum.min(30)] + params.terminal_au
                } else {
                    params.internal[usum.min(30)] + (diff * params.ninio).min(params.max_ninio)
                }
            } else {
                params.e_loop_int(
                    t,
                    t2,
                    u1,
                    u2,
                    seq[i + 1],
                    seq[j - 1],
                    seq[p - 1],
                    seq[q + 1],
                )
            };
            if verbose {
                vlines.push(format!(
                    "Interior loop ({:3},{:3}) {:2}; ({:3},{:3}) {:2}: {:5}",
                    i + 1,
                    j + 1,
                    base_pair_str(seq_raw, i, j),
                    p + 1,
                    q + 1,
                    base_pair_str(seq_raw, p, q),
                    e
                ));
            }
            e
        } else {
            // Multiloop
            let rt = REV_PAIR[t as usize];
            let e = if cfg.dangles == 1 {
                best_d1_multiloop(seq, params, i, j, rt, &children)
                    + (unpaired as i32) * params.ml_base
            } else {
                let mut sum = params.ml_closing
                    + params.e_ml_stem_d02(rt, seq[j - 1], seq[i + 1], cfg.dangles)
                    + (unpaired as i32) * params.ml_base;
                for &(p, q, ct) in &children {
                    sum += params.e_ml_stem_d02(ct, seq[p - 1], seq[q + 1], cfg.dangles);
                }
                sum
            };
            if verbose {
                vlines.push(format!(
                    "Multi    loop ({:3},{:3}) {:2}              : {:5}",
                    i + 1,
                    j + 1,
                    base_pair_str(seq_raw, i, j),
                    e
                ));
            }
            e
        };

        let mut sub = loop_e;
        for &(p, q, _) in &children {
            sub += eval_loop(p, q, seq_raw, seq, pt, params, cfg, verbose, vlines);
        }
        sub
    }

    // Evaluate exterior loop
    let ext_e = if cfg.circ {
        if ext_stems.is_empty() {
            0
        } else if ext_stems.len() == 1 {
            let (i, j, t) = ext_stems[0];
            let rt = REV_PAIR[t as usize];
            params.e_hairpin_circ(&seq, i, j, rt, cfg.no_tetra)
        } else if ext_stems.len() == 2 {
            // Circular 2-stem exterior loop is an interior loop between outer=rev(stem0) and inner=stem1!
            let (i1, j1, t1) = ext_stems[0];
            let (i2, j2, t2) = ext_stems[1];
            let rt1 = REV_PAIR[t1 as usize];
            let u1 = i2 - j1 - 1;
            let u2 = (n - 1 - j2) + i1;
            params.e_loop_int(
                rt1,
                t2,
                u1,
                u2,
                seq[(j1 + 1) % n],
                seq[(i1 + n - 1) % n],
                seq[(i2 + n - 1) % n],
                seq[(j2 + 1) % n],
            )
        } else {
            // Circular multiloop with >= 3 stems
            let paired_span: usize = ext_stems.iter().map(|&(p, q, _)| q - p + 1).sum();
            let unpaired = n - paired_span;
            if cfg.dangles == 1 {
                best_d1_circ_multiloop(&seq, params, &ext_stems)
                    + (unpaired as i32) * params.ml_base
            } else {
                let mut sum = params.ml_closing + (unpaired as i32) * params.ml_base;
                for &(p, q, ct) in &ext_stems {
                    let s5 = seq[(p + n - 1) % n];
                    let s3 = seq[(q + 1) % n];
                    sum += params.e_ml_stem_d02(ct, s5, s3, cfg.dangles);
                }
                sum
            }
        }
    } else if ext_stems.is_empty() {
        0
    } else if cfg.dangles == 1 {
        best_d1_stems(&seq, params, &ext_stems, 0, n - 1, false, None)
    } else {
        let mut sum = 0i32;
        for &(p, q, ct) in &ext_stems {
            let s5 = if p > 0 { seq[p - 1] } else { 0 };
            let s3 = if q + 1 < n { seq[q + 1] } else { 0 };
            sum += params.e_ext_stem_d02(ct, s5, s3, cfg.dangles);
        }
        sum
    };

    if !cfg.circ && verbose {
        verbose_lines.push(format!("External loop                           : {:5}", ext_e));
    }
    total += ext_e;
    for &(p, q, _) in &ext_stems {
        total += eval_loop(
            p,
            q,
            seq_raw,
            &seq,
            &pt,
            params,
            cfg,
            verbose,
            &mut verbose_lines,
        );
    }
    if cfg.circ && verbose {
        verbose_lines.push(format!("External loop                           : {:5}", ext_e));
    }

    Ok(EvalResult {
        energy_dcal: total,
        verbose_lines,
    })
}
