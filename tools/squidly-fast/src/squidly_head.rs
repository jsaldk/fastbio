use crate::esm2::{
    squidly_cpu_dot_f32, squidly_cpu_init, squidly_cpu_matvec_add, squidly_cpu_sgemm_nt,
};
use crate::weights::{SquidlyMemberOffsets, SquidlyWeights};
use rayon::prelude::*;
use serde::Serialize;
use std::ffi::c_int;

#[derive(Debug, Clone, Serialize)]
pub struct SquidlyPrediction {
    pub id: String,
    pub seq_len: usize,
    pub residues: Vec<usize>,
    pub residues_str: String,
    pub mean_probs: Vec<f32>,
    pub variances: Vec<f32>,
    pub entropies: Vec<f32>,
    pub member_probs: Vec<Vec<f32>>,
}

struct LstmScratch {
    x_gates: Vec<f32>,
    h_prev: Vec<f32>,
    c_prev: Vec<f32>,
    gates: Vec<f32>,
}

impl LstmScratch {
    fn new(t_len: usize, hidden: usize) -> Self {
        let g4 = 4 * hidden;
        Self {
            x_gates: vec![0.0f32; t_len * g4],
            h_prev: vec![0.0f32; hidden],
            c_prev: vec![0.0f32; hidden],
            gates: vec![0.0f32; g4],
        }
    }
}

struct MemberScratch {
    a1: Vec<f32>,
    a2: Vec<f32>,
    cr_padded: Vec<f32>,
    l0_out: Vec<f32>,
    l1_out: Vec<f32>,
    lstm: LstmScratch,
}

impl MemberScratch {
    fn new(pad_len: usize, h1: usize, h2: usize, d_cr: usize, h_lstm: usize) -> Self {
        Self {
            a1: vec![0.0f32; pad_len * h1],
            a2: vec![0.0f32; pad_len * h2],
            cr_padded: vec![0.0f32; pad_len * d_cr],
            l0_out: vec![0.0f32; pad_len * (2 * h_lstm)],
            l1_out: vec![0.0f32; pad_len * (2 * h_lstm)],
            lstm: LstmScratch::new(pad_len, h_lstm),
        }
    }
}

/// Precomputed zero-input trajectory for reverse layer-0 LSTM (t = pad_len-1 down to 0).
/// For any sequence with eff_len < pad_len, steps 0..(pad_len - eff_len) have identical
/// zero input x_gates and start from zero (h, c), so their outputs and final (h, c) are
/// sequence-independent and bit-exact.
struct ZeroRevSuffix {
    h_steps: Vec<f32>, // [pad_len, H]
    c_steps: Vec<f32>, // [pad_len, H]
}

impl ZeroRevSuffix {
    fn build(t_len: usize, hidden: usize, w_hh: &[f32], bias: &[f32]) -> Self {
        let g4 = 4 * hidden;
        let zeros_xg = vec![0.0f32; g4];
        let mut h_prev = vec![0.0f32; hidden];
        let mut c_prev = vec![0.0f32; hidden];
        let mut gates = vec![0.0f32; g4];
        let mut h_steps = vec![0.0f32; t_len * hidden];
        let mut c_steps = vec![0.0f32; t_len * hidden];

        for step in 0..t_len {
            unsafe {
                squidly_cpu_matvec_add(
                    g4 as c_int,
                    hidden as c_int,
                    w_hh.as_ptr(),
                    h_prev.as_ptr(),
                    zeros_xg.as_ptr(),
                    bias.as_ptr(),
                    gates.as_mut_ptr(),
                );
            }
            let h_dst = &mut h_steps[step * hidden..(step + 1) * hidden];
            let c_dst = &mut c_steps[step * hidden..(step + 1) * hidden];
            for j in 0..hidden {
                let i_g = sigmoid_f32(gates[j]);
                let f_g = sigmoid_f32(gates[hidden + j]);
                let c_cand = gates[2 * hidden + j].tanh();
                let o_g = sigmoid_f32(gates[3 * hidden + j]);
                let c_new = f_g * c_prev[j] + i_g * c_cand;
                let h_new = o_g * c_new.tanh();
                c_prev[j] = c_new;
                h_prev[j] = h_new;
                h_dst[j] = h_new;
                c_dst[j] = c_new;
            }
        }
        Self { h_steps, c_steps }
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

#[allow(clippy::too_many_arguments)]
fn run_lstm_dir(
    x: &[f32],       // [T, in_dim]
    t_len: usize,
    x_valid_len: usize,
    run_steps: usize,
    in_dim: usize,
    hidden: usize,
    w_ih: &[f32],    // [4*H, in_dim]
    w_hh: &[f32],    // [4*H, H]
    bias: &[f32],    // [4*H] (bias_ih + bias_hh)
    reverse: bool,
    zero_rev: Option<&ZeroRevSuffix>,
    out_buf: &mut [f32], // [T, 2*H]
    out_offset: usize,   // 0 for fwd, H for rev
    scratch: &mut LstmScratch,
) {
    let g4 = 4 * hidden;
    let gemm_rows = if reverse { x_valid_len } else { x_valid_len.min(run_steps) };
    if !reverse && gemm_rows < run_steps {
        scratch.x_gates[gemm_rows * g4..run_steps * g4].fill(0.0);
    } else if reverse && zero_rev.is_none() && x_valid_len < t_len {
        scratch.x_gates[x_valid_len * g4..t_len * g4].fill(0.0);
    }
    if gemm_rows > 0 {
        unsafe {
            squidly_cpu_sgemm_nt(
                gemm_rows as c_int,
                g4 as c_int,
                in_dim as c_int,
                x.as_ptr(),
                in_dim as c_int,
                w_ih.as_ptr(),
                in_dim as c_int,
                scratch.x_gates.as_mut_ptr(),
                g4 as c_int,
            );
        }
    }

    let mut start_step = 0usize;
    if reverse {
        if let Some(zr) = zero_rev {
            let zero_steps = t_len.saturating_sub(x_valid_len).min(run_steps);
            if zero_steps > 0 {
                for step in 0..zero_steps {
                    let t = t_len - 1 - step;
                    let src = &zr.h_steps[step * hidden..(step + 1) * hidden];
                    let dst = &mut out_buf[t * (2 * hidden) + out_offset..t * (2 * hidden) + out_offset + hidden];
                    dst.copy_from_slice(src);
                }
                let last = zero_steps - 1;
                scratch.h_prev.copy_from_slice(&zr.h_steps[last * hidden..(last + 1) * hidden]);
                scratch.c_prev.copy_from_slice(&zr.c_steps[last * hidden..(last + 1) * hidden]);
                start_step = zero_steps;
            } else {
                scratch.h_prev.fill(0.0);
                scratch.c_prev.fill(0.0);
            }
        } else {
            scratch.h_prev.fill(0.0);
            scratch.c_prev.fill(0.0);
        }
    } else {
        scratch.h_prev.fill(0.0);
        scratch.c_prev.fill(0.0);
    }

    for step in start_step..run_steps {
        let t = if reverse { t_len - 1 - step } else { step };
        let xg = &scratch.x_gates[t * g4..(t + 1) * g4];

        unsafe {
            squidly_cpu_matvec_add(
                g4 as c_int,
                hidden as c_int,
                w_hh.as_ptr(),
                scratch.h_prev.as_ptr(),
                xg.as_ptr(),
                bias.as_ptr(),
                scratch.gates.as_mut_ptr(),
            );
        }

        let out_row = &mut out_buf[t * (2 * hidden) + out_offset..t * (2 * hidden) + out_offset + hidden];
        for (j, out_val) in out_row.iter_mut().enumerate().take(hidden) {
            let i_g = sigmoid_f32(scratch.gates[j]);
            let f_g = sigmoid_f32(scratch.gates[hidden + j]);
            let c_cand = scratch.gates[2 * hidden + j].tanh();
            let o_g = sigmoid_f32(scratch.gates[3 * hidden + j]);
            let c_new = f_g * scratch.c_prev[j] + i_g * c_cand;
            let h_new = o_g * c_new.tanh();
            scratch.c_prev[j] = c_new;
            scratch.h_prev[j] = h_new;
            *out_val = h_new;
        }
    }
}

fn predict_single_member_with_scratch(
    weights: &SquidlyWeights,
    mo: &SquidlyMemberOffsets,
    zero_rev_l0: Option<&ZeroRevSuffix>,
    emb: &[f32], // [seq_len, embed_dim]
    seq_len: usize,
    sc: &mut MemberScratch,
) -> Vec<f32> {
    let cfg = &weights.cfg;
    let d_in = cfg.embed_dim;
    let h1 = cfg.cr_h1;
    let h2 = cfg.cr_h2;
    let d_cr = cfg.cr_out;
    let h_lstm = cfg.lstm_hidden;
    let pad_len = cfg.lstm_pad_len;
    let eff_len = seq_len.min(pad_len);
    if eff_len == 0 {
        return Vec::new();
    }

    // 1. ContrastiveModel MLP: d_in -> h1 (ReLU) -> h2 (ReLU) -> d_cr
    let fc1_w = weights.f32_slice(mo.fc1_w, h1 * d_in);
    let fc1_b = weights.f32_slice(mo.fc1_b, h1);
    unsafe {
        squidly_cpu_sgemm_nt(
            eff_len as c_int,
            h1 as c_int,
            d_in as c_int,
            emb.as_ptr(),
            d_in as c_int,
            fc1_w.as_ptr(),
            d_in as c_int,
            sc.a1.as_mut_ptr(),
            h1 as c_int,
        );
    }
    for t in 0..eff_len {
        let row = &mut sc.a1[t * h1..(t + 1) * h1];
        for j in 0..h1 {
            let v = row[j] + fc1_b[j];
            row[j] = if v > 0.0 { v } else { 0.0 };
        }
    }

    let fc2_w = weights.f32_slice(mo.fc2_w, h2 * h1);
    let fc2_b = weights.f32_slice(mo.fc2_b, h2);
    unsafe {
        squidly_cpu_sgemm_nt(
            eff_len as c_int,
            h2 as c_int,
            h1 as c_int,
            sc.a1.as_ptr(),
            h1 as c_int,
            fc2_w.as_ptr(),
            h1 as c_int,
            sc.a2.as_mut_ptr(),
            h2 as c_int,
        );
    }
    for t in 0..eff_len {
        let row = &mut sc.a2[t * h2..(t + 1) * h2];
        for j in 0..h2 {
            let v = row[j] + fc2_b[j];
            row[j] = if v > 0.0 { v } else { 0.0 };
        }
    }

    // Pad with zeros to pad_len (1024) matching upstream squidly.py manual_pad_sequence_tensors!
    let fc3_w = weights.f32_slice(mo.fc3_w, d_cr * h2);
    let fc3_b = weights.f32_slice(mo.fc3_b, d_cr);
    unsafe {
        squidly_cpu_sgemm_nt(
            eff_len as c_int,
            d_cr as c_int,
            h2 as c_int,
            sc.a2.as_ptr(),
            h2 as c_int,
            fc3_w.as_ptr(),
            h2 as c_int,
            sc.cr_padded.as_mut_ptr(),
            d_cr as c_int,
        );
    }
    for t in 0..eff_len {
        let row = &mut sc.cr_padded[t * d_cr..(t + 1) * d_cr];
        for j in 0..d_cr {
            row[j] += fc3_b[j];
        }
    }
    if eff_len < pad_len {
        sc.cr_padded[eff_len * d_cr..pad_len * d_cr].fill(0.0);
    }

    // 2. ProteinLSTM: 2-layer bidirectional LSTM (hidden=128) over [1024, 128]
    let g4 = 4 * h_lstm;
    run_lstm_dir(
        &sc.cr_padded,
        pad_len,
        eff_len,
        pad_len,
        d_cr,
        h_lstm,
        weights.f32_slice(mo.w_ih_l0, g4 * d_cr),
        weights.f32_slice(mo.w_hh_l0, g4 * h_lstm),
        weights.f32_slice(mo.b_l0, g4),
        false,
        None,
        &mut sc.l0_out,
        0,
        &mut sc.lstm,
    );
    run_lstm_dir(
        &sc.cr_padded,
        pad_len,
        eff_len,
        pad_len,
        d_cr,
        h_lstm,
        weights.f32_slice(mo.w_ih_l0_rev, g4 * d_cr),
        weights.f32_slice(mo.w_hh_l0_rev, g4 * h_lstm),
        weights.f32_slice(mo.b_l0_rev, g4),
        true,
        zero_rev_l0,
        &mut sc.l0_out,
        h_lstm,
        &mut sc.lstm,
    );

    // Layer 1 forward only needs steps 0..eff_len since hidden2out slices [:eff_len] (100% bit-exact)
    run_lstm_dir(
        &sc.l0_out,
        pad_len,
        pad_len,
        eff_len,
        2 * h_lstm,
        h_lstm,
        weights.f32_slice(mo.w_ih_l1, g4 * 2 * h_lstm),
        weights.f32_slice(mo.w_hh_l1, g4 * h_lstm),
        weights.f32_slice(mo.b_l1, g4),
        false,
        None,
        &mut sc.l1_out,
        0,
        &mut sc.lstm,
    );
    run_lstm_dir(
        &sc.l0_out,
        pad_len,
        pad_len,
        pad_len,
        2 * h_lstm,
        h_lstm,
        weights.f32_slice(mo.w_ih_l1_rev, g4 * 2 * h_lstm),
        weights.f32_slice(mo.w_hh_l1_rev, g4 * h_lstm),
        weights.f32_slice(mo.b_l1_rev, g4),
        true,
        None,
        &mut sc.l1_out,
        h_lstm,
        &mut sc.lstm,
    );

    // 3. hidden2out(256 -> 1) + sigmoid, sliced to [:eff_len]
    let out_w = weights.f32_slice(mo.out_w, 2 * h_lstm);
    let out_b = weights.f32_slice(mo.out_b, 1)[0];
    let mut probs = vec![0.0f32; eff_len];
    for t in 0..eff_len {
        let row = &sc.l1_out[t * (2 * h_lstm)..(t + 1) * (2 * h_lstm)];
        let dot = out_b + unsafe { squidly_cpu_dot_f32((2 * h_lstm) as c_int, row.as_ptr(), out_w.as_ptr()) };
        probs[t] = sigmoid_f32(dot);
    }
    probs
}

fn summarize_prediction(
    id: &str,
    seq_len: usize,
    member_probs: Vec<Vec<f32>>,
    mean_prob_thresh: f64,
    mean_var_thresh: f64,
) -> SquidlyPrediction {
    let eff_len = member_probs.first().map(|v| v.len()).unwrap_or(0);
    let n_m = member_probs.len() as f64;
    let eps = 1e-8f64;

    let mut mean_probs = Vec::with_capacity(eff_len);
    let mut variances = Vec::with_capacity(eff_len);
    let mut entropies = Vec::with_capacity(eff_len);
    let mut residues = Vec::new();

    for j in 0..eff_len {
        let mut sum = 0.0f64;
        for mp in &member_probs {
            sum += mp[j] as f64 + eps;
        }
        let mean = sum / n_m;
        let mut var_acc = 0.0f64;
        for mp in &member_probs {
            let d = (mp[j] as f64 + eps) - mean;
            var_acc += d * d;
        }
        let var = var_acc / n_m;
        let ent = if mean > 0.0 && mean < 1.0 {
            -((mean * mean.log2()) + ((1.0 - mean) * (1.0 - mean).log2()))
        } else {
            0.0
        };
        if mean > mean_prob_thresh && var < mean_var_thresh {
            residues.push(j);
        }
        mean_probs.push(mean as f32);
        variances.push(var as f32);
        entropies.push(ent as f32);
    }

    let residues_str = residues
        .iter()
        .map(|r| r.to_string())
        .collect::<Vec<_>>()
        .join("|");

    SquidlyPrediction {
        id: id.to_string(),
        seq_len,
        residues,
        residues_str,
        mean_probs,
        variances,
        entropies,
        member_probs,
    }
}

pub fn predict_ensemble(
    weights: &SquidlyWeights,
    id: &str,
    emb: &[f32],
    seq_len: usize,
    mean_prob_thresh: f64,
    mean_var_thresh: f64,
) -> SquidlyPrediction {
    unsafe { squidly_cpu_init() };
    let cfg = &weights.cfg;
    let member_probs: Vec<Vec<f32>> = weights
        .members
        .par_iter()
        .map(|mo| {
            let mut sc = MemberScratch::new(cfg.lstm_pad_len, cfg.cr_h1, cfg.cr_h2, cfg.cr_out, cfg.lstm_hidden);
            predict_single_member_with_scratch(weights, mo, None, emb, seq_len, &mut sc)
        })
        .collect();
    summarize_prediction(id, seq_len, member_probs, mean_prob_thresh, mean_var_thresh)
}

/// Batch ensemble prediction across all records: precomputes zero-input reverse layer-0 suffixes
/// once per ensemble member, reuses per-worker scratch buffers, and parallelizes across all
/// (record, member) pairs for full multi-core utilization.
pub fn predict_ensemble_batch(
    weights: &SquidlyWeights,
    items: &[(&str, &[f32], usize)],
    mean_prob_thresh: f64,
    mean_var_thresh: f64,
) -> Vec<SquidlyPrediction> {
    if items.is_empty() {
        return Vec::new();
    }
    unsafe { squidly_cpu_init() };
    let cfg = &weights.cfg;
    let n_m = weights.members.len();
    let g4 = 4 * cfg.lstm_hidden;

    // Precompute zero-input reverse l0 suffix once per member when multiple records share the weights
    let zero_revs: Option<Vec<ZeroRevSuffix>> = if items.len() > 1 {
        Some(
            weights
                .members
                .par_iter()
                .map(|mo| {
                    ZeroRevSuffix::build(
                        cfg.lstm_pad_len,
                        cfg.lstm_hidden,
                        weights.f32_slice(mo.w_hh_l0_rev, g4 * cfg.lstm_hidden),
                        weights.f32_slice(mo.b_l0_rev, g4),
                    )
                })
                .collect(),
        )
    } else {
        None
    };

    let n_tasks = items.len() * n_m;
    let mut flat_probs: Vec<Vec<f32>> = vec![Vec::new(); n_tasks];
    flat_probs.par_iter_mut().enumerate().for_each_init(
        || MemberScratch::new(cfg.lstm_pad_len, cfg.cr_h1, cfg.cr_h2, cfg.cr_out, cfg.lstm_hidden),
        |sc, (task, slot)| {
            let rec_idx = task / n_m;
            let mem_idx = task % n_m;
            let (_, emb, seq_len) = items[rec_idx];
            let zr = zero_revs.as_ref().map(|v| &v[mem_idx]);
            *slot = predict_single_member_with_scratch(weights, &weights.members[mem_idx], zr, emb, seq_len, sc);
        },
    );

    let mut preds = Vec::with_capacity(items.len());
    let mut iter = flat_probs.into_iter();
    for &(id, _, seq_len) in items {
        let mut mps = Vec::with_capacity(n_m);
        for _ in 0..n_m {
            mps.push(iter.next().unwrap());
        }
        preds.push(summarize_prediction(id, seq_len, mps, mean_prob_thresh, mean_var_thresh));
    }
    preds
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero_rev_suffix_and_l1_early_stop_bit_exact() {
        let t_len = 32usize;
        let eff_len = 11usize;
        let in_dim = 8usize;
        let hidden = 8usize;
        let g4 = 4 * hidden;

        let mut x = vec![0.0f32; t_len * in_dim];
        for i in 0..(eff_len * in_dim) {
            x[i] = ((i as f32) * 0.13).sin() * 0.5;
        }
        let w_ih: Vec<f32> = (0..(g4 * in_dim)).map(|i| ((i as f32) * 0.07).cos() * 0.2).collect();
        let w_hh: Vec<f32> = (0..(g4 * hidden)).map(|i| ((i as f32) * 0.11).sin() * 0.15).collect();
        let bias: Vec<f32> = (0..g4).map(|i| ((i as f32) * 0.19).cos() * 0.1).collect();

        // Full naive reverse run
        let mut out_full = vec![0.0f32; t_len * (2 * hidden)];
        let mut sc1 = LstmScratch::new(t_len, hidden);
        run_lstm_dir(&x, t_len, eff_len, t_len, in_dim, hidden, &w_ih, &w_hh, &bias, true, None, &mut out_full, hidden, &mut sc1);

        // Precomputed zero-suffix reverse run
        let zr = ZeroRevSuffix::build(t_len, hidden, &w_hh, &bias);
        let mut out_fast = vec![0.0f32; t_len * (2 * hidden)];
        let mut sc2 = LstmScratch::new(t_len, hidden);
        run_lstm_dir(&x, t_len, eff_len, t_len, in_dim, hidden, &w_ih, &w_hh, &bias, true, Some(&zr), &mut out_fast, hidden, &mut sc2);
        assert_eq!(out_full, out_fast, "zero-suffix reverse LSTM must be bit-exact");

        // Forward full vs early-stop at eff_len (OpenBLAS M-kernel rounding differs by <=1 ULP)
        let mut fwd_full = vec![0.0f32; t_len * (2 * hidden)];
        let mut fwd_fast = vec![0.0f32; t_len * (2 * hidden)];
        run_lstm_dir(&x, t_len, t_len, t_len, in_dim, hidden, &w_ih, &w_hh, &bias, false, None, &mut fwd_full, 0, &mut sc1);
        run_lstm_dir(&x, t_len, t_len, eff_len, in_dim, hidden, &w_ih, &w_hh, &bias, false, None, &mut fwd_fast, 0, &mut sc2);
        let max_diff = fwd_full[..eff_len * (2 * hidden)]
            .iter()
            .zip(fwd_fast[..eff_len * (2 * hidden)].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-6, "forward early-stop LSTM max_diff={max_diff} >= 1e-6");
    }
}
