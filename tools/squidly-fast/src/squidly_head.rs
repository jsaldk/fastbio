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

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

#[allow(clippy::too_many_arguments)]
fn run_lstm_dir(
    x: &[f32],       // [T, in_dim]
    t_len: usize,
    x_valid_len: usize,
    in_dim: usize,
    hidden: usize,
    w_ih: &[f32],    // [4*H, in_dim]
    w_hh: &[f32],    // [4*H, H]
    bias: &[f32],    // [4*H] (bias_ih + bias_hh)
    reverse: bool,
    out_buf: &mut [f32], // [T, 2*H]
    out_offset: usize,   // 0 for fwd, H for rev
    scratch: &mut LstmScratch,
) {
    let g4 = 4 * hidden;
    if x_valid_len < t_len {
        scratch.x_gates[x_valid_len * g4..t_len * g4].fill(0.0);
    }
    if x_valid_len > 0 {
        unsafe {
            squidly_cpu_sgemm_nt(
                x_valid_len as c_int,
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

    scratch.h_prev.fill(0.0);
    scratch.c_prev.fill(0.0);

    for step in 0..t_len {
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

fn predict_single_member(
    weights: &SquidlyWeights,
    mo: &SquidlyMemberOffsets,
    emb: &[f32], // [seq_len, embed_dim]
    seq_len: usize,
) -> Vec<f32> {
    let cfg = &weights.cfg;
    let d_in = cfg.embed_dim;
    let h1 = cfg.cr_h1;
    let h2 = cfg.cr_h2;
    let d_cr = cfg.cr_out;
    let h_lstm = cfg.lstm_hidden;
    let pad_len = cfg.lstm_pad_len;
    let eff_len = seq_len.min(pad_len);

    // 1. ContrastiveModel MLP: d_in -> h1 (ReLU) -> h2 (ReLU) -> d_cr
    let mut a1 = vec![0.0f32; eff_len * h1];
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
            a1.as_mut_ptr(),
            h1 as c_int,
        );
    }
    for t in 0..eff_len {
        let row = &mut a1[t * h1..(t + 1) * h1];
        for j in 0..h1 {
            let v = row[j] + fc1_b[j];
            row[j] = if v > 0.0 { v } else { 0.0 };
        }
    }

    let mut a2 = vec![0.0f32; eff_len * h2];
    let fc2_w = weights.f32_slice(mo.fc2_w, h2 * h1);
    let fc2_b = weights.f32_slice(mo.fc2_b, h2);
    unsafe {
        squidly_cpu_sgemm_nt(
            eff_len as c_int,
            h2 as c_int,
            h1 as c_int,
            a1.as_ptr(),
            h1 as c_int,
            fc2_w.as_ptr(),
            h1 as c_int,
            a2.as_mut_ptr(),
            h2 as c_int,
        );
    }
    for t in 0..eff_len {
        let row = &mut a2[t * h2..(t + 1) * h2];
        for j in 0..h2 {
            let v = row[j] + fc2_b[j];
            row[j] = if v > 0.0 { v } else { 0.0 };
        }
    }

    // Pad with zeros to pad_len (1024) matching upstream squidly.py manual_pad_sequence_tensors!
    let mut cr_padded = vec![0.0f32; pad_len * d_cr];
    let fc3_w = weights.f32_slice(mo.fc3_w, d_cr * h2);
    let fc3_b = weights.f32_slice(mo.fc3_b, d_cr);
    unsafe {
        squidly_cpu_sgemm_nt(
            eff_len as c_int,
            d_cr as c_int,
            h2 as c_int,
            a2.as_ptr(),
            h2 as c_int,
            fc3_w.as_ptr(),
            h2 as c_int,
            cr_padded.as_mut_ptr(),
            d_cr as c_int,
        );
    }
    for t in 0..eff_len {
        let row = &mut cr_padded[t * d_cr..(t + 1) * d_cr];
        for j in 0..d_cr {
            row[j] += fc3_b[j];
        }
    }

    // 2. ProteinLSTM: 2-layer bidirectional LSTM (hidden=128) over [1024, 128]
    let g4 = 4 * h_lstm;
    let mut scratch = LstmScratch::new(pad_len, h_lstm);
    let mut l0_out = vec![0.0f32; pad_len * (2 * h_lstm)];
    run_lstm_dir(
        &cr_padded,
        pad_len,
        eff_len,
        d_cr,
        h_lstm,
        weights.f32_slice(mo.w_ih_l0, g4 * d_cr),
        weights.f32_slice(mo.w_hh_l0, g4 * h_lstm),
        weights.f32_slice(mo.b_l0, g4),
        false,
        &mut l0_out,
        0,
        &mut scratch,
    );
    run_lstm_dir(
        &cr_padded,
        pad_len,
        eff_len,
        d_cr,
        h_lstm,
        weights.f32_slice(mo.w_ih_l0_rev, g4 * d_cr),
        weights.f32_slice(mo.w_hh_l0_rev, g4 * h_lstm),
        weights.f32_slice(mo.b_l0_rev, g4),
        true,
        &mut l0_out,
        h_lstm,
        &mut scratch,
    );

    let mut l1_out = vec![0.0f32; pad_len * (2 * h_lstm)];
    run_lstm_dir(
        &l0_out,
        pad_len,
        pad_len,
        2 * h_lstm,
        h_lstm,
        weights.f32_slice(mo.w_ih_l1, g4 * 2 * h_lstm),
        weights.f32_slice(mo.w_hh_l1, g4 * h_lstm),
        weights.f32_slice(mo.b_l1, g4),
        false,
        &mut l1_out,
        0,
        &mut scratch,
    );
    run_lstm_dir(
        &l0_out,
        pad_len,
        pad_len,
        2 * h_lstm,
        h_lstm,
        weights.f32_slice(mo.w_ih_l1_rev, g4 * 2 * h_lstm),
        weights.f32_slice(mo.w_hh_l1_rev, g4 * h_lstm),
        weights.f32_slice(mo.b_l1_rev, g4),
        true,
        &mut l1_out,
        h_lstm,
        &mut scratch,
    );

    // 3. hidden2out(256 -> 1) + sigmoid, sliced to [:eff_len]
    let out_w = weights.f32_slice(mo.out_w, 2 * h_lstm);
    let out_b = weights.f32_slice(mo.out_b, 1)[0];
    let mut probs = vec![0.0f32; eff_len];
    for t in 0..eff_len {
        let row = &l1_out[t * (2 * h_lstm)..(t + 1) * (2 * h_lstm)];
        let dot = out_b + unsafe { squidly_cpu_dot_f32((2 * h_lstm) as c_int, row.as_ptr(), out_w.as_ptr()) };
        probs[t] = sigmoid_f32(dot);
    }
    probs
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

    let member_probs: Vec<Vec<f32>> = weights
        .members
        .par_iter()
        .map(|mo| predict_single_member(weights, mo, emb, seq_len))
        .collect();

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
