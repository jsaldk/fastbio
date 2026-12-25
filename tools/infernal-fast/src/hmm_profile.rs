//! Striped SIMD profile builders for Plan-7 HMM SSV (u8), Viterbi, Forward & Backward (f32).

use crate::cm_model::{Plan7Hmm, INV_LN2};
use crate::ffi::{ComputeDevice, P7F32ProfRaw, P7I16ProfRaw};

/// Striped u8 SSV/MSV profile ready for `ifast_ssv_scan`.
#[derive(Debug, Clone)]
pub struct SsvProfile {
    pub m: usize,
    pub width: usize,
    pub q_vecs: usize,
    pub bias_b: u8,
    pub scale_bits: f32,
    /// Striped emission cost table: 5 * q_vecs * width bytes.
    pub rbv: Vec<u8>,
    /// Unstriped match emission scores in bits (for quick reference / diagnostics).
    pub max_emit_bits: f32,
}

impl SsvProfile {
    pub fn build(hmm: &Plan7Hmm, null: [f32; 4], device: ComputeDevice) -> Self {
        let m = hmm.m;
        let width = device.ssv_width();
        let q_vecs = m.div_ceil(width);
        let scale_bits = 3.0f32; // 1/3 bit resolution, matches HMMER3 u8 scaling

        let mut emit_bits = vec![[0.0f32; 5]; m];
        let mut max_emit_bits = 0.0f32;
        for (k, row) in emit_bits.iter_mut().enumerate() {
            let mut n_avg = 0.0f32;
            for a in 0..4 {
                let p = hmm.mat[k + 1][a];
                let sc = if p > 0.0 {
                    (p / null[a]).log2()
                } else {
                    -20.0
                };
                row[a] = sc;
                if sc > max_emit_bits {
                    max_emit_bits = sc;
                }
                n_avg += null[a] * sc.max(-20.0);
            }
            row[4] = n_avg;
        }

        let bias_b = (max_emit_bits * scale_bits).ceil().clamp(1.0, 40.0) as u8;
        let bias_f = bias_b as f32;

        let stride = q_vecs * width;
        let mut rbv = vec![255u8; 5 * stride];

        for (sym, _) in (0..5).enumerate() {
            let base = sym * stride;
            for q in 0..q_vecs {
                for lane in 0..width {
                    let k = lane * q_vecs + q;
                    if k < m {
                        let scaled = (emit_bits[k][sym] * scale_bits).round();
                        let cost = (bias_f - scaled).clamp(0.0, 255.0) as u8;
                        rbv[base + q * width + lane] = cost;
                    } else {
                        rbv[base + q * width + lane] = 255;
                    }
                }
            }
        }

        Self {
            m,
            width,
            q_vecs,
            bias_b,
            scale_bits,
            rbv,
            max_emit_bits,
        }
    }

    /// Convert a target MSV/SSV bit-score threshold (calibrated to `evparam[0..2]`)
    /// into the unsigned u8 diagonal threshold for a window of length `win_len`.
    /// Uses exact HMMER3 multihit MSV calibration offset (B->M_k, E->C=0.5, 3/(L+3) flanking vs Null1).
    pub fn threshold_u8(&self, ssv_bits_thresh: f32, win_len: usize) -> u8 {
        let m_f = self.m as f32;
        let l_f = (win_len.max(1)) as f32;
        let tbm_bits = (2.0 / (m_f * (m_f + 1.0))).log2();
        let tec_bits = -1.0f32; // log2(0.5)
        let flank_model = l_f * (l_f / (l_f + 3.0)).log2() + 2.0 * (3.0 / (l_f + 3.0)).log2();
        let null1_bits = l_f * (l_f / (l_f + 1.0)).log2() + (1.0 / (l_f + 1.0)).log2();
        let offset_bits = tbm_bits + tec_bits + (flank_model - null1_bits);
        let raw_bits = ssv_bits_thresh - offset_bits;
        // Tight 0.30-bit quantization guard matches upstream Infernal SSV sensitivity & survival rate
        let safe_units = ((raw_bits - 0.30) * self.scale_bits).floor();
        safe_units.clamp(1.0, 254.0) as u8
    }
}

/// Striped f32 Plan-7 profile for Forward, Backward, and Viterbi (local or glocal).
#[derive(Debug, Clone)]
pub struct P7F32Profile {
    pub m: usize,
    pub q_vecs: usize,
    pub width: usize,
    pub glocal: bool,
    pub tp_mm: Vec<f32>,
    pub tp_im: Vec<f32>,
    pub tp_dm: Vec<f32>,
    pub tp_bm: Vec<f32>,
    pub tp_mi: Vec<f32>,
    pub tp_ii: Vec<f32>,
    pub tp_md: Vec<f32>,
    pub tp_dd: Vec<f32>,
    pub tp_me: Vec<f32>,
    pub em: Vec<f32>,
    pub ei: Vec<f32>,
    pub bp_mm: Vec<f32>,
    pub bp_im: Vec<f32>,
    pub bp_dm: Vec<f32>,
    pub bp_md: Vec<f32>,
    pub bp_dd: Vec<f32>,
    pub valid_mask: Vec<f32>,
}

impl P7F32Profile {
    pub fn build(hmm: &Plan7Hmm, null: [f32; 4], device: ComputeDevice, glocal: bool) -> Self {
        let m = hmm.m;
        let width = device.f32_width();
        let q_vecs = m.div_ceil(width);
        let stride = q_vecs * width;

        let mut tp_mm = vec![0.0f32; stride];
        let mut tp_im = vec![0.0f32; stride];
        let mut tp_dm = vec![0.0f32; stride];
        let mut tp_bm = vec![0.0f32; stride];
        let mut tp_mi = vec![0.0f32; stride];
        let mut tp_ii = vec![0.0f32; stride];
        let mut tp_md = vec![0.0f32; stride];
        let mut tp_dd = vec![0.0f32; stride];
        let mut tp_me = vec![0.0f32; stride];

        let mut bp_mm = vec![0.0f32; stride];
        let mut bp_im = vec![0.0f32; stride];
        let mut bp_dm = vec![0.0f32; stride];
        let mut bp_md = vec![0.0f32; stride];
        let mut bp_dd = vec![0.0f32; stride];

        let mut valid_mask = vec![0.0f32; stride];
        let mut em = vec![0.0f32; 5 * stride];
        let mut ei = vec![0.0f32; 5 * stride];

        // Compute B->M_k entry probabilities:
        // - Local: uniform 2 / (M * (M + 1)) across all k = 1..=M
        // - Glocal: exact Plan-7 wing-retracted entry B->M_1 = t[0][MM],
        //   B->D_1->...->D_{k-1}->M_k = t[0][MD] * prod(DD) * DM
        let mut bm_prob = vec![0.0f32; m];
        if glocal {
            // Note: HMMER3 glocal entry folds B->M_1 and B->D_1..M_k (re-normalized for no B->I_0)
            let p_m1 = hmm.t[0][0];
            let p_d1 = hmm.t[0][2];
            let norm = (p_m1 + p_d1).max(1e-30);
            bm_prob[0] = p_m1 / norm;
            let mut d_chain = p_d1 / norm;
            for (k, bmp) in bm_prob.iter_mut().enumerate().skip(1) {
                // D_k -> M_{k+1} is hmm.t[k][5], D_k -> D_{k+1} is hmm.t[k][6]
                *bmp = d_chain * hmm.t[k][5];
                d_chain *= hmm.t[k][6];
            }
        } else {
            let p_local = 2.0 / ((m as f32) * ((m + 1) as f32));
            bm_prob.fill(p_local);
        }

        // Fill striped arrays: state k (0-based -> HMM state k+1) lives at (q = k % q_vecs, lane = k / q_vecs)
        for q in 0..q_vecs {
            for lane in 0..width {
                let k = lane * q_vecs + q;
                let idx = q * width + lane;
                if k >= m {
                    continue;
                }
                valid_mask[idx] = 1.0;
                tp_bm[idx] = bm_prob[k];
                tp_mi[idx] = hmm.t[k + 1][1];
                tp_ii[idx] = hmm.t[k + 1][4];
                tp_me[idx] = if glocal {
                    if k + 1 == m {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    1.0
                };

                if k > 0 {
                    // Transitions entering state k+1 from state k (stored at hmm.t[k])
                    tp_mm[idx] = hmm.t[k][0];
                    tp_im[idx] = hmm.t[k][3];
                    tp_dm[idx] = hmm.t[k][5];
                    tp_md[idx] = hmm.t[k][2];
                    tp_dd[idx] = hmm.t[k][6];
                }

                if k + 1 < m {
                    // Backward transitions leaving state k+1 to state k+2 (stored at hmm.t[k+1])
                    bp_mm[idx] = hmm.t[k + 1][0];
                    bp_im[idx] = hmm.t[k + 1][3];
                    bp_dm[idx] = hmm.t[k + 1][5];
                    bp_md[idx] = hmm.t[k + 1][2];
                    bp_dd[idx] = hmm.t[k + 1][6];
                }

                // Emissions (odds ratios e(k+1, a) / null[a])
                for a in 0..4 {
                    em[a * stride + idx] = hmm.mat[k + 1][a] / null[a];
                    ei[a * stride + idx] = hmm.ins[k + 1][a] / null[a];
                }
                // Ambiguous N: odds ratio = 1.0 (neutral emission)
                em[4 * stride + idx] = 1.0;
                ei[4 * stride + idx] = 1.0;
            }
        }

        Self {
            m,
            q_vecs,
            width,
            glocal,
            tp_mm,
            tp_im,
            tp_dm,
            tp_bm,
            tp_mi,
            tp_ii,
            tp_md,
            tp_dd,
            tp_me,
            em,
            ei,
            bp_mm,
            bp_im,
            bp_dm,
            bp_md,
            bp_dd,
            valid_mask,
        }
    }

    /// Build the C FFI struct configured for a target window of length `seq_len`.
    /// - Local mode: multihit (`E->J = 0.5, E->C = 0.5`, `N/C/J` loop = `L / (L + 3)`).
    /// - Glocal mode: unihit (`E->J = 0.0, E->C = 1.0`, `N/C` loop = `L / (L + 2)`).
    pub fn as_raw(&self, seq_len: usize, multihit: bool) -> P7F32ProfRaw {
        let l = (seq_len.max(1)) as f32;
        let (x_nn, x_nb, x_ec, x_ej, x_cc, x_ct, x_jj, x_jb) = if multihit {
            let p_loop = l / (l + 3.0);
            let p_move = 3.0 / (l + 3.0);
            (p_loop, p_move, 0.5, 0.5, p_loop, p_move, p_loop, p_move)
        } else {
            let p_loop = l / (l + 2.0);
            let p_move = 2.0 / (l + 2.0);
            (p_loop, p_move, 1.0, 0.0, p_loop, p_move, 0.0, 0.0)
        };

        P7F32ProfRaw {
            m_states: self.m as i32,
            q_vecs: self.q_vecs as i32,
            width: self.width as i32,
            glocal: if self.glocal { 1 } else { 0 },
            x_nn,
            x_nb,
            x_ec,
            x_ej,
            x_cc,
            x_ct,
            x_jj,
            x_jb,
            tp_mm: self.tp_mm.as_ptr(),
            tp_im: self.tp_im.as_ptr(),
            tp_dm: self.tp_dm.as_ptr(),
            tp_bm: self.tp_bm.as_ptr(),
            tp_mi: self.tp_mi.as_ptr(),
            tp_ii: self.tp_ii.as_ptr(),
            tp_md: self.tp_md.as_ptr(),
            tp_dd: self.tp_dd.as_ptr(),
            tp_me: self.tp_me.as_ptr(),
            em: self.em.as_ptr(),
            ei: self.ei.as_ptr(),
            bp_mm: self.bp_mm.as_ptr(),
            bp_im: self.bp_im.as_ptr(),
            bp_dm: self.bp_dm.as_ptr(),
            bp_md: self.bp_md.as_ptr(),
            bp_dd: self.bp_dd.as_ptr(),
            valid_mask: self.valid_mask.as_ptr(),
        }
    }
}

/// Null1 log-probability in nats for a sequence of length `L` (geometric length model p1 = L/(L+1)).
#[inline]
pub fn null1_nats(seq_len: usize) -> f32 {
    let l = (seq_len.max(1)) as f64;
    let p1 = l / (l + 1.0);
    (l * p1.ln() + (1.0 - p1).ln()) as f32
}

/// Convert raw log-odds score in nats (from Forward or Viterbi) into bit score after subtracting Null1.
#[inline]
pub fn nats_to_bits(raw_nats: f32, seq_len: usize) -> f32 {
    (raw_nats - null1_nats(seq_len)) * INV_LN2
}

/// Striped 16-bit integer Local Plan-7 profile for fast 16-wide AVX2 / 32-wide AVX-512 Viterbi.
#[derive(Debug, Clone)]
pub struct P7I16Profile {
    pub m: usize,
    pub q_vecs: usize,
    pub width: usize,
    pub scale_nats: f32,
    pub tp_mm: Vec<i16>,
    pub tp_im: Vec<i16>,
    pub tp_dm: Vec<i16>,
    pub tp_bm: Vec<i16>,
    pub tp_mi: Vec<i16>,
    pub tp_ii: Vec<i16>,
    pub tp_md: Vec<i16>,
    pub tp_dd: Vec<i16>,
    pub em: Vec<i16>,
    pub ei: Vec<i16>,
}

impl P7I16Profile {
    pub fn build(hmm: &Plan7Hmm, null: [f32; 4], device: ComputeDevice) -> Self {
        let m = hmm.m;
        let width = device.i16_width();
        let q_vecs = m.div_ceil(width);
        let stride = q_vecs * width;
        let scale_nats = 250.0f32;
        const NEG_I16: i16 = -32000;

        let q_prob = |p: f32| -> i16 {
            if p <= 0.0 {
                NEG_I16
            } else {
                (p.ln() * scale_nats).round().clamp(-32000.0, 0.0) as i16
            }
        };
        let q_emit = |odds: f32| -> i16 {
            if odds <= 0.0 {
                -5000
            } else {
                (odds.ln() * scale_nats).round().clamp(-5000.0, 3000.0) as i16
            }
        };

        let mut tp_mm = vec![NEG_I16; stride];
        let mut tp_im = vec![NEG_I16; stride];
        let mut tp_dm = vec![NEG_I16; stride];
        let mut tp_bm = vec![NEG_I16; stride];
        let mut tp_mi = vec![NEG_I16; stride];
        let mut tp_ii = vec![NEG_I16; stride];
        let mut tp_md = vec![NEG_I16; stride];
        let mut tp_dd = vec![NEG_I16; stride];
        let mut em = vec![NEG_I16; 5 * stride];
        let mut ei = vec![NEG_I16; 5 * stride];

        let bm_p = 2.0f32 / ((m as f32) * (m as f32 + 1.0));
        let bm_q = q_prob(bm_p);

        for k in 0..m {
            let lane = k / q_vecs;
            let q = k % q_vecs;
            let idx = q * width + lane;

            tp_bm[idx] = bm_q;
            if k > 0 {
                tp_mm[idx] = q_prob(hmm.t[k][0]);
                tp_im[idx] = q_prob(hmm.t[k][3]);
                tp_dm[idx] = q_prob(hmm.t[k][5]);
                tp_md[idx] = q_prob(hmm.t[k][2]);
                tp_dd[idx] = q_prob(hmm.t[k][6]);
            }
            tp_mi[idx] = q_prob(hmm.t[k + 1][1]);
            tp_ii[idx] = q_prob(hmm.t[k + 1][4]);

            let mut em_n = 0.0f32;
            let mut ei_n = 0.0f32;
            for a in 0..4 {
                let om = if null[a] > 0.0 { hmm.mat[k + 1][a] / null[a] } else { 1.0 };
                let oi = if null[a] > 0.0 { hmm.ins[k + 1][a] / null[a] } else { 1.0 };
                em[a * stride + idx] = q_emit(om);
                ei[a * stride + idx] = q_emit(oi);
                em_n += null[a] * om;
                ei_n += null[a] * oi;
            }
            em[4 * stride + idx] = q_emit(em_n.max(1e-6));
            ei[4 * stride + idx] = q_emit(ei_n.max(1e-6));
        }

        Self {
            m,
            q_vecs,
            width,
            scale_nats,
            tp_mm,
            tp_im,
            tp_dm,
            tp_bm,
            tp_mi,
            tp_ii,
            tp_md,
            tp_dd,
            em,
            ei,
        }
    }

    pub fn as_raw(&self, seq_len: usize, multihit: bool) -> P7I16ProfRaw {
        let l = (seq_len.max(1)) as f32;
        let s = self.scale_nats;
        let (x_nn, x_nb, x_ec, x_ej, x_cc, x_ct, x_jj, x_jb) = if multihit {
            let p_loop = l / (l + 3.0);
            let p_move = 3.0 / (l + 3.0);
            (p_loop, p_move, 0.5f32, 0.5f32, p_loop, p_move, p_loop, p_move)
        } else {
            let p_loop = l / (l + 2.0);
            let p_move = 2.0 / (l + 2.0);
            (p_loop, p_move, 1.0f32, 0.0f32, p_loop, p_move, 0.0f32, 0.0f32)
        };
        let fl = |p: f32| -> f32 {
            if p <= 0.0 { -1.0e20 } else { p.ln() * s }
        };
        P7I16ProfRaw {
            m_states: self.m as i32,
            q_vecs: self.q_vecs as i32,
            width: self.width as i32,
            scale_nats: s,
            l_nn: fl(x_nn),
            l_nb: fl(x_nb),
            l_ec: fl(x_ec),
            l_ej: fl(x_ej),
            l_cc: fl(x_cc),
            l_ct: fl(x_ct),
            l_jj: fl(x_jj),
            l_jb: fl(x_jb),
            tp_mm: self.tp_mm.as_ptr(),
            tp_im: self.tp_im.as_ptr(),
            tp_dm: self.tp_dm.as_ptr(),
            tp_bm: self.tp_bm.as_ptr(),
            tp_mi: self.tp_mi.as_ptr(),
            tp_ii: self.tp_ii.as_ptr(),
            tp_md: self.tp_md.as_ptr(),
            tp_dd: self.tp_dd.as_ptr(),
            em: self.em.as_ptr(),
            ei: self.ei.as_ptr(),
        }
    }
}

/// Combined prebuilt HMM filter bundle for one CM model.
#[derive(Debug, Clone)]
pub struct HmmFilterBundle {
    pub ssv: SsvProfile,
    pub local_i16: P7I16Profile,
    pub local_f32: P7F32Profile,
    pub glocal_f32: P7F32Profile,
    pub compo: [f32; 4],
    pub null: [f32; 4],
    pub evparam: [f32; 6],
    pub efp7_gf: (f32, f32),
    pub n2omega: f32,
}

impl HmmFilterBundle {
    pub fn build(
        hmm: &Plan7Hmm,
        null: [f32; 4],
        efp7_gf: Option<(f32, f32)>,
        n2omega: f32,
        device: ComputeDevice,
    ) -> Self {
        let ssv = SsvProfile::build(hmm, null, device);
        let local_i16 = P7I16Profile::build(hmm, null, device);
        let local_f32 = P7F32Profile::build(hmm, null, device, false);
        let glocal_f32 = P7F32Profile::build(hmm, null, device, true);
        let gf = efp7_gf.unwrap_or((hmm.evparam[4], hmm.evparam[5]));
        Self {
            ssv,
            local_i16,
            local_f32,
            glocal_f32,
            compo: hmm.compo,
            null,
            evparam: hmm.evparam,
            efp7_gf: gf,
            n2omega,
        }
    }
}
