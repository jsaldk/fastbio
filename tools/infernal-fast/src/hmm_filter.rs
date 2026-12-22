//! Multi-stage Plan-7 HMM filter pipeline:
//!   Stage 1: Striped u8 SSV scan -> merged candidate windows
//!   Stage 2: Optional Local Viterbi + composition bias filter
//!   Stage 3: Local Forward + composition bias filter
//!   Stage 4: Glocal Forward + composition bias filter
//!   Stage 5: Glocal Backward + posterior decoding -> HMM bands & envelopes

use crate::ffi::{
    ifast_p7_backward_posterior, ifast_p7_forward, ifast_p7_viterbi_i16, ifast_ssv_scan,
    ComputeDevice, SsvHitRaw,
};
use crate::hmm_profile::{nats_to_bits, HmmFilterBundle};

/// Pipeline filter thresholds (P-values) for the HMM & CM stages.
#[derive(Debug, Clone, Copy)]
pub struct FilterThresholds {
    pub f1_ssv: f64,
    pub f2_vit: f64,     // >= 1.0 means Viterbi stage is OFF
    pub f3_lfwd: f64,
    pub f4_gfwd: f64,
    pub f5_env: f64,
    pub f6_cyk: f64,
    pub do_bias: bool,
    pub skip_ssv_vit: bool, // --mid
    pub skip_all_hmm: bool, // --nohmm / --max
}

impl FilterThresholds {
    /// Compute Infernal 1.1.2 search-space-dependent default filter thresholds.
    /// `z_mb` is the search space size in Mb.
    pub fn for_search_space(z_mb: f64, rfam: bool, mid: bool, nohmm: bool, fmid: f64) -> Self {
        if nohmm {
            return Self {
                f1_ssv: 1.0,
                f2_vit: 1.0,
                f3_lfwd: 1.0,
                f4_gfwd: 1.0,
                f5_env: 1.0,
                f6_cyk: 1.0,
                do_bias: false,
                skip_ssv_vit: true,
                skip_all_hmm: true,
            };
        }
        if mid {
            return Self {
                f1_ssv: 1.0,
                f2_vit: 1.0,
                f3_lfwd: fmid,
                f4_gfwd: fmid,
                f5_env: fmid,
                f6_cyk: 0.0001,
                do_bias: true,
                skip_ssv_vit: true,
                skip_all_hmm: false,
            };
        }
        if rfam {
            return Self {
                f1_ssv: 0.06,
                f2_vit: 0.02,
                f3_lfwd: 0.0002,
                f4_gfwd: 0.0002,
                f5_env: 0.0002,
                f6_cyk: 0.0001,
                do_bias: true,
                skip_ssv_vit: false,
                skip_all_hmm: false,
            };
        }

        // Standard Infernal 1.1.2 Z-tiered schedule (verified directly against cmsearch -Z):
        if z_mb < 2.0 {
            Self {
                f1_ssv: 0.35,
                f2_vit: 1.0, // off
                f3_lfwd: 0.02,
                f4_gfwd: 0.02,
                f5_env: 0.02,
                f6_cyk: 0.0001,
                do_bias: true,
                skip_ssv_vit: false,
                skip_all_hmm: false,
            }
        } else if z_mb < 20.0 {
            Self {
                f1_ssv: 0.35,
                f2_vit: 1.0, // off
                f3_lfwd: 0.005,
                f4_gfwd: 0.005,
                f5_env: 0.005,
                f6_cyk: 0.0001,
                do_bias: true,
                skip_ssv_vit: false,
                skip_all_hmm: false,
            }
        } else if z_mb < 200.0 {
            Self {
                f1_ssv: 0.35,
                f2_vit: 0.15,
                f3_lfwd: 0.003,
                f4_gfwd: 0.003,
                f5_env: 0.003,
                f6_cyk: 0.0001,
                do_bias: true,
                skip_ssv_vit: false,
                skip_all_hmm: false,
            }
        } else if z_mb < 2000.0 {
            Self {
                f1_ssv: 0.15,
                f2_vit: 0.15,
                f3_lfwd: 0.0008,
                f4_gfwd: 0.0008,
                f5_env: 0.0008,
                f6_cyk: 0.0001,
                do_bias: true,
                skip_ssv_vit: false,
                skip_all_hmm: false,
            }
        } else if z_mb < 20000.0 {
            Self {
                f1_ssv: 0.15,
                f2_vit: 0.15,
                f3_lfwd: 0.0002,
                f4_gfwd: 0.0002,
                f5_env: 0.0002,
                f6_cyk: 0.0001,
                do_bias: true,
                skip_ssv_vit: false,
                skip_all_hmm: false,
            }
        } else {
            Self {
                f1_ssv: 0.06,
                f2_vit: 0.02,
                f3_lfwd: 0.0002,
                f4_gfwd: 0.0002,
                f5_env: 0.0002,
                f6_cyk: 0.0001,
                do_bias: true,
                skip_ssv_vit: false,
                skip_all_hmm: false,
            }
        }
    }
}

/// Statistics collected during HMM filtering for pipeline summary output.
#[derive(Debug, Clone, Default)]
pub struct FilterStats {
    pub ssv_windows: usize,
    pub vit_windows: usize,
    pub vit_bias_windows: usize,
    pub lfwd_windows: usize,
    pub lfwd_bias_windows: usize,
    pub gfwd_windows: usize,
    pub gfwd_bias_windows: usize,
    pub envelopes: usize,
    pub cyk_passed: usize,
    pub hits_reported: usize,
    pub trunc_hits: usize,
    pub ns_ssv: u64,
    pub ns_vit: u64,
    pub ns_lfwd: u64,
    pub ns_gfwd: u64,
    pub ns_back: u64,
    pub ns_cm: u64,
    pub ns_trunc: u64,
    pub ssv_residues: u64,
    pub lfwd_residues: u64,
    pub gfwd_residues: u64,
}

impl FilterStats {
    pub fn add_assign(&mut self, other: &Self) {
        self.ssv_windows += other.ssv_windows;
        self.vit_windows += other.vit_windows;
        self.vit_bias_windows += other.vit_bias_windows;
        self.lfwd_windows += other.lfwd_windows;
        self.lfwd_bias_windows += other.lfwd_bias_windows;
        self.gfwd_windows += other.gfwd_windows;
        self.gfwd_bias_windows += other.gfwd_bias_windows;
        self.envelopes += other.envelopes;
        self.cyk_passed += other.cyk_passed;
        self.hits_reported += other.hits_reported;
        self.trunc_hits += other.trunc_hits;
        self.ns_ssv += other.ns_ssv;
        self.ns_vit += other.ns_vit;
        self.ns_lfwd += other.ns_lfwd;
        self.ns_gfwd += other.ns_gfwd;
        self.ns_back += other.ns_back;
        self.ns_cm += other.ns_cm;
        self.ns_trunc += other.ns_trunc;
        self.ssv_residues += other.ssv_residues;
        self.lfwd_residues += other.lfwd_residues;
        self.gfwd_residues += other.gfwd_residues;
    }
}

/// Candidate sequence envelope passed from the HMM filter into banded CM CYK/Inside.
#[derive(Debug, Clone)]
pub struct CandidateEnvelope {
    /// 0-based inclusive coordinates on the scanned strand slice.
    pub start: usize,
    pub end: usize,
    /// Best HMM score (bits) for diagnostics / --hmmonly mode.
    pub hmm_score: f32,
    pub hmm_bias: f32,
    /// Per-consensus-column 1-based envelope coordinates `(min_i, max_i)` (length `clen + 1`).
    /// `0` means unconstrained (fall back to full envelope / QDB).
    pub col_min: Vec<u16>,
    pub col_max: Vec<u16>,
}

/// Reusable scratch memory for HMM Forward/Backward so per-window filtering does zero heap churn.
pub struct HmmScratch {
    pub ssv_hits: Vec<SsvHitRaw>,
    pub fwd_m: Vec<f32>,
    pub fwd_i: Vec<f32>,
    pub fwd_d: Vec<f32>,
    pub fwd_scales: Vec<f32>,
    pub fwd_x: Vec<f32>,
    pub post_m: Vec<f32>,
    pub post_b: Vec<f32>,
    pub post_e: Vec<f32>,
}

impl HmmScratch {
    pub fn new() -> Self {
        Self {
            ssv_hits: Vec::with_capacity(4096),
            fwd_m: Vec::new(),
            fwd_i: Vec::new(),
            fwd_d: Vec::new(),
            fwd_scales: Vec::new(),
            fwd_x: Vec::new(),
            post_m: Vec::new(),
            post_b: Vec::new(),
            post_e: Vec::new(),
        }
    }

    fn ensure_fb(&mut self, seq_len: usize, m: usize, row_floats: usize) {
        let rows = seq_len + 1;
        let mat_len = rows * row_floats;
        if self.fwd_m.len() < mat_len {
            self.fwd_m.resize(mat_len, 0.0);
            self.fwd_i.resize(mat_len, 0.0);
            self.fwd_d.resize(mat_len, 0.0);
        }
        if self.fwd_scales.len() < rows {
            self.fwd_scales.resize(rows, 1.0);
            self.post_b.resize(rows, 0.0);
            self.post_e.resize(rows, 0.0);
        }
        if self.fwd_x.len() < rows * 5 {
            self.fwd_x.resize(rows * 5, 0.0);
        }
        let pm_len = rows * (m + 1);
        if self.post_m.len() < pm_len {
            self.post_m.resize(pm_len, 0.0);
        }
    }
}

/// Invert Gumbel P-value to bit score: P = 1 - exp(-exp(-lam * (s - mu))).
#[inline]
pub fn gumbel_inv_pvalue(mu: f32, lam: f32, pval: f64) -> f32 {
    if lam <= 0.0 || pval >= 1.0 {
        return -100.0;
    }
    let p = pval.clamp(1e-300, 1.0 - 1e-15);
    let y = -(-(1.0 - p).ln()).ln();
    (mu as f64 + y / lam as f64) as f32
}

/// Invert Exponential tail P-value to bit score: P = exp(-lam * (s - tau)).
#[inline]
pub fn exp_inv_pvalue(tau: f32, lam: f32, pval: f64) -> f32 {
    if lam <= 0.0 || pval >= 1.0 {
        return -100.0;
    }
    let p = pval.clamp(1e-300, 1.0);
    (tau as f64 - p.ln() / lam as f64) as f32
}

/// Fast O(L) composition bias filter calibrated to model length `bias_len` (~M):
/// Finds the maximum `<= bias_len`-residue window log-odds under `compo` vs `null`,
/// subtracting the entry/exit transition penalty `log2(2 * M)` so normal AT-rich RNAs
/// (PrfA, S15) see ~0-2 bits of bias while long low-complexity repeats are strongly penalized.
/// Exact O(L) 2-state Forward composition-bias HMM (analogous to HMMER3 `p7_bg_FilterScore`):
/// state 0 emits background `null`, state 1 emits model `compo` with expected segment length `bias_len`.
/// Returns non-negative log2 odds ratio (bits) to subtract in Stage 2/3 bias filtering.
pub fn window_compo_bias_bits(
    seq: &[u8],
    compo: [f32; 4],
    null: [f32; 4],
    bias_len: usize,
) -> f32 {
    let l = seq.len();
    if l == 0 {
        return 0.0;
    }
    let mut odds = [1.0f32; 5];
    for a in 0..4 {
        if null[a] > 0.0 && compo[a] > 0.0 {
            odds[a] = compo[a] / null[a];
        }
    }
    let m_eff = (bias_len.clamp(24, 300)) as f32;
    let t01 = 1.0f32 / (l as f32 + 1.0);
    let t00 = 1.0f32 - t01;
    let t10 = 1.0f32 / m_eff;
    let t11 = 1.0f32 - t10;

    let mut s0 = 1.0f32;
    let mut s1 = 0.0f32;
    let mut log_sc = 0.0f64;

    for (idx, &b) in seq.iter().enumerate() {
        let o = odds[(b as usize).min(4)];
        let n0 = s0 * t00 + s1 * t10;
        let n1 = (s0 * t01 + s1 * t11) * o;
        s0 = n0;
        s1 = n1;
        if (idx & 15) == 15 || (s0 + s1) > 1.0e12 || (s0 + s1) < 1.0e-12 {
            let sc = (s0 + s1).max(1.0e-30);
            let inv = 1.0f32 / sc;
            s0 *= inv;
            s1 *= inv;
            log_sc += (sc as f64).ln();
        }
    }
    let tot = (s0 + s1).max(1.0e-30) as f64;
    let raw_bits = (log_sc + tot.ln()) * std::f64::consts::LOG2_E;
    // Apply HMMER/Infernal prior mixture omega (1/64 = -6 bits) so mild background fluctuations
    // do not over-penalize real hits while genuine compositionally biased tracts are still filtered.
    let omega = 1.0f64 / 64.0;
    let term = omega.log2() + raw_bits;
    let bias = if term > 20.0 {
        term
    } else if term < -30.0 {
        0.0
    } else {
        ((1.0 - omega) + 2.0f64.powf(term)).log2()
    };
    (bias as f32).max(0.0)
}

/// Compute Null2 bias correction (in bits) from Backward posterior residue counts `compo_counts[4]`.
pub fn posterior_null2_bias_bits(
    compo_counts: [f32; 4],
    null: [f32; 4],
    n2omega: f32,
) -> f32 {
    let sum: f32 = compo_counts.iter().sum();
    if sum <= 1.0 {
        return 0.0;
    }
    let mut llr_bits = 0.0f64;
    for a in 0..4 {
        let c = compo_counts[a] as f64;
        if c > 0.0 && null[a] > 0.0 {
            let p_obs = c / sum as f64;
            llr_bits += c * (p_obs / null[a] as f64).log2();
        }
    }
    // Infernal NULL2 mixture: log2((1 - omega) + omega * 2^llr_bits)
    let omega = (n2omega as f64).clamp(1e-12, 0.5);
    let log2_omega = omega.log2();
    let term = log2_omega + llr_bits;
    let bias = if term > 20.0 {
        term
    } else if term < -30.0 {
        0.0
    } else {
        ((1.0 - omega) + 2.0f64.powf(term)).log2()
    };
    (bias as f32).max(0.0)
}

/// Run the full multi-stage Plan-7 HMM filter on one strand `seq` for one CM model.
/// Returns candidate envelopes with per-column HMM posterior bands ready for CM CYK/Inside.
pub fn run_hmm_filter(
    bundle: &HmmFilterBundle,
    w_cm: usize,
    seq: &[u8],
    thresholds: &FilterThresholds,
    device: ComputeDevice,
    scratch: &mut HmmScratch,
    stats: &mut FilterStats,
) -> Vec<CandidateEnvelope> {
    let seq_len = seq.len();
    if seq_len == 0 {
        return Vec::new();
    }
    let m = bundle.ssv.m;
    let isa = device.isa();
    // An SSV diagonal may trigger anywhere from the 5' stem to the 3' stem of an RNA,
    // so pad both left and right by W + 8 (matching Infernal 1.1 windowing!).
    let win_pad_left = (w_cm.max(m) + 8) as i32;
    let win_pad_right = (w_cm.max(m) + 8) as i32;

    // -----------------------------------------------------------------------
    // Stage 1: SSV scan (or full-sequence windows when --mid)
    // -----------------------------------------------------------------------
    let mut windows: Vec<(usize, usize)> = Vec::new();
    if thresholds.skip_ssv_vit {
        // Slice sequence into overlapping windows of size 4*W with step 2*W
        let step = (w_cm * 2).max(256);
        let win_sz = (w_cm * 4).max(512);
        let mut s = 0usize;
        while s < seq_len {
            let e = (s + win_sz).min(seq_len) - 1;
            windows.push((s, e));
            if e + 1 >= seq_len {
                break;
            }
            s += step;
        }
    } else {
        let ssv_bits_thr = gumbel_inv_pvalue(
            bundle.evparam[0],
            bundle.evparam[1],
            thresholds.f1_ssv,
        );
        let thresh_u8 = bundle.ssv.threshold_u8(ssv_bits_thr, w_cm);
        let max_hits = (seq_len / 16).max(4096);
        if scratch.ssv_hits.len() < max_hits {
            scratch.ssv_hits.resize(max_hits, SsvHitRaw::default());
        }
        let t0 = std::time::Instant::now();
        let n_hits = unsafe {
            ifast_ssv_scan(
                isa,
                seq.as_ptr(),
                seq_len,
                bundle.ssv.rbv.as_ptr(),
                m as i32,
                bundle.ssv.q_vecs as i32,
                bundle.ssv.bias_b,
                thresh_u8,
                win_pad_left,
                win_pad_right,
                scratch.ssv_hits.as_mut_ptr(),
                max_hits,
            )
        };
        stats.ns_ssv += t0.elapsed().as_nanos() as u64;
        stats.ssv_residues += seq_len as u64;
        for h in &scratch.ssv_hits[..n_hits] {
            let s = (h.start.max(0) as usize).min(seq_len - 1);
            let e = (h.end.max(0) as usize).min(seq_len - 1);
            if e >= s {
                windows.push((s, e));
            }
        }
        stats.ssv_windows += windows.len();
    }

    if windows.is_empty() {
        return Vec::new();
    }

    // Split overly long merged SSV windows (> 4*W) into overlapping sub-windows of max_win
    // so Forward/Backward stay O(W) memory and fast even in extreme AT-rich regions!
    let max_win = (w_cm * 6).max(1024);
    let overlap = (w_cm * 2).max(128);
    let mut sub_windows: Vec<(usize, usize)> = Vec::with_capacity(windows.len());
    for (s, e) in windows {
        let len = e - s + 1;
        if len <= max_win {
            sub_windows.push((s, e));
        } else {
            let step = (max_win - overlap).max(w_cm);
            let mut cur = s;
            while cur <= e {
                let end = (cur + max_win - 1).min(e);
                sub_windows.push((cur, end));
                if end >= e {
                    break;
                }
                cur += step;
            }
        }
    }

    // Precompute score thresholds for Stages 2, 3, 4
    let vit_thr = if thresholds.f2_vit < 1.0 {
        Some(gumbel_inv_pvalue(
            bundle.evparam[2],
            bundle.evparam[3],
            thresholds.f2_vit,
        ))
    } else {
        None
    };
    let lfwd_thr = exp_inv_pvalue(bundle.evparam[4], bundle.evparam[5], thresholds.f3_lfwd);
    let gfwd_thr = exp_inv_pvalue(bundle.efp7_gf.0, bundle.efp7_gf.1, thresholds.f4_gfwd);

    let mut envelopes: Vec<CandidateEnvelope> = Vec::new();
    let row_floats = bundle.glocal_f32.q_vecs * bundle.glocal_f32.width;

    for (ws, we) in sub_windows {
        let wseq = &seq[ws..=we];
        let wlen = wseq.len();
        if wlen == 0 {
            continue;
        }
        // Correct for start-position dilution when merged window `wlen` is wider than model `W`
        let win_dilute = ((wlen as f32) / (w_cm.max(1) as f32)).max(1.0).log2();

        // Stage 2: Optional Local Viterbi (16-wide AVX2 / 32-wide AVX-512 striped i16) + bias
        if let Some(v_thr) = vit_thr {
            let t_v = std::time::Instant::now();
            let raw_prof = bundle.local_i16.as_raw(wlen, true);
            let vit_nats = unsafe { ifast_p7_viterbi_i16(isa, &raw_prof, wseq.as_ptr(), wlen) };
            stats.ns_vit += t_v.elapsed().as_nanos() as u64;
            let vit_bits = nats_to_bits(vit_nats, wlen) + win_dilute;
            if vit_bits < v_thr - 1.0 {
                continue;
            }
            stats.vit_windows += 1;
            if thresholds.do_bias {
                let b_sc = window_compo_bias_bits(wseq, bundle.compo, bundle.null, m);
                if vit_bits - b_sc < v_thr - 1.5 {
                    continue;
                }
            }
            stats.vit_bias_windows += 1;
        }

        // Stage 3: Local HMM Forward (+ 2-state composition bias filter)
        let t_lf = std::time::Instant::now();
        let lprof_raw = bundle.local_f32.as_raw(wlen, true);
        let lfwd_nats = unsafe {
            ifast_p7_forward(
                isa,
                &lprof_raw,
                wseq.as_ptr(),
                wlen,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        stats.ns_lfwd += t_lf.elapsed().as_nanos() as u64;
        stats.lfwd_residues += wlen as u64;
        let lfwd_bits = nats_to_bits(lfwd_nats, wlen) + win_dilute;
        if lfwd_bits < lfwd_thr - 0.5 {
            continue;
        }
        stats.lfwd_windows += 1;

        let compo_bias = if thresholds.do_bias {
            window_compo_bias_bits(wseq, bundle.compo, bundle.null, m)
        } else {
            0.0
        };
        if thresholds.do_bias && (lfwd_bits - compo_bias) < lfwd_thr - 0.5 {
            continue;
        }
        stats.lfwd_bias_windows += 1;

        // Stage 4: Fast score-only Glocal HMM Forward first (skips full DP matrix writes on rejects!).
        let t_gf = std::time::Instant::now();
        let max_single = (w_cm + 96).max(180);
        let is_short = wlen <= max_single;
        let gprof_raw = bundle.glocal_f32.as_raw(wlen, !is_short);
        let gfwd_nats = unsafe {
            ifast_p7_forward(
                isa,
                &gprof_raw,
                wseq.as_ptr(),
                wlen,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        stats.ns_gfwd += t_gf.elapsed().as_nanos() as u64;
        stats.gfwd_residues += wlen as u64;
        let multi_adj = if is_short { 0.0 } else { 2.0 };
        let gfwd_bits = nats_to_bits(gfwd_nats, wlen) + win_dilute + multi_adj;
        let passed_glocal = gfwd_bits >= gfwd_thr - 0.5;
        let passed_local_strong = (lfwd_bits - compo_bias) >= lfwd_thr + 4.5;
        if !passed_glocal && !passed_local_strong {
            continue;
        }
        stats.gfwd_windows += 1;

        // Stage 5: Forward (matrix-saving) + Backward + posterior decoding + NULL2 bias
        let t_bk = std::time::Instant::now();
        scratch.ensure_fb(wlen, m, row_floats);
        let mut post_compo = [0.0f32; 4];
        if passed_glocal {
            let _ = unsafe {
                ifast_p7_forward(
                    isa,
                    &gprof_raw,
                    wseq.as_ptr(),
                    wlen,
                    scratch.fwd_m.as_mut_ptr(),
                    scratch.fwd_i.as_mut_ptr(),
                    scratch.fwd_d.as_mut_ptr(),
                    scratch.fwd_scales.as_mut_ptr(),
                    scratch.fwd_x.as_mut_ptr(),
                )
            };
            unsafe {
                ifast_p7_backward_posterior(
                    isa,
                    &gprof_raw,
                    wseq.as_ptr(),
                    wlen,
                    scratch.fwd_m.as_ptr(),
                    scratch.fwd_i.as_ptr(),
                    scratch.fwd_d.as_ptr(),
                    scratch.fwd_scales.as_ptr(),
                    scratch.fwd_x.as_ptr(),
                    scratch.post_m.as_mut_ptr(),
                    std::ptr::null_mut(),
                    scratch.post_b.as_mut_ptr(),
                    scratch.post_e.as_mut_ptr(),
                    post_compo.as_mut_ptr(),
                );
            }
        } else {
            let _ = unsafe {
                ifast_p7_forward(
                    isa,
                    &lprof_raw,
                    wseq.as_ptr(),
                    wlen,
                    scratch.fwd_m.as_mut_ptr(),
                    scratch.fwd_i.as_mut_ptr(),
                    scratch.fwd_d.as_mut_ptr(),
                    scratch.fwd_scales.as_mut_ptr(),
                    scratch.fwd_x.as_mut_ptr(),
                )
            };
            unsafe {
                ifast_p7_backward_posterior(
                    isa,
                    &lprof_raw,
                    wseq.as_ptr(),
                    wlen,
                    scratch.fwd_m.as_ptr(),
                    scratch.fwd_i.as_ptr(),
                    scratch.fwd_d.as_ptr(),
                    scratch.fwd_scales.as_ptr(),
                    scratch.fwd_x.as_ptr(),
                    scratch.post_m.as_mut_ptr(),
                    std::ptr::null_mut(),
                    scratch.post_b.as_mut_ptr(),
                    scratch.post_e.as_mut_ptr(),
                    post_compo.as_mut_ptr(),
                );
            }
        }

        let n2_bias = if thresholds.do_bias {
            posterior_null2_bias_bits(post_compo, bundle.null, bundle.n2omega)
        } else {
            0.0
        };
        if thresholds.do_bias
            && passed_glocal
            && (gfwd_bits - n2_bias) < gfwd_thr - 0.5
            && (lfwd_bits - n2_bias) < lfwd_thr + 4.5
        {
            stats.ns_back += t_bk.elapsed().as_nanos() as u64;
            continue;
        }
        stats.gfwd_bias_windows += 1;

        if is_short && passed_glocal {
            // Already have clean UNIHIT glocal posteriors for this short window!
            let env = build_tight_envelope(
                ws,
                1,
                wlen,
                m,
                w_cm,
                &scratch.post_m,
                gfwd_bits,
                n2_bias,
            );
            stats.envelopes += 1;
            envelopes.push(env);
        } else {
            // Segment multi-domain / wide window into tight candidate spans, then re-decode each
            // individual span with UNIHIT glocal Forward+Backward for razor-sharp HMM bands!
            let spans = segment_window_spans(
                wlen,
                m,
                w_cm,
                &scratch.post_m,
                &scratch.post_b[..=wlen],
                &scratch.post_e[..=wlen],
            );
            for (rs, re) in spans {
                let sub = &wseq[rs - 1..re];
                let slen = sub.len();
                let u_prof = if passed_glocal {
                    bundle.glocal_f32.as_raw(slen, false)
                } else {
                    bundle.local_f32.as_raw(slen, false)
                };
                scratch.ensure_fb(slen, m, row_floats);
                let u_nats = unsafe {
                    ifast_p7_forward(
                        isa,
                        &u_prof,
                        sub.as_ptr(),
                        slen,
                        scratch.fwd_m.as_mut_ptr(),
                        scratch.fwd_i.as_mut_ptr(),
                        scratch.fwd_d.as_mut_ptr(),
                        scratch.fwd_scales.as_mut_ptr(),
                        scratch.fwd_x.as_mut_ptr(),
                    )
                };
                let u_bits = nats_to_bits(u_nats, slen);
                let u_thr = if passed_glocal { gfwd_thr } else { lfwd_thr };
                if u_bits < u_thr - 1.5 {
                    continue;
                }
                let mut u_compo = [0.0f32; 4];
                unsafe {
                    ifast_p7_backward_posterior(
                        isa,
                        &u_prof,
                        sub.as_ptr(),
                        slen,
                        scratch.fwd_m.as_ptr(),
                        scratch.fwd_i.as_ptr(),
                        scratch.fwd_d.as_ptr(),
                        scratch.fwd_scales.as_ptr(),
                        scratch.fwd_x.as_ptr(),
                        scratch.post_m.as_mut_ptr(),
                        std::ptr::null_mut(),
                        scratch.post_b.as_mut_ptr(),
                        scratch.post_e.as_mut_ptr(),
                        u_compo.as_mut_ptr(),
                    );
                }
                let u_bias = if thresholds.do_bias {
                    posterior_null2_bias_bits(u_compo, bundle.null, bundle.n2omega)
                } else {
                    0.0
                };
                if thresholds.do_bias && (u_bits - u_bias) < u_thr - 1.5 {
                    continue;
                }
                let env = build_tight_envelope(
                    ws + rs - 1,
                    1,
                    slen,
                    m,
                    w_cm,
                    &scratch.post_m,
                    u_bits,
                    u_bias,
                );
                stats.envelopes += 1;
                envelopes.push(env);
            }
        }
        stats.ns_back += t_bk.elapsed().as_nanos() as u64;
    }

    envelopes
}

/// Segment a wide or multi-domain window into 1-based inclusive candidate spans `(rs, re)`.
fn segment_window_spans(
    wlen: usize,
    m: usize,
    w_cm: usize,
    post_m: &[f32],
    post_b: &[f32],
    post_e: &[f32],
) -> Vec<(usize, usize)> {
    let stride = m + 1;
    let mut b_mass = vec![0.0f32; wlen + 1];
    let mut e_mass = vec![0.0f32; wlen + 1];
    for i in 1..=wlen {
        b_mass[i] = post_b[i] + if i == 1 { post_m[stride + 1] } else { 0.0 };
        e_mass[i] = post_e[i];
    }

    let mut regions: Vec<(usize, usize)> = Vec::new();
    let mut in_dom = false;
    let mut dom_start = 1usize;
    let mut dom_b_acc = 0.0f32;
    let mut dom_e_acc = 0.0f32;
    let pad = (w_cm / 2).clamp(24, 64);
    let min_dom_len = (m / 2).max(12);

    for i in 1..=wlen {
        let pb = b_mass[i];
        let pe = e_mass[i];
        if !in_dom {
            dom_b_acc += pb;
            if dom_b_acc >= 0.05 {
                in_dom = true;
                dom_start = i;
                dom_e_acc = pe;
            }
        } else {
            dom_e_acc += pe;
            let at_end =
                dom_e_acc >= (dom_b_acc * 0.85).max(0.5) && i >= dom_start + min_dom_len;
            if at_end {
                let ps = dom_start.saturating_sub(pad).max(1);
                let pe_pos = (i + pad).min(wlen);
                regions.push((ps, pe_pos));
                in_dom = false;
                dom_b_acc = 0.0;
                dom_e_acc = 0.0;
            } else {
                dom_b_acc = (dom_b_acc + pb).min(1.0);
            }
        }
    }
    if in_dom {
        let ps = dom_start.saturating_sub(pad).max(1);
        regions.push((ps, wlen));
    }

    if regions.is_empty() {
        let mut res_p = vec![0.0f32; wlen + 1];
        for i in 1..=wlen {
            let row = &post_m[i * stride..(i + 1) * stride];
            let mut s = 0.0f32;
            for k in 1..=m {
                s += row[k];
            }
            res_p[i] = s;
        }
        let mut i = 1usize;
        while i <= wlen {
            if res_p[i] > 1.0e-3 {
                let s = i;
                let mut e = i;
                while e < wlen && res_p[e + 1] > 1.0e-3 {
                    e += 1;
                }
                let ps = s.saturating_sub(pad).max(1);
                let pe = (e + pad).min(wlen);
                if let Some(last) = regions.last_mut() {
                    if ps <= last.1 + 8 {
                        last.1 = last.1.max(pe);
                    } else {
                        regions.push((ps, pe));
                    }
                } else {
                    regions.push((ps, pe));
                }
                i = e + 1;
            } else {
                i += 1;
            }
        }
    }

    if regions.is_empty() {
        regions.push((1, wlen));
    }

    let max_reg = (w_cm + 80).max(180);
    let mut final_regions: Vec<(usize, usize)> = Vec::with_capacity(regions.len());
    for (rs, re) in regions {
        if re - rs + 1 <= max_reg {
            final_regions.push((rs, re));
        } else {
            let step = (max_reg / 2).max(w_cm / 2).max(64);
            let mut p = rs;
            while p <= re {
                let end = (p + max_reg - 1).min(re);
                final_regions.push((p, end));
                if end >= re {
                    break;
                }
                p += step;
            }
        }
    }
    final_regions
}

/// Build a single razor-sharp HMM-banded envelope from a UNIHIT posterior matrix `post_m`.
/// Fills BOTH interior and terminal deleted columns so root states are never skipped,
/// and caps per-column band width to `max_col_band` around the posterior median so
/// false-positive noise envelopes stay strictly O(M * B^2) (< 1 ms).
fn build_tight_envelope(
    abs_start: usize,
    rs: usize,
    re: usize,
    m: usize,
    _w_cm: usize,
    post_m: &[f32],
    hmm_score: f32,
    hmm_bias: f32,
) -> CandidateEnvelope {
    let stride = m + 1;
    let env_len = re - rs + 1;
    let mut col_min = vec![0u16; m + 1];
    let mut col_max = vec![0u16; m + 1];

    // Tight tail probability tau = 1e-4 with +/-3 pad and max_col_band = 26
    let tau = 1.0e-4f32;
    let band_pad = 3usize;
    let max_col_band = 26usize;

    if env_len <= u16::MAX as usize {
        for k in 1..=m {
            let mut col_sum = 0.0f32;
            for pos in rs..=re {
                col_sum += post_m[pos * stride + k];
            }
            if col_sum > 1.0e-4 {
                let tail = col_sum * (tau * 0.5);
                let half = col_sum * 0.5;
                let mut acc = 0.0f32;
                let mut cmin = 1usize;
                let mut cmed = 1usize;
                let mut got_min = false;
                let mut got_med = false;
                for pos in rs..=re {
                    acc += post_m[pos * stride + k];
                    if !got_min && acc >= tail {
                        cmin = pos - rs + 1;
                        got_min = true;
                    }
                    if !got_med && acc >= half {
                        cmed = pos - rs + 1;
                        got_med = true;
                    }
                }
                acc = 0.0;
                let mut cmax = env_len;
                for pos in (rs..=re).rev() {
                    acc += post_m[pos * stride + k];
                    if acc >= tail {
                        cmax = pos - rs + 1;
                        break;
                    }
                }
                let mut lo = cmin.saturating_sub(band_pad).max(1);
                let mut hi = (cmax + band_pad).min(env_len);
                // Cap smeared false-positive column bands around the posterior median
                if hi - lo > max_col_band {
                    let half_b = max_col_band / 2;
                    lo = cmed.saturating_sub(half_b).max(1);
                    hi = (cmed + half_b).min(env_len);
                }
                col_min[k] = lo as u16;
                col_max[k] = hi as u16;
            }
        }

        // Fill interior AND boundary deleted columns cleanly (prevents skipping root states!)
        let first_nz = (1..=m).find(|&k| col_min[k] > 0);
        let last_nz = (1..=m).rev().find(|&k| col_max[k] > 0);
        if let (Some(f), Some(l)) = (first_nz, last_nz) {
            // Leading deleted columns 1..f
            for k in 1..f {
                col_min[k] = 1;
                col_max[k] = col_max[f];
            }
            // Trailing deleted columns (l+1)..=m
            for k in (l + 1)..=m {
                col_min[k] = col_min[l];
                col_max[k] = env_len as u16;
            }
            // Interior gaps
            for k in (f + 1)..=l {
                if col_min[k] == 0 {
                    col_min[k] = col_min[k - 1];
                }
            }
            for k in (f..l).rev() {
                if col_max[k] == 0 {
                    col_max[k] = col_max[k + 1];
                }
            }
            // Ensure monotonic non-decreasing bounds across consensus columns
            for k in 2..=m {
                if col_max[k] < col_max[k - 1] {
                    col_max[k] = col_max[k - 1];
                }
            }
            for k in (1..m).rev() {
                if col_min[k] > col_min[k + 1] {
                    col_min[k] = col_min[k + 1];
                }
            }
        }
    }

    CandidateEnvelope {
        start: abs_start + rs - 1,
        end: abs_start + re - 1,
        hmm_score,
        hmm_bias,
        col_min,
        col_max,
    }
}

/// HMM-derived window extent and per-column bands for Pass-2 truncated terminus DP.
#[derive(Debug, Clone)]
pub struct TerminalHint {
    pub eff_len: usize,
    pub col_min: Vec<u16>,
    pub col_max: Vec<u16>,
}

/// Fast terminal-anchored local Plan-7 HMM check on a short terminal slice (length `<= W`)
/// to gate Pass-2 truncated CM search and tighten the terminal window length `eff_len`:
///   - 5'-truncated (`is_5p == true`):  anchored at seq pos 1 (`N->N = 0, N->B = 1`), local M_k.
///   - 3'-truncated (`is_5p == false`): anchored at seq pos L (`C->C = 0, C->T = 1`), local M_k.
/// Using local entry+exit anchored at the terminus keeps `eff_len` tightly focused on the
/// terminal hit (even across large internal CM deletions) so QDB Pass-2 DP stays tiny & exact.
pub fn terminal_hmm_hint(
    bundle: &HmmFilterBundle,
    term_seq: &[u8],
    is_5p: bool,
    thresholds: &FilterThresholds,
    device: ComputeDevice,
    scratch: &mut HmmScratch,
) -> Option<TerminalHint> {
    let slen = term_seq.len();
    if slen < 10 {
        return None;
    }
    if thresholds.skip_all_hmm {
        return Some(TerminalHint {
            eff_len: slen,
            col_min: Vec::new(),
            col_max: Vec::new(),
        });
    }
    let isa = device.isa();
    let lfwd_thr = exp_inv_pvalue(bundle.evparam[4], bundle.evparam[5], thresholds.f3_lfwd);

    // Terminal-anchored local HMM profile (no flanking residues past the anchored terminus)
    let mut tprof = bundle.local_f32.as_raw(slen, false);
    let pl = (slen as f32) / ((slen + 1) as f32);
    let pm = 1.0f32 / ((slen + 1) as f32);
    if is_5p {
        tprof.x_nn = 0.0;
        tprof.x_nb = 1.0;
        tprof.x_cc = pl;
        tprof.x_ct = pm;
    } else {
        tprof.x_nn = pl;
        tprof.x_nb = pm;
        tprof.x_cc = 0.0;
        tprof.x_ct = 1.0;
    }

    // Fast score-only terminal-anchored Forward gate
    let tfwd_nats = unsafe {
        ifast_p7_forward(
            isa,
            &tprof,
            term_seq.as_ptr(),
            slen,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    let t_bits = nats_to_bits(tfwd_nats, slen);
    if t_bits < lfwd_thr.max(4.0) {
        return None;
    }

    // Run terminal-anchored Forward+Backward to find the tight terminal hit extent
    let m = bundle.local_f32.m;
    let row_floats = bundle.local_f32.q_vecs * bundle.local_f32.width;
    scratch.ensure_fb(slen, m, row_floats);
    unsafe {
        let _ = ifast_p7_forward(
            isa,
            &tprof,
            term_seq.as_ptr(),
            slen,
            scratch.fwd_m.as_mut_ptr(),
            scratch.fwd_i.as_mut_ptr(),
            scratch.fwd_d.as_mut_ptr(),
            scratch.fwd_scales.as_mut_ptr(),
            scratch.fwd_x.as_mut_ptr(),
        );
        ifast_p7_backward_posterior(
            isa,
            &tprof,
            term_seq.as_ptr(),
            slen,
            scratch.fwd_m.as_ptr(),
            scratch.fwd_i.as_ptr(),
            scratch.fwd_d.as_ptr(),
            scratch.fwd_scales.as_ptr(),
            scratch.fwd_x.as_ptr(),
            scratch.post_m.as_mut_ptr(),
            std::ptr::null_mut(),
            scratch.post_b.as_mut_ptr(),
            scratch.post_e.as_mut_ptr(),
            std::ptr::null_mut(),
        );
    }

    let mp1 = m + 1;
    let mut first_pos = 0usize;
    let mut last_pos = 0usize;
    for i in 1..=slen {
        let off = i * mp1;
        let mut psum = 0.0f32;
        for k in 1..=m {
            psum += scratch.post_m[off + k];
        }
        if psum >= 0.05 {
            if first_pos == 0 {
                first_pos = i;
            }
            last_pos = i;
        }
    }

    if first_pos == 0 {
        return None;
    }

    // Verify posterior mass is actually anchored near the terminus (within 32 bp)
    if is_5p && first_pos > 32 {
        return None;
    }
    if !is_5p && last_pos + 32 < slen {
        return None;
    }

    let eff = if is_5p {
        (last_pos + 24).min(slen)
    } else {
        (slen - first_pos + 1 + 24).min(slen)
    }
    .max(24)
    .min(slen);

    Some(TerminalHint {
        eff_len: eff,
        col_min: Vec::new(),
        col_max: Vec::new(),
    })
}
