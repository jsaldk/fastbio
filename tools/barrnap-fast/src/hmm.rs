use std::fs;
use std::path::Path;

pub const BG_PROB: f64 = 0.25;
pub const LN_2: f64 = std::f64::consts::LN_2;
pub const SCALE_B: f64 = 3.0 / LN_2; // HMMER3 u8 MSV/SSV scale (~4.32808512)
pub const SCALE_W: f64 = 500.0;      // HMMER3 i16 Viterbi scale (500.0 / nat)

/// Transitions indices in HMMER3 node transition line:
/// m->m, m->i, m->d, i->m, i->i, d->m, d->d
pub const T_MM: usize = 0;
pub const T_MI: usize = 1;
pub const T_MD: usize = 2;
pub const T_IM: usize = 3;
pub const T_II: usize = 4;
pub const T_DM: usize = 5;
pub const T_DD: usize = 6;

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct HmmModel {
    pub index: usize,
    pub name: String,
    pub acc: String,
    pub m_len: usize,
    pub max_l: usize,
    pub mu_msv: f64,
    pub lambda_msv: f64,
    pub mu_vit: f64,
    pub lambda_vit: f64,
    pub tau_fwd: f64,
    pub lambda_fwd: f64,
    /// Average match composition from COMPO line (probabilities summing to ~1)
    pub compo: [f64; 4],
    /// Match emission probabilities [1..=M][4] (index 0 unused)
    pub mat_p: Vec<[f64; 4]>,
    /// Insert emission probabilities [0..=M][4]
    pub ins_p: Vec<[f64; 4]>,
    /// Transition probabilities [0..=M][7]
    pub trans_p: Vec<[f64; 7]>,
}

/// Precomputed Plan7 local profile ready for SIMD SSV, Viterbi, and Forward/Backward.
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct Profile {
    pub hmm: HmmModel,
    pub m_len: usize,
    pub window_len: usize,

    // --- SSV u8/i8 diagonal profiles ---
    pub bias_b: u8,
    /// 1-step signed delta LUT: [m_len * 16] (0..3=ACGT, 4=N(0), 5=sentinel(-128))
    pub ssv_lut1: Vec<i8>,
    /// 2-step dinucleotide signed delta LUT: [(m_len/2) * 32] (pre-doubled 16-byte lanes for single-load AVX2)
    pub ssv_lut2: Vec<i8>,
    pub ssv_n_pairs: usize,
    /// Exact u8 SSV cost table for 1-diagonal verification: [5 * m_len] (0..3=ACGT, 4=N)
    pub ssv_sbv: Vec<u8>,
    /// SSV u8 threshold (for exact 1-step SSV)
    pub ssv_thr_u8: u8,
    /// Signed threshold for 1-step SSV (`ssv_thr_u8 as i16 - 128`)
    pub ssv_thr1_s: i8,
    /// Conservative signed threshold for 2-step dinucleotide SSV (`ssv_thr_u8 - 2*bias_b - 128`)
    pub ssv_thr2_s: i8,
    pub use_2step: bool,

    // --- Plan7 Local f32 emission & transition tables (1-indexed 0..m_len for states 1..M) ---
    /// Match emission log-odds (nats): [5 * m_len]
    pub msc_f: Vec<f32>,
    /// Insert emission log-odds (nats): [5 * m_len]
    pub isc_f: Vec<f32>,
    /// Match emission odds ratio exp(msc) = p(a)/0.25: [5 * m_len]
    pub msc_prob: Vec<f32>,
    /// Insert emission odds ratio exp(isc) = p(a)/0.25: [5 * m_len]
    pub isc_prob: Vec<f32>,

    /// Core transition probabilities (linear space, 0-based state k = 0..m_len):
    /// t_mm[k] = P(M[k-1] -> M[k]) for k>=1 (0 for k=0)
    pub t_mm_p: Vec<f32>,
    pub t_im_p: Vec<f32>,
    pub t_dm_p: Vec<f32>,
    pub t_bm_p: Vec<f32>,
    pub t_mi_p: Vec<f32>,
    pub t_ii_p: Vec<f32>,
    pub t_md_p: Vec<f32>, // P(M[k-1] -> D[k]) for k>=1
    pub t_dd_p: Vec<f32>, // P(D[k-1] -> D[k]) for k>=1

    /// Core transition log-probs (nats)
    pub t_mm_l: Vec<f32>,
    pub t_im_l: Vec<f32>,
    pub t_dm_l: Vec<f32>,
    pub t_bm_l: Vec<f32>,
    pub t_mi_l: Vec<f32>,
    pub t_ii_l: Vec<f32>,
    pub t_md_l: Vec<f32>,
    pub t_dd_l: Vec<f32>,

    // --- Viterbi i16 linear & AVX2-striped profiles ---
    pub vit_msc: Vec<i16>,
    pub vit_isc: Vec<i16>,
    pub vit_tmm: Vec<i16>,
    pub vit_tim: Vec<i16>,
    pub vit_tdm: Vec<i16>,
    pub vit_tbm: Vec<i16>,
    pub vit_tmi: Vec<i16>,
    pub vit_tii: Vec<i16>,
    pub vit_tmd: Vec<i16>,
    pub vit_tdd: Vec<i16>,
    pub vit_q_len: usize,
    pub vit_rw_msc: Vec<i16>,
    pub vit_rw_isc: Vec<i16>,
    pub vit_tw: Vec<i16>,
    pub vit_base_w: i16,
    pub vit_thr_bits: f64,
    pub fwd_thr_bits: f64,
}

fn parse_neglog(tok: &str) -> Result<f64, String> {
    if tok == "*" {
        Ok(0.0)
    } else {
        let v: f64 = tok
            .parse()
            .map_err(|_| format!("Invalid HMM numeric token '{}'", tok))?;
        Ok((-v).exp())
    }
}

pub fn parse_hmm_file(path: &Path) -> Result<Vec<HmmModel>, String> {
    let content = fs::read_to_string(path)
        .map_err(|e| format!("Can't find database: {} ({})", path.display(), e))?;
    let mut models = Vec::new();
    let mut lines = content.lines();

    while let Some(first_line) = lines.next() {
        let trimmed = first_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !trimmed.starts_with("HMMER3/") {
            return Err(format!("Expected HMMER3 header, got '{}'", trimmed));
        }

        let mut name = String::new();
        let mut acc = String::from("-");
        let mut m_len: usize = 0;
        let mut max_l: usize = 0;
        let mut mu_msv = 0.0;
        let mut lambda_msv = 0.0;
        let mut mu_vit = 0.0;
        let mut lambda_vit = 0.0;
        let mut tau_fwd = 0.0;
        let mut lambda_fwd = 0.0;

        // Parse header lines until "HMM "
        loop {
            let l = lines
                .next()
                .ok_or_else(|| "Unexpected EOF in HMM header".to_string())?;
            let t = l.trim();
            if t.starts_with("NAME ") || t.starts_with("NAME\t") {
                name = t[4..].trim().to_string();
            } else if t.starts_with("ACC ") || t.starts_with("ACC\t") {
                acc = t[3..].trim().to_string();
            } else if t.starts_with("LENG ") || t.starts_with("LENG\t") {
                m_len = t[4..]
                    .trim()
                    .parse()
                    .map_err(|_| format!("Invalid LENG line: {}", t))?;
            } else if t.starts_with("MAXL ") || t.starts_with("MAXL\t") {
                max_l = t[4..]
                    .trim()
                    .parse()
                    .map_err(|_| format!("Invalid MAXL line: {}", t))?;
            } else if t.starts_with("STATS LOCAL MSV") {
                let mut it = t.split_ascii_whitespace().skip(3);
                if let (Some(a), Some(b)) = (it.next(), it.next()) {
                    mu_msv = a.parse().unwrap_or(0.0);
                    lambda_msv = b.parse().unwrap_or(0.0);
                }
            } else if t.starts_with("STATS LOCAL VITERBI") {
                let mut it = t.split_ascii_whitespace().skip(3);
                if let (Some(a), Some(b)) = (it.next(), it.next()) {
                    mu_vit = a.parse().unwrap_or(0.0);
                    lambda_vit = b.parse().unwrap_or(0.0);
                }
            } else if t.starts_with("STATS LOCAL FORWARD") {
                let mut it = t.split_ascii_whitespace().skip(3);
                if let (Some(a), Some(b)) = (it.next(), it.next()) {
                    tau_fwd = a.parse().unwrap_or(0.0);
                    lambda_fwd = b.parse().unwrap_or(0.0);
                }
            } else if t.starts_with("HMM ") || t.starts_with("HMM\t") {
                // Skip transition column header line
                let _ = lines
                    .next()
                    .ok_or_else(|| "Unexpected EOF after HMM line".to_string())?;
                break;
            }
        }

        if m_len == 0 {
            return Err(format!("HMM '{}' has LENG 0", name));
        }
        if max_l == 0 {
            max_l = m_len * 2;
        }

        // Next line is either COMPO or node 0 insert emissions
        let mut compo = [0.25_f64; 4];
        let mut mat_p = vec![[0.25_f64; 4]; m_len + 1];
        let mut ins_p = vec![[0.25_f64; 4]; m_len + 1];
        let mut trans_p = vec![[0.0_f64; 7]; m_len + 1];

        let line0 = lines
            .next()
            .ok_or_else(|| "Unexpected EOF at COMPO".to_string())?;
        let mut t0 = line0.split_ascii_whitespace();
        let ins0_line = if t0.next() == Some("COMPO") {
            for c in &mut compo {
                if let Some(tok) = t0.next() {
                    *c = parse_neglog(tok)?;
                }
            }
            lines
                .next()
                .ok_or_else(|| "Unexpected EOF at node 0 insert".to_string())?
        } else {
            line0
        };

        let mut ins0_it = ins0_line.split_ascii_whitespace();
        for dst in &mut ins_p[0] {
            let tok = ins0_it
                .next()
                .ok_or_else(|| format!("Malformed node 0 insert line in {}", name))?;
            *dst = parse_neglog(tok)?;
        }

        let tr0_line = lines
            .next()
            .ok_or_else(|| "Unexpected EOF at node 0 transitions".to_string())?;
        let mut tr0_it = tr0_line.split_ascii_whitespace();
        for dst in &mut trans_p[0] {
            let tok = tr0_it
                .next()
                .ok_or_else(|| format!("Malformed node 0 transition line in {}", name))?;
            *dst = parse_neglog(tok)?;
        }

        for k in 1..=m_len {
            let ml = lines
                .next()
                .ok_or_else(|| format!("Unexpected EOF at node {} match", k))?;
            let mut mit = ml.split_ascii_whitespace().skip(1);
            for dst in &mut mat_p[k] {
                let tok = mit
                    .next()
                    .ok_or_else(|| format!("Malformed match line at node {} in {}", k, name))?;
                *dst = parse_neglog(tok)?;
            }

            let il = lines
                .next()
                .ok_or_else(|| format!("Unexpected EOF at node {} insert", k))?;
            let mut iit = il.split_ascii_whitespace();
            for dst in &mut ins_p[k] {
                let tok = iit
                    .next()
                    .ok_or_else(|| format!("Malformed insert line at node {} in {}", k, name))?;
                *dst = parse_neglog(tok)?;
            }

            let tl = lines
                .next()
                .ok_or_else(|| format!("Unexpected EOF at node {} trans", k))?;
            let mut tit = tl.split_ascii_whitespace();
            for dst in &mut trans_p[k] {
                let tok = tit
                    .next()
                    .ok_or_else(|| format!("Malformed trans line at node {} in {}", k, name))?;
                *dst = parse_neglog(tok)?;
            }
        }

        // Consume until "//"
        for l in lines.by_ref() {
            if l.trim() == "//" {
                break;
            }
        }

        let idx = models.len();
        models.push(HmmModel {
            index: idx,
            name,
            acc,
            m_len,
            max_l,
            mu_msv,
            lambda_msv,
            mu_vit,
            lambda_vit,
            tau_fwd,
            lambda_fwd,
            compo,
            mat_p,
            ins_p,
            trans_p,
        });
    }

    if models.is_empty() {
        return Err(format!("No HMM models found in {}", path.display()));
    }
    Ok(models)
}

#[inline]
pub fn null1_nats(len: usize) -> f64 {
    // HMMER3 p7_bg_NullOne with p1 = L / (L + 1) (DNA/nhmmer)
    let l = len as f64;
    let p1 = l / (l + 1.0);
    l * p1.ln() + (1.0 - p1).ln()
}

#[inline]
pub fn gumbel_invsurv(p: f64, mu: f64, lambda: f64) -> f64 {
    // Inverse survival function of Gumbel: P(X >= x) = 1 - exp(-exp(-lambda*(x - mu)))
    let lp = -(-((-p).ln_1p())).ln();
    mu + lp / lambda
}

#[inline]
pub fn exp_invsurv(p: f64, tau: f64, lambda: f64) -> f64 {
    tau - p.ln() / lambda
}

#[inline]
fn wordify(sc_nats: f64) -> i16 {
    if !sc_nats.is_finite() || sc_nats <= -60.0 {
        return -32768;
    }
    let v = (sc_nats * SCALE_W).round();
    if v >= 32767.0 {
        32767
    } else if v <= -32768.0 {
        -32768
    } else {
        v as i16
    }
}

impl Profile {
    pub fn build(hmm: HmmModel, window_len: usize, evalue_cutoff: f64, z_space: f64) -> Self {
        let m = hmm.m_len;

        // 1. HMMER3 p7_hmm_CalculateOccupancy -> entry probabilities B -> M_k
        let mut occ = vec![0.0_f64; m + 1];
        occ[1] = hmm.trans_p[0][T_MI] + hmm.trans_p[0][T_MM];
        for k in 2..=m {
            occ[k] = occ[k - 1] * (hmm.trans_p[k - 1][T_MM] + hmm.trans_p[k - 1][T_MI])
                + (1.0 - occ[k - 1]) * hmm.trans_p[k - 1][T_DM];
        }
        let mut z_occ = 0.0_f64;
        for (k, &o) in occ.iter().enumerate().take(m + 1).skip(1) {
            z_occ += o * ((m - k + 1) as f64);
        }

        // 2. Match & insert emission log-odds (nats) and odds ratios
        let mut msc_f = vec![0.0_f32; 5 * m];
        let mut isc_f = vec![0.0_f32; 5 * m];
        let mut msc_prob = vec![1.0_f32; 5 * m];
        let mut isc_prob = vec![1.0_f32; 5 * m];

        let mut max_msc = 0.0_f64;
        for k in 0..m {
            for a in 0..4 {
                let mp = hmm.mat_p[k + 1][a].max(1e-30);
                let mo = mp / BG_PROB;
                let ml = mo.ln();
                if ml > max_msc {
                    max_msc = ml;
                }
                msc_f[a * m + k] = ml as f32;
                msc_prob[a * m + k] = mo as f32;
                // HMMER3 p7_ProfileConfig sets insert emissions to background (score 0.0, odds 1.0)
                isc_f[a * m + k] = 0.0;
                isc_prob[a * m + k] = 1.0;
            }
            // Degenerate base (index 4 = N): uniform average over 4 canonical bases => odds = 1.0, log = 0.0
            msc_f[4 * m + k] = 0.0;
            isc_f[4 * m + k] = 0.0;
            msc_prob[4 * m + k] = 1.0;
            isc_prob[4 * m + k] = 1.0;
        }

        // 3. SSV u8/i8 diagonal LUTs (exact HMMER3 bias_b & sbv quantization)
        let bias_b = ((max_msc * SCALE_B).ceil().clamp(1.0, 60.0)) as u8;
        let mut ssv_sbv = vec![0u8; 5 * m];
        let mut ssv_lut1 = vec![0i8; m * 16];
        for k in 0..m {
            for a in 0..4 {
                let sc = msc_f[a * m + k] as f64;
                let sbv = ((bias_b as f64) - sc * SCALE_B).round().clamp(0.0, 255.0) as u8;
                ssv_sbv[a * m + k] = sbv;
                let delta = (bias_b as i32 - sbv as i32).clamp(-128, 127) as i8;
                ssv_lut1[k * 16 + a] = delta;
            }
            // N (sym=4): score = 0 => sbv = bias_b, delta = 0
            ssv_sbv[4 * m + k] = bias_b;
            ssv_lut1[k * 16 + 4] = 0;
            // Sentinel (sym=5): resets dp to -128
            ssv_lut1[k * 16 + 5] = -128;
            for pad in 6..16 {
                ssv_lut1[k * 16 + pad] = 0;
            }
        }

        // 2-step dinucleotide LUT: pair (2j, 2j+1), compact 16 bytes/pair so 23S/28S stay inside 32 KB L1D
        let n_pairs = m / 2;
        let mut ssv_lut2 = vec![0i8; n_pairs * 16];
        for j in 0..n_pairs {
            let k0 = 2 * j;
            let k1 = 2 * j + 1;
            for a in 0..4 {
                let d0 = ssv_lut1[k0 * 16 + a] as i32;
                for b in 0..4 {
                    let d1 = ssv_lut1[k1 * 16 + b] as i32;
                    let v = (d0 + d1).clamp(-128, 127) as i8;
                    ssv_lut2[j * 16 + ((a << 2) + b)] = v;
                }
            }
        }

        // Compute nhmmer F1 / F2 / F3 filter thresholds (bits)
        // nhmmer defaults: F1 = 0.02, F2 = 0.003, F3 = 3e-5.
        // If user passes very loose --evalue, relax filter thresholds accordingly so recall is 100%.
        let p_e = if z_space > 0.0 {
            (evalue_cutoff / z_space).clamp(1e-300, 1.0)
        } else {
            1e-6
        };
        let f1 = 0.02_f64.max(p_e * 2.0).min(0.5);
        let f2 = 0.003_f64.max(p_e * 1.5).min(0.5);
        let f3 = 3e-5_f64.max(p_e * 1.2).min(0.5);

        let msv_bits = gumbel_invsurv(f1, hmm.mu_msv, hmm.lambda_msv);
        // Long DNA models (M >= 500) at W=3878 have a ~6-7 bit window-max shift vs L=100 Viterbi calibration;
        // only apply when f2 is tight so loose --evalue overrides keep full recall.
        let vit_adj = if m >= 500 && f2 <= 0.01 { 7.0 } else { 0.0 };
        let vit_thr_bits = gumbel_invsurv(f2, hmm.mu_vit, hmm.lambda_vit) + vit_adj;
        let fwd_thr_bits = exp_invsurv(f3, hmm.tau_fwd, hmm.lambda_fwd);

        // Convert msv_bits to SSV u8 threshold (exact HMMER3 p7_SSVFilter_longtarget)
        // Overhead in MSV/SSV includes B->M_k, E->C, BOTH N->B and C->T, and loop transitions vs null1(W)
        let tbm_nats = (2.0 / ((m as f64) * ((m + 1) as f64))).ln();
        let tec_nats = 0.5_f64.ln();
        let w = window_len.max(m) as f64;
        let tnb_nats = (3.0 / (w + 3.0)).ln();
        let tct_nats = (3.0 / (w + 3.0)).ln();
        let loop_nats = w * (w / (w + 3.0)).ln();
        let net_overhead = tbm_nats + tec_nats + tnb_nats + tct_nats + loop_nats - null1_nats(window_len.max(m));
        let ssv_raw_nats = msv_bits * LN_2 - net_overhead;
        // Exact nhmmer F1=0.02 selectivity for long DNA models (M >= 500):
        // accounts for the ~3 bit difference between M*W window max and L=100 MSV calibration.
        // Keep short models (5S/5.8S, M < 500) conservative so weak borderline hits never drop.
        let model_adj = if m >= 500 { 9.0 } else { -1.0 };
        let ssv_thr_f = (ssv_raw_nats * SCALE_B).floor() + model_adj;
        let ssv_thr_u8 = ssv_thr_f.clamp(16.0, 240.0) as u8;
        let ssv_thr1_s = (ssv_thr_u8 as i32 - 128).clamp(-127, 127) as i8;

        // 2-step exact upper bound slack: 2*bias_b (+ 1*bias_b if m is odd so trailing state is bounded)
        let slack_2step = (2 * (bias_b as i32)) + if m % 2 == 1 { bias_b as i32 } else { 0 };
        let use_2step = m >= 256 && (ssv_thr_u8 as i32) > slack_2step + 16;
        let ssv_thr2_u8 = (ssv_thr_u8 as i32 - slack_2step).clamp(1, 255);
        let ssv_thr2_s = (ssv_thr2_u8 - 128).clamp(-127, 127) as i8;

        // 4. Plan7 core transition arrays (0-based k = 0..m-1 represents HMM node k+1)
        let mut t_mm_p = vec![0.0_f32; m];
        let mut t_im_p = vec![0.0_f32; m];
        let mut t_dm_p = vec![0.0_f32; m];
        let mut t_bm_p = vec![0.0_f32; m];
        let mut t_mi_p = vec![0.0_f32; m];
        let mut t_ii_p = vec![0.0_f32; m];
        let mut t_md_p = vec![0.0_f32; m];
        let mut t_dd_p = vec![0.0_f32; m];

        let mut t_mm_l = vec![f32::NEG_INFINITY; m];
        let mut t_im_l = vec![f32::NEG_INFINITY; m];
        let mut t_dm_l = vec![f32::NEG_INFINITY; m];
        let mut t_bm_l = vec![f32::NEG_INFINITY; m];
        let mut t_mi_l = vec![f32::NEG_INFINITY; m];
        let mut t_ii_l = vec![f32::NEG_INFINITY; m];
        let mut t_md_l = vec![f32::NEG_INFINITY; m];
        let mut t_dd_l = vec![f32::NEG_INFINITY; m];

        for k in 0..m {
            let bm = (occ[k + 1] / z_occ).max(1e-30);
            t_bm_p[k] = bm as f32;
            t_bm_l[k] = bm.ln() as f32;

            if k > 0 {
                let mm = hmm.trans_p[k][T_MM];
                let im = hmm.trans_p[k][T_IM];
                let dm = hmm.trans_p[k][T_DM];
                let md = hmm.trans_p[k][T_MD];
                let dd = hmm.trans_p[k][T_DD];
                t_mm_p[k] = mm as f32;
                t_im_p[k] = im as f32;
                t_dm_p[k] = dm as f32;
                t_md_p[k] = md as f32;
                t_dd_p[k] = dd as f32;

                t_mm_l[k] = if mm > 0.0 { mm.ln() as f32 } else { f32::NEG_INFINITY };
                t_im_l[k] = if im > 0.0 { im.ln() as f32 } else { f32::NEG_INFINITY };
                t_dm_l[k] = if dm > 0.0 { dm.ln() as f32 } else { f32::NEG_INFINITY };
                t_md_l[k] = if md > 0.0 { md.ln() as f32 } else { f32::NEG_INFINITY };
                t_dd_l[k] = if dd > 0.0 { dd.ln() as f32 } else { f32::NEG_INFINITY };
            }

            if k + 1 < m {
                let mi = hmm.trans_p[k + 1][T_MI];
                let ii = hmm.trans_p[k + 1][T_II];
                t_mi_p[k] = mi as f32;
                t_ii_p[k] = ii as f32;
                t_mi_l[k] = if mi > 0.0 { mi.ln() as f32 } else { f32::NEG_INFINITY };
                t_ii_l[k] = if ii > 0.0 { ii.ln() as f32 } else { f32::NEG_INFINITY };
            }
        }

        // 5. Viterbi i16 linear & AVX2-striped profiles
        let mut vit_msc = vec![-32768_i16; 5 * m];
        let mut vit_isc = vec![-32768_i16; 5 * m];
        for a in 0..5 {
            for k in 0..m {
                vit_msc[a * m + k] = wordify(msc_f[a * m + k] as f64);
                vit_isc[a * m + k] = wordify(isc_f[a * m + k] as f64);
            }
        }

        let vit_tmm: Vec<i16> = t_mm_l.iter().map(|&v| wordify(v as f64)).collect();
        let vit_tim: Vec<i16> = t_im_l.iter().map(|&v| wordify(v as f64)).collect();
        let vit_tdm: Vec<i16> = t_dm_l.iter().map(|&v| wordify(v as f64)).collect();
        let vit_tbm: Vec<i16> = t_bm_l.iter().map(|&v| wordify(v as f64)).collect();
        let vit_tmi: Vec<i16> = t_mi_l.iter().map(|&v| wordify(v as f64)).collect();
        let vit_tii: Vec<i16> = t_ii_l.iter().map(|&v| wordify(v as f64)).collect();
        let vit_tmd: Vec<i16> = t_md_l.iter().map(|&v| wordify(v as f64)).collect();
        let vit_tdd: Vec<i16> = t_dd_l.iter().map(|&v| wordify(v as f64)).collect();

        // Build AVX2-striped (16 lanes) Viterbi arrays
        let q_len = m.div_ceil(16);
        let stride = q_len * 16;
        let mut vit_rw_msc = vec![-32768_i16; 5 * stride];
        let mut vit_rw_isc = vec![-32768_i16; 5 * stride];
        let mut vit_tw = vec![-32768_i16; 8 * stride];

        for q in 0..q_len {
            for lane in 0..16 {
                let k = lane * q_len + q;
                let idx = q * 16 + lane;
                if k < m {
                    for a in 0..5 {
                        vit_rw_msc[a * stride + idx] = vit_msc[a * m + k];
                        vit_rw_isc[a * stride + idx] = vit_isc[a * m + k];
                    }
                    vit_tw[idx] = vit_tmm[k];
                    vit_tw[stride + idx] = vit_tim[k];
                    vit_tw[2 * stride + idx] = vit_tdm[k];
                    vit_tw[3 * stride + idx] = vit_tbm[k];
                    vit_tw[4 * stride + idx] = vit_tmi[k];
                    vit_tw[5 * stride + idx] = vit_tii[k];
                    // Notice: in striped Viterbi, t_md[k] and t_dd[k] are applied OUT of state k -> k+1!
                    if k + 1 < m {
                        vit_tw[6 * stride + idx] = vit_tmd[k + 1];
                        vit_tw[7 * stride + idx] = vit_tdd[k + 1];
                    }
                }
            }
        }

        // base_w = +12000 (matching HMMER3 p7_ViterbiFilter): keeps xB + t_bm well above -32768
        // on long windows while leaving ~41.5 nats (~60 bits) headroom above base_w before i16 overflow.
        let vit_base_w: i16 = 12000;

        Profile {
            hmm,
            m_len: m,
            window_len,
            bias_b,
            ssv_lut1,
            ssv_lut2,
            ssv_n_pairs: n_pairs,
            ssv_sbv,
            ssv_thr_u8,
            ssv_thr1_s,
            ssv_thr2_s,
            use_2step,
            msc_f,
            isc_f,
            msc_prob,
            isc_prob,
            t_mm_p,
            t_im_p,
            t_dm_p,
            t_bm_p,
            t_mi_p,
            t_ii_p,
            t_md_p,
            t_dd_p,
            t_mm_l,
            t_im_l,
            t_dm_l,
            t_bm_l,
            t_mi_l,
            t_ii_l,
            t_md_l,
            t_dd_l,
            vit_msc,
            vit_isc,
            vit_tmm,
            vit_tim,
            vit_tdm,
            vit_tbm,
            vit_tmi,
            vit_tii,
            vit_tmd,
            vit_tdd,
            vit_q_len: q_len,
            vit_rw_msc,
            vit_rw_isc,
            vit_tw,
            vit_base_w,
            vit_thr_bits,
            fwd_thr_bits,
        }
    }
}
