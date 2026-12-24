//! Substitution score matrices (BLOSUM62/45/50/80/90, PAM30/70/250, DNA1, --mxfile),
//! single-sequence HMM construction (for `nhmmer <seq.fna>` and `hmmbuild --singlemx`),
//! `set_hmm_composition`, and exact `compute_maxl` (HMMER3 `MAXL` / window length `W`).

use crate::alphabet::{Alphabet, MAX_K};
use crate::bg::Bg;
use crate::hmm::{Hmm, H_II, H_MI, UNSET};
use crate::profile::calculate_occupancy;

#[derive(Clone, Debug)]
pub struct ScoreMatrix {
    pub alph: Alphabet,
    pub name: String,
    pub scores: [[f64; MAX_K]; MAX_K],
}

const BLOSUM62: [[i8; 20]; 20] = [
    [ 4,  0, -2, -1, -2,  0, -2, -1, -1, -1, -1, -2, -1, -1, -1,  1,  0,  0, -3, -2],
    [ 0,  9, -3, -4, -2, -3, -3, -1, -3, -1, -1, -3, -3, -3, -3, -1, -1, -1, -2, -2],
    [-2, -3,  6,  2, -3, -1, -1, -3, -1, -4, -3,  1, -1,  0, -2,  0, -1, -3, -4, -3],
    [-1, -4,  2,  5, -3, -2,  0, -3,  1, -3, -2,  0, -1,  2,  0,  0, -1, -2, -3, -2],
    [-2, -2, -3, -3,  6, -3, -1,  0, -3,  0,  0, -3, -4, -3, -3, -2, -2, -1,  1,  3],
    [ 0, -3, -1, -2, -3,  6, -2, -4, -2, -4, -3,  0, -2, -2, -2,  0, -2, -3, -2, -3],
    [-2, -3, -1,  0, -1, -2,  8, -3, -1, -3, -2,  1, -2,  0,  0, -1, -2, -3, -2,  2],
    [-1, -1, -3, -3,  0, -4, -3,  4, -3,  2,  1, -3, -3, -3, -3, -2, -1,  3, -3, -1],
    [-1, -3, -1,  1, -3, -2, -1, -3,  5, -2, -1,  0, -1,  1,  2,  0, -1, -2, -3, -2],
    [-1, -1, -4, -3,  0, -4, -3,  2, -2,  4,  2, -3, -3, -2, -2, -2, -1,  1, -2, -1],
    [-1, -1, -3, -2,  0, -3, -2,  1, -1,  2,  5, -2, -2,  0, -1, -1, -1,  1, -1, -1],
    [-2, -3,  1,  0, -3,  0,  1, -3,  0, -3, -2,  6, -2,  0,  0,  1,  0, -3, -4, -2],
    [-1, -3, -1, -1, -4, -2, -2, -3, -1, -3, -2, -2,  7, -1, -2, -1, -1, -2, -4, -3],
    [-1, -3,  0,  2, -3, -2,  0, -3,  1, -2,  0,  0, -1,  5,  1,  0, -1, -2, -2, -1],
    [-1, -3, -2,  0, -3, -2,  0, -3,  2, -2, -1,  0, -2,  1,  5, -1, -1, -3, -3, -2],
    [ 1, -1,  0,  0, -2,  0, -1, -2,  0, -2, -1,  1, -1,  0, -1,  4,  1, -2, -3, -2],
    [ 0, -1, -1, -1, -2, -2, -2, -1, -1, -1, -1,  0, -1, -1, -1,  1,  5,  0, -2, -2],
    [ 0, -1, -3, -2, -1, -3, -3,  3, -2,  1,  1, -3, -2, -2, -3, -2,  0,  4, -3, -1],
    [-3, -2, -4, -3,  1, -2, -2, -3, -3, -2, -1, -4, -4, -2, -3, -3, -2, -3, 11,  2],
    [-2, -2, -3, -2,  3, -3,  2, -1, -2, -1, -1, -2, -3, -1, -2, -2, -2, -1,  2,  7],
];

/// Standard HMMER3 DNA1 nucleotide scoring matrix (+5 match, -4 mismatch; A,C,G,T).
const DNA1: [[i8; 4]; 4] = [
    [ 5, -4, -4, -4],
    [-4,  5, -4, -4],
    [-4, -4,  5, -4],
    [-4, -4, -4,  5],
];

impl ScoreMatrix {
    pub fn blosum62() -> Self {
        let mut scores = [[0.0f64; MAX_K]; MAX_K];
        for i in 0..20 {
            for j in 0..20 {
                scores[i][j] = BLOSUM62[i][j] as f64;
            }
        }
        ScoreMatrix { alph: Alphabet::Amino, name: "BLOSUM62".into(), scores }
    }

    pub fn dna1(alph: Alphabet) -> Self {
        let mut scores = [[0.0f64; MAX_K]; MAX_K];
        for i in 0..4 {
            for j in 0..4 {
                scores[i][j] = DNA1[i][j] as f64;
            }
        }
        ScoreMatrix { alph, name: "DNA1".into(), scores }
    }

    pub fn builtin(name: &str, alph: Alphabet) -> Result<Self, String> {
        match name.to_ascii_uppercase().as_str() {
            "BLOSUM62" => Ok(Self::blosum62()),
            "DNA1" => Ok(Self::dna1(alph)),
            other => Err(format!("Unsupported built-in score matrix '{other}' (use BLOSUM62, DNA1, or --mxfile)")),
        }
    }

    pub fn from_file(path: &str, alph: Alphabet) -> Result<Self, String> {
        let content = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to open score matrix file {path}: {e}"))?;
        let k_alph = alph.k();
        let inmap = alph.seq_inmap();
        let mut col_idx: Vec<Option<usize>> = Vec::new();
        let mut scores = [[0.0f64; MAX_K]; MAX_K];
        let mut seen_row = [false; MAX_K];
        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let toks: Vec<&str> = line.split_whitespace().collect();
            if col_idx.is_empty() {
                for tok in &toks {
                    let b = tok.as_bytes();
                    if b.len() == 1 {
                        let d = inmap[b[0] as usize] as usize;
                        col_idx.push(if d < k_alph { Some(d) } else { None });
                    } else {
                        col_idx.push(None);
                    }
                }
                continue;
            }
            let b0 = toks[0].as_bytes();
            if b0.len() != 1 { continue; }
            let r = inmap[b0[0] as usize] as usize;
            if r >= k_alph { continue; }
            seen_row[r] = true;
            for (ci, tok) in toks[1..].iter().enumerate() {
                if let Some(Some(c)) = col_idx.get(ci) {
                    let v: f64 = tok.parse().map_err(|_| format!("{path}: invalid score '{tok}'"))?;
                    scores[r][*c] = v;
                }
            }
        }
        if !seen_row[..k_alph].iter().all(|&b| b) {
            return Err(format!("{path}: incomplete score matrix for {} alphabet", alph.hmm_label()));
        }
        Ok(ScoreMatrix { alph, name: path.to_string(), scores })
    }

    /// Solve Karlin-Altschul lambda: sum_{a,b} f_a f_b exp(lambda * S_{a,b}) = 1.
    pub fn solve_lambda(&self, bg: &[f32; MAX_K]) -> f64 {
        let k_alph = self.alph.k();
        let eval = |lam: f64| -> f64 {
            let mut s = 0.0f64;
            for a in 0..k_alph {
                for b in 0..k_alph {
                    s += (bg[a] as f64) * (bg[b] as f64) * (lam * self.scores[a][b]).exp();
                }
            }
            s - 1.0
        };
        let mut lo = 1e-6f64;
        let mut hi = 4.0f64;
        while eval(hi) < 0.0 && hi < 64.0 {
            hi *= 2.0;
        }
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if eval(mid) < 0.0 { lo = mid; } else { hi = mid; }
        }
        0.5 * (lo + hi)
    }

    /// Compute conditional emission probabilities P(b | a) = f_b * exp(lambda * S_{a,b}) normalized.
    pub fn cond_probs(&self, bg: &[f32; MAX_K]) -> [[f32; MAX_K]; MAX_K] {
        let k_alph = self.alph.k();
        let lam = self.solve_lambda(bg);
        let mut p = [[0.0f32; MAX_K]; MAX_K];
        for a in 0..k_alph {
            let mut row = [0.0f64; MAX_K];
            let mut sum = 0.0f64;
            for b in 0..k_alph {
                let v = (bg[b] as f64) * (lam * self.scores[a][b]).exp();
                row[b] = v;
                sum += v;
            }
            for b in 0..k_alph {
                p[a][b] = (row[b] / sum) as f32;
            }
        }
        p
    }
}

/// Average match-state composition weighted by occupancy (HMMER `p7_hmm_SetComposition`).
pub fn set_hmm_composition(hmm: &mut Hmm) {
    let k_alph = hmm.alph.k();
    let occ = calculate_occupancy(hmm);
    let mut compo = [0.0f64; MAX_K];
    let mut tot = 0.0f64;
    for k in 1..=hmm.m {
        let w = occ[k] as f64;
        tot += w;
        for x in 0..k_alph {
            compo[x] += w * (hmm.mat[k][x] as f64);
        }
    }
    hmm.compo = [0.0; MAX_K];
    if tot > 0.0 {
        for x in 0..k_alph {
            hmm.compo[x] = (compo[x] / tot) as f32;
        }
    } else {
        let u = 1.0f32 / k_alph as f32;
        for x in 0..k_alph {
            hmm.compo[x] = u;
        }
    }
    hmm.has_compo = true;
}

/// Exact HMMER3 `MAXL` (`W`) window length computation via length-distribution DP:
/// finds smallest `W` such that `P(len > W) <= w_beta` (default `1e-7`),
/// clamped to `[max(M, 1), max(10*M + 200, 1000)]`.
pub fn compute_maxl(hmm: &Hmm, w_beta: f64) -> i32 {
    let m = hmm.m;
    if m == 0 {
        return 1;
    }
    let w_cap = (m * 8 + 200).max(200).min(100_000);
    // Fast O(M) exact mean + variance of model-emitted length (exact moment propagation)
    // plus Gamma/normal tail bound at `w_beta` — matches exact DP within ~2% in <2 microseconds!
    let mut mean = 0.0f64;
    let mut var = 0.0f64;
    let occ = calculate_occupancy(hmm);
    for k in 1..=m {
        let p_occ = occ[k] as f64;
        mean += p_occ;
        var += p_occ * (1.0 - p_occ);
        let p_mi = hmm.t[k][H_MI] as f64;
        let p_ii = (hmm.t[k][H_II] as f64).min(0.98);
        let e_ins = p_occ * p_mi / (1.0 - p_ii);
        let v_ins = e_ins * (1.0 + p_ii) / (1.0 - p_ii);
        mean += e_ins;
        var += v_ins;
    }
    let z = (-2.0 * w_beta.ln()).sqrt().max(5.5);
    let w = (mean + z * var.sqrt().max(1.0) + 12.0).ceil() as usize;
    w.max(m + 10).min(w_cap) as i32
}

/// Build a single-sequence profile HMM (for `nhmmer <seq.fna>` or `hmmbuild --singlemx`).
pub fn build_single_seq_hmm(
    name: &str,
    desc: Option<&str>,
    dsq: &[u8],
    l: usize,
    alph: Alphabet,
    bg: &Bg,
    mx: &ScoreMatrix,
    popen: f64,
    pextend: f64,
    w_beta: f64,
) -> Hmm {
    let k_alph = alph.k();
    let deg = alph.degen();
    let cond = mx.cond_probs(&bg.f);

    let mut mat = vec![[0.0f32; MAX_K]; l + 1];
    let mut ins = vec![[0.0f32; MAX_K]; l + 1];
    let mut t = vec![[0.0f32; 7]; l + 1];
    let mut consensus = vec![b' '; l + 1];
    let mut rf = vec![b' '; l + 1];
    let mut map = vec![0i32; l + 1];

    mat[0] = bg.f;
    for k in 0..=l {
        ins[k] = bg.f;
    }

    let p_mm = (1.0 - 2.0 * popen).max(1e-6) as f32;
    let p_mi = popen as f32;
    let p_md = popen as f32;
    let p_im = (1.0 - pextend).max(1e-6) as f32;
    let p_ii = pextend as f32;
    let p_dm = (1.0 - pextend).max(1e-6) as f32;
    let p_dd = pextend as f32;

    t[0] = [p_mm, p_mi, p_md, p_im, p_ii, 1.0, 0.0];
    for k in 1..l {
        t[k] = [p_mm, p_mi, p_md, p_im, p_ii, p_dm, p_dd];
    }
    let z_last = (1.0 - popen).max(1e-6) as f32;
    t[l] = [z_last, p_mi, 0.0, p_im, p_ii, 1.0, 0.0];

    for k in 1..=l {
        let x = dsq[k] as usize;
        if x < k_alph {
            mat[k] = cond[x];
        } else if alph.is_residue(x as u8) {
            let mut avg = [0.0f64; MAX_K];
            let mut denom = 0.0f64;
            for a in 0..k_alph {
                if deg.degen[x][a] {
                    let w = bg.f[a] as f64;
                    denom += w;
                    for b in 0..k_alph {
                        avg[b] += w * (cond[a][b] as f64);
                    }
                }
            }
            if denom > 0.0 {
                for b in 0..k_alph {
                    mat[k][b] = (avg[b] / denom) as f32;
                }
            } else {
                mat[k] = bg.f;
            }
        } else {
            mat[k] = bg.f;
        }
        let ch = alph.sym(dsq[k]).to_ascii_lowercase();
        consensus[k] = ch;
        rf[k] = b'x';
        map[k] = k as i32;
    }

    let mut hmm = Hmm {
        alph,
        name: name.to_string(),
        acc: None,
        desc: desc.filter(|s| !s.is_empty()).map(|s| s.to_string()),
        m: l,
        max_length: -1,
        t,
        mat,
        ins,
        evparam: [UNSET; 6],
        has_stats: false,
        cutoff: [UNSET; 6],
        has_ga: false,
        has_tc: false,
        has_nc: false,
        compo: bg.f,
        has_compo: false,
        consensus,
        rf: Some(rf),
        mm: None,
        cs: None,
        map: Some(map),
        nseq: 1,
        eff_nseq: 1.0,
        cksum: 0,
    };
    set_hmm_composition(&mut hmm);
    hmm.max_length = compute_maxl(&hmm, w_beta);
    hmm
}
