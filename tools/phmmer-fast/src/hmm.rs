/// HMMER3/f ASCII `.hmm` parser, summary statistics (`relent`, `compKL`),
/// and profile builder for `nhmmscan` (DNA/RNA K=4) and `hmmstat`.
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

use crate::matrix::{SearchProfile, SCORE_SCALE};

pub const AA_BG: [f64; 20] = [
    0.0787945, 0.0151600, 0.0535222, 0.0668298, 0.0397062,
    0.0695071, 0.0229198, 0.0590092, 0.0594422, 0.0963728,
    0.0237718, 0.0414386, 0.0482904, 0.0395639, 0.0540978,
    0.0683364, 0.0540687, 0.0673417, 0.0114135, 0.0304133,
];

pub const DNA_BG: [f64; 4] = [0.25, 0.25, 0.25, 0.25];

#[derive(Clone, Debug)]
pub struct HmmModel {
    pub name: String,
    pub acc: String,
    pub desc: String,
    pub alph: String,
    pub m_len: usize,
    pub k_alpha: usize,
    pub nseq: u64,
    pub eff_nseq: f64,
    pub compo: Vec<f64>,
    /// Match emission negative-log probabilities, [m_len][k_alpha].
    pub match_neg_ln: Vec<Vec<f64>>,
    /// Average gap open/extend transition probabilities.
    pub p_open: f64,
    pub p_ext: f64,
    pub ga: Option<f64>,
    pub nc: Option<f64>,
    pub tc: Option<f64>,
    pub mu: f64,
    pub lambda: f64,
}

impl HmmModel {
    pub fn bg_freqs(&self) -> Vec<f64> {
        if self.k_alpha == 4 {
            DNA_BG.to_vec()
        } else if self.k_alpha == 20 {
            AA_BG.to_vec()
        } else {
            vec![1.0 / (self.k_alpha.max(1) as f64); self.k_alpha]
        }
    }

    /// Mean relative entropy (bits) per match state relative to null background.
    pub fn relent(&self) -> f64 {
        if self.match_neg_ln.is_empty() {
            return 0.0;
        }
        let bg = self.bg_freqs();
        let ln2 = std::f64::consts::LN_2;
        let mut total = 0.0;
        for row in &self.match_neg_ln {
            for (k, &neg_ln_p) in row.iter().enumerate() {
                if k >= bg.len() {
                    break;
                }
                let p = (-neg_ln_p).exp();
                if p > 0.0 && bg[k] > 0.0 {
                    total += p * (p / bg[k]).ln() / ln2;
                }
            }
        }
        total / (self.match_neg_ln.len() as f64)
    }

    /// KL divergence (bits) of average model composition vs null background.
    pub fn comp_kl(&self) -> f64 {
        let bg = self.bg_freqs();
        let ln2 = std::f64::consts::LN_2;
        let mut avg = vec![0.0f64; self.k_alpha];
        if !self.compo.is_empty() && self.compo.len() >= self.k_alpha {
            for k in 0..self.k_alpha {
                avg[k] = (-self.compo[k]).exp();
            }
        } else if !self.match_neg_ln.is_empty() {
            for row in &self.match_neg_ln {
                for k in 0..self.k_alpha.min(row.len()) {
                    avg[k] += (-row[k]).exp();
                }
            }
            let inv = 1.0 / (self.match_neg_ln.len() as f64);
            for v in &mut avg {
                *v *= inv;
            }
        } else {
            return 0.0;
        }
        let mut kl = 0.0;
        for k in 0..self.k_alpha.min(bg.len()) {
            let p = avg[k];
            if p > 0.0 && bg[k] > 0.0 {
                kl += p * (p / bg[k]).ln() / ln2;
            }
        }
        kl
    }

    pub fn to_search_profile(&self) -> SearchProfile {
        let bg = self.bg_freqs();
        let ln2 = std::f64::consts::LN_2;
        let m_len = self.m_len;
        let k_alpha = self.k_alpha;

        let mut log_odds = vec![0.0f64; (k_alpha + 1) * m_len];
        let mut min_bits = 0.0f64;
        let mut max_bits = 0.0f64;
        for (i, row) in self.match_neg_ln.iter().enumerate() {
            if i >= m_len {
                break;
            }
            for k in 0..k_alpha.min(row.len()) {
                let bits = (-row[k] - bg[k].ln()) / ln2;
                log_odds[k * m_len + i] = bits;
                if bits < min_bits { min_bits = bits; }
                if bits > max_bits { max_bits = bits; }
            }
        }

        // Quantize MSV byte scores so min score maps to 0 and dynamic range fits well in uint8
        let msv_scale = if k_alpha == 4 { 4.0 } else { 2.0 };
        let bias_b = ((-min_bits * msv_scale).ceil() as i32).clamp(1, 64) as u8;
        let mut emit_u8 = vec![bias_b; (k_alpha + 1) * m_len];
        let mut emit_i32 = vec![0i32; (k_alpha + 1) * m_len];

        for k in 0..k_alpha {
            for i in 0..m_len {
                let bits = log_odds[k * m_len + i];
                let q = (bits * msv_scale).round() as i32 + bias_b as i32;
                emit_u8[k * m_len + i] = q.clamp(0, 255) as u8;
                emit_i32[k * m_len + i] = (bits * SCORE_SCALE).round() as i32;
            }
        }

        let gap_open = (-self.p_open.max(1e-6).log2() * SCORE_SCALE).round() as i32;
        let gap_ext = (-self.p_ext.max(1e-6).log2() * SCORE_SCALE).round() as i32;

        SearchProfile {
            name: self.name.clone(),
            acc: self.acc.clone(),
            desc: self.desc.clone(),
            m_len,
            k_alpha,
            emit_u8,
            emit_i32,
            bias_b,
            tbm_b: 4,
            tec_b: 2,
            msv_scale,
            gap_open,
            gap_ext,
            raw_seq: Vec::new(),
            ga: self.ga,
            nc: self.nc,
            tc: self.tc,
            mu: self.mu,
            lambda: if self.lambda > 0.0 { self.lambda } else { ln2 },
        }
    }
}

fn parse_hmm_prob(tok: &str) -> f64 {
    if tok == "*" {
        f64::INFINITY
    } else {
        tok.parse::<f64>().unwrap_or(0.0)
    }
}

pub fn read_hmm_file<P: AsRef<Path>>(path: P) -> io::Result<Vec<HmmModel>> {
    let file = File::open(path)?;
    let reader = BufReader::with_capacity(1 << 20, file);
    let mut models = Vec::new();

    let mut in_hmm = false;
    let mut line_in_node = 0usize; // 0 = match, 1 = insert, 2 = trans
    let mut name = String::new();
    let mut acc = "-".to_string();
    let mut desc = String::new();
    let mut alph = "amino".to_string();
    let mut m_len = 0usize;
    let mut k_alpha = 20usize;
    let mut nseq = 0u64;
    let mut eff_nseq = 0.0f64;
    let mut compo: Vec<f64> = Vec::new();
    let mut match_neg_ln: Vec<Vec<f64>> = Vec::new();
    let mut ga: Option<f64> = None;
    let mut nc: Option<f64> = None;
    let mut tc: Option<f64> = None;
    let mut mu = 0.0f64;
    let mut lambda = std::f64::consts::LN_2;
    let mut sum_popen = 0.0f64;
    let mut sum_pext = 0.0f64;
    let mut n_trans = 0usize;

    for line in reader.lines() {
        let line = line?;
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if t == "//" {
            if !name.is_empty() || m_len > 0 {
                let p_open = if n_trans > 0 { (sum_popen / n_trans as f64).clamp(1e-4, 0.5) } else { 0.02 };
                let p_ext = if n_trans > 0 { (sum_pext / n_trans as f64).clamp(1e-4, 0.9) } else { 0.4 };
                models.push(HmmModel {
                    name: std::mem::take(&mut name),
                    acc: std::mem::replace(&mut acc, "-".to_string()),
                    desc: std::mem::take(&mut desc),
                    alph: std::mem::replace(&mut alph, "amino".to_string()),
                    m_len: if m_len > 0 { m_len } else { match_neg_ln.len() },
                    k_alpha,
                    nseq,
                    eff_nseq,
                    compo: std::mem::take(&mut compo),
                    match_neg_ln: std::mem::take(&mut match_neg_ln),
                    p_open,
                    p_ext,
                    ga,
                    nc,
                    tc,
                    mu,
                    lambda,
                });
            }
            in_hmm = false;
            line_in_node = 0;
            m_len = 0;
            nseq = 0;
            eff_nseq = 0.0;
            ga = None;
            nc = None;
            tc = None;
            mu = 0.0;
            lambda = std::f64::consts::LN_2;
            sum_popen = 0.0;
            sum_pext = 0.0;
            n_trans = 0;
            continue;
        }

        if !in_hmm {
            if let Some(rest) = t.strip_prefix("NAME") {
                name = rest.trim().to_string();
            } else if let Some(rest) = t.strip_prefix("ACC") {
                let v = rest.trim();
                if !v.is_empty() {
                    acc = v.to_string();
                }
            } else if let Some(rest) = t.strip_prefix("DESC") {
                desc = rest.trim().to_string();
            } else if let Some(rest) = t.strip_prefix("LENG") {
                m_len = rest.trim().parse().unwrap_or(0);
            } else if let Some(rest) = t.strip_prefix("ALPH") {
                alph = rest.trim().to_ascii_lowercase();
                k_alpha = match alph.as_str() {
                    "dna" | "rna" => 4,
                    "amino" => 20,
                    _ => 20,
                };
            } else if let Some(rest) = t.strip_prefix("NSEQ") {
                nseq = rest.trim().parse().unwrap_or(0);
            } else if let Some(rest) = t.strip_prefix("EFFN") {
                eff_nseq = rest.trim().parse().unwrap_or(0.0);
            } else if let Some(rest) = t.strip_prefix("GA") {
                ga = rest.split_whitespace().next().and_then(|s| s.parse().ok());
            } else if let Some(rest) = t.strip_prefix("NC") {
                nc = rest.split_whitespace().next().and_then(|s| s.parse().ok());
            } else if let Some(rest) = t.strip_prefix("TC") {
                tc = rest.split_whitespace().next().and_then(|s| s.parse().ok());
            } else if let Some(rest) = t.strip_prefix("STATS LOCAL VITERBI") {
                let mut it = rest.split_whitespace();
                if let (Some(a), Some(b)) = (it.next(), it.next()) {
                    mu = a.parse().unwrap_or(0.0);
                    lambda = b.parse().unwrap_or(std::f64::consts::LN_2);
                }
            } else if let Some(rest) = t.strip_prefix("COMPO") {
                compo = rest.split_whitespace().map(parse_hmm_prob).collect();
            } else if t.starts_with("HMM ") || t == "HMM" {
                in_hmm = true;
                line_in_node = 10; // skip header/COMPO/insert0/trans0 lines until first numbered node
            }
        } else if line_in_node == 10 {
            let mut toks = t.split_whitespace();
            if let Some(first) = toks.next() {
                if first.chars().all(|c| c.is_ascii_digit()) {
                    let vals: Vec<f64> = toks.take(k_alpha).map(parse_hmm_prob).collect();
                    if vals.len() == k_alpha {
                        match_neg_ln.push(vals);
                        line_in_node = 1;
                    }
                }
            }
        } else if line_in_node == 1 {
            // insert emission line
            line_in_node = 2;
        } else if line_in_node == 2 {
            // transition line: m->m m->i m->d i->m i->i d->m d->d
            let vals: Vec<f64> = t.split_whitespace().map(parse_hmm_prob).collect();
            if vals.len() >= 5 {
                let p_mi = (-vals[1]).exp();
                let p_md = (-vals[2]).exp();
                let p_ii = (-vals[4]).exp();
                sum_popen += 0.5 * (p_mi + p_md);
                sum_pext += p_ii;
                n_trans += 1;
            }
            line_in_node = 0;
        } else {
            let mut toks = t.split_whitespace();
            if let Some(first) = toks.next() {
                if first.chars().all(|c| c.is_ascii_digit()) {
                    let vals: Vec<f64> = toks.take(k_alpha).map(parse_hmm_prob).collect();
                    if vals.len() == k_alpha {
                        match_neg_ln.push(vals);
                        line_in_node = 1;
                    }
                }
            }
        }
    }
    Ok(models)
}
