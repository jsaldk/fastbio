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

fn parse_hmm_prob_bytes(tok: &[u8]) -> f64 {
    if tok == b"*" {
        return f64::INFINITY;
    }
    const POW10: [f64; 10] = [1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9];
    let n = tok.len();
    if n == 0 {
        return 0.0;
    }
    let mut i = 0usize;
    let neg = if tok[0] == b'-' {
        i = 1;
        true
    } else if tok[0] == b'+' {
        i = 1;
        false
    } else {
        false
    };
    let mut mant: u64 = 0;
    let mut digits = 0usize;
    let mut seen_dot = false;
    let mut frac = 0usize;
    let mut ok = true;
    while i < n {
        let c = tok[i];
        if c.is_ascii_digit() {
            digits += 1;
            if digits > 15 { ok = false; break; }
            mant = mant * 10 + (c - b'0') as u64;
            if seen_dot {
                frac += 1;
                if frac > 9 { ok = false; break; }
            }
        } else if c == b'.' && !seen_dot {
            seen_dot = true;
        } else {
            ok = false;
            break;
        }
        i += 1;
    }
    if ok && digits > 0 {
        let v = if frac == 0 { mant as f64 } else { (mant as f64) / POW10[frac] };
        return if neg { -v } else { v };
    }
    std::str::from_utf8(tok).ok().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0)
}

#[inline]
fn trim_ascii(mut s: &[u8]) -> &[u8] {
    while let Some(&b) = s.first() {
        if b.is_ascii_whitespace() { s = &s[1..]; } else { break; }
    }
    while let Some(&b) = s.last() {
        if b.is_ascii_whitespace() { s = &s[..s.len() - 1]; } else { break; }
    }
    s
}

#[inline]
fn next_ws_tok<'a>(s: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
    let n = s.len();
    let mut p = *pos;
    while p < n && s[p].is_ascii_whitespace() { p += 1; }
    if p >= n { *pos = p; return None; }
    let st = p;
    while p < n && !s[p].is_ascii_whitespace() { p += 1; }
    *pos = p;
    Some(&s[st..p])
}

#[derive(Clone, Debug)]
pub struct HmmStatSummary {
    pub name: String,
    pub acc: String,
    pub nseq: u64,
    pub eff_nseq: f64,
    pub m_len: usize,
    pub relent: f64,
    pub comp_kl: f64,
}

/// Streaming zero-matrix `hmmstat` parser: computes exact `relent` and `compKL`
/// on-the-fly directly from buffered byte chunks without retaining any emission matrices.
pub fn stream_hmm_stats<P: AsRef<Path>, F: FnMut(HmmStatSummary) -> io::Result<()>>(
    path: P,
    mut on_model: F,
) -> io::Result<()> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(1 << 18, file);

    let mut aa_ln_bg = [0.0f64; 20];
    for k in 0..20 { aa_ln_bg[k] = AA_BG[k].ln(); }
    let mut dna_ln_bg = [0.0f64; 4];
    for k in 0..4 { dna_ln_bg[k] = DNA_BG[k].ln(); }

    let mut in_hmm = false;
    let mut line_in_node = 0usize;
    let mut name = String::new();
    let mut acc = "-".to_string();
    let mut m_len = 0usize;
    let mut k_alpha = 20usize;
    let mut nseq = 0u64;
    let mut eff_nseq = 0.0f64;
    let mut compo: Vec<f64> = Vec::new();
    let mut n_rows = 0usize;
    let mut relent_sum = 0.0f64;
    let mut avg_comp = vec![0.0f64; 20];
    let inv_ln2 = 1.0 / std::f64::consts::LN_2;

    let mut process_line = |raw_line: &[u8]| -> io::Result<()> {
        let t = trim_ascii(raw_line);
        if t.is_empty() {
            return Ok(());
        }
        if t == b"//" {
            if !name.is_empty() || m_len > 0 {
                let bg: &[f64] = if k_alpha == 4 { &DNA_BG } else { &AA_BG };
                let dyn_bg = if k_alpha != 4 && k_alpha != 20 {
                    Some(vec![1.0 / (k_alpha.max(1) as f64); k_alpha])
                } else {
                    None
                };
                let bg_s: &[f64] = dyn_bg.as_deref().unwrap_or(bg);
                let relent = if n_rows > 0 { relent_sum / (n_rows as f64) } else { 0.0 };
                let mut comp_kl = 0.0f64;
                if compo.len() >= k_alpha {
                    for k in 0..k_alpha.min(bg_s.len()) {
                        let p = (-compo[k]).exp();
                        if p > 0.0 && bg_s[k] > 0.0 {
                            comp_kl += p * (p / bg_s[k]).ln() * inv_ln2;
                        }
                    }
                } else if n_rows > 0 {
                    let inv_r = 1.0 / (n_rows as f64);
                    for k in 0..k_alpha.min(bg_s.len()) {
                        let p = avg_comp[k] * inv_r;
                        if p > 0.0 && bg_s[k] > 0.0 {
                            comp_kl += p * (p / bg_s[k]).ln() * inv_ln2;
                        }
                    }
                }
                on_model(HmmStatSummary {
                    name: std::mem::take(&mut name),
                    acc: std::mem::replace(&mut acc, "-".to_string()),
                    nseq,
                    eff_nseq,
                    m_len: if m_len > 0 { m_len } else { n_rows },
                    relent,
                    comp_kl,
                })?;
            }
            in_hmm = false;
            line_in_node = 0;
            m_len = 0;
            k_alpha = 20;
            nseq = 0;
            eff_nseq = 0.0;
            compo.clear();
            n_rows = 0;
            relent_sum = 0.0;
            for v in &mut avg_comp { *v = 0.0; }
            return Ok(());
        }

        if !in_hmm {
            if let Some(rest) = t.strip_prefix(b"NAME") {
                name = String::from_utf8_lossy(trim_ascii(rest)).into_owned();
            } else if let Some(rest) = t.strip_prefix(b"ACC") {
                let v = trim_ascii(rest);
                if !v.is_empty() {
                    acc = String::from_utf8_lossy(v).into_owned();
                }
            } else if let Some(rest) = t.strip_prefix(b"LENG") {
                m_len = std::str::from_utf8(trim_ascii(rest)).ok().and_then(|s| s.parse().ok()).unwrap_or(0);
            } else if let Some(rest) = t.strip_prefix(b"ALPH") {
                let a = trim_ascii(rest);
                k_alpha = if a.eq_ignore_ascii_case(b"dna") || a.eq_ignore_ascii_case(b"rna") { 4 } else { 20 };
                if avg_comp.len() < k_alpha { avg_comp.resize(k_alpha, 0.0); }
            } else if let Some(rest) = t.strip_prefix(b"NSEQ") {
                nseq = std::str::from_utf8(trim_ascii(rest)).ok().and_then(|s| s.parse().ok()).unwrap_or(0);
            } else if let Some(rest) = t.strip_prefix(b"EFFN") {
                eff_nseq = parse_hmm_prob_bytes(trim_ascii(rest));
            } else if let Some(rest) = t.strip_prefix(b"COMPO") {
                compo.clear();
                let mut p = 0usize;
                while let Some(tok) = next_ws_tok(rest, &mut p) {
                    compo.push(parse_hmm_prob_bytes(tok));
                }
            } else if t.starts_with(b"HMM ") || t == b"HMM" {
                in_hmm = true;
                line_in_node = 10;
            }
        } else if line_in_node == 1 {
            line_in_node = 2;
        } else if line_in_node == 2 {
            line_in_node = 0;
        } else {
            let mut p = 0usize;
            if let Some(first) = next_ws_tok(t, &mut p) {
                if !first.is_empty() && first.iter().all(|b| b.is_ascii_digit()) {
                    let ln_bg: &[f64] = if k_alpha == 4 { &dna_ln_bg } else { &aa_ln_bg };
                    let need_avg = compo.len() < k_alpha;
                    let mut cnt = 0usize;
                    let mut row_rel = 0.0f64;
                    let mut row_p = [0.0f64; 20];
                    while cnt < k_alpha {
                        let Some(tok) = next_ws_tok(t, &mut p) else { break; };
                        let neg_ln_p = parse_hmm_prob_bytes(tok);
                        let pv = (-neg_ln_p).exp();
                        if need_avg && cnt < row_p.len() { row_p[cnt] = pv; }
                        if pv > 0.0 {
                            let lbg = if cnt < ln_bg.len() {
                                ln_bg[cnt]
                            } else {
                                -(k_alpha.max(1) as f64).ln()
                            };
                            row_rel += pv * (-neg_ln_p - lbg);
                        }
                        cnt += 1;
                    }
                    if cnt == k_alpha {
                        n_rows += 1;
                        relent_sum += row_rel * inv_ln2;
                        if need_avg {
                            for k in 0..k_alpha.min(row_p.len()) {
                                avg_comp[k] += row_p[k];
                            }
                        }
                        line_in_node = 1;
                    }
                }
            }
        }
        Ok(())
    };

    let mut carry = Vec::with_capacity(1024);
    loop {
        let buf = reader.fill_buf()?;
        let n = buf.len();
        if n == 0 {
            break;
        }
        let mut pos = 0usize;
        if !carry.is_empty() {
            if let Some(nl) = buf.iter().position(|&b| b == b'\n') {
                carry.extend_from_slice(&buf[..=nl]);
                process_line(&carry)?;
                carry.clear();
                pos = nl + 1;
            } else {
                carry.extend_from_slice(buf);
                reader.consume(n);
                continue;
            }
        }
        while pos < n {
            if let Some(rel) = buf[pos..].iter().position(|&b| b == b'\n') {
                process_line(&buf[pos..pos + rel])?;
                pos += rel + 1;
            } else {
                carry.extend_from_slice(&buf[pos..]);
                break;
            }
        }
        reader.consume(n);
    }
    if !carry.is_empty() {
        process_line(&carry)?;
    }
    Ok(())
}

pub fn read_hmm_file<P: AsRef<Path>>(path: P) -> io::Result<Vec<HmmModel>> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(1 << 18, file);
    let mut line_buf = Vec::with_capacity(1024);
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

    loop {
        line_buf.clear();
        if reader.read_until(b'\n', &mut line_buf)? == 0 {
            break;
        }
        let t = trim_ascii(&line_buf);
        if t.is_empty() {
            continue;
        }
        if t == b"//" {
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
            k_alpha = 20;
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
            if let Some(rest) = t.strip_prefix(b"NAME") {
                name = String::from_utf8_lossy(trim_ascii(rest)).into_owned();
            } else if let Some(rest) = t.strip_prefix(b"ACC") {
                let v = trim_ascii(rest);
                if !v.is_empty() {
                    acc = String::from_utf8_lossy(v).into_owned();
                }
            } else if let Some(rest) = t.strip_prefix(b"DESC") {
                desc = String::from_utf8_lossy(trim_ascii(rest)).into_owned();
            } else if let Some(rest) = t.strip_prefix(b"LENG") {
                m_len = std::str::from_utf8(trim_ascii(rest)).ok().and_then(|s| s.parse().ok()).unwrap_or(0);
                if m_len > 0 {
                    match_neg_ln.reserve(m_len);
                }
            } else if let Some(rest) = t.strip_prefix(b"ALPH") {
                alph = String::from_utf8_lossy(trim_ascii(rest)).to_ascii_lowercase();
                k_alpha = match alph.as_str() {
                    "dna" | "rna" => 4,
                    "amino" => 20,
                    _ => 20,
                };
            } else if let Some(rest) = t.strip_prefix(b"NSEQ") {
                nseq = std::str::from_utf8(trim_ascii(rest)).ok().and_then(|s| s.parse().ok()).unwrap_or(0);
            } else if let Some(rest) = t.strip_prefix(b"EFFN") {
                eff_nseq = parse_hmm_prob_bytes(trim_ascii(rest));
            } else if let Some(rest) = t.strip_prefix(b"GA") {
                let mut p = 0;
                ga = next_ws_tok(rest, &mut p).map(parse_hmm_prob_bytes);
            } else if let Some(rest) = t.strip_prefix(b"NC") {
                let mut p = 0;
                nc = next_ws_tok(rest, &mut p).map(parse_hmm_prob_bytes);
            } else if let Some(rest) = t.strip_prefix(b"TC") {
                let mut p = 0;
                tc = next_ws_tok(rest, &mut p).map(parse_hmm_prob_bytes);
            } else if let Some(rest) = t.strip_prefix(b"STATS LOCAL VITERBI") {
                let mut p = 0;
                if let (Some(a), Some(b)) = (next_ws_tok(rest, &mut p), next_ws_tok(rest, &mut p)) {
                    mu = parse_hmm_prob_bytes(a);
                    lambda = parse_hmm_prob_bytes(b);
                }
            } else if let Some(rest) = t.strip_prefix(b"COMPO") {
                compo.clear();
                let mut p = 0;
                while let Some(tok) = next_ws_tok(rest, &mut p) {
                    compo.push(parse_hmm_prob_bytes(tok));
                }
            } else if t.starts_with(b"HMM ") || t == b"HMM" {
                in_hmm = true;
                line_in_node = 10;
            }
        } else if line_in_node == 1 {
            line_in_node = 2;
        } else if line_in_node == 2 {
            let mut p = 0usize;
            let mut v = [0.0f64; 5];
            let mut cnt = 0usize;
            while cnt < 5 {
                let Some(tok) = next_ws_tok(t, &mut p) else { break; };
                v[cnt] = parse_hmm_prob_bytes(tok);
                cnt += 1;
            }
            if cnt >= 5 {
                let p_mi = (-v[1]).exp();
                let p_md = (-v[2]).exp();
                let p_ii = (-v[4]).exp();
                sum_popen += 0.5 * (p_mi + p_md);
                sum_pext += p_ii;
                n_trans += 1;
            }
            line_in_node = 0;
        } else {
            let mut p = 0usize;
            if let Some(first) = next_ws_tok(t, &mut p) {
                if !first.is_empty() && first.iter().all(|b| b.is_ascii_digit()) {
                    let mut vals = Vec::with_capacity(k_alpha);
                    while vals.len() < k_alpha {
                        let Some(tok) = next_ws_tok(t, &mut p) else { break; };
                        vals.push(parse_hmm_prob_bytes(tok));
                    }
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
