use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

pub const CORR_LUT_LEN: usize = 2305;
pub const CORR_MIN_Y_Q16: i32 = -524_288; // -8.0 in Q16.16
pub const CORR_MAX_Y_Q16: i32 = 655_360; // +10.0 in Q16.16
pub const Q16_SCALE: f64 = 65536.0;

#[derive(Clone, Debug)]
pub struct ScoreMatrix {
    pub alphabet: Vec<u8>,
    pub char_to_code: [u8; 256],
    pub neutral_code: u8,
    pub mat_32x32: [u8; 1024],
    pub max_single_score: i32,
    pub is_dna_identity: bool,
}

#[derive(Clone, Debug)]
pub struct ProbTables {
    pub max_table_len: usize,
    pub max_frag_len: usize,
    pub score_stride: usize,
    pub neg_ln_p_q16: Vec<i32>, // (max_frag_len + 1) * score_stride
    pub corr_lut_q16: Vec<i32>, // CORR_LUT_LEN
}

impl ScoreMatrix {
    pub fn load_file(path: &Path, score_add: i32) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("cannot read score matrix '{}': {e}", path.display()))?;
        Self::parse_scr(&text, score_add)
    }

    pub fn parse_scr(text: &str, score_add: i32) -> Result<Self, String> {
        let mut lines = text.lines().filter(|l| !l.trim().is_empty());
        let header = lines
            .next()
            .ok_or_else(|| "empty score matrix file".to_string())?;
        let mut alphabet: Vec<u8> = Vec::new();
        for tok in header.split_whitespace() {
            if tok == "#" {
                break;
            }
            let b = tok.as_bytes()[0].to_ascii_uppercase();
            alphabet.push(b);
        }
        let k = alphabet.len();
        if k == 0 || k > 30 {
            return Err(format!("invalid score matrix alphabet size {k}"));
        }

        let mut char_to_code = [k as u8; 256];
        for (idx, &ch) in alphabet.iter().enumerate() {
            char_to_code[ch as usize] = idx as u8;
            char_to_code[ch.to_ascii_lowercase() as usize] = idx as u8;
        }
        // Map U -> T for DNA matrices
        if alphabet.contains(&b'T') && !alphabet.contains(&b'U') {
            let t_code = char_to_code[b'T' as usize];
            char_to_code[b'U' as usize] = t_code;
            char_to_code[b'u' as usize] = t_code;
        }

        let mut mat_32x32 = [0u8; 1024];
        let mut max_score = 0i32;

        for row_idx in 0..k {
            let line = lines
                .next()
                .ok_or_else(|| format!("truncated score matrix at row {row_idx}"))?;
            let toks: Vec<&str> = line.split_whitespace().collect();
            let need = k - row_idx;
            if toks.len() < need {
                return Err(format!(
                    "score matrix row {row_idx} has {} values, expected >= {need}",
                    toks.len()
                ));
            }
            for (offset, tok) in toks.iter().enumerate().take(need) {
                let col_idx = row_idx + offset;
                let v = tok
                    .parse::<i32>()
                    .map_err(|_| format!("invalid score '{tok}' at row {row_idx}"))?
                    + score_add;
                let clamped = v.clamp(0, 255) as u8;
                mat_32x32[(row_idx << 5) | col_idx] = clamped;
                mat_32x32[(col_idx << 5) | row_idx] = clamped;
                if (clamped as i32) > max_score {
                    max_score = clamped as i32;
                }
            }
        }

        let is_dna_identity = k == 4
            && max_score == 1
            && (0..4).all(|a| {
                (0..4).all(|b| mat_32x32[(a << 5) | b] == if a == b { 1 } else { 0 })
            });

        Ok(Self {
            alphabet,
            char_to_code,
            neutral_code: k as u8,
            mat_32x32,
            max_single_score: max_score.max(1),
            is_dna_identity,
        })
    }

    /// Standard BLOSUM62 shifted by +4 (values in 0..15) for --builtin-conf protein mode.
    pub fn builtin_protein(score_add: i32) -> Self {
        const BUILTIN_BLOSUM: &str = "\
C S T P A G N D E Q H R K M I L V F Y W #
13 3 3 1 4 1 1 1 0 1 1 1 1 3 3 3 3 2 2 2 C
8 5 3 5 4 5 4 4 4 3 3 4 3 2 2 2 2 2 1 S
9 3 4 2 4 3 3 3 2 3 3 3 3 3 4 2 2 2 T
11 3 2 2 3 3 3 2 2 3 2 1 1 2 0 1 0 P
8 4 2 2 3 3 2 3 3 3 3 3 4 2 2 1 A
10 4 3 2 2 2 2 2 1 0 0 1 1 1 2 G
10 5 4 4 5 4 4 2 1 1 1 1 2 0 N
10 6 4 3 2 3 1 1 0 1 1 1 0 D
9 6 4 4 5 2 1 1 2 1 2 1 E
9 4 5 5 4 1 2 2 1 3 2 Q
12 4 3 2 1 1 1 3 6 2 H
9 6 3 1 2 1 1 2 1 R
9 3 1 2 2 1 2 1 K
9 5 6 5 4 3 3 M
8 6 7 4 3 1 I
8 5 4 3 2 L
8 3 3 1 V
10 7 5 F
11 6 Y
15 W
";
        Self::parse_scr(BUILTIN_BLOSUM, score_add).expect("valid builtin BLOSUM matrix")
    }

    /// Standard DNA identity matrix (match=1, mismatch=0) for --builtin-conf -D mode.
    pub fn builtin_dna(score_add: i32) -> Self {
        const BUILTIN_DNA: &str = "\
A T G C #
1 0 0 0 A
1 0 0 T
1 0 G
1 C
";
        Self::parse_scr(BUILTIN_DNA, score_add).expect("valid builtin DNA matrix")
    }

    pub fn encode_seq(&self, raw: &[u8]) -> Vec<u8> {
        raw.iter().map(|&b| self.char_to_code[b as usize]).collect()
    }
}

pub fn build_corr_lut() -> Vec<i32> {
    let mut lut = vec![0i32; CORR_LUT_LEN];
    for (idx, slot) in lut.iter_mut().enumerate() {
        let y = -8.0 + (idx as f64) / 128.0;
        let x = (-y).exp();
        // w(y) = -ln(1 - exp(-exp(-y)))
        let w = if x > 36.0 {
            0.0
        } else if x < 1e-7 {
            y + 0.5 * x
        } else {
            let one_minus = -((-x).exp_m1());
            if one_minus <= 0.0 || one_minus >= 1.0 {
                0.0
            } else {
                -one_minus.ln()
            }
        };
        *slot = (w * Q16_SCALE).round() as i32;
    }
    lut
}

#[inline]
pub fn diag_weight_q16_host(neg_ln_p_q16: i32, log_f_q16: i32, corr_lut: &[i32]) -> i32 {
    let y = neg_ln_p_q16 - log_f_q16;
    if y <= CORR_MIN_Y_Q16 {
        return 0;
    }
    if y >= CORR_MAX_Y_Q16 {
        return y;
    }
    let shifted = y - CORR_MIN_Y_Q16;
    let idx = (shifted >> 9) as usize;
    let frac = shifted & 511;
    let v0 = corr_lut[idx];
    let v1 = corr_lut[idx + 1];
    v0 + (((v1 - v0) * frac) >> 9)
}

impl ProbTables {
    pub fn load_file(
        path: &Path,
        max_frag_len_req: usize,
        max_single_score: i32,
    ) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("cannot read probability table '{}': {e}", path.display()))?;
        Self::parse_table(&text, max_frag_len_req, max_single_score)
    }

    pub fn parse_table(
        text: &str,
        max_frag_len_req: usize,
        max_single_score: i32,
    ) -> Result<Self, String> {
        let mut lines = text.lines().filter(|l| !l.trim().is_empty());
        let first = lines
            .next()
            .ok_or_else(|| "empty probability table file".to_string())?;
        let max_table_len = first
            .trim()
            .parse::<usize>()
            .map_err(|_| format!("invalid prob table header length '{first}'"))?;
        if max_table_len == 0 {
            return Err("prob table max length is 0".into());
        }
        let max_frag_len = max_frag_len_req.min(max_table_len).max(1);
        let score_stride = max_frag_len * (max_single_score.max(1) as usize) + 2;
        let mut neg_ln_p_q16 = vec![0i32; (max_frag_len + 1) * score_stride];
        let mut max_seen = vec![0usize; max_frag_len + 1];

        for line in lines {
            let mut it = line.split_whitespace();
            let len_s = match it.next() {
                Some(s) => s,
                None => continue,
            };
            let sc_s = match it.next() {
                Some(s) => s,
                None => continue,
            };
            let pr_s = match it.next() {
                Some(s) => s,
                None => continue,
            };
            let l: usize = len_s.parse().map_err(|_| format!("bad len '{len_s}'"))?;
            if l == 0 || l > max_frag_len {
                continue;
            }
            let s: usize = sc_s.parse().map_err(|_| format!("bad score '{sc_s}'"))?;
            if s >= score_stride {
                continue;
            }
            let p: f64 = pr_s.parse().map_err(|_| format!("bad prob '{pr_s}'"))?;
            let nlp = if p <= 0.0 {
                700.0
            } else if p >= 1.0 {
                0.0
            } else {
                (-p.ln()).min(700.0)
            };
            let q = (nlp * Q16_SCALE).round() as i32;
            neg_ln_p_q16[l * score_stride + s] = q;
            if s > max_seen[l] {
                max_seen[l] = s;
            }
        }

        // Fill any tail beyond max_seen[l] with the last valid entry for that length
        for (l, &last_s) in max_seen.iter().enumerate().take(max_frag_len + 1).skip(1) {
            let row_off = l * score_stride;
            let last_val = neg_ln_p_q16[row_off + last_s];
            for s in (last_s + 1)..score_stride {
                neg_ln_p_q16[row_off + s] = last_val;
            }
            // Enforce monotonic non-decreasing neg_ln_p in score
            for s in 1..score_stride {
                if neg_ln_p_q16[row_off + s] < neg_ln_p_q16[row_off + s - 1] {
                    neg_ln_p_q16[row_off + s] = neg_ln_p_q16[row_off + s - 1];
                }
            }
        }

        Ok(Self {
            max_table_len,
            max_frag_len,
            score_stride,
            neg_ln_p_q16,
            corr_lut_q16: build_corr_lut(),
        })
    }

    /// Exact DP convolution probability table from background residue frequencies and score matrix.
    /// Used both for `--builtin-conf` and `-C` (compute probability table).
    pub fn compute_from_matrix(
        smat: &ScoreMatrix,
        max_len: usize,
        is_dna: bool,
    ) -> (Self, Vec<Vec<f64>>) {
        let k = smat.alphabet.len();
        // Robinson-Robinson background frequencies for standard 20 AA, uniform for DNA/other
        let mut bg = vec![1.0 / (k as f64); k];
        if !is_dna && k == 20 {
            let freqs = |aa: u8| -> f64 {
                match aa {
                    b'A' => 0.0780,
                    b'R' => 0.0513,
                    b'N' => 0.0449,
                    b'D' => 0.0536,
                    b'C' => 0.0192,
                    b'Q' => 0.0426,
                    b'E' => 0.0629,
                    b'G' => 0.0738,
                    b'H' => 0.0220,
                    b'I' => 0.0514,
                    b'L' => 0.0902,
                    b'K' => 0.0574,
                    b'M' => 0.0224,
                    b'F' => 0.0386,
                    b'P' => 0.0520,
                    b'S' => 0.0712,
                    b'T' => 0.0584,
                    b'W' => 0.0133,
                    b'Y' => 0.0322,
                    b'V' => 0.0644,
                    _ => 0.05,
                }
            };
            let mut sum = 0.0;
            for (i, &ch) in smat.alphabet.iter().enumerate() {
                bg[i] = freqs(ch);
                sum += bg[i];
            }
            for x in &mut bg {
                *x /= sum;
            }
        }

        let max_s = smat.max_single_score.max(1) as usize;
        let mut p1 = vec![0.0f64; max_s + 1];
        for a in 0..k {
            for b in 0..k {
                let sc = smat.mat_32x32[(a << 5) | b] as usize;
                if sc <= max_s {
                    p1[sc] += bg[a] * bg[b];
                }
            }
        }

        let score_stride = max_len * max_s + 2;
        let mut neg_ln_p_q16 = vec![0i32; (max_len + 1) * score_stride];
        let mut tail_probs: Vec<Vec<f64>> = Vec::with_capacity(max_len + 1);
        tail_probs.push(Vec::new());

        let mut dist = vec![1.0f64];
        for l in 1..=max_len {
            let mut next = vec![0.0f64; l * max_s + 1];
            for (s0, &pr0) in dist.iter().enumerate() {
                if pr0 == 0.0 {
                    continue;
                }
                for (ds, &pr1) in p1.iter().enumerate() {
                    if pr1 > 0.0 {
                        next[s0 + ds] += pr0 * pr1;
                    }
                }
            }
            dist = next;
            let mut tail = vec![0.0f64; dist.len()];
            let mut acc = 0.0f64;
            for s in (0..dist.len()).rev() {
                acc += dist[s];
                tail[s] = acc.min(1.0);
            }
            let row_off = l * score_stride;
            let mut last_q = 0i32;
            for s in 0..tail.len() {
                let p = tail[s];
                let nlp = if p <= 0.0 {
                    700.0
                } else if p >= 1.0 {
                    0.0
                } else {
                    (-p.ln()).min(700.0)
                };
                let q = (nlp * Q16_SCALE).round() as i32;
                let q = q.max(last_q);
                neg_ln_p_q16[row_off + s] = q;
                last_q = q;
            }
            for s in tail.len()..score_stride {
                neg_ln_p_q16[row_off + s] = last_q;
            }
            tail_probs.push(tail);
        }

        let tbl = Self {
            max_table_len: max_len,
            max_frag_len: max_len,
            score_stride,
            neg_ln_p_q16,
            corr_lut_q16: build_corr_lut(),
        };
        (tbl, tail_probs)
    }

    pub fn write_prob_table_file(path: &Path, tail_probs: &[Vec<f64>]) -> Result<(), String> {
        let f = File::create(path)
            .map_err(|e| format!("cannot create prob table '{}': {e}", path.display()))?;
        let mut w = BufWriter::new(f);
        let max_len = tail_probs.len().saturating_sub(1);
        writeln!(w, "{max_len}").map_err(|e| format!("write error: {e}"))?;
        for (l, row) in tail_probs.iter().enumerate().skip(1) {
            for (s, &p) in row.iter().enumerate() {
                writeln!(w, "{l} {s} {p:.6e}").map_err(|e| format!("write error: {e}"))?;
            }
        }
        w.flush().map_err(|e| format!("flush error: {e}"))
    }

    pub fn compute_min_score_for_len(
        &self,
        min_len: usize,
        max_single_score: i32,
        log_f_q16: i32,
        r_thresh_q16: i32,
    ) -> Vec<i32> {
        let mut out = Vec::new();
        self.compute_min_score_for_len_into(
            min_len,
            max_single_score,
            log_f_q16,
            r_thresh_q16,
            &mut out,
        );
        out
    }

    pub fn compute_min_score_for_len_into(
        &self,
        min_len: usize,
        max_single_score: i32,
        log_f_q16: i32,
        r_thresh_q16: i32,
        out: &mut Vec<i32>,
    ) {
        out.clear();
        out.resize(self.max_frag_len + 1, 0x3fff_ffffi32);
        for (l, slot) in out.iter_mut().enumerate().take(self.max_frag_len + 1).skip(min_len) {
            let max_s = ((l as i32) * max_single_score).min(self.score_stride as i32 - 1);
            let row = &self.neg_ln_p_q16[l * self.score_stride..];
            let mut lo = 0i32;
            let mut hi = max_s + 1;
            while lo < hi {
                let mid = (lo + hi) >> 1;
                let w = diag_weight_q16_host(row[mid as usize], log_f_q16, &self.corr_lut_q16);
                if w > r_thresh_q16 {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            if lo <= max_s {
                *slot = lo;
            }
        }
    }

    #[inline]
    pub fn weight_q16(&self, len: usize, score: i32, log_f_q16: i32) -> i32 {
        if len == 0 {
            return 0;
        }
        let l = len.min(self.max_frag_len);
        let s = (score.max(0) as usize).min(self.score_stride - 1);
        let nlp = self.neg_ln_p_q16[l * self.score_stride + s];
        diag_weight_q16_host(nlp, log_f_q16, &self.corr_lut_q16)
    }
}

#[inline]
pub fn pair_log_f_q16(la: usize, lb: usize) -> i32 {
    let f = (la.max(1) as f64) * (lb.max(1) as f64);
    (f.ln() * Q16_SCALE).round() as i32
}
