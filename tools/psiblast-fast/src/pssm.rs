//! Clean-room PSI-BLAST Position-Specific Scoring Matrix (PSSM) engine:
//! - Master-slave alignment projection onto query columns
//! - >98% identity redundancy purging (Altschul et al. 1997 / Schaffer et al. 2001)
//! - Position-specific block Henikoff sequence weights & Neff independent-observation inversion
//! - BLOSUM62/45/80 implicit target-frequency pseudocounts (beta)
//! - Newton-Raphson lambda rescaling so lambda_PSSM == lambda_matrix
//! - Standard NCBI ASCII PSSM writer (`-out_ascii_pssm`) & reader (`-in_pssm`) + ASN.1 text reader

use std::fs::File;
use std::io::{BufReader, Read, Write};
use std::path::Path;

use crate::alphabet::{
    aa_to_ascii, ascii_to_aa, AA_B, AA_SENTINEL, AA_STOP, AA_U, AA_X, AA_Z, NUM_STD_AA,
    PSSM_STRIDE,
};
use crate::align::{AlignmentResult, EditOp};
use crate::fasta::FastaRecord;
use crate::matrix::{ScoreMatrix, STD_BG_FREQ};

/// Marker for an unaligned flanking column in a master-slave alignment row.
pub const COL_UNALIGNED: u8 = 254;
/// Marker for an internal deletion (gap in subject) in a master-slave alignment row.
pub const COL_GAP: u8 = 255;

/// Default PSI-BLAST pseudocount weight (`-pseudocount 0` auto -> 14.0, Schaffer 2001 / Altschul 2009).
pub const DEFAULT_PSEUDOCOUNT_BETA: f64 = 14.0;

#[derive(Clone, Debug)]
pub struct Pssm {
    pub q_len: usize,
    /// Query sequence residues (`0..24`).
    pub query_seq: Vec<u8>,
    /// Flat `q_len * 32` signed integer PSSM matrix (`i8`, sentinel col 25 = -128).
    pub scores: Vec<i8>,
    /// Weighted observed residue percentages (0..100, rounded down) for ASCII PSSM output.
    pub obs_pct: Vec<[u8; NUM_STD_AA]>,
    /// Per-position information content (nats, relative entropy) for ASCII PSSM output.
    pub info_content: Vec<f64>,
    /// Per-position relative weight of gapless real matches to pseudocounts.
    pub rel_weight: Vec<f64>,
    /// True if built from multiple alignments / imported PSSM (Round >= 2 or -in_pssm/-in_msa).
    pub is_profile: bool,
    /// Computed ungapped lambda of this integer PSSM against standard background frequencies.
    pub ungapped_lambda: f64,
    /// Computed ungapped K (approximated via matrix scaling).
    pub ungapped_k: f64,
}

impl Pssm {
    /// Build a Round-1 PSSM directly from a query sequence and standard scoring matrix.
    pub fn from_matrix(query_seq: &[u8], matrix: &ScoreMatrix) -> Self {
        let q_len = query_seq.len();
        let mut scores = vec![-128i8; q_len * PSSM_STRIDE];
        for i in 0..q_len {
            let qa = query_seq[i] as usize;
            let dst = &mut scores[i * PSSM_STRIDE..(i + 1) * PSSM_STRIDE];
            for (j, slot) in dst.iter_mut().enumerate().take(26) {
                *slot = matrix.scores[qa * 26 + j];
            }
            dst[AA_SENTINEL as usize] = -128;
        }
        let obs_pct = vec![[0u8; NUM_STD_AA]; q_len];
        let info_content = vec![0.0; q_len];
        let rel_weight = vec![0.0; q_len];
        let lam_u = compute_pssm_ungapped_lambda(&scores, q_len, matrix.ungapped.lambda);
        Self {
            q_len,
            query_seq: query_seq.to_vec(),
            scores,
            obs_pct,
            info_content,
            rel_weight,
            is_profile: false,
            ungapped_lambda: lam_u,
            ungapped_k: matrix.ungapped.k,
        }
    }

    #[inline]
    pub fn score(&self, q_pos: usize, s_aa: u8) -> i32 {
        self.scores[q_pos * PSSM_STRIDE + (s_aa as usize)] as i32
    }

    /// Construct a new PSSM from a set of master-slave subject alignments passing `inclusion_ethresh`.
    /// Each entry in `included_hits` is `(subject_seq_slice, alignment_result)` sorted best-first.
    pub fn build_from_hits(
        query_seq: &[u8],
        included_hits: &[(&[u8], &AlignmentResult)],
        matrix: &ScoreMatrix,
        pseudocount: i32,
    ) -> Self {
        let q_len = query_seq.len();
        if included_hits.is_empty() || q_len == 0 {
            return Self::from_matrix(query_seq, matrix);
        }

        // Row 0 is always the master query sequence
        let mut rows: Vec<Vec<u8>> = Vec::with_capacity(included_hits.len() + 1);
        rows.push(query_seq.to_vec());

        // Project each included hit onto the L master query columns
        for &(s_seq, aln) in included_hits {
            let mut row = vec![COL_UNALIGNED; q_len];
            let mut qi = aln.q_start;
            let mut si = aln.s_start;
            for &op in &aln.ops {
                match op {
                    EditOp::Match => {
                        if qi < q_len && si < s_seq.len() {
                            row[qi] = s_seq[si];
                        }
                        qi += 1;
                        si += 1;
                    }
                    EditOp::DelInSubj => {
                        if qi < q_len {
                            row[qi] = COL_GAP;
                        }
                        qi += 1;
                    }
                    EditOp::DelInQuery => {
                        si += 1;
                    }
                }
            }
            if !is_redundant_row(&row, &rows, 0.98) {
                rows.push(row);
            }
        }

        if rows.len() <= 1 {
            // All hits were >= 98% identical to query (self-hit only) -> retain standard matrix
            return Self::from_matrix(query_seq, matrix);
        }

        build_pssm_from_msa_rows(query_seq, &rows, matrix, pseudocount)
    }

    /// Build a PSSM directly from an aligned FASTA MSA (`-in_msa`).
    pub fn build_from_msa(
        msa_records: &[FastaRecord],
        master_idx: usize,
        matrix: &ScoreMatrix,
        pseudocount: i32,
    ) -> Result<(String, String, Self), String> {
        if msa_records.is_empty() {
            return Err("Empty MSA file".into());
        }
        if master_idx >= msa_records.len() {
            return Err(format!(
                "-msa_master_idx {} out of range (MSA has {} sequences)",
                master_idx + 1,
                msa_records.len()
            ));
        }
        let master = &msa_records[master_idx];
        let mut master_cols: Vec<usize> = Vec::new();
        let mut query_seq: Vec<u8> = Vec::new();
        for (col, &b) in master.seq.iter().enumerate() {
            if b != AA_SENTINEL {
                master_cols.push(col);
                query_seq.push(b);
            }
        }
        if query_seq.is_empty() {
            return Err("MSA master sequence contains only gaps".into());
        }
        let q_len = query_seq.len();

        let mut rows: Vec<Vec<u8>> = Vec::with_capacity(msa_records.len());
        rows.push(query_seq.clone());

        for (r_idx, rec) in msa_records.iter().enumerate() {
            if r_idx == master_idx {
                continue;
            }
            let mut row = vec![COL_UNALIGNED; q_len];
            // Find first and last non-gap residue along master columns so terminal gaps are unaligned
            let mut first_res = None;
            let mut last_res = 0usize;
            for (c, &mcol) in master_cols.iter().enumerate() {
                let b = rec.seq[mcol];
                if b != AA_SENTINEL {
                    if first_res.is_none() {
                        first_res = Some(c);
                    }
                    last_res = c;
                }
            }
            if let Some(f) = first_res {
                for c in f..=last_res {
                    let b = rec.seq[master_cols[c]];
                    row[c] = if b == AA_SENTINEL { COL_GAP } else { b };
                }
                if !is_redundant_row(&row, &rows, 0.98) {
                    rows.push(row);
                }
            }
        }

        let pssm = if rows.len() <= 1 {
            Self::from_matrix(&query_seq, matrix)
        } else {
            build_pssm_from_msa_rows(&query_seq, &rows, matrix, pseudocount)
        };
        Ok((master.id.clone(), master.title.clone(), pssm))
    }

    /// Write standard NCBI BLAST+ ASCII PSSM table (`-out_ascii_pssm`).
    pub fn write_ascii_pssm(&self, path: &Path, matrix: &ScoreMatrix) -> Result<(), String> {
        let mut f = File::create(path)
            .map_err(|e| format!("Cannot create ASCII PSSM '{}': {e}", path.display()))?;
        writeln!(f).map_err(|e| e.to_string())?;
        writeln!(
            f,
            "Last position-specific scoring matrix computed, weighted observed percentages rounded down, information per position, and relative weight of gapless real matches to pseudocounts"
        )
        .map_err(|e| e.to_string())?;
        writeln!(
            f,
            "            A   R   N   D   C   Q   E   G   H   I   L   K   M   F   P   S   T   W   Y   V   A   R   N   D   C   Q   E   G   H   I   L   K   M   F   P   S   T   W   Y   V"
        )
        .map_err(|e| e.to_string())?;

        for i in 0..self.q_len {
            let qch = aa_to_ascii(self.query_seq[i]) as char;
            write!(f, "{:5} {}  ", i + 1, qch).map_err(|e| e.to_string())?;
            let row = &self.scores[i * PSSM_STRIDE..];
            for (a, &rv) in row.iter().enumerate().take(NUM_STD_AA) {
                if a > 0 {
                    write!(f, " ").map_err(|e| e.to_string())?;
                }
                write!(f, "{:3}", rv).map_err(|e| e.to_string())?;
            }
            write!(f, "  ").map_err(|e| e.to_string())?;
            for a in 0..NUM_STD_AA {
                write!(f, "{:4}", self.obs_pct[i][a]).map_err(|e| e.to_string())?;
            }
            writeln!(f, "  {:4.2}     {:4.2}", self.info_content[i], self.rel_weight[i])
                .map_err(|e| e.to_string())?;
        }

        writeln!(f).map_err(|e| e.to_string())?;
        writeln!(f, "                      K         Lambda").map_err(|e| e.to_string())?;
        writeln!(
            f,
            "Standard Ungapped    {:6.4}     {:6.4}",
            matrix.ungapped.k, matrix.ungapped.lambda
        )
        .map_err(|e| e.to_string())?;
        writeln!(
            f,
            "Standard Gapped      {:6.4}     {:6.4}",
            matrix.gapped.k, matrix.gapped.lambda
        )
        .map_err(|e| e.to_string())?;
        writeln!(
            f,
            "PSI Ungapped         {:6.4}     {:6.4}",
            self.ungapped_k, self.ungapped_lambda
        )
        .map_err(|e| e.to_string())?;
        writeln!(
            f,
            "PSI Gapped           {:6.4}     {:6.4}",
            matrix.gapped.k, matrix.gapped.lambda
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Read a PSSM checkpoint file (`-in_pssm`): supports standard NCBI ASCII PSSM tables
    /// (as emitted by `-out_ascii_pssm`) and simple NCBI ASN.1 text `PssmWithParameters` files.
    pub fn read_from_file(path: &Path, matrix: &ScoreMatrix) -> Result<(String, String, Self), String> {
        let mut f = File::open(path)
            .map_err(|e| format!("Cannot open PSSM file '{}': {e}", path.display()))?;
        let mut text = String::new();
        BufReader::new(&mut f)
            .read_to_string(&mut text)
            .map_err(|e| format!("Cannot read PSSM file '{}': {e}", path.display()))?;

        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("PSSM_Query")
            .to_string();

        if text.contains("PssmWithParameters") {
            return parse_asn1_pssm(&text, &stem, matrix);
        }
        parse_ascii_pssm(&text, &stem, matrix)
    }
}

/// Check if `candidate` has `>= max_id` sequence identity to any existing row over aligned overlap.
fn is_redundant_row(candidate: &[u8], existing: &[Vec<u8>], max_id: f64) -> bool {
    let mut cand_aligned = 0usize;
    for &b in candidate {
        if b < NUM_STD_AA as u8 {
            cand_aligned += 1;
        }
    }
    if cand_aligned == 0 {
        return true;
    }
    for row in existing {
        let mut overlap = 0usize;
        let mut identical = 0usize;
        let max_mismatch = ((cand_aligned as f64) * (1.0 - max_id)).ceil() as usize + 1;
        let mut mismatches = 0usize;
        for (&a, &b) in candidate.iter().zip(row.iter()) {
            if a < NUM_STD_AA as u8 && b < NUM_STD_AA as u8 {
                overlap += 1;
                if a == b {
                    identical += 1;
                } else {
                    mismatches += 1;
                    if mismatches > max_mismatch {
                        break;
                    }
                }
            }
        }
        // Only purge if overlap covers nearly all of the candidate's aligned residues
        if mismatches <= max_mismatch
            && overlap * 100 >= cand_aligned * 95
            && overlap > 0
            && (identical as f64) / (overlap as f64) >= max_id
        {
            return true;
        }
    }
    false
}

/// Core PSI-BLAST PSSM construction from purged master-slave MSA rows.
/// Uses full-alignment Henikoff position-based sequence weights and column-spanning
/// independent-observation counts (Altschul et al. 1997 / Schaffer et al. 2001 / Altschul et al. 2009),
/// preventing short endpoint overlaps from shattering domain-level sequence diversity.
fn build_pssm_from_msa_rows(
    query_seq: &[u8],
    rows: &[Vec<u8>],
    matrix: &ScoreMatrix,
    pseudocount: i32,
) -> Pssm {
    let q_len = query_seq.len();
    let n_rows = rows.len();
    let beta = if pseudocount > 0 {
        pseudocount as f64
    } else {
        DEFAULT_PSEUDOCOUNT_BETA
    };

    // Determine aligned span [row_start[r], row_end[r]) for each row
    let mut row_start = vec![0usize; n_rows];
    let mut row_end = vec![q_len; n_rows];
    for r in 0..n_rows {
        let mut s = 0usize;
        while s < q_len && rows[r][s] == COL_UNALIGNED {
            s += 1;
        }
        let mut e = q_len;
        while e > s && rows[r][e - 1] == COL_UNALIGNED {
            e -= 1;
        }
        row_start[r] = s;
        row_end[r] = e;
    }

    // Pass 1: compute global per-column counts and global Henikoff weights across all aligned columns
    let mut col_counts = vec![[0u32; 21]; q_len];
    let mut col_distinct_all = vec![0u32; q_len];
    let mut col_distinct_aa = vec![0u32; q_len];
    let mut col_active_cnt = vec![0u32; q_len];

    for c in 0..q_len {
        let mut cnts = [0u32; 21];
        let mut d_all = 0u32;
        let mut d_aa = 0u32;
        let mut act = 0u32;
        for r in 0..n_rows {
            if c >= row_start[r] && c < row_end[r] {
                act += 1;
                let b = rows[r][c];
                let bin = if (b as usize) < NUM_STD_AA {
                    b as usize
                } else {
                    20
                };
                if cnts[bin] == 0 {
                    d_all += 1;
                    if bin < NUM_STD_AA {
                        d_aa += 1;
                    }
                }
                cnts[bin] += 1;
            }
        }
        col_counts[c] = cnts;
        col_distinct_all[c] = d_all;
        col_distinct_aa[c] = d_aa;
        col_active_cnt[c] = act;
    }

    // Global normalized Henikoff weight per sequence (averaged per aligned informative column so
    // partial-domain alignments are not unfairly penalized vs full-length alignments)
    let mut global_w = vec![0.0_f64; n_rows];
    for r in 0..n_rows {
        let mut w_sum = 0.0_f64;
        let mut n_cols = 0usize;
        for c in row_start[r]..row_end[r] {
            let d_all = col_distinct_all[c];
            if d_all > 1 {
                let b = rows[r][c];
                let bin = if (b as usize) < NUM_STD_AA {
                    b as usize
                } else {
                    20
                };
                w_sum += 1.0 / ((d_all as f64) * (col_counts[c][bin] as f64));
                n_cols += 1;
            }
        }
        global_w[r] = if n_cols > 0 {
            w_sum / (n_cols as f64)
        } else {
            1.0 / (n_rows as f64)
        };
    }

    // Precompute weighted residue frequencies and effective AA diversity exp(H_c) per column
    let mut col_fobs = vec![[0.0_f64; NUM_STD_AA]; q_len];
    let mut col_ng_frac = vec![0.0_f64; q_len];
    let mut col_eff_aa = vec![1.0_f64; q_len];
    let mut col_has_obs = vec![false; q_len];

    for c in 0..q_len {
        if col_active_cnt[c] <= 1 {
            continue;
        }
        let mut f_obs = [0.0_f64; NUM_STD_AA];
        let mut total_w = 0.0_f64;
        let mut nongap_w = 0.0_f64;
        for r in 0..n_rows {
            if c >= row_start[r] && c < row_end[r] {
                let w = global_w[r];
                total_w += w;
                let b = rows[r][c];
                if (b as usize) < NUM_STD_AA {
                    f_obs[b as usize] += w;
                    nongap_w += w;
                }
            }
        }
        if nongap_w <= 1e-12 || total_w <= 1e-12 {
            continue;
        }
        let gap_w = (total_w - nongap_w).max(0.0);
        let inv_tot = 1.0 / total_w;
        let inv_ng = 1.0 / nongap_w;
        let ng_frac = (nongap_w * inv_tot).clamp(0.0, 1.0);
        let mut ent = 0.0_f64;
        for a in 0..NUM_STD_AA {
            let p_ng = f_obs[a] * inv_ng;
            if p_ng > 1e-12 {
                ent -= p_ng * p_ng.ln();
            }
            f_obs[a] = (f_obs[a] + gap_w * STD_BG_FREQ[a]) * inv_tot;
        }
        col_fobs[c] = f_obs;
        col_ng_frac[c] = ng_frac;
        col_eff_aa[c] = ent.exp().clamp(1.0, 20.0);
        col_has_obs[c] = true;
    }

    // Compute target probabilities using local domain-window weighted effective AA count exp(H_c)
    let mut target_probs = vec![[0.0_f64; NUM_STD_AA]; q_len];
    let mut obs_pct = vec![[0u8; NUM_STD_AA]; q_len];
    let mut info_content = vec![0.0_f64; q_len];
    let mut rel_weight = vec![0.0_f64; q_len];

    for c in 0..q_len {
        let m_cnt = col_active_cnt[c] as usize;
        if m_cnt <= 1 || !col_has_obs[c] {
            let qa = query_seq[c] as usize;
            if qa < NUM_STD_AA {
                target_probs[c] = matrix.cond_target[qa];
                obs_pct[c][qa] = 100;
            } else {
                target_probs[c] = STD_BG_FREQ;
            }
            rel_weight[c] = 0.0;
            continue;
        }

        let f_obs = col_fobs[c];
        let ng_frac = col_ng_frac[c];
        for a in 0..NUM_STD_AA {
            let pct = (f_obs[a] * 100.0).floor().clamp(0.0, 100.0) as u8;
            obs_pct[c][a] = pct;
        }

        // Domain-level mean distinct standard amino acids (Altschul 1997 / Schaffer 2001):
        // linear alpha_c = (R_avg - 1) * ng_frac matches NCBI BLAST+ 2.9.0 PSSM scaling closely.
        let min_depth = m_cnt.div_ceil(2).max(2) as u32;
        let mut sum_d = 0.0_f64;
        let mut n_d = 0usize;
        for k in 0..q_len {
            if col_active_cnt[k] >= min_depth {
                sum_d += (col_distinct_aa[k].max(1)) as f64;
                n_d += 1;
            }
        }
        let r_avg = if n_d > 0 {
            sum_d / (n_d as f64)
        } else {
            col_distinct_aa[c].max(1) as f64
        };
        let alpha_c = ((r_avg - 1.0).max(0.0)) * ng_frac;

        // Data-dependent pseudocount frequencies g_b = sum_a f_a * T(b | a)
        let mut g_pseudo = [0.0_f64; NUM_STD_AA];
        for (a, &fa) in f_obs.iter().enumerate().take(NUM_STD_AA) {
            if fa > 0.0 {
                let row_t = &matrix.cond_target[a];
                for b in 0..NUM_STD_AA {
                    g_pseudo[b] += fa * row_t[b];
                }
            }
        }

        let denom = alpha_c + beta;
        let mut q_sum = 0.0_f64;
        for b in 0..NUM_STD_AA {
            let qb = (alpha_c * f_obs[b] + beta * g_pseudo[b]) / denom;
            target_probs[c][b] = qb.max(1e-12);
            q_sum += target_probs[c][b];
        }
        let inv_q = 1.0 / q_sum;
        for tp in target_probs[c].iter_mut().take(NUM_STD_AA) {
            *tp *= inv_q;
        }
        rel_weight[c] = alpha_c / denom;
    }

    // Compute real log-odds scores R[c][b] = ln(Q[c][b] / p_b) / lambda_u
    // and information content I_c = sum_b Q[c][b] * ln(Q[c][b] / p_b) (nats).
    let lam_u = matrix.ungapped.lambda;
    let mut real_scores = vec![[0.0_f64; NUM_STD_AA]; q_len];
    for c in 0..q_len {
        let mut ic = 0.0_f64;
        for b in 0..NUM_STD_AA {
            let ratio = (target_probs[c][b] / STD_BG_FREQ[b]).max(1e-12);
            let lr = ratio.ln();
            real_scores[c][b] = lr / lam_u;
            ic += target_probs[c][b] * lr;
        }
        info_content[c] = ic.max(0.0);
    }

    // Newton-Raphson lambda rescaling so ungapped lambda of the PSSM matches matrix.ungapped.lambda!
    let lam_real = solve_real_pssm_lambda(&real_scores, lam_u);
    let scale = if lam_real > 0.05 && lam_real.is_finite() {
        (lam_real / lam_u).clamp(0.5, 2.0)
    } else {
        1.0
    };

    let mut scores = vec![-128i8; q_len * PSSM_STRIDE];
    for c in 0..q_len {
        let dst = &mut scores[c * PSSM_STRIDE..(c + 1) * PSSM_STRIDE];
        let mut avg_score = 0.0_f64;
        for b in 0..NUM_STD_AA {
            let s = (real_scores[c][b] * scale).round().clamp(-10.0, 11.0) as i8;
            dst[b] = s;
            avg_score += STD_BG_FREQ[b] * (s as f64);
        }
        // Ambiguous residues matching NCBI BLAST+ conventions
        let d_s = dst[3] as i32; // D
        let n_s = dst[2] as i32; // N
        let e_s = dst[6] as i32; // E
        let q_s = dst[5] as i32; // Q
        dst[AA_B as usize] = ((d_s + n_s) / 2).clamp(-12, 15) as i8;
        dst[AA_Z as usize] = ((e_s + q_s) / 2).clamp(-12, 15) as i8;
        let x_s = (avg_score.round() as i32).clamp(-4, -1) as i8;
        dst[AA_X as usize] = x_s;
        dst[AA_U as usize] = x_s;
        dst[AA_STOP as usize] = -4;
        dst[AA_SENTINEL as usize] = -128;
    }

    // Second-pass integer lambda verification (and tiny refinement if integer rounding drifted > 3%)
    let mut lam_int = compute_pssm_ungapped_lambda(&scores, q_len, lam_u);
    if (lam_int - lam_u).abs() / lam_u > 0.03 && lam_int > 0.05 {
        let scale2 = scale * (lam_int / lam_u).clamp(0.85, 1.15);
        for c in 0..q_len {
            let dst = &mut scores[c * PSSM_STRIDE..(c + 1) * PSSM_STRIDE];
            let mut avg_score = 0.0_f64;
            for b in 0..NUM_STD_AA {
                let s = (real_scores[c][b] * scale2).round().clamp(-10.0, 11.0) as i8;
                dst[b] = s;
                avg_score += STD_BG_FREQ[b] * (s as f64);
            }
            dst[AA_B as usize] = (((dst[3] as i32) + (dst[2] as i32)) / 2).clamp(-12, 15) as i8;
            dst[AA_Z as usize] = (((dst[6] as i32) + (dst[5] as i32)) / 2).clamp(-12, 15) as i8;
            let x_s = (avg_score.round() as i32).clamp(-4, -1) as i8;
            dst[AA_X as usize] = x_s;
            dst[AA_U as usize] = x_s;
            dst[AA_STOP as usize] = -4;
            dst[AA_SENTINEL as usize] = -128;
        }
        lam_int = compute_pssm_ungapped_lambda(&scores, q_len, lam_u);
    }

    Pssm {
        q_len,
        query_seq: query_seq.to_vec(),
        scores,
        obs_pct,
        info_content,
        rel_weight,
        is_profile: true,
        ungapped_lambda: lam_int,
        ungapped_k: matrix.ungapped.k,
    }
}

/// Solve `sum_{c,b} (1/L) * p_b * exp(lambda * R[c][b]) = 1` via Newton-Raphson.
fn solve_real_pssm_lambda(real_scores: &[[f64; NUM_STD_AA]], init_lambda: f64) -> f64 {
    let l = real_scores.len();
    if l == 0 {
        return init_lambda;
    }
    let inv_l = 1.0 / (l as f64);
    let mut expected = 0.0_f64;
    for row in real_scores {
        for b in 0..NUM_STD_AA {
            expected += inv_l * STD_BG_FREQ[b] * row[b];
        }
    }
    if expected >= -1e-5 {
        return init_lambda;
    }

    let mut lam = init_lambda;
    for _ in 0..25 {
        let mut f = -1.0_f64;
        let mut df = 0.0_f64;
        for row in real_scores {
            for b in 0..NUM_STD_AA {
                let s = row[b];
                let w = inv_l * STD_BG_FREQ[b];
                let term = w * (lam * s).exp();
                f += term;
                df += term * s;
            }
        }
        if f.abs() < 1e-8 {
            break;
        }
        if df.abs() < 1e-12 || !df.is_finite() {
            return init_lambda;
        }
        let next = lam - f / df;
        if next <= 0.01 || next > 2.0 || !next.is_finite() {
            lam = (lam * 0.5).max(0.02);
        } else {
            lam = next;
        }
    }
    lam
}

/// Compute ungapped Karlin-Altschul lambda of an integer PSSM against `STD_BG_FREQ`
/// using fast discrete integer score bins.
pub fn compute_pssm_ungapped_lambda(scores: &[i8], q_len: usize, fallback: f64) -> f64 {
    if q_len == 0 {
        return fallback;
    }
    const MIN_S: i32 = -32;
    const BINS: usize = 65; // -32 ..= +32
    let mut hist = [0.0_f64; BINS];
    let inv_l = 1.0 / (q_len as f64);
    let mut expected = 0.0_f64;
    for c in 0..q_len {
        let row = &scores[c * PSSM_STRIDE..];
        for b in 0..NUM_STD_AA {
            let s = row[b] as i32;
            let w = inv_l * STD_BG_FREQ[b];
            expected += w * (s as f64);
            let idx = (s - MIN_S).clamp(0, (BINS - 1) as i32) as usize;
            hist[idx] += w;
        }
    }
    if expected >= -1e-5 {
        return fallback;
    }

    let mut act_s = [0.0_f64; BINS];
    let mut act_w = [0.0_f64; BINS];
    let mut n_act = 0usize;
    for (idx, &hv) in hist.iter().enumerate().take(BINS) {
        if hv > 0.0 {
            act_s[n_act] = (idx as i32 + MIN_S) as f64;
            act_w[n_act] = hv;
            n_act += 1;
        }
    }

    let mut lam = fallback;
    for _ in 0..25 {
        let mut f = -1.0_f64;
        let mut df = 0.0_f64;
        for k in 0..n_act {
            let s = act_s[k];
            let term = act_w[k] * (lam * s).exp();
            f += term;
            df += term * s;
        }
        if f.abs() < 1e-8 {
            break;
        }
        if df.abs() < 1e-12 || !df.is_finite() {
            return fallback;
        }
        let next = lam - f / df;
        if next <= 0.01 || next > 2.0 || !next.is_finite() {
            lam = (lam * 0.5).max(0.02);
        } else {
            lam = next;
        }
    }
    if lam > 0.01 && lam.is_finite() {
        lam
    } else {
        fallback
    }
}

fn parse_ascii_pssm(
    text: &str,
    default_id: &str,
    matrix: &ScoreMatrix,
) -> Result<(String, String, Pssm), String> {
    let mut query_seq: Vec<u8> = Vec::new();
    let mut scores: Vec<i8> = Vec::new();
    let mut obs_pct: Vec<[u8; NUM_STD_AA]> = Vec::new();
    let mut info_content: Vec<f64> = Vec::new();
    let mut rel_weight: Vec<f64> = Vec::new();

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("Last ")
            || trimmed.starts_with("A   R")
            || trimmed.starts_with("A  R")
            || trimmed.starts_with("K ")
            || trimmed.starts_with("Standard ")
            || trimmed.starts_with("PSI ")
        {
            continue;
        }
        let toks: Vec<&str> = trimmed.split_whitespace().collect();
        if toks.len() < 22 {
            continue;
        }
        let Ok(_pos) = toks[0].parse::<usize>() else {
            continue;
        };
        if toks[1].len() != 1 || !toks[1].as_bytes()[0].is_ascii_alphabetic() {
            continue;
        }
        let qaa = ascii_to_aa(toks[1].as_bytes()[0]);
        let mut row = [-128i8; PSSM_STRIDE];
        let mut avg = 0.0_f64;
        for a in 0..NUM_STD_AA {
            let v: i32 = toks[2 + a]
                .parse()
                .map_err(|_| format!("Invalid integer '{}' in ASCII PSSM", toks[2 + a]))?;
            row[a] = v.clamp(-127, 127) as i8;
            avg += STD_BG_FREQ[a] * (row[a] as f64);
        }
        row[AA_B as usize] = (((row[3] as i32) + (row[2] as i32)) / 2).clamp(-12, 15) as i8;
        row[AA_Z as usize] = (((row[6] as i32) + (row[5] as i32)) / 2).clamp(-12, 15) as i8;
        let x_s = (avg.round() as i32).clamp(-4, -1) as i8;
        row[AA_X as usize] = x_s;
        row[AA_U as usize] = x_s;
        row[AA_STOP as usize] = -4;
        row[AA_SENTINEL as usize] = -128;

        let mut pct = [0u8; NUM_STD_AA];
        if toks.len() >= 42 {
            for a in 0..NUM_STD_AA {
                if let Ok(v) = toks[22 + a].parse::<u32>() {
                    pct[a] = v.min(100) as u8;
                }
            }
        }
        let ic = toks.get(42).and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
        let rw = toks.get(43).and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);

        query_seq.push(qaa);
        scores.extend_from_slice(&row);
        obs_pct.push(pct);
        info_content.push(ic);
        rel_weight.push(rw);
    }

    if query_seq.is_empty() {
        return Err("Invalid PSSM file: no PSSM score rows found".into());
    }
    let q_len = query_seq.len();
    let lam_u = compute_pssm_ungapped_lambda(&scores, q_len, matrix.ungapped.lambda);
    Ok((
        default_id.to_string(),
        default_id.to_string(),
        Pssm {
            q_len,
            query_seq,
            scores,
            obs_pct,
            info_content,
            rel_weight,
            is_profile: true,
            ungapped_lambda: lam_u,
            ungapped_k: matrix.ungapped.k,
        },
    ))
}

fn parse_asn1_pssm(
    text: &str,
    default_id: &str,
    matrix: &ScoreMatrix,
) -> Result<(String, String, Pssm), String> {
    // Minimal clean-room extractor for NCBI text ASN.1 PssmWithParameters checkpoints
    let extract_int = |key: &str| -> Option<usize> {
        let pos = text.find(key)?;
        let rest = &text[pos + key.len()..];
        let tok = rest.split(|c: char| !c.is_ascii_digit()).find(|s| !s.is_empty())?;
        tok.parse().ok()
    };
    let num_rows = extract_int("numRows").ok_or("ASN.1 PSSM missing numRows")?;
    let num_cols = extract_int("numColumns").ok_or("ASN.1 PSSM missing numColumns")?;
    if num_rows < 20 || num_cols == 0 {
        return Err("Invalid ASN.1 PSSM dimensions".into());
    }
    let scores_pos = text
        .find("scores {")
        .ok_or("ASN.1 PSSM missing scores block")?;
    let rest = &text[scores_pos + 8..];
    let end = rest.find('}').ok_or("Unterminated ASN.1 scores block")?;
    let vals: Vec<i32> = rest[..end]
        .split(|c: char| c == ',' || c.is_ascii_whitespace())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<i32>().map_err(|_| format!("Bad ASN.1 score '{s}'")))
        .collect::<Result<Vec<_>, _>>()?;
    if vals.len() < num_rows * num_cols {
        return Err("Truncated ASN.1 PSSM scores array".into());
    }

    // NCBI ASN.1 PSSM stores columns major in NCBIstdaa row order (1=A,3=C,4=D,5=E,6=F,7=G,8=H,9=I,10=K,11=L,12=M,13=N,14=P,15=Q,16=R,17=S,18=T,19=V,20=W,22=Y)
    const COMPACT_TO_NCBISTDAA: [usize; 20] = [
        1, 16, 13, 4, 3, 15, 5, 7, 8, 9, 11, 10, 12, 6, 14, 17, 18, 20, 22, 19,
    ];
    let mut scores = vec![-128i8; num_cols * PSSM_STRIDE];
    let mut query_seq = vec![0u8; num_cols];
    for c in 0..num_cols {
        let dst = &mut scores[c * PSSM_STRIDE..(c + 1) * PSSM_STRIDE];
        let mut best_a = 0u8;
        let mut best_v = i32::MIN;
        let mut avg = 0.0_f64;
        for a in 0..NUM_STD_AA {
            let r = COMPACT_TO_NCBISTDAA[a];
            let v = if r < num_rows { vals[c * num_rows + r] } else { -1 };
            let clamped = v.clamp(-127, 127) as i8;
            dst[a] = clamped;
            avg += STD_BG_FREQ[a] * (clamped as f64);
            if v > best_v {
                best_v = v;
                best_a = a as u8;
            }
        }
        query_seq[c] = best_a;
        dst[AA_B as usize] = (((dst[3] as i32) + (dst[2] as i32)) / 2).clamp(-12, 15) as i8;
        dst[AA_Z as usize] = (((dst[6] as i32) + (dst[5] as i32)) / 2).clamp(-12, 15) as i8;
        let x_s = (avg.round() as i32).clamp(-4, -1) as i8;
        dst[AA_X as usize] = x_s;
        dst[AA_U as usize] = x_s;
        dst[AA_STOP as usize] = -4;
        dst[AA_SENTINEL as usize] = -128;
    }

    let lam_u = compute_pssm_ungapped_lambda(&scores, num_cols, matrix.ungapped.lambda);
    Ok((
        default_id.to_string(),
        default_id.to_string(),
        Pssm {
            q_len: num_cols,
            query_seq,
            scores,
            obs_pct: vec![[0u8; NUM_STD_AA]; num_cols],
            info_content: vec![0.0; num_cols],
            rel_weight: vec![0.0; num_cols],
            is_profile: true,
            ungapped_lambda: lam_u,
            ungapped_k: matrix.ungapped.k,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::load_matrix;

    #[test]
    fn pssm_lambda_rescaled_to_blosum62() {
        let mat = load_matrix("BLOSUM62", Some(11), Some(1)).unwrap();
        let q: Vec<u8> = b"MKTLLIFVAGLVAAQAPQSTVGYWLNDRKPGHCFYWMKTLLIFVAGLV"
            .iter()
            .map(|&c| ascii_to_aa(c))
            .collect();
        let h1: Vec<u8> = b"MKTLLVFLAGLVAAQAPQSTVGYWVNDRKPGHCFYWMKTLLVFLAGLV"
            .iter()
            .map(|&c| ascii_to_aa(c))
            .collect();
        let h2: Vec<u8> = b"MKTVLIFVGGLVAAQAPESTVGFWLNDRKPGHCFYFMKTVLIFVGGLV"
            .iter()
            .map(|&c| ascii_to_aa(c))
            .collect();
        let rows = vec![q.clone(), h1, h2];
        let pssm = build_pssm_from_msa_rows(&q, &rows, &mat, 0);
        assert!(pssm.is_profile);
        assert!(
            (pssm.ungapped_lambda - mat.ungapped.lambda).abs() < 0.04,
            "ungapped_lambda={} expected ~{}",
            pssm.ungapped_lambda,
            mat.ungapped.lambda
        );
    }

    #[test]
    fn ascii_pssm_roundtrip() {
        let mat = load_matrix("BLOSUM62", Some(11), Some(1)).unwrap();
        let q: Vec<u8> = b"MKTLLIFVAGLVAAQAPQST".iter().map(|&c| ascii_to_aa(c)).collect();
        let pssm = Pssm::from_matrix(&q, &mat);
        let tmp = std::env::temp_dir().join("psiblast_fast_test_roundtrip.pssm");
        pssm.write_ascii_pssm(&tmp, &mat).unwrap();
        let (_, _, loaded) = Pssm::read_from_file(&tmp, &mat).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(loaded.q_len, pssm.q_len);
        assert_eq!(loaded.query_seq, pssm.query_seq);
        for i in 0..pssm.q_len {
            for a in 0..NUM_STD_AA {
                assert_eq!(loaded.score(i, a as u8), pssm.score(i, a as u8));
            }
        }
    }
}
