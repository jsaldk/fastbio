//! Clean-room DELTA-BLAST & PSI-BLAST Position-Specific Scoring Matrix (PSSM) engine:
//! - Stage-1.5 DELTA-BLAST domain-guided PSSM construction (Boratyn et al. 2012):
//!   selects non-overlapping conserved domain alignments (`E <= domain_inclusion_ethresh`),
//!   merges domain weighted residue frequencies (`.wcounts` / `.obsr`, with `.freq`/`.rps`
//!   fallback) using BLOSUM data-dependent pseudocounts and Newton-Raphson lambda rescaling,
//!   falling back cleanly to BLOSUM62 on uncovered columns or domain-less queries.
//! - Multi-iteration PSI-BLAST PSSM construction (Altschul et al. 1997 / Schäffer et al. 2001)
//!   for `-num_iterations >= 2`.
//! - Standard NCBI ASCII PSSM (`-out_ascii_pssm`) and ASN.1 text checkpoint (`-out_pssm`) writers.

use std::fs::File;
use std::io::Write;
use std::path::Path;

use crate::align::{AlignmentResult, EditOp};
use crate::alphabet::{
    aa_to_ascii, aa_to_ncbistdaa, AA_B, AA_SENTINEL, AA_STOP, AA_U, AA_X, AA_Z,
    COMPACT_TO_NCBISTDAA, NUM_STD_AA, PSSM_STRIDE, RPS_AA_SIZE,
};
use crate::matrix::{ScoreMatrix, STD_BG_FREQ};
use crate::rps_search::RpsDomainHit;
use crate::rpsdb::RpsDb;

pub const COL_UNALIGNED: u8 = 254;
pub const COL_GAP: u8 = 255;

/// Default PSI-BLAST Round >= 2 pseudocount weight (`-pseudocount 0` auto).
pub const DEFAULT_PSI_PSEUDOCOUNT_BETA: f64 = 14.0;
/// Default DELTA-BLAST Round-1 domain pseudocount weight (Boratyn et al. 2012 / Altschul 2009).
pub const DEFAULT_DELTA_PSEUDOCOUNT_BETA: f64 = 20.0;

#[derive(Clone, Debug)]
pub struct Pssm {
    pub q_len: usize,
    pub query_seq: Vec<u8>,
    /// Flat `q_len * 32` signed integer PSSM matrix (`i8`, sentinel col 25 = -128).
    pub scores: Vec<i8>,
    /// Target residue frequencies per position (for ASN.1 `-out_pssm` & diagnostics).
    pub target_probs: Vec<[f64; NUM_STD_AA]>,
    /// Weighted observed residue percentages (0..100, rounded down) for ASCII PSSM output.
    pub obs_pct: Vec<[u8; NUM_STD_AA]>,
    /// Per-position information content (nats) for ASCII PSSM output.
    pub info_content: Vec<f64>,
    /// Per-position relative weight of real observations vs pseudocounts.
    pub rel_weight: Vec<f64>,
    /// True if constructed from CDD domains or MSA hits; false if pure BLOSUM matrix fallback.
    pub is_profile: bool,
    pub ungapped_lambda: f64,
    pub ungapped_k: f64,
}

impl Pssm {
    /// Pure scoring-matrix fallback (used when a query has no significant conserved domain hits).
    pub fn from_matrix(query_seq: &[u8], matrix: &ScoreMatrix) -> Self {
        let q_len = query_seq.len();
        let mut scores = vec![-128i8; q_len * PSSM_STRIDE];
        let mut target_probs = vec![STD_BG_FREQ; q_len];
        for i in 0..q_len {
            let qa = query_seq[i] as usize;
            let dst = &mut scores[i * PSSM_STRIDE..(i + 1) * PSSM_STRIDE];
            for (j, slot) in dst.iter_mut().enumerate().take(26) {
                *slot = matrix.scores[qa * 26 + j];
            }
            dst[AA_SENTINEL as usize] = -128;
            if qa < NUM_STD_AA {
                target_probs[i] = matrix.cond_target[qa];
            }
        }
        let obs_pct = vec![[0u8; NUM_STD_AA]; q_len];
        let info_content = vec![0.0; q_len];
        let rel_weight = vec![0.0; q_len];
        let lam_u = compute_pssm_ungapped_lambda(&scores, q_len, matrix.ungapped.lambda);
        Self {
            q_len,
            query_seq: query_seq.to_vec(),
            scores,
            target_probs,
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

    /// Stage-1.5 DELTA-BLAST Domain-Guided PSSM construction (Boratyn et al. 2012).
    ///
    /// Selects non-overlapping conserved domains from `domain_hits` (already sorted best-first
    /// with `E <= domain_inclusion_ethresh`), projects their column weighted residue frequencies
    /// (`.wcounts` + `.obsr`, falling back to `.freq` or `.rps` if absent) onto query columns,
    /// smooths with BLOSUM data-dependent pseudocounts, and rescales via Newton-Raphson so
    /// `ungapped_lambda == matrix.ungapped.lambda`. Uncovered columns retain standard `matrix`
    /// scores; queries with zero usable domain hits fall back to `Self::from_matrix`.
    pub fn build_from_domains(
        query_seq: &[u8],
        domain_hits: &[RpsDomainHit],
        rps_db: &RpsDb,
        matrix: &ScoreMatrix,
        pseudocount: i32,
    ) -> Self {
        let q_len = query_seq.len();
        if domain_hits.is_empty() || q_len == 0 {
            return Self::from_matrix(query_seq, matrix);
        }

        // Boratyn et al. (2012) DELTA-BLAST merges ALL significant conserved domain hits
        // (E <= domain_inclusion_ethresh), deduplicating only multiple HSPs from the same
        // profile that overlap >50% on the query (keeping the best-scoring alignment per CD).
        let mut selected: Vec<&RpsDomainHit> = Vec::new();
        for hit in domain_hits {
            if hit.aligned_pairs.is_empty() {
                continue;
            }
            let same_prof_dup = selected.iter().any(|prev| {
                if prev.prof_id != hit.prof_id {
                    return false;
                }
                let q_ov = hit
                    .qend
                    .min(prev.qend)
                    .saturating_sub(hit.qstart.max(prev.qstart).saturating_sub(1));
                let q_min = (hit.qend - hit.qstart + 1)
                    .min(prev.qend - prev.qstart + 1)
                    .max(1);
                q_ov * 2 > q_min
            });
            if same_prof_dup {
                continue;
            }
            selected.push(hit);
        }

        if selected.is_empty() {
            return Self::from_matrix(query_seq, matrix);
        }

        // Accumulate domain column frequencies & effective independent observations per query pos.
        // For columns covered by multiple selected domains (small partial overlap), weight by
        // each domain's column observation count alpha_d.
        let mut col_wf = vec![[0.0f64; NUM_STD_AA]; q_len];
        let mut col_alpha = vec![0.0f64; q_len];
        let mut col_dom_covered = vec![false; q_len];

        for hit in &selected {
            let prof = &rps_db.profiles[hit.prof_id];
            for &(qi, si) in &hit.aligned_pairs {
                if qi >= q_len || si >= prof.len {
                    continue;
                }
                let global_col = prof.col_offset + si;
                let (col_freq, obsr_val) = extract_domain_col_freq(rps_db, global_col, matrix);
                let alpha_d = (obsr_val - 1.0).max(1.0);
                for a in 0..NUM_STD_AA {
                    col_wf[qi][a] += alpha_d * col_freq[a];
                }
                col_alpha[qi] += alpha_d;
                col_dom_covered[qi] = true;
            }
        }

        if !col_dom_covered.iter().any(|&c| c) {
            return Self::from_matrix(query_seq, matrix);
        }

        let beta = if pseudocount > 0 {
            pseudocount as f64
        } else {
            DEFAULT_DELTA_PSEUDOCOUNT_BETA
        };

        let mut target_probs = vec![STD_BG_FREQ; q_len];
        let mut obs_pct = vec![[0u8; NUM_STD_AA]; q_len];
        let mut rel_weight = vec![0.0f64; q_len];

        for c in 0..q_len {
            if !col_dom_covered[c] || col_alpha[c] <= 1e-9 {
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

            let alpha_c = col_alpha[c];
            let inv_a = 1.0 / alpha_c;
            let mut f_obs = [0.0f64; NUM_STD_AA];
            let mut f_sum = 0.0f64;
            for a in 0..NUM_STD_AA {
                f_obs[a] = (col_wf[c][a] * inv_a).max(0.0);
                f_sum += f_obs[a];
            }
            if f_sum > 1e-12 {
                let inv_s = 1.0 / f_sum;
                for a in 0..NUM_STD_AA {
                    f_obs[a] *= inv_s;
                    obs_pct[c][a] = (f_obs[a] * 100.0).floor().clamp(0.0, 100.0) as u8;
                }
            } else {
                let qa = query_seq[c] as usize;
                if qa < NUM_STD_AA {
                    target_probs[c] = matrix.cond_target[qa];
                } else {
                    target_probs[c] = STD_BG_FREQ;
                }
                continue;
            }

            // Data-dependent BLOSUM pseudocounts g_b = sum_a f_a * T(b | a)
            let mut g_pseudo = [0.0f64; NUM_STD_AA];
            for (a, &fa) in f_obs.iter().enumerate().take(NUM_STD_AA) {
                if fa > 0.0 {
                    let row_t = &matrix.cond_target[a];
                    for b in 0..NUM_STD_AA {
                        g_pseudo[b] += fa * row_t[b];
                    }
                }
            }

            let denom = alpha_c + beta;
            let mut q_sum = 0.0f64;
            for b in 0..NUM_STD_AA {
                let qb = (alpha_c * f_obs[b] + beta * g_pseudo[b]) / denom;
                target_probs[c][b] = qb.max(1e-12);
                q_sum += target_probs[c][b];
            }
            let inv_q = 1.0 / q_sum;
            for slot in target_probs[c].iter_mut().take(NUM_STD_AA) {
                *slot *= inv_q;
            }
            rel_weight[c] = alpha_c / denom;
        }

        finalize_pssm_from_targets(query_seq, target_probs, obs_pct, rel_weight, matrix)
    }

    /// Round >= 2 PSI-BLAST iterative PSSM from Stage-2 alignments passing `inclusion_ethresh`.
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

        let mut rows: Vec<Vec<u8>> = Vec::with_capacity(included_hits.len() + 1);
        let mut row_spans: Vec<(usize, usize)> = Vec::with_capacity(included_hits.len() + 1);
        rows.push(query_seq.to_vec());
        row_spans.push((0, q_len));

        for &(s_seq, aln) in included_hits {
            let mut row = vec![COL_UNALIGNED; q_len];
            let mut qi = aln.q_start;
            let mut si = aln.s_start;
            let mut r_start = q_len;
            let mut r_end = 0usize;
            for &op in &aln.ops {
                match op {
                    EditOp::Match => {
                        if qi < q_len && si < s_seq.len() {
                            row[qi] = s_seq[si];
                            if qi < r_start {
                                r_start = qi;
                            }
                            if qi + 1 > r_end {
                                r_end = qi + 1;
                            }
                        }
                        qi += 1;
                        si += 1;
                    }
                    EditOp::DelInSubj => {
                        if qi < q_len {
                            row[qi] = COL_GAP;
                            if qi < r_start {
                                r_start = qi;
                            }
                            if qi + 1 > r_end {
                                r_end = qi + 1;
                            }
                        }
                        qi += 1;
                    }
                    EditOp::DelInQuery => {
                        si += 1;
                    }
                }
            }
            if !is_redundant_row(&row, (r_start, r_end), &rows, &row_spans, 0.98) {
                rows.push(row);
                row_spans.push((r_start, r_end));
            }
        }

        if rows.len() <= 1 {
            return Self::from_matrix(query_seq, matrix);
        }

        build_pssm_from_msa_rows(query_seq, &rows, matrix, pseudocount)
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
            for (a, &ra) in row.iter().enumerate().take(NUM_STD_AA) {
                if a > 0 {
                    write!(f, " ").map_err(|e| e.to_string())?;
                }
                write!(f, "{:3}", ra).map_err(|e| e.to_string())?;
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

    /// Write NCBI `PssmWithParameters` ASN.1 text checkpoint (`-out_pssm`).
    pub fn write_asn1_pssm(
        &self,
        path: &Path,
        query_id: &str,
        query_title: &str,
        matrix: &ScoreMatrix,
    ) -> Result<(), String> {
        let mut f = File::create(path)
            .map_err(|e| format!("Cannot create ASN.1 PSSM '{}': {e}", path.display()))?;
        let safe_id = query_id.replace('"', "");
        let safe_title = query_title.replace('"', "");
        writeln!(f, "PssmWithParameters ::= {{").map_err(|e| e.to_string())?;
        writeln!(f, "  pssm {{").map_err(|e| e.to_string())?;
        writeln!(f, "    isProtein TRUE,").map_err(|e| e.to_string())?;
        writeln!(f, "    numRows 28,").map_err(|e| e.to_string())?;
        writeln!(f, "    numColumns {},", self.q_len).map_err(|e| e.to_string())?;
        writeln!(f, "    byRow FALSE,").map_err(|e| e.to_string())?;
        writeln!(f, "    query seq {{").map_err(|e| e.to_string())?;
        writeln!(f, "      id {{ local str \"{safe_id}\" }},").map_err(|e| e.to_string())?;
        writeln!(f, "      descr {{ title \"{safe_title}\" }},").map_err(|e| e.to_string())?;
        writeln!(f, "      inst {{").map_err(|e| e.to_string())?;
        writeln!(f, "        repr raw,").map_err(|e| e.to_string())?;
        writeln!(f, "        mol aa,").map_err(|e| e.to_string())?;
        writeln!(f, "        length {},", self.q_len).map_err(|e| e.to_string())?;
        write!(f, "        seq-data ncbistdaa '").map_err(|e| e.to_string())?;
        for &b in &self.query_seq {
            write!(f, "{:02X}", aa_to_ncbistdaa(b)).map_err(|e| e.to_string())?;
        }
        writeln!(f, "'H").map_err(|e| e.to_string())?;
        writeln!(f, "      }}").map_err(|e| e.to_string())?;
        writeln!(f, "    }},").map_err(|e| e.to_string())?;

        // Column-major 28 x q_len scores in NCBIstdaa row order
        writeln!(f, "    finalData {{").map_err(|e| e.to_string())?;
        writeln!(f, "      scores {{").map_err(|e| e.to_string())?;
        let total = self.q_len * RPS_AA_SIZE;
        let mut idx = 0usize;
        for c in 0..self.q_len {
            let row = &self.scores[c * PSSM_STRIDE..];
            for ncaa in 0..RPS_AA_SIZE {
                let sc = if ncaa == 0 {
                    -32768i32
                } else {
                    let comp = crate::alphabet::ncbistdaa_to_aa(ncaa as u8);
                    row[comp as usize] as i32
                };
                idx += 1;
                if idx < total {
                    writeln!(f, "        {sc},").map_err(|e| e.to_string())?;
                } else {
                    writeln!(f, "        {sc}").map_err(|e| e.to_string())?;
                }
            }
        }
        writeln!(f, "      }},").map_err(|e| e.to_string())?;
        writeln!(
            f,
            "      lambda {{ {}, 10, -4 }},",
            (matrix.gapped.lambda * 10000.0).round() as i64
        )
        .map_err(|e| e.to_string())?;
        writeln!(
            f,
            "      kappa {{ {}, 10, -4 }},",
            (matrix.gapped.k * 10000.0).round() as i64
        )
        .map_err(|e| e.to_string())?;
        writeln!(
            f,
            "      lambdaUngapped {{ {}, 10, -4 }},",
            (self.ungapped_lambda * 10000.0).round() as i64
        )
        .map_err(|e| e.to_string())?;
        writeln!(
            f,
            "      kappaUngapped {{ {}, 10, -4 }}",
            (self.ungapped_k * 10000.0).round() as i64
        )
        .map_err(|e| e.to_string())?;
        writeln!(f, "    }}").map_err(|e| e.to_string())?;
        writeln!(f, "  }},").map_err(|e| e.to_string())?;
        writeln!(f, "  params {{").map_err(|e| e.to_string())?;
        writeln!(
            f,
            "    rpsdbparams {{ matrixName \"{}\", gapOpen {}, gapExtend {} }}",
            matrix.name, matrix.gap_open, matrix.gap_extend
        )
        .map_err(|e| e.to_string())?;
        writeln!(f, "  }}").map_err(|e| e.to_string())?;
        writeln!(f, "}}").map_err(|e| e.to_string())?;
        Ok(())
    }
}

/// Extract column weighted residue frequencies `[20]` (in compact AA order) and effective
/// independent observations `obsr` from `rps_db` at `global_col`.
/// Uses `.wcounts` + `.obsr` when present (stock `-dbtype delta`), falling back cleanly to
/// `.freq` or `.rps` implied frequencies for plain `-dbtype rps` databases.
fn extract_domain_col_freq(
    rps_db: &RpsDb,
    global_col: usize,
    matrix: &ScoreMatrix,
) -> ([f64; NUM_STD_AA], f64) {
    let obsr_val = rps_db
        .obsr
        .as_ref()
        .and_then(|v| v.get(global_col).copied())
        .map(|x| (x as f64).clamp(2.0, 400.0))
        .unwrap_or(25.0);

    let base = global_col * RPS_AA_SIZE;

    // 1. Preferred: stock DELTA-BLAST `.wcounts` (scaled by 1000)
    if let Some(ref wc) = rps_db.wcounts {
        if base + RPS_AA_SIZE <= wc.len() {
            let mut f = [0.0f64; NUM_STD_AA];
            let mut s = 0.0f64;
            for a in 0..NUM_STD_AA {
                let ncaa = COMPACT_TO_NCBISTDAA[a] as usize;
                let v = (wc[base + ncaa].max(0) as f64) * 0.001;
                f[a] = v;
                s += v;
            }
            if s > 1e-6 {
                let inv = 1.0 / s;
                for v in &mut f {
                    *v *= inv;
                }
                return (f, obsr_val);
            }
        }
    }

    // 2. Fallback: `.freq` frequency ratios * background frequencies
    if let Some(ref fr) = rps_db.freq_ratios {
        if base + RPS_AA_SIZE <= fr.len() {
            let mut f = [0.0f64; NUM_STD_AA];
            let mut s = 0.0f64;
            for a in 0..NUM_STD_AA {
                let ncaa = COMPACT_TO_NCBISTDAA[a] as usize;
                let raw = fr[base + ncaa].max(0) as f64;
                let v = raw * STD_BG_FREQ[a];
                f[a] = v;
                s += v;
            }
            if s > 1e-6 {
                let inv = 1.0 / s;
                for v in &mut f {
                    *v *= inv;
                }
                return (f, obsr_val);
            }
        }
    }

    // 3. Fallback: recover target frequencies from `.rps` scores: p_a * exp(lam * score / scale)
    let mut f = [0.0f64; NUM_STD_AA];
    let mut s = 0.0f64;
    let inv_scale = 1.0 / rps_db.scale_factor.max(1e-9);
    let lam = matrix.ungapped.lambda;
    if base + RPS_AA_SIZE <= rps_db.pssm.len() {
        for a in 0..NUM_STD_AA {
            let ncaa = COMPACT_TO_NCBISTDAA[a] as usize;
            let raw = (rps_db.pssm[base + ncaa] as f64) * inv_scale;
            let v = STD_BG_FREQ[a] * (lam * raw.clamp(-15.0, 15.0)).exp();
            f[a] = v;
            s += v;
        }
    }
    if s > 1e-9 {
        let inv = 1.0 / s;
        for v in &mut f {
            *v *= inv;
        }
    } else {
        f = STD_BG_FREQ;
    }
    (f, obsr_val)
}

fn finalize_pssm_from_targets(
    query_seq: &[u8],
    target_probs: Vec<[f64; NUM_STD_AA]>,
    obs_pct: Vec<[u8; NUM_STD_AA]>,
    rel_weight: Vec<f64>,
    matrix: &ScoreMatrix,
) -> Pssm {
    let q_len = query_seq.len();
    let lam_u = matrix.ungapped.lambda;
    let mut real_scores = vec![[0.0_f64; NUM_STD_AA]; q_len];
    let mut info_content = vec![0.0_f64; q_len];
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

    let lam_real = solve_real_pssm_lambda(&real_scores, lam_u);
    let scale = if lam_real > 0.05 && lam_real.is_finite() {
        (lam_real / lam_u).clamp(0.5, 2.0)
    } else {
        1.0
    };

    let mut scores = vec![-128i8; q_len * PSSM_STRIDE];
    fill_int_scores(&real_scores, scale, &mut scores);

    let mut lam_int = compute_pssm_ungapped_lambda(&scores, q_len, lam_u);
    if (lam_int - lam_u).abs() / lam_u > 0.008 && lam_int > 0.05 {
        let scale2 = scale * (lam_int / lam_u).clamp(0.85, 1.15);
        fill_int_scores(&real_scores, scale2, &mut scores);
        lam_int = compute_pssm_ungapped_lambda(&scores, q_len, lam_u);
    }

    Pssm {
        q_len,
        query_seq: query_seq.to_vec(),
        scores,
        target_probs,
        obs_pct,
        info_content,
        rel_weight,
        is_profile: true,
        ungapped_lambda: lam_int,
        ungapped_k: matrix.ungapped.k,
    }
}

fn fill_int_scores(real_scores: &[[f64; NUM_STD_AA]], scale: f64, scores: &mut [i8]) {
    for (c, rrow) in real_scores.iter().enumerate() {
        let dst = &mut scores[c * PSSM_STRIDE..(c + 1) * PSSM_STRIDE];
        let mut avg_score = 0.0_f64;
        for b in 0..NUM_STD_AA {
            let s = (rrow[b] * scale).round().clamp(-10.0, 11.0) as i8;
            dst[b] = s;
            avg_score += STD_BG_FREQ[b] * (s as f64);
        }
        let d_s = dst[3] as i32;
        let n_s = dst[2] as i32;
        let e_s = dst[6] as i32;
        let q_s = dst[5] as i32;
        dst[AA_B as usize] = ((d_s + n_s) / 2).clamp(-12, 15) as i8;
        dst[AA_Z as usize] = ((e_s + q_s) / 2).clamp(-12, 15) as i8;
        let x_s = (avg_score.round() as i32).clamp(-4, -1) as i8;
        dst[AA_X as usize] = x_s;
        dst[AA_U as usize] = x_s;
        dst[AA_STOP as usize] = -4;
        dst[AA_SENTINEL as usize] = -128;
    }
}

fn is_redundant_row(
    cand: &[u8],
    cand_span: (usize, usize),
    kept: &[Vec<u8>],
    kept_spans: &[(usize, usize)],
    max_ident: f64,
) -> bool {
    let (cs, ce) = cand_span;
    if cs >= ce {
        return false;
    }
    'outer: for (prev, &(ps, pe)) in kept.iter().zip(kept_spans.iter()) {
        let os = cs.max(ps);
        let oe = ce.min(pe);
        if os >= oe {
            continue;
        }
        let mut aligned = 0usize;
        let mut ident = 0usize;
        let c_sl = &cand[os..oe];
        let p_sl = &prev[os..oe];
        let len = c_sl.len();
        for k in 0..len {
            let a = c_sl[k];
            let b = p_sl[k];
            if a != COL_UNALIGNED && b != COL_UNALIGNED {
                aligned += 1;
                if a == b {
                    ident += 1;
                } else {
                    let rem = len - (k + 1);
                    let max_al = (aligned + rem) as f64;
                    if ((ident + rem) as f64) < max_ident * max_al - 1e-9 {
                        continue 'outer;
                    }
                }
            }
        }
        if aligned > 0 && (ident as f64) / (aligned as f64) >= max_ident {
            return true;
        }
    }
    false
}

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
        DEFAULT_PSI_PSEUDOCOUNT_BETA
    };

    let mut row_start = vec![q_len; n_rows];
    let mut row_end = vec![0usize; n_rows];
    for (r, row) in rows.iter().enumerate() {
        for (c, &b) in row.iter().enumerate() {
            if b != COL_UNALIGNED {
                if row_start[r] == q_len {
                    row_start[r] = c;
                }
                row_end[r] = c + 1;
            }
        }
    }

    let mut col_counts = vec![[0u32; 21]; q_len];
    let mut col_distinct_all = vec![0u32; q_len];
    let mut col_distinct_aa = vec![0u32; q_len];
    let mut col_active_cnt = vec![0u32; q_len];

    for c in 0..q_len {
        let mut cnts = [0u32; 21];
        let mut active = 0u32;
        for r in 0..n_rows {
            if c >= row_start[r] && c < row_end[r] {
                active += 1;
                let b = rows[r][c];
                if (b as usize) < NUM_STD_AA {
                    cnts[b as usize] += 1;
                } else {
                    cnts[20] += 1;
                }
            }
        }
        let mut d_aa = 0u32;
        for &cv in cnts.iter().take(NUM_STD_AA) {
            if cv > 0 {
                d_aa += 1;
            }
        }
        let d_all = d_aa + u32::from(cnts[20] > 0);
        col_counts[c] = cnts;
        col_distinct_aa[c] = d_aa;
        col_distinct_all[c] = d_all;
        col_active_cnt[c] = active;
    }

    let mut global_w = vec![0.0_f64; n_rows];
    for r in 0..n_rows {
        let mut w_sum = 0.0_f64;
        let mut n_cols = 0usize;
        for c in row_start[r]..row_end[r] {
            let d = col_distinct_all[c];
            if d > 0 {
                let b = rows[r][c];
                let slot = if (b as usize) < NUM_STD_AA {
                    b as usize
                } else {
                    20
                };
                let n_sym = col_counts[c][slot].max(1);
                w_sum += 1.0 / ((d as f64) * (n_sym as f64));
                n_cols += 1;
            }
        }
        global_w[r] = if n_cols > 0 {
            w_sum / (n_cols as f64)
        } else {
            1.0 / (n_rows as f64)
        };
    }

    let mut col_fobs = vec![[0.0_f64; NUM_STD_AA]; q_len];
    let mut col_ng_frac = vec![0.0_f64; q_len];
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
        let ng_frac = (nongap_w * inv_tot).clamp(0.0, 1.0);
        for a in 0..NUM_STD_AA {
            f_obs[a] = (f_obs[a] + gap_w * STD_BG_FREQ[a]) * inv_tot;
        }
        col_fobs[c] = f_obs;
        col_ng_frac[c] = ng_frac;
        col_has_obs[c] = true;
    }

    let mut target_probs = vec![[0.0_f64; NUM_STD_AA]; q_len];
    let mut obs_pct = vec![[0u8; NUM_STD_AA]; q_len];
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
            obs_pct[c][a] = (f_obs[a] * 100.0).floor().clamp(0.0, 100.0) as u8;
        }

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
        for slot in target_probs[c].iter_mut().take(NUM_STD_AA) {
            *slot *= inv_q;
        }
        rel_weight[c] = alpha_c / denom;
    }

    finalize_pssm_from_targets(query_seq, target_probs, obs_pct, rel_weight, matrix)
}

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
                let term = inv_l * STD_BG_FREQ[b] * (lam * s).exp();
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
    if lam > 0.02 && lam.is_finite() {
        lam
    } else {
        init_lambda
    }
}

pub fn compute_pssm_ungapped_lambda(scores: &[i8], q_len: usize, init_lambda: f64) -> f64 {
    if q_len == 0 {
        return init_lambda;
    }
    const OFF: i32 = 32;
    const BINS: usize = 65;
    let mut hist = [0.0_f64; BINS];
    let inv_l = 1.0 / (q_len as f64);
    let mut expected = 0.0_f64;
    for c in 0..q_len {
        let row = &scores[c * PSSM_STRIDE..];
        for b in 0..NUM_STD_AA {
            let s = row[b] as i32;
            let w = inv_l * STD_BG_FREQ[b];
            expected += w * (s as f64);
            let idx = (s + OFF).clamp(0, (BINS - 1) as i32) as usize;
            hist[idx] += w;
        }
    }
    if expected >= -1e-5 {
        return init_lambda;
    }
    let mut lam = init_lambda;
    for _ in 0..25 {
        let mut f = -1.0_f64;
        let mut df = 0.0_f64;
        for (idx, &hv) in hist.iter().enumerate().take(BINS) {
            if hv > 0.0 {
                let s = (idx as i32 - OFF) as f64;
                let term = hv * (lam * s).exp();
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
    if lam > 0.02 && lam.is_finite() {
        lam
    } else {
        init_lambda
    }
}
