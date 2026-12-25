use std::io::Write;

use rayon::prelude::*;

use crate::alignment::Alignment;
use crate::matrix::SimilarityMatrix;
use crate::simd::PairwiseIdentities;
use crate::ComputeBackend;

#[inline]
pub fn round_int(x: f64) -> i32 {
    (x + 0.5) as i32
}

/// Format a floating-point value matching C++ `std::ostream` default (`%.*g`) with precision `prec`.
pub fn fmt_cpp_g(val: f64, prec: usize) -> String {
    if val == 0.0 {
        return "0".to_string();
    }
    let abs = val.abs();
    let exp = abs.log10().floor() as i32;
    if exp < -4 || exp >= prec as i32 {
        // Reformat exponent cleanly like C++ (`e-06`, `e+05`).
        let s = format!("{:.*e}", prec.saturating_sub(1), val);
        if let Some((mant, ex)) = s.split_once('e') {
            let mant = trim_trailing_zeros(mant);
            let ex_num: i32 = ex.parse().unwrap_or(0);
            if ex_num < 0 {
                format!("{mant}e-{:02}", -ex_num)
            } else {
                format!("{mant}e+{:02}", ex_num)
            }
        } else {
            s
        }
    } else {
        let dec = (prec as i32 - 1 - exp).max(0) as usize;
        let s = format!("{val:.dec$}");
        trim_trailing_zeros(&s)
    }
}

fn trim_trailing_zeros(s: &str) -> String {
    if s.contains('.') {
        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
        trimmed.to_string()
    } else {
        s.to_string()
    }
}

#[derive(Debug, Clone)]
pub struct GapStats {
    pub n_seqs: usize,
    pub n_cols: usize,
    pub gaps_in_col: Vec<i32>,
    pub indets_in_col: Vec<i32>,
    pub gaps_window: Vec<i32>,
    pub num_cols_with_gaps: Vec<i32>,
    pub max_gaps: i32,
    pub half_window: i32,
}

impl GapStats {
    pub fn compute(aln: &Alignment) -> Self {
        let n_seqs = aln.n_seqs();
        let n_cols = aln.n_cols();
        let indet = aln.seq_type.indet_byte();
        let use_par = n_seqs * n_cols >= 40_000 && n_seqs >= 128;

        let (gaps_in_col, indets_in_col) = if use_par {
            aln.sequences
                .par_iter()
                .fold(
                    || (vec![0i32; n_cols], vec![0i32; n_cols]),
                    |(mut gaps, mut indets), seq| {
                        for (c, &b) in seq.iter().enumerate() {
                            if b == b'-' {
                                gaps[c] += 1;
                            } else if b == indet {
                                indets[c] += 1;
                            }
                        }
                        (gaps, indets)
                    },
                )
                .reduce(
                    || (vec![0i32; n_cols], vec![0i32; n_cols]),
                    |(mut g1, mut i1), (g2, i2)| {
                        for c in 0..n_cols {
                            g1[c] += g2[c];
                            i1[c] += i2[c];
                        }
                        (g1, i1)
                    },
                )
        } else {
            let mut gaps_in_col = vec![0i32; n_cols];
            let mut indets_in_col = vec![0i32; n_cols];
            for seq in &aln.sequences {
                for (c, &b) in seq.iter().enumerate() {
                    if b == b'-' {
                        gaps_in_col[c] += 1;
                    } else if b == indet {
                        indets_in_col[c] += 1;
                    }
                }
            }
            (gaps_in_col, indets_in_col)
        };

        let mut num_cols_with_gaps = vec![0i32; n_seqs + 1];
        let mut max_gaps = 0i32;
        for &g in &gaps_in_col {
            num_cols_with_gaps[g as usize] += 1;
            if g > max_gaps {
                max_gaps = g;
            }
        }

        let gaps_window = gaps_in_col.clone();

        Self {
            n_seqs,
            n_cols,
            gaps_in_col,
            indets_in_col,
            gaps_window,
            num_cols_with_gaps,
            max_gaps,
            half_window: 0,
        }
    }

    pub fn apply_window(&mut self, hw: i32) -> bool {
        if hw == self.half_window || hw > (self.n_cols as i32) / 4 {
            return false;
        }
        self.num_cols_with_gaps.fill(0);
        self.gaps_window.fill(0);
        self.max_gaps = 0;
        self.half_window = hw;

        let cols = self.n_cols as i32;
        let window = (2 * hw + 1) as f64;

        for i in 0..cols {
            let mut sum = 0i32;
            for j in (i - hw)..=(i + hw) {
                let idx = if j < 0 {
                    -j
                } else if j >= cols {
                    2 * cols - j - 2
                } else {
                    j
                };
                sum += self.gaps_in_col[idx as usize];
            }
            let val = round_int(sum as f64 / window);
            self.gaps_window[i as usize] = val;
            self.num_cols_with_gaps[val as usize] += 1;
            if val > self.max_gaps {
                self.max_gaps = val;
            }
        }
        true
    }

    pub fn calc_cut_point(&self, gap_baseline: f32, gap_threshold: f32) -> f64 {
        let cut_thr = (self.n_seqs as f64) * (gap_threshold as f64);
        let cut_bl_cols = round_int((self.n_cols as f64) * (gap_baseline as f64) / 100.0);

        let mut acum = 0i32;
        let mut idx = 0usize;
        while idx < self.n_seqs {
            acum += self.num_cols_with_gaps[idx];
            if acum >= cut_bl_cols {
                break;
            }
            idx += 1;
        }

        let cut_bl = if self.num_cols_with_gaps[idx] != 0 {
            (idx as f32
                - ((acum - cut_bl_cols) as f32 / self.num_cols_with_gaps[idx] as f32))
                as f64
        } else {
            0.0
        };

        cut_thr.max(cut_bl)
    }

    /// Automatic gap cutpoint (`-gappyout`): locates the sharpest transition in the
    /// cumulative gap-distribution curve via consecutive 3-point second-slope ratios.
    pub fn calc_cut_point_2nd_slope(&self) -> i32 {
        let max_gaps = self.max_gaps as usize;
        let max_iter = max_gaps + 1;
        let mut second_slope = vec![-1.0f32; max_iter];
        let mut max_slope = -1.0f32;

        let mut max_cut = 0usize;
        let mut act = 0usize;
        while act < max_iter && self.num_cols_with_gaps[act] == 0 {
            max_cut = act + 1;
            act += 1;
        }

        act = 0;
        while act < max_iter {
            while act < max_iter && self.num_cols_with_gaps[act] == 0 {
                act += 1;
            }
            let pprev = act;
            if act + 1 >= max_iter {
                break;
            }

            loop {
                act += 1;
                if act >= max_iter || self.num_cols_with_gaps[act] != 0 {
                    break;
                }
            }
            let prev = act;
            if act + 1 >= max_iter {
                break;
            }

            loop {
                act += 1;
                if act >= max_iter || self.num_cols_with_gaps[act] != 0 {
                    break;
                }
            }
            if act >= max_iter {
                break;
            }

            let dy = (act - pprev) as f32 / self.n_seqs as f32;
            let dx = (self.num_cols_with_gaps[act] + self.num_cols_with_gaps[prev]) as f32
                / self.n_cols as f32;
            let s = dy / dx;
            second_slope[act] = s;

            if second_slope[pprev] != -1.0 {
                let ratio = s / second_slope[pprev];
                if ratio > max_slope {
                    max_slope = ratio;
                    max_cut = pprev;
                }
            } else if second_slope[prev] != -1.0 {
                let ratio = s / second_slope[prev];
                if ratio > max_slope {
                    max_slope = ratio;
                    max_cut = pprev;
                }
            }

            act = prev;
        }

        max_cut as i32
    }

    pub fn print_sgc<W: Write>(&self, out: &mut W) -> std::io::Result<()> {
        writeln!(out, "| Residue\t  % Gaps \t   Gap Score   |")?;
        writeln!(out, "| Number \t         \t               |")?;
        writeln!(out, "+----------------------------------------------+")?;
        for (i, &g) in self.gaps_window.iter().enumerate() {
            let pct_gaps = (g as f64 * 100.0) / self.n_seqs as f64;
            let gap_score = 1.0 - ((g as f64 * 1.0) / self.n_seqs as f64);
            writeln!(
                out,
                "  {:5}\t\t{:>10}\t{:>7}",
                i,
                fmt_cpp_g(pct_gaps, 10),
                fmt_cpp_g(gap_score, 10),
            )?;
        }
        Ok(())
    }

    pub fn print_sgt<W: Write>(&self, out: &mut W) -> std::io::Result<()> {
        writeln!(
            out,
            "| Number of\t        \t|\t Cumulative \t% Cumulative\t|\tNumber of Gaps\t  % Gaps  \tGap Score  |"
        )?;
        writeln!(
            out,
            "| Residues \t% Length\t|\tNumberResid.\t   Length   \t|\t  per Column  \tper Column\tper Column |"
        )?;
        writeln!(
            out,
            "+-------------------------------+---------------------------------------+--------------------------------------------------+"
        )?;
        let mut acm = 0i32;
        for i in 0..=(self.max_gaps as usize) {
            let cnt = self.num_cols_with_gaps[i];
            if cnt != 0 {
                acm += cnt;
                let pct_len = (cnt as f64 * 100.0) / self.n_cols as f64;
                let pct_cum = (acm as f64 * 100.0) / self.n_cols as f64;
                let frac_gap = (i as f64 * 1.0) / self.n_seqs as f64;
                let gap_score = 1.0 - frac_gap;
                writeln!(
                    out,
                    "  {}\t\t{:<10}\t\t{}\t\t{:<10}\t\t{}\t\t{:<10}\t{:<10}",
                    cnt,
                    fmt_cpp_g(pct_len, 10),
                    acm,
                    fmt_cpp_g(pct_cum, 10),
                    i,
                    fmt_cpp_g(frac_gap, 10),
                    fmt_cpp_g(gap_score, 10),
                )?;
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct ConservationStats {
    pub n_cols: usize,
    pub q: Vec<f32>,
    pub mdk: Vec<f32>,
    pub mdk_window: Vec<f32>,
    pub half_window: i32,
}

impl ConservationStats {
    pub fn compute(
        backend: &dyn ComputeBackend,
        aln: &Alignment,
        sim_mat: &SimilarityMatrix,
        ident: &PairwiseIdentities,
        gaps_window: Option<&[i32]>,
        sim_half_window: i32,
    ) -> Self {
        let (q, mdk) = backend.column_similarities(aln, sim_mat, ident, gaps_window);
        let n_cols = aln.n_cols();
        let mut stats = Self {
            n_cols,
            q,
            mdk,
            mdk_window: vec![0.0f32; n_cols],
            half_window: -1,
        };
        if !stats.apply_window(sim_half_window) {
            stats.mdk_window = stats.mdk.clone();
        }
        stats
    }

    pub fn apply_window(&mut self, hw: i32) -> bool {
        if hw == self.half_window || hw > (self.n_cols as i32) / 4 {
            return false;
        }
        self.half_window = hw;
        self.mdk_window.fill(0.0);
        let cols = self.n_cols as i32;
        let window = (2 * hw + 1) as f32;
        for i in 0..cols {
            let mut sum = 0.0f32;
            for j in (i - hw)..=(i + hw) {
                let idx = if j < 0 {
                    -j
                } else if j >= cols {
                    2 * cols - j - 2
                } else {
                    j
                };
                sum += self.mdk[idx as usize];
            }
            self.mdk_window[i as usize] = sum / window;
        }
        true
    }

    pub fn calc_cut_point(&self, base_line: f32, conservation_pct: f32) -> f32 {
        let mut sorted = self.mdk_window.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));

        let mut cut_cons = sorted[0];
        for i in (0..self.n_cols).rev() {
            if sorted[i] < conservation_pct {
                cut_cons = sorted[i];
                break;
            }
        }
        let bl_idx = (((self.n_cols - 1) as f32) * (100.0 - base_line) / 100.0) as usize;
        let cut_bl = sorted[bl_idx.min(self.n_cols - 1)];

        if cut_bl < cut_cons {
            cut_bl
        } else {
            cut_cons
        }
    }

    pub fn print_ssc<W: Write>(&self, out: &mut W) -> std::io::Result<()> {
        writeln!(out, "| Residue\t Similarity  |")?;
        writeln!(out, "| Number \t    Value    |")?;
        writeln!(out, "+----------------------------+")?;
        for (i, &v) in self.mdk_window.iter().enumerate() {
            writeln!(out, "  {:5}\t\t{:>7}", i, fmt_cpp_g(v as f64, 10))?;
        }
        Ok(())
    }

    pub fn print_sst<W: Write>(&self, out: &mut W) -> std::io::Result<()> {
        let mut sorted = self.mdk_window.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));

        writeln!(
            out,
            "| Number of\t        \t|\t Cumulative \t% Cumulative\t|   Similarity   |"
        )?;
        writeln!(
            out,
            "| Residues \t% Length\t|\tNumberResid.\t   Length   \t|     Value      |"
        )?;
        writeln!(
            out,
            "+-------------------------------+---------------------------------------+----------------+"
        )?;

        if sorted.is_empty() {
            return Ok(());
        }

        let mut refer = sorted[self.n_cols - 1];
        let mut acm = 0usize;
        let mut num = 1usize;

        for i in (0..(self.n_cols - 1)).rev() {
            acm += 1;
            if refer != sorted[i] {
                writeln!(
                    out,
                    "  {}\t\t{:>10}\t\t{}\t\t{:>10}\t{:>15}",
                    num,
                    fmt_cpp_g((num as f32 / self.n_cols as f32) as f64 * 100.0, 10),
                    acm,
                    fmt_cpp_g((acm as f32 / self.n_cols as f32) as f64 * 100.0, 10),
                    fmt_cpp_g(refer as f64, 10),
                )?;
                refer = sorted[i];
                num = 1;
            } else {
                num += 1;
            }
        }
        acm += 1;
        writeln!(
            out,
            "  {}\t\t{:>10}\t\t{}\t\t{:>10}\t{:>15}",
            num,
            fmt_cpp_g((num as f32 / self.n_cols as f32) as f64 * 100.0, 10),
            acm,
            fmt_cpp_g((acm as f32 / self.n_cols as f32) as f64 * 100.0, 10),
            fmt_cpp_g(refer as f64, 10),
        )?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoMethod {
    Gappyout,
    Strict,
}

/// Decision tree for `-automated1` matching trimAl v1.4.rev15 (`alignment::selectMethod`).
pub fn select_method(ident: &PairwiseIdentities) -> AutoMethod {
    let n = ident.n_seqs;
    if n <= 1 {
        return AutoMethod::Gappyout;
    }

    let inv_n_minus_1 = 1.0f32 / (n - 1) as f32;
    let row_stats: Vec<(f32, f32)> = if n >= 256 {
        (0..n)
            .into_par_iter()
            .map(|i| {
                let mut mx = 0.0f32;
                let mut avg = 0.0f32;
                for j in 0..n {
                    if i != j {
                        let v = ident.get_ident(i, j);
                        if mx < v {
                            mx = v;
                        }
                        avg += v;
                    }
                }
                (avg * inv_n_minus_1, mx)
            })
            .collect()
    } else {
        (0..n)
            .map(|i| {
                let mut mx = 0.0f32;
                let mut avg = 0.0f32;
                for j in 0..n {
                    if i != j {
                        let v = ident.get_ident(i, j);
                        if mx < v {
                            mx = v;
                        }
                        avg += v;
                    }
                }
                (avg * inv_n_minus_1, mx)
            })
            .collect()
    };

    let mut avg_seq = 0.0f32;
    let mut max_seq = 0.0f32;
    for (a, m) in row_stats {
        avg_seq += a;
        max_seq += m;
    }

    avg_seq /= n as f32;
    max_seq /= n as f32;

    if avg_seq >= 0.55 {
        AutoMethod::Gappyout
    } else if avg_seq <= 0.38 {
        AutoMethod::Strict
    } else if n <= 20 || (0.5..=0.65).contains(&max_seq) {
        AutoMethod::Gappyout
    } else {
        AutoMethod::Strict
    }
}

pub fn print_sident<W: Write>(
    aln: &Alignment,
    ident: &PairwiseIdentities,
    out: &mut W,
) -> std::io::Result<()> {
    let n = aln.n_seqs();
    let mut maxs = vec![(0.0f32, 0usize); n];
    let mut avg_seq = 0.0f32;
    let mut max_avg_seq = 0.0f32;

    for (i, slot) in maxs.iter_mut().enumerate().take(n) {
        let mut mx = 0.0f32;
        let mut avg = 0.0f32;
        let mut pos = i;
        for k in 0..n {
            if i != k {
                let v = ident.get_ident(i, k);
                avg += v;
                if mx < v {
                    mx = v;
                    pos = k;
                }
            }
        }
        if n > 1 {
            avg_seq += avg / (n - 1) as f32;
        }
        max_avg_seq += mx;
        *slot = (mx, pos);
    }
    if n > 0 {
        avg_seq /= n as f32;
        max_avg_seq /= n as f32;
    }

    let max_long_name = aln
        .seq_names
        .iter()
        .map(|s| s.len())
        .max()
        .unwrap_or(0);

    let mut max_seq = 0.0f32;
    for &(m, _) in &maxs {
        if m > max_seq {
            max_seq = m;
        }
    }

    writeln!(out)?;
    writeln!(out, "## MaxIdentity\t{max_seq:.4}")?;
    writeln!(
        out,
        "#> MaxIdentity\tGet the maximum identity value for any pair of sequences in the alignment"
    )?;
    writeln!(out)?;
    writeln!(out, "## AverageIdentity\t{avg_seq:.4}")?;
    writeln!(
        out,
        "#> AverageIdentity\tAverage identity between all sequences"
    )?;
    writeln!(out)?;
    write!(out, "## Identity sequences matrix")?;
    for i in 0..n {
        write!(out, "\n{:<width$}\t", aln.seq_names[i], width = max_long_name + 2)?;
        for j in 0..i {
            write!(out, "{:<10.4}\t", ident.get_ident(i, j))?;
        }
        write!(out, "{:<10.4}\t", 1.0f32)?;
        for j in (i + 1)..n {
            write!(out, "{:<10.4}\t", ident.get_ident(i, j))?;
        }
    }
    writeln!(out)?;
    writeln!(out)?;
    writeln!(out, "## AverageMostSimilarIdentity\t{max_avg_seq:.4}")?;
    writeln!(
        out,
        "#> AverageMostSimilarIdentity\t Average identity between most similar pair-wise sequences"
    )?;
    writeln!(out)?;
    writeln!(
        out,
        "## Identity for most similar pair-wise sequences matrix"
    )?;
    for (i, &(mx, pos)) in maxs.iter().enumerate().take(n) {
        writeln!(
            out,
            "{:<width$}\t{:<5.4}\t{}",
            aln.seq_names[i],
            mx,
            aln.seq_names[pos],
            width = max_long_name + 2
        )?;
    }
    writeln!(out)?;
    Ok(())
}
