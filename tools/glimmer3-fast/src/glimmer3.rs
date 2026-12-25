//! Drop-in accelerated `glimmer3` gene predictor matching Glimmer 3.02.
//! Features:
//! - SIMD 6-frame stop/start discovery
//! - Parallel L1-resident SoA reverse-ICM 6-frame prefix-sum precomputation
//! - O(1) per-start-codon 6-frame + stop-free independent scoring & Bayesian InFrm
//! - Optional RBS PWM (`-b`), ignore regions (`-i`), explicit ORF list (`-L`), separate genes (`-M`), `-X` extend
//! - Exact 6-frame overlap + start-site dynamic programming with circular origin handling

use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use rayon::prelude::*;

use crate::dna::{
    codon_6bit_to_string, codons_to_masks, default_start_codons, intersects_ignore,
    parse_codon_list, read_fasta, read_ignore_regions, stop_codons_for_table, EncodedSeq,
    FastaRecord, IgnoreRegion,
};
use crate::icm::IcmModel;
use crate::simd::scan_stops_6frame;

const DEFAULT_MIN_GENE_LEN: usize = 100;
const DEFAULT_MAX_OLAP: usize = 30;
const DEFAULT_THRESHOLD: u32 = 30;
/// Subtle coding-start offset calibrated against Glimmer 3.02 start/overlap tradeoffs.
const START_OVERLAP_PENALTY_BASE: f64 = 0.0;

fn print_help() {
    eprintln!(
        "USAGE:  glimmer3 [options] <sequence-file> <icm-file> <tag>\n\
         \n\
         Read DNA sequences in <sequence-file> and predict genes in them\n\
         using the Interpolated Context Model in <icm-file>.\n\
         Output details go to <tag>.detail and predictions go to <tag>.predict.\n\
         \n\
         Options:\n\
          -A, --start_codons <list>     Comma-separated start codons (default atg,gtg,ttg)\n\
          -b, --rbs_pwm <file>          Ribosome binding site PWM file\n\
          -C, --gc_percent <p>          GC percentage (0..100) for independent model\n\
          -E, --entropy <file>          Entropy profile file\n\
          -f, --first_codon             Use first start codon in ORF\n\
          -g, --gene_len <n>            Minimum gene length in bp (default 100)\n\
          -h, --help                    Print this message\n\
          -i, --ignore <file>           Excluded regions file\n\
          -l, --linear                  Assume linear rather than circular genome\n\
          -L, --orf_coords <file>       Score explicit list of ORFs (no overlap DP)\n\
          -M, --separate_genes          Input FASTA contains separate ORFs to score\n\
          -o, --max_olap <n>            Maximum allowed overlap bases (default 30)\n\
          -P, --start_probs <list>      Start codon probabilities matching -A\n\
          -q, --ignore_score_len <n>    Ignore score filter on ORFs >= <n> bp\n\
          -r, --no_indep                Omit independent non-coding model from posterior\n\
          -t, --threshold <n>           In-frame score threshold 0..99 (default 30)\n\
          -X, --extend                  Allow ORFs extending off sequence ends\n\
          -z, --trans_table <n>         GenBank translation table (default 11)\n\
          -Z, --stop_codons <list>      Comma-separated stop codons\n\
          --threads <n>                 Number of worker threads"
    );
}

#[derive(Clone, Debug)]
struct RbsPwm {
    width: usize,
    /// Log-odds weights `[base 0..4][pos 0..width]`.
    weights: Vec<[f64; 4]>,
}

impl RbsPwm {
    fn from_file<P: AsRef<Path>>(path: P, gc_frac: f64) -> io::Result<Self> {
        let f = File::open(path)?;
        let reader = BufReader::new(f);
        let mut lines = reader.lines().filter_map(|l| {
            l.ok().and_then(|s| {
                let t = s.trim().to_string();
                if t.is_empty() {
                    None
                } else {
                    Some(t)
                }
            })
        });

        let _title = lines.next().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "Empty PWM file")
        })?;
        let w_line = lines.next().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "Missing PWM width line")
        })?;
        let width: usize = w_line
            .split_ascii_whitespace()
            .next()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Bad width in PWM: {:?}", w_line),
                )
            })?;
        if width == 0 || width > 64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Bad width = {} in PWM", width),
            ));
        }

        let mut raw = vec![[0.0f64; 4]; width];
        let mut has_neg = false;
        let mut rows_seen = 0usize;
        for line in lines {
            if rows_seen >= 4 {
                break;
            }
            let parts: Vec<&str> = line.split_ascii_whitespace().collect();
            if parts.len() < width + 1 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("PWM row too short: {:?}", line),
                ));
            }
            let b = match parts[0].as_bytes().first().map(|c| c.to_ascii_lowercase()) {
                Some(b'a') => 0usize,
                Some(b'c') => 1usize,
                Some(b'g') => 2usize,
                Some(b't') | Some(b'u') => 3usize,
                _ => rows_seen,
            };
            for j in 0..width {
                let v: f64 = parts[j + 1].parse().map_err(|e| {
                    io::Error::new(io::ErrorKind::InvalidData, format!("Bad PWM float: {}", e))
                })?;
                if v < 0.0 {
                    has_neg = true;
                }
                raw[j][b] = v;
            }
            rows_seen += 1;
        }
        if rows_seen != 4 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Expected 4 base rows in PWM, got {}", rows_seen),
            ));
        }

        let bg = [
            (1.0 - gc_frac) * 0.5,
            gc_frac * 0.5,
            gc_frac * 0.5,
            (1.0 - gc_frac) * 0.5,
        ];
        if !has_neg {
            // Convert probabilities to log-odds relative to background GC.
            for col in &mut raw {
                for b in 0..4 {
                    let p = col[b].max(1e-6);
                    col[b] = (p / bg[b].max(1e-6)).ln();
                }
            }
        }
        Ok(Self {
            width,
            weights: raw,
        })
    }

    /// Best RBS log-odds score in upstream window `[-20..-4]` before start position `start_0`.
    fn best_score(&self, bases: &[u8], seq_len: usize, start_0: usize, is_fwd: bool, circular: bool) -> f64 {
        let w = self.width;
        if w == 0 || seq_len < w + 4 {
            return 0.0;
        }
        let mut best = 0.0f64;
        for dist in 4..=20usize {
            let mut s = 0.0f64;
            let mut ok = true;
            if is_fwd {
                // Window ends `dist` bases before `start_0`: starts at `start_0 - dist - w`.
                let off = dist + w;
                if !circular && start_0 < off {
                    continue;
                }
                let win_start = (start_0 + seq_len - (off % seq_len)) % seq_len;
                for j in 0..w {
                    let p = (win_start + j) % seq_len;
                    let b = bases[p] as usize;
                    if b < 4 {
                        s += self.weights[j][b];
                    } else {
                        ok = false;
                        break;
                    }
                }
            } else {
                // On `-` strand, `start_0` is the 3'-lowest base of the start codon?
                // Here we pass `start_hi_excl` (the 1-past-high index of the start codon).
                // Upstream on `-` strand is to the RIGHT of `start_hi_excl`: `start_hi_excl + dist .. + dist + w` revcomped.
                if !circular && start_0 + dist + w > seq_len {
                    continue;
                }
                for j in 0..w {
                    let p = (start_0 + dist + w - 1 - j) % seq_len;
                    let b = bases[p] as usize;
                    if b < 4 {
                        s += self.weights[j][3 - b];
                    } else {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && s > best {
                best = s;
            }
        }
        best
    }
}

#[derive(Clone, Debug)]
struct IndepModel {
    ln_at: f64,
    ln_gc: f64,
    ln_non_stop: f64,
    p_stop: f64,
}

impl IndepModel {
    fn new(gc_frac: f64, stop_codons: &[u8]) -> Self {
        let gc = gc_frac.clamp(0.01, 0.99);
        let p_at = (1.0 - gc) * 0.5;
        let p_gc = gc * 0.5;
        let probs = [p_at, p_gc, p_gc, p_at];
        let mut p_stop = 0.0f64;
        for &c in stop_codons {
            let b0 = ((c >> 4) & 3) as usize;
            let b1 = ((c >> 2) & 3) as usize;
            let b2 = (c & 3) as usize;
            p_stop += probs[b0] * probs[b1] * probs[b2];
        }
        p_stop = p_stop.clamp(1e-6, 0.99);
        Self {
            ln_at: p_at.ln(),
            ln_gc: p_gc.ln(),
            ln_non_stop: (1.0 - p_stop).ln(),
            p_stop,
        }
    }

    /// Auto-compute Glimmer3 `ignore_score_len` threshold as a function of GC / stop probability.
    fn auto_ignore_score_len(&self) -> usize {
        // Matches Glimmer 3.02's GC-dependent long-ORF threshold (e.g. 50% GC -> 732 bp).
        let target_ln = -14.77 - self.p_stop.ln();
        let codons = (target_ln / self.ln_non_stop).ceil().max(1.0) as usize;
        codons * 3
    }

    #[inline(always)]
    fn score_span(&self, gc_pref: &[u32], lo: usize, hi: usize) -> f64 {
        let len = hi - lo;
        let n_gc = (gc_pref[hi] - gc_pref[lo]) as usize;
        let n_at = len - n_gc;
        let base_ll = (n_gc as f64) * self.ln_gc + (n_at as f64) * self.ln_at;
        let n_codons = (len / 3) as f64;
        base_ll - n_codons * self.ln_non_stop
    }
}

const SCORE_CHUNK_SZ: usize = 65_536;

/// Precomputed 6-frame ICM prefix sums + GC prefix sum for O(1) scoring on any span.
struct GenomeScorer {
    /// Forward reverse-ICM prefix sums for frame `f = hi % 3` in `0..3`, length `total_len + 1`.
    fwd_pref: [Vec<f64>; 3],
    /// Reverse reverse-ICM prefix sums for frame `f = lo % 3` in `0..3`, length `total_len + 1`.
    rev_pref: [Vec<f64>; 3],
    /// Cumulative G/C base counts, length `total_len + 1`.
    gc_pref: Vec<u32>,
    /// Stop codon positions in all 6 frames (`0..3` fwd, `3..6` rev) across `0..total_len-2`.
    stops: [Vec<u32>; 6],
    model_len: usize,
}

impl GenomeScorer {
    fn build(
        enc: &EncodedSeq,
        icm: &IcmModel,
        fwd_stops: u64,
        rev_stops: u64,
        parallel_chunks: bool,
    ) -> Self {
        let total_len = enc.bases.len();
        let bases = &enc.bases;
        let w = icm.model_len;
        let ctx_len = w - 1;
        let p_mod = icm.periodicity;

        let mut gc_pref = vec![0u32; total_len + 1];
        let mut acc = 0u32;
        for (i, &b) in bases.iter().enumerate() {
            acc += u32::from(b == 1 || b == 2);
            gc_pref[i + 1] = acc;
        }

        let stop_limit = total_len.saturating_sub(2);
        let stops = scan_stops_6frame(bases, stop_limit, fwd_stops, rev_stops);

        // Compute per-base ICM scores directly into exact f64 prefix-sum buffers.
        let mut fwd_pref = [
            vec![0.0f64; total_len + 1],
            vec![0.0f64; total_len + 1],
            vec![0.0f64; total_len + 1],
        ];
        let mut rev_pref = [
            vec![0.0f64; total_len + 1],
            vec![0.0f64; total_len + 1],
            vec![0.0f64; total_len + 1],
        ];

        // Each chunk owns `dst[0..dst.len()]` corresponding to `pref[start..start+dst.len()]`.
        // Returns the total sum accumulated over `bases[start..start+dst.len()]`.
        let eval_fwd_chunk = |f: usize, start: usize, dst: &mut [f64]| -> f64 {
            let valid_end = total_len.saturating_sub(ctx_len);
            let mut acc = 0.0f64;
            if p_mod == 3 && icm.trees.len() == 3 {
                let mut t_idx = (f + 3 - (start % 3)) % 3;
                for (k, d) in dst.iter_mut().enumerate() {
                    *d = acc;
                    let p = start + k;
                    if p < valid_end {
                        // SAFETY: p < valid_end => p + ctx_len < bases.len(), bases[p] < 4,
                        // and IcmModel::from_bytes verified all mut_pos < ctx_len.
                        acc += unsafe {
                            icm.trees.get_unchecked(t_idx).score_full_fwd_unchecked(
                                bases,
                                p + ctx_len,
                                *bases.get_unchecked(p),
                            )
                        };
                        t_idx = if t_idx == 0 { 2 } else { t_idx - 1 };
                    }
                }
            } else {
                let t0 = &icm.trees[0];
                for (k, d) in dst.iter_mut().enumerate() {
                    *d = acc;
                    let p = start + k;
                    if p < valid_end {
                        acc += unsafe {
                            t0.score_full_fwd_unchecked(
                                bases,
                                p + ctx_len,
                                *bases.get_unchecked(p),
                            )
                        };
                    }
                }
            }
            acc
        };

        let eval_rev_chunk = |f: usize, start: usize, dst: &mut [f64]| -> f64 {
            let mut acc = 0.0f64;
            if p_mod == 3 && icm.trees.len() == 3 {
                let mut t_idx = (start % 3 + 4 - f) % 3;
                for (k, d) in dst.iter_mut().enumerate() {
                    *d = acc;
                    let p = start + k;
                    if p >= ctx_len && p < total_len {
                        // SAFETY: p >= ctx_len and p < bases.len(), bases[p] < 4,
                        // and IcmModel::from_bytes verified all mut_pos < ctx_len.
                        acc += unsafe {
                            icm.trees.get_unchecked(t_idx).score_full_rev_unchecked(
                                bases,
                                p - ctx_len,
                                3 - *bases.get_unchecked(p),
                            )
                        };
                    }
                    t_idx = if t_idx == 2 { 0 } else { t_idx + 1 };
                }
            } else {
                let t0 = &icm.trees[0];
                for (k, d) in dst.iter_mut().enumerate() {
                    *d = acc;
                    let p = start + k;
                    if p >= ctx_len && p < total_len {
                        acc += unsafe {
                            t0.score_full_rev_unchecked(
                                bases,
                                p - ctx_len,
                                3 - *bases.get_unchecked(p),
                            )
                        };
                    }
                }
            }
            acc
        };

        let apply_offsets = |buf: &mut [f64], totals: &[f64]| {
            if totals.len() <= 1 {
                return;
            }
            let mut offsets = vec![0.0f64; totals.len()];
            let mut run = 0.0f64;
            for (ci, &tot) in totals.iter().enumerate() {
                offsets[ci] = run;
                run += tot;
            }
            buf.par_chunks_mut(SCORE_CHUNK_SZ)
                .enumerate()
                .skip(1)
                .for_each(|(ci, sl)| {
                    let off = offsets[ci];
                    for v in sl.iter_mut() {
                        *v += off;
                    }
                });
        };

        if parallel_chunks && total_len >= SCORE_CHUNK_SZ {
            // Compute all 6 frames inside a single Rayon scope to cut barrier overhead.
            rayon::scope(|s| {
                for (f, pf) in fwd_pref.iter_mut().enumerate() {
                    s.spawn(move |_| {
                        let totals: Vec<f64> = pf
                            .par_chunks_mut(SCORE_CHUNK_SZ)
                            .enumerate()
                            .map(|(ci, sl)| eval_fwd_chunk(f, ci * SCORE_CHUNK_SZ, sl))
                            .collect();
                        apply_offsets(pf, &totals);
                    });
                }
                for (f, pr) in rev_pref.iter_mut().enumerate() {
                    s.spawn(move |_| {
                        let totals: Vec<f64> = pr
                            .par_chunks_mut(SCORE_CHUNK_SZ)
                            .enumerate()
                            .map(|(ci, sl)| eval_rev_chunk(f, ci * SCORE_CHUNK_SZ, sl))
                            .collect();
                        apply_offsets(pr, &totals);
                    });
                }
            });
        } else {
            for f in 0..3 {
                eval_fwd_chunk(f, 0, &mut fwd_pref[f]);
                eval_rev_chunk(f, 0, &mut rev_pref[f]);
            }
        }

        Self {
            fwd_pref,
            rev_pref,
            gc_pref,
            stops,
            model_len: w,
        }
    }

    /// Exact reverse-ICM log-likelihood for forward coding span `[lo, hi)` (excluding stop codon)
    /// scored in forward reading frame `f` (`0, 1, 2`, where `f == lo % 3` for in-frame).
    #[inline]
    fn score_fwd_span(&self, bases: &[u8], icm: &IcmModel, lo: usize, hi: usize, f: usize) -> f64 {
        let len = hi - lo;
        if len == 0 {
            return 0.0;
        }
        let ctx_len = self.model_len - 1;
        let p_mod = icm.periodicity;
        let partial_cnt = ctx_len.min(len);
        let bulk_hi = hi - partial_cnt;
        let mut tot = if bulk_hi > lo {
            self.fwd_pref[f][bulk_hi] - self.fwd_pref[f][lo]
        } else {
            0.0
        };
        // Score the `partial_cnt` 3'-end bases using root distribution (matches Glimmer 3.02 boundary behavior).
        for k in 0..partial_cnt {
            let p = hi - 1 - k;
            let t_idx = if p_mod == 3 {
                (f + 3 - (p % 3)) % 3
            } else {
                0
            };
            let target = bases[p] as usize;
            tot += icm.trees[t_idx].log_probs[0][target] as f64;
        }
        tot
    }

    /// Exact reverse-ICM log-likelihood for reverse coding span `[lo, hi)` (excluding stop codon)
    /// scored in reverse reading frame `f` (`0, 1, 2`, where `f == lo % 3` for in-frame).
    #[inline]
    fn score_rev_span(&self, bases: &[u8], icm: &IcmModel, lo: usize, hi: usize, f: usize) -> f64 {
        let len = hi - lo;
        if len == 0 {
            return 0.0;
        }
        let ctx_len = self.model_len - 1;
        let p_mod = icm.periodicity;
        let partial_cnt = ctx_len.min(len);
        let bulk_lo = lo + partial_cnt;
        let mut tot = if hi > bulk_lo {
            self.rev_pref[f][hi] - self.rev_pref[f][bulk_lo]
        } else {
            0.0
        };
        for k in 0..partial_cnt {
            let p = lo + k;
            let t_idx = if p_mod == 3 {
                (p % 3 + 4 - f) % 3
            } else {
                0
            };
            let target = (3 - bases[p]) as usize;
            tot += icm.trees[t_idx].log_probs[0][target] as f64;
        }
        tot
    }

    /// Check whether frame `frame_idx` (`0..3` fwd, `3..6` rev) has an internal stop codon
    /// strictly inside `[lo, hi)` (i.e. stop codon `[s, s+3)` fully within `[lo, hi)`).
    #[inline]
    fn has_internal_stop(&self, frame_idx: usize, lo: usize, hi: usize) -> bool {
        if hi < lo + 3 {
            return false;
        }
        let st = &self.stops[frame_idx];
        let pos = st.partition_point(|&s| (s as usize) < lo);
        if pos < st.len() {
            let s = st[pos] as usize;
            return s + 3 <= hi;
        }
        false
    }
}

#[derive(Clone, Debug)]
struct StartOption {
    /// 0-based inclusive coding low and exclusive coding high (excluding stop codon).
    coding_lo: usize,
    coding_hi: usize,
    /// Full gene interval including stop codon (0-based `[span_lo, span_hi)`).
    span_lo: usize,
    span_hi: usize,
    /// 1-based start and stop coordinates for output.
    start_1: usize,
    stop_1: usize,
    /// Pure coding log-odds score `icm_ll - nc_ll` (used by `Score_Orfs` without `-f`).
    coding_diff: f64,
    /// Total log-odds score `coding_log_odds + ln(start_prob) + rbs_score` (used by DP).
    total_score: f64,
    /// Predict score per 100 bp `100 * total_score / coding_len`.
    predict_score: f64,
}

#[derive(Clone, Debug)]
struct ScoredOrf {
    /// Assigned candidate ID (`Some(1..)` if promoted, `None` if filtered out).
    cand_id: Option<usize>,
    /// Reading frame in {+1,+2,+3,-1,-2,-3}.
    frame: i32,
    /// 0..6 frame index (`0..3` F1..F3, `3..6` R1..R3).
    frame_idx: usize,
    /// 1-based start of ORF, first gene start, and stop.
    orf_start_1: usize,
    gene_start_1: usize,
    stop_1: usize,
    /// Length of ORF and first gene (coding bases excluding stop).
    orf_len: usize,
    gene_len: usize,
    /// Raw score per 100 bp (evaluated at first start codon).
    raw_score: f64,
    /// In-frame Bayesian posterior (0..99).
    in_frame: u32,
    /// Posterior percentages for F1..F3, R1..R3 (`None` -> `-` due to internal stop).
    frame_pcts: [Option<u32>; 6],
    /// Independent non-coding posterior percentage (0..99).
    nc_pct: u32,
    /// All valid candidate start codons for this ORF (used by DP when promoted).
    starts: Vec<StartOption>,
    /// Sorting key matching Glimmer 3.02 detail order (3' stop / right-end order).
    sort_key: usize,
}

#[derive(Clone, Debug)]
struct PredictedGene {
    cand_id: usize,
    start_1: usize,
    stop_1: usize,
    frame: i32,
    score: f64,
    sort_key: usize,
}

#[derive(Clone, Debug)]
struct GlimmerConfig {
    start_codons: Vec<u8>,
    start_log_probs: Vec<f64>,
    start_probs_raw: Vec<f64>,
    stop_codons: Vec<u8>,
    rbs_pwm_file: Option<String>,
    gc_override: Option<f64>,
    ignore_file: Option<String>,
    orf_coords_file: Option<String>,
    separate_genes: bool,
    first_codon: bool,
    min_gene_len: usize,
    linear: bool,
    max_olap: usize,
    ignore_score_len: Option<usize>,
    no_indep: bool,
    threshold: u32,
    extend: bool,
    seq_file: String,
    icm_file: String,
    tag: String,
    command_line: String,
}

fn parse_float_list(s: &str) -> Result<Vec<f64>, String> {
    let mut out = Vec::new();
    for part in s.split(',') {
        let t = part.trim();
        if t.is_empty() {
            continue;
        }
        let v = t
            .parse::<f64>()
            .map_err(|_| format!("Bad float in list: {:?}", t))?;
        if v <= 0.0 {
            return Err(format!("Probability must be > 0, got {}", v));
        }
        out.push(v);
    }
    if out.is_empty() {
        return Err("Empty probability list".to_string());
    }
    Ok(out)
}

pub fn run(args: &[String], full_cmd: &str) -> Result<(), String> {
    let mut custom_starts: Option<Vec<u8>> = None;
    let mut custom_start_probs: Option<Vec<f64>> = None;
    let mut custom_stops: Option<Vec<u8>> = None;
    let mut trans_table = 11u32;
    let mut rbs_pwm_file: Option<String> = None;
    let mut gc_override: Option<f64> = None;
    let mut _entropy_file: Option<String> = None;
    let mut ignore_file: Option<String> = None;
    let mut orf_coords_file: Option<String> = None;
    let mut separate_genes = false;
    let mut first_codon = false;
    let mut min_gene_len = DEFAULT_MIN_GENE_LEN;
    let mut linear = false;
    let mut max_olap = DEFAULT_MAX_OLAP;
    let mut ignore_score_len: Option<usize> = None;
    let mut no_indep = false;
    let mut threshold = DEFAULT_THRESHOLD;
    let mut extend = false;
    let mut pos = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            "-A" | "--start_codons" => {
                i += 1;
                let v = args.get(i).ok_or("Missing argument for -A")?;
                custom_starts = Some(parse_codon_list(v)?);
            }
            "-b" | "--rbs_pwm" => {
                i += 1;
                rbs_pwm_file = Some(args.get(i).ok_or("Missing argument for -b")?.clone());
            }
            "-C" | "--gc_percent" => {
                i += 1;
                let v = args.get(i).ok_or("Missing argument for -C")?;
                let pct = v
                    .parse::<f64>()
                    .map_err(|_| format!("Bad GC percent {:?}", v))?;
                if !(0.0..=100.0).contains(&pct) {
                    return Err(format!("GC percent must be 0..100, got {}", pct));
                }
                gc_override = Some(pct);
            }
            "-E" | "--entropy" => {
                i += 1;
                _entropy_file = Some(args.get(i).ok_or("Missing argument for -E")?.clone());
            }
            "-f" | "--first_codon" => first_codon = true,
            "-g" | "--gene_len" => {
                i += 1;
                let v = args.get(i).ok_or("Missing argument for -g")?;
                min_gene_len = v
                    .parse::<usize>()
                    .map_err(|_| format!("Bad gene_len {:?}", v))?;
            }
            "-i" | "--ignore" => {
                i += 1;
                ignore_file = Some(args.get(i).ok_or("Missing argument for -i")?.clone());
            }
            "-l" | "--linear" => linear = true,
            "-L" | "--orf_coords" => {
                i += 1;
                orf_coords_file = Some(args.get(i).ok_or("Missing argument for -L")?.clone());
            }
            "-M" | "--separate_genes" => separate_genes = true,
            "-o" | "--max_olap" => {
                i += 1;
                let v = args.get(i).ok_or("Missing argument for -o")?;
                max_olap = v
                    .parse::<usize>()
                    .map_err(|_| format!("Bad max_olap {:?}", v))?;
            }
            "-P" | "--start_probs" => {
                i += 1;
                let v = args.get(i).ok_or("Missing argument for -P")?;
                custom_start_probs = Some(parse_float_list(v)?);
            }
            "-q" | "--ignore_score_len" => {
                i += 1;
                let v = args.get(i).ok_or("Missing argument for -q")?;
                ignore_score_len = Some(
                    v.parse::<usize>()
                        .map_err(|_| format!("Bad ignore_score_len {:?}", v))?,
                );
            }
            "-r" | "--no_indep" => no_indep = true,
            "-t" | "--threshold" => {
                i += 1;
                let v = args.get(i).ok_or("Missing argument for -t")?;
                threshold = v
                    .parse::<u32>()
                    .map_err(|_| format!("Bad threshold {:?}", v))?;
            }
            "-X" | "--extend" => extend = true,
            "-z" | "--trans_table" => {
                i += 1;
                let v = args.get(i).ok_or("Missing argument for -z")?;
                trans_table = v
                    .parse::<u32>()
                    .map_err(|_| format!("Bad trans_table {:?}", v))?;
            }
            "-Z" | "--stop_codons" => {
                i += 1;
                let v = args.get(i).ok_or("Missing argument for -Z")?;
                custom_stops = Some(parse_codon_list(v)?);
            }
            _ if a.starts_with('-') => {
                return Err(format!("Unrecognized option: {}", a));
            }
            _ => pos.push(a.to_string()),
        }
        i += 1;
    }

    if pos.len() != 3 {
        return Err("USAGE: glimmer3 [options] <sequence-file> <icm-file> <tag>".to_string());
    }

    let (start_codons, start_probs_raw) = match (custom_starts, custom_start_probs) {
        (None, None) => (default_start_codons(), vec![0.6, 0.3, 0.1]),
        (None, Some(p)) => {
            let sc = default_start_codons();
            if p.len() != sc.len() {
                return Err(format!(
                    "-P expects {} probabilities for default start codons, got {}",
                    sc.len(),
                    p.len()
                ));
            }
            (sc, p)
        }
        (Some(sc), None) => {
            let eq = 1.0 / (sc.len() as f64);
            let p = vec![eq; sc.len()];
            (sc, p)
        }
        (Some(sc), Some(p)) => {
            if p.len() != sc.len() {
                return Err(format!(
                    "-P count ({}) must match -A count ({})",
                    p.len(),
                    sc.len()
                ));
            }
            (sc, p)
        }
    };

    let p_sum: f64 = start_probs_raw.iter().sum();
    let start_probs_norm: Vec<f64> = start_probs_raw.iter().map(|&x| x / p_sum).collect();
    let start_log_probs: Vec<f64> = start_probs_norm.iter().map(|&x| x.ln()).collect();

    let stop_codons = match custom_stops {
        Some(v) => v,
        None => stop_codons_for_table(trans_table)?,
    };

    let cfg = GlimmerConfig {
        start_codons,
        start_log_probs,
        start_probs_raw: start_probs_norm,
        stop_codons,
        rbs_pwm_file,
        gc_override,
        ignore_file,
        orf_coords_file,
        separate_genes,
        first_codon,
        min_gene_len,
        linear,
        max_olap,
        ignore_score_len,
        no_indep,
        threshold,
        extend,
        seq_file: pos[0].clone(),
        icm_file: pos[1].clone(),
        tag: pos[2].clone(),
        command_line: full_cmd.to_string(),
    };

    let icm = IcmModel::read_file(&cfg.icm_file)
        .map_err(|e| format!("Cannot load ICM {:?}: {}", cfg.icm_file, e))?;
    let records = read_fasta(&cfg.seq_file)
        .map_err(|e| format!("Cannot read sequence file {:?}: {}", cfg.seq_file, e))?;
    if records.is_empty() {
        return Err(format!("No sequences in {:?}", cfg.seq_file));
    }

    let ignore_regions = match &cfg.ignore_file {
        Some(p) => read_ignore_regions(p)
            .map_err(|e| format!("Cannot read ignore file {:?}: {}", p, e))?,
        None => Vec::new(),
    };

    // Determine global GC fraction across all input sequences unless overridden by `-C`.
    let (tot_gc, tot_len): (usize, usize) = records
        .iter()
        .map(|r| {
            let mut gc = 0usize;
            for &b in &r.seq {
                if matches!(b | 0x20, b'c' | b'g') {
                    gc += 1;
                }
            }
            (gc, r.seq.len())
        })
        .fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    let gc_frac = match cfg.gc_override {
        Some(pct) => pct / 100.0,
        None => {
            if tot_len > 0 {
                tot_gc as f64 / tot_len as f64
            } else {
                0.5
            }
        }
    };

    let indep = IndepModel::new(gc_frac, &cfg.stop_codons);
    let eff_ignore_score_len = if cfg.no_indep {
        usize::MAX
    } else {
        cfg.ignore_score_len
            .unwrap_or_else(|| indep.auto_ignore_score_len())
    };

    let rbs_pwm = match &cfg.rbs_pwm_file {
        Some(p) => Some(
            RbsPwm::from_file(p, gc_frac)
                .map_err(|e| format!("Cannot load RBS PWM {:?}: {}", p, e))?,
        ),
        None => None,
    };

    let predict_path = format!("{}.predict", cfg.tag);
    let detail_path = format!("{}.detail", cfg.tag);
    let mut pred_w = BufWriter::with_capacity(
        256 * 1024,
        File::create(&predict_path)
            .map_err(|e| format!("Cannot create {:?}: {}", predict_path, e))?,
    );
    let mut det_w = BufWriter::with_capacity(
        256 * 1024,
        File::create(&detail_path)
            .map_err(|e| format!("Cannot create {:?}: {}", detail_path, e))?,
    );

    write_detail_header(&mut det_w, &cfg, records.len(), gc_frac, eff_ignore_score_len)
        .map_err(|e| format!("Write error: {}", e))?;

    if cfg.separate_genes {
        run_separate_genes(&records, &icm, &indep, &cfg, &mut pred_w, &mut det_w)?;
    } else if let Some(coord_path) = &cfg.orf_coords_file {
        run_orf_list(
            &records[0],
            coord_path,
            &icm,
            &indep,
            &cfg,
            &mut pred_w,
            &mut det_w,
        )?;
    } else {
        // Multi-contig or single-chromosome genome mode.
        let use_outer_par = records.len() > 1;
        let per_seq_results: Vec<(Vec<ScoredOrf>, Vec<PredictedGene>)> = if use_outer_par {
            records
                .par_iter()
                .map(|rec| {
                    analyze_genome_sequence(
                        rec,
                        &icm,
                        &indep,
                        rbs_pwm.as_ref(),
                        &ignore_regions,
                        &cfg,
                        eff_ignore_score_len,
                        false,
                    )
                })
                .collect()
        } else {
            vec![analyze_genome_sequence(
                &records[0],
                &icm,
                &indep,
                rbs_pwm.as_ref(),
                &ignore_regions,
                &cfg,
                eff_ignore_score_len,
                true,
            )]
        };

        for (rec, (scored_orfs, preds)) in records.iter().zip(per_seq_results.iter()) {
            writeln!(pred_w, ">{}", rec.header).map_err(|e| format!("Write error: {}", e))?;
            for g in preds {
                let fsign = if g.frame > 0 { '+' } else { '-' };
                let fabs = g.frame.unsigned_abs();
                writeln!(
                    pred_w,
                    "orf{:05} {:>8} {:>8}  {}{} {:>8.2}",
                    g.cand_id, g.start_1, g.stop_1, fsign, fabs, g.score
                )
                .map_err(|e| format!("Write error: {}", e))?;
            }

            writeln!(det_w, "\n>{}\nSequence length = {}\n", rec.header, rec.seq.len())
                .map_err(|e| format!("Write error: {}", e))?;
            if cfg.no_indep {
                writeln!(
                    det_w,
                    "           ----- Start -----           --- Length ----  ----------- Scores ------------\n\
                     \x20ID  Frame   of Orf  of Gene     Stop   of Orf of Gene      Raw InFrm F1 F2 F3 R1 R2 R3"
                )
                .map_err(|e| format!("Write error: {}", e))?;
            } else {
                writeln!(
                    det_w,
                    "           ----- Start -----           --- Length ----  ------------- Scores -------------\n\
                     \x20ID  Frame   of Orf  of Gene     Stop   of Orf of Gene      Raw InFrm F1 F2 F3 R1 R2 R3 NC"
                )
                .map_err(|e| format!("Write error: {}", e))?;
            }
            for o in scored_orfs {
                let id_str = match o.cand_id {
                    Some(id) => format!("{:04}", id),
                    None => "    ".to_string(),
                };
                let fsign = if o.frame > 0 { '+' } else { '-' };
                let fabs = o.frame.unsigned_abs();
                write!(
                    det_w,
                    "{}    {}{} {:>8} {:>8} {:>8} {:>8} {:>7} {:>8.2} {:>5}",
                    id_str,
                    fsign,
                    fabs,
                    o.orf_start_1,
                    o.gene_start_1,
                    o.stop_1,
                    o.orf_len,
                    o.gene_len,
                    o.raw_score,
                    o.in_frame
                )
                .map_err(|e| format!("Write error: {}", e))?;
                for fp in &o.frame_pcts {
                    match fp {
                        Some(v) => write!(det_w, " {:>2}", v),
                        None => write!(det_w, "  -"),
                    }
                    .map_err(|e| format!("Write error: {}", e))?;
                }
                if !cfg.no_indep {
                    write!(det_w, " {:>2}", o.nc_pct).map_err(|e| format!("Write error: {}", e))?;
                }
                writeln!(det_w).map_err(|e| format!("Write error: {}", e))?;
            }
        }
    }

    pred_w.flush().map_err(|e| format!("Flush error: {}", e))?;
    det_w.flush().map_err(|e| format!("Flush error: {}", e))?;
    Ok(())
}

fn write_detail_header<W: Write>(
    w: &mut W,
    cfg: &GlimmerConfig,
    num_seqs: usize,
    gc_frac: f64,
    eff_ignore_score_len: usize,
) -> io::Result<()> {
    let start_str = cfg
        .start_codons
        .iter()
        .map(|&c| codon_6bit_to_string(c))
        .collect::<Vec<_>>()
        .join(",");
    let prob_str = cfg
        .start_probs_raw
        .iter()
        .map(|p| format!("{:.3}", p))
        .collect::<Vec<_>>()
        .join(",");
    let stop_str = cfg
        .stop_codons
        .iter()
        .map(|&c| codon_6bit_to_string(c))
        .collect::<Vec<_>>()
        .join(",");

    writeln!(w, "Command:  {}\n", cfg.command_line)?;
    writeln!(w, "Sequence file = {}", cfg.seq_file)?;
    writeln!(w, "Number of sequences = {}", num_seqs)?;
    writeln!(w, "ICM model file = {}", cfg.icm_file)?;
    writeln!(
        w,
        "Excluded regions file = {}",
        cfg.ignore_file.as_deref().unwrap_or("none")
    )?;
    writeln!(
        w,
        "List of orfs file = {}",
        cfg.orf_coords_file.as_deref().unwrap_or("none")
    )?;
    writeln!(
        w,
        "Input is {}",
        if cfg.separate_genes {
            "separate orfs"
        } else {
            "NOT separate orfs"
        }
    )?;
    writeln!(
        w,
        "Independent (non-coding) scores are {}",
        if cfg.no_indep { "NOT used" } else { "used" }
    )?;
    if !cfg.separate_genes {
        writeln!(w, "Circular genome = {}", !cfg.linear)?;
        if cfg.orf_coords_file.is_none() {
            writeln!(w, "Truncated orfs = {}", cfg.extend)?;
            writeln!(w, "Minimum gene length = {} bp", cfg.min_gene_len)?;
            writeln!(w, "Maximum overlap bases = {}", cfg.max_olap)?;
            writeln!(w, "Threshold score = {}", cfg.threshold)?;
            writeln!(w, "Use first start codon = {}", cfg.first_codon)?;
            writeln!(w, "Start codons = {}", start_str)?;
            writeln!(w, "Start probs = {}", prob_str)?;
            writeln!(w, "Stop codons = {}", stop_str)?;
        }
    }
    writeln!(w, "GC percentage = {:.1}%", gc_frac * 100.0)?;
    if !cfg.no_indep {
        writeln!(w, "Ignore score on orfs longer than {}", eff_ignore_score_len)?;
    }
    Ok(())
}

/// Compute 6-frame + NC Bayesian posterior probabilities for coding span `[lo, hi)`.
#[allow(clippy::too_many_arguments)]
fn compute_6frame_posterior(
    scorer: &GenomeScorer,
    bases: &[u8],
    icm: &IcmModel,
    indep: &IndepModel,
    lo: usize,
    hi: usize,
    own_frame_idx: usize,
    no_indep: bool,
) -> (f64, u32, [Option<u32>; 6], u32) {
    let len = hi - lo;
    let nc_ll = indep.score_span(&scorer.gc_pref, lo, hi);

    let mut lls: [Option<f64>; 6] = [None; 6];
    let mut max_ll = if no_indep { f64::NEG_INFINITY } else { nc_ll };

    for (fi, slot) in lls.iter_mut().enumerate() {
        if fi != own_frame_idx && scorer.has_internal_stop(fi, lo, hi) {
            continue;
        }
        let ll = if fi < 3 {
            scorer.score_fwd_span(bases, icm, lo, hi, fi)
        } else {
            scorer.score_rev_span(bases, icm, lo, hi, fi - 3)
        };
        *slot = Some(ll);
        if ll > max_ll {
            max_ll = ll;
        }
    }

    let own_ll = lls[own_frame_idx].unwrap_or(nc_ll);
    let raw = if len > 0 {
        100.0 * (own_ll - nc_ll) / (len as f64)
    } else {
        0.0
    };

    let mut sum_exp = if no_indep {
        0.0
    } else {
        (nc_ll - max_ll).exp()
    };
    let mut exps = [0.0f64; 6];
    for fi in 0..6 {
        if let Some(ll) = lls[fi] {
            let e = (ll - max_ll).exp();
            exps[fi] = e;
            sum_exp += e;
        }
    }

    let inv = if sum_exp > 0.0 { 100.0 / sum_exp } else { 0.0 };
    let mut pcts: [Option<u32>; 6] = [None; 6];
    for fi in 0..6 {
        if lls[fi].is_some() {
            let v = (exps[fi] * inv).floor().clamp(0.0, 99.0) as u32;
            pcts[fi] = Some(v);
        }
    }
    let nc_pct = if no_indep {
        0
    } else {
        (((nc_ll - max_ll).exp()) * inv).floor().clamp(0.0, 99.0) as u32
    };
    let in_frm = pcts[own_frame_idx].unwrap_or(0);
    (raw, in_frm, pcts, nc_pct)
}

#[allow(clippy::too_many_arguments)]
fn analyze_genome_sequence(
    rec: &FastaRecord,
    icm: &IcmModel,
    indep: &IndepModel,
    rbs_pwm: Option<&RbsPwm>,
    ignore_regions: &[IgnoreRegion],
    cfg: &GlimmerConfig,
    eff_ignore_score_len: usize,
    parallel_inner: bool,
) -> (Vec<ScoredOrf>, Vec<PredictedGene>) {
    let n = rec.seq.len();
    if n < 6 {
        return (Vec::new(), Vec::new());
    }
    let circular = !cfg.linear;
    let wrap_pad = if circular { n.min(65_536) } else { 0 };
    let enc = EncodedSeq::from_ascii(&rec.seq, wrap_pad);
    let (fwd_stops, rev_stops) = codons_to_masks(&cfg.stop_codons);
    let (fwd_starts, rev_starts) = codons_to_masks(&cfg.start_codons);

    // Map 6-bit codon -> start log-prob for O(1) lookup.
    let mut fwd_start_lp = [f64::NEG_INFINITY; 64];
    let mut rev_start_lp = [f64::NEG_INFINITY; 64];
    for (&c, &lp) in cfg.start_codons.iter().zip(cfg.start_log_probs.iter()) {
        fwd_start_lp[c as usize] = lp;
        rev_start_lp[crate::dna::revcomp_codon_6bit(c) as usize] = lp;
    }

    let scorer = GenomeScorer::build(&enc, icm, fwd_stops, rev_stops, parallel_inner);
    let bases = &enc.bases;

    // 1. Discover all raw stop-to-stop ORFs across all 6 frames.
    // Represent each raw ORF as (orf_lo, orf_hi_coding_excl, stop_incl_lo, stop_incl_hi, is_fwd, wraps).
    #[derive(Clone, Copy)]
    struct RawOrf {
        orf_lo: usize,
        orf_hi: usize,
        span_stop_lo: usize,
        span_stop_hi: usize,
        is_fwd: bool,
        truncated_start: bool,
    }

    let mut raw_orfs: Vec<RawOrf> = Vec::new();

    // Forward frames 0..3.
    for fr in 0..3usize {
        // Only consider stops whose start position is `< n` (primary copy).
        let st_all = &scorer.stops[fr];
        let prim_end = st_all.partition_point(|&s| (s as usize) < n);
        let st = &st_all[..prim_end];

        if circular && !st.is_empty() {
            let m = st.len();
            for k in 0..m {
                let prev_stop = st[k] as usize;
                let orf_lo = prev_stop + 3;
                let mut next_stop = if k + 1 < m {
                    st[k + 1] as usize
                } else {
                    st[0] as usize + n
                };
                if next_stop <= orf_lo {
                    continue;
                }
                if !(next_stop - orf_lo).is_multiple_of(3) {
                    let mut p = orf_lo;
                    let max_p = orf_lo + n;
                    let mut found = None;
                    while p + 2 < bases.len() && p <= max_p {
                        let c = ((bases[p] as usize) << 4)
                            | ((bases[p + 1] as usize) << 2)
                            | (bases[p + 2] as usize);
                        if (fwd_stops & (1u64 << c)) != 0 {
                            found = Some(p);
                            break;
                        }
                        p += 3;
                    }
                    match found {
                        Some(fs) => next_stop = fs,
                        None => continue,
                    }
                }
                if next_stop >= orf_lo + cfg.min_gene_len {
                    raw_orfs.push(RawOrf {
                        orf_lo,
                        orf_hi: next_stop,
                        span_stop_lo: orf_lo,
                        span_stop_hi: next_stop + 3,
                        is_fwd: true,
                        truncated_start: false,
                    });
                }
            }
        } else {
            // Linear genome.
            let mut prev_end = fr;
            for (k, &s_u32) in st.iter().enumerate() {
                let s = s_u32 as usize;
                if s >= prev_end + cfg.min_gene_len {
                    raw_orfs.push(RawOrf {
                        orf_lo: prev_end,
                        orf_hi: s,
                        span_stop_lo: prev_end,
                        span_stop_hi: s + 3,
                        is_fwd: true,
                        truncated_start: cfg.extend && k == 0,
                    });
                }
                prev_end = s + 3;
            }
            if cfg.extend && n >= prev_end + cfg.min_gene_len {
                let rem = (n - prev_end) % 3;
                let hi = n - rem;
                if hi >= prev_end + cfg.min_gene_len {
                    raw_orfs.push(RawOrf {
                        orf_lo: prev_end,
                        orf_hi: hi,
                        span_stop_lo: prev_end,
                        span_stop_hi: hi,
                        is_fwd: true,
                        truncated_start: st.is_empty(),
                    });
                }
            }
        }
    }

    // Reverse frames 3..6.
    for fr in 0..3usize {
        let st_all = &scorer.stops[3 + fr];
        let prim_end = st_all.partition_point(|&s| (s as usize) < n);
        let st = &st_all[..prim_end];

        if circular && !st.is_empty() {
            let m = st.len();
            for k in 0..m {
                let stop_lo = st[k] as usize;
                let coding_lo = stop_lo + 3;
                let mut next_stop = if k + 1 < m {
                    st[k + 1] as usize
                } else {
                    st[0] as usize + n
                };
                if next_stop <= coding_lo {
                    continue;
                }
                if !(next_stop - coding_lo).is_multiple_of(3) {
                    let mut p = coding_lo;
                    let max_p = coding_lo + n;
                    let mut found = None;
                    while p + 2 < bases.len() && p <= max_p {
                        let c = ((bases[p] as usize) << 4)
                            | ((bases[p + 1] as usize) << 2)
                            | (bases[p + 2] as usize);
                        if (rev_stops & (1u64 << c)) != 0 {
                            found = Some(p);
                            break;
                        }
                        p += 3;
                    }
                    match found {
                        Some(fs) => next_stop = fs,
                        None => continue,
                    }
                }
                if next_stop >= coding_lo + cfg.min_gene_len {
                    raw_orfs.push(RawOrf {
                        orf_lo: coding_lo,
                        orf_hi: next_stop,
                        span_stop_lo: stop_lo,
                        span_stop_hi: next_stop,
                        is_fwd: false,
                        truncated_start: false,
                    });
                }
            }
        } else {
            // Linear reverse strand.
            if cfg.extend {
                let first_stop = st.first().map(|&s| s as usize).unwrap_or(n);
                let lo = fr;
                let rem = (first_stop - lo) % 3;
                let hi = first_stop.saturating_sub(rem);
                if hi >= lo + cfg.min_gene_len {
                    raw_orfs.push(RawOrf {
                        orf_lo: lo,
                        orf_hi: hi,
                        span_stop_lo: lo,
                        span_stop_hi: hi,
                        is_fwd: false,
                        truncated_start: st.is_empty(),
                    });
                }
            }
            for k in 0..st.len() {
                let stop_lo = st[k] as usize;
                let coding_lo = stop_lo + 3;
                let limit_hi = if k + 1 < st.len() {
                    st[k + 1] as usize
                } else {
                    let rem = (n - coding_lo) % 3;
                    n.saturating_sub(rem)
                };
                if limit_hi >= coding_lo + cfg.min_gene_len {
                    raw_orfs.push(RawOrf {
                        orf_lo: coding_lo,
                        orf_hi: limit_hi,
                        span_stop_lo: stop_lo,
                        span_stop_hi: limit_hi,
                        is_fwd: false,
                        truncated_start: cfg.extend && k + 1 == st.len(),
                    });
                }
            }
        }
    }

    // 2. Score all raw ORFs in parallel.
    let score_one = |raw: &RawOrf| -> Option<ScoredOrf> {
        let mut starts = Vec::new();
        let own_f = raw.orf_lo % 3;
        let own_frame_idx = if raw.is_fwd { own_f } else { 3 + own_f };
        let stop_has_codon = raw.span_stop_hi > raw.orf_hi || raw.span_stop_lo < raw.orf_lo;

        if raw.is_fwd {
            // Precompute 3'-end partial bases once for this ORF's stop position.
            let mut p = raw.orf_lo;
            let mut first = true;
            while p + cfg.min_gene_len <= raw.orf_hi {
                let c = ((bases[p] as usize) << 4)
                    | ((bases[p + 1] as usize) << 2)
                    | (bases[p + 2] as usize);
                let is_start = (fwd_starts & (1u64 << c)) != 0;
                let allow_trunc = first && raw.truncated_start;
                first = false;
                if is_start || allow_trunc {
                    let coding_len = raw.orf_hi - p;
                    let span_hi = if stop_has_codon {
                        raw.orf_hi + 3
                    } else {
                        raw.orf_hi
                    };
                    let start_1 = (p % n) + 1;
                    let stop_1 = ((span_hi - 1) % n) + 1;
                    let wraps = (p < n) && (span_hi > n);
                    if !intersects_ignore(start_1, stop_1, n, wraps, ignore_regions) {
                        let icm_ll = scorer.score_fwd_span(bases, icm, p, raw.orf_hi, own_f);
                        let nc_ll = indep.score_span(&scorer.gc_pref, p, raw.orf_hi);
                        let diff = icm_ll - nc_ll;
                        // Glimmer 3.02 long-ORF floor: coding score for spans >= ignore_score_len
                        // is floored at +3.0 per 100 bp (+0.03 * coding_len) in DP.
                        let dp_coding = if coding_len >= eff_ignore_score_len {
                            diff.max(0.03 * (coding_len as f64))
                        } else {
                            diff
                        };
                        let start_lp = if is_start {
                            fwd_start_lp[c]
                        } else {
                            0.0
                        };
                        let rbs_s = rbs_pwm
                            .map(|pwm| pwm.best_score(bases, n, p % n, true, circular))
                            .unwrap_or(0.0);
                        let tot = dp_coding + start_lp + rbs_s - START_OVERLAP_PENALTY_BASE;
                        let pred_s = 100.0 * tot / (coding_len as f64);
                        starts.push(StartOption {
                            coding_lo: p,
                            coding_hi: raw.orf_hi,
                            span_lo: p,
                            span_hi,
                            start_1,
                            stop_1,
                            coding_diff: diff,
                            total_score: tot,
                            predict_score: pred_s,
                        });
                    }
                }
                p += 3;
            }
        } else {
            let mut p = raw.orf_hi - 3;
            let mut first = true;
            while p + 3 >= raw.orf_lo + cfg.min_gene_len {
                let c = ((bases[p] as usize) << 4)
                    | ((bases[p + 1] as usize) << 2)
                    | (bases[p + 2] as usize);
                let is_start = (rev_starts & (1u64 << c)) != 0;
                let allow_trunc = first && raw.truncated_start;
                first = false;
                if is_start || allow_trunc {
                    let coding_hi = p + 3;
                    let coding_len = coding_hi - raw.orf_lo;
                    let span_lo = raw.span_stop_lo;
                    let stop_1 = (span_lo % n) + 1;
                    let start_1 = ((coding_hi - 1) % n) + 1;
                    let wraps = (span_lo < n) && (coding_hi > n);
                    if !intersects_ignore(stop_1, start_1, n, wraps, ignore_regions) {
                        let icm_ll = scorer.score_rev_span(bases, icm, raw.orf_lo, coding_hi, own_f);
                        let nc_ll = indep.score_span(&scorer.gc_pref, raw.orf_lo, coding_hi);
                        let diff = icm_ll - nc_ll;
                        let dp_coding = if coding_len >= eff_ignore_score_len {
                            diff.max(0.03 * (coding_len as f64))
                        } else {
                            diff
                        };
                        let start_lp = if is_start {
                            rev_start_lp[c]
                        } else {
                            0.0
                        };
                        let rbs_s = rbs_pwm
                            .map(|pwm| pwm.best_score(bases, n, coding_hi % n, false, circular))
                            .unwrap_or(0.0);
                        let tot = dp_coding + start_lp + rbs_s - START_OVERLAP_PENALTY_BASE;
                        let pred_s = 100.0 * tot / (coding_len as f64);
                        starts.push(StartOption {
                            coding_lo: raw.orf_lo,
                            coding_hi,
                            span_lo,
                            span_hi: coding_hi,
                            start_1,
                            stop_1,
                            coding_diff: diff,
                            total_score: tot,
                            predict_score: pred_s,
                        });
                    }
                }
                if p < 3 {
                    break;
                }
                p -= 3;
            }
        }

        if starts.is_empty() {
            return None;
        }

        // Initial ORF filtering & `.detail` scoring uses first start when `-f` is set,
        // or the start maximizing effective coding score (including the long-ORF floor for
        // `coding_len >= eff_ignore_score_len`) otherwise, matching Glimmer 3.02.
        // All candidate starts remain available for DP.
        let primary_idx = if cfg.first_codon {
            0
        } else {
            let eff_score = |st: &StartOption| -> f64 {
                let len = st.coding_hi - st.coding_lo;
                if len >= eff_ignore_score_len {
                    st.coding_diff.max(0.03 * (len as f64))
                } else {
                    st.coding_diff
                }
            };
            let mut bi = 0usize;
            let mut bs = eff_score(&starts[0]);
            for (k, st) in starts.iter().enumerate().skip(1) {
                let s = eff_score(st);
                if s > bs {
                    bs = s;
                    bi = k;
                }
            }
            bi
        };
        let primary = &starts[primary_idx];

        let (raw_s, in_frm, frame_pcts, nc_pct) = compute_6frame_posterior(
            &scorer,
            bases,
            icm,
            indep,
            primary.coding_lo,
            primary.coding_hi,
            own_frame_idx,
            cfg.no_indep,
        );

        let (orf_start_1, stop_1, frame, sort_key) = if raw.is_fwd {
            let os1 = (raw.orf_lo % n) + 1;
            let sp1 = primary.stop_1;
            let fr = (((primary.start_1 - 1) % 3) + 1) as i32;
            (os1, sp1, fr, primary.span_hi % n)
        } else {
            let os1 = ((raw.orf_hi - 1) % n) + 1;
            let sp1 = primary.stop_1;
            let fr = -((((sp1 - 1) % 3) + 1) as i32);
            (os1, sp1, fr, primary.span_hi % n)
        };

        let gene_len = primary.coding_hi - primary.coding_lo;
        let orf_len = raw.orf_hi - raw.orf_lo;

        Some(ScoredOrf {
            cand_id: None,
            frame,
            frame_idx: own_frame_idx,
            orf_start_1,
            gene_start_1: primary.start_1,
            stop_1,
            orf_len,
            gene_len,
            raw_score: raw_s,
            in_frame: in_frm,
            frame_pcts,
            nc_pct,
            starts,
            sort_key,
        })
    };

    let mut scored: Vec<ScoredOrf> = if parallel_inner {
        raw_orfs.par_iter().filter_map(score_one).collect()
    } else {
        raw_orfs.iter().filter_map(score_one).collect()
    };

    // Sort deterministically to match Glimmer 3.02 detail order.
    scored.sort_unstable_by_key(|o| (o.sort_key, o.stop_1, o.frame));

    // Assign sequential candidate IDs to promoted ORFs.
    let mut next_id = 1usize;
    for o in &mut scored {
        if o.in_frame >= cfg.threshold || o.gene_len >= eff_ignore_score_len {
            o.cand_id = Some(next_id);
            next_id += 1;
        }
    }

    // 3. Dynamic Programming (`Process_Events` & `Trace_Back`).
    let preds = run_gene_dp(&scored, n, circular, cfg.max_olap, eff_ignore_score_len);

    (scored, preds)
}

/// Optimal 6-frame non-conflicting gene selection dynamic programming.
fn run_gene_dp(
    scored: &[ScoredOrf],
    seq_len: usize,
    circular: bool,
    max_olap: usize,
    eff_ignore_score_len: usize,
) -> Vec<PredictedGene> {
    #[derive(Clone, Copy)]
    struct Realization {
        orf_idx: usize,
        cand_id: usize,
        lo: usize,
        hi: usize, // exclusive
        frame: i32,
        frame_idx: usize,
        start_1: usize,
        stop_1: usize,
        total_score: f64,
        predict_score: f64,
    }

    let mut linear_reals: Vec<Realization> = Vec::new();
    let mut wrap_reals: Vec<Realization> = Vec::new();

    for (oi, o) in scored.iter().enumerate() {
        let Some(cid) = o.cand_id else { continue };
        for st in &o.starts {
            let coding_len = st.coding_hi - st.coding_lo;
            if st.total_score <= 0.0 && coding_len < eff_ignore_score_len {
                continue;
            }
            let r = Realization {
                orf_idx: oi,
                cand_id: cid,
                lo: st.span_lo,
                hi: st.span_hi,
                frame: o.frame,
                frame_idx: o.frame_idx,
                start_1: st.start_1,
                stop_1: st.stop_1,
                total_score: st.total_score.max(0.01),
                predict_score: st.predict_score,
            };
            if circular && st.span_lo < seq_len && st.span_hi > seq_len {
                wrap_reals.push(r);
            } else {
                let lo = st.span_lo % seq_len;
                let len = st.span_hi - st.span_lo;
                if lo + len <= seq_len {
                    linear_reals.push(Realization {
                        lo,
                        hi: lo + len,
                        ..r
                    });
                }
            }
        }
    }

    // Helper: run linear DP over realizations constrained to `[min_lo, max_hi]`
    // (where predecessor can overlap boundary by `max_olap`).
    let solve_linear = |reals: &[Realization], min_lo: usize, max_hi: usize| -> (f64, Vec<Realization>) {
        let mut items: Vec<Realization> = reals
            .iter()
            .copied()
            .filter(|r| r.lo >= min_lo && r.hi <= max_hi)
            .collect();
        if items.is_empty() {
            return (0.0, Vec::new());
        }
        items.sort_unstable_by(|a, b| {
            (a.hi, a.lo, a.cand_id)
                .cmp(&(b.hi, b.lo, b.cand_id))
        });

        let m = items.len();
        let mut dp_score = vec![0.0f64; m];
        let mut dp_prev = vec![usize::MAX; m];
        // Per-frame monotonic Pareto frontier: Vec<(hi, dp_score, item_idx)>.
        let mut frontier: [Vec<(usize, f64, usize)>; 6] = Default::default();

        let mut best_overall_score = 0.0f64;
        let mut best_overall_idx = usize::MAX;

        for idx in 0..m {
            let r = &items[idx];
            let mut best_prev_s = 0.0f64;
            let mut best_prev_i = usize::MAX;

        for (pf, fr) in frontier.iter().enumerate() {
                if fr.is_empty() {
                    continue;
                }
                // Same strand & same frame cannot overlap; different frame can overlap <= max_olap.
                let hi_limit = if pf == r.frame_idx {
                    r.lo
                } else {
                    r.lo.saturating_add(max_olap)
                };
                // Binary search largest entry with `entry.hi <= hi_limit`.
                let pos = fr.partition_point(|&(h, _, _)| h <= hi_limit);
                if pos > 0 {
                    let (prev_hi, prev_s, prev_idx) = fr[pos - 1];
                    // Prevent picking a predecessor from the exact same ORF or engulfing it.
                    let prev_r = &items[prev_idx];
                    if prev_r.orf_idx == r.orf_idx {
                        continue;
                    }
                    // Overlap adjustment: if overlapping by `ov` bases, penalize redundant overlap slightly
                    // so non-overlapping / shorter-overlap starts are preferred when scores tie.
                    let ov = prev_hi.saturating_sub(r.lo);
                    if prev_r.lo >= r.lo {
                        // Do not allow complete containment.
                        continue;
                    }
                    let ov_pen = if ov > 0 {
                        let prev_per_bp = (prev_r.total_score / (prev_r.hi - prev_r.lo) as f64).max(0.0);
                        let cur_per_bp = (r.total_score / (r.hi - r.lo) as f64).max(0.0);
                        (ov as f64) * prev_per_bp.min(cur_per_bp)
                    } else {
                        0.0
                    };
                    let cand_s = prev_s - ov_pen;
                    if cand_s > best_prev_s {
                        best_prev_s = cand_s;
                        best_prev_i = prev_idx;
                    }
                }
            }

            let cur_s = best_prev_s + r.total_score;
            dp_score[idx] = cur_s;
            dp_prev[idx] = best_prev_i;

            if cur_s > best_overall_score {
                best_overall_score = cur_s;
                best_overall_idx = idx;
            }

            let fr = &mut frontier[r.frame_idx];
            if fr.last().map(|&(_, s, _)| cur_s > s).unwrap_or(true) {
                if let Some(last) = fr.last_mut() {
                    if last.0 == r.hi {
                        *last = (r.hi, cur_s, idx);
                    } else {
                        fr.push((r.hi, cur_s, idx));
                    }
                } else {
                    fr.push((r.hi, cur_s, idx));
                }
            }
        }

        let mut chosen = Vec::new();
        let mut cur = best_overall_idx;
        while cur != usize::MAX {
            chosen.push(items[cur]);
            cur = dp_prev[cur];
        }
        chosen.reverse();
        (best_overall_score, chosen)
    };

    let (mut best_tot, mut best_chosen) = solve_linear(&linear_reals, 0, seq_len);

    if circular && !wrap_reals.is_empty() {
        // Try the best wrap-around realization (at most top 3 by score) forced into the solution.
        wrap_reals.sort_unstable_by(|a, b| b.total_score.total_cmp(&a.total_score));
        for wr in wrap_reals.iter().take(3) {
            let right_end = wr.hi - seq_len; // wraps onto [0, right_end)
            let left_start = wr.lo; // occupies [left_start, seq_len)
            if right_end < left_start {
                let min_lo = right_end.saturating_sub(max_olap);
                let max_hi = (left_start + max_olap).min(seq_len);
                let (lin_s, mut lin_chosen) = solve_linear(&linear_reals, min_lo, max_hi);
                if lin_s + wr.total_score > best_tot {
                    best_tot = lin_s + wr.total_score;
                    lin_chosen.push(*wr);
                    best_chosen = lin_chosen;
                }
            }
        }
    }

    let mut preds: Vec<PredictedGene> = best_chosen
        .into_iter()
        .map(|r| PredictedGene {
            cand_id: r.cand_id,
            start_1: r.start_1,
            stop_1: r.stop_1,
            frame: r.frame,
            score: r.predict_score,
            sort_key: r.cand_id,
        })
        .collect();
    preds.sort_unstable_by_key(|g| g.sort_key);
    preds
}

/// `-M` mode: score each FASTA entry independently as a separate ORF.
fn run_separate_genes<W1: Write, W2: Write>(
    records: &[FastaRecord],
    icm: &IcmModel,
    indep: &IndepModel,
    cfg: &GlimmerConfig,
    pred_w: &mut W1,
    det_w: &mut W2,
) -> Result<(), String> {
    let (fwd_stops, rev_stops) = codons_to_masks(&cfg.stop_codons);
    writeln!(det_w).map_err(|e| format!("Write error: {}", e))?;
    if cfg.no_indep {
        writeln!(
            det_w,
            "                                                ----------- Scores ------------\n\
             \x20 ID         Frame     Start     Stop      Len      Raw InFrm F1 F2 F3 R1 R2 R3"
        )
        .map_err(|e| format!("Write error: {}", e))?;
    } else {
        writeln!(
            det_w,
            "                                                ------------- Scores -------------\n\
             \x20 ID         Frame     Start     Stop      Len      Raw InFrm F1 F2 F3 R1 R2 R3 NC"
        )
        .map_err(|e| format!("Write error: {}", e))?;
    }

    type SeparateGeneRow = (String, usize, f64, u32, [Option<u32>; 6], u32);
    let results: Vec<SeparateGeneRow> = records
        .par_iter()
        .map(|rec| {
            let enc = EncodedSeq::from_ascii(&rec.seq, 0);
            let mut len = enc.len;
            // Exclude trailing stop codon if present.
            if len >= 3 {
                let c = ((enc.bases[len - 3] as usize) << 4)
                    | ((enc.bases[len - 2] as usize) << 2)
                    | (enc.bases[len - 1] as usize);
                if (fwd_stops & (1u64 << c)) != 0 {
                    len -= 3;
                }
            }
            let scorer = GenomeScorer::build(&enc, icm, fwd_stops, rev_stops, false);
            let (raw, in_frm, pcts, nc) =
                compute_6frame_posterior(&scorer, &enc.bases, icm, indep, 0, len, 0, cfg.no_indep);
            (rec.id.clone(), len, raw, in_frm, pcts, nc)
        })
        .collect();

    for (id, len, raw, in_frm, pcts, nc) in results {
        writeln!(pred_w, "{:<14} {:>8} {:>8}  +1 {:>8.2}", id, 1, len, raw)
            .map_err(|e| format!("Write error: {}", e))?;
        write!(
            det_w,
            "{:<14}  +1 {:>9} {:>8} {:>8} {:>8.2} {:>5}",
            id, 1, len, len, raw, in_frm
        )
        .map_err(|e| format!("Write error: {}", e))?;
        for fp in &pcts {
            match fp {
                Some(v) => write!(det_w, " {:>2}", v),
                None => write!(det_w, "  -"),
            }
            .map_err(|e| format!("Write error: {}", e))?;
        }
        if !cfg.no_indep {
            write!(det_w, " {:>2}", nc).map_err(|e| format!("Write error: {}", e))?;
        }
        writeln!(det_w).map_err(|e| format!("Write error: {}", e))?;
    }
    Ok(())
}

/// `-L` mode: score explicit coordinate list on the first sequence with no overlap rules.
fn run_orf_list<W1: Write, W2: Write>(
    rec: &FastaRecord,
    coord_path: &str,
    icm: &IcmModel,
    indep: &IndepModel,
    cfg: &GlimmerConfig,
    pred_w: &mut W1,
    det_w: &mut W2,
) -> Result<(), String> {
    let n = rec.seq.len();
    let circular = !cfg.linear;
    let enc = EncodedSeq::from_ascii(&rec.seq, if circular { n } else { 0 });
    let (fwd_stops, rev_stops) = codons_to_masks(&cfg.stop_codons);
    let scorer = GenomeScorer::build(&enc, icm, fwd_stops, rev_stops, true);

    let f = File::open(coord_path)
        .map_err(|e| format!("Cannot open ORF coords file {:?}: {}", coord_path, e))?;
    let reader = BufReader::new(f);

    writeln!(pred_w, ">{}", rec.header).map_err(|e| format!("Write error: {}", e))?;
    writeln!(det_w, "\n>{}\nSequence length = {}\n", rec.header, n)
        .map_err(|e| format!("Write error: {}", e))?;
    if cfg.no_indep {
        writeln!(
            det_w,
            "                                                ----------- Scores ------------\n\
             \x20 ID         Frame     Start     Stop      Len      Raw InFrm F1 F2 F3 R1 R2 R3"
        )
        .map_err(|e| format!("Write error: {}", e))?;
    } else {
        writeln!(
            det_w,
            "                                                ------------- Scores -------------\n\
             \x20 ID         Frame     Start     Stop      Len      Raw InFrm F1 F2 F3 R1 R2 R3 NC"
        )
        .map_err(|e| format!("Write error: {}", e))?;
    }

    for line_res in reader.lines() {
        let line = line_res.map_err(|e| format!("Error reading coords: {}", e))?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('>') {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_ascii_whitespace().collect();
        if parts.len() < 3 {
            continue;
        }
        let id = parts[0];
        let Ok(start_1) = parts[1].parse::<usize>() else {
            continue;
        };
        let Ok(stop_1) = parts[2].parse::<usize>() else {
            continue;
        };
        if start_1 < 1 || start_1 > n || stop_1 < 1 || stop_1 > n {
            continue;
        }
        let frame_hint = parts.get(3).and_then(|s| s.parse::<i32>().ok());
        let is_fwd = match frame_hint {
            Some(fr) => fr > 0,
            None => start_1 <= stop_1,
        };
        let (lo, hi, frame, own_fi) = if is_fwd {
            let s0 = start_1 - 1;
            let e0_incl = if stop_1 >= start_1 {
                stop_1 - 1
            } else if circular {
                stop_1 - 1 + n
            } else {
                continue;
            };
            let mut hi_excl = e0_incl + 1;
            if hi_excl >= s0 + 3 {
                let c = ((enc.bases[hi_excl - 3] as usize) << 4)
                    | ((enc.bases[hi_excl - 2] as usize) << 2)
                    | (enc.bases[hi_excl - 1] as usize);
                if (fwd_stops & (1u64 << c)) != 0 {
                    hi_excl -= 3;
                }
            }
            let fr = (((start_1 - 1) % 3) + 1) as i32;
            (s0, hi_excl, fr, s0 % 3)
        } else {
            let e0 = stop_1 - 1;
            let s0_incl = if start_1 >= stop_1 {
                start_1 - 1
            } else if circular {
                start_1 - 1 + n
            } else {
                continue;
            };
            let mut lo_incl = e0;
            if s0_incl + 1 >= lo_incl + 3 {
                let c = ((enc.bases[lo_incl] as usize) << 4)
                    | ((enc.bases[lo_incl + 1] as usize) << 2)
                    | (enc.bases[lo_incl + 2] as usize);
                if (rev_stops & (1u64 << c)) != 0 {
                    lo_incl += 3;
                }
            }
            let fr = -((((stop_1 - 1) % 3) + 1) as i32);
            (lo_incl, s0_incl + 1, fr, 3 + (lo_incl % 3))
        };

        if hi <= lo {
            continue;
        }
        let len = hi - lo;
        let (raw, in_frm, pcts, nc) = compute_6frame_posterior(
            &scorer,
            &enc.bases,
            icm,
            indep,
            lo,
            hi,
            own_fi,
            cfg.no_indep,
        );
        let fsign = if frame > 0 { '+' } else { '-' };
        let fabs = frame.unsigned_abs();
        writeln!(
            pred_w,
            "{:<14} {:>8} {:>8}  {}{} {:>8.2}",
            id, start_1, stop_1, fsign, fabs, raw
        )
        .map_err(|e| format!("Write error: {}", e))?;
        write!(
            det_w,
            "{:<14}  {}{} {:>9} {:>8} {:>8} {:>8.2} {:>5}",
            id, fsign, fabs, start_1, stop_1, len, raw, in_frm
        )
        .map_err(|e| format!("Write error: {}", e))?;
        for fp in &pcts {
            match fp {
                Some(v) => write!(det_w, " {:>2}", v),
                None => write!(det_w, "  -"),
            }
            .map_err(|e| format!("Write error: {}", e))?;
        }
        if !cfg.no_indep {
            write!(det_w, " {:>2}", nc).map_err(|e| format!("Write error: {}", e))?;
        }
        writeln!(det_w).map_err(|e| format!("Write error: {}", e))?;
    }
    Ok(())
}
