/// FFT-accelerated alignment.
///
/// Ports the C `Falign()` from Falign.c.
///
/// Uses multi-channel FFT cross-correlation to find anchor points between
/// two sequence groups, selects optimal anchors via DP, then applies full
/// DP alignment within each anchored segment.

use mafft_types::fp::fmadd;
use mafft_fft::{
    alignable_segments, block_align, get_top_candidates,
    multichannel_correlate, soukan_c_compat, soukan_c_compat_single, SegmentParams,
};

use crate::dp::{AlignOp, Alignment, GapModel};
use crate::msalign::msalignmm;
use crate::profile::{
    align_with_anchors_outgap, align_with_anchors_outgap_msalign, pairwise_align11_ex,
    profile_align, Profile,
};

/// `fft.h` `NKOUHO_LONG`. `Falign_udpari_long` asks `getKouho` for this
/// many lags; ordinary `Falign` asks for `NKOUHO` (20).
const NKOUHO_LONG: usize = 500;
/// `Falign.c` `Falign_udpari_long`: at this many segments the upper-level
/// `blockAlign2` is skipped and a monotonic chain of centers is kept.
const UDPARI_ANCHOR_CAP: usize = 5000;

/// Parameters controlling FFT-accelerated alignment.
#[derive(Debug, Clone)]
pub struct FftAlignParams {
    /// Number of candidate lags to evaluate.
    pub num_candidates: usize,
    /// Segment detection parameters.
    pub segment_params: SegmentParams,
    /// Gap model for DP alignment within segments.
    pub gap: GapModel,
    /// Whether to penalize head/tail gaps.
    pub head_gap: bool,
    pub tail_gap: bool,
    /// Number of FFT indicator channels: C's `n20or4or2` (20 for protein
    /// without `fftscore`, 1 for DNA — only `a` is correlated). Ignored when
    /// `property_channels` is `Some(_)`.
    pub num_channels: usize,
    /// Per-internal-index polarity and volume values. When `Some`, the FFT
    /// uses 2-channel polarity+volume convolution mirroring C's `seq_vec_2`
    /// path (`Falign.c:342-348`, taken when `fftscore && scoremtx != -1`).
    /// When `None`, falls back to `num_channels`-indicator channels via
    /// `seq_vec_3`. C uses property channels for all protein scoring
    /// matrices (BLOSUM/JTT/TM); DNA always uses indicator channels.
    pub property_channels: Option<(Vec<f64>, Vec<f64>)>,
    /// C's `totaleff` (`alignableReagion`, `fftFunctions.c:244`): the
    /// per-site anchor scores are divided by `Σ_i Σ_j eff1[i] * eff2[j]`.
    /// The group weights are normalised, so this is 1.0 up to rounding;
    /// compute it with [`fft_total_eff`] to reproduce C's rounding.
    pub total_eff: f64,
    /// `Falign_udpari_long` (`Falign.c:2583`), the aligner `disttbfast`
    /// calls after `alg` switches to `'M'` (`disttbfast.c:2865`). Uses
    /// [`NKOUHO_LONG`] lags, does not stop at the first lag with no
    /// alignable segment, skips `blockAlign2` at 5000 segments, and
    /// runs `MSalignmm` inside each segment.
    pub udpari_long: bool,
    /// The aligned rows and normalised weights of both groups. On
    /// nucleotides `Falign_udpari_long` correlates `seq_vec_4`
    /// (`Falign.c:83-99`, `:2785`) instead of the `a` indicator:
    /// `a`/`t` add/subtract the weight on the real part and `g`/`c` on the
    /// imaginary part, sequence by sequence. That sum depends on the
    /// sequence order, so it is built from the rows, not the profile.
    /// Required when `udpari_long` is set and `property_channels` is `None`.
    pub nuc_rows: Option<NucRows>,
    /// C's `n_disFFT` (`constants.c:1435-1442`): the matrix
    /// `alignableReagion` (`fftFunctions.c:285`) scores columns with when
    /// it looks for alignable segments. Unlike `n_dis_consweight_multi`,
    /// which the segment DPs use, only the scored block is filled (the
    /// 10x10 `a/g/c/t/u` block for nucleotides, 20x20 for protein), so
    /// IUPAC ambiguity codes and `n` add nothing to a site score even
    /// though they do score in the DP. `None` scores sites with the DP
    /// matrix.
    pub site_matrix: Option<Vec<Vec<f64>>>,
}

/// Rows and weights of the two groups for [`FftAlignParams::nuc_rows`].
#[derive(Debug, Clone)]
pub struct NucRows {
    pub rows1: Vec<Vec<u8>>,
    pub eff1: Vec<f64>,
    pub rows2: Vec<Vec<u8>>,
    pub eff2: Vec<f64>,
}

impl FftAlignParams {
    pub fn protein() -> Self {
        Self {
            num_candidates: 20,
            segment_params: SegmentParams::protein(),
            gap: GapModel::default(),
            head_gap: true,
            tail_gap: true,
            num_channels: 20,
            property_channels: None,
            total_eff: 1.0,
            udpari_long: false,
            nuc_rows: None,
            site_matrix: None,
        }
    }

    pub fn dna() -> Self {
        let dna_gap = mafft_scoring::default_dna_gap_params();
        Self {
            num_candidates: 20,
            segment_params: SegmentParams::dna(),
            // `GapModel::default()` is PROTEIN-shaped (C scales gap penalties
            // per alphabet, `constants.c:316` vs `:672`); a DNA constructor
            // must not inherit it.
            gap: GapModel::new(dna_gap.penalty as f64, dna_gap.penalty_ex as f64),
            head_gap: true,
            tail_gap: true,
            // `n20or4or2 = 1` for nucleotides (`Falign.c:923`).
            num_channels: 1,
            property_channels: None,
            total_eff: 1.0,
            udpari_long: false,
            nuc_rows: None,
            site_matrix: None,
        }
    }
}

/// An anchor point between two profiles.
#[derive(Debug, Clone)]
pub struct Anchor {
    pub pos1: usize,
    pub pos2: usize,
}

/// Find FFT-based anchor points between two profiles.
///
/// Performs the FFT correlation, segment detection, and anchor selection
/// steps of Falign, returning the anchors without running the DP.
/// Returns `None` if no good anchors are found.
pub fn find_fft_anchors(
    prof1: &Profile,
    prof2: &Profile,
    matrix: &[Vec<f64>],
    params: &FftAlignParams,
) -> Option<Vec<(usize, usize)>> {
    let n = prof1.length;
    let m = prof2.length;

    if n == 0 || m == 0 {
        return None;
    }
    // `alignable_segments` walks `1..len - win` and emits only when `length > win`,
    // which is impossible unless `len >= 2 * win + 2`.
    if n.min(m) <= 2 * params.segment_params.window_size + 1 {
        return None;
    }

    let fft_size = fft_length(n, m);
    let use_vec2 = matches!(std::env::var("FASTBIO_MAFFT_FFT_VEC2").as_deref(), Ok("1"));
    let udpari_nuc = if params.udpari_long && params.property_channels.is_none() {
        Some(params.nuc_rows.as_ref().expect("Falign_udpari_long on nucleotides needs nuc_rows"))
    } else {
        None
    };
    let soukan = if let Some(rows) = udpari_nuc {
        // `Falign_udpari_long`, `scoremtx == -1`: one complex `seq_vec_4`
        // channel per group (`Falign.c:2785`, `:2825`).
        let mut a = seq_vec_4(&rows.rows1, &rows.eff1, fft_size);
        let mut b = seq_vec_4(&rows.rows2, &rows.eff2, fft_size);
        soukan_c_compat_single(&mut a, &mut b)
    } else if let Some((polarity, volume)) = &params.property_channels {
        if use_vec2 {
            let channels_a = profile_to_property_channels(prof1, polarity, volume, fft_size);
            let channels_b = profile_to_property_channels(prof2, polarity, volume, fft_size);
            let raw_corr = multichannel_correlate(&channels_a, &channels_b);
            let nlen = fft_size;
            let nlen2 = nlen / 2;
            let mut soukan = vec![0.0f64; nlen];
            for idx in 0..nlen {
                let lag = idx as i32 - nlen2 as i32;
                let src = lag.rem_euclid(nlen as i32) as usize;
                soukan[idx] = raw_corr[src];
            }
            soukan
        } else {
            // Mirrors C's `Falign.c:1120 seq_vec_5`: 1 complex channel with
            // real = polarity, imag = volume (3 FFTs instead of 5, zero clones).
            let mut a = profile_to_seq_vec5(prof1, polarity, volume, fft_size);
            let mut b = profile_to_seq_vec5(prof2, polarity, volume, fft_size);
            soukan_c_compat_single(&mut a, &mut b)
        }
    } else if params.num_channels == 1 {
        let mut a = profile_to_channel0(prof1, fft_size);
        let mut b = profile_to_channel0(prof2, fft_size);
        soukan_c_compat_single(&mut a, &mut b)
    } else {
        let channels_a = profile_to_channels(prof1, params.num_channels, fft_size);
        let channels_b = profile_to_channels(prof2, params.num_channels, fft_size);
        soukan_c_compat(&channels_a, &channels_b)
    };

    // `Falign_udpari_long` passes `NKOUHO_LONG` (`Falign.c:2942`).
    let n_cand = if params.udpari_long { NKOUHO_LONG } else { params.num_candidates };
    let candidates = get_top_candidates(&soukan, n_cand);
    // `alignableReagion` scores with `n_disFFT`, the DPs below with
    // `n_dis_consweight_multi` (see `FftAlignParams::site_matrix`).
    let site_matrix: &[Vec<f64>] = params.site_matrix.as_deref().unwrap_or(matrix);

    // Mirrors C's `Falign` (`Falign.c:1307-1372`): accumulate segments from
    // candidate lags into a single flat list (sorted by score), then
    // independently sort centers in each seq dimension and run
    // `blockAlign2` over a sparse cross-score matrix. The DP picks the
    // best non-conflicting subset of anchors across all candidate lags.
    //
    // C's loop bounds: `if (lag <= -len1 || lag >= len2) continue;`
    // (`Falign.c:1310`) and break on first empty `tmpint == 0`
    // (`Falign.c:1330`). `Falign_udpari_long` leaves that break commented
    // out (`Falign.c:2999`) and walks every candidate.
    // Pre-extract sparse non-zero profile columns once across all candidate lags.
    let nalpha = prof1.nalphabets.min(prof2.nalphabets).min(site_matrix.len());
    let (sp1_off, sp1_ent) = build_sparse_site_profile(&prof1.freqs, n, nalpha);
    let (sp2_off, sp2_ent) = build_sparse_site_profile(&prof2.freqs, m, nalpha);

    struct PairSeg { center1: usize, center2: usize, score: f64 }
    let mut all: Vec<PairSeg> = Vec::new();
    if params.udpari_long && candidates.len() >= 16 && crate::parallel_enabled() {
        use rayon::prelude::*;
        let per_cand: Vec<Vec<PairSeg>> = candidates
            .par_iter()
            .map(|cand| {
                let lag = cand.lag;
                if lag <= -(n as i32) || lag >= m as i32 {
                    return Vec::new();
                }
                let shifted_scores = shift_and_score_sparse(
                    n, m, &sp1_off, &sp1_ent, &sp2_off, &sp2_ent, site_matrix, lag, params.total_eff,
                );
                let segments = alignable_segments(&shifted_scores, &params.segment_params);
                let mut out = Vec::with_capacity(segments.len());
                for seg in segments {
                    let (c1, c2_signed): (usize, i32) = if lag >= 0 {
                        (seg.center, seg.center as i32 + lag)
                    } else {
                        ((seg.center as i32 - lag) as usize, seg.center as i32)
                    };
                    if c1 >= n || c2_signed < 0 || (c2_signed as usize) >= m { continue; }
                    out.push(PairSeg { center1: c1, center2: c2_signed as usize, score: seg.score });
                }
                out
            })
            .collect();
        for chunk in per_cand {
            all.extend(chunk);
        }
    } else {
        for cand in &candidates {
            let lag = cand.lag;
            if lag <= -(n as i32) || lag >= m as i32 { continue; }
            let shifted_scores = shift_and_score_sparse(
                n, m, &sp1_off, &sp1_ent, &sp2_off, &sp2_ent, site_matrix, lag, params.total_eff,
            );
            let segments = alignable_segments(&shifted_scores, &params.segment_params);
            if segments.is_empty() {
                if params.udpari_long {
                    continue;
                }
                break; // C Falign: `if(tmpint == 0) break;`
            }
            for seg in segments {
                let (c1, c2_signed): (usize, i32) = if lag >= 0 {
                    (seg.center, seg.center as i32 + lag)
                } else {
                    ((seg.center as i32 - lag) as usize, seg.center as i32)
                };
                if c1 >= n || c2_signed < 0 || (c2_signed as usize) >= m { continue; }
                all.push(PairSeg { center1: c1, center2: c2_signed as usize, score: seg.score });
            }
        }
    }

    if all.is_empty() { return None; }

    if params.udpari_long && all.len() >= UDPARI_ANCHOR_CAP {
        // `Falign.c:3164-3202`, over the centers in `mymergesort` order
        // (`Falign.c:154-189`: a stable merge sort on `center` alone;
        // `segcmp` is only used by the disabled `qsort` branch).
        let mut order: Vec<usize> = (0..all.len()).collect();
        order.sort_by(|&a, &b| all[a].center1.cmp(&all[b].center1));
        // cuts[0] is the origin C writes into `cut1[0]`/`cut2[0]`.
        // Later entries are the kept centers (`cut1[count0]`).
        let mut cuts: Vec<(usize, usize)> = vec![(0, 0)];
        for (i, &idx) in order.iter().enumerate() {
            let seg = &all[idx];
            let (c1, c2) = (seg.center1, seg.center2);
            let (p1, p2) = *cuts.last().unwrap();
            if c1 > p1 && c2 > p2 {
                cuts.push((c1, c2));
            } else if i > 0 && seg.score > all[order[i - 1]].score && cuts.len() >= 2 {
                let (q1, q2) = cuts[cuts.len() - 2];
                if c1 > q1 && c2 > q2 {
                    *cuts.last_mut().unwrap() = (c1, c2);
                }
            }
        }
        let anchors: Vec<(usize, usize)> = cuts.into_iter().skip(1)
            .filter(|&(a, b)| a < n && b < m)
            .collect();
        return if anchors.is_empty() { None } else { Some(anchors) };
    }

    let nseg = all.len();
    let mut sort1: Vec<usize> = (0..nseg).collect();
    sort1.sort_by(|&a, &b| all[a].center1.cmp(&all[b].center1));
    let mut sort2: Vec<usize> = (0..nseg).collect();
    sort2.sort_by(|&a, &b| all[a].center2.cmp(&all[b].center2));

    let mut rank1 = vec![0usize; nseg];
    let mut rank2 = vec![0usize; nseg];
    for (r, &i) in sort1.iter().enumerate() { rank1[i] = r; }
    for (r, &i) in sort2.iter().enumerate() { rank2[i] = r; }

    let size = nseg + 2;
    let mut crossscore = vec![vec![0.0f64; size]; size];
    for i in 0..nseg {
        crossscore[rank1[i] + 1][rank2[i] + 1] = all[i].score;
    }
    crossscore[0][0] = 1e7;
    crossscore[size - 1][size - 1] = 1e7;

    let (sel_i, sel_j) = block_align(&crossscore, params.gap.open);

    let mut anchors: Vec<(usize, usize)> = Vec::new();
    for (&si, &sj) in sel_i.iter().zip(sel_j.iter()) {
        if si == 0 || si == size - 1 { continue; }
        if sj == 0 || sj == size - 1 { continue; }
        let r1 = si - 1;
        let r2 = sj - 1;
        if r1 >= nseg || r2 >= nseg { continue; }
        let seg_idx = sort1[r1];
        if rank2[seg_idx] != r2 { continue; }
        let seg = &all[seg_idx];
        if seg.center1 < n && seg.center2 < m {
            anchors.push((seg.center1, seg.center2));
        }
    }

    if anchors.is_empty() {
        None
    } else {
        Some(anchors)
    }
}

/// Perform FFT-accelerated profile alignment.
///
/// 1. Converts profiles to per-residue-type complex vectors.
/// 2. Uses multi-channel FFT cross-correlation to find the best lags.
/// 3. Detects alignable segments at each candidate lag.
/// 4. Selects optimal non-overlapping anchor pairs via DP (block_align).
/// 5. Runs full DP alignment within each segment.
///
/// Falls back to direct profile DP if no good anchors are found.
pub fn fft_profile_align(
    prof1: &Profile,
    prof2: &Profile,
    matrix: &[Vec<f64>],
    params: &FftAlignParams,
) -> Alignment {
    if prof1.length == 0 || prof2.length == 0 {
        return Alignment::against_gaps(prof1.length, prof2.length);
    }

    match find_fft_anchors(prof1, prof2, matrix, params) {
        Some(anchors) => {
            // The fft path's `head_gap`/`tail_gap` are conventionally
            // both equal to the outer C `outgap` (Falign passes a single
            // value into its first/last segment). Pass `head_gap` as the
            // canonical outgap here — for our progressive merges
            // `head_gap == tail_gap` (both controlled by
            // `penalize_term_gaps` in `progressive::merge_step_cached`).
            // `Falign_udpari_long` aligns every segment with `MSalignmm`
            // (`Falign.c:3348-3354`), including a 1-vs-1 segment that
            // ordinary `Falign` would send to `G__align11`.
            if params.udpari_long {
                align_with_anchors_outgap_msalign(
                    prof1, prof2, matrix, &params.gap, &anchors, params.head_gap,
                )
            } else {
                align_with_anchors_outgap(
                    prof1, prof2, matrix, &params.gap, &anchors, params.head_gap,
                )
            }
        }
        None => {
            if params.udpari_long {
                msalignmm(prof1, prof2, matrix, &params.gap, params.head_gap, params.tail_gap)
            } else {
                profile_align(prof1, prof2, matrix, &params.gap, params.head_gap, params.tail_gap)
            }
        }
    }
}

/// Borrowed-reference variant of [`fft_profile_align`] avoiding per-step
/// cloning of `site_matrix` and `property_channels` across progressive merges.
#[allow(clippy::too_many_arguments)]
pub fn fft_profile_align_ref(
    prof1: &Profile,
    prof2: &Profile,
    matrix: &[Vec<f64>],
    site_matrix: &[Vec<f64>],
    property_channels: Option<(&[f64], &[f64])>,
    segment_params: &SegmentParams,
    gap: &GapModel,
    head_gap: bool,
    tail_gap: bool,
    total_eff: f64,
    udpari_long: bool,
    nuc_rows: Option<&NucRows>,
) -> Alignment {
    let n = prof1.length;
    let m = prof2.length;
    if n == 0 || m == 0 {
        return Alignment::against_gaps(n, m);
    }

    let anchors = find_fft_anchors_ref(
        prof1, prof2, site_matrix, property_channels, segment_params, gap,
        total_eff, udpari_long, nuc_rows,
    );
    match anchors {
        Some(anchors) => {
            if udpari_long {
                align_with_anchors_outgap_msalign(prof1, prof2, matrix, gap, &anchors, head_gap)
            } else {
                align_with_anchors_outgap(prof1, prof2, matrix, gap, &anchors, head_gap)
            }
        }
        None => {
            if udpari_long {
                msalignmm(prof1, prof2, matrix, gap, head_gap, tail_gap)
            } else {
                profile_align(prof1, prof2, matrix, gap, head_gap, tail_gap)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn find_fft_anchors_ref(
    prof1: &Profile,
    prof2: &Profile,
    site_matrix: &[Vec<f64>],
    property_channels: Option<(&[f64], &[f64])>,
    segment_params: &SegmentParams,
    gap: &GapModel,
    total_eff: f64,
    udpari_long: bool,
    nuc_rows: Option<&NucRows>,
) -> Option<Vec<(usize, usize)>> {
    let n = prof1.length;
    let m = prof2.length;
    if n == 0 || m == 0 || n.min(m) <= 2 * segment_params.window_size + 1 {
        return None;
    }

    let fft_size = fft_length(n, m);
    let use_vec2 = matches!(std::env::var("FASTBIO_MAFFT_FFT_VEC2").as_deref(), Ok("1"));
    let soukan = if udpari_long && property_channels.is_none() {
        let rows = nuc_rows.expect("Falign_udpari_long on nucleotides needs nuc_rows");
        let mut a = seq_vec_4(&rows.rows1, &rows.eff1, fft_size);
        let mut b = seq_vec_4(&rows.rows2, &rows.eff2, fft_size);
        soukan_c_compat_single(&mut a, &mut b)
    } else if let Some((polarity, volume)) = property_channels {
        if use_vec2 {
            let channels_a = profile_to_property_channels(prof1, polarity, volume, fft_size);
            let channels_b = profile_to_property_channels(prof2, polarity, volume, fft_size);
            let raw_corr = multichannel_correlate(&channels_a, &channels_b);
            let nlen = fft_size;
            let nlen2 = nlen / 2;
            let mut soukan = vec![0.0f64; nlen];
            for idx in 0..nlen {
                let lag = idx as i32 - nlen2 as i32;
                let src = lag.rem_euclid(nlen as i32) as usize;
                soukan[idx] = raw_corr[src];
            }
            soukan
        } else {
            let mut a = profile_to_seq_vec5(prof1, polarity, volume, fft_size);
            let mut b = profile_to_seq_vec5(prof2, polarity, volume, fft_size);
            soukan_c_compat_single(&mut a, &mut b)
        }
    } else {
        let mut a = profile_to_channel0(prof1, fft_size);
        let mut b = profile_to_channel0(prof2, fft_size);
        soukan_c_compat_single(&mut a, &mut b)
    };

    let n_cand = if udpari_long { NKOUHO_LONG } else { 20 };
    let candidates = get_top_candidates(&soukan, n_cand);

    let nalpha = prof1.nalphabets.min(prof2.nalphabets).min(site_matrix.len());
    let (sp1_off, sp1_ent) = build_sparse_site_profile(&prof1.freqs, n, nalpha);
    let (sp2_off, sp2_ent) = build_sparse_site_profile(&prof2.freqs, m, nalpha);

    struct PairSeg { center1: usize, center2: usize, score: f64 }
    let mut all: Vec<PairSeg> = Vec::new();
    if udpari_long && candidates.len() >= 16 && crate::parallel_enabled() {
        use rayon::prelude::*;
        let per_cand: Vec<Vec<PairSeg>> = candidates
            .par_iter()
            .map(|cand| {
                let lag = cand.lag;
                if lag <= -(n as i32) || lag >= m as i32 {
                    return Vec::new();
                }
                let shifted_scores = shift_and_score_sparse(
                    n, m, &sp1_off, &sp1_ent, &sp2_off, &sp2_ent, site_matrix, lag, total_eff,
                );
                let segments = alignable_segments(&shifted_scores, segment_params);
                let mut out = Vec::with_capacity(segments.len());
                for seg in segments {
                    let (c1, c2_signed): (usize, i32) = if lag >= 0 {
                        (seg.center, seg.center as i32 + lag)
                    } else {
                        ((seg.center as i32 - lag) as usize, seg.center as i32)
                    };
                    if c1 >= n || c2_signed < 0 || (c2_signed as usize) >= m { continue; }
                    out.push(PairSeg { center1: c1, center2: c2_signed as usize, score: seg.score });
                }
                out
            })
            .collect();
        for chunk in per_cand {
            all.extend(chunk);
        }
    } else {
        for cand in &candidates {
            let lag = cand.lag;
            if lag <= -(n as i32) || lag >= m as i32 { continue; }
            let shifted_scores = shift_and_score_sparse(
                n, m, &sp1_off, &sp1_ent, &sp2_off, &sp2_ent, site_matrix, lag, total_eff,
            );
            let segments = alignable_segments(&shifted_scores, segment_params);
            if segments.is_empty() {
                if udpari_long {
                    continue;
                }
                break;
            }
            for seg in segments {
                let (c1, c2_signed): (usize, i32) = if lag >= 0 {
                    (seg.center, seg.center as i32 + lag)
                } else {
                    ((seg.center as i32 - lag) as usize, seg.center as i32)
                };
                if c1 >= n || c2_signed < 0 || (c2_signed as usize) >= m { continue; }
                all.push(PairSeg { center1: c1, center2: c2_signed as usize, score: seg.score });
            }
        }
    }

    if all.is_empty() { return None; }

    if udpari_long && all.len() >= UDPARI_ANCHOR_CAP {
        let mut order: Vec<usize> = (0..all.len()).collect();
        order.sort_by(|&a, &b| all[a].center1.cmp(&all[b].center1));
        let mut cuts: Vec<(usize, usize)> = vec![(0, 0)];
        for (i, &idx) in order.iter().enumerate() {
            let seg = &all[idx];
            let (c1, c2) = (seg.center1, seg.center2);
            let (p1, p2) = *cuts.last().unwrap();
            if c1 > p1 && c2 > p2 {
                cuts.push((c1, c2));
            } else if i > 0 && seg.score > all[order[i - 1]].score && cuts.len() >= 2 {
                let (q1, q2) = cuts[cuts.len() - 2];
                if c1 > q1 && c2 > q2 {
                    *cuts.last_mut().unwrap() = (c1, c2);
                }
            }
        }
        let anchors: Vec<(usize, usize)> = cuts.into_iter().skip(1)
            .filter(|&(a, b)| a < n && b < m)
            .collect();
        return if anchors.is_empty() { None } else { Some(anchors) };
    }

    let nseg = all.len();
    let mut sort1: Vec<usize> = (0..nseg).collect();
    sort1.sort_by(|&a, &b| all[a].center1.cmp(&all[b].center1));
    let mut sort2: Vec<usize> = (0..nseg).collect();
    sort2.sort_by(|&a, &b| all[a].center2.cmp(&all[b].center2));
    let mut rank1 = vec![0usize; nseg];
    let mut rank2 = vec![0usize; nseg];
    for (r, &i) in sort1.iter().enumerate() { rank1[i] = r; }
    for (r, &i) in sort2.iter().enumerate() { rank2[i] = r; }

    let size = nseg + 2;
    let mut crossscore = vec![vec![0.0f64; size]; size];
    for i in 0..nseg {
        crossscore[rank1[i] + 1][rank2[i] + 1] = all[i].score;
    }
    crossscore[0][0] = 1e7;
    crossscore[size - 1][size - 1] = 1e7;

    let (sel_i, sel_j) = block_align(&crossscore, gap.open);
    let mut anchors: Vec<(usize, usize)> = Vec::new();
    for (&si, &sj) in sel_i.iter().zip(sel_j.iter()) {
        if si == 0 || si == size - 1 || sj == 0 || sj == size - 1 { continue; }
        let r1 = si - 1;
        let r2 = sj - 1;
        if r1 >= nseg || r2 >= nseg { continue; }
        let seg_idx = sort1[r1];
        if rank2[seg_idx] != r2 { continue; }
        let seg = &all[seg_idx];
        if seg.center1 < n && seg.center2 < m {
            anchors.push((seg.center1, seg.center2));
        }
    }
    if anchors.is_empty() { None } else { Some(anchors) }
}

/// Exact 1-vs-1 FFT-accelerated pairwise alignment mirroring `Falign.c:1690`
/// (`clus1 == 1 && clus2 == 1` -> `G__align11` per segment), completely
/// avoiding `Profile::from_aligned`, `DenseCpmx2`, and `sub_profile` cloning.
#[allow(clippy::too_many_arguments)]
pub fn fft_pairwise_align11(
    seq1: &[u8],
    seq2: &[u8],
    matrix: &[Vec<f64>],
    site_matrix: &[Vec<f64>],
    amino_map: &[u8; 256],
    nalpha: usize,
    property_channels: Option<(&[f64], &[f64])>,
    segment_params: &SegmentParams,
    gap: &GapModel,
    head_gap: bool,
    tail_gap: bool,
) -> Alignment {
    let n = seq1.len();
    let m = seq2.len();
    if n == 0 || m == 0 {
        return Alignment::against_gaps(n, m);
    }

    let run_seg = |s1: &[u8], s2: &[u8], hg: bool, tg: bool| -> Alignment {
        pairwise_align11_ex(s1, s2, matrix, amino_map, gap.open, gap.extend, hg, tg)
    };

    if n.min(m) <= 2 * segment_params.window_size + 1 {
        return run_seg(seq1, seq2, head_gap, tail_gap);
    }

    let fft_size = fft_length(n, m);
    let mut a = vec![num_complex::Complex64::new(0.0, 0.0); fft_size];
    let mut b = vec![num_complex::Complex64::new(0.0, 0.0); fft_size];
    if let Some((polarity, volume)) = property_channels {
        let plen = polarity.len().min(volume.len());
        for (pos, &ch) in seq1.iter().enumerate() {
            let idx = amino_map[ch as usize] as usize;
            if idx < plen {
                a[pos] = num_complex::Complex64::new(polarity[idx], volume[idx]);
            }
        }
        for (pos, &ch) in seq2.iter().enumerate() {
            let idx = amino_map[ch as usize] as usize;
            if idx < plen {
                b[pos] = num_complex::Complex64::new(polarity[idx], volume[idx]);
            }
        }
    } else {
        for (pos, &ch) in seq1.iter().enumerate() {
            if amino_map[ch as usize] == 0 {
                a[pos].re = 1.0;
            }
        }
        for (pos, &ch) in seq2.iter().enumerate() {
            if amino_map[ch as usize] == 0 {
                b[pos].re = 1.0;
            }
        }
    }

    let soukan = soukan_c_compat_single(&mut a, &mut b);
    let candidates = get_top_candidates(&soukan, 20);
    let sm_len = nalpha.min(site_matrix.len());

    // Pre-map seq1/seq2 bytes to alphabet indices once for fast lag scoring
    let idx1: Vec<u8> = seq1.iter().map(|&c| amino_map[c as usize]).collect();
    let idx2: Vec<u8> = seq2.iter().map(|&c| amino_map[c as usize]).collect();

    struct PairSeg { center1: usize, center2: usize, score: f64 }
    let mut all: Vec<PairSeg> = Vec::new();
    let mut shifted_scores = Vec::with_capacity(n.min(m));
    for cand in &candidates {
        let lag = cand.lag;
        if lag <= -(n as i32) || lag >= m as i32 { continue; }
        let (off1, off2, valid_len) = if lag >= 0 {
            let l = lag as usize;
            (0usize, l, n.min(m - l))
        } else {
            let l = (-lag) as usize;
            (l, 0usize, (n - l).min(m))
        };
        shifted_scores.clear();
        for pos in 0..valid_len {
            let k = idx1[off1 + pos] as usize;
            let l = idx2[off2 + pos] as usize;
            let s = if k < sm_len && l < site_matrix[k].len() {
                site_matrix[k][l]
            } else {
                0.0
            };
            shifted_scores.push(s);
        }
        let segments = alignable_segments(&shifted_scores, segment_params);
        if segments.is_empty() {
            break;
        }
        for seg in segments {
            let (c1, c2_signed): (usize, i32) = if lag >= 0 {
                (seg.center, seg.center as i32 + lag)
            } else {
                ((seg.center as i32 - lag) as usize, seg.center as i32)
            };
            if c1 >= n || c2_signed < 0 || (c2_signed as usize) >= m { continue; }
            all.push(PairSeg { center1: c1, center2: c2_signed as usize, score: seg.score });
        }
    }

    if all.is_empty() {
        return run_seg(seq1, seq2, head_gap, tail_gap);
    }

    let nseg = all.len();
    let mut sort1: Vec<usize> = (0..nseg).collect();
    sort1.sort_by(|&x, &y| all[x].center1.cmp(&all[y].center1));
    let mut sort2: Vec<usize> = (0..nseg).collect();
    sort2.sort_by(|&x, &y| all[x].center2.cmp(&all[y].center2));
    let mut rank1 = vec![0usize; nseg];
    let mut rank2 = vec![0usize; nseg];
    for (r, &i) in sort1.iter().enumerate() { rank1[i] = r; }
    for (r, &i) in sort2.iter().enumerate() { rank2[i] = r; }

    let size = nseg + 2;
    let mut crossscore = vec![vec![0.0f64; size]; size];
    for i in 0..nseg {
        crossscore[rank1[i] + 1][rank2[i] + 1] = all[i].score;
    }
    crossscore[0][0] = 1e7;
    crossscore[size - 1][size - 1] = 1e7;

    let (sel_i, sel_j) = block_align(&crossscore, gap.open);
    let mut cut1: Vec<usize> = Vec::with_capacity(sel_i.len() + 2);
    let mut cut2: Vec<usize> = Vec::with_capacity(sel_i.len() + 2);
    cut1.push(0);
    cut2.push(0);
    for (&si, &sj) in sel_i.iter().zip(sel_j.iter()) {
        if si == 0 || si == size - 1 || sj == 0 || sj == size - 1 { continue; }
        let r1 = si - 1;
        let r2 = sj - 1;
        if r1 >= nseg || r2 >= nseg { continue; }
        let seg_idx = sort1[r1];
        if rank2[seg_idx] != r2 { continue; }
        let seg = &all[seg_idx];
        let (a1, a2) = (seg.center1, seg.center2);
        if a1 >= n || a2 >= m { continue; }
        let prev1 = *cut1.last().unwrap();
        let prev2 = *cut2.last().unwrap();
        if a1 < prev1 || a2 < prev2 || (a1 == prev1 && a2 == prev2) { continue; }
        cut1.push(a1);
        cut2.push(a2);
    }
    cut1.push(n);
    cut2.push(m);
    let count = cut1.len();
    if count == 2 {
        return run_seg(seq1, seq2, head_gap, tail_gap);
    }

    let mut all_ops: Vec<AlignOp> = Vec::with_capacity(n + m);
    let mut total_score = 0.0;
    for i in 0..count - 1 {
        let (p1, q1) = (cut1[i], cut1[i + 1]);
        let (p2, q2) = (cut2[i], cut2[i + 1]);
        let hg = if i == 0 { head_gap } else { true };
        let tg = if i == count - 2 { tail_gap } else { true };
        if q1 > p1 || q2 > p2 {
            let seg_aln = run_seg(&seq1[p1..q1], &seq2[p2..q2], hg, tg);
            total_score += seg_aln.score;
            all_ops.extend(seg_aln.operations);
        }
    }

    Alignment {
        seq1: Vec::new(),
        seq2: Vec::new(),
        score: total_score,
        operations: all_ops,
    }
}

/// Convert profile frequencies to a single channel-0 complex vector (`a` for DNA).
fn profile_to_channel0(prof: &Profile, fft_size: usize) -> Vec<num_complex::Complex64> {
    let mut v = vec![num_complex::Complex64::new(0.0, 0.0); fft_size];
    if prof.nalphabets > 0 {
        for pos in 0..prof.length.min(fft_size) {
            v[pos].re = prof.freqs[pos][0];
        }
    }
    v
}

/// Convert profile frequencies to C `seq_vec_5` 1-channel complex `(polarity, volume)`.
fn profile_to_seq_vec5(
    prof: &Profile,
    polarity: &[f64],
    volume: &[f64],
    fft_size: usize,
) -> Vec<num_complex::Complex64> {
    use num_complex::Complex64;
    let mut v = vec![Complex64::new(0.0, 0.0); fft_size];
    let nalpha = prof.nalphabets.min(polarity.len()).min(volume.len());
    for pos in 0..prof.length.min(fft_size) {
        let mut p_val = 0.0f64;
        let mut v_val = 0.0f64;
        for a in 0..nalpha {
            let f = prof.freqs[pos][a];
            if f != 0.0 {
                p_val = fmadd(f, polarity[a], p_val);
                v_val = fmadd(f, volume[a], v_val);
            }
        }
        v[pos] = Complex64::new(p_val, v_val);
    }
    v
}

/// Convert profile frequencies to per-channel complex vectors for FFT.
fn profile_to_channels(
    prof: &Profile,
    num_channels: usize,
    fft_size: usize,
) -> Vec<Vec<num_complex::Complex64>> {
    let mut channels =
        vec![vec![num_complex::Complex64::new(0.0, 0.0); fft_size]; num_channels];
    for pos in 0..prof.length.min(fft_size) {
        for ch in 0..num_channels.min(prof.nalphabets) {
            channels[ch][pos] = num_complex::Complex64::new(prof.freqs[pos][ch], 0.0);
        }
    }
    channels
}

/// Convert profile frequencies to 2-channel polarity+volume FFT inputs.
///
/// Mirrors C's `seq_vec_2` (`Falign.c:43-54`) but in profile space: for
/// each position `p`, channel 0 = `Σ_a freqs[p][a] · polarity[a]`, channel
/// 1 = `Σ_a freqs[p][a] · volume[a]`. Imaginary part is zero (C only sets
/// `result->R`).
///
/// `polarity[a]` and `volume[a]` are indexed by INTERNAL alphabet index
/// (0..nscored), already mapped from C's character-indexed `polarity[256]`
/// / `volume[256]` arrays via the scoring context's amino-map.
fn profile_to_property_channels(
    prof: &Profile,
    polarity: &[f64],
    volume: &[f64],
    fft_size: usize,
) -> Vec<Vec<num_complex::Complex64>> {
    use num_complex::Complex64;
    let mut channels = vec![vec![Complex64::new(0.0, 0.0); fft_size]; 2];
    let nalpha = prof.nalphabets.min(polarity.len()).min(volume.len());
    for pos in 0..prof.length.min(fft_size) {
        let mut p_val = 0.0f64;
        let mut v_val = 0.0f64;
        for a in 0..nalpha {
            let f = prof.freqs[pos][a];
            if f != 0.0 {
                // `fmadd` mirrors the reference build's contraction of `a + b*c`
                // (`Falign.c:seq_vec_2`): arm64 clang fuses, baseline x86-64
                // gcc does not (see `mafft_types::fp`).
                p_val = fmadd(f, polarity[a], p_val);
                v_val = fmadd(f, volume[a], v_val);
            }
        }
        channels[0][pos].re = p_val;
        channels[1][pos].re = v_val;
    }
    channels
}

/// Compute per-position match scores between two profiles at a given lag.
///
/// Mirrors C's `zurasu2` + `alignableReagion` per-position scoring. The
/// scoring frame is the LATER-starting sequence: for `lag >= 0` we pair
/// `(prof1[i], prof2[i + lag])`; for `lag < 0` we pair
/// `(prof1[i - lag], prof2[i])`. Either way `prof2_idx - prof1_idx = lag`.
///
/// The result length matches C's `MIN(strlen(aseq1[0]), strlen(aseq2[0]))`
/// after `zurasu2` advances the pointer of the earlier-starting sequence:
///   `lag >= 0`: `min(prof1.length, prof2.length - lag)`
///   `lag <  0`: `min(prof1.length + lag, prof2.length)`
/// scores beyond that range are absent — segment detection sees only valid
/// overlap, not zero-padding.
fn build_sparse_site_profile(
    freqs: &[Vec<f64>],
    len: usize,
    nalpha: usize,
) -> (Vec<usize>, Vec<(usize, f64)>) {
    // C `alignableReagion` (`fftFunctions.c:265`) builds `hat1`/`hat2` by
    // scanning `for (j = 25; j >= 0; j--)`, so site sums accumulate in
    // descending alphabet-index order.
    let lim = nalpha.min(26);
    let mut off = Vec::with_capacity(len + 1);
    let mut ent = Vec::with_capacity(len * 2);
    for col in &freqs[..len] {
        off.push(ent.len());
        for k in (0..lim).rev() {
            let v = col[k];
            if v != 0.0 {
                ent.push((k, v));
            }
        }
    }
    off.push(ent.len());
    (off, ent)
}

#[allow(clippy::too_many_arguments)]
fn shift_and_score_sparse(
    n: usize,
    m: usize,
    sp1_off: &[usize],
    sp1_ent: &[(usize, f64)],
    sp2_off: &[usize],
    sp2_ent: &[(usize, f64)],
    matrix: &[Vec<f64>],
    lag: i32,
    total_eff: f64,
) -> Vec<f64> {
    let n_i = n as i32;
    let m_i = m as i32;
    let valid_len = if lag >= 0 {
        n_i.min(m_i - lag).max(0)
    } else {
        (n_i + lag).min(m_i).max(0)
    } as usize;
    let mut scores = vec![0.0f64; valid_len];
    let (off1, off2) = if lag >= 0 {
        (0usize, lag as usize)
    } else {
        ((-lag) as usize, 0usize)
    };
    for idx in 0..valid_len {
        let i = idx + off1;
        let j = idx + off2;
        let e1 = &sp1_ent[sp1_off[i]..sp1_off[i + 1]];
        let e2 = &sp2_ent[sp2_off[j]..sp2_off[j + 1]];
        let mut s = 0.0f64;
        for &(k, p1) in e1 {
            let row = &matrix[k];
            let rlen = row.len();
            for &(l, p2) in e2 {
                if l < rlen {
                    s = fmadd(row[l] * p1, p2, s);
                }
            }
        }
        scores[idx] = s / total_eff;
    }
    scores
}

fn shift_and_score(
    prof1: &Profile,
    prof2: &Profile,
    matrix: &[Vec<f64>],
    lag: i32,
    total_eff: f64,
) -> Vec<f64> {
    let n = prof1.length as i32;
    let m = prof2.length as i32;
    let valid_len = if lag >= 0 {
        n.min(m - lag).max(0)
    } else {
        (n + lag).min(m).max(0)
    } as usize;
    let mut scores = vec![0.0f64; valid_len];
    if lag >= 0 {
        for i in 0..valid_len {
            scores[i] = site_score(prof1, i, prof2, i + lag as usize, matrix, total_eff);
        }
    } else {
        let off = (-lag) as usize;
        for i in 0..valid_len {
            scores[i] = site_score(prof1, i + off, prof2, i, matrix, total_eff);
        }
    }
    scores
}

/// The `stra[]` array of C's `alignableReagion` at lag 0, column by column
/// over the common length of the two profiles: what `Falign` computes for
/// `dvtditr` (`kobetsubunkatsu`, `Falign.c:1297-1323`) before it cuts the
/// alignment into segments. `matrix` is C's `n_disFFT` (the
/// `ScoringContext::fft_matrix`), `total_eff` is [`fft_total_eff`].
pub fn alignable_site_scores(
    prof1: &Profile,
    prof2: &Profile,
    matrix: &[Vec<f64>],
    total_eff: f64,
) -> Vec<f64> {
    shift_and_score(prof1, prof2, matrix, 0, total_eff)
}

/// `stra[i]` of C's `alignableReagion` (`fftFunctions.c:243-288`), in C's
/// summation order: residues of `prf1` with non-zero weight in ascending
/// index order (the `hat1` list), and for each the residues of `prf2` the
/// same way, accumulating `n_disFFT[k][j] * prf1[k] * prf2[j]`; then the sum
/// is divided by `totaleff`.
///
/// [`Profile::match_score`] adds the same terms in a different order (it is
/// C's `match_calc` order, for the DP), which rounds differently as soon as
/// a group has more than one sequence.
fn site_score(
    prof1: &Profile,
    i: usize,
    prof2: &Profile,
    j: usize,
    matrix: &[Vec<f64>],
    total_eff: f64,
) -> f64 {
    let nalpha = prof1.nalphabets.min(prof2.nalphabets).min(matrix.len()).min(26);
    let f1 = &prof1.freqs[i];
    let f2 = &prof2.freqs[j];
    let mut s = 0.0f64;
    for k in (0..nalpha).rev() {
        let p1 = f1[k];
        if p1 == 0.0 { continue; }
        let row = &matrix[k];
        for l in (0..nalpha.min(row.len())).rev() {
            let p2 = f2[l];
            if p2 == 0.0 { continue; }
            // `stra[i] += n_disFFT[k][j] * prf1[k] * prf2[j]`: arm64 clang
            // contracts the outer multiply-add (see `mafft_types::fp`).
            s = fmadd(row[l] * p1, p2, s);
        }
    }
    s / total_eff
}

/// C's `totaleff` in `alignableReagion` (`fftFunctions.c:244`):
/// `Σ_i Σ_j eff1[i] * eff2[j]`, accumulated in C's order.
pub fn fft_total_eff(eff1: &[f64], eff2: &[f64]) -> f64 {
    let mut t = 0.0f64;
    for &a in eff1 {
        for &b in eff2 {
            t = fmadd(a, b, t);
        }
    }
    t
}

/// FFT length used by C's `Falign` (`Falign.c:873-874`): the smallest power
/// of two STRICTLY greater than the longer profile (`while (nlentmp >= nlen)
/// nlen <<= 1`), which is twice `next_power_of_two` when the longer length is
/// itself a power of two.
/// C `seq_vec_4` (`Falign.c:83-99`) summed over a group in row order:
/// `a` adds the weight to the real part, `t` subtracts it, `g` adds it to
/// the imaginary part, `c` subtracts it.
fn seq_vec_4(rows: &[Vec<u8>], effs: &[f64], fft_size: usize) -> Vec<num_complex::Complex64> {
    let mut v = vec![num_complex::Complex64::new(0.0, 0.0); fft_size];
    for (row, &e) in rows.iter().zip(effs) {
        for (slot, &c) in v.iter_mut().zip(row.iter()) {
            match c.to_ascii_lowercase() {
                b'a' => slot.re += e,
                b't' => slot.re -= e,
                b'g' => slot.im += e,
                b'c' => slot.im -= e,
                _ => {}
            }
        }
    }
    v
}

fn fft_length(len1: usize, len2: usize) -> usize {
    let nlentmp = len1.max(len2);
    let mut nlen = 1usize;
    while nlentmp >= nlen {
        nlen <<= 1;
    }
    nlen
}

#[cfg(test)]
mod tests {
    use super::*;

    fn simple_setup() -> (Vec<Vec<f64>>, [u8; 256], usize) {
        let mut mtx = vec![vec![-100.0f64; 5]; 5];
        for i in 0..4 {
            mtx[i][i] = 100.0;
        }
        let mut map = [0xFFu8; 256];
        map[b'A' as usize] = 0;
        map[b'C' as usize] = 1;
        map[b'G' as usize] = 2;
        map[b'T' as usize] = 3;
        map[b'-' as usize] = 4;
        (mtx, map, 5)
    }

    #[test]
    fn fft_align_identical_profiles() {
        let (mtx, map, nalpha) = simple_setup();
        let seqs: Vec<&[u8]> = vec![b"ACGTACGTACGTACGTACGTACGT"];
        let prof = Profile::from_aligned(&seqs, &[1.0], &map, nalpha);
        let params = FftAlignParams {
            num_candidates: 5,
            segment_params: SegmentParams {
                window_size: 4,
                threshold: 100.0,
                max_segment_size: 50,
            },
            gap: GapModel::new(-200.0, -10.0),
            head_gap: true,
            tail_gap: true,
            num_channels: 4,
            property_channels: None,
            total_eff: 1.0,
            udpari_long: false,
            nuc_rows: None,
            site_matrix: None,
        };
        let aln = fft_profile_align(&prof, &prof, &mtx, &params);
        assert!(aln.score > 0.0);
        assert!(!aln.operations.is_empty());
    }

    #[test]
    fn fft_align_falls_back_on_short() {
        let (mtx, map, nalpha) = simple_setup();
        let seqs: Vec<&[u8]> = vec![b"ACGT"];
        let prof = Profile::from_aligned(&seqs, &[1.0], &map, nalpha);
        let params = FftAlignParams::protein();
        let aln = fft_profile_align(&prof, &prof, &mtx, &params);
        assert!((aln.score - 400.0).abs() < 1e-6);
    }

    /// `alignableReagion` scores sites with `n_disFFT`, whose rows outside
    /// the scored block are zero (`constants.c:1435-1442`), while the DP
    /// matrix carries the IUPAC rows: a column pairing `r` with `a` adds
    /// nothing to the site score even though it scores in the DP.
    #[test]
    fn alignable_site_scores_use_the_site_matrix_not_the_dp_matrix() {
        // 6 letters: A C G T R -; the DP matrix scores R like a half-match
        // against A and G, the site matrix knows only the 4x4 block.
        let mut dp = vec![vec![-100.0f64; 6]; 6];
        for i in 0..4 { dp[i][i] = 100.0; }
        dp[4][0] = 50.0; dp[0][4] = 50.0; dp[4][2] = 50.0; dp[2][4] = 50.0; dp[4][4] = 100.0;
        for i in 0..6 { dp[5][i] = 0.0; dp[i][5] = 0.0; }
        let mut site = vec![vec![0.0f64; 6]; 6];
        for i in 0..4 { for j in 0..4 { site[i][j] = dp[i][j]; } }
        let mut map = [0xFFu8; 256];
        for (i, c) in b"ACGTR-".iter().enumerate() { map[*c as usize] = i as u8; }
        let s1: Vec<&[u8]> = vec![b"ACGTR"];
        let s2: Vec<&[u8]> = vec![b"ACGTA"];
        let p1 = Profile::from_aligned(&s1, &[1.0], &map, 6);
        let p2 = Profile::from_aligned(&s2, &[1.0], &map, 6);
        let with_dp = alignable_site_scores(&p1, &p2, &dp, 1.0);
        let with_site = alignable_site_scores(&p1, &p2, &site, 1.0);
        assert_eq!(with_dp[..4], [100.0, 100.0, 100.0, 100.0]);
        assert_eq!(with_site[..4], [100.0, 100.0, 100.0, 100.0]);
        assert_eq!(with_dp[4], 50.0, "the DP matrix scores r/a");
        assert_eq!(with_site[4], 0.0, "n_disFFT ignores the ambiguity code");
    }
}
