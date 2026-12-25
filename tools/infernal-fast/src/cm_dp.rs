//! Banded Covariance Model (CM) CYK, Inside, traceback, Pass-2 truncated hit search,
//! and NULL3 composition bias correction.
//! Uses true per-(v, j) ragged (i, j) HMM bands for O(M * B^2) memory and SIMD-contiguous DP.

use crate::alphabet::gc_fraction;
use crate::cm_model::{CmModel, StateType, NEG_INF};
use crate::ffi::{ifast_cm_dp, CmBandsRaw, CmDpModelRaw, ComputeDevice, RowBandRaw};
use crate::hmm_filter::{CandidateEnvelope, TerminalHint};

/// Truncation mode for a hit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TruncMode {
    None,
    FivePrime,
    ThreePrime,
    Both,
}

impl TruncMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "no",
            Self::FivePrime => "5'",
            Self::ThreePrime => "3'",
            Self::Both => "5'&3'",
        }
    }
}

/// Raw hit returned from CM scoring on a single strand slice.
#[derive(Debug, Clone)]
pub struct CmHit {
    /// 0-based inclusive coordinates on the scanned strand.
    pub seq_start: usize,
    pub seq_end: usize,
    /// 1-based inclusive consensus model coordinates.
    pub mdl_from: usize,
    pub mdl_to: usize,
    /// Final bias-corrected bit score.
    pub score: f32,
    /// NULL3 composition bias subtracted (bits).
    pub bias: f32,
    /// GC fraction of the hit subsequence.
    pub gc: f32,
    /// Truncation flag.
    pub trunc: TruncMode,
    /// Pass number (1 = standard, 2 = terminal truncated pass).
    pub pass: u8,
    /// Model type ("cm" or "hmm").
    pub is_cm: bool,
}

/// Per-(v, j) ragged `(i, j)` band table storing every active row's `d` values contiguously.
/// Reused inside `CmScratch` for zero heap allocations per envelope.
struct StateBands {
    jmin: Vec<i32>,
    jmax: Vec<i32>,
    state_row_base: Vec<u32>,
    rows: Vec<RowBandRaw>,
    total_cells: usize,
}

impl StateBands {
    fn new() -> Self {
        Self {
            jmin: Vec::new(),
            jmax: Vec::new(),
            state_row_base: Vec::new(),
            rows: Vec::new(),
            total_cells: 0,
        }
    }

    fn rebuild(
        &mut self,
        cm: &CmModel,
        env_len: usize,
        col_min: &[u16],
        col_max: &[u16],
        glocal: bool,
        use_qdb_only: bool,
    ) {
        let m = cm.m;
        self.jmin.clear();
        self.jmin.resize(m, 1);
        self.jmax.clear();
        self.jmax.resize(m, 0);
        self.state_row_base.clear();
        self.state_row_base.resize(m, 0);
        self.rows.clear();
        let mut total_cells = 0usize;

        let have_hmm_bands = !use_qdb_only && col_min.len() > cm.clen && col_max.len() > cm.clen;
        let has_any_col = have_hmm_bands && col_min[1..=cm.clen].iter().any(|&x| x > 0);

        for v in 0..m {
            let st = cm.sttype[v];
            self.state_row_base[v] = self.rows.len() as u32;

            if st == StateType::E {
                self.jmin[v] = 0;
                self.jmax[v] = env_len as i32;
                for _j in 0..=env_len {
                    self.rows.push(RowBandRaw {
                        off: total_cells as u32,
                        dlo: 0,
                        dhi: 0,
                    });
                    total_cells += 1;
                }
                continue;
            }

            if v == 0 {
                let max_d0 = if has_any_col {
                    env_len.min((cm.dmax2[0].max(cm.w as i32) as usize) + 64)
                } else {
                    (cm.dmax1[0].max(cm.w as i32) as usize).min(env_len)
                };
                self.jmin[0] = 0;
                self.jmax[0] = env_len as i32;
                for j in 0..=env_len {
                    let dh = max_d0.min(j);
                    self.rows.push(RowBandRaw {
                        off: total_cells as u32,
                        dlo: 0,
                        dhi: dh as u16,
                    });
                    total_cells += dh + 1;
                }
                continue;
            }

            let min_emit = match st {
                StateType::MP => 2usize,
                StateType::ML | StateType::MR | StateType::IL | StateType::IR => 1,
                _ => 0,
            };

            let q_dlo = if glocal {
                (cm.dmin2[v].max(0) as usize).max(min_emit).min(env_len)
            } else {
                min_emit.min(env_len)
            };
            let q_dhi = (cm.dmax1[v].max(0) as usize).max(q_dlo).min(env_len);
            let q_dhi_cap = ((cm.dmax2[v].max(0) as usize) + 64).max(q_dlo).min(env_len);

            if has_any_col {
                let cl = cm.state_col_l[v] as usize;
                let cr = cm.state_col_r[v] as usize;
                let cmin_l = if cl >= 1 && cl <= cm.clen { col_min[cl] as usize } else { 0 };
                let cmax_l = if cl >= 1 && cl <= cm.clen { col_max[cl] as usize } else { 0 };
                let cmin_r = if cr >= 1 && cr <= cm.clen { col_min[cr] as usize } else { 0 };
                let cmax_r = if cr >= 1 && cr <= cm.clen { col_max[cr] as usize } else { 0 };

                if cmin_l > 0 && cmax_l >= cmin_l && cmin_r > 0 && cmax_r >= cmin_r {
                    let imin = cmin_l.saturating_sub(1).max(1);
                    let imax = (cmax_l + 1).min(env_len);
                    let sjmin = cmin_r.saturating_sub(1).min(env_len);
                    let sjmax = (cmax_r + 1).min(env_len);
                    self.jmin[v] = sjmin as i32;
                    self.jmax[v] = sjmax as i32;

                    for j in sjmin..=sjmax {
                        let dl = (j + 1).saturating_sub(imax).max(min_emit);
                        let dh = (j + 1).saturating_sub(imin).min(j).min(q_dhi_cap);
                        if dl <= dh && dh <= env_len {
                            self.rows.push(RowBandRaw {
                                off: total_cells as u32,
                                dlo: dl as u16,
                                dhi: dh as u16,
                            });
                            total_cells += dh - dl + 1;
                        } else {
                            self.rows.push(RowBandRaw {
                                off: total_cells as u32,
                                dlo: 1,
                                dhi: 0,
                            });
                        }
                    }
                    continue;
                } else {
                    continue;
                }
            }

            // QDB-only fallback (--nohmm / --max / unhinted Pass-2 truncated DP)
            self.jmin[v] = 0;
            self.jmax[v] = env_len as i32;
            for j in 0..=env_len {
                let dl = q_dlo;
                let dh = q_dhi.min(j);
                if dl <= dh {
                    self.rows.push(RowBandRaw {
                        off: total_cells as u32,
                        dlo: dl as u16,
                        dhi: dh as u16,
                    });
                    total_cells += dh - dl + 1;
                } else {
                    self.rows.push(RowBandRaw {
                        off: total_cells as u32,
                        dlo: 1,
                        dhi: 0,
                    });
                }
            }
        }

        self.total_cells = total_cells;
    }

    #[inline]
    fn get_row(&self, v: usize, j: usize) -> RowBandRaw {
        let jm = self.jmin[v];
        let ji = j as i32;
        if ji < jm || ji > self.jmax[v] {
            return RowBandRaw {
                off: 0,
                dlo: 1,
                dhi: 0,
            };
        }
        self.rows[self.state_row_base[v] as usize + (ji - jm) as usize]
    }

    #[inline]
    fn as_raw(&self) -> CmBandsRaw {
        CmBandsRaw {
            jmin: self.jmin.as_ptr(),
            jmax: self.jmax.as_ptr(),
            state_row_base: self.state_row_base.as_ptr(),
            rows: self.rows.as_ptr(),
        }
    }
}

/// Options controlling CM envelope scoring and Pass-2 truncated scans.
#[derive(Debug, Clone, Copy)]
pub struct CmScoreOpts {
    pub glocal: bool,
    pub cyk_only: bool,
    pub use_qdb_only: bool,
    pub nonull3: bool,
    pub cyk_thresh: f32,
    pub min_report_score: f32,
    pub device: ComputeDevice,
}

/// Reusable DP buffer + band table for CM CYK / Inside (zero heap allocations per envelope).
pub struct CmScratch {
    pub alpha: Vec<f32>,
    pub trunc: Vec<f32>,
    bands: StateBands,
}

impl Default for CmScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl CmScratch {
    pub fn new() -> Self {
        Self {
            alpha: Vec::new(),
            trunc: Vec::new(),
            bands: StateBands::new(),
        }
    }

    fn prepare_alpha(&mut self, cells: usize) {
        if self.alpha.len() < cells {
            self.alpha.resize(cells, NEG_INF);
        }
        self.alpha[..cells].fill(NEG_INF);
    }
}

#[inline]
fn log2_sum_exp(a: f32, b: f32) -> f32 {
    if a < -1.0e20 {
        return b;
    }
    if b < -1.0e20 {
        return a;
    }
    let hi = a.max(b);
    let diff = (a - b).abs();
    if diff >= 24.0 {
        hi
    } else {
        hi + (1.0f32 + (-diff).exp2()).log2()
    }
}

/// Compute Infernal 1.1 NULL3 composition bias (in bits) for a hit subsequence.
pub fn null3_bias_bits(subseq: &[u8], null: [f32; 4], n3omega: f32) -> f32 {
    let mut counts = [0u32; 4];
    let mut total = 0u32;
    for &b in subseq {
        if (b as usize) < 4 {
            counts[b as usize] += 1;
            total += 1;
        }
    }
    if total == 0 {
        return 0.0;
    }
    let mut llr_bits = 0.0f64;
    let tf = total as f64;
    for a in 0..4 {
        if counts[a] > 0 && null[a] > 0.0 {
            let p_obs = counts[a] as f64 / tf;
            llr_bits += (counts[a] as f64) * (p_obs / null[a] as f64).log2();
        }
    }
    let omega = (n3omega as f64).clamp(1e-12, 0.5);
    let term = omega.log2() + llr_bits;
    let bias = if term > 20.0 {
        term
    } else if term < -30.0 {
        0.0
    } else {
        ((1.0 - omega) + 2.0f64.powf(term)).log2()
    };
    (bias as f32).max(0.0)
}

/// Run whole-envelope banded CM DP in a single C SIMD FFI call (CYK when `IS_INSIDE == false`,
/// Inside when `IS_INSIDE == true`).
fn run_banded_cm_dp<const IS_INSIDE: bool>(
    cm: &CmModel,
    env_seq: &[u8],
    glocal: bool,
    device: ComputeDevice,
    scratch: &mut CmScratch,
) -> (f32, usize, usize) {
    let l = env_seq.len();
    let total = scratch.bands.total_cells;
    scratch.prepare_alpha(total);

    let root_scale = if !glocal && cm.pbegin > 0.0 && cm.pbegin < 1.0 {
        (1.0 - cm.pbegin).log2()
    } else {
        0.0
    };
    let cache = cm.dp_cache();
    let raw_cm = CmDpModelRaw {
        m: cm.m as i32,
        sttype: cm.sttype.as_ptr() as *const u8,
        cfirst: cm.cfirst.as_ptr(),
        cnum: cm.cnum.as_ptr(),
        tsc: cm.tsc.as_ptr() as *const f32,
        esc_singlet: cm.esc_singlet.as_ptr() as *const f32,
        esc_pair_r: cache.esc_pair_r.as_ptr() as *const f32,
        endsc: cm.endsc.as_ptr(),
        begin_v: cache.begin_v.as_ptr(),
        begin_sc: cache.begin_sc.as_ptr(),
        n_begin: cache.begin_v.len() as i32,
        el_selfsc: cm.el_selfsc,
        root_scale,
    };
    let raw_bands = scratch.bands.as_raw();
    let mut best_i: i32 = 1;
    let mut best_j: i32 = 1;
    let best_sc = unsafe {
        ifast_cm_dp(
            device.isa(),
            &raw_cm,
            &raw_bands,
            env_seq.as_ptr(),
            l as i32,
            if glocal { 1 } else { 0 },
            if IS_INSIDE { 1 } else { 0 },
            scratch.alpha.as_mut_ptr(),
            &mut best_i,
            &mut best_j,
        )
    };
    (best_sc, best_i.max(1) as usize, best_j.max(1) as usize)
}

/// Traceback a completed CYK DP matrix in `alpha` to determine 1-based `(mdl_from, mdl_to)`.
fn cyk_traceback_model_bounds(
    cm: &CmModel,
    env_seq: &[u8],
    bands: &StateBands,
    alpha: &[f32],
    glocal: bool,
    start_j: usize,
    start_d: usize,
) -> (usize, usize) {
    let mut mdl_min = usize::MAX;
    let mut mdl_max = 0usize;

    let root_scale = if !glocal && cm.pbegin > 0.0 && cm.pbegin < 1.0 {
        (1.0 - cm.pbegin).log2()
    } else {
        0.0
    };

    let mut stack: Vec<(usize, usize, usize)> = vec![(0, start_j, start_d)];
    let mut steps = 0usize;
    let max_steps = cm.m * 8 + start_d * 4 + 64;

    while let Some((v, j, d)) = stack.pop() {
        steps += 1;
        if steps > max_steps {
            break;
        }
        let st = cm.sttype[v];
        let nd = cm.ndidx[v];
        if st == StateType::E {
            continue;
        }

        match st {
            StateType::MP => {
                let lp = cm.node_lpos[nd] as usize;
                let rp = cm.node_rpos[nd] as usize;
                if lp > 0 {
                    mdl_min = mdl_min.min(lp);
                    mdl_max = mdl_max.max(lp);
                }
                if rp > 0 {
                    mdl_min = mdl_min.min(rp);
                    mdl_max = mdl_max.max(rp);
                }
            }
            StateType::ML => {
                let lp = cm.node_lpos[nd] as usize;
                if lp > 0 {
                    mdl_min = mdl_min.min(lp);
                    mdl_max = mdl_max.max(lp);
                }
            }
            StateType::MR => {
                let rp = cm.node_rpos[nd] as usize;
                if rp > 0 {
                    mdl_min = mdl_min.min(rp);
                    mdl_max = mdl_max.max(rp);
                }
            }
            _ => {}
        }

        if st == StateType::B {
            let l_st = cm.cfirst[v] as usize;
            let r_st = cm.cnum[v] as usize;
            let r_row = bands.get_row(r_st, j);
            if r_row.dlo > r_row.dhi {
                continue;
            }
            let mut best_k = 0usize;
            let mut best_val = NEG_INF;
            let k_min = (r_row.dlo as usize).max(j.saturating_sub(bands.jmax[l_st].max(0) as usize));
            let k_max = (r_row.dhi as usize)
                .min(d)
                .min(j.saturating_sub(bands.jmin[l_st].max(0) as usize));
            for k in k_min..=k_max {
                let jl = j - k;
                let dl = d - k;
                let l_row = bands.get_row(l_st, jl);
                if l_row.dlo > l_row.dhi || dl < l_row.dlo as usize || dl > l_row.dhi as usize {
                    continue;
                }
                let lv = alpha[l_row.off as usize + (dl - l_row.dlo as usize)];
                let rv = alpha[r_row.off as usize + (k - r_row.dlo as usize)];
                if lv + rv > best_val {
                    best_val = lv + rv;
                    best_k = k;
                }
            }
            if best_val > NEG_INF * 0.5 {
                stack.push((r_st, j, best_k));
                stack.push((l_st, j - best_k, d - best_k));
            }
            continue;
        }

        let (j_shift, d_shift) = match st {
            StateType::MP => (1usize, 2usize),
            StateType::MR | StateType::IR => (1, 1),
            StateType::ML | StateType::IL => (0, 1),
            _ => (0, 0),
        };
        if j < j_shift || d < d_shift {
            continue;
        }
        let emit_sc = match st {
            StateType::MP => {
                let a = env_seq[j - d].min(4) as usize;
                let b = env_seq[j - 1].min(4) as usize;
                cm.esc_pair[v][a * 5 + b]
            }
            StateType::ML | StateType::IL => {
                let a = env_seq[j - d].min(4) as usize;
                cm.esc_singlet[v][a]
            }
            StateType::MR | StateType::IR => {
                let b = env_seq[j - 1].min(4) as usize;
                cm.esc_singlet[v][b]
            }
            _ => 0.0,
        };

        let jc = j - j_shift;
        let dc = d - d_shift;
        let mut best_next: Option<(usize, usize, usize)> = None;
        let mut best_val = NEG_INF;

        let use_local_end = !glocal && cm.endsc[v] > NEG_INF * 0.5;
        if use_local_end {
            let el_val = emit_sc + cm.endsc[v] + cm.el_selfsc * (dc as f32);
            if el_val > best_val {
                best_val = el_val;
                best_next = None;
            }
        }

        let end_rescale = if use_local_end {
            let pe = 2.0f32.powf(cm.endsc[v]);
            if pe < 0.999 { (1.0 - pe).log2() } else { 0.0 }
        } else {
            0.0
        };
        let extra_shift = if v == 0 { root_scale } else { end_rescale };

        let cf = cm.cfirst[v] as usize;
        let cn = cm.cnum[v].max(0) as usize;
        for x in 0..cn {
            let y = cf + x;
            let tsc = cm.tsc[v][x] + extra_shift;
            if tsc <= NEG_INF * 0.5 || y >= cm.m {
                continue;
            }
            let y_row = bands.get_row(y, jc);
            if y_row.dlo > y_row.dhi || dc < y_row.dlo as usize || dc > y_row.dhi as usize {
                continue;
            }
            let val = emit_sc + tsc + alpha[y_row.off as usize + (dc - y_row.dlo as usize)];
            if val > best_val {
                best_val = val;
                best_next = Some((y, jc, dc));
            }
        }

        if v == 0 && !glocal {
            for &(vb, bsc) in &cm.begin_targets {
                let y_row = bands.get_row(vb, j);
                if y_row.dlo > y_row.dhi || d < y_row.dlo as usize || d > y_row.dhi as usize {
                    continue;
                }
                let val = bsc + alpha[y_row.off as usize + (d - y_row.dlo as usize)];
                if val > best_val {
                    best_val = val;
                    best_next = Some((vb, j, d));
                }
            }
        }

        if let Some(nxt) = best_next {
            stack.push(nxt);
        }
    }

    if mdl_min == usize::MAX || mdl_max == 0 {
        (1, cm.clen)
    } else {
        (mdl_min, mdl_max)
    }
}

/// Extract all non-overlapping hits above `min_sc` from `alpha[0]` (ROOT_S).
fn extract_non_overlapping_root_hits(
    bands: &StateBands,
    alpha: &[f32],
    env_len: usize,
    min_sc: f32,
) -> Vec<(f32, usize, usize)> {
    let jmin0 = bands.jmin[0].max(1) as usize;
    let jmax0 = (bands.jmax[0].max(0) as usize).min(env_len);

    let mut per_j: Vec<(f32, usize, usize)> = Vec::new();
    for j in jmin0..=jmax0 {
        let rb = bands.get_row(0, j);
        if rb.dlo > rb.dhi {
            continue;
        }
        let dlo0 = rb.dlo as usize;
        let d_s = dlo0.max(1);
        let d_e = (rb.dhi as usize).min(j);
        let mut best_sc = min_sc;
        let mut best_i = 0usize;
        for d in d_s..=d_e {
            let sc = alpha[rb.off as usize + (d - dlo0)];
            if sc >= best_sc {
                best_sc = sc;
                best_i = j - d + 1;
            }
        }
        if best_i > 0 {
            per_j.push((best_sc, best_i, j));
        }
    }

    per_j.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut selected: Vec<(f32, usize, usize)> = Vec::new();
    for cand in per_j {
        let overlaps = selected.iter().any(|s| s.1 <= cand.2 && cand.1 <= s.2);
        if !overlaps {
            selected.push(cand);
        }
    }
    selected
}

/// Score a candidate envelope with banded CM CYK filter (`cyk_thresh`), followed by
/// banded CM Inside (unless `opts.cyk_only`) + CYK traceback + NULL3 bias.
pub fn score_envelope_cm(
    cm: &CmModel,
    strand_seq: &[u8],
    env: &CandidateEnvelope,
    opts: &CmScoreOpts,
    scratch: &mut CmScratch,
) -> (Vec<CmHit>, bool) {
    let env_seq = &strand_seq[env.start..=env.end];
    let env_len = env_seq.len();
    if env_len == 0 {
        return (Vec::new(), false);
    }

    scratch.bands.rebuild(
        cm,
        env_len,
        &env.col_min,
        &env.col_max,
        opts.glocal,
        opts.use_qdb_only,
    );

    let (cyk_best, _, _) = run_banded_cm_dp::<false>(cm, env_seq, opts.glocal, opts.device, scratch);
    if cyk_best < opts.cyk_thresh {
        return (Vec::new(), false);
    }

    let cyk_hits =
        extract_non_overlapping_root_hits(&scratch.bands, &scratch.alpha, env_len, opts.cyk_thresh);
    if cyk_hits.is_empty() {
        return (Vec::new(), false);
    }

    let mut bounds_list: Vec<(usize, usize, f32, usize, usize)> = Vec::with_capacity(cyk_hits.len());
    for &(cyk_sc, cyk_i, cyk_j) in &cyk_hits {
        let cyk_d = cyk_j - cyk_i + 1;
        let (mf, mt) = cyk_traceback_model_bounds(
            cm,
            env_seq,
            &scratch.bands,
            &scratch.alpha,
            opts.glocal,
            cyk_j,
            cyk_d,
        );
        bounds_list.push((mf, mt, cyk_sc, cyk_i, cyk_j));
    }

    let mut out = Vec::with_capacity(bounds_list.len());
    if opts.cyk_only {
        for (mdl_from, mdl_to, raw_sc, hit_i, hit_j) in bounds_list {
            let abs_start = env.start + hit_i - 1;
            let abs_end = env.start + hit_j - 1;
            let subseq = &strand_seq[abs_start..=abs_end];
            let bias = if opts.nonull3 {
                0.0
            } else {
                null3_bias_bits(subseq, cm.null, cm.n3omega)
            };
            out.push(CmHit {
                seq_start: abs_start,
                seq_end: abs_end,
                mdl_from,
                mdl_to,
                score: raw_sc - bias,
                bias,
                gc: gc_fraction(subseq),
                trunc: TruncMode::None,
                pass: 1,
                is_cm: true,
            });
        }
    } else {
        let _ = run_banded_cm_dp::<true>(cm, env_seq, opts.glocal, opts.device, scratch);
        let ins_hits = extract_non_overlapping_root_hits(
            &scratch.bands,
            &scratch.alpha,
            env_len,
            opts.cyk_thresh - 5.0,
        );
        for (mdl_from, mdl_to, cyk_sc, cyk_i, cyk_j) in bounds_list {
            let (raw_sc, hit_i, hit_j) = ins_hits
                .iter()
                .find(|h| h.1 <= cyk_j && cyk_i <= h.2)
                .copied()
                .unwrap_or((cyk_sc, cyk_i, cyk_j));
            let abs_start = env.start + hit_i - 1;
            let abs_end = env.start + hit_j - 1;
            let subseq = &strand_seq[abs_start..=abs_end];
            let bias = if opts.nonull3 {
                0.0
            } else {
                null3_bias_bits(subseq, cm.null, cm.n3omega)
            };
            out.push(CmHit {
                seq_start: abs_start,
                seq_end: abs_end,
                mdl_from,
                mdl_to,
                score: raw_sc - bias,
                bias,
                gc: gc_fraction(subseq),
                trunc: TruncMode::None,
                pass: 1,
                is_cm: true,
            });
        }
    }

    (out, true)
}

/// Pass-2 truncated hit scan at the 5' and 3' termini of a strand (HMM-gated & HMM-banded).
pub fn scan_truncated_termini(
    cm: &CmModel,
    strand_seq: &[u8],
    opts: &CmScoreOpts,
    hint_5p: Option<&TerminalHint>,
    hint_3p: Option<&TerminalHint>,
    scratch: &mut CmScratch,
) -> Vec<CmHit> {
    let seq_len = strand_seq.len();
    if seq_len < 10 || (hint_5p.is_none() && hint_3p.is_none()) {
        return Vec::new();
    }
    let mut hits = Vec::new();
    let cache = cm.dp_cache();

    if let Some(h5) = hint_5p {
        let w5 = h5.eff_len.min(cm.w).min(seq_len);
        if w5 >= 10 {
            if let Some(hit) = run_5p_trunc_dp(
                cm,
                &strand_seq[..w5],
                &cache.mp_right_sc,
                h5,
                opts,
                scratch,
            ) {
                hits.push(hit);
            }
        }
    }

    if let Some(h3) = hint_3p {
        let w3 = h3.eff_len.min(cm.w).min(seq_len);
        if w3 >= 10 {
            let off_3p = seq_len - w3;
            if let Some(mut hit) = run_3p_trunc_dp(
                cm,
                &strand_seq[off_3p..],
                &cache.mp_left_sc,
                h3,
                opts,
                scratch,
            ) {
                hit.seq_start += off_3p;
                hit.seq_end += off_3p;
                hits.push(hit);
            }
        }
    }

    hits
}

fn run_5p_trunc_dp(
    cm: &CmModel,
    seq: &[u8],
    mp_right_sc: &[[f32; 5]],
    hint: &TerminalHint,
    opts: &CmScoreOpts,
    scratch: &mut CmScratch,
) -> Option<CmHit> {
    let l = seq.len();
    let m = cm.m;
    let col_min = &hint.col_min;
    let col_max = &hint.col_max;
    // Use HMM-banded non-truncated subtrees from the 5'-anchored local-entry/glocal-exit HMM!
    let use_qdb_only = col_min.len() <= cm.clen;
    scratch
        .bands
        .rebuild(cm, l, col_min, col_max, true, use_qdb_only);
    // Pass-2 truncated scan only reads complete subtrees v >= 1; skip v=0 (ROOT_S) + begin_targets.
    scratch.bands.jmin[0] = 1;
    scratch.bands.jmax[0] = 0;
    let _ = run_banded_cm_dp::<false>(cm, seq, opts.glocal, opts.device, scratch);
    let run_trunc_scan = |bands: &StateBands, full: &[f32], trunc: &mut Vec<f32>, seq_s: &[u8], use_inside: bool| -> (f32, usize) {
        let ls = seq_s.len();
        let w_row = ls + 1;
        let need = m * w_row;
        if trunc.len() < need {
            trunc.resize(need, NEG_INF);
        }
        trunc[..need].fill(NEG_INF);
        let combine = |a: f32, b: f32| -> f32 {
            if use_inside {
                log2_sum_exp(a, b)
            } else {
                a.max(b)
            }
        };
        for v in (0..m).rev() {
            let st = cm.sttype[v];
            let voff = v * w_row;
            if st == StateType::E {
                trunc[voff] = 0.0;
                continue;
            }
            if st == StateType::B {
                let l_st = cm.cfirst[v] as usize;
                let r_st = cm.cnum[v] as usize;
                for j in 0..=ls {
                    let mut best = trunc[r_st * w_row + j];
                    let r_row = bands.get_row(r_st, j);
                    if r_row.dlo <= r_row.dhi {
                        let r_dlo = r_row.dlo as usize;
                        let k_max = (r_row.dhi as usize).min(j);
                        for k in r_dlo..=k_max {
                            let rv = full[r_row.off as usize + (k - r_dlo)];
                            let lv = trunc[l_st * w_row + (j - k)];
                            if rv > NEG_INF * 0.5 && lv > NEG_INF * 0.5 {
                                best = combine(best, lv + rv);
                            }
                        }
                    }
                    trunc[voff + j] = best;
                }
                continue;
            }
            let cf = cm.cfirst[v] as usize;
            let cn = cm.cnum[v].max(0) as usize;
            let emits_right = matches!(st, StateType::MP | StateType::MR | StateType::IR);
            let j_shift = if emits_right { 1usize } else { 0usize };
            for j in j_shift..=ls {
                let jc = j - j_shift;
                let mut best = NEG_INF;
                let start_x = if st == StateType::IL { 1 } else { 0 };
                for x in start_x..cn {
                    let y = cf + x;
                    let tsc = cm.tsc[v][x];
                    if tsc <= NEG_INF * 0.5 || y >= m {
                        continue;
                    }
                    let cand_t = trunc[y * w_row + jc];
                    if cand_t > NEG_INF * 0.5 {
                        best = combine(best, tsc + cand_t);
                    }
                    if matches!(st, StateType::MP | StateType::ML | StateType::IL) {
                        let y_row = bands.get_row(y, jc);
                        if y_row.dlo <= y_row.dhi
                            && jc >= y_row.dlo as usize
                            && jc <= y_row.dhi as usize
                        {
                            let fv = full[y_row.off as usize + (jc - y_row.dlo as usize)];
                            if fv > NEG_INF * 0.5 {
                                best = combine(best, tsc + fv);
                            }
                        }
                    }
                }
                if best > NEG_INF * 0.5 {
                    let esc = match st {
                        StateType::MP => mp_right_sc[v][seq_s[j - 1].min(4) as usize],
                        StateType::MR | StateType::IR => cm.esc_singlet[v][seq_s[j - 1].min(4) as usize],
                        _ => 0.0,
                    };
                    trunc[voff + j] = best + esc;
                }
            }
        }
        let trunc_pen = -((cm.clen.max(2)) as f32).log2();
        let mut best_sc = NEG_INF;
        let mut best_j = 0usize;
        for (j, &tv) in trunc.iter().enumerate().take(ls + 1).skip(10) {
            let sc = tv + trunc_pen;
            if sc > best_sc {
                best_sc = sc;
                best_j = j;
            }
        }
        (best_sc, best_j)
    };

    let (cyk_sc, cyk_j) = run_trunc_scan(&scratch.bands, &scratch.alpha, &mut scratch.trunc, seq, false);
    if cyk_j == 0 || cyk_sc < opts.min_report_score - 4.0 {
        return None;
    }
    let (best_sc, best_j) = if opts.cyk_only {
        (cyk_sc, cyk_j)
    } else {
        let ins_l = (cyk_j + 12).min(l);
        let ins_seq = &seq[..ins_l];
        scratch
            .bands
            .rebuild(cm, ins_l, col_min, col_max, true, use_qdb_only);
        scratch.bands.jmin[0] = 1;
        scratch.bands.jmax[0] = 0;
        let _ = run_banded_cm_dp::<true>(cm, ins_seq, opts.glocal, opts.device, scratch);
        run_trunc_scan(&scratch.bands, &scratch.alpha, &mut scratch.trunc, ins_seq, true)
    };
    if best_j == 0 || best_sc < opts.min_report_score {
        return None;
    }

    let subseq = &seq[..best_j];
    let bias = if opts.nonull3 {
        0.0
    } else {
        null3_bias_bits(subseq, cm.null, cm.n3omega)
    };
    let final_sc = best_sc - bias;
    if final_sc < opts.min_report_score {
        return None;
    }

    let est_from = cm.clen.saturating_sub(best_j).max(1);
    Some(CmHit {
        seq_start: 0,
        seq_end: best_j - 1,
        mdl_from: est_from,
        mdl_to: cm.clen,
        score: final_sc,
        bias,
        gc: gc_fraction(subseq),
        trunc: TruncMode::FivePrime,
        pass: 2,
        is_cm: true,
    })
}

fn run_3p_trunc_dp(
    cm: &CmModel,
    seq: &[u8],
    mp_left_sc: &[[f32; 5]],
    hint: &TerminalHint,
    opts: &CmScoreOpts,
    scratch: &mut CmScratch,
) -> Option<CmHit> {
    let l = seq.len();
    let m = cm.m;
    let col_min = &hint.col_min;
    let col_max = &hint.col_max;
    let use_qdb_only = col_min.len() <= cm.clen;
    scratch
        .bands
        .rebuild(cm, l, col_min, col_max, true, use_qdb_only);
    // Pass-2 truncated scan only reads complete subtrees v >= 1; skip v=0 (ROOT_S) + begin_targets.
    scratch.bands.jmin[0] = 1;
    scratch.bands.jmax[0] = 0;
    let _ = run_banded_cm_dp::<false>(cm, seq, opts.glocal, opts.device, scratch);
    let run_trunc_scan = |bands: &StateBands, full: &[f32], trunc: &mut Vec<f32>, seq_s: &[u8], use_inside: bool| -> (f32, usize) {
        let ls = seq_s.len();
        let w_row = ls + 1;
        let need = m * w_row;
        if trunc.len() < need {
            trunc.resize(need, NEG_INF);
        }
        trunc[..need].fill(NEG_INF);
        let combine = |a: f32, b: f32| -> f32 {
            if use_inside {
                log2_sum_exp(a, b)
            } else {
                a.max(b)
            }
        };
        for v in (0..m).rev() {
            let st = cm.sttype[v];
            let voff = v * w_row;
            if st == StateType::E {
                trunc[voff] = 0.0;
                continue;
            }
            if st == StateType::B {
                let l_st = cm.cfirst[v] as usize;
                let r_st = cm.cnum[v] as usize;
                let l_jmin = bands.jmin[l_st];
                let l_jmax = bands.jmax[l_st];
                let l_base = bands.state_row_base[l_st] as usize;
                let ls_i = ls as i32;
                let k_hi_bound = if ls_i >= l_jmin {
                    (ls_i - l_jmin) as usize
                } else {
                    0
                };
                let k_lo_bound = if ls_i > l_jmax {
                    (ls_i - l_jmax) as usize
                } else {
                    0
                };
                for d in 0..=ls {
                    let mut best = trunc[l_st * w_row + d];
                    let k_end = d.min(k_hi_bound);
                    if k_lo_bound <= k_end && l_jmin <= l_jmax {
                        for k in k_lo_bound..=k_end {
                            let rv = trunc[r_st * w_row + k];
                            if rv <= NEG_INF * 0.5 {
                                continue;
                            }
                            let jl_i = ls_i - k as i32;
                            let l_row = bands.rows[l_base + (jl_i - l_jmin) as usize];
                            let dl = d - k;
                            if l_row.dlo <= l_row.dhi
                                && dl >= l_row.dlo as usize
                                && dl <= l_row.dhi as usize
                            {
                                let lv = full[l_row.off as usize + (dl - l_row.dlo as usize)];
                                if lv > NEG_INF * 0.5 {
                                    best = combine(best, lv + rv);
                                }
                            }
                        }
                    }
                    trunc[voff + d] = best;
                }
                continue;
            }
            let cf = cm.cfirst[v] as usize;
            let cn = cm.cnum[v].max(0) as usize;
            let emits_left = matches!(st, StateType::MP | StateType::ML | StateType::IL);
            let d_shift = if emits_left { 1usize } else { 0usize };
            for d in d_shift..=ls {
                let dc = d - d_shift;
                let mut best = NEG_INF;
                let start_x = if st == StateType::IR { 1 } else { 0 };
                for x in start_x..cn {
                    let y = cf + x;
                    let tsc = cm.tsc[v][x];
                    if tsc <= NEG_INF * 0.5 || y >= m {
                        continue;
                    }
                    let cand_t = trunc[y * w_row + dc];
                    if cand_t > NEG_INF * 0.5 {
                        best = combine(best, tsc + cand_t);
                    }
                    if matches!(st, StateType::MP | StateType::MR | StateType::IR) {
                        let y_row = bands.get_row(y, ls);
                        if y_row.dlo <= y_row.dhi
                            && dc >= y_row.dlo as usize
                            && dc <= y_row.dhi as usize
                        {
                            let fv = full[y_row.off as usize + (dc - y_row.dlo as usize)];
                            if fv > NEG_INF * 0.5 {
                                best = combine(best, tsc + fv);
                            }
                        }
                    }
                }
                if best > NEG_INF * 0.5 {
                    let esc = match st {
                        StateType::MP => mp_left_sc[v][seq_s[ls - d].min(4) as usize],
                        StateType::ML | StateType::IL => cm.esc_singlet[v][seq_s[ls - d].min(4) as usize],
                        _ => 0.0,
                    };
                    trunc[voff + d] = best + esc;
                }
            }
        }
        let trunc_pen = -((cm.clen.max(2)) as f32).log2();
        let mut best_sc = NEG_INF;
        let mut best_d = 0usize;
        for (d, &tv) in trunc.iter().enumerate().take(ls + 1).skip(10) {
            let sc = tv + trunc_pen;
            if sc > best_sc {
                best_sc = sc;
                best_d = d;
            }
        }
        (best_sc, best_d)
    };

    let (cyk_sc, cyk_d) = run_trunc_scan(&scratch.bands, &scratch.alpha, &mut scratch.trunc, seq, false);
    if cyk_d == 0 || cyk_sc < opts.min_report_score - 4.0 {
        return None;
    }
    let (best_sc, best_d) = if opts.cyk_only {
        (cyk_sc, cyk_d)
    } else {
        let ins_l = (cyk_d + 12).min(l);
        let ins_seq = &seq[l - ins_l..];
        scratch
            .bands
            .rebuild(cm, ins_l, col_min, col_max, true, use_qdb_only);
        scratch.bands.jmin[0] = 1;
        scratch.bands.jmax[0] = 0;
        let _ = run_banded_cm_dp::<true>(cm, ins_seq, opts.glocal, opts.device, scratch);
        run_trunc_scan(&scratch.bands, &scratch.alpha, &mut scratch.trunc, ins_seq, true)
    };
    if best_d == 0 || best_sc < opts.min_report_score {
        return None;
    }

    let start_idx = l - best_d;
    let subseq = &seq[start_idx..l];
    let bias = if opts.nonull3 {
        0.0
    } else {
        null3_bias_bits(subseq, cm.null, cm.n3omega)
    };
    let final_sc = best_sc - bias;
    if final_sc < opts.min_report_score {
        return None;
    }

    let est_to = best_d.min(cm.clen).max(1);
    Some(CmHit {
        seq_start: start_idx,
        seq_end: l - 1,
        mdl_from: 1,
        mdl_to: est_to,
        score: final_sc,
        bias,
        gc: gc_fraction(subseq),
        trunc: TruncMode::ThreePrime,
        pass: 2,
        is_cm: true,
    })
}
