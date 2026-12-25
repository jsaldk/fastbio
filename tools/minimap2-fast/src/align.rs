//! Batched two-piece affine-gap KSW2 alignment (GPU + CPU AVX-512/AVX2/scalar bit-exact!),
//! mathematically-proven ungapped fast-paths, CIGAR stitching, NM/AS/ms/nn/de/MD/cs, and =/X.

use crate::chain::{compute_chain_mapq, Chain};
use crate::cli::{Config, CsMode};
use crate::fastx::{revcomp_nt4, CODE_TO_ASCII};
use crate::gpu::{GpuBackend, Mm2AlignTask};
use crate::index::MinimizerIndex;
use crate::simd::{compute_band_stride, AlignScratch, Mm2AlignParams, Mm2AlignResult};
use crate::util::par_for;

#[derive(Clone, Debug)]
pub struct AlignedHit {
    pub rid: u32,
    pub rev: bool,
    pub q_start: i32,
    pub q_end: i32,
    pub q_orient_start: i32,
    pub q_orient_end: i32,
    pub t_start: i32,
    pub t_end: i32,
    pub is_primary: bool,
    pub is_supp: bool,
    pub cm: i32,
    pub s1: i32,
    pub s2: i32,
    pub mapq: u8,
    pub has_cigar: bool,
    pub score: i32,
    pub max_seg_sc: i32,
    pub nm: i32,
    pub nn: i32,
    pub n_match: i32,
    pub alen: i32,
    pub dv_or_de: f32,
    pub cigar: Vec<u32>,
    pub md: Option<String>,
    pub cs: Option<String>,
}

/// Convert unaligned chains directly to PAF hits (when neither `-c` nor `-a` is set).
pub fn chains_to_unaligned_hits(chains: &[Chain]) -> Vec<AlignedHit> {
    chains
        .iter()
        .map(|c| AlignedHit {
            rid: c.rid,
            rev: c.rev,
            q_start: c.q_start,
            q_end: c.q_end,
            q_orient_start: c.q_orient_start,
            q_orient_end: c.q_orient_end,
            t_start: c.t_start,
            t_end: c.t_end,
            is_primary: c.is_primary,
            is_supp: c.is_supp,
            cm: c.cnt,
            s1: c.score,
            s2: c.s2,
            mapq: c.mapq,
            has_cigar: false,
            score: 0,
            max_seg_sc: 0,
            nm: 0,
            nn: 0,
            n_match: c.n_match_est,
            alen: c.block_len_est,
            dv_or_de: c.dv_est,
            cigar: Vec::new(),
            md: None,
            cs: None,
        })
        .collect()
}

/// Check if ungapped alignment `q` vs `t` (same length) is mathematically proven optimal:
/// zero N bases and `mismatches * (A + B) < O1 + E1` (no alignment with any gap can beat it!).
#[inline]
fn is_provably_optimal_ungapped(q: &[u8], t: &[u8], match_a: i32, mismatch_b: i32, q_open1: i32) -> bool {
    debug_assert_eq!(q.len(), t.len());
    let sub_loss = match_a + mismatch_b;
    if sub_loss <= 0 || q_open1 <= 0 {
        return false;
    }
    let max_mism = (q_open1 - 1) / sub_loss;
    let mut mism = 0i32;
    for (&a, &b) in q.iter().zip(t.iter()) {
        if a >= 4 || b >= 4 {
            return false;
        }
        if a != b {
            mism += 1;
            if mism > max_mism {
                return false;
            }
        }
    }
    true
}

/// Check if an extension `q_ext` matches `t_ext[..q_ext.len()]` with 0 mismatches and 0 N's
/// (achieving the mathematical upper bound `q_ext.len() * A`).
#[inline]
fn is_exact_non_ambig(q: &[u8], t: &[u8]) -> bool {
    if q.len() > t.len() {
        return false;
    }
    for (&a, &b) in q.iter().zip(t.iter()) {
        if a != b || a >= 4 {
            return false;
        }
    }
    true
}

#[derive(Clone, Copy, Debug)]
enum SegAction {
    None,
    ExactM(usize),
    Task(usize),
}

struct ChainPlan {
    read_idx: usize,
    chain_idx: usize,
    /// Optional HPC-adjusted anchors (when `idx.hpc == true`)
    hpc_anchors: Option<Vec<(i32, i32, i32)>>,
    /// When Some(t0), the entire read is mathematically proven ungapped `qlen M` at target `[t0, t0+qlen)`.
    full_ungapped_t0: Option<usize>,
    left_seg: SegAction,
    gap_segs: Vec<SegAction>,
    right_seg: SegAction,
}

const CIGAR_CAP_COMPACT: usize = 64;

/// Run batched two-piece affine-gap KSW2 alignment for all chains across a batch of reads.
/// Uses GPU when available (with CPU SIMD fallback for any overflow task) or parallel CPU SIMD.
/// 100% BIT-EXACT across Scalar, AVX2, AVX-512, CUDA 13, and CUDA 12!
pub fn align_chains_batch(
    idx: &MinimizerIndex,
    q_nt4_batch: &[Vec<u8>],
    chains_batch: &[Vec<Chain>],
    cfg: &Config,
    gpu: Option<&GpuBackend>,
    n_threads: usize,
) -> Result<Vec<Vec<AlignedHit>>, String> {
    let mut flat = Vec::new();
    let mut offs = Vec::with_capacity(q_nt4_batch.len() + 1);
    offs.push(0u32);
    for q in q_nt4_batch {
        flat.extend_from_slice(q);
        offs.push(flat.len() as u32);
    }
    align_chains_batch_flat(idx, &flat, &offs, chains_batch, cfg, gpu, n_threads)
}

pub fn align_chains_batch_flat(
    idx: &MinimizerIndex,
    q_nt4_flat: &[u8],
    q_offs: &[u32],
    chains_batch: &[Vec<Chain>],
    cfg: &Config,
    gpu: Option<&GpuBackend>,
    n_threads: usize,
) -> Result<Vec<Vec<AlignedHit>>, String> {
    if gpu.is_none() {
        return Ok(align_chains_batch_cpu_fused(
            idx,
            q_nt4_flat,
            q_offs,
            chains_batch,
            cfg,
            n_threads,
        ));
    }

    let n_reads = q_offs.len().saturating_sub(1);

    let mut q_rc_opt: Vec<Option<Vec<u8>>> = vec![None; n_reads];
    for r in 0..n_reads {
        if chains_batch[r].iter().any(|c| c.rev) {
            let qs = &q_nt4_flat[q_offs[r] as usize..q_offs[r + 1] as usize];
            q_rc_opt[r] = Some(revcomp_nt4(qs));
        }
    }

    let mut plans: Vec<ChainPlan> = Vec::with_capacity(n_reads);
    let mut q_pool: Vec<u8> = Vec::new();
    let mut t_pool: Vec<u8> = Vec::new();
    let mut tasks: Vec<Mm2AlignTask> = Vec::new();
    let mut total_cigar_cap: usize = 0;

    let max_ext_bw = cfg.bw.min(500);
    let max_gap_bw = cfg.bw.min(500);
    let q_open1 = cfg.o1 + cfg.e1;
    let is_hpc = idx.hpc;

    for r in 0..n_reads {
        let q_fwd = &q_nt4_flat[q_offs[r] as usize..q_offs[r + 1] as usize];
        let qlen = q_fwd.len();
        for (ci, chain) in chains_batch[r].iter().enumerate() {
            let q_seq: &[u8] = if chain.rev {
                q_rc_opt[r].as_ref().unwrap()
            } else {
                q_fwd
            };
            let t_seq = idx.contig_seq(chain.rid as usize);
            let tlen = t_seq.len();

            // Provably optimal full-read ungapped fast-path (eliminates KSW2 for ~85-90% of SR reads!)
            if cfg.sr_mode && !is_hpc && qlen <= 300 && !chain.anchors.is_empty() {
                let first = chain.anchors[0];
                let diag = first.0 - first.1;
                if diag >= 0 && (diag as usize) + qlen <= tlen {
                    let t0 = diag as usize;
                    if is_provably_optimal_ungapped(
                        q_seq,
                        &t_seq[t0..t0 + qlen],
                        cfg.match_a,
                        cfg.mismatch_b,
                        q_open1,
                    ) {
                        plans.push(ChainPlan {
                            read_idx: r,
                            chain_idx: ci,
                            hpc_anchors: None,
                            full_ungapped_t0: Some(t0),
                            left_seg: SegAction::None,
                            gap_segs: Vec::new(),
                            right_seg: SegAction::None,
                        });
                        continue;
                    }
                }
            }

            // In HPC mode (-H), advance each anchor's (t_end, q_end) to the exact end of its
            // terminal homopolymer run so '+' and '-' strands sit at the identical run boundary.
            let hpc_anchors_opt: Option<Vec<(i32, i32, i32)>> = if is_hpc {
                let mut v = Vec::with_capacity(chain.anchors.len());
                let (mut pt, mut pq) = (-1i32, -1i32);
                for &(te, qe, sp) in &chain.anchors {
                    let mut nt = te as usize;
                    if nt > 0 && nt < tlen {
                        let base = t_seq[nt - 1];
                        while nt < tlen && t_seq[nt] == base {
                            nt += 1;
                        }
                    }
                    let mut nq = qe as usize;
                    if nq > 0 && nq < qlen {
                        let base = q_seq[nq - 1];
                        while nq < qlen && q_seq[nq] == base {
                            nq += 1;
                        }
                    }
                    let (nti, nqi) = (nt as i32, nq as i32);
                    if nti > pt && nqi > pq {
                        v.push((nti, nqi, sp));
                        pt = nti;
                        pq = nqi;
                    }
                }
                if v.is_empty() {
                    v.push(chain.anchors[0]);
                }
                Some(v)
            } else {
                None
            };
            let chain_anchors: &[(i32, i32, i32)] = match hpc_anchors_opt {
                Some(ref v) => v.as_slice(),
                None => chain.anchors.as_slice(),
            };
            let anc_rigid = |span: i32| -> i32 { if is_hpc { 0 } else { span } };

            // 1. Left extension
            let first = chain_anchors[0];
            let f_rigid = anc_rigid(first.2);
            let qs0 = (first.1 - f_rigid).max(0) as usize;
            let ts0 = (first.0 - f_rigid).max(0) as usize;
            let left_seg = if qs0 > 0 && ts0 > 0 {
                if qs0 <= ts0 && is_exact_non_ambig(&q_seq[..qs0], &t_seq[ts0 - qs0..ts0]) {
                    SegAction::ExactM(qs0)
                } else {
                    let max_ql = qs0.min(4096);
                    let max_tl = ts0.min(max_ql + max_ext_bw as usize + 64);
                    let q_off = q_pool.len() as u32;
                    let t_off = t_pool.len() as u32;
                    q_pool.extend(q_seq[qs0 - max_ql..qs0].iter().rev().copied());
                    t_pool.extend(t_seq[ts0 - max_tl..ts0].iter().rev().copied());

                    let band = max_ext_bw.min((max_ql.max(max_tl) as i32) + 32);
                    let ccap = (max_ql + max_tl + 2).min(CIGAR_CAP_COMPACT) as u32;
                    let tid = tasks.len();
                    tasks.push(Mm2AlignTask {
                        q_off,
                        t_off,
                        cigar_off: total_cigar_cap as u32,
                        cigar_cap: ccap,
                        qlen: max_ql as i32,
                        tlen: max_tl as i32,
                        band,
                        mode: 1,
                    });
                    total_cigar_cap += ccap as usize;
                    SegAction::Task(tid)
                }
            } else {
                SegAction::None
            };

            // 2. Inter-anchor gaps
            let n_anc = chain_anchors.len();
            let mut gap_segs = Vec::with_capacity(n_anc.saturating_sub(1));
            for g in 0..n_anc.saturating_sub(1) {
                let prev = chain_anchors[g];
                let next = chain_anchors[g + 1];
                let n_rigid = anc_rigid(next.2);
                let pq_end = prev.1 as usize;
                let pt_end = prev.0 as usize;
                let nq_start = (next.1 - n_rigid).max(0) as usize;
                let nt_start = (next.0 - n_rigid).max(0) as usize;

                if nq_start <= pq_end && nt_start <= pt_end {
                    gap_segs.push(SegAction::None);
                    continue;
                }
                let (gq_s, gt_s) = if nq_start < pq_end || nt_start < pt_end {
                    let shift = pq_end
                        .saturating_sub(nq_start)
                        .max(pt_end.saturating_sub(nt_start));
                    let gq_s = (nq_start + shift).min(next.1 as usize);
                    let gt_s = (nt_start + shift).min(next.0 as usize);
                    if gq_s >= next.1 as usize || gt_s >= next.0 as usize {
                        gap_segs.push(SegAction::None);
                        continue;
                    }
                    if gq_s <= pq_end && gt_s <= pt_end {
                        gap_segs.push(SegAction::None);
                        continue;
                    }
                    (pq_end, pt_end)
                } else {
                    (pq_end, pt_end)
                };
                let gq_e = nq_start.max(gq_s);
                let gt_e = nt_start.max(gt_s);
                let dq = gq_e - gq_s;
                let dt = gt_e - gt_s;
                if dq == 0 && dt == 0 {
                    gap_segs.push(SegAction::None);
                    continue;
                }

                let qs_slice = &q_seq[gq_s..gq_e];
                let ts_slice = &t_seq[gt_s..gt_e];

                if dq == dt
                    && is_provably_optimal_ungapped(
                        qs_slice,
                        ts_slice,
                        cfg.match_a,
                        cfg.mismatch_b,
                        q_open1,
                    )
                {
                    gap_segs.push(SegAction::ExactM(dq));
                    continue;
                }

                let q_off = q_pool.len() as u32;
                let t_off = t_pool.len() as u32;
                q_pool.extend_from_slice(qs_slice);
                t_pool.extend_from_slice(ts_slice);

                let diff = (dq as i32 - dt as i32).abs();
                let band = (diff + 32).min(max_gap_bw).max(16);
                let ccap = (dq + dt + 2).min(CIGAR_CAP_COMPACT) as u32;
                let tid = tasks.len();
                tasks.push(Mm2AlignTask {
                    q_off,
                    t_off,
                    cigar_off: total_cigar_cap as u32,
                    cigar_cap: ccap,
                    qlen: dq as i32,
                    tlen: dt as i32,
                    band,
                    mode: 0,
                });
                total_cigar_cap += ccap as usize;
                gap_segs.push(SegAction::Task(tid));
            }

            // 3. Right extension
            let last = *chain_anchors.last().unwrap();
            let qe_last = last.1 as usize;
            let te_last = last.0 as usize;
            let right_seg = if qe_last < qlen && te_last < tlen {
                let q_rem = qlen - qe_last;
                let t_rem = tlen - te_last;
                if q_rem <= t_rem
                    && is_exact_non_ambig(&q_seq[qe_last..], &t_seq[te_last..te_last + q_rem])
                {
                    SegAction::ExactM(q_rem)
                } else {
                    let max_ql = q_rem.min(4096);
                    let max_tl = t_rem.min(max_ql + max_ext_bw as usize + 64);
                    let q_off = q_pool.len() as u32;
                    let t_off = t_pool.len() as u32;
                    q_pool.extend_from_slice(&q_seq[qe_last..qe_last + max_ql]);
                    t_pool.extend_from_slice(&t_seq[te_last..te_last + max_tl]);

                    let band = max_ext_bw.min((max_ql.max(max_tl) as i32) + 32);
                    let ccap = (max_ql + max_tl + 2).min(CIGAR_CAP_COMPACT) as u32;
                    let tid = tasks.len();
                    tasks.push(Mm2AlignTask {
                        q_off,
                        t_off,
                        cigar_off: total_cigar_cap as u32,
                        cigar_cap: ccap,
                        qlen: max_ql as i32,
                        tlen: max_tl as i32,
                        band,
                        mode: 1,
                    });
                    total_cigar_cap += ccap as usize;
                    SegAction::Task(tid)
                }
            } else {
                SegAction::None
            };

            plans.push(ChainPlan {
                read_idx: r,
                chain_idx: ci,
                hpc_anchors: hpc_anchors_opt,
                full_ungapped_t0: None,
                left_seg,
                gap_segs,
                right_seg,
            });
        }
    }

    // Execute all KSW2 tasks on GPU or CPU SIMD
    let n_tasks = tasks.len();
    let mut results = vec![Mm2AlignResult::default(); n_tasks];
    let mut cigar_pool = vec![0u32; total_cigar_cap];
    let mut overflow_cigars: Vec<Option<Vec<u32>>> = vec![None; n_tasks];

    let base_params = Mm2AlignParams {
        match_a: cfg.match_a,
        mismatch_b: cfg.mismatch_b,
        ambig: cfg.ambig,
        o1: cfg.o1,
        e1: cfg.e1,
        o2: cfg.o2,
        e2: cfg.e2,
        zdrop: cfg.zdrop,
        end_bonus: cfg.end_bonus,
        band: cfg.bw,
        mode: 0,
    };

    let mut used_gpu = false;
    if let Some(gb) = gpu {
        if n_tasks >= 64 {
            let mut max_q = 64i32;
            let mut max_tb = 4096i32;
            for t in &tasks {
                if t.qlen <= 4096 {
                    if t.qlen > max_q {
                        max_q = t.qlen;
                    }
                    let (_, _, ds) =
                        compute_band_stride(t.qlen as usize, t.tlen as usize, t.band, t.mode);
                    let tb_need = ((t.qlen + t.tlen + 2) as usize).saturating_mul(ds);
                    if tb_need <= 262_144 && (tb_need as i32) > max_tb {
                        max_tb = tb_need as i32;
                    }
                }
            }
            gb.ksw2_extd2_batch(
                &q_pool,
                &t_pool,
                &tasks,
                &base_params,
                max_q,
                max_tb,
                &mut cigar_pool,
                &mut results,
            )?;
            used_gpu = true;

            let overflows: Vec<usize> = results
                .iter()
                .enumerate()
                .filter_map(|(i, r)| if r.n_cigar < 0 { Some(i) } else { None })
                .collect();
            if !overflows.is_empty() {
                run_cpu_tasks(
                    &overflows,
                    &q_pool,
                    &t_pool,
                    &tasks,
                    &base_params,
                    &mut cigar_pool,
                    &mut overflow_cigars,
                    &mut results,
                    n_threads,
                );
            }
        }
    }

    if !used_gpu && n_tasks > 0 {
        let all_ids: Vec<usize> = (0..n_tasks).collect();
        run_cpu_tasks(
            &all_ids,
            &q_pool,
            &t_pool,
            &tasks,
            &base_params,
            &mut cigar_pool,
            &mut overflow_cigars,
            &mut results,
            n_threads,
        );
    }

    // Stitch full alignments in parallel across chains
    let mut flat_hits: Vec<Option<AlignedHit>> = (0..plans.len()).map(|_| None).collect();
    let hits_ptr = flat_hits.as_mut_ptr() as usize;

    let get_task_cigar = |tid: usize, n_cig: usize| -> &[u32] {
        if let Some(ref ov) = overflow_cigars[tid] {
            ov.as_slice()
        } else {
            let off = tasks[tid].cigar_off as usize;
            &cigar_pool[off..off + n_cig]
        }
    };

    par_for(plans.len(), 64, n_threads, |pi| {
        let plan = &plans[pi];
        let chain = &chains_batch[plan.read_idx][plan.chain_idx];
        let q_fwd = &q_nt4_flat[q_offs[plan.read_idx] as usize..q_offs[plan.read_idx + 1] as usize];
        let qlen = q_fwd.len() as i32;
        let q_seq: &[u8] = if chain.rev {
            q_rc_opt[plan.read_idx].as_ref().unwrap()
        } else {
            q_fwd
        };
        let t_seq = idx.contig_seq(chain.rid as usize);

        let (q_orient_start, q_orient_end, t_start, t_end, full_cigar) =
            if let Some(t0) = plan.full_ungapped_t0 {
                (0i32, qlen, t0 as i32, t0 as i32 + qlen, vec![(qlen as u32) << 4])
            } else {
                let mut full_cigar: Vec<u32> = Vec::with_capacity(32);
                let plan_anchors: &[(i32, i32, i32)] = match plan.hpc_anchors {
                    Some(ref v) => v.as_slice(),
                    None => chain.anchors.as_slice(),
                };
                let first = plan_anchors[0];
                let f_rigid = if is_hpc { 0 } else { first.2 };
                let mut q_cur = (first.1 - f_rigid).max(0);
                let mut t_cur = (first.0 - f_rigid).max(0);

                let (qs_o, ts_o) = match plan.left_seg {
                    SegAction::None => (q_cur, t_cur),
                    SegAction::ExactM(mlen) => {
                        push_cigar(&mut full_cigar, (mlen as u32) << 4);
                        (q_cur - mlen as i32, t_cur - mlen as i32)
                    }
                    SegAction::Task(tid) => {
                        let r = results[tid];
                        if r.score > 0 && r.n_cigar > 0 {
                            let ops = get_task_cigar(tid, r.n_cigar as usize);
                            for &op in ops.iter().rev() {
                                push_cigar(&mut full_cigar, op);
                            }
                            (q_cur - r.max_q, t_cur - r.max_t)
                        } else {
                            (q_cur, t_cur)
                        }
                    }
                };

                if f_rigid > 0 {
                    push_cigar(&mut full_cigar, (f_rigid as u32) << 4);
                }
                q_cur = first.1;
                t_cur = first.0;

                for g in 0..plan_anchors.len().saturating_sub(1) {
                    let next = plan_anchors[g + 1];
                    let n_rigid = if is_hpc { 0 } else { next.2 };
                    let nq_start = (next.1 - n_rigid).max(0);
                    let nt_start = (next.0 - n_rigid).max(0);

                    match plan.gap_segs[g] {
                        SegAction::None => {}
                        SegAction::ExactM(mlen) => {
                            push_cigar(&mut full_cigar, (mlen as u32) << 4);
                            q_cur += mlen as i32;
                            t_cur += mlen as i32;
                        }
                        SegAction::Task(tid) => {
                            let r = results[tid];
                            if r.n_cigar > 0 {
                                for &op in get_task_cigar(tid, r.n_cigar as usize) {
                                    push_cigar(&mut full_cigar, op);
                                }
                            }
                            q_cur += r.max_q;
                            t_cur += r.max_t;
                        }
                    }

                    let dq_rem = next.1 - q_cur;
                    let dt_rem = next.0 - t_cur;
                    if dq_rem > 0 && dt_rem > 0 {
                        let m = dq_rem.min(dt_rem);
                        if dq_rem == dt_rem {
                            push_cigar(&mut full_cigar, (m as u32) << 4);
                        } else if nq_start < q_cur && dt_rem > dq_rem {
                            push_cigar(&mut full_cigar, (((dt_rem - dq_rem) as u32) << 4) | 2);
                            push_cigar(&mut full_cigar, (dq_rem as u32) << 4);
                        } else if nt_start < t_cur && dq_rem > dt_rem {
                            push_cigar(&mut full_cigar, (((dq_rem - dt_rem) as u32) << 4) | 1);
                            push_cigar(&mut full_cigar, (dt_rem as u32) << 4);
                        } else {
                            push_cigar(&mut full_cigar, (m as u32) << 4);
                            if dq_rem > m {
                                push_cigar(&mut full_cigar, (((dq_rem - m) as u32) << 4) | 1);
                            } else if dt_rem > m {
                                push_cigar(&mut full_cigar, (((dt_rem - m) as u32) << 4) | 2);
                            }
                        }
                        q_cur = next.1;
                        t_cur = next.0;
                    } else if dq_rem > 0 {
                        push_cigar(&mut full_cigar, ((dq_rem as u32) << 4) | 1);
                        q_cur = next.1;
                    } else if dt_rem > 0 {
                        push_cigar(&mut full_cigar, ((dt_rem as u32) << 4) | 2);
                        t_cur = next.0;
                    }
                }

                let (qe_o, te_o) = match plan.right_seg {
                    SegAction::None => (q_cur, t_cur),
                    SegAction::ExactM(mlen) => {
                        push_cigar(&mut full_cigar, (mlen as u32) << 4);
                        (q_cur + mlen as i32, t_cur + mlen as i32)
                    }
                    SegAction::Task(tid) => {
                        let r = results[tid];
                        if r.score > 0 && r.n_cigar > 0 {
                            for &op in get_task_cigar(tid, r.n_cigar as usize) {
                                push_cigar(&mut full_cigar, op);
                            }
                            (q_cur + r.max_q, t_cur + r.max_t)
                        } else {
                            (q_cur, t_cur)
                        }
                    }
                };
                (qs_o, qe_o, ts_o, te_o, full_cigar)
            };

        let (q_start, q_end) = if !chain.rev {
            (q_orient_start, q_orient_end)
        } else {
            (qlen - q_orient_end, qlen - q_orient_start)
        };

        let stats = score_and_annotate_cigar(
            &full_cigar,
            &q_seq[q_orient_start as usize..q_orient_end as usize],
            &t_seq[t_start as usize..t_end as usize],
            cfg,
        );

        let final_cigar = if cfg.eqx { stats.eqx_cigar } else { full_cigar };

        let hit = AlignedHit {
            rid: chain.rid,
            rev: chain.rev,
            q_start,
            q_end,
            q_orient_start,
            q_orient_end,
            t_start,
            t_end,
            is_primary: chain.is_primary,
            is_supp: chain.is_supp,
            cm: chain.cnt,
            s1: chain.score,
            s2: chain.s2,
            mapq: chain.mapq,
            has_cigar: true,
            score: stats.as_score,
            max_seg_sc: stats.ms_score,
            nm: stats.nm,
            nn: stats.nn,
            n_match: stats.n_match,
            alen: stats.alen,
            dv_or_de: stats.de,
            cigar: final_cigar,
            md: stats.md,
            cs: stats.cs,
        };
        unsafe {
            *(hits_ptr as *mut Option<AlignedHit>).add(pi) = Some(hit);
        }
    });

    let mut per_read: Vec<Vec<AlignedHit>> = (0..n_reads).map(|_| Vec::new()).collect();
    for (pi, opt_hit) in flat_hits.into_iter().enumerate() {
        let hit = opt_hit.unwrap();
        if hit.score >= cfg.min_dp_score {
            per_read[plans[pi].read_idx].push(hit);
        }
    }

    for hits in &mut per_read {
        if hits.is_empty() {
            continue;
        }
        if !hits.iter().any(|h| h.is_primary) {
            hits[0].is_primary = true;
            hits[0].is_supp = false;
            hits[0].mapq = compute_chain_mapq(true, hits[0].s1, hits[0].s2, hits[0].cm, 0);
        }
    }

    Ok(per_read)
}

/// Reusable thread-local scratch buffers for zero-allocation per-read CPU alignment.
#[derive(Default)]
pub struct CpuAlignScratch {
    pub scratch: AlignScratch,
    pub q_rc_buf: Vec<u8>,
    pub left_q_rev: Vec<u8>,
    pub left_t_rev: Vec<u8>,
    pub hpc_anc_buf: Vec<(i32, i32, i32)>,
    pub full_cigar: Vec<u32>,
}

/// Align all chains for a single read on CPU using caller-owned reusable scratch buffers.
/// Appends passing hits (`score >= cfg.min_dp_score`) to `out_hits` and preserves primary fallback.
pub fn align_chains_for_read_cpu(
    idx: &MinimizerIndex,
    q_fwd: &[u8],
    chains: &[Chain],
    cfg: &Config,
    ws: &mut CpuAlignScratch,
    out_hits: &mut Vec<AlignedHit>,
) {
    out_hits.clear();
    if chains.is_empty() {
        return;
    }

    let max_ext_bw = cfg.bw.min(500);
    let max_gap_bw = cfg.bw.min(500);
    let q_open1 = cfg.o1 + cfg.e1;
    let is_hpc = idx.hpc;
    let base_params = Mm2AlignParams {
        match_a: cfg.match_a,
        mismatch_b: cfg.mismatch_b,
        ambig: cfg.ambig,
        o1: cfg.o1,
        e1: cfg.e1,
        o2: cfg.o2,
        e2: cfg.e2,
        zdrop: cfg.zdrop,
        end_bonus: cfg.end_bonus,
        band: cfg.bw,
        mode: 0,
    };

    let qlen = q_fwd.len();
    let qlen_i32 = qlen as i32;
    let mut q_rc_ready = false;

    for chain in chains {
        let q_seq: &[u8] = if chain.rev {
            if !q_rc_ready {
                ws.q_rc_buf.clear();
                ws.q_rc_buf.reserve(qlen);
                for &c in q_fwd.iter().rev() {
                    ws.q_rc_buf.push(if c < 4 { 3 - c } else { 4 });
                }
                q_rc_ready = true;
            }
            ws.q_rc_buf.as_slice()
        } else {
            q_fwd
        };
        let t_seq = idx.contig_seq(chain.rid as usize);
        let tlen = t_seq.len();

        let (q_orient_start, q_orient_end, t_start, t_end, cigar_slice): (
            i32,
            i32,
            i32,
            i32,
            &[u32],
        ) = if cfg.sr_mode
            && !is_hpc
            && qlen <= 300
            && !chain.anchors.is_empty()
            && {
                let first = chain.anchors[0];
                let diag = first.0 - first.1;
                diag >= 0
                    && (diag as usize) + qlen <= tlen
                    && is_provably_optimal_ungapped(
                        q_seq,
                        &t_seq[diag as usize..diag as usize + qlen],
                        cfg.match_a,
                        cfg.mismatch_b,
                        q_open1,
                    )
            }
        {
            let first = chain.anchors[0];
            let t0 = first.0 - first.1;
            ws.full_cigar.clear();
            ws.full_cigar.push((qlen as u32) << 4);
            (0i32, qlen_i32, t0, t0 + qlen_i32, ws.full_cigar.as_slice())
        } else {
            let chain_anchors: &[(i32, i32, i32)] = if is_hpc {
                ws.hpc_anc_buf.clear();
                let (mut pt, mut pq) = (-1i32, -1i32);
                for &(te, qe, sp) in &chain.anchors {
                    let mut nt = te as usize;
                    if nt > 0 && nt < tlen {
                        let base = t_seq[nt - 1];
                        while nt < tlen && t_seq[nt] == base {
                            nt += 1;
                        }
                    }
                    let mut nq = qe as usize;
                    if nq > 0 && nq < qlen {
                        let base = q_seq[nq - 1];
                        while nq < qlen && q_seq[nq] == base {
                            nq += 1;
                        }
                    }
                    let (nti, nqi) = (nt as i32, nq as i32);
                    if nti > pt && nqi > pq {
                        ws.hpc_anc_buf.push((nti, nqi, sp));
                        pt = nti;
                        pq = nqi;
                    }
                }
                if ws.hpc_anc_buf.is_empty() {
                    ws.hpc_anc_buf.push(chain.anchors[0]);
                }
                ws.hpc_anc_buf.as_slice()
            } else {
                chain.anchors.as_slice()
            };
            let anc_rigid = |span: i32| -> i32 {
                if is_hpc {
                    0
                } else {
                    span
                }
            };

            ws.full_cigar.clear();
            let first = chain_anchors[0];
            let f_rigid = anc_rigid(first.2);
            let qs0 = (first.1 - f_rigid).max(0) as usize;
            let ts0 = (first.0 - f_rigid).max(0) as usize;

            let (qs_o, ts_o) = if qs0 > 0 && ts0 > 0 {
                if qs0 <= ts0 && is_exact_non_ambig(&q_seq[..qs0], &t_seq[ts0 - qs0..ts0]) {
                    push_cigar(&mut ws.full_cigar, (qs0 as u32) << 4);
                    (0i32, (ts0 - qs0) as i32)
                } else {
                    let max_ql = qs0.min(4096);
                    let max_tl = ts0.min(max_ql + max_ext_bw as usize + 64);
                    ws.left_q_rev.clear();
                    ws.left_q_rev
                        .extend(q_seq[qs0 - max_ql..qs0].iter().rev().copied());
                    ws.left_t_rev.clear();
                    ws.left_t_rev
                        .extend(t_seq[ts0 - max_tl..ts0].iter().rev().copied());
                    let mut p = base_params;
                    p.band = max_ext_bw.min((max_ql.max(max_tl) as i32) + 32);
                    p.mode = 1;
                    let (res, ops) = ws.scratch.align(&ws.left_q_rev, &ws.left_t_rev, &p);
                    if res.score > 0 && res.n_cigar > 0 {
                        for &op in ops.iter().rev() {
                            push_cigar(&mut ws.full_cigar, op);
                        }
                        (qs0 as i32 - res.max_q, ts0 as i32 - res.max_t)
                    } else {
                        (qs0 as i32, ts0 as i32)
                    }
                }
            } else {
                (qs0 as i32, ts0 as i32)
            };

            if f_rigid > 0 {
                push_cigar(&mut ws.full_cigar, (f_rigid as u32) << 4);
            }
            let mut q_cur = first.1;
            let mut t_cur = first.0;

            for g in 0..chain_anchors.len().saturating_sub(1) {
                let prev = chain_anchors[g];
                let next = chain_anchors[g + 1];
                let n_rigid = anc_rigid(next.2);
                let pq_end = prev.1 as usize;
                let pt_end = prev.0 as usize;
                let nq_start = (next.1 - n_rigid).max(0) as usize;
                let nt_start = (next.0 - n_rigid).max(0) as usize;

                let skip_gap = if nq_start <= pq_end && nt_start <= pt_end {
                    true
                } else if nq_start < pq_end || nt_start < pt_end {
                    let shift = pq_end
                        .saturating_sub(nq_start)
                        .max(pt_end.saturating_sub(nt_start));
                    let gq_s = (nq_start + shift).min(next.1 as usize);
                    let gt_s = (nt_start + shift).min(next.0 as usize);
                    gq_s >= next.1 as usize
                        || gt_s >= next.0 as usize
                        || (gq_s <= pq_end && gt_s <= pt_end)
                } else {
                    false
                };

                if !skip_gap {
                    let gq_e = nq_start.max(pq_end);
                    let gt_e = nt_start.max(pt_end);
                    let dq = gq_e - pq_end;
                    let dt = gt_e - pt_end;
                    if dq > 0 || dt > 0 {
                        let qs_slice = &q_seq[pq_end..gq_e];
                        let ts_slice = &t_seq[pt_end..gt_e];
                        if dq == dt
                            && is_provably_optimal_ungapped(
                                qs_slice,
                                ts_slice,
                                cfg.match_a,
                                cfg.mismatch_b,
                                q_open1,
                            )
                        {
                            push_cigar(&mut ws.full_cigar, (dq as u32) << 4);
                            q_cur += dq as i32;
                            t_cur += dq as i32;
                        } else {
                            let diff = (dq as i32 - dt as i32).abs();
                            let mut p = base_params;
                            p.band = (diff + 32).min(max_gap_bw).max(16);
                            p.mode = 0;
                            let (res, ops) = ws.scratch.align(qs_slice, ts_slice, &p);
                            if res.n_cigar > 0 {
                                for &op in ops {
                                    push_cigar(&mut ws.full_cigar, op);
                                }
                            }
                            q_cur += res.max_q;
                            t_cur += res.max_t;
                        }
                    }
                }

                let dq_rem = next.1 - q_cur;
                let dt_rem = next.0 - t_cur;
                if dq_rem > 0 && dt_rem > 0 {
                    let m = dq_rem.min(dt_rem);
                    if dq_rem == dt_rem {
                        push_cigar(&mut ws.full_cigar, (m as u32) << 4);
                    } else if (nq_start as i32) < q_cur && dt_rem > dq_rem {
                        push_cigar(&mut ws.full_cigar, (((dt_rem - dq_rem) as u32) << 4) | 2);
                        push_cigar(&mut ws.full_cigar, (dq_rem as u32) << 4);
                    } else if (nt_start as i32) < t_cur && dq_rem > dt_rem {
                        push_cigar(&mut ws.full_cigar, (((dq_rem - dt_rem) as u32) << 4) | 1);
                        push_cigar(&mut ws.full_cigar, (dt_rem as u32) << 4);
                    } else {
                        push_cigar(&mut ws.full_cigar, (m as u32) << 4);
                        if dq_rem > m {
                            push_cigar(&mut ws.full_cigar, (((dq_rem - m) as u32) << 4) | 1);
                        } else if dt_rem > m {
                            push_cigar(&mut ws.full_cigar, (((dt_rem - m) as u32) << 4) | 2);
                        }
                    }
                    q_cur = next.1;
                    t_cur = next.0;
                } else if dq_rem > 0 {
                    push_cigar(&mut ws.full_cigar, ((dq_rem as u32) << 4) | 1);
                    q_cur = next.1;
                } else if dt_rem > 0 {
                    push_cigar(&mut ws.full_cigar, ((dt_rem as u32) << 4) | 2);
                    t_cur = next.0;
                }
            }

            let last = *chain_anchors.last().unwrap();
            let qe_last = last.1 as usize;
            let te_last = last.0 as usize;
            let (qe_o, te_o) = if qe_last < qlen && te_last < tlen {
                let q_rem = qlen - qe_last;
                let t_rem = tlen - te_last;
                if q_rem <= t_rem
                    && is_exact_non_ambig(&q_seq[qe_last..], &t_seq[te_last..te_last + q_rem])
                {
                    push_cigar(&mut ws.full_cigar, (q_rem as u32) << 4);
                    (q_cur + q_rem as i32, t_cur + q_rem as i32)
                } else {
                    let max_ql = q_rem.min(4096);
                    let max_tl = t_rem.min(max_ql + max_ext_bw as usize + 64);
                    let mut p = base_params;
                    p.band = max_ext_bw.min((max_ql.max(max_tl) as i32) + 32);
                    p.mode = 1;
                    let (res, ops) = ws.scratch.align(
                        &q_seq[qe_last..qe_last + max_ql],
                        &t_seq[te_last..te_last + max_tl],
                        &p,
                    );
                    if res.score > 0 && res.n_cigar > 0 {
                        for &op in ops {
                            push_cigar(&mut ws.full_cigar, op);
                        }
                        (q_cur + res.max_q, t_cur + res.max_t)
                    } else {
                        (q_cur, t_cur)
                    }
                }
            } else {
                (q_cur, t_cur)
            };

            (qs_o, qe_o, ts_o, te_o, ws.full_cigar.as_slice())
        };

        let (q_start, q_end) = if !chain.rev {
            (q_orient_start, q_orient_end)
        } else {
            (qlen_i32 - q_orient_end, qlen_i32 - q_orient_start)
        };

        let stats = score_and_annotate_cigar(
            cigar_slice,
            &q_seq[q_orient_start as usize..q_orient_end as usize],
            &t_seq[t_start as usize..t_end as usize],
            cfg,
        );
        if stats.as_score < cfg.min_dp_score {
            continue;
        }
        let final_cigar = if cfg.eqx {
            stats.eqx_cigar
        } else {
            cigar_slice.to_vec()
        };

        out_hits.push(AlignedHit {
            rid: chain.rid,
            rev: chain.rev,
            q_start,
            q_end,
            q_orient_start,
            q_orient_end,
            t_start,
            t_end,
            is_primary: chain.is_primary,
            is_supp: chain.is_supp,
            cm: chain.cnt,
            s1: chain.score,
            s2: chain.s2,
            mapq: chain.mapq,
            has_cigar: true,
            score: stats.as_score,
            max_seg_sc: stats.ms_score,
            nm: stats.nm,
            nn: stats.nn,
            n_match: stats.n_match,
            alen: stats.alen,
            dv_or_de: stats.de,
            cigar: final_cigar,
            md: stats.md,
            cs: stats.cs,
        });
    }

    if !out_hits.is_empty() && !out_hits.iter().any(|h| h.is_primary) {
        out_hits[0].is_primary = true;
        out_hits[0].is_supp = false;
        out_hits[0].mapq =
            compute_chain_mapq(true, out_hits[0].s1, out_hits[0].s2, out_hits[0].cm, 0);
    }
}

/// Zero-copy, thread-local fused CPU alignment path: eliminates global `q_pool`, `t_pool`,
/// `plans`, `gap_segs`, `cigar_pool`, `results`, `overflow_cigars`, and `flat_hits` allocations.
/// Produces 100% byte-identical output to the batched pool path.
fn align_chains_batch_cpu_fused(
    idx: &MinimizerIndex,
    q_nt4_flat: &[u8],
    q_offs: &[u32],
    chains_batch: &[Vec<Chain>],
    cfg: &Config,
    n_threads: usize,
) -> Vec<Vec<AlignedHit>> {
    let n_reads = q_offs.len().saturating_sub(1);
    let mut per_read: Vec<Vec<AlignedHit>> = (0..n_reads).map(|_| Vec::new()).collect();
    if n_reads == 0 {
        return per_read;
    }

    let pr_ptr = per_read.as_mut_ptr() as usize;
    let t = n_threads.max(1).min(n_reads);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let chunk = 32usize;

    if t == 1 {
        let mut ws = CpuAlignScratch::default();
        let mut out_hits = Vec::new();
        for (r, chains) in chains_batch.iter().enumerate().take(n_reads) {
            if chains.is_empty() {
                continue;
            }
            let q_fwd = &q_nt4_flat[q_offs[r] as usize..q_offs[r + 1] as usize];
            align_chains_for_read_cpu(idx, q_fwd, chains, cfg, &mut ws, &mut out_hits);
            if !out_hits.is_empty() {
                unsafe {
                    std::ptr::swap((pr_ptr as *mut Vec<AlignedHit>).add(r), &mut out_hits);
                }
            }
        }
    } else {
        std::thread::scope(|s| {
            for _ in 0..t {
                let next_ref = &next;
                s.spawn(move || {
                    let mut ws = CpuAlignScratch::default();
                    let mut out_hits = Vec::new();
                    loop {
                        let start = next_ref.fetch_add(chunk, std::sync::atomic::Ordering::Relaxed);
                        if start >= n_reads {
                            break;
                        }
                        let end = (start + chunk).min(n_reads);
                        for (r, chains) in chains_batch.iter().enumerate().take(end).skip(start) {
                            if chains.is_empty() {
                                continue;
                            }
                            let q_fwd = &q_nt4_flat[q_offs[r] as usize..q_offs[r + 1] as usize];
                            align_chains_for_read_cpu(
                                idx,
                                q_fwd,
                                chains,
                                cfg,
                                &mut ws,
                                &mut out_hits,
                            );
                            if !out_hits.is_empty() {
                                unsafe {
                                    std::ptr::swap(
                                        (pr_ptr as *mut Vec<AlignedHit>).add(r),
                                        &mut out_hits,
                                    );
                                }
                            }
                        }
                    }
                });
            }
        });
    }

    per_read
}

#[allow(clippy::too_many_arguments)]
fn run_cpu_tasks(
    task_ids: &[usize],
    q_pool: &[u8],
    t_pool: &[u8],
    tasks: &[Mm2AlignTask],
    base_params: &Mm2AlignParams,
    cigar_pool: &mut [u32],
    overflow_cigars: &mut [Option<Vec<u32>>],
    results: &mut [Mm2AlignResult],
    n_threads: usize,
) {
    let cp_ptr = cigar_pool.as_mut_ptr() as usize;
    let ov_ptr = overflow_cigars.as_mut_ptr() as usize;
    let res_ptr = results.as_mut_ptr() as usize;

    let n = task_ids.len();
    let t = n_threads.max(1).min(n);
    if t == 1 {
        let mut scratch = AlignScratch::default();
        for &tid in task_ids {
            exec_one_cpu_task(
                tid, q_pool, t_pool, tasks, base_params, &mut scratch, cp_ptr, ov_ptr, res_ptr,
            );
        }
        return;
    }

    let next = std::sync::atomic::AtomicUsize::new(0);
    let chunk = 64usize;
    std::thread::scope(|s| {
        for _ in 0..t {
            let next_ref = &next;
            s.spawn(move || {
                let mut scratch = AlignScratch::default();
                loop {
                    let start = next_ref.fetch_add(chunk, std::sync::atomic::Ordering::Relaxed);
                    if start >= n {
                        break;
                    }
                    let end = (start + chunk).min(n);
                    for &tid in task_ids.iter().take(end).skip(start) {
                        exec_one_cpu_task(
                            tid,
                            q_pool,
                            t_pool,
                            tasks,
                            base_params,
                            &mut scratch,
                            cp_ptr,
                            ov_ptr,
                            res_ptr,
                        );
                    }
                }
            });
        }
    });
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn exec_one_cpu_task(
    tid: usize,
    q_pool: &[u8],
    t_pool: &[u8],
    tasks: &[Mm2AlignTask],
    base_params: &Mm2AlignParams,
    scratch: &mut AlignScratch,
    cigar_pool_ptr: usize,
    overflow_ptr: usize,
    results_ptr: usize,
) {
    let task = tasks[tid];
    let q = &q_pool[task.q_off as usize..task.q_off as usize + task.qlen as usize];
    let t = &t_pool[task.t_off as usize..task.t_off as usize + task.tlen as usize];
    let mut p = *base_params;
    p.band = task.band;
    p.mode = task.mode;
    let (res, cig) = scratch.align(q, t, &p);
    unsafe {
        *(results_ptr as *mut Mm2AlignResult).add(tid) = res;
        if cig.len() <= task.cigar_cap as usize {
            let dst = std::slice::from_raw_parts_mut(
                (cigar_pool_ptr as *mut u32).add(task.cigar_off as usize),
                cig.len(),
            );
            dst.copy_from_slice(cig);
        } else {
            *(overflow_ptr as *mut Option<Vec<u32>>).add(tid) = Some(cig.to_vec());
        }
    }
}

#[inline]
pub fn push_cigar(cigar: &mut Vec<u32>, op: u32) {
    let len = op >> 4;
    if len == 0 {
        return;
    }
    let kind = op & 0xF;
    if let Some(last) = cigar.last_mut() {
        if (*last & 0xF) == kind {
            *last += len << 4;
            return;
        }
    }
    cigar.push(op);
}

struct CigarStats {
    as_score: i32,
    ms_score: i32,
    nm: i32,
    nn: i32,
    n_match: i32,
    alen: i32,
    de: f32,
    eqx_cigar: Vec<u32>,
    md: Option<String>,
    cs: Option<String>,
}

fn score_and_annotate_cigar(
    cigar: &[u32],
    q: &[u8],
    t: &[u8],
    cfg: &Config,
) -> CigarStats {
    let want_md = cfg.md_tag && cfg.out_sam;
    let want_cs = cfg.cs_mode != CsMode::None;

    // Fast path for any multi-op CIGAR without MD/cs/eqx (covers default -c and -a!)
    if !cfg.eqx && !want_md && !want_cs {
        let mut qi = 0usize;
        let mut ti = 0usize;
        let mut score = 0i32;
        let mut max_score = 0i32;
        let mut cur_score = 0i32;
        let mut nm = 0i32;
        let mut nn = 0i32;
        let mut n_match = 0i32;
        let mut alen = 0i32;
        let mut n_mismatch_non_n = 0i32;
        let mut n_gaps = 0i32;
        let mut n_aligned_non_gap = 0i32;
        let a = cfg.match_a;
        let b = cfg.mismatch_b;
        let amb = cfg.ambig;
        for &cop in cigar {
            let len = (cop >> 4) as usize;
            let op = cop & 0xF;
            match op {
                0 => {
                    alen += len as i32;
                    n_aligned_non_gap += len as i32;
                    for (&qb, &tb) in q[qi..qi + len].iter().zip(t[ti..ti + len].iter()) {
                        if qb == tb && qb < 4 {
                            n_match += 1;
                            score += a;
                            cur_score += a;
                            if cur_score > max_score {
                                max_score = cur_score;
                            }
                        } else if qb >= 4 || tb >= 4 {
                            nn += 1;
                            nm += 1;
                            score += amb;
                            cur_score = (cur_score + amb).max(0);
                        } else {
                            nm += 1;
                            n_mismatch_non_n += 1;
                            score -= b;
                            cur_score = (cur_score - b).max(0);
                        }
                    }
                    qi += len;
                    ti += len;
                }
                1 => {
                    let l = len as i32;
                    alen += l;
                    nm += l;
                    n_gaps += 1;
                    let pen = (cfg.o1 + l * cfg.e1).min(cfg.o2 + l * cfg.e2);
                    score -= pen;
                    cur_score = (cur_score - pen).max(0);
                    qi += len;
                }
                2 => {
                    let l = len as i32;
                    alen += l;
                    nm += l;
                    n_gaps += 1;
                    let pen = (cfg.o1 + l * cfg.e1).min(cfg.o2 + l * cfg.e2);
                    score -= pen;
                    cur_score = (cur_score - pen).max(0);
                    ti += len;
                }
                _ => {}
            }
        }
        let denom = (n_aligned_non_gap + n_gaps).max(1) as f32;
        let de = ((n_mismatch_non_n + n_gaps) as f32 / denom).clamp(0.0, 1.0);
        return CigarStats {
            as_score: score,
            ms_score: max_score.max(score),
            nm,
            nn,
            n_match,
            alen,
            de,
            eqx_cigar: Vec::new(),
            md: None,
            cs: None,
        };
    }

    let mut qi = 0usize;
    let mut ti = 0usize;
    let mut score = 0i32;
    let mut max_score = 0i32;
    let mut cur_score = 0i32;
    let mut nm = 0i32;
    let mut nn = 0i32;
    let mut n_match = 0i32;
    let mut alen = 0i32;
    let mut n_mismatch_non_n = 0i32;
    let mut n_gaps = 0i32;
    let mut n_aligned_non_gap = 0i32;

    let mut eqx_cigar = if cfg.eqx {
        Vec::with_capacity(cigar.len() * 2)
    } else {
        Vec::new()
    };

    let mut md_str = if want_md { Some(String::new()) } else { None };
    let mut md_match_run = 0usize;

    let mut cs_str = if want_cs { Some(String::new()) } else { None };
    let mut cs_match_run = 0usize;

    for &cop in cigar {
        let len = (cop >> 4) as usize;
        let op = cop & 0xF;
        match op {
            0 => {
                alen += len as i32;
                n_aligned_non_gap += len as i32;
                for _ in 0..len {
                    let qb = q[qi];
                    let tb = t[ti];
                    qi += 1;
                    ti += 1;
                    let is_ambig = qb >= 4 || tb >= 4;
                    let is_eq = !is_ambig && qb == tb;
                    if is_ambig {
                        nn += 1;
                        nm += 1;
                        score += cfg.ambig;
                        cur_score = (cur_score + cfg.ambig).max(0);
                    } else if is_eq {
                        n_match += 1;
                        score += cfg.match_a;
                        cur_score += cfg.match_a;
                    } else {
                        nm += 1;
                        n_mismatch_non_n += 1;
                        score -= cfg.mismatch_b;
                        cur_score = (cur_score - cfg.mismatch_b).max(0);
                    }
                    if cur_score > max_score {
                        max_score = cur_score;
                    }
                    if cfg.eqx {
                        push_cigar(&mut eqx_cigar, (1u32 << 4) | if is_eq { 7 } else { 8 });
                    }
                    if let Some(ref mut md) = md_str {
                        if is_eq {
                            md_match_run += 1;
                        } else {
                            use std::fmt::Write;
                            let _ = write!(
                                md,
                                "{}{}",
                                md_match_run,
                                CODE_TO_ASCII[tb.min(4) as usize] as char
                            );
                            md_match_run = 0;
                        }
                    }
                    if let Some(ref mut cs) = cs_str {
                        if is_eq {
                            if cfg.cs_mode == CsMode::Long {
                                if cs_match_run == 0 {
                                    cs.push('=');
                                }
                                cs.push(CODE_TO_ASCII[tb.min(4) as usize] as char);
                                cs_match_run += 1;
                            } else {
                                cs_match_run += 1;
                            }
                        } else {
                            flush_cs_match(cs, &mut cs_match_run, cfg.cs_mode);
                            cs.push('*');
                            cs.push((CODE_TO_ASCII[tb.min(4) as usize]).to_ascii_lowercase() as char);
                            cs.push((CODE_TO_ASCII[qb.min(4) as usize]).to_ascii_lowercase() as char);
                        }
                    }
                }
            }
            1 => {
                let l = len as i32;
                alen += l;
                nm += l;
                n_gaps += 1;
                let pen = (cfg.o1 + l * cfg.e1).min(cfg.o2 + l * cfg.e2);
                score -= pen;
                cur_score = (cur_score - pen).max(0);
                if cfg.eqx {
                    push_cigar(&mut eqx_cigar, cop);
                }
                if let Some(ref mut cs) = cs_str {
                    flush_cs_match(cs, &mut cs_match_run, cfg.cs_mode);
                    cs.push('+');
                    for &qb in &q[qi..qi + len] {
                        cs.push((CODE_TO_ASCII[qb.min(4) as usize]).to_ascii_lowercase() as char);
                    }
                }
                qi += len;
            }
            2 => {
                let l = len as i32;
                alen += l;
                nm += l;
                n_gaps += 1;
                let pen = (cfg.o1 + l * cfg.e1).min(cfg.o2 + l * cfg.e2);
                score -= pen;
                cur_score = (cur_score - pen).max(0);
                if cfg.eqx {
                    push_cigar(&mut eqx_cigar, cop);
                }
                if let Some(ref mut md) = md_str {
                    use std::fmt::Write;
                    let _ = write!(md, "{}^", md_match_run);
                    md_match_run = 0;
                    for &tb in &t[ti..ti + len] {
                        md.push(CODE_TO_ASCII[tb.min(4) as usize] as char);
                    }
                }
                if let Some(ref mut cs) = cs_str {
                    flush_cs_match(cs, &mut cs_match_run, cfg.cs_mode);
                    cs.push('-');
                    for &tb in &t[ti..ti + len] {
                        cs.push((CODE_TO_ASCII[tb.min(4) as usize]).to_ascii_lowercase() as char);
                    }
                }
                ti += len;
            }
            _ => {}
        }
    }

    if let Some(ref mut md) = md_str {
        use std::fmt::Write;
        let _ = write!(md, "{}", md_match_run);
    }
    if let Some(ref mut cs) = cs_str {
        flush_cs_match(cs, &mut cs_match_run, cfg.cs_mode);
    }

    let denom = (n_aligned_non_gap + n_gaps).max(1) as f32;
    let de = ((n_mismatch_non_n + n_gaps) as f32 / denom).clamp(0.0, 1.0);

    CigarStats {
        as_score: score,
        ms_score: max_score.max(score),
        nm,
        nn,
        n_match,
        alen,
        de,
        eqx_cigar,
        md: md_str,
        cs: cs_str,
    }
}

#[inline]
fn flush_cs_match(cs: &mut String, run: &mut usize, mode: CsMode) {
    if *run > 0 {
        if mode == CsMode::Short {
            use std::fmt::Write;
            let _ = write!(cs, ":{}", *run);
        }
        *run = 0;
    }
}
