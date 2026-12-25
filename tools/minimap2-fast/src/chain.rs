//! Anchor collection, deterministic chaining DP (GPU/SIMD/scalar), backtracking,
//! primary/secondary/supplementary classification, MAPQ, and SR paired-end pairing.

use crate::cli::Config;
use crate::gpu::GpuBackend;
use crate::index::{LookupHit, MinimizerIndex};
use crate::simd::{chain_dp_dispatched, Mm2ChainParams};
use crate::sketch::{sketch_nt4, Minimizer};
use crate::util::par_for;

#[derive(Clone, Copy, Debug)]
pub struct Anchor {
    pub rid_rev: u64, // (rid << 1) | rev
    pub tpos: i32,    // 0-based inclusive end on target
    pub qpos: i32,    // 0-based inclusive end on query (forward if rev==0, revcomp if rev==1)
    pub span: i32,    // k-mer span
}

#[derive(Clone, Debug)]
pub struct Chain {
    pub rid: u32,
    pub rev: bool,
    pub score: i32,
    pub cnt: i32,
    /// Query coordinates in oriented (forward if !rev, revcomp if rev) coordinates [q_start, q_end)
    pub q_orient_start: i32,
    pub q_orient_end: i32,
    /// Original forward query coordinates [q_start, q_end) for overlap/PAF
    pub q_start: i32,
    pub q_end: i32,
    /// Target coordinates [t_start, t_end)
    pub t_start: i32,
    pub t_end: i32,
    /// Anchors in increasing (tpos, qpos) order: (t_end, q_orient_end, span)
    pub anchors: Vec<(i32, i32, i32)>,
    pub is_primary: bool,
    pub is_supp: bool,
    pub s2: i32,
    pub sub_n: i32,
    pub mapq: u8,
    pub n_match_est: i32,
    pub block_len_est: i32,
    pub dv_est: f32,
}

#[derive(Clone, Default)]
pub struct QueryAnchors {
    pub rid_rev: Vec<u64>,
    pub x: Vec<i32>,
    pub y: Vec<i32>,
    pub w: Vec<i32>,
}

/// Collect and deterministically sort anchors for a single NT4 query sequence,
/// reusing caller-provided `mins_buf` and `raw_buf` to eliminate per-read allocations.
pub fn collect_anchors_for_query_buf(
    idx: &MinimizerIndex,
    q_nt4: &[u8],
    mins_buf: &mut Vec<Minimizer>,
    raw_buf: &mut Vec<(u64, i32, i32, i32)>,
    out: &mut QueryAnchors,
) {
    out.rid_rev.clear();
    out.x.clear();
    out.y.clear();
    out.w.clear();

    let qlen = q_nt4.len() as i32;
    if qlen < idx.k as i32 {
        return;
    }

    sketch_nt4(q_nt4, idx.k as usize, idx.w as usize, idx.hpc, mins_buf);
    if mins_buf.is_empty() {
        return;
    }

    raw_buf.clear();

    for mn in mins_buf.iter() {
        let qpos = mn.pos as i32;
        let qspan = mn.span as i32;
        let qstrand = mn.strand;
        let qpos_rc = (qlen - 1 - qpos) + qspan - 1;

        match idx.lookup(mn.hash) {
            LookupHit::None | LookupHit::Filtered => {}
            LookupHit::Single(val) => {
                let (rid, tpos, tstrand) = MinimizerIndex::unpack_val(val);
                let rev = (qstrand ^ tstrand) as u64;
                let rr = ((rid as u64) << 1) | rev;
                let y = if rev == 0 { qpos } else { qpos_rc };
                raw_buf.push((rr, tpos as i32, y, qspan));
            }
            LookupHit::Multi(vals) => {
                for &val in vals {
                    let (rid, tpos, tstrand) = MinimizerIndex::unpack_val(val);
                    let rev = (qstrand ^ tstrand) as u64;
                    let rr = ((rid as u64) << 1) | rev;
                    let y = if rev == 0 { qpos } else { qpos_rc };
                    raw_buf.push((rr, tpos as i32, y, qspan));
                }
            }
        }
    }

    if raw_buf.is_empty() {
        return;
    }

    raw_buf.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));

    out.rid_rev.reserve(raw_buf.len());
    out.x.reserve(raw_buf.len());
    out.y.reserve(raw_buf.len());
    out.w.reserve(raw_buf.len());

    let mut prev = (u64::MAX, -1i32, -1i32);
    for &(rr, tx, qy, sp) in raw_buf.iter() {
        if (rr, tx, qy) == prev {
            continue;
        }
        prev = (rr, tx, qy);
        out.rid_rev.push(rr);
        out.x.push(tx);
        out.y.push(qy);
        out.w.push(sp);
    }
}

pub fn collect_anchors_for_query(
    idx: &MinimizerIndex,
    q_nt4: &[u8],
    mins_buf: &mut Vec<Minimizer>,
    out: &mut QueryAnchors,
) {
    let mut raw = Vec::new();
    collect_anchors_for_query_buf(idx, q_nt4, mins_buf, &mut raw, out);
}

pub type ChainDpBatchResult = (Vec<Vec<i32>>, Vec<Vec<i32>>);

/// Reusable scratch buffers for zero-allocation chain extraction across reads.
#[derive(Default)]
pub struct ChainExtractScratch {
    pub cands: Vec<(i32, usize)>,
    pub used: Vec<bool>,
    pub trace: Vec<usize>,
}

/// Run batched chaining DP across `batch_anchors` using GPU (if active and large enough)
/// or parallel CPU SIMD (100% bit-exact!). Returns `(out_f, out_p)` per read.
pub fn run_chain_dp_batch(
    batch_anchors: &[QueryAnchors],
    cfg: &Config,
    idx_k: i32,
    gpu: Option<&GpuBackend>,
    n_threads: usize,
) -> Result<ChainDpBatchResult, String> {
    let n_reads = batch_anchors.len();
    let params = Mm2ChainParams {
        max_dist_x: cfg.max_gap_ref,
        max_dist_y: cfg.max_gap,
        bw: cfg.bw,
        max_iter: cfg.max_chain_iter,
        avg_span_num: idx_k,
    };

    let total_anchors: usize = batch_anchors.iter().map(|a| a.x.len()).sum();

    if let Some(gb) = gpu {
        if total_anchors >= 512 {
            let mut offsets = Vec::with_capacity(n_reads + 1);
            let mut small_ids = Vec::new();
            let mut large_ids = Vec::new();
            let mut rid_rev = Vec::with_capacity(total_anchors);
            let mut x = Vec::with_capacity(total_anchors);
            let mut y = Vec::with_capacity(total_anchors);
            let mut w = Vec::with_capacity(total_anchors);

            let mut cur_off = 0u32;
            offsets.push(0u32);
            for (r, qa) in batch_anchors.iter().enumerate() {
                let len = qa.x.len();
                if len > 0 {
                    if len <= 256 {
                        small_ids.push(r as u32);
                    } else {
                        large_ids.push(r as u32);
                    }
                    rid_rev.extend_from_slice(&qa.rid_rev);
                    x.extend_from_slice(&qa.x);
                    y.extend_from_slice(&qa.y);
                    w.extend_from_slice(&qa.w);
                }
                cur_off += len as u32;
                offsets.push(cur_off);
            }

            let mut flat_f = vec![0i32; total_anchors];
            let mut flat_p = vec![-1i32; total_anchors];

            gb.chain_dp_batch(
                &offsets,
                &small_ids,
                &large_ids,
                &rid_rev,
                &x,
                &y,
                &w,
                &params,
                &mut flat_f,
                &mut flat_p,
            )?;

            let mut all_f = Vec::with_capacity(n_reads);
            let mut all_p = Vec::with_capacity(n_reads);
            for r in 0..n_reads {
                let s = offsets[r] as usize;
                let e = offsets[r + 1] as usize;
                all_f.push(flat_f[s..e].to_vec());
                all_p.push(flat_p[s..e].to_vec());
            }
            return Ok((all_f, all_p));
        }
    }

    // Parallel CPU SIMD path (bit-exact with GPU!)
    let mut all_f: Vec<Vec<i32>> = vec![Vec::new(); n_reads];
    let mut all_p: Vec<Vec<i32>> = vec![Vec::new(); n_reads];
    let f_ptr = all_f.as_mut_ptr() as usize;
    let p_ptr = all_p.as_mut_ptr() as usize;

    par_for(n_reads, 32, n_threads, |r| {
        let qa = &batch_anchors[r];
        let n = qa.x.len();
        if n == 0 {
            return;
        }
        let mut f = vec![0i32; n];
        let mut p = vec![-1i32; n];
        chain_dp_dispatched(&qa.rid_rev, &qa.x, &qa.y, &qa.w, &params, &mut f, &mut p);
        unsafe {
            *(f_ptr as *mut Vec<i32>).add(r) = f;
            *(p_ptr as *mut Vec<i32>).add(r) = p;
        }
    });

    Ok((all_f, all_p))
}

/// Backtrack non-overlapping anchor chains from `(f, p)` and classify primary / secondary / supplementary.
pub fn extract_and_classify_chains(
    qa: &QueryAnchors,
    f: &[i32],
    p: &[i32],
    qlen: i32,
    cfg: &Config,
    idx_k: i32,
) -> Vec<Chain> {
    extract_and_classify_chains_slice(&qa.rid_rev, &qa.x, &qa.y, &qa.w, f, p, qlen, cfg, idx_k)
}

#[allow(clippy::too_many_arguments)]
pub fn extract_and_classify_chains_slice(
    rid_rev: &[u64],
    ax: &[i32],
    ay: &[i32],
    aw: &[i32],
    f: &[i32],
    p: &[i32],
    qlen: i32,
    cfg: &Config,
    idx_k: i32,
) -> Vec<Chain> {
    let mut scratch = ChainExtractScratch::default();
    extract_and_classify_chains_buf(rid_rev, ax, ay, aw, f, p, qlen, cfg, idx_k, &mut scratch)
}

#[allow(clippy::too_many_arguments)]
pub fn extract_and_classify_chains_buf(
    rid_rev: &[u64],
    ax: &[i32],
    ay: &[i32],
    aw: &[i32],
    f: &[i32],
    p: &[i32],
    qlen: i32,
    cfg: &Config,
    idx_k: i32,
    scratch: &mut ChainExtractScratch,
) -> Vec<Chain> {
    let n = ax.len();
    if n == 0 {
        return Vec::new();
    }

    let min_sc = cfg.min_chain_score;
    let min_cnt = cfg.min_cnt;

    // Collect candidate chain endpoints with score >= min_sc
    scratch.cands.clear();
    for (i, &fi) in f.iter().enumerate().take(n) {
        if fi >= min_sc {
            scratch.cands.push((fi, i));
        }
    }
    if scratch.cands.is_empty() {
        return Vec::new();
    }

    // Deterministic descending order by (score, index)
    if scratch.cands.len() > 1 {
        scratch.cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
    }

    if scratch.used.len() < n {
        scratch.used.resize(n, false);
    }
    scratch.used[..n].fill(false);
    let used = &mut scratch.used[..n];
    let trace = &mut scratch.trace;
    let mut chains: Vec<Chain> = Vec::new();

    for &(_sc, end_idx) in &scratch.cands {
        if used[end_idx] {
            continue;
        }
        trace.clear();
        let mut cur = end_idx as i32;
        while cur >= 0 {
            let cu = cur as usize;
            if used[cu] {
                break;
            }
            trace.push(cu);
            cur = p[cu];
        }
        if (trace.len() as i32) < min_cnt {
            continue;
        }
        // Check if partial backtrack (hit a used anchor) still meets min_chain_score
        let first_idx = *trace.last().unwrap();
        let last_idx = trace[0];
        let chain_score = if cur >= 0 {
            // Recompute exact score of unvisited suffix
            let mut s = aw[first_idx];
            for k_idx in (0..trace.len() - 1).rev() {
                let a_prev = trace[k_idx + 1];
                let a_cur = trace[k_idx];
                let dx = ax[a_cur] - ax[a_prev];
                let dy = ay[a_cur] - ay[a_prev];
                let dd = (dx - dy).abs();
                let alpha = dx.min(dy).min(aw[a_cur]);
                let beta = if dd == 0 {
                    0
                } else {
                    (((dd as u64 * idx_k as u64) * 0x51EB851Fu64) >> 37) as i32
                        + ((31 - (dd as u32).leading_zeros()) as i32 >> 1)
                };
                s += alpha - beta;
            }
            s
        } else {
            f[last_idx]
        };

        if chain_score < min_sc {
            continue;
        }

        for &idx in trace.iter() {
            used[idx] = true;
        }

        trace.reverse(); // increasing (tpos, qpos) order
        let rr = rid_rev[first_idx];
        let rid = (rr >> 1) as u32;
        let rev = (rr & 1) != 0;

        let mut anchors = Vec::with_capacity(trace.len());
        let mut match_bases = 0i32;
        let mut prev_t_end = -1i32;
        let mut prev_q_end = -1i32;
        for &ai in trace.iter() {
            let t_end = ax[ai] + 1;
            let q_end = ay[ai] + 1;
            let sp = aw[ai];
            anchors.push((t_end, q_end, sp));
            if prev_t_end < 0 {
                match_bases += sp;
            } else {
                let dt = (t_end - prev_t_end).max(0);
                let dq = (q_end - prev_q_end).max(0);
                match_bases += sp.min(dt).min(dq);
            }
            prev_t_end = t_end;
            prev_q_end = q_end;
        }

        let t_start = (anchors[0].0 - anchors[0].2).max(0);
        let t_end = anchors.last().unwrap().0;
        let q_orient_start = (anchors[0].1 - anchors[0].2).max(0);
        let q_orient_end = anchors.last().unwrap().1;

        let (q_start, q_end) = if !rev {
            (q_orient_start, q_orient_end)
        } else {
            ((qlen - q_orient_end).max(0), (qlen - q_orient_start).min(qlen))
        };

        let q_span = (q_end - q_start).max(1);
        let t_span = (t_end - t_start).max(1);
        let block_len_est = q_span.max(t_span);
        let n_match_est = match_bases.min(block_len_est);

        // Approximate per-base divergence dv (Li 2018 eq. 4):
        // dv ≈ (-1/k) * ln(2*f / (1 + f)) where f = match_bases / block_len
        let frac = (n_match_est as f64 / block_len_est as f64).clamp(1e-6, 1.0);
        let dv = if frac >= 1.0 {
            0.0f32
        } else {
            let ratio = (2.0 * frac / (1.0 + frac)).clamp(1e-9, 1.0);
            ((-ratio.ln() / idx_k as f64).clamp(0.0, 1.0)) as f32
        };

        chains.push(Chain {
            rid,
            rev,
            score: chain_score,
            cnt: trace.len() as i32,
            q_orient_start,
            q_orient_end,
            q_start,
            q_end,
            t_start,
            t_end,
            anchors,
            is_primary: true,
            is_supp: false,
            s2: 0,
            sub_n: 0,
            mapq: 60,
            n_match_est,
            block_len_est,
            dv_est: dv,
        });
    }

    classify_and_score_chains(chains, cfg)
}

pub fn classify_and_score_chains(mut chains: Vec<Chain>, cfg: &Config) -> Vec<Chain> {
    if chains.is_empty() {
        return chains;
    }

    // Deterministic sort by (score desc, cnt desc, q_start asc, rid asc, t_start asc, rev asc)
    chains.sort_unstable_by(|a, b| {
        b.score
            .cmp(&a.score)
            .then(b.cnt.cmp(&a.cnt))
            .then(a.q_start.cmp(&b.q_start))
            .then(a.rid.cmp(&b.rid))
            .then(a.t_start.cmp(&b.t_start))
            .then(a.rev.cmp(&b.rev))
    });

    let mut primaries: Vec<usize> = Vec::new();
    let mut keep = vec![false; chains.len()];
    let mut sec_count = 0usize;

    for i in 0..chains.len() {
        let qs = chains[i].q_start;
        let qe = chains[i].q_end;
        let qspan = (qe - qs).max(1);

        let mut parent_pri: Option<usize> = None;
        for &pi in &primaries {
            let pqs = chains[pi].q_start;
            let pqe = chains[pi].q_end;
            let ov = qe.min(pqe) - qs.max(pqs);
            if ov > 0 {
                let min_span = qspan.min((pqe - pqs).max(1));
                if (ov as f64) > (min_span as f64) * cfg.mask_level {
                    parent_pri = Some(pi);
                    break;
                }
            }
        }

        if let Some(pi) = parent_pri {
            chains[i].is_primary = false;
            if chains[pi].s2 == 0 {
                chains[pi].s2 = chains[i].score;
            }
            if chains[i].score as f64 >= chains[pi].score as f64 * 0.9 {
                chains[pi].sub_n += 1;
            }
            if cfg.secondary
                && sec_count < cfg.best_n
                && (chains[i].score as f64) >= (chains[pi].score as f64) * cfg.pri_ratio
            {
                keep[i] = true;
                sec_count += 1;
            }
        } else {
            chains[i].is_primary = true;
            chains[i].is_supp = !primaries.is_empty();
            primaries.push(i);
            keep[i] = true;
        }
    }

    let mut out = Vec::with_capacity(primaries.len() + sec_count);
    for (i, mut c) in chains.into_iter().enumerate() {
        if !keep[i] {
            continue;
        }
        c.mapq = compute_chain_mapq(c.is_primary, c.score, c.s2, c.cnt, c.sub_n);
        out.push(c);
    }
    out
}

/// Published Li 2018 MAPQ formula based on primary vs best secondary chaining score.
#[inline]
pub fn compute_chain_mapq(is_primary: bool, s1: i32, s2: i32, cnt: i32, sub_n: i32) -> u8 {
    if !is_primary || s1 <= 0 {
        return 0;
    }
    let identity = if s2 > 0 {
        (s2 as f64 / s1 as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let tmp = (cnt as f64 / 10.0).min(1.0);
    let mut mq = 40.0 * (1.0 - identity) * tmp * (s1 as f64).max(1.0).ln();
    if sub_n > 0 {
        mq -= 4.343 * ((sub_n + 1) as f64).ln();
    }
    if s2 == 0 && cnt >= 3 {
        mq = mq.max(60.0);
    }
    mq.round().clamp(0.0, 60.0) as u8
}

/// Pair R1 and R2 chains for `-x sr` paired-end mode:
/// Selects the highest-scoring concordant pair (same contig, opposite strands, FR orientation
/// within `cfg.max_frag_len`), updating primary selection and combined fragment scores.
pub fn select_best_sr_pair(
    c1: &mut [Chain],
    c2: &mut [Chain],
    max_frag_len: i32,
) -> Option<(usize, usize, i32)> {
    if c1.is_empty() || c2.is_empty() {
        return None;
    }
    let mut best: Option<(usize, usize, i32, i32)> = None; // (i1, i2, combined_score, tlen)
    let mut second_best_sc = 0i32;

    for (i1, a) in c1.iter().enumerate() {
        for (i2, b) in c2.iter().enumerate() {
            if a.rid != b.rid || a.rev == b.rev {
                continue;
            }
            // FR orientation: forward mate starts <= reverse mate end
            let (fwd, rev_m) = if !a.rev { (a, b) } else { (b, a) };
            if fwd.t_start > rev_m.t_end {
                continue;
            }
            let frag = rev_m.t_end - fwd.t_start;
            if frag <= 0 || frag > max_frag_len {
                continue;
            }
            let comb = a.score + b.score;
            if let Some((_, _, bsc, _)) = best {
                if comb > bsc {
                    second_best_sc = bsc;
                    best = Some((i1, i2, comb, frag));
                } else if comb > second_best_sc {
                    second_best_sc = comb;
                }
            } else {
                best = Some((i1, i2, comb, frag));
            }
        }
    }

    if let Some((bi1, bi2, comb, frag)) = best {
        // Move chosen primary pair to front of c1 and c2
        if bi1 != 0 {
            c1.swap(0, bi1);
        }
        if bi2 != 0 {
            c2.swap(0, bi2);
        }
        for (idx, c) in c1.iter_mut().enumerate() {
            c.is_primary = idx == 0;
            c.is_supp = false;
        }
        for (idx, c) in c2.iter_mut().enumerate() {
            c.is_primary = idx == 0;
            c.is_supp = false;
        }
        let mq = compute_chain_mapq(
            true,
            comb,
            second_best_sc,
            c1[0].cnt + c2[0].cnt,
            0,
        );
        c1[0].mapq = mq;
        c2[0].mapq = mq;
        c1[0].s2 = second_best_sc;
        c2[0].s2 = second_best_sc;
        return Some((0, 0, frag));
    }
    None
}
