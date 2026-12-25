use crate::fasta::Contig;
use crate::hmm::Profile;
use crate::output::Hit;
use crate::pipeline::{evaluate_candidate_window, verify_ssv_diag, WorkerScratch};
use crate::simd::{ssv1_scan, ssv2_scan, SimdIsa};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Block size for chunk-parallel SSV scanning (~256 kbp so a single 4.6 Mbp chromosome
/// splits into 36+ independent parallel tasks across 16 threads with zero contention).
const BLOCK_LEN: usize = 262_144;
const SIMD_SUBBLOCK: usize = 256;

struct ScanJob {
    contig_idx: usize,
    is_rev: bool,
    block_start: usize,
    block_end: usize,
}

#[derive(Clone)]
struct CandidateWindow {
    model_idx: usize,
    contig_idx: usize,
    is_rev: bool,
    start: usize,
    end: usize,
}

/// Prepare padded 1-base sequence, dinucleotide sequence, and compact ambiguous-base
/// sub-block flags (1 byte per SIMD_SUBBLOCK=256 bases, ~1 KB vs 1 MB prefix-sum array)
/// for a contig block on either strand, padded on both sides by `max_m` sentinels (`5`).
#[allow(clippy::too_many_arguments)]
fn prepare_block_buffers(
    enc_fwd: &[u8],
    block_start: usize,
    block_end: usize,
    is_rev: bool,
    max_m: usize,
    seq_pad: &mut Vec<u8>,
    seq_di: &mut Vec<u8>,
    ambig_sub: &mut Vec<u8>,
) {
    let l = block_end - block_start;
    let pad_left = max_m;
    let pad_right = max_m + 64;
    let total = pad_left + l + pad_right;

    seq_pad.clear();
    seq_pad.resize(pad_left, 5);
    if !is_rev {
        seq_pad.extend_from_slice(&enc_fwd[block_start..block_end]);
    } else {
        let flen = enc_fwd.len();
        let src = &enc_fwd[flen - block_end..flen - block_start];
        seq_pad.extend(src.iter().rev().map(|&b| if b < 4 { 3 - b } else { 4 }));
    }
    seq_pad.resize(total, 5);

    seq_di.resize(total, 0);
    let n_sub = total.div_ceil(SIMD_SUBBLOCK);
    ambig_sub.clear();
    ambig_sub.resize(n_sub, 0);

    for (sb, flag) in ambig_sub.iter_mut().enumerate() {
        let s0 = sb * SIMD_SUBBLOCK;
        let s1 = (s0 + SIMD_SUBBLOCK).min(total);
        let mut any_amb = 0u8;
        for i in s0..s1 {
            let b0 = seq_pad[i];
            let b1 = if i + 1 < total { seq_pad[i + 1] } else { 5 };
            if b0 < 4 && b1 < 4 {
                seq_di[i] = (b0 << 2) | b1;
            } else {
                seq_di[i] = 0;
                any_amb = 1;
            }
        }
        *flag = any_amb;
    }
}

#[inline]
fn range_has_ambig(ambig_sub: &[u8], start: usize, end: usize) -> bool {
    if start >= end {
        return false;
    }
    let b0 = start / SIMD_SUBBLOCK;
    let b1 = (end - 1) / SIMD_SUBBLOCK;
    let hi = (b1 + 1).min(ambig_sub.len());
    for &f in &ambig_sub[b0..hi] {
        if f != 0 {
            return true;
        }
    }
    false
}

/// Run SSV scan for one profile on one prepared block, returning global strand-relative
/// candidate intervals `[win_start, win_end)`.
#[allow(clippy::too_many_arguments)]
fn ssv_scan_block_for_profile(
    profile: &Profile,
    isa: SimdIsa,
    block_start: usize,
    block_len: usize,
    strand_len: usize,
    max_m: usize,
    seq_pad: &[u8],
    seq_di: &[u8],
    ambig_sub: &[u8],
    diag_buf: &mut Vec<i32>,
) -> Vec<(usize, usize)> {
    let m = profile.m_len;
    if block_len == 0 || m == 0 {
        return Vec::new();
    }
    // Slice offset so seq[0] of block sits at offset (m - 1) in `local_pad`
    let base_off = max_m - (m - 1);
    let local_pad = &seq_pad[base_off..];
    let local_di = &seq_di[base_off..];

    let num_diags = block_len + m - 1;
    if diag_buf.len() < 4096 {
        diag_buf.resize(4096, 0);
    }

    let mut raw_spans: Vec<(usize, usize)> = Vec::new();
    let pad_flank = 128usize;

    let run_exact_range = |d_lo: usize, d_hi: usize, buf: &mut Vec<i32>, spans: &mut Vec<(usize, usize)>| {
        if d_lo >= d_hi {
            return;
        }
        let mut cur = d_lo;
        while cur < d_hi {
            let chunk_hi = (cur + 8192).min(d_hi);
            let n = ssv1_scan(
                isa,
                local_pad,
                cur,
                chunk_hi,
                &profile.ssv_lut1,
                m,
                profile.ssv_thr1_s,
                buf,
            );
            let count = n.min(buf.len());
            for &diag in &buf[..count] {
                if let Some((s0, e0)) = verify_ssv_diag(profile, local_pad, diag as usize, block_len) {
                    spans.push((block_start + s0, block_start + e0));
                }
            }
            if n > buf.len() {
                for d in cur..chunk_hi {
                    if let Some((s0, e0)) = verify_ssv_diag(profile, local_pad, d, block_len) {
                        spans.push((block_start + s0, block_start + e0));
                    }
                }
            }
            cur = chunk_hi;
        }
    };

    if !profile.use_2step || block_len < m + SIMD_SUBBLOCK {
        run_exact_range(0, num_diags, diag_buf, &mut raw_spans);
    } else {
        let interior_start = m;
        let interior_end = block_len;
        run_exact_range(0, interior_start.min(num_diags), diag_buf, &mut raw_spans);

        let mut d = interior_start;
        while d < interior_end {
            let d_hi = (d + SIMD_SUBBLOCK * 16).min(interior_end);
            let span_end = (base_off + d_hi + m).min(seq_pad.len());
            if !range_has_ambig(ambig_sub, base_off + d, span_end) {
                let n = ssv2_scan(
                    isa,
                    local_di,
                    d,
                    d_hi,
                    &profile.ssv_lut2,
                    profile.ssv_n_pairs,
                    profile.ssv_thr2_s,
                    diag_buf,
                );
                let count = n.min(diag_buf.len());
                for &diag in &diag_buf[..count] {
                    if let Some((s0, e0)) =
                        verify_ssv_diag(profile, local_pad, diag as usize, block_len)
                    {
                        raw_spans.push((block_start + s0, block_start + e0));
                    }
                }
                if n > diag_buf.len() {
                    for dd in d..d_hi {
                        if let Some((s0, e0)) = verify_ssv_diag(profile, local_pad, dd, block_len) {
                            raw_spans.push((block_start + s0, block_start + e0));
                        }
                    }
                }
            } else {
                let mut sd = d;
                while sd < d_hi {
                    let sd_hi = (sd + SIMD_SUBBLOCK).min(d_hi);
                    let sub_end = (base_off + sd_hi + m).min(seq_pad.len());
                    if !range_has_ambig(ambig_sub, base_off + sd, sub_end) {
                        let n = ssv2_scan(
                            isa,
                            local_di,
                            sd,
                            sd_hi,
                            &profile.ssv_lut2,
                            profile.ssv_n_pairs,
                            profile.ssv_thr2_s,
                            diag_buf,
                        );
                        let count = n.min(diag_buf.len());
                        for &diag in &diag_buf[..count] {
                            if let Some((s0, e0)) =
                                verify_ssv_diag(profile, local_pad, diag as usize, block_len)
                            {
                                raw_spans.push((block_start + s0, block_start + e0));
                            }
                        }
                    } else {
                        run_exact_range(sd, sd_hi, diag_buf, &mut raw_spans);
                    }
                    sd = sd_hi;
                }
            }
            d = d_hi;
        }

        if interior_end < num_diags {
            run_exact_range(interior_end, num_diags, diag_buf, &mut raw_spans);
        }
    }

    if raw_spans.is_empty() {
        return Vec::new();
    }

    raw_spans.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (s, e) in raw_spans {
        let ws = s.saturating_sub(pad_flank);
        let we = (e + pad_flank).min(strand_len);
        if let Some(last) = merged.last_mut() {
            if ws <= last.1 {
                last.1 = last.1.max(we);
                continue;
            }
        }
        merged.push((ws, we));
    }
    merged
}

/// Deterministic, lock-free parallel scanner across all contigs (both strands) and HMM models.
pub fn scan_all(
    contigs: &[Contig],
    profiles: &[Profile],
    threads: usize,
    z_space: f64,
    evalue_cutoff: f64,
) -> Vec<Hit> {
    if contigs.is_empty() || profiles.is_empty() {
        return Vec::new();
    }

    let isa = SimdIsa::detect();
    let debug_enabled = std::env::var_os("BARRNAP_DEBUG").is_some();
    let n_threads = threads.max(1);
    let max_m = profiles.iter().map(|p| p.m_len).max().unwrap_or(1);
    let max_w = profiles.iter().map(|p| p.window_len).max().unwrap_or(3878);
    let block_overlap = max_m + max_w;

    // Build deterministic list of SSV block jobs across all contigs and both strands
    let mut jobs: Vec<ScanJob> = Vec::new();
    for (ci, contig) in contigs.iter().enumerate() {
        let len = contig.enc_fwd.len();
        if len == 0 {
            continue;
        }
        for &is_rev in &[false, true] {
            if len <= BLOCK_LEN {
                jobs.push(ScanJob {
                    contig_idx: ci,
                    is_rev,
                    block_start: 0,
                    block_end: len,
                });
            } else {
                let step = BLOCK_LEN - block_overlap.min(BLOCK_LEN / 2);
                let mut s = 0usize;
                while s < len {
                    let e = (s + BLOCK_LEN).min(len);
                    jobs.push(ScanJob {
                        contig_idx: ci,
                        is_rev,
                        block_start: s,
                        block_end: e,
                    });
                    if e == len {
                        break;
                    }
                    s += step;
                }
            }
        }
    }

    let t0 = if debug_enabled {
        Some(std::time::Instant::now())
    } else {
        None
    };
    // Stage 1: Parallel SIMD SSV scan across blocks (lock-free AtomicUsize queue)
    let next_job = AtomicUsize::new(0);
    let num_jobs = jobs.len();
    let workers = n_threads.min(num_jobs.max(1));

    let per_worker_windows: Vec<Vec<CandidateWindow>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let jobs_ref = &jobs;
            let contigs_ref = contigs;
            let profiles_ref = profiles;
            let next_ref = &next_job;

            handles.push(scope.spawn(move || {
                let mut local_wins: Vec<CandidateWindow> = Vec::new();
                let mut seq_pad = Vec::with_capacity(BLOCK_LEN + 2 * max_m + 128);
                let mut seq_di = Vec::with_capacity(BLOCK_LEN + 2 * max_m + 128);
                let mut ambig_sub = Vec::with_capacity((BLOCK_LEN + 2 * max_m + 128) / SIMD_SUBBLOCK + 2);
                let mut diag_buf = vec![0i32; 4096];

                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= jobs_ref.len() {
                        break;
                    }
                    let job = &jobs_ref[idx];
                    let enc_fwd = &contigs_ref[job.contig_idx].enc_fwd;
                    let block_len = job.block_end - job.block_start;
                    prepare_block_buffers(
                        enc_fwd,
                        job.block_start,
                        job.block_end,
                        job.is_rev,
                        max_m,
                        &mut seq_pad,
                        &mut seq_di,
                        &mut ambig_sub,
                    );

                    for (mi, prof) in profiles_ref.iter().enumerate() {
                        let wins = ssv_scan_block_for_profile(
                            prof,
                            isa,
                            job.block_start,
                            block_len,
                            enc_fwd.len(),
                            max_m,
                            &seq_pad,
                            &seq_di,
                            &ambig_sub,
                            &mut diag_buf,
                        );
                        for (ws, we) in wins {
                            local_wins.push(CandidateWindow {
                                model_idx: mi,
                                contig_idx: job.contig_idx,
                                is_rev: job.is_rev,
                                start: ws,
                                end: we,
                            });
                        }
                    }
                }
                local_wins
            }));
        }

        let mut all = Vec::with_capacity(workers);
        for h in handles {
            all.push(h.join().expect("SSV worker thread panicked"));
        }
        all
    });

    // Deterministically merge candidate windows across blocks per (model_idx, contig_idx, is_rev)
    let mut all_wins: Vec<CandidateWindow> = per_worker_windows.into_iter().flatten().collect();
    if all_wins.is_empty() {
        return Vec::new();
    }

    all_wins.sort_by_key(|w| (w.model_idx, w.contig_idx, w.is_rev, w.start, w.end));
    let mut merged_wins: Vec<CandidateWindow> = Vec::with_capacity(all_wins.len());
    for w in all_wins {
        let merge_gap = if profiles[w.model_idx].m_len >= 500 {
            600usize
        } else {
            0usize
        };
        if let Some(last) = merged_wins.last_mut() {
            if last.model_idx == w.model_idx
                && last.contig_idx == w.contig_idx
                && last.is_rev == w.is_rev
                && w.start <= last.end + merge_gap
            {
                last.end = last.end.max(w.end);
                continue;
            }
        }
        merged_wins.push(w);
    }

    let t_ssv = t0.map(|t| t.elapsed());
    // Stage 2-4: Parallel exact Viterbi + Forward/Backward + Null2 + OEA on merged candidate windows
    let t1 = if debug_enabled {
        Some(std::time::Instant::now())
    } else {
        None
    };
    let total_win_nt: usize = merged_wins.iter().map(|w| w.end - w.start).sum();
    let next_win = AtomicUsize::new(0);
    let win_workers = n_threads.min(merged_wins.len().max(1));

    let per_worker_res: Vec<(Vec<Hit>, WorkerScratch)> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(win_workers);
        for _ in 0..win_workers {
            let wins_ref = &merged_wins;
            let contigs_ref = contigs;
            let profiles_ref = profiles;
            let next_ref = &next_win;

            handles.push(scope.spawn(move || {
                let mut local_hits: Vec<Hit> = Vec::new();
                let mut scratch = WorkerScratch {
                    debug_enabled,
                    ..WorkerScratch::default()
                };
                let mut rev_win: Vec<u8> = Vec::new();

                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= wins_ref.len() {
                        break;
                    }
                    let w = &wins_ref[idx];
                    let contig = &contigs_ref[w.contig_idx];
                    let flen = contig.enc_fwd.len();
                    let prof = &profiles_ref[w.model_idx];
                    if !w.is_rev {
                        evaluate_candidate_window(
                            prof,
                            isa,
                            w.contig_idx,
                            &contig.id,
                            flen,
                            &contig.enc_fwd,
                            false,
                            w.start,
                            w.end,
                            z_space,
                            evalue_cutoff,
                            &mut scratch,
                            &mut local_hits,
                        );
                    } else {
                        // Reverse-complement only the padded window (allows expansion on truncated ends).
                        let pad = prof.m_len + 256;
                        let ext_s = w.start.saturating_sub(pad);
                        let ext_e = (w.end + pad).min(flen);
                        let src = &contig.enc_fwd[flen - ext_e..flen - ext_s];
                        rev_win.clear();
                        rev_win.reserve(src.len());
                        for &b in src.iter().rev() {
                            rev_win.push(if b < 4 { 3 - b } else { 4 });
                        }
                        evaluate_candidate_window(
                            prof,
                            isa,
                            w.contig_idx,
                            &contig.id,
                            flen - ext_s,
                            &rev_win,
                            true,
                            w.start - ext_s,
                            w.end - ext_s,
                            z_space,
                            evalue_cutoff,
                            &mut scratch,
                            &mut local_hits,
                        );
                    }
                }
                (local_hits, scratch)
            }));
        }

        let mut all = Vec::with_capacity(win_workers);
        for h in handles {
            all.push(h.join().expect("Pipeline worker thread panicked"));
        }
        all
    });

    if let (Some(ssv_dur), Some(t1_start)) = (t_ssv, t1) {
        let mut vc = 0usize;
        let mut vp = 0usize;
        let mut ec = 0usize;
        let mut nv = 0u64;
        let mut nfp = 0u64;
        let mut nfs = 0u64;
        let mut ne = 0u64;
        let mut nb = 0u64;
        for (_, sc) in &per_worker_res {
            vc += sc.vit_calls;
            vp += sc.vit_pass;
            ec += sc.env_calls;
            nv += sc.ns_vit;
            nfp += sc.ns_fwd_pre;
            nfs += sc.ns_fb_seg;
            ne += sc.ns_env_fb;
            nb += sc.ns_fwd_bias;
        }
        eprintln!(
            "[profile] SSV={:.3}s merged_wins={} total_win_nt={} downstream={:.3}s | vit={:.3}s({}/{}) fwd_pre={:.3}s fb_seg={:.3}s env_fb={:.3}s({}) fwd_bias={:.3}s",
            ssv_dur.as_secs_f64(),
            merged_wins.len(),
            total_win_nt,
            t1_start.elapsed().as_secs_f64(),
            nv as f64 / 1e9,
            vp,
            vc,
            nfp as f64 / 1e9,
            nfs as f64 / 1e9,
            ne as f64 / 1e9,
            ec,
            nb as f64 / 1e9,
        );
    }
    let per_worker_hits: Vec<Vec<Hit>> = per_worker_res.into_iter().map(|(h, _)| h).collect();
    // Sort deterministically by HMM model order, descending bit score, then contig/coord tie-breaker,
    // and deduplicate overlapping hits globally so 1-thread and N-thread outputs are 100% byte-identical.
    let mut raw_hits: Vec<Hit> = per_worker_hits.into_iter().flatten().collect();
    raw_hits.sort_by(|a, b| {
        a.model_idx
            .cmp(&b.model_idx)
            .then_with(|| {
                b.score_bits
                    .partial_cmp(&a.score_bits)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.contig_idx.cmp(&b.contig_idx))
            .then_with(|| a.begin.cmp(&b.begin))
            .then_with(|| a.end.cmp(&b.end))
            .then_with(|| a.strand.cmp(&b.strand))
    });

    let mut hits: Vec<Hit> = Vec::with_capacity(raw_hits.len());
    for h in raw_hits {
        let dup = hits.iter().any(|existing| {
            existing.model_idx == h.model_idx
                && existing.contig_idx == h.contig_idx
                && existing.strand == h.strand
                && {
                    let ov_s = existing.begin.max(h.begin);
                    let ov_e = existing.end.min(h.end);
                    if ov_e >= ov_s {
                        let ov = ov_e - ov_s + 1;
                        let min_l = (existing.end - existing.begin + 1).min(h.end - h.begin + 1);
                        ov * 2 >= min_l
                    } else {
                        false
                    }
                }
        });
        if !dup {
            hits.push(h);
        }
    }

    hits
}
