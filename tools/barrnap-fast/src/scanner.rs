use crate::fasta::{revcomp_enc, Contig};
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

/// Prepare padded 1-base sequence, dinucleotide sequence, and ambiguous-base prefix sum
/// for a strand slice `slice` of length `L`, padded on both sides by `max_m` sentinels (`5`).
fn prepare_block_buffers(
    slice: &[u8],
    max_m: usize,
    seq_pad: &mut Vec<u8>,
    seq_di: &mut Vec<u8>,
    ambig_pref: &mut Vec<u32>,
) {
    let l = slice.len();
    let pad_left = max_m;
    let pad_right = max_m + 64;
    let total = pad_left + l + pad_right;

    seq_pad.clear();
    seq_pad.resize(total, 5);
    seq_pad[pad_left..pad_left + l].copy_from_slice(slice);

    seq_di.clear();
    seq_di.resize(total, 0);
    ambig_pref.clear();
    ambig_pref.resize(total + 1, 0);

    let mut acc = 0u32;
    for i in 0..total {
        let b0 = seq_pad[i];
        let b1 = if i + 1 < total { seq_pad[i + 1] } else { 5 };
        if b0 < 4 && b1 < 4 {
            seq_di[i] = (b0 << 2) | b1;
        } else {
            seq_di[i] = 0;
            acc += 1;
        }
        ambig_pref[i + 1] = acc;
    }
}

/// Run SSV scan for one profile on one prepared block, returning global strand-relative
/// candidate intervals `[win_start, win_end)`.
fn ssv_scan_block_for_profile(
    profile: &Profile,
    isa: SimdIsa,
    block_start: usize,
    block_len: usize,
    strand_len: usize,
    max_m: usize,
    seq_pad: &[u8],
    seq_di: &[u8],
    ambig_pref: &[u32],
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
    let local_ap = &ambig_pref[base_off..];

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
            let span_end = (d_hi + m).min(local_ap.len() - 1);
            let has_ambig = local_ap[span_end] > local_ap[d];
            if !has_ambig {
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
                    let sub_end = (sd_hi + m).min(local_ap.len() - 1);
                    if local_ap[sub_end] == local_ap[sd] {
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
    let n_threads = threads.max(1);
    let max_m = profiles.iter().map(|p| p.m_len).max().unwrap_or(1);
    let max_w = profiles.iter().map(|p| p.window_len).max().unwrap_or(3878);
    let block_overlap = max_m + max_w;

    // Precompute reverse-complement encoded strands once (fast, ~2 ms for 5 Mbp)
    let rev_strands: Vec<Vec<u8>> = contigs.iter().map(|c| revcomp_enc(&c.enc_fwd)).collect();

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

    let t0 = std::time::Instant::now();
    // Stage 1: Parallel SIMD SSV scan across blocks (lock-free AtomicUsize queue)
    let next_job = AtomicUsize::new(0);
    let num_jobs = jobs.len();
    let workers = n_threads.min(num_jobs.max(1));

    let per_worker_windows: Vec<Vec<CandidateWindow>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let jobs_ref = &jobs;
            let contigs_ref = contigs;
            let rev_ref = &rev_strands;
            let profiles_ref = profiles;
            let next_ref = &next_job;

            handles.push(scope.spawn(move || {
                let mut local_wins: Vec<CandidateWindow> = Vec::new();
                let mut seq_pad = Vec::with_capacity(BLOCK_LEN + 2 * max_m + 128);
                let mut seq_di = Vec::with_capacity(BLOCK_LEN + 2 * max_m + 128);
                let mut ambig_pref = Vec::with_capacity(BLOCK_LEN + 2 * max_m + 129);
                let mut diag_buf = vec![0i32; 4096];

                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= jobs_ref.len() {
                        break;
                    }
                    let job = &jobs_ref[idx];
                    let full_strand: &[u8] = if job.is_rev {
                        &rev_ref[job.contig_idx]
                    } else {
                        &contigs_ref[job.contig_idx].enc_fwd
                    };
                    let slice = &full_strand[job.block_start..job.block_end];
                    prepare_block_buffers(slice, max_m, &mut seq_pad, &mut seq_di, &mut ambig_pref);

                    for (mi, prof) in profiles_ref.iter().enumerate() {
                        let wins = ssv_scan_block_for_profile(
                            prof,
                            isa,
                            job.block_start,
                            slice.len(),
                            full_strand.len(),
                            max_m,
                            &seq_pad,
                            &seq_di,
                            &ambig_pref,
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

    let t_ssv = t0.elapsed();
    // Stage 2-4: Parallel exact Viterbi + Forward/Backward + Null2 + OEA on merged candidate windows
    let t1 = std::time::Instant::now();
    let vit_pass_cnt = AtomicUsize::new(0);
    let total_win_nt: usize = merged_wins.iter().map(|w| w.end - w.start).sum();
    let next_win = AtomicUsize::new(0);
    let win_workers = n_threads.min(merged_wins.len().max(1));

    let per_worker_res: Vec<(Vec<Hit>, WorkerScratch)> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(win_workers);
        for _ in 0..win_workers {
            let wins_ref = &merged_wins;
            let contigs_ref = contigs;
            let rev_ref = &rev_strands;
            let profiles_ref = profiles;
            let next_ref = &next_win;

            handles.push(scope.spawn(move || {
                let mut local_hits: Vec<Hit> = Vec::new();
                let mut scratch = WorkerScratch::default();

                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= wins_ref.len() {
                        break;
                    }
                    let w = &wins_ref[idx];
                    let contig = &contigs_ref[w.contig_idx];
                    let strand_seq: &[u8] = if w.is_rev {
                        &rev_ref[w.contig_idx]
                    } else {
                        &contig.enc_fwd
                    };
                    evaluate_candidate_window(
                        &profiles_ref[w.model_idx],
                        isa,
                        w.contig_idx,
                        &contig.id,
                        contig.enc_fwd.len(),
                        strand_seq,
                        w.is_rev,
                        w.start,
                        w.end,
                        z_space,
                        evalue_cutoff,
                        &mut scratch,
                        &mut local_hits,
                    );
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

    if std::env::var_os("BARRNAP_DEBUG").is_some() {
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
        let _ = vit_pass_cnt;
        eprintln!(
            "[profile] SSV={:.3}s merged_wins={} total_win_nt={} downstream={:.3}s | vit={:.3}s({}/{}) fwd_pre={:.3}s fb_seg={:.3}s env_fb={:.3}s({}) fwd_bias={:.3}s",
            t_ssv.as_secs_f64(),
            merged_wins.len(),
            total_win_nt,
            t1.elapsed().as_secs_f64(),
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
