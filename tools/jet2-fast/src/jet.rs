//! Stratified sampling, parallel deterministic tree scoring, aggregation, and `.res` writer.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::matrices::{MATRICES, RESIDUE_CODE3, RESIDUE_PC, RESIDUE_PC_MAX};
use crate::msa::Msa;
use crate::nj::TreeScratch;
use crate::rng::Rng;

/// Configuration parameters matching JET2's defaults for `GEMME`.
#[derive(Clone, Debug)]
pub struct JetConfig {
    pub n_iter: usize,
    pub n_seqs: usize,
    pub seed: u64,
    pub threads: usize,
    pub min_identity: u8,
    pub max_identity: u8,
    pub max_load: usize,
    pub max_coverage: f64,
    pub freq_cutoff: f64,
    pub chain: String,
    pub verbose: bool,
}

impl Default for JetConfig {
    fn default() -> Self {
        Self {
            n_iter: 2,
            n_seqs: 20_000,
            seed: 0,
            threads: 1,
            min_identity: 20,
            max_identity: 98,
            max_load: 500_000,
            max_coverage: 0.99999,
            freq_cutoff: 0.0,
            chain: "A".to_string(),
            verbose: false,
        }
    }
}

/// Output of JET2 evolutionary trace analysis for one protein sequence.
pub struct JetResult {
    pub query_ungapped: Vec<u8>,
    pub pc: Vec<f64>,
    pub tr: Vec<f64>,
    pub freq: Vec<f64>,
    /// Per-iteration trace vectors (`n_iter x L`).
    pub traces: Vec<Vec<f64>>,
    pub trace_max: Vec<f64>,
    pub num_multi: usize,
    pub num_ali: usize,
    pub bins_after_load: [usize; 4],
    pub selected_partition: [usize; 4],
}

/// Limit total sequences * length to `max_load` by binary-searching an equal per-bin cap
/// (matching `JetAnalysis.limitLoad`).
pub fn limit_load(bins: &mut [Vec<usize>; 4], aln_len: usize, max_load: usize, seed: u64) {
    let lens = [bins[0].len(), bins[1].len(), bins[2].len(), bins[3].len()];
    let total: usize = lens.iter().sum();
    if total * aln_len <= max_load {
        return;
    }
    let mut lo = 0usize;
    let mut hi = *lens.iter().max().unwrap_or(&0);
    let mut cutoff = 0usize;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let out_total: usize = lens.iter().map(|&l| l.min(mid)).sum();
        let prod = out_total * aln_len;
        if prod > max_load {
            if mid == 0 {
                cutoff = 0;
                break;
            }
            hi = mid - 1;
            cutoff = hi;
        } else if prod < max_load {
            lo = mid + 1;
            cutoff = lo;
        } else {
            cutoff = mid;
            break;
        }
    }
    // Guarantee `cutoff` does not overshoot `max_load`.
    while cutoff > 0 {
        let out_total: usize = lens.iter().map(|&l| l.min(cutoff)).sum();
        if out_total * aln_len <= max_load {
            break;
        }
        cutoff -= 1;
    }
    for (b, bin) in bins.iter_mut().enumerate() {
        if bin.len() > cutoff {
            let mut rng = Rng::for_bin(seed, b);
            rng.partial_shuffle(bin, cutoff);
            bin.truncate(cutoff);
        }
    }
}

/// Port of `JetAnalysis.calculPartitionNumbers` selecting balanced counts per identity bin.
fn calc_partition_numbers(pool_sizes: [usize; 4], num_ali: usize, factor: f64) -> [usize; 4] {
    let mut order = [0usize, 1, 2, 3];
    order.sort_by_key(|&i| pool_sizes[i]);

    let base = num_ali / 4;
    let mut nbs = [base; 4];
    for nb in nbs.iter_mut().take(num_ali - base * 4) {
        *nb += 1;
    }

    let mut nb: isize = -1;
    let mut k = 0usize;
    while k < 4 {
        let pk = order[k];
        let needed = (nbs[pk] as f64 * factor) as usize;
        if needed <= pool_sizes[pk] {
            k += 1;
            continue;
        }
        let mut stop = false;
        let find_next = |nb_ref: &mut isize, k_cur: usize, nbs_cur: &[usize; 4]| -> bool {
            let mut iter: isize = -1;
            while *nb_ref < 4 {
                *nb_ref += 1;
                iter += 1;
                if *nb_ref < 4 {
                    let b = *nb_ref as usize;
                    let not_fixed = (0..=k_cur).all(|l| order[l] != b);
                    if not_fixed && (((nbs_cur[b] + 1) as f64 * factor) as usize) <= pool_sizes[b] {
                        return true;
                    }
                } else {
                    if iter == *nb_ref {
                        return false;
                    }
                    iter = -1;
                    *nb_ref = -1;
                }
            }
            false
        };

        if !find_next(&mut nb, k, &nbs) {
            stop = true;
        }
        while !stop && ((nbs[pk] as f64 * factor) as usize) > pool_sizes[pk] {
            let dest = nb as usize;
            nbs[pk] = nbs[pk].saturating_sub(1);
            nbs[dest] += 1;
            if ((nbs[pk] as f64 * factor) as usize) > pool_sizes[pk]
                && !find_next(&mut nb, k, &nbs)
            {
                stop = true;
            }
        }
        if stop {
            break;
        }
        k += 1;
    }
    nbs
}

fn select_partition(pool_sizes: [usize; 4], num_ali: usize) -> [usize; 4] {
    let mut proportion = 0.5f64;
    let mut chosen = [0usize; 4];
    while proportion <= 1.0001 {
        let factor = 1.0 / proportion;
        chosen = calc_partition_numbers(pool_sizes, num_ali, factor);
        let total: usize = (0..4).map(|b| chosen[b].min(pool_sizes[b])).sum();
        if total >= num_ali {
            break;
        }
        proportion += 0.1;
    }
    // Clamp strictly to available pool size.
    for b in 0..4 {
        chosen[b] = chosen[b].min(pool_sizes[b]);
    }
    chosen
}

fn sample<'a>(
    msa: &'a Msa,
    local: &mut [Vec<usize>; 4],
    swaps: &mut Vec<(usize, usize)>,
    part: [usize; 4],
    mut rng: Rng,
    rows: &mut Vec<&'a [u8]>,
) {
    rows.clear();
    rows.push(&msa.query);
    for b in 0..4 {
        let take = part[b];
        if take == 0 {
            continue;
        }
        // Sparse undo-log Fisher-Yates: O(take) instead of copying the entire bin.
        let slice = &mut local[b];
        let n = slice.len();
        swaps.clear();
        for i in 0..take.min(n) {
            let j = i + rng.next_usize(n - i);
            slice.swap(i, j);
            swaps.push((i, j));
        }
        for &idx in &slice[..take] {
            rows.push(msa.homolog(idx));
        }
        for &(i, j) in swaps.iter().rev() {
            slice.swap(i, j);
        }
    }
}

/// Run the full deterministic JET2 evolutionary trace analysis.
pub fn run_jet(msa: &Msa, bins_in: [Vec<usize>; 4], cfg: &JetConfig) -> Result<JetResult, String> {
    run_jet_impl::<false>(msa, bins_in, cfg)
}

/// Request CUDA explicitly. A missing backend or failed batch is an error.
pub fn run_jet_cuda(msa: &Msa, bins: [Vec<usize>; 4], cfg: &JetConfig) -> Result<JetResult, String> {
    #[cfg(feature = "cuda")]
    {
        run_jet_impl::<true>(msa, bins, cfg)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (msa, bins, cfg);
        Err("CUDA pairs unavailable, build with bash cuda/build.sh".into())
    }
}

fn run_jet_impl<const CUDA: bool>(
    msa: &Msa,
    mut bins: [Vec<usize>; 4],
    cfg: &JetConfig,
) -> Result<JetResult, String> {
    limit_load(&mut bins, msa.aln_len, cfg.max_load, cfg.seed);
    let bins_after_load = [bins[0].len(), bins[1].len(), bins[2].len(), bins[3].len()];
    let total_filtered: usize = bins_after_load.iter().sum();
    if total_filtered < 2 {
        return Err(format!(
            "too few filtered sequences after identity/load filtering: {}",
            total_filtered
        ));
    }

    let mut num_ali = ((total_filtered as f64).sqrt().floor() as usize).clamp(10, 50);
    let mut num_multi = num_ali;
    if total_filtered < (num_ali as f64 * 1.2) as usize {
        if total_filtered >= 10 {
            while total_filtered < (num_ali as f64 * 1.2) as usize && num_ali > 1 {
                num_ali = (total_filtered as f64 * 0.8) as usize;
            }
        } else {
            num_ali = total_filtered;
            num_multi = num_multi.min(total_filtered);
        }
    }

    let selected_partition = select_partition(bins_after_load, num_ali);
    let l_q = msa.query_ungapped.len();
    let max_sample_seqs = 1 + selected_partition.iter().sum::<usize>();
    let n_iter = cfg.n_iter.max(1);
    let n_tasks = n_iter.checked_mul(num_multi).ok_or("too many trees")?;
    let n_threads = cfg.threads.max(1).min(n_tasks.max(1));

    if cfg.verbose {
        eprintln!(
            "jet2-fast: L={} aln={} bins={:?} total={} numMulti={} numAli={} part={:?} threads={}",
            l_q, msa.aln_len, bins_after_load, total_filtered, num_multi, num_ali,
            selected_partition, n_threads
        );
    }

    #[cfg(feature = "cuda")]
    let batch = if CUDA {
        let mut packed = crate::cuda::Batch::new(n_tasks, max_sample_seqs, msa.aln_len)?;
        let mut local: [Vec<usize>; 4] = std::array::from_fn(|b| {
            if selected_partition[b] > 0 { bins[b].clone() } else { Vec::new() }
        });
        let mut swaps = Vec::with_capacity(max_sample_seqs);
        let mut rows = Vec::with_capacity(max_sample_seqs);
        for id in 0..n_tasks {
            let rng = Rng::for_tree(cfg.seed, id / num_multi, id % num_multi);
            sample(msa, &mut local, &mut swaps, selected_partition, rng, &mut rows);
            for row in &rows {
                packed.rows.extend_from_slice(row);
            }
        }
        packed.score()?;
        if cfg.verbose {
            eprintln!("jet2-fast: cuda_pairs={} trees={}", packed.scores.len(), n_tasks);
        }
        Some(packed)
    } else {
        None
    };
    #[cfg(not(feature = "cuda"))]
    let batch: Option<crate::cuda::Batch> = None;
    let batch = batch.as_ref();

    // Score every (iter, tree) task independently with its own RNG for strict determinism.
    // Atomic work-stealing balances uneven tasks; results are placed by exact `task_id`
    // so reduction order is strictly fixed.
    let mut task_depths: Vec<Option<Vec<f64>>> = vec![None; n_tasks];
    let next_task = AtomicUsize::new(0);

    let worker_results: Vec<Vec<(usize, Vec<f64>)>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            let bins_ref = &bins;
            let part = selected_partition;
            let cfg_ref = cfg;
            let next_ref = &next_task;
            handles.push(scope.spawn(move || {
                let mut scratch = TreeScratch::new(max_sample_seqs, msa.aln_len, &msa.query_cols);
                let mut local_bins: [Vec<usize>; 4] = std::array::from_fn(|b| {
                    if batch.is_none() && part[b] > 0 {
                        bins_ref[b].clone()
                    } else {
                        Vec::new()
                    }
                });
                let mut swaps: Vec<(usize, usize)> = Vec::with_capacity(max_sample_seqs);
                let mut sample_refs: Vec<&[u8]> = Vec::with_capacity(max_sample_seqs);
                let mut done: Vec<(usize, Vec<f64>)> = Vec::new();

                loop {
                    let task_id = next_ref.fetch_add(1, Ordering::Relaxed);
                    if task_id >= n_tasks {
                        break;
                    }
                    let first_pairs = if let Some(batch) = batch {
                        sample_refs.clear();
                        let (rows, scores) = batch.tree(task_id);
                        sample_refs.extend(rows.chunks_exact(msa.aln_len));
                        Some(scores)
                    } else {
                        let rng = Rng::for_tree(cfg_ref.seed, task_id / num_multi, task_id % num_multi);
                        sample(msa, &mut local_bins, &mut swaps, part, rng, &mut sample_refs);
                        None
                    };

                    let mut depth = vec![0.0f64; l_q];
                    let mut ok = false;
                    for (index, sm) in MATRICES.iter().enumerate() {
                        if scratch.run_tree_with_pairs(
                            &sample_refs,
                            sm,
                            cfg_ref.max_coverage,
                            &msa.query_cols,
                            &mut depth,
                            if index == 0 { first_pairs } else { None },
                        ) {
                            ok = true;
                            break;
                        }
                    }
                    if ok {
                        done.push((task_id, depth));
                    }
                }
                done
            }));
        }
        handles.into_iter().map(|h| h.join().expect("worker thread panicked")).collect()
    });
    for list in worker_results {
        for (task_id, depth) in list {
            task_depths[task_id] = Some(depth);
        }
    }

    // Aggregate deterministically in exact tree order `0..num_multi`.
    let mut traces = Vec::with_capacity(n_iter);
    let mut last_mu = vec![0.0f64; l_q];
    let mut last_freq = vec![0.0f64; l_q];

    for iter in 0..n_iter {
        let mut sum = vec![0.0f64; l_q];
        let mut cnt = vec![0usize; l_q];
        let mut valid_trees = 0usize;
        for tree in 0..num_multi {
            if let Some(depth) = &task_depths[iter * num_multi + tree] {
                valid_trees += 1;
                for j in 0..l_q {
                    let d = depth[j];
                    if d > 1e-6 {
                        sum[j] += d;
                        cnt[j] += 1;
                    }
                }
            }
        }
        if valid_trees == 0 || (valid_trees as f64) <= (num_multi as f64) * 0.3 {
            return Err(format!(
                "iteration {}: only {}/{} trees succeeded",
                iter, valid_trees, num_multi
            ));
        }

        let mut mu = vec![0.0f64; l_q];
        let mut freq = vec![0.0f64; l_q];
        let mut tr_score = vec![0.0f64; l_q];
        for j in 0..l_q {
            freq[j] = cnt[j] as f64 / valid_trees as f64;
            mu[j] = if cnt[j] > 0 {
                sum[j] / cnt[j] as f64
            } else {
                0.0
            };
            if mu[j] > 1e-6 && freq[j] > cfg.freq_cutoff {
                tr_score[j] = mu[j] * freq[j];
            }
        }
        if iter + 1 == n_iter {
            last_mu = mu;
            last_freq = freq;
        }
        traces.push(tr_score);
    }

    let mut trace_max = vec![0.0f64; l_q];
    for j in 0..l_q {
        let mut mx = 0.0f64;
        for t in &traces {
            if t[j] > mx {
                mx = t[j];
            }
        }
        trace_max[j] = mx;
    }

    let pc: Vec<f64> = msa
        .query_ungapped
        .iter()
        .map(|&r| RESIDUE_PC[r as usize] / RESIDUE_PC_MAX)
        .collect();

    Ok(JetResult {
        query_ungapped: msa.query_ungapped.clone(),
        pc,
        tr: last_mu,
        freq: last_freq,
        traces,
        trace_max,
        num_multi,
        num_ali,
        bins_after_load,
        selected_partition,
    })
}

#[inline]
fn trunc4(v: f64) -> String {
    let t = ((v * 10_000.0) as i64) as f64 / 10_000.0;
    if t == 0.0 {
        "0.0".to_string()
    } else {
        let s = format!("{:.4}", t);
        let trimmed = s.trim_end_matches('0');
        if trimmed.ends_with('.') {
            format!("{}0", trimmed)
        } else {
            trimmed.to_string()
        }
    }
}

/// Write `<prot>_jet.res` matching JET2's exact aligned column format.
pub fn write_jet_res(path: &Path, res: &JetResult, chain: &str) -> Result<(), String> {
    let n_rows = res.query_ungapped.len();
    let n_iter = res.traces.len();

    let mut headers: Vec<String> = vec![
        "AA".into(),
        "pos".into(),
        "chain".into(),
        "pc".into(),
        "tr".into(),
        "freq".into(),
    ];
    if n_iter == 1 {
        headers.push("trace".into());
    } else {
        for i in 0..n_iter {
            headers.push(format!("trace{}", i));
        }
        headers.push("traceMax".into());
    }

    let n_cols = headers.len();
    let mut cols: Vec<Vec<String>> = (0..n_cols).map(|_| Vec::with_capacity(n_rows)).collect();

    for j in 0..n_rows {
        cols[0].push(RESIDUE_CODE3[res.query_ungapped[j] as usize].to_string());
        cols[1].push((j + 1).to_string());
        cols[2].push(chain.to_string());
        cols[3].push(trunc4(res.pc[j]));
        cols[4].push(trunc4(res.tr[j]));
        cols[5].push(trunc4(res.freq[j]));
        if n_iter == 1 {
            cols[6].push(trunc4(res.traces[0][j]));
        } else {
            for i in 0..n_iter {
                cols[6 + i].push(trunc4(res.traces[i][j]));
            }
            cols[6 + n_iter].push(trunc4(res.trace_max[j]));
        }
    }

    let widths: Vec<usize> = (0..n_cols)
        .map(|c| {
            let max_val = cols[c].iter().map(|s| s.len()).max().unwrap_or(0);
            headers[c].len().max(max_val) + 1
        })
        .collect();

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create output dir {}: {}", parent.display(), e))?;
        }
    }
    let file = File::create(path)
        .map_err(|e| format!("failed to create {}: {}", path.display(), e))?;
    let mut w = BufWriter::with_capacity(1 << 16, file);

    for c in 0..n_cols {
        write!(w, "{:<width$}", headers[c], width = widths[c]).map_err(|e| e.to_string())?;
    }
    writeln!(w).map_err(|e| e.to_string())?;

    for r in 0..n_rows {
        for (col, &width) in cols.iter().zip(&widths) {
            write!(w, "{:<width$}", col[r], width = width).map_err(|e| e.to_string())?;
        }
        writeln!(w).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}
