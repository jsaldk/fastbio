use crate::gpu::{GpuCtx, GpuOverlapEdge};
use crate::gzip;
use crate::seqio;
use crate::simd;
use std::fmt::Write as FmtWrite;

pub struct OverlapOpts {
    pub reads_file: String,
    pub threads: usize,
    pub error_rate: f64,
    pub min_overlap: usize,
    pub exhaustive: bool,
    pub exact: bool,
    pub device: String,
    pub verbose: bool,
}

impl Default for OverlapOpts {
    fn default() -> Self {
        Self {
            reads_file: String::new(),
            threads: 1,
            error_rate: 0.0,
            min_overlap: 45,
            exhaustive: false,
            exact: false,
            device: "cpu".to_string(),
            verbose: false,
        }
    }
}

pub const ROLL_BASE: u64 = 131u64;

#[inline]
pub fn roll_pow(m: usize) -> u64 {
    let mut p = 1u64;
    for _ in 0..m.saturating_sub(1) {
        p = p.wrapping_mul(ROLL_BASE);
    }
    p
}

#[inline]
pub fn hash_prefix(seq: &[u8], m: usize) -> u64 {
    let mut h = 0u64;
    for &b in &seq[..m] {
        h = h.wrapping_mul(ROLL_BASE).wrapping_add(b as u64 + 1);
    }
    h
}

pub struct FlatReads {
    pub seqs_flat: Vec<u8>,
    pub offsets: Vec<u32>,
    pub n_reads: usize,
}

impl FlatReads {
    pub fn from_records(records: &[crate::seqio::SeqRecord]) -> Self {
        let n = records.len();
        let mut total = 0usize;
        for r in records {
            total += r.seq.len();
        }
        let mut seqs_flat = vec![0u8; total * 2];
        let mut offsets = Vec::with_capacity(2 * n + 1);
        offsets.push(0);

        let mut pos = 0usize;
        for r in records {
            let l = r.seq.len();
            simd::encode_2bit(&r.seq, &mut seqs_flat[pos..pos + l]);
            pos += l;
            offsets.push(pos as u32);
        }
        for i in 0..n {
            let s0 = offsets[i] as usize;
            let s1 = offsets[i + 1] as usize;
            let l = s1 - s0;
            let (left, right) = seqs_flat.split_at_mut(pos);
            simd::revcomp_2bit(&left[s0..s1], &mut right[..l]);
            pos += l;
            offsets.push(pos as u32);
        }
        Self {
            seqs_flat,
            offsets,
            n_reads: n,
        }
    }

    #[inline]
    pub fn slice(&self, idx: usize) -> &[u8] {
        let s = self.offsets[idx] as usize;
        let e = self.offsets[idx + 1] as usize;
        &self.seqs_flat[s..e]
    }
}

pub struct PrefixCsrIndex {
    pub bucket_hashes: Vec<u64>,
    pub bucket_offsets: Vec<u32>,
    pub bucket_targets: Vec<u32>,
    pub mask: u32,
}

impl PrefixCsrIndex {
    pub fn build(flat: &FlatReads, m: usize) -> Self {
        let n2 = flat.n_reads * 2;
        let cap = (n2.saturating_mul(2)).max(1024).next_power_of_two();
        let mask = (cap - 1) as u32;

        let mut counts = vec![0u32; cap];
        let mut hashes = vec![0u64; n2];
        let mut valid = vec![false; n2];

        for id in 0..n2 {
            let s = flat.slice(id);
            if s.len() >= m && !s[..m].contains(&4) {
                let h = hash_prefix(s, m);
                hashes[id] = h;
                valid[id] = true;
                counts[(h as usize) & (mask as usize)] += 1;
            }
        }

        let mut bucket_offsets = vec![0u32; cap + 1];
        for i in 0..cap {
            bucket_offsets[i + 1] = bucket_offsets[i] + counts[i];
        }

        let total_entries = bucket_offsets[cap] as usize;
        let mut bucket_targets = vec![0u32; total_entries];
        let mut bucket_hashes = vec![0u64; total_entries];
        let mut cursor = bucket_offsets[..cap].to_vec();

        for id in 0..n2 {
            if valid[id] {
                let h = hashes[id];
                let b = (h as usize) & (mask as usize);
                let dst = cursor[b] as usize;
                cursor[b] += 1;
                bucket_targets[dst] = id as u32;
                bucket_hashes[dst] = h;
            }
        }

        Self {
            bucket_hashes,
            bucket_offsets,
            bucket_targets,
            mask,
        }
    }
}

fn find_exact_overlaps_cpu(
    flat: &FlatReads,
    idx: &PrefixCsrIndex,
    m: usize,
    threads: usize,
) -> Vec<GpuOverlapEdge> {
    let n = flat.n_reads;
    let pow_m = roll_pow(m);
    let mask = idx.mask as usize;
    let n_threads = threads.max(1).min(n.max(1));
    let chunk = (n + n_threads - 1) / n_threads;

    let mut per_thread: Vec<Vec<GpuOverlapEdge>> = Vec::with_capacity(n_threads);
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..n_threads {
            let start = t * chunk;
            let end = (start + chunk).min(n);
            if start >= end {
                continue;
            }
            handles.push(s.spawn(move || {
                let mut edges = Vec::new();
                for q_idx in start..end {
                    let q_fwd = flat.slice(q_idx);
                    if q_fwd.len() < m {
                        continue;
                    }
                    // Pass 1: fwd(q) suffix -> fwd(t) prefix (ori=0) and fwd(q) suffix -> rc(t) prefix (ori=1, 3'-3')
                    let q_len = q_fwd.len();
                    let mut h = hash_prefix(q_fwd, m);
                    let mut bad_n = 0usize;
                    for &b in &q_fwd[..m] {
                        if b >= 4 {
                            bad_n += 1;
                        }
                    }
                    let max_s1 = q_len - m;
                    for s1 in 0..=max_s1 {
                        if bad_n == 0 {
                            let ov_len = q_len - s1;
                            let b = (h as usize) & mask;
                            let bs = idx.bucket_offsets[b] as usize;
                            let be = idx.bucket_offsets[b + 1] as usize;
                            for p in bs..be {
                                if idx.bucket_hashes[p] != h {
                                    continue;
                                }
                                let t_raw = idx.bucket_targets[p] as usize;
                                let (t_idx, ori) = if t_raw < n {
                                    (t_raw, 0u32)
                                } else {
                                    (t_raw - n, 1u32)
                                };
                                if t_idx == q_idx && ori == 0 {
                                    continue;
                                }
                                if ori == 1 && q_idx >= t_idx {
                                    continue;
                                }
                                let t_seq = flat.slice(t_raw);
                                if ov_len > t_seq.len() {
                                    continue;
                                }
                                if simd::prefix_eq(&q_fwd[s1..q_len], &t_seq[..ov_len]) {
                                    edges.push(GpuOverlapEdge {
                                        q_idx: q_idx as u32,
                                        t_idx: t_idx as u32,
                                        s1: s1 as u32,
                                        ori,
                                        len: ov_len as u32,
                                        _pad: 0,
                                    });
                                }
                            }
                        }
                        if s1 < max_s1 {
                            let old = q_fwd[s1];
                            let new = q_fwd[s1 + m];
                            if old >= 4 {
                                bad_n -= 1;
                            }
                            if new >= 4 {
                                bad_n += 1;
                            }
                            h = h
                                .wrapping_sub((old as u64 + 1).wrapping_mul(pow_m))
                                .wrapping_mul(ROLL_BASE)
                                .wrapping_add(new as u64 + 1);
                        }
                    }

                    // Pass 2: rc(q) suffix -> fwd(t) prefix (5'-5' overlap, ori=2 internally)
                    let q_rc = flat.slice(q_idx + n);
                    let mut h = hash_prefix(q_rc, m);
                    let mut bad_n = 0usize;
                    for &b in &q_rc[..m] {
                        if b >= 4 {
                            bad_n += 1;
                        }
                    }
                    for s1 in 0..=max_s1 {
                        if bad_n == 0 {
                            let ov_len = q_len - s1;
                            let b = (h as usize) & mask;
                            let bs = idx.bucket_offsets[b] as usize;
                            let be = idx.bucket_offsets[b + 1] as usize;
                            for p in bs..be {
                                if idx.bucket_hashes[p] != h {
                                    continue;
                                }
                                let t_raw = idx.bucket_targets[p] as usize;
                                if t_raw >= n || t_raw <= q_idx {
                                    continue;
                                }
                                let t_seq = flat.slice(t_raw);
                                if ov_len > t_seq.len() {
                                    continue;
                                }
                                if simd::prefix_eq(&q_rc[s1..q_len], &t_seq[..ov_len]) {
                                    edges.push(GpuOverlapEdge {
                                        q_idx: q_idx as u32,
                                        t_idx: t_raw as u32,
                                        s1: s1 as u32,
                                        ori: 2, // 5'-5' inverted overlap
                                        len: ov_len as u32,
                                        _pad: 0,
                                    });
                                }
                            }
                        }
                        if s1 < max_s1 {
                            let old = q_rc[s1];
                            let new = q_rc[s1 + m];
                            if old >= 4 {
                                bad_n -= 1;
                            }
                            if new >= 4 {
                                bad_n += 1;
                            }
                            h = h
                                .wrapping_sub((old as u64 + 1).wrapping_mul(pow_m))
                                .wrapping_mul(ROLL_BASE)
                                .wrapping_add(new as u64 + 1);
                        }
                    }
                }
                edges
            }));
        }
        for h in handles {
            per_thread.push(h.join().unwrap());
        }
    });

    let total: usize = per_thread.iter().map(|v| v.len()).sum();
    let mut out = Vec::with_capacity(total);
    for mut v in per_thread {
        out.append(&mut v);
    }
    out
}

pub fn run(opts: &OverlapOpts) -> Result<(), String> {
    if opts.reads_file.is_empty() {
        return Err("overlap: no reads file provided".to_string());
    }
    let m = opts.min_overlap.max(15);
    let prefix = seqio::default_prefix(&opts.reads_file);
    let out_path = format!("{}.asqg.gz", prefix);

    let records = seqio::read_records(&opts.reads_file)
        .map_err(|e| format!("overlap: failed reading {}: {}", opts.reads_file, e))?;
    let n = records.len();
    let flat = FlatReads::from_records(&records);
    let csr = PrefixCsrIndex::build(&flat, m);

    let use_gpu = matches!(opts.device.as_str(), "gpu" | "cuda");
    let mut used_backend = "cpu";
    let mut edges = if use_gpu {
        match GpuCtx::try_init() {
            Ok(ctx) => match ctx.find_exact_overlaps(
                &flat.seqs_flat,
                &flat.offsets,
                n as u32,
                m as u32,
                &csr.bucket_hashes,
                &csr.bucket_offsets,
                &csr.bucket_targets,
                csr.mask,
                0,
            ) {
                Ok(gpu_edges) => {
                    used_backend = if ctx.shim_name.contains("cu12") {
                        "gpu-cu12"
                    } else {
                        "gpu-cu13"
                    };
                    gpu_edges
                }
                Err(e) => {
                    eprintln!("sga-fast: GPU overlap failed ({}), falling back to CPU", e);
                    find_exact_overlaps_cpu(&flat, &csr, m, opts.threads)
                }
            },
            Err(e) => {
                eprintln!("sga-fast: GPU unavailable ({}), falling back to CPU", e);
                find_exact_overlaps_cpu(&flat, &csr, m, opts.threads)
            }
        }
    } else {
        find_exact_overlaps_cpu(&flat, &csr, m, opts.threads)
    };

    // Deterministic ordering for bit-exact CPU == GPU == SIMD parity
    edges.sort_unstable_by_key(|e| (e.q_idx, e.t_idx, e.ori, e.s1, std::cmp::Reverse(e.len)));

    // Write ASQG v1.0
    let mut asqg = String::with_capacity(n * 140 + edges.len() * 48 + 128);
    let _ = writeln!(
        asqg,
        "HT\tVN:i:1\tER:f:{:.6}\tOL:i:{}\tIN:Z:{}\tCN:i:0\tTE:i:0",
        opts.error_rate, m, opts.reads_file
    );
    for rec in &records {
        let id = String::from_utf8_lossy(&rec.id);
        let seq = String::from_utf8_lossy(&rec.seq);
        let _ = writeln!(asqg, "VT\t{}\t{}", id, seq);
    }

    for e in &edges {
        let q = e.q_idx as usize;
        let t = e.t_idx as usize;
        let l1 = records[q].seq.len();
        let l2 = records[t].seq.len();
        let ov = e.len as usize;
        let id1 = String::from_utf8_lossy(&records[q].id);
        let id2 = String::from_utf8_lossy(&records[t].id);
        match e.ori {
            0 => {
                // fwd(q) suffix == fwd(t) prefix
                let s1 = e.s1 as usize;
                let e1 = l1 - 1;
                let s2 = 0usize;
                let e2 = ov - 1;
                let _ = writeln!(
                    asqg,
                    "ED\t{} {} {} {} {} {} {} {} 0 0",
                    id1, id2, s1, e1, l1, s2, e2, l2
                );
            }
            1 => {
                // fwd(q) suffix == rc(t) prefix (3'-3')
                let s1 = e.s1 as usize;
                let e1 = l1 - 1;
                let s2 = l2 - ov;
                let e2 = l2 - 1;
                let _ = writeln!(
                    asqg,
                    "ED\t{} {} {} {} {} {} {} {} 1 0",
                    id1, id2, s1, e1, l1, s2, e2, l2
                );
            }
            2 => {
                // rc(q) suffix == fwd(t) prefix (5'-5')
                let s1 = 0usize;
                let e1 = ov - 1;
                let s2 = 0usize;
                let e2 = ov - 1;
                let _ = writeln!(
                    asqg,
                    "ED\t{} {} {} {} {} {} {} {} 1 0",
                    id1, id2, s1, e1, l1, s2, e2, l2
                );
            }
            _ => {}
        }
    }

    gzip::write_maybe_gzip(&out_path, asqg.as_bytes())
        .map_err(|e| format!("overlap: failed writing {}: {}", out_path, e))?;

    if opts.verbose {
        eprintln!(
            "overlap: {} reads, {} exact edges (m={}, backend={}, simd={}) -> {}",
            n,
            edges.len(),
            m,
            used_backend,
            simd::active_name(),
            out_path
        );
    }
    Ok(())
}
