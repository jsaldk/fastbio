use crate::gpu::{GpuCtx, GpuOverlapEdge};
use crate::gzip;
use crate::seqio;
use crate::simd;
use std::sync::atomic::{AtomicUsize, Ordering};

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
const EDGE_CHUNK_SIZE: usize = 32_768;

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
                                        ori: 2,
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
                edges.sort_unstable_by_key(|e| {
                    (e.q_idx, e.t_idx, e.ori, e.s1, std::cmp::Reverse(e.len))
                });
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

#[cfg(not(feature = "blood-backport"))]
#[inline(always)]
fn push_usize(buf: &mut Vec<u8>, mut val: usize) {
    let mut tmp = [0u8; 20];
    let mut i = 20usize;
    if val == 0 {
        buf.push(b'0');
        return;
    }
    while val > 0 {
        i -= 1;
        tmp[i] = b'0' + (val % 10) as u8;
        val /= 10;
    }
    buf.extend_from_slice(&tmp[i..]);
}

#[cfg(feature = "blood-backport")]
mod packed_decimal {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../shared/packed_decimal.rs"));
}

#[cfg(feature = "blood-backport")]
#[inline(always)]
fn push_usize(buf: &mut Vec<u8>, val: usize) {
    packed_decimal::push_u64(buf, val as u64);
}

#[cfg(all(test, feature = "blood-backport"))]
#[test]
fn packed_output_matches_display() {
    let mut bytes = vec![b'#'];
    for n in [0, 9, 10, 99, 100, 99_999_999, 100_000_000, usize::MAX] {
        bytes.truncate(1);
        push_usize(&mut bytes, n);
        assert_eq!(bytes, format!("#{n}").as_bytes());
    }
}

#[inline]
fn format_header_and_vt(
    records: &[seqio::SeqRecord],
    error_rate: f64,
    min_ov: usize,
    reads_file: &str,
) -> Vec<u8> {
    let mut buf = Vec::with_capacity(records.len() * 128 + 128);
    let hdr = format!(
        "HT\tVN:i:1\tER:f:{:.6}\tOL:i:{}\tIN:Z:{}\tCN:i:0\tTE:i:0\n",
        error_rate, min_ov, reads_file
    );
    buf.extend_from_slice(hdr.as_bytes());
    for rec in records {
        buf.extend_from_slice(b"VT\t");
        buf.extend_from_slice(&rec.id);
        buf.push(b'\t');
        buf.extend_from_slice(&rec.seq);
        buf.push(b'\n');
    }
    buf
}

#[inline]
fn format_edge_chunk(records: &[seqio::SeqRecord], edges: &[GpuOverlapEdge], buf: &mut Vec<u8>) {
    buf.clear();
    let est = edges.len() * 44;
    if buf.capacity() < est {
        buf.reserve(est - buf.capacity());
    }
    for e in edges {
        let q = e.q_idx as usize;
        let t = e.t_idx as usize;
        let l1 = records[q].seq.len();
        let l2 = records[t].seq.len();
        let ov = e.len as usize;
        let id1 = &records[q].id;
        let id2 = &records[t].id;
        let (s1, e1, s2, e2, ori_ch) = match e.ori {
            0 => (e.s1 as usize, l1 - 1, 0usize, ov - 1, b'0'),
            1 => (e.s1 as usize, l1 - 1, l2 - ov, l2 - 1, b'1'),
            2 => (0usize, ov - 1, 0usize, ov - 1, b'1'),
            _ => continue,
        };
        buf.extend_from_slice(b"ED\t");
        buf.extend_from_slice(id1);
        buf.push(b' ');
        buf.extend_from_slice(id2);
        buf.push(b' ');
        push_usize(buf, s1);
        buf.push(b' ');
        push_usize(buf, e1);
        buf.push(b' ');
        push_usize(buf, l1);
        buf.push(b' ');
        push_usize(buf, s2);
        buf.push(b' ');
        push_usize(buf, e2);
        buf.push(b' ');
        push_usize(buf, l2);
        buf.push(b' ');
        buf.push(ori_ch);
        buf.extend_from_slice(b" 0\n");
    }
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

    if used_backend != "cpu" {
        edges.sort_unstable_by_key(|e| (e.q_idx, e.t_idx, e.ori, e.s1, std::cmp::Reverse(e.len)));
    }

    let do_gz = out_path.ends_with(".gz");
    let num_edge_chunks = (edges.len() + EDGE_CHUNK_SIZE - 1) / EDGE_CHUNK_SIZE;
    let total_chunks = 1 + num_edge_chunks;
    let n_threads = opts.threads.max(1).min(total_chunks);
    let next_chunk = AtomicUsize::new(0);
    let slots: Vec<std::sync::Mutex<Vec<u8>>> = (0..total_chunks)
        .map(|_| std::sync::Mutex::new(Vec::new()))
        .collect();

    std::thread::scope(|s| {
        let records_ref = &records;
        let edges_ref = &edges;
        let next_ref = &next_chunk;
        let slots_ref = &slots;
        let reads_file_ref = opts.reads_file.as_str();
        let error_rate = opts.error_rate;

        for _ in 0..n_threads {
            s.spawn(move || {
                let mut scratch = Vec::new();
                loop {
                    let cid = next_ref.fetch_add(1, Ordering::Relaxed);
                    if cid >= total_chunks {
                        break;
                    }
                    let out_buf = if cid == 0 {
                        let raw = format_header_and_vt(records_ref, error_rate, m, reads_file_ref);
                        if do_gz {
                            gzip::compress_gzip_member(&raw)
                        } else {
                            raw
                        }
                    } else {
                        let ec = cid - 1;
                        let start = ec * EDGE_CHUNK_SIZE;
                        let end = (start + EDGE_CHUNK_SIZE).min(edges_ref.len());
                        format_edge_chunk(records_ref, &edges_ref[start..end], &mut scratch);
                        if do_gz {
                            gzip::compress_gzip_member(&scratch)
                        } else {
                            scratch.clone()
                        }
                    };
                    *slots_ref[cid].lock().unwrap() = out_buf;
                }
            });
        }
    });

    let ordered_chunks: Vec<Vec<u8>> = slots
        .into_iter()
        .map(|m| m.into_inner().unwrap())
        .collect();
    gzip::write_chunks(&out_path, &ordered_chunks)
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
