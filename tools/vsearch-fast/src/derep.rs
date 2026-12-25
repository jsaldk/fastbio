//! Parallel dereplication (`--derep_fulllength`, `--derep_prefix`, `--fastx_uniques`),
//! `--rereplicate`, `--sortbylength`, and `--sortbysize`.
//! All operations guarantee `1t == Nt` byte-exact deterministic output.

use crate::cli::{Options, Strand};
use crate::io::{
    load_sequences, open_output, strip_size_from_label, truncate_label, write_fasta_seq,
    write_formatted_header, SeqDataset, SeqFormat,
};
use crate::simd::{
    build_phred_ee_lut, is_already_normalized_dna, normalize_dna_into, normalized_dna_eq,
    revcomp_normalized_into,
};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHasher};
use std::cmp::Ordering;
use std::hash::{Hash, Hasher};
use std::io::Write;

const NUM_SHARDS: usize = 64;

#[inline]
fn hash_bytes_fx(bytes: &[u8]) -> u64 {
    let mut h = FxHasher::default();
    bytes.hash(&mut h);
    h.finish()
}

/// Entry sent into a shard for exact dereplication.
#[derive(Clone, Copy)]
struct ShardItem {
    hash: u64,
    seq_idx: u32,
    is_rev: bool,
}

struct DerepGroup {
    rep_idx: u32,
    rep_is_rev: bool,
    total_size: u64,
    members: Vec<(u32, bool)>, // (seq_idx, is_rev_relative_to_rep)
}

/// Normalize sequence for comparison (optionally canonicalizing with revcomp when `--strand both`).
/// Returns `(canonical_bytes, was_revcomped)`.
#[inline]
fn canonical_norm(
    raw_seq: &[u8],
    strand: Strand,
    fwd_buf: &mut Vec<u8>,
    rc_buf: &mut Vec<u8>,
) -> (u64, bool) {
    if strand == Strand::Plus {
        if is_already_normalized_dna(raw_seq) {
            return (hash_bytes_fx(raw_seq), false);
        }
        normalize_dna_into(raw_seq, fwd_buf);
        return (hash_bytes_fx(fwd_buf), false);
    }
    normalize_dna_into(raw_seq, fwd_buf);
    revcomp_normalized_into(fwd_buf, rc_buf);
    if rc_buf.as_slice() < fwd_buf.as_slice() {
        (hash_bytes_fx(rc_buf), true)
    } else {
        (hash_bytes_fx(fwd_buf), false)
    }
}

/// Exact normalized sequence equality check (with optional revcomp on either side).
#[inline]
fn seqs_equal_canonical(
    ds: &SeqDataset,
    idx_a: usize,
    rev_a: bool,
    idx_b: usize,
    rev_b: bool,
    buf_a: &mut Vec<u8>,
    buf_b: &mut Vec<u8>,
) -> bool {
    let sa = ds.seq(idx_a);
    let sb = ds.seq(idx_b);
    if sa.len() != sb.len() {
        return false;
    }
    if !rev_a && !rev_b {
        return normalized_dna_eq(sa, sb);
    }
    if rev_a {
        revcomp_normalized_into(sa, buf_a);
    } else {
        normalize_dna_into(sa, buf_a);
    }
    if rev_b {
        revcomp_normalized_into(sb, buf_b);
    } else {
        normalize_dna_into(sb, buf_b);
    }
    buf_a.as_slice() == buf_b.as_slice()
}

/// Core parallel sharded exact dereplication engine.
/// Produces groups sorted deterministically by `(Reverse(total_size), rep_idx)`.
fn run_exact_derep_groups(
    ds: &SeqDataset,
    strand: Strand,
    need_members: bool,
) -> Vec<DerepGroup> {
    let n = ds.len();
    if n == 0 {
        return Vec::new();
    }

    // Parallel chunk hashing into thread-local 64-shard buckets
    let chunk_size = (n / (rayon::current_num_threads() * 4).max(1)).clamp(512, 16384);
    let per_chunk_shards: Vec<Vec<Vec<ShardItem>>> = (0..n)
        .into_par_iter()
        .step_by(chunk_size)
        .map(|start| {
            let end = (start + chunk_size).min(n);
            let mut local: Vec<Vec<ShardItem>> = (0..NUM_SHARDS).map(|_| Vec::new()).collect();
            let mut fwd = Vec::with_capacity(512);
            let mut rc = Vec::with_capacity(512);
            for idx in start..end {
                let (h, is_rev) = canonical_norm(ds.seq(idx), strand, &mut fwd, &mut rc);
                let shard = ((h >> 58) as usize) & (NUM_SHARDS - 1);
                local[shard].push(ShardItem {
                    hash: h,
                    seq_idx: idx as u32,
                    is_rev,
                });
            }
            local
        })
        .collect();

    // Parallel per-shard grouping (zero lock contention, zero per-unique Vec heap allocs!)
    let mut groups: Vec<DerepGroup> = (0..NUM_SHARDS)
        .into_par_iter()
        .flat_map_iter(|s| {
            let total_cap: usize = per_chunk_shards.iter().map(|c| c[s].len()).sum();
            let est_groups = total_cap / 2 + 16;
            // Open-addressed hash -> head group index inside this shard; collisions chained via `next_in_bucket`.
            let mut map: FxHashMap<u64, u32> =
                FxHashMap::with_capacity_and_hasher(est_groups, Default::default());
            let mut next_in_bucket: Vec<u32> = Vec::with_capacity(est_groups);
            let mut shard_groups: Vec<DerepGroup> = Vec::with_capacity(est_groups);
            let mut buf_a = Vec::with_capacity(512);
            let mut buf_b = Vec::with_capacity(512);

            // Iterate chunks in exact input order so first occurrence is deterministic!
            for chunk in &per_chunk_shards {
                for &item in &chunk[s] {
                    let seq_size = ds.records[item.seq_idx as usize].size;
                    let mut matched_gid: Option<usize> = None;
                    let head = map.get(&item.hash).copied();
                    if let Some(mut cur) = head {
                        while cur != u32::MAX {
                            let gid = cur as usize;
                            let g = &shard_groups[gid];
                            if seqs_equal_canonical(
                                ds,
                                g.rep_idx as usize,
                                g.rep_is_rev,
                                item.seq_idx as usize,
                                item.is_rev,
                                &mut buf_a,
                                &mut buf_b,
                            ) {
                                matched_gid = Some(gid);
                                break;
                            }
                            cur = next_in_bucket[gid];
                        }
                    }
                    if let Some(gid) = matched_gid {
                        let g = &mut shard_groups[gid];
                        g.total_size = g.total_size.saturating_add(seq_size);
                        if need_members {
                            let rel_rev = g.rep_is_rev != item.is_rev;
                            g.members.push((item.seq_idx, rel_rev));
                        }
                    } else {
                        let gid = shard_groups.len() as u32;
                        next_in_bucket.push(head.unwrap_or(u32::MAX));
                        map.insert(item.hash, gid);
                        shard_groups.push(DerepGroup {
                            rep_idx: item.seq_idx,
                            rep_is_rev: item.is_rev,
                            total_size: seq_size,
                            members: Vec::new(),
                        });
                    }
                }
            }
            shard_groups
        })
        .collect();

    // Deterministic sort: descending total abundance, tie-break by lexicographical label order (matches stock VSEARCH)
    groups.par_sort_unstable_by(|a, b| {
        b.total_size
            .cmp(&a.total_size)
            .then_with(|| ds.label(a.rep_idx as usize, false).cmp(ds.label(b.rep_idx as usize, false)))
            .then_with(|| a.rep_idx.cmp(&b.rep_idx))
    });

    groups
}

/// Emit derep FASTA / FASTQ / UC / tabbedout outputs deterministically in parallel chunks.
fn emit_derep_outputs(
    ds: &SeqDataset,
    groups: &[DerepGroup],
    opts: &Options,
    is_fastx_uniques: bool,
) -> Result<(), String> {
    // Filter by minuniquesize, maxuniquesize, topn
    let filtered: Vec<&DerepGroup> = groups
        .iter()
        .filter(|g| g.total_size >= opts.minuniquesize && g.total_size <= opts.maxuniquesize)
        .take(opts.topn.unwrap_or(usize::MAX))
        .collect();

    let fasta_path = if is_fastx_uniques {
        opts.fastaout.as_deref()
    } else {
        opts.output.as_deref()
    };

    // Write FASTA output in parallel chunks
    if let Some(path) = fasta_path {
        let chunk_sz = (filtered.len() / (rayon::current_num_threads() * 4).max(1)).clamp(256, 8192);
        let chunks: Vec<Vec<u8>> = (0..filtered.len())
            .into_par_iter()
            .step_by(chunk_sz)
            .map(|start| {
                let end = (start + chunk_sz).min(filtered.len());
                let mut out = Vec::with_capacity((end - start) * 200);
                for (local_i, g) in filtered[start..end].iter().enumerate() {
                    let ord = start + local_i + 1;
                    let idx = g.rep_idx as usize;
                    let seq = ds.seq(idx);
                    out.push(b'>');
                    write_formatted_header(
                        &mut out,
                        ds.header_raw(idx),
                        seq,
                        ord,
                        g.total_size,
                        None,
                        opts,
                        true,
                        false,
                    );
                    out.push(b'\n');
                    write_fasta_seq(&mut out, seq, opts.fasta_width);
                }
                out
            })
            .collect();

        let mut writer = open_output(path)?;
        for ch in chunks {
            writer
                .write_all(&ch)
                .map_err(|e| format!("Write error on '{}': {}", path, e))?;
        }
        writer
            .flush()
            .map_err(|e| format!("Flush error on '{}': {}", path, e))?;
    }

    // Write FASTQ output (for --fastx_uniques on FASTQ input)
    if let Some(ref path) = opts.fastqout {
        if ds.format != SeqFormat::Fastq {
            return Err("--fastqout requires FASTQ input".to_string());
        }
        let ee_lut = build_phred_ee_lut(opts.fastq_ascii);
        let qmin_out = opts.fastq_qminout;
        let qmax_out = opts.fastq_qmaxout;
        let ascii_out = opts.fastq_asciiout;

        let chunk_sz = (filtered.len() / (rayon::current_num_threads() * 4).max(1)).clamp(256, 8192);
        let chunks: Vec<Vec<u8>> = (0..filtered.len())
            .into_par_iter()
            .step_by(chunk_sz)
            .map(|start| {
                let end = (start + chunk_sz).min(filtered.len());
                let mut out = Vec::with_capacity((end - start) * 400);
                let mut p_sum: Vec<f64> = Vec::with_capacity(512);
                let mut qual_buf: Vec<u8> = Vec::with_capacity(512);
                for (local_i, g) in filtered[start..end].iter().enumerate() {
                    let ord = start + local_i + 1;
                    let rep_idx = g.rep_idx as usize;
                    let seq = ds.seq(rep_idx);
                    let slen = seq.len();

                    out.push(b'@');
                    write_formatted_header(
                        &mut out,
                        ds.header_raw(rep_idx),
                        seq,
                        ord,
                        g.total_size,
                        None,
                        opts,
                        true,
                        false,
                    );
                    out.push(b'\n');
                    out.extend_from_slice(seq);
                    out.extend_from_slice(b"\n+\n");

                    if g.members.is_empty() {
                        let q = ds.qual(rep_idx);
                        if opts.fastq_ascii == ascii_out {
                            out.extend_from_slice(q);
                        } else {
                            for &qb in q {
                                let qv = (qb as i32 - opts.fastq_ascii).clamp(qmin_out, qmax_out);
                                out.push((qv + ascii_out) as u8);
                            }
                        }
                    } else {
                        // Quantized running-average error probability across identical reads
                        // (matches stock VSEARCH fastx_uniques consensus quality semantics)
                        p_sum.clear();
                        let rep_q = ds.qual(rep_idx);
                        for &qb in rep_q {
                            p_sum.push((qb as i32 - opts.fastq_ascii).clamp(qmin_out, qmax_out) as f64);
                        }
                        let mut count = 1usize;
                        for &(midx, is_rev) in &g.members {
                            let mq = ds.qual(midx as usize);
                            if mq.len() == slen {
                                count += 1;
                                let c_f = count as f64;
                                let c_prev = (count - 1) as f64;
                                if is_rev {
                                    for (qf, &qb) in p_sum.iter_mut().zip(mq.iter().rev()) {
                                        let q_cur = *qf as i32;
                                        let p_cur = ee_lut[(q_cur + opts.fastq_ascii).clamp(0, 255) as usize];
                                        let p_new = ee_lut[qb as usize];
                                        let p_avg = (p_cur * c_prev + p_new) / c_f;
                                        let next_q = if p_avg > 0.0 {
                                            ((-10.0 * p_avg.log10()).floor() as i32)
                                                .clamp(qmin_out, qmax_out)
                                        } else {
                                            qmax_out
                                        };
                                        *qf = next_q as f64;
                                    }
                                } else {
                                    for (qf, &qb) in p_sum.iter_mut().zip(mq.iter()) {
                                        let q_cur = *qf as i32;
                                        let p_cur = ee_lut[(q_cur + opts.fastq_ascii).clamp(0, 255) as usize];
                                        let p_new = ee_lut[qb as usize];
                                        let p_avg = (p_cur * c_prev + p_new) / c_f;
                                        let next_q = if p_avg > 0.0 {
                                            ((-10.0 * p_avg.log10()).floor() as i32)
                                                .clamp(qmin_out, qmax_out)
                                        } else {
                                            qmax_out
                                        };
                                        *qf = next_q as f64;
                                    }
                                }
                            }
                        }
                        qual_buf.clear();
                        for &qf in &p_sum {
                            qual_buf.push((qf as i32 + ascii_out) as u8);
                        }
                        out.extend_from_slice(&qual_buf);
                    }
                    out.push(b'\n');
                }
                out
            })
            .collect();

        let mut writer = open_output(path)?;
        for ch in chunks {
            writer
                .write_all(&ch)
                .map_err(|e| format!("Write error on '{}': {}", path, e))?;
        }
        writer
            .flush()
            .map_err(|e| format!("Flush error on '{}': {}", path, e))?;
    }

    // Write UC file (exact stock format: all clusters S, H lines in cluster order, then C lines)
    if let Some(ref path) = opts.uc {
        let mut writer = open_output(path)?;
        let mut buf = Vec::with_capacity(1 << 20);
        let mut ibuf = itoa::Buffer::new();

        for (cid, g) in groups.iter().enumerate() {
            let rep_idx = g.rep_idx as usize;
            let rep_lbl = ds.label(rep_idx, opts.notrunclabels);
            let rep_len = ds.seq(rep_idx).len();

            // S line
            buf.extend_from_slice(b"S\t");
            buf.extend_from_slice(ibuf.format(cid).as_bytes());
            buf.push(b'\t');
            buf.extend_from_slice(ibuf.format(rep_len).as_bytes());
            buf.extend_from_slice(b"\t*\t*\t*\t*\t*\t");
            buf.extend_from_slice(rep_lbl);
            buf.extend_from_slice(b"\t*\n");

            // H lines
            for &(midx, is_rev) in &g.members {
                let mlbl = ds.label(midx as usize, opts.notrunclabels);
                let mlen = ds.seq(midx as usize).len();
                buf.extend_from_slice(b"H\t");
                buf.extend_from_slice(ibuf.format(cid).as_bytes());
                buf.push(b'\t');
                buf.extend_from_slice(ibuf.format(mlen).as_bytes());
                buf.extend_from_slice(b"\t100.0\t");
                buf.push(if is_rev { b'-' } else { b'+' });
                buf.extend_from_slice(b"\t0\t0\t*\t");
                buf.extend_from_slice(mlbl);
                buf.push(b'\t');
                buf.extend_from_slice(rep_lbl);
                buf.push(b'\n');
            }

            if buf.len() >= 512 * 1024 {
                writer
                    .write_all(&buf)
                    .map_err(|e| format!("Write error on '{}': {}", path, e))?;
                buf.clear();
            }
        }

        // C lines
        for (cid, g) in groups.iter().enumerate() {
            let rep_idx = g.rep_idx as usize;
            let rep_lbl = ds.label(rep_idx, opts.notrunclabels);
            buf.extend_from_slice(b"C\t");
            buf.extend_from_slice(ibuf.format(cid).as_bytes());
            buf.push(b'\t');
            buf.extend_from_slice(ibuf.format(g.total_size).as_bytes());
            buf.extend_from_slice(b"\t*\t*\t*\t*\t*\t");
            buf.extend_from_slice(rep_lbl);
            buf.extend_from_slice(b"\t*\n");

            if buf.len() >= 512 * 1024 {
                writer
                    .write_all(&buf)
                    .map_err(|e| format!("Write error on '{}': {}", path, e))?;
                buf.clear();
            }
        }
        if !buf.is_empty() {
            writer
                .write_all(&buf)
                .map_err(|e| format!("Write error on '{}': {}", path, e))?;
        }
        writer
            .flush()
            .map_err(|e| format!("Flush error on '{}': {}", path, e))?;
    }

    // Optional --tabbedout for fastx_uniques
    if let Some(ref path) = opts.tabbedout {
        let mut writer = open_output(path)?;
        let mut ibuf = itoa::Buffer::new();
        for (cid, g) in filtered.iter().enumerate() {
            let rep_lbl = ds.label(g.rep_idx as usize, opts.notrunclabels);
            writer
                .write_all(rep_lbl)
                .and_then(|_| writer.write_all(b"\t"))
                .and_then(|_| writer.write_all(rep_lbl))
                .and_then(|_| writer.write_all(b"\t"))
                .and_then(|_| writer.write_all(ibuf.format(cid).as_bytes()))
                .and_then(|_| writer.write_all(b"\t0\t"))
                .and_then(|_| writer.write_all(ibuf.format(g.total_size).as_bytes()))
                .and_then(|_| writer.write_all(b"\n"))
                .map_err(|e| format!("Write error on '{}': {}", path, e))?;
            for (rank, &(midx, _)) in g.members.iter().enumerate() {
                let mlbl = ds.label(midx as usize, opts.notrunclabels);
                writer
                    .write_all(mlbl)
                    .and_then(|_| writer.write_all(b"\t"))
                    .and_then(|_| writer.write_all(rep_lbl))
                    .and_then(|_| writer.write_all(b"\t"))
                    .and_then(|_| writer.write_all(ibuf.format(cid).as_bytes()))
                    .and_then(|_| writer.write_all(b"\t"))
                    .and_then(|_| writer.write_all(ibuf.format(rank + 1).as_bytes()))
                    .and_then(|_| writer.write_all(b"\t"))
                    .and_then(|_| writer.write_all(ibuf.format(g.total_size).as_bytes()))
                    .and_then(|_| writer.write_all(b"\n"))
                    .map_err(|e| format!("Write error on '{}': {}", path, e))?;
            }
        }
        writer
            .flush()
            .map_err(|e| format!("Flush error on '{}': {}", path, e))?;
    }

    Ok(())
}

pub fn run_derep_fulllength(path: &str, opts: &Options) -> Result<(), String> {
    let min_len = opts.effective_minseqlength();
    let ds = load_sequences(
        path,
        opts.gzip_decompress,
        opts.sizein,
        true,
        true,
        min_len,
        opts.maxseqlength,
    )?;
    let need_members = opts.uc.is_some();
    let groups = run_exact_derep_groups(&ds, opts.strand, need_members);
    emit_derep_outputs(&ds, &groups, opts, false)
}

pub fn run_fastx_uniques(path: &str, opts: &Options) -> Result<(), String> {
    let min_len = opts.effective_minseqlength();
    let ds = load_sequences(
        path,
        opts.gzip_decompress,
        opts.sizein,
        true,
        true,
        min_len,
        opts.maxseqlength,
    )?;
    let need_members = opts.uc.is_some() || opts.fastqout.is_some() || opts.tabbedout.is_some();
    let groups = run_exact_derep_groups(&ds, opts.strand, need_members);
    emit_derep_outputs(&ds, &groups, opts, true)
}

/// Fast `O(U log U)` parallel prefix dereplication using lexicographical trie-stack reduction.
pub fn run_derep_prefix(path: &str, opts: &Options) -> Result<(), String> {
    let min_len = opts.effective_minseqlength();
    let ds = load_sequences(
        path,
        opts.gzip_decompress,
        opts.sizein,
        true,
        true,
        min_len,
        opts.maxseqlength,
    )?;
    let need_members = opts.uc.is_some();
    let mut exact_groups = run_exact_derep_groups(&ds, Strand::Plus, need_members);
    let u = exact_groups.len();
    if u == 0 {
        return emit_derep_outputs(&ds, &[], opts, false);
    }

    // Build contiguous normalized sequences for all U unique representatives in parallel
    let norm_seqs: Vec<Vec<u8>> = exact_groups
        .par_iter()
        .map(|g| {
            let mut v = Vec::new();
            normalize_dna_into(ds.seq(g.rep_idx as usize), &mut v);
            v
        })
        .collect();

    // Sort unique group indices lexicographically by normalized sequence!
    // In lex order, any strict prefix S[a] immediately precedes all its extensions S[a+1 .. k].
    let mut lex_order: Vec<usize> = (0..u).collect();
    lex_order.par_sort_unstable_by(|&a, &b| norm_seqs[a].cmp(&norm_seqs[b]));

    // Right-to-left stack sweep: every internal prefix merges into the maximal (leaf) superstring
    // in its subtree with highest initial abundance (tie-break: longest, then earliest rep_idx).
    #[derive(Clone, Copy)]
    struct StackNode {
        lex_pos: usize,
        best_root_gid: usize,
        best_orig_size: u64,
        best_len: usize,
        best_rep_idx: u32,
    }

    let mut target_root: Vec<usize> = vec![usize::MAX; u];
    let mut stack: Vec<StackNode> = Vec::with_capacity(64);

    for pos in (0..u).rev() {
        let gid = lex_order[pos];
        let cur_seq = &norm_seqs[gid];
        let mut best: Option<(usize, u64, usize, u32)> = None;

        while let Some(&top) = stack.last() {
            let top_seq = &norm_seqs[lex_order[top.lex_pos]];
            if top_seq.starts_with(cur_seq) {
                stack.pop();
                let cand = (
                    top.best_root_gid,
                    top.best_orig_size,
                    top.best_len,
                    top.best_rep_idx,
                );
                best = match best {
                    None => Some(cand),
                    Some(prev) => {
                        let ord = cand
                            .1
                            .cmp(&prev.1)
                            .then_with(|| cand.2.cmp(&prev.2))
                            .then_with(|| prev.3.cmp(&cand.3));
                        if ord == Ordering::Greater {
                            Some(cand)
                        } else {
                            Some(prev)
                        }
                    }
                };
            } else {
                break;
            }
        }

        if let Some((root_gid, r_size, r_len, r_rep)) = best {
            // `gid` is a strict prefix of at least one superstring -> merge into best root
            target_root[gid] = root_gid;
            stack.push(StackNode {
                lex_pos: pos,
                best_root_gid: root_gid,
                best_orig_size: r_size,
                best_len: r_len,
                best_rep_idx: r_rep,
            });
        } else {
            // `gid` is a maximal (non-prefix) sequence -> cluster root
            target_root[gid] = gid;
            stack.push(StackNode {
                lex_pos: pos,
                best_root_gid: gid,
                best_orig_size: exact_groups[gid].total_size,
                best_len: cur_seq.len(),
                best_rep_idx: exact_groups[gid].rep_idx,
            });
        }
    }

    // Fold absorbed prefix groups into their target roots
    let mut merged: Vec<Option<DerepGroup>> = exact_groups.drain(..).map(Some).collect();
    for gid in 0..u {
        let root = target_root[gid];
        if root != gid {
            let child = merged[gid].take().unwrap();
            let parent = merged[root].as_mut().unwrap();
            parent.total_size = parent.total_size.saturating_add(child.total_size);
            if need_members {
                parent.members.push((child.rep_idx, false));
                parent.members.extend_from_slice(&child.members);
            }
        }
    }

    let mut final_groups: Vec<DerepGroup> = merged.into_iter().flatten().collect();
    if need_members {
        // Order members inside each prefix cluster deterministically:
        // descending length, then ascending input order (matches stock VSEARCH derep_prefix UC)
        final_groups.par_iter_mut().for_each(|g| {
            g.members.sort_unstable_by(|a, b| {
                ds.seq(b.0 as usize)
                    .len()
                    .cmp(&ds.seq(a.0 as usize).len())
                    .then_with(|| a.0.cmp(&b.0))
            });
        });
    }

    final_groups.par_sort_unstable_by(|a, b| {
        b.total_size
            .cmp(&a.total_size)
            .then_with(|| ds.label(a.rep_idx as usize, false).cmp(ds.label(b.rep_idx as usize, false)))
            .then_with(|| a.rep_idx.cmp(&b.rep_idx))
    });

    emit_derep_outputs(&ds, &final_groups, opts, false)
}

/// `--rereplicate`: expand each record `size` times in exact input order (parallel formatted).
pub fn run_rereplicate(path: &str, opts: &Options) -> Result<(), String> {
    let min_len = opts.effective_minseqlength();
    // Stock vsearch --rereplicate always parses `;size=N` from input headers
    let ds = load_sequences(
        path,
        opts.gzip_decompress,
        true,
        true,
        true,
        min_len,
        opts.maxseqlength,
    )?;

    let out_path = match opts.output.as_deref() {
        Some(p) => p,
        None => return Ok(()),
    };

    let n = ds.len();
    // Prefix sums of copy counts so `--relabel` ordinals are 100% deterministic in parallel!
    let mut prefix = Vec::with_capacity(n + 1);
    let mut acc = 0usize;
    prefix.push(0usize);
    for i in 0..n {
        acc = acc.saturating_add(ds.records[i].size as usize);
        prefix.push(acc);
    }

    let mut writer = open_output(out_path)?;
    const MACRO_BATCH: usize = 8192;
    let mut base = 0usize;
    while base < n {
        let batch_end = (base + MACRO_BATCH).min(n);
        let batch_len = batch_end - base;
        let sub_sz = (batch_len / (rayon::current_num_threads() * 2).max(1)).clamp(64, 1024);

        let chunks: Vec<Vec<u8>> = (base..batch_end)
            .into_par_iter()
            .step_by(sub_sz)
            .map(|start| {
                let end = (start + sub_sz).min(batch_end);
                let mut out = Vec::with_capacity((end - start) * 256);
                let mut single_rec = Vec::with_capacity(512);
                let relabeling = opts.relabel.is_some()
                    || opts.relabel_self
                    || opts.relabel_md5
                    || opts.relabel_sha1;

                for (idx, &base_ord) in prefix.iter().enumerate().take(end).skip(start) {
                    let copies = ds.records[idx].size as usize;
                    if copies == 0 {
                        continue;
                    }
                    let seq = ds.seq(idx);
                    if !relabeling {
                        single_rec.clear();
                        single_rec.push(b'>');
                        let mut hdr_buf = Vec::new();
                        let hdr = if !opts.sizeout && !opts.xsize {
                            let raw_h = if opts.notrunclabels {
                                ds.header_raw(idx)
                            } else {
                                truncate_label(ds.header_raw(idx))
                            };
                            strip_size_from_label(raw_h, &mut hdr_buf);
                            hdr_buf.as_slice()
                        } else {
                            ds.header_raw(idx)
                        };
                        write_formatted_header(
                            &mut single_rec,
                            hdr,
                            seq,
                            base_ord + 1,
                            1,
                            None,
                            opts,
                            true,
                            false,
                        );
                        single_rec.push(b'\n');
                        write_fasta_seq(&mut single_rec, seq, opts.fasta_width);
                        for _ in 0..copies {
                            out.extend_from_slice(&single_rec);
                        }
                    } else {
                        for c in 0..copies {
                            out.push(b'>');
                            write_formatted_header(
                                &mut out,
                                ds.header_raw(idx),
                                seq,
                                base_ord + c + 1,
                                1,
                                None,
                                opts,
                                true,
                                false,
                            );
                            out.push(b'\n');
                            write_fasta_seq(&mut out, seq, opts.fasta_width);
                        }
                    }
                }
                out
            })
            .collect();

        for ch in chunks {
            writer
                .write_all(&ch)
                .map_err(|e| format!("Write error on '{}': {}", out_path, e))?;
        }
        base = batch_end;
    }
    writer
        .flush()
        .map_err(|e| format!("Flush error on '{}': {}", out_path, e))?;
    Ok(())
}

/// Inline 8-byte big-endian prefix of a label for cache-resident O(1) tie-breaking during parallel sort.
#[inline]
fn label_prefix_u64(lbl: &[u8]) -> u64 {
    let mut buf = [0u8; 8];
    let take = lbl.len().min(8);
    buf[..take].copy_from_slice(&lbl[..take]);
    u64::from_be_bytes(buf)
}

/// `--sortbylength` & `--sortbysize`.
pub fn run_sort(path: &str, by_size: bool, opts: &Options) -> Result<(), String> {
    let min_len = opts.effective_minseqlength();
    // sortbysize always reads `;size=`; sortbylength reads `;size=` when --sizein or --sizeout or minsize/maxsize is set
    let parse_size =
        by_size || opts.sizein || opts.sizeout || opts.minsize.is_some() || opts.maxsize.is_some();
    let ds = load_sequences(
        path,
        opts.gzip_decompress,
        parse_size,
        true,
        true,
        min_len,
        opts.maxseqlength,
    )?;

    let min_s = opts.minsize.unwrap_or(0);
    let max_s = opts.maxsize.unwrap_or(u64::MAX);

    #[derive(Clone, Copy)]
    struct SortKey {
        size: u64,
        lbl_prefix: u64,
        seq_len: u32,
        idx: u32,
    }

    let mut keys: Vec<SortKey> = (0..ds.len())
        .into_par_iter()
        .filter_map(|i| {
            let r = &ds.records[i];
            if r.size >= min_s && r.size <= max_s {
                let lbl = ds.label(i, opts.notrunclabels);
                Some(SortKey {
                    size: r.size,
                    lbl_prefix: label_prefix_u64(lbl),
                    seq_len: r.seq_len,
                    idx: i as u32,
                })
            } else {
                None
            }
        })
        .collect();

    if by_size {
        keys.par_sort_unstable_by(|a, b| {
            b.size
                .cmp(&a.size)
                .then_with(|| a.lbl_prefix.cmp(&b.lbl_prefix))
                .then_with(|| {
                    ds.label(a.idx as usize, opts.notrunclabels)
                        .cmp(ds.label(b.idx as usize, opts.notrunclabels))
                })
                .then_with(|| a.idx.cmp(&b.idx))
        });
    } else {
        keys.par_sort_unstable_by(|a, b| {
            b.seq_len
                .cmp(&a.seq_len)
                .then_with(|| b.size.cmp(&a.size))
                .then_with(|| a.lbl_prefix.cmp(&b.lbl_prefix))
                .then_with(|| {
                    ds.label(a.idx as usize, opts.notrunclabels)
                        .cmp(ds.label(b.idx as usize, opts.notrunclabels))
                })
                .then_with(|| a.idx.cmp(&b.idx))
        });
    }

    if let Some(topn) = opts.topn {
        keys.truncate(topn);
    }

    let out_path = match opts.output.as_deref() {
        Some(p) => p,
        None => return Ok(()),
    };

    // Stream output in macro-batches of 32,768 records to avoid huge temporary allocations & page-fault storms!
    let mut writer = open_output(out_path)?;
    const MACRO_BATCH: usize = 32_768;
    let mut base = 0usize;
    while base < keys.len() {
        let batch_end = (base + MACRO_BATCH).min(keys.len());
        let batch_len = batch_end - base;
        let sub_sz = (batch_len / (rayon::current_num_threads() * 2).max(1)).clamp(256, 4096);
        let chunks: Vec<Vec<u8>> = (0..batch_len)
            .into_par_iter()
            .step_by(sub_sz)
            .map(|off| {
                let sub_end = (off + sub_sz).min(batch_len);
                let mut out = Vec::with_capacity((sub_end - off) * 200);
                for (li, key) in keys[base + off..base + sub_end].iter().enumerate() {
                    let idx = key.idx as usize;
                    let seq = ds.seq(idx);
                    out.push(b'>');
                    write_formatted_header(
                        &mut out,
                        ds.header_raw(idx),
                        seq,
                        base + off + li + 1,
                        key.size,
                        None,
                        opts,
                        true,
                        false,
                    );
                    out.push(b'\n');
                    write_fasta_seq(&mut out, seq, opts.fasta_width);
                }
                out
            })
            .collect();
        for ch in chunks {
            writer
                .write_all(&ch)
                .map_err(|e| format!("Write error on '{}': {}", out_path, e))?;
        }
        base = batch_end;
    }
    writer
        .flush()
        .map_err(|e| format!("Flush error on '{}': {}", out_path, e))?;
    Ok(())
}
