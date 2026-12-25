//! Main entry point for `bowtie1-fast` (multi-call `bowtie` and `bowtie-build`).

use bowtie1_fast::align::{
    align_pair_cpu, align_pair_cpu_reuse, align_single_cpu, align_single_cpu_reuse,
    align_single_slices_reuse, finalize_single_hits, maq_round_qual, AlignScratch, Hit,
    OutcomeTag, PairHit, PairOutcome, ReadOutcome,
};
use bowtie1_fast::cli::{
    dispatch_and_parse, print_bowtie_help, print_build_help, AlignArgs, AlignPolicy, CommandMode,
    DeviceMode, InputFormat, QualEncoding, VERSION_STR,
};
use bowtie1_fast::ebwt::{load_index, run_build, EbwtIndex};
use bowtie1_fast::gpu::{CudaAlignCfg, CudaBackend, CudaHit, CudaPairHit};
use bowtie1_fast::output::{
    format_pair_output_fast, format_pair_output_parts, format_sam_header,
    format_single_output_fast, format_single_output_parts, FormatScratch,
};
use bowtie1_fast::seqio::{FastFastqReader, FlatFastqChunk, ReadPair, ReadStream};
use bowtie1_fast::simd::configure_simd;

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::process;
use std::time::Instant;

struct SideWriters {
    al: Option<BufWriter<File>>,
    un: Option<BufWriter<File>>,
    max: Option<BufWriter<File>>,
}

impl SideWriters {
    fn open(args: &AlignArgs) -> io::Result<Self> {
        let open_opt = |p: &Option<String>| -> io::Result<Option<BufWriter<File>>> {
            match p {
                Some(path) => Ok(Some(BufWriter::with_capacity(256 * 1024, File::create(path)?))),
                None => Ok(None),
            }
        };
        Ok(Self {
            al: open_opt(&args.al_file)?,
            un: open_opt(&args.un_file)?,
            max: open_opt(&args.max_file)?,
        })
    }

    fn write_fastq_slices(
        w: &mut BufWriter<File>,
        name: &[u8],
        seq: &[u8],
        qual: &[u8],
    ) -> io::Result<()> {
        w.write_all(b"@")?;
        w.write_all(name)?;
        w.write_all(b"\n")?;
        w.write_all(seq)?;
        w.write_all(b"\n+\n")?;
        w.write_all(qual)?;
        w.write_all(b"\n")
    }

    fn flush(&mut self) -> io::Result<()> {
        if let Some(w) = &mut self.al {
            w.flush()?;
        }
        if let Some(w) = &mut self.un {
            w.flush()?;
        }
        if let Some(w) = &mut self.max {
            w.flush()?;
        }
        Ok(())
    }
}

struct Stats {
    processed: u64,
    aligned: u64,
    unaligned: u64,
    suppressed: u64,
    reported_alns: u64,
}

fn finalize_pair_from_gpu(
    mut pairs: Vec<PairHit>,
    args: &AlignArgs,
    read_id: u64,
) -> PairOutcome {
    if pairs.is_empty() {
        return PairOutcome::Unaligned;
    }
    pairs.sort_unstable_by_key(|p| {
        (
            p.h1.ref_idx,
            p.h1.ref_off,
            p.h1.is_rc,
            p.h2.ref_off,
            p.h2.is_rc,
        )
    });
    pairs.dedup_by_key(|p| {
        (
            p.h1.ref_idx,
            p.h1.ref_off,
            p.h1.is_rc,
            p.h2.ref_off,
            p.h2.is_rc,
        )
    });
    pairs.sort_unstable_by_key(|p| {
        (
            p.stratum,
            p.qual_sum,
            p.h1.total_mms + p.h2.total_mms,
            p.h1.ref_idx,
            p.h1.ref_off,
            p.h2.ref_off,
            p.h1.is_rc,
        )
    });
    let best_stratum = pairs[0].stratum;
    let in_best = pairs.iter().filter(|p| p.stratum == best_stratum).count() as u32;
    if args.strata {
        pairs.retain(|p| p.stratum == best_stratum);
    }
    let check_count = if args.strata {
        in_best
    } else {
        pairs.len() as u32
    };
    if let Some(m) = args.max_report_m {
        if check_count > m {
            return PairOutcome::MaxSuppressed;
        }
    }
    if let Some(m) = args.max_report_cap_m {
        if check_count > m {
            let pick = (read_id as usize) % (in_best as usize).max(1);
            let p = pairs[pick];
            return PairOutcome::Aligned(vec![p], in_best);
        }
    }
    let limit = if args.report_all {
        pairs.len()
    } else {
        (args.report_k as usize).min(pairs.len())
    };
    pairs.truncate(limit);
    PairOutcome::Aligned(pairs, in_best.saturating_sub(1))
}

#[inline]
fn trim_slice(s: &[u8], t5: usize, t3: usize) -> &[u8] {
    if t5 == 0 && t3 == 0 {
        return s;
    }
    if t5 + t3 >= s.len() {
        return &[];
    }
    &s[t5..s.len() - t3]
}

/// Zero-allocation parallel single-end FASTQ processor (CPU or GPU).
#[allow(clippy::too_many_arguments)]
fn process_flat_fastq_chunk(
    gpu: Option<&CudaBackend>,
    idx: &EbwtIndex,
    chunk: &FlatFastqChunk,
    args: &AlignArgs,
    qual_offset: u8,
    out_chunks: &mut Vec<Vec<u8>>,
    stats: &mut Stats,
    side: &mut SideWriters,
) -> Result<(), String> {
    let n = chunk.spans.len();
    if n == 0 {
        return Ok(());
    }
    let need_side = side.al.is_some() || side.un.is_some() || side.max.is_some();
    let raw = &chunk.raw;
    let spans = &chunk.spans;
    let first_id = chunk.first_id;

    struct ChunkRes {
        buf: Vec<u8>,
        al: u64,
        un: u64,
        sup: u64,
        rep: u64,
        tags: Vec<u8>,
    }

    if let Some(g) = gpu {
        // Pack flat seqs & rounded quals for GPU in one pass
        let do_maq_round = matches!(
            args.policy,
            AlignPolicy::MaqSeed {
                maq_round: true,
                ..
            }
        );
        let est_bytes = raw.len() / 2;
        let mut seqs = Vec::with_capacity(est_bytes);
        let mut quals = Vec::with_capacity(est_bytes);
        let mut offsets = Vec::with_capacity(n);
        let mut lengths = Vec::with_capacity(n);
        for &(_, _, ss, se, qs, qe) in spans {
            let s = trim_slice(&raw[ss as usize..se as usize], args.trim5, args.trim3);
            let q_raw = trim_slice(&raw[qs as usize..qe as usize], args.trim5, args.trim3);
            offsets.push(seqs.len() as u32);
            lengths.push(s.len() as u32);
            seqs.extend_from_slice(s);
            if do_maq_round {
                for i in 0..s.len() {
                    let pq = q_raw
                        .get(i)
                        .map(|&q| q.saturating_sub(qual_offset))
                        .unwrap_or(40);
                    quals.push(maq_round_qual(pq));
                }
            } else {
                for i in 0..s.len() {
                    let pq = q_raw
                        .get(i)
                        .map(|&q| q.saturating_sub(qual_offset))
                        .unwrap_or(40);
                    quals.push(pq);
                }
            }
        }
        let cfg = CudaAlignCfg::from_args(args);
        let stride = cfg.hit_stride as usize;
        let mut raw_hits = vec![CudaHit::default(); n * stride];
        let mut raw_counts = vec![0i32; n];
        g.align_se_batch(
            &seqs,
            &quals,
            &offsets,
            &lengths,
            &cfg,
            &mut raw_hits,
            &mut raw_counts,
        )?;

        let fmt_threads = args.threads.max(1).min(n);
        let chunk_sz = n.div_ceil(fmt_threads);
        let results: Vec<ChunkRes> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(fmt_threads);
            for t in 0..fmt_threads {
                let st = t * chunk_sz;
                if st >= n {
                    break;
                }
                let en = (st + chunk_sz).min(n);
                let sslice = &spans[st..en];
                let cslice = &raw_counts[st..en];
                let hslice = &raw_hits[st * stride..en * stride];
                handles.push(s.spawn(move || {
                    let mut sc = AlignScratch::new();
                    let mut fs = FormatScratch::new();
                    let mut buf = Vec::with_capacity(sslice.len() * 140);
                    let mut tags = if need_side {
                        Vec::with_capacity(sslice.len())
                    } else {
                        Vec::new()
                    };
                    let mut hit_vec: Vec<Hit> = Vec::with_capacity(stride);
                    let mut norm_q: Vec<u8> = Vec::with_capacity(256);
                    let (mut al, mut un, mut sup, mut rep) = (0u64, 0u64, 0u64, 0u64);
                    for (k, &(ns, ne, ss, se, qs, qe)) in sslice.iter().enumerate() {
                        let name = &raw[ns as usize..ne as usize];
                        let seq = trim_slice(&raw[ss as usize..se as usize], args.trim5, args.trim3);
                        let q_raw = trim_slice(&raw[qs as usize..qe as usize], args.trim5, args.trim3);
                        let rid = first_id + (st + k) as u64;
                        let cnt = cslice[k];
                        let oc = if cnt < 0 {
                            let tag = align_single_slices_reuse(idx, seq, q_raw, qual_offset, rid, args, &mut sc);
                            match tag {
                                OutcomeTag::Aligned(o) => ReadOutcome::Aligned(sc.hits.clone(), o),
                                OutcomeTag::Unaligned => ReadOutcome::Unaligned,
                                OutcomeTag::MaxSuppressed => ReadOutcome::MaxSuppressed,
                            }
                        } else {
                            hit_vec.clear();
                            let base = k * stride;
                            for j in 0..(cnt as usize) {
                                hit_vec.push(Hit::from(hslice[base + j]));
                            }
                            finalize_single_hits(&mut hit_vec, args, rid)
                        };
                        match &oc {
                            ReadOutcome::Aligned(v, _) => {
                                al += 1;
                                rep += v.len() as u64;
                                if need_side { tags.push(0); }
                            }
                            ReadOutcome::Unaligned => {
                                un += 1;
                                if need_side { tags.push(1); }
                            }
                            ReadOutcome::MaxSuppressed => {
                                sup += 1;
                                if need_side { tags.push(2); }
                            }
                        }
                        let q_out: &[u8] = if qual_offset == 33 && q_raw.len() == seq.len() {
                            q_raw
                        } else {
                            norm_q.clear();
                            for i in 0..seq.len() {
                                let pq = if i < q_raw.len() {
                                    q_raw[i].saturating_sub(qual_offset)
                                } else {
                                    40
                                };
                                norm_q.push(pq.saturating_add(33).min(126));
                            }
                            &norm_q
                        };
                        format_single_output_fast(idx, name, seq, q_out, &oc, args, &mut fs, &mut buf);
                    }
                    ChunkRes {
                        buf,
                        al,
                        un,
                        sup,
                        rep,
                        tags,
                    }
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        out_chunks.clear();
        let mut base_i = 0usize;
        for r in results {
            stats.aligned += r.al;
            stats.unaligned += r.un;
            stats.suppressed += r.sup;
            stats.reported_alns += r.rep;
            if need_side {
                for (k, &tag) in r.tags.iter().enumerate() {
                    let (ns, ne, ss, se, qs, qe) = spans[base_i + k];
                    let nm = &raw[ns as usize..ne as usize];
                    let sq = trim_slice(&raw[ss as usize..se as usize], args.trim5, args.trim3);
                    let ql = trim_slice(&raw[qs as usize..qe as usize], args.trim5, args.trim3);
                    let target = match tag {
                        0 => &mut side.al,
                        1 => &mut side.un,
                        _ => &mut side.max,
                    };
                    if let Some(w) = target {
                        SideWriters::write_fastq_slices(w, nm, sq, ql)
                            .map_err(|e| e.to_string())?;
                    }
                }
                base_i += r.tags.len();
            }
            out_chunks.push(r.buf);
        }
        stats.processed += n as u64;
        return Ok(());
    }

    // CPU zero-allocation parallel path!
    let n_threads = args.threads.min(n).max(1);
    let chunk_sz = n.div_ceil(n_threads);

    let run_slice = |st: usize, en: usize| -> ChunkRes {
        let sslice = &spans[st..en];
        let mut sc = AlignScratch::new();
        let mut fs = FormatScratch::new();
        let mut buf = Vec::with_capacity(sslice.len() * 140);
        let mut tags = if need_side {
            Vec::with_capacity(sslice.len())
        } else {
            Vec::new()
        };
        let mut norm_q: Vec<u8> = Vec::with_capacity(256);
        let (mut al, mut un, mut sup, mut rep) = (0u64, 0u64, 0u64, 0u64);
        for (k, &(ns, ne, ss, se, qs, qe)) in sslice.iter().enumerate() {
            let name = &raw[ns as usize..ne as usize];
            let seq = trim_slice(&raw[ss as usize..se as usize], args.trim5, args.trim3);
            let q_raw = trim_slice(&raw[qs as usize..qe as usize], args.trim5, args.trim3);
            let rid = first_id + (st + k) as u64;
            let tag = align_single_slices_reuse(idx, seq, q_raw, qual_offset, rid, args, &mut sc);
            match tag {
                OutcomeTag::Aligned(_) => {
                    al += 1;
                    rep += sc.hits.len() as u64;
                    if need_side { tags.push(0); }
                }
                OutcomeTag::Unaligned => {
                    un += 1;
                    if need_side { tags.push(1); }
                }
                OutcomeTag::MaxSuppressed => {
                    sup += 1;
                    if need_side { tags.push(2); }
                }
            }
            let q_out: &[u8] = if qual_offset == 33 && q_raw.len() == seq.len() {
                q_raw
            } else {
                norm_q.clear();
                for i in 0..seq.len() {
                    let pq = if i < q_raw.len() {
                        q_raw[i].saturating_sub(qual_offset)
                    } else {
                        40
                    };
                    norm_q.push(pq.saturating_add(33).min(126));
                }
                &norm_q
            };
            format_single_output_parts(idx, name, seq, q_out, &sc.hits, tag, args, &mut fs, &mut buf);
        }
        ChunkRes {
            buf,
            al,
            un,
            sup,
            rep,
            tags,
        }
    };

    let results: Vec<ChunkRes> = if n_threads == 1 {
        vec![run_slice(0, n)]
    } else {
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for t in 0..n_threads {
                let st = t * chunk_sz;
                if st >= n {
                    break;
                }
                let en = (st + chunk_sz).min(n);
                handles.push(s.spawn(move || run_slice(st, en)));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };

    out_chunks.clear();
    let mut base_i = 0usize;
    for r in results {
        stats.aligned += r.al;
        stats.unaligned += r.un;
        stats.suppressed += r.sup;
        stats.reported_alns += r.rep;
        if need_side {
            for (k, &tag) in r.tags.iter().enumerate() {
                let (ns, ne, ss, se, qs, qe) = spans[base_i + k];
                let nm = &raw[ns as usize..ne as usize];
                let sq = trim_slice(&raw[ss as usize..se as usize], args.trim5, args.trim3);
                let ql = trim_slice(&raw[qs as usize..qe as usize], args.trim5, args.trim3);
                let target = match tag {
                    0 => &mut side.al,
                    1 => &mut side.un,
                    _ => &mut side.max,
                };
                if let Some(w) = target {
                    SideWriters::write_fastq_slices(w, nm, sq, ql)
                        .map_err(|e| e.to_string())?;
                }
            }
            base_i += r.tags.len();
        }
        out_chunks.push(r.buf);
    }
    stats.processed += n as u64;
    Ok(())
}

fn process_batch_cpu(
    idx: &EbwtIndex,
    batch: &[ReadPair],
    args: &AlignArgs,
    out_chunks: &mut Vec<Vec<u8>>,
    stats: &mut Stats,
    side: &mut SideWriters,
) -> io::Result<()> {
    let n = batch.len();
    let n_threads = args.threads.min(n).max(1);
    let chunk_sz = n.div_ceil(n_threads);
    let need_side = side.al.is_some() || side.un.is_some() || side.max.is_some();

    struct ChunkResult {
        buf: Vec<u8>,
        aligned: u64,
        unaligned: u64,
        suppressed: u64,
        reported: u64,
        tags: Vec<u8>,
    }

    let run_slice = |slice: &[ReadPair]| -> ChunkResult {
        let mut sc = AlignScratch::new();
        let mut fs = FormatScratch::new();
        let mut buf = Vec::with_capacity(slice.len() * 160);
        let mut tags = if need_side {
            Vec::with_capacity(slice.len())
        } else {
            Vec::new()
        };
        let (mut al, mut un, mut sup, mut rep) = (0u64, 0u64, 0u64, 0u64);
        for pair in slice {
            if let Some(m2) = &pair.m2 {
                let tag = align_pair_cpu_reuse(idx, &pair.m1, m2, args, &mut sc);
                match tag {
                    OutcomeTag::Aligned(_) => {
                        al += 1;
                        rep += sc.pair_hits.len() as u64;
                        if need_side { tags.push(0); }
                    }
                    OutcomeTag::Unaligned => {
                        un += 1;
                        if need_side { tags.push(1); }
                    }
                    OutcomeTag::MaxSuppressed => {
                        sup += 1;
                        if need_side { tags.push(2); }
                    }
                }
                format_pair_output_parts(
                    idx,
                    &pair.m1.name,
                    &pair.m1.seq,
                    &pair.m1.qual,
                    &m2.name,
                    &m2.seq,
                    &m2.qual,
                    &sc.pair_hits,
                    tag,
                    args,
                    &mut fs,
                    &mut buf,
                );
            } else {
                let tag = align_single_cpu_reuse(idx, &pair.m1, args, &mut sc);
                match tag {
                    OutcomeTag::Aligned(_) => {
                        al += 1;
                        rep += sc.hits.len() as u64;
                        if need_side { tags.push(0); }
                    }
                    OutcomeTag::Unaligned => {
                        un += 1;
                        if need_side { tags.push(1); }
                    }
                    OutcomeTag::MaxSuppressed => {
                        sup += 1;
                        if need_side { tags.push(2); }
                    }
                }
                format_single_output_parts(
                    idx,
                    &pair.m1.name,
                    &pair.m1.seq,
                    &pair.m1.qual,
                    &sc.hits,
                    tag,
                    args,
                    &mut fs,
                    &mut buf,
                );
            }
        }
        ChunkResult {
            buf,
            aligned: al,
            unaligned: un,
            suppressed: sup,
            reported: rep,
            tags,
        }
    };

    let results: Vec<ChunkResult> = if n_threads == 1 {
        vec![run_slice(batch)]
    } else {
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for t in 0..n_threads {
                let start = t * chunk_sz;
                if start >= n {
                    break;
                }
                let end = (start + chunk_sz).min(n);
                let slice = &batch[start..end];
                handles.push(s.spawn(move || run_slice(slice)));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };

    out_chunks.clear();
    let mut base_i = 0usize;
    for r in results {
        stats.aligned += r.aligned;
        stats.unaligned += r.unaligned;
        stats.suppressed += r.suppressed;
        stats.reported_alns += r.reported;
        if need_side {
            for (k, &tag) in r.tags.iter().enumerate() {
                let rec = &batch[base_i + k].m1;
                let target = match tag {
                    0 => &mut side.al,
                    1 => &mut side.un,
                    _ => &mut side.max,
                };
                if let Some(w) = target {
                    SideWriters::write_fastq_slices(w, &rec.name, &rec.seq, &rec.qual)?;
                }
            }
            base_i += r.tags.len();
        }
        out_chunks.push(r.buf);
    }
    stats.processed += n as u64;
    Ok(())
}

fn process_batch_gpu(
    gpu: &CudaBackend,
    idx: &EbwtIndex,
    batch: &[ReadPair],
    args: &AlignArgs,
    out_chunks: &mut Vec<Vec<u8>>,
    stats: &mut Stats,
    side: &mut SideWriters,
) -> Result<(), String> {
    let n = batch.len();
    if n == 0 {
        return Ok(());
    }
    let is_pe = batch[0].m2.is_some();
    if is_pe && args.maxins.saturating_sub(args.minins) > 4096 {
        return process_batch_cpu(idx, batch, args, out_chunks, stats, side)
            .map_err(|e| e.to_string());
    }

    let do_maq_round = matches!(
        args.policy,
        AlignPolicy::MaqSeed {
            maq_round: true,
            ..
        }
    );
    let cfg = CudaAlignCfg::from_args(args);
    let need_side = side.al.is_some() || side.un.is_some() || side.max.is_some();

    if !is_pe {
        let tot_bytes: usize = batch.iter().map(|p| p.m1.seq.len()).sum();
        let mut seqs = Vec::with_capacity(tot_bytes);
        let mut quals = Vec::with_capacity(tot_bytes);
        let mut offsets = Vec::with_capacity(n);
        let mut lengths = Vec::with_capacity(n);
        for p in batch {
            offsets.push(seqs.len() as u32);
            lengths.push(p.m1.seq.len() as u32);
            seqs.extend_from_slice(&p.m1.seq);
            if do_maq_round {
                for &q in &p.m1.phred {
                    quals.push(maq_round_qual(q));
                }
            } else {
                quals.extend_from_slice(&p.m1.phred);
            }
        }
        let stride = cfg.hit_stride as usize;
        let mut raw_hits = vec![CudaHit::default(); n * stride];
        let mut raw_counts = vec![0i32; n];
        gpu.align_se_batch(
            &seqs,
            &quals,
            &offsets,
            &lengths,
            &cfg,
            &mut raw_hits,
            &mut raw_counts,
        )?;

        let fmt_threads = args.threads.max(1).min(n);
        let chunk_sz = n.div_ceil(fmt_threads);
        struct FmtChunk {
            buf: Vec<u8>,
            al: u64,
            un: u64,
            sup: u64,
            rep: u64,
            tags: Vec<u8>,
        }
        let chunks: Vec<FmtChunk> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(fmt_threads);
            for t in 0..fmt_threads {
                let st = t * chunk_sz;
                if st >= n {
                    break;
                }
                let en = (st + chunk_sz).min(n);
                let bslice = &batch[st..en];
                let cslice = &raw_counts[st..en];
                let hslice = &raw_hits[st * stride..en * stride];
                handles.push(s.spawn(move || {
                    let mut sc = AlignScratch::new();
                    let mut fs = FormatScratch::new();
                    let mut buf = Vec::with_capacity(bslice.len() * 140);
                    let mut tags = if need_side {
                        Vec::with_capacity(bslice.len())
                    } else {
                        Vec::new()
                    };
                    let mut hit_vec: Vec<Hit> = Vec::with_capacity(stride);
                    let (mut al, mut un, mut sup, mut rep) = (0u64, 0u64, 0u64, 0u64);
                    for (k, pair) in bslice.iter().enumerate() {
                        let cnt = cslice[k];
                        let oc = if cnt < 0 {
                            align_single_cpu(idx, &pair.m1, args, &mut sc)
                        } else {
                            hit_vec.clear();
                            let base = k * stride;
                            for j in 0..(cnt as usize) {
                                hit_vec.push(Hit::from(hslice[base + j]));
                            }
                            finalize_single_hits(&mut hit_vec, args, pair.m1.id)
                        };
                        match &oc {
                            ReadOutcome::Aligned(v, _) => {
                                al += 1;
                                rep += v.len() as u64;
                                if need_side { tags.push(0); }
                            }
                            ReadOutcome::Unaligned => {
                                un += 1;
                                if need_side { tags.push(1); }
                            }
                            ReadOutcome::MaxSuppressed => {
                                sup += 1;
                                if need_side { tags.push(2); }
                            }
                        }
                        format_single_output_fast(
                            idx,
                            &pair.m1.name,
                            &pair.m1.seq,
                            &pair.m1.qual,
                            &oc,
                            args,
                            &mut fs,
                            &mut buf,
                        );
                    }
                    FmtChunk {
                        buf,
                        al,
                        un,
                        sup,
                        rep,
                        tags,
                    }
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        out_chunks.clear();
        let mut base_i = 0usize;
        for c in chunks {
            stats.aligned += c.al;
            stats.unaligned += c.un;
            stats.suppressed += c.sup;
            stats.reported_alns += c.rep;
            if need_side {
                for (k, &tag) in c.tags.iter().enumerate() {
                    let rec = &batch[base_i + k].m1;
                    let target = match tag {
                        0 => &mut side.al,
                        1 => &mut side.un,
                        _ => &mut side.max,
                    };
                    if let Some(w) = target {
                        SideWriters::write_fastq_slices(w, &rec.name, &rec.seq, &rec.qual)
                            .map_err(|e| e.to_string())?;
                    }
                }
                base_i += c.tags.len();
            }
            out_chunks.push(c.buf);
        }
        stats.processed += n as u64;
        Ok(())
    } else {
        let tot1: usize = batch.iter().map(|p| p.m1.seq.len()).sum();
        let tot2: usize = batch.iter().map(|p| p.m2.as_ref().unwrap().seq.len()).sum();
        let mut seqs1 = Vec::with_capacity(tot1);
        let mut quals1 = Vec::with_capacity(tot1);
        let mut offsets1 = Vec::with_capacity(n);
        let mut lengths1 = Vec::with_capacity(n);
        let mut seqs2 = Vec::with_capacity(tot2);
        let mut quals2 = Vec::with_capacity(tot2);
        let mut offsets2 = Vec::with_capacity(n);
        let mut lengths2 = Vec::with_capacity(n);
        for p in batch {
            let m2 = p.m2.as_ref().unwrap();
            offsets1.push(seqs1.len() as u32);
            lengths1.push(p.m1.seq.len() as u32);
            seqs1.extend_from_slice(&p.m1.seq);
            offsets2.push(seqs2.len() as u32);
            lengths2.push(m2.seq.len() as u32);
            seqs2.extend_from_slice(&m2.seq);
            if do_maq_round {
                for &q in &p.m1.phred {
                    quals1.push(maq_round_qual(q));
                }
                for &q in &m2.phred {
                    quals2.push(maq_round_qual(q));
                }
            } else {
                quals1.extend_from_slice(&p.m1.phred);
                quals2.extend_from_slice(&m2.phred);
            }
        }
        let stride = cfg.hit_stride as usize;
        let mut raw_pairs = vec![CudaPairHit::default(); n * stride];
        let mut raw_counts = vec![0i32; n];
        gpu.align_pe_batch(
            &seqs1,
            &quals1,
            &offsets1,
            &lengths1,
            &seqs2,
            &quals2,
            &offsets2,
            &lengths2,
            &cfg,
            &mut raw_pairs,
            &mut raw_counts,
        )?;

        let fmt_threads = args.threads.max(1).min(n);
        let chunk_sz = n.div_ceil(fmt_threads);
        struct FmtChunk {
            buf: Vec<u8>,
            al: u64,
            un: u64,
            sup: u64,
            rep: u64,
        }
        let chunks: Vec<FmtChunk> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(fmt_threads);
            for t in 0..fmt_threads {
                let st = t * chunk_sz;
                if st >= n {
                    break;
                }
                let en = (st + chunk_sz).min(n);
                let bslice = &batch[st..en];
                let cslice = &raw_counts[st..en];
                let pslice = &raw_pairs[st * stride..en * stride];
                handles.push(s.spawn(move || {
                    let mut sc = AlignScratch::new();
                    let mut fs = FormatScratch::new();
                    let mut buf = Vec::with_capacity(bslice.len() * 256);
                    let (mut al, mut un, mut sup, mut rep) = (0u64, 0u64, 0u64, 0u64);
                    for (k, pair) in bslice.iter().enumerate() {
                        let m2 = pair.m2.as_ref().unwrap();
                        let cnt = cslice[k];
                        let oc = if cnt < 0 {
                            align_pair_cpu(idx, &pair.m1, m2, args, &mut sc)
                        } else {
                            let base = k * stride;
                            let pv: Vec<PairHit> = (0..(cnt as usize))
                                .map(|j| PairHit::from(pslice[base + j]))
                                .collect();
                            finalize_pair_from_gpu(pv, args, pair.m1.id)
                        };
                        match &oc {
                            PairOutcome::Aligned(v, _) => {
                                al += 1;
                                rep += v.len() as u64;
                            }
                            PairOutcome::Unaligned => un += 1,
                            PairOutcome::MaxSuppressed => sup += 1,
                        }
                        format_pair_output_fast(
                            idx,
                            &pair.m1.name,
                            &pair.m1.seq,
                            &pair.m1.qual,
                            &m2.name,
                            &m2.seq,
                            &m2.qual,
                            &oc,
                            args,
                            &mut fs,
                            &mut buf,
                        );
                    }
                    FmtChunk {
                        buf,
                        al,
                        un,
                        sup,
                        rep,
                    }
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        out_chunks.clear();
        for c in chunks {
            stats.aligned += c.al;
            stats.unaligned += c.un;
            stats.suppressed += c.sup;
            stats.reported_alns += c.rep;
            out_chunks.push(c.buf);
        }
        stats.processed += n as u64;
        Ok(())
    }
}

fn run_align(args: &AlignArgs) -> Result<(), String> {
    let t_start = Instant::now();
    configure_simd(args.simd);

    let gpu: Option<CudaBackend> = match args.device {
        DeviceMode::Cpu => None,
        DeviceMode::Gpu => {
            let b = CudaBackend::try_load()
                .map_err(|e| format!("--device gpu requested but CUDA unavailable: {e}"))?;
            Some(b)
        }
        DeviceMode::Auto => CudaBackend::try_load().ok(),
    };

    let idx = load_index(&args.ebwt_base).map_err(|e| format!("failed to load index: {e}"))?;

    if let Some(ref g) = gpu {
        g.upload_index(&idx)?;
    }

    let stdout_handle = io::stdout();
    let mut out_writer: BufWriter<Box<dyn Write>> = if let Some(ref path) = args.hit_file {
        let f = File::create(path).map_err(|e| format!("failed to create output '{path}': {e}"))?;
        BufWriter::with_capacity(2 << 20, Box::new(f))
    } else {
        BufWriter::with_capacity(2 << 20, Box::new(stdout_handle.lock()))
    };

    if args.sam {
        let hdr = format_sam_header(&idx, args);
        out_writer
            .write_all(hdr.as_bytes())
            .map_err(|e| format!("write error: {e}"))?;
    }

    let mut side = SideWriters::open(args).map_err(|e| format!("failed to open side output: {e}"))?;
    let mut stats = Stats {
        processed: 0,
        aligned: 0,
        unaligned: 0,
        suppressed: 0,
        reported_alns: 0,
    };

    let mut out_chunks: Vec<Vec<u8>> = Vec::new();
    let use_fast_fastq = args.mates1.is_empty()
        && args.tab12.is_empty()
        && args.input_format == InputFormat::Fastq
        && args.skip == 0
        && matches!(args.qual_encoding, QualEncoding::Phred33 | QualEncoding::Phred64);

    if use_fast_fastq {
        let q_off: u8 = if args.qual_encoding == QualEncoding::Phred64 {
            64
        } else {
            33
        };
        let mut reader = FastFastqReader::open(args.singles.clone())
            .map_err(|e| format!("failed to open input: {e}"))?;
        let mut chunk = FlatFastqChunk::new();
        let max_batch = if gpu.is_some() { 262_144 } else { 131_072 };
        let mut remaining = args.qupto;
        while remaining > 0 {
            let take = (remaining as usize).min(max_batch);
            let got = reader
                .read_chunk(take, &mut chunk)
                .map_err(|e| format!("input read error: {e}"))?;
            if got == 0 {
                break;
            }
            remaining = remaining.saturating_sub(got as u64);
            process_flat_fastq_chunk(
                gpu.as_ref(),
                &idx,
                &chunk,
                args,
                q_off,
                &mut out_chunks,
                &mut stats,
                &mut side,
            )?;
            for c in &out_chunks {
                if !c.is_empty() {
                    out_writer
                        .write_all(c)
                        .map_err(|e| format!("write error: {e}"))?;
                }
            }
        }
    } else {
        let mut stream = if !args.mates1.is_empty() {
            ReadStream::open_paired(
                args.mates1.clone(),
                args.mates2.clone(),
                args.input_format,
                args.qual_encoding,
                args.trim5,
                args.trim3,
            )
            .map_err(|e| format!("failed to open paired input: {e}"))?
        } else if !args.tab12.is_empty() {
            ReadStream::open_tab12(
                args.tab12.clone(),
                args.qual_encoding,
                args.trim5,
                args.trim3,
            )
            .map_err(|e| format!("failed to open --12 input: {e}"))?
        } else {
            ReadStream::open_single(
                args.singles.clone(),
                args.input_format,
                args.qual_encoding,
                args.trim5,
                args.trim3,
            )
            .map_err(|e| format!("failed to open input: {e}"))?
        };

        for _ in 0..args.skip {
            if stream
                .next_pair()
                .map_err(|e| format!("input read error: {e}"))?
                .is_none()
            {
                break;
            }
        }

        let batch_size = if gpu.is_some() { 131_072 } else { 65_536 };
        let mut batch: Vec<ReadPair> = Vec::with_capacity(batch_size);
        let mut remaining = args.qupto;

        while remaining > 0 {
            let take = (remaining as usize).min(batch_size);
            let got = stream
                .read_batch(take, &mut batch)
                .map_err(|e| format!("input read error: {e}"))?;
            if got == 0 {
                break;
            }
            remaining = remaining.saturating_sub(got as u64);

            if let Some(ref g) = gpu {
                process_batch_gpu(g, &idx, &batch, args, &mut out_chunks, &mut stats, &mut side)?;
            } else {
                process_batch_cpu(&idx, &batch, args, &mut out_chunks, &mut stats, &mut side)
                    .map_err(|e| format!("processing error: {e}"))?;
            }

            for chunk in &out_chunks {
                if !chunk.is_empty() {
                    out_writer
                        .write_all(chunk)
                        .map_err(|e| format!("write error: {e}"))?;
                }
            }
        }
    }

    out_writer.flush().map_err(|e| format!("flush error: {e}"))?;
    side.flush().map_err(|e| format!("flush side error: {e}"))?;

    if !args.quiet {
        let proc_f = stats.processed.max(1) as f64;
        eprintln!("# reads processed: {}", stats.processed);
        eprintln!(
            "# reads with at least one reported alignment: {} ({:.2}%)",
            stats.aligned,
            100.0 * (stats.aligned as f64) / proc_f
        );
        eprintln!(
            "# reads that failed to align: {} ({:.2}%)",
            stats.unaligned,
            100.0 * (stats.unaligned as f64) / proc_f
        );
        if stats.suppressed > 0 {
            eprintln!(
                "# reads with alignments suppressed due to -m: {} ({:.2}%)",
                stats.suppressed,
                100.0 * (stats.suppressed as f64) / proc_f
            );
        }
        eprintln!(
            "Reported {} alignments to 1 output stream(s)",
            stats.reported_alns
        );
        if args.time_report {
            eprintln!("Time elapsed: {:.3}s", t_start.elapsed().as_secs_f64());
        }
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match dispatch_and_parse(&args) {
        Err(e) => {
            eprintln!("Error: {e}");
            process::exit(1);
        }
        Ok(CommandMode::Build(b)) => {
            if b.show_help {
                print_build_help();
                return;
            }
            if b.show_version {
                println!("bowtie-build version {VERSION_STR}");
                return;
            }
            if let Err(e) = run_build(&b) {
                eprintln!("Error: {e}");
                process::exit(1);
            }
        }
        Ok(CommandMode::Align(a)) => {
            if a.show_help {
                print_bowtie_help();
                return;
            }
            if a.show_version {
                println!("bowtie version {VERSION_STR}");
                return;
            }
            if let Err(e) = run_align(&a) {
                eprintln!("Error: {e}");
                process::exit(1);
            }
        }
    }
}
