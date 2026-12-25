use crate::cli::Config;
use crate::fastq::{
    compress_gzip_member, GzMemberCompressor, OutputSink, RecordChunk, RecordSpan, SeqFormat,
    SeqReader,
};
use crate::trim::{
    combine_pair_verdict, evaluate_single_filter, modify_single_read, write_formatted_record,
    FilterVerdict, ReadWork, RunStats,
};
use std::collections::{BTreeMap, VecDeque};
use std::io;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

const CHUNK_TARGET_BYTES: usize = 768 * 1024;
const CHUNK_MAX_RECORDS_SE: usize = 2048;
const CHUNK_MAX_RECORDS_PE: usize = 1024;

struct ProcessedChunk {
    id: usize,
    out1: Vec<u8>,
    out2: Vec<u8>,
    too_short1: Vec<u8>,
    too_short2: Vec<u8>,
    too_long1: Vec<u8>,
    too_long2: Vec<u8>,
    untrimmed1: Vec<u8>,
    untrimmed2: Vec<u8>,
    info_out: Vec<u8>,
    stats: RunStats,
}

struct OutputSet {
    main1: OutputSink,
    main2: Option<OutputSink>,
    too_short1: Option<OutputSink>,
    too_short2: Option<OutputSink>,
    too_long1: Option<OutputSink>,
    too_long2: Option<OutputSink>,
    untrimmed1: Option<OutputSink>,
    untrimmed2: Option<OutputSink>,
    info_file: Option<OutputSink>,
}

impl OutputSet {
    fn open(cfg: &Config) -> io::Result<Self> {
        let lvl = cfg.compression_level;
        let main1 = OutputSink::open(cfg.output.as_deref(), lvl)?;
        let main2 = if cfg.is_paired && !cfg.interleaved {
            Some(OutputSink::open(cfg.paired_output.as_deref(), lvl)?)
        } else {
            None
        };
        let too_short1 = cfg
            .too_short_output
            .as_deref()
            .map(|p| OutputSink::open(Some(p), lvl))
            .transpose()?;
        let too_short2 = cfg
            .too_short_paired_output
            .as_deref()
            .map(|p| OutputSink::open(Some(p), lvl))
            .transpose()?;
        let too_long1 = cfg
            .too_long_output
            .as_deref()
            .map(|p| OutputSink::open(Some(p), lvl))
            .transpose()?;
        let too_long2 = cfg
            .too_long_paired_output
            .as_deref()
            .map(|p| OutputSink::open(Some(p), lvl))
            .transpose()?;
        let untrimmed1 = cfg
            .untrimmed_output
            .as_deref()
            .map(|p| OutputSink::open(Some(p), lvl))
            .transpose()?;
        let untrimmed2 = cfg
            .untrimmed_paired_output
            .as_deref()
            .map(|p| OutputSink::open(Some(p), lvl))
            .transpose()?;
        let info_file = cfg
            .info_file
            .as_deref()
            .map(|p| OutputSink::open(Some(p), lvl))
            .transpose()?;
        Ok(Self {
            main1,
            main2,
            too_short1,
            too_short2,
            too_long1,
            too_long2,
            untrimmed1,
            untrimmed2,
            info_file,
        })
    }

    fn write_chunk(&mut self, c: &ProcessedChunk) -> io::Result<()> {
        self.main1.write_prepared(&c.out1)?;
        if let Some(ref mut s) = self.main2 {
            s.write_prepared(&c.out2)?;
        }
        if let Some(ref mut s) = self.too_short1 {
            s.write_prepared(&c.too_short1)?;
        }
        if let Some(ref mut s) = self.too_short2 {
            s.write_prepared(&c.too_short2)?;
        }
        if let Some(ref mut s) = self.too_long1 {
            s.write_prepared(&c.too_long1)?;
        }
        if let Some(ref mut s) = self.too_long2 {
            s.write_prepared(&c.too_long2)?;
        }
        if let Some(ref mut s) = self.untrimmed1 {
            s.write_prepared(&c.untrimmed1)?;
        }
        if let Some(ref mut s) = self.untrimmed2 {
            s.write_prepared(&c.untrimmed2)?;
        }
        if let Some(ref mut s) = self.info_file {
            s.write_prepared(&c.info_out)?;
        }
        Ok(())
    }

    fn finish(&mut self) -> io::Result<()> {
        self.main1.finish()?;
        if let Some(ref mut s) = self.main2 {
            s.finish()?;
        }
        if let Some(ref mut s) = self.too_short1 {
            s.finish()?;
        }
        if let Some(ref mut s) = self.too_short2 {
            s.finish()?;
        }
        if let Some(ref mut s) = self.too_long1 {
            s.finish()?;
        }
        if let Some(ref mut s) = self.too_long2 {
            s.finish()?;
        }
        if let Some(ref mut s) = self.untrimmed1 {
            s.finish()?;
        }
        if let Some(ref mut s) = self.untrimmed2 {
            s.finish()?;
        }
        if let Some(ref mut s) = self.info_file {
            s.finish()?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct GzipFlags {
    main1: bool,
    main2: bool,
    too_short1: bool,
    too_short2: bool,
    too_long1: bool,
    too_long2: bool,
    untrimmed1: bool,
    untrimmed2: bool,
    info_file: bool,
    level: u32,
}

impl GzipFlags {
    fn any(&self) -> bool {
        self.main1
            || self.main2
            || self.too_short1
            || self.too_short2
            || self.too_long1
            || self.too_long2
            || self.untrimmed1
            || self.untrimmed2
            || self.info_file
    }

    fn from_outputs(o: &OutputSet, level: u32) -> Self {
        Self {
            main1: o.main1.is_gzip,
            main2: o.main2.as_ref().map(|s| s.is_gzip).unwrap_or(false),
            too_short1: o.too_short1.as_ref().map(|s| s.is_gzip).unwrap_or(false),
            too_short2: o.too_short2.as_ref().map(|s| s.is_gzip).unwrap_or(false),
            too_long1: o.too_long1.as_ref().map(|s| s.is_gzip).unwrap_or(false),
            too_long2: o.too_long2.as_ref().map(|s| s.is_gzip).unwrap_or(false),
            untrimmed1: o.untrimmed1.as_ref().map(|s| s.is_gzip).unwrap_or(false),
            untrimmed2: o.untrimmed2.as_ref().map(|s| s.is_gzip).unwrap_or(false),
            info_file: o.info_file.as_ref().map(|s| s.is_gzip).unwrap_or(false),
            level,
        }
    }
}

fn compress_slot(
    buf: &mut Vec<u8>,
    tmp: &mut Vec<u8>,
    gz_comp: &mut Option<GzMemberCompressor>,
    level: u32,
) -> io::Result<()> {
    if buf.is_empty() {
        return Ok(());
    }
    if let Some(ref mut comp) = gz_comp {
        comp.compress_into(buf, tmp)?;
        std::mem::swap(buf, tmp);
    } else {
        *buf = compress_gzip_member(buf, level)?;
    }
    Ok(())
}

fn process_se_chunk(
    id: usize,
    chunk: &RecordChunk,
    cfg: &Config,
    gz: GzipFlags,
    work: &mut ReadWork,
    gz_comp: &mut Option<GzMemberCompressor>,
    gz_tmp: &mut Vec<u8>,
) -> io::Result<ProcessedChunk> {
    let mut out1 = Vec::with_capacity(chunk.data.len());
    let mut too_short1 = Vec::new();
    let mut too_long1 = Vec::new();
    let mut untrimmed1 = Vec::new();
    let mut info_out = Vec::new();
    let mut stats = RunStats::new(cfg.adapters_r1.len(), 0);

    let has_ts = cfg.too_short_output.is_some();
    let has_tl = cfg.too_long_output.is_some();
    let has_ut = cfg.untrimmed_output.is_some();
    let has_info = cfg.info_file.is_some();

    for rec in &chunk.records {
        let header = chunk.header(rec);
        let seq_in = chunk.seq(rec);
        let qual_in = chunk.qual(rec);

        stats.reads_processed += 1;
        stats.r1_bp_in += seq_in.len() as u64;

        let res = modify_single_read(
            header,
            seq_in,
            qual_in,
            &cfg.adapters_r1,
            &cfg.cut_r1,
            cfg,
            work,
            &mut stats.r1_adapter_counts,
            if has_info { Some(&mut info_out) } else { None },
        );
        stats.r1_bp_qual_trimmed += res.qual_trimmed as u64;
        if res.has_adapter {
            stats.r1_with_adapters += 1;
        }
        if res.was_revcomp {
            stats.r1_revcomp += 1;
        }

        let seq_out: &[u8] = if res.used_mut_buf {
            &work.seq[res.start..res.end]
        } else {
            &seq_in[res.start..res.end]
        };
        let qual_out: Option<&[u8]> = qual_in.map(|q| {
            if res.used_mut_buf {
                &work.qual[res.start..res.end]
            } else {
                &q[res.start..res.end]
            }
        });

        let verdict = evaluate_single_filter(
            header,
            seq_out,
            qual_out,
            res.has_adapter,
            cfg.min_length.0,
            cfg.max_length.0,
            cfg,
            &work.ee_lut,
        );
        let ad_name = res.last_adapter_idx.map(|i| cfg.adapters_r1[i].name());

        match verdict {
            FilterVerdict::Keep => {
                if has_ut && !res.has_adapter {
                    write_formatted_record(
                        &mut untrimmed1,
                        chunk.is_fastq,
                        header,
                        seq_out,
                        qual_out,
                        res.was_revcomp,
                        ad_name,
                        cfg,
                    );
                } else {
                    stats.reads_written += 1;
                    stats.r1_bp_written += seq_out.len() as u64;
                    write_formatted_record(
                        &mut out1,
                        chunk.is_fastq,
                        header,
                        seq_out,
                        qual_out,
                        res.was_revcomp,
                        ad_name,
                        cfg,
                    );
                }
            }
            FilterVerdict::TooShort => {
                stats.reads_too_short += 1;
                if has_ts {
                    write_formatted_record(
                        &mut too_short1,
                        chunk.is_fastq,
                        header,
                        seq_out,
                        qual_out,
                        res.was_revcomp,
                        ad_name,
                        cfg,
                    );
                }
            }
            FilterVerdict::TooLong => {
                stats.reads_too_long += 1;
                if has_tl {
                    write_formatted_record(
                        &mut too_long1,
                        chunk.is_fastq,
                        header,
                        seq_out,
                        qual_out,
                        res.was_revcomp,
                        ad_name,
                        cfg,
                    );
                }
            }
            FilterVerdict::TooManyN => stats.reads_too_many_n += 1,
            FilterVerdict::TooManyEe => stats.reads_too_many_ee += 1,
            FilterVerdict::DiscardedCasava => stats.reads_discarded_casava += 1,
            FilterVerdict::DiscardedTrimmed => stats.reads_discarded_trimmed += 1,
            FilterVerdict::DiscardedUntrimmed => stats.reads_discarded_untrimmed += 1,
        }
    }

    if gz.main1 {
        compress_slot(&mut out1, gz_tmp, gz_comp, gz.level)?;
    }
    if gz.too_short1 {
        compress_slot(&mut too_short1, gz_tmp, gz_comp, gz.level)?;
    }
    if gz.too_long1 {
        compress_slot(&mut too_long1, gz_tmp, gz_comp, gz.level)?;
    }
    if gz.untrimmed1 {
        compress_slot(&mut untrimmed1, gz_tmp, gz_comp, gz.level)?;
    }
    if gz.info_file {
        compress_slot(&mut info_out, gz_tmp, gz_comp, gz.level)?;
    }

    Ok(ProcessedChunk {
        id,
        out1,
        out2: Vec::new(),
        too_short1,
        too_short2: Vec::new(),
        too_long1,
        too_long2: Vec::new(),
        untrimmed1,
        untrimmed2: Vec::new(),
        info_out,
        stats,
    })
}

#[allow(clippy::too_many_arguments)]
fn process_pe_chunk(
    id: usize,
    c1: &RecordChunk,
    c2: &RecordChunk,
    cfg: &Config,
    gz: GzipFlags,
    work1: &mut ReadWork,
    work2: &mut ReadWork,
    gz_comp: &mut Option<GzMemberCompressor>,
    gz_tmp: &mut Vec<u8>,
) -> io::Result<ProcessedChunk> {
    let mut out1 = Vec::with_capacity(c1.data.len());
    let mut out2 = Vec::with_capacity(c2.data.len());
    let mut too_short1 = Vec::new();
    let mut too_short2 = Vec::new();
    let mut too_long1 = Vec::new();
    let mut too_long2 = Vec::new();
    let mut untrimmed1 = Vec::new();
    let mut untrimmed2 = Vec::new();
    let mut info_out = Vec::new();
    let mut stats = RunStats::new(cfg.adapters_r1.len(), cfg.adapters_r2.len());

    let has_ts = cfg.too_short_output.is_some();
    let has_tl = cfg.too_long_output.is_some();
    let has_ut = cfg.untrimmed_output.is_some();
    let has_info = cfg.info_file.is_some();

    let n = c1.records.len().min(c2.records.len());
    for k in 0..n {
        let r1 = &c1.records[k];
        let r2 = &c2.records[k];
        let h1 = c1.header(r1);
        let s1 = c1.seq(r1);
        let q1 = c1.qual(r1);
        let h2 = c2.header(r2);
        let s2 = c2.seq(r2);
        let q2 = c2.qual(r2);

        stats.reads_processed += 1;
        stats.r1_bp_in += s1.len() as u64;
        stats.r2_bp_in += s2.len() as u64;

        let res1 = modify_single_read(
            h1,
            s1,
            q1,
            &cfg.adapters_r1,
            &cfg.cut_r1,
            cfg,
            work1,
            &mut stats.r1_adapter_counts,
            if has_info { Some(&mut info_out) } else { None },
        );
        let res2 = modify_single_read(
            h2,
            s2,
            q2,
            &cfg.adapters_r2,
            &cfg.cut_r2,
            cfg,
            work2,
            &mut stats.r2_adapter_counts,
            None,
        );

        stats.r1_bp_qual_trimmed += res1.qual_trimmed as u64;
        stats.r2_bp_qual_trimmed += res2.qual_trimmed as u64;
        if res1.has_adapter {
            stats.r1_with_adapters += 1;
        }
        if res2.has_adapter {
            stats.r2_with_adapters += 1;
        }
        if res1.was_revcomp {
            stats.r1_revcomp += 1;
        }
        if res2.was_revcomp {
            stats.r2_revcomp += 1;
        }

        let seq1_out: &[u8] = if res1.used_mut_buf {
            &work1.seq[res1.start..res1.end]
        } else {
            &s1[res1.start..res1.end]
        };
        let qual1_out: Option<&[u8]> = q1.map(|q| {
            if res1.used_mut_buf {
                &work1.qual[res1.start..res1.end]
            } else {
                &q[res1.start..res1.end]
            }
        });
        let seq2_out: &[u8] = if res2.used_mut_buf {
            &work2.seq[res2.start..res2.end]
        } else {
            &s2[res2.start..res2.end]
        };
        let qual2_out: Option<&[u8]> = q2.map(|q| {
            if res2.used_mut_buf {
                &work2.qual[res2.start..res2.end]
            } else {
                &q[res2.start..res2.end]
            }
        });

        let v1 = evaluate_single_filter(
            h1,
            seq1_out,
            qual1_out,
            res1.has_adapter,
            cfg.min_length.0,
            cfg.max_length.0,
            cfg,
            &work1.ee_lut,
        );
        let v2 = evaluate_single_filter(
            h2,
            seq2_out,
            qual2_out,
            res2.has_adapter,
            cfg.min_length.1,
            cfg.max_length.1,
            cfg,
            &work2.ee_lut,
        );
        let verdict = combine_pair_verdict(v1, v2, cfg.pair_filter);
        let ad1_name = res1.last_adapter_idx.map(|i| cfg.adapters_r1[i].name());
        let ad2_name = res2.last_adapter_idx.map(|i| cfg.adapters_r2[i].name());

        match verdict {
            FilterVerdict::Keep => {
                let both_untrimmed = !res1.has_adapter && !res2.has_adapter;
                if has_ut && both_untrimmed {
                    write_formatted_record(
                        &mut untrimmed1,
                        c1.is_fastq,
                        h1,
                        seq1_out,
                        qual1_out,
                        res1.was_revcomp,
                        ad1_name,
                        cfg,
                    );
                    write_formatted_record(
                        &mut untrimmed2,
                        c2.is_fastq,
                        h2,
                        seq2_out,
                        qual2_out,
                        res2.was_revcomp,
                        ad2_name,
                        cfg,
                    );
                } else {
                    stats.reads_written += 1;
                    stats.r1_bp_written += seq1_out.len() as u64;
                    stats.r2_bp_written += seq2_out.len() as u64;
                    if cfg.interleaved {
                        write_formatted_record(
                            &mut out1,
                            c1.is_fastq,
                            h1,
                            seq1_out,
                            qual1_out,
                            res1.was_revcomp,
                            ad1_name,
                            cfg,
                        );
                        write_formatted_record(
                            &mut out1,
                            c2.is_fastq,
                            h2,
                            seq2_out,
                            qual2_out,
                            res2.was_revcomp,
                            ad2_name,
                            cfg,
                        );
                    } else {
                        write_formatted_record(
                            &mut out1,
                            c1.is_fastq,
                            h1,
                            seq1_out,
                            qual1_out,
                            res1.was_revcomp,
                            ad1_name,
                            cfg,
                        );
                        write_formatted_record(
                            &mut out2,
                            c2.is_fastq,
                            h2,
                            seq2_out,
                            qual2_out,
                            res2.was_revcomp,
                            ad2_name,
                            cfg,
                        );
                    }
                }
            }
            FilterVerdict::TooShort => {
                stats.reads_too_short += 1;
                if has_ts {
                    write_formatted_record(
                        &mut too_short1,
                        c1.is_fastq,
                        h1,
                        seq1_out,
                        qual1_out,
                        res1.was_revcomp,
                        ad1_name,
                        cfg,
                    );
                    write_formatted_record(
                        &mut too_short2,
                        c2.is_fastq,
                        h2,
                        seq2_out,
                        qual2_out,
                        res2.was_revcomp,
                        ad2_name,
                        cfg,
                    );
                }
            }
            FilterVerdict::TooLong => {
                stats.reads_too_long += 1;
                if has_tl {
                    write_formatted_record(
                        &mut too_long1,
                        c1.is_fastq,
                        h1,
                        seq1_out,
                        qual1_out,
                        res1.was_revcomp,
                        ad1_name,
                        cfg,
                    );
                    write_formatted_record(
                        &mut too_long2,
                        c2.is_fastq,
                        h2,
                        seq2_out,
                        qual2_out,
                        res2.was_revcomp,
                        ad2_name,
                        cfg,
                    );
                }
            }
            FilterVerdict::TooManyN => stats.reads_too_many_n += 1,
            FilterVerdict::TooManyEe => stats.reads_too_many_ee += 1,
            FilterVerdict::DiscardedCasava => stats.reads_discarded_casava += 1,
            FilterVerdict::DiscardedTrimmed => stats.reads_discarded_trimmed += 1,
            FilterVerdict::DiscardedUntrimmed => stats.reads_discarded_untrimmed += 1,
        }
    }

    if gz.main1 {
        compress_slot(&mut out1, gz_tmp, gz_comp, gz.level)?;
    }
    if gz.main2 {
        compress_slot(&mut out2, gz_tmp, gz_comp, gz.level)?;
    }
    if gz.too_short1 {
        compress_slot(&mut too_short1, gz_tmp, gz_comp, gz.level)?;
    }
    if gz.too_short2 {
        compress_slot(&mut too_short2, gz_tmp, gz_comp, gz.level)?;
    }
    if gz.too_long1 {
        compress_slot(&mut too_long1, gz_tmp, gz_comp, gz.level)?;
    }
    if gz.too_long2 {
        compress_slot(&mut too_long2, gz_tmp, gz_comp, gz.level)?;
    }
    if gz.untrimmed1 {
        compress_slot(&mut untrimmed1, gz_tmp, gz_comp, gz.level)?;
    }
    if gz.untrimmed2 {
        compress_slot(&mut untrimmed2, gz_tmp, gz_comp, gz.level)?;
    }
    if gz.info_file {
        compress_slot(&mut info_out, gz_tmp, gz_comp, gz.level)?;
    }

    Ok(ProcessedChunk {
        id,
        out1,
        out2,
        too_short1,
        too_short2,
        too_long1,
        too_long2,
        untrimmed1,
        untrimmed2,
        info_out,
        stats,
    })
}

enum WorkItem {
    Se(usize, RecordChunk),
    Pe(usize, RecordChunk, RecordChunk),
}

struct BoundedQueue<T> {
    items: Mutex<(VecDeque<T>, bool)>,
    not_empty: Condvar,
    not_full: Condvar,
    cap: usize,
}

impl<T> BoundedQueue<T> {
    fn new(cap: usize) -> Self {
        Self {
            items: Mutex::new((VecDeque::with_capacity(cap), false)),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
            cap,
        }
    }

    fn push(&self, item: T) -> bool {
        let mut g = self.items.lock().unwrap();
        while g.0.len() >= self.cap && !g.1 {
            g = self.not_full.wait(g).unwrap();
        }
        if g.1 {
            return false;
        }
        g.0.push_back(item);
        self.not_empty.notify_one();
        true
    }

    fn close(&self) {
        let mut g = self.items.lock().unwrap();
        g.1 = true;
        self.not_empty.notify_all();
        self.not_full.notify_all();
    }

    fn pop(&self) -> Option<T> {
        let mut g = self.items.lock().unwrap();
        loop {
            if let Some(x) = g.0.pop_front() {
                self.not_full.notify_one();
                return Some(x);
            }
            if g.1 {
                return None;
            }
            g = self.not_empty.wait(g).unwrap();
        }
    }
}

pub fn run(cfg: &Config) -> io::Result<RunStats> {
    let mut outputs = OutputSet::open(cfg)?;
    let gz = GzipFlags::from_outputs(&outputs, cfg.compression_level);

    if cfg.cores <= 1 {
        return run_single_thread(cfg, &mut outputs, gz);
    }
    run_parallel(cfg, outputs, gz)
}

fn run_single_thread(
    cfg: &Config,
    outputs: &mut OutputSet,
    gz: GzipFlags,
) -> io::Result<RunStats> {
    let mut total = RunStats::new(cfg.adapters_r1.len(), cfg.adapters_r2.len());
    let mut work1 = ReadWork::new(cfg.quality_base);
    let mut gz_comp = if gz.any() {
        Some(GzMemberCompressor::new(gz.level))
    } else {
        None
    };
    let mut gz_tmp = Vec::new();

    if !cfg.is_paired {
        let mut reader = SeqReader::open(&cfg.input1)?;
        if reader.format == SeqFormat::Fastq {
            // Ultra-fast zero-copy, zero-allocation single-thread FASTQ loop!
            let mut recs = Vec::with_capacity(CHUNK_MAX_RECORDS_SE);
            let mut out1 = Vec::with_capacity(2 * 1024 * 1024);
            let mut too_short1 = Vec::new();
            let mut too_long1 = Vec::new();
            let mut untrimmed1 = Vec::new();
            let mut info_out = Vec::new();
            let has_ts = cfg.too_short_output.is_some();
            let has_tl = cfg.too_long_output.is_some();
            let has_ut = cfg.untrimmed_output.is_some();
            let has_info = cfg.info_file.is_some();

            while reader.next_fastq_inplace(
                CHUNK_TARGET_BYTES,
                CHUNK_MAX_RECORDS_SE,
                &mut recs,
                |data, spans| {
                    out1.clear();
                    too_short1.clear();
                    too_long1.clear();
                    untrimmed1.clear();
                    info_out.clear();
                    process_se_slice(
                        data,
                        spans,
                        true,
                        cfg,
                        &mut work1,
                        &mut total,
                        &mut out1,
                        &mut too_short1,
                        &mut too_long1,
                        &mut untrimmed1,
                        &mut info_out,
                        has_ts,
                        has_tl,
                        has_ut,
                        has_info,
                    );
                    if gz.main1 {
                        if !out1.is_empty() {
                            if let Some(ref mut comp) = gz_comp {
                                comp.compress_into(&out1, &mut gz_tmp)?;
                                outputs.main1.write_prepared(&gz_tmp)?;
                            } else {
                                let c = compress_gzip_member(&out1, gz.level)?;
                                outputs.main1.write_prepared(&c)?;
                            }
                        }
                    } else {
                        outputs.main1.write_prepared(&out1)?;
                    }
                    if let Some(ref mut s) = outputs.too_short1 {
                        if gz.too_short1 && !too_short1.is_empty() {
                            let c = compress_gzip_member(&too_short1, gz.level)?;
                            s.write_prepared(&c)?;
                        } else {
                            s.write_prepared(&too_short1)?;
                        }
                    }
                    if let Some(ref mut s) = outputs.too_long1 {
                        if gz.too_long1 && !too_long1.is_empty() {
                            let c = compress_gzip_member(&too_long1, gz.level)?;
                            s.write_prepared(&c)?;
                        } else {
                            s.write_prepared(&too_long1)?;
                        }
                    }
                    if let Some(ref mut s) = outputs.untrimmed1 {
                        if gz.untrimmed1 && !untrimmed1.is_empty() {
                            let c = compress_gzip_member(&untrimmed1, gz.level)?;
                            s.write_prepared(&c)?;
                        } else {
                            s.write_prepared(&untrimmed1)?;
                        }
                    }
                    if let Some(ref mut s) = outputs.info_file {
                        if gz.info_file && !info_out.is_empty() {
                            let c = compress_gzip_member(&info_out, gz.level)?;
                            s.write_prepared(&c)?;
                        } else {
                            s.write_prepared(&info_out)?;
                        }
                    }
                    Ok(())
                },
            )? {}
        } else {
            let mut id = 0usize;
            while let Some(chunk) =
                reader.next_chunk(CHUNK_TARGET_BYTES, CHUNK_MAX_RECORDS_SE, false)?
            {
                let processed =
                    process_se_chunk(id, &chunk, cfg, gz, &mut work1, &mut gz_comp, &mut gz_tmp)?;
                total.merge(&processed.stats);
                outputs.write_chunk(&processed)?;
                id += 1;
            }
        }
    } else if cfg.interleaved && cfg.input2.is_none() {
        let mut reader = SeqReader::open(&cfg.input1)?;
        let mut work2 = ReadWork::new(cfg.quality_base);
        let mut id = 0usize;
        while let Some(chunk) =
            reader.next_chunk(CHUNK_TARGET_BYTES, CHUNK_MAX_RECORDS_PE * 2, false)?
        {
            let (c1, c2) = split_interleaved_chunk(chunk);
            let processed = process_pe_chunk(
                id,
                &c1,
                &c2,
                cfg,
                gz,
                &mut work1,
                &mut work2,
                &mut gz_comp,
                &mut gz_tmp,
            )?;
            total.merge(&processed.stats);
            outputs.write_chunk(&processed)?;
            id += 1;
        }
    } else {
        let mut r1 = SeqReader::open(&cfg.input1)?;
        let mut r2 = SeqReader::open(cfg.input2.as_deref().unwrap())?;
        let mut work2 = ReadWork::new(cfg.quality_base);
        let mut id = 0usize;
        loop {
            let c1 = r1.next_chunk(CHUNK_TARGET_BYTES, CHUNK_MAX_RECORDS_PE, true)?;
            let c2 = match &c1 {
                Some(ch) => r2.next_chunk(CHUNK_TARGET_BYTES, ch.records.len(), true)?,
                None => r2.next_chunk(CHUNK_TARGET_BYTES, CHUNK_MAX_RECORDS_PE, true)?,
            };
            match (c1, c2) {
                (Some(ch1), Some(ch2)) => {
                    if ch1.records.len() != ch2.records.len() {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "paired-end files have different numbers of reads",
                        ));
                    }
                    let processed = process_pe_chunk(
                        id,
                        &ch1,
                        &ch2,
                        cfg,
                        gz,
                        &mut work1,
                        &mut work2,
                        &mut gz_comp,
                        &mut gz_tmp,
                    )?;
                    total.merge(&processed.stats);
                    outputs.write_chunk(&processed)?;
                    id += 1;
                }
                (None, None) => break,
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "paired-end files have different numbers of reads",
                    ));
                }
            }
        }
    }

    outputs.finish()?;
    Ok(total)
}

#[allow(clippy::too_many_arguments)]
fn process_se_slice(
    data: &[u8],
    records: &[RecordSpan],
    is_fastq: bool,
    cfg: &Config,
    work: &mut ReadWork,
    stats: &mut RunStats,
    out1: &mut Vec<u8>,
    too_short1: &mut Vec<u8>,
    too_long1: &mut Vec<u8>,
    untrimmed1: &mut Vec<u8>,
    info_out: &mut Vec<u8>,
    has_ts: bool,
    has_tl: bool,
    has_ut: bool,
    has_info: bool,
) {
    for rec in records {
        let header = &data[rec.h_start as usize..rec.h_end as usize];
        let seq_in = &data[rec.s_start as usize..rec.s_end as usize];
        let qual_in = if is_fastq {
            Some(&data[rec.q_start as usize..rec.q_end as usize])
        } else {
            None
        };

        stats.reads_processed += 1;
        stats.r1_bp_in += seq_in.len() as u64;

        let res = modify_single_read(
            header,
            seq_in,
            qual_in,
            &cfg.adapters_r1,
            &cfg.cut_r1,
            cfg,
            work,
            &mut stats.r1_adapter_counts,
            if has_info { Some(info_out) } else { None },
        );
        stats.r1_bp_qual_trimmed += res.qual_trimmed as u64;
        if res.has_adapter {
            stats.r1_with_adapters += 1;
        }
        if res.was_revcomp {
            stats.r1_revcomp += 1;
        }

        let seq_out: &[u8] = if res.used_mut_buf {
            &work.seq[res.start..res.end]
        } else {
            &seq_in[res.start..res.end]
        };
        let qual_out: Option<&[u8]> = qual_in.map(|q| {
            if res.used_mut_buf {
                &work.qual[res.start..res.end]
            } else {
                &q[res.start..res.end]
            }
        });

        let verdict = evaluate_single_filter(
            header,
            seq_out,
            qual_out,
            res.has_adapter,
            cfg.min_length.0,
            cfg.max_length.0,
            cfg,
            &work.ee_lut,
        );
        let ad_name = res.last_adapter_idx.map(|i| cfg.adapters_r1[i].name());

        match verdict {
            FilterVerdict::Keep => {
                if has_ut && !res.has_adapter {
                    write_formatted_record(
                        untrimmed1,
                        is_fastq,
                        header,
                        seq_out,
                        qual_out,
                        res.was_revcomp,
                        ad_name,
                        cfg,
                    );
                } else {
                    stats.reads_written += 1;
                    stats.r1_bp_written += seq_out.len() as u64;
                    write_formatted_record(
                        out1,
                        is_fastq,
                        header,
                        seq_out,
                        qual_out,
                        res.was_revcomp,
                        ad_name,
                        cfg,
                    );
                }
            }
            FilterVerdict::TooShort => {
                stats.reads_too_short += 1;
                if has_ts {
                    write_formatted_record(
                        too_short1,
                        is_fastq,
                        header,
                        seq_out,
                        qual_out,
                        res.was_revcomp,
                        ad_name,
                        cfg,
                    );
                }
            }
            FilterVerdict::TooLong => {
                stats.reads_too_long += 1;
                if has_tl {
                    write_formatted_record(
                        too_long1,
                        is_fastq,
                        header,
                        seq_out,
                        qual_out,
                        res.was_revcomp,
                        ad_name,
                        cfg,
                    );
                }
            }
            FilterVerdict::TooManyN => stats.reads_too_many_n += 1,
            FilterVerdict::TooManyEe => stats.reads_too_many_ee += 1,
            FilterVerdict::DiscardedCasava => stats.reads_discarded_casava += 1,
            FilterVerdict::DiscardedTrimmed => stats.reads_discarded_trimmed += 1,
            FilterVerdict::DiscardedUntrimmed => stats.reads_discarded_untrimmed += 1,
        }
    }
}

fn run_parallel(
    cfg: &Config,
    mut outputs: OutputSet,
    gz: GzipFlags,
) -> io::Result<RunStats> {
    let n_workers = cfg.cores.max(1);
    let q_cap = (n_workers / 2).clamp(4, 12);
    let in_q = Arc::new(BoundedQueue::<WorkItem>::new(q_cap));
    let out_q = Arc::new(BoundedQueue::<io::Result<ProcessedChunk>>::new(q_cap));

    let mut total = RunStats::new(cfg.adapters_r1.len(), cfg.adapters_r2.len());
    let mut run_err: Option<io::Error> = None;

    thread::scope(|scope| {
        // Spawn worker threads
        let mut worker_handles = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let iq = Arc::clone(&in_q);
            let oq = Arc::clone(&out_q);
            worker_handles.push(scope.spawn(move || {
                let mut w1 = ReadWork::new(cfg.quality_base);
                let mut w2 = ReadWork::new(cfg.quality_base);
                let mut gz_comp = if gz.any() {
                    Some(GzMemberCompressor::new(gz.level))
                } else {
                    None
                };
                let mut gz_tmp = Vec::new();
                while let Some(item) = iq.pop() {
                    let res = match item {
                        WorkItem::Se(id, ch) => {
                            process_se_chunk(id, &ch, cfg, gz, &mut w1, &mut gz_comp, &mut gz_tmp)
                        }
                        WorkItem::Pe(id, c1, c2) => process_pe_chunk(
                            id,
                            &c1,
                            &c2,
                            cfg,
                            gz,
                            &mut w1,
                            &mut w2,
                            &mut gz_comp,
                            &mut gz_tmp,
                        ),
                    };
                    if !oq.push(res) {
                        break;
                    }
                }
            }));
        }

        // Spawn ordered writer thread
        let iq_writer = Arc::clone(&in_q);
        let oq_rx = Arc::clone(&out_q);
        let writer_handle = scope.spawn(move || -> io::Result<RunStats> {
            let res = (|| -> io::Result<RunStats> {
                let mut pending: BTreeMap<usize, ProcessedChunk> = BTreeMap::new();
                let mut next_id = 0usize;
                let mut stats = RunStats::new(cfg.adapters_r1.len(), cfg.adapters_r2.len());
                while let Some(item) = oq_rx.pop() {
                    let chunk = item?;
                    pending.insert(chunk.id, chunk);
                    while let Some(c) = pending.remove(&next_id) {
                        stats.merge(&c.stats);
                        outputs.write_chunk(&c)?;
                        next_id += 1;
                    }
                }
                for (_, c) in pending {
                    stats.merge(&c.stats);
                    outputs.write_chunk(&c)?;
                }
                outputs.finish()?;
                Ok(stats)
            })();
            if res.is_err() {
                iq_writer.close();
                oq_rx.close();
            }
            res
        });

        // Spawn reader thread(s)
        let iq_reader = Arc::clone(&in_q);
        let reader_handle = scope.spawn(move || -> io::Result<()> {
            let res = (|| -> io::Result<()> {
                let mut id = 0usize;
                if !cfg.is_paired {
                    let mut reader = SeqReader::open(&cfg.input1)?;
                    while let Some(chunk) =
                        reader.next_chunk(CHUNK_TARGET_BYTES, CHUNK_MAX_RECORDS_SE, false)?
                    {
                        if !iq_reader.push(WorkItem::Se(id, chunk)) {
                            break;
                        }
                        id += 1;
                    }
                } else if cfg.interleaved && cfg.input2.is_none() {
                    let mut reader = SeqReader::open(&cfg.input1)?;
                    while let Some(chunk) =
                        reader.next_chunk(CHUNK_TARGET_BYTES, CHUNK_MAX_RECORDS_PE * 2, false)?
                    {
                        let (c1, c2) = split_interleaved_chunk(chunk);
                        if !iq_reader.push(WorkItem::Pe(id, c1, c2)) {
                            break;
                        }
                        id += 1;
                    }
                } else {
                    // Concurrent R1 + R2 readers reading exact lockstep chunks of CHUNK_MAX_RECORDS_PE
                    let p1 = cfg.input1.clone();
                    let p2 = cfg.input2.clone().unwrap();
                    let q_r1 = Arc::new(BoundedQueue::<io::Result<RecordChunk>>::new(4));
                    let q_r2 = Arc::new(BoundedQueue::<io::Result<RecordChunk>>::new(4));

                    let q1_tx = Arc::clone(&q_r1);
                    let q2_tx = Arc::clone(&q_r2);

                    let h1 = thread::spawn(move || {
                        match SeqReader::open(&p1) {
                            Ok(mut r) => loop {
                                match r.next_chunk(CHUNK_TARGET_BYTES, CHUNK_MAX_RECORDS_PE, true) {
                                    Ok(Some(ch)) => {
                                        if !q1_tx.push(Ok(ch)) {
                                            break;
                                        }
                                    }
                                    Ok(None) => break,
                                    Err(e) => {
                                        let _ = q1_tx.push(Err(e));
                                        break;
                                    }
                                }
                            },
                            Err(e) => {
                                let _ = q1_tx.push(Err(e));
                            }
                        }
                        q1_tx.close();
                    });

                    let h2 = thread::spawn(move || {
                        match SeqReader::open(&p2) {
                            Ok(mut r) => loop {
                                match r.next_chunk(CHUNK_TARGET_BYTES, CHUNK_MAX_RECORDS_PE, true) {
                                    Ok(Some(ch)) => {
                                        if !q2_tx.push(Ok(ch)) {
                                            break;
                                        }
                                    }
                                    Ok(None) => break,
                                    Err(e) => {
                                        let _ = q2_tx.push(Err(e));
                                        break;
                                    }
                                }
                            },
                            Err(e) => {
                                let _ = q2_tx.push(Err(e));
                            }
                        }
                        q2_tx.close();
                    });

                    let mut carry1: Option<RecordChunk> = None;
                    let mut carry2: Option<RecordChunk> = None;

                    let pe_res: io::Result<()> = loop {
                        let c1 = match carry1.take() {
                            Some(c) => Some(c),
                            None => match q_r1.pop() {
                                Some(Ok(c)) => Some(c),
                                Some(Err(e)) => break Err(e),
                                None => None,
                            },
                        };
                        let c2 = match carry2.take() {
                            Some(c) => Some(c),
                            None => match q_r2.pop() {
                                Some(Ok(c)) => Some(c),
                                Some(Err(e)) => break Err(e),
                                None => None,
                            },
                        };
                        match (c1, c2) {
                            (Some(ch1), Some(ch2)) => {
                                let n1 = ch1.records.len();
                                let n2 = ch2.records.len();
                                if n1 == n2 {
                                    if !iq_reader.push(WorkItem::Pe(id, ch1, ch2)) {
                                        break Ok(());
                                    }
                                    id += 1;
                                } else if n1 < n2 {
                                    let (head2, tail2) = split_chunk_at(ch2, n1);
                                    carry2 = Some(tail2);
                                    if !iq_reader.push(WorkItem::Pe(id, ch1, head2)) {
                                        break Ok(());
                                    }
                                    id += 1;
                                } else {
                                    let (head1, tail1) = split_chunk_at(ch1, n2);
                                    carry1 = Some(tail1);
                                    if !iq_reader.push(WorkItem::Pe(id, head1, ch2)) {
                                        break Ok(());
                                    }
                                    id += 1;
                                }
                            }
                            (None, None) => break Ok(()),
                            _ => {
                                break Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    "paired-end files have different numbers of reads",
                                ));
                            }
                        }
                    };
                    q_r1.close();
                    q_r2.close();
                    let _ = h1.join();
                    let _ = h2.join();
                    return pe_res;
                }
                Ok(())
            })();
            iq_reader.close();
            res
        });

        match reader_handle.join() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => run_err = Some(e),
            Err(_) => {
                run_err = Some(io::Error::other("reader thread panicked"));
            }
        }
        in_q.close();
        for h in worker_handles {
            let _ = h.join();
        }
        out_q.close();
        match writer_handle.join() {
            Ok(Ok(st)) => total = st,
            Ok(Err(e)) => {
                if run_err.is_none() {
                    run_err = Some(e);
                }
            }
            Err(_) => {
                if run_err.is_none() {
                    run_err = Some(io::Error::other("writer thread panicked"));
                }
            }
        }
    });

    if let Some(e) = run_err {
        return Err(e);
    }
    Ok(total)
}

fn split_chunk_at(mut chunk: RecordChunk, at: usize) -> (RecordChunk, RecordChunk) {
    let tail_recs = chunk.records.split_off(at);
    let tail_chunk = RecordChunk {
        data: Arc::clone(&chunk.data),
        records: tail_recs,
        is_fastq: chunk.is_fastq,
    };
    (chunk, tail_chunk)
}

fn split_interleaved_chunk(chunk: RecordChunk) -> (RecordChunk, RecordChunk) {
    let mut r1 = Vec::with_capacity(chunk.records.len() / 2);
    let mut r2 = Vec::with_capacity(chunk.records.len() / 2);
    for (idx, rec) in chunk.records.into_iter().enumerate() {
        if idx % 2 == 0 {
            r1.push(rec);
        } else {
            r2.push(rec);
        }
    }
    let data2 = Arc::clone(&chunk.data);
    (
        RecordChunk {
            data: chunk.data,
            records: r1,
            is_fastq: chunk.is_fastq,
        },
        RecordChunk {
            data: data2,
            records: r2,
            is_fastq: chunk.is_fastq,
        },
    )
}
