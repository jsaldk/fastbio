use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use flate2::write::GzEncoder;
use flate2::{Compress, Compression, FlushCompress, Status};

use crate::cli::Options;
use crate::detect;
use crate::fastq::{
    is_gz_path, open_input_reader, AsyncByteReader, BoundedQueue, FastqChunk, FastqReader,
};
use crate::filter::{evaluate_filter, FilterResult};
use crate::simd;
use crate::stats::WorkerStats;
use crate::trim;

const BATCH_SE: usize = 8192;
const BATCH_PE: usize = 4096;

#[derive(Clone, Debug)]
pub struct ResolvedConfig {
    pub adapter_r1: Option<Vec<u8>>,
    pub adapter_r2: Option<Vec<u8>>,
    pub adapter_r1_label: String,
    pub adapter_r2_label: String,
    pub enable_poly_g: bool,
    pub is_paired: bool,
}

#[derive(Default)]
struct OutputBuffers {
    out1: Vec<u8>,
    out2: Vec<u8>,
    merged: Vec<u8>,
    unpaired1: Vec<u8>,
    unpaired2: Vec<u8>,
    overlapped: Vec<u8>,
    failed: Vec<u8>,
}

impl OutputBuffers {
    fn clear(&mut self) {
        self.out1.clear();
        self.out2.clear();
        self.merged.clear();
        self.unpaired1.clear();
        self.unpaired2.clear();
        self.overlapped.clear();
        self.failed.clear();
    }
}

enum OutSink {
    None,
    Plain(BufWriter<Box<dyn Write + Send>>),
    GzStream(Box<GzEncoder<BufWriter<Box<dyn Write + Send>>>>),
    GzRaw(BufWriter<Box<dyn Write + Send>>),
}

impl OutSink {
    fn open(path: &str, use_stdout: bool, level: u32, parallel_gz: bool) -> io::Result<Self> {
        if path.is_empty() && !use_stdout {
            return Ok(OutSink::None);
        }
        let raw: Box<dyn Write + Send> = if use_stdout || path == "-" {
            Box::new(io::stdout())
        } else {
            Box::new(File::create(path)?)
        };
        let bw = BufWriter::with_capacity(1024 * 1024, raw);
        if !use_stdout && is_gz_path(path) {
            if parallel_gz {
                Ok(OutSink::GzRaw(bw))
            } else {
                Ok(OutSink::GzStream(Box::new(GzEncoder::new(
                    bw,
                    Compression::new(level),
                ))))
            }
        } else {
            Ok(OutSink::Plain(bw))
        }
    }

    fn is_parallel_gz(&self) -> bool {
        matches!(self, OutSink::GzRaw(_))
    }

    fn is_active(&self) -> bool {
        !matches!(self, OutSink::None)
    }

    fn write_bytes(&mut self, data: &[u8]) -> io::Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        match self {
            OutSink::None => Ok(()),
            OutSink::Plain(w) => w.write_all(data),
            OutSink::GzStream(enc) => enc.write_all(data),
            OutSink::GzRaw(w) => w.write_all(data),
        }
    }

    fn finish(self) -> io::Result<()> {
        match self {
            OutSink::None => Ok(()),
            OutSink::Plain(mut w) => w.flush(),
            OutSink::GzStream(enc) => {
                let mut w = enc.finish()?;
                w.flush()
            }
            OutSink::GzRaw(mut w) => w.flush(),
        }
    }
}

struct AllSinks {
    out1: OutSink,
    out2: OutSink,
    merged: OutSink,
    unpaired1: OutSink,
    unpaired2: OutSink,
    overlapped: OutSink,
    failed: OutSink,
    unpaired_shared: bool,
    wrote_out1: bool,
    wrote_out2: bool,
    wrote_merged: bool,
    wrote_unpaired1: bool,
    wrote_unpaired2: bool,
    wrote_overlapped: bool,
    wrote_failed: bool,
    compression: u32,
}

impl AllSinks {
    fn open(opt: &Options, parallel_gz: bool) -> io::Result<Self> {
        let unpaired_shared = !opt.unpaired1.is_empty() && opt.unpaired1 == opt.unpaired2;
        let out1_stdout = opt.stdout && !opt.merge;
        let merged_stdout = opt.stdout && opt.merge;
        let out1 = OutSink::open(&opt.out1, out1_stdout, opt.compression, parallel_gz)?;
        let out2 = if opt.stdout && !opt.merge {
            OutSink::None
        } else {
            OutSink::open(&opt.out2, false, opt.compression, parallel_gz)?
        };
        let merged = OutSink::open(&opt.merged_out, merged_stdout, opt.compression, parallel_gz)?;
        let unpaired1 = OutSink::open(&opt.unpaired1, false, opt.compression, parallel_gz)?;
        let unpaired2 = if unpaired_shared {
            OutSink::None
        } else {
            OutSink::open(&opt.unpaired2, false, opt.compression, parallel_gz)?
        };
        let overlapped = OutSink::open(&opt.overlapped_out, false, opt.compression, parallel_gz)?;
        let failed = OutSink::open(&opt.failed_out, false, opt.compression, parallel_gz)?;
        Ok(Self {
            out1,
            out2,
            merged,
            unpaired1,
            unpaired2,
            overlapped,
            failed,
            unpaired_shared,
            wrote_out1: false,
            wrote_out2: false,
            wrote_merged: false,
            wrote_unpaired1: false,
            wrote_unpaired2: false,
            wrote_overlapped: false,
            wrote_failed: false,
            compression: opt.compression,
        })
    }

    fn write_buffers(&mut self, bufs: &OutputBuffers) -> io::Result<()> {
        if !bufs.out1.is_empty() {
            self.out1.write_bytes(&bufs.out1)?;
            self.wrote_out1 = true;
        }
        if !bufs.out2.is_empty() {
            self.out2.write_bytes(&bufs.out2)?;
            self.wrote_out2 = true;
        }
        if !bufs.merged.is_empty() {
            self.merged.write_bytes(&bufs.merged)?;
            self.wrote_merged = true;
        }
        if !bufs.unpaired1.is_empty() {
            self.unpaired1.write_bytes(&bufs.unpaired1)?;
            self.wrote_unpaired1 = true;
        }
        if !bufs.unpaired2.is_empty() {
            if self.unpaired_shared {
                self.unpaired1.write_bytes(&bufs.unpaired2)?;
                self.wrote_unpaired1 = true;
            } else {
                self.unpaired2.write_bytes(&bufs.unpaired2)?;
                self.wrote_unpaired2 = true;
            }
        }
        if !bufs.overlapped.is_empty() {
            self.overlapped.write_bytes(&bufs.overlapped)?;
            self.wrote_overlapped = true;
        }
        if !bufs.failed.is_empty() {
            self.failed.write_bytes(&bufs.failed)?;
            self.wrote_failed = true;
        }
        Ok(())
    }

    fn finish(mut self) -> io::Result<()> {
        let empty_gz = compress_member(&[], self.compression)?;
        if self.out1.is_parallel_gz() && !self.wrote_out1 {
            self.out1.write_bytes(&empty_gz)?;
        }
        if self.out2.is_parallel_gz() && !self.wrote_out2 {
            self.out2.write_bytes(&empty_gz)?;
        }
        if self.merged.is_parallel_gz() && !self.wrote_merged {
            self.merged.write_bytes(&empty_gz)?;
        }
        if self.unpaired1.is_parallel_gz() && !self.wrote_unpaired1 {
            self.unpaired1.write_bytes(&empty_gz)?;
        }
        if self.unpaired2.is_parallel_gz() && !self.wrote_unpaired2 {
            self.unpaired2.write_bytes(&empty_gz)?;
        }
        if self.overlapped.is_parallel_gz() && !self.wrote_overlapped {
            self.overlapped.write_bytes(&empty_gz)?;
        }
        if self.failed.is_parallel_gz() && !self.wrote_failed {
            self.failed.write_bytes(&empty_gz)?;
        }
        self.out1.finish()?;
        self.out2.finish()?;
        self.merged.finish()?;
        self.unpaired1.finish()?;
        self.unpaired2.finish()?;
        self.overlapped.finish()?;
        self.failed.finish()?;
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct GzFlags {
    out1: bool,
    out2: bool,
    merged: bool,
    unpaired1: bool,
    unpaired2: bool,
    overlapped: bool,
    failed: bool,
    unpaired_shared: bool,
    level: u32,
}

struct GzCompressor {
    comp: Compress,
    scratch: Vec<u8>,
}

impl GzCompressor {
    fn new(level: u32) -> Self {
        Self {
            comp: Compress::new_gzip(Compression::new(level), 15),
            scratch: Vec::with_capacity(512 * 1024),
        }
    }

    fn compress_swap(&mut self, buf: &mut Vec<u8>) -> io::Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        self.comp.reset();
        self.scratch.clear();
        let need = buf.len() / 3 + 128;
        if self.scratch.capacity() < need {
            self.scratch.reserve(need - self.scratch.capacity());
        }
        let mut in_off = 0usize;
        loop {
            if self.scratch.capacity() == self.scratch.len() {
                let grow = (self.scratch.len() / 2).max(64 * 1024);
                self.scratch.reserve(grow);
            }
            let prev_in = self.comp.total_in() as usize;
            let status = self
                .comp
                .compress_vec(&buf[in_off..], &mut self.scratch, FlushCompress::Finish)
                .map_err(io::Error::other)?;
            in_off = self.comp.total_in() as usize;
            match status {
                Status::StreamEnd => break,
                Status::Ok | Status::BufError => {
                    if in_off == prev_in && self.scratch.capacity() == self.scratch.len() {
                        self.scratch.reserve(64 * 1024);
                    }
                }
            }
        }
        std::mem::swap(buf, &mut self.scratch);
        self.scratch.clear();
        Ok(())
    }
}

fn compress_member(data: &[u8], level: u32) -> io::Result<Vec<u8>> {
    let mut enc = GzEncoder::new(Vec::with_capacity(data.len() / 3 + 64), Compression::new(level));
    enc.write_all(data)?;
    enc.finish()
}

fn maybe_compress_buffers(
    bufs: &mut OutputBuffers,
    gz: GzFlags,
    comp: &mut GzCompressor,
) -> io::Result<()> {
    if gz.out1 && !bufs.out1.is_empty() {
        comp.compress_swap(&mut bufs.out1)?;
    }
    if gz.out2 && !bufs.out2.is_empty() {
        comp.compress_swap(&mut bufs.out2)?;
    }
    if gz.merged && !bufs.merged.is_empty() {
        comp.compress_swap(&mut bufs.merged)?;
    }
    if gz.unpaired_shared {
        if !bufs.unpaired2.is_empty() {
            bufs.unpaired1.extend_from_slice(&bufs.unpaired2);
            bufs.unpaired2.clear();
        }
        if gz.unpaired1 && !bufs.unpaired1.is_empty() {
            comp.compress_swap(&mut bufs.unpaired1)?;
        }
    } else {
        if gz.unpaired1 && !bufs.unpaired1.is_empty() {
            comp.compress_swap(&mut bufs.unpaired1)?;
        }
        if gz.unpaired2 && !bufs.unpaired2.is_empty() {
            comp.compress_swap(&mut bufs.unpaired2)?;
        }
    }
    if gz.overlapped && !bufs.overlapped.is_empty() {
        comp.compress_swap(&mut bufs.overlapped)?;
    }
    if gz.failed && !bufs.failed.is_empty() {
        comp.compress_swap(&mut bufs.failed)?;
    }
    Ok(())
}

#[inline]
fn write_fastq_rec(dst: &mut Vec<u8>, hdr: &[u8], seq: &[u8], qual: &[u8]) {
    let total = hdr.len() + seq.len() + qual.len() + 5;
    dst.reserve(total);
    let base = dst.len();
    unsafe {
        let mut p = dst.as_mut_ptr().add(base);
        std::ptr::copy_nonoverlapping(hdr.as_ptr(), p, hdr.len());
        p = p.add(hdr.len());
        *p = b'\n';
        p = p.add(1);
        std::ptr::copy_nonoverlapping(seq.as_ptr(), p, seq.len());
        p = p.add(seq.len());
        p.copy_from_nonoverlapping(b"\n+\n".as_ptr(), 3);
        p = p.add(3);
        std::ptr::copy_nonoverlapping(qual.as_ptr(), p, qual.len());
        p = p.add(qual.len());
        *p = b'\n';
        dst.set_len(base + total);
    }
}

#[inline]
fn write_failed_custom(dst: &mut Vec<u8>, hdr: &[u8], tag: &[u8], seq: &[u8], qual: &[u8]) {
    let tag_extra = if tag.is_empty() { 0 } else { 1 + tag.len() };
    let total = hdr.len() + tag_extra + seq.len() + qual.len() + 5;
    dst.reserve(total);
    let base = dst.len();
    unsafe {
        let mut p = dst.as_mut_ptr().add(base);
        std::ptr::copy_nonoverlapping(hdr.as_ptr(), p, hdr.len());
        p = p.add(hdr.len());
        if !tag.is_empty() {
            *p = b' ';
            p = p.add(1);
            std::ptr::copy_nonoverlapping(tag.as_ptr(), p, tag.len());
            p = p.add(tag.len());
        }
        *p = b'\n';
        p = p.add(1);
        std::ptr::copy_nonoverlapping(seq.as_ptr(), p, seq.len());
        p = p.add(seq.len());
        p.copy_from_nonoverlapping(b"\n+\n".as_ptr(), 3);
        p = p.add(3);
        std::ptr::copy_nonoverlapping(qual.as_ptr(), p, qual.len());
        p = p.add(qual.len());
        *p = b'\n';
        dst.set_len(base + total);
    }
}

#[inline]
fn write_failed_rec(dst: &mut Vec<u8>, hdr: &[u8], reason: FilterResult, seq: &[u8], qual: &[u8]) {
    write_failed_custom(dst, hdr, reason.reason_tag().as_bytes(), seq, qual);
}

struct WorkerScratch {
    p64_q1: Vec<u8>,
    p64_q2: Vec<u8>,
    s1: Vec<u8>,
    q1: Vec<u8>,
    s2: Vec<u8>,
    q2: Vec<u8>,
    rc2: Vec<u8>,
    m_hdr: Vec<u8>,
    m_seq: Vec<u8>,
    m_qual: Vec<u8>,
}

impl WorkerScratch {
    fn new() -> Self {
        Self {
            p64_q1: Vec::with_capacity(512),
            p64_q2: Vec::with_capacity(512),
            s1: Vec::with_capacity(512),
            q1: Vec::with_capacity(512),
            s2: Vec::with_capacity(512),
            q2: Vec::with_capacity(512),
            rc2: Vec::with_capacity(512),
            m_hdr: Vec::with_capacity(256),
            m_seq: Vec::with_capacity(512),
            m_qual: Vec::with_capacity(512),
        }
    }
}

#[derive(Clone, Copy)]
struct ActiveOutputs {
    out1: bool,
    out2: bool,
    merged: bool,
    unpaired1: bool,
    unpaired2: bool,
    overlapped: bool,
    failed: bool,
    stdout_interleaved: bool,
}

fn process_se_chunk(
    chunk: &FastqChunk,
    opt: &Options,
    cfg: &ResolvedConfig,
    act: ActiveOutputs,
    stats: &mut WorkerStats,
    scratch: &mut WorkerScratch,
    out: &mut OutputBuffers,
) {
    let qual_cutoff = 33u8.saturating_add(opt.qualified_quality_phred);
    let need_cx = opt.low_complexity_filter;
    let adap_r1 = cfg.adapter_r1.as_deref();
    let has_fasta = !opt.fasta_adapters.is_empty();

    if act.out1 && out.out1.capacity() < chunk.data.len() {
        out.out1.reserve(chunk.data.len() - out.out1.capacity());
    }

    for sp in &chunk.spans {
        let hdr = &chunk.data[sp.h_start as usize..sp.h_end as usize];
        let raw_seq = &chunk.data[sp.s_start as usize..sp.s_end as usize];
        let raw_qual = &chunk.data[sp.q_start as usize..sp.q_end as usize];

        let (seq_ref, qual_ref): (&[u8], &[u8]) = if opt.phred64 {
            scratch.p64_q1.clear();
            scratch.p64_q1.extend_from_slice(raw_qual);
            simd::phred64_to_33(&mut scratch.p64_q1);
            (raw_seq, &scratch.p64_q1)
        } else {
            (raw_seq, raw_qual)
        };

        // 1. SIMD before-metrics + duplication (defer ReadStats::record to deduplicate untrimmed passes!)
        let m_before = simd::scan_read_metrics(seq_ref, qual_ref, qual_cutoff, need_cx);
        stats.dup.record_se(seq_ref);

        // 2. Fixed trim + sliding-window quality cut (-f, -t, -5, -3, -r)
        let (start, mut end, _emptied_by_qcut) =
            trim::trim_and_cut(seq_ref, qual_ref, opt.trim_front1, opt.trim_tail1, opt);
        if start >= end {
            stats.r1_before.record(seq_ref, qual_ref, &m_before);
            let res = FilterResult::FailTooShort;
            stats.filtering.record_fail(res, 1);
            if act.failed {
                write_failed_rec(&mut out.failed, hdr, res, seq_ref, qual_ref);
            }
            continue;
        }

        // 3. PolyG trimming (before adapter!)
        if cfg.enable_poly_g {
            let new_len = trim::trim_poly_g(&seq_ref[start..end], opt.poly_g_min_len);
            end = start + new_len;
        }

        // 4. Adapter trimming
        if !opt.disable_adapter_trimming && end > start {
            if let Some(ad) = adap_r1 {
                if let Some(cut) = trim::trim_adapter_by_seq(&seq_ref[start..end], ad) {
                    let trimmed_slice = &seq_ref[start + cut..end];
                    stats.adapter.record_trim(false, trimmed_slice);
                    end = start + cut;
                }
            }
            if has_fasta && end > start {
                if let Some(cut) =
                    trim::trim_adapter_by_fasta(&seq_ref[start..end], &opt.fasta_adapters)
                {
                    let trimmed_slice = &seq_ref[start + cut..end];
                    stats.adapter.record_trim(false, trimmed_slice);
                    end = start + cut;
                }
            }
        }

        // 5. PolyX trimming (after adapter!)
        if opt.trim_poly_x && end > start {
            let new_len = trim::trim_poly_x(&seq_ref[start..end], opt.poly_x_min_len);
            end = start + new_len;
        }

        // 6. Max-length tail truncation (-b)
        if opt.max_len1 > 0 && end - start > opt.max_len1 {
            end = start + opt.max_len1;
        }

        let final_seq = &seq_ref[start..end];
        let final_qual = &qual_ref[start..end];
        let untrimmed = start == 0 && end == seq_ref.len();

        let m_after = if untrimmed {
            m_before
        } else {
            simd::scan_read_metrics(final_seq, final_qual, qual_cutoff, need_cx)
        };

        let fres = evaluate_filter(final_seq.len(), &m_after, opt);
        if fres == FilterResult::Pass {
            stats.filtering.passed_filter_reads += 1;
            if untrimmed {
                // Single pass recorded into r1_both (folded into both before & after at end!)
                stats.r1_both.record(seq_ref, qual_ref, &m_before);
            } else {
                stats.r1_before.record(seq_ref, qual_ref, &m_before);
                stats.r1_after.record(final_seq, final_qual, &m_after);
            }
            if act.out1 {
                write_fastq_rec(&mut out.out1, hdr, final_seq, final_qual);
            }
        } else {
            stats.r1_before.record(seq_ref, qual_ref, &m_before);
            stats.filtering.record_fail(fres, 1);
            if act.failed {
                write_failed_rec(&mut out.failed, hdr, fres, final_seq, final_qual);
            }
        }
    }
}

struct PairCtx<'a> {
    opt: &'a Options,
    cfg: &'a ResolvedConfig,
    act: ActiveOutputs,
    stats: &'a mut WorkerStats,
    scratch: &'a mut WorkerScratch,
    out: &'a mut OutputBuffers,
}

fn process_pe_chunk(c1: &FastqChunk, c2: &FastqChunk, ctx: &mut PairCtx<'_>) {
    let qual_cutoff = 33u8.saturating_add(ctx.opt.qualified_quality_phred);
    let need_cx = ctx.opt.low_complexity_filter;
    let adap_r1 = ctx.cfg.adapter_r1.as_deref();
    let adap_r2 = ctx.cfg.adapter_r2.as_deref();
    let has_fasta = !ctx.opt.fasta_adapters.is_empty();
    let npairs = c1.spans.len().min(c2.spans.len());

    if ctx.act.out1 && ctx.out.out1.capacity() < c1.data.len() {
        ctx.out.out1.reserve(c1.data.len() - ctx.out.out1.capacity());
    }
    if ctx.act.out2 && ctx.out.out2.capacity() < c2.data.len() {
        ctx.out.out2.reserve(c2.data.len() - ctx.out.out2.capacity());
    }

    for idx in 0..npairs {
        let sp1 = &c1.spans[idx];
        let sp2 = &c2.spans[idx];
        process_single_pair(
            &c1.data[sp1.h_start as usize..sp1.h_end as usize],
            &c1.data[sp1.s_start as usize..sp1.s_end as usize],
            &c1.data[sp1.q_start as usize..sp1.q_end as usize],
            &c2.data[sp2.h_start as usize..sp2.h_end as usize],
            &c2.data[sp2.s_start as usize..sp2.s_end as usize],
            &c2.data[sp2.q_start as usize..sp2.q_end as usize],
            ctx.opt,
            ctx.cfg,
            ctx.act,
            qual_cutoff,
            need_cx,
            adap_r1,
            adap_r2,
            has_fasta,
            ctx.stats,
            ctx.scratch,
            ctx.out,
        );
    }
}

fn process_pe_interleaved_chunk(chunk: &FastqChunk, ctx: &mut PairCtx<'_>) {
    let qual_cutoff = 33u8.saturating_add(ctx.opt.qualified_quality_phred);
    let need_cx = ctx.opt.low_complexity_filter;
    let adap_r1 = ctx.cfg.adapter_r1.as_deref();
    let adap_r2 = ctx.cfg.adapter_r2.as_deref();
    let has_fasta = !ctx.opt.fasta_adapters.is_empty();
    let npairs = chunk.spans.len() / 2;

    for idx in 0..npairs {
        let sp1 = &chunk.spans[idx * 2];
        let sp2 = &chunk.spans[idx * 2 + 1];
        process_single_pair(
            &chunk.data[sp1.h_start as usize..sp1.h_end as usize],
            &chunk.data[sp1.s_start as usize..sp1.s_end as usize],
            &chunk.data[sp1.q_start as usize..sp1.q_end as usize],
            &chunk.data[sp2.h_start as usize..sp2.h_end as usize],
            &chunk.data[sp2.s_start as usize..sp2.s_end as usize],
            &chunk.data[sp2.q_start as usize..sp2.q_end as usize],
            ctx.opt,
            ctx.cfg,
            ctx.act,
            qual_cutoff,
            need_cx,
            adap_r1,
            adap_r2,
            has_fasta,
            ctx.stats,
            ctx.scratch,
            ctx.out,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn process_single_pair(
    h1: &[u8],
    raw_s1: &[u8],
    raw_q1: &[u8],
    h2: &[u8],
    raw_s2: &[u8],
    raw_q2: &[u8],
    opt: &Options,
    cfg: &ResolvedConfig,
    act: ActiveOutputs,
    qual_cutoff: u8,
    need_cx: bool,
    adap_r1: Option<&[u8]>,
    adap_r2: Option<&[u8]>,
    has_fasta: bool,
    stats: &mut WorkerStats,
    scratch: &mut WorkerScratch,
    out: &mut OutputBuffers,
) {
    let (s1_raw, q1_raw, s2_raw, q2_raw): (&[u8], &[u8], &[u8], &[u8]) = if opt.phred64 {
        scratch.p64_q1.clear();
        scratch.p64_q1.extend_from_slice(raw_q1);
        simd::phred64_to_33(&mut scratch.p64_q1);
        scratch.p64_q2.clear();
        scratch.p64_q2.extend_from_slice(raw_q2);
        simd::phred64_to_33(&mut scratch.p64_q2);
        (raw_s1, &scratch.p64_q1, raw_s2, &scratch.p64_q2)
    } else {
        (raw_s1, raw_q1, raw_s2, raw_q2)
    };

    // 1. SIMD before-metrics + duplication (defer ReadStats::record to deduplicate untrimmed passing pairs!)
    let m1_before = simd::scan_read_metrics(s1_raw, q1_raw, qual_cutoff, need_cx);
    let m2_before = simd::scan_read_metrics(s2_raw, q2_raw, qual_cutoff, need_cx);
    stats.dup.record_pe(s1_raw, s2_raw);

    // 2. Fixed trim + sliding-window quality cut (-f/-t/-5/-3/-r, -F/-T)
    let (st1, mut en1, _qcut1) =
        trim::trim_and_cut(s1_raw, q1_raw, opt.trim_front1, opt.trim_tail1, opt);
    let (st2, mut en2, _qcut2) =
        trim::trim_and_cut(s2_raw, q2_raw, opt.trim_front2, opt.trim_tail2, opt);

    // 3. PolyG trimming (before overlap/adapter!)
    if cfg.enable_poly_g {
        if en1 > st1 {
            en1 = st1 + trim::trim_poly_g(&s1_raw[st1..en1], opt.poly_g_min_len);
        }
        if en2 > st2 {
            en2 = st2 + trim::trim_poly_g(&s2_raw[st2..en2], opt.poly_g_min_len);
        }
    }

    let len1 = en1.saturating_sub(st1);
    let len2 = en2.saturating_sub(st2);

    // 4. PE Overlap analysis
    let mut ov = simd::OverlapResult {
        overlapped: false,
        offset: 0,
        overlap_len: 0,
        diff: 0,
    };
    if len1 > opt.overlap_len_require as usize && len2 > opt.overlap_len_require as usize {
        simd::revcomp(&s2_raw[st2..en2], &mut scratch.rc2);
        ov = simd::overlap_pe(
            &s1_raw[st1..en1],
            &scratch.rc2,
            opt.overlap_len_require,
            opt.overlap_diff_limit,
            opt.overlap_diff_percent_limit,
        );
    }

    if ov.overlapped {
        let ins = if ov.offset >= 0 {
            ov.offset as usize + len2
        } else {
            ov.overlap_len as usize
        };
        stats.insert_size.record(Some(ins));
    } else {
        stats.insert_size.record(None);
    }

    let mut corrected_now = false;
    let mut s1_slice = &s1_raw[st1..en1];
    let mut q1_slice = &q1_raw[st1..en1];
    let mut s2_slice = &s2_raw[st2..en2];
    let mut q2_slice = &q2_raw[st2..en2];

    if opt.correction && ov.overlapped {
        // Fast read-only memcmp check over full overlap (using already-computed scratch.rc2!)
        // Skips 600-byte scratch copy + scalar correction whenever overlap is mismatch-free!
        let ov_len = ov.overlap_len as usize;
        let (start1, start_rc2) = if ov.offset >= 0 {
            (ov.offset as usize, 0usize)
        } else {
            (0usize, (-ov.offset) as usize)
        };
        let has_mm = ov.diff > 0
            || (ov_len > 50
                && start1 + ov_len <= s1_slice.len()
                && start_rc2 + ov_len <= scratch.rc2.len()
                && s1_slice[start1 + 50..start1 + ov_len]
                    != scratch.rc2[start_rc2 + 50..start_rc2 + ov_len]);
        if has_mm {
            scratch.s1.clear();
            scratch.s1.extend_from_slice(s1_slice);
            scratch.q1.clear();
            scratch.q1.extend_from_slice(q1_slice);
            scratch.s2.clear();
            scratch.s2.extend_from_slice(s2_slice);
            scratch.q2.clear();
            scratch.q2.extend_from_slice(q2_slice);
            let ncorr = trim::correct_by_overlap(
                &mut scratch.s1,
                &mut scratch.q1,
                &mut scratch.s2,
                &mut scratch.q2,
                &scratch.rc2,
                &ov,
            );
            if ncorr > 0 {
                stats.filtering.corrected_reads += 1;
                stats.filtering.corrected_bases += ncorr as u64;
                if opt.merge {
                    simd::revcomp(&scratch.s2, &mut scratch.rc2);
                }
                corrected_now = true;
                s1_slice = &scratch.s1;
                q1_slice = &scratch.q1;
                s2_slice = &scratch.s2;
                q2_slice = &scratch.q2;
            }
        }
    }

    // 5. Adapter trimming in PE
    let mut trimmed_by_overlap = false;
    if !opt.disable_adapter_trimming {
        if ov.overlapped && ov.offset < 0 {
            let ovl = ov.overlap_len as usize;
            if ovl < s1_slice.len() {
                stats.adapter.record_trim(false, &s1_slice[ovl..]);
                s1_slice = &s1_slice[..ovl];
                q1_slice = &q1_slice[..ovl];
            }
            if ovl < s2_slice.len() {
                stats.adapter.record_trim(true, &s2_slice[ovl..]);
                s2_slice = &s2_slice[..ovl];
                q2_slice = &q2_slice[..ovl];
            }
            trimmed_by_overlap = true;
        }
        if !trimmed_by_overlap {
            if let Some(ad1) = adap_r1 {
                if let Some(cut) = trim::trim_adapter_by_seq(s1_slice, ad1) {
                    stats.adapter.record_trim(false, &s1_slice[cut..]);
                    s1_slice = &s1_slice[..cut];
                    q1_slice = &q1_slice[..cut];
                }
            }
            if let Some(ad2) = adap_r2 {
                if let Some(cut) = trim::trim_adapter_by_seq(s2_slice, ad2) {
                    stats.adapter.record_trim(true, &s2_slice[cut..]);
                    s2_slice = &s2_slice[..cut];
                    q2_slice = &q2_slice[..cut];
                }
            }
        }
        if has_fasta {
            if let Some(cut) = trim::trim_adapter_by_fasta(s1_slice, &opt.fasta_adapters) {
                stats.adapter.record_trim(false, &s1_slice[cut..]);
                s1_slice = &s1_slice[..cut];
                q1_slice = &q1_slice[..cut];
            }
            if let Some(cut) = trim::trim_adapter_by_fasta(s2_slice, &opt.fasta_adapters) {
                stats.adapter.record_trim(true, &s2_slice[cut..]);
                s2_slice = &s2_slice[..cut];
                q2_slice = &q2_slice[..cut];
            }
        }
    }

    // 6. PolyX trimming (after adapter!)
    if opt.trim_poly_x {
        if !s1_slice.is_empty() {
            let nl = trim::trim_poly_x(s1_slice, opt.poly_x_min_len);
            s1_slice = &s1_slice[..nl];
            q1_slice = &q1_slice[..nl];
        }
        if !s2_slice.is_empty() {
            let nl = trim::trim_poly_x(s2_slice, opt.poly_x_min_len);
            s2_slice = &s2_slice[..nl];
            q2_slice = &q2_slice[..nl];
        }
    }

    // 7. Max length truncation (-b / -B)
    if opt.max_len1 > 0 && s1_slice.len() > opt.max_len1 {
        s1_slice = &s1_slice[..opt.max_len1];
        q1_slice = &q1_slice[..opt.max_len1];
    }
    if opt.max_len2 > 0 && s2_slice.len() > opt.max_len2 {
        s2_slice = &s2_slice[..opt.max_len2];
        q2_slice = &q2_slice[..opt.max_len2];
    }

    if act.overlapped && ov.overlapped && ov.diff == 0 {
        let start1 = if ov.offset >= 0 { ov.offset as usize } else { 0 };
        let ovl = ov.overlap_len as usize;
        if start1 + ovl <= s1_slice.len() {
            write_fastq_rec(
                &mut out.overlapped,
                h1,
                &s1_slice[start1..start1 + ovl],
                &q1_slice[start1..start1 + ovl],
            );
        }
    }

    // 8. Merge mode (-m) vs standard PE output
    if opt.merge && ov.overlapped {
        stats.r1_before.record(s1_raw, q1_raw, &m1_before);
        stats.r2_before.record(s2_raw, q2_raw, &m2_before);
        if trimmed_by_overlap && ov.offset < 0 {
            let mut ov_adj = ov;
            ov_adj.offset = 0;
            ov_adj.overlap_len = s1_slice.len().min(s2_slice.len()) as i32;
            simd::revcomp(s2_slice, &mut scratch.rc2);
            trim::merge_reads(
                h1,
                (s1_slice, q1_slice),
                (s2_slice, q2_slice, &scratch.rc2),
                &ov_adj,
                trim::MergeOut {
                    hdr: &mut scratch.m_hdr,
                    seq: &mut scratch.m_seq,
                    qual: &mut scratch.m_qual,
                },
            );
        } else {
            if s2_slice.len() != scratch.rc2.len() {
                simd::revcomp(s2_slice, &mut scratch.rc2);
            }
            trim::merge_reads(
                h1,
                (s1_slice, q1_slice),
                (s2_slice, q2_slice, &scratch.rc2),
                &ov,
                trim::MergeOut {
                    hdr: &mut scratch.m_hdr,
                    seq: &mut scratch.m_seq,
                    qual: &mut scratch.m_qual,
                },
            );
        }
        let mm = simd::scan_read_metrics(&scratch.m_seq, &scratch.m_qual, qual_cutoff, need_cx);
        let fres = evaluate_filter(scratch.m_seq.len(), &mm, opt);
        if fres == FilterResult::Pass {
            stats.filtering.passed_filter_reads += 2;
            stats
                .merged_after
                .record(&scratch.m_seq, &scratch.m_qual, &mm);
            if act.merged {
                write_fastq_rec(
                    &mut out.merged,
                    &scratch.m_hdr,
                    &scratch.m_seq,
                    &scratch.m_qual,
                );
            }
        } else {
            stats.filtering.record_fail(fres, 2);
            if act.failed {
                write_failed_rec(
                    &mut out.failed,
                    &scratch.m_hdr,
                    fres,
                    &scratch.m_seq,
                    &scratch.m_qual,
                );
            }
        }
        return;
    }

    let untrimmed1 = !corrected_now && st1 == 0 && s1_slice.len() == s1_raw.len();
    let untrimmed2 = !corrected_now && st2 == 0 && s2_slice.len() == s2_raw.len();

    let m1_after = if untrimmed1 {
        m1_before
    } else {
        simd::scan_read_metrics(s1_slice, q1_slice, qual_cutoff, need_cx)
    };
    let m2_after = if untrimmed2 {
        m2_before
    } else {
        simd::scan_read_metrics(s2_slice, q2_slice, qual_cutoff, need_cx)
    };

    let r1_res = evaluate_filter(s1_slice.len(), &m1_after, opt);
    let r2_res = evaluate_filter(s2_slice.len(), &m2_after, opt);

    if r1_res == FilterResult::Pass && r2_res == FilterResult::Pass {
        stats.filtering.passed_filter_reads += 2;
        if untrimmed1 {
            stats.r1_both.record(s1_raw, q1_raw, &m1_before);
        } else {
            stats.r1_before.record(s1_raw, q1_raw, &m1_before);
            stats.r1_after.record(s1_slice, q1_slice, &m1_after);
        }
        if untrimmed2 {
            stats.r2_both.record(s2_raw, q2_raw, &m2_before);
        } else {
            stats.r2_before.record(s2_raw, q2_raw, &m2_before);
            stats.r2_after.record(s2_slice, q2_slice, &m2_after);
        }
        if opt.merge && opt.include_unmerged && act.merged {
            write_fastq_rec(&mut out.merged, h1, s1_slice, q1_slice);
            write_fastq_rec(&mut out.merged, h2, s2_slice, q2_slice);
        } else if act.stdout_interleaved {
            write_fastq_rec(&mut out.out1, h1, s1_slice, q1_slice);
            write_fastq_rec(&mut out.out1, h2, s2_slice, q2_slice);
        } else {
            if act.out1 {
                write_fastq_rec(&mut out.out1, h1, s1_slice, q1_slice);
            }
            if act.out2 {
                write_fastq_rec(&mut out.out2, h2, s2_slice, q2_slice);
            }
        }
    } else {
        stats.r1_before.record(s1_raw, q1_raw, &m1_before);
        stats.r2_before.record(s2_raw, q2_raw, &m2_before);
        let fail_reason = if r1_res != FilterResult::Pass { r1_res } else { r2_res };
        stats.filtering.record_fail(fail_reason, 2);

        if r1_res == FilterResult::Pass && r2_res != FilterResult::Pass {
            if opt.merge && opt.include_unmerged && act.merged {
                write_fastq_rec(&mut out.merged, h1, s1_slice, q1_slice);
            } else if act.unpaired1 {
                write_fastq_rec(&mut out.unpaired1, h1, s1_slice, q1_slice);
            } else if act.failed {
                write_failed_custom(
                    &mut out.failed,
                    h1,
                    b"paired_read_is_failing",
                    s1_slice,
                    q1_slice,
                );
            }
            if act.failed {
                write_failed_rec(&mut out.failed, h2, r2_res, s2_slice, q2_slice);
            }
        } else if r1_res != FilterResult::Pass && r2_res == FilterResult::Pass {
            if act.failed {
                write_failed_rec(&mut out.failed, h1, r1_res, s1_slice, q1_slice);
            }
            if opt.merge && opt.include_unmerged && act.merged {
                write_fastq_rec(&mut out.merged, h2, s2_slice, q2_slice);
            } else if act.unpaired2 {
                write_fastq_rec(&mut out.unpaired2, h2, s2_slice, q2_slice);
            } else if act.failed {
                write_failed_custom(
                    &mut out.failed,
                    h2,
                    b"paired_read_is_failing",
                    s2_slice,
                    q2_slice,
                );
            }
        } else if act.failed {
            write_failed_rec(&mut out.failed, h1, r1_res, s1_slice, q1_slice);
            write_failed_rec(&mut out.failed, h2, r2_res, s2_slice, q2_slice);
        }
    }
}

fn resolve_config_and_prefetch(
    opt: &Options,
    r1: &mut FastqReader,
    r2: &mut Option<FastqReader>,
) -> Result<(ResolvedConfig, Vec<WorkItem>), String> {
    let is_paired = opt.is_paired();
    let need_detect_r1 = !opt.disable_adapter_trimming
        && opt.adapter_sequence.is_none()
        && (!is_paired || opt.detect_adapter_for_pe);
    let need_detect_r2 = is_paired
        && !opt.disable_adapter_trimming
        && opt.adapter_sequence_r2.is_none()
        && opt.detect_adapter_for_pe;
    let need_poly_g_probe = !opt.force_trim_poly_g && !opt.disable_trim_poly_g;

    let mut prefetched: Vec<WorkItem> = Vec::new();
    let mut enable_poly_g = opt.force_trim_poly_g;

    let sample_target: usize = if need_detect_r1 || need_detect_r2 {
        20_000
    } else if need_poly_g_probe {
        1
    } else {
        0
    };

    let mut seq_id = 0u64;
    let mut sampled = 0usize;
    let mut total_read_limit = opt.reads_to_process;

    while sampled < sample_target {
        let batch_n = if is_paired {
            if opt.interleaved_in { BATCH_PE * 2 } else { BATCH_PE }
        } else {
            BATCH_SE
        };
        let mut ask = batch_n;
        if total_read_limit > 0 {
            let rem = if opt.interleaved_in {
                total_read_limit * 2
            } else {
                total_read_limit
            };
            if rem == 0 {
                break;
            }
            ask = ask.min(rem);
        }

        let item = read_next_work_item(r1, r2, opt.interleaved_in, ask, seq_id)?;
        let Some(wi) = item else { break };
        let count = wi.item_count();
        if total_read_limit > 0 {
            total_read_limit = total_read_limit.saturating_sub(count);
        }
        sampled += count;
        seq_id += 1;
        prefetched.push(wi);
        if total_read_limit == 0 && opt.reads_to_process > 0 {
            break;
        }
    }

    if need_poly_g_probe {
        if let Some(first) = prefetched.first() {
            if let Some(h) = first.first_header() {
                if detect::is_two_color_header(h) {
                    enable_poly_g = true;
                }
            }
        }
    }

    let mut adapter_r1: Option<Vec<u8>> = opt.adapter_sequence.as_ref().map(|s| s.as_bytes().to_vec());
    let mut adapter_r2: Option<Vec<u8>> = opt.adapter_sequence_r2.as_ref().map(|s| s.as_bytes().to_vec());
    let mut adapter_r1_label = adapter_r1
        .as_ref()
        .map(|v| String::from_utf8_lossy(v).into_owned())
        .unwrap_or_else(|| "unspecified".to_string());
    let mut adapter_r2_label = adapter_r2
        .as_ref()
        .map(|v| String::from_utf8_lossy(v).into_owned())
        .unwrap_or_else(|| "unspecified".to_string());

    if need_detect_r1 {
        eprintln!("Detecting adapter sequence for read1...");
        let mut samples: Vec<&[u8]> = Vec::with_capacity(sampled);
        for wi in &prefetched {
            wi.collect_r1_seqs(&mut samples);
        }
        if let Some((seq, name)) = detect::detect_adapter_from_samples(&samples) {
            eprintln!(">{}\n{}", name, seq);
            adapter_r1_label = seq.clone();
            adapter_r1 = Some(seq.into_bytes());
        } else {
            eprintln!("No adapter detected for read1");
        }
    }
    if need_detect_r2 {
        eprintln!("Detecting adapter sequence for read2...");
        let mut samples: Vec<&[u8]> = Vec::with_capacity(sampled);
        for wi in &prefetched {
            wi.collect_r2_seqs(&mut samples);
        }
        if let Some((seq, name)) = detect::detect_adapter_from_samples(&samples) {
            eprintln!(">{}\n{}", name, seq);
            adapter_r2_label = seq.clone();
            adapter_r2 = Some(seq.into_bytes());
        } else {
            eprintln!("No adapter detected for read2");
        }
    }

    Ok((
        ResolvedConfig {
            adapter_r1,
            adapter_r2,
            adapter_r1_label,
            adapter_r2_label,
            enable_poly_g,
            is_paired,
        },
        prefetched,
    ))
}

enum WorkPayload {
    Se(FastqChunk),
    Pe(FastqChunk, FastqChunk),
    PeInterleaved(FastqChunk),
}

struct WorkItem {
    seq_id: u64,
    payload: WorkPayload,
}

impl WorkItem {
    fn item_count(&self) -> usize {
        match &self.payload {
            WorkPayload::Se(c) => c.spans.len(),
            WorkPayload::Pe(c1, _) => c1.spans.len(),
            WorkPayload::PeInterleaved(c) => c.spans.len() / 2,
        }
    }

    fn first_header(&self) -> Option<&[u8]> {
        let (data, sp) = match &self.payload {
            WorkPayload::Se(c) | WorkPayload::Pe(c, _) | WorkPayload::PeInterleaved(c) => {
                (&c.data, c.spans.first()?)
            }
        };
        Some(&data[sp.h_start as usize..sp.h_end as usize])
    }

    fn collect_r1_seqs<'a>(&'a self, dst: &mut Vec<&'a [u8]>) {
        match &self.payload {
            WorkPayload::Se(c) | WorkPayload::Pe(c, _) => {
                for sp in &c.spans {
                    dst.push(&c.data[sp.s_start as usize..sp.s_end as usize]);
                }
            }
            WorkPayload::PeInterleaved(c) => {
                for sp in c.spans.iter().step_by(2) {
                    dst.push(&c.data[sp.s_start as usize..sp.s_end as usize]);
                }
            }
        }
    }

    fn collect_r2_seqs<'a>(&'a self, dst: &mut Vec<&'a [u8]>) {
        match &self.payload {
            WorkPayload::Se(_) => {}
            WorkPayload::Pe(_, c2) => {
                for sp in &c2.spans {
                    dst.push(&c2.data[sp.s_start as usize..sp.s_end as usize]);
                }
            }
            WorkPayload::PeInterleaved(c) => {
                for sp in c.spans.iter().skip(1).step_by(2) {
                    dst.push(&c.data[sp.s_start as usize..sp.s_end as usize]);
                }
            }
        }
    }
}

fn read_next_work_item(
    r1: &mut FastqReader,
    r2: &mut Option<FastqReader>,
    interleaved: bool,
    ask: usize,
    seq_id: u64,
) -> Result<Option<WorkItem>, String> {
    read_next_work_item_recycled(r1, r2, interleaved, ask, seq_id, FastqChunk::default(), FastqChunk::default())
}

fn read_next_work_item_recycled(
    r1: &mut FastqReader,
    r2: &mut Option<FastqReader>,
    interleaved: bool,
    ask: usize,
    seq_id: u64,
    buf1: FastqChunk,
    buf2: FastqChunk,
) -> Result<Option<WorkItem>, String> {
    if let Some(ref mut r2_rdr) = r2 {
        let c1 = r1.next_chunk_into(ask, buf1)?;
        let c2 = r2_rdr.next_chunk_into(ask, buf2)?;
        match (c1, c2) {
            (Some(a), Some(b)) => {
                if a.spans.len() != b.spans.len() {
                    return Err(format!(
                        "Paired-end read count mismatch: R1 chunk has {} reads, R2 chunk has {} reads",
                        a.spans.len(),
                        b.spans.len()
                    ));
                }
                Ok(Some(WorkItem {
                    seq_id,
                    payload: WorkPayload::Pe(a, b),
                }))
            }
            (None, None) => Ok(None),
            _ => Err("Paired-end input files have different numbers of reads".to_string()),
        }
    } else if interleaved {
        let ask_even = (ask + 1) & !1;
        let Some(c) = r1.next_chunk_into(ask_even, buf1)? else {
            return Ok(None);
        };
        if c.spans.len() % 2 != 0 {
            return Err("Interleaved FASTQ ended with an unpaired read".to_string());
        }
        Ok(Some(WorkItem {
            seq_id,
            payload: WorkPayload::PeInterleaved(c),
        }))
    } else {
        let Some(c) = r1.next_chunk_into(ask, buf1)? else {
            return Ok(None);
        };
        Ok(Some(WorkItem {
            seq_id,
            payload: WorkPayload::Se(c),
        }))
    }
}

fn has_any_gz_output(opt: &Options) -> bool {
    (!opt.stdout && (is_gz_path(&opt.out1) || is_gz_path(&opt.out2) || is_gz_path(&opt.merged_out)))
        || is_gz_path(&opt.unpaired1)
        || is_gz_path(&opt.unpaired2)
        || is_gz_path(&opt.overlapped_out)
        || is_gz_path(&opt.failed_out)
}

pub fn run_pipeline(opt: &Options) -> Result<(ResolvedConfig, WorkerStats), String> {
    let is_paired = opt.is_paired();
    let parallel_workers = opt.threads > 1;
    let any_gz_out = has_any_gz_output(opt);

    // Only wrap .gz inputs in background decompressor threads (never double-copy plain files!)
    let raw1 = open_input_reader(&opt.in1, opt.stdin)
        .map_err(|e| format!("Failed to open input1 '{}': {}", opt.in1, e))?;
    let use_async_r1 = is_gz_path(&opt.in1) && (parallel_workers || any_gz_out || is_paired);
    let mut r1 = if use_async_r1 {
        FastqReader::new(Box::new(AsyncByteReader::spawn(raw1)))
    } else {
        FastqReader::new(raw1)
    };

    let mut r2 = if !opt.in2.is_empty() {
        let raw2 = open_input_reader(&opt.in2, false)
            .map_err(|e| format!("Failed to open input2 '{}': {}", opt.in2, e))?;
        let use_async_r2 = is_gz_path(&opt.in2);
        if use_async_r2 {
            Some(FastqReader::new(Box::new(AsyncByteReader::spawn(raw2))))
        } else {
            Some(FastqReader::new(raw2))
        }
    } else {
        None
    };

    let (cfg, prefetched) = resolve_config_and_prefetch(opt, &mut r1, &mut r2)?;

    let mut remaining_limit = if opt.reads_to_process > 0 {
        let already: usize = prefetched.iter().map(|w| w.item_count()).sum();
        Some(opt.reads_to_process.saturating_sub(already))
    } else {
        None
    };

    // Single-threaded plain fast path: zero thread/channel/allocation overhead!
    if !parallel_workers && !any_gz_out {
        let mut sinks = AllSinks::open(opt, false)
            .map_err(|e| format!("Failed to open output files: {}", e))?;
        let act = ActiveOutputs {
            out1: sinks.out1.is_active(),
            out2: sinks.out2.is_active(),
            merged: sinks.merged.is_active(),
            unpaired1: sinks.unpaired1.is_active(),
            unpaired2: sinks.unpaired2.is_active()
                || (sinks.unpaired_shared && sinks.unpaired1.is_active()),
            overlapped: sinks.overlapped.is_active(),
            failed: sinks.failed.is_active(),
            stdout_interleaved: opt.stdout && is_paired && !opt.merge,
        };
        let mut stats = WorkerStats::new(!opt.dont_eval_duplication);
        let mut scratch = WorkerScratch::new();
        let mut bufs = OutputBuffers::default();
        let mut next_seq_id = prefetched.len() as u64;

        for wi in prefetched {
            bufs.clear();
            match &wi.payload {
                WorkPayload::Se(c) => {
                    process_se_chunk(c, opt, &cfg, act, &mut stats, &mut scratch, &mut bufs)
                }
                WorkPayload::Pe(c1, c2) => {
                    let mut ctx = PairCtx {
                        opt,
                        cfg: &cfg,
                        act,
                        stats: &mut stats,
                        scratch: &mut scratch,
                        out: &mut bufs,
                    };
                    process_pe_chunk(c1, c2, &mut ctx);
                }
                WorkPayload::PeInterleaved(c) => {
                    let mut ctx = PairCtx {
                        opt,
                        cfg: &cfg,
                        act,
                        stats: &mut stats,
                        scratch: &mut scratch,
                        out: &mut bufs,
                    };
                    process_pe_interleaved_chunk(c, &mut ctx);
                }
            }
            sinks
                .write_buffers(&bufs)
                .map_err(|e| format!("Write error: {}", e))?;
        }

        let mut reuse1 = FastqChunk::default();
        let mut reuse2 = FastqChunk::default();
        loop {
            let batch_n = if is_paired {
                if opt.interleaved_in { BATCH_PE * 2 } else { BATCH_PE }
            } else {
                BATCH_SE
            };
            let ask = match remaining_limit {
                Some(0) => break,
                Some(rem) => batch_n.min(if opt.interleaved_in { rem * 2 } else { rem }),
                None => batch_n,
            };
            let Some(wi) = read_next_work_item_recycled(
                &mut r1,
                &mut r2,
                opt.interleaved_in,
                ask,
                next_seq_id,
                std::mem::take(&mut reuse1),
                std::mem::take(&mut reuse2),
            )? else {
                break;
            };
            if let Some(ref mut rem) = remaining_limit {
                *rem = rem.saturating_sub(wi.item_count());
            }
            next_seq_id += 1;

            bufs.clear();
            match wi.payload {
                WorkPayload::Se(c) => {
                    process_se_chunk(&c, opt, &cfg, act, &mut stats, &mut scratch, &mut bufs);
                    reuse1 = c;
                }
                WorkPayload::Pe(c1, c2) => {
                    let mut ctx = PairCtx {
                        opt,
                        cfg: &cfg,
                        act,
                        stats: &mut stats,
                        scratch: &mut scratch,
                        out: &mut bufs,
                    };
                    process_pe_chunk(&c1, &c2, &mut ctx);
                    reuse1 = c1;
                    reuse2 = c2;
                }
                WorkPayload::PeInterleaved(c) => {
                    let mut ctx = PairCtx {
                        opt,
                        cfg: &cfg,
                        act,
                        stats: &mut stats,
                        scratch: &mut scratch,
                        out: &mut bufs,
                    };
                    process_pe_interleaved_chunk(&c, &mut ctx);
                    reuse1 = c;
                }
            }
            sinks
                .write_buffers(&bufs)
                .map_err(|e| format!("Write error: {}", e))?;
        }

        sinks
            .finish()
            .map_err(|e| format!("Error flushing output files: {}", e))?;
        stats.finalize();
        return Ok((cfg, stats));
    }

    // Multi-threaded (or -w 1 with overlapped .gz writer) deadlock-free bounded ordered pipeline
    // Note: when -w 1 with .gz output, we use 1 worker + dedicated I/O writer thread(s)
    // matching upstream fastp's exact `-w 1` I/O overlap model; when -w N (N >= 2), all N workers
    // also perform parallel multi-member zlib-rs gzip compression!
    let parallel_gz = parallel_workers;
    let mut sinks = AllSinks::open(opt, parallel_gz)
        .map_err(|e| format!("Failed to open output files: {}", e))?;

    let act = ActiveOutputs {
        out1: sinks.out1.is_active(),
        out2: sinks.out2.is_active(),
        merged: sinks.merged.is_active(),
        unpaired1: sinks.unpaired1.is_active(),
        unpaired2: sinks.unpaired2.is_active()
            || (sinks.unpaired_shared && sinks.unpaired1.is_active()),
        overlapped: sinks.overlapped.is_active(),
        failed: sinks.failed.is_active(),
        stdout_interleaved: opt.stdout && is_paired && !opt.merge,
    };

    let nworkers = opt.threads;
    let q_cap = (nworkers + 4).clamp(4, 20);
    let rec_cap = (nworkers + 2).min(20);
    let work_q = Arc::new(BoundedQueue::<WorkItem>::new(q_cap));
    let out_q = Arc::new(BoundedQueue::<(u64, OutputBuffers)>::new(q_cap));
    let recycle_q = Arc::new(BoundedQueue::<OutputBuffers>::new(rec_cap));
    let in_recycle_q = Arc::new(BoundedQueue::<FastqChunk>::new(rec_cap * 2));
    let err_slot: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let failed_flag = Arc::new(AtomicBool::new(false));

    let record_err = |msg: String,
                      slot: &Arc<Mutex<Option<String>>>,
                      flag: &Arc<AtomicBool>,
                      wq: &Arc<BoundedQueue<WorkItem>>,
                      oq: &Arc<BoundedQueue<(u64, OutputBuffers)>>,
                      rq: &Arc<BoundedQueue<OutputBuffers>>| {
        flag.store(true, Ordering::Release);
        {
            let mut g = slot.lock().unwrap();
            if g.is_none() {
                *g = Some(msg);
            }
        }
        wq.close();
        oq.close();
        rq.close();
    };

    let gz_flags = GzFlags {
        out1: sinks.out1.is_parallel_gz(),
        out2: sinks.out2.is_parallel_gz(),
        merged: sinks.merged.is_parallel_gz(),
        unpaired1: sinks.unpaired1.is_parallel_gz(),
        unpaired2: sinks.unpaired2.is_parallel_gz(),
        overlapped: sinks.overlapped.is_parallel_gz(),
        failed: sinks.failed.is_parallel_gz(),
        unpaired_shared: sinks.unpaired_shared,
        level: opt.compression,
    };

    // Split out2 onto a dedicated writer thread when PE writes both out1 and out2
    // (overlaps disk writeback AND -w 1 gzip compression of R1 and R2 concurrently!)
    let split_out2 = sinks.out1.is_active() && sinks.out2.is_active();
    let out2_q: Option<Arc<BoundedQueue<Vec<u8>>>> = if split_out2 {
        Some(Arc::new(BoundedQueue::new(q_cap)))
    } else {
        None
    };
    let out2_recycle_q: Option<Arc<BoundedQueue<Vec<u8>>>> = if split_out2 {
        Some(Arc::new(BoundedQueue::new(rec_cap)))
    } else {
        None
    };

    let out2_writer_handle = if let Some(ref q2) = out2_q {
        let mut sink2 = std::mem::replace(&mut sinks.out2, OutSink::None);
        let comp_lvl = opt.compression;
        let q2_c = Arc::clone(q2);
        let rq2_c = out2_recycle_q.clone();
        let wq_c = Arc::clone(&work_q);
        let oq_c = Arc::clone(&out_q);
        let rq_c = Arc::clone(&recycle_q);
        let err_c = Arc::clone(&err_slot);
        let flag_c = Arc::clone(&failed_flag);
        Some(thread::spawn(move || {
            let mut wrote = false;
            while let Some(mut buf) = q2_c.pop() {
                if flag_c.load(Ordering::Acquire) {
                    break;
                }
                if !buf.is_empty() {
                    if let Err(e) = sink2.write_bytes(&buf) {
                        record_err(format!("Write error (out2): {}", e), &err_c, &flag_c, &wq_c, &oq_c, &rq_c);
                        return;
                    }
                    wrote = true;
                }
                if let Some(ref rq2) = rq2_c {
                    buf.clear();
                    rq2.try_push(buf);
                }
            }
            if !flag_c.load(Ordering::Acquire) {
                if sink2.is_parallel_gz() && !wrote {
                    if let Ok(empty_gz) = compress_member(&[], comp_lvl) {
                        let _ = sink2.write_bytes(&empty_gz);
                    }
                }
                if let Err(e) = sink2.finish() {
                    record_err(format!("Flush error (out2): {}", e), &err_c, &flag_c, &wq_c, &oq_c, &rq_c);
                }
            }
        }))
    } else {
        None
    };

    // Main writer thread (reorders batches by seq_id, writes out1+aux, forwards out2 to out2_q, recycles buffers)
    let out_q_writer = Arc::clone(&out_q);
    let work_q_writer = Arc::clone(&work_q);
    let recycle_q_writer = Arc::clone(&recycle_q);
    let out2_q_writer = out2_q.clone();
    let out2_rq_writer = out2_recycle_q.clone();
    let err_writer = Arc::clone(&err_slot);
    let flag_writer = Arc::clone(&failed_flag);
    let writer_handle = thread::spawn(move || {
        let mut pending: BTreeMap<u64, OutputBuffers> = BTreeMap::new();
        let mut expected_id = 0u64;

        let dispatch_one = |mut bufs: OutputBuffers, sinks: &mut AllSinks| -> Result<(), String> {
            if let Some(ref q2) = out2_q_writer {
                let replacement = out2_rq_writer
                    .as_ref()
                    .and_then(|rq2| rq2.try_pop())
                    .unwrap_or_default();
                let b2 = std::mem::replace(&mut bufs.out2, replacement);
                if !b2.is_empty() && q2.push(b2).is_err() {
                    return Err("out2 writer closed unexpectedly".to_string());
                }
            }
            sinks
                .write_buffers(&bufs)
                .map_err(|e| format!("Write error: {}", e))?;
            // Return cleared buffers to recycle pool non-blockingly
            bufs.clear();
            recycle_q_writer.try_push(bufs);
            Ok(())
        };

        while let Some((sid, bufs)) = out_q_writer.pop() {
            if flag_writer.load(Ordering::Acquire) {
                break;
            }
            if sid == expected_id {
                if let Err(e) = dispatch_one(bufs, &mut sinks) {
                    record_err(e, &err_writer, &flag_writer, &work_q_writer, &out_q_writer, &recycle_q_writer);
                    if let Some(ref q2) = out2_q_writer {
                        q2.close();
                    }
                    return;
                }
                expected_id += 1;
                while let Some(next_bufs) = pending.remove(&expected_id) {
                    if let Err(e) = dispatch_one(next_bufs, &mut sinks) {
                        record_err(e, &err_writer, &flag_writer, &work_q_writer, &out_q_writer, &recycle_q_writer);
                        if let Some(ref q2) = out2_q_writer {
                            q2.close();
                        }
                        return;
                    }
                    expected_id += 1;
                }
            } else {
                pending.insert(sid, bufs);
            }
        }
        if !flag_writer.load(Ordering::Acquire) {
            while let Some(next_bufs) = pending.remove(&expected_id) {
                if let Err(e) = dispatch_one(next_bufs, &mut sinks) {
                    record_err(e, &err_writer, &flag_writer, &work_q_writer, &out_q_writer, &recycle_q_writer);
                    if let Some(ref q2) = out2_q_writer {
                        q2.close();
                    }
                    return;
                }
                expected_id += 1;
            }
            if let Some(ref q2) = out2_q_writer {
                q2.close();
            }
            if let Err(e) = sinks.finish() {
                record_err(format!("Error finalizing output files: {}", e), &err_writer, &flag_writer, &work_q_writer, &out_q_writer, &recycle_q_writer);
            }
        } else if let Some(ref q2) = out2_q_writer {
            q2.close();
        }
    });

    // Spawn worker threads
    let opt_arc = Arc::new(opt.clone());
    let cfg_arc = Arc::new(cfg.clone());
    let mut worker_handles = Vec::with_capacity(nworkers);
    for _ in 0..nworkers {
        let wq = Arc::clone(&work_q);
        let oq = Arc::clone(&out_q);
        let rq = Arc::clone(&recycle_q);
        let irq = Arc::clone(&in_recycle_q);
        let o_ref = Arc::clone(&opt_arc);
        let c_ref = Arc::clone(&cfg_arc);
        let e_ref = Arc::clone(&err_slot);
        let f_ref = Arc::clone(&failed_flag);
        worker_handles.push(thread::spawn(move || -> WorkerStats {
            let mut stats = WorkerStats::new(!o_ref.dont_eval_duplication);
            let mut scratch = WorkerScratch::new();
            let mut gz_comp = if parallel_gz {
                Some(GzCompressor::new(gz_flags.level))
            } else {
                None
            };
            while let Some(wi) = wq.pop() {
                if f_ref.load(Ordering::Acquire) {
                    break;
                }
                let mut bufs = rq.try_pop().unwrap_or_default();
                match wi.payload {
                    WorkPayload::Se(c) => {
                        process_se_chunk(&c, &o_ref, &c_ref, act, &mut stats, &mut scratch, &mut bufs);
                        irq.try_push(c);
                    }
                    WorkPayload::Pe(c1, c2) => {
                        let mut ctx = PairCtx {
                            opt: &o_ref,
                            cfg: &c_ref,
                            act,
                            stats: &mut stats,
                            scratch: &mut scratch,
                            out: &mut bufs,
                        };
                        process_pe_chunk(&c1, &c2, &mut ctx);
                        irq.try_push(c1);
                        irq.try_push(c2);
                    }
                    WorkPayload::PeInterleaved(c) => {
                        let mut ctx = PairCtx {
                            opt: &o_ref,
                            cfg: &c_ref,
                            act,
                            stats: &mut stats,
                            scratch: &mut scratch,
                            out: &mut bufs,
                        };
                        process_pe_interleaved_chunk(&c, &mut ctx);
                        irq.try_push(c);
                    }
                }
                if let Some(ref mut comp) = gz_comp {
                    if let Err(e) = maybe_compress_buffers(&mut bufs, gz_flags, comp) {
                        record_err(format!("Compression error: {}", e), &e_ref, &f_ref, &wq, &oq, &rq);
                        break;
                    }
                }
                if oq.push((wi.seq_id, bufs)).is_err() {
                    break;
                }
            }
            stats.finalize();
            stats
        }));
    }

    // Producer loop on main thread
    let mut next_seq_id = prefetched.len() as u64;
    for wi in prefetched {
        if work_q.push(wi).is_err() {
            break;
        }
    }

    if !failed_flag.load(Ordering::Acquire) {
        loop {
            let batch_n = if is_paired {
                if opt.interleaved_in { BATCH_PE * 2 } else { BATCH_PE }
            } else {
                BATCH_SE
            };
            let ask = match remaining_limit {
                Some(0) => break,
                Some(rem) => batch_n.min(if opt.interleaved_in { rem * 2 } else { rem }),
                None => batch_n,
            };
            let b1 = in_recycle_q.try_pop().unwrap_or_default();
            let b2 = if r2.is_some() {
                in_recycle_q.try_pop().unwrap_or_default()
            } else {
                FastqChunk::default()
            };
            match read_next_work_item_recycled(&mut r1, &mut r2, opt.interleaved_in, ask, next_seq_id, b1, b2) {
                Ok(Some(wi)) => {
                    if let Some(ref mut rem) = remaining_limit {
                        *rem = rem.saturating_sub(wi.item_count());
                    }
                    next_seq_id += 1;
                    if work_q.push(wi).is_err() {
                        break;
                    }
                }
                Ok(None) => break,
                Err(e) => {
                    record_err(e, &err_slot, &failed_flag, &work_q, &out_q, &recycle_q);
                    if let Some(ref q2) = out2_q {
                        q2.close();
                    }
                    break;
                }
            }
        }
    }

    // Unconditional teardown: close work_q -> join workers -> close out_q & recycle_q -> join writers!
    work_q.close();
    in_recycle_q.close();

    let mut total_stats = WorkerStats::new(!opt.dont_eval_duplication);
    for h in worker_handles {
        match h.join() {
            Ok(mut ws) => total_stats.merge_from(&mut ws),
            Err(_) => {
                record_err(
                    "Worker thread panicked".to_string(),
                    &err_slot,
                    &failed_flag,
                    &work_q,
                    &out_q,
                    &recycle_q,
                );
            }
        }
    }

    out_q.close();
    recycle_q.close();
    let _ = writer_handle.join();
    if let Some(ref q2) = out2_q {
        q2.close();
    }
    if let Some(ref rq2) = out2_recycle_q {
        rq2.close();
    }
    if let Some(h2) = out2_writer_handle {
        let _ = h2.join();
    }

    if let Some(err) = err_slot.lock().unwrap().take() {
        return Err(err);
    }

    Ok((cfg, total_stats))
}
