use crate::cli::{Config, KtrimMode, QtrimMode, QualOffset};
use crate::fastq::{
    detect_qual_offset, detect_qual_offset_raw, is_gz_path, parse_fastq_chunk_spans, FastqSpan,
    RawFastqChunk, RawRecord, SeqFormat, SeqReader,
};
use crate::kmer::{num_valid_kmers, KmerTable};
use crate::simd;
use crate::trim::{
    compute_fast_min_q, mate_by_overlap_ratio, phred_to_prob_error, test_left_n, test_right_n,
    test_right_window, trim_poly_a, trim_poly_char, EntropyTracker, OverlapParams, QualityTables,
    ReadView,
};
use flate2::write::GzEncoder;
use flate2::{Compress, Compression, Crc, FlushCompress, Status};
use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

type RecycledBufs = (Option<Vec<u8>>, Option<Vec<u8>>);

const CHUNK_RECORDS: usize = 2048;

struct BoundedQueue<T> {
    state: Mutex<QueueState<T>>,
    not_empty: Condvar,
    not_full: Condvar,
}

struct QueueState<T> {
    buf: VecDeque<T>,
    cap: usize,
    closed: bool,
}

impl<T> BoundedQueue<T> {
    fn new(cap: usize) -> Self {
        Self {
            state: Mutex::new(QueueState {
                buf: VecDeque::with_capacity(cap),
                cap: cap.max(1),
                closed: false,
            }),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
        }
    }

    fn push(&self, item: T) -> Result<(), T> {
        let mut st = self.state.lock().unwrap();
        while st.buf.len() >= st.cap && !st.closed {
            st = self.not_full.wait(st).unwrap();
        }
        if st.closed {
            return Err(item);
        }
        st.buf.push_back(item);
        self.not_empty.notify_one();
        Ok(())
    }

    fn pop(&self) -> Option<T> {
        let mut st = self.state.lock().unwrap();
        while st.buf.is_empty() && !st.closed {
            st = self.not_empty.wait(st).unwrap();
        }
        let item = st.buf.pop_front();
        if item.is_some() {
            self.not_full.notify_one();
        }
        item
    }

    fn try_pop(&self) -> Option<T> {
        let mut st = self.state.lock().unwrap();
        st.buf.pop_front()
    }

    fn try_push(&self, item: T) {
        let mut st = self.state.lock().unwrap();
        if st.buf.len() < st.cap && !st.closed {
            st.buf.push_back(item);
        }
    }

    fn close(&self) {
        let mut st = self.state.lock().unwrap();
        st.closed = true;
        self.not_empty.notify_all();
        self.not_full.notify_all();
    }
}

#[derive(Debug, Default, Clone)]
pub struct RunStats {
    pub reads_in: u64,
    pub bases_in: u64,
    pub reads_out: u64,
    pub bases_out: u64,
    pub reads_outm: u64,
    pub bases_outm: u64,
    pub reads_kfiltered: u64,
    pub bases_kfiltered: u64,
    pub reads_ktrimmed: u64,
    pub bases_ktrimmed: u64,
    pub reads_qtrimmed: u64,
    pub bases_qtrimmed: u64,
    pub reads_ftrimmed: u64,
    pub bases_ftrimmed: u64,
    pub reads_qfiltered: u64,
    pub bases_qfiltered: u64,
    pub reads_efiltered: u64,
    pub bases_efiltered: u64,
    pub reads_nfiltered: u64,
    pub bases_nfiltered: u64,
    pub reads_polytrimmed: u64,
    pub bases_polytrimmed: u64,
    pub reads_tbo: u64,
    pub bases_tbo: u64,
    pub reads_badgc: u64,
    pub bases_badgc: u64,
    pub scaffold_read_counts: Vec<u64>,
    pub scaffold_base_counts: Vec<u64>,
}

impl RunStats {
    fn new(num_scaffolds: usize) -> Self {
        Self {
            scaffold_read_counts: vec![0; num_scaffolds],
            scaffold_base_counts: vec![0; num_scaffolds],
            ..Default::default()
        }
    }

    fn merge(&mut self, other: &RunStats) {
        self.reads_in += other.reads_in;
        self.bases_in += other.bases_in;
        self.reads_out += other.reads_out;
        self.bases_out += other.bases_out;
        self.reads_outm += other.reads_outm;
        self.bases_outm += other.bases_outm;
        self.reads_kfiltered += other.reads_kfiltered;
        self.bases_kfiltered += other.bases_kfiltered;
        self.reads_ktrimmed += other.reads_ktrimmed;
        self.bases_ktrimmed += other.bases_ktrimmed;
        self.reads_qtrimmed += other.reads_qtrimmed;
        self.bases_qtrimmed += other.bases_qtrimmed;
        self.reads_ftrimmed += other.reads_ftrimmed;
        self.bases_ftrimmed += other.bases_ftrimmed;
        self.reads_qfiltered += other.reads_qfiltered;
        self.bases_qfiltered += other.bases_qfiltered;
        self.reads_efiltered += other.reads_efiltered;
        self.bases_efiltered += other.bases_efiltered;
        self.reads_nfiltered += other.reads_nfiltered;
        self.bases_nfiltered += other.bases_nfiltered;
        self.reads_polytrimmed += other.reads_polytrimmed;
        self.bases_polytrimmed += other.bases_polytrimmed;
        self.reads_tbo += other.reads_tbo;
        self.bases_tbo += other.bases_tbo;
        self.reads_badgc += other.reads_badgc;
        self.bases_badgc += other.bases_badgc;
        for i in 0..self.scaffold_read_counts.len() {
            self.scaffold_read_counts[i] += other.scaffold_read_counts[i];
            self.scaffold_base_counts[i] += other.scaffold_base_counts[i];
        }
    }
}

enum InputPayload {
    FastqRaw {
        buf1: Vec<u8>,
        buf2: Option<Vec<u8>>,
        interleaved: bool,
        max_pairs: usize,
    },
    Records {
        r1: Vec<RawRecord>,
        r2: Option<Vec<RawRecord>>,
    },
}

struct InputChunk {
    id: u64,
    payload: InputPayload,
}

struct OutputChunk {
    id: u64,
    out1: Vec<u8>,
    out2: Vec<u8>,
    outm1: Vec<u8>,
    outm2: Vec<u8>,
    outs: Vec<u8>,
}

#[derive(Clone, Copy)]
struct OutputSpec {
    has_out1: bool,
    out1_gz: bool,
    out1_fasta: bool,
    has_out2: bool,
    out2_gz: bool,
    out2_fasta: bool,
    has_outm1: bool,
    outm1_gz: bool,
    outm1_fasta: bool,
    has_outm2: bool,
    outm2_gz: bool,
    outm2_fasta: bool,
    has_outs: bool,
    outs_gz: bool,
    outs_fasta: bool,
    paired_interleaved_out1: bool,
    paired_interleaved_outm1: bool,
}

fn is_stdout_path(path: &str) -> bool {
    let lo = path.to_ascii_lowercase();
    lo == "stdout"
        || lo.starts_with("stdout.")
        || lo == "standardout"
        || lo.starts_with("standardout.")
        || path == "-"
}

fn is_fasta_path(path: &str, default_fmt: SeqFormat) -> bool {
    let lo = path.to_ascii_lowercase();
    let stripped = lo
        .strip_suffix(".gz")
        .or_else(|| lo.strip_suffix(".gzip"))
        .unwrap_or(&lo);
    if stripped.ends_with(".fa") || stripped.ends_with(".fasta") || stripped.ends_with(".fna") {
        true
    } else if stripped.ends_with(".fq") || stripped.ends_with(".fastq") {
        false
    } else {
        default_fmt == SeqFormat::Fasta
    }
}

struct OutStream {
    writer: BufWriter<Box<dyn Write + Send>>,
    is_gz: bool,
    ziplevel: u32,
    wrote_any: bool,
}

impl OutStream {
    fn open(path: &str, overwrite: bool, ziplevel: u32) -> Result<Self, String> {
        let is_gz = is_gz_path(path);
        let boxed: Box<dyn Write + Send> = if is_stdout_path(path) {
            Box::new(io::stdout())
        } else {
            if !overwrite && Path::new(path).exists() {
                return Err(format!(
                    "Output file '{}' already exists and overwrite=f",
                    path
                ));
            }
            let f = File::create(path)
                .map_err(|e| format!("Failed to create output '{}': {}", path, e))?;
            Box::new(f)
        };
        Ok(Self {
            writer: BufWriter::with_capacity(1024 * 1024, boxed),
            is_gz,
            ziplevel,
            wrote_any: false,
        })
    }

    fn write_chunk(&mut self, bytes: &[u8]) -> Result<(), String> {
        if !bytes.is_empty() {
            self.writer
                .write_all(bytes)
                .map_err(|e| format!("Write error: {}", e))?;
            self.wrote_any = true;
        }
        Ok(())
    }

    fn finish(mut self) -> Result<(), String> {
        if self.is_gz && !self.wrote_any {
            let enc = GzEncoder::new(Vec::new(), Compression::new(self.ziplevel));
            let empty_gz = enc
                .finish()
                .map_err(|e| format!("Gzip finalize error: {}", e))?;
            self.writer
                .write_all(&empty_gz)
                .map_err(|e| format!("Write error: {}", e))?;
        }
        self.writer
            .flush()
            .map_err(|e| format!("Flush error: {}", e))?;
        Ok(())
    }
}

const GZIP_HEADER: [u8; 10] = [0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff];

struct GzMemberCompressor {
    compress: Compress,
    crc: Crc,
}

impl GzMemberCompressor {
    fn new(ziplevel: u32) -> Self {
        Self {
            compress: Compress::new(Compression::new(ziplevel), false),
            crc: Crc::new(),
        }
    }

    fn compress_into(&mut self, data: &[u8], out: &mut Vec<u8>) -> Result<(), String> {
        out.clear();
        if data.is_empty() {
            return Ok(());
        }
        let est = (data.len() / 2 + 64).max(128);
        if out.capacity() < est {
            out.reserve(est - out.capacity());
        }
        out.extend_from_slice(&GZIP_HEADER);
        self.compress.reset();
        self.crc.reset();
        self.crc.update(data);

        let mut in_pos = 0usize;
        loop {
            let before_in = self.compress.total_in() as usize;
            let status = self
                .compress
                .compress_vec(&data[in_pos..], out, FlushCompress::Finish)
                .map_err(|e| format!("Gzip compression error: {}", e))?;
            in_pos += (self.compress.total_in() as usize) - before_in;
            match status {
                Status::StreamEnd => break,
                Status::Ok | Status::BufError => {
                    if out.capacity() == out.len() {
                        out.reserve(out.len().max(4096));
                    }
                }
            }
        }
        out.extend_from_slice(&self.crc.sum().to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        Ok(())
    }
}

fn compress_member_with(
    comp: &mut GzMemberCompressor,
    data: &[u8],
) -> Result<Vec<u8>, String> {
    if data.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(data.len() / 2 + 64);
    comp.compress_into(data, &mut out)?;
    Ok(out)
}

#[inline]
fn write_record_to_buf(
    r: &ReadView<'_>,
    buf: &mut Vec<u8>,
    as_fasta: bool,
    qout_offset: u8,
    fastawrap: usize,
) {
    let bases = r.bases();
    if as_fasta {
        buf.push(b'>');
        buf.extend_from_slice(r.id);
        buf.push(b'\n');
        if fastawrap == 0 || bases.len() <= fastawrap {
            buf.extend_from_slice(bases);
            buf.push(b'\n');
        } else {
            let mut pos = 0;
            while pos < bases.len() {
                let end = (pos + fastawrap).min(bases.len());
                buf.extend_from_slice(&bases[pos..end]);
                buf.push(b'\n');
                pos = end;
            }
        }
    } else {
        buf.push(b'@');
        buf.extend_from_slice(r.id);
        buf.push(b'\n');
        buf.extend_from_slice(bases);
        buf.extend_from_slice(b"\n+\n");
        if let Some(quals) = r.quals() {
            let old_len = buf.len();
            buf.resize(old_len + quals.len(), 0);
            simd::quals_to_ascii(quals, &mut buf[old_len..], qout_offset);
        } else {
            let fake = 30u8.wrapping_add(qout_offset);
            let old_len = buf.len();
            buf.resize(old_len + bases.len(), fake);
        }
        buf.push(b'\n');
    }
}

#[inline(always)]
fn view_from_span<'a>(buf: &'a mut [u8], sp: FastqSpan) -> ReadView<'a> {
    let (before_seq, rest) = buf.split_at_mut(sp.seq_start);
    let id = &before_seq[sp.id_start..sp.id_end];
    let (seq_part, rest2) = rest.split_at_mut(sp.qual_start - sp.seq_start);
    let bases = &mut seq_part[..sp.seq_end - sp.seq_start];
    let quals = &mut rest2[..sp.qual_end - sp.qual_start];
    ReadView::new(id, bases, Some(quals))
}

struct WorkerCtx<'a> {
    cfg: &'a Config,
    table: &'a KmerTable,
    tables: &'a QualityTables,
    overlap: OverlapParams,
    trim_e: f32,
    nprob: f32,
    fast_min_q: u8,
    qin_offset: u8,
    qout_offset: u8,
    do_kmer_trimming: bool,
    do_kmer_filtering: bool,
    filter_gc: bool,
    entropy_tracker: Option<EntropyTracker>,
    rc_buf: Vec<u8>,
    spans1: Vec<FastqSpan>,
    spans2: Vec<FastqSpan>,
}

impl<'a> WorkerCtx<'a> {
    fn new(
        cfg: &'a Config,
        table: &'a KmerTable,
        tables: &'a QualityTables,
        qin_offset: u8,
        qout_offset: u8,
    ) -> Self {
        let trim_e = phred_to_prob_error(cfg.trimq as f64) as f32;
        let nprob = (trim_e * 1.1f32).clamp(0.75f32, 1.0f32);
        let fast_min_q = compute_fast_min_q(&tables.prob_error, trim_e);
        let do_kmer_trimming = table.stored_kmers > 0 && cfg.ktrim != KtrimMode::None;
        let do_kmer_filtering = table.stored_kmers > 0 && cfg.ktrim == KtrimMode::None;
        let filter_gc = cfg.min_gc > 0.0 || cfg.max_gc < 1.0;
        let overlap = OverlapParams::new(
            cfg.strict_overlap,
            cfg.min_overlap0,
            cfg.min_overlap,
            cfg.min_insert0,
            cfg.min_insert,
        );
        let entropy_tracker = if cfg.entropy_cutoff >= 0.0 {
            Some(EntropyTracker::new(
                cfg.entropy_k,
                cfg.entropy_window,
                cfg.entropy_cutoff,
            ))
        } else {
            None
        };
        Self {
            cfg,
            table,
            tables,
            overlap,
            trim_e,
            nprob,
            fast_min_q,
            qin_offset,
            qout_offset,
            do_kmer_trimming,
            do_kmer_filtering,
            filter_gc,
            entropy_tracker,
            rc_buf: Vec::with_capacity(512),
            spans1: Vec::with_capacity(CHUNK_RECORDS),
            spans2: Vec::with_capacity(CHUNK_RECORDS),
        }
    }

    #[inline]
    fn set_discarded(&self, r: &mut ReadView<'_>) {
        if self.cfg.trim_failures_to_1bp {
            if r.len() > 1 {
                r.trim_by_amount(0, r.len() - 1, 1);
            }
        } else {
            r.discarded = true;
        }
    }

    #[inline]
    fn is_discarded(&self, r: &ReadView<'_>) -> bool {
        if r.discarded {
            return true;
        }
        self.cfg.trim_failures_to_1bp && r.len() == 1
    }

    #[inline]
    fn should_remove(&self, r1: &ReadView<'_>, r2: Option<&ReadView<'_>>) -> bool {
        let d1 = self.is_discarded(r1);
        let d2 = match r2 {
            Some(r) => self.is_discarded(r),
            None => false,
        };
        if self.cfg.remove_if_either_bad {
            d1 || d2
        } else {
            d1 && (r2.is_none() || d2)
        }
    }

    fn ktrim_read(&self, r: &mut ReadView<'_>, is_r2: bool, stats: &mut RunStats) -> usize {
        if (self.cfg.skip_r1 && !is_r2) || (self.cfg.skip_r2 && is_r2) {
            return 0;
        }
        let min_k_needed = if self.table.use_short_kmers {
            self.table.k.min(self.table.mink).max(1)
        } else {
            self.table.k.max(1)
        };
        let rlen = r.len();
        if rlen < min_k_needed {
            return 0;
        }
        let start = if self.cfg.restrict_right == 0 {
            0
        } else {
            rlen.saturating_sub(self.cfg.restrict_right)
        };
        let stop = if self.cfg.restrict_left == 0 {
            rlen
        } else {
            rlen.min(self.cfg.restrict_left)
        };

        let bases = r.bases();
        let early_exit_first = self.cfg.ktrim == KtrimMode::Right;
        let main = self.table.scan_ktrim_main(bases, start, stop, early_exit_first);
        let mut found = main.found;
        let mut id0 = main.first_id;
        let mut min_loc = main.min_loc;
        let mut max_loc = main.max_loc;
        let mut min_loc_excl = if min_loc != 999_999_999 {
            min_loc + (self.table.k as i32)
        } else {
            999_999_999
        };
        let mut max_loc_excl = if max_loc != -1 {
            max_loc - (self.table.k as i32)
        } else {
            -1
        };

        if self.table.use_short_kmers && found == 0 {
            let (sf, sid, smin, smax, smine, smaxe) = self.table.scan_ktrim_short(
                bases,
                start,
                stop,
                self.cfg.ktrim == KtrimMode::Left,
                self.cfg.ktrim == KtrimMode::Right,
            );
            found = sf;
            id0 = sid;
            min_loc = smin;
            max_loc = smax;
            min_loc_excl = smine;
            max_loc_excl = smaxe;
        }

        if found == 0 {
            return 0;
        }

        if id0 > 0 && (id0 as usize) < stats.scaffold_read_counts.len() {
            stats.scaffold_read_counts[id0 as usize] += 1;
            stats.scaffold_base_counts[id0 as usize] += rlen as u64;
        }

        if self.cfg.trim_pad != 0 {
            let pad = self.cfg.trim_pad as i32;
            let bl = rlen as i32;
            max_loc = (max_loc + pad).clamp(0, bl);
            min_loc = (min_loc - pad).clamp(0, bl);
            max_loc_excl = (max_loc_excl + pad).clamp(0, bl);
            min_loc_excl = (min_loc_excl - pad).clamp(0, bl);
        }

        match self.cfg.ktrim {
            KtrimMode::Left => {
                let left_pos = if self.cfg.ktrim_exclusive {
                    max_loc_excl + 1
                } else {
                    max_loc + 1
                };
                r.trim_to_position(left_pos as isize, (rlen as isize) - 1, 1)
            }
            KtrimMode::Right => {
                let right_pos = if self.cfg.ktrim_exclusive {
                    min_loc_excl - 1
                } else {
                    min_loc - 1
                };
                r.trim_to_position(0, right_pos as isize, 1)
            }
            _ => 0,
        }
    }

    fn kmask_read(&self, r: &mut ReadView<'_>, is_r2: bool, stats: &mut RunStats) -> usize {
        if (self.cfg.skip_r1 && !is_r2) || (self.cfg.skip_r2 && is_r2) {
            return 0;
        }
        let rlen = r.len();
        if rlen < self.table.k {
            return 0;
        }
        let start = if self.cfg.restrict_right == 0 {
            0
        } else {
            rlen.saturating_sub(self.cfg.restrict_right)
        };
        let stop = if self.cfg.restrict_left == 0 {
            rlen
        } else {
            rlen.min(self.cfg.restrict_left)
        };
        let mut mask_bits = vec![false; rlen];
        let mut kmer = 0u64;
        let mut rkmer = 0u64;
        let mut len = 0usize;
        let mut id0 = 0u32;
        let mut found = 0u32;
        let pad = self.cfg.trim_pad;
        let bases = r.bases();
        for (i, &b) in bases.iter().enumerate().take(stop).skip(start) {
            let x = crate::kmer::base_to_num0(b);
            let x2 = crate::kmer::base_to_comp0(b);
            kmer = ((kmer << 2) | x) & self.table.mask;
            rkmer = ((rkmer >> 2) | (x2 << self.table.shift2)) & self.table.mask;
            if self.table.forbid_ns && !crate::kmer::is_defined_base(b) {
                len = 0;
                rkmer = 0;
            } else {
                len += 1;
            }
            if len >= self.table.minlen2 && i >= self.table.minlen {
                let id = self.table.get_value(kmer, rkmer, self.table.k, i, self.table.qhdist);
                if id > 0 {
                    if id0 == 0 {
                        id0 = id;
                    }
                    found += 1;
                    let a = ((i as isize) - (self.table.k as isize - 1) - pad).max(0) as usize;
                    let b_end = ((i as isize) + 1 + pad).min(rlen as isize).max(0) as usize;
                    for m in &mut mask_bits[a..b_end] {
                        *m = true;
                    }
                }
            }
        }
        if found == 0 {
            return 0;
        }
        if id0 > 0 && (id0 as usize) < stats.scaffold_read_counts.len() {
            stats.scaffold_read_counts[id0 as usize] += 1;
            stats.scaffold_base_counts[id0 as usize] += rlen as u64;
        }
        let mut masked = 0usize;
        let sym = self.cfg.trim_symbol;
        let lc = self.cfg.kmask_lowercase;
        let bases_mut = r.bases_mut();
        for i in 0..rlen {
            if mask_bits[i] {
                if lc {
                    bases_mut[i] = bases_mut[i].to_ascii_lowercase();
                } else {
                    bases_mut[i] = sym;
                }
                masked += 1;
            }
        }
        masked
    }

    fn kfilter_read(&self, r: &ReadView<'_>, is_r2: bool, stats: &mut RunStats) -> bool {
        if (self.cfg.skip_r1 && !is_r2) || (self.cfg.skip_r2 && is_r2) {
            return false;
        }
        let rlen = r.len();
        if rlen < self.table.k {
            return false;
        }
        let max_bad = if self.cfg.min_kmer_fraction == 0.0 {
            self.cfg.max_bad_kmers0
        } else {
            let vk = num_valid_kmers(r.bases(), self.table.k);
            let frac_lim = ((vk.saturating_sub(1) as f32) * self.cfg.min_kmer_fraction) as usize;
            self.cfg.max_bad_kmers0.max(frac_lim)
        };
        let start = if self.cfg.restrict_right == 0 {
            0
        } else {
            rlen.saturating_sub(self.cfg.restrict_right)
        };
        let stop = if self.cfg.restrict_left == 0 {
            rlen
        } else {
            rlen.min(self.cfg.restrict_left)
        };
        let res = self.table.scan_kfilter(r.bases(), start, stop, max_bad);
        if (res.found as usize) > max_bad {
            let id = res.trigger_id as usize;
            if id > 0 && id < stats.scaffold_read_counts.len() {
                stats.scaffold_read_counts[id] += 1;
                stats.scaffold_base_counts[id] += rlen as u64;
            }
            true
        } else {
            false
        }
    }

    fn qtrim_read(&self, r: &mut ReadView<'_>) -> usize {
        if self.trim_e >= 1.0 && !matches!(self.cfg.qtrim, QtrimMode::Window(_)) {
            return 0;
        }
        match self.cfg.qtrim {
            QtrimMode::None => 0,
            QtrimMode::Window(win) => {
                let b = test_right_window(r.bases(), r.quals(), self.cfg.trimq as u8, win);
                r.trim_by_amount(0, b, 1)
            }
            QtrimMode::Left | QtrimMode::Right | QtrimMode::Both => {
                let trim_l = matches!(self.cfg.qtrim, QtrimMode::Left | QtrimMode::Both);
                let trim_r = matches!(self.cfg.qtrim, QtrimMode::Right | QtrimMode::Both);
                let (a0, b0) = if let Some(quals) = r.quals() {
                    simd::mott_trim(
                        r.bases(),
                        quals,
                        &self.tables.prob_error,
                        self.trim_e,
                        self.nprob,
                        self.fast_min_q,
                    )
                } else if self.trim_e >= 1.0 {
                    (0, 0)
                } else {
                    (test_left_n(r.bases()), test_right_n(r.bases()))
                };
                let a = if trim_l { a0 } else { 0 };
                let b = if trim_r { b0 } else { 0 };
                r.trim_by_amount(a, b, 1)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn process_pair_views(
        &mut self,
        mut r1: ReadView<'_>,
        mut r2: Option<ReadView<'_>>,
        stats: &mut RunStats,
        spec: &OutputSpec,
        out1: &mut Vec<u8>,
        out2: &mut Vec<u8>,
        outm1: &mut Vec<u8>,
        outm2: &mut Vec<u8>,
        outs: &mut Vec<u8>,
    ) {
        simd::validate_and_clamp(
            r1.bases,
            r1.quals.as_deref_mut(),
            self.qin_offset,
            self.cfg.change_quality,
            self.cfg.min_called_quality,
            self.cfg.max_called_quality,
            self.cfg.to_upper,
        );
        if let Some(ref mut r2m) = r2 {
            simd::validate_and_clamp(
                r2m.bases,
                r2m.quals.as_deref_mut(),
                self.qin_offset,
                self.cfg.change_quality,
                self.cfg.min_called_quality,
                self.cfg.max_called_quality,
                self.cfg.to_upper,
            );
        }

        let init_len1 = r1.len();
        let init_len2 = r2.as_ref().map(|r| r.len()).unwrap_or(0);
        let init_pair_len = init_len1 + init_len2;
        let pair_count: u64 = if r2.is_some() { 2 } else { 1 };

        let minlen1 = (((init_len1 as f32) * self.cfg.min_len_fraction) as usize)
            .max(self.cfg.min_read_length);
        let minlen2 = (((init_len2 as f32) * self.cfg.min_len_fraction) as usize)
            .max(self.cfg.min_read_length);

        stats.reads_in += pair_count;
        stats.bases_in += init_pair_len as u64;

        let mut remove = false;
        let mut send_to_bad = false;

        // 1. GC filter
        if self.filter_gc && init_pair_len > 0 {
            let mut gc1 = if init_len1 > 0 { r1.gc() } else { -1.0 };
            let mut gc2 = if init_len2 > 0 {
                r2.as_ref().unwrap().gc()
            } else {
                gc1
            };
            if gc1 < 0.0 {
                gc1 = gc2;
            }
            if self.cfg.use_pair_gc && r2.is_some() {
                let gc = (gc1 * (init_len1 as f32) + gc2 * (init_len2 as f32))
                    / (init_pair_len as f32);
                gc1 = gc;
                gc2 = gc;
            }
            if !self.is_discarded(&r1) && (gc1 < self.cfg.min_gc || gc1 > self.cfg.max_gc) {
                self.set_discarded(&mut r1);
                stats.bases_badgc += init_len1 as u64;
                stats.reads_badgc += 1;
            }
            if let Some(ref mut r2m) = r2 {
                if !self.is_discarded(r2m) && (gc2 < self.cfg.min_gc || gc2 > self.cfg.max_gc) {
                    self.set_discarded(r2m);
                    stats.bases_badgc += init_len2 as u64;
                    stats.reads_badgc += 1;
                }
            }
        }

        // 2. Force trimming
        if self.cfg.force_trim_left > 0
            || self.cfg.force_trim_right > 0
            || self.cfg.force_trim_right2 > 0
            || self.cfg.force_trim_modulo > 0
        {
            if !self.is_discarded(&r1) {
                let len = r1.len() as isize;
                let a = self.cfg.force_trim_left as isize;
                let b0 = if self.cfg.force_trim_modulo > 0 {
                    len - 1 - (len % (self.cfg.force_trim_modulo as isize))
                } else {
                    len
                };
                let b1 = if self.cfg.force_trim_right > 0 {
                    self.cfg.force_trim_right as isize
                } else {
                    len
                };
                let b2 = if self.cfg.force_trim_right2 > 0 {
                    len - 1 - (self.cfg.force_trim_right2 as isize)
                } else {
                    len
                };
                let b = b0.min(b1).min(b2);
                let x = r1.trim_to_position(a, b, 1);
                stats.bases_ftrimmed += x as u64;
                if x > 0 {
                    stats.reads_ftrimmed += 1;
                }
                if r1.len() < minlen1 {
                    self.set_discarded(&mut r1);
                }
            }
            if let Some(ref mut r2m) = r2 {
                if !self.is_discarded(r2m) {
                    let len = r2m.len() as isize;
                    let a = self.cfg.force_trim_left as isize;
                    let b0 = if self.cfg.force_trim_modulo > 0 {
                        len - 1 - (len % (self.cfg.force_trim_modulo as isize))
                    } else {
                        len
                    };
                    let b1 = if self.cfg.force_trim_right > 0 {
                        self.cfg.force_trim_right as isize
                    } else {
                        len
                    };
                    let b2 = if self.cfg.force_trim_right2 > 0 {
                        len - 1 - (self.cfg.force_trim_right2 as isize)
                    } else {
                        len
                    };
                    let b = b0.min(b1).min(b2);
                    let x = r2m.trim_to_position(a, b, 1);
                    stats.bases_ftrimmed += x as u64;
                    if x > 0 {
                        stats.reads_ftrimmed += 1;
                    }
                    if r2m.len() < minlen2 {
                        self.set_discarded(r2m);
                    }
                }
            }
        }

        if !self.is_discarded(&r1) && r1.len() < minlen1 {
            self.set_discarded(&mut r1);
        }
        if let Some(ref mut r2m) = r2 {
            if !self.is_discarded(r2m) && r2m.len() < minlen2 {
                self.set_discarded(r2m);
            }
        }

        if self.should_remove(&r1, r2.as_ref()) {
            remove = true;
            send_to_bad = true;
            stats.bases_qfiltered += init_pair_len as u64;
            stats.reads_qfiltered += pair_count;
        }

        // 3. K-mer trimming or filtering
        if !remove {
            if self.do_kmer_trimming {
                let mut xsum = 0usize;
                let mut rktsum = 0u64;
                if matches!(self.cfg.ktrim, KtrimMode::Right | KtrimMode::Left) {
                    let x1 = self.ktrim_read(&mut r1, false, stats);
                    xsum += x1;
                    if x1 > 0 {
                        rktsum += 1;
                    }
                    if r1.len() < minlen1 {
                        self.set_discarded(&mut r1);
                    }
                    if let Some(ref mut r2m) = r2 {
                        let x2 = self.ktrim_read(r2m, true, stats);
                        xsum += x2;
                        if x2 > 0 {
                            rktsum += 1;
                        }
                        if r2m.len() < minlen2 {
                            self.set_discarded(r2m);
                        }
                    }
                } else if self.cfg.ktrim == KtrimMode::Mask {
                    let x1 = self.kmask_read(&mut r1, false, stats);
                    xsum += x1;
                    if x1 > 0 {
                        rktsum += 1;
                    }
                    if r1.len() < minlen1 {
                        self.set_discarded(&mut r1);
                    }
                    if let Some(ref mut r2m) = r2 {
                        let x2 = self.kmask_read(r2m, true, stats);
                        xsum += x2;
                        if x2 > 0 {
                            rktsum += 1;
                        }
                        if r2m.len() < minlen2 {
                            self.set_discarded(r2m);
                        }
                    }
                }

                if self.should_remove(&r1, r2.as_ref()) {
                    if self.cfg.ktrim != KtrimMode::Mask {
                        xsum += r1.len() + r2.as_ref().map(|r| r.len()).unwrap_or(0);
                        rktsum = pair_count;
                    }
                    remove = true;
                    if self.cfg.add_trimmed_to_bad {
                        send_to_bad = true;
                    }
                } else if self.cfg.ktrim == KtrimMode::Right
                    && self.cfg.trim_pairs_evenly
                    && xsum > 0
                {
                    if let Some(ref mut r2m) = r2 {
                        if r1.len() != r2m.len() {
                            let x = if r1.len() > r2m.len() {
                                r1.trim_to_position(0, (r2m.len() as isize) - 1, 1)
                            } else {
                                r2m.trim_to_position(0, (r1.len() as isize) - 1, 1)
                            };
                            if rktsum < 2 {
                                rktsum += 1;
                            }
                            xsum += x;
                        }
                    }
                }
                stats.bases_ktrimmed += xsum as u64;
                stats.reads_ktrimmed += rktsum;
            } else if self.do_kmer_filtering {
                if self.kfilter_read(&r1, false, stats) {
                    self.set_discarded(&mut r1);
                }
                if let Some(ref mut r2m) = r2 {
                    if self.kfilter_read(r2m, true, stats) {
                        self.set_discarded(r2m);
                    }
                }
                if self.should_remove(&r1, r2.as_ref()) {
                    remove = true;
                    send_to_bad = true;
                    stats.reads_kfiltered += pair_count;
                    stats.bases_kfiltered += init_pair_len as u64;
                }
            }
        }

        // 4. Trim by overlap (tbo=t)
        if !remove && self.cfg.trim_by_overlap {
            if let Some(ref mut r2m) = r2 {
                let ee = r1
                    .expected_errors(false, 0, self.tables)
                    .max(r2m.expected_errors(false, 0, self.tables));
                if ee < self.overlap.mee_filter {
                    let r2_len = r2m.len();
                    if self.rc_buf.len() < r2_len {
                        self.rc_buf.resize(r2_len, 0);
                    }
                    simd::revcomp_copy(r2m.bases(), &mut self.rc_buf[..r2_len]);
                    if let Some(best_insert) = mate_by_overlap_ratio(
                        r1.bases(),
                        &self.rc_buf[..r2_len],
                        &self.overlap,
                        self.tables,
                    ) {
                        if best_insert < r1.len() {
                            let x = r1.trim_to_position(0, (best_insert as isize) - 1, 1);
                            stats.reads_tbo += 1;
                            stats.bases_tbo += x as u64;
                        }
                        if best_insert < r2m.len() {
                            let x = r2m.trim_to_position(0, (best_insert as isize) - 1, 1);
                            stats.reads_tbo += 1;
                            stats.bases_tbo += x as u64;
                        }
                    }
                }
            }
        }

        // 5. Polymer trimming
        if !remove && self.cfg.trim_poly_a > 0 {
            let x1 = trim_poly_a(&mut r1, self.cfg.trim_poly_a);
            stats.bases_polytrimmed += x1 as u64;
            if x1 > 0 {
                stats.reads_polytrimmed += 1;
            }
            if r1.len() < minlen1 {
                self.set_discarded(&mut r1);
            }
            if let Some(ref mut r2m) = r2 {
                let x2 = trim_poly_a(r2m, self.cfg.trim_poly_a);
                stats.bases_polytrimmed += x2 as u64;
                if x2 > 0 {
                    stats.reads_polytrimmed += 1;
                }
                if r2m.len() < minlen2 {
                    self.set_discarded(r2m);
                }
            }
            if self.should_remove(&r1, r2.as_ref()) {
                stats.bases_polytrimmed +=
                    (r1.len() + r2.as_ref().map(|r| r.len()).unwrap_or(0)) as u64;
                remove = true;
                if self.cfg.add_trimmed_to_bad {
                    send_to_bad = true;
                }
            }
        }

        if !remove
            && (self.cfg.trim_poly_g_left > 0
                || self.cfg.trim_poly_g_right > 0
                || self.cfg.filter_poly_g > 0)
        {
            if self.cfg.filter_poly_g > 0 && r1.count_left(b'G') >= self.cfg.filter_poly_g {
                self.set_discarded(&mut r1);
                stats.reads_polytrimmed += 1;
            } else if self.cfg.trim_poly_g_left > 0 || self.cfg.trim_poly_g_right > 0 {
                let x1 = trim_poly_char(
                    &mut r1,
                    self.cfg.trim_poly_g_left,
                    self.cfg.trim_poly_g_right,
                    b'G',
                );
                stats.bases_polytrimmed += x1 as u64;
                if x1 > 0 {
                    stats.reads_polytrimmed += 1;
                }
                if r1.len() < minlen1 {
                    self.set_discarded(&mut r1);
                }
            }
            if let Some(ref mut r2m) = r2 {
                if self.cfg.filter_poly_g > 0 && r2m.count_left(b'G') >= self.cfg.filter_poly_g {
                    self.set_discarded(&mut r1);
                    stats.reads_polytrimmed += 1;
                } else if self.cfg.trim_poly_g_left > 0 || self.cfg.trim_poly_g_right > 0 {
                    let x2 = trim_poly_char(
                        r2m,
                        self.cfg.trim_poly_g_left,
                        self.cfg.trim_poly_g_right,
                        b'G',
                    );
                    stats.bases_polytrimmed += x2 as u64;
                    if x2 > 0 {
                        stats.reads_polytrimmed += 1;
                    }
                    if r2m.len() < minlen2 {
                        self.set_discarded(r2m);
                    }
                }
            }
            if self.should_remove(&r1, r2.as_ref()) {
                stats.bases_polytrimmed +=
                    (r1.len() + r2.as_ref().map(|r| r.len()).unwrap_or(0)) as u64;
                remove = true;
                if self.cfg.add_trimmed_to_bad {
                    send_to_bad = true;
                }
            }
        }

        if !remove
            && (self.cfg.trim_poly_c_left > 0
                || self.cfg.trim_poly_c_right > 0
                || self.cfg.filter_poly_c > 0)
        {
            if self.cfg.filter_poly_c > 0 && r1.count_left(b'G') >= self.cfg.filter_poly_c {
                self.set_discarded(&mut r1);
                stats.reads_polytrimmed += 1;
            } else if self.cfg.trim_poly_c_left > 0 || self.cfg.trim_poly_c_right > 0 {
                let x1 = trim_poly_char(
                    &mut r1,
                    self.cfg.trim_poly_c_left,
                    self.cfg.trim_poly_c_right,
                    b'C',
                );
                stats.bases_polytrimmed += x1 as u64;
                if x1 > 0 {
                    stats.reads_polytrimmed += 1;
                }
                if r1.len() < minlen1 {
                    self.set_discarded(&mut r1);
                }
            }
            if let Some(ref mut r2m) = r2 {
                if self.cfg.filter_poly_c > 0 && r2m.count_left(b'G') >= self.cfg.filter_poly_c {
                    self.set_discarded(&mut r1);
                    stats.reads_polytrimmed += 1;
                } else if self.cfg.trim_poly_c_left > 0 || self.cfg.trim_poly_c_right > 0 {
                    let x2 = trim_poly_char(
                        r2m,
                        self.cfg.trim_poly_c_left,
                        self.cfg.trim_poly_c_right,
                        b'C',
                    );
                    stats.bases_polytrimmed += x2 as u64;
                    if x2 > 0 {
                        stats.reads_polytrimmed += 1;
                    }
                    if r2m.len() < minlen2 {
                        self.set_discarded(r2m);
                    }
                }
            }
            if self.should_remove(&r1, r2.as_ref()) {
                stats.bases_polytrimmed +=
                    (r1.len() + r2.as_ref().map(|r| r.len()).unwrap_or(0)) as u64;
                remove = true;
                if self.cfg.add_trimmed_to_bad {
                    send_to_bad = true;
                }
            }
        }

        // 6. Quality trimming + minlen/maxlen
        if !remove {
            if self.cfg.qtrim != QtrimMode::None {
                let x1 = self.qtrim_read(&mut r1);
                stats.bases_qtrimmed += x1 as u64;
                if x1 > 0 {
                    stats.reads_qtrimmed += 1;
                }
                if let Some(ref mut r2m) = r2 {
                    let x2 = self.qtrim_read(r2m);
                    stats.bases_qtrimmed += x2 as u64;
                    if x2 > 0 {
                        stats.reads_qtrimmed += 1;
                    }
                }
            }

            if !self.is_discarded(&r1) {
                let l = r1.len();
                if l < minlen1 || l > self.cfg.max_read_length {
                    self.set_discarded(&mut r1);
                }
            }
            if let Some(ref mut r2m) = r2 {
                if !self.is_discarded(r2m) {
                    let l = r2m.len();
                    if l < minlen2 || l > self.cfg.max_read_length {
                        self.set_discarded(r2m);
                    }
                }
            }

            if self.should_remove(&r1, r2.as_ref()) {
                stats.bases_qtrimmed +=
                    (r1.len() + r2.as_ref().map(|r| r.len()).unwrap_or(0)) as u64;
                remove = true;
                if self.cfg.add_trimmed_to_bad {
                    send_to_bad = true;
                }
            }
        }

        // 7. Quality filtering (maq, mbq, maxns, mcb)
        if !remove {
            if self.cfg.min_avg_quality > 0.0 {
                if r1.quals().is_some()
                    && r1.avg_quality(false, self.cfg.min_avg_quality_bases, self.tables)
                        < (self.cfg.min_avg_quality as f64)
                {
                    self.set_discarded(&mut r1);
                }
                if let Some(ref mut r2m) = r2 {
                    if r2m.quals().is_some()
                        && r2m.avg_quality(false, self.cfg.min_avg_quality_bases, self.tables)
                            < (self.cfg.min_avg_quality as f64)
                    {
                        self.set_discarded(r2m);
                    }
                }
            }

            if self.cfg.min_base_quality > 0 {
                if let Some(q1) = r1.quals() {
                    if simd::min_qual(q1) < self.cfg.min_base_quality {
                        self.set_discarded(&mut r1);
                    }
                }
                if let Some(ref mut r2m) = r2 {
                    if let Some(q2) = r2m.quals() {
                        if simd::min_qual(q2) < self.cfg.min_base_quality {
                            self.set_discarded(r2m);
                        }
                    }
                }
            }

            if self.cfg.max_ns >= 0 {
                if simd::count_ns(r1.bases()) as i32 > self.cfg.max_ns {
                    stats.reads_nfiltered += 1;
                    stats.bases_nfiltered += r1.len() as u64;
                    self.set_discarded(&mut r1);
                }
                if let Some(ref mut r2m) = r2 {
                    if simd::count_ns(r2m.bases()) as i32 > self.cfg.max_ns {
                        stats.reads_nfiltered += 1;
                        stats.bases_nfiltered += r2m.len() as u64;
                        self.set_discarded(r2m);
                    }
                }
            }

            if self.cfg.min_consecutive_bases > 0 {
                if !self.is_discarded(&r1)
                    && !r1.has_min_consecutive_bases(self.cfg.min_consecutive_bases)
                {
                    self.set_discarded(&mut r1);
                }
                if let Some(ref mut r2m) = r2 {
                    if !self.is_discarded(r2m)
                        && !r2m.has_min_consecutive_bases(self.cfg.min_consecutive_bases)
                    {
                        self.set_discarded(r2m);
                    }
                }
            }

            if self.should_remove(&r1, r2.as_ref()) {
                stats.bases_qfiltered +=
                    (r1.len() + r2.as_ref().map(|r| r.len()).unwrap_or(0)) as u64;
                stats.reads_qfiltered += pair_count;
                remove = true;
                if self.cfg.add_trimmed_to_bad {
                    send_to_bad = true;
                }
            }
        }

        // 8. Entropy filtering
        if !remove {
            if let Some(mut tracker) = self.entropy_tracker.take() {
                let r1_fail = !self.is_discarded(&r1) && !tracker.passes(r1.bases());
                if r1_fail {
                    self.set_discarded(&mut r1);
                }
                if let Some(ref mut r2m) = r2 {
                    let r2_fail = !self.is_discarded(r2m) && !tracker.passes(r2m.bases());
                    if r2_fail {
                        self.set_discarded(r2m);
                    }
                }
                self.entropy_tracker = Some(tracker);
                if self.should_remove(&r1, r2.as_ref()) {
                    stats.bases_efiltered +=
                        (r1.len() + r2.as_ref().map(|r| r.len()).unwrap_or(0)) as u64;
                    stats.reads_efiltered += pair_count;
                    remove = true;
                    send_to_bad = true;
                }
            }
        }

        // 9. Singletons output (outs)
        if spec.has_outs {
            let d1 = self.is_discarded(&r1);
            let d2_null_or_disc = match r2.as_ref() {
                None => true,
                Some(r) => self.is_discarded(r),
            };
            if !d1 && d2_null_or_disc && r2.is_some() {
                write_record_to_buf(
                    &r1,
                    outs,
                    spec.outs_fasta,
                    self.qout_offset,
                    self.cfg.fastawrap,
                );
            } else if let Some(ref r2m) = r2 {
                if d1 && !self.is_discarded(r2m) {
                    write_record_to_buf(
                        r2m,
                        outs,
                        spec.outs_fasta,
                        self.qout_offset,
                        self.cfg.fastawrap,
                    );
                }
            }
        }

        // 10. Route to out or outm
        let final_pair_bases = (r1.len() + r2.as_ref().map(|r| r.len()).unwrap_or(0)) as u64;
        if remove && !self.cfg.trim_failures_to_1bp {
            stats.reads_outm += pair_count;
            stats.bases_outm += final_pair_bases;
            if send_to_bad {
                if spec.has_outm1 {
                    write_record_to_buf(
                        &r1,
                        outm1,
                        spec.outm1_fasta,
                        self.qout_offset,
                        self.cfg.fastawrap,
                    );
                    if spec.paired_interleaved_outm1 {
                        if let Some(ref r2m) = r2 {
                            write_record_to_buf(
                                r2m,
                                outm1,
                                spec.outm1_fasta,
                                self.qout_offset,
                                self.cfg.fastawrap,
                            );
                        }
                    }
                }
                if spec.has_outm2 {
                    if let Some(ref r2m) = r2 {
                        write_record_to_buf(
                            r2m,
                            outm2,
                            spec.outm2_fasta,
                            self.qout_offset,
                            self.cfg.fastawrap,
                        );
                    }
                }
            }
        } else {
            stats.reads_out += pair_count;
            stats.bases_out += final_pair_bases;
            if spec.has_out1 {
                write_record_to_buf(
                    &r1,
                    out1,
                    spec.out1_fasta,
                    self.qout_offset,
                    self.cfg.fastawrap,
                );
                if spec.paired_interleaved_out1 {
                    if let Some(ref r2m) = r2 {
                        write_record_to_buf(
                            r2m,
                            out1,
                            spec.out1_fasta,
                            self.qout_offset,
                            self.cfg.fastawrap,
                        );
                    }
                }
            }
            if spec.has_out2 {
                if let Some(ref r2m) = r2 {
                    write_record_to_buf(
                        r2m,
                        out2,
                        spec.out2_fasta,
                        self.qout_offset,
                        self.cfg.fastawrap,
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn process_payload(
        &mut self,
        payload: InputPayload,
        in1_label: &str,
        in2_label: &str,
        stats: &mut RunStats,
        spec: &OutputSpec,
        out1: &mut Vec<u8>,
        out2: &mut Vec<u8>,
        outm1: &mut Vec<u8>,
        outm2: &mut Vec<u8>,
        outs: &mut Vec<u8>,
    ) -> Result<RecycledBufs, String> {
        match payload {
            InputPayload::FastqRaw {
                mut buf1,
                mut buf2,
                interleaved,
                max_pairs,
            } => {
                parse_fastq_chunk_spans(&buf1, self.cfg.trd, in1_label, &mut self.spans1)?;
                if let Some(ref mut b2) = buf2 {
                    parse_fastq_chunk_spans(b2, self.cfg.trd, in2_label, &mut self.spans2)?;
                    if self.spans1.len() != self.spans2.len() {
                        return Err(format!(
                            "Paired input files have mismatched read counts ({} vs {})",
                            self.spans1.len(),
                            self.spans2.len()
                        ));
                    }
                    let n = self.spans1.len().min(max_pairs);
                    let spans1 = std::mem::take(&mut self.spans1);
                    let spans2 = std::mem::take(&mut self.spans2);
                    for i in 0..n {
                        let v1 = view_from_span(&mut buf1, spans1[i]);
                        let v2 = view_from_span(b2, spans2[i]);
                        self.process_pair_views(
                            v1,
                            Some(v2),
                            stats,
                            spec,
                            out1,
                            out2,
                            outm1,
                            outm2,
                            outs,
                        );
                    }
                    self.spans1 = spans1;
                    self.spans2 = spans2;
                } else if interleaved {
                    if !self.spans1.len().is_multiple_of(2) {
                        return Err("Interleaved input has an odd number of reads".to_string());
                    }
                    let n_pairs = (self.spans1.len() / 2).min(max_pairs);
                    let spans1 = std::mem::take(&mut self.spans1);
                    for i in 0..n_pairs {
                        let s1 = spans1[2 * i];
                        let s2 = spans1[2 * i + 1];
                        let split_at = s2.id_start - 1;
                        let (part1, part2) = buf1.split_at_mut(split_at);
                        let v1 = view_from_span(part1, s1);
                        let s2_adj = FastqSpan {
                            id_start: s2.id_start - split_at,
                            id_end: s2.id_end - split_at,
                            seq_start: s2.seq_start - split_at,
                            seq_end: s2.seq_end - split_at,
                            qual_start: s2.qual_start - split_at,
                            qual_end: s2.qual_end - split_at,
                        };
                        let v2 = view_from_span(part2, s2_adj);
                        self.process_pair_views(
                            v1,
                            Some(v2),
                            stats,
                            spec,
                            out1,
                            out2,
                            outm1,
                            outm2,
                            outs,
                        );
                    }
                    self.spans1 = spans1;
                } else {
                    let n = self.spans1.len().min(max_pairs);
                    let spans1 = std::mem::take(&mut self.spans1);
                    for &sp in spans1.iter().take(n) {
                        let v1 = view_from_span(&mut buf1, sp);
                        self.process_pair_views(
                            v1,
                            None,
                            stats,
                            spec,
                            out1,
                            out2,
                            outm1,
                            outm2,
                            outs,
                        );
                    }
                    self.spans1 = spans1;
                }
                Ok((Some(buf1), buf2))
            }
            InputPayload::Records { mut r1, mut r2 } => {
                if let Some(ref mut v2) = r2 {
                    for (a, b) in r1.iter_mut().zip(v2.iter_mut()) {
                        let va = ReadView::new(&a.id, &mut a.bases, a.quals.as_deref_mut());
                        let vb = ReadView::new(&b.id, &mut b.bases, b.quals.as_deref_mut());
                        self.process_pair_views(
                            va,
                            Some(vb),
                            stats,
                            spec,
                            out1,
                            out2,
                            outm1,
                            outm2,
                            outs,
                        );
                    }
                } else {
                    for a in r1.iter_mut() {
                        let va = ReadView::new(&a.id, &mut a.bases, a.quals.as_deref_mut());
                        self.process_pair_views(
                            va,
                            None,
                            stats,
                            spec,
                            out1,
                            out2,
                            outm1,
                            outm2,
                            outs,
                        );
                    }
                }
                Ok((None, None))
            }
        }
    }
}

pub fn run_pipeline(cfg: &Config, table: Arc<KmerTable>) -> Result<RunStats, String> {
    let in1_path = cfg.in1.as_deref().ok_or("Missing in1")?;
    let mut reader1 = SeqReader::open(in1_path, cfg.trd)?;
    let mut reader2 = match cfg.in2.as_deref() {
        Some(p2) => Some(SeqReader::open(p2, cfg.trd)?),
        None => None,
    };

    let interleaved_in = if reader2.is_some() {
        false
    } else if let Some(v) = cfg.interleaved {
        v
    } else {
        cfg.out2.is_some() || cfg.outm2.is_some()
    };

    let fmt1 = reader1.detect_format()?;
    if let Some(ref mut r2) = reader2 {
        let _ = r2.detect_format()?;
    }
    let default_fmt = fmt1.unwrap_or(SeqFormat::Fastq);
    let fastq_fast_path = default_fmt == SeqFormat::Fastq
        && reader2
            .as_ref()
            .and_then(|r| r.format)
            .map(|f| f == SeqFormat::Fastq)
            .unwrap_or(true);

    let in1_label = in1_path.to_string();
    let in2_label = cfg.in2.clone().unwrap_or_default();

    // Read first chunk synchronously to detect qin_offset and catch immediate format/gzip errors
    let (first_payload, first_pairs, qin_detected) = if fastq_fast_path {
        let req1 = if interleaved_in {
            CHUNK_RECORDS * 2
        } else {
            CHUNK_RECORDS
        };
        let c1 = reader1.read_raw_fastq_chunk_into(
            req1,
            Vec::with_capacity((req1 * 340).min(2 * 1024 * 1024)),
        )?;
        let c2 = if let Some(ref mut r2) = reader2 {
            let x = r2.read_raw_fastq_chunk_into(
                CHUNK_RECORDS,
                Vec::with_capacity((CHUNK_RECORDS * 340).min(2 * 1024 * 1024)),
            )?;
            if x.count != c1.count {
                return Err(format!(
                    "Paired input files have mismatched read counts ({} vs {})",
                    c1.count, x.count
                ));
            }
            Some(x)
        } else {
            None
        };
        let mut probe_spans = Vec::with_capacity(c1.count.min(256));
        parse_fastq_chunk_spans(&c1.buf, cfg.trd, &in1_label, &mut probe_spans)?;
        let qoff = detect_qual_offset_raw(&c1.buf, &probe_spans);
        let pairs = if interleaved_in {
            if c1.count % 2 != 0 {
                return Err("Interleaved input has an odd number of reads".to_string());
            }
            c1.count / 2
        } else {
            c1.count
        };
        (
            InputPayload::FastqRaw {
                buf1: c1.buf,
                buf2: c2.map(|x| x.buf),
                interleaved: interleaved_in,
                max_pairs: pairs,
            },
            pairs,
            qoff,
        )
    } else {
        let req1 = if interleaved_in {
            CHUNK_RECORDS * 2
        } else {
            CHUNK_RECORDS
        };
        let raw1 = reader1.read_chunk(req1)?;
        let raw2 = if let Some(ref mut r2) = reader2 {
            let c2 = r2.read_chunk(CHUNK_RECORDS)?;
            if c2.len() != raw1.len() {
                return Err(format!(
                    "Paired input files have mismatched read counts ({} vs {})",
                    raw1.len(),
                    c2.len()
                ));
            }
            Some(c2)
        } else {
            None
        };
        let (r1, r2) = if interleaved_in {
            if raw1.len() % 2 != 0 {
                return Err("Interleaved input has an odd number of reads".to_string());
            }
            let mut a = Vec::with_capacity(raw1.len() / 2);
            let mut b = Vec::with_capacity(raw1.len() / 2);
            let mut it = raw1.into_iter();
            while let Some(x) = it.next() {
                a.push(x);
                b.push(it.next().unwrap());
            }
            (a, Some(b))
        } else {
            (raw1, raw2)
        };
        let qoff = detect_qual_offset(&r1);
        let pairs = r1.len();
        (InputPayload::Records { r1, r2 }, pairs, qoff)
    };

    let qin_offset = match cfg.qin {
        QualOffset::Phred33 => 33,
        QualOffset::Phred64 => 64,
        QualOffset::Auto => qin_detected,
    };
    let qout_offset = match cfg.qout {
        QualOffset::Phred33 => 33,
        QualOffset::Phred64 => 64,
        QualOffset::Auto => 33,
    };

    let is_paired = reader2.is_some() || interleaved_in;

    let mut out1_stream = match cfg.out1.as_deref() {
        Some(p) => Some(OutStream::open(p, cfg.overwrite, cfg.ziplevel)?),
        None => None,
    };
    let mut out2_stream = match cfg.out2.as_deref() {
        Some(p) => Some(OutStream::open(p, cfg.overwrite, cfg.ziplevel)?),
        None => None,
    };
    let mut outm1_stream = match cfg.outm1.as_deref() {
        Some(p) => Some(OutStream::open(p, cfg.overwrite, cfg.ziplevel)?),
        None => None,
    };
    let mut outm2_stream = match cfg.outm2.as_deref() {
        Some(p) => Some(OutStream::open(p, cfg.overwrite, cfg.ziplevel)?),
        None => None,
    };
    let mut outs_stream = match cfg.outs.as_deref() {
        Some(p) => Some(OutStream::open(p, cfg.overwrite, cfg.ziplevel)?),
        None => None,
    };

    let spec = OutputSpec {
        has_out1: out1_stream.is_some(),
        out1_gz: cfg.out1.as_deref().map(is_gz_path).unwrap_or(false),
        out1_fasta: cfg
            .out1
            .as_deref()
            .map(|p| is_fasta_path(p, default_fmt))
            .unwrap_or(false),
        has_out2: out2_stream.is_some(),
        out2_gz: cfg.out2.as_deref().map(is_gz_path).unwrap_or(false),
        out2_fasta: cfg
            .out2
            .as_deref()
            .map(|p| is_fasta_path(p, default_fmt))
            .unwrap_or(false),
        has_outm1: outm1_stream.is_some(),
        outm1_gz: cfg.outm1.as_deref().map(is_gz_path).unwrap_or(false),
        outm1_fasta: cfg
            .outm1
            .as_deref()
            .map(|p| is_fasta_path(p, default_fmt))
            .unwrap_or(false),
        has_outm2: outm2_stream.is_some(),
        outm2_gz: cfg.outm2.as_deref().map(is_gz_path).unwrap_or(false),
        outm2_fasta: cfg
            .outm2
            .as_deref()
            .map(|p| is_fasta_path(p, default_fmt))
            .unwrap_or(false),
        has_outs: outs_stream.is_some(),
        outs_gz: cfg.outs.as_deref().map(is_gz_path).unwrap_or(false),
        outs_fasta: cfg
            .outs
            .as_deref()
            .map(|p| is_fasta_path(p, default_fmt))
            .unwrap_or(false),
        paired_interleaved_out1: is_paired && cfg.out1.is_some() && cfg.out2.is_none(),
        paired_interleaved_outm1: is_paired && cfg.outm1.is_some() && cfg.outm2.is_none(),
    };

    let tables = Arc::new(QualityTables::new());
    let num_scaffolds = table.scaffold_names.len();
    let threads = cfg.threads.max(1);

    // Helper to clamp payload to max_reads
    let clamp_payload = |payload: &mut InputPayload, limit: usize| {
        match payload {
            InputPayload::FastqRaw { max_pairs, .. } => {
                if *max_pairs > limit {
                    *max_pairs = limit;
                }
            }
            InputPayload::Records { r1, r2 } => {
                if r1.len() > limit {
                    r1.truncate(limit);
                    if let Some(ref mut v2) = r2 {
                        v2.truncate(limit);
                    }
                }
            }
        }
    };

    // Single-threaded fast path
    if threads == 1 {
        let mut ctx = WorkerCtx::new(cfg, &table, &tables, qin_offset, qout_offset);
        let mut stats = RunStats::new(num_scaffolds);
        let mut b_out1 = Vec::with_capacity(CHUNK_RECORDS * 320);
        let mut b_out2 = Vec::with_capacity(CHUNK_RECORDS * 320);
        let mut b_outm1 = Vec::new();
        let mut b_outm2 = Vec::new();
        let mut b_outs = Vec::new();
        let mut gz_comp = if spec.out1_gz
            || spec.out2_gz
            || spec.outm1_gz
            || spec.outm2_gz
            || spec.outs_gz
        {
            Some(GzMemberCompressor::new(cfg.ziplevel))
        } else {
            None
        };
        let mut gz_buf = Vec::new();

        let mut cur_payload = first_payload;
        let mut cur_pairs = first_pairs;
        let mut pairs_read: i64 = 0;

        loop {
            if cur_pairs == 0 {
                break;
            }
            if cfg.max_reads >= 0 {
                let remaining = (cfg.max_reads - pairs_read).max(0) as usize;
                if remaining == 0 {
                    break;
                }
                if cur_pairs > remaining {
                    clamp_payload(&mut cur_payload, remaining);
                    cur_pairs = remaining;
                }
            }
            pairs_read += cur_pairs as i64;

            b_out1.clear();
            b_out2.clear();
            b_outm1.clear();
            b_outm2.clear();
            b_outs.clear();

            let (recycled_b1, recycled_b2) = ctx.process_payload(
                cur_payload,
                &in1_label,
                &in2_label,
                &mut stats,
                &spec,
                &mut b_out1,
                &mut b_out2,
                &mut b_outm1,
                &mut b_outm2,
                &mut b_outs,
            )?;

            if let Some(ref mut s) = out1_stream {
                if spec.out1_gz {
                    gz_comp.as_mut().unwrap().compress_into(&b_out1, &mut gz_buf)?;
                    s.write_chunk(&gz_buf)?;
                } else {
                    s.write_chunk(&b_out1)?;
                }
            }
            if let Some(ref mut s) = out2_stream {
                if spec.out2_gz {
                    gz_comp.as_mut().unwrap().compress_into(&b_out2, &mut gz_buf)?;
                    s.write_chunk(&gz_buf)?;
                } else {
                    s.write_chunk(&b_out2)?;
                }
            }
            if let Some(ref mut s) = outm1_stream {
                if spec.outm1_gz {
                    gz_comp.as_mut().unwrap().compress_into(&b_outm1, &mut gz_buf)?;
                    s.write_chunk(&gz_buf)?;
                } else {
                    s.write_chunk(&b_outm1)?;
                }
            }
            if let Some(ref mut s) = outm2_stream {
                if spec.outm2_gz {
                    gz_comp.as_mut().unwrap().compress_into(&b_outm2, &mut gz_buf)?;
                    s.write_chunk(&gz_buf)?;
                } else {
                    s.write_chunk(&b_outm2)?;
                }
            }
            if let Some(ref mut s) = outs_stream {
                if spec.outs_gz {
                    gz_comp.as_mut().unwrap().compress_into(&b_outs, &mut gz_buf)?;
                    s.write_chunk(&gz_buf)?;
                } else {
                    s.write_chunk(&b_outs)?;
                }
            }

            if cfg.max_reads >= 0 && pairs_read >= cfg.max_reads {
                break;
            }

            if fastq_fast_path {
                let req1 = if interleaved_in {
                    CHUNK_RECORDS * 2
                } else {
                    CHUNK_RECORDS
                };
                let c1 = reader1.read_raw_fastq_chunk_into(
                    req1,
                    recycled_b1.unwrap_or_else(|| Vec::with_capacity((req1 * 340).min(2 * 1024 * 1024))),
                )?;
                let c2 = if let Some(ref mut r2) = reader2 {
                    let x = r2.read_raw_fastq_chunk_into(
                        CHUNK_RECORDS,
                        recycled_b2.unwrap_or_else(|| Vec::with_capacity((CHUNK_RECORDS * 340).min(2 * 1024 * 1024))),
                    )?;
                    if x.count != c1.count {
                        return Err(format!(
                            "Paired input files have mismatched read counts ({} vs {})",
                            c1.count, x.count
                        ));
                    }
                    Some(x)
                } else {
                    None
                };
                cur_pairs = if interleaved_in {
                    if c1.count % 2 != 0 {
                        return Err("Interleaved input has an odd number of reads".to_string());
                    }
                    c1.count / 2
                } else {
                    c1.count
                };
                cur_payload = InputPayload::FastqRaw {
                    buf1: c1.buf,
                    buf2: c2.map(|x| x.buf),
                    interleaved: interleaved_in,
                    max_pairs: cur_pairs,
                };
            } else {
                let req1 = if interleaved_in {
                    CHUNK_RECORDS * 2
                } else {
                    CHUNK_RECORDS
                };
                let raw1 = reader1.read_chunk(req1)?;
                let raw2 = if let Some(ref mut r2) = reader2 {
                    let c2 = r2.read_chunk(CHUNK_RECORDS)?;
                    if c2.len() != raw1.len() {
                        return Err(format!(
                            "Paired input files have mismatched read counts ({} vs {})",
                            raw1.len(),
                            c2.len()
                        ));
                    }
                    Some(c2)
                } else {
                    None
                };
                let (r1, r2) = if interleaved_in {
                    if raw1.len() % 2 != 0 {
                        return Err("Interleaved input has an odd number of reads".to_string());
                    }
                    let mut a = Vec::with_capacity(raw1.len() / 2);
                    let mut b = Vec::with_capacity(raw1.len() / 2);
                    let mut it = raw1.into_iter();
                    while let Some(x) = it.next() {
                        a.push(x);
                        b.push(it.next().unwrap());
                    }
                    (a, Some(b))
                } else {
                    (raw1, raw2)
                };
                cur_pairs = r1.len();
                cur_payload = InputPayload::Records { r1, r2 };
            }
        }

        if let Some(s) = out1_stream {
            s.finish()?;
        }
        if let Some(s) = out2_stream {
            s.finish()?;
        }
        if let Some(s) = outm1_stream {
            s.finish()?;
        }
        if let Some(s) = outm2_stream {
            s.finish()?;
        }
        if let Some(s) = outs_stream {
            s.finish()?;
        }
        return Ok(stats);
    }

    // Multi-threaded deadlock-free pipeline with parallel PE reader, buffer recycling (zero steady-state mmap/munmap), ordered writer
    let in_q = Arc::new(BoundedQueue::<InputChunk>::new(threads + 4));
    let out_q = Arc::new(BoundedQueue::<OutputChunk>::new(threads + 4));
    let buf_pool = Arc::new(BoundedQueue::<Vec<u8>>::new(threads * 3 + 6));
    let r2_q: Option<Arc<BoundedQueue<Result<RawFastqChunk, String>>>> =
        if fastq_fast_path && reader2.is_some() {
            Some(Arc::new(BoundedQueue::new(6)))
        } else {
            None
        };
    let abort = Arc::new(AtomicBool::new(false));
    let first_err: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));

    let record_error = |msg: String,
                        err_slot: &Arc<Mutex<Option<String>>>,
                        abort_flag: &Arc<AtomicBool>,
                        iq: &Arc<BoundedQueue<InputChunk>>,
                        oq: &Arc<BoundedQueue<OutputChunk>>,
                        r2q: &Option<Arc<BoundedQueue<Result<RawFastqChunk, String>>>>| {
        let mut g = err_slot.lock().unwrap();
        if g.is_none() {
            *g = Some(msg);
        }
        drop(g);
        abort_flag.store(true, Ordering::Release);
        iq.close();
        oq.close();
        if let Some(ref q) = r2q {
            q.close();
        }
    };

    // Optional parallel reader2 thread for paired-end FASTQ (2x faster .fq.gz decompression!)
    let r2_handle = if let (Some(q), Some(mut r2)) = (r2_q.clone(), reader2.take()) {
        let abort_r2 = Arc::clone(&abort);
        let pool_r2 = Arc::clone(&buf_pool);
        Some(thread::spawn(move || {
            while !abort_r2.load(Ordering::Acquire) {
                let buf = pool_r2
                    .try_pop()
                    .unwrap_or_else(|| Vec::with_capacity((CHUNK_RECORDS * 340).min(2 * 1024 * 1024)));
                match r2.read_raw_fastq_chunk_into(CHUNK_RECORDS, buf) {
                    Ok(chunk) => {
                        let empty = chunk.count == 0;
                        if q.push(Ok(chunk)).is_err() || empty {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = q.push(Err(e));
                        break;
                    }
                }
            }
            q.close();
        }))
    } else {
        None
    };

    // Writer thread
    let writer_handle = {
        let out_q = Arc::clone(&out_q);
        let in_q = Arc::clone(&in_q);
        let buf_pool = Arc::clone(&buf_pool);
        let r2_q = r2_q.clone();
        let abort = Arc::clone(&abort);
        let first_err = Arc::clone(&first_err);
        thread::spawn(move || {
            let mut pending: BTreeMap<u64, OutputChunk> = BTreeMap::new();
            let mut next_id = 0u64;

            while let Some(chunk) = out_q.pop() {
                if abort.load(Ordering::Acquire) {
                    break;
                }
                pending.insert(chunk.id, chunk);
                while let Some(mut ready) = pending.remove(&next_id) {
                    let mut write_res: Result<(), String> = Ok(());
                    if let Some(ref mut s) = out1_stream {
                        write_res = write_res.and_then(|_| s.write_chunk(&ready.out1));
                    }
                    if let Some(ref mut s) = out2_stream {
                        write_res = write_res.and_then(|_| s.write_chunk(&ready.out2));
                    }
                    if let Some(ref mut s) = outm1_stream {
                        write_res = write_res.and_then(|_| s.write_chunk(&ready.outm1));
                    }
                    if let Some(ref mut s) = outm2_stream {
                        write_res = write_res.and_then(|_| s.write_chunk(&ready.outm2));
                    }
                    if let Some(ref mut s) = outs_stream {
                        write_res = write_res.and_then(|_| s.write_chunk(&ready.outs));
                    }
                    if ready.out1.capacity() >= 128 * 1024 {
                        ready.out1.clear();
                        buf_pool.try_push(ready.out1);
                    }
                    if ready.out2.capacity() >= 128 * 1024 {
                        ready.out2.clear();
                        buf_pool.try_push(ready.out2);
                    }
                    if let Err(e) = write_res {
                        record_error(e, &first_err, &abort, &in_q, &out_q, &r2_q);
                        return;
                    }
                    next_id += 1;
                }
            }

            if !abort.load(Ordering::Acquire) {
                let mut fin_res: Result<(), String> = Ok(());
                if let Some(s) = out1_stream {
                    fin_res = fin_res.and_then(|_| s.finish());
                }
                if let Some(s) = out2_stream {
                    fin_res = fin_res.and_then(|_| s.finish());
                }
                if let Some(s) = outm1_stream {
                    fin_res = fin_res.and_then(|_| s.finish());
                }
                if let Some(s) = outm2_stream {
                    fin_res = fin_res.and_then(|_| s.finish());
                }
                if let Some(s) = outs_stream {
                    fin_res = fin_res.and_then(|_| s.finish());
                }
                if let Err(e) = fin_res {
                    record_error(e, &first_err, &abort, &in_q, &out_q, &r2_q);
                }
            }
        })
    };

    // Worker threads
    let cfg_arc = Arc::new(cfg.clone());
    let in1_lbl_arc = Arc::new(in1_label);
    let in2_lbl_arc = Arc::new(in2_label);
    let mut worker_handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let in_q = Arc::clone(&in_q);
        let out_q = Arc::clone(&out_q);
        let buf_pool = Arc::clone(&buf_pool);
        let r2_q = r2_q.clone();
        let abort = Arc::clone(&abort);
        let first_err = Arc::clone(&first_err);
        let cfg_w = Arc::clone(&cfg_arc);
        let table_w = Arc::clone(&table);
        let tables_w = Arc::clone(&tables);
        let l1 = Arc::clone(&in1_lbl_arc);
        let l2 = Arc::clone(&in2_lbl_arc);

        let h = thread::spawn(move || {
            let mut ctx = WorkerCtx::new(&cfg_w, &table_w, &tables_w, qin_offset, qout_offset);
            let mut local_stats = RunStats::new(num_scaffolds);
            let mut b_out1 = Vec::new();
            let mut b_out2 = Vec::new();
            let mut b_outm1 = Vec::new();
            let mut b_outm2 = Vec::new();
            let mut b_outs = Vec::new();
            let mut gz_comp = if spec.out1_gz
                || spec.out2_gz
                || spec.outm1_gz
                || spec.outm2_gz
                || spec.outs_gz
            {
                Some(GzMemberCompressor::new(cfg_w.ziplevel))
            } else {
                None
            };

            while let Some(chunk) = in_q.pop() {
                if abort.load(Ordering::Acquire) {
                    break;
                }
                if spec.has_out1 && b_out1.capacity() == 0 {
                    b_out1 = buf_pool
                        .try_pop()
                        .unwrap_or_else(|| Vec::with_capacity(CHUNK_RECORDS * 340));
                }
                if spec.has_out2 && b_out2.capacity() == 0 {
                    b_out2 = buf_pool
                        .try_pop()
                        .unwrap_or_else(|| Vec::with_capacity(CHUNK_RECORDS * 340));
                }
                b_out1.clear();
                b_out2.clear();
                b_outm1.clear();
                b_outm2.clear();
                b_outs.clear();

                let (rec1, rec2) = match ctx.process_payload(
                    chunk.payload,
                    &l1,
                    &l2,
                    &mut local_stats,
                    &spec,
                    &mut b_out1,
                    &mut b_out2,
                    &mut b_outm1,
                    &mut b_outm2,
                    &mut b_outs,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        record_error(e, &first_err, &abort, &in_q, &out_q, &r2_q);
                        break;
                    }
                };
                if let Some(mut b) = rec1 {
                    if b.capacity() >= 128 * 1024 {
                        b.clear();
                        buf_pool.try_push(b);
                    }
                }
                if let Some(mut b) = rec2 {
                    if b.capacity() >= 128 * 1024 {
                        b.clear();
                        buf_pool.try_push(b);
                    }
                }

                let oc_res = (|| -> Result<OutputChunk, String> {
                    Ok(OutputChunk {
                        id: chunk.id,
                        out1: if spec.out1_gz {
                            compress_member_with(gz_comp.as_mut().unwrap(), &b_out1)?
                        } else {
                            std::mem::take(&mut b_out1)
                        },
                        out2: if spec.out2_gz {
                            compress_member_with(gz_comp.as_mut().unwrap(), &b_out2)?
                        } else {
                            std::mem::take(&mut b_out2)
                        },
                        outm1: if spec.outm1_gz {
                            compress_member_with(gz_comp.as_mut().unwrap(), &b_outm1)?
                        } else {
                            std::mem::take(&mut b_outm1)
                        },
                        outm2: if spec.outm2_gz {
                            compress_member_with(gz_comp.as_mut().unwrap(), &b_outm2)?
                        } else {
                            std::mem::take(&mut b_outm2)
                        },
                        outs: if spec.outs_gz {
                            compress_member_with(gz_comp.as_mut().unwrap(), &b_outs)?
                        } else {
                            std::mem::take(&mut b_outs)
                        },
                    })
                })();

                match oc_res {
                    Ok(oc) => {
                        if out_q.push(oc).is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        record_error(e, &first_err, &abort, &in_q, &out_q, &r2_q);
                        break;
                    }
                }
            }
            local_stats
        });
        worker_handles.push(h);
    }

    // Reader loop on main thread
    let mut chunk_id = 0u64;
    let mut pairs_read: i64 = 0;
    let mut cur_payload = first_payload;
    let mut cur_pairs = first_pairs;

    loop {
        if abort.load(Ordering::Acquire) || cur_pairs == 0 {
            break;
        }
        if cfg.max_reads >= 0 {
            let remaining = (cfg.max_reads - pairs_read).max(0) as usize;
            if remaining == 0 {
                break;
            }
            if cur_pairs > remaining {
                clamp_payload(&mut cur_payload, remaining);
                cur_pairs = remaining;
            }
        }
        pairs_read += cur_pairs as i64;

        let ic = InputChunk {
            id: chunk_id,
            payload: cur_payload,
        };
        chunk_id += 1;
        if in_q.push(ic).is_err() {
            break;
        }

        if cfg.max_reads >= 0 && pairs_read >= cfg.max_reads {
            break;
        }

        if fastq_fast_path {
            let req1 = if interleaved_in {
                CHUNK_RECORDS * 2
            } else {
                CHUNK_RECORDS
            };
            let c1 = match reader1.read_raw_fastq_chunk_into(
                req1,
                buf_pool
                    .try_pop()
                    .unwrap_or_else(|| Vec::with_capacity((req1 * 340).min(2 * 1024 * 1024))),
            ) {
                Ok(v) => v,
                Err(e) => {
                    record_error(e, &first_err, &abort, &in_q, &out_q, &r2_q);
                    break;
                }
            };
            let c2 = if let Some(ref q2) = r2_q {
                match q2.pop() {
                    Some(Ok(x)) => {
                        if x.count != c1.count {
                            record_error(
                                format!(
                                    "Paired input files have mismatched read counts ({} vs {})",
                                    c1.count, x.count
                                ),
                                &first_err,
                                &abort,
                                &in_q,
                                &out_q,
                                &r2_q,
                            );
                            break;
                        }
                        Some(x)
                    }
                    Some(Err(e)) => {
                        record_error(e, &first_err, &abort, &in_q, &out_q, &r2_q);
                        break;
                    }
                    None => {
                        if c1.count != 0 {
                            record_error(
                                format!(
                                    "Paired input files have mismatched read counts ({} vs 0)",
                                    c1.count
                                ),
                                &first_err,
                                &abort,
                                &in_q,
                                &out_q,
                                &r2_q,
                            );
                        }
                        break;
                    }
                }
            } else {
                None
            };
            cur_pairs = if interleaved_in {
                if c1.count % 2 != 0 {
                    record_error(
                        "Interleaved input has an odd number of reads".to_string(),
                        &first_err,
                        &abort,
                        &in_q,
                        &out_q,
                        &r2_q,
                    );
                    break;
                }
                c1.count / 2
            } else {
                c1.count
            };
            cur_payload = InputPayload::FastqRaw {
                buf1: c1.buf,
                buf2: c2.map(|x| x.buf),
                interleaved: interleaved_in,
                max_pairs: cur_pairs,
            };
        } else {
            let req1 = if interleaved_in {
                CHUNK_RECORDS * 2
            } else {
                CHUNK_RECORDS
            };
            let raw1 = match reader1.read_chunk(req1) {
                Ok(v) => v,
                Err(e) => {
                    record_error(e, &first_err, &abort, &in_q, &out_q, &r2_q);
                    break;
                }
            };
            let raw2 = if let Some(ref mut r2) = reader2 {
                match r2.read_chunk(CHUNK_RECORDS) {
                    Ok(c2) => {
                        if c2.len() != raw1.len() {
                            record_error(
                                format!(
                                    "Paired input files have mismatched read counts ({} vs {})",
                                    raw1.len(),
                                    c2.len()
                                ),
                                &first_err,
                                &abort,
                                &in_q,
                                &out_q,
                                &r2_q,
                            );
                            break;
                        }
                        Some(c2)
                    }
                    Err(e) => {
                        record_error(e, &first_err, &abort, &in_q, &out_q, &r2_q);
                        break;
                    }
                }
            } else {
                None
            };
            let (r1, r2) = if interleaved_in {
                if raw1.len() % 2 != 0 {
                    record_error(
                        "Interleaved input has an odd number of reads".to_string(),
                        &first_err,
                        &abort,
                        &in_q,
                        &out_q,
                        &r2_q,
                    );
                    break;
                }
                let mut a = Vec::with_capacity(raw1.len() / 2);
                let mut b = Vec::with_capacity(raw1.len() / 2);
                let mut it = raw1.into_iter();
                while let Some(x) = it.next() {
                    a.push(x);
                    b.push(it.next().unwrap());
                }
                (a, Some(b))
            } else {
                (raw1, raw2)
            };
            cur_pairs = r1.len();
            cur_payload = InputPayload::Records { r1, r2 };
        }
    }

    // Unconditionally close queues so all threads terminate cleanly
    in_q.close();
    if let Some(ref q) = r2_q {
        q.close();
    }
    if let Some(h) = r2_handle {
        let _ = h.join();
    }

    let mut total_stats = RunStats::new(num_scaffolds);
    for h in worker_handles {
        match h.join() {
            Ok(st) => total_stats.merge(&st),
            Err(_) => {
                record_error(
                    "Worker thread panicked".to_string(),
                    &first_err,
                    &abort,
                    &in_q,
                    &out_q,
                    &r2_q,
                );
            }
        }
    }

    out_q.close();
    if writer_handle.join().is_err() {
        record_error(
            "Writer thread panicked".to_string(),
            &first_err,
            &abort,
            &in_q,
            &out_q,
            &r2_q,
        );
    }

    if let Some(err) = first_err.lock().unwrap().take() {
        return Err(err);
    }

    Ok(total_stats)
}
