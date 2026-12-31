//! Core BLASTDB v4 writer (`makeblastdb`) and v4/v5 reader (`blastdbcmd`).

use crate::asn1::{self, Defline};
use crate::gpu::CudaBackend;
use crate::gzip;
use crate::isam::{self, NumericIsamReader, StringIsamReader};
use crate::mmap::MmapFile;
use crate::simd;
use std::collections::HashMap;
use std::env;
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DbType {
    Prot,
    Nucl,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceMode {
    Cpu,
    Gpu,
    Auto,
}

#[derive(Debug, Clone)]
pub struct MakeBlastDbOpts {
    pub input: String,
    pub input_type: String,
    pub dbtype: DbType,
    pub out: String,
    pub title: Option<String>,
    pub parse_seqids: bool,
    pub hash_index: bool,
    pub blastdb_version: u32,
    pub max_file_sz: String,
    pub taxid: i32,
    pub logfile: Option<String>,
    pub threads: usize,
    pub device: DeviceMode,
    pub simd_mode: i32,
    pub date_override: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strand {
    Plus,
    Minus,
}

#[derive(Debug, Clone)]
pub struct BlastDbCmdOpts {
    pub db: String,
    pub dbtype: Option<DbType>, // None = guess
    pub info: bool,
    pub entry: Option<String>,
    pub entry_batch: Option<String>,
    pub range: Option<(usize, usize)>, // 1-based inclusive (start, stop; stop=0 means to end)
    pub strand: Strand,
    pub outfmt: String,
    pub line_length: usize,
    pub long_seqids: bool,
    pub ctrl_a: bool,
    pub out: Option<String>,
    pub threads: usize,
    pub device: DeviceMode,
    pub simd_mode: i32,
}

/* ==================== DATE & FORMATTING HELPERS ==================== */

fn format_blast_date(unix_secs: i64) -> String {
    // Civil date from Unix timestamp (Howard Hinnant's algorithm, pure std)
    let days = unix_secs.div_euclid(86400);
    let secs_of_day = unix_secs.rem_euclid(86400);
    let hour24 = (secs_of_day / 3600) as u32;
    let minute = ((secs_of_day % 3600) / 60) as u32;

    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u32;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };

    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let mon = MONTHS[(m as usize).saturating_sub(1).min(11)];
    let (hour12, ampm) = if hour24 == 0 {
        (12, "AM")
    } else if hour24 < 12 {
        (hour24, "AM")
    } else if hour24 == 12 {
        (12, "PM")
    } else {
        (hour24 - 12, "PM")
    };
    format!("{mon} {d:2}, {year} {hour12:2}:{minute:02} {ampm}")
}

fn resolve_blast_date(override_date: &Option<String>) -> String {
    if let Some(s) = override_date {
        return s.clone();
    }
    if let Ok(v) = env::var("SOURCE_DATE_EPOCH") {
        if let Ok(ts) = v.trim().parse::<i64>() {
            return format_blast_date(ts);
        }
    }
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    format_blast_date(now)
}

fn format_commas(n: u64) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    let len = bytes.len();
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (len - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

fn resolve_gpu(device: DeviceMode) -> Result<Option<CudaBackend>, String> {
    match device {
        DeviceMode::Cpu => Ok(None),
        DeviceMode::Gpu => CudaBackend::try_load()
            .map(Some)
            .map_err(|e| format!("--device gpu requested but CUDA backend unavailable: {e}")),
        DeviceMode::Auto => Ok(CudaBackend::try_load().ok()),
    }
}

/* ==================== FASTA INPUT & FRAMING ==================== */

enum InputData {
    Mapped(MmapFile),
    Owned(Vec<u8>),
}

impl InputData {
    fn as_slice(&self) -> &[u8] {
        match self {
            InputData::Mapped(m) => m.as_slice(),
            InputData::Owned(v) => v.as_slice(),
        }
    }
}

fn load_input_fasta(path: &str) -> Result<InputData, String> {
    if path == "-" {
        let mut buf = Vec::new();
        io::stdin()
            .read_to_end(&mut buf)
            .map_err(|e| format!("failed to read stdin: {e}"))?;
        if gzip::is_gzip(&buf) {
            let dec = gzip::decompress_gzip(&buf)
                .map_err(|e| format!("failed to decompress gzip stdin: {e}"))?;
            return Ok(InputData::Owned(dec));
        }
        return Ok(InputData::Owned(buf));
    }
    let mm = MmapFile::open(path).map_err(|e| format!("cannot open input '{path}': {e}"))?;
    if gzip::is_gzip(mm.as_slice()) {
        let dec = gzip::decompress_gzip(mm.as_slice())
            .map_err(|e| format!("failed to decompress gzip file '{path}': {e}"))?;
        return Ok(InputData::Owned(dec));
    }
    Ok(InputData::Mapped(mm))
}

#[derive(Debug, Clone, Copy)]
struct FastaSpan {
    hdr_start: u64, // points after '>'
    hdr_end: u64,   // points at '\n' (or end of file)
    seq_start: u64, // points after '\n'
    seq_end: u64,   // points at next '>' or end of file
}

fn parse_fasta_spans(data: &[u8], threads: usize, simd_mode: i32) -> Result<Vec<FastaSpan>, String> {
    if data.is_empty() {
        return Err("empty FASTA input".into());
    }
    let t = threads.clamp(1, 32);
    let starts: Vec<u64> = if t == 1 || data.len() < (1 << 20) {
        simd::scan_fasta_starts(data, true, 0, simd_mode)
    } else {
        let chunk_sz = data.len().div_ceil(t);
        let mut parts: Vec<Vec<u64>> = vec![Vec::new(); t];
        std::thread::scope(|s| {
            for (tid, out) in parts.iter_mut().enumerate() {
                let a = tid * chunk_sz;
                if a >= data.len() {
                    continue;
                }
                let b = ((tid + 1) * chunk_sz).min(data.len());
                // Overlap 1 byte into next chunk so '\n' at b-1 followed by '>' at b is detected once!
                let slice_end = (b + 1).min(data.len());
                let check_zero = tid == 0;
                s.spawn(move || {
                    *out = simd::scan_fasta_starts(&data[a..slice_end], check_zero, a as u64, simd_mode);
                });
            }
        });
        let total: usize = parts.iter().map(|v| v.len()).sum();
        let mut all = Vec::with_capacity(total);
        for p in parts {
            all.extend_from_slice(&p);
        }
        all
    };

    if starts.is_empty() {
        return Err("no FASTA records found (missing '>' header)".into());
    }
    // Verify no non-whitespace garbage precedes the first '>'
    let first = starts[0] as usize;
    if data[..first].iter().any(|&b| b > b' ') {
        return Err("malformed FASTA: non-whitespace text before first '>' header".into());
    }

    let n = starts.len();
    let mut spans = Vec::with_capacity(n);
    for i in 0..n {
        let rec_start = starts[i] as usize;
        let rec_end = if i + 1 < n { starts[i + 1] as usize } else { data.len() };
        let hdr_start = rec_start + 1;
        let nl_rel = data[hdr_start..rec_end].iter().position(|&b| b == b'\n');
        let (hdr_end, seq_start) = match nl_rel {
            Some(off) => (hdr_start + off, hdr_start + off + 1),
            None => (rec_end, rec_end),
        };
        spans.push(FastaSpan {
            hdr_start: hdr_start as u64,
            hdr_end: hdr_end as u64,
            seq_start: seq_start as u64,
            seq_end: rec_end as u64,
        });
    }
    Ok(spans)
}

/* ==================== AMBIGUITY TABLE BUILDER & PACKER ==================== */

/// Encode BLAST4 ambiguity table for a single nucleotide sequence from its NCBI4NA bytes.
/// Also fills `packed_2na` if `write_2na` is true.
fn build_amb_table_from_4na(na4: &[u8], out_amb: &mut Vec<u8>) {
    let seq_len = na4.len();
    let mut runs: Vec<(u8, u32, u32)> = Vec::new();
    let mut i = 0usize;
    while i < seq_len {
        let c = na4[i];
        if c != 1 && c != 2 && c != 4 && c != 8 {
            let start = i as u32;
            i += 1;
            while i < seq_len && na4[i] == c {
                i += 1;
            }
            let rlen = (i as u32) - start;
            runs.push((c, start, rlen));
        } else {
            i += 1;
        }
    }
    if runs.is_empty() {
        // Match stock BLAST4 quirk for ultra-short sequences (len <= 2)
        if seq_len > 0 && seq_len <= 2 {
            out_amb.extend_from_slice(&0u32.to_be_bytes());
        }
        return;
    }

    let need_extended = runs.iter().any(|&(_, pos, rlen)| rlen > 16 || pos > 0x00FF_FFFF);
    if !need_extended {
        out_amb.extend_from_slice(&(runs.len() as u32).to_be_bytes());
        for &(code4, pos, rlen) in &runs {
            let word: u32 = ((code4 as u32) << 28) | ((rlen - 1) << 24) | (pos & 0x00FF_FFFF);
            out_amb.extend_from_slice(&word.to_be_bytes());
        }
    } else {
        // Split any run longer than 4095 into 4095-base chunks (exact BLAST4 extended format)
        let mut chunks: Vec<(u8, u32, u32)> = Vec::with_capacity(runs.len());
        for &(code4, mut pos, mut rem) in &runs {
            while rem > 4095 {
                chunks.push((code4, pos, 4095));
                pos += 4095;
                rem -= 4095;
            }
            if rem > 0 {
                chunks.push((code4, pos, rem));
            }
        }
        let header: u32 = 0x8000_0000 | ((chunks.len() * 2) as u32);
        out_amb.extend_from_slice(&header.to_be_bytes());
        for &(code4, pos, rlen) in &chunks {
            let w0: u32 = ((code4 as u32) << 28) | ((rlen - 1) << 16);
            out_amb.extend_from_slice(&w0.to_be_bytes());
            out_amb.extend_from_slice(&pos.to_be_bytes());
        }
    }
}

fn pack_4na_to_2na_cpu(na4: &[u8], out_2na: &mut Vec<u8>) {
    let seq_len = na4.len();
    let seq_len32 = seq_len as u32;
    let full_bytes = seq_len >> 2;
    let rem = seq_len & 3;
    out_2na.reserve(full_bytes + 1);
    let mut p = 0usize;
    for _ in 0..full_bytes {
        let b0 = simd::na4_to_2na_det(na4[p], p as u32, seq_len32);
        let b1 = simd::na4_to_2na_det(na4[p + 1], (p + 1) as u32, seq_len32);
        let b2 = simd::na4_to_2na_det(na4[p + 2], (p + 2) as u32, seq_len32);
        let b3 = simd::na4_to_2na_det(na4[p + 3], (p + 3) as u32, seq_len32);
        out_2na.push((b0 << 6) | (b1 << 4) | (b2 << 2) | b3);
        p += 4;
    }
    let mut last = rem as u8;
    for r in 0..rem {
        let br = simd::na4_to_2na_det(na4[p + r], (p + r) as u32, seq_len32);
        last |= br << (6 - 2 * r);
    }
    out_2na.push(last);
}

/* ==================== MAKEBLASTDB ENGINE ==================== */

pub fn run_makeblastdb(opts: &MakeBlastDbOpts) -> Result<(), String> {
    let t0 = Instant::now();
    if opts.input_type != "fasta" {
        return Err(format!(
            "unsupported -input_type '{}' (supported: fasta)",
            opts.input_type
        ));
    }
    if opts.blastdb_version != 4 && opts.blastdb_version != 5 {
        return Err(format!(
            "invalid -blastdb_version {} (expected 4 or 5)",
            opts.blastdb_version
        ));
    }

    let gpu = resolve_gpu(opts.device)?;
    let input = load_input_fasta(&opts.input)?;
    let raw = input.as_slice();
    let spans = parse_fasta_spans(raw, opts.threads, opts.simd_mode)?;
    let nseq = spans.len();

    let title = opts
        .title
        .clone()
        .unwrap_or_else(|| opts.input.clone());
    let date_str = resolve_blast_date(&opts.date_override);
    let threads = opts.threads.clamp(1, 32);

    // Phase 1: Parallel BER ASN.1 defline encoding + ISAM key extraction + GI extraction
    struct HdrChunk {
        phr_bytes: Vec<u8>,
        rel_lens: Vec<u32>,
        str_arena: isam::StringIsamBuilder,
        gi_pairs: Vec<(u32, u32)>,
        oid_to_gi: Vec<i32>,
    }

    let h_chunks = threads.min(nseq.max(1));
    let h_step = nseq.div_ceil(h_chunks);
    let mut hdr_parts: Vec<HdrChunk> = (0..h_chunks)
        .map(|_| HdrChunk {
            phr_bytes: Vec::new(),
            rel_lens: Vec::new(),
            str_arena: isam::StringIsamBuilder::default(),
            gi_pairs: Vec::new(),
            oid_to_gi: Vec::new(),
        })
        .collect();

    std::thread::scope(|s| {
        for (cid, part) in hdr_parts.iter_mut().enumerate() {
            let a = cid * h_step;
            let b = ((cid + 1) * h_step).min(nseq);
            if a >= b {
                continue;
            }
            let spans_ref = &spans[a..b];
            let parse_seqids = opts.parse_seqids;
            let taxid = opts.taxid;
            s.spawn(move || {
                part.phr_bytes.reserve((b - a) * 96);
                part.rel_lens.reserve(b - a);
                if parse_seqids {
                    part.str_arena.key_data.reserve((b - a) * 24);
                    part.str_arena.refs.reserve((b - a) * 2);
                    part.oid_to_gi.reserve(b - a);
                }
                for (j, sp) in spans_ref.iter().enumerate() {
                    let oid = (a + j) as u32;
                    let hslice = &raw[sp.hdr_start as usize..sp.hdr_end as usize];
                    let start_len = part.phr_bytes.len();
                    if !parse_seqids {
                        asn1::encode_bl_ord_defline(hslice, oid, taxid, &mut part.phr_bytes);
                        part.rel_lens.push((part.phr_bytes.len() - start_len) as u32);
                        continue;
                    }
                    let deflines = asn1::build_deflines(hslice, oid, true, taxid);
                    asn1::encode_defline_set(&deflines, &mut part.phr_bytes);
                    part.rel_lens.push((part.phr_bytes.len() - start_len) as u32);

                    let mut first_gi: i32 = -1;
                    for dl in &deflines {
                        for id in &dl.seqids {
                            if let asn1::SeqId::Gi(g) = *id {
                                if g >= 0 && g <= i32::MAX as i64 {
                                    if first_gi < 0 {
                                        first_gi = g as i32;
                                    }
                                    part.gi_pairs.push((g as u32, oid));
                                }
                            } else {
                                id.push_isam_keys_into(&mut part.str_arena, oid);
                            }
                        }
                    }
                    part.oid_to_gi.push(first_gi);
                }
            });
        }
    });

    // Assemble hdr_offsets, .phr/.nhr file, and ISAM key lists
    let mut hdr_offsets: Vec<u32> = Vec::with_capacity(nseq + 1);
    let mut cur_hdr: u64 = 0;
    hdr_offsets.push(0);
    for p in &hdr_parts {
        for &rl in &p.rel_lens {
            cur_hdr += rl as u64;
            if cur_hdr > u32::MAX as u64 {
                return Err("header file (.phr/.nhr) exceeds 4 GiB BLASTDB v4 single-volume limit".into());
            }
            hdr_offsets.push(cur_hdr as u32);
        }
    }

    let (ext_idx, ext_hdr, ext_seq, ext_si, ext_sd, ext_hi, ext_hd, ext_ni, ext_nd, ext_og) =
        match opts.dbtype {
            DbType::Prot => ("pin", "phr", "psq", "psi", "psd", "phi", "phd", "pni", "pnd", "pog"),
            DbType::Nucl => ("nin", "nhr", "nsq", "nsi", "nsd", "nhi", "nhd", "nni", "nnd", "nog"),
        };

    let hdr_path = format!("{}.{ext_hdr}", opts.out);
    {
        let f = File::create(&hdr_path)
            .map_err(|e| format!("failed to create '{hdr_path}': {e}"))?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        for p in &hdr_parts {
            w.write_all(&p.phr_bytes)
                .map_err(|e| format!("failed writing '{hdr_path}': {e}"))?;
        }
        w.flush()
            .map_err(|e| format!("failed flushing '{hdr_path}': {e}"))?;
    }

    // Collect ISAM entries before dropping hdr_parts
    let mut all_str_arena = isam::StringIsamBuilder::default();
    let mut all_gi_pairs: Vec<(u32, u32)> = Vec::new();
    let mut all_oid_to_gi: Vec<i32> = Vec::new();
    if opts.parse_seqids {
        let tb: usize = hdr_parts.iter().map(|p| p.str_arena.key_data.len()).sum();
        let tk: usize = hdr_parts.iter().map(|p| p.str_arena.refs.len()).sum();
        let tg: usize = hdr_parts.iter().map(|p| p.gi_pairs.len()).sum();
        all_str_arena = isam::StringIsamBuilder::with_capacity(tb, tk);
        all_gi_pairs.reserve(tg);
        all_oid_to_gi.reserve(nseq);
        for p in &mut hdr_parts {
            all_str_arena.append(&mut p.str_arena);
            all_gi_pairs.append(&mut p.gi_pairs);
            all_oid_to_gi.append(&mut p.oid_to_gi);
        }
    }
    drop(hdr_parts);

    // Phase 2: Parallel Sequence Encoding (CPU SIMD or GPU CUDA) -> .psq or .nsq
    let seq_path = format!("{}.{ext_seq}", opts.out);
    let mut seq_offsets: Vec<u32> = Vec::with_capacity(nseq + 1);
    let mut amb_offsets: Vec<u32> = Vec::new();
    let mut total_len: u64 = 0;
    let mut max_len: u32 = 0;
    let mut seq_hashes: Vec<u32> = Vec::new();

    match opts.dbtype {
        DbType::Prot => {
            if let Some(ref cuda) = gpu {
                let starts: Vec<u64> = spans.iter().map(|sp| sp.seq_start).collect();
                let rlens: Vec<u32> = spans
                    .iter()
                    .map(|sp| (sp.seq_end - sp.seq_start) as u32)
                    .collect();
                let (psq, soffs, res_lens, hashes) =
                    cuda.encode_prot(raw, &starts, &rlens, opts.hash_index)?;
                for &l in &res_lens {
                    if l == 0 {
                        return Err("empty sequence encountered in FASTA".into());
                    }
                    total_len += l as u64;
                    if l > max_len {
                        max_len = l;
                    }
                }
                seq_offsets = soffs;
                seq_hashes = hashes;
                write_file_bytes(&seq_path, &psq)?;
            } else {
                struct ProtChunk {
                    bytes: Vec<u8>,
                    lens: Vec<u32>,
                    hashes: Vec<u32>,
                    err: Option<String>,
                }
                let nchunks = threads.min(nseq.max(1));
                let step = nseq.div_ceil(nchunks);
                let mut parts: Vec<ProtChunk> = (0..nchunks)
                    .map(|_| ProtChunk {
                        bytes: Vec::new(),
                        lens: Vec::new(),
                        hashes: Vec::new(),
                        err: None,
                    })
                    .collect();
                let simd_mode = opts.simd_mode;
                let want_hash = opts.hash_index;
                std::thread::scope(|s| {
                    for (cid, part) in parts.iter_mut().enumerate() {
                        let a = cid * step;
                        let b = ((cid + 1) * step).min(nseq);
                        if a >= b {
                            continue;
                        }
                        let sp_slice = &spans[a..b];
                        s.spawn(move || {
                            let est_raw = (sp_slice[sp_slice.len() - 1].seq_end
                                - sp_slice[0].seq_start) as usize;
                            part.bytes.reserve(est_raw + (b - a) + 64);
                            part.lens.reserve(b - a);
                            if want_hash {
                                part.hashes.reserve(b - a);
                            }
                            for (j, sp) in sp_slice.iter().enumerate() {
                                let src = &raw[sp.seq_start as usize..sp.seq_end as usize];
                                let before = part.bytes.len();
                                match simd::encode_prot_strip(src, &mut part.bytes, simd_mode) {
                                    Ok(nres) => {
                                        if nres == 0 {
                                            part.err = Some(format!(
                                                "empty sequence at record {}",
                                                a + j + 1
                                            ));
                                            return;
                                        }
                                        if want_hash {
                                            part.hashes.push(simd::blast_seq_hash(
                                                &part.bytes[before..before + nres],
                                            ));
                                        }
                                        part.bytes.push(0u8); // BLAST4 sentinel
                                        part.lens.push(nres as u32);
                                    }
                                    Err(bad) => {
                                        part.err = Some(format!(
                                            "invalid protein character '{}' (0x{:02x}) at record {}",
                                            bad as char,
                                            bad,
                                            a + j + 1
                                        ));
                                        return;
                                    }
                                }
                            }
                        });
                    }
                });
                for p in &parts {
                    if let Some(ref e) = p.err {
                        return Err(e.clone());
                    }
                }
                let f = File::create(&seq_path)
                    .map_err(|e| format!("failed to create '{seq_path}': {e}"))?;
                let mut w = BufWriter::with_capacity(2 << 20, f);
                w.write_all(&[0u8])
                    .map_err(|e| format!("failed writing '{seq_path}': {e}"))?;
                let mut cur: u64 = 1;
                seq_offsets.push(1);
                if want_hash {
                    seq_hashes.reserve(nseq);
                }
                for p in &parts {
                    w.write_all(&p.bytes)
                        .map_err(|e| format!("failed writing '{seq_path}': {e}"))?;
                    for &l in &p.lens {
                        total_len += l as u64;
                        if l > max_len {
                            max_len = l;
                        }
                        cur += l as u64 + 1;
                        if cur > u32::MAX as u64 {
                            return Err(".psq exceeds 4 GiB BLASTDB v4 single-volume limit".into());
                        }
                        seq_offsets.push(cur as u32);
                    }
                    if want_hash {
                        seq_hashes.extend_from_slice(&p.hashes);
                    }
                }
                w.flush()
                    .map_err(|e| format!("failed flushing '{seq_path}': {e}"))?;
            }
        }
        DbType::Nucl => {
            amb_offsets.reserve(nseq + 1);
            if let Some(ref cuda) = gpu {
                let starts: Vec<u64> = spans.iter().map(|sp| sp.seq_start).collect();
                let rlens: Vec<u32> = spans
                    .iter()
                    .map(|sp| (sp.seq_end - sp.seq_start) as u32)
                    .collect();
                let (all_4na, seq_base_offs, has_amb, hashes) =
                    cuda.encode_nucl_4na(raw, &starts, &rlens, opts.hash_index)?;
                let mut packed_byte_offs = Vec::with_capacity(nseq + 1);
                let mut pcur: u64 = 0;
                packed_byte_offs.push(0);
                for i in 0..nseq {
                    let nb = seq_base_offs[i + 1] - seq_base_offs[i];
                    if nb == 0 {
                        return Err(format!("empty sequence at record {}", i + 1));
                    }
                    total_len += nb;
                    if nb as u32 > max_len {
                        max_len = nb as u32;
                    }
                    pcur += (nb >> 2) + 1;
                    packed_byte_offs.push(pcur);
                }
                let all_2na = cuda.pack_nucl_2na(&all_4na, &seq_base_offs, &packed_byte_offs)?;
                // Build ambiguity tables (only for sequences where has_amb[i] != 0 or len <= 2) in parallel!
                let mut amb_tables: Vec<Vec<u8>> = vec![Vec::new(); nseq];
                let nchunks = threads.min(nseq.max(1));
                let step = nseq.div_ceil(nchunks);
                std::thread::scope(|s| {
                    for (cid, slice) in amb_tables.chunks_mut(step.max(1)).enumerate() {
                        let base_i = cid * step;
                        let all_4na_ref = &all_4na;
                        let sbo_ref = &seq_base_offs;
                        let ha_ref = &has_amb;
                        s.spawn(move || {
                            for (j, tbl) in slice.iter_mut().enumerate() {
                                let i = base_i + j;
                                let nb = (sbo_ref[i + 1] - sbo_ref[i]) as usize;
                                if ha_ref[i] != 0 || nb <= 2 {
                                    let seg = &all_4na_ref[sbo_ref[i] as usize..sbo_ref[i + 1] as usize];
                                    build_amb_table_from_4na(seg, tbl);
                                }
                            }
                        });
                    }
                });
                let f = File::create(&seq_path)
                    .map_err(|e| format!("failed to create '{seq_path}': {e}"))?;
                let mut w = BufWriter::with_capacity(2 << 20, f);
                w.write_all(&[0u8])
                    .map_err(|e| format!("failed writing '{seq_path}': {e}"))?;
                let mut cur: u64 = 1;
                seq_offsets.push(1);
                for i in 0..nseq {
                    let pa = packed_byte_offs[i] as usize;
                    let pb = packed_byte_offs[i + 1] as usize;
                    w.write_all(&all_2na[pa..pb])
                        .map_err(|e| format!("failed writing '{seq_path}': {e}"))?;
                    cur += (pb - pa) as u64;
                    amb_offsets.push(cur as u32);
                    if !amb_tables[i].is_empty() {
                        w.write_all(&amb_tables[i])
                            .map_err(|e| format!("failed writing '{seq_path}': {e}"))?;
                        cur += amb_tables[i].len() as u64;
                    }
                    if cur > u32::MAX as u64 {
                        return Err(".nsq exceeds 4 GiB BLASTDB v4 single-volume limit".into());
                    }
                    seq_offsets.push(cur as u32);
                }
                amb_offsets.push(cur as u32);
                w.flush()
                    .map_err(|e| format!("failed flushing '{seq_path}': {e}"))?;
                seq_hashes = hashes;
            } else {
                // CPU parallel nucleotide encoding: contiguous byte-balanced chunks with reusable scratch
                // (avoids per-sequence Vec allocations on 100k+ contigs while saturating threads on chromosomes).
                struct NuclChunk {
                    bytes: Vec<u8>,
                    seq_byte_lens: Vec<u32>,
                    amb_byte_lens: Vec<u32>,
                    nbases: Vec<u32>,
                    hashes: Vec<u32>,
                    err: Option<String>,
                }
                let nchunks = threads.min(nseq.max(1));
                let total_raw_seq: u64 = spans.iter().map(|sp| sp.seq_end - sp.seq_start).sum();
                let target_bytes = (total_raw_seq / nchunks as u64).max(1);
                let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(nchunks);
                let mut rstart = 0usize;
                let mut acc_bytes = 0u64;
                for (i, sp) in spans.iter().enumerate() {
                    acc_bytes += sp.seq_end - sp.seq_start;
                    let remaining_chunks = nchunks.saturating_sub(ranges.len() + 1);
                    let remaining_seqs = nseq - (i + 1);
                    if remaining_chunks > 0
                        && (acc_bytes >= target_bytes || remaining_seqs == remaining_chunks)
                    {
                        ranges.push((rstart, i + 1));
                        rstart = i + 1;
                        acc_bytes = 0;
                    }
                }
                if rstart < nseq {
                    ranges.push((rstart, nseq));
                }

                let mut parts: Vec<NuclChunk> = (0..ranges.len())
                    .map(|_| NuclChunk {
                        bytes: Vec::new(),
                        seq_byte_lens: Vec::new(),
                        amb_byte_lens: Vec::new(),
                        nbases: Vec::new(),
                        hashes: Vec::new(),
                        err: None,
                    })
                    .collect();
                let simd_mode = opts.simd_mode;
                let want_hash = opts.hash_index;
                std::thread::scope(|s| {
                    for (part, &(a, b)) in parts.iter_mut().zip(ranges.iter()) {
                        let sp_slice = &spans[a..b];
                        s.spawn(move || {
                            let est_raw = (sp_slice[sp_slice.len() - 1].seq_end
                                - sp_slice[0].seq_start) as usize;
                            part.bytes.reserve((est_raw / 4) + (b - a) * 4 + 64);
                            part.seq_byte_lens.reserve(b - a);
                            part.amb_byte_lens.reserve(b - a);
                            part.nbases.reserve(b - a);
                            if want_hash {
                                part.hashes.reserve(b - a);
                            }
                            let mut tmp_4na: Vec<u8> = Vec::new();
                            for (j, sp) in sp_slice.iter().enumerate() {
                                let src = &raw[sp.seq_start as usize..sp.seq_end as usize];
                                let before = part.bytes.len();
                                match simd::pack_nucl_pure_acgt(src, &mut part.bytes, simd_mode) {
                                    Ok(Some(nb)) => {
                                        if nb == 0 {
                                            part.err = Some(format!(
                                                "empty sequence at record {}",
                                                a + j + 1
                                            ));
                                            return;
                                        }
                                        let seq_blen = (part.bytes.len() - before) as u32;
                                        if want_hash {
                                            part.hashes.push(simd::blast_seq_hash_from_2na(
                                                &part.bytes[before..before + seq_blen as usize],
                                                nb,
                                            ));
                                        }
                                        let amb_blen = if nb <= 2 {
                                            part.bytes.extend_from_slice(&0u32.to_be_bytes());
                                            4u32
                                        } else {
                                            0u32
                                        };
                                        part.seq_byte_lens.push(seq_blen);
                                        part.amb_byte_lens.push(amb_blen);
                                        part.nbases.push(nb as u32);
                                    }
                                    Ok(None) => {
                                        tmp_4na.clear();
                                        match simd::encode_nucl_4na_strip(src, &mut tmp_4na, simd_mode) {
                                            Ok(nb) => {
                                                if nb == 0 {
                                                    part.err = Some(format!(
                                                        "empty sequence at record {}",
                                                        a + j + 1
                                                    ));
                                                    return;
                                                }
                                                part.bytes.truncate(before);
                                                pack_4na_to_2na_cpu(&tmp_4na, &mut part.bytes);
                                                let seq_blen = (part.bytes.len() - before) as u32;
                                                build_amb_table_from_4na(&tmp_4na, &mut part.bytes);
                                                let amb_blen = (part.bytes.len() - before) as u32 - seq_blen;
                                                if want_hash {
                                                    part.hashes.push(simd::blast_seq_hash(&tmp_4na));
                                                }
                                                part.seq_byte_lens.push(seq_blen);
                                                part.amb_byte_lens.push(amb_blen);
                                                part.nbases.push(nb as u32);
                                            }
                                            Err(bad) => {
                                                part.err = Some(format!(
                                                    "invalid nucleotide character '{}' (0x{:02x}) at record {}",
                                                    bad as char, bad, a + j + 1
                                                ));
                                                return;
                                            }
                                        }
                                    }
                                    Err(bad) => {
                                        part.err = Some(format!(
                                            "invalid nucleotide character '{}' (0x{:02x}) at record {}",
                                            bad as char, bad, a + j + 1
                                        ));
                                        return;
                                    }
                                }
                            }
                        });
                    }
                });
                for p in &parts {
                    if let Some(ref e) = p.err {
                        return Err(e.clone());
                    }
                }

                let f = File::create(&seq_path)
                    .map_err(|e| format!("failed to create '{seq_path}': {e}"))?;
                let mut w = BufWriter::with_capacity(2 << 20, f);
                w.write_all(&[0u8])
                    .map_err(|e| format!("failed writing '{seq_path}': {e}"))?;
                let mut cur: u64 = 1;
                seq_offsets.push(1);
                if want_hash {
                    seq_hashes.reserve(nseq);
                }
                for p in &parts {
                    w.write_all(&p.bytes)
                        .map_err(|e| format!("failed writing '{seq_path}': {e}"))?;
                    for k in 0..p.nbases.len() {
                        let nb = p.nbases[k];
                        total_len += nb as u64;
                        if nb > max_len {
                            max_len = nb;
                        }
                        cur += p.seq_byte_lens[k] as u64;
                        amb_offsets.push(cur as u32);
                        cur += p.amb_byte_lens[k] as u64;
                        if cur > u32::MAX as u64 {
                            return Err(".nsq exceeds 4 GiB BLASTDB v4 single-volume limit".into());
                        }
                        seq_offsets.push(cur as u32);
                    }
                    if want_hash {
                        seq_hashes.extend_from_slice(&p.hashes);
                    }
                }
                amb_offsets.push(cur as u32);
                w.flush()
                    .map_err(|e| format!("failed flushing '{seq_path}': {e}"))?;
            }
        }
    }

    // Phase 3: Write .pin / .nin index file (exact BLASTDB v4 binary spec)
    let idx_path = format!("{}.{ext_idx}", opts.out);
    write_pin_nin_v4(
        Path::new(&idx_path),
        opts.dbtype,
        &title,
        &date_str,
        nseq as u32,
        total_len,
        max_len,
        &hdr_offsets,
        &seq_offsets,
        &amb_offsets,
    )
    .map_err(|e| format!("failed writing '{idx_path}': {e}"))?;

    // Phase 4: Optional ISAM indexes (-parse_seqids and/or -hash_index)
    if opts.parse_seqids {
        let si_path = format!("{}.{ext_si}", opts.out);
        let sd_path = format!("{}.{ext_sd}", opts.out);
        isam::write_string_isam_arena(Path::new(&si_path), Path::new(&sd_path), all_str_arena, threads)
            .map_err(|e| format!("failed writing string ISAM: {e}"))?;

        let og_path = format!("{}.{ext_og}", opts.out);
        isam::write_oid_to_gi(Path::new(&og_path), &all_oid_to_gi)
            .map_err(|e| format!("failed writing OID-to-GI '{og_path}': {e}"))?;

        if !all_gi_pairs.is_empty() {
            let ni_path = format!("{}.{ext_ni}", opts.out);
            let nd_path = format!("{}.{ext_nd}", opts.out);
            isam::write_numeric_isam(Path::new(&ni_path), Path::new(&nd_path), all_gi_pairs)
                .map_err(|e| format!("failed writing numeric ISAM: {e}"))?;
        }
    }

    if opts.hash_index {
        let mut h_arena = isam::StringIsamBuilder::with_capacity(nseq * 10, nseq);
        for (oid, &h) in seq_hashes.iter().enumerate() {
            h_arena.push_u32_key(h, oid as u32);
        }
        let hi_path = format!("{}.{ext_hi}", opts.out);
        let hd_path = format!("{}.{ext_hd}", opts.out);
        isam::write_string_isam_arena(Path::new(&hi_path), Path::new(&hd_path), h_arena, threads)
            .map_err(|e| format!("failed writing hash ISAM: {e}"))?;
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let seq_type_name = match opts.dbtype {
        DbType::Prot => "Protein",
        DbType::Nucl => "Nucleotide",
    };
    let log_msg = format!(
        "\n\nBuilding a new DB, current time: {date_str}\nNew DB name:   {}\nNew DB title:  {title}\nSequence type: {seq_type_name}\nKeep MBits: T\nMaximum file size: {}\nAdding sequences from FASTA; added {nseq} sequences in {elapsed:.6} seconds.\n\n",
        opts.out, opts.max_file_sz
    );
    if let Some(ref lf) = opts.logfile {
        let mut f = File::create(lf).map_err(|e| format!("cannot create logfile '{lf}': {e}"))?;
        f.write_all(log_msg.as_bytes())
            .map_err(|e| format!("cannot write logfile '{lf}': {e}"))?;
    } else {
        let _ = io::stdout().write_all(log_msg.as_bytes());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_pin_nin_v4(
    path: &Path,
    dbtype: DbType,
    title: &str,
    date_str: &str,
    nseq: u32,
    total_len: u64,
    max_len: u32,
    hdr_offsets: &[u32],
    seq_offsets: &[u32],
    amb_offsets: &[u32],
) -> io::Result<()> {
    let tb = title.as_bytes();
    let db = date_str.as_bytes();
    // Pad date with NUL bytes so header ends on an 8-byte boundary (matching stock BLAST4 exactly!)
    let pre = 12 + tb.len() + 4 + db.len();
    let pad = (8 - (pre % 8)) % 8;
    let date_padded_len = db.len() + pad;

    let n_arrs = if dbtype == DbType::Nucl { 3 } else { 2 };
    let cap = pre + pad + 16 + n_arrs * (nseq as usize + 1) * 4;
    let mut buf = Vec::with_capacity(cap);

    buf.extend_from_slice(&4u32.to_be_bytes());
    let dbtype_code: u32 = match dbtype {
        DbType::Prot => 1,
        DbType::Nucl => 0,
    };
    buf.extend_from_slice(&dbtype_code.to_be_bytes());
    buf.extend_from_slice(&(tb.len() as u32).to_be_bytes());
    buf.extend_from_slice(tb);
    buf.extend_from_slice(&(date_padded_len as u32).to_be_bytes());
    buf.extend_from_slice(db);
    buf.extend(std::iter::repeat_n(0u8, pad));
    buf.extend_from_slice(&nseq.to_be_bytes());
    buf.extend_from_slice(&total_len.to_le_bytes()); // Little-endian u64 (BLAST4 spec!)
    buf.extend_from_slice(&max_len.to_be_bytes());

    for &o in hdr_offsets {
        buf.extend_from_slice(&o.to_be_bytes());
    }
    for &o in seq_offsets {
        buf.extend_from_slice(&o.to_be_bytes());
    }
    if dbtype == DbType::Nucl {
        for &o in amb_offsets {
            buf.extend_from_slice(&o.to_be_bytes());
        }
    }

    write_file_bytes(&path.to_string_lossy(), &buf).map_err(io::Error::other)
}

fn write_file_bytes(path: &str, data: &[u8]) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("failed to create '{path}': {e}"))?;
    let mut w = BufWriter::with_capacity(2 << 20, f);
    w.write_all(data)
        .map_err(|e| format!("failed writing '{path}': {e}"))?;
    w.flush()
        .map_err(|e| format!("failed flushing '{path}': {e}"))
}

/* ==================== BLASTDB READER (v4 & v5) & BLASTDBCMD ==================== */

pub struct BlastDb {
    pub db_prefix: String,
    pub version: u32,
    pub dbtype: DbType,
    pub title: String,
    pub date: String,
    pub nseq: usize,
    pub total_len: u64,
    pub max_len: u32,
    pub idx_mmap: MmapFile,
    pub hdr_mmap: MmapFile,
    pub seq_mmap: MmapFile,
    hdr_offs_pos: usize,
    seq_offs_pos: usize,
    amb_offs_pos: Option<usize>,
    pub si_mmap: Option<(MmapFile, MmapFile)>,
    pub ni_mmap: Option<(MmapFile, MmapFile)>,
}

impl BlastDb {
    pub fn open(prefix: &str, requested_type: Option<DbType>) -> Result<Self, String> {
        let dbtype = match requested_type {
            Some(t) => t,
            None => {
                let has_p = Path::new(&format!("{prefix}.pin")).is_file();
                let has_n = Path::new(&format!("{prefix}.nin")).is_file();
                match (has_p, has_n) {
                    (true, false) => DbType::Prot,
                    (false, true) => DbType::Nucl,
                    (true, true) => {
                        return Err(format!(
                            "both protein and nucleotide BLAST databases exist for '{prefix}'; specify -dbtype prot or nucl"
                        ));
                    }
                    (false, false) => {
                        return Err(format!(
                            "BLAST database '{prefix}' not found (missing .pin/.nin)"
                        ));
                    }
                }
            }
        };

        let (ext_idx, ext_hdr, ext_seq, ext_si, ext_sd, ext_ni, ext_nd) = match dbtype {
            DbType::Prot => ("pin", "phr", "psq", "psi", "psd", "pni", "pnd"),
            DbType::Nucl => ("nin", "nhr", "nsq", "nsi", "nsd", "nni", "nnd"),
        };

        let idx_mmap = MmapFile::open(format!("{prefix}.{ext_idx}"))
            .map_err(|e| format!("cannot open '{prefix}.{ext_idx}': {e}"))?;
        let hdr_mmap = MmapFile::open(format!("{prefix}.{ext_hdr}"))
            .map_err(|e| format!("cannot open '{prefix}.{ext_hdr}': {e}"))?;
        let seq_mmap = MmapFile::open(format!("{prefix}.{ext_seq}"))
            .map_err(|e| format!("cannot open '{prefix}.{ext_seq}': {e}"))?;

        let b = idx_mmap.as_slice();
        if b.len() < 32 {
            return Err(format!("corrupted index file '{prefix}.{ext_idx}' (too short)"));
        }
        let mut off = 0usize;
        let version = read_be_u32(b, off)?;
        off += 4;
        if version != 4 && version != 5 {
            return Err(format!(
                "unsupported BLASTDB version {version} in '{prefix}.{ext_idx}'"
            ));
        }
        let type_code = read_be_u32(b, off)?;
        off += 4;
        let expected_code = if dbtype == DbType::Prot { 1 } else { 0 };
        if type_code != expected_code {
            return Err(format!(
                "molecule type mismatch in '{prefix}.{ext_idx}' (got {type_code}, expected {expected_code})"
            ));
        }
        if version == 5 {
            // Skip 4-byte volume number
            off += 4;
        }
        let tlen = read_be_u32(b, off)? as usize;
        off += 4;
        if off + tlen > b.len() {
            return Err("corrupted title in index file".into());
        }
        let title = String::from_utf8_lossy(&b[off..off + tlen]).into_owned();
        off += tlen;

        if version == 5 {
            // Skip LMDB filename string
            let lmdb_len = read_be_u32(b, off)? as usize;
            off += 4;
            if off + lmdb_len > b.len() {
                return Err("corrupted v5 LMDB filename in index file".into());
            }
            off += lmdb_len;
        }

        let dlen = read_be_u32(b, off)? as usize;
        off += 4;
        if off + dlen > b.len() {
            return Err("corrupted date in index file".into());
        }
        let date_raw = &b[off..off + dlen];
        let date_trim_end = date_raw
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(date_raw.len());
        let date = String::from_utf8_lossy(&date_raw[..date_trim_end]).into_owned();
        off += dlen;

        if off + 16 > b.len() {
            return Err("corrupted stats block in index file".into());
        }
        let nseq = read_be_u32(b, off)? as usize;
        off += 4;
        let total_len = u64::from_le_bytes([
            b[off],
            b[off + 1],
            b[off + 2],
            b[off + 3],
            b[off + 4],
            b[off + 5],
            b[off + 6],
            b[off + 7],
        ]);
        off += 8;
        let max_len = read_be_u32(b, off)?;
        off += 4;

        let arr_bytes = (nseq + 1) * 4;
        let hdr_offs_pos = off;
        let seq_offs_pos = off + arr_bytes;
        let (amb_offs_pos, need_end) = if dbtype == DbType::Nucl {
            (Some(seq_offs_pos + arr_bytes), seq_offs_pos + 2 * arr_bytes)
        } else {
            (None, seq_offs_pos + arr_bytes)
        };
        if need_end > b.len() {
            return Err(format!(
                "corrupted offset tables in '{prefix}.{ext_idx}' (need {need_end} bytes, got {})",
                b.len()
            ));
        }

        let si_p = format!("{prefix}.{ext_si}");
        let sd_p = format!("{prefix}.{ext_sd}");
        let si_mmap = if Path::new(&si_p).is_file() && Path::new(&sd_p).is_file() {
            Some((
                MmapFile::open(&si_p).map_err(|e| format!("cannot open '{si_p}': {e}"))?,
                MmapFile::open(&sd_p).map_err(|e| format!("cannot open '{sd_p}': {e}"))?,
            ))
        } else {
            None
        };

        let ni_p = format!("{prefix}.{ext_ni}");
        let nd_p = format!("{prefix}.{ext_nd}");
        let ni_mmap = if Path::new(&ni_p).is_file() && Path::new(&nd_p).is_file() {
            Some((
                MmapFile::open(&ni_p).map_err(|e| format!("cannot open '{ni_p}': {e}"))?,
                MmapFile::open(&nd_p).map_err(|e| format!("cannot open '{nd_p}': {e}"))?,
            ))
        } else {
            None
        };

        Ok(Self {
            db_prefix: prefix.to_string(),
            version,
            dbtype,
            title,
            date,
            nseq,
            total_len,
            max_len,
            idx_mmap,
            hdr_mmap,
            seq_mmap,
            hdr_offs_pos,
            seq_offs_pos,
            amb_offs_pos,
            si_mmap,
            ni_mmap,
        })
    }

    #[inline]
    pub fn hdr_range(&self, oid: usize) -> (usize, usize) {
        let b = self.idx_mmap.as_slice();
        let p = self.hdr_offs_pos + oid * 4;
        let a = u32::from_be_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]]) as usize;
        let c = u32::from_be_bytes([b[p + 4], b[p + 5], b[p + 6], b[p + 7]]) as usize;
        (a, c)
    }

    #[inline]
    pub fn seq_off(&self, oid: usize) -> usize {
        let b = self.idx_mmap.as_slice();
        let p = self.seq_offs_pos + oid * 4;
        u32::from_be_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]]) as usize
    }

    #[inline]
    pub fn amb_off(&self, oid: usize) -> usize {
        let base = self.amb_offs_pos.unwrap();
        let b = self.idx_mmap.as_slice();
        let p = base + oid * 4;
        u32::from_be_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]]) as usize
    }

    #[inline]
    pub fn seq_len(&self, oid: usize) -> usize {
        match self.dbtype {
            DbType::Prot => {
                let a = self.seq_off(oid);
                let b = self.seq_off(oid + 1);
                b.saturating_sub(a + 1)
            }
            DbType::Nucl => {
                let a = self.seq_off(oid);
                let amb = self.amb_off(oid);
                if amb <= a {
                    return 0;
                }
                let nbytes = amb - a;
                let last = self.seq_mmap.as_slice()[amb - 1];
                let rem = (last & 3) as usize;
                (nbytes - 1) * 4 + rem
            }
        }
    }

    pub fn deflines(&self, oid: usize) -> Vec<Defline> {
        let (a, b) = self.hdr_range(oid);
        let slice = &self.hdr_mmap.as_slice()[a..b.min(self.hdr_mmap.len())];
        asn1::decode_defline_set(slice)
    }

    /// Build fallback accession -> OID map by scanning `.phr`/`.nhr` in parallel (used for v5 DBs
    /// or DBs built without `-parse_seqids` when a user queries by ID).
    pub fn build_fallback_lookup(&self, threads: usize) -> HashMap<Vec<u8>, Vec<u32>> {
        let t = threads.clamp(1, 16).min(self.nseq.max(1));
        let step = self.nseq.div_ceil(t);
        let mut locals: Vec<HashMap<Vec<u8>, Vec<u32>>> = (0..t).map(|_| HashMap::new()).collect();
        std::thread::scope(|s| {
            for (tid, map) in locals.iter_mut().enumerate() {
                let a = tid * step;
                let b = ((tid + 1) * step).min(self.nseq);
                if a >= b {
                    continue;
                }
                s.spawn(move || {
                    let mut keys = Vec::new();
                    for oid in a..b {
                        let dls = self.deflines(oid);
                        for dl in &dls {
                            for id in &dl.seqids {
                                keys.clear();
                                id.push_isam_keys(&mut keys);
                                for k in keys.drain(..) {
                                    map.entry(k).or_default().push(oid as u32);
                                }
                                if let asn1::SeqId::Gi(g) = *id {
                                    map.entry(g.to_string().into_bytes())
                                        .or_default()
                                        .push(oid as u32);
                                }
                            }
                            // Also index first token of title if BL_ORD_ID
                            if dl.seqids.iter().any(|x| x.is_bl_ord_id()) {
                                if let Some(tok) = dl.title.split_whitespace().next() {
                                    map.entry(tok.to_ascii_lowercase().into_bytes())
                                        .or_default()
                                        .push(oid as u32);
                                }
                            }
                        }
                    }
                });
            }
        });
        let mut merged = HashMap::new();
        for m in locals {
            for (k, mut v) in m {
                merged.entry(k).or_insert_with(Vec::new).append(&mut v);
            }
        }
        merged
    }

    /// Decode a protein or nucleotide sequence slice `[start0..end0)` (0-based half-open) into `dst`.
    pub fn decode_seq_range(
        &self,
        oid: usize,
        start0: usize,
        end0: usize,
        strand: Strand,
        simd_mode: i32,
        dst: &mut Vec<u8>,
    ) {
        dst.clear();
        if start0 >= end0 {
            return;
        }
        let len = end0 - start0;
        let sq = self.seq_mmap.as_slice();
        match self.dbtype {
            DbType::Prot => {
                let s0 = self.seq_off(oid) + start0;
                simd::decode_prot_ncbistdaa(&sq[s0..s0 + len], dst, simd_mode);
            }
            DbType::Nucl => {
                let seq_start_byte = self.seq_off(oid);
                let amb_start_byte = self.amb_off(oid);
                let next_seq_byte = self.seq_off(oid + 1);
                if start0 == 0 {
                    simd::decode_nucl_2na(&sq[seq_start_byte..amb_start_byte], len, dst, simd_mode);
                } else {
                    // Decode from the packed byte containing start0, then drop leading (start0 & 3) bases
                    let byte_off = start0 >> 2;
                    let lead = start0 & 3;
                    let need = lead + len;
                    let mut tmp = Vec::new();
                    simd::decode_nucl_2na(
                        &sq[seq_start_byte + byte_off..amb_start_byte],
                        need,
                        &mut tmp,
                        simd_mode,
                    );
                    dst.extend_from_slice(&tmp[lead..lead + len]);
                }
                // Apply ambiguity patches overlapping [start0..end0)
                if next_seq_byte > amb_start_byte {
                    apply_amb_patches(&sq[amb_start_byte..next_seq_byte], start0, end0, dst);
                }
                if strand == Strand::Minus {
                    let mut rc = Vec::with_capacity(dst.len());
                    simd::revcomp_iupac(dst, &mut rc, simd_mode);
                    *dst = rc;
                }
            }
        }
    }
}

const NA4_TO_ASCII: [u8; 16] = [
    b'-', b'A', b'C', b'M', b'G', b'R', b'S', b'V',
    b'T', b'W', b'Y', b'H', b'K', b'D', b'B', b'N',
];

fn apply_amb_patches(amb_bytes: &[u8], start0: usize, end0: usize, dst: &mut [u8]) {
    if amb_bytes.len() < 4 {
        return;
    }
    let hdr = u32::from_be_bytes([amb_bytes[0], amb_bytes[1], amb_bytes[2], amb_bytes[3]]);
    if (hdr & 0x8000_0000) == 0 {
        let count = hdr as usize;
        let max_c = (amb_bytes.len() - 4) / 4;
        let n = count.min(max_c);
        for k in 0..n {
            let off = 4 + k * 4;
            let w = u32::from_be_bytes([
                amb_bytes[off],
                amb_bytes[off + 1],
                amb_bytes[off + 2],
                amb_bytes[off + 3],
            ]);
            let code4 = ((w >> 28) & 0xF) as usize;
            let rlen = (((w >> 24) & 0xF) + 1) as usize;
            let pos = (w & 0x00FF_FFFF) as usize;
            patch_overlap(pos, rlen, NA4_TO_ASCII[code4], start0, end0, dst);
        }
    } else {
        let nwords = (hdr & 0x7FFF_FFFF) as usize;
        let pairs = (nwords / 2).min((amb_bytes.len() - 4) / 8);
        for k in 0..pairs {
            let off = 4 + k * 8;
            let w0 = u32::from_be_bytes([
                amb_bytes[off],
                amb_bytes[off + 1],
                amb_bytes[off + 2],
                amb_bytes[off + 3],
            ]);
            let pos = u32::from_be_bytes([
                amb_bytes[off + 4],
                amb_bytes[off + 5],
                amb_bytes[off + 6],
                amb_bytes[off + 7],
            ]) as usize;
            let code4 = ((w0 >> 28) & 0xF) as usize;
            let rlen = (((w0 >> 16) & 0xFFF) + 1) as usize;
            patch_overlap(pos, rlen, NA4_TO_ASCII[code4], start0, end0, dst);
        }
    }
}

#[inline]
fn patch_overlap(pos: usize, rlen: usize, ch: u8, start0: usize, end0: usize, dst: &mut [u8]) {
    let a = pos.max(start0);
    let b = (pos + rlen).min(end0);
    if a < b {
        dst[a - start0..b - start0].fill(ch);
    }
}

fn read_be_u32(b: &[u8], off: usize) -> Result<u32, String> {
    if off + 4 > b.len() {
        return Err("unexpected EOF in BLASTDB index".into());
    }
    Ok(u32::from_be_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]))
}

/* ==================== BLASTDBCMD EXECUTION ==================== */

#[derive(Debug, Clone)]
struct QueryItem {
    oid: usize,
    range: Option<(usize, usize)>, // 1-based inclusive (start, stop; stop=0 -> end)
    strand: Strand,
}

fn parse_range_str(s: &str) -> Result<(usize, usize), String> {
    let parts: Vec<&str> = s.split('-').collect();
    if parts.len() != 2 {
        return Err(format!("invalid -range '{s}' (expected start-stop)"));
    }
    let start = if parts[0].is_empty() {
        1usize
    } else {
        parts[0]
            .parse::<usize>()
            .map_err(|_| format!("invalid range start in '{s}'"))?
    };
    let stop = if parts[1].is_empty() {
        0usize
    } else {
        parts[1]
            .parse::<usize>()
            .map_err(|_| format!("invalid range stop in '{s}'"))?
    };
    if start == 0 {
        return Err(format!("invalid -range '{s}': start must be >= 1"));
    }
    if stop != 0 && stop < start {
        return Err(format!("invalid -range '{s}': stop < start"));
    }
    Ok((start, stop))
}

fn parse_strand_str(s: &str) -> Result<Strand, String> {
    match s.to_ascii_lowercase().as_str() {
        "plus" | "1" | "+" => Ok(Strand::Plus),
        "minus" | "2" | "-" => Ok(Strand::Minus),
        _ => Err(format!("invalid strand '{s}' (expected plus|minus)")),
    }
}

fn lookup_single_entry(
    query: &str,
    db: &BlastDb,
    si: Option<&StringIsamReader<'_>>,
    ni: Option<&NumericIsamReader<'_>>,
    fallback: Option<&HashMap<Vec<u8>, Vec<u32>>>,
) -> Vec<usize> {
    let q = query.trim();
    if q.is_empty() {
        return Vec::new();
    }
    // Direct BL_ORD_ID:<n> or gnl|BL_ORD_ID|<n>
    if let Some(rest) = q.strip_prefix("BL_ORD_ID:").or_else(|| q.strip_prefix("gnl|BL_ORD_ID|")) {
        if let Ok(oid) = rest.parse::<usize>() {
            if oid < db.nseq {
                return vec![oid];
            }
        }
    }
    // Check GI numeric lookup (either `gi|12345` or pure digits)
    if let Some(ni_r) = ni {
        let gi_str = q.strip_prefix("gi|").unwrap_or(q);
        if !gi_str.is_empty() && gi_str.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(gi) = gi_str.parse::<u32>() {
                if let Some(oid) = ni_r.lookup_gi(gi) {
                    return vec![oid as usize];
                }
            }
        }
    }
    // Normalize query for String ISAM lookup
    let lower = q.to_ascii_lowercase();
    let mut hits = Vec::new();
    if let Some(si_r) = si {
        si_r.lookup(lower.as_bytes(), &mut hits);
        if hits.is_empty() && lower.contains('|') {
            // Try parsed accession tokens (e.g. `sp|P12345|PROT_HUMAN` -> `p12345`)
            let parsed = asn1::parse_seqid_token(q);
            let mut ks = Vec::new();
            for id in &parsed {
                if let asn1::SeqId::Gi(g) = *id {
                    if let Some(ni_r) = ni {
                        if let Some(oid) = ni_r.lookup_gi(g as u32) {
                            hits.push(oid);
                            break;
                        }
                    }
                } else {
                    ks.clear();
                    id.push_isam_keys(&mut ks);
                    for k in &ks {
                        si_r.lookup(k, &mut hits);
                        if !hits.is_empty() {
                            break;
                        }
                    }
                    if !hits.is_empty() {
                        break;
                    }
                }
            }
        }
        if hits.is_empty() && lower.contains('_') {
            // PDB accession form `1ABC_A` maps to ISAM key `1abc a`
            let sp = lower.replace('_', " ");
            si_r.lookup(sp.as_bytes(), &mut hits);
        }
    } else if let Some(fb) = fallback {
        if let Some(v) = fb.get(lower.as_bytes()) {
            hits.extend_from_slice(v);
        } else if lower.contains('_') {
            let sp = lower.replace('_', " ");
            if let Some(v) = fb.get(sp.as_bytes()) {
                hits.extend_from_slice(v);
            }
        }
        if hits.is_empty() && lower.contains('|') {
            let parsed = asn1::parse_seqid_token(q);
            let mut ks = Vec::new();
            for id in &parsed {
                ks.clear();
                id.push_isam_keys(&mut ks);
                for k in &ks {
                    if let Some(v) = fb.get(k) {
                        hits.extend_from_slice(v);
                        break;
                    }
                }
                if !hits.is_empty() {
                    break;
                }
            }
        }
    }
    hits.sort_unstable();
    hits.dedup();
    hits.into_iter().map(|x| x as usize).collect()
}

fn format_fasta_header(
    deflines: &[Defline],
    range_clamped: Option<(usize, usize)>,
    strand: Strand,
    long_seqids: bool,
    ctrl_a: bool,
    out: &mut Vec<u8>,
) {
    out.push(b'>');
    let sep: &[u8] = if ctrl_a { b"\x01" } else { b" >" };
    for (idx, dl) in deflines.iter().enumerate() {
        if idx > 0 {
            out.extend_from_slice(sep);
        }
        let prim = asn1::primary_seqid(&dl.seqids);
        let is_bl_ord = prim.map(|p| p.is_bl_ord_id()).unwrap_or(false);
        if long_seqids {
            for (sid_idx, sid) in dl.seqids.iter().enumerate() {
                if sid_idx > 0 {
                    out.push(b'|');
                }
                out.extend_from_slice(sid.fasta_seqid_str().as_bytes());
            }
            if let Some((r0, r1)) = range_clamped {
                if strand == Strand::Minus {
                    out.extend_from_slice(format!(":c{r1}-{r0}").as_bytes());
                } else {
                    out.extend_from_slice(format!(":{r0}-{r1}").as_bytes());
                }
            }
            if !dl.title.is_empty() {
                out.push(b' ');
                out.extend_from_slice(dl.title.as_bytes());
            }
        } else if is_bl_ord {
            if let Some((r0, r1)) = range_clamped {
                if strand == Strand::Minus {
                    out.extend_from_slice(format!(":c{r1}-{r0}").as_bytes());
                } else {
                    out.extend_from_slice(format!(":{r0}-{r1}").as_bytes());
                }
                if !dl.title.is_empty() {
                    out.push(b' ');
                    out.extend_from_slice(dl.title.as_bytes());
                }
            } else {
                out.extend_from_slice(dl.title.as_bytes());
            }
        } else {
            if let Some(p) = prim {
                out.extend_from_slice(p.accession_str().as_bytes());
            }
            if let Some((r0, r1)) = range_clamped {
                if strand == Strand::Minus {
                    out.extend_from_slice(format!(":c{r1}-{r0}").as_bytes());
                } else {
                    out.extend_from_slice(format!(":{r0}-{r1}").as_bytes());
                }
            }
            out.push(b' ');
            if !dl.title.is_empty() {
                out.extend_from_slice(dl.title.as_bytes());
            }
        }
    }
    out.push(b'\n');
}

#[cfg(not(feature = "blood-backport"))]
#[inline]
fn push_u64_ascii(mut v: u64, out: &mut Vec<u8>) {
    if v == 0 {
        out.push(b'0');
        return;
    }
    let mut buf = [0u8; 20];
    let mut i = 20;
    while v > 0 {
        i -= 1;
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
    }
    out.extend_from_slice(&buf[i..20]);
}

#[cfg(feature = "blood-backport")]
mod packed_decimal {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../shared/packed_decimal.rs"));
}

#[cfg(feature = "blood-backport")]
#[inline]
fn push_u64_ascii(v: u64, out: &mut Vec<u8>) {
    packed_decimal::push_u64(out, v);
}

#[cfg(all(test, feature = "blood-backport"))]
#[test]
fn packed_output_matches_display() {
    let mut bytes = vec![b'#'];
    for n in [0, 9, 10, 99, 100, 99_999_999, 100_000_000, u64::MAX] {
        bytes.truncate(1);
        push_u64_ascii(n, &mut bytes);
        assert_eq!(bytes, format!("#{n}").as_bytes());
    }
}

#[inline]
fn push_i64_ascii(v: i64, out: &mut Vec<u8>) {
    if v < 0 {
        out.push(b'-');
    }
    push_u64_ascii(v.unsigned_abs(), out);
}

#[allow(clippy::too_many_arguments)]
fn format_record(
    oid: usize,
    full_len: usize,
    deflines: &[Defline],
    seq_ascii: &[u8],
    range_clamped: Option<(usize, usize)>,
    strand: Strand,
    outfmt: &str,
    line_length: usize,
    long_seqids: bool,
    ctrl_a: bool,
    out: &mut Vec<u8>,
) {
    if outfmt == "%f" {
        let ll = line_length.max(1);
        out.reserve(seq_ascii.len() + seq_ascii.len() / ll + 96);
        format_fasta_header(deflines, range_clamped, strand, long_seqids, ctrl_a, out);
        let mut i = 0usize;
        while i < seq_ascii.len() {
            let end = (i + ll).min(seq_ascii.len());
            out.extend_from_slice(&seq_ascii[i..end]);
            out.push(b'\n');
            i = end;
        }
        return;
    }

    let dl0 = deflines.first();
    let prim = dl0.and_then(|d| asn1::primary_seqid(&d.seqids));
    let bytes = outfmt.as_bytes();
    let mut i = 0usize;
    let mut ends_with_nl = false;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            match bytes[i + 1] {
                b'n' => {
                    out.push(b'\n');
                    ends_with_nl = true;
                }
                b't' => {
                    out.push(b'\t');
                    ends_with_nl = false;
                }
                b'\\' => {
                    out.push(b'\\');
                    ends_with_nl = false;
                }
                other => {
                    out.push(b'\\');
                    out.push(other);
                    ends_with_nl = false;
                }
            }
            i += 2;
        } else if bytes[i] == b'%' && i + 1 < bytes.len() {
            ends_with_nl = false;
            match bytes[i + 1] {
                b'%' => out.push(b'%'),
                b'f' => {
                    format_fasta_header(deflines, range_clamped, strand, long_seqids, ctrl_a, out);
                    let ll = line_length.max(1);
                    let mut p = 0usize;
                    while p < seq_ascii.len() {
                        let e = (p + ll).min(seq_ascii.len());
                        out.extend_from_slice(&seq_ascii[p..e]);
                        out.push(b'\n');
                        p = e;
                    }
                    ends_with_nl = true;
                }
                b'a' => {
                    if let Some(p) = prim {
                        out.extend_from_slice(p.accession_str().as_bytes());
                    }
                }
                b'i' => {
                    if let Some(p) = prim {
                        out.extend_from_slice(p.fasta_seqid_str().as_bytes());
                    }
                }
                b't' => {
                    if let Some(d) = dl0 {
                        out.extend_from_slice(d.title.as_bytes());
                    }
                }
                b'l' => {
                    push_u64_ascii(full_len as u64, out);
                }
                b's' => {
                    out.extend_from_slice(seq_ascii);
                }
                b'T' => {
                    let tx = dl0.map(|d| d.taxid).unwrap_or(0);
                    push_i64_ascii(tx as i64, out);
                }
                b'o' => {
                    push_u64_ascii(oid as u64, out);
                }
                b'g' => {
                    let gi = dl0.and_then(|d| {
                        d.seqids.iter().find_map(|id| {
                            if let asn1::SeqId::Gi(g) = *id {
                                Some(g)
                            } else {
                                None
                            }
                        })
                    });
                    if let Some(g) = gi {
                        push_i64_ascii(g, out);
                    } else {
                        out.extend_from_slice(b"N/A");
                    }
                }
                other => {
                    out.push(b'%');
                    out.push(other);
                }
            }
            i += 2;
        } else {
            out.push(bytes[i]);
            ends_with_nl = bytes[i] == b'\n';
            i += 1;
        }
    }
    if !ends_with_nl {
        out.push(b'\n');
    }
}

pub fn run_blastdbcmd(opts: &BlastDbCmdOpts) -> Result<(), String> {
    let gpu = resolve_gpu(opts.device)?;
    let db = BlastDb::open(&opts.db, opts.dbtype)?;

    let mut out_writer: Box<dyn Write> = match opts.out {
        Some(ref p) if p != "-" => {
            let f = File::create(p).map_err(|e| format!("cannot create output '{p}': {e}"))?;
            Box::new(BufWriter::with_capacity(2 << 20, f))
        }
        _ => Box::new(BufWriter::with_capacity(2 << 20, io::stdout().lock())),
    };

    if opts.info {
        let unit = match db.dbtype {
            DbType::Prot => "residues",
            DbType::Nucl => "bases",
        };
        let vol_path = std::fs::canonicalize(format!(
            "{}.{}",
            db.db_prefix,
            if db.dbtype == DbType::Prot { "pin" } else { "nin" }
        ))
        .ok()
        .and_then(|p| {
            let s = p.to_string_lossy().to_string();
            s.strip_suffix(".pin")
                .or_else(|| s.strip_suffix(".nin"))
                .map(|x| x.to_string())
        })
        .unwrap_or_else(|| db.db_prefix.clone());
        let text = format!(
            "Database: {}\n\t{} sequences; {} total {unit}\n\nDate: {}\tLongest sequence: {} {unit}\n\nBLASTDB Version: {}\n\nVolumes:\n\t{vol_path}\n",
            db.title,
            format_commas(db.nseq as u64),
            format_commas(db.total_len),
            db.date,
            format_commas(db.max_len as u64),
            db.version,
        );
        out_writer
            .write_all(text.as_bytes())
            .map_err(|e| format!("write failed: {e}"))?;
        out_writer.flush().map_err(|e| format!("flush failed: {e}"))?;
        return Ok(());
    }

    let threads = opts.threads.clamp(1, 32);

    // Build list of QueryItems
    let items: Vec<QueryItem> = if let Some(ref entry_str) = opts.entry {
        if entry_str.eq_ignore_ascii_case("all") {
            (0..db.nseq)
                .map(|oid| QueryItem {
                    oid,
                    range: opts.range,
                    strand: opts.strand,
                })
                .collect()
        } else {
            let si = db
                .si_mmap
                .as_ref()
                .and_then(|(i, d)| StringIsamReader::parse(i.as_slice(), d.as_slice()));
            let ni = db
                .ni_mmap
                .as_ref()
                .and_then(|(i, d)| NumericIsamReader::parse(i.as_slice(), d.as_slice()));
            let fallback = if si.is_none() {
                Some(db.build_fallback_lookup(threads))
            } else {
                None
            };
            let mut res = Vec::new();
            for tok in entry_str.split(',') {
                let found = lookup_single_entry(tok, &db, si.as_ref(), ni.as_ref(), fallback.as_ref());
                if found.is_empty() {
                    return Err(format!("Entry not found in BLAST database: {tok}"));
                }
                for oid in found {
                    res.push(QueryItem {
                        oid,
                        range: opts.range,
                        strand: opts.strand,
                    });
                }
            }
            res
        }
    } else if let Some(ref batch_path) = opts.entry_batch {
        let mut raw_batch = String::new();
        if batch_path == "-" {
            io::stdin()
                .read_to_string(&mut raw_batch)
                .map_err(|e| format!("failed reading -entry_batch stdin: {e}"))?;
        } else {
            File::open(batch_path)
                .and_then(|mut f| f.read_to_string(&mut raw_batch))
                .map_err(|e| format!("cannot open -entry_batch '{batch_path}': {e}"))?;
        }
        let lines: Vec<&str> = raw_batch
            .lines()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty())
            .collect();
        if lines.is_empty() {
            return Ok(());
        }
        let si = db
            .si_mmap
            .as_ref()
            .and_then(|(i, d)| StringIsamReader::parse(i.as_slice(), d.as_slice()));
        let ni = db
            .ni_mmap
            .as_ref()
            .and_then(|(i, d)| NumericIsamReader::parse(i.as_slice(), d.as_slice()));
        let fallback = if si.is_none() {
            Some(db.build_fallback_lookup(threads))
        } else {
            None
        };

        // Resolve batch entries in parallel!
        let nchunks = threads.min(lines.len().max(1));
        let step = lines.len().div_ceil(nchunks);
        let mut resolved: Vec<Result<Vec<QueryItem>, String>> = (0..nchunks).map(|_| Ok(Vec::new())).collect();
        std::thread::scope(|s| {
            for (cid, slot) in resolved.iter_mut().enumerate() {
                let a = cid * step;
                let b = ((cid + 1) * step).min(lines.len());
                if a >= b {
                    continue;
                }
                let lslice = &lines[a..b];
                let db_ref = &db;
                let si_ref = si.as_ref();
                let ni_ref = ni.as_ref();
                let fb_ref = fallback.as_ref();
                s.spawn(move || {
                    let mut out_items = Vec::with_capacity(b - a);
                    for &line in lslice {
                        let mut parts = line.split_whitespace();
                        let Some(id_tok) = parts.next() else { continue };
                        let mut rng: Option<(usize, usize)> = None;
                        let mut st = Strand::Plus;
                        for tok in parts {
                            if tok.contains('-') {
                                match parse_range_str(tok) {
                                    Ok(r) => rng = Some(r),
                                    Err(e) => {
                                        *slot = Err(e);
                                        return;
                                    }
                                }
                            } else if let Ok(strd) = parse_strand_str(tok) {
                                st = strd;
                            }
                        }
                        let found = lookup_single_entry(id_tok, db_ref, si_ref, ni_ref, fb_ref);
                        if found.is_empty() {
                            *slot = Err(format!("Entry not found in BLAST database: {id_tok}"));
                            return;
                        }
                        for oid in found {
                            out_items.push(QueryItem {
                                oid,
                                range: rng,
                                strand: st,
                            });
                        }
                    }
                    *slot = Ok(out_items);
                });
            }
        });
        let mut all = Vec::with_capacity(lines.len());
        for r in resolved {
            all.extend(r?);
        }
        all
    } else {
        return Err("blastdbcmd requires -info, -entry, or -entry_batch".into());
    };

    if items.is_empty() {
        return Ok(());
    }

    // Check if GPU bulk decode is requested and applicable (when sequences are actually output)
    let needs_seq = opts.outfmt.contains("%f") || opts.outfmt.contains("%s");
    if let (Some(ref cuda), true) = (&gpu, needs_seq) {
        return run_blastdbcmd_gpu(cuda, &db, &items, opts, threads, &mut *out_writer);
    }

    // CPU parallel decode + format in bounded chunks (keeps peak RSS tight even on 254 MB outputs!)
    let batch_items = if db.dbtype == DbType::Nucl { 256 } else { 4096 };
    let mut idx = 0usize;
    while idx < items.len() {
        let end = (idx + batch_items * threads).min(items.len());
        let slice = &items[idx..end];
        let nchunks = threads.min(slice.len().max(1));
        let step = slice.len().div_ceil(nchunks);
        let mut bufs: Vec<Vec<u8>> = (0..nchunks).map(|_| Vec::new()).collect();
        let simd_mode = opts.simd_mode;
        std::thread::scope(|s| {
            for (cid, obuf) in bufs.iter_mut().enumerate() {
                let a = cid * step;
                let b = ((cid + 1) * step).min(slice.len());
                if a >= b {
                    continue;
                }
                let qslice = &slice[a..b];
                let db_ref = &db;
                s.spawn(move || {
                    let mut seq_tmp = Vec::new();
                    for q in qslice {
                        let full_len = db_ref.seq_len(q.oid);
                        let (start0, end0, range_clamped) = clamp_range(q.range, full_len);
                        let deflines = db_ref.deflines(q.oid);
                        if needs_seq {
                            db_ref.decode_seq_range(q.oid, start0, end0, q.strand, simd_mode, &mut seq_tmp);
                        } else {
                            seq_tmp.clear();
                        }
                        format_record(
                            q.oid,
                            full_len,
                            &deflines,
                            &seq_tmp,
                            range_clamped,
                            q.strand,
                            &opts.outfmt,
                            opts.line_length,
                            opts.long_seqids,
                            opts.ctrl_a,
                            obuf,
                        );
                    }
                });
            }
        });
        for b in bufs {
            out_writer
                .write_all(&b)
                .map_err(|e| format!("write failed: {e}"))?;
        }
        idx = end;
    }
    out_writer.flush().map_err(|e| format!("flush failed: {e}"))?;
    Ok(())
}

fn clamp_range(range: Option<(usize, usize)>, full_len: usize) -> (usize, usize, Option<(usize, usize)>) {
    match range {
        None => (0, full_len, None),
        Some((r0, r1)) => {
            if r0 > full_len {
                return (0, full_len, None);
            }
            let s1 = r0.max(1);
            let e1 = if r1 == 0 || r1 > full_len { full_len } else { r1 };
            let start0 = s1 - 1;
            let end0 = e1.min(full_len);
            (start0, end0, Some((s1, e1)))
        }
    }
}

fn run_blastdbcmd_gpu(
    cuda: &CudaBackend,
    db: &BlastDb,
    items: &[QueryItem],
    opts: &BlastDbCmdOpts,
    threads: usize,
    out_writer: &mut dyn Write,
) -> Result<(), String> {
    // Process in <= 128 MB output chunks so GPU VRAM stays bounded!
    const MAX_CHUNK_OUT: usize = 128 << 20;
    let sq = db.seq_mmap.as_slice();
    let mut pos = 0usize;
    while pos < items.len() {
        let mut src_offs = Vec::new();
        let mut dst_offs = Vec::new();
        let mut lens = Vec::new();
        let mut clamped_ranges = Vec::new();
        let mut full_lens = Vec::new();
        let mut lead_skips = Vec::new();
        let mut total_out = 0usize;
        let start_pos = pos;

        while pos < items.len() {
            let q = &items[pos];
            let flen = db.seq_len(q.oid);
            let (s0, e0, rc) = clamp_range(q.range, flen);
            let dlen = e0.saturating_sub(s0);
            let lead = if db.dbtype == DbType::Nucl { s0 & 3 } else { 0 };
            let gpu_len = dlen + lead;
            if pos > start_pos && total_out + gpu_len > MAX_CHUNK_OUT {
                break;
            }
            let src_off = match db.dbtype {
                DbType::Prot => (db.seq_off(q.oid) + s0) as u64,
                DbType::Nucl => (db.seq_off(q.oid) + (s0 >> 2)) as u64,
            };
            src_offs.push(src_off);
            dst_offs.push(total_out as u64);
            lens.push(gpu_len as u32);
            clamped_ranges.push((s0, e0, rc));
            full_lens.push(flen);
            lead_skips.push(lead);
            total_out += gpu_len;
            pos += 1;
        }
        let nchunk = pos - start_pos;
        let mut flat = match db.dbtype {
            DbType::Prot => cuda.decode_prot(sq, &src_offs, &dst_offs, &lens, total_out)?,
            DbType::Nucl => {
                // dst_offs needs sentinel for binary search in kernel
                let mut d_ext = dst_offs.clone();
                d_ext.push(total_out as u64);
                cuda.decode_nucl_2na(sq, &src_offs, &d_ext, &lens, total_out)?
            }
        };

        // Apply sparse ambiguity patches + optional minus strand + format in parallel on CPU!
        let nthreads = threads.min(nchunk.max(1));
        let step = nchunk.div_ceil(nthreads);
        let mut bufs: Vec<Vec<u8>> = (0..nthreads).map(|_| Vec::new()).collect();
        let simd_mode = opts.simd_mode;
        let flat_ptr = flat.as_mut_ptr() as usize;
        std::thread::scope(|s| {
            for (tid, obuf) in bufs.iter_mut().enumerate() {
                let a = tid * step;
                let b = ((tid + 1) * step).min(nchunk);
                if a >= b {
                    continue;
                }
                let qslice = &items[start_pos + a..start_pos + b];
                let d_slice = &dst_offs[a..b];
                let l_slice = &lens[a..b];
                let r_slice = &clamped_ranges[a..b];
                let fl_slice = &full_lens[a..b];
                let ls_slice = &lead_skips[a..b];
                let db_ref = db;
                s.spawn(move || {
                    let mut rc_tmp = Vec::new();
                    for j in 0..qslice.len() {
                        let q = &qslice[j];
                        let (s0, e0, rc) = r_slice[j];
                        let lead = ls_slice[j];
                        let d0 = d_slice[j] as usize + lead;
                        let dlen = (l_slice[j] as usize) - lead;
                        let seq_mut = unsafe {
                            std::slice::from_raw_parts_mut((flat_ptr as *mut u8).add(d0), dlen)
                        };
                        if db_ref.dbtype == DbType::Nucl {
                            let amb_a = db_ref.amb_off(q.oid);
                            let amb_b = db_ref.seq_off(q.oid + 1);
                            if amb_b > amb_a {
                                apply_amb_patches(&sq[amb_a..amb_b], s0, e0, seq_mut);
                            }
                        }
                        let seq_slice: &[u8] = if db_ref.dbtype == DbType::Nucl && q.strand == Strand::Minus {
                            rc_tmp.clear();
                            simd::revcomp_iupac(seq_mut, &mut rc_tmp, simd_mode);
                            &rc_tmp
                        } else {
                            seq_mut
                        };
                        let deflines = db_ref.deflines(q.oid);
                        format_record(
                            q.oid,
                            fl_slice[j],
                            &deflines,
                            seq_slice,
                            rc,
                            q.strand,
                            &opts.outfmt,
                            opts.line_length,
                            opts.long_seqids,
                            opts.ctrl_a,
                            obuf,
                        );
                    }
                });
            }
        });
        for b in bufs {
            out_writer
                .write_all(&b)
                .map_err(|e| format!("write failed: {e}"))?;
        }
    }
    out_writer.flush().map_err(|e| format!("flush failed: {e}"))?;
    Ok(())
}

/* ==================== PUBLIC PARSE HELPERS ==================== */

pub fn parse_range_arg(s: &str) -> Result<(usize, usize), String> {
    parse_range_str(s)
}

pub fn parse_strand_arg(s: &str) -> Result<Strand, String> {
    parse_strand_str(s)
}
