use crate::bed::{
    extract_bed12_blocks, get_col, parse_u64_bytes, ChromTable, ParsedFile, STRAND_MINUS,
    STRAND_PLUS,
};
use crate::io::{push_u64, FastWriter, InputBuf};
use crate::simd;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::fs::File;
use std::io;
use std::path::Path;

pub struct GetFastaArgs {
    pub fi: String,
    pub bed: String,
    pub fo: Option<String>,
    pub name: bool,
    pub name_only: bool,
    pub stranded: bool,
    pub tab: bool,
    pub bed_out: bool,
    pub split: bool,
    pub full_header: bool,
    pub rna: bool,
}

pub fn parse_getfasta_args(args: &[String]) -> io::Result<GetFastaArgs> {
    let mut cfg = GetFastaArgs {
        fi: String::new(),
        bed: String::new(),
        fo: None,
        name: false,
        name_only: false,
        stranded: false,
        tab: false,
        bed_out: false,
        split: false,
        full_header: false,
        rna: false,
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-fi" => {
                i += 1;
                cfg.fi = args
                    .get(i)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Missing -fi"))?
                    .clone();
            }
            "-bed" => {
                i += 1;
                cfg.bed = args
                    .get(i)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Missing -bed"))?
                    .clone();
            }
            "-fo" => {
                i += 1;
                cfg.fo = Some(
                    args.get(i)
                        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Missing -fo"))?
                        .clone(),
                );
            }
            "-name" | "-name+" => cfg.name = true,
            "-nameOnly" => cfg.name_only = true,
            "-s" => cfg.stranded = true,
            "-tab" => cfg.tab = true,
            "-bedOut" => cfg.bed_out = true,
            "-split" => cfg.split = true,
            "-fullHeader" => cfg.full_header = true,
            "-rna" => cfg.rna = true,
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("Unknown getfasta option: {}", other),
                ));
            }
        }
        i += 1;
    }
    if cfg.fi.is_empty() || cfg.bed.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "getfasta requires -fi <fasta> and -bed <bed>",
        ));
    }
    Ok(cfg)
}

#[derive(Clone, Copy, Debug)]
struct FaiEntry {
    seq_len: u64,
    offset: u64,
    line_bases: u64,
    line_bytes: u64,
    uniform: bool,
    end_offset: u64,
}

fn load_or_build_fai(fi_path: &str, fa_bytes: &[u8], full_header: bool) -> FxHashMap<Vec<u8>, FaiEntry> {
    let mut map: FxHashMap<Vec<u8>, FaiEntry> = FxHashMap::default();
    let fai_path = format!("{}.fai", fi_path);

    // If .fai exists and full_header is false, read it in <0.1ms!
    if !full_header && Path::new(&fai_path).exists() {
        if let Ok(fai_buf) = InputBuf::open(&fai_path) {
            let b = fai_buf.as_bytes();
            let mut pos = 0;
            let mut ok = true;
            while pos < b.len() {
                let rel_nl = simd::find_byte(&b[pos..], b'\n');
                let lend = pos + rel_nl;
                let next = if lend < b.len() { lend + 1 } else { b.len() };
                let mut tend = lend;
                if tend > pos && b[tend - 1] == b'\r' {
                    tend -= 1;
                }
                let line = &b[pos..tend];
                if !line.is_empty() {
                    let cols: Vec<&[u8]> = line.split(|&c| c == b'\t').collect();
                    if cols.len() >= 5 {
                        if let (Some(slen), Some(off), Some(lb), Some(lby)) = (
                            parse_u64_bytes(cols[1]),
                            parse_u64_bytes(cols[2]),
                            parse_u64_bytes(cols[3]),
                            parse_u64_bytes(cols[4]),
                        ) {
                            if off <= fa_bytes.len() as u64 && lb > 0 && lby >= lb {
                                map.insert(
                                    cols[0].to_vec(),
                                    FaiEntry {
                                        seq_len: slen,
                                        offset: off,
                                        line_bases: lb,
                                        line_bytes: lby,
                                        uniform: true,
                                        end_offset: fa_bytes.len() as u64,
                                    },
                                );
                            } else {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                pos = next;
            }
            if ok && !map.is_empty() {
                return map;
            }
            map.clear();
        }
    }

    // Fast in-memory SIMD scan of FASTA buffer
    let mut pos = 0usize;
    let n = fa_bytes.len();
    while pos < n {
        if fa_bytes[pos] != b'>' {
            let rel = simd::find_byte(&fa_bytes[pos..], b'>');
            pos += rel;
            if pos >= n {
                break;
            }
        }
        let h_start = pos + 1;
        let rel_nl = simd::find_byte(&fa_bytes[h_start..], b'\n');
        let h_end = h_start + rel_nl;
        let mut h_trim = h_end;
        if h_trim > h_start && fa_bytes[h_trim - 1] == b'\r' {
            h_trim -= 1;
        }
        let header = &fa_bytes[h_start..h_trim];
        let name = if full_header {
            header
        } else {
            let sp = header
                .iter()
                .position(|&c| c == b' ' || c == b'\t')
                .unwrap_or(header.len());
            &header[..sp]
        };

        let seq_off = if h_end < n { h_end + 1 } else { n };
        // Find next '>' at start of line
        let mut cur = seq_off;
        let mut first_lb = 0u64;
        let mut first_lby = 0u64;
        let mut uniform = true;
        let mut seq_len = 0u64;
        let mut saw_short_line = false;

        while cur < n {
            if fa_bytes[cur] == b'>' {
                break;
            }
            let rnl = simd::find_byte(&fa_bytes[cur..], b'\n');
            let lend = cur + rnl;
            let next = if lend < n { lend + 1 } else { n };
            let mut tend = lend;
            if tend > cur && fa_bytes[tend - 1] == b'\r' {
                tend -= 1;
            }
            let lb = (tend - cur) as u64;
            let lby = (next - cur) as u64;
            if lb == 0 {
                uniform = false;
                cur = next;
                continue;
            }
            if saw_short_line {
                uniform = false;
            }
            if first_lb == 0 {
                first_lb = lb;
                first_lby = lby;
            } else if lb != first_lb || lby != first_lby {
                if lb < first_lb {
                    saw_short_line = true;
                } else {
                    uniform = false;
                }
            }
            seq_len += lb;
            cur = next;
        }

        map.insert(
            name.to_vec(),
            FaiEntry {
                seq_len,
                offset: seq_off as u64,
                line_bases: first_lb.max(1),
                line_bytes: first_lby.max(1),
                uniform,
                end_offset: cur as u64,
            },
        );
        pos = cur;
    }

    map
}

fn extract_seq(fa: &[u8], ent: &FaiEntry, start: u64, end: u64, dst: &mut Vec<u8>) {
    if start >= end || start >= ent.seq_len {
        return;
    }
    let end = end.min(ent.seq_len);
    let len = (end - start) as usize;
    dst.reserve(len);

    if ent.uniform && ent.line_bases == ent.line_bytes {
        // Unwrapped single-line FASTA: single memcpy!
        let off = (ent.offset + start) as usize;
        dst.extend_from_slice(&fa[off..off + len]);
        return;
    }

    if ent.uniform {
        let lb = ent.line_bases;
        let lby = ent.line_bytes;
        let mut rem = end - start;
        let mut line_idx = start / lb;
        let mut col = start % lb;
        let mut off = (ent.offset + line_idx * lby + col) as usize;
        while rem > 0 {
            let take = (lb - col).min(rem) as usize;
            if off + take <= fa.len() {
                dst.extend_from_slice(&fa[off..off + take]);
            }
            rem -= take as u64;
            line_idx += 1;
            col = 0;
            off = (ent.offset + line_idx * lby) as usize;
        }
    } else {
        // Variable line length fallback
        let mut cur = ent.offset as usize;
        let limit = (ent.end_offset as usize).min(fa.len());
        let mut base_pos = 0u64;
        while cur < limit && base_pos < end {
            let rnl = simd::find_byte(&fa[cur..limit], b'\n');
            let lend = cur + rnl;
            let mut tend = lend;
            if tend > cur && fa[tend - 1] == b'\r' {
                tend -= 1;
            }
            let lb = (tend - cur) as u64;
            if base_pos + lb > start {
                let s_rel = start.saturating_sub(base_pos) as usize;
                let e_rel = (end - base_pos).min(lb) as usize;
                dst.extend_from_slice(&fa[cur + s_rel..cur + e_rel]);
            }
            base_pos += lb;
            cur = if lend < limit { lend + 1 } else { limit };
        }
    }
}

pub fn run(cfg: &GetFastaArgs) -> io::Result<()> {
    let fa_buf = InputBuf::open(&cfg.fi)?;
    let fa_bytes = fa_buf.as_bytes();
    let fai = load_or_build_fai(&cfg.fi, fa_bytes, cfg.full_header);

    let mut chroms = ChromTable::new();
    let bed = ParsedFile::load(&cfg.bed, &mut chroms)?;
    let bed_bytes = bed.buf.as_bytes();

    // Map ChromId -> Option<FaiEntry>
    let chrom_fai: Vec<Option<FaiEntry>> = (0..chroms.len())
        .map(|cid| fai.get(chroms.name(cid as u32)).copied())
        .collect();

    let mut writer: FastWriter<Box<dyn std::io::Write>> = if let Some(ref fo_path) = cfg.fo {
        if fo_path != "-" && fo_path != "stdout" {
            FastWriter::new(Box::new(File::create(fo_path)?))
        } else {
            FastWriter::new(Box::new(io::stdout().lock()))
        }
    } else {
        FastWriter::new(Box::new(io::stdout().lock()))
    };

    let chunk_size = 4096usize;
    let wave_recs = chunk_size * rayon::current_num_threads().max(1);
    for wave_slice in bed.records.chunks(wave_recs) {
        let chunks: Vec<Vec<u8>> = wave_slice
            .par_chunks(chunk_size)
            .map(|chunk| {
            let mut out = Vec::with_capacity(chunk.len() * 128);
            let mut seq = Vec::with_capacity(1024);
            let mut rc_buf = Vec::with_capacity(1024);
            let mut blocks = Vec::new();

            for r in chunk {
                let ent = match chrom_fai[r.chrom as usize] {
                    Some(e) => e,
                    None => continue,
                };
                if r.end > ent.seq_len || r.start >= r.end {
                    continue;
                }
                seq.clear();
                if cfg.split {
                    extract_bed12_blocks(r, bed_bytes, &mut blocks);
                    for &(bs, be) in &blocks {
                        extract_seq(fa_bytes, &ent, bs, be, &mut seq);
                    }
                } else {
                    extract_seq(fa_bytes, &ent, r.start, r.end, &mut seq);
                }

                let final_seq: &[u8] = if cfg.stranded && r.strand() == STRAND_MINUS {
                    rc_buf.resize(seq.len(), 0);
                    simd::revcomp(&seq, &mut rc_buf, cfg.rna);
                    &rc_buf
                } else {
                    &seq
                };

                let line = r.line_bytes(bed_bytes);
                if cfg.bed_out {
                    out.extend_from_slice(line);
                    out.push(b'\t');
                    out.extend_from_slice(final_seq);
                    out.push(b'\n');
                    continue;
                }

                if !cfg.tab {
                    out.push(b'>');
                }
                if cfg.name_only {
                    if let Some(nm) = get_col(line, 4) {
                        out.extend_from_slice(nm);
                    }
                } else {
                    if cfg.name {
                        if let Some(nm) = get_col(line, 4) {
                            out.extend_from_slice(nm);
                            out.extend_from_slice(b"::");
                        }
                    }
                    out.extend_from_slice(chroms.name(r.chrom));
                    out.push(b':');
                    push_u64(&mut out, r.start);
                    out.push(b'-');
                    push_u64(&mut out, r.end);
                }
                if cfg.stranded {
                    let st_ch = match r.strand() {
                        STRAND_PLUS => b'+',
                        STRAND_MINUS => b'-',
                        _ => b'.',
                    };
                    if r.strand() == STRAND_PLUS || r.strand() == STRAND_MINUS {
                        out.push(b'(');
                        out.push(st_ch);
                        out.push(b')');
                    }
                }
                if cfg.tab {
                    out.push(b'\t');
                } else {
                    out.push(b'\n');
                }
                out.extend_from_slice(final_seq);
                out.push(b'\n');
            }
            out
        })
        .collect();

        for ch in chunks {
            if !ch.is_empty() {
                writer.write_all(&ch)?;
            }
        }
    }
    writer.flush()
}
