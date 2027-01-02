//! Exact NCBI BLAST+ 2.9.0 output formatters:
//!   - `interval`
//!   - `fasta` (60-char wrap, uppercase unmasked / lowercase masked)
//!   - `acclist`
//!   - `maskinfo_asn1_text`
//!   - `seqloc_asn1_text`

use crate::cli::{Config, OutFmt, Program};
use crate::fasta::FastaArena;
use crate::simd::{self, SimdLevel};
use std::io::{self, Write};

/// Reusable scratch buffer for batch formatting.
pub struct FormatScratch {
    pub seq_buf: Vec<u8>,
}

impl FormatScratch {
    pub fn new() -> Self {
        Self {
            seq_buf: Vec::with_capacity(4096),
        }
    }
}

impl Default for FormatScratch {
    fn default() -> Self {
        Self::new()
    }
}

/// Format header line respecting `-parse_seqids`.
#[inline]
fn push_header(buf: &mut Vec<u8>, hdr: &[u8], parse_seqids: bool, program: Program) {
    buf.push(b'>');
    if !parse_seqids {
        buf.extend_from_slice(hdr);
        return;
    }
    let sp = hdr.iter().position(|&b| b == b' ' || b == b'\t');
    let (id, desc) = match sp {
        Some(idx) => (&hdr[..idx], Some(&hdr[idx + 1..])),
        None => (hdr, None),
    };
    if !id.contains(&b'|') {
        buf.extend_from_slice(b"lcl|");
    }
    buf.extend_from_slice(id);
    match desc {
        Some(d) => {
            buf.push(b' ');
            buf.extend_from_slice(d);
        }
        None => match program {
            Program::Segmasker => buf.extend_from_slice(b" unnamed protein product"),
            Program::Dustmasker => buf.push(b' '),
        },
    }
}

/// Format float matching NCBI C++ `ostream` default formatting (e.g. `2.0` -> `"2"`, `2.2` -> `"2.2"`).
fn format_ncbi_float(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

/// Write the opening header for formats that require a document wrapper (`maskinfo_asn1_text`).
pub fn write_stream_header<W: Write>(w: &mut W, cfg: &Config) -> io::Result<()> {
    if cfg.outfmt != OutFmt::MaskInfoAsn1Text {
        return Ok(());
    }
    let (algo_id, algo_prog, algo_opts) = match cfg.program {
        Program::Segmasker => (
            1,
            "seg",
            format!(
                "window={}; locut={}; hicut={}",
                cfg.seg_window,
                format_ncbi_float(cfg.seg_locut),
                format_ncbi_float(cfg.seg_hicut)
            ),
        ),
        Program::Dustmasker => (
            2,
            "dust",
            format!(
                "window={}; level={}; linker={}",
                cfg.dust_window, cfg.dust_level, cfg.dust_linker
            ),
        ),
    };
    writeln!(w, "Blast-db-mask-info ::= {{")?;
    writeln!(w, "  algo-id {algo_id},")?;
    writeln!(w, "  algo-program {algo_prog},")?;
    writeln!(w, "  algo-options \"{algo_opts}\",")?;
    writeln!(w, "  masks {{")?;
    writeln!(w, "    masks {{")
}

/// Write the closing footer for formats that require a document wrapper (`maskinfo_asn1_text`).
pub fn write_stream_footer<W: Write>(
    w: &mut W,
    cfg: &Config,
    emitted_any_mask: bool,
) -> io::Result<()> {
    if cfg.outfmt != OutFmt::MaskInfoAsn1Text {
        return Ok(());
    }
    if emitted_any_mask {
        w.write_all(b"\n")?;
    }
    writeln!(w, "    }},")?;
    writeln!(w, "    more FALSE")?;
    writeln!(w, "  }}")?;
    writeln!(w, "}}")
}

/// Format one record's masked output into `out_buf`.
/// For `OutFmt::MaskInfoAsn1Text`, caller manages comma separation via `emitted_in_buf`:
/// records are separated by `,\n` with NO trailing newline on the last record.
#[allow(clippy::too_many_arguments)]
pub fn format_one_record(
    out_buf: &mut Vec<u8>,
    hdr: &[u8],
    seq: &[u8],
    ivs: &[(u32, u32)],
    global_idx: usize,
    cfg: &Config,
    simd_level: SimdLevel,
    scratch: &mut FormatScratch,
    emitted_in_buf: &mut bool,
) {
    match cfg.outfmt {
        OutFmt::Interval => {
            push_header(out_buf, hdr, cfg.parse_seqids, cfg.program);
            out_buf.push(b'\n');
            for &(from, to) in ivs {
                push_u32(out_buf, from);
                out_buf.extend_from_slice(b" - ");
                push_u32(out_buf, to);
                out_buf.push(b'\n');
            }
        }
        OutFmt::Fasta => {
            let is_dna = cfg.program == Program::Dustmasker;
            push_header(out_buf, hdr, cfg.parse_seqids, cfg.program);
            out_buf.push(b'\n');

            let len = seq.len();
            if scratch.seq_buf.len() < len {
                scratch.seq_buf.reserve(len - scratch.seq_buf.len());
            }
            unsafe {
                scratch.seq_buf.set_len(len);
            }
            let seq_buf = &mut scratch.seq_buf[..len];
            simd::normalize_upper(seq, seq_buf, is_dna, simd_level);

            if !ivs.is_empty() && len > 0 {
                let mut pos = 0usize;
                for &(from_u32, to_u32) in ivs {
                    if pos >= len {
                        break;
                    }
                    let from = from_u32 as usize;
                    let to = to_u32 as usize;
                    if pos > to {
                        pos += 1;
                        continue;
                    }
                    let start = from.max(pos);
                    let end = to.min(len - 1);
                    if start <= end {
                        for b in &mut seq_buf[start..=end] {
                            if *b >= b'A' && *b <= b'Z' {
                                *b += 32;
                            }
                        }
                    }
                    pos = to.saturating_add(1);
                }
            }

            let mut chunks = seq_buf.chunks_exact(60);
            for line in &mut chunks {
                out_buf.extend_from_slice(line);
                out_buf.push(b'\n');
            }
            let rem = chunks.remainder();
            if !rem.is_empty() {
                out_buf.extend_from_slice(rem);
                out_buf.push(b'\n');
            }
        }
        OutFmt::Acclist => {
            for &(from, to) in ivs {
                push_header(out_buf, hdr, cfg.parse_seqids, cfg.program);
                out_buf.push(b'\t');
                push_u32(out_buf, from);
                out_buf.push(b'\t');
                push_u32(out_buf, to);
                out_buf.push(b'\n');
            }
        }
        OutFmt::MaskInfoAsn1Text => {
            if ivs.is_empty() {
                return;
            }
            if *emitted_in_buf {
                out_buf.extend_from_slice(b",\n");
            }
            *emitted_in_buf = true;
            let local_id = global_idx + 1;
            if ivs.len() == 1 {
                let (from, to) = ivs[0];
                out_buf.extend_from_slice(b"      int {\n        from ");
                push_u32(out_buf, from);
                out_buf.extend_from_slice(b",\n        to ");
                push_u32(out_buf, to);
                out_buf.extend_from_slice(b",\n        id local id ");
                push_usize(out_buf, local_id);
                out_buf.extend_from_slice(b"\n      }");
            } else {
                out_buf.extend_from_slice(b"      packed-int {\n");
                for (k, &(from, to)) in ivs.iter().enumerate() {
                    out_buf.extend_from_slice(b"        {\n          from ");
                    push_u32(out_buf, from);
                    out_buf.extend_from_slice(b",\n          to ");
                    push_u32(out_buf, to);
                    out_buf.extend_from_slice(b",\n          id local id ");
                    push_usize(out_buf, local_id);
                    if k + 1 < ivs.len() {
                        out_buf.extend_from_slice(b"\n        },\n");
                    } else {
                        out_buf.extend_from_slice(b"\n        }\n");
                    }
                }
                out_buf.extend_from_slice(b"      }");
            }
        }
        OutFmt::SeqLocAsn1Text => {
            if ivs.is_empty() {
                return;
            }
            let local_id = global_idx + 1;
            if ivs.len() == 1 {
                let (from, to) = ivs[0];
                out_buf.extend_from_slice(b"Seq-loc ::= int {\n  from ");
                push_u32(out_buf, from);
                out_buf.extend_from_slice(b",\n  to ");
                push_u32(out_buf, to);
                out_buf.extend_from_slice(b",\n  id local id ");
                push_usize(out_buf, local_id);
                out_buf.extend_from_slice(b"\n}\n");
            } else {
                out_buf.extend_from_slice(b"Seq-loc ::= packed-int {\n");
                for (k, &(from, to)) in ivs.iter().enumerate() {
                    out_buf.extend_from_slice(b"  {\n    from ");
                    push_u32(out_buf, from);
                    out_buf.extend_from_slice(b",\n    to ");
                    push_u32(out_buf, to);
                    out_buf.extend_from_slice(b",\n    id local id ");
                    push_usize(out_buf, local_id);
                    if k + 1 < ivs.len() {
                        out_buf.extend_from_slice(b"\n  },\n");
                    } else {
                        out_buf.extend_from_slice(b"\n  }\n");
                    }
                }
                out_buf.extend_from_slice(b"}\n");
            }
        }
    }
}

/// Write a formatted batch buffer to `w`, handling `maskinfo_asn1_text` cross-batch commas.
pub fn write_formatted_chunk<W: Write>(
    w: &mut W,
    chunk: &[u8],
    cfg: &Config,
    emitted_any_mask: &mut bool,
) -> io::Result<()> {
    if chunk.is_empty() {
        return Ok(());
    }
    if cfg.outfmt == OutFmt::MaskInfoAsn1Text {
        if *emitted_any_mask {
            w.write_all(b",\n")?;
        }
        *emitted_any_mask = true;
    }
    w.write_all(chunk)
}

pub fn write_results<W: Write>(
    w: &mut W,
    arena: &FastaArena,
    masks: &[Vec<(u32, u32)>],
    cfg: &Config,
    simd_level: SimdLevel,
) -> io::Result<()> {
    write_stream_header(w, cfg)?;
    let mut out_buf = Vec::with_capacity(1 << 20);
    let mut scratch = FormatScratch::new();
    let mut emitted_any = false;
    let mut emitted_in_buf = false;

    for (idx, ivs) in masks.iter().enumerate().take(arena.len()) {
        format_one_record(
            &mut out_buf,
            arena.header(idx),
            arena.seq(idx),
            ivs,
            idx,
            cfg,
            simd_level,
            &mut scratch,
            &mut emitted_in_buf,
        );
        if out_buf.len() >= (1 << 19) {
            write_formatted_chunk(w, &out_buf, cfg, &mut emitted_any)?;
            out_buf.clear();
            emitted_in_buf = false;
        }
    }
    if !out_buf.is_empty() {
        write_formatted_chunk(w, &out_buf, cfg, &mut emitted_any)?;
    }
    write_stream_footer(w, cfg, emitted_any)?;
    w.flush()
}

#[inline]
fn push_u32(buf: &mut Vec<u8>, mut v: u32) {
    if v == 0 {
        buf.push(b'0');
        return;
    }
    let mut tmp = [0u8; 10];
    let mut n = 0usize;
    while v > 0 {
        tmp[n] = b'0' + (v % 10) as u8;
        v /= 10;
        n += 1;
    }
    while n > 0 {
        n -= 1;
        buf.push(tmp[n]);
    }
}

#[inline]
fn push_usize(buf: &mut Vec<u8>, mut v: usize) {
    if v == 0 {
        buf.push(b'0');
        return;
    }
    let mut tmp = [0u8; 20];
    let mut n = 0usize;
    while v > 0 {
        tmp[n] = b'0' + (v % 10) as u8;
        v /= 10;
        n += 1;
    }
    while n > 0 {
        n -= 1;
        buf.push(tmp[n]);
    }
}
