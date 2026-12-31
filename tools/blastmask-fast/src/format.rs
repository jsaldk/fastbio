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

/// Format header line respecting `-parse_seqids`.
/// When `-parse_seqids` is false, NCBI BLAST+ prints the raw FASTA header verbatim after `>`.
/// When `-parse_seqids` is true, simple IDs without `|` get `lcl|` prefix (and segmasker
/// appends ` unnamed protein product` when there is no description; dustmasker appends a space).
fn write_header<W: Write>(
    w: &mut W,
    hdr: &[u8],
    parse_seqids: bool,
    program: Program,
) -> io::Result<()> {
    w.write_all(b">")?;
    if !parse_seqids {
        w.write_all(hdr)?;
        return Ok(());
    }
    // Split first whitespace token (seqid) and optional description
    let sp = hdr.iter().position(|&b| b == b' ' || b == b'\t');
    let (id, desc) = match sp {
        Some(idx) => (&hdr[..idx], Some(&hdr[idx + 1..])),
        None => (hdr, None),
    };
    let has_bar = id.contains(&b'|');
    if !has_bar {
        w.write_all(b"lcl|")?;
    }
    w.write_all(id)?;
    match desc {
        Some(d) => {
            w.write_all(b" ")?;
            w.write_all(d)?;
        }
        None => match program {
            Program::Segmasker => w.write_all(b" unnamed protein product")?,
            Program::Dustmasker => w.write_all(b" ")?,
        },
    }
    Ok(())
}

/// Format float matching NCBI C++ `ostream` default formatting (e.g. `2.0` -> `"2"`, `2.2` -> `"2.2"`).
fn format_ncbi_float(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

pub fn write_results<W: Write>(
    w: &mut W,
    arena: &FastaArena,
    masks: &[Vec<(u32, u32)>],
    cfg: &Config,
    simd_level: SimdLevel,
) -> io::Result<()> {
    match cfg.outfmt {
        OutFmt::Interval => write_interval(w, arena, masks, cfg),
        OutFmt::Fasta => write_fasta(w, arena, masks, cfg, simd_level),
        OutFmt::Acclist => write_acclist(w, arena, masks, cfg),
        OutFmt::MaskInfoAsn1Text => write_maskinfo_asn1(w, arena, masks, cfg),
        OutFmt::SeqLocAsn1Text => write_seqloc_asn1(w, arena, masks, cfg),
    }
}

fn write_interval<W: Write>(
    w: &mut W,
    arena: &FastaArena,
    masks: &[Vec<(u32, u32)>],
    cfg: &Config,
) -> io::Result<()> {
    let mut buf = Vec::with_capacity(1 << 20);
    for (idx, ivs) in masks.iter().enumerate().take(arena.len()) {
        write_header(&mut buf, arena.header(idx), cfg.parse_seqids, cfg.program)?;
        buf.push(b'\n');
        for &(from, to) in ivs {
            push_u32(&mut buf, from);
            buf.extend_from_slice(b" - ");
            push_u32(&mut buf, to);
            buf.push(b'\n');
        }
        if buf.len() >= (1 << 19) {
            w.write_all(&buf)?;
            buf.clear();
        }
    }
    if !buf.is_empty() {
        w.write_all(&buf)?;
    }
    Ok(())
}

fn write_fasta<W: Write>(
    w: &mut W,
    arena: &FastaArena,
    masks: &[Vec<(u32, u32)>],
    cfg: &Config,
    simd_level: SimdLevel,
) -> io::Result<()> {
    let is_dna = cfg.program == Program::Dustmasker;
    let mut seq_buf = Vec::with_capacity(4096);
    let mut out_buf = Vec::with_capacity(1 << 20);

    for (idx, ivs) in masks.iter().enumerate().take(arena.len()) {
        write_header(&mut out_buf, arena.header(idx), cfg.parse_seqids, cfg.program)?;
        out_buf.push(b'\n');

        let seq = arena.seq(idx);
        let len = seq.len();
        if seq_buf.len() < len {
            seq_buf.reserve(len - seq_buf.len());
        }
        unsafe { seq_buf.set_len(len); }
        simd::normalize_upper(seq, &mut seq_buf, is_dna, simd_level);

        // Lowercase masked ranges using exact BLAST+ streaming interval cursor semantics
        // (matching CMaskWriterFasta even when SEG emits overlapping or out-of-order intervals),
        // jumping directly across unmasked spans instead of scanning every residue.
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

        // Emit 60-character wrapped lines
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
        if out_buf.len() >= (1 << 19) {
            w.write_all(&out_buf)?;
            out_buf.clear();
        }
    }
    if !out_buf.is_empty() {
        w.write_all(&out_buf)?;
    }
    Ok(())
}

fn write_acclist<W: Write>(
    w: &mut W,
    arena: &FastaArena,
    masks: &[Vec<(u32, u32)>],
    cfg: &Config,
) -> io::Result<()> {
    let mut buf = Vec::with_capacity(1 << 20);
    for (idx, ivs) in masks.iter().enumerate().take(arena.len()) {
        if ivs.is_empty() {
            continue;
        }
        let hdr = arena.header(idx);
        for &(from, to) in ivs {
            write_header(&mut buf, hdr, cfg.parse_seqids, cfg.program)?;
            buf.push(b'\t');
            push_u32(&mut buf, from);
            buf.push(b'\t');
            push_u32(&mut buf, to);
            buf.push(b'\n');
        }
        if buf.len() >= (1 << 19) {
            w.write_all(&buf)?;
            buf.clear();
        }
    }
    if !buf.is_empty() {
        w.write_all(&buf)?;
    }
    Ok(())
}

fn write_maskinfo_asn1<W: Write>(
    w: &mut W,
    arena: &FastaArena,
    masks: &[Vec<(u32, u32)>],
    cfg: &Config,
) -> io::Result<()> {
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
    writeln!(w, "    masks {{")?;

    let non_empty: Vec<usize> = (0..arena.len())
        .filter(|&idx| !masks[idx].is_empty())
        .collect();

    for (pos, &idx) in non_empty.iter().enumerate() {
        let local_id = idx + 1;
        let comma = if pos + 1 < non_empty.len() { "," } else { "" };
        let ivs = &masks[idx];
        if ivs.len() == 1 {
            let (from, to) = ivs[0];
            writeln!(w, "      int {{")?;
            writeln!(w, "        from {from},")?;
            writeln!(w, "        to {to},")?;
            writeln!(w, "        id local id {local_id}")?;
            writeln!(w, "      }}{comma}")?;
        } else {
            writeln!(w, "      packed-int {{")?;
            for (k, &(from, to)) in ivs.iter().enumerate() {
                let ic = if k + 1 < ivs.len() { "," } else { "" };
                writeln!(w, "        {{")?;
                writeln!(w, "          from {from},")?;
                writeln!(w, "          to {to},")?;
                writeln!(w, "          id local id {local_id}")?;
                writeln!(w, "        }}{ic}")?;
            }
            writeln!(w, "      }}{comma}")?;
        }
    }

    writeln!(w, "    }},")?;
    writeln!(w, "    more FALSE")?;
    writeln!(w, "  }}")?;
    writeln!(w, "}}")?;
    Ok(())
}

fn write_seqloc_asn1<W: Write>(
    w: &mut W,
    arena: &FastaArena,
    masks: &[Vec<(u32, u32)>],
    cfg: &Config,
) -> io::Result<()> {
    let _ = cfg;
    for (idx, ivs) in masks.iter().enumerate().take(arena.len()) {
        if ivs.is_empty() {
            continue;
        }
        let local_id = idx + 1;
        if ivs.len() == 1 {
            let (from, to) = ivs[0];
            writeln!(w, "Seq-loc ::= int {{")?;
            writeln!(w, "  from {from},")?;
            writeln!(w, "  to {to},")?;
            writeln!(w, "  id local id {local_id}")?;
            writeln!(w, "}}")?;
        } else {
            writeln!(w, "Seq-loc ::= packed-int {{")?;
            for (k, &(from, to)) in ivs.iter().enumerate() {
                let ic = if k + 1 < ivs.len() { "," } else { "" };
                writeln!(w, "  {{")?;
                writeln!(w, "    from {from},")?;
                writeln!(w, "    to {to},")?;
                writeln!(w, "    id local id {local_id}")?;
                writeln!(w, "  }}{ic}")?;
            }
            writeln!(w, "}}")?;
        }
    }
    Ok(())
}

#[cfg(not(feature = "blood-backport"))]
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

#[cfg(feature = "blood-backport")]
mod packed_decimal {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../shared/packed_decimal.rs"));
}

#[cfg(feature = "blood-backport")]
#[inline]
fn push_u32(buf: &mut Vec<u8>, v: u32) {
    packed_decimal::push_u64(buf, v as u64);
}

#[cfg(all(test, feature = "blood-backport"))]
#[test]
fn packed_output_matches_display() {
    let mut bytes = vec![b'#'];
    for n in [0, 9, 10, 99, 100, 99_999_999, 100_000_000, u32::MAX] {
        bytes.truncate(1);
        push_u32(&mut bytes, n);
        assert_eq!(bytes, format!("#{n}").as_bytes());
    }
}
