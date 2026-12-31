//! Exact NCBI BLAST+ 2.9.0 `windowmasker` Pass 2 output formatters:
//!   - `interval`
//!   - `fasta` (60-char wrap, uppercase unmasked / lowercase masked)
//!   - `acclist`
//!   - `maskinfo_asn1_text`
//!   - `seqloc_asn1_text`

use crate::cli::{Config, OutFmt};
use crate::fasta::FastaArena;
use crate::simd::{self, SimdLevel};
use std::io::{self, Write};

fn write_header<W: Write>(w: &mut W, hdr: &[u8], parse_seqids: bool) -> io::Result<()> {
    w.write_all(b">")?;
    if !parse_seqids {
        w.write_all(hdr)?;
        return Ok(());
    }
    let sp = hdr.iter().position(|&b| b == b' ' || b == b'\t');
    let (id, desc) = match sp {
        Some(idx) => (&hdr[..idx], Some(&hdr[idx + 1..])),
        None => (hdr, None),
    };
    if !id.contains(&b'|') {
        w.write_all(b"lcl|")?;
    }
    w.write_all(id)?;
    match desc {
        Some(d) => {
            w.write_all(b" ")?;
            w.write_all(d)?;
        }
        None => {
            w.write_all(b" ")?;
        }
    }
    Ok(())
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
        OutFmt::MaskInfoAsn1Text => write_maskinfo_asn1(w, arena, masks),
        OutFmt::SeqLocAsn1Text => write_seqloc_asn1(w, arena, masks),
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
        write_header(&mut buf, arena.header(idx), cfg.parse_seqids)?;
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
    let mut seq_buf = Vec::with_capacity(4096);
    let mut out_buf = Vec::with_capacity(1 << 20);

    for (idx, ivs) in masks.iter().enumerate().take(arena.len()) {
        write_header(&mut out_buf, arena.header(idx), cfg.parse_seqids)?;
        out_buf.push(b'\n');

        let seq = arena.seq(idx);
        let len = seq.len();
        seq_buf.resize(len, 0);
        simd::normalize_upper(seq, &mut seq_buf, simd_level);

        for &(from, to) in ivs {
            let s = (from as usize).min(len);
            let e = ((to as usize) + 1).min(len);
            for b in &mut seq_buf[s..e] {
                if *b >= b'A' && *b <= b'Z' {
                    *b += 32;
                }
            }
        }

        let mut p = 0usize;
        while p < len {
            let end = (p + 60).min(len);
            out_buf.extend_from_slice(&seq_buf[p..end]);
            out_buf.push(b'\n');
            p = end;
            if out_buf.len() >= (1 << 19) {
                w.write_all(&out_buf)?;
                out_buf.clear();
            }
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
            write_header(&mut buf, hdr, cfg.parse_seqids)?;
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
) -> io::Result<()> {
    writeln!(w, "Blast-db-mask-info ::= {{")?;
    writeln!(w, "  algo-id 3,")?;
    writeln!(w, "  algo-program windowmasker,")?;
    writeln!(w, "  algo-options \"\",")?;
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
) -> io::Result<()> {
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
