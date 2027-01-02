// MIT, see LICENSE. Use the existing Rust codecs with the new per-row matcher.
#![allow(dead_code)]
#[path = "../../tools/sga-fast/src/gzip.rs"]
mod gzip;
#[path = "../../tools/sga-fast/src/seqio.rs"]
mod seqio;

use seqio::SeqRecord;
use std::io::Write;

fn bucket(data: &[u8], mask: usize) -> usize {
    let v = u64::from_le_bytes(data[..8].try_into().unwrap());
    (v.wrapping_mul(0x9e3779b97f4a7c15) >> 24) as usize & mask
}

// Match the Blood formatter's direct byte appends for the hot integer fields.
#[inline]
fn field(out: &mut Vec<u8>, mut number: usize) {
    let mut buf = [0u8; 20];
    let mut start = buf.len();
    loop {
        start -= 1;
        buf[start] = b'0' + (number % 10) as u8;
        number /= 10;
        if number == 0 { break; }
    }
    out.push(b' ');
    out.extend_from_slice(&buf[start..]);
}

fn overlap(rows: &[SeqRecord], path: &str, m: usize) -> Vec<u8> {
    let n = rows.len();
    let mut raw = Vec::new();
    writeln!(raw, "HT\tVN:i:1\tER:f:0.000000\tOL:i:{m}\tIN:Z:{path}\tCN:i:0\tTE:i:0").unwrap();
    let mut data = Vec::with_capacity(n * 2);
    for r in rows {
        raw.extend_from_slice(b"VT\t");
        raw.extend_from_slice(&r.id);
        raw.push(b'\t');
        raw.extend_from_slice(&r.seq);
        raw.push(b'\n');
        data.push(r.seq.iter().map(|&c| seqio::base_code(c)).collect::<Vec<_>>());
    }
    for i in 0..n {
        let rev = data[i].iter().rev().map(|&c| if c == 4 { 4 } else { 3 - c }).collect();
        data.push(rev);
    }
    let mut out = gzip::compress_gzip_member(&raw);
    raw.clear();
    let cap = (n * 4).max(1024).next_power_of_two();
    let mut first = vec![n * 2; cap];
    let mut next = vec![n * 2; n * 2];
    for (id, word) in data.iter().enumerate() {
        if word.len() >= m && !word[..m].contains(&4) {
            let key = bucket(word, cap - 1);
            next[id] = first[key];
            first[key] = id;
        }
    }
    let mut pending = 0;
    let mut edges = Vec::new();
    for q in 0..n {
        edges.clear();
        let width = data[q].len();
        if width < m { continue; }
        for source in [q, q + n] {
            let src = &data[source];
            for pos in 0..=width - m {
                let suffix = &src[pos..];
                let mut id = first[bucket(suffix, cap - 1)];
                while id < 2 * n {
                    let idx = id;
                    id = next[idx];
                    if source >= n && idx >= n { continue; }
                    let target = if idx < n { idx } else { idx - n };
                    let mode = if source >= n { 2 } else { usize::from(idx >= n) };
                    if target == q || (mode != 0 && target <= q) { continue; }
                    if data[idx].starts_with(suffix) { edges.push((target, mode, pos)); }
                }
            }
        }
        edges.sort_unstable();
        for &(target, mode, pos) in &edges {
            let len = width - pos;
            let other = data[target].len();
            let (a, b) = if mode == 2 { (0, len - 1) } else { (pos, width - 1) };
            let (c, d) = if mode == 1 { (other - len, other - 1) } else { (0, len - 1) };
            raw.extend_from_slice(b"ED\t");
            raw.extend_from_slice(&rows[q].id);
            raw.push(b' ');
            raw.extend_from_slice(&rows[target].id);
            for value in [a, b, width, c, d, other] {
                field(&mut raw, value);
            }
            raw.extend_from_slice(if mode == 0 { b" 0 0\n" } else { b" 1 0\n" });
            pending += 1;
            if pending == 32768 {
                out.extend(gzip::compress_gzip_member(&raw));
                raw.clear();
                pending = 0;
            }
        }
    }
    if pending > 0 { out.extend(gzip::compress_gzip_member(&raw)); }
    out
}

fn main() {
    let mut args = std::env::args().skip(1);
    assert_eq!(args.next().as_deref(), Some("overlap"));
    let mut m = 45usize;
    let mut file = String::new();
    while let Some(s) = args.next() {
        match s.as_str() {
            "-m" | "--min-overlap" => m = args.next().unwrap().parse().unwrap(),
            "-t" | "--threads" => assert_eq!(args.next().as_deref(), Some("1")),
            "--exact" | "-x" | "--exhaustive" => {},
            _ => { assert!(!s.starts_with('-') && file.is_empty()); file = s; }
        }
    }
    assert!(!file.is_empty());
    let output = format!("{}.asqg.gz", seqio::default_prefix(&file));
    assert_ne!(file, output);
    let inputs = seqio::read_records(&file).unwrap();
    std::fs::write(output, overlap(&inputs, &file, m.max(15))).unwrap();
}
