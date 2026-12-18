//! Exact MUSCLE 5.3 FASTA I/O, nucleotide guessing, and dereplication.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use crate::hmm::MuscleRng;

#[derive(Clone, Debug)]
pub struct SeqRecord {
    pub label: String,
    pub seq: Vec<u8>,
}

/// Exact equivalent of `MultiSequence::LoadMFA(filename, stripGaps=true)`.
pub fn load_fasta(path: &Path) -> io::Result<Vec<SeqRecord>> {
    let f = File::open(path)?;
    let mut rdr = BufReader::with_capacity(1 << 20, f);
    let mut line = String::new();
    let mut records: Vec<SeqRecord> = Vec::new();
    let mut labels: HashSet<String> = HashSet::new();

    let mut cur_label: Option<String> = None;
    let mut cur_seq: Vec<u8> = Vec::new();

    let finish = |label_raw: String,
                  seq: Vec<u8>,
                  labels: &mut HashSet<String>,
                  records: &mut Vec<SeqRecord>| {
        let mut label = label_raw.clone();
        for i in 1..100u32 {
            if !labels.contains(&label) {
                break;
            }
            label = format!("{} dupelabel{}", label_raw, i);
        }
        labels.insert(label.clone());
        records.push(SeqRecord { label, seq });
    };

    loop {
        line.clear();
        let n = rdr.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        // Note: upstream FileBuffer::GetLine stops at '\n' (preserving '\r' if CRLF).
        let trimmed_nl = line.strip_suffix('\n').unwrap_or(&line);
        if cur_label.is_none() && trimmed_nl.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed_nl.strip_prefix('>') {
            if let Some(lbl) = cur_label.take() {
                finish(lbl, std::mem::take(&mut cur_seq), &mut labels, &mut records);
            }
            cur_label = Some(rest.to_string());
        } else {
            if cur_label.is_none() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Expected '>' in FASTA, got '{}'", trimmed_nl),
                ));
            }
            for &b in trimmed_nl.as_bytes() {
                if b.is_ascii_whitespace() || b == b'-' || b == b'.' {
                    continue;
                }
                cur_seq.push(b.to_ascii_uppercase());
            }
        }
    }
    if let Some(lbl) = cur_label.take() {
        finish(lbl, cur_seq, &mut labels, &mut records);
    }
    Ok(records)
}

/// Exact equivalent of `MultiSequence::GuessIsNucleo`.
pub fn guess_is_nucleo(seqs: &[SeqRecord], rng: &mut MuscleRng) -> bool {
    if seqs.is_empty() {
        return false;
    }
    let n = seqs.len() as u32;
    let mut nucleo_count = 0u32;
    for _ in 0..100 {
        let si = (rng.randu32() % n) as usize;
        let s = &seqs[si].seq;
        if s.is_empty() {
            continue;
        }
        let pos = (rng.randu32() % (s.len() as u32)) as usize;
        let c = s[pos].to_ascii_uppercase();
        if matches!(c, b'A' | b'C' | b'G' | b'T' | b'U') {
            nucleo_count += 1;
        }
    }
    nucleo_count > 75
}

pub struct DerepResult {
    pub unique: Vec<SeqRecord>,
    /// Representative label -> duplicate labels (in input order).
    pub rep_to_dupes: HashMap<String, Vec<String>>,
}

/// Exact equivalent of `Derep::Run` (case-insensitive sequence equality, preserving first occurrence).
pub fn derep(seqs: &[SeqRecord]) -> DerepResult {
    let mut map: HashMap<Vec<u8>, usize> = HashMap::with_capacity(seqs.len());
    let mut unique: Vec<SeqRecord> = Vec::with_capacity(seqs.len());
    let mut rep_to_dupes: HashMap<String, Vec<String>> = HashMap::new();

    for rec in seqs {
        let key: Vec<u8> = rec.seq.iter().map(|b| b.to_ascii_uppercase()).collect();
        if let Some(&uidx) = map.get(&key) {
            let rep_label = unique[uidx].label.clone();
            if rec.label != rep_label {
                rep_to_dupes.entry(rep_label).or_default().push(rec.label.clone());
            }
        } else {
            let uidx = unique.len();
            map.insert(key, uidx);
            unique.push(rec.clone());
        }
    }
    DerepResult { unique, rep_to_dupes }
}

/// Exact equivalent of `MultiSequence::WriteMFA` (80-column wrapping).
pub fn write_mfa<W: Write>(w: &mut W, seqs: &[SeqRecord]) -> io::Result<()> {
    for rec in seqs {
        if rec.seq.is_empty() {
            continue;
        }
        w.write_all(b">")?;
        w.write_all(rec.label.as_bytes())?;
        w.write_all(b"\n")?;
        for chunk in rec.seq.chunks(80) {
            w.write_all(chunk)?;
            w.write_all(b"\n")?;
        }
    }
    Ok(())
}

pub fn write_mfa_file(path: &Path, seqs: &[SeqRecord]) -> io::Result<()> {
    let f = File::create(path)?;
    let mut bw = BufWriter::with_capacity(1 << 20, f);
    write_mfa(&mut bw, seqs)?;
    bw.flush()
}
