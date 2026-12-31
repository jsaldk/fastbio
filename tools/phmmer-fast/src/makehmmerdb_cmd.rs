/// Fast binary DNA database builder (`makehmmerdb`).
use std::fs::File;
use std::io::{BufWriter, Write};

use crate::fasta::read_fasta_compact_dna;

pub const HDB_MAGIC: &[u8; 8] = b"PFHDB001";

pub fn print_help() {
    println!(
        "# makehmmerdb :: build a binary-formatted DNA database from a sequence file\n\
         # phmmer-fast 0.3.0 (clean-room HMMER 3.4 compatible)\n\
         Usage: makehmmerdb [options] <seqfile> <binaryfile>\n\n\
         Options:\n\
         \x20 -h               : show brief help on version and usage\n\
         \x20 --informat <s>   : specify input sequence format\n\
         \x20 --bin_length <n> : bin length  [256]\n\
         \x20 --sa_freq <n>    : suffix array sample rate  [8]\n\
         \x20 --block_size <n> : block size in Mbases  [50]"
    );
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut bin_length: u32 = 256;
    let mut sa_freq: u32 = 8;
    let mut block_size: u32 = 50;
    let mut pos = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            "--informat" | "--device" | "--simd" | "--cpu" => {
                i += 1;
            }
            "--bin_length" => {
                i += 1;
                if i < args.len() {
                    bin_length = args[i].parse().unwrap_or(256);
                }
            }
            "--sa_freq" => {
                i += 1;
                if i < args.len() {
                    sa_freq = args[i].parse().unwrap_or(8);
                }
            }
            "--block_size" => {
                i += 1;
                if i < args.len() {
                    block_size = args[i].parse().unwrap_or(50);
                }
            }
            s if s.starts_with('-') && s.len() > 1 => {
                if !s.contains('=') {
                    return Err(format!("unknown option '{s}'"));
                }
            }
            _ => pos.push(a.clone()),
        }
        i += 1;
    }

    if pos.len() != 2 {
        return Err("Usage: makehmmerdb [options] <seqfile> <binaryfile>".to_string());
    }
    let seq_path = &pos[0];
    let out_path = &pos[1];

    let db = read_fasta_compact_dna(seq_path, false, 1)
        .map_err(|e| format!("failed to read DNA FASTA {seq_path}: {e}"))?;

    let file = File::create(out_path)
        .map_err(|e| format!("cannot create {out_path}: {e}"))?;
    let mut w = BufWriter::with_capacity(1 << 18, file);

    w.write_all(HDB_MAGIC).map_err(|e| e.to_string())?;
    w.write_all(&bin_length.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&sa_freq.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&block_size.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&(db.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&(db.seqs_flat.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;

    for idx in 0..db.len() {
        let nb = db.name_bytes(idx);
        let db_desc = db.desc_bytes(idx);
        w.write_all(&(nb.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(nb).map_err(|e| e.to_string())?;
        w.write_all(&(db_desc.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(db_desc).map_err(|e| e.to_string())?;
        w.write_all(&db.offsets[idx].to_le_bytes()).map_err(|e| e.to_string())?;
    }
    w.write_all(&db.offsets[db.len()].to_le_bytes()).map_err(|e| e.to_string())?;

    // Stream nibble-packed DNA (2 bases/byte) in fixed 64 KiB chunks (zero full-DB packed Vec).
    let mut pack_buf = [0u8; 65_536];
    let seqs = &db.seqs_flat;
    let mut off = 0usize;
    while off < seqs.len() {
        let end = (off + pack_buf.len() * 2).min(seqs.len());
        let mut out_n = 0usize;
        let mut p = off;
        while p + 1 < end {
            pack_buf[out_n] = (seqs[p] & 0x0f) | ((seqs[p + 1] & 0x0f) << 4);
            out_n += 1;
            p += 2;
        }
        if p < end {
            pack_buf[out_n] = seqs[p] & 0x0f;
            out_n += 1;
        }
        w.write_all(&pack_buf[..out_n]).map_err(|e| e.to_string())?;
        off = end;
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}
