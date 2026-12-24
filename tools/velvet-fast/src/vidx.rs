//! Binary `.vidx` sidecar persistence for velvet-fast (`velveth` -> `velvetg`).

use crate::graph::{FlatKmer, KmerEntry, KmerTable};
use crate::seqio::ReadSet;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

const VIDX_MAGIC: &[u8; 8] = b"VFIDX001";
const VIDX_VERSION: u32 = 1;

pub struct VidxData {
    pub k: u32,
    pub strand_specific: bool,
    pub kmers: Vec<FlatKmer>,
    pub reads: ReadSet,
}

fn write_u32(w: &mut impl Write, v: u32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}

fn write_u64(w: &mut impl Write, v: u64) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}

fn read_u32(r: &mut impl Read) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}

pub fn save_vidx(path: &Path, table: Option<&KmerTable>, reads: &ReadSet, k: u32, strand_specific: bool) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("cannot create '{}': {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, f);

    w.write_all(VIDX_MAGIC).map_err(|e| e.to_string())?;
    write_u32(&mut w, VIDX_VERSION)?;
    write_u32(&mut w, k)?;
    write_u32(&mut w, if strand_specific { 1 } else { 0 })?;

    let flat = table.map(|t| t.to_sorted_vec()).unwrap_or_default();
    write_u64(&mut w, flat.len() as u64)?;
    for rec in &flat {
        write_u64(&mut w, rec.key)?;
        write_u32(&mut w, rec.entry.count)?;
        w.write_all(&rec.entry.edge_cov).map_err(|e| e.to_string())?;
    }

    // Store read metadata + packed 2-bit-ish base codes only if paired/long reads exist
    // (needed for scaffolding) OR if k-mers were not hashed yet (-noHash).
    let has_paired = reads.is_mate2.iter().any(|&m| m);
    let store_reads = has_paired || table.is_none();
    write_u32(&mut w, if store_reads { 1 } else { 0 })?;
    if store_reads {
        write_u64(&mut w, reads.len() as u64)?;
        write_u64(&mut w, reads.codes.len() as u64)?;
        write_u64(&mut w, reads.valid_bases)?;
        for &o in &reads.offsets {
            write_u64(&mut w, o)?;
        }
        w.write_all(&reads.categories).map_err(|e| e.to_string())?;
        let m2_bytes: Vec<u8> = reads.is_mate2.iter().map(|&b| if b { 1 } else { 0 }).collect();
        w.write_all(&m2_bytes).map_err(|e| e.to_string())?;
        w.write_all(&reads.codes).map_err(|e| e.to_string())?;
    }

    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

pub fn load_vidx(path: &Path) -> Result<VidxData, String> {
    let f = File::open(path).map_err(|e| format!("cannot open '{}': {e}", path.display()))?;
    let mut r = BufReader::with_capacity(1 << 20, f);

    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != VIDX_MAGIC {
        return Err(format!("invalid vidx magic in '{}'", path.display()));
    }
    let ver = read_u32(&mut r)?;
    if ver != VIDX_VERSION {
        return Err(format!("unsupported vidx version {ver}"));
    }
    let k = read_u32(&mut r)?;
    let strand_specific = read_u32(&mut r)? != 0;

    let n_kmers = read_u64(&mut r)? as usize;
    let mut kmers = Vec::with_capacity(n_kmers);
    for _ in 0..n_kmers {
        let key = read_u64(&mut r)?;
        let count = read_u32(&mut r)?;
        let mut edge_cov = [0u8; 8];
        r.read_exact(&mut edge_cov).map_err(|e| e.to_string())?;
        kmers.push(FlatKmer {
            key,
            entry: KmerEntry { count, edge_cov },
        });
    }

    let has_reads = read_u32(&mut r)? != 0;
    let reads = if has_reads {
        let n_reads = read_u64(&mut r)? as usize;
        let codes_len = read_u64(&mut r)? as usize;
        let valid_bases = read_u64(&mut r)?;
        let mut offsets = Vec::with_capacity(n_reads + 1);
        for _ in 0..=n_reads {
            offsets.push(read_u64(&mut r)?);
        }
        let mut categories = vec![0u8; n_reads];
        r.read_exact(&mut categories).map_err(|e| e.to_string())?;
        let mut m2_bytes = vec![0u8; n_reads];
        r.read_exact(&mut m2_bytes).map_err(|e| e.to_string())?;
        let is_mate2 = m2_bytes.into_iter().map(|b| b != 0).collect();
        let mut codes = vec![0u8; codes_len];
        r.read_exact(&mut codes).map_err(|e| e.to_string())?;
        ReadSet {
            codes,
            offsets,
            categories,
            is_mate2,
            valid_bases,
        }
    } else {
        ReadSet::new()
    };

    Ok(VidxData {
        k,
        strand_specific,
        kmers,
        reads,
    })
}

/// Writes lightweight Velvet-compatible `Sequences` and `Roadmaps` placeholder metadata
/// so directory inspection tools see the standard Velvet artifacts alongside `velvet_fast.vidx`.
pub fn write_velvet_metadata(dir: &Path, k: u32, n_reads: usize, valid_bases: u64, n_kmers: usize, cmdline: &str) -> Result<(), String> {
    let seq_path = dir.join("Sequences");
    let mut sf = File::create(&seq_path).map_err(|e| e.to_string())?;
    writeln!(sf, ">velvet-fast sequences={n_reads} valid_bases={valid_bases}").map_err(|e| e.to_string())?;

    let rm_path = dir.join("Roadmaps");
    let mut rf = File::create(&rm_path).map_err(|e| e.to_string())?;
    writeln!(rf, "{n_reads}\t{k}\t{n_kmers}").map_err(|e| e.to_string())?;

    let log_path = dir.join("Log");
    let mut lf = File::create(&log_path).map_err(|e| e.to_string())?;
    writeln!(lf, "{cmdline}").map_err(|e| e.to_string())?;
    Ok(())
}
