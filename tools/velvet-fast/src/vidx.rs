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

/// Direct SoA `.vidx` load that avoids an intermediate `Vec<FlatKmer>` allocation in `velvetg`.
pub struct VidxSoaData {
    pub k: u32,
    pub strand_specific: bool,
    pub keys: Vec<u64>,
    pub counts: Vec<u32>,
    pub edges: Vec<u64>,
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

pub fn save_vidx(
    path: &Path,
    table: Option<&KmerTable>,
    reads: &ReadSet,
    k: u32,
    strand_specific: bool,
) -> Result<(), String> {
    let flat = table.map(|t| t.to_sorted_vec());
    save_vidx_flat(path, flat.as_deref(), reads, k, strand_specific)
}

/// Streams sorted shard vectors straight into `.vidx` without materializing a global `Vec<FlatKmer>`.
pub fn save_vidx_shards(
    path: &Path,
    shards: Option<Vec<Vec<FlatKmer>>>,
    reads: &ReadSet,
    k: u32,
    strand_specific: bool,
) -> Result<usize, String> {
    let f = File::create(path).map_err(|e| format!("cannot create '{}': {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, f);

    w.write_all(VIDX_MAGIC).map_err(|e| e.to_string())?;
    write_u32(&mut w, VIDX_VERSION)?;
    write_u32(&mut w, k)?;
    write_u32(&mut w, if strand_specific { 1 } else { 0 })?;

    let total: usize = shards
        .as_ref()
        .map(|s| s.iter().map(|v| v.len()).sum())
        .unwrap_or(0);
    write_u64(&mut w, total as u64)?;
    if let Some(shard_list) = shards {
        let mut buf = [0u8; 20];
        for shard in shard_list {
            for rec in shard {
                buf[0..8].copy_from_slice(&rec.key.to_le_bytes());
                buf[8..12].copy_from_slice(&rec.entry.count.to_le_bytes());
                buf[12..20].copy_from_slice(&rec.entry.edge_cov);
                w.write_all(&buf).map_err(|e| e.to_string())?;
            }
        }
    }

    let store_reads = !reads.is_empty();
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
    Ok(total)
}

pub fn save_vidx_flat(
    path: &Path,
    flat: Option<&[FlatKmer]>,
    reads: &ReadSet,
    k: u32,
    strand_specific: bool,
) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("cannot create '{}': {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, f);

    w.write_all(VIDX_MAGIC).map_err(|e| e.to_string())?;
    write_u32(&mut w, VIDX_VERSION)?;
    write_u32(&mut w, k)?;
    write_u32(&mut w, if strand_specific { 1 } else { 0 })?;

    let slice = flat.unwrap_or(&[]);
    write_u64(&mut w, slice.len() as u64)?;
    for rec in slice {
        write_u64(&mut w, rec.key)?;
        write_u32(&mut w, rec.entry.count)?;
        w.write_all(&rec.entry.edge_cov).map_err(|e| e.to_string())?;
    }

    // Store reads for read-guided repeat resolution, paired-end scaffolding, or -noHash.
    let store_reads = !reads.is_empty();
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

fn read_reads_section(r: &mut impl Read) -> Result<ReadSet, String> {
    let has_reads = read_u32(r)? != 0;
    if !has_reads {
        return Ok(ReadSet::new());
    }
    let n_reads = read_u64(r)? as usize;
    let codes_len = read_u64(r)? as usize;
    let valid_bases = read_u64(r)?;
    let mut offsets = Vec::with_capacity(n_reads + 1);
    for _ in 0..=n_reads {
        offsets.push(read_u64(r)?);
    }
    let mut categories = vec![0u8; n_reads];
    r.read_exact(&mut categories).map_err(|e| e.to_string())?;
    let mut m2_bytes = vec![0u8; n_reads];
    r.read_exact(&mut m2_bytes).map_err(|e| e.to_string())?;
    let is_mate2 = m2_bytes.into_iter().map(|b| b != 0).collect();
    let mut codes = vec![0u8; codes_len];
    r.read_exact(&mut codes).map_err(|e| e.to_string())?;
    Ok(ReadSet {
        codes,
        offsets,
        categories,
        is_mate2,
        valid_bases,
    })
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

    let reads = read_reads_section(&mut r)?;
    Ok(VidxData {
        k,
        strand_specific,
        kmers,
        reads,
    })
}

pub fn load_vidx_soa(path: &Path) -> Result<VidxSoaData, String> {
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
    let mut keys = Vec::with_capacity(n_kmers);
    let mut counts = Vec::with_capacity(n_kmers);
    let mut edges = Vec::with_capacity(n_kmers);
    const BATCH: usize = 4096;
    let mut chunk = vec![0u8; BATCH * 20];
    let mut rem = n_kmers;
    while rem > 0 {
        let take = rem.min(BATCH);
        let bytes = &mut chunk[..take * 20];
        r.read_exact(bytes).map_err(|e| e.to_string())?;
        for rec in bytes.chunks_exact(20) {
            keys.push(u64::from_le_bytes(rec[0..8].try_into().unwrap()));
            counts.push(u32::from_le_bytes(rec[8..12].try_into().unwrap()));
            edges.push(u64::from_le_bytes(rec[12..20].try_into().unwrap()));
        }
        rem -= take;
    }

    let reads = read_reads_section(&mut r)?;
    Ok(VidxSoaData {
        k,
        strand_specific,
        keys,
        counts,
        edges,
        reads,
    })
}

pub fn write_velvet_metadata(
    dir: &Path,
    k: u32,
    n_reads: usize,
    valid_bases: u64,
    n_kmers: usize,
    cmdline: &str,
) -> Result<(), String> {
    let seq_path = dir.join("Sequences");
    let mut sf = File::create(&seq_path).map_err(|e| e.to_string())?;
    writeln!(sf, ">velvet-fast sequences={n_reads} valid_bases={valid_bases}")
        .map_err(|e| e.to_string())?;

    let rm_path = dir.join("Roadmaps");
    let mut rf = File::create(&rm_path).map_err(|e| e.to_string())?;
    writeln!(rf, "{n_reads}\t{k}\t{n_kmers}").map_err(|e| e.to_string())?;

    let log_path = dir.join("Log");
    let mut lf = File::create(&log_path).map_err(|e| e.to_string())?;
    writeln!(lf, "{cmdline}").map_err(|e| e.to_string())?;
    Ok(())
}
