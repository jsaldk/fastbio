use std::collections::BTreeMap;
use std::fs;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::sha256::Sha256;

const PROTEOME_EXTS: &[&str] = &["fa", "faa", "fas", "fasta", "pep"];

#[derive(Debug, Clone)]
pub struct SpeciesInfo {
    pub id: u32,
    pub name: String,
    pub file_name: String,
    pub path: PathBuf,
    pub sha256: String,
    pub seq_count: usize,
    pub total_aa: u64,
}

#[derive(Debug, Clone)]
pub struct SequenceRecord {
    pub global_id: u32,
    pub species_id: u32,
    pub local_id: u32,
    /// Canonical OrthoFinder ID: `<species_id>_<local_id>`.
    pub ortho_id: String,
    /// First whitespace-delimited token from the FASTA header.
    pub header: String,
    pub length: u32,
}

#[derive(Debug, Clone)]
pub struct ProteomeIndex {
    pub species: Vec<SpeciesInfo>,
    pub sequences: Vec<SequenceRecord>,
    pub header_to_global: BTreeMap<String, u32>,
    pub ortho_to_global: BTreeMap<String, u32>,
    pub content_sha256: String,
}

pub fn discover_proteomes(dir: &Path) -> io::Result<Vec<PathBuf>> {
    if !dir.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("proteomes directory not found: {}", dir.display()),
        ));
    }
    let mut files = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase());
        if let Some(ext) = ext {
            if PROTEOME_EXTS.contains(&ext.as_str()) {
                files.push(path);
            }
        }
    }
    files.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
    if files.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("no FASTA proteomes found in {}", dir.display()),
        ));
    }
    Ok(files)
}

pub fn ingest_proteomes(dir: &Path) -> io::Result<ProteomeIndex> {
    let files = discover_proteomes(dir)?;
    let mut species = Vec::with_capacity(files.len());
    let mut sequences = Vec::new();
    let mut header_to_global = BTreeMap::new();
    let mut ortho_to_global = BTreeMap::new();
    let mut overall_hasher = Sha256::new();

    for (sp_idx, path) in files.iter().enumerate() {
        let species_id = sp_idx as u32;
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "non-UTF-8 filename"))?
            .to_string();
        let name = path
            .file_stem()
            .and_then(|n| n.to_str())
            .unwrap_or(&file_name)
            .to_string();

        let file = fs::File::open(path)?;
        let mut reader = BufReader::with_capacity(1 << 16, file);
        let mut sp_hasher = Sha256::new();
        let mut line = String::new();
        let mut current_header: Option<String> = None;
        let mut current_len: u64 = 0;
        let mut local_id: u32 = 0;
        let mut total_aa: u64 = 0;

        let flush_seq = |hdr: Option<String>,
                         len: u64,
                         local: &mut u32,
                         total: &mut u64,
                         seqs: &mut Vec<SequenceRecord>,
                         h2g: &mut BTreeMap<String, u32>,
                         o2g: &mut BTreeMap<String, u32>|
         -> io::Result<()> {
            if let Some(header) = hdr {
                if len == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("empty sequence for header '{header}' in {file_name}"),
                    ));
                }
                let global_id = seqs.len() as u32;
                let ortho_id = format!("{species_id}_{}", *local);
                let length = len.min(u32::MAX as u64) as u32;
                *total += len;
                h2g.entry(header.clone()).or_insert(global_id);
                o2g.insert(ortho_id.clone(), global_id);
                seqs.push(SequenceRecord {
                    global_id,
                    species_id,
                    local_id: *local,
                    ortho_id,
                    header,
                    length,
                });
                *local += 1;
            }
            Ok(())
        };

        loop {
            line.clear();
            let n = reader.read_line(&mut line)?;
            if n == 0 {
                break;
            }
            sp_hasher.update(line.as_bytes());
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix('>') {
                flush_seq(
                    current_header.take(),
                    current_len,
                    &mut local_id,
                    &mut total_aa,
                    &mut sequences,
                    &mut header_to_global,
                    &mut ortho_to_global,
                )?;
                let token = rest.split_whitespace().next().ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("empty FASTA header in {file_name}"),
                    )
                })?;
                current_header = Some(token.to_string());
                current_len = 0;
            } else {
                if current_header.is_none() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("sequence data before FASTA header in {file_name}"),
                    ));
                }
                current_len += trimmed.bytes().filter(|b| !b.is_ascii_whitespace()).count() as u64;
            }
        }
        flush_seq(
            current_header.take(),
            current_len,
            &mut local_id,
            &mut total_aa,
            &mut sequences,
            &mut header_to_global,
            &mut ortho_to_global,
        )?;

        let sp_sha = sp_hasher.finalize_hex();
        overall_hasher.update(format!("{species_id}:{file_name}:{sp_sha}\n").as_bytes());
        species.push(SpeciesInfo {
            id: species_id,
            name,
            file_name,
            path: path.clone(),
            sha256: sp_sha,
            seq_count: local_id as usize,
            total_aa,
        });
    }

    Ok(ProteomeIndex {
        species,
        sequences,
        header_to_global,
        ortho_to_global,
        content_sha256: overall_hasher.finalize_hex(),
    })
}

pub fn write_id_maps(index: &ProteomeIndex, working_dir: &Path) -> io::Result<()> {
    fs::create_dir_all(working_dir)?;
    let sp_path = working_dir.join("SpeciesIDs.txt");
    let mut sp_w = BufWriter::new(fs::File::create(&sp_path)?);
    for sp in &index.species {
        writeln!(sp_w, "{}: {}", sp.id, sp.file_name)?;
    }
    sp_w.flush()?;

    let seq_path = working_dir.join("SequenceIDs.txt");
    let mut seq_w = BufWriter::new(fs::File::create(&seq_path)?);
    for seq in &index.sequences {
        writeln!(seq_w, "{}: {}", seq.ortho_id, seq.header)?;
    }
    seq_w.flush()?;
    Ok(())
}

/// Resolve either an OrthoFinder ID (`0_42`) or an original FASTA header token.
pub fn resolve_seq_id(index: &ProteomeIndex, token: &str) -> Option<u32> {
    index
        .ortho_to_global
        .get(token)
        .copied()
        .or_else(|| index.header_to_global.get(token).copied())
}
