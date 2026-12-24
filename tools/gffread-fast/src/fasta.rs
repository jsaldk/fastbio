//! Fast zero-copy FASTA reader with pure-Rust `.fai` indexing and flat genome packing.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use crate::mmap::MappedBytes;
use crate::simd;

#[derive(Clone, Debug)]
pub struct FaRecord {
    pub name: String,
    pub len: u64,
    pub offset: u64,
    pub line_bases: u64,
    pub line_bytes: u64,
}

pub struct GenomeStore {
    pub names: Vec<String>,
    pub name_to_id: HashMap<String, usize>,
    /// Flat uppercase/raw sequence bytes per contig (contiguous for fast extraction & GPU upload).
    pub seqs: Vec<Vec<u8>>,
    /// Global offsets of each contig inside a concatenated genome buffer (built lazily when needed).
    pub flat_offsets: Vec<u64>,
    pub flat_buf: Vec<u8>,
}

impl GenomeStore {
    pub fn load<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let p = path.as_ref();
        if p.is_dir() {
            Self::load_dir(p)
        } else {
            Self::load_file(p)
        }
    }

    fn load_dir(dir: &Path) -> io::Result<Self> {
        let mut entries: Vec<PathBuf> = fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|x| x.is_file())
            .collect();
        entries.sort();
        let mut names = Vec::new();
        let mut name_to_id = HashMap::new();
        let mut seqs = Vec::new();
        for f in entries {
            let ext = f.extension().and_then(|e| e.to_str()).unwrap_or("");
            if ext == "fai" || ext == "cidx" || ext == "idx" {
                continue;
            }
            let mb = MappedBytes::open_auto_gz(&f)?;
            parse_fasta_into(mb.as_slice(), &mut names, &mut name_to_id, &mut seqs);
        }
        Ok(Self {
            names,
            name_to_id,
            seqs,
            flat_offsets: Vec::new(),
            flat_buf: Vec::new(),
        })
    }

    fn load_file(path: &Path) -> io::Result<Self> {
        let mb = MappedBytes::open_auto_gz(path)?;
        let mut names = Vec::new();
        let mut name_to_id = HashMap::new();
        let mut seqs = Vec::new();
        parse_fasta_into(mb.as_slice(), &mut names, &mut name_to_id, &mut seqs);

        // If uncompressed and no .fai exists, leave filesystem clean (do not fail read-only dirs).
        let fai_path = PathBuf::from(format!("{}.fai", path.display()));
        if !fai_path.exists() && path.extension().and_then(|e| e.to_str()) != Some("gz") {
            let _ = try_write_fai(mb.as_slice(), &fai_path);
        }

        Ok(Self {
            names,
            name_to_id,
            seqs,
            flat_offsets: Vec::new(),
            flat_buf: Vec::new(),
        })
    }

    #[inline]
    pub fn get(&self, name: &str) -> Option<&[u8]> {
        self.name_to_id.get(name).map(|&id| self.seqs[id].as_slice())
    }

    #[inline]
    pub fn get_id(&self, name: &str) -> Option<usize> {
        self.name_to_id.get(name).copied()
    }

    pub fn ensure_flat(&mut self) {
        if !self.flat_offsets.is_empty() || self.seqs.is_empty() {
            return;
        }
        let total: usize = self.seqs.iter().map(|s| s.len()).sum();
        self.flat_buf.reserve(total);
        self.flat_offsets.reserve(self.seqs.len());
        let mut off = 0u64;
        for s in &self.seqs {
            self.flat_offsets.push(off);
            self.flat_buf.extend_from_slice(s);
            off += s.len() as u64;
        }
    }
}

fn parse_fasta_into(
    data: &[u8],
    names: &mut Vec<String>,
    name_to_id: &mut HashMap<String, usize>,
    seqs: &mut Vec<Vec<u8>>,
) {
    let simd_level = simd::SimdLevel::Auto.resolve();
    let mut cur_seq: Vec<u8> = Vec::new();
    let mut in_rec = false;
    let mut pos = 0usize;
    while pos < data.len() {
        let nl = simd::find_newline(&data[pos..], simd_level);
        let mut line = &data[pos..pos + nl];
        if line.ends_with(b"\r") {
            line = &line[..line.len() - 1];
        }
        pos += if pos + nl < data.len() { nl + 1 } else { nl };
        if line.is_empty() {
            continue;
        }
        if line[0] == b'>' {
            if in_rec {
                seqs.push(std::mem::take(&mut cur_seq));
            }
            let hdr = &line[1..];
            let end = hdr
                .iter()
                .position(|&b| b == b' ' || b == b'\t')
                .unwrap_or(hdr.len());
            let name = String::from_utf8_lossy(&hdr[..end]).into_owned();
            let id = names.len();
            name_to_id.entry(name.clone()).or_insert(id);
            names.push(name);
            in_rec = true;
        } else if in_rec {
            cur_seq.extend_from_slice(line);
        }
    }
    if in_rec {
        seqs.push(cur_seq);
    }
}

fn try_write_fai(data: &[u8], out_path: &Path) -> io::Result<()> {
    let mut recs: Vec<FaRecord> = Vec::new();
    let mut pos = 0usize;
    let mut cur: Option<FaRecord> = None;
    let mut first_seq_line = false;
    while pos < data.len() {
        let nl = data[pos..].iter().position(|&b| b == b'\n').unwrap_or(data.len() - pos);
        let raw_line_bytes = if pos + nl < data.len() { nl + 1 } else { nl };
        let mut line = &data[pos..pos + nl];
        if line.ends_with(b"\r") {
            line = &line[..line.len() - 1];
        }
        if !line.is_empty() && line[0] == b'>' {
            if let Some(r) = cur.take() {
                recs.push(r);
            }
            let hdr = &line[1..];
            let end = hdr
                .iter()
                .position(|&b| b == b' ' || b == b'\t')
                .unwrap_or(hdr.len());
            let name = String::from_utf8_lossy(&hdr[..end]).into_owned();
            cur = Some(FaRecord {
                name,
                len: 0,
                offset: (pos + raw_line_bytes) as u64,
                line_bases: 0,
                line_bytes: 0,
            });
            first_seq_line = true;
        } else if let Some(ref mut r) = cur {
            if !line.is_empty() {
                if first_seq_line {
                    r.line_bases = line.len() as u64;
                    r.line_bytes = raw_line_bytes as u64;
                    first_seq_line = false;
                }
                r.len += line.len() as u64;
            }
        }
        pos += raw_line_bytes;
    }
    if let Some(r) = cur.take() {
        recs.push(r);
    }
    if recs.is_empty() {
        return Ok(());
    }
    let mut f = File::create(out_path)?;
    for r in recs {
        writeln!(f, "{}\t{}\t{}\t{}\t{}", r.name, r.len, r.offset, r.line_bases, r.line_bytes)?;
    }
    Ok(())
}
