use crate::seq::{base_to_2bit, SeqReader};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 8] = b"GMF1\0\0\0\0";
const VERSION: u32 = 1;
const EMPTY_KEY: u32 = u32::MAX;

#[derive(Clone, Debug)]
pub struct ChromInfo {
    pub name: String,
    pub offset: u32,
    pub len: u32,
    pub circular: bool,
}

pub struct GenomeIndex {
    pub k: usize,
    pub sampling: usize,
    pub chroms: Vec<ChromInfo>,
    pub genome: Vec<u8>,
    pub ht_mask: usize,
    pub ht_keys: Vec<u32>,
    pub ht_meta: Vec<u64>, // (offset << 32) | count
    pub positions: Vec<u32>,
    pub kmer_mask: u32,
}

#[inline]
fn hash_kmer(k: u32) -> usize {
    let x = k.wrapping_mul(0x9E37_79B1u32);
    (x ^ (x >> 16)) as usize
}

pub fn index_file_path(dir: &Path, db: &str) -> PathBuf {
    dir.join(db).join(format!("{db}.gmf"))
}

impl GenomeIndex {
    pub fn build(fasta_files: &[PathBuf], k: usize, sampling: usize) -> Result<Self, String> {
        if !(8..=15).contains(&k) {
            return Err(format!("kmer size must be in 8..=15, got {k}"));
        }
        let sampling = sampling.max(1);
        let kmer_mask = if k == 16 { u32::MAX } else { (1u32 << (2 * k)) - 1 };

        let mut chroms = Vec::new();
        let mut genome = Vec::new();

        for path in fasta_files {
            let f = File::open(path)
                .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
            let mut reader = SeqReader::new(f);
            while let Some(rec) = reader
                .next_record()
                .map_err(|e| format!("failed reading {}: {e}", path.display()))?
            {
                if rec.seq.is_empty() {
                    continue;
                }
                let offset = genome.len() as u32;
                let len = rec.seq.len() as u32;
                genome.extend_from_slice(&rec.seq);
                // Sentinel separator prevents k-mers/alignments crossing chrom boundaries
                genome.push(b'N');
                chroms.push(ChromInfo {
                    name: rec.name,
                    offset,
                    len,
                    circular: false,
                });
            }
        }

        if chroms.is_empty() {
            return Err("no sequences found in input FASTA".to_string());
        }

        // Collect (kmer, pos) pairs
        let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(genome.len() / sampling + 1);
        for c in &chroms {
            let start = c.offset as usize;
            let end = start + c.len as usize;
            let seq = &genome[start..end];
            if seq.len() < k {
                continue;
            }
            let mut cur: u32 = 0;
            let mut valid: usize = 0;
            for (i, &b) in seq.iter().enumerate() {
                if let Some(code) = base_to_2bit(b) {
                    cur = ((cur << 2) | code) & kmer_mask;
                    valid += 1;
                    if valid >= k {
                        let p = i + 1 - k;
                        if p % sampling == 0 {
                            pairs.push((cur, (start + p) as u32));
                        }
                    }
                } else {
                    cur = 0;
                    valid = 0;
                }
            }
        }

        pairs.sort_unstable_by_key(|&(km, pos)| (km, pos));

        let mut positions = Vec::with_capacity(pairs.len());
        let mut unique_count: usize = 0;
        let mut i = 0;
        while i < pairs.len() {
            let km = pairs[i].0;
            let mut j = i + 1;
            while j < pairs.len() && pairs[j].0 == km {
                j += 1;
            }
            unique_count += 1;
            i = j;
        }

        let target_slots = ((unique_count.max(16) * 2) as usize).next_power_of_two();
        let ht_mask = target_slots - 1;
        let mut ht_keys = vec![EMPTY_KEY; target_slots];
        let mut ht_meta = vec![0u64; target_slots];

        i = 0;
        while i < pairs.len() {
            let km = pairs[i].0;
            let start_pos = positions.len() as u32;
            let mut j = i;
            while j < pairs.len() && pairs[j].0 == km {
                positions.push(pairs[j].1);
                j += 1;
            }
            let count = (j - i) as u32;
            let mut slot = hash_kmer(km) & ht_mask;
            while ht_keys[slot] != EMPTY_KEY {
                slot = (slot + 1) & ht_mask;
            }
            ht_keys[slot] = km;
            ht_meta[slot] = ((start_pos as u64) << 32) | (count as u64);
            i = j;
        }

        Ok(Self {
            k,
            sampling,
            chroms,
            genome,
            ht_mask,
            ht_keys,
            ht_meta,
            positions,
            kmer_mask,
        })
    }

    pub fn save(&self, dir: &Path, db: &str) -> Result<PathBuf, String> {
        let db_dir = dir.join(db);
        std::fs::create_dir_all(&db_dir)
            .map_err(|e| format!("failed to create {}: {e}", db_dir.display()))?;
        let out_path = index_file_path(dir, db);
        let f = File::create(&out_path)
            .map_err(|e| format!("failed to create {}: {e}", out_path.display()))?;
        let mut w = BufWriter::with_capacity(1 << 20, f);

        w.write_all(MAGIC).map_err(|e| e.to_string())?;
        w.write_all(&VERSION.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(self.k as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(self.sampling as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(self.chroms.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(self.genome.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(self.ht_keys.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(self.positions.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;

        for c in &self.chroms {
            let nb = c.name.as_bytes();
            w.write_all(&(nb.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(nb).map_err(|e| e.to_string())?;
            w.write_all(&c.offset.to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&c.len.to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&[u8::from(c.circular)]).map_err(|e| e.to_string())?;
        }

        w.write_all(&self.genome).map_err(|e| e.to_string())?;
        write_u32_slice(&mut w, &self.ht_keys).map_err(|e| e.to_string())?;
        write_u64_slice(&mut w, &self.ht_meta).map_err(|e| e.to_string())?;
        write_u32_slice(&mut w, &self.positions).map_err(|e| e.to_string())?;
        w.flush().map_err(|e| e.to_string())?;
        Ok(out_path)
    }

    pub fn load(dir: &Path, db: &str) -> Result<Self, String> {
        let path = index_file_path(dir, db);
        let f = File::open(&path)
            .map_err(|e| format!("failed to open index {}: {e}", path.display()))?;
        let mut r = BufReader::with_capacity(1 << 20, f);

        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != MAGIC {
            return Err(format!("invalid index magic in {}", path.display()));
        }
        let ver = read_u32(&mut r).map_err(|e| e.to_string())?;
        if ver != VERSION {
            return Err(format!("unsupported index version {ver}"));
        }
        let k = read_u32(&mut r).map_err(|e| e.to_string())? as usize;
        let sampling = read_u32(&mut r).map_err(|e| e.to_string())? as usize;
        let n_chroms = read_u32(&mut r).map_err(|e| e.to_string())? as usize;
        let genome_len = read_u64(&mut r).map_err(|e| e.to_string())? as usize;
        let ht_len = read_u64(&mut r).map_err(|e| e.to_string())? as usize;
        let pos_len = read_u64(&mut r).map_err(|e| e.to_string())? as usize;

        let mut chroms = Vec::with_capacity(n_chroms);
        for _ in 0..n_chroms {
            let nlen = read_u32(&mut r).map_err(|e| e.to_string())? as usize;
            let mut nbuf = vec![0u8; nlen];
            r.read_exact(&mut nbuf).map_err(|e| e.to_string())?;
            let name = String::from_utf8_lossy(&nbuf).into_owned();
            let offset = read_u32(&mut r).map_err(|e| e.to_string())?;
            let len = read_u32(&mut r).map_err(|e| e.to_string())?;
            let mut circ = [0u8; 1];
            r.read_exact(&mut circ).map_err(|e| e.to_string())?;
            chroms.push(ChromInfo {
                name,
                offset,
                len,
                circular: circ[0] != 0,
            });
        }

        let mut genome = vec![0u8; genome_len];
        r.read_exact(&mut genome).map_err(|e| e.to_string())?;
        let ht_keys = read_u32_vec(&mut r, ht_len).map_err(|e| e.to_string())?;
        let ht_meta = read_u64_vec(&mut r, ht_len).map_err(|e| e.to_string())?;
        let positions = read_u32_vec(&mut r, pos_len).map_err(|e| e.to_string())?;

        let kmer_mask = if k == 16 { u32::MAX } else { (1u32 << (2 * k)) - 1 };
        Ok(Self {
            k,
            sampling,
            chroms,
            genome,
            ht_mask: ht_len.saturating_sub(1),
            ht_keys,
            ht_meta,
            positions,
            kmer_mask,
        })
    }

    #[inline]
    pub fn lookup(&self, kmer: u32) -> &[u32] {
        let mut slot = hash_kmer(kmer) & self.ht_mask;
        loop {
            let key = self.ht_keys[slot];
            if key == kmer {
                let meta = self.ht_meta[slot];
                let off = (meta >> 32) as usize;
                let cnt = (meta & 0xFFFF_FFFF) as usize;
                return &self.positions[off..off + cnt];
            }
            if key == EMPTY_KEY {
                return &[];
            }
            slot = (slot + 1) & self.ht_mask;
        }
    }

    #[inline]
    pub fn locate_chrom(&self, pos: u32) -> Option<usize> {
        let mut lo = 0usize;
        let mut hi = self.chroms.len();
        while lo < hi {
            let mid = (lo + hi) / 2;
            let c = &self.chroms[mid];
            if pos < c.offset {
                hi = mid;
            } else if pos >= c.offset + c.len {
                lo = mid + 1;
            } else {
                return Some(mid);
            }
        }
        None
    }
}

fn read_u32<R: Read>(r: &mut R) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn write_u32_slice<W: Write>(w: &mut W, s: &[u32]) -> std::io::Result<()> {
    let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
    w.write_all(bytes)
}

fn write_u64_slice<W: Write>(w: &mut W, s: &[u64]) -> std::io::Result<()> {
    let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 8) };
    w.write_all(bytes)
}

fn read_u32_vec<R: Read>(r: &mut R, len: usize) -> std::io::Result<Vec<u32>> {
    let mut v = vec![0u32; len];
    let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, len * 4) };
    r.read_exact(bytes)?;
    Ok(v)
}

fn read_u64_vec<R: Read>(r: &mut R, len: usize) -> std::io::Result<Vec<u64>> {
    let mut v = vec![0u64; len];
    let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, len * 8) };
    r.read_exact(bytes)?;
    Ok(v)
}
