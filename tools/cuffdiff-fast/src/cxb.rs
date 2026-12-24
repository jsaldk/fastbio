// Binary .cxb abundance file format written by cuffquant and read by cuffdiff/cuffnorm.
// Magic: "CFXB0001" (8 bytes), all multi-byte integers/floats little-endian.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

pub const CXB_MAGIC: &[u8; 8] = b"CFXB0001";

#[derive(Clone, Debug)]
pub struct SampleAbundance {
    pub gtf_hash: u64,
    pub total_mapped_fragments: f64,
    pub compatible_fragments: f64,
    pub frag_len_mean: f64,
    pub frag_len_std: f64,
    pub tx_eff_len: Vec<f64>,
    pub tx_counts: Vec<f64>,
    pub tx_boot_var: Vec<f64>,
    pub gene_counts: Vec<f64>,
    pub gene_boot_var: Vec<f64>,
}

impl SampleAbundance {
    pub fn write_cxb(&self, path: &Path) -> io::Result<()> {
        let f = File::create(path)?;
        let mut w = BufWriter::with_capacity(128 * 1024, f);
        w.write_all(CXB_MAGIC)?;
        w.write_all(&self.gtf_hash.to_le_bytes())?;
        w.write_all(&self.total_mapped_fragments.to_le_bytes())?;
        w.write_all(&self.compatible_fragments.to_le_bytes())?;
        w.write_all(&self.frag_len_mean.to_le_bytes())?;
        w.write_all(&self.frag_len_std.to_le_bytes())?;
        let n_tx = self.tx_counts.len() as u32;
        let n_genes = self.gene_counts.len() as u32;
        w.write_all(&n_tx.to_le_bytes())?;
        w.write_all(&n_genes.to_le_bytes())?;
        for &v in &self.tx_eff_len {
            w.write_all(&v.to_le_bytes())?;
        }
        for &v in &self.tx_counts {
            w.write_all(&v.to_le_bytes())?;
        }
        for &v in &self.tx_boot_var {
            w.write_all(&v.to_le_bytes())?;
        }
        for &v in &self.gene_counts {
            w.write_all(&v.to_le_bytes())?;
        }
        for &v in &self.gene_boot_var {
            w.write_all(&v.to_le_bytes())?;
        }
        w.flush()
    }

    pub fn read_cxb(path: &Path) -> io::Result<Self> {
        let f = File::open(path)?;
        let mut r = BufReader::with_capacity(128 * 1024, f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != CXB_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported .cxb magic in {}", path.display()),
            ));
        }
        let gtf_hash = read_u64(&mut r)?;
        let total_mapped_fragments = read_f64(&mut r)?;
        let compatible_fragments = read_f64(&mut r)?;
        let frag_len_mean = read_f64(&mut r)?;
        let frag_len_std = read_f64(&mut r)?;
        let n_tx = read_u32(&mut r)? as usize;
        let n_genes = read_u32(&mut r)? as usize;
        let tx_eff_len = read_f64_vec(&mut r, n_tx)?;
        let tx_counts = read_f64_vec(&mut r, n_tx)?;
        let tx_boot_var = read_f64_vec(&mut r, n_tx)?;
        let gene_counts = read_f64_vec(&mut r, n_genes)?;
        let gene_boot_var = read_f64_vec(&mut r, n_genes)?;
        Ok(Self {
            gtf_hash,
            total_mapped_fragments,
            compatible_fragments,
            frag_len_mean,
            frag_len_std,
            tx_eff_len,
            tx_counts,
            tx_boot_var,
            gene_counts,
            gene_boot_var,
        })
    }

    pub fn is_cxb_file(path: &Path) -> bool {
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            if ext.eq_ignore_ascii_case("cxb") {
                return true;
            }
        }
        if let Ok(mut f) = File::open(path) {
            let mut magic = [0u8; 8];
            if f.read_exact(&mut magic).is_ok() && &magic == CXB_MAGIC {
                return true;
            }
        }
        false
    }
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_f64<R: Read>(r: &mut R) -> io::Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}

fn read_f64_vec<R: Read>(r: &mut R, n: usize) -> io::Result<Vec<f64>> {
    let mut buf = vec![0u8; n * 8];
    r.read_exact(&mut buf)?;
    let mut out = Vec::with_capacity(n);
    for chunk in buf.chunks_exact(8) {
        out.push(f64::from_le_bytes(chunk.try_into().unwrap()));
    }
    Ok(out)
}
