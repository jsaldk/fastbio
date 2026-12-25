//! Exact PLMC binary `.params` writer/reader (`OutputParametersFull`) and
//! Frobenius/APC `.ec` coupling score writer (`OutputCouplingScores`).

use crate::msa::{pair_idx, Alignment};
use anyhow::{bail, Context, Result};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

#[derive(Debug, Clone, Copy)]
pub struct OutputMeta {
    pub max_iter: i32,
    pub theta: f64,
    pub scale: f64,
    pub lambda_h: f64,
    pub lambda_e: f64,
    pub lambda_group: f64,
    pub gap_reduce: bool,
    pub zero_apc: bool,
}

/// Write binary `.params` file byte-for-byte compatible with PLMC `OutputParametersFull`
/// and `scripts/read_params.m`.
pub fn write_params_full(
    path: &Path,
    x: &[f64],
    ali: &Alignment,
    meta: &OutputMeta,
) -> Result<()> {
    let file = File::create(path)
        .with_context(|| format!("Error writing parameters to {}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, file);

    let l = ali.n_sites;
    let q = ali.n_codes;
    let n_pairs = l * (l - 1) / 2;

    // 1..5: i32 metadata
    w.write_all(&(l as i32).to_le_bytes())?;
    w.write_all(&(q as i32).to_le_bytes())?;
    w.write_all(&(ali.n_seqs as i32).to_le_bytes())?;
    w.write_all(&(ali.n_skipped_seqs as i32).to_le_bytes())?;
    w.write_all(&meta.max_iter.to_le_bytes())?;

    // 6..10: f32 metadata
    w.write_all(&(meta.theta as f32).to_le_bytes())?;
    w.write_all(&(meta.lambda_h as f32).to_le_bytes())?;
    w.write_all(&(meta.lambda_e as f32).to_le_bytes())?;
    w.write_all(&(meta.lambda_group as f32).to_le_bytes())?;
    w.write_all(&(ali.n_eff as f32).to_le_bytes())?;

    // 11: alphabet bytes (shifted by +1 in gap_reduce mode)
    let alpha_off = if meta.gap_reduce { 1usize } else { 0usize };
    w.write_all(&ali.alphabet[alpha_off..alpha_off + q])?;

    // 12: sequence neighbor counts (0.0 for skipped, 1.0 / (weights[k] * scale) for valid)
    let total_orig_seqs = ali.n_seqs + ali.n_skipped_seqs;
    let mut skip_ix = 0usize;
    let mut red_ix = 0usize;
    for s in 0..total_orig_seqs {
        let val_f32: f32 = if skip_ix < ali.n_skipped_seqs && s == ali.skipped_seqs[skip_ix] {
            skip_ix += 1;
            0.0f32
        } else {
            let n_neighbors = 1.0 / (ali.weights[red_ix] * meta.scale);
            red_ix += 1;
            n_neighbors as f32
        };
        w.write_all(&val_f32.to_le_bytes())?;
    }

    // 13: target sequence (focus mode or alphabet[0] repeated)
    if ali.target >= 0 {
        let t = ali.target as usize;
        let row = &ali.seq_row_major[t * l..(t + 1) * l];
        for &c in row.iter().take(l) {
            w.write_all(&[ali.alphabet[c as usize]])?;
        }
    } else {
        let c = ali.alphabet[0];
        for _ in 0..l {
            w.write_all(&[c])?;
        }
    }

    // 14: offset map (i32[L])
    for &off in &ali.offsets {
        w.write_all(&off.to_le_bytes())?;
    }

    // 15: sitewise marginals fi[i, ai] as f32
    for &v in &ali.fi {
        w.write_all(&(v as f32).to_le_bytes())?;
    }

    // 16: sitewise fields hi[i, ai] as f32
    for &v in &x[..l * q] {
        w.write_all(&(v as f32).to_le_bytes())?;
    }

    // 17: pairwise marginals fij[pair(i<j), ai, aj] as f32
    let fij = ali
        .fij
        .as_ref()
        .context("Pairwise marginals fij were not computed before write_params_full")?;
    let expected_fij = n_pairs * q * q;
    if fij.len() != expected_fij {
        bail!("fij length {} != expected {}", fij.len(), expected_fij);
    }
    for &v in fij {
        w.write_all(&v.to_le_bytes())?;
    }

    // 18: couplings eij[pair(i<j), ai, aj] as f32
    for &v in &x[l * q..l * q + expected_fij] {
        w.write_all(&(v as f32).to_le_bytes())?;
    }

    w.flush()?;
    Ok(())
}

/// Compute Frobenius norms + optional APC correction matching PLMC `OutputCouplingScores`.
pub fn compute_coupling_scores(x: &[f64], ali: &Alignment, zero_apc: bool) -> Vec<f64> {
    let l = ali.n_sites;
    let q = ali.n_codes;
    let n_pairs = l * (l - 1) / 2;
    let mut couplings = vec![0.0f64; n_pairs];

    for (p, coupling) in couplings.iter_mut().enumerate().take(n_pairs) {
        let base = l * q + p * q * q;
        let mut norm_sq = 0.0f64;
        for k in 0..(q * q) {
            let v = x[base + k];
            norm_sq += v * v;
        }
        *coupling = norm_sq.sqrt();
    }

    if !zero_apc && l > 1 {
        let n_pairs_f = n_pairs as f64;
        let denom_pos = (l - 1) as f64;
        let mut c_avg = 0.0f64;
        let mut c_pos_avg = vec![0.0f64; l];
        for i in 0..(l - 1) {
            for j in (i + 1)..l {
                let c = couplings[pair_idx(i, j, l)];
                c_pos_avg[i] += c / denom_pos;
                c_pos_avg[j] += c / denom_pos;
                c_avg += c / n_pairs_f;
            }
        }
        if c_avg != 0.0 {
            for i in 0..(l - 1) {
                for j in (i + 1)..l {
                    let idx = pair_idx(i, j, l);
                    couplings[idx] -= c_pos_avg[i] * c_pos_avg[j] / c_avg;
                }
            }
        }
    }

    couplings
}

/// Write coupling scores text file matching PLMC `OutputCouplingScores` (`%d %c %d %c 0 %f\n`).
pub fn write_coupling_scores(
    path: &Path,
    x: &[f64],
    ali: &Alignment,
    zero_apc: bool,
) -> Result<()> {
    let couplings = compute_coupling_scores(x, ali, zero_apc);
    let file = File::create(path)
        .with_context(|| format!("Error writing coupling scores to {}", path.display()))?;
    let mut w = BufWriter::with_capacity(1 << 20, file);
    let l = ali.n_sites;

    if ali.target >= 0 {
        let t = ali.target as usize;
        let row = &ali.seq_row_major[t * l..(t + 1) * l];
        for i in 0..(l - 1) {
            let ai = ali.alphabet[row[i] as usize] as char;
            let oi = ali.offsets[i];
            for j in (i + 1)..l {
                let aj = ali.alphabet[row[j] as usize] as char;
                let oj = ali.offsets[j];
                let score = couplings[pair_idx(i, j, l)];
                writeln!(w, "{} {} {} {} 0 {:.6}", oi, ai, oj, aj, score)?;
            }
        }
    } else {
        for i in 0..(l - 1) {
            for j in (i + 1)..l {
                let score = couplings[pair_idx(i, j, l)];
                writeln!(w, "{} - {} - 0 {:.6}", i + 1, j + 1, score)?;
            }
        }
    }

    w.flush()?;
    Ok(())
}

/// Parsed PLMC binary `.params` file (for roundtrip & parity testing).
#[derive(Debug, Clone)]
pub struct ParamsFile {
    pub n_sites: i32,
    pub n_codes: i32,
    pub n_seqs: i32,
    pub n_skipped_seqs: i32,
    pub max_iter: i32,
    pub theta: f32,
    pub lambda_h: f32,
    pub lambda_e: f32,
    pub lambda_group: f32,
    pub n_eff: f32,
    pub alphabet: Vec<u8>,
    pub neighbors: Vec<f32>,
    pub target_seq: Vec<u8>,
    pub offsets: Vec<i32>,
    pub fi: Vec<f32>,
    pub hi: Vec<f32>,
    pub fij: Vec<f32>,
    pub eij: Vec<f32>,
}

fn read_i32<R: Read>(r: &mut R) -> Result<i32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(i32::from_le_bytes(buf))
}

fn read_f32<R: Read>(r: &mut R) -> Result<f32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(f32::from_le_bytes(buf))
}

fn read_f32_vec<R: Read>(r: &mut R, n: usize) -> Result<Vec<f32>> {
    let mut bytes = vec![0u8; n * 4];
    r.read_exact(&mut bytes)?;
    let mut out = Vec::with_capacity(n);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

pub fn read_params_full(path: &Path) -> Result<ParamsFile> {
    let file = File::open(path).with_context(|| format!("Error opening {}", path.display()))?;
    let mut r = BufReader::with_capacity(1 << 20, file);

    let n_sites = read_i32(&mut r)?;
    let n_codes = read_i32(&mut r)?;
    let n_seqs = read_i32(&mut r)?;
    let n_skipped_seqs = read_i32(&mut r)?;
    let max_iter = read_i32(&mut r)?;
    let theta = read_f32(&mut r)?;
    let lambda_h = read_f32(&mut r)?;
    let lambda_e = read_f32(&mut r)?;
    let lambda_group = read_f32(&mut r)?;
    let n_eff = read_f32(&mut r)?;

    let l = n_sites as usize;
    let q = n_codes as usize;
    let total_seqs = (n_seqs + n_skipped_seqs) as usize;
    let n_pairs = l * (l - 1) / 2;

    let mut alphabet = vec![0u8; q];
    r.read_exact(&mut alphabet)?;
    let neighbors = read_f32_vec(&mut r, total_seqs)?;
    let mut target_seq = vec![0u8; l];
    r.read_exact(&mut target_seq)?;
    let mut offsets = Vec::with_capacity(l);
    for _ in 0..l {
        offsets.push(read_i32(&mut r)?);
    }
    let fi = read_f32_vec(&mut r, l * q)?;
    let hi = read_f32_vec(&mut r, l * q)?;
    let fij = read_f32_vec(&mut r, n_pairs * q * q)?;
    let eij = read_f32_vec(&mut r, n_pairs * q * q)?;

    Ok(ParamsFile {
        n_sites,
        n_codes,
        n_seqs,
        n_skipped_seqs,
        max_iter,
        theta,
        lambda_h,
        lambda_e,
        lambda_group,
        n_eff,
        alphabet,
        neighbors,
        target_seq,
        offsets,
        fi,
        hi,
        fij,
        eij,
    })
}
