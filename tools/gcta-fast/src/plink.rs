use std::fs::File;
use std::io::{BufRead, BufReader, Read};

#[derive(Clone, Debug)]
pub struct FamEntry {
    pub fid: String,
    pub iid: String,
}

#[derive(Clone, Debug)]
pub struct BimEntry {
    pub chr: String,
    pub snp: String,
    pub bp: String,
    pub a1: String,
    pub a2: String,
    pub is_autosome: bool,
}

pub struct PlinkData {
    pub fam: Vec<FamEntry>,
    pub bim: Vec<BimEntry>,
    pub bed_bytes_per_snp: usize,
    pub bed_data: Vec<u8>,
}

pub fn read_fam(path: &str) -> Result<Vec<FamEntry>, String> {
    let f = File::open(path).map_err(|e| format!("cannot open FAM file [{}]: {}", path, e))?;
    let mut reader = BufReader::with_capacity(1 << 20, f);
    let mut out = Vec::new();
    let mut line = String::new();
    let mut idx = 0usize;
    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("error reading FAM line {}: {}", idx + 1, e))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            let mut it = trimmed.split_whitespace();
            let fid = it
                .next()
                .ok_or_else(|| format!("FAM line {} has fewer than 2 columns", idx + 1))?;
            let iid = it
                .next()
                .ok_or_else(|| format!("FAM line {} has fewer than 2 columns", idx + 1))?;
            out.push(FamEntry {
                fid: fid.to_string(),
                iid: iid.to_string(),
            });
        }
        idx += 1;
    }
    Ok(out)
}

pub fn read_bim(path: &str) -> Result<Vec<BimEntry>, String> {
    let f = File::open(path).map_err(|e| format!("cannot open BIM file [{}]: {}", path, e))?;
    let mut reader = BufReader::with_capacity(1 << 20, f);
    let mut out = Vec::new();
    let mut line = String::new();
    let mut idx = 0usize;
    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("error reading BIM line {}: {}", idx + 1, e))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            let mut it = trimmed.split_whitespace();
            let c0 = it
                .next()
                .ok_or_else(|| format!("BIM line {} has fewer than 6 columns", idx + 1))?;
            let c1 = it
                .next()
                .ok_or_else(|| format!("BIM line {} has fewer than 6 columns", idx + 1))?;
            let _c2 = it
                .next()
                .ok_or_else(|| format!("BIM line {} has fewer than 6 columns", idx + 1))?;
            let c3 = it
                .next()
                .ok_or_else(|| format!("BIM line {} has fewer than 6 columns", idx + 1))?;
            let c4 = it
                .next()
                .ok_or_else(|| format!("BIM line {} has fewer than 6 columns", idx + 1))?;
            let c5 = it
                .next()
                .ok_or_else(|| format!("BIM line {} has fewer than 6 columns", idx + 1))?;
            let chr_num = c0.parse::<i32>().ok();
            let is_autosome = matches!(chr_num, Some(1..=22));
            out.push(BimEntry {
                chr: c0.to_string(),
                snp: c1.to_string(),
                bp: c3.to_string(),
                a1: c4.to_string(),
                a2: c5.to_string(),
                is_autosome,
            });
        }
        idx += 1;
    }
    Ok(out)
}

pub fn read_plink(prefix: &str) -> Result<PlinkData, String> {
    let fam_path = format!("{}.fam", prefix);
    let bim_path = format!("{}.bim", prefix);
    let bed_path = format!("{}.bed", prefix);

    let fam = read_fam(&fam_path)?;
    let bim = read_bim(&bim_path)?;
    let n = fam.len();
    let m = bim.len();
    let bytes_per_snp = (n + 3) / 4;

    let mut f = File::open(&bed_path).map_err(|e| format!("cannot open BED file [{}]: {}", bed_path, e))?;
    let mut magic = [0u8; 3];
    f.read_exact(&mut magic)
        .map_err(|e| format!("cannot read BED magic from [{}]: {}", bed_path, e))?;
    if magic != [0x6c, 0x1b, 0x01] {
        return Err(format!(
            "unsupported BED format in [{}] (expected SNP-major PLINK v1 magic 0x6c 0x1b 0x01, got {:02x} {:02x} {:02x})",
            bed_path, magic[0], magic[1], magic[2]
        ));
    }

    let expected = m
        .checked_mul(bytes_per_snp)
        .ok_or_else(|| "BED matrix size overflow".to_string())?;
    let mut bed_data = vec![0u8; expected];
    f.read_exact(&mut bed_data).map_err(|e| {
        format!(
            "truncated BED file [{}] (expected {} payload bytes): {}",
            bed_path, expected, e
        )
    })?;

    Ok(PlinkData {
        fam,
        bim,
        bed_bytes_per_snp: bytes_per_snp,
        bed_data,
    })
}

/// Fast 256-entry PLINK BED byte lookup table:
/// for any 4-genotype byte `b`, returns `(sum_dosage, non_missing_count)`.
pub const BED_BYTE_STATS: [(u8, u8); 256] = {
    let mut lut = [(0u8, 0u8); 256];
    let mut b = 0usize;
    while b < 256 {
        let mut s = 0u8;
        let mut c = 0u8;
        let mut k = 0usize;
        while k < 4 {
            let code = (b >> (k * 2)) & 0x03;
            if code == 0 {
                s += 2;
                c += 1;
            } else if code == 2 {
                s += 1;
                c += 1;
            } else if code == 3 {
                c += 1;
            }
            k += 1;
        }
        lut[b] = (s, c);
        b += 1;
    }
    lut
};

/// Count `(dosage_sum, non_missing_count)` across all `n` individuals in a PLINK BED SNP row
/// using 4-individuals-per-byte LUT lookup (100% identical to per-individual decoding).
#[inline]
pub fn bed_row_dosage_stats(row: &[u8], n: usize) -> (u64, u64) {
    let full_bytes = n >> 2;
    let mut sum = 0u64;
    let mut cnt = 0u64;
    for &byte in &row[..full_bytes] {
        let (s, c) = BED_BYTE_STATS[byte as usize];
        sum += s as u64;
        cnt += c as u64;
    }
    let rem = n & 3;
    if rem != 0 {
        let byte = row[full_bytes];
        for k in 0..rem {
            let code = (byte >> (k * 2)) & 0x03;
            if code != 1 {
                sum += decode_a1_dosage(code) as u64;
                cnt += 1;
            }
        }
    }
    (sum, cnt)
}

/// Decode 2-bit PLINK genotype code for A1 allele dosage:
/// 00 -> 2 (hom A1), 01 -> -1 (missing), 10 -> 1 (het), 11 -> 0 (hom A2).
#[inline]
pub fn decode_a1_dosage(code: u8) -> i8 {
    match code & 0x03 {
        0 => 2,
        1 => -1,
        2 => 1,
        _ => 0,
    }
}

/// Read a PLINK phenotype file: `FID IID pheno1 [pheno2 ...]`.
/// Returns map key `(FID, IID)` -> `f64` (excluding missing values `NA`, `nan`, `-9`).
pub fn read_pheno(path: &str, mpheno: usize) -> Result<std::collections::HashMap<(String, String), f64>, String> {
    let f = File::open(path).map_err(|e| format!("cannot open phenotype file [{}]: {}", path, e))?;
    let mut reader = BufReader::with_capacity(1 << 20, f);
    let mut map = std::collections::HashMap::new();
    let mut line = String::new();
    let mut idx = 0usize;
    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("error reading pheno line {}: {}", idx + 1, e))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            let mut it = trimmed.split_whitespace();
            if let (Some(fid), Some(iid), Some(val_str)) =
                (it.next(), it.next(), it.nth(mpheno - 1))
            {
                if !val_str.eq_ignore_ascii_case("na") && val_str != "-9" && val_str != "-9.0" {
                    if let Ok(v) = val_str.parse::<f64>() {
                        if v.is_finite() {
                            map.insert((fid.to_string(), iid.to_string()), v);
                        }
                    }
                }
            }
        }
        idx += 1;
    }
    Ok(map)
}
