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
    let reader = BufReader::new(f);
    let mut out = Vec::new();
    for (idx, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| format!("error reading FAM line {}: {}", idx + 1, e))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split_whitespace().collect();
        if cols.len() < 2 {
            return Err(format!("FAM line {} has fewer than 2 columns", idx + 1));
        }
        out.push(FamEntry {
            fid: cols[0].to_string(),
            iid: cols[1].to_string(),
        });
    }
    Ok(out)
}

pub fn read_bim(path: &str) -> Result<Vec<BimEntry>, String> {
    let f = File::open(path).map_err(|e| format!("cannot open BIM file [{}]: {}", path, e))?;
    let reader = BufReader::new(f);
    let mut out = Vec::new();
    for (idx, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| format!("error reading BIM line {}: {}", idx + 1, e))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split_whitespace().collect();
        if cols.len() < 6 {
            return Err(format!("BIM line {} has fewer than 6 columns", idx + 1));
        }
        let chr_num = cols[0].parse::<i32>().ok();
        let is_autosome = matches!(chr_num, Some(1..=22));
        out.push(BimEntry {
            chr: cols[0].to_string(),
            snp: cols[1].to_string(),
            bp: cols[3].to_string(),
            a1: cols[4].to_string(),
            a2: cols[5].to_string(),
            is_autosome,
        });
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
    let reader = BufReader::new(f);
    let col_idx = 1 + mpheno; // col 0 = FID, col 1 = IID, col 2 = mpheno 1
    let mut map = std::collections::HashMap::new();
    for (idx, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| format!("error reading pheno line {}: {}", idx + 1, e))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split_whitespace().collect();
        if cols.len() <= col_idx {
            continue;
        }
        let val_str = cols[col_idx];
        if val_str.eq_ignore_ascii_case("na") || val_str == "-9" || val_str == "-9.0" {
            continue;
        }
        if let Ok(v) = val_str.parse::<f64>() {
            if v.is_finite() {
                map.insert((cols[0].to_string(), cols[1].to_string()), v);
            }
        }
    }
    Ok(map)
}
