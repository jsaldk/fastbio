//! PSIPRED `.mtx` profile parser and Stage-1 padded feature slab builder.

use std::fs;
use std::path::Path;

use crate::alphabet::aanum20;

pub const S1_FEAT_DIM: usize = 41;
pub const S1_WIN_HALF: usize = 17;
pub const S1_WIN_LEN: usize = 35;
pub const S1_NUM_IN: usize = S1_WIN_LEN * S1_FEAT_DIM; // 1435

#[derive(Clone, Debug)]
pub struct MtxProfile {
    pub seq: Vec<u8>,
    /// Per-residue 20-AA profile scores in 3-letter alphabetical order
    /// (ALA, ARG, ASN, ASP, CYS, GLN, GLU, GLY, HIS, ILE, LEU, LYS, MET, PHE, PRO, SER, THR, TRP, TYR, VAL).
    pub profile: Vec<[i32; 20]>,
}

/// Column indices (0-based in `.mtx` row) mapped to 3-letter alphabetical AA index (0..20).
const MTX_COL_TO_AA: [(usize, usize); 20] = [
    (1, 0),   // A -> ALA
    (3, 4),   // C -> CYS
    (4, 3),   // D -> ASP
    (5, 6),   // E -> GLU
    (6, 13),  // F -> PHE
    (7, 7),   // G -> GLY
    (8, 8),   // H -> HIS
    (9, 9),   // I -> ILE
    (10, 11), // K -> LYS
    (11, 10), // L -> LEU
    (12, 12), // M -> MET
    (13, 2),  // N -> ASN
    (14, 14), // P -> PRO
    (15, 5),  // Q -> GLN
    (16, 1),  // R -> ARG
    (17, 15), // S -> SER
    (18, 16), // T -> THR
    (19, 19), // V -> VAL
    (20, 17), // W -> TRP
    (22, 18), // Y -> TYR
];

pub fn parse_mtx_file(path: &Path) -> Result<MtxProfile, String> {
    let data = fs::read(path)
        .map_err(|e| format!("Cannot open mtx file '{}': {e}", path.display()))?;
    parse_mtx_bytes(&data)
}

#[inline]
fn parse_i32_fast(bytes: &[u8]) -> Option<i32> {
    if bytes.is_empty() {
        return None;
    }
    let (neg, mut i) = if bytes[0] == b'-' {
        (true, 1)
    } else if bytes[0] == b'+' {
        (false, 1)
    } else {
        (false, 0)
    };
    if i >= bytes.len() {
        return None;
    }
    let mut v: i64 = 0;
    while i < bytes.len() {
        let d = bytes[i].wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        v = v * 10 + (d as i64);
        i += 1;
    }
    Some(if neg { -v as i32 } else { v as i32 })
}

pub fn parse_mtx_bytes(data: &[u8]) -> Result<MtxProfile, String> {
    let mut lines = data.split(|&b| b == b'\n');

    // Line 1: sequence length
    let mut naa: Option<usize> = None;
    for l in lines.by_ref() {
        let s = trim_ascii(l);
        if s.is_empty() {
            continue;
        }
        let tok = s.split(|b| b.is_ascii_whitespace()).next().unwrap_or(b"");
        let n = parse_i32_fast(tok)
            .ok_or_else(|| "Bad mtx file - no sequence length!".to_string())?;
        if n <= 0 {
            return Err("Bad mtx file - invalid sequence length!".to_string());
        }
        naa = Some(n as usize);
        break;
    }
    let naa = naa.ok_or_else(|| "Bad mtx file - no sequence length!".to_string())?;

    // Line 2: sequence string
    let mut seq: Option<Vec<u8>> = None;
    for l in lines.by_ref() {
        let s = trim_ascii(l);
        if s.is_empty() {
            continue;
        }
        let tok = s.split(|b| b.is_ascii_whitespace()).next().unwrap_or(b"");
        seq = Some(tok.to_vec());
        break;
    }
    let seq = seq.ok_or_else(|| "Bad mtx file - no sequence!".to_string())?;
    if seq.len() < naa {
        return Err("Bad mtx file - sequence shorter than declared length!".to_string());
    }
    let seq = seq[..naa].to_vec();

    // Scan for first matrix row starting with "-32768 "
    let mut first_row: Option<&[u8]> = None;
    for l in lines.by_ref() {
        if l.starts_with(b"-32768 ") {
            first_row = Some(l);
            break;
        }
    }
    let first_row = first_row.ok_or_else(|| "Bad mtx file!".to_string())?;

    let mut profile = Vec::with_capacity(naa);
    let mut cur = Some(first_row);
    for _ in 0..naa {
        let row_bytes = cur.ok_or_else(|| "Bad mtx format!".to_string())?;
        let mut vals = [0i32; 20];
        let mut col_idx = 0usize;
        let mut parsed_count = 0usize;
        let mut map_cursor = 0usize;
        let mut p = 0usize;
        let n = row_bytes.len();

        while p < n && map_cursor < 20 {
            while p < n && row_bytes[p].is_ascii_whitespace() {
                p += 1;
            }
            if p >= n {
                break;
            }
            let start = p;
            while p < n && !row_bytes[p].is_ascii_whitespace() {
                p += 1;
            }
            if col_idx == MTX_COL_TO_AA[map_cursor].0 {
                let v = parse_i32_fast(&row_bytes[start..p])
                    .ok_or_else(|| "Bad mtx format!".to_string())?;
                vals[MTX_COL_TO_AA[map_cursor].1] = v;
                map_cursor += 1;
                parsed_count += 1;
            }
            col_idx += 1;
        }

        if parsed_count != 20 {
            return Err("Bad mtx format!".to_string());
        }
        profile.push(vals);
        cur = lines.next();
    }

    Ok(MtxProfile { seq, profile })
}

#[inline]
fn trim_ascii(mut s: &[u8]) -> &[u8] {
    while let Some(&b) = s.first() {
        if b.is_ascii_whitespace() {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&b) = s.last() {
        if b.is_ascii_whitespace() {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

/// Padded feature slab for a batch of sequences.
/// Each sequence of length `L` occupies `L + 34` rows of 41 floats (`17` leading pad rows,
/// `L` residue rows, `17` trailing pad rows). Residue `r` of sequence `s` has its exact
/// 35-residue input window at `&feat_slab[res_feat_row[global_r] * 41 .. + 1435]`.
pub struct Stage1FeatSlab {
    pub feat_slab: Vec<f32>,
    pub n_feat_rows: u32,
    pub res_feat_row: Vec<u32>,
    pub seq_offsets: Vec<usize>,
}

pub fn build_stage1_feat_slab(profiles: &[MtxProfile]) -> Stage1FeatSlab {
    let mut total_res = 0usize;
    let mut total_rows = 0usize;
    for p in profiles {
        total_res += p.seq.len();
        total_rows += p.seq.len() + 2 * S1_WIN_HALF;
    }

    let mut feat_slab = vec![0.0f32; total_rows * S1_FEAT_DIM];
    let mut res_feat_row = Vec::with_capacity(total_res);
    let mut seq_offsets = Vec::with_capacity(profiles.len() + 1);
    seq_offsets.push(0);

    let mut row_cursor = 0usize;
    for p in profiles {
        let len = p.seq.len();
        // Leading 17 pad rows: col 40 = 1.0
        for r in 0..S1_WIN_HALF {
            feat_slab[(row_cursor + r) * S1_FEAT_DIM + 40] = 1.0f32;
        }
        // Residue rows
        for i in 0..len {
            let base = (row_cursor + S1_WIN_HALF + i) * S1_FEAT_DIM;
            let prof = &p.profile[i];
            for aa in 0..20 {
                feat_slab[base + aa] = ((prof[aa] as f64) / 1000.0) as f32;
            }
            let aa = aanum20(p.seq[i]);
            if aa < 20 {
                feat_slab[base + 20 + aa] = 1.0f32;
            } else {
                feat_slab[base + 40] = 1.0f32;
            }
            res_feat_row.push((row_cursor + i) as u32);
        }
        // Trailing 17 pad rows: col 40 = 1.0
        for r in 0..S1_WIN_HALF {
            feat_slab[(row_cursor + S1_WIN_HALF + len + r) * S1_FEAT_DIM + 40] = 1.0f32;
        }
        row_cursor += len + 2 * S1_WIN_HALF;
        seq_offsets.push(res_feat_row.len());
    }

    Stage1FeatSlab {
        feat_slab,
        n_feat_rows: total_rows as u32,
        res_feat_row,
        seq_offsets,
    }
}
