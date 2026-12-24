//! Ultra-fast exact parallel ASCII weight parser with optional binary cache.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

pub const S1_CONV_K: usize = 369;
pub const S1_NUM_CONV: usize = 1215;
pub const S1_NUM_HID: usize = 40;
pub const S1_NUM_OUT: usize = 3;

pub const S1_W1_LEN: usize = S1_NUM_CONV * S1_CONV_K; // 448_335
pub const S1_W2_LEN: usize = S1_NUM_HID * S1_NUM_CONV; // 48_600
pub const S1_W3_LEN: usize = S1_NUM_OUT * S1_NUM_HID; // 120
pub const S1_B1_LEN: usize = S1_NUM_CONV; // 1_215
pub const S1_B2_LEN: usize = S1_NUM_HID; // 40
pub const S1_B3_LEN: usize = S1_NUM_OUT; // 3
pub const S1_TOTAL_FLOATS: usize =
    S1_W1_LEN + S1_W2_LEN + S1_W3_LEN + S1_B1_LEN + S1_B2_LEN + S1_B3_LEN; // 498_313

pub const S2_NUM_IN: usize = 64;
pub const S2_NUM_HID: usize = 25;
pub const S2_NUM_OUT: usize = 3;
pub const S2_W1_LEN: usize = S2_NUM_HID * S2_NUM_IN; // 1_600
pub const S2_W2_LEN: usize = S2_NUM_OUT * S2_NUM_HID; // 75
pub const S2_B1_LEN: usize = S2_NUM_HID; // 25
pub const S2_B2_LEN: usize = S2_NUM_OUT; // 3
pub const S2_TOTAL_FLOATS: usize = S2_W1_LEN + S2_W2_LEN + S2_B1_LEN + S2_B2_LEN; // 1_703

const CACHE_MAGIC: &[u8; 8] = b"PSIW0001";

#[derive(Clone)]
pub struct Stage1Weights {
    pub w1: Vec<f32>, // [1215 * 369]
    pub b1: Vec<f32>, // [1215]
    pub w2: Vec<f32>, // [40 * 1215]
    pub b2: Vec<f32>, // [40]
    pub w3: Vec<f32>, // [3 * 40]
    pub b3: Vec<f32>, // [3]
}

#[derive(Clone)]
pub struct Stage2Weights {
    pub w1: Vec<f32>, // [25 * 64]
    pub b1: Vec<f32>, // [25]
    pub w2: Vec<f32>, // [3 * 25]
    pub b2: Vec<f32>, // [3]
}

const POW10: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11,
    1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

/// Fast exact decimal-to-f32 parser matching `fscanf("%lf")` cast to `float`.
/// Falls back to std `f64::parse` on >18 significant digits or |exp| > 22.
#[inline]
pub fn parse_f32_exact(tok: &[u8]) -> Result<f32, String> {
    if tok.is_empty() {
        return Err("Empty float token in weights file".to_string());
    }
    let mut i = 0usize;
    let n = tok.len();
    let neg = if tok[i] == b'-' {
        i += 1;
        true
    } else if tok[i] == b'+' {
        i += 1;
        false
    } else {
        false
    };

    let mut mant: u64 = 0;
    let mut digits = 0usize;
    let mut frac_digits = 0i32;
    let mut saw_dot = false;
    let mut saw_any_digit = false;
    let mut overflow = false;

    while i < n {
        let c = tok[i];
        if c.is_ascii_digit() {
            saw_any_digit = true;
            if digits < 18 {
                if mant != 0 || c != b'0' {
                    mant = mant * 10 + ((c - b'0') as u64);
                    digits += 1;
                }
                if saw_dot {
                    frac_digits += 1;
                }
            } else {
                overflow = true;
                if !saw_dot {
                    frac_digits -= 1;
                }
            }
            i += 1;
        } else if c == b'.' && !saw_dot {
            saw_dot = true;
            i += 1;
        } else {
            break;
        }
    }

    if !saw_any_digit {
        return parse_f32_fallback(tok);
    }

    let mut exp10: i32 = -frac_digits;
    if i < n && (tok[i] == b'e' || tok[i] == b'E') {
        i += 1;
        let exp_neg = if i < n && tok[i] == b'-' {
            i += 1;
            true
        } else if i < n && tok[i] == b'+' {
            i += 1;
            false
        } else {
            false
        };
        if i >= n || !tok[i].is_ascii_digit() {
            return parse_f32_fallback(tok);
        }
        let mut ev: i32 = 0;
        while i < n && tok[i].is_ascii_digit() {
            ev = ev.saturating_mul(10).saturating_add((tok[i] - b'0') as i32);
            i += 1;
        }
        exp10 += if exp_neg { -ev } else { ev };
    }

    if i != n || overflow || !(-22..=22).contains(&exp10) {
        return parse_f32_fallback(tok);
    }

    if mant == 0 {
        return Ok(if neg { -0.0f32 } else { 0.0f32 });
    }
    let val = if exp10 >= 0 {
        (mant as f64) * POW10[exp10 as usize]
    } else {
        (mant as f64) / POW10[(-exp10) as usize]
    };
    let signed = if neg { -val } else { val };
    Ok(signed as f32)
}

#[cold]
fn parse_f32_fallback(tok: &[u8]) -> Result<f32, String> {
    let s = std::str::from_utf8(tok).map_err(|_| "Invalid UTF-8 in weights file".to_string())?;
    let v = s
        .parse::<f64>()
        .map_err(|_| format!("Invalid float '{s}' in weights file"))?;
    if !v.is_finite() {
        return Err(format!("Non-finite float '{s}' in weights file"));
    }
    Ok(v as f32)
}

fn parse_chunk_floats(chunk: &[u8]) -> Result<Vec<f32>, String> {
    let mut out = Vec::with_capacity(chunk.len() / 11 + 16);
    let n = chunk.len();
    let mut i = 0usize;
    while i < n {
        while i < n && chunk[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= n {
            break;
        }
        let start = i;
        while i < n && !chunk[i].is_ascii_whitespace() {
            i += 1;
        }
        let v = parse_f32_exact(&chunk[start..i])?;
        if !v.is_finite() {
            return Err("Non-finite value in weights file".to_string());
        }
        out.push(v);
    }
    Ok(out)
}

/// Parse all whitespace-separated floats in `data`, splitting across `threads` when large.
pub fn parse_floats_parallel(data: &[u8], expected: usize, threads: usize) -> Result<Vec<f32>, String> {
    let n_chunks = if data.len() >= 256 * 1024 && threads > 1 {
        threads.min(8)
    } else {
        1
    };

    let raw = if n_chunks == 1 {
        parse_chunk_floats(data)?
    } else {
        let mut bounds = Vec::with_capacity(n_chunks + 1);
        bounds.push(0usize);
        for c in 1..n_chunks {
            let mut pos = (data.len() * c) / n_chunks;
            while pos < data.len() && !data[pos].is_ascii_whitespace() {
                pos += 1;
            }
            bounds.push(pos);
        }
        bounds.push(data.len());

        let mut slices = Vec::with_capacity(n_chunks);
        for c in 0..n_chunks {
            slices.push(&data[bounds[c]..bounds[c + 1]]);
        }

        let results: Vec<Result<Vec<f32>, String>> = std::thread::scope(|s| {
            let handles: Vec<_> = slices
                .into_iter()
                .map(|sl| s.spawn(move || parse_chunk_floats(sl)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().map_err(|_| "Weight parser thread panicked".to_string())?)
                .collect()
        });

        let mut merged = Vec::with_capacity(expected);
        for r in results {
            merged.extend_from_slice(&r?);
        }
        merged
    };

    if raw.len() != expected {
        return Err(format!(
            "Invalid weights file: expected {} floats, found {}",
            expected,
            raw.len()
        ));
    }
    Ok(raw)
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn cache_file_path(cache_dir: &Path, src_path: &Path, expected: usize) -> Option<(PathBuf, u64)> {
    let meta = fs::metadata(src_path).ok()?;
    let len = meta.len();
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let canon = fs::canonicalize(src_path).unwrap_or_else(|_| src_path.to_path_buf());
    let mut sig = Vec::new();
    sig.extend_from_slice(canon.to_string_lossy().as_bytes());
    sig.extend_from_slice(&len.to_le_bytes());
    sig.extend_from_slice(&mtime.to_le_bytes());
    sig.extend_from_slice(&(expected as u64).to_le_bytes());
    let key = fnv1a_64(&sig);
    Some((cache_dir.join(format!("psipred_{key:016x}.wbin")), key))
}

fn try_read_cache(cache_path: &Path, key: u64, expected: usize) -> Option<Vec<f32>> {
    let bytes = fs::read(cache_path).ok()?;
    if bytes.len() != 24 + expected * 4 {
        return None;
    }
    if &bytes[0..8] != CACHE_MAGIC {
        return None;
    }
    let stored_key = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
    let stored_len = u64::from_le_bytes(bytes[16..24].try_into().ok()?) as usize;
    if stored_key != key || stored_len != expected {
        return None;
    }
    let mut out = Vec::with_capacity(expected);
    for chunk in bytes[24..].chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !v.is_finite() {
            return None;
        }
        out.push(v);
    }
    Some(out)
}

fn write_cache(cache_path: &Path, key: u64, vals: &[f32]) {
    if let Some(parent) = cache_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let mut buf = Vec::with_capacity(24 + vals.len() * 4);
    buf.extend_from_slice(CACHE_MAGIC);
    buf.extend_from_slice(&key.to_le_bytes());
    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    let tmp = cache_path.with_extension("tmp");
    if fs::write(&tmp, &buf).is_ok() {
        let _ = fs::rename(&tmp, cache_path);
    }
}

fn load_weight_floats(
    path: &Path,
    expected: usize,
    threads: usize,
    cache_dir: Option<&Path>,
) -> Result<Vec<f32>, String> {
    if let Some(cd) = cache_dir {
        if let Some((cp, key)) = cache_file_path(cd, path, expected) {
            if let Some(vals) = try_read_cache(&cp, key, expected) {
                return Ok(vals);
            }
            let data = fs::read(path)
                .map_err(|e| format!("Cannot open weights file '{}': {e}", path.display()))?;
            let vals = parse_floats_parallel(&data, expected, threads)?;
            write_cache(&cp, key, &vals);
            return Ok(vals);
        }
    }
    let data = fs::read(path)
        .map_err(|e| format!("Cannot open weights file '{}': {e}", path.display()))?;
    parse_floats_parallel(&data, expected, threads)
}

pub fn load_stage1_weights_one(
    path: &Path,
    threads: usize,
    cache_dir: Option<&Path>,
) -> Result<Stage1Weights, String> {
    let vals = load_weight_floats(path, S1_TOTAL_FLOATS, threads, cache_dir)?;
    let mut o = 0usize;
    let w1 = vals[o..o + S1_W1_LEN].to_vec();
    o += S1_W1_LEN;
    let w2 = vals[o..o + S1_W2_LEN].to_vec();
    o += S1_W2_LEN;
    let w3 = vals[o..o + S1_W3_LEN].to_vec();
    o += S1_W3_LEN;
    let b1 = vals[o..o + S1_B1_LEN].to_vec();
    o += S1_B1_LEN;
    let b2 = vals[o..o + S1_B2_LEN].to_vec();
    o += S1_B2_LEN;
    let b3 = vals[o..o + S1_B3_LEN].to_vec();
    Ok(Stage1Weights {
        w1,
        b1,
        w2,
        b2,
        w3,
        b3,
    })
}

/// Load a list of Stage-1 weight files in parallel across threads.
pub fn load_stage1_ensemble(
    paths: &[PathBuf],
    threads: usize,
    cache_dir: Option<&Path>,
) -> Result<Vec<Stage1Weights>, String> {
    if paths.is_empty() {
        return Err("At least one Stage-1 weight file is required".to_string());
    }
    if paths.len() == 1 || threads <= 1 {
        return paths
            .iter()
            .map(|p| load_stage1_weights_one(p, threads, cache_dir))
            .collect();
    }
    let per_file_threads = (threads / paths.len()).max(1);
    std::thread::scope(|s| {
        let handles: Vec<_> = paths
            .iter()
            .map(|p| s.spawn(move || load_stage1_weights_one(p, per_file_threads, cache_dir)))
            .collect();
        let mut out = Vec::with_capacity(paths.len());
        for h in handles {
            let res = h
                .join()
                .map_err(|_| "Stage-1 weight loader thread panicked".to_string())??;
            out.push(res);
        }
        Ok(out)
    })
}

pub fn load_stage2_weights(
    path: &Path,
    cache_dir: Option<&Path>,
) -> Result<Stage2Weights, String> {
    let vals = load_weight_floats(path, S2_TOTAL_FLOATS, 1, cache_dir)?;
    let mut o = 0usize;
    let w1 = vals[o..o + S2_W1_LEN].to_vec();
    o += S2_W1_LEN;
    let w2 = vals[o..o + S2_W2_LEN].to_vec();
    o += S2_W2_LEN;
    let b1 = vals[o..o + S2_B1_LEN].to_vec();
    o += S2_B1_LEN;
    let b2 = vals[o..o + S2_B2_LEN].to_vec();
    Ok(Stage2Weights { w1, b1, w2, b2 })
}
