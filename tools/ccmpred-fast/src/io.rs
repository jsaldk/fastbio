//! Output contact matrix writer (`.mat`), raw model writer (`-r`), and
//! initial weights reader (`-i`) matching upstream CCMpred formats.

use std::fs::File;
use std::io::{BufWriter, Write};

/// Format a float identically to C `%.20e` (two-digit signed exponent `e+00`, `e-01`, ...).
#[inline]
pub fn write_sci20<W: Write>(w: &mut W, val: f64) -> std::io::Result<()> {
    let v = if val == 0.0 { 0.0 } else { val };
    let s = format!("{:.20e}", v);
    // Rust emits e0 / e-1 / e12; normalize to C printf e+00 / e-01 / e+12.
    if let Some(pos) = s.find('e') {
        w.write_all(&s.as_bytes()[..=pos])?;
        let exp_str = &s[pos + 1..];
        let (sign, digits) = if let Some(rest) = exp_str.strip_prefix('-') {
            ('-', rest)
        } else if let Some(rest) = exp_str.strip_prefix('+') {
            ('+', rest)
        } else {
            ('+', exp_str)
        };
        if digits.len() == 1 {
            write!(w, "{}0{}", sign, digits)
        } else {
            write!(w, "{}{}", sign, digits)
        }
    } else {
        w.write_all(s.as_bytes())
    }
}

/// Write `L x L` tab-separated contact score matrix (matching stock CCMpred `.mat`).
pub fn write_contact_matrix(path: &str, l: usize, mat: &[f64]) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("Cannot create '{}': {}", path, e))?;
    let mut w = BufWriter::with_capacity(1 << 16, f);
    for i in 0..l {
        for j in 0..l {
            if j > 0 {
                w.write_all(b"\t").map_err(|e| e.to_string())?;
            }
            write_sci20(&mut w, mat[i * l + j]).map_err(|e| e.to_string())?;
        }
        w.write_all(b"\t\n").map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| format!("Write error on '{}': {}", path, e))
}

/// Write raw Potts parameters (`v` and upper-triangle `e_{ij}`) in CCMpred `-r` format.
pub fn write_raw_model(path: &str, l: usize, v: &[f32], e_u: &[f32]) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("Cannot create '{}': {}", path, e))?;
    let mut w = BufWriter::with_capacity(1 << 18, f);
    for i in 0..l {
        for a in 0..20 {
            if a > 0 {
                w.write_all(b"\t").map_err(|e| e.to_string())?;
            }
            write!(w, "{:.6}", v[i * 20 + a]).map_err(|e| e.to_string())?;
        }
        w.write_all(b"\t\n").map_err(|e| e.to_string())?;
    }
    let mut pair_idx = 0usize;
    for i in 0..l {
        for j in (i + 1)..l {
            writeln!(w, "# {} {}", i, j).map_err(|e| e.to_string())?;
            let base = pair_idx * 441;
            for a in 0..21 {
                for b in 0..21 {
                    if b > 0 {
                        w.write_all(b"\t").map_err(|e| e.to_string())?;
                    }
                    write_sci20(&mut w, e_u[base + a * 21 + b] as f64)
                        .map_err(|e| e.to_string())?;
                }
                w.write_all(b"\t\n").map_err(|e| e.to_string())?;
            }
            pair_idx += 1;
        }
    }
    w.flush().map_err(|e| format!("Write error on '{}': {}", path, e))
}

/// Read initial Potts parameters (`-i INIFILE`) in CCMpred raw model format.
pub fn read_init_model(path: &str, l: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
    let content = std::fs::read_to_string(path)
        .map_err(|e| format!("Cannot read init file '{}': {}", path, e))?;
    let lines: Vec<&str> = content.lines().map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
    if lines.len() < l {
        return Err(format!(
            "Init file '{}' has too few lines ({} < L={})",
            path,
            lines.len(),
            l
        ));
    }
    let mut v = vec![0.0f32; l * 20];
    for i in 0..l {
        let toks: Vec<&str> = lines[i].split_whitespace().collect();
        if toks.len() < 20 {
            return Err(format!(
                "Init file '{}' line {} has {} columns (expected 20)",
                path,
                i + 1,
                toks.len()
            ));
        }
        for a in 0..20 {
            let val: f32 = toks[a].parse().map_err(|_| {
                format!("Invalid float '{}' in '{}' line {}", toks[a], path, i + 1)
            })?;
            if !val.is_finite() {
                return Err(format!("Non-finite float in '{}' line {}", path, i + 1));
            }
            v[i * 20 + a] = val;
        }
    }

    let n_pairs = l * (l - 1) / 2;
    let mut e_u = vec![0.0f32; n_pairs * 441];
    let pair_index = |i: usize, j: usize| -> usize {
        // Upper triangle i < j: i*L - i*(i+1)/2 + (j - i - 1)
        i * l - i * (i + 1) / 2 + (j - i - 1)
    };

    let mut idx = l;
    while idx < lines.len() {
        let hdr = lines[idx];
        if !hdr.starts_with('#') {
            return Err(format!(
                "Expected '# i j' header in '{}' at line {}, got '{}'",
                path,
                idx + 1,
                hdr
            ));
        }
        let parts: Vec<&str> = hdr[1..].split_whitespace().collect();
        if parts.len() != 2 {
            return Err(format!("Malformed pair header '{}' in '{}'", hdr, path));
        }
        let pi: usize = parts[0].parse().map_err(|_| format!("Bad index in '{}'", hdr))?;
        let pj: usize = parts[1].parse().map_err(|_| format!("Bad index in '{}'", hdr))?;
        if pi >= l || pj >= l || pi == pj {
            return Err(format!("Out-of-range pair ({}, {}) for L={}", pi, pj, l));
        }
        if idx + 21 >= lines.len() {
            return Err(format!("Truncated 21x21 block for pair ({}, {})", pi, pj));
        }
        let (lo, hi, transpose) = if pi < pj { (pi, pj, false) } else { (pj, pi, true) };
        let base = pair_index(lo, hi) * 441;
        for a in 0..21 {
            let toks: Vec<&str> = lines[idx + 1 + a].split_whitespace().collect();
            if toks.len() < 21 {
                return Err(format!(
                    "Short row {} in pair ({}, {}) of '{}'",
                    a, pi, pj, path
                ));
            }
            for b in 0..21 {
                let val: f32 = toks[b].parse().map_err(|_| {
                    format!("Invalid float '{}' in pair ({}, {})", toks[b], pi, pj)
                })?;
                if !val.is_finite() {
                    return Err(format!("Non-finite float in pair ({}, {})", pi, pj));
                }
                if !transpose {
                    e_u[base + a * 21 + b] = val;
                } else {
                    e_u[base + b * 21 + a] = val;
                }
            }
        }
        idx += 22;
    }
    Ok((v, e_u))
}
