//! Chain preparation: amino-acid numbers, 3Di states and stored (quantized) C-alpha coordinates.

use crate::ffi;
use crate::structure::ChainData;

/// Amino-acid letter -> substitution-matrix index (BLOSUM62 order ACDEFGHIKLMNPQRSTVWYX; ambiguity codes folded).
pub static AA2NUM: [u8; 256] = [
    20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20,
    20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20,
    20, 0, 2, 1, 2, 3, 4, 5, 6, 7, 9, 8, 9, 10, 11, 20, 12, 13, 14, 15, 16, 20, 17, 18, 20, 19, 3, 20, 20, 20, 20, 20,
    20, 0, 2, 1, 2, 3, 4, 5, 6, 7, 9, 8, 9, 10, 11, 20, 12, 13, 14, 15, 16, 20, 17, 18, 20, 19, 3, 20, 20, 20, 20, 20,
    20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20,
    20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20,
    20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20,
    20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 0,
];

pub const THREEDI_LETTERS: &[u8; 21] = b"ACDEFGHIKLMNPQRSTVWYX";

pub struct Prepared {
    pub name: String,
    pub len: usize,
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub z: Vec<f32>,
    pub aa: Vec<u8>,
    pub ss: Vec<u8>,
    pub seq: Vec<u8>,
}

impl Prepared {
    pub fn chain(&self) -> ffi::lol_chain {
        ffi::lol_chain {
            len: self.len as i32,
            x: self.x.as_ptr(),
            y: self.y.as_ptr(),
            z: self.z.as_ptr(),
            aa: self.aa.as_ptr(),
            ss: self.ss.as_ptr(),
            seq: self.seq.as_ptr() as *const std::os::raw::c_char,
        }
    }
}

/// Coordinates as stored by the reference database: 16-bit deltas of milli-Angstrom integers,
/// or plain floats if any delta overflows.
fn quantize(ca: &[[f64; 3]]) -> [Vec<f32>; 3] {
    let n = ca.len();
    let mut overflow = false;
    for d in 0..3 {
        let mut last = (ca[0][d] * 1000.0) as i32;
        for r in ca.iter().skip(1) {
            let cur = (r[d] * 1000.0) as i32;
            let diff = cur.wrapping_sub(last) as i64;
            if (cur as i64 - last as i64) != diff || diff < i16::MIN as i64 || diff > i16::MAX as i64 {
                overflow = true;
            }
            last = cur;
        }
    }
    let mut out = [vec![0f32; n], vec![0f32; n], vec![0f32; n]];
    for d in 0..3 {
        for (i, r) in ca.iter().enumerate() {
            out[d][i] = if overflow { r[d] as f32 } else { ((r[d] * 1000.0) as i32) as f32 / 1000.0f32 };
        }
    }
    out
}

pub fn prepare(c: ChainData) -> Result<Prepared, String> {
    let n = c.seq.len();
    let ca_only = (0..4).all(|i| c.n[i][0].is_nan() && c.c[i][0].is_nan());
    if ca_only {
        return Err(format!(
            "{}: C-alpha-only chain (backbone rebuild is not supported; provide N/C atoms)",
            c.name
        ));
    }
    let flat = |v: &Vec<[f64; 3]>| -> Vec<f64> { v.iter().flat_map(|p| p.iter().copied()).collect() };
    let (ca, nn, cc) = (flat(&c.ca), flat(&c.n), flat(&c.c));
    let mut cb = flat(&c.cb);
    let mut ss = vec![0u8; n];
    unsafe { ffi::lol_threedi(n as i32, ca.as_ptr(), nn.as_ptr(), cc.as_ptr(), cb.as_mut_ptr(), ss.as_mut_ptr()) };
    let [x, y, z] = quantize(&c.ca);
    let aa = c.seq.iter().map(|&b| AA2NUM[b as usize]).collect();
    let mut seq = c.seq;
    seq.push(0);
    Ok(Prepared { name: c.name, len: n, x, y, z, aa, ss, seq })
}
