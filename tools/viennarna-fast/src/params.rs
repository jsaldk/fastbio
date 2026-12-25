use crate::params_data::*;
use crate::simd::INF;

pub const TURN: usize = 3;
pub const MAXLOOP: usize = 30;
pub const GASCONST: f64 = 1.98717; // cal / (mol * K)
pub const K0: f64 = 273.15;
pub const TMEASURE: f64 = 310.15; // 37.0 + 273.15

pub const REV_PAIR: [u8; 7] = [0, 2, 1, 4, 3, 6, 5];

#[derive(Clone, Debug)]
pub struct FoldConfig {
    pub temp_c: f64,
    pub dangles: i32,       // 0, 1, 2 (default 2)
    pub no_lp: bool,        // --noLP
    pub no_gu: bool,        // --noGU
    pub no_closing_gu: bool,// --noClosingGU
    pub no_tetra: bool,     // -4 / --noTetra
    pub circ: bool,         // -c / --circ
    pub partfunc: bool,     // -p / --partfunc
    pub mea: bool,          // --MEA
    pub mea_gamma: f64,     // default 1.0
    pub no_ps: bool,        // --noPS
    pub no_dp: bool,        // --noDP
    pub no_conv: bool,      // --noconv
    pub max_bp_span: i32,   // -1 = unlimited
}

impl Default for FoldConfig {
    fn default() -> Self {
        Self {
            temp_c: 37.0,
            dangles: 2,
            no_lp: false,
            no_gu: false,
            no_closing_gu: false,
            no_tetra: false,
            circ: false,
            partfunc: false,
            mea: false,
            mea_gamma: 1.0,
            no_ps: false,
            no_dp: false,
            no_conv: false,
            max_bp_span: -1,
        }
    }
}

#[inline(always)]
pub fn encode_base(b: u8) -> u8 {
    match b {
        b'A' | b'a' => 1,
        b'C' | b'c' => 2,
        b'G' | b'g' => 3,
        b'U' | b'u' | b'T' | b't' => 4,
        _ => 0,
    }
}

pub fn encode_seq(seq: &[u8]) -> Vec<u8> {
    seq.iter().map(|&b| encode_base(b)).collect()
}

pub fn encode_seq_into(seq: &[u8], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(seq.len());
    out.extend(seq.iter().map(|&b| encode_base(b)));
}

pub fn normalize_rna_seq(seq: &str, no_conv: bool) -> String {
    let mut out = String::with_capacity(seq.len());
    for ch in seq.chars() {
        if ch.is_ascii_whitespace() {
            continue;
        }
        let u = ch.to_ascii_uppercase();
        if !no_conv && u == 'T' {
            out.push('U');
        } else {
            out.push(u);
        }
    }
    out
}

const PAIR_TYPE_LUT: [[u8; 5]; 5] = [
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 5], // A-U
    [0, 0, 0, 1, 0], // C-G
    [0, 0, 2, 0, 3], // G-C, G-U
    [0, 6, 0, 4, 0], // U-A, U-G
];

#[inline(always)]
pub fn pair_type_raw(a: u8, b: u8) -> u8 {
    if a < 5 && b < 5 {
        PAIR_TYPE_LUT[a as usize][b as usize]
    } else {
        0
    }
}

#[inline(always)]
pub fn pair_type(a: u8, b: u8, no_gu: bool) -> u8 {
    let t = pair_type_raw(a, b);
    if no_gu && (t == 3 || t == 4) {
        0
    } else {
        t
    }
}

#[inline(always)]
pub fn rescale(dg37: i32, dh: i32, temp_c: f64) -> i32 {
    let tk = temp_c + K0;
    let val = (dh as f64) - (tk / TMEASURE) * ((dh - dg37) as f64);
    val as i32
}

#[inline(always)]
pub fn rescale_clamp_neg(dg37: i32, dh: i32, temp_c: f64) -> i32 {
    let v = rescale(dg37, dh, temp_c);
    if v > 0 { 0 } else { v }
}

#[inline(always)]
pub fn pack_bases(slice: &[u8]) -> u32 {
    let mut k = 0u32;
    for &b in slice {
        k = (k << 3) | (b as u32);
    }
    k
}

#[derive(Clone)]
pub struct EnergyParams {
    pub temp_c: f64,
    pub kt_dcal: f64,
    pub kt_kcal: f64,
    pub lxc: f64,
    pub terminal_au: i32,
    pub ml_closing: i32,
    pub ml_intern: i32,
    pub ml_base: i32,
    pub ninio: i32,
    pub max_ninio: i32,
    pub hairpin: [i32; 31],
    pub bulge: [i32; 31],
    pub internal: [i32; 31],
    pub stack: [[i32; 7]; 7],
    pub dangle5: [[i32; 5]; 7],
    pub dangle3: [[i32; 5]; 7],
    pub mismatch_h: [[[i32; 5]; 5]; 7],
    pub mismatch_i: [[[i32; 5]; 5]; 7],
    pub mismatch_1ni: [[[i32; 5]; 5]; 7],
    pub mismatch_23i: [[[i32; 5]; 5]; 7],
    pub mismatch_m: [[[i32; 5]; 5]; 7],
    pub mismatch_ext: [[[i32; 5]; 5]; 7],
    pub int11: Vec<i32>, // 576
    pub int21: Vec<i32>, // 2304
    pub int22: Vec<i32>, // 9216
    pub triloops: Vec<(u32, i32)>,
    pub tetraloops: Vec<(u32, i32)>,
    pub hexaloops: Vec<(u32, i32)>,
    /// Precomputed internal[u1 + u2] + min(max_ninio, |u1 - u2| * ninio)
    /// indexed by u1 * 32 + (30 - u2) for SIMD generic internal loop sweep.
    pub size_ninio_rev: [i32; 32 * 32],
}

impl EnergyParams {
    pub fn new(temp_c: f64) -> Self {
        let tk = temp_c + K0;
        let kt_kcal = GASCONST * tk / 1000.0;
        let kt_dcal = GASCONST * tk / 10.0;
        let lxc = LXC_37 * (tk / TMEASURE);

        let terminal_au = rescale(TERMINAL_AU_37, TERMINAL_AU_DH, temp_c);
        let ml_closing = rescale(ML_CLOSING_37, ML_CLOSING_DH, temp_c);
        let ml_intern = rescale(ML_INTERN_37, ML_INTERN_DH, temp_c);
        let ml_base = rescale(ML_BASE_37, ML_BASE_DH, temp_c);
        let ninio = rescale(NINIO_37, NINIO_DH, temp_c);
        let max_ninio = MAX_NINIO;

        let mut hairpin = [0i32; 31];
        let mut bulge = [0i32; 31];
        let mut internal = [0i32; 31];
        for i in 0..31 {
            hairpin[i] = rescale(HAIRPIN_37[i], HAIRPIN_DH[i], temp_c);
            bulge[i] = rescale(BULGE_37[i], BULGE_DH[i], temp_c);
            internal[i] = rescale(INTERNAL_37[i], INTERNAL_DH[i], temp_c);
        }

        let mut stack = [[0i32; 7]; 7];
        for i in 0..7 {
            for j in 0..7 {
                stack[i][j] = rescale(STACK_37[i][j], STACK_DH[i][j], temp_c);
            }
        }

        let mut dangle5 = [[0i32; 5]; 7];
        let mut dangle3 = [[0i32; 5]; 7];
        for i in 0..7 {
            for j in 0..5 {
                dangle5[i][j] = rescale_clamp_neg(DANGLE5_37[i][j], DANGLE5_DH[i][j], temp_c);
                dangle3[i][j] = rescale_clamp_neg(DANGLE3_37[i][j], DANGLE3_DH[i][j], temp_c);
            }
        }

        let mut mismatch_h = [[[0i32; 5]; 5]; 7];
        let mut mismatch_i = [[[0i32; 5]; 5]; 7];
        let mut mismatch_1ni = [[[0i32; 5]; 5]; 7];
        let mut mismatch_23i = [[[0i32; 5]; 5]; 7];
        let mut mismatch_m = [[[0i32; 5]; 5]; 7];
        let mut mismatch_ext = [[[0i32; 5]; 5]; 7];
        for t in 0..7 {
            for x in 0..5 {
                for y in 0..5 {
                    mismatch_h[t][x][y] = rescale(MISMATCH_H_37[t][x][y], MISMATCH_H_DH[t][x][y], temp_c);
                    mismatch_i[t][x][y] = rescale(MISMATCH_I_37[t][x][y], MISMATCH_I_DH[t][x][y], temp_c);
                    mismatch_1ni[t][x][y] = rescale(MISMATCH_1NI_37[t][x][y], MISMATCH_1NI_DH[t][x][y], temp_c);
                    mismatch_23i[t][x][y] = rescale(MISMATCH_23I_37[t][x][y], MISMATCH_23I_DH[t][x][y], temp_c);
                    mismatch_m[t][x][y] = rescale_clamp_neg(MISMATCH_M_37[t][x][y], MISMATCH_M_DH[t][x][y], temp_c);
                    mismatch_ext[t][x][y] = rescale_clamp_neg(MISMATCH_EXT_37[t][x][y], MISMATCH_EXT_DH[t][x][y], temp_c);
                }
            }
        }

        let int11: Vec<i32> = INT11_37
            .iter()
            .zip(INT11_DH.iter())
            .map(|(&g, &h)| rescale(g as i32, h as i32, temp_c))
            .collect();
        let int21: Vec<i32> = INT21_37
            .iter()
            .zip(INT21_DH.iter())
            .map(|(&g, &h)| rescale(g as i32, h as i32, temp_c))
            .collect();
        let int22: Vec<i32> = INT22_37
            .iter()
            .zip(INT22_DH.iter())
            .map(|(&g, &h)| rescale(g as i32, h as i32, temp_c))
            .collect();

        let triloops: Vec<(u32, i32)> = TRILOOPS
            .iter()
            .map(|(s, g, h)| {
                let enc: Vec<u8> = s.iter().map(|&c| encode_base(c)).collect();
                (pack_bases(&enc), rescale(*g, *h, temp_c))
            })
            .collect();
        let tetraloops: Vec<(u32, i32)> = TETRALOOPS
            .iter()
            .map(|(s, g, h)| {
                let enc: Vec<u8> = s.iter().map(|&c| encode_base(c)).collect();
                (pack_bases(&enc), rescale(*g, *h, temp_c))
            })
            .collect();
        let hexaloops: Vec<(u32, i32)> = HEXALOOPS
            .iter()
            .map(|(s, g, h)| {
                let enc: Vec<u8> = s.iter().map(|&c| encode_base(c)).collect();
                (pack_bases(&enc), rescale(*g, *h, temp_c))
            })
            .collect();

        let mut size_ninio_rev = [INF; 32 * 32];
        for u1 in 1..=30usize {
            for u2 in 1..=(30 - u1) {
                let diff = u1.abs_diff(u2) as i32;
                let asym = (diff * ninio).min(max_ninio);
                size_ninio_rev[u1 * 32 + (30 - u2)] = internal[u1 + u2] + asym;
            }
        }

        Self {
            temp_c,
            kt_dcal,
            kt_kcal,
            lxc,
            terminal_au,
            ml_closing,
            ml_intern,
            ml_base,
            ninio,
            max_ninio,
            hairpin,
            bulge,
            internal,
            stack,
            dangle5,
            dangle3,
            mismatch_h,
            mismatch_i,
            mismatch_1ni,
            mismatch_23i,
            mismatch_m,
            mismatch_ext,
            int11,
            int21,
            int22,
            triloops,
            tetraloops,
            hexaloops,
            size_ninio_rev,
        }
    }

    #[inline(always)]
    pub fn e_int11(&self, t1: u8, t2: u8, x: u8, y: u8) -> i32 {
        if t1 == 0 || t2 == 0 || x == 0 || y == 0 {
            return self.internal[2] + self.mismatch_1ni[t1 as usize][x as usize][y as usize];
        }
        let idx = ((((t1 as usize - 1) * 6 + (t2 as usize - 1)) * 4 + (x as usize - 1)) * 4)
            + (y as usize - 1);
        self.int11[idx]
    }

    #[inline(always)]
    pub fn e_int21(&self, t1: u8, t2: u8, x: u8, y: u8, z: u8) -> i32 {
        if t1 == 0 || t2 == 0 || x == 0 || y == 0 || z == 0 {
            return self.internal[3] + self.ninio;
        }
        let idx = (((((t1 as usize - 1) * 6 + (t2 as usize - 1)) * 4 + (x as usize - 1)) * 4
            + (y as usize - 1))
            * 4)
            + (z as usize - 1);
        self.int21[idx]
    }

    #[inline(always)]
    pub fn e_int22(&self, t1: u8, t2: u8, x1: u8, x2: u8, y2: u8, y1: u8) -> i32 {
        if t1 == 0 || t2 == 0 || x1 == 0 || x2 == 0 || y2 == 0 || y1 == 0 {
            return self.internal[4];
        }
        let idx = ((((((t1 as usize - 1) * 6 + (t2 as usize - 1)) * 4 + (x1 as usize - 1)) * 4
            + (x2 as usize - 1))
            * 4
            + (y2 as usize - 1))
            * 4)
            + (y1 as usize - 1);
        self.int22[idx]
    }

    #[inline(always)]
    pub fn e_hairpin(&self, seq: &[u8], i: usize, j: usize, t: u8, no_tetra: bool) -> i32 {
        let size = j - i - 1;
        if size < TURN {
            return INF;
        }
        if !no_tetra {
            if size == 3 {
                let key = pack_bases(&seq[i..=j]);
                for &(k, e) in &self.triloops {
                    if k == key {
                        return e;
                    }
                }
                return self.hairpin[3] + if t > 2 { self.terminal_au } else { 0 };
            } else if size == 4 {
                let key = pack_bases(&seq[i..=j]);
                for &(k, e) in &self.tetraloops {
                    if k == key {
                        return e;
                    }
                }
            } else if size == 6 {
                let key = pack_bases(&seq[i..=j]);
                for &(k, e) in &self.hexaloops {
                    if k == key {
                        return e;
                    }
                }
            }
        }
        let mut e = if size <= MAXLOOP {
            self.hairpin[size]
        } else {
            self.hairpin[30] + (self.lxc * ((size as f64) / 30.0).ln()) as i32
        };
        let s1 = seq[i + 1] as usize;
        let s2 = seq[j - 1] as usize;
        if size == 3 {
            // Note: with -4 (--noTetra), ViennaRNA 2.5.1 falls through to mismatchH on size 3
            e += self.mismatch_h[t as usize][s1][s2];
        } else {
            e += self.mismatch_h[t as usize][s1][s2];
        }
        e
    }

    /// Circular exterior hairpin: closing pair is (j, i) with reversed pair type rt = rev(t),
    /// loop bases wrap around: seq[j+1..n] followed by seq[0..i].
    pub fn e_hairpin_circ(&self, seq: &[u8], i: usize, j: usize, rt: u8, no_tetra: bool) -> i32 {
        let n = seq.len();
        let size = n - (j - i + 1);
        if size < TURN {
            return INF;
        }
        let mut buf = [0u8; 8];
        if !no_tetra && (size == 3 || size == 4 || size == 6) {
            let mut pos = 0;
            buf[pos] = seq[j];
            pos += 1;
            for &b in &seq[(j + 1)..n] {
                buf[pos] = b;
                pos += 1;
            }
            for &b in &seq[..=i] {
                buf[pos] = b;
                pos += 1;
            }
            let key = pack_bases(&buf[..pos]);
            if size == 3 {
                for &(k, e) in &self.triloops {
                    if k == key {
                        return e;
                    }
                }
                return self.hairpin[3] + if rt > 2 { self.terminal_au } else { 0 };
            } else if size == 4 {
                for &(k, e) in &self.tetraloops {
                    if k == key {
                        return e;
                    }
                }
            } else if size == 6 {
                for &(k, e) in &self.hexaloops {
                    if k == key {
                        return e;
                    }
                }
            }
        }
        let mut e = if size <= MAXLOOP {
            self.hairpin[size]
        } else {
            self.hairpin[30] + (self.lxc * ((size as f64) / 30.0).ln()) as i32
        };
        let s1 = seq[(j + 1) % n] as usize;
        let s2 = seq[(i + n - 1) % n] as usize;
        e += self.mismatch_h[rt as usize][s1][s2];
        e
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn e_loop_int(
        &self,
        t1: u8,
        t2: u8,
        u1: usize,
        u2: usize,
        s_i1: u8,
        s_j1: u8,
        s_p1: u8,
        s_q1: u8,
    ) -> i32 {
        if u1 == 0 && u2 == 0 {
            return self.stack[t1 as usize][t2 as usize];
        }
        let rt2 = REV_PAIR[t2 as usize];
        if u1 == 0 || u2 == 0 {
            let u = u1 + u2;
            let base = if u <= MAXLOOP {
                self.bulge[u]
            } else {
                self.bulge[30] + (self.lxc * ((u as f64) / 30.0).ln()) as i32
            };
            if u == 1 {
                return base + self.stack[t1 as usize][t2 as usize];
            } else {
                let mut e = base;
                if t1 > 2 {
                    e += self.terminal_au;
                }
                if t2 > 2 {
                    e += self.terminal_au;
                }
                return e;
            }
        }
        if u1 == 1 && u2 == 1 {
            return self.e_int11(t1, t2, s_i1, s_j1);
        }
        if u1 == 1 && u2 == 2 {
            return self.e_int21(t1, t2, s_i1, s_j1, s_q1);
        }
        if u1 == 2 && u2 == 1 {
            let rt1 = REV_PAIR[t1 as usize];
            return self.e_int21(rt2, rt1, s_j1, s_p1, s_i1);
        }
        if u1 == 2 && u2 == 2 {
            return self.e_int22(t1, t2, s_i1, s_p1, s_q1, s_j1);
        }
        let usum = u1 + u2;
        let diff = u1.abs_diff(u2) as i32;
        let asym = (diff * self.ninio).min(self.max_ninio);
        let base = if usum <= MAXLOOP {
            self.internal[usum]
        } else {
            self.internal[30] + (self.lxc * ((usum as f64) / 30.0).ln()) as i32
        } + asym;
        if u1 == 1 || u2 == 1 {
            base + self.mismatch_1ni[t1 as usize][s_i1 as usize][s_j1 as usize]
                + self.mismatch_1ni[rt2 as usize][s_q1 as usize][s_p1 as usize]
        } else if usum == 5 {
            // 2x3 or 3x2
            base + self.mismatch_23i[t1 as usize][s_i1 as usize][s_j1 as usize]
                + self.mismatch_23i[rt2 as usize][s_q1 as usize][s_p1 as usize]
        } else {
            base + self.mismatch_i[t1 as usize][s_i1 as usize][s_j1 as usize]
                + self.mismatch_i[rt2 as usize][s_q1 as usize][s_p1 as usize]
        }
    }

    #[inline(always)]
    pub fn e_ext_stem_d02(&self, t: u8, s5: u8, s3: u8, dangles: i32) -> i32 {
        let mut e = if t > 2 { self.terminal_au } else { 0 };
        if dangles == 2 {
            if s5 != 0 && s3 != 0 {
                e += self.mismatch_ext[t as usize][s5 as usize][s3 as usize];
            } else if s5 != 0 {
                e += self.dangle5[t as usize][s5 as usize];
            } else if s3 != 0 {
                e += self.dangle3[t as usize][s3 as usize];
            }
        }
        e
    }

    #[inline(always)]
    pub fn e_ml_stem_d02(&self, t: u8, s5: u8, s3: u8, dangles: i32) -> i32 {
        let mut e = self.ml_intern + if t > 2 { self.terminal_au } else { 0 };
        if dangles == 2 {
            if s5 != 0 && s3 != 0 {
                e += self.mismatch_m[t as usize][s5 as usize][s3 as usize];
            } else if s5 != 0 {
                e += self.dangle5[t as usize][s5 as usize];
            } else if s3 != 0 {
                e += self.dangle3[t as usize][s3 as usize];
            }
        }
        e
    }
}
