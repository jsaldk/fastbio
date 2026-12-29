//! Exact scaled-integer Gotoh kernels.
//!
//! When every score and penalty is a multiple of 1/S (S a power of two
//! <= 64) and all intermediate values stay below 2^24/S, the float/double
//! arithmetic of EMBOSS is exact, so it can be replayed in i32 after scaling
//! by S. The traceback heuristics of EMBOSS only ever compare values that
//! are local to a cell or its neighbours, so instead of the four full float
//! matrices EMBOSS keeps (16 bytes/cell for needle, 8 for water) we store a
//! single byte of decision bits per cell.
//!
//! Layout of every batch: `L` lanes (pairs that share sequence a), trace
//! index `(y * maxlenb + x) * L + lane`.

use crate::align::{Aln, Op};

pub const NEG_INF: i32 = i32::MIN;

// needle trace bits
pub const N_L: u8 = 1; // IX[y][x-1] - IX[y][x] == ge_row(y)
pub const N_D: u8 = 2; // IY[y-1][x] - IY[y][x] == ge_col(x)
pub const N_G: u8 = 4; // M >= IX && M >= IY
pub const N_EX: u8 = 8; // E_FPEQ(M, IX)
pub const N_EY: u8 = 16; // E_FPEQ(M, IY)
pub const N_XY: u8 = 32; // IX >= IY

// water trace bits
pub const W_LEFT: u8 = 1;
pub const W_DOWN: u8 = 2;
pub const W_EO: u8 = 4; // E[y][x] == H[y][x-1] - go
pub const W_EE: u8 = 8; // E[y][x] == E[y][x-1] - ge
pub const W_FO: u8 = 16; // F[y][x] == H[y-1][x] - go
pub const W_FE: u8 = 32; // F[y][x] == F[y-1][x] - ge
pub const W_HPOS: u8 = 64; // H[y][x] > 0

#[derive(Clone, Copy, Debug)]
pub struct IntParams {
    pub scale: i32,
    pub go: i32,
    pub ge: i32,
    pub ego: i32,
    pub ege: i32,
    /// E_FPEQ(a, b, U_FEPS) with a == b holds iff |b| < 32 (in float).
    pub thr: i32,
}

/// Scaled substitution table restricted to the symbols that occur in a.
pub struct Query {
    pub codes: Vec<u8>,
    /// a re-indexed into `rows`
    pub arow: Vec<u8>,
    /// rows[r][c] = scaled sub(code_of_row_r, c) for every matrix code c
    pub rows: Vec<Vec<i32>>,
    pub msize: usize,
}

impl Query {
    pub fn new(codes: &[u8], sub_scaled: &dyn Fn(u8, u8) -> i32, msize: usize) -> Query {
        let mut map = [255u8; 256];
        let mut rows: Vec<Vec<i32>> = Vec::new();
        let mut arow = Vec::with_capacity(codes.len());
        for &c in codes {
            if map[c as usize] == 255 {
                map[c as usize] = rows.len() as u8;
                rows.push((0..msize).map(|k| sub_scaled(c, k as u8)).collect());
            }
            arow.push(map[c as usize]);
        }
        Query { codes: codes.to_vec(), arow, rows, msize }
    }
    #[inline]
    pub fn s(&self, y: usize, bcode: u8) -> i32 {
        self.rows[self.arow[y] as usize][bcode as usize]
    }
}

/// Profile `[row][x][lane]` of scaled scores; padding columns score 0.
/// Iterates sequentially over output (`row`, `x`, `lane`) to avoid strided writes.
pub fn build_profile_into(q: &Query, bs: &[&[u8]], lanes: usize, maxlenb: usize, prof: &mut Vec<i32>) {
    let nrows = q.rows.len();
    let w = maxlenb * lanes;
    let total = nrows * w;
    prof.clear();
    prof.resize(total, 0);
    for r in 0..nrows {
        let row = &q.rows[r];
        let base = r * w;
        for x in 0..maxlenb {
            let off = base + x * lanes;
            for (l, b) in bs.iter().enumerate() {
                if x < b.len() {
                    prof[off + l] = row[b[x] as usize];
                }
            }
        }
    }
}

pub fn build_profile(q: &Query, bs: &[&[u8]], lanes: usize, maxlenb: usize) -> Vec<i32> {
    let mut prof = Vec::new();
    build_profile_into(q, bs, lanes, maxlenb, &mut prof);
    prof
}

/// 16-bit profile for the narrow kernels (values proven to fit by the caller).
/// Iterates sequentially over output (`row`, `x`, `lane`) to avoid strided writes.
pub fn build_profile16_into(q: &Query, bs: &[&[u8]], lanes: usize, maxlenb: usize, prof: &mut Vec<i16>) {
    let nrows = q.rows.len();
    let w = maxlenb * lanes;
    let total = nrows * w;
    prof.clear();
    prof.resize(total, 0);
    for r in 0..nrows {
        let row = &q.rows[r];
        let base = r * w;
        for x in 0..maxlenb {
            let off = base + x * lanes;
            for (l, b) in bs.iter().enumerate() {
                if x < b.len() {
                    prof[off + l] = row[b[x] as usize] as i16;
                }
            }
        }
    }
}

pub fn build_profile16(q: &Query, bs: &[&[u8]], lanes: usize, maxlenb: usize) -> Vec<i16> {
    let mut prof = Vec::new();
    build_profile16_into(q, bs, lanes, maxlenb, &mut prof);
    prof
}

// ---------------------------------------------------------------- needle

#[derive(Default)]
pub struct NeedleBorders {
    /// [y][3][lane]: M, IX, IY of column 0
    pub col0: Vec<i32>,
    /// [x][3][lane]: M, IX, IY of row 0
    pub row0: Vec<i32>,
}

#[allow(clippy::too_many_arguments)]
pub fn needle_borders_into(
    q: &Query, bs: &[&[u8]], lanes: usize, maxlenb: usize, p: &IntParams,
    trace: &mut [u8], nb: &mut NeedleBorders, scratch: &mut Vec<i32>,
) {
    let lena = q.codes.len();
    nb.col0.clear();
    nb.col0.resize(lena * 3 * lanes, 0);
    nb.row0.clear();
    nb.row0.resize(maxlenb * 3 * lanes, 0);
    let sn = 3 * lena + 3 * maxlenb;
    scratch.resize(sn, 0);
    let (cols, rows) = scratch.split_at_mut(3 * lena);
    let (cm, rest) = cols.split_at_mut(lena);
    let (cx, cy) = rest.split_at_mut(lena);
    let (rm, rest) = rows.split_at_mut(maxlenb);
    let (rx, ry) = rest.split_at_mut(maxlenb);
    let (go, ge, ego, ege) = (p.go, p.ge, p.ego, p.ege);
    for (l, b) in bs.iter().enumerate() {
        let lenb = b.len();
        cm[0] = q.s(0, b[0]);
        cx[0] = -ego - go;
        cy[0] = -ego - go;
        for y in 1..lena {
            cy[y] = (cm[y - 1] - go).max(cy[y - 1] - ge);
            cm[y] = q.s(y, b[0]) - (ego + (y as i32 - 1) * ege);
            cx[y] = -ego - y as i32 * ege - go;
        }
        cx[lena - 1] += go - ego;
        rm[0] = cm[0];
        rx[0] = cx[0];
        ry[0] = cy[0];
        for x in 1..lenb {
            rx[x] = (rm[x - 1] - go).max(rx[x - 1] - ge);
            rm[x] = q.s(0, b[x]) - (ego + (x as i32 - 1) * ege);
            ry[x] = -ego - x as i32 * ege - go;
        }
        ry[lenb - 1] += go - ego;
        cy[0] = ry[0];
        for y in 0..lena {
            nb.col0[(y * 3) * lanes + l] = cm[y];
            nb.col0[(y * 3 + 1) * lanes + l] = cx[y];
            nb.col0[(y * 3 + 2) * lanes + l] = cy[y];
        }
        for x in 0..lenb {
            nb.row0[(x * 3) * lanes + l] = rm[x];
            nb.row0[(x * 3 + 1) * lanes + l] = rx[x];
            nb.row0[(x * 3 + 2) * lanes + l] = ry[x];
        }
        let bits = |m: i32, ix: i32, iy: i32| -> u8 {
            let mut t = 0u8;
            if m >= ix && m >= iy {
                t |= N_G;
            }
            if m == ix && ix > -p.thr && ix < p.thr {
                t |= N_EX;
            }
            if m == iy && iy > -p.thr && iy < p.thr {
                t |= N_EY;
            }
            if ix >= iy {
                t |= N_XY;
            }
            t
        };
        for x in 0..lenb {
            let mut t = bits(rm[x], rx[x], ry[x]);
            if x >= 1 && rx[x - 1] - rx[x] == ege {
                t |= N_L;
            }
            trace[x * lanes + l] = t;
        }
        for y in 1..lena {
            let mut t = bits(cm[y], cx[y], cy[y]);
            if cy[y - 1] - cy[y] == ege {
                t |= N_D;
            }
            trace[(y * maxlenb) * lanes + l] = t;
        }
    }
}

pub fn needle_borders(q: &Query, bs: &[&[u8]], lanes: usize, maxlenb: usize, p: &IntParams, trace: &mut [u8]) -> NeedleBorders {
    let mut nb = NeedleBorders::default();
    let mut scratch = Vec::new();
    needle_borders_into(q, bs, lanes, maxlenb, p, trace, &mut nb, &mut scratch);
    nb
}

/// Portable inner-cell kernel (any lane count). Fills trace for y>=1, x>=1
/// and returns M, IX, IY at (lena-1, lenb_l-1) for each lane.
#[allow(clippy::too_many_arguments)]
pub fn needle_inner_scalar(
    q: &Query,
    prof: &[i32],
    lenb: &[i32],
    lanes: usize,
    maxlenb: usize,
    nb: &NeedleBorders,
    p: &IntParams,
    trace: &mut [u8],
) -> Vec<[i32; 3]> {
    let lena = q.codes.len();
    let w = maxlenb * lanes;
    let mut pm = vec![0i32; w];
    let mut px = vec![0i32; w];
    let mut py = vec![0i32; w];
    for x in 0..maxlenb {
        for l in 0..lanes {
            pm[x * lanes + l] = nb.row0[(x * 3) * lanes + l];
            px[x * lanes + l] = nb.row0[(x * 3 + 1) * lanes + l];
            py[x * lanes + l] = nb.row0[(x * 3 + 2) * lanes + l];
        }
    }
    let mut cm = vec![0i32; w];
    let mut cx = vec![0i32; w];
    let mut cy = vec![0i32; w];
    for y in 1..lena {
        let lastrow = y == lena - 1;
        let ge_row = if lastrow { p.ege } else { p.ge };
        let pr = &prof[q.arow[y] as usize * w..(q.arow[y] as usize + 1) * w];
        for l in 0..lanes {
            cm[l] = nb.col0[(y * 3) * lanes + l];
            cx[l] = nb.col0[(y * 3 + 1) * lanes + l];
            cy[l] = nb.col0[(y * 3 + 2) * lanes + l];
        }
        for x in 1..maxlenb {
            for l in 0..lanes {
                let i = x * lanes + l;
                let d = i - lanes;
                let m = pm[d].max(px[d]).max(py[d]) + pr[i];
                let lc = x as i32 == lenb[l] - 1;
                let og = if lc { pm[i] - p.ego } else { pm[i].max(px[i]) - p.go };
                let gcol = if lc { p.ege } else { p.ge };
                let iy = og.max(py[i] - gcol);
                let (og2, eg2) = if lastrow {
                    (cm[d] - p.ego, cx[d] - p.ege)
                } else {
                    (cm[d].max(cy[d]) - p.go, cx[d] - p.ge)
                };
                let ix = og2.max(eg2);
                let mut t = 0u8;
                if cx[d] - ix == ge_row {
                    t |= N_L;
                }
                if py[i] - iy == gcol {
                    t |= N_D;
                }
                if m >= ix && m >= iy {
                    t |= N_G;
                }
                if m == ix && ix > -p.thr && ix < p.thr {
                    t |= N_EX;
                }
                if m == iy && iy > -p.thr && iy < p.thr {
                    t |= N_EY;
                }
                if ix >= iy {
                    t |= N_XY;
                }
                trace[(y * maxlenb + x) * lanes + l] = t;
                cm[i] = m;
                cx[i] = ix;
                cy[i] = iy;
            }
        }
        std::mem::swap(&mut pm, &mut cm);
        std::mem::swap(&mut px, &mut cx);
        std::mem::swap(&mut py, &mut cy);
    }
    (0..lanes)
        .map(|l| {
            let i = (lenb[l] as usize - 1) * lanes + l;
            [pm[i], px[i], py[i]]
        })
        .collect()
}

pub fn needle_score(fin: [i32; 3]) -> i32 {
    let [m, ix, iy] = fin;
    if m > ix && m > iy {
        m
    } else if ix > iy {
        ix
    } else {
        iy
    }
}

pub fn needle_traceback_into(
    trace: &[u8], lanes: usize, lane: usize, maxlenb: usize, lena: usize, lenb: usize, ops: &mut Vec<Op>,
) {
    let tr = |y: i64, x: i64| trace[((y as usize) * maxlenb + x as usize) * lanes + lane];
    let mut x = lenb as i64 - 1;
    let mut y = lena as i64 - 1;
    let mut prev = Op::Match;
    let mut have_prev = false;
    ops.clear();
    let need = lena + lenb;
    if ops.capacity() < need {
        ops.reserve(need - ops.len());
    }
    while x >= 0 && y >= 0 {
        let t = tr(y, x);
        let dir = if have_prev && prev == Op::GapA && tr(y, x + 1) & N_L != 0 {
            Op::GapA
        } else if have_prev && prev == Op::GapB && tr(y + 1, x) & N_D != 0 {
            Op::GapB
        } else if t & N_G != 0 {
            if have_prev && prev == Op::GapA && t & N_EX != 0 {
                Op::GapA
            } else if have_prev && prev == Op::GapB && t & N_EY != 0 {
                Op::GapB
            } else {
                Op::Match
            }
        } else if t & N_XY != 0 {
            Op::GapA
        } else {
            Op::GapB
        };
        match dir {
            Op::Match => {
                x -= 1;
                y -= 1;
            }
            Op::GapA => x -= 1,
            Op::GapB => y -= 1,
        }
        ops.push(dir);
        prev = dir;
        have_prev = true;
    }
    while x >= 0 {
        ops.push(Op::GapA);
        x -= 1;
    }
    while y >= 0 {
        ops.push(Op::GapB);
        y -= 1;
    }
    ops.reverse();
}

pub fn needle_traceback(trace: &[u8], lanes: usize, lane: usize, maxlenb: usize, lena: usize, lenb: usize) -> Vec<Op> {
    let mut ops = Vec::with_capacity(lena + lenb);
    needle_traceback_into(trace, lanes, lane, maxlenb, lena, lenb, &mut ops);
    ops
}

// ---------------------------------------------------------------- water

#[derive(Default)]
pub struct WaterBorders {
    /// [y][lane] H of column 0, compass of column 0, maxa after column 0
    pub col_h: Vec<i32>,
    pub col_c: Vec<u8>,
    pub maxa0: Vec<i32>,
    /// [x][lane] H and compass of row 0
    pub row_h: Vec<i32>,
    pub row_c: Vec<u8>,
    /// best cell over the borders so far (row 0 only; column 0 is merged
    /// row by row inside the kernel to keep row-major tie order)
    pub best: Vec<i32>,
    pub best_y: Vec<i32>,
    pub best_x: Vec<i32>,
}

#[allow(clippy::too_many_arguments)]
pub fn water_borders_into(
    q: &Query, bs: &[&[u8]], lanes: usize, maxlenb: usize, p: &IntParams,
    wb: &mut WaterBorders, scratch_i32: &mut Vec<i32>, scratch_u8: &mut Vec<u8>,
) {
    let lena = q.codes.len();
    let (go, ge) = (p.go, p.ge);
    wb.col_h.clear(); wb.col_h.resize(lena * lanes, 0);
    wb.col_c.clear(); wb.col_c.resize(lena * lanes, 0);
    wb.maxa0.clear(); wb.maxa0.resize(lena * lanes, 0);
    wb.row_h.clear(); wb.row_h.resize(maxlenb * lanes, 0);
    wb.row_c.clear(); wb.row_c.resize(maxlenb * lanes, 0);
    wb.best.clear(); wb.best.resize(lanes, NEG_INF);
    wb.best_y.clear(); wb.best_y.resize(lanes, 0);
    wb.best_x.clear(); wb.best_x.resize(lanes, 0);
    scratch_i32.resize(lena + maxlenb, 0);
    scratch_u8.resize(lena + maxlenb, 0);
    let (ch, rh) = scratch_i32.split_at_mut(lena);
    let (cc, rc) = scratch_u8.split_at_mut(lena);
    for (l, b) in bs.iter().enumerate() {
        for i in 0..lena {
            let result = q.s(i, b[0]);
            let fnew = if i == 0 { 0 } else { ch[i - 1] - if cc[i - 1] == W_DOWN { ge } else { go } };
            if result > fnew && result > 0 {
                ch[i] = result;
                cc[i] = 0;
            } else if fnew > 0 {
                ch[i] = fnew;
                cc[i] = W_DOWN;
            } else {
                ch[i] = 0;
                cc[i] = 0;
            }
            let ma = if i == 0 { ch[0] - go } else { ch[i] - if cc[i - 1] == W_DOWN { ge } else { go } };
            wb.maxa0[i * lanes + l] = ma;
        }
        let lenb = b.len();
        for j in 0..lenb {
            let result = q.s(0, b[j]);
            let fnew = if j == 0 { 0 } else { rh[j - 1] - if rc[j - 1] == W_LEFT { ge } else { go } };
            if result > fnew && result > 0 {
                rh[j] = result;
                rc[j] = 0;
            } else if fnew > 0 {
                rh[j] = fnew;
                rc[j] = W_LEFT;
            } else {
                rh[j] = 0;
                rc[j] = 0;
            }
        }
        ch[0] = rh[0];
        cc[0] = rc[0];
        for i in 0..lena {
            wb.col_h[i * lanes + l] = ch[i];
            wb.col_c[i * lanes + l] = cc[i];
        }
        for j in 0..lenb {
            wb.row_h[j * lanes + l] = rh[j];
            wb.row_c[j * lanes + l] = rc[j];
            if rh[j] > wb.best[l] {
                wb.best[l] = rh[j];
                wb.best_x[l] = j as i32;
                wb.best_y[l] = 0;
            }
        }
    }
}

pub fn water_borders(q: &Query, bs: &[&[u8]], lanes: usize, maxlenb: usize, p: &IntParams) -> WaterBorders {
    let mut wb = WaterBorders::default();
    let mut si = Vec::new();
    let mut su = Vec::new();
    water_borders_into(q, bs, lanes, maxlenb, p, &mut wb, &mut si, &mut su);
    wb
}

/// Portable inner-cell kernel. Returns per-lane `ret` (max pre-clamp score
/// over inner cells, NEG_INF if none) and updates best/best_y/best_x.
#[allow(clippy::too_many_arguments)]
pub fn water_inner_scalar(
    q: &Query,
    prof: &[i32],
    lenb: &[i32],
    lanes: usize,
    maxlenb: usize,
    wb: &mut WaterBorders,
    p: &IntParams,
    trace: &mut [u8],
) -> Vec<i32> {
    let lena = q.codes.len();
    let w = maxlenb * lanes;
    let mut hp = wb.row_h.clone();
    let mut hc = vec![0i32; w];
    let mut f = vec![0i32; w];
    for i in 0..w {
        f[i] = hp[i] - p.go - p.ge;
    }
    let mut ret = vec![NEG_INF; lanes];
    let mut e = vec![0i32; lanes];
    for y in 1..lena {
        let pr = &prof[q.arow[y] as usize * w..(q.arow[y] as usize + 1) * w];
        for l in 0..lanes {
            hc[l] = wb.col_h[y * lanes + l];
            e[l] = wb.maxa0[y * lanes + l];
            if hc[l] > wb.best[l] {
                wb.best[l] = hc[l];
                wb.best_y[l] = y as i32;
                wb.best_x[l] = 0;
            }
        }
        for x in 1..maxlenb {
            for l in 0..lanes {
                let i = x * lanes + l;
                let mut ms = hp[i - lanes] + pr[i];
                let mut c = 0u8;
                let eb = e[l] - p.ge;
                let fnew = hc[i - lanes] - p.go;
                let en = eb.max(fnew);
                e[l] = en;
                let mut t = 0u8;
                if en == fnew {
                    t |= W_EO;
                }
                if en == eb {
                    t |= W_EE;
                }
                if en > ms {
                    ms = en;
                    c = W_LEFT;
                }
                let fb = f[i] - p.ge;
                let fnew2 = hp[i] - p.go;
                let fv = fb.max(fnew2);
                f[i] = fv;
                if fv == fnew2 {
                    t |= W_FO;
                }
                if fv == fb {
                    t |= W_FE;
                }
                if fv > ms {
                    ms = fv;
                    c = W_DOWN;
                }
                let valid = (x as i32) < lenb[l];
                if valid && ms > ret[l] {
                    ret[l] = ms;
                }
                let h = ms.max(0);
                hc[i] = h;
                if h > 0 {
                    t |= W_HPOS;
                }
                if valid && h > wb.best[l] {
                    wb.best[l] = h;
                    wb.best_y[l] = y as i32;
                    wb.best_x[l] = x as i32;
                }
                trace[(y * maxlenb + x) * lanes + l] = t | c;
            }
        }
        std::mem::swap(&mut hp, &mut hc);
    }
    ret
}

/// `embAlignWalkSWMatrix` replayed from the decision bits into reusable `ops`.
#[allow(clippy::too_many_arguments)]
pub fn water_traceback_into(
    trace: &[u8],
    lanes: usize,
    lane: usize,
    maxlenb: usize,
    lena: usize,
    wb: &WaterBorders,
    p: &IntParams,
    ops: &mut Vec<Op>,
) -> (usize, usize) {
    let _ = lena;
    let tr = |y: i64, x: i64| trace[((y as usize) * maxlenb + x as usize) * lanes + lane];
    let row_h = |x: i64| wb.row_h[x as usize * lanes + lane];
    let col_h = |y: i64| wb.col_h[y as usize * lanes + lane];
    let compass = |y: i64, x: i64| -> u8 {
        if y == 0 {
            wb.row_c[x as usize * lanes + lane]
        } else if x == 0 {
            wb.col_c[y as usize * lanes + lane]
        } else {
            tr(y, x) & 3
        }
    };
    let hpos = |y: i64, x: i64| -> bool {
        if y == 0 {
            row_h(x) > 0
        } else if x == 0 {
            col_h(y) > 0
        } else {
            tr(y, x) & W_HPOS != 0
        }
    };
    let mut y = wb.best_y[lane] as i64;
    let mut x = wb.best_x[lane] as i64;
    ops.clear();
    while x >= 0 && y >= 0 {
        let c = compass(y, x);
        if c == 0 {
            ops.push(Op::Match);
            y -= 1;
            x -= 1;
            if y >= 0 && x >= 0 && !hpos(y, x) {
                break;
            }
            continue;
        }
        if c == W_LEFT {
            // gap origin search along row y
            let (origin, bimble_pos) = if y == 0 {
                let score = row_h(x);
                let mut ix = x - 1;
                let mut gapcnt = 0i64;
                let mut bimble;
                loop {
                    bimble = row_h(ix) - p.go - gapcnt as i32 * p.ge;
                    if ix == 0 || bimble == score {
                        break;
                    }
                    ix -= 1;
                    gapcnt += 1;
                }
                (ix, bimble > 0)
            } else {
                let mut pp = x;
                let found;
                loop {
                    let t = tr(y, pp);
                    if t & W_EO != 0 {
                        found = Some(pp - 1);
                        break;
                    }
                    if pp == 1 || t & W_EE == 0 {
                        found = None;
                        break;
                    }
                    pp -= 1;
                }
                match found {
                    Some(o) => (o, true),
                    None => {
                        let bimble = col_h(y) - p.go - (x as i32 - 1) * p.ge;
                        (0, bimble > 0)
                    }
                }
            };
            if !bimble_pos {
                break;
            }
            for _ in origin..x {
                ops.push(Op::GapA);
            }
            x = origin;
            continue;
        }
        // DOWN
        let (origin, bimble_pos) = if x == 0 {
            let score = col_h(y);
            let mut iy = y - 1;
            let mut gapcnt = 0i64;
            let mut bimble;
            loop {
                bimble = col_h(iy) - p.go - gapcnt as i32 * p.ge;
                if iy == 0 || bimble == score {
                    break;
                }
                iy -= 1;
                gapcnt += 1;
            }
            (iy, bimble > 0)
        } else {
            let mut pp = y;
            let found;
            loop {
                let t = tr(pp, x);
                if t & W_FO != 0 {
                    found = Some(pp - 1);
                    break;
                }
                if pp == 1 || t & W_FE == 0 {
                    found = None;
                    break;
                }
                pp -= 1;
            }
            match found {
                Some(o) => (o, true),
                None => {
                    let bimble = row_h(x) - p.go - (y as i32 - 1) * p.ge;
                    (0, bimble > 0)
                }
            }
        };
        if !bimble_pos {
            break;
        }
        for _ in origin..y {
            ops.push(Op::GapB);
        }
        y = origin;
    }
    ops.reverse();
    ((y + 1) as usize, (x + 1) as usize)
}

/// `embAlignWalkSWMatrix` replayed from the decision bits.
pub fn water_traceback(
    trace: &[u8],
    lanes: usize,
    lane: usize,
    maxlenb: usize,
    lena: usize,
    wb: &WaterBorders,
    p: &IntParams,
) -> (usize, usize, Vec<Op>) {
    let mut ops = Vec::new();
    let (s1, s2) = water_traceback_into(trace, lanes, lane, maxlenb, lena, wb, p, &mut ops);
    (s1, s2, ops)
}

pub fn finish_needle(score_scaled: i32, p: &IntParams, ops: Vec<Op>) -> Aln {
    Aln { score: score_scaled as f32 / p.scale as f32, start1: 0, start2: 0, ops }
}

pub fn finish_water(ret: i32, p: &IntParams, start1: usize, start2: usize, ops: Vec<Op>) -> Aln {
    let score = if ret == NEG_INF { -f32::MAX } else { ret as f32 / p.scale as f32 };
    Aln { score, start1, start2, ops }
}
