//! Literal ports of the EMBOSS 6.6.0 dynamic programming routines
//! (embaln.c). These keep the exact float/double arithmetic of the C code and
//! serve both as the fallback for non-dyadic gap penalties and as the
//! ground truth the fast integer kernels are tested against.

use crate::align::{Aln, Op};

pub const U_FEPS: f32 = 1.192e-6;

/// `E_FPEQ(a,b,U_FEPS)` evaluated in single precision, as in the C macro.
#[inline]
pub fn fpeq_f32(a: f32, b: f32) -> bool {
    ((b - U_FEPS) < a) && (a < (b + U_FEPS))
}

/// `embAlignPathCalcWithEndGapPenalties` + `embAlignWalkNWMatrixUsingCompass`.
/// `a`/`b` are matrix codes. Returns the alignment ops in forward order.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub fn needle(
    a: &[u8],
    b: &[u8],
    sub: &dyn Fn(u8, u8) -> f32,
    gapopen: f32,
    gapextend: f32,
    endgapopen: f32,
    endgapextend: f32,
    endweight: bool,
) -> Aln {
    let lena = a.len();
    let lenb = b.len();
    let (ego, ege) = if endweight { (endgapopen, endgapextend) } else { (0f32, 0f32) };
    let n = lena * lenb;
    let mut m = vec![0f32; n];
    let mut ix = vec![0f32; n];
    let mut iy = vec![0f32; n];

    m[0] = sub(a[0], b[0]);
    ix[0] = -ego - gapopen;
    iy[0] = -ego - gapopen;

    let mut cursor = 0usize;
    for ypos in 1..lena {
        let mat = sub(a[ypos], b[0]);
        cursor = ypos * lenb;
        let cursorp = (ypos - 1) * lenb;
        let testog = m[cursorp] - gapopen;
        let testeg = iy[cursorp] - gapextend;
        iy[cursor] = if testog >= testeg { testog } else { testeg };
        m[cursor] = mat - (ego + (ypos as i32 - 1) as f32 * ege);
        ix[cursor] = -ego - (ypos as i32) as f32 * ege - gapopen;
    }
    ix[cursor] -= ego;
    ix[cursor] += gapopen;

    cursor = 0;
    for xpos in 1..lenb {
        let mat = sub(a[0], b[xpos]);
        cursor = xpos;
        let cursorp = xpos - 1;
        let testog = m[cursorp] - gapopen;
        let testeg = ix[cursorp] - gapextend;
        ix[cursor] = if testog >= testeg { testog } else { testeg };
        m[cursor] = mat - (ego + (xpos as i32 - 1) as f32 * ege);
        iy[cursor] = -ego - (xpos as i32) as f32 * ege - gapopen;
    }
    iy[cursor] -= ego;
    iy[cursor] += gapopen;

    for xpos in 1..lenb {
        let bcode = b[xpos];
        let mut cursor = xpos;
        for ypos in 1..lena {
            let mat = sub(a[ypos], bcode);
            cursor += lenb;
            let diag = cursor - lenb - 1;
            let mp = m[diag];
            let ixp = ix[diag];
            let iyp = iy[diag];
            m[cursor] = if mp > ixp && mp > iyp {
                mp + mat
            } else if ixp > iyp {
                ixp + mat
            } else {
                iyp + mat
            };
            // iy: gap coming down from the cell above
            let up = cursor - lenb;
            let (testog, testeg) = if xpos == lenb - 1 {
                (m[up] - ego, iy[up] - ege)
            } else {
                let mut t = m[up];
                if t < ix[up] {
                    t = ix[up];
                }
                (t - gapopen, iy[up] - gapextend)
            };
            iy[cursor] = if testog > testeg { testog } else { testeg };
            // ix: gap coming from the cell to the left
            let left = cursor - 1;
            let (testog, testeg) = if ypos == lena - 1 {
                (m[left] - ego, ix[left] - ege)
            } else {
                let mut t = m[left];
                if t < iy[left] {
                    t = iy[left];
                }
                (t - gapopen, ix[left] - gapextend)
            };
            ix[cursor] = if testog > testeg { testog } else { testeg };
        }
    }

    let last = n - 1;
    let score = if m[last] > ix[last] && m[last] > iy[last] {
        m[last]
    } else if ix[last] > iy[last] {
        ix[last]
    } else {
        iy[last]
    };

    // Traceback (sets compass along the path), then walk.
    const LEFT: u8 = 1;
    const DOWN: u8 = 2;
    let mut xpos = lenb as i64 - 1;
    let mut ypos = lena as i64 - 1;
    let mut prev: u8 = 0;
    let mut ops: Vec<Op> = Vec::with_capacity(lena + lenb);
    while xpos >= 0 && ypos >= 0 {
        let c = ypos as usize * lenb + xpos as usize;
        let mp = m[c];
        let gr = if ypos == 0 || ypos == lena as i64 - 1 { ege } else { gapextend };
        let gc = if xpos == 0 || xpos == lenb as i64 - 1 { ege } else { gapextend };
        let dir;
        if prev == LEFT && fpeq_f32(gr, ix[c] - ix[c + 1]) {
            dir = LEFT;
        } else if prev == DOWN && fpeq_f32(gc, iy[c] - iy[c + lenb]) {
            dir = DOWN;
        } else if mp >= ix[c] && mp >= iy[c] {
            if prev == LEFT && fpeq_f32(mp, ix[c]) {
                dir = LEFT;
            } else if prev == DOWN && fpeq_f32(mp, iy[c]) {
                dir = DOWN;
            } else {
                dir = 0;
            }
        } else if ix[c] >= iy[c] {
            dir = LEFT;
        } else {
            dir = DOWN;
        }
        match dir {
            0 => {
                ops.push(Op::Match);
                xpos -= 1;
                ypos -= 1;
            }
            LEFT => {
                ops.push(Op::GapA);
                xpos -= 1;
            }
            _ => {
                ops.push(Op::GapB);
                ypos -= 1;
            }
        }
        prev = dir;
    }
    while xpos >= 0 {
        ops.push(Op::GapA);
        xpos -= 1;
    }
    while ypos >= 0 {
        ops.push(Op::GapB);
        ypos -= 1;
    }
    ops.reverse();
    Aln { score, start1: 0, start2: 0, ops }
}

/// `embAlignPathCalcSW` + `embAlignWalkSWMatrix`.
pub fn water(a: &[u8], b: &[u8], sub: &dyn Fn(u8, u8) -> f32, gapopen: f32, gapextend: f32) -> Aln {
    const LEFT: u8 = 1;
    const DOWN: u8 = 2;
    let lena = a.len();
    let lenb = b.len();
    let n = lena * lenb;
    let mut path = vec![0f32; n];
    let mut compass = vec![0u8; n];
    let mut ret: f32 = -f32::MAX;
    let mut maxa = vec![0f64; lena];

    for i in 0..lena {
        let result = sub(a[i], b[0]) as f64;
        let fnew: f64 = if i == 0 {
            0.0
        } else {
            (path[(i - 1) * lenb] - if compass[(i - 1) * lenb] == DOWN { gapextend } else { gapopen }) as f64
        };
        if result > fnew && result > 0.0 {
            path[i * lenb] = result as f32;
            compass[i * lenb] = 0;
        } else if fnew > 0.0 {
            path[i * lenb] = fnew as f32;
            compass[i * lenb] = DOWN;
        } else {
            path[i * lenb] = 0.0;
            compass[i * lenb] = 0;
        }
        maxa[i] = if i == 0 {
            (path[0] - gapopen) as f64
        } else {
            (path[i * lenb] - if compass[(i - 1) * lenb] == DOWN { gapextend } else { gapopen }) as f64
        };
    }
    for j in 0..lenb {
        let result = sub(a[0], b[j]) as f64;
        let fnew: f64 = if j == 0 {
            0.0
        } else {
            (path[j - 1] - if compass[j - 1] == LEFT { gapextend } else { gapopen }) as f64
        };
        if result > fnew && result > 0.0 {
            path[j] = result as f32;
            compass[j] = 0;
        } else if fnew > 0.0 {
            path[j] = fnew as f32;
            compass[j] = LEFT;
        } else {
            path[j] = 0.0;
            compass[j] = 0;
        }
    }

    for xpos in 1..lenb {
        let mut bx: f64 = (path[xpos] - gapopen - gapextend) as f64;
        for ypos in 1..lena {
            let c = ypos * lenb + xpos;
            let mat = sub(a[ypos], b[xpos]) as f64;
            let mut mscore: f64 = path[c - lenb - 1] as f64 + mat;
            compass[c] = 0;
            path[c] = mscore as f32;

            maxa[ypos] -= gapextend as f64;
            let mut fnew: f64 = path[c - 1] as f64;
            fnew -= gapopen as f64;
            if fnew > maxa[ypos] {
                maxa[ypos] = fnew;
            }
            if maxa[ypos] > mscore {
                mscore = maxa[ypos];
                path[c] = mscore as f32;
                compass[c] = LEFT;
            }

            bx -= gapextend as f64;
            let mut fnew: f64 = path[c - lenb] as f64;
            fnew -= gapopen as f64;
            if fnew > bx {
                bx = fnew;
            }
            if bx > mscore {
                mscore = bx;
                path[c] = mscore as f32;
                compass[c] = DOWN;
            }

            if mscore > ret as f64 {
                ret = mscore as f32;
            }
            if path[c] < 0.0 {
                path[c] = 0.0;
            }
        }
    }

    // Walk.
    let mut pmax: f64 = -(f32::MAX as f64);
    let mut xpos: i64 = 0;
    let mut ypos: i64 = 0;
    let mut k = n as i64 - 1;
    for i in (0..lena as i64).rev() {
        for j in (0..lenb as i64).rev() {
            let v = path[k as usize] as f64;
            k -= 1;
            let e = U_FEPS as f64;
            if v > pmax || ((pmax - e) < v && v < (pmax + e)) {
                pmax = v;
                xpos = j;
                ypos = i;
            }
        }
    }

    let mut ops: Vec<Op> = Vec::new();
    let lb = lenb as i64;
    while xpos >= 0 && ypos >= 0 {
        let c = (ypos * lb + xpos) as usize;
        if compass[c] == 0 {
            ops.push(Op::Match);
            ypos -= 1;
            xpos -= 1;
            if ypos >= 0 && xpos >= 0 && path[(ypos * lb + xpos) as usize] <= 0.0 {
                break;
            }
            continue;
        } else if compass[c] == LEFT {
            let score = path[c] as f64;
            let mut gapcnt: i64 = 0;
            let mut ix = xpos - 1;
            let mut bimble: f64;
            loop {
                bimble = (path[(ypos * lb + ix) as usize] - gapopen - (gapcnt as f32 * gapextend)) as f64;
                if ix == 0 || (score - bimble).abs() < 0.01 {
                    break;
                }
                ix -= 1;
                gapcnt += 1;
            }
            if bimble <= 0.0 {
                break;
            }
            for _ in 0..=gapcnt {
                ops.push(Op::GapA);
                xpos -= 1;
            }
            continue;
        } else {
            let score = path[c] as f64;
            let mut gapcnt: i64 = 0;
            let mut iy = ypos - 1;
            let mut bimble: f64;
            loop {
                bimble = (path[(iy * lb + xpos) as usize] - gapopen - (gapcnt as f32 * gapextend)) as f64;
                if iy == 0 || (score - bimble).abs() < 0.01 {
                    break;
                }
                iy -= 1;
                assert!(iy >= 0, "SW: Error walking down");
                gapcnt += 1;
            }
            if bimble <= 0.0 {
                break;
            }
            for _ in 0..=gapcnt {
                ops.push(Op::GapB);
                ypos -= 1;
            }
            continue;
        }
    }
    ops.reverse();
    Aln { score: ret, start1: (ypos + 1) as usize, start2: (xpos + 1) as usize, ops }
}
