//! Exact 3D Regular (Weighted Delaunay) Triangulation in pure Rust.
//!
//! Incremental Bowyer-Watson with an infinite vertex, Morton spatial sorting + BRIO,
//! stochastic visibility walk, fast static floating-point error filters, Shewchuk
//! exact floating-point expansion arithmetic fallback, and Edelsbrunner-Mucke
//! Simulation of Simplicity (SoS) symbolic perturbation for exact ties.
//!
//! Zero external dependencies (no Qhull, no CGAL).

use anyhow::{bail, Result};

const INF: u32 = u32::MAX;
const ORIENT_FILTER: f64 = 1e-13;
const POWER_FILTER: f64 = 1e-13;

// ============================================================================
// Shewchuk exact floating-point expansion arithmetic (Veltkamp-Dekker + Knuth)
// ============================================================================

const SPLITTER: f64 = 134_217_729.0; // 2^27 + 1

#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    let b_virt = x - a;
    let a_virt = x - b_virt;
    let b_round = b - b_virt;
    let a_round = a - a_virt;
    (x, a_round + b_round)
}

#[inline(always)]
fn two_diff(a: f64, b: f64) -> (f64, f64) {
    let x = a - b;
    let b_virt = a - x;
    let a_virt = x + b_virt;
    let b_round = b_virt - b;
    let a_round = a - a_virt;
    (x, a_round + b_round)
}

#[inline(always)]
fn split(a: f64) -> (f64, f64) {
    let c = SPLITTER * a;
    let a_big = c - a;
    let a_hi = c - a_big;
    let a_lo = a - a_hi;
    (a_hi, a_lo)
}

#[inline(always)]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let x = a * b;
    let (a_hi, a_lo) = split(a);
    let (b_hi, b_lo) = split(b);
    let err1 = x - (a_hi * b_hi);
    let err2 = err1 - (a_lo * b_hi);
    let err3 = err2 - (a_hi * b_lo);
    let y = (a_lo * b_lo) - err3;
    (x, y)
}

/// Non-overlapping floating-point expansion in increasing magnitude order.
#[derive(Clone)]
struct Expansion(Vec<f64>);

impl Expansion {
    #[inline]
    fn from_pair(hi: f64, lo: f64) -> Self {
        let mut v = Vec::with_capacity(2);
        if lo != 0.0 {
            v.push(lo);
        }
        if hi != 0.0 {
            v.push(hi);
        }
        Self(v)
    }

    fn sign(&self) -> i32 {
        for &v in self.0.iter().rev() {
            if v > 0.0 {
                return 1;
            }
            if v < 0.0 {
                return -1;
            }
        }
        0
    }

    fn negate(&self) -> Self {
        Self(self.0.iter().map(|&v| -v).collect())
    }
}

fn grow_expansion(e: &[f64], b: f64) -> Vec<f64> {
    let mut h = Vec::with_capacity(e.len() + 1);
    let mut q = b;
    for &ei in e {
        let (q_new, hh) = two_sum(q, ei);
        q = q_new;
        if hh != 0.0 {
            h.push(hh);
        }
    }
    if q != 0.0 {
        h.push(q);
    }
    h
}

fn exp_add(a: &Expansion, b: &Expansion) -> Expansion {
    if a.0.is_empty() {
        return b.clone();
    }
    if b.0.is_empty() {
        return a.clone();
    }
    let mut h = a.0.clone();
    for &bi in &b.0 {
        h = grow_expansion(&h, bi);
    }
    Expansion(h)
}

fn exp_sub(a: &Expansion, b: &Expansion) -> Expansion {
    exp_add(a, &b.negate())
}

fn exp_scale(e: &Expansion, b: f64) -> Expansion {
    if e.0.is_empty() || b == 0.0 {
        return Expansion(Vec::new());
    }
    let mut h = Vec::with_capacity(e.0.len() * 2);
    let (mut q, hh) = two_prod(e.0[0], b);
    if hh != 0.0 {
        h.push(hh);
    }
    for &ei in &e.0[1..] {
        let (t1, t0) = two_prod(ei, b);
        let (sum1, hh1) = two_sum(q, t0);
        if hh1 != 0.0 {
            h.push(hh1);
        }
        let (q_new, hh2) = two_sum(t1, sum1);
        q = q_new;
        if hh2 != 0.0 {
            h.push(hh2);
        }
    }
    if q != 0.0 {
        h.push(q);
    }
    Expansion(h)
}

fn exp_mul(a: &Expansion, b: &Expansion) -> Expansion {
    if a.0.is_empty() || b.0.is_empty() {
        return Expansion(Vec::new());
    }
    let (shorter, longer) = if a.0.len() <= b.0.len() { (a, b) } else { (b, a) };
    let mut acc = exp_scale(longer, shorter.0[0]);
    for &s in &shorter.0[1..] {
        let term = exp_scale(longer, s);
        acc = exp_add(&acc, &term);
    }
    acc
}

#[inline]
fn exp_diff(a: f64, b: f64) -> Expansion {
    let (hi, lo) = two_diff(a, b);
    Expansion::from_pair(hi, lo)
}

/// Exact 2x2 determinant `det([a0, a1; b0, b1])` for exact expansions.
fn exp_det2(a0: &Expansion, a1: &Expansion, b0: &Expansion, b1: &Expansion) -> Expansion {
    exp_sub(&exp_mul(a0, b1), &exp_mul(a1, b0))
}

/// Exact `orient3d(pa, pb, pc, pd) = det([pb-pa, pc-pa, pd-pa])`.
fn orient3d_exact_exp(pa: [f64; 3], pb: [f64; 3], pc: [f64; 3], pd: [f64; 3]) -> Expansion {
    let bx = exp_diff(pb[0], pa[0]);
    let by = exp_diff(pb[1], pa[1]);
    let bz = exp_diff(pb[2], pa[2]);

    let cx = exp_diff(pc[0], pa[0]);
    let cy = exp_diff(pc[1], pa[1]);
    let cz = exp_diff(pc[2], pa[2]);

    let dx = exp_diff(pd[0], pa[0]);
    let dy = exp_diff(pd[1], pa[1]);
    let dz = exp_diff(pd[2], pa[2]);

    let cdyz = exp_det2(&cy, &cz, &dy, &dz);
    let cdxz = exp_det2(&cx, &cz, &dx, &dz);
    let cdxy = exp_det2(&cx, &cy, &dx, &dy);

    let t0 = exp_mul(&bx, &cdyz);
    let t1 = exp_mul(&by, &cdxz);
    let t2 = exp_mul(&bz, &cdxy);
    exp_add(&exp_sub(&t0, &t1), &t2)
}

/// Exact `orient2d` of two 2D points relative to origin `a`.
fn orient2d_exact_sign(a0: f64, a1: f64, b0: f64, b1: f64, c0: f64, c1: f64) -> i32 {
    let bx = exp_diff(b0, a0);
    let by = exp_diff(b1, a1);
    let cx = exp_diff(c0, a0);
    let cy = exp_diff(c1, a1);
    exp_det2(&bx, &by, &cx, &cy).sign()
}

/// Exact translation-invariant `power_insphere` determinant:
/// `det([p_a-p_e, |p_a-p_e|^2 - w_a + w_e; ...])` = `-la*ma + lb*mb - lc*mc + ld*md`
/// where `ma = det([rb, rc, rd])`, etc.
fn power_det_exact_sign(
    pa: [f64; 3],
    wa: f64,
    pb: [f64; 3],
    wb: f64,
    pc: [f64; 3],
    wc: f64,
    pd: [f64; 3],
    wd: f64,
    pe: [f64; 3],
    we: f64,
) -> i32 {
    let lift_rel = |p: [f64; 3], w: f64| -> Expansion {
        let rx = exp_diff(p[0], pe[0]);
        let ry = exp_diff(p[1], pe[1]);
        let rz = exp_diff(p[2], pe[2]);
        let sq = exp_add(&exp_add(&exp_mul(&rx, &rx), &exp_mul(&ry, &ry)), &exp_mul(&rz, &rz));
        let dw = exp_diff(we, w);
        exp_add(&sq, &dw)
    };
    let la = lift_rel(pa, wa);
    let lb = lift_rel(pb, wb);
    let lc = lift_rel(pc, wc);
    let ld = lift_rel(pd, wd);

    let ma = orient3d_exact_exp(pe, pb, pc, pd);
    let mb = orient3d_exact_exp(pe, pa, pc, pd);
    let mc = orient3d_exact_exp(pe, pa, pb, pd);
    let md = orient3d_exact_exp(pe, pa, pb, pc);

    let t0 = exp_mul(&la, &ma).negate();
    let t1 = exp_mul(&lb, &mb);
    let t2 = exp_mul(&lc, &mc).negate();
    let t3 = exp_mul(&ld, &md);
    exp_add(&exp_add(&t0, &t1), &exp_add(&t2, &t3)).sign()
}

// ============================================================================
// Fast floating-point geometric helpers + exact + SoS predicates
// ============================================================================

#[inline(always)]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline(always)]
fn det3(r0: [f64; 3], r1: [f64; 3], r2: [f64; 3]) -> f64 {
    let m0 = r1[1] * r2[2] - r1[2] * r2[1];
    let m1 = r1[0] * r2[2] - r1[2] * r2[0];
    let m2 = r1[0] * r2[1] - r1[1] * r2[0];
    r0[0] * m0 - r0[1] * m1 + r0[2] * m2
}

#[inline(always)]
fn maxabs3(a: [f64; 3]) -> f64 {
    a[0].abs().max(a[1].abs()).max(a[2].abs())
}

#[inline(always)]
fn norm2_3(a: [f64; 3]) -> f64 {
    a[0] * a[0] + a[1] * a[1] + a[2] * a[2]
}

/// Fast filtered exact `orient3d(pa, pb, pc, pd) = sign(det([pb-pa, pc-pa, pd-pa]))`.
/// Returns -1, 0, or +1 (exact, no SoS).
#[inline]
fn orient3d_exact_sign(pa: [f64; 3], pb: [f64; 3], pc: [f64; 3], pd: [f64; 3]) -> i32 {
    let rb = sub3(pb, pa);
    let rc = sub3(pc, pa);
    let rd = sub3(pd, pa);
    let det = det3(rb, rc, rd);
    let m = maxabs3(rb).max(maxabs3(rc)).max(maxabs3(rd));
    let bound = ORIENT_FILTER * (6.0 * m * m * m);
    if det > bound {
        1
    } else if det < -bound {
        -1
    } else {
        orient3d_exact_exp(pa, pb, pc, pd).sign()
    }
}

/// Consistent Edelsbrunner-Mucke SoS for `orient3d(a, b, c, d)` when exact det == 0.
/// Perturbs coordinate `j` of vertex `i` by `eps^(2^(4*i + j))`.
/// Guaranteed strictly nonzero (-1 or +1) and strictly alternating under vertex swaps.
fn orient3d_sos_tiebreak(pts: &[[f64; 3]], a: u32, b: u32, c: u32, d: u32) -> i32 {
    let mut v = [a, b, c, d];
    let mut swaps = 0i32;
    // Bubble sort 4 elements to ascending vertex ID order, counting parity.
    for i in 0..4 {
        for j in 0..(3 - i) {
            if v[j] > v[j + 1] {
                v.swap(j, j + 1);
                swaps += 1;
            }
        }
    }
    let parity = if (swaps & 1) == 0 { 1 } else { -1 };
    let p = [
        pts[v[0] as usize],
        pts[v[1] as usize],
        pts[v[2] as usize],
        pts[v[3] as usize],
    ];

    // Standard Edelsbrunner-Mucke orient3d SoS cofactor sequence on sorted vertices p[0..4].
    // Determinant of [1 x0 y0 z0; 1 x1 y1 z1; 1 x2 y2 z2; 1 x3 y3 z3] = -det([p1-p0, p2-p0, p3-p0]).
    // Since we want sign(det([pb-pa, pc-pa, pd-pa])) = -sign(det4x4(a,b,c,d)), we negate at the end.
    // Evaluate perturbed det4x4(p[0], p[1], p[2], p[3]) in order of decreasing eps power:
    let s4 = {
        // 1) Perturb p0.x -> cofactor is +det([1 y1 z1; 1 y2 z2; 1 y3 z3]) = orient2d(y,z)(p1,p2,p3)
        let c1 = orient2d_exact_sign(p[1][1], p[1][2], p[2][1], p[2][2], p[3][1], p[3][2]);
        if c1 != 0 {
            -c1
        } else {
            // 2) Perturb p0.y -> cofactor +orient2d(x,z)(p1,p2,p3)
            let c2 = orient2d_exact_sign(p[1][0], p[1][2], p[2][0], p[2][2], p[3][0], p[3][2]);
            if c2 != 0 {
                c2
            } else {
                // 3) Perturb p0.z -> cofactor -orient2d(x,y)(p1,p2,p3)
                let c3 = orient2d_exact_sign(p[1][0], p[1][1], p[2][0], p[2][1], p[3][0], p[3][1]);
                if c3 != 0 {
                    -c3
                } else {
                    // 4) Perturb p1.x -> +orient2d(y,z)(p0,p2,p3)
                    let c4 = orient2d_exact_sign(p[0][1], p[0][2], p[2][1], p[2][2], p[3][1], p[3][2]);
                    if c4 != 0 {
                        c4
                    } else {
                        // 5) Perturb p0.x * p1.y -> z3 - z2
                        let c5 = exp_diff(p[3][2], p[2][2]).sign();
                        if c5 != 0 {
                            -c5
                        } else {
                            // 6) Perturb p0.x * p1.z -> -(y3 - y2)
                            let c6 = exp_diff(p[3][1], p[2][1]).sign();
                            if c6 != 0 {
                                c6
                            } else {
                                // 7) Perturb p1.y -> -orient2d(x,z)(p0,p2,p3)
                                let c7 = orient2d_exact_sign(
                                    p[0][0], p[0][2], p[2][0], p[2][2], p[3][0], p[3][2],
                                );
                                if c7 != 0 {
                                    -c7
                                } else {
                                    // 8) Perturb p0.y * p1.z -> x3 - x2
                                    let c8 = exp_diff(p[3][0], p[2][0]).sign();
                                    if c8 != 0 {
                                        -c8
                                    } else {
                                        // 9) Perturb p1.z -> +orient2d(x,y)(p0,p2,p3)
                                        let c9 = orient2d_exact_sign(
                                            p[0][0], p[0][1], p[2][0], p[2][1], p[3][0], p[3][1],
                                        );
                                        if c9 != 0 {
                                            c9
                                        } else {
                                            // 10) Perturb p2.x -> -orient2d(y,z)(p0,p1,p3)
                                            let c10 = orient2d_exact_sign(
                                                p[0][1], p[0][2], p[1][1], p[1][2], p[3][1], p[3][2],
                                            );
                                            if c10 != 0 {
                                                -c10
                                            } else {
                                                // 11) Perturb p0.x * p2.y -> -(z3 - z1)
                                                let c11 = exp_diff(p[3][2], p[1][2]).sign();
                                                if c11 != 0 {
                                                    c11
                                                } else {
                                                    // 12) Perturb p0.x * p2.z -> y3 - y1
                                                    let c12 = exp_diff(p[3][1], p[1][1]).sign();
                                                    if c12 != 0 {
                                                        -c12
                                                    } else {
                                                        // 13) Perturb p1.x * p2.y -> z3 - z0
                                                        let c13 = exp_diff(p[3][2], p[0][2]).sign();
                                                        if c13 != 0 {
                                                            -c13
                                                        } else {
                                                            // 14) Perturb p0.x * p1.y * p2.z -> +1
                                                            1
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    };
    -parity * s4
}

#[inline]
fn orient3d_sos(pts: &[[f64; 3]], a: u32, b: u32, c: u32, d: u32) -> i32 {
    let s = orient3d_exact_sign(pts[a as usize], pts[b as usize], pts[c as usize], pts[d as usize]);
    if s != 0 {
        s
    } else {
        orient3d_sos_tiebreak(pts, a, b, c, d)
    }
}

/// Sign of the lifted power determinant for positively oriented finite tet `(a, b, c, d)` and point `e`.
/// Returns `true` iff lifted `e` lies strictly BELOW the hyperplane through lifted `a, b, c, d`.
///
/// Sign derivation:
/// Let `a=(0,0,0), b=(1,0,0), c=(0,1,0), d=(0,0,1)`, all `w=0`, so `orient3d(a,b,c,d) = +1 > 0`.
/// Take `e=(0.25, 0.25, 0.25)` strictly inside circumsphere (conflict = true).
/// `ra=(-0.25,-0.25,-0.25)`, `rb=(0.75,-0.25,-0.25)`, `rc=(-0.25,0.75,-0.25)`, `rd=(-0.25,-0.25,0.75)`.
/// `la = 3/16`, `lb = lc = ld = 11/16`.
/// `ma = det(rb,rc,rd) = +1/4`, `mb = det(ra,rc,rd) = -1/4`, `mc = det(ra,rb,rd) = +1/4`, `md = det(ra,rb,rc) = -1/4`.
/// `det = -la*ma + lb*mb - lc*mc + ld*md = -(3/64) - (11/64) - (11/64) - (11/64) = -36/64 < 0`!
/// Therefore: `e` is in conflict with positively oriented `(a,b,c,d)` iff `det < 0`!
#[inline]
fn power_in_conflict(
    pts: &[[f64; 3]],
    w: &[f64],
    a: u32,
    b: u32,
    c: u32,
    d: u32,
    e: u32,
) -> bool {
    let pa = pts[a as usize];
    let pb = pts[b as usize];
    let pc = pts[c as usize];
    let pd = pts[d as usize];
    let pe = pts[e as usize];
    let we = w[e as usize];

    let ra = sub3(pa, pe);
    let rb = sub3(pb, pe);
    let rc = sub3(pc, pe);
    let rd = sub3(pd, pe);
    let la = norm2_3(ra) - w[a as usize] + we;
    let lb = norm2_3(rb) - w[b as usize] + we;
    let lc = norm2_3(rc) - w[c as usize] + we;
    let ld = norm2_3(rd) - w[d as usize] + we;

    let ma = det3(rb, rc, rd);
    let mb = det3(ra, rc, rd);
    let mc = det3(ra, rb, rd);
    let md = det3(ra, rb, rc);
    let det = -la * ma + lb * mb - lc * mc + ld * md;

    let m = maxabs3(ra)
        .max(maxabs3(rb))
        .max(maxabs3(rc))
        .max(maxabs3(rd));
    let l = la.abs().max(lb.abs()).max(lc.abs()).max(ld.abs());
    let wmax = w[a as usize]
        .abs()
        .max(w[b as usize].abs())
        .max(w[c as usize].abs())
        .max(w[d as usize].abs())
        .max(we.abs());
    let bound = 24.0 * m * m * m * (POWER_FILTER * (l + m * m + wmax));
    if det < -bound {
        return true;
    }
    if det > bound {
        return false;
    }

    let exact_s = power_det_exact_sign(
        pa,
        w[a as usize],
        pb,
        w[b as usize],
        pc,
        w[c as usize],
        pd,
        w[d as usize],
        pe,
        we,
    );
    if exact_s < 0 {
        return true;
    }
    if exact_s > 0 {
        return false;
    }

    // Exact 0 tie: consistent Simulation of Simplicity perturbing h_i -> h_i + eps^(2^i).
    // det = sum_{k in [a,b,c,d,e]} h_k * C_k where:
    //   C_a = -orient3d(e, b, c, d) = +orient3d(b, c, d, e)
    //   C_b = +orient3d(e, a, c, d) = -orient3d(a, c, d, e)
    //   C_c = -orient3d(e, a, b, d) = +orient3d(a, b, d, e)
    //   C_d = +orient3d(e, a, b, c) = -orient3d(a, b, c, e)
    //   C_e = -(C_a + C_b + C_c + C_d) = +orient3d(a, b, c, d) > 0
    // Verify with a=(0,0,0), b=(1,0,0), c=(0,1,0), d=(0,0,1), e=(0.25,0.25,0.25):
    //   det = -la*ma + lb*mb - lc*mc + ld*md = -(h_a-h_e)*ma + (h_b-h_e)*mb - (h_c-h_e)*mc + (h_d-h_e)*md.
    //   Coeff of h_a is -ma = -orient3d(e,b,c,d).
    //   Coeff of h_b is +mb = +orient3d(e,a,c,d).
    //   Coeff of h_c is -mc = -orient3d(e,a,b,d).
    //   Coeff of h_d is +md = +orient3d(e,a,b,c).
    //   Coeff of h_e is +ma - mb + mc - md = +orient3d(a,b,c,d).
    let mut items = [(a, 0u8), (b, 1u8), (c, 2u8), (d, 3u8), (e, 4u8)];
    items.sort_unstable_by_key(|&(v, _)| v);
    for &(_, slot) in &items {
        let coeff = match slot {
            0 => -orient3d_sos(pts, e, b, c, d),
            1 => orient3d_sos(pts, e, a, c, d),
            2 => -orient3d_sos(pts, e, a, b, d),
            3 => orient3d_sos(pts, e, a, b, c),
            4 => orient3d_sos(pts, a, b, c, d),
            _ => unreachable!(),
        };
        if coeff != 0 {
            // Smallest index gets largest +eps^(2^i); det shifts by +coeff * eps^(2^i).
            return coeff < 0;
        }
    }
    false
}

// ============================================================================
// Bowyer-Watson 3D Regular Triangulation
// ============================================================================

/// Opposite face vertices of local slot `f` in positively oriented tet `[v0, v1, v2, v3]`,
/// ordered so `(face[0], face[1], face[2], v[f])` has POSITIVE orientation.
const FACET: [[usize; 3]; 4] = [
    [1, 3, 2], // opposite v0: det(v3-v1, v2-v1, v0-v1) = +det(v1-v0, v2-v0, v3-v0)
    [0, 2, 3], // opposite v1
    [0, 3, 1], // opposite v2
    [0, 1, 2], // opposite v3
];

struct Triangulation<'a> {
    pts: &'a [[f64; 3]],
    w: &'a [f64],
    v: Vec<[u32; 4]>,
    nb: Vec<[u32; 4]>,
    alive: Vec<bool>,
    free: Vec<u32>,
    vis: Vec<u32>,
    conf: Vec<u32>,
    stamp: u32,
    last: u32,
    rng: u64,
    cavity: Vec<u32>,
    created: Vec<u32>,
    /// Open-addressing hash table mapping sorted triple key -> (stamp, key, tet_id, local_face).
    table: Vec<(u32, u64, u32, u8)>,
    table_stamp: u32,
}

impl<'a> Triangulation<'a> {
    fn new(pts: &'a [[f64; 3]], w: &'a [f64]) -> Self {
        let cap = (pts.len() * 8).max(64);
        Self {
            pts,
            w,
            v: Vec::with_capacity(cap),
            nb: Vec::with_capacity(cap),
            alive: Vec::with_capacity(cap),
            free: Vec::new(),
            vis: Vec::with_capacity(cap),
            conf: Vec::with_capacity(cap),
            stamp: 1,
            last: 0,
            rng: 0x9e37_79b9_7f4a_7c15,
            cavity: Vec::with_capacity(64),
            created: Vec::with_capacity(128),
            table: vec![(0, 0, 0, 0); 1024],
            table_stamp: 1,
        }
    }

    #[inline(always)]
    fn rand_u32(&mut self) -> u32 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng = x;
        (x >> 32) as u32
    }

    #[inline(always)]
    fn alloc_tet(&mut self, verts: [u32; 4]) -> u32 {
        if let Some(id) = self.free.pop() {
            let idx = id as usize;
            self.v[idx] = verts;
            self.nb[idx] = [INF; 4];
            self.alive[idx] = true;
            id
        } else {
            let id = self.v.len() as u32;
            self.v.push(verts);
            self.nb.push([INF; 4]);
            self.alive.push(true);
            self.vis.push(0);
            self.conf.push(0);
            id
        }
    }

    #[inline(always)]
    fn free_tet(&mut self, id: u32) {
        self.alive[id as usize] = false;
        self.free.push(id);
    }

    #[inline]
    fn next_stamp(&mut self) -> u32 {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.vis.fill(0);
            self.conf.fill(0);
            self.stamp = 1;
        }
        self.stamp
    }

    #[inline]
    fn next_table_stamp(&mut self) -> u32 {
        self.table_stamp = self.table_stamp.wrapping_add(1);
        if self.table_stamp == 0 {
            for entry in &mut self.table {
                entry.0 = 0;
            }
            self.table_stamp = 1;
        }
        self.table_stamp
    }

    /// Build initial 1 finite + 4 infinite cells from 4 affinely independent vertices.
    fn init_first_tet(&mut self, mut a: u32, mut b: u32, c: u32, d: u32) {
        if orient3d_sos(self.pts, a, b, c, d) < 0 {
            std::mem::swap(&mut a, &mut b);
        }
        let t0 = self.alloc_tet([a, b, c, d]);
        // Each infinite cell shares facet FACET[f] with reversed orientation and INF in slot 3.
        // For facet (u, v, w) where orient3d(u, v, w, opp) > 0, the infinite cell is [u, w, v, INF]
        // so that (u, w, v) has outward normal pointing toward INF (away from opp).
        let mut inf_tets = [0u32; 4];
        for f in 0..4 {
            let [u, v, w] = [
                self.v[t0 as usize][FACET[f][0]],
                self.v[t0 as usize][FACET[f][1]],
                self.v[t0 as usize][FACET[f][2]],
            ];
            inf_tets[f] = self.alloc_tet([u, w, v, INF]);
        }
        // Stitch all 5 tets cleanly via hash table.
        self.created.clear();
        self.created.push(t0);
        self.created.extend_from_slice(&inf_tets);
        self.stitch_created_internal();
        self.last = t0;
    }

    /// Test whether vertex `e` conflicts with cell `c` (finite or infinite).
    fn conflict(&self, c: u32, e: u32) -> bool {
        let t = self.v[c as usize];
        // Check if infinite cell
        let inf_pos = if t[3] == INF {
            Some(3)
        } else if t[0] == INF {
            Some(0)
        } else if t[1] == INF {
            Some(1)
        } else if t[2] == INF {
            Some(2)
        } else {
            None
        };

        if let Some(p) = inf_pos {
            // Facet opposite INF is [t[FACET[p][0]], t[FACET[p][1]], t[FACET[p][2]]].
            // Since the finite cell on the other side has opp vertex on the NEGATIVE side of this facet
            // (because infinite cell has reversed orientation relative to finite cell),
            // let's check: for t0 = [a,b,c,d] with orient3d(a,b,c,d) > 0,
            // f=3 has FACET[3]=[0,1,2] -> u=a,v=b,w=c, orient3d(a,b,c,d) > 0.
            // Infinite cell was built as [a, c, b, INF].
            // Its FACET[3] = [0,1,2] -> (a, c, b).
            // For d (inside hull): orient3d(a, c, b, d) = -orient3d(a, b, c, d) < 0!
            // For e strictly OUTSIDE hull across face (a,b,c): orient3d(a, c, b, e) > 0!
            let f0 = t[FACET[p][0]];
            let f1 = t[FACET[p][1]];
            let f2 = t[FACET[p][2]];
            let s = orient3d_exact_sign(
                self.pts[f0 as usize],
                self.pts[f1 as usize],
                self.pts[f2 as usize],
                self.pts[e as usize],
            );
            if s > 0 {
                return true;
            }
            if s < 0 {
                return false;
            }
            // Coplanar with convex hull face!
            // With exact SoS: check the finite neighbor across this facet if it exists.
            // Wait: if e is coplanar with (f0, f1, f2), is e in conflict with infinite cell?
            // Using pure SoS on orient3d(f0, f1, f2, e) guarantees exact topological consistency
            // with all adjacent infinite cells! Wait: check if the finite neighbor also conflicts:
            // Actually, in 4D lower hull, an infinite facet corresponds to a vertical wall over
            // the 3D hull boundary. Under SoS perturbation of (x,y,z), orient3d_sos(f0,f1,f2,e) > 0
            // strictly determines whether perturbed e is outside the perturbed 3D convex hull!
            orient3d_sos_tiebreak(self.pts, f0, f1, f2, e) > 0
        } else {
            power_in_conflict(self.pts, self.w, t[0], t[1], t[2], t[3], e)
        }
    }

    /// Stochastic visibility walk starting from a finite cell to locate a cell containing `e`
    /// (or an infinite boundary cell if `e` is outside the convex hull).
    fn locate(&mut self, e: u32) -> u32 {
        let mut cur = self.last;
        if !self.alive[cur as usize] || self.is_infinite(cur) {
            cur = self
                .alive
                .iter()
                .enumerate()
                .find(|&(i, &a)| a && !self.is_infinite(i as u32))
                .map(|(i, _)| i as u32)
                .unwrap_or(0);
        }

        let max_steps = self.v.len().max(64) * 2;
        for _ in 0..max_steps {
            if self.is_infinite(cur) {
                return cur;
            }
            let t = self.v[cur as usize];
            let start = (self.rand_u32() & 3) as usize;
            let mut moved = false;
            for k in 0..4 {
                let f = (start + k) & 3;
                let f0 = t[FACET[f][0]];
                let f1 = t[FACET[f][1]];
                let f2 = t[FACET[f][2]];
                // Inside finite tet `cur`: orient3d(f0, f1, f2, t[f]) > 0.
                // If orient3d_sos(f0, f1, f2, e) < 0, e is on the opposite side of facet f.
                if orient3d_sos(self.pts, f0, f1, f2, e) < 0 {
                    cur = self.nb[cur as usize][f];
                    moved = true;
                    break;
                }
            }
            if !moved {
                return cur;
            }
        }

        // Fallback linear scan if stochastic walk ever stalled (should never happen with SoS).
        for i in 0..self.v.len() {
            if self.alive[i] && self.conflict(i as u32, e) {
                return i as u32;
            }
        }
        cur
    }

    #[inline(always)]
    fn is_infinite(&self, c: u32) -> bool {
        let t = self.v[c as usize];
        t[3] == INF || t[0] == INF || t[1] == INF || t[2] == INF
    }

    fn insert(&mut self, e: u32) {
        let start = self.locate(e);
        let seed = if self.conflict(start, e) {
            Some(start)
        } else {
            // Check 4 neighbors in case `e` sits right on a boundary facet or slightly outside
            let mut found = None;
            for f in 0..4 {
                let n = self.nb[start as usize][f];
                if n != INF && self.alive[n as usize] && self.conflict(n, e) {
                    found = Some(n);
                    break;
                }
            }
            found
        };

        let seed = match seed {
            Some(s) => s,
            None => return, // Ball `e` is hidden (redundant) in the regular triangulation!
        };

        // BFS to find all cells in conflict with `e`.
        let st = self.next_stamp();
        self.cavity.clear();
        self.cavity.push(seed);
        self.vis[seed as usize] = st;
        self.conf[seed as usize] = st;

        let mut head = 0usize;
        while head < self.cavity.len() {
            let c = self.cavity[head];
            head += 1;
            let nbs = self.nb[c as usize];
            for f in 0..4 {
                let n = nbs[f];
                if n == INF || self.vis[n as usize] == st {
                    continue;
                }
                self.vis[n as usize] = st;
                if self.conflict(n, e) {
                    self.conf[n as usize] = st;
                    self.cavity.push(n);
                }
            }
        }

        // Collect cavity boundary facets (facets where cavity cell borders a non-cavity cell)
        // and create one new cell per boundary facet connecting it to `e`.
        self.created.clear();
        let cav_len = self.cavity.len();
        for ci in 0..cav_len {
            let c = self.cavity[ci];
            let t = self.v[c as usize];
            let nbs = self.nb[c as usize];
            for f in 0..4 {
                let outside = nbs[f];
                if self.conf[outside as usize] == st {
                    continue;
                }
                // Boundary facet between `c` (inside cavity) and `outside` (outside cavity).
                // In `c`, FACET[f] = [u, v, w] is oriented so (u, v, w, t[f]) is positive.
                // Replacing t[f] by `e` gives [u, v, w, e] which keeps positive orientation
                // (Wait: if INF is among u,v,w, move INF to slot 3 with even/odd swap to keep orientation!).
                let u = t[FACET[f][0]];
                let v = t[FACET[f][1]];
                let w = t[FACET[f][2]];
                let new_verts = normalize_inf_slot([u, v, w, e]);
                let new_tet = self.alloc_tet(new_verts);

                // Find which local slot in `new_tet` is opposite facet {u, v, w} (= slot of `e`).
                let e_slot = new_verts.iter().position(|&x| x == e).unwrap();
                self.nb[new_tet as usize][e_slot] = outside;

                // Update `outside`'s back-pointer from `c` to `new_tet`.
                let out_nbs = &mut self.nb[outside as usize];
                for of in 0..4 {
                    if out_nbs[of] == c {
                        out_nbs[of] = new_tet;
                        break;
                    }
                }
                self.created.push(new_tet);
            }
        }

        // Free all cavity cells.
        for ci in 0..cav_len {
            let c = self.cavity[ci];
            self.free_tet(c);
        }

        // Stitch internal facets shared among newly created cells.
        self.stitch_created_internal();

        // Update `last` to a newly created finite cell.
        for &id in &self.created {
            if !self.is_infinite(id) {
                self.last = id;
                break;
            }
        }
    }

    fn stitch_created_internal(&mut self) {
        let needed = self.created.len() * 8;
        if self.table.len() < needed {
            let mut new_cap = self.table.len().max(1024);
            while new_cap < needed {
                new_cap <<= 1;
            }
            self.table.resize(new_cap, (0, 0, 0, 0));
        }
        let mask = self.table.len() - 1;
        let ts = self.next_table_stamp();

        for i in 0..self.created.len() {
            let c = self.created[i];
            let t = self.v[c as usize];
            for f in 0..4 {
                if self.nb[c as usize][f] != INF {
                    continue;
                }
                let key = facet_key(t[FACET[f][0]], t[FACET[f][1]], t[FACET[f][2]]);
                let mut idx = (mix64(key) as usize) & mask;
                loop {
                    let entry = self.table[idx];
                    if entry.0 != ts {
                        self.table[idx] = (ts, key, c, f as u8);
                        break;
                    }
                    if entry.1 == key {
                        let other = entry.2;
                        let of = entry.3 as usize;
                        self.nb[c as usize][f] = other;
                        self.nb[other as usize][of] = c;
                        break;
                    }
                    idx = (idx + 1) & mask;
                }
            }
        }
    }
}

/// Move `INF` (if present) to slot 3 using an even permutation (preserving orientation).
#[inline(always)]
fn normalize_inf_slot(v: [u32; 4]) -> [u32; 4] {
    if v[3] == INF {
        v
    } else if v[0] == INF {
        // Swap (0,3) and (1,2) -> even permutation
        [v[3], v[2], v[1], INF]
    } else if v[1] == INF {
        // Swap (1,3) and (0,2) -> even permutation
        [v[2], v[3], v[0], INF]
    } else if v[2] == INF {
        // Swap (2,3) and (0,1) -> even permutation
        [v[1], v[0], v[3], INF]
    } else {
        v
    }
}

#[inline(always)]
fn facet_key(mut a: u32, mut b: u32, mut c: u32) -> u64 {
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    if b > c {
        std::mem::swap(&mut b, &mut c);
    }
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    // Map INF (u32::MAX) to (1<<21)-1 so 3 * 21 = 63 bits fits uniquely for n < 2_000_000.
    let ka = if a == INF { 0x1f_ffffu64 } else { a as u64 };
    let kb = if b == INF { 0x1f_ffffu64 } else { b as u64 };
    let kc = if c == INF { 0x1f_ffffu64 } else { c as u64 };
    (ka << 42) | (kb << 21) | kc
}

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn morton3_expand(mut v: u32) -> u64 {
    v &= 0x1f_ffff;
    let mut x = v as u64;
    x = (x | (x << 32)) & 0x001f_0000_0000_ffff;
    x = (x | (x << 16)) & 0x001f_0000_ff00_00ff;
    x = (x | (x << 8)) & 0x100f_00f0_0f00_f00f;
    x = (x | (x << 4)) & 0x10c3_0c30_c30c_30c3;
    x = (x | (x << 2)) & 0x1249_2492_4924_9249;
    x
}

fn brio_morton_order(pts: &[[f64; 3]]) -> Vec<u32> {
    let n = pts.len();
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in pts {
        for k in 0..3 {
            if p[k] < lo[k] {
                lo[k] = p[k];
            }
            if p[k] > hi[k] {
                hi[k] = p[k];
            }
        }
    }
    let span = (hi[0] - lo[0])
        .max(hi[1] - lo[1])
        .max(hi[2] - lo[2])
        .max(1e-12);
    let scale = 2_097_151.0 / span;

    let mut keys: Vec<u64> = Vec::with_capacity(n);
    for p in pts {
        let ix = (((p[0] - lo[0]) * scale).clamp(0.0, 2_097_151.0)) as u32;
        let iy = (((p[1] - lo[1]) * scale).clamp(0.0, 2_097_151.0)) as u32;
        let iz = (((p[2] - lo[2]) * scale).clamp(0.0, 2_097_151.0)) as u32;
        keys.push(morton3_expand(ix) | (morton3_expand(iy) << 1) | (morton3_expand(iz) << 2));
    }

    // Deterministic BRIO: partition into geometric rounds (each ~half remaining),
    // sorting each round by Morton Z-curve key for spatial walk locality.
    let mut rem: Vec<u32> = (0..n as u32).collect();
    let mut rounds: Vec<Vec<u32>> = Vec::new();
    let mut rng: u64 = 0x517c_c1b7_2722_0a95;
    while rem.len() > 64 {
        let mut cur = Vec::with_capacity(rem.len() / 2 + 1);
        let mut next = Vec::with_capacity(rem.len() / 2 + 1);
        for &idx in &rem {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            if (rng & 1) == 0 {
                cur.push(idx);
            } else {
                next.push(idx);
            }
        }
        if cur.is_empty() || next.is_empty() {
            break;
        }
        cur.sort_unstable_by_key(|&i| keys[i as usize]);
        rounds.push(cur);
        rem = next;
    }
    rem.sort_unstable_by_key(|&i| keys[i as usize]);
    rounds.push(rem);

    let mut order = Vec::with_capacity(n);
    for r in rounds.into_iter().rev() {
        order.extend(r);
    }
    order
}

/// Output of regular (weighted Delaunay) triangulation.
#[derive(Debug, Clone)]
pub struct RegularTriangulation {
    /// Original ball centers `[n_points * 3]`.
    pub points: Vec<f64>,
    /// Original squared radii `[n_points]`.
    pub weights: Vec<f64>,
    /// Tetrahedra `[n_tets][4]` indexed into the ORIGINAL input ball indices.
    pub tetrahedra: Vec<[i32; 4]>,
}

/// Compute exact 3D regular triangulation of balls `(coords[3*n], radii[n])`.
/// Matches `alphasurf.surface.regular_triangulation.regular_triangulation` duplicate-center
/// and hidden-ball semantics.
pub fn regular_triangulation(coords: &[f64], radii: &[f64]) -> Result<RegularTriangulation> {
    let n = radii.len();
    if coords.len() != n * 3 {
        bail!("coords len {} != 3 * radii len {}", coords.len(), n);
    }
    if n < 4 {
        bail!("need at least 4 balls to triangulate, got {n}");
    }
    for &c in coords {
        if !c.is_finite() {
            bail!("non-finite coordinate in regular_triangulation");
        }
    }
    for &r in radii {
        if !r.is_finite() || r < 0.0 {
            bail!("invalid radius {r} in regular_triangulation");
        }
    }

    let weights: Vec<f64> = radii.iter().map(|&r| r * r).collect();

    // Deduplicate exact duplicate centers: keep largest weight, breaking ties by lowest index.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        let pa = &coords[a * 3..a * 3 + 3];
        let pb = &coords[b * 3..b * 3 + 3];
        pa[0]
            .total_cmp(&pb[0])
            .then_with(|| pa[1].total_cmp(&pb[1]))
            .then_with(|| pa[2].total_cmp(&pb[2]))
            .then_with(|| weights[b].total_cmp(&weights[a]))
            .then_with(|| a.cmp(&b))
    });

    let mut keep: Vec<usize> = Vec::with_capacity(n);
    for &idx in &order {
        if let Some(&prev) = keep.last() {
            let p0 = &coords[prev * 3..prev * 3 + 3];
            let p1 = &coords[idx * 3..idx * 3 + 3];
            if p0[0] == p1[0] && p0[1] == p1[1] && p0[2] == p1[2] {
                continue;
            }
        }
        keep.push(idx);
    }
    // Restore deterministic input order among kept indices (doesn't change unique triangulation,
    // and keeps SoS tie-break indices monotonic with input atom order!).
    keep.sort_unstable();

    let nk = keep.len();
    if nk < 4 {
        bail!("need at least 4 unique ball centres to triangulate, got {nk}");
    }

    let work_pts: Vec<[f64; 3]> = keep
        .iter()
        .map(|&i| [coords[i * 3], coords[i * 3 + 1], coords[i * 3 + 2]])
        .collect();
    let work_w: Vec<f64> = keep.iter().map(|&i| weights[i]).collect();

    if nk == 4 {
        let s = orient3d_exact_sign(work_pts[0], work_pts[1], work_pts[2], work_pts[3]);
        if s == 0 {
            bail!("four ball centres are affinely degenerate");
        }
        return Ok(RegularTriangulation {
            points: coords.to_vec(),
            weights,
            tetrahedra: vec![[keep[0] as i32, keep[1] as i32, keep[2] as i32, keep[3] as i32]],
        });
    }

    let ins_order = brio_morton_order(&work_pts);

    // Find 4 non-coplanar vertices to seed the triangulation (preferring well-conditioned volume).
    let i0 = ins_order[0];
    let p0 = work_pts[i0 as usize];
    let mut i1 = ins_order[1];
    let mut best_d2 = -1.0f64;
    for &cand in ins_order.iter().skip(1).take(64) {
        let d2 = norm2_3(sub3(work_pts[cand as usize], p0));
        if d2 > best_d2 {
            best_d2 = d2;
            i1 = cand;
        }
    }
    let p1 = work_pts[i1 as usize];
    let d01 = sub3(p1, p0);

    let mut i2 = u32::MAX;
    let mut best_area2 = 0.0f64;
    for &cand in &ins_order {
        if cand == i0 || cand == i1 {
            continue;
        }
        let d02 = sub3(work_pts[cand as usize], p0);
        let cx = d01[1] * d02[2] - d01[2] * d02[1];
        let cy = d01[2] * d02[0] - d01[0] * d02[2];
        let cz = d01[0] * d02[1] - d01[1] * d02[0];
        let a2 = cx * cx + cy * cy + cz * cz;
        if a2 > best_area2 {
            best_area2 = a2;
            i2 = cand;
        }
        if best_area2 > 1e-4 && cand == ins_order[ins_order.len().min(64) - 1] {
            break;
        }
    }
    if i2 == u32::MAX || best_area2 == 0.0 {
        bail!("empty regular triangulation: all ball centres are collinear");
    }

    let mut i3 = u32::MAX;
    let mut best_vol = 0.0f64;
    let p2 = work_pts[i2 as usize];
    let d02 = sub3(p2, p0);
    for &cand in &ins_order {
        if cand == i0 || cand == i1 || cand == i2 {
            continue;
        }
        let vol = det3(d01, d02, sub3(work_pts[cand as usize], p0)).abs();
        if vol > best_vol {
            best_vol = vol;
            i3 = cand;
        }
        if best_vol > 1e-3 && cand == ins_order[ins_order.len().min(128) - 1] {
            break;
        }
    }
    if i3 == u32::MAX {
        bail!("empty regular triangulation: all ball centres are coplanar");
    }
    // Verify exact non-degeneracy of seed (or scan all vertices)
    if orient3d_exact_sign(p0, p1, p2, work_pts[i3 as usize]) == 0 {
        let mut found = None;
        for &cand in &ins_order {
            if cand != i0
                && cand != i1
                && cand != i2
                && orient3d_exact_sign(p0, p1, p2, work_pts[cand as usize]) != 0
            {
                found = Some(cand);
                break;
            }
        }
        match found {
            Some(v) => i3 = v,
            None => bail!("empty regular triangulation: all ball centres are coplanar"),
        }
    }

    let mut tri = Triangulation::new(&work_pts, &work_w);
    tri.init_first_tet(i0, i1, i2, i3);

    for &idx in &ins_order {
        if idx == i0 || idx == i1 || idx == i2 || idx == i3 {
            continue;
        }
        tri.insert(idx);
    }

    // Extract finite, non-zero-volume tetrahedra mapped back to original input indices.
    let mut tets = Vec::with_capacity(tri.v.len());
    for i in 0..tri.v.len() {
        if !tri.alive[i] {
            continue;
        }
        let t = tri.v[i];
        if t[0] == INF || t[1] == INF || t[2] == INF || t[3] == INF {
            continue;
        }
        // Drop strictly coplanar SoS sliver tetrahedra on the convex hull boundary
        // (analogous to Qhull's `lower = hull.equations[:, 3] < -1e-12` dropping vertical facets!).
        let pa = work_pts[t[0] as usize];
        let pb = work_pts[t[1] as usize];
        let pc = work_pts[t[2] as usize];
        let pd = work_pts[t[3] as usize];
        let vol = det3(sub3(pb, pa), sub3(pc, pa), sub3(pd, pa)).abs();
        if vol <= 1e-12 {
            // Only drop if genuinely flat/vertical facet (consistent with Qhull lower-hull test)
            if orient3d_exact_sign(pa, pb, pc, pd) == 0 {
                continue;
            }
        }
        tets.push([
            keep[t[0] as usize] as i32,
            keep[t[1] as usize] as i32,
            keep[t[2] as usize] as i32,
            keep[t[3] as usize] as i32,
        ]);
    }

    if tets.is_empty() {
        bail!("empty regular triangulation: input balls are degenerate");
    }

    Ok(RegularTriangulation {
        points: coords.to_vec(),
        weights,
        tetrahedra: tets,
    })
}
