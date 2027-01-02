//! Exact geometric predicates on integer grid coordinates.
//!
//! Every input coordinate is an integer (micro-Angstrom grid, see `geom`), so the
//! f64 differences are exact and a classic static error-bound filter decides the
//! sign in the overwhelming majority of cases. When the filter is inconclusive the
//! determinant is re-evaluated exactly with fixed-width 512-bit integers.

/// Signed 512-bit two's complement integer, little-endian limbs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct I512([u64; 8]);

impl I512 {
    fn from_i64(v: i64) -> Self {
        let fill = if v < 0 { u64::MAX } else { 0 };
        let mut l = [fill; 8];
        l[0] = v as u64;
        I512(l)
    }
    fn add(self, o: Self) -> Self {
        let mut r = [0u64; 8];
        let mut carry = 0u64;
        for i in 0..8 {
            let (s1, c1) = self.0[i].overflowing_add(o.0[i]);
            let (s2, c2) = s1.overflowing_add(carry);
            r[i] = s2;
            carry = (c1 as u64) + (c2 as u64);
        }
        I512(r)
    }
    fn neg(self) -> Self {
        let mut r = [0u64; 8];
        for i in 0..8 {
            r[i] = !self.0[i];
        }
        I512(r).add(I512::from_i64(1))
    }
    fn sub(self, o: Self) -> Self {
        self.add(o.neg())
    }
    fn is_neg(&self) -> bool {
        (self.0[7] >> 63) == 1
    }
    fn is_zero(&self) -> bool {
        self.0.iter().all(|&x| x == 0)
    }
    fn mul(self, o: Self) -> Self {
        let neg = self.is_neg() != o.is_neg();
        let a = if self.is_neg() { self.neg() } else { self };
        let b = if o.is_neg() { o.neg() } else { o };
        let mut r = [0u64; 8];
        for i in 0..8 {
            if a.0[i] == 0 {
                continue;
            }
            let mut carry: u128 = 0;
            for j in 0..(8 - i) {
                let cur = r[i + j] as u128 + (a.0[i] as u128) * (b.0[j] as u128) + carry;
                r[i + j] = cur as u64;
                carry = cur >> 64;
            }
        }
        let p = I512(r);
        if neg {
            p.neg()
        } else {
            p
        }
    }
    fn sign(&self) -> i32 {
        if self.is_zero() {
            0
        } else if self.is_neg() {
            -1
        } else {
            1
        }
    }
}

#[inline(always)]
fn sgn(x: f64) -> i32 {
    if x > 0.0 {
        1
    } else if x < 0.0 {
        -1
    } else {
        0
    }
}

/// Sign of det[a-d; b-d; c-d]. Positive when d lies below the plane of a,b,c
/// (a,b,c counter-clockwise seen from above) — Shewchuk's convention.
#[inline]
pub fn orient3d(a: &[i64; 3], b: &[i64; 3], c: &[i64; 3], d: &[i64; 3]) -> i32 {
    let adx = (a[0] - d[0]) as f64;
    let ady = (a[1] - d[1]) as f64;
    let adz = (a[2] - d[2]) as f64;
    let bdx = (b[0] - d[0]) as f64;
    let bdy = (b[1] - d[1]) as f64;
    let bdz = (b[2] - d[2]) as f64;
    let cdx = (c[0] - d[0]) as f64;
    let cdy = (c[1] - d[1]) as f64;
    let cdz = (c[2] - d[2]) as f64;
    let bdxcdy = bdx * cdy;
    let cdxbdy = cdx * bdy;
    let cdxady = cdx * ady;
    let adxcdy = adx * cdy;
    let adxbdy = adx * bdy;
    let bdxady = bdx * ady;
    let det = adz * (bdxcdy - cdxbdy) + bdz * (cdxady - adxcdy) + cdz * (adxbdy - bdxady);
    let permanent = (bdxcdy.abs() + cdxbdy.abs()) * adz.abs()
        + (cdxady.abs() + adxcdy.abs()) * bdz.abs()
        + (adxbdy.abs() + bdxady.abs()) * cdz.abs();
    let errbound = 1.0e-15 * permanent;
    if det > errbound || -det > errbound {
        return sgn(det);
    }
    orient3d_exact(a, b, c, d)
}

/// Fast pre-cast f64 variant of `orient3d` for coordinates bounded by `|c| <= 2^43`
/// (where `a[k] - d[k]` is exact in IEEE-754 f64, bit-identical to `orient3d`).
#[inline(always)]
pub(crate) fn orient3d_f64(
    a: &[f64; 3],
    b: &[f64; 3],
    c: &[f64; 3],
    d: &[f64; 3],
    ai: &[i64; 3],
    bi: &[i64; 3],
    ci: &[i64; 3],
    di: &[i64; 3],
) -> i32 {
    let adx = a[0] - d[0];
    let ady = a[1] - d[1];
    let adz = a[2] - d[2];
    let bdx = b[0] - d[0];
    let bdy = b[1] - d[1];
    let bdz = b[2] - d[2];
    let cdx = c[0] - d[0];
    let cdy = c[1] - d[1];
    let cdz = c[2] - d[2];
    let bdxcdy = bdx * cdy;
    let cdxbdy = cdx * bdy;
    let cdxady = cdx * ady;
    let adxcdy = adx * cdy;
    let adxbdy = adx * bdy;
    let bdxady = bdx * ady;
    let det = adz * (bdxcdy - cdxbdy) + bdz * (cdxady - adxcdy) + cdz * (adxbdy - bdxady);
    let permanent = (bdxcdy.abs() + cdxbdy.abs()) * adz.abs()
        + (cdxady.abs() + adxcdy.abs()) * bdz.abs()
        + (adxbdy.abs() + bdxady.abs()) * cdz.abs();
    let errbound = 1.0e-15 * permanent;
    if det > errbound || -det > errbound {
        return sgn(det);
    }
    orient3d_exact(ai, bi, ci, di)
}

#[cold]
fn orient3d_exact(a: &[i64; 3], b: &[i64; 3], c: &[i64; 3], d: &[i64; 3]) -> i32 {
    let f = |p: &[i64; 3], i: usize| I512::from_i64(p[i] - d[i]);
    let (adx, ady, adz) = (f(a, 0), f(a, 1), f(a, 2));
    let (bdx, bdy, bdz) = (f(b, 0), f(b, 1), f(b, 2));
    let (cdx, cdy, cdz) = (f(c, 0), f(c, 1), f(c, 2));
    let t1 = adz.mul(bdx.mul(cdy).sub(cdx.mul(bdy)));
    let t2 = bdz.mul(cdx.mul(ady).sub(adx.mul(cdy)));
    let t3 = cdz.mul(adx.mul(bdy).sub(bdx.mul(ady)));
    t1.add(t2).add(t3).sign()
}

/// Positive when e lies strictly inside the sphere through a,b,c,d, provided
/// orient3d(a,b,c,d) > 0 (Shewchuk's convention).
#[inline]
pub fn insphere(a: &[i64; 3], b: &[i64; 3], c: &[i64; 3], d: &[i64; 3], e: &[i64; 3]) -> i32 {
    let aex = (a[0] - e[0]) as f64;
    let aey = (a[1] - e[1]) as f64;
    let aez = (a[2] - e[2]) as f64;
    let bex = (b[0] - e[0]) as f64;
    let bey = (b[1] - e[1]) as f64;
    let bez = (b[2] - e[2]) as f64;
    let cex = (c[0] - e[0]) as f64;
    let cey = (c[1] - e[1]) as f64;
    let cez = (c[2] - e[2]) as f64;
    let dex = (d[0] - e[0]) as f64;
    let dey = (d[1] - e[1]) as f64;
    let dez = (d[2] - e[2]) as f64;

    let aexbey = aex * bey;
    let bexaey = bex * aey;
    let ab = aexbey - bexaey;
    let bexcey = bex * cey;
    let cexbey = cex * bey;
    let bc = bexcey - cexbey;
    let cexdey = cex * dey;
    let dexcey = dex * cey;
    let cd = cexdey - dexcey;
    let dexaey = dex * aey;
    let aexdey = aex * dey;
    let da = dexaey - aexdey;
    let aexcey = aex * cey;
    let cexaey = cex * aey;
    let ac = aexcey - cexaey;
    let bexdey = bex * dey;
    let dexbey = dex * bey;
    let bd = bexdey - dexbey;

    let abc = aez * bc - bez * ac + cez * ab;
    let bcd = bez * cd - cez * bd + dez * bc;
    let cda = cez * da + dez * ac + aez * cd;
    let dab = dez * ab + aez * bd + bez * da;

    let alift = aex * aex + aey * aey + aez * aez;
    let blift = bex * bex + bey * bey + bez * bez;
    let clift = cex * cex + cey * cey + cez * cez;
    let dlift = dex * dex + dey * dey + dez * dez;

    let det = (dlift * abc - clift * dab) + (blift * cda - alift * bcd);

    let aezp = aez.abs();
    let bezp = bez.abs();
    let cezp = cez.abs();
    let dezp = dez.abs();
    let aexbeyp = aexbey.abs();
    let bexaeyp = bexaey.abs();
    let bexceyp = bexcey.abs();
    let cexbeyp = cexbey.abs();
    let cexdeyp = cexdey.abs();
    let dexceyp = dexcey.abs();
    let dexaeyp = dexaey.abs();
    let aexdeyp = aexdey.abs();
    let aexceyp = aexcey.abs();
    let cexaeyp = cexaey.abs();
    let bexdeyp = bexdey.abs();
    let dexbeyp = dexbey.abs();
    let permanent = ((cexdeyp + dexceyp) * bezp
        + (dexbeyp + bexdeyp) * cezp
        + (bexceyp + cexbeyp) * dezp)
        * alift
        + ((dexaeyp + aexdeyp) * cezp + (aexceyp + cexaeyp) * dezp + (cexdeyp + dexceyp) * aezp)
            * blift
        + ((aexbeyp + bexaeyp) * dezp + (bexdeyp + dexbeyp) * aezp + (dexaeyp + aexdeyp) * bezp)
            * clift
        + ((bexceyp + cexbeyp) * aezp + (cexaeyp + aexceyp) * bezp + (aexbeyp + bexaeyp) * cezp)
            * dlift;
    let errbound = 2.0e-15 * permanent;
    if det > errbound || -det > errbound {
        return sgn(det);
    }
    insphere_exact(a, b, c, d, e)
}

/// Fast pre-cast f64 variant of `insphere` with a mathematically sound O(1)
/// static error filter (`err2 = 4e-27 * max(alift,blift,clift,dlift)^5 >= (2e-15 * permanent)^2`)
/// before falling back to the exact permanent check and 512-bit integer arithmetic.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn insphere_f64(
    a: &[f64; 3],
    b: &[f64; 3],
    c: &[f64; 3],
    d: &[f64; 3],
    e: &[f64; 3],
    ai: &[i64; 3],
    bi: &[i64; 3],
    ci: &[i64; 3],
    di: &[i64; 3],
    ei: &[i64; 3],
) -> i32 {
    let aex = a[0] - e[0];
    let aey = a[1] - e[1];
    let aez = a[2] - e[2];
    let bex = b[0] - e[0];
    let bey = b[1] - e[1];
    let bez = b[2] - e[2];
    let cex = c[0] - e[0];
    let cey = c[1] - e[1];
    let cez = c[2] - e[2];
    let dex = d[0] - e[0];
    let dey = d[1] - e[1];
    let dez = d[2] - e[2];

    let aexbey = aex * bey;
    let bexaey = bex * aey;
    let ab = aexbey - bexaey;
    let bexcey = bex * cey;
    let cexbey = cex * bey;
    let bc = bexcey - cexbey;
    let cexdey = cex * dey;
    let dexcey = dex * cey;
    let cd = cexdey - dexcey;
    let dexaey = dex * aey;
    let aexdey = aex * dey;
    let da = dexaey - aexdey;
    let aexcey = aex * cey;
    let cexaey = cex * aey;
    let ac = aexcey - cexaey;
    let bexdey = bex * dey;
    let dexbey = dex * bey;
    let bd = bexdey - dexbey;

    let abc = aez * bc - bez * ac + cez * ab;
    let bcd = bez * cd - cez * bd + dez * bc;
    let cda = cez * da + dez * ac + aez * cd;
    let dab = dez * ab + aez * bd + bez * da;

    let alift = aex * aex + aey * aey + aez * aez;
    let blift = bex * bex + bey * bey + bez * bez;
    let clift = cex * cex + cey * cey + cez * cez;
    let dlift = dex * dex + dey * dey + dez * dez;

    let det = (dlift * abc - clift * dab) + (blift * cda - alift * bcd);

    // Since permanent <= 24 * m2^2.5 where m2 = max(alift, blift, clift, dlift),
    // (2e-15 * permanent)^2 <= 2.304e-27 * m2^5 < 4.0e-27 * m2^5.
    let m2 = alift.max(blift).max(clift).max(dlift);
    let m2_2 = m2 * m2;
    let err2 = 4.0e-27 * m2_2 * m2_2 * m2;
    if det.is_finite() && det * det > err2 {
        return sgn(det);
    }
    insphere_slow(
        aexbey, bexaey, bexcey, cexbey, cexdey, dexcey, dexaey, aexdey, aexcey, cexaey, bexdey,
        dexbey, aez, bez, cez, dez, alift, blift, clift, dlift, det, ai, bi, ci, di, ei,
    )
}

#[cold]
#[allow(clippy::too_many_arguments)]
fn insphere_slow(
    aexbey: f64,
    bexaey: f64,
    bexcey: f64,
    cexbey: f64,
    cexdey: f64,
    dexcey: f64,
    dexaey: f64,
    aexdey: f64,
    aexcey: f64,
    cexaey: f64,
    bexdey: f64,
    dexbey: f64,
    aez: f64,
    bez: f64,
    cez: f64,
    dez: f64,
    alift: f64,
    blift: f64,
    clift: f64,
    dlift: f64,
    det: f64,
    ai: &[i64; 3],
    bi: &[i64; 3],
    ci: &[i64; 3],
    di: &[i64; 3],
    ei: &[i64; 3],
) -> i32 {
    let aezp = aez.abs();
    let bezp = bez.abs();
    let cezp = cez.abs();
    let dezp = dez.abs();
    let aexbeyp = aexbey.abs();
    let bexaeyp = bexaey.abs();
    let bexceyp = bexcey.abs();
    let cexbeyp = cexbey.abs();
    let cexdeyp = cexdey.abs();
    let dexceyp = dexcey.abs();
    let dexaeyp = dexaey.abs();
    let aexdeyp = aexdey.abs();
    let aexceyp = aexcey.abs();
    let cexaeyp = cexaey.abs();
    let bexdeyp = bexdey.abs();
    let dexbeyp = dexbey.abs();
    let permanent = ((cexdeyp + dexceyp) * bezp
        + (dexbeyp + bexdeyp) * cezp
        + (bexceyp + cexbeyp) * dezp)
        * alift
        + ((dexaeyp + aexdeyp) * cezp + (aexceyp + cexaeyp) * dezp + (cexdeyp + dexceyp) * aezp)
            * blift
        + ((aexbeyp + bexaeyp) * dezp + (bexdeyp + dexbeyp) * aezp + (dexaeyp + aexdeyp) * bezp)
            * clift
        + ((bexceyp + cexbeyp) * aezp + (cexaeyp + aexceyp) * bezp + (aexbeyp + bexaeyp) * cezp)
            * dlift;
    let errbound = 2.0e-15 * permanent;
    if det > errbound || -det > errbound {
        return sgn(det);
    }
    insphere_exact(ai, bi, ci, di, ei)
}

#[cold]
fn insphere_exact(a: &[i64; 3], b: &[i64; 3], c: &[i64; 3], d: &[i64; 3], e: &[i64; 3]) -> i32 {
    let f = |p: &[i64; 3], i: usize| I512::from_i64(p[i] - e[i]);
    let (aex, aey, aez) = (f(a, 0), f(a, 1), f(a, 2));
    let (bex, bey, bez) = (f(b, 0), f(b, 1), f(b, 2));
    let (cex, cey, cez) = (f(c, 0), f(c, 1), f(c, 2));
    let (dex, dey, dez) = (f(d, 0), f(d, 1), f(d, 2));
    let ab = aex.mul(bey).sub(bex.mul(aey));
    let bc = bex.mul(cey).sub(cex.mul(bey));
    let cd = cex.mul(dey).sub(dex.mul(cey));
    let da = dex.mul(aey).sub(aex.mul(dey));
    let ac = aex.mul(cey).sub(cex.mul(aey));
    let bd = bex.mul(dey).sub(dex.mul(bey));
    let abc = aez.mul(bc).sub(bez.mul(ac)).add(cez.mul(ab));
    let bcd = bez.mul(cd).sub(cez.mul(bd)).add(dez.mul(bc));
    let cda = cez.mul(da).add(dez.mul(ac)).add(aez.mul(cd));
    let dab = dez.mul(ab).add(aez.mul(bd)).add(bez.mul(da));
    let lift = |x: I512, y: I512, z: I512| x.mul(x).add(y.mul(y)).add(z.mul(z));
    let alift = lift(aex, aey, aez);
    let blift = lift(bex, bey, bez);
    let clift = lift(cex, cey, cez);
    let dlift = lift(dex, dey, dez);
    let det = dlift
        .mul(abc)
        .sub(clift.mul(dab))
        .add(blift.mul(cda).sub(alift.mul(bcd)));
    det.sign()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn orientation_and_insphere_conventions() {
        let a = [0, 0, 0];
        let b = [1000, 0, 0];
        let c = [0, 1000, 0];
        let d_below = [0, 0, -1000];
        let d_above = [0, 0, 1000];
        assert_eq!(orient3d(&a, &b, &c, &d_below), 1);
        assert_eq!(orient3d(&a, &b, &c, &d_above), -1);
        assert_eq!(orient3d(&a, &b, &c, &[5, 5, 0]), 0);
        // positively oriented tet (a,b,c,d_below)
        assert_eq!(insphere(&a, &b, &c, &d_below, &[100, 100, -100]), 1);
        assert_eq!(insphere(&a, &b, &c, &d_below, &[5000, 5000, 5000]), -1);
        // point exactly on the sphere: the 8th cube corner
        let a2 = [0, 0, 0];
        let b2 = [10, 0, 0];
        let c2 = [0, 10, 0];
        let d2 = [0, 0, -10];
        assert_eq!(orient3d(&a2, &b2, &c2, &d2), 1);
        assert_eq!(insphere(&a2, &b2, &c2, &d2, &[10, 10, -10]), 0);
    }
    #[test]
    fn big_coordinates_exact() {
        let m: i64 = 1 << 42;
        let a = [m, m, m];
        let b = [m, -m, -m];
        let c = [-m, m, -m];
        let d = [-m, -m, m];
        let s = orient3d(&a, &b, &c, &d);
        assert!(s != 0);
        assert_eq!(orient3d_exact(&a, &b, &c, &d), s);
        let e = [12345, -678, 91011];
        let (p, q) = if s > 0 { (a, b) } else { (b, a) };
        assert_eq!(insphere(&p, &q, &c, &d, &e), 1);
        assert_eq!(insphere_exact(&p, &q, &c, &d, &e), 1);
        let to_f = |v: &[i64; 3]| [v[0] as f64, v[1] as f64, v[2] as f64];
        assert_eq!(
            orient3d_f64(&to_f(&a), &to_f(&b), &to_f(&c), &to_f(&d), &a, &b, &c, &d),
            s
        );
        assert_eq!(
            insphere_f64(
                &to_f(&p),
                &to_f(&q),
                &to_f(&c),
                &to_f(&d),
                &to_f(&e),
                &p,
                &q,
                &c,
                &d,
                &e
            ),
            1
        );
    }
    #[test]
    fn fast_f64_predicates_match_exact_near_degeneracies() {
        let to_f = |v: &[i64; 3]| [v[0] as f64, v[1] as f64, v[2] as f64];
        let cases: &[([i64; 3], [i64; 3], [i64; 3], [i64; 3], [i64; 3])] = &[
            ([0, 0, 0], [1000, 0, 0], [0, 1000, 0], [0, 0, -1000], [1000, 1000, -1000]),
            ([0, 0, 0], [1000, 0, 0], [0, 1000, 0], [0, 0, -1000], [1000, 1000, -999]),
            ([0, 0, 0], [1000, 0, 0], [0, 1000, 0], [0, 0, -1000], [1000, 1000, -1001]),
            ([0, 0, 0], [1 << 30, 0, 0], [0, 1 << 30, 0], [0, 0, -(1 << 30)], [1 << 30, 1 << 30, -(1 << 30)]),
            ([0, 0, 0], [1 << 30, 0, 0], [0, 1 << 30, 0], [0, 0, -(1 << 30)], [1 << 30, 1 << 30, -(1 << 30) + 1]),
            ([0, 0, 0], [1 << 30, 0, 0], [0, 1 << 30, 0], [0, 0, -(1 << 30)], [1 << 30, 1 << 30, -(1 << 30) - 1]),
            ([0, 0, 0], [1 << 20, 1, 0], [0, 1 << 20, 0], [1 << 20, 1 << 20, 1], [1 << 19, 1 << 19, 0]),
        ];
        for (a, b, c, d, e) in cases {
            let o_ref = orient3d(a, b, c, d);
            let o_fast = orient3d_f64(&to_f(a), &to_f(b), &to_f(c), &to_f(d), a, b, c, d);
            assert_eq!(o_fast, o_ref);
            let s_ref = insphere(a, b, c, d, e);
            let s_fast = insphere_f64(
                &to_f(a),
                &to_f(b),
                &to_f(c),
                &to_f(d),
                &to_f(e),
                a,
                b,
                c,
                d,
                e,
            );
            assert_eq!(s_fast, s_ref);
        }
    }
}
