//! Numerical utilities: brent/onedimenmin, gamma functions, pnorm, Knuth RNG,
//! tred2/tqli eigen-decomposition. (FastTree.c 8725-8750, 8828-9205, 9656-9820)
//! OWNER: agent B

use std::sync::Mutex;

/* Brent's method constants (FastTree.c 8820-8825) */
const ITMAX: i32 = 100;
const CGOLD: f64 = 0.3819660;
const ZEPS: f64 = 1.0e-10;

#[inline(always)]
fn sign(a: f64, b: f64) -> f64 {
    if b >= 0.0 { a.abs() } else { -a.abs() }
}

/* one-dimensional minimization - as input a lower and an upper limit and a trial
  value for the minimum is needed: xmin < xguess < xmax
  the function and a fractional tolerance has to be specified
  onedimenmin returns the optimal x value and the value of the function
  and its second derivative at this point
  */
pub fn onedimenmin(xmin: f64, xguess: f64, xmax: f64, f: &mut dyn FnMut(f64) -> f64,
                   ftol: f64, atol: f64, fx: &mut f64, f2x: &mut f64) -> f64 {
    let mut ax;
    let mut bx;
    let mut cx;
    /* first attempt to bracketize minimum */
    if xguess == xmin {
        ax = xmin;
        bx = 2.0 * xguess;
        cx = 10.0 * xguess;
    } else if xguess <= 2.0 * xmin {
        ax = xmin;
        bx = xguess;
        cx = 5.0 * xguess;
    } else {
        ax = 0.5 * xguess;
        bx = xguess;
        cx = 2.0 * xguess;
    }
    if cx > xmax {
        cx = xmax;
    }
    if bx >= cx {
        bx = 0.5 * (ax + cx);
    }
    if crate::opts::opts().verbose > 4 {
        eprint!("onedimenmin lo {:.4} guess {:.4} hi {:.4} range {:.4} {:.4}\n", ax, bx, cx, xmin, xmax);
    }
    /* ideally this range includes the true minimum, i.e., fb < fa and fb < fc;
       if not, we gradually expand the boundaries until it does,
       or we near the boundary of the allowed range and use that */
    let mut fa = f(ax);
    let fb = f(bx);
    let mut fc = f(cx);
    while fa < fb && ax > xmin {
        ax = (ax + xmin) / 2.0;
        if ax < 2.0 * xmin {
            /* give up on shrinking the region */
            ax = xmin;
        }
        fa = f(ax);
    }
    while fc < fb && cx < xmax {
        cx = (cx + xmax) / 2.0;
        if cx > xmax * 0.95 {
            cx = xmax;
        }
        fc = f(cx);
    }
    let optx = brent(ax, bx, cx, f, ftol, atol, fx, f2x, fa, fb, fc);

    if crate::opts::opts().verbose > 4 {
        eprint!("onedimenmin reaches optimum f({:.4}) = {:.4} f2x {:.4}\n", optx, *fx, *f2x);
    }
    optx /* return optimal x */
}

/// Brent's method in one dimension
pub fn brent(ax: f64, bx: f64, cx: f64, f: &mut dyn FnMut(f64) -> f64, ftol: f64, atol: f64,
             foptx: &mut f64, f2optx: &mut f64, fax: f64, fbx: f64, fcx: f64) -> f64 {
    let mut d: f64 = 0.0;
    let mut e: f64 = 0.0;
    let mut etemp: f64;
    let mut fu: f64;
    let mut p: f64;
    let mut q: f64;
    let mut r: f64;
    let mut tol1: f64;
    let mut tol2: f64;
    let mut u: f64;
    let mut xm: f64;
    let (xw, wv, vx): (f64, f64, f64);

    let mut a = if ax < cx { ax } else { cx };
    let mut b = if ax > cx { ax } else { cx };
    let mut x = bx;
    let mut fx = fbx;
    let (mut w, mut fw, mut v, mut fv);
    if fax < fcx {
        w = ax;
        fw = fax;
        v = cx;
        fv = fcx;
    } else {
        w = cx;
        fw = fcx;
        v = ax;
        fv = fax;
    }
    for _iter in 1..=ITMAX {
        xm = 0.5 * (a + b);
        tol1 = ftol * x.abs();
        tol2 = 2.0 * (tol1 + ZEPS);
        if (x - xm).abs() <= (tol2 - 0.5 * (b - a)) || (a - b).abs() < atol {
            *foptx = fx;
            let xw = x - w;
            let wv = w - v;
            let vx = v - x;
            *f2optx = 2.0 * (fv * xw + fx * wv + fw * vx) / (v * v * xw + x * x * wv + w * w * vx);
            return x;
        }
        if e.abs() > tol1 {
            r = (x - w) * (fx - fv);
            q = (x - v) * (fx - fw);
            p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            etemp = e;
            e = d;
            if p.abs() >= (0.5 * q * etemp).abs() || p <= q * (a - x) || p >= q * (b - x) {
                e = if x >= xm { a - x } else { b - x };
                d = CGOLD * e;
            } else {
                d = p / q;
                u = x + d;
                if u - a < tol2 || b - u < tol2 {
                    d = sign(tol1, xm - x);
                }
            }
        } else {
            e = if x >= xm { a - x } else { b - x };
            d = CGOLD * e;
        }
        u = if d.abs() >= tol1 { x + d } else { x + sign(tol1, d) };
        fu = f(u);
        if fu <= fx {
            if u >= x { a = x; } else { b = x; }
            v = w; w = x; x = u;
            fv = fw; fw = fx; fx = fu;
        } else {
            if u < x { a = u; } else { b = u; }
            if fu <= fw || w == x {
                v = w;
                w = u;
                fv = fw;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }
    *foptx = fx;
    xw = x - w;
    wv = w - v;
    vx = v - x;
    *f2optx = 2.0 * (fv * xw + fx * wv + fw * vx) / (v * v * xw + x * x * wv + w * w * vx);
    x
}

/* Numerical code for the gamma distribution is modified from the PhyML 3 code
   (GNU public license) of Stephane Guindon */

/// ln(gamma(alpha)) for alpha>0, accurate to 10 decimal places (Pike & Hill 1966, Algorithm 291).
pub fn ln_gamma(alpha: f64) -> f64 {
    let mut x = alpha;
    let mut f = 0.0;
    let mut z: f64;
    if x < 7.0 {
        f = 1.0;
        z = x - 1.0;
        loop {
            z += 1.0;
            if !(z < 7.0) {
                break;
            }
            f *= z;
        }
        x = z;
        f = -f.ln();
    }
    z = 1.0 / (x * x);
    f + (x - 0.5) * x.ln() - x + 0.918938533204673
        + (((-0.000595238095238 * z + 0.000793650793651) * z - 0.002777777777778) * z
            + 0.083333333333333)
            / x
}

/// Incomplete gamma ratio I(x,alpha) (AS32, Bhattacharjee 1970); returns -1 on error.
/// (1) series expansion if (alpha>x || x<=1), (2) continued fraction otherwise.
pub fn incomplete_gamma(x: f64, alpha: f64, ln_gamma_alpha: f64) -> f64 {
    let p = alpha;
    let g = ln_gamma_alpha;
    let accurate = 1e-8;
    let overflow = 1e30;
    let mut gin: f64;
    let mut rn: f64;
    let mut term: f64;
    let mut pn = [0.0f64; 6];

    if x == 0.0 {
        return 0.0;
    }
    if x < 0.0 || p <= 0.0 {
        return -1.0;
    }

    let factor = (p * x.ln() - x - g).exp();
    if !(x > 1.0 && x >= p) {
        /* (1) series expansion */
        gin = 1.0;
        term = 1.0;
        rn = p;
        loop {
            /* l20 */
            rn += 1.0;
            term *= x / rn;
            gin += term;
            if !(term > accurate) {
                break;
            }
        }
        gin *= factor / p;
        return gin; /* l50 */
    }
    /* l30: (2) continued fraction */
    let mut a = 1.0 - p;
    let mut b = a + x + 1.0;
    term = 0.0;
    pn[0] = 1.0;
    pn[1] = x;
    pn[2] = x + 1.0;
    pn[3] = x * b;
    gin = pn[2] / pn[3];
    loop {
        /* l32 */
        a += 1.0;
        b += 2.0;
        term += 1.0;
        let an = a * term;
        for i in 0..2 {
            pn[i + 4] = b * pn[i + 2] - an * pn[i];
        }
        if pn[5] != 0.0 {
            rn = pn[4] / pn[5];
            let dif = (gin - rn).abs();
            if !(dif > accurate) && dif <= accurate * rn {
                /* l42 */
                gin = 1.0 - factor * gin;
                return gin; /* l50 */
            }
            /* l34 */
            gin = rn;
        }
        /* l35 */
        for i in 0..4 {
            pn[i] = pn[i + 2];
        }
        if pn[4].abs() < overflow {
            continue;
        }
        for i in 0..4 {
            pn[i] /= overflow;
        }
    }
}

pub fn p_gamma(x: f64, alpha: f64) -> f64 {
    /* scale = 1/alpha */
    incomplete_gamma(x * alpha, alpha, ln_gamma(alpha))
}

/* Algorithm 26.2.17 from Abromowitz and Stegun, Handbook of Mathematical Functions
   Absolute accuracy of only about 1e-7, which is enough for us */
pub fn pnorm(z: f64) -> f64 {
    let x = z;
    let b1 = 0.319381530;
    let b2 = -0.356563782;
    let b3 = 1.781477937;
    let b4 = -1.821255978;
    let b5 = 1.330274429;
    let p = 0.2316419;
    let c = 0.39894228;

    if x >= 0.0 {
        let t = 1.0 / (1.0 + p * x);
        return 1.0 - c * (-x * x / 2.0).exp() * t * (t * (t * (t * (t * b5 + b4) + b3) + b2) + b1);
    }
    /*else*/
    let t = 1.0 / (1.0 - p * x);
    c * (-x * x / 2.0).exp() * t * (t * (t * (t * (t * b5 + b4) + b3) + b2) + b1)
}

/* The random number generator is taken from D E Knuth (public domain),
   Seminumerical Algorithms, 3rd edition, Section 3.6, with the 9th-printing (2002)
   modifications and Brendan McKay's suggestion to accommodate users who forget to
   call ran_start(seed). C `long` is 64-bit here, so i64 throughout. */

const KK: usize = 100; /* the long lag */
const LL: usize = 37; /* the short lag */
const MM: i64 = 1i64 << 30; /* the modulus */
const QUALITY: usize = 1009; /* recommended quality level for high-res use */
const TT: i32 = 70; /* guaranteed separation between streams */

#[inline(always)]
fn mod_diff(x: i64, y: i64) -> i64 {
    (x.wrapping_sub(y)) & (MM - 1) /* subtraction mod MM */
}

#[inline(always)]
fn is_odd(x: i64) -> bool {
    (x & 1) != 0
}

/// Where C's `ran_arr_ptr` points: &ran_arr_dummy, &ran_arr_started (both hold -1)
/// or into ran_arr_buf.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RanPtr {
    Dummy,
    Started,
    Buf(usize),
}

struct RanState {
    ran_x: [i64; KK], /* the generator state */
    ran_arr_buf: [i64; QUALITY],
    ran_arr_ptr: RanPtr, /* the next random number, or -1 */
}

static RAN: Mutex<RanState> = Mutex::new(RanState {
    ran_x: [0; KK],
    ran_arr_buf: [0; QUALITY],
    ran_arr_ptr: RanPtr::Dummy,
});

/// put n new random numbers in aa (n must be at least KK)
fn ran_array(ran_x: &mut [i64; KK], aa: &mut [i64], n: usize) {
    let mut j = 0;
    while j < KK {
        aa[j] = ran_x[j];
        j += 1;
    }
    while j < n {
        aa[j] = mod_diff(aa[j - KK], aa[j - LL]);
        j += 1;
    }
    let mut i = 0;
    while i < LL {
        ran_x[i] = mod_diff(aa[j - KK], aa[j - LL]);
        i += 1;
        j += 1;
    }
    while i < KK {
        ran_x[i] = mod_diff(aa[j - KK], ran_x[i - LL]);
        i += 1;
        j += 1;
    }
}

fn ran_start_locked(st: &mut RanState, seed: i64) {
    let mut x = [0i64; KK + KK - 1]; /* the preparation buffer */
    let mut ss: i64 = seed.wrapping_add(2) & (MM - 2);
    for j in 0..KK {
        x[j] = ss; /* bootstrap the buffer */
        ss <<= 1;
        if ss >= MM {
            ss -= MM - 2; /* cyclic shift 29 bits */
        }
    }
    x[1] += 1; /* make x[1] (and only x[1]) odd */
    ss = seed & (MM - 1);
    let mut t = TT - 1;
    while t != 0 {
        let mut j = KK - 1;
        while j > 0 {
            /* "square" */
            x[j + j] = x[j];
            x[j + j - 1] = 0;
            j -= 1;
        }
        let mut j = KK + KK - 2;
        while j >= KK {
            x[j - (KK - LL)] = mod_diff(x[j - (KK - LL)], x[j]);
            x[j - KK] = mod_diff(x[j - KK], x[j]);
            j -= 1;
        }
        if is_odd(ss) {
            /* "multiply by z" */
            let mut j = KK;
            while j > 0 {
                x[j] = x[j - 1];
                j -= 1;
            }
            x[0] = x[KK]; /* shift the buffer cyclically */
            x[LL] = mod_diff(x[LL], x[KK]);
        }
        if ss != 0 {
            ss >>= 1;
        } else {
            t -= 1;
        }
    }
    let mut j = 0;
    while j < LL {
        st.ran_x[j + KK - LL] = x[j];
        j += 1;
    }
    while j < KK {
        st.ran_x[j - LL] = x[j];
        j += 1;
    }
    for _ in 0..10 {
        ran_array(&mut st.ran_x, &mut x, KK + KK - 1); /* warm things up */
    }
    st.ran_arr_ptr = RanPtr::Started;
}

fn ran_arr_cycle(st: &mut RanState) -> i64 {
    if st.ran_arr_ptr == RanPtr::Dummy {
        ran_start_locked(st, 314159); /* the user forgot to initialize */
    }
    let RanState { ran_x, ran_arr_buf, .. } = st;
    ran_array(ran_x, ran_arr_buf, QUALITY);
    st.ran_arr_buf[KK] = -1;
    st.ran_arr_ptr = RanPtr::Buf(1);
    st.ran_arr_buf[0]
}

/// `ran_arr_next()`: (*ran_arr_ptr>=0 ? *ran_arr_ptr++ : ran_arr_cycle())
fn ran_arr_next(st: &mut RanState) -> i64 {
    match st.ran_arr_ptr {
        RanPtr::Buf(i) if st.ran_arr_buf[i] >= 0 => {
            st.ran_arr_ptr = RanPtr::Buf(i + 1);
            st.ran_arr_buf[i]
        }
        /* ran_arr_dummy, ran_arr_started and the buf[KK] sentinel are all -1 */
        _ => ran_arr_cycle(st),
    }
}

/// Knuth ran_array generator; global state (thread-safe via a Mutex).
pub fn ran_start(seed: i64) {
    let mut st = RAN.lock().unwrap();
    ran_start_locked(&mut st, seed);
}

/// Random number in [0,1) exactly as upstream knuth_rand()
pub fn knuth_rand() -> f64 {
    let mut st = RAN.lock().unwrap();
    9.31322574615479e-10 * (ran_arr_next(&mut st) as f64) /* multiply by 2**-30 */
}

/* Numerical recipes code for eigen decomposition (actually taken from RAxML rev_functions.c).
   The C code uses 1-based macros a(i,j) = a[(j-1)*np + (i-1)], e(i) = e[i-1], d(i) = d[i-1]. */

/// Numerical-Recipes style tred2 on a row-major n x np matrix `a`
pub fn tred2(a: &mut [f64], n: i32, np: i32, d: &mut [f64], e: &mut [f64]) {
    let n = n as usize;
    let np = np as usize;
    macro_rules! a {
        ($i:expr, $j:expr) => { a[(($j) - 1) * np + (($i) - 1)] };
    }
    macro_rules! e {
        ($i:expr) => { e[($i) - 1] };
    }
    macro_rules! d {
        ($i:expr) => { d[($i) - 1] };
    }
    let mut f: f64;
    let mut g: f64;
    let mut h: f64;
    let mut hh: f64;
    let mut scale: f64;
    let mut i = n;
    while i > 1 {
        let l = i - 1;
        h = 0.0;
        scale = 0.0;
        if l > 1 {
            for k in 1..=l {
                scale += a!(i, k).abs();
            }
            if scale == 0.0 {
                e!(i) = a!(i, l);
            } else {
                for k in 1..=l {
                    a!(i, k) /= scale;
                    h += a!(i, k) * a!(i, k);
                }
                f = a!(i, l);
                g = -h.sqrt();
                if f < 0.0 {
                    g = -g;
                }
                e!(i) = scale * g;
                h -= f * g;
                a!(i, l) = f - g;
                f = 0.0;
                for j in 1..=l {
                    a!(j, i) = a!(i, j) / h;
                    g = 0.0;
                    for k in 1..=j {
                        g += a!(j, k) * a!(i, k);
                    }
                    for k in (j + 1)..=l {
                        g += a!(k, j) * a!(i, k);
                    }
                    e!(j) = g / h;
                    f += e!(j) * a!(i, j);
                }
                hh = f / (h + h);
                for j in 1..=l {
                    f = a!(i, j);
                    g = e!(j) - hh * f;
                    e!(j) = g;
                    for k in 1..=j {
                        a!(j, k) -= f * e!(k) + g * a!(i, k);
                    }
                }
            }
        } else {
            e!(i) = a!(i, l);
        }
        d!(i) = h;
        i -= 1;
    }
    d!(1) = 0.0;
    e!(1) = 0.0;
    for i in 1..=n {
        let l = i - 1;
        if d!(i) != 0.0 {
            for j in 1..=l {
                g = 0.0;
                for k in 1..=l {
                    g += a!(i, k) * a!(k, j);
                }
                for k in 1..=l {
                    a!(k, j) -= g * a!(k, i);
                }
            }
        }
        d!(i) = a!(i, i);
        a!(i, i) = 1.0;
        for j in 1..=l {
            a!(j, i) = 0.0;
            a!(i, j) = 0.0;
        }
    }
}

pub fn pythag(a: f64, b: f64) -> f64 {
    let absa = a.abs();
    let absb = b.abs();
    if absa > absb {
        absa * (1.0 + (absb / absa) * (absb / absa)).sqrt()
    } else if absb == 0.0 {
        0.0
    } else {
        absb * (1.0 + (absa / absb) * (absa / absb)).sqrt()
    }
}

/// z(i,j) = z[(j-1)*np + (i-1)] (1-based, as in the C macros)
pub fn tqli(d: &mut [f64], e: &mut [f64], n: i32, np: i32, z: &mut [f64]) {
    let n = n as usize;
    let np = np as usize;
    macro_rules! z {
        ($i:expr, $j:expr) => { z[(($j) - 1) * np + (($i) - 1)] };
    }
    macro_rules! e {
        ($i:expr) => { e[($i) - 1] };
    }
    macro_rules! d {
        ($i:expr) => { d[($i) - 1] };
    }
    let mut iter: i32;
    let mut b: f64;
    let mut c: f64;
    let mut dd: f64;
    let mut f: f64;
    let mut g: f64;
    let mut p: f64;
    let mut r: f64;
    let mut s: f64;

    for i in 2..=n {
        e!(i - 1) = e!(i);
    }
    e!(n) = 0.0;

    for l in 1..=n {
        iter = 0;
        'label_extra: loop {
            let mut m = l;
            while m < n {
                dd = d!(m).abs() + d!(m + 1).abs();
                if e!(m).abs() + dd == dd {
                    break;
                }
                m += 1;
            }

            if m != l {
                assert!(iter < 30);
                iter += 1;
                g = (d!(l + 1) - d!(l)) / (2.0 * e!(l));
                r = pythag(g, 1.0);
                g = d!(m) - d!(l) + e!(l) / (g + if g < 0.0 { -r } else { r });
                s = 1.0;
                c = 1.0;
                p = 0.0;

                // for (i = m-1; i>=l; i--) with l >= 1, so i never underflows below 0
                let mut i = m - 1;
                while i >= l {
                    f = s * e!(i);
                    b = c * e!(i);
                    r = pythag(f, g);

                    e!(i + 1) = r;
                    if r == 0.0 {
                        d!(i + 1) -= p;
                        e!(m) = 0.0;
                        continue 'label_extra;
                    }
                    s = f / r;
                    c = g / r;
                    g = d!(i + 1) - p;
                    r = (d!(i) - g) * s + 2.0 * c * b;
                    p = s * r;
                    d!(i + 1) = g + p;
                    g = c * r - b;
                    for k in 1..=n {
                        f = z!(k, i + 1);
                        z!(k, i + 1) = s * z!(k, i) + c * f;
                        z!(k, i) = c * z!(k, i) - s * f;
                    }
                    i -= 1;
                }
                d!(l) -= p;
                e!(l) = g;
                e!(m) = 0.0;
                continue 'label_extra;
            }
            break;
        }
    }
}

/// Test-only helpers shared by the agent-B modules (FNV-1a over f64 bit patterns,
/// identical to the hash in the instrumented C dumper scratch-b/dump.c).
#[cfg(test)]
pub(crate) mod testutil {
    pub struct Fnv(pub u64);
    impl Fnv {
        pub fn new() -> Self { Fnv(0xcbf29ce484222325) }
        pub fn add(&mut self, v: f64) {
            for b in v.to_bits().to_le_bytes() {
                self.0 ^= b as u64;
                self.0 = self.0.wrapping_mul(0x100000001b3);
            }
        }
    }
    pub fn assert_bits(got: &[f64], want: &[f64], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "{what}[{i}]: got {g:e} want {w:e}");
        }
    }
}

#[cfg(test)]
mod tests {
    //! Expected values dumped with "%.17g" (and FNV-1a bit hashes) by an instrumented
    //! copy of FastTree.c 2.1.8 built with gcc -O2 -DUSE_DOUBLE (scratch-b/dump.c).
    use super::testutil::{assert_bits, Fnv};
    use super::*;

    const RAND_NOSTART: [f64; 20] = [0.4770828587934377, 0.23660159576684248, 0.6215872857719662, 0.23374639358371507, 0.078590729273855728, 0.19452689960598954, 0.49442661087960027, 0.99126056674867913, 0.65089942514896426, 0.463947653770447, 0.81674252450466189, 0.98403036873787686, 0.79668316151946816, 0.92192316334694668, 0.2793831927701832, 0.23386861197650444, 0.27728220820426952, 0.65088469162583384, 0.84453048836439881, 0.93885300587862774];
    const RAND_NOSTART_NEXT300: u64 = 0x4F1118ED7B59C15A;
    const RAND_1253: [f64; 20] = [0.86127251200377974, 0.39159007649868743, 0.81834906339645419, 0.53249138966202758, 0.084481765516102356, 0.027273982763290416, 0.81995948217809234, 0.29332152195274841, 0.43236614577472227, 0.76248165126889977, 0.43450164049863832, 0.39644541963934915, 0.76808407809585366, 0.2836912414059044, 0.88896375428885266, 0.0091648446395993267, 0.0028973054140806211, 0.5289109265431764, 0.58398175705224298, 0.88919312786310956];
    const RAND_1253_NEXT300: u64 = 0x7480B4DADCC49EF3;
    const LNGAMMA: [f64; 8] = [2.9688792010330061, 0.57236494291391726, -1.9950147436831323e-11, 0.98709857788101296, 6.5605310498366345, 6.5792512119901509, 18.734347511936338, 359.1342053695754];
    const PGAMMA: [f64; 42] = [0.41846137524526045, 0.6626212599656881, 0.77553863545189639, 0.82755175958860239, 0.87941962676900887, 0.94140244578070686, 0.99432617593101369, 0.025227120630311593, 0.24817036595503869, 0.52049987776750795, 0.68268949210765573, 0.84270079272663079, 0.97465268106352876, 0.99999225578355211, 0.00099950016664493999, 0.09516258196571202, 0.39346934028747538, 0.6321205587775709, 0.86466471676068735, 0.99326205300078008, 0.99999999793884642, 2.7772988922428802e-08, 0.005748894861011356, 0.20972131912228817, 0.58095450883717681, 0.93040494607750035, 0.99991610775503736, 1.0, 2.7307942836973802e-27, 1.1142547833562939e-07, 0.031828057275731285, 0.54207028552776904, 0.99500458771156342, 0.99999999999874034, 1.0, 2.7805877168265425e-130, 2.1810592131592104e-32, 6.9533052322039015e-06, 0.51880831639996494, 0.99999998821549929, 1.0, 1.0];
    const INCGAMMA: [f64; 3] = [0.0, -1.0, 0.86411177459685573];
    const PNORM: [f64; 7] = [2.8710499921345495e-07, 0.022750061991359847, 0.30853753190221156, 0.50000000102792996, 0.61791135840008637, 0.95543456830878304, 0.99996831396544072];
    const ODM_A: (f64, f64, f64, i32, u64) = (0.63558393084740938, 0.79116441139246407, 1.5143119473992392, 13, 0x82C65A6796D466C4);
    const ODM_B: (f64, f64, f64, i32, u64) = (8.0, 0.0, 1.9999999999681817, 12, 0x13B22127011B6CEF);
    const ODM_C: (f64, f64, f64, i32, u64) = (0.00010053743704429536, 0.00010053743704429536, -0.0, 47, 0xD97230DE7C9BD19F);
    const ODM_D: (f64, f64, f64, i32, u64) = (0.63588979101293763, 0.79116433749978432, 1.5150287974263674, 10, 0xD144863E0EEC54CE);
    const BRENT_A: (f64, f64, f64, i32, u64) = (0.63589757499446564, 0.79116433746836545, 1.5150532905756964, 13, 0xFBCA4CE4F6369B06);

    /// Reset the generator to C's initial globals (ran_arr_ptr = &ran_arr_dummy).
    fn ran_reset() {
        let mut st = RAN.lock().unwrap();
        st.ran_x = [0; KK];
        st.ran_arr_buf = [0; QUALITY];
        st.ran_arr_ptr = RanPtr::Dummy;
    }

    #[test]
    fn knuth_rand_matches_upstream() {
        let _g = crate::opts::test_guard();
        ran_reset();
        let got: Vec<f64> = (0..20).map(|_| knuth_rand()).collect();
        assert_bits(&got, &RAND_NOSTART, "knuth_rand without ran_start");
        let mut h = Fnv::new();
        for _ in 0..300 { h.add(knuth_rand()); }
        assert_eq!(h.0, RAND_NOSTART_NEXT300, "next 300 without ran_start");
        ran_start(1253);
        let got: Vec<f64> = (0..20).map(|_| knuth_rand()).collect();
        assert_bits(&got, &RAND_1253, "knuth_rand after ran_start(1253)");
        let mut h = Fnv::new();
        for _ in 0..300 { h.add(knuth_rand()); }
        assert_eq!(h.0, RAND_1253_NEXT300, "next 300 after ran_start(1253)");
    }

    #[test]
    fn gamma_and_pnorm_match_upstream() {
        let _g = crate::opts::test_guard();
        let lg = [0.05, 0.5, 1.0, 3.3, 6.99, 7.0, 12.5, 100.0];
        let got: Vec<f64> = lg.iter().map(|&a| ln_gamma(a)).collect();
        assert_bits(&got, &LNGAMMA, "ln_gamma");
        let al = [0.1, 0.5, 1.0, 2.7, 10.0, 50.0];
        let xs = [0.001, 0.1, 0.5, 1.0, 2.0, 5.0, 20.0];
        let mut got = Vec::new();
        for &a in &al { for &x in &xs { got.push(p_gamma(x, a)); } }
        assert_bits(&got, &PGAMMA, "p_gamma");
        let got = [incomplete_gamma(0.0, 1.0, 0.0), incomplete_gamma(-1.0, 1.0, 0.0),
                   incomplete_gamma(3.5, 2.0, ln_gamma(2.0))];
        assert_bits(&got, &INCGAMMA, "incomplete_gamma");
        let pz = [-5.0, -2.0, -0.5, 0.0, 0.3, 1.7, 4.0];
        let got: Vec<f64> = pz.iter().map(|&z| pnorm(z)).collect();
        assert_bits(&got, &PNORM, "pnorm");
    }

    fn check_min(what: &str, want: (f64, f64, f64, i32, u64), run: &dyn Fn(&mut dyn FnMut(f64) -> f64, &mut f64, &mut f64) -> f64,
                 func: fn(f64) -> f64) {
        let mut n = 0;
        let mut h = Fnv::new();
        let mut f = |x: f64| { n += 1; h.add(x); func(x) };
        let (mut fx, mut f2x) = (0.0, 0.0);
        let x = run(&mut f, &mut fx, &mut f2x);
        assert_bits(&[x, fx, f2x], &[want.0, want.1, want.2], what);
        assert_eq!(n, want.3, "{what}: number of evaluations");
        assert_eq!(h.0, want.4, "{what}: hash of evaluated x sequence");
    }

    #[test]
    fn brent_onedimenmin_match_upstream() {
        let _g = crate::opts::test_guard();
        fn fa(x: f64) -> f64 { x.exp() - 2.5 * x + (1.0 + x).ln() }
        fn fb(x: f64) -> f64 { (x - 8.0) * (x - 8.0) }
        fn fc(x: f64) -> f64 { x }
        check_min("odm_a", ODM_A, &|f, fx, f2x| onedimenmin(1e-4, 0.1, 10.0, f, 0.001, 1e-6, fx, f2x), fa);
        check_min("odm_b", ODM_B, &|f, fx, f2x| onedimenmin(1e-4, 0.1, 10.0, f, 0.001, 1e-6, fx, f2x), fb);
        check_min("odm_c", ODM_C, &|f, fx, f2x| onedimenmin(1e-4, 1.0, 10.0, f, 0.001, 1e-6, fx, f2x), fc);
        check_min("odm_d", ODM_D, &|f, fx, f2x| onedimenmin(0.5, 0.5, 10.0, f, 0.0001, 1e-9, fx, f2x), fa);
        check_min("brent_a", BRENT_A, &|f, fx, f2x| {
            let (a, b, c) = (f(0.01), f(0.5), f(3.0));
            brent(0.01, 0.5, 3.0, f, 1e-5, 1e-10, fx, f2x, a, b, c)
        }, fa);
    }
}
