/// Exact symmetric linear algebra in pure Rust (f64):
/// - Householder tridiagonalization + implicit QL shift eigendecomposition
/// - Complementary error function (erfc) for 1-df chi-square p-values

/// Symmetric eigendecomposition of an `n x n` dense row-major matrix `a`.
/// Only the lower/full symmetric entries are read; returns `(eigenvalues, eigenvectors_col_major)`
/// sorted in DESCENDING order of eigenvalue:
/// - `eigenvalues[j]` is the j-th largest eigenvalue.
/// - `eigenvectors[j * n + i]` is component `i` of the j-th unit eigenvector (column-major).
pub fn syev_desc(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        return (vec![a_in[0]], vec![1.0]);
    }

    // Working copy stored row-major `z[i * n + j]` (becomes eigenvectors in columns)
    let mut z = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let v = a_in[i * n + j];
            z[i * n + j] = v;
            z[j * n + i] = v;
        }
    }

    let mut d = vec![0.0f64; n];
    let mut e = vec![0.0f64; n];

    // Householder reduction to symmetric tridiagonal form (tred2)
    for i in (1..n).rev() {
        let l = i - 1;
        let mut h = 0.0f64;
        let mut scale = 0.0f64;
        if l > 0 {
            for k in 0..=l {
                scale += z[i * n + k].abs();
            }
            if scale == 0.0 {
                e[i] = z[i * n + l];
            } else {
                for k in 0..=l {
                    z[i * n + k] /= scale;
                    h += z[i * n + k] * z[i * n + k];
                }
                let f = z[i * n + l];
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                e[i] = scale * g;
                h -= f * g;
                z[i * n + l] = f - g;
                let mut f_acc = 0.0f64;
                for j in 0..=l {
                    z[j * n + i] = z[i * n + j] / h;
                    let mut g_acc = 0.0f64;
                    for k in 0..=j {
                        g_acc += z[j * n + k] * z[i * n + k];
                    }
                    for k in (j + 1)..=l {
                        g_acc += z[k * n + j] * z[i * n + k];
                    }
                    e[j] = g_acc / h;
                    f_acc += e[j] * z[i * n + j];
                }
                let hh = f_acc / (h + h);
                for j in 0..=l {
                    let f = z[i * n + j];
                    let g = e[j] - hh * f;
                    e[j] = g;
                    for k in 0..=j {
                        z[j * n + k] -= f * e[k] + g * z[i * n + k];
                    }
                }
            }
        } else {
            e[i] = z[i * n + l];
        }
        d[i] = h;
    }

    d[0] = 0.0;
    e[0] = 0.0;

    // Accumulate orthogonal transformations Q
    for i in 0..n {
        if d[i] != 0.0 {
            for j in 0..i {
                let mut g = 0.0f64;
                for k in 0..i {
                    g += z[i * n + k] * z[k * n + j];
                }
                for k in 0..i {
                    z[k * n + j] -= g * z[k * n + i];
                }
            }
        }
        d[i] = z[i * n + i];
        z[i * n + i] = 1.0;
        for j in 0..i {
            z[j * n + i] = 0.0;
            z[i * n + j] = 0.0;
        }
    }

    // Shift e[1..n] down to e[0..n-1]
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;

    // Implicit QL iteration (tql2)
    for l in 0..n {
        let mut iter = 0usize;
        loop {
            let mut m = l;
            while m < n - 1 {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= dd * f64::EPSILON || (e[m].abs() + dd == dd) {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 200 {
                break;
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + r.copysign(g));
            let mut s = 1.0f64;
            let mut c = 1.0f64;
            let mut p = 0.0f64;
            let mut underflow = false;
            for i in (l..m).rev() {
                let mut f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    underflow = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                for k in 0..n {
                    let t = z[k * n + i + 1];
                    f = z[k * n + i];
                    z[k * n + i + 1] = s * f + c * t;
                    z[k * n + i] = c * f - s * t;
                }
            }
            if r == 0.0 && underflow {
                continue;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }

    // Sort eigenvalues descending and transpose eigenvectors to column-major
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| d[b].partial_cmp(&d[a]).unwrap_or(std::cmp::Ordering::Equal));

    let mut evals = Vec::with_capacity(n);
    let mut evecs = vec![0.0f64; n * n];
    for (col_out, &col_in) in order.iter().enumerate() {
        evals.push(d[col_in]);
        let dst = &mut evecs[col_out * n..(col_out + 1) * n];
        for row in 0..n {
            dst[row] = z[row * n + col_in];
        }
    }

    (evals, evecs)
}

/// Complementary error function erfc(x) for x >= 0 (Abramowitz & Stegun / rational approx, ~1e-15 accuracy via Halley/Cody-like).
/// Uses standard Sun fdlibm / Cephes-style continued fraction for large x and Taylor series for small x.
pub fn erfc_pos(x: f64) -> f64 {
    if !x.is_finite() {
        return if x > 0.0 { 0.0 } else { 1.0 };
    }
    if x <= 0.0 {
        return 1.0;
    }
    if x > 27.0 {
        return 0.0;
    }
    // For x < 2.2: compute 1 - erf(x) using convergent Taylor series of erf(x)
    if x < 2.2 {
        let x2 = x * x;
        let mut term = x;
        let mut sum = term;
        for k in 1..200 {
            term *= -x2 / (k as f64);
            let contrib = term / (2 * k + 1) as f64;
            sum += contrib;
            if contrib.abs() <= sum.abs() * 1e-16 {
                break;
            }
        }
        let erf_x = (2.0 / std::f64::consts::PI.sqrt()) * sum;
        return (1.0 - erf_x).max(0.0);
    }
    // For x >= 2.2: Laplace continued fraction for erfc(x):
    // erfc(x) = exp(-x^2)/sqrt(pi) * 1/(x + (1/2)/(x + (2/2)/(x + (3/2)/...)))
    // Evaluated via modified Lentz's algorithm.
    let tiny = 1e-300f64;
    let mut f = x;
    let mut c = f;
    let mut d = 0.0f64;
    for k in 1..200 {
        let a = 0.5 * (k as f64);
        let b = x;
        d = b + a * d;
        if d.abs() < tiny {
            d = tiny;
        }
        c = b + a / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() < 1e-15 {
            break;
        }
    }
    let scale = (-x * x).exp() / std::f64::consts::PI.sqrt();
    (scale / f).clamp(0.0, 1.0)
}

/// Two-sided normal / 1-df chi-square p-value: P(chi2_1 >= chi2) = erfc(sqrt(chi2 / 2)).
#[inline]
pub fn pval_chi2_1df(chi2: f64) -> f64 {
    if !chi2.is_finite() || chi2 < 0.0 {
        return f64::NAN;
    }
    erfc_pos((chi2 * 0.5).sqrt())
}
