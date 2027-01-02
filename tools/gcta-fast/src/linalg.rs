/// Exact symmetric linear algebra in pure Rust + C11 SIMD kernels (f64):
/// - Parallel Householder tridiagonalization + contiguous Q accumulation + SIMD implicit QL (`syev_desc_par`)
/// - Deterministic thick-restart Lanczos with full reorthogonalization (`syev_top_k_desc`) for `--pca <k>`
/// - Complementary error function (`erfc_pos`) for 1-df chi-square p-values
use crate::simd::{
    axpy_f64, dot_f64_8lane, dot_f64_len, gemv_f64, givens_pair_f64, syr2_sym_rows_f64, SIMD_AUTO,
};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Minimal reusable spin-yield barrier for low-latency parallel phases (pure std).
pub(crate) struct SpinBarrier {
    n_threads: usize,
    count: AtomicUsize,
    gen: AtomicUsize,
}

impl SpinBarrier {
    pub(crate) fn new(n_threads: usize) -> Self {
        Self {
            n_threads,
            count: AtomicUsize::new(0),
            gen: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub(crate) fn wait(&self, local_gen: &mut usize) {
        let g = *local_gen;
        if self.count.fetch_add(1, Ordering::AcqRel) + 1 == self.n_threads {
            self.count.store(0, Ordering::Release);
            self.gen.store(g.wrapping_add(1), Ordering::Release);
        } else {
            let mut spins = 0u32;
            while self.gen.load(Ordering::Acquire) == g {
                spins = spins.wrapping_add(1);
                if spins < 256 {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
            }
        }
        *local_gen = g.wrapping_add(1);
    }
}

/// Wrapper preserving the v0.1.0 signature.
#[allow(dead_code)]
pub fn syev_desc(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    syev_desc_par(a_in, n, 1, SIMD_AUTO)
}

/// Exact symmetric eigendecomposition of an `n x n` dense row-major matrix `a_in`.
/// Returns `(eigenvalues, eigenvectors_col_major)` sorted in DESCENDING order:
/// - `eigenvalues[j]` is the j-th largest eigenvalue.
/// - `eigenvectors[j * n + i]` is component `i` of the j-th unit eigenvector (column-major).
pub fn syev_desc_par(
    a_in: &[f64],
    n: usize,
    n_threads: usize,
    simd_level: i32,
) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        return (vec![a_in[0]], vec![1.0]);
    }

    let n_pad = (n + 7) & !7;
    // Working symmetric matrix `z` stored full row-major with row stride `n_pad`
    let mut z = vec![0.0f64; n * n_pad];
    for i in 0..n {
        for j in 0..=i {
            let v = a_in[i * n + j];
            z[i * n_pad + j] = v;
            z[j * n_pad + i] = v;
        }
    }

    let mut d = vec![0.0f64; n];
    let mut e = vec![0.0f64; n];
    // Saved Householder vectors `u_store[i * n .. i * n + i]` and `h_store[i]` for Phase 2
    let mut h_store = vec![0.0f64; n];
    // Scratch buffers shared across tred2 iterations
    let mut u_buf = vec![0.0f64; n_pad];
    let mut p_buf = vec![0.0f64; n_pad];

    let threads = if n >= 128 { n_threads.max(1).min(n).min(if n <= 1024 { 8 } else { 16 }) } else { 1 };

    // Phase 1: Householder tridiagonalization (tred2) with contiguous SIMD symv + syr2
    if threads == 1 {
        for i in (1..n).rev() {
            let l = i - 1;
            let mut h = 0.0f64;
            let mut scale = 0.0f64;
            if l > 0 {
                let row_i = &z[i * n_pad..i * n_pad + l + 1];
                for k in 0..=l {
                    scale += row_i[k].abs();
                }
                if scale == 0.0 {
                    e[i] = z[i * n_pad + l];
                } else {
                    let u_slice = &mut u_buf[..l + 1];
                    for k in 0..=l {
                        let v = z[i * n_pad + k] / scale;
                        u_slice[k] = v;
                        h += v * v;
                    }
                    let f = u_slice[l];
                    let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                    e[i] = scale * g;
                    h -= f * g;
                    u_slice[l] = f - g;
                    // Save scaled Householder vector u into z[i, 0..=l] (never touched again by 0..=l updates)
                    z[i * n_pad..i * n_pad + l + 1].copy_from_slice(u_slice);
                    let len = l + 1;
                    let len_pad = (len + 7) & !7;
                    u_buf[len..len_pad].fill(0.0);

                    // p = (Z[0..=l, 0..=l] * u) / h
                    gemv_f64(&z, n_pad, &u_buf[..len_pad], len, len_pad, &mut p_buf[..len], simd_level);
                    let inv_h = 1.0 / h;
                    let mut f_acc = 0.0f64;
                    for j in 0..len {
                        let pj = p_buf[j] * inv_h;
                        p_buf[j] = pj;
                        f_acc += pj * u_buf[j];
                    }
                    let hh = 0.5 * f_acc * inv_h;
                    for j in 0..len {
                        p_buf[j] -= hh * u_buf[j];
                    }
                    // Symmetric rank-2 update on full 0..=l submatrix: Z -= u*p^T + p*u^T
                    syr2_sym_rows_f64(&mut z, n_pad, &u_buf, &p_buf, 0, len, len, simd_level);
                }
            } else {
                e[i] = z[i * n_pad + l];
            }
            d[i] = z[i * n_pad + i];
            h_store[i] = h;
        }
        d[0] = z[0];
        e[0] = 0.0;
    } else {
        let barrier = SpinBarrier::new(threads);
        let z_ptr = z.as_mut_ptr() as usize;
        let u_ptr = u_buf.as_mut_ptr() as usize;
        let p_ptr = p_buf.as_mut_ptr() as usize;
        let d_ptr = d.as_mut_ptr() as usize;
        let e_ptr = e.as_mut_ptr() as usize;
        let h_ptr = h_store.as_mut_ptr() as usize;
        let active_flag = AtomicBool::new(false);
        let len_atomic = AtomicUsize::new(0);
        let inv_h_bits = std::sync::atomic::AtomicU64::new(0);

        std::thread::scope(|sc| {
            for tid in 0..threads {
                let b_ref = &barrier;
                let a_ref = &active_flag;
                let l_ref = &len_atomic;
                let ih_ref = &inv_h_bits;
                sc.spawn(move || {
                    let mut local_gen = 0usize;
                    let zp = z_ptr as *mut f64;
                    let up = u_ptr as *mut f64;
                    let pp = p_ptr as *mut f64;
                    for i in (1..n).rev() {
                        let l = i - 1;
                        if tid == 0 {
                            let mut h = 0.0f64;
                            let mut scale = 0.0f64;
                            let mut active = false;
                            if l > 0 {
                                let row_i = unsafe { std::slice::from_raw_parts(zp.add(i * n_pad), l + 1) };
                                for k in 0..=l {
                                    scale += row_i[k].abs();
                                }
                                if scale == 0.0 {
                                    unsafe { * (e_ptr as *mut f64).add(i) = row_i[l]; }
                                } else {
                                    let u_slice = unsafe { std::slice::from_raw_parts_mut(up, l + 1) };
                                    for k in 0..=l {
                                        let v = row_i[k] / scale;
                                        u_slice[k] = v;
                                        h += v * v;
                                    }
                                    let f = u_slice[l];
                                    let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                                    unsafe { * (e_ptr as *mut f64).add(i) = scale * g; }
                                    h -= f * g;
                                    u_slice[l] = f - g;
                                    let row_i_mut = unsafe { std::slice::from_raw_parts_mut(zp.add(i * n_pad), l + 1) };
                                    row_i_mut.copy_from_slice(u_slice);
                                    let len = l + 1;
                                    let len_pad = (len + 7) & !7;
                                    unsafe {
                                        std::slice::from_raw_parts_mut(up.add(len), len_pad - len).fill(0.0);
                                    }
                                    l_ref.store(len, Ordering::Relaxed);
                                    ih_ref.store((1.0 / h).to_bits(), Ordering::Relaxed);
                                    active = true;
                                }
                            } else {
                                unsafe {
                                    *(e_ptr as *mut f64).add(i) = *zp.add(i * n_pad + l);
                                }
                            }
                            unsafe {
                                *(d_ptr as *mut f64).add(i) = *zp.add(i * n_pad + i);
                                *(h_ptr as *mut f64).add(i) = h;
                            }
                            a_ref.store(active, Ordering::Relaxed);
                        }
                        b_ref.wait(&mut local_gen);
                        if !a_ref.load(Ordering::Relaxed) {
                            continue;
                        }
                        let len = l_ref.load(Ordering::Relaxed);
                        let len_pad = (len + 7) & !7;
                        let chunk = (len + threads - 1) / threads;
                        let r0 = tid * chunk;
                        let r1 = (r0 + chunk).min(len);
                        if r0 < r1 {
                            let z_slice = unsafe {
                                std::slice::from_raw_parts(zp.add(r0 * n_pad), (r1 - r0) * n_pad)
                            };
                            let u_slice = unsafe { std::slice::from_raw_parts(up, len_pad) };
                            let p_slice = unsafe { std::slice::from_raw_parts_mut(pp.add(r0), r1 - r0) };
                            gemv_f64(z_slice, n_pad, u_slice, r1 - r0, len_pad, p_slice, simd_level);
                        }
                        b_ref.wait(&mut local_gen);
                        if tid == 0 {
                            let inv_h = f64::from_bits(ih_ref.load(Ordering::Relaxed));
                            let u_slice = unsafe { std::slice::from_raw_parts(up, len) };
                            let p_slice = unsafe { std::slice::from_raw_parts_mut(pp, len) };
                            let mut f_acc = 0.0f64;
                            for j in 0..len {
                                let pj = p_slice[j] * inv_h;
                                p_slice[j] = pj;
                                f_acc += pj * u_slice[j];
                            }
                            let hh = 0.5 * f_acc * inv_h;
                            for j in 0..len {
                                p_slice[j] -= hh * u_slice[j];
                            }
                        }
                        b_ref.wait(&mut local_gen);
                        if r0 < r1 {
                            let z_full = unsafe { std::slice::from_raw_parts_mut(zp, n * n_pad) };
                            let u_slice = unsafe { std::slice::from_raw_parts(up, len) };
                            let p_slice = unsafe { std::slice::from_raw_parts(pp, len) };
                            syr2_sym_rows_f64(z_full, n_pad, u_slice, p_slice, r0, r1, len, simd_level);
                        }
                        b_ref.wait(&mut local_gen);
                    }
                    if tid == 0 {
                        unsafe {
                            *(d_ptr as *mut f64) = *zp;
                            *(e_ptr as *mut f64) = 0.0;
                        }
                    }
                });
            }
        });
    }

    // Phase 2: Accumulate orthogonal matrix Q directly in column-major layout `q_t[col * n + row]`
    // Every column `j in 0..i` is contiguous and completely independent across threads!
    let mut q_t = vec![0.0f64; n * n];
    for i in 0..n {
        q_t[i * n + i] = 1.0;
    }

    if threads == 1 {
        let mut v_buf = vec![0.0f64; n];
        for i in 1..n {
            let h = h_store[i];
            if h != 0.0 {
                let u_row = &z[i * n_pad..i * n_pad + i];
                let inv_h = 1.0 / h;
                for k in 0..i {
                    v_buf[k] = u_row[k] * inv_h;
                }
                for j in 0..i {
                    let col = &mut q_t[j * n..j * n + i];
                    let g = dot_f64_len(u_row, col, simd_level);
                    axpy_f64(-g, &v_buf[..i], col, simd_level);
                }
            }
        }
    } else {
        let barrier = SpinBarrier::new(threads);
        let q_ptr = q_t.as_mut_ptr() as usize;
        let z_ref = &z;
        let h_ref = &h_store;
        let mut v_buf = vec![0.0f64; n];
        let v_ptr = v_buf.as_mut_ptr() as usize;
        std::thread::scope(|sc| {
            for tid in 0..threads {
                let b_ref = &barrier;
                sc.spawn(move || {
                    let mut local_gen = 0usize;
                    let qp = q_ptr as *mut f64;
                    let vp = v_ptr as *mut f64;
                    for i in 1..n {
                        let h = h_ref[i];
                        if h == 0.0 {
                            continue;
                        }
                        if tid == 0 {
                            let u_row = &z_ref[i * n_pad..i * n_pad + i];
                            let v_slice = unsafe { std::slice::from_raw_parts_mut(vp, i) };
                            let inv_h = 1.0 / h;
                            for k in 0..i {
                                v_slice[k] = u_row[k] * inv_h;
                            }
                        }
                        b_ref.wait(&mut local_gen);
                        let u_row = &z_ref[i * n_pad..i * n_pad + i];
                        let v_slice = unsafe { std::slice::from_raw_parts(vp, i) };
                        let chunk = (i + threads - 1) / threads;
                        let j0 = tid * chunk;
                        let j1 = (j0 + chunk).min(i);
                        for j in j0..j1 {
                            let col = unsafe { std::slice::from_raw_parts_mut(qp.add(j * n), i) };
                            let g = dot_f64_len(u_row, col, simd_level);
                            axpy_f64(-g, v_slice, col, simd_level);
                        }
                        b_ref.wait(&mut local_gen);
                    }
                });
            }
        });
    }

    // Shift e[1..n] down to e[0..n-1]
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;

    // Phase 3: Implicit QL iteration (tql2) with batched cache-blocked & parallel SIMD Givens rotations on `q_t`
    tql2_inplace(&mut d, &mut e, &mut q_t, n, threads, simd_level);

    // Phase 4: Sort eigenvalues descending and gather contiguous eigenvector columns
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| d[b].partial_cmp(&d[a]).unwrap_or(std::cmp::Ordering::Equal));

    let mut evals = Vec::with_capacity(n);
    let mut evecs = vec![0.0f64; n * n];
    for (col_out, &col_in) in order.iter().enumerate() {
        evals.push(d[col_in]);
        evecs[col_out * n..(col_out + 1) * n]
            .copy_from_slice(&q_t[col_in * n..(col_in + 1) * n]);
    }

    (evals, evecs)
}

#[derive(Clone, Copy)]
struct GivensRot {
    i: u32,
    c: f64,
    s: f64,
}

/// Apply a batch of Givens rotations to rows `k0..k1` of every rotated column pair in `q_t`.
/// Because `givens_pair_f64` operates strictly elementwise across `k` (with `k0 % 8 == 0`),
/// partitioning and cache-blocking along `k` is 100% bit-exact with full-row application.
#[inline]
fn apply_givens_batch_rows(
    q_ptr: *mut f64,
    n: usize,
    k0: usize,
    k1: usize,
    rots: &[GivensRot],
    simd_level: i32,
) {
    const KB: usize = 256;
    let mut b0 = k0;
    while b0 < k1 {
        let b1 = (b0 + KB).min(k1);
        let len = b1 - b0;
        for rot in rots {
            let i = rot.i as usize;
            unsafe {
                let r0 = std::slice::from_raw_parts_mut(q_ptr.add(i * n + b0), len);
                let r1 = std::slice::from_raw_parts_mut(q_ptr.add((i + 1) * n + b0), len);
                givens_pair_f64(r0, r1, rot.c, rot.s, simd_level);
            }
        }
        b0 = b1;
    }
}

/// Implicit QL shift tridiagonal eigensolver with batched cache-blocked & parallel SIMD Givens updates.
/// `q_t` is column-major (`n` columns of length `n`), updated in-place.
fn tql2_inplace(
    d: &mut [f64],
    e: &mut [f64],
    q_t: &mut [f64],
    n: usize,
    n_threads: usize,
    simd_level: i32,
) {
    const ROT_BATCH: usize = 65536;
    let threads = if n >= 64 {
        n_threads.max(1).min((n + 7) / 8)
    } else {
        1
    };

    if threads <= 1 {
        let mut rots: Vec<GivensRot> = Vec::with_capacity(if n >= 64 { ROT_BATCH } else { 0 });
        let q_ptr = q_t.as_mut_ptr();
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
                    let f = s * e[i];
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

                    if n < 64 {
                        let (lo, hi) = q_t.split_at_mut((i + 1) * n);
                        let r0 = &mut lo[i * n..(i + 1) * n];
                        let r1 = &mut hi[..n];
                        givens_pair_f64(r0, r1, c, s, simd_level);
                    } else {
                        rots.push(GivensRot { i: i as u32, c, s });
                        if rots.len() == ROT_BATCH {
                            apply_givens_batch_rows(q_ptr, n, 0, n, &rots, simd_level);
                            rots.clear();
                        }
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
        if !rots.is_empty() {
            apply_givens_batch_rows(q_ptr, n, 0, n, &rots, simd_level);
        }
        return;
    }

    // Parallel batched Givens application: thread 0 drives scalar bulge-chasing into a
    // bounded `ROT_BATCH` buffer; all threads apply the exact rotation sequence to disjoint
    // 8-aligned row slices `k0..k1` of `q_t`.
    let mut rots = vec![
        GivensRot {
            i: 0,
            c: 1.0,
            s: 0.0,
        };
        ROT_BATCH
    ];
    let rot_len = AtomicUsize::new(0);
    let done = AtomicBool::new(false);
    let barrier = SpinBarrier::new(threads);

    let q_ptr = q_t.as_mut_ptr() as usize;
    let d_ptr = d.as_mut_ptr() as usize;
    let e_ptr = e.as_mut_ptr() as usize;
    let r_ptr = rots.as_mut_ptr() as usize;
    let n_blocks = (n + 7) / 8;

    std::thread::scope(|sc| {
        for tid in 0..threads {
            let b_ref = &barrier;
            let len_ref = &rot_len;
            let done_ref = &done;
            sc.spawn(move || {
                let mut local_gen = 0usize;
                let qp = q_ptr as *mut f64;
                let rp = r_ptr as *mut GivensRot;
                let blk0 = tid * n_blocks / threads;
                let blk1 = (tid + 1) * n_blocks / threads;
                let k0 = (blk0 * 8).min(n);
                let k1 = (blk1 * 8).min(n);

                if tid == 0 {
                    let d_s = unsafe { std::slice::from_raw_parts_mut(d_ptr as *mut f64, n) };
                    let e_s = unsafe { std::slice::from_raw_parts_mut(e_ptr as *mut f64, n) };
                    let r_s = unsafe { std::slice::from_raw_parts_mut(rp, ROT_BATCH) };
                    let mut cur_len = 0usize;

                    for l in 0..n {
                        let mut iter = 0usize;
                        loop {
                            let mut m = l;
                            while m < n - 1 {
                                let dd = d_s[m].abs() + d_s[m + 1].abs();
                                if e_s[m].abs() <= dd * f64::EPSILON || (e_s[m].abs() + dd == dd) {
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
                            let mut g = (d_s[l + 1] - d_s[l]) / (2.0 * e_s[l]);
                            let mut r = g.hypot(1.0);
                            g = d_s[m] - d_s[l] + e_s[l] / (g + r.copysign(g));
                            let mut s = 1.0f64;
                            let mut c = 1.0f64;
                            let mut p = 0.0f64;
                            let mut underflow = false;
                            for i in (l..m).rev() {
                                let f = s * e_s[i];
                                let b = c * e_s[i];
                                r = f.hypot(g);
                                e_s[i + 1] = r;
                                if r == 0.0 {
                                    d_s[i + 1] -= p;
                                    e_s[m] = 0.0;
                                    underflow = true;
                                    break;
                                }
                                s = f / r;
                                c = g / r;
                                g = d_s[i + 1] - p;
                                r = (d_s[i] - g) * s + 2.0 * c * b;
                                p = s * r;
                                d_s[i + 1] = g + p;
                                g = c * r - b;

                                r_s[cur_len] = GivensRot { i: i as u32, c, s };
                                cur_len += 1;
                                if cur_len == ROT_BATCH {
                                    len_ref.store(cur_len, Ordering::Release);
                                    b_ref.wait(&mut local_gen);
                                    if k0 < k1 {
                                        apply_givens_batch_rows(
                                            qp,
                                            n,
                                            k0,
                                            k1,
                                            &r_s[..cur_len],
                                            simd_level,
                                        );
                                    }
                                    b_ref.wait(&mut local_gen);
                                    cur_len = 0;
                                }
                            }
                            if r == 0.0 && underflow {
                                continue;
                            }
                            d_s[l] -= p;
                            e_s[l] = g;
                            e_s[m] = 0.0;
                        }
                    }

                    len_ref.store(cur_len, Ordering::Release);
                    done_ref.store(true, Ordering::Release);
                    b_ref.wait(&mut local_gen);
                    if cur_len > 0 && k0 < k1 {
                        apply_givens_batch_rows(qp, n, k0, k1, &r_s[..cur_len], simd_level);
                    }
                    b_ref.wait(&mut local_gen);
                } else {
                    loop {
                        b_ref.wait(&mut local_gen);
                        let cur_len = len_ref.load(Ordering::Acquire);
                        let is_done = done_ref.load(Ordering::Acquire);
                        if cur_len > 0 && k0 < k1 {
                            let r_s = unsafe { std::slice::from_raw_parts(rp, cur_len) };
                            apply_givens_batch_rows(qp, n, k0, k1, r_s, simd_level);
                        }
                        b_ref.wait(&mut local_gen);
                        if is_done {
                            break;
                        }
                    }
                }
            });
        }
    });
}

/// Row-partitioned exact matvec `y = A * x` (bit-exact across any thread count).
fn matvec_par(a: &[f64], n: usize, n_pad: usize, x: &[f64], y: &mut [f64], n_threads: usize, simd_level: i32) {
    let threads = if n >= 128 { n_threads.max(1).min(n).min(if n <= 1024 { 8 } else { 16 }) } else { 1 };
    if threads == 1 {
        gemv_f64(a, n_pad, x, n, n_pad, y, simd_level);
    } else {
        let chunk = (n + threads - 1) / threads;
        let y_ptr = y.as_mut_ptr() as usize;
        std::thread::scope(|sc| {
            for t in 0..threads {
                let r0 = t * chunk;
                if r0 >= n {
                    break;
                }
                let r1 = (r0 + chunk).min(n);
                let rows = r1 - r0;
                sc.spawn(move || {
                    let dst = unsafe { std::slice::from_raw_parts_mut((y_ptr as *mut f64).add(r0), rows) };
                    gemv_f64(&a[r0 * n_pad..r1 * n_pad], n_pad, x, rows, n_pad, dst, simd_level);
                });
            }
        });
    }
}

/// Deterministic thick-restart Lanczos with double classical Gram-Schmidt full reorthogonalization.
/// Returns top `k` `(eigenvalues, eigenvectors_col_major)` sorted DESCENDING.
/// Falls back to exact `syev_desc_par` when `n <= 128` or `k * 3 >= n`.
pub fn syev_top_k_desc(
    a_in: &[f64],
    n: usize,
    k_req: usize,
    n_threads: usize,
    simd_level: i32,
) -> (Vec<f64>, Vec<f64>) {
    if n == 0 || k_req == 0 {
        return (Vec::new(), Vec::new());
    }
    let k = k_req.min(n);
    if n <= 128 || k * 3 >= n {
        let (mut ev, mut ec) = syev_desc_par(a_in, n, n_threads, simd_level);
        ev.truncate(k);
        ec.truncate(k * n);
        return (ev, ec);
    }

    let n_pad = (n + 7) & !7;
    // Pad rows of A to multiple of 8 for exact 8-lane dot products
    let mut a_pad = vec![0.0f64; n * n_pad];
    for i in 0..n {
        let dst = &mut a_pad[i * n_pad..i * n_pad + n];
        let src = &a_in[i * n..(i + 1) * n];
        dst.copy_from_slice(src);
    }

    // Krylov subspace size m: large enough that top k converge in 1-2 restarts
    let m = n.min((2 * k + 48).max(96));
    let p_keep = (k + 16).min(m / 2);

    // Orthonormal basis V: m+1 rows of stride n_pad
    let mut v = vec![0.0f64; (m + 1) * n_pad];
    let mut w = vec![0.0f64; n_pad];
    let mut ritz_basis = vec![0.0f64; p_keep * n_pad];

    // Deterministic starting vector (non-orthogonal to leading eigenspace)
    {
        let v0 = &mut v[..n_pad];
        for i in 0..n {
            let x = (i + 1) as f64;
            v0[i] = (x * 1.234567890123).sin() + 0.5;
        }
        v0[n..n_pad].fill(0.0);
        let nrm = dot_f64_8lane(v0, v0, simd_level).sqrt();
        for i in 0..n {
            v0[i] /= nrm;
        }
    }

    // Arrowhead / symmetric Krylov matrix H (m x m row-major)
    let mut h_mat = vec![0.0f64; m * m];
    let mut j_start = 0usize;
    let mv_threads = if n >= 2048 { n_threads.max(1).min(8) } else { 1 };
    let max_restarts = 25usize;

    for restart in 0..max_restarts {
        // Build Krylov steps from j_start .. m
        for j in j_start..m {
            let vj = &v[j * n_pad..(j + 1) * n_pad];
            matvec_par(&a_pad, n, n_pad, vj, &mut w[..n], mv_threads, simd_level);
            w[n..n_pad].fill(0.0);

            // Double classical Gram-Schmidt full reorthogonalization against v[0..=j]
            // Assign exact projection coefficients on pass 0 (overwrite any prior beta) and accumulate correction on pass 1.
            for pass in 0..2 {
                for r in 0..=j {
                    let vr = &v[r * n_pad..(r + 1) * n_pad];
                    let h = dot_f64_8lane(vr, &w, simd_level);
                    axpy_f64(-h, vr, &mut w, simd_level);
                    if pass == 0 {
                        h_mat[r * m + j] = h;
                        h_mat[j * m + r] = h;
                    } else {
                        h_mat[r * m + j] += h;
                        h_mat[j * m + r] = h_mat[r * m + j];
                    }
                }
            }
            w[n..n_pad].fill(0.0);
            let beta = dot_f64_8lane(&w, &w, simd_level).sqrt();

            if beta > 1e-13 {
                let next = &mut v[(j + 1) * n_pad..(j + 2) * n_pad];
                let inv_b = 1.0 / beta;
                for i in 0..n {
                    next[i] = w[i] * inv_b;
                }
                next[n..n_pad].fill(0.0);
                if j + 1 < m {
                    h_mat[(j + 1) * m + j] = beta;
                    h_mat[j * m + (j + 1)] = beta;
                }
            } else {
                // Lucky breakdown: fill a deterministic unit vector orthogonal to v[0..=j]
                let (v_prev, v_rest) = v.split_at_mut((j + 1) * n_pad);
                let next = &mut v_rest[..n_pad];
                for i in 0..n {
                    let x = ((j + 1) * 1009 + i + 1 + restart * 9973) as f64;
                    next[i] = (x * 0.7548776662).cos() + 0.12345;
                }
                next[n..n_pad].fill(0.0);
                for _ in 0..2 {
                    for r in 0..=j {
                        let vr = &v_prev[r * n_pad..(r + 1) * n_pad];
                        let h = dot_f64_8lane(vr, next, simd_level);
                        axpy_f64(-h, vr, next, simd_level);
                    }
                }
                next[n..n_pad].fill(0.0);
                let nrm = dot_f64_8lane(next, next, simd_level).sqrt();
                if nrm > 1e-14 {
                    let inv_n = 1.0 / nrm;
                    for i in 0..n {
                        next[i] *= inv_n;
                    }
                }
            }
        }

        // Solve the small m x m projected symmetric eigenproblem
        let (evals_m, y_col) = syev_desc_par(&h_mat, m, 1, simd_level);

        // Compute residual norm beta_m = ||A v_{m-1} - sum H_{r,m-1} v_r||
        // Note: v[m] was normalized from w with length beta_m, so compute exact residuals for top k:
        let scale = evals_m[0].abs().max(1.0);
        let tol = 1e-11 * scale;

        let mut max_res = 0.0f64;
        for r in 0..k {
            // Reconstruct Ritz vector u_r = V[0..m] * y_col[r] into ritz_basis[r]
            let yr = &y_col[r * m..(r + 1) * m];
            let ur = &mut ritz_basis[r * n_pad..(r + 1) * n_pad];
            ur.fill(0.0);
            for j in 0..m {
                let coeff = yr[j];
                if coeff != 0.0 {
                    axpy_f64(coeff, &v[j * n_pad..(j + 1) * n_pad], ur, simd_level);
                }
            }
            ur[n..n_pad].fill(0.0);
            matvec_par(&a_pad, n, n_pad, ur, &mut w[..n], mv_threads, simd_level);
            let lam = evals_m[r];
            let mut r2 = 0.0f64;
            for i in 0..n {
                let diff = w[i] - lam * ur[i];
                r2 += diff * diff;
            }
            let res = r2.sqrt();
            if res > max_res {
                max_res = res;
            }
        }

        if max_res <= tol || restart + 1 == max_restarts {
            let mut evals = evals_m;
            evals.truncate(k);
            let mut evecs = vec![0.0f64; k * n];
            for r in 0..k {
                let ur = &ritz_basis[r * n_pad..r * n_pad + n];
                let nrm = dot_f64_len(ur, ur, simd_level).sqrt().max(1e-30);
                let dst = &mut evecs[r * n..(r + 1) * n];
                for i in 0..n {
                    dst[i] = ur[i] / nrm;
                }
            }
            return (evals, evecs);
        }

        // Thick restart: keep top `p_keep` Ritz vectors in v[0..p_keep], keep residual direction in v[p_keep]
        for r in k..p_keep {
            let yr = &y_col[r * m..(r + 1) * m];
            let ur = &mut ritz_basis[r * n_pad..(r + 1) * n_pad];
            ur.fill(0.0);
            for j in 0..m {
                let coeff = yr[j];
                if coeff != 0.0 {
                    axpy_f64(coeff, &v[j * n_pad..(j + 1) * n_pad], ur, simd_level);
                }
            }
            ur[n..n_pad].fill(0.0);
        }
        // Re-orthonormalize retained Ritz vectors and set H[0..p_keep, 0..p_keep] = diag(evals)
        h_mat.fill(0.0);
        for r in 0..p_keep {
            let dst = &mut v[r * n_pad..(r + 1) * n_pad];
            dst.copy_from_slice(&ritz_basis[r * n_pad..(r + 1) * n_pad]);
            let nrm = dot_f64_8lane(dst, dst, simd_level).sqrt().max(1e-30);
            for i in 0..n {
                dst[i] /= nrm;
            }
            h_mat[r * m + r] = evals_m[r];
        }
        // Orthogonalize v[m] against v[0..p_keep] and place in v[p_keep]
        {
            let tail_src = &v[m * n_pad..(m + 1) * n_pad];
            w.copy_from_slice(tail_src);
            for _ in 0..2 {
                for r in 0..p_keep {
                    let vr = &v[r * n_pad..(r + 1) * n_pad];
                    let h = dot_f64_8lane(vr, &w, simd_level);
                    axpy_f64(-h, vr, &mut w, simd_level);
                }
            }
            w[n..n_pad].fill(0.0);
            let nrm = dot_f64_8lane(&w, &w, simd_level).sqrt();
            let dst = &mut v[p_keep * n_pad..(p_keep + 1) * n_pad];
            if nrm > 1e-13 {
                let inv_n = 1.0 / nrm;
                for i in 0..n {
                    dst[i] = w[i] * inv_n;
                }
                dst[n..n_pad].fill(0.0);
            } else {
                for i in 0..n {
                    let x = ((p_keep + 1) * 1009 + i + 1 + restart * 9973) as f64;
                    dst[i] = (x * 0.7548776662).cos() + 0.12345;
                }
                dst[n..n_pad].fill(0.0);
            }
            // h_mat[r, p_keep] will be populated by the first CGS step at j = p_keep
        }
        j_start = p_keep;
    }

    // Should be unreachable due to restart + 1 == max_restarts return above
    let (mut ev, mut ec) = syev_desc_par(a_in, n, n_threads, simd_level);
    ev.truncate(k);
    ec.truncate(k * n);
    (ev, ec)
}

/// Complementary error function erfc(x) for x >= 0.
/// Uses convergent Taylor series for small x and Laplace continued fraction (Lentz) for large x.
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
