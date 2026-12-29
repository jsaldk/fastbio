//! Exact Kabsch 3D superposition, fast Zhang-Skolnick TM-score (alntmscore / qtmscore / ttmscore),
//! RMSD, precomputed-neighbor C-alpha LDDT, and iterative TM-align (--alignment-type 1).

use crate::util::{detect_isa, Isa};

extern "C" {
    fn fs_tm_score_sub_avx2(
        n: i32,
        px: *const f64,
        py: *const f64,
        pz: *const f64,
        qx: *const f64,
        qy: *const f64,
        qz: *const f64,
        rot: *const f64,
        trans: *const f64,
        inv_d02: f64,
        cut2: f64,
        need_ss: i32,
        out_ss: *mut f64,
        sub_px: *mut f64,
        sub_py: *mut f64,
        sub_pz: *mut f64,
        sub_qx: *mut f64,
        sub_qy: *mut f64,
        sub_qz: *mut f64,
        out_sub_n: *mut i32,
    ) -> f64;

    fn fs_tm_score_only_avx2(
        n: i32,
        px: *const f64,
        py: *const f64,
        pz: *const f64,
        qx: *const f64,
        qy: *const f64,
        qz: *const f64,
        rot: *const f64,
        trans: *const f64,
        inv_d02: f64,
    ) -> f64;

    fn fs_tm_score_qt_avx2(
        n: i32,
        px: *const f64,
        py: *const f64,
        pz: *const f64,
        qx: *const f64,
        qy: *const f64,
        qz: *const f64,
        rot: *const f64,
        trans: *const f64,
        inv_d0_q2: f64,
        inv_d0_t2: f64,
        need_q: i32,
        need_t: i32,
        out_qsum: *mut f64,
        out_tsum: *mut f64,
    );

    fn fs_tm_score_sub_avx512(
        n: i32,
        px: *const f64,
        py: *const f64,
        pz: *const f64,
        qx: *const f64,
        qy: *const f64,
        qz: *const f64,
        rot: *const f64,
        trans: *const f64,
        inv_d02: f64,
        cut2: f64,
        need_ss: i32,
        out_ss: *mut f64,
        sub_px: *mut f64,
        sub_py: *mut f64,
        sub_pz: *mut f64,
        sub_qx: *mut f64,
        sub_qy: *mut f64,
        sub_qz: *mut f64,
        out_sub_n: *mut i32,
    ) -> f64;

    fn fs_tm_score_only_avx512(
        n: i32,
        px: *const f64,
        py: *const f64,
        pz: *const f64,
        qx: *const f64,
        qy: *const f64,
        qz: *const f64,
        rot: *const f64,
        trans: *const f64,
        inv_d02: f64,
    ) -> f64;

    fn fs_tm_score_qt_avx512(
        n: i32,
        px: *const f64,
        py: *const f64,
        pz: *const f64,
        qx: *const f64,
        qy: *const f64,
        qz: *const f64,
        rot: *const f64,
        trans: *const f64,
        inv_d0_q2: f64,
        inv_d0_t2: f64,
        need_q: i32,
        need_t: i32,
        out_qsum: *mut f64,
        out_tsum: *mut f64,
    );
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TmMetrics {
    pub alntmscore: f32,
    pub qtmscore: f32,
    pub ttmscore: f32,
    pub rmsd: f32,
    pub rot: [[f64; 3]; 3],
    pub trans: [f64; 3],
}

/// Controls which TM-score outputs are needed and whether exact monotonic early-accept applies.
#[derive(Clone, Copy, Debug)]
pub struct TmEvalOpts {
    pub need_rmsd: bool,
    pub need_qtm: bool,
    pub need_ttm: bool,
    pub early_accept_alntm: f32,
}

impl TmEvalOpts {
    pub const fn all() -> TmEvalOpts {
        TmEvalOpts {
            need_rmsd: true,
            need_qtm: true,
            need_ttm: true,
            early_accept_alntm: 0.0,
        }
    }
}

/// Reusable SoA workspace for zero-allocation TM-score and LDDT evaluation.
pub struct StructMetricWs {
    isa: Isa,
    px: Vec<f64>,
    py: Vec<f64>,
    pz: Vec<f64>,
    qx: Vec<f64>,
    qy: Vec<f64>,
    qz: Vec<f64>,
    sub_px: Vec<f64>,
    sub_py: Vec<f64>,
    sub_pz: Vec<f64>,
    sub_qx: Vec<f64>,
    sub_qy: Vec<f64>,
    sub_qz: Vec<f64>,
    q2t: Vec<u32>,
}

impl Default for StructMetricWs {
    fn default() -> StructMetricWs {
        StructMetricWs {
            isa: detect_isa(),
            px: Vec::new(),
            py: Vec::new(),
            pz: Vec::new(),
            qx: Vec::new(),
            qy: Vec::new(),
            qz: Vec::new(),
            sub_px: Vec::new(),
            sub_py: Vec::new(),
            sub_pz: Vec::new(),
            sub_qx: Vec::new(),
            sub_qy: Vec::new(),
            sub_qz: Vec::new(),
            q2t: Vec::new(),
        }
    }
}

/// Precomputed 15 A C-alpha neighbor list for one query structure (built once per query, reused across all hits).
pub struct QueryLddtIndex {
    pub qlen: usize,
    pub off: Vec<u32>,
    pub nbr_j: Vec<u32>,
    pub nbr_d: Vec<f32>,
}

impl QueryLddtIndex {
    pub fn build(q_ca: &[[f32; 3]]) -> QueryLddtIndex {
        let ql = q_ca.len();
        const R_INC2: f32 = 15.0 * 15.0;
        let mut off = Vec::with_capacity(ql + 1);
        let mut nbr_j = Vec::with_capacity(ql * 28);
        let mut nbr_d = Vec::with_capacity(ql * 28);
        off.push(0u32);
        for qi in 0..ql {
            let qa = q_ca[qi];
            if qa[0].is_finite() {
                for (qj, &qb) in q_ca.iter().enumerate() {
                    if qj == qi {
                        continue;
                    }
                    if !qb[0].is_finite() {
                        continue;
                    }
                    let dx = qa[0] - qb[0];
                    let dy = qa[1] - qb[1];
                    let dz = qa[2] - qb[2];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 < R_INC2 && d2 > 0.0 {
                        nbr_j.push(qj as u32);
                        nbr_d.push(d2.sqrt());
                    }
                }
            }
            off.push(nbr_j.len() as u32);
        }
        QueryLddtIndex { qlen: ql, off, nbr_j, nbr_d }
    }
}

#[inline]
pub fn tm_d0(len: usize) -> f64 {
    if len <= 21 {
        0.5
    } else {
        (1.24 * ((len as f64) - 15.0).cbrt() - 1.8).max(0.5)
    }
}

/// 3x3 symmetric Jacobi eigendecomposition: returns eigenvalues (sorted desc) and eigenvectors (columns).
fn jacobi_sym3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..24 {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            max_off = a[0][2].abs();
            p = 0;
            q = 2;
        }
        if a[1][2].abs() > max_off {
            max_off = a[1][2].abs();
            p = 1;
            q = 2;
        }
        if max_off < 1e-12 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        let mut rp = [0.0f64; 3];
        let mut rq = [0.0f64; 3];
        for (r, row) in a.iter_mut().enumerate() {
            if r != p && r != q {
                let arp = row[p];
                let arq = row[q];
                let np = c * arp - s * arq;
                let nq = s * arp + c * arq;
                row[p] = np;
                row[q] = nq;
                rp[r] = np;
                rq[r] = nq;
            }
        }
        let r = 3 - p - q;
        a[p][r] = rp[r];
        a[q][r] = rq[r];
        for vr in &mut v {
            let vrp = vr[p];
            let vrq = vr[q];
            vr[p] = c * vrp - s * vrq;
            vr[q] = s * vrp + c * vrq;
        }
    }
    let vals = [a[0][0], a[1][1], a[2][2]];
    let mut order = [0usize, 1, 2];
    if vals[order[0]] < vals[order[1]] {
        order.swap(0, 1);
    }
    if vals[order[1]] < vals[order[2]] {
        order.swap(1, 2);
    }
    if vals[order[0]] < vals[order[1]] {
        order.swap(0, 1);
    }
    let evals = [vals[order[0]], vals[order[1]], vals[order[2]]];
    let mut evecs = [[0.0; 3]; 3];
    for c in 0..3 {
        for r in 0..3 {
            evecs[r][c] = v[r][order[c]];
        }
    }
    (evals, evecs)
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(a: [f64; 3]) -> [f64; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    if l > 1e-12 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0, 0.0, 0.0]
    }
}

fn kabsch_from_cov(h: [[f64; 3]; 3], cp: [f64; 3], cq: [f64; 3]) -> ([[f64; 3]; 3], [f64; 3]) {
    let mut hth = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            hth[a][b] = h[0][a] * h[0][b] + h[1][a] * h[1][b] + h[2][a] * h[2][b];
        }
    }

    let (evals, v) = jacobi_sym3(hth);
    let v0 = [v[0][0], v[1][0], v[2][0]];
    let v1 = [v[0][1], v[1][1], v[2][1]];
    let v2 = cross3(v0, v1);
    let v_cols = [v0, v1, v2];

    let mul_hv = |vc: [f64; 3]| -> [f64; 3] {
        [
            h[0][0] * vc[0] + h[0][1] * vc[1] + h[0][2] * vc[2],
            h[1][0] * vc[0] + h[1][1] * vc[1] + h[1][2] * vc[2],
            h[2][0] * vc[0] + h[2][1] * vc[1] + h[2][2] * vc[2],
        ]
    };

    let u0 = if evals[0] > 1e-12 { norm3(mul_hv(v0)) } else { [1.0, 0.0, 0.0] };
    let mut u1 = if evals[1] > 1e-12 {
        let raw = mul_hv(v1);
        let dot = raw[0] * u0[0] + raw[1] * u0[1] + raw[2] * u0[2];
        norm3([raw[0] - dot * u0[0], raw[1] - dot * u0[1], raw[2] - dot * u0[2]])
    } else {
        let cand = if u0[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        norm3(cross3(u0, cand))
    };
    if u1[0] == 0.0 && u1[1] == 0.0 && u1[2] == 0.0 {
        let cand = if u0[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        u1 = norm3(cross3(u0, cand));
    }
    let u2 = cross3(u0, u1);
    let u_cols = [u0, u1, u2];

    let mut rot = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            rot[a][b] = u_cols[0][a] * v_cols[0][b] + u_cols[1][a] * v_cols[1][b] + u_cols[2][a] * v_cols[2][b];
        }
    }
    let trans = [
        cq[0] - (rot[0][0] * cp[0] + rot[0][1] * cp[1] + rot[0][2] * cp[2]),
        cq[1] - (rot[1][0] * cp[0] + rot[1][1] * cp[1] + rot[1][2] * cp[2]),
        cq[2] - (rot[2][0] * cp[0] + rot[2][1] * cp[1] + rot[2][2] * cp[2]),
    ];
    (rot, trans)
}

/// Optimal Kabsch rigid superposition over SoA coordinates: `q_i ≈ R * p_i + t` (det(R) = +1).
fn kabsch_soa(px: &[f64], py: &[f64], pz: &[f64], qx: &[f64], qy: &[f64], qz: &[f64]) -> ([[f64; 3]; 3], [f64; 3]) {
    let n = px.len();
    if n < 3 {
        return ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0; 3]);
    }
    let inv_n = 1.0 / n as f64;
    let (mut cp0, mut cp1, mut cp2) = (0.0, 0.0, 0.0);
    let (mut cq0, mut cq1, mut cq2) = (0.0, 0.0, 0.0);
    for i in 0..n {
        cp0 += px[i];
        cp1 += py[i];
        cp2 += pz[i];
        cq0 += qx[i];
        cq1 += qy[i];
        cq2 += qz[i];
    }
    let cp = [cp0 * inv_n, cp1 * inv_n, cp2 * inv_n];
    let cq = [cq0 * inv_n, cq1 * inv_n, cq2 * inv_n];

    let mut h = [[0.0; 3]; 3];
    for i in 0..n {
        let dp0 = px[i] - cp[0];
        let dp1 = py[i] - cp[1];
        let dp2 = pz[i] - cp[2];
        let dq0 = qx[i] - cq[0];
        let dq1 = qy[i] - cq[1];
        let dq2 = qz[i] - cq[2];
        h[0][0] += dq0 * dp0; h[0][1] += dq0 * dp1; h[0][2] += dq0 * dp2;
        h[1][0] += dq1 * dp0; h[1][1] += dq1 * dp1; h[1][2] += dq1 * dp2;
        h[2][0] += dq2 * dp0; h[2][1] += dq2 * dp1; h[2][2] += dq2 * dp2;
    }
    kabsch_from_cov(h, cp, cq)
}

/// Optimal Kabsch rigid superposition mapping `p` onto `q`: `q_i ≈ R * p_i + t` (proper rotation, det(R) = +1).
pub fn kabsch(p: &[[f64; 3]], q: &[[f64; 3]]) -> ([[f64; 3]; 3], [f64; 3]) {
    let n = p.len().min(q.len());
    if n < 3 {
        return ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0; 3]);
    }
    let inv_n = 1.0 / n as f64;
    let mut cp = [0.0; 3];
    let mut cq = [0.0; 3];
    for i in 0..n {
        cp[0] += p[i][0];
        cp[1] += p[i][1];
        cp[2] += p[i][2];
        cq[0] += q[i][0];
        cq[1] += q[i][1];
        cq[2] += q[i][2];
    }
    for a in 0..3 {
        cp[a] *= inv_n;
        cq[a] *= inv_n;
    }

    let mut h = [[0.0; 3]; 3];
    for i in 0..n {
        let dp0 = p[i][0] - cp[0];
        let dp1 = p[i][1] - cp[1];
        let dp2 = p[i][2] - cp[2];
        let dq0 = q[i][0] - cq[0];
        let dq1 = q[i][1] - cq[1];
        let dq2 = q[i][2] - cq[2];
        h[0][0] += dq0 * dp0; h[0][1] += dq0 * dp1; h[0][2] += dq0 * dp2;
        h[1][0] += dq1 * dp0; h[1][1] += dq1 * dp1; h[1][2] += dq1 * dp2;
        h[2][0] += dq2 * dp0; h[2][1] += dq2 * dp1; h[2][2] += dq2 * dp2;
    }
    kabsch_from_cov(h, cp, cq)
}

#[inline]
fn apply_rt(rot: &[[f64; 3]; 3], t: &[f64; 3], p: [f64; 3]) -> [f64; 3] {
    [
        rot[0][0] * p[0] + rot[0][1] * p[1] + rot[0][2] * p[2] + t[0],
        rot[1][0] * p[0] + rot[1][1] * p[1] + rot[1][2] * p[2] + t[1],
        rot[2][0] * p[0] + rot[2][1] * p[1] + rot[2][2] * p[2] + t[2],
    ]
}

#[inline]
fn dist2(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

fn score_and_sub_scalar(
    ws: &mut StructMetricWs,
    n: usize,
    rot: &[[f64; 3]; 3],
    trans: &[f64; 3],
    inv_d02: f64,
    cut2: f64,
    need_ss: bool,
) -> (f64, f64, usize) {
    let mut tm_sum = 0.0;
    let mut ss = 0.0;
    let mut sub_n = 0usize;
    for i in 0..n {
        let p = [ws.px[i], ws.py[i], ws.pz[i]];
        let q = [ws.qx[i], ws.qy[i], ws.qz[i]];
        let d2 = dist2(apply_rt(rot, trans, p), q);
        tm_sum += 1.0 / (1.0 + d2 * inv_d02);
        if need_ss {
            ss += d2;
        }
        if d2 <= cut2 {
            ws.sub_px[sub_n] = p[0];
            ws.sub_py[sub_n] = p[1];
            ws.sub_pz[sub_n] = p[2];
            ws.sub_qx[sub_n] = q[0];
            ws.sub_qy[sub_n] = q[1];
            ws.sub_qz[sub_n] = q[2];
            sub_n += 1;
        }
    }
    (tm_sum, ss, sub_n)
}

fn score_only_scalar(
    ws: &StructMetricWs,
    n: usize,
    rot: &[[f64; 3]; 3],
    trans: &[f64; 3],
    inv_d02: f64,
) -> f64 {
    let mut tm_sum = 0.0;
    for i in 0..n {
        let p = [ws.px[i], ws.py[i], ws.pz[i]];
        let q = [ws.qx[i], ws.qy[i], ws.qz[i]];
        let d2 = dist2(apply_rt(rot, trans, p), q);
        tm_sum += 1.0 / (1.0 + d2 * inv_d02);
    }
    tm_sum
}

#[inline]
fn eval_score_and_sub(
    ws: &mut StructMetricWs,
    n: usize,
    rot: &[[f64; 3]; 3],
    trans: &[f64; 3],
    inv_d02: f64,
    cut2: f64,
    need_ss: bool,
) -> (f64, f64, usize) {
    match ws.isa {
        Isa::Avx512 => {
            let mut ss = 0.0;
            let mut sub_n = 0i32;
            let tm_sum = unsafe {
                fs_tm_score_sub_avx512(
                    n as i32,
                    ws.px.as_ptr(),
                    ws.py.as_ptr(),
                    ws.pz.as_ptr(),
                    ws.qx.as_ptr(),
                    ws.qy.as_ptr(),
                    ws.qz.as_ptr(),
                    rot.as_flattened().as_ptr(),
                    trans.as_ptr(),
                    inv_d02,
                    cut2,
                    need_ss as i32,
                    &mut ss,
                    ws.sub_px.as_mut_ptr(),
                    ws.sub_py.as_mut_ptr(),
                    ws.sub_pz.as_mut_ptr(),
                    ws.sub_qx.as_mut_ptr(),
                    ws.sub_qy.as_mut_ptr(),
                    ws.sub_qz.as_mut_ptr(),
                    &mut sub_n,
                )
            };
            (tm_sum, ss, sub_n as usize)
        }
        Isa::Avx2 => {
            let mut ss = 0.0;
            let mut sub_n = 0i32;
            let tm_sum = unsafe {
                fs_tm_score_sub_avx2(
                    n as i32,
                    ws.px.as_ptr(),
                    ws.py.as_ptr(),
                    ws.pz.as_ptr(),
                    ws.qx.as_ptr(),
                    ws.qy.as_ptr(),
                    ws.qz.as_ptr(),
                    rot.as_flattened().as_ptr(),
                    trans.as_ptr(),
                    inv_d02,
                    cut2,
                    need_ss as i32,
                    &mut ss,
                    ws.sub_px.as_mut_ptr(),
                    ws.sub_py.as_mut_ptr(),
                    ws.sub_pz.as_mut_ptr(),
                    ws.sub_qx.as_mut_ptr(),
                    ws.sub_qy.as_mut_ptr(),
                    ws.sub_qz.as_mut_ptr(),
                    &mut sub_n,
                )
            };
            (tm_sum, ss, sub_n as usize)
        }
        Isa::Scalar => score_and_sub_scalar(ws, n, rot, trans, inv_d02, cut2, need_ss),
    }
}

#[inline]
fn eval_score_only(
    ws: &StructMetricWs,
    n: usize,
    rot: &[[f64; 3]; 3],
    trans: &[f64; 3],
    inv_d02: f64,
) -> f64 {
    match ws.isa {
        Isa::Avx512 => unsafe {
            fs_tm_score_only_avx512(
                n as i32,
                ws.px.as_ptr(),
                ws.py.as_ptr(),
                ws.pz.as_ptr(),
                ws.qx.as_ptr(),
                ws.qy.as_ptr(),
                ws.qz.as_ptr(),
                rot.as_flattened().as_ptr(),
                trans.as_ptr(),
                inv_d02,
            )
        },
        Isa::Avx2 => unsafe {
            fs_tm_score_only_avx2(
                n as i32,
                ws.px.as_ptr(),
                ws.py.as_ptr(),
                ws.pz.as_ptr(),
                ws.qx.as_ptr(),
                ws.qy.as_ptr(),
                ws.qz.as_ptr(),
                rot.as_flattened().as_ptr(),
                trans.as_ptr(),
                inv_d02,
            )
        },
        Isa::Scalar => score_only_scalar(ws, n, rot, trans, inv_d02),
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_score_qt(
    ws: &StructMetricWs,
    n: usize,
    rot: &[[f64; 3]; 3],
    trans: &[f64; 3],
    inv_d0_q2: f64,
    inv_d0_t2: f64,
    need_q: bool,
    need_t: bool,
) -> (f64, f64) {
    let mut q_sum = 0.0;
    let mut t_sum = 0.0;
    match ws.isa {
        Isa::Avx512 => unsafe {
            fs_tm_score_qt_avx512(
                n as i32,
                ws.px.as_ptr(),
                ws.py.as_ptr(),
                ws.pz.as_ptr(),
                ws.qx.as_ptr(),
                ws.qy.as_ptr(),
                ws.qz.as_ptr(),
                rot.as_flattened().as_ptr(),
                trans.as_ptr(),
                inv_d0_q2,
                inv_d0_t2,
                need_q as i32,
                need_t as i32,
                &mut q_sum,
                &mut t_sum,
            );
        },
        Isa::Avx2 => unsafe {
            fs_tm_score_qt_avx2(
                n as i32,
                ws.px.as_ptr(),
                ws.py.as_ptr(),
                ws.pz.as_ptr(),
                ws.qx.as_ptr(),
                ws.qy.as_ptr(),
                ws.qz.as_ptr(),
                rot.as_flattened().as_ptr(),
                trans.as_ptr(),
                inv_d0_q2,
                inv_d0_t2,
                need_q as i32,
                need_t as i32,
                &mut q_sum,
                &mut t_sum,
            );
        },
        Isa::Scalar => {
            for i in 0..n {
                let p = [ws.px[i], ws.py[i], ws.pz[i]];
                let q = [ws.qx[i], ws.qy[i], ws.qz[i]];
                let d2 = dist2(apply_rt(rot, trans, p), q);
                if need_q {
                    q_sum += 1.0 / (1.0 + d2 * inv_d0_q2);
                }
                if need_t {
                    t_sum += 1.0 / (1.0 + d2 * inv_d0_t2);
                }
            }
        }
    }
    (q_sum, t_sum)
}

/// Fast approximate Zhang-Skolnick TM-score with reusable SoA workspace, selective metrics,
/// and exact monotonic early-accept for mode-0 threshold-only callers.
pub fn compute_tm_metrics_opts(
    ws: &mut StructMetricWs,
    q_ca: &[[f32; 3]],
    t_ca: &[[f32; 3]],
    pairs: &[(usize, usize)],
    opts: TmEvalOpts,
) -> TmMetrics {
    ws.px.clear();
    ws.py.clear();
    ws.pz.clear();
    ws.qx.clear();
    ws.qy.clear();
    ws.qz.clear();
    let ql_ca = q_ca.len();
    let tl_ca = t_ca.len();
    for &(qi, ti) in pairs {
        if qi < ql_ca && ti < tl_ca {
            let a = q_ca[qi];
            let b = t_ca[ti];
            if a[0].is_finite() && b[0].is_finite() {
                ws.px.push(a[0] as f64);
                ws.py.push(a[1] as f64);
                ws.pz.push(a[2] as f64);
                ws.qx.push(b[0] as f64);
                ws.qy.push(b[1] as f64);
                ws.qz.push(b[2] as f64);
            }
        }
    }
    let n = ws.px.len();
    if n < 3 {
        return TmMetrics::default();
    }
    if ws.sub_px.len() < n {
        ws.sub_px.resize(n, 0.0);
        ws.sub_py.resize(n, 0.0);
        ws.sub_pz.resize(n, 0.0);
        ws.sub_qx.resize(n, 0.0);
        ws.sub_qy.resize(n, 0.0);
        ws.sub_qz.resize(n, 0.0);
    }

    let l_aln = n;
    let l_q = ql_ca.max(1);
    let l_t = tl_ca.max(1);

    let d0_aln = tm_d0(l_aln);
    let d0_search = d0_aln.clamp(4.5, 8.0);
    let inv_d0_aln2 = 1.0 / (d0_aln * d0_aln);
    let cut2 = (d0_search + 0.5) * (d0_search + 0.5);

    let (full_rot, full_trans) = kabsch_soa(&ws.px, &ws.py, &ws.pz, &ws.qx, &ws.qy, &ws.qz);
    let mut rmsd = 0.0f32;
    let mut best_sum = 0.0f64;
    let mut best_rot = full_rot;
    let mut best_trans = full_trans;

    // Compact multi-scale fragment seeds: L, L/2, L/4 (clamped >= 12 unless n < 12)
    let mut frag_lens = [0usize; 3];
    let mut nfrags = 0usize;
    frag_lens[nfrags] = n;
    nfrags += 1;
    if n >= 16 {
        frag_lens[nfrags] = n / 2;
        nfrags += 1;
    }
    if n >= 36 {
        frag_lens[nfrags] = (n / 4).max(12);
        nfrags += 1;
    }

    for &f_len in &frag_lens[..nfrags] {
        let step = (f_len / 2).max(8);
        let mut s = 0usize;
        while s + f_len <= n {
            let is_full = s == 0 && f_len == n;
            let (mut rot, mut trans) = if is_full {
                (full_rot, full_trans)
            } else {
                let e = s + f_len;
                kabsch_soa(&ws.px[s..e], &ws.py[s..e], &ws.pz[s..e], &ws.qx[s..e], &ws.qy[s..e], &ws.qz[s..e])
            };

            // Iter 0: fused tm_sum + optional full_ss (seed 0) + sub-point collection
            let need_ss = is_full && opts.need_rmsd;
            let (tm_sum0, ss0, sub_n) = eval_score_and_sub(ws, n, &rot, &trans, inv_d0_aln2, cut2, need_ss);
            if need_ss {
                rmsd = (ss0 / n as f64).sqrt() as f32;
            }
            if tm_sum0 > best_sum {
                best_sum = tm_sum0;
                best_rot = rot;
                best_trans = trans;
                if opts.early_accept_alntm > 0.0 {
                    let cur_tm = (best_sum / l_aln as f64).min(1.0) as f32;
                    if cur_tm >= opts.early_accept_alntm {
                        return TmMetrics {
                            alntmscore: cur_tm,
                            qtmscore: 0.0,
                            ttmscore: 0.0,
                            rmsd,
                            rot: best_rot,
                            trans: best_trans,
                        };
                    }
                }
            }

            if sub_n >= 3 && sub_n != n {
                let (nr, nt) = kabsch_soa(
                    &ws.sub_px[..sub_n],
                    &ws.sub_py[..sub_n],
                    &ws.sub_pz[..sub_n],
                    &ws.sub_qx[..sub_n],
                    &ws.sub_qy[..sub_n],
                    &ws.sub_qz[..sub_n],
                );
                rot = nr;
                trans = nt;

                // Iter 1: score-only pass
                let tm_sum1 = eval_score_only(ws, n, &rot, &trans, inv_d0_aln2);
                if tm_sum1 > best_sum {
                    best_sum = tm_sum1;
                    best_rot = rot;
                    best_trans = trans;
                    if opts.early_accept_alntm > 0.0 {
                        let cur_tm = (best_sum / l_aln as f64).min(1.0) as f32;
                        if cur_tm >= opts.early_accept_alntm {
                            return TmMetrics {
                                alntmscore: cur_tm,
                                qtmscore: 0.0,
                                ttmscore: 0.0,
                                rmsd,
                                rot: best_rot,
                                trans: best_trans,
                            };
                        }
                    }
                }
            }

            if s + f_len == n {
                break;
            }
            s = (s + step).min(n - f_len);
        }
    }

    let (qtmscore, ttmscore) = if opts.need_qtm || opts.need_ttm {
        let d0_q = tm_d0(l_q);
        let d0_t = tm_d0(l_t);
        let inv_d0_q2 = 1.0 / (d0_q * d0_q);
        let inv_d0_t2 = 1.0 / (d0_t * d0_t);
        let (q_sum, t_sum) = eval_score_qt(ws, n, &best_rot, &best_trans, inv_d0_q2, inv_d0_t2, opts.need_qtm, opts.need_ttm);
        (
            if opts.need_qtm { (q_sum / l_q as f64).min(1.0) as f32 } else { 0.0 },
            if opts.need_ttm { (t_sum / l_t as f64).min(1.0) as f32 } else { 0.0 },
        )
    } else {
        (0.0, 0.0)
    };

    TmMetrics {
        alntmscore: (best_sum / l_aln as f64).min(1.0) as f32,
        qtmscore,
        ttmscore,
        rmsd,
        rot: best_rot,
        trans: best_trans,
    }
}

/// Fast approximate Zhang-Skolnick TM-score with reusable workspace (zero heap allocations).
pub fn compute_tm_metrics_ws(
    ws: &mut StructMetricWs,
    q_ca: &[[f32; 3]],
    t_ca: &[[f32; 3]],
    pairs: &[(usize, usize)],
) -> TmMetrics {
    compute_tm_metrics_opts(ws, q_ca, t_ca, pairs, TmEvalOpts::all())
}

pub fn compute_tm_metrics(q_ca: &[[f32; 3]], t_ca: &[[f32; 3]], pairs: &[(usize, usize)]) -> TmMetrics {
    let mut ws = StructMetricWs::default();
    compute_tm_metrics_ws(&mut ws, q_ca, t_ca, pairs)
}

/// Fast bit-exact C-alpha LDDT using precomputed query 15 A neighbor CSR and reusable workspace.
pub fn compute_lddt_indexed(
    ws: &mut StructMetricWs,
    q_idx: &QueryLddtIndex,
    t_ca: &[[f32; 3]],
    pairs: &[(usize, usize)],
) -> f32 {
    let n = pairs.len();
    let ql = q_idx.qlen;
    let tl = t_ca.len();
    if n < 2 || ql == 0 || tl == 0 {
        return 0.0;
    }
    if ws.q2t.len() < ql {
        ws.q2t.resize(ql, u32::MAX);
    }
    for &(qi, ti) in pairs {
        if qi < ql && ti < tl {
            ws.q2t[qi] = ti as u32;
        }
    }

    let mut sum_res = 0.0f64;
    let mut valid = 0usize;
    for &(qi, ti) in pairs {
        if qi >= ql || ti >= tl {
            continue;
        }
        let ta = t_ca[ti];
        if !ta[0].is_finite() {
            continue;
        }
        let a = q_idx.off[qi] as usize;
        let b = q_idx.off[qi + 1] as usize;
        let cnt = (b - a) as u32;
        if cnt == 0 {
            continue;
        }
        let tot = cnt * 4;
        let mut preserved = 0u32;
        for k in a..b {
            let qj = q_idx.nbr_j[k] as usize;
            let tj = ws.q2t[qj];
            if tj != u32::MAX {
                let tb = t_ca[tj as usize];
                if tb[0].is_finite() {
                    let dx = ta[0] - tb[0];
                    let dy = ta[1] - tb[1];
                    let dz = ta[2] - tb[2];
                    let diff = (q_idx.nbr_d[k] - (dx * dx + dy * dy + dz * dz).sqrt()).abs();
                    if diff < 0.5 {
                        preserved += 4;
                    } else if diff < 1.0 {
                        preserved += 3;
                    } else if diff < 2.0 {
                        preserved += 2;
                    } else if diff < 4.0 {
                        preserved += 1;
                    }
                }
            }
        }
        sum_res += preserved as f64 / tot as f64;
        valid += 1;
    }

    // Clear only touched slots so next call stays O(|pairs|) instead of O(ql)
    for &(qi, _) in pairs {
        if qi < ql {
            ws.q2t[qi] = u32::MAX;
        }
    }
    if valid == 0 {
        0.0
    } else {
        (sum_res / valid as f64) as f32
    }
}

pub fn compute_lddt(q_ca: &[[f32; 3]], t_ca: &[[f32; 3]], pairs: &[(usize, usize)]) -> f32 {
    let idx = QueryLddtIndex::build(q_ca);
    let mut ws = StructMetricWs::default();
    compute_lddt_indexed(&mut ws, &idx, t_ca, pairs)
}

/// Iterative TM-align (--alignment-type 1) refinement starting from a 3Di+AA seed alignment.
pub fn tm_align_pair(
    q_ca: &[[f32; 3]],
    t_ca: &[[f32; 3]],
    seed_qs: usize,
    seed_ts: usize,
    seed_runs: &[(u32, u8)],
) -> (usize, usize, usize, usize, Vec<(u32, u8)>) {
    let ql = q_ca.len();
    let tl = t_ca.len();
    let mut pairs = Vec::new();
    let (mut qp, mut tp) = (seed_qs, seed_ts);
    for &(len, op) in seed_runs {
        match op {
            b'M' => {
                for _ in 0..len {
                    if qp < ql && tp < tl {
                        pairs.push((qp, tp));
                    }
                    qp += 1;
                    tp += 1;
                }
            }
            b'I' => qp += len as usize,
            _ => tp += len as usize,
        }
    }
    if pairs.len() < 3 || ql == 0 || tl == 0 {
        let qe = seed_qs + pairs.len().saturating_sub(1);
        let te = seed_ts + pairs.len().saturating_sub(1);
        return (seed_qs, qe.min(ql - 1), seed_ts, te.min(tl - 1), seed_runs.to_vec());
    }

    let d0 = tm_d0(ql.min(tl));
    let inv_d02 = 1.0 / (d0 * d0);
    let mut best_tm = 0.0f32;
    let mut best_pairs = pairs.clone();
    let mut cur_pairs = pairs;
    let mut ws = StructMetricWs::default();

    let mut dp = vec![0.0f32; (ql + 1) * (tl + 1)];
    let mut bt = vec![0u8; (ql + 1) * (tl + 1)];
    const GAP_OPEN: f32 = -0.6;

    for iter in 0..6 {
        let tm = compute_tm_metrics_ws(&mut ws, q_ca, t_ca, &cur_pairs);
        let score_tm = tm.qtmscore.max(tm.ttmscore);
        if score_tm > best_tm {
            best_tm = score_tm;
            best_pairs = cur_pairs.clone();
        } else if iter > 1 {
            break;
        }
        let q_rot: Vec<[f64; 3]> = q_ca
            .iter()
            .map(|p| apply_rt(&tm.rot, &tm.trans, [p[0] as f64, p[1] as f64, p[2] as f64]))
            .collect();

        let w = tl + 1;
        for j in 0..=tl {
            dp[j] = 0.0;
            bt[j] = 2;
        }
        for i in 1..=ql {
            dp[i * w] = 0.0;
            bt[i * w] = 1;
            let qr = q_rot[i - 1];
            for j in 1..=tl {
                let tc = t_ca[j - 1];
                let d2 = dist2(qr, [tc[0] as f64, tc[1] as f64, tc[2] as f64]);
                let s = (1.0 / (1.0 + d2 * inv_d02)) as f32;
                let diag = dp[(i - 1) * w + (j - 1)] + s;
                let up = dp[(i - 1) * w + j] + if bt[(i - 1) * w + j] == 1 { 0.0 } else { GAP_OPEN };
                let left = dp[i * w + (j - 1)] + if bt[i * w + (j - 1)] == 2 { 0.0 } else { GAP_OPEN };
                if diag >= up && diag >= left {
                    dp[i * w + j] = diag;
                    bt[i * w + j] = 0;
                } else if up >= left {
                    dp[i * w + j] = up;
                    bt[i * w + j] = 1;
                } else {
                    dp[i * w + j] = left;
                    bt[i * w + j] = 2;
                }
            }
        }
        let mut bi = ql;
        let mut bj = tl;
        let mut bval = dp[ql * w + tl];
        for i in 1..=ql {
            if dp[i * w + tl] > bval {
                bval = dp[i * w + tl];
                bi = i;
                bj = tl;
            }
        }
        for j in 1..=tl {
            if dp[ql * w + j] > bval {
                bval = dp[ql * w + j];
                bi = ql;
                bj = j;
            }
        }
        let mut next_pairs = Vec::new();
        while bi > 0 && bj > 0 {
            match bt[bi * w + bj] {
                0 => {
                    next_pairs.push((bi - 1, bj - 1));
                    bi -= 1;
                    bj -= 1;
                }
                1 => bi -= 1,
                _ => bj -= 1,
            }
        }
        next_pairs.reverse();
        if next_pairs.len() < 3 || next_pairs == cur_pairs {
            if next_pairs.len() >= 3 {
                let tm2 = compute_tm_metrics_ws(&mut ws, q_ca, t_ca, &next_pairs);
                if tm2.qtmscore.max(tm2.ttmscore) > best_tm {
                    best_pairs = next_pairs;
                }
            }
            break;
        }
        cur_pairs = next_pairs;
    }

    let qs = best_pairs[0].0;
    let ts = best_pairs[0].1;
    let qe = best_pairs.last().unwrap().0;
    let te = best_pairs.last().unwrap().1;
    let mut ops = Vec::new();
    let (mut cq, mut ct) = (qs, ts);
    for &(nq, nt) in &best_pairs {
        while cq < nq {
            ops.push(b'I');
            cq += 1;
        }
        while ct < nt {
            ops.push(b'D');
            ct += 1;
        }
        ops.push(b'M');
        cq += 1;
        ct += 1;
    }
    let mut runs: Vec<(u32, u8)> = Vec::new();
    for op in ops {
        if let Some(last) = runs.last_mut() {
            if last.1 == op {
                last.0 += 1;
                continue;
            }
        }
        runs.push((1, op));
    }
    (qs, qe, ts, te, runs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kabsch_recovers_exact_rigid_transform() {
        let p = [
            [0.0, 0.0, 0.0],
            [3.8, 0.0, 0.0],
            [5.2, 3.5, 0.2],
            [2.1, 6.1, -1.4],
            [-1.3, 4.2, 2.7],
        ];
        let q: Vec<[f64; 3]> = p.iter().map(|v| [-v[1] + 10.0, v[0] - 5.0, v[2] + 3.0]).collect();
        let (r, t) = kabsch(&p, &q);
        for i in 0..p.len() {
            let mapped = apply_rt(&r, &t, p[i]);
            assert!(dist2(mapped, q[i]) < 1e-10);
        }
    }

    #[test]
    fn tm_simd_is_zero_ulp_exact_and_early_accept_matches() {
        let mut st = 0x517cc1b727220a95u64;
        let mut next_f = || -> f32 {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            ((st & 0xFFFF) as f32 / 65535.0) * 40.0 - 20.0
        };
        let mut ws_simd = StructMetricWs::default();
        let mut ws_scalar = StructMetricWs { isa: Isa::Scalar, ..StructMetricWs::default() };

        for &n in &[3usize, 4, 5, 7, 8, 9, 15, 16, 17, 37, 100, 193] {
            let q_ca: Vec<[f32; 3]> = (0..n)
                .map(|i| {
                    let t = i as f32 * 0.25;
                    [t.cos() * 8.0 + next_f() * 0.15, t.sin() * 8.0 + next_f() * 0.15, i as f32 * 1.4]
                })
                .collect();
            let t_ca: Vec<[f32; 3]> = q_ca
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let noise = if i % 3 == 0 { 4.5 } else { 0.8 };
                    [-p[1] + 7.0 + next_f() * noise * 0.1, p[0] - 3.0 + next_f() * noise * 0.1, p[2] + 2.0]
                })
                .collect();
            let pairs: Vec<(usize, usize)> = (0..n).map(|i| (i, i)).collect();

            let m_simd = compute_tm_metrics_ws(&mut ws_simd, &q_ca, &t_ca, &pairs);
            let m_scalar = compute_tm_metrics_ws(&mut ws_scalar, &q_ca, &t_ca, &pairs);
            assert_eq!(m_simd.alntmscore.to_bits(), m_scalar.alntmscore.to_bits(), "n={n} alntm");
            assert_eq!(m_simd.qtmscore.to_bits(), m_scalar.qtmscore.to_bits(), "n={n} qtm");
            assert_eq!(m_simd.ttmscore.to_bits(), m_scalar.ttmscore.to_bits(), "n={n} ttm");
            assert_eq!(m_simd.rmsd.to_bits(), m_scalar.rmsd.to_bits(), "n={n} rmsd");

            for thr in [0.3f32, 0.5, 0.7, 0.9] {
                let m_ea = compute_tm_metrics_opts(
                    &mut ws_simd,
                    &q_ca,
                    &t_ca,
                    &pairs,
                    TmEvalOpts { need_rmsd: false, need_qtm: false, need_ttm: false, early_accept_alntm: thr },
                );
                assert_eq!(
                    m_ea.alntmscore >= thr,
                    m_scalar.alntmscore >= thr,
                    "n={n} thr={thr} ea={} full={}",
                    m_ea.alntmscore,
                    m_scalar.alntmscore
                );
            }
        }
    }
}
