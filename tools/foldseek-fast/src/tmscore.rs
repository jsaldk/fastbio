//! Exact Kabsch 3D superposition, fast Zhang-Skolnick TM-score (alntmscore / qtmscore / ttmscore),
//! RMSD, precomputed-neighbor C-alpha LDDT, and iterative TM-align (--alignment-type 1).

#[derive(Clone, Copy, Debug, Default)]
pub struct TmMetrics {
    pub alntmscore: f32,
    pub qtmscore: f32,
    pub ttmscore: f32,
    pub rmsd: f32,
    pub rot: [[f64; 3]; 3],
    pub trans: [f64; 3],
}

/// Reusable workspace for zero-allocation TM-score and LDDT evaluation.
#[derive(Default)]
pub struct StructMetricWs {
    p: Vec<[f64; 3]>,
    q: Vec<[f64; 3]>,
    sub_p: Vec<[f64; 3]>,
    sub_q: Vec<[f64; 3]>,
    q2t: Vec<u32>,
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

/// Fast approximate Zhang-Skolnick TM-score with reusable workspace (zero heap allocations).
pub fn compute_tm_metrics_ws(
    ws: &mut StructMetricWs,
    q_ca: &[[f32; 3]],
    t_ca: &[[f32; 3]],
    pairs: &[(usize, usize)],
) -> TmMetrics {
    ws.p.clear();
    ws.q.clear();
    for &(qi, ti) in pairs {
        if qi < q_ca.len() && ti < t_ca.len() {
            let a = q_ca[qi];
            let b = t_ca[ti];
            if a[0].is_finite() && b[0].is_finite() {
                ws.p.push([a[0] as f64, a[1] as f64, a[2] as f64]);
                ws.q.push([b[0] as f64, b[1] as f64, b[2] as f64]);
            }
        }
    }
    let n = ws.p.len();
    if n < 3 {
        return TmMetrics::default();
    }
    let l_aln = n;
    let l_q = q_ca.len().max(1);
    let l_t = t_ca.len().max(1);

    let d0_aln = tm_d0(l_aln);
    let d0_q = tm_d0(l_q);
    let d0_t = tm_d0(l_t);
    let d0_search = d0_aln.clamp(4.5, 8.0);
    let inv_d0_aln2 = 1.0 / (d0_aln * d0_aln);

    let (full_rot, full_trans) = kabsch(&ws.p, &ws.q);
    let mut full_ss = 0.0;
    for i in 0..n {
        full_ss += dist2(apply_rt(&full_rot, &full_trans, ws.p[i]), ws.q[i]);
    }
    let rmsd = (full_ss / n as f64).sqrt() as f32;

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
            let (mut rot, mut trans) = if s == 0 && f_len == n {
                (full_rot, full_trans)
            } else {
                kabsch(&ws.p[s..s + f_len], &ws.q[s..s + f_len])
            };
            for iter in 0..2 {
                let mut tm_sum = 0.0;
                for i in 0..n {
                    let d2 = dist2(apply_rt(&rot, &trans, ws.p[i]), ws.q[i]);
                    tm_sum += 1.0 / (1.0 + d2 * inv_d0_aln2);
                }
                if tm_sum > best_sum {
                    best_sum = tm_sum;
                    best_rot = rot;
                    best_trans = trans;
                }
                if iter == 1 {
                    break;
                }
                let cut2 = (d0_search + 0.5) * (d0_search + 0.5);
                ws.sub_p.clear();
                ws.sub_q.clear();
                for i in 0..n {
                    if dist2(apply_rt(&rot, &trans, ws.p[i]), ws.q[i]) <= cut2 {
                        ws.sub_p.push(ws.p[i]);
                        ws.sub_q.push(ws.q[i]);
                    }
                }
                if ws.sub_p.len() < 3 || ws.sub_p.len() == n {
                    break;
                }
                let (nr, nt) = kabsch(&ws.sub_p, &ws.sub_q);
                rot = nr;
                trans = nt;
            }
            if s + f_len == n {
                break;
            }
            s = (s + step).min(n - f_len);
        }
    }

    let inv_d0_q2 = 1.0 / (d0_q * d0_q);
    let inv_d0_t2 = 1.0 / (d0_t * d0_t);
    let mut q_sum = 0.0;
    let mut t_sum = 0.0;
    for i in 0..n {
        let d2 = dist2(apply_rt(&best_rot, &best_trans, ws.p[i]), ws.q[i]);
        q_sum += 1.0 / (1.0 + d2 * inv_d0_q2);
        t_sum += 1.0 / (1.0 + d2 * inv_d0_t2);
    }

    TmMetrics {
        alntmscore: (best_sum / l_aln as f64).min(1.0) as f32,
        qtmscore: (q_sum / l_q as f64).min(1.0) as f32,
        ttmscore: (t_sum / l_t as f64).min(1.0) as f32,
        rmsd,
        rot: best_rot,
        trans: best_trans,
    }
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
}
