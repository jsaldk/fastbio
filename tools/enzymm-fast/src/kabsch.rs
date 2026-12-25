/// Exact FP64 Kabsch superposition via Horn's unit-quaternion 4x4 symmetric Jacobi eigensolver.
/// Guaranteed proper rotation (det(R) = +1.0) matching PyJess Superposition to machine precision (~1e-13).

#[derive(Debug, Clone, Copy)]
pub struct Superposition {
    pub rmsd: f64,
    /// Row-major 3x3 proper rotation matrix R mapping query -> template:
    /// x_tpl = R * (x_query - c_query) + c_tpl
    pub rotation: [f64; 9],
    pub c_query: [f64; 3],
    pub c_tpl: [f64; 3],
}

impl Superposition {
    #[inline]
    pub fn transform_query_to_tpl(&self, p: [f64; 3]) -> [f64; 3] {
        let dx = p[0] - self.c_query[0];
        let dy = p[1] - self.c_query[1];
        let dz = p[2] - self.c_query[2];
        let r = &self.rotation;
        [
            self.c_tpl[0] + r[0] * dx + r[1] * dy + r[2] * dz,
            self.c_tpl[1] + r[3] * dx + r[4] * dy + r[5] * dz,
            self.c_tpl[2] + r[6] * dx + r[7] * dy + r[8] * dz,
        ]
    }

    #[inline]
    pub fn transform_tpl_to_query(&self, p: [f64; 3]) -> [f64; 3] {
        let dx = p[0] - self.c_tpl[0];
        let dy = p[1] - self.c_tpl[1];
        let dz = p[2] - self.c_tpl[2];
        let r = &self.rotation;
        [
            self.c_query[0] + r[0] * dx + r[3] * dy + r[6] * dz,
            self.c_query[1] + r[1] * dx + r[4] * dy + r[7] * dz,
            self.c_query[2] + r[2] * dx + r[5] * dy + r[8] * dz,
        ]
    }

    #[inline]
    pub fn determinant(&self) -> f64 {
        let r = &self.rotation;
        r[0] * (r[4] * r[8] - r[5] * r[7])
            - r[1] * (r[3] * r[8] - r[5] * r[6])
            + r[2] * (r[3] * r[7] - r[4] * r[6])
    }
}

/// Fast RMSD-only Horn-Kabsch calculation (used in inner search loop; skips rotation construction).
#[inline]
pub fn kabsch_rmsd_only(q: &[[f64; 3]], t: &[[f64; 3]]) -> f64 {
    let m = q.len();
    debug_assert_eq!(m, t.len());
    if m == 0 {
        return 0.0;
    }
    let inv_m = 1.0 / (m as f64);
    let (mut cq0, mut cq1, mut cq2) = (0.0, 0.0, 0.0);
    let (mut ct0, mut ct1, mut ct2) = (0.0, 0.0, 0.0);
    for i in 0..m {
        cq0 += q[i][0];
        cq1 += q[i][1];
        cq2 += q[i][2];
        ct0 += t[i][0];
        ct1 += t[i][1];
        ct2 += t[i][2];
    }
    cq0 *= inv_m;
    cq1 *= inv_m;
    cq2 *= inv_m;
    ct0 *= inv_m;
    ct1 *= inv_m;
    ct2 *= inv_m;

    let (mut sxx, mut sxy, mut sxz) = (0.0, 0.0, 0.0);
    let (mut syx, mut syy, mut syz) = (0.0, 0.0, 0.0);
    let (mut szx, mut szy, mut szz) = (0.0, 0.0, 0.0);
    let mut norm_sum = 0.0;
    for i in 0..m {
        let x0 = q[i][0] - cq0;
        let x1 = q[i][1] - cq1;
        let x2 = q[i][2] - cq2;
        let y0 = t[i][0] - ct0;
        let y1 = t[i][1] - ct1;
        let y2 = t[i][2] - ct2;
        norm_sum += x0 * x0 + x1 * x1 + x2 * x2 + y0 * y0 + y1 * y1 + y2 * y2;
        sxx += x0 * y0;
        sxy += x0 * y1;
        sxz += x0 * y2;
        syx += x1 * y0;
        syy += x1 * y1;
        syz += x1 * y2;
        szx += x2 * y0;
        szy += x2 * y1;
        szz += x2 * y2;
    }

    let mut k = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];

    for _ in 0..32 {
        let off = k[0][1].abs()
            + k[0][2].abs()
            + k[0][3].abs()
            + k[1][2].abs()
            + k[1][3].abs()
            + k[2][3].abs();
        if off < 1e-15 {
            break;
        }
        for p in 0..3 {
            for r in (p + 1)..4 {
                let apq = k[p][r];
                if apq.abs() < 1e-16 {
                    continue;
                }
                let app = k[p][p];
                let aqq = k[r][r];
                let tau = (aqq - app) / (2.0 * apq);
                let tan_t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + tan_t * tan_t).sqrt();
                let s = tan_t * c;

                k[p][p] = app - tan_t * apq;
                k[r][r] = aqq + tan_t * apq;
                k[p][r] = 0.0;
                k[r][p] = 0.0;

                for (j, row) in k.iter_mut().enumerate() {
                    if j == p || j == r {
                        continue;
                    }
                    let akp = row[p];
                    let akq = row[r];
                    row[p] = c * akp - s * akq;
                    row[r] = s * akp + c * akq;
                }
                let kp_vals = [k[0][p], k[1][p], k[2][p], k[3][p]];
                let kr_vals = [k[0][r], k[1][r], k[2][r], k[3][r]];
                let (lo, hi) = k.split_at_mut(r);
                for (j, (kp, kr)) in lo[p].iter_mut().zip(hi[0].iter_mut()).enumerate() {
                    if j != p && j != r {
                        *kp = kp_vals[j];
                        *kr = kr_vals[j];
                    }
                }
            }
        }
    }

    let lmax = k[0][0].max(k[1][1]).max(k[2][2]).max(k[3][3]);
    let ssd = (norm_sum - 2.0 * lmax).max(0.0);
    (ssd * inv_m).sqrt()
}

/// Full Kabsch superposition returning RMSD, proper rotation matrix R (det=+1), and centroids.
pub fn kabsch_superpose(q: &[[f64; 3]], t: &[[f64; 3]]) -> Superposition {
    let m = q.len();
    debug_assert_eq!(m, t.len());
    if m == 0 {
        return Superposition {
            rmsd: 0.0,
            rotation: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            c_query: [0.0; 3],
            c_tpl: [0.0; 3],
        };
    }
    let inv_m = 1.0 / (m as f64);
    let (mut cq0, mut cq1, mut cq2) = (0.0, 0.0, 0.0);
    let (mut ct0, mut ct1, mut ct2) = (0.0, 0.0, 0.0);
    for i in 0..m {
        cq0 += q[i][0];
        cq1 += q[i][1];
        cq2 += q[i][2];
        ct0 += t[i][0];
        ct1 += t[i][1];
        ct2 += t[i][2];
    }
    cq0 *= inv_m;
    cq1 *= inv_m;
    cq2 *= inv_m;
    ct0 *= inv_m;
    ct1 *= inv_m;
    ct2 *= inv_m;

    let (mut sxx, mut sxy, mut sxz) = (0.0, 0.0, 0.0);
    let (mut syx, mut syy, mut syz) = (0.0, 0.0, 0.0);
    let (mut szx, mut szy, mut szz) = (0.0, 0.0, 0.0);
    for i in 0..m {
        let x0 = q[i][0] - cq0;
        let x1 = q[i][1] - cq1;
        let x2 = q[i][2] - cq2;
        let y0 = t[i][0] - ct0;
        let y1 = t[i][1] - ct1;
        let y2 = t[i][2] - ct2;
        sxx += x0 * y0;
        sxy += x0 * y1;
        sxz += x0 * y2;
        syx += x1 * y0;
        syy += x1 * y1;
        syz += x1 * y2;
        szx += x2 * y0;
        szy += x2 * y1;
        szz += x2 * y2;
    }

    let mut k = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];
    let mut v = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    for _ in 0..50 {
        let off = k[0][1].abs()
            + k[0][2].abs()
            + k[0][3].abs()
            + k[1][2].abs()
            + k[1][3].abs()
            + k[2][3].abs();
        if off < 1e-15 {
            break;
        }
        for p in 0..3 {
            for r in (p + 1)..4 {
                let apq = k[p][r];
                if apq.abs() < 1e-16 {
                    continue;
                }
                let app = k[p][p];
                let aqq = k[r][r];
                let tau = (aqq - app) / (2.0 * apq);
                let tan_t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + tan_t * tan_t).sqrt();
                let s = tan_t * c;

                k[p][p] = app - tan_t * apq;
                k[r][r] = aqq + tan_t * apq;
                k[p][r] = 0.0;
                k[r][p] = 0.0;

                for j in 0..4 {
                    if j != p && j != r {
                        let akp = k[j][p];
                        let akq = k[j][r];
                        k[j][p] = c * akp - s * akq;
                        k[p][j] = k[j][p];
                        k[j][r] = s * akp + c * akq;
                        k[r][j] = k[j][r];
                    }
                    let vjp = v[j][p];
                    let vjq = v[j][r];
                    v[j][p] = c * vjp - s * vjq;
                    v[j][r] = s * vjp + c * vjq;
                }
            }
        }
    }

    let mut best_col = 0usize;
    let mut lmax = k[0][0];
    for (c, row) in k.iter().enumerate().skip(1) {
        if row[c] > lmax {
            lmax = row[c];
            best_col = c;
        }
    }

    let mut qw = v[0][best_col];
    let mut qx = v[1][best_col];
    let mut qy = v[2][best_col];
    let mut qz = v[3][best_col];
    let qn = (qw * qw + qx * qx + qy * qy + qz * qz).sqrt();
    if qn > 0.0 {
        qw /= qn;
        qx /= qn;
        qy /= qn;
        qz /= qn;
    } else {
        qw = 1.0;
        qx = 0.0;
        qy = 0.0;
        qz = 0.0;
    }

    let rotation = [
        qw * qw + qx * qx - qy * qy - qz * qz,
        2.0 * (qx * qy - qw * qz),
        2.0 * (qx * qz + qw * qy),
        2.0 * (qx * qy + qw * qz),
        qw * qw - qx * qx + qy * qy - qz * qz,
        2.0 * (qy * qz - qw * qx),
        2.0 * (qx * qz - qw * qy),
        2.0 * (qy * qz + qw * qx),
        qw * qw - qx * qx - qy * qy + qz * qz,
    ];

    // Exact residual RMSD directly from transformed coordinates (guarantees exact numerical consistency)
    let mut ssd = 0.0;
    for i in 0..m {
        let dx = q[i][0] - cq0;
        let dy = q[i][1] - cq1;
        let dz = q[i][2] - cq2;
        let rx = rotation[0] * dx + rotation[1] * dy + rotation[2] * dz;
        let ry = rotation[3] * dx + rotation[4] * dy + rotation[5] * dz;
        let rz = rotation[6] * dx + rotation[7] * dy + rotation[8] * dz;
        let ex = rx - (t[i][0] - ct0);
        let ey = ry - (t[i][1] - ct1);
        let ez = rz - (t[i][2] - ct2);
        ssd += ex * ex + ey * ey + ez * ez;
    }
    let rmsd = (ssd * inv_m).sqrt();

    Superposition {
        rmsd,
        rotation,
        c_query: [cq0, cq1, cq2],
        c_tpl: [ct0, ct1, ct2],
    }
}

/// Exact PyJess / Barker & Thornton (2003) log(E-value):
/// log_evalue = ln(n_mol_atoms) + 2.5 * rmsd - (8.5 + 0.7 * template_dim)
#[inline]
pub fn jess_log_evalue(rmsd: f64, n_mol_atoms: usize, template_dim: usize) -> f64 {
    (n_mol_atoms as f64).ln() + 2.5 * rmsd - (8.5 + 0.7 * (template_dim as f64))
}

/// Exact angle in radians between two 3D vectors (matching EnzyMM `Vec3.angle_to`).
#[inline]
pub fn vec3_angle(a: [f64; 3], b: [f64; 3]) -> f64 {
    let na = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    let nb = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
    if na == 0.0 || nb == 0.0 {
        return std::f64::consts::FRAC_PI_2;
    }
    let dot = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (na * nb);
    if dot >= 1.0 {
        0.0
    } else if dot <= -1.0 {
        std::f64::consts::PI
    } else {
        dot.acos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kabsch_exact_rotation_and_rmsd() {
        // 90-deg rotation around Z + translation
        let t = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
            [1.0, 1.0, 4.0],
        ];
        let q = [
            [10.0, 5.0, -3.0],
            [10.0, 7.0, -3.0],
            [7.0, 5.0, -3.0],
            [9.0, 6.0, 1.0],
        ];
        let sup = kabsch_superpose(&q, &t);
        assert!(sup.rmsd < 1e-12, "rmsd={}", sup.rmsd);
        assert!((sup.determinant() - 1.0).abs() < 1e-12);
        assert!((kabsch_rmsd_only(&q, &t) - sup.rmsd).abs() < 1e-12);
    }

    #[test]
    fn test_kabsch_chiral_no_reflection() {
        // Exact same chiral test probed against PyJess 0.9.1: rmsd = 2.731171234558324, det = +1.0
        let t = [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [1.0, 5.0, 0.0],
            [1.5, 2.0, 6.0],
        ];
        let q = [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [1.0, 5.0, 0.0],
            [1.5, 2.0, -6.0],
        ];
        let sup = kabsch_superpose(&q, &t);
        assert!((sup.rmsd - 2.731171234558324).abs() < 1e-11, "got {}", sup.rmsd);
        assert!((sup.determinant() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_log_evalue_1amy() {
        let e1 = jess_log_evalue(0.32093143, 3339, 5);
        assert!((e1 - (-3.08424478)).abs() < 1e-7, "e1={}", e1);
        let e2 = jess_log_evalue(1.7353479120, 3339, 3);
        assert!((e2 - 1.8517964201).abs() < 1e-7, "e2={}", e2);
    }
}
