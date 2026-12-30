//! k-means++ on a kd-tree (Arthur & Vassilvitskii "kmpp" code bundled with Clustal Omega).
//! Operation order follows KmTree.cpp / KMeans.cpp exactly, including the shared glibc
//! `rand()` stream, so the bisecting k-means in mBed yields the same clusters.
//!
//! Performance notes: internal nodes store `(median, radius, sum)` in a caller-owned flat slab
//! (at most `3 * (n - 1) * d` f64s, zero leaf storage and zero precomputed `mean`); leaves read
//! coordinates directly from `points`. Every floating-point reduction keeps the exact reference
//! summation order without FMA.

use crate::rng::{GlibcRand, RAND_MAX};
use rayon::prelude::*;

const NONE: u32 = u32::MAX;
const MAXK: usize = 8;

/// Compact per-node metadata (32 bytes).
#[derive(Clone, Copy, Default)]
pub struct KmNode {
    lower: u32,
    upper: u32,
    inner: u32,
    first: i32,
    num_points: i32,
    kmpp_idx: i32,
    opt_cost: f64,
}

pub struct KmTree<'a> {
    n: usize,
    d: usize,
    points: &'a [f64],
    nodes: &'a mut [KmNode],
    /// Flat internal-node slab: slot `k` holds `[median(d), radius(d), sum(d)]` at `k * 3 * d`.
    slab: &'a mut [f64],
    /// `(orig_idx, local_idx)` pairs in tree partition order.
    point_indices: Vec<(u32, u32)>,
}

#[inline(always)]
fn dist_sq(p1: &[f64], p2: &[f64]) -> f64 {
    let d = p1.len();
    let p2 = &p2[..d];
    let mut r = 0.0f64;
    for i in 0..d {
        let x = p1[i] - p2[i];
        r += x * x;
    }
    r
}

/// Two independent in-order reductions (same bits as two dist_sq calls).
#[inline(always)]
fn dist_sq2(p: &[f64], a: &[f64], b: &[f64]) -> (f64, f64) {
    let d = p.len();
    let (a, b) = (&a[..d], &b[..d]);
    let (mut ra, mut rb) = (0.0f64, 0.0f64);
    for i in 0..d {
        let x = p[i] - a[i];
        let y = p[i] - b[i];
        ra += x * x;
        rb += y * y;
    }
    (ra, rb)
}

/// Four independent in-order reductions: two leaves against two centres in one pass.
#[inline(always)]
fn dist_sq2_pair(p1: &[f64], p2: &[f64], a: &[f64], b: &[f64]) -> ((f64, f64), (f64, f64)) {
    let d = a.len();
    let (p1, p2, b) = (&p1[..d], &p2[..d], &b[..d]);
    let (mut a0, mut a1, mut b0, mut b1) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..d {
        let x0 = p1[i] - a[i];
        let x1 = p1[i] - b[i];
        let y0 = p2[i] - a[i];
        let y1 = p2[i] - b[i];
        a0 += x0 * x0;
        a1 += x1 * x1;
        b0 += y0 * y0;
        b1 += y1 * y1;
    }
    ((a0, a1), (b0, b1))
}

/// Four independent in-order reductions of points against one centre.
#[inline(always)]
fn dist_sq4(p: [&[f64]; 4], c: &[f64]) -> [f64; 4] {
    let d = c.len();
    let (p0, p1, p2, p3) = (&p[0][..d], &p[1][..d], &p[2][..d], &p[3][..d]);
    let mut r = [0.0f64; 4];
    for i in 0..d {
        let x0 = p0[i] - c[i];
        let x1 = p1[i] - c[i];
        let x2 = p2[i] - c[i];
        let x3 = p3[i] - c[i];
        r[0] += x0 * x0;
        r[1] += x1 * x1;
        r[2] += x2 * x2;
        r[3] += x3 * x3;
    }
    r
}

/// Per-step constants of the k = 2 node test, packed per dimension as `[best, sgn, comp]`
/// with lanes `[dist to c0, dist to c1, rhs(best=c0, test=c1), rhs(best=c1, test=c0)]`.
struct Step2<'c> {
    c0: &'c [f64],
    c1: &'c [f64],
    dim_data: &'c [[[f64; 4]; 3]],
    lhs: f64,
    idx: [usize; 2],
}

fn fill_step2(c0: &[f64], c1: &[f64], dim_data: &mut Vec<[[f64; 4]; 3]>) -> f64 {
    let d = c0.len();
    dim_data.clear();
    if dim_data.capacity() < d {
        dim_data.reserve(d - dim_data.capacity());
    }
    let mut lhs = 0.0f64;
    for j in 0..d {
        let (a, b) = (c0[j], c1[j]);
        let (ca, cb) = (b - a, a - b);
        lhs += ca * ca;
        dim_data.push([
            [a, b, a, b],
            [
                0.0,
                0.0,
                if ca > 0.0 { 1.0 } else { -1.0 },
                if cb > 0.0 { 1.0 } else { -1.0 },
            ],
            [0.0, 0.0, ca, cb],
        ]);
    }
    lhs
}

/// Reusable scratch across Lloyd iterations and restarts.
#[derive(Default)]
struct StepScratch {
    sums: Vec<f64>,
    leaves: Vec<(u32, u32)>,
    dim_data: Vec<[[f64; 4]; 3]>,
}

/// GetRandom(n) from KmUtils.h: int u = rand()*RAND_MAX + rand(); ((u % n) + n) % n
pub fn get_random(rng: &mut GlibcRand, n: i32) -> i32 {
    let a = rng.rand();
    let b = rng.rand();
    let u = a.wrapping_mul(RAND_MAX).wrapping_add(b);
    ((u % n) + n) % n
}

enum ChildSum<'a> {
    Internal(&'a [f64]),
    Leaf1(&'a [f64]),
    LeafN(&'a [f64], f64),
}

impl<'a> ChildSum<'a> {
    #[inline(always)]
    fn from_child(
        nd: &KmNode,
        pts: &[(u32, u32)],
        slab: &'a [f64],
        points: &'a [f64],
        d: usize,
    ) -> Self {
        if nd.inner != NONE {
            ChildSum::Internal(&slab[2 * d..3 * d])
        } else {
            let off = pts[0].0 as usize * d;
            let pt = &points[off..off + d];
            if nd.num_points == 1 {
                ChildSum::Leaf1(pt)
            } else {
                ChildSum::LeafN(pt, nd.num_points as f64)
            }
        }
    }

    #[inline(always)]
    fn cost(&self, opt_cost: f64, np: f64, center: &[f64]) -> f64 {
        let d = center.len();
        match *self {
            ChildSum::Internal(s) => {
                let mut ds = 0.0f64;
                for j in 0..d {
                    let x = (s[j] / np) - center[j];
                    ds += x * x;
                }
                opt_cost + np * ds
            }
            ChildSum::Leaf1(pt) => dist_sq(pt, center),
            ChildSum::LeafN(pt, cnp) => {
                let mut ds = 0.0f64;
                for j in 0..d {
                    let x = ((pt[j] * cnp) / cnp) - center[j];
                    ds += x * x;
                }
                cnp * ds
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_sub(
    points: &[f64],
    d: usize,
    first_index: i32,
    node_base: u32,
    inner_base: u32,
    pts: &mut [(u32, u32)],
    nodes: &mut [KmNode],
    slab: &mut [f64],
    b1: &mut [f64],
    b2: &mut [f64],
) {
    let sub_m = pts.len();
    if sub_m == 1 {
        nodes[0] = KmNode {
            lower: NONE,
            upper: NONE,
            inner: NONE,
            first: first_index,
            num_points: 1,
            kmpp_idx: 0,
            opt_cost: 0.0,
        };
        return;
    }
    let first_pt = pts[0].0 as usize;
    let p0 = &points[first_pt * d..first_pt * d + d];
    b1.copy_from_slice(p0);
    b2.copy_from_slice(p0);
    for &(orig, _) in &pts[1..] {
        let off = orig as usize * d;
        let c = &points[off..off + d];
        for ((lo, hi), &v) in b1.iter_mut().zip(b2.iter_mut()).zip(c) {
            *lo = lo.min(v);
            *hi = hi.max(v);
        }
    }
    let mut max_radius = -1.0f64;
    let mut split_d: usize = 0;
    let (my_slot, rest_slab) = slab.split_at_mut(3 * d);
    let (med, rest_m) = my_slot.split_at_mut(d);
    let (rad, my_sum) = rest_m.split_at_mut(d);
    for j in 0..d {
        med[j] = (b1[j] + b2[j]) / 2.0;
        rad[j] = (b2[j] - b1[j]) / 2.0;
        if rad[j] > max_radius {
            max_radius = rad[j];
            split_d = j;
        }
    }
    if max_radius == 0.0 {
        nodes[0] = KmNode {
            lower: NONE,
            upper: NONE,
            inner: NONE,
            first: first_index,
            num_points: sub_m as i32,
            kmpp_idx: 0,
            opt_cost: 0.0,
        };
        return;
    }
    let split_pos = med[split_d];
    let (mut i1, mut i2, mut size1) = (0isize, sub_m as isize - 1, 0usize);
    while i1 <= i2 {
        let mut g1 = points[pts[i1 as usize].0 as usize * d + split_d] < split_pos;
        let mut g2 = points[pts[i2 as usize].0 as usize * d + split_d] >= split_pos;
        if !g1 && !g2 {
            pts.swap(i1 as usize, i2 as usize);
            g1 = true;
            g2 = true;
        }
        if g1 {
            i1 += 1;
            size1 += 1;
        }
        if g2 {
            i2 -= 1;
        }
    }
    assert!(size1 >= 1 && size1 < sub_m);
    let (left_pts, right_pts) = pts.split_at_mut(size1);
    let (my_node_slice, rest_nodes) = nodes.split_at_mut(1);
    let (left_nodes, right_nodes) = rest_nodes.split_at_mut(2 * size1 - 1);
    let (left_slab, right_slab) = rest_slab.split_at_mut(3 * (size1 - 1) * d);
    let lo_base = node_base + 1;
    let up_base = lo_base + (2 * size1 - 1) as u32;
    let lo_inner = inner_base + 1;
    let up_inner = lo_inner + (size1 - 1) as u32;

    if sub_m >= 512 {
        let mut b1_r = vec![0.0f64; d];
        let mut b2_r = vec![0.0f64; d];
        rayon::join(
            || {
                build_sub(
                    points,
                    d,
                    first_index,
                    lo_base,
                    lo_inner,
                    left_pts,
                    left_nodes,
                    left_slab,
                    b1,
                    b2,
                );
            },
            || {
                build_sub(
                    points,
                    d,
                    first_index + size1 as i32,
                    up_base,
                    up_inner,
                    right_pts,
                    right_nodes,
                    right_slab,
                    &mut b1_r,
                    &mut b2_r,
                );
            },
        );
    } else {
        build_sub(
            points,
            d,
            first_index,
            lo_base,
            lo_inner,
            left_pts,
            left_nodes,
            left_slab,
            b1,
            b2,
        );
        build_sub(
            points,
            d,
            first_index + size1 as i32,
            up_base,
            up_inner,
            right_pts,
            right_nodes,
            right_slab,
            b1,
            b2,
        );
    }

    let lo_nd = &left_nodes[0];
    let up_nd = &right_nodes[0];
    let lo_cs = ChildSum::from_child(lo_nd, left_pts, left_slab, points, d);
    let up_cs = ChildSum::from_child(up_nd, right_pts, right_slab, points, d);
    let np = sub_m as f64;
    let inv = 1.0f64 / np;
    let center = &mut b1[..d];
    match lo_cs {
        ChildSum::Internal(s) | ChildSum::Leaf1(s) => my_sum.copy_from_slice(s),
        ChildSum::LeafN(pt, cnp) => {
            for j in 0..d {
                my_sum[j] = pt[j] * cnp;
            }
        }
    }
    match up_cs {
        ChildSum::Internal(s) | ChildSum::Leaf1(s) => {
            for j in 0..d {
                let s = my_sum[j] + s[j];
                my_sum[j] = s;
                center[j] = s * inv;
            }
        }
        ChildSum::LeafN(pt, cnp) => {
            for j in 0..d {
                let s = my_sum[j] + pt[j] * cnp;
                my_sum[j] = s;
                center[j] = s * inv;
            }
        }
    }
    let c = lo_cs.cost(lo_nd.opt_cost, lo_nd.num_points as f64, center)
        + up_cs.cost(up_nd.opt_cost, up_nd.num_points as f64, center);
    my_node_slice[0] = KmNode {
        lower: lo_base,
        upper: up_base,
        inner: inner_base,
        first: first_index,
        num_points: sub_m as i32,
        kmpp_idx: 0,
        opt_cost: c,
    };
}

impl<'a> KmTree<'a> {
    pub fn new(
        members: &[usize],
        d: usize,
        points: &'a [f64],
        nodes: &'a mut [KmNode],
        slab: &'a mut [f64],
    ) -> KmTree<'a> {
        let n = members.len();
        assert!(n >= 1);
        assert!(nodes.len() >= 2 * n - 1);
        assert!(slab.len() >= 3 * (n - 1) * d);
        let mut point_indices: Vec<(u32, u32)> = members
            .iter()
            .enumerate()
            .map(|(k, &o)| (o as u32, k as u32))
            .collect();
        let mut b1 = vec![0.0f64; d];
        let mut b2 = vec![0.0f64; d];
        build_sub(
            points,
            d,
            0,
            0,
            0,
            &mut point_indices,
            &mut nodes[..2 * n - 1],
            &mut slab[..3 * (n - 1) * d],
            &mut b1,
            &mut b2,
        );
        KmTree {
            n,
            d,
            points,
            nodes,
            slab,
            point_indices,
        }
    }

    #[inline(always)]
    fn pt(&self, orig: u32) -> &[f64] {
        let o = orig as usize * self.d;
        &self.points[o..o + self.d]
    }

    #[inline(always)]
    fn leaf_pt(&self, first: i32) -> &[f64] {
        self.pt(self.point_indices[first as usize].0)
    }

    #[inline(always)]
    fn inner_med_rad(&self, inner: usize) -> (&[f64], &[f64]) {
        let d = self.d;
        let base = inner * 3 * d;
        (&self.slab[base..base + d], &self.slab[base + d..base + 2 * d])
    }

    #[inline(always)]
    fn inner_sum(&self, inner: usize) -> &[f64] {
        let d = self.d;
        let base = inner * 3 * d + 2 * d;
        &self.slab[base..base + d]
    }

    #[inline(always)]
    fn leaf_cost_multi(&self, pt: &[f64], np: f64, center: &[f64]) -> f64 {
        let d = self.d;
        let mut ds = 0.0f64;
        for i in 0..d {
            let x = ((pt[i] * np) / np) - center[i];
            ds += x * x;
        }
        np * ds
    }

    #[inline(always)]
    fn node_cost_inner(&self, node: usize, center: &[f64]) -> f64 {
        let d = self.d;
        let nd = &self.nodes[node];
        let np = nd.num_points as f64;
        let s = self.inner_sum(nd.inner as usize);
        let mut ds = 0.0f64;
        for i in 0..d {
            let x = (s[i] / np) - center[i];
            ds += x * x;
        }
        nd.opt_cost + np * ds
    }

    #[inline(always)]
    fn node_cost(&self, node: usize, center: &[f64]) -> f64 {
        let nd = &self.nodes[node];
        if nd.inner != NONE {
            self.node_cost_inner(node, center)
        } else {
            let pt = self.leaf_pt(nd.first);
            if nd.num_points == 1 {
                dist_sq(pt, center)
            } else {
                self.leaf_cost_multi(pt, nd.num_points as f64, center)
            }
        }
    }

    #[inline(always)]
    fn should_be_pruned(&self, node: usize, centers: &[f64], best: usize, test: usize) -> bool {
        if best == test {
            return false;
        }
        let d = self.d;
        let nd = &self.nodes[node];
        let b = &centers[best * d..best * d + d];
        let t = &centers[test * d..test * d + d];
        let (mut lhs, mut rhs) = (0.0f64, 0.0f64);
        if nd.inner != NONE {
            let (med, rad) = self.inner_med_rad(nd.inner as usize);
            for i in 0..d {
                let comp = t[i] - b[i];
                lhs += comp * comp;
                if comp > 0.0 {
                    rhs += (med[i] + rad[i] - b[i]) * comp;
                } else {
                    rhs += (med[i] - rad[i] - b[i]) * comp;
                }
            }
        } else {
            let pt = self.leaf_pt(nd.first);
            for i in 0..d {
                let comp = t[i] - b[i];
                lhs += comp * comp;
                rhs += (pt[i] - b[i]) * comp;
            }
        }
        lhs >= 2.0 * rhs
    }

    fn do_kmeans_step_with(
        &self,
        k: usize,
        centers: &mut [f64],
        assignment: Option<&mut [i32]>,
        sc: &mut StepScratch,
    ) -> f64 {
        assert!(k <= MAXK);
        let d = self.d;
        if sc.sums.len() < k * d {
            sc.sums.resize(k * d, 0.0);
        }
        let sums = &mut sc.sums[..k * d];
        sums.fill(0.0);
        let mut counts = [0i32; MAXK];
        let mut cand = [0usize; MAXK];
        let mut nc = 0;
        for i in 0..k {
            let bad = centers[i * d..i * d + d]
                .iter()
                .all(|v| v.to_bits() == u64::MAX);
            if !bad {
                cand[nc] = i;
                nc += 1;
            }
        }
        sc.leaves.clear();
        let result = if nc == 2 {
            let (i0, i1) = (cand[0], cand[1]);
            let c0 = &centers[i0 * d..i0 * d + d];
            let c1 = &centers[i1 * d..i1 * d + d];
            let root_in = self.nodes[0].inner;
            if root_in == NONE {
                let st = Step2 {
                    c0,
                    c1,
                    dim_data: &[],
                    lhs: 0.0,
                    idx: [i0, i1],
                };
                self.step2_leaf(0, &st, &mut sc.leaves)
            } else {
                let lhs = fill_step2(c0, c1, &mut sc.dim_data);
                let st = Step2 {
                    c0,
                    c1,
                    dim_data: &sc.dim_data,
                    lhs,
                    idx: [i0, i1],
                };
                let ev = self.eval2_single(root_in as usize, &st);
                self.step2(0, ev, &st, &mut sc.leaves)
            }
        } else {
            self.step_at_node(0, &cand[..nc], centers, &mut sc.leaves)
        };
        let mut asg = assignment;
        for &(node, closest) in &sc.leaves {
            let (node, closest) = (node as usize, closest as usize);
            let nd = &self.nodes[node];
            let dst = &mut sums[closest * d..closest * d + d];
            if nd.inner != NONE {
                let s = self.inner_sum(nd.inner as usize);
                for j in 0..d {
                    dst[j] += s[j];
                }
            } else if nd.num_points == 1 {
                let pt = self.leaf_pt(nd.first);
                for j in 0..d {
                    dst[j] += pt[j];
                }
            } else {
                let pt = self.leaf_pt(nd.first);
                let np = nd.num_points as f64;
                for j in 0..d {
                    dst[j] += pt[j] * np;
                }
            }
            counts[closest] += nd.num_points;
            if let Some(a) = asg.as_deref_mut() {
                let f = nd.first as usize;
                let e = f + nd.num_points as usize;
                for &(_, local) in &self.point_indices[f..e] {
                    a[local as usize] = closest as i32;
                }
            }
        }
        for i in 0..k {
            if counts[i] > 0 {
                let s = 1.0f64 / counts[i] as f64;
                for j in 0..d {
                    centers[i * d + j] = sums[i * d + j] * s;
                }
            } else {
                for j in 0..d {
                    centers[i * d + j] = f64::from_bits(u64::MAX);
                }
            }
        }
        result
    }

    #[inline(always)]
    fn eval2_single(&self, in1: usize, st: &Step2) -> [f64; 4] {
        let (m1, r1) = self.inner_med_rad(in1);
        #[cfg(target_arch = "x86_64")]
        if crate::simd::level() != crate::simd::Level::Scalar {
            return unsafe { eval2_single_avx2(m1, r1, st) };
        }
        let d = self.d;
        let mut e = [0.0f64; 4];
        for j in 0..d {
            let (a, b) = (st.c0[j], st.c1[j]);
            let (m, r) = (m1[j], r1[j]);
            let x0 = m - a;
            let x1 = m - b;
            e[0] += x0 * x0;
            e[1] += x1 * x1;
            let ca = b - a;
            e[2] += if ca > 0.0 {
                (m + r - a) * ca
            } else {
                (m - r - a) * ca
            };
            let cb = a - b;
            e[3] += if cb > 0.0 {
                (m + r - b) * cb
            } else {
                (m - r - b) * cb
            };
        }
        e
    }

    /// k = 2 node tests of two internal nodes in one pass (see Step2).
    #[inline(always)]
    fn eval2_pair(&self, in1: usize, in2: usize, st: &Step2) -> ([f64; 4], [f64; 4]) {
        let (m1, r1) = self.inner_med_rad(in1);
        let (m2, r2) = self.inner_med_rad(in2);
        #[cfg(target_arch = "x86_64")]
        if crate::simd::level() != crate::simd::Level::Scalar {
            return unsafe { eval2_pair_avx2(m1, r1, m2, r2, st) };
        }
        let d = self.d;
        let mut e = [0.0f64; 4];
        let mut f = [0.0f64; 4];
        #[inline(always)]
        fn one(e: &mut [f64; 4], m: f64, r: f64, a: f64, b: f64) {
            let x0 = m - a;
            let x1 = m - b;
            e[0] += x0 * x0;
            e[1] += x1 * x1;
            let ca = b - a;
            e[2] += if ca > 0.0 {
                (m + r - a) * ca
            } else {
                (m - r - a) * ca
            };
            let cb = a - b;
            e[3] += if cb > 0.0 {
                (m + r - b) * cb
            } else {
                (m - r - b) * cb
            };
        }
        for j in 0..d {
            let (a, b) = (st.c0[j], st.c1[j]);
            one(&mut e, m1[j], r1[j], a, b);
            one(&mut f, m2[j], r2[j], a, b);
        }
        (e, f)
    }

    #[inline(always)]
    fn step2_leaf(&self, node: usize, st: &Step2, leaves: &mut Vec<(u32, u32)>) -> f64 {
        let nd = &self.nodes[node];
        let pt = self.leaf_pt(nd.first);
        let (d0, d1) = dist_sq2(pt, st.c0, st.c1);
        let one = d1 < d0;
        let ci = if one { st.idx[1] } else { st.idx[0] };
        leaves.push((node as u32, ci as u32));
        if nd.num_points == 1 {
            if one {
                d1
            } else {
                d0
            }
        } else {
            self.leaf_cost_multi(pt, nd.num_points as f64, if one { st.c1 } else { st.c0 })
        }
    }

    #[inline(always)]
    fn step2_two_leaves(
        &self,
        lo: usize,
        up: usize,
        st: &Step2,
        leaves: &mut Vec<(u32, u32)>,
    ) -> f64 {
        let nd_l = &self.nodes[lo];
        let nd_u = &self.nodes[up];
        let pt_l = self.leaf_pt(nd_l.first);
        let pt_u = self.leaf_pt(nd_u.first);
        let ((dl0, dl1), (du0, du1)) = dist_sq2_pair(pt_l, pt_u, st.c0, st.c1);
        let one_l = dl1 < dl0;
        let one_u = du1 < du0;
        leaves.push((lo as u32, st.idx[one_l as usize] as u32));
        leaves.push((up as u32, st.idx[one_u as usize] as u32));
        let a = if nd_l.num_points == 1 {
            if one_l {
                dl1
            } else {
                dl0
            }
        } else {
            self.leaf_cost_multi(
                pt_l,
                nd_l.num_points as f64,
                if one_l { st.c1 } else { st.c0 },
            )
        };
        let b = if nd_u.num_points == 1 {
            if one_u {
                du1
            } else {
                du0
            }
        } else {
            self.leaf_cost_multi(
                pt_u,
                nd_u.num_points as f64,
                if one_u { st.c1 } else { st.c0 },
            )
        };
        a + b
    }

    /// StepAtNode specialised to two live centres on an internal node; `ev` = eval2 of `node`.
    fn step2(&self, node: usize, ev: [f64; 4], st: &Step2, leaves: &mut Vec<(u32, u32)>) -> f64 {
        let one = ev[1] < ev[0];
        let rhs = if one { ev[3] } else { ev[2] };
        if !(st.lhs >= 2.0 * rhs) {
            let nd = &self.nodes[node];
            let (lo, up) = (nd.lower as usize, nd.upper as usize);
            let lo_in = self.nodes[lo].inner;
            let up_in = self.nodes[up].inner;
            return match (lo_in != NONE, up_in != NONE) {
                (true, true) => {
                    let (el, eu) = self.eval2_pair(lo_in as usize, up_in as usize, st);
                    let a = self.step2(lo, el, st, leaves);
                    let b = self.step2(up, eu, st, leaves);
                    a + b
                }
                (false, true) => {
                    let a = self.step2_leaf(lo, st, leaves);
                    let eu = self.eval2_single(up_in as usize, st);
                    let b = self.step2(up, eu, st, leaves);
                    a + b
                }
                (true, false) => {
                    let el = self.eval2_single(lo_in as usize, st);
                    let a = self.step2(lo, el, st, leaves);
                    let b = self.step2_leaf(up, st, leaves);
                    a + b
                }
                (false, false) => self.step2_two_leaves(lo, up, st, leaves),
            };
        }
        let (ci, c) = if one {
            (st.idx[1], st.c1)
        } else {
            (st.idx[0], st.c0)
        };
        leaves.push((node as u32, ci as u32));
        self.node_cost_inner(node, c)
    }

    fn step_at_node(
        &self,
        node: usize,
        cand: &[usize],
        centers: &[f64],
        leaves: &mut Vec<(u32, u32)>,
    ) -> f64 {
        let d = self.d;
        let nd = &self.nodes[node];
        let med = if nd.inner != NONE {
            self.inner_med_rad(nd.inner as usize).0
        } else {
            self.leaf_pt(nd.first)
        };
        let c0 = cand[0];
        let mut min_d;
        let mut closest = c0;
        let mut ci = 1;
        if cand.len() >= 2 {
            let c1 = cand[1];
            let (a, b) = dist_sq2(med, &centers[c0 * d..], &centers[c1 * d..]);
            min_d = a;
            if b < min_d {
                min_d = b;
                closest = c1;
            }
            ci = 2;
        } else {
            min_d = dist_sq(med, &centers[c0 * d..c0 * d + d]);
        }
        for &c in &cand[ci..] {
            let ds = dist_sq(med, &centers[c * d..c * d + d]);
            if ds < min_d {
                min_d = ds;
                closest = c;
            }
        }
        if nd.lower != NONE {
            let mut newc = [0usize; MAXK];
            let mut nn = 0;
            for &c in cand {
                if !self.should_be_pruned(node, centers, closest, c) {
                    newc[nn] = c;
                    nn += 1;
                }
            }
            if nn > 1 {
                let (lo, up) = (nd.lower as usize, nd.upper as usize);
                let newc = &newc[..nn];
                let a = self.step_at_node(lo, newc, centers, leaves);
                let b = self.step_at_node(up, newc, centers, leaves);
                return a + b;
            }
        }
        leaves.push((node as u32, closest as u32));
        self.node_cost(node, &centers[closest * d..closest * d + d])
    }

    fn set_cluster_index(&mut self, node: usize, v: i32) {
        self.nodes[node].kmpp_idx = v;
        let (lo, up) = (self.nodes[node].lower, self.nodes[node].upper);
        if lo != NONE {
            self.set_cluster_index(lo as usize, v);
            self.set_cluster_index(up as usize, v);
        }
    }

    /// dist[i] = |point(point_indices[start + i]) - c|^2 (parallel for large ranges).
    fn fill_dist(&self, dist: &mut [f64], start: usize, c: &[f64]) {
        let fill = |chunk: &mut [f64], off: usize| {
            let mut i = 0;
            while i + 4 <= chunk.len() {
                let g = |k: usize| self.pt(self.point_indices[off + i + k].0);
                let r = dist_sq4([g(0), g(1), g(2), g(3)], c);
                chunk[i..i + 4].copy_from_slice(&r);
                i += 4;
            }
            while i < chunk.len() {
                chunk[i] = dist_sq(self.pt(self.point_indices[off + i].0), c);
                i += 1;
            }
        };
        if dist.len() * self.d >= 1 << 16 {
            const CH: usize = 256;
            dist.par_chunks_mut(CH)
                .enumerate()
                .for_each(|(ci, ch)| fill(ch, start + ci * CH));
        } else {
            fill(dist, start);
        }
    }

    pub fn seed_kmeans_pp(
        &mut self,
        rng: &mut GlibcRand,
        k: usize,
        centers: &mut [f64],
        dist: &mut [f64],
    ) -> f64 {
        let d = self.d;
        let n = self.n;
        let dist = &mut dist[..n];
        self.set_cluster_index(0, 0);
        let mut i = get_random(rng, n as i32) as usize;
        let p = self.point_indices[i].0;
        centers[0..d].copy_from_slice(self.pt(p));
        self.fill_dist(dist, 0, &centers[0..d]);
        let mut total_cost = 0.0f64;
        for &v in dist.iter() {
            total_cost += v;
        }
        for new_cluster in 1..k {
            loop {
                let cutoff = (rng.rand() as f64 / RAND_MAX as f64) * total_cost;
                let mut cur = 0.0f64;
                i = 0;
                while i < n {
                    cur += dist[i];
                    if cur >= cutoff {
                        break;
                    }
                    i += 1;
                }
                if i < n {
                    break;
                }
            }
            let p = self.point_indices[i].0;
            centers[new_cluster * d..new_cluster * d + d].copy_from_slice(self.pt(p));
            total_cost = self.kmpp_update(0, new_cluster, centers, dist);
        }
        total_cost
    }

    fn kmpp_update(
        &mut self,
        node: usize,
        new_cluster: usize,
        centers: &[f64],
        dist: &mut [f64],
    ) -> f64 {
        let d = self.d;
        let ci = self.nodes[node].kmpp_idx;
        if ci >= 0 {
            let ci = ci as usize;
            if self.should_be_pruned(node, centers, ci, new_cluster) {
                return self.node_cost(node, &centers[ci * d..ci * d + d]);
            }
            if self.should_be_pruned(node, centers, new_cluster, ci) {
                self.set_cluster_index(node, new_cluster as i32);
                let (f, np) = (
                    self.nodes[node].first as usize,
                    self.nodes[node].num_points as usize,
                );
                let c = &centers[new_cluster * d..new_cluster * d + d];
                self.fill_dist(&mut dist[f..f + np], f, c);
                return self.node_cost(node, c);
            }
            if self.nodes[node].lower == NONE {
                return self.node_cost(node, &centers[ci * d..ci * d + d]);
            }
        }
        let (lo, up) = (
            self.nodes[node].lower as usize,
            self.nodes[node].upper as usize,
        );
        let cost = self.kmpp_update(lo, new_cluster, centers, dist)
            + self.kmpp_update(up, new_cluster, centers, dist);
        let i1 = self.nodes[lo].kmpp_idx;
        let i2 = self.nodes[up].kmpp_idx;
        self.nodes[node].kmpp_idx = if i1 == i2 && i1 != -1 { i1 } else { -1 };
        cost
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval2_single_avx2(m1: &[f64], r1: &[f64], st: &Step2) -> [f64; 4] {
    use std::arch::x86_64::*;
    let d = st.dim_data.len();
    let (m1, r1) = (&m1[..d], &r1[..d]);
    let mut e = _mm256_setzero_pd();
    for j in 0..d {
        let ent = &st.dim_data[j];
        let b = _mm256_loadu_pd(ent[0].as_ptr());
        let s = _mm256_loadu_pd(ent[1].as_ptr());
        let c = _mm256_loadu_pd(ent[2].as_ptr());
        let u1 = _mm256_add_pd(
            _mm256_set1_pd(m1[j]),
            _mm256_mul_pd(s, _mm256_set1_pd(r1[j])),
        );
        let p1 = _mm256_sub_pd(u1, b);
        e = _mm256_add_pd(e, _mm256_mul_pd(p1, _mm256_blend_pd::<0b1100>(p1, c)));
    }
    let mut oe = [0.0f64; 4];
    _mm256_storeu_pd(oe.as_mut_ptr(), e);
    oe
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval2_pair_avx2(
    m1: &[f64],
    r1: &[f64],
    m2: &[f64],
    r2: &[f64],
    st: &Step2,
) -> ([f64; 4], [f64; 4]) {
    use std::arch::x86_64::*;
    let d = st.dim_data.len();
    let (m1, r1, m2, r2) = (&m1[..d], &r1[..d], &m2[..d], &r2[..d]);
    let mut e = _mm256_setzero_pd();
    let mut f = _mm256_setzero_pd();
    for j in 0..d {
        let ent = &st.dim_data[j];
        let b = _mm256_loadu_pd(ent[0].as_ptr());
        let s = _mm256_loadu_pd(ent[1].as_ptr());
        let c = _mm256_loadu_pd(ent[2].as_ptr());
        let u1 = _mm256_add_pd(
            _mm256_set1_pd(m1[j]),
            _mm256_mul_pd(s, _mm256_set1_pd(r1[j])),
        );
        let u2 = _mm256_add_pd(
            _mm256_set1_pd(m2[j]),
            _mm256_mul_pd(s, _mm256_set1_pd(r2[j])),
        );
        let p1 = _mm256_sub_pd(u1, b);
        let p2 = _mm256_sub_pd(u2, b);
        e = _mm256_add_pd(e, _mm256_mul_pd(p1, _mm256_blend_pd::<0b1100>(p1, c)));
        f = _mm256_add_pd(f, _mm256_mul_pd(p2, _mm256_blend_pd::<0b1100>(p2, c)));
    }
    let (mut oe, mut of) = ([0.0f64; 4], [0.0f64; 4]);
    _mm256_storeu_pd(oe.as_mut_ptr(), e);
    _mm256_storeu_pd(of.as_mut_ptr(), f);
    (oe, of)
}

/// RunKMeansPlusPlus over indexed points `points[members[i]*d..]` using caller-owned `nodes`
/// (`>= 2*m - 1`) and `slab` (`>= 3*(m - 1)*d`) slices.
#[allow(clippy::too_many_arguments)]
pub fn run_kmeans_pp_slab(
    rng: &mut GlibcRand,
    members: &[usize],
    k: usize,
    d: usize,
    points: &[f64],
    attempts: usize,
    nodes: &mut [KmNode],
    slab: &mut [f64],
    ret_centers: &mut [f64],
    ret_assignment: &mut [i32],
) -> f64 {
    let n = members.len();
    let mut tree = KmTree::new(members, d, points, nodes, slab);
    let mut dist = vec![0.0f64; n];
    let seeds: Vec<Vec<f64>> = (0..attempts)
        .map(|_| {
            let mut c = vec![0.0f64; k * d];
            tree.seed_kmeans_pp(rng, k, &mut c, &mut dist);
            c
        })
        .collect();
    drop(dist);
    let tree = &tree;
    let refine = |sc: &mut StepScratch, mut centers: Vec<f64>| -> (f64, Vec<f64>) {
        let eps = 1e-8f64;
        let mut old_cost = 0.0f64;
        let mut iteration = 0;
        loop {
            let new_cost = tree.do_kmeans_step_with(k, &mut centers, None, sc);
            let done = iteration > 0 && new_cost >= (1.0 - eps) * old_cost;
            old_cost = new_cost;
            iteration += 1;
            if done {
                break;
            }
        }
        (old_cost, centers)
    };
    let mut sc_final = StepScratch::default();
    let results: Vec<(f64, Vec<f64>)> = if n * d >= 4096 {
        seeds
            .into_par_iter()
            .map_init(StepScratch::default, refine)
            .collect()
    } else {
        seeds
            .into_iter()
            .map(|c| refine(&mut sc_final, c))
            .collect()
    };
    let mut best = 0;
    for (a, r) in results.iter().enumerate() {
        if r.0 < results[best].0 {
            best = a;
        }
    }
    let (min_cost, mut centers) = results.into_iter().nth(best).unwrap();
    tree.do_kmeans_step_with(k, &mut centers, Some(ret_assignment), &mut sc_final);
    ret_centers[..k * d].copy_from_slice(&centers);
    min_cost
}

/// RunKMeansPlusPlus on a contiguous `n * d` array.
#[allow(clippy::too_many_arguments)]
pub fn run_kmeans_pp(
    rng: &mut GlibcRand,
    n: usize,
    k: usize,
    d: usize,
    points: &[f64],
    attempts: usize,
    ret_centers: &mut [f64],
    ret_assignment: &mut [i32],
) -> f64 {
    let members: Vec<usize> = (0..n).collect();
    let mut nodes = vec![KmNode::default(); 2 * n - 1];
    let mut slab = vec![0.0f64; 3 * n.saturating_sub(1) * d];
    run_kmeans_pp_slab(
        rng,
        &members,
        k,
        d,
        points,
        attempts,
        &mut nodes,
        &mut slab,
        ret_centers,
        ret_assignment,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slab_indexed_matches_dense_with_duplicates() {
        let d = 17;
        let total = 180;
        let mut pts = vec![0.0f64; total * d];
        for i in 0..total {
            // inject identical-point clusters so np > 1 leaves are exercised
            let src = if i % 7 == 0 { i - (i % 14) } else { i };
            for j in 0..d {
                pts[i * d + j] = ((src * 13 + j * 31) % 97) as f64 / 97.0;
            }
        }
        let members: Vec<usize> = (0..total).filter(|i| i % 3 != 1).collect();
        let m = members.len();
        let mut dense = vec![0.0f64; m * d];
        for (k, &o) in members.iter().enumerate() {
            dense[k * d..k * d + d].copy_from_slice(&pts[o * d..o * d + d]);
        }
        let mut r1 = GlibcRand::new(1);
        let mut r2 = GlibcRand::new(1);
        let mut c1 = vec![0.0f64; 2 * d];
        let mut c2 = vec![0.0f64; 2 * d];
        let mut a1 = vec![0i32; m];
        let mut a2 = vec![0i32; m];
        let mut nodes = vec![KmNode::default(); 2 * m - 1];
        let mut slab = vec![0.0f64; 3 * (m - 1) * d];
        let cost1 = run_kmeans_pp_slab(
            &mut r1, &members, 2, d, &pts, 10, &mut nodes, &mut slab, &mut c1, &mut a1,
        );
        let cost2 = run_kmeans_pp(&mut r2, m, 2, d, &dense, 10, &mut c2, &mut a2);
        assert_eq!(cost1.to_bits(), cost2.to_bits());
        assert_eq!(a1, a2);
        for (x, y) in c1.iter().zip(&c2) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
        assert_eq!(r1, r2);
    }

    #[test]
    fn all_identical_points_root_leaf() {
        let d = 8;
        let n = 10;
        let pts: Vec<f64> = (0..n).flat_map(|_| [0.1f64; 8]).collect();
        let mut rng = GlibcRand::new(1);
        let mut c = vec![0.0f64; 2 * d];
        let mut a = vec![0i32; n];
        let cost = run_kmeans_pp(&mut rng, n, 2, d, &pts, 3, &mut c, &mut a);
        assert!(cost >= 0.0 && cost < 1e-28);
    }
}
