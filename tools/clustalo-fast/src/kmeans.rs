//! k-means++ on a kd-tree (Arthur & Vassilvitskii "kmpp" code bundled with Clustal Omega).
//! Operation order follows KmTree.cpp / KMeans.cpp exactly, including the shared glibc
//! `rand()` stream, so the bisecting k-means in mBed yields the same clusters.
//!
//! Performance notes: node data lives in flat arrays; every floating-point reduction keeps the
//! reference summation order, but independent reductions are interleaved to hide FP latency.

use crate::rng::{GlibcRand, RAND_MAX};
use rayon::prelude::*;

const NONE: u32 = u32::MAX;
const MAXK: usize = 8;

pub struct KmTree<'a> {
    n: usize,
    d: usize,
    points: &'a [f64],
    // per node
    num_points: Vec<i32>,
    first: Vec<i32>,
    lower: Vec<u32>,
    upper: Vec<u32>,
    opt_cost: Vec<f64>,
    kmpp_idx: Vec<i32>,
    // per node, d values each
    median: Vec<f64>,
    radius: Vec<f64>,
    sum: Vec<f64>,
    /// sum / num_points (exactly the quotient GetNodeCost forms on the fly)
    mean: Vec<f64>,
    point_indices: Vec<i32>,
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

/// Per-step constants of the k = 2 node test, one [f64; 4] per dimension with lanes
/// [dist to c0, dist to c1, rhs(best=c0, test=c1), rhs(best=c1, test=c0)]:
/// lane value per dimension = (m + s*r - best) * q, q = (m + s*r - best) on lanes 0/1, comp on 2/3.
struct Step2<'c> {
    c0: &'c [f64],
    c1: &'c [f64],
    best: Vec<[f64; 4]>,
    sgn: Vec<[f64; 4]>,
    comp: Vec<[f64; 4]>,
    lhs: f64,
    idx: [usize; 2],
}

impl<'c> Step2<'c> {
    fn new(c0: &'c [f64], c1: &'c [f64], idx: [usize; 2]) -> Step2<'c> {
        let d = c0.len();
        let (mut best, mut sgn, mut comp) = (
            Vec::with_capacity(d),
            Vec::with_capacity(d),
            Vec::with_capacity(d),
        );
        // |test - best|^2 of ShouldBePruned does not depend on the node, and is the same value
        // for either centre being best ((-x)*(-x) == x*x)
        let mut lhs = 0.0f64;
        for j in 0..d {
            let (a, b) = (c0[j], c1[j]);
            let (ca, cb) = (b - a, a - b);
            lhs += ca * ca;
            best.push([a, b, a, b]);
            // m + r when comp > 0, else m - r (exact: 1*r == r, m + (-r) == m - r);
            // lanes 0/1 use m + 0*r == m (only the sign of a zero can differ, and it is squared)
            sgn.push([
                0.0,
                0.0,
                if ca > 0.0 { 1.0 } else { -1.0 },
                if cb > 0.0 { 1.0 } else { -1.0 },
            ]);
            comp.push([0.0, 0.0, ca, cb]);
        }
        Step2 {
            c0,
            c1,
            best,
            sgn,
            comp,
            lhs,
            idx,
        }
    }
}

/// GetRandom(n) from KmUtils.h: int u = rand()*RAND_MAX + rand(); ((u % n) + n) % n
pub fn get_random(rng: &mut GlibcRand, n: i32) -> i32 {
    let a = rng.rand();
    let b = rng.rand();
    let u = a.wrapping_mul(RAND_MAX).wrapping_add(b);
    ((u % n) + n) % n
}

impl<'a> KmTree<'a> {
    pub fn new(n: usize, d: usize, points: &'a [f64]) -> KmTree<'a> {
        let nn = 2 * n;
        let mut t = KmTree {
            n,
            d,
            points,
            num_points: Vec::with_capacity(nn),
            first: Vec::with_capacity(nn),
            lower: Vec::with_capacity(nn),
            upper: Vec::with_capacity(nn),
            opt_cost: Vec::with_capacity(nn),
            kmpp_idx: Vec::with_capacity(nn),
            median: Vec::with_capacity(nn * d),
            radius: Vec::with_capacity(nn * d),
            sum: Vec::with_capacity(nn * d),
            mean: Vec::new(),
            point_indices: (0..n as i32).collect(),
        };
        let mut b1 = vec![0.0f64; d];
        let mut b2 = vec![0.0f64; d];
        t.build_nodes(0, n as i32 - 1, &mut b1, &mut b2);
        let nodes = t.num_points.len();
        let mut mean = vec![0.0f64; nodes * d];
        for (k, m) in mean.chunks_mut(d).enumerate() {
            let np = t.num_points[k] as f64;
            let s = &t.sum[k * d..k * d + d];
            for i in 0..d {
                m[i] = s[i] / np;
            }
        }
        t.mean = mean;
        t
    }

    #[inline(always)]
    fn pt(&self, idx: i32) -> &[f64] {
        let o = idx as usize * self.d;
        &self.points[o..o + self.d]
    }

    #[inline(always)]
    fn row(v: &[f64], node: usize, d: usize) -> &[f64] {
        &v[node * d..node * d + d]
    }

    /// GetNodeCost with the node mean precomputed (same quotient bits as sum[i]/np).
    #[inline(always)]
    fn node_cost(&self, node: usize, center: &[f64]) -> f64 {
        let np = self.num_points[node] as f64;
        self.opt_cost[node] + np * dist_sq(Self::row(&self.mean, node, self.d), center)
    }

    /// GetNodeCost during construction (mean not yet available).
    fn node_cost_build(&self, node: usize, center: &[f64]) -> f64 {
        let d = self.d;
        let np = self.num_points[node] as f64;
        let s = Self::row(&self.sum, node, d);
        let mut ds = 0.0f64;
        for i in 0..d {
            let x = (s[i] / np) - center[i];
            ds += x * x;
        }
        self.opt_cost[node] + np * ds
    }

    fn push_node(&mut self, first_index: i32, last_index: i32) -> usize {
        let d = self.d;
        let id = self.num_points.len();
        self.num_points.push(last_index - first_index + 1);
        self.first.push(first_index);
        self.lower.push(NONE);
        self.upper.push(NONE);
        self.opt_cost.push(0.0);
        self.kmpp_idx.push(0);
        self.median.resize((id + 1) * d, 0.0);
        self.radius.resize((id + 1) * d, 0.0);
        self.sum.resize((id + 1) * d, 0.0);
        id
    }

    fn build_nodes(
        &mut self,
        first_index: i32,
        last_index: i32,
        b1: &mut [f64],
        b2: &mut [f64],
    ) -> u32 {
        let d = self.d;
        let id = self.push_node(first_index, last_index);
        let first_pt = self.point_indices[first_index as usize];
        b1.copy_from_slice(self.pt(first_pt));
        b2.copy_from_slice(self.pt(first_pt));
        for i in (first_index + 1)..=last_index {
            let p = self.point_indices[i as usize] as usize * d;
            let c = &self.points[p..p + d];
            // coordinates are finite distances, so min/max equal the reference's compares
            for ((lo, hi), &v) in b1.iter_mut().zip(b2.iter_mut()).zip(c) {
                *lo = lo.min(v);
                *hi = hi.max(v);
            }
        }
        let mut max_radius = -1.0f64;
        let mut split_d: usize = 0;
        {
            let med = &mut self.median[id * d..id * d + d];
            let rad = &mut self.radius[id * d..id * d + d];
            for j in 0..d {
                med[j] = (b1[j] + b2[j]) / 2.0;
                rad[j] = (b2[j] - b1[j]) / 2.0;
                if rad[j] > max_radius {
                    max_radius = rad[j];
                    split_d = j;
                }
            }
        }
        if max_radius == 0.0 {
            let o = first_pt as usize * d;
            let mult = last_index != first_index;
            let s = (last_index - first_index + 1) as f64;
            for j in 0..d {
                let v = self.points[o + j];
                self.sum[id * d + j] = if mult { v * s } else { v };
            }
            self.opt_cost[id] = 0.0;
            return id as u32;
        }
        let split_pos = self.median[id * d + split_d];
        let (mut i1, mut i2, mut size1) = (first_index, last_index, 0i32);
        while i1 <= i2 {
            let mut g1 =
                self.points[self.point_indices[i1 as usize] as usize * d + split_d] < split_pos;
            let mut g2 =
                self.points[self.point_indices[i2 as usize] as usize * d + split_d] >= split_pos;
            if !g1 && !g2 {
                self.point_indices.swap(i1 as usize, i2 as usize);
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
        assert!(size1 >= 1 && size1 <= last_index - first_index);
        let lo = self.build_nodes(first_index, first_index + size1 - 1, b1, b2) as usize;
        let up = self.build_nodes(first_index + size1, last_index, b1, b2) as usize;
        let np = self.num_points[id] as f64;
        let inv = 1.0f64 / np;
        let mut center = vec![0.0f64; d];
        for j in 0..d {
            let s = self.sum[lo * d + j] + self.sum[up * d + j];
            self.sum[id * d + j] = s;
            center[j] = s * inv;
        }
        self.lower[id] = lo as u32;
        self.upper[id] = up as u32;
        let c = self.node_cost_build(lo, &center) + self.node_cost_build(up, &center);
        self.opt_cost[id] = c;
        id as u32
    }

    #[inline(always)]
    fn should_be_pruned(&self, node: usize, centers: &[f64], best: usize, test: usize) -> bool {
        if best == test {
            return false;
        }
        let d = self.d;
        let med = Self::row(&self.median, node, d);
        let rad = Self::row(&self.radius, node, d);
        let b = &centers[best * d..best * d + d];
        let t = &centers[test * d..test * d + d];
        let (mut lhs, mut rhs) = (0.0f64, 0.0f64);
        for i in 0..d {
            let comp = t[i] - b[i];
            lhs += comp * comp;
            if comp > 0.0 {
                rhs += (med[i] + rad[i] - b[i]) * comp;
            } else {
                rhs += (med[i] - rad[i] - b[i]) * comp;
            }
        }
        lhs >= 2.0 * rhs
    }

    pub fn do_kmeans_step(
        &self,
        k: usize,
        centers: &mut [f64],
        assignment: Option<&mut [i32]>,
    ) -> f64 {
        assert!(k <= MAXK);
        let d = self.d;
        let mut sums = vec![0.0f64; k * d];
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
        // Traversal decisions only read the centres: collect the (node, closest) leaves, then
        // accumulate them in DFS order (the reference's summation order).
        let mut leaves = Vec::with_capacity(64);
        let result = if nc == 2 {
            let (i0, i1) = (cand[0], cand[1]);
            let st = Step2::new(
                &centers[i0 * d..i0 * d + d],
                &centers[i1 * d..i1 * d + d],
                [i0, i1],
            );
            let ev = self.eval2_pair(0, 0, &st).0;
            self.step2(0, ev, &st, &mut leaves)
        } else {
            self.step_at_node(0, &cand[..nc], centers, &mut leaves)
        };
        let mut asg = assignment;
        for &(node, closest) in &leaves {
            let (node, closest) = (node as usize, closest as usize);
            let s = Self::row(&self.sum, node, d);
            let dst = &mut sums[closest * d..closest * d + d];
            for j in 0..d {
                dst[j] += s[j];
            }
            counts[closest] += self.num_points[node];
            if let Some(a) = asg.as_deref_mut() {
                let f = self.first[node];
                for i in f..f + self.num_points[node] {
                    a[self.point_indices[i as usize] as usize] = closest as i32;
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

    /// k = 2 node tests of two nodes in one pass (see Step2). Every lane is an independent
    /// in-order reduction with separately rounded products, identical to the scalar loops.
    #[inline(always)]
    fn eval2_pair(&self, n1: usize, n2: usize, st: &Step2) -> ([f64; 4], [f64; 4]) {
        let d = self.d;
        let (m1, r1) = (
            Self::row(&self.median, n1, d),
            Self::row(&self.radius, n1, d),
        );
        let (m2, r2) = (
            Self::row(&self.median, n2, d),
            Self::row(&self.radius, n2, d),
        );
        #[cfg(target_arch = "x86_64")]
        if crate::simd::level() != crate::simd::Level::Scalar {
            return unsafe { eval2_pair_avx2(m1, r1, m2, r2, st) };
        }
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

    /// StepAtNode specialised to two live centres (bisecting k-means); `ev` = eval2 of `node`.
    fn step2(&self, node: usize, ev: [f64; 4], st: &Step2, leaves: &mut Vec<(u32, u32)>) -> f64 {
        let one = ev[1] < ev[0];
        if self.lower[node] != NONE {
            let rhs = if one { ev[3] } else { ev[2] };
            if !(st.lhs >= 2.0 * rhs) {
                let (lo, up) = (self.lower[node] as usize, self.upper[node] as usize);
                let (el, eu) = self.eval2_pair(lo, up, st);
                let a = self.step2(lo, el, st, leaves);
                let b = self.step2(up, eu, st, leaves);
                return a + b;
            }
        }
        let (ci, c) = if one {
            (st.idx[1], st.c1)
        } else {
            (st.idx[0], st.c0)
        };
        leaves.push((node as u32, ci as u32));
        self.node_cost(node, c)
    }

    fn step_at_node(
        &self,
        node: usize,
        cand: &[usize],
        centers: &[f64],
        leaves: &mut Vec<(u32, u32)>,
    ) -> f64 {
        let d = self.d;
        let med = Self::row(&self.median, node, d);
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
        if self.lower[node] != NONE {
            let mut newc = [0usize; MAXK];
            let mut nn = 0;
            for &c in cand {
                if !self.should_be_pruned(node, centers, closest, c) {
                    newc[nn] = c;
                    nn += 1;
                }
            }
            if nn > 1 {
                let (lo, up) = (self.lower[node] as usize, self.upper[node] as usize);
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
        self.kmpp_idx[node] = v;
        let (lo, up) = (self.lower[node], self.upper[node]);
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
                let g = |k: usize| self.pt(self.point_indices[off + i + k]);
                let r = dist_sq4([g(0), g(1), g(2), g(3)], c);
                chunk[i..i + 4].copy_from_slice(&r);
                i += 4;
            }
            while i < chunk.len() {
                chunk[i] = dist_sq(self.pt(self.point_indices[off + i]), c);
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

    pub fn seed_kmeans_pp(&mut self, rng: &mut GlibcRand, k: usize, centers: &mut [f64]) -> f64 {
        let d = self.d;
        let n = self.n;
        let mut dist = vec![0.0f64; n];
        self.set_cluster_index(0, 0);
        let mut i = get_random(rng, n as i32) as usize;
        let p = self.point_indices[i];
        centers[0..d].copy_from_slice(self.pt(p));
        self.fill_dist(&mut dist, 0, &centers[0..d]);
        let mut total_cost = 0.0f64;
        for &v in &dist {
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
            let p = self.point_indices[i] as usize * d;
            centers[new_cluster * d..new_cluster * d + d].copy_from_slice(&self.points[p..p + d]);
            total_cost = self.kmpp_update(0, new_cluster, centers, &mut dist);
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
        let ci = self.kmpp_idx[node];
        if ci >= 0 {
            let ci = ci as usize;
            if self.should_be_pruned(node, centers, ci, new_cluster) {
                return self.node_cost(node, &centers[ci * d..ci * d + d]);
            }
            if self.should_be_pruned(node, centers, new_cluster, ci) {
                self.set_cluster_index(node, new_cluster as i32);
                let (f, np) = (self.first[node] as usize, self.num_points[node] as usize);
                let c = &centers[new_cluster * d..new_cluster * d + d];
                self.fill_dist(&mut dist[f..f + np], f, c);
                return self.node_cost(node, c);
            }
            if self.lower[node] == NONE {
                return self.node_cost(node, &centers[ci * d..ci * d + d]);
            }
        }
        let (lo, up) = (self.lower[node] as usize, self.upper[node] as usize);
        let cost = self.kmpp_update(lo, new_cluster, centers, dist)
            + self.kmpp_update(up, new_cluster, centers, dist);
        let i1 = self.kmpp_idx[lo];
        let i2 = self.kmpp_idx[up];
        self.kmpp_idx[node] = if i1 == i2 && i1 != -1 { i1 } else { -1 };
        cost
    }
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
    let d = st.best.len();
    let (m1, r1, m2, r2) = (&m1[..d], &r1[..d], &m2[..d], &r2[..d]);
    let mut e = _mm256_setzero_pd();
    let mut f = _mm256_setzero_pd();
    for j in 0..d {
        let b = _mm256_loadu_pd(st.best[j].as_ptr());
        let s = _mm256_loadu_pd(st.sgn[j].as_ptr());
        let c = _mm256_loadu_pd(st.comp[j].as_ptr());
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

/// RunKMeansPlusPlus: returns min cost; fills centers (k*d) and assignment (n).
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
    let mut tree = KmTree::new(n, d, points);
    // Seeding consumes the shared rand() stream and must stay sequential; the Lloyd refinement
    // that follows is deterministic and read-only on the tree, so attempts run in parallel and the
    // first attempt with the strictly lowest cost wins (identical to the sequential loop).
    let seeds: Vec<Vec<f64>> = (0..attempts)
        .map(|_| {
            let mut c = vec![0.0f64; k * d];
            tree.seed_kmeans_pp(rng, k, &mut c);
            c
        })
        .collect();
    let tree = &tree;
    let refine = |mut centers: Vec<f64>| -> (f64, Vec<f64>) {
        let eps = 1e-8f64;
        let mut old_cost = 0.0f64;
        let mut iteration = 0;
        loop {
            let new_cost = tree.do_kmeans_step(k, &mut centers, None);
            let done = iteration > 0 && new_cost >= (1.0 - eps) * old_cost;
            old_cost = new_cost;
            iteration += 1;
            if done {
                break;
            }
        }
        (old_cost, centers)
    };
    let results: Vec<(f64, Vec<f64>)> = if n * d >= 4096 {
        seeds.into_par_iter().map(refine).collect()
    } else {
        seeds.into_iter().map(refine).collect()
    };
    let mut best = 0;
    for (a, r) in results.iter().enumerate() {
        if r.0 < results[best].0 {
            best = a;
        }
    }
    let (min_cost, mut centers) = results.into_iter().nth(best).unwrap();
    tree.do_kmeans_step(k, &mut centers, Some(ret_assignment));
    ret_centers[..k * d].copy_from_slice(&centers);
    min_cost
}
