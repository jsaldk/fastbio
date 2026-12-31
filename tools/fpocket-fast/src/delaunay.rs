//! Incremental Bowyer–Watson 3D Delaunay tetrahedralization on integer
//! coordinates with exact predicates (no external geometry library).
//!
//! The triangulation is seeded with a huge bounding tetrahedron; tetrahedra that
//! touch a bounding vertex are discarded at the end. Only tetrahedra whose
//! circumsphere reaches the bounding vertices (radius of millions of Angstrom)
//! can be lost, which is irrelevant for alpha spheres and convex hull volumes.

use crate::predicates::{insphere_f64, orient3d, orient3d_f64};

const NONE: u32 = u32::MAX;
/// Bounding tetrahedron half-size in grid units (2^42 micro-Angstrom ~ 4.4e6 A).
const BIG: i64 = 1 << 42;

pub struct Tetrahedralization {
    /// Finite tetrahedra, positively oriented (orient3d > 0), vertex indices into
    /// the input slice.
    pub tets: Vec<[u32; 4]>,
}

struct Mesh {
    pts: Vec<[i64; 3]>,
    pts_f: Vec<[f64; 3]>,
    v: Vec<[u32; 4]>,
    nb: Vec<[u32; 4]>,
    alive: Vec<bool>,
    free: Vec<u32>,
    mark: Vec<u32>,
    epoch: u32,
    rng: u32,
}

impl Mesh {
    #[inline(always)]
    fn p(&self, i: u32) -> &[i64; 3] {
        &self.pts[i as usize]
    }
    #[inline(always)]
    fn pf(&self, i: u32) -> &[f64; 3] {
        &self.pts_f[i as usize]
    }

    fn alloc(&mut self, v: [u32; 4], nb: [u32; 4]) -> u32 {
        if let Some(t) = self.free.pop() {
            self.v[t as usize] = v;
            self.nb[t as usize] = nb;
            self.alive[t as usize] = true;
            t
        } else {
            self.v.push(v);
            self.nb.push(nb);
            self.alive.push(true);
            self.mark.push(0);
            (self.v.len() - 1) as u32
        }
    }

    #[inline(always)]
    fn next_rand(&mut self) -> u32 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng = x;
        x
    }

    fn locate(&mut self, qi: &[i64; 3], qf: &[f64; 3], start: u32) -> u32 {
        let mut t = start;
        let mut prev = NONE;
        let mut guard = 0usize;
        'walk: loop {
            guard += 1;
            if guard > 50_000_000 {
                panic!("delaunay: point location did not terminate");
            }
            let tv = self.v[t as usize];
            let tnb = self.nb[t as usize];
            let r = (self.next_rand() & 3) as usize;
            let pf = [
                self.pf(tv[0]),
                self.pf(tv[1]),
                self.pf(tv[2]),
                self.pf(tv[3]),
            ];
            let pi = [self.p(tv[0]), self.p(tv[1]), self.p(tv[2]), self.p(tv[3])];
            for k in 0..4 {
                let i = (r + k) & 3;
                let nt = tnb[i];
                if nt == prev {
                    continue;
                }
                let mut cf = pf;
                let mut ci = pi;
                cf[i] = qf;
                ci[i] = qi;
                if orient3d_f64(cf[0], cf[1], cf[2], cf[3], ci[0], ci[1], ci[2], ci[3]) < 0 {
                    debug_assert!(nt != NONE);
                    prev = t;
                    t = nt;
                    continue 'walk;
                }
            }
            return t;
        }
    }

    /// Inserts point `pi`; returns a tetrahedron incident to the new vertex, or
    /// None when the point duplicates an existing vertex.
    fn insert(
        &mut self,
        pi: u32,
        start: u32,
        cavity: &mut Vec<u32>,
        boundary: &mut Vec<(u32, u8, u32)>,
        link_tab: &mut Vec<(u64, u32, u8)>,
        link_used: &mut Vec<usize>,
    ) -> Option<u32> {
        let q = *self.p(pi);
        let qf = *self.pf(pi);
        let t0 = self.locate(&q, &qf, start);
        for &w in self.v[t0 as usize].iter() {
            if *self.p(w) == q {
                return None;
            }
        }
        self.epoch = self.epoch.wrapping_add(2);
        if self.epoch < 2 {
            for m in self.mark.iter_mut() {
                *m = 0;
            }
            self.epoch = 2;
        }
        let conflict = self.epoch;
        let clean = self.epoch + 1;
        cavity.clear();
        boundary.clear();
        cavity.push(t0);
        self.mark[t0 as usize] = conflict;
        let mut head = 0;
        while head < cavity.len() {
            let t = cavity[head];
            head += 1;
            let nbs = self.nb[t as usize];
            for i in 0..4u8 {
                let n = nbs[i as usize];
                if n == NONE {
                    boundary.push((t, i, NONE));
                    continue;
                }
                let m = self.mark[n as usize];
                if m == conflict {
                    continue;
                }
                if m == clean {
                    boundary.push((t, i, n));
                    continue;
                }
                let nv = self.v[n as usize];
                if insphere_f64(
                    self.pf(nv[0]),
                    self.pf(nv[1]),
                    self.pf(nv[2]),
                    self.pf(nv[3]),
                    &qf,
                    self.p(nv[0]),
                    self.p(nv[1]),
                    self.p(nv[2]),
                    self.p(nv[3]),
                    &q,
                ) > 0
                {
                    self.mark[n as usize] = conflict;
                    cavity.push(n);
                } else {
                    self.mark[n as usize] = clean;
                    boundary.push((t, i, n));
                }
            }
        }
        let need = (boundary.len() * 6).next_power_of_two().max(64);
        if link_tab.len() < need {
            link_tab.resize(need, (u64::MAX, 0, 0));
        }
        let mask = link_tab.len() - 1;
        link_used.clear();
        let mut last = NONE;
        for bi in 0..boundary.len() {
            let (t, i, n) = boundary[bi];
            let mut nv = self.v[t as usize];
            nv[i as usize] = pi;
            let mut nnb = [NONE; 4];
            nnb[i as usize] = n;
            let nt = self.alloc(nv, nnb);
            self.mark[nt as usize] = 0;
            if n != NONE {
                let back = &mut self.nb[n as usize];
                for j in 0..4 {
                    if back[j] == t {
                        back[j] = nt;
                        break;
                    }
                }
            }
            for j in 0..4u8 {
                if j == i {
                    continue;
                }
                let mut e = [0u32; 2];
                let mut k = 0;
                for m in 0..4u8 {
                    if m != i && m != j {
                        e[k] = nv[m as usize];
                        k += 1;
                    }
                }
                let key = if e[0] < e[1] {
                    ((e[0] as u64) << 32) | e[1] as u64
                } else {
                    ((e[1] as u64) << 32) | e[0] as u64
                };
                let mut slot = ((key.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 32) as usize & mask;
                let mut first_tomb = usize::MAX;
                loop {
                    let entry = link_tab[slot];
                    if entry.0 == key {
                        let (_, ot, oj) = entry;
                        link_tab[slot].0 = u64::MAX - 1;
                        self.nb[nt as usize][j as usize] = ot;
                        self.nb[ot as usize][oj as usize] = nt;
                        break;
                    }
                    if entry.0 == u64::MAX {
                        let islot = if first_tomb != usize::MAX {
                            first_tomb
                        } else {
                            link_used.push(slot);
                            slot
                        };
                        link_tab[islot] = (key, nt, j);
                        break;
                    }
                    if entry.0 == u64::MAX - 1 && first_tomb == usize::MAX {
                        first_tomb = slot;
                    }
                    slot = (slot + 1) & mask;
                }
            }
            last = nt;
        }
        for &slot in link_used.iter() {
            link_tab[slot].0 = u64::MAX;
        }
        for &t in cavity.iter() {
            self.alive[t as usize] = false;
            self.free.push(t);
        }
        Some(last)
    }
}

#[inline(always)]
fn part1by2(mut x: u64) -> u64 {
    x &= 0x1f_ffff;
    x = (x | (x << 32)) & 0x001f_0000_0000_ffff;
    x = (x | (x << 16)) & 0x001f_0000_ff00_00ff;
    x = (x | (x << 8)) & 0x100f_00f0_0f00_f00f;
    x = (x | (x << 4)) & 0x10c3_0c30_c30c_30c3;
    (x | (x << 2)) & 0x1249_2492_4924_9249
}

#[inline(always)]
fn morton_key(p: &[i64; 3], lo: &[i64; 3], shift: u32) -> u64 {
    let x = ((p[0] - lo[0]) >> shift) as u64;
    let y = ((p[1] - lo[1]) >> shift) as u64;
    let z = ((p[2] - lo[2]) >> shift) as u64;
    (part1by2(x) << 2) | (part1by2(y) << 1) | part1by2(z)
}

/// Delaunay tetrahedralization of integer points. Duplicated points are inserted
/// once. Returns positively oriented finite tetrahedra.
pub fn tetrahedralize(pts: &[[i64; 3]]) -> Tetrahedralization {
    let n = pts.len();
    if n < 4 {
        return Tetrahedralization { tets: Vec::new() };
    }
    let mut lo = [i64::MAX; 3];
    let mut hi = [i64::MIN; 3];
    for p in pts {
        for d in 0..3 {
            lo[d] = lo[d].min(p[d]);
            hi[d] = hi[d].max(p[d]);
        }
    }
    let c = [
        (lo[0] + hi[0]) / 2,
        (lo[1] + hi[1]) / 2,
        (lo[2] + hi[2]) / 2,
    ];
    let ext = (0..3).map(|d| hi[d] - lo[d]).max().unwrap().max(1);
    assert!(
        ext < (1i64 << 38),
        "coordinate extent too large for the integer grid"
    );
    let bound = [
        [c[0] + BIG, c[1] + BIG, c[2] + BIG],
        [c[0] + BIG, c[1] - BIG, c[2] - BIG],
        [c[0] - BIG, c[1] + BIG, c[2] - BIG],
        [c[0] - BIG, c[1] - BIG, c[2] + BIG],
    ];
    let mut pts_all = Vec::with_capacity(n + 4);
    pts_all.extend_from_slice(pts);
    pts_all.extend_from_slice(&bound);
    let pts_f: Vec<[f64; 3]> = pts_all
        .iter()
        .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
        .collect();
    let mut mesh = Mesh {
        pts: pts_all,
        pts_f,
        v: Vec::with_capacity(7 * n + 16),
        nb: Vec::with_capacity(7 * n + 16),
        alive: Vec::with_capacity(7 * n + 16),
        free: Vec::new(),
        mark: Vec::with_capacity(7 * n + 16),
        epoch: 0,
        rng: 0x9E37_79B9,
    };
    let b = n as u32;
    let mut first = [b, b + 1, b + 2, b + 3];
    if orient3d(
        mesh.p(first[0]),
        mesh.p(first[1]),
        mesh.p(first[2]),
        mesh.p(first[3]),
    ) < 0
    {
        first.swap(0, 1);
    }
    mesh.alloc(first, [NONE; 4]);

    let mut shift = 0u32;
    while (ext >> shift) >= (1 << 21) {
        shift += 1;
    }
    let mut order: Vec<(u64, u32)> = (0..n as u32)
        .map(|i| (morton_key(&pts[i as usize], &lo, shift), i))
        .collect();
    order.sort_unstable();

    let mut cavity = Vec::with_capacity(64);
    let mut boundary = Vec::with_capacity(64);
    let mut link_tab = vec![(u64::MAX, 0u32, 0u8); 256];
    let mut link_used = Vec::with_capacity(128);
    let mut start = 0u32;
    for &(_, i) in &order {
        if let Some(t) = mesh.insert(
            i,
            start,
            &mut cavity,
            &mut boundary,
            &mut link_tab,
            &mut link_used,
        ) {
            start = t;
        }
    }
    let mut tets = Vec::with_capacity(mesh.v.len());
    for t in 0..mesh.v.len() {
        if mesh.alive[t] {
            let v = mesh.v[t];
            if v.iter().all(|&x| x < b) {
                tets.push(v);
            }
        }
    }
    Tetrahedralization { tets }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::predicates::insphere;

    fn lcg(seed: &mut u64) -> i64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) % 20000) as i64
    }

    #[test]
    fn empty_sphere_property_random() {
        let mut s = 42u64;
        let pts: Vec<[i64; 3]> = (0..400)
            .map(|_| [lcg(&mut s), lcg(&mut s), lcg(&mut s)])
            .collect();
        let tri = tetrahedralize(&pts);
        assert!(!tri.tets.is_empty());
        for t in &tri.tets {
            let p = [
                &pts[t[0] as usize],
                &pts[t[1] as usize],
                &pts[t[2] as usize],
                &pts[t[3] as usize],
            ];
            assert!(orient3d(p[0], p[1], p[2], p[3]) > 0);
            for (k, q) in pts.iter().enumerate() {
                if t.contains(&(k as u32)) {
                    continue;
                }
                assert!(insphere(p[0], p[1], p[2], p[3], q) <= 0);
            }
        }
        // volume of the tetrahedralization equals the convex hull volume, which we
        // check against the sum being positive and stable under permutation.
        let mut rev = pts.clone();
        rev.reverse();
        let tri2 = tetrahedralize(&rev);
        let vol = |pp: &[[i64; 3]], tt: &[[u32; 4]]| -> f64 {
            tt.iter()
                .map(|t| {
                    let a = pp[t[0] as usize];
                    let d = pp[t[3] as usize];
                    let u = [
                        (a[0] - d[0]) as f64,
                        (a[1] - d[1]) as f64,
                        (a[2] - d[2]) as f64,
                    ];
                    let b = pp[t[1] as usize];
                    let c = pp[t[2] as usize];
                    let v = [
                        (b[0] - d[0]) as f64,
                        (b[1] - d[1]) as f64,
                        (b[2] - d[2]) as f64,
                    ];
                    let w = [
                        (c[0] - d[0]) as f64,
                        (c[1] - d[1]) as f64,
                        (c[2] - d[2]) as f64,
                    ];
                    (u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0])
                        + u[2] * (v[0] * w[1] - v[1] * w[0]))
                        / 6.0
                })
                .sum()
        };
        let v1 = vol(&pts, &tri.tets);
        let v2 = vol(&rev, &tri2.tets);
        assert!((v1 - v2).abs() < 1e-6 * v1.abs());
    }

    #[test]
    fn degenerate_grid_points() {
        // cospherical / coplanar configurations: lattice points
        let mut pts = Vec::new();
        for x in 0..6 {
            for y in 0..6 {
                for z in 0..6 {
                    pts.push([x * 1000, y * 1000, z * 1000]);
                }
            }
        }
        pts.push([0, 0, 0]); // duplicate
        let tri = tetrahedralize(&pts);
        // 125 unit cubes, each split into tetrahedra of total volume 125e9 * 6
        let mut vol6 = 0i128;
        for t in &tri.tets {
            let a = pts[t[0] as usize];
            let b = pts[t[1] as usize];
            let c = pts[t[2] as usize];
            let d = pts[t[3] as usize];
            let u = [
                (a[0] - d[0]) as i128,
                (a[1] - d[1]) as i128,
                (a[2] - d[2]) as i128,
            ];
            let v = [
                (b[0] - d[0]) as i128,
                (b[1] - d[1]) as i128,
                (b[2] - d[2]) as i128,
            ];
            let w = [
                (c[0] - d[0]) as i128,
                (c[1] - d[1]) as i128,
                (c[2] - d[2]) as i128,
            ];
            let det = u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0])
                + u[2] * (v[0] * w[1] - v[1] * w[0]);
            assert!(det != 0);
            vol6 += det.abs();
        }
        assert_eq!(vol6, 6 * 125 * 1_000_000_000i128);
    }
}
