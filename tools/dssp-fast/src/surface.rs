//! Solvent accessibility (`MResidue::CalculateSurface`), bit-exact.
//!
//! Upstream filters neighbours through per-residue bounding boxes and
//! spheres; both filters are provably no-ops for atoms that can occlude a
//! surface dot (an occluder must lie within r_a + r_b + 2.8 A), so the
//! candidate set is exactly { b : 1e-4 < |a-b|^2 < (r_a+1.4 + r_b+1.4)^2 },
//! found here with a cell grid. Dot tests use the identical floating point
//! expression (no FMA contraction), and the free-dot weight is accumulated
//! with the same sequential additions, so every value matches upstream.

use crate::model::{Protein, P3};
use crate::util::{k_pi, m};

pub const RADII: [f64; 5] = [1.65, 1.87, 1.76, 1.4, 1.8];
pub const K_WATER: f64 = 1.4;
pub const NDOTS: usize = 401;
/// dots are stored in blocks of 8 spatially adjacent dots
pub const NBLK: usize = NDOTS.div_ceil(8);
pub const NDOTS_PAD: usize = NBLK * 8;
const GRID_CELL: f64 = 1.87 * 2.0 + 2.0 * K_WATER + 0.01;

pub struct Dots {
    /// scaled dot coordinates per radius class, SoA: [class][x|y|z][NDOTS_PAD]
    pub scaled: Vec<f64>,
    /// the same rounded to f32 (pre-test only; decisions are exact)
    pub scaled_f32: Vec<f32>,
    /// cum[k] = weight added k times sequentially
    pub cum: Vec<f64>,
    /// (r_a + 1.4 + r_b + 1.4)^2
    pub test: [[f64; 5]; 5],
    /// (r_b + 1.4)^2
    pub rr: [f64; 5],
    /// r_a + 1.4
    pub radius: [f64; 5],
    /// lane mask of real dots per block
    pub live: [u8; NBLK],
    /// unit block centre directions (f32, padded to 64 with far-away values)
    pub ux: [f32; 64],
    pub uy: [f32; 64],
    pub uz: [f32; 64],
    /// cos/sin of the max angle between a block centre and its dots (+1e-4 rad)
    pub cosb: f64,
    pub sinb: f64,
}

/// Group the dots into blocks of 8 near neighbours (greedy, deterministic),
/// each block seeded next to the previous one. Returns slot -> dot index
/// (None for padding).
fn block_order(unit: &[[f64; 3]]) -> Vec<Option<usize>> {
    let n = unit.len();
    let d2 = |a: usize, b: usize| {
        let (p, q) = (unit[a], unit[b]);
        (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)
    };
    let mut used = vec![false; n];
    let mut slots = Vec::with_capacity(NDOTS_PAD);
    let mut prev = n - 1; // north pole region
    for _ in 0..NBLK {
        let seed = (0..n).filter(|&i| !used[i]).min_by(|&a, &b| d2(a, prev).partial_cmp(&d2(b, prev)).unwrap().then(a.cmp(&b)));
        let Some(seed) = seed else { break };
        let mut rest: Vec<usize> = (0..n).filter(|&i| !used[i] && i != seed).collect();
        rest.sort_by(|&a, &b| d2(a, seed).partial_cmp(&d2(b, seed)).unwrap().then(a.cmp(&b)));
        let mut blk = vec![seed];
        blk.extend(rest.into_iter().take(7));
        for &i in &blk {
            used[i] = true;
        }
        prev = *blk.last().unwrap();
        for k in 0..8 {
            slots.push(blk.get(k).copied());
        }
    }
    slots
}

impl Dots {
    pub fn new() -> Dots {
        let n: i32 = 200;
        let p = 2 * n + 1;
        let golden = (1.0 + 5.0f64.sqrt()) / 2.0;
        let kpi = k_pi();
        let weight = (4.0 * kpi) / p as f64;
        let mut unit = Vec::with_capacity(NDOTS);
        for i in -n..=n {
            let lat = m::asin((2.0 * i as f64) / p as f64);
            let lon = m::fmod(i as f64, golden) * 2.0 * kpi / golden;
            unit.push([m::sin(lon) * m::cos(lat), m::cos(lon) * m::cos(lat), m::sin(lat)]);
        }
        let mut radius = [0.0; 5];
        let mut rr = [0.0; 5];
        let mut test = [[0.0; 5]; 5];
        for a in 0..5 {
            radius[a] = RADII[a] + K_WATER;
            rr[a] = (RADII[a] + K_WATER) * (RADII[a] + K_WATER);
            for b in 0..5 {
                let t = (RADII[a] + K_WATER) + (RADII[b] + K_WATER);
                test[a][b] = t * t;
            }
        }
        let order = block_order(&unit);
        let mut live = [0u8; NBLK];
        let mut scaled = vec![0.0; 5 * 3 * NDOTS_PAD];
        for (slot, o) in order.iter().enumerate() {
            let Some(k) = *o else { continue };
            live[slot / 8] |= 1 << (slot % 8);
            let d = unit[k];
            for c in 0..5 {
                for ax in 0..3 {
                    scaled[(c * 3 + ax) * NDOTS_PAD + slot] = d[ax] * radius[c];
                }
            }
        }
        let mut cum = Vec::with_capacity(NDOTS + 1);
        let mut s = 0.0f64;
        cum.push(s);
        for _ in 0..NDOTS {
            s += weight;
            cum.push(s);
        }
                // angular block bounds (directions are class independent)
        let mut ux = [0f32; 64];
        let mut uy = [0f32; 64];
        let mut uz = [0f32; 64];
        let mut beta = 0.0f64;
        for b in 0..64 {
            if b >= NBLK {
                // never touched: dot product with any unit vector is <= 1 < 2
                ux[b] = 0.0;
                uy[b] = 0.0;
                uz[b] = 0.0;
                continue;
            }
            let mut c = [0.0f64; 3];
            for (slot, o) in order.iter().enumerate().skip(b * 8).take(8) {
                if let Some(k) = *o {
                    let _ = slot;
                    for ax in 0..3 {
                        c[ax] += unit[k][ax];
                    }
                }
            }
            let n = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
            for v in c.iter_mut() {
                *v /= n;
            }
            for o in order.iter().skip(b * 8).take(8) {
                if let Some(k) = *o {
                    let dp = (c[0] * unit[k][0] + c[1] * unit[k][1] + c[2] * unit[k][2]).clamp(-1.0, 1.0);
                    beta = beta.max(dp.acos());
                }
            }
            ux[b] = c[0] as f32;
            uy[b] = c[1] as f32;
            uz[b] = c[2] as f32;
        }
        beta += 1.0e-4;
        let scaled_f32 = scaled.iter().map(|&v| v as f32).collect();
        Dots { scaled, scaled_f32, cum, test, rr, radius, live, ux, uy, uz, cosb: beta.cos(), sinb: beta.sin() }
    }

    #[inline]
    pub fn table(&self, class: usize) -> (&[f64], &[f64], &[f64]) {
        let b = class * 3 * NDOTS_PAD;
        (
            &self.scaled[b..b + NDOTS_PAD],
            &self.scaled[b + NDOTS_PAD..b + 2 * NDOTS_PAD],
            &self.scaled[b + 2 * NDOTS_PAD..b + 3 * NDOTS_PAD],
        )
    }
}

impl Dots {
    #[inline]
    pub fn table_f32(&self, class: usize) -> (&[f32], &[f32], &[f32]) {
        let b = class * 3 * NDOTS_PAD;
        (
            &self.scaled_f32[b..b + NDOTS_PAD],
            &self.scaled_f32[b + NDOTS_PAD..b + 2 * NDOTS_PAD],
            &self.scaled_f32[b + 2 * NDOTS_PAD..b + 3 * NDOTS_PAD],
        )
    }
}

impl Default for Dots {
    fn default() -> Self {
        Self::new()
    }
}

pub fn dots() -> &'static Dots {
    static D: std::sync::OnceLock<Dots> = std::sync::OnceLock::new();
    D.get_or_init(Dots::new)
}

/// Flat atom list in upstream order (per residue: N, CA, C, O, side chain).
pub struct AtomSet {
    pub pos: Vec<P3>,
    pub class: Vec<u8>,
    /// first atom of each residue (len = nres + 1)
    pub res_off: Vec<u32>,
}

pub fn atom_set(p: &Protein) -> AtomSet {
    let total: usize = p.res.iter().map(|r| 4 + r.side.len()).sum();
    let mut pos = Vec::with_capacity(total);
    let mut class = Vec::with_capacity(total);
    let mut res_off = Vec::with_capacity(p.res.len() + 1);
    for r in &p.res {
        res_off.push(pos.len() as u32);
        pos.extend_from_slice(&[r.n, r.ca, r.c, r.o]);
        class.extend_from_slice(&[0, 1, 2, 3]);
        for s in &r.side {
            pos.push(*s);
            class.push(4);
        }
    }
    res_off.push(pos.len() as u32);
    AtomSet { pos, class, res_off }
}

/// Atoms sorted by grid cell, SoA, for vectorised gathering.
#[derive(Default)]
pub struct Prepared {
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
    pub zs: Vec<f64>,
    /// r + 1.4
    pub r1: Vec<f64>,
    /// (r + 1.4)^2
    pub rr: Vec<f64>,
    pub class: Vec<u8>,
    /// sorted position -> original atom index
    pub orig: Vec<u32>,
    pub grid: crate::grid::Grid,
}

pub fn prepare(atoms: &AtomSet) -> Prepared {
    let d = dots();
    let grid = crate::grid::Grid::new(&atoms.pos, GRID_CELL);
    let n = atoms.pos.len();
    let mut p = Prepared {
        xs: Vec::with_capacity(n),
        ys: Vec::with_capacity(n),
        zs: Vec::with_capacity(n),
        r1: Vec::with_capacity(n),
        rr: Vec::with_capacity(n),
        class: Vec::with_capacity(n),
        orig: grid.items.clone(),
        grid,
    };
    for &i in &p.orig {
        let a = atoms.pos[i as usize];
        let c = atoms.class[i as usize] as usize;
        p.xs.push(a[0]);
        p.ys.push(a[1]);
        p.zs.push(a[2]);
        p.r1.push(d.radius[c]);
        p.rr.push(d.rr[c]);
        p.class.push(c as u8);
    }
    p
}

/// scratch buffers for one worker
#[derive(Default)]
pub struct Scratch {
    pub cx: Vec<f64>,
    pub cy: Vec<f64>,
    pub cz: Vec<f64>,
    pub crr: Vec<f64>,
    pub cd: Vec<f64>,
    /// neighbourhood of the current cell (contiguous SoA copy)
    pub nb: Prepared,
}

impl Scratch {
    fn reserve(&mut self, n: usize) {
        for v in [&mut self.cx, &mut self.cy, &mut self.cz, &mut self.crr, &mut self.cd] {
            if v.len() < n {
                v.resize(n, 0.0);
            }
        }
    }
}

/// Free-dot counts for all atoms of grid cell `c` (written to `out` by
/// original atom index through `put`).
pub fn cell_free_dots<F: FnMut(usize, u32)>(p: &Prepared, c: usize, sc: &mut Scratch, kern: crate::simd::Kernel, mut put: F) {
    let g = &p.grid;
    let (s0, e0) = (g.start[c] as usize, g.start[c + 1] as usize);
    if s0 == e0 {
        return;
    }
    let d = dots();
    let dx = g.dims[0];
    let dy = g.dims[1];
    let cx = c as i32 % dx;
    let cy = (c as i32 / dx) % dy;
    let cz = c as i32 / (dx * dy);
    let mut nbv = std::mem::take(&mut sc.nb);
    let nb = &mut nbv;
    nb.xs.clear();
    nb.ys.clear();
    nb.zs.clear();
    nb.r1.clear();
    nb.rr.clear();
    for z in (cz - 1).max(0)..=(cz + 1).min(g.dims[2] - 1) {
        for y in (cy - 1).max(0)..=(cy + 1).min(g.dims[1] - 1) {
            let row = (z * g.dims[1] + y) * g.dims[0];
            let x0 = (cx - 1).max(0);
            let x1 = (cx + 1).min(g.dims[0] - 1);
            let rs = g.start[(row + x0) as usize] as usize;
            let re = g.start[(row + x1) as usize + 1] as usize;
            nb.xs.extend_from_slice(&p.xs[rs..re]);
            nb.ys.extend_from_slice(&p.ys[rs..re]);
            nb.zs.extend_from_slice(&p.zs[rs..re]);
            nb.r1.extend_from_slice(&p.r1[rs..re]);
            nb.rr.extend_from_slice(&p.rr[rs..re]);
        }
    }
    let total = nb.xs.len();
    sc.reserve(total + 8);
    for s in s0..e0 {
        let a = [p.xs[s], p.ys[s], p.zs[s]];
        let ca = p.class[s] as usize;
        let n = crate::simd::gather(kern, a, d.radius[ca], &nbv, 0, total, sc, 0);
        if kern == crate::simd::Kernel::Scalar {
            nearest_first(sc, n, 4);
        }
        let v = crate::simd::count_free3(kern, d, ca, sc, n);
        put(p.orig[s] as usize, v);
    }
    sc.nb = nbv;
}

/// surface of one atom from its free-dot count: surface * radius * radius
#[inline]
pub fn atom_surface(class: usize, free: u32) -> f64 {
    let d = dots();
    let r = d.radius[class];
    d.cum[free as usize] * r * r
}

/// residue accessibility from per-atom free counts (upstream summation order)
pub fn residue_acc(atoms: &AtomSet, free: &[u32], r: usize) -> f64 {
    let s = atoms.res_off[r] as usize;
    let e = atoms.res_off[r + 1] as usize;
    let mut acc = atom_surface(0, free[s]) + atom_surface(1, free[s + 1]) + atom_surface(2, free[s + 2])
        + atom_surface(3, free[s + 3]);
    for &f in &free[s + 4..e] {
        acc += atom_surface(4, f);
    }
    acc
}

/// CPU accessibility for all residues, optionally split over threads.
pub fn accessibility_cpu(p: &Protein, threads: usize, kern: crate::simd::Kernel) -> Vec<f64> {
    let atoms = atom_set(p);
    let prep = prepare(&atoms);
    let na = atoms.pos.len();
    let mut free = vec![0u32; na];
    let threads = threads.max(1).min(na / 2048 + 1);
    let ncell = prep.grid.start.len() - 1;
    if threads <= 1 {
        let mut sc = Scratch::default();
        for c in 0..ncell {
            cell_free_dots(&prep, c, &mut sc, kern, |i, v| free[i] = v);
        }
    } else {
        // chunks of cells; each atom belongs to exactly one cell
        let chunk = (ncell / (threads * 16)).max(1);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let out = SyncPtr(free.as_mut_ptr());
        std::thread::scope(|sco| {
            for _ in 0..threads {
                sco.spawn(|| {
                    let out = &out;
                    let mut sc = Scratch::default();
                    loop {
                        let b = next.fetch_add(chunk, std::sync::atomic::Ordering::Relaxed);
                        if b >= ncell {
                            break;
                        }
                        for c in b..(b + chunk).min(ncell) {
                            cell_free_dots(&prep, c, &mut sc, kern, |i, v| unsafe { *out.0.add(i) = v });
                        }
                    }
                });
            }
        });
    }
    (0..p.res.len()).map(|r| residue_acc(&atoms, &free, r)).collect()
}

pub struct SyncPtr<T>(pub *mut T);
unsafe impl<T> Sync for SyncPtr<T> {}
unsafe impl<T> Send for SyncPtr<T> {}


/// Move the `k` nearest candidates to the front (selection). Candidate
/// order never changes the free-dot count, only how early blocks close.
#[inline]
pub fn nearest_first(sc: &mut Scratch, n: usize, k: usize) {
    for a in 0..n.min(k) {
        let mut best = a;
        for j in a + 1..n {
            if sc.cd[j] < sc.cd[best] {
                best = j;
            }
        }
        if best != a {
            sc.cx.swap(a, best);
            sc.cy.swap(a, best);
            sc.cz.swap(a, best);
            sc.crr.swap(a, best);
            sc.cd.swap(a, best);
        }
    }
}
