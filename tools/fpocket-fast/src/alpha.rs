//! Alpha sphere (Voronoi vertex) generation: native Delaunay tessellation of the
//! heavy atoms followed by fpocket's `testVvertice` acceptance rules.

use crate::delaunay::tetrahedralize;
use crate::params::Params;
use crate::pdb::Structure;

pub const APOLAR: u8 = 0;
pub const POLAR: u8 = 1;

#[derive(Clone, Debug, Default)]
pub struct Vert {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub ray: f32,
    /// atom indices (into Structure::atoms) of the 4 contacting atoms
    pub neigh: [u32; 4],
    pub kind: u8,
    pub bary: [f32; 3],
    pub resid: i32,
}

#[inline(always)]
pub fn fdist(x1: f32, y1: f32, z1: f32, x2: f32, y2: f32, z2: f32) -> f32 {
    let xd = x1 - x2;
    let yd = y1 - y2;
    let zd = z1 - z2;
    (((xd * xd) + (yd * yd) + (zd * zd)) as f64).sqrt() as f32
}

#[inline(always)]
pub fn fddist(x1: f32, y1: f32, z1: f32, x2: f32, y2: f32, z2: f32) -> f32 {
    let xd = x1 - x2;
    let yd = y1 - y2;
    let zd = z1 - z2;
    (xd * xd) + (yd * yd) + (zd * zd)
}

/// Convert a double to f32 the way `printf("%6.16g") + sscanf("%f")` does,
/// falling back to an actual decimal round trip only near float rounding ties.
#[inline]
pub fn qhull_f32(d: f64) -> f32 {
    let f = d as f32;
    if !d.is_finite() || d == 0.0 {
        return f;
    }
    // neighbouring floats and the rounding midpoints around d
    let up = f32::from_bits(if f > 0.0 {
        f.to_bits() + 1
    } else {
        f.to_bits() - 1
    });
    let dn = f32::from_bits(if f > 0.0 {
        f.to_bits().wrapping_sub(1)
    } else {
        f.to_bits() + 1
    });
    let m1 = (f as f64 + up as f64) * 0.5;
    let m2 = (f as f64 + dn as f64) * 0.5;
    let tol = d.abs() * 2e-16;
    if (d - m1).abs() > tol && (d - m2).abs() > tol {
        return f;
    }
    crate::cfmt::via_sig_digits_f32(d, 16)
}

const PREC_TOL: f64 = 1e-3;

/// fpocket `load_vvertices` + `fill_vvertices` + `testVvertice`.
/// Target number of points per Delaunay block. The block layout depends only
/// on the input, so results are identical for any thread count.
const BLOCK_POINTS: usize = 12_000;

/// Delaunay tetrahedra of `pts` with circumradius <= `rmax` (grid units),
/// as sorted global index quadruples. Large inputs are split into blocks with
/// a halo wider than `rmax`: a tetrahedron whose circumcentre lies in a block
/// and whose radius is <= rmax has its whole (empty) circumsphere inside the
/// block's halo region, so the block-local triangulation contains it.
pub fn small_tets(pts: &[[i64; 3]], rmax: f64, threads: usize) -> Vec<[u32; 4]> {
    // global de-duplication: keep the lowest index of identical points
    let mut ord: Vec<u32> = (0..pts.len() as u32).collect();
    ord.sort_unstable_by_key(|&i| (pts[i as usize], i));
    let mut uniq: Vec<u32> = Vec::with_capacity(pts.len());
    for (k, &i) in ord.iter().enumerate() {
        if k == 0 || pts[ord[k - 1] as usize] != pts[i as usize] {
            uniq.push(i);
        }
    }
    uniq.sort_unstable();
    let n = uniq.len();
    let mut lo = [i64::MAX; 3];
    let mut hi = [i64::MIN; 3];
    for &i in &uniq {
        for d in 0..3 {
            lo[d] = lo[d].min(pts[i as usize][d]);
            hi[d] = hi[d].max(pts[i as usize][d]);
        }
    }
    let nblocks_target = n.div_ceil(BLOCK_POINTS).max(1);
    let ext: Vec<f64> = (0..3).map(|d| ((hi[d] - lo[d]).max(1)) as f64).collect();
    let mut dims = [1usize; 3];
    if nblocks_target > 1 {
        let vol: f64 = ext.iter().product();
        let edge = (vol / nblocks_target as f64).cbrt().max(3.0 * rmax);
        for d in 0..3 {
            dims[d] = ((ext[d] / edge).ceil() as usize).max(1);
        }
    }
    let nb = dims[0] * dims[1] * dims[2];
    let size: Vec<f64> = (0..3).map(|d| ext[d] / dims[d] as f64).collect();
    let owner = |c: [f64; 3]| -> usize {
        let mut b = [0usize; 3];
        for d in 0..3 {
            let k = ((c[d] - lo[d] as f64) / size[d]).floor();
            b[d] = if k < 0.0 {
                0
            } else {
                (k as usize).min(dims[d] - 1)
            };
        }
        (b[2] * dims[1] + b[1]) * dims[0] + b[0]
    };
    let halo = rmax + 0.5e6;
    let blocks: Vec<usize> = (0..nb).collect();
    let per_block = crate::run::par_map(threads, &blocks, |_, &bi| {
        let bx = [
            bi % dims[0],
            (bi / dims[0]) % dims[1],
            bi / (dims[0] * dims[1]),
        ];
        let local: Vec<u32> = if nb == 1 {
            uniq.clone()
        } else {
            uniq.iter()
                .copied()
                .filter(|&i| {
                    let q = pts[i as usize];
                    (0..3).all(|d| {
                        let a = lo[d] as f64 + bx[d] as f64 * size[d] - halo;
                        let b = lo[d] as f64 + (bx[d] + 1) as f64 * size[d] + halo;
                        (q[d] as f64) >= a && (q[d] as f64) <= b
                    })
                })
                .collect()
        };
        let lp: Vec<[i64; 3]> = local.iter().map(|&i| pts[i as usize]).collect();
        let tri = tetrahedralize(&lp);
        let mut out = Vec::new();
        for t in &tri.tets {
            let mut g = [
                local[t[0] as usize],
                local[t[1] as usize],
                local[t[2] as usize],
                local[t[3] as usize],
            ];
            g.sort_unstable();
            let (c, r) = circumcentre(pts, &g);
            if !(r <= rmax) {
                continue;
            }
            if nb == 1 || owner(c) == bi {
                out.push(g);
            }
        }
        out
    });
    let mut all: Vec<[u32; 4]> = per_block.into_iter().flatten().collect();
    all.sort_unstable();
    all
}

fn small_tets_filtered(
    pts: &[[i64; 3]],
    rmin: f64,
    rmax: f64,
    threads: usize,
) -> Vec<([u32; 4], [f64; 3])> {
    let mut ord: Vec<u32> = (0..pts.len() as u32).collect();
    ord.sort_unstable_by_key(|&i| (pts[i as usize], i));
    let mut uniq: Vec<u32> = Vec::with_capacity(pts.len());
    for (k, &i) in ord.iter().enumerate() {
        if k == 0 || pts[ord[k - 1] as usize] != pts[i as usize] {
            uniq.push(i);
        }
    }
    uniq.sort_unstable();
    let n = uniq.len();
    let mut lo = [i64::MAX; 3];
    let mut hi = [i64::MIN; 3];
    for &i in &uniq {
        for d in 0..3 {
            lo[d] = lo[d].min(pts[i as usize][d]);
            hi[d] = hi[d].max(pts[i as usize][d]);
        }
    }
    let nblocks_target = n.div_ceil(BLOCK_POINTS).max(1);
    let ext: Vec<f64> = (0..3).map(|d| ((hi[d] - lo[d]).max(1)) as f64).collect();
    let mut dims = [1usize; 3];
    if nblocks_target > 1 {
        let vol: f64 = ext.iter().product();
        let edge = (vol / nblocks_target as f64).cbrt().max(3.0 * rmax);
        for d in 0..3 {
            dims[d] = ((ext[d] / edge).ceil() as usize).max(1);
        }
    }
    let nb = dims[0] * dims[1] * dims[2];
    let size: Vec<f64> = (0..3).map(|d| ext[d] / dims[d] as f64).collect();
    let owner = |c: [f64; 3]| -> usize {
        let mut b = [0usize; 3];
        for d in 0..3 {
            let k = ((c[d] - lo[d] as f64) / size[d]).floor();
            b[d] = if k < 0.0 {
                0
            } else {
                (k as usize).min(dims[d] - 1)
            };
        }
        (b[2] * dims[1] + b[1]) * dims[0] + b[0]
    };
    let halo = rmax + 0.5e6;
    let blocks: Vec<usize> = (0..nb).collect();
    let per_block = crate::run::par_map(threads, &blocks, |_, &bi| {
        let bx = [
            bi % dims[0],
            (bi / dims[0]) % dims[1],
            bi / (dims[0] * dims[1]),
        ];
        let local: Vec<u32> = if nb == 1 {
            uniq.clone()
        } else {
            uniq.iter()
                .copied()
                .filter(|&i| {
                    let q = pts[i as usize];
                    (0..3).all(|d| {
                        let a = lo[d] as f64 + bx[d] as f64 * size[d] - halo;
                        let b = lo[d] as f64 + (bx[d] + 1) as f64 * size[d] + halo;
                        (q[d] as f64) >= a && (q[d] as f64) <= b
                    })
                })
                .collect()
        };
        let lp: Vec<[i64; 3]> = local.iter().map(|&i| pts[i as usize]).collect();
        let tri = tetrahedralize(&lp);
        let mut out = Vec::new();
        for t in &tri.tets {
            let mut g = [
                local[t[0] as usize],
                local[t[1] as usize],
                local[t[2] as usize],
                local[t[3] as usize],
            ];
            g.sort_unstable();
            let a = pts[g[0] as usize];
            let rel = |q: [i64; 3]| {
                [
                    (q[0] - a[0]) as f64,
                    (q[1] - a[1]) as f64,
                    (q[2] - a[2]) as f64,
                ]
            };
            let (o, r) = circum_rel(
                rel(pts[g[1] as usize]),
                rel(pts[g[2] as usize]),
                rel(pts[g[3] as usize]),
            );
            if !(r >= rmin && r <= rmax) {
                continue;
            }
            if nb == 1 || owner([a[0] as f64 + o[0], a[1] as f64 + o[1], a[2] as f64 + o[2]]) == bi {
                out.push((g, o));
            }
        }
        out
    });
    let mut all: Vec<([u32; 4], [f64; 3])> = per_block.into_iter().flatten().collect();
    all.sort_unstable_by_key(|x| x.0);
    all
}

/// Circumcentre (absolute, grid units) and radius of a tetrahedron given by
/// sorted indices, evaluated in a fixed vertex order.
fn circumcentre(pts: &[[i64; 3]], g: &[u32; 4]) -> ([f64; 3], f64) {
    let a = pts[g[0] as usize];
    let rel = |q: [i64; 3]| {
        [
            (q[0] - a[0]) as f64,
            (q[1] - a[1]) as f64,
            (q[2] - a[2]) as f64,
        ]
    };
    let b = rel(pts[g[1] as usize]);
    let c = rel(pts[g[2] as usize]);
    let d = rel(pts[g[3] as usize]);
    let (o, r) = circum_rel(b, c, d);
    (
        [a[0] as f64 + o[0], a[1] as f64 + o[1], a[2] as f64 + o[2]],
        r,
    )
}

#[inline]
fn circum_rel(b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> ([f64; 3], f64) {
    let (bx, by, bz) = (b[0], b[1], b[2]);
    let (cx, cy, cz) = (c[0], c[1], c[2]);
    let (dx, dy, dz) = (d[0], d[1], d[2]);
    let b2 = bx * bx + by * by + bz * bz;
    let c2 = cx * cx + cy * cy + cz * cz;
    let d2 = dx * dx + dy * dy + dz * dz;
    let cdx = cy * dz - cz * dy;
    let cdy = cz * dx - cx * dz;
    let cdz = cx * dy - cy * dx;
    let dbx = dy * bz - dz * by;
    let dby = dz * bx - dx * bz;
    let dbz = dx * by - dy * bx;
    let bcx = by * cz - bz * cy;
    let bcy = bz * cx - bx * cz;
    let bcz = bx * cy - by * cx;
    let den = 2.0 * (bx * cdx + by * cdy + bz * cdz);
    if den == 0.0 {
        return ([f64::NAN; 3], f64::INFINITY);
    }
    let ox = (b2 * cdx + c2 * dbx + d2 * bcx) / den;
    let oy = (b2 * cdy + c2 * dby + d2 * bcy) / den;
    let oz = (b2 * cdz + c2 * dbz + d2 * bcz) / den;
    ([ox, oy, oz], (ox * ox + oy * oy + oz * oz).sqrt())
}

pub fn alpha_spheres(pdb: &Structure, p: &Params, threads: usize) -> Vec<Vert> {
    let atoms = &pdb.atoms;
    let h_tr: Vec<u32> = (0..atoms.len() as u32)
        .filter(|&i| !atoms[i as usize].is_h())
        .collect();
    let grid: Vec<[i64; 3]> = h_tr
        .iter()
        .map(|&i| {
            let a = &atoms[i as usize];
            [
                (a.x as f64 * 1e6).round_ties_even() as i64,
                (a.y as f64 * 1e6).round_ties_even() as i64,
                (a.z as f64 * 1e6).round_ties_even() as i64,
            ]
        })
        .collect();
    let rmin = p.asph_min_size as f64 - 0.01;
    let rmax = p.asph_max_size as f64 + 0.01;
    let tets = small_tets_filtered(&grid, rmin * 1e6, rmax * 1e6, threads);
    let n_xlig = pdb.xlig.len();
    let mut out: Vec<Vert> = Vec::with_capacity(tets.len());
    for (g, o_grid) in tets.iter() {
        let a = grid[g[0] as usize];
        let a0 = [a[0] as f64 / 1e6, a[1] as f64 / 1e6, a[2] as f64 / 1e6];
        let xyz = [
            qhull_f32(a0[0] + o_grid[0] / 1e6),
            qhull_f32(a0[1] + o_grid[1] / 1e6),
            qhull_f32(a0[2] + o_grid[2] / 1e6),
        ];
        let nb = [
            h_tr[g[0] as usize],
            h_tr[g[1] as usize],
            h_tr[g[2] as usize],
            h_tr[g[3] as usize],
        ];
        if let Some(v) = test_vertice(xyz, nb, pdb, p, n_xlig) {
            out.push(v);
        }
    }
    // canonical order = sorted neighbour tuples (tets are already sorted, and
    // h_tr is monotonic, so the order carries over)
    out
}

fn test_vertice(
    xyz: [f32; 3],
    nb: [u32; 4],
    pdb: &Structure,
    p: &Params,
    n_xlig: usize,
) -> Option<Vert> {
    let atoms = &pdb.atoms;
    let (x, y, z) = (xyz[0] - 0.0f32, xyz[1] - 0.0f32, xyz[2] - 0.0f32);
    let a0 = &atoms[nb[0] as usize];
    let mut baryx = 0f32;
    let mut baryy = 0f32;
    let mut baryz = 0f32;
    let mut barybf = 0f32;
    baryx += a0.x;
    baryy += a0.y;
    baryz += a0.z;
    barybf += a0.bfactor;
    let d1 = fdist(x, y, z, a0.x, a0.y, a0.z);
    let minr = p.asph_min_size;
    let maxr = p.asph_max_size;
    if !(minr as f64 <= d1 as f64 + PREC_TOL && d1 as f64 - PREC_TOL <= maxr as f64) {
        return None;
    }
    let mut dd = [0f32; 3];
    for k in 1..4 {
        let a = &atoms[nb[k] as usize];
        dd[k - 1] = fdist(x, y, z, a.x, a.y, a.z);
        baryx += a.x;
        baryy += a.y;
        baryz += a.z;
        barybf += a.bfactor;
    }
    baryx = (baryx as f64 * 0.25) as f32;
    baryy = (baryy as f64 * 0.25) as f32;
    baryz = (baryz as f64 * 0.25) as f32;
    barybf = (barybf as f64 * 0.25) as f32;
    if !(((d1 - dd[0]).abs() as f64) < PREC_TOL
        && ((d1 - dd[1]).abs() as f64) < PREC_TOL
        && ((d1 - dd[2]).abs() as f64) < PREC_TOL)
    {
        return None;
    }
    let mut resid = -1;
    if n_xlig > 0 {
        let mut hit = false;
        for l in pdb.xlig.iter() {
            if fdist(l[0], l[1], l[2], x, y, z) <= d1 {
                hit = true;
                break;
            }
        }
        if !hit {
            return None;
        }
        resid = 1;
    } else {
        if pdb.avg_bfactor > 0.0 && ((barybf / pdb.avg_bfactor) as f64) > 1.4 {
            return None;
        }
        if (fdist(baryx, baryy, baryz, xyz[0], xyz[1], xyz[2]) as f64) > 1.0
            && (d1 as f64) > (maxr as f64 - 1.5)
        {
            return None;
        }
    }
    let mut napol = 0;
    for k in 0..4 {
        if (atoms[nb[k] as usize].electroneg as f64) < 2.8 {
            napol += 1;
        }
    }
    let kind = if napol >= p.min_apol_neigh {
        APOLAR
    } else {
        POLAR
    };
    // set_barycenter
    let mut xs = 0f32;
    let mut ys = 0f32;
    let mut zs = 0f32;
    for k in 0..4 {
        let a = &atoms[nb[k] as usize];
        xs += a.x;
        ys += a.y;
        zs += a.z;
    }
    Some(Vert {
        x,
        y,
        z,
        ray: d1,
        neigh: nb,
        kind,
        bary: [
            (xs as f64 * 0.25) as f32,
            (ys as f64 * 0.25) as f32,
            (zs as f64 * 0.25) as f32,
        ],
        resid,
    })
}
