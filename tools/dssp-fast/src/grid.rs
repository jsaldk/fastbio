//! Uniform cell grid (counting sort) for fixed-radius neighbour queries.
//! Only used to *find* candidate pairs; every accepted pair is re-tested
//! with the exact upstream distance expression, so results do not depend
//! on the grid.

use crate::model::P3;

#[derive(Default)]
pub struct Grid {
    pub origin: P3,
    pub inv: f64,
    pub dims: [i32; 3],
    /// cell start offsets into `items` (len = ncells + 1)
    pub start: Vec<u32>,
    /// point indices grouped by cell
    pub items: Vec<u32>,
}

impl Grid {
    pub fn new(pts: &[P3], cell: f64) -> Grid {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in pts {
            for k in 0..3 {
                if p[k].is_finite() {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
        }
        if !lo[0].is_finite() {
            lo = [0.0; 3];
            hi = [0.0; 3];
        }
        // larger cells keep the 27-cell guarantee; cap the cell count
        let limit = (pts.len() * 8).max(4096) as f64;
        let mut cell = cell;
        let mut dims = [1i32; 3];
        let mut inv;
        loop {
            inv = 1.0 / cell;
            let mut total = 1.0f64;
            for k in 0..3 {
                let d = ((hi[k] - lo[k]) * inv).floor() + 1.0;
                total *= d;
                dims[k] = d.min(1e9) as i32;
            }
            if total <= limit {
                break;
            }
            cell *= (total / limit).cbrt() * 1.01;
        }
        let ncell = dims[0] as usize * dims[1] as usize * dims[2] as usize;
        let mut g = Grid { origin: lo, inv, dims, start: vec![0; ncell + 1], items: vec![0; pts.len()] };
        let cells: Vec<u32> = pts.iter().map(|p| g.cell_of(p)).collect();
        for &c in &cells {
            g.start[c as usize + 1] += 1;
        }
        for c in 0..ncell {
            g.start[c + 1] += g.start[c];
        }
        let mut fill = g.start.clone();
        for (i, &c) in cells.iter().enumerate() {
            g.items[fill[c as usize] as usize] = i as u32;
            fill[c as usize] += 1;
        }
        g
    }

    #[inline]
    fn coord(&self, v: f64, k: usize) -> i32 {
        let c = ((v - self.origin[k]) * self.inv).floor();
        if c.is_nan() {
            0
        } else {
            (c as i64).clamp(0, self.dims[k] as i64 - 1) as i32
        }
    }

    #[inline]
    pub fn coords(&self, p: &P3) -> (i32, i32, i32) {
        (self.coord(p[0], 0), self.coord(p[1], 1), self.coord(p[2], 2))
    }

    #[inline]
    pub fn cell_of(&self, p: &P3) -> u32 {
        let (x, y, z) = (self.coord(p[0], 0), self.coord(p[1], 1), self.coord(p[2], 2));
        ((z * self.dims[1] + y) * self.dims[0] + x) as u32
    }

    /// visit every point in the 27 cells around `p` (points closer than
    /// `cell` to `p` are guaranteed to be visited)
    #[inline]
    pub fn for_each_near<F: FnMut(u32)>(&self, p: &P3, mut f: F) {
        let (cx, cy, cz) = (self.coord(p[0], 0), self.coord(p[1], 1), self.coord(p[2], 2));
        for z in (cz - 1).max(0)..=(cz + 1).min(self.dims[2] - 1) {
            for y in (cy - 1).max(0)..=(cy + 1).min(self.dims[1] - 1) {
                let row = (z * self.dims[1] + y) * self.dims[0];
                let x0 = (cx - 1).max(0);
                let x1 = (cx + 1).min(self.dims[0] - 1);
                let s = self.start[(row + x0) as usize] as usize;
                let e = self.start[(row + x1) as usize + 1] as usize;
                for &it in &self.items[s..e] {
                    f(it);
                }
            }
        }
    }
}
