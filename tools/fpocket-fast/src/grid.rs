//! Uniform cell grid for fixed-radius neighbour queries.

pub struct CellGrid {
    pub lo: [f64; 3],
    pub cell: f64,
    pub dims: [usize; 3],
    pub start: Vec<u32>,
    pub items: Vec<u32>,
}

impl CellGrid {
    pub fn new(pts: &[[f32; 3]], ids: &[u32], cell: f64) -> CellGrid {
        let mut lo = [f64::MAX; 3];
        let mut hi = [f64::MIN; 3];
        for &i in ids {
            let p = pts[i as usize];
            for d in 0..3 {
                lo[d] = lo[d].min(p[d] as f64);
                hi[d] = hi[d].max(p[d] as f64);
            }
        }
        if ids.is_empty() {
            lo = [0.0; 3];
            hi = [0.0; 3];
        }
        let cell = cell.max(1e-3);
        let mut dims = [1usize; 3];
        for d in 0..3 {
            dims[d] = (((hi[d] - lo[d]) / cell).floor() as usize + 1).max(1);
        }
        // cap memory for pathological extents
        if dims[0] * dims[1] * dims[2] > 64_000_000 {
            return CellGrid::new(pts, ids, cell * 2.0);
        }
        let ncell = dims[0] * dims[1] * dims[2];
        let mut count = vec![0u32; ncell + 1];
        let cidx: Vec<usize> = ids
            .iter()
            .map(|&i| {
                let p = pts[i as usize];
                let c = [
                    (((p[0] as f64 - lo[0]) / cell) as usize).min(dims[0] - 1),
                    (((p[1] as f64 - lo[1]) / cell) as usize).min(dims[1] - 1),
                    (((p[2] as f64 - lo[2]) / cell) as usize).min(dims[2] - 1),
                ];
                (c[2] * dims[1] + c[1]) * dims[0] + c[0]
            })
            .collect();
        for &c in &cidx {
            count[c + 1] += 1;
        }
        for i in 0..ncell {
            count[i + 1] += count[i];
        }
        let mut fill = count.clone();
        let mut items = vec![0u32; ids.len()];
        for (k, &c) in cidx.iter().enumerate() {
            items[fill[c] as usize] = ids[k];
            fill[c] += 1;
        }
        CellGrid {
            lo,
            cell,
            dims,
            start: count,
            items,
        }
    }

    /// Calls f(id) for every item in cells intersecting the cube [p-r, p+r].
    #[inline]
    pub fn for_each_near<F: FnMut(u32)>(&self, p: [f64; 3], r: f64, mut f: F) {
        let mut a = [0usize; 3];
        let mut b = [0usize; 3];
        for d in 0..3 {
            let lo = ((p[d] - r - self.lo[d]) / self.cell).floor();
            let hi = ((p[d] + r - self.lo[d]) / self.cell).floor();
            if hi < 0.0 || lo > (self.dims[d] - 1) as f64 {
                return;
            }
            a[d] = lo.max(0.0) as usize;
            b[d] = (hi as usize).min(self.dims[d] - 1);
        }
        for z in a[2]..=b[2] {
            for y in a[1]..=b[1] {
                let row = (z * self.dims[1] + y) * self.dims[0];
                let s = self.start[row + a[0]] as usize;
                let e = self.start[row + b[0] + 1] as usize;
                for &it in &self.items[s..e] {
                    f(it);
                }
            }
        }
    }
}
