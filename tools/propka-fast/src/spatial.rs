use crate::math::Vec3;

/// Flat, zero-per-cell-allocation 3D spatial hash grid for O(N) neighbor queries.
/// Supports arbitrary coordinates without bounding-box memory blowups.
pub struct SpatialGrid {
    inv_cell: f64,
    // Open-addressed hash table mapping cell_key -> (offset, len) in `items`.
    // Empty slot has key == u64::MAX.
    table_keys: Vec<u64>,
    table_spans: Vec<(u32, u32)>,
    mask: usize,
    items: Vec<u32>,
    cell_coords: Vec<(i32, i32, i32, u32, u32)>,
}

#[inline]
fn pack_cell(cx: i32, cy: i32, cz: i32) -> u64 {
    const BIAS: i64 = 1 << 20;
    let x = ((cx as i64) + BIAS) as u64 & 0x1F_FFFF;
    let y = ((cy as i64) + BIAS) as u64 & 0x1F_FFFF;
    let z = ((cz as i64) + BIAS) as u64 & 0x1F_FFFF;
    (x << 42) | (y << 21) | z
}

#[inline]
fn unpack_cell(key: u64) -> (i32, i32, i32) {
    const BIAS: i64 = 1 << 20;
    let x = ((key >> 42) & 0x1F_FFFF) as i64 - BIAS;
    let y = ((key >> 21) & 0x1F_FFFF) as i64 - BIAS;
    let z = (key & 0x1F_FFFF) as i64 - BIAS;
    (x as i32, y as i32, z as i32)
}

#[inline]
fn hash_u64(mut k: u64) -> usize {
    k ^= k >> 33;
    k = k.wrapping_mul(0xff51_afd7_ed55_8ccd);
    k ^= k >> 33;
    k = k.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    k ^= k >> 33;
    k as usize
}

impl SpatialGrid {
    pub fn build(points: &[Vec3], cell_size: f64) -> Self {
        let inv_cell = 1.0 / cell_size;
        let n = points.len();
        if n == 0 {
            return Self {
                inv_cell,
                table_keys: vec![u64::MAX; 4],
                table_spans: vec![(0, 0); 4],
                mask: 3,
                items: Vec::new(),
                cell_coords: Vec::new(),
            };
        }

        let mut entries: Vec<(u64, u32)> = Vec::with_capacity(n);
        for (i, p) in points.iter().enumerate() {
            let cx = (p.x * inv_cell).floor() as i32;
            let cy = (p.y * inv_cell).floor() as i32;
            let cz = (p.z * inv_cell).floor() as i32;
            entries.push((pack_cell(cx, cy, cz), i as u32));
        }
        entries.sort_unstable();

        // Count unique cells and collect contiguous spans.
        let mut cell_coords: Vec<(i32, i32, i32, u32, u32)> = Vec::new();
        let mut items: Vec<u32> = Vec::with_capacity(n);
        let mut idx = 0;
        while idx < n {
            let key = entries[idx].0;
            let (cx, cy, cz) = unpack_cell(key);
            let start = items.len() as u32;
            while idx < n && entries[idx].0 == key {
                items.push(entries[idx].1);
                idx += 1;
            }
            let len = (items.len() as u32) - start;
            cell_coords.push((cx, cy, cz, start, len));
        }

        // Preserve first-appearance cell order (matching insertion-ordered dicts).
        cell_coords.sort_unstable_by_key(|c| items[c.3 as usize]);

        let cap = (cell_coords.len() * 2 + 4).next_power_of_two();
        let mask = cap - 1;
        let mut table_keys = vec![u64::MAX; cap];
        let mut table_spans = vec![(0u32, 0u32); cap];

        for &(cx, cy, cz, start, len) in &cell_coords {
            let key = pack_cell(cx, cy, cz);
            let mut slot = hash_u64(key) & mask;
            while table_keys[slot] != u64::MAX {
                slot = (slot + 1) & mask;
            }
            table_keys[slot] = key;
            table_spans[slot] = (start, len);
        }

        Self {
            inv_cell,
            table_keys,
            table_spans,
            mask,
            items,
            cell_coords,
        }
    }

    #[inline]
    pub fn cell_items(&self, cx: i32, cy: i32, cz: i32) -> &[u32] {
        let key = pack_cell(cx, cy, cz);
        let mut slot = hash_u64(key) & self.mask;
        loop {
            let k = self.table_keys[slot];
            if k == key {
                let (start, len) = self.table_spans[slot];
                let s = start as usize;
                return &self.items[s..s + len as usize];
            }
            if k == u64::MAX {
                return &[];
            }
            slot = (slot + 1) & self.mask;
        }
    }

    #[inline]
    pub fn cell_of(&self, p: Vec3) -> (i32, i32, i32) {
        (
            (p.x * self.inv_cell).floor() as i32,
            (p.y * self.inv_cell).floor() as i32,
            (p.z * self.inv_cell).floor() as i32,
        )
    }

    #[inline]
    pub fn cells(&self) -> &[(i32, i32, i32, u32, u32)] {
        &self.cell_coords
    }

    #[inline]
    pub fn span(&self, start: u32, len: u32) -> &[u32] {
        let s = start as usize;
        &self.items[s..s + len as usize]
    }

    /// Collect all item indices in cells within `radius_cells` Chebyshev distance of `p`.
    pub fn query_cube(&self, p: Vec3, radius_cells: i32, out: &mut Vec<u32>) {
        out.clear();
        let (cx, cy, cz) = self.cell_of(p);
        for dx in -radius_cells..=radius_cells {
            for dy in -radius_cells..=radius_cells {
                for dz in -radius_cells..=radius_cells {
                    let sl = self.cell_items(cx + dx, cy + dy, cz + dz);
                    if !sl.is_empty() {
                        out.extend_from_slice(sl);
                    }
                }
            }
        }
    }
}

/// Direct O(N) counting-sort 3D cell grid with zero hashing and zero sorting,
/// using the exact same `floor(coord / cell_size)` cell boundaries as `SpatialGrid`.
/// Returns `None` when coordinates span an excessively sparse bounding box so
/// callers cleanly fall back to `SpatialGrid`.
pub struct FlatGrid {
    min_c: [i32; 3],
    inv_cell: f64,
    pub dims: [i32; 3],
    pub start: Vec<u32>,
    pub items: Vec<u32>,
}

impl FlatGrid {
    pub fn try_build(points: &[Vec3], cell_size: f64) -> Option<Self> {
        let n = points.len();
        if n == 0 {
            return Some(Self {
                min_c: [0, 0, 0],
                inv_cell: 1.0 / cell_size,
                dims: [1, 1, 1],
                start: vec![0, 0],
                items: Vec::new(),
            });
        }
        let mut lo = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut hi = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for p in points {
            if !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite() {
                return None;
            }
            if p.x < lo.x { lo.x = p.x; }
            if p.y < lo.y { lo.y = p.y; }
            if p.z < lo.z { lo.z = p.z; }
            if p.x > hi.x { hi.x = p.x; }
            if p.y > hi.y { hi.y = p.y; }
            if p.z > hi.z { hi.z = p.z; }
        }
        let inv_cell = 1.0 / cell_size;
        let min_cx = (lo.x * inv_cell).floor();
        let min_cy = (lo.y * inv_cell).floor();
        let min_cz = (lo.z * inv_cell).floor();
        let max_cx = (hi.x * inv_cell).floor();
        let max_cy = (hi.y * inv_cell).floor();
        let max_cz = (hi.z * inv_cell).floor();
        let dx_f = max_cx - min_cx + 1.0;
        let dy_f = max_cy - min_cy + 1.0;
        let dz_f = max_cz - min_cz + 1.0;
        let limit = (n * 16).max(8192).min(2_000_000) as f64;
        if !(dx_f * dy_f * dz_f <= limit)
            || min_cx < (i32::MIN as f64)
            || max_cx > (i32::MAX as f64)
            || min_cy < (i32::MIN as f64)
            || max_cy > (i32::MAX as f64)
            || min_cz < (i32::MIN as f64)
            || max_cz > (i32::MAX as f64)
        {
            return None;
        }
        let min_c = [min_cx as i32, min_cy as i32, min_cz as i32];
        let dx = dx_f as i32;
        let dy = dy_f as i32;
        let dz = dz_f as i32;
        let ncell = (dx as usize) * (dy as usize) * (dz as usize);
        let mut start = vec![0u32; ncell + 1];
        let mut cell_of_pt = Vec::with_capacity(n);
        let d0 = dx as usize;
        let d01 = (dx as usize) * (dy as usize);
        for p in points {
            let ix = ((p.x * inv_cell).floor() as i32 - min_c[0]).clamp(0, dx - 1) as usize;
            let iy = ((p.y * inv_cell).floor() as i32 - min_c[1]).clamp(0, dy - 1) as usize;
            let iz = ((p.z * inv_cell).floor() as i32 - min_c[2]).clamp(0, dz - 1) as usize;
            let c = iz * d01 + iy * d0 + ix;
            cell_of_pt.push(c as u32);
            start[c + 1] += 1;
        }
        for c in 0..ncell {
            start[c + 1] += start[c];
        }
        let mut fill = start.clone();
        let mut items = vec![0u32; n];
        for (i, &c) in cell_of_pt.iter().enumerate() {
            let pos = fill[c as usize] as usize;
            items[pos] = i as u32;
            fill[c as usize] += 1;
        }
        Some(Self {
            min_c,
            inv_cell,
            dims: [dx, dy, dz],
            start,
            items,
        })
    }

    #[inline(always)]
    pub fn cell_index(&self, cx: i32, cy: i32, cz: i32) -> usize {
        ((cz as usize) * (self.dims[1] as usize) + (cy as usize)) * (self.dims[0] as usize)
            + (cx as usize)
    }

    #[inline(always)]
    pub fn cell_coords(&self, p: Vec3) -> (i32, i32, i32) {
        let cx = (p.x * self.inv_cell).floor() as i32 - self.min_c[0];
        let cy = (p.y * self.inv_cell).floor() as i32 - self.min_c[1];
        let cz = (p.z * self.inv_cell).floor() as i32 - self.min_c[2];
        (cx, cy, cz)
    }

    /// Visit every item in the `(2*r+1)^3` neighborhood around `p` via direct contiguous row slices.
    #[inline]
    pub fn query_cube(&self, p: Vec3, radius_cells: i32, out: &mut Vec<u32>) {
        out.clear();
        let (cx, cy, cz) = self.cell_coords(p);
        let z0 = (cz - radius_cells).max(0);
        let z1 = (cz + radius_cells).min(self.dims[2] - 1);
        let y0 = (cy - radius_cells).max(0);
        let y1 = (cy + radius_cells).min(self.dims[1] - 1);
        let x0 = (cx - radius_cells).max(0);
        let x1 = (cx + radius_cells).min(self.dims[0] - 1);
        if x0 > x1 || y0 > y1 || z0 > z1 {
            return;
        }
        let dx = self.dims[0] as usize;
        let dy = self.dims[1] as usize;
        for z in z0..=z1 {
            let zbase = (z as usize) * dy;
            for y in y0..=y1 {
                let row = (zbase + y as usize) * dx;
                let s = self.start[row + x0 as usize] as usize;
                let e = self.start[row + x1 as usize + 1] as usize;
                if s < e {
                    out.extend_from_slice(&self.items[s..e]);
                }
            }
        }
    }
}
