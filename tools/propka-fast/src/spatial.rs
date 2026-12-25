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
