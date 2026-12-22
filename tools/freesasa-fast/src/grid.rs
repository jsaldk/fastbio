//! Cache-friendly flat 3D spatial cell grid with SoA atom reordering (f64 + padded f32).

pub struct SpatialGrid {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub cell_start: Vec<u32>,
    pub cell_end: Vec<u32>,
    /// Cell-ordered f64 SoA coordinates & expanded radii (vdw + probe, or 0 if vdw <= 0)
    pub sx: Vec<f64>,
    pub sy: Vec<f64>,
    pub sz: Vec<f64>,
    pub sr: Vec<f64>,
    pub sr2: Vec<f64>,
    /// Cell-ordered f32 SoA copies padded with 16 sentinel entries at the end for safe SIMD loads
    pub sx32: Vec<f32>,
    pub sy32: Vec<f32>,
    pub sz32: Vec<f32>,
    pub sr32: Vec<f32>,
    pub sr2_32: Vec<f32>,
    /// Original atom index for each sorted slot
    pub orig_idx: Vec<u32>,
    /// Cell coordinates (cx, cy, cz) for each sorted slot
    pub slot_cx: Vec<u16>,
    pub slot_cy: Vec<u16>,
    pub slot_cz: Vec<u16>,
}

impl SpatialGrid {
    pub fn build(x: &[f64], y: &[f64], z: &[f64], r_exp: &[f64]) -> Self {
        let n = x.len();
        if n == 0 {
            return Self {
                nx: 1,
                ny: 1,
                nz: 1,
                cell_start: vec![0],
                cell_end: vec![0],
                sx: Vec::new(),
                sy: Vec::new(),
                sz: Vec::new(),
                sr: Vec::new(),
                sr2: Vec::new(),
                sx32: vec![0.0; 16],
                sy32: vec![0.0; 16],
                sz32: vec![0.0; 16],
                sr32: vec![0.0; 16],
                sr2_32: vec![0.0; 16],
                orig_idx: Vec::new(),
                slot_cx: Vec::new(),
                slot_cy: Vec::new(),
                slot_cz: Vec::new(),
            };
        }

        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut min_z = f64::INFINITY;
        let mut max_z = f64::NEG_INFINITY;
        let mut max_r = 0.0_f64;

        for i in 0..n {
            let xi = x[i];
            let yi = y[i];
            let zi = z[i];
            let ri = r_exp[i];
            if xi < min_x { min_x = xi; }
            if xi > max_x { max_x = xi; }
            if yi < min_y { min_y = yi; }
            if yi > max_y { max_y = yi; }
            if zi < min_z { min_z = zi; }
            if zi > max_z { max_z = zi; }
            if ri > max_r { max_r = ri; }
        }

        let mut cell_size = (2.0 * max_r).max(1.0);
        let span_x = (max_x - min_x).max(0.0);
        let span_y = (max_y - min_y).max(0.0);
        let span_z = (max_z - min_z).max(0.0);

        const MAX_CELLS: usize = 2_097_152;
        const MAX_DIM: usize = 512;
        loop {
            let nx = ((span_x / cell_size).floor() as usize + 1).max(1);
            let ny = ((span_y / cell_size).floor() as usize + 1).max(1);
            let nz = ((span_z / cell_size).floor() as usize + 1).max(1);
            let total = nx.saturating_mul(ny).saturating_mul(nz);
            if total <= MAX_CELLS && nx <= MAX_DIM && ny <= MAX_DIM && nz <= MAX_DIM {
                break;
            }
            cell_size *= 1.5;
        }

        let inv_cell = 1.0 / cell_size;
        let nx = ((span_x * inv_cell).floor() as usize + 1).max(1);
        let ny = ((span_y * inv_cell).floor() as usize + 1).max(1);
        let nz = ((span_z * inv_cell).floor() as usize + 1).max(1);
        let n_cells = nx * ny * nz;

        let mut counts = vec![0u32; n_cells];
        let mut atom_cell = vec![0u32; n];
        let mut raw_cx = vec![0u16; n];
        let mut raw_cy = vec![0u16; n];
        let mut raw_cz = vec![0u16; n];

        let ny_nz = ny * nz;
        for i in 0..n {
            let cx = (((x[i] - min_x) * inv_cell).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
            let cy = (((y[i] - min_y) * inv_cell).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
            let cz = (((z[i] - min_z) * inv_cell).floor() as isize).clamp(0, (nz - 1) as isize) as usize;
            let c = cx * ny_nz + cy * nz + cz;
            atom_cell[i] = c as u32;
            raw_cx[i] = cx as u16;
            raw_cy[i] = cy as u16;
            raw_cz[i] = cz as u16;
            counts[c] += 1;
        }

        let mut cell_start = vec![0u32; n_cells];
        let mut cell_end = vec![0u32; n_cells];
        let mut cursor = 0u32;
        for c in 0..n_cells {
            cell_start[c] = cursor;
            cursor += counts[c];
            cell_end[c] = cursor;
        }

        let mut write_pos = cell_start.clone();
        let mut sx = vec![0.0_f64; n];
        let mut sy = vec![0.0_f64; n];
        let mut sz = vec![0.0_f64; n];
        let mut sr = vec![0.0_f64; n];
        let mut sr2 = vec![0.0_f64; n];

        let n_pad = n + 16;
        let mut sx32 = vec![0.0_f32; n_pad];
        let mut sy32 = vec![0.0_f32; n_pad];
        let mut sz32 = vec![0.0_f32; n_pad];
        let mut sr32 = vec![0.0_f32; n_pad];
        let mut sr2_32 = vec![0.0_f32; n_pad];

        let mut orig_idx = vec![0u32; n];
        let mut slot_cx = vec![0u16; n];
        let mut slot_cy = vec![0u16; n];
        let mut slot_cz = vec![0u16; n];

        // Shift f32 coordinates relative to min corner to maximize float mantissa precision!
        for i in 0..n {
            let c = atom_cell[i] as usize;
            let dst = write_pos[c] as usize;
            write_pos[c] += 1;
            let xi = x[i];
            let yi = y[i];
            let zi = z[i];
            let r = r_exp[i];
            let r2 = r * r;

            sx[dst] = xi;
            sy[dst] = yi;
            sz[dst] = zi;
            sr[dst] = r;
            sr2[dst] = r2;

            sx32[dst] = (xi - min_x) as f32;
            sy32[dst] = (yi - min_y) as f32;
            sz32[dst] = (zi - min_z) as f32;
            sr32[dst] = r as f32;
            sr2_32[dst] = r2 as f32;

            orig_idx[dst] = i as u32;
            slot_cx[dst] = raw_cx[i];
            slot_cy[dst] = raw_cy[i];
            slot_cz[dst] = raw_cz[i];
        }

        Self {
            nx,
            ny,
            nz,
            cell_start,
            cell_end,
            sx,
            sy,
            sz,
            sr,
            sr2,
            sx32,
            sy32,
            sz32,
            sr32,
            sr2_32,
            orig_idx,
            slot_cx,
            slot_cy,
            slot_cz,
        }
    }
}
