use std::collections::{BTreeSet, HashMap};

pub type Vec3 = [f64; 3];
pub type Mat3 = [[f64; 3]; 3];

#[inline]
pub fn sub3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn dist2(a: Vec3, b: Vec3) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

/// Apply row-vector transform `p @ R + t`.
#[inline]
pub fn transform_pt(p: Vec3, r: &Mat3, t: Vec3) -> Vec3 {
    [
        p[0] * r[0][0] + p[1] * r[1][0] + p[2] * r[2][0] + t[0],
        p[0] * r[0][1] + p[1] * r[1][1] + p[2] * r[2][1] + t[1],
        p[0] * r[0][2] + p[1] * r[1][2] + p[2] * r[2][2] + t[2],
    ]
}

/// Pure-Rust Horn quaternion Kabsch superposition.
/// Finds proper rotation `R` (`det(R) = +1`) and translation `t` minimizing `||(P @ R + t) - Q||_F`.
/// Returns `(R, t, rmsd)`.
pub fn kabsch(p: &[Vec3], q: &[Vec3]) -> (Mat3, Vec3, f64) {
    assert_eq!(p.len(), q.len());
    let n = p.len();
    assert!(n >= 1);

    let inv_n = 1.0 / (n as f64);
    let mut p_mean = [0.0f64; 3];
    let mut q_mean = [0.0f64; 3];
    for i in 0..n {
        for k in 0..3 {
            p_mean[k] += p[i][k];
            q_mean[k] += q[i][k];
        }
    }
    for k in 0..3 {
        p_mean[k] *= inv_n;
        q_mean[k] *= inv_n;
    }

    // Cross-covariance H = Pc^T @ Qc
    let mut h = [[0.0f64; 3]; 3];
    for i in 0..n {
        let pc = sub3(p[i], p_mean);
        let qc = sub3(q[i], q_mean);
        for a in 0..3 {
            for b in 0..3 {
                h[a][b] += pc[a] * qc[b];
            }
        }
    }

    let sxx = h[0][0];
    let sxy = h[0][1];
    let sxz = h[0][2];
    let syx = h[1][0];
    let syy = h[1][1];
    let syz = h[1][2];
    let szx = h[2][0];
    let szy = h[2][1];
    let szz = h[2][2];

    // Davenport / Horn 4x4 real symmetric matrix N
    let mut a = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];
    let mut v = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    // Cyclic Jacobi eigensolver for 4x4 symmetric matrix (converges to <1e-15 in <10 sweeps)
    for _ in 0..50 {
        let mut max_off = 0.0f64;
        let mut ip = 0usize;
        let mut iq = 1usize;
        for i in 0..4 {
            for j in (i + 1)..4 {
                let val = a[i][j].abs();
                if val > max_off {
                    max_off = val;
                    ip = i;
                    iq = j;
                }
            }
        }
        if max_off < 1e-15 {
            break;
        }
        let app = a[ip][ip];
        let aqq = a[iq][iq];
        let apq = a[ip][iq];
        let tau = (aqq - app) / (2.0 * apq);
        let t_rot = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t_rot * t_rot).sqrt();
        let s = t_rot * c;

        a[ip][ip] = app - t_rot * apq;
        a[iq][iq] = aqq + t_rot * apq;
        a[ip][iq] = 0.0;
        a[iq][ip] = 0.0;

        for k in 0..4 {
            if k != ip && k != iq {
                let akp = a[k][ip];
                let akq = a[k][iq];
                a[k][ip] = c * akp - s * akq;
                a[ip][k] = a[k][ip];
                a[k][iq] = s * akp + c * akq;
                a[iq][k] = a[k][iq];
            }
        }
        for k in 0..4 {
            let vkp = v[k][ip];
            let vkq = v[k][iq];
            v[k][ip] = c * vkp - s * vkq;
            v[k][iq] = s * vkp + c * vkq;
        }
    }

    // Pick eigenvector with maximum eigenvalue
    let mut best = 0usize;
    for i in 1..4 {
        if a[i][i] > a[best][best] {
            best = i;
        }
    }
    let mut w = v[0][best];
    let mut x = v[1][best];
    let mut y = v[2][best];
    let mut z = v[3][best];
    let norm = (w * w + x * x + y * y + z * z).sqrt();
    if norm > 0.0 {
        w /= norm;
        x /= norm;
        y /= norm;
        z /= norm;
    } else {
        w = 1.0;
        x = 0.0;
        y = 0.0;
        z = 0.0;
    }

    // R = R_col(q)^T for row-vector convention (p @ R + t)
    let r: Mat3 = [
        [
            w * w + x * x - y * y - z * z,
            2.0 * (x * y + w * z),
            2.0 * (x * z - w * y),
        ],
        [
            2.0 * (x * y - w * z),
            w * w - x * x + y * y - z * z,
            2.0 * (y * z + w * x),
        ],
        [
            2.0 * (x * z + w * y),
            2.0 * (y * z - w * x),
            w * w - x * x - y * y + z * z,
        ],
    ];

    let p_rot = transform_pt(p_mean, &r, [0.0, 0.0, 0.0]);
    let t = sub3(q_mean, p_rot);

    let mut sum_sq = 0.0f64;
    for i in 0..n {
        let pred = transform_pt(p[i], &r, t);
        sum_sq += dist2(pred, q[i]);
    }
    let rmsd = (sum_sq * inv_n).sqrt();
    (r, t, rmsd)
}

/// 3D spatial-hash grid for O(1) clash and minimum-distance queries.
pub struct SpatialGrid {
    inv_cell: f64,
    cell_size: f64,
    cells: HashMap<(i32, i32, i32), Vec<Vec3>>,
    all_pts: Vec<Vec3>,
}

impl SpatialGrid {
    pub fn build(pts: &[Vec3], cell_size: f64) -> Self {
        let inv_cell = 1.0 / cell_size;
        let mut cells: HashMap<(i32, i32, i32), Vec<Vec3>> =
            HashMap::with_capacity(pts.len() / 2 + 16);
        for &p in pts {
            let key = (
                (p[0] * inv_cell).floor() as i32,
                (p[1] * inv_cell).floor() as i32,
                (p[2] * inv_cell).floor() as i32,
            );
            cells.entry(key).or_default().push(p);
        }
        Self {
            inv_cell,
            cell_size,
            cells,
            all_pts: pts.to_vec(),
        }
    }

    /// Exact minimum Euclidean distance from `pt` to any point in the grid.
    /// Fast path: checks 27 neighboring cells; if minimum <= cell_size, guaranteed exact!
    /// Fallback: if no neighbor within cell_size, scans `all_pts` so exact distance is always returned.
    #[inline]
    pub fn min_dist(&self, pt: Vec3) -> f64 {
        if self.all_pts.is_empty() {
            return f64::INFINITY;
        }
        let cx = (pt[0] * self.inv_cell).floor() as i32;
        let cy = (pt[1] * self.inv_cell).floor() as i32;
        let cz = (pt[2] * self.inv_cell).floor() as i32;
        let mut best2 = f64::INFINITY;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = self.cells.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &q in bucket {
                            let d2 = dist2(pt, q);
                            if d2 < best2 {
                                best2 = d2;
                            }
                        }
                    }
                }
            }
        }
        let c2 = self.cell_size * self.cell_size;
        if best2 <= c2 {
            return best2.sqrt();
        }
        // Fallback exact scan (rare: only for ligand atoms > cell_size away from receptor)
        for &q in &self.all_pts {
            let d2 = dist2(pt, q);
            if d2 < best2 {
                best2 = d2;
            }
        }
        best2.sqrt()
    }
}

pub struct ParsedStructure {
    pub ca_by_idx1: HashMap<usize, Vec3>,
    pub resseq_by_idx1: HashMap<usize, i32>,
    pub idx1_by_resseq: HashMap<i32, usize>,
    pub bb_coords: Vec<Vec3>,
    pub heavy_coords: Vec<Vec3>,
    pub n_residues: usize,
}

/// Parse PDB or mmCIF protein coordinates matching `analyze_ligands.py::parse_pdb_chain`.
pub fn parse_structure_text(text: &str, is_cif: bool) -> ParsedStructure {
    if is_cif {
        parse_mmcif_chain(text)
    } else {
        parse_pdb_chain(text)
    }
}

pub fn parse_pdb_chain(text: &str) -> ParsedStructure {
    let mut res_key_to_idx: HashMap<(u8, String, u8), usize> = HashMap::new();
    let mut ca_by_idx1: HashMap<usize, Vec3> = HashMap::new();
    let mut resseq_by_idx1: HashMap<usize, i32> = HashMap::new();
    let mut idx1_by_resseq: HashMap<i32, usize> = HashMap::new();
    let mut bb_coords: Vec<Vec3> = Vec::new();
    let mut heavy_coords: Vec<Vec3> = Vec::new();
    let mut n_residues: usize = 0;

    for line in text.lines() {
        if !line.starts_with("ATOM  ") || line.len() < 54 {
            continue;
        }
        let b = line.as_bytes();
        let alt = b[16];
        if alt != b' ' && alt != b'A' && alt != b'1' {
            continue;
        }
        let atom_name = line[12..16].trim();
        let element = if line.len() >= 78 {
            line[76..78].trim()
        } else {
            ""
        };
        if element == "H" || (element.is_empty() && atom_name.starts_with('H')) {
            continue;
        }
        let x: f64 = match line[30..38].trim().parse() {
            Ok(v) => v,
            Err(_) => continue,
        };
        let y: f64 = match line[38..46].trim().parse() {
            Ok(v) => v,
            Err(_) => continue,
        };
        let z: f64 = match line[46..54].trim().parse() {
            Ok(v) => v,
            Err(_) => continue,
        };
        let chain = b[21];
        let resseq_s = line[22..26].trim();
        let icode = b[26];
        let rkey = (chain, resseq_s.to_string(), icode);
        let idx1 = if let Some(&existing) = res_key_to_idx.get(&rkey) {
            existing
        } else {
            n_residues += 1;
            let idx1 = n_residues;
            res_key_to_idx.insert(rkey, idx1);
            let resseq: i32 = resseq_s.parse().unwrap_or(idx1 as i32);
            resseq_by_idx1.insert(idx1, resseq);
            idx1_by_resseq.entry(resseq).or_insert(idx1);
            idx1
        };
        let pt = [x, y, z];
        if atom_name == "CA" {
            ca_by_idx1.insert(idx1, pt);
        }
        if matches!(atom_name, "N" | "CA" | "C" | "O") {
            bb_coords.push(pt);
        }
        heavy_coords.push(pt);
    }

    ParsedStructure {
        ca_by_idx1,
        resseq_by_idx1,
        idx1_by_resseq,
        bb_coords,
        heavy_coords,
        n_residues,
    }
}

/// Lightweight mmCIF `_atom_site.` parser (handles standard PDBx/mmCIF files).
pub fn parse_mmcif_chain(text: &str) -> ParsedStructure {
    let mut res_key_to_idx: HashMap<(String, String, String), usize> = HashMap::new();
    let mut ca_by_idx1: HashMap<usize, Vec3> = HashMap::new();
    let mut resseq_by_idx1: HashMap<usize, i32> = HashMap::new();
    let mut idx1_by_resseq: HashMap<i32, usize> = HashMap::new();
    let mut bb_coords: Vec<Vec3> = Vec::new();
    let mut heavy_coords: Vec<Vec3> = Vec::new();
    let mut n_residues: usize = 0;

    let mut in_atom_site = false;
    let mut cols: Vec<String> = Vec::new();
    let mut c_group = None;
    let mut c_atom = None;
    let mut c_alt = None;
    let mut c_chain = None;
    let mut c_seq = None;
    let mut c_ins = None;
    let mut c_elem = None;
    let mut c_x = None;
    let mut c_y = None;
    let mut c_z = None;
    let mut c_model = None;

    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            if in_atom_site && !cols.is_empty() && line.starts_with('#') {
                in_atom_site = false;
            }
            continue;
        }
        if line == "loop_" {
            in_atom_site = false;
            cols.clear();
            continue;
        }
        if line.starts_with("_atom_site.") {
            in_atom_site = true;
            let idx = cols.len();
            match line {
                "_atom_site.group_PDB" => c_group = Some(idx),
                "_atom_site.label_atom_id" | "_atom_site.auth_atom_id" => {
                    if c_atom.is_none() || line == "_atom_site.label_atom_id" {
                        c_atom = Some(idx);
                    }
                }
                "_atom_site.label_alt_id" => c_alt = Some(idx),
                "_atom_site.auth_asym_id" => c_chain = Some(idx),
                "_atom_site.label_asym_id" => {
                    if c_chain.is_none() {
                        c_chain = Some(idx);
                    }
                }
                "_atom_site.auth_seq_id" => c_seq = Some(idx),
                "_atom_site.label_seq_id" => {
                    if c_seq.is_none() {
                        c_seq = Some(idx);
                    }
                }
                "_atom_site.pdbx_PDB_ins_code" => c_ins = Some(idx),
                "_atom_site.type_symbol" => c_elem = Some(idx),
                "_atom_site.Cartn_x" => c_x = Some(idx),
                "_atom_site.Cartn_y" => c_y = Some(idx),
                "_atom_site.Cartn_z" => c_z = Some(idx),
                "_atom_site.pdbx_PDB_model_num" => c_model = Some(idx),
                _ => {}
            }
            cols.push(line.to_string());
            continue;
        }
        if line.starts_with('_') {
            in_atom_site = false;
            continue;
        }
        if !in_atom_site {
            continue;
        }
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.len() < cols.len() {
            continue;
        }
        if let Some(im) = c_model {
            if toks[im] != "1" {
                continue;
            }
        }
        if let Some(ig) = c_group {
            if toks[ig] != "ATOM" {
                continue;
            }
        }
        if let Some(ia) = c_alt {
            let a = toks[ia];
            if a != "." && a != "?" && a != "A" && a != "1" {
                continue;
            }
        }
        let atom_name = c_atom.map(|i| toks[i].trim_matches('"')).unwrap_or("");
        let elem = c_elem.map(|i| toks[i]).unwrap_or("");
        if elem == "H" || elem == "D" || (elem.is_empty() && atom_name.starts_with('H')) {
            continue;
        }
        let (Some(ix), Some(iy), Some(iz)) = (c_x, c_y, c_z) else {
            continue;
        };
        let (Ok(x), Ok(y), Ok(z)) = (
            toks[ix].parse::<f64>(),
            toks[iy].parse::<f64>(),
            toks[iz].parse::<f64>(),
        ) else {
            continue;
        };
        let chain = c_chain.map(|i| toks[i]).unwrap_or("A").to_string();
        let seq = c_seq.map(|i| toks[i]).unwrap_or("0").to_string();
        let ins = c_ins.map(|i| toks[i]).unwrap_or("?").to_string();
        let rkey = (chain, seq.clone(), ins);
        let idx1 = if let Some(&existing) = res_key_to_idx.get(&rkey) {
            existing
        } else {
            n_residues += 1;
            let idx1 = n_residues;
            res_key_to_idx.insert(rkey, idx1);
            let resseq: i32 = seq.parse().unwrap_or(idx1 as i32);
            resseq_by_idx1.insert(idx1, resseq);
            idx1_by_resseq.entry(resseq).or_insert(idx1);
            idx1
        };
        let pt = [x, y, z];
        if atom_name == "CA" {
            ca_by_idx1.insert(idx1, pt);
        }
        if matches!(atom_name, "N" | "CA" | "C" | "O") {
            bb_coords.push(pt);
        }
        heavy_coords.push(pt);
    }

    ParsedStructure {
        ca_by_idx1,
        resseq_by_idx1,
        idx1_by_resseq,
        bb_coords,
        heavy_coords,
        n_residues,
    }
}

pub fn parse_ligand_pdb(text: &str) -> Vec<Vec3> {
    let mut coords = Vec::new();
    for line in text.lines() {
        if !(line.starts_with("HETATM") || line.starts_with("ATOM  ")) || line.len() < 54 {
            continue;
        }
        let atom_name = line[12..16].trim();
        let element = if line.len() >= 78 {
            line[76..78].trim()
        } else {
            ""
        };
        if element == "H" || (element.is_empty() && atom_name.starts_with('H')) {
            continue;
        }
        let (Ok(x), Ok(y), Ok(z)) = (
            line[30..38].trim().parse::<f64>(),
            line[38..46].trim().parse::<f64>(),
            line[46..54].trim().parse::<f64>(),
        ) else {
            continue;
        };
        coords.push([x, y, z]);
    }
    coords
}

pub fn parse_renum_site_indices(s: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for tok in s.split_whitespace() {
        let b = tok.as_bytes();
        if b.len() >= 2 && b[0].is_ascii_alphabetic() {
            if let Ok(n) = tok[1..].parse::<usize>() {
                out.push(n);
            }
        }
    }
    out
}

pub fn map_alignment_positions(
    qstart: usize,
    tstart: usize,
    qaln: &str,
    taln: &str,
) -> HashMap<usize, usize> {
    let mut qpos = qstart;
    let mut tpos = tstart;
    let mut t2q = HashMap::new();
    for (qa, ta) in qaln.bytes().zip(taln.bytes()) {
        let q_has = qa != b'-';
        let t_has = ta != b'-';
        if q_has && t_has {
            t2q.insert(tpos, qpos);
        }
        if q_has {
            qpos += 1;
        }
        if t_has {
            tpos += 1;
        }
    }
    t2q
}

pub struct TransferResult {
    pub n_fit: usize,
    pub site_rmsd: f64,
    pub r: Mat3,
    pub t: Vec3,
    pub lig_n_atoms: usize,
    pub bb_clash_count: usize,
    pub bb_clash_frac: f64,
    pub min_bb_dist: f64,
    pub allatom_clash_count: usize,
    pub allatom_clash_frac: f64,
    pub min_allatom_dist: f64,
}

/// Run site+shell Kabsch superposition and spatial-hash clash evaluation.
/// Matches `analyze_ligands.py::evaluate_3d_transfer`.
pub fn evaluate_transfer(
    q_struct: &ParsedStructure,
    d_struct: &ParsedStructure,
    d_lig_coords: &[Vec3],
    t2q: &HashMap<usize, usize>,
    site_t_indices: Option<&[usize]>,
    shell_a: f64,
    bb_clash_thresh: f64,
    allatom_clash_thresh: f64,
) -> Result<TransferResult, String> {
    let mut fit_t: BTreeSet<usize> = BTreeSet::new();

    if let Some(site_idx) = site_t_indices {
        let mut d_site_pts: Vec<Vec3> = Vec::new();
        for &ti in site_idx {
            if t2q.contains_key(&ti) {
                if let Some(&ca) = d_struct.ca_by_idx1.get(&ti) {
                    fit_t.insert(ti);
                    d_site_pts.push(ca);
                }
            }
        }
        if !d_site_pts.is_empty() && shell_a > 0.0 {
            let shell2 = shell_a * shell_a;
            for (&ti, &ca) in &d_struct.ca_by_idx1 {
                if fit_t.contains(&ti) || !t2q.contains_key(&ti) {
                    continue;
                }
                if d_site_pts.iter().any(|&sp| dist2(sp, ca) <= shell2) {
                    fit_t.insert(ti);
                }
            }
        }
    } else {
        for &ti in t2q.keys() {
            fit_t.insert(ti);
        }
    }

    let mut p_pts = Vec::with_capacity(fit_t.len());
    let mut q_pts = Vec::with_capacity(fit_t.len());
    for ti in fit_t {
        if let Some(&qi) = t2q.get(&ti) {
            if let (Some(&dp), Some(&qp)) = (d_struct.ca_by_idx1.get(&ti), q_struct.ca_by_idx1.get(&qi)) {
                p_pts.push(dp);
                q_pts.push(qp);
            }
        }
    }

    let n_fit = p_pts.len();
    if n_fit < 3 {
        return Err(format!("too few aligned C-alpha pairs for Kabsch fit: {n_fit}"));
    }

    let (r, t, site_rmsd) = kabsch(&p_pts, &q_pts);

    let lig_n_atoms = d_lig_coords.len();
    let mut bb_clash_count = 0usize;
    let mut allatom_clash_count = 0usize;
    let mut min_bb_dist = f64::INFINITY;
    let mut min_allatom_dist = f64::INFINITY;

    if lig_n_atoms > 0 {
        let bb_grid = SpatialGrid::build(&q_struct.bb_coords, 4.0);
        let heavy_grid = SpatialGrid::build(&q_struct.heavy_coords, 3.5);
        for &lp in d_lig_coords {
            let lq = transform_pt(lp, &r, t);
            let d_bb = bb_grid.min_dist(lq);
            if d_bb < min_bb_dist {
                min_bb_dist = d_bb;
            }
            if d_bb < bb_clash_thresh {
                bb_clash_count += 1;
            }
            let d_all = heavy_grid.min_dist(lq);
            if d_all < min_allatom_dist {
                min_allatom_dist = d_all;
            }
            if d_all < allatom_clash_thresh {
                allatom_clash_count += 1;
            }
        }
    }

    let bb_clash_frac = if lig_n_atoms > 0 {
        (bb_clash_count as f64) / (lig_n_atoms as f64)
    } else {
        f64::NAN
    };
    let allatom_clash_frac = if lig_n_atoms > 0 {
        (allatom_clash_count as f64) / (lig_n_atoms as f64)
    } else {
        f64::NAN
    };

    Ok(TransferResult {
        n_fit,
        site_rmsd,
        r,
        t,
        lig_n_atoms,
        bb_clash_count,
        bb_clash_frac,
        min_bb_dist,
        allatom_clash_count,
        allatom_clash_frac,
        min_allatom_dist,
    })
}

pub fn transform_ligand_pdb_lines(lig_text: &str, r: &Mat3, t: Vec3, chain_id: char) -> Vec<String> {
    let mut out = Vec::new();
    for line in lig_text.lines() {
        if !(line.starts_with("HETATM") || line.starts_with("ATOM  ")) || line.len() < 54 {
            continue;
        }
        let (Ok(x), Ok(y), Ok(z)) = (
            line[30..38].trim().parse::<f64>(),
            line[38..46].trim().parse::<f64>(),
            line[46..54].trim().parse::<f64>(),
        ) else {
            continue;
        };
        let p = transform_pt([x, y, z], r, t);
        let mut s = String::with_capacity(line.len().max(80));
        s.push_str(&line[..21]);
        s.push(chain_id);
        s.push_str(&line[22..30]);
        s.push_str(&format!("{:8.3}{:8.3}{:8.3}", p[0], p[1], p[2]));
        if line.len() > 54 {
            s.push_str(&line[54..]);
        }
        out.push(s);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kabsch_exact_rigid_motion() {
        // Known proper rotation (90 deg about Z then 30 deg about X) + translation
        let pts: Vec<Vec3> = vec![
            [1.0, 2.0, 3.0],
            [4.5, -1.2, 0.8],
            [-2.3, 3.7, -4.1],
            [0.2, -5.1, 2.4],
            [6.1, 1.8, -1.9],
        ];
        let th = 0.7f64;
        let r_true: Mat3 = [
            [th.cos(), th.sin(), 0.0],
            [-th.sin(), th.cos(), 0.0],
            [0.0, 0.0, 1.0],
        ];
        let t_true: Vec3 = [10.5, -3.2, 7.8];
        let q: Vec<Vec3> = pts.iter().map(|&p| transform_pt(p, &r_true, t_true)).collect();
        let (r, t, rmsd) = kabsch(&pts, &q);
        assert!(rmsd < 1e-12, "rmsd={rmsd}");
        for a in 0..3 {
            assert!((t[a] - t_true[a]).abs() < 1e-11);
            for b in 0..3 {
                assert!((r[a][b] - r_true[a][b]).abs() < 1e-11);
            }
        }
    }
}
