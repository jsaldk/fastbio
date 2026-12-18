use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Frame {
    pub xs: Vec<f32>,
    pub ys: Vec<f32>,
    pub zs: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct Trajectory {
    pub frames: Vec<Frame>,
    pub n_atoms: usize,
}

impl Trajectory {
    pub fn load(path: &Path, keep_mask: Option<&[bool]>) -> Result<Self, String> {
        let bytes = fs::read(path)
            .map_err(|e| format!("Failed to read trajectory {}: {}", path.display(), e))?;
        if bytes.len() >= 4 && (&bytes[0..4] == b"CDF\x01" || &bytes[0..4] == b"CDF\x02") {
            return Self::parse_netcdf3(&bytes, keep_mask);
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext == "dcd" || (bytes.len() >= 8 && &bytes[4..8] == b"CORD") {
            return Self::parse_dcd(&bytes, keep_mask);
        }
        let text = String::from_utf8(bytes)
            .map_err(|_| format!("Unrecognized binary trajectory format: {}", path.display()))?;
        if ext == "pqr" {
            Self::parse_pqr(&text, keep_mask)
        } else {
            Self::parse_pdb(&text, keep_mask)
        }
    }

    /// Pure-Rust NetCDF3 Classic (CDF\x01) and 64-bit Offset (CDF\x02) reader for Amber trajectories.
    fn parse_netcdf3(data: &[u8], keep_mask: Option<&[bool]>) -> Result<Self, String> {
        if data.len() < 8 {
            return Err("NetCDF3 file too short".to_string());
        }
        let is_64bit = match &data[0..4] {
            b"CDF\x01" => false,
            b"CDF\x02" => true,
            _ => return Err("Not a NetCDF3 file".to_string()),
        };

        let mut pos = 4usize;
        let read_u32 = |pos: &mut usize| -> Result<u32, String> {
            if *pos + 4 > data.len() {
                return Err("Unexpected EOF in NetCDF3 header".to_string());
            }
            let v = u32::from_be_bytes([data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]]);
            *pos += 4;
            Ok(v)
        };
        let read_u64 = |pos: &mut usize| -> Result<u64, String> {
            if *pos + 8 > data.len() {
                return Err("Unexpected EOF in NetCDF3 header (u64)".to_string());
            }
            let v = u64::from_be_bytes([
                data[*pos],
                data[*pos + 1],
                data[*pos + 2],
                data[*pos + 3],
                data[*pos + 4],
                data[*pos + 5],
                data[*pos + 6],
                data[*pos + 7],
            ]);
            *pos += 8;
            Ok(v)
        };
        let read_string = |pos: &mut usize| -> Result<String, String> {
            let len = read_u32(pos)? as usize;
            let padded = (len + 3) & !3;
            if *pos + padded > data.len() {
                return Err("Unexpected EOF reading NetCDF3 string".to_string());
            }
            let s = std::str::from_utf8(&data[*pos..*pos + len])
                .unwrap_or("")
                .to_string();
            *pos += padded;
            Ok(s)
        };
        let nc_type_size = |nc_type: u32| -> Result<usize, String> {
            match nc_type {
                1 | 2 => Ok(1), // BYTE, CHAR
                3 => Ok(2),     // SHORT
                4 | 5 => Ok(4), // INT, FLOAT
                6 => Ok(8),     // DOUBLE
                _ => Err(format!("Unknown NetCDF3 type {}", nc_type)),
            }
        };
        let skip_att_list = |pos: &mut usize| -> Result<(), String> {
            let tag = read_u32(pos)?;
            let count = read_u32(pos)?;
            if tag == 0 && count == 0 {
                return Ok(());
            }
            if tag != 12 {
                return Err(format!("Expected NC_ATTRIBUTE (12), got {}", tag));
            }
            for _ in 0..count {
                let _name = read_string(pos)?;
                let nc_type = read_u32(pos)?;
                let nelems = read_u32(pos)? as usize;
                let elem_sz = nc_type_size(nc_type)?;
                let nbytes = nelems * elem_sz;
                let padded = (nbytes + 3) & !3;
                if *pos + padded > data.len() {
                    return Err("Unexpected EOF skipping NetCDF3 attribute".to_string());
                }
                *pos += padded;
            }
            Ok(())
        };

        let numrecs = read_u32(&mut pos)?;

        // dim_list
        let dim_tag = read_u32(&mut pos)?;
        let dim_count = read_u32(&mut pos)?;
        let mut dims: Vec<(String, usize)> = Vec::new();
        let mut unlim_dim_idx: Option<usize> = None;
        if dim_tag == 10 {
            for i in 0..dim_count as usize {
                let name = read_string(&mut pos)?;
                let len = read_u32(&mut pos)? as usize;
                if len == 0 {
                    unlim_dim_idx = Some(i);
                }
                dims.push((name, len));
            }
        } else if !(dim_tag == 0 && dim_count == 0) {
            return Err(format!("Expected NC_DIMENSION (10), got {}", dim_tag));
        }

        // gatt_list
        skip_att_list(&mut pos)?;

        // var_list
        let var_tag = read_u32(&mut pos)?;
        let var_count = read_u32(&mut pos)?;
        if var_tag != 11 {
            return Err(format!("Expected NC_VARIABLE (11), got {}", var_tag));
        }

        struct NcVar {
            name: String,
            dim_ids: Vec<usize>,
            nc_type: u32,
            vsize: usize,
            begin: usize,
            is_record: bool,
        }
        let mut vars = Vec::with_capacity(var_count as usize);
        let mut recsize: usize = 0;

        for _ in 0..var_count {
            let name = read_string(&mut pos)?;
            let ndims = read_u32(&mut pos)? as usize;
            let mut dim_ids = Vec::with_capacity(ndims);
            for _ in 0..ndims {
                dim_ids.push(read_u32(&mut pos)? as usize);
            }
            skip_att_list(&mut pos)?;
            let nc_type = read_u32(&mut pos)?;
            let vsize = read_u32(&mut pos)? as usize;
            let begin = if is_64bit {
                read_u64(&mut pos)? as usize
            } else {
                read_u32(&mut pos)? as usize
            };
            let is_record = !dim_ids.is_empty() && Some(dim_ids[0]) == unlim_dim_idx;
            if is_record {
                // NetCDF3 pads each record variable's vsize to a multiple of 4 bytes (unless only 1 record var of byte/char/short)
                let padded_vsize = (vsize + 3) & !3;
                recsize += padded_vsize;
            }
            vars.push(NcVar {
                name,
                dim_ids,
                nc_type,
                vsize,
                begin,
                is_record,
            });
        }

        let coord_var = vars
            .iter()
            .find(|v| v.name == "coordinates")
            .ok_or_else(|| "NetCDF3 file has no 'coordinates' variable".to_string())?;

        if coord_var.dim_ids.len() != 3 {
            return Err(format!(
                "Expected 3D 'coordinates' variable (frame, atom, spatial), got {}D",
                coord_var.dim_ids.len()
            ));
        }

        let n_frames = if coord_var.is_record {
            if numrecs == u32::MAX {
                if recsize == 0 || data.len() <= coord_var.begin {
                    0
                } else {
                    (data.len() - coord_var.begin) / recsize
                }
            } else {
                numrecs as usize
            }
        } else {
            dims[coord_var.dim_ids[0]].1
        };
        let orig_n_atoms = dims[coord_var.dim_ids[1]].1;
        let spatial = dims[coord_var.dim_ids[2]].1;
        if spatial != 3 {
            return Err(format!("Expected spatial=3 in NetCDF3, got {}", spatial));
        }
        if coord_var.nc_type != 5 && coord_var.nc_type != 6 {
            return Err(format!(
                "Unsupported NetCDF3 coordinates type {} (expected float=5 or double=6)",
                coord_var.nc_type
            ));
        }

        let stride = if coord_var.is_record {
            recsize
        } else {
            let elem_sz = if coord_var.nc_type == 5 { 4 } else { 8 };
            orig_n_atoms * 3 * elem_sz
        };

        let kept_atoms = match keep_mask {
            Some(m) => {
                if m.len() != orig_n_atoms {
                    return Err(format!(
                        "TIP4P mask length {} != NetCDF3 atom count {}",
                        m.len(),
                        orig_n_atoms
                    ));
                }
                m.iter().filter(|&&b| b).count()
            }
            None => orig_n_atoms,
        };

        let mut frames = Vec::with_capacity(n_frames);
        for f in 0..n_frames {
            let base = coord_var.begin + f * stride;
            let elem_sz = if coord_var.nc_type == 5 { 4 } else { 8 };
            let frame_bytes = orig_n_atoms * 3 * elem_sz;
            if base + frame_bytes > data.len() {
                return Err(format!(
                    "NetCDF3 truncated at frame {} (need {}, file len {})",
                    f,
                    base + frame_bytes,
                    data.len()
                ));
            }
            let slice = &data[base..base + frame_bytes];
            let mut xs = Vec::with_capacity(kept_atoms);
            let mut ys = Vec::with_capacity(kept_atoms);
            let mut zs = Vec::with_capacity(kept_atoms);

            if coord_var.nc_type == 5 {
                // Big-endian f32
                for a in 0..orig_n_atoms {
                    if let Some(m) = keep_mask {
                        if !m[a] {
                            continue;
                        }
                    }
                    let off = a * 12;
                    let x = f32::from_be_bytes([slice[off], slice[off + 1], slice[off + 2], slice[off + 3]]);
                    let y = f32::from_be_bytes([slice[off + 4], slice[off + 5], slice[off + 6], slice[off + 7]]);
                    let z = f32::from_be_bytes([slice[off + 8], slice[off + 9], slice[off + 10], slice[off + 11]]);
                    xs.push(x);
                    ys.push(y);
                    zs.push(z);
                }
            } else {
                // Big-endian f64 -> f32
                for a in 0..orig_n_atoms {
                    if let Some(m) = keep_mask {
                        if !m[a] {
                            continue;
                        }
                    }
                    let off = a * 24;
                    let x = f64::from_be_bytes(slice[off..off + 8].try_into().unwrap()) as f32;
                    let y = f64::from_be_bytes(slice[off + 8..off + 16].try_into().unwrap()) as f32;
                    let z = f64::from_be_bytes(slice[off + 16..off + 24].try_into().unwrap()) as f32;
                    xs.push(x);
                    ys.push(y);
                    zs.push(z);
                }
            }
            frames.push(Frame { xs, ys, zs });
        }

        let _ = coord_var.vsize;
        Ok(Trajectory {
            frames,
            n_atoms: kept_atoms,
        })
    }

    /// Pure-Rust CHARMM/NAMD/OpenMM DCD binary trajectory reader.
    fn parse_dcd(data: &[u8], keep_mask: Option<&[bool]>) -> Result<Self, String> {
        if data.len() < 100 {
            return Err("DCD file too short".to_string());
        }
        let le_hdr = u32::from_le_bytes(data[0..4].try_into().unwrap());
        let is_le = le_hdr == 84;
        let read_u32 = |off: usize| -> Result<u32, String> {
            if off + 4 > data.len() {
                return Err("Unexpected EOF in DCD".to_string());
            }
            let b: [u8; 4] = data[off..off + 4].try_into().unwrap();
            Ok(if is_le {
                u32::from_le_bytes(b)
            } else {
                u32::from_be_bytes(b)
            })
        };
        let read_f32 = |off: usize| -> f32 {
            let b: [u8; 4] = data[off..off + 4].try_into().unwrap();
            if is_le {
                f32::from_le_bytes(b)
            } else {
                f32::from_be_bytes(b)
            }
        };

        let hdr_len = read_u32(0)? as usize;
        if hdr_len != 84 || &data[4..8] != b"CORD" {
            return Err("Invalid DCD header (expected CORD)".to_string());
        }
        let has_extra_block = read_u32(4 + 44)? != 0;
        let mut pos = 4 + hdr_len + 4;

        // Title block
        let title_len = read_u32(pos)? as usize;
        pos += 4 + title_len + 4;

        // Natoms block
        let natom_blk_len = read_u32(pos)? as usize;
        if natom_blk_len != 4 {
            return Err("Invalid DCD natom block".to_string());
        }
        let orig_n_atoms = read_u32(pos + 4)? as usize;
        pos += 4 + 4 + 4;

        let kept_atoms = match keep_mask {
            Some(m) => m.iter().filter(|&&b| b).count(),
            None => orig_n_atoms,
        };

        let mut frames = Vec::new();
        while pos + 4 <= data.len() {
            if has_extra_block {
                let uc_len = read_u32(pos)? as usize;
                pos += 4 + uc_len + 4;
            }
            if pos + 4 > data.len() {
                break;
            }
            let read_coord_array = |pos: &mut usize| -> Result<Vec<f32>, String> {
                let blk_len = read_u32(*pos)? as usize;
                if blk_len != orig_n_atoms * 4 {
                    return Err(format!(
                        "DCD coordinate block size {} != {}",
                        blk_len,
                        orig_n_atoms * 4
                    ));
                }
                let start = *pos + 4;
                if start + blk_len + 4 > data.len() {
                    return Err("Unexpected EOF in DCD coordinates".to_string());
                }
                let mut out = Vec::with_capacity(kept_atoms);
                for a in 0..orig_n_atoms {
                    if let Some(m) = keep_mask {
                        if !m[a] {
                            continue;
                        }
                    }
                    out.push(read_f32(start + a * 4));
                }
                *pos = start + blk_len + 4;
                Ok(out)
            };
            let xs = read_coord_array(&mut pos)?;
            let ys = read_coord_array(&mut pos)?;
            let zs = read_coord_array(&mut pos)?;
            frames.push(Frame { xs, ys, zs });
        }

        if frames.is_empty() {
            return Err("No frames found in DCD".to_string());
        }
        Ok(Trajectory {
            frames,
            n_atoms: kept_atoms,
        })
    }

    fn parse_pdb(text: &str, keep_mask: Option<&[bool]>) -> Result<Self, String> {
        let mut frames = Vec::new();
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        let mut zs = Vec::new();
        let mut atom_i = 0usize;

        for line in text.lines() {
            if line.starts_with("ENDMDL") {
                if !xs.is_empty() {
                    frames.push(Frame { xs, ys, zs });
                    xs = Vec::new();
                    ys = Vec::new();
                    zs = Vec::new();
                    atom_i = 0;
                }
                continue;
            }
            if !(line.starts_with("ATOM  ") || line.starts_with("HETATM")) {
                continue;
            }
            if line.len() < 54 {
                continue;
            }
            let keep = keep_mask.map(|m| m.get(atom_i).copied().unwrap_or(true)).unwrap_or(true);
            atom_i += 1;
            if !keep {
                continue;
            }
            let x: f32 = line[30..38].trim().parse().unwrap_or(0.0);
            let y: f32 = line[38..46].trim().parse().unwrap_or(0.0);
            let z: f32 = line[46..54].trim().parse().unwrap_or(0.0);
            xs.push(x);
            ys.push(y);
            zs.push(z);
        }
        if !xs.is_empty() {
            frames.push(Frame { xs, ys, zs });
        }
        if frames.is_empty() {
            return Err("No coordinates found in PDB".to_string());
        }
        let n_atoms = frames[0].xs.len();
        Ok(Trajectory { frames, n_atoms })
    }

    fn parse_pqr(text: &str, keep_mask: Option<&[bool]>) -> Result<Self, String> {
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        let mut zs = Vec::new();
        let mut atom_i = 0usize;
        for line in text.lines() {
            if !(line.starts_with("ATOM") || line.starts_with("HETATM")) {
                continue;
            }
            let toks: Vec<&str> = line.split_whitespace().collect();
            if toks.len() < 10 {
                continue;
            }
            let keep = keep_mask.map(|m| m.get(atom_i).copied().unwrap_or(true)).unwrap_or(true);
            atom_i += 1;
            if !keep {
                continue;
            }
            let off = if toks.len() >= 11 { 6 } else { 5 };
            let x: f32 = toks[off].parse().unwrap_or(0.0);
            let y: f32 = toks[off + 1].parse().unwrap_or(0.0);
            let z: f32 = toks[off + 2].parse().unwrap_or(0.0);
            xs.push(x);
            ys.push(y);
            zs.push(z);
        }
        if xs.is_empty() {
            return Err("No coordinates found in PQR".to_string());
        }
        let n_atoms = xs.len();
        Ok(Trajectory {
            frames: vec![Frame { xs, ys, zs }],
            n_atoms,
        })
    }
}
