use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::Path;

extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
    fn pread(fd: i32, buf: *mut u8, count: usize, off: i64) -> isize;
}
const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;

fn pread_exact(fd: i32, buf: &mut [u8], mut offset: u64) -> Result<(), String> {
    let mut done = 0usize;
    while done < buf.len() {
        let n = unsafe {
            pread(
                fd,
                buf[done..].as_mut_ptr(),
                buf.len() - done,
                offset as i64,
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(format!("pread failed at offset {}: {}", offset, err));
        }
        if n == 0 {
            return Err(format!(
                "Unexpected EOF reading trajectory at offset {} (got {}/{})",
                offset,
                done,
                buf.len()
            ));
        }
        done += n as usize;
        offset += n as u64;
    }
    Ok(())
}

struct NetCdfMeta {
    n_frames: usize,
    orig_n_atoms: usize,
    kept_atoms: usize,
    begin: usize,
    stride: usize,
    frame_bytes: usize,
    is_f32: bool,
}

fn parse_netcdf3_header(
    data: &[u8],
    file_len: usize,
    keep_mask: Option<&[bool]>,
) -> Result<NetCdfMeta, String> {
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

    skip_att_list(&mut pos)?;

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
            if recsize == 0 || file_len <= coord_var.begin {
                0
            } else {
                (file_len - coord_var.begin) / recsize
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

    let elem_sz = if coord_var.nc_type == 5 { 4 } else { 8 };
    let stride = if coord_var.is_record {
        recsize
    } else {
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

    let frame_bytes = orig_n_atoms * 3 * elem_sz;
    for f in 0..n_frames {
        let base = coord_var.begin + f * stride;
        if base + frame_bytes > file_len {
            return Err(format!(
                "NetCDF3 truncated at frame {} (need {}, file len {})",
                f,
                base + frame_bytes,
                file_len
            ));
        }
    }

    let _ = coord_var.vsize;
    Ok(NetCdfMeta {
        n_frames,
        orig_n_atoms,
        kept_atoms,
        begin: coord_var.begin,
        stride,
        frame_bytes,
        is_f32: coord_var.nc_type == 5,
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn decode_netcdf3_f32_aos_to_soa_ssse3(
    src: *const u8,
    xs: *mut f32,
    ys: *mut f32,
    zs: *mut f32,
    n: usize,
) {
    use std::arch::x86_64::*;
    const fn shuf(z: i32, y: i32, x: i32, w: i32) -> i32 {
        (z << 6) | (y << 4) | (x << 2) | w
    }
    let bswap = _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    let mut i = 0usize;
    while i + 4 <= n {
        // 4 atoms = 48 bytes = [x0 y0 z0 x1] [y1 z1 x2 y2] [z2 x3 y3 z3]
        let p = src.add(i * 12) as *const __m128i;
        let v0 = _mm_castsi128_ps(_mm_shuffle_epi8(_mm_loadu_si128(p), bswap));
        let v1 = _mm_castsi128_ps(_mm_shuffle_epi8(_mm_loadu_si128(p.add(1)), bswap));
        let v2 = _mm_castsi128_ps(_mm_shuffle_epi8(_mm_loadu_si128(p.add(2)), bswap));

        // x0=v0[0], x1=v0[3], x2=v1[2], x3=v2[1]
        let x_lo = _mm_shuffle_ps(v0, v1, shuf(2, 2, 3, 0)); // [x0, x1, x2, x2]
        let x_hi = _mm_shuffle_ps(v1, v2, shuf(1, 1, 2, 2)); // [x2, x2, x3, x3]
        let xv = _mm_shuffle_ps(x_lo, x_hi, shuf(2, 0, 1, 0)); // [x0, x1, x2, x3]

        // y0=v0[1], y1=v1[0], y2=v1[3], y3=v2[2]
        let y_lo = _mm_shuffle_ps(v0, v1, shuf(0, 0, 1, 1)); // [y0, y0, y1, y1]
        let y_hi = _mm_shuffle_ps(v1, v2, shuf(2, 2, 3, 3)); // [y2, y2, y3, y3]
        let yv = _mm_shuffle_ps(y_lo, y_hi, shuf(2, 0, 2, 0)); // [y0, y1, y2, y3]

        // z0=v0[2], z1=v1[1], z2=v2[0], z3=v2[3]
        let z_lo = _mm_shuffle_ps(v0, v1, shuf(1, 1, 2, 2)); // [z0, z0, z1, z1]
        let z_hi = _mm_shuffle_ps(v2, v2, shuf(3, 3, 0, 0)); // [z2, z2, z3, z3]
        let zv = _mm_shuffle_ps(z_lo, z_hi, shuf(2, 0, 2, 0)); // [z0, z1, z2, z3]

        _mm_storeu_ps(xs.add(i), xv);
        _mm_storeu_ps(ys.add(i), yv);
        _mm_storeu_ps(zs.add(i), zv);
        i += 4;
    }
    while i < n {
        let off = i * 12;
        *xs.add(i) = f32::from_be_bytes(*(src.add(off) as *const [u8; 4]));
        *ys.add(i) = f32::from_be_bytes(*(src.add(off + 4) as *const [u8; 4]));
        *zs.add(i) = f32::from_be_bytes(*(src.add(off + 8) as *const [u8; 4]));
        i += 1;
    }
}

#[inline]
fn decode_netcdf3_frame_into(
    slice: &[u8],
    orig_n_atoms: usize,
    kept_atoms: usize,
    is_f32: bool,
    keep_mask: Option<&[bool]>,
    frame: &mut Frame,
) {
    if is_f32 && keep_mask.is_none() {
        frame.xs.resize(kept_atoms, 0.0);
        frame.ys.resize(kept_atoms, 0.0);
        frame.zs.resize(kept_atoms, 0.0);
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("ssse3") && slice.len() >= kept_atoms * 12 {
                unsafe {
                    decode_netcdf3_f32_aos_to_soa_ssse3(
                        slice.as_ptr(),
                        frame.xs.as_mut_ptr(),
                        frame.ys.as_mut_ptr(),
                        frame.zs.as_mut_ptr(),
                        kept_atoms,
                    );
                }
                return;
            }
        }
        for (((x, y), z), c) in frame
            .xs
            .iter_mut()
            .zip(frame.ys.iter_mut())
            .zip(frame.zs.iter_mut())
            .zip(slice.chunks_exact(12))
        {
            *x = f32::from_be_bytes([c[0], c[1], c[2], c[3]]);
            *y = f32::from_be_bytes([c[4], c[5], c[6], c[7]]);
            *z = f32::from_be_bytes([c[8], c[9], c[10], c[11]]);
        }
        return;
    }

    frame.xs.clear();
    frame.ys.clear();
    frame.zs.clear();
    frame.xs.reserve(kept_atoms);
    frame.ys.reserve(kept_atoms);
    frame.zs.reserve(kept_atoms);

    if is_f32 {
        for (a, c) in slice.chunks_exact(12).enumerate().take(orig_n_atoms) {
            if let Some(m) = keep_mask {
                if !m[a] {
                    continue;
                }
            }
            frame.xs.push(f32::from_be_bytes([c[0], c[1], c[2], c[3]]));
            frame.ys.push(f32::from_be_bytes([c[4], c[5], c[6], c[7]]));
            frame.zs.push(f32::from_be_bytes([c[8], c[9], c[10], c[11]]));
        }
    } else {
        for (a, c) in slice.chunks_exact(24).enumerate().take(orig_n_atoms) {
            if let Some(m) = keep_mask {
                if !m[a] {
                    continue;
                }
            }
            frame
                .xs
                .push(f64::from_be_bytes(c[0..8].try_into().unwrap()) as f32);
            frame
                .ys
                .push(f64::from_be_bytes(c[8..16].try_into().unwrap()) as f32);
            frame
                .zs
                .push(f64::from_be_bytes(c[16..24].try_into().unwrap()) as f32);
        }
    }
}

/// Streaming NetCDF3 reader backed by `pread` into per-worker scratch buffers.
/// Keeps peak RSS proportional to `threads * frame_bytes` instead of full trajectory size.
pub struct NetCdfStream {
    file: File,
    meta: NetCdfMeta,
    keep_mask: Option<Vec<bool>>,
}

impl NetCdfStream {
    /// Open `path` as a streaming NetCDF3 reader; returns `Ok(None)` for non-NetCDF3 files.
    pub fn open(path: &Path, keep_mask: Option<&[bool]>) -> Result<Option<Self>, String> {
        let file = File::open(path)
            .map_err(|e| format!("Failed to open trajectory {}: {}", path.display(), e))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("Failed to stat trajectory {}: {}", path.display(), e))?
            .len() as usize;
        if file_len < 8 {
            return Ok(None);
        }
        let mut magic = [0u8; 4];
        pread_exact(file.as_raw_fd(), &mut magic, 0)?;
        if &magic != b"CDF\x01" && &magic != b"CDF\x02" {
            return Ok(None);
        }

        let mut hdr_len = file_len.min(64 * 1024);
        let meta = loop {
            let mut hdr = vec![0u8; hdr_len];
            pread_exact(file.as_raw_fd(), &mut hdr, 0)?;
            match parse_netcdf3_header(&hdr, file_len, keep_mask) {
                Ok(m) => break m,
                Err(e) if hdr_len < file_len && e.contains("Unexpected EOF") => {
                    hdr_len = (hdr_len * 4).min(file_len);
                }
                Err(e) => return Err(e),
            }
        };

        Ok(Some(NetCdfStream {
            file,
            meta,
            keep_mask: keep_mask.map(|m| m.to_vec()),
        }))
    }

    pub fn n_frames(&self) -> usize {
        self.meta.n_frames
    }

    pub fn n_atoms(&self) -> usize {
        self.meta.kept_atoms
    }

    pub fn read_frame_into(
        &self,
        f: usize,
        raw_buf: &mut Vec<u8>,
        frame: &mut Frame,
    ) -> Result<(), String> {
        if raw_buf.len() < self.meta.frame_bytes {
            raw_buf.resize(self.meta.frame_bytes, 0);
        }
        let offset = (self.meta.begin + f * self.meta.stride) as u64;
        pread_exact(
            self.file.as_raw_fd(),
            &mut raw_buf[..self.meta.frame_bytes],
            offset,
        )?;
        decode_netcdf3_frame_into(
            &raw_buf[..self.meta.frame_bytes],
            self.meta.orig_n_atoms,
            self.meta.kept_atoms,
            self.meta.is_f32,
            self.keep_mask.as_deref(),
            frame,
        );
        Ok(())
    }
}

/// Streaming CHARMM/NAMD/OpenMM DCD reader backed by `pread` into per-worker scratch buffers.
/// Keeps peak RSS proportional to `threads * frame_bytes` instead of full trajectory size,
/// and enables full multi-threaded decoding + field evaluation on DCD trajectories.
pub struct DcdStream {
    file: File,
    is_le: bool,
    orig_n_atoms: usize,
    kept_atoms: usize,
    coord_bytes: usize,
    xyz_block_bytes: usize,
    /// When `frame_offsets` is `None`, frames are stored at fixed stride `xyz_block_bytes`
    /// starting at `data_start` (`n_frames` frames total). When `Some`, stores exact byte
    /// offset of each frame's X-coordinate block (after any per-frame unit-cell block).
    data_start: u64,
    n_frames: usize,
    frame_offsets: Option<Vec<u64>>,
    keep_mask: Option<Vec<bool>>,
}

impl DcdStream {
    /// Open `path` as a streaming DCD reader; returns `Ok(None)` for non-DCD files.
    pub fn open(path: &Path, keep_mask: Option<&[bool]>) -> Result<Option<Self>, String> {
        let file = File::open(path)
            .map_err(|e| format!("Failed to open trajectory {}: {}", path.display(), e))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("Failed to stat trajectory {}: {}", path.display(), e))?
            .len() as usize;

        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let mut probe = [0u8; 8];
        if file_len >= 8 {
            pread_exact(file.as_raw_fd(), &mut probe, 0)?;
        }
        let is_dcd = ext == "dcd" || (file_len >= 8 && &probe[4..8] == b"CORD");
        if !is_dcd {
            return Ok(None);
        }
        if file_len < 100 {
            return Err("DCD file too short".to_string());
        }

        let fd = file.as_raw_fd();
        let mut hdr = [0u8; 92];
        pread_exact(fd, &mut hdr, 0)?;
        let le_hdr = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
        let is_le = le_hdr == 84;
        let decode_u32 = |b: [u8; 4]| -> u32 {
            if is_le {
                u32::from_le_bytes(b)
            } else {
                u32::from_be_bytes(b)
            }
        };
        let pread_u32 = |off: usize| -> Result<u32, String> {
            if off.checked_add(4).map(|e| e > file_len).unwrap_or(true) {
                return Err("Unexpected EOF in DCD".to_string());
            }
            let mut b = [0u8; 4];
            pread_exact(fd, &mut b, off as u64)?;
            Ok(decode_u32(b))
        };

        let hdr_len = decode_u32(hdr[0..4].try_into().unwrap()) as usize;
        if hdr_len != 84 || &hdr[4..8] != b"CORD" {
            return Err("Invalid DCD header (expected CORD)".to_string());
        }
        let has_extra_block = decode_u32(hdr[48..52].try_into().unwrap()) != 0;
        let mut pos = 92usize;

        // Title block
        let title_len = pread_u32(pos)? as usize;
        pos = pos
            .checked_add(4)
            .and_then(|p| p.checked_add(title_len))
            .and_then(|p| p.checked_add(4))
            .ok_or_else(|| "DCD title block length overflow".to_string())?;
        if pos > file_len {
            return Err("Unexpected EOF in DCD title block".to_string());
        }

        // Natoms block
        let natom_blk_len = pread_u32(pos)? as usize;
        if natom_blk_len != 4 {
            return Err("Invalid DCD natom block".to_string());
        }
        let orig_n_atoms = pread_u32(pos + 4)? as usize;
        pos = pos
            .checked_add(12)
            .ok_or_else(|| "DCD header overflow".to_string())?;
        if pos > file_len {
            return Err("Unexpected EOF in DCD natom block".to_string());
        }

        let kept_atoms = match keep_mask {
            Some(m) => {
                if m.len() != orig_n_atoms {
                    return Err(format!(
                        "TIP4P mask length {} != DCD atom count {}",
                        m.len(),
                        orig_n_atoms
                    ));
                }
                m.iter().filter(|&&b| b).count()
            }
            None => orig_n_atoms,
        };

        let coord_bytes = orig_n_atoms
            .checked_mul(4)
            .ok_or_else(|| "DCD coordinate size overflow".to_string())?;
        let single_arr_bytes = coord_bytes
            .checked_add(8)
            .ok_or_else(|| "DCD coordinate block overflow".to_string())?;
        let xyz_block_bytes = single_arr_bytes
            .checked_mul(3)
            .ok_or_else(|| "DCD frame size overflow".to_string())?;

        if !has_extra_block {
            let rem = file_len - pos;
            if rem < 4 {
                return Err("No frames found in DCD".to_string());
            }
            if rem % xyz_block_bytes >= 4 {
                return Err("Unexpected EOF in DCD coordinates".to_string());
            }
            let n_frames = rem / xyz_block_bytes;
            if n_frames == 0 {
                return Err("No frames found in DCD".to_string());
            }
            return Ok(Some(DcdStream {
                file,
                is_le,
                orig_n_atoms,
                kept_atoms,
                coord_bytes,
                xyz_block_bytes,
                data_start: pos as u64,
                n_frames,
                frame_offsets: None,
                keep_mask: keep_mask.map(|m| m.to_vec()),
            }));
        }

        // Extra unit-cell block per frame: scan compact 4-byte headers to record exact offsets.
        let mut frame_offsets = Vec::new();
        while pos + 4 <= file_len {
            let uc_len = pread_u32(pos)? as usize;
            pos = pos
                .checked_add(4)
                .and_then(|p| p.checked_add(uc_len))
                .and_then(|p| p.checked_add(4))
                .ok_or_else(|| "DCD unit-cell block overflow".to_string())?;
            if pos + 4 > file_len {
                break;
            }
            if pos.checked_add(xyz_block_bytes).map(|e| e > file_len).unwrap_or(true) {
                return Err("Unexpected EOF in DCD coordinates".to_string());
            }
            frame_offsets.push(pos as u64);
            pos += xyz_block_bytes;
        }
        if frame_offsets.is_empty() {
            return Err("No frames found in DCD".to_string());
        }
        let n_frames = frame_offsets.len();
        Ok(Some(DcdStream {
            file,
            is_le,
            orig_n_atoms,
            kept_atoms,
            coord_bytes,
            xyz_block_bytes,
            data_start: 0,
            n_frames,
            frame_offsets: Some(frame_offsets),
            keep_mask: keep_mask.map(|m| m.to_vec()),
        }))
    }

    pub fn n_frames(&self) -> usize {
        self.n_frames
    }

    pub fn n_atoms(&self) -> usize {
        self.kept_atoms
    }

    pub fn read_frame_into(
        &self,
        f: usize,
        raw_buf: &mut Vec<u8>,
        frame: &mut Frame,
    ) -> Result<(), String> {
        if raw_buf.len() < self.xyz_block_bytes {
            raw_buf.resize(self.xyz_block_bytes, 0);
        }
        let offset = match &self.frame_offsets {
            Some(offs) => offs[f],
            None => self.data_start + (f as u64) * (self.xyz_block_bytes as u64),
        };
        let slice = &mut raw_buf[..self.xyz_block_bytes];
        pread_exact(self.file.as_raw_fd(), slice, offset)?;

        let single = self.coord_bytes + 8;
        let is_le = self.is_le;
        let read_u32 = |off: usize| -> usize {
            let b: [u8; 4] = slice[off..off + 4].try_into().unwrap();
            (if is_le {
                u32::from_le_bytes(b)
            } else {
                u32::from_be_bytes(b)
            }) as usize
        };
        for axis in 0..3 {
            let blk_len = read_u32(axis * single);
            if blk_len != self.coord_bytes {
                return Err(format!(
                    "DCD coordinate block size {} != {}",
                    blk_len, self.coord_bytes
                ));
            }
        }

        let x_bytes = &slice[4..4 + self.coord_bytes];
        let y_bytes = &slice[single + 4..single + 4 + self.coord_bytes];
        let z_bytes = &slice[2 * single + 4..2 * single + 4 + self.coord_bytes];

        let copy_axis = |src: &[u8], dst: &mut Vec<f32>| {
            if self.keep_mask.is_none() {
                dst.resize(self.kept_atoms, 0.0);
                if cfg!(target_endian = "little") && is_le {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src.as_ptr(),
                            dst.as_mut_ptr() as *mut u8,
                            self.coord_bytes,
                        );
                    }
                } else if is_le {
                    for (d, c) in dst.iter_mut().zip(src.chunks_exact(4)) {
                        *d = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    }
                } else {
                    for (d, c) in dst.iter_mut().zip(src.chunks_exact(4)) {
                        *d = f32::from_be_bytes([c[0], c[1], c[2], c[3]]);
                    }
                }
            } else {
                let mask = self.keep_mask.as_deref().unwrap();
                dst.clear();
                dst.reserve(self.kept_atoms);
                if is_le {
                    for (a, c) in src.chunks_exact(4).enumerate().take(self.orig_n_atoms) {
                        if mask[a] {
                            dst.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                        }
                    }
                } else {
                    for (a, c) in src.chunks_exact(4).enumerate().take(self.orig_n_atoms) {
                        if mask[a] {
                            dst.push(f32::from_be_bytes([c[0], c[1], c[2], c[3]]));
                        }
                    }
                }
            }
        };

        copy_axis(x_bytes, &mut frame.xs);
        copy_axis(y_bytes, &mut frame.ys);
        copy_axis(z_bytes, &mut frame.zs);
        Ok(())
    }
}

/// Unified streaming binary trajectory reader (NetCDF3 `.nc` or CHARMM/NAMD/OpenMM `.dcd`).
pub enum TrajectoryStream {
    NetCdf(NetCdfStream),
    Dcd(DcdStream),
}

impl TrajectoryStream {
    /// Open `path` as a streaming binary trajectory reader; returns `Ok(None)` for text formats.
    pub fn open(path: &Path, keep_mask: Option<&[bool]>) -> Result<Option<Self>, String> {
        if let Some(nc) = NetCdfStream::open(path, keep_mask)? {
            return Ok(Some(TrajectoryStream::NetCdf(nc)));
        }
        if let Some(dcd) = DcdStream::open(path, keep_mask)? {
            return Ok(Some(TrajectoryStream::Dcd(dcd)));
        }
        Ok(None)
    }

    pub fn n_frames(&self) -> usize {
        match self {
            TrajectoryStream::NetCdf(s) => s.n_frames(),
            TrajectoryStream::Dcd(s) => s.n_frames(),
        }
    }

    pub fn n_atoms(&self) -> usize {
        match self {
            TrajectoryStream::NetCdf(s) => s.n_atoms(),
            TrajectoryStream::Dcd(s) => s.n_atoms(),
        }
    }

    pub fn read_frame_into(
        &self,
        f: usize,
        raw_buf: &mut Vec<u8>,
        frame: &mut Frame,
    ) -> Result<(), String> {
        match self {
            TrajectoryStream::NetCdf(s) => s.read_frame_into(f, raw_buf, frame),
            TrajectoryStream::Dcd(s) => s.read_frame_into(f, raw_buf, frame),
        }
    }
}

/// Read-only memory map of a whole file (no copy of multi-GB trajectories into the heap).
struct Mapped {
    ptr: *mut u8,
    len: usize,
}

impl Mapped {
    fn open(path: &Path) -> std::io::Result<Mapped> {
        let f = File::open(path)?;
        let len = f.metadata()?.len() as usize;
        if len == 0 {
            return Ok(Mapped { ptr: std::ptr::null_mut(), len: 0 });
        }
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, f.as_raw_fd(), 0) };
        if ptr as isize == -1 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Mapped { ptr, len })
    }
}

impl std::ops::Deref for Mapped {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

impl Drop for Mapped {
    fn drop(&mut self) {
        if self.len > 0 {
            unsafe { munmap(self.ptr, self.len) };
        }
    }
}

/// Decode frames `0..n` with `decode` on up to `threads` scoped threads (contiguous blocks; the
/// threads simply exit when done, so oversubscription such as `taskset -c 0` cannot livelock).
fn parallel_frames(n: usize, threads: usize, decode: &(dyn Fn(usize) -> Frame + Sync)) -> Vec<Frame> {
    let threads = threads.max(1).min(n.max(1));
    if threads <= 1 || n < 4 {
        return (0..n).map(decode).collect();
    }
    let chunk = n.div_ceil(threads);
    let mut parts: Vec<Vec<Frame>> = Vec::new();
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..n)
            .step_by(chunk)
            .map(|lo| s.spawn(move || (lo..(lo + chunk).min(n)).map(decode).collect::<Vec<Frame>>()))
            .collect();
        parts = hs.into_iter().map(|h| h.join().unwrap()).collect();
    });
    parts.into_iter().flatten().collect()
}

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
    /// Load a trajectory; binary frames are decoded on up to `threads` threads.
    pub fn load(path: &Path, keep_mask: Option<&[bool]>, threads: usize) -> Result<Self, String> {
        let map = Mapped::open(path)
            .map_err(|e| format!("Failed to read trajectory {}: {}", path.display(), e))?;
        let bytes: &[u8] = &map;
        if bytes.len() >= 4 && (&bytes[0..4] == b"CDF\x01" || &bytes[0..4] == b"CDF\x02") {
            return Self::parse_netcdf3(bytes, keep_mask, threads);
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext == "dcd" || (bytes.len() >= 8 && &bytes[4..8] == b"CORD") {
            return Self::parse_dcd(bytes, keep_mask);
        }
        let text = String::from_utf8(bytes.to_vec())
            .map_err(|_| format!("Unrecognized binary trajectory format: {}", path.display()))?;
        if ext == "pqr" {
            Self::parse_pqr(&text, keep_mask)
        } else {
            Self::parse_pdb(&text, keep_mask)
        }
    }

    /// Pure-Rust NetCDF3 Classic (CDF\x01) and 64-bit Offset (CDF\x02) reader for Amber trajectories.
    fn parse_netcdf3(data: &[u8], keep_mask: Option<&[bool]>, threads: usize) -> Result<Self, String> {
        let meta = parse_netcdf3_header(data, data.len(), keep_mask)?;
        let decode = |f: usize| -> Frame {
            let base = meta.begin + f * meta.stride;
            let slice = &data[base..base + meta.frame_bytes];
            let mut frame = Frame {
                xs: Vec::new(),
                ys: Vec::new(),
                zs: Vec::new(),
            };
            decode_netcdf3_frame_into(
                slice,
                meta.orig_n_atoms,
                meta.kept_atoms,
                meta.is_f32,
                keep_mask,
                &mut frame,
            );
            frame
        };
        let frames = parallel_frames(meta.n_frames, threads, &decode);
        Ok(Trajectory {
            frames,
            n_atoms: meta.kept_atoms,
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
