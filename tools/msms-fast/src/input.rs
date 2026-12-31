//! Input parsers for .xyzr, .xyzrn, .pdb, .cif (plus .gz compressed variants).
//! Direct PDB/mmCIF inputs assign standard Connolly united-atom van der Waals
//! radii matching MSMS's pdb_to_xyzr convention.

use crate::gzip::read_file_maybe_gz;
use std::path::Path;

pub struct AtomSet {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<f64>,
    pub r: Vec<f64>,
    pub names_buf: Vec<u8>,
    pub names_off: Vec<u32>,
    pub has_names: bool,
    pub r_min: f64,
    pub r_max: f64,
}

impl AtomSet {
    pub fn len(&self) -> usize {
        self.x.len()
    }

    #[inline]
    pub fn name_bytes(&self, idx: usize) -> &[u8] {
        if idx + 1 >= self.names_off.len() {
            return b"";
        }
        let s = self.names_off[idx] as usize;
        let e = self.names_off[idx + 1] as usize;
        &self.names_buf[s..e]
    }
}

/// Exact IEEE-754 fast ASCII decimal parser (<=15 significant digits, <=9 frac digits),
/// falling back to std::str::parse::<f64>() for exponents or >15 digits.
#[inline]
fn parse_f64_fast(bytes: &[u8]) -> Option<f64> {
    const POW10: [f64; 10] = [
        1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9,
    ];
    let mut s = 0usize;
    let mut e = bytes.len();
    while s < e && bytes[s].is_ascii_whitespace() { s += 1; }
    while e > s && bytes[e - 1].is_ascii_whitespace() { e -= 1; }
    if s >= e { return None; }
    let b = &bytes[s..e];
    let mut i = 0usize;
    let neg = if b[0] == b'-' {
        i = 1;
        true
    } else if b[0] == b'+' {
        i = 1;
        false
    } else {
        false
    };
    if i >= b.len() { return None; }
    let mut mant: u64 = 0;
    let mut digits: usize = 0;
    let mut seen_dot = false;
    let mut frac: usize = 0;
    let mut ok_fast = true;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_digit() {
            digits += 1;
            if digits > 15 { ok_fast = false; break; }
            mant = mant * 10 + (c - b'0') as u64;
            if seen_dot {
                frac += 1;
                if frac > 9 { ok_fast = false; break; }
            }
        } else if c == b'.' && !seen_dot {
            seen_dot = true;
        } else {
            ok_fast = false;
            break;
        }
        i += 1;
    }
    if ok_fast && digits > 0 {
        let v = if frac == 0 {
            mant as f64
        } else {
            (mant as f64) / POW10[frac]
        };
        return Some(if neg { -v } else { v });
    }
    std::str::from_utf8(b).ok()?.parse::<f64>().ok()
}

#[inline]
fn trim_ascii(mut b: &[u8]) -> &[u8] {
    while let Some(&c) = b.first() {
        if c.is_ascii_whitespace() { b = &b[1..]; } else { break; }
    }
    while let Some(&c) = b.last() {
        if c.is_ascii_whitespace() { b = &b[..b.len() - 1]; } else { break; }
    }
    b
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InputKind {
    Xyzr,
    Pdb,
    Cif,
}

fn detect_kind_bytes(path: &Path, raw: &[u8]) -> InputKind {
    let mut name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if name.ends_with(".gz") {
        name.truncate(name.len() - 3);
    }
    if name.ends_with(".pdb") || name.ends_with(".ent") {
        return InputKind::Pdb;
    }
    if name.ends_with(".cif") || name.ends_with(".mmcif") {
        return InputKind::Cif;
    }
    if name.ends_with(".xyzr") || name.ends_with(".xyzrn") {
        return InputKind::Xyzr;
    }
    let mut pos = 0usize;
    let mut seen = 0usize;
    while pos < raw.len() && seen < 50 {
        let mut end = pos;
        while end < raw.len() && raw[end] != b'\n' { end += 1; }
        let line = trim_ascii(&raw[pos..end]);
        if line.starts_with(b"data_") || line.starts_with(b"_atom_site.") {
            return InputKind::Cif;
        }
        if line.starts_with(b"ATOM  ") || line.starts_with(b"HETATM") || line.starts_with(b"HEADER") {
            return InputKind::Pdb;
        }
        pos = if end < raw.len() { end + 1 } else { raw.len() };
        seen += 1;
    }
    InputKind::Xyzr
}

/// Connolly united-atom radius assignment matching standard MSMS pdb_to_xyzr.
pub fn connolly_united_radius(resname: &str, raw_aname: &str) -> f64 {
    let res = resname.trim();
    let mut aname = raw_aname.trim();

    // Hydrogens (including PDB names starting with digits like 1HB or 2HD1).
    let b = raw_aname.as_bytes();
    if b.len() >= 2
        && (b[0] == b' ' || b[0].is_ascii_digit())
        && (b[1] == b'H' || b[1] == b'h' || b[1] == b'D' || b[1] == b'd')
    {
        return 1.20;
    }
    if aname.starts_with('H') && !aname.starts_with("HG") && !aname.starts_with("HE") {
        return 1.20;
    }
    if aname == "H" || aname == "D" || aname.starts_with('D') && aname.len() <= 3 && !aname.starts_with("DU") {
        if aname == "H" || aname == "D" {
            return 1.20;
        }
    }
    // Strip leading digit if present for hydrogen check
    if aname.as_bytes().first().map(|c| c.is_ascii_digit()).unwrap_or(false) {
        let rest = &aname[1..];
        if rest.starts_with('H') || rest.starts_with('D') {
            return 1.20;
        }
    }
    let _ = aname;
    aname = raw_aname.trim();

    // Waters
    if matches!(res, "WAT" | "HOH" | "H2O" | "DOD" | "DIS") && aname.starts_with('O') {
        return 1.60;
    }
    if res == "CA" && aname == "CA" { return 1.97; }
    if res == "CD" && aname == "CD" { return 1.49; }
    if res == "ACE" && aname == "CA" { return 2.00; }

    // Mainchain atoms
    match aname {
        "N" => return 1.70,
        "CA" => return 2.00,
        "C" => return 1.74,
        "O" => return 1.40,
        "P" => return 1.80,
        "OXT" => return 1.40,
        _ => {}
    }

    // CB
    if aname == "CB" {
        return 2.00;
    }
    // CG
    if aname == "CG" {
        return match res {
            "ASN" | "ASP" | "ASX" | "HIS" | "HIP" | "HIE" | "HID" | "HISN" | "HISL"
            | "PHE" | "TRP" | "TYR" => 1.74,
            _ => 2.00,
        };
    }

    // Residue-specific sidechains
    match (res, aname) {
        ("ARG", "NE") => return 1.70,
        ("ARG", "CZ") => return 1.74,
        ("ARG", a) if a.starts_with("NH") => return 1.80,
        ("ASN", "OD1") | ("GLN", "OE1") => return 1.40,
        ("ASN", "ND2") | ("GLN", "NE2") => return 1.80,
        ("ASP", a) if a.starts_with("OD") => return 1.40,
        ("GLU", a) if a.starts_with("OE") => return 1.40,
        ("GLU" | "GLN" | "GLX", "CD") => return 1.74,
        ("CYS" | "CYX" | "CYM", "SG") => return 1.80,
        ("CYH", "SG") => return 1.85,
        ("HIS" | "HID" | "HIE" | "HIP" | "HISL", "CE1" | "CD2") => return 1.86,
        ("HIS" | "HIE" | "HISL", "ND1") => return 1.54,
        ("HID" | "HIP", "ND1") => return 1.70,
        ("HIS" | "HIE" | "HIP", "NE2") => return 1.70,
        ("HID" | "HISL", "NE2") => return 1.54,
        ("LYS", "NZ") => return 2.00,
        ("MET", "SD") => return 1.80,
        ("PHE", "CD1" | "CD2" | "CE1" | "CE2" | "CZ") => return 1.86,
        ("SER", "OG") | ("THR", "OG1") | ("TYR", "OH") => return 1.60,
        ("TRP", "CD1" | "CE3" | "CZ2" | "CZ3" | "CH2") => return 1.86,
        ("TRP", "CD2" | "CE2") => return 1.74,
        ("TRP", "NE1") => return 1.70,
        ("TYR", "CD1" | "CD2" | "CE1" | "CE2") => return 1.86,
        ("TYR", "CZ") => return 1.74,
        ("HEM", "FE") => return 1.30,
        _ => {}
    }

    // Metals & catch-alls
    match aname {
        "CU" | "ZN" => 1.40,
        "FE" => 1.24,
        "MG" => 1.60,
        "MN" => 1.24,
        "CO" => 1.25,
        "SE" => 2.15,
        _ if aname.starts_with('C') => 2.00,
        _ if aname.starts_with('N') => 1.70,
        _ if aname.starts_with('O') => 1.40,
        _ if aname.starts_with('S') || aname.starts_with('P') => 1.80,
        _ if aname.starts_with('H') => 1.20,
        _ => 1.70,
    }
}

#[derive(Default)]
struct ChunkAtoms {
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    r: Vec<f64>,
    names_buf: Vec<u8>,
    names_len: Vec<u32>,
    has_names: bool,
}

fn split_byte_ranges(data: &[u8], n_chunks: usize) -> Vec<(usize, usize)> {
    let len = data.len();
    if len == 0 {
        return Vec::new();
    }
    let nt = n_chunks.max(1);
    if nt == 1 || len < 65_536 {
        return vec![(0, len)];
    }
    let mut ranges = Vec::with_capacity(nt);
    let mut start = 0usize;
    for ci in 0..nt {
        if start >= len {
            break;
        }
        let mut end = if ci + 1 == nt {
            len
        } else {
            let target = ((ci + 1) * len) / nt;
            if target <= start {
                start
            } else {
                let mut p = target;
                while p < len && data[p] != b'\n' {
                    p += 1;
                }
                if p < len { p + 1 } else { len }
            }
        };
        if end < start {
            end = start;
        }
        if end > start {
            ranges.push((start, end));
        }
        start = end;
    }
    ranges
}

pub fn load_atoms(path: &Path, noh: bool, threads: usize) -> Result<AtomSet, String> {
    let raw = read_file_maybe_gz(path)?;
    if std::str::from_utf8(&raw).is_err() {
        return Err(format!("input '{}' is not valid UTF-8", path.display()));
    }
    let kind = detect_kind_bytes(path, &raw);
    let nt = threads.max(1).min(16);

    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut z = Vec::new();
    let mut r = Vec::new();
    let mut names_buf = Vec::new();
    let mut names_off = Vec::new();
    names_off.push(0u32);
    let mut has_names = false;

    let merge_chunks = |chunks: Vec<ChunkAtoms>,
                        x: &mut Vec<f64>,
                        y: &mut Vec<f64>,
                        z: &mut Vec<f64>,
                        r: &mut Vec<f64>,
                        names_buf: &mut Vec<u8>,
                        names_off: &mut Vec<u32>,
                        has_names: &mut bool| {
        let tot_n: usize = chunks.iter().map(|c| c.x.len()).sum();
        let tot_b: usize = chunks.iter().map(|c| c.names_buf.len()).sum();
        x.reserve(tot_n);
        y.reserve(tot_n);
        z.reserve(tot_n);
        r.reserve(tot_n);
        names_buf.reserve(tot_b);
        names_off.reserve(tot_n);
        for c in chunks {
            if c.has_names { *has_names = true; }
            x.extend_from_slice(&c.x);
            y.extend_from_slice(&c.y);
            z.extend_from_slice(&c.z);
            r.extend_from_slice(&c.r);
            let mut cur = names_buf.len() as u32;
            names_buf.extend_from_slice(&c.names_buf);
            for l in c.names_len {
                cur += l;
                names_off.push(cur);
            }
        }
    };

    match kind {
        InputKind::Xyzr => {
            let ranges = split_byte_ranges(&raw, nt);
            // Compute exact 1-based starting line number per chunk for accurate error messages.
            let mut line_starts = vec![0usize; ranges.len()];
            let mut lacc = 0usize;
            for (ci, &(s, e)) in ranges.iter().enumerate() {
                line_starts[ci] = lacc;
                lacc += raw[s..e].iter().filter(|&&b| b == b'\n').count();
            }
            let mut results: Vec<Result<ChunkAtoms, String>> =
                (0..ranges.len()).map(|_| Ok(ChunkAtoms::default())).collect();
            std::thread::scope(|sc| {
                for ((&(s, e), &lbase), slot) in
                    ranges.iter().zip(line_starts.iter()).zip(results.iter_mut())
                {
                    let slice = &raw[s..e];
                    sc.spawn(move || {
                        let mut out = ChunkAtoms::default();
                        let est = (slice.len() / 36).max(16);
                        out.x.reserve(est);
                        out.y.reserve(est);
                        out.z.reserve(est);
                        out.r.reserve(est);
                        out.names_len.reserve(est);
                        let mut pos = 0usize;
                        let mut lno = lbase;
                        while pos < slice.len() {
                            let mut end = pos;
                            while end < slice.len() && slice[end] != b'\n' { end += 1; }
                            let line = trim_ascii(&slice[pos..end]);
                            pos = if end < slice.len() { end + 1 } else { slice.len() };
                            lno += 1;
                            if line.is_empty() || line[0] == b'#' {
                                continue;
                            }
                            let mut p = 0usize;
                            let mut next_tok = || -> Option<&[u8]> {
                                while p < line.len() && line[p].is_ascii_whitespace() { p += 1; }
                                if p >= line.len() { return None; }
                                let st = p;
                                while p < line.len() && !line[p].is_ascii_whitespace() { p += 1; }
                                Some(&line[st..p])
                            };
                            let Some(sx) = next_tok() else {
                                *slot = Err(format!("malformed xyzr at line {}", lno));
                                return;
                            };
                            let Some(sy) = next_tok() else {
                                *slot = Err(format!("malformed xyzr at line {}", lno));
                                return;
                            };
                            let Some(sz) = next_tok() else {
                                *slot = Err(format!("malformed xyzr at line {}", lno));
                                return;
                            };
                            let Some(sr) = next_tok() else {
                                *slot = Err(format!("malformed xyzr at line {}", lno));
                                return;
                            };
                            let Some(px) = parse_f64_fast(sx) else {
                                *slot = Err(format!("invalid x at line {}", lno));
                                return;
                            };
                            let Some(py) = parse_f64_fast(sy) else {
                                *slot = Err(format!("invalid y at line {}", lno));
                                return;
                            };
                            let Some(pz) = parse_f64_fast(sz) else {
                                *slot = Err(format!("invalid z at line {}", lno));
                                return;
                            };
                            let Some(pr) = parse_f64_fast(sr) else {
                                *slot = Err(format!("invalid radius at line {}", lno));
                                return;
                            };
                            if !px.is_finite() || !py.is_finite() || !pz.is_finite() || !pr.is_finite() || pr <= 0.0 {
                                *slot = Err(format!("invalid sphere coordinates/radius at line {}", lno));
                                return;
                            }
                            if noh && (pr - 1.2).abs() < 1e-4 {
                                continue;
                            }
                            let nm = next_tok().unwrap_or(b"");
                            if !nm.is_empty() {
                                out.has_names = true;
                            }
                            out.x.push(px);
                            out.y.push(py);
                            out.z.push(pz);
                            out.r.push(pr);
                            out.names_buf.extend_from_slice(nm);
                            out.names_len.push(nm.len() as u32);
                        }
                        *slot = Ok(out);
                    });
                }
            });
            let mut chunks = Vec::with_capacity(results.len());
            for res in results {
                chunks.push(res?);
            }
            merge_chunks(chunks, &mut x, &mut y, &mut z, &mut r, &mut names_buf, &mut names_off, &mut has_names);
        }
        InputKind::Pdb => {
            has_names = true;
            let ranges = split_byte_ranges(&raw, nt);
            let mut chunks: Vec<ChunkAtoms> = (0..ranges.len()).map(|_| ChunkAtoms::default()).collect();
            std::thread::scope(|sc| {
                for (&(s, e), slot) in ranges.iter().zip(chunks.iter_mut()) {
                    let slice = &raw[s..e];
                    sc.spawn(move || {
                        let mut out = ChunkAtoms::default();
                        let est = (slice.len() / 80).max(16);
                        out.x.reserve(est);
                        out.y.reserve(est);
                        out.z.reserve(est);
                        out.r.reserve(est);
                        out.names_buf.reserve(est * 12);
                        out.names_len.reserve(est);
                        let mut pos = 0usize;
                        while pos < slice.len() {
                            let mut end = pos;
                            while end < slice.len() && slice[end] != b'\n' { end += 1; }
                            let mut line = &slice[pos..end];
                            pos = if end < slice.len() { end + 1 } else { slice.len() };
                            if line.ends_with(b"\r") { line = &line[..line.len() - 1]; }
                            if line.len() < 54 { continue; }
                            if !(line.starts_with(b"ATOM  ") || line.starts_with(b"HETATM")) { continue; }
                            let alt = line[16];
                            if alt != b' ' && alt != b'A' && alt != b'1' { continue; }
                            let (Some(px), Some(py), Some(pz)) = (
                                parse_f64_fast(&line[30..38]),
                                parse_f64_fast(&line[38..46]),
                                parse_f64_fast(&line[46..54]),
                            ) else { continue; };
                            let Ok(raw_aname) = std::str::from_utf8(&line[12..16]) else { continue; };
                            let Ok(resname_raw) = std::str::from_utf8(&line[17..20]) else { continue; };
                            let resname = resname_raw.trim();
                            let resnum = trim_ascii(&line[22..26]);
                            let pr = connolly_united_radius(resname, raw_aname);
                            if noh && (pr - 1.2).abs() < 1e-4 { continue; }
                            out.x.push(px);
                            out.y.push(py);
                            out.z.push(pz);
                            out.r.push(pr);
                            let nb0 = out.names_buf.len();
                            out.names_buf.extend_from_slice(raw_aname.trim().as_bytes());
                            out.names_buf.push(b'_');
                            out.names_buf.extend_from_slice(resname.as_bytes());
                            out.names_buf.push(b'_');
                            out.names_buf.extend_from_slice(resnum);
                            out.names_len.push((out.names_buf.len() - nb0) as u32);
                        }
                        *slot = out;
                    });
                }
            });
            merge_chunks(chunks, &mut x, &mut y, &mut z, &mut r, &mut names_buf, &mut names_off, &mut has_names);
        }
        InputKind::Cif => {
            has_names = true;
            // Locate all `_atom_site.` loop sections sequentially (just scans header lines),
            // then parse the data rows of each atom_site loop in parallel!
            let mut pos = 0usize;
            while pos < raw.len() {
                let mut end = pos;
                while end < raw.len() && raw[end] != b'\n' { end += 1; }
                let t = trim_ascii(&raw[pos..end]);
                pos = if end < raw.len() { end + 1 } else { raw.len() };
                if t != b"loop_" { continue; }

                let mut n_cols = 0usize;
                let mut idx_x = None;
                let mut idx_y = None;
                let mut idx_z = None;
                let mut idx_atom = None;
                let mut idx_comp = None;
                let mut idx_seq = None;
                let mut idx_alt = None;
                let mut idx_grp = None;
                let mut is_atom_loop = false;

                while pos < raw.len() {
                    let line_start = pos;
                    let mut lend = pos;
                    while lend < raw.len() && raw[lend] != b'\n' { lend += 1; }
                    let lt = trim_ascii(&raw[pos..lend]);
                    if lt.is_empty() || lt[0] == b'#' {
                        pos = if lend < raw.len() { lend + 1 } else { raw.len() };
                        continue;
                    }
                    if lt.starts_with(b"_atom_site.") {
                        is_atom_loop = true;
                        let ci = n_cols;
                        n_cols += 1;
                        match lt {
                            b"_atom_site.Cartn_x" => idx_x = Some(ci),
                            b"_atom_site.Cartn_y" => idx_y = Some(ci),
                            b"_atom_site.Cartn_z" => idx_z = Some(ci),
                            b"_atom_site.label_atom_id" => idx_atom = Some(ci),
                            b"_atom_site.label_comp_id" => idx_comp = Some(ci),
                            b"_atom_site.auth_seq_id" | b"_atom_site.label_seq_id" => {
                                if idx_seq.is_none() { idx_seq = Some(ci); }
                            }
                            b"_atom_site.label_alt_id" => idx_alt = Some(ci),
                            b"_atom_site.group_PDB" => idx_grp = Some(ci),
                            _ => {}
                        }
                        pos = if lend < raw.len() { lend + 1 } else { raw.len() };
                    } else {
                        pos = line_start;
                        break;
                    }
                }
                if !is_atom_loop { continue; }
                let data_start = pos;
                let mut data_end = data_start;
                while pos < raw.len() {
                    let line_start = pos;
                    let mut lend = pos;
                    while lend < raw.len() && raw[lend] != b'\n' { lend += 1; }
                    let lt = trim_ascii(&raw[pos..lend]);
                    if !lt.is_empty() && (lt[0] == b'_' || lt.starts_with(b"data_") || lt == b"loop_") {
                        pos = line_start;
                        break;
                    }
                    pos = if lend < raw.len() { lend + 1 } else { raw.len() };
                    data_end = pos;
                }
                let (Some(ix), Some(iy), Some(iz)) = (idx_x, idx_y, idx_z) else {
                    continue;
                };
                let data_slice = &raw[data_start..data_end];
                let ranges = split_byte_ranges(data_slice, nt);
                let mut chunks: Vec<ChunkAtoms> =
                    (0..ranges.len()).map(|_| ChunkAtoms::default()).collect();
                std::thread::scope(|sc| {
                    for (&(s, e), slot) in ranges.iter().zip(chunks.iter_mut()) {
                        let slice = &data_slice[s..e];
                        sc.spawn(move || {
                            let mut out = ChunkAtoms::default();
                            let est = (slice.len() / 96).max(16);
                            out.x.reserve(est);
                            out.y.reserve(est);
                            out.z.reserve(est);
                            out.r.reserve(est);
                            out.names_buf.reserve(est * 12);
                            out.names_len.reserve(est);
                            let mut p = 0usize;
                            let mut tok_s = [0usize; 64];
                            let mut tok_e = [0usize; 64];
                            let mut tok_overflow: Vec<(usize, usize)> = Vec::new();
                            while p < slice.len() {
                                let mut lend = p;
                                while lend < slice.len() && slice[lend] != b'\n' { lend += 1; }
                                let line = trim_ascii(&slice[p..lend]);
                                p = if lend < slice.len() { lend + 1 } else { slice.len() };
                                if line.is_empty() || line[0] == b'#' { continue; }
                                let mut ntok = 0usize;
                                tok_overflow.clear();
                                let mut q = 0usize;
                                while q < line.len() {
                                    while q < line.len() && line[q].is_ascii_whitespace() { q += 1; }
                                    if q >= line.len() { break; }
                                    let ts = q;
                                    while q < line.len() && !line[q].is_ascii_whitespace() { q += 1; }
                                    if ntok < 64 {
                                        tok_s[ntok] = ts;
                                        tok_e[ntok] = q;
                                    } else {
                                        tok_overflow.push((ts, q));
                                    }
                                    ntok += 1;
                                }
                                if ntok < n_cols { continue; }
                                let get_tok = |k: usize| -> &[u8] {
                                    if k < 64 { &line[tok_s[k]..tok_e[k]] }
                                    else { let (a, b) = tok_overflow[k - 64]; &line[a..b] }
                                };
                                if let Some(ig) = idx_grp {
                                    let g = get_tok(ig);
                                    if g != b"ATOM" && g != b"HETATM" { continue; }
                                }
                                if let Some(ia) = idx_alt {
                                    let a = get_tok(ia);
                                    if a != b"." && a != b"?" && a != b"A" { continue; }
                                }
                                let (Some(px), Some(py), Some(pz)) = (
                                    parse_f64_fast(get_tok(ix)),
                                    parse_f64_fast(get_tok(iy)),
                                    parse_f64_fast(get_tok(iz)),
                                ) else { continue; };
                                let mut an_b = idx_atom.map(get_tok).unwrap_or(b"C");
                                while an_b.first() == Some(&b'"') { an_b = &an_b[1..]; }
                                while an_b.last() == Some(&b'"') { an_b = &an_b[..an_b.len() - 1]; }
                                let comp_b = idx_comp.map(get_tok).unwrap_or(b"UNK");
                                let seq_b = idx_seq.map(get_tok).unwrap_or(b"0");
                                let aname = std::str::from_utf8(an_b).unwrap_or("C");
                                let comp = std::str::from_utf8(comp_b).unwrap_or("UNK");
                                let pr = connolly_united_radius(comp, aname);
                                if noh && (pr - 1.2).abs() < 1e-4 { continue; }
                                out.x.push(px);
                                out.y.push(py);
                                out.z.push(pz);
                                out.r.push(pr);
                                let nb0 = out.names_buf.len();
                                out.names_buf.extend_from_slice(an_b);
                                out.names_buf.push(b'_');
                                out.names_buf.extend_from_slice(comp_b);
                                out.names_buf.push(b'_');
                                out.names_buf.extend_from_slice(seq_b);
                                out.names_len.push((out.names_buf.len() - nb0) as u32);
                            }
                            *slot = out;
                        });
                    }
                });
                merge_chunks(chunks, &mut x, &mut y, &mut z, &mut r, &mut names_buf, &mut names_off, &mut has_names);
            }
        }
    }

    if x.is_empty() {
        return Err(format!("no valid spheres found in '{}'", path.display()));
    }
    let mut r_min = f64::INFINITY;
    let mut r_max = 0.0f64;
    for &ri in &r {
        if ri < r_min { r_min = ri; }
        if ri > r_max { r_max = ri; }
    }
    Ok(AtomSet { x, y, z, r, names_buf, names_off, has_names, r_min, r_max })
}
