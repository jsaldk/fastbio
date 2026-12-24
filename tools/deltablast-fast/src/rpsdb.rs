//! Native reader for stock NCBI BLAST+ DELTA-BLAST & RPS databases:
//! `.pin` (v4/v5), `.phr` (ASN.1 BER), `.psq`, `.rps`, `.aux`,
//! plus DELTA-BLAST `.wcounts` (weighted residue counts * 1000) and `.obsr`
//! (RLE effective observations * 1000), with optional `.freq` fallback.

use std::fs;
use std::path::{Path, PathBuf};

use crate::alphabet::RPS_AA_SIZE;

pub const RPS_MAGIC_28: u32 = 7703;
pub const RPS_MAGIC_24: u32 = 7702;

#[derive(Clone, Debug)]
pub struct ProfileMeta {
    pub id: String,
    pub acc: String,
    pub title: String,
    pub len: usize,
    pub karlin_k: f64,
    pub col_offset: usize,
    pub seq_stdaa: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct RpsDb {
    pub db_path: String,
    pub title: String,
    pub create_time: String,
    pub matrix_name: String,
    pub gap_open: i32,
    pub gap_extend: i32,
    pub scale_factor: f64,
    pub total_letters: u64,
    pub profiles: Vec<ProfileMeta>,
    /// Cumulative column offsets `[N + 1]` (each profile occupies `len + 1` columns incl. sentinel).
    pub prof_offsets: Vec<u32>,
    /// Flat concatenated RPS PSSM matrix `[total_cols * 28]`.
    pub pssm: Vec<i32>,
    /// Optional DELTA-BLAST weighted residue counts `[total_cols * 28]` (from `.wcounts`, scaled by 1000).
    pub wcounts: Option<Vec<i32>>,
    /// Optional DELTA-BLAST effective observations `[total_cols]` (unpacked from `.obsr`, in real units).
    pub obsr: Option<Vec<f32>>,
    /// Optional frequency ratios `[total_cols * 28]` (from `.freq`, scaled by 1000 or 1e6).
    pub freq_ratios: Option<Vec<i32>>,
    /// Map from concatenated column index -> profile index.
    pub col_to_prof: Vec<u32>,
}

fn resolve_rps_prefix(prefix: &str) -> Result<String, String> {
    let mut roots = vec![PathBuf::new()];
    if !Path::new(prefix).is_absolute() {
        if let Ok(bdb) = std::env::var("BLASTDB") {
            for dir in bdb.split(':') {
                if !dir.is_empty() {
                    roots.push(PathBuf::from(dir));
                }
            }
        }
    }
    for root in &roots {
        let base = if root.as_os_str().is_empty() {
            PathBuf::from(prefix)
        } else {
            root.join(prefix)
        };
        let s = base.to_string_lossy().to_string();
        if Path::new(&format!("{s}.pin")).exists() && Path::new(&format!("{s}.rps")).exists() {
            return Ok(s);
        }
    }
    Err(format!(
        "RPS database '{prefix}' not found (looked for .pin/.rps in current path and $BLASTDB)"
    ))
}

impl RpsDb {
    pub fn load(prefix: &str) -> Result<Self, String> {
        let resolved = resolve_rps_prefix(prefix)?;
        let pin_path = format!("{resolved}.pin");
        let phr_path = format!("{resolved}.phr");
        let psq_path = format!("{resolved}.psq");
        let rps_path = format!("{resolved}.rps");
        let aux_path = format!("{resolved}.aux");
        let wcounts_path = format!("{resolved}.wcounts");
        let obsr_path = format!("{resolved}.obsr");
        let freq_path = format!("{resolved}.freq");

        for p in [&pin_path, &phr_path, &psq_path, &rps_path, &aux_path] {
            if !Path::new(p).exists() {
                return Err(format!("RPS database file not found: {p}"));
            }
        }

        let pin = parse_pin(&fs::read(&pin_path).map_err(|e| format!("read {pin_path}: {e}"))?)?;
        let phr_bytes = fs::read(&phr_path).map_err(|e| format!("read {phr_path}: {e}"))?;
        let psq_bytes = fs::read(&psq_path).map_err(|e| format!("read {psq_path}: {e}"))?;
        let rps = parse_rps(&fs::read(&rps_path).map_err(|e| format!("read {rps_path}: {e}"))?)?;
        let aux =
            parse_aux(&fs::read_to_string(&aux_path).map_err(|e| format!("read {aux_path}: {e}"))?)?;

        let n = pin.num_seqs;
        if rps.num_seqs != n {
            return Err(format!(
                "profile count mismatch: .pin has {n}, .rps has {}",
                rps.num_seqs
            ));
        }

        let mut profiles = Vec::with_capacity(n);
        let mut total_letters = 0u64;
        for i in 0..n {
            let h_start = pin.hdr_offsets[i] as usize;
            let h_end = pin.hdr_offsets[i + 1] as usize;
            let (id, acc, title) = if h_end <= phr_bytes.len() && h_start < h_end {
                parse_phr_entry(&phr_bytes[h_start..h_end], i)
            } else {
                let fallback = format!("Profile_{i}");
                (fallback.clone(), fallback.clone(), fallback)
            };

            let s_start = pin.seq_offsets[i] as usize;
            let s_end = pin.seq_offsets[i + 1] as usize;
            let mut seq_stdaa = if s_end <= psq_bytes.len() && s_start <= s_end {
                let slice = &psq_bytes[s_start..s_end];
                if slice.last() == Some(&0) {
                    slice[..slice.len() - 1].to_vec()
                } else {
                    slice.to_vec()
                }
            } else {
                Vec::new()
            };

            let col_start = rps.offsets[i] as usize;
            let col_end = rps.offsets[i + 1] as usize;
            let prof_len = col_end.saturating_sub(col_start).saturating_sub(1);
            if seq_stdaa.len() != prof_len {
                seq_stdaa.resize(prof_len, 21);
            }
            let karlin_k = aux
                .profile_k
                .get(i)
                .copied()
                .filter(|&k| k.is_finite() && k > 0.0)
                .unwrap_or(0.041);

            total_letters += prof_len as u64;
            profiles.push(ProfileMeta {
                id,
                acc,
                title,
                len: prof_len,
                karlin_k,
                col_offset: col_start,
                seq_stdaa,
            });
        }

        let total_cols = *rps.offsets.last().unwrap_or(&0) as usize;
        let mut col_to_prof = vec![0u32; total_cols];
        for (pid, prof) in profiles.iter().enumerate() {
            let beg = prof.col_offset;
            let end = (beg + prof.len + 1).min(total_cols);
            for slot in &mut col_to_prof[beg..end] {
                *slot = pid as u32;
            }
        }

        let wcounts = if Path::new(&wcounts_path).exists() {
            fs::read(&wcounts_path)
                .ok()
                .and_then(|b| parse_rps(&b).ok())
                .filter(|m| m.pssm.len() == rps.pssm.len() && m.pssm.iter().any(|&v| v > 0))
                .map(|m| m.pssm)
        } else {
            None
        };

        let obsr = if Path::new(&obsr_path).exists() {
            fs::read(&obsr_path)
                .ok()
                .and_then(|b| parse_obsr(&b, &profiles, total_cols).ok())
        } else {
            None
        };

        let freq_ratios = if Path::new(&freq_path).exists() {
            fs::read(&freq_path)
                .ok()
                .and_then(|b| parse_rps(&b).ok())
                .filter(|m| m.pssm.len() == rps.pssm.len() && m.pssm.iter().any(|&v| v != 0))
                .map(|m| m.pssm)
        } else {
            None
        };

        Ok(Self {
            db_path: resolved,
            title: pin.title,
            create_time: pin.create_time,
            matrix_name: aux.matrix_name,
            gap_open: aux.gap_open,
            gap_extend: aux.gap_extend,
            scale_factor: aux.scale_factor,
            total_letters,
            profiles,
            prof_offsets: rps.offsets,
            pssm: rps.pssm,
            wcounts,
            obsr,
            freq_ratios,
            col_to_prof,
        })
    }

    #[inline]
    pub fn total_cols(&self) -> usize {
        *self.prof_offsets.last().unwrap_or(&0) as usize
    }
}

fn parse_obsr(b: &[u8], profiles: &[ProfileMeta], total_cols: usize) -> Result<Vec<f32>, String> {
    if b.len() < 8 {
        return Err("truncated .obsr header".into());
    }
    let magic = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    if magic != RPS_MAGIC_28 && magic != RPS_MAGIC_24 {
        return Err(format!("invalid .obsr magic {magic}"));
    }
    let num_seqs = u32::from_le_bytes([b[4], b[5], b[6], b[7]]) as usize;
    if num_seqs != profiles.len() {
        return Err(format!(
            ".obsr profile count {num_seqs} != .pin {}",
            profiles.len()
        ));
    }
    let off_bytes = (num_seqs + 1) * 4;
    if b.len() < 8 + off_bytes {
        return Err("truncated .obsr offsets".into());
    }
    let mut offsets = Vec::with_capacity(num_seqs + 1);
    for i in 0..=num_seqs {
        let p = 8 + i * 4;
        offsets.push(u32::from_le_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]]) as usize);
    }
    let data_start = 8 + off_bytes;
    let total_u32 = *offsets.last().unwrap_or(&0);
    if b.len() < data_start + total_u32 * 4 {
        return Err("truncated .obsr RLE payload".into());
    }

    let mut out = vec![25.0f32; total_cols];
    for (pid, prof) in profiles.iter().enumerate() {
        let beg = offsets[pid];
        let end = offsets[pid + 1];
        let mut col = prof.col_offset;
        let col_lim = (prof.col_offset + prof.len).min(total_cols);
        let mut idx = beg;
        while idx + 1 < end && col < col_lim {
            let p_val = data_start + idx * 4;
            let p_run = data_start + (idx + 1) * 4;
            let val_u32 = u32::from_le_bytes([b[p_val], b[p_val + 1], b[p_val + 2], b[p_val + 3]]);
            let run_len =
                u32::from_le_bytes([b[p_run], b[p_run + 1], b[p_run + 2], b[p_run + 3]]) as usize;
            let obs = (val_u32 as f32) * 0.001;
            let fill_end = (col + run_len).min(col_lim);
            for slot in &mut out[col..fill_end] {
                *slot = obs;
            }
            col = fill_end;
            idx += 2;
        }
    }
    Ok(out)
}

struct PinData {
    title: String,
    create_time: String,
    num_seqs: usize,
    hdr_offsets: Vec<u32>,
    seq_offsets: Vec<u32>,
}

fn read_be_u32(b: &[u8], pos: &mut usize) -> Result<u32, String> {
    if *pos + 4 > b.len() {
        return Err("unexpected EOF reading u32".into());
    }
    let v = u32::from_be_bytes([b[*pos], b[*pos + 1], b[*pos + 2], b[*pos + 3]]);
    *pos += 4;
    Ok(v)
}

fn read_le_u64(b: &[u8], pos: &mut usize) -> Result<u64, String> {
    if *pos + 8 > b.len() {
        return Err("unexpected EOF reading u64".into());
    }
    let v = u64::from_le_bytes([
        b[*pos],
        b[*pos + 1],
        b[*pos + 2],
        b[*pos + 3],
        b[*pos + 4],
        b[*pos + 5],
        b[*pos + 6],
        b[*pos + 7],
    ]);
    *pos += 8;
    Ok(v)
}

fn parse_pin(b: &[u8]) -> Result<PinData, String> {
    let mut pos = 0usize;
    let ver = read_be_u32(b, &mut pos)?;
    if ver != 4 && ver != 5 {
        return Err(format!(
            "unsupported .pin format version {ver} (expected 4 or 5)"
        ));
    }
    let dbtype = read_be_u32(b, &mut pos)?;
    if dbtype != 1 {
        return Err(format!("expected protein RPS .pin (dbtype=1), got {dbtype}"));
    }
    if ver == 5 {
        let _vol_num = read_be_u32(b, &mut pos)?;
    }
    let title_len = read_be_u32(b, &mut pos)? as usize;
    if pos + title_len > b.len() {
        return Err("truncated .pin title".into());
    }
    let title = String::from_utf8_lossy(&b[pos..pos + title_len])
        .trim_end_matches('\0')
        .to_string();
    pos += title_len;

    if ver == 5 {
        let lmdb_len = read_be_u32(b, &mut pos)? as usize;
        if pos + lmdb_len > b.len() {
            return Err("truncated .pin lmdb name".into());
        }
        pos += lmdb_len;
    }

    let ctime_len = read_be_u32(b, &mut pos)? as usize;
    if pos + ctime_len > b.len() {
        return Err("truncated .pin create time".into());
    }
    let create_time = String::from_utf8_lossy(&b[pos..pos + ctime_len])
        .trim_end_matches('\0')
        .to_string();
    pos += ctime_len;

    let num_seqs = read_be_u32(b, &mut pos)? as usize;
    let _vol_len = read_le_u64(b, &mut pos)?;
    let _max_seq_len = read_be_u32(b, &mut pos)?;

    let mut hdr_offsets = Vec::with_capacity(num_seqs + 1);
    for _ in 0..=num_seqs {
        hdr_offsets.push(read_be_u32(b, &mut pos)?);
    }
    let mut seq_offsets = Vec::with_capacity(num_seqs + 1);
    for _ in 0..=num_seqs {
        seq_offsets.push(read_be_u32(b, &mut pos)?);
    }

    Ok(PinData {
        title,
        create_time,
        num_seqs,
        hdr_offsets,
        seq_offsets,
    })
}

struct RpsMatrixData {
    num_seqs: usize,
    offsets: Vec<u32>,
    pssm: Vec<i32>,
}

fn parse_rps(b: &[u8]) -> Result<RpsMatrixData, String> {
    if b.len() < 8 {
        return Err("truncated .rps header".into());
    }
    let magic = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let aa_width = match magic {
        RPS_MAGIC_28 => 28usize,
        RPS_MAGIC_24 => 24usize,
        _ => return Err(format!("invalid .rps magic 0x{magic:08x} ({magic})")),
    };
    let num_seqs = u32::from_le_bytes([b[4], b[5], b[6], b[7]]) as usize;
    let off_bytes = (num_seqs + 1) * 4;
    if b.len() < 8 + off_bytes {
        return Err("truncated .rps offset table".into());
    }
    let mut offsets = Vec::with_capacity(num_seqs + 1);
    for i in 0..=num_seqs {
        let p = 8 + i * 4;
        offsets.push(u32::from_le_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]]));
    }
    let total_cols = *offsets.last().unwrap_or(&0) as usize;
    let data_start = 8 + off_bytes;
    let expected = data_start + total_cols * aa_width * 4;
    if b.len() < expected {
        return Err(format!(
            "truncated .rps matrix: have {} bytes, need {expected}",
            b.len()
        ));
    }
    let mut pssm = vec![-1i32; total_cols * RPS_AA_SIZE];
    for c in 0..total_cols {
        for a in 0..aa_width {
            let p = data_start + (c * aa_width + a) * 4;
            pssm[c * RPS_AA_SIZE + a] = i32::from_le_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]]);
        }
    }
    Ok(RpsMatrixData {
        num_seqs,
        offsets,
        pssm,
    })
}

struct AuxData {
    matrix_name: String,
    gap_open: i32,
    gap_extend: i32,
    scale_factor: f64,
    profile_k: Vec<f64>,
}

fn parse_aux(text: &str) -> Result<AuxData, String> {
    let lines: Vec<&str> = text
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect();
    if lines.len() < 8 {
        return Err(format!(
            "invalid .aux file: expected >=8 lines, got {}",
            lines.len()
        ));
    }
    let matrix_name = lines[0].to_string();
    let gap_open = lines[1].parse::<i32>().unwrap_or(11);
    let gap_extend = lines[2].parse::<i32>().unwrap_or(1);
    let scale_factor = lines[7].parse::<f64>().unwrap_or(1.0);
    let mut profile_k = Vec::new();
    let mut idx = 8usize;
    while idx + 1 < lines.len() {
        let _len = lines[idx].parse::<usize>().unwrap_or(0);
        let k = lines[idx + 1].parse::<f64>().unwrap_or(0.041);
        profile_k.push(k);
        idx += 2;
    }
    Ok(AuxData {
        matrix_name,
        gap_open,
        gap_extend,
        scale_factor: if scale_factor > 0.0 {
            scale_factor
        } else {
            1.0
        },
        profile_k,
    })
}

fn parse_phr_entry(bytes: &[u8], oid: usize) -> (String, String, String) {
    let mut title = String::new();
    let mut seqid = String::new();
    let mut acc = String::new();

    let mut pos = 0usize;
    if let Some((_t0, s0)) = read_ber_tlv(bytes, &mut pos) {
        let mut p1 = 0usize;
        if let Some((_t1, defline)) = read_ber_tlv(s0, &mut p1) {
            let mut p2 = 0usize;
            while let Some((tag, val)) = read_ber_tlv(defline, &mut p2) {
                if tag == 0xA0 {
                    let mut tp = 0usize;
                    if let Some((_, tv)) = read_ber_tlv(val, &mut tp) {
                        title = String::from_utf8_lossy(tv).to_string();
                    }
                } else if tag == 0xA1 {
                    let mut sp = 0usize;
                    if let Some((_, seq_of)) = read_ber_tlv(val, &mut sp) {
                        let (id_str, acc_str) = parse_seq_id_list(seq_of);
                        if !id_str.is_empty() {
                            seqid = id_str;
                            acc = acc_str;
                        }
                    }
                }
            }
        }
    }

    if seqid.is_empty() {
        seqid = format!("Profile_{oid}");
        acc = seqid.clone();
    }
    if acc.is_empty() {
        acc = seqid.clone();
    }
    if title.is_empty() {
        title = seqid.clone();
    }
    (seqid, acc, title)
}

fn parse_seq_id_list(seq_of: &[u8]) -> (String, String) {
    let mut pos = 0usize;
    let mut gi: Option<i64> = None;
    let mut primary: Option<(String, String)> = None;

    while let Some((tag, val)) = read_ber_tlv(seq_of, &mut pos) {
        match tag {
            0xA0 => {
                let mut lp = 0usize;
                if let Some((lt, lv)) = read_ber_tlv(val, &mut lp) {
                    let mut ip = 0usize;
                    if let Some((_, inner)) = read_ber_tlv(lv, &mut ip) {
                        let s = if lt == 0xA0 {
                            parse_ber_int(inner).to_string()
                        } else {
                            String::from_utf8_lossy(inner).to_string()
                        };
                        primary = Some((s.clone(), s));
                    }
                }
            }
            0xAA => {
                let mut gp = 0usize;
                if let Some((_, seq)) = read_ber_tlv(val, &mut gp) {
                    let mut db = String::new();
                    let mut tag_s = String::new();
                    let mut fp = 0usize;
                    while let Some((ft, fv)) = read_ber_tlv(seq, &mut fp) {
                        if ft == 0xA0 {
                            let mut xp = 0usize;
                            if let Some((_, inner)) = read_ber_tlv(fv, &mut xp) {
                                db = String::from_utf8_lossy(inner).to_string();
                            }
                        } else if ft == 0xA1 {
                            let mut xp = 0usize;
                            if let Some((ot, ov)) = read_ber_tlv(fv, &mut xp) {
                                let mut yp = 0usize;
                                if let Some((_, inner)) = read_ber_tlv(ov, &mut yp) {
                                    tag_s = if ot == 0xA0 {
                                        parse_ber_int(inner).to_string()
                                    } else {
                                        String::from_utf8_lossy(inner).to_string()
                                    };
                                }
                            }
                        }
                    }
                    if !db.is_empty() && !tag_s.is_empty() {
                        primary = Some((format!("gnl|{db}|{tag_s}"), tag_s));
                    }
                }
            }
            0xAB => {
                let mut gp = 0usize;
                if let Some((_, inner)) = read_ber_tlv(val, &mut gp) {
                    gi = Some(parse_ber_int(inner));
                }
            }
            0xA4 | 0xA5 | 0xA9 | 0xAC | 0xAD => {
                let prefix = match tag {
                    0xA4 => "gb",
                    0xA5 => "emb",
                    0xA9 => "ref",
                    0xAC => "dbj",
                    _ => "ref",
                };
                let mut tp = 0usize;
                if let Some((_, seq)) = read_ber_tlv(val, &mut tp) {
                    let mut name = String::new();
                    let mut accession = String::new();
                    let mut version: Option<i64> = None;
                    let mut fp = 0usize;
                    while let Some((ft, fv)) = read_ber_tlv(seq, &mut fp) {
                        let mut xp = 0usize;
                        if let Some((_, inner)) = read_ber_tlv(fv, &mut xp) {
                            match ft {
                                0xA0 => name = String::from_utf8_lossy(inner).to_string(),
                                0xA1 => accession = String::from_utf8_lossy(inner).to_string(),
                                0xA3 => version = Some(parse_ber_int(inner)),
                                _ => {}
                            }
                        }
                    }
                    if !accession.is_empty() {
                        let accver = match version {
                            Some(v) => format!("{accession}.{v}"),
                            None => accession.clone(),
                        };
                        let id_s = if name.is_empty() {
                            format!("{prefix}|{accver}|")
                        } else {
                            format!("{prefix}|{accver}|{name}")
                        };
                        primary = Some((id_s, accession));
                    }
                }
            }
            _ => {}
        }
    }

    if let Some((id, acc)) = primary {
        if let Some(g) = gi {
            if !id.starts_with("gi|") && id.contains('|') {
                return (format!("gi|{g}|{id}"), acc);
            }
        }
        return (id, acc);
    }
    if let Some(g) = gi {
        let s = format!("gi|{g}");
        return (s.clone(), g.to_string());
    }
    (String::new(), String::new())
}

fn read_ber_tlv<'a>(buf: &'a [u8], pos: &mut usize) -> Option<(u8, &'a [u8])> {
    if *pos >= buf.len() {
        return None;
    }
    let tag = buf[*pos];
    *pos += 1;
    if tag == 0 && *pos < buf.len() && buf[*pos] == 0 {
        *pos += 1;
        return None;
    }
    if *pos >= buf.len() {
        return None;
    }
    let len_byte = buf[*pos];
    *pos += 1;
    if len_byte == 0x80 {
        let start = *pos;
        let mut depth = 1usize;
        while *pos + 1 < buf.len() && depth > 0 {
            if buf[*pos] == 0x00 && buf[*pos + 1] == 0x00 {
                depth -= 1;
                if depth == 0 {
                    let end = *pos;
                    *pos += 2;
                    return Some((tag, &buf[start..end]));
                }
                *pos += 2;
            } else {
                let t = buf[*pos];
                *pos += 1;
                if *pos >= buf.len() {
                    break;
                }
                let lb = buf[*pos];
                *pos += 1;
                if lb == 0x80 {
                    if (t & 0x20) != 0 {
                        depth += 1;
                    }
                } else if lb < 0x80 {
                    *pos = (*pos + lb as usize).min(buf.len());
                } else {
                    let nb = (lb & 0x7F) as usize;
                    if *pos + nb > buf.len() {
                        *pos = buf.len();
                        break;
                    }
                    let mut l = 0usize;
                    for _ in 0..nb {
                        l = (l << 8) | (buf[*pos] as usize);
                        *pos += 1;
                    }
                    *pos = (*pos + l).min(buf.len());
                }
            }
        }
        return Some((tag, &buf[start..*pos]));
    } else if len_byte < 0x80 {
        let len = len_byte as usize;
        let end = (*pos + len).min(buf.len());
        let slice = &buf[*pos..end];
        *pos = end;
        return Some((tag, slice));
    } else {
        let nb = (len_byte & 0x7F) as usize;
        if *pos + nb > buf.len() {
            return None;
        }
        let mut len = 0usize;
        for _ in 0..nb {
            len = (len << 8) | (buf[*pos] as usize);
            *pos += 1;
        }
        let end = (*pos + len).min(buf.len());
        let slice = &buf[*pos..end];
        *pos = end;
        return Some((tag, slice));
    }
}

fn parse_ber_int(b: &[u8]) -> i64 {
    if b.is_empty() {
        return 0;
    }
    let mut v: i64 = if (b[0] & 0x80) != 0 { -1 } else { 0 };
    for &byte in b {
        v = (v << 8) | (byte as i64);
    }
    v
}
