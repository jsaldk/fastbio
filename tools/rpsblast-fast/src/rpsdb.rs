//! Native reader & writer for stock NCBI BLAST+ RPS databases
//! (.pin v4/v5, .phr ASN.1 BER, .psq, .rps, .aux, .loo, .freq, .psd, .psi).

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

use crate::alphabet::{AA_SIZE, SENTINEL_SCORE, STD_AA};

pub const RPS_MAGIC_28: u32 = 7703;
pub const RPS_MAGIC_24: u32 = 7702;

#[derive(Clone, Debug)]
pub struct ProfileMeta {
    pub id: String,
    pub acc: String,
    pub title: String,
    pub len: usize,
    pub karlin_k: f64,
    pub col_offset: usize, // start column in concatenated `.rps` matrix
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
    /// Cumulative column offsets `[N + 1]` (each profile occupies `len + 1` columns including sentinel).
    pub prof_offsets: Vec<u32>,
    /// Flat concatenated PSSM matrix `[total_cols * 28]`.
    pub pssm: Vec<i32>,
    /// Optional flat frequency ratios `[total_cols * 28]` (from `.freq`, if non-zero).
    pub freq_ratios: Option<Vec<i32>>,
    /// Map from concatenated column index -> profile index.
    pub col_to_prof: Vec<u32>,
}

impl RpsDb {
    pub fn load(prefix: &str) -> Result<Self, String> {
        let pin_path = format!("{prefix}.pin");
        let phr_path = format!("{prefix}.phr");
        let psq_path = format!("{prefix}.psq");
        let rps_path = format!("{prefix}.rps");
        let aux_path = format!("{prefix}.aux");
        let freq_path = format!("{prefix}.freq");

        for p in [&pin_path, &phr_path, &psq_path, &rps_path, &aux_path] {
            if !Path::new(p).exists() {
                return Err(format!("RPS database file not found: {p}"));
            }
        }

        let pin = parse_pin(&fs::read(&pin_path).map_err(|e| format!("read {pin_path}: {e}"))?)?;
        let phr_bytes = fs::read(&phr_path).map_err(|e| format!("read {phr_path}: {e}"))?;
        let psq_bytes = fs::read(&psq_path).map_err(|e| format!("read {psq_path}: {e}"))?;
        let rps = parse_rps(&fs::read(&rps_path).map_err(|e| format!("read {rps_path}: {e}"))?)?;
        let aux = parse_aux(&fs::read_to_string(&aux_path).map_err(|e| format!("read {aux_path}: {e}"))?)?;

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

        let freq_ratios = if Path::new(&freq_path).exists() {
            if let Ok(fb) = fs::read(&freq_path) {
                if let Ok(fr) = parse_rps(&fb) {
                    if fr.pssm.len() == rps.pssm.len() && fr.pssm.iter().any(|&v| v != 0) {
                        Some(fr.pssm)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        Ok(Self {
            db_path: prefix.to_string(),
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
            freq_ratios,
            col_to_prof,
        })
    }

    #[inline]
    pub fn total_cols(&self) -> usize {
        *self.prof_offsets.last().unwrap_or(&0) as usize
    }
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
        return Err(format!("unsupported .pin format version {ver} (expected 4 or 5)"));
    }
    let dbtype = read_be_u32(b, &mut pos)?;
    if dbtype != 1 {
        return Err(format!("expected protein RPS .pin (dbtype=1), got {dbtype}"));
    }
    if ver == 5 {
        // v5 adds volume number (u32) before title? Actually in BLAST DB v5:
        // ver(4), dbtype(4), vol_num(4), title_len(4), title, lmdb_len(4), lmdb_name, ctime_len(4), ctime, ...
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
    let mut pssm = vec![-1i32; total_cols * AA_SIZE];
    for c in 0..total_cols {
        for a in 0..aa_width {
            let p = data_start + (c * aa_width + a) * 4;
            pssm[c * AA_SIZE + a] = i32::from_le_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]]);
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
    let lines: Vec<&str> = text.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
    if lines.len() < 8 {
        return Err(format!("invalid .aux file: expected >=8 lines, got {}", lines.len()));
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
        scale_factor: if scale_factor > 0.0 { scale_factor } else { 1.0 },
        profile_k,
    })
}

/// Parse ASN.1 BER `Blast-def-line-set` from `.phr` for one profile.
/// Extracts (sseqid, sacc, stitle) matching NCBI BLAST+ formatting.
fn parse_phr_entry(bytes: &[u8], oid: usize) -> (String, String, String) {
    let mut title = String::new();
    let mut seqid = String::new();
    let mut acc = String::new();

    // Walk top-level Blast-def-line-set -> first Blast-def-line -> [0] title, [1] seqid
    let mut pos = 0usize;
    if let Some((_t0, s0)) = read_ber_tlv(bytes, &mut pos) {
        let mut p1 = 0usize;
        if let Some((_t1, defline)) = read_ber_tlv(s0, &mut p1) {
            let mut p2 = 0usize;
            while let Some((tag, val)) = read_ber_tlv(defline, &mut p2) {
                if tag == 0xA0 {
                    // [0] title -> VisibleString (0x1A)
                    let mut tp = 0usize;
                    if let Some((_, tv)) = read_ber_tlv(val, &mut tp) {
                        title = String::from_utf8_lossy(tv).to_string();
                    }
                } else if tag == 0xA1 {
                    // [1] seqid -> SEQUENCE OF Seq-id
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
                // local (Object-id: [0] id INT or [1] str VisibleString)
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
                // general Dbtag: SEQUENCE { [0] db VisibleString, [1] tag Object-id }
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
                // gi INTEGER
                let mut gp = 0usize;
                if let Some((_, inner)) = read_ber_tlv(val, &mut gp) {
                    gi = Some(parse_ber_int(inner));
                }
            }
            0xA4 | 0xA5 | 0xA9 | 0xAC | 0xAD => {
                // Textseq-id: gb/embl/other/ddbj/prf/etc.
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

fn parse_ber_int(bytes: &[u8]) -> i64 {
    if bytes.is_empty() {
        return 0;
    }
    let mut v: i64 = if bytes[0] & 0x80 != 0 { -1 } else { 0 };
    for &b in bytes {
        v = (v << 8) | (b as i64);
    }
    v
}

/// Read one ASN.1 BER TLV (supports both definite and indefinite 0x80 lengths).
fn read_ber_tlv<'a>(buf: &'a [u8], pos: &mut usize) -> Option<(u8, &'a [u8])> {
    if *pos >= buf.len() {
        return None;
    }
    if *pos + 1 < buf.len() && buf[*pos] == 0 && buf[*pos + 1] == 0 {
        return None;
    }
    let tag = buf[*pos];
    *pos += 1;
    if *pos >= buf.len() {
        return None;
    }
    let len_byte = buf[*pos];
    *pos += 1;

    if len_byte == 0x80 {
        // Indefinite length: scan balanced nested TLVs until matching 00 00 EOC.
        let start = *pos;
        let is_constructed = (tag & 0x20) != 0;
        if is_constructed {
            let mut cur = start;
            while cur < buf.len() {
                if cur + 1 < buf.len() && buf[cur] == 0 && buf[cur + 1] == 0 {
                    let slice = &buf[start..cur];
                    *pos = cur + 2;
                    return Some((tag, slice));
                }
                if read_ber_tlv(buf, &mut cur).is_none() {
                    break;
                }
            }
            let slice = &buf[start..buf.len()];
            *pos = buf.len();
            Some((tag, slice))
        } else {
            let mut cur = start;
            while cur + 1 < buf.len() && !(buf[cur] == 0 && buf[cur + 1] == 0) {
                cur += 1;
            }
            let slice = &buf[start..cur];
            *pos = (cur + 2).min(buf.len());
            Some((tag, slice))
        }
    } else if len_byte & 0x80 == 0 {
        let len = len_byte as usize;
        if *pos + len > buf.len() {
            return None;
        }
        let slice = &buf[*pos..*pos + len];
        *pos += len;
        Some((tag, slice))
    } else {
        let n_octets = (len_byte & 0x7F) as usize;
        if n_octets == 0 || n_octets > 4 || *pos + n_octets > buf.len() {
            return None;
        }
        let mut len = 0usize;
        for i in 0..n_octets {
            len = (len << 8) | (buf[*pos + i] as usize);
        }
        *pos += n_octets;
        if *pos + len > buf.len() {
            return None;
        }
        let slice = &buf[*pos..*pos + len];
        *pos += len;
        Some((tag, slice))
    }
}

/* ======================== Stock-Compatible RPS DB Writer ======================== */

#[derive(Clone, Debug)]
pub struct WriteProfile {
    pub id: String,
    pub title: String,
    pub seq_stdaa: Vec<u8>,
    pub pssm: Vec<i32>,          // len * 28
    pub freq_ratios: Option<Vec<i32>>, // len * 28 (optional)
    pub karlin_k: f64,
}

pub struct WriteDbParams<'a> {
    pub out_prefix: &'a str,
    pub title: &'a str,
    pub matrix_name: &'a str,
    pub gap_open: i32,
    pub gap_extend: i32,
    pub scale_factor: f64,
    pub threshold: f64,
    pub write_index: bool,
}

pub fn write_rps_db(profiles: &[WriteProfile], params: &WriteDbParams<'_>) -> io::Result<()> {
    let n = profiles.len();
    if let Some(parent) = Path::new(params.out_prefix).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    // 1. Build .phr and .psq + offsets
    let mut phr_buf = Vec::new();
    let mut hdr_offsets = Vec::with_capacity(n + 1);
    let mut psq_buf = Vec::new();
    let mut seq_offsets = Vec::with_capacity(n + 1);
    psq_buf.push(0u8); // leading sentinel

    let mut total_letters = 0u64;
    let mut max_seq_len = 0u32;

    for p in profiles {
        hdr_offsets.push(phr_buf.len() as u32);
        encode_phr_entry(&mut phr_buf, &p.id, &p.title);

        seq_offsets.push(psq_buf.len() as u32);
        psq_buf.extend_from_slice(&p.seq_stdaa);
        psq_buf.push(0u8);

        let l = p.seq_stdaa.len();
        total_letters += l as u64;
        if (l as u32) > max_seq_len {
            max_seq_len = l as u32;
        }
    }
    hdr_offsets.push(phr_buf.len() as u32);
    seq_offsets.push(psq_buf.len() as u32);

    fs::write(format!("{}.phr", params.out_prefix), &phr_buf)?;
    fs::write(format!("{}.psq", params.out_prefix), &psq_buf)?;

    // 2. Write .pin (BLAST DB v4)
    {
        let mut pin = Vec::new();
        pin.extend_from_slice(&4u32.to_be_bytes()); // version 4
        pin.extend_from_slice(&1u32.to_be_bytes()); // protein
        let tb = params.title.as_bytes();
        pin.extend_from_slice(&(tb.len() as u32).to_be_bytes());
        pin.extend_from_slice(tb);
        let ctime = b"Jan  1, 2026  0:00 AM\0\0\0"; // 24-byte aligned ctime matching BLAST+
        pin.extend_from_slice(&(ctime.len() as u32).to_be_bytes());
        pin.extend_from_slice(ctime);
        pin.extend_from_slice(&(n as u32).to_be_bytes());
        pin.extend_from_slice(&total_letters.to_le_bytes()); // LE u64
        pin.extend_from_slice(&max_seq_len.to_be_bytes());
        for &o in &hdr_offsets {
            pin.extend_from_slice(&o.to_be_bytes());
        }
        for &o in &seq_offsets {
            pin.extend_from_slice(&o.to_be_bytes());
        }
        fs::write(format!("{}.pin", params.out_prefix), &pin)?;
    }

    // 3. Build concatenated .rps and .freq
    let mut rps_offsets = Vec::with_capacity(n + 1);
    let mut cur_col = 0u32;
    for p in profiles {
        rps_offsets.push(cur_col);
        cur_col += p.seq_stdaa.len() as u32 + 1;
    }
    rps_offsets.push(cur_col);
    let total_cols = cur_col as usize;

    let mut concat_pssm = vec![SENTINEL_SCORE; total_cols * AA_SIZE];
    let mut concat_freq = vec![0i32; total_cols * AA_SIZE];
    for (i, p) in profiles.iter().enumerate() {
        let base = rps_offsets[i] as usize;
        let len = p.seq_stdaa.len();
        concat_pssm[base * AA_SIZE..(base + len) * AA_SIZE]
            .copy_from_slice(&p.pssm[..len * AA_SIZE]);
        if let Some(ref fr) = p.freq_ratios {
            if fr.len() >= len * AA_SIZE {
                concat_freq[base * AA_SIZE..(base + len) * AA_SIZE]
                    .copy_from_slice(&fr[..len * AA_SIZE]);
            }
        }
    }

    write_rps_matrix_file(
        &format!("{}.rps", params.out_prefix),
        n as u32,
        &rps_offsets,
        &concat_pssm,
    )?;
    write_rps_matrix_file(
        &format!("{}.freq", params.out_prefix),
        n as u32,
        &rps_offsets,
        &concat_freq,
    )?;

    // 4. Write .aux
    {
        let mut aux = BufWriter::new(File::create(format!("{}.aux", params.out_prefix))?);
        writeln!(aux, "{}", params.matrix_name)?;
        writeln!(aux, "{}", params.gap_open)?;
        writeln!(aux, "{}", params.gap_extend)?;
        writeln!(aux, "0.000000e+00")?;
        writeln!(aux, "0.000000e+00")?;
        writeln!(aux, "0")?;
        writeln!(aux, "0")?;
        writeln!(aux, "{:.6}", params.scale_factor)?;
        for p in profiles {
            writeln!(aux, "{}", p.seq_stdaa.len())?;
            writeln!(aux, "{:.6e}", p.karlin_k)?;
        }
        aux.flush()?;
    }

    // 5. Write .loo (exact NCBI BlastRPSLookupFile format so stock rpsblast reads natively!)
    if params.write_index {
        write_stock_loo(
            &format!("{}.loo", params.out_prefix),
            profiles,
            &rps_offsets,
            &concat_pssm,
            params.threshold,
            params.scale_factor,
        )?;
    }

    // 6. Write .psd and .psi (string ISAM index required by stock rpsblast tabular formatter)
    write_psd_psi(params.out_prefix, profiles)?;

    Ok(())
}

fn write_rps_matrix_file(
    path: &str,
    num_seqs: u32,
    offsets: &[u32],
    matrix: &[i32],
) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    w.write_all(&RPS_MAGIC_28.to_le_bytes())?;
    w.write_all(&num_seqs.to_le_bytes())?;
    for &o in offsets {
        w.write_all(&o.to_le_bytes())?;
    }
    let mut chunk = Vec::with_capacity(4096 * 4);
    for &v in matrix {
        chunk.extend_from_slice(&v.to_le_bytes());
        if chunk.len() >= 4096 * 4 {
            w.write_all(&chunk)?;
            chunk.clear();
        }
    }
    if !chunk.is_empty() {
        w.write_all(&chunk)?;
    }
    w.flush()
}

fn encode_ber_visiblestring(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    out.push(0x1A);
    let len = b.len();
    if len < 128 {
        out.push(len as u8);
    } else if len < 256 {
        out.push(0x81);
        out.push(len as u8);
    } else if len < 65536 {
        out.push(0x82);
        out.push((len >> 8) as u8);
        out.push((len & 0xFF) as u8);
    } else {
        out.push(0x84);
        out.extend_from_slice(&(len as u32).to_be_bytes());
    }
    out.extend_from_slice(b);
}

fn encode_phr_entry(out: &mut Vec<u8>, id: &str, title: &str) {
    // Blast-def-line-set ::= SEQUENCE OF Blast-def-line (indefinite-length BER)
    out.extend_from_slice(&[0x30, 0x80, 0x30, 0x80]);
    // [0] title
    out.extend_from_slice(&[0xA0, 0x80]);
    encode_ber_visiblestring(out, title);
    out.extend_from_slice(&[0x00, 0x00]);
    // [1] seqid -> SEQUENCE OF { local str id }
    out.extend_from_slice(&[0xA1, 0x80, 0x30, 0x80, 0xA0, 0x80, 0xA1, 0x80]);
    encode_ber_visiblestring(out, id);
    out.extend_from_slice(&[0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
    // [2] taxid 0
    out.extend_from_slice(&[0xA2, 0x80, 0x02, 0x01, 0x00, 0x00, 0x00]);
    // close Blast-def-line and Blast-def-line-set
    out.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]);
}

/// Write exact stock-compatible `.loo` file (magic 7703, 40-byte header, 32768 x 16-byte backbone,
/// followed by 4-word dummy header + overflow i32 array).
fn write_stock_loo(
    path: &str,
    profiles: &[WriteProfile],
    rps_offsets: &[u32],
    concat_pssm: &[i32],
    threshold: f64,
    scale_factor: f64,
) -> io::Result<()> {
    let thresh_i = (threshold * scale_factor).floor() as i32;
    let mut lists: Vec<Vec<i32>> = vec![Vec::new(); 32768];

    for (pid, prof) in profiles.iter().enumerate() {
        let base = rps_offsets[pid] as usize;
        let len = prof.seq_stdaa.len();
        if len < 3 {
            continue;
        }
        for c in 0..=len - 3 {
            let col0 = &concat_pssm[(base + c) * AA_SIZE..(base + c + 1) * AA_SIZE];
            let col1 = &concat_pssm[(base + c + 1) * AA_SIZE..(base + c + 2) * AA_SIZE];
            let col2 = &concat_pssm[(base + c + 2) * AA_SIZE..(base + c + 3) * AA_SIZE];

            let mut max1 = i32::MIN / 4;
            let mut max2 = i32::MIN / 4;
            for &a in &STD_AA {
                max1 = max1.max(col1[a as usize]);
                max2 = max2.max(col2[a as usize]);
            }
            let min_s0 = thresh_i - max1 - max2;
            let db_end_pos = (base + c + 2) as i32;

            for &a0 in &STD_AA {
                let s0 = col0[a0 as usize];
                if s0 < min_s0 {
                    continue;
                }
                let min_s1 = thresh_i - s0 - max2;
                let k0 = (a0 as usize) << 10;
                for &a1 in &STD_AA {
                    let s1 = col1[a1 as usize];
                    if s1 < min_s1 {
                        continue;
                    }
                    let need2 = thresh_i - s0 - s1;
                    let k01 = k0 | ((a1 as usize) << 5);
                    for &a2 in &STD_AA {
                        if col2[a2 as usize] >= need2 {
                            lists[k01 | (a2 as usize)].push(db_end_pos);
                        }
                    }
                }
            }
        }
    }

    // Build 32768 backbone cells (4 i32 each) + overflow (4 leading zero i32s + packed remaining entries)
    let mut backbone = vec![0i32; 32768 * 4];
    let mut overflow = vec![0i32; 4]; // 16-byte leading padding matching NCBI BlastRPSLookup

    for (cell, hits) in lists.iter().enumerate() {
        let n = hits.len();
        let b = cell * 4;
        backbone[b] = n as i32;
        if n == 0 {
            continue;
        }
        if n <= 3 {
            for (j, &pos) in hits.iter().enumerate() {
                backbone[b + 1 + j] = pos;
            }
        } else {
            // 1 inline entry + (n-1) entries in overflow; cell[2] = byte offset relative to overflow[4]
            backbone[b + 1] = hits[0];
            let byte_off = (overflow.len() - 4) * 4;
            backbone[b + 2] = byte_off as i32;
            backbone[b + 3] = 0;
            overflow.extend_from_slice(&hits[1..]);
        }
    }

    let start_of_backbone = 40i32;
    let end_of_overflow = start_of_backbone + (backbone.len() * 4) as i32 + (overflow.len() * 4) as i32;

    let mut w = BufWriter::new(File::create(path)?);
    let mut hdr = [0i32; 10];
    hdr[0] = RPS_MAGIC_28 as i32;
    hdr[8] = start_of_backbone;
    hdr[9] = end_of_overflow;
    for &v in &hdr {
        w.write_all(&v.to_le_bytes())?;
    }
    let mut buf = Vec::with_capacity(65536);
    for &v in &backbone {
        buf.extend_from_slice(&v.to_le_bytes());
        if buf.len() >= 65536 {
            w.write_all(&buf)?;
            buf.clear();
        }
    }
    for &v in &overflow {
        buf.extend_from_slice(&v.to_le_bytes());
        if buf.len() >= 65536 {
            w.write_all(&buf)?;
            buf.clear();
        }
    }
    if !buf.is_empty() {
        w.write_all(&buf)?;
    }
    w.flush()
}

fn write_psd_psi(prefix: &str, profiles: &[WriteProfile]) -> io::Result<()> {
    let mut entries: Vec<String> = Vec::with_capacity(profiles.len() * 2);
    for (oid, p) in profiles.iter().enumerate() {
        let lower = p.id.to_ascii_lowercase();
        entries.push(format!("{lower}\x02{oid}"));
        if !lower.contains('|') {
            entries.push(format!("lcl|{lower}\x02{oid}"));
        }
    }
    entries.sort();
    entries.dedup();

    let page_size = 64usize;
    let num_terms = entries.len();
    let num_pages = (num_terms + page_size - 1).max(1) / page_size;

    let mut psd_bytes = Vec::new();
    let mut page_psd_offsets = Vec::with_capacity(num_pages + 1);
    let mut sample_lines: Vec<Vec<u8>> = Vec::with_capacity(num_pages);

    for (idx, line) in entries.iter().enumerate() {
        if idx % page_size == 0 {
            page_psd_offsets.push(psd_bytes.len() as u32);
            let mut s = line.as_bytes().to_vec();
            s.push(0u8);
            sample_lines.push(s);
        }
        psd_bytes.extend_from_slice(line.as_bytes());
        psd_bytes.push(b'\n');
    }
    page_psd_offsets.push(psd_bytes.len() as u32);

    fs::write(format!("{prefix}.psd"), &psd_bytes)?;

    // Build .psi
    let header_and_tables = 9 * 4 + (num_pages + 1) * 4 + (num_pages + 1) * 4;
    let mut sample_offsets = Vec::with_capacity(num_pages + 1);
    let mut cur = header_and_tables as u32;
    for s in &sample_lines {
        sample_offsets.push(cur);
        cur += s.len() as u32;
    }
    sample_offsets.push(cur);

    let mut psi = Vec::with_capacity(cur as usize);
    for v in [
        1u32,
        2u32,
        psd_bytes.len() as u32,
        num_terms as u32,
        num_pages as u32,
        page_size as u32,
        4096u32,
        0u32,
        0u32,
    ] {
        psi.extend_from_slice(&v.to_be_bytes());
    }
    for &o in &page_psd_offsets {
        psi.extend_from_slice(&o.to_be_bytes());
    }
    for &o in &sample_offsets {
        psi.extend_from_slice(&o.to_be_bytes());
    }
    for s in &sample_lines {
        psi.extend_from_slice(s);
    }
    fs::write(format!("{prefix}.psi"), &psi)
}
