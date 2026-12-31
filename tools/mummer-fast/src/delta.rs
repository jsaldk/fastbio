use crate::simd::LineIter;
use std::fs;
use std::io::Write;
use std::path::Path;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeltaAlignment {
    pub s_r: i64,
    pub e_r: i64,
    pub s_q: i64,
    pub e_q: i64,
    pub errors: i64,
    pub sim_errors: i64,
    pub non_alpha: i64,
    pub deltas: Vec<i64>,
}

impl DeltaAlignment {
    #[inline]
    pub fn len_r(&self) -> i64 {
        (self.e_r - self.s_r).abs() + 1
    }

    #[inline]
    pub fn len_q(&self) -> i64 {
        (self.e_q - self.s_q).abs() + 1
    }

    #[inline]
    pub fn total_indel_r(&self) -> i64 {
        self.deltas.iter().filter(|&&d| d < 0).count() as i64
    }

    /// Total alignment length (columns), matching MUMmer 3 `alen`.
    #[inline]
    pub fn alen(&self) -> i64 {
        self.len_r() + self.total_indel_r()
    }

    /// Percent identity in f32 matching MUMmer 3 float precision.
    #[inline]
    pub fn idy_f32(&self) -> f32 {
        let len = self.alen();
        if len <= 0 {
            return 0.0;
        }
        ((len - self.errors) as f32 / len as f32) * 100.0
    }

    #[inline]
    pub fn sim_f32(&self) -> f32 {
        let len = self.alen();
        if len <= 0 {
            return 0.0;
        }
        ((len - self.sim_errors) as f32 / len as f32) * 100.0
    }

    #[inline]
    pub fn stp_f32(&self) -> f32 {
        let len = self.alen();
        if len <= 0 {
            return 0.0;
        }
        (self.non_alpha as f32 / (2.0 * len as f32)) * 100.0
    }

    #[inline]
    pub fn lo_r(&self) -> i64 {
        self.s_r.min(self.e_r)
    }

    #[inline]
    pub fn hi_r(&self) -> i64 {
        self.s_r.max(self.e_r)
    }

    #[inline]
    pub fn lo_q(&self) -> i64 {
        self.s_q.min(self.e_q)
    }

    #[inline]
    pub fn hi_q(&self) -> i64 {
        self.s_q.max(self.e_q)
    }

    #[inline]
    pub fn frame_r(&self) -> i32 {
        if self.s_r <= self.e_r { 1 } else { -1 }
    }

    #[inline]
    pub fn frame_q(&self) -> i32 {
        if self.s_q <= self.e_q { 1 } else { -1 }
    }
}

#[derive(Clone, Debug)]
pub struct DeltaRecord {
    pub ref_id: String,
    pub qry_id: String,
    pub ref_len: i64,
    pub qry_len: i64,
    pub aligns: Vec<DeltaAlignment>,
}

#[derive(Clone, Debug)]
pub struct DeltaFile {
    pub ref_path: String,
    pub qry_path: String,
    pub data_type: String,
    pub records: Vec<DeltaRecord>,
}

pub fn read_delta(path: &Path) -> Result<DeltaFile, String> {
    let data = fs::read(path)
        .map_err(|e| format!("failed to read delta file '{}': {}", path.display(), e))?;
    parse_delta_bytes(&data, &path.display().to_string())
}

pub fn parse_delta_bytes(data: &[u8], label: &str) -> Result<DeltaFile, String> {
    if data.is_empty() {
        return Err(format!("empty delta file '{}'", label));
    }
    let mut lines = LineIter::new(data);

    let line1 = lines
        .next()
        .ok_or_else(|| format!("missing header line in delta '{}'", label))?;
    let line1_str = std::str::from_utf8(line1)
        .map_err(|_| format!("invalid UTF-8 on line 1 of delta '{}'", label))?;
    let mut parts1 = line1_str.split_whitespace();
    let ref_path = parts1
        .next()
        .ok_or_else(|| format!("missing ref path on line 1 of delta '{}'", label))?
        .to_string();
    let qry_path = parts1
        .next()
        .ok_or_else(|| format!("missing query path on line 1 of delta '{}'", label))?
        .to_string();
    if parts1.next().is_some() {
        return Err(format!("unexpected extra tokens on line 1 of delta '{}'", label));
    }

    let line2 = lines
        .next()
        .ok_or_else(|| format!("missing data type line in delta '{}'", label))?;
    let data_type = std::str::from_utf8(line2)
        .map_err(|_| format!("invalid UTF-8 on line 2 of delta '{}'", label))?
        .trim()
        .to_string();
    if data_type != "NUCMER" && data_type != "PROMER" {
        return Err(format!(
            "invalid delta data type '{}' in '{}' (expected NUCMER or PROMER)",
            data_type, label
        ));
    }

    let mut records: Vec<DeltaRecord> = Vec::new();
    let mut cur_rec: Option<DeltaRecord> = None;
    let mut cur_aln: Option<DeltaAlignment> = None;

    for (idx, line) in lines.enumerate() {
        let line_no = idx + 3;
        if line.is_empty() {
            continue;
        }
        if line[0] == b'>' {
            if cur_aln.is_some() {
                return Err(format!(
                    "unterminated alignment block before line {} in '{}'",
                    line_no, label
                ));
            }
            if let Some(rec) = cur_rec.take() {
                records.push(rec);
            }
            let s = std::str::from_utf8(&line[1..])
                .map_err(|_| format!("invalid UTF-8 at line {} in '{}'", line_no, label))?;
            let toks: Vec<&str> = s.split_whitespace().collect();
            if toks.len() != 4 {
                return Err(format!(
                    "malformed record header at line {} in '{}'",
                    line_no, label
                ));
            }
            let ref_len: i64 = toks[2].parse().map_err(|_| {
                format!("invalid ref length at line {} in '{}'", line_no, label)
            })?;
            let qry_len: i64 = toks[3].parse().map_err(|_| {
                format!("invalid query length at line {} in '{}'", line_no, label)
            })?;
            if ref_len <= 0 || qry_len <= 0 {
                return Err(format!(
                    "non-positive sequence length at line {} in '{}'",
                    line_no, label
                ));
            }
            cur_rec = Some(DeltaRecord {
                ref_id: toks[0].to_string(),
                qry_id: toks[1].to_string(),
                ref_len,
                qry_len,
                aligns: Vec::new(),
            });
        } else if let Some(ref mut aln) = cur_aln {
            let s = std::str::from_utf8(line)
                .map_err(|_| format!("invalid UTF-8 at line {} in '{}'", line_no, label))?
                .trim();
            let d: i64 = s
                .parse()
                .map_err(|_| format!("invalid delta offset '{}' at line {} in '{}'", s, line_no, label))?;
            if d == 0 {
                let finished = cur_aln.take().unwrap();
                cur_rec
                    .as_mut()
                    .ok_or_else(|| format!("alignment without record at line {} in '{}'", line_no, label))?
                    .aligns
                    .push(finished);
            } else {
                aln.deltas.push(d);
            }
        } else {
            let rec = cur_rec.as_ref().ok_or_else(|| {
                format!(
                    "alignment header before first '>' record at line {} in '{}'",
                    line_no, label
                )
            })?;
            let s = std::str::from_utf8(line)
                .map_err(|_| format!("invalid UTF-8 at line {} in '{}'", line_no, label))?;
            let nums: Vec<i64> = s
                .split_whitespace()
                .map(|t| t.parse::<i64>())
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| {
                    format!(
                        "malformed alignment header at line {} in '{}'",
                        line_no, label
                    )
                })?;
            if nums.len() != 7 {
                return Err(format!(
                    "expected 7 fields in alignment header at line {} in '{}', got {}",
                    line_no,
                    label,
                    nums.len()
                ));
            }
            let (s_r, e_r, s_q, e_q, errors, sim_errors, non_alpha) =
                (nums[0], nums[1], nums[2], nums[3], nums[4], nums[5], nums[6]);
            if s_r < 1
                || e_r < 1
                || s_r > rec.ref_len
                || e_r > rec.ref_len
                || s_q < 1
                || e_q < 1
                || s_q > rec.qry_len
                || e_q > rec.qry_len
                || errors < 0
                || sim_errors < 0
                || non_alpha < 0
            {
                return Err(format!(
                    "out-of-range alignment coordinates at line {} in '{}'",
                    line_no, label
                ));
            }
            cur_aln = Some(DeltaAlignment {
                s_r,
                e_r,
                s_q,
                e_q,
                errors,
                sim_errors,
                non_alpha,
                deltas: Vec::new(),
            });
        }
    }

    if cur_aln.is_some() {
        return Err(format!("truncated alignment block at EOF in '{}'", label));
    }
    if let Some(rec) = cur_rec.take() {
        records.push(rec);
    }

    Ok(DeltaFile {
        ref_path,
        qry_path,
        data_type,
        records,
    })
}

#[cfg(not(feature = "blood-backport"))]
#[inline]
pub fn push_u64(buf: &mut Vec<u8>, mut v: u64) {
    if v == 0 {
        buf.push(b'0');
        return;
    }
    let mut tmp = [0u8; 20];
    let mut i = 20;
    while v > 0 {
        i -= 1;
        tmp[i] = b'0' + (v % 10) as u8;
        v /= 10;
    }
    buf.extend_from_slice(&tmp[i..]);
}

#[cfg(feature = "blood-backport")]
mod packed_decimal {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../shared/packed_decimal.rs"));
}

#[cfg(feature = "blood-backport")]
#[inline]
pub fn push_u64(buf: &mut Vec<u8>, v: u64) {
    packed_decimal::push_u64(buf, v);
}

#[cfg(all(test, feature = "blood-backport"))]
#[test]
fn packed_output_matches_display() {
    let mut bytes = vec![b'#'];
    for n in [0, 9, 10, 99, 100, 99_999_999, 100_000_000, u64::MAX] {
        bytes.truncate(1);
        push_u64(&mut bytes, n);
        assert_eq!(bytes, format!("#{n}").as_bytes());
    }
}

#[inline]
pub fn push_i64(buf: &mut Vec<u8>, v: i64) {
    if v < 0 {
        buf.push(b'-');
        push_u64(buf, v.unsigned_abs());
    } else {
        push_u64(buf, v as u64);
    }
}

pub fn write_delta<W: Write>(delta: &DeltaFile, out: &mut W) -> std::io::Result<()> {
    let mut buf: Vec<u8> = Vec::with_capacity(64 * 1024);
    buf.extend_from_slice(delta.ref_path.as_bytes());
    buf.push(b' ');
    buf.extend_from_slice(delta.qry_path.as_bytes());
    buf.push(b'\n');
    buf.extend_from_slice(delta.data_type.as_bytes());
    buf.push(b'\n');
    for rec in &delta.records {
        if rec.aligns.is_empty() {
            continue;
        }
        buf.push(b'>');
        buf.extend_from_slice(rec.ref_id.as_bytes());
        buf.push(b' ');
        buf.extend_from_slice(rec.qry_id.as_bytes());
        buf.push(b' ');
        push_i64(&mut buf, rec.ref_len);
        buf.push(b' ');
        push_i64(&mut buf, rec.qry_len);
        buf.push(b'\n');
        for aln in &rec.aligns {
            push_i64(&mut buf, aln.s_r);
            buf.push(b' ');
            push_i64(&mut buf, aln.e_r);
            buf.push(b' ');
            push_i64(&mut buf, aln.s_q);
            buf.push(b' ');
            push_i64(&mut buf, aln.e_q);
            buf.push(b' ');
            push_i64(&mut buf, aln.errors);
            buf.push(b' ');
            push_i64(&mut buf, aln.sim_errors);
            buf.push(b' ');
            push_i64(&mut buf, aln.non_alpha);
            buf.push(b'\n');
            for &d in &aln.deltas {
                push_i64(&mut buf, d);
                buf.push(b'\n');
                if buf.len() >= 60 * 1024 {
                    out.write_all(&buf)?;
                    buf.clear();
                }
            }
            buf.extend_from_slice(b"0\n");
            if buf.len() >= 60 * 1024 {
                out.write_all(&buf)?;
                buf.clear();
            }
        }
    }
    if !buf.is_empty() {
        out.write_all(&buf)?;
    }
    Ok(())
}
