use std::path::Path;

use crate::cli::Config;
use crate::gzip::read_file_maybe_gzip;

pub struct ReadSet {
    pub data: Vec<u8>,
    pub offsets: Vec<usize>,
}

impl ReadSet {
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn read(&self, idx: usize) -> &[u8] {
        let s = self.offsets[idx];
        let e = self.offsets[idx + 1];
        &self.data[s..e]
    }
}

pub fn load_reads(cfg: &Config) -> Result<ReadSet, String> {
    let mut data = Vec::new();
    let mut offsets = vec![0usize];
    for path in &cfg.inputs {
        load_one_file(path, cfg, &mut data, &mut offsets)?;
    }
    Ok(ReadSet { data, offsets })
}

fn load_one_file(
    path: &Path,
    cfg: &Config,
    data: &mut Vec<u8>,
    offsets: &mut Vec<usize>,
) -> Result<(), String> {
    let buf = read_file_maybe_gzip(path)
        .map_err(|e| format!("failed to read {}: {}", path.display(), e))?;
    if buf.is_empty() {
        return Ok(());
    }

    let first = buf.iter().copied().find(|b| !b.is_ascii_whitespace());
    match first {
        Some(b'@') => parse_fastq(&buf, cfg, data, offsets),
        Some(b'>') => parse_fasta(&buf, cfg, data, offsets),
        Some(c) => Err(format!(
            "unrecognized sequence format in {} (starts with '{}')",
            path.display(),
            c as char
        )),
        None => Ok(()),
    }
}

#[inline]
fn is_chaste_header(header: &[u8]) -> bool {
    // Illumina Casava 1.8 header contains " <read>:Y:<flags>:<index>" for unchaste reads.
    if let Some(pos) = header.iter().position(|&b| b == b' ') {
        let rest = &header[pos + 1..];
        let mut colons = 0usize;
        for i in 0..rest.len() {
            if rest[i] == b':' {
                colons += 1;
                if colons == 1 && i + 2 < rest.len() && rest[i + 1] == b'Y' && rest[i + 2] == b':' {
                    return false;
                }
                if colons > 1 {
                    break;
                }
            }
        }
    }
    true
}

#[inline]
fn is_masked_or_n(b: u8) -> bool {
    matches!(b, b'N' | b'n' | b'a' | b'c' | b'g' | b't')
}

fn push_trimmed_read(
    seq: &[u8],
    qual: Option<&[u8]>,
    cfg: &Config,
    data: &mut Vec<u8>,
    offsets: &mut Vec<usize>,
) {
    let n = seq.len();
    if n < cfg.k {
        return;
    }

    let mut start = 0usize;
    let mut end = n;

    if let (Some(tq), Some(q)) = (cfg.trim_quality, qual) {
        let off = cfg.quality_offset;
        let qn = q.len().min(n);
        while start < qn && q[start].saturating_sub(off) < tq {
            start += 1;
        }
        end = qn;
        while end > start && q[end - 1].saturating_sub(off) < tq {
            end -= 1;
        }
    }

    if cfg.trim_masked {
        while start < end && is_masked_or_n(seq[start]) {
            start += 1;
        }
        while end > start && is_masked_or_n(seq[end - 1]) {
            end -= 1;
        }
    }

    if end - start < cfg.k {
        return;
    }

    if let (Some(mq), Some(q)) = (cfg.mask_quality, qual) {
        let off = cfg.quality_offset;
        for i in start..end {
            let b = seq[i];
            if i < q.len() && q[i].saturating_sub(off) < mq {
                data.push(b'N');
            } else {
                data.push(b);
            }
        }
    } else {
        data.extend_from_slice(&seq[start..end]);
    }
    offsets.push(data.len());
}

#[inline]
fn next_line(buf: &[u8], pos: &mut usize) -> Option<&'static [u8]> {
    let _ = (buf, pos);
    None
}

#[inline]
fn read_line<'a>(buf: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
    let _ = next_line;
    if *pos >= buf.len() {
        return None;
    }
    let start = *pos;
    let mut end = start;
    while end < buf.len() && buf[end] != b'\n' {
        end += 1;
    }
    *pos = if end < buf.len() { end + 1 } else { buf.len() };
    let line = if end > start && buf[end - 1] == b'\r' {
        &buf[start..end - 1]
    } else {
        &buf[start..end]
    };
    Some(line)
}

fn parse_fastq(
    buf: &[u8],
    cfg: &Config,
    data: &mut Vec<u8>,
    offsets: &mut Vec<usize>,
) -> Result<(), String> {
    data.reserve(buf.len() / 2);
    offsets.reserve(buf.len() / 120);

    let mut pos = 0usize;
    let need_qual = cfg.trim_quality.is_some() || cfg.mask_quality.is_some();

    while let Some(header) = read_line(buf, &mut pos) {
        if header.is_empty() {
            continue;
        }
        if header[0] != b'@' {
            return Err("malformed FASTQ record: missing '@' header".to_string());
        }
        let seq = read_line(buf, &mut pos)
            .ok_or_else(|| "truncated FASTQ record: missing sequence".to_string())?;
        let _plus = read_line(buf, &mut pos)
            .ok_or_else(|| "truncated FASTQ record: missing '+' line".to_string())?;
        let qual = read_line(buf, &mut pos)
            .ok_or_else(|| "truncated FASTQ record: missing quality line".to_string())?;

        if cfg.chastity && !is_chaste_header(header) {
            continue;
        }
        let qopt = if need_qual { Some(qual) } else { None };
        push_trimmed_read(seq, qopt, cfg, data, offsets);
    }
    Ok(())
}

fn parse_fasta(
    buf: &[u8],
    cfg: &Config,
    data: &mut Vec<u8>,
    offsets: &mut Vec<usize>,
) -> Result<(), String> {
    data.reserve(buf.len());
    let mut pos = 0usize;
    let mut cur = Vec::new();
    let mut keep = true;

    while let Some(line) = read_line(buf, &mut pos) {
        if line.is_empty() {
            continue;
        }
        if line[0] == b'>' {
            if keep && !cur.is_empty() {
                push_trimmed_read(&cur, None, cfg, data, offsets);
            }
            cur.clear();
            keep = !cfg.chastity || is_chaste_header(line);
        } else if keep {
            cur.extend_from_slice(line);
        }
    }
    if keep && !cur.is_empty() {
        push_trimmed_read(&cur, None, cfg, data, offsets);
    }
    Ok(())
}
