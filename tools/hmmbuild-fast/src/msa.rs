/// Multiple sequence alignment parser supporting Stockholm (multi-MSA),
/// aligned FASTA, and Clustal formats.
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Chain, Cursor, Read};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct Msa {
    pub name: String,
    pub names: Vec<String>,
    pub seqs: Vec<Vec<u8>>,
    pub rf: Option<Vec<u8>>,
    pub weights: Option<Vec<f64>>,
}

/// Compact contiguous row-major MSA (`data.len() == nseq * alen`) with zero per-sequence heap
/// allocations and no unused sequence-name allocations.
#[derive(Clone, Debug)]
pub struct FlatMsa {
    pub name: String,
    pub nseq: usize,
    pub alen: usize,
    pub data: Vec<u8>,
    pub rf: Option<Vec<u8>>,
    pub weights: Option<Vec<f64>>,
}

impl FlatMsa {
    #[inline]
    pub fn nseq(&self) -> usize {
        self.nseq
    }

    #[inline]
    pub fn alen(&self) -> usize {
        self.alen
    }

    pub fn from_msa(msa: &Msa) -> Self {
        let nseq = msa.nseq();
        let alen = msa.alen();
        let mut data = Vec::with_capacity(nseq * alen);
        for s in &msa.seqs {
            data.extend_from_slice(s);
        }
        Self {
            name: msa.name.clone(),
            nseq,
            alen,
            data,
            rf: msa.rf.clone(),
            weights: msa.weights.clone(),
        }
    }
}

/// Streaming zero-name-allocation aligned FASTA reader producing a contiguous [`FlatMsa`].
pub fn read_aligned_fasta_flat(path: &Path) -> Result<FlatMsa, String> {
    let default_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unnamed")
        .to_string();
    let file = File::open(path)
        .map_err(|e| format!("failed to read MSA '{}': {e}", path.display()))?;
    let file_len = file.metadata().map(|m| m.len() as usize).unwrap_or(0);
    read_aligned_fasta_flat_reader(file, default_name, file_len, path)
}

/// Streaming aligned FASTA reader over an already-opened stream (supports regular files and FIFOs).
pub fn read_aligned_fasta_flat_reader<R: Read>(
    stream: R,
    default_name: String,
    size_hint: usize,
    display_path: &Path,
) -> Result<FlatMsa, String> {
    let mut reader = BufReader::with_capacity(256 * 1024, stream);

    let mut data: Vec<u8> = Vec::with_capacity(size_hint);
    let mut nseq = 0usize;
    let mut alen = 0usize;
    let mut cur_len = 0usize;
    let mut in_header = false;
    let mut line_start = true;
    let mut started = false;

    loop {
        let buf = reader
            .fill_buf()
            .map_err(|e| format!("failed to read MSA '{}': {e}", display_path.display()))?;
        if buf.is_empty() {
            break;
        }
        let buf_len = buf.len();
        let mut idx = 0usize;

        while idx < buf_len {
            if in_header {
                if let Some(rel) = buf[idx..].iter().position(|&b| b == b'\n') {
                    in_header = false;
                    line_start = true;
                    idx += rel + 1;
                } else {
                    idx = buf_len;
                }
                continue;
            }
            if line_start {
                let b = buf[idx];
                if b == b'>' {
                    if started {
                        if nseq == 1 {
                            alen = cur_len;
                        } else if cur_len != alen {
                            return Err(format!(
                                "aligned FASTA length mismatch at seq {}: {} != {alen}",
                                nseq, cur_len
                            ));
                        }
                    }
                    started = true;
                    nseq += 1;
                    cur_len = 0;
                    in_header = true;
                    line_start = false;
                    idx += 1;
                    continue;
                }
                if b.is_ascii_whitespace() {
                    idx += 1;
                    continue;
                }
                if !started {
                    // Skip non-header leading bytes before first '>' (matches parse_aligned_fasta).
                    if let Some(rel) = buf[idx..].iter().position(|&b| b == b'\n') {
                        idx += rel + 1;
                        line_start = true;
                    } else {
                        idx = buf_len;
                    }
                    continue;
                }
                line_start = false;
            }

            let seg = &buf[idx..];
            let (line_end, hit_nl) = match seg.iter().position(|&b| b == b'\n') {
                Some(rel) => (rel, true),
                None => (seg.len(), false),
            };
            let mut line = &seg[..line_end];
            while let Some(&last) = line.last() {
                if last.is_ascii_whitespace() {
                    line = &line[..line.len() - 1];
                } else {
                    break;
                }
            }
            // Fast path: all bytes > ' ' guarantees zero ASCII whitespace (auto-vectorizable).
            if !line.iter().any(|&b| b <= b' ') {
                data.extend_from_slice(line);
                cur_len += line.len();
            } else {
                for &b in line {
                    if !b.is_ascii_whitespace() {
                        data.push(b);
                        cur_len += 1;
                    }
                }
            }
            idx += if hit_nl { line_end + 1 } else { line_end };
            if hit_nl {
                line_start = true;
            }
        }
        reader.consume(buf_len);
    }

    if nseq == 0 {
        return Err("empty FASTA alignment".to_string());
    }
    if nseq == 1 {
        alen = cur_len;
    } else if cur_len != alen {
        return Err(format!(
            "aligned FASTA length mismatch at seq {}: {} != {alen}",
            nseq, cur_len
        ));
    }

    Ok(FlatMsa {
        name: default_name,
        nseq,
        alen,
        data,
        rf: None,
        weights: None,
    })
}

/// Open an MSA input once, detect its format from the buffered prefix when `informat` is `None`,
/// and return a replayable stream (`Chain<Cursor<Vec<u8>>, File>`) plus a file-length hint so
/// single-writer FIFOs and pipes are never opened twice.
pub fn open_and_detect_format(
    path: &Path,
    informat: Option<&str>,
) -> Result<(String, Chain<Cursor<Vec<u8>>, File>, usize), String> {
    let file = File::open(path)
        .map_err(|e| format!("failed to read MSA '{}': {e}", path.display()))?;
    let file_len = file.metadata().map(|m| m.len() as usize).unwrap_or(0);
    if let Some(f) = informat {
        return Ok((
            f.to_ascii_lowercase(),
            Cursor::new(Vec::new()).chain(file),
            file_len,
        ));
    }

    let mut reader = BufReader::with_capacity(8192, file);
    let mut prefix = Vec::new();
    let mut line = Vec::new();
    let mut fmt = "fasta".to_string();
    loop {
        line.clear();
        let n = reader
            .read_until(b'\n', &mut line)
            .map_err(|e| format!("failed to read MSA '{}': {e}", path.display()))?;
        if n == 0 {
            break;
        }
        prefix.extend_from_slice(&line);
        let t = trim_ascii_bytes(&line);
        if t.is_empty() {
            continue;
        }
        if t.starts_with(b"# STOCKHOLM") {
            fmt = "stockholm".to_string();
        } else if t.starts_with(b">") {
            fmt = "fasta".to_string();
        } else if t.starts_with(b"CLUSTAL")
            || t.starts_with(b"MUSCLE")
            || t.starts_with(b"PROBCONS")
        {
            fmt = "clustal".to_string();
        }
        break;
    }
    prefix.extend_from_slice(reader.buffer());
    let file = reader.into_inner();
    Ok((fmt, Cursor::new(prefix).chain(file), file_len))
}

/// Detect MSA format from the first non-empty line of a file without reading the entire file.
pub fn detect_file_format(path: &Path) -> Result<String, String> {
    let (fmt, _, _) = open_and_detect_format(path, None)?;
    Ok(fmt)
}

/// Split raw Stockholm file bytes into per-MSA record slices delimited by `//` lines.
pub fn split_stockholm_blocks(data: &[u8]) -> Vec<&[u8]> {
    let mut blocks = Vec::new();
    let mut start = 0usize;
    let mut pos = 0usize;
    let len = data.len();

    while pos < len {
        let line_end = data[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .map(|r| pos + r)
            .unwrap_or(len);
        let mut s = pos;
        let mut e = line_end;
        while s < e && data[s].is_ascii_whitespace() {
            s += 1;
        }
        while e > s && data[e - 1].is_ascii_whitespace() {
            e -= 1;
        }
        let next_pos = if line_end < len { line_end + 1 } else { len };
        if e - s == 2 && data[s] == b'/' && data[s + 1] == b'/' {
            let blk = &data[start..pos];
            if blk.iter().any(|&b| !b.is_ascii_whitespace()) {
                blocks.push(blk);
            }
            start = next_pos;
        }
        pos = next_pos;
    }
    if start < len && data[start..].iter().any(|&b| !b.is_ascii_whitespace()) {
        blocks.push(&data[start..]);
    }
    blocks
}

#[inline]
fn trim_ascii_bytes(mut s: &[u8]) -> &[u8] {
    while let Some(&b) = s.first() {
        if b.is_ascii_whitespace() {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&b) = s.last() {
        if b.is_ascii_whitespace() {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

#[inline]
fn split_first_two_tokens(s: &[u8]) -> Option<(&[u8], &[u8])> {
    let mut i = 0usize;
    while i < s.len() && s[i].is_ascii_whitespace() {
        i += 1;
    }
    let s1 = i;
    while i < s.len() && !s[i].is_ascii_whitespace() {
        i += 1;
    }
    if i == s1 {
        return None;
    }
    let tok1 = &s[s1..i];
    while i < s.len() && s[i].is_ascii_whitespace() {
        i += 1;
    }
    let s2 = i;
    while i < s.len() && !s[i].is_ascii_whitespace() {
        i += 1;
    }
    if i == s2 {
        return None;
    }
    Some((tok1, &s[s2..i]))
}

/// Fast zero-name-allocation parser for one Stockholm MSA block into [`FlatMsa`].
/// Uses borrowed `&[u8]` name keys plus a sequential interleaved-block cursor that avoids
/// `HashMap` lookups on blocks 2..N of standard wrapped Stockholm alignments.
pub fn parse_stockholm_block_flat(block: &[u8], default_name: &str) -> Result<Option<FlatMsa>, String> {
    let mut name_order: Vec<&[u8]> = Vec::new();
    let mut name_idx: HashMap<&[u8], usize> = HashMap::new();
    let mut seqs: Vec<Vec<u8>> = Vec::new();
    let mut wt_map: HashMap<&[u8], f64> = HashMap::new();
    let mut rf: Vec<u8> = Vec::new();
    let mut msa_name: Option<String> = None;
    let mut block_cursor = 0usize;

    let mut pos = 0usize;
    let len = block.len();
    while pos < len {
        let line_end = block[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .map(|r| pos + r)
            .unwrap_or(len);
        let line = trim_ascii_bytes(&block[pos..line_end]);
        pos = if line_end < len { line_end + 1 } else { len };

        if line.is_empty() {
            block_cursor = 0;
            continue;
        }
        if line[0] == b'#' {
            if let Some(rest) = line.strip_prefix(b"#=GF ID") {
                let id = trim_ascii_bytes(rest);
                if !id.is_empty() {
                    msa_name = Some(String::from_utf8_lossy(id).into_owned());
                }
            } else if let Some(rest) = line.strip_prefix(b"#=GS") {
                if let Some((sname, after)) = split_first_two_tokens(rest) {
                    if after == b"WT" {
                        // Find third token after "WT"
                        let rest_str = std::str::from_utf8(rest).unwrap_or("");
                        let mut parts = rest_str.split_whitespace();
                        if let (Some(_), Some("WT"), Some(val)) =
                            (parts.next(), parts.next(), parts.next())
                        {
                            if let Ok(w) = val.parse::<f64>() {
                                wt_map.insert(sname, w);
                            }
                        }
                    }
                }
            } else if let Some(rest) = line.strip_prefix(b"#=GC RF") {
                rf.extend_from_slice(trim_ascii_bytes(rest));
            }
            continue;
        }

        let Some((name, seq_chunk)) = split_first_two_tokens(line) else {
            continue;
        };

        // Fast O(1) cursor check for interleaved Stockholm blocks (same sequence order each block).
        if block_cursor < name_order.len() && name_order[block_cursor] == name {
            seqs[block_cursor].extend_from_slice(seq_chunk);
            block_cursor += 1;
            continue;
        }

        if let Some(&idx) = name_idx.get(name) {
            seqs[idx].extend_from_slice(seq_chunk);
            block_cursor = idx + 1;
        } else {
            let idx = name_order.len();
            name_order.push(name);
            name_idx.insert(name, idx);
            let mut v = Vec::with_capacity(seq_chunk.len().max(256));
            v.extend_from_slice(seq_chunk);
            seqs.push(v);
            block_cursor = idx + 1;
        }
    }

    if seqs.is_empty() {
        return Ok(None);
    }

    let nseq = seqs.len();
    let alen = seqs[0].len();
    let mut data = Vec::with_capacity(nseq * alen);
    for (i, s) in seqs.iter().enumerate() {
        if s.len() != alen {
            let nm = String::from_utf8_lossy(name_order[i]);
            return Err(format!(
                "Stockholm alignment length mismatch for '{nm}': {} != {alen}",
                s.len()
            ));
        }
        data.extend_from_slice(s);
    }

    let weights = if wt_map.len() == nseq {
        Some(
            name_order
                .iter()
                .map(|nm| *wt_map.get(nm).unwrap_or(&1.0))
                .collect(),
        )
    } else {
        None
    };

    Ok(Some(FlatMsa {
        name: msa_name.unwrap_or_else(|| default_name.to_string()),
        nseq,
        alen,
        data,
        rf: if rf.is_empty() { None } else { Some(rf) },
        weights,
    }))
}

impl Msa {
    #[inline]
    pub fn nseq(&self) -> usize {
        self.seqs.len()
    }

    #[inline]
    pub fn alen(&self) -> usize {
        self.seqs.first().map(|s| s.len()).unwrap_or(0)
    }
}

pub fn read_msas(path: &Path, informat: Option<&str>) -> Result<Vec<Msa>, String> {
    let data = fs::read_to_string(path)
        .map_err(|e| format!("failed to read MSA '{}': {e}", path.display()))?;
    let default_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unnamed")
        .to_string();
    parse_msas_str(&data, &default_name, informat, path)
}

pub fn read_msas_from_reader<R: Read>(
    mut stream: R,
    default_name: &str,
    informat: Option<&str>,
    display_path: &Path,
) -> Result<Vec<Msa>, String> {
    let mut data = String::new();
    stream
        .read_to_string(&mut data)
        .map_err(|e| format!("failed to read MSA '{}': {e}", display_path.display()))?;
    parse_msas_str(&data, default_name, informat, display_path)
}

fn parse_msas_str(
    data: &str,
    default_name: &str,
    informat: Option<&str>,
    display_path: &Path,
) -> Result<Vec<Msa>, String> {
    let fmt = match informat {
        Some(f) => f.to_ascii_lowercase(),
        None => detect_format(data),
    };

    let msas = match fmt.as_str() {
        "stockholm" | "pfam" | "sto" => parse_stockholm(data, default_name)?,
        "fasta" | "afa" | "a2m" => vec![parse_aligned_fasta(data, default_name)?],
        "clustal" | "clustallike" | "aln" => vec![parse_clustal(data, default_name)?],
        other => return Err(format!("unsupported MSA format '{other}'")),
    };

    if msas.is_empty() {
        return Err(format!("no alignments found in '{}'", display_path.display()));
    }
    Ok(msas)
}

fn detect_format(data: &str) -> String {
    for line in data.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if t.starts_with("# STOCKHOLM") {
            return "stockholm".to_string();
        }
        if t.starts_with('>') {
            return "fasta".to_string();
        }
        if t.starts_with("CLUSTAL") || t.starts_with("MUSCLE") || t.starts_with("PROBCONS") {
            return "clustal".to_string();
        }
        break;
    }
    "fasta".to_string()
}

pub fn parse_stockholm(data: &str, default_name: &str) -> Result<Vec<Msa>, String> {
    let mut msas = Vec::new();
    let mut order: Vec<String> = Vec::new();
    let mut seq_map: HashMap<String, Vec<u8>> = HashMap::new();
    let mut wt_map: HashMap<String, f64> = HashMap::new();
    let mut rf: Vec<u8> = Vec::new();
    let mut msa_name: Option<String> = None;
    let mut has_any = false;

    let flush = |order: &mut Vec<String>,
                 seq_map: &mut HashMap<String, Vec<u8>>,
                 wt_map: &mut HashMap<String, f64>,
                 rf: &mut Vec<u8>,
                 msa_name: &mut Option<String>,
                 msas: &mut Vec<Msa>|
     -> Result<(), String> {
        if order.is_empty() {
            rf.clear();
            wt_map.clear();
            *msa_name = None;
            return Ok(());
        }
        let mut names = Vec::with_capacity(order.len());
        let mut seqs = Vec::with_capacity(order.len());
        let mut expected_len = None;
        let has_wt = wt_map.len() == order.len();
        let mut weights = if has_wt {
            Some(Vec::with_capacity(order.len()))
        } else {
            None
        };
        for name in order.drain(..) {
            let seq = seq_map.remove(&name).unwrap_or_default();
            if let Some(el) = expected_len {
                if seq.len() != el {
                    return Err(format!(
                        "Stockholm alignment length mismatch for '{name}': {} != {el}",
                        seq.len()
                    ));
                }
            } else {
                expected_len = Some(seq.len());
            }
            if let Some(ws) = weights.as_mut() {
                ws.push(*wt_map.get(&name).unwrap_or(&1.0));
            }
            names.push(name);
            seqs.push(seq);
        }
        let rf_opt = if rf.is_empty() {
            None
        } else {
            Some(std::mem::take(rf))
        };
        let nm = msa_name
            .take()
            .unwrap_or_else(|| default_name.to_string());
        wt_map.clear();
        seq_map.clear();
        msas.push(Msa {
            name: nm,
            names,
            seqs,
            rf: rf_opt,
            weights,
        });
        Ok(())
    };

    for raw in data.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if line == "//" {
            flush(&mut order, &mut seq_map, &mut wt_map, &mut rf, &mut msa_name, &mut msas)?;
            has_any = false;
            continue;
        }
        if line.starts_with('#') {
            has_any = true;
            if let Some(rest) = line.strip_prefix("#=GF ID") {
                let id = rest.trim();
                if !id.is_empty() {
                    msa_name = Some(id.to_string());
                }
            } else if let Some(rest) = line.strip_prefix("#=GS") {
                let mut parts = rest.split_whitespace();
                if let (Some(sname), Some(tag), Some(val)) =
                    (parts.next(), parts.next(), parts.next())
                {
                    if tag == "WT" {
                        if let Ok(w) = val.parse::<f64>() {
                            wt_map.insert(sname.to_string(), w);
                        }
                    }
                }
            } else if let Some(rest) = line.strip_prefix("#=GC RF") {
                rf.extend_from_slice(rest.trim().as_bytes());
            }
            continue;
        }
        has_any = true;
        let mut parts = line.split_whitespace();
        let (Some(name), Some(seq_str)) = (parts.next(), parts.next()) else {
            continue;
        };
        if let Some(buf) = seq_map.get_mut(name) {
            buf.extend_from_slice(seq_str.as_bytes());
        } else {
            order.push(name.to_string());
            seq_map.insert(name.to_string(), seq_str.as_bytes().to_vec());
        }
    }

    if has_any && !order.is_empty() {
        flush(&mut order, &mut seq_map, &mut wt_map, &mut rf, &mut msa_name, &mut msas)?;
    }
    Ok(msas)
}

pub fn parse_aligned_fasta(data: &str, default_name: &str) -> Result<Msa, String> {
    let mut names = Vec::new();
    let mut seqs: Vec<Vec<u8>> = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_seq: Vec<u8> = Vec::new();

    for raw in data.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix('>') {
            if let Some(nm) = cur_name.take() {
                names.push(nm);
                seqs.push(std::mem::take(&mut cur_seq));
            }
            let nm = rest.split_whitespace().next().unwrap_or("seq").to_string();
            cur_name = Some(nm);
        } else if cur_name.is_some() {
            for &b in line.as_bytes() {
                if !b.is_ascii_whitespace() {
                    cur_seq.push(b);
                }
            }
        }
    }
    if let Some(nm) = cur_name.take() {
        names.push(nm);
        seqs.push(cur_seq);
    }
    if seqs.is_empty() {
        return Err("empty FASTA alignment".to_string());
    }
    let alen = seqs[0].len();
    for (i, s) in seqs.iter().enumerate() {
        if s.len() != alen {
            return Err(format!(
                "aligned FASTA length mismatch at '{}': {} != {alen}",
                names[i],
                s.len()
            ));
        }
    }
    Ok(Msa {
        name: default_name.to_string(),
        names,
        seqs,
        rf: None,
        weights: None,
    })
}

pub fn parse_clustal(data: &str, default_name: &str) -> Result<Msa, String> {
    let mut order: Vec<String> = Vec::new();
    let mut seq_map: HashMap<String, Vec<u8>> = HashMap::new();
    let mut first = true;

    for raw in data.lines() {
        let line = raw.trim_end();
        if first {
            first = false;
            if line.starts_with("CLUSTAL")
                || line.starts_with("MUSCLE")
                || line.starts_with("PROBCONS")
            {
                continue;
            }
        }
        let t = line.trim();
        if t.is_empty()
            || line.starts_with(' ')
            || line.starts_with('*')
            || line.starts_with(':')
            || line.starts_with('.')
        {
            continue;
        }
        let mut parts = t.split_whitespace();
        let (Some(name), Some(chunk)) = (parts.next(), parts.next()) else {
            continue;
        };
        if let Some(buf) = seq_map.get_mut(name) {
            buf.extend_from_slice(chunk.as_bytes());
        } else {
            order.push(name.to_string());
            seq_map.insert(name.to_string(), chunk.as_bytes().to_vec());
        }
    }
    if order.is_empty() {
        return Err("empty Clustal alignment".to_string());
    }
    let mut names = Vec::with_capacity(order.len());
    let mut seqs = Vec::with_capacity(order.len());
    let mut alen = None;
    for nm in order {
        let s = seq_map.remove(&nm).unwrap_or_default();
        if let Some(el) = alen {
            if s.len() != el {
                return Err(format!("Clustal length mismatch at '{nm}': {} != {el}", s.len()));
            }
        } else {
            alen = Some(s.len());
        }
        names.push(nm);
        seqs.push(s);
    }
    Ok(Msa {
        name: default_name.to_string(),
        names,
        seqs,
        rf: None,
        weights: None,
    })
}
