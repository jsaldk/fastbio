/// Fast buffered FASTA reader and digital encoders for Amino (K=20) and DNA/RNA (K=4).
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

pub const AA_ORDER: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";
pub const DNA_ORDER: &[u8; 4] = b"ACGT";

const fn build_aa_lut() -> [u8; 256] {
    let mut t = [20u8; 256];
    let mut i = 0;
    while i < 20 {
        let c = AA_ORDER[i];
        t[c as usize] = i as u8;
        t[(c + 32) as usize] = i as u8;
        i += 1;
    }
    t
}

const fn build_dna_lut() -> [u8; 256] {
    let mut t = [4u8; 256];
    t[b'A' as usize] = 0;
    t[b'a' as usize] = 0;
    t[b'C' as usize] = 1;
    t[b'c' as usize] = 1;
    t[b'G' as usize] = 2;
    t[b'g' as usize] = 2;
    t[b'T' as usize] = 3;
    t[b't' as usize] = 3;
    t[b'U' as usize] = 3;
    t[b'u' as usize] = 3;
    t
}

const fn build_is_ws_lut() -> [bool; 256] {
    let mut t = [false; 256];
    t[b' ' as usize] = true;
    t[b'\t' as usize] = true;
    t[b'\n' as usize] = true;
    t[b'\r' as usize] = true;
    t[0x0c] = true;
    t
}

static AA_LUT: [u8; 256] = build_aa_lut();
static DNA_LUT: [u8; 256] = build_dna_lut();
static WS_LUT: [bool; 256] = build_is_ws_lut();

#[derive(Clone, Debug)]
pub struct FastaRecord {
    pub name: String,
    pub desc: String,
    pub seq: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct FlatSeqDb {
    pub names: Vec<String>,
    pub descs: Vec<String>,
    pub seqs_flat: Vec<u8>,
    pub offsets: Vec<u64>,
    pub tag: u64,
}

impl FlatSeqDb {
    pub fn len(&self) -> usize {
        self.names.len()
    }

    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    pub fn seq(&self, idx: usize) -> &[u8] {
        let s = self.offsets[idx] as usize;
        let e = self.offsets[idx + 1] as usize;
        &self.seqs_flat[s..e]
    }
}

/// Arena-backed flat sequence DB storing all names/descriptions in two flat byte
/// buffers instead of `2 * N` individual `String` heap allocations.
#[derive(Clone, Debug)]
pub struct CompactSeqDb {
    pub names_buf: Vec<u8>,
    pub names_off: Vec<u64>,
    pub descs_buf: Vec<u8>,
    pub descs_off: Vec<u64>,
    pub seqs_flat: Vec<u8>,
    pub offsets: Vec<u64>,
    pub tag: u64,
}

impl CompactSeqDb {
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn seq(&self, idx: usize) -> &[u8] {
        let s = self.offsets[idx] as usize;
        let e = self.offsets[idx + 1] as usize;
        &self.seqs_flat[s..e]
    }

    #[inline]
    pub fn name(&self, idx: usize) -> &str {
        let s = self.names_off[idx] as usize;
        let e = self.names_off[idx + 1] as usize;
        std::str::from_utf8(&self.names_buf[s..e]).expect("validated UTF-8 sequence name")
    }

    #[inline]
    pub fn desc(&self, idx: usize) -> &str {
        let s = self.descs_off[idx] as usize;
        let e = self.descs_off[idx + 1] as usize;
        std::str::from_utf8(&self.descs_buf[s..e]).expect("validated UTF-8 sequence description")
    }

    #[inline]
    pub fn name_bytes(&self, idx: usize) -> &[u8] {
        let s = self.names_off[idx] as usize;
        let e = self.names_off[idx + 1] as usize;
        &self.names_buf[s..e]
    }

    #[inline]
    pub fn desc_bytes(&self, idx: usize) -> &[u8] {
        let s = self.descs_off[idx] as usize;
        let e = self.descs_off[idx + 1] as usize;
        &self.descs_buf[s..e]
    }
}

#[inline]
pub fn encode_aa(b: u8) -> u8 {
    AA_LUT[b as usize]
}

#[inline]
pub fn encode_dna(b: u8) -> u8 {
    DNA_LUT[b as usize]
}

pub fn revcomp_dna_encoded(seq: &[u8]) -> Vec<u8> {
    const RC: [u8; 5] = [3, 2, 1, 0, 4];
    let mut out = Vec::with_capacity(seq.len());
    for &c in seq.iter().rev() {
        out.push(if (c as usize) < 5 { RC[c as usize] } else { 4 });
    }
    out
}

pub fn append_revcomp_dna_encoded(seq: &[u8], out: &mut Vec<u8>) {
    const RC: [u8; 5] = [3, 2, 1, 0, 4];
    out.reserve(seq.len());
    for &c in seq.iter().rev() {
        out.push(if (c as usize) < 5 { RC[c as usize] } else { 4 });
    }
}

pub fn decode_aa(c: u8) -> u8 {
    if (c as usize) < 20 { AA_ORDER[c as usize] } else { b'X' }
}

pub fn decode_dna(c: u8) -> u8 {
    if (c as usize) < 4 { DNA_ORDER[c as usize] } else { b'N' }
}

#[inline]
fn trim_ascii_bytes(mut s: &[u8]) -> &[u8] {
    while let Some(&b) = s.first() {
        if WS_LUT[b as usize] { s = &s[1..]; } else { break; }
    }
    while let Some(&b) = s.last() {
        if WS_LUT[b as usize] { s = &s[..s.len() - 1]; } else { break; }
    }
    s
}

#[inline]
fn split_header_bytes(line: &[u8]) -> (&[u8], &[u8]) {
    let mut s = line;
    while let Some(&b'>') = s.first() {
        s = &s[1..];
    }
    s = trim_ascii_bytes(s);
    if let Some(pos) = s.iter().position(|&b| WS_LUT[b as usize]) {
        (&s[..pos], trim_ascii_bytes(&s[pos..]))
    } else {
        (s, b"")
    }
}

pub fn read_fasta<P: AsRef<Path>>(path: P) -> io::Result<Vec<FastaRecord>> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(1 << 18, file);
    let mut records = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_desc = String::new();
    let mut cur_seq: Vec<u8> = Vec::new();
    let mut line_buf = Vec::with_capacity(1024);

    loop {
        line_buf.clear();
        let nread = reader.read_until(b'\n', &mut line_buf)?;
        if nread == 0 {
            break;
        }
        let trimmed = trim_ascii_bytes(&line_buf);
        if trimmed.is_empty() {
            continue;
        }
        if trimmed[0] == b'>' {
            if let Some(name) = cur_name.take() {
                records.push(FastaRecord {
                    name,
                    desc: std::mem::take(&mut cur_desc),
                    seq: std::mem::take(&mut cur_seq),
                });
            }
            let (nb, db) = split_header_bytes(trimmed);
            let name_s = std::str::from_utf8(nb).map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid UTF-8 in FASTA sequence name: {e}"),
                )
            })?;
            let desc_s = std::str::from_utf8(db).map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid UTF-8 in FASTA sequence description: {e}"),
                )
            })?;
            cur_name = Some(name_s.to_string());
            cur_desc = desc_s.to_string();
        } else {
            cur_seq.reserve(trimmed.len());
            for &b in trimmed {
                if !WS_LUT[b as usize] {
                    cur_seq.push(b.to_ascii_uppercase());
                }
            }
        }
    }
    if let Some(name) = cur_name {
        records.push(FastaRecord {
            name,
            desc: cur_desc,
            seq: cur_seq,
        });
    }
    Ok(records)
}

fn parse_fasta_buf_chunk(
    buf: &[u8],
    lut: &[u8; 256],
    names_buf: &mut Vec<u8>,
    names_off: &mut Vec<u64>,
    descs_buf: &mut Vec<u8>,
    descs_off: &mut Vec<u64>,
    seqs_flat: &mut Vec<u8>,
    offsets: &mut Vec<u64>,
    in_rec: &mut bool,
) -> io::Result<()> {
    let mut pos = 0usize;
    let n = buf.len();
    while pos < n {
        let nl = buf[pos..].iter().position(|&b| b == b'\n');
        let line_end = match nl {
            Some(p) => pos + p,
            None => n,
        };
        let mut end = line_end;
        if end > pos && buf[end - 1] == b'\r' {
            end -= 1;
        }
        let mut start = pos;
        while start < end && WS_LUT[buf[start] as usize] {
            start += 1;
        }
        if start < end {
            let line = &buf[start..end];
            if line[0] == b'>' {
                if *in_rec {
                    offsets.push(seqs_flat.len() as u64);
                }
                let (nb, db) = split_header_bytes(line);
                if std::str::from_utf8(nb).is_err() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "invalid UTF-8 in FASTA sequence name",
                    ));
                }
                if std::str::from_utf8(db).is_err() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "invalid UTF-8 in FASTA sequence description",
                    ));
                }
                names_buf.extend_from_slice(nb);
                names_off.push(names_buf.len() as u64);
                descs_buf.extend_from_slice(db);
                descs_off.push(descs_buf.len() as u64);
                *in_rec = true;
            } else if *in_rec {
                seqs_flat.reserve(line.len());
                for &b in line {
                    if !WS_LUT[b as usize] {
                        seqs_flat.push(lut[b as usize]);
                    }
                }
            }
        }
        pos = if nl.is_some() { line_end + 1 } else { n };
    }
    Ok(())
}

#[cfg(unix)]
fn pread_exact_into(file: &File, mut offset: u64, mut dst: &mut [u8]) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    while !dst.is_empty() {
        match file.read_at(dst, offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "unexpected EOF while reading FASTA chunk",
                ));
            }
            Ok(k) => {
                offset += k as u64;
                dst = &mut dst[k..];
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(unix)]
fn find_next_record_start(file: &File, fsize: u64, start: u64) -> io::Result<u64> {
    use std::os::unix::fs::FileExt;
    if start >= fsize {
        return Ok(fsize);
    }
    let mut cursor = start;
    let mut buf = [0u8; 65_536];
    let mut prev_nl = false;
    while cursor < fsize {
        let want = ((fsize - cursor) as usize).min(buf.len());
        let n = loop {
            match file.read_at(&mut buf[..want], cursor) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "unexpected EOF while scanning FASTA record boundary",
                    ));
                }
                Ok(k) => break k,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        };
        for i in 0..n {
            let b = buf[i];
            if prev_nl && b == b'>' {
                return Ok(cursor + i as u64);
            }
            prev_nl = b == b'\n';
        }
        cursor += n as u64;
    }
    Ok(fsize)
}

#[cfg(unix)]
fn read_fasta_compact_parallel(
    file: &File,
    fsize: u64,
    lut: &[u8; 256],
    threads: usize,
    compute_tag: bool,
) -> io::Result<CompactSeqDb> {
    let nt = threads.clamp(2, 16);
    let mut bounds = Vec::with_capacity(nt + 1);
    bounds.push(0u64);
    for ci in 1..nt {
        let target = (fsize * ci as u64) / nt as u64;
        let last = *bounds.last().unwrap();
        if target <= last {
            continue;
        }
        let b = find_next_record_start(file, fsize, target)?;
        if b > last && b < fsize {
            bounds.push(b);
        }
    }
    bounds.push(fsize);
    let n_chunks = bounds.len() - 1;
    let mut parts: Vec<io::Result<CompactSeqDb>> = (0..n_chunks)
        .map(|_| {
            Ok(CompactSeqDb {
                names_buf: Vec::new(),
                names_off: Vec::new(),
                descs_buf: Vec::new(),
                descs_off: Vec::new(),
                seqs_flat: Vec::new(),
                offsets: Vec::new(),
                tag: 1,
            })
        })
        .collect();

    std::thread::scope(|sc| {
        for (ci, slot) in parts.iter_mut().enumerate() {
            let cstart = bounds[ci];
            let cend = bounds[ci + 1];
            sc.spawn(move || {
                let clen = (cend - cstart) as usize;
                let mut names_buf = Vec::with_capacity((clen / 16).min(8 << 20));
                let mut names_off = Vec::with_capacity((clen / 300).max(16));
                let mut descs_buf = Vec::with_capacity((clen / 8).min(16 << 20));
                let mut descs_off = Vec::with_capacity((clen / 300).max(16));
                let mut seqs_flat = Vec::with_capacity(clen.saturating_mul(3) / 4);
                let mut offsets = Vec::with_capacity((clen / 300).max(16));
                names_off.push(0u64);
                descs_off.push(0u64);
                offsets.push(0u64);
                let mut in_rec = false;

                let mut io_buf = vec![0u8; 256 * 1024];
                let mut carry = Vec::new();
                let mut off = cstart;
                while off < cend {
                    let want = ((cend - off) as usize).min(io_buf.len());
                    if let Err(e) = pread_exact_into(file, off, &mut io_buf[..want]) {
                        *slot = Err(e);
                        return;
                    }
                    off += want as u64;
                    let chunk = &io_buf[..want];
                    if carry.is_empty() {
                        if off < cend {
                            if let Some(last_nl) = chunk.iter().rposition(|&b| b == b'\n') {
                                if let Err(e) = parse_fasta_buf_chunk(
                                    &chunk[..=last_nl], lut,
                                    &mut names_buf, &mut names_off,
                                    &mut descs_buf, &mut descs_off,
                                    &mut seqs_flat, &mut offsets, &mut in_rec,
                                ) {
                                    *slot = Err(e);
                                    return;
                                }
                                carry.extend_from_slice(&chunk[last_nl + 1..]);
                            } else {
                                carry.extend_from_slice(chunk);
                            }
                        } else if let Err(e) = parse_fasta_buf_chunk(
                            chunk, lut,
                            &mut names_buf, &mut names_off,
                            &mut descs_buf, &mut descs_off,
                            &mut seqs_flat, &mut offsets, &mut in_rec,
                        ) {
                            *slot = Err(e);
                            return;
                        }
                    } else if let Some(first_nl) = chunk.iter().position(|&b| b == b'\n') {
                        carry.extend_from_slice(&chunk[..=first_nl]);
                        if let Err(e) = parse_fasta_buf_chunk(
                            &carry, lut,
                            &mut names_buf, &mut names_off,
                            &mut descs_buf, &mut descs_off,
                            &mut seqs_flat, &mut offsets, &mut in_rec,
                        ) {
                            *slot = Err(e);
                            return;
                        }
                        carry.clear();
                        let rest = &chunk[first_nl + 1..];
                        if off < cend {
                            if let Some(last_nl) = rest.iter().rposition(|&b| b == b'\n') {
                                if let Err(e) = parse_fasta_buf_chunk(
                                    &rest[..=last_nl], lut,
                                    &mut names_buf, &mut names_off,
                                    &mut descs_buf, &mut descs_off,
                                    &mut seqs_flat, &mut offsets, &mut in_rec,
                                ) {
                                    *slot = Err(e);
                                    return;
                                }
                                carry.extend_from_slice(&rest[last_nl + 1..]);
                            } else {
                                carry.extend_from_slice(rest);
                            }
                        } else if !rest.is_empty() {
                            if let Err(e) = parse_fasta_buf_chunk(
                                rest, lut,
                                &mut names_buf, &mut names_off,
                                &mut descs_buf, &mut descs_off,
                                &mut seqs_flat, &mut offsets, &mut in_rec,
                            ) {
                                *slot = Err(e);
                                return;
                            }
                        }
                    } else {
                        carry.extend_from_slice(chunk);
                    }
                }
                if !carry.is_empty() {
                    if let Err(e) = parse_fasta_buf_chunk(
                        &carry, lut,
                        &mut names_buf, &mut names_off,
                        &mut descs_buf, &mut descs_off,
                        &mut seqs_flat, &mut offsets, &mut in_rec,
                    ) {
                        *slot = Err(e);
                        return;
                    }
                }
                if in_rec {
                    offsets.push(seqs_flat.len() as u64);
                }
                *slot = Ok(CompactSeqDb {
                    names_buf,
                    names_off,
                    descs_buf,
                    descs_off,
                    seqs_flat,
                    offsets,
                    tag: 1,
                });
            });
        }
    });

    let mut ok_parts = Vec::with_capacity(parts.len());
    for p in parts {
        ok_parts.push(p?);
    }
    let tot_n: usize = ok_parts.iter().map(|p| p.len()).sum();
    let tot_nb: usize = ok_parts.iter().map(|p| p.names_buf.len()).sum();
    let tot_db: usize = ok_parts.iter().map(|p| p.descs_buf.len()).sum();
    let tot_sq: usize = ok_parts.iter().map(|p| p.seqs_flat.len()).sum();

    let mut names_buf = Vec::with_capacity(tot_nb);
    let mut names_off = Vec::with_capacity(tot_n + 1);
    let mut descs_buf = Vec::with_capacity(tot_db);
    let mut descs_off = Vec::with_capacity(tot_n + 1);
    let mut seqs_flat = Vec::with_capacity(tot_sq);
    let mut offsets = Vec::with_capacity(tot_n + 1);
    names_off.push(0u64);
    descs_off.push(0u64);
    offsets.push(0u64);

    for p in ok_parts {
        let nb_base = names_buf.len() as u64;
        let db_base = descs_buf.len() as u64;
        let sq_base = seqs_flat.len() as u64;
        names_buf.extend_from_slice(&p.names_buf);
        descs_buf.extend_from_slice(&p.descs_buf);
        seqs_flat.extend_from_slice(&p.seqs_flat);
        for &o in p.names_off.iter().skip(1) { names_off.push(nb_base + o); }
        for &o in p.descs_off.iter().skip(1) { descs_off.push(db_base + o); }
        for &o in p.offsets.iter().skip(1) { offsets.push(sq_base + o); }
    }

    let tag = if compute_tag {
        let mut hash: u64 = 0xcbf29ce484222325u64;
        for &e in &seqs_flat {
            hash ^= e as u64;
            hash = hash.wrapping_mul(0x100000001b3u64);
        }
        hash | 1
    } else {
        1
    };

    Ok(CompactSeqDb {
        names_buf,
        names_off,
        descs_buf,
        descs_off,
        seqs_flat,
        offsets,
        tag,
    })
}

fn read_fasta_compact_inner<P: AsRef<Path>>(
    path: P,
    lut: &[u8; 256],
    compute_tag: bool,
    threads: usize,
) -> io::Result<CompactSeqDb> {
    let file = File::open(path)?;
    let meta = file.metadata().ok();
    let is_reg = meta.as_ref().map(|m| m.is_file()).unwrap_or(false);
    let fsize = meta.as_ref().map(|m| m.len()).unwrap_or(0);

    #[cfg(unix)]
    if is_reg && threads > 1 && fsize >= 1_048_576 {
        return read_fasta_compact_parallel(&file, fsize, lut, threads, compute_tag);
    }

    let fsize_u = fsize as usize;
    let mut reader = BufReader::with_capacity(1 << 18, file);

    let mut names_buf = Vec::with_capacity((fsize_u / 16).min(16 << 20));
    let mut names_off = Vec::with_capacity((fsize_u / 300).max(16));
    let mut descs_buf = Vec::with_capacity((fsize_u / 8).min(32 << 20));
    let mut descs_off = Vec::with_capacity((fsize_u / 300).max(16));
    let mut seqs_flat = Vec::with_capacity(fsize_u.saturating_mul(3) / 4);
    let mut offsets = Vec::with_capacity((fsize_u / 300).max(16));
    names_off.push(0u64);
    descs_off.push(0u64);
    offsets.push(0u64);

    let mut in_rec = false;
    let mut carry = Vec::new();
    loop {
        let buf = reader.fill_buf()?;
        let n = buf.len();
        if n == 0 {
            break;
        }
        if carry.is_empty() {
            if let Some(last_nl) = buf.iter().rposition(|&b| b == b'\n') {
                parse_fasta_buf_chunk(
                    &buf[..=last_nl], lut,
                    &mut names_buf, &mut names_off,
                    &mut descs_buf, &mut descs_off,
                    &mut seqs_flat, &mut offsets, &mut in_rec,
                )?;
                carry.extend_from_slice(&buf[last_nl + 1..]);
            } else {
                carry.extend_from_slice(buf);
            }
        } else if let Some(first_nl) = buf.iter().position(|&b| b == b'\n') {
            carry.extend_from_slice(&buf[..=first_nl]);
            parse_fasta_buf_chunk(
                &carry, lut,
                &mut names_buf, &mut names_off,
                &mut descs_buf, &mut descs_off,
                &mut seqs_flat, &mut offsets, &mut in_rec,
            )?;
            carry.clear();
            let rest = &buf[first_nl + 1..];
            if let Some(last_nl) = rest.iter().rposition(|&b| b == b'\n') {
                parse_fasta_buf_chunk(
                    &rest[..=last_nl], lut,
                    &mut names_buf, &mut names_off,
                    &mut descs_buf, &mut descs_off,
                    &mut seqs_flat, &mut offsets, &mut in_rec,
                )?;
                carry.extend_from_slice(&rest[last_nl + 1..]);
            } else {
                carry.extend_from_slice(rest);
            }
        } else {
            carry.extend_from_slice(buf);
        }
        reader.consume(n);
    }
    if !carry.is_empty() {
        parse_fasta_buf_chunk(
            &carry, lut,
            &mut names_buf, &mut names_off,
            &mut descs_buf, &mut descs_off,
            &mut seqs_flat, &mut offsets, &mut in_rec,
        )?;
    }
    if in_rec {
        offsets.push(seqs_flat.len() as u64);
    }

    let tag = if compute_tag {
        let mut hash: u64 = 0xcbf29ce484222325u64;
        for &e in &seqs_flat {
            hash ^= e as u64;
            hash = hash.wrapping_mul(0x100000001b3u64);
        }
        hash | 1
    } else {
        1
    };

    Ok(CompactSeqDb {
        names_buf,
        names_off,
        descs_buf,
        descs_off,
        seqs_flat,
        offsets,
        tag,
    })
}

pub fn read_fasta_compact_aa<P: AsRef<Path>>(path: P, compute_tag: bool, threads: usize) -> io::Result<CompactSeqDb> {
    read_fasta_compact_inner(path, &AA_LUT, compute_tag, threads)
}

pub fn read_fasta_compact_dna<P: AsRef<Path>>(path: P, compute_tag: bool, threads: usize) -> io::Result<CompactSeqDb> {
    read_fasta_compact_inner(path, &DNA_LUT, compute_tag, threads)
}

fn compact_to_flat(c: CompactSeqDb) -> FlatSeqDb {
    let n = c.len();
    let mut names = Vec::with_capacity(n);
    let mut descs = Vec::with_capacity(n);
    for i in 0..n {
        names.push(c.name(i).to_string());
        descs.push(c.desc(i).to_string());
    }
    FlatSeqDb {
        names,
        descs,
        seqs_flat: c.seqs_flat,
        offsets: c.offsets,
        tag: c.tag,
    }
}

pub fn read_fasta_flat_aa<P: AsRef<Path>>(path: P) -> io::Result<FlatSeqDb> {
    Ok(compact_to_flat(read_fasta_compact_aa(path, true, 1)?))
}

pub fn read_fasta_flat_dna<P: AsRef<Path>>(path: P) -> io::Result<FlatSeqDb> {
    Ok(compact_to_flat(read_fasta_compact_dna(path, true, 1)?))
}
