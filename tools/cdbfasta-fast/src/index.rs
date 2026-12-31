use crate::cdb::{
    cdb_hash, cdb_hash_lower, fill_hash_bucket, read_exact_at, write_cidx_parallel, CdbKeyItem,
    CDBX_MAGIC, CDB_HEADER_BYTES, IDX_FLAG_DEFAULT, IDX_FLAG_FULL_AND_SHORTCUT, IDX_FLAG_MULTIKEY,
    IDX_FLAG_SHORTCUT_ONLY, KEY_FLAG_FROM_EXTRA, KEY_FLAG_LOWER_FROM_SRC,
};
use crate::cli::{DeviceMode, FastaArgs, KeyMode};
use crate::gpu::CudaBackend;
use crate::mmap::MmapFile;
use crate::simd::{find_byte, scan_fasta_starts, scan_fasta_starts_into, scan_newlines, SimdMode};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};

const GPU_CHUNK_BYTES: usize = 128 * 1024 * 1024;

#[inline]
fn is_default_stop(b: u8) -> bool {
    b <= 32 && b != 31
}

#[inline]
fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0b | 0x0c)
}

#[inline]
fn has_ascii_upper(bytes: &[u8]) -> bool {
    bytes.iter().any(|b| b.is_ascii_uppercase())
}

#[inline]
fn record_length(buf: &[u8], start: u64, end: u64) -> u32 {
    let mut len = end - start;
    if len > 0 && buf[(end - 1) as usize] == b'\n' {
        len -= 1;
    }
    len as u32
}

fn load_stopwords(path: Option<&str>) -> Result<HashSet<Vec<u8>>, String> {
    let mut set = HashSet::new();
    let Some(p) = path else {
        return Ok(set);
    };
    let text = fs::read(p).map_err(|e| format!("failed to read stopwords file '{p}': {e}"))?;
    for tok in text.split(|&b| is_ws(b)) {
        if !tok.is_empty() {
            set.insert(tok.to_vec());
        }
    }
    Ok(set)
}

fn make_strip_lut(strip_chars: &[u8]) -> [bool; 256] {
    let mut lut = [false; 256];
    for &b in strip_chars {
        lut[b as usize] = true;
    }
    lut
}

fn trim_strip<'a>(mut s: &'a [u8], lut: &[bool; 256]) -> &'a [u8] {
    while let Some(&first) = s.first() {
        if lut[first as usize] {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = s.last() {
        if lut[last as usize] {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

#[inline]
fn field_selected(field_1based: usize, ranges: &[(usize, Option<usize>)]) -> bool {
    for &(start, end) in ranges {
        if field_1based >= start && end.is_none_or(|e| field_1based <= e) {
            return true;
        }
    }
    false
}

#[inline]
fn push_src_key(
    buf: &[u8],
    kstart: u64,
    klen: u32,
    db_offset: u64,
    rec_len: u32,
    case_insensitive: bool,
    out: &mut Vec<CdbKeyItem>,
) {
    let slice = &buf[kstart as usize..(kstart as usize) + (klen as usize)];
    let h = cdb_hash(slice);
    out.push(CdbKeyItem {
        key_off: kstart,
        key_len: klen,
        hash: h,
        db_offset,
        rec_len,
        flags: 0,
    });
    if case_insensitive && has_ascii_upper(slice) {
        let lh = cdb_hash_lower(slice);
        out.push(CdbKeyItem {
            key_off: kstart,
            key_len: klen,
            hash: lh,
            db_offset,
            rec_len,
            flags: KEY_FLAG_LOWER_FROM_SRC,
        });
    }
}

#[inline]
fn push_extra_key(
    key: &[u8],
    db_offset: u64,
    rec_len: u32,
    case_insensitive: bool,
    extra_keys: &mut Vec<u8>,
    out: &mut Vec<CdbKeyItem>,
) {
    let off = extra_keys.len() as u64;
    extra_keys.extend_from_slice(key);
    let h = cdb_hash(key);
    out.push(CdbKeyItem {
        key_off: off,
        key_len: key.len() as u32,
        hash: h,
        db_offset,
        rec_len,
        flags: KEY_FLAG_FROM_EXTRA,
    });
    if case_insensitive && has_ascii_upper(key) {
        let loff = extra_keys.len() as u64;
        for &b in key {
            extra_keys.push(if b.is_ascii_uppercase() { b + 32 } else { b });
        }
        let lh = cdb_hash(&extra_keys[loff as usize..]);
        out.push(CdbKeyItem {
            key_off: loff,
            key_len: key.len() as u32,
            hash: lh,
            db_offset,
            rec_len,
            flags: KEY_FLAG_FROM_EXTRA,
        });
    }
}

fn extract_shortcut_span(tok: &[u8]) -> usize {
    if tok.is_empty() || tok[0] == b'|' {
        return tok.len();
    }
    let mut first_pipe = None;
    for (i, &b) in tok.iter().enumerate() {
        if b == b'|' {
            match first_pipe {
                None => first_pipe = Some(i),
                Some(p1) => {
                    if p1 > 0 && i > p1 + 1 {
                        return i;
                    }
                    return tok.len();
                }
            }
        }
    }
    tok.len()
}

#[allow(clippy::too_many_arguments)]
fn emit_ncbi_entry_keys(
    buf: &[u8],
    tok_start: u64,
    tok: &[u8],
    mode: &KeyMode,
    db_offset: u64,
    rec_len: u32,
    case_insensitive: bool,
    extra_keys: &mut Vec<u8>,
    out: &mut Vec<CdbKeyItem>,
) {
    if tok.is_empty() {
        return;
    }
    push_src_key(
        buf,
        tok_start,
        tok.len() as u32,
        db_offset,
        rec_len,
        case_insensitive,
        out,
    );
    if !tok.contains(&b'|') {
        return;
    }

    let emit_pair = matches!(mode, KeyMode::FullAndShortcut | KeyMode::FullAndAcc);
    let emit_acc = matches!(mode, KeyMode::AccOnly | KeyMode::FullAndAcc);

    if tok[0] == b'|' {
        if emit_acc {
            let mut parts: Vec<(usize, usize)> = Vec::new();
            let mut s = 0usize;
            for (i, &b) in tok.iter().enumerate() {
                if b == b'|' {
                    if i > s {
                        parts.push((s, i));
                    }
                    s = i + 1;
                }
            }
            if s < tok.len() {
                parts.push((s, tok.len()));
            }
            if parts.len() >= 2 {
                let (a0, a1) = parts[1];
                push_src_key(
                    buf,
                    tok_start + a0 as u64,
                    (a1 - a0) as u32,
                    db_offset,
                    rec_len,
                    case_insensitive,
                    out,
                );
            }
        }
        return;
    }

    let mut parts: Vec<(usize, usize)> = Vec::new();
    let mut s = 0usize;
    for (i, &b) in tok.iter().enumerate() {
        if b == b'|' {
            parts.push((s, i));
            s = i + 1;
        }
    }
    if s < tok.len() {
        parts.push((s, tok.len()));
    }
    if parts.len() < 2 {
        return;
    }
    if parts.len() == 2 {
        if emit_acc {
            let (a0, a1) = parts[1];
            if a1 > a0 {
                push_src_key(
                    buf,
                    tok_start + a0 as u64,
                    (a1 - a0) as u32,
                    db_offset,
                    rec_len,
                    case_insensitive,
                    out,
                );
            }
        }
        return;
    }

    let mut idx = 0usize;
    while idx + 1 < parts.len() {
        let (d0, d1) = parts[idx];
        let (a0, a1) = parts[idx + 1];
        if emit_pair && d1 > d0 && a1 > a0 {
            if a0 == d1 + 1 {
                push_src_key(
                    buf,
                    tok_start + d0 as u64,
                    (a1 - d0) as u32,
                    db_offset,
                    rec_len,
                    case_insensitive,
                    out,
                );
            } else {
                let mut pair = Vec::with_capacity((d1 - d0) + 1 + (a1 - a0));
                pair.extend_from_slice(&tok[d0..d1]);
                pair.push(b'|');
                pair.extend_from_slice(&tok[a0..a1]);
                push_extra_key(&pair, db_offset, rec_len, case_insensitive, extra_keys, out);
            }
        }
        if emit_acc && a1 > a0 {
            push_src_key(
                buf,
                tok_start + a0 as u64,
                (a1 - a0) as u32,
                db_offset,
                rec_len,
                case_insensitive,
                out,
            );
        }
        idx += 2;
    }
    if idx < parts.len() {
        let (r0, r1) = parts[idx];
        if r1 > r0 {
            push_src_key(
                buf,
                tok_start + r0 as u64,
                (r1 - r0) as u32,
                db_offset,
                rec_len,
                case_insensitive,
                out,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_keys_for_record(
    buf: &[u8],
    rec_start: u64,
    rec_len: u32,
    delim_len: usize,
    key_mode: &KeyMode,
    case_insensitive: bool,
    strip_lut: &[bool; 256],
    stopwords: &HashSet<Vec<u8>>,
    simd: SimdMode,
    extra_keys: &mut Vec<u8>,
    out: &mut Vec<CdbKeyItem>,
) {
    let def_start = (rec_start as usize) + delim_len;
    let rec_end = (rec_start as usize) + (rec_len as usize);
    if def_start >= rec_end {
        return;
    }
    let slice = &buf[def_start..rec_end];

    if matches!(key_mode, KeyMode::Default | KeyMode::ShortcutOnly) {
        let mut end = 0usize;
        while end < slice.len() && !is_default_stop(slice[end]) {
            end += 1;
        }
        if end > 0 {
            let klen = if matches!(key_mode, KeyMode::ShortcutOnly) {
                extract_shortcut_span(&slice[..end])
            } else {
                end
            };
            push_src_key(
                buf,
                def_start as u64,
                klen as u32,
                rec_start,
                rec_len,
                case_insensitive,
                out,
            );
        }
        return;
    }

    let nl = find_byte(slice, b'\n', simd).unwrap_or(slice.len());
    let mut defline = &slice[..nl];
    if defline.last() == Some(&b'\r') {
        defline = &defline[..defline.len() - 1];
    }

    match key_mode {
        KeyMode::Default | KeyMode::ShortcutOnly => unreachable!(),
        KeyMode::FullAndShortcut | KeyMode::AccOnly | KeyMode::FullAndAcc => {
            let mut pos = 0usize;
            while pos < defline.len() {
                // Find next nrdb separator: 0x01 or "^|^"
                let mut sep_pos = defline.len();
                let mut sep_len = 0usize;
                let mut j = pos;
                while j < defline.len() {
                    if defline[j] == 0x01 {
                        sep_pos = j;
                        sep_len = 1;
                        break;
                    }
                    if j + 3 <= defline.len() && &defline[j..j + 3] == b"^|^" {
                        sep_pos = j;
                        sep_len = 3;
                        break;
                    }
                    j += 1;
                }
                let sub = &defline[pos..sep_pos];
                let mut tstart = 0usize;
                while tstart < sub.len() && is_ws(sub[tstart]) {
                    tstart += 1;
                }
                let mut tend = tstart;
                while tend < sub.len() && !is_default_stop(sub[tend]) {
                    tend += 1;
                }
                if tend > tstart {
                    emit_ncbi_entry_keys(
                        buf,
                        (def_start + pos + tstart) as u64,
                        &sub[tstart..tend],
                        key_mode,
                        rec_start,
                        rec_len,
                        case_insensitive,
                        extra_keys,
                        out,
                    );
                }
                if sep_len == 0 {
                    break;
                }
                pos = sep_pos + sep_len;
            }
        }
        KeyMode::Multi | KeyMode::NumKeys(_) | KeyMode::Fields(_) => {
            let mut field_idx = 0usize;
            let mut p = 0usize;
            let mut prev_tok: Option<&[u8]> = None;
            while p < defline.len() {
                while p < defline.len() && is_ws(defline[p]) {
                    p += 1;
                }
                if p >= defline.len() {
                    break;
                }
                let t0 = p;
                while p < defline.len() && !is_ws(defline[p]) {
                    p += 1;
                }
                field_idx += 1;
                let keep = match key_mode {
                    KeyMode::Multi => true,
                    KeyMode::NumKeys(k) => field_idx <= *k,
                    KeyMode::Fields(ranges) => field_selected(field_idx, ranges),
                    _ => false,
                };
                if !keep {
                    if let KeyMode::NumKeys(k) = key_mode {
                        if field_idx > *k {
                            break;
                        }
                    }
                    continue;
                }
                let raw = &defline[t0..p];
                let trimmed = trim_strip(raw, strip_lut);
                if trimmed.is_empty() {
                    continue;
                }
                if !stopwords.is_empty() && stopwords.contains(trimmed) {
                    continue;
                }
                if prev_tok == Some(trimmed) {
                    continue;
                }
                prev_tok = Some(trimmed);
                let trim_lead = trimmed.as_ptr() as usize - raw.as_ptr() as usize;
                push_src_key(
                    buf,
                    (def_start + t0 + trim_lead) as u64,
                    trimmed.len() as u32,
                    rec_start,
                    rec_len,
                    case_insensitive,
                    out,
                );
            }
        }
    }
}

fn scan_fasta_starts_parallel(
    buf: &[u8],
    delim: &[u8],
    threads: usize,
    simd: SimdMode,
) -> Vec<u64> {
    if buf.is_empty() {
        return Vec::new();
    }
    let nt = threads.clamp(1, 32);
    if delim.len() == 1 {
        let d = delim[0];
        if nt <= 1 || buf.len() < 262_144 {
            return scan_fasta_starts(buf, d, true, 0, simd);
        }
        let chunk = buf.len().div_ceil(nt);
        let parts: Vec<Vec<u64>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(nt);
            for t in 0..nt {
                let start = t * chunk;
                if start >= buf.len() {
                    break;
                }
                let end = (start + chunk).min(buf.len());
                let (slice, check_zero, base_off) = if t == 0 {
                    (&buf[0..end], true, 0u64)
                } else {
                    (&buf[start - 1..end], false, (start - 1) as u64)
                };
                handles.push(s.spawn(move || {
                    scan_fasta_starts(slice, d, check_zero, base_off, simd)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let total: usize = parts.iter().map(|v| v.len()).sum();
        let mut all = Vec::with_capacity(total);
        for p in parts {
            all.extend_from_slice(&p);
        }
        return all;
    }

    // Multi-byte custom delimiter `-r <str>`
    let first = delim[0];
    let candidates = scan_fasta_starts_parallel(buf, &[first], threads, simd);
    let mut out = Vec::with_capacity(candidates.len());
    for off in candidates {
        let o = off as usize;
        if o + delim.len() <= buf.len() && &buf[o..o + delim.len()] == delim {
            out.push(off);
        }
    }
    out
}

fn scan_fastq_records_cpu(
    buf: &[u8],
    threads: usize,
    simd: SimdMode,
) -> Vec<(u64, u32)> {
    if buf.is_empty() {
        return Vec::new();
    }
    let nt = threads.clamp(1, 32);
    let nl_offs: Vec<u64> = if nt <= 1 || buf.len() < 262_144 {
        scan_newlines(buf, 0, simd)
    } else {
        let chunk = buf.len().div_ceil(nt);
        let parts: Vec<Vec<u64>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(nt);
            for t in 0..nt {
                let start = t * chunk;
                if start >= buf.len() {
                    break;
                }
                let end = (start + chunk).min(buf.len());
                let slice = &buf[start..end];
                handles.push(s.spawn(move || scan_newlines(slice, start as u64, simd)));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let total: usize = parts.iter().map(|v| v.len()).sum();
        let mut all = Vec::with_capacity(total);
        for p in parts {
            all.extend_from_slice(&p);
        }
        all
    };

    let num_lines = nl_offs.len() + if *buf.last().unwrap() != b'\n' { 1 } else { 0 };
    if num_lines >= 4 && num_lines.is_multiple_of(4) {
        let nrec = num_lines / 4;
        // Verify strict 4-line FASTQ framing in parallel
        let valid = if nt <= 1 || nrec < 4096 {
            check_4line_fastq(buf, &nl_offs, 0..nrec)
        } else {
            let per = nrec.div_ceil(nt);
            std::thread::scope(|s| {
                let mut hs = Vec::new();
                for t in 0..nt {
                    let a = t * per;
                    if a >= nrec {
                        break;
                    }
                    let b = (a + per).min(nrec);
                    let nl_ref = &nl_offs;
                    hs.push(s.spawn(move || check_4line_fastq(buf, nl_ref, a..b)));
                }
                hs.into_iter().all(|h| h.join().unwrap())
            })
        };
        if valid {
            let mut recs = Vec::with_capacity(nrec);
            for r in 0..nrec {
                let start = if r == 0 { 0 } else { nl_offs[r * 4 - 1] + 1 };
                let end = if r * 4 + 3 < nl_offs.len() {
                    nl_offs[r * 4 + 3]
                } else {
                    buf.len() as u64
                };
                recs.push((start, (end - start) as u32));
            }
            return recs;
        }
    }

    // Fallback: sequential multi-line FASTQ parser (records with >= 4 lines)
    let mut recs = Vec::new();
    let mut line_starts = Vec::with_capacity(num_lines);
    line_starts.push(0u64);
    for &nl in &nl_offs {
        if (nl as usize) + 1 < buf.len() {
            line_starts.push(nl + 1);
        }
    }
    let mut li = 0usize;
    while li < line_starts.len() {
        let off = line_starts[li] as usize;
        if buf[off] != b'@' {
            li += 1;
            continue;
        }
        let rec_start = off as u64;
        let mut next = li + 4;
        while next < line_starts.len() {
            if buf[line_starts[next] as usize] == b'@' {
                break;
            }
            next += 1;
        }
        let rec_end = if next < line_starts.len() {
            line_starts[next]
        } else {
            buf.len() as u64
        };
        recs.push((rec_start, record_length(buf, rec_start, rec_end)));
        li = next;
    }
    recs
}

fn check_4line_fastq(buf: &[u8], nl_offs: &[u64], range: std::ops::Range<usize>) -> bool {
    for r in range {
        let rec_start = if r == 0 { 0 } else { (nl_offs[r * 4 - 1] + 1) as usize };
        let plus_start = (nl_offs[r * 4 + 1] + 1) as usize;
        if rec_start >= buf.len() || plus_start >= buf.len() {
            return false;
        }
        if buf[rec_start] != b'@' || buf[plus_start] != b'+' {
            return false;
        }
    }
    true
}

fn build_keys_cpu(
    buf: &[u8],
    records: &[(u64, u32)],
    delim_len: usize,
    args: &FastaArgs,
    strip_lut: &[bool; 256],
    stopwords: &HashSet<Vec<u8>>,
) -> (Vec<CdbKeyItem>, Vec<u8>) {
    let nrec = records.len();
    let nt = args.threads.clamp(1, 32);
    if nt <= 1 || nrec < 4096 {
        let mut extra = Vec::new();
        let mut items = Vec::with_capacity(nrec * if args.case_insensitive { 2 } else { 1 });
        for &(off, len) in records {
            extract_keys_for_record(
                buf,
                off,
                len,
                delim_len,
                &args.key_mode,
                args.case_insensitive,
                strip_lut,
                stopwords,
                args.simd,
                &mut extra,
                &mut items,
            );
        }
        return (items, extra);
    }

    let chunk = nrec.div_ceil(nt);
    let parts: Vec<(Vec<CdbKeyItem>, Vec<u8>)> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(nt);
        for t in 0..nt {
            let a = t * chunk;
            if a >= nrec {
                break;
            }
            let b = (a + chunk).min(nrec);
            let sub = &records[a..b];
            let km = &args.key_mode;
            let ci = args.case_insensitive;
            let simd = args.simd;
            handles.push(s.spawn(move || {
                let mut extra = Vec::new();
                let mut items = Vec::with_capacity(sub.len() * if ci { 2 } else { 1 });
                for &(off, len) in sub {
                    extract_keys_for_record(
                        buf,
                        off,
                        len,
                        delim_len,
                        km,
                        ci,
                        strip_lut,
                        stopwords,
                        simd,
                        &mut extra,
                        &mut items,
                    );
                }
                (items, extra)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let total_items: usize = parts.iter().map(|p| p.0.len()).sum();
    let total_extra: usize = parts.iter().map(|p| p.1.len()).sum();
    let mut items = Vec::with_capacity(total_items);
    let mut extra = Vec::with_capacity(total_extra);
    for (mut p_items, p_extra) in parts {
        let base_extra = extra.len() as u64;
        if base_extra > 0 {
            for it in &mut p_items {
                if (it.flags & KEY_FLAG_FROM_EXTRA) != 0 {
                    it.key_off += base_extra;
                }
            }
        }
        extra.extend_from_slice(&p_extra);
        items.extend_from_slice(&p_items);
    }
    (items, extra)
}

fn index_with_gpu(
    backend: &CudaBackend,
    buf: &[u8],
    args: &FastaArgs,
    strip_lut: &[bool; 256],
    stopwords: &HashSet<Vec<u8>>,
) -> Result<(u32, Vec<CdbKeyItem>, Vec<u8>), String> {
    if buf.is_empty() {
        return Ok((0, Vec::new(), Vec::new()));
    }

    let extract_mode: i32 = match args.key_mode {
        KeyMode::Default => 0,
        KeyMode::ShortcutOnly => 1,
        _ => 2,
    };

    if args.fastq {
        // Chunk along 4-line boundaries for large FASTQ
        let mut all_recs: Vec<(u64, u32)> = Vec::new();
        let mut items: Vec<CdbKeyItem> = Vec::new();
        let mut pos = 0usize;
        let mut gpu_4line_ok = true;
        while pos < buf.len() {
            let mut end = (pos + GPU_CHUNK_BYTES).min(buf.len());
            if end < buf.len() {
                // Advance to a line ending so we cut cleanly, then align to a 4-line boundary
                if let Some(nl) = find_byte(&buf[end..], b'\n', args.simd) {
                    end += nl + 1;
                } else {
                    end = buf.len();
                }
                // Count newlines in [pos..end) and extend by up to 3 lines to make count % 4 == 0
                let n_nl = scan_newlines(&buf[pos..end], 0, args.simd).len();
                let rem = n_nl % 4;
                if rem != 0 {
                    let need = 4 - rem;
                    for _ in 0..need {
                        if end >= buf.len() {
                            break;
                        }
                        if let Some(nl) = find_byte(&buf[end..], b'\n', args.simd) {
                            end += nl + 1;
                        } else {
                            end = buf.len();
                        }
                    }
                }
            }
            let chunk = &buf[pos..end];
            match backend.scan_fastq_chunk(chunk, extract_mode, args.case_insensitive)? {
                Some(res) => {
                    let n = res.rec_offs.len();
                    for i in 0..n {
                        let rec_off = (pos as u64) + res.rec_offs[i];
                        let rec_len = res.rec_lens[i];
                        if extract_mode <= 1 {
                            let klen = res.key_lens[i];
                            if klen > 0 {
                                let kstart = rec_off + 1;
                                items.push(CdbKeyItem {
                                    key_off: kstart,
                                    key_len: klen,
                                    hash: res.hashes[i],
                                    db_offset: rec_off,
                                    rec_len,
                                    flags: 0,
                                });
                                if args.case_insensitive && res.has_upper[i] != 0 {
                                    items.push(CdbKeyItem {
                                        key_off: kstart,
                                        key_len: klen,
                                        hash: res.lower_hashes[i],
                                        db_offset: rec_off,
                                        rec_len,
                                        flags: KEY_FLAG_LOWER_FROM_SRC,
                                    });
                                }
                            }
                        } else {
                            all_recs.push((rec_off, rec_len));
                        }
                    }
                    if extract_mode <= 1 {
                        all_recs.resize(all_recs.len() + n, (0, 0));
                    }
                }
                None => {
                    gpu_4line_ok = false;
                    break;
                }
            }
            pos = end;
        }
        if gpu_4line_ok {
            if extract_mode <= 1 {
                return Ok((all_recs.len() as u32, items, Vec::new()));
            }
            let (k_items, extra) =
                build_keys_cpu(buf, &all_recs, 1, args, strip_lut, stopwords);
            return Ok((all_recs.len() as u32, k_items, extra));
        }
        // Fallback for non-4-line wrapped FASTQ
        let recs = scan_fastq_records_cpu(buf, args.threads, args.simd);
        let (k_items, extra) = build_keys_cpu(buf, &recs, 1, args, strip_lut, stopwords);
        return Ok((recs.len() as u32, k_items, extra));
    }

    // FASTA / single-byte delimiter GPU chunked scan + extract + hash
    if args.delim.len() == 1 {
        let d = args.delim[0];
        let mut all_offs: Vec<u64> = Vec::new();
        let mut all_klens: Vec<u32> = Vec::new();
        let mut all_hashes: Vec<u32> = Vec::new();
        let mut all_lhashes: Vec<u32> = Vec::new();
        let mut all_has_up: Vec<u8> = Vec::new();

        let mut pos = 0usize;
        while pos < buf.len() {
            let end = (pos + GPU_CHUNK_BYTES).min(buf.len());
            let (slice, check_zero, base_off) = if pos == 0 {
                (&buf[0..end], true, 0u64)
            } else {
                (&buf[pos - 1..end], false, (pos - 1) as u64)
            };
            let res = backend.scan_fasta_chunk(
                slice,
                d,
                check_zero,
                extract_mode,
                args.case_insensitive,
            )?;
            // Edge case: if the last record's defline spans across a chunk boundary (unlikely,
            // only if a defline starts right at `end - key_len`), re-extract its key on CPU.
            let n = res.rec_offs.len();
            for i in 0..n {
                let global_off = base_off + res.rec_offs[i];
                all_offs.push(global_off);
                if extract_mode <= 1 {
                    let key_end_in_chunk = (res.rec_offs[i] as usize) + 1 + (res.key_lens[i] as usize);
                    if end < buf.len() && key_end_in_chunk >= slice.len() {
                        // Recompute key cleanly across chunk boundary
                        let def_s = (global_off as usize) + 1;
                        let mut p = def_s;
                        while p < buf.len() && !is_default_stop(buf[p]) {
                            p += 1;
                        }
                        let mut kl = p - def_s;
                        if extract_mode == 1 {
                            kl = extract_shortcut_span(&buf[def_s..def_s + kl]);
                        }
                        let kslice = &buf[def_s..def_s + kl];
                        all_klens.push(kl as u32);
                        all_hashes.push(cdb_hash(kslice));
                        if args.case_insensitive {
                            let hu = has_ascii_upper(kslice);
                            all_has_up.push(if hu { 1 } else { 0 });
                            all_lhashes.push(if hu { cdb_hash_lower(kslice) } else { cdb_hash(kslice) });
                        }
                    } else {
                        all_klens.push(res.key_lens[i]);
                        all_hashes.push(res.hashes[i]);
                        if args.case_insensitive {
                            all_has_up.push(res.has_upper[i]);
                            all_lhashes.push(res.lower_hashes[i]);
                        }
                    }
                }
            }
            pos = end;
        }

        let nrec = all_offs.len();
        if extract_mode <= 1 {
            let mut items = Vec::with_capacity(nrec * if args.case_insensitive { 2 } else { 1 });
            for i in 0..nrec {
                let rec_start = all_offs[i];
                let rec_end = if i + 1 < nrec {
                    all_offs[i + 1]
                } else {
                    buf.len() as u64
                };
                let rec_len = record_length(buf, rec_start, rec_end);
                let kl = all_klens[i];
                if kl > 0 {
                    let kstart = rec_start + 1;
                    items.push(CdbKeyItem {
                        key_off: kstart,
                        key_len: kl,
                        hash: all_hashes[i],
                        db_offset: rec_start,
                        rec_len,
                        flags: 0,
                    });
                    if args.case_insensitive && all_has_up[i] != 0 {
                        items.push(CdbKeyItem {
                            key_off: kstart,
                            key_len: kl,
                            hash: all_lhashes[i],
                            db_offset: rec_start,
                            rec_len,
                            flags: KEY_FLAG_LOWER_FROM_SRC,
                        });
                    }
                }
            }
            return Ok((nrec as u32, items, Vec::new()));
        }

        let mut recs = Vec::with_capacity(nrec);
        for i in 0..nrec {
            let rec_start = all_offs[i];
            let rec_end = if i + 1 < nrec {
                all_offs[i + 1]
            } else {
                buf.len() as u64
            };
            recs.push((rec_start, record_length(buf, rec_start, rec_end)));
        }
        let (items, extra) = build_keys_cpu(buf, &recs, 1, args, strip_lut, stopwords);
        return Ok((nrec as u32, items, extra));
    }

    // Multi-byte custom delimiter fallback on CPU
    let starts = scan_fasta_starts_parallel(buf, &args.delim, args.threads, args.simd);
    let mut recs = Vec::with_capacity(starts.len());
    for i in 0..starts.len() {
        let end = if i + 1 < starts.len() {
            starts[i + 1]
        } else {
            buf.len() as u64
        };
        recs.push((starts[i], record_length(buf, starts[i], end)));
    }
    let (items, extra) = build_keys_cpu(buf, &recs, args.delim.len(), args, strip_lut, stopwords);
    Ok((recs.len() as u32, items, extra))
}

fn merge_key_parts(parts: Vec<(Vec<CdbKeyItem>, Vec<u8>)>) -> (Vec<CdbKeyItem>, Vec<u8>) {
    let total_items: usize = parts.iter().map(|p| p.0.len()).sum();
    let total_extra: usize = parts.iter().map(|p| p.1.len()).sum();
    let mut items = Vec::with_capacity(total_items);
    let mut extra = Vec::with_capacity(total_extra);
    for (mut p_items, p_extra) in parts {
        let base_extra = extra.len() as u64;
        if base_extra > 0 {
            for it in &mut p_items {
                if (it.flags & KEY_FLAG_FROM_EXTRA) != 0 {
                    it.key_off += base_extra;
                }
            }
        }
        extra.extend_from_slice(&p_extra);
        items.extend_from_slice(&p_items);
    }
    (items, extra)
}

#[inline]
fn nl_lookup_cursor(parts: &[Vec<u64>], base: &[usize], idx: usize, cur: &mut usize) -> u64 {
    let mut p = *cur;
    while p + 1 < parts.len() && idx >= base[p + 1] {
        p += 1;
    }
    while p > 0 && idx < base[p] {
        p -= 1;
    }
    *cur = p;
    parts[p][idx - base[p]]
}

type FastaChunkOut = (usize, Option<u64>, Option<u64>, Vec<CdbKeyItem>, Vec<u8>);
type KeyPart = (Vec<CdbKeyItem>, Vec<u8>);

fn index_fasta_cpu_fused(
    buf: &[u8],
    delim: u8,
    args: &FastaArgs,
    strip_lut: &[bool; 256],
    stopwords: &HashSet<Vec<u8>>,
) -> (u32, Vec<CdbKeyItem>, Vec<u8>) {
    if buf.is_empty() {
        return (0, Vec::new(), Vec::new());
    }
    let nt = args.threads.clamp(1, 32);
    if nt <= 1 || buf.len() < 262_144 {
        let starts = scan_fasta_starts(buf, delim, true, 0, args.simd);
        let mut extra = Vec::new();
        let mut items = Vec::with_capacity(starts.len() * if args.case_insensitive { 2 } else { 1 });
        for i in 0..starts.len() {
            let end = if i + 1 < starts.len() {
                starts[i + 1]
            } else {
                buf.len() as u64
            };
            let len = record_length(buf, starts[i], end);
            extract_keys_for_record(
                buf,
                starts[i],
                len,
                1,
                &args.key_mode,
                args.case_insensitive,
                strip_lut,
                stopwords,
                args.simd,
                &mut extra,
                &mut items,
            );
        }
        return (starts.len() as u32, items, extra);
    }

    let chunk = buf.len().div_ceil(nt);
    let parts: Vec<FastaChunkOut> =
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(nt);
            for t in 0..nt {
                let start = t * chunk;
                if start >= buf.len() {
                    break;
                }
                let end = (start + chunk).min(buf.len());
                let (slice, check_zero, base_off) = if t == 0 {
                    (&buf[0..end], true, 0u64)
                } else {
                    (&buf[start - 1..end], false, (start - 1) as u64)
                };
                let km = &args.key_mode;
                let ci = args.case_insensitive;
                let simd = args.simd;
                handles.push(s.spawn(move || {
                    let starts = scan_fasta_starts(slice, delim, check_zero, base_off, simd);
                    let n = starts.len();
                    if n == 0 {
                        return (0usize, None, None, Vec::new(), Vec::new());
                    }
                    let mut extra = Vec::new();
                    let mut items = Vec::with_capacity(n * if ci { 2 } else { 1 });
                    for i in 0..n - 1 {
                        let rec_start = starts[i];
                        let rec_len = record_length(buf, rec_start, starts[i + 1]);
                        extract_keys_for_record(
                            buf,
                            rec_start,
                            rec_len,
                            1,
                            km,
                            ci,
                            strip_lut,
                            stopwords,
                            simd,
                            &mut extra,
                            &mut items,
                        );
                    }
                    (n, Some(starts[0]), Some(starts[n - 1]), items, extra)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

    let n_parts = parts.len();
    let mut num_records = 0usize;
    let mut total_items = 0usize;
    let mut total_extra = 0usize;
    for p in &parts {
        num_records += p.0;
        total_items += p.3.len();
        total_extra += p.4.len();
    }

    let mut items = Vec::with_capacity(total_items + n_parts * if args.case_insensitive { 2 } else { 1 });
    let mut extra = Vec::with_capacity(total_extra);
    let mut b_items = Vec::new();
    let mut b_extra = Vec::new();

    for (idx, (_n, _first, last, p_items, p_extra)) in parts.iter().enumerate().map(|(i, p)| {
        (i, (p.0, p.1, p.2, p.3.as_slice(), p.4.as_slice()))
    }) {
        let base_extra = extra.len() as u64;
        if base_extra > 0 && !p_items.is_empty() {
            items.reserve(p_items.len());
            for mut it in p_items.iter().copied() {
                if (it.flags & KEY_FLAG_FROM_EXTRA) != 0 {
                    it.key_off += base_extra;
                }
                items.push(it);
            }
        } else {
            items.extend_from_slice(p_items);
        }
        extra.extend_from_slice(p_extra);

        if let Some(rec_start) = last {
            let mut next_start = buf.len() as u64;
            for nxt in &parts[idx + 1..] {
                if let Some(fs) = nxt.1 {
                    next_start = fs;
                    break;
                }
            }
            let rec_len = record_length(buf, rec_start, next_start);
            b_items.clear();
            b_extra.clear();
            extract_keys_for_record(
                buf,
                rec_start,
                rec_len,
                1,
                &args.key_mode,
                args.case_insensitive,
                strip_lut,
                stopwords,
                args.simd,
                &mut b_extra,
                &mut b_items,
            );
            let b_base = extra.len() as u64;
            if b_base > 0 && !b_items.is_empty() {
                for mut it in b_items.drain(..) {
                    if (it.flags & KEY_FLAG_FROM_EXTRA) != 0 {
                        it.key_off += b_base;
                    }
                    items.push(it);
                }
            } else {
                items.extend_from_slice(&b_items);
            }
            extra.extend_from_slice(&b_extra);
        }
    }

    (num_records as u32, items, extra)
}

fn index_fastq_cpu_fused(
    buf: &[u8],
    args: &FastaArgs,
    strip_lut: &[bool; 256],
    stopwords: &HashSet<Vec<u8>>,
) -> (u32, Vec<CdbKeyItem>, Vec<u8>) {
    if buf.is_empty() {
        return (0, Vec::new(), Vec::new());
    }
    let nt = args.threads.clamp(1, 32);
    let nl_parts: Vec<Vec<u64>> = if nt <= 1 || buf.len() < 262_144 {
        vec![scan_newlines(buf, 0, args.simd)]
    } else {
        let chunk = buf.len().div_ceil(nt);
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(nt);
            for t in 0..nt {
                let start = t * chunk;
                if start >= buf.len() {
                    break;
                }
                let end = (start + chunk).min(buf.len());
                let slice = &buf[start..end];
                let simd = args.simd;
                handles.push(s.spawn(move || scan_newlines(slice, start as u64, simd)));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    };

    let mut nl_base = Vec::with_capacity(nl_parts.len() + 1);
    nl_base.push(0usize);
    let mut total_nl = 0usize;
    for p in &nl_parts {
        total_nl += p.len();
        nl_base.push(total_nl);
    }
    let num_lines = total_nl + if *buf.last().unwrap() != b'\n' { 1 } else { 0 };

    if num_lines >= 4 && num_lines.is_multiple_of(4) {
        let nrec = num_lines / 4;
        let parts_ref = &nl_parts;
        let base_ref = &nl_base;
        let km = &args.key_mode;
        let ci = args.case_insensitive;
        let simd = args.simd;

        let res: Result<Vec<KeyPart>, ()> = if nt <= 1 || nrec < 4096 {
            let mut extra = Vec::new();
            let mut items = Vec::with_capacity(nrec * if ci { 2 } else { 1 });
            let mut ok = true;
            let mut cur = 0usize;
            for r in 0..nrec {
                let rec_start = if r == 0 {
                    0
                } else {
                    nl_lookup_cursor(parts_ref, base_ref, r * 4 - 1, &mut cur) + 1
                };
                let plus_start =
                    (nl_lookup_cursor(parts_ref, base_ref, r * 4 + 1, &mut cur) + 1) as usize;
                if (rec_start as usize) >= buf.len()
                    || plus_start >= buf.len()
                    || buf[rec_start as usize] != b'@'
                    || buf[plus_start] != b'+'
                {
                    ok = false;
                    break;
                }
                let rec_end = if r * 4 + 3 < total_nl {
                    nl_lookup_cursor(parts_ref, base_ref, r * 4 + 3, &mut cur)
                } else {
                    buf.len() as u64
                };
                extract_keys_for_record(
                    buf,
                    rec_start,
                    (rec_end - rec_start) as u32,
                    1,
                    km,
                    ci,
                    strip_lut,
                    stopwords,
                    simd,
                    &mut extra,
                    &mut items,
                );
            }
            if ok {
                Ok(vec![(items, extra)])
            } else {
                Err(())
            }
        } else {
            let per = nrec.div_ceil(nt);
            let chunk_res: Vec<Option<KeyPart>> = std::thread::scope(|s| {
                let mut hs = Vec::new();
                for t in 0..nt {
                    let a = t * per;
                    if a >= nrec {
                        break;
                    }
                    let b = (a + per).min(nrec);
                    hs.push(s.spawn(move || {
                        let mut extra = Vec::new();
                        let mut items = Vec::with_capacity((b - a) * if ci { 2 } else { 1 });
                        let mut cur = 0usize;
                        for r in a..b {
                            let rec_start = if r == 0 {
                                0
                            } else {
                                nl_lookup_cursor(parts_ref, base_ref, r * 4 - 1, &mut cur) + 1
                            };
                            let plus_start =
                                (nl_lookup_cursor(parts_ref, base_ref, r * 4 + 1, &mut cur) + 1)
                                    as usize;
                            if (rec_start as usize) >= buf.len()
                                || plus_start >= buf.len()
                                || buf[rec_start as usize] != b'@'
                                || buf[plus_start] != b'+'
                            {
                                return None;
                            }
                            let rec_end = if r * 4 + 3 < total_nl {
                                nl_lookup_cursor(parts_ref, base_ref, r * 4 + 3, &mut cur)
                            } else {
                                buf.len() as u64
                            };
                            extract_keys_for_record(
                                buf,
                                rec_start,
                                (rec_end - rec_start) as u32,
                                1,
                                km,
                                ci,
                                strip_lut,
                                stopwords,
                                simd,
                                &mut extra,
                                &mut items,
                            );
                        }
                        Some((items, extra))
                    }));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            if chunk_res.iter().all(|x| x.is_some()) {
                Ok(chunk_res.into_iter().map(|x| x.unwrap()).collect())
            } else {
                Err(())
            }
        };

        if let Ok(key_parts) = res {
            let (items, extra) = merge_key_parts(key_parts);
            return (nrec as u32, items, extra);
        }
    }

    // Fallback: sequential multi-line FASTQ parser (records with >= 4 lines)
    let mut nl_offs = Vec::with_capacity(total_nl);
    for p in nl_parts {
        nl_offs.extend_from_slice(&p);
    }
    let mut recs = Vec::new();
    let mut line_starts = Vec::with_capacity(num_lines);
    line_starts.push(0u64);
    for &nl in &nl_offs {
        if (nl as usize) + 1 < buf.len() {
            line_starts.push(nl + 1);
        }
    }
    let mut li = 0usize;
    while li < line_starts.len() {
        let off = line_starts[li] as usize;
        if buf[off] != b'@' {
            li += 1;
            continue;
        }
        let rec_start = off as u64;
        let mut next = li + 4;
        while next < line_starts.len() {
            if buf[line_starts[next] as usize] == b'@' {
                break;
            }
            next += 1;
        }
        let rec_end = if next < line_starts.len() {
            line_starts[next]
        } else {
            buf.len() as u64
        };
        recs.push((rec_start, record_length(buf, rec_start, rec_end)));
        li = next;
    }
    let (items, extra) = build_keys_cpu(buf, &recs, 1, args, strip_lut, stopwords);
    (recs.len() as u32, items, extra)
}

#[inline]
fn record_length_checked(start: u64, end: u64, prev_is_nl: bool) -> Result<u32, String> {
    let mut len = end
        .checked_sub(start)
        .ok_or_else(|| "record end precedes start".to_string())?;
    if len > 0 && prev_is_nl {
        len -= 1;
    }
    u32::try_from(len).map_err(|_| "record length exceeds 32-bit CDB limit".to_string())
}

#[inline]
fn emit_key_with_ci<F>(
    key: &[u8],
    case_insensitive: bool,
    lower_scratch: &mut Vec<u8>,
    emit: &mut F,
) -> Result<(), String>
where
    F: FnMut(&[u8], u32) -> Result<(), String>,
{
    let h = cdb_hash(key);
    emit(key, h)?;
    if case_insensitive && has_ascii_upper(key) {
        lower_scratch.clear();
        lower_scratch.reserve(key.len());
        for &b in key {
            lower_scratch.push(if b.is_ascii_uppercase() { b + 32 } else { b });
        }
        let lh = cdb_hash(lower_scratch);
        emit(lower_scratch, lh)?;
    }
    Ok(())
}

fn emit_ncbi_entry_keys_sink<F>(
    tok: &[u8],
    mode: &KeyMode,
    case_insensitive: bool,
    lower_scratch: &mut Vec<u8>,
    pair_scratch: &mut Vec<u8>,
    emit: &mut F,
) -> Result<(), String>
where
    F: FnMut(&[u8], u32) -> Result<(), String>,
{
    if tok.is_empty() {
        return Ok(());
    }
    emit_key_with_ci(tok, case_insensitive, lower_scratch, emit)?;
    if !tok.contains(&b'|') {
        return Ok(());
    }

    let emit_pair = matches!(mode, KeyMode::FullAndShortcut | KeyMode::FullAndAcc);
    let emit_acc = matches!(mode, KeyMode::AccOnly | KeyMode::FullAndAcc);

    if tok[0] == b'|' {
        if emit_acc {
            let mut parts: Vec<(usize, usize)> = Vec::new();
            let mut s = 0usize;
            for (i, &b) in tok.iter().enumerate() {
                if b == b'|' {
                    if i > s {
                        parts.push((s, i));
                    }
                    s = i + 1;
                }
            }
            if s < tok.len() {
                parts.push((s, tok.len()));
            }
            if parts.len() >= 2 {
                let (a0, a1) = parts[1];
                emit_key_with_ci(&tok[a0..a1], case_insensitive, lower_scratch, emit)?;
            }
        }
        return Ok(());
    }

    let mut parts: Vec<(usize, usize)> = Vec::new();
    let mut s = 0usize;
    for (i, &b) in tok.iter().enumerate() {
        if b == b'|' {
            parts.push((s, i));
            s = i + 1;
        }
    }
    if s < tok.len() {
        parts.push((s, tok.len()));
    }
    if parts.len() < 2 {
        return Ok(());
    }
    if parts.len() == 2 {
        if emit_acc {
            let (a0, a1) = parts[1];
            if a1 > a0 {
                emit_key_with_ci(&tok[a0..a1], case_insensitive, lower_scratch, emit)?;
            }
        }
        return Ok(());
    }

    let mut idx = 0usize;
    while idx + 1 < parts.len() {
        let (d0, d1) = parts[idx];
        let (a0, a1) = parts[idx + 1];
        if emit_pair && d1 > d0 && a1 > a0 {
            if a0 == d1 + 1 {
                emit_key_with_ci(&tok[d0..a1], case_insensitive, lower_scratch, emit)?;
            } else {
                pair_scratch.clear();
                pair_scratch.extend_from_slice(&tok[d0..d1]);
                pair_scratch.push(b'|');
                pair_scratch.extend_from_slice(&tok[a0..a1]);
                emit_key_with_ci(pair_scratch, case_insensitive, lower_scratch, emit)?;
            }
        }
        if emit_acc && a1 > a0 {
            emit_key_with_ci(&tok[a0..a1], case_insensitive, lower_scratch, emit)?;
        }
        idx += 2;
    }
    if idx < parts.len() {
        let (r0, r1) = parts[idx];
        if r1 > r0 {
            emit_key_with_ci(&tok[r0..r1], case_insensitive, lower_scratch, emit)?;
        }
    }
    Ok(())
}

/// Extract keys from a single record's defline bytes (starting immediately after the delimiter,
/// up to but excluding the first `\n`). Produces the exact same keys and hashes as
/// `extract_keys_for_record`.
#[allow(clippy::too_many_arguments)]
fn extract_keys_from_defline_sink<F>(
    raw_defline: &[u8],
    key_mode: &KeyMode,
    case_insensitive: bool,
    strip_lut: &[bool; 256],
    stopwords: &HashSet<Vec<u8>>,
    lower_scratch: &mut Vec<u8>,
    pair_scratch: &mut Vec<u8>,
    emit: &mut F,
) -> Result<(), String>
where
    F: FnMut(&[u8], u32) -> Result<(), String>,
{
    if raw_defline.is_empty() {
        return Ok(());
    }
    if matches!(key_mode, KeyMode::Default | KeyMode::ShortcutOnly) {
        let mut end = 0usize;
        while end < raw_defline.len() && !is_default_stop(raw_defline[end]) {
            end += 1;
        }
        if end > 0 {
            let klen = if matches!(key_mode, KeyMode::ShortcutOnly) {
                extract_shortcut_span(&raw_defline[..end])
            } else {
                end
            };
            emit_key_with_ci(&raw_defline[..klen], case_insensitive, lower_scratch, emit)?;
        }
        return Ok(());
    }

    let mut defline = raw_defline;
    if defline.last() == Some(&b'\r') {
        defline = &defline[..defline.len() - 1];
    }

    match key_mode {
        KeyMode::Default | KeyMode::ShortcutOnly => unreachable!(),
        KeyMode::FullAndShortcut | KeyMode::AccOnly | KeyMode::FullAndAcc => {
            let mut pos = 0usize;
            while pos < defline.len() {
                let mut sep_pos = defline.len();
                let mut sep_len = 0usize;
                let mut j = pos;
                while j < defline.len() {
                    if defline[j] == 0x01 {
                        sep_pos = j;
                        sep_len = 1;
                        break;
                    }
                    if j + 3 <= defline.len() && &defline[j..j + 3] == b"^|^" {
                        sep_pos = j;
                        sep_len = 3;
                        break;
                    }
                    j += 1;
                }
                let sub = &defline[pos..sep_pos];
                let mut tstart = 0usize;
                while tstart < sub.len() && is_ws(sub[tstart]) {
                    tstart += 1;
                }
                let mut tend = tstart;
                while tend < sub.len() && !is_default_stop(sub[tend]) {
                    tend += 1;
                }
                if tend > tstart {
                    emit_ncbi_entry_keys_sink(
                        &sub[tstart..tend],
                        key_mode,
                        case_insensitive,
                        lower_scratch,
                        pair_scratch,
                        emit,
                    )?;
                }
                if sep_len == 0 {
                    break;
                }
                pos = sep_pos + sep_len;
            }
        }
        KeyMode::Multi | KeyMode::NumKeys(_) | KeyMode::Fields(_) => {
            let mut field_idx = 0usize;
            let mut p = 0usize;
            let mut prev_tok: Option<&[u8]> = None;
            while p < defline.len() {
                while p < defline.len() && is_ws(defline[p]) {
                    p += 1;
                }
                if p >= defline.len() {
                    break;
                }
                let t0 = p;
                while p < defline.len() && !is_ws(defline[p]) {
                    p += 1;
                }
                field_idx += 1;
                let keep = match key_mode {
                    KeyMode::Multi => true,
                    KeyMode::NumKeys(k) => field_idx <= *k,
                    KeyMode::Fields(ranges) => field_selected(field_idx, ranges),
                    _ => false,
                };
                if !keep {
                    if let KeyMode::NumKeys(k) = key_mode {
                        if field_idx > *k {
                            break;
                        }
                    }
                    continue;
                }
                let raw = &defline[t0..p];
                let trimmed = trim_strip(raw, strip_lut);
                if trimmed.is_empty() {
                    continue;
                }
                if !stopwords.is_empty() && stopwords.contains(trimmed) {
                    continue;
                }
                if prev_tok == Some(trimmed) {
                    continue;
                }
                prev_tok = Some(trimmed);
                emit_key_with_ci(trimmed, case_insensitive, lower_scratch, emit)?;
            }
        }
    }
    Ok(())
}

#[inline]
fn write_cdb_kv_to_writer<W: Write>(
    w: &mut W,
    cur_pos: &mut u64,
    key: &[u8],
    db_offset: u64,
    rec_len: u32,
) -> Result<u32, String> {
    if *cur_pos > u32::MAX as u64 {
        return Err("index size exceeds 4 GiB CDB 32-bit pointer limit".to_string());
    }
    let klen = u32::try_from(key.len())
        .map_err(|_| "key length exceeds 32-bit CDB limit".to_string())?;
    let vlen: u32 = if db_offset > u32::MAX as u64 { 12 } else { 8 };
    let rec_pos = *cur_pos as u32;
    let mut hdr = [0u8; 8];
    hdr[0..4].copy_from_slice(&klen.to_le_bytes());
    hdr[4..8].copy_from_slice(&vlen.to_le_bytes());
    w.write_all(&hdr).map_err(|e| format!("failed to write index: {e}"))?;
    w.write_all(key).map_err(|e| format!("failed to write index: {e}"))?;
    if vlen == 8 {
        let mut val = [0u8; 8];
        val[0..4].copy_from_slice(&(db_offset as u32).to_le_bytes());
        val[4..8].copy_from_slice(&rec_len.to_le_bytes());
        w.write_all(&val).map_err(|e| format!("failed to write index: {e}"))?;
    } else {
        let mut val = [0u8; 12];
        val[0..8].copy_from_slice(&db_offset.to_le_bytes());
        val[8..12].copy_from_slice(&rec_len.to_le_bytes());
        w.write_all(&val).map_err(|e| format!("failed to write index: {e}"))?;
    }
    *cur_pos += 8 + (klen as u64) + (vlen as u64);
    Ok(rec_pos)
}

#[inline]
fn push_cdb_kv_to_vec(
    buf: &mut Vec<u8>,
    key: &[u8],
    db_offset: u64,
    rec_len: u32,
) -> Result<u32, String> {
    let local_pos = u32::try_from(buf.len())
        .map_err(|_| "index size exceeds 4 GiB CDB 32-bit pointer limit".to_string())?;
    let klen = u32::try_from(key.len())
        .map_err(|_| "key length exceeds 32-bit CDB limit".to_string())?;
    let vlen: u32 = if db_offset > u32::MAX as u64 { 12 } else { 8 };
    buf.reserve(8 + key.len() + vlen as usize);
    buf.extend_from_slice(&klen.to_le_bytes());
    buf.extend_from_slice(&vlen.to_le_bytes());
    buf.extend_from_slice(key);
    if vlen == 8 {
        buf.extend_from_slice(&(db_offset as u32).to_le_bytes());
        buf.extend_from_slice(&rec_len.to_le_bytes());
    } else {
        buf.extend_from_slice(&db_offset.to_le_bytes());
        buf.extend_from_slice(&rec_len.to_le_bytes());
    }
    Ok(local_pos)
}

/// Capture defline bytes (after 1-byte delimiter) from `slice`, returning whether `\n` was reached.
#[inline]
fn capture_defline(slice: &[u8], simd: SimdMode, out: &mut Vec<u8>) -> bool {
    out.clear();
    if let Some(nl) = find_byte(slice, b'\n', simd) {
        out.extend_from_slice(&slice[..nl]);
        true
    } else {
        out.extend_from_slice(slice);
        false
    }
}

/// Streaming single-thread FASTA indexer: reads 4 MiB slabs (no mmap of FASTA),
/// streams CDB data records directly to disk starting at offset 2048, then writes
/// 256 hash tables one bucket at a time + CDBX trailer + 2048-byte header.
/// Peak RSS is O(num_keys * 8 bytes) instead of O(fasta_size + cidx_size).
fn index_fasta_stream_1t(
    mut file: File,
    db_size: u64,
    delim: u8,
    args: &FastaArgs,
    idx_flags: u32,
    strip_lut: &[bool; 256],
    stopwords: &HashSet<Vec<u8>>,
) -> Result<u32, String> {
    let mut out_file = File::create(&args.output)
        .map_err(|e| format!("failed to create '{}': {e}", args.output))?;
    out_file
        .seek(SeekFrom::Start(CDB_HEADER_BYTES as u64))
        .map_err(|e| format!("failed to seek '{}': {e}", args.output))?;
    let mut bw = BufWriter::with_capacity(1024 * 1024, out_file);

    let mut cur_pos: u64 = CDB_HEADER_BYTES as u64;
    let mut num_records: u64 = 0;
    let mut num_keys: u64 = 0;
    let mut buckets: Vec<Vec<(u32, u32)>> = (0..256).map(|_| Vec::new()).collect();

    const SLAB_BYTES: usize = 4 * 1024 * 1024;
    let mut slab = vec![0u8; SLAB_BYTES + 1];
    let mut scan_scratch = Vec::new();
    let mut starts = Vec::new();
    let mut lower_scratch = Vec::new();
    let mut pair_scratch = Vec::new();

    let mut pending_start: Option<u64> = None;
    let mut pending_defline: Vec<u8> = Vec::new();
    let mut pending_defline_done = false;
    let mut file_off: u64 = 0;
    let mut prev_last_byte: u8 = 0;
    let mut have_prev_byte = false;

    while file_off < db_size {
        let overlap = if have_prev_byte { 1usize } else { 0usize };
        if overlap == 1 {
            slab[0] = prev_last_byte;
        }
        let mut nread = 0usize;
        while nread < SLAB_BYTES {
            let r = file
                .read(&mut slab[overlap + nread..overlap + SLAB_BYTES])
                .map_err(|e| format!("failed to read '{}': {e}", args.input))?;
            if r == 0 {
                break;
            }
            nread += r;
        }
        if nread == 0 {
            break;
        }
        let slice = &slab[..overlap + nread];
        let base_off = file_off - overlap as u64;
        let check_zero = file_off == 0;
        let slab_end_off = file_off + nread as u64;

        scan_fasta_starts_into(
            slice,
            delim,
            check_zero,
            base_off,
            args.simd,
            &mut scan_scratch,
            &mut starts,
        );

        if starts.is_empty() {
            if pending_start.is_some() && !pending_defline_done {
                let new_data = &slice[overlap..];
                if let Some(nl) = find_byte(new_data, b'\n', args.simd) {
                    pending_defline.extend_from_slice(&new_data[..nl]);
                    pending_defline_done = true;
                } else {
                    pending_defline.extend_from_slice(new_data);
                }
            }
        } else {
            // Complete pending record from previous slab using starts[0]
            if let Some(p_start) = pending_start.take() {
                let first_start = starts[0];
                let first_local = (first_start - base_off) as usize;
                if !pending_defline_done {
                    let tail = &slice[overlap..first_local];
                    if let Some(nl) = find_byte(tail, b'\n', args.simd) {
                        pending_defline.extend_from_slice(&tail[..nl]);
                    } else {
                        pending_defline.extend_from_slice(tail);
                    }
                }
                let prev_is_nl = first_local > 0 && slice[first_local - 1] == b'\n';
                let rec_len = record_length_checked(p_start, first_start, prev_is_nl)?;
                extract_keys_from_defline_sink(
                    &pending_defline,
                    &args.key_mode,
                    args.case_insensitive,
                    strip_lut,
                    stopwords,
                    &mut lower_scratch,
                    &mut pair_scratch,
                    &mut |k, h| {
                        let rp = write_cdb_kv_to_writer(&mut bw, &mut cur_pos, k, p_start, rec_len)?;
                        buckets[(h & 0xff) as usize].push((h, rp));
                        num_keys += 1;
                        Ok(())
                    },
                )?;
                num_records += 1;
            }

            // Emit all interior records completely contained in this slab
            for i in 0..starts.len() - 1 {
                let r_start = starts[i];
                let r_end = starts[i + 1];
                let l_start = (r_start - base_off) as usize;
                let l_end = (r_end - base_off) as usize;
                let prev_is_nl = l_end > l_start && slice[l_end - 1] == b'\n';
                let rec_len = record_length_checked(r_start, r_end, prev_is_nl)?;
                let def_end = l_start + 1 + find_byte(&slice[l_start + 1..l_end], b'\n', args.simd).unwrap_or(l_end - (l_start + 1));
                let def_slice = if l_start + 1 <= def_end {
                    &slice[l_start + 1..def_end]
                } else {
                    &[]
                };
                extract_keys_from_defline_sink(
                    def_slice,
                    &args.key_mode,
                    args.case_insensitive,
                    strip_lut,
                    stopwords,
                    &mut lower_scratch,
                    &mut pair_scratch,
                    &mut |k, h| {
                        let rp = write_cdb_kv_to_writer(&mut bw, &mut cur_pos, k, r_start, rec_len)?;
                        buckets[(h & 0xff) as usize].push((h, rp));
                        num_keys += 1;
                        Ok(())
                    },
                )?;
                num_records += 1;
            }

            // Stash the last record start as pending for the next slab / EOF
            let last_start = *starts.last().unwrap();
            let last_local = (last_start - base_off) as usize;
            pending_start = Some(last_start);
            let after_delim = if last_local + 1 <= slice.len() {
                &slice[last_local + 1..]
            } else {
                &[]
            };
            pending_defline_done = capture_defline(after_delim, args.simd, &mut pending_defline);
        }

        prev_last_byte = slice[slice.len() - 1];
        have_prev_byte = true;
        file_off = slab_end_off;
    }

    // Flush final pending record at EOF
    if let Some(p_start) = pending_start.take() {
        let prev_is_nl = have_prev_byte && prev_last_byte == b'\n';
        let rec_len = record_length_checked(p_start, db_size, prev_is_nl)?;
        extract_keys_from_defline_sink(
            &pending_defline,
            &args.key_mode,
            args.case_insensitive,
            strip_lut,
            stopwords,
            &mut lower_scratch,
            &mut pair_scratch,
            &mut |k, h| {
                let rp = write_cdb_kv_to_writer(&mut bw, &mut cur_pos, k, p_start, rec_len)?;
                buckets[(h & 0xff) as usize].push((h, rp));
                num_keys += 1;
                Ok(())
            },
        )?;
        num_records += 1;
    }

    if num_keys > u32::MAX as u64 {
        return Err("number of keys exceeds 32-bit CDB limit".to_string());
    }
    if num_records > u32::MAX as u64 {
        return Err("number of records exceeds 32-bit CDB limit".to_string());
    }
    if cur_pos > u32::MAX as u64 {
        return Err("index size exceeds 4 GiB CDB 32-bit pointer limit".to_string());
    }

    // Compute 256 hash table header entries and write each hash table one bucket at a time
    let mut header = [(0u32, 0u32); 256];
    let mut tbl_cursor = cur_pos;
    let mut tbl_buf: Vec<u8> = Vec::new();
    let mut next_free: Vec<u32> = Vec::new();
    for (b, entries) in buckets.iter().enumerate() {
        if tbl_cursor > u32::MAX as u64 {
            return Err("index hash table exceeds 4 GiB CDB 32-bit pointer limit".to_string());
        }
        let slots = entries.len().saturating_mul(2);
        header[b] = (tbl_cursor as u32, slots as u32);
        let blen = slots * 8;
        if blen > 0 {
            tbl_buf.resize(blen, 0);
            fill_hash_bucket(&mut tbl_buf[..blen], entries, &mut next_free);
            bw.write_all(&tbl_buf[..blen])
                .map_err(|e| format!("failed to write '{}': {e}", args.output))?;
        }
        tbl_cursor += blen as u64;
    }

    // Write CDBX trailer
    let db_name_bytes = args.input.as_bytes();
    bw.write_all(db_name_bytes)
        .map_err(|e| format!("failed to write '{}': {e}", args.output))?;
    let mut trailer_fixed = [0u8; 28];
    trailer_fixed[0..4].copy_from_slice(&(num_keys as u32).to_le_bytes());
    trailer_fixed[4..8].copy_from_slice(&(num_records as u32).to_le_bytes());
    trailer_fixed[8..16].copy_from_slice(&db_size.to_le_bytes());
    trailer_fixed[16..20].copy_from_slice(&idx_flags.to_le_bytes());
    trailer_fixed[20..24].copy_from_slice(&(db_name_bytes.len() as u32).to_le_bytes());
    trailer_fixed[24..28].copy_from_slice(CDBX_MAGIC);
    bw.write_all(&trailer_fixed)
        .map_err(|e| format!("failed to write '{}': {e}", args.output))?;
    bw.flush()
        .map_err(|e| format!("failed to flush '{}': {e}", args.output))?;

    // Seek back to 0 and write 2048-byte CDB header
    let mut out_file = bw
        .into_inner()
        .map_err(|e| format!("failed to flush '{}': {}", args.output, e.error()))?;
    out_file
        .seek(SeekFrom::Start(0))
        .map_err(|e| format!("failed to seek '{}': {e}", args.output))?;
    let mut hdr_bytes = [0u8; CDB_HEADER_BYTES];
    for (b, &(pos, len)) in header.iter().enumerate() {
        let o = b * 8;
        hdr_bytes[o..o + 4].copy_from_slice(&pos.to_le_bytes());
        hdr_bytes[o + 4..o + 8].copy_from_slice(&len.to_le_bytes());
    }
    out_file
        .write_all(&hdr_bytes)
        .map_err(|e| format!("failed to write header '{}': {e}", args.output))?;
    Ok(num_records as u32)
}

struct StreamChunkOut {
    num_records: u64,
    first_start: Option<(u64, bool)>, // (offset, byte_before_is_nl)
    last_pending: Option<(u64, Vec<u8>, bool)>, // (start, defline, defline_done)
    data_buf: Vec<u8>,
    entries: Vec<(u32, u32)>, // (hash, local_offset_in_data_buf)
    bucket_counts: [usize; 256],
}

/// Multi-thread bounded-slab positional-read (`pread`) FASTA indexer.
/// Each worker reads its range in 2 MiB slabs (no full-file mmap), encodes CDB
/// data records directly without intermediate `CdbKeyItem` or `out_buf` copies,
/// streams data chunks to disk and drops them before building hash tables in parallel.
fn index_fasta_stream_mt(
    file: &File,
    db_size: u64,
    delim: u8,
    args: &FastaArgs,
    idx_flags: u32,
    strip_lut: &[bool; 256],
    stopwords: &HashSet<Vec<u8>>,
) -> Result<u32, String> {
    let nt = args.threads.clamp(1, 32);
    let chunk_bytes = (db_size as usize).div_ceil(nt) as u64;

    let parts_res: Vec<Result<StreamChunkOut, String>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(nt);
        for t in 0..nt {
            let range_start = (t as u64) * chunk_bytes;
            if range_start >= db_size {
                break;
            }
            let range_end = (range_start + chunk_bytes).min(db_size);
            let km = &args.key_mode;
            let ci = args.case_insensitive;
            let simd = args.simd;
            handles.push(s.spawn(move || -> Result<StreamChunkOut, String> {
                const SLAB_BYTES: usize = 2 * 1024 * 1024;
                let mut slab = vec![0u8; SLAB_BYTES + 1];
                let mut scan_scratch = Vec::new();
                let mut starts = Vec::new();
                let mut lower_scratch = Vec::new();
                let mut pair_scratch = Vec::new();

                let mut data_buf: Vec<u8> = Vec::with_capacity(((range_end - range_start) as usize / 16).max(4096));
                let mut entries: Vec<(u32, u32)> = Vec::with_capacity(((range_end - range_start) as usize / 256).max(64));
                let mut bucket_counts = [0usize; 256];
                let mut num_records: u64 = 0;

                let mut first_start: Option<(u64, bool)> = None;
                let mut pending_start: Option<u64> = None;
                let mut pending_defline: Vec<u8> = Vec::new();
                let mut pending_defline_done = false;

                let mut cur_off = range_start;
                let mut have_prev = false;
                let mut prev_byte: u8 = 0;
                if t > 0 {
                    let mut pb = [0u8; 1];
                    read_exact_at(file, &mut pb, range_start - 1)
                        .map_err(|e| format!("failed to pread '{}': {e}", args.input))?;
                    prev_byte = pb[0];
                    have_prev = true;
                }

                while cur_off < range_end {
                    let overlap = if have_prev { 1usize } else { 0usize };
                    if overlap == 1 {
                        slab[0] = prev_byte;
                    }
                    let want = ((range_end - cur_off) as usize).min(SLAB_BYTES);
                    read_exact_at(file, &mut slab[overlap..overlap + want], cur_off)
                        .map_err(|e| format!("failed to pread '{}': {e}", args.input))?;
                    let slice = &slab[..overlap + want];
                    let base_off = cur_off - overlap as u64;
                    let check_zero = cur_off == 0;

                    scan_fasta_starts_into(
                        slice,
                        delim,
                        check_zero,
                        base_off,
                        simd,
                        &mut scan_scratch,
                        &mut starts,
                    );

                    if starts.is_empty() {
                        if pending_start.is_some() && !pending_defline_done {
                            let new_data = &slice[overlap..];
                            if let Some(nl) = find_byte(new_data, b'\n', simd) {
                                pending_defline.extend_from_slice(&new_data[..nl]);
                                pending_defline_done = true;
                            } else {
                                pending_defline.extend_from_slice(new_data);
                            }
                        }
                    } else {
                        if first_start.is_none() {
                            let fs = starts[0];
                            let fl = (fs - base_off) as usize;
                            let prev_nl = fl > 0 && slice[fl - 1] == b'\n';
                            first_start = Some((fs, prev_nl));
                        }
                        if let Some(p_start) = pending_start.take() {
                            let s0 = starts[0];
                            let l0 = (s0 - base_off) as usize;
                            if !pending_defline_done {
                                let tail = &slice[overlap..l0];
                                if let Some(nl) = find_byte(tail, b'\n', simd) {
                                    pending_defline.extend_from_slice(&tail[..nl]);
                                } else {
                                    pending_defline.extend_from_slice(tail);
                                }
                            }
                            let prev_is_nl = l0 > 0 && slice[l0 - 1] == b'\n';
                            let rec_len = record_length_checked(p_start, s0, prev_is_nl)?;
                            extract_keys_from_defline_sink(
                                &pending_defline,
                                km,
                                ci,
                                strip_lut,
                                stopwords,
                                &mut lower_scratch,
                                &mut pair_scratch,
                                &mut |k, h| {
                                    let lpos = push_cdb_kv_to_vec(&mut data_buf, k, p_start, rec_len)?;
                                    entries.push((h, lpos));
                                    bucket_counts[(h & 0xff) as usize] += 1;
                                    Ok(())
                                },
                            )?;
                            num_records += 1;
                        }

                        for i in 0..starts.len() - 1 {
                            let r_start = starts[i];
                            let r_end = starts[i + 1];
                            let l_start = (r_start - base_off) as usize;
                            let l_end = (r_end - base_off) as usize;
                            let prev_is_nl = l_end > l_start && slice[l_end - 1] == b'\n';
                            let rec_len = record_length_checked(r_start, r_end, prev_is_nl)?;
                            let def_end = l_start + 1 + find_byte(&slice[l_start + 1..l_end], b'\n', simd).unwrap_or(l_end - (l_start + 1));
                            let def_slice = if l_start + 1 <= def_end {
                                &slice[l_start + 1..def_end]
                            } else {
                                &[]
                            };
                            extract_keys_from_defline_sink(
                                def_slice,
                                km,
                                ci,
                                strip_lut,
                                stopwords,
                                &mut lower_scratch,
                                &mut pair_scratch,
                                &mut |k, h| {
                                    let lpos = push_cdb_kv_to_vec(&mut data_buf, k, r_start, rec_len)?;
                                    entries.push((h, lpos));
                                    bucket_counts[(h & 0xff) as usize] += 1;
                                    Ok(())
                                },
                            )?;
                            num_records += 1;
                        }

                        let last_start = *starts.last().unwrap();
                        let last_local = (last_start - base_off) as usize;
                        pending_start = Some(last_start);
                        let after_delim = if last_local + 1 <= slice.len() {
                            &slice[last_local + 1..]
                        } else {
                            &[]
                        };
                        pending_defline_done = capture_defline(after_delim, simd, &mut pending_defline);
                    }

                    prev_byte = slice[slice.len() - 1];
                    have_prev = true;
                    cur_off += want as u64;
                }

                let last_pending = pending_start.map(|ps| (ps, pending_defline, pending_defline_done));
                Ok(StreamChunkOut {
                    num_records,
                    first_start,
                    last_pending,
                    data_buf,
                    entries,
                    bucket_counts,
                })
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut parts = Vec::with_capacity(parts_res.len());
    for r in parts_res {
        parts.push(r?);
    }

    // Check trailing byte of entire file once for EOF record_length
    let eof_is_nl = if db_size > 0 {
        let mut lb = [0u8; 1];
        read_exact_at(file, &mut lb, db_size - 1)
            .map_err(|e| format!("failed to pread '{}': {e}", args.input))?;
        lb[0] == b'\n'
    } else {
        false
    };

    // Resolve each chunk's boundary record (at most 1 per thread)
    let mut lower_scratch = Vec::new();
    let mut pair_scratch = Vec::new();
    let mut def_extra = vec![0u8; 4096];
    let n_parts = parts.len();
    for idx in 0..n_parts {
        let Some((p_start, mut p_def, p_done)) = parts[idx].last_pending.take() else {
            continue;
        };
        let mut next_info: Option<(u64, bool)> = None;
        for nxt in &parts[idx + 1..] {
            if let Some(fi) = nxt.first_start {
                next_info = Some(fi);
                break;
            }
        }
        let (next_start, prev_is_nl) = next_info.unwrap_or((db_size, eof_is_nl));
        if !p_done {
            // Defline crossed chunk boundary: pread remaining defline bytes up to `\n` or `next_start`
            let mut off = p_start + 1 + p_def.len() as u64;
            while off < next_start {
                let want = ((next_start - off) as usize).min(def_extra.len());
                read_exact_at(file, &mut def_extra[..want], off)
                    .map_err(|e| format!("failed to pread '{}': {e}", args.input))?;
                if let Some(nl) = find_byte(&def_extra[..want], b'\n', args.simd) {
                    p_def.extend_from_slice(&def_extra[..nl]);
                    break;
                }
                p_def.extend_from_slice(&def_extra[..want]);
                off += want as u64;
            }
        }
        let rec_len = record_length_checked(p_start, next_start, prev_is_nl)?;
        let part = &mut parts[idx];
        extract_keys_from_defline_sink(
            &p_def,
            &args.key_mode,
            args.case_insensitive,
            strip_lut,
            stopwords,
            &mut lower_scratch,
            &mut pair_scratch,
            &mut |k, h| {
                let lpos = push_cdb_kv_to_vec(&mut part.data_buf, k, p_start, rec_len)?;
                part.entries.push((h, lpos));
                part.bucket_counts[(h & 0xff) as usize] += 1;
                Ok(())
            },
        )?;
        part.num_records += 1;
    }

    // Aggregate totals, chunk offsets, and bucket counts
    let mut num_records: u64 = 0;
    let mut num_keys: u64 = 0;
    let mut bucket_counts = [0usize; 256];
    let mut chunk_data_starts = Vec::with_capacity(n_parts);
    let mut cur_pos: u64 = CDB_HEADER_BYTES as u64;
    for p in &parts {
        if cur_pos > u32::MAX as u64 {
            return Err("index size exceeds 4 GiB CDB 32-bit pointer limit".to_string());
        }
        chunk_data_starts.push(cur_pos as u32);
        cur_pos += p.data_buf.len() as u64;
        num_records += p.num_records;
        num_keys += p.entries.len() as u64;
        for (b, bc) in bucket_counts.iter_mut().enumerate() {
            *bc += p.bucket_counts[b];
        }
    }
    if cur_pos > u32::MAX as u64 {
        return Err("index size exceeds 4 GiB CDB 32-bit pointer limit".to_string());
    }
    if num_keys > u32::MAX as u64 {
        return Err("number of keys exceeds 32-bit CDB limit".to_string());
    }
    if num_records > u32::MAX as u64 {
        return Err("number of records exceeds 32-bit CDB limit".to_string());
    }
    let data_end = cur_pos;

    let mut header = [(0u32, 0u32); 256];
    let mut tbl_cursor = data_end;
    let mut bucket_byte_offs = [0usize; 256];
    let mut bucket_byte_lens = [0usize; 256];
    let mut bucket_starts = [0usize; 257];
    for b in 0..256 {
        if tbl_cursor > u32::MAX as u64 {
            return Err("index hash table exceeds 4 GiB CDB 32-bit pointer limit".to_string());
        }
        let slots = bucket_counts[b].saturating_mul(2);
        header[b] = (tbl_cursor as u32, slots as u32);
        bucket_byte_offs[b] = (tbl_cursor - data_end) as usize;
        let bytes = slots * 8;
        bucket_byte_lens[b] = bytes;
        tbl_cursor += bytes as u64;
        bucket_starts[b + 1] = bucket_starts[b] + bucket_counts[b];
    }
    let tables_bytes = (tbl_cursor - data_end) as usize;

    // Stream [header][data_bufs] to disk and free data_bufs BEFORE allocating hash tables
    let out_file = File::create(&args.output)
        .map_err(|e| format!("failed to create '{}': {e}", args.output))?;
    let mut bw = BufWriter::with_capacity(1024 * 1024, out_file);
    let mut hdr_bytes = [0u8; CDB_HEADER_BYTES];
    for (b, &(pos, len)) in header.iter().enumerate() {
        let o = b * 8;
        hdr_bytes[o..o + 4].copy_from_slice(&pos.to_le_bytes());
        hdr_bytes[o + 4..o + 8].copy_from_slice(&len.to_le_bytes());
    }
    bw.write_all(&hdr_bytes)
        .map_err(|e| format!("failed to write '{}': {e}", args.output))?;
    for p in &mut parts {
        if !p.data_buf.is_empty() {
            bw.write_all(&p.data_buf)
                .map_err(|e| format!("failed to write '{}': {e}", args.output))?;
        }
        p.data_buf = Vec::new();
    }

    // Scatter (hash, global_pos) into bucket_entries in parallel
    let mut chunk_bucket_offs = vec![[0usize; 256]; n_parts];
    for b in 0..256 {
        let mut off = bucket_starts[b];
        for c in 0..n_parts {
            chunk_bucket_offs[c][b] = off;
            off += parts[c].bucket_counts[b];
        }
    }
    let n_keys_usize = num_keys as usize;
    let mut bucket_entries: Vec<(u32, u32)> = Vec::with_capacity(n_keys_usize);
    #[allow(clippy::uninit_vec)]
    unsafe {
        bucket_entries.set_len(n_keys_usize);
    }
    let entries_ptr = bucket_entries.as_mut_ptr() as usize;
    std::thread::scope(|s| {
        for (c, part) in parts.iter().enumerate() {
            let sub = &part.entries;
            let base_pos = chunk_data_starts[c];
            let mut write_offs = chunk_bucket_offs[c];
            s.spawn(move || {
                let base = entries_ptr as *mut (u32, u32);
                for &(h, lpos) in sub {
                    let bk = (h & 0xff) as usize;
                    let widx = write_offs[bk];
                    write_offs[bk] = widx + 1;
                    unsafe {
                        *base.add(widx) = (h, base_pos + lpos);
                    }
                }
            });
        }
    });
    drop(parts);

    // Build 256 hash tables in parallel
    let mut tbl_buf: Vec<u8> = Vec::with_capacity(tables_bytes);
    #[allow(clippy::uninit_vec)]
    unsafe {
        tbl_buf.set_len(tables_bytes);
    }
    let b_per_t = 256_usize.div_ceil(nt);
    std::thread::scope(|s| {
        let mut rem_tbl = tbl_buf.as_mut_slice();
        let mut b0 = 0usize;
        while b0 < 256 {
            let b1 = (b0 + b_per_t).min(256);
            let off0 = bucket_byte_offs[b0];
            let off1 = if b1 < 256 {
                bucket_byte_offs[b1]
            } else {
                tables_bytes
            };
            let (my_tbl, rest) = rem_tbl.split_at_mut(off1 - off0);
            rem_tbl = rest;
            let entries_ref = &bucket_entries;
            let starts_ref = &bucket_starts;
            let offs_ref = &bucket_byte_offs;
            let lens_ref = &bucket_byte_lens;
            s.spawn(move || {
                let mut next_free = Vec::new();
                for b in b0..b1 {
                    let blen = lens_ref[b];
                    if blen == 0 {
                        continue;
                    }
                    let local_off = offs_ref[b] - off0;
                    let slice = &mut my_tbl[local_off..local_off + blen];
                    fill_hash_bucket(
                        slice,
                        &entries_ref[starts_ref[b]..starts_ref[b + 1]],
                        &mut next_free,
                    );
                }
            });
            b0 = b1;
        }
    });

    bw.write_all(&tbl_buf)
        .map_err(|e| format!("failed to write '{}': {e}", args.output))?;

    // Write CDBX trailer
    let db_name_bytes = args.input.as_bytes();
    bw.write_all(db_name_bytes)
        .map_err(|e| format!("failed to write '{}': {e}", args.output))?;
    let mut trailer_fixed = [0u8; 28];
    trailer_fixed[0..4].copy_from_slice(&(num_keys as u32).to_le_bytes());
    trailer_fixed[4..8].copy_from_slice(&(num_records as u32).to_le_bytes());
    trailer_fixed[8..16].copy_from_slice(&db_size.to_le_bytes());
    trailer_fixed[16..20].copy_from_slice(&idx_flags.to_le_bytes());
    trailer_fixed[20..24].copy_from_slice(&(db_name_bytes.len() as u32).to_le_bytes());
    trailer_fixed[24..28].copy_from_slice(CDBX_MAGIC);
    bw.write_all(&trailer_fixed)
        .map_err(|e| format!("failed to write '{}': {e}", args.output))?;
    bw.flush()
        .map_err(|e| format!("failed to flush '{}': {e}", args.output))?;
    Ok(num_records as u32)
}

pub fn run_cdbfasta(args: &FastaArgs) -> Result<(), String> {
    let stopwords = load_stopwords(args.stopwords_path.as_deref())?;
    let strip_lut = make_strip_lut(&args.strip_chars);

    let gpu: Option<CudaBackend> = match args.device {
        DeviceMode::Cpu => None,
        DeviceMode::Gpu => Some(CudaBackend::try_load()?),
        DeviceMode::Auto => CudaBackend::try_load().ok(),
    };

    let idx_flags = match args.key_mode {
        KeyMode::Default => IDX_FLAG_DEFAULT,
        KeyMode::Multi | KeyMode::NumKeys(_) | KeyMode::Fields(_) => IDX_FLAG_MULTIKEY,
        KeyMode::ShortcutOnly => IDX_FLAG_SHORTCUT_ONLY,
        KeyMode::FullAndShortcut | KeyMode::AccOnly | KeyMode::FullAndAcc => {
            IDX_FLAG_FULL_AND_SHORTCUT
        }
    };

    // Bounded-RSS streaming CPU path for standard single-byte delimiter FASTA (zero full-file mmap)
    if gpu.is_none() && !args.fastq && args.delim.len() == 1 {
        let file = File::open(&args.input)
            .map_err(|e| format!("Error: cannot open file {}: {e}", args.input))?;
        let meta = file
            .metadata()
            .map_err(|e| format!("Error: cannot stat file {}: {e}", args.input))?;
        if meta.is_dir() {
            return Err(format!(
                "Error: cannot open file {}: path is a directory",
                args.input
            ));
        }
        let db_size = meta.len();
        let nt = args.threads.clamp(1, 32);
        let num_records = if nt <= 1 || db_size < 262_144 {
            index_fasta_stream_1t(file, db_size, args.delim[0], args, idx_flags, &strip_lut, &stopwords)?
        } else {
            index_fasta_stream_mt(&file, db_size, args.delim[0], args, idx_flags, &strip_lut, &stopwords)?
        };
        eprintln!(
            "{num_records} entries from file {} were indexed in file {}",
            args.input, args.output
        );
        return Ok(());
    }

    let mmap = MmapFile::open(&args.input, true)
        .map_err(|e| format!("Error: cannot open file {}: {e}", args.input))?;
    let buf = mmap.as_slice();
    let db_size = buf.len() as u64;

    let (num_records, items, extra_keys) = if let Some(ref backend) = gpu {
        index_with_gpu(backend, buf, args, &strip_lut, &stopwords)?
    } else if args.fastq {
        index_fastq_cpu_fused(buf, args, &strip_lut, &stopwords)
    } else if args.delim.len() == 1 {
        index_fasta_cpu_fused(buf, args.delim[0], args, &strip_lut, &stopwords)
    } else {
        let starts = scan_fasta_starts_parallel(buf, &args.delim, args.threads, args.simd);
        let mut recs = Vec::with_capacity(starts.len());
        for i in 0..starts.len() {
            let end = if i + 1 < starts.len() {
                starts[i + 1]
            } else {
                buf.len() as u64
            };
            recs.push((starts[i], record_length(buf, starts[i], end)));
        }
        let (items, extra) =
            build_keys_cpu(buf, &recs, args.delim.len(), args, &strip_lut, &stopwords);
        (recs.len() as u32, items, extra)
    };

    write_cidx_parallel(
        &args.output,
        buf,
        &extra_keys,
        &items,
        &args.input,
        num_records,
        db_size,
        idx_flags,
        args.threads,
    )?;

    eprintln!(
        "{num_records} entries from file {} were indexed in file {}",
        args.input, args.output
    );
    Ok(())
}
