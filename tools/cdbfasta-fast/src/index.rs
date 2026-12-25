use crate::cdb::{
    cdb_hash, cdb_hash_lower, write_cidx_parallel, CdbKeyItem, IDX_FLAG_DEFAULT,
    IDX_FLAG_FULL_AND_SHORTCUT, IDX_FLAG_MULTIKEY, IDX_FLAG_SHORTCUT_ONLY, KEY_FLAG_FROM_EXTRA,
    KEY_FLAG_LOWER_FROM_SRC,
};
use crate::cli::{DeviceMode, FastaArgs, KeyMode};
use crate::gpu::CudaBackend;
use crate::mmap::MmapFile;
use crate::simd::{find_byte, scan_fasta_starts, scan_newlines, SimdMode};
use std::collections::HashSet;
use std::fs;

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

pub fn run_cdbfasta(args: &FastaArgs) -> Result<(), String> {
    let stopwords = load_stopwords(args.stopwords_path.as_deref())?;
    let strip_lut = make_strip_lut(&args.strip_chars);

    let gpu: Option<CudaBackend> = match args.device {
        DeviceMode::Cpu => None,
        DeviceMode::Gpu => Some(CudaBackend::try_load()?),
        DeviceMode::Auto => CudaBackend::try_load().ok(),
    };

    let mmap = MmapFile::open(&args.input, true)
        .map_err(|e| format!("Error: cannot open file {}: {e}", args.input))?;
    let buf = mmap.as_slice();
    let db_size = buf.len() as u64;

    let idx_flags = match args.key_mode {
        KeyMode::Default => IDX_FLAG_DEFAULT,
        KeyMode::Multi | KeyMode::NumKeys(_) | KeyMode::Fields(_) => IDX_FLAG_MULTIKEY,
        KeyMode::ShortcutOnly => IDX_FLAG_SHORTCUT_ONLY,
        KeyMode::FullAndShortcut | KeyMode::AccOnly | KeyMode::FullAndAcc => {
            IDX_FLAG_FULL_AND_SHORTCUT
        }
    };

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
