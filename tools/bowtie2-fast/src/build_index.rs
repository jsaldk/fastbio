use crate::cli::BuildConfig;
use crate::index::RefFragment;
use flate2::read::MultiGzDecoder;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::thread;

struct RefRecord {
    off: u32,
    len: u32,
    first: u8,
}

struct ParsedRef {
    names: Vec<String>,
    plen: Vec<u32>,
    rstarts: Vec<RefFragment>,
    records: Vec<RefRecord>,
    joined: Vec<u8>, // 0=A, 1=C, 2=G, 3=T
}

fn open_maybe_gz(path: &Path) -> Result<Box<dyn Read>, String> {
    let f = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let is_gz = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.eq_ignore_ascii_case("gz"))
        .unwrap_or(false);
    if is_gz {
        Ok(Box::new(MultiGzDecoder::new(f)))
    } else {
        Ok(Box::new(f))
    }
}

fn parse_fasta_inputs(inputs: &[std::path::PathBuf]) -> Result<ParsedRef, String> {
    let mut names = Vec::new();
    let mut plen = Vec::new();
    let mut rstarts = Vec::new();
    let mut records = Vec::new();
    let mut joined = Vec::new();

    let mut cur_name: Option<String> = None;
    let mut cur_seq_len: u32 = 0;
    let mut cur_first = true;
    let mut ambig_run: u32 = 0;
    let mut acgt_run: u32 = 0;
    let mut cur_frag_ref_off: u32 = 0;
    let mut cur_frag_joined_off: u32 = 0;

    let flush_seq = |cur_name: &mut Option<String>,
                     cur_seq_len: &mut u32,
                     cur_first: &mut bool,
                     ambig_run: &mut u32,
                     acgt_run: &mut u32,
                     cur_frag_ref_off: &mut u32,
                     cur_frag_joined_off: &mut u32,
                     names: &mut Vec<String>,
                     plen: &mut Vec<u32>,
                     rstarts: &mut Vec<RefFragment>,
                     records: &mut Vec<RefRecord>| {
        if let Some(name) = cur_name.take() {
            let ref_idx = names.len() as u32;
            if *acgt_run > 0 {
                records.push(RefRecord {
                    off: *ambig_run,
                    len: *acgt_run,
                    first: if *cur_first { 1 } else { 0 },
                });
                rstarts.push(RefFragment {
                    joined_off: *cur_frag_joined_off,
                    ref_idx,
                    ref_off: *cur_frag_ref_off,
                });
                *cur_first = false;
                *ambig_run = 0;
                *acgt_run = 0;
            } else if *ambig_run > 0 || *cur_first {
                records.push(RefRecord {
                    off: *ambig_run,
                    len: 0,
                    first: if *cur_first { 1 } else { 0 },
                });
                *cur_first = false;
                *ambig_run = 0;
            }
            names.push(name);
            plen.push(*cur_seq_len);
            *cur_seq_len = 0;
        }
    };

    for path in inputs {
        let reader = open_maybe_gz(path)?;
        let mut br = BufReader::with_capacity(1 << 20, reader);
        let mut line = Vec::with_capacity(1024);
        loop {
            line.clear();
            let n = br
                .read_until(b'\n', &mut line)
                .map_err(|e| format!("read error in {}: {e}", path.display()))?;
            if n == 0 {
                break;
            }
            while line.last().map(|&b| b == b'\n' || b == b'\r').unwrap_or(false) {
                line.pop();
            }
            if line.is_empty() {
                continue;
            }
            if line[0] == b'>' {
                flush_seq(
                    &mut cur_name,
                    &mut cur_seq_len,
                    &mut cur_first,
                    &mut ambig_run,
                    &mut acgt_run,
                    &mut cur_frag_ref_off,
                    &mut cur_frag_joined_off,
                    &mut names,
                    &mut plen,
                    &mut rstarts,
                    &mut records,
                );
                cur_name = Some(String::from_utf8_lossy(&line[1..]).trim().to_string());
                cur_seq_len = 0;
                cur_first = true;
                ambig_run = 0;
                acgt_run = 0;
            } else {
                let ref_idx = names.len() as u32;
                for &b in &line {
                    if b.is_ascii_whitespace() {
                        continue;
                    }
                    let code = match b {
                        b'A' | b'a' => 0u8,
                        b'C' | b'c' => 1u8,
                        b'G' | b'g' => 2u8,
                        b'T' | b't' => 3u8,
                        _ => 4u8,
                    };
                    if code < 4 {
                        if acgt_run == 0 {
                            cur_frag_ref_off = cur_seq_len;
                            cur_frag_joined_off = joined.len() as u32;
                        }
                        joined.push(code);
                        acgt_run += 1;
                    } else {
                        if acgt_run > 0 {
                            records.push(RefRecord {
                                off: ambig_run,
                                len: acgt_run,
                                first: if cur_first { 1 } else { 0 },
                            });
                            rstarts.push(RefFragment {
                                joined_off: cur_frag_joined_off,
                                ref_idx,
                                ref_off: cur_frag_ref_off,
                            });
                            cur_first = false;
                            ambig_run = 0;
                            acgt_run = 0;
                        }
                        ambig_run += 1;
                    }
                    cur_seq_len += 1;
                }
            }
        }
    }

    flush_seq(
        &mut cur_name,
        &mut cur_seq_len,
        &mut cur_first,
        &mut ambig_run,
        &mut acgt_run,
        &mut cur_frag_ref_off,
        &mut cur_frag_joined_off,
        &mut names,
        &mut plen,
        &mut rstarts,
        &mut records,
    );

    if joined.is_empty() {
        return Err("reference FASTA contains no A/C/G/T bases".to_string());
    }
    if joined.len() >= (u32::MAX as usize - 16) {
        return Err("reference exceeds 32-bit small .bt2 index limit".to_string());
    }
    Ok(ParsedRef {
        names,
        plen,
        rstarts,
        records,
        joined,
    })
}

/// Exact suffix comparison under Bowtie 2's alphabet order `A(0) < C(1) < G(2) < T(3) < $(4)`.
#[inline]
fn cmp_suffix_dollar_gt_t(text: &[u8], a: usize, b: usize, mut off: usize) -> std::cmp::Ordering {
    if a == b {
        return std::cmp::Ordering::Equal;
    }
    let n = text.len();
    // Compare 8 bytes at a time while both are in-bounds
    while a + off + 8 <= n && b + off + 8 <= n {
        let va = u64::from_be_bytes(text[a + off..a + off + 8].try_into().unwrap());
        let vb = u64::from_be_bytes(text[b + off..b + off + 8].try_into().unwrap());
        if va != vb {
            return va.cmp(&vb);
        }
        off += 8;
    }
    loop {
        let ca = if a + off < n { text[a + off] } else { 4 };
        let cb = if b + off < n { text[b + off] } else { 4 };
        if ca != cb {
            return ca.cmp(&cb);
        }
        if ca == 4 {
            return std::cmp::Ordering::Equal;
        }
        off += 1;
    }
}

/// Pack 2-bit DNA sequence into big-endian `u64` words (32 bases/word, MSB = earliest base)
/// padded at the end with `3` (T) so any 32-base or 10-base slice extracts in 2 instructions.
fn build_packed_2bit_be(text: &[u8]) -> Vec<u64> {
    let n = text.len();
    let n_words = n.div_ceil(32) + 2;
    let mut words = vec![u64::MAX; n_words]; // filled with 11 (T=3)
    let mut w_idx = 0usize;
    let mut i = 0usize;
    while i + 32 <= n {
        let mut w = 0u64;
        for j in 0..32 {
            w = (w << 2) | (text[i + j] as u64);
        }
        words[w_idx] = w;
        w_idx += 1;
        i += 32;
    }
    if i < n {
        let mut w = 0u64;
        for j in 0..32 {
            let b = if i + j < n { text[i + j] as u64 } else { 3u64 };
            w = (w << 2) | b;
        }
        words[w_idx] = w;
    }
    words
}

/// Extract 32 bases starting at `start` as a `u64` (MSB = first base), padded with T=3 past end.
#[inline(always)]
fn extract_32_packed(packed: &[u64], start: usize) -> u64 {
    let w = start >> 5;
    let bit_off = (start & 31) << 1;
    if bit_off == 0 {
        unsafe { *packed.get_unchecked(w) }
    } else {
        let hi = unsafe { *packed.get_unchecked(w) };
        let lo = unsafe { *packed.get_unchecked(w + 1) };
        (hi << bit_off) | (lo >> (64 - bit_off))
    }
}

/// Extract `k` bases (`k <= 32`) starting at `start` from `packed` in O(1).
#[inline(always)]
fn extract_k_packed(packed: &[u64], start: usize, k: usize) -> usize {
    (extract_32_packed(packed, start) >> (64 - 2 * k)) as usize
}

/// Build exact suffix array of `text` + `$` under `A < C < G < T < $` using TLB-friendly
/// 2-level radix bucketing (256 coarse 4-mer buckets -> parallel 256-way sub-bucketing in L2 cache
/// -> 32-bp u64 prefix key sort + exact tie-breaker).
fn build_sa_parallel(text: &[u8], packed: &[u64], threads: usize) -> Vec<u32> {
    let n = text.len();
    let sa_len = n + 1;
    const COARSE: usize = 256; // 4^4 -> zero TLB thrashing!

    // Pass 1: count 256 coarse 4-mer buckets
    let mut c_counts = [0usize; COARSE];
    if n >= 4 {
        let mut code: usize = 0;
        for &b in &text[..4] {
            code = (code << 2) | (b as usize);
        }
        c_counts[code] += 1;
        for i in 1..=(n - 4) {
            code = ((code << 2) & 0xFF) | (unsafe { *text.get_unchecked(i + 3) } as usize);
            c_counts[code] += 1;
        }
        for i in (n - 3)..=n {
            c_counts[extract_k_packed(packed, i, 4)] += 1;
        }
    } else {
        for i in 0..=n {
            c_counts[extract_k_packed(packed, i, 4)] += 1;
        }
    }

    let mut c_offs = [0usize; COARSE + 1];
    let mut sum = 0usize;
    for b in 0..COARSE {
        c_offs[b] = sum;
        sum += c_counts[b];
    }
    c_offs[COARSE] = sum;

    // Pass 2: scatter into 256 coarse buckets (only 256 active write streams -> L1/L2 TLB resident!)
    let mut sa = vec![0u32; sa_len];
    let mut wpos = [0usize; COARSE];
    wpos.copy_from_slice(&c_offs[..COARSE]);
    if n >= 4 {
        let mut code: usize = 0;
        for &b in &text[..4] {
            code = (code << 2) | (b as usize);
        }
        sa[wpos[code]] = 0;
        wpos[code] += 1;
        for i in 1..=(n - 4) {
            code = ((code << 2) & 0xFF) | (unsafe { *text.get_unchecked(i + 3) } as usize);
            unsafe {
                *sa.get_unchecked_mut(wpos[code]) = i as u32;
            }
            wpos[code] += 1;
        }
        for i in (n - 3)..=n {
            let c = extract_k_packed(packed, i, 4);
            sa[wpos[c]] = i as u32;
            wpos[c] += 1;
        }
    } else {
        for i in 0..=n {
            let c = extract_k_packed(packed, i, 4);
            sa[wpos[c]] = i as u32;
            wpos[c] += 1;
        }
    }

    // Pass 3: in parallel across threads, refine each coarse bucket into 256 L1-sized sub-buckets
    // (on bases 4..8) and sort each sub-bucket by its 32-bp packed u64 key (bases 8..40)!
    let n_threads = threads.clamp(1, 32);
    let per_thread = COARSE.div_ceil(n_threads);

    let mut slices: Vec<(usize, usize, &mut [u32])> = Vec::with_capacity(n_threads);
    let mut rem = sa.as_mut_slice();
    for t in 0..n_threads {
        let b_start = t * per_thread;
        if b_start >= COARSE {
            break;
        }
        let b_end = (b_start + per_thread).min(COARSE);
        let len = c_offs[b_end] - c_offs[b_start];
        let (head, tail) = rem.split_at_mut(len);
        rem = tail;
        slices.push((b_start, b_end, head));
    }

    let c_offs_ref = &c_offs;
    thread::scope(|s| {
        for (b_start, b_end, chunk_sa) in slices {
            s.spawn(move || {
                let base_off = c_offs_ref[b_start];
                let mut pairs: Vec<(u64, u32)> = Vec::new();
                let mut sub_buf: Vec<u32> = Vec::new();
                for cb in b_start..b_end {
                    let clo = c_offs_ref[cb] - base_off;
                    let chi = c_offs_ref[cb + 1] - base_off;
                    let clen = chi - clo;
                    if clen <= 1 {
                        continue;
                    }
                    let cslice = &mut chunk_sa[clo..chi];

                    // Sub-bucket into 256 buckets by bases 4..8 (fits in L2 cache!)
                    let mut scount = [0usize; 256];
                    for &pos in cslice.iter() {
                        let p = pos as usize;
                        let sb = if p + 4 <= n {
                            extract_k_packed(packed, p + 4, 4)
                        } else {
                            255
                        };
                        scount[sb] += 1;
                    }
                    let mut soffs = [0usize; 257];
                    let mut ssum = 0usize;
                    for sb in 0..256 {
                        soffs[sb] = ssum;
                        ssum += scount[sb];
                    }
                    soffs[256] = ssum;

                    sub_buf.resize(clen, 0);
                    let mut sw = [0usize; 256];
                    sw.copy_from_slice(&soffs[..256]);
                    for &pos in cslice.iter() {
                        let p = pos as usize;
                        let sb = if p + 4 <= n {
                            extract_k_packed(packed, p + 4, 4)
                        } else {
                            255
                        };
                        sub_buf[sw[sb]] = pos;
                        sw[sb] += 1;
                    }

                    // Sort each L1-sized sub-bucket by 32-bp u64 key
                    for sb in 0..256 {
                        let slo = soffs[sb];
                        let shi = soffs[sb + 1];
                        let blen = shi - slo;
                        if blen == 0 {
                            continue;
                        }
                        if blen == 1 {
                            cslice[slo] = sub_buf[slo];
                            continue;
                        }
                        pairs.clear();
                        pairs.reserve(blen);
                        let mut has_tail = false;
                        for &pos in &sub_buf[slo..shi] {
                            let p = pos as usize;
                            if p + 40 > n {
                                has_tail = true;
                            }
                            let key = if p + 8 <= n {
                                extract_32_packed(packed, p + 8)
                            } else {
                                u64::MAX
                            };
                            pairs.push((key, pos));
                        }
                        pairs.sort_unstable_by_key(|&(k, _)| k);

                        let mut idx = 0;
                        while idx < blen {
                            let k0 = pairs[idx].0;
                            let mut end = idx + 1;
                            while end < blen && pairs[end].0 == k0 {
                                end += 1;
                            }
                            if end - idx > 1 {
                                pairs[idx..end].sort_unstable_by(|&(_, a), &(_, b)| {
                                    let start_off =
                                        if (a as usize + 40 <= n) && (b as usize + 40 <= n) {
                                            40
                                        } else {
                                            0
                                        };
                                    cmp_suffix_dollar_gt_t(text, a as usize, b as usize, start_off)
                                });
                            }
                            idx = end;
                        }
                        for i in 0..blen {
                            cslice[slo + i] = pairs[i].1;
                        }
                        if has_tail {
                            cslice[slo..shi].sort_unstable_by(|&a, &b| {
                                cmp_suffix_dollar_gt_t(text, a as usize, b as usize, 0)
                            });
                        }
                    }
                }
            });
        }
    });

    sa
}

fn write_u32_le<W: Write>(w: &mut W, v: u32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes())
        .map_err(|e| format!("write error: {e}"))
}

#[allow(clippy::too_many_arguments)]
fn build_and_write_ebwt(
    text: &[u8],
    parsed: &ParsedRef,
    path1: &str,
    path2: &str,
    off_rate: u32,
    ftab_chars: u32,
    is_rev: bool,
    threads: usize,
) -> Result<(), String> {
    let n = text.len();
    let bwt_len = n + 1;
    let packed = build_packed_2bit_be(text);
    let sa = build_sa_parallel(text, &packed, threads);

    let line_rate: u32 = 6;
    let lines_per_side: u32 = 2;
    let side_bwt_len: usize = 192;
    let num_sides = bwt_len.div_ceil(side_bwt_len);

    // Build BWT sides (64 bytes each), z_off, fchr, and sampled SA offs
    let mut ebwt_bytes = vec![0u8; num_sides * 64];
    let mut counts = [0u32; 4];
    let mut z_off = 0u32;

    let step = 1usize << off_rate;
    let offs_len = bwt_len.div_ceil(step);
    let mut offs = Vec::with_capacity(offs_len);

    for side in 0..num_sides {
        let base = side * 64;
        for (c, &cnt) in counts.iter().enumerate() {
            let o = base + 48 + c * 4;
            ebwt_bytes[o..o + 4].copy_from_slice(&cnt.to_le_bytes());
        }
        let row_start = side * side_bwt_len;
        let row_end = (row_start + side_bwt_len).min(bwt_len);
        let mut pack_byte = 0u8;
        let mut pack_shift = 0u32;
        let mut byte_idx = base;
        for (row, &sa_u32) in sa.iter().enumerate().take(row_end).skip(row_start) {
            let sa_val = sa_u32 as usize;
            if (row & (step - 1)) == 0 {
                offs.push(sa_u32);
            }
            let bwt_c = if sa_val == 0 {
                z_off = row as u32;
                4u8
            } else {
                unsafe { *text.get_unchecked(sa_val - 1) }
            };
            if bwt_c < 4 {
                counts[bwt_c as usize] += 1;
                pack_byte |= bwt_c << pack_shift;
            }
            pack_shift += 2;
            if pack_shift == 8 {
                ebwt_bytes[byte_idx] = pack_byte;
                byte_idx += 1;
                pack_byte = 0;
                pack_shift = 0;
            }
        }
        if pack_shift != 0 {
            ebwt_bytes[byte_idx] = pack_byte;
        }
    }

    let mut fchr = [0u32; 5];
    fchr[0] = 0;
    fchr[1] = counts[0];
    fchr[2] = fchr[1] + counts[1];
    fchr[3] = fchr[2] + counts[2];
    fchr[4] = fchr[3] + counts[3];

    // Build ftab + eftab using O(1) packed k-mer extraction (no 10-step loop, no wasted allocs)
    let k = ftab_chars as usize;
    let ftab_len = (1usize << (2 * k)) + 1;
    let mut ftab = vec![0u32; ftab_len];
    let mut eftab = vec![0u32; 2 * k];

    let mut cur_kmer: usize = 0;
    let mut e_idx: usize = 0;
    let mut row: usize = 0;

    while row < bwt_len {
        let pos = sa[row] as usize;
        if pos + k <= n {
            let code = extract_k_packed(&packed, pos, k);
            while cur_kmer <= code {
                ftab[cur_kmer] = row as u32;
                cur_kmer += 1;
            }
            row += 1;
            while row < bwt_len {
                let p2 = sa[row] as usize;
                if p2 + k <= n && extract_k_packed(&packed, p2, k) == code {
                    row += 1;
                } else {
                    break;
                }
            }
        } else {
            let gap_lo = row as u32;
            while row < bwt_len && (sa[row] as usize + k > n) {
                row += 1;
            }
            let gap_hi = row as u32;
            let next_code = if row < bwt_len {
                extract_k_packed(&packed, sa[row] as usize, k)
            } else {
                ftab_len - 1
            };
            while cur_kmer < next_code {
                ftab[cur_kmer] = gap_lo;
                cur_kmer += 1;
            }
            eftab[e_idx * 2] = gap_lo;
            eftab[e_idx * 2 + 1] = gap_hi;
            ftab[next_code] = (-(e_idx as i32) - 1) as u32;
            e_idx += 1;
            cur_kmer = next_code + 1;
            if row < bwt_len {
                let c_first = extract_k_packed(&packed, sa[row] as usize, k);
                row += 1;
                while row < bwt_len {
                    let p2 = sa[row] as usize;
                    if p2 + k <= n && extract_k_packed(&packed, p2, k) == c_first {
                        row += 1;
                    } else {
                        break;
                    }
                }
            }
        }
    }
    while cur_kmer < ftab_len {
        ftab[cur_kmer] = bwt_len as u32;
        cur_kmer += 1;
    }

    // Write .1.bt2 (or .rev.1.bt2)
    let f1 = File::create(path1).map_err(|e| format!("cannot create {path1}: {e}"))?;
    let mut w1 = BufWriter::with_capacity(1 << 20, f1);

    let flags: i32 = if is_rev { -5 } else { -1 };
    write_u32_le(&mut w1, 1)?;
    write_u32_le(&mut w1, n as u32)?;
    write_u32_le(&mut w1, line_rate)?;
    write_u32_le(&mut w1, lines_per_side)?;
    write_u32_le(&mut w1, off_rate)?;
    write_u32_le(&mut w1, ftab_chars)?;
    write_u32_le(&mut w1, flags as u32)?;

    write_u32_le(&mut w1, parsed.plen.len() as u32)?;
    for &p in &parsed.plen {
        write_u32_le(&mut w1, p)?;
    }
    write_u32_le(&mut w1, parsed.rstarts.len() as u32)?;
    for frag in &parsed.rstarts {
        write_u32_le(&mut w1, frag.joined_off)?;
        write_u32_le(&mut w1, frag.ref_idx)?;
        write_u32_le(&mut w1, frag.ref_off)?;
    }

    w1.write_all(&ebwt_bytes)
        .map_err(|e| format!("write error: {e}"))?;
    write_u32_le(&mut w1, z_off)?;
    for &c in &fchr {
        write_u32_le(&mut w1, c)?;
    }
    // Bulk-write ftab as little-endian bytes
    #[cfg(target_endian = "little")]
    {
        let ftab_bytes = unsafe {
            std::slice::from_raw_parts(ftab.as_ptr() as *const u8, ftab.len() * 4)
        };
        w1.write_all(ftab_bytes)
            .map_err(|e| format!("write error: {e}"))?;
    }
    #[cfg(not(target_endian = "little"))]
    for &v in &ftab {
        write_u32_le(&mut w1, v)?;
    }
    for &v in &eftab {
        write_u32_le(&mut w1, v)?;
    }
    for name in &parsed.names {
        w1.write_all(name.as_bytes())
            .map_err(|e| format!("write error: {e}"))?;
        w1.write_all(b"\n")
            .map_err(|e| format!("write error: {e}"))?;
    }
    w1.write_all(&[0u8])
        .map_err(|e| format!("write error: {e}"))?;
    w1.flush().map_err(|e| format!("flush error: {e}"))?;

    // Write .2.bt2 (or .rev.2.bt2)
    let f2 = File::create(path2).map_err(|e| format!("cannot create {path2}: {e}"))?;
    let mut w2 = BufWriter::with_capacity(1 << 20, f2);
    write_u32_le(&mut w2, 1)?;
    #[cfg(target_endian = "little")]
    {
        let offs_bytes = unsafe {
            std::slice::from_raw_parts(offs.as_ptr() as *const u8, offs.len() * 4)
        };
        w2.write_all(offs_bytes)
            .map_err(|e| format!("write error: {e}"))?;
    }
    #[cfg(not(target_endian = "little"))]
    for &o in &offs {
        write_u32_le(&mut w2, o)?;
    }
    w2.flush().map_err(|e| format!("flush error: {e}"))?;
    Ok(())
}

fn write_ref_files(parsed: &ParsedRef, prefix: &str) -> Result<(), String> {
    let p3 = format!("{prefix}.3.bt2");
    let f3 = File::create(&p3).map_err(|e| format!("cannot create {p3}: {e}"))?;
    let mut w3 = BufWriter::new(f3);
    write_u32_le(&mut w3, 1)?;
    write_u32_le(&mut w3, parsed.records.len() as u32)?;
    for rec in &parsed.records {
        write_u32_le(&mut w3, rec.off)?;
        write_u32_le(&mut w3, rec.len)?;
        w3.write_all(&[rec.first])
            .map_err(|e| format!("write error: {e}"))?;
    }
    w3.flush().map_err(|e| format!("flush error: {e}"))?;

    let p4 = format!("{prefix}.4.bt2");
    let f4 = File::create(&p4).map_err(|e| format!("cannot create {p4}: {e}"))?;
    let mut w4 = BufWriter::with_capacity(1 << 20, f4);
    let mut packed = Vec::with_capacity(parsed.joined.len().div_ceil(4));
    let mut chunks = parsed.joined.chunks_exact(4);
    for c in &mut chunks {
        packed.push(c[0] | (c[1] << 2) | (c[2] << 4) | (c[3] << 6));
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut b = 0u8;
        for (j, &v) in rem.iter().enumerate() {
            b |= v << (j * 2);
        }
        packed.push(b);
    }
    w4.write_all(&packed)
        .map_err(|e| format!("write error: {e}"))?;
    w4.flush().map_err(|e| format!("flush error: {e}"))?;
    Ok(())
}

pub fn run_build(cfg: &BuildConfig) -> Result<(), String> {
    let parsed = parse_fasta_inputs(&cfg.inputs)?;
    write_ref_files(&parsed, &cfg.output_prefix)?;

    let mut rev_text = parsed.joined.clone();
    rev_text.reverse();

    let p1 = format!("{}.1.bt2", cfg.output_prefix);
    let p2 = format!("{}.2.bt2", cfg.output_prefix);
    let pr1 = format!("{}.rev.1.bt2", cfg.output_prefix);
    let pr2 = format!("{}.rev.2.bt2", cfg.output_prefix);

    if cfg.threads >= 2 {
        let t_fwd = cfg.threads / 2;
        let t_rev = cfg.threads - t_fwd;
        let (res_f, res_r) = thread::scope(|s| {
            let h1 = s.spawn(|| {
                build_and_write_ebwt(
                    &parsed.joined,
                    &parsed,
                    &p1,
                    &p2,
                    cfg.off_rate,
                    cfg.ftab_chars,
                    false,
                    t_fwd,
                )
            });
            let h2 = s.spawn(|| {
                build_and_write_ebwt(
                    &rev_text,
                    &parsed,
                    &pr1,
                    &pr2,
                    cfg.off_rate,
                    cfg.ftab_chars,
                    true,
                    t_rev,
                )
            });
            (h1.join().unwrap(), h2.join().unwrap())
        });
        res_f?;
        res_r?;
    } else {
        build_and_write_ebwt(
            &parsed.joined,
            &parsed,
            &p1,
            &p2,
            cfg.off_rate,
            cfg.ftab_chars,
            false,
            1,
        )?;
        build_and_write_ebwt(
            &rev_text,
            &parsed,
            &pr1,
            &pr2,
            cfg.off_rate,
            cfg.ftab_chars,
            true,
            1,
        )?;
    }

    if !cfg.quiet {
        eprintln!(
            "Built Bowtie 2 index '{}' ({} contigs, {} non-N bases)",
            cfg.output_prefix,
            parsed.names.len(),
            parsed.joined.len()
        );
    }
    Ok(())
}
