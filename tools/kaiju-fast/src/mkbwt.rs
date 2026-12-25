// Copyright (c) 2026 jsaldk
// Licensed under GPL-3.0-or-later
//
// Parallel suffix array & BWT builder producing 100% stock-Kaiju-compatible .bwt and .sa files.

use crate::fmi::build_translation_table;
use memchr::memchr;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

pub struct MkbwtArgs {
    pub in_filename: Option<String>,
    pub out_filename: String,
    pub alphabet_spec: String,
    pub n_threads: usize,
    pub checkpoint: u32,
    pub case_sens: bool,
    pub rev_comp: bool,
    pub term: u8,
    pub rev_sort: bool,
}

fn resolve_alphabet(spec: &str, term: u8) -> Vec<u8> {
    let mut a = Vec::new();
    a.push(if term == 0 { b'*' } else { term });
    match spec {
        "DNA" => a.extend_from_slice(b"ACGTN"),
        "RNA" => a.extend_from_slice(b"ACGUN"),
        "protein" => a.extend_from_slice(b"ACDEFGHIKLMNPQRSTVWYX"),
        other => a.extend_from_slice(other.as_bytes()),
    }
    a
}

fn dna_complement_table(alphabet: &[u8], trans: &[u8; 128]) -> [u8; 128] {
    let mut rev = [0u8; 128];
    for (i, slot) in rev.iter_mut().enumerate() {
        *slot = i as u8;
    }
    for (idx, &ch) in alphabet.iter().enumerate() {
        let comp = match ch {
            b'a' => b't',
            b'A' => b'T',
            b't' => b'a',
            b'T' => b'A',
            b'c' => b'g',
            b'C' => b'G',
            b'g' => b'c',
            b'G' => b'C',
            other => other,
        };
        if idx < 128 && (comp as usize) < 128 {
            rev[idx] = trans[comp as usize];
        }
    }
    rev
}

struct SeqMeta {
    id: String,
    start: usize, // offset in `text`
    len: usize,
    term_order: u32,
    sort_order: u32,
}

fn bits_needed(k: usize) -> u32 {
    if k == 0 {
        0
    } else {
        usize::BITS - k.leading_zeros()
    }
}

fn read_fasta_sequences(
    reader: &mut dyn Read,
    trans: &[u8; 128],
    rev_comp: Option<&[u8; 128]>,
) -> Result<(Vec<u8>, Vec<SeqMeta>), String> {
    let mut br = BufReader::with_capacity(4 * 1024 * 1024, reader);
    let mut raw = Vec::new();
    br.read_to_end(&mut raw)
        .map_err(|e| format!("mkbwt: error reading input: {}", e))?;

    let mut text: Vec<u8> = Vec::with_capacity(raw.len() + 64);
    let mut seqs: Vec<SeqMeta> = Vec::new();

    // Leading sentinel 0 byte so text[pos - 1] is always valid (and == 0 at start of first seq)
    text.push(0);

    let mut p = 0usize;
    let n = raw.len();
    // Advance to first '>'
    while p < n && raw[p] != b'>' {
        p += 1;
    }
    if p >= n {
        return Err("mkbwt: no FASTA sequences found".to_string());
    }

    while p < n {
        // Expect '>'
        p += 1;
        let line_end = match memchr(b'\n', &raw[p..]) {
            Some(off) => p + off,
            None => n,
        };
        let mut id_end = line_end;
        if id_end > p && raw[id_end - 1] == b'\r' {
            id_end -= 1;
        }
        // Match stock readFasta.c: truncate ID at first blank (space/tab)
        let mut tok_end = p;
        while tok_end < id_end && raw[tok_end] != b' ' && raw[tok_end] != b'\t' {
            tok_end += 1;
        }
        let id = String::from_utf8_lossy(&raw[p..tok_end]).into_owned();
        p = if line_end < n { line_end + 1 } else { n };

        let seq_start = text.len();
        while p < n {
            if raw[p] == b'>' {
                break;
            }
            let l_end = match memchr(b'\n', &raw[p..]) {
                Some(off) => p + off,
                None => n,
            };
            for &b in &raw[p..l_end] {
                if b < 128 {
                    let t = trans[b as usize];
                    if t != 0xFF {
                        text.push(t);
                    }
                }
            }
            p = if l_end < n { l_end + 1 } else { n };
        }
        let seq_len = text.len() - seq_start;
        text.push(0); // separator sentinel
        seqs.push(SeqMeta {
            id,
            start: seq_start,
            len: seq_len,
            term_order: 0,
            sort_order: 0,
        });
    }

    if let Some(rc_tab) = rev_comp {
        let orig_n = seqs.len();
        seqs.reserve(orig_n);
        for i in 0..orig_n {
            let s_start = seqs[i].start;
            let s_len = seqs[i].len;
            let rc_start = text.len();
            text.reserve(s_len + 1);
            for k in (0..s_len).rev() {
                let sym = text[s_start + k];
                text.push(rc_tab[sym as usize]);
            }
            text.push(0);
            let id = seqs[i].id.clone();
            seqs.push(SeqMeta {
                id,
                start: rc_start,
                len: s_len,
                term_order: 0,
                sort_order: 0,
            });
        }
    }

    // Add 16 zero padding bytes at the end so 8-byte u64 comparisons never go out of bounds!
    text.resize(text.len() + 16, 0);
    Ok((text, seqs))
}

#[inline]
fn cmp_zero_terminated(text: &[u8], a: usize, b: usize) -> Ordering {
    let mut pa = a;
    let mut pb = b;
    loop {
        let wa = u64::from_be_bytes(text[pa..pa + 8].try_into().unwrap());
        let wb = u64::from_be_bytes(text[pb..pb + 8].try_into().unwrap());
        // Check if either word contains a zero byte before comparing
        let za = wa.wrapping_sub(0x0101_0101_0101_0101) & !wa & 0x8080_8080_8080_8080;
        let zb = wb.wrapping_sub(0x0101_0101_0101_0101) & !wb & 0x8080_8080_8080_8080;
        if wa != wb {
            // Since 0 < 1..alen-1 and big-endian puts earlier bytes in higher bits,
            // the FIRST differing byte determines the order — even if one of them is 0!
            // ONLY if both had a 0 BEFORE the differing byte would they already be equal!
            if (za | zb) == 0 {
                return wa.cmp(&wb);
            }
            // Fall through to byte loop for this 8-byte chunk
            for k in 0..8 {
                let ca = text[pa + k];
                let cb = text[pb + k];
                if ca != cb {
                    return ca.cmp(&cb);
                }
                if ca == 0 {
                    return Ordering::Equal;
                }
            }
        } else if za != 0 {
            // Identical words containing a zero byte -> strings ended identically!
            return Ordering::Equal;
        }
        pa += 8;
        pb += 8;
    }
}

#[inline]
fn cmp_reverse_seq(text: &[u8], end_a: usize, end_b: usize) -> Ordering {
    let mut pa = end_a;
    let mut pb = end_b;
    loop {
        let ca = text[pa];
        let cb = text[pb];
        if ca != cb {
            return ca.cmp(&cb);
        }
        if ca == 0 {
            return Ordering::Equal;
        }
        pa -= 1;
        pb -= 1;
    }
}

#[inline]
fn bucket_jump(b: usize, wlen: usize, alen: usize) -> usize {
    if wlen == 3 {
        let c0 = b / (alen * alen);
        let rem = b % (alen * alen);
        let c1 = rem / alen;
        let c2 = rem % alen;
        if c0 == 0 {
            0
        } else if c1 == 0 {
            1
        } else if c2 == 0 {
            2
        } else {
            3
        }
    } else {
        let c0 = b / alen;
        let c1 = b % alen;
        if c0 == 0 {
            0
        } else if c1 == 0 {
            1
        } else {
            2
        }
    }
}

/// Find sequence index owning `pos` in `text` via binary search on sorted `seq_starts`.
#[inline]
fn find_seq_idx(seq_starts: &[usize], pos: usize) -> usize {
    match seq_starts.binary_search(&pos) {
        Ok(i) => i,
        Err(i) => i - 1,
    }
}

pub fn run_mkbwt(args: &MkbwtArgs) -> Result<(), String> {
    let alphabet = resolve_alphabet(&args.alphabet_spec, args.term);
    let alen = alphabet.len();
    let trans = build_translation_table(&alphabet, args.case_sens);
    let rc_tab = if args.rev_comp {
        Some(dna_complement_table(&alphabet, &trans))
    } else {
        None
    };

    let (text, mut seqs) = match &args.in_filename {
        Some(path) => {
            let mut f = File::open(path)
                .map_err(|e| format!("mkbwt: Can't open file {}: {}", path, e))?;
            read_fasta_sequences(&mut f, &trans, rc_tab.as_ref())?
        }
        None => {
            let stdin = io::stdin();
            let mut lock = stdin.lock();
            read_fasta_sequences(&mut lock, &trans, rc_tab.as_ref())?
        }
    };

    let nseq = seqs.len();
    if nseq == 0 {
        return Err("mkbwt: no sequences read".to_string());
    }
    let mut bwtlen: usize = 0;
    let mut maxlength: usize = 0;
    for s in &seqs {
        bwtlen += s.len + 1;
        if s.len > maxlength {
            maxlength = s.len;
        }
    }

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(args.n_threads.max(1))
        .build()
        .map_err(|e| format!("mkbwt: failed to build thread pool: {}", e))?;

    // 1. Determine terminator order (`term_order`) for each sequence
    if args.rev_sort {
        let mut order: Vec<usize> = (0..nseq).collect();
        pool.install(|| {
            order.par_sort_by(|&a, &b| {
                cmp_reverse_seq(
                    &text,
                    seqs[a].start + seqs[a].len - 1,
                    seqs[b].start + seqs[b].len - 1,
                )
            });
        });
        for (rank, &seq_i) in order.iter().enumerate() {
            seqs[seq_i].term_order = rank as u32;
        }
    } else {
        for (i, s) in seqs.iter_mut().enumerate() {
            s.term_order = i as u32;
        }
    }

    // 2. Forward-sort sequences (`SortSeqs`) to assign `sort_order`
    let mut fwd_order: Vec<usize> = (0..nseq).collect();
    pool.install(|| {
        fwd_order.par_sort_by(|&a, &b| cmp_zero_terminated(&text, seqs[a].start, seqs[b].start));
    });
    for (rank, &seq_i) in fwd_order.iter().enumerate() {
        seqs[seq_i].sort_order = rank as u32;
    }

    let seq_starts: Vec<usize> = seqs.iter().map(|s| s.start).collect();
    let seq_term_orders_by_idx: Vec<u32> = seqs.iter().map(|s| s.term_order).collect();

    // 3. Bucket all non-terminator suffixes by prefix word (wlen = 3 when alen <= 24, else 2)
    let wlen: usize = if alen <= 24 { 3 } else { 2 };
    let nbuckets: usize = alen.pow(wlen as u32);
    let non_term_count = bwtlen - nseq;
    let use_u32 = text.len() <= (u32::MAX as usize);

    // 4-5. Build BWT bytes & SA checkpoints in parallel
    let chpt_exp = args.checkpoint;
    let check_mask: u64 = (1u64 << chpt_exp) - 1;
    let ncheck: usize = if bwtlen > nseq {
        ((bwtlen - 1) >> chpt_exp) - ((nseq - 1) >> chpt_exp)
    } else {
        0
    };
    let sbits = bits_needed(nseq);
    let pbits = bits_needed(maxlength);
    let nbytes = ((7 + sbits + pbits) / 8).max(1) as usize;
    let p_mask: u64 = (1u64 << pbits) - 1;
    let first_chpt_k: usize = (((nseq - 1) >> chpt_exp) + 1) << chpt_exp;

    let mut bwt_bytes = vec![0u8; bwtlen];
    for s in &seqs {
        let last_ch = if s.len > 0 {
            text[s.start + s.len - 1]
        } else {
            0
        };
        bwt_bytes[s.term_order as usize] = last_ch;
    }
    let mut sa_chpt_bytes = vec![0u8; ncheck * nbytes];

    // Parallel per-chunk histogram of prefix buckets
    let n_chunks = (args.n_threads.max(1) * 4).min(nseq.max(1));
    let seqs_per_chunk = nseq.div_ceil(n_chunks);
    let (total_counts, chunk_cursors) = pool.install(|| {
        let local_counts: Vec<Vec<usize>> = (0..n_chunks)
            .into_par_iter()
            .map(|cid| {
                let s0 = cid * seqs_per_chunk;
                let s1 = (s0 + seqs_per_chunk).min(nseq);
                let mut counts = vec![0usize; nbuckets];
                for seq in seqs.iter().take(s1).skip(s0) {
                    let st = seq.start;
                    let ln = seq.len;
                    if wlen == 3 {
                        for off in 0..ln {
                            let p = st + off;
                            let c0 = text[p] as usize;
                            let c1 = text[p + 1] as usize;
                            let c2 = if c1 == 0 { 0 } else { text[p + 2] as usize };
                            counts[(c0 * alen + c1) * alen + c2] += 1;
                        }
                    } else {
                        for off in 0..ln {
                            let p = st + off;
                            let c0 = text[p] as usize;
                            let c1 = text[p + 1] as usize;
                            counts[c0 * alen + c1] += 1;
                        }
                    }
                }
                counts
            })
            .collect();

        let mut total_counts = vec![0usize; nbuckets];
        for lc in &local_counts {
            for b in 0..nbuckets {
                total_counts[b] += lc[b];
            }
        }
        let mut offsets = vec![0usize; nbuckets + 1];
        for b in 0..nbuckets {
            offsets[b + 1] = offsets[b] + total_counts[b];
        }
        debug_assert_eq!(offsets[nbuckets], non_term_count);

        let mut chunk_cursors: Vec<Vec<usize>> = vec![vec![0usize; nbuckets]; n_chunks];
        for b in 0..nbuckets {
            let mut cur = offsets[b];
            for cid in 0..n_chunks {
                chunk_cursors[cid][b] = cur;
                cur += local_counts[cid][b];
            }
        }
        (total_counts, chunk_cursors)
    });

    if use_u32 {
        let mut sa_all = vec![0u32; non_term_count];
        let sa_ptr = sa_all.as_mut_ptr() as usize;
        pool.install(|| {
            chunk_cursors.into_par_iter().enumerate().for_each(|(cid, mut cur)| {
                let s0 = cid * seqs_per_chunk;
                let s1 = (s0 + seqs_per_chunk).min(nseq);
                let ptr = sa_ptr as *mut u32;
                for seq in seqs.iter().take(s1).skip(s0) {
                    let st = seq.start;
                    let ln = seq.len;
                    if wlen == 3 {
                        for off in 0..ln {
                            let p = st + off;
                            let c0 = text[p] as usize;
                            let c1 = text[p + 1] as usize;
                            let c2 = if c1 == 0 { 0 } else { text[p + 2] as usize };
                            let b = (c0 * alen + c1) * alen + c2;
                            let idx = cur[b];
                            cur[b] = idx + 1;
                            unsafe { *ptr.add(idx) = p as u32; }
                        }
                    } else {
                        for off in 0..ln {
                            let p = st + off;
                            let c0 = text[p] as usize;
                            let c1 = text[p + 1] as usize;
                            let b = c0 * alen + c1;
                            let idx = cur[b];
                            cur[b] = idx + 1;
                            unsafe { *ptr.add(idx) = p as u32; }
                        }
                    }
                }
            });

            let mut slices: Vec<(usize, &mut [u32])> = Vec::with_capacity(nbuckets);
            let mut rest = sa_all.as_mut_slice();
            for (b, &cnt) in total_counts.iter().enumerate().take(nbuckets) {
                let (head, tail) = rest.split_at_mut(cnt);
                rest = tail;
                if cnt > 1 {
                    slices.push((b, head));
                }
            }
            slices.into_par_iter().for_each(|(b, slice)| {
                let jump = bucket_jump(b, wlen, alen);
                if jump < wlen {
                    slice.sort_unstable_by(|&a, &b| {
                        let sa = find_seq_idx(&seq_starts, a as usize);
                        let sb = find_seq_idx(&seq_starts, b as usize);
                        seq_term_orders_by_idx[sa].cmp(&seq_term_orders_by_idx[sb])
                    });
                } else if slice.len() >= 32 {
                    // Cache-friendly 8-byte prefix packing: eliminates O(N log N) random DRAM loads!
                    // Zero-byte mask ensures bytes AFTER the first 0 sentinel are zeroed so
                    // equal-prefix zero-terminated suffixes share identical keys.
                    let mut keyed: Vec<(u64, u32)> = Vec::with_capacity(slice.len());
                    for &pos in slice.iter() {
                        let p = pos as usize + jump;
                        let mut w = u64::from_be_bytes(text[p..p + 8].try_into().unwrap());
                        let z = w.wrapping_sub(0x0101_0101_0101_0101) & !w & 0x8080_8080_8080_8080;
                        if z != 0 {
                            let mut first_zero = 0usize;
                            while first_zero < 8 && text[p + first_zero] != 0 {
                                first_zero += 1;
                            }
                            let keep_bits = first_zero * 8;
                            if keep_bits == 0 {
                                w = 0;
                            } else if keep_bits < 64 {
                                w &= !0u64 << (64 - keep_bits);
                            }
                        }
                        keyed.push((w, pos));
                    }
                    keyed.sort_unstable_by_key(|&(k, _)| k);
                    // Resolve equal-key ties (suffixes sharing 3+8=11 symbols or identical tails)
                    let mut i = 0usize;
                    let n = keyed.len();
                    while i < n {
                        let mut j = i + 1;
                        let k0 = keyed[i].0;
                        while j < n && keyed[j].0 == k0 {
                            j += 1;
                        }
                        if j - i > 1 {
                            let has_zero = (k0.wrapping_sub(0x0101_0101_0101_0101) & !k0 & 0x8080_8080_8080_8080) != 0;
                            if has_zero {
                                // Already ended at identical zero-terminated strings -> break tie by term_order
                                keyed[i..j].sort_unstable_by(|&(_, a), &(_, b)| {
                                    let sa = find_seq_idx(&seq_starts, a as usize);
                                    let sb = find_seq_idx(&seq_starts, b as usize);
                                    seq_term_orders_by_idx[sa].cmp(&seq_term_orders_by_idx[sb])
                                });
                            } else {
                                keyed[i..j].sort_unstable_by(|&(_, a), &(_, b)| {
                                    let ord = cmp_zero_terminated(&text, a as usize + jump + 8, b as usize + jump + 8);
                                    if ord != Ordering::Equal {
                                        return ord;
                                    }
                                    let sa = find_seq_idx(&seq_starts, a as usize);
                                    let sb = find_seq_idx(&seq_starts, b as usize);
                                    seq_term_orders_by_idx[sa].cmp(&seq_term_orders_by_idx[sb])
                                });
                            }
                        }
                        i = j;
                    }
                    for (dst, (_, pos)) in slice.iter_mut().zip(keyed.into_iter()) {
                        *dst = pos;
                    }
                } else {
                    slice.sort_unstable_by(|&a, &b| {
                        let ord = cmp_zero_terminated(&text, a as usize + jump, b as usize + jump);
                        if ord != Ordering::Equal {
                            return ord;
                        }
                        let sa = find_seq_idx(&seq_starts, a as usize);
                        let sb = find_seq_idx(&seq_starts, b as usize);
                        seq_term_orders_by_idx[sa].cmp(&seq_term_orders_by_idx[sb])
                    });
                }
            });

            bwt_bytes[nseq..]
                .par_iter_mut()
                .zip(sa_all.par_iter())
                .for_each(|(dst, &pos)| {
                    *dst = text[(pos as usize) - 1];
                });

            sa_chpt_bytes
                .par_chunks_mut(nbytes)
                .enumerate()
                .for_each(|(ci, dst)| {
                    let k = first_chpt_k + (ci << chpt_exp);
                    let pos = sa_all[k - nseq] as usize;
                    let si = find_seq_idx(&seq_starts, pos);
                    let sort_ord = seqs[si].sort_order as u64;
                    let offset_in_seq = (pos - seqs[si].start) as u64;
                    let mut val = (sort_ord << pbits) | offset_in_seq;
                    for j in (0..nbytes).rev() {
                        dst[j] = (val & 0xFF) as u8;
                        val >>= 8;
                    }
                });
        });
    } else {
        let mut sa_all = vec![0u64; non_term_count];
        let sa_ptr = sa_all.as_mut_ptr() as usize;
        pool.install(|| {
            chunk_cursors.into_par_iter().enumerate().for_each(|(cid, mut cur)| {
                let s0 = cid * seqs_per_chunk;
                let s1 = (s0 + seqs_per_chunk).min(nseq);
                let ptr = sa_ptr as *mut u64;
                for seq in seqs.iter().take(s1).skip(s0) {
                    let st = seq.start;
                    let ln = seq.len;
                    if wlen == 3 {
                        for off in 0..ln {
                            let p = st + off;
                            let c0 = text[p] as usize;
                            let c1 = text[p + 1] as usize;
                            let c2 = if c1 == 0 { 0 } else { text[p + 2] as usize };
                            let b = (c0 * alen + c1) * alen + c2;
                            let idx = cur[b];
                            cur[b] = idx + 1;
                            unsafe { *ptr.add(idx) = p as u64; }
                        }
                    } else {
                        for off in 0..ln {
                            let p = st + off;
                            let c0 = text[p] as usize;
                            let c1 = text[p + 1] as usize;
                            let b = c0 * alen + c1;
                            let idx = cur[b];
                            cur[b] = idx + 1;
                            unsafe { *ptr.add(idx) = p as u64; }
                        }
                    }
                }
            });

            let mut slices: Vec<(usize, &mut [u64])> = Vec::with_capacity(nbuckets);
            let mut rest = sa_all.as_mut_slice();
            for (b, &cnt) in total_counts.iter().enumerate().take(nbuckets) {
                let (head, tail) = rest.split_at_mut(cnt);
                rest = tail;
                if cnt > 1 {
                    slices.push((b, head));
                }
            }
            slices.into_par_iter().for_each(|(b, slice)| {
                let jump = bucket_jump(b, wlen, alen);
                if jump < wlen {
                    slice.sort_unstable_by(|&a, &b| {
                        let sa = find_seq_idx(&seq_starts, a as usize);
                        let sb = find_seq_idx(&seq_starts, b as usize);
                        seq_term_orders_by_idx[sa].cmp(&seq_term_orders_by_idx[sb])
                    });
                } else if slice.len() >= 32 {
                    let mut keyed: Vec<(u64, u64)> = Vec::with_capacity(slice.len());
                    for &pos in slice.iter() {
                        let p = pos as usize + jump;
                        let mut w = u64::from_be_bytes(text[p..p + 8].try_into().unwrap());
                        let z = w.wrapping_sub(0x0101_0101_0101_0101) & !w & 0x8080_8080_8080_8080;
                        if z != 0 {
                            let mut first_zero = 0usize;
                            while first_zero < 8 && text[p + first_zero] != 0 {
                                first_zero += 1;
                            }
                            let keep_bits = first_zero * 8;
                            if keep_bits == 0 {
                                w = 0;
                            } else if keep_bits < 64 {
                                w &= !0u64 << (64 - keep_bits);
                            }
                        }
                        keyed.push((w, pos));
                    }
                    keyed.sort_unstable_by_key(|&(k, _)| k);
                    let mut i = 0usize;
                    let n = keyed.len();
                    while i < n {
                        let mut j = i + 1;
                        let k0 = keyed[i].0;
                        while j < n && keyed[j].0 == k0 {
                            j += 1;
                        }
                        if j - i > 1 {
                            let has_zero = (k0.wrapping_sub(0x0101_0101_0101_0101) & !k0 & 0x8080_8080_8080_8080) != 0;
                            if has_zero {
                                keyed[i..j].sort_unstable_by(|&(_, a), &(_, b)| {
                                    let sa = find_seq_idx(&seq_starts, a as usize);
                                    let sb = find_seq_idx(&seq_starts, b as usize);
                                    seq_term_orders_by_idx[sa].cmp(&seq_term_orders_by_idx[sb])
                                });
                            } else {
                                keyed[i..j].sort_unstable_by(|&(_, a), &(_, b)| {
                                    let ord = cmp_zero_terminated(&text, a as usize + jump + 8, b as usize + jump + 8);
                                    if ord != Ordering::Equal {
                                        return ord;
                                    }
                                    let sa = find_seq_idx(&seq_starts, a as usize);
                                    let sb = find_seq_idx(&seq_starts, b as usize);
                                    seq_term_orders_by_idx[sa].cmp(&seq_term_orders_by_idx[sb])
                                });
                            }
                        }
                        i = j;
                    }
                    for (dst, (_, pos)) in slice.iter_mut().zip(keyed.into_iter()) {
                        *dst = pos;
                    }
                } else {
                    slice.sort_unstable_by(|&a, &b| {
                        let ord = cmp_zero_terminated(&text, a as usize + jump, b as usize + jump);
                        if ord != Ordering::Equal {
                            return ord;
                        }
                        let sa = find_seq_idx(&seq_starts, a as usize);
                        let sb = find_seq_idx(&seq_starts, b as usize);
                        seq_term_orders_by_idx[sa].cmp(&seq_term_orders_by_idx[sb])
                    });
                }
            });

            bwt_bytes[nseq..]
                .par_iter_mut()
                .zip(sa_all.par_iter())
                .for_each(|(dst, &pos)| {
                    *dst = text[(pos as usize) - 1];
                });

            sa_chpt_bytes
                .par_chunks_mut(nbytes)
                .enumerate()
                .for_each(|(ci, dst)| {
                    let k = first_chpt_k + (ci << chpt_exp);
                    let pos = sa_all[k - nseq] as usize;
                    let si = find_seq_idx(&seq_starts, pos);
                    let sort_ord = seqs[si].sort_order as u64;
                    let offset_in_seq = (pos - seqs[si].start) as u64;
                    let mut val = (sort_ord << pbits) | offset_in_seq;
                    for j in (0..nbytes).rev() {
                        dst[j] = (val & 0xFF) as u8;
                        val >>= 8;
                    }
                });
        });
    }

    // 6. Write <out>.bwt
    let bwt_path = format!("{}.bwt", args.out_filename);
    {
        let f = File::create(Path::new(&bwt_path))
            .map_err(|e| format!("mkbwt: Can't create {}: {}", bwt_path, e))?;
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, f);
        w.write_all(&(bwtlen as i64).to_ne_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(nseq as i32).to_ne_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(alen as i32).to_ne_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&alphabet).map_err(|e| e.to_string())?;
        w.write_all(&bwt_bytes).map_err(|e| e.to_string())?;
        w.flush().map_err(|e| e.to_string())?;
    }

    // 7. Write <out>.sa
    let sa_path = format!("{}.sa", args.out_filename);
    {
        let f = File::create(Path::new(&sa_path))
            .map_err(|e| format!("mkbwt: Can't create {}: {}", sa_path, e))?;
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, f);
        w.write_all(&(bwtlen as i64).to_ne_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(ncheck as i64).to_ne_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(chpt_exp as i32).to_ne_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(nbytes as i32).to_ne_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(sbits as i32).to_ne_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(pbits as i32).to_ne_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(p_mask as i64).to_ne_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(check_mask as i64).to_ne_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(nseq as i32).to_ne_bytes()).map_err(|e| e.to_string())?;

        // IDs in forward-sorted order (`fwd_order`)
        for &si in &fwd_order {
            let id_bytes = seqs[si].id.as_bytes();
            let l = id_bytes.len().min(255);
            w.write_all(&[l as u8]).map_err(|e| e.to_string())?;
            w.write_all(&id_bytes[..l]).map_err(|e| e.to_string())?;
        }
        // seqTermOrder in forward-sorted order
        for &si in &fwd_order {
            w.write_all(&(seqs[si].term_order as i32).to_ne_bytes())
                .map_err(|e| e.to_string())?;
        }
        // seqlengths in forward-sorted order
        for &si in &fwd_order {
            w.write_all(&(seqs[si].len as i64).to_ne_bytes())
                .map_err(|e| e.to_string())?;
        }
        // SA checkpoints body
        w.write_all(&sa_chpt_bytes).map_err(|e| e.to_string())?;
        w.flush().map_err(|e| e.to_string())?;
    }

    Ok(())
}
