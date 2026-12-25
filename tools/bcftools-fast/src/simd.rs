//! Fast SIMD/SWAR byte scanning and zero-allocation ASCII numeric/field parsing.

/// Find up to `N` tab positions in `line` using `memchr` (AVX2/AVX-512/SSE2 runtime dispatched).
#[inline(always)]
pub fn find_first_tabs<const N: usize>(line: &[u8]) -> ([usize; N], usize) {
    let mut pos = [0usize; N];
    let mut count = 0usize;
    let mut off = 0usize;
    while count < N && off < line.len() {
        match memchr::memchr(b'\t', &line[off..]) {
            Some(rel) => {
                pos[count] = off + rel;
                off += rel + 1;
                count += 1;
            }
            None => break,
        }
    }
    (pos, count)
}

/// Count occurrences of a single byte using SIMD-accelerated `memchr`.
#[inline]
pub fn count_byte(haystack: &[u8], needle: u8) -> usize {
    memchr::memchr_iter(needle, haystack).count()
}

/// Ultra-fast unsigned decimal integer parser (returns `None` on empty or non-digit).
#[inline(always)]
pub fn parse_u64_fast(bytes: &[u8]) -> Option<u64> {
    if bytes.is_empty() {
        return None;
    }
    let mut v = 0u64;
    for &b in bytes {
        let d = b.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        v = v.wrapping_mul(10).wrapping_add(d as u64);
    }
    Some(v)
}

/// Ultra-fast signed decimal integer parser.
#[inline(always)]
pub fn parse_i64_fast(bytes: &[u8]) -> Option<i64> {
    if bytes.is_empty() {
        return None;
    }
    let (neg, slice) = if bytes[0] == b'-' {
        (true, &bytes[1..])
    } else if bytes[0] == b'+' {
        (false, &bytes[1..])
    } else {
        (false, bytes)
    };
    let u = parse_u64_fast(slice)?;
    if neg {
        Some(-(u as i64))
    } else {
        Some(u as i64)
    }
}

/// Ultra-fast `f64` parser for typical VCF numbers (integers, fixed decimals, fallback to std).
#[inline(always)]
pub fn parse_f64_fast(bytes: &[u8]) -> Option<f64> {
    if bytes.is_empty() || (bytes.len() == 1 && bytes[0] == b'.') {
        return None;
    }
    // Fast path: simple non-exponent decimals up to 15 digits
    let mut idx = 0usize;
    let neg = if bytes[0] == b'-' {
        idx = 1;
        true
    } else if bytes[0] == b'+' {
        idx = 1;
        false
    } else {
        false
    };
    if idx >= bytes.len() {
        return None;
    }
    let mut int_part: u64 = 0;
    let mut frac_part: u64 = 0;
    let mut frac_digits: u32 = 0;
    let mut seen_dot = false;
    let mut total_digits = 0usize;
    let mut fallback = false;
    while idx < bytes.len() {
        let b = bytes[idx];
        if b.is_ascii_digit() {
            total_digits += 1;
            if total_digits > 15 {
                fallback = true;
                break;
            }
            let d = (b - b'0') as u64;
            if seen_dot {
                frac_part = frac_part * 10 + d;
                frac_digits += 1;
            } else {
                int_part = int_part * 10 + d;
            }
        } else if b == b'.' && !seen_dot {
            seen_dot = true;
        } else {
            fallback = true;
            break;
        }
        idx += 1;
    }
    if !fallback && total_digits > 0 {
        const POW10: [f64; 16] = [
            1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7,
            1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
        ];
        let mut val = int_part as f64;
        if frac_digits > 0 {
            val += (frac_part as f64) / POW10[frac_digits as usize];
        }
        return Some(if neg { -val } else { val });
    }
    std::str::from_utf8(bytes).ok()?.parse::<f64>().ok()
}

/// Parse VCF GT string (e.g. `0/1`, `1|2`, `./.`, `0`, `1/1`) into `(a1, a2, ploidy, phased, has_missing)`.
/// Fast path handles 99.9% of diploid/haploid genotypes with zero allocations.
#[inline(always)]
pub fn parse_gt_diploid_fast(gt: &[u8]) -> (i32, i32, u8, bool, bool) {
    match gt.len() {
        3 => {
            let sep = gt[1];
            if sep == b'/' || sep == b'|' {
                let phased = sep == b'|';
                let a1 = if gt[0] == b'.' {
                    -1
                } else if gt[0].is_ascii_digit() {
                    (gt[0] - b'0') as i32
                } else {
                    return parse_gt_slow(gt);
                };
                let a2 = if gt[2] == b'.' {
                    -1
                } else if gt[2].is_ascii_digit() {
                    (gt[2] - b'0') as i32
                } else {
                    return parse_gt_slow(gt);
                };
                return (a1, a2, 2, phased, a1 < 0 || a2 < 0);
            }
            parse_gt_slow(gt)
        }
        1 => {
            if gt[0] == b'.' {
                (-1, -1, 1, false, true)
            } else if gt[0].is_ascii_digit() {
                ((gt[0] - b'0') as i32, -1, 1, false, false)
            } else {
                (-1, -1, 0, false, true)
            }
        }
        _ => parse_gt_slow(gt),
    }
}

#[cold]
fn parse_gt_slow(gt: &[u8]) -> (i32, i32, u8, bool, bool) {
    if gt.is_empty() {
        return (-1, -1, 0, false, true);
    }
    let mut a1 = -1i32;
    let mut a2 = -1i32;
    let mut ploidy = 0u8;
    let mut phased = true;
    let mut has_missing = false;
    let mut start = 0usize;
    let mut idx = 0usize;
    while idx <= gt.len() {
        if idx == gt.len() || gt[idx] == b'/' || gt[idx] == b'|' {
            if idx < gt.len() && gt[idx] == b'/' {
                phased = false;
            }
            let tok = &gt[start..idx];
            let val = if tok == b"." || tok.is_empty() {
                has_missing = true;
                -1
            } else {
                parse_u64_fast(tok).map(|v| v as i32).unwrap_or_else(|| {
                    has_missing = true;
                    -1
                })
            };
            if ploidy == 0 {
                a1 = val;
            } else if ploidy == 1 {
                a2 = val;
            }
            ploidy = ploidy.saturating_add(1);
            start = idx + 1;
        }
        idx += 1;
    }
    if ploidy <= 1 {
        phased = false;
    }
    (a1, a2, ploidy, phased, has_missing)
}

/// Parse all alleles in a VCF GT string into `out`: each element is `(allele_or_neg1, is_phased)`.
#[inline]
pub fn parse_gt_alleles(gt: &[u8], out: &mut Vec<(i32, bool)>) {
    out.clear();
    if gt.is_empty() {
        return;
    }
    if gt.len() == 3 && (gt[1] == b'/' || gt[1] == b'|') {
        let a1 = if gt[0] == b'.' {
            -1
        } else if gt[0].is_ascii_digit() {
            (gt[0] - b'0') as i32
        } else {
            -2
        };
        let a2 = if gt[2] == b'.' {
            -1
        } else if gt[2].is_ascii_digit() {
            (gt[2] - b'0') as i32
        } else {
            -2
        };
        if a1 != -2 && a2 != -2 {
            out.push((a1, false));
            out.push((a2, gt[1] == b'|'));
            return;
        }
    }
    let mut start = 0usize;
    let mut next_phased = false;
    let mut i = 0usize;
    while i <= gt.len() {
        if i == gt.len() || gt[i] == b'/' || gt[i] == b'|' {
            let tok = &gt[start..i];
            let val = if tok == b"." || tok.is_empty() {
                -1
            } else {
                parse_u64_fast(tok).map(|v| v as i32).unwrap_or(-1)
            };
            out.push((val, next_phased));
            if i < gt.len() {
                next_phased = gt[i] == b'|';
            }
            start = i + 1;
        }
        i += 1;
    }
}

/// Find the first occurrence of `needle` using a tight inline loop for short slices and `memchr` for longer ones.
#[inline(always)]
pub fn find_byte_short(haystack: &[u8], needle: u8) -> Option<usize> {
    if haystack.len() < 32 {
        let mut i = 0usize;
        while i < haystack.len() {
            if haystack[i] == needle {
                return Some(i);
            }
            i += 1;
        }
        None
    } else {
        memchr::memchr(needle, haystack)
    }
}

/// Find the nth colon-delimited subfield (0-based) in a FORMAT sample field.
#[inline(always)]
pub fn colon_subfield(sample: &[u8], target_idx: usize) -> Option<&[u8]> {
    if target_idx == 0 {
        return match find_byte_short(sample, b':') {
            Some(p) => Some(&sample[..p]),
            None => Some(sample),
        };
    }
    let mut idx = 0usize;
    let mut start = 0usize;
    while let Some(rel) = find_byte_short(&sample[start..], b':') {
        idx += 1;
        start += rel + 1;
        if idx == target_idx {
            let end = find_byte_short(&sample[start..], b':')
                .map(|r| start + r)
                .unwrap_or(sample.len());
            return Some(&sample[start..end]);
        }
    }
    None
}

/// Find the index of a key in a VCF FORMAT string (e.g. `GT:DP:GQ`).
#[inline]
pub fn format_field_index(fmt: &[u8], key: &[u8]) -> Option<usize> {
    let mut idx = 0usize;
    let mut start = 0usize;
    while start <= fmt.len() {
        let end = memchr::memchr(b':', &fmt[start..])
            .map(|r| start + r)
            .unwrap_or(fmt.len());
        if &fmt[start..end] == key {
            return Some(idx);
        }
        if end == fmt.len() {
            break;
        }
        start = end + 1;
        idx += 1;
    }
    None
}

/// Lookup an INFO key value in a raw INFO byte slice (e.g., `DP=30;AF=0.25;DB`).
/// Returns `Some(Some(val_bytes))` for `KEY=VAL`, `Some(None)` for Flag `KEY`, or `None` if absent.
#[inline]
pub fn info_field_lookup<'a>(info: &'a [u8], key: &[u8]) -> Option<Option<&'a [u8]>> {
    if info == b"." || info.is_empty() {
        return None;
    }
    let klen = key.len();
    let mut start = 0usize;
    while start < info.len() {
        let end = memchr::memchr(b';', &info[start..])
            .map(|r| start + r)
            .unwrap_or(info.len());
        let entry = &info[start..end];
        if entry.len() >= klen && &entry[..klen] == key {
            if entry.len() == klen {
                return Some(None);
            } else if entry[klen] == b'=' {
                return Some(Some(&entry[klen + 1..]));
            }
        }
        start = end + 1;
    }
    None
}

/// SIMD-friendly uppercase ASCII equality for short nucleotide strings.
#[inline(always)]
pub fn eq_ignore_ascii_case_bytes(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(&x, &y)| x.eq_ignore_ascii_case(&y))
}
