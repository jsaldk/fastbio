use crate::cli::Options;
use crate::simd::{self, OverlapResult};

/// Trim range `(start, end, emptied_by_cut_front_or_tail)` after front/tail fixed trim and -5/-3/-r sliding-window quality cut.
/// Matches fastp 0.23.1 `Filter::trimAndCut` to the exact base.
#[inline]
pub fn trim_and_cut(
    seq: &[u8],
    qual: &[u8],
    trim_front: usize,
    trim_tail: usize,
    opt: &Options,
) -> (usize, usize, bool) {
    let len = qual.len().min(seq.len());
    if len == 0 {
        return (0, 0, false);
    }

    let mut front = trim_front;
    let mut tail_cut = trim_tail;

    if front + tail_cut >= len {
        return (0, 0, false);
    }

    let any_cut = opt.cut_front || opt.cut_tail || opt.cut_right;
    if !any_cut {
        return (front, len - tail_cut, false);
    }

    let max_m = {
        let mut m = 0u8;
        if opt.cut_front {
            m = m.max(opt.cut_front_mean_quality);
        }
        if opt.cut_tail {
            m = m.max(opt.cut_tail_mean_quality);
        }
        if opt.cut_right {
            m = m.max(opt.cut_right_mean_quality);
        }
        m
    };

    let min_q = simd::min_qual(&qual[front..len - tail_cut]);
    let all_pass_qual = min_q >= 33u8.saturating_add(max_m);

    // 1. cut_front (-5)
    if opt.cut_front {
        let w = opt.cut_front_window_size;
        if len < w || front + w > len {
            return (0, 0, false);
        }
        if all_pass_qual {
            if front > 0 {
                front = front + w - 1;
            }
        } else {
            let req = (w as u32) * (opt.cut_front_mean_quality as u32);
            let mut s = front;
            let mut sum: u32 = 0;
            for &qb in qual.iter().skip(s).take(w) {
                sum += qb.saturating_sub(33) as u32;
            }
            while sum < req {
                s += 1;
                if s + w > len {
                    return (0, 0, true);
                }
                sum = sum + (qual[s + w - 1].saturating_sub(33) as u32)
                    - (qual[s - 1].saturating_sub(33) as u32);
            }
            if s > 0 {
                front = s + w - 1;
            }
        }
        // fastp 0.23.1 trims leading 'N' bases after cut_front
        while front < len && seq[front] == b'N' {
            front += 1;
        }
    }

    // 2. cut_tail (-3) (disabled when cut_right is active)
    if opt.cut_tail {
        let w = opt.cut_tail_window_size;
        if len < w || tail_cut + w > len {
            return (0, 0, false);
        }
        if all_pass_qual {
            if tail_cut > 0 {
                tail_cut = tail_cut + w - 1;
            }
        } else {
            let req = (w as u32) * (opt.cut_tail_mean_quality as u32);
            let mut t = len - tail_cut; // exclusive end
            let mut sum: u32 = 0;
            for &qb in qual.iter().take(t).skip(t - w) {
                sum += qb.saturating_sub(33) as u32;
            }
            while sum < req && t > w {
                t -= 1;
                sum = sum + (qual[t - w].saturating_sub(33) as u32)
                    - (qual[t].saturating_sub(33) as u32);
            }
            if t < len {
                let new_end = t + 1 - w;
                tail_cut = len - new_end;
            }
        }
        // fastp 0.23.1 trims trailing 'N' bases after cut_tail
        let mut end_tmp = len.saturating_sub(tail_cut);
        while end_tmp > front && seq[end_tmp - 1] == b'N' {
            end_tmp -= 1;
        }
        tail_cut = len - end_tmp;
    }

    if front + tail_cut >= len {
        return (0, 0, true);
    }

    let mut end = len - tail_cut;

    // 3. cut_right (-r) on [front, end)
    // Exact fastp 0.23.1 loop bound: s < sub_len - w (strict <).
    if opt.cut_right && !all_pass_qual {
        let w = opt.cut_right_window_size;
        let m_thr = opt.cut_right_mean_quality;
        let sub_len = end - front;
        if sub_len < w {
            return (0, 0, false);
        }
        let req = (w as u32) * (m_thr as u32);
        let qslice = &qual[front..end];
        let mut sum: u32 = 0;
        for &qb in qslice.iter().take(w) {
            sum += qb.saturating_sub(33) as u32;
        }
        let mut s = 0usize;
        while s + w < sub_len {
            if sum < req {
                let mut cut = s;
                while cut < sub_len && qslice[cut].saturating_sub(33) >= m_thr {
                    cut += 1;
                }
                end = front + cut;
                break;
            }
            s += 1;
            if s + w >= sub_len {
                break;
            }
            sum = sum + (qslice[s + w - 1].saturating_sub(33) as u32)
                - (qslice[s - 1].saturating_sub(33) as u32);
        }
    }

    if front >= end {
        // Note: cut_right emptying a read counts as FailTooShort in fastp 0.23.1
        (0, 0, false)
    } else {
        (front, end, false)
    }
}

/// Exact fastp 0.23.1 polyG tail trimming with O(1) fast reject on the last 8 bytes.
/// Returns the new length after trimming (<= seq.len()).
#[inline]
pub fn trim_poly_g(seq: &[u8], min_len: usize) -> usize {
    let rlen = seq.len();
    if rlen < min_len || min_len == 0 {
        return rlen;
    }

    // Sound fast reject when min_len >= 8:
    // At i = 7 (len 8), allowedMismatch = 8/8 = 1. If >= 2 bases in the last 8
    // are neither 'G' nor 'N', the scan MUST break at i <= 7, so trimmed <= 8 < min_len.
    if min_len >= 8 {
        let tail8 = &seq[rlen - 8..rlen];
        let mut mm8 = 0u32;
        for &b in tail8 {
            if b != b'G' && b != b'N' {
                mm8 += 1;
            }
        }
        if mm8 >= 2 {
            return rlen;
        }
    }

    const ALLOW_ONE_MM_FOR_EACH: usize = 8;
    const MAX_MM: usize = 5;

    let mut first_g_pos = rlen - 1;
    let mut mismatch = 0usize;
    let mut i = 0usize;
    while i < rlen {
        let pos = rlen - 1 - i;
        let b = seq[pos];
        if b != b'G' && b != b'N' {
            mismatch += 1;
        } else {
            first_g_pos = pos;
        }
        let allowed = (i + 1) / ALLOW_ONE_MM_FOR_EACH;
        if mismatch > MAX_MM || (mismatch > allowed && i >= ALLOW_ONE_MM_FOR_EACH - 1) {
            break;
        }
        i += 1;
    }

    if i >= min_len {
        first_g_pos
    } else {
        rlen
    }
}

/// Exact fastp 0.23.1 polyX tail trimming across A/T/C/G (with N matching any base).
/// Returns the new length after trimming (<= seq.len()).
#[inline]
pub fn trim_poly_x(seq: &[u8], min_len: usize) -> usize {
    let rlen = seq.len();
    if rlen < min_len || min_len == 0 {
        return rlen;
    }

    // Fast reject when min_len >= 9: check counts of A, T, C, G, N in last 8 bytes.
    // With ALLOW_ONE_MM_FOR_EACH = 8, at i = 7 (len 8) allowed = 1; if count(X) + count(N) < 7
    // for all X, every scan must break at i <= 7, so i + 1 <= 8 < min_len.
    if min_len >= 9 {
        let tail8 = &seq[rlen - 8..rlen];
        let mut ca = 0u8;
        let mut ct = 0u8;
        let mut cc = 0u8;
        let mut cg = 0u8;
        let mut cn = 0u8;
        for &b in tail8 {
            match b {
                b'A' => ca += 1,
                b'T' => ct += 1,
                b'C' => cc += 1,
                b'G' => cg += 1,
                b'N' => cn += 1,
                _ => {}
            }
        }
        let max_c = ca.max(ct).max(cc).max(cg);
        if max_c + cn < 7 {
            return rlen;
        }
    }

    const ALLOW_ONE_MM_FOR_EACH: usize = 8;
    const MAX_MM: usize = 5;
    const BASES: [u8; 4] = [b'A', b'T', b'C', b'G'];

    let mut best_pos = rlen;
    let mut best_trim = 0usize;

    for &target in &BASES {
        let mut first_pos = rlen;
        let mut mismatch = 0usize;
        let mut i = 0usize;
        while i < rlen {
            let pos = rlen - 1 - i;
            let b = seq[pos];
            if b != target && b != b'N' {
                mismatch += 1;
            } else {
                first_pos = pos;
            }
            let allowed = (i + 1) / ALLOW_ONE_MM_FOR_EACH;
            if mismatch > MAX_MM || (mismatch > allowed && i >= ALLOW_ONE_MM_FOR_EACH - 1) {
                break;
            }
            i += 1;
        }
        // fastp 0.23.1 trimPolyX checks pos >= min_len - 1 (i.e. i + 1 >= min_len)
        if i + 1 >= min_len && first_pos < rlen {
            let trim_len = rlen - first_pos;
            if trim_len > best_trim {
                best_trim = trim_len;
                best_pos = first_pos;
            }
        }
    }

    best_pos
}

/// Trim SE read by adapter sequence using SIMD matcher.
/// Returns `Some(cut_pos)` if adapter was found at `cut_pos`.
#[inline]
pub fn trim_adapter_by_seq(seq: &[u8], adap: &[u8]) -> Option<usize> {
    simd::find_adapter_se(seq, adap)
}

/// Trim by multiple FASTA adapter sequences; returns earliest cut position found.
pub fn trim_adapter_by_fasta(seq: &[u8], adapters: &[Vec<u8>]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for adap in adapters {
        if adap.len() < 5 {
            continue;
        }
        let search_slice = match best {
            Some(b) => &seq[..b],
            None => seq,
        };
        if let Some(pos) = simd::find_adapter_se(search_slice, adap) {
            best = Some(pos);
        }
    }
    best
}

#[inline]
fn comp_base(b: u8) -> u8 {
    match b {
        b'A' => b'T',
        b'T' => b'A',
        b'C' => b'G',
        b'G' => b'C',
        b'a' => b't',
        b't' => b'a',
        b'c' => b'g',
        b'g' => b'c',
        _ => b,
    }
}

/// Exact fastp 0.23.1 PE base correction in overlapped region (`-c` / `--correction`).
/// Corrects mismatches when one base has Phred >= 30 and the other has Phred <= 14.
/// Uses precomputed `rc2` (reverse-complement of R2) to skip `comp_base` on matching bases.
/// Returns number of corrected bases.
pub fn correct_by_overlap(
    s1: &mut [u8],
    q1: &mut [u8],
    s2: &mut [u8],
    q2: &mut [u8],
    rc2: &[u8],
    ov: &OverlapResult,
) -> usize {
    if !ov.overlapped {
        return 0;
    }
    const GOOD_QUAL: u8 = 33 + 30; // Q30 ('?')
    const BAD_QUAL: u8 = 33 + 14; // Q14 ('/')

    let len1 = s1.len();
    let len2 = s2.len();
    let ov_len = ov.overlap_len as usize;
    let mut corrected = 0usize;

    let (start1, start_rc2) = if ov.offset >= 0 {
        (ov.offset as usize, 0usize)
    } else {
        (0usize, (-ov.offset) as usize)
    };

    let n = ov_len
        .min(len1.saturating_sub(start1))
        .min(len2.saturating_sub(start_rc2))
        .min(rc2.len().saturating_sub(start_rc2));

    for i in 0..n {
        let p1 = start1 + i;
        let rc_pos = start_rc2 + i;
        let b1 = s1[p1];
        let b2_rc = rc2[rc_pos];
        if b1 != b2_rc {
            let p2 = len2 - 1 - rc_pos;
            let qual1 = q1[p1];
            let qual2 = q2[p2];
            if qual1 >= GOOD_QUAL && qual2 <= BAD_QUAL {
                s2[p2] = comp_base(b1);
                q2[p2] = qual1;
                corrected += 1;
            } else if qual2 >= GOOD_QUAL && qual1 <= BAD_QUAL {
                s1[p1] = b2_rc;
                q1[p1] = qual2;
                corrected += 1;
            }
        }
    }
    corrected
}

pub struct MergeOut<'a> {
    pub hdr: &'a mut Vec<u8>,
    pub seq: &'a mut Vec<u8>,
    pub qual: &'a mut Vec<u8>,
}

/// Exact fastp 0.23.1 PE read merging (`-m` / `--merge`).
/// Produces `(merged_header, merged_seq, merged_qual)` matching fastp's exact base/quality
/// selection and `merged_<len1>_<len2>` header suffix.
pub fn merge_reads(
    h1: &[u8],
    r1: (&[u8], &[u8]),
    r2: (&[u8], &[u8], &[u8]),
    ov: &OverlapResult,
    out: MergeOut<'_>,
) {
    let (s1, q1) = r1;
    let (s2, q2, rc2) = r2;
    let out_hdr = out.hdr;
    let out_seq = out.seq;
    let out_qual = out.qual;
    out_hdr.clear();
    out_seq.clear();
    out_qual.clear();

    let len1 = s1.len();
    let len2 = s2.len();
    let ov_len = ov.overlap_len as usize;

    let (len1_part, len2_part, start1, start_rc2) = if ov.offset >= 0 {
        let off = ov.offset as usize;
        let tail2 = len2.saturating_sub(ov_len);
        (len1, tail2, off, 0usize)
    } else {
        // Negative offset (read-through): already trimmed or trim to overlap_len
        (ov_len, 0usize, 0usize, (-ov.offset) as usize)
    };

    // Header: "<h1_without_newline> merged_<len1_part>_<len2_part>"
    out_hdr.extend_from_slice(h1);
    out_hdr.extend_from_slice(b" merged_");
    let mut itoa_buf = [0u8; 24];
    let s_l1 = fmt_usize(len1_part, &mut itoa_buf);
    out_hdr.extend_from_slice(s_l1);
    out_hdr.push(b'_');
    let s_l2 = fmt_usize(len2_part, &mut itoa_buf);
    out_hdr.extend_from_slice(s_l2);

    // Copy r1 part
    out_seq.extend_from_slice(&s1[..len1_part]);
    out_qual.extend_from_slice(&q1[..len1_part]);

    // Resolve mismatches inside overlap using fastp 0.23.1 exact GOOD_QUAL(30)/BAD_QUAL(14) rule:
    // replace R1 base with R2's RC base only when q2 >= Q30 and q1 <= Q14 (and b2_rc != 'N').
    const GOOD_QUAL: u8 = 33 + 30;
    const BAD_QUAL: u8 = 33 + 14;
    for i in 0..ov_len {
        let p1 = start1 + i;
        let rc_pos = start_rc2 + i;
        if p1 >= len1_part || rc_pos >= len2 {
            break;
        }
        let b2_rc = rc2[rc_pos];
        if out_seq[p1] != b2_rc && b2_rc != b'N' {
            let p2 = len2 - 1 - rc_pos;
            let qual2 = q2[p2];
            if qual2 >= GOOD_QUAL && out_qual[p1] <= BAD_QUAL {
                out_seq[p1] = b2_rc;
                out_qual[p1] = qual2;
            }
        }
    }

    // Append non-overlapped suffix from rc2 (when offset >= 0 and len2 > ov_len)
    if len2_part > 0 {
        out_seq.extend_from_slice(&rc2[ov_len..ov_len + len2_part]);
        // Reversed q2 for rc2[ov_len..len2] corresponds to q2[0..len2_part] reversed
        for idx in (0..len2_part).rev() {
            out_qual.push(q2[idx]);
        }
    }
}

#[inline]
fn fmt_usize(mut n: usize, buf: &mut [u8; 24]) -> &[u8] {
    if n == 0 {
        buf[23] = b'0';
        return &buf[23..];
    }
    let mut pos = 24;
    while n > 0 {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    &buf[pos..]
}
