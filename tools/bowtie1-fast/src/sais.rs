//! Clean-room O(N) SA-IS suffix array construction using Bowtie 1 sentinel order ($ > all symbols).
//!
//! Uses a cache-friendly `u8` + bit-packed S/L-type top-level pass for DNA (alphabet size 4)
//! and `u32` recursion for reduced LMS strings, matching Bowtie 1 `.ebwt` suffix ordering
//! (`A < C < G < T < $`).

const EMPTY: u32 = u32::MAX;

#[inline(always)]
fn get_bit(bits: &[u64], i: usize) -> bool {
    ((unsafe { *bits.get_unchecked(i >> 6) }) >> (i & 63)) & 1 != 0
}

#[inline(always)]
fn set_bit(bits: &mut [u64], i: usize) {
    unsafe {
        *bits.get_unchecked_mut(i >> 6) |= 1u64 << (i & 63);
    }
}

#[inline(always)]
fn is_lms_bits(is_s: &[u64], i: usize) -> bool {
    i > 0 && get_bit(is_s, i) && !get_bit(is_s, i - 1)
}

#[inline(always)]
fn is_lms(is_s: &[bool], i: usize) -> bool {
    i > 0 && is_s[i] && !is_s[i - 1]
}

fn induce_sort_u8_gt(
    text: &[u8],
    is_s: &[u64],
    bkt_sizes: &[u32; 4],
    sa: &mut [u32],
) {
    let n = text.len();
    // 1. L-to-R scan: induce L-type suffixes into bucket heads.
    let mut bkt_ptr = [0u32; 4];
    let mut sum = 0u32;
    for c in 0..4 {
        bkt_ptr[c] = sum;
        sum += bkt_sizes[c];
    }
    for i in 0..=n {
        let v = unsafe { *sa.get_unchecked(i) };
        if v != EMPTY && v > 0 {
            let j = (v - 1) as usize;
            if !get_bit(is_s, j) {
                let c = unsafe { *text.get_unchecked(j) } as usize;
                let dst = bkt_ptr[c] as usize;
                unsafe { *sa.get_unchecked_mut(dst) = j as u32 };
                bkt_ptr[c] = (dst + 1) as u32;
            }
        }
    }

    // 2. R-to-L scan: induce S-type suffixes into bucket tails.
    let mut sum = 0u32;
    for c in 0..4 {
        sum += bkt_sizes[c];
        bkt_ptr[c] = sum;
    }
    for i in (0..=n).rev() {
        let v = unsafe { *sa.get_unchecked(i) };
        if v != EMPTY && v > 0 {
            let j = (v - 1) as usize;
            if get_bit(is_s, j) {
                let c = unsafe { *text.get_unchecked(j) } as usize;
                bkt_ptr[c] -= 1;
                let dst = bkt_ptr[c] as usize;
                unsafe { *sa.get_unchecked_mut(dst) = j as u32 };
            }
        }
    }
}

fn induce_sort_gt(
    text: &[u32],
    k: usize,
    is_s: &[bool],
    bkt_sizes: &[u32],
    sa: &mut [u32],
    bkt_ptr: &mut [u32],
) {
    let n = text.len();
    let mut sum = 0u32;
    for c in 0..k {
        bkt_ptr[c] = sum;
        sum += bkt_sizes[c];
    }
    for i in 0..=n {
        let v = unsafe { *sa.get_unchecked(i) };
        if v != EMPTY && v > 0 {
            let j = (v - 1) as usize;
            if !unsafe { *is_s.get_unchecked(j) } {
                let c = unsafe { *text.get_unchecked(j) } as usize;
                let dst = bkt_ptr[c] as usize;
                unsafe { *sa.get_unchecked_mut(dst) = j as u32 };
                bkt_ptr[c] = (dst + 1) as u32;
            }
        }
    }

    let mut sum = 0u32;
    for c in 0..k {
        sum += bkt_sizes[c];
        bkt_ptr[c] = sum;
    }
    for i in (0..=n).rev() {
        let v = unsafe { *sa.get_unchecked(i) };
        if v != EMPTY && v > 0 {
            let j = (v - 1) as usize;
            if unsafe { *is_s.get_unchecked(j) } {
                let c = unsafe { *text.get_unchecked(j) } as usize;
                bkt_ptr[c] -= 1;
                let dst = bkt_ptr[c] as usize;
                unsafe { *sa.get_unchecked_mut(dst) = j as u32 };
            }
        }
    }
}

fn sais_u32_gt(text: &[u32], k: usize) -> Vec<u32> {
    let n = text.len();
    let mut sa = vec![EMPTY; n + 1];
    if n == 0 {
        sa[0] = 0;
        return sa;
    }
    if n == 1 {
        sa[0] = 0;
        sa[1] = 1;
        return sa;
    }

    let mut is_s = vec![false; n + 1];
    is_s[n] = false;
    is_s[n - 1] = true;
    for i in (0..n - 1).rev() {
        is_s[i] = text[i] < text[i + 1] || (text[i] == text[i + 1] && is_s[i + 1]);
    }

    let mut bkt_sizes = vec![0u32; k];
    for &c in text {
        bkt_sizes[c as usize] += 1;
    }

    let mut bkt_ptr = vec![0u32; k];
    let mut sum = 0u32;
    for c in 0..k {
        sum += bkt_sizes[c];
        bkt_ptr[c] = sum;
    }

    let mut num_lms = 0usize;
    for (i, &ch) in text.iter().enumerate().take(n).skip(1) {
        if is_lms(&is_s, i) {
            let c = ch as usize;
            bkt_ptr[c] -= 1;
            sa[bkt_ptr[c] as usize] = i as u32;
            num_lms += 1;
        }
    }
    sa[n] = n as u32;

    induce_sort_gt(text, k, &is_s, &bkt_sizes, &mut sa, &mut bkt_ptr);

    if num_lms == 0 {
        return sa;
    }

    let mut lms_idx = 0usize;
    for i in 0..n {
        let p = sa[i] as usize;
        if is_lms(&is_s, p) {
            sa[lms_idx] = p as u32;
            lms_idx += 1;
        }
    }

    // Store LMS names in sa[num_lms..=n] indexed by p >> 1 (zero extra n/2 allocation!).
    let name_buf = &mut sa[num_lms..];
    name_buf.fill(EMPTY);

    let mut name = 0u32;
    let first_p = sa[0] as usize;
    sa[num_lms + (first_p >> 1)] = 0;
    let mut prev_p = first_p;

    for idx in 1..num_lms {
        let cur_p = sa[idx] as usize;
        let mut diff = false;
        let mut d = 0usize;
        loop {
            let pa = prev_p + d;
            let pb = cur_p + d;
            if pa == n || pb == n {
                if pa != pb {
                    diff = true;
                }
                break;
            }
            if text[pa] != text[pb] || is_s[pa] != is_s[pb] {
                diff = true;
                break;
            }
            if d > 0 {
                let la = is_lms(&is_s, pa);
                let lb = is_lms(&is_s, pb);
                if la || lb {
                    if la != lb {
                        diff = true;
                    }
                    break;
                }
            }
            d += 1;
        }
        if diff {
            name += 1;
        }
        sa[num_lms + (cur_p >> 1)] = name;
        prev_p = cur_p;
    }

    let mut s1 = Vec::with_capacity(num_lms);
    let mut lms_pos = Vec::with_capacity(num_lms);
    for i in 1..n {
        if is_lms(&is_s, i) {
            s1.push(sa[num_lms + (i >> 1)]);
            lms_pos.push(i as u32);
        }
    }

    let name_cnt = (name + 1) as usize;
    let sa1 = if name_cnt < num_lms {
        sais_u32_gt(&s1, name_cnt)
    } else {
        let mut direct = vec![0u32; num_lms + 1];
        for (i, &nm) in s1.iter().enumerate() {
            direct[nm as usize] = i as u32;
        }
        direct[num_lms] = num_lms as u32;
        direct
    };
    drop(s1);

    sa.fill(EMPTY);
    let mut sum = 0u32;
    for c in 0..k {
        sum += bkt_sizes[c];
        bkt_ptr[c] = sum;
    }
    for r in (0..num_lms).rev() {
        let p = lms_pos[sa1[r] as usize] as usize;
        let c = text[p] as usize;
        bkt_ptr[c] -= 1;
        sa[bkt_ptr[c] as usize] = p as u32;
    }
    sa[n] = n as u32;

    induce_sort_gt(text, k, &is_s, &bkt_sizes, &mut sa, &mut bkt_ptr);
    sa
}

/// Build the suffix array of a 2-bit DNA byte slice (`0..4`, values in `0..=3`)
/// using Bowtie 1 sentinel order (`A < C < G < T < $`).
/// Returns `sa` of length `dna.len() + 1`.
pub fn build_sa_dna_gt(dna: &[u8]) -> Vec<u32> {
    let n = dna.len();
    let mut sa = vec![EMPTY; n + 1];
    if n == 0 {
        sa[0] = 0;
        return sa;
    }
    if n == 1 {
        sa[0] = 0;
        sa[1] = 1;
        return sa;
    }

    let mut is_s = vec![0u64; ((n + 1) + 63) >> 6];
    // index n is L-type (0); index n-1 is S-type (1)
    set_bit(&mut is_s, n - 1);
    let mut next_s = true;
    for i in (0..n - 1).rev() {
        let a = unsafe { *dna.get_unchecked(i) };
        let b = unsafe { *dna.get_unchecked(i + 1) };
        let cur_s = a < b || (a == b && next_s);
        if cur_s {
            set_bit(&mut is_s, i);
        }
        next_s = cur_s;
    }

    let mut bkt_sizes = [0u32; 4];
    for &c in dna {
        bkt_sizes[c as usize] += 1;
    }

    let mut bkt_ptr = [0u32; 4];
    let mut sum = 0u32;
    for c in 0..4 {
        sum += bkt_sizes[c];
        bkt_ptr[c] = sum;
    }

    let mut num_lms = 0usize;
    for i in 1..n {
        if is_lms_bits(&is_s, i) {
            let c = unsafe { *dna.get_unchecked(i) } as usize;
            bkt_ptr[c] -= 1;
            sa[bkt_ptr[c] as usize] = i as u32;
            num_lms += 1;
        }
    }
    sa[n] = n as u32;

    induce_sort_u8_gt(dna, &is_s, &bkt_sizes, &mut sa);

    if num_lms == 0 {
        return sa;
    }

    let mut lms_idx = 0usize;
    for i in 0..n {
        let p = sa[i] as usize;
        if is_lms_bits(&is_s, p) {
            sa[lms_idx] = p as u32;
            lms_idx += 1;
        }
    }

    // Store names in sa[num_lms..=n] indexed by (p >> 1)
    sa[num_lms..].fill(EMPTY);
    let mut name = 0u32;
    let first_p = sa[0] as usize;
    sa[num_lms + (first_p >> 1)] = 0;
    let mut prev_p = first_p;

    for idx in 1..num_lms {
        let cur_p = sa[idx] as usize;
        let mut diff = false;
        let mut d = 0usize;
        loop {
            let pa = prev_p + d;
            let pb = cur_p + d;
            if pa == n || pb == n {
                if pa != pb {
                    diff = true;
                }
                break;
            }
            if dna[pa] != dna[pb] || get_bit(&is_s, pa) != get_bit(&is_s, pb) {
                diff = true;
                break;
            }
            if d > 0 {
                let la = is_lms_bits(&is_s, pa);
                let lb = is_lms_bits(&is_s, pb);
                if la || lb {
                    if la != lb {
                        diff = true;
                    }
                    break;
                }
            }
            d += 1;
        }
        if diff {
            name += 1;
        }
        sa[num_lms + (cur_p >> 1)] = name;
        prev_p = cur_p;
    }

    let mut s1 = Vec::with_capacity(num_lms);
    let mut lms_pos = Vec::with_capacity(num_lms);
    for i in 1..n {
        if is_lms_bits(&is_s, i) {
            s1.push(sa[num_lms + (i >> 1)]);
            lms_pos.push(i as u32);
        }
    }

    let name_cnt = (name + 1) as usize;
    let sa1 = if name_cnt < num_lms {
        sais_u32_gt(&s1, name_cnt)
    } else {
        let mut direct = vec![0u32; num_lms + 1];
        for (i, &nm) in s1.iter().enumerate() {
            direct[nm as usize] = i as u32;
        }
        direct[num_lms] = num_lms as u32;
        direct
    };
    drop(s1);

    sa.fill(EMPTY);
    let mut sum = 0u32;
    for c in 0..4 {
        sum += bkt_sizes[c];
        bkt_ptr[c] = sum;
    }
    for r in (0..num_lms).rev() {
        let p = lms_pos[sa1[r] as usize] as usize;
        let c = unsafe { *dna.get_unchecked(p) } as usize;
        bkt_ptr[c] -= 1;
        sa[bkt_ptr[c] as usize] = p as u32;
    }
    sa[n] = n as u32;

    induce_sort_u8_gt(dna, &is_s, &bkt_sizes, &mut sa);
    sa
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_sa_gt(dna: &[u8]) -> Vec<u32> {
        let n = dna.len();
        let mut sa: Vec<u32> = (0..=n as u32).collect();
        sa.sort_by(|&a, &b| {
            let mut i = a as usize;
            let mut j = b as usize;
            loop {
                let ca = if i < n { dna[i] } else { 4 };
                let cb = if j < n { dna[j] } else { 4 };
                if ca != cb {
                    return ca.cmp(&cb);
                }
                i += 1;
                j += 1;
            }
        });
        sa
    }

    #[test]
    fn sais_gt_matches_brute_force_exhaustive_edge_cases() {
        let fixed: &[&[u8]] = &[
            &[],
            &[0],
            &[3],
            &[0, 0, 0, 0, 0],
            &[3, 3, 3, 3, 3],
            &[0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3],
            &[3, 2, 1, 0, 3, 2, 1, 0],
            &[0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1],
            &[2, 2, 2, 0, 0, 0, 1, 1, 1],
        ];
        for s in fixed {
            assert_eq!(build_sa_dna_gt(s), brute_sa_gt(s), "failed on {:?}", s);
        }
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for case in 0..400 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let len = (case % 89) + 1;
            let alph = if case % 3 == 0 { 2 } else { 4 };
            let mut s = Vec::with_capacity(len);
            for _ in 0..len {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                s.push(((state >> 33) as u8) % alph);
            }
            assert_eq!(build_sa_dna_gt(&s), brute_sa_gt(&s), "failed on case {case} len {len}");
        }
    }
}
