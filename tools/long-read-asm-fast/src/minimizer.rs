use std::collections::VecDeque;

#[inline]
pub fn base_to_2bit(b: u8) -> Option<u8> {
    match b {
        b'A' | b'a' => Some(0),
        b'C' | b'c' => Some(1),
        b'G' | b'g' => Some(2),
        b'T' | b't' => Some(3),
        _ => None,
    }
}

#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b.to_ascii_uppercase() as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

pub fn homopolymer_compress_into(seq: &[u8], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(seq.len());
    let mut prev: u8 = 0;
    for &b in seq {
        let up = b.to_ascii_uppercase();
        if up != prev {
            out.push(up);
            prev = up;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MinimizerHit {
    pub hash: u64,
    pub hpc_pos: u32,
}

pub fn extract_hpc_minimizers_into(
    seq: &[u8],
    k: usize,
    w: usize,
    hpc_buf: &mut Vec<u8>,
    window: &mut VecDeque<(usize, u64)>,
    out: &mut Vec<MinimizerHit>,
) {
    out.clear();
    if k == 0 || k > 31 || w == 0 {
        return;
    }
    homopolymer_compress_into(seq, hpc_buf);
    if hpc_buf.len() < k {
        return;
    }

    let mask: u64 = (1u64 << (2 * k)) - 1;
    let rc_shift: usize = 2 * (k - 1);
    let mut fwd: u64 = 0;
    let mut rev: u64 = 0;
    let mut valid_len: usize = 0;
    let mut last_emitted_pos: Option<usize> = None;
    let mut kmer_idx: usize = 0;
    window.clear();

    for &b in hpc_buf.iter() {
        let Some(code) = base_to_2bit(b) else {
            fwd = 0;
            rev = 0;
            valid_len = 0;
            window.clear();
            continue;
        };
        fwd = ((fwd << 2) | (code as u64)) & mask;
        rev = (rev >> 2) | (((3 - code) as u64) << rc_shift);
        valid_len += 1;

        if valid_len < k {
            continue;
        }

        let cur_idx = kmer_idx;
        kmer_idx += 1;
        let canonical = fwd.min(rev);
        let h = splitmix64(canonical);

        while let Some(&(_, back_h)) = window.back() {
            if back_h >= h {
                window.pop_back();
            } else {
                break;
            }
        }
        window.push_back((cur_idx, h));

        let min_allowed = cur_idx.saturating_sub(w - 1);
        while let Some(&(front_idx, _)) = window.front() {
            if front_idx < min_allowed {
                window.pop_front();
            } else {
                break;
            }
        }

        if valid_len >= k + w - 1 {
            if let Some(&(m_idx, m_h)) = window.front() {
                if last_emitted_pos != Some(m_idx) {
                    out.push(MinimizerHit {
                        hash: m_h,
                        hpc_pos: m_idx as u32,
                    });
                    last_emitted_pos = Some(m_idx);
                }
            }
        }
    }

    if out.is_empty() {
        if let Some(&(m_idx, m_h)) = window.front() {
            out.push(MinimizerHit {
                hash: m_h,
                hpc_pos: m_idx as u32,
            });
        }
    }
}
