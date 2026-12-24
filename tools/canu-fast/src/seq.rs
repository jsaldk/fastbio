use crate::cli::SimdMode;
use crate::simd;

#[derive(Clone, Debug)]
pub struct Read {
    pub id: String,
    pub seq: Vec<u8>, // 2-bit codes: 0=A, 1=C, 2=G, 3=T, 4=N
}

impl Read {
    pub fn len(&self) -> usize {
        self.seq.len()
    }

    pub fn is_empty(&self) -> bool {
        self.seq.is_empty()
    }
}

#[inline]
pub fn decode_base(code: u8) -> u8 {
    match code {
        0 => b'A',
        1 => b'C',
        2 => b'G',
        3 => b'T',
        _ => b'N',
    }
}

pub fn decode_seq(seq: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(seq.len());
    for &b in seq {
        out.push(decode_base(b));
    }
    out
}

pub fn encode_seq(mode: SimdMode, ascii: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; ascii.len()];
    simd::encode_acgt(mode, ascii, &mut out);
    out
}

pub fn revcomp(mode: SimdMode, seq: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; seq.len()];
    simd::revcomp_2bit(mode, seq, &mut out);
    out
}

#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

#[derive(Clone, Copy, Debug)]
pub struct Minimizer {
    pub hash: u64,
    pub pos: u32,
    pub strand: u8, // 0 = forward canonical, 1 = reverse canonical
}

/// Extract deterministic canonical (k, w)-minimizers from a 2-bit encoded read.
pub fn extract_minimizers(seq: &[u8], k: usize, w: usize) -> Vec<Minimizer> {
    if k == 0 || k > 31 || seq.len() < k {
        return Vec::new();
    }
    let w = w.max(1);
    let mask: u64 = (1u64 << (2 * k)) - 1;
    let shift: u32 = (2 * (k - 1)) as u32;

    let mut kmers: Vec<Minimizer> = Vec::with_capacity(seq.len().saturating_sub(k - 1));
    let mut fwd: u64 = 0;
    let mut rev: u64 = 0;
    let mut run = 0usize;

    for (i, &c) in seq.iter().enumerate() {
        if c >= 4 {
            run = 0;
            fwd = 0;
            rev = 0;
            continue;
        }
        fwd = ((fwd << 2) | (c as u64)) & mask;
        rev = (rev >> 2) | (((3 - c) as u64) << shift);
        run += 1;
        if run >= k {
            let (canon, strand) = if fwd <= rev { (fwd, 0u8) } else { (rev, 1u8) };
            let h = splitmix64(canon);
            kmers.push(Minimizer {
                hash: h,
                pos: (i + 1 - k) as u32,
                strand,
            });
        } else {
            // Keep placeholder? Skip invalid kmers cleanly by pushing sentinel.
            kmers.push(Minimizer {
                hash: u64::MAX,
                pos: i as u32,
                strand: 0,
            });
        }
    }

    if kmers.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::with_capacity((kmers.len() / w) + 4);
    let mut last_pos = u32::MAX;
    let mut last_hash = u64::MAX;

    if kmers.len() <= w {
        let mut best = kmers[0];
        for &m in &kmers[1..] {
            if m.hash < best.hash {
                best = m;
            }
        }
        if best.hash != u64::MAX {
            out.push(best);
        }
        return out;
    }

    // Simple monotonic deque sliding window minimum over hashes.
    let mut dq: std::collections::VecDeque<usize> = std::collections::VecDeque::with_capacity(w + 1);
    for i in 0..kmers.len() {
        let h = kmers[i].hash;
        while let Some(&back) = dq.back() {
            if kmers[back].hash >= h {
                dq.pop_back();
            } else {
                break;
            }
        }
        dq.push_back(i);
        if let Some(&front) = dq.front() {
            if i >= w && front <= i - w {
                dq.pop_front();
            }
        }
        if i + 1 >= w {
            if let Some(&best_idx) = dq.front() {
                let best = kmers[best_idx];
                if best.hash != u64::MAX && (best.pos != last_pos || best.hash != last_hash) {
                    out.push(best);
                    last_pos = best.pos;
                    last_hash = best.hash;
                }
            }
        }
    }
    out
}

/// Extract deterministic bottom-S sorted unique canonical k-mer hashes for MinHash overlap discovery.
pub fn extract_minhash_sketch(seq: &[u8], k: usize, sketch_len: usize) -> Vec<u64> {
    if k == 0 || k > 31 || seq.len() < k || sketch_len == 0 {
        return Vec::new();
    }
    let mask: u64 = (1u64 << (2 * k)) - 1;
    let shift: u32 = (2 * (k - 1)) as u32;
    let mut fwd: u64 = 0;
    let mut rev: u64 = 0;
    let mut run = 0usize;

    let mut hashes: Vec<u64> = Vec::with_capacity(seq.len());
    for &c in seq {
        if c >= 4 {
            run = 0;
            fwd = 0;
            rev = 0;
            continue;
        }
        fwd = ((fwd << 2) | (c as u64)) & mask;
        rev = (rev >> 2) | (((3 - c) as u64) << shift);
        run += 1;
        if run >= k {
            let canon = if fwd <= rev { fwd } else { rev };
            hashes.push(splitmix64(canon));
        }
    }
    hashes.sort_unstable();
    hashes.dedup();
    if hashes.len() > sketch_len {
        hashes.truncate(sketch_len);
    }
    hashes
}
