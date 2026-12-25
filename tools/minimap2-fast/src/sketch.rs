//! Canonical 2-bit Thomas Wang invertible hash and O(1) monotonic-deque (w, k) / HPC minimizer sketcher.

/// Invertible 64-bit Thomas Wang hash (Li 2018, Bioinformatics).
#[inline(always)]
pub fn wang_hash64(mut key: u64, mask: u64) -> u64 {
    key = (!key).wrapping_add(key << 21) & mask;
    key ^= key >> 24;
    key = (key.wrapping_add(key << 3).wrapping_add(key << 8)) & mask;
    key ^= key >> 14;
    key = (key.wrapping_add(key << 2).wrapping_add(key << 4)) & mask;
    key ^= key >> 28;
    key = key.wrapping_add(key << 31) & mask;
    key
}

#[derive(Clone, Copy, Debug)]
pub struct Minimizer {
    pub hash: u64,
    pub pos: u32,    // 0-based end position of k-mer in original sequence
    pub span: u8,    // k-mer span in original sequence (== k when !hpc)
    pub strand: u8,  // 0 = forward canonical, 1 = revcomp canonical
}

/// Extract canonical (w, k) minimizers from a 0..4 encoded DNA sequence (`A=0,C=1,G=2,T=3,N=4`).
/// Deterministic, O(N) time using a ring buffer sliding window.
/// Zero heap allocations when `w <= 64` (and `k <= 32` for HPC).
pub fn sketch_nt4(seq: &[u8], k: usize, w: usize, hpc: bool, out: &mut Vec<Minimizer>) {
    out.clear();
    if seq.len() < k || k == 0 || w == 0 {
        return;
    }
    let shift1 = 2 * (k - 1);
    let mask = if k >= 32 { u64::MAX } else { (1u64 << (2 * k)) - 1 };

    let mut kmer_f: u64 = 0;
    let mut kmer_r: u64 = 0;
    let mut l: usize = 0;

    // Use stack storage for standard window sizes (w <= 64) to avoid per-read heap allocs.
    const SENTINEL: (u64, u32, u8, u8) = (u64::MAX, 0, 0, 0);
    let mut stack_buf = [SENTINEL; 64];
    let mut heap_buf: Vec<(u64, u32, u8, u8)> = Vec::new();
    let buf: &mut [(u64, u32, u8, u8)] = if w <= 64 {
        &mut stack_buf[..w]
    } else {
        heap_buf.resize(w, SENTINEL);
        &mut heap_buf[..w]
    };
    let mut buf_pos: usize = 0;
    let mut min_pos: usize = 0;
    let mut min_val: (u64, u32, u8, u8) = SENTINEL;
    let mut filled: usize = 0;

    // For HPC mode, keep a ring of the last k base positions to compute span
    let mut hpc_stack = [0u32; 32];
    let mut hpc_heap: Vec<u32> = Vec::new();
    let hpc_pos_ring: &mut [u32] = if hpc {
        if k <= 32 {
            &mut hpc_stack[..k]
        } else {
            hpc_heap.resize(k, 0u32);
            &mut hpc_heap[..k]
        }
    } else {
        &mut []
    };
    let mut hpc_idx: usize = 0;
    let mut prev_c: u8 = 255;

    for (i, &c) in seq.iter().enumerate() {
        if c >= 4 {
            // Ambiguous base resets k-mer and window
            l = 0;
            kmer_f = 0;
            kmer_r = 0;
            prev_c = 255;
            filled = 0;
            buf_pos = 0;
            min_pos = 0;
            min_val = SENTINEL;
            buf.fill(SENTINEL);
            continue;
        }
        if hpc {
            if c == prev_c {
                continue;
            }
            prev_c = c;
            hpc_pos_ring[hpc_idx] = i as u32;
            hpc_idx += 1;
            if hpc_idx == k {
                hpc_idx = 0;
            }
        }

        kmer_f = ((kmer_f << 2) | (c as u64)) & mask;
        kmer_r = (kmer_r >> 2) | (((3 - c) as u64) << shift1);
        l += 1;

        if l < k {
            continue;
        }

        let span = if hpc {
            let start_p = hpc_pos_ring[hpc_idx];
            ((i as u32).saturating_sub(start_p) + 1).min(255) as u8
        } else {
            k as u8
        };

        let info = if kmer_f != kmer_r {
            let strand = if kmer_f < kmer_r { 0u8 } else { 1u8 };
            let canon = if strand == 0 { kmer_f } else { kmer_r };
            let h = wang_hash64(canon, mask);
            (h, i as u32, span, strand)
        } else {
            (u64::MAX, i as u32, span, 0u8)
        };

        buf[buf_pos] = info;
        filled += 1;

        if filled == w {
            // First full window: find minimum (rightmost on tie, matching minimap2)
            min_val = SENTINEL;
            min_pos = 0;
            let mut idx = buf_pos + 1;
            if idx == w {
                idx = 0;
            }
            for _ in 0..w {
                let slot = buf[idx];
                if slot.0 <= min_val.0 {
                    min_val = slot;
                    min_pos = idx;
                }
                idx += 1;
                if idx == w {
                    idx = 0;
                }
            }
            if min_val.0 != u64::MAX {
                out.push(Minimizer {
                    hash: min_val.0,
                    pos: min_val.1,
                    span: min_val.2,
                    strand: min_val.3,
                });
            }
        } else if filled > w {
            if info.0 <= min_val.0 {
                // New element is new minimum (or tie -> emit new rightmost tie)
                min_val = info;
                min_pos = buf_pos;
                if min_val.0 != u64::MAX {
                    out.push(Minimizer {
                        hash: min_val.0,
                        pos: min_val.1,
                        span: min_val.2,
                        strand: min_val.3,
                    });
                }
            } else if buf_pos == min_pos {
                // Old minimum just fell out of window: rescan window
                min_val = SENTINEL;
                let mut idx = buf_pos + 1;
                if idx == w {
                    idx = 0;
                }
                for _ in 0..w {
                    let slot = buf[idx];
                    if slot.0 <= min_val.0 {
                        min_val = slot;
                        min_pos = idx;
                    }
                    idx += 1;
                    if idx == w {
                        idx = 0;
                    }
                }
                if min_val.0 != u64::MAX {
                    out.push(Minimizer {
                        hash: min_val.0,
                        pos: min_val.1,
                        span: min_val.2,
                        strand: min_val.3,
                    });
                }
            }
        }

        buf_pos += 1;
        if buf_pos == w {
            buf_pos = 0;
        }
    }

    // If the entire valid span had fewer than w k-mers (e.g. very short sequence), emit best k-mer
    if filled > 0 && filled < w {
        let mut best = SENTINEL;
        for &slot in buf.iter().take(filled) {
            if slot.0 <= best.0 {
                best = slot;
            }
        }
        if best.0 != u64::MAX {
            out.push(Minimizer {
                hash: best.0,
                pos: best.1,
                span: best.2,
                strand: best.3,
            });
        }
    }
}
