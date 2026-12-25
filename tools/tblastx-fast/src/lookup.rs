//! Flat neighborhood word lookup table builder for 6-frame translated query blocks.
//! Supports `word_size == 3` (`20^3 = 8,000` dense CSR + 1 KB presence bitset) and
//! `word_size == 2` (`20^2 = 400` dense CSR).
//!
//! Frame-aligned block partitioning guarantees 100% collision-free, bit-exact equivalence
//! between L2-resident CPU super-blocks (`<= 61,440` aa) and GPU shared-memory blocks (`<= 2,048` aa).

use crate::alphabet::{AA_SENTINEL, NUM_STD_AA};
use crate::cuda::CudaQueryBlockMeta;
use crate::matrix::ScoreMatrix;
use crate::simd::{CPU_SUPER_MAX, Q_BLOCK_MAX};

#[derive(Clone, Debug)]
pub struct QueryFrameMeta {
    pub q_idx: u32,
    pub frame: i8,
    pub concat_start: u32,
    pub len: u32,
    pub unmasked_aa: Vec<u8>,
}

pub struct QueryIndex {
    pub q_concat: Vec<u8>,
    pub frames: Vec<QueryFrameMeta>,
    pub blocks: Vec<CudaQueryBlockMeta>,
    pub all_offsets: Vec<u32>,
    pub all_entries: Vec<u16>,
    pub all_bitsets: Vec<u32>,
    pub word_size: u32,
    pub table_size: u32,
    pub bitset_words: u32,
}

impl QueryIndex {
    #[inline]
    pub fn find_frame(&self, q_pos: u32) -> Option<&QueryFrameMeta> {
        let idx = self.frames.partition_point(|f| f.concat_start <= q_pos);
        if idx == 0 {
            return None;
        }
        let f = &self.frames[idx - 1];
        if q_pos < f.concat_start + f.len {
            Some(f)
        } else {
            None
        }
    }

    #[allow(clippy::type_complexity)]
    pub fn build(
        frame_inputs: Vec<(u32, i8, Vec<u8>, Vec<u8>, Vec<u8>)>,
        mat: &ScoreMatrix,
        word_size: u32,
        threshold: i32,
        for_gpu: bool,
    ) -> Result<Self, String> {
        if word_size != 2 && word_size != 3 {
            return Err(format!(
                "tblastx-fast dense lookup supports -word_size 2 or 3 (got {word_size})"
            ));
        }
        let table_size: usize = if word_size == 3 { 8000 } else { 400 };
        let bitset_words: usize = table_size.div_ceil(32);

        let mut q_concat = Vec::new();
        let mut q_seed_concat = Vec::new();
        q_concat.push(AA_SENTINEL);
        q_seed_concat.push(AA_SENTINEL);

        let mut frames = Vec::with_capacity(frame_inputs.len());
        for (q_idx, frame, unmasked_aa, ext_aa, seed_aa) in frame_inputs {
            debug_assert_eq!(unmasked_aa.len(), ext_aa.len());
            debug_assert_eq!(unmasked_aa.len(), seed_aa.len());
            let concat_start = q_concat.len() as u32;
            let len = ext_aa.len() as u32;
            q_concat.extend_from_slice(&ext_aa);
            q_concat.push(AA_SENTINEL);
            q_seed_concat.extend_from_slice(&seed_aa);
            q_seed_concat.push(AA_SENTINEL);
            frames.push(QueryFrameMeta {
                q_idx,
                frame,
                concat_start,
                len,
                unmasked_aa,
            });
        }

        // Partition frames into spans `(q_base, span_len)`:
        // - Whole frames <= Q_BLOCK_MAX are packed greedily up to `block_cap` (2048 on GPU, 61440 on CPU).
        // - Any rare single frame > Q_BLOCK_MAX is split at exact Q_BLOCK_MAX slices on BOTH CPU and GPU
        //   so CPU and GPU always execute identical diagonal transitions.
        let block_cap = if for_gpu { Q_BLOCK_MAX } else { CPU_SUPER_MAX };
        let mut spans: Vec<(usize, usize)> = Vec::new();
        let mut cur_start: Option<usize> = None;
        let mut cur_end: usize = 0;

        for f in &frames {
            let f_start = f.concat_start as usize;
            let f_len = f.len as usize;
            let f_end = f_start + f_len;
            if f_len > Q_BLOCK_MAX {
                // Flush current packed group first
                if let Some(cs) = cur_start.take() {
                    spans.push((cs, cur_end - cs));
                }
                let mut pos = f_start;
                while pos < f_end {
                    let slen = Q_BLOCK_MAX.min(f_end - pos);
                    spans.push((pos, slen));
                    pos += slen;
                }
            } else {
                match cur_start {
                    None => {
                        cur_start = Some(f_start);
                        cur_end = f_end;
                    }
                    Some(cs) => {
                        if f_end - cs <= block_cap {
                            cur_end = f_end;
                        } else {
                            spans.push((cs, cur_end - cs));
                            cur_start = Some(f_start);
                            cur_end = f_end;
                        }
                    }
                }
            }
        }
        if let Some(cs) = cur_start {
            spans.push((cs, cur_end - cs));
        }

        // Precompute per-AA max row score for fast neighborhood pruning
        let mut max_row = [-128i32; NUM_STD_AA];
        for (a, slot) in max_row.iter_mut().enumerate().take(NUM_STD_AA) {
            let mut m = -128i32;
            for b in 0..NUM_STD_AA {
                m = m.max(mat.score(a as u8, b as u8));
            }
            *slot = m;
        }

        let mut nbr_cache: Vec<Option<Vec<u16>>> = vec![None; table_size];
        let mut blocks = Vec::with_capacity(spans.len());
        let mut all_offsets = Vec::new();
        let mut all_entries = Vec::new();
        let mut all_bitsets = Vec::new();

        let total_len = q_seed_concat.len();
        let ws = word_size as usize;
        let mut counts = vec![0u32; table_size];
        let mut cursors = vec![0u32; table_size];

        for (q_base, block_len) in spans {
            if block_len < ws {
                continue;
            }
            counts.fill(0);
            let mut any_word = false;
            for local in 0..block_len {
                let p = q_base + local;
                if p + ws > total_len {
                    break;
                }
                let code = encode_word_at(&q_seed_concat, p, ws);
                if code == usize::MAX {
                    continue;
                }
                let nbrs =
                    get_or_compute_neighbors(&mut nbr_cache, code, word_size, mat, &max_row, threshold);
                if !nbrs.is_empty() {
                    any_word = true;
                    for &w in nbrs {
                        counts[w as usize] += 1;
                    }
                }
            }

            if !any_word {
                continue;
            }

            let off_base = all_offsets.len() as u32;
            let ent_base = all_entries.len() as u32;
            let bitset_base = all_bitsets.len() as u32;

            all_offsets.reserve(table_size + 1);
            all_bitsets.resize(all_bitsets.len() + bitset_words, 0u32);
            let bs_slice = &mut all_bitsets[bitset_base as usize..];

            let mut running = 0u32;
            for w in 0..table_size {
                all_offsets.push(running);
                cursors[w] = running;
                let c = counts[w];
                if c > 0 {
                    bs_slice[w >> 5] |= 1u32 << (w & 31);
                    running += c;
                }
            }
            all_offsets.push(running);

            let start_ent = all_entries.len();
            all_entries.resize(start_ent + running as usize, 0u16);
            let ent_slice = &mut all_entries[start_ent..];

            for local in 0..block_len {
                let p = q_base + local;
                if p + ws > total_len {
                    break;
                }
                let code = encode_word_at(&q_seed_concat, p, ws);
                if code == usize::MAX {
                    continue;
                }
                for &w in
                    get_or_compute_neighbors(&mut nbr_cache, code, word_size, mat, &max_row, threshold)
                {
                    let wu = w as usize;
                    let dst = cursors[wu] as usize;
                    ent_slice[dst] = local as u16;
                    cursors[wu] += 1;
                }
            }

            blocks.push(CudaQueryBlockMeta {
                q_base: q_base as u32,
                q_len: block_len as u32,
                off_base,
                ent_base,
                bitset_base,
                _pad: 0,
            });
        }

        Ok(Self {
            q_concat,
            frames,
            blocks,
            all_offsets,
            all_entries,
            all_bitsets,
            word_size,
            table_size: table_size as u32,
            bitset_words: bitset_words as u32,
        })
    }
}

fn get_or_compute_neighbors<'a>(
    nbr_cache: &'a mut [Option<Vec<u16>>],
    word: usize,
    word_size: u32,
    mat: &ScoreMatrix,
    max_row: &[i32; NUM_STD_AA],
    threshold: i32,
) -> &'a [u16] {
    if nbr_cache[word].is_none() {
        let mut v = Vec::new();
        if word_size == 3 {
            let a = word / 400;
            let b = (word % 400) / 20;
            let c = word % 20;
            let mbc = max_row[b] + max_row[c];
            let mc = max_row[c];
            for x in 0..NUM_STD_AA {
                let s0 = mat.score(a as u8, x as u8);
                if s0 + mbc < threshold {
                    continue;
                }
                let x400 = x * 400;
                for y in 0..NUM_STD_AA {
                    let s1 = s0 + mat.score(b as u8, y as u8);
                    if s1 + mc < threshold {
                        continue;
                    }
                    let xy = x400 + y * 20;
                    for z in 0..NUM_STD_AA {
                        if s1 + mat.score(c as u8, z as u8) >= threshold {
                            v.push((xy + z) as u16);
                        }
                    }
                }
            }
        } else {
            let a = word / 20;
            let b = word % 20;
            let mb = max_row[b];
            for x in 0..NUM_STD_AA {
                let s0 = mat.score(a as u8, x as u8);
                if s0 + mb < threshold {
                    continue;
                }
                let x20 = x * 20;
                for y in 0..NUM_STD_AA {
                    if s0 + mat.score(b as u8, y as u8) >= threshold {
                        v.push((x20 + y) as u16);
                    }
                }
            }
        }
        nbr_cache[word] = Some(v);
    }
    nbr_cache[word].as_deref().unwrap()
}

#[inline]
fn encode_word_at(seq: &[u8], pos: usize, ws: usize) -> usize {
    if ws == 3 {
        let a = seq[pos] as usize;
        let b = seq[pos + 1] as usize;
        let c = seq[pos + 2] as usize;
        if a < NUM_STD_AA && b < NUM_STD_AA && c < NUM_STD_AA {
            a * 400 + b * 20 + c
        } else {
            usize::MAX
        }
    } else {
        let a = seq[pos] as usize;
        let b = seq[pos + 1] as usize;
        if a < NUM_STD_AA && b < NUM_STD_AA {
            a * 20 + b
        } else {
            usize::MAX
        }
    }
}
