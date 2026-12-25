//! 136 canonical tetranucleotide frequency (TNF) extraction and Q14 quantization.

use crate::simd::mb2_count_tnf_seq;

pub const TNF_DIM: usize = 136;
pub const TNF_PAD: usize = 160;
pub const TNF_SCALE: f32 = 14000.0;

/// Build 256-entry lookup table mapping each 8-bit 4-mer (2 bits/base: A=0,C=1,G=2,T=3)
/// to its canonical index in 0..136 under reverse-complement equivalence.
pub fn build_canon_lut() -> [u8; 256] {
    let mut lut = [0u8; 256];
    let mut map = [255u8; 256];
    let mut next_id = 0u8;

    for kmer in 0u32..256 {
        let rc = revcomp_4mer(kmer);
        let canon = kmer.min(rc) as usize;
        if map[canon] == 255 {
            map[canon] = next_id;
            next_id += 1;
        }
        lut[kmer as usize] = map[canon];
    }
    debug_assert_eq!(next_id as usize, TNF_DIM);
    lut
}

#[inline]
fn revcomp_4mer(w: u32) -> u32 {
    let b0 = (w >> 6) & 3;
    let b1 = (w >> 4) & 3;
    let b2 = (w >> 2) & 3;
    let b3 = w & 3;
    ((3 - b3) << 6) | ((3 - b2) << 4) | ((3 - b1) << 2) | (3 - b0)
}

/// Extract unit-L2-normalized 136-dim TNF and its exact Q14 (scale=14000) padded int16 vector.
pub fn extract_tnf_one(seq: &[u8], canon_lut: &[u8; 256], out_q14: &mut [i16], mut out_f32: Option<&mut [f32]>) {
    let mut counts = [0u32; TNF_DIM];
    unsafe {
        mb2_count_tnf_seq(seq.as_ptr(), seq.len(), canon_lut.as_ptr(), counts.as_mut_ptr());
    }
    let mut sum_sq = 0.0f64;
    let mut total = 0.0f64;
    for &c in &counts {
        total += c as f64;
    }
    if total <= 0.0 {
        // Uniform fallback for all-N contig
        let val = (1.0 / (TNF_DIM as f64).sqrt()) as f32;
        let q = (val * TNF_SCALE + 0.5) as i16;
        for slot in out_q14.iter_mut().take(TNF_DIM) {
            *slot = q;
        }
        for slot in out_q14.iter_mut().take(TNF_PAD).skip(TNF_DIM) {
            *slot = 0;
        }
        if let Some(fbuf) = out_f32 {
            for slot in fbuf.iter_mut().take(TNF_DIM) {
                *slot = val;
            }
        }
        return;
    }

    let inv_tot = 1.0 / total;
    let mut freq = [0.0f64; TNF_DIM];
    for k in 0..TNF_DIM {
        let f = (counts[k] as f64) * inv_tot;
        freq[k] = f;
        sum_sq += f * f;
    }
    let inv_norm = if sum_sq > 0.0 { 1.0 / sum_sq.sqrt() } else { 0.0 };

    for k in 0..TNF_DIM {
        let v = (freq[k] * inv_norm) as f32;
        let q = (v * TNF_SCALE + 0.5).floor() as i32;
        out_q14[k] = q.clamp(-14000, 14000) as i16;
        if let Some(ref mut fbuf) = out_f32 {
            fbuf[k] = v;
        }
    }
    for slot in out_q14.iter_mut().take(TNF_PAD).skip(TNF_DIM) {
        *slot = 0;
    }
}

/// Compute effective clamped inverse length for TNF variance scaling.
#[inline]
pub fn clamped_inv_len(len: usize) -> f32 {
    let clamped = len.clamp(1000, 50_000) as f32;
    1.0f32 / clamped
}

/// Extract TNF Q14 matrix [n_contigs * TNF_PAD] in parallel using std::thread::scope.
pub fn extract_tnf_parallel(seqs: &[&[u8]], num_threads: usize) -> (Vec<i16>, Vec<f32>) {
    let n = seqs.len();
    let canon_lut = build_canon_lut();
    let mut tnf_q14 = vec![0i16; n * TNF_PAD];
    let mut tnf_f32 = vec![0.0f32; n * TNF_DIM];

    let threads = num_threads.max(1).min(n.max(1));
    if threads <= 1 || n < 64 {
        for i in 0..n {
            extract_tnf_one(
                seqs[i],
                &canon_lut,
                &mut tnf_q14[i * TNF_PAD..(i + 1) * TNF_PAD],
                Some(&mut tnf_f32[i * TNF_DIM..(i + 1) * TNF_DIM]),
            );
        }
        return (tnf_q14, tnf_f32);
    }

    let chunk = n.div_ceil(threads);
    std::thread::scope(|s| {
        let mut q_rem = tnf_q14.as_mut_slice();
        let mut f_rem = tnf_f32.as_mut_slice();
        let mut start = 0usize;
        while start < n {
            let take = (n - start).min(chunk);
            let (q_slice, q_next) = q_rem.split_at_mut(take * TNF_PAD);
            let (f_slice, f_next) = f_rem.split_at_mut(take * TNF_DIM);
            q_rem = q_next;
            f_rem = f_next;
            let seq_slice = &seqs[start..start + take];
            let lut_ref = &canon_lut;
            s.spawn(move || {
                for local in 0..take {
                    extract_tnf_one(
                        seq_slice[local],
                        lut_ref,
                        &mut q_slice[local * TNF_PAD..(local + 1) * TNF_PAD],
                        Some(&mut f_slice[local * TNF_DIM..(local + 1) * TNF_DIM]),
                    );
                }
            });
            start += take;
        }
    });

    (tnf_q14, tnf_f32)
}
