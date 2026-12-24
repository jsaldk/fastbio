//! Stage-1 PSIPRED v4.0 ensemble inference (CPU SIMD multi-threaded + GPU batched).

use std::fmt::Write as _;
use std::os::raw::c_int;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::cuda::OwnedCudaSession;
use crate::mtx::{Stage1FeatSlab, S1_FEAT_DIM, S1_NUM_IN};
use crate::simd::{stage1_tile, S1_EXT_IN, TILE_B};
use crate::weights::Stage1Weights;

/// Execute Stage-1 ensemble inference across all residues in `slab` on CPU using `simd_level`
/// and `threads` workers. Returns `[n_res][3]` confidence-weighted `[C, H, E]` scores.
pub fn run_stage1_cpu(
    slab: &Stage1FeatSlab,
    models: &[Stage1Weights],
    simd_level: c_int,
    threads: usize,
) -> Vec<[f32; 3]> {
    let n_res = slab.res_feat_row.len();
    if n_res == 0 {
        return Vec::new();
    }
    let n_tiles = n_res.div_ceil(TILE_B);
    let n_workers = threads.max(1).min(n_tiles);
    let mut out = vec![[0.0f32; 3]; n_res];

    if n_workers == 1 {
        let mut scratch = Stage1Scratch::new();
        for tile_idx in 0..n_tiles {
            let start = tile_idx * TILE_B;
            let count = (n_res - start).min(TILE_B);
            eval_tile(
                slab,
                models,
                simd_level,
                start,
                count,
                &mut scratch,
                &mut out[start..start + count],
            );
        }
        return out;
    }

    let next_tile = AtomicUsize::new(0);
    // Safety: each tile owns a strictly disjoint slice `start..start+count` of `out`.
    let out_addr = out.as_mut_ptr() as usize;

    std::thread::scope(|s| {
        for _ in 0..n_workers {
            let next_tile = &next_tile;
            s.spawn(move || {
                let mut scratch = Stage1Scratch::new();
                loop {
                    let tile_idx = next_tile.fetch_add(1, Ordering::Relaxed);
                    if tile_idx >= n_tiles {
                        break;
                    }
                    let start = tile_idx * TILE_B;
                    let count = (n_res - start).min(TILE_B);
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (out_addr as *mut [f32; 3]).add(start),
                            count,
                        )
                    };
                    eval_tile(slab, models, simd_level, start, count, &mut scratch, dst);
                }
            });
        }
    });

    out
}

struct Stage1Scratch {
    x_tile: Vec<f32>,
    h1_tile: Vec<f32>,
    h2_tile: Vec<f32>,
    out_tile: Vec<f32>,
}

impl Stage1Scratch {
    fn new() -> Self {
        Self {
            x_tile: vec![0.0f32; S1_EXT_IN * TILE_B],
            h1_tile: vec![0.0f32; 1215 * TILE_B],
            h2_tile: vec![0.0f32; 40 * TILE_B],
            out_tile: vec![0.0f32; 3 * TILE_B],
        }
    }
}

#[inline]
fn eval_tile(
    slab: &Stage1FeatSlab,
    models: &[Stage1Weights],
    simd_level: c_int,
    start: usize,
    count: usize,
    sc: &mut Stage1Scratch,
    dst: &mut [[f32; 3]],
) {
    // Pack input window for the `count` residues into SoA layout `x_tile[f * 16 + b]` ONCE
    // for all weight sets in the ensemble.
    if count < TILE_B {
        sc.x_tile[..S1_NUM_IN * TILE_B].fill(0.0f32);
    }
    for b in 0..count {
        let base = (slab.res_feat_row[start + b] as usize) * S1_FEAT_DIM;
        let src = &slab.feat_slab[base..base + S1_NUM_IN];
        for (f, &val) in src.iter().enumerate() {
            sc.x_tile[f * TILE_B + b] = val;
        }
    }

    let mut avout = [[0.0f32; 3]; TILE_B];
    let mut confsum = [0.0f32; TILE_B];

    for m in models {
        stage1_tile(
            simd_level,
            &mut sc.x_tile,
            &m.w1,
            &m.b1,
            &m.w2,
            &m.b2,
            &m.w3,
            &m.b3,
            &mut sc.h1_tile,
            &mut sc.h2_tile,
            &mut sc.out_tile,
        );
        for b in 0..count {
            let o0 = sc.out_tile[b];
            let o1 = sc.out_tile[TILE_B + b];
            let o2 = sc.out_tile[2 * TILE_B + b];
            let mx = o0.max(o1).max(o2) as f64;
            let mn = o0.min(o1).min(o2) as f64;
            let conf = (2.0 * mx + mn - (o0 as f64) - (o1 as f64) - (o2 as f64)) as f32;
            avout[b][0] += conf * o0;
            avout[b][1] += conf * o1;
            avout[b][2] += conf * o2;
            confsum[b] += conf;
        }
    }

    for b in 0..count {
        let inv = confsum[b];
        dst[b][0] = avout[b][0] / inv;
        dst[b][1] = avout[b][1] / inv;
        dst[b][2] = avout[b][2] / inv;
    }
}

/// Execute Stage-1 ensemble inference on GPU in bounded-VRAM chunks.
pub fn run_stage1_gpu(
    slab: &Stage1FeatSlab,
    session: &OwnedCudaSession,
) -> Result<Vec<[f32; 3]>, String> {
    let n_res = slab.res_feat_row.len();
    if n_res == 0 {
        return Ok(Vec::new());
    }
    let mut flat_out = vec![0.0f32; n_res * 3];
    session.run_stage1_batch(
        &slab.feat_slab,
        slab.n_feat_rows,
        &slab.res_feat_row,
        &mut flat_out,
    )?;
    let mut out = Vec::with_capacity(n_res);
    for c in flat_out.chunks_exact(3) {
        out.push([c[0], c[1], c[2]]);
    }
    Ok(out)
}

#[inline]
pub fn stage1_call(p: [f32; 3]) -> char {
    if p[1] > p[0].max(p[2]) {
        'H'
    } else if p[2] > p[0].max(p[1]) {
        'E'
    } else {
        'C'
    }
}

/// Format Stage-1 `.ss` output matching stock `psipred` exact format.
pub fn format_ss(seq: &[u8], probs: &[[f32; 3]]) -> String {
    let mut out = String::with_capacity(seq.len() * 34);
    for (i, (&res, &p)) in seq.iter().zip(probs.iter()).enumerate() {
        let pred = stage1_call(p);
        let _ = writeln!(
            out,
            "{:4} {} {}  {:6.3} {:6.3} {:6.3}",
            i + 1,
            res as char,
            pred,
            p[0],
            p[1],
            p[2]
        );
    }
    out
}
