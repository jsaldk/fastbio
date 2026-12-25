//! Stage-1 PSIPRED v4.0 ensemble inference (CPU SIMD multi-threaded + GPU batched).

use std::fmt::Write as _;
use std::os::raw::c_int;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::cuda::OwnedCudaSession;
use crate::mtx::{Stage1FeatSlab, S1_FEAT_DIM, S1_NUM_IN};
use crate::simd::{stage1_batch, MAX_BATCH_TILES, S1_EXT_IN, TILE_B};
use crate::weights::Stage1Weights;

const X_TILE_LEN: usize = S1_EXT_IN * TILE_B;
const H1_TILE_LEN: usize = 1215 * TILE_B;
const OUT_TILE_LEN: usize = 3 * TILE_B;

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
    let batch_tiles = (n_tiles / n_workers).clamp(1, MAX_BATCH_TILES);
    let mut out = vec![[0.0f32; 3]; n_res];

    if n_workers == 1 {
        let mut scratch = Stage1Scratch::new(batch_tiles);
        let mut tile_idx = 0usize;
        while tile_idx < n_tiles {
            let nt = (n_tiles - tile_idx).min(batch_tiles);
            let start = tile_idx * TILE_B;
            let count = (n_res - start).min(nt * TILE_B);
            eval_tile_batch(
                slab,
                models,
                simd_level,
                start,
                nt,
                count,
                &mut scratch,
                &mut out[start..start + count],
            );
            tile_idx += nt;
        }
        return out;
    }

    let next_tile = AtomicUsize::new(0);
    // Safety: each batch owns a strictly disjoint slice `start..start+count` of `out`.
    let out_addr = out.as_mut_ptr() as usize;

    std::thread::scope(|s| {
        for _ in 0..n_workers {
            let next_tile = &next_tile;
            s.spawn(move || {
                let mut scratch = Stage1Scratch::new(batch_tiles);
                loop {
                    let tile_idx = next_tile.fetch_add(batch_tiles, Ordering::Relaxed);
                    if tile_idx >= n_tiles {
                        break;
                    }
                    let nt = (n_tiles - tile_idx).min(batch_tiles);
                    let start = tile_idx * TILE_B;
                    let count = (n_res - start).min(nt * TILE_B);
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (out_addr as *mut [f32; 3]).add(start),
                            count,
                        )
                    };
                    eval_tile_batch(slab, models, simd_level, start, nt, count, &mut scratch, dst);
                }
            });
        }
    });

    out
}

struct Stage1Scratch {
    x_tiles: Vec<f32>,
    h1_tiles: Vec<f32>,
    h2_tile: Vec<f32>,
    out_tiles: Vec<f32>,
    avout: Vec<[f32; 3]>,
    confsum: Vec<f32>,
}

impl Stage1Scratch {
    fn new(max_tiles: usize) -> Self {
        let cap = max_tiles.clamp(1, MAX_BATCH_TILES);
        Self {
            x_tiles: vec![0.0f32; cap * X_TILE_LEN],
            h1_tiles: vec![0.0f32; cap * H1_TILE_LEN],
            h2_tile: vec![0.0f32; 40 * TILE_B],
            out_tiles: vec![0.0f32; cap * OUT_TILE_LEN],
            avout: vec![[0.0f32; 3]; cap * TILE_B],
            confsum: vec![0.0f32; cap * TILE_B],
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_tile_batch(
    slab: &Stage1FeatSlab,
    models: &[Stage1Weights],
    simd_level: c_int,
    start: usize,
    n_tiles: usize,
    total_count: usize,
    sc: &mut Stage1Scratch,
    dst: &mut [[f32; 3]],
) {
    // Pack input windows for up to `n_tiles * 16` residues into SoA layout ONCE
    // for all weight sets in the ensemble.
    for t in 0..n_tiles {
        let t_off = t * TILE_B;
        let t_count = total_count.saturating_sub(t_off).min(TILE_B);
        let x_tile = &mut sc.x_tiles[t * X_TILE_LEN..(t + 1) * X_TILE_LEN];
        if t_count < TILE_B {
            x_tile[..S1_NUM_IN * TILE_B].fill(0.0f32);
        }
        for b in 0..t_count {
            let base = (slab.res_feat_row[start + t_off + b] as usize) * S1_FEAT_DIM;
            let src = &slab.feat_slab[base..base + S1_NUM_IN];
            for (f, &val) in src.iter().enumerate() {
                x_tile[f * TILE_B + b] = val;
            }
        }
    }

    sc.avout[..total_count].fill([0.0f32; 3]);
    sc.confsum[..total_count].fill(0.0f32);

    for m in models {
        stage1_batch(
            simd_level,
            n_tiles,
            &mut sc.x_tiles,
            &m.w1,
            &m.b1,
            &m.w2,
            &m.b2,
            &m.w3,
            &m.b3,
            &mut sc.h1_tiles,
            &mut sc.h2_tile,
            &mut sc.out_tiles,
        );
        for t in 0..n_tiles {
            let t_off = t * TILE_B;
            let t_count = total_count.saturating_sub(t_off).min(TILE_B);
            let out_tile = &sc.out_tiles[t * OUT_TILE_LEN..(t + 1) * OUT_TILE_LEN];
            for b in 0..t_count {
                let o0 = out_tile[b];
                let o1 = out_tile[TILE_B + b];
                let o2 = out_tile[2 * TILE_B + b];
                let mx = o0.max(o1).max(o2) as f64;
                let mn = o0.min(o1).min(o2) as f64;
                let conf = (2.0 * mx + mn - (o0 as f64) - (o1 as f64) - (o2 as f64)) as f32;
                let idx = t_off + b;
                sc.avout[idx][0] += conf * o0;
                sc.avout[idx][1] += conf * o1;
                sc.avout[idx][2] += conf * o2;
                sc.confsum[idx] += conf;
            }
        }
    }

    for (i, out_p) in dst.iter_mut().enumerate().take(total_count) {
        let inv = sc.confsum[i];
        out_p[0] = sc.avout[i][0] / inv;
        out_p[1] = sc.avout[i][1] / inv;
        out_p[2] = sc.avout[i][2] / inv;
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
