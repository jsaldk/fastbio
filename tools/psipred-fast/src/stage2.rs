//! Stage-2 PSIPRED v4.0 iterative filter, singleton smoothing, `.ss` parser, and `.ss2`/`.horiz` formatters.

use std::fmt::Write as _;
use std::fs;
use std::os::raw::c_int;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::cuda::OwnedCudaSession;
use crate::simd::{stage2_tile, TILE_B};
use crate::weights::Stage2Weights;

pub const S2_WIN_HALF: usize = 7;
pub const S2_IPERGRP: usize = 4;
pub const S2_NUM_IN: usize = 64;

#[derive(Clone, Debug)]
pub struct Stage2Result {
    pub preds: Vec<u8>,
    pub scores: Vec<[f32; 3]>,
    pub conf: Vec<f32>,
}

/// Parse one or more Stage-1 `.ss` files and average their `[C, H, E]` scores per residue.
pub fn parse_ss_files(paths: &[std::path::PathBuf]) -> Result<(Vec<u8>, Vec<[f32; 3]>), String> {
    if paths.is_empty() {
        return Err("At least one .ss input file is required".to_string());
    }
    let mut seq = Vec::new();
    let mut accum: Vec<[f32; 3]> = Vec::new();
    let nprof = paths.len() as f32;

    for (file_idx, path) in paths.iter().enumerate() {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("Cannot open input file '{}': {e}", path.display()))?;
        let mut naa = 0usize;
        for line in raw.lines() {
            let bytes = line.as_bytes();
            if bytes.len() < 12 {
                break;
            }
            let ch = bytes[5];
            let rest = &line[11..];
            let mut toks = rest.split_whitespace();
            let (Some(s0), Some(s1), Some(s2)) = (toks.next(), toks.next(), toks.next()) else {
                break;
            };
            let (Ok(v0), Ok(v1), Ok(v2)) =
                (s0.parse::<f32>(), s1.parse::<f32>(), s2.parse::<f32>())
            else {
                break;
            };
            if file_idx == 0 {
                seq.push(ch);
                accum.push([v0, v1, v2]);
            } else {
                if naa >= accum.len() {
                    return Err("Mismatched sequence lengths across .ss input files!".to_string());
                }
                seq[naa] = ch;
                accum[naa][0] += v0;
                accum[naa][1] += v1;
                accum[naa][2] += v2;
            }
            naa += 1;
        }
        if naa == 0 {
            return Err("Bad psipred pass1 file format!".to_string());
        }
        if file_idx > 0 && naa != accum.len() {
            return Err("Mismatched sequence lengths across .ss input files!".to_string());
        }
    }

    if paths.len() > 1 {
        for p in &mut accum {
            p[0] /= nprof;
            p[1] /= nprof;
            p[2] /= nprof;
        }
    }
    Ok((seq, accum))
}

#[inline]
fn classify_s2(c: f32, h: f32, e: f32, dca: f32, dcb: f32) -> u8 {
    if c > dca * h && c > dcb * e {
        b'C'
    } else if dca * h > c && dca * h > dcb * e {
        b'H'
    } else {
        b'E'
    }
}

/// Apply PSIPRED v4.0 confidence calculation and 2-pass singleton helix/strand filter.
pub fn postfilter_stage2(mut preds: Vec<u8>, scores: Vec<[f32; 3]>) -> Stage2Result {
    let n = scores.len();
    let mut conf = vec![0.0f32; n];
    for i in 0..n {
        let [c, h, e] = scores[i];
        let mx = c.max(h).max(e);
        let mn = c.min(h).min(e);
        conf[i] = 2.0f32 * mx - (c + h + e) + mn;
    }

    // Pass 1: replace low-confidence non-coil sandwiched between identical neighbors
    for i in 1..n.saturating_sub(1) {
        if preds[i] != b'C'
            && preds[i - 1] == preds[i + 1]
            && (conf[i] as f64) < 0.5 * ((conf[i - 1] + conf[i + 1]) as f64)
        {
            preds[i] = preds[i - 1];
        }
    }

    // Pass 2: remove singleton H/E adjacent to C
    for i in 1..n.saturating_sub(1) {
        if preds[i - 1] == b'C' && preds[i] != preds[i + 1] {
            preds[i] = b'C';
        }
        if preds[i + 1] == b'C' && preds[i] != preds[i - 1] {
            preds[i] = b'C';
        }
    }

    Stage2Result {
        preds,
        scores,
        conf,
    }
}

struct Stage2Scratch {
    profile: Vec<[f32; 3]>,
    last_preds: Vec<u8>,
    x_tile: Vec<f32>,
    h_tile: Vec<f32>,
    out_tile: Vec<f32>,
}

impl Stage2Scratch {
    fn new() -> Self {
        Self {
            profile: Vec::new(),
            last_preds: Vec::new(),
            x_tile: vec![0.0f32; S2_NUM_IN * TILE_B],
            h_tile: vec![0.0f32; 25 * TILE_B],
            out_tile: vec![0.0f32; 3 * TILE_B],
        }
    }
}

fn run_stage2_single_cpu_scratch(
    init_probs: &[[f32; 3]],
    w: &Stage2Weights,
    niters: i32,
    dca: f32,
    dcb: f32,
    simd_level: c_int,
    sc: &mut Stage2Scratch,
) -> Stage2Result {
    let seqlen = init_probs.len();
    sc.profile.clear();
    sc.profile.extend_from_slice(init_probs);
    let mut scores = vec![[0.0f32; 3]; seqlen];
    let mut preds = vec![0u8; seqlen];
    sc.last_preds.resize(seqlen, 0u8);
    sc.last_preds.fill(0u8);
    let mut iters_left = niters.max(1);
    let log_len = (seqlen as f64).ln() as f32;

    loop {
        sc.last_preds.copy_from_slice(&preds);

        let mut av_c = 0.0f32;
        let mut av_h = 0.0f32;
        let mut av_e = 0.0f32;
        for p in &sc.profile {
            av_c += p[0];
            av_h += p[1];
            av_e += p[2];
        }
        av_c /= seqlen as f32;
        av_h /= seqlen as f32;
        av_e /= seqlen as f32;

        let n_tiles = seqlen.div_ceil(TILE_B);
        for t in 0..n_tiles {
            let start = t * TILE_B;
            let count = (seqlen - start).min(TILE_B);
            sc.x_tile.fill(0.0f32);

            for b in 0..count {
                let winpos = (start + b) as isize;
                for (wj, rel) in (-(S2_WIN_HALF as isize)..=(S2_WIN_HALF as isize)).enumerate() {
                    let pos = winpos + rel;
                    let feat_base = wj * S2_IPERGRP;
                    if pos >= 0 && (pos as usize) < seqlen {
                        let p = sc.profile[pos as usize];
                        sc.x_tile[feat_base * TILE_B + b] = p[0];
                        sc.x_tile[(feat_base + 1) * TILE_B + b] = p[1];
                        sc.x_tile[(feat_base + 2) * TILE_B + b] = p[2];
                    } else {
                        sc.x_tile[(feat_base + 3) * TILE_B + b] = 1.0f32;
                    }
                }
                sc.x_tile[60 * TILE_B + b] = av_c;
                sc.x_tile[61 * TILE_B + b] = av_h;
                sc.x_tile[62 * TILE_B + b] = av_e;
                sc.x_tile[63 * TILE_B + b] = log_len;
            }

            stage2_tile(
                simd_level,
                &sc.x_tile,
                &w.w1,
                &w.b1,
                &w.w2,
                &w.b2,
                &mut sc.h_tile,
                &mut sc.out_tile,
            );

            for b in 0..count {
                let c = sc.out_tile[b];
                let h = sc.out_tile[TILE_B + b];
                let e = sc.out_tile[2 * TILE_B + b];
                preds[start + b] = classify_s2(c, h, e, dca, dcb);
                scores[start + b] = [c, h, e];
            }
        }

        sc.profile.copy_from_slice(&scores);
        iters_left -= 1;
        if preds == sc.last_preds || iters_left <= 0 {
            break;
        }
    }

    postfilter_stage2(preds, scores)
}

/// Run Stage-2 iterative filter on a single sequence on CPU using `simd_level`.
pub fn run_stage2_single_cpu(
    init_probs: &[[f32; 3]],
    w: &Stage2Weights,
    niters: i32,
    dca: f32,
    dcb: f32,
    simd_level: c_int,
) -> Stage2Result {
    let mut sc = Stage2Scratch::new();
    run_stage2_single_cpu_scratch(init_probs, w, niters, dca, dcb, simd_level, &mut sc)
}

/// Run Stage-2 across a batch of sequences on CPU in parallel.
#[allow(clippy::too_many_arguments)]
pub fn run_stage2_batch_cpu(
    s1_probs: &[[f32; 3]],
    seq_offsets: &[usize],
    w: &Stage2Weights,
    niters: i32,
    dca: f32,
    dcb: f32,
    simd_level: c_int,
    threads: usize,
) -> Vec<Stage2Result> {
    let n_seqs = seq_offsets.len().saturating_sub(1);
    if n_seqs == 0 {
        return Vec::new();
    }
    let n_workers = threads.max(1).min(n_seqs);
    if n_workers == 1 {
        let mut sc = Stage2Scratch::new();
        return (0..n_seqs)
            .map(|i| {
                let sl = &s1_probs[seq_offsets[i]..seq_offsets[i + 1]];
                run_stage2_single_cpu_scratch(sl, w, niters, dca, dcb, simd_level, &mut sc)
            })
            .collect();
    }

    let next_idx = AtomicUsize::new(0);
    let mut results: Vec<Option<Stage2Result>> = (0..n_seqs).map(|_| None).collect();
    let res_addr = results.as_mut_ptr() as usize;

    std::thread::scope(|s| {
        for _ in 0..n_workers {
            let next_idx = &next_idx;
            s.spawn(move || {
                let mut sc = Stage2Scratch::new();
                loop {
                    let i = next_idx.fetch_add(1, Ordering::Relaxed);
                    if i >= n_seqs {
                        break;
                    }
                    let sl = &s1_probs[seq_offsets[i]..seq_offsets[i + 1]];
                    let r =
                        run_stage2_single_cpu_scratch(sl, w, niters, dca, dcb, simd_level, &mut sc);
                    unsafe {
                        *(res_addr as *mut Option<Stage2Result>).add(i) = Some(r);
                    }
                }
            });
        }
    });

    results.into_iter().map(|o| o.unwrap()).collect()
}

/// Run Stage-2 across a batch of sequences on GPU (exact per-sequence convergence when `niters > 1`).
pub fn run_stage2_batch_gpu(
    s1_probs: &[[f32; 3]],
    seq_offsets: &[usize],
    niters: i32,
    dca: f32,
    dcb: f32,
    session: &OwnedCudaSession,
) -> Result<Vec<Stage2Result>, String> {
    let n_seqs = seq_offsets.len().saturating_sub(1);
    if n_seqs == 0 {
        return Ok(Vec::new());
    }
    let n_res = s1_probs.len();
    let iters = niters.max(1);
    let seq_offsets_u32: Vec<u32> = seq_offsets.iter().map(|&x| x as u32).collect();

    let mut cur = Vec::with_capacity(n_res * 3);
    for p in s1_probs {
        cur.extend_from_slice(p);
    }
    let mut next = vec![0.0f32; n_res * 3];

    // Track per-sequence convergence if iters > 1
    let mut converged = vec![false; n_seqs];
    let mut last_preds = vec![0u8; n_res];
    let mut cur_preds = vec![0u8; n_res];
    let mut final_scores = vec![[0.0f32; 3]; n_res];
    let mut final_preds = vec![0u8; n_res];

    for iter_idx in 0..iters {
        session.run_stage2_iter(&cur, &seq_offsets_u32, &mut next)?;
        let mut all_done = true;
        for s in 0..n_seqs {
            if converged[s] {
                continue;
            }
            let a = seq_offsets[s];
            let b = seq_offsets[s + 1];
            let mut changed = false;
            for r in a..b {
                let c = next[r * 3];
                let h = next[r * 3 + 1];
                let e = next[r * 3 + 2];
                let p = classify_s2(c, h, e, dca, dcb);
                if iter_idx == 0 || p != last_preds[r] {
                    changed = true;
                }
                cur_preds[r] = p;
                final_preds[r] = p;
                final_scores[r] = [c, h, e];
            }
            last_preds[a..b].copy_from_slice(&cur_preds[a..b]);
            if !changed {
                converged[s] = true;
            } else {
                all_done = false;
            }
        }
        std::mem::swap(&mut cur, &mut next);
        if all_done {
            break;
        }
    }

    let mut out = Vec::with_capacity(n_seqs);
    for s in 0..n_seqs {
        let a = seq_offsets[s];
        let b = seq_offsets[s + 1];
        out.push(postfilter_stage2(
            final_preds[a..b].to_vec(),
            final_scores[a..b].to_vec(),
        ));
    }
    Ok(out)
}

/// Format exact PSIPRED v4.0 `.ss2` file text.
pub fn format_ss2(seq: &[u8], res: &Stage2Result) -> String {
    let mut out = String::with_capacity(seq.len() * 34 + 40);
    out.push_str("# PSIPRED VFORMAT (PSIPRED V4.0)\n\n");
    for (i, &aa) in seq.iter().enumerate() {
        let p = res.scores[i];
        let _ = writeln!(
            out,
            "{:4} {} {}  {:6.3} {:6.3} {:6.3}",
            i + 1,
            aa as char,
            res.preds[i] as char,
            p[0],
            p[1],
            p[2]
        );
    }
    out
}

/// Format exact PSIPRED v4.0 `.horiz` stdout text.
pub fn format_horiz(seq: &[u8], res: &Stage2Result) -> String {
    let seqlen = seq.len();
    let nb = seqlen / 60 + 1;
    let mut out = String::with_capacity(seqlen * 4 + nb * 80 + 48);
    out.push_str("# PSIPRED HFORMAT (PSIPRED V4.0)\n");

    for b in 0..nb {
        out.push_str("\nConf: ");
        for i in 0..60 {
            let idx = b * 60 + i;
            if idx >= seqlen {
                break;
            }
            let d = (10.0 * (res.conf[idx] as f64) + (b'0' as f64)) as i32;
            let ch = d.clamp(b'0' as i32, b'9' as i32) as u8;
            out.push(ch as char);
        }

        out.push_str("\nPred: ");
        for i in 0..60 {
            let idx = b * 60 + i;
            if idx >= seqlen {
                break;
            }
            out.push(res.preds[idx] as char);
        }

        out.push_str("\n  AA: ");
        for i in 0..60 {
            let idx = b * 60 + i;
            if idx >= seqlen {
                break;
            }
            out.push(seq[idx] as char);
        }

        out.push_str("\n      ");
        let mut i = 0usize;
        while i < 56 {
            if b * 60 + i + 5 > seqlen {
                break;
            }
            let j = b * 60 + i + 5;
            if j.is_multiple_of(10) {
                let _ = write!(out, "{j:5}");
                i += 5;
            } else {
                out.push(' ');
                i += 1;
            }
        }
        out.push_str("\n\n");
    }
    out
}

pub fn write_ss2_file(path: &Path, seq: &[u8], res: &Stage2Result) -> Result<(), String> {
    let text = format_ss2(seq, res);
    fs::write(path, text)
        .map_err(|e| format!("Cannot open output file '{}': {e}", path.display()))
}
