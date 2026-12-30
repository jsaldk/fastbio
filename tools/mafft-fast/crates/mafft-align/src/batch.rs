//! Batched lane-interleaved pairwise DP for the L-INS-i / G-INS-i all-pairs
//! stage (`pairlocalalign` `L__align11` / `G__align11`).
//!
//! The scalar reference (`local_align` / `global_align`) works in `f64`,
//! but with MAFFT's default protein/DNA parameters every quantity it adds
//! or compares is an exact integer (integral substitution matrix, gap
//! open/extend, local threshold), and all partial sums stay far below
//! 2^53. Integer arithmetic therefore reproduces the `f64` DP bit for bit,
//! in any evaluation order. This module checks those preconditions, packs
//! one `seq1` against up to `LANES` `seq2`s per batch, runs the C SIMD
//! kernel (AVX-512 16 lanes / AVX2 8 lanes / baseline 8 lanes, chosen by
//! runtime CPUID) or the CUDA kernel, and rebuilds every alignment with the
//! very same traceback code the scalar path uses. Anything outside the
//! preconditions (warp/shift DP, fractional dynamic matrices, empty or
//! very long sequences) returns `None` and the caller runs the scalar path.

use rayon::prelude::*;
use std::cell::RefCell;

use crate::dp::{Alignment, GapModel};
use crate::global::global_traceback;
use crate::local::local_traceback;

unsafe extern "C" {
    fn mafft_cpu_best_isa() -> i32;
    fn mafft_isa_lanes(isa: i32) -> i32;
    fn mafft_local_batch(
        isa: i32, n: i32, m: i32, a: *const i32, sp: *const i32, mlen: *const i32,
        open: i32, ext: i32, thr: i32, ijp: *mut i16, work: *mut i32,
        out_maxwm: *mut i32, out_endi: *mut i32, out_endj: *mut i32,
    );
    fn mafft_global_batch(
        isa: i32, n: i32, m: i32, a: *const i32, sp: *const i32, mlen: *const i32,
        open: i32, ext: i32, head_gap: i32, tail_gap: i32, ijp: *mut i16,
        work: *mut i32, out_wm: *mut i32,
    );
    fn mafft_pair_score_i32(
        s1: *const u8, s2: *const u8, len: i32, mtx: *const i32,
        stride: i32, penalty: i32, gapcode: u8,
    ) -> i64;
}

/// Exact integer pairwise alignment score (matches `refinement.rs::pairwise_score`).
#[inline]
pub fn pair_score_i32(s1: &[u8], s2: &[u8], mtx: &[i32], stride: usize, penalty: i32, gapcode: u8) -> i64 {
    let len = s1.len().min(s2.len()) as i32;
    // SAFETY: FFI/dynamic-symbol call with validated non-null pointers, bounds, and ABI contract.
    unsafe { mafft_pair_score_i32(s1.as_ptr(), s2.as_ptr(), len, mtx.as_ptr(), stride as i32, penalty, gapcode) }
}

/// Runtime-selected CPU ISA (0 baseline, 1 AVX2, 2 AVX-512).
pub fn cpu_isa() -> i32 {
    // SAFETY: FFI/dynamic-symbol call with validated non-null pointers, bounds, and ABI contract.
    unsafe { mafft_cpu_best_isa() }
}

/// Human-readable name of the selected CPU kernel.
pub fn cpu_isa_name() -> &'static str {
    match cpu_isa() {
        2 => "AVX-512 (16 x int32 lanes)",
        1 => "AVX2 (8 x int32 lanes)",
        _ => "baseline x86-64 (8 x int32 lanes)",
    }
}

fn lanes() -> usize {
    // SAFETY: FFI/dynamic-symbol call with validated non-null pointers, bounds, and ABI contract.
    unsafe { mafft_isa_lanes(mafft_cpu_best_isa()) as usize }
}

/// Which pairwise recurrence a batch runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchKind {
    /// `L__align11` (`local_align`).
    Local,
    /// `G__align11` (`global_align`) with the given head/tail gap flags.
    Global { head_gap: bool, tail_gap: bool },
}

/// Integer image of the scalar DP parameters.
#[derive(Clone, Debug)]
pub struct IntPairParams {
    /// `(nalpha + 1)^2` row-major matrix; index `z = nalpha` is all-zero.
    pub(crate) mtx: Vec<i32>,
    pub(crate) a: usize,
    pub(crate) z: i32,
    /// byte -> alphabet index, or `z` when unscored.
    pub(crate) code: [u8; 256],
    pub(crate) open: i32,
    pub(crate) ext: i32,
    pub(crate) thr: i32,
    pub(crate) maxabs: i64,
}

fn as_exact_i32(x: f64) -> Option<i32> {
    if x.is_finite() && x.abs() < (1 << 24) as f64 && (x as i32) as f64 == x {
        Some(x as i32)
    } else {
        None
    }
}

impl IntPairParams {
    /// `Some` when the scalar DP with these parameters is integer-exact.
    pub fn new(
        matrix: &[Vec<f64>],
        amino_map: &[u8; 256],
        gap: &GapModel,
        score_offset: f64,
        kind: BatchKind,
    ) -> Option<Self> {
        if gap.shift.is_some() {
            return None;
        }
        let nalpha = matrix.len();
        if nalpha == 0 || nalpha > 250 {
            return None;
        }
        let a = nalpha + 1;
        let mut mtx = vec![0i32; a * a];
        let mut maxabs: i64 = 0;
        for i in 0..nalpha {
            for j in 0..nalpha {
                let v = matrix[i].get(j).copied().unwrap_or(0.0);
                let iv = as_exact_i32(v)?;
                maxabs = maxabs.max((iv as i64).abs());
                mtx[i * a + j] = iv;
            }
        }
        let open = as_exact_i32(gap.open)?;
        let ext = as_exact_i32(gap.extend)?;
        let thr = match kind {
            BatchKind::Local => as_exact_i32(-score_offset * 600.0)?,
            BatchKind::Global { .. } => 0,
        };
        maxabs = maxabs.max((open as i64).abs()).max((ext as i64).abs()).max((thr as i64).abs());
        let mut code = [nalpha as u8; 256];
        for c in 0..256 {
            let idx = amino_map[c] as usize;
            if idx < nalpha {
                code[c] = idx as u8;
            }
        }
        Some(Self { mtx, a, z: nalpha as i32, code, open, ext, thr, maxabs })
    }
}

/// Per-thread kernel buffers (grow-only).
#[derive(Default)]
struct BatchScratch {
    a: Vec<i32>,
    sp: Vec<i32>,
    mlen: Vec<i32>,
    ijp: Vec<i16>,
    work: Vec<i32>,
    o1: Vec<i32>,
    o2: Vec<i32>,
    o3: Vec<i32>,
}

thread_local! {
    static SCRATCH: RefCell<BatchScratch> = RefCell::new(BatchScratch::default());
}

fn grow<T: Copy + Default>(v: &mut Vec<T>, len: usize) {
    if v.len() < len {
        v.resize(len, T::default());
    }
}

/// Largest traceback buffer one batch may use (int16 cells).
const MAX_BATCH_CELLS: usize = 24 << 20;

/// Pack `seq1` against `seq2s` (at most `lanes` of them, all non-empty),
/// run the CPU kernel and return `(Alignment, offset1, offset2)` per lane,
/// exactly as `local_align` / `global_align` would.
fn run_batch(
    kind: BatchKind,
    p: &IntPairParams,
    seq1: &[u8],
    seq2s: &[&[u8]],
    lanes: usize,
) -> Option<Vec<(Alignment, usize, usize)>> {
    let n = seq1.len();
    let mm = seq2s.iter().map(|s| s.len()).max().unwrap_or(0);
    if n == 0 || mm == 0 || seq2s.iter().any(|s| s.is_empty()) {
        return None;
    }
    if n >= 32000 || mm >= 32000 {
        return None;
    }
    // |partial sums| <= (n + m + 2) * maxabs must stay inside i32.
    if (n as i64 + mm as i64 + 2) * p.maxabs.max(1) >= (1i64 << 30) {
        return None;
    }
    let cells = (n + 1) * (mm + 1) * lanes;
    if cells > MAX_BATCH_CELLS {
        return None;
    }
    let isa = cpu_isa();
    let w = (mm + 1) * lanes;
    SCRATCH.with_borrow_mut(|s| {
        grow(&mut s.a, n + 1);
        for (k, &c) in seq1.iter().enumerate() {
            s.a[k] = p.code[c as usize] as i32;
        }
        s.a[n] = p.z;
        grow(&mut s.sp, p.a * w);
        let sp = &mut s.sp[..p.a * w];
        sp.fill(0);
        for (l, s2) in seq2s.iter().enumerate() {
            for (j, &c) in s2.iter().enumerate() {
                let col = p.code[c as usize] as usize;
                for x in 0..p.a {
                    sp[x * w + j * lanes + l] = p.mtx[x * p.a + col];
                }
            }
        }
        grow(&mut s.mlen, lanes);
        for l in 0..lanes {
            s.mlen[l] = seq2s.get(l).map_or(0, |x| x.len() as i32);
        }
        grow(&mut s.ijp, cells);
        grow(&mut s.work, 4 * w + (n + 1) * lanes);
        grow(&mut s.o1, lanes);
        grow(&mut s.o2, lanes);
        grow(&mut s.o3, lanes);
        // SAFETY: low-level pointer/FFI/SIMD invariant upheld by caller bounds and lifetime checks.
        unsafe {
            match kind {
                BatchKind::Local => mafft_local_batch(
                    isa, n as i32, mm as i32, s.a.as_ptr(), s.sp.as_ptr(), s.mlen.as_ptr(),
                    p.open, p.ext, p.thr, s.ijp.as_mut_ptr(), s.work.as_mut_ptr(),
                    s.o1.as_mut_ptr(), s.o2.as_mut_ptr(), s.o3.as_mut_ptr(),
                ),
                BatchKind::Global { head_gap, tail_gap } => mafft_global_batch(
                    isa, n as i32, mm as i32, s.a.as_ptr(), s.sp.as_ptr(), s.mlen.as_ptr(),
                    p.open, p.ext, head_gap as i32, tail_gap as i32, s.ijp.as_mut_ptr(),
                    s.work.as_mut_ptr(), s.o1.as_mut_ptr(),
                ),
            }
        }
        let ijp = &s.ijp[..cells];
        let stride = mm + 1;
        let out = seq2s
            .iter()
            .enumerate()
            .map(|(l, s2)| {
                let get = |i: usize, j: usize| -> i32 {
                    let v = ijp[(i * stride + j) * lanes + l];
                    if kind == BatchKind::Local && v == i16::MIN { i32::MIN } else { v as i32 }
                };
                match kind {
                    BatchKind::Local => {
                        let r = local_traceback(seq1, s2, s.o1[l] as f64, s.o2[l], s.o3[l], get);
                        (r.alignment, r.offset1, r.offset2)
                    }
                    BatchKind::Global { tail_gap, .. } => {
                        let m = s2.len();
                        let score = if tail_gap { s.o1[l] as f64 } else { 0.0 };
                        let (a1, a2, ops) =
                            global_traceback(seq1, s2, n, m, (n + m) as i32, &[], &[], get);
                        (Alignment { seq1: a1, seq2: a2, score, operations: ops }, 0, 0)
                    }
                }
            })
            .collect();
        Some(out)
    })
}

/// `MAFFT_FAST_NO_BATCH` forces the scalar pairwise path (A/B testing).
pub fn batch_disabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MAFFT_FAST_NO_BATCH").is_some())
}

fn verify_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MAFFT_FAST_VERIFY_BATCH").is_some())
}

/// Align every `(i, j)` in `pairs` (`seqs[i]` as seq1) with the batched
/// kernel. Entry `k` is `None` when pair `k` must take the scalar path.
pub fn align_pairs_batched(
    kind: BatchKind,
    p: &IntPairParams,
    seqs: &[&[u8]],
    pairs: &[(usize, usize)],
    matrix: &[Vec<f64>],
    amino_map: &[u8; 256],
    gap: &GapModel,
    score_offset: f64,
) -> Vec<Option<(Alignment, usize, usize)>> {
    if let Some(out) = crate::cuda::cuda_align_pairs(kind, p, seqs, pairs) {
        if verify_enabled() {
            out.par_iter().enumerate().for_each(|(q, r)| {
                if let Some((aln, o1, o2)) = r {
                    let (i, j) = pairs[q];
                    let (ref_aln, r1, r2) = match kind {
                        BatchKind::Local => {
                            let r = crate::local::local_align(seqs[i], seqs[j], matrix, amino_map, gap, score_offset);
                            (r.alignment, r.offset1, r.offset2)
                        }
                        BatchKind::Global { head_gap, tail_gap } => (
                            crate::global::global_align(seqs[i], seqs[j], matrix, amino_map, gap, head_gap, tail_gap),
                            0, 0,
                        ),
                    };
                    assert!(
                        aln.seq1 == ref_aln.seq1 && aln.seq2 == ref_aln.seq2 && aln.operations == ref_aln.operations
                            && aln.score.to_bits() == ref_aln.score.to_bits() && *o1 == r1 && *o2 == r2,
                        "MAFFT_FAST_VERIFY_BATCH (CUDA): pair ({i},{j}) differs from scalar: gpu_score={} ref_score={} o=({o1},{o2}) r=({r1},{r2}) len=({},{})",
                        aln.score, ref_aln.score, aln.seq1.len(), ref_aln.seq1.len()
                    );
                }
            });
        }
        return out;
    }

    let lanes = lanes();
    // Chunk: consecutive pairs sharing seq1, sorted by seq2 length so the
    // lanes of a batch have similar `m` (less padding).
    let mut chunks: Vec<Vec<usize>> = Vec::new();
    let mut k = 0;
    while k < pairs.len() {
        let i = pairs[k].0;
        let mut e = k;
        while e < pairs.len() && pairs[e].0 == i {
            e += 1;
        }
        let mut idx: Vec<usize> = (k..e).collect();
        idx.sort_by_key(|&q| (seqs[pairs[q].1].len(), q));
        for c in idx.chunks(lanes) {
            chunks.push(c.to_vec());
        }
        k = e;
    }
    // Longest batches first for better load balance.
    chunks.sort_by_key(|c| {
        let i = pairs[c[0]].0;
        let mm = c.iter().map(|&q| seqs[pairs[q].1].len()).max().unwrap_or(0);
        std::cmp::Reverse(seqs[i].len() * mm)
    });
    let results: Vec<(Vec<usize>, Option<Vec<(Alignment, usize, usize)>>)> = chunks
        .into_par_iter()
        .map(|c| {
            let i = pairs[c[0]].0;
            let s2: Vec<&[u8]> = c.iter().map(|&q| seqs[pairs[q].1]).collect();
            let r = run_batch(kind, p, seqs[i], &s2, lanes);
            (c, r)
        })
        .collect();
    let mut out: Vec<Option<(Alignment, usize, usize)>> = (0..pairs.len()).map(|_| None).collect();
    for (c, r) in results {
        if let Some(v) = r {
            for (q, res) in c.into_iter().zip(v) {
                out[q] = Some(res);
            }
        }
    }
    if verify_enabled() {
        out.par_iter().enumerate().for_each(|(q, r)| {
            if let Some((aln, o1, o2)) = r {
                let (i, j) = pairs[q];
                let (ref_aln, r1, r2) = match kind {
                    BatchKind::Local => {
                        let r = crate::local::local_align(seqs[i], seqs[j], matrix, amino_map, gap, score_offset);
                        (r.alignment, r.offset1, r.offset2)
                    }
                    BatchKind::Global { head_gap, tail_gap } => (
                        crate::global::global_align(seqs[i], seqs[j], matrix, amino_map, gap, head_gap, tail_gap),
                        0,
                        0,
                    ),
                };
                assert!(
                    aln.seq1 == ref_aln.seq1 && aln.seq2 == ref_aln.seq2 && aln.operations == ref_aln.operations
                        && aln.score.to_bits() == ref_aln.score.to_bits() && *o1 == r1 && *o2 == r2,
                    "MAFFT_FAST_VERIFY_BATCH: batched pair ({i},{j}) differs from scalar"
                );
            }
        });
    }
    out
}
