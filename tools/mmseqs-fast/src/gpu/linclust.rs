//! GPU-accelerated `easy-linclust` stages:
//!   1. Exact striped Smith-Waterman alignment (32-lane byte + 16-lane word, fwd + rev,
//!      plus bit-exact IEEE-754 FMA composition-bias correction)
//!   2. Bit-exact reduced-alphabet rolling k-mer extraction + top-`m` selection.

use super::Gpu;
use crate::align::evalue::Evaluer;
use crate::align::sw::{compute_cov, has_coverage, score_identical_raw, BandedWs};
use crate::align::{
    can_be_covered, compress_alignment, compute_aln_length, compute_seq_id, estimate_seq_id, fast_seq_id_f32,
    init_sw_mode, AlignOpts, AlnHit,
};
use crate::cluster::kmermatcher::{KmerParams, KmerPos16};
use crate::cluster::reduced::ReducedAlphabet;
use crate::cluster::AlnRec;
use crate::matrix::{SubMatrix, ALPH};
use crate::params::Params;
use crate::prefilter::PrefHit;
use crate::seqdb::SeqDb;
use crate::util::{effective_threads, par_for, SendPtr};
use std::time::Instant;

#[repr(C)]
#[derive(Clone, Copy)]
struct CompBiasArgs {
    enc: u64,
    seq_off: u64,
    seq_len: u64,
    n_seqs: u32,
    _pad0: u32,
    sub_mat: u64,
    p_back: u64,
    scale: f32,
    comp_bias: u32,
    min_mat: i32,
    _pad1: u32,
    cb_out: u64,
    bias_out: u64,
    self_score_out: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SwPair {
    q_idx: u32,
    t_idx: u32,
    q_end: i32,
    db_end: i32,
    terminate: i32,
    orig_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SwEndOut {
    score: i32,
    db_end: i32,
    q_end: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SwArgs {
    enc: u64,
    cb: u64,
    seq_off: u64,
    seq_len: u64,
    q_bias: u64,
    sub_mat22: u64,
    pairs: u64,
    n_pairs: u32,
    go: i32,
    ge: i32,
    rev: i32,
    workspace: u64,
    ws_stride: u32,
    _pad0: u32,
    out: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct KmerExtractArgs {
    raw: u64,
    seq_off: u64,
    seq_len: u64,
    n_seqs: u32,
    _pad0: u32,
    aa2num: u64,
    mul_top: u64,
    base: u64,
    hash_shift: u64,
    k: u32,
    x_code: u32,
    kmers_per_seq: u32,
    kmers_per_seq_scale: f32,
    out_off: u64,
    out_kmers: u64,
    out_cnt: u64,
}

/// Run GPU k-mer extraction (contiguous k-mers, `kps <= 64`, `scale == 0`, `max_len <= 65535`).
/// Returns `(out_kmers, out_cnt, stride)` where sequence `id`'s k-mers occupy
/// `out_kmers[id * stride .. id * stride + out_cnt[id]]`.
pub(crate) fn run_kmer_extract(
    g: &Gpu,
    db: &SeqDb,
    kp: &KmerParams,
    red: &ReducedAlphabet,
) -> Result<(Vec<KmerPos16>, Vec<u32>, usize), String> {
    let n = db.n();
    let stride = kp.kmers_per_seq;
    // Actually each seq emits 1 whole-seq hash + up to (kmers_per_seq - 1) kmers = at most `kmers_per_seq` total!
    // Wait: considered = kmers_per_seq - 1 (when scale == 0), plus 1 seq_hash = kmers_per_seq entries max.
    let stride = stride.max(1);
    let total_slots = n * stride;
    let need_bytes = db.raw.len()
        + n * 8 * 2
        + n * 4 * 2
        + total_slots * std::mem::size_of::<KmerPos16>()
        + (64 << 20);
    if g.mem_free()? < need_bytes {
        return Err("insufficient free GPU VRAM for k-mer extraction".into());
    }

    let prof = crate::util::prof_enabled();
    let t0 = Instant::now();
    let seq_off_u64: Vec<u64> = db.off.iter().map(|&o| o as u64).collect();
    let out_off_u64: Vec<u64> = (0..n).map(|i| (i * stride) as u64).collect();
    let base = (red.size - 1) as u64;
    let pow_km1 = base.wrapping_pow((kp.kmer_size.saturating_sub(1)) as u32);
    let mut mul_top = [0u64; 32];
    for (c, mt) in mul_top.iter_mut().enumerate() {
        *mt = (c as u64).wrapping_mul(pow_km1);
    }

    let d_raw = g.upload(&db.raw)?;
    let d_off = g.upload(&seq_off_u64)?;
    let d_len = g.upload(&db.len)?;
    let d_aa = g.upload(&red.aa2num)?;
    let d_mul = g.upload(&mul_top)?;
    let d_ooff = g.upload(&out_off_u64)?;
    let d_out = g.alloc(total_slots * std::mem::size_of::<KmerPos16>())?;
    let d_cnt = g.alloc(n * 4)?;
    let t_up = t0.elapsed().as_secs_f64();

    let func = g.function("mmsf_kmer_extract_gpu")?;
    let args = KmerExtractArgs {
        raw: d_raw.ptr,
        seq_off: d_off.ptr,
        seq_len: d_len.ptr,
        n_seqs: n as u32,
        _pad0: 0,
        aa2num: d_aa.ptr,
        mul_top: d_mul.ptr,
        base,
        hash_shift: kp.hash_shift,
        k: kp.kmer_size as u32,
        x_code: red.x_code as u32,
        kmers_per_seq: kp.kmers_per_seq as u32,
        kmers_per_seq_scale: kp.kmers_per_seq_scale,
        out_off: d_ooff.ptr,
        out_kmers: d_out.ptr,
        out_cnt: d_cnt.ptr,
    };
    let grid = ((n as u32).div_ceil(256), 1);
    g.launch(func, grid, 256, &args, "mmsf_kmer_extract_gpu")?;
    g.sync("mmsf_kmer_extract_gpu")?;
    let t_kern = t0.elapsed().as_secs_f64();

    let mut out_kmers = vec![KmerPos16 { kmer: 0, id: 0, seq_len: 0, pos: 0 }; total_slots];
    let mut out_cnt = vec![0u32; n];
    g.download(&d_out, &mut out_kmers)?;
    g.download(&d_cnt, &mut out_cnt)?;
    let t_dn = t0.elapsed().as_secs_f64();
    if prof {
        eprintln!(
            "  [prof gpu_kmer] n={n} upload={:.3}s kernel={:.3}s download={:.3}s total={:.3}s",
            t_up,
            t_kern - t_up,
            t_dn - t_kern,
            t_dn
        );
    }
    Ok((out_kmers, out_cnt, stride))
}

#[derive(Clone, Debug)]
struct GpuRes {
    db_key: u32,
    score: i32,
    seq_id: f32,
    eval: f64,
    db_len: u32,
}

#[inline]
fn cmp_gpu_res(a: &GpuRes, b: &GpuRes) -> std::cmp::Ordering {
    use std::cmp::Ordering::*;
    if a.eval != b.eval {
        return if a.eval < b.eval { Less } else { Greater };
    }
    if a.score != b.score {
        return b.score.cmp(&a.score);
    }
    if a.db_len != b.db_len {
        return a.db_len.cmp(&b.db_len);
    }
    a.db_key.cmp(&b.db_key)
}

/// Helper: launch a tiered byte SW batch (fwd or rev, including `qlen > 1024` via `_large`).
#[allow(clippy::too_many_arguments)]
fn launch_byte_tiers(
    g: &Gpu,
    d_enc: u64,
    d_cb: u64,
    d_off: u64,
    d_len: u64,
    d_qbias: u64,
    d_mat22: u64,
    d_out: u64,
    go: i32,
    ge: i32,
    rev: i32,
    seq_len: &[u32],
    mut t16: Vec<SwPair>,
    mut t32: Vec<SwPair>,
    mut tlarge: Vec<SwPair>,
) -> Result<(), String> {
    let mut keep = Vec::new();
    let dlen_of = |p: &SwPair| if rev != 0 { p.db_end as u32 } else { seq_len[p.t_idx as usize] };
    if !t16.is_empty() {
        t16.sort_unstable_by(|a, b| dlen_of(b).cmp(&dlen_of(a)).then(a.q_idx.cmp(&b.q_idx)));
        let d_p = g.upload(&t16)?;
        let f = g.function("mmsf_sw_byte_gpu_16")?;
        let args = SwArgs {
            enc: d_enc, cb: d_cb, seq_off: d_off, seq_len: d_len, q_bias: d_qbias, sub_mat22: d_mat22,
            pairs: d_p.ptr, n_pairs: t16.len() as u32, go, ge, rev, workspace: 0, ws_stride: 0, _pad0: 0, out: d_out,
        };
        let grid = ((t16.len() as u32).div_ceil(4), 1);
        g.launch(f, grid, 128, &args, "mmsf_sw_byte_gpu_16")?;
        keep.push(d_p);
    }
    if !t32.is_empty() {
        t32.sort_unstable_by(|a, b| dlen_of(b).cmp(&dlen_of(a)).then(a.q_idx.cmp(&b.q_idx)));
        let d_p = g.upload(&t32)?;
        let f = g.function("mmsf_sw_byte_gpu_32")?;
        let args = SwArgs {
            enc: d_enc, cb: d_cb, seq_off: d_off, seq_len: d_len, q_bias: d_qbias, sub_mat22: d_mat22,
            pairs: d_p.ptr, n_pairs: t32.len() as u32, go, ge, rev, workspace: 0, ws_stride: 0, _pad0: 0, out: d_out,
        };
        let grid = ((t32.len() as u32).div_ceil(4), 1);
        g.launch(f, grid, 128, &args, "mmsf_sw_byte_gpu_32")?;
        keep.push(d_p);
    }
    if !tlarge.is_empty() {
        tlarge.sort_unstable_by(|a, b| dlen_of(b).cmp(&dlen_of(a)).then(a.q_idx.cmp(&b.q_idx)));
        let max_ql = tlarge
            .iter()
            .map(|p| if rev != 0 { (p.q_end + 1) as usize } else { seq_len[p.q_idx as usize] as usize })
            .max()
            .unwrap_or(1024);
        let ws_stride = max_ql.div_ceil(32);
        let n_blocks = (tlarge.len() as u32).div_ceil(4).min(512);
        let n_warps = (n_blocks as usize) * 4;
        let d_ws = g.alloc(n_warps * ws_stride * 64)?;
        let d_p = g.upload(&tlarge)?;
        let f = g.function("mmsf_sw_byte_gpu_large")?;
        let args = SwArgs {
            enc: d_enc, cb: d_cb, seq_off: d_off, seq_len: d_len, q_bias: d_qbias, sub_mat22: d_mat22,
            pairs: d_p.ptr, n_pairs: tlarge.len() as u32, go, ge, rev, workspace: d_ws.ptr, ws_stride: ws_stride as u32, _pad0: 0, out: d_out,
        };
        g.launch(f, (n_blocks, 1), 128, &args, "mmsf_sw_byte_gpu_large")?;
        keep.push(d_p);
        keep.push(d_ws);
    }
    if !keep.is_empty() {
        g.sync("mmsf_sw_byte_gpu")?;
    }
    drop(keep);
    Ok(())
}

/// Helper: launch a tiered word SW batch (fwd or rev, including `qlen > 1024` via `_large`).
#[allow(clippy::too_many_arguments)]
fn launch_word_tiers(
    g: &Gpu,
    d_enc: u64,
    d_cb: u64,
    d_off: u64,
    d_len: u64,
    d_qbias: u64,
    d_mat22: u64,
    d_out: u64,
    go: i32,
    ge: i32,
    rev: i32,
    seq_len: &[u32],
    mut t16: Vec<SwPair>,
    mut t32: Vec<SwPair>,
    mut t64: Vec<SwPair>,
    mut tlarge: Vec<SwPair>,
) -> Result<(), String> {
    let mut keep = Vec::new();
    let dlen_of = |p: &SwPair| if rev != 0 { p.db_end as u32 } else { seq_len[p.t_idx as usize] };
    if !t16.is_empty() {
        t16.sort_unstable_by(|a, b| dlen_of(b).cmp(&dlen_of(a)).then(a.q_idx.cmp(&b.q_idx)));
        let d_p = g.upload(&t16)?;
        let f = g.function("mmsf_sw_word_gpu_16")?;
        let args = SwArgs {
            enc: d_enc, cb: d_cb, seq_off: d_off, seq_len: d_len, q_bias: d_qbias, sub_mat22: d_mat22,
            pairs: d_p.ptr, n_pairs: t16.len() as u32, go, ge, rev, workspace: 0, ws_stride: 0, _pad0: 0, out: d_out,
        };
        let grid = ((t16.len() as u32).div_ceil(8), 1);
        g.launch(f, grid, 128, &args, "mmsf_sw_word_gpu_16")?;
        keep.push(d_p);
    }
    if !t32.is_empty() {
        t32.sort_unstable_by(|a, b| dlen_of(b).cmp(&dlen_of(a)).then(a.q_idx.cmp(&b.q_idx)));
        let d_p = g.upload(&t32)?;
        let f = g.function("mmsf_sw_word_gpu_32")?;
        let args = SwArgs {
            enc: d_enc, cb: d_cb, seq_off: d_off, seq_len: d_len, q_bias: d_qbias, sub_mat22: d_mat22,
            pairs: d_p.ptr, n_pairs: t32.len() as u32, go, ge, rev, workspace: 0, ws_stride: 0, _pad0: 0, out: d_out,
        };
        let grid = ((t32.len() as u32).div_ceil(8), 1);
        g.launch(f, grid, 128, &args, "mmsf_sw_word_gpu_32")?;
        keep.push(d_p);
    }
    if !t64.is_empty() {
        t64.sort_unstable_by(|a, b| dlen_of(b).cmp(&dlen_of(a)).then(a.q_idx.cmp(&b.q_idx)));
        let d_p = g.upload(&t64)?;
        let f = g.function("mmsf_sw_word_gpu_64")?;
        let args = SwArgs {
            enc: d_enc, cb: d_cb, seq_off: d_off, seq_len: d_len, q_bias: d_qbias, sub_mat22: d_mat22,
            pairs: d_p.ptr, n_pairs: t64.len() as u32, go, ge, rev, workspace: 0, ws_stride: 0, _pad0: 0, out: d_out,
        };
        let grid = ((t64.len() as u32).div_ceil(4), 1);
        g.launch(f, grid, 64, &args, "mmsf_sw_word_gpu_64")?;
        keep.push(d_p);
    }
    if !tlarge.is_empty() {
        tlarge.sort_unstable_by(|a, b| dlen_of(b).cmp(&dlen_of(a)).then(a.q_idx.cmp(&b.q_idx)));
        let max_ql = tlarge
            .iter()
            .map(|p| if rev != 0 { (p.q_end + 1) as usize } else { seq_len[p.q_idx as usize] as usize })
            .max()
            .unwrap_or(1024);
        let ws_stride = max_ql.div_ceil(16);
        let n_blocks = (tlarge.len() as u32).div_ceil(8).min(512);
        let n_hws = (n_blocks as usize) * 8;
        let d_ws = g.alloc(n_hws * ws_stride * 64)?;
        let d_p = g.upload(&tlarge)?;
        let f = g.function("mmsf_sw_word_gpu_large")?;
        let args = SwArgs {
            enc: d_enc, cb: d_cb, seq_off: d_off, seq_len: d_len, q_bias: d_qbias, sub_mat22: d_mat22,
            pairs: d_p.ptr, n_pairs: tlarge.len() as u32, go, ge, rev, workspace: d_ws.ptr, ws_stride: ws_stride as u32, _pad0: 0, out: d_out,
        };
        g.launch(f, (n_blocks, 1), 128, &args, "mmsf_sw_word_gpu_large")?;
        keep.push(d_p);
        keep.push(d_ws);
    }
    if !keep.is_empty() {
        g.sync("mmsf_sw_word_gpu")?;
    }
    drop(keep);
    Ok(())
}

/// GPU-accelerated `align_subset_for_clust`, bit-identical to CPU `align::align_subset_for_clust`.
pub(crate) fn run_align_subset(
    g: &Gpu,
    db: &SeqDb,
    qkeys: &[u32],
    pref: &[Vec<PrefHit>],
    p: &Params,
    db_res: u64,
    sim_type: u8,
) -> Result<Vec<Vec<AlnRec>>, String> {
    if p.alt_alignment > 0 || p.score_bias != 0.0 {
        return Err("alt-ali / score-bias not supported on GPU align path".into());
    }
    let n = qkeys.len();
    let mut alignment_mode = p.alignment_mode;
    if p.add_backtrace {
        alignment_mode = 3;
    }
    let sw_mode = init_sw_mode(alignment_mode, p.cov, p.min_seq_id);
    let m = SubMatrix::blosum62(2.0, p.score_bias as f64);
    let ev = Evaluer::new("blosum62.out", p.gap_open, p.gap_extend, db_res);
    let prof = crate::util::prof_enabled();
    let t0 = Instant::now();

    // 1. Separate self-only queries, GPU-eligible queries (qlen <= 1024 && max_tlen <= 2048),
    // and ultra-long queries (qlen > 1024 || max_tlen > 2048) that run concurrently on CPU.
    let mut out: Vec<Vec<AlnRec>> = vec![Vec::new(); n];
    let mut key_to_active = vec![u32::MAX; db.n()];
    let mut active_keys: Vec<u32> = Vec::new();
    let mut active_queries: Vec<usize> = Vec::new();
    let mut cpu_long_idx: Vec<usize> = Vec::new();
    let mut cpu_long_keys: Vec<u32> = Vec::new();
    let mut cpu_long_pref: Vec<Vec<PrefHit>> = Vec::new();
    let mut pair_q_act: Vec<u32> = Vec::new();
    let mut pair_t_act: Vec<u32> = Vec::new();
    let mut pair_t_key: Vec<u32> = Vec::new();
    let mut q_pair_ranges: Vec<(usize, usize)> = Vec::new();

    let mut bias_buf_tmp: Vec<f32> = Vec::new();
    let mut bt_tmp: Vec<u8> = Vec::new();
    let intern = |k: u32, map: &mut [u32], list: &mut Vec<u32>| -> u32 {
        let cur = map[k as usize];
        if cur != u32::MAX {
            return cur;
        }
        let id = list.len() as u32;
        map[k as usize] = id;
        list.push(k);
        id
    };

    for i in 0..n {
        let hits = &pref[i];
        if hits.is_empty() {
            continue;
        }
        let qk = qkeys[i];
        let qlen_u = db.len[qk as usize];
        let qlen = qlen_u as f32;
        let mut has_non_self = false;
        for h in hits {
            if h.target != qk && can_be_covered(p.cov, p.cov_mode, qlen, db.len[h.target as usize] as f32) {
                has_non_self = true;
                break;
            }
        }
        if !has_non_self {
            let mut res = Vec::with_capacity(1);
            let (mut passed, mut rejected) = (0usize, 0usize);
            for h in hits {
                if !(passed < p.max_accept && rejected < p.max_rejected) {
                    break;
                }
                if h.target != qk || !can_be_covered(p.cov, p.cov_mode, qlen, qlen) {
                    rejected += 1;
                    continue;
                }
                let score = if sim_type == 1 {
                    let al = score_identical_raw(db.seq(qk as usize), &m, p.comp_bias_corr, p.comp_bias_corr_scale, &mut bias_buf_tmp, &ev, sw_mode, false, &mut bt_tmp);
                    (ev.bit_score(al.score1 as f64) + 0.5) as i32
                } else {
                    0
                };
                res.push(AlnRec { target: qk, score, seq_id: 1.0 });
                passed += 1;
                rejected = 0;
            }
            out[i] = res;
            continue;
        }
        if qlen_u > 1024 {
            cpu_long_idx.push(i);
            cpu_long_keys.push(qk);
            cpu_long_pref.push(hits.clone());
            continue;
        }
        let qa = intern(qk, &mut key_to_active, &mut active_keys);
        let p0 = pair_q_act.len();
        for h in hits {
            let tk = h.target;
            if tk != qk && can_be_covered(p.cov, p.cov_mode, qlen, db.len[tk as usize] as f32) {
                let ta = intern(tk, &mut key_to_active, &mut active_keys);
                pair_q_act.push(qa);
                pair_t_act.push(ta);
                pair_t_key.push(tk);
            }
        }
        let p1 = pair_q_act.len();
        active_queries.push(i);
        q_pair_ranges.push((p0, p1));
    }

    let n_pairs = pair_q_act.len();
    if n_pairs == 0 {
        if !cpu_long_keys.is_empty() {
            let long_res = crate::align::align_subset_for_clust(db, &cpu_long_keys, &cpu_long_pref, p, db_res, sim_type);
            for (li, recs) in cpu_long_idx.into_iter().zip(long_res) {
                out[li] = recs;
            }
        }
        return Ok(out);
    }

    // 2. Pack only active sequences' `enc` bytes.
    let n_act = active_keys.len();
    let mut enc_packed: Vec<u8> = Vec::new();
    let mut seq_off: Vec<u32> = Vec::with_capacity(n_act);
    let mut seq_len: Vec<u32> = Vec::with_capacity(n_act);
    let total_act_res: usize = active_keys.iter().map(|&k| db.len[k as usize] as usize).sum();
    if total_act_res > u32::MAX as usize {
        return Err("active residues exceed 4 GiB for u32 offsets".into());
    }
    enc_packed.reserve(total_act_res);
    for &k in &active_keys {
        seq_off.push(enc_packed.len() as u32);
        seq_len.push(db.len[k as usize]);
        enc_packed.extend_from_slice(db.seq(k as usize));
    }

    let mut sub_mat = [0i8; ALPH * ALPH];
    let mut sub_mat22 = [0i8; ALPH * 22];
    let mut min_mat = 0i32;
    for a in 0..ALPH {
        for b in 0..ALPH {
            let v = m.sub[a][b] as i8;
            sub_mat[a * ALPH + b] = v;
            sub_mat22[a * 22 + b] = v;
            min_mat = min_mat.min(v as i32);
        }
    }

    let t_prep = t0.elapsed().as_secs_f64();

    // 3-6. Run GPU SW (qlen <= 1024) overlapped concurrently with CPU AVX2/AVX-512 on ultra-long queries!
    let cpu_threads = effective_threads(p.threads).saturating_sub(1).max(1);
    let mut cpu_p = p.clone();
    cpu_p.threads = cpu_threads;
    let cpu_long_keys_ref = &cpu_long_keys;
    let cpu_long_pref_ref = &cpu_long_pref;

    let (gpu_res, long_res) = std::thread::scope(|s| {
        let cpu_handle = s.spawn(|| {
            if cpu_long_keys_ref.is_empty() {
                Vec::new()
            } else {
                crate::align::align_subset_for_clust(db, cpu_long_keys_ref, cpu_long_pref_ref, &cpu_p, db_res, sim_type)
            }
        });

        #[allow(clippy::type_complexity)]
        let gpu_out: Result<(Vec<SwEndOut>, Vec<SwEndOut>, Vec<f64>, Vec<bool>, Vec<i16>, Vec<i8>, usize, f64, f64, f64, f64), String> = (|| {
            let d_enc = g.upload(&enc_packed)?;
            let d_off = g.upload(&seq_off)?;
            let d_len = g.upload(&seq_len)?;
            let d_mat = g.upload(&sub_mat)?;
            let d_mat22 = g.upload(&sub_mat22)?;
            let d_pback = g.upload(&m.p_back)?;
            let d_cb = g.alloc(enc_packed.len())?;
            let d_qbias = g.alloc(n_act)?;
            let d_self_sc = g.alloc(n_act * 2)?;
            let d_out = g.alloc(n_pairs * std::mem::size_of::<SwEndOut>())?;

            let f_cb = g.function("mmsf_comp_bias_gpu")?;
            let cb_args = CompBiasArgs {
                enc: d_enc.ptr,
                seq_off: d_off.ptr,
                seq_len: d_len.ptr,
                n_seqs: n_act as u32,
                _pad0: 0,
                sub_mat: d_mat.ptr,
                p_back: d_pback.ptr,
                scale: p.comp_bias_corr_scale,
                comp_bias: if p.comp_bias_corr { 1 } else { 0 },
                min_mat,
                _pad1: 0,
                cb_out: d_cb.ptr,
                bias_out: d_qbias.ptr,
                self_score_out: d_self_sc.ptr,
            };
            g.launch(f_cb, (n_act as u32, 1), 128, &cb_args, "mmsf_comp_bias_gpu")?;
            g.sync("mmsf_comp_bias_gpu")?;
            let mut self_scores = vec![0i16; n_act];
            g.download(&d_self_sc, &mut self_scores)?;
            let t_cb = t0.elapsed().as_secs_f64();

            // Forward byte pass (32-lane warp, including qlen > 1024 via _large).
            let (mut b16, mut b32, mut blarge) = (Vec::new(), Vec::new(), Vec::new());
            for pi in 0..n_pairs {
                let qa = pair_q_act[pi];
                let ql = seq_len[qa as usize] as usize;
                let pr = SwPair { q_idx: qa, t_idx: pair_t_act[pi], q_end: 0, db_end: 0, terminate: -1, orig_idx: pi as u32 };
                if ql <= 512 {
                    b16.push(pr);
                } else if ql <= 1024 {
                    b32.push(pr);
                } else {
                    blarge.push(pr);
                }
            }
            launch_byte_tiers(
                g, d_enc.ptr, d_cb.ptr, d_off.ptr, d_len.ptr, d_qbias.ptr, d_mat22.ptr, d_out.ptr,
                p.gap_open, p.gap_extend, 0, &seq_len, b16, b32, blarge,
            )?;
            let mut fwd_res = vec![SwEndOut::default(); n_pairs];
            g.download(&d_out, &mut fwd_res)?;
            let t_fbyte = t0.elapsed().as_secs_f64();

            // Forward word pass (16-lane half-warp, including qlen > 1024 via _large) for byte-overflowed pairs.
            let mut is_word = vec![false; n_pairs];
            let (mut w16, mut w32, mut w64, mut wlarge) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut n_word = 0usize;
            for pi in 0..n_pairs {
                if fwd_res[pi].score < 0 {
                    is_word[pi] = true;
                    n_word += 1;
                    let qa = pair_q_act[pi];
                    let ql = seq_len[qa as usize] as usize;
                    let pr = SwPair { q_idx: qa, t_idx: pair_t_act[pi], q_end: 0, db_end: 0, terminate: -1, orig_idx: pi as u32 };
                    if ql <= 256 {
                        w16.push(pr);
                    } else if ql <= 512 {
                        w32.push(pr);
                    } else if ql <= 1024 {
                        w64.push(pr);
                    } else {
                        wlarge.push(pr);
                    }
                }
            }
            if n_word > 0 {
                launch_word_tiers(
                    g, d_enc.ptr, d_cb.ptr, d_off.ptr, d_len.ptr, d_qbias.ptr, d_mat22.ptr, d_out.ptr,
                    p.gap_open, p.gap_extend, 0, &seq_len, w16, w32, w64, wlarge,
                )?;
                g.download(&d_out, &mut fwd_res)?;
            }
            let t_fword = t0.elapsed().as_secs_f64();

            // Reverse pass (when sw_mode >= 1) for pairs passing forward evalue & coverage.
            let mut rev_res = vec![SwEndOut { score: -1, db_end: -1, q_end: -1 }; n_pairs];
            let mut fwd_eval = vec![0.0f64; n_pairs];
            let mut rev_needed = vec![false; n_pairs];
            if sw_mode >= 1 {
                let (mut rb16, mut rb32, mut rblarge) = (Vec::new(), Vec::new(), Vec::new());
                let (mut rw16, mut rw32, mut rw64, mut rwlarge) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for pi in 0..n_pairs {
                    let f = fwd_res[pi];
                    let ql = seq_len[pair_q_act[pi] as usize];
                    let dl = seq_len[pair_t_act[pi] as usize];
                    let eval = ev.evalue(f.score as f64, ql as f64);
                    fwd_eval[pi] = eval;
                    if f.db_end == -1 || eval > p.evalue {
                        continue;
                    }
                    let qcov = compute_cov(0, f.q_end as u32, ql);
                    let tcov = compute_cov(0, f.db_end as u32, dl);
                    if !has_coverage(p.cov, p.cov_mode, qcov, tcov) {
                        continue;
                    }
                    rev_needed[pi] = true;
                    let rql = (f.q_end + 1) as usize;
                    let pr = SwPair {
                        q_idx: pair_q_act[pi],
                        t_idx: pair_t_act[pi],
                        q_end: f.q_end,
                        db_end: f.db_end,
                        terminate: f.score,
                        orig_idx: pi as u32,
                    };
                    if !is_word[pi] {
                        if rql <= 512 {
                            rb16.push(pr);
                        } else if rql <= 1024 {
                            rb32.push(pr);
                        } else {
                            rblarge.push(pr);
                        }
                    } else if rql <= 256 {
                        rw16.push(pr);
                    } else if rql <= 512 {
                        rw32.push(pr);
                    } else if rql <= 1024 {
                        rw64.push(pr);
                    } else {
                        rwlarge.push(pr);
                    }
                }
                let d_rev_out = g.alloc(n_pairs * std::mem::size_of::<SwEndOut>())?;
                launch_byte_tiers(
                    g, d_enc.ptr, d_cb.ptr, d_off.ptr, d_len.ptr, d_qbias.ptr, d_mat22.ptr, d_rev_out.ptr,
                    p.gap_open, p.gap_extend, 1, &seq_len, rb16, rb32, rblarge,
                )?;
                launch_word_tiers(
                    g, d_enc.ptr, d_cb.ptr, d_off.ptr, d_len.ptr, d_qbias.ptr, d_mat22.ptr, d_rev_out.ptr,
                    p.gap_open, p.gap_extend, 1, &seq_len, rw16, rw32, rw64, rwlarge,
                )?;
                g.download(&d_rev_out, &mut rev_res)?;
            } else {
                for pi in 0..n_pairs {
                    let ql = seq_len[pair_q_act[pi] as usize];
                    fwd_eval[pi] = ev.evalue(fwd_res[pi].score as f64, ql as f64);
                }
            }
            let t_rev = t0.elapsed().as_secs_f64();

            let cb_host: Vec<i8> = if sw_mode == 2 {
                let mut v = vec![0i8; enc_packed.len()];
                g.download(&d_cb, &mut v)?;
                v
            } else {
                Vec::new()
            };
            Ok((fwd_res, rev_res, fwd_eval, rev_needed, self_scores, cb_host, n_word, t_cb, t_fbyte, t_fword, t_rev))
        })();

        let long_res = cpu_handle.join().unwrap();
        (gpu_out, long_res)
    });
    let (fwd_res, rev_res, fwd_eval, rev_needed, self_scores, cb_host, n_word, t_cb, t_fbyte, t_fword, t_rev) = gpu_res?;
    for (li, recs) in cpu_long_idx.into_iter().zip(long_res) {
        out[li] = recs;
    }

    // 7. Assemble per-query results in parallel on CPU (exact checkCriteria + compareHits).
    let threads = effective_threads(p.threads);
    let out_ptr = SendPtr(out.as_mut_ptr());
    let aq_ref = &active_queries;
    let qpr_ref = &q_pair_ranges;
    let fwd_ref = &fwd_res;
    let rev_ref = &rev_res;
    let eval_ref = &fwd_eval;
    let rneed_ref = &rev_needed;
    let ptkey_ref = &pair_t_key;
    let pqact_ref = &pair_q_act;
    let ptact_ref = &pair_t_act;
    let soff_ref = &seq_off;
    let enc_ref = &enc_packed;
    let cb_ref = &cb_host;
    let self_ref = &self_scores;
    let sub_ref = &sub_mat;
    let ev_ref = &ev;

    par_for(active_queries.len(), threads, 64, |_, ai| {
        let op = &out_ptr;
        let qi = aq_ref[ai];
        let qk = qkeys[qi];
        let hits = &pref[qi];
        let (p0, _p1) = qpr_ref[ai];
        let mut cur_pi = p0;
        let qlen = db.len[qk as usize];
        let mut results: Vec<GpuRes> = Vec::with_capacity(hits.len().min(16));
        let (mut passed, mut rejected) = (0usize, 0usize);
        let mut bws = BandedWs::default();

        for h in hits {
            if !(passed < p.max_accept && rejected < p.max_rejected) {
                break;
            }
            let tk = h.target;
            let tlen = db.len[tk as usize];
            if !can_be_covered(p.cov, p.cov_mode, qlen as f32, tlen as f32) {
                rejected += 1;
                continue;
            }
            if tk == qk {
                let qa = pqact_ref[p0] as usize;
                let sc1 = self_ref[qa] as i32 as u32;
                let score = (ev_ref.bit_score(sc1 as f64) + 0.5) as i32;
                let eval_v = ev_ref.evalue(sc1 as f64, qlen as f64);
                results.push(GpuRes {
                    db_key: qk,
                    score,
                    seq_id: 1.0,
                    eval: eval_v,
                    db_len: qlen,
                });
                passed += 1;
                rejected = 0;
                continue;
            }

            let pi = cur_pi;
            cur_pi += 1;
            debug_assert_eq!(ptkey_ref[pi], tk);
            let f = fwd_ref[pi];
            let eval_v = eval_ref[pi];
            let mut q_start = -1i32;
            let mut db_start = -1i32;
            let mut qcov = 0.0f32;
            let mut dbcov = 0.0f32;
            let mut has_cigar = false;
            let mut identical = 0u32;
            let mut bt_len = 0u32;

            if f.db_end != -1 {
                if sw_mode == 0 {
                    // SCORE_ONLY
                } else if rneed_ref[pi] {
                    let rb = rev_ref[pi];
                    assert_eq!(
                        rb.score, f.score,
                        "GPU forward/backward SW score differ: {} {} (qlen {}, dlen {})",
                        f.score, rb.score, qlen, tlen
                    );
                    db_start = rb.db_end;
                    q_start = f.q_end - rb.q_end;
                    qcov = compute_cov(q_start as u32, f.q_end as u32, qlen);
                    dbcov = compute_cov(db_start as u32, f.db_end as u32, tlen);
                    if sw_mode == 2 && has_coverage(p.cov, p.cov_mode, qcov, dbcov) {
                        let dl = (f.db_end - db_start + 1) as usize;
                        let ql = (f.q_end - q_start + 1) as usize;
                        let band = (dl as i32 - ql as i32).abs() + 1;
                        let qa = pqact_ref[pi] as usize;
                        let ta = ptact_ref[pi] as usize;
                        let q0 = soff_ref[qa] as usize + q_start as usize;
                        let t0 = soff_ref[ta] as usize + db_start as usize;
                        if crate::align::sw::banded_sw_ws(
                            &mut bws,
                            &enc_ref[t0..t0 + dl],
                            &enc_ref[q0..q0 + ql],
                            &cb_ref[q0..q0 + ql],
                            sub_ref,
                            f.score,
                            p.gap_open,
                            p.gap_extend,
                            band,
                        ) {
                            has_cigar = true;
                            let mut tpos = t0;
                            let mut qpos = q0;
                            for &(len, op) in crate::align::sw::banded_ws_runs(&bws) {
                                bt_len += len;
                                match op {
                                    b'M' => {
                                        for _ in 0..len {
                                            identical += (enc_ref[tpos] == enc_ref[qpos]) as u32;
                                            qpos += 1;
                                            tpos += 1;
                                        }
                                    }
                                    b'I' => qpos += len as usize,
                                    _ => tpos += len as usize,
                                }
                            }
                        }
                    }
                } else {
                    qcov = compute_cov(0, f.q_end as u32, qlen);
                    dbcov = compute_cov(0, f.db_end as u32, tlen);
                }
            }

            let mut aln_len = compute_aln_length(q_start, f.q_end, db_start, f.db_end);
            let seq_id = match sw_mode {
                2 => {
                    if has_cigar {
                        aln_len = bt_len;
                    }
                    compute_seq_id(p.seq_id_mode, identical as i32, qlen as i32, tlen as i32, aln_len as i32)
                }
                1 => {
                    let qa_l = (f.q_end as u32).wrapping_sub(q_start as u32).max(1);
                    let da_l = (f.db_end as u32).wrapping_sub(db_start as u32).max(1);
                    estimate_seq_id(f.score as u16, qa_l, da_l)
                }
                _ => estimate_seq_id(f.score as u16, (f.q_end as u32).max(1), (f.db_end as u32).max(1)),
            };
            let bits = (ev_ref.bit_score(f.score as f64) + 0.5) as i32;
            let ok = eval_v <= p.evalue
                && seq_id >= p.min_seq_id
                && has_coverage(p.cov, p.cov_mode, qcov, dbcov)
                && (p.min_aln_len as i32) <= aln_len as i32;
            if ok {
                results.push(GpuRes {
                    db_key: tk,
                    score: bits,
                    seq_id,
                    eval: eval_v,
                    db_len: tlen,
                });
                passed += 1;
                rejected = 0;
            } else {
                rejected += 1;
            }
        }
        if results.len() > 1 {
            results.sort_by(cmp_gpu_res);
        }
        let recs: Vec<AlnRec> = results
            .into_iter()
            .map(|r| AlnRec { target: r.db_key, score: r.score, seq_id: fast_seq_id_f32(r.seq_id) })
            .collect();
        // SAFETY: disjoint index qi.
        unsafe { *op.0.add(qi) = recs };
    });

    let t_done = t0.elapsed().as_secs_f64();
    if prof {
        eprintln!(
            "  [prof gpu_align] active_seqs={n_act} pairs={n_pairs} word={n_word} | prep={:.3}s cb={:.3}s fbyte={:.3}s fword={:.3}s rev={:.3}s finish={:.3}s total={:.3}s",
            t_prep,
            t_cb - t_prep,
            t_fbyte - t_cb,
            t_fword - t_fbyte,
            t_rev - t_fword,
            t_done - t_rev,
            t_done
        );
    }
    Ok(out)
}

#[derive(Clone, Debug)]
struct GpuFullRes {
    db_key: u32,
    score: i32,
    raw: u32,
    seq_id: f32,
    eval: f64,
    q_start: i32,
    q_end: i32,
    q_len: u32,
    db_start: i32,
    db_end: i32,
    db_len: u32,
    bt: Vec<u8>,
}

#[inline]
fn cmp_gpu_full_res(a: &GpuFullRes, b: &GpuFullRes) -> std::cmp::Ordering {
    use std::cmp::Ordering::*;
    if a.eval != b.eval {
        return if a.eval < b.eval { Less } else { Greater };
    }
    if a.score != b.score {
        return b.score.cmp(&a.score);
    }
    if a.db_len != b.db_len {
        return a.db_len.cmp(&b.db_len);
    }
    a.db_key.cmp(&b.db_key)
}

fn to_aln_hit(r: GpuFullRes, add_backtrace: bool) -> AlnHit {
    let seq_id = fast_seq_id_f32(r.seq_id);
    let evalue: f64 = crate::align::output::fmt_e3(r.eval).parse::<f64>().unwrap();
    let adj_q = if r.q_start == -1 { 0 } else { r.q_start };
    let adj_d = if r.db_start == -1 { 0 } else { r.db_start };
    AlnHit {
        target: r.db_key,
        score: r.score,
        raw: r.raw as i32,
        seq_id,
        evalue,
        qstart: r.q_start,
        qend: r.q_end,
        qlen: r.q_len,
        tstart: r.db_start,
        tend: r.db_end,
        tlen: r.db_len,
        aln_len: compute_aln_length(adj_q, r.q_end, adj_d, r.db_end),
        qcov: compute_cov(adj_q as u32, r.q_end as u32, r.q_len),
        tcov: compute_cov(adj_d as u32, r.db_end as u32, r.db_len),
        backtrace: if add_backtrace { Some(compress_alignment(&r.bt)) } else { None },
    }
}

/// GPU-accelerated `align_all_opts` for `easy-search`, `search`, `easy-linsearch`, and `linsearch`.
/// Bit-identical to CPU `align::align_all_opts`.
pub(crate) fn run_align_all(
    g: &Gpu,
    q: &SeqDb,
    t: &SeqDb,
    pref: &[Vec<PrefHit>],
    p: &Params,
    same_db: bool,
    o: &AlignOpts,
) -> Result<Vec<Vec<AlnHit>>, String> {
    if p.alt_alignment > 0 || p.score_bias != 0.0 {
        return Err("alt-ali / score-bias not supported on GPU align path".into());
    }
    let nq = q.n();
    assert_eq!(pref.len(), nq, "prefilter result count != query count");
    let mut alignment_mode = p.alignment_mode;
    let add_backtrace = p.add_backtrace;
    if add_backtrace {
        alignment_mode = 3;
    }
    let sw_mode = init_sw_mode(alignment_mode, p.cov, p.min_seq_id);
    let m = SubMatrix::blosum62(2.0, p.score_bias as f64);
    let db_res = o.db_res_count.unwrap_or(t.total_residues() as u64);
    let ev = Evaluer::new("blosum62.out", p.gap_open, p.gap_extend, db_res);
    let allow_id = o.include_identity || same_db;
    let prof = crate::util::prof_enabled();
    let t0 = Instant::now();

    let mut out: Vec<Vec<AlnHit>> = vec![Vec::new(); nq];
    // Pack active queries as indices [0..n_q_act], then active targets as [n_q_act..n_act].
    let mut q_to_act = vec![u32::MAX; nq];
    let mut t_to_act = vec![u32::MAX; t.n()];
    let mut act_q_keys: Vec<u32> = Vec::new();
    let mut act_t_keys: Vec<u32> = Vec::new();

    let mut active_queries: Vec<usize> = Vec::new();
    let mut cpu_long_q: Vec<usize> = Vec::new();
    let mut pair_q_act: Vec<u32> = Vec::new();
    let mut pair_t_orig: Vec<u32> = Vec::new();
    let mut q_pair_ranges: Vec<(usize, usize)> = Vec::new();

    let mut bias_buf_tmp: Vec<f32> = Vec::new();
    let mut bt_tmp: Vec<u8> = Vec::new();

    for qi in 0..nq {
        let hits = &pref[qi];
        if hits.is_empty() {
            continue;
        }
        let qlen_u = q.len[qi];
        let qlen = qlen_u as f32;
        let mut has_non_self = false;
        for h in hits {
            let ti = h.target as usize;
            if !(qi == ti && allow_id) && can_be_covered(p.cov, p.cov_mode, qlen, t.len[ti] as f32) {
                has_non_self = true;
                break;
            }
        }
        if !has_non_self {
            let mut results: Vec<GpuFullRes> = Vec::new();
            let (mut passed, mut rejected) = (0usize, 0usize);
            for h in hits {
                if !(passed < p.max_accept && rejected < p.max_rejected) {
                    break;
                }
                let ti = h.target as usize;
                if !can_be_covered(p.cov, p.cov_mode, qlen, t.len[ti] as f32) {
                    rejected += 1;
                    continue;
                }
                if qi == ti && allow_id {
                    bt_tmp.clear();
                    let al = score_identical_raw(q.seq(qi), &m, p.comp_bias_corr, p.comp_bias_corr_scale, &mut bias_buf_tmp, &ev, sw_mode, add_backtrace, &mut bt_tmp);
                    let bits = (ev.bit_score(al.score1 as f64) + 0.5) as i32;
                    results.push(GpuFullRes {
                        db_key: ti as u32,
                        score: bits,
                        raw: al.score1,
                        seq_id: 1.0,
                        eval: al.evalue,
                        q_start: al.q_start,
                        q_end: al.q_end,
                        q_len: qlen_u,
                        db_start: al.db_start,
                        db_end: al.db_end,
                        db_len: qlen_u,
                        bt: if add_backtrace { bt_tmp.clone() } else { Vec::new() },
                    });
                    passed += 1;
                    rejected = 0;
                } else {
                    rejected += 1;
                }
            }
            out[qi] = results.into_iter().map(|r| to_aln_hit(r, add_backtrace)).collect();
            continue;
        }
        if qlen_u > 1024 {
            cpu_long_q.push(qi);
            continue;
        }
        let qa = if q_to_act[qi] != u32::MAX {
            q_to_act[qi]
        } else {
            let id = act_q_keys.len() as u32;
            q_to_act[qi] = id;
            act_q_keys.push(qi as u32);
            id
        };
        let p0 = pair_q_act.len();
        for h in hits {
            let ti = h.target as usize;
            if !(qi == ti && allow_id) && can_be_covered(p.cov, p.cov_mode, qlen, t.len[ti] as f32) {
                if t_to_act[ti] == u32::MAX {
                    let id = act_t_keys.len() as u32;
                    t_to_act[ti] = id;
                    act_t_keys.push(ti as u32);
                }
                pair_q_act.push(qa);
                pair_t_orig.push(ti as u32);
            }
        }
        let p1 = pair_q_act.len();
        active_queries.push(qi);
        q_pair_ranges.push((p0, p1));
    }

    let n_pairs = pair_q_act.len();
    let n_q_act = act_q_keys.len();
    let n_t_act = act_t_keys.len();
    let n_act = n_q_act + n_t_act;

    if n_pairs == 0 {
        if !cpu_long_q.is_empty() {
            let sub_q_ord: Vec<usize> = cpu_long_q.clone();
            let sub_q = q.permuted(&sub_q_ord);
            let sub_pref: Vec<Vec<PrefHit>> = cpu_long_q.iter().map(|&qi| pref[qi].clone()).collect();
            let long_res = crate::align::align_all_opts(&sub_q, t, &sub_pref, p, false, &AlignOpts { db_res_count: Some(db_res), ..o.clone() });
            for (qi, v) in cpu_long_q.into_iter().zip(long_res) {
                out[qi] = v;
            }
        }
        return Ok(out);
    }

    // Map pair target indices into unified [0..n_act] space: target act index = n_q_act + t_to_act[ti].
    let pair_t_act: Vec<u32> = pair_t_orig.iter().map(|&ti| n_q_act as u32 + t_to_act[ti as usize]).collect();

    let total_act_res: usize = act_q_keys.iter().map(|&k| q.len[k as usize] as usize).sum::<usize>()
        + act_t_keys.iter().map(|&k| t.len[k as usize] as usize).sum::<usize>();
    if total_act_res > u32::MAX as usize {
        return Err("active residues exceed 4 GiB for u32 offsets".into());
    }
    let mut enc_packed: Vec<u8> = Vec::with_capacity(total_act_res);
    let mut seq_off: Vec<u32> = Vec::with_capacity(n_act);
    let mut seq_len: Vec<u32> = Vec::with_capacity(n_act);
    for &k in &act_q_keys {
        seq_off.push(enc_packed.len() as u32);
        seq_len.push(q.len[k as usize]);
        enc_packed.extend_from_slice(q.seq(k as usize));
    }
    let q_res_bytes = enc_packed.len();
    for &k in &act_t_keys {
        seq_off.push(enc_packed.len() as u32);
        seq_len.push(t.len[k as usize]);
        enc_packed.extend_from_slice(t.seq(k as usize));
    }

    let mut sub_mat = [0i8; ALPH * ALPH];
    let mut sub_mat22 = [0i8; ALPH * 22];
    let mut min_mat = 0i32;
    for a in 0..ALPH {
        for b in 0..ALPH {
            let v = m.sub[a][b] as i8;
            sub_mat[a * ALPH + b] = v;
            sub_mat22[a * 22 + b] = v;
            min_mat = min_mat.min(v as i32);
        }
    }
    let t_prep = t0.elapsed().as_secs_f64();

    let cpu_threads = effective_threads(p.threads).saturating_sub(1).max(1);
    let mut cpu_p = p.clone();
    cpu_p.threads = cpu_threads;
    let cpu_long_ref = &cpu_long_q;

    let (gpu_res, long_res) = std::thread::scope(|s| {
        let cpu_handle = s.spawn(|| {
            if cpu_long_ref.is_empty() {
                Vec::new()
            } else {
                let sub_q = q.permuted(cpu_long_ref);
                let sub_pref: Vec<Vec<PrefHit>> = cpu_long_ref.iter().map(|&qi| pref[qi].clone()).collect();
                crate::align::align_all_opts(
                    &sub_q,
                    t,
                    &sub_pref,
                    &cpu_p,
                    false,
                    &AlignOpts { include_identity: false, db_res_count: Some(db_res), force_scalar: o.force_scalar },
                )
            }
        });

        #[allow(clippy::type_complexity)]
        let gpu_out: Result<(Vec<SwEndOut>, Vec<SwEndOut>, Vec<f64>, Vec<bool>, Vec<i16>, Vec<i8>, usize, f64, f64, f64, f64), String> = (|| {
            let d_enc = g.upload(&enc_packed)?;
            let d_off = g.upload(&seq_off)?;
            let d_len = g.upload(&seq_len)?;
            let d_mat = g.upload(&sub_mat)?;
            let d_mat22 = g.upload(&sub_mat22)?;
            let d_pback = g.upload(&m.p_back)?;
            // Only active queries [0..n_q_act] need composition bias!
            let d_cb = g.alloc(q_res_bytes.max(1))?;
            let d_qbias = g.alloc(n_q_act.max(1))?;
            let d_self_sc = g.alloc(n_q_act.max(1) * 2)?;
            let d_out = g.alloc(n_pairs * std::mem::size_of::<SwEndOut>())?;

            let f_cb = g.function("mmsf_comp_bias_gpu")?;
            let cb_args = CompBiasArgs {
                enc: d_enc.ptr,
                seq_off: d_off.ptr,
                seq_len: d_len.ptr,
                n_seqs: n_q_act as u32,
                _pad0: 0,
                sub_mat: d_mat.ptr,
                p_back: d_pback.ptr,
                scale: p.comp_bias_corr_scale,
                comp_bias: if p.comp_bias_corr { 1 } else { 0 },
                min_mat,
                _pad1: 0,
                cb_out: d_cb.ptr,
                bias_out: d_qbias.ptr,
                self_score_out: d_self_sc.ptr,
            };
            g.launch(f_cb, (n_q_act as u32, 1), 128, &cb_args, "mmsf_comp_bias_gpu")?;
            g.sync("mmsf_comp_bias_gpu")?;
            let mut self_scores = vec![0i16; n_q_act];
            g.download(&d_self_sc, &mut self_scores)?;
            let t_cb = t0.elapsed().as_secs_f64();

            let (mut b16, mut b32, mut blarge) = (Vec::new(), Vec::new(), Vec::new());
            for pi in 0..n_pairs {
                let qa = pair_q_act[pi];
                let ql = seq_len[qa as usize] as usize;
                let pr = SwPair { q_idx: qa, t_idx: pair_t_act[pi], q_end: 0, db_end: 0, terminate: -1, orig_idx: pi as u32 };
                if ql <= 512 { b16.push(pr); } else if ql <= 1024 { b32.push(pr); } else { blarge.push(pr); }
            }
            launch_byte_tiers(
                g, d_enc.ptr, d_cb.ptr, d_off.ptr, d_len.ptr, d_qbias.ptr, d_mat22.ptr, d_out.ptr,
                p.gap_open, p.gap_extend, 0, &seq_len, b16, b32, blarge,
            )?;
            let mut fwd_res = vec![SwEndOut::default(); n_pairs];
            g.download(&d_out, &mut fwd_res)?;
            let t_fbyte = t0.elapsed().as_secs_f64();

            let mut is_word = vec![false; n_pairs];
            let (mut w16, mut w32, mut w64, mut wlarge) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut n_word = 0usize;
            for pi in 0..n_pairs {
                if fwd_res[pi].score < 0 {
                    is_word[pi] = true;
                    n_word += 1;
                    let qa = pair_q_act[pi];
                    let ql = seq_len[qa as usize] as usize;
                    let pr = SwPair { q_idx: qa, t_idx: pair_t_act[pi], q_end: 0, db_end: 0, terminate: -1, orig_idx: pi as u32 };
                    if ql <= 256 { w16.push(pr); } else if ql <= 512 { w32.push(pr); } else if ql <= 1024 { w64.push(pr); } else { wlarge.push(pr); }
                }
            }
            if n_word > 0 {
                launch_word_tiers(
                    g, d_enc.ptr, d_cb.ptr, d_off.ptr, d_len.ptr, d_qbias.ptr, d_mat22.ptr, d_out.ptr,
                    p.gap_open, p.gap_extend, 0, &seq_len, w16, w32, w64, wlarge,
                )?;
                g.download(&d_out, &mut fwd_res)?;
            }
            let t_fword = t0.elapsed().as_secs_f64();

            let mut rev_res = vec![SwEndOut { score: -1, db_end: -1, q_end: -1 }; n_pairs];
            let mut fwd_eval = vec![0.0f64; n_pairs];
            let mut rev_needed = vec![false; n_pairs];
            if sw_mode >= 1 {
                let (mut rb16, mut rb32, mut rblarge) = (Vec::new(), Vec::new(), Vec::new());
                let (mut rw16, mut rw32, mut rw64, mut rwlarge) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for pi in 0..n_pairs {
                    let f = fwd_res[pi];
                    let ql = seq_len[pair_q_act[pi] as usize];
                    let dl = seq_len[pair_t_act[pi] as usize];
                    let eval = ev.evalue(f.score as f64, ql as f64);
                    fwd_eval[pi] = eval;
                    if f.db_end == -1 || eval > p.evalue {
                        continue;
                    }
                    let qcov = compute_cov(0, f.q_end as u32, ql);
                    let tcov = compute_cov(0, f.db_end as u32, dl);
                    if !has_coverage(p.cov, p.cov_mode, qcov, tcov) {
                        continue;
                    }
                    rev_needed[pi] = true;
                    let rql = (f.q_end + 1) as usize;
                    let pr = SwPair {
                        q_idx: pair_q_act[pi],
                        t_idx: pair_t_act[pi],
                        q_end: f.q_end,
                        db_end: f.db_end,
                        terminate: f.score,
                        orig_idx: pi as u32,
                    };
                    if !is_word[pi] {
                        if rql <= 512 { rb16.push(pr); } else if rql <= 1024 { rb32.push(pr); } else { rblarge.push(pr); }
                    } else if rql <= 256 { rw16.push(pr); } else if rql <= 512 { rw32.push(pr); } else if rql <= 1024 { rw64.push(pr); } else { rwlarge.push(pr); }
                }
                let d_rev_out = g.alloc(n_pairs * std::mem::size_of::<SwEndOut>())?;
                launch_byte_tiers(
                    g, d_enc.ptr, d_cb.ptr, d_off.ptr, d_len.ptr, d_qbias.ptr, d_mat22.ptr, d_rev_out.ptr,
                    p.gap_open, p.gap_extend, 1, &seq_len, rb16, rb32, rblarge,
                )?;
                launch_word_tiers(
                    g, d_enc.ptr, d_cb.ptr, d_off.ptr, d_len.ptr, d_qbias.ptr, d_mat22.ptr, d_rev_out.ptr,
                    p.gap_open, p.gap_extend, 1, &seq_len, rw16, rw32, rw64, rwlarge,
                )?;
                g.download(&d_rev_out, &mut rev_res)?;
            } else {
                for pi in 0..n_pairs {
                    let ql = seq_len[pair_q_act[pi] as usize];
                    fwd_eval[pi] = ev.evalue(fwd_res[pi].score as f64, ql as f64);
                }
            }
            let t_rev = t0.elapsed().as_secs_f64();

            let cb_host: Vec<i8> = if sw_mode == 2 {
                let mut v = vec![0i8; q_res_bytes];
                if q_res_bytes > 0 {
                    g.download(&d_cb, &mut v)?;
                }
                v
            } else {
                Vec::new()
            };
            Ok((fwd_res, rev_res, fwd_eval, rev_needed, self_scores, cb_host, n_word, t_cb, t_fbyte, t_fword, t_rev))
        })();

        let long_res = cpu_handle.join().unwrap();
        (gpu_out, long_res)
    });
    let (fwd_res, rev_res, fwd_eval, rev_needed, self_scores, cb_host, n_word, t_cb, t_fbyte, t_fword, t_rev) = gpu_res?;
    for (qi, recs) in cpu_long_q.into_iter().zip(long_res) {
        out[qi] = recs;
    }

    let threads = effective_threads(p.threads);
    let out_ptr = SendPtr(out.as_mut_ptr());
    let aq_ref = &active_queries;
    let qpr_ref = &q_pair_ranges;
    let fwd_ref = &fwd_res;
    let rev_ref = &rev_res;
    let eval_ref = &fwd_eval;
    let rneed_ref = &rev_needed;
    let pqact_ref = &pair_q_act;
    let ptact_ref = &pair_t_act;
    let soff_ref = &seq_off;
    let enc_ref = &enc_packed;
    let cb_ref = &cb_host;
    let self_ref = &self_scores;
    let sub_ref = &sub_mat;
    let ev_ref = &ev;

    par_for(active_queries.len(), threads, 16, |_, ai| {
        let op = &out_ptr;
        let qi = aq_ref[ai];
        let hits = &pref[qi];
        let (p0, _p1) = qpr_ref[ai];
        let mut cur_pi = p0;
        let qlen = q.len[qi];
        let mut results: Vec<GpuFullRes> = Vec::with_capacity(hits.len().min(32));
        let (mut passed, mut rejected) = (0usize, 0usize);
        let mut bws = BandedWs::default();

        for h in hits {
            if !(passed < p.max_accept && rejected < p.max_rejected) {
                break;
            }
            let ti = h.target as usize;
            let tlen = t.len[ti];
            if !can_be_covered(p.cov, p.cov_mode, qlen as f32, tlen as f32) {
                rejected += 1;
                continue;
            }
            if qi == ti && allow_id {
                let qa = pqact_ref[p0] as usize;
                let sc1 = self_ref[qa] as i32 as u32;
                let bits = (ev_ref.bit_score(sc1 as f64) + 0.5) as i32;
                let eval_v = ev_ref.evalue(sc1 as f64, qlen as f64);
                results.push(GpuFullRes {
                    db_key: ti as u32,
                    score: bits,
                    raw: sc1,
                    seq_id: 1.0,
                    eval: eval_v,
                    q_start: if sw_mode == 0 { -1 } else { 0 },
                    q_end: qlen as i32 - 1,
                    q_len: qlen,
                    db_start: if sw_mode == 0 { -1 } else { 0 },
                    db_end: qlen as i32 - 1,
                    db_len: qlen,
                    bt: if add_backtrace { vec![b'M'; qlen as usize] } else { Vec::new() },
                });
                passed += 1;
                rejected = 0;
                continue;
            }

            let pi = cur_pi;
            cur_pi += 1;
            let f = fwd_ref[pi];
            let eval_v = eval_ref[pi];
            let mut q_start = -1i32;
            let mut db_start = -1i32;
            let mut qcov = 0.0f32;
            let mut dbcov = 0.0f32;
            let mut has_cigar = false;
            let mut identical = 0u32;
            let mut bt_len = 0u32;
            let mut bt = Vec::new();

            if f.db_end != -1 {
                if sw_mode == 0 {
                    // SCORE_ONLY
                } else if rneed_ref[pi] {
                    let rb = rev_ref[pi];
                    assert_eq!(
                        rb.score, f.score,
                        "GPU forward/backward SW score differ: {} {} (qlen {}, dlen {})",
                        f.score, rb.score, qlen, tlen
                    );
                    db_start = rb.db_end;
                    q_start = f.q_end - rb.q_end;
                    qcov = compute_cov(q_start as u32, f.q_end as u32, qlen);
                    dbcov = compute_cov(db_start as u32, f.db_end as u32, tlen);
                    if sw_mode == 2 && has_coverage(p.cov, p.cov_mode, qcov, dbcov) {
                        let dl = (f.db_end - db_start + 1) as usize;
                        let ql = (f.q_end - q_start + 1) as usize;
                        let band = (dl as i32 - ql as i32).abs() + 1;
                        let qa = pqact_ref[pi] as usize;
                        let ta = ptact_ref[pi] as usize;
                        let q0 = soff_ref[qa] as usize + q_start as usize;
                        let t0 = soff_ref[ta] as usize + db_start as usize;
                        if crate::align::sw::banded_sw_ws(
                            &mut bws,
                            &enc_ref[t0..t0 + dl],
                            &enc_ref[q0..q0 + ql],
                            &cb_ref[q0..q0 + ql],
                            sub_ref,
                            f.score,
                            p.gap_open,
                            p.gap_extend,
                            band,
                        ) {
                            has_cigar = true;
                            let mut tpos = t0;
                            let mut qpos = q0;
                            if add_backtrace {
                                bt.reserve(ql.max(dl));
                            }
                            for &(len, op) in crate::align::sw::banded_ws_runs(&bws) {
                                bt_len += len;
                                match op {
                                    b'M' => {
                                        for _ in 0..len {
                                            identical += (enc_ref[tpos] == enc_ref[qpos]) as u32;
                                            qpos += 1;
                                            tpos += 1;
                                        }
                                    }
                                    b'I' => qpos += len as usize,
                                    _ => tpos += len as usize,
                                }
                                if add_backtrace {
                                    bt.extend(std::iter::repeat_n(op, len as usize));
                                }
                            }
                        }
                    }
                } else {
                    qcov = compute_cov(0, f.q_end as u32, qlen);
                    dbcov = compute_cov(0, f.db_end as u32, tlen);
                }
            }

            let mut aln_len = compute_aln_length(q_start, f.q_end, db_start, f.db_end);
            let seq_id = match sw_mode {
                2 => {
                    if has_cigar {
                        aln_len = bt_len;
                    }
                    compute_seq_id(p.seq_id_mode, identical as i32, qlen as i32, tlen as i32, aln_len as i32)
                }
                1 => {
                    let qa_l = (f.q_end as u32).wrapping_sub(q_start as u32).max(1);
                    let da_l = (f.db_end as u32).wrapping_sub(db_start as u32).max(1);
                    estimate_seq_id(f.score as u16, qa_l, da_l)
                }
                _ => estimate_seq_id(f.score as u16, (f.q_end as u32).max(1), (f.db_end as u32).max(1)),
            };
            let bits = (ev_ref.bit_score(f.score as f64) + 0.5) as i32;
            let ok = eval_v <= p.evalue
                && seq_id >= p.min_seq_id
                && has_coverage(p.cov, p.cov_mode, qcov, dbcov)
                && (p.min_aln_len as i32) <= aln_len as i32;
            if ok {
                results.push(GpuFullRes {
                    db_key: ti as u32,
                    score: bits,
                    raw: f.score as u32,
                    seq_id,
                    eval: eval_v,
                    q_start,
                    q_end: f.q_end,
                    q_len: qlen,
                    db_start,
                    db_end: f.db_end,
                    db_len: tlen,
                    bt,
                });
                passed += 1;
                rejected = 0;
            } else {
                rejected += 1;
            }
        }
        if results.len() > 1 {
            results.sort_by(cmp_gpu_full_res);
        }
        let aln_hits: Vec<AlnHit> = results.into_iter().map(|r| to_aln_hit(r, add_backtrace)).collect();
        unsafe { *op.0.add(qi) = aln_hits };
    });

    let t_done = t0.elapsed().as_secs_f64();
    if prof {
        eprintln!(
            "  [prof gpu_align_all] q_act={n_q_act} t_act={n_t_act} pairs={n_pairs} word={n_word} | prep={:.3}s cb={:.3}s fbyte={:.3}s fword={:.3}s rev={:.3}s finish={:.3}s total={:.3}s",
            t_prep,
            t_cb - t_prep,
            t_fbyte - t_cb,
            t_fword - t_fbyte,
            t_rev - t_fword,
            t_done - t_rev,
            t_done
        );
    }
    Ok(out)
}
