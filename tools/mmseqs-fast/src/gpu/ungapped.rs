//! Host side of the GPU ungapped prefilter (kernels in cuda/ungapped.cu).
//!
//! The target DB is uploaded once per call: residues sorted by length (desc), packed four per
//! word, tails padded with code 21 (a row of -1024 scores, so padding never scores). Queries
//! are grouped by their tile width K and scored in batches (one block row per query); queries
//! longer than one tile (> 1024 residues) run alone, tile by tile. A selection kernel then
//! applies upstream's filter and picks the top `max_seqs` per query; the host only sorts them.

use super::Gpu;
use crate::params::Params;
use crate::prefilter::PrefHit;
use crate::seqdb::SeqDb;
use crate::ungapped::{cmp_hits, prefilter_matrix, target_codes, UngappedProfile};
use std::sync::atomic::{AtomicU64, Ordering};

const KS: [u32; 6] = [2, 4, 6, 8, 12, 16];
const WARPS: u32 = 8;
const PAD_CODE: u8 = 21;

static LAST_KERNEL_NS: AtomicU64 = AtomicU64::new(0);

/// Seconds spent in the scoring kernels by the last GPU ungapped prefilter call.
pub fn last_kernel_seconds() -> f64 {
    LAST_KERNEL_NS.load(Ordering::Relaxed) as f64 * 1e-9
}

#[repr(C)]
struct UngappedArgs {
    tres: u64,
    toff: u64,
    tlen: u64,
    tkey: u64,
    nt: u32,
    qprof: u64,
    qprof_off: u64,
    qlen: u64,
    qcap: u64,
    tile_start: u32,
    first_tile: u32,
    last_tile: u32,
    bnd: u64,
    scores: u64,
    score_stride: u64,
}

#[repr(C)]
struct SelectArgs {
    scores: u64,
    score_stride: u64,
    nkeys: u32,
    tlen_by_key: u64,
    qlen: u64,
    qkey: u64,
    same_db: u32,
    min_score: i32,
    cov_thr: f32,
    cov_mode: i32,
    max_seqs: u32,
    out_key: u64,
    out_score: u64,
    out_count: u64,
}

/// Tile width K (64*K query positions per tile) and tile count for a query length, minimizing
/// per-column work (2 instructions per register pair plus ~10 of per-column overhead).
pub fn choose_k(qlen: usize) -> (u32, u32) {
    if qlen > 64 * 16 {
        return (16, qlen.div_ceil(64 * 16) as u32);
    }
    let mut best = (KS[0], 1u32, u64::MAX);
    for &k in &KS {
        let tiles = qlen.div_ceil(64 * k as usize).max(1) as u32;
        let cost = tiles as u64 * (2 * k as u64 + 10);
        if cost < best.2 {
            best = (k, tiles, cost);
        }
    }
    (best.0, best.1)
}

pub(super) fn run(g: &Gpu, q: &SeqDb, t: &SeqDb, p: &Params, same_db: bool) -> Result<Vec<Vec<PrefHit>>, String> {
    let nq = q.n();
    let nt = t.n();
    let mut out: Vec<Vec<PrefHit>> = vec![Vec::new(); nq];
    LAST_KERNEL_NS.store(0, Ordering::Relaxed);
    if nq == 0 || nt == 0 {
        return Ok(out);
    }
    let m = prefilter_matrix();
    let tcodes = target_codes(t);
    let threads = crate::util::effective_threads(p.threads);

    // ---- target DB, sorted by length desc then key
    let mut order: Vec<u32> = (0..nt as u32).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(t.len[i as usize]), i));
    let mut toff = Vec::with_capacity(nt);
    let mut tlenp = Vec::with_capacity(nt);
    let mut words: Vec<u32> = Vec::new();
    for &i in &order {
        let i = i as usize;
        let l = t.len[i] as usize;
        let lp = l.div_ceil(4) * 4;
        assert!(words.len() <= u32::MAX as usize, "target database too large for 32-bit word offsets");
        toff.push(words.len() as u32);
        tlenp.push(lp as u32);
        let s = &tcodes[t.off[i]..t.off[i] + l];
        for c in 0..lp / 4 {
            let mut w = 0u32;
            for b in 0..4 {
                let r = s.get(c * 4 + b).copied().unwrap_or(PAD_CODE);
                w |= (r as u32) << (8 * b);
            }
            words.push(w);
        }
    }
    words.push(0); // never empty
    let d_tres = g.upload(&words)?;
    let d_toff = g.upload(&toff)?;
    let d_tlen = g.upload(&tlenp)?;
    let d_tkey = g.upload(&order)?;
    let d_tlen_key = g.upload(&t.len)?;
    let total_res = words.len() * 4;
    drop(words);

    let f_sel = g.function("mmsf_select_topk")?;
    let mut f_k = Vec::new();
    for k in KS {
        f_k.push((k, g.function(&format!("mmsf_ungapped_k{k}"))?));
    }

    // ---- batching
    let kseq = p.max_seqs.min(nt) as u32;
    let free = g.mem_free()?;
    let per_query = nt + kseq as usize * 5 + 64;
    let budget = (free / 3).min(4usize << 30);
    let bmax = (budget / per_query).clamp(1, 65535);
    let mut d_bnd = None;

    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); KS.len()];
    let mut long: Vec<usize> = Vec::new();
    for qi in 0..nq {
        let (k, tiles) = choose_k(q.len[qi] as usize);
        if tiles > 1 {
            long.push(qi);
        } else {
            groups[KS.iter().position(|&x| x == k).unwrap()].push(qi);
        }
    }
    let mut batches: Vec<(u32, u32, Vec<usize>)> = Vec::new();
    for (gi, list) in groups.into_iter().enumerate() {
        for chunk in list.chunks(bmax) {
            batches.push((KS[gi], 1, chunk.to_vec()));
        }
    }
    for qi in long {
        let (k, tiles) = choose_k(q.len[qi] as usize);
        batches.push((k, tiles, vec![qi]));
    }

    // bmax limits batch formation. Only allocate rows that a launch will use.
    let rows = batches.iter().map(|(_, _, qs)| qs.len()).max().unwrap_or(1);
    debug_assert!(rows <= bmax);
    let d_scores = g.alloc(rows * nt)?;
    let d_okey = g.alloc(rows * kseq.max(1) as usize * 4)?;
    let d_oscore = g.alloc(rows * kseq.max(1) as usize)?;
    let d_ocount = g.alloc(rows * 4)?;

    let mut kernel_ns = 0u64;
    let sms = g.info.sms.max(1) as usize;
    for (k, tiles, qs) in batches {
        let b = qs.len();
        let profs: Vec<(Vec<u8>, u8)> = crate::util::par_map(b, threads, 4, |_, i| {
            let seq = q.seq(qs[i]);
            let pr = UngappedProfile::new(seq, &m, p.comp_bias_corr, p.comp_bias_corr_scale);
            (unbias(pr.lin, pr.bias), pr.cap)
        });
        let bytes: usize = profs.iter().map(|(s, _)| s.len()).sum();
        let mut qprof = Vec::with_capacity(bytes + 1);
        let mut qoff: Vec<u64> = Vec::with_capacity(b);
        let mut qcap: Vec<u8> = Vec::with_capacity(b);
        for (s, cap) in &profs {
            qoff.push(qprof.len() as u64);
            qprof.extend_from_slice(s);
            qcap.push(*cap);
        }
        qprof.push(0);
        let qlen: Vec<u32> = qs.iter().map(|&i| q.len[i]).collect();
        let qkey: Vec<u32> = qs.iter().map(|&i| i as u32).collect();
        let d_qprof = g.upload(&qprof)?;
        let d_qoff = g.upload(&qoff)?;
        let d_qlen = g.upload(&qlen)?;
        let d_qcap = g.upload(&qcap)?;
        let d_qkey = g.upload(&qkey)?;
        if tiles > 1 && d_bnd.is_none() {
            d_bnd = Some(g.alloc(total_res * 2)?);
        }
        let f = f_k.iter().find(|(kk, _)| *kk == k).unwrap().1;
        let gx = sms.saturating_mul(16).div_ceil(b).clamp(1, nt.div_ceil(WARPS as usize)) as u32;
        let t0 = std::time::Instant::now();
        for tile in 0..tiles {
            let args = UngappedArgs {
                tres: d_tres.ptr,
                toff: d_toff.ptr,
                tlen: d_tlen.ptr,
                tkey: d_tkey.ptr,
                nt: nt as u32,
                qprof: d_qprof.ptr,
                qprof_off: d_qoff.ptr,
                qlen: d_qlen.ptr,
                qcap: d_qcap.ptr,
                tile_start: tile * 64 * k,
                first_tile: (tile == 0) as u32,
                last_tile: (tile + 1 == tiles) as u32,
                bnd: if tiles > 1 { d_bnd.as_ref().unwrap().ptr } else { 0 },
                scores: d_scores.ptr,
                score_stride: nt as u64,
            };
            g.launch(f, (gx, b as u32), WARPS * 32, &args, &format!("mmsf_ungapped_k{k}"))?;
        }
        g.sync("ungapped kernel")?;
        kernel_ns += t0.elapsed().as_nanos() as u64;
        let sargs = SelectArgs {
            scores: d_scores.ptr,
            score_stride: nt as u64,
            nkeys: nt as u32,
            tlen_by_key: d_tlen_key.ptr,
            qlen: d_qlen.ptr,
            qkey: d_qkey.ptr,
            same_db: same_db as u32,
            min_score: p.min_ungapped_score,
            cov_thr: p.cov,
            cov_mode: p.cov_mode as i32,
            max_seqs: kseq,
            out_key: d_okey.ptr,
            out_score: d_oscore.ptr,
            out_count: d_ocount.ptr,
        };
        g.launch(f_sel, (b as u32, 1), 1024, &sargs, "mmsf_select_topk")?;
        g.sync("select kernel")?;
        let mut cnt = vec![0u32; b];
        let mut keys = vec![0u32; b * kseq as usize];
        let mut scs = vec![0u8; b * kseq as usize];
        g.download(&d_ocount, &mut cnt)?;
        g.download(&d_okey, &mut keys)?;
        g.download(&d_oscore, &mut scs)?;
        for (i, &qi) in qs.iter().enumerate() {
            let c = cnt[i] as usize;
            assert!(c <= kseq as usize, "selection kernel returned {c} > {kseq} hits");
            let base = i * kseq as usize;
            let mut v: Vec<PrefHit> =
                (0..c).map(|j| PrefHit { target: keys[base + j], score: scs[base + j] as i32, diag: 0 }).collect();
            v.sort_unstable_by(cmp_hits);
            out[qi] = v;
        }
    }
    LAST_KERNEL_NS.store(kernel_ns, Ordering::Relaxed);
    Ok(out)
}

// CUDA consumes signed byte scores. Subtract modulo 256 to preserve their
// two's-complement representation while reusing the original profile allocation.
fn unbias(mut scores: Vec<u8>, bias: u8) -> Vec<u8> {
    for v in &mut scores {
        *v = v.wrapping_sub(bias);
    }
    scores
}

#[cfg(test)]
mod tests {
    #[test]
    fn device_profile_bytes_match_signed_conversion() {
        for bias in 0..=u8::MAX {
            let scores: Vec<u8> = (0..=u8::MAX).collect();
            let original = scores.as_ptr();
            let actual = super::unbias(scores, bias);
            assert_eq!(original, actual.as_ptr());
            for (v, &byte) in actual.iter().enumerate() {
                assert_eq!(byte as i8, (v as i32 - bias as i32) as i8);
            }
        }
    }
}
