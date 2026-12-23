//! Port of MMseqs2 `rescorediagonal` (modes 0 = Hamming, 1 = substitution score) for amino acids.
//! Mode 0 uses AVX-512/AVX2 SIMD equality counts (`csrc/rescore_*.c`); mode 1 uses the compact
//! 21x21 BLOSUM62 table on `db.enc`.

use super::cov::{can_be_covered, compute_seq_id, has_coverage, GaplessEvalue};
use crate::matrix::{SubMatrix, ALPH};
use crate::prefilter::PrefHit;
use crate::seqdb::SeqDb;
use crate::util::par_map;
use std::sync::OnceLock;

const LIB_BIDIR: &str = include_str!("CovSeqidQscPercMinDiag.lib");
const LIB_TARGET: &str = include_str!("CovSeqidQscPercMinDiagTargetCov.lib");

extern "C" {
    fn mmsf_hamming_eq_avx2(a: *const u8, b: *const u8, len: usize) -> u32;
    fn mmsf_hamming_eq_avx512(a: *const u8, b: *const u8, len: usize) -> u32;
}

#[derive(Clone, Copy)]
enum RescoreIsa {
    Scalar,
    Avx2,
    Avx512,
}

fn rescore_isa() -> RescoreIsa {
    static ISA: OnceLock<RescoreIsa> = OnceLock::new();
    *ISA.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
                return RescoreIsa::Avx512;
            }
            if is_x86_feature_detected!("avx2") {
                return RescoreIsa::Avx2;
            }
        }
        RescoreIsa::Scalar
    })
}

#[inline]
fn hamming_eq(a: &[u8], b: &[u8], len: usize, isa: RescoreIsa) -> u32 {
    match isa {
        RescoreIsa::Avx512 => unsafe { mmsf_hamming_eq_avx512(a.as_ptr(), b.as_ptr(), len) },
        RescoreIsa::Avx2 => unsafe { mmsf_hamming_eq_avx2(a.as_ptr(), b.as_ptr(), len) },
        RescoreIsa::Scalar => a[..len].iter().zip(&b[..len]).filter(|(x, y)| x == y).count() as u32,
    }
}

pub struct RescoreParams {
    /// 0 = Hamming (score = 100 * seq. id.), 1 = ungapped substitution score (bits)
    pub mode: u8,
    pub filter_hits: bool,
    pub evalue: f64,
    pub cov: f32,
    pub cov_mode: u8,
    pub min_seq_id: f32,
    pub seq_id_mode: u8,
    pub min_aln_len: i32,
}

/// `parsePrecisionLib`: score-per-column threshold for (seq. id., coverage) at precision 0.99.
pub fn score_per_col_threshold(cov_mode: u8, seq_id: f64, cov: f64) -> f32 {
    let lib = if cov_mode == 0 { LIB_BIDIR } else { LIB_TARGET };
    let int_sid = ((seq_id + 0.0001) * 100.0) as i32;
    let target_sid = ((int_sid - int_sid % 5) as f32 / 100.0) as f64;
    let target_cov = ((((cov + 0.0001) * 10.0) as i32) as f32 / 10.0) as f64;
    for line in lib.lines() {
        let v: Vec<&str> = line.split(' ').filter(|s| !s.is_empty()).collect();
        let c: f32 = v[0].parse::<f64>().unwrap() as f32;
        let s: f32 = v[1].parse::<f64>().unwrap() as f32;
        let spc: f32 = v[2].parse::<f64>().unwrap() as f32;
        let prec: f32 = v[3].parse::<f64>().unwrap() as f32;
        let same = |a: f32, b: f32| (a - b).abs() < f32::EPSILON;
        if same(c, target_cov as f32) && same(s, target_sid as f32) && prec as f64 >= 0.99 {
            return spc;
        }
    }
    0.0
}

#[derive(Clone, Copy)]
struct Local {
    score: u32,
    diag_len: u32,
    diagonal: i32,
}

#[inline]
fn by_diagonal_hamming(q: &[u8], t: &[u8], diagonal: i32, isa: RescoreIsa) -> Local {
    let dist = diagonal.unsigned_abs();
    let (ql, tl) = (q.len() as u32, t.len() as u32);
    let mut res = Local { score: 0, diag_len: 0, diagonal };
    let (a, b, len) = if diagonal >= 0 && dist < ql {
        let len = tl.min(ql - dist);
        (&q[dist as usize..], t, len)
    } else if diagonal < 0 && dist < tl {
        let len = (tl - dist).min(ql);
        (q, &t[dist as usize..], len)
    } else {
        return res;
    };
    res.diag_len = len;
    res.score = hamming_eq(a, b, len as usize, isa);
    res
}

#[inline]
fn by_diagonal_blosum(q: &[u8], t: &[u8], diagonal: i32, mat: &[i8; ALPH * ALPH]) -> Local {
    let dist = diagonal.unsigned_abs();
    let (ql, tl) = (q.len() as u32, t.len() as u32);
    let mut res = Local { score: 0, diag_len: 0, diagonal };
    let (a, b, len) = if diagonal >= 0 && dist < ql {
        let len = tl.min(ql - dist);
        (&q[dist as usize..], t, len)
    } else if diagonal < 0 && dist < tl {
        let len = (tl - dist).min(ql);
        (q, &t[dist as usize..], len)
    } else {
        return res;
    };
    res.diag_len = len;
    let len = len as usize;
    let (mut max, mut score) = (0i32, 0i32);
    for p in 0..len {
        let s = unsafe { *mat.get_unchecked(*a.get_unchecked(p) as usize * ALPH + *b.get_unchecked(p) as usize) } as i32;
        score += s;
        if score < 0 {
            score = 0;
        } else if score > max {
            max = score;
        }
    }
    res.score = max as u32;
    res
}

/// `computeUngappedAlignment`: try every 65536-periodic diagonal consistent with the u16 value.
#[inline]
fn ungapped_hamming(q: &[u8], t: &[u8], diag_u16: u16, isa: RescoreIsa) -> Local {
    let (ql, tl) = (q.len() as u32, t.len() as u32);
    if ql < 32768 && tl < 32768 {
        // Fast path: only d=1 (negative, if diag_u16 >= 32768) and d=0 (positive, if diag_u16 < 32768) can overlap.
        let mut max = Local { score: 0, diag_len: 0, diagonal: 0 };
        let neg = diag_u16 as i32 - 65536;
        if neg.unsigned_abs() < tl {
            let r = by_diagonal_hamming(q, t, neg, isa);
            if r.score > max.score {
                max = r;
            }
        }
        let pos = diag_u16 as i32;
        if (pos as u32) < ql {
            let r = by_diagonal_hamming(q, t, pos, isa);
            if r.score > max.score {
                max = r;
            }
        }
        return max;
    }
    let mut max = Local { score: 0, diag_len: 0, diagonal: 0 };
    let mut d = 1u32;
    while d <= 1 + tl / 32768 {
        let real = (d as i64 * -65536 + diag_u16 as i64) as i32;
        let r = by_diagonal_hamming(q, t, real, isa);
        if r.score > max.score {
            max = r;
        }
        d += 1;
    }
    let mut d = 0u32;
    while d <= ql / 65536 {
        let real = (d as i64 * 65536 + diag_u16 as i64) as i32;
        let r = by_diagonal_hamming(q, t, real, isa);
        if r.score > max.score {
            max = r;
        }
        d += 1;
    }
    max
}

#[inline]
fn ungapped_blosum(q: &[u8], t: &[u8], diag_u16: u16, mat: &[i8; ALPH * ALPH]) -> Local {
    let (ql, tl) = (q.len() as u32, t.len() as u32);
    if ql < 32768 && tl < 32768 {
        let mut max = Local { score: 0, diag_len: 0, diagonal: 0 };
        let neg = diag_u16 as i32 - 65536;
        if neg.unsigned_abs() < tl {
            let r = by_diagonal_blosum(q, t, neg, mat);
            if r.score > max.score {
                max = r;
            }
        }
        let pos = diag_u16 as i32;
        if (pos as u32) < ql {
            let r = by_diagonal_blosum(q, t, pos, mat);
            if r.score > max.score {
                max = r;
            }
        }
        return max;
    }
    let mut max = Local { score: 0, diag_len: 0, diagonal: 0 };
    let mut d = 1u32;
    while d <= 1 + tl / 32768 {
        let real = (d as i64 * -65536 + diag_u16 as i64) as i32;
        let r = by_diagonal_blosum(q, t, real, mat);
        if r.score > max.score {
            max = r;
        }
        d += 1;
    }
    let mut d = 0u32;
    while d <= ql / 65536 {
        let real = (d as i64 * 65536 + diag_u16 as i64) as i32;
        let r = by_diagonal_blosum(q, t, real, mat);
        if r.score > max.score {
            max = r;
        }
        d += 1;
    }
    max
}

/// Rescore every list. `res[i]` belongs to query key `qkeys[i]`; hit targets are keys of `db`.
/// `db_res` is the residue count of the target DB (for E-values).
pub fn rescore(
    db: &SeqDb,
    qkeys: &[u32],
    res: &[Vec<PrefHit>],
    rp: &RescoreParams,
    db_res: usize,
    threads: usize,
) -> Vec<Vec<PrefHit>> {
    assert!(rp.mode <= 1, "rescorediagonal: only --rescore-mode 0/1 are ported");
    let mut rp_mode = rp.mode;
    let mut thr = 0f32;
    if rp.filter_hits {
        if rp_mode == 0 {
            rp_mode = 1;
        }
        thr = score_per_col_threshold(rp.cov_mode, rp.min_seq_id as f64, rp.cov as f64);
    }
    let sub = SubMatrix::blosum62(2.0, 0.0);
    let mut mat = [0i8; ALPH * ALPH];
    for a in 0..ALPH {
        for b in 0..ALPH {
            mat[a * ALPH + b] = sub.sub[a][b] as i8;
        }
    }
    let isa = rescore_isa();
    let ev = GaplessEvalue::new(db_res);
    par_map(res.len(), threads, 256, |_, i| {
        let qk = qkeys[i] as usize;
        let qraw = db.raw_seq(qk);
        let qenc = db.seq(qk);
        let qlen = qraw.len() as i32;
        let hits = &res[i];
        let mut out = Vec::with_capacity(hits.len().min(8));
        for h in hits {
            let tk = h.target as usize;
            let is_identity = qk == tk;
            let tlen = db.len[tk] as i32;
            if !can_be_covered(rp.cov, rp.cov_mode, qlen as f32, tlen as f32) {
                continue;
            }
            if is_identity && rp_mode == 0 && h.diag == 0 {
                // Exact self-identity at diagonal 0: dist = qlen, dlen = qlen, seq_id = 1.0 -> score = 100.
                out.push(PrefHit { target: h.target, score: 100, diag: 0 });
                continue;
            }
            let a = if rp_mode == 0 {
                ungapped_hamming(qraw, db.raw_seq(tk), h.diag as u16, isa)
            } else {
                ungapped_blosum(qenc, db.seq(tk), h.diag as u16, &mat)
            };
            let dist = a.score as i32;
            let dlen = a.diag_len as i32;
            let mut seq_id = 0f64;
            let mut evalue = 0f64;
            let mut bits = 0i32;
            let mut aln_len = 0i32;
            let tcov = dlen as f32 / tlen as f32;
            let qcov = dlen as f32 / qlen as f32;
            if rp_mode == 0 {
                seq_id = compute_seq_id(rp.seq_id_mode, dist, qlen, tlen, dlen) as f64;
                aln_len = dlen;
            } else {
                evalue = ev.evalue(dist as f64, qlen as f64);
                bits = (ev.bit_score(dist as f64) + 0.5) as i32;
            }
            let score_per_col = dist as f32 / dlen as f32;
            let cov_ok = has_coverage(rp.cov, rp.cov_mode, qcov, tcov);
            let sid_ok = seq_id >= (rp.min_seq_id - f32::EPSILON) as f64;
            let ev_ok = evalue <= rp.evalue;
            let len_ok = aln_len >= rp.min_aln_len;
            let filter = rp.filter_hits && score_per_col >= thr;
            if is_identity || filter || (len_ok && cov_ok && sid_ok && ev_ok) {
                let score = if rp_mode == 1 { bits } else { (100.0 * seq_id) as i32 };
                out.push(PrefHit { target: h.target, score, diag: a.diagonal as i16 as i32 });
            }
        }
        out
    })
}
