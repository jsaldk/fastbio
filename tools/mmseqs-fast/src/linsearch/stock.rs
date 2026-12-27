//! Optional MMseqs2 18-8cc5c easy-linsearch prefilter.
//! Reproduce target representative selection and the query-wide exclusion
//! performed by rescorediagonal followed by negative filterdb.
use super::{extract_all_kmers, SmallKmerIndex};
use crate::cluster::cov::{can_be_covered, compute_seq_id, has_coverage, GaplessEvalue};
use crate::cluster::kmermatcher::{
    build_lut27, sequence_kmers_fast, spaced_pattern, ExtractScratch, KmerParams,
};
use crate::cluster::reduced::{Mat, ReducedAlphabet};
use crate::cluster::LINCLUST_ALPH_SIZE;
use crate::matrix::SubMatrix;
use crate::params::Params;
use crate::prefilter::PrefHit;
use crate::seqdb::SeqDb;
use crate::util::{effective_threads, par_map};
use std::cmp::Reverse;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

pub(crate) fn mode(p: &Params, options: &[String]) -> Result<Option<u8>, String> {
    match std::env::var("FASTBIO_LINSEARCH_STOCK") {
        Err(std::env::VarError::NotPresent) => return Ok(None),
        Ok(v) if v == "0" => return Ok(None),
        Ok(v) if v == "1" => (),
        _ => return Err("FASTBIO_LINSEARCH_STOCK must be 0 or 1".into()),
    }
    if p.result_direction != 1 || p.max_seqs != 0 {
        return Err(
            "FASTBIO_LINSEARCH_STOCK=1 requires --result-direction 1 and --max-seqs 0".into(),
        );
    }
    // Linsearch.cpp sets target coverage for the reverse ungapped step only
    // when the user has not supplied a mode. Explicit mode 0 is bidirectional.
    Ok(Some(if options.iter().any(|s| s == "--cov-mode") {
        p.cov_mode
    } else {
        1
    }))
}

// Upstream KmerPosition<short> sorts longest first, then ascending target
// key and position. Only the first occurrence of each seed enters the index.
type Center = (Reverse<i16>, u32, i16);
fn offer(map: &mut HashMap<u64, Center>, kmer: u64, x: Center) {
    let best = map.entry(kmer).or_insert(x);
    *best = (*best).min(x);
}

pub(super) fn prefilter(q: &SeqDb, t: &SeqDb, p: &Params, mode: u8) -> Vec<Vec<PrefHit>> {
    if q.n() == 0 || t.n() == 0 {
        return vec![Vec::new(); q.n()];
    }
    let threads = effective_threads(p.threads).min(t.n());
    let kp = KmerParams::resolve(p, LINCLUST_ALPH_SIZE, t.total_residues());
    let mut ratios = (p.mask || p.linsearch_target_mask).then(Mat::default);
    let red = ReducedAlphabet::build(kp.alph_size, ratios.as_mut());
    let mask = ratios.as_ref().map(|m| (m, p.mask_prob as f32));
    let lut = build_lut27(&red.aa2num, red.x_code);
    let pat = spaced_pattern(kp.kmer_size, kp.spaced);
    let base = (red.size - 1) as u64;
    let mul = base.wrapping_pow(kp.kmer_size.saturating_sub(1) as u32);
    let top = std::array::from_fn(|i| (i as u64).wrapping_mul(mul));
    // Keep an index of query seeds and stream T. This only stores centers
    // for seeds found in Q, even for large target databases.
    let index = SmallKmerIndex::build(extract_all_kmers(
        q,
        &red,
        &lut,
        &pat,
        !kp.spaced,
        base,
        &top,
        &kp,
        mask.filter(|_| p.mask),
        false,
        threads,
    ));
    let next = AtomicUsize::new(0);
    let partials = par_map(threads, threads, 1, |_, _| {
        let mut centers = HashMap::new();
        let mut scratch = ExtractScratch::new();
        loop {
            let start = next.fetch_add(256, Ordering::Relaxed);
            if start >= t.n() {
                break;
            }
            for id in start..(start + 256).min(t.n()) {
                let seq = t.raw_seq(id);
                sequence_kmers_fast(
                    seq,
                    &red,
                    &lut,
                    &pat,
                    !kp.spaced,
                    base,
                    &top,
                    &kp,
                    mask,
                    false,
                    &mut scratch,
                    |k, pos| {
                        if !index.lookup(k).is_empty() {
                            offer(
                                &mut centers,
                                k,
                                (Reverse(seq.len() as i16), id as u32, pos as i16),
                            );
                        }
                    },
                );
            }
        }
        centers
    });
    let mut centers = HashMap::new();
    for part in partials {
        for (k, x) in part {
            offer(&mut centers, k, x)
        }
    }
    let mut hits = vec![Vec::new(); q.n()];
    for (k, (_, tid, tpos)) in centers {
        for &(qid, qpos) in index.lookup(k) {
            hits[qid as usize].push((tid, tpos.wrapping_sub(qpos as i16)));
        }
    }
    let mat = SubMatrix::blosum62(2., 0.);
    let ev = GaplessEvalue::new(q.total_residues());
    let filter = ReverseFilter {
        q,
        t,
        p,
        mode,
        mat: &mat,
        ev: &ev,
    };
    par_map(q.n(), threads, 32, |_, qi| filter.select(qi, &hits[qi]))
}

struct ReverseFilter<'a> {
    q: &'a SeqDb,
    t: &'a SeqDb,
    p: &'a Params,
    mode: u8,
    mat: &'a SubMatrix,
    ev: &'a GaplessEvalue,
}

impl ReverseFilter<'_> {
    fn select(&self, qi: usize, raw: &[(u32, i16)]) -> Vec<PrefHit> {
        let mut grouped = raw.to_vec();
        grouped.sort_unstable();
        let mut result = Vec::new();
        for group in grouped.chunk_by(|x, y| x.0 == y.0) {
            // writeResult advances its counter even on a diagonal change.
            // For a sorted group this takes the last signed diagonal.
            let (tid, diag) = *group.last().unwrap();
            if self.excluded(qi, tid as usize, diag) {
                // filterdb reads column one globally. A passing reverse
                // ungapped hit excludes *every* target for this query.
                return Vec::new();
            }
            result.push(PrefHit {
                target: tid,
                score: group.len() as i32,
                diag: -(diag as i32),
            });
        }
        result
    }

    fn excluded(&self, qi: usize, ti: usize, diag: i16) -> bool {
        // Upstream's reverse query is the original target.
        let a = self.t.seq(ti);
        let b = self.q.seq(qi);
        let cov = self.p.cov.max(0.9);
        if !can_be_covered(cov, self.mode, a.len() as f32, b.len() as f32) {
            return false;
        }
        let (score, ai, bi, len) = best_run(a, b, diag, self.mat);
        if len == 0
            || len < self.p.min_aln_len
            || !has_coverage(
                cov,
                self.mode,
                len as f32 / a.len() as f32,
                len as f32 / b.len() as f32,
            )
            || self.ev.evalue(score as f64, a.len() as f64) > self.p.evalue
        {
            return false;
        }
        if self.p.min_seq_id == 0. {
            return true;
        }
        let ar = self.t.raw_seq(ti);
        let br = self.q.raw_seq(qi);
        let ids = (0..len)
            .filter(|&i| ar[ai + i].eq_ignore_ascii_case(&br[bi + i]))
            .count();
        compute_seq_id(
            self.p.seq_id_mode,
            ids as i32,
            a.len() as i32,
            b.len() as i32,
            len as i32,
        ) >= self.p.min_seq_id - f32::EPSILON
    }
}

#[cfg(feature = "asm-diag")]
extern "C" {
    fn mmsf_reverse_asm(
        a: *const u8,
        b: *const u8,
        overlap: usize,
        sub: *const [i16; 21],
        start_len: *mut usize,
    ) -> i32;
}

// Decode the low 16 bits of the diagonal as in DistanceCalculator. Reset on
// zero score, retain the first maximum, and include both endpoints in coverage.
fn best_run(a: &[u8], b: &[u8], diag: i16, mat: &SubMatrix) -> (i32, usize, usize, usize) {
    best_run_impl::<{ cfg!(feature = "asm-diag") }>(a, b, diag, mat)
}

fn best_run_impl<const USE_ASM: bool>(
    a: &[u8],
    b: &[u8],
    diag: i16,
    mat: &SubMatrix,
) -> (i32, usize, usize, usize) {
    let mut best = (0, 0, 0, 0);
    let low = diag as u16 as i64;
    let negative = (1..=1 + b.len() / 32768).map(|d| low - 65536 * d as i64);
    let positive = (0..=a.len() / 65536).map(|d| low + 65536 * d as i64);
    for d in negative.chain(positive) {
        let ai = d.max(0) as usize;
        let bi = (-d).max(0) as usize;
        if ai >= a.len() || bi >= b.len() {
            continue;
        }
        #[cfg(feature = "asm-diag")]
        if USE_ASM {
            let mut span = [0usize; 2];
            let overlap = (a.len() - ai).min(b.len() - bi);
            // SAFETY: both slices cover overlap. Assembly validates residue indices
            // against the 21 x 21 matrix and writes exactly two machine words.
            let score = unsafe {
                mmsf_reverse_asm(
                    a[ai..].as_ptr(),
                    b[bi..].as_ptr(),
                    overlap,
                    mat.sub.as_ptr(),
                    span.as_mut_ptr(),
                )
            };
            assert!(score >= 0, "residue outside substitution matrix");
            if score > best.0 {
                best = (score, ai + span[0], bi + span[0], span[1]);
            }
            continue;
        }
        let mut start = 0;
        let mut score = 0;
        for (i, (&x, &y)) in a[ai..].iter().zip(&b[bi..]).enumerate() {
            score += mat.sub[x as usize][y as usize] as i32;
            if score <= 0 {
                score = 0;
                start = i + 1
            } else if score > best.0 {
                best = (score, ai + start, bi + start, i + 1 - start)
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_passing_diagonal_removes_all_targets_for_query() {
        let mat = SubMatrix::blosum62(2., 0.);
        let mut q = SeqDb::empty();
        let mut t = SeqDb::empty();
        q.push_entry("query", &[b'W'; 100], &mat);
        t.push_entry("short", &[b'W'; 89], &mat);
        t.push_entry("boundary", &[b'W'; 90], &mat);
        let p = Params::easy_linsearch();
        let ev = GaplessEvalue::new(q.total_residues());
        let filter = ReverseFilter {
            q: &q,
            t: &t,
            p: &p,
            mode: 1,
            mat: &mat,
            ev: &ev,
        };
        assert_eq!(filter.select(0, &[(0, 0)]).len(), 1);
        assert!(filter.select(0, &[(0, 0), (1, 0)]).is_empty());
    }

    #[test]
    fn long_protein_resolves_signed_seed_offsets_in_both_directions() {
        let mat = SubMatrix::blosum62(2., 0.);
        let offset = 34100_i32;
        let short = [mat.aa2num[b'W' as usize]; 90];
        let mut long = vec![mat.aa2num[b'A' as usize]; offset as usize];
        long.extend_from_slice(&short);
        let (_, i, j, len) = best_run(&long, &short, offset as i16, &mat);
        assert_eq!((i, j, len), (offset as usize, 0, 90));
        let (_, i, j, len) = best_run(&short, &long, (-offset) as i16, &mat);
        assert_eq!((i, j, len), (0, offset as usize, 90));
    }

    #[cfg(feature = "asm-diag")]
    #[test]
    fn asm_reverse_tracks_first_peak_and_all_wrapped_diagonals() {
        let mut mat = SubMatrix::blosum62(2., 0.);
        let a: Vec<u8> = (0usize..131128).map(|i| ((i * 13 + i / 7) % 21) as u8).collect();
        let b: Vec<u8> = (0usize..131131).map(|i| ((i * 3 + i / 5) % 21) as u8).collect();
        for (na, nb) in [(0, 9), (1, 1), (64, 9), (65535, 32768), (131128, 131131)] {
            for d in [i16::MIN, -257, -1, 0, 1, 257, i16::MAX] {
                assert_eq!(
                    best_run(&a[..na], &b[..nb], d, &mat),
                    best_run_impl::<false>(&a[..na], &b[..nb], d, &mat),
                    "a={na} b={nb} diagonal={d}"
                );
            }
        }
        mat.sub[0][0] = 4;
        mat.sub[0][1] = -4;
        assert_eq!(best_run(&[0; 3], &[0, 1, 0], 0, &mat), (4, 0, 0, 1));
        assert_eq!(best_run(&[0; 4], &[0, 1, 0, 0], 0, &mat), (8, 2, 2, 2));
    }

    #[test]
    fn representative_uses_upstream_short_then_id_then_position() {
        // Both kmerindexdb and kmersearch always sort KmerPosition<short>.
        let mut centers = HashMap::new();
        for (len, id, pos) in [
            (34100, 0, 9),
            (900, 1, 1),
            (1024, 3, 7),
            (1024, 2, 11),
            (1024, 2, 5),
        ] {
            offer(&mut centers, 99, (Reverse(len as i16), id, pos));
        }
        assert_eq!(centers[&99], (Reverse(1024), 2, 5));
    }
}
