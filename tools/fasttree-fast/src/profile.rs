//! Profiles and profile distances, constraint penalties.
//! (FastTree.c 3906-4570, 7001-7030)
//! OWNER: agent C
use crate::opts::{counters, opts};
use crate::types::*;
use crate::vecops::*;
use std::sync::Arc;

const NOCODE_U32: u32 = NOCODE as u32;

/// GET_FREQ(P,I,IVECTOR): the next stored vector of `p` at position `i` (advancing `*iv`),
/// or None if no vector is stored there.
#[inline(always)]
fn get_freq<'a>(p: &'a Profile, i: usize, iv: &mut usize, n_codes: usize) -> Option<&'a [f64]> {
    if p.weights[i] > 0.0 && p.codes[i] == NOCODE {
        let start = n_codes * *iv;
        *iv += 1;
        Some(&p.vectors[start..start + n_codes])
    } else {
        None
    }
}

/// GET_FREQ for the output profile: returns the vector offset instead of a borrow.
#[inline(always)]
fn get_freq_off(weights: &[f64], codes: &[u8], i: usize, iv: &mut usize, n_codes: usize) -> Option<usize> {
    if weights[i] > 0.0 && codes[i] == NOCODE {
        let start = n_codes * *iv;
        *iv += 1;
        Some(start)
    } else {
        None
    }
}

pub fn seq_to_profile(_nj: &Nj, seq: &[u8], n_pos: i32, constraint_seq: Option<&[u8]>, n_constraints: i32,
                      i_node: i32, counts: &mut [u64; 256]) -> ProfileRef {
    let o = opts();
    let n_codes = o.n_codes;
    let mut char_to_code = [n_codes as u8; 256];
    for (i, &c) in o.codes_string.iter().enumerate() {
        char_to_code[c as usize] = i as u8;
        char_to_code[c.to_ascii_lowercase() as usize] = i as u8;
    }
    char_to_code[b'-' as usize] = NOCODE;

    assert!(seq.len() == n_pos as usize);
    let mut profile = new_profile(n_pos, n_constraints);

    for i in 0..n_pos as usize {
        let character = seq[i] as usize;
        counts[character] += 1;
        let c = char_to_code[character];
        if o.verbose > 10 && i < 2 {
            eprintln!("pos {} char {} code {}", i, seq[i] as char, c);
        }
        /* treat unknowns as gaps */
        if c as usize == n_codes || c == NOCODE {
            profile.codes[i] = NOCODE;
            profile.weights[i] = 0.0;
        } else {
            profile.codes[i] = c;
            profile.weights[i] = 1.0;
            profile.active_mask[i >> 6] |= 1u64 << (i & 63);
        }
    }
    if n_constraints > 0 {
        for i in 0..n_constraints as usize {
            profile.n_on[i] = 0;
            profile.n_off[i] = 0;
        }
        let mut b_warn = false;
        if let Some(cs) = constraint_seq {
            assert!(cs.len() == n_constraints as usize);
            for i in 0..n_constraints as usize {
                if cs[i] == b'1' {
                    profile.n_on[i] = 1;
                } else if cs[i] == b'0' {
                    profile.n_off[i] = 1;
                } else if cs[i] != b'-' {
                    if !b_warn {
                        eprint!("Constraint characters in unique sequence {} replaced with gap:", i_node + 1);
                        b_warn = true;
                    }
                    eprint!(" {}{}", cs[i] as char, i + 1);
                    /* C also overwrites constraintSeq[i] with '-' here; NJ->constraintSeqs is never
                       read again upstream, so the in-place edit has no observable effect. */
                }
            }
            if b_warn {
                eprintln!();
            }
        }
    }
    Arc::new(profile)
}

pub fn seq_dist(codes1: &[u8], codes2: &[u8], n_pos: i32, dmat: Option<&DistanceMatrix>, hit: &mut BestHit) {
    let mut top: f64 = 0.0; /* summed over positions */
    let mut n_use: i32 = 0;
    let n = n_pos as usize;
    let (codes1, codes2) = (&codes1[..n], &codes2[..n]);
    if crate::accel::fast_paths() && n >= 32 {
        let matrix = dmat.map_or(std::ptr::null(), |d| d.distances.as_ptr().cast::<f64>());
        // SAFETY: slices have n bytes. Matrix is absent or exactly 20x20
        // contiguous doubles. The kernel checks indices and writes one sum.
        const _: () = assert!(MAXCODES == 20 && NOCODE == 127);
        let used = unsafe {
            crate::kernels::ft_seq_mask(codes1.as_ptr(), codes2.as_ptr(), n_pos, matrix, &mut top)
        };
        if used >= 0 {
            hit.weight = used as f64;
            hit.dist = if used > 0 { top / used as f64 } else { 1.0 };
            counters::inc(&counters::SEQ_OPS);
            return;
        }
    }
    match dmat {
        None => {
            /* integer counts: branch-free, vectorised */
            let mut n_diff: u32 = 0;
            let mut used: u32 = 0;
            for (a, b) in codes1.chunks(256).zip(codes2.chunks(256)) {
                let (mut u8s, mut d8s) = (0u32, 0u32);
                for k in 0..a.len() {
                    let u = (a[k] != NOCODE) & (b[k] != NOCODE);
                    u8s += u as u32;
                    d8s += (u & (a[k] != b[k])) as u32;
                }
                used += u8s;
                n_diff += d8s;
            }
            n_use = used as i32;
            top = n_diff as f64;
        }
        Some(dmat) => {
            for i in 0..n {
                if codes1[i] != NOCODE && codes2[i] != NOCODE {
                    n_use += 1;
                    top += dmat.distances[codes1[i] as usize][codes2[i] as usize];
                }
            }
        }
    }
    hit.weight = n_use as f64;
    hit.dist = if n_use > 0 { top / n_use as f64 } else { 1.0 };
    counters::inc(&counters::SEQ_OPS);
}

/// Leaf-vs-leaf distance using precomputed 64-bit active masks on validated leaf profiles.
pub fn seq_dist_profiles(p1: &Profile, p2: &Profile, n_pos: i32, dmat: Option<&DistanceMatrix>, hit: &mut BestHit) {
    let n = n_pos as usize;
    let nw = Profile::mask_words(n);
    if crate::accel::fast_paths() && p1.active_mask.len() == nw && p2.active_mask.len() == nw {
        let matrix = dmat.map_or(std::ptr::null(), |d| d.distances.as_ptr().cast::<f64>());
        let mut top = 0.0f64;
        const _: () = assert!(MAXCODES == 20 && NOCODE == 127);
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        let used = unsafe {
            crate::kernels::ft_seq_dist_masked(
                p1.codes.as_ptr(),
                p2.codes.as_ptr(),
                p1.active_mask.as_ptr(),
                p2.active_mask.as_ptr(),
                n_pos,
                matrix,
                &mut top,
            )
        };
        hit.weight = used as f64;
        hit.dist = if used > 0 { top / used as f64 } else { 1.0 };
        counters::inc(&counters::SEQ_OPS);
        return;
    }
    seq_dist(&p1.codes, &p2.codes, n_pos, dmat, hit);
}

pub fn corrected_pair_distances(profiles: &[&Profile], dmat: Option<&DistanceMatrix>, n_pos: i32, distances: &mut [f64]) {
    let n_profiles = profiles.len();
    assert!(n_profiles > 1 && n_profiles <= 4);
    let o = opts();
    let mut hit = [BestHit::default(); 6];
    let mut pairs = [(0usize, 0usize); 6];
    let mut i_hit = 0;
    for i in 0..n_profiles {
        for j in i + 1..n_profiles {
            pairs[i_hit] = (i, j);
            i_hit += 1;
        }
    }
    if crate::accel::fast_paths() && crate::pool::avail_threads() > 1 && n_pos >= 128 {
        /* independent distances: one task each (results land in disjoint slots) */
        let hp = crate::pool::SyncMut::new(hit.as_mut_ptr());
        crate::pool::par_chunks(i_hit, &|k| {
            let (i, j) = pairs[k];
            let mut h = BestHit::default();
            profile_dist(profiles[i], profiles[j], n_pos, dmat, &mut h);
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            unsafe { *hp.at(k) = h };
        });
    } else {
        for k in 0..i_hit {
            let (i, j) = pairs[k];
            profile_dist(profiles[i], profiles[j], n_pos, dmat, &mut hit[k]);
        }
    }
    for k in 0..i_hit {
        distances[k] = hit[k].dist;
    }
    let n_hits = (n_profiles * (n_profiles - 1)) / 2;
    if o.pseudo_weight > 0.0 {
        /* Estimate the prior distance */
        let mut d_top = 0.0;
        let mut d_bottom = 0.0;
        for h in &hit[..n_hits] {
            d_top += h.dist * h.weight;
            d_bottom += h.weight;
        }
        let prior = if d_bottom > 0.01 { d_top / d_bottom } else { 3.0 };
        for i_hit in 0..n_hits {
            distances[i_hit] = (distances[i_hit] * hit[i_hit].weight + prior * o.pseudo_weight)
                / (hit[i_hit].weight + o.pseudo_weight);
        }
    }
    if o.logdist {
        for d in &mut distances[..n_hits] {
            *d = log_correct(*d);
        }
    }
}

/// During the neighbor-joining phase, a join only violates our constraints if
/// node1, node2, and other are all represented in the constraint
/// and if one of the 3 is split and the other two do not agree
pub fn join_constraint_penalty(nj: &Nj, node1: i32, node2: i32) -> i32 {
    if nj.n_constraints == 0 {
        return 0;
    }
    let mut penalty = 0;
    for i_c in 0..nj.n_constraints {
        penalty += join_constraint_penalty_piece(nj, node1, node2, i_c);
    }
    penalty
}

pub fn join_constraint_penalty_piece(nj: &Nj, node1: i32, node2: i32, i_c: i32) -> i32 {
    let p_out = nj.outprofile.as_deref().expect("missing outprofile");
    let p1 = nj.prof(node1);
    let p2 = nj.prof(node2);
    let ic = i_c as usize;
    let n_on1 = p1.n_on[ic];
    let n_off1 = p1.n_off[ic];
    let n_on2 = p2.n_on[ic];
    let n_off2 = p2.n_off[ic];
    let n_on_out = p_out.n_on[ic] - n_on1 - n_on2;
    let n_off_out = p_out.n_off[ic] - n_off1 - n_off2;

    if (n_on1 + n_off1) > 0 && (n_on2 + n_off2) > 0 && (n_on_out + n_off_out) > 0 {
        /* code is -1 for split, 0 for off, 1 for on */
        let code1 = if n_on1 > 0 && n_off1 > 0 { -1 } else if n_on1 > 0 { 1 } else { 0 };
        let code2 = if n_on2 > 0 && n_off2 > 0 { -1 } else if n_on2 > 0 { 1 } else { 0 };
        /* upstream: (nOnOut > 0 && nOffOut) > 0 */
        let code3 = if n_on_out > 0 && n_off_out != 0 { -1 } else if n_on_out > 0 { 1 } else { 0 };
        let n_split = (code1 == -1) as i32 + (code2 == -1) as i32 + (code3 == -1) as i32;
        let n_on = (code1 == 1) as i32 + (code2 == 1) as i32 + (code3 == 1) as i32;
        if n_split == 1 && n_on == 1 {
            return split_constraint_penalty(n_on1 + n_on2, n_off1 + n_off2, n_on_out, n_off_out);
        }
    }
    0
}

pub fn quartet_constraint_penalties(profiles: [&Profile; 4], n_constraints: i32, d: &mut [f64; 3]) {
    let penalty = d;
    for p in penalty.iter_mut() {
        *p = 0.0;
    }
    if n_constraints == 0 {
        return;
    }
    let verbose = opts().verbose;
    const AB: usize = Nni::ABvsCD as usize;
    const AC: usize = Nni::ACvsBD as usize;
    const AD: usize = Nni::ADvsBC as usize;
    for i_c in 0..n_constraints {
        let mut part = [0.0f64; 3];
        if quartet_constraint_penalties_piece(profiles, i_c, &mut part) {
            for i in 0..3 {
                penalty[i] += part[i];
            }
            if verbose > 2 && ((part[AB] - part[AC]).abs() > 0.001 || (part[AB] - part[AD]).abs() > 0.001) {
                let ic = i_c as usize;
                eprintln!(
                    "Constraint Penalties at {}: ABvsCD {:.3} ACvsBD {:.3} ADvsBC {:.3} {}/{} {}/{} {}/{} {}/{}",
                    i_c, part[AB], part[AC], part[AD],
                    profiles[0].n_on[ic], profiles[0].n_off[ic],
                    profiles[1].n_on[ic], profiles[1].n_off[ic],
                    profiles[2].n_on[ic], profiles[2].n_off[ic],
                    profiles[3].n_on[ic], profiles[3].n_off[ic]
                );
            }
        }
    }
    if verbose > 2 {
        eprintln!(
            "Total Constraint Penalties: ABvsCD {:.3} ACvsBD {:.3} ADvsBC {:.3}",
            penalty[AB], penalty[AC], penalty[AD]
        );
    }
}

pub fn pair_constraint_distance(n_on1: i32, n_off1: i32, n_on2: i32, n_off2: i32) -> f64 {
    let f1 = n_on1 as f64 / (n_on1 + n_off1) as f64;
    let f2 = n_on2 as f64 / (n_on2 + n_off2) as f64;
    /* 1 - f1 * f2 - (1-f1)*(1-f2) = 1 - f1 * f2 - 1 + f1 + f2 - f1 * f2 */
    f1 + f2 - 2.0 * f1 * f2
}

pub fn quartet_constraint_penalties_piece(profiles: [&Profile; 4], i_c: i32, piece: &mut [f64; 3]) -> bool {
    let ic = i_c as usize;
    let mut n_on = [0i32; 4];
    let mut n_off = [0i32; 4];
    let mut n_plus = 0;
    let mut n_minus = 0;
    for i in 0..4 {
        n_on[i] = profiles[i].n_on[ic];
        n_off[i] = profiles[i].n_off[ic];
        if n_on[i] + n_off[i] == 0 {
            return false; /* ignore */
        } else if n_on[i] > 0 && n_off[i] > 0 {
            /* split */
        } else if n_on[i] > 0 {
            n_plus += 1;
        } else {
            n_minus += 1;
        }
    }
    /* If just one of them is split or on the other side and the others all agree, also ignore */
    if n_plus >= 3 || n_minus >= 3 {
        return false;
    }
    let cw = opts().constraint_weight;
    piece[Nni::ABvsCD as usize] = cw
        * (pair_constraint_distance(n_on[0], n_off[0], n_on[1], n_off[1])
            + pair_constraint_distance(n_on[2], n_off[2], n_on[3], n_off[3]));
    piece[Nni::ACvsBD as usize] = cw
        * (pair_constraint_distance(n_on[0], n_off[0], n_on[2], n_off[2])
            + pair_constraint_distance(n_on[1], n_off[1], n_on[3], n_off[3]));
    piece[Nni::ADvsBC as usize] = cw
        * (pair_constraint_distance(n_on[0], n_off[0], n_on[3], n_off[3])
            + pair_constraint_distance(n_on[2], n_off[2], n_on[1], n_off[1]));
    true
}

/// Minimum number of constrained leaves that need to be moved
/// to satisfy the constraint (or 0 if constraint is satisfied)
pub fn split_constraint_penalty(n_on1: i32, n_off1: i32, n_on2: i32, n_off2: i32) -> i32 {
    if n_on1 + n_off2 < n_on2 + n_off1 {
        if n_on1 < n_off2 { n_on1 } else { n_off2 }
    } else if n_on2 < n_off1 {
        n_on2
    } else {
        n_off1
    }
}

pub fn split_violates_constraint(profiles: [&Profile; 4], i_c: i32) -> bool {
    let ic = i_c as usize;
    let mut codes = [0i32; 4]; /* 0 for off, 1 for on, -1 for split (quit if not constrained at all) */
    for i in 0..4 {
        let (on, off) = (profiles[i].n_on[ic], profiles[i].n_off[ic]);
        if on + off == 0 {
            return false;
        } else if on > 0 && off == 0 {
            codes[i] = 1;
        } else if on == 0 && off > 0 {
            codes[i] = 0;
        } else {
            codes[i] = -1;
        }
    }
    let mut n0 = 0;
    let mut n1 = 0;
    for &c in &codes {
        if c == 0 {
            n0 += 1;
        } else if c == 1 {
            n1 += 1;
        }
    }
    /* 3 on one side means no violation, even if other is code -1
    otherwise must have code != -1 and agreement on the split */
    if n0 >= 3 || n1 >= 3 {
        return false;
    }
    if n0 == 2 && n1 == 2 && codes[0] == codes[1] && codes[2] == codes[3] {
        return false;
    }
    true
}

pub fn log_correct(dist: f64) -> f64 {
    let maxscore = 3.0;
    let o = opts();
    let dist = if o.n_codes == 4 && !o.use_matrix {
        /* Jukes-Cantor */
        if dist < 0.74 { -0.75 * (1.0 - dist * 4.0 / 3.0).ln() } else { maxscore }
    } else {
        /* scoredist-like */
        if dist < 0.99 { -1.3 * (1.0 - dist).ln() } else { maxscore }
    };
    if dist < maxscore { dist } else { maxscore }
}

/// ProfileDistPiece with nCodes hoisted out (hot path).
#[inline(always)]
fn profile_dist_piece_n(code1: u32, code2: u32, f1: Option<&[f64]>, f2: Option<&[f64]>,
                        dmat: Option<&DistanceMatrix>, code_dist2: Option<&[f64]>, n_codes: usize) -> f64 {
    if let Some(dmat) = dmat {
        if code1 != NOCODE_U32 && code2 != NOCODE_U32 {
            /* code1 vs code2 */
            dmat.distances[code1 as usize][code2 as usize]
        } else if code_dist2.is_some() && code1 != NOCODE_U32 {
            /* code1 vs. codeDist2 */
            code_dist2.unwrap()[code1 as usize]
        } else {
            /* f1 vs f2 */
            let f1: &[f64] = match f1 {
                Some(f) => f,
                None => {
                    if code1 == NOCODE_U32 {
                        return 10.0;
                    }
                    &dmat.code_freq[code1 as usize]
                }
            };
            let f2: &[f64] = match f2 {
                Some(f) => f,
                None => {
                    if code2 == NOCODE_U32 {
                        return 10.0;
                    }
                    &dmat.code_freq[code2 as usize]
                }
            };
            vector_multiply3_sum(f1, f2, &dmat.eigenval, n_codes)
        }
    } else {
        /* no matrix */
        if code1 != NOCODE_U32 {
            if code2 != NOCODE_U32 {
                if code1 == code2 { 0.0 } else { 1.0 } /* code1 vs code2 */
            } else {
                match f2 {
                    None => 10.0,
                    Some(f2) => 1.0 - f2[code1 as usize], /* code1 vs. f2 */
                }
            }
        } else if code2 != NOCODE_U32 {
            match f1 {
                None => 10.0,
                Some(f1) => 1.0 - f1[code2 as usize], /* f1 vs code2 */
            }
        } else {
            /* f1 vs. f2 */
            match (f1, f2) {
                (Some(f1), Some(f2)) => {
                    let mut piece = 1.0;
                    for k in 0..n_codes {
                        piece -= f1[k] * f2[k];
                    }
                    piece
                }
                _ => 10.0,
            }
        }
    }
}

/// f1/f2 None == NULL; code_dist2 None == NULL
pub fn profile_dist_piece(code1: u32, code2: u32, f1: Option<&[f64]>, f2: Option<&[f64]>,
                          dmat: Option<&DistanceMatrix>, code_dist2: Option<&[f64]>) -> f64 {
    profile_dist_piece_n(code1, code2, f1, f2, dmat, code_dist2, opts().n_codes)
}

pub fn profile_dist(p1: &Profile, p2: &Profile, n_pos: i32, dmat: Option<&DistanceMatrix>, hit: &mut BestHit) {
    let n_codes = opts().n_codes;
    let n = n_pos as usize;
    if crate::accel::fast_paths() {
        let (top, denom) = crate::fastme::profile_dist_sums(p1, p2, n, dmat, n_codes);
        hit.weight = if denom > 0.0 { denom } else { 0.01 };
        hit.dist = if denom > 0.0 { top / denom } else { 1.0 };
        counters::inc(&counters::PROFILE_OPS);
        return;
    }
    let mut top = 0.0;
    let mut denom = 0.0;
    let mut i_freq1 = 0usize;
    let mut i_freq2 = 0usize;
    let has_cd2 = !p2.code_dist.is_empty();
    let (w1, w2) = (&p1.weights[..n], &p2.weights[..n]);
    for i in 0..n {
        let f1 = get_freq(p1, i, &mut i_freq1, n_codes);
        let f2 = get_freq(p2, i, &mut i_freq2, n_codes);
        if w1[i] > 0.0 && w2[i] > 0.0 {
            let weight = w1[i] * w2[i];
            denom += weight;
            let cd2 = if has_cd2 { Some(&p2.code_dist[i * n_codes..]) } else { None };
            let piece = profile_dist_piece_n(p1.codes[i] as u32, p2.codes[i] as u32, f1, f2, dmat, cd2, n_codes);
            top += weight * piece;
        }
    }
    assert!(i_freq1 == p1.n_vectors as usize);
    assert!(i_freq2 == p2.n_vectors as usize);
    hit.weight = if denom > 0.0 { denom } else { 0.01 }; /* 0.01 is an arbitrarily low value of weight (normally >>1) */
    hit.dist = if denom > 0.0 { top / denom } else { 1.0 };
    counters::inc(&counters::PROFILE_OPS);
}

#[inline(always)]
fn add_to_freq_n(f_out: &mut [f64], weight: f64, code_in: u32, f_in: Option<&[f64]>,
                 dmat: Option<&DistanceMatrix>, n_codes: usize) {
    if let Some(f_in) = f_in {
        vector_add_mult(f_out, f_in, weight, n_codes);
    } else if let Some(dmat) = dmat {
        assert!(code_in != NOCODE_U32);
        vector_add_mult(f_out, &dmat.code_freq[code_in as usize], weight, n_codes);
    } else {
        assert!(code_in != NOCODE_U32);
        f_out[code_in as usize] += weight;
    }
}

/// This should not be called if the update weight is 0, as
/// in that case code==NOCODE and in=NULL is possible, and then it will fail.
pub fn add_to_freq(f_out: &mut [f64], weight: f64, code_in: u32, f_in: Option<&[f64]>, dmat: Option<&DistanceMatrix>) {
    add_to_freq_n(f_out, weight, code_in, f_in, dmat, opts().n_codes)
}

pub fn set_profile(nj: &mut Nj, node: i32, weight1: f64) {
    let c = nj.child[node as usize];
    assert!(c.n_child == 2);
    let p0 = nj.profiles[c.child[0] as usize].clone().expect("missing child profile");
    let p1 = nj.profiles[c.child[1] as usize].clone().expect("missing child profile");
    nj.profiles[node as usize] = None;
    let avg = average_profile(&p0, &p1, nj.n_pos, nj.n_constraints, nj.distance_matrix.as_ref(), weight1);
    nj.profiles[node as usize] = Some(avg);
}

/// bionjWeight is the weight of the first sequence (between 0 and 1), or -1 to do the average.
pub fn average_profile(p1: &Profile, p2: &Profile, n_pos: i32, n_constraints: i32,
                       dmat: Option<&DistanceMatrix>, weight1: f64) -> ProfileRef {
    let mut bionj_weight = weight1;
    if bionj_weight < 0.0 {
        bionj_weight = 0.5;
    }
    let o = opts();
    let n_codes = o.n_codes;
    let n = n_pos as usize;

    /* First, set codes and weights and see how big vectors will be */
    let fast = crate::accel::fast_paths() && o.verbose <= 10;
    let nw = Profile::mask_words(n);
    let (mut out, recycled_v) = if fast {
        let (weights, codes, rv) = Profile::take_recycled_wc(n);
        let nc_c = n_constraints as usize;
        (
            Profile {
                weights,
                codes,
                vectors: Vec::new(),
                n_vectors: 0,
                code_dist: Vec::new(),
                n_on: if n_constraints == 0 { Vec::new() } else { vec![0; nc_c] },
                n_off: if n_constraints == 0 { Vec::new() } else { vec![0; nc_c] },
                active_mask: MaskBits::zeroed(nw),
                vec_mask: MaskBits::zeroed(nw),
                codes_all_nocode: false,
                id: next_profile_id(),
                avg_src: Some((p1.id, p2.id, bionj_weight.to_bits())),
                post_src: None,
            },
            rv,
        )
    } else {
        let mut p = new_profile(n_pos, n_constraints);
        p.avg_src = Some((p1.id, p2.id, bionj_weight.to_bits()));
        (p, Vec::new())
    };
    if fast && p1.active_mask.len() == nw && p2.active_mask.len() == nw {
        let one_m_bw = 1.0 - bionj_weight;
        let (w1, c1, w2, c2) = (&p1.weights[..n], &p1.codes[..n], &p2.weights[..n], &p2.codes[..n]);
        let (am1, am2) = (&p1.active_mask[..nw], &p2.active_mask[..nw]);
        let (ow, oc) = (&mut out.weights[..n], &mut out.codes[..n]);
        let (oam, ovm) = (&mut out.active_mask[..nw], &mut out.vec_mask[..nw]);
        let mut nv = 0i32;
        for w in 0..nw {
            let mut m = am1[w] | am2[w];
            if m == 0 {
                continue;
            }
            let base = w << 6;
            let mut am = 0u64;
            let mut vm = 0u64;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                let i = base + bit;
                if i >= n {
                    break;
                }
                let w1v = w1[i];
                let w2v = w2[i];
                let wv = bionj_weight * w1v + one_m_bw * w2v;
                ow[i] = wv;
                let c1v = c1[i];
                let c2v = c2[i];
                let take1 = (w1v > 0.0) & (c1v != NOCODE) & ((w2v <= 0.0) | (c1v == c2v));
                let take2 = (w1v <= 0.0) & (w2v > 0.0) & (c2v != NOCODE);
                let code = if wv > 0.0 {
                    if take1 { c1v } else if take2 { c2v } else { NOCODE }
                } else {
                    NOCODE
                };
                oc[i] = code;
                if !(wv == 0.0 && code == NOCODE) {
                    am |= 1u64 << bit;
                }
                if wv > 0.0 && code == NOCODE {
                    vm |= 1u64 << bit;
                    nv += 1;
                }
            }
            oam[w] = am;
            ovm[w] = vm;
        }
        out.n_vectors = nv;
    } else if fast {
        /* branch-free version of the loop below */
        let (w1, c1, w2, c2) = (&p1.weights[..n], &p1.codes[..n], &p2.weights[..n], &p2.codes[..n]);
        let (ow, oc) = (&mut out.weights[..n], &mut out.codes[..n]);
        let fill = |ow: &mut [f64], oc: &mut [u8], start: usize| -> i32 {
            let mut nv = 0i32;
            for k in 0..ow.len() {
                let i = start + k;
                let w = bionj_weight * w1[i] + (1.0 - bionj_weight) * w2[i];
                ow[k] = w;
                let take1 = (w1[i] > 0.0) & (c1[i] != NOCODE) & ((w2[i] <= 0.0) | (c1[i] == c2[i]));
                let take2 = (w1[i] <= 0.0) & (w2[i] > 0.0) & (c2[i] != NOCODE);
                let code = if take1 { c1[i] } else if take2 { c2[i] } else { NOCODE };
                let code = if w > 0.0 { code } else { NOCODE };
                oc[k] = code;
                nv += ((w > 0.0) & (code == NOCODE)) as i32;
            }
            nv
        };
        const CODES_CHUNK: usize = 2048;
        out.n_vectors = if n >= 2 * CODES_CHUNK && crate::pool::avail_threads() > 1 {
            /* elementwise, with an integer count: chunked in parallel */
            let n_chunks = (n + CODES_CHUNK - 1) / CODES_CHUNK;
            let counts: Vec<std::sync::atomic::AtomicI32> = (0..n_chunks).map(|_| Default::default()).collect();
            let (pw, pc) = (SyncF64(ow.as_mut_ptr()), SyncU8(oc.as_mut_ptr()));
            crate::pool::par_blocks(n_chunks, &|b| {
                let start = b * CODES_CHUNK;
                let len = CODES_CHUNK.min(n - start);
                // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
                let (w, c) = unsafe { (std::slice::from_raw_parts_mut(pw.at(start), len), std::slice::from_raw_parts_mut(pc.at(start), len)) };
                counts[b].store(fill(w, c, start), std::sync::atomic::Ordering::Relaxed);
            });
            counts.iter().map(|c| c.load(std::sync::atomic::Ordering::Relaxed)).sum()
        } else {
            fill(ow, oc, 0)
        };
        out.rebuild_masks();
    } else {
        for i in 0..n {
            out.weights[i] = bionj_weight * p1.weights[i] + (1.0 - bionj_weight) * p2.weights[i];
            out.codes[i] = NOCODE;
            if out.weights[i] > 0.0 {
                if p1.weights[i] > 0.0 && p1.codes[i] != NOCODE
                    && (p2.weights[i] <= 0.0 || p1.codes[i] == p2.codes[i])
                {
                    out.codes[i] = p1.codes[i];
                } else if p1.weights[i] <= 0.0 && p2.weights[i] > 0.0 && p2.codes[i] != NOCODE {
                    out.codes[i] = p2.codes[i];
                }
                if out.codes[i] == NOCODE {
                    out.n_vectors += 1;
                }
            }
        }
        out.rebuild_masks();
    }

    /* Allocate and set the vectors */
    let nvec = n_codes * out.n_vectors as usize;
    if fast {
        /* every element is written by the kernel */
        out.vectors = Profile::fit_recycled_vec(recycled_v, nvec);
    } else {
        drop(recycled_v);
        out.vectors = vec![0.0; nvec];
    }
    counters::add(&counters::N_PROFILE_FREQ_ALLOC, out.n_vectors as i64);
    counters::add(&counters::N_PROFILE_FREQ_AVOID, (n_pos - out.n_vectors) as i64);
    let mut i_freq_out = 0usize;
    let mut i_freq1 = 0usize;
    let mut i_freq2 = 0usize;
    if fast {
        crate::fastme::average_vectors(p1, p2, &mut out, n, dmat, bionj_weight, n_codes);
        i_freq1 = p1.n_vectors as usize;
        i_freq2 = p2.n_vectors as usize;
        i_freq_out = out.n_vectors as usize;
    } else {
        let Profile { weights: ow, codes: oc, vectors: ov, .. } = &mut out;
        for i in 0..n {
            let f = get_freq_off(ow, oc, i, &mut i_freq_out, n_codes);
            let f1 = get_freq(p1, i, &mut i_freq1, n_codes);
            let f2 = get_freq(p2, i, &mut i_freq2, n_codes);
            if let Some(off) = f {
                let f = &mut ov[off..off + n_codes];
                if p1.weights[i] > 0.0 {
                    add_to_freq_n(f, p1.weights[i] * bionj_weight, p1.codes[i] as u32, f1, dmat, n_codes);
                }
                if p2.weights[i] > 0.0 {
                    add_to_freq_n(f, p2.weights[i] * (1.0 - bionj_weight), p2.codes[i] as u32, f2, dmat, n_codes);
                }
                normalize_freq_n(f, dmat, n_codes);
            }
            if o.verbose > 10 && i < 5 {
                eprintln!(
                    "Average profiles: pos {} in-w1 {:.6} in-w2 {:.6} bionjWeight {:.6} to weight {:.6} code {}",
                    i, p1.weights[i], p2.weights[i], bionj_weight, ow[i], oc[i]
                );
                if let Some(off) = f {
                    for k in 0..n_codes {
                        eprint!("\t{}:{:.6}", o.codes_string[k] as char, ov[off + k]);
                    }
                    eprintln!();
                }
            }
        }
    }
    assert!(i_freq1 == p1.n_vectors as usize);
    assert!(i_freq2 == p2.n_vectors as usize);
    assert!(i_freq_out == out.n_vectors as usize);

    /* compute total constraints */
    for i in 0..n_constraints as usize {
        out.n_on[i] = p1.n_on[i] + p2.n_on[i];
        out.n_off[i] = p1.n_off[i] + p2.n_off[i];
    }
    counters::inc(&counters::PROFILE_AVG_OPS);
    Arc::new(out)
}

#[inline(always)]
fn normalize_freq_n(freq: &mut [f64], dmat: Option<&DistanceMatrix>, n_codes: usize) {
    let mut total_freq = 0.0;
    if let Some(dmat) = dmat {
        /* The total frequency is dot_product(true_frequencies, 1)
        So we rotate the 1 vector by eigeninv (stored in eigentot) */
        total_freq = vector_multiply_sum(freq, &dmat.eigentot, n_codes);
    } else {
        for k in 0..n_codes {
            total_freq += freq[k];
        }
    }
    if total_freq > F_POST_TOTAL_TOLERANCE {
        let inverse_weight = 1.0 / total_freq;
        vector_multiply_by(freq, inverse_weight, n_codes);
    } else {
        /* This can happen if we are in a very low-weight region, e.g. if a mostly-gap position gets
        weighted down repeatedly; just set them all to arbitrary but legal values */
        match dmat {
            None => {
                for k in 0..n_codes {
                    freq[k] = 1.0 / n_codes as f64;
                }
            }
            Some(dmat) => {
                for k in 0..n_codes {
                    freq[k] = dmat.code_freq[0][k]; /*XXX gapFreq[k];*/
                }
            }
        }
    }
}

/// Make the (unrotated) frequencies sum to 1
pub fn normalize_freq(freq: &mut [f64], dmat: Option<&DistanceMatrix>) {
    normalize_freq_n(freq, dmat, opts().n_codes)
}

/// OutProfile() computes the out-profile
pub fn out_profile(profiles: &[&Profile], n_pos: i32, n_constraints: i32, dmat: Option<&DistanceMatrix>) -> Box<Profile> {
    let o = opts();
    let n_codes = o.n_codes;
    let n = n_pos as usize;
    let n_profiles = profiles.len();
    let mut out = new_profile(n_pos, n_constraints);

    let inweight = 1.0 / n_profiles as f64; /* The maximal output weight is 1.0 */

    if crate::accel::fast_paths() && crate::pool::avail_threads() > 1 && o.verbose <= 10 && n >= 256 {
        out_profile_par(profiles, &mut out, n, inweight, dmat, n_codes);
    } else {
        out_profile_serial(profiles, &mut out, n, inweight, dmat, n_codes);
    }
    out.fill_all_ones_masks(n);
    out.codes_all_nocode = true;
    if o.verbose > 10 {
        eprintln!("Average {} profiles", n_profiles);
    }
    if let Some(dmat) = dmat {
        set_code_dist(&mut out, n_pos, dmat);
    }

    /* Compute constraints */
    for i in 0..n_constraints as usize {
        out.n_on[i] = 0;
        out.n_off[i] = 0;
        for p in profiles {
            out.n_on[i] += p.n_on[i];
            out.n_off[i] += p.n_off[i];
        }
    }
    Box::new(out)
}

/// OutProfile vectors in parallel over position ranges. Every position keeps the
/// upstream accumulation order over profiles, so results are identical.
fn out_profile_par(profiles: &[&Profile], out: &mut Profile, n: usize, inweight: f64,
                   dmat: Option<&DistanceMatrix>, n_codes: usize) {
    let n_tasks = crate::pool::n_threads().min(n / 64).max(1);
    let len = (n + n_tasks - 1) / n_tasks;
    let np = profiles.len();
    /* vector index of every profile at every range start */
    let mut pre = vec![0usize; np * n_tasks];
    {
        let pp = SyncUsize(pre.as_mut_ptr());
        crate::pool::par_blocks(np, &|k| {
            let p = profiles[k];
            let mut iv = 0usize;
            for t in 0..n_tasks {
                // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
                unsafe { *pp.at(k * n_tasks + t) = iv };
                for i in t * len..((t + 1) * len).min(n) {
                    iv += ((p.weights[i] > 0.0) & (p.codes[i] == NOCODE)) as usize;
                }
            }
            assert!(iv == p.n_vectors as usize);
        });
    }
    out.n_vectors = n as i32;
    out.vectors = vec![0.0; n_codes * n];
    for i in 0..n {
        out.codes[i] = NOCODE; /* outprofile is normally complicated */
    }
    let ow = SyncF64(out.weights.as_mut_ptr());
    let ov = SyncF64(out.vectors.as_mut_ptr());
    crate::pool::global().run(n_tasks, &|t| {
        let (start, end) = (t * len, ((t + 1) * len).min(n));
        /* First, set weights -- code is always NOCODE, prevent weight=0 */
        for i in start..end {
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            let w = unsafe { &mut *ow.at(i) };
            *w = 0.0;
            for p in profiles {
                *w += p.weights[i] * inweight;
            }
            if *w <= 0.0 {
                *w = 1e-20; /* always store a vector */
            }
        }
        /* Add up the weights, going through each sequence in turn */
        for (k, p) in profiles.iter().enumerate() {
            let mut iv = pre[k * n_tasks + t];
            for i in start..end {
                let w = p.weights[i];
                let has = (w > 0.0) & (p.codes[i] == NOCODE);
                if w > 0.0 {
                    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
                    let f = unsafe { std::slice::from_raw_parts_mut(ov.at(i * n_codes), n_codes) };
                    let f_in = if has { Some(&p.vectors[iv * n_codes..iv * n_codes + n_codes]) } else { None };
                    add_to_freq_n(f, w, p.codes[i] as u32, f_in, dmat, n_codes);
                }
                iv += has as usize;
            }
        }
        /* And normalize the frequencies to sum to 1 */
        for i in start..end {
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            let f = unsafe { std::slice::from_raw_parts_mut(ov.at(i * n_codes), n_codes) };
            normalize_freq_n(f, dmat, n_codes);
        }
    });
}

#[derive(Clone, Copy)]
struct SyncF64(*mut f64);
unsafe impl Send for SyncF64 {}
unsafe impl Sync for SyncF64 {}
impl SyncF64 {
    #[inline(always)]
    fn at(&self, i: usize) -> *mut f64 {
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        unsafe { self.0.add(i) }
    }
}
#[derive(Clone, Copy)]
struct SyncUsize(*mut usize);
unsafe impl Send for SyncUsize {}
unsafe impl Sync for SyncUsize {}
impl SyncUsize {
    #[inline(always)]
    fn at(&self, i: usize) -> *mut usize {
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        unsafe { self.0.add(i) }
    }
}

fn out_profile_serial(profiles: &[&Profile], out: &mut Profile, n: usize, inweight: f64,
                      dmat: Option<&DistanceMatrix>, n_codes: usize) {
    /* First, set weights -- code is always NOCODE, prevent weight=0 */
    for i in 0..n {
        out.weights[i] = 0.0;
        for p in profiles {
            out.weights[i] += p.weights[i] * inweight;
        }
        if out.weights[i] <= 0.0 {
            out.weights[i] = 1e-20; /* always store a vector */
        }
        out.n_vectors += 1;
        out.codes[i] = NOCODE; /* outprofile is normally complicated */
    }

    /* Initialize the frequencies to 0 */
    out.vectors = vec![0.0; n_codes * out.n_vectors as usize];

    /* Add up the weights, going through each sequence in turn */
    let out_nv = out.n_vectors as usize;
    {
        let Profile { weights: ow, codes: oc, vectors: ov, .. } = out;
        for p in profiles {
            let mut i_freq_out = 0usize;
            let mut i_freq_in = 0usize;
            for i in 0..n {
                let f_in = get_freq(p, i, &mut i_freq_in, n_codes);
                let f_out = get_freq_off(ow, oc, i, &mut i_freq_out, n_codes);
                if p.weights[i] > 0.0 {
                    let off = f_out.expect("outprofile vector");
                    add_to_freq_n(&mut ov[off..off + n_codes], p.weights[i], p.codes[i] as u32, f_in, dmat, n_codes);
                }
            }
            assert!(i_freq_out == out_nv);
            assert!(i_freq_in == p.n_vectors as usize);
        }

        /* And normalize the frequencies to sum to 1 */
        let mut i_freq_out = 0usize;
        for i in 0..n {
            if let Some(off) = get_freq_off(ow, oc, i, &mut i_freq_out, n_codes) {
                normalize_freq_n(&mut ov[off..off + n_codes], dmat, n_codes);
            }
        }
        assert!(i_freq_out == out_nv);
    }
}

pub fn update_out_profile(out: &mut Profile, old1: &Profile, old2: &Profile, new: &Profile, n_active_old: i32,
                          n_pos: i32, n_constraints: i32, dmat: Option<&DistanceMatrix>) {
    let o = opts();
    let n_codes = o.n_codes;
    let n = n_pos as usize;
    let mut i_freq_out = 0usize;
    let mut i_freq1 = 0usize;
    let mut i_freq2 = 0usize;
    let mut i_freq_new = 0usize;
    assert!(n_active_old > 0);

    if crate::accel::fast_paths() && o.verbose <= 2 && n_codes == MAXCODES {
        if let Some(dmat) = dmat {
            if out.code_dist.is_empty() {
                out.code_dist = vec![0.0; n * MAXCODES];
            }
            let nw = Profile::mask_words(n);
            let have_masks = old1.vec_mask.len() == nw && old2.vec_mask.len() == nw && new.vec_mask.len() == nw;
            let args = crate::kernels::OutUpdArgs {
                ow: out.weights.as_mut_ptr(),
                ov: out.vectors.as_mut_ptr(),
                ocd: out.code_dist.as_mut_ptr(),
                w1: old1.weights.as_ptr(),
                c1: old1.codes.as_ptr(),
                v1: old1.vectors.as_ptr(),
                w2: old2.weights.as_ptr(),
                c2: old2.codes.as_ptr(),
                v2: old2.vectors.as_ptr(),
                wn: new.weights.as_ptr(),
                cn: new.codes.as_ptr(),
                vn: new.vectors.as_ptr(),
                n_active_old: n_active_old as f64,
                code_freq: dmat.code_freq.as_ptr() as *const f64,
                eigentot: dmat.eigentot.as_ptr(),
                eigeninv: dmat.eigeninv.as_ptr() as *const f64,
                eigenval: dmat.eigenval.as_ptr(),
                tol: F_POST_TOTAL_TOLERANCE,
            };
            const OUT_CHUNK: usize = 512;
            if have_masks && n >= 2048 && crate::pool::avail_threads() > 1 {
                let n_chunks = (n + OUT_CHUNK - 1) / OUT_CHUNK;
                let mut offs = Vec::with_capacity(n_chunks + 1);
                let (mut a, mut b, mut c) = (0usize, 0usize, 0usize);
                const WPC: usize = OUT_CHUNK / 64;
                for ch in 0..n_chunks {
                    offs.push([a, b, c]);
                    let w0 = ch * WPC;
                    let w1 = (w0 + WPC).min(nw);
                    for w in w0..w1 {
                        a += old1.vec_mask[w].count_ones() as usize;
                        b += old2.vec_mask[w].count_ones() as usize;
                        c += new.vec_mask[w].count_ones() as usize;
                    }
                }
                offs.push([a, b, c]);
                assert!(a == old1.n_vectors as usize && b == old2.n_vectors as usize && c == new.n_vectors as usize);
                let gp = crate::pool::SyncMut::new(&args as *const crate::kernels::OutUpdArgs as *mut crate::kernels::OutUpdArgs);
                crate::pool::par_blocks(n_chunks, &|ch| {
                    let start = ch * OUT_CHUNK;
                    let end = (start + OUT_CHUNK).min(n);
                    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
                    let mut h = unsafe { std::ptr::read(gp.at(0)) };
                    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
                    h.v1 = unsafe { h.v1.add(offs[ch][0] * MAXCODES) };
                    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
                    h.v2 = unsafe { h.v2.add(offs[ch][1] * MAXCODES) };
                    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
                    h.vn = unsafe { h.vn.add(offs[ch][2] * MAXCODES) };
                    let mut used = [0i64; 3];
                    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
                    unsafe { crate::kernels::ft_update_out_profile_aa(&h, start as i32, end as i32, used.as_mut_ptr()) };
                });
            } else {
                let mut used = [0i64; 3];
                // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
                unsafe { crate::kernels::ft_update_out_profile_aa(&args, 0, n as i32, used.as_mut_ptr()) };
                assert!(used == [old1.n_vectors as i64, old2.n_vectors as i64, new.n_vectors as i64]);
            }
            for i in 0..n_constraints as usize {
                out.n_on[i] += new.n_on[i] - old1.n_on[i] - old2.n_on[i];
                out.n_off[i] += new.n_off[i] - old1.n_off[i] - old2.n_off[i];
            }
            return;
        }
    }

    {
        let Profile { weights: ow, codes: oc, vectors: ov, .. } = &mut *out;
        for i in 0..n {
            let f_out = get_freq_off(ow, oc, i, &mut i_freq_out, n_codes);
            let f_old1 = get_freq(old1, i, &mut i_freq1, n_codes);
            let f_old2 = get_freq(old2, i, &mut i_freq2, n_codes);
            let f_new = get_freq(new, i, &mut i_freq_new, n_codes);

            /* No no-vector optimization for outprofiles */
            assert!(oc[i] == NOCODE && f_out.is_some());
            if o.verbose > 3 && i < 3 {
                eprintln!(
                    "Updating out-profile position {} weight {:.6} (mult {:.6})",
                    i, ow[i], ow[i] * n_active_old as f64
                );
            }
            let original_mult = ow[i] * n_active_old as f64;
            let new_mult = original_mult + new.weights[i] - old1.weights[i] - old2.weights[i];
            ow[i] = new_mult / (n_active_old - 1) as f64;
            if ow[i] <= 0.0 {
                ow[i] = 1e-20; /* always use the vector */
            }

            let off = f_out.unwrap();
            let f_out = &mut ov[off..off + n_codes];
            for k in 0..n_codes {
                f_out[k] *= original_mult;
            }

            if old1.weights[i] > 0.0 {
                add_to_freq_n(f_out, -old1.weights[i], old1.codes[i] as u32, f_old1, dmat, n_codes);
            }
            if old2.weights[i] > 0.0 {
                add_to_freq_n(f_out, -old2.weights[i], old2.codes[i] as u32, f_old2, dmat, n_codes);
            }
            if new.weights[i] > 0.0 {
                add_to_freq_n(f_out, new.weights[i], new.codes[i] as u32, f_new, dmat, n_codes);
            }

            /* And renormalize */
            normalize_freq_n(f_out, dmat, n_codes);

            if o.verbose > 2 && i < 3 {
                eprint!(
                    "Updated out-profile position {} weight {:.6} (mult {:.6})",
                    i, ow[i], ow[i] * n_active_old as f64
                );
                if ow[i] > 0.0 {
                    for k in 0..n_codes {
                        let ch = if dmat.is_some() { '?' } else { o.codes_string[k] as char };
                        eprint!(" {}:{:.6}", ch, f_out[k]);
                    }
                }
                eprintln!();
            }
        }
    }
    assert!(i_freq_out == out.n_vectors as usize);
    assert!(i_freq1 == old1.n_vectors as usize);
    assert!(i_freq2 == old2.n_vectors as usize);
    assert!(i_freq_new == new.n_vectors as usize);
    if let Some(dmat) = dmat {
        set_code_dist(out, n_pos, dmat);
    }

    /* update constraints -- note in practice this should be a no-op */
    for i in 0..n_constraints as usize {
        out.n_on[i] += new.n_on[i] - old1.n_on[i] - old2.n_on[i];
        out.n_off[i] += new.n_off[i] - old1.n_off[i] - old2.n_off[i];
    }
}

pub fn set_code_dist(profile: &mut Profile, n_pos: i32, dmat: &DistanceMatrix) {
    let n_codes = opts().n_codes;
    let n = n_pos as usize;
    if profile.code_dist.is_empty() {
        profile.code_dist = vec![0.0; n * n_codes];
    }
    if crate::accel::fast_paths() && n_codes == MAXCODES && profile.n_vectors as usize == n && profile.codes_all_nocode {
        if n >= 2048 && crate::pool::avail_threads() > 1 {
            const CD_CHUNK: usize = 512;
            let n_chunks = (n + CD_CHUNK - 1) / CD_CHUNK;
            let vp = crate::pool::SyncMut::new(profile.vectors.as_ptr() as *mut f64);
            let cp = crate::pool::SyncMut::new(profile.code_dist.as_mut_ptr());
            let ei = dmat.eigeninv.as_ptr() as *const f64;
            let ev = dmat.eigenval.as_ptr();
            let eip = crate::pool::SyncMut::new(ei as *mut f64);
            let evp = crate::pool::SyncMut::new(ev as *mut f64);
            crate::pool::par_blocks(n_chunks, &|ch| {
                let start = ch * CD_CHUNK;
                let len = CD_CHUNK.min(n - start);
                // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
                unsafe {
                    crate::kernels::ft_set_code_dist_aa(
                        vp.at(start * MAXCODES),
                        eip.at(0),
                        evp.at(0),
                        cp.at(start * MAXCODES),
                        len as i32,
                    );
                }
            });
        } else {
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            unsafe {
                crate::kernels::ft_set_code_dist_aa(
                    profile.vectors.as_ptr(),
                    dmat.eigeninv.as_ptr() as *const f64,
                    dmat.eigenval.as_ptr(),
                    profile.code_dist.as_mut_ptr(),
                    n_pos,
                );
            }
        }
        return;
    }
    let mut i_freq = 0usize;
    let Profile { weights, codes, vectors, code_dist, .. } = &mut *profile;
    for i in 0..n {
        let f = get_freq_off(weights, codes, i, &mut i_freq, n_codes).map(|off| &vectors[off..off + n_codes]);
        for k in 0..n_codes {
            code_dist[i * n_codes + k] =
                profile_dist_piece_n(codes[i] as u32, k as u32, f, None, Some(dmat), None, n_codes);
        }
    }
    assert!(i_freq == profile.n_vectors as usize);
}

/// returned has no vectors (weights zero-filled, codes NOCODE, masks zero-filled)
pub fn new_profile(n_pos: i32, n_constraints: i32) -> Profile {
    let n = n_pos as usize;
    let nc = n_constraints as usize;
    let nw = Profile::mask_words(n);
    Profile {
        weights: vec![0.0; n],
        codes: vec![NOCODE; n],
        vectors: Vec::new(),
        n_vectors: 0,
        code_dist: Vec::new(),
        n_on: if n_constraints == 0 { Vec::new() } else { vec![0; nc] },
        n_off: if n_constraints == 0 { Vec::new() } else { vec![0; nc] },
        active_mask: MaskBits::zeroed(nw),
        vec_mask: MaskBits::zeroed(nw),
        codes_all_nocode: false,
        id: next_profile_id(),
        avg_src: None,
        post_src: None,
    }
}

#[cfg(test)]
mod tests {
    //! Bit-exact checks against an instrumented FastTree 2.1.8 (-O2 -DUSE_DOUBLE) driver
    //! (scratch-c/driver2.c) on a synthetic distance matrix built with exact arithmetic.
    //! The full-alignment comparison (PF21578, real BLOSUM45, 271 dumps) lives in scratch-c/rs.
    use super::*;

    const EXPECTED: &[(&str, u64)] = &[
        ("M.sd01.w", 0x4028000000000000),
        ("M.sd01.d", 0x3fa5555555555555),
        ("M.pd02", 0x3f9999999999999a),
        ("M.nvD", 0x401c000000000000),
        ("M.pdAB", 0x3fae67e60f094c9f),
        ("M.pdC4", 0x3fcda29c3d1cbdc0),
        ("M.pdDC.w", 0x40239fbe76c8b439),
        ("M.pdDC", 0x3ff11d308bcb3139),
        ("M.xD", 0xae8007035a1e6746),
        ("M.pd2out", 0x3fdf7966eef8ba7e),
        ("M.pdDout", 0x40058bd244410abc),
        ("M.xout", 0x78d4fd5dd6575f2b),
        ("M.xoutcd", 0x2be706034bed19c9),
        ("M.pd4Ccd", 0x3fcda29c3d1cbdc0),
        ("M.cpd0", 0x3fb45ffe797297bb),
        ("M.cpd1", 0x3fc24dbd7fd42308),
        ("M.cpd2", 0x3fe11e68c935114c),
        ("M.cpd3", 0x3fb27afa64dc7fd3),
        ("M.cpd4", 0x3ff20c5d5d825a8b),
        ("M.cpd5", 0x3ff2f89ec5be2eea),
        ("N.sd01.w", 0x4028000000000000),
        ("N.sd01.d", 0x3fc5555555555555),
        ("N.pd02", 0x3fb999999999999a),
        ("N.nvD", 0x401c000000000000),
        ("N.pdAB", 0x3fcca1af286bca1b),
        ("N.pdC4", 0x3fd4279a2a6e5208),
        ("N.pdDC.w", 0x40239fbe76c8b439),
        ("N.pdDC", 0x3fd09cf5e07b908a),
        ("N.xD", 0x6c5237093328f64d),
        ("N.pd2out", 0x3fc5555555555555),
        ("N.pdDout", 0x3fcb43ec81bb19fb),
        ("N.xout", 0x7502fdbb17d2da4f),
        ("N.cpd0", 0x3fd510debab11610),
        ("N.cpd1", 0x3fe0de0a8d1622fd),
        ("N.cpd2", 0x3fd9fef596dab70c),
        ("N.cpd3", 0x3fdd48d0f49667b2),
        ("N.cpd4", 0x3fd8068f710ef74a),
        ("N.cpd5", 0x3fbea8b2760e2185),
    ];

    #[test]
    fn leaf_mask_matches_ordered_distance() {
        let _g = crate::opts::test_guard();
        let mut matrix = DistanceMatrix::default();
        for (i, row) in matrix.distances.iter_mut().enumerate() {
            for (j, score) in row.iter_mut().enumerate() {
                *score = ((i * 13 + j) % 29) as f64 / 7.0;
            }
        }
        let a: Vec<u8> = (0..515).map(|i| if i % 7 == 0 { NOCODE } else { (i % 20) as u8 }).collect();
        let b: Vec<u8> = (0..515).map(|i| if i % 5 == 0 { NOCODE } else { (i % 13) as u8 }).collect();
        for n in [0, 1, 31, 32, 33, 63, 64, 65, 256, 515] {
            let mut pa = new_profile(n as i32, 0);
            let mut pb = new_profile(n as i32, 0);
            for i in 0..n {
                pa.codes[i] = a[i];
                pa.weights[i] = if a[i] == NOCODE { 0.0 } else { 1.0 };
                pb.codes[i] = b[i];
                pb.weights[i] = if b[i] == NOCODE { 0.0 } else { 1.0 };
            }
            pa.rebuild_masks();
            pb.rebuild_masks();
            for dm in [Some(&matrix), None] {
                let (mut top, mut used) = (0.0_f64, 0_usize);
                for (&x, &y) in a[..n].iter().zip(&b[..n]) {
                    if x == NOCODE || y == NOCODE { continue; }
                    used += 1;
                    top += match dm {
                        Some(d) => d.distances[x as usize][y as usize],
                        None => (x != y) as u8 as f64,
                    };
                }
                let mut hit = BestHit::default();
                seq_dist(&a, &b, n as i32, dm, &mut hit);
                let dist = if used == 0 { 1.0 } else { top / used as f64 };
                assert_eq!(hit.weight.to_bits(), (used as f64).to_bits());
                assert_eq!(hit.dist.to_bits(), dist.to_bits());
                let mut hit_m = BestHit::default();
                seq_dist_profiles(&pa, &pb, n as i32, dm, &mut hit_m);
                assert_eq!(hit_m.weight.to_bits(), (used as f64).to_bits());
                assert_eq!(hit_m.dist.to_bits(), dist.to_bits());
            }
        }
    }

    fn synthetic_dmat() -> DistanceMatrix {
        let mut dm = DistanceMatrix::default();
        for i in 0..20 {
            for j in 0..20 {
                dm.distances[i][j] = if i == j { 0.0 } else { ((i + j) % 7 + 1) as f64 / 8.0 };
                dm.eigeninv[i][j] = ((i * 3 + j * 5) % 11) as f64 / 11.0 - 0.4;
            }
        }
        for k in 0..20 {
            dm.eigenval[k] = (k % 4) as f64 * 0.5 - 0.6;
            dm.eigentot[k] = 0.0;
            for j in 0..20 {
                dm.eigentot[k] += dm.eigeninv[k][j];
            }
        }
        for c in 0..20 {
            for k in 0..20 {
                dm.code_freq[c][k] = dm.eigeninv[k][c];
            }
        }
        dm
    }

    fn xs(v: &[f64]) -> u64 {
        v.iter().fold(0u64, |h, x| h.rotate_left(1) ^ x.to_bits())
    }

    fn run(pre: &str, dm: Option<&DistanceMatrix>, got: &mut Vec<(String, u64)>) {
        let seqs: [&[u8]; 5] = [b"ARNDCQ-GHILK-M", b"ARNECQ-GHVLKXM", b"SRN-CQEGHIL--M", b"ARQDcq-GYILKAM", b"--NDCQ-G.IVKAW"];
        let n_pos = 14;
        let mut counts = [0u64; 256];
        let nj = Nj::default();
        let mut put = |k: &str, v: u64| got.push((format!("{pre}.{k}"), v));
        let p: Vec<ProfileRef> = (0..5).map(|i| seq_to_profile(&nj, seqs[i], n_pos, None, 0, i as i32, &mut counts)).collect();
        let mut h = BestHit::default();
        seq_dist(&p[0].codes, &p[1].codes, n_pos, dm, &mut h);
        put("sd01.w", h.weight.to_bits());
        put("sd01.d", h.dist.to_bits());
        profile_dist(&p[0], &p[2], n_pos, dm, &mut h);
        put("pd02", h.dist.to_bits());
        let a = average_profile(&p[0], &p[1], n_pos, 0, dm, -1.0);
        let b = average_profile(&p[2], &p[3], n_pos, 0, dm, 0.3);
        let mut c = average_profile(&a, &b, n_pos, 0, dm, -1.0);
        let d = average_profile(&p[4], &c, n_pos, 0, dm, 0.7);
        put("nvD", (d.n_vectors as f64).to_bits());
        profile_dist(&a, &b, n_pos, dm, &mut h);
        put("pdAB", h.dist.to_bits());
        profile_dist(&c, &p[4], n_pos, dm, &mut h);
        put("pdC4", h.dist.to_bits());
        profile_dist(&d, &c, n_pos, dm, &mut h);
        put("pdDC.w", h.weight.to_bits());
        put("pdDC", h.dist.to_bits());
        put("xD", xs(&d.vectors));
        let refs: Vec<&Profile> = p.iter().map(|x| &**x).collect();
        let mut out = out_profile(&refs, n_pos, 0, dm);
        profile_dist(&p[2], &out, n_pos, dm, &mut h);
        put("pd2out", h.dist.to_bits());
        update_out_profile(&mut out, &p[0], &p[1], &a, 5, n_pos, 0, dm);
        profile_dist(&d, &out, n_pos, dm, &mut h);
        put("pdDout", h.dist.to_bits());
        put("xout", xs(&out.vectors));
        if let Some(dmat) = dm {
            put("xoutcd", xs(&out.code_dist));
            set_code_dist(Arc::make_mut(&mut c), n_pos, dmat);
            profile_dist(&p[4], &c, n_pos, dm, &mut h);
            put("pd4Ccd", h.dist.to_bits());
        }
        let q: [&Profile; 4] = [&a, &b, &p[4], &d];
        let mut dd = [0.0; 6];
        corrected_pair_distances(&q, dm, n_pos, &mut dd);
        for (i, x) in dd.iter().enumerate() {
            put(&format!("cpd{i}"), x.to_bits());
        }
        assert_eq!(counts[b'X' as usize], 1);
        assert_eq!(counts[b'.' as usize], 1);
    }

    #[test]
    fn profile_ops_bit_exact_vs_c() {
        let _g = crate::opts::test_guard();
        // Relies on the default options (n_codes 20, protein, logdist, no pseudo-weight).
        let o = opts();
        assert!(o.n_codes == 20 && o.pseudo_weight == 0.0 && o.logdist);
        let dm = synthetic_dmat();
        let mut got = Vec::new();
        run("M", Some(&dm), &mut got);
        run("N", None, &mut got);
        assert_eq!(got.len(), EXPECTED.len());
        for ((gk, gv), (ek, ev)) in got.iter().zip(EXPECTED) {
            assert_eq!(gk, ek);
            assert_eq!(*gv, *ev, "{gk}: got {gv:#018x} expected {ev:#018x}");
        }
    }

    #[test]
    fn normalize_freq_low_total_fallback() {
        let _g = crate::opts::test_guard();
        let mut f = vec![1e-30; 20];
        normalize_freq(&mut f, None);
        assert!(f.iter().all(|&x| x == 1.0 / 20.0));
        let dm = synthetic_dmat();
        let mut f = vec![0.0; 20];
        normalize_freq(&mut f, Some(&dm));
        assert_eq!(&f[..], &dm.code_freq[0][..]);
    }

    #[test]
    fn constraint_helpers() {
        let _g = crate::opts::test_guard();
        assert_eq!(split_constraint_penalty(3, 1, 0, 2), 0);
        assert_eq!(split_constraint_penalty(1, 3, 2, 0), 0);
        assert_eq!(split_constraint_penalty(2, 1, 1, 3), 1);
        assert_eq!(pair_constraint_distance(1, 0, 0, 1), 1.0);
        assert_eq!(pair_constraint_distance(1, 1, 1, 1), 0.5);
    }
}

struct SyncU8(*mut u8);
unsafe impl Send for SyncU8 {}
unsafe impl Sync for SyncU8 {}
impl SyncU8 {
    #[inline(always)]
    fn at(&self, i: usize) -> *mut u8 {
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        unsafe { self.0.add(i) }
    }
}
