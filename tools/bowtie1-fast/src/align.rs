//! Exact bidirectional pigeonhole FM-index short-read aligner for Bowtie 1.
//!
//! Supports `-v <0..3>`, `-n <0..3>` (with `-l`, `-e`, Maq quality rounding),
//! `--best`, `--strata`, `-k`, `-a`, `-m`, `-M`, `--nofw`, `--norc`,
//! single-end and paired-end (`-1`/`-2`, `--12`, `-I`, `-X`, `--fr`/`--rf`/`--ff`).

use crate::cli::{AlignArgs, AlignPolicy, PairOrient};
use crate::ebwt::{EbwtIndex, FmHalf};
use crate::seqio::ReadRecord;
use crate::simd::{encode_dna, revcomp_codes, unpack_ref, verify_unpacked};

/// Threshold below which we skip FM-index backtracking and directly locate & SIMD-verify hits.
/// With off_rate=5 (avg 16 DRAM misses per locate), locating <= 2 rows beats further FM stepping.
const DIRECT_VERIFY_THRESH: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hit {
    pub ref_idx: u32,
    pub ref_off: u32,
    pub joined_off: u32,
    /// `false` = `+` strand, `true` = `-` strand
    pub is_rc: bool,
    pub seed_mms: u8,
    pub total_mms: u8,
    pub qual_sum: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairHit {
    pub h1: Hit,
    pub h2: Hit,
    /// Combined stratum for `--best`/`--strata`
    pub stratum: u16,
    pub qual_sum: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutcomeTag {
    Aligned(u32), // other_in_stratum_count
    Unaligned,
    MaxSuppressed,
}

#[derive(Clone, Debug)]
pub enum ReadOutcome {
    Aligned(Vec<Hit>, u32), // (reported hits, other_in_stratum_count)
    Unaligned,
    MaxSuppressed,
}

#[derive(Clone, Debug)]
pub enum PairOutcome {
    Aligned(Vec<PairHit>, u32),
    Unaligned,
    MaxSuppressed,
}

/// Reusable per-thread alignment scratch workspace (zero hot-loop heap allocations).
pub struct AlignScratch {
    pub fwd_codes: Vec<u8>,
    pub rc_codes: Vec<u8>,
    pub fwd_quals: Vec<u8>,
    pub rc_quals: Vec<u8>,
    pub m1_fwd: Vec<u8>,
    pub m1_rc: Vec<u8>,
    pub m1_fq: Vec<u8>,
    pub m1_rq: Vec<u8>,
    pub rev_pat: Vec<u8>,
    pub ref_buf: Vec<u8>,
    pub mate_win: Vec<u8>,
    pub hits: Vec<Hit>,
    pub hits2: Vec<Hit>,
    pub pair_hits: Vec<PairHit>,
}

impl Default for AlignScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl AlignScratch {
    pub fn new() -> Self {
        Self {
            fwd_codes: Vec::with_capacity(256),
            rc_codes: Vec::with_capacity(256),
            fwd_quals: Vec::with_capacity(256),
            rc_quals: Vec::with_capacity(256),
            m1_fwd: Vec::with_capacity(256),
            m1_rc: Vec::with_capacity(256),
            m1_fq: Vec::with_capacity(256),
            m1_rq: Vec::with_capacity(256),
            rev_pat: Vec::with_capacity(256),
            ref_buf: Vec::with_capacity(512),
            mate_win: Vec::with_capacity(4096),
            hits: Vec::with_capacity(64),
            hits2: Vec::with_capacity(64),
            pair_hits: Vec::with_capacity(64),
        }
    }
}

#[inline(always)]
pub fn maq_round_qual(q: u8) -> u8 {
    let clamped = if q > 30 { 30 } else { q };
    ((clamped + 5) / 10) * 10
}

#[allow(clippy::too_many_arguments)]
pub fn prepare_read_slices(
    seq: &[u8],
    qual_ascii: &[u8],
    qual_offset: u8,
    policy: AlignPolicy,
    fwd_codes: &mut Vec<u8>,
    rc_codes: &mut Vec<u8>,
    fwd_quals: &mut Vec<u8>,
    rc_quals: &mut Vec<u8>,
) -> u32 {
    let n = seq.len();
    fwd_codes.resize(n, 0);
    rc_codes.resize(n, 0);
    fwd_quals.resize(n, 0);
    rc_quals.resize(n, 0);
    let ambig = encode_dna(seq, fwd_codes);
    revcomp_codes(fwd_codes, rc_codes);

    let do_maq_round = matches!(
        policy,
        AlignPolicy::MaqSeed {
            maq_round: true,
            ..
        }
    );
    let qlen = qual_ascii.len();
    for i in 0..n {
        let q = if i < qlen {
            qual_ascii[i].saturating_sub(qual_offset)
        } else {
            40
        };
        let rq = if do_maq_round { maq_round_qual(q) } else { q };
        fwd_quals[i] = rq;
        rc_quals[n - 1 - i] = rq;
    }
    ambig
}

pub fn prepare_read(
    rec: &ReadRecord,
    policy: AlignPolicy,
    fwd_codes: &mut Vec<u8>,
    rc_codes: &mut Vec<u8>,
    fwd_quals: &mut Vec<u8>,
    rc_quals: &mut Vec<u8>,
) -> u32 {
    let n = rec.seq.len();
    fwd_codes.resize(n, 0);
    rc_codes.resize(n, 0);
    fwd_quals.resize(n, 0);
    rc_quals.resize(n, 0);
    let ambig = encode_dna(&rec.seq, fwd_codes);
    revcomp_codes(fwd_codes, rc_codes);

    let do_maq_round = matches!(
        policy,
        AlignPolicy::MaqSeed {
            maq_round: true,
            ..
        }
    );
    for i in 0..n {
        let q = rec.phred[i];
        let rq = if do_maq_round { maq_round_qual(q) } else { q };
        fwd_quals[i] = rq;
        rc_quals[n - 1 - i] = rq;
    }
    ambig
}

/// Returns `true` if a new valid hit was added.
#[inline]
#[allow(clippy::too_many_arguments)]
fn verify_and_push_hit(
    idx: &EbwtIndex,
    joined_off: u32,
    read_codes: &[u8],
    read_quals: &[u8],
    is_rc: bool,
    policy: AlignPolicy,
    ref_buf: &mut Vec<u8>,
    out_hits: &mut Vec<Hit>,
) -> bool {
    let read_len = read_codes.len() as u32;
    let Some((ref_idx, ref_off)) = idx.joined_to_ref(joined_off, read_len) else {
        return false;
    };
    ref_buf.resize(read_codes.len(), 0);
    unpack_ref(&idx.ref_packed, joined_off, ref_buf);

    let (seed_start, seed_end, max_seed_mms, max_total_mms, max_qual_sum) = match policy {
        AlignPolicy::EndToEnd(v) => (0u32, read_len, v, v, u32::MAX),
        AlignPolicy::MaqSeed {
            seed_mms,
            seed_len,
            maq_err,
            ..
        } => {
            let sl = seed_len.min(read_len);
            if is_rc {
                (read_len - sl, read_len, seed_mms, u32::MAX, maq_err)
            } else {
                (0u32, sl, seed_mms, u32::MAX, maq_err)
            }
        }
    };

    let (seed_mms, total_mms, qual_sum) =
        verify_unpacked(read_codes, read_quals, ref_buf, seed_start, seed_end);

    if seed_mms <= max_seed_mms && total_mms <= max_total_mms && qual_sum <= max_qual_sum {
        if out_hits.len() <= 32
            && out_hits
                .iter()
                .any(|h| h.ref_idx == ref_idx && h.ref_off == ref_off && h.is_rc == is_rc)
        {
            return false;
        }
        out_hits.push(Hit {
            ref_idx,
            ref_off,
            joined_off,
            is_rc,
            seed_mms: seed_mms as u8,
            total_mms: total_mms as u8,
            qual_sum: qual_sum.min(u16::MAX as u32) as u16,
        });
        return true;
    }
    false
}

/// Backward recursive search on `fm` from right-to-left over `pat[0..pos]` allowing `rem_mm` mismatches,
/// stopping early and directly verifying when `hi - lo <= DIRECT_VERIFY_THRESH`.
#[allow(clippy::too_many_arguments)]
fn backtrack_fwd_segment(
    idx: &EbwtIndex,
    fm: &FmHalf,
    pat: &[u8],
    seg_offset_in_read: u32,
    pos: usize,
    lo: u32,
    hi: u32,
    rem_mm: u32,
    min_mm_here: u32,
    read_codes: &[u8],
    read_quals: &[u8],
    is_rc: bool,
    policy: AlignPolicy,
    ref_buf: &mut Vec<u8>,
    out_hits: &mut Vec<Hit>,
    max_collect: usize,
    bts_left: &mut u32,
) {
    if lo >= hi || out_hits.len() >= max_collect {
        return;
    }
    // Fast direct verification when FM range is small enough!
    if hi - lo <= DIRECT_VERIFY_THRESH && (pos == 0 || min_mm_here == 0) {
        let offset_delta = seg_offset_in_read + pos as u32;
        for row in lo..hi {
            let sa_pos = fm.locate(row);
            if sa_pos >= offset_delta {
                let joined_off = sa_pos - offset_delta;
                verify_and_push_hit(
                    idx, joined_off, read_codes, read_quals, is_rc, policy, ref_buf, out_hits,
                );
                if out_hits.len() >= max_collect {
                    return;
                }
            }
        }
        return;
    }
    if pos == 0 {
        // Reached start of segment with > DIRECT_VERIFY_THRESH hits (repetitive region).
        if min_mm_here > 0 {
            return;
        }
        let offset_delta = seg_offset_in_read;
        for row in lo..hi {
            let sa_pos = fm.locate(row);
            if sa_pos >= offset_delta {
                let joined_off = sa_pos - offset_delta;
                let ok = verify_and_push_hit(
                    idx, joined_off, read_codes, read_quals, is_rc, policy, ref_buf, out_hits,
                );
                if out_hits.len() >= max_collect {
                    return;
                }
                if !ok && max_collect != usize::MAX {
                    if *bts_left == 0 {
                        return;
                    }
                    *bts_left -= 1;
                }
            }
        }
        return;
    }
    if pos < min_mm_here as usize {
        return;
    }

    // Fast iterative exact-extension path when no mismatches remain:
    // uses single-base `occ(lo, c)`/`occ(hi, c)` (4x fewer popcounts than `occ4`) and zero recursion.
    if rem_mm == 0 {
        let mut p = pos;
        let mut cur_lo = lo;
        let mut cur_hi = hi;
        while p > 0 && cur_lo < cur_hi {
            p -= 1;
            let c = pat[p];
            if c >= 4 {
                return;
            }
            let f = fm.fchr[c as usize];
            cur_lo = f + fm.occ(cur_lo, c);
            cur_hi = f + fm.occ(cur_hi, c);
        }
        if cur_lo < cur_hi {
            let offset_delta = seg_offset_in_read + p as u32;
            for row in cur_lo..cur_hi {
                let sa_pos = fm.locate(row);
                if sa_pos >= offset_delta {
                    let joined_off = sa_pos - offset_delta;
                    let ok = verify_and_push_hit(
                        idx, joined_off, read_codes, read_quals, is_rc, policy, ref_buf, out_hits,
                    );
                    if out_hits.len() >= max_collect {
                        return;
                    }
                    if p == 0 && !ok && max_collect != usize::MAX && cur_hi - cur_lo > DIRECT_VERIFY_THRESH {
                        if *bts_left == 0 {
                            return;
                        }
                        *bts_left -= 1;
                    }
                }
            }
        }
        return;
    }

    let next_pos = pos - 1;
    let c = pat[next_pos];
    let o_lo = fm.occ4(lo);
    let o_hi = fm.occ4(hi);

    // 1. Try exact match first (if remaining positions can still satisfy min_mm_here)
    if c < 4 && next_pos >= min_mm_here as usize {
        let f = fm.fchr[c as usize];
        let nlo = f + o_lo[c as usize];
        let nhi = f + o_hi[c as usize];
        if nlo < nhi {
            backtrack_fwd_segment(
                idx,
                fm,
                pat,
                seg_offset_in_read,
                next_pos,
                nlo,
                nhi,
                rem_mm,
                min_mm_here,
                read_codes,
                read_quals,
                is_rc,
                policy,
                ref_buf,
                out_hits,
                max_collect,
                bts_left,
            );
            if out_hits.len() >= max_collect {
                return;
            }
        }
    }

    // 2. Try mismatches (bases != c) if rem_mm > 0
    if rem_mm > 0 && *bts_left > 0 {
        for alt in 0u8..4u8 {
            if alt == c {
                continue;
            }
            let f = fm.fchr[alt as usize];
            let nlo = f + o_lo[alt as usize];
            let nhi = f + o_hi[alt as usize];
            if nlo < nhi {
                if *bts_left == 0 {
                    break;
                }
                *bts_left -= 1;
                backtrack_fwd_segment(
                    idx,
                    fm,
                    pat,
                    seg_offset_in_read,
                    next_pos,
                    nlo,
                    nhi,
                    rem_mm - 1,
                    min_mm_here.saturating_sub(1),
                    read_codes,
                    read_quals,
                    is_rc,
                    policy,
                    ref_buf,
                    out_hits,
                    max_collect,
                    bts_left,
                );
                if out_hits.len() >= max_collect {
                    return;
                }
            }
        }
    }
}

/// Same as `backtrack_fwd_segment`, but searching the reverse FM-index (`idx.rev`)
/// on a reversed prefix pattern `rev_pat`, converting located reverse offsets back to
/// forward `joined_off`.
#[allow(clippy::too_many_arguments)]
fn backtrack_rev_segment(
    idx: &EbwtIndex,
    rev_pat: &[u8],
    fwd_sub_start_in_read: u32, // forward offset of start of matched segment in read (win_start + c_start)
    pos: usize,                 // remaining chars in rev_pat[0..pos] (backward in rev_pat = rightward in read!)
    lo: u32,
    hi: u32,
    rem_mm: u32,
    min_mm_here: u32,
    read_codes: &[u8],
    read_quals: &[u8],
    is_rc: bool,
    policy: AlignPolicy,
    ref_buf: &mut Vec<u8>,
    out_hits: &mut Vec<Hit>,
    max_collect: usize,
    bts_left: &mut u32,
) {
    let fm = &idx.rev;
    if lo >= hi || out_hits.len() >= max_collect {
        return;
    }
    let matched_len = (rev_pat.len() - pos) as u32;
    if hi - lo <= DIRECT_VERIFY_THRESH && (pos == 0 || min_mm_here == 0) {
        // Matched substring in rev corresponds to forward [fwd_sub_start_in_read .. fwd_sub_start_in_read + matched_len)
        for row in lo..hi {
            let rev_sa = fm.locate(row);
            if let Some(fwd_sub_joined) = idx.rev_joined_to_fwd_joined(rev_sa, matched_len) {
                if fwd_sub_joined >= fwd_sub_start_in_read {
                    let joined_off = fwd_sub_joined - fwd_sub_start_in_read;
                    verify_and_push_hit(
                        idx, joined_off, read_codes, read_quals, is_rc, policy, ref_buf, out_hits,
                    );
                    if out_hits.len() >= max_collect {
                        return;
                    }
                }
            }
        }
        return;
    }
    if pos == 0 {
        if min_mm_here > 0 {
            return;
        }
        for row in lo..hi {
            let rev_sa = fm.locate(row);
            if let Some(fwd_sub_joined) = idx.rev_joined_to_fwd_joined(rev_sa, matched_len) {
                if fwd_sub_joined >= fwd_sub_start_in_read {
                    let joined_off = fwd_sub_joined - fwd_sub_start_in_read;
                    let ok = verify_and_push_hit(
                        idx, joined_off, read_codes, read_quals, is_rc, policy, ref_buf, out_hits,
                    );
                    if out_hits.len() >= max_collect {
                        return;
                    }
                    if !ok && max_collect != usize::MAX {
                        if *bts_left == 0 {
                            return;
                        }
                        *bts_left -= 1;
                    }
                }
            }
        }
        return;
    }
    if pos < min_mm_here as usize {
        return;
    }

    if rem_mm == 0 {
        let mut p = pos;
        let mut cur_lo = lo;
        let mut cur_hi = hi;
        while p > 0 && cur_lo < cur_hi {
            p -= 1;
            let c = rev_pat[p];
            if c >= 4 {
                return;
            }
            let f = fm.fchr[c as usize];
            cur_lo = f + fm.occ(cur_lo, c);
            cur_hi = f + fm.occ(cur_hi, c);
        }
        if cur_lo < cur_hi {
            let mlen = (rev_pat.len() - p) as u32;
            for row in cur_lo..cur_hi {
                let rev_sa = fm.locate(row);
                if let Some(fwd_sub_joined) = idx.rev_joined_to_fwd_joined(rev_sa, mlen) {
                    if fwd_sub_joined >= fwd_sub_start_in_read {
                        let joined_off = fwd_sub_joined - fwd_sub_start_in_read;
                        let ok = verify_and_push_hit(
                            idx, joined_off, read_codes, read_quals, is_rc, policy, ref_buf, out_hits,
                        );
                        if out_hits.len() >= max_collect {
                            return;
                        }
                        if p == 0 && !ok && max_collect != usize::MAX && cur_hi - cur_lo > DIRECT_VERIFY_THRESH {
                            if *bts_left == 0 {
                                return;
                            }
                            *bts_left -= 1;
                        }
                    }
                }
            }
        }
        return;
    }

    let next_pos = pos - 1;
    let c = rev_pat[next_pos];
    let o_lo = fm.occ4(lo);
    let o_hi = fm.occ4(hi);

    if c < 4 && next_pos >= min_mm_here as usize {
        let f = fm.fchr[c as usize];
        let nlo = f + o_lo[c as usize];
        let nhi = f + o_hi[c as usize];
        if nlo < nhi {
            backtrack_rev_segment(
                idx,
                rev_pat,
                fwd_sub_start_in_read,
                next_pos,
                nlo,
                nhi,
                rem_mm,
                min_mm_here,
                read_codes,
                read_quals,
                is_rc,
                policy,
                ref_buf,
                out_hits,
                max_collect,
                bts_left,
            );
            if out_hits.len() >= max_collect {
                return;
            }
        }
    }

    if rem_mm > 0 && *bts_left > 0 {
        for alt in 0u8..4u8 {
            if alt == c {
                continue;
            }
            let f = fm.fchr[alt as usize];
            let nlo = f + o_lo[alt as usize];
            let nhi = f + o_hi[alt as usize];
            if nlo < nhi {
                if *bts_left == 0 {
                    break;
                }
                *bts_left -= 1;
                backtrack_rev_segment(
                    idx,
                    rev_pat,
                    fwd_sub_start_in_read,
                    next_pos,
                    nlo,
                    nhi,
                    rem_mm - 1,
                    min_mm_here.saturating_sub(1),
                    read_codes,
                    read_quals,
                    is_rc,
                    policy,
                    ref_buf,
                    out_hits,
                    max_collect,
                    bts_left,
                );
                if out_hits.len() >= max_collect {
                    return;
                }
            }
        }
    }
}

/// Fast 1-mismatch search on `seg = win[seg_start..seg_end]` in forward FM-index (`idx.fwd`),
/// exploiting `fast_lo/fast_hi` 2-bit XOR mutations for the trailing `fast_k` bases!
/// For each 1-mm interval `[lo, hi)` found, immediately verifies if `hi - lo <= DIRECT_VERIFY_THRESH`,
/// else extends left through `win[0..seg_start]` with `left_rem_mm` remaining mismatches.
#[allow(clippy::too_many_arguments)]
fn search_1mm_fwd_half(
    idx: &EbwtIndex,
    win: &[u8],
    win_start: usize,
    seg_start: usize,
    seg_end: usize,
    left_rem_mm: u32,
    read_codes: &[u8],
    read_quals: &[u8],
    is_rc: bool,
    policy: AlignPolicy,
    ref_buf: &mut Vec<u8>,
    out_hits: &mut Vec<Hit>,
    max_collect: usize,
    bts_left: &mut u32,
) {
    let fm = &idx.fwd;
    let rpat = &win[seg_start..seg_end];
    let rlen = rpat.len();
    if rlen == 0 || out_hits.len() >= max_collect {
        return;
    }

    // Count ambiguous bases ('N' == 4) in rpat
    let mut ambig_cnt = 0usize;
    let mut ambig_pos = 0usize;
    for (i, &b) in rpat.iter().enumerate() {
        if b >= 4 {
            ambig_cnt += 1;
            ambig_pos = i;
        }
    }
    if ambig_cnt > 1 {
        return;
    }

    let k = fm.fast_k as usize;
    let emit_or_extend = |lo: u32,
                          hi: u32,
                          p: usize,
                          ref_buf: &mut Vec<u8>,
                          out_hits: &mut Vec<Hit>,
                          bts_left: &mut u32| {
        if lo >= hi || out_hits.len() >= max_collect {
            return;
        }
        let mut cur_lo = lo;
        let mut cur_hi = hi;
        let mut pp = p;
        while pp > 0 && cur_lo < cur_hi {
            pp -= 1;
            let c = rpat[pp];
            let f = fm.fchr[c as usize];
            cur_lo = f + fm.occ(cur_lo, c);
            cur_hi = f + fm.occ(cur_hi, c);
        }
        if cur_lo >= cur_hi {
            return;
        }
        if cur_hi - cur_lo <= DIRECT_VERIFY_THRESH || seg_start == 0 {
            let delta = (win_start + seg_start) as u32;
            for row in cur_lo..cur_hi {
                let sa = fm.locate(row);
                if sa >= delta {
                    verify_and_push_hit(
                        idx,
                        sa - delta,
                        read_codes,
                        read_quals,
                        is_rc,
                        policy,
                        ref_buf,
                        out_hits,
                    );
                    if out_hits.len() >= max_collect {
                        return;
                    }
                }
            }
        } else {
            backtrack_fwd_segment(
                idx,
                fm,
                &win[..seg_end],
                win_start as u32,
                seg_start,
                cur_lo,
                cur_hi,
                left_rem_mm,
                0,
                read_codes,
                read_quals,
                is_rc,
                policy,
                ref_buf,
                out_hits,
                max_collect,
                bts_left,
            );
        }
    };

    if rlen >= k && k > 0 {
        let tail_start = rlen - k;
        // Part A: mismatch inside the trailing k-mer [tail_start..rlen) using 1-shot fast_lo/fast_hi!
        let mut tail_ambig = 0usize;
        let mut tail_ambig_pos = 0usize;
        let mut base_code = 0usize;
        for &b in &rpat[tail_start..rlen] {
            if b >= 4 {
                tail_ambig += 1;
                base_code <<= 2;
            } else {
                base_code = (base_code << 2) | (b as usize);
            }
        }
        if tail_ambig == 1 {
            for (j, &b) in rpat[tail_start..rlen].iter().enumerate() {
                if b >= 4 {
                    tail_ambig_pos = tail_start + j;
                    break;
                }
            }
        }
        if ambig_cnt == 0 || (ambig_cnt == 1 && ambig_pos >= tail_start) {
            let (mp_lo, mp_hi) = if tail_ambig == 1 {
                (tail_ambig_pos, tail_ambig_pos + 1)
            } else {
                (tail_start, rlen)
            };
            for (mp, &orig) in rpat.iter().enumerate().take(mp_hi).skip(mp_lo) {
                let shift = 2 * (rlen - 1 - mp);
                let cleared = base_code & !(3usize << shift);
                for alt in 0u8..4u8 {
                    if alt == orig {
                        continue;
                    }
                    let code = cleared | ((alt as usize) << shift);
                    let lo = unsafe { *fm.fast_lo.get_unchecked(code) };
                    let hi = unsafe { *fm.fast_hi.get_unchecked(code) };
                    if lo < hi {
                        emit_or_extend(lo, hi, tail_start, ref_buf, out_hits, bts_left);
                        if out_hits.len() >= max_collect {
                            return;
                        }
                    }
                }
            }
        }

        // Part B: mismatch strictly to the left of tail_start ([0..tail_start)), starting from exact tail k-mer!
        if tail_ambig == 0 && tail_start > 0 {
            let mut cur_lo = unsafe { *fm.fast_lo.get_unchecked(base_code) };
            let mut cur_hi = unsafe { *fm.fast_hi.get_unchecked(base_code) };
            for mp in (0..tail_start).rev() {
                if cur_lo >= cur_hi {
                    break;
                }
                let orig = rpat[mp];
                let o_lo = fm.occ4(cur_lo);
                let o_hi = fm.occ4(cur_hi);
                if ambig_cnt == 0 || mp == ambig_pos {
                    for alt in 0u8..4u8 {
                        if alt == orig {
                            continue;
                        }
                        let f = fm.fchr[alt as usize];
                        let lo = f + o_lo[alt as usize];
                        let hi = f + o_hi[alt as usize];
                        if lo < hi {
                            emit_or_extend(lo, hi, mp, ref_buf, out_hits, bts_left);
                            if out_hits.len() >= max_collect {
                                return;
                            }
                        }
                    }
                }
                if orig < 4 {
                    let f = fm.fchr[orig as usize];
                    cur_lo = f + o_lo[orig as usize];
                    cur_hi = f + o_hi[orig as usize];
                } else {
                    break;
                }
            }
        }
    } else {
        // rlen < k fallback: direct backward walk
        let mut cur_lo = 0u32;
        let mut cur_hi = fm.bwt_len;
        for mp in (0..rlen).rev() {
            if cur_lo >= cur_hi {
                break;
            }
            let orig = rpat[mp];
            let o_lo = fm.occ4(cur_lo);
            let o_hi = fm.occ4(cur_hi);
            if ambig_cnt == 0 || mp == ambig_pos {
                for alt in 0u8..4u8 {
                    if alt == orig {
                        continue;
                    }
                    let f = fm.fchr[alt as usize];
                    let lo = f + o_lo[alt as usize];
                    let hi = f + o_hi[alt as usize];
                    if lo < hi {
                        emit_or_extend(lo, hi, mp, ref_buf, out_hits, bts_left);
                        if out_hits.len() >= max_collect {
                            return;
                        }
                    }
                }
            }
            if orig < 4 {
                let f = fm.fchr[orig as usize];
                cur_lo = f + o_lo[orig as usize];
                cur_hi = f + o_hi[orig as usize];
            } else {
                break;
            }
        }
    }
}

/// Fast 1-mismatch search on `rev(win[0..seg_end])` in reverse FM-index (`idx.rev`),
/// exploiting `rev.fast_lo/fast_hi` 2-bit XOR mutations for the trailing `fast_k` bases!
#[allow(clippy::too_many_arguments)]
fn search_1mm_rev_half(
    idx: &EbwtIndex,
    win: &[u8],
    win_start: usize,
    seg_end: usize,
    right_rem_mm: u32,
    read_codes: &[u8],
    read_quals: &[u8],
    is_rc: bool,
    policy: AlignPolicy,
    rev_pat: &mut Vec<u8>,
    ref_buf: &mut Vec<u8>,
    out_hits: &mut Vec<Hit>,
    max_collect: usize,
    bts_left: &mut u32,
) {
    let fm = &idx.rev;
    let wlen = win.len();
    if seg_end == 0 || out_hits.len() >= max_collect {
        return;
    }
    rev_pat.clear();
    rev_pat.extend(win.iter().rev().copied());
    // rev(win[0..seg_end]) sits at rev_pat[wlen - seg_end .. wlen]
    let rev_seg_start = wlen - seg_end;
    let rpat = &rev_pat[rev_seg_start..wlen];
    let rlen = seg_end;

    let mut ambig_cnt = 0usize;
    let mut ambig_pos = 0usize;
    for (i, &b) in rpat.iter().enumerate() {
        if b >= 4 {
            ambig_cnt += 1;
            ambig_pos = i;
        }
    }
    if ambig_cnt > 1 {
        return;
    }

    let k = fm.fast_k as usize;
    let emit_or_extend = |lo: u32,
                          hi: u32,
                          ref_buf: &mut Vec<u8>,
                          out_hits: &mut Vec<Hit>,
                          bts_left: &mut u32| {
        if lo >= hi || out_hits.len() >= max_collect {
            return;
        }
        if hi - lo <= DIRECT_VERIFY_THRESH || rev_seg_start == 0 {
            let fwd_sub_start = win_start as u32;
            for row in lo..hi {
                let rev_sa = fm.locate(row);
                if let Some(fwd_sub_joined) = idx.rev_joined_to_fwd_joined(rev_sa, rlen as u32) {
                    if fwd_sub_joined >= fwd_sub_start {
                        verify_and_push_hit(
                            idx,
                            fwd_sub_joined - fwd_sub_start,
                            read_codes,
                            read_quals,
                            is_rc,
                            policy,
                            ref_buf,
                            out_hits,
                        );
                        if out_hits.len() >= max_collect {
                            return;
                        }
                    }
                }
            }
        } else {
            backtrack_rev_segment(
                idx,
                rev_pat,
                win_start as u32,
                rev_seg_start,
                lo,
                hi,
                right_rem_mm,
                0,
                read_codes,
                read_quals,
                is_rc,
                policy,
                ref_buf,
                out_hits,
                max_collect,
                bts_left,
            );
        }
    };

    if rlen >= k && k > 0 {
        let tail_start = rlen - k;
        let mut tail_ambig = 0usize;
        let mut tail_ambig_pos = 0usize;
        let mut base_code = 0usize;
        for &b in &rpat[tail_start..rlen] {
            if b >= 4 {
                tail_ambig += 1;
                base_code <<= 2;
            } else {
                base_code = (base_code << 2) | (b as usize);
            }
        }
        if tail_ambig == 1 {
            for (j, &b) in rpat[tail_start..rlen].iter().enumerate() {
                if b >= 4 {
                    tail_ambig_pos = tail_start + j;
                    break;
                }
            }
        }
        if ambig_cnt == 0 || (ambig_cnt == 1 && ambig_pos >= tail_start) {
            let (mp_lo, mp_hi) = if tail_ambig == 1 {
                (tail_ambig_pos, tail_ambig_pos + 1)
            } else {
                (tail_start, rlen)
            };
            for (mp, &orig) in rpat.iter().enumerate().take(mp_hi).skip(mp_lo) {
                let shift = 2 * (rlen - 1 - mp);
                let cleared = base_code & !(3usize << shift);
                for alt in 0u8..4u8 {
                    if alt == orig {
                        continue;
                    }
                    let code = cleared | ((alt as usize) << shift);
                    let mut lo = unsafe { *fm.fast_lo.get_unchecked(code) };
                    let mut hi = unsafe { *fm.fast_hi.get_unchecked(code) };
                    let mut p = tail_start;
                    while p > 0 && lo < hi {
                        p -= 1;
                        let c = rpat[p];
                        let f = fm.fchr[c as usize];
                        lo = f + fm.occ(lo, c);
                        hi = f + fm.occ(hi, c);
                    }
                    if lo < hi {
                        emit_or_extend(lo, hi, ref_buf, out_hits, bts_left);
                        if out_hits.len() >= max_collect {
                            return;
                        }
                    }
                }
            }
        }
        if tail_ambig == 0 && tail_start > 0 {
            let mut cur_lo = unsafe { *fm.fast_lo.get_unchecked(base_code) };
            let mut cur_hi = unsafe { *fm.fast_hi.get_unchecked(base_code) };
            for mp in (0..tail_start).rev() {
                if cur_lo >= cur_hi {
                    break;
                }
                let orig = rpat[mp];
                let o_lo = fm.occ4(cur_lo);
                let o_hi = fm.occ4(cur_hi);
                if ambig_cnt == 0 || mp == ambig_pos {
                    for alt in 0u8..4u8 {
                        if alt == orig {
                            continue;
                        }
                        let f = fm.fchr[alt as usize];
                        let mut lo = f + o_lo[alt as usize];
                        let mut hi = f + o_hi[alt as usize];
                        let mut p = mp;
                        while p > 0 && lo < hi {
                            p -= 1;
                            let c = rpat[p];
                            let f2 = fm.fchr[c as usize];
                            lo = f2 + fm.occ(lo, c);
                            hi = f2 + fm.occ(hi, c);
                        }
                        if lo < hi {
                            emit_or_extend(lo, hi, ref_buf, out_hits, bts_left);
                            if out_hits.len() >= max_collect {
                                return;
                            }
                        }
                    }
                }
                if orig < 4 {
                    let f = fm.fchr[orig as usize];
                    cur_lo = f + o_lo[orig as usize];
                    cur_hi = f + o_hi[orig as usize];
                } else {
                    break;
                }
            }
        }
    } else {
        let mut cur_lo = 0u32;
        let mut cur_hi = fm.bwt_len;
        for mp in (0..rlen).rev() {
            if cur_lo >= cur_hi {
                break;
            }
            let orig = rpat[mp];
            let o_lo = fm.occ4(cur_lo);
            let o_hi = fm.occ4(cur_hi);
            if ambig_cnt == 0 || mp == ambig_pos {
                for alt in 0u8..4u8 {
                    if alt == orig {
                        continue;
                    }
                    let f = fm.fchr[alt as usize];
                    let mut lo = f + o_lo[alt as usize];
                    let mut hi = f + o_hi[alt as usize];
                    let mut p = mp;
                    while p > 0 && lo < hi {
                        p -= 1;
                        let c = rpat[p];
                        let f2 = fm.fchr[c as usize];
                        lo = f2 + fm.occ(lo, c);
                        hi = f2 + fm.occ(hi, c);
                    }
                    if lo < hi {
                        emit_or_extend(lo, hi, ref_buf, out_hits, bts_left);
                        if out_hits.len() >= max_collect {
                            return;
                        }
                    }
                }
            }
            if orig < 4 {
                let f = fm.fchr[orig as usize];
                cur_lo = f + o_lo[orig as usize];
                cur_hi = f + o_hi[orig as usize];
            } else {
                break;
            }
        }
    }
}

/// Exact pigeonhole search on a single strand (`read_codes`, length `L`) within target window
/// `win = [win_start .. win_end)` (full read for `-v`, or seed for `-n`) allowing up to `max_mm`
/// mismatches inside `win`.
#[allow(clippy::too_many_arguments)]
fn search_strand_pigeonhole(
    idx: &EbwtIndex,
    read_codes: &[u8],
    read_quals: &[u8],
    is_rc: bool,
    policy: AlignPolicy,
    win_start: usize,
    win_end: usize,
    max_mm: u32,
    max_collect: usize,
    maxbts: u32,
    skip_exact: bool,
    rev_pat: &mut Vec<u8>,
    ref_buf: &mut Vec<u8>,
    out_hits: &mut Vec<Hit>,
) {
    let win = &read_codes[win_start..win_end];
    let wlen = win.len();
    if wlen == 0 {
        return;
    }

    // 0-mismatch fast path (exact match on entire window!)
    if !skip_exact {
        let (lo0, hi0) = idx.fwd.exact_range(win);
        if lo0 < hi0 {
            let ws = win_start as u32;
            for row in lo0..hi0 {
                let sa = idx.fwd.locate(row);
                if sa >= ws {
                    verify_and_push_hit(
                        idx,
                        sa - ws,
                        read_codes,
                        read_quals,
                        is_rc,
                        policy,
                        ref_buf,
                        out_hits,
                    );
                    if out_hits.len() >= max_collect {
                        return;
                    }
                }
            }
        }
    }
    if max_mm == 0 {
        return;
    }

    let mut bts = if max_collect == usize::MAX {
        u32::MAX
    } else {
        maxbts
    };

    // Fast 2-Half Bowtie algorithm when chunk size under (max_mm+1)-way split would be < 14bp!
    // Avoids short 9-mer repeat explosion on 28bp Maq seeds (-n 2 / -n 3) and short reads:
    //   - max_mm == 2: exact Right (fwd) + exact Left (rev) + 1-mm Right (fwd) -> 100% complete!
    //   - max_mm == 3: exact Right + exact Left + 1-mm Right (fwd) + 1-mm Left (rev) -> 100% complete!
    if (max_mm == 2 && wlen < 42) || (max_mm == 3 && wlen < 56) {
        let mid = wlen / 2;
        // 1. Exact Right half [mid..wlen) -> fwd FM
        {
            let (lo, hi, mo) = idx.fwd.exact_range_fast(&win[mid..wlen]);
            if lo < hi {
                if mo > 0 {
                    let delta = (win_start + mid + mo) as u32;
                    let sa = idx.fwd.locate(lo);
                    if sa >= delta {
                        verify_and_push_hit(idx, sa - delta, read_codes, read_quals, is_rc, policy, ref_buf, out_hits);
                    }
                } else {
                    backtrack_fwd_segment(
                        idx,
                        &idx.fwd,
                        win,
                        win_start as u32,
                        mid,
                        lo,
                        hi,
                        max_mm,
                        0,
                        read_codes,
                        read_quals,
                        is_rc,
                        policy,
                        ref_buf,
                        out_hits,
                        max_collect,
                        &mut bts,
                    );
                }
                if out_hits.len() >= max_collect {
                    return;
                }
            }
        }
        // 2. Exact Left half [0..mid) -> rev FM
        {
            rev_pat.clear();
            rev_pat.extend(win.iter().rev().copied());
            let rcs = wlen - mid;
            let (lo, hi, mo) = idx.rev.exact_range_fast(&rev_pat[rcs..wlen]);
            if lo < hi {
                if mo > 0 {
                    let mlen = (mid - mo) as u32;
                    let rev_sa = idx.rev.locate(lo);
                    if let Some(fj) = idx.rev_joined_to_fwd_joined(rev_sa, mlen) {
                        if fj >= win_start as u32 {
                            verify_and_push_hit(idx, fj - win_start as u32, read_codes, read_quals, is_rc, policy, ref_buf, out_hits);
                        }
                    }
                } else {
                    backtrack_rev_segment(
                        idx,
                        rev_pat,
                        win_start as u32,
                        rcs,
                        lo,
                        hi,
                        max_mm,
                        0,
                        read_codes,
                        read_quals,
                        is_rc,
                        policy,
                        ref_buf,
                        out_hits,
                        max_collect,
                        &mut bts,
                    );
                }
                if out_hits.len() >= max_collect {
                    return;
                }
            }
        }
        // 3. 1-mm in Right half [mid..wlen) -> fwd FM (covers (1,1) for max_mm=2, and (<=2,1) for max_mm=3)
        search_1mm_fwd_half(
            idx,
            win,
            win_start,
            mid,
            wlen,
            max_mm - 1,
            read_codes,
            read_quals,
            is_rc,
            policy,
            ref_buf,
            out_hits,
            max_collect,
            &mut bts,
        );
        if out_hits.len() >= max_collect || max_mm == 2 {
            return;
        }
        // 4. For max_mm == 3: 1-mm in Left half [0..mid) -> rev FM (covers (1,2))
        search_1mm_rev_half(
            idx,
            win,
            win_start,
            mid,
            max_mm - 1,
            read_codes,
            read_quals,
            is_rc,
            policy,
            rev_pat,
            ref_buf,
            out_hits,
            max_collect,
            &mut bts,
        );
        return;
    }

    // Standard (max_mm + 1)-part pigeonhole when each chunk is >= 14bp (e.g., 50bp/100bp -v 1/2/3).
    let parts = (max_mm + 1) as usize;
    if wlen < parts {
        backtrack_fwd_segment(
            idx,
            &idx.fwd,
            win,
            win_start as u32,
            wlen,
            0,
            idx.fwd.bwt_len,
            max_mm,
            0,
            read_codes,
            read_quals,
            is_rc,
            policy,
            ref_buf,
            out_hits,
            max_collect,
            &mut bts,
        );
        return;
    }

    let mut bounds = [0usize; 5];
    for (p, slot) in bounds.iter_mut().enumerate().take(parts + 1) {
        *slot = (p * wlen) / parts;
    }

    // 1. Rightmost exact chunk -> forward FM-index, extend left across [0..bounds[parts-1])
    {
        let c_start = bounds[parts - 1];
        let (lo, hi, mo) = idx.fwd.exact_range_fast(&win[c_start..wlen]);
        if lo < hi {
            if mo > 0 {
                let delta = (win_start + c_start + mo) as u32;
                let sa = idx.fwd.locate(lo);
                if sa >= delta {
                    verify_and_push_hit(idx, sa - delta, read_codes, read_quals, is_rc, policy, ref_buf, out_hits);
                }
            } else {
                backtrack_fwd_segment(
                    idx,
                    &idx.fwd,
                    win,
                    win_start as u32,
                    c_start,
                    lo,
                    hi,
                    max_mm,
                    0,
                    read_codes,
                    read_quals,
                    is_rc,
                    policy,
                    ref_buf,
                    out_hits,
                    max_collect,
                    &mut bts,
                );
            }
            if out_hits.len() >= max_collect {
                return;
            }
        }
    }

    // 2. Leftmost exact chunk -> reverse FM-index, extend right across [bounds[1]..wlen)
    {
        let c_end = bounds[1];
        rev_pat.clear();
        rev_pat.extend(win.iter().rev().copied());
        let rev_c_start = wlen - c_end;
        let (lo, hi, mo) = idx.rev.exact_range_fast(&rev_pat[rev_c_start..wlen]);
        if lo < hi {
            if mo > 0 {
                let mlen = (c_end - mo) as u32;
                let rev_sa = idx.rev.locate(lo);
                if let Some(fj) = idx.rev_joined_to_fwd_joined(rev_sa, mlen) {
                    if fj >= win_start as u32 {
                        verify_and_push_hit(idx, fj - win_start as u32, read_codes, read_quals, is_rc, policy, ref_buf, out_hits);
                    }
                }
            } else {
                backtrack_rev_segment(
                    idx,
                    rev_pat,
                    win_start as u32,
                    rev_c_start,
                    lo,
                    hi,
                    max_mm,
                    0,
                    read_codes,
                    read_quals,
                    is_rc,
                    policy,
                    ref_buf,
                    out_hits,
                    max_collect,
                    &mut bts,
                );
            }
            if out_hits.len() >= max_collect {
                return;
            }
        }
    }

    // 3. Interior exact chunks (for max_mm >= 2: parts == 3 or 4)
    for p in 1..(parts - 1) {
        let c_start = bounds[p];
        let c_end = bounds[p + 1];
        let left_len = c_start;
        let right_len = wlen - c_end;
        let side_max_mm = max_mm - 1;
        if left_len >= right_len {
            let (lo, hi, mo) = idx.fwd.exact_range_fast(&win[c_start..c_end]);
            if lo < hi {
                if mo > 0 {
                    let delta = (win_start + c_start + mo) as u32;
                    let sa = idx.fwd.locate(lo);
                    if sa >= delta {
                        verify_and_push_hit(idx, sa - delta, read_codes, read_quals, is_rc, policy, ref_buf, out_hits);
                    }
                } else {
                    backtrack_fwd_segment(
                        idx,
                        &idx.fwd,
                        &win[..c_end],
                        win_start as u32,
                        c_start,
                        lo,
                        hi,
                        side_max_mm,
                        0,
                        read_codes,
                        read_quals,
                        is_rc,
                        policy,
                        ref_buf,
                        out_hits,
                        max_collect,
                        &mut bts,
                    );
                }
            }
        } else {
            rev_pat.clear();
            rev_pat.extend(win[c_start..wlen].iter().rev().copied());
            let exact_len = c_end - c_start;
            let rev_c_start = rev_pat.len() - exact_len;
            let (lo, hi, mo) = idx.rev.exact_range_fast(&rev_pat[rev_c_start..]);
            if lo < hi {
                if mo > 0 {
                    let mlen = (exact_len - mo) as u32;
                    let rev_sa = idx.rev.locate(lo);
                    if let Some(fj) = idx.rev_joined_to_fwd_joined(rev_sa, mlen) {
                        let fs = (win_start + c_start) as u32;
                        if fj >= fs {
                            verify_and_push_hit(idx, fj - fs, read_codes, read_quals, is_rc, policy, ref_buf, out_hits);
                        }
                    }
                } else {
                    backtrack_rev_segment(
                        idx,
                        rev_pat,
                        (win_start + c_start) as u32,
                        rev_c_start,
                        lo,
                        hi,
                        side_max_mm,
                        0,
                        read_codes,
                        read_quals,
                        is_rc,
                        policy,
                        ref_buf,
                        out_hits,
                        max_collect,
                        &mut bts,
                    );
                }
            }
        }
        if out_hits.len() >= max_collect {
            return;
        }
    }
}

/// Deterministic sort & deduplicate hits in place without allocating a new `Vec<Hit>`.
/// Ordering for `--best`: `(stratum, qual_sum, total_mms, ref_idx, ref_off, is_rc)`.
pub fn finalize_single_hits_reuse(
    hits: &mut Vec<Hit>,
    args: &AlignArgs,
    read_id: u64,
) -> OutcomeTag {
    if hits.is_empty() {
        return OutcomeTag::Unaligned;
    }
    hits.sort_unstable_by_key(|h| (h.ref_idx, h.ref_off, h.is_rc));
    hits.dedup_by_key(|h| (h.ref_idx, h.ref_off, h.is_rc));

    hits.sort_unstable_by_key(|h| (h.seed_mms, h.qual_sum, h.total_mms, h.ref_idx, h.ref_off, h.is_rc));

    let best_stratum = hits[0].seed_mms;
    let in_best_stratum = hits.iter().filter(|h| h.seed_mms == best_stratum).count() as u32;

    if args.strata {
        hits.retain(|h| h.seed_mms == best_stratum);
    }

    let check_count = if args.strata {
        in_best_stratum
    } else {
        hits.len() as u32
    };
    if let Some(m) = args.max_report_m {
        if check_count > m {
            hits.clear();
            return OutcomeTag::MaxSuppressed;
        }
    }
    if let Some(m) = args.max_report_cap_m {
        if check_count > m {
            let pick = (read_id as usize) % (in_best_stratum as usize).max(1);
            let h = hits[pick];
            hits.clear();
            hits.push(h);
            return OutcomeTag::Aligned(in_best_stratum);
        }
    }

    let limit = if args.report_all {
        hits.len()
    } else {
        (args.report_k as usize).min(hits.len())
    };
    hits.truncate(limit);
    let other = in_best_stratum.saturating_sub(1);
    OutcomeTag::Aligned(other)
}

pub fn finalize_single_hits(
    hits: &mut Vec<Hit>,
    args: &AlignArgs,
    read_id: u64,
) -> ReadOutcome {
    match finalize_single_hits_reuse(hits, args, read_id) {
        OutcomeTag::Aligned(other) => ReadOutcome::Aligned(hits.clone(), other),
        OutcomeTag::Unaligned => ReadOutcome::Unaligned,
        OutcomeTag::MaxSuppressed => ReadOutcome::MaxSuppressed,
    }
}

/// Zero-allocation slice-based single-end alignment leaving reported hits in `sc.hits`.
pub fn align_single_slices_reuse(
    idx: &EbwtIndex,
    seq: &[u8],
    qual_ascii: &[u8],
    qual_offset: u8,
    read_id: u64,
    args: &AlignArgs,
    sc: &mut AlignScratch,
) -> OutcomeTag {
    let n = seq.len();
    if n == 0 {
        sc.hits.clear();
        return OutcomeTag::Unaligned;
    }
    let ambig = prepare_read_slices(
        seq,
        qual_ascii,
        qual_offset,
        args.policy,
        &mut sc.fwd_codes,
        &mut sc.rc_codes,
        &mut sc.fwd_quals,
        &mut sc.rc_quals,
    );
    align_single_prepared_reuse(idx, n, ambig, read_id, args, sc)
}

/// Zero-allocation slice-based single-end alignment (for FlatFastqChunk hot path).
pub fn align_single_slices(
    idx: &EbwtIndex,
    seq: &[u8],
    qual_ascii: &[u8],
    qual_offset: u8,
    read_id: u64,
    args: &AlignArgs,
    sc: &mut AlignScratch,
) -> ReadOutcome {
    match align_single_slices_reuse(idx, seq, qual_ascii, qual_offset, read_id, args, sc) {
        OutcomeTag::Aligned(other) => ReadOutcome::Aligned(sc.hits.clone(), other),
        OutcomeTag::Unaligned => ReadOutcome::Unaligned,
        OutcomeTag::MaxSuppressed => ReadOutcome::MaxSuppressed,
    }
}

/// Align a single-end read on CPU without allocating a per-read outcome Vec (hits in `sc.hits`).
pub fn align_single_cpu_reuse(
    idx: &EbwtIndex,
    rec: &ReadRecord,
    args: &AlignArgs,
    sc: &mut AlignScratch,
) -> OutcomeTag {
    let n = rec.seq.len();
    if n == 0 {
        sc.hits.clear();
        return OutcomeTag::Unaligned;
    }
    let ambig = prepare_read(
        rec,
        args.policy,
        &mut sc.fwd_codes,
        &mut sc.rc_codes,
        &mut sc.fwd_quals,
        &mut sc.rc_quals,
    );
    align_single_prepared_reuse(idx, n, ambig, rec.id, args, sc)
}

/// Align a single-end read on CPU using exact stratum-ordered bidirectional pigeonhole search.
pub fn align_single_cpu(
    idx: &EbwtIndex,
    rec: &ReadRecord,
    args: &AlignArgs,
    sc: &mut AlignScratch,
) -> ReadOutcome {
    match align_single_cpu_reuse(idx, rec, args, sc) {
        OutcomeTag::Aligned(other) => ReadOutcome::Aligned(sc.hits.clone(), other),
        OutcomeTag::Unaligned => ReadOutcome::Unaligned,
        OutcomeTag::MaxSuppressed => ReadOutcome::MaxSuppressed,
    }
}

fn align_single_prepared_reuse(
    idx: &EbwtIndex,
    n: usize,
    ambig: u32,
    read_id: u64,
    args: &AlignArgs,
    sc: &mut AlignScratch,
) -> OutcomeTag {
    let (max_mm, seed_len) = match args.policy {
        AlignPolicy::EndToEnd(v) => {
            if ambig > v {
                sc.hits.clear();
                return OutcomeTag::Unaligned;
            }
            (v, n)
        }
        AlignPolicy::MaqSeed {
            seed_mms, seed_len, ..
        } => {
            let sl = (seed_len as usize).min(n);
            let seed_ambig = sc.fwd_codes[..sl].iter().filter(|&&c| c >= 4).count() as u32;
            if seed_ambig > seed_mms {
                sc.hits.clear();
                return OutcomeTag::Unaligned;
            }
            (seed_mms, sl)
        }
    };

    sc.hits.clear();

    let max_collect = if args.report_all {
        usize::MAX
    } else if let Some(m) = args.max_report_m.or(args.max_report_cap_m) {
        ((m as usize) + 8) * 6
    } else {
        ((args.report_k as usize) + 8) * 6
    };

    // Fast path: try exact (0-mismatch) on both strands first!
    // Because `--best` orders by `(seed_mms, qual_sum)`, ANY stratum-0 hit strictly beats every
    // stratum-1/2/3 hit regardless of tail quality sum!
    let mut exact_found = false;
    let exact_cap = if args.report_all {
        u32::MAX
    } else if args.max_report_m.is_some() || args.max_report_cap_m.is_some() || args.best {
        (args.maxbts.max(256)).max(max_collect as u32)
    } else {
        (max_collect as u32).max(64)
    };
    if !args.nofw {
        let win = &sc.fwd_codes[..seed_len];
        let (lo, hi, mo) = idx.fwd.exact_range_fast(win);
        if lo < hi {
            if mo > 0 {
                let sa = idx.fwd.locate(lo);
                if sa >= mo as u32 {
                    verify_and_push_hit(
                        idx,
                        sa - mo as u32,
                        &sc.fwd_codes,
                        &sc.fwd_quals,
                        false,
                        args.policy,
                        &mut sc.ref_buf,
                        &mut sc.hits,
                    );
                }
            } else {
                let cap = (hi - lo).min(exact_cap);
                for row in lo..(lo + cap) {
                    let sa = idx.fwd.locate(row);
                    verify_and_push_hit(
                        idx,
                        sa,
                        &sc.fwd_codes,
                        &sc.fwd_quals,
                        false,
                        args.policy,
                        &mut sc.ref_buf,
                        &mut sc.hits,
                    );
                    if sc.hits.len() >= max_collect {
                        break;
                    }
                }
            }
        }
    }
    if !args.norc {
        let win = &sc.rc_codes[(n - seed_len)..n];
        let (lo, hi, mo) = idx.fwd.exact_range_fast(win);
        if lo < hi {
            let ws = (n - seed_len) as u32;
            if mo > 0 {
                let delta = ws + mo as u32;
                let sa = idx.fwd.locate(lo);
                if sa >= delta {
                    verify_and_push_hit(
                        idx,
                        sa - delta,
                        &sc.rc_codes,
                        &sc.rc_quals,
                        true,
                        args.policy,
                        &mut sc.ref_buf,
                        &mut sc.hits,
                    );
                }
            } else {
                let cap = (hi - lo).min(exact_cap);
                for row in lo..(lo + cap) {
                    let sa = idx.fwd.locate(row);
                    if sa >= ws {
                        verify_and_push_hit(
                            idx,
                            sa - ws,
                            &sc.rc_codes,
                            &sc.rc_quals,
                            true,
                            args.policy,
                            &mut sc.ref_buf,
                            &mut sc.hits,
                        );
                        if sc.hits.len() >= max_collect {
                            break;
                        }
                    }
                }
            }
        }
    }
    if !sc.hits.is_empty() {
        exact_found = true;
    }

    // Can we skip mismatch search?
    // Yes if max_mm == 0, OR if exact_found AND (we only need best stratum / -k 1 without -a / -m non-strata)!
    let skip_mm = max_mm == 0
        || (exact_found
            && !args.report_all
            && (args.strata || (args.max_report_m.is_none() && args.max_report_cap_m.is_none()))
            && sc.hits.len() >= args.report_k as usize);

    if !skip_mm {
        let progressive = !args.report_all
            && (args.strata || (args.max_report_m.is_none() && args.max_report_cap_m.is_none()));
        if progressive && max_mm == 2 && seed_len < 42 {
            // Single-pass 2-Half for 28bp Maq seeds:
            // Pass A: exact Right + exact Left with rem_mm=2 (finds ALL (1,0), (0,1), (2,0), (0,2)).
            // If any stratum-1 hit is found, skip 1-mm Right half completely!
            let mid = seed_len / 2;
            let mut bts = args.maxbts;
            if !args.nofw {
                let win = &sc.fwd_codes[..seed_len];
                let (lo, hi, mo) = idx.fwd.exact_range_fast(&win[mid..seed_len]);
                if lo < hi {
                    if mo > 0 {
                        let delta = (mid + mo) as u32;
                        let sa = idx.fwd.locate(lo);
                        if sa >= delta {
                            verify_and_push_hit(idx, sa - delta, &sc.fwd_codes, &sc.fwd_quals, false, args.policy, &mut sc.ref_buf, &mut sc.hits);
                        }
                    } else {
                        backtrack_fwd_segment(idx, &idx.fwd, win, 0, mid, lo, hi, 2, 0, &sc.fwd_codes, &sc.fwd_quals, false, args.policy, &mut sc.ref_buf, &mut sc.hits, max_collect, &mut bts);
                    }
                }
                sc.rev_pat.clear();
                sc.rev_pat.extend(win.iter().rev().copied());
                let rcs = seed_len - mid;
                let (lo, hi, mo) = idx.rev.exact_range_fast(&sc.rev_pat[rcs..seed_len]);
                if lo < hi {
                    if mo > 0 {
                        let mlen = (mid - mo) as u32;
                        let rev_sa = idx.rev.locate(lo);
                        if let Some(fj) = idx.rev_joined_to_fwd_joined(rev_sa, mlen) {
                            verify_and_push_hit(idx, fj, &sc.fwd_codes, &sc.fwd_quals, false, args.policy, &mut sc.ref_buf, &mut sc.hits);
                        }
                    } else {
                        backtrack_rev_segment(idx, &sc.rev_pat, 0, rcs, lo, hi, 2, 0, &sc.fwd_codes, &sc.fwd_quals, false, args.policy, &mut sc.ref_buf, &mut sc.hits, max_collect, &mut bts);
                    }
                }
            }
            if !args.norc {
                let ws = n - seed_len;
                let win = &sc.rc_codes[ws..n];
                let (lo, hi, mo) = idx.fwd.exact_range_fast(&win[mid..seed_len]);
                if lo < hi {
                    if mo > 0 {
                        let delta = (ws + mid + mo) as u32;
                        let sa = idx.fwd.locate(lo);
                        if sa >= delta {
                            verify_and_push_hit(idx, sa - delta, &sc.rc_codes, &sc.rc_quals, true, args.policy, &mut sc.ref_buf, &mut sc.hits);
                        }
                    } else {
                        backtrack_fwd_segment(idx, &idx.fwd, win, ws as u32, mid, lo, hi, 2, 0, &sc.rc_codes, &sc.rc_quals, true, args.policy, &mut sc.ref_buf, &mut sc.hits, max_collect, &mut bts);
                    }
                }
                sc.rev_pat.clear();
                sc.rev_pat.extend(win.iter().rev().copied());
                let rcs = seed_len - mid;
                let (lo, hi, mo) = idx.rev.exact_range_fast(&sc.rev_pat[rcs..seed_len]);
                if lo < hi {
                    if mo > 0 {
                        let mlen = (mid - mo) as u32;
                        let rev_sa = idx.rev.locate(lo);
                        if let Some(fj) = idx.rev_joined_to_fwd_joined(rev_sa, mlen) {
                            if fj >= ws as u32 {
                                verify_and_push_hit(idx, fj - ws as u32, &sc.rc_codes, &sc.rc_quals, true, args.policy, &mut sc.ref_buf, &mut sc.hits);
                            }
                        }
                    } else {
                        backtrack_rev_segment(idx, &sc.rev_pat, ws as u32, rcs, lo, hi, 2, 0, &sc.rc_codes, &sc.rc_quals, true, args.policy, &mut sc.ref_buf, &mut sc.hits, max_collect, &mut bts);
                    }
                }
            }
            let have_stratum1 = sc.hits.iter().filter(|h| h.seed_mms <= 1).count() >= args.report_k as usize;
            let have_enough_nonbest = !args.best && sc.hits.len() >= args.report_k as usize;
            if !have_stratum1 && !have_enough_nonbest {
                if !args.nofw {
                    search_1mm_fwd_half(idx, &sc.fwd_codes[..seed_len], 0, mid, seed_len, 1, &sc.fwd_codes, &sc.fwd_quals, false, args.policy, &mut sc.ref_buf, &mut sc.hits, max_collect, &mut bts);
                }
                if !args.norc {
                    let ws = n - seed_len;
                    search_1mm_fwd_half(idx, &sc.rc_codes[ws..n], ws, mid, seed_len, 1, &sc.rc_codes, &sc.rc_quals, true, args.policy, &mut sc.ref_buf, &mut sc.hits, max_collect, &mut bts);
                }
            }
        } else if progressive && max_mm >= 2 {
            for cur_mm in 1..=max_mm {
                if !args.nofw {
                    search_strand_pigeonhole(
                        idx,
                        &sc.fwd_codes,
                        &sc.fwd_quals,
                        false,
                        args.policy,
                        0,
                        seed_len,
                        cur_mm,
                        max_collect,
                        args.maxbts,
                        true,
                        &mut sc.rev_pat,
                        &mut sc.ref_buf,
                        &mut sc.hits,
                    );
                }
                if !args.norc {
                    search_strand_pigeonhole(
                        idx,
                        &sc.rc_codes,
                        &sc.rc_quals,
                        true,
                        args.policy,
                        n - seed_len,
                        n,
                        cur_mm,
                        max_collect,
                        args.maxbts,
                        true,
                        &mut sc.rev_pat,
                        &mut sc.ref_buf,
                        &mut sc.hits,
                    );
                }
                let have_cur_stratum = sc
                    .hits
                    .iter()
                    .filter(|h| h.seed_mms <= cur_mm as u8)
                    .count()
                    >= args.report_k as usize;
                if have_cur_stratum {
                    break;
                }
            }
        } else {
            if !args.nofw {
                search_strand_pigeonhole(
                    idx,
                    &sc.fwd_codes,
                    &sc.fwd_quals,
                    false,
                    args.policy,
                    0,
                    seed_len,
                    max_mm,
                    max_collect,
                    args.maxbts,
                    true,
                    &mut sc.rev_pat,
                    &mut sc.ref_buf,
                    &mut sc.hits,
                );
            }
            if !args.norc {
                search_strand_pigeonhole(
                    idx,
                    &sc.rc_codes,
                    &sc.rc_quals,
                    true,
                    args.policy,
                    n - seed_len,
                    n,
                    max_mm,
                    max_collect,
                    args.maxbts,
                    true,
                    &mut sc.rev_pat,
                    &mut sc.ref_buf,
                    &mut sc.hits,
                );
            }
        }
    }

    finalize_single_hits_reuse(&mut sc.hits, args, read_id)
}

/// Check if `(h1, h2)` satisfies Bowtie 1 paired-end orientation and `[minins, maxins]` outer insert size.
#[inline]
pub fn valid_pair_geometry(
    h1: &Hit,
    len1: u32,
    h2: &Hit,
    len2: u32,
    orient: PairOrient,
    minins: u32,
    maxins: u32,
) -> bool {
    if h1.ref_idx != h2.ref_idx {
        return false;
    }
    let (up_pos, dn_pos, dn_len) = match orient {
        PairOrient::Fr => {
            if !h1.is_rc && h2.is_rc {
                (h1.ref_off, h2.ref_off, len2)
            } else if h1.is_rc && !h2.is_rc {
                (h2.ref_off, h1.ref_off, len1)
            } else {
                return false;
            }
        }
        PairOrient::Rf => {
            if h1.is_rc && !h2.is_rc {
                (h1.ref_off, h2.ref_off, len2)
            } else if !h1.is_rc && h2.is_rc {
                (h2.ref_off, h1.ref_off, len1)
            } else {
                return false;
            }
        }
        PairOrient::Ff => {
            if h1.is_rc != h2.is_rc {
                return false;
            }
            if !h1.is_rc {
                (h1.ref_off, h2.ref_off, len2)
            } else {
                (h2.ref_off, h1.ref_off, len1)
            }
        }
    };
    if dn_pos < up_pos {
        return false;
    }
    let outer = (dn_pos + dn_len) - up_pos;
    outer >= minins && outer <= maxins
}

/// Fast SIMD mate-window scan around an anchor hit `anchor` (from mate1) to find all valid mate2 hits.
#[allow(clippy::too_many_arguments)]
fn rescue_mate_in_window(
    idx: &EbwtIndex,
    anchor: &Hit,
    len1: u32,
    mate2_codes: &[u8],
    mate2_quals: &[u8],
    mate2_is_rc: bool,
    args: &AlignArgs,
    mate_win: &mut Vec<u8>,
    out_pairs: &mut Vec<PairHit>,
) {
    let len2 = mate2_codes.len() as u32;
    let ref_len = idx.plen[anchor.ref_idx as usize];

    // Determine expected mate2 orientation and valid ref_off range [lo_pos2..=hi_pos2]
    let (mate2_upstream, expect_rc) = match args.orient {
        PairOrient::Fr => (anchor.is_rc, !anchor.is_rc),
        PairOrient::Rf => (!anchor.is_rc, !anchor.is_rc),
        PairOrient::Ff => (anchor.is_rc, anchor.is_rc),
    };
    if mate2_is_rc != expect_rc {
        return;
    }

    let (lo_pos2, hi_pos2) = if !mate2_upstream {
        // anchor is upstream (left), mate2 is downstream (right):
        // up_pos = anchor.ref_off, outer = (pos2 + len2) - up_pos in [minins, maxins], pos2 >= up_pos
        let lo = anchor
            .ref_off
            .max((anchor.ref_off + args.minins).saturating_sub(len2));
        let hi_raw = (anchor.ref_off + args.maxins).saturating_sub(len2);
        if hi_raw < lo || anchor.ref_off + args.maxins < len2 {
            return;
        }
        let hi = hi_raw.min(ref_len.saturating_sub(len2));
        (lo, hi)
    } else {
        // mate2 is upstream (left), anchor is downstream (right):
        // outer = (anchor.ref_off + len1) - pos2 in [minins, maxins], pos2 <= anchor.ref_off
        let anchor_end = anchor.ref_off + len1;
        if anchor_end < args.minins {
            return;
        }
        let lo = anchor_end.saturating_sub(args.maxins);
        let hi = anchor.ref_off.min(anchor_end - args.minins);
        if hi < lo || hi + len2 > ref_len {
            return;
        }
        (lo, hi)
    };
    if lo_pos2 > hi_pos2 {
        return;
    }

    let (seed_start, seed_end, max_seed_mms, max_total_mms, max_qual_sum) = match args.policy {
        AlignPolicy::EndToEnd(v) => (0u32, len2, v, v, u32::MAX),
        AlignPolicy::MaqSeed {
            seed_mms,
            seed_len,
            maq_err,
            ..
        } => {
            let sl = seed_len.min(len2);
            if mate2_is_rc {
                (len2 - sl, len2, seed_mms, u32::MAX, maq_err)
            } else {
                (0u32, sl, seed_mms, u32::MAX, maq_err)
            }
        }
    };

    // Fast path: check if entire window [lo_pos2 .. hi_pos2 + len2) lies in a single fragment!
    let win_span = (hi_pos2 - lo_pos2) + len2;
    if let Some(j_start) = idx.ref_to_joined(anchor.ref_idx, lo_pos2, win_span) {
        mate_win.resize(win_span as usize, 0);
        unpack_ref(&idx.ref_packed, j_start, mate_win);
        let n_pos = (hi_pos2 - lo_pos2 + 1) as usize;
        let l2 = len2 as usize;
        let is_e2e = matches!(args.policy, AlignPolicy::EndToEnd(_));
        for d in 0..n_pos {
            let slice = &mate_win[d..d + l2];
            let (sm, tm, qs) = if is_e2e {
                let mut mms = 0u32;
                let mut qsum = 0u32;
                let mut rejected = false;
                for p in 0..l2 {
                    if unsafe { *mate2_codes.get_unchecked(p) != *slice.get_unchecked(p) } {
                        mms += 1;
                        if mms > max_total_mms {
                            rejected = true;
                            break;
                        }
                        qsum += unsafe { *mate2_quals.get_unchecked(p) } as u32;
                    }
                }
                if rejected {
                    continue;
                }
                (mms, mms, qsum)
            } else {
                verify_unpacked(mate2_codes, mate2_quals, slice, seed_start, seed_end)
            };
            if sm <= max_seed_mms && tm <= max_total_mms && qs <= max_qual_sum {
                let h2 = Hit {
                    ref_idx: anchor.ref_idx,
                    ref_off: lo_pos2 + d as u32,
                    joined_off: j_start + d as u32,
                    is_rc: mate2_is_rc,
                    seed_mms: sm as u8,
                    total_mms: tm as u8,
                    qual_sum: qs.min(u16::MAX as u32) as u16,
                };
                out_pairs.push(PairHit {
                    h1: *anchor,
                    h2,
                    stratum: anchor.seed_mms as u16 + h2.seed_mms as u16,
                    qual_sum: anchor.qual_sum as u32 + h2.qual_sum as u32,
                });
            }
        }
    } else {
        // Window spans an N-gap: check each valid position individually.
        mate_win.resize(len2 as usize, 0);
        for pos2 in lo_pos2..=hi_pos2 {
            if let Some(j2) = idx.ref_to_joined(anchor.ref_idx, pos2, len2) {
                unpack_ref(&idx.ref_packed, j2, mate_win);
                let (sm, tm, qs) =
                    verify_unpacked(mate2_codes, mate2_quals, mate_win, seed_start, seed_end);
                if sm <= max_seed_mms && tm <= max_total_mms && qs <= max_qual_sum {
                    let h2 = Hit {
                        ref_idx: anchor.ref_idx,
                        ref_off: pos2,
                        joined_off: j2,
                        is_rc: mate2_is_rc,
                        seed_mms: sm as u8,
                        total_mms: tm as u8,
                        qual_sum: qs.min(u16::MAX as u32) as u16,
                    };
                    out_pairs.push(PairHit {
                        h1: *anchor,
                        h2,
                        stratum: anchor.seed_mms as u16 + h2.seed_mms as u16,
                        qual_sum: anchor.qual_sum as u32 + h2.qual_sum as u32,
                    });
                }
            }
        }
    }
}

/// Align a paired-end read pair `(m1, m2)` on CPU without allocating per-pair Vecs (pairs in `sc.pair_hits`).
pub fn align_pair_cpu_reuse(
    idx: &EbwtIndex,
    m1: &ReadRecord,
    m2: &ReadRecord,
    args: &AlignArgs,
    sc: &mut AlignScratch,
) -> OutcomeTag {
    let n1 = m1.seq.len();
    let n2 = m2.seq.len();
    if n1 == 0 || n2 == 0 {
        sc.pair_hits.clear();
        return OutcomeTag::Unaligned;
    }

    // Prepare mate 1 into hoisted scratch buffers (zero heap allocation!)
    let amb1 = prepare_read(
        m1,
        args.policy,
        &mut sc.m1_fwd,
        &mut sc.m1_rc,
        &mut sc.m1_fq,
        &mut sc.m1_rq,
    );

    // Prepare mate 2
    let amb2 = prepare_read(
        m2,
        args.policy,
        &mut sc.fwd_codes,
        &mut sc.rc_codes,
        &mut sc.fwd_quals,
        &mut sc.rc_quals,
    );

    let (max_mm, sl1, sl2) = match args.policy {
        AlignPolicy::EndToEnd(v) => {
            if amb1 > v || amb2 > v {
                sc.pair_hits.clear();
                return OutcomeTag::Unaligned;
            }
            (v, n1, n2)
        }
        AlignPolicy::MaqSeed {
            seed_mms, seed_len, ..
        } => (seed_mms, (seed_len as usize).min(n1), (seed_len as usize).min(n2)),
    };

    // Collect candidate anchor hits for mate1 (up to pairtries/all)
    let anchor_cap = if args.report_all {
        usize::MAX
    } else {
        (args.pairtries as usize).max(args.report_k as usize * 8).max(128)
    };
    sc.hits.clear();
    if !args.nofw {
        search_strand_pigeonhole(
            idx,
            &sc.m1_fwd,
            &sc.m1_fq,
            false,
            args.policy,
            0,
            sl1,
            max_mm,
            anchor_cap,
            args.maxbts,
            false,
            &mut sc.rev_pat,
            &mut sc.ref_buf,
            &mut sc.hits,
        );
    }
    if !args.norc {
        search_strand_pigeonhole(
            idx,
            &sc.m1_rc,
            &sc.m1_rq,
            true,
            args.policy,
            n1 - sl1,
            n1,
            max_mm,
            anchor_cap,
            args.maxbts,
            false,
            &mut sc.rev_pat,
            &mut sc.ref_buf,
            &mut sc.hits,
        );
    }
    sc.hits.sort_unstable_by_key(|h| (h.ref_idx, h.ref_off, h.is_rc));
    sc.hits.dedup_by_key(|h| (h.ref_idx, h.ref_off, h.is_rc));

    sc.pair_hits.clear();

    if args.maxins.saturating_sub(args.minins) <= 4096 {
        // Ultra-fast SIMD mate-window rescue directly in 2-bit packed reference!
        for i in 0..sc.hits.len() {
            let anchor = sc.hits[i];
            let expect_rc = match args.orient {
                PairOrient::Fr | PairOrient::Rf => !anchor.is_rc,
                PairOrient::Ff => anchor.is_rc,
            };
            let (m2_c, m2_q) = if expect_rc {
                (&sc.rc_codes[..], &sc.rc_quals[..])
            } else {
                (&sc.fwd_codes[..], &sc.fwd_quals[..])
            };
            rescue_mate_in_window(
                idx,
                &anchor,
                n1 as u32,
                m2_c,
                m2_q,
                expect_rc,
                args,
                &mut sc.mate_win,
                &mut sc.pair_hits,
            );
        }
    } else {
        // Large insert window: FM-search mate2 too and join by geometry.
        sc.hits2.clear();
        if !args.nofw {
            search_strand_pigeonhole(
                idx,
                &sc.fwd_codes,
                &sc.fwd_quals,
                false,
                args.policy,
                0,
                sl2,
                max_mm,
                anchor_cap,
                args.maxbts,
                false,
                &mut sc.rev_pat,
                &mut sc.ref_buf,
                &mut sc.hits2,
            );
        }
        if !args.norc {
            search_strand_pigeonhole(
                idx,
                &sc.rc_codes,
                &sc.rc_quals,
                true,
                args.policy,
                n2 - sl2,
                n2,
                max_mm,
                anchor_cap,
                args.maxbts,
                false,
                &mut sc.rev_pat,
                &mut sc.ref_buf,
                &mut sc.hits2,
            );
        }
        sc.hits2.sort_unstable_by_key(|h| (h.ref_idx, h.ref_off, h.is_rc));
        sc.hits2.dedup_by_key(|h| (h.ref_idx, h.ref_off, h.is_rc));

        for &h1 in &sc.hits {
            for &h2 in &sc.hits2 {
                if valid_pair_geometry(&h1, n1 as u32, &h2, n2 as u32, args.orient, args.minins, args.maxins) {
                    sc.pair_hits.push(PairHit {
                        h1,
                        h2,
                        stratum: h1.seed_mms as u16 + h2.seed_mms as u16,
                        qual_sum: h1.qual_sum as u32 + h2.qual_sum as u32,
                    });
                }
            }
        }
    }

    if sc.pair_hits.is_empty() {
        return OutcomeTag::Unaligned;
    }

    sc.pair_hits.sort_unstable_by_key(|p| {
        (
            p.h1.ref_idx,
            p.h1.ref_off,
            p.h1.is_rc,
            p.h2.ref_off,
            p.h2.is_rc,
        )
    });
    sc.pair_hits.dedup_by_key(|p| {
        (
            p.h1.ref_idx,
            p.h1.ref_off,
            p.h1.is_rc,
            p.h2.ref_off,
            p.h2.is_rc,
        )
    });

    sc.pair_hits.sort_unstable_by_key(|p| {
        (
            p.stratum,
            p.qual_sum,
            p.h1.total_mms + p.h2.total_mms,
            p.h1.ref_idx,
            p.h1.ref_off,
            p.h2.ref_off,
            p.h1.is_rc,
        )
    });

    let best_stratum = sc.pair_hits[0].stratum;
    let in_best = sc
        .pair_hits
        .iter()
        .filter(|p| p.stratum == best_stratum)
        .count() as u32;
    if args.strata {
        sc.pair_hits.retain(|p| p.stratum == best_stratum);
    }
    let check_count = if args.strata {
        in_best
    } else {
        sc.pair_hits.len() as u32
    };
    if let Some(m) = args.max_report_m {
        if check_count > m {
            sc.pair_hits.clear();
            return OutcomeTag::MaxSuppressed;
        }
    }
    if let Some(m) = args.max_report_cap_m {
        if check_count > m {
            let pick = (m1.id as usize) % (in_best as usize).max(1);
            let p = sc.pair_hits[pick];
            sc.pair_hits.clear();
            sc.pair_hits.push(p);
            return OutcomeTag::Aligned(in_best);
        }
    }
    let limit = if args.report_all {
        sc.pair_hits.len()
    } else {
        (args.report_k as usize).min(sc.pair_hits.len())
    };
    sc.pair_hits.truncate(limit);
    OutcomeTag::Aligned(in_best.saturating_sub(1))
}

/// Align a paired-end read pair `(m1, m2)` on CPU.
pub fn align_pair_cpu(
    idx: &EbwtIndex,
    m1: &ReadRecord,
    m2: &ReadRecord,
    args: &AlignArgs,
    sc: &mut AlignScratch,
) -> PairOutcome {
    match align_pair_cpu_reuse(idx, m1, m2, args, sc) {
        OutcomeTag::Aligned(other) => PairOutcome::Aligned(sc.pair_hits.clone(), other),
        OutcomeTag::Unaligned => PairOutcome::Unaligned,
        OutcomeTag::MaxSuppressed => PairOutcome::MaxSuppressed,
    }
}
