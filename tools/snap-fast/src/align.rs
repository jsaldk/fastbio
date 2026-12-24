use crate::cli::AlignArgs;
use crate::index::{fastrange, hash_seed, GenomeIndex, SeedHits};
use crate::sam::{build_cigar_into, write_sam_line_bytes};
use crate::seqio::BASE_TO_CODE;
use crate::simd;
use std::cell::RefCell;

#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub pos: u64,
    pub is_rc: bool,
    pub dist: u32,
    pub votes: u32,
}

#[derive(Clone, Debug)]
pub struct AlignResult {
    pub best: Option<Hit>,
    pub second_dist: u32,
    pub num_best: u32,
    pub is_unique: bool,
}

pub struct ReadSlice<'a> {
    pub name: &'a [u8],
    pub seq: &'a [u8],
    pub qual: &'a [u8],
}

pub struct WorkerScratch {
    pub enc: Vec<u8>,
    pub enc_rc: Vec<u8>,
    pub counts: Vec<(u64, bool, u32)>,
    pub cands: Vec<(u64, bool, u32)>,
    pub dists: Vec<u32>,
    pub cigar1: Vec<u8>,
    pub cigar2: Vec<u8>,
    pub enc2: Vec<u8>,
    pub enc2_rc: Vec<u8>,
    pub cands2: Vec<(u64, bool, u32)>,
    pub dists2: Vec<u32>,
}

impl WorkerScratch {
    pub fn new() -> Self {
        Self {
            enc: Vec::with_capacity(256),
            enc_rc: Vec::with_capacity(256),
            counts: Vec::with_capacity(64),
            cands: Vec::with_capacity(64),
            dists: Vec::with_capacity(64),
            cigar1: Vec::with_capacity(32),
            cigar2: Vec::with_capacity(32),
            enc2: Vec::with_capacity(256),
            enc2_rc: Vec::with_capacity(256),
            cands2: Vec::with_capacity(64),
            dists2: Vec::with_capacity(64),
        }
    }
}

#[inline]
pub fn encode_read(seq: &[u8], enc: &mut Vec<u8>, enc_rc: &mut Vec<u8>) {
    let n = seq.len();
    enc.clear();
    enc.reserve(n);
    enc_rc.clear();
    enc_rc.reserve(n);
    unsafe {
        enc.set_len(n);
        enc_rc.set_len(n);
        let ep = enc.as_mut_ptr();
        let rp = enc_rc.as_mut_ptr();
        let sp = seq.as_ptr();
        let lut = BASE_TO_CODE.as_ptr();
        for i in 0..n {
            let c = *lut.add(*sp.add(i) as usize);
            *ep.add(i) = c;
            *rp.add(n - 1 - i) = if c < 4 { 3 - c } else { 4 };
        }
    }
}

#[inline(always)]
fn extract_seed_pair(enc: &[u8], start: usize, seed_size: usize) -> Option<(u64, u64)> {
    let mut key_f = 0u64;
    let mut key_r = 0u64;
    let mut or_bits = 0u8;
    let p = unsafe { enc.as_ptr().add(start) };
    let mut j = 0usize;
    while j < seed_size {
        let b = unsafe { *p.add(j) };
        or_bits |= b;
        key_f = (key_f << 2) | (b as u64);
        key_r |= ((3u8.wrapping_sub(b)) as u64) << (j << 1);
        j += 1;
    }
    if or_bits >= 4 {
        None
    } else {
        Some((key_f, key_r))
    }
}

#[inline(always)]
fn prefetch_slot(slots: &[u64], idx: usize) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_prefetch(
            slots.as_ptr().add(idx) as *const i8,
            std::arch::x86_64::_MM_HINT_T0,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (slots, idx);
    }
}

#[inline]
fn seed_count_for(read_len: usize, seed_size: usize, args: &AlignArgs) -> usize {
    if let Some(n) = args.num_seeds {
        n.max(1)
    } else if args.seed_coverage > 0.0 {
        ((read_len as f64 / seed_size as f64) * args.seed_coverage).round().max(1.0) as usize
    } else {
        ((read_len / seed_size) + 1).clamp(4, 10)
    }
}

#[inline(always)]
fn add_vote(counts: &mut Vec<(u64, bool, u32)>, pos: u64, is_rc: bool) {
    for e in counts.iter_mut() {
        if e.0 == pos && e.1 == is_rc {
            e.2 += 1;
            return;
        }
    }
    counts.push((pos, is_rc, 1));
}

pub fn collect_candidates_into(
    idx: &GenomeIndex,
    enc: &[u8],
    _enc_rc: &[u8],
    args: &AlignArgs,
    counts: &mut Vec<(u64, bool, u32)>,
    out_cands: &mut Vec<(u64, bool, u32)>,
) {
    out_cands.clear();
    let rlen = enc.len();
    let k = idx.seed_size;
    if rlen < args.min_read_len || rlen < k {
        return;
    }
    counts.clear();
    let n_seeds = seed_count_for(rlen, k, args);
    let max_off = rlen - k;
    let max_hits = args.max_hits;

    let slots = idx.slots();
    let overflow = idx.overflow();
    let table_len = slots.len();

    // Batch seed queries so all DRAM fetches overlap in memory-level parallelism.
    let mut queries = [(0usize, 0u32, 0usize, false); 32];
    let mut nq = 0usize;

    let mut flush_queries = |nq: &mut usize, queries: &[(usize, u32, usize, bool); 32], counts: &mut Vec<(u64, bool, u32)>| {
        for q in &queries[..*nq] {
            let (slot_idx, tag, q_off, is_rc) = *q;
            match GenomeIndex::lookup_raw(slots, overflow, slot_idx, tag) {
                SeedHits::Empty => {}
                SeedHits::Single(gpos) => {
                    if gpos >= q_off as u64 {
                        add_vote(counts, gpos - q_off as u64, is_rc);
                    }
                }
                SeedHits::Multi(list) if list.len() <= max_hits => {
                    for &gpos in list {
                        let gp = gpos as u64;
                        if gp >= q_off as u64 {
                            add_vote(counts, gp - q_off as u64, is_rc);
                        }
                    }
                }
                SeedHits::Multi(_) => {}
            }
        }
        *nq = 0;
    };

    let mut prev_off = usize::MAX;
    for i in 0..n_seeds {
        let off = if n_seeds == 1 || max_off == 0 {
            0
        } else {
            (i * max_off) / (n_seeds - 1)
        };
        if off == prev_off {
            continue;
        }
        prev_off = off;

        if let Some((kf, kr)) = extract_seed_pair(enc, off, k) {
            let hf = hash_seed(kf);
            let sf = fastrange(hf, table_len);
            prefetch_slot(slots, sf);
            queries[nq] = (sf, (hf >> 32) as u32, off, false);
            nq += 1;

            let hr = hash_seed(kr);
            let sr = fastrange(hr, table_len);
            prefetch_slot(slots, sr);
            queries[nq] = (sr, (hr >> 32) as u32, rlen - off - k, true);
            nq += 1;

            if nq >= 30 {
                flush_queries(&mut nq, &queries, counts);
            }
        }
    }
    if nq > 0 {
        flush_queries(&mut nq, &queries, counts);
    }

    let min_v = args.min_seed_matches as u32;
    counts.retain(|e| e.2 >= min_v);
    if counts.len() > 1 {
        counts.sort_unstable_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)).then_with(|| a.1.cmp(&b.1)));
    }
    for &(pos, rc, votes) in counts.iter() {
        let near = out_cands.iter().any(|&(dp, drc, _)| drc == rc && pos.abs_diff(dp) <= 3);
        if !near {
            out_cands.push((pos, rc, votes));
            if out_cands.len() >= 128 {
                break;
            }
        }
    }
}

#[inline]
pub fn select_best_from_scored(
    cands: &[(u64, bool, u32)],
    dists: &[u32],
    max_dist: u32,
) -> AlignResult {
    let mut best: Option<Hit> = None;
    let mut second_dist = max_dist + 1;
    let mut num_best = 0u32;

    for i in 0..cands.len() {
        let d = dists[i];
        if d > max_dist {
            continue;
        }
        let (pos, is_rc, votes) = cands[i];
        let cand_hit = Hit { pos, is_rc, dist: d, votes };
        match best {
            None => {
                best = Some(cand_hit);
                num_best = 1;
            }
            Some(cur) => {
                let better = d < cur.dist
                    || (d == cur.dist && votes > cur.votes)
                    || (d == cur.dist && votes == cur.votes && pos < cur.pos)
                    || (d == cur.dist && votes == cur.votes && pos == cur.pos && !is_rc && cur.is_rc);
                if better {
                    if d < cur.dist {
                        second_dist = cur.dist;
                        num_best = 1;
                    } else {
                        num_best += 1;
                    }
                    best = Some(cand_hit);
                } else {
                    if d == cur.dist {
                        num_best += 1;
                    }
                    if d < second_dist {
                        second_dist = d;
                    }
                }
            }
        }
    }

    let is_unique = best.is_some() && num_best == 1;
    AlignResult { best, second_dist, num_best, is_unique }
}

pub fn align_encoded_cpu(
    idx: &GenomeIndex,
    enc: &[u8],
    enc_rc: &[u8],
    args: &AlignArgs,
    counts: &mut Vec<(u64, bool, u32)>,
    cands: &mut Vec<(u64, bool, u32)>,
    dists: &mut Vec<u32>,
) -> AlignResult {
    collect_candidates_into(idx, enc, enc_rc, args, counts, cands);
    if cands.is_empty() {
        return AlignResult { best: None, second_dist: args.max_dist + 1, num_best: 0, is_unique: false };
    }

    let genome = idx.genome();
    let glen = genome.len() as u64;
    let rlen = enc.len() as u64;
    let max_d = args.max_dist;
    dists.clear();
    dists.resize(cands.len(), max_d + 1);
    let mut cur_best = max_d;

    for (i, &(pos, is_rc, votes)) in cands.iter().enumerate() {
        if cur_best <= 2 && votes == 1 {
            break;
        }
        let win_start = pos.saturating_sub(max_d as u64) as usize;
        let win_end = (pos + rlen + max_d as u64).min(glen) as usize;
        if win_end <= win_start {
            continue;
        }
        let r = if is_rc { enc_rc } else { enc };
        let limit = if args.first_match {
            cur_best
        } else if cur_best < max_d {
            cur_best.saturating_add(4).min(max_d)
        } else {
            max_d
        };
        let (d, _) = simd::banded_edit_dist(&genome[win_start..win_end], r, limit);
        dists[i] = d;
        if d < cur_best {
            cur_best = d;
        }
        if args.first_match && d == 0 {
            break;
        }
    }

    select_best_from_scored(cands, dists, max_d)
}

#[inline]
pub fn compute_mapq(res: &AlignResult) -> u8 {
    let best = match res.best {
        Some(h) => h,
        None => return 0,
    };
    if res.num_best > 1 || res.second_dist <= best.dist {
        return 0;
    }
    let gap = res.second_dist - best.dist;
    if gap >= 4 { 60 } else if gap == 3 { 50 } else if gap == 2 { 37 } else { 23 }
}

pub fn emit_single_bytes(
    out: &mut Vec<u8>,
    idx: &GenomeIndex,
    read: &ReadSlice<'_>,
    enc: &[u8],
    enc_rc: &[u8],
    res: &AlignResult,
    args: &AlignArgs,
    rg_id: Option<&[u8]>,
    cigar_buf: &mut Vec<u8>,
) {
    if let Some(hit) = res.best {
        if args.filter_unaligned { return; }
        if args.filter_single && !res.is_unique { return; }
        let genome = idx.genome();
        let max_d = args.max_dist as u64;
        let win_start = hit.pos.saturating_sub(max_d) as usize;
        let win_end = (hit.pos + enc.len() as u64 + max_d).min(genome.len() as u64) as usize;
        let r_enc = if hit.is_rc { enc_rc } else { enc };
        let (start_off, nm) =
            build_cigar_into(&genome[win_start..win_end], r_enc, args.max_dist, Some(hit.dist), args.use_eq_x, cigar_buf);
        let gpos = (win_start + start_off) as u64;
        if let Some((cidx, cpos)) = idx.locate(gpos) {
            let flag = if hit.is_rc { 16u16 } else { 0u16 };
            write_sam_line_bytes(
                out, read.name, flag, idx.chroms[cidx].name.as_bytes(), cpos + 1,
                compute_mapq(res), cigar_buf, b"*", 0, 0, read.seq, read.qual,
                hit.is_rc, Some(nm), rg_id,
            );
            return;
        }
    }
    if args.filter_aligned || args.filter_single { return; }
    write_sam_line_bytes(
        out, read.name, 4, b"*", 0, 0, b"*", b"*", 0, 0, read.seq, read.qual, false, None, rg_id,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn emit_paired_bytes(
    out: &mut Vec<u8>,
    idx: &GenomeIndex,
    r1: &ReadSlice<'_>,
    r2: &ReadSlice<'_>,
    enc1: &[u8],
    enc1_rc: &[u8],
    enc2: &[u8],
    enc2_rc: &[u8],
    res1: &AlignResult,
    res2: &AlignResult,
    args: &AlignArgs,
    rg_id: Option<&[u8]>,
    cigar1: &mut Vec<u8>,
    cigar2: &mut Vec<u8>,
) {
    let genome = idx.genome();
    let glen = genome.len() as u64;
    let max_d = args.max_dist as u64;

    let a1 = res1.best.and_then(|h| {
        let ws = h.pos.saturating_sub(max_d) as usize;
        let we = (h.pos + enc1.len() as u64 + max_d).min(glen) as usize;
        let re = if h.is_rc { enc1_rc } else { enc1 };
        let (off, nm) = build_cigar_into(&genome[ws..we], re, args.max_dist, Some(h.dist), args.use_eq_x, cigar1);
        idx.locate((ws + off) as u64).map(|(c, p)| (h, c, p, nm))
    });
    let a2 = res2.best.and_then(|h| {
        let ws = h.pos.saturating_sub(max_d) as usize;
        let we = (h.pos + enc2.len() as u64 + max_d).min(glen) as usize;
        let re = if h.is_rc { enc2_rc } else { enc2 };
        let (off, nm) = build_cigar_into(&genome[ws..we], re, args.max_dist, Some(h.dist), args.use_eq_x, cigar2);
        idx.locate((ws + off) as u64).map(|(c, p)| (h, c, p, nm))
    });

    let mut proper = false;
    let mut tlen1 = 0i64;
    let mut tlen2 = 0i64;
    if let (Some((h1, c1, p1, _)), Some((h2, c2, p2, _))) = (a1, a2) {
        if c1 == c2 && h1.is_rc != h2.is_rc {
            let s1 = p1 as i64;
            let s2 = p2 as i64;
            let span = (s1.max(s2) + (if s1 <= s2 { r2.seq.len() } else { r1.seq.len() }) as i64 - s1.min(s2)).unsigned_abs() as usize;
            let fr_ok = (!h1.is_rc && h2.is_rc && s1 <= s2) || (h1.is_rc && !h2.is_rc && s2 <= s1);
            if fr_ok && span >= args.min_spacing && span <= args.max_spacing {
                proper = true;
            }
            if s1 <= s2 {
                tlen1 = span as i64;
                tlen2 = -(span as i64);
            } else {
                tlen1 = -(span as i64);
                tlen2 = span as i64;
            }
        }
    }

    // Mate 1
    {
        let mut flag = 0x1u16 | 0x40u16 | if proper { 0x2 } else { 0 };
        if let Some((h1, c1, p1, nm1)) = a1 {
            if h1.is_rc { flag |= 0x10; }
            let (rnext, pnext) = if let Some((h2, c2, p2, _)) = a2 {
                if h2.is_rc { flag |= 0x20; }
                let rn = if c2 == c1 { b"=".as_slice() } else { idx.chroms[c2].name.as_bytes() };
                (rn, p2 + 1)
            } else {
                flag |= 0x8;
                (b"=".as_slice(), p1 + 1)
            };
            write_sam_line_bytes(
                out, r1.name, flag, idx.chroms[c1].name.as_bytes(), p1 + 1,
                compute_mapq(res1), cigar1, rnext, pnext,
                if a2.is_some() { tlen1 } else { 0 },
                r1.seq, r1.qual, h1.is_rc, Some(nm1), rg_id,
            );
        } else {
            flag |= 0x4;
            let (rname, pos, rnext, pnext) = if let Some((h2, c2, p2, _)) = a2 {
                if h2.is_rc { flag |= 0x20; }
                (idx.chroms[c2].name.as_bytes(), p2 + 1, b"=".as_slice(), p2 + 1)
            } else {
                flag |= 0x8;
                (b"*".as_slice(), 0, b"*".as_slice(), 0)
            };
            write_sam_line_bytes(
                out, r1.name, flag, rname, pos, 0, b"*", rnext, pnext, 0,
                r1.seq, r1.qual, false, None, rg_id,
            );
        }
    }

    // Mate 2
    {
        let mut flag = 0x1u16 | 0x80u16 | if proper { 0x2 } else { 0 };
        if let Some((h2, c2, p2, nm2)) = a2 {
            if h2.is_rc { flag |= 0x10; }
            let (rnext, pnext) = if let Some((h1, c1, p1, _)) = a1 {
                if h1.is_rc { flag |= 0x20; }
                let rn = if c1 == c2 { b"=".as_slice() } else { idx.chroms[c1].name.as_bytes() };
                (rn, p1 + 1)
            } else {
                flag |= 0x8;
                (b"=".as_slice(), p2 + 1)
            };
            write_sam_line_bytes(
                out, r2.name, flag, idx.chroms[c2].name.as_bytes(), p2 + 1,
                compute_mapq(res2), cigar2, rnext, pnext,
                if a1.is_some() { tlen2 } else { 0 },
                r2.seq, r2.qual, h2.is_rc, Some(nm2), rg_id,
            );
        } else {
            flag |= 0x4;
            let (rname, pos, rnext, pnext) = if let Some((h1, c1, p1, _)) = a1 {
                if h1.is_rc { flag |= 0x20; }
                (idx.chroms[c1].name.as_bytes(), p1 + 1, b"=".as_slice(), p1 + 1)
            } else {
                flag |= 0x8;
                (b"*".as_slice(), 0, b"*".as_slice(), 0)
            };
            write_sam_line_bytes(
                out, r2.name, flag, rname, pos, 0, b"*", rnext, pnext, 0,
                r2.seq, r2.qual, false, None, rg_id,
            );
        }
    }
}

pub fn align_batch_gpu_slices(
    idx: &GenomeIndex,
    reads: &[ReadSlice<'_>],
    args: &AlignArgs,
) -> Option<Vec<(Vec<u8>, Vec<u8>, AlignResult)>> {
    if reads.is_empty() {
        return Some(Vec::new());
    }
    let mut reads_fwd = Vec::with_capacity(reads.len() * 150);
    let mut reads_rc = Vec::with_capacity(reads.len() * 150);
    let mut read_lens = Vec::with_capacity(reads.len());
    let mut read_offs = Vec::with_capacity(reads.len());
    let mut all_cands: Vec<Vec<(u64, bool, u32)>> = Vec::with_capacity(reads.len());
    let mut cand_pos = Vec::new();
    let mut cand_rc = Vec::new();
    let mut cand_offs = Vec::with_capacity(reads.len());
    let mut cand_counts = Vec::with_capacity(reads.len());
    let mut enc_list = Vec::with_capacity(reads.len());

    thread_local! {
        static GPU_COUNTS: RefCell<Vec<(u64, bool, u32)>> = RefCell::new(Vec::with_capacity(64));
    }

    GPU_COUNTS.with(|cell| {
        let mut counts = cell.borrow_mut();
        for rec in reads {
            let mut enc = Vec::new();
            let mut enc_rc = Vec::new();
            encode_read(rec.seq, &mut enc, &mut enc_rc);
            read_offs.push(reads_fwd.len() as u32);
            read_lens.push(enc.len() as u32);
            reads_fwd.extend_from_slice(&enc);
            reads_rc.extend_from_slice(&enc_rc);

            let mut cands = Vec::new();
            collect_candidates_into(idx, &enc, &enc_rc, args, &mut counts, &mut cands);
            cand_offs.push(cand_pos.len() as u32);
            cand_counts.push(cands.len() as u32);
            for &(p, rc, _) in &cands {
                cand_pos.push(p);
                cand_rc.push(if rc { 1u8 } else { 0u8 });
            }
            all_cands.push(cands);
            enc_list.push((enc, enc_rc));
        }
    });

    if cand_pos.is_empty() {
        return Some(
            enc_list
                .into_iter()
                .map(|(e, er)| (e, er, AlignResult { best: None, second_dist: args.max_dist + 1, num_best: 0, is_unique: false }))
                .collect(),
        );
    }

    let mut out_dists = vec![args.max_dist + 1; cand_pos.len()];
    let mut out_ends = vec![0u32; cand_pos.len()];
    if !simd::cuda_eval_batch(
        &reads_fwd,
        &reads_rc,
        &read_lens,
        &read_offs,
        &cand_pos,
        &cand_rc,
        &cand_offs,
        &cand_counts,
        args.max_dist,
        &mut out_dists,
        &mut out_ends,
    ) {
        return None;
    }

    let mut out = Vec::with_capacity(reads.len());
    for (i, (enc, enc_rc)) in enc_list.into_iter().enumerate() {
        let off = cand_offs[i] as usize;
        let cnt = cand_counts[i] as usize;
        let res = select_best_from_scored(&all_cands[i], &out_dists[off..off + cnt], args.max_dist);
        out.push((enc, enc_rc, res));
    }
    Some(out)
}
