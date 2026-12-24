use crate::ffi::{count_mismatches_capped, prefix_matches, suffix_matches, CudaBackend};
use crate::index::GenomeIndex;
use crate::seq::{base_to_2bit, rev_qual, revcomp, SeqRecord};
use crate::splice::{
    find_best_splice_split, rescue_left_overhang, rescue_right_overhang, splice_dinuc_bonus,
};

#[derive(Clone, Debug)]
pub struct GsnapConfig {
    pub nthreads: usize,
    pub max_mismatches: Option<usize>,
    pub novel_splicing: bool,
    pub min_intron: usize,
    pub max_intron: usize,
    pub npaths: usize,
    pub max_occ: usize,
    pub max_insert: usize,
    pub no_sam_headers: bool,
    pub orientation: String, // "FR", "RF", "FF"
}

impl Default for GsnapConfig {
    fn default() -> Self {
        Self {
            nthreads: 1,
            max_mismatches: None,
            novel_splicing: false,
            min_intron: 15,
            max_intron: 200_000,
            npaths: 100,
            max_occ: 500,
            max_insert: 100_000,
            no_sam_headers: false,
            orientation: "FR".to_string(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ReadHit {
    pub chrom_idx: usize,
    pub g_start: usize, // 0-based chrom-local
    pub g_end: usize,   // exclusive chrom-local
    pub is_rev: bool,
    pub mismatches: u32,
    pub splices: [(usize, usize); 2], // (query split offset, intron_len)
    pub n_splices: u8,
    pub xs_strand: char,
    pub is_canonical: bool,
    pub score: i32,
}

impl ReadHit {
    #[inline]
    pub fn has_splice(&self) -> bool {
        self.n_splices > 0
    }

    pub fn cigar(&self, read_len: usize) -> String {
        match self.n_splices {
            0 => format!("{read_len}M"),
            1 => {
                let (s1, i1) = self.splices[0];
                format!("{}M{}N{}M", s1, i1, read_len - s1)
            }
            _ => {
                let (s1, i1) = self.splices[0];
                let (s2, i2) = self.splices[1];
                format!("{}M{}N{}M{}N{}M", s1, i1, s2 - s1, i2, read_len - s2)
            }
        }
    }
}

const TWO_INTRON_PENALTY: i32 = 8;
const MIN_OVERHANG: usize = 8;
const MAX_RESCUE_OV: usize = 28;

#[inline]
fn resolve_max_mm(cfg: &GsnapConfig, read_len: usize) -> u32 {
    match cfg.max_mismatches {
        Some(m) => m as u32,
        None => ((read_len / 20).max(2)) as u32,
    }
}

fn collect_seeds(idx: &GenomeIndex, seq: &[u8], step: usize, max_occ: usize) -> Vec<(usize, u32)> {
    let k = idx.k;
    if seq.len() < k {
        return Vec::new();
    }
    let mut seeds = Vec::with_capacity(seq.len() / step + 4);
    let mut cur = 0u32;
    let mut valid = 0usize;
    let last_qp = seq.len() - k;
    for (i, &b) in seq.iter().enumerate() {
        if let Some(code) = base_to_2bit(b) {
            cur = ((cur << 2) | code) & idx.kmer_mask;
            valid += 1;
            if valid >= k {
                let qp = i + 1 - k;
                if qp == 0 || qp == last_qp || qp % step == 0 {
                    let hits = idx.lookup(cur);
                    if !hits.is_empty() && hits.len() <= max_occ {
                        for &gp in hits {
                            seeds.push((qp, gp));
                        }
                    }
                }
            }
        } else {
            cur = 0;
            valid = 0;
        }
    }
    seeds
}

fn find_ungapped_candidates(
    idx: &GenomeIndex,
    seq: &[u8],
    max_occ: usize,
) -> Vec<u32> {
    let k = idx.k;
    let rlen = seq.len();
    if rlen < k {
        return Vec::new();
    }
    let step = ((rlen - k) / 6).max(1);
    let mut diags: Vec<u32> = Vec::with_capacity(64);
    let mut cur = 0u32;
    let mut valid = 0usize;
    let last_qp = rlen - k;
    for (i, &b) in seq.iter().enumerate() {
        if let Some(code) = base_to_2bit(b) {
            cur = ((cur << 2) | code) & idx.kmer_mask;
            valid += 1;
            if valid >= k {
                let qp = i + 1 - k;
                if qp == 0 || qp == last_qp || qp % step == 0 {
                    let hits = idx.lookup(cur);
                    if !hits.is_empty() && hits.len() <= max_occ {
                        for &gp in hits {
                            if gp as usize >= qp {
                                let start = gp - qp as u32;
                                if start as usize + rlen <= idx.genome.len() {
                                    diags.push(start);
                                }
                            }
                        }
                    }
                }
            }
        } else {
            cur = 0;
            valid = 0;
        }
    }
    diags.sort_unstable();
    diags.dedup();
    diags
}

fn align_strand_ungapped(
    idx: &GenomeIndex,
    seq: &[u8],
    is_rev: bool,
    max_mm: u32,
    max_occ: usize,
    out: &mut Vec<ReadHit>,
) {
    let rlen = seq.len();
    let diags = find_ungapped_candidates(idx, seq, max_occ);
    for start in diags {
        let gs = start as usize;
        let ge = gs + rlen;
        let ci = match idx.locate_chrom(start) {
            Some(c) => c,
            None => continue,
        };
        let c = &idx.chroms[ci];
        if ge > (c.offset + c.len) as usize {
            continue;
        }
        let mm = count_mismatches_capped(seq, &idx.genome[gs..ge], max_mm);
        if mm <= max_mm {
            let matches = rlen as u32 - mm;
            let score = (matches as i32) * 2 - (mm as i32) * 4;
            out.push(ReadHit {
                chrom_idx: ci,
                g_start: gs - c.offset as usize,
                g_end: ge - c.offset as usize,
                is_rev,
                mismatches: mm,
                splices: [(0, 0); 2],
                n_splices: 0,
                xs_strand: '.',
                is_canonical: false,
                score,
            });
        }
    }
}

fn eval_hit_mismatches_and_score(
    genome: &[u8],
    seq: &[u8],
    ls: usize,
    splices: &[(usize, usize)],
) -> (u32, i32, char, bool) {
    let rlen = seq.len();
    let mut g_pos = ls;
    let mut q_pos = 0usize;
    let mut mm = 0u32;
    let mut bonus_sum = 0i32;
    let mut xs = '.';
    let mut all_canon = true;
    for &(sp, ilen) in splices {
        let len = sp - q_pos;
        for i in 0..len {
            let a = seq[q_pos + i];
            let b = genome[g_pos + i];
            if a != b || a == b'N' || b == b'N' {
                mm += 1;
            }
        }
        let donor = g_pos + len;
        let acceptor = donor + ilen;
        let (b, s, canon) = splice_dinuc_bonus(
            genome[donor],
            genome[donor + 1],
            genome[acceptor - 2],
            genome[acceptor - 1],
        );
        bonus_sum += b;
        if xs == '.' && s != '.' {
            xs = s;
        }
        if !canon {
            all_canon = false;
        }
        g_pos = acceptor;
        q_pos = sp;
    }
    let tail = rlen - q_pos;
    for i in 0..tail {
        let a = seq[q_pos + i];
        let b = genome[g_pos + i];
        if a != b || a == b'N' || b == b'N' {
            mm += 1;
        }
    }
    let matches = rlen as u32 - mm;
    let pen = if splices.len() >= 2 { TWO_INTRON_PENALTY } else { 0 };
    let score = (matches as i32) * 2 - (mm as i32) * 4 + bonus_sum - pen;
    (mm, score, xs, all_canon)
}

fn try_rescue_overhangs_on_diag(
    idx: &GenomeIndex,
    seq: &[u8],
    is_rev: bool,
    ci: usize,
    ls: usize,
    max_mm: u32,
    cfg: &GsnapConfig,
) -> Option<ReadHit> {
    let rlen = seq.len();
    let c = &idx.chroms[ci];
    let c_off = c.offset as usize;
    let c_end = c_off + c.len as usize;
    if ls < c_off || ls + rlen > c_end {
        return None;
    }
    let mut best: Option<ReadHit> = None;
    if let Some(rr) = rescue_right_overhang(
        &idx.genome,
        c_off,
        c_end,
        seq,
        ls,
        0,
        rlen,
        cfg.min_intron,
        cfg.max_intron,
        MIN_OVERHANG,
        MAX_RESCUE_OV,
    ) {
        let sp = [(rr.split, rr.intron_len)];
        let (mm, score, xs, canon) = eval_hit_mismatches_and_score(&idx.genome, seq, ls, &sp);
        if mm <= max_mm {
            best = Some(ReadHit {
                chrom_idx: ci,
                g_start: ls - c_off,
                g_end: (ls + rlen + rr.intron_len) - c_off,
                is_rev,
                mismatches: mm,
                splices: [sp[0], (0, 0)],
                n_splices: 1,
                xs_strand: xs,
                is_canonical: canon,
                score,
            });
        }
    }
    if let Some(rl) = rescue_left_overhang(
        &idx.genome,
        c_off,
        c_end,
        seq,
        ls,
        0,
        rlen,
        cfg.min_intron,
        cfg.max_intron,
        MIN_OVERHANG,
        MAX_RESCUE_OV,
    ) {
        let new_ls = rl.other_diag;
        if new_ls >= c_off && new_ls + rlen + rl.intron_len <= c_end {
            let sp = [(rl.split, rl.intron_len)];
            let (mm, score, xs, canon) =
                eval_hit_mismatches_and_score(&idx.genome, seq, new_ls, &sp);
            if mm <= max_mm {
                let cand = ReadHit {
                    chrom_idx: ci,
                    g_start: new_ls - c_off,
                    g_end: (new_ls + rlen + rl.intron_len) - c_off,
                    is_rev,
                    mismatches: mm,
                    splices: [sp[0], (0, 0)],
                    n_splices: 1,
                    xs_strand: xs,
                    is_canonical: canon,
                    score,
                };
                if best.as_ref().map_or(true, |b| cand.score > b.score) {
                    best = Some(cand);
                }
            }
        }
    }
    best
}

fn try_extend_1intron_to_2intron(
    idx: &GenomeIndex,
    seq: &[u8],
    is_rev: bool,
    ci: usize,
    ls: usize,
    s1: usize,
    int1: usize,
    max_mm: u32,
    cfg: &GsnapConfig,
) -> Option<ReadHit> {
    let rlen = seq.len();
    let c = &idx.chroms[ci];
    let c_off = c.offset as usize;
    let c_end = c_off + c.len as usize;
    let rs = ls + int1;
    let mut best: Option<ReadHit> = None;

    // Try rescuing a short right overhang after exon 2
    if let Some(rr) = rescue_right_overhang(
        &idx.genome,
        c_off,
        c_end,
        seq,
        rs,
        s1,
        rlen,
        cfg.min_intron,
        cfg.max_intron,
        MIN_OVERHANG,
        MAX_RESCUE_OV,
    ) {
        if rr.split > s1 + 4 {
            let sp = [(s1, int1), (rr.split, rr.intron_len)];
            let (mm, score, xs, canon) = eval_hit_mismatches_and_score(&idx.genome, seq, ls, &sp);
            if mm <= max_mm {
                best = Some(ReadHit {
                    chrom_idx: ci,
                    g_start: ls - c_off,
                    g_end: (ls + rlen + int1 + rr.intron_len) - c_off,
                    is_rev,
                    mismatches: mm,
                    splices: sp,
                    n_splices: 2,
                    xs_strand: xs,
                    is_canonical: canon,
                    score,
                });
            }
        }
    }

    // Try rescuing a short left overhang before exon 1
    if let Some(rl) = rescue_left_overhang(
        &idx.genome,
        c_off,
        c_end,
        seq,
        ls,
        0,
        s1,
        cfg.min_intron,
        cfg.max_intron,
        MIN_OVERHANG,
        MAX_RESCUE_OV,
    ) {
        if rl.split + 4 < s1 {
            let new_ls = rl.other_diag;
            if new_ls >= c_off && new_ls + rlen + rl.intron_len + int1 <= c_end {
                let sp = [(rl.split, rl.intron_len), (s1, int1)];
                let (mm, score, xs, canon) =
                    eval_hit_mismatches_and_score(&idx.genome, seq, new_ls, &sp);
                if mm <= max_mm {
                    let cand = ReadHit {
                        chrom_idx: ci,
                        g_start: new_ls - c_off,
                        g_end: (new_ls + rlen + rl.intron_len + int1) - c_off,
                        is_rev,
                        mismatches: mm,
                        splices: sp,
                        n_splices: 2,
                        xs_strand: xs,
                        is_canonical: canon,
                        score,
                    };
                    if best.as_ref().map_or(true, |b| cand.score > b.score) {
                        best = Some(cand);
                    }
                }
            }
        }
    }

    best
}

fn align_strand_spliced_with_step(
    idx: &GenomeIndex,
    seq: &[u8],
    is_rev: bool,
    max_mm: u32,
    cfg: &GsnapConfig,
    step: usize,
    do_overhang_rescue: bool,
    pref_buf: &mut Vec<u32>,
    suff_buf: &mut Vec<u32>,
    out: &mut Vec<ReadHit>,
) {
    let rlen = seq.len();
    let k = idx.k;
    if rlen < k + MIN_OVERHANG {
        return;
    }
    let seeds = collect_seeds(idx, seq, step, cfg.max_occ);
    if seeds.is_empty() {
        return;
    }

    // Group seeds by (chrom, diag) while tracking (q_min, q_max) per diagonal
    let mut raw: Vec<(usize, u32, usize)> = Vec::with_capacity(seeds.len());
    for &(qp, gp) in &seeds {
        if gp as usize >= qp {
            let d = gp - qp as u32;
            if let Some(ci) = idx.locate_chrom(gp) {
                raw.push((ci, d, qp));
            }
        }
    }
    if raw.is_empty() {
        return;
    }
    raw.sort_unstable();

    let mut diags: Vec<(usize, u32, usize, usize, u32)> = Vec::with_capacity(raw.len());
    for (ci, d, qp) in raw {
        if let Some(last) = diags.last_mut() {
            if last.0 == ci && last.1 == d {
                if qp < last.2 {
                    last.2 = qp;
                }
                if qp > last.3 {
                    last.3 = qp;
                }
                last.4 += 1;
                continue;
            }
        }
        diags.push((ci, d, qp, qp, 1));
    }

    // Limit combinations for highly repetitive reads (keep highest-support diagonals)
    if diags.len() > 64 {
        diags.sort_unstable_by(|a, b| b.4.cmp(&a.4).then_with(|| a.0.cmp(&b.0)).then_with(|| a.1.cmp(&b.1)));
        diags.truncate(64);
        diags.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    }

    let mut best_local: Option<ReadHit> = None;
    let update_best = |best: &mut Option<ReadHit>, hit: ReadHit| {
        let better = match best {
            None => true,
            Some(b) => {
                hit.score > b.score
                    || (hit.score == b.score && hit.is_canonical && !b.is_canonical)
            }
        };
        if better {
            *best = Some(hit);
        }
    };

    // 1. Pairwise 1-intron (M-N-M) junctions
    // Track best near-miss 1-intron candidate to try extending to 2-intron once after the loop.
    let mut best_ext_cand: Option<(u32, i32, usize, usize, usize, usize)> = None; // (mm, score, ci, ls, s1, int1)
    for i in 0..diags.len() {
        let (ci1, d1, _, _, _) = diags[i];
        let c = &idx.chroms[ci1];
        let c_off = c.offset as usize;
        let c_end = c_off + c.len as usize;
        let ls = d1 as usize;
        if ls < c_off || ls + rlen > c_end {
            continue;
        }
        for j in (i + 1)..diags.len() {
            let (ci2, d2, _, _, _) = diags[j];
            if ci2 != ci1 {
                break;
            }
            if d2 <= d1 {
                continue;
            }
            let intron_len = (d2 - d1) as usize;
            if intron_len < cfg.min_intron {
                continue;
            }
            if intron_len > cfg.max_intron {
                break;
            }
            let rs = d2 as usize;
            if rs + rlen > c_end {
                continue;
            }
            if let Some(sp) = find_best_splice_split(
                &idx.genome,
                seq,
                ls,
                rs,
                MIN_OVERHANG,
                MIN_OVERHANG,
                pref_buf,
                suff_buf,
            ) {
                if sp.mismatches <= max_mm {
                    let hit = ReadHit {
                        chrom_idx: ci1,
                        g_start: ls - c_off,
                        g_end: (rs + rlen) - c_off,
                        is_rev,
                        mismatches: sp.mismatches,
                        splices: [(sp.split, intron_len), (0, 0)],
                        n_splices: 1,
                        xs_strand: sp.xs_strand,
                        is_canonical: sp.is_canonical,
                        score: sp.score,
                    };
                    update_best(&mut best_local, hit);
                    if sp.mismatches >= 2
                        && best_ext_cand.map_or(true, |b| sp.score > b.1)
                    {
                        best_ext_cand = Some((sp.mismatches, sp.score, ci1, ls, sp.split, intron_len));
                    }
                } else if sp.mismatches <= max_mm + 24
                    && best_ext_cand.map_or(true, |b| sp.score > b.1)
                {
                    best_ext_cand = Some((sp.mismatches, sp.score, ci1, ls, sp.split, intron_len));
                }
            }
        }
    }
    if let Some((_, _, ci1, ls, s1, int1)) = best_ext_cand {
        if let Some(h2) =
            try_extend_1intron_to_2intron(idx, seq, is_rev, ci1, ls, s1, int1, max_mm, cfg)
        {
            update_best(&mut best_local, h2);
        }
    }

    // 2. Direct 3-exon / 2-intron (M-N-M-N-M) chaining from 3 diagonals (O(D_left + D_right) per middle exon)
    let need_2intron = best_local.as_ref().map_or(true, |b| b.mismatches > 0);
    if need_2intron && diags.len() >= 3 {
        let mut pref_mid = vec![0u32; rlen + 1];
        for m in 0..diags.len() {
            let (cim, dm, qm_min, qm_max, _) = diags[m];
            let c = &idx.chroms[cim];
            let c_off = c.offset as usize;
            let c_end = c_off + c.len as usize;
            let ms = dm as usize;
            if ms < c_off || ms + rlen > c_end {
                continue;
            }
            let q_mid = (qm_min + qm_max + k) / 2;
            if q_mid < MIN_OVERHANG + 2 || q_mid + MIN_OVERHANG + 2 > rlen {
                continue;
            }

            let mut left_best: Option<(i32, usize, usize, usize, i32, char, bool)> = None; // (rank, d1, s1, int1, bonus, xs, canon)
            let mut right_best: Option<(i32, usize, usize, usize, i32, char, bool)> = None;

            let mid_ref = &idx.genome[ms..ms + rlen];
            let mut computed_mid = false;

            // Left candidates (d1 < dm)
            for l in (0..m).rev() {
                let (cil, dl, _, _, _) = diags[l];
                if cil != cim {
                    break;
                }
                let int1 = (dm - dl) as usize;
                if int1 < cfg.min_intron {
                    continue;
                }
                if int1 > cfg.max_intron {
                    break;
                }
                let ls = dl as usize;
                if ls < c_off || ls + rlen > c_end {
                    continue;
                }
                if !computed_mid {
                    prefix_matches(seq, mid_ref, &mut pref_mid);
                    computed_mid = true;
                }
                let left_ref = &idx.genome[ls..ls + rlen];
                if pref_buf.len() < rlen + 1 {
                    pref_buf.resize(rlen + 1, 0);
                }
                prefix_matches(seq, left_ref, &mut pref_buf[..=rlen]);
                let p_mid = pref_mid[q_mid];
                for s1 in MIN_OVERHANG..=q_mid.saturating_sub(2) {
                    let matches = pref_buf[s1] + (p_mid - pref_mid[s1]);
                    let mm = q_mid as u32 - matches;
                    let donor = ls + s1;
                    let acceptor = ms + s1;
                    let (bonus, xs, canon) = splice_dinuc_bonus(
                        idx.genome[donor],
                        idx.genome[donor + 1],
                        idx.genome[acceptor - 2],
                        idx.genome[acceptor - 1],
                    );
                    let rank = (matches as i32) * 2 - (mm as i32) * 4 + bonus;
                    let better = match left_best {
                        None => true,
                        Some((br, _, _, _, _, _, bc)) => rank > br || (rank == br && canon && !bc),
                    };
                    if better {
                        left_best = Some((rank, ls, s1, int1, bonus, xs, canon));
                    }
                }
            }

            if left_best.is_none() {
                continue;
            }

            // Right candidates (d3 > dm)
            for r in (m + 1)..diags.len() {
                let (cir, dr, _, _, _) = diags[r];
                if cir != cim {
                    break;
                }
                let int2 = (dr - dm) as usize;
                if int2 < cfg.min_intron {
                    continue;
                }
                if int2 > cfg.max_intron {
                    break;
                }
                let rs = dr as usize;
                if rs + rlen > c_end {
                    continue;
                }
                let right_ref = &idx.genome[rs..rs + rlen];
                if suff_buf.len() < rlen + 1 {
                    suff_buf.resize(rlen + 1, 0);
                }
                suffix_matches(seq, right_ref, &mut suff_buf[..=rlen]);
                let p_mid = pref_mid[q_mid];
                let tail_len = (rlen - q_mid) as u32;
                for s2 in (q_mid + 2)..=(rlen - MIN_OVERHANG) {
                    let matches = (pref_mid[s2] - p_mid) + suff_buf[s2];
                    let mm = tail_len - matches;
                    let donor = ms + s2;
                    let acceptor = rs + s2;
                    let (bonus, xs, canon) = splice_dinuc_bonus(
                        idx.genome[donor],
                        idx.genome[donor + 1],
                        idx.genome[acceptor - 2],
                        idx.genome[acceptor - 1],
                    );
                    let rank = (matches as i32) * 2 - (mm as i32) * 4 + bonus;
                    let better = match right_best {
                        None => true,
                        Some((br, _, _, _, _, _, bc)) => rank > br || (rank == br && canon && !bc),
                    };
                    if better {
                        right_best = Some((rank, rs, s2, int2, bonus, xs, canon));
                    }
                }
            }

            if let (Some((_, ls, s1, int1, b1, xs1, c1)), Some((_, rs, s2, int2, b2, xs2, c2))) =
                (left_best, right_best)
            {
                if s1 + 4 <= s2 {
                    let sp = [(s1, int1), (s2, int2)];
                    let (mm, score, xs, canon) =
                        eval_hit_mismatches_and_score(&idx.genome, seq, ls, &sp);
                    let _ = (b1, b2, xs1, xs2, c1, c2, rs);
                    if mm <= max_mm {
                        update_best(
                            &mut best_local,
                            ReadHit {
                                chrom_idx: cim,
                                g_start: ls - c_off,
                                g_end: (ls + rlen + int1 + int2) - c_off,
                                is_rev,
                                mismatches: mm,
                                splices: sp,
                                n_splices: 2,
                                xs_strand: xs,
                                is_canonical: canon,
                                score,
                            },
                        );
                    }
                }
            }
        }
    }

    // 3. Single-exon anchor + short canonical terminal overhang rescue (8..28 bp)
    // Only probe the top 2 diagonals with >= 2 seed hits (avoids scanning 50 kb on random 1-kmer noise).
    let need_overhang = do_overhang_rescue && best_local.as_ref().map_or(true, |b| b.mismatches > 1);
    if need_overhang {
        let mut ranked: Vec<(u32, usize, u32)> = diags
            .iter()
            .filter(|&&(_, _, _, _, cnt)| cnt >= 2)
            .map(|&(ci, d, _, _, cnt)| (cnt, ci, d))
            .collect();
        ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));
        ranked.truncate(2);
        for (_, ci, d) in ranked {
            if let Some(hr) =
                try_rescue_overhangs_on_diag(idx, seq, is_rev, ci, d as usize, max_mm, cfg)
            {
                update_best(&mut best_local, hr);
            }
        }
    }

    if let Some(h) = best_local {
        out.push(h);
    }
}

pub fn align_single_read(
    idx: &GenomeIndex,
    seq: &[u8],
    cfg: &GsnapConfig,
    pref_buf: &mut Vec<u32>,
    suff_buf: &mut Vec<u32>,
) -> Vec<ReadHit> {
    let max_mm = resolve_max_mm(cfg, seq.len());
    let rc = revcomp(seq);
    let mut hits = Vec::new();

    align_strand_ungapped(idx, seq, false, max_mm, cfg.max_occ, &mut hits);
    align_strand_ungapped(idx, &rc, true, max_mm, cfg.max_occ, &mut hits);

    if cfg.novel_splicing && hits.iter().all(|h| h.mismatches > 2) {
        let mut spliced = Vec::new();
        let step = ((seq.len().saturating_sub(idx.k)) / 8).max(1);
        align_strand_spliced_with_step(idx, seq, false, max_mm, cfg, step, false, pref_buf, suff_buf, &mut spliced);
        align_strand_spliced_with_step(idx, &rc, true, max_mm, cfg, step, false, pref_buf, suff_buf, &mut spliced);
        if !spliced.iter().any(|h| h.mismatches <= 1) {
            align_strand_spliced_with_step(idx, seq, false, max_mm, cfg, step, true, pref_buf, suff_buf, &mut spliced);
            align_strand_spliced_with_step(idx, &rc, true, max_mm, cfg, step, true, pref_buf, suff_buf, &mut spliced);
        }
        if !spliced.iter().any(|h| h.mismatches <= 1) && step > 2 {
            align_strand_spliced_with_step(idx, seq, false, max_mm, cfg, 2, true, pref_buf, suff_buf, &mut spliced);
            align_strand_spliced_with_step(idx, &rc, true, max_mm, cfg, 2, true, pref_buf, suff_buf, &mut spliced);
        }
        hits.extend(spliced);
    }

    finalize_hits(hits, cfg.npaths)
}

fn finalize_hits(mut hits: Vec<ReadHit>, npaths: usize) -> Vec<ReadHit> {
    hits.sort_unstable_by(|a, b| {
        b.score
            .cmp(&a.score)
            .then_with(|| a.mismatches.cmp(&b.mismatches))
            .then_with(|| a.chrom_idx.cmp(&b.chrom_idx))
            .then_with(|| a.g_start.cmp(&b.g_start))
            .then_with(|| a.is_rev.cmp(&b.is_rev))
    });
    // Dedup identical placements
    hits.dedup_by(|a, b| {
        a.chrom_idx == b.chrom_idx
            && a.g_start == b.g_start
            && a.is_rev == b.is_rev
            && a.n_splices == b.n_splices
            && a.splices == b.splices
    });
    hits.truncate(npaths);
    hits
}

/// Optional GPU-accelerated batch ungapped alignment for a chunk of reads.
/// Produces exact bit-identical `ReadHit` lists to CPU ungapped scoring.
pub fn align_chunk_se_cuda(
    idx: &GenomeIndex,
    reads: &[SeqRecord],
    cfg: &GsnapConfig,
    cuda: &CudaBackend,
) -> Result<Vec<Vec<ReadHit>>, String> {
    let n = reads.len();
    let mut flat_q: Vec<u8> = Vec::new();
    let mut q_starts: Vec<u32> = Vec::with_capacity(n * 2);
    let mut q_lens: Vec<u32> = Vec::with_capacity(n * 2);
    let mut cand_q_idx: Vec<u32> = Vec::new();
    let mut cand_offsets: Vec<u32> = Vec::new();
    let mut cand_chroms: Vec<u32> = Vec::new();
    let mut rc_seqs: Vec<Vec<u8>> = Vec::with_capacity(n);

    let mut global_max_mm = 0u32;
    for (ri, r) in reads.iter().enumerate() {
        let max_mm = resolve_max_mm(cfg, r.seq.len());
        if max_mm > global_max_mm {
            global_max_mm = max_mm;
        }
        let rc = revcomp(&r.seq);

        // forward
        let qi_f = (ri * 2) as u32;
        q_starts.push(flat_q.len() as u32);
        q_lens.push(r.seq.len() as u32);
        flat_q.extend_from_slice(&r.seq);
        for d in find_ungapped_candidates(idx, &r.seq, cfg.max_occ) {
            if let Some(ci) = idx.locate_chrom(d) {
                let c = &idx.chroms[ci];
                if (d as usize) + r.seq.len() <= (c.offset + c.len) as usize {
                    cand_q_idx.push(qi_f);
                    cand_offsets.push(d);
                    cand_chroms.push(ci as u32);
                }
            }
        }

        // reverse
        let qi_r = (ri * 2 + 1) as u32;
        q_starts.push(flat_q.len() as u32);
        q_lens.push(rc.len() as u32);
        flat_q.extend_from_slice(&rc);
        for d in find_ungapped_candidates(idx, &rc, cfg.max_occ) {
            if let Some(ci) = idx.locate_chrom(d) {
                let c = &idx.chroms[ci];
                if (d as usize) + rc.len() <= (c.offset + c.len) as usize {
                    cand_q_idx.push(qi_r);
                    cand_offsets.push(d);
                    cand_chroms.push(ci as u32);
                }
            }
        }

        rc_seqs.push(rc);
    }

    let mut out_mm = vec![0u32; cand_q_idx.len()];
    if !cand_q_idx.is_empty() {
        cuda.batch_mismatch(
            &flat_q,
            &q_starts,
            &q_lens,
            &cand_q_idx,
            &cand_offsets,
            global_max_mm,
            &mut out_mm,
        )?;
    }

    let mut all_hits: Vec<Vec<ReadHit>> = vec![Vec::new(); n];
    for i in 0..cand_q_idx.len() {
        let qi = cand_q_idx[i] as usize;
        let ri = qi / 2;
        let is_rev = (qi & 1) == 1;
        let rlen = reads[ri].seq.len();
        let max_mm = resolve_max_mm(cfg, rlen);
        let mm = out_mm[i];
        if mm <= max_mm {
            let ci = cand_chroms[i] as usize;
            let c_off = idx.chroms[ci].offset as usize;
            let gs = cand_offsets[i] as usize;
            let matches = rlen as u32 - mm;
            let score = (matches as i32) * 2 - (mm as i32) * 4;
            all_hits[ri].push(ReadHit {
                chrom_idx: ci,
                g_start: gs - c_off,
                g_end: gs + rlen - c_off,
                is_rev,
                mismatches: mm,
                splices: [(0, 0); 2],
                n_splices: 0,
                xs_strand: '.',
                is_canonical: false,
                score,
            });
        }
    }

    let mut pref_buf = Vec::new();
    let mut suff_buf = Vec::new();
    for ri in 0..n {
        if cfg.novel_splicing && all_hits[ri].iter().all(|h| h.mismatches > 2) {
            let max_mm = resolve_max_mm(cfg, reads[ri].seq.len());
            let mut spliced = Vec::new();
            let step = ((reads[ri].seq.len().saturating_sub(idx.k)) / 8).max(1);
            align_strand_spliced_with_step(
                idx,
                &reads[ri].seq,
                false,
                max_mm,
                cfg,
                step,
                false,
                &mut pref_buf,
                &mut suff_buf,
                &mut spliced,
            );
            align_strand_spliced_with_step(
                idx,
                &rc_seqs[ri],
                true,
                max_mm,
                cfg,
                step,
                false,
                &mut pref_buf,
                &mut suff_buf,
                &mut spliced,
            );
            if !spliced.iter().any(|h| h.mismatches <= 1) {
                align_strand_spliced_with_step(
                    idx,
                    &reads[ri].seq,
                    false,
                    max_mm,
                    cfg,
                    step,
                    true,
                    &mut pref_buf,
                    &mut suff_buf,
                    &mut spliced,
                );
                align_strand_spliced_with_step(
                    idx,
                    &rc_seqs[ri],
                    true,
                    max_mm,
                    cfg,
                    step,
                    true,
                    &mut pref_buf,
                    &mut suff_buf,
                    &mut spliced,
                );
            }
            if !spliced.iter().any(|h| h.mismatches <= 1) && step > 2 {
                align_strand_spliced_with_step(
                    idx,
                    &reads[ri].seq,
                    false,
                    max_mm,
                    cfg,
                    2,
                    true,
                    &mut pref_buf,
                    &mut suff_buf,
                    &mut spliced,
                );
                align_strand_spliced_with_step(
                    idx,
                    &rc_seqs[ri],
                    true,
                    max_mm,
                    cfg,
                    2,
                    true,
                    &mut pref_buf,
                    &mut suff_buf,
                    &mut spliced,
                );
            }
            all_hits[ri].extend(spliced);
        }
        let h = std::mem::take(&mut all_hits[ri]);
        all_hits[ri] = finalize_hits(h, cfg.npaths);
    }

    Ok(all_hits)
}

fn compute_mapq(hits: &[ReadHit]) -> u8 {
    if hits.is_empty() {
        return 0;
    }
    if hits.len() == 1 {
        return 60;
    }
    if hits[0].score == hits[1].score {
        return 0;
    }
    let diff = (hits[0].score - hits[1].score) as u32;
    (diff * 3).min(60) as u8
}

pub fn format_gsnap_se_sam(
    out: &mut String,
    idx: &GenomeIndex,
    rec: &SeqRecord,
    hits: &[ReadHit],
) {
    use std::fmt::Write as _;
    let rlen = rec.seq.len();
    if hits.is_empty() {
        let seq_s = std::str::from_utf8(&rec.seq).unwrap_or("*");
        let qual_s = if rec.qual.is_empty() {
            "*"
        } else {
            std::str::from_utf8(&rec.qual).unwrap_or("*")
        };
        let _ = writeln!(out, "{}\t4\t*\t0\t0\t*\t*\t0\t0\t{seq_s}\t{qual_s}", rec.name);
        return;
    }
    let mapq = compute_mapq(hits);
    let nh = hits.len();
    let best = &hits[0];
    let flag = if best.is_rev { 16u16 } else { 0u16 };
    let chrom = &idx.chroms[best.chrom_idx].name;
    let pos1 = best.g_start + 1;
    let cigar = best.cigar(rlen);
    let (seq_s, qual_s) = if best.is_rev {
        let rs = revcomp(&rec.seq);
        let rq = rev_qual(&rec.qual);
        (
            String::from_utf8(rs).unwrap_or_else(|_| "*".to_string()),
            if rq.is_empty() {
                "*".to_string()
            } else {
                String::from_utf8(rq).unwrap_or_else(|_| "*".to_string())
            },
        )
    } else {
        (
            std::str::from_utf8(&rec.seq).unwrap_or("*").to_string(),
            if rec.qual.is_empty() {
                "*".to_string()
            } else {
                std::str::from_utf8(&rec.qual).unwrap_or("*").to_string()
            },
        )
    };
    let xs_tag = if best.has_splice() && (best.xs_strand == '+' || best.xs_strand == '-') {
        format!("\tXS:A:{}", best.xs_strand)
    } else {
        String::new()
    };
    let _ = writeln!(
        out,
        "{}\t{flag}\t{chrom}\t{pos1}\t{mapq}\t{cigar}\t*\t0\t0\t{seq_s}\t{qual_s}\tNM:i:{}\tAS:i:{}\tNH:i:{nh}{xs_tag}",
        rec.name, best.mismatches, best.score
    );
}

fn check_orientation(a: &ReadHit, b: &ReadHit, orient: &str) -> bool {
    match orient {
        "RF" => a.is_rev && !b.is_rev,
        "FF" => a.is_rev == b.is_rev,
        _ => a.is_rev != b.is_rev, // FR (standard Illumina)
    }
}

pub fn format_gsnap_pe_sam(
    out: &mut String,
    idx: &GenomeIndex,
    r1: &SeqRecord,
    h1: &[ReadHit],
    r2: &SeqRecord,
    h2: &[ReadHit],
    cfg: &GsnapConfig,
) {
    use std::fmt::Write as _;

    // Find best concordant pair
    let mut best_pair: Option<(usize, usize, i32)> = None;
    for (i, a) in h1.iter().enumerate() {
        for (j, b) in h2.iter().enumerate() {
            if a.chrom_idx != b.chrom_idx {
                continue;
            }
            if !check_orientation(a, b, &cfg.orientation) {
                continue;
            }
            let min_s = a.g_start.min(b.g_start);
            let max_e = a.g_end.max(b.g_end);
            let span = max_e.saturating_sub(min_s);
            if span <= cfg.max_insert {
                let pscore = a.score + b.score;
                let better = match best_pair {
                    None => true,
                    Some((_, _, bs)) => pscore > bs,
                };
                if better {
                    best_pair = Some((i, j, pscore));
                }
            }
        }
    }

    let (pick1, pick2, proper) = match best_pair {
        Some((i, j, _)) => (Some(&h1[i]), Some(&h2[j]), true),
        None => (h1.first(), h2.first(), false),
    };

    let tlen = if let (Some(a), Some(b)) = (pick1, pick2) {
        if a.chrom_idx == b.chrom_idx {
            let min_s = a.g_start.min(b.g_start) as i64;
            let max_e = a.g_end.max(b.g_end) as i64;
            let span = max_e - min_s;
            if a.g_start <= b.g_start {
                span
            } else {
                -span
            }
        } else {
            0
        }
    } else {
        0
    };

    let emit_mate = |out: &mut String,
                     rec: &SeqRecord,
                     hit: Option<&ReadHit>,
                     mate: Option<&ReadHit>,
                     is_first: bool,
                     tlen_val: i64,
                     nh: usize,
                     mapq: u8| {
        let mut flag = 0x1u16 | if is_first { 0x40 } else { 0x80 };
        if proper {
            flag |= 0x2;
        }
        if hit.is_none() {
            flag |= 0x4;
        }
        if mate.is_none() {
            flag |= 0x8;
        }
        if let Some(m) = mate {
            if m.is_rev {
                flag |= 0x20;
            }
        }
        let (rnext, pnext) = match (hit, mate) {
            (Some(a), Some(m)) if a.chrom_idx == m.chrom_idx => ("=".to_string(), m.g_start + 1),
            (_, Some(m)) => (idx.chroms[m.chrom_idx].name.clone(), m.g_start + 1),
            _ => ("*".to_string(), 0),
        };

        if let Some(h) = hit {
            if h.is_rev {
                flag |= 0x10;
            }
            let chrom = &idx.chroms[h.chrom_idx].name;
            let pos1 = h.g_start + 1;
            let cigar = h.cigar(rec.seq.len());
            let (seq_s, qual_s) = if h.is_rev {
                let rs = revcomp(&rec.seq);
                let rq = rev_qual(&rec.qual);
                (
                    String::from_utf8(rs).unwrap_or_else(|_| "*".to_string()),
                    if rq.is_empty() {
                        "*".to_string()
                    } else {
                        String::from_utf8(rq).unwrap_or_else(|_| "*".to_string())
                    },
                )
            } else {
                (
                    std::str::from_utf8(&rec.seq).unwrap_or("*").to_string(),
                    if rec.qual.is_empty() {
                        "*".to_string()
                    } else {
                        std::str::from_utf8(&rec.qual).unwrap_or("*").to_string()
                    },
                )
            };
            let xs_tag = if h.has_splice() && (h.xs_strand == '+' || h.xs_strand == '-') {
                format!("\tXS:A:{}", h.xs_strand)
            } else {
                String::new()
            };
            let _ = writeln!(
                out,
                "{}\t{flag}\t{chrom}\t{pos1}\t{mapq}\t{cigar}\t{rnext}\t{pnext}\t{tlen_val}\t{seq_s}\t{qual_s}\tNM:i:{}\tAS:i:{}\tNH:i:{nh}{xs_tag}",
                rec.name, h.mismatches, h.score
            );
        } else {
            let seq_s = std::str::from_utf8(&rec.seq).unwrap_or("*");
            let qual_s = if rec.qual.is_empty() {
                "*"
            } else {
                std::str::from_utf8(&rec.qual).unwrap_or("*")
            };
            let _ = writeln!(
                out,
                "{}\t{flag}\t*\t0\t0\t*\t{rnext}\t{pnext}\t0\t{seq_s}\t{qual_s}",
                rec.name
            );
        }
    };

    emit_mate(out, r1, pick1, pick2, true, tlen, h1.len(), compute_mapq(h1));
    emit_mate(out, r2, pick2, pick1, false, -tlen, h2.len(), compute_mapq(h2));
}
