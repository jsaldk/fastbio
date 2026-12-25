//! Paired-end logic: insert-size inference, mate rescue, pairing and PE SAM
//! output. Exact port of bwamem_pair.c (0.7.17).

use crate::bntseq;
use crate::ksw;
use crate::mem::*;
use crate::opt::*;
use crate::util::{c_erfc, hash_64};

#[derive(Clone, Copy, Debug, Default)]
pub struct PeStat {
    pub low: i32,
    pub high: i32,
    pub failed: bool,
    pub avg: f64,
    pub std: f64,
}

const MIN_RATIO: f64 = 0.8;
const MIN_DIR_CNT: usize = 10;
const MIN_DIR_RATIO: f64 = 0.05;
const OUTLIER_BOUND: f64 = 2.0;
const MAPPING_BOUND: f64 = 3.0;
const MAX_STDDEV: f64 = 4.0;

#[inline]
fn infer_dir(l_pac: i64, b1: i64, b2: i64) -> (usize, i64) {
    let r1 = b1 >= l_pac;
    let r2 = b2 >= l_pac;
    let p2 = if r1 == r2 { b2 } else { (l_pac << 1) - 1 - b2 };
    let dist = if p2 > b1 { p2 - b1 } else { b1 - p2 };
    let d = (if r1 == r2 { 0 } else { 1 }) ^ (if p2 > b1 { 0 } else { 3 });
    (d, dist)
}

fn cal_sub(opt: &MemOpt, r: &[AlnReg]) -> i32 {
    let mut j = 1;
    while j < r.len() {
        let b_max = r[j].qb.max(r[0].qb);
        let e_min = r[j].qe.min(r[0].qe);
        if e_min > b_max {
            let min_l = (r[j].qe - r[j].qb).min(r[0].qe - r[0].qb);
            if (e_min - b_max) as f32 >= min_l as f32 * opt.mask_level {
                break;
            }
        }
        j += 1;
    }
    if j < r.len() {
        r[j].score
    } else {
        opt.min_seed_len * opt.a
    }
}

pub fn pestat(opt: &MemOpt, l_pac: i64, regs: &[Vec<AlnReg>], verbose: i32) -> [PeStat; 4] {
    let mut pes = [PeStat::default(); 4];
    let mut isize: [Vec<u64>; 4] = Default::default();
    for i in 0..regs.len() / 2 {
        let r0 = &regs[i << 1];
        let r1 = &regs[i << 1 | 1];
        if r0.is_empty() || r1.is_empty() {
            continue;
        }
        if cal_sub(opt, r0) as f64 > MIN_RATIO * r0[0].score as f64 {
            continue;
        }
        if cal_sub(opt, r1) as f64 > MIN_RATIO * r1[0].score as f64 {
            continue;
        }
        if r0[0].rid != r1[0].rid {
            continue;
        }
        let (dir, is) = infer_dir(l_pac, r0[0].rb, r1[0].rb);
        if is != 0 && is <= opt.max_ins as i64 {
            isize[dir].push(is as u64);
        }
    }
    if verbose >= 3 {
        eprintln!(
            "[M::mem_pestat] # candidate unique pairs for (FF, FR, RF, RR): ({}, {}, {}, {})",
            isize[0].len(),
            isize[1].len(),
            isize[2].len(),
            isize[3].len()
        );
    }
    let fr = |d: usize| -> String { format!("{}{}", b"FR"[d >> 1 & 1] as char, b"FR"[d & 1] as char) };
    for d in 0..4 {
        let r = &mut pes[d];
        let q = &mut isize[d];
        if q.len() < MIN_DIR_CNT {
            if verbose >= 1 {
                eprintln!("[M::mem_pestat] skip orientation {} as there are not enough pairs", fr(d));
            }
            r.failed = true;
            continue;
        } else if verbose >= 1 {
            eprintln!("[M::mem_pestat] analyzing insert size distribution for orientation {}...", fr(d));
        }
        q.sort_unstable();
        let n = q.len() as f64;
        let p25 = q[(0.25 * n + 0.499) as usize] as i32;
        let p50 = q[(0.50 * n + 0.499) as usize] as i32;
        let p75 = q[(0.75 * n + 0.499) as usize] as i32;
        r.low = (p25 as f64 - OUTLIER_BOUND * (p75 - p25) as f64 + 0.499) as i32;
        if r.low < 1 {
            r.low = 1;
        }
        r.high = (p75 as f64 + OUTLIER_BOUND * (p75 - p25) as f64 + 0.499) as i32;
        if verbose >= 1 {
            eprintln!("[M::mem_pestat] (25, 50, 75) percentile: ({}, {}, {})", p25, p50, p75);
            eprintln!("[M::mem_pestat] low and high boundaries for computing mean and std.dev: ({}, {})", r.low, r.high);
        }
        let mut x = 0i32;
        r.avg = 0.0;
        for &v in q.iter() {
            if v >= r.low as u64 && v <= r.high as u64 {
                r.avg += v as f64;
                x += 1;
            }
        }
        r.avg /= x as f64;
        r.std = 0.0;
        for &v in q.iter() {
            if v >= r.low as u64 && v <= r.high as u64 {
                r.std += (v as f64 - r.avg) * (v as f64 - r.avg);
            }
        }
        r.std = (r.std / x as f64).sqrt();
        if verbose >= 1 {
            eprintln!("[M::mem_pestat] mean and std.dev: ({:.2}, {:.2})", r.avg, r.std);
        }
        r.low = (p25 as f64 - MAPPING_BOUND * (p75 - p25) as f64 + 0.499) as i32;
        r.high = (p75 as f64 + MAPPING_BOUND * (p75 - p25) as f64 + 0.499) as i32;
        if (r.low as f64) > r.avg - MAX_STDDEV * r.std {
            r.low = (r.avg - MAX_STDDEV * r.std + 0.499) as i32;
        }
        if (r.high as f64) < r.avg + MAX_STDDEV * r.std {
            r.high = (r.avg + MAX_STDDEV * r.std + 0.499) as i32;
        }
        if r.low < 1 {
            r.low = 1;
        }
        if verbose >= 1 {
            eprintln!("[M::mem_pestat] low and high boundaries for proper pairs: ({}, {})", r.low, r.high);
        }
    }
    let max = isize.iter().map(|v| v.len()).max().unwrap_or(0);
    for d in 0..4 {
        if !pes[d].failed && (isize[d].len() as f64) < max as f64 * MIN_DIR_RATIO {
            pes[d].failed = true;
            if verbose >= 1 {
                eprintln!("[M::mem_pestat] skip orientation {}", fr(d));
            }
        }
    }
    pes
}

/// A speculatively precomputed mate-rescue alignment (see `sam_pe_chunk`).
#[derive(Clone, Copy)]
pub struct MateHit {
    key: (u8, u32, u8),
    rb: i64,
    re: i64,
    rid: i32,
    aln: ksw::KswR,
}

#[derive(Clone, Copy)]
struct MateWin {
    rb: i64,
    re: i64,
    rid: i32,
}

/// The rescue window for direction `r` (fetching the reference into `refseq`),
/// exactly as in mem_matesw; `None` when nothing is fetched.
fn mate_window(ctx: &Ctx, pes: &[PeStat; 4], a: &AlnReg, l_ms: i32, r: usize, refseq: &mut Vec<u8>) -> Option<MateWin> {
    let l_pac = ctx.bns.l_pac;
    let is_rev = (r >> 1) != (r & 1);
    let is_larger = (r >> 1) == 0;
    let (mut rb, mut re): (i64, i64);
    let low = pes[r].low as i64;
    let high = pes[r].high as i64;
    if !is_rev {
        rb = if is_larger { a.rb + low } else { a.rb - high };
        re = (if is_larger { a.rb + high } else { a.rb - low }) + l_ms as i64;
    } else {
        rb = (if is_larger { a.rb + low } else { a.rb - high }) - l_ms as i64;
        re = if is_larger { a.rb + high } else { a.rb - low };
    }
    if rb < 0 {
        rb = 0;
    }
    if re > l_pac << 1 {
        re = l_pac << 1;
    }
    if rb < re {
        let mid = (rb + re) >> 1;
        let rid = bntseq::fetch_seq(ctx.bns, ctx.pac, &mut rb, mid, &mut re, refseq);
        Some(MateWin { rb, re, rid })
    } else {
        None
    }
}

fn mate_query(ms: &[u8], r: usize, rev: &mut Vec<u8>) {
    let is_rev = (r >> 1) != (r & 1);
    rev.clear();
    if is_rev {
        rev.extend(ms.iter().rev().map(|&c| if c < 4 { 3 - c } else { 4 }));
    } else {
        rev.extend_from_slice(ms);
    }
}

fn mate_xtra(opt: &MemOpt, l_ms: i32) -> i32 {
    ksw::KSW_XSUBO | ksw::KSW_XSTART | if l_ms * opt.a < 250 { ksw::KSW_XBYTE } else { 0 } | (opt.min_seed_len * opt.a)
}

fn mate_skip(ctx: &Ctx, pes: &[PeStat; 4], a: &AlnReg, ma: &[AlnReg]) -> [bool; 4] {
    let mut skip = [false; 4];
    for r in 0..4 {
        skip[r] = pes[r].failed;
    }
    for m in ma.iter() {
        let (r, dist) = infer_dir(ctx.bns.l_pac, a.rb, m.rb);
        if dist >= pes[r].low as i64 && dist <= pes[r].high as i64 {
            skip[r] = true;
        }
    }
    skip
}

#[allow(clippy::too_many_arguments)]
fn matesw(ctx: &Ctx, pes: &[PeStat; 4], a: &AlnReg, ms: &[u8], ma: &mut Vec<AlnReg>, aux: &mut Aux, key: (u8, u32), memo: &[MateHit]) -> i32 {
    let opt = ctx.opt;
    let l_pac = ctx.bns.l_pac;
    let l_ms = ms.len() as i32;
    let skip = mate_skip(ctx, pes, a, ma);
    if skip.iter().all(|&s| s) {
        return 0;
    }
    let mut n = 0;
    let mut rid: i32 = i32::MIN; // uninitialised upstream; never equal to a real rid before first fetch
    let mut rev: Vec<u8> = Vec::new();
    let mut refseq = std::mem::take(&mut aux.rseq);
    for (r, &sk) in skip.iter().enumerate() {
        if sk {
            continue;
        }
        let is_rev = (r >> 1) != (r & 1);
        let hit = memo.iter().find(|h| h.key == (key.0, key.1, r as u8));
        let (rb, re, pre) = if let Some(h) = hit {
            rid = h.rid;
            (h.rb, h.re, Some(h.aln))
        } else {
            match mate_window(ctx, pes, a, l_ms, r, &mut refseq) {
                Some(w) => {
                    rid = w.rid;
                    (w.rb, w.re, None)
                }
                None => (0, 0, None),
            }
        };
        if a.rid == rid && re - rb >= opt.min_seed_len as i64 {
            let xtra = mate_xtra(opt, l_ms);
            let aln = match pre {
                Some(x) => x,
                None => {
                    crate::prof::count(1, 1);
                    mate_query(ms, r, &mut rev);
                    ksw::align2(&rev, &refseq, &opt.mat, opt.o_del, opt.e_del, opt.o_ins, opt.e_ins, xtra)
                }
            };
            crate::prof::count(3, 1);
            if aln.score >= opt.min_seed_len && aln.qb >= 0 {
                let mut b = AlnReg::default();
                b.rid = a.rid;
                b.is_alt = a.is_alt;
                b.qb = if is_rev { l_ms - (aln.qe + 1) } else { aln.qb };
                b.qe = if is_rev { l_ms - aln.qb } else { aln.qe + 1 };
                b.rb = if is_rev { (l_pac << 1) - (rb + aln.te as i64 + 1) } else { rb + aln.tb as i64 };
                b.re = if is_rev { (l_pac << 1) - (rb + aln.tb as i64) } else { rb + aln.te as i64 + 1 };
                b.score = aln.score;
                b.csub = aln.score2;
                b.secondary = -1;
                b.seedcov = (((b.re - b.rb).min((b.qe - b.qb) as i64)) >> 1) as i32;
                let mut i = 0;
                while i < ma.len() {
                    if ma[i].score < b.score {
                        break;
                    }
                    i += 1;
                }
                ma.insert(i, b);
            }
            n += 1;
        }
        if n > 0 {
            sort_dedup_patch(opt, None, &[], ma, aux);
        }
    }
    aux.rseq = refseq;
    n
}

/// Returns (o, sub, n_sub, z)
fn mem_pair(ctx: &Ctx, pes: &[PeStat; 4], a: &[Vec<AlnReg>; 2], id: u64, n_pri: [usize; 2]) -> (i32, i32, i32, [i32; 2]) {
    let opt = ctx.opt;
    let l_pac = ctx.bns.l_pac;
    let mut v: Vec<(u64, u64)> = Vec::new();
    for (r, ar) in a.iter().enumerate() {
        for (i, e) in ar.iter().enumerate().take(n_pri[r]) {
            let mut x = if e.rb < l_pac { e.rb } else { (l_pac << 1) - 1 - e.rb } as u64;
            x = (e.rid as u64) << 32 | (x.wrapping_sub(ctx.bns.anns[e.rid as usize].offset as u64));
            let y = (e.score as u64) << 32 | ((i as u64) << 2) | (((e.rb >= l_pac) as u64) << 1) | r as u64;
            v.push((x, y));
        }
    }
    v.sort_unstable();
    let mut y = [-1i64; 4];
    let mut u: Vec<(u64, u64)> = Vec::new();
    let idi = id as i32;
    let idsh = (idi.wrapping_shl(8)) as i64 as u64;
    for (i, &(vi0, vi1)) in v.iter().enumerate() {
        for r in 0..2u64 {
            let dir = (r << 1 | (vi1 >> 1 & 1)) as usize;
            if pes[dir].failed {
                continue;
            }
            let which = (r << 1 | ((vi1 & 1) ^ 1)) as usize;
            if y[which] < 0 {
                continue;
            }
            let mut k = y[which];
            while k >= 0 {
                let ku = k as usize;
                if (v[ku].1 & 3) as usize != which {
                    k -= 1;
                    continue;
                }
                let dist = vi0 as i64 - v[ku].0 as i64;
                if dist > pes[dir].high as i64 {
                    break;
                }
                if dist < pes[dir].low as i64 {
                    k -= 1;
                    continue;
                }
                let ns = (dist as f64 - pes[dir].avg) / pes[dir].std;
                let mut q = (((vi1 >> 32) + (v[ku].1 >> 32)) as f64
                    + 0.721 * (2.0 * c_erfc(ns.abs() * std::f64::consts::FRAC_1_SQRT_2)).ln() * opt.a as f64
                    + 0.499) as i32;
                if q < 0 {
                    q = 0;
                }
                let py = (ku as u64) << 32 | i as u64;
                let px = (q as u64) << 32 | (hash_64(py ^ idsh) & 0xffff_ffff);
                u.push((px, py));
                k -= 1;
            }
        }
        y[(v[i].1 & 3) as usize] = i as i64;
    }
    let mut z = [0i32; 2];
    if !u.is_empty() {
        let mut tmp = opt.a + opt.b;
        tmp = tmp.max(opt.o_del + opt.e_del);
        tmp = tmp.max(opt.o_ins + opt.e_ins);
        u.sort_unstable();
        let last = u[u.len() - 1];
        let i = (last.1 >> 32) as usize;
        let k = (last.1 & 0xffff_ffff) as usize;
        z[(v[i].1 & 1) as usize] = ((v[i].1 & 0xffff_ffff) >> 2) as i32;
        z[(v[k].1 & 1) as usize] = ((v[k].1 & 0xffff_ffff) >> 2) as i32;
        let ret = (last.0 >> 32) as i32;
        let sub = if u.len() > 1 { (u[u.len() - 2].0 >> 32) as i32 } else { 0 };
        let mut n_sub = 0;
        let mut ii = u.len() as isize - 2;
        while ii >= 0 {
            if sub - (u[ii as usize].0 >> 32) as i32 <= tmp {
                n_sub += 1;
            }
            ii -= 1;
        }
        (ret, sub, n_sub, z)
    } else {
        (0, 0, 0, z)
    }
}

#[inline]
fn raw_mapq(diff: i32, a: i32) -> i32 {
    (6.02 * diff as f64 / a as f64 + 0.499) as i32
}

/// mem_sam_pe: writes SAM for both ends into out0/out1.
#[allow(clippy::too_many_arguments)]
pub fn sam_pe(
    ctx: &Ctx,
    pes: &[PeStat; 4],
    id: u64,
    s: [&Read; 2],
    a: &mut [Vec<AlnReg>; 2],
    out0: &mut Vec<u8>,
    out1: &mut Vec<u8>,
    aux: &mut Aux,
    memo: &[MateHit],
) -> i32 {
    let opt = ctx.opt;
    let mut n = 0;
    let mut extra_flag = 1;
    if opt.flag & MEM_F_NO_RESCUE == 0 {
        let mut b: [Vec<AlnReg>; 2] = Default::default();
        for i in 0..2 {
            for j in 0..a[i].len() {
                if a[i][j].score >= a[i][0].score - opt.pen_unpaired {
                    b[i].push(a[i][j]);
                }
            }
        }
        for i in 0..2 {
            let mut j = 0;
            while j < b[i].len() && (j as i32) < opt.max_matesw {
                let ao = &mut a[1 - i];
                let _t = crate::prof::Timer::new(6);
                n += matesw(ctx, pes, &b[i][j], &s[1 - i].seq, ao, aux, (i as u8, j as u32), memo);
                j += 1;
            }
        }
    }
    let mut n_pri = [0usize; 2];
    n_pri[0] = mark_primary_se(opt, &mut a[0], (id << 1) as i64);
    n_pri[1] = mark_primary_se(opt, &mut a[1], (id << 1 | 1) as i64);
    if opt.flag & MEM_F_PRIMARY5 != 0 {
        reorder_primary5(opt.t, &mut a[0]);
        reorder_primary5(opt.t, &mut a[1]);
    }
    let mut paired_done = false;
    if opt.flag & MEM_F_NOPAIRING == 0 && n_pri[0] > 0 && n_pri[1] > 0 {
        let (o, mut subo, n_sub, mut z) = mem_pair(ctx, pes, a, id, n_pri);
        if o > 0 {
            let mut is_multi = [false; 2];
            for i in 0..2 {
                let mut j = 1;
                while j < n_pri[i] {
                    if a[i][j].secondary < 0 && a[i][j].score >= opt.t {
                        break;
                    }
                    j += 1;
                }
                is_multi[i] = j < n_pri[i];
            }
            if !(is_multi[0] || is_multi[1]) {
                let score_un = a[0][0].score + a[1][0].score - opt.pen_unpaired;
                subo = subo.max(score_un);
                let mut q_pe = raw_mapq(o - subo, opt.a);
                if n_sub > 0 {
                    q_pe -= (4.343 * ((n_sub + 1) as f64).ln() + 0.499) as i32;
                }
                q_pe = q_pe.clamp(0, 60);
                q_pe = (q_pe as f64 * (1.0 - 0.5 * (a[0][0].frac_rep as f64 + a[1][0].frac_rep as f64)) + 0.499) as i32;
                let mut q_se = [0i32; 2];
                if o > score_un {
                    for i in 0..2 {
                        let zi = z[i] as usize;
                        if a[i][zi].secondary >= 0 {
                            let sec = a[i][zi].secondary as usize;
                            a[i][zi].sub = a[i][sec].score;
                            a[i][zi].secondary = -2;
                        }
                        q_se[i] = approx_mapq_se(opt, &a[i][zi]);
                    }
                    for q in &mut q_se {
                        *q = if *q > q_pe { *q } else if q_pe < *q + 40 { q_pe } else { *q + 40 };
                    }
                    extra_flag |= 2;
                    for i in 0..2 {
                        let c = &a[i][z[i] as usize];
                        let cap = raw_mapq(c.score - c.csub, opt.a);
                        q_se[i] = q_se[i].min(cap);
                    }
                } else {
                    z = [0, 0];
                    q_se[0] = approx_mapq_se(opt, &a[0][0]);
                    q_se[1] = approx_mapq_se(opt, &a[1][0]);
                }
                for i in 0..2 {
                    let zi = z[i] as usize;
                    let k = a[i][zi].secondary_all;
                    if k >= 0 && (k as usize) < n_pri[i] {
                        for j in 0..a[i].len() {
                            if a[i][j].secondary_all == k || j == k as usize {
                                a[i][j].secondary_all = z[i];
                            }
                        }
                        a[i][zi].secondary_all = -1;
                    }
                }
                let xa: [Option<Vec<Option<Vec<u8>>>>; 2] = if opt.flag & MEM_F_ALL == 0 {
                    [gen_alt(ctx, &a[0], &s[0].seq, aux), gen_alt(ctx, &a[1], &s[1].seq, aux)]
                } else {
                    [None, None]
                };
                let xa_str = |i: usize, k: usize| -> Option<String> {
                    xa[i].as_ref().and_then(|v| v[k].as_ref().map(|s| String::from_utf8_lossy(s).into_owned()))
                };
                let mut h: [Aln; 2] = Default::default();
                let mut supp: [Option<Aln>; 2] = [None, None];
                for i in 0..2 {
                    let zi = z[i] as usize;
                    h[i] = reg2aln(ctx, &s[i].seq, Some(&a[i][zi]), aux);
                    h[i].mapq = q_se[i];
                    h[i].flag |= (0x40 << i) | extra_flag;
                    h[i].xa = xa_str(i, zi);
                    if n_pri[i] < a[i].len() {
                        let p = a[i][n_pri[i]];
                        if p.score < opt.t || p.secondary >= 0 || p.is_alt == 0 {
                            continue;
                        }
                        let mut g = reg2aln(ctx, &s[i].seq, Some(&p), aux);
                        g.flag |= 0x800 | (0x40 << i) | extra_flag;
                        g.xa = xa_str(i, n_pri[i]);
                        supp[i] = Some(g);
                    }
                }
                let [s0, s1] = supp;
                let [h0, h1] = h;
                if let Some(g) = s0 {
                    let list = [h0.clone(), g];
                    aln2sam(ctx, out0, s[0], &list, 0, Some(&h1));
                    aln2sam(ctx, out0, s[0], &list, 1, Some(&h1));
                } else {
                    aln2sam(ctx, out0, s[0], std::slice::from_ref(&h0), 0, Some(&h1));
                }
                if let Some(g) = s1 {
                    let list = [h1.clone(), g];
                    aln2sam(ctx, out1, s[1], &list, 0, Some(&h0));
                    aln2sam(ctx, out1, s[1], &list, 1, Some(&h0));
                } else {
                    aln2sam(ctx, out1, s[1], std::slice::from_ref(&h1), 0, Some(&h0));
                }
                check_names(s[0], s[1]);
                paired_done = true;
            }
        }
    }
    if paired_done {
        return n;
    }
    // no_pairing
    let mut h: [Aln; 2] = Default::default();
    for i in 0..2 {
        let mut which: i64 = -1;
        if !a[i].is_empty() {
            if a[i][0].score >= opt.t {
                which = 0;
            } else if n_pri[i] < a[i].len() && a[i][n_pri[i]].score >= opt.t {
                which = n_pri[i] as i64;
            }
        }
        h[i] = if which >= 0 {
            reg2aln(ctx, &s[i].seq, Some(&a[i][which as usize]), aux)
        } else {
            reg2aln(ctx, &s[i].seq, None, aux)
        };
    }
    if opt.flag & MEM_F_NOPAIRING == 0 && h[0].rid == h[1].rid && h[0].rid >= 0 {
        let (d, dist) = infer_dir(ctx.bns.l_pac, a[0][0].rb, a[1][0].rb);
        if !pes[d].failed && dist >= pes[d].low as i64 && dist <= pes[d].high as i64 {
            extra_flag |= 2;
        }
    }
    reg2sam(ctx, s[0], &a[0], 0x41 | extra_flag, Some(&h[1]), out0, aux);
    reg2sam(ctx, s[1], &a[1], 0x81 | extra_flag, Some(&h[0]), out1, aux);
    check_names(s[0], s[1]);
    n
}

fn check_names(a: &Read, b: &Read) {
    if a.name != b.name {
        eprintln!(
            "[E::mem_sam_pe] paired reads have different names: \"{}\", \"{}\"",
            String::from_utf8_lossy(&a.name),
            String::from_utf8_lossy(&b.name)
        );
        std::process::exit(1);
    }
}

/// Mate-rescue candidates of one pair, as mem_sam_pe would visit them, with
/// the skip test evaluated on the alignments before rescue. Rescue only adds
/// (and dedups) mate hits, so the real calls are almost always a subset;
/// anything missed is recomputed on the fly by `matesw`.
fn mate_candidates(ctx: &Ctx, pes: &[PeStat; 4], s: [&Read; 2], a: &[Vec<AlnReg>; 2], mut f: impl FnMut(u8, u32, u8, &AlnReg, &[u8])) {
    let opt = ctx.opt;
    if opt.flag & MEM_F_NO_RESCUE != 0 {
        return;
    }
    for i in 0..2 {
        if a[i].is_empty() {
            continue;
        }
        let mut j = 0u32;
        for x in a[i].iter() {
            if x.score < a[i][0].score - opt.pen_unpaired {
                continue;
            }
            if j as i32 >= opt.max_matesw {
                break;
            }
            let skip = mate_skip(ctx, pes, x, &a[1 - i]);
            for (r, &sk) in skip.iter().enumerate() {
                if !sk {
                    f(i as u8, j, r as u8, x, &s[1 - i].seq);
                }
            }
            j += 1;
        }
    }
}

pub type PairTask<'a> = (u64, [&'a Read; 2], [Vec<AlnReg>; 2], [Vec<u8>; 2]);

/// mem_sam_pe over a chunk of pairs with batched (inter-task SIMD) mate rescue.
/// `pairs[k]` = (id, reads, regions, outputs).
pub fn sam_pe_chunk(ctx: &Ctx, pes: &[PeStat; 4], pairs: &mut [PairTask<'_>], aux: &mut Aux) {
    let opt = ctx.opt;
    struct Pend {
        pair: u32,
        key: (u8, u32, u8),
        win: MateWin,
        q: Vec<u8>,
        t: Vec<u8>,
    }
    let mut pend: Vec<Pend> = Vec::new();
    let mut refseq = Vec::new();
    for (k, p) in pairs.iter().enumerate() {
        mate_candidates(ctx, pes, p.1, &p.2, |i, j, r, x, ms| {
            let l_ms = ms.len() as i32;
            if let Some(w) = mate_window(ctx, pes, x, l_ms, r as usize, &mut refseq) {
                if x.rid == w.rid && w.re - w.rb >= opt.min_seed_len as i64 {
                    let mut q = Vec::new();
                    mate_query(ms, r as usize, &mut q);
                    pend.push(Pend { pair: k as u32, key: (i, j, r), win: w, q, t: refseq.clone() });
                }
            }
        });
    }
    let mut hits: Vec<MateHit> = Vec::with_capacity(pend.len());
    if !pend.is_empty() {
        let _t = crate::prof::Timer::new(6);
        let jobs: Vec<crate::sw_batch::Job> =
            pend.iter().map(|p| crate::sw_batch::Job { q: &p.q, t: &p.t, xtra: mate_xtra(opt, p.q.len() as i32) }).collect();
        let mut out = Vec::new();
        crate::prof::count(0, jobs.len() as u64);
        crate::prof::count(2, jobs.iter().map(|j| (j.q.len() * j.t.len()) as u64).sum());
        crate::sw_batch::align2_batch(&jobs, &opt.mat, opt.o_del, opt.e_del, opt.o_ins, opt.e_ins, &mut aux.swb, &mut out);
        if std::env::var_os("BWAMEM_FAST_CHECK").is_some() {
            for (k, j) in jobs.iter().enumerate() {
                let r0 = ksw::align2_sse2(j.q, j.t, &opt.mat, opt.o_del, opt.e_del, opt.o_ins, opt.e_ins, j.xtra);
                let a = (r0.score, r0.te, r0.qe, r0.score2, r0.te2, r0.tb, r0.qb);
                let b = (out[k].score, out[k].te, out[k].qe, out[k].score2, out[k].te2, out[k].tb, out[k].qb);
                if a != b {
                    eprintln!("[check] mismatch ql {} tl {} xtra {:x} sse2 {:?} batch {:?}", j.q.len(), j.t.len(), j.xtra, a, b);
                }
            }
        }
        for (p, aln) in pend.iter().zip(out) {
            hits.push(MateHit { key: p.key, rb: p.win.rb, re: p.win.re, rid: p.win.rid, aln });
        }
    }
    let mut h0 = 0;
    for (k, p) in pairs.iter_mut().enumerate() {
        let mut h1 = h0;
        while h1 < pend.len() && pend[h1].pair == k as u32 {
            h1 += 1;
        }
        let (o0, o1) = p.3.split_at_mut(1);
        sam_pe(ctx, pes, p.0, p.1, &mut p.2, &mut o0[0], &mut o1[0], aux, &hits[h0..h1]);
        h0 = h1;
    }
}
