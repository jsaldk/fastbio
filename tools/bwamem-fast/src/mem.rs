//! Single-end BWA-MEM core: seeding, chaining, chain filtering, seed
//! extension, de-duplication, primary marking, CIGAR generation and SAM
//! formatting. Exact port of bwamem.c / bwamem_extra.c / bwa.c (0.7.17).

use crate::bntseq::{self, Bns, NST_NT4};
use crate::bwt::{Bwt, Intv};
use crate::ksw::{self, KswBuf};
use crate::opt::*;
use crate::util::{hash_64, introsort, KbKey, KbTree};

#[derive(Clone, Copy, Default, Debug)]
pub struct Seed {
    pub rbeg: i64,
    pub qbeg: i32,
    pub len: i32,
    pub score: i32,
}

#[derive(Clone, Default, Debug)]
pub struct Chain {
    pub seeds: Vec<Seed>,
    pub first: i32,
    pub rid: i32,
    pub w: i32,
    pub kept: i32,
    pub is_alt: bool,
    pub frac_rep: f32,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct AlnReg {
    pub rb: i64,
    pub re: i64,
    pub qb: i32,
    pub qe: i32,
    pub rid: i32,
    pub score: i32,
    pub truesc: i32,
    pub sub: i32,
    pub alt_sc: i32,
    pub csub: i32,
    pub sub_n: i32,
    pub w: i32,
    pub seedcov: i32,
    pub secondary: i32,
    pub secondary_all: i32,
    pub seedlen0: i32,
    pub n_comp: i32,
    pub is_alt: i32,
    pub frac_rep: f32,
    pub hash: u64,
}

#[derive(Clone, Default, Debug)]
pub struct Aln {
    pub pos: i64,
    pub rid: i32,
    pub flag: i32,
    pub is_rev: bool,
    pub is_alt: bool,
    pub mapq: i32,
    pub nm: i32,
    pub cigar: Vec<u32>,
    pub md: Vec<u8>,
    pub xa: Option<String>,
    pub score: i32,
    pub sub: i32,
    pub alt_sc: i32,
}

/// One input record (bseq1_t).
#[derive(Clone, Default)]
pub struct Read {
    pub name: Vec<u8>,
    pub comment: Option<Vec<u8>>,
    pub seq: Vec<u8>,
    pub qual: Option<Vec<u8>>,
    pub sam: Vec<u8>,
}

/// Per-thread scratch.
#[derive(Default)]
pub struct Aux {
    pub tree: Option<KbTree>,
    pub ksw: KswBuf,
    pub xb: ksw::ExtBuf,
    pub rseq: Vec<u8>,
    pub qs: Vec<u8>,
    pub rs: Vec<u8>,
    pub tmp: Vec<u8>,
    pub order: Vec<u32>,
    pub sa_in: Vec<u64>,
    pub sa_out: Vec<u64>,
    pub smem: Vec<SmemBuf>,
    pub swb: crate::sw_batch::Scratch,
}

pub struct Ctx<'a> {
    pub opt: &'a MemOpt,
    pub bwt: &'a Bwt,
    pub bns: &'a Bns,
    pub pac: &'a [u8],
    pub rg_id: &'a [u8],
}

// ---------------------------------------------------------------------------
// Seeding
// ---------------------------------------------------------------------------

/// Per-read SMEM scratch; `mem` holds the result of `collect_intv`.
#[derive(Default)]
pub struct SmemBuf {
    pub mem: Vec<Intv>,
    mem1: Vec<Intv>,
    prev: Vec<Intv>,
    curr: Vec<Intv>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SmemPhase {
    Pass1Start,
    SplitStart,
    SeedStart,
    SmemFwdWait,
    SmemBwdWait,
    SeedFwdWait,
    Done,
}

struct SmemLane {
    phase: SmemPhase,
    in_split: bool,
    x: usize,
    old_n: usize,
    i: isize,
    pidx: usize,
    ik: Intv,
    min_intv: u64,
    ret: usize,
}

impl SmemLane {
    #[inline]
    fn new(len: usize, min_seed_len: i32) -> Self {
        SmemLane {
            phase: if len as i32 >= min_seed_len { SmemPhase::Pass1Start } else { SmemPhase::Done },
            in_split: false,
            x: 0,
            old_n: 0,
            i: 0,
            pidx: 0,
            ik: Intv::default(),
            min_intv: 1,
            ret: 0,
        }
    }

    #[inline(always)]
    fn finish_smem_fwd(&mut self, bwt: &Bwt, seq: &[u8], buf: &mut SmemBuf) -> bool {
        buf.curr.reverse();
        self.ret = buf.curr[0].info as usize;
        std::mem::swap(&mut buf.prev, &mut buf.curr);
        self.i = self.x_anchor(buf) - 1;
        self.pidx = 0;
        buf.curr.clear();
        self.drive_bwd(bwt, seq, buf)
    }

    #[inline(always)]
    fn x_anchor(&self, buf: &SmemBuf) -> isize {
        if self.in_split {
            let p = buf.mem[self.x];
            let start = (p.info >> 32) as i32;
            let end = p.info as u32 as i32;
            ((start + end) >> 1) as isize
        } else {
            self.x as isize
        }
    }

    #[inline(always)]
    fn drive_fwd(&mut self, bwt: &Bwt, seq: &[u8], buf: &mut SmemBuf) -> bool {
        let len = seq.len();
        let ui = self.i as usize;
        if ui >= len {
            buf.curr.push(self.ik);
            return self.finish_smem_fwd(bwt, seq, buf);
        }
        if seq[ui] < 4 {
            let k = self.ik.x[1].wrapping_sub(1);
            bwt.prefetch(k);
            bwt.prefetch(k.wrapping_add(self.ik.x[2]));
            self.phase = SmemPhase::SmemFwdWait;
            true
        } else {
            buf.curr.push(self.ik);
            self.finish_smem_fwd(bwt, seq, buf)
        }
    }

    #[inline(always)]
    fn drive_bwd(&mut self, bwt: &Bwt, seq: &[u8], buf: &mut SmemBuf) -> bool {
        loop {
            if self.i < -1 {
                buf.mem1.reverse();
                return false; // smem1a finished
            }
            let c: i32 = if self.i < 0 {
                -1
            } else if seq[self.i as usize] < 4 {
                seq[self.i as usize] as i32
            } else {
                -1
            };
            while self.pidx < buf.prev.len() {
                let p = buf.prev[self.pidx];
                if c >= 0 {
                    let k = p.x[0].wrapping_sub(1);
                    bwt.prefetch(k);
                    bwt.prefetch(k.wrapping_add(p.x[2]));
                    self.phase = SmemPhase::SmemBwdWait;
                    return true;
                }
                if buf.curr.is_empty() && (buf.mem1.is_empty() || ((self.i + 1) as u64) < buf.mem1[buf.mem1.len() - 1].info >> 32) {
                    self.ik = p;
                    self.ik.info |= ((self.i + 1) as u64) << 32;
                    buf.mem1.push(self.ik);
                }
                self.pidx += 1;
            }
            if buf.curr.is_empty() {
                buf.mem1.reverse();
                return false;
            }
            std::mem::swap(&mut buf.prev, &mut buf.curr);
            buf.curr.clear();
            self.pidx = 0;
            self.i -= 1;
        }
    }

    #[inline(always)]
    fn start_smem1a(&mut self, bwt: &Bwt, seq: &[u8], buf: &mut SmemBuf, anchor: usize, min_intv: u64) -> bool {
        buf.mem1.clear();
        self.min_intv = min_intv.max(1);
        bwt.set_intv(seq[anchor], &mut self.ik);
        self.ik.info = (anchor + 1) as u64;
        buf.curr.clear();
        self.i = (anchor + 1) as isize;
        self.drive_fwd(bwt, seq, buf)
    }

    #[inline(always)]
    fn on_smem_done(&mut self, opt: &MemOpt, buf: &mut SmemBuf) {
        for m in buf.mem1.iter() {
            let slen = (m.info as u32 as i64 - (m.info >> 32) as i64) as i32;
            if slen >= opt.min_seed_len {
                buf.mem.push(*m);
            }
        }
        if !self.in_split {
            self.x = self.ret;
            self.phase = SmemPhase::Pass1Start;
        } else {
            self.x += 1;
            self.phase = SmemPhase::SplitStart;
        }
    }

    #[inline(always)]
    fn drive_seed(&mut self, bwt: &Bwt, seq: &[u8], opt: &MemOpt, buf: &mut SmemBuf) -> bool {
        let len = seq.len();
        let ui = self.i as usize;
        if ui >= len {
            self.x = len;
            self.phase = SmemPhase::SeedStart;
            return self.drive_outer(opt, bwt, seq, buf, 0);
        }
        if seq[ui] < 4 {
            let k = self.ik.x[1].wrapping_sub(1);
            bwt.prefetch(k);
            bwt.prefetch(k.wrapping_add(self.ik.x[2]));
            self.phase = SmemPhase::SeedFwdWait;
            true
        } else {
            self.x = ui + 1;
            self.phase = SmemPhase::SeedStart;
            false
        }
    }

    #[inline]
    fn drive_outer(&mut self, opt: &MemOpt, bwt: &Bwt, seq: &[u8], buf: &mut SmemBuf, split_len: i32) -> bool {
        let len = seq.len();
        loop {
            match self.phase {
                SmemPhase::Pass1Start => {
                    while self.x < len && seq[self.x] >= 4 {
                        self.x += 1;
                    }
                    if self.x < len {
                        self.in_split = false;
                        if self.start_smem1a(bwt, seq, buf, self.x, 1) {
                            return true;
                        }
                        self.on_smem_done(opt, buf);
                        continue;
                    }
                    self.old_n = buf.mem.len();
                    self.x = 0;
                    self.phase = SmemPhase::SplitStart;
                }
                SmemPhase::SplitStart => {
                    while self.x < self.old_n {
                        let p = buf.mem[self.x];
                        let start = (p.info >> 32) as i32;
                        let end = p.info as u32 as i32;
                        if end - start >= split_len && p.x[2] <= opt.split_width as u64 {
                            self.in_split = true;
                            let mid = ((start + end) >> 1) as usize;
                            if seq[mid] > 3 {
                                self.x += 1;
                                continue;
                            }
                            if self.start_smem1a(bwt, seq, buf, mid, p.x[2] + 1) {
                                return true;
                            }
                            self.on_smem_done(opt, buf);
                            continue;
                        }
                        self.x += 1;
                    }
                    if opt.max_mem_intv > 0 {
                        self.x = 0;
                        self.phase = SmemPhase::SeedStart;
                    } else {
                        introsort(&mut buf.mem, |a, b| a.info < b.info);
                        self.phase = SmemPhase::Done;
                        return false;
                    }
                }
                SmemPhase::SeedStart => {
                    while self.x < len && seq[self.x] >= 4 {
                        self.x += 1;
                    }
                    if self.x < len {
                        bwt.set_intv(seq[self.x], &mut self.ik);
                        self.i = (self.x + 1) as isize;
                        if self.i as usize >= len {
                            self.x = len;
                            continue;
                        }
                        if seq[self.i as usize] < 4 {
                            let k = self.ik.x[1].wrapping_sub(1);
                            bwt.prefetch(k);
                            bwt.prefetch(k.wrapping_add(self.ik.x[2]));
                            self.phase = SmemPhase::SeedFwdWait;
                            return true;
                        } else {
                            self.x = self.i as usize + 1;
                            continue;
                        }
                    }
                    introsort(&mut buf.mem, |a, b| a.info < b.info);
                    self.phase = SmemPhase::Done;
                    return false;
                }
                SmemPhase::Done => return false,
                _ => unreachable!(),
            }
        }
    }

    #[inline(always)]
    fn step(&mut self, opt: &MemOpt, bwt: &Bwt, seq: &[u8], buf: &mut SmemBuf, split_len: i32) -> bool {
        match self.phase {
            SmemPhase::SmemFwdWait => {
                let ui = self.i as usize;
                let c = 3 - seq[ui];
                let okc = bwt.extend_fwd_one(&self.ik, c);
                if okc.x[2] != self.ik.x[2] {
                    buf.curr.push(self.ik);
                    if okc.x[2] < self.min_intv {
                        if self.finish_smem_fwd(bwt, seq, buf) {
                            return true;
                        }
                        self.on_smem_done(opt, buf);
                        return self.drive_outer(opt, bwt, seq, buf, split_len);
                    }
                }
                self.ik = okc;
                self.ik.info = (ui + 1) as u64;
                self.i += 1;
                if self.drive_fwd(bwt, seq, buf) {
                    return true;
                }
                self.on_smem_done(opt, buf);
                self.drive_outer(opt, bwt, seq, buf, split_len)
            }
            SmemPhase::SmemBwdWait => {
                let p = buf.prev[self.pidx];
                let c = seq[self.i as usize];
                let (new_x0, new_x2) = bwt.extend_single(&p, c, true);
                if new_x2 < self.min_intv {
                    if buf.curr.is_empty() && (buf.mem1.is_empty() || ((self.i + 1) as u64) < buf.mem1[buf.mem1.len() - 1].info >> 32) {
                        self.ik = p;
                        self.ik.info |= ((self.i + 1) as u64) << 32;
                        buf.mem1.push(self.ik);
                    }
                } else if buf.curr.is_empty() || new_x2 != buf.curr[buf.curr.len() - 1].x[2] {
                    buf.curr.push(Intv { x: [new_x0, 0, new_x2], info: p.info });
                }
                self.pidx += 1;
                if self.drive_bwd(bwt, seq, buf) {
                    return true;
                }
                self.on_smem_done(opt, buf);
                self.drive_outer(opt, bwt, seq, buf, split_len)
            }
            SmemPhase::SeedFwdWait => {
                let ui = self.i as usize;
                let c = 3 - seq[ui];
                let okc = bwt.extend_fwd_one(&self.ik, c);
                if okc.x[2] < opt.max_mem_intv && (ui - self.x) as i32 >= opt.min_seed_len {
                    if okc.x[2] > 0 {
                        let mut m = okc;
                        m.info = ((self.x as u64) << 32) | (ui + 1) as u64;
                        buf.mem.push(m);
                    }
                    self.x = ui + 1;
                    self.phase = SmemPhase::SeedStart;
                    return self.drive_outer(opt, bwt, seq, buf, split_len);
                }
                self.ik = okc;
                self.i += 1;
                if self.drive_seed(bwt, seq, opt, buf) {
                    return true;
                }
                self.drive_outer(opt, bwt, seq, buf, split_len)
            }
            SmemPhase::Done => false,
            _ => self.drive_outer(opt, bwt, seq, buf, split_len),
        }
    }
}

/// collect_intv for several reads with their BWT cache misses interleaved via
/// an explicit zero-allocation lane state machine.
pub fn collect_intv_many(opt: &MemOpt, bwt: &Bwt, seqs: &[&[u8]], bufs: &mut [SmemBuf]) {
    let _t = crate::prof::Timer::new(0);
    let n = seqs.len();
    if n == 0 {
        return;
    }
    let split_len = ((opt.min_seed_len as f32 * opt.split_factor) as f64 + 0.499) as i32;
    let mut stack_lanes: [SmemLane; 32] = [const {
        SmemLane {
            phase: SmemPhase::Done,
            in_split: false,
            x: 0,
            old_n: 0,
            i: 0,
            pidx: 0,
            ik: Intv { x: [0; 3], info: 0 },
            min_intv: 1,
            ret: 0,
        }
    }; 32];
    let mut heap_lanes: Vec<SmemLane>;
    let lanes: &mut [SmemLane] = if n <= 32 {
        &mut stack_lanes[..n]
    } else {
        heap_lanes = (0..n).map(|k| SmemLane::new(seqs[k].len(), opt.min_seed_len)).collect();
        &mut heap_lanes[..]
    };
    let mut active = 0usize;
    for k in 0..n {
        bufs[k].mem.clear();
        lanes[k] = SmemLane::new(seqs[k].len(), opt.min_seed_len);
        if lanes[k].phase != SmemPhase::Done && lanes[k].drive_outer(opt, bwt, seqs[k], &mut bufs[k], split_len) {
            active += 1;
        }
    }
    while active > 0 {
        for k in 0..n {
            if lanes[k].phase == SmemPhase::Done {
                continue;
            }
            if !lanes[k].step(opt, bwt, seqs[k], &mut bufs[k], split_len) {
                active -= 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Chaining
// ---------------------------------------------------------------------------

fn test_and_merge(opt: &MemOpt, l_pac: i64, c: &mut Chain, p: &Seed, seed_rid: i32) -> bool {
    let last = *c.seeds.last().unwrap();
    let qend = last.qbeg as i64 + last.len as i64;
    let rend = last.rbeg + last.len as i64;
    if seed_rid != c.rid {
        return false;
    }
    let s0 = c.seeds[0];
    if p.qbeg >= s0.qbeg && (p.qbeg + p.len) as i64 <= qend && p.rbeg >= s0.rbeg && p.rbeg + p.len as i64 <= rend {
        return true;
    }
    if (last.rbeg < l_pac || s0.rbeg < l_pac) && p.rbeg >= l_pac {
        return false;
    }
    let x = (p.qbeg - last.qbeg) as i64;
    let y = p.rbeg - last.rbeg;
    if y >= 0
        && x - y <= opt.w as i64
        && y - x <= opt.w as i64
        && x - (last.len as i64) < opt.max_chain_gap as i64
        && y - (last.len as i64) < opt.max_chain_gap as i64
    {
        c.seeds.push(*p);
        return true;
    }
    false
}

pub fn chain_weight(c: &Chain) -> i32 {
    let mut w: i64 = 0;
    let mut end: i64 = 0;
    for s in &c.seeds {
        let qb = s.qbeg as i64;
        let l = s.len as i64;
        if qb >= end {
            w += l;
        } else if qb + l > end {
            w += qb + l - end;
        }
        end = end.max(qb + l);
    }
    let tmp = w;
    w = 0;
    end = 0;
    for s in &c.seeds {
        let l = s.len as i64;
        if s.rbeg >= end {
            w += l;
        } else if s.rbeg + l > end {
            w += s.rbeg + l - end;
        }
        end = end.max(s.rbeg + l);
    }
    let w = w.min(tmp) as i32;
    let w = if w < 1 << 30 { w } else { (1 << 30) - 1 };
    w & ((1 << 29) - 1) // stored in a 29-bit bitfield upstream
}

/// The suffix-array positions mem_chain visits, in its loop order.
fn push_lookups(opt: &MemOpt, mem: &[Intv], sa_in: &mut Vec<u64>) {
    for p in mem.iter() {
        let step: u64 = if p.x[2] > opt.max_occ as u64 { p.x[2] / opt.max_occ as u64 } else { 1 };
        let mut k = 0u64;
        let mut count = 0i32;
        while k < p.x[2] && count < opt.max_occ {
            sa_in.push(p.x[0] + k);
            k += step;
            count += 1;
        }
    }
}

/// mem_chain; `sa_pre` holds the SA values of every visited occurrence (in
/// loop order) when they were already resolved (GPU path).
pub fn mem_chain(ctx: &Ctx, seq: &[u8], mem: &[Intv], sa_pre: Option<&[u64]>, aux: &mut Aux) -> Vec<Chain> {
    let opt = ctx.opt;
    let len = seq.len() as i32;
    let l_pac = ctx.bns.l_pac;
    let mut chains: Vec<Chain> = Vec::new();
    if len < opt.min_seed_len {
        return chains;
    }
    let _t = crate::prof::Timer::new(2);
    let mut tree = aux.tree.take().unwrap_or_else(KbTree::new);
    tree.clear();
    let (mut b, mut e, mut l_rep) = (0i32, 0i32, 0i32);
    for p in mem.iter() {
        let sb = (p.info >> 32) as i32;
        let se = p.info as u32 as i32;
        if p.x[2] <= opt.max_occ as u64 {
            continue;
        }
        if sb > e {
            l_rep += e - b;
            b = sb;
            e = se;
        } else {
            e = e.max(se);
        }
    }
    l_rep += e - b;
    // gather all SA lookups in loop order, resolve them interleaved, then chain
    let mut sa_in = std::mem::take(&mut aux.sa_in);
    let mut sa_out = std::mem::take(&mut aux.sa_out);
    sa_in.clear();
    if sa_pre.is_none() {
        push_lookups(opt, mem, &mut sa_in);
        let _t = crate::prof::Timer::new(1);
        ctx.bwt.sa_batch(&sa_in, &mut sa_out);
    }
    let sa_vals: &[u64] = match sa_pre {
        Some(v) => v,
        None => &sa_out,
    };
    let mut si = 0usize;
    for p in mem.iter() {
        let slen = (p.info as u32 as i64 - (p.info >> 32) as i64) as i32;
        let step: u64 = if p.x[2] > opt.max_occ as u64 { p.x[2] / opt.max_occ as u64 } else { 1 };
        let mut k = 0u64;
        let mut count = 0i32;
        while k < p.x[2] && count < opt.max_occ {
            let rbeg = sa_vals[si] as i64;
            si += 1;
            let s = Seed { rbeg, qbeg: (p.info >> 32) as i32, len: slen, score: slen };
            let rid = ctx.bns.intv2rid(s.rbeg, s.rbeg + s.len as i64);
            if rid >= 0 {
                let mut to_add = true;
                if tree.n_keys > 0 {
                    if let Some(li) = tree.lower(rbeg) {
                        if test_and_merge(opt, l_pac, &mut chains[li as usize], &s, rid) {
                            to_add = false;
                        }
                    }
                }
                if to_add {
                    let mut seeds = Vec::with_capacity(4);
                    seeds.push(s);
                    let idx = chains.len() as u32;
                    chains.push(Chain {
                        seeds,
                        first: 0,
                        rid,
                        w: 0,
                        kept: 0,
                        is_alt: ctx.bns.anns[rid as usize].is_alt,
                        frac_rep: 0.0,
                    });
                    tree.put(KbKey { pos: rbeg, idx });
                }
            }
            k += step;
            count += 1;
        }
    }
    aux.sa_in = sa_in;
    aux.sa_out = sa_out;
    let mut order = std::mem::take(&mut aux.order);
    order.clear();
    tree.traverse(&mut order);
    aux.tree = Some(tree);
    let frac = l_rep as f32 / len as f32;
    let mut out = Vec::with_capacity(order.len());
    for &i in &order {
        let mut c = std::mem::take(&mut chains[i as usize]);
        c.frac_rep = frac;
        out.push(c);
    }
    aux.order = order;
    out
}

#[inline]
fn chn_beg(c: &Chain) -> i32 {
    c.seeds[0].qbeg
}
#[inline]
fn chn_end(c: &Chain) -> i32 {
    let l = c.seeds.last().unwrap();
    l.qbeg + l.len
}

pub fn chain_flt(opt: &MemOpt, a: &mut Vec<Chain>) {
    if a.is_empty() {
        return;
    }
    for c in a.iter_mut() {
        c.first = -1;
        c.kept = 0;
        c.w = chain_weight(c);
    }
    a.retain(|c| c.w >= opt.min_chain_weight);
    let n_chn = a.len();
    if n_chn == 0 {
        return;
    }
    // sort by weight (desc) with klib introsort; permute via indices
    let mut idx: Vec<u32> = (0..n_chn as u32).collect();
    {
        let w: Vec<i32> = a.iter().map(|c| c.w).collect();
        introsort(&mut idx, |x, y| w[*x as usize] > w[*y as usize]);
    }
    let mut sorted: Vec<Chain> = idx.iter().map(|&i| std::mem::take(&mut a[i as usize])).collect();
    std::mem::swap(a, &mut sorted);
    a[0].kept = 3;
    let mut chains: Vec<usize> = vec![0];
    for i in 1..n_chn {
        let mut large_ovlp = false;
        let mut k = 0;
        while k < chains.len() {
            let j = chains[k];
            let b_max = chn_beg(&a[j]).max(chn_beg(&a[i]));
            let e_min = chn_end(&a[j]).min(chn_end(&a[i]));
            if e_min > b_max && (!a[j].is_alt || a[i].is_alt) {
                let li = chn_end(&a[i]) - chn_beg(&a[i]);
                let lj = chn_end(&a[j]) - chn_beg(&a[j]);
                let min_l = li.min(lj);
                if ((e_min - b_max) as f32) >= min_l as f32 * opt.mask_level && min_l < opt.max_chain_gap {
                    large_ovlp = true;
                    if a[j].first < 0 {
                        a[j].first = i as i32;
                    }
                    if (a[i].w as f32) < a[j].w as f32 * opt.drop_ratio && a[j].w - a[i].w >= opt.min_seed_len << 1 {
                        break;
                    }
                }
            }
            k += 1;
        }
        if k == chains.len() {
            chains.push(i);
            a[i].kept = if large_ovlp { 2 } else { 3 };
        }
    }
    for &ci in &chains {
        let f = a[ci].first;
        if f >= 0 {
            a[f as usize].kept = 1;
        }
    }
    let mut i = 0usize;
    let mut k = 0i32;
    while i < n_chn {
        if a[i].kept == 0 || a[i].kept == 3 {
            i += 1;
            continue;
        }
        k += 1;
        if k >= opt.max_chain_extend {
            break;
        }
        i += 1;
    }
    while i < n_chn {
        if a[i].kept < 3 {
            a[i].kept = 0;
        }
        i += 1;
    }
    a.retain(|c| c.kept != 0);
}

// ---------------------------------------------------------------------------
// Seed SW filter (long reads only)
// ---------------------------------------------------------------------------

const MEM_SHORT_EXT: i32 = 50;
const MEM_SHORT_LEN: i32 = 200;
const MEM_HSP_COEF: f32 = 1.1;
const MEM_MINSC_COEF: f32 = 5.5;
const MEM_SEEDSW_COEF: f32 = 0.05;

fn seed_sw(ctx: &Ctx, query: &[u8], s: &Seed, aux: &mut Aux) -> i32 {
    let l_query = query.len() as i32;
    let l_pac = ctx.bns.l_pac;
    if s.len >= MEM_SHORT_LEN {
        return -1;
    }
    let mut qb = s.qbeg;
    let mut qe = s.qbeg + s.len;
    let mut rb = s.rbeg;
    let mut re = s.rbeg + s.len as i64;
    let mid = (rb + re) >> 1;
    qb -= MEM_SHORT_EXT;
    qb = qb.max(0);
    qe += MEM_SHORT_EXT;
    qe = qe.min(l_query);
    rb -= MEM_SHORT_EXT as i64;
    rb = rb.max(0);
    re += MEM_SHORT_EXT as i64;
    re = re.min(l_pac << 1);
    if rb < l_pac && l_pac < re {
        if mid < l_pac {
            re = l_pac;
        } else {
            rb = l_pac;
        }
    }
    if qe - qb >= MEM_SHORT_LEN || re - rb >= MEM_SHORT_LEN as i64 {
        return -1;
    }
    bntseq::fetch_seq(ctx.bns, ctx.pac, &mut rb, mid, &mut re, &mut aux.rseq);
    let o = ctx.opt;
    let x = ksw::align2(&query[qb as usize..qe as usize], &aux.rseq, &o.mat, o.o_del, o.e_del, o.o_ins, o.e_ins, ksw::KSW_XSTART);
    x.score
}

fn flt_chained_seeds(ctx: &Ctx, query: &[u8], chains: &mut [Chain], aux: &mut Aux) {
    let opt = ctx.opt;
    let l_query = query.len() as i32;
    let min_l: f64 = if opt.min_chain_weight != 0 {
        (MEM_HSP_COEF * opt.min_chain_weight as f32) as f64
    } else {
        MEM_MINSC_COEF as f64 * (l_query as f64).ln()
    };
    let min_hsp_score = (opt.a as f64 * min_l + 0.499) as i32;
    if min_l > (MEM_SEEDSW_COEF * l_query as f32) as f64 {
        return;
    }
    for c in chains.iter_mut() {
        let mut k = 0;
        for j in 0..c.seeds.len() {
            let mut s = c.seeds[j];
            s.score = seed_sw(ctx, query, &s, aux);
            if s.score < 0 || s.score >= min_hsp_score {
                s.score = if s.score < 0 { s.len * opt.a } else { s.score };
                c.seeds[k] = s;
                k += 1;
            }
        }
        c.seeds.truncate(k);
    }
}

// ---------------------------------------------------------------------------
// Chain -> alignment regions (seed extension)
// ---------------------------------------------------------------------------

#[inline]
fn cal_max_gap(opt: &MemOpt, qlen: i32) -> i32 {
    let l_del = (((qlen * opt.a - opt.o_del) as f64) / opt.e_del as f64 + 1.0) as i32;
    let l_ins = (((qlen * opt.a - opt.o_ins) as f64) / opt.e_ins as f64 + 1.0) as i32;
    let l = l_del.max(l_ins).max(1);
    l.min(opt.w << 1)
}

const MAX_BAND_TRY: i32 = 2;

pub fn chain2aln(ctx: &Ctx, query: &[u8], c: &Chain, av: &mut Vec<AlnReg>, aux: &mut Aux) {
    let opt = ctx.opt;
    let l_query = query.len() as i32;
    let l_pac = ctx.bns.l_pac;
    if c.seeds.is_empty() {
        return;
    }
    let mut rmax = [l_pac << 1, 0i64];
    let mut max = 0i64;
    for t in &c.seeds {
        let b = t.rbeg - (t.qbeg + cal_max_gap(opt, t.qbeg)) as i64;
        let e = t.rbeg
            + t.len as i64
            + ((l_query - t.qbeg - t.len) + cal_max_gap(opt, l_query - t.qbeg - t.len)) as i64;
        rmax[0] = rmax[0].min(b);
        rmax[1] = rmax[1].max(e);
        if t.len as i64 > max {
            max = t.len as i64;
        }
    }
    rmax[0] = rmax[0].max(0);
    rmax[1] = rmax[1].min(l_pac << 1);
    if rmax[0] < l_pac && l_pac < rmax[1] {
        if c.seeds[0].rbeg < l_pac {
            rmax[1] = l_pac;
        } else {
            rmax[0] = l_pac;
        }
    }
    let mut rseq = std::mem::take(&mut aux.rseq);
    let (mut r0, mut r1) = (rmax[0], rmax[1]);
    let rid = bntseq::fetch_seq(ctx.bns, ctx.pac, &mut r0, c.seeds[0].rbeg, &mut r1, &mut rseq);
    rmax = [r0, r1];
    debug_assert_eq!(rid, c.rid);
    let n = c.seeds.len();
    let mut srt: Vec<u64> = (0..n).map(|i| ((c.seeds[i].score as u32 as u64) << 32) | i as u64).collect();
    srt.sort_unstable();
    let mut qs = std::mem::take(&mut aux.qs);
    let mut rs = std::mem::take(&mut aux.rs);
    let mut k = n as isize - 1;
    while k >= 0 {
        let s = c.seeds[srt[k as usize] as u32 as usize];
        let mut i = 0;
        while i < av.len() {
            let p = &av[i];
            if s.rbeg < p.rb || s.rbeg + s.len as i64 > p.re || s.qbeg < p.qb || s.qbeg + s.len > p.qe {
                i += 1;
                continue;
            }
            if (s.len - p.seedlen0) as f64 > 0.1 * l_query as f64 {
                i += 1;
                continue;
            }
            let qd = (s.qbeg - p.qb) as i64;
            let rd = s.rbeg - p.rb;
            let max_gap = cal_max_gap(opt, if qd < rd { qd } else { rd } as i32);
            let w = max_gap.min(p.w) as i64;
            if qd - rd < w && rd - qd < w {
                break;
            }
            let qd = (p.qe - (s.qbeg + s.len)) as i64;
            let rd = p.re - (s.rbeg + s.len as i64);
            let max_gap = cal_max_gap(opt, if qd < rd { qd } else { rd } as i32);
            let w = max_gap.min(p.w) as i64;
            if qd - rd < w && rd - qd < w {
                break;
            }
            i += 1;
        }
        if i < av.len() {
            let mut i2 = k as usize + 1;
            while i2 < n {
                if srt[i2] == 0 {
                    i2 += 1;
                    continue;
                }
                let t = c.seeds[srt[i2] as u32 as usize];
                if (t.len as f64) < s.len as f64 * 0.95 {
                    i2 += 1;
                    continue;
                }
                if s.qbeg <= t.qbeg && s.qbeg + s.len - t.qbeg >= s.len >> 2 && (t.qbeg - s.qbeg) as i64 != t.rbeg - s.rbeg {
                    break;
                }
                if t.qbeg <= s.qbeg && t.qbeg + t.len - s.qbeg >= s.len >> 2 && (s.qbeg - t.qbeg) as i64 != s.rbeg - t.rbeg {
                    break;
                }
                i2 += 1;
            }
            if i2 == n {
                srt[k as usize] = 0;
                k -= 1;
                continue;
            }
        }
        let mut a = AlnReg { w: opt.w, score: -1, truesc: -1, rid: c.rid, ..Default::default() };
        let mut aw = [opt.w, opt.w];
        if s.qbeg != 0 {
            qs.clear();
            qs.extend(query[..s.qbeg as usize].iter().rev());
            let tmp = (s.rbeg - rmax[0]) as usize;
            rs.clear();
            rs.extend(rseq[..tmp].iter().rev());
            let mut r = ksw::ExtOut::default();
            for i in 0..MAX_BAND_TRY {
                let prev = a.score;
                aw[0] = opt.w << i;
                r = ksw::extend2_fast(
                    &mut aux.ksw, &mut aux.xb, &qs, &rs, &opt.mat, opt.o_del, opt.e_del, opt.o_ins, opt.e_ins, aw[0],
                    opt.pen_clip5, opt.zdrop, s.len * opt.a,
                );
                a.score = r.score;
                if a.score == prev || r.max_off < (aw[0] >> 1) + (aw[0] >> 2) {
                    break;
                }
            }
            if r.gscore <= 0 || r.gscore <= a.score - opt.pen_clip5 {
                a.qb = s.qbeg - r.qle;
                a.rb = s.rbeg - r.tle as i64;
                a.truesc = a.score;
            } else {
                a.qb = 0;
                a.rb = s.rbeg - r.gtle as i64;
                a.truesc = r.gscore;
            }
        } else {
            a.score = s.len * opt.a;
            a.truesc = a.score;
            a.qb = 0;
            a.rb = s.rbeg;
        }
        if s.qbeg + s.len != l_query {
            let sc0 = a.score;
            let qe = s.qbeg + s.len;
            let re = (s.rbeg + s.len as i64 - rmax[0]) as usize;
            let mut r = ksw::ExtOut::default();
            for i in 0..MAX_BAND_TRY {
                let prev = a.score;
                aw[1] = opt.w << i;
                r = ksw::extend2_fast(
                    &mut aux.ksw,
                    &mut aux.xb,
                    &query[qe as usize..],
                    &rseq[re..(rmax[1] - rmax[0]) as usize],
                    &opt.mat,
                    opt.o_del,
                    opt.e_del,
                    opt.o_ins,
                    opt.e_ins,
                    aw[1],
                    opt.pen_clip3,
                    opt.zdrop,
                    sc0,
                );
                a.score = r.score;
                if a.score == prev || r.max_off < (aw[1] >> 1) + (aw[1] >> 2) {
                    break;
                }
            }
            if r.gscore <= 0 || r.gscore <= a.score - opt.pen_clip3 {
                a.qe = qe + r.qle;
                a.re = rmax[0] + re as i64 + r.tle as i64;
                a.truesc += a.score - sc0;
            } else {
                a.qe = l_query;
                a.re = rmax[0] + re as i64 + r.gtle as i64;
                a.truesc += r.gscore - sc0;
            }
        } else {
            a.qe = l_query;
            a.re = s.rbeg + s.len as i64;
        }
        a.seedcov = 0;
        for t in &c.seeds {
            if t.qbeg >= a.qb && t.qbeg + t.len <= a.qe && t.rbeg >= a.rb && t.rbeg + t.len as i64 <= a.re {
                a.seedcov += t.len;
            }
        }
        a.w = aw[0].max(aw[1]);
        a.seedlen0 = s.len;
        a.frac_rep = c.frac_rep;
        av.push(a);
        k -= 1;
    }
    aux.qs = qs;
    aux.rs = rs;
    aux.rseq = rseq;
}

// ---------------------------------------------------------------------------
// CIGAR generation (bwa_gen_cigar2)
// ---------------------------------------------------------------------------

pub struct GenCigar {
    pub cigar: Vec<u32>,
    pub score: i32,
    pub nm: i32,
    pub md: Vec<u8>,
}

#[inline]
fn kputw(v: i64, s: &mut Vec<u8>) {
    put_int(s, v);
}

#[inline]
pub fn put_int(s: &mut Vec<u8>, v: i64) {
    let mut b = [0u8; 24];
    let neg = v < 0;
    let mut u = (v as i128).unsigned_abs();
    let mut i = b.len();
    if u == 0 {
        i -= 1;
        b[i] = b'0';
    }
    while u > 0 {
        i -= 1;
        b[i] = b'0' + (u % 10) as u8;
        u /= 10;
    }
    if neg {
        i -= 1;
        b[i] = b'-';
    }
    s.extend_from_slice(&b[i..]);
}

#[allow(clippy::too_many_arguments)]
pub fn gen_cigar2(
    opt: &MemOpt,
    w_: i32,
    l_pac: i64,
    pac: &[u8],
    query_in: &[u8],
    rb: i64,
    re: i64,
    want_cigar: bool,
    aux: &mut Aux,
) -> Option<GenCigar> {
    let l_query = query_in.len() as i32;
    let mat = &opt.mat;
    if l_query <= 0 || rb >= re || (rb < l_pac && re > l_pac) {
        return None;
    }
    let mut rseq = std::mem::take(&mut aux.tmp);
    let rlen = bntseq::get_seq(l_pac, pac, rb, re, &mut rseq);
    if re - rb != rlen {
        aux.tmp = rseq;
        return Some(GenCigar { cigar: vec![], score: 0, nm: -1, md: vec![] });
    }
    let mut q_rev: Vec<u8>;
    let query: &[u8] = if rb >= l_pac {
        q_rev = query_in.to_vec();
        q_rev.reverse();
        rseq.reverse();
        &q_rev
    } else {
        query_in
    };
    let mut cigar: Vec<u32> = Vec::new();
    let score;
    if l_query as i64 == re - rb && w_ == 0 {
        if want_cigar {
            cigar.push((l_query as u32) << 4);
        }
        let mut sc = 0i32;
        for i in 0..l_query as usize {
            sc += mat[rseq[i] as usize * 5 + query[i] as usize] as i32;
        }
        score = sc;
    } else {
        let max_ins = ((((l_query + 1) >> 1) * mat[0] as i32 - opt.o_ins) as f64 / opt.e_ins as f64 + 1.0) as i32;
        let max_del = ((((l_query + 1) >> 1) * mat[0] as i32 - opt.o_del) as f64 / opt.e_del as f64 + 1.0) as i32;
        let max_gap = max_ins.max(max_del).max(1);
        let mut w = (max_gap + (rlen as i32 - l_query).abs() + 1) >> 1;
        w = w.min(w_);
        let min_w = (rlen as i32 - l_query).abs() + 3;
        w = w.max(min_w);
        score = ksw::global2(&mut aux.ksw, query, &rseq, mat, opt.o_del, opt.e_del, opt.o_ins, opt.e_ins, w, &mut cigar);
        if !want_cigar {
            cigar.clear();
        }
    }
    let mut nm = -1;
    let mut md = Vec::new();
    if want_cigar {
        let int2base: &[u8; 5] = if rb < l_pac { b"ACGTN" } else { b"TGCAN" };
        let (mut x, mut y, mut u, mut n_mm, mut n_gap) = (0usize, 0usize, 0i64, 0, 0);
        let nc = cigar.len();
        for (k, &ck) in cigar.iter().enumerate() {
            let op = ck & 0xf;
            let len = (ck >> 4) as usize;
            if op == 0 {
                for i in 0..len {
                    if query[x + i] != rseq[y + i] {
                        put_int(&mut md, u);
                        md.push(int2base[rseq[y + i] as usize]);
                        n_mm += 1;
                        u = 0;
                    } else {
                        u += 1;
                    }
                }
                x += len;
                y += len;
            } else if op == 2 {
                if k > 0 && k < nc - 1 {
                    put_int(&mut md, u);
                    md.push(b'^');
                    for i in 0..len {
                        md.push(int2base[rseq[y + i] as usize]);
                    }
                    u = 0;
                    n_gap += len as i32;
                }
                y += len;
            } else if op == 1 {
                x += len;
                n_gap += len as i32;
            }
        }
        put_int(&mut md, u);
        nm = n_mm + n_gap;
    }
    aux.tmp = rseq;
    Some(GenCigar { cigar, score, nm, md })
}

// ---------------------------------------------------------------------------
// De-overlap
// ---------------------------------------------------------------------------

const PATCH_MAX_R_BW: f32 = 0.05;
const PATCH_MIN_SC_RATIO: f32 = 0.90;

fn patch_reg(ctx: Option<&Ctx>, query: &[u8], a: &AlnReg, b: &AlnReg, aux: &mut Aux) -> (i32, i32) {
    let ctx = match ctx {
        Some(c) => c,
        None => return (0, 0),
    };
    let opt = ctx.opt;
    let l_pac = ctx.bns.l_pac;
    if a.rb < l_pac && b.rb >= l_pac {
        return (0, 0);
    }
    if a.qb >= b.qb || a.qe >= b.qe || a.re >= b.re {
        return (0, 0);
    }
    let mut w = ((a.re - b.rb) - (a.qe - b.qb) as i64) as i32;
    w = w.abs();
    let mut r = (a.re - b.rb) as f64 / (b.re - a.rb) as f64 - (a.qe - b.qb) as f64 / (b.qe - a.qb) as f64;
    r = if r > 0.0 { r } else { -r };
    if a.re < b.rb || a.qe < b.qb {
        if w > opt.w << 1 || r >= PATCH_MAX_R_BW as f64 {
            return (0, 0);
        }
    } else if w > opt.w << 2 || r >= (PATCH_MAX_R_BW * 2.0) as f64 {
        return (0, 0);
    }
    w += a.w + b.w;
    w = w.min(opt.w << 2);
    let g = gen_cigar2(opt, w, l_pac, ctx.pac, &query[a.qb as usize..b.qe as usize], a.rb, b.re, false, aux);
    let score = g.map(|g| g.score).unwrap_or(0);
    let q_s = ((b.qe - a.qb) as f64 / ((b.qe - b.qb) + (a.qe - a.qb)) as f64 * (b.score + a.score) as f64 + 0.499) as i32;
    let r_s = ((b.re - a.rb) as f64 / ((b.re - b.rb) + (a.re - a.rb)) as f64 * (b.score + a.score) as f64 + 0.499) as i32;
    if (score as f64 / q_s.max(r_s) as f64) < PATCH_MIN_SC_RATIO as f64 {
        return (0, 0);
    }
    (score, w)
}

pub fn sort_dedup_patch(opt: &MemOpt, ctx: Option<&Ctx>, query: &[u8], a: &mut Vec<AlnReg>, aux: &mut Aux) {
    let n = a.len();
    if n <= 1 {
        return;
    }
    let max_chain_gap = opt.max_chain_gap;
    let mlr = opt.mask_level_redun;
    introsort(a, |x, y| x.re < y.re);
    for r in a.iter_mut() {
        r.n_comp = 1;
    }
    for i in 1..n {
        if a[i].rid != a[i - 1].rid || a[i].rb >= a[i - 1].re + max_chain_gap as i64 {
            continue;
        }
        let mut j = i as isize - 1;
        while j >= 0 && a[i].rid == a[j as usize].rid && a[i].rb < a[j as usize].re + max_chain_gap as i64 {
            let ju = j as usize;
            let (p, q) = (a[i], a[ju]);
            if q.qe == q.qb {
                j -= 1;
                continue;
            }
            let or = q.re - p.rb;
            let oq = if q.qb < p.qb { q.qe - p.qb } else { p.qe - q.qb } as i64;
            let mr = (q.re - q.rb).min(p.re - p.rb);
            let mq = ((q.qe - q.qb).min(p.qe - p.qb)) as i64;
            if (or as f32) > mlr * mr as f32 && (oq as f32) > mlr * mq as f32 {
                if p.score < q.score {
                    a[i].qe = a[i].qb;
                    break;
                } else {
                    a[ju].qe = a[ju].qb;
                }
            } else if q.rb < p.rb {
                let (score, w) = patch_reg(ctx, query, &q, &p, aux);
                if score > 0 {
                    let pp = &mut a[i];
                    pp.n_comp += q.n_comp + 1;
                    pp.seedcov = pp.seedcov.max(q.seedcov);
                    pp.sub = pp.sub.max(q.sub);
                    pp.csub = pp.csub.max(q.csub);
                    pp.qb = q.qb;
                    pp.rb = q.rb;
                    pp.truesc = score;
                    pp.score = score;
                    pp.w = w;
                    a[ju].qb = a[ju].qe;
                }
            }
            j -= 1;
        }
    }
    a.retain(|r| r.qe > r.qb);
    introsort(a, |x, y| x.score > y.score || (x.score == y.score && (x.rb < y.rb || (x.rb == y.rb && x.qb < y.qb))));
    for i in 1..a.len() {
        if a[i].score == a[i - 1].score && a[i].rb == a[i - 1].rb && a[i].qb == a[i - 1].qb {
            a[i].qe = a[i].qb;
        }
    }
    // keep a[0] unconditionally (upstream starts the compaction at i=1)
    let mut m = 1;
    for i in 1..a.len() {
        if a[i].qe > a[i].qb {
            a[m] = a[i];
            m += 1;
        }
    }
    a.truncate(m);
}

// ---------------------------------------------------------------------------
// Primary marking
// ---------------------------------------------------------------------------

fn mark_primary_se_core(opt: &MemOpt, n: usize, a: &mut [AlnReg], z: &mut Vec<i32>) {
    let mut tmp = opt.a + opt.b;
    tmp = tmp.max(opt.o_del + opt.e_del);
    tmp = tmp.max(opt.o_ins + opt.e_ins);
    z.clear();
    z.push(0);
    for i in 1..n {
        let mut k = 0;
        while k < z.len() {
            let j = z[k] as usize;
            let b_max = a[j].qb.max(a[i].qb);
            let e_min = a[j].qe.min(a[i].qe);
            if e_min > b_max {
                let min_l = (a[i].qe - a[i].qb).min(a[j].qe - a[j].qb);
                if (e_min - b_max) as f32 >= min_l as f32 * opt.mask_level {
                    if a[j].sub == 0 {
                        a[j].sub = a[i].score;
                    }
                    if a[j].score - a[i].score <= tmp && (a[j].is_alt != 0 || a[i].is_alt == 0) {
                        a[j].sub_n += 1;
                    }
                    break;
                }
            }
            k += 1;
        }
        if k == z.len() {
            z.push(i as i32);
        } else {
            a[i].secondary = z[k];
        }
    }
}

pub fn mark_primary_se(opt: &MemOpt, a: &mut [AlnReg], id: i64) -> usize {
    let n = a.len();
    if n == 0 {
        return 0;
    }
    let mut n_pri = 0usize;
    for (i, r) in a.iter_mut().enumerate() {
        r.sub = 0;
        r.alt_sc = 0;
        r.secondary = -1;
        r.secondary_all = -1;
        r.hash = hash_64((id + i as i64) as u64);
        if r.is_alt == 0 {
            n_pri += 1;
        }
    }
    introsort(a, |x, y| x.score > y.score || (x.score == y.score && (x.is_alt < y.is_alt || (x.is_alt == y.is_alt && x.hash < y.hash))));
    let mut z: Vec<i32> = Vec::new();
    mark_primary_se_core(opt, n, a, &mut z);
    for i in 0..n {
        a[i].secondary_all = i as i32;
        let sec = a[i].secondary;
        if a[i].is_alt == 0 && sec >= 0 && a[sec as usize].is_alt != 0 {
            a[i].alt_sc = a[sec as usize].score;
        }
    }
    if n_pri < n {
        z.resize(n, 0);
        if n_pri > 0 {
            introsort(a, |x, y| x.is_alt < y.is_alt || (x.is_alt == y.is_alt && (x.score > y.score || (x.score == y.score && x.hash < y.hash))));
        }
        for i in 0..n {
            z[a[i].secondary_all as usize] = i as i32;
        }
        for i in 0..n {
            if a[i].secondary >= 0 {
                a[i].secondary_all = z[a[i].secondary as usize];
                if a[i].is_alt != 0 {
                    a[i].secondary = i32::MAX;
                }
            } else {
                a[i].secondary_all = -1;
            }
        }
        if n_pri > 0 {
            for r in a[..n_pri].iter_mut() {
                r.sub = 0;
                r.secondary = -1;
            }
            mark_primary_se_core(opt, n_pri, a, &mut z);
        }
    } else {
        for r in a.iter_mut() {
            r.secondary_all = r.secondary;
        }
    }
    n_pri
}

// ---------------------------------------------------------------------------
// Mapping quality, region -> alignment
// ---------------------------------------------------------------------------

pub fn approx_mapq_se(opt: &MemOpt, a: &AlnReg) -> i32 {
    let mut sub = if a.sub != 0 { a.sub } else { opt.min_seed_len * opt.a };
    sub = if a.csub > sub { a.csub } else { sub };
    if sub >= a.score {
        return 0;
    }
    let l = if ((a.qe - a.qb) as i64) > a.re - a.rb { (a.qe - a.qb) as i64 } else { a.re - a.rb } as i32;
    let identity = 1.0 - ((l * opt.a - a.score) as f64) / (opt.a + opt.b) as f64 / l as f64;
    let mut mapq: i32;
    if a.score == 0 {
        mapq = 0;
    } else if opt.mapq_coef_len > 0.0 {
        let mut tmp: f64 = if (l as f32) < opt.mapq_coef_len { 1.0 } else { opt.mapq_coef_fac as f64 / (l as f64).ln() };
        tmp *= identity * identity;
        mapq = (6.02 * (a.score - sub) as f64 / opt.a as f64 * tmp * tmp + 0.499) as i32;
    } else {
        mapq = (30.0 * (1.0 - sub as f64 / a.score as f64) * (a.seedcov as f64).ln() + 0.499) as i32;
        mapq = if identity < 0.95 { (mapq as f64 * identity * identity + 0.499) as i32 } else { mapq };
    }
    if a.sub_n > 0 {
        mapq -= (4.343 * ((a.sub_n + 1) as f64).ln() + 0.499) as i32;
    }
    mapq = mapq.clamp(0, 60);
    (mapq as f64 * (1.0 - a.frac_rep as f64) + 0.499) as i32
}

#[inline]
fn infer_bw(l1: i32, l2: i32, score: i32, a: i32, q: i32, r: i32) -> i32 {
    if l1 == l2 && l1 * a - score < (q + r - a) << 1 {
        return 0;
    }
    let mut w = (((l1.min(l2) * a - score - q) as f64) / r as f64 + 2.0) as i32;
    if w < (l1 - l2).abs() {
        w = (l1 - l2).abs();
    }
    w
}

/// mem_reg2aln. `query` is 2-bit encoded (values 0..4).
pub fn reg2aln(ctx: &Ctx, query: &[u8], ar: Option<&AlnReg>, aux: &mut Aux) -> Aln {
    let opt = ctx.opt;
    let bns = ctx.bns;
    let l_query = query.len() as i32;
    let mut a = Aln::default();
    let ar = match ar {
        Some(r) if r.rb >= 0 && r.re >= 0 => r,
        _ => {
            a.rid = -1;
            a.pos = -1;
            a.flag |= 0x4;
            return a;
        }
    };
    let (qb, qe, rb, re) = (ar.qb, ar.qe, ar.rb, ar.re);
    a.mapq = if ar.secondary < 0 { approx_mapq_se(opt, ar) } else { 0 };
    if ar.secondary >= 0 {
        a.flag |= 0x100;
    }
    let tmp = infer_bw(qe - qb, (re - rb) as i32, ar.truesc, opt.a, opt.o_del, opt.e_del);
    let mut w2 = infer_bw(qe - qb, (re - rb) as i32, ar.truesc, opt.a, opt.o_ins, opt.e_ins);
    w2 = w2.max(tmp);
    if w2 > opt.w {
        w2 = w2.min(ar.w);
    }
    let mut i = 0;
    let mut last_sc = -(1 << 30);
    let mut g;
    loop {
        w2 = w2.min(opt.w << 2);
        g = {
            let _t = crate::prof::Timer::new(7);
            gen_cigar2(opt, w2, bns.l_pac, ctx.pac, &query[qb as usize..qe as usize], rb, re, true, aux)
        };
        let score = g.as_ref().map(|g| g.score).unwrap_or(0);
        if score == last_sc || w2 == opt.w << 2 {
            break;
        }
        last_sc = score;
        w2 <<= 1;
        i += 1;
        if !(i < 3 && score < ar.truesc - opt.a) {
            break;
        }
    }
    let g = g.unwrap_or(GenCigar { cigar: vec![], score: 0, nm: -1, md: vec![] });
    a.cigar = g.cigar;
    a.md = g.md;
    a.nm = g.nm;
    let (mut pos, is_rev) = bns.depos(if rb < bns.l_pac { rb } else { re - 1 });
    a.is_rev = is_rev;
    if !a.cigar.is_empty() {
        if a.cigar[0] & 0xf == 2 {
            pos += (a.cigar[0] >> 4) as i64;
            a.cigar.remove(0);
        } else if a.cigar[a.cigar.len() - 1] & 0xf == 2 {
            a.cigar.pop();
        }
    }
    if qb != 0 || qe != l_query {
        let clip5 = if is_rev { l_query - qe } else { qb };
        let clip3 = if is_rev { qb } else { l_query - qe };
        if clip5 != 0 {
            a.cigar.insert(0, (clip5 as u32) << 4 | 3);
        }
        if clip3 != 0 {
            a.cigar.push((clip3 as u32) << 4 | 3);
        }
    }
    a.rid = bns.pos2rid(pos);
    debug_assert_eq!(a.rid, ar.rid);
    a.pos = pos - bns.anns[a.rid as usize].offset;
    a.score = ar.score;
    a.sub = ar.sub.max(ar.csub);
    a.is_alt = ar.is_alt != 0;
    a.alt_sc = ar.alt_sc;
    // NM is a 22-bit unsigned field upstream
    a.nm &= (1 << 22) - 1;
    a
}

// ---------------------------------------------------------------------------
// XA tag
// ---------------------------------------------------------------------------

#[inline]
fn get_pri_idx(xa_drop_ratio: f32, a: &[AlnReg], i: usize) -> i32 {
    // upstream passes the ratio as a double parameter
    let k = a[i].secondary_all;
    if k >= 0 && a[i].score as f64 >= a[k as usize].score as f64 * xa_drop_ratio as f64 {
        return k;
    }
    -1
}

pub fn gen_alt(ctx: &Ctx, a: &[AlnReg], query: &[u8], aux: &mut Aux) -> Option<Vec<Option<Vec<u8>>>> {
    let opt = ctx.opt;
    let n = a.len();
    let mut cnt = vec![0i32; n];
    let mut has_alt = vec![false; n];
    let mut tot = 0;
    for i in 0..n {
        let r = get_pri_idx(opt.xa_drop_ratio, a, i);
        if r >= 0 {
            cnt[r as usize] += 1;
            tot += 1;
            if a[i].is_alt != 0 {
                has_alt[r as usize] = true;
            }
        }
    }
    if tot == 0 {
        return None;
    }
    let mut aln: Vec<Option<Vec<u8>>> = vec![None; n];
    for i in 0..n {
        let r = get_pri_idx(opt.xa_drop_ratio, a, i);
        if r < 0 {
            continue;
        }
        let r = r as usize;
        if cnt[r] > opt.max_xa_hits_alt || (!has_alt[r] && cnt[r] > opt.max_xa_hits) {
            continue;
        }
        let t = reg2aln(ctx, query, Some(&a[i]), aux);
        let s = aln[r].get_or_insert_with(Vec::new);
        s.extend_from_slice(ctx.bns.anns[t.rid as usize].name.as_bytes());
        s.push(b',');
        s.push(if t.is_rev { b'-' } else { b'+' });
        put_int(s, t.pos + 1);
        s.push(b',');
        for &c in &t.cigar {
            put_int(s, (c >> 4) as i64);
            s.push(b"MIDSHN"[(c & 0xf) as usize]);
        }
        s.push(b',');
        put_int(s, t.nm as i64);
        if opt.flag & MEM_F_XB != 0 {
            s.push(b',');
            put_int(s, t.score as i64);
        }
        s.push(b';');
    }
    Some(aln)
}

// ---------------------------------------------------------------------------
// SAM output
// ---------------------------------------------------------------------------

#[inline]
fn get_rlen(cigar: &[u32]) -> i64 {
    let mut l = 0i64;
    for &c in cigar {
        let op = c & 0xf;
        if op == 0 || op == 2 {
            l += (c >> 4) as i64;
        }
    }
    l
}

fn add_cigar(opt: &MemOpt, p: &Aln, n_cigar: usize, s: &mut Vec<u8>, which: usize) {
    if n_cigar > 0 {
        for &c in &p.cigar[..n_cigar] {
            let mut op = c & 0xf;
            if opt.flag & MEM_F_SOFTCLIP == 0 && !p.is_alt && (op == 3 || op == 4) {
                op = if which != 0 { 4 } else { 3 };
            }
            put_int(s, (c >> 4) as i64);
            s.push(b"MIDSH"[op as usize]);
        }
    } else {
        s.push(b'*');
    }
}

/// mem_aln2sam
pub fn aln2sam(ctx: &Ctx, out: &mut Vec<u8>, r: &Read, list: &[Aln], which: usize, m_: Option<&Aln>) {
    let opt = ctx.opt;
    let bns = ctx.bns;
    let p = &list[which];
    let mut p_flag = p.flag;
    let mut p_rid = p.rid;
    let mut p_pos = p.pos;
    let mut p_is_rev = p.is_rev;
    let mut p_ncig = p.cigar.len();
    let m = m_;
    let mut m_rid = m.map(|x| x.rid).unwrap_or(-1);
    let mut m_pos = m.map(|x| x.pos).unwrap_or(0);
    let mut m_is_rev = m.map(|x| x.is_rev).unwrap_or(false);
    let mut m_ncig = m.map(|x| x.cigar.len()).unwrap_or(0);
    p_flag |= if m.is_some() { 0x1 } else { 0 };
    p_flag |= if p_rid < 0 { 0x4 } else { 0 };
    p_flag |= if m.map(|x| x.rid < 0).unwrap_or(false) { 0x8 } else { 0 };
    if p_rid < 0 {
        if let Some(mm) = m {
            if mm.rid >= 0 {
                p_rid = mm.rid;
                p_pos = mm.pos;
                p_is_rev = mm.is_rev;
                p_ncig = 0;
            }
        }
    }
    if m.is_some() && m_rid < 0 && p_rid >= 0 {
        m_rid = p_rid;
        m_pos = p_pos;
        m_is_rev = p_is_rev;
        m_ncig = 0;
    }
    p_flag |= if p_is_rev { 0x10 } else { 0 };
    p_flag |= if m.is_some() && m_is_rev { 0x20 } else { 0 };

    out.extend_from_slice(&r.name);
    out.push(b'\t');
    put_int(out, ((p_flag & 0xffff) | if p_flag & 0x10000 != 0 { 0x100 } else { 0 }) as i64);
    out.push(b'\t');
    if p_rid >= 0 {
        out.extend_from_slice(bns.anns[p_rid as usize].name.as_bytes());
        out.push(b'\t');
        put_int(out, p_pos + 1);
        out.push(b'\t');
        put_int(out, p.mapq as i64);
        out.push(b'\t');
        add_cigar(opt, p, p_ncig, out, which);
    } else {
        out.extend_from_slice(b"*\t0\t0\t*");
    }
    out.push(b'\t');
    if let Some(mm) = m.filter(|_| m_rid >= 0) {
        if p_rid == m_rid {
            out.push(b'=');
        } else {
            out.extend_from_slice(bns.anns[m_rid as usize].name.as_bytes());
        }
        out.push(b'\t');
        put_int(out, m_pos + 1);
        out.push(b'\t');
        if p_rid == m_rid {
            let p0 = p_pos + if p_is_rev { get_rlen(&p.cigar[..p_ncig]) - 1 } else { 0 };
            let p1 = m_pos + if m_is_rev { get_rlen(&mm.cigar[..m_ncig]) - 1 } else { 0 };
            if m_ncig == 0 || p_ncig == 0 {
                out.push(b'0');
            } else {
                let d = if p0 > p1 { 1 } else if p0 < p1 { -1 } else { 0 };
                put_int(out, -(p0 - p1 + d));
            }
        } else {
            out.push(b'0');
        }
    } else {
        out.extend_from_slice(b"*\t0\t0");
    }
    out.push(b'\t');
    let l_seq = r.seq.len();
    if p_flag & 0x100 != 0 {
        out.extend_from_slice(b"*\t*");
    } else if !p_is_rev {
        let (mut qb, mut qe) = (0usize, l_seq);
        if p_ncig > 0 && which != 0 && opt.flag & MEM_F_SOFTCLIP == 0 && !p.is_alt {
            let c0 = p.cigar[0];
            if c0 & 0xf == 4 || c0 & 0xf == 3 {
                qb += (c0 >> 4) as usize;
            }
            let cl = p.cigar[p_ncig - 1];
            if cl & 0xf == 4 || cl & 0xf == 3 {
                qe -= (cl >> 4) as usize;
            }
        }
        const FWD: &[u8; 6] = b"ACGTN\0";
        out.reserve(qe - qb + 1 + r.qual.as_ref().map(|q| q.len()).unwrap_or(1));
        for &c in &r.seq[qb..qe] {
            out.push(FWD[(c as usize).min(5)]);
        }
        out.push(b'\t');
        match &r.qual {
            Some(q) => out.extend_from_slice(&q[qb..qe]),
            None => out.push(b'*'),
        }
    } else {
        let (mut qb, mut qe) = (0usize, l_seq);
        if p_ncig > 0 && which != 0 && opt.flag & MEM_F_SOFTCLIP == 0 && !p.is_alt {
            let c0 = p.cigar[0];
            if c0 & 0xf == 4 || c0 & 0xf == 3 {
                qe -= (c0 >> 4) as usize;
            }
            let cl = p.cigar[p_ncig - 1];
            if cl & 0xf == 4 || cl & 0xf == 3 {
                qb += (cl >> 4) as usize;
            }
        }
        const REV: &[u8; 6] = b"TGCAN\0";
        out.reserve(qe - qb + 1 + r.qual.as_ref().map(|q| q.len()).unwrap_or(1));
        for &c in r.seq[qb..qe].iter().rev() {
            out.push(REV[(c as usize).min(5)]);
        }
        out.push(b'\t');
        match &r.qual {
            Some(q) => out.extend(q[qb..qe].iter().rev()),
            None => out.push(b'*'),
        }
    }
    if p_ncig > 0 {
        out.extend_from_slice(b"\tNM:i:");
        put_int(out, p.nm as i64);
        out.extend_from_slice(b"\tMD:Z:");
        out.extend_from_slice(&p.md);
    }
    if let Some(mm) = m {
        if m_ncig > 0 {
            out.extend_from_slice(b"\tMC:Z:");
            add_cigar(opt, mm, m_ncig, out, which);
        }
    }
    if p.score >= 0 {
        out.extend_from_slice(b"\tAS:i:");
        put_int(out, p.score as i64);
    }
    if p.sub >= 0 {
        out.extend_from_slice(b"\tXS:i:");
        put_int(out, p.sub as i64);
    }
    if !ctx.rg_id.is_empty() {
        out.extend_from_slice(b"\tRG:Z:");
        out.extend_from_slice(ctx.rg_id);
    }
    if p_flag & 0x100 == 0 {
        let n = list.len();
        let mut i = 0;
        while i < n {
            if i != which && list[i].flag & 0x100 == 0 {
                break;
            }
            i += 1;
        }
        if i < n {
            out.extend_from_slice(b"\tSA:Z:");
            for (i, rr) in list.iter().enumerate() {
                if i == which || rr.flag & 0x100 != 0 {
                    continue;
                }
                out.extend_from_slice(bns.anns[rr.rid as usize].name.as_bytes());
                out.push(b',');
                put_int(out, rr.pos + 1);
                out.push(b',');
                out.push(if rr.is_rev { b'-' } else { b'+' });
                out.push(b',');
                for &c in &rr.cigar {
                    put_int(out, (c >> 4) as i64);
                    out.push(b"MIDSH"[(c & 0xf) as usize]);
                }
                out.push(b',');
                put_int(out, rr.mapq as i64);
                out.push(b',');
                put_int(out, rr.nm as i64);
                out.push(b';');
            }
        }
        if p.alt_sc > 0 {
            out.extend_from_slice(format!("\tpa:f:{:.3}", p.score as f64 / p.alt_sc as f64).as_bytes());
        }
    }
    if let Some(xa) = &p.xa {
        out.extend_from_slice(if opt.flag & MEM_F_XB != 0 { b"\tXB:Z:" } else { b"\tXA:Z:" });
        out.extend_from_slice(xa.as_bytes());
    }
    if let Some(c) = &r.comment {
        out.push(b'\t');
        out.extend_from_slice(c);
    }
    if opt.flag & MEM_F_REF_HDR != 0 && p_rid >= 0 && !bns.anns[p_rid as usize].anno.is_empty() {
        out.extend_from_slice(b"\tXR:Z:");
        for &b in bns.anns[p_rid as usize].anno.as_bytes() {
            out.push(if b == b'\t' { b' ' } else { b });
        }
    }
    out.push(b'\n');
}

pub fn reorder_primary5(t: i32, a: &mut [AlnReg]) {
    let mut n_pri = 0;
    for r in a.iter() {
        if r.secondary < 0 && r.is_alt == 0 && r.score >= t {
            n_pri += 1;
        }
    }
    if n_pri <= 1 {
        return;
    }
    let mut left_st = i32::MAX;
    let mut left_k: i32 = -1;
    for (k, p) in a.iter().enumerate() {
        if p.secondary >= 0 || p.is_alt != 0 || p.score < t {
            continue;
        }
        if p.qb < left_st {
            left_st = p.qb;
            left_k = k as i32;
        }
    }
    if left_k == 0 {
        return;
    }
    a.swap(0, left_k as usize);
    for p in a[1..].iter_mut() {
        if p.secondary == 0 {
            p.secondary = left_k;
        } else if p.secondary == left_k {
            p.secondary = 0;
        }
        if p.secondary_all == 0 {
            p.secondary_all = left_k;
        } else if p.secondary_all == left_k {
            p.secondary_all = 0;
        }
    }
}

/// mem_reg2sam: appends the SAM records of `r` to `r.sam`-like output buffer.
pub fn reg2sam(ctx: &Ctx, r: &Read, a: &[AlnReg], extra_flag: i32, m: Option<&Aln>, out: &mut Vec<u8>, aux: &mut Aux) {
    let opt = ctx.opt;
    let xa = if opt.flag & MEM_F_ALL == 0 { gen_alt(ctx, a, &r.seq, aux) } else { None };
    let mut aa: Vec<Aln> = Vec::new();
    for (k, p) in a.iter().enumerate() {
        if p.score < opt.t {
            continue;
        }
        if p.secondary >= 0 && (p.is_alt != 0 || opt.flag & MEM_F_ALL == 0) {
            continue;
        }
        if p.secondary >= 0 && p.secondary < i32::MAX && (p.score as f32) < a[p.secondary as usize].score as f32 * opt.drop_ratio {
            continue;
        }
        let mut q = reg2aln(ctx, &r.seq, Some(p), aux);
        q.xa = xa.as_ref().and_then(|v| v[k].as_ref().map(|s| String::from_utf8_lossy(s).into_owned()));
        q.flag |= extra_flag;
        if p.secondary >= 0 {
            q.sub = -1;
        }
        let l = aa.len();
        if l > 0 && p.secondary < 0 {
            q.flag |= if opt.flag & MEM_F_NO_MULTI != 0 { 0x10000 } else { 0x800 };
        }
        if opt.flag & MEM_F_KEEP_SUPP_MAPQ == 0 && l > 0 && p.is_alt == 0 && q.mapq > aa[0].mapq {
            q.mapq = aa[0].mapq;
        }
        aa.push(q);
    }
    if aa.is_empty() {
        let mut t = reg2aln(ctx, &r.seq, None, aux);
        t.flag |= extra_flag;
        aln2sam(ctx, out, r, std::slice::from_ref(&t), 0, m);
    } else {
        for k in 0..aa.len() {
            aln2sam(ctx, out, r, &aa, k, m);
        }
    }
}

/// Convert a read to 2-bit codes in place (mem_align1_core's first step).
pub fn encode_read(seq: &mut [u8]) {
    for c in seq.iter_mut() {
        *c = if *c < 4 { *c } else { NST_NT4[*c as usize] };
    }
}

/// Align a batch of encoded reads (mem_align1_core each), interleaving their
/// SMEM searches. Returns one region list per read.
pub fn align_reads(ctx: &Ctx, seqs: &[&[u8]], aux: &mut Aux) -> Vec<Vec<AlnReg>> {
    let mut bufs = std::mem::take(&mut aux.smem);
    bufs.resize_with(bufs.len().max(seqs.len()), SmemBuf::default);
    let opt = ctx.opt;
    collect_intv_many(opt, ctx.bwt, seqs, &mut bufs[..seqs.len()]);
    // resolve the SA lookups of the whole group in one interleaved batch
    let mut sa_in = std::mem::take(&mut aux.sa_in);
    let mut sa_out = std::mem::take(&mut aux.sa_out);
    sa_in.clear();
    let mut stack_bounds = [0usize; 33];
    let mut heap_bounds: Vec<usize>;
    let bounds: &mut [usize] = if seqs.len() <= 32 {
        &mut stack_bounds[..seqs.len() + 1]
    } else {
        heap_bounds = vec![0usize; seqs.len() + 1];
        &mut heap_bounds[..]
    };
    bounds[0] = 0;
    for (k, s) in seqs.iter().enumerate() {
        if s.len() as i32 >= opt.min_seed_len {
            push_lookups(opt, &bufs[k].mem, &mut sa_in);
        }
        bounds[k + 1] = sa_in.len();
    }
    {
        let _t = crate::prof::Timer::new(1);
        ctx.bwt.sa_batch(&sa_in, &mut sa_out);
    }
    let out = seqs
        .iter()
        .enumerate()
        .map(|(k, s)| align1_after_smem(ctx, s, &bufs[k].mem, Some(&sa_out[bounds[k]..bounds[k + 1]]), aux))
        .collect();
    aux.sa_in = sa_in;
    aux.sa_out = sa_out;
    aux.smem = bufs;
    out
}

/// mem_align1_core for a read seeded on the GPU: `iv` are its intervals in
/// collect_intv order before the sort (global indices `base..`).
pub fn align_read_seeded(ctx: &Ctx, seq: &[u8], iv: &[Intv], base: usize, view: &crate::gpu::SeedView, aux: &mut Aux) -> Vec<AlnReg> {
    // collect_intv ends with an (unstable) introsort on info; sorting
    // (interval, index) pairs with the same comparator gives the same order.
    let mut pairs: Vec<(Intv, u32)> = iv.iter().enumerate().map(|(k, v)| (*v, (base + k) as u32)).collect();
    introsort(&mut pairs, |a, b| a.0.info < b.0.info);
    let mem: Vec<Intv> = pairs.iter().map(|p| p.0).collect();
    let mut sa = Vec::new();
    for p in &pairs {
        sa.extend_from_slice(view.sa_of(p.1 as usize));
    }
    align1_after_smem(ctx, seq, &mem, Some(&sa), aux)
}

fn align1_after_smem(ctx: &Ctx, seq: &[u8], mem: &[Intv], sa_pre: Option<&[u64]>, aux: &mut Aux) -> Vec<AlnReg> {
    let mut chn = mem_chain(ctx, seq, mem, sa_pre, aux);
    {
        let _t = crate::prof::Timer::new(3);
        chain_flt(ctx.opt, &mut chn);
        flt_chained_seeds(ctx, seq, &mut chn, aux);
    }
    let mut regs: Vec<AlnReg> = Vec::new();
    {
        let _t = crate::prof::Timer::new(4);
        for c in &chn {
            chain2aln(ctx, seq, c, &mut regs, aux);
        }
    }
    let _t = crate::prof::Timer::new(5);
    sort_dedup_patch(ctx.opt, Some(ctx), seq, &mut regs, aux);
    for p in regs.iter_mut() {
        if p.rid >= 0 && ctx.bns.anns[p.rid as usize].is_alt {
            p.is_alt = 1;
        }
    }
    regs
}

#[allow(dead_code)]
fn _unused() {
    let _ = kputw;
    let mut v = vec![];
    kputw(0, &mut v);
}
