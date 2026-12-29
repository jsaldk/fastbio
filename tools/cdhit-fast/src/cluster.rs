//! Greedy incremental clustering with CD-HIT 4.8.1's exact (single-thread) semantics.
//!
//! CD-HIT's result depends on the order in which representatives are compared. With `-T 1`
//! every sequence (sorted long -> short) is compared against the table of earlier
//! representatives, candidates ordered by (first shared word, representative id). We keep
//! those semantics but evaluate in parallel windows:
//!   1. every window sequence is scanned against the representatives that existed before the
//!      window (independent, parallel);
//!   2. every window sequence is compared against the earlier window sequences that could
//!      still become representatives (parallel, speculative);
//!   3. a cheap sequential pass replays CD-HIT's decisions using those pair results.
//!
//! Pair outcomes never depend on clustering state, so the replay is exact.

use crate::check::{better_g1_aa, better_g1_est, est_ok, scan_table, Ctx, Hit, Pre, Query, Stats, TableRes, Worker, DEAD, PENDING, PRE};
use crate::dense::DenseTable;
use crate::gpu::{Gpu, HS};
use crate::options::Options;
use crate::par::par_map;
use crate::words::{comp_word, WordBatch, WordSlice, WordTable, REP_MASK};

pub const MAX_TABLE_SEQ: u64 = 4_000_000;

#[derive(Clone, Copy, Default)]
pub struct SeqState {
    pub redundant: bool,
    pub is_rep: bool,
    pub minus: bool,
    pub identity: f32,
    pub cid: i32,
    pub cov: [i32; 4],
}

pub struct Limits {
    pub max_items: u64,
    pub max_seqs: u64,
}

/// libstdc++ capacity of a CD-HIT `Vector` after `n` Append() calls.
pub fn vector_capacity(n: usize) -> u64 {
    let mut cap: u64 = 0;
    for k in 0..n as u64 {
        if k + 1 >= cap {
            let want = k + k / 5 + 1;
            if want > cap {
                cap = want;
            }
        }
    }
    cap
}

pub struct MemInput {
    pub n: u64,
    pub total_desc: u64,
    pub total_letter: u64,
    pub frag_no: u64,
    pub max_len: u64,
    pub extra: u64,
    pub naan: u64,
    pub comp_size: u64,
}

/// WorkingBuffer::total_bytes (an int in CD-HIT).
fn buffer_bytes(frag: u64, max_len: u64, est: bool, band_width: i32) -> u64 {
    let mut m: u64 = 21 * 21;
    if est {
        m *= m;
    }
    let mut band = max_len * max_len;
    if band > band_width as u64 {
        band = band_width as u64;
    }
    let frag = frag.min(MAX_TABLE_SEQ);
    let max_diag: u64 = 655360 * 2;
    let mut t: i64 = max_len as i64;
    t += (m * 4) as i64;
    t += (max_len * 4) as i64 * 2;
    t += (max_diag * 4) as i64 * 2;
    t += (max_len * 4) as i64;
    t += (max_len * 4) as i64;
    t += (max_len * 4) as i64;
    t += (m * 4) as i64;
    t += ((frag + 2) * 4) as i64;
    t += ((frag + 2) * 8) as i64;
    t += (max_len * (band * 4 + 16)) as i64;
    t += (max_len * (band * 4 + 16)) as i64;
    (t as i32) as i64 as u64
}

/// MinimalMemory + ComputeTableLimits for CD-HIT's single-thread path.
pub fn limits(o: &Options, mi: &MemInput, min_len: i64, typical_len: i64) -> Result<Limits, String> {
    let _ = min_len;
    let bsize = buffer_bytes(mi.frag_no, mi.max_len, o.is_est, o.band_width);
    let f = mi.frag_no.min(MAX_TABLE_SEQ);
    let mut mem_need: u64 = mi.n * 112 + mi.total_desc + mi.n + mi.extra;
    if !o.store_disk {
        mem_need += mi.total_letter + mi.n;
    }
    mem_need = mem_need.wrapping_add(bsize);
    mem_need += f * 16 + mi.naan * 16;
    mem_need += vector_capacity(mi.n as usize) * 8 + mi.n * 4 + mi.comp_size * 4;
    if o.max_memory != 0 && o.max_memory < mem_need + 50 {
        return Err(format!("not enough memory, please set -M option greater than {}\n", 50 + mem_need / 1_000_000));
    }
    let scale = 1.0f64;
    let mut max_sequences = (scale * MAX_TABLE_SEQ as f64) as u64;
    let inner = 500i32
        .wrapping_mul(mi.max_len as i32)
        .wrapping_add(500000i32.wrapping_mul(typical_len as i32))
        .wrapping_add(50000000);
    let mut max_entries = (scale * inner as f64) as u64;
    if o.max_memory != 0 {
        let frac = max_sequences as f64 / max_entries as f64;
        max_entries = (o.max_memory - mem_need) / 8;
        max_sequences = (max_entries as f64 * frac) as u64;
        max_sequences = max_sequences.clamp(MAX_TABLE_SEQ / 100, MAX_TABLE_SEQ);
    }
    if !o.quiet {
        println!("Table limit with the given memory limit:");
        println!("Max number of representatives: {}", max_sequences);
        println!("Max number of word counting entries: {}\n", max_entries);
    }
    Ok(Limits { max_items: max_entries, max_seqs: max_sequences })
}

/// Sorted sequence view.
pub struct Sorted<'a> {
    pub seq: Vec<&'a [u8]>,
}

impl<'a> Sorted<'a> {
    #[inline]
    pub fn len(&self, i: usize) -> i32 {
        self.seq[i].len() as i32
    }
}

pub struct Engine<'a> {
    pub ctx: &'a Ctx,
    pub opts: &'a Options,
    pub s: &'a Sorted<'a>,
    pub st: Vec<SeqState>,
    pub reps: Vec<u32>,
    pub workers: Vec<Worker>,
    pub window: usize,
    pub stats: Stats,
    pub gpu: Option<&'a Gpu>,
    /// waiting for a background CUDA initialisation to attach the GPU mid-run
    late: bool,
    /// seconds into clustering when the GPU took over (0 = from the start)
    pub attached_at: f64,
    t_start: std::time::Instant,
    gpu_out: Vec<u32>,
    /// timers: encode, scan, gpu filter, replay, remaining, insert, gpu host prep, gpu insert, gpu host post, eval
    pub tm: [f64; 10],
}

/// Result of a full CheckOne against one table under CD-HIT's sequential rules.
fn finalize_single(ctx: &Ctx, r: &TableRes) -> Option<Hit> {
    if ctx.est && !ctx.cluster_best {
        let f = r.a;
        let rv = if f.is_some() { r.r_lt } else { r.r_any };
        return rv.or(f);
    }
    r.a
}

fn min_key(a: Option<Hit>, b: Hit) -> Option<Hit> {
    match a {
        Some(x) if x.key() <= b.key() => Some(x),
        _ => Some(b),
    }
}

/// Block table: word index over local ids plus per-local-id metadata.
struct Block<'g> {
    table: WordTable,
    /// sorted sequence index per local id
    seq: Vec<u32>,
    /// DEAD / PRE / PENDING per local id
    class: Vec<u8>,
    /// cluster id per local id (valid for PRE)
    cid: Vec<i32>,
    live: usize,
    naan: usize,
    dead_postings: usize,
    /// device-resident index instead of `table` (GPU mode)
    gpu: Option<&'g Gpu>,
    /// dense count vectors instead of `table` (short words)
    dense: Option<DenseTable>,
    /// postings held by the GPU / dense index
    ext_size: usize,
    t_add: f64,
    /// CD-HIT's WordTable::size (postings of representatives only)
    cd_size: u64,
    nrep: usize,
    last_len: Option<i32>,
}

impl<'g> Block<'g> {
    /// `gpu`: the device holds the candidate index (sparse posting lists, or a copy of the
    /// dense table when `dense`). The CPU dense table is kept in both modes.
    fn new(naan: usize, gpu: Option<&'g Gpu>, dense: bool) -> Block<'g> {
        let table = WordTable::new(if gpu.is_some() || dense { 1 } else { naan });
        let dense = if dense { Some(DenseTable::new(naan)) } else { None };
        if let Some(g) = gpu {
            match &dense {
                Some(d) => g.dense_reset(d.stride),
                None => g.reset(naan),
            }
        }
        Block { table, seq: Vec::new(), class: Vec::new(), cid: Vec::new(), live: 0, dead_postings: 0, gpu, dense, ext_size: 0, t_add: 0.0, naan, cd_size: 0, nrep: 0, last_len: None }
    }
    fn external(&self) -> bool {
        self.gpu.is_some() || self.dense.is_some()
    }
    fn size(&self) -> usize {
        if self.external() {
            self.ext_size
        } else {
            self.table.size
        }
    }
    fn fresh(&self) -> usize {
        if self.external() {
            0
        } else {
            self.table.fresh_size()
        }
    }
    fn fresh_words(&self) -> usize {
        if self.external() {
            0
        } else {
            self.table.fresh_words()
        }
    }
    /// Provisionally insert window members (local ids first, first + 1, ...).
    fn add_window(&mut self, first: u32, wls: &WordBatch, threads: usize) {
        let t = std::time::Instant::now();
        if let Some(d) = self.dense.as_mut() {
            debug_assert_eq!(d.len(), first as usize);
            for k in 0..wls.len() {
                let wl = wls.get(k);
                d.push(wl);
                self.ext_size += npost(wl) as usize;
            }
            if let Some(g) = self.gpu {
                g.dense_add(d.rows(first as usize, d.len()), wls.len());
            }
        } else {
            match self.gpu {
                None => {
                    self.table.add_batch(first, wls, threads);
                }
                Some(g) => {
                    let mut trip: Vec<u32> = Vec::new();
                    for k in 0..wls.len() {
                        let wl = wls.get(k);
                        let r = first + k as u32;
                        for (&c, &n) in wl.codes.iter().zip(wl.counts.iter()) {
                            if n != 0 && c >= 0 {
                                trip.extend_from_slice(&[c as u32, r, n]);
                            }
                        }
                    }
                    self.ext_size += trip.len() / 3;
                    g.add(&trip);
                }
            }
        }
        if self.gpu.is_some() {
            self.t_add += t.elapsed().as_secs_f64();
        }
    }
    fn clear(&mut self, threads: usize) {
        self.ext_size = 0;
        if let Some(d) = self.dense.as_mut() {
            d.clear();
            if let Some(g) = self.gpu {
                g.dense_reset(d.stride);
            }
        } else {
            match self.gpu {
                None => self.table.clear_par(threads),
                Some(g) => g.reset(self.naan),
            }
        }
        self.seq.clear();
        self.class.clear();
        self.cid.clear();
        self.live = 0;
        self.dead_postings = 0;
        self.cd_size = 0;
        self.nrep = 0;
        self.last_len = None;
    }
    fn compact(&mut self, threads: usize) {
        let mut remap = vec![u32::MAX; self.seq.len()];
        let mut n = 0u32;
        for (l, &c) in self.class.iter().enumerate() {
            if c != DEAD {
                remap[l] = n;
                n += 1;
            }
        }
        if let Some(d) = self.dense.as_mut() {
            d.remap(&remap);
            if let Some(g) = self.gpu {
                g.dense_remap(&remap);
            }
            self.ext_size -= self.dead_postings;
        } else {
            match self.gpu {
                None => self.table.compact(&remap, threads),
                Some(g) => {
                    g.remap(&remap);
                    self.ext_size -= self.dead_postings;
                }
            }
        }
        let mut seq = Vec::with_capacity(n as usize);
        let mut class = Vec::with_capacity(n as usize);
        let mut cid = Vec::with_capacity(n as usize);
        for (l, &r) in remap.iter().enumerate().take(self.seq.len()) {
            if r != u32::MAX {
                seq.push(self.seq[l]);
                class.push(self.class[l]);
                cid.push(self.cid[l]);
            }
        }
        self.seq = seq;
        self.class = class;
        self.cid = cid;
        self.dead_postings = 0;
    }
}

fn npost(wl: WordSlice<'_>) -> u64 {
    wl.counts.iter().zip(wl.codes.iter()).filter(|(&c, &w)| c != 0 && w >= 0).count() as u64
}

impl<'a> Engine<'a> {
    pub fn new(ctx: &'a Ctx, opts: &'a Options, s: &'a Sorted<'a>, threads: usize, gpu: Option<&'a Gpu>, late: bool) -> Engine<'a> {
        let n = s.seq.len();
        let workers = (0..threads.max(1)).map(|_| Worker::new(opts.naa as usize, opts.is_est)).collect();
        let window = std::env::var("CDHIT_FAST_WINDOW").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let e = Engine {
            ctx,
            opts,
            s,
            st: vec![SeqState::default(); n],
            reps: Vec::new(),
            workers,
            window,
            stats: Stats::default(),
            gpu,
            late,
            attached_at: 0.0,
            t_start: std::time::Instant::now(),
            tm: [0.0; 10],
            gpu_out: Vec::new(),
        };
        if let Some(g) = gpu {
            e.gpu_setup(g);
        }
        e
    }

    /// Sequences and alignment parameters for the device.
    fn gpu_setup(&self, g: &Gpu) {
        let s = self.s;
        let n = s.seq.len();
        let total: usize = (0..n).map(|i| s.len(i) as usize).sum();
        let mut res = Vec::with_capacity(total);
        let mut offs = Vec::with_capacity(n + 1);
        offs.push(0u64);
        for i in 0..n {
            res.extend_from_slice(s.seq[i]);
            offs.push(res.len() as u64);
        }
        g.seqs(&res, &offs);
        if std::env::var("CDHIT_FAST_GPU_DP").map(|v| v != "0").unwrap_or(true) {
            g.dp_params(&self.ctx.mat, &self.ctx.alnp);
        }
    }

    /// Move a running block onto the GPU once a background initialisation has finished.
    /// Only called between windows, when every block entry is a settled representative or
    /// dead. Returns true when the GPU took over.
    fn poll_attach(&mut self, blk: &mut Block<'a>, threads: usize) -> bool {
        if !self.late {
            return false;
        }
        let g = match crate::gpu::probe_done() {
            None => return false,
            Some(g) => g,
        };
        self.late = false;
        let g = match g {
            None => return false,
            Some(g) => g,
        };
        if blk.dead_postings > 0 || blk.fresh() > 0 {
            blk.compact(threads);
        }
        self.gpu_setup(g);
        match blk.dense.as_ref() {
            Some(d) => {
                g.dense_reset(d.stride);
                g.dense_add(d.rows(0, d.len()), d.len());
            }
            None => {
                g.reset(blk.naan);
                let ids: Vec<usize> = blk.seq.iter().map(|&x| x as usize).collect();
                let wls = self.encode_all(&ids);
                let mut trip: Vec<u32> = Vec::new();
                for l in 0..wls.len() {
                    let wl = wls.get(l);
                    for (&c, &n) in wl.codes.iter().zip(wl.counts.iter()) {
                        if n != 0 && c >= 0 {
                            trip.extend_from_slice(&[c as u32, l as u32, n]);
                        }
                    }
                }
                blk.ext_size = trip.len() / 3;
                g.add(&trip);
                blk.table = WordTable::new(1);
            }
        }
        blk.gpu = Some(g);
        self.gpu = Some(g);
        self.attached_at = self.t_start.elapsed().as_secs_f64();
        true
    }

    fn encode_all(&mut self, ids: &[usize]) -> WordBatch {
        let s = self.s;
        let naa = self.workers[0].enc.naa;
        let n = ids.len();
        let mut offs = Vec::with_capacity(n + 1);
        offs.push(0usize);
        let mut total = 0usize;
        for &id in ids {
            let len = s.seq[id].len();
            if len >= naa {
                total += len - naa + 1;
            }
            offs.push(total);
        }
        let mut codes = vec![0i32; total];
        let mut counts = vec![0u32; total];
        let mut skips = vec![0i32; n];
        let nt = self.workers.len().max(1).min(n.max(1)).min(crate::par::pool().threads());
        if nt <= 1 || n <= 1 {
            let w = &mut self.workers[0];
            for k in 0..n {
                let (a, b) = (offs[k], offs[k + 1]);
                skips[k] = w.enc.encode_into(s.seq[ids[k]], &mut codes[a..b], &mut counts[a..b]);
            }
        } else {
            let wp = self.workers.as_mut_ptr() as usize;
            let cp = codes.as_mut_ptr() as usize;
            let np = counts.as_mut_ptr() as usize;
            let sp = skips.as_mut_ptr() as usize;
            let next = std::sync::atomic::AtomicUsize::new(0);
            let off_ref = &offs;
            crate::par::par_threads(nt, &|tid: usize| {
                let w = unsafe { &mut *(wp as *mut Worker).add(tid) };
                loop {
                    let a0 = next.fetch_add(64, std::sync::atomic::Ordering::Relaxed);
                    if a0 >= n {
                        break;
                    }
                    let b0 = (a0 + 64).min(n);
                    for k in a0..b0 {
                        let (a, b) = (off_ref[k], off_ref[k + 1]);
                        let len = b - a;
                        let cs = unsafe { std::slice::from_raw_parts_mut((cp as *mut i32).add(a), len) };
                        let ns = unsafe { std::slice::from_raw_parts_mut((np as *mut u32).add(a), len) };
                        let sk = w.enc.encode_into(s.seq[ids[k]], cs, ns);
                        unsafe { *(sp as *mut i32).add(k) = sk };
                    }
                }
            });
        }
        WordBatch { offs, codes, counts, skips }
    }

    /// Scan queries against the block table; query k only sees local ids < limits[k].
    /// GPU pipeline for a batch: candidates (sparse or dense count), diag_test and its
    /// threshold on the device. Returns per query and strand the surviving candidates in
    /// CD-HIT order with their diag_test results.
    #[allow(clippy::type_complexity)]
    fn gpu_filter(&mut self, ids: &[usize], wls: &WordBatch, blk: &Block, limits: Option<&[u32]>) -> (Vec<[Vec<(u32, u32)>; 2]>, Vec<[Vec<Pre>; 2]>) {
        let gpu = self.gpu.unwrap();
        let t_prep = std::time::Instant::now();
        let ctx = self.ctx;
        let s = self.s;
        let ns = if ctx.option_r { 2 } else { 1 };
        let naa = ctx.naa as usize;
        let dense = blk.dense.as_ref();
        let level = crate::simd::c_level();
        let bw = ctx.band_width as u32;
        // per query: header template, word triples, host-side candidates for big dense queries
        let parts: Vec<(Vec<u32>, [u32; HS], Vec<(u32, u32)>, Vec<(u32, u32)>)> = par_map(&mut self.workers, ids.len(), 16, |w, k| {
            let i = ids[k];
            let len = s.len(i);
            let limit = limits.map(|l| l[k]).unwrap_or(u32::MAX);
            let mut h = [0u32; HS];
            let mut v = Vec::new();
            let (mut c0, mut c1) = (Vec::new(), Vec::new());
            if ctx.min_control > len || limit == 0 {
                h[12] = 2; // no candidates at all
                return (v, h, c0, c1);
            }
            let wl = wls.get(k);
            let req = ctx.required(len, None, wl.skip, 0);
            let aan_no = wl.codes.len() as i64;
            let kmax = (aan_no + 1 - req.aan as i64).clamp(-1, i32::MAX as i64) as i32;
            let mut big = false;
            for st in 0..ns {
                for (j, (&c, &n)) in wl.codes.iter().zip(wl.counts.iter()).enumerate() {
                    if n != 0 && c >= 0 {
                        let ww = if st == 0 { c } else { comp_word(c, naa) };
                        v.extend_from_slice(&[ww as u32, n, j as u32]);
                        big |= n > 255;
                    }
                }
            }
            h[2] = limit;
            h[3] = req.aan.max(0) as u32;
            h[4] = kmax as u32;
            h[5] = i as u32;
            h[7] = len as u32;
            h[8] = req.aa1 as u32;
            h[9] = req.aas as u32;
            h[10] = bw;
            if let (Some(d), true) = (dense, big) {
                // saturated byte counts would not be exact: count this query on the CPU
                h[12] = 1;
                d.cands(level, &mut w.dq, wl.codes, wl.counts, req.aan, limit, &blk.class, &mut c0);
                if ns == 2 {
                    let cc: Vec<i32> = wl.codes.iter().map(|&c| if c < 0 { c } else { comp_word(c, naa) }).collect();
                    d.cands(level, &mut w.dq, &cc, wl.counts, req.aan, limit, &blk.class, &mut c1);
                }
            }
            (v, h, c0, c1)
        });
        let mut hdr: Vec<u32> = Vec::with_capacity(ids.len() * ns * HS);
        let mut words: Vec<u32> = Vec::new();
        let mut extra: Vec<u32> = Vec::new();
        let mut slot_of: Vec<(usize, usize)> = Vec::new();
        for (k, (v, h, c0, c1)) in parts.iter().enumerate() {
            if h[12] == 2 {
                continue;
            }
            let nw = v.len() / 3 / ns;
            for st in 0..ns {
                let slot = slot_of.len() as u32;
                let mut hh = *h;
                hh[0] = (words.len() / 3) as u32;
                words.extend_from_slice(&v[3 * nw * st..3 * nw * (st + 1)]);
                hh[1] = (words.len() / 3) as u32;
                hh[6] = st as u32;
                hdr.extend_from_slice(&hh);
                slot_of.push((k, st));
                if h[12] == 1 {
                    for &(r, j0) in if st == 0 { c0 } else { c1 } {
                        extra.extend_from_slice(&[slot, r, j0]);
                    }
                }
            }
        }
        self.tm[6] += t_prep.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let mut out = std::mem::take(&mut self.gpu_out);
        gpu.block(&blk.seq, &blk.class);
        gpu.filter(dense.is_some(), &mut hdr, &words, &extra, ctx.est, ctx.cluster_thd, &mut out);
        self.tm[2] += t.elapsed().as_secs_f64();
        let t_post = std::time::Instant::now();
        // bucket survivor records by slot, then sort each query's lists by (j0, rep) in parallel
        const RS: usize = crate::gpu::RS;
        let nslot = slot_of.len();
        let mut start = vec![0u32; nslot + 1];
        for o in out.chunks_exact(RS) {
            start[o[0] as usize + 1] += 1;
        }
        for k in 0..nslot {
            start[k + 1] += start[k];
        }
        let mut fill = start.clone();
        let mut idx = vec![0u32; out.len() / RS];
        for (i, o) in out.chunks_exact(RS).enumerate() {
            let f = &mut fill[o[0] as usize];
            idx[*f as usize] = i as u32;
            *f += 1;
        }
        let mut slot_for = vec![[u32::MAX; 2]; ids.len()];
        for (sl, &(k, st)) in slot_of.iter().enumerate() {
            slot_for[k][st] = sl as u32;
        }
        let res: Vec<([Vec<(u32, u32)>; 2], [Vec<Pre>; 2])> = par_map(&mut self.workers, ids.len(), 64, |_, k| {
            let mut c = [Vec::new(), Vec::new()];
            let mut d = [Vec::new(), Vec::new()];
            for st in 0..2 {
                let sl = slot_for[k][st];
                if sl == u32::MAX {
                    continue;
                }
                let mut l: Vec<(u32, u32, u32)> = idx[start[sl as usize] as usize..start[sl as usize + 1] as usize]
                    .iter()
                    .map(|&i| {
                        let o = &out[RS * i as usize..];
                        (o[2], o[1], i)
                    })
                    .collect();
                l.sort_unstable();
                c[st] = l.iter().map(|&(j0, r, _)| (r, j0)).collect();
                d[st] = l
                    .iter()
                    .map(|&(_, _, i)| {
                        let o = &out[RS * i as usize + 3..RS * i as usize + 15];
                        let mut x: Pre = [0; 12];
                        for (d, &v) in x.iter_mut().zip(o) {
                            *d = v as i32;
                        }
                        x
                    })
                    .collect();
            }
            (c, d)
        });
        self.gpu_out = out;
        let (cands, diags): (Vec<_>, Vec<_>) = res.into_iter().unzip();
        self.tm[8] += t_post.elapsed().as_secs_f64();
        (cands, diags)
    }

    /// Dense-filter candidates for a batch (forward and, with -r 1, reverse strand).
    fn dense_cands(&mut self, ids: &[usize], wls: &WordBatch, blk: &Block, limits: Option<&[u32]>) -> Vec<[Vec<(u32, u32)>; 2]> {
        let ctx = self.ctx;
        let s = self.s;
        let d = blk.dense.as_ref().unwrap();
        let level = crate::simd::c_level();
        par_map(&mut self.workers, ids.len(), 2, |w, k| {
            let mut r = [Vec::new(), Vec::new()];
            let len = s.len(ids[k]);
            let limit = limits.map(|l| l[k]).unwrap_or(u32::MAX);
            if ctx.min_control > len || limit == 0 {
                return r;
            }
            let wl = wls.get(k);
            let req = ctx.required(len, None, wl.skip, 0);
            d.cands(level, &mut w.dq, wl.codes, wl.counts, req.aan, limit, &blk.class, &mut r[0]);
            if ctx.option_r {
                let cc: Vec<i32> = wl.codes.iter().map(|&c| if c < 0 { c } else { comp_word(c, ctx.naa as usize) }).collect();
                d.cands(level, &mut w.dq, &cc, wl.counts, req.aan, limit, &blk.class, &mut r[1]);
            }
            r
        })
    }

    fn scan_many(&mut self, ids: &[usize], wls: &WordBatch, blk: &mut Block, limits: Option<&[u32]>) -> Vec<TableRes> {
        let blk = &*blk;
        let (pre, pdiag) = if blk.gpu.is_some() {
            let (c, d) = self.gpu_filter(ids, wls, blk, limits);
            (Some(c), Some(d))
        } else if blk.dense.is_some() {
            (Some(self.dense_cands(ids, wls, blk, limits)), None)
        } else {
            (None, None)
        };
        let pre = pre.as_ref();
        let pdiag = pdiag.as_ref();
        let t_eval = std::time::Instant::now();
        let ctx = self.ctx;
        let s = self.s;
        let st = &self.st;
        let nloc = blk.seq.len();
        let res = par_map(&mut self.workers, ids.len(), 2, |w, k| {
            w.pre_on = pre.is_some();
            w.pre_i = 0;
            if let Some(p) = pre {
                w.pre[0].clone_from(&p[k][0]);
                w.pre[1].clone_from(&p[k][1]);
            }
            match pdiag {
                Some(d) => {
                    w.pre_diag[0].clone_from(&d[k][0]);
                    w.pre_diag[1].clone_from(&d[k][1]);
                }
                None => {
                    w.pre_diag[0].clear();
                    w.pre_diag[1].clear();
                }
            }
            let i = ids[k];
            let len = s.len(i);
            if ctx.min_control > len {
                return TableRes::default();
            }
            let limit = limits.map(|l| l[k]).unwrap_or(u32::MAX);
            if limit == 0 {
                return TableRes::default();
            }
            let wl = wls.get(k);
            let req = ctx.required(len, None, wl.skip, 0);
            let q = Query { seq: s.seq[i], wl, req, ident0: st[i].identity };
            w.begin();
            scan_table(w, ctx, &q, &blk.table, nloc, limit, |r| {
                let r = r as usize;
                (s.seq[blk.seq[r] as usize], r as u32, blk.class[r])
            })
        });
        self.tm[9] += t_eval.elapsed().as_secs_f64();
        res
    }

    pub fn run(&mut self, lim: &Limits) {
        let n = self.s.seq.len();
        let ctx = self.ctx;
        let naan = self.workers[0].enc.naan();
        let threads = self.workers.len();
        let dense = naan <= crate::dense::MAX_NAAN && std::env::var("CDHIT_FAST_DENSE").map(|v| v != "0").unwrap_or(true);
        let mut blk = Block::new(naan, self.gpu, dense);
        let fixed_window = self.window;
        let pick_window = |gpu: bool| if fixed_window > 0 { fixed_window } else if gpu { 8192 } else { (threads * 128).clamp(512, 16384) };
        let mut window = pick_window(self.gpu.is_some());
        let tmax = lim.max_seqs as i64;
        let mut shrunk_stage = 0u8;
        let mut i = 0usize;
        while i < n {
            let redundancy = ((self.reps.len() as f64 + 1.0) / (i as f64 + 1.0)) as f32;
            let mut m = i;
            let mut sum: u64 = 0;
            let mut items: u64 = 0;
            while m < n && ((sum as f32) * redundancy) < lim.max_seqs as f32 && items < lim.max_items {
                if !self.st[m].redundant {
                    items += ((self.s.len(m) as f32) * redundancy) as u64;
                    sum += 1;
                }
                m += 1;
            }
            if !self.opts.quiet {
                println!("comparing sequences from  {:>9}  to  {:>9}", i, m);
            }
            // ---- ClusterOne over [i, m) in windows
            let mut pos = i;
            let mut broke_at: Option<usize> = None;
            while pos < m && broke_at.is_none() {
                if self.poll_attach(&mut blk, threads) {
                    window = pick_window(true);
                }
                let wend = (pos + window).min(m);
                let ids: Vec<usize> = (pos..wend).filter(|&k| !self.st[k].redundant).collect();
                pos = wend;
                if ids.is_empty() {
                    continue;
                }
                let head_len = self.s.len(ids[0]);
                if (shrunk_stage == 0 && head_len < 4096) || (shrunk_stage == 1 && head_len < 1024) {
                    let cap_lim = if shrunk_stage == 0 { 262_144 } else { 65_536 };
                    let drop_acc16 = shrunk_stage == 1;
                    shrunk_stage += 1;
                    let wp = self.workers.as_mut_ptr() as usize;
                    let nt = self.workers.len();
                    crate::par::par_threads(nt, &|tid| {
                        let w = unsafe { &mut *(wp as *mut Worker).add(tid) };
                        w.sc.shrink_oversized(cap_lim);
                        if drop_acc16 {
                            w.acc16 = Vec::new();
                            w.acc32 = Vec::new();
                            w.seen = Vec::new();
                            w.seen_reps.shrink_to(4096);
                        }
                    });
                }
                let tq = std::time::Instant::now();
                let wls = self.encode_all(&ids);
                self.tm[0] += tq.elapsed().as_secs_f64();
                // provisional insertion of the whole window
                let tq = std::time::Instant::now();
                if !blk.external() && blk.seq.len() + ids.len() > REP_MASK as usize {
                    blk.compact(threads);
                }
                let first = blk.seq.len() as u32;
                blk.add_window(first, &wls, threads);
                for &id in &ids {
                    blk.seq.push(id as u32);
                    blk.class.push(PENDING);
                    blk.cid.push(-1);
                }
                self.tm[5] += tq.elapsed().as_secs_f64();
                // one scan per window sequence: settled reps + earlier window members
                let tq = std::time::Instant::now();
                let limits: Vec<u32> = (0..ids.len()).map(|k| first + k as u32).collect();
                let res = self.scan_many(&ids, &wls, &mut blk, Some(&limits));
                self.tm[1] += tq.elapsed().as_secs_f64();
                // sequential replay of CD-HIT's decisions
                let tq = std::time::Instant::now();
                let mut decided = ids.len();
                for k in 0..ids.len() {
                    let id = ids[k];
                    let loc = first as usize + k;
                    let len = self.s.len(id);
                    let blocked = matches!(blk.last_len, Some(l) if len < ctx.min_red(l)) || ctx.min_control > len;
                    let mut hit = if blocked { None } else { self.combine(&res[k], &blk, self.st[id].identity) };
                    if !blocked && !res[k].deferred.is_empty() {
                        let cut = hit.map(|h| h.key()).unwrap_or((u32::MAX, u32::MAX));
                        let mut aap_reset = false;
                        let mut req_cache = None;
                        for &(ord, pos) in &res[k].deferred {
                            if (pos, ord) >= cut {
                                break;
                            }
                            debug_assert_ne!(blk.class[ord as usize], PENDING);
                            if blk.class[ord as usize] != PRE {
                                continue;
                            }
                            let req = *req_cache.get_or_insert_with(|| ctx.required(len, None, wls.get(k).skip, 0));
                            let w = &mut self.workers[0];
                            if !aap_reset {
                                w.aap_ready = false;
                                w.aapc_ready = false;
                                aap_reset = true;
                            }
                            let rep_seq = self.s.seq[blk.seq[ord as usize] as usize];
                            if let Some((ident, cov)) = w.eval(ctx, &req, self.s.seq[id], rep_seq, false, None) {
                                hit = Some(Hit { ident, pos, ord, minus: false, cov });
                                break;
                            }
                        }
                    }
                    let st = &mut self.st[id];
                    let mut became_rep = false;
                    if let Some(h) = hit {
                        st.identity = h.ident;
                        st.cid = blk.cid[h.ord as usize];
                        st.cov = h.cov;
                        st.minus = h.minus;
                        if !ctx.cluster_best {
                            st.redundant = true;
                        }
                    } else if st.identity > 0.0 && ctx.cluster_best {
                        st.redundant = true;
                    } else {
                        let cid = self.reps.len() as i32;
                        st.cid = cid;
                        st.identity = 0.0;
                        st.is_rep = true;
                        self.reps.push(id as u32);
                        blk.class[loc] = PRE;
                        blk.cid[loc] = cid;
                        blk.live += 1;
                        blk.nrep += 1;
                        blk.cd_size += npost(wls.get(k));
                        blk.last_len = Some(len);
                        became_rep = true;
                    }
                    if !became_rep {
                        blk.class[loc] = DEAD;
                        blk.dead_postings += npost(wls.get(k)) as usize;
                    }
                    if became_rep && (blk.cd_size >= lim.max_items || blk.nrep as i64 >= tmax) {
                        broke_at = Some(id + 1);
                        decided = k + 1;
                        break;
                    }
                }
                for k in decided..ids.len() {
                    blk.class[first as usize + k] = DEAD;
                    blk.dead_postings += npost(wls.get(k)) as usize;
                }
                if blk.external() {
                    if blk.dead_postings > blk.size() / 2 + 1_000_000 {
                        blk.compact(threads);
                    }
                } else {
                    let sz = blk.size();
                    let (dead_lim, fresh_lim) = if sz >= 100_000_000 {
                        (6_000_000usize, 10_000_000usize)
                    } else {
                        ((sz / 6).clamp(2_000_000, 8_000_000), 20_000_000usize)
                    };
                    if blk.dead_postings > dead_lim || blk.fresh_words() > fresh_lim {
                        blk.compact(threads);
                    }
                }
                self.tm[3] += tq.elapsed().as_secs_f64();
            }
            i = broke_at.unwrap_or(m);
            if blk.nrep == 0 {
                blk.clear(threads);
                continue;
            }
            // ---- remaining sequences against the finished block table
            let tq = std::time::Instant::now();
            if blk.dead_postings > 0 || blk.fresh() > 0 {
                blk.compact(threads);
            }
            if self.poll_attach(&mut blk, threads) {
                window = pick_window(true);
            }
            let last_len = blk.last_len.unwrap();
            let mut ids: Vec<usize> = Vec::new();
            for j in i..n {
                if self.st[j].redundant {
                    continue;
                }
                if last_len > ctx.len_upper_bound(self.s.len(j)) {
                    // CD-HIT breaks here after checking j, which cannot hit; so do all later ones
                    break;
                }
                ids.push(j);
            }
            let minred = ctx.min_red(last_len);
            ids.retain(|&j| self.s.len(j) >= minred);
            for part in ids.chunks(16384) {
                let part: Vec<usize> = part.to_vec();
                let wls = self.encode_all(&part);
                let res = self.scan_many(&part, &wls, &mut blk, None);
                for (k, r) in res.iter().enumerate() {
                    if let Some(h) = finalize_single(ctx, r) {
                        let st = &mut self.st[part[k]];
                        st.identity = h.ident;
                        st.cid = blk.cid[h.ord as usize];
                        st.cov = h.cov;
                        st.minus = h.minus;
                        if !ctx.cluster_best {
                            st.redundant = true;
                        }
                    }
                }
            }
            blk.clear(threads);
            self.tm[4] += tq.elapsed().as_secs_f64();
        }
        self.tm[7] += blk.t_add;
        for w in &self.workers {
            self.stats.add(&w.stats);
        }
    }

    /// Merge settled-table result with speculative window hits (representatives only).
    fn combine(&self, r: &TableRes, blk: &Block, ident0: f32) -> Option<Hit> {
        let ctx = self.ctx;
        let is_rep = |h: &Hit| blk.class[h.ord as usize] == PRE;
        if !ctx.cluster_best {
            if !ctx.est {
                let mut best = r.a;
                for h in r.all.iter().filter(|h| is_rep(h)) {
                    best = min_key(best, *h);
                }
                return best;
            }
            let mut f = r.a;
            for h in r.all.iter().filter(|h| !h.minus && is_rep(h)) {
                f = min_key(f, *h);
            }
            if !ctx.option_r {
                return f;
            }
            let mut rv = match &f {
                Some(fh) if r.a.map(|a| a.ord == fh.ord).unwrap_or(false) => r.r_lt,
                _ => r.r_any,
            };
            for h in r.all.iter().filter(|h| h.minus && is_rep(h)) {
                if let Some(fh) = &f {
                    if h.ord >= fh.ord {
                        continue;
                    }
                }
                rv = min_key(rv, *h);
            }
            return rv.or(f);
        }
        let mut best = r.a;
        for h in r.all.iter().filter(|h| is_rep(h)) {
            if ctx.est {
                if est_ok(h.ident, ident0) && better_g1_est(h, &best) {
                    best = Some(*h);
                }
            } else if h.ident > ident0 && better_g1_aa(h, &best) {
                best = Some(*h);
            }
        }
        best
    }
}
