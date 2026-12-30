//! Orchestration: single-genome training + gene finding and metagenomic mode,
//! parallel across contigs and across the 50 metagenomic models.

use crate::dprog::*;
use crate::gene::*;
use crate::node::*;
use crate::sequence::*;
use crate::training::*;

pub const VERSION: &str = "2.6.3";
pub const DATE: &str = "February, 2016";
pub const MIN_SINGLE_GENOME: usize = 20000;
pub const IDEAL_SINGLE_GENOME: usize = 100000;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Device {
    Auto,
    Cpu,
    Cuda,
}

#[derive(Clone)]
pub struct Options {
    pub closed: bool,
    pub do_mask: bool,
    pub force_nonsd: bool,
    pub is_meta: bool,
    pub quiet: bool,
    pub output: i32,
    pub threads: usize,
    pub device: Device,
}

/// Per-sequence output blobs.
#[derive(Default)]
pub struct SeqOut {
    pub out: Vec<u8>,
    pub start: Vec<u8>,
    pub trans: Vec<u8>,
    pub nuc: Vec<u8>,
}

pub struct Sinks {
    pub want_start: bool,
    pub want_trans: bool,
    pub want_nuc: bool,
}

/// Single-genome training (main.c training phase). Returns the trained model.
pub fn train_single(ts: &TrainingSeq, tinf: &mut Training, opt: &Options) {
    use crate::pool::prof::t;
    let enc = &ts.enc;
    let mut nodes = Vec::new();
    {
        let _t = t("train: add+sort nodes");
        add_nodes_par(enc, opt.closed, &ts.masks, tinf.trans_table, &mut nodes, opt.threads);
    }
    if !opt.quiet {
        eprint!("{} nodes\n", nodes.len());
        eprint!("Looking for GC bias in different frames...");
    }
    {
        let _t = t("train: gc frame+bias");
        let gc_frame = calc_most_gc_frame(&enc.seq, enc.slen);
        record_gc_bias(&gc_frame, &mut nodes, tinf);
    }
    if !opt.quiet {
        eprint!(
            "frame bias scores: {} {} {}\n",
            crate::cfmt::f(2, tinf.bias[0]),
            crate::cfmt::f(2, tinf.bias[1]),
            crate::cfmt::f(2, tinf.bias[2])
        );
        eprint!("Building initial set of genes to train from...");
    }
    let ipath = {
        let _t = t("train: dprog0");
        record_overlapping_starts(&mut nodes, tinf, 0);
        dprog(&mut nodes, tinf, 0)
    };
    if !opt.quiet {
        eprint!("done!\n");
        eprint!("Creating coding model and scoring nodes...");
    }
    {
        let _t = t("train: dicodon+coding");
        calc_dicodon_gene(tinf, enc, &nodes, ipath);
        let lf = LenFactor::new(tinf);
        raw_coding_score(enc, &mut nodes, tinf, &lf);
    }
    if !opt.quiet {
        eprint!("done!\n");
        eprint!("Examining upstream regions and training starts...");
    }
    {
        let _t = t("train: rbs_score");
        let tt: &Training = tinf;
        crate::pool::par_chunks_mut(&mut nodes, opt.threads, 8192, |c| rbs_score(enc, c, tt));
    }
    {
        let _t = t("train: starts_sd");
        train_starts_sd(enc, &nodes, tinf);
    }
    determine_sd_usage(tinf);
    if opt.force_nonsd {
        tinf.uses_sd = 0;
    }
    if tinf.uses_sd == 0 {
        let _t = t("train: starts_nonsd");
        train_starts_nonsd(enc, &mut nodes, tinf, opt.threads);
    }
    if !opt.quiet {
        eprint!("done!\n");
    }
}

/// Score all nodes of one sequence; parallel over node chunks when large.
pub fn score_nodes_par(
    enc: &EncSeq,
    nod: &mut [Node],
    tinf: &Training,
    lf: &LenFactor,
    closed: bool,
    is_meta: bool,
    threads: usize,
) {
    if threads <= 1 || nod.len() < 50_000 {
        score_nodes(enc, nod, tinf, lf, closed, is_meta);
        return;
    }
    calc_orf_gc(enc, nod);
    raw_coding_score(enc, nod, tinf, lf);
    if tinf.uses_sd == 1 {
        crate::pool::par_chunks_mut(nod, threads, 8192, |c| rbs_score(enc, c, tinf));
    } else {
        crate::pool::par_chunks_mut(nod, threads, 8192, |c| {
            for n in c.iter_mut() {
                if n.ntype == STOP || n.edge == 1 {
                    continue;
                }
                find_best_upstream_motif(tinf, enc, n, 2);
            }
        });
    }
    for i in 0..nod.len() {
        score_start_node(enc, nod, i, tinf, closed, is_meta, None);
    }
}

/// Gene finding for one sequence in single-genome mode.
pub fn find_single(
    rec: &Record,
    enc: &EncSeq,
    tinf: &Training,
    lf: &LenFactor,
    opt: &Options,
    sinks: &Sinks,
    threads: usize,
) -> SeqOut {
    use crate::pool::prof::t;
    let mut nodes = Vec::new();
    {
        let _t = t("find: add+sort");
        add_nodes_par(enc, opt.closed, &rec.masks, tinf.trans_table, &mut nodes, threads);
    }
    {
        let _t = t("find: score_nodes");
        score_nodes_par(enc, &mut nodes, tinf, lf, opt.closed, false, threads);
    }
    let mut so = SeqOut::default();
    if sinks.want_start {
        write_start_file(&mut so.start, &nodes, tinf, rec.num, enc.slen, false, "", VERSION, &rec.header);
    }
    let ipath = {
        let _t = t("find: dprog");
        record_overlapping_starts(&mut nodes, tinf, 1);
        dprog(&mut nodes, tinf, 1)
    };
    let _t = t("find: genes+output");
    let genes = finish_genes(&mut nodes, ipath, tinf, rec.num);
    let short = short_header(&rec.header, rec.num);
    print_genes(&mut so.out, &genes, &nodes, enc.slen, opt.output, rec.num, false, "", tinf, &rec.header, &short, VERSION);
    if sinks.want_trans {
        write_translations(&mut so.trans, &genes, &nodes, enc, tinf, &short);
    }
    if sinks.want_nuc {
        write_nucleotide_seqs(&mut so.nuc, &genes, &nodes, enc, &short);
    }
    so
}

pub const DC_T_STRIDE: usize = 64;

pub struct MetaModels {
    pub bins: &'static [MetaBin],
    pub lf: Vec<LenFactor>,
    pub rank: Vec<[u8; 28]>,
    /// all gene_dc tables back to back (legacy/GPU layout)
    pub dc_all: Vec<f64>,
    /// GC-sorted model indices for trans_table=11 (cols 0..gc_tt11.len()) and
    /// trans_table=4 (cols 48..48+gc_tt4.len()). Each entry is (gc, orig_model_id).
    pub gc_tt11: Vec<(f64, usize)>,
    pub gc_tt4: Vec<(f64, usize)>,
    /// Transposed [4096][DC_T_STRIDE] coding table in GC-sorted column order so
    /// any GC-range selection is a contiguous slice for zero-gather SIMD loads.
    pub dc_t: Vec<f64>,
    /// Per-model precomputed RBS exact/mismatch LUT over the 960 sd_lut() entries.
    pub rbs_ex_lut: Vec<[u8; 960]>,
    pub rbs_mm_lut: Vec<[u8; 960]>,
    /// For each 6-mer h in 0..4096, bit (i*4 + spacendx) is 1 iff mot_idx(i, spacendx, h & mask_i)
    /// is non-(-4.0) in at least one metagenomic non-SD model.
    pub hex_any_mot: Box<[u16; 4096]>,
    /// Dense 65536 -> compact active-motif id (u8::MAX if never active in any meta model).
    pub mot_to_compact: Vec<u8>,
    /// Reverse map compact_id -> original mot_idx (0..65536).
    pub compact_to_mot: Vec<u16>,
    /// Per-model compact motif weight table (empty when model has no active motifs, else len == compact_to_mot.len()).
    pub mot_compact: Vec<Vec<f64>>,
}

impl MetaModels {
    pub fn load() -> Self {
        let bins = meta_bins();
        let lf = bins.iter().map(|b| LenFactor::new(&b.tinf)).collect();
        let rank: Vec<[u8; 28]> = bins.iter().map(|b| rbs_rank(&b.tinf.rbs_wt)).collect();
        let mut dc_all = Vec::with_capacity(bins.len() * 4096);
        for b in bins.iter() {
            dc_all.extend_from_slice(&b.tinf.gene_dc[..4096]);
        }
        let mut gc_tt11: Vec<(f64, usize)> = Vec::new();
        let mut gc_tt4: Vec<(f64, usize)> = Vec::new();
        for (m, b) in bins.iter().enumerate() {
            if b.tinf.trans_table == 11 {
                gc_tt11.push((b.tinf.gc, m));
            } else {
                gc_tt4.push((b.tinf.gc, m));
            }
        }
        gc_tt11.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        gc_tt4.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        assert!(gc_tt11.len() <= 48 && 48 + gc_tt4.len() <= DC_T_STRIDE);
        let mut dc_t = vec![0.0f64; 4096 * DC_T_STRIDE];
        for (col, &(_, m)) in gc_tt11.iter().enumerate() {
            let gdc = &bins[m].tinf.gene_dc;
            for t in 0..4096 {
                dc_t[t * DC_T_STRIDE + col] = gdc[t];
            }
        }
        for (i, &(_, m)) in gc_tt4.iter().enumerate() {
            let col = 48 + i;
            let gdc = &bins[m].tinf.gene_dc;
            for t in 0..4096 {
                dc_t[t * DC_T_STRIDE + col] = gdc[t];
            }
        }
        let sd = sd_lut();
        let mut rbs_ex_lut = Vec::with_capacity(bins.len());
        let mut rbs_mm_lut = Vec::with_capacity(bins.len());
        for rk in &rank {
            let mut ex = [0u8; 960];
            let mut mm_l = [0u8; 960];
            for (idx, &(a, b)) in sd.iter().enumerate() {
                ex[idx] = if a & !1 != 0 { rbs_pick(a, rk) as u8 } else { 0 };
                mm_l[idx] = if b & !1 != 0 { rbs_pick(b, rk) as u8 } else { 0 };
            }
            rbs_ex_lut.push(ex);
            rbs_mm_lut.push(mm_l);
        }
        let mut mot_to_compact = vec![u8::MAX; MOT_LEN];
        let mut compact_to_mot = Vec::new();
        for b in bins.iter() {
            for &(idx, _) in &b.mot_sparse {
                if mot_to_compact[idx as usize] == u8::MAX {
                    let cid = u8::try_from(compact_to_mot.len()).expect("active meta motifs fit in u8");
                    mot_to_compact[idx as usize] = cid;
                    compact_to_mot.push(idx);
                }
            }
        }
        let n_act = compact_to_mot.len();
        let mut mot_compact = Vec::with_capacity(bins.len());
        for b in bins.iter() {
            if b.mot_sparse.is_empty() {
                mot_compact.push(Vec::new());
            } else {
                let mut tab = vec![-4.0f64; n_act];
                for &(idx, val) in &b.mot_sparse {
                    tab[mot_to_compact[idx as usize] as usize] = val;
                }
                mot_compact.push(tab);
            }
        }
        let mut hex_any_mot = Box::new([0u16; 4096]);
        for h in 0..4096usize {
            let mut mask = 0u16;
            for i in 0..4usize {
                let len_mask = (1usize << (2 * (i + 3))) - 1;
                let k = h & len_mask;
                for sp in 0..4usize {
                    if mot_to_compact[mot_idx(i, sp, k)] != u8::MAX {
                        mask |= 1u16 << (i * 4 + sp);
                    }
                }
            }
            hex_any_mot[h] = mask;
        }
        MetaModels {
            bins,
            lf,
            rank,
            dc_all,
            gc_tt11,
            gc_tt4,
            dc_t,
            rbs_ex_lut,
            rbs_mm_lut,
            hex_any_mot,
            mot_to_compact,
            compact_to_mot,
            mot_compact,
        }
    }
}

/// Selected contiguous column ranges in `mm.dc_t` for a contig of GC `gc`.
/// Returns `(col_range_tt4, first_orig_tt4, col_range_tt11, first_orig_tt11)`.
pub fn meta_plan_gc(gc: f64, mm: &MetaModels) -> (std::ops::Range<usize>, usize, std::ops::Range<usize>, usize) {
    let mut low = 0.88495 * gc - 0.0102337;
    if low > 0.65 {
        low = 0.65;
    }
    let mut high = 0.86596 * gc + 0.1131991;
    if high < 0.35 {
        high = 0.35;
    }
    let range_for = |v: &[(f64, usize)]| -> (std::ops::Range<usize>, usize) {
        let a = v.partition_point(|&(g, _)| g < low);
        let b = v.partition_point(|&(g, _)| g <= high);
        let first_m = v[a..b].iter().map(|&(_, m)| m).min().unwrap_or(usize::MAX);
        (a..b, first_m)
    };
    let (r4, f4) = range_for(&mm.gc_tt4);
    let (r11, f11) = range_for(&mm.gc_tt11);
    (r4, f4, r11, f11)
}

/// Which models upstream scores for a sequence of this GC, and whether the
/// shared node array had already been scored once in its translation-table
/// group (upstream reuses the node array across consecutive same-table bins,
/// and score_nodes permanently converts contig-boundary starts to edge nodes).
pub fn meta_plan(gc: f64, mm: &MetaModels) -> Vec<(usize, bool)> {
    let mut low = 0.88495 * gc - 0.0102337;
    if low > 0.65 {
        low = 0.65;
    }
    let mut high = 0.86596 * gc + 0.1131991;
    if high < 0.35 {
        high = 0.35;
    }
    let mut plan = Vec::new();
    let mut scored = false;
    for i in 0..NUM_META {
        let t = &mm.bins[i].tinf;
        if i == 0 || t.trans_table != mm.bins[i - 1].tinf.trans_table {
            scored = false;
        }
        if t.gc < low || t.gc > high {
            continue;
        }
        plan.push((i, scored));
        scored = true;
    }
    plan
}

pub fn convert_edges(nodes: &mut [Node], slen: i32, closed: bool) {
    if closed {
        return;
    }
    for n in nodes.iter_mut() {
        if n.ntype == STOP {
            continue;
        }
        if ((n.ndx <= 2 && n.strand == 1) || (n.ndx >= slen - 3 && n.strand == -1)) && n.edge == 0 {
            n.edge = 1;
        }
    }
}

/// Model-independent per-sequence, per-translation-table state shared by all
/// metagenomic models, computed once instead of once per model:
/// * sorted nodes with gc_cont (calc_orf_gc is model-independent),
/// * hexamer indices along both strands (raw_coding_score),
/// * RBS candidate masks of every start (rbs_score; the model only ranks them),
/// * upstream-motif candidate slots (find_best_upstream_motif),
/// * upstream-composition term indices (score_upstream_composition),
/// * "edge start with the same stop nearby" flags for both edge states.
pub struct Group {
    pub gc_cont: Vec<f64>,
    mask_off: Vec<u32>,
    mask_lut: Vec<u16>,
    /// Rare reverse-strand boundary (j < 0) RBS masks
    mask_slow: Vec<crate::simd::MaskSlow>,
    mot_off: Vec<u32>,
    mot: Vec<crate::simd::MotEntry>,
    /// node ids of full-length (32-term) upstream scores, 2-bit packed 64B blocks
    ups_ids: Vec<u32>,
    ups_packed: Vec<u8>,
    /// node ids with a partial upstream window (near the sequence start)
    ups_part_ids: Vec<u32>,
    ups_part: Vec<(u8, [u8; 32])>,
    pub plan: crate::dpfast::DpPlan,
    pub ovlp: crate::dpfast::OvlpPlan,
    pub chains: CodingChains,
    pub lite: Vec<crate::mscore::Lite>,
    pub frames: crate::mscore::FrameLists,
    pub slen: i32,
}

fn ups_bases(seq: &[u8], start: i32) -> (u8, [u8; 32]) {
    let mut t = [0u8; 32];
    if start >= 44 {
        let s = start as usize;
        t[0] = seq[s - 1];
        t[1] = seq[s - 2];
        for k in 0..30 {
            t[2 + k] = seq[s - 15 - k];
        }
        return (32, t);
    }
    let mut count = 0usize;
    for i in 1..45 {
        if i > 2 && i < 15 {
            continue;
        }
        if start - i < 0 {
            continue;
        }
        t[count] = (count * 4) as u8 + seq[(start - i) as usize];
        count += 1;
    }
    (count as u8, t)
}

/// Populate F_SIB0 and F_SIB1 flags directly on `lite` (zero temporary Vec<bool>s).
fn fill_edge_siblings_lite(lite: &mut [crate::mscore::Lite], closed: bool) {
    use crate::mscore::{F_BOUND, F_EDGE, F_FWD, F_SIB0, F_SIB1, F_STOP};
    let nn = lite.len();
    let is_edge1 = |l: &crate::mscore::Lite| -> bool { (l.flags & F_EDGE != 0) || (!closed && (l.flags & F_BOUND != 0)) };
    let fwd_lim = nn.min(500);
    let rev_lo = nn.saturating_sub(501);
    let fwd_edges0: Vec<(usize, i32)> = (0..fwd_lim)
        .filter(|&j| is_edge1(&lite[j]))
        .map(|j| (j, lite[j].stop_val))
        .collect();
    let rev_edges0: Vec<(usize, i32)> = (rev_lo..nn)
        .filter(|&j| lite[j].flags & F_EDGE != 0)
        .map(|j| (j, lite[j].stop_val))
        .collect();
    for (i, l) in lite.iter_mut().enumerate().take(fwd_lim) {
        let f = l.flags;
        if f & F_STOP == 0 && f & F_FWD != 0 {
            let sv = l.stop_val;
            if fwd_edges0.iter().any(|&(j, jsv)| j < i && jsv == sv) {
                l.flags |= F_SIB0 | F_SIB1;
            }
        }
    }
    let rev_start = nn.saturating_sub(500);
    for (i, l) in lite.iter_mut().enumerate().skip(rev_start) {
        let f = l.flags;
        if f & F_STOP == 0 && f & F_FWD == 0 {
            let sv = l.stop_val;
            if rev_edges0.iter().any(|&(j, jsv)| j > i && jsv == sv) {
                l.flags |= F_SIB0 | if closed { F_SIB1 } else { 0 };
            }
        }
    }
    if !closed {
        let rev_edges1: Vec<(usize, i32)> = (rev_lo..nn)
            .filter(|&j| is_edge1(&lite[j]))
            .map(|j| (j, lite[j].stop_val))
            .collect();
        for (i, l) in lite.iter_mut().enumerate().skip(rev_start) {
            let f = l.flags;
            if f & F_STOP == 0 && f & F_FWD == 0 {
                let sv = l.stop_val;
                if rev_edges1.iter().any(|&(j, jsv)| j > i && jsv == sv) {
                    l.flags |= F_SIB1;
                }
            }
        }
    }
}

const SPACENDX_BY_OFF: [usize; 13] = [3, 3, 3, 2, 2, 0, 0, 0, 0, 0, 0, 1, 1];

impl Group {
    pub fn build(enc: &EncSeq, rec: &Record, tt: i32, closed: bool, need_mot: bool, mm: &MetaModels) -> Group {
        use crate::mscore::{F_EDGE, F_FWD, F_STOP};
        let (mut lite, gc_cont) = {
            let _a = crate::pool::prof::a(0);
            let lite = add_nodes_lite(enc, closed, &rec.masks, tt);
            let gc_cont = calc_orf_gc_lite(enc, &lite);
            (lite, gc_cont)
        };
        let _a = crate::pool::prof::a(7);
        let nn = lite.len();
        let slen = enc.slen as i32;
        let sl = enc.slen;
        let _p = crate::pool::prof::a(10);
        let mut hexf = vec![0u16; sl];
        let mut hexr = vec![0u16; sl];
        if sl > 0 {
            let mut hf = mer6(&enc.seq, 0);
            hexf[0] = hf as u16;
            for j in 1..sl {
                hf = (hf >> 2) | ((enc.seq[j + 5] as usize) << 10);
                hexf[j] = hf as u16;
            }
            let mut hr = mer6(&enc.rseq, 0);
            hexr[sl - 1] = hr as u16;
            for p in 1..sl {
                hr = (hr >> 2) | ((enc.rseq[p + 5] as usize) << 10);
                hexr[sl - 1 - p] = hr as u16;
            }
        }
        drop(_p);
        let _p = crate::pool::prof::a(10);
        let mut mask_off = Vec::with_capacity(nn + 1);
        let mut mask_lut: Vec<u16> = Vec::new();
        let mut mask_slow: Vec<crate::simd::MaskSlow> = Vec::new();
        let mut mot_off = Vec::with_capacity(nn + 1);
        let mut mot: Vec<crate::simd::MotEntry> = Vec::new();
        let mut ups_ids = Vec::new();
        let mut ups_rows: Vec<[u8; 32]> = Vec::new();
        let mut ups_part_ids = Vec::new();
        let mut ups_part = Vec::new();
        let hex_any_mot = &mm.hex_any_mot;
        let mot_to_compact = &mm.mot_to_compact;
        for (k, l) in lite.iter().enumerate() {
            mask_off.push(mask_lut.len() as u32);
            mot_off.push(mot.len() as u32);
            if l.flags & (F_STOP | F_EDGE) != 0 {
                continue;
            }
            rbs_lut_indices_lite(enc, l, k as u32, &mut mask_lut, &mut mask_slow);
            let fwd = l.flags & F_FWD != 0;
            let (wseq, start) = if fwd { (&enc.seq, l.ndx) } else { (&enc.rseq, slen - 1 - l.ndx) };
            if need_mot {
                let mut any = 0u16;
                let mut hs = [0u16; 16];
                let base = start - 21;
                if base >= 0 {
                    if fwd {
                        let b = base as usize;
                        for q in 0..16 {
                            let h = hexf[b + q];
                            hs[q] = h;
                            any |= hex_any_mot[h as usize];
                        }
                    } else {
                        let b = (slen - 1 - base) as usize;
                        for q in 0..16 {
                            let h = hexr[b - q];
                            hs[q] = h;
                            any |= hex_any_mot[h as usize];
                        }
                    }
                } else {
                    for (q, slot) in hs.iter_mut().enumerate() {
                        let p = base + q as i32;
                        if p >= 0 {
                            let h = if fwd { hexf[p as usize] } else { hexr[(slen - 1 - p) as usize] };
                            *slot = h;
                            any |= hex_any_mot[h as usize];
                        }
                    }
                }
                if any != 0 {
                    for i in (0..4usize).rev() {
                        if ((any >> (i * 4)) & 0xf) == 0 {
                            continue;
                        }
                        let k_off = 3 - i;
                        let len_mask = (1usize << (2 * (i + 3))) - 1;
                        for off in 0..=12usize {
                            let p = base + (off + k_off) as i32;
                            if p < 0 {
                                continue;
                            }
                            let h = hs[off + k_off] as usize;
                            let spacendx = SPACENDX_BY_OFF[off];
                            if (hex_any_mot[h] & (1u16 << (i * 4 + spacendx))) != 0 {
                                let idx = mot_idx(i, spacendx, h & len_mask);
                                let cid = mot_to_compact[idx];
                                mot.push(crate::simd::MotEntry { cid, slot: ((i as u8) << 4) | off as u8 });
                            }
                        }
                    }
                }
            }
            let (cnt, t) = ups_bases(wseq, start);
            if cnt == 32 {
                ups_ids.push(k as u32);
                ups_rows.push(t);
            } else {
                ups_part_ids.push(k as u32);
                ups_part.push((cnt, t));
            }
        }
        mask_off.push(mask_lut.len() as u32);
        mot_off.push(mot.len() as u32);
        drop(_p);
        let _p = crate::pool::prof::a(11);
        // transpose into 2-bit packed 8-lane blocks (64 B per 8 nodes; padding lanes use base 0)
        let nblk = ups_rows.len().div_ceil(8);
        let mut ups_packed = vec![0u8; nblk * 64];
        for (r, row) in ups_rows.iter().enumerate() {
            let (b, l) = (r / 8, r % 8);
            let byte_off = l >> 2;
            let shift = (l & 3) * 2;
            let base = b * 64 + byte_off;
            for c in 0..32 {
                ups_packed[base + c * 2] |= row[c] << shift;
            }
        }
        drop(_p);
        let _p = crate::pool::prof::a(12);
        fill_edge_siblings_lite(&mut lite, closed);
        let plan = crate::dpfast::DpPlan::new_lite(&lite);
        let ovlp = crate::dpfast::OvlpPlan::new(&lite);
        let chains = CodingChains::new_lite(&lite, &hexf, &hexr);
        let frames = crate::mscore::FrameLists::new(&lite);
        Group {
            chains,
            gc_cont,
            mask_off,
            mask_lut,
            mask_slow,
            mot_off,
            mot,
            ups_ids,
            ups_packed,
            ups_part_ids,
            ups_part,
            plan,
            ovlp,
            lite,
            frames,
            slen,
        }
    }

    /// Materialize a fresh `Vec<Node>` from `self.lite` + `self.gc_cont` with
    /// score fields already reset (matches `grp.nodes.clone()` + `reset_node_scores`).
    pub fn fill_nodes(&self, out: &mut Vec<Node>) {
        use crate::mscore::{F_EDGE, F_FWD, F_STOP};
        out.clear();
        out.reserve(self.lite.len());
        for (k, l) in self.lite.iter().enumerate() {
            out.push(Node {
                ntype: if l.flags & F_STOP != 0 { STOP } else { l.ntype as i32 },
                edge: (l.flags & F_EDGE != 0) as i32,
                ndx: l.ndx,
                strand: if l.flags & F_FWD != 0 { 1 } else { -1 },
                stop_val: l.stop_val,
                gc_cont: self.gc_cont[k],
                traceb: -1,
                tracef: -1,
                ov_mark: -1,
                ..Node::default()
            });
        }
    }

    /// Append this group's per-node scoring data in the flat GPU layout
    /// (global offsets; masks counted in pairs; ups rows of 33 bytes).
    pub fn export_scoring(
        &self,
        mm: &MetaModels,
        mask_off: &mut Vec<u64>,
        masks: &mut Vec<u32>,
        mot_off: &mut Vec<u64>,
        mot: &mut Vec<u32>,
        ups: &mut Vec<u8>,
    ) {
        let nn = self.lite.len();
        let base_rows = ups.len();
        ups.resize(base_rows + nn * 33, 0);
        // group-local offsets, nn+1 entries (the device adds the group base)
        let sd = sd_lut();
        let mut cur_m = 0u64;
        let mut r_slow = 0usize;
        for k in 0..nn {
            mask_off.push(cur_m);
            let s = self.mask_off[k] as usize;
            let e = self.mask_off[k + 1] as usize;
            for &idx in &self.mask_lut[s..e] {
                let (a, b) = sd[idx as usize];
                masks.push(a);
                masks.push(b);
                cur_m += 1;
            }
            while r_slow < self.mask_slow.len() && self.mask_slow[r_slow].k as usize == k {
                let ms = &self.mask_slow[r_slow];
                masks.push(ms.am);
                masks.push(ms.bm);
                cur_m += 1;
                r_slow += 1;
            }
        }
        mask_off.push(cur_m);
        mot_off.extend(self.mot_off.iter().map(|&x| x as u64));
        let c2m = &mm.compact_to_mot;
        mot.extend(self.mot.iter().map(|me| c2m[me.cid as usize] as u32 | (me.slot as u32) << 16));
        for (r, &k) in self.ups_ids.iter().enumerate() {
            let row = &mut ups[base_rows + k as usize * 33..base_rows + k as usize * 33 + 33];
            row[0] = 32;
            let (b, l) = (r / 8, r % 8);
            let byte_off = l >> 2;
            let shift = (l & 3) * 2;
            let base = b * 64 + byte_off;
            for c in 0..32 {
                let base2 = (self.ups_packed[base + c * 2] >> shift) & 3;
                row[1 + c] = (c * 4) as u8 + base2;
            }
        }
        for (&k, &(cnt, ref t)) in self.ups_part_ids.iter().zip(self.ups_part.iter()) {
            let row = &mut ups[base_rows + k as usize * 33..base_rows + k as usize * 33 + 33];
            row[0] = cnt;
            row[1..33].copy_from_slice(t);
        }
    }

    /// Upstream-composition scores of every eligible start for one model,
    /// reusing caller-owned `ups` and `blk` scratch buffers.
    fn ups_scores_into(&self, tinf: &Training, nn: usize, ups: &mut Vec<f64>, blk: &mut Vec<f64>) {
        let mut w = [0.0f64; 128];
        let s = 0.4 * tinf.st_wt;
        for c in 0..32 {
            for b in 0..4 {
                w[c * 4 + b] = s * tinf.ups_comp[c][b];
            }
        }
        if ups.len() < nn {
            ups.resize(nn, 0.0);
        }
        let nblk_out = (self.ups_packed.len() / 64) * 8;
        if blk.len() < nblk_out {
            blk.resize(nblk_out, 0.0);
        }
        crate::simd::ups_sum_packed(&self.ups_packed, &w, &mut blk[..nblk_out]);
        for (r, &k) in self.ups_ids.iter().enumerate() {
            ups[k as usize] = blk[r];
        }
        for (&k, &(cnt, ref t)) in self.ups_part_ids.iter().zip(self.ups_part.iter()) {
            let mut u = 0.0f64;
            for &x in &t[..cnt as usize] {
                u += w[x as usize];
            }
            ups[k as usize] = u;
        }
    }

    /// Fused screening path: finishes coding scores, runs SIMD upstream sum,
    /// and invokes `pf_score_starts_screen` in one pass to populate only
    /// `dp.cs_ss`, `sc.rscore`, and `sc.uscore` (zero ups scatter, zero rbs/mot/edge arrays).
    #[allow(clippy::too_many_arguments)]
    pub fn score_screen(
        &self,
        conv: bool,
        m: usize,
        mm: &MetaModels,
        closed: bool,
        raw: Option<&[f64]>,
        scratch: &mut EvalScratch,
    ) {
        use crate::pool::prof::a;
        let tinf = &mm.bins[m].tinf;
        let lf = &mm.lf[m];
        let rank = &mm.rank[m];
        let ex_lut = &mm.rbs_ex_lut[m];
        let mm_lut = &mm.rbs_mm_lut[m];
        let mot_tab = &mm.mot_compact[m];
        let nn = self.lite.len();
        if scratch.sc.cscore.len() < nn {
            scratch.sc.cscore.resize(nn, 0.0);
        }
        if scratch.sc.rscore.len() < nn {
            scratch.sc.rscore.resize(nn, 0.0);
            scratch.sc.uscore.resize(nn, 0.0);
        }
        if scratch.dp.cs_ss.len() < nn {
            scratch.dp.cs_ss.resize(nn, 0.0);
        }
        {
            let _a = a(1);
            match raw {
                Some(r) => scratch.sc.cscore[..nn].copy_from_slice(&r[..nn]),
                None => {
                    scratch.sc.cscore[..nn].fill(0.0);
                    self.chains.run(&mut scratch.sc.cscore[..nn], &tinf.gene_dc);
                }
            }
            drop(_a);
            let _a = a(9);
            crate::mscore::finish_coding_lite(&self.lite, &self.frames, &mut scratch.sc.cscore[..nn], lf);
        }
        let _a = a(3);
        let mut w = [0.0f64; 128];
        let sw = 0.4 * tinf.st_wt;
        for c in 0..32 {
            for b in 0..4 {
                w[c * 4 + b] = sw * tinf.ups_comp[c][b];
            }
        }
        let nblk_out = (self.ups_packed.len() / 64) * 8;
        if scratch.blk.len() < nblk_out {
            scratch.blk.resize(nblk_out, 0.0);
        }
        crate::simd::ups_sum_packed(&self.ups_packed, &w, &mut scratch.blk[..nblk_out]);
        let n_part = self.ups_part.len();
        if scratch.ups.len() < n_part {
            scratch.ups.resize(n_part, 0.0);
        }
        for (idx, &(cnt, ref t)) in self.ups_part.iter().enumerate() {
            let mut u = 0.0f64;
            for &x in &t[..cnt as usize] {
                u += w[x as usize];
            }
            scratch.ups[idx] = u;
        }
        let slut = crate::mscore::scale_lut();
        unsafe {
            crate::simd::pf_score_starts_screen(
                self.lite.as_ptr(),
                nn,
                conv as i32,
                closed as i32,
                self.slen,
                tinf.st_wt,
                tinf.uses_sd,
                tinf.no_mot,
                tinf.type_wt.as_ptr(),
                tinf.rbs_wt.as_ptr(),
                rank.as_ptr(),
                ex_lut.as_ptr(),
                mm_lut.as_ptr(),
                self.mask_off.as_ptr(),
                self.mask_lut.as_ptr(),
                self.mask_slow.as_ptr(),
                self.mask_slow.len(),
                self.mot_off.as_ptr(),
                self.mot.as_ptr(),
                mot_tab.as_ptr(),
                mot_tab.len(),
                self.ups_ids.as_ptr(),
                self.ups_ids.len(),
                scratch.blk.as_ptr(),
                self.ups_part_ids.as_ptr(),
                scratch.ups.as_ptr(),
                n_part,
                slut.negf.as_ptr(),
                slut.posf.as_ptr(),
                scratch.sc.cscore.as_ptr(),
                scratch.dp.cs_ss.as_mut_ptr(),
                scratch.sc.rscore.as_mut_ptr(),
                scratch.sc.uscore.as_mut_ptr(),
            );
        }
    }

    /// Upstream-composition scores of every eligible start for one model.
    fn ups_scores(&self, tinf: &Training, nn: usize) -> Vec<f64> {
        let mut ups = Vec::new();
        let mut blk = Vec::new();
        self.ups_scores_into(tinf, nn, &mut ups, &mut blk);
        ups
    }

    /// score_nodes for one model on compact arrays (see mscore.rs), reusing scratch buffers.
    /// When `need_full_meta` is false (model screening), skips filling 24B `Motif` structs
    /// and skips zeroing unused STOP/edge RBS/Motif entries.
    #[allow(clippy::too_many_arguments)]
    pub fn score_lite_scratch(
        &self,
        conv: bool,
        m: usize,
        mm: &MetaModels,
        closed: bool,
        raw: Option<&[f64]>,
        need_full_meta: bool,
        out: &mut crate::mscore::Scores,
        ups: &mut Vec<f64>,
        blk: &mut Vec<f64>,
    ) {
        use crate::mscore::*;
        use crate::pool::prof::a;
        let tinf = &mm.bins[m].tinf;
        let lf = &mm.lf[m];
        let rank = &mm.rank[m];
        let ex_lut = &mm.rbs_ex_lut[m];
        let mm_lut = &mm.rbs_mm_lut[m];
        let mot_tab = &mm.mot_compact[m];
        let c2m = &mm.compact_to_mot;
        let nn = self.lite.len();
        let uses_sd = tinf.uses_sd == 1;
        out.ensure(nn, uses_sd, need_full_meta && !uses_sd, !uses_sd);
        {
            let _a = a(1);
            match raw {
                Some(r) => out.cscore[..nn].copy_from_slice(&r[..nn]),
                None => {
                    out.cscore[..nn].fill(0.0);
                    self.chains.run(&mut out.cscore[..nn], &tinf.gene_dc);
                }
            }
            drop(_a);
            let _a = a(9);
            finish_coding_lite(&self.lite, &self.frames, &mut out.cscore[..nn], lf);
        }
        {
            let _a = a(2);
            if uses_sd {
                let rbs_out = &mut out.rbs[..nn];
                for (k, (l, slot)) in self.lite.iter().zip(rbs_out.iter_mut()).enumerate() {
                    let edge = (l.flags & F_EDGE != 0) || (conv && l.flags & F_BOUND != 0 && !closed);
                    if l.flags & F_STOP != 0 || edge {
                        if need_full_meta {
                            *slot = [0, 0];
                        }
                        continue;
                    }
                    let s = self.mask_off[k] as usize;
                    let e = self.mask_off[k + 1] as usize;
                    let mut r0 = 0u8;
                    let mut r1 = 0u8;
                    for &idx in &self.mask_lut[s..e] {
                        let ex = ex_lut[idx as usize];
                        let mv = mm_lut[idx as usize];
                        if ex > r0 { r0 = ex; }
                        if mv > r1 { r1 = mv; }
                    }
                    *slot = [r0 as i32, r1 as i32];
                }
                if !self.mask_slow.is_empty() {
                    for ms in &self.mask_slow {
                        let ku = ms.k as usize;
                        let l = &self.lite[ku];
                        let edge = (l.flags & F_EDGE != 0) || (conv && l.flags & F_BOUND != 0 && !closed);
                        if l.flags & F_STOP != 0 || edge {
                            continue;
                        }
                        if ms.am & !1 != 0 {
                            let x = rbs_pick(ms.am, rank);
                            if x > rbs_out[ku][0] { rbs_out[ku][0] = x; }
                        }
                        if ms.bm & !1 != 0 {
                            let y = rbs_pick(ms.bm, rank);
                            if y > rbs_out[ku][1] { rbs_out[ku][1] = y; }
                        }
                    }
                }
            } else if mot_tab.is_empty() {
                let nm = tinf.no_mot;
                if need_full_meta {
                    let def = Motif { ndx: 0, len: 0, spacendx: 0, spacer: 0, score: nm };
                    for k in 0..nn {
                        let l = &self.lite[k];
                        let edge = (l.flags & F_EDGE != 0) || (conv && l.flags & F_BOUND != 0 && !closed);
                        if l.flags & F_STOP != 0 || edge {
                            out.mot[k] = Motif::default();
                            continue;
                        }
                        out.mot[k] = def;
                        out.mot_sc[k] = nm;
                    }
                } else {
                    out.mot_sc[..nn].fill(nm);
                }
            } else if need_full_meta {
                for k in 0..nn {
                    let l = &self.lite[k];
                    let edge = (l.flags & F_EDGE != 0) || (conv && l.flags & F_BOUND != 0 && !closed);
                    if l.flags & F_STOP != 0 || edge {
                        out.mot[k] = Motif::default();
                        continue;
                    }
                    let mv = self.motif_of(k, tinf, mot_tab, c2m);
                    out.mot[k] = mv;
                    out.mot_sc[k] = mv.score;
                }
            } else {
                let nm = tinf.no_mot;
                let thresh = nm + 0.69;
                let mot_sc = &mut out.mot_sc[..nn];
                for (k, slot) in mot_sc.iter_mut().enumerate() {
                    let s = self.mot_off[k] as usize;
                    let e = self.mot_off[k + 1] as usize;
                    if s == e {
                        *slot = nm;
                        continue;
                    }
                    let mut max_sc = -100.0f64;
                    for me in &self.mot[s..e] {
                        let score = mot_tab[me.cid as usize];
                        if score > max_sc {
                            max_sc = score;
                        }
                    }
                    *slot = if max_sc == -4.0 || max_sc < thresh { nm } else { max_sc };
                }
            }
        }
        let _a = a(3);
        self.ups_scores_into(tinf, nn, ups, blk);
        score_starts_lite(&self.lite, conv, tinf, closed, self.slen, &ups[..nn], out);
    }

    /// score_nodes for one model on compact arrays (see mscore.rs).
    #[allow(clippy::too_many_arguments)]
    pub fn score_lite(
        &self,
        conv: bool,
        m: usize,
        mm: &MetaModels,
        closed: bool,
        raw: Option<&[f64]>,
        out: &mut crate::mscore::Scores,
    ) {
        let mut ups = Vec::new();
        let mut blk = Vec::new();
        self.score_lite_scratch(conv, m, mm, closed, raw, true, out, &mut ups, &mut blk);
    }

    fn motif(&self, k: usize, tinf: &Training, mot_tab: &[f64], c2m: &[u16], n: &mut Node) {
        n.mot = self.motif_of(k, tinf, mot_tab, c2m);
    }

    #[inline]
    fn motif_of(&self, k: usize, tinf: &Training, mot_tab: &[f64], c2m: &[u16]) -> Motif {
        let s = self.mot_off[k] as usize;
        let e = self.mot_off[k + 1] as usize;
        if s == e || mot_tab.is_empty() {
            return Motif { ndx: 0, len: 0, spacendx: 0, spacer: 0, score: tinf.no_mot };
        }
        let mut max_sc = -100.0f64;
        let mut best: Option<(u8, u8)> = None;
        for me in &self.mot[s..e] {
            let score = mot_tab[me.cid as usize];
            if score > max_sc {
                max_sc = score;
                best = Some((me.cid, me.slot));
            }
        }
        if max_sc == -4.0 || max_sc < tinf.no_mot + 0.69 {
            Motif { ndx: 0, len: 0, spacendx: 0, spacer: 0, score: tinf.no_mot }
        } else {
            let (cid, slot) = best.unwrap_or((0, 0));
            let idx = c2m[cid as usize];
            let (i, off) = ((slot / 16) as i32, (slot % 16) as i32);
            let spacendx = ((idx as i32) / 4096) % 4;
            Motif { ndx: (idx as i32) % 4096, len: i + 3, spacendx, spacer: 15 - off, score: max_sc }
        }
    }

    /// score_nodes for this group's nodes (gc_cont already present).
    #[allow(clippy::too_many_arguments)]
    pub fn score(
        &self,
        enc: &EncSeq,
        nodes: &mut [Node],
        converted: bool,
        m: usize,
        mm: &MetaModels,
        closed: bool,
    ) {
        use crate::pool::prof::a;
        let tinf = &mm.bins[m].tinf;
        let lf = &mm.lf[m];
        let rank = &mm.rank[m];
        let ex_lut = &mm.rbs_ex_lut[m];
        let mm_lut = &mm.rbs_mm_lut[m];
        let mot_tab = &mm.mot_compact[m];
        let c2m = &mm.compact_to_mot;
        {
            let _a = a(1);
            let mut cs = vec![0.0f64; nodes.len()];
            self.chains.run(&mut cs, &tinf.gene_dc);
            for (n, &c) in nodes.iter_mut().zip(cs.iter()) {
                n.cscore = c;
            }
            finish_coding_score(nodes, lf);
        }
        {
            let _a = a(2);
            if tinf.uses_sd == 1 {
                for (k, n) in nodes.iter_mut().enumerate() {
                    if n.ntype == STOP || n.edge == 1 {
                        continue;
                    }
                    let s = self.mask_off[k] as usize;
                    let e = self.mask_off[k + 1] as usize;
                    let mut r0 = 0u8;
                    let mut r1 = 0u8;
                    for &idx in &self.mask_lut[s..e] {
                        let ex = ex_lut[idx as usize];
                        let mv = mm_lut[idx as usize];
                        if ex > r0 { r0 = ex; }
                        if mv > r1 { r1 = mv; }
                    }
                    n.rbs = [r0 as i32, r1 as i32];
                }
                for ms in &self.mask_slow {
                    let n = &mut nodes[ms.k as usize];
                    if n.ntype == STOP || n.edge == 1 {
                        continue;
                    }
                    if ms.am & !1 != 0 {
                        let x = rbs_pick(ms.am, rank);
                        if x > n.rbs[0] { n.rbs[0] = x; }
                    }
                    if ms.bm & !1 != 0 {
                        let y = rbs_pick(ms.bm, rank);
                        if y > n.rbs[1] { n.rbs[1] = y; }
                    }
                }
            } else {
                for k in 0..nodes.len() {
                    let n = &mut nodes[k];
                    if n.ntype == STOP || n.edge == 1 {
                        continue;
                    }
                    self.motif(k, tinf, mot_tab, c2m, n);
                }
            }
        }
        let _a = a(3);
        let ups = self.ups_scores(tinf, nodes.len());
        let sib_flag = if converted { crate::mscore::F_SIB1 } else { crate::mscore::F_SIB0 };
        for i in 0..nodes.len() {
            let sib = (self.lite[i].flags & sib_flag) != 0;
            score_start_node(enc, nodes, i, tinf, closed, true, Some((sib, ups[i])));
        }
    }
}

/// Reusable scratch state hoisted across metagenomic models and contigs.
#[derive(Default)]
pub struct EvalScratch {
    pub sc: crate::mscore::Scores,
    pub nodes: Vec<Node>,
    pub ups: Vec<f64>,
    pub blk: Vec<f64>,
    pub raw: Vec<f64>,
    pub win_raw: Vec<f64>,
    pub dp: crate::dpfast::DpScratch,
}

#[inline]
fn check_lite() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var_os("PF_CHECK_LITE").is_some())
}

/// Raw coding sums for up to 16 contiguous columns in `mm.dc_t` starting at `col0`.
pub fn raw_contig_into(grp: &Group, mm: &MetaModels, col0: usize, nm: usize, out: &mut Vec<f64>) {
    let nn = grp.lite.len();
    let need = nn * nm;
    if out.len() < need {
        out.resize(need, 0.0);
    }
    let _a = crate::pool::prof::a(1);
    grp.chains.run_contig(&mm.dc_t, DC_T_STRIDE, col0, nm, &mut out[..need], nn);
}

/// Raw coding sums (raw_coding_score pass 1) of up to 8 models at once, into `out`.
pub fn raw_multi_into(grp: &Group, mm: &MetaModels, mids: &[i32], out: &mut Vec<f64>) {
    let nn = grp.lite.len();
    let need = nn * mids.len();
    if out.len() < need {
        out.resize(need, 0.0);
    }
    let _a = crate::pool::prof::a(1);
    grp.chains.run_multi(&mm.dc_all, mids, &mut out[..need], nn);
}

/// Raw coding sums (raw_coding_score pass 1) of up to 8 models at once.
pub fn raw_multi(grp: &Group, mm: &MetaModels, mids: &[i32]) -> Vec<f64> {
    let mut out = Vec::new();
    raw_multi_into(grp, mm, mids, &mut out);
    out
}

/// Evaluate only the path score for one metagenomic model, using compact
/// struct-of-arrays DP state (avoids copying/resetting 176-byte Nodes).
#[allow(clippy::too_many_arguments)]
pub fn meta_eval_score(
    enc: &EncSeq,
    grp: &Group,
    converted: bool,
    m: usize,
    mm: &MetaModels,
    closed: bool,
    raw: Option<&[f64]>,
    scratch: &mut EvalScratch,
) -> f64 {
    let tinf = &mm.bins[m].tinf;
    let check = check_lite();
    grp.score_screen(converted, m, mm, closed, raw, scratch);
    let score = crate::dpfast::dprog_lite_score(&grp.lite, &scratch.sc, tinf.st_wt, &grp.plan, &grp.ovlp, &mut scratch.dp);
    if check {
        grp.score_lite_scratch(converted, m, mm, closed, raw, true, &mut scratch.sc, &mut scratch.ups, &mut scratch.blk);
        let mut nodes = Vec::new();
        grp.fill_nodes(&mut nodes);
        scratch.sc.apply(&mut nodes, tinf.uses_sd == 1);
        record_overlapping_starts(&mut nodes, tinf, 1);
        let ipath = crate::dpfast::dprog_with(&mut nodes, tinf, 1, &grp.plan);
        let ref_sc = if ipath >= 0 { nodes[ipath as usize].score } else { 0.0 };
        assert!(score.to_bits() == ref_sc.to_bits(), "dp_lite mismatch: {score} vs {ref_sc}");
        let mut n2 = Vec::new();
        grp.fill_nodes(&mut n2);
        if converted {
            convert_edges(&mut n2, enc.slen as i32, closed);
        }
        reset_node_scores(&mut n2);
        grp.score(enc, &mut n2, converted, m, mm, closed);
        for k in 0..n2.len() {
            if n2[k].ntype != STOP {
                assert!(n2[k].cscore.to_bits() == scratch.sc.cscore[k].to_bits(), "lite cscore mismatch at node {k}");
            }
        }
    }
    score
}

/// Run one metagenomic model reusing `scratch`; leaves the evaluated node state in `scratch.nodes`.
#[allow(clippy::too_many_arguments)]
pub fn meta_eval_into(
    enc: &EncSeq,
    grp: &Group,
    converted: bool,
    m: usize,
    mm: &MetaModels,
    closed: bool,
    raw: Option<&[f64]>,
    scratch: &mut EvalScratch,
) -> (f64, i32) {
    use crate::pool::prof::a;
    let tinf = &mm.bins[m].tinf;
    grp.score_lite_scratch(converted, m, mm, closed, raw, true, &mut scratch.sc, &mut scratch.ups, &mut scratch.blk);
    {
        let _a = a(6);
        grp.fill_nodes(&mut scratch.nodes);
        scratch.sc.apply(&mut scratch.nodes, tinf.uses_sd == 1);
    }
    if check_lite() {
        let mut n2 = Vec::new();
        grp.fill_nodes(&mut n2);
        if converted {
            convert_edges(&mut n2, enc.slen as i32, closed);
        }
        reset_node_scores(&mut n2);
        grp.score(enc, &mut n2, converted, m, mm, closed);
        for k in 0..n2.len() {
            assert!(n2[k] == scratch.nodes[k], "lite mismatch at node {k}: {:?} vs {:?}", n2[k], scratch.nodes[k]);
        }
    }
    let ipath = {
        let _a = a(4);
        record_overlapping_starts(&mut scratch.nodes, tinf, 1);
        drop(_a);
        let _b = a(8);
        crate::dpfast::dprog_with_scratch(&mut scratch.nodes, tinf, 1, &grp.plan, &mut scratch.dp)
    };
    let sc = if ipath >= 0 { scratch.nodes[ipath as usize].score } else { 0.0 };
    (sc, ipath)
}

/// Run one metagenomic model on a sequence: returns (path score, ipath, nodes).
#[allow(clippy::too_many_arguments)]
pub fn meta_eval(
    enc: &EncSeq,
    grp: &Group,
    converted: bool,
    m: usize,
    mm: &MetaModels,
    closed: bool,
    raw: Option<&[f64]>,
) -> (f64, i32, Vec<Node>) {
    let mut scratch = EvalScratch::default();
    let (sc, ipath) = meta_eval_into(enc, grp, converted, m, mm, closed, raw, &mut scratch);
    (sc, ipath, scratch.nodes)
}

/// Finish a metagenomic sequence given the winning model.
/// Reuses `scratch.sc` (the pre-`eliminate_bad_genes` scores of `winner`) and
/// `win_raw` to avoid cloning `grp.nodes` and re-scoring all nodes a 3rd time.
#[allow(clippy::too_many_arguments)]
pub fn meta_finish_fast(
    rec: &Record,
    enc: &EncSeq,
    mm: &MetaModels,
    winner: usize,
    converted: bool,
    grp: &Group,
    win_nodes: &mut [Node],
    win_ipath: i32,
    win_raw: Option<&[f64]>,
    scratch: &mut EvalScratch,
    opt: &Options,
    sinks: &Sinks,
) -> SeqOut {
    use crate::mscore::{F_BOUND, F_SIB0, F_SIB1};
    let _a = crate::pool::prof::a(5);
    let bin = &mm.bins[winner];
    let tinf = &bin.tinf;
    let genes = finish_genes(win_nodes, win_ipath, tinf, rec.num);
    let need_full_rescore = sinks.want_start
        || (converted
            && !opt.closed
            && genes.iter().any(|g| {
                let f = grp.lite[g.start_ndx as usize].flags;
                (f & F_BOUND != 0) || ((f & F_SIB0 != 0) != (f & F_SIB1 != 0))
            }));
    if need_full_rescore {
        grp.score_lite_scratch(false, winner, mm, opt.closed, win_raw, true, &mut scratch.sc, &mut scratch.ups, &mut scratch.blk);
        reset_node_scores(win_nodes);
        scratch.sc.apply(win_nodes, tinf.uses_sd == 1);
    } else {
        // Restore pre-eliminate_bad_genes scores on the called gene starts (for print_genes).
        for g in &genes {
            let k = g.start_ndx as usize;
            let n = &mut win_nodes[k];
            n.cscore = scratch.sc.cscore[k];
            n.sscore = scratch.sc.sscore[k];
            n.edge = scratch.sc.edge[k] as i32;
        }
    }
    let mut so = SeqOut::default();
    if sinks.want_start {
        write_start_file(&mut so.start, win_nodes, tinf, rec.num, enc.slen, true, &bin.desc, VERSION, &rec.header);
    }
    let short = short_header(&rec.header, rec.num);
    print_genes(&mut so.out, &genes, win_nodes, enc.slen, opt.output, rec.num, true, &bin.desc, tinf, &rec.header, &short, VERSION);
    if sinks.want_trans {
        write_translations(&mut so.trans, &genes, win_nodes, enc, tinf, &short);
    }
    if sinks.want_nuc {
        write_nucleotide_seqs(&mut so.nuc, &genes, win_nodes, enc, &short);
    }
    so
}

/// Finish a metagenomic sequence given the winning model (standalone wrapper).
#[allow(clippy::too_many_arguments)]
pub fn meta_finish(
    rec: &Record,
    enc: &EncSeq,
    mm: &MetaModels,
    winner: usize,
    grp: &Group,
    win_nodes: &mut [Node],
    win_ipath: i32,
    opt: &Options,
    sinks: &Sinks,
) -> SeqOut {
    let _a = crate::pool::prof::a(5);
    let bin = &mm.bins[winner];
    let tinf = &bin.tinf;
    let genes = finish_genes(win_nodes, win_ipath, tinf, rec.num);
    let mut sc = crate::mscore::Scores::default();
    grp.score_lite(false, winner, mm, opt.closed, None, &mut sc);
    reset_node_scores(win_nodes);
    sc.apply(win_nodes, tinf.uses_sd == 1);
    let mut so = SeqOut::default();
    if sinks.want_start {
        write_start_file(&mut so.start, win_nodes, tinf, rec.num, enc.slen, true, &bin.desc, VERSION, &rec.header);
    }
    let short = short_header(&rec.header, rec.num);
    print_genes(&mut so.out, &genes, win_nodes, enc.slen, opt.output, rec.num, true, &bin.desc, tinf, &rec.header, &short, VERSION);
    if sinks.want_trans {
        write_translations(&mut so.trans, &genes, win_nodes, enc, tinf, &short);
    }
    if sinks.want_nuc {
        write_nucleotide_seqs(&mut so.nuc, &genes, win_nodes, enc, &short);
    }
    so
}
