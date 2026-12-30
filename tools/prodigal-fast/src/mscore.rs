//! Compact (struct-of-arrays) per-model node scoring for metagenomic mode.
//!
//! `score_nodes` for one model, rewritten over the model-independent data of a
//! `Group` (see pipeline.rs) and small per-node arrays instead of the 176-byte
//! upstream node records. Every floating-point expression is evaluated in the
//! same order as upstream (see node.rs, the literal port), so results are
//! bit-identical; the CUDA backend (cuda/prodigal_cuda.cu) mirrors this file.

use crate::node::*;
use crate::training::Training;

/// Per-node model-independent facts.
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct Lite {
    pub ndx: i32,
    pub stop_val: i32,
    /// bit0 fwd strand, bit1 stop node, bit2 edge (fresh), bit3 stop codon at
    /// stop_val is *not* a stop in this table, bit4/5 edge sibling (fresh /
    /// converted), bit6 boundary start (becomes edge when converted / scored)
    pub flags: u8,
    /// start codon type (ATG/GTG/TTG = 0/1/2)
    pub ntype: u8,
    pub _pad: [u8; 2],
}

pub const F_FWD: u8 = 1;
pub const F_STOP: u8 = 2;
pub const F_EDGE: u8 = 4;
pub const F_NOTSTOP: u8 = 8;
pub const F_SIB0: u8 = 16;
pub const F_SIB1: u8 = 32;
pub const F_BOUND: u8 = 64;

/// Per-model node scores (outputs of score_nodes that later stages read).
#[derive(Default)]
pub struct Scores {
    pub cscore: Vec<f64>,
    pub sscore: Vec<f64>,
    pub rscore: Vec<f64>,
    pub uscore: Vec<f64>,
    pub tscore: Vec<f64>,
    pub rbs: Vec<[i32; 2]>,
    pub mot: Vec<Motif>,
    /// Lightweight motif score only (used during model screening; avoids 24B Motif writes).
    pub mot_sc: Vec<f64>,
    pub edge: Vec<u8>,
}

impl Scores {
    pub fn resize(&mut self, nn: usize) {
        self.cscore.clear();
        self.cscore.resize(nn, 0.0);
        for v in [&mut self.sscore, &mut self.rscore, &mut self.uscore, &mut self.tscore] {
            v.clear();
            v.resize(nn, 0.0);
        }
        self.rbs.clear();
        self.rbs.resize(nn, [0, 0]);
        self.mot.clear();
        self.mot.resize(nn, Motif::default());
        self.mot_sc.clear();
        self.mot_sc.resize(nn, 0.0);
        self.edge.clear();
        self.edge.resize(nn, 0);
    }

    /// Ensure buffers have at least `nn` slots without redundant zero-fills
    /// between models; `score_starts_lite` overwrites every element (including
    /// STOP nodes). Only allocates when growing.
    #[inline]
    pub fn ensure(&mut self, nn: usize, need_rbs: bool, need_mot_struct: bool, need_mot_sc: bool) {
        if self.cscore.len() < nn {
            self.cscore.resize(nn, 0.0);
        }
        if self.sscore.len() < nn {
            self.sscore.resize(nn, 0.0);
            self.rscore.resize(nn, 0.0);
            self.uscore.resize(nn, 0.0);
            self.tscore.resize(nn, 0.0);
            self.edge.resize(nn, 0);
        }
        if need_rbs && self.rbs.len() < nn {
            self.rbs.resize(nn, [0, 0]);
        }
        if need_mot_struct && self.mot.len() < nn {
            self.mot.resize(nn, Motif::default());
        }
        if need_mot_sc && self.mot_sc.len() < nn {
            self.mot_sc.resize(nn, 0.0);
        }
    }

    /// Copy into nodes that were built from `Group::lite` and reset.
    pub fn apply(&self, nodes: &mut [Node], uses_sd: bool) {
        for (k, n) in nodes.iter_mut().enumerate() {
            n.cscore = self.cscore[k];
            n.sscore = self.sscore[k];
            n.rscore = self.rscore[k];
            n.uscore = self.uscore[k];
            n.tscore = self.tscore[k];
            if uses_sd {
                n.rbs = self.rbs[k];
            } else {
                n.mot = self.mot[k];
            }
            n.edge = self.edge[k] as i32;
        }
    }
}

/// gsize of finish_coding_score for a node: ((|sv-ndx|+3) as f32) / 3.
#[inline(always)]
pub fn gsize_of(l: &Lite) -> f64 {
    ((((l.stop_val - l.ndx).abs() as f64) + 3.0) as f32 as f64) / 3.0
}

pub const GSIZE_STOP: u16 = 0xFFFE;
pub const GSIZE_SLOW: u16 = 0xFFFF;

/// Packed frame-list item so finish_coding_lite avoids touching `lite[i]` and
/// avoids recomputing `gsize_of` on every model.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct FrameItem {
    pub node: u32,
    pub gsize: u16,
    pub _pad: u16,
}

/// Per-frame node orders for passes 2/3 of raw_coding_score.
pub struct FrameLists {
    /// all fwd nodes of frame f in ascending order
    pub fwd: [Vec<FrameItem>; 3],
    /// all rev nodes of frame f in descending order
    pub rev: [Vec<FrameItem>; 3],
}

#[inline]
fn gsize_key(l: &Lite) -> u16 {
    if l.flags & F_STOP != 0 {
        return GSIZE_STOP;
    }
    let g = gsize_of(l);
    if g <= 1000.0 {
        let gi = g as usize;
        if gi as f64 == g {
            return gi as u16;
        }
    }
    GSIZE_SLOW
}

impl FrameLists {
    pub fn new(lite: &[Lite]) -> FrameLists {
        let mut fwd: [Vec<FrameItem>; 3] = Default::default();
        let mut rev: [Vec<FrameItem>; 3] = Default::default();
        for (i, l) in lite.iter().enumerate() {
            let f = (l.ndx % 3) as usize;
            if l.flags & F_FWD != 0 {
                fwd[f].push(FrameItem { node: i as u32, gsize: gsize_key(l), _pad: 0 });
            }
        }
        for (i, l) in lite.iter().enumerate().rev() {
            let f = (l.ndx % 3) as usize;
            if l.flags & F_FWD == 0 {
                rev[f].push(FrameItem { node: i as u32, gsize: gsize_key(l), _pad: 0 });
            }
        }
        FrameLists { fwd, rev }
    }
}

/// Passes 2 and 3 of raw_coding_score. Frames never interact, and within a
/// frame upstream's four passes form one chain (the running max is not reset
/// between pass 2 rev, pass 3 fwd and pass 3 rev).
pub fn finish_coding_lite(lite: &[Lite], fl: &FrameLists, cs: &mut [f64], lf: &LenFactor) {
    assert!(cs.len() >= lite.len() && lf.tab.len() >= 1001);
    let fwd_ptrs = [fl.fwd[0].as_ptr(), fl.fwd[1].as_ptr(), fl.fwd[2].as_ptr()];
    let fwd_lens = [fl.fwd[0].len(), fl.fwd[1].len(), fl.fwd[2].len()];
    let rev_ptrs = [fl.rev[0].as_ptr(), fl.rev[1].as_ptr(), fl.rev[2].as_ptr()];
    let rev_lens = [fl.rev[0].len(), fl.rev[1].len(), fl.rev[2].len()];
    unsafe {
        crate::simd::pf_finish_coding_lite(
            lite.as_ptr(),
            fwd_ptrs.as_ptr(),
            fwd_lens.as_ptr(),
            rev_ptrs.as_ptr(),
            rev_lens.as_ptr(),
            cs.as_mut_ptr(),
            lf.tab.as_ptr(),
            lf.big,
            lf.no_stop,
            lf.base80,
        );
    }
}

/// Exact precomputed 250.0/(alen as f32) and (alen as f32)/250.0 for alen in 0..250
/// (bit-identical to upstream's division, zero FP divides in start_node_lite).
pub struct ScaleLut {
    pub negf: [f64; 250],
    pub posf: [f64; 250],
}

#[inline(always)]
pub fn scale_lut() -> &'static ScaleLut {
    static L: std::sync::OnceLock<ScaleLut> = std::sync::OnceLock::new();
    L.get_or_init(|| {
        let mut negf = [0.0f64; 250];
        let mut posf = [0.0f64; 250];
        for alen in 1..250usize {
            let af = (alen as f32) as f64;
            negf[alen] = 250.0 / af;
            posf[alen] = af / 250.0;
        }
        ScaleLut { negf, posf }
    })
}

/// Step 3 of score_nodes (score_start_node) over all nodes of a contig with
/// contig-invariant constants hoisted out of the loop and zero FP divisions.
#[allow(clippy::too_many_arguments)]
pub fn score_starts_lite(
    lite: &[Lite],
    conv: bool,
    tinf: &Training,
    closed: bool,
    slen: i32,
    ups: &[f64],
    out: &mut Scores,
) {
    let lut = scale_lut();
    let st_wt = tinf.st_wt;
    let uses_sd = tinf.uses_sd == 1;
    let no_mot_gt = tinf.no_mot > -0.5;
    let rbs_wt = &tinf.rbs_wt;
    let type_wt_scaled = [
        tinf.type_wt[0] * st_wt,
        tinf.type_wt[1] * st_wt,
        tinf.type_wt[2] * st_wt,
    ];
    let edge_bonus_1 = EDGE_BONUS * st_wt / 1.0;
    let edge_bonus_2 = EDGE_BONUS * st_wt / 2.0;
    let edge_ups_wt = EDGE_UPS * st_wt;
    let half_edge_bonus = 0.5 * EDGE_BONUS * st_wt;
    let sib_flag = if conv { F_SIB1 } else { F_SIB0 };
    let short_contig = slen < 3000;
    let meta_pen_val = if short_contig {
        META_PEN * dmax(0.0, (3000 - slen) as f64 / 2700.0)
    } else {
        0.0
    };
    let min_meta_len = if short_contig { (slen as f64).sqrt() * 5.0 } else { 0.0 };
    let neg_edge_pen = if slen > 1500 { st_wt } else { 10.31 - 0.004 * slen as f64 };
    let rbs0_sd = rbs_wt[0] * st_wt;

    let Scores { cscore, sscore, rscore, uscore, tscore, rbs, mot_sc, edge: edge_arr, .. } = out;
    let nn = lite.len();
    for k in 0..nn {
        let l = &lite[k];
        let flags = l.flags;
        let bound = flags & F_BOUND != 0;
        let mut edge = (flags & F_EDGE != 0) || (conv && bound && !closed);
        edge_arr[k] = edge as u8;
        if flags & F_STOP != 0 {
            cscore[k] = 0.0;
            sscore[k] = 0.0;
            rscore[k] = 0.0;
            uscore[k] = 0.0;
            tscore[k] = 0.0;
            continue;
        }
        let (ndx, sv) = (l.ndx, l.stop_val);
        let not_stop = flags & F_NOTSTOP != 0;
        let mut edge_gene: u8 = (edge as u8) + (not_stop as u8);
        let (mut ts, mut rs, mut us);
        if edge {
            ts = if edge_gene == 2 { edge_bonus_2 } else { edge_bonus_1 };
            us = 0.0;
            rs = 0.0;
        } else {
            ts = type_wt_scaled[l.ntype as usize];
            if uses_sd {
                let rb = rbs[k];
                let rbs1 = rbs_wt[rb[0] as usize];
                let rbs2 = rbs_wt[rb[1] as usize];
                rs = dmax(rbs1, rbs2) * st_wt;
            } else {
                rs = st_wt * mot_sc[k];
                if rs < rbs0_sd && no_mot_gt {
                    rs = rbs0_sd;
                }
            }
            us = ups[k];
            if (!closed && bound) || (flags & sib_flag != 0) {
                us += edge_ups_wt;
            }
        }
        if bound && !edge && !closed {
            edge_gene += 1;
            edge = true;
            ts = 0.0;
            us = if edge_gene == 2 { edge_bonus_2 } else { edge_bonus_1 };
            rs = 0.0;
        }
        if !edge && edge_gene == 1 {
            us -= half_edge_bonus;
        }
        let alen = (ndx - sv).abs();
        if edge_gene == 0 && alen < 250 {
            let negf = lut.negf[alen as usize];
            let posf = lut.posf[alen as usize];
            if rs < 0.0 {
                rs *= negf;
            } else if rs > 0.0 {
                rs *= posf;
            }
            if us < 0.0 {
                us *= negf;
            } else if us > 0.0 {
                us *= posf;
            }
            if ts < 0.0 {
                ts *= negf;
            } else if ts > 0.0 {
                ts *= posf;
            }
        }
        let mut cs = cscore[k];
        if short_contig && edge_gene == 0 && (cs < 5.0 || alen < 120) {
            cs -= meta_pen_val;
        }
        let mut ss = ts + rs + us;
        if cs < 0.0 {
            if edge_gene > 0 && !edge {
                ss -= neg_edge_pen;
            } else if short_contig && edge {
                if alen as f64 >= min_meta_len {
                    ss = 0.0;
                    us = 0.0;
                }
            } else {
                ss -= 0.5;
            }
        } else if cs < 5.0 && alen < 120 && ss < 0.0 {
            ss -= st_wt;
        }
        cscore[k] = cs;
        sscore[k] = ss;
        rscore[k] = rs;
        uscore[k] = us;
        tscore[k] = ts;
        edge_arr[k] = edge as u8;
    }
}

/// Step 3 of score_nodes (score_start_node) on compact data. `ups` is the
/// upstream-composition score, `rbs`/`mot` already set for non-edge starts.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn start_node_lite(
    l: &Lite,
    conv: bool,
    tinf: &Training,
    closed: bool,
    slen: i32,
    ups: f64,
    rbs: [i32; 2],
    mot_score: f64,
    cscore: &mut f64,
    out: (&mut f64, &mut f64, &mut f64, &mut f64, &mut u8),
) {
    let lut = scale_lut();
    let (sscore, rscore, uscore, tscore, edge_out) = out;
    let fwd = l.flags & F_FWD != 0;
    let bound = l.flags & F_BOUND != 0;
    let mut edge = (l.flags & F_EDGE != 0) || (conv && bound && !closed);
    *edge_out = edge as u8;
    if l.flags & F_STOP != 0 {
        return;
    }
    let (ndx, sv) = (l.ndx, l.stop_val);
    let st_wt = tinf.st_wt;
    let mut edge_gene = 0.0f64;
    if edge {
        edge_gene += 1.0;
    }
    if l.flags & F_NOTSTOP != 0 {
        edge_gene += 1.0;
    }
    let (mut ts, mut rs, mut us);
    if edge {
        ts = EDGE_BONUS * st_wt / edge_gene;
        us = 0.0;
        rs = 0.0;
    } else {
        ts = tinf.type_wt[l.ntype as usize] * st_wt;
        let rbs1 = tinf.rbs_wt[rbs[0] as usize];
        let rbs2 = tinf.rbs_wt[rbs[1] as usize];
        let sd_score = dmax(rbs1, rbs2) * st_wt;
        if tinf.uses_sd == 1 {
            rs = sd_score;
        } else {
            rs = st_wt * mot_score;
            if rs < sd_score && tinf.no_mot > -0.5 {
                rs = sd_score;
            }
        }
        us = ups;
        let sib = l.flags & (if conv { F_SIB1 } else { F_SIB0 }) != 0;
        if !closed && ndx <= 2 && fwd {
            us += EDGE_UPS * st_wt;
        } else if !closed && ndx >= slen - 3 && !fwd {
            us += EDGE_UPS * st_wt;
        } else if sib {
            // sib is only ever set for the i<500 fwd / i>=nn-500 rev scans
            us += EDGE_UPS * st_wt;
        }
    }
    if ((ndx <= 2 && fwd) || (ndx >= slen - 3 && !fwd)) && !edge && !closed {
        edge_gene += 1.0;
        edge = true;
        ts = 0.0;
        us = EDGE_BONUS * st_wt / edge_gene;
        rs = 0.0;
    }
    if !edge && edge_gene == 1.0 {
        us -= 0.5 * EDGE_BONUS * st_wt;
    }
    let alen = (ndx - sv).abs();
    if edge_gene == 0.0 && alen < 250 {
        let negf = lut.negf[alen as usize];
        let posf = lut.posf[alen as usize];
        if rs < 0.0 {
            rs *= negf;
        }
        if us < 0.0 {
            us *= negf;
        }
        if ts < 0.0 {
            ts *= negf;
        }
        if rs > 0.0 {
            rs *= posf;
        }
        if us > 0.0 {
            us *= posf;
        }
        if ts > 0.0 {
            ts *= posf;
        }
    }
    let mut cs = *cscore;
    if slen < 3000 && edge_gene == 0.0 && (cs < 5.0 || alen < 120) {
        cs -= META_PEN * dmax(0.0, (3000 - slen) as f64 / 2700.0);
    }
    let mut ss = ts + rs + us;
    if cs < 0.0 {
        if edge_gene > 0.0 && !edge {
            if slen > 1500 {
                ss -= st_wt;
            } else {
                ss -= 10.31 - 0.004 * slen as f64;
            }
        } else if slen < 3000 && edge {
            let min_meta_len = (slen as f64).sqrt() * 5.0;
            if alen as f64 >= min_meta_len {
                if cs >= 0.0 {
                    cs = -1.0;
                }
                ss = 0.0;
                us = 0.0;
            }
        } else {
            ss -= 0.5;
        }
    } else if cs < 5.0 && alen < 120 && ss < 0.0 {
        ss -= st_wt;
    }
    *cscore = cs;
    *sscore = ss;
    *rscore = rs;
    *uscore = us;
    *tscore = ts;
    *edge_out = edge as u8;
}

