//! Core data model for Covariance Models (CM) and embedded Plan-7 filter HMMs.

pub const NEG_INF: f32 = -1.0e30;
pub const LN2: f32 = std::f32::consts::LN_2;
pub const INV_LN2: f32 = std::f32::consts::LOG2_E;

/// CM state types (matches Infernal 1.1.x numbering).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateType {
    D = 0,
    MP = 1,
    ML = 2,
    MR = 3,
    IL = 4,
    IR = 5,
    S = 6,
    E = 7,
    B = 8,
}

impl StateType {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::D),
            1 => Some(Self::MP),
            2 => Some(Self::ML),
            3 => Some(Self::MR),
            4 => Some(Self::IL),
            5 => Some(Self::IR),
            6 => Some(Self::S),
            7 => Some(Self::E),
            8 => Some(Self::B),
            _ => None,
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "D" => Some(Self::D),
            "MP" => Some(Self::MP),
            "ML" => Some(Self::ML),
            "MR" => Some(Self::MR),
            "IL" => Some(Self::IL),
            "IR" => Some(Self::IR),
            "S" => Some(Self::S),
            "E" => Some(Self::E),
            "B" => Some(Self::B),
            _ => None,
        }
    }
}

/// CM node types (matches Infernal 1.1.x numbering).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeType {
    Bif = 0,
    MatP = 1,
    MatL = 2,
    MatR = 3,
    BegL = 4,
    BegR = 5,
    Root = 6,
    End = 7,
}

impl NodeType {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Bif),
            1 => Some(Self::MatP),
            2 => Some(Self::MatL),
            3 => Some(Self::MatR),
            4 => Some(Self::BegL),
            5 => Some(Self::BegR),
            6 => Some(Self::Root),
            7 => Some(Self::End),
            _ => None,
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "BIF" => Some(Self::Bif),
            "MATP" => Some(Self::MatP),
            "MATL" => Some(Self::MatL),
            "MATR" => Some(Self::MatR),
            "BEGL" => Some(Self::BegL),
            "BEGR" => Some(Self::BegR),
            "ROOT" => Some(Self::Root),
            "END" => Some(Self::End),
            _ => None,
        }
    }
}

/// Exponential tail E-value parameters for one CM alignment mode.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExpTailStats {
    pub lambda: f64,
    pub mu_extrap: f64,
    pub mu_orig: f64,
    pub dbsize: i64,
    pub nrandhits: i32,
    pub tailp: f64,
}

impl ExpTailStats {
    /// Compute E-value for bit score `sc` over search space `z_residues` (in residues).
    #[inline]
    pub fn evalue(&self, sc: f64, z_residues: f64) -> f64 {
        if self.lambda <= 0.0 || self.dbsize <= 0 || self.nrandhits <= 0 {
            return f64::INFINITY;
        }
        let n_eff = (z_residues / self.dbsize as f64) * self.nrandhits as f64;
        let expo = -self.lambda * (sc - self.mu_extrap);
        if expo < -700.0 {
            0.0
        } else {
            n_eff * expo.exp()
        }
    }

    /// Compute the bit score corresponding to P-value `pval` (single hit tail P-value).
    #[inline]
    pub fn score_for_pvalue(&self, pval: f64) -> f32 {
        if self.lambda <= 0.0 || pval <= 0.0 {
            return 0.0;
        }
        if pval >= 1.0 {
            return -100.0;
        }
        (self.mu_extrap - pval.ln() / self.lambda) as f32
    }

    /// Compute the bit score corresponding to E-value `eval` over search space `z_residues`.
    #[inline]
    pub fn score_for_evalue(&self, eval: f64, z_residues: f64) -> f32 {
        if self.lambda <= 0.0 || self.dbsize <= 0 || self.nrandhits <= 0 || eval <= 0.0 {
            return 0.0;
        }
        let n_eff = (z_residues / self.dbsize as f64) * self.nrandhits as f64;
        let p = eval / n_eff;
        (self.mu_extrap - p.ln() / self.lambda) as f32
    }
}

/// Embedded Plan-7 HMM (HMMER3/f) used for the multi-stage HMM filter.
#[derive(Debug, Clone)]
pub struct Plan7Hmm {
    pub name: String,
    pub acc: Option<String>,
    pub desc: Option<String>,
    /// Number of match states (equals CM clen).
    pub m: usize,
    /// Match emission probabilities: index `k * 4 + a` for `k in 1..=m` (row 0 unused).
    pub mat: Vec<[f32; 4]>,
    /// Insert emission probabilities: index `k` for `k in 0..=m`.
    pub ins: Vec<[f32; 4]>,
    /// Transitions for `k in 0..=m`: [MM, MI, MD, IM, II, DM, DD].
    pub t: Vec<[f32; 7]>,
    /// Model nucleotide composition (COMPO).
    pub compo: [f32; 4],
    /// Local E-value calibration parameters: [msv_mu, msv_lam, vit_mu, vit_lam, fwd_tau, fwd_lam].
    pub evparam: [f32; 6],
    /// Consensus sequence (1..=m, length m+2 with leading space).
    pub cons: Option<String>,
    /// Consensus secondary structure.
    pub cs: Option<String>,
}

use std::sync::OnceLock;

/// Lazily initialized flat C-SIMD DP tables for a CM (only built when a model actually
/// reaches CM scoring, keeping parse/startup overhead minimal for large multi-CM DBs).
#[derive(Debug, Clone)]
pub struct CmDpCache {
    pub esc_pair_r: Vec<[f32; 25]>,
    pub mp_left_sc: Vec<[f32; 5]>,
    pub mp_right_sc: Vec<[f32; 5]>,
    pub begin_v: Vec<i32>,
    pub begin_sc: Vec<f32>,
}

/// Complete Covariance Model (CM) with its embedded Plan-7 filter HMM.
#[derive(Debug, Clone)]
pub struct CmModel {
    pub name: String,
    pub acc: Option<String>,
    pub desc: Option<String>,
    pub m: usize,      // number of CM states
    pub nodes: usize,  // number of CM nodes
    pub clen: usize,   // consensus length
    pub w: usize,      // expected max hit length
    pub pbegin: f32,
    pub pend: f32,
    pub n2omega: f32,
    pub n3omega: f32,
    pub el_selfsc: f32,
    pub null: [f32; 4],
    pub ga: Option<f32>,
    pub tc: Option<f32>,
    pub nc: Option<f32>,
    /// Glocal Plan-7 HMM Forward exponential tail stats: (tau, lambda).
    pub efp7_gf: Option<(f32, f32)>,
    /// CM E-value stats: [0]=ECMGC, [1]=ECMGI, [2]=ECMLC, [3]=ECMLI.
    pub stats: Option<[ExpTailStats; 4]>,

    pub sttype: Vec<StateType>,
    pub ndidx: Vec<usize>,
    pub ndtype: Vec<NodeType>,
    pub nodemap: Vec<usize>,
    pub cfirst: Vec<i32>,
    pub cnum: Vec<i32>,
    pub plast: Vec<i32>,
    pub pnum: Vec<i32>,

    /// QDB tight bands (beta1, e.g. 1e-7) and loose bands (beta2, e.g. 1e-15).
    pub dmin1: Vec<i32>,
    pub dmax1: Vec<i32>,
    pub dmin2: Vec<i32>,
    pub dmax2: Vec<i32>,

    /// Transition probabilities `t[v][0..6]` (raw probabilities).
    pub t_prob: Vec<[f32; 6]>,
    /// Emission probabilities `e[v][0..16]` (raw probabilities: 0..4 for singlets, 0..16 for MP).
    pub e_prob: Vec<[f32; 16]>,

    /// Precomputed bit scores (base-2 log-odds) for transitions & emissions, local begin/end.
    pub tsc: Vec<[f32; 6]>,
    pub esc: Vec<[f32; 16]>,
    /// Single-residue emission bit score including ambiguous N (index 4).
    pub esc_singlet: Vec<[f32; 5]>,
    /// Pair emission bit score including ambiguous N (5x5 = 25).
    pub esc_pair: Vec<[f32; 25]>,

    /// Local begin log2 scores (length m, NEG_INF where forbidden).
    pub beginsc: Vec<f32>,
    /// Compact list of `(state_idx, beginsc)` for all active local-begin targets.
    pub begin_targets: Vec<(usize, f32)>,
    /// Local end log2 scores (length m, NEG_INF where forbidden).
    pub endsc: Vec<f32>,
    /// Precomputed consensus column mapping for each CM node: (lpos, rpos) in 1..=clen (0 if none).
    pub node_lpos: Vec<u16>,
    pub node_rpos: Vec<u16>,
    /// Subtree consensus column span `(col_l, col_r)` for every state `v` (1-based inclusive, 0 if empty).
    pub state_col_l: Vec<u16>,
    pub state_col_r: Vec<u16>,

    pub fp7: Option<Plan7Hmm>,
    pub dp_cache: OnceLock<CmDpCache>,
}

impl CmModel {
    /// Lazily build and return the flat C-SIMD DP tables (`esc_pair_r`, `mp_left_sc`, `mp_right_sc`, `begin_v`, `begin_sc`).
    #[inline]
    pub fn dp_cache(&self) -> &CmDpCache {
        self.dp_cache.get_or_init(|| {
            let mut esc_pair_r = vec![[0.0f32; 25]; self.m];
            let mut mp_left_sc = vec![[0.0f32; 5]; self.m];
            let mut mp_right_sc = vec![[0.0f32; 5]; self.m];
            for (v, pair_r) in esc_pair_r.iter_mut().enumerate() {
                if self.sttype[v] == StateType::MP {
                    for a in 0..5 {
                        for b in 0..5 {
                            pair_r[b * 5 + a] = self.esc_pair[v][a * 5 + b];
                        }
                    }
                    for a in 0..4 {
                        let mut sum_l = 0.0f32;
                        let mut sum_r = 0.0f32;
                        for b in 0..4 {
                            sum_l += self.e_prob[v][a * 4 + b];
                            sum_r += self.e_prob[v][b * 4 + a];
                        }
                        mp_left_sc[v][a] = if sum_l > 0.0 {
                            (sum_l / self.null[a]).log2()
                        } else {
                            NEG_INF
                        };
                        mp_right_sc[v][a] = if sum_r > 0.0 {
                            (sum_r / self.null[a]).log2()
                        } else {
                            NEG_INF
                        };
                    }
                }
            }
            let begin_v: Vec<i32> = self.begin_targets.iter().map(|&(vb, _)| vb as i32).collect();
            let begin_sc: Vec<f32> = self.begin_targets.iter().map(|&(_, sc)| sc).collect();
            CmDpCache {
                esc_pair_r,
                mp_left_sc,
                mp_right_sc,
                begin_v,
                begin_sc,
            }
        })
    }

    /// Finalize derived bit scores, local begin/end scores, and consensus column mappings.
    pub fn finalize(&mut self) {
        self.build_scores();
        self.build_local_begin_end();
        self.build_consensus_map();
    }

    fn build_scores(&mut self) {
        let m = self.m;
        self.tsc = vec![[NEG_INF; 6]; m];
        self.esc = vec![[NEG_INF; 16]; m];
        self.esc_singlet = vec![[0.0; 5]; m];
        self.esc_pair = vec![[0.0; 25]; m];

        for v in 0..m {
            let st = self.sttype[v];
            if st != StateType::B && st != StateType::E {
                let nc = self.cnum[v].max(0) as usize;
                for x in 0..nc.min(6) {
                    let p = self.t_prob[v][x];
                    self.tsc[v][x] = if p > 0.0 { p.log2() } else { NEG_INF };
                }
            }
            match st {
                StateType::ML | StateType::MR | StateType::IL | StateType::IR => {
                    let mut sum_sc = 0.0f32;
                    for a in 0..4 {
                        let p = self.e_prob[v][a];
                        let sc = if p > 0.0 {
                            (p / self.null[a]).log2()
                        } else {
                            NEG_INF
                        };
                        self.esc[v][a] = sc;
                        self.esc_singlet[v][a] = sc;
                        // Degenerate N uses probability-weighted average (uniform null)
                        sum_sc += self.null[a] * sc.max(-20.0);
                    }
                    self.esc_singlet[v][4] = sum_sc;
                }
                StateType::MP => {
                    for a in 0..4 {
                        for b in 0..4 {
                            let p = self.e_prob[v][a * 4 + b];
                            let sc = if p > 0.0 {
                                (p / (self.null[a] * self.null[b])).log2()
                            } else {
                                NEG_INF
                            };
                            self.esc[v][a * 4 + b] = sc;
                            self.esc_pair[v][a * 5 + b] = sc;
                        }
                    }
                    // Ambiguous N handling (average over canonical pairs)
                    for a in 0..4 {
                        let mut s = 0.0f32;
                        for b in 0..4 {
                            s += self.null[b] * self.esc_pair[v][a * 5 + b].max(-20.0);
                        }
                        self.esc_pair[v][a * 5 + 4] = s;
                    }
                    for b in 0..4 {
                        let mut s = 0.0f32;
                        for a in 0..4 {
                            s += self.null[a] * self.esc_pair[v][a * 5 + b].max(-20.0);
                        }
                        self.esc_pair[v][4 * 5 + b] = s;
                    }
                    let mut s_all = 0.0f32;
                    for a in 0..4 {
                        for b in 0..4 {
                            s_all += self.null[a]
                                * self.null[b]
                                * self.esc_pair[v][a * 5 + b].max(-20.0);
                        }
                    }
                    self.esc_pair[v][24] = s_all;
                }
                _ => {}
            }
        }
    }

    /// Configure Infernal 1.1 local begin and local end transition scores.
    /// Per Nawrocki & Eddy (2013):
    /// - Local begin from ROOT_S (state 0) to every internal MATP_MP, MATL_ML, MATR_MR, BIF_B
    ///   (excluding node 1's main state) with uniform probability pbegin / n_internal_begins.
    ///   ROOT_S's existing transitions are rescaled by (1 - pbegin).
    /// - Local end to EL from every internal MATP_MP, MATL_ML, MATR_MR, BEGL_S, BEGR_S
    ///   (excluding nodes immediately preceding END) with probability pend / n_end_states.
    ///   Wait: in Infernal 1.1, local end transitions are from internal MATP_MP, MATL_ML, MATR_MR,
    ///   MATP_ML, MATP_MR, MATP_D, MATL_D, MATR_D, BEGL_S, BEGR_S — specifically `pend` is distributed
    ///   uniformly across valid local-end states (`pe = pend / n_ends`), and each such state's
    ///   outgoing transitions are rescaled by `(1 - pe)` (Wait: `pe` is small so `log2(1-pe)` is tiny,
    ///   and for `pbegin`: `pb = pbegin / n_begins`!).
    fn build_local_begin_end(&mut self) {
        let m = self.m;
        self.beginsc = vec![NEG_INF; m];
        self.endsc = vec![NEG_INF; m];

        // Identify valid local-begin target states:
        // First state of each node > 1 whose node type is MATP, MATL, MATR, or BIF.
        let mut n_begins = 0usize;
        let mut is_begin_target = vec![false; m];
        for nd in 2..self.nodes {
            match self.ndtype[nd] {
                NodeType::MatP | NodeType::MatL | NodeType::MatR | NodeType::Bif => {
                    let v = self.nodemap[nd];
                    is_begin_target[v] = true;
                    n_begins += 1;
                }
                _ => {}
            }
        }

        let mut m_targets = Vec::new();
        if n_begins > 0 && self.pbegin > 0.0 {
            let pb = self.pbegin / n_begins as f32;
            let pb_sc = pb.log2();
            for (v, &is_tgt) in is_begin_target.iter().enumerate() {
                if is_tgt {
                    self.beginsc[v] = pb_sc;
                    m_targets.push((v, pb_sc));
                }
            }
        }
        self.begin_targets = m_targets;

        // Identify valid local-end source states (Infernal 1.1):
        // Consensus start state `nodemap[nd]` of each MATP, MATL, MATR, BEGL, or BEGR node
        // whose immediately following node is NOT END.
        let mut n_ends = 0usize;
        let mut is_end_source = vec![false; m];
        for nd in 1..self.nodes {
            let nt = self.ndtype[nd];
            let next_is_end = nd + 1 < self.nodes && self.ndtype[nd + 1] == NodeType::End;
            let valid_node = matches!(
                nt,
                NodeType::MatP | NodeType::MatL | NodeType::MatR | NodeType::BegL | NodeType::BegR
            );
            if valid_node && !next_is_end {
                let v = self.nodemap[nd];
                if v < m {
                    is_end_source[v] = true;
                    n_ends += 1;
                }
            }
        }

        if n_ends > 0 && self.pend > 0.0 {
            let pe = self.pend / n_ends as f32;
            let pe_sc = pe.log2();
            for (v, &is_src) in is_end_source.iter().enumerate() {
                if is_src {
                    self.endsc[v] = pe_sc;
                }
            }
        }
    }

    /// Reconstruct 1-based consensus column positions (1..=clen) for every CM node and state
    /// by walking the CM parse tree in-order (left emissions -> left child -> right child -> right emissions).
    fn build_consensus_map(&mut self) {
        let mut node_lpos = vec![0u16; self.nodes];
        let mut node_rpos = vec![0u16; self.nodes];
        let mut col = 0u16;

        fn walk_node(
            cm: &CmModel,
            nd: usize,
            col: &mut u16,
            lpos: &mut [u16],
            rpos: &mut [u16],
        ) {
            if nd >= cm.nodes {
                return;
            }
            match cm.ndtype[nd] {
                NodeType::Root | NodeType::BegL | NodeType::BegR => {
                    walk_node(cm, nd + 1, col, lpos, rpos);
                }
                NodeType::MatL => {
                    *col += 1;
                    lpos[nd] = *col;
                    walk_node(cm, nd + 1, col, lpos, rpos);
                }
                NodeType::MatR => {
                    walk_node(cm, nd + 1, col, lpos, rpos);
                    *col += 1;
                    rpos[nd] = *col;
                }
                NodeType::MatP => {
                    *col += 1;
                    lpos[nd] = *col;
                    walk_node(cm, nd + 1, col, lpos, rpos);
                    *col += 1;
                    rpos[nd] = *col;
                }
                NodeType::Bif => {
                    let v = cm.nodemap[nd];
                    let left_v = cm.cfirst[v] as usize;
                    let right_v = cm.cnum[v] as usize;
                    let left_nd = cm.ndidx[left_v];
                    let right_nd = cm.ndidx[right_v];
                    walk_node(cm, left_nd, col, lpos, rpos);
                    walk_node(cm, right_nd, col, lpos, rpos);
                }
                NodeType::End => {}
            }
        }

        walk_node(self, 0, &mut col, &mut node_lpos, &mut node_rpos);
        self.node_lpos = node_lpos;
        self.node_rpos = node_rpos;

        // Compute bottom-up consensus column span [col_l, col_r] for every state v.
        let mut state_col_l = vec![0u16; self.m];
        let mut state_col_r = vec![0u16; self.m];
        let mut node_span_l = vec![0u16; self.nodes];
        let mut node_span_r = vec![0u16; self.nodes];

        for nd in (0..self.nodes).rev() {
            let (mut sl, mut sr) = match self.ndtype[nd] {
                NodeType::End => (0, 0),
                NodeType::Bif => {
                    let v = self.nodemap[nd];
                    let lnd = self.ndidx[self.cfirst[v] as usize];
                    let rnd = self.ndidx[self.cnum[v] as usize];
                    merge_spans((node_span_l[lnd], node_span_r[lnd]), (node_span_l[rnd], node_span_r[rnd]))
                }
                _ => {
                    if nd + 1 < self.nodes {
                        (node_span_l[nd + 1], node_span_r[nd + 1])
                    } else {
                        (0, 0)
                    }
                }
            };
            if self.node_lpos[nd] != 0 {
                (sl, sr) = merge_spans((self.node_lpos[nd], self.node_lpos[nd]), (sl, sr));
            }
            if self.node_rpos[nd] != 0 {
                (sl, sr) = merge_spans((sl, sr), (self.node_rpos[nd], self.node_rpos[nd]));
            }
            node_span_l[nd] = sl;
            node_span_r[nd] = sr;
        }

        for v in 0..self.m {
            let nd = self.ndidx[v];
            state_col_l[v] = node_span_l[nd];
            state_col_r[v] = node_span_r[nd];
        }
        self.state_col_l = state_col_l;
        self.state_col_r = state_col_r;
    }

    /// Return the E-value stats for the selected mode (local vs glocal, Inside vs CYK).
    pub fn mode_stats(&self, glocal: bool, cyk_only: bool) -> Option<ExpTailStats> {
        let s = self.stats?;
        let idx = match (glocal, cyk_only) {
            (true, true) => 0,   // ECMGC
            (true, false) => 1,  // ECMGI
            (false, true) => 2,  // ECMLC
            (false, false) => 3, // ECMLI
        };
        Some(s[idx])
    }
}

#[inline]
fn merge_spans(a: (u16, u16), b: (u16, u16)) -> (u16, u16) {
    match (a.0 == 0, b.0 == 0) {
        (true, true) => (0, 0),
        (true, false) => b,
        (false, true) => a,
        (false, false) => (a.0.min(b.0), a.1.max(b.1)),
    }
}
