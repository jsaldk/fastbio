//! Domain definition by posterior decoding heuristics (port of p7_domaindef.c, plus the
//! P7_SPENSEMBLE segment-pair clustering of p7_spensemble.c and esl_cluster single linkage).

use crate::alidisplay::{alidisplay_create, SeqInfo};
use crate::alphabet::KP;
use crate::decoding::{decoding, domain_decoding};
use crate::easel::Randomness;
use crate::fwdback::{backward, forward, FbProfile, Omx};
use crate::null2::{null2_by_expectation, null2_by_trace};
use crate::optacc::{oa_trace, optimal_accuracy};
use crate::profile::Profile;
use crate::stotrace::{stochastic_trace, ECache};
use crate::trace::Trace;
use crate::types::Domain;

// ---------------------------------------------------------------- segment-pair ensemble

#[derive(Clone, Copy, Debug, Default)]
pub struct SpCoord {
    pub idx: i32,
    pub i: i32,
    pub j: i32,
    pub k: i32,
    pub m: i32,
    pub prob: f32,
}

#[derive(Debug, Default)]
pub struct SpEnsemble {
    pub nsamples: i32,
    pub sp: Vec<SpCoord>,
    workspace: Vec<usize>,
    pub assignment: Vec<i32>,
    pub nc: usize,
    epc: Vec<i32>,
    pub sigc: Vec<SpCoord>,
}

const MIN_OVERLAP: f32 = 0.8;
const OF_SMALLER: bool = true;
const MAX_DIAGDIFF: i32 = 4;
const MIN_POSTERIOR: f32 = 0.25;
const MIN_ENDPOINTP: f32 = 0.02;

fn link_spsamples(h1: &SpCoord, h2: &SpCoord) -> bool {
    let nov = h1.j.min(h2.j) - h1.i.max(h2.i) + 1;
    let n = if OF_SMALLER { (h1.j - h1.i + 1).min(h2.j - h2.i + 1) } else { (h1.j - h1.i + 1).max(h2.j - h2.i + 1) };
    if (nov as f32) / (n as f32) < MIN_OVERLAP {
        return false;
    }
    let nov = h1.m.min(h2.m) - h1.k.max(h2.k);
    let n = if OF_SMALLER { (h1.m - h1.k + 1).min(h2.m - h2.k + 1) } else { (h1.m - h1.k + 1).max(h2.m - h2.k + 1) };
    if (nov as f32) / (n as f32) < MIN_OVERLAP {
        return false;
    }
    let d1 = h1.i - h1.k;
    let d2 = h2.i - h2.k;
    if (d1 - d2).abs() <= MAX_DIAGDIFF {
        return true;
    }
    let d1 = h1.j - h1.m;
    let d2 = h2.j - h2.m;
    if (d1 - d2).abs() <= MAX_DIAGDIFF {
        return true;
    }
    false
}

/// esl_vec_IArgMax()
fn iargmax(v: &[i32]) -> usize {
    let mut best = 0;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best
}

impl SpEnsemble {
    pub fn reuse(&mut self) {
        self.nsamples = 0;
        self.sp.clear();
        self.nc = 0;
        self.sigc.clear();
    }

    /// p7_spensemble_Add()
    pub fn add(&mut self, sampleidx: i32, i: i32, j: i32, k: i32, m: i32) {
        if sampleidx > self.nsamples {
            panic!("seg pair's <sampleidx> is out of order");
        } else if sampleidx == self.nsamples {
            self.nsamples += 1;
        }
        self.sp.push(SpCoord { idx: sampleidx, i, j, k, m, prob: 0.0 });
    }

    /// esl_cluster_SingleLinkage() over the sampled segment pairs.
    fn single_linkage(&mut self) {
        let n = self.sp.len();
        self.workspace.clear();
        self.workspace.resize(2 * n, 0);
        self.assignment.clear();
        self.assignment.resize(n, 0);
        let (a, b) = self.workspace.split_at_mut(n);
        for v in 0..n {
            a[v] = n - v - 1;
        }
        let mut na = n;
        let mut nb = 0usize;
        let mut nc = 0i32;
        while na > 0 {
            let v = a[na - 1];
            na -= 1;
            b[nb] = v;
            nb += 1;
            while nb > 0 {
                let v = b[nb - 1];
                nb -= 1;
                self.assignment[v] = nc;
                let mut ii = na;
                while ii > 0 {
                    let i = ii - 1;
                    if link_spsamples(&self.sp[v], &self.sp[a[i]]) {
                        let w = a[i];
                        a[i] = a[na - 1];
                        na -= 1;
                        b[nb] = w;
                        nb += 1;
                    }
                    ii -= 1;
                }
            }
            nc += 1;
        }
        self.nc = nc as usize;
    }

    /// p7_spensemble_Cluster(); returns the number of significant clusters (sigc).
    pub fn cluster(&mut self) -> usize {
        self.single_linkage();
        self.sigc.clear();
        let n = self.sp.len();
        for c in 0..self.nc as i32 {
            let mut idx_of_last = -1;
            let mut ninc = 0i32;
            for h in 0..n {
                if self.assignment[h] == c {
                    if self.sp[h].idx != idx_of_last {
                        ninc += 1;
                    }
                    idx_of_last = self.sp[h].idx;
                }
            }
            if (ninc as f32) / (self.nsamples as f32) < MIN_POSTERIOR {
                continue;
            }
            let (mut imin, mut imax, mut jmin, mut jmax, mut kmin, mut kmax, mut mmin, mut mmax) = (0, 0, 0, 0, 0, 0, 0, 0);
            for h in 0..n {
                if self.assignment[h] == c {
                    let s = self.sp[h];
                    if imin == 0 {
                        imin = s.i;
                        imax = s.i;
                        jmin = s.j;
                        jmax = s.j;
                        kmin = s.k;
                        kmax = s.k;
                        mmin = s.m;
                        mmax = s.m;
                    } else {
                        imin = imin.min(s.i);
                        imax = imax.max(s.i);
                        jmin = jmin.min(s.j);
                        jmax = jmax.max(s.j);
                        kmin = kmin.min(s.k);
                        kmax = kmax.max(s.k);
                        mmin = mmin.min(s.m);
                        mmax = mmax.max(s.m);
                    }
                }
            }
            let epc_threshold = ((ninc as f32) * MIN_ENDPOINTP).ceil() as i32;

            let count = |epc: &mut Vec<i32>, lo: i32, hi: i32, f: &dyn Fn(&SpCoord) -> i32| {
                epc.clear();
                epc.resize((hi - lo + 1) as usize, 0);
                for h in 0..n {
                    if self.assignment[h] == c {
                        epc[(f(&self.sp[h]) - lo) as usize] += 1;
                    }
                }
            };
            let mut epc = std::mem::take(&mut self.epc);

            count(&mut epc, imin, imax, &|s| s.i);
            let mut best_i = imin;
            while best_i <= imax && epc[(best_i - imin) as usize] < epc_threshold {
                best_i += 1;
            }
            if best_i > imax {
                best_i = imin + iargmax(&epc) as i32;
            }

            count(&mut epc, kmin, kmax, &|s| s.k);
            let mut best_k = kmin;
            while best_k <= kmax && epc[(best_k - kmin) as usize] < epc_threshold {
                best_k += 1;
            }
            if best_k > kmax {
                best_k = kmin + iargmax(&epc) as i32;
            }

            count(&mut epc, jmin, jmax, &|s| s.j);
            let mut best_j = jmax;
            while best_j >= jmin && epc[(best_j - jmin) as usize] < epc_threshold {
                best_j -= 1;
            }
            if best_j < jmin {
                best_j = jmin + iargmax(&epc) as i32;
            }

            count(&mut epc, mmin, mmax, &|s| s.m);
            let mut best_m = mmax;
            while best_m >= mmin && epc[(best_m - mmin) as usize] < epc_threshold {
                best_m -= 1;
            }
            if best_m < mmin {
                best_m = mmin + iargmax(&epc) as i32;
            }
            self.epc = epc;

            if best_i > best_j || best_k > best_m {
                continue;
            }
            self.sigc.push(SpCoord {
                idx: c,
                i: best_i,
                j: best_j,
                k: best_k,
                m: best_m,
                prob: (ninc as f32) / (self.nsamples as f32),
            });
        }
        // glibc qsort (mergesort for small arrays) is stable; so is sort_by_key.
        self.sigc.sort_by_key(|s| s.i);
        self.sigc.len()
    }
}

// ---------------------------------------------------------------- domain definition

const RT1: f32 = 0.25;
const RT2: f32 = 0.10;
const RT3: f32 = 0.20;
pub const NSAMPLES: usize = 200;

/// is_multidomain_region() on the domain-decoding arrays.
fn is_multidomain(btot: &[f32], etot: &[f32], i: usize, j: usize) -> bool {
    let mut max = -1.0f32;
    for z in i..=j {
        let a = etot[z] - etot[i - 1];
        let b = btot[j] - btot[z - 1];
        let expected_n = if a < b { a } else { b };
        max = if max > expected_n { max } else { expected_n };
    }
    max >= RT3
}

/// The regions p7_domaindef_ByPosteriorHeuristics() visits, in order: (i, j, multidomain).
/// They depend only on the decoding arrays btot/etot/mocc[0..=l].
pub fn region_list(btot: &[f32], etot: &[f32], mocc: &[f32], l: usize) -> Vec<(usize, usize, bool)> {
    let mut out = Vec::new();
    let mut i: isize = -1;
    let mut triggered = false;
    for j in 1..=l {
        if !triggered {
            if mocc[j] - (btot[j] - btot[j - 1]) < RT2 {
                i = j as isize;
            } else if i == -1 {
                i = j as isize;
            }
            if mocc[j] >= RT1 {
                triggered = true;
            }
        } else if mocc[j] - (etot[j] - etot[j - 1]) < RT2 {
            let iu = i as usize;
            out.push((iu, j, is_multidomain(btot, etot, iu, j)));
            i = -1;
            triggered = false;
        }
    }
    out
}

/// A region trace ensemble computed elsewhere (GPU): per-residue null2 sums over the 200
/// traces (n2[p-1] for region residue p), and the sampled domains (trace, i, j, k, m) with
/// i, j relative to the region, in sampling order.
#[derive(Clone, Copy)]
pub struct Ensemble<'a> {
    pub ireg: usize,
    pub jreg: usize,
    pub n2: &'a [f32],
    pub sp: &'a [[u16; 5]],
}

/// P7_DOMAINDEF: reusable working memory and per-sequence results.
#[derive(Debug)]
pub struct DomainDef {
    pub mocc: Vec<f32>,
    pub btot: Vec<f32>,
    pub etot: Vec<f32>,
    pub n2sc: Vec<f32>,
    pub rng: Randomness,
    pub do_reseeding: bool,
    pub sp: SpEnsemble,
    pub tr: Trace,
    pub fwd: Omx,
    pub bck: Omx,
    pub null2: [f32; KP],
    pub dcl: Vec<Domain>,
    pub nexpected: f32,
    pub nregions: i32,
    pub nclustered: i32,
    pub noverlaps: i32,
    pub nenvelopes: i32,
    ecache: ECache,
}

impl DomainDef {
    pub fn new(seed: u32) -> Self {
        DomainDef {
            mocc: Vec::new(),
            btot: Vec::new(),
            etot: Vec::new(),
            n2sc: Vec::new(),
            rng: Randomness::new_fast(seed),
            do_reseeding: true,
            sp: SpEnsemble::default(),
            tr: Trace::default(),
            fwd: Omx::default(),
            bck: Omx::default(),
            null2: [0.0; KP],
            dcl: Vec::new(),
            nexpected: 0.0,
            nregions: 0,
            nclustered: 0,
            noverlaps: 0,
            nenvelopes: 0,
            ecache: ECache::default(),
        }
    }

    /// p7_domaindef_Reuse()
    pub fn reuse(&mut self) {
        self.dcl.clear();
        self.nexpected = 0.0;
        self.nregions = 0;
        self.nclustered = 0;
        self.noverlaps = 0;
        self.nenvelopes = 0;
        self.sp.reuse();
        self.tr.reuse();
    }

    fn grow_to(&mut self, l: usize) {
        if self.mocc.len() < l + 1 {
            self.mocc.resize(l + 1, 0.0);
            self.btot.resize(l + 1, 0.0);
            self.etot.resize(l + 1, 0.0);
            self.n2sc.resize(l + 1, 0.0);
        }
    }

    /// region_trace_ensemble(): `self.fwd` holds a full multihit Forward matrix of dsq[ireg..=jreg].
    /// Returns the number of non-dominated clusters left in `self.sp.sigc`.
    fn region_trace_ensemble(&mut self, om: &FbProfile, dsq: &[u8], ireg: usize, jreg: usize) -> usize {
        self.sample_traces(om, dsq, ireg, jreg);
        self.finish_ensemble(ireg, jreg)
    }

    /// CPU reference for the GPU ensembles (gpucheck): Forward of the region with `om`
    /// (multihit, full target length), then the 200 traces; returns the null2 sums of the
    /// region residues and the sampled domains (trace, i, j relative to the region, k, m).
    pub fn sample_region(&mut self, om: &FbProfile, dsq: &[u8], ireg: usize, jreg: usize) -> (Vec<f32>, Vec<[i32; 5]>) {
        self.grow_to(jreg);
        self.sp.reuse();
        self.tr.reuse();
        forward(true, &dsq[ireg - 1..], jreg - ireg + 1, om, &mut self.fwd);
        self.sample_traces(om, dsq, ireg, jreg);
        let n2 = self.n2sc[ireg..=jreg].to_vec();
        let o = ireg as i32 - 1;
        let sp = self.sp.sp.iter().map(|c| [c.idx, c.i - o, c.j - o, c.k, c.m]).collect();
        self.sp.reuse();
        (n2, sp)
    }

    /// The sampling part of region_trace_ensemble(): n2sc[ireg..=jreg] gets the sums over the
    /// traces, self.sp the sampled domains.
    fn sample_traces(&mut self, om: &FbProfile, dsq: &[u8], ireg: usize, jreg: usize) {
        let lr = jreg - ireg + 1;
        for v in &mut self.n2sc[ireg..ireg + lr] {
            *v = 0.0;
        }
        if self.do_reseeding {
            self.rng.reseed();
        }
        self.ecache.reset(lr);
        for t in 0..NSAMPLES {
            let tt = crate::prof::start();
            stochastic_trace(&mut self.rng, lr, om, &self.fwd, &mut self.tr, &mut self.ecache);
            self.tr.index();
            crate::prof::add(crate::prof::STO_TR, tt, 1);
            let mut pos = 1usize;
            for d in 0..self.tr.ndom {
                let tr = &self.tr;
                self.sp.add(
                    t as i32,
                    tr.sqfrom[d] + ireg as i32 - 1,
                    tr.sqto[d] + ireg as i32 - 1,
                    tr.hmmfrom[d],
                    tr.hmmto[d],
                );
                let tn = crate::prof::start();
                null2_by_trace(om, tr, tr.tfrom[d], tr.tto[d], &mut self.bck, &mut self.null2);
                crate::prof::add(crate::prof::STO_N2, tn, 1);
                while pos as i32 <= tr.sqfrom[d] {
                    self.n2sc[ireg + pos - 1] += 1.0;
                    pos += 1;
                }
                while pos as i32 <= tr.sqto[d] {
                    self.n2sc[ireg + pos - 1] += self.null2[dsq[ireg + pos - 1] as usize];
                    pos += 1;
                }
            }
            while pos <= lr {
                self.n2sc[ireg + pos - 1] += 1.0;
                pos += 1;
            }
            self.tr.reuse();
        }
    }

    /// The same result as region_trace_ensemble() from an ensemble sampled elsewhere.
    fn load_ensemble(&mut self, e: &Ensemble, ireg: usize, jreg: usize) -> usize {
        let lr = jreg - ireg + 1;
        assert!(e.ireg == ireg && e.jreg == jreg && e.n2.len() == lr, "precomputed region ensemble does not match");
        self.n2sc[ireg..=jreg].copy_from_slice(e.n2);
        for r in e.sp {
            self.sp.add(r[0] as i32, r[1] as i32 + ireg as i32 - 1, r[2] as i32 + ireg as i32 - 1, r[3] as i32, r[4] as i32);
        }
        self.finish_ensemble(ireg, jreg)
    }

    /// Tail of region_trace_ensemble(): per-residue null2 scores, clustering, dominance filter.
    fn finish_ensemble(&mut self, ireg: usize, jreg: usize) -> usize {
        for pos in ireg..=jreg {
            self.n2sc[pos] = (self.n2sc[pos] / NSAMPLES as f32).ln();
        }

        let t = crate::prof::start();
        let nc = self.sp.cluster();
        crate::prof::add(crate::prof::STO_CL, t, 1);
        let sigc = &self.sp.sigc;
        let mut dominated = vec![false; nc];
        for d in 0..nc {
            for d2 in (d + 1)..nc {
                let nov = sigc[d].j.min(sigc[d2].j) - sigc[d].i.max(sigc[d2].i) + 1;
                if nov == 0 {
                    break;
                }
                let n = (sigc[d].j - sigc[d].i + 1).min(sigc[d2].j - sigc[d2].i + 1);
                if ((nov as f32) / (n as f32)) as f64 >= 0.8 {
                    if sigc[d].prob > sigc[d2].prob {
                        dominated[d2] = true;
                    } else {
                        dominated[d] = true;
                    }
                }
            }
        }
        let mut d = 0;
        for d2 in 0..nc {
            if dominated[d2] {
                continue;
            }
            if d != d2 {
                self.sp.sigc[d] = self.sp.sigc[d2];
            }
            d += 1;
        }
        self.sp.sigc.truncate(d);
        d
    }

    /// rescore_isolated_domain() (non-long-target path). Returns true if a domain was added.
    fn rescore_isolated_domain(
        &mut self,
        om: &FbProfile,
        gm: &Profile,
        sq: &SeqInfo,
        i: usize,
        j: usize,
        null2_is_done: bool,
    ) -> bool {
        let ld = j - i + 1;
        let _tr = crate::prof::Timer::new(crate::prof::RESC);
        let sub = &sq.dsq[i - 1..];
        let t = crate::prof::start();
        let envsc = forward(true, sub, ld, om, &mut self.fwd);
        backward(true, sub, ld, om, &self.fwd, &mut self.bck);
        crate::prof::add(crate::prof::RESC_FB, t, 1);
        let t = crate::prof::start();
        if decoding(om, &self.fwd, &mut self.bck).is_err() {
            self.tr.reuse();
            return false;
        }
        crate::prof::add(crate::prof::RESC_DEC, t, 1);
        let t = crate::prof::start();
        let oasc = optimal_accuracy(om, &self.bck, &mut self.fwd);
        oa_trace(om, &self.bck, &self.fwd, &mut self.tr);
        crate::prof::add(crate::prof::RESC_OA, t, 1);
        let t_ali = crate::prof::Timer::new(crate::prof::RESC_ALI);
        for z in 0..self.tr.n() {
            if self.tr.i[z] > 0 {
                self.tr.i[z] += i as i32 - 1;
            }
        }
        let ad = alidisplay_create(&self.tr, om, gm, sq);

        if !null2_is_done {
            null2_by_expectation(om, &mut self.bck, &mut self.null2);
            for pos in i..=j {
                self.n2sc[pos] = self.null2[sq.dsq[pos] as usize].ln();
            }
        }
        drop(t_ali);
        let mut domcorrection = 0.0f32;
        for pos in i..=j {
            domcorrection += self.n2sc[pos];
        }
        self.dcl.push(Domain {
            ienv: i as i64,
            jenv: j as i64,
            iali: ad.sqfrom,
            jali: ad.sqto,
            envsc,
            domcorrection,
            dombias: 0.0,
            oasc,
            bitscore: 0.0,
            lnp: 0.0,
            is_reported: false,
            is_included: false,
            ad: Some(ad),
        });
        self.tr.reuse();
        true
    }

    /// p7_domaindef_ByPosteriorHeuristics() (non-long-target). `oxf`/`oxb` are the parser
    /// Forward/Backward matrices of the whole sequence. `om` is restored before returning.
    pub fn by_posterior_heuristics(&mut self, sq: &SeqInfo, om: &mut FbProfile, gm: &Profile, oxf: &Omx, oxb: &Omx) {
        self.reuse();
        self.grow_to(sq.l);
        let td = crate::prof::start();
        if domain_decoding(om, oxf, oxb, &mut self.btot, &mut self.etot, &mut self.mocc).is_err() {
            panic!("domain definition workflow failure: domain decoding overflow");
        }
        crate::prof::add(crate::prof::DDEC, td, 1);
        self.define_regions(sq, om, gm, &[]);
    }

    /// Same as `by_posterior_heuristics`, with p7_DomainDecoding() already done elsewhere (GPU):
    /// `dd` holds btot[0..=L], etot[0..=L], mocc[0..=L].
    /// `ens`: precomputed trace ensembles of (some of) the multidomain regions, in region order.
    pub fn by_posterior_heuristics_decoded(&mut self, sq: &SeqInfo, om: &mut FbProfile, gm: &Profile, dd: &[f32], ens: &[Ensemble]) {
        let n = sq.l + 1;
        assert_eq!(dd.len(), 3 * n, "decoding arrays do not match the sequence length");
        self.reuse();
        self.grow_to(sq.l);
        self.btot[..n].copy_from_slice(&dd[..n]);
        self.etot[..n].copy_from_slice(&dd[n..2 * n]);
        self.mocc[..n].copy_from_slice(&dd[2 * n..]);
        self.define_regions(sq, om, gm, ens);
    }

    fn define_regions(&mut self, sq: &SeqInfo, om: &mut FbProfile, gm: &Profile, ens: &[Ensemble]) {
        let l = sq.l;
        let save_l = om.l;
        let save_multi = om.multihit;
        for v in &mut self.n2sc[..=l] {
            *v = 0.0;
        }
        self.nexpected = self.btot[l];

        om.reconfig_unihit(save_l);
        let mut ens = ens.iter().peekable();
        for (iu, j, multi) in region_list(&self.btot, &self.etot, &self.mocc, l) {
            self.nregions += 1;
            if multi {
                self.nclustered += 1;
                let ts = crate::prof::start();
                let nc = match ens.peek() {
                    Some(e) if e.ireg == iu && e.jreg == j => {
                        let e = *ens.next().unwrap();
                        self.load_ensemble(&e, iu, j)
                    }
                    _ => {
                        om.reconfig_multihit(save_l);
                        forward(true, &sq.dsq[iu - 1..], j - iu + 1, om, &mut self.fwd);
                        crate::prof::add(crate::prof::STO_FWD, ts, 1);
                        let nc = self.region_trace_ensemble(om, sq.dsq, iu, j);
                        om.reconfig_unihit(save_l);
                        nc
                    }
                };
                crate::prof::add(crate::prof::STO, ts, 1);

                let mut last_j2 = 0i32;
                for d in 0..nc {
                    let i2 = self.sp.sigc[d].i;
                    let j2 = self.sp.sigc[d].j;
                    if i2 <= last_j2 {
                        self.noverlaps += 1;
                    }
                    self.nenvelopes += 1;
                    if self.rescore_isolated_domain(om, gm, sq, i2 as usize, j2 as usize, true) {
                        last_j2 = j2;
                    }
                }
                self.sp.reuse();
                self.tr.reuse();
            } else {
                self.nenvelopes += 1;
                self.rescore_isolated_domain(om, gm, sq, iu, j, false);
            }
        }
        assert!(ens.next().is_none(), "precomputed region ensembles left over");
        if save_multi {
            om.reconfig_multihit(save_l);
        } else {
            om.reconfig_unihit(save_l);
        }
    }
}
