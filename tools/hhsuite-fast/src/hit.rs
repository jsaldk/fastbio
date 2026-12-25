//! Hit records, hit-list sorting and statistics (port of `class Hit` hhhit.h/hhhit.cpp/hhhit-inl.h,
//! `class HitList` scoring parts of hhhitlist.cpp/hhhitlist-inl.h, `List<Hit>::SortList` /
//! `ResortList` from list.h).
//!
//! Upstream sorts its hit list with a quicksort whose pivot is drawn from glibc `rand()` (never
//! seeded, so seed 1). The pivot only matters for exact ties of the sort key (score_aass, file),
//! but we reproduce it anyway: [`GlibcRand`] is a bit-exact port of glibc's `random_r` TYPE_3
//! generator and lives in [`HitList`], so a driver must keep one `HitList` per process run, like
//! upstream keeps one `HHblits::hitlist`.

use crate::hmm::Hmm;

/// Viterbi / MAC pair states stored in `Hit::states` (ViterbiMatrix constants).
pub const STOP: u8 = 0;
pub const MM: u8 = 2;
pub const GD: u8 = 3;
pub const IM: u8 = 4;
pub const DG: u8 = 5;
pub const MI: u8 = 6;

/// One alignment of the query with a database template (port of `class Hit`).
///
/// Step arrays (`i`, `j`, `states`, `s`, `s_ss`, `p_posterior`) are indexed like upstream:
/// step 1 is the LAST aligned pair, step `nsteps` the first; index 0 is unused except when a MAC
/// backtrace finds no match-match start (then `nsteps == 0` and `i[0]`, `j[0]` hold the cell).
#[derive(Clone, Debug, Default)]
pub struct Hit {
    /// index of the template in the caller's database-entry list
    pub entry: usize,
    /// database entry name (`HHEntry::getName()`), used to group alternative alignments
    pub entry_name: String,
    pub longname: String,
    pub name: String,
    pub file: String,
    pub fam: String,
    pub sfam: String,
    pub fold: String,
    pub cl: String,
    pub score: f32,
    pub score_aass: f32,
    pub score_ss: f32,
    pub pval: f64,
    pub log_pval: f64,
    pub eval: f64,
    pub log_eval: f64,
    pub probab: f32,
    /// scaled total forward probability (set by MAC realignment)
    pub pforward: f64,
    /// number of match states in the template
    pub l: i32,
    pub irep: i32,
    pub n_display: i32,
    pub sname: Vec<String>,
    pub seq: Vec<Vec<u8>>,
    pub nss_dssp: i32,
    pub nsa_dssp: i32,
    pub nss_pred: i32,
    pub nss_conf: i32,
    pub nfirst: i32,
    pub ncons: i32,
    pub nsteps: i32,
    pub i: Vec<i32>,
    pub j: Vec<i32>,
    pub states: Vec<u8>,
    pub s: Vec<f32>,
    pub s_ss: Vec<f32>,
    /// posterior probability per step (MM states), `None` until MAC realignment
    pub p_posterior: Option<Vec<f32>>,
    pub i1: i32,
    pub i2: i32,
    pub j1: i32,
    pub j2: i32,
    pub matched_cols: i32,
    pub ssm1: i32,
    pub ssm2: i32,
    pub sum_of_probs: f32,
    pub neff_hmm: f32,
    pub realign_around_viterbi: bool,
    /// MAC path of this hit (all backtrace cells), excluded when realigning the next irep
    pub alt_i: Vec<i32>,
    pub alt_j: Vec<i32>,
}

impl Hit {
    /// Port of `Hit::initHitFromHMM`: copy template annotation and display sequences.
    pub fn init_from_hmm(q: &Hmm, t: &Hmm, nseqdis: i32, ssm: i32) -> Hit {
        let n_display = t.n_display.min(
            nseqdis
                + (t.nss_dssp >= 0) as i32
                + (t.nsa_dssp >= 0) as i32
                + (t.nss_pred >= 0) as i32
                + (t.nss_conf >= 0) as i32
                + (t.ncons >= 0) as i32,
        );
        let nd = n_display.max(0) as usize;
        let (mut ssm1, mut ssm2) = (0, 0);
        match ssm {
            0 => {}
            1 => {
                ssm1 = ss_pair_mode(q, t);
            }
            2 => {
                ssm2 = ss_pair_mode(q, t);
            }
            3 => {
                ssm1 = if q.nss_pred >= 0 && t.nss_pred >= 0 { 3 } else { 0 };
            }
            4 => {
                ssm2 = if q.nss_pred >= 0 && t.nss_pred >= 0 { 3 } else { 0 };
            }
            _ => panic!("invalid ssm mode {ssm}"),
        }
        Hit {
            longname: t.longname.clone(),
            name: t.name.clone(),
            file: t.file.clone(),
            fam: t.fam.clone(),
            sfam: t.sfam.clone(),
            fold: t.fold.clone(),
            cl: t.cl.clone(),
            n_display,
            sname: t.sname[..nd].to_vec(),
            seq: t.seq[..nd].to_vec(),
            ncons: t.ncons,
            nfirst: t.nfirst,
            nss_dssp: t.nss_dssp,
            nsa_dssp: t.nsa_dssp,
            nss_pred: t.nss_pred,
            nss_conf: t.nss_conf,
            l: t.l as i32,
            neff_hmm: t.neff_hmm,
            eval: 1.0,
            log_eval: 0.0,
            pval: 1.0,
            log_pval: 0.0,
            probab: 1.0,
            ssm1,
            ssm2,
            ..Default::default()
        }
    }

    /// `Hit::operator<`: ascending score_aass, ties broken by `strcmp(file)`.
    #[inline]
    pub fn less(&self, other: &Hit) -> bool {
        key_less(self.score_aass, &self.file, other.score_aass, &other.file)
    }

    /// Port of `Hit::CalcEvalScoreProbab` (+ the private `CalcProbab`).
    pub fn calc_eval_score_probab(&mut self, n_searched: i32, lamda: f32, loc: bool, ssm: i32, ssw: f32) {
        let ln_n = (n_searched as f64).ln();
        self.eval = (self.log_pval + ln_n).exp();
        self.log_eval = self.log_pval + ln_n;
        let a = if self.log_pval < -10.0 { self.log_pval } else { (-(1.0 - self.pval).ln()).ln() };
        let b = ((lamda * self.score_ss) as f64).min(0.0f64.max(0.2 * (self.score as f64 - 8.0)));
        self.score_aass = (a / 0.45 - b / 0.45 - 3.0) as f32;
        self.probab = self.calc_probab(loc, ssm, ssw) as f32;
    }

    fn calc_probab(&self, loc: bool, ssm: i32, ssw: f32) -> f64 {
        let s = -(self.score_aass as f64);
        if s > 200.0 {
            return 100.0;
        }
        let (a, b, c, d) = if loc {
            if ssm != 0 && (self.ssm1 != 0 || self.ssm2 != 0) && ssw > 0.0 {
                (6000.0f64.sqrt(), 2.0 * 2.5, 0.12f64.sqrt(), 2.0 * 32.0)
            } else {
                (4000.0f64.sqrt(), 2.0 * 2.5, 0.15f64.sqrt(), 2.0 * 34.0)
            }
        } else if ssm > 0 && ssw > 0.0 {
            (4000.0f64.sqrt(), 2.0 * 3.0, 0.13f64.sqrt(), 2.0 * 34.0)
        } else {
            (6000.0f64.sqrt(), 2.0 * 2.5, 0.10f64.sqrt(), 2.0 * 37.0)
        };
        let t = a * (-s / b).exp() + c * (-s / d).exp();
        100.0 / (1.0 + t * t)
    }
}

/// SS pairing used by `initHitFromHMM` for ssm 1/2: 1 = t dssp + q pred, 2 = q dssp + t pred,
/// 3 = pred/pred, 0 = none.
fn ss_pair_mode(q: &Hmm, t: &Hmm) -> i32 {
    if t.nss_dssp >= 0 && q.nss_pred >= 0 {
        1
    } else if q.nss_dssp >= 0 && t.nss_pred >= 0 {
        2
    } else if q.nss_pred >= 0 && t.nss_pred >= 0 {
        3
    } else {
        0
    }
}

#[inline]
fn key_less(sa: f32, fa: &str, sb: f32, fb: &str) -> bool {
    if sa < sb {
        return true;
    }
    if sb < sa {
        return false;
    }
    fa.as_bytes() < fb.as_bytes()
}

/// `HMM::computeScoreSSMode`: bit set of usable SS pairings (1 PRED_DSSP, 2 DSSP_PRED, 4 PRED_PRED).
pub fn compute_score_ss_mode(q: &Hmm, t: &Hmm) -> i32 {
    let mut m = 0;
    if q.nss_pred >= 0 && t.nss_dssp >= 0 {
        m |= 1;
    }
    if q.nss_dssp >= 0 && t.nss_pred >= 0 {
        m |= 2;
    }
    if q.nss_pred >= 0 && t.nss_pred >= 0 {
        m |= 4;
    }
    m
}

/// Crash when SS scoring would be needed: it is not ported.
pub fn assert_no_ss(q: &Hmm, t: &Hmm) {
    if compute_score_ss_mode(q, t) != 0 {
        panic!(
            "SS scoring not yet supported: query {} and template {} both carry secondary structure",
            q.name, t.name
        );
    }
}

// ---------------------------------------------------------------------------------------------
// EVD statistics (hhhit-inl.h, hhhitlist-inl.h)
// ---------------------------------------------------------------------------------------------

/// `Pvalue(float x, float lamda, float mu)`: h is computed in float, then widened.
#[inline]
pub fn pvalue(x: f32, lamda: f32, mu: f32) -> f64 {
    let h = (lamda * (x - mu)) as f64;
    if h > 10.0 {
        (-h).exp()
    } else {
        1.0 - (-(-h).exp()).exp()
    }
}

/// `logPvalue(float x, float lamda, float mu)`.
#[inline]
pub fn log_pvalue(x: f32, lamda: f32, mu: f32) -> f64 {
    let h = (lamda * (x - mu)) as f64;
    if h > 10.0 {
        -h
    } else if h < -2.5 {
        -(-(-h).exp()).exp()
    } else {
        (1.0 - (-(-h).exp()).exp()).ln()
    }
}

/// `calc_hidden_output`: logistic unit; `exp(float)` resolves to `expf` upstream.
#[inline]
fn calc_hidden_output(w: &[f32], bias: f32, lq: f32, lt: f32, nq: f32, nt: f32) -> f32 {
    let res = lq * w[0] + lt * w[1] + nq * w[2] + nt * w[3] + bias;
    (1.0 / (1.0 + (-res).exp() as f64)) as f32
}

/// `lamda_NN`: neural-network regression of the EVD lamda.
pub fn lamda_nn(lq: f32, lt: f32, nq: f32, nt: f32) -> f32 {
    const BIASES: [f32; 4] = [-0.73195, -1.43792, -1.18839, -3.01141];
    const W: [f32; 20] = [
        -0.52356, -3.37650, 1.12984, -0.46796, -4.71361, 0.14166, 1.66807, 0.16383, -0.94895, -1.24358, -1.20293,
        0.95434, -0.00318, 0.53022, -0.04914, -0.77046, 2.45630, 3.02905, 2.53803, 2.64379,
    ];
    let mut lamda = 0.0f32;
    for h in 0..4 {
        lamda += calc_hidden_output(&W[4 * h..], BIASES[h], lq, lt, nq, nt) * W[16 + h];
    }
    lamda
}

/// `mu_NN`: neural-network regression of the EVD mu.
pub fn mu_nn(lq: f32, lt: f32, nq: f32, nt: f32) -> f32 {
    const BIASES: [f32; 6] = [-4.25264, -3.63484, -5.86653, -4.78472, -2.76356, -2.21580];
    const W: [f32; 30] = [
        1.96172, 1.07181, -7.41256, 0.26471, 0.84643, 1.46777, -1.04800, -0.51425, 1.42697, 1.99927, 0.64647, 0.27834,
        1.34216, 1.64064, 0.35538, -8.08311, 2.30046, 1.31700, -0.46435, -0.46803, 0.90090, -3.53067, 0.59212,
        1.47503, -1.26036, 1.52812, 1.58413, -1.90409, 0.92803, -0.66871,
    ];
    let mut mu = 0.0f32;
    for h in 0..6 {
        mu += calc_hidden_output(&W[4 * h..], BIASES[h], lq, lt, nq, nt) * W[24 + h];
    }
    (20.0 * mu as f64) as f32
}

/// `const float LOG1000 = log(1000.0)` (hhdecl.h) — a float constant upstream.
#[inline]
pub fn log1000_f32() -> f32 {
    1000.0f64.ln() as f32
}

/// The NN inputs used by `CalculatePvalues` and `calculateEarlyStop`:
/// `log(L)/LOG1000` and `Neff/10.0` evaluated in double, then narrowed to float.
#[inline]
pub fn nn_inputs(q_l: i32, t_l: i32, q_neff: f32, t_neff: f32) -> (f32, f32, f32, f32) {
    let l1000 = log1000_f32() as f64;
    (
        ((q_l as f64).ln() / l1000) as f32,
        ((t_l as f64).ln() / l1000) as f32,
        (q_neff as f64 / 10.0) as f32,
        (t_neff as f64 / 10.0) as f32,
    )
}

// ---------------------------------------------------------------------------------------------
// glibc rand()
// ---------------------------------------------------------------------------------------------

/// Bit-exact port of glibc `random_r` (TYPE_3, degree 31, separation 3), i.e. `rand()`.
#[derive(Clone, Debug)]
pub struct GlibcRand {
    state: [i32; 31],
    f: usize,
    r: usize,
}

impl GlibcRand {
    /// `srand(seed)`; upstream never seeds, which equals seed 1.
    pub fn new(seed: u32) -> Self {
        let mut state = [0i32; 31];
        let mut word: i64 = if seed == 0 { 1 } else { seed as i64 };
        state[0] = word as i32;
        for s in state.iter_mut().skip(1) {
            let hi = word / 127773;
            let lo = word % 127773;
            word = 16807 * lo - 2836 * hi;
            if word < 0 {
                word += 2147483647;
            }
            *s = word as i32;
        }
        let mut g = GlibcRand { state, f: 3, r: 0 };
        for _ in 0..310 {
            g.next();
        }
        g
    }

    /// `rand()`: next value in 0..=RAND_MAX.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> i32 {
        let v = (self.state[self.f] as u32).wrapping_add(self.state[self.r] as u32);
        self.state[self.f] = v as i32;
        self.f += 1;
        if self.f >= 31 {
            self.f = 0;
            self.r += 1;
        } else {
            self.r += 1;
            if self.r >= 31 {
                self.r = 0;
            }
        }
        (v >> 1) as i32
    }
}

impl Default for GlibcRand {
    fn default() -> Self {
        GlibcRand::new(1)
    }
}

// ---------------------------------------------------------------------------------------------
// HitList
// ---------------------------------------------------------------------------------------------

/// Port of `class HitList` (scoring and sorting; printing lives in `hhr`).
#[derive(Clone, Debug, Default)]
pub struct HitList {
    pub hits: Vec<Hit>,
    /// number of distinct database entries searched so far (`HitList::N_searched`)
    pub n_searched: i32,
    /// process-wide `rand()` state consumed by `SortList`
    pub rand: GlibcRand,
}

impl HitList {
    pub fn new() -> Self {
        Self::default()
    }

    /// `List<Hit>::Push` for every hit, in order.
    pub fn push_all(&mut self, hits: Vec<Hit>) {
        self.hits.extend(hits);
    }

    /// `List<Hit>::SortList()`: randomised-pivot quicksort on (score_aass, file).
    pub fn sort_list(&mut self) {
        let n = self.hits.len();
        if n > 1 {
            self.sort_range(0, n as isize - 1, n as i32);
        }
    }

    fn sort_range(&mut self, left: isize, right: isize, sz: i32) {
        if sz <= 1 {
            return;
        }
        let k = ((self.rand.next() as f32 * sz as f32) as f64 / (2147483647.0 + 0.999)) as i32;
        let mut c = left;
        for _ in 1..k {
            c += 1;
        }
        self.hits.swap(left as usize, c as usize);
        let pivot_s = self.hits[left as usize].score_aass;
        let pivot_f = self.hits[left as usize].file.clone();
        let mut l = left - 1;
        let mut r = right + 1;
        let mut sz0 = sz + 1;
        loop {
            loop {
                r -= 1;
                sz0 -= 1;
                let h = &self.hits[r as usize];
                if !key_less(pivot_s, &pivot_f, h.score_aass, &h.file) {
                    break;
                }
            }
            loop {
                l += 1;
                let h = &self.hits[l as usize];
                if !key_less(h.score_aass, &h.file, pivot_s, &pivot_f) {
                    break;
                }
            }
            if l == r || l - 1 == r {
                break;
            }
            self.hits.swap(l as usize, r as usize);
        }
        self.sort_range(left, r, sz0);
        self.sort_range(r + 1, right, sz - sz0);
    }

    /// `List<Hit>::ResortList()`: insertion sort for presorted lists.
    pub fn resort_list(&mut self) {
        for c in 1..self.hits.len() {
            if self.hits[c].less(&self.hits[c - 1]) {
                let mut p = c as isize - 1;
                loop {
                    p -= 1;
                    if p < 0 || !self.hits[c].less(&self.hits[p as usize]) {
                        break;
                    }
                }
                let h = self.hits.remove(c);
                self.hits.insert((p + 1) as usize, h);
            }
        }
    }

    /// Port of `HitList::CalculatePvalues` (local mode NN lamda/mu), then `SortList`.
    pub fn calculate_pvalues(&mut self, q: &Hmm, loc: bool, ssm: i32, ssw: f32) {
        if !loc {
            panic!("global alignment mode (-glob) not yet supported");
        }
        if self.n_searched == 0 {
            self.n_searched = 1;
        }
        let n_searched = self.n_searched;
        for hit in self.hits.iter_mut() {
            let (lq, lt, nq, nt) = nn_inputs(q.l as i32, hit.l, q.neff_hmm, hit.neff_hmm);
            let lamda = lamda_nn(lq, lt, nq, nt);
            let mu = mu_nn(lq, lt, nq, nt);
            hit.log_pval = log_pvalue(hit.score, lamda, mu);
            hit.pval = pvalue(hit.score, lamda, mu);
            hit.calc_eval_score_probab(n_searched, lamda, loc, ssm, ssw);
        }
        self.sort_list();
    }

    /// Port of `HitList::CalculateHHblitsEvalues`: E = Ndb * P * (Epre/Ndb)^alpha, then `ResortList`.
    pub fn calculate_hhblits_evalues(
        &mut self,
        q: &Hmm,
        dbsize: i32,
        alphaa: f32,
        alphab: f32,
        alphac: f32,
        prefilter_evalue_thresh: f64,
    ) {
        let log_pcut = (prefilter_evalue_thresh / dbsize as f64).ln();
        let log_dbsize = (dbsize as f64).ln();
        for hit in self.hits.iter_mut() {
            let alpha = (alphaa + alphab * (hit.neff_hmm - 1.0) * (1.0 - alphac * (q.neff_hmm - 1.0))) as f64;
            hit.eval = (hit.log_pval + log_dbsize + alpha * log_pcut).exp();
            hit.log_eval = hit.log_pval + log_dbsize + alpha * log_pcut;
        }
        self.resort_list();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glibc_rand_seed1() {
        let mut g = GlibcRand::new(1);
        assert_eq!(g.next(), 1804289383);
        assert_eq!(g.next(), 846930886);
        assert_eq!(g.next(), 1681692777);
    }
}
