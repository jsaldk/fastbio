//! Profile-HMM data model (port of `class HMM`, hhhmm.h).
//!
//! Row layout matches upstream: rows `0..=L+1` are allocated, match states are `1..=L`,
//! row 0 holds the begin-state transitions. All probability arrays are `f32` like upstream.

use crate::params::{NAA, NTRANS};

#[derive(Clone, Debug, Default)]
pub struct Hmm {
    /// number of match states
    pub l: usize,
    pub n_in: i32,
    pub n_filtered: i32,
    pub neff_hmm: f32,
    /// HMM name = first word of longname
    pub name: String,
    /// full description line of the first sequence (NAME field)
    pub longname: String,
    /// basename (with path, without extension) of the source file
    pub file: String,
    pub fam: String,
    pub sfam: String,
    pub fold: String,
    pub cl: String,
    /// f[i][a]: amino-acid frequencies WITHOUT pseudocounts
    pub f: Vec<[f32; NAA]>,
    /// g[i][a]: amino-acid frequencies with full substitution-matrix pseudocounts
    pub g: Vec<[f32; NAA]>,
    /// p[i][a]: emission probabilities WITH optimum pseudocounts (later divided by null model)
    pub p: Vec<[f32; NAA]>,
    /// tr[i][X2Y]: log2 transition probabilities M2M M2I M2D I2M I2I D2M D2D
    pub tr: Vec<[f32; NTRANS]>,
    pub neff_m: Vec<f32>,
    pub neff_i: Vec<f32>,
    pub neff_d: Vec<f32>,
    /// pav[a]: average amino-acid frequencies
    pub pav: [f32; NAA],
    /// secondary structure (0 = none); length L+2, position 1..=L
    pub ss_dssp: Vec<u8>,
    pub sa_dssp: Vec<u8>,
    pub ss_pred: Vec<u8>,
    pub ss_conf: Vec<u8>,
    /// l[i]: position of i'th match state in the alignment
    pub lpos: Vec<i32>,
    pub trans_lin: bool,
    pub has_pseudocounts: bool,
    pub divided_by_local_bg_freqs: bool,
    pub lamda: f32,
    pub mu: f32,
    /// sequences stored for display (names + residues, residues indexed from 1 like upstream:
    /// `seq[k][0]` is a placeholder byte)
    pub sname: Vec<String>,
    pub seq: Vec<Vec<u8>>,
    pub n_display: i32,
    pub n_seqs: i32,
    pub ncons: i32,
    pub nfirst: i32,
    pub nss_dssp: i32,
    pub nsa_dssp: i32,
    pub nss_pred: i32,
    pub nss_conf: i32,
    /// transition pseudocounts already added (upstream `trans_lin == 2`); `trans_lin` above
    /// is upstream `trans_lin == 1` (linear-space transitions)
    pub has_trans_pseudocounts: bool,
}

impl Hmm {
    /// Allocate an empty HMM with `l` match states (rows 0..=l+1), mirroring upstream defaults.
    pub fn with_len(l: usize) -> Self {
        let rows = l + 2;
        Hmm {
            l,
            f: vec![[0.0; NAA]; rows],
            g: vec![[0.0; NAA]; rows],
            p: vec![[0.0; NAA]; rows],
            tr: vec![[0.0; NTRANS]; rows],
            neff_m: vec![0.0; rows],
            neff_i: vec![0.0; rows],
            neff_d: vec![0.0; rows],
            ss_dssp: vec![0; rows],
            sa_dssp: vec![0; rows],
            ss_pred: vec![0; rows],
            ss_conf: vec![0; rows],
            lpos: vec![0; rows],
            ncons: -1,
            nfirst: -1,
            nss_dssp: -1,
            nsa_dssp: -1,
            nss_pred: -1,
            nss_conf: -1,
            ..Default::default()
        }
    }

    /// Resize all per-column arrays to hold rows 0..=l+1.
    pub fn resize(&mut self, l: usize) {
        let rows = l + 2;
        self.l = l;
        self.f.resize(rows, [0.0; NAA]);
        self.g.resize(rows, [0.0; NAA]);
        self.p.resize(rows, [0.0; NAA]);
        self.tr.resize(rows, [0.0; NTRANS]);
        self.neff_m.resize(rows, 0.0);
        self.neff_i.resize(rows, 0.0);
        self.neff_d.resize(rows, 0.0);
        self.ss_dssp.resize(rows, 0);
        self.sa_dssp.resize(rows, 0);
        self.ss_pred.resize(rows, 0);
        self.ss_conf.resize(rows, 0);
        self.lpos.resize(rows, 0);
    }
}

/// Parity-harness dump records written by the instrumented upstream build
/// (`hhdump_hmm` / `hhdump_hit`). Floats are IEEE bit patterns in hex.
pub mod dump {
    use super::Hmm;
    use std::io::{BufRead, BufReader};

    #[derive(Clone, Debug)]
    pub struct HmmDump {
        pub name: String,
        pub l: usize,
        pub n_in: i32,
        pub n_filtered: i32,
        pub neff_hmm: f32,
        pub trans_lin: bool,
        pub has_pseudocounts: bool,
        pub pav: [f32; 20],
        pub f: Vec<[f32; 20]>,
        pub g: Vec<[f32; 20]>,
        pub p: Vec<[f32; 20]>,
        pub tr: Vec<[f32; 7]>,
        pub neff_m: Vec<f32>,
        pub neff_i: Vec<f32>,
        pub neff_d: Vec<f32>,
    }

    impl HmmDump {
        /// Convert to an `Hmm` (rows 0..=L+1) carrying every dumped array.
        pub fn to_hmm(&self) -> Hmm {
            let mut h = Hmm::with_len(self.l);
            h.name = self.name.clone();
            h.n_in = self.n_in;
            h.n_filtered = self.n_filtered;
            h.neff_hmm = self.neff_hmm;
            h.trans_lin = self.trans_lin;
            h.has_pseudocounts = self.has_pseudocounts;
            h.pav = self.pav;
            h.f = self.f.clone();
            h.g = self.g.clone();
            h.p = self.p.clone();
            h.tr = self.tr.clone();
            h.neff_m = self.neff_m.clone();
            h.neff_i = self.neff_i.clone();
            h.neff_d = self.neff_d.clone();
            h
        }
    }

    #[derive(Clone, Debug)]
    pub struct HitDump {
        pub name: String,
        pub file: String,
        pub irep: i32,
        pub score: f32,
        pub score_ss: f32,
        pub score_aass: f32,
        pub pval: f64,
        pub log_pval: f64,
        pub eval: f64,
        pub log_eval: f64,
        pub probab: f32,
        pub i1: i32,
        pub i2: i32,
        pub j1: i32,
        pub j2: i32,
        pub matched_cols: i32,
        pub nsteps: i32,
        pub sum_of_probs: f32,
        /// alignment path from first to last aligned pair: (i, j, state)
        pub steps: Vec<(i32, i32, i32)>,
    }

    fn hf(s: &str) -> f32 {
        f32::from_bits(u32::from_str_radix(s, 16).expect("hex f32"))
    }
    fn hd(s: &str) -> f64 {
        f64::from_bits(u64::from_str_radix(s, 16).expect("hex f64"))
    }
    fn arr20(it: &mut dyn Iterator<Item = &str>) -> [f32; 20] {
        let mut a = [0f32; 20];
        for v in a.iter_mut() {
            *v = hf(it.next().unwrap());
        }
        a
    }

    pub fn read_hmm_dumps(path: &str) -> Vec<HmmDump> {
        let fh = BufReader::new(std::fs::File::open(path).unwrap_or_else(|e| panic!("{path}: {e}")));
        let mut out = Vec::new();
        let mut cur: Option<HmmDump> = None;
        for line in fh.lines() {
            let line = line.unwrap();
            let cols: Vec<&str> = line.split('\t').collect();
            match cols[0] {
                "HMM" => {
                    cur = Some(HmmDump {
                        name: cols[1].to_string(),
                        l: cols[2].parse().unwrap(),
                        n_in: cols[3].parse().unwrap(),
                        n_filtered: cols[4].parse().unwrap(),
                        neff_hmm: hf(cols[5]),
                        trans_lin: cols[6] == "1",
                        has_pseudocounts: cols[7] == "1",
                        pav: [0.0; 20],
                        f: vec![],
                        g: vec![],
                        p: vec![],
                        tr: vec![],
                        neff_m: vec![],
                        neff_i: vec![],
                        neff_d: vec![],
                    })
                }
                "PAV" => {
                    let mut it = cols[1..].iter().copied();
                    cur.as_mut().unwrap().pav = arr20(&mut it);
                }
                "END" => out.push(cur.take().unwrap()),
                _ => {
                    let d = cur.as_mut().unwrap();
                    let mut it = cols[1..].iter().copied();
                    assert_eq!(it.next(), Some("F"));
                    d.f.push(arr20(&mut it));
                    assert_eq!(it.next(), Some("G"));
                    d.g.push(arr20(&mut it));
                    assert_eq!(it.next(), Some("P"));
                    d.p.push(arr20(&mut it));
                    assert_eq!(it.next(), Some("T"));
                    let mut t = [0f32; 7];
                    for v in t.iter_mut() {
                        *v = hf(it.next().unwrap());
                    }
                    d.tr.push(t);
                    assert_eq!(it.next(), Some("N"));
                    d.neff_m.push(hf(it.next().unwrap()));
                    d.neff_i.push(hf(it.next().unwrap()));
                    d.neff_d.push(hf(it.next().unwrap()));
                }
            }
        }
        out
    }

    pub fn read_hit_dumps(path: &str) -> Vec<HitDump> {
        let fh = BufReader::new(std::fs::File::open(path).unwrap_or_else(|e| panic!("{path}: {e}")));
        let mut out: Vec<HitDump> = Vec::new();
        for line in fh.lines() {
            let line = line.unwrap();
            let c: Vec<&str> = line.split('\t').collect();
            if c[0] == "HIT" {
                out.push(HitDump {
                    name: c[1].to_string(),
                    file: c[2].to_string(),
                    irep: c[3].parse().unwrap(),
                    score: hf(c[4]),
                    score_ss: hf(c[5]),
                    score_aass: hf(c[6]),
                    pval: hd(c[7]),
                    log_pval: hd(c[8]),
                    eval: hd(c[9]),
                    log_eval: hd(c[10]),
                    probab: hf(c[11]),
                    i1: c[12].parse().unwrap(),
                    i2: c[13].parse().unwrap(),
                    j1: c[14].parse().unwrap(),
                    j2: c[15].parse().unwrap(),
                    matched_cols: c[16].parse().unwrap(),
                    nsteps: c[17].parse().unwrap(),
                    sum_of_probs: hf(c[18]),
                    steps: vec![],
                });
            } else if c[0] == "STEPS" {
                let h = out.last_mut().unwrap();
                h.steps = c[1..]
                    .iter()
                    .map(|s| {
                        let v: Vec<i32> = s.split(':').map(|x| x.parse().unwrap()).collect();
                        (v[0], v[1], v[2])
                    })
                    .collect();
            }
        }
        out
    }
}
