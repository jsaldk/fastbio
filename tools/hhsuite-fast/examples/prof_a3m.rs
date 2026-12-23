//! Developer profile: per-step time of building templates from an `_a3m` DB
//! (Alignment::read, Compress, Filter, FrequenciesAndTransitions).
//! usage: prof_a3m <db_base>
use hhsuite_fast::alignment::Alignment;
use hhsuite_fast::ffindex::HHblitsDatabase;
use hhsuite_fast::hmm::Hmm;
use hhsuite_fast::matrices::SubstMatrices;
use hhsuite_fast::params::{Mode, Parameters, MAXSEQDIS};
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let par = Parameters { mode: Mode::HHsearch, ..Default::default() };
    let m = SubstMatrices::new(par.matrix);
    let db = HHblitsDatabase::open(&a[1], true);
    let pb = m.pb;
    let es = db.init_no_prefilter();
    let mut t = [0f64; 4];
    let (mut nseq, mut ncols) = (0usize, 0usize);
    for e in &es {
        let mut data = db.entry_data(e);
        while data.last() == Some(&0) {
            data = &data[..data.len() - 1];
        }
        let name = db.entry_name(e);
        let t0 = Instant::now();
        let mut ali = Alignment::read(data, name, &par);
        t[0] += t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        ali.compress(name, par.m_template);
        t[1] += t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        ali.n_filtered = ali.filter(par.max_seqid_db, &m.s, par.coverage_db, par.qid_db, par.qsc_db, par.ndiff_db);
        t[2] += t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let mut h = Hmm::with_len(0);
        let mut pbx = pb;
        ali.frequencies_and_transitions(&mut h, true, &par, MAXSEQDIS, &mut pbx, &m.sim);
        t[3] += t0.elapsed().as_secs_f64();
        nseq += ali.n_in;
        ncols += h.l;
    }
    println!("{} entries, {nseq} sequences, {ncols} columns", es.len());
    for (n, v) in ["read", "compress", "filter", "frequencies_and_transitions"].iter().zip(t) {
        println!("{n:<28} {:8.1} ms", v * 1e3);
    }
}
