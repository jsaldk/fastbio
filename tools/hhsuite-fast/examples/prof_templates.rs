//! Developer profile: time hhm template parsing vs PrepareTemplateHMM over a whole _hhm DB.
//! usage: prof_templates <db_base> <query.a3m>
use hhsuite_fast::ffindex::HHblitsDatabase;
use hhsuite_fast::matrices::SubstMatrices;
use hhsuite_fast::params::{Mode, Parameters};
use hhsuite_fast::{hhm, pseudo};
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let par = Parameters { mode: Mode::HHsearch, ..Default::default() };
    let m = SubstMatrices::new(par.matrix);
    let db = HHblitsDatabase::open(&a[1], true);
    let mut pb = m.pb;
    let (mut q, _) = hhm::read_query(&par, &a[2], 10238, &mut pb, &m);
    pseudo::prepare_query_hmm(&par, 0, &mut q, Some(hhsuite_fast::crf::CrfEngine::default_engine()), &m, &pb);
    let es = db.init_no_prefilter();
    let (mut tr, mut tp) = (0f64, 0f64);
    let mut cols = 0usize;
    let mut bytes = 0usize;
    for e in &es {
        let data = db.entry_data(e);
        bytes += data.len();
        let t0 = Instant::now();
        let (mut t, fmt) = hhm::template_from_entry(&par, data, db.entry_name(e), true, &mut pb, &m);
        tr += t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        pseudo::prepare_template_hmm(&par, &q, &mut t, fmt, false, &m, &pb);
        tp += t0.elapsed().as_secs_f64();
        cols += t.l;
    }
    let t0 = Instant::now();
    let mut nl = 0usize;
    for e in &es {
        nl += hhsuite_fast::alignment::lines(db.entry_data(e)).count();
    }
    println!("lines() only: {nl} lines in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    let t0 = Instant::now();
    for e in &es {
        let d = db.entry_data(e);
        let _ = hhm::read_hhm(&d[..d.len() - 1], &par, &mut pb, "x");
    }
    println!("read_hhm only: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    let t0 = Instant::now();
    for _ in &es {
        let mut h = hhsuite_fast::hmm::Hmm::with_len(0);
        h.resize(243);
        std::hint::black_box(&h);
    }
    println!("Hmm alloc only: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
    println!("{} templates, {} cols, {} MB: read {:.1} ms ({:.0} MB/s), prepare {:.1} ms", es.len(), cols, bytes >> 20, tr * 1e3, bytes as f64 / 1e6 / tr, tp * 1e3);
}
