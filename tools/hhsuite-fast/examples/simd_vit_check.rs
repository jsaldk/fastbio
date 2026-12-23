//! Developer check: run the AVX-512/AVX2 first-pass Viterbi on prepared HMM dumps from the
//! parity harness and compare end cells and backtraces with upstream's `vit.dump`.
//! usage: simd_vit_check <harness_case_dir> [width]
use hhsuite_fast::hmm::dump::{read_hit_dumps, read_hmm_dumps};
use hhsuite_fast::viterbi_simd::{align_batch, best_width, simd_tr, QProfile, TView, Workspace};
use std::collections::HashMap;

fn main() {
    let dir = std::env::args().nth(1).expect("case dir");
    let width: usize = std::env::args().nth(2).map(|s| s.parse().unwrap()).unwrap_or_else(best_width);
    let q = read_hmm_dumps(&format!("{dir}/q_prep.dump")).remove(0).to_hmm();
    let ts: Vec<_> = read_hmm_dumps(&format!("{dir}/t_prep.dump")).into_iter().map(|d| d.to_hmm()).collect();
    let hits = read_hit_dumps(&format!("{dir}/vit.dump"));
    let mut first: HashMap<String, usize> = HashMap::new();
    for (k, h) in hits.iter().enumerate() {
        first.entry(h.name.clone()).or_insert(k);
    }
    let mut qp = QProfile { lq: q.l, p: vec![], tr: vec![] };
    for i in 0..=q.l {
        qp.p.extend_from_slice(&q.p[i]);
        qp.tr.extend_from_slice(&simd_tr(&q.tr[i]));
    }
    let flat: Vec<(Vec<f32>, Vec<f32>)> = ts
        .iter()
        .map(|t| {
            let mut p = vec![];
            let mut tr = vec![];
            for i in 0..=t.l {
                p.extend_from_slice(&t.p[i]);
                tr.extend_from_slice(&simd_tr(&t.tr[i]));
            }
            (p, tr)
        })
        .collect();
    let mut ws = Workspace::default();
    let t0 = std::time::Instant::now();
    let mut outs = Vec::new();
    // deliberately batch in file order (not length-sorted) to show batch independence
    for chunk in (0..ts.len()).collect::<Vec<_>>().chunks(width) {
        let views: Vec<TView> = chunk.iter().map(|&k| TView { l: ts[k].l, p: &flat[k].0, tr: &flat[k].1 }).collect();
        outs.extend(align_batch(&qp, &views, true, -0.03, 0.0, 0.0, width, &mut ws));
    }
    let dt = t0.elapsed();
    let (mut ok, mut bad) = (0, 0);
    for (k, t) in ts.iter().enumerate() {
        let h = &hits[first[&t.name]];
        let o = &outs[k];
        let steps: Vec<(i32, i32, i32)> = (1..=o.nsteps as usize).rev().map(|s| (o.i_steps[s], o.j_steps[s], o.states[s] as i32)).collect();
        if h.i2 == o.i2 && h.j2 == o.j2 && h.nsteps == o.nsteps && h.matched_cols == o.matched_cols && h.steps == steps {
            ok += 1;
        } else {
            bad += 1;
            if bad <= 5 {
                eprintln!("MISMATCH {}: up i2={} j2={} n={} mc={} score={} | simd i2={} j2={} n={} mc={} raw={}",
                    t.name, h.i2, h.j2, h.nsteps, h.matched_cols, h.score, o.i2, o.j2, o.nsteps, o.matched_cols, o.score);
            }
        }
    }
    println!("{dir} width {width}: {ok} identical, {bad} mismatching (of {}) in {:?}", ts.len(), dt);
}
