//! Developer check: run the CUDA first-pass Viterbi on prepared HMM dumps from the
//! parity harness and compare end cells and backtraces with upstream's `vit.dump`.
//! usage: gpu_vit_check <harness_case_dir>
use hhsuite_fast::gpu;
use hhsuite_fast::hmm::dump::{read_hit_dumps, read_hmm_dumps};
use std::collections::HashMap;

fn main() {
    let dir = std::env::args().nth(1).expect("case dir");
    let q = read_hmm_dumps(&format!("{dir}/q_prep.dump")).remove(0).to_hmm();
    let ts: Vec<_> = read_hmm_dumps(&format!("{dir}/t_prep.dump")).into_iter().map(|d| d.to_hmm()).collect();
    let hits = read_hit_dumps(&format!("{dir}/vit.dump"));
    let mut first: HashMap<String, usize> = HashMap::new();
    for (k, h) in hits.iter().enumerate() {
        first.entry(h.name.clone()).or_insert(k);
    }
    let simd_tr = |tr: &[f32; 7]| -> [f32; 7] {
        let m = [tr[4], tr[1], tr[0], tr[2], tr[5], tr[6], tr[3]];
        m
    };
    let mut q_p = Vec::new();
    let mut q_tr = Vec::new();
    for i in 0..=q.l {
        q_p.extend_from_slice(&q.p[i]);
        q_tr.extend_from_slice(&simd_tr(&q.tr[i]));
    }
    let (mut t_p, mut t_tr, mut off, mut len, mut poff) = (vec![], vec![], vec![], vec![], vec![]);
    let (mut rows, mut ptot) = (0i64, 0i64);
    for t in &ts {
        off.push(rows);
        len.push(t.l as i32);
        poff.push(ptot);
        for i in 0..=t.l {
            t_p.extend_from_slice(&t.p[i]);
            t_tr.extend_from_slice(&simd_tr(&t.tr[i]));
        }
        rows += t.l as i64 + 1;
        ptot += (q.l + t.l + 2) as i64;
    }
    let n = ts.len();
    let (mut score, mut i2, mut j2, mut ns, mut mc) = (vec![0f32; n], vec![0; n], vec![0; n], vec![0; n], vec![0; n]);
    let (mut pi, mut pj, mut ps) = (vec![0; ptot as usize], vec![0; ptot as usize], vec![0u8; ptot as usize]);
    let cuda = gpu::select("cuda").unwrap().unwrap();
    eprintln!("device {} via {}", cuda.device, cuda.library);
    let b = gpu::ViterbiBatch {
        lq: q.l as i32,
        ntemplates: n as i32,
        local: 1,
        shift: -0.03,
        penalty_gap_query: 0.0,
        penalty_gap_template: 0.0,
        q_p: q_p.as_ptr(),
        q_tr: q_tr.as_ptr(),
        t_p: t_p.as_ptr(),
        t_tr: t_tr.as_ptr(),
        t_row_off: off.as_ptr(),
        t_len: len.as_ptr(),
        path_off: poff.as_ptr(),
        path_total: ptot,
        t_rows_total: rows,
        score: score.as_mut_ptr(),
        i2: i2.as_mut_ptr(),
        j2: j2.as_mut_ptr(),
        nsteps: ns.as_mut_ptr(),
        matched_cols: mc.as_mut_ptr(),
        path_i: pi.as_mut_ptr(),
        path_j: pj.as_mut_ptr(),
        path_state: ps.as_mut_ptr(),
    };
    let t0 = std::time::Instant::now();
    cuda.viterbi(&b).unwrap();
    eprintln!("gpu viterbi {} templates in {:?}", n, t0.elapsed());
    let (mut ok, mut bad) = (0, 0);
    for (k, t) in ts.iter().enumerate() {
        let h = &hits[first[&t.name]];
        let o = poff[k] as usize;
        let mut steps = Vec::new();
        for s in (1..=ns[k] as usize).rev() {
            steps.push((pi[o + s], pj[o + s], ps[o + s] as i32));
        }
        let same = h.i2 == i2[k] && h.j2 == j2[k] && h.nsteps == ns[k] && h.matched_cols == mc[k] && h.steps == steps;
        if same {
            ok += 1;
        } else {
            bad += 1;
            if bad <= 5 {
                eprintln!("MISMATCH {}: up i2={} j2={} n={} mc={} score={} | gpu i2={} j2={} n={} mc={} raw={}",
                    t.name, h.i2, h.j2, h.nsteps, h.matched_cols, h.score, i2[k], j2[k], ns[k], mc[k], score[k]);
            }
        }
    }
    println!("{dir}: {ok} identical, {bad} mismatching end-cell/backtrace (of {n}); peak VRAM {} MB", cuda.peak_bytes() >> 20);
}
