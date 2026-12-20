//! All-versus-all CPU search: dynamic work queue over (query, target block) tasks, one workspace per thread.

use crate::ffi::{lol_stats, Workspace};
use crate::output::Hit;
use crate::prep::Prepared;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

pub struct Job<'a> {
    pub queries: &'a [Prepared],
    pub targets: &'a [Prepared],
    pub same_db: bool,
    pub multidomain: bool,
    pub want_cigar: bool,
    pub threads: usize,
}

/// Run one alignment with a prepared workspace whose query is already set.
pub fn align_one(ws: &mut Workspace, t: &Prepared, ti: u32, multidomain: bool, want_cigar: bool, buf: &mut [u8]) -> Hit {
    let tc = t.chain();
    let r = ws.align(&tc, multidomain, if want_cigar { Some(buf) } else { None });
    Hit {
        target: ti,
        eval: r.eval,
        score: r.score,
        seqid: r.seqid,
        qstart: r.qstart,
        qend: r.qend,
        tstart: r.tstart,
        tend: r.tend,
        cigar: if want_cigar { buf[..r.cigar_len as usize].to_vec() } else { Vec::new() },
    }
}

/// Returns hits per query (unsorted) and summed engine counters.
pub fn run_cpu(job: &Job, pairs: Option<&[(u32, u32)]>) -> (Vec<Vec<Hit>>, lol_stats) {
    let nq = job.queries.len();
    let nt = job.targets.len();
    let max_len = job.queries.iter().chain(job.targets.iter()).map(|p| p.len).max().unwrap_or(1);
    // tasks: (query, target range)
    let block = (nt / (job.threads * 4).max(1)).clamp(1, 64);
    let mut tasks: Vec<(u32, u32, u32)> = Vec::new();
    if pairs.is_none() {
        for q in 0..nq {
            let mut s = 0;
            while s < nt {
                let e = (s + block).min(nt);
                tasks.push((q as u32, s as u32, e as u32));
                s = e;
            }
        }
    }
    let next = AtomicUsize::new(0);
    let out: Mutex<Vec<Vec<Hit>>> = Mutex::new((0..nq).map(|_| Vec::new()).collect());
    let total = Mutex::new(lol_stats::default());
    let threads = job.threads.max(1);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut ws = Workspace::new(max_len);
                let mut buf = vec![0u8; 2 * max_len + 16];
                let mut cur_q = usize::MAX;
                let mut local: Vec<(usize, Vec<Hit>)> = Vec::new();
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    let (qi, ts, te) = match pairs {
                        None => match tasks.get(k) {
                            Some(&(q, a, b)) => (q as usize, a as usize, b as usize),
                            None => break,
                        },
                        Some(p) => match p.get(k) {
                            Some(&(q, t)) => (q as usize, t as usize, t as usize + 1),
                            None => break,
                        },
                    };
                    let q = &job.queries[qi];
                    let mut hits = Vec::with_capacity(te - ts);
                    for ti in ts..te {
                        if cur_q != qi {
                            ws.set_query(&q.chain(), job.multidomain);
                            cur_q = qi;
                        }
                        hits.push(align_one(&mut ws, &job.targets[ti], ti as u32, job.multidomain, job.want_cigar, &mut buf));
                    }
                    local.push((qi, hits));
                }
                let mut o = out.lock().unwrap();
                for (qi, h) in local {
                    o[qi].extend(h);
                }
                let st = ws.stats();
                let mut t = total.lock().unwrap();
                t.fwbw_cells += st.fwbw_cells;
                t.fwbw_calls += st.fwbw_calls;
                t.mlp_evals += st.mlp_evals;
                t.iters += st.iters;
            });
        }
    });
    (out.into_inner().unwrap(), total.into_inner().unwrap())
}
