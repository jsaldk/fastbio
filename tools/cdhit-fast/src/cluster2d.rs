//! cd-hit-2d / cd-hit-est-2d: compare db2 against db1 (`SequenceDB::ClusterTo`, T=1 path).

use crate::check::{scan_table, Ctx, Query, Stats, PRE};
use crate::cluster::{Limits, SeqState, Sorted};
use crate::check::Worker;
use crate::par::par_map;
use crate::words::{WordList, WordTable};

pub struct Run2d {
    pub st2: Vec<SeqState>,
    pub stats: Stats,
}

/// `s1`: db1 sorted; `s2`: db2 in input order.
pub fn run(ctx: &Ctx, naa: usize, s1: &Sorted, s2: &Sorted, lim: &Limits, workers: &mut [Worker], quiet: bool) -> Run2d {
    let n = s1.seq.len();
    let m2 = s2.seq.len();
    let mut st2 = vec![SeqState::default(); m2];
    let naan = workers[0].enc.naan();
    let mut table = WordTable::new(naan);
    let _ = naa;
    let mut i = 0usize;
    while i < n {
        let mut items: u64 = 0;
        let mut sum: u64 = 0;
        let mut m = i;
        while m < n && sum < lim.max_seqs && items < lim.max_items {
            items += s1.len(m) as u64;
            sum += 1;
            m += 1;
        }
        // build table for db1[i..m)
        let wls1: Vec<WordList> = par_map(workers, m - i, 64, |w, k| {
            let mut wl = WordList::default();
            w.enc.encode(s1.seq[i + k], &mut wl);
            wl
        });
        table.clear();
        for (k, wl) in wls1.iter().enumerate() {
            table.add(k as u32, wl);
        }
        drop(wls1);
        let last_len = s1.len(m - 1);
        // db2 sequences to check, honoring CD-HIT's early break on the length bound
        let mut ids: Vec<usize> = Vec::new();
        for (j, st) in st2.iter().enumerate().take(m2) {
            if st.redundant {
                continue;
            }
            if last_len > ctx.len_upper_bound(s2.len(j)) {
                break;
            }
            ids.push(j);
        }
        let nreps = m - i;
        let st_ro = &st2;
        let res = par_map(workers, ids.len(), 4, |w, k| {
            let j = ids[k];
            let len = s2.len(j);
            let mut lb = len - ctx.diff_cutoff_aa2;
            let tmp = (len as f64 * ctx.diff_cutoff2) as i32;
            if tmp < lb {
                lb = tmp;
            }
            if len < ctx.min_red(last_len) || ctx.min_control > len {
                return None;
            }
            let mut wl = WordList::default();
            w.enc.encode(s2.seq[j], &mut wl);
            let req = ctx.required(len, Some(last_len), wl.skip, lb);
            let q = Query { seq: s2.seq[j], wl: wl.as_slice(), req, ident0: st_ro[j].identity };
            w.begin();
            let r = scan_table(w, ctx, &q, &table, nreps, u32::MAX, |r| (s1.seq[i + r as usize], r, PRE));
            if ctx.est && !ctx.cluster_best {
                let f = r.a;
                let rv = if f.is_some() { r.r_lt } else { r.r_any };
                rv.or(f)
            } else {
                r.a
            }
        });
        for (k, h) in res.into_iter().enumerate() {
            if let Some(h) = h {
                let s = &mut st2[ids[k]];
                s.identity = h.ident;
                s.cid = (i as u32 + h.ord) as i32;
                s.cov = h.cov;
                s.minus = h.minus;
                if !ctx.est || !ctx.cluster_best {
                    s.redundant = true;
                }
            }
        }
        if !quiet {
            let nred = st2.iter().filter(|s| s.redundant).count();
            println!("..........{:>9}  compared  {:>9}  clusters", i, nred);
        }
        i = m;
    }
    if ctx.cluster_best {
        for s in st2.iter_mut() {
            if s.identity > 0.0 {
                s.redundant = true;
            }
        }
    }
    let mut stats = Stats::default();
    for w in workers.iter() {
        stats.add(&w.stats);
    }
    Run2d { st2, stats }
}
