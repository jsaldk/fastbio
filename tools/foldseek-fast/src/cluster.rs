//! Structure clustering: Set-Cover (mode 0), Connected Component (mode 1), and Greedy (mode 2/3),
//! with cascaded multi-step support and Foldseek output writers (_cluster.tsv, _rep_seq.fasta, _all_seqs.fasta, cluDB).

use crate::align::{align_hits, AlignParams};
use crate::fsdb::{DbWriter, StructDb, DBTYPE_CLUSTER_RES};
use crate::prefilter::{run_prefilter, PrefParams};
use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub type Cluster = Vec<u32>; // [rep_idx, member_idx...]

#[derive(Clone, Debug)]
pub struct ClusterParams {
    pub pref: PrefParams,
    pub align: AlignParams,
    pub cluster_mode: u8, // 0=set-cover, 1=connected-component, 2/3=greedy
    pub max_iterations: i32,
    pub cluster_steps: usize,
    pub single_step: bool,
}

fn sort_by_length_desc(lens: &[u32]) -> Vec<u32> {
    let mut order: Vec<u32> = (0..lens.len() as u32).collect();
    order.sort_unstable_by(|&a, &b| lens[b as usize].cmp(&lens[a as usize]).then(a.cmp(&b)));
    order
}

/// Core flat-CSR clustering over dense indices `0..n`.
/// `sets[i]` contains `(neighbor_idx, score_u16)` for vertex `i`.
/// Returns clusters as `[rep_idx, member_idx...]` sorted by rep_idx ascending.
pub fn clust_indices(lens: &[u32], sets: &[Vec<(u32, u16)>], mode: u8, max_iter: i32) -> Vec<Cluster> {
    let n = lens.len();
    if n == 0 {
        return Vec::new();
    }
    let order = sort_by_length_desc(lens);
    let mut pos_of = vec![0u32; n];
    for (s, &l) in order.iter().enumerate() {
        pos_of[l as usize] = s as u32;
    }

    let mut assigned = vec![u32::MAX; n];
    if mode >= 2 {
        for s in 0..n {
            let set = &sets[order[s] as usize];
            if assigned[s] != u32::MAX || set.len() <= 1 {
                continue;
            }
            for &(k, _) in set {
                let e = pos_of[k as usize] as usize;
                if assigned[e] == u32::MAX {
                    assigned[e] = s as u32;
                }
            }
        }
        for (s, a) in assigned.iter_mut().enumerate() {
            if *a == u32::MAX {
                *a = s as u32;
            }
        }
    } else {
        // Build symmetrized CSR adjacency in sorted-length coordinates
        let mut orig_off = Vec::with_capacity(n + 1);
        orig_off.push(0u32);
        let mut total_in = 0usize;
        for s in 0..n {
            let l = sets[order[s] as usize].len().max(1);
            total_in += l;
            orig_off.push(total_in as u32);
        }
        let mut orig_adj = Vec::with_capacity(total_in);
        let mut orig_sc = Vec::with_capacity(total_in);
        for s in 0..n {
            let set = &sets[order[s] as usize];
            if set.is_empty() {
                orig_adj.push(s as u32);
                orig_sc.push(1000u16);
            } else {
                for &(k, sc) in set {
                    orig_adj.push(pos_of[k as usize]);
                    orig_sc.push(sc);
                }
            }
        }

        let mut hi_start = vec![u32::MAX; n];
        let mut hi_sorted: Vec<u32> = Vec::new();
        for e in 0..n {
            let a0 = orig_off[e] as usize;
            let a1 = orig_off[e + 1] as usize;
            if a1 - a0 > 16 {
                hi_start[e] = hi_sorted.len() as u32;
                let s0 = hi_sorted.len();
                hi_sorted.extend_from_slice(&orig_adj[a0..a1]);
                hi_sorted[s0..].sort_unstable();
            }
        }

        let mut extra = vec![0u32; n];
        let mut is_missing = vec![0u8; total_in];
        let mut total_missing = 0usize;
        for s in 0..n {
            let s32 = s as u32;
            let a0 = orig_off[s] as usize;
            let a1 = orig_off[s + 1] as usize;
            for idx in a0..a1 {
                let e = orig_adj[idx] as usize;
                if e == s {
                    continue;
                }
                let e0 = orig_off[e] as usize;
                let e1 = orig_off[e + 1] as usize;
                let deg = e1 - e0;
                let found = if deg <= 16 {
                    orig_adj[e0..e1].contains(&s32)
                } else {
                    let hs = hi_start[e] as usize;
                    hi_sorted[hs..hs + deg].binary_search(&s32).is_ok()
                };
                if !found {
                    is_missing[idx] = 1;
                    extra[e] += 1;
                    total_missing += 1;
                }
            }
        }

        let mut off = Vec::with_capacity(n + 1);
        off.push(0u32);
        let mut cur = 0u32;
        for e in 0..n {
            cur += (orig_off[e + 1] - orig_off[e]) + extra[e];
            off.push(cur);
        }
        let (adj, sc) = if total_missing == 0 {
            (orig_adj, orig_sc)
        } else {
            let mut adj = vec![0u32; cur as usize];
            let mut sc = vec![0u16; cur as usize];
            let mut cursor = vec![0u32; n];
            for e in 0..n {
                let o0 = orig_off[e] as usize;
                let o1 = orig_off[e + 1] as usize;
                let d0 = off[e] as usize;
                let le = o1 - o0;
                adj[d0..d0 + le].copy_from_slice(&orig_adj[o0..o1]);
                sc[d0..d0 + le].copy_from_slice(&orig_sc[o0..o1]);
                cursor[e] = (d0 + le) as u32;
            }
            for s in 0..n {
                let s32 = s as u32;
                let a0 = orig_off[s] as usize;
                let a1 = orig_off[s + 1] as usize;
                for idx in a0..a1 {
                    if is_missing[idx] != 0 {
                        let e = orig_adj[idx] as usize;
                        let p = cursor[e] as usize;
                        cursor[e] = (p + 1) as u32;
                        adj[p] = s32;
                        sc[p] = orig_sc[idx];
                    }
                }
            }
            (adj, sc)
        };

        let mut sizes: Vec<i32> = (0..n).map(|i| (off[i + 1] - off[i]) as i32).collect();
        let max_size = sizes.iter().copied().max().unwrap_or(0) as usize;
        let mut abund = vec![0u32; max_size + 1];
        for &sz in &sizes {
            abund[sz as usize] += 1;
        }
        let mut borders = vec![0u32; max_size + 1];
        for i in 1..=max_size {
            borders[i] = borders[i - 1] + abund[i - 1];
        }
        let mut sorted_sizes = vec![0u32; n + 1];
        let mut id2pos = vec![0u32; n + 1];
        abund.fill(0);
        for i in 0..n {
            let sz = sizes[i] as usize;
            let p = borders[sz] + abund[sz];
            sorted_sizes[p as usize] = i as u32;
            id2pos[i] = p;
            abund[sz] += 1;
        }

        if mode == 0 {
            let mut best = vec![i16::MIN; n];
            for cl in (0..n).rev() {
                let rep = sorted_sizes[cl];
                if rep == u32::MAX {
                    continue;
                }
                let rep = rep as usize;
                sizes[rep] = 0;
                sorted_sizes[id2pos[rep] as usize] = u32::MAX;
                id2pos[rep] = u32::MAX;
                assigned[rep] = rep as u32;
                let r0 = off[rep] as usize;
                let r1 = off[rep + 1] as usize;
                if r1 - r0 == 1 && adj[r0] as usize == rep {
                    sizes[rep] = -1;
                    continue;
                }
                for ei in r0..r1 {
                    let e = adj[ei] as usize;
                    let sid = sc[ei] as i16;
                    if sid > best[e] {
                        assigned[e] = rep as u32;
                        best[e] = sid;
                    }
                    if e == rep || sizes[e] < 1 {
                        continue;
                    }
                    sizes[e] = 0;
                    sorted_sizes[id2pos[e] as usize] = u32::MAX;
                    id2pos[e] = u32::MAX;
                }
                for ei in r0..r1 {
                    let e = adj[ei] as usize;
                    if e == rep {
                        sizes[e] = -1;
                        continue;
                    }
                    if sizes[e] < 0 {
                        continue;
                    }
                    sizes[e] = -1;
                    let e0 = off[e] as usize;
                    let e1 = off[e + 1] as usize;
                    for &d_u32 in &adj[e0..e1] {
                        let d = d_u32 as usize;
                        let sd = sizes[d];
                        if sd > 0 {
                            let old = id2pos[d];
                            let newp = borders[sd as usize];
                            let swap = sorted_sizes[newp as usize];
                            if swap != u32::MAX {
                                id2pos[swap as usize] = old;
                            }
                            sorted_sizes[old as usize] = swap;
                            sorted_sizes[newp as usize] = d as u32;
                            id2pos[d] = newp;
                            borders[sd as usize] += 1;
                            sizes[d] = sd - 1;
                        }
                    }
                }
            }
        } else {
            let mut q = VecDeque::new();
            for cl in (0..n).rev() {
                let rep = sorted_sizes[cl] as usize;
                if assigned[rep] != u32::MAX {
                    continue;
                }
                assigned[rep] = rep as u32;
                q.push_back((rep, 0i32));
                while let Some((cur, it)) = q.pop_front() {
                    assigned[cur] = rep as u32;
                    let c0 = off[cur] as usize;
                    let c1 = off[cur + 1] as usize;
                    for &e_u32 in &adj[c0..c1] {
                        let e = e_u32 as usize;
                        if assigned[e] == u32::MAX && it < max_iter {
                            q.push_back((e, it + 1));
                        }
                        assigned[e] = rep as u32;
                    }
                }
            }
        }
    }

    let mut rep_local = vec![0u32; n];
    let mut cl_cnt = vec![0u32; n];
    let mut n_clusters = 0usize;
    for s in 0..n {
        let a = assigned[s];
        let rl = order[a as usize];
        let ml = order[s];
        rep_local[ml as usize] = rl;
        if cl_cnt[rl as usize] == 0 {
            n_clusters += 1;
        }
        cl_cnt[rl as usize] += 1;
    }
    let mut cl_idx = vec![u32::MAX; n];
    let mut out: Vec<Cluster> = Vec::with_capacity(n_clusters);
    for l in 0..n {
        if cl_cnt[l] > 0 {
            cl_idx[l] = out.len() as u32;
            let mut v = Vec::with_capacity(cl_cnt[l] as usize);
            v.push(l as u32);
            out.push(v);
        }
    }
    for (ml, &rl_u) in rep_local.iter().enumerate() {
        let rl = rl_u as usize;
        if ml != rl {
            out[cl_idx[rl] as usize].push(ml as u32);
        }
    }
    out
}

/// Run single-step or cascaded clustering on a `StructDb`.
pub fn run_clustering(db: &StructDb, cp: &ClusterParams) -> Result<Vec<Cluster>, String> {
    let n = db.n();
    if n == 0 {
        return Ok(Vec::new());
    }
    let steps = if cp.single_step || cp.cluster_steps <= 1 || n <= 256 {
        1
    } else {
        cp.cluster_steps.min(3)
    };

    let target_s = cp.pref.sensitivity;
    let sens_schedule: Vec<f32> = if steps == 1 {
        vec![target_s]
    } else {
        (0..steps)
            .map(|i| {
                let frac = i as f32 / (steps - 1) as f32;
                1.0 + frac * (target_s - 1.0).max(0.0)
            })
            .collect()
    };

    // Map each original entry to its current representative (starts as identity)
    let mut active_reps: Vec<usize> = (0..n).collect();
    let mut members_of: Vec<Vec<u32>> = (0..n).map(|i| vec![i as u32]).collect();

    for (step_idx, &sens) in sens_schedule.iter().enumerate() {
        let ts0 = std::time::Instant::now();
        let sub_db_storage;
        let cur_db: &StructDb = if step_idx == 0 {
            db
        } else {
            sub_db_storage = db.subset(&active_reps);
            &sub_db_storage
        };
        let mut pref_p = cp.pref.clone();
        pref_p.sensitivity = sens;
        pref_p.same_db = true;
        let pref = run_prefilter(cur_db, cur_db, &pref_p)?;
        let ts_pref = ts0.elapsed();
        let mut aln_p = cp.align.clone();
        aln_p.same_db = true;
        aln_p.need_cigar = false;
        aln_p.sort_by_structure_bits = false;
        let alns = align_hits(cur_db, cur_db, &pref, &aln_p)?;
        let ts_aln = ts0.elapsed();

        let sets: Vec<Vec<(u32, u16)>> = alns
            .iter()
            .enumerate()
            .map(|(qi, hits)| {
                let mut v = Vec::with_capacity(hits.len() + 1);
                let mut has_self = false;
                for h in hits {
                    if h.t_idx as usize == qi {
                        has_self = true;
                    }
                    let sc = (h.fident.clamp(0.0, 1.0) * 1000.0) as u16;
                    v.push((h.t_idx, sc));
                }
                if !has_self {
                    v.insert(0, (qi as u32, 1000));
                }
                v
            })
            .collect();

        let clus = clust_indices(&cur_db.len, &sets, cp.cluster_mode, cp.max_iterations);
        if crate::util::prof_enabled() {
            let npref: usize = pref.iter().map(|v| v.len()).sum();
            let naln: usize = alns.iter().map(|v| v.len()).sum();
            eprintln!(
                "[PROF]   clu_step {} n={} sens={:.2} pref={:.3}s({}) aln={:.3}s({}) graph={:.3}s -> {} clus",
                step_idx,
                cur_db.n(),
                sens,
                ts_pref.as_secs_f64(),
                npref,
                (ts_aln - ts_pref).as_secs_f64(),
                naln,
                (ts0.elapsed() - ts_aln).as_secs_f64(),
                clus.len()
            );
        }
        if clus.len() == active_reps.len() && step_idx + 1 < steps {
            continue;
        }
        let mut next_reps = Vec::with_capacity(clus.len());
        let mut next_members: Vec<Vec<u32>> = vec![Vec::new(); n];
        for cl in clus {
            let rep_orig = active_reps[cl[0] as usize];
            next_reps.push(rep_orig);
            let mut merged = Vec::new();
            for &local_m in &cl {
                let orig_m = active_reps[local_m as usize];
                merged.extend_from_slice(&members_of[orig_m]);
            }
            next_members[rep_orig] = merged;
        }
        active_reps = next_reps;
        members_of = next_members;
    }

    let mut final_clusters = Vec::with_capacity(active_reps.len());
    for rep in active_reps {
        let mut mems = std::mem::take(&mut members_of[rep]);
        // Keep representative first, remaining members sorted deterministically
        let mut rest: Vec<u32> = mems.drain(..).filter(|&m| m as usize != rep).collect();
        rest.sort_unstable();
        let mut cl = Vec::with_capacity(rest.len() + 1);
        cl.push(rep as u32);
        cl.extend_from_slice(&rest);
        final_clusters.push(cl);
    }
    final_clusters.sort_by_key(|c| c[0]);
    Ok(final_clusters)
}

/// Write Foldseek `easy-cluster` outputs: `<prefix>_cluster.tsv`, `<prefix>_rep_seq.fasta`, `<prefix>_all_seqs.fasta`.
pub fn write_easy_cluster_outputs(prefix: &str, db: &StructDb, clusters: &[Cluster]) -> Result<(), String> {
    if let Some(parent) = Path::new(prefix).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    let tsv_path = format!("{prefix}_cluster.tsv");
    let rep_path = format!("{prefix}_rep_seq.fasta");
    let all_path = format!("{prefix}_all_seqs.fasta");

    let mut w_tsv = BufWriter::with_capacity(1 << 20, File::create(&tsv_path).map_err(|e| format!("{tsv_path}: {e}"))?);
    let mut w_rep = BufWriter::with_capacity(1 << 20, File::create(&rep_path).map_err(|e| format!("{rep_path}: {e}"))?);
    let mut w_all = BufWriter::with_capacity(1 << 20, File::create(&all_path).map_err(|e| format!("{all_path}: {e}"))?);

    for cl in clusters {
        let rep = cl[0] as usize;
        let rep_name = &db.names[rep];
        // _rep_seq.fasta
        writeln!(w_rep, ">{}", db.headers[rep]).map_err(|e| format!("{rep_path}: {e}"))?;
        w_rep.write_all(db.aa_ascii(rep)).map_err(|e| format!("{rep_path}: {e}"))?;
        w_rep.write_all(b"\n").map_err(|e| format!("{rep_path}: {e}"))?;

        // _all_seqs.fasta (MMseqs2/Foldseek cluster FASTA: extra `>rep_name` marker line before cluster members)
        writeln!(w_all, ">{rep_name}").map_err(|e| format!("{all_path}: {e}"))?;
        for &m_u32 in cl {
            let m = m_u32 as usize;
            writeln!(w_tsv, "{rep_name}\t{}", db.names[m]).map_err(|e| format!("{tsv_path}: {e}"))?;
            writeln!(w_all, ">{}", db.headers[m]).map_err(|e| format!("{all_path}: {e}"))?;
            w_all.write_all(db.aa_ascii(m)).map_err(|e| format!("{all_path}: {e}"))?;
            w_all.write_all(b"\n").map_err(|e| format!("{all_path}: {e}"))?;
        }
    }
    w_tsv.flush().map_err(|e| format!("{tsv_path}: {e}"))?;
    w_rep.flush().map_err(|e| format!("{rep_path}: {e}"))?;
    w_all.flush().map_err(|e| format!("{all_path}: {e}"))?;
    Ok(())
}

/// Write native Foldseek cluster DB (`<cluDB>`, `<cluDB>.index`, `<cluDB>.dbtype` = 6).
pub fn write_cluster_db(path: &str, db: &StructDb, clusters: &[Cluster]) -> Result<(), String> {
    let mut w = DbWriter::create(path, DBTYPE_CLUSTER_RES)?;
    let mut buf = String::new();
    use std::fmt::Write as _;
    for cl in clusters {
        buf.clear();
        let rep_key = db.keys[cl[0] as usize];
        for &m in cl {
            let _ = writeln!(buf, "{}", db.keys[m as usize]);
        }
        w.write(rep_key, buf.as_bytes())?;
    }
    w.close()
}
