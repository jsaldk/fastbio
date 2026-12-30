//! Neighbor joining with the visible-set / top-hits heuristics.
//! (FastTree.c 2545-3142 InitNJ..FastNJSearch, 4571-4609 SetBestHit, 7502-8711 SetDistCriterion..HitToBestHit)
//! OWNER: agent D
use crate::io::progress_report;
use crate::opts::counters::{self, N_CLOSE2_USED, N_CLOSE_USED, N_HILL_BETTER, N_REFRESH_TOP_HITS,
                            N_VISIBLE_UPDATE, OUTPROFILE_OPS, PROFILE_OPS};
use crate::opts::opts;
use crate::profile::{average_profile, join_constraint_penalty, join_constraint_penalty_piece, out_profile,
                     profile_dist, seq_dist_profiles, seq_to_profile, update_out_profile};
use crate::types::*;
use std::cmp::Ordering;
use std::io::Write;

/// C `%.<p>f` formatting (Rust matches glibc for finite values; nan/inf spelled as glibc).
fn cf(x: f64, p: usize) -> String {
    if x.is_nan() {
        if x.is_sign_negative() { "-nan".to_string() } else { "nan".to_string() }
    } else if x.is_infinite() {
        if x < 0.0 { "-inf".to_string() } else { "inf".to_string() }
    } else {
        format!("{:.*}", p, x)
    }
}

/// glibc 2.39 qsort == top-down stable mergesort (msort_with_tmp); replicated exactly so that
/// even inconsistent comparators (NaN criteria) give the same order as upstream.
fn c_qsort<T: Copy>(v: &mut [T], cmp: &dyn Fn(&T, &T) -> Ordering) {
    if v.len() <= 1 {
        return;
    }
    let mut tmp: Vec<T> = Vec::with_capacity(v.len());
    msort_with_tmp(v, &mut tmp, cmp);
}

fn msort_with_tmp<T: Copy>(b: &mut [T], tmp: &mut Vec<T>, cmp: &dyn Fn(&T, &T) -> Ordering) {
    let n = b.len();
    if n <= 1 {
        return;
    }
    let n1 = n / 2;
    msort_with_tmp(&mut b[..n1], tmp, cmp);
    msort_with_tmp(&mut b[n1..], tmp, cmp);
    tmp.clear();
    let (mut i1, mut i2) = (0usize, n1);
    while i1 < n1 && i2 < n {
        if cmp(&b[i1], &b[i2]) != Ordering::Greater {
            tmp.push(b[i1]);
            i1 += 1;
        } else {
            tmp.push(b[i2]);
            i2 += 1;
        }
    }
    while i1 < n1 {
        tmp.push(b[i1]);
        i1 += 1;
    }
    // remaining b[i2..] is already in place
    let k = tmp.len();
    b[..k].copy_from_slice(&tmp[..k]);
}

pub fn init_nj(seqs: &[&[u8]], n_seq: i32, n_pos: i32, constraint_seqs: Vec<Option<Vec<u8>>>, n_constraints: i32,
               dmat: Option<DistanceMatrix>, transmat: Option<Box<TransMat>>) -> Nj {
    let o = opts();
    let maxnodes = 2 * n_seq;
    let mut nj = Nj {
        root: -1, /* set at end of FastNJ() */
        maxnode: n_seq,
        n_seq,
        n_pos,
        maxnodes,
        distance_matrix: dmat,
        transmat,
        n_constraints,
        constraint_seqs,
        profiles: vec![None; maxnodes as usize],
        ..Default::default()
    };

    let mut counts = [0u64; 256];
    for i_node in 0..n_seq {
        let p = {
            let cseq: Option<&[u8]> = if nj.constraint_seqs.is_empty() {
                None
            } else {
                nj.constraint_seqs[i_node as usize].as_deref()
            };
            seq_to_profile(&nj, seqs[i_node as usize], n_pos, cseq, n_constraints, i_node, &mut counts)
        };
        nj.profiles[i_node as usize] = Some(p);
    }
    let mut tot_count: u64 = 0;
    for i in 0..256 {
        tot_count += counts[i];
    }

    /* warnings about unknown characters */
    for i in 0..256usize {
        if counts[i] == 0 || i == b'.' as usize || i == b'-' as usize {
            continue;
        }
        let mut b_matched = false;
        for &c in o.codes_string.iter() {
            if c as usize == i || c.to_ascii_lowercase() as usize == i {
                b_matched = true;
                break;
            }
        }
        if !b_matched {
            let mut msg: Vec<u8> = b"Ignored unknown character ".to_vec();
            msg.push(i as u8);
            msg.extend_from_slice(format!(" (seen {} times)\n", counts[i]).as_bytes());
            let _ = std::io::stderr().write_all(&msg);
        }
    }

    /* warnings about the counts */
    let c = |ch: u8| counts[ch as usize];
    let n_acgtun: u64 = c(b'A') + c(b'C') + c(b'G') + c(b'T') + c(b'U') + c(b'N')
        + c(b'a') + c(b'c') + c(b'g') + c(b't') + c(b'u') + c(b'n');
    let f_acgtun = n_acgtun as f64 / (tot_count.wrapping_sub(c(b'-')).wrapping_sub(c(b'.'))) as f64;
    if o.n_codes == 4 && f_acgtun < 0.9 {
        eprint!("WARNING! ONLY {}% NUCLEOTIDE CHARACTERS -- IS THIS REALLY A NUCLEOTIDE ALIGNMENT?\n",
                cf(100.0 * f_acgtun, 1));
    } else if o.n_codes == 20 && f_acgtun >= 0.9 {
        eprint!("WARNING! {}% NUCLEOTIDE CHARACTERS -- IS THIS REALLY A PROTEIN ALIGNMENT?\n",
                cf(100.0 * f_acgtun, 1));
    }

    if o.verbose > 10 {
        eprint!("Made sequence profiles\n");
    }
    /* profiles[nSeq..maxnodes] are already None (not yet exists) */

    let outprofile = {
        let profs: Vec<&Profile> = (0..nj.n_seq).map(|i| nj.prof(i)).collect();
        out_profile(&profs, nj.n_pos, nj.n_constraints, nj.distance_matrix.as_ref())
    };
    nj.outprofile = Some(outprofile);
    if o.verbose > 10 {
        eprint!("Made out-profile\n");
    }

    nj.totdiam = 0.0;
    let mn = maxnodes as usize;
    nj.diameter = vec![0.0; mn];
    nj.var_diameter = vec![0.0; mn];
    nj.selfdist = vec![0.0; mn];
    nj.selfweight = vec![0.0; mn]; /* C leaves [nSeq..] uninitialized */
    for i_node in 0..nj.n_seq {
        nj.selfweight[i_node as usize] = (nj.n_pos - n_gaps(&nj, i_node)) as f64;
    }

    nj.out_distances = vec![0.0; mn]; /* C: uninitialized */
    nj.n_out_dist_active = vec![nj.n_seq * 10; mn]; /* unreasonably high value */
    nj.parent = Vec::new(); /* so SetOutDistance ignores it */
    for i_node in 0..nj.n_seq {
        let n_seq_active = nj.n_seq;
        set_out_distance(&mut nj, i_node, n_seq_active);
    }

    if o.verbose > 2 {
        let mut i_node = 0;
        while i_node < 4 && i_node < nj.n_seq {
            eprint!("Node {} outdist {}\n", i_node, cf(nj.out_distances[i_node as usize], 6));
            i_node += 1;
        }
    }

    nj.parent = vec![-1; mn];
    nj.branchlength = vec![0.0; mn]; /* distance to parent */
    nj.support = vec![-1.0; mn];
    nj.child = vec![Children::default(); mn];

    nj.rates = Rates::default();
    alloc_rate_categories(&mut nj.rates, 1, nj.n_pos);
    nj
}

/// Allocate or reallocate the rate categories, and set every position
/// to category 0 and every category's rate to 1.0. If nRateCategories=0, just deallocate.
pub fn alloc_rate_categories(rates: &mut Rates, n_rate_categories: i32, n_pos: i32) {
    assert!(n_rate_categories >= 0);
    rates.rates = Vec::new();
    rates.ratecat = Vec::new();
    rates.n_rate_categories = n_rate_categories;
    rates.gen = next_profile_id();
    if rates.n_rate_categories > 0 {
        rates.rates = vec![1.0; n_rate_categories as usize];
        rates.ratecat = vec![0; n_pos as usize];
    }
}

pub fn fast_nj(nj: &mut Nj) {
    let o = opts();
    assert!(nj.n_seq >= 1);
    if nj.n_seq < 3 {
        nj.root = nj.maxnode;
        nj.maxnode += 1;
        let root = nj.root as usize;
        nj.child[root].n_child = nj.n_seq;
        for i_node in 0..nj.n_seq {
            nj.parent[i_node as usize] = nj.root;
            nj.child[root].child[i_node as usize] = i_node;
        }
        if nj.n_seq == 1 {
            nj.branchlength[0] = 0.0;
        } else {
            assert!(nj.n_seq == 2);
            let mut hit = BestHit::default();
            seq_dist_profiles(nj.prof(0), nj.prof(1), nj.n_pos, nj.distance_matrix.as_ref(), &mut hit);
            nj.branchlength[0] = hit.dist / 2.0;
            nj.branchlength[1] = hit.dist / 2.0;
        }
        return;
    }

    /* else 3 or more sequences */

    /* The visible set stores the best hit of each node (unless using top hits, in which case
    it is handled by the top hits routines) */
    let mut visible: Vec<BestHit> = Vec::new(); /* Not used if doing top hits */
    let mut besthit_new: Vec<BestHit> = Vec::new(); /* All hits of new node -- not used if doing top-hits */
    let mut have_visible = false;

    /* The top-hits lists, with the key parameter m = length of each top-hit list */
    let mut tophits: Option<TopHits> = None;
    let mut m: i32 = 0; /* maximum length of a top-hits list */
    if o.tophits_mult > 0.0 {
        m = (0.5 + o.tophits_mult * (nj.n_seq as f64).sqrt()) as i32;
        if m < 4 || 2 * m >= nj.n_seq {
            m = 0;
            if o.verbose > 1 {
                eprint!("Too few leaves, turning off top-hits\n");
            }
        } else if o.verbose > 2 {
            eprint!("Top-hit-list size = {} of {}\n", m, nj.n_seq);
        }
    }
    assert!(!(o.slow && m > 0));

    /* Initialize top-hits or visible set */
    if m > 0 {
        let mut th = init_top_hits(nj, m);
        set_all_leaf_top_hits(nj, &mut th);
        reset_top_visible(nj, nj.n_seq, &mut th);
        tophits = Some(th);
    } else if !o.slow {
        have_visible = true;
        visible = vec![BestHit::default(); nj.maxnodes as usize];
        besthit_new = vec![BestHit::default(); nj.maxnodes as usize];
        for i_node in 0..nj.n_seq {
            set_best_hit(i_node, nj, nj.n_seq, &mut visible[i_node as usize], None);
        }
    }

    /* Iterate over joins */
    let mut n_active_out_profile_reset = nj.n_seq;
    let mut n_active = nj.n_seq;
    while n_active > 3 {
        let n_joins_done = nj.n_seq - n_active;
        if n_joins_done > 0 && (n_joins_done % 100) == 0 {
            progress_report("Joined %6d of %6d", n_joins_done as i64, (nj.n_seq - 3) as i64, 0, 0);
        }

        let mut join = BestHit::default(); /* the join to do */
        if o.slow {
            exhaustive_nj_search(nj, n_active, &mut join);
        } else if m > 0 {
            top_hit_nj_search(nj, n_active, tophits.as_mut().unwrap(), &mut join);
        } else {
            fast_nj_search(nj, n_active, &mut visible, &mut join);
        }

        if o.verbose > 2 {
            let penalty = o.constraint_weight * join_constraint_penalty(nj, join.i, join.j) as f64;
            if penalty > 0.001 {
                eprint!("Constraint violation during neighbor-joining {} {} into {} penalty {}\n",
                        join.i, join.j, nj.maxnode, cf(penalty, 3));
                for i_c in 0..nj.n_constraints {
                    let local = join_constraint_penalty_piece(nj, join.i, join.j, i_c);
                    if local > 0 {
                        let pi = nj.prof(join.i);
                        let pj = nj.prof(join.j);
                        let out = nj.outprofile.as_deref().unwrap();
                        let c = i_c as usize;
                        eprint!("Constraint {} piece {} {}/{} {}/{} {}/{}\n", i_c, local,
                                pi.n_on[c], pi.n_off[c], pj.n_on[c], pj.n_off[c],
                                out.n_on[c] - pi.n_on[c] - pj.n_on[c],
                                out.n_off[c] - pi.n_off[c] - pj.n_off[c]);
                    }
                }
            }
        }

        /* because of the stale out-distance heuristic, make sure that these are up-to-date */
        set_out_distance(nj, join.i, n_active);
        set_out_distance(nj, join.j, n_active);
        /* Make sure weight is set and criterion is up to date */
        set_dist_criterion(nj, n_active, &mut join);
        assert!(nj.n_out_dist_active[join.i as usize] == n_active);
        assert!(nj.n_out_dist_active[join.j as usize] == n_active);

        let newnode = nj.maxnode;
        nj.maxnode += 1;
        let (ji, jj, nn) = (join.i as usize, join.j as usize, newnode as usize);
        nj.parent[ji] = newnode;
        nj.parent[jj] = newnode;
        nj.child[nn].n_child = 2;
        nj.child[nn].child[0] = if join.i < join.j { join.i } else { join.j };
        nj.child[nn].child[1] = if join.i > join.j { join.i } else { join.j };

        let raw_ij = join.dist + nj.diameter[ji] + nj.diameter[jj];
        let dist_ij = join.dist;

        let delta_dist = (nj.out_distances[ji] - nj.out_distances[jj]) / ((n_active - 2) as f64);
        nj.branchlength[ji] = (dist_ij + delta_dist) / 2.0;
        nj.branchlength[jj] = (dist_ij - delta_dist) / 2.0;

        let mut bionj_weight = 0.5; /* IJ = bionjWeight*I + (1-bionjWeight)*J */
        let var_ij = raw_ij - nj.var_diameter[ji] - nj.var_diameter[jj];

        if o.bionj && join.weight > 0.01 && var_ij > 0.001 {
            /* Set bionjWeight according to the BIONJ formula (Gascuel 1997 eq. 9), with the
            variance matrix approximated by Vij = ProfileVar(i,j) - varDiameter(i) - varDiameter(j)
            and sum(k!=i,j) ProfileVar(i,k) ~= (N-2) * top(i, Out-i-j) / weight(i, Out-i-j)
            (see FastTree.c for the full derivation) */
            let mut out_i = BestHit::default();
            let mut out_j = BestHit::default();
            {
                let outp = nj.outprofile.as_deref().unwrap();
                profile_dist(nj.prof(join.i), outp, nj.n_pos, nj.distance_matrix.as_ref(), &mut out_i);
                profile_dist(nj.prof(join.j), outp, nj.n_pos, nj.distance_matrix.as_ref(), &mut out_j);
            }
            counters::add(&OUTPROFILE_OPS, 2);

            let na = n_active as f64;
            let var_i_weight = na * out_i.weight - nj.selfweight[ji] - join.weight;
            let var_j_weight = na * out_j.weight - nj.selfweight[jj] - join.weight;

            let var_i_top = out_i.dist * out_i.weight * na
                - nj.selfdist[ji] * nj.selfweight[ji] - raw_ij * join.weight;
            let var_j_top = out_j.dist * out_j.weight * na
                - nj.selfdist[jj] * nj.selfweight[jj] - raw_ij * join.weight;

            let delta_profile_var_out =
                ((n_active - 2) as f64) * (var_j_top / var_j_weight - var_i_top / var_i_weight);
            let delta_var_diam = ((n_active - 2) as f64) * (nj.var_diameter[ji] - nj.var_diameter[jj]);
            if var_j_weight > 0.01 && var_i_weight > 0.01 {
                bionj_weight = 0.5
                    + (delta_profile_var_out + delta_var_diam) / ((2 * (n_active - 2)) as f64 * var_ij);
            }
            if bionj_weight < 0.0 {
                bionj_weight = 0.0;
            }
            if bionj_weight > 1.0 {
                bionj_weight = 1.0;
            }
            if o.verbose > 2 {
                eprint!("dVarO {} dVarDiam {} varIJ {} from dist {} weight {} (pos {}) bionjWeight {} {}\n",
                        cf(delta_profile_var_out, 6), cf(delta_var_diam, 6), cf(var_ij, 6),
                        cf(join.dist, 6), cf(join.weight, 6), nj.n_pos,
                        cf(bionj_weight, 6), cf(1.0 - bionj_weight, 6));
            }
            if o.verbose > 3 && (newnode % 5) == 0 {
                /* Compare weight estimated from outprofiles from weight made by summing over other nodes */
                let mut delta_profile_var_tot = 0.0;
                for i_node in 0..newnode {
                    if nj.parent[i_node as usize] < 0 {
                        /* excludes join.i, join.j */
                        let mut di = BestHit::default();
                        let mut dj = BestHit::default();
                        profile_dist(nj.prof(join.i), nj.prof(i_node), nj.n_pos, nj.distance_matrix.as_ref(), &mut di);
                        profile_dist(nj.prof(join.j), nj.prof(i_node), nj.n_pos, nj.distance_matrix.as_ref(), &mut dj);
                        delta_profile_var_tot += dj.dist - di.dist;
                    }
                }
                let mut lambda_tot = 0.5
                    + (delta_profile_var_tot + delta_var_diam) / ((2 * (n_active - 2)) as f64 * var_ij);
                if lambda_tot < 0.0 {
                    lambda_tot = 0.0;
                }
                if lambda_tot > 1.0 {
                    lambda_tot = 1.0;
                }
                if (bionj_weight - lambda_tot).abs() > 0.01 || o.verbose > 4 {
                    eprint!("deltaProfileVar actual {} estimated {} lambda actual {} estimated {}\n",
                            cf(delta_profile_var_tot, 6), cf(delta_profile_var_out, 6),
                            cf(lambda_tot, 3), cf(bionj_weight, 3));
                }
            }
        }
        if o.verbose > 2 {
            let lo = if join.i < join.j { join.i } else { join.j };
            let hi = if join.i < join.j { join.j } else { join.i };
            eprint!("Join\t{}\t{}\t{}\tlambda\t{}\tselfw\t{}\t{}\tnew\t{}\n",
                    lo, hi, cf(join.criterion, 6), cf(bionj_weight, 6),
                    cf(nj.selfweight[lo as usize], 3), cf(nj.selfweight[hi as usize], 3), newnode);
        }

        nj.diameter[nn] = bionj_weight * (nj.branchlength[ji] + nj.diameter[ji])
            + (1.0 - bionj_weight) * (nj.branchlength[jj] + nj.diameter[jj]);
        nj.var_diameter[nn] = bionj_weight * nj.var_diameter[ji]
            + (1.0 - bionj_weight) * nj.var_diameter[jj]
            + bionj_weight * (1.0 - bionj_weight) * var_ij;

        let p_i = nj.profiles[ji].clone().unwrap();
        let p_j = nj.profiles[jj].clone().unwrap();
        nj.profiles[nn] = Some(average_profile(&p_i, &p_j, nj.n_pos, nj.n_constraints,
                                               nj.distance_matrix.as_ref(),
                                               if o.bionj { bionj_weight } else { /*noweight*/ -1.0 }));

        /* Update out-distances and total diameters */
        let changed_active_out_profile = n_active_out_profile_reset - (n_active - 1);
        if changed_active_out_profile >= o.n_reset_out_profile
            && changed_active_out_profile as f64 >= o.f_reset_out_profile * n_active_out_profile_reset as f64
        {
            /* Recompute the outprofile from scratch to avoid roundoff error */
            let mut active_nodes: Vec<i32> = Vec::with_capacity((n_active - 1) as usize);
            nj.totdiam = 0.0;
            for i_node in 0..nj.maxnode {
                if nj.parent[i_node as usize] < 0 {
                    assert!((active_nodes.len() as i32) < n_active - 1);
                    active_nodes.push(i_node);
                    nj.totdiam += nj.diameter[i_node as usize];
                }
            }
            let n_saved = active_nodes.len() as i32;
            assert!(n_saved == n_active - 1);
            nj.outprofile = None;
            if o.verbose > 2 {
                eprint!("Recomputing outprofile {} {}\n", n_active_out_profile_reset, n_active - 1);
            }
            let newout = {
                let active_profiles: Vec<&Profile> = active_nodes.iter().map(|&i| nj.prof(i)).collect();
                out_profile(&active_profiles, nj.n_pos, nj.n_constraints, nj.distance_matrix.as_ref())
            };
            nj.outprofile = Some(newout);
            n_active_out_profile_reset = n_active - 1;
        } else {
            let p_new = nj.profiles[nn].clone().unwrap();
            update_out_profile(nj.outprofile.as_deref_mut().unwrap(), &p_i, &p_j, &p_new, n_active,
                               nj.n_pos, nj.n_constraints, nj.distance_matrix.as_ref());
            nj.totdiam += nj.diameter[nn] - nj.diameter[ji] - nj.diameter[jj];
        }

        /* Store self-dist for use in other computations */
        let mut selfdist = BestHit::default();
        profile_dist(nj.prof(newnode), nj.prof(newnode), nj.n_pos, nj.distance_matrix.as_ref(), &mut selfdist);
        nj.selfdist[nn] = selfdist.dist;
        nj.selfweight[nn] = selfdist.weight;

        /* Find the best hit of the joined node IJ */
        if m > 0 {
            top_hit_join(newnode, nj, n_active - 1, tophits.as_mut().unwrap());
        } else {
            /* Not using top-hits, so we update all out-distances */
            for i_node in 0..nj.maxnode {
                if nj.parent[i_node as usize] < 0 {
                    /* True nActive is now nActive-1 */
                    set_out_distance(nj, i_node, n_active - 1);
                }
            }

            if have_visible {
                set_best_hit(newnode, nj, n_active - 1, &mut visible[nn], Some(&mut besthit_new[..]));
                if o.verbose > 2 {
                    eprint!("Visible {} {} {} {}\n", visible[nn].i, visible[nn].j,
                            cf(visible[nn].dist, 6), cf(visible[nn].criterion, 6));
                }
                /* Use distances to new node to update visible set entries that are non-optimal */
                for i_node in 0..nj.maxnode {
                    let iu = i_node as usize;
                    if nj.parent[iu] >= 0 || i_node == newnode {
                        continue;
                    }
                    let i_old_visible = visible[iu].j;
                    assert!(i_old_visible >= 0);
                    assert!(visible[iu].i == i_node);

                    /* Update the criterion; use nActive-1 because haven't decremented nActive yet */
                    if nj.parent[i_old_visible as usize] < 0 {
                        set_criterion(nj, n_active - 1, &mut visible[iu]);
                    }

                    if nj.parent[i_old_visible as usize] >= 0
                        || besthit_new[iu].criterion < visible[iu].criterion
                    {
                        if o.verbose > 3 {
                            eprint!("Visible {} reset from {} to {} ({} vs. {})\n", i_node, i_old_visible,
                                    newnode, cf(visible[iu].criterion, 6), cf(besthit_new[iu].criterion, 6));
                        }
                        if nj.parent[i_old_visible as usize] < 0 {
                            counters::inc(&N_VISIBLE_UPDATE);
                        }
                        visible[iu].j = newnode;
                        visible[iu].dist = besthit_new[iu].dist;
                        visible[iu].criterion = besthit_new[iu].criterion;
                    }
                } /* end loop over all nodes */
            } /* end if keeping a visible set */
        } /* end else (m==0) */
        n_active -= 1;
    } /* end loop over nActive */

    /* We no longer need the tophits, visible set, etc. */
    drop(visible);
    drop(besthit_new);
    drop(tophits);

    /* Add a root for the 3 remaining nodes */
    let mut top = [0i32; 3];
    let mut n_top = 0usize;
    for i_node in 0..nj.maxnode {
        if nj.parent[i_node as usize] < 0 {
            assert!(n_top <= 2);
            top[n_top] = i_node;
            n_top += 1;
        }
    }
    assert!(n_top == 3);

    nj.root = nj.maxnode;
    nj.maxnode += 1;
    let root = nj.root as usize;
    nj.child[root].n_child = 3;
    for k in 0..3 {
        nj.parent[top[k] as usize] = nj.root;
        nj.child[root].child[k] = top[k];
    }

    let mut dist01 = BestHit::default();
    let mut dist02 = BestHit::default();
    let mut dist12 = BestHit::default();
    profile_dist(nj.prof(top[0]), nj.prof(top[1]), nj.n_pos, nj.distance_matrix.as_ref(), &mut dist01);
    profile_dist(nj.prof(top[0]), nj.prof(top[2]), nj.n_pos, nj.distance_matrix.as_ref(), &mut dist02);
    profile_dist(nj.prof(top[1]), nj.prof(top[2]), nj.n_pos, nj.distance_matrix.as_ref(), &mut dist12);

    let (t0, t1, t2) = (top[0] as usize, top[1] as usize, top[2] as usize);
    let d01 = dist01.dist - nj.diameter[t0] - nj.diameter[t1];
    let d02 = dist02.dist - nj.diameter[t0] - nj.diameter[t2];
    let d12 = dist12.dist - nj.diameter[t1] - nj.diameter[t2];
    nj.branchlength[t0] = (d01 + d02 - d12) / 2.0;
    nj.branchlength[t1] = (d01 + d12 - d02) / 2.0;
    nj.branchlength[t2] = (d02 + d12 - d01) / 2.0;

    /* Check how accurate the outprofile is */
    if o.verbose > 2 {
        let p = [nj.prof(top[0]), nj.prof(top[1]), nj.prof(top[2])];
        let out = out_profile(&p, nj.n_pos, nj.n_constraints, nj.distance_matrix.as_ref());
        let outp = nj.outprofile.as_deref().unwrap();
        let nc = o.n_codes;
        let mut freqerror = 0.0;
        let mut weighterror = 0.0;
        for i in 0..nj.n_pos as usize {
            weighterror += (out.weights[i] - outp.weights[i]).abs();
            for k in 0..nc {
                freqerror += (out.vectors[nc * i + k] - outp.vectors[nc * i + k]).abs();
            }
        }
        eprint!("Roundoff error in outprofile@end: WeightError {} FreqError {}\n",
                cf(weighterror, 6), cf(freqerror, 6));
    }
}

pub fn exhaustive_nj_search(nj: &mut Nj, n_active: i32, join: &mut BestHit) {
    join.i = -1;
    join.j = -1;
    join.weight = 0.0;
    join.dist = 1e20;
    join.criterion = 1e20;
    let mut best_criterion = 1e20;

    for i in 0..nj.maxnode - 1 {
        if nj.parent[i as usize] < 0 {
            for j in i + 1..nj.maxnode {
                if nj.parent[j as usize] < 0 {
                    let mut hit = BestHit { i, j, ..Default::default() };
                    set_dist_criterion(nj, n_active, &mut hit);
                    if hit.criterion < best_criterion {
                        *join = hit;
                        best_criterion = hit.criterion;
                    }
                }
            }
        }
    }
    assert!(join.i >= 0 && join.j >= 0);
}

pub fn fast_nj_search(nj: &mut Nj, n_active: i32, besthits: &mut [BestHit], join: &mut BestHit) {
    let o = opts();
    join.i = -1;
    join.j = -1;
    join.dist = 1e20;
    join.weight = 0.0;
    join.criterion = 1e20;
    for i_node in 0..nj.maxnode {
        let iu = i_node as usize;
        let j_node = besthits[iu].j;
        if nj.parent[iu] < 0 && nj.parent[j_node as usize] < 0 {
            /* both i and j still active */
            /* recompute criterion to reflect the current out-distances */
            set_criterion(nj, n_active, &mut besthits[iu]);
            if besthits[iu].criterion < join.criterion {
                *join = besthits[iu];
            }
        }
    }

    if !o.fastest {
        loop {
            let mut changed = false;
            assert!(join.i >= 0 && join.j >= 0);
            let ji = join.i as usize;
            set_best_hit(join.i, nj, n_active, &mut besthits[ji], None);
            if besthits[ji].j != join.j {
                changed = true;
                if o.verbose > 2 {
                    eprint!("BetterI\t{}\t{}\t{}\t{}\t{}\t{}\n", join.i, join.j, besthits[ji].i, besthits[ji].j,
                            cf(join.criterion, 6), cf(besthits[ji].criterion, 6));
                }
            }

            /* Save the best hit either way, because the out-distance has probably changed
            since we started the computation. */
            join.j = besthits[ji].j;
            join.weight = besthits[ji].weight;
            join.dist = besthits[ji].dist;
            join.criterion = besthits[ji].criterion;

            let jj = join.j as usize;
            set_best_hit(join.j, nj, n_active, &mut besthits[jj], None);
            if besthits[jj].j != join.i {
                changed = true;
                if o.verbose > 2 {
                    eprint!("BetterJ\t{}\t{}\t{}\t{}\t{}\t{}\n", join.i, join.j, besthits[jj].i, besthits[jj].j,
                            cf(join.criterion, 6), cf(besthits[jj].criterion, 6));
                }
                join.i = besthits[jj].j;
                join.weight = besthits[jj].weight;
                join.dist = besthits[jj].dist;
                join.criterion = besthits[jj].criterion;
            }
            if changed {
                counters::inc(&N_HILL_BETTER);
            }
            if !changed {
                break;
            }
        }
    }
}

pub fn set_best_hit(node: i32, nj: &mut Nj, n_active: i32, bestjoin: &mut BestHit, mut allhits: Option<&mut [BestHit]>) {
    assert!(nj.parent[node as usize] < 0);

    bestjoin.i = node;
    bestjoin.j = -1;
    bestjoin.dist = 1e20;
    bestjoin.criterion = 1e20;
    /* bestjoin.weight left as is (C leaves it unset) */

    if crate::accel::fast_paths() && crate::pool::n_threads() > 1 && nj.maxnode >= 64 && opts().verbose <= 2 {
        set_best_hit_par(node, nj, n_active, bestjoin, allhits);
        return;
    }
    let mut tmp = BestHit::default();
    for j in 0..nj.maxnode {
        let sv: &mut BestHit = match allhits.as_deref_mut() {
            Some(a) => &mut a[j as usize],
            None => &mut tmp,
        };
        sv.i = node;
        sv.j = j;
        if nj.parent[j as usize] >= 0 {
            sv.i = -1; /* illegal/empty join */
            sv.weight = 0.0;
            sv.dist = 1e20;
            sv.criterion = 1e20;
            continue;
        }
        /* Note that we compute self-distances (allow j==node) because the top-hit heuristic
        expects self to be within its top hits, but we exclude those from the bestjoin
        that we return... */
        set_dist_criterion(nj, n_active, sv);
        if sv.criterion < bestjoin.criterion && node != j {
            *bestjoin = *sv;
        }
    }
    if opts().verbose > 5 {
        eprint!("SetBestHit {} {} {} {}\n", bestjoin.i, bestjoin.j, cf(bestjoin.dist, 6), cf(bestjoin.criterion, 6));
    }
}

/// `set_best_hit` with the distance scan in parallel: stale out-distances are
/// refreshed first (the sequential loop does it lazily, with the same values),
/// then every candidate is independent; the best join is chosen in j order.
fn set_best_hit_par(node: i32, nj: &mut Nj, n_active: i32, bestjoin: &mut BestHit, allhits: Option<&mut [BestHit]>) {
    let maxnode = nj.maxnode as usize;
    let o = opts();
    let n_diff_allow = if o.tophits_mult > 0.0 { (n_active as f64 * o.stale_out_limit) as i32 } else { 0 };
    for k in std::iter::once(node as usize).chain(0..maxnode) {
        if nj.parent[k] < 0 {
            assert!(nj.n_out_dist_active[k] >= n_active);
            if nj.n_out_dist_active[k] - n_active > n_diff_allow {
                set_out_distance(nj, k as i32, n_active);
            }
        }
    }
    let mut hits = vec![BestHit::default(); maxnode];
    {
        let njr: &Nj = nj;
        let ptr = SyncHits(hits.as_mut_ptr());
        crate::pool::par_blocks(maxnode, &|j| {
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            let sv = unsafe { &mut *ptr.at(j) };
            sv.i = node;
            sv.j = j as i32;
            if njr.parent[j] >= 0 {
                sv.i = -1; /* illegal/empty join */
                sv.weight = 0.0;
                sv.dist = 1e20;
                sv.criterion = 1e20;
                return;
            }
            dist_only(njr, sv);
            criterion_fresh(njr, n_active, sv);
        });
    }
    for j in 0..maxnode {
        let sv = &hits[j];
        if njr_active(nj, j) && sv.criterion < bestjoin.criterion && node != j as i32 {
            *bestjoin = *sv;
        }
    }
    if let Some(a) = allhits {
        a[..maxnode].copy_from_slice(&hits);
    }
    if o.verbose > 5 {
        eprint!("SetBestHit {} {} {} {}\n", bestjoin.i, bestjoin.j, cf(bestjoin.dist, 6), cf(bestjoin.criterion, 6));
    }
}

/// `set_dist_criterion` with the leaf-vs-leaf `seq_dist` (dist, weight) supplied by the GPU.
fn set_dist_criterion_pre(nj: &mut Nj, n_active: i32, hit: &mut BestHit, pre: Option<(f64, f64)>) {
    match pre {
        Some((dist, weight)) => {
            debug_assert!(hit.i < nj.n_seq && hit.j < nj.n_seq);
            hit.weight = weight;
            hit.dist = dist;
            counters::inc(&counters::SEQ_OPS);
            hit.dist += opts().constraint_weight * join_constraint_penalty(nj, hit.i, hit.j) as f64;
            set_criterion(nj, n_active, hit);
        }
        None => set_dist_criterion(nj, n_active, hit),
    }
}

/// `transfer_best_hits(.., true)` during the seed scan; with the GPU, the leaf-vs-leaf distances
/// come from the seed's pair block (all pairs among its top 2m hits).
fn transfer_leaf_best_hits(nj: &mut Nj, n_active: i32, i_node: i32, oldhits: &[BestHit], newhits: &mut [BestHit],
                           seed_top: &[BestHit], gpu: &mut Option<crate::gpu::SeedRows>) {
    let Some(g) = gpu.as_mut() else {
        return transfer_best_hits(nj, n_active, i_node, oldhits, newhits, true);
    };
    let (block, slot) = g.block(seed_top);
    assert!(i_node >= 0);
    assert!(nj.parent[i_node as usize] < 0);
    assert!(newhits.len() >= oldhits.len());
    for (old, new) in oldhits.iter().zip(newhits.iter_mut()) {
        new.i = i_node;
        new.j = active_ancestor(nj, old.j);
        new.dist = old.dist; /* may get reset below */
        new.weight = old.weight;
        new.criterion = old.criterion;
        if new.j < 0 || new.j == i_node {
            new.weight = 0.0;
            new.dist = -1e20;
            new.criterion = 1e20;
        } else if new.i != old.i || new.j != old.j {
            let pre = if new.i < nj.n_seq && new.j < nj.n_seq { block.get(slot, new.i, new.j) } else { None };
            set_dist_criterion_pre(nj, n_active, new, pre);
        } else {
            set_criterion(nj, n_active, new);
        }
    }
}

/// `set_best_hit` for a leaf seed during the seed scan, with the leaf-vs-leaf `seq_dist`
/// values precomputed (on the GPU) in `row_dist`/`row_weight`; everything else is unchanged.
fn set_best_hit_seq_rows(node: i32, nj: &mut Nj, n_active: i32, bestjoin: &mut BestHit, allhits: &mut [BestHit],
                         row_dist: &[f64], row_weight: &[f64]) {
    assert!(nj.parent[node as usize] < 0);
    bestjoin.i = node;
    bestjoin.j = -1;
    bestjoin.dist = 1e20;
    bestjoin.criterion = 1e20;
    for j in 0..nj.maxnode {
        let sv = &mut allhits[j as usize];
        sv.i = node;
        sv.j = j;
        if nj.parent[j as usize] >= 0 {
            sv.i = -1; /* illegal/empty join */
            sv.weight = 0.0;
            sv.dist = 1e20;
            sv.criterion = 1e20;
            continue;
        }
        let pre = (node < nj.n_seq && j < nj.n_seq).then(|| (row_dist[j as usize], row_weight[j as usize]));
        set_dist_criterion_pre(nj, n_active, sv, pre);
        if sv.criterion < bestjoin.criterion && node != j {
            *bestjoin = *sv;
        }
    }
    if opts().verbose > 5 {
        eprint!("SetBestHit {} {} {} {}\n", bestjoin.i, bestjoin.j, cf(bestjoin.dist, 6), cf(bestjoin.criterion, 6));
    }
}

#[inline(always)]
fn njr_active(nj: &Nj, j: usize) -> bool {
    nj.parent[j] < 0
}

pub fn n_gaps(nj: &Nj, i_node: i32) -> i32 {
    assert!(i_node < nj.n_seq);
    let codes = &nj.prof(i_node).codes;
    let mut n_gaps = 0;
    for p in 0..nj.n_pos as usize {
        if codes[p] == NOCODE {
            n_gaps += 1;
        }
    }
    n_gaps
}

/// Out-distances of every active node in parallel (same values as calling
/// `set_out_distance` on each in turn).
fn refresh_out_distances_par(nj: &mut Nj, n_active: i32) {
    let todo: Vec<i32> = (0..nj.maxnode)
        .filter(|&i| nj.parent[i as usize] < 0 && nj.n_out_dist_active[i as usize] != n_active)
        .collect();
    let mut vals = vec![0.0f64; todo.len()];
    {
        let njr: &Nj = nj;
        let pv = SyncF64s(vals.as_mut_ptr());
        crate::pool::par_blocks(todo.len(), &|k| {
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            unsafe { *pv.at(k) = out_distance_value(njr, todo[k], n_active) };
        });
    }
    for (k, &i) in todo.iter().enumerate() {
        nj.out_distances[i as usize] = vals[k];
        nj.n_out_dist_active[i as usize] = n_active;
    }
}

#[derive(Clone, Copy)]
struct SyncF64s(*mut f64);
unsafe impl Send for SyncF64s {}
unsafe impl Sync for SyncF64s {}
impl SyncF64s {
    #[inline(always)]
    fn at(&self, k: usize) -> *mut f64 {
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        unsafe { self.0.add(k) }
    }
}

/// The value `set_out_distance` stores (counts one out-profile op).
fn out_distance_value(nj: &Nj, i_node: i32, n_active: i32) -> f64 {
    let iu = i_node as usize;
    assert!(i_node >= 0 && (nj.parent.is_empty() || nj.parent[iu] < 0));
    let mut dist = BestHit::default();
    profile_dist(nj.prof(i_node), nj.outprofile.as_deref().unwrap(), nj.n_pos, nj.distance_matrix.as_ref(), &mut dist);
    counters::inc(&OUTPROFILE_OPS);
    let top = ((n_active - 1) as f64)
        * (dist.dist * dist.weight * n_active as f64 - nj.selfweight[iu] * nj.selfdist[iu]);
    let bottom = dist.weight * n_active as f64 - nj.selfweight[iu];
    let pdist_out_without_a = top / bottom;
    if bottom > 0.01 {
        pdist_out_without_a - nj.diameter[iu] * ((n_active - 1) as f64) - (nj.totdiam - nj.diameter[iu])
    } else {
        3.0
    }
}

/// `set_dist_criterion` on every hit, in parallel when worthwhile.
fn set_dist_criterion_many(nj: &mut Nj, n_active: i32, hits: &mut [BestHit]) {
    if !(crate::accel::fast_paths() && crate::pool::n_threads() > 1 && hits.len() >= 8 && opts().verbose <= 2) {
        for h in hits.iter_mut() {
            set_dist_criterion(nj, n_active, h);
        }
        return;
    }
    refresh_stale_for(nj, n_active, hits);
    let njr: &Nj = nj;
    let ptr = SyncHits(hits.as_mut_ptr());
    crate::pool::par_blocks(hits.len(), &|k| {
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        let hit = unsafe { &mut *ptr.at(k) };
        dist_only(njr, hit);
        criterion_fresh(njr, n_active, hit);
    });
}

/// Refresh the out-distances that `set_criterion` would refresh lazily for these hits.
fn refresh_stale_for(nj: &mut Nj, n_active: i32, hits: &[BestHit]) {
    let o = opts();
    let n_diff_allow = if o.tophits_mult > 0.0 { (n_active as f64 * o.stale_out_limit) as i32 } else { 0 };
    for hit in hits {
        if hit.i < 0 || hit.j < 0 || nj.parent[hit.i as usize] >= 0 || nj.parent[hit.j as usize] >= 0 {
            continue;
        }
        for node in [hit.i, hit.j] {
            assert!(nj.n_out_dist_active[node as usize] >= n_active);
            if nj.n_out_dist_active[node as usize] - n_active > n_diff_allow {
                set_out_distance(nj, node, n_active);
            }
        }
    }
}

pub fn set_out_distance(nj: &mut Nj, i_node: i32, n_active: i32) {
    let iu = i_node as usize;
    if nj.n_out_dist_active[iu] == n_active {
        return;
    }

    /* May be called by InitNJ before we have parents */
    assert!(i_node >= 0 && (nj.parent.is_empty() || nj.parent[iu] < 0));
    let mut dist = BestHit::default();
    profile_dist(nj.prof(i_node), nj.outprofile.as_deref().unwrap(), nj.n_pos, nj.distance_matrix.as_ref(), &mut dist);
    counters::inc(&OUTPROFILE_OPS);

    /* out(A) = sum(X!=A) d(A,X) ~= (N-1) * profiledist(A, Out w/o A) - (N-1)*diam(A) - (totdiam - diam(A))
    profiledist(A,out w/o A) = (top of d(A,Out) - top of d(A,A)) / (weight of d(A,Out) - weight of d(A,A))
    with top = dist * weight and another correction of nActive because the weight of the
    out-profile is the average weight not the total weight. */
    let top = ((n_active - 1) as f64)
        * (dist.dist * dist.weight * n_active as f64 - nj.selfweight[iu] * nj.selfdist[iu]);
    let bottom = dist.weight * n_active as f64 - nj.selfweight[iu];
    let pdist_out_without_a = top / bottom;
    nj.out_distances[iu] = if bottom > 0.01 {
        pdist_out_without_a - nj.diameter[iu] * ((n_active - 1) as f64) - (nj.totdiam - nj.diameter[iu])
    } else {
        3.0
    };
    nj.n_out_dist_active[iu] = n_active;

    let o = opts();
    if o.verbose > 3 && i_node < 5 {
        eprint!("NewOutDist for {} {} from dist {} selfd {} diam {} totdiam {} newActive {}\n",
                i_node, cf(nj.out_distances[iu], 6), cf(dist.dist, 6), cf(nj.selfdist[iu], 6),
                cf(nj.diameter[iu], 6), cf(nj.totdiam, 6), n_active);
    }
    if o.verbose > 6 && (i_node % 10) == 0 {
        /* Compute the actual out-distance and compare */
        let mut total = 0.0;
        let mut total_pd = 0.0;
        for j in 0..nj.maxnode {
            if j != i_node && (nj.parent.is_empty() || nj.parent[j as usize] < 0) {
                let mut bh = BestHit::default();
                profile_dist(nj.prof(i_node), nj.prof(j), nj.n_pos, nj.distance_matrix.as_ref(), &mut bh);
                total_pd += bh.dist;
                total += bh.dist - (nj.diameter[iu] + nj.diameter[j as usize]);
            }
        }
        eprint!("OutDist for Node {} {} truth {} profiled {} truth {} pd_err {}\n",
                i_node, cf(nj.out_distances[iu], 6), cf(total, 6), cf(pdist_out_without_a, 6),
                cf(total_pd, 6), cf((pdist_out_without_a - total_pd).abs(), 6));
    }
}

pub fn set_criterion(nj: &mut Nj, n_active: i32, join: &mut BestHit) {
    if join.i < 0 || join.j < 0 || nj.parent[join.i as usize] >= 0 || nj.parent[join.j as usize] >= 0 {
        return;
    }
    let (ji, jj) = (join.i as usize, join.j as usize);
    assert!(nj.n_out_dist_active[ji] >= n_active);
    assert!(nj.n_out_dist_active[jj] >= n_active);

    let o = opts();
    let n_diff_allow = if o.tophits_mult > 0.0 { (n_active as f64 * o.stale_out_limit) as i32 } else { 0 };
    if nj.n_out_dist_active[ji] - n_active > n_diff_allow {
        set_out_distance(nj, join.i, n_active);
    }
    if nj.n_out_dist_active[jj] - n_active > n_diff_allow {
        set_out_distance(nj, join.j, n_active);
    }
    let mut out_i = nj.out_distances[ji];
    if nj.n_out_dist_active[ji] != n_active {
        out_i *= ((n_active - 1) as f64) / ((nj.n_out_dist_active[ji] - 1) as f64);
    }
    let mut out_j = nj.out_distances[jj];
    if nj.n_out_dist_active[jj] != n_active {
        out_j *= ((n_active - 1) as f64) / ((nj.n_out_dist_active[jj] - 1) as f64);
    }
    join.criterion = join.dist - (out_i + out_j) / ((n_active - 2) as f64);
    if o.verbose > 2 && n_active <= 5 {
        eprint!("Set Criterion to join {} {} with nActive={} dist+penalty {} criterion {}\n",
                join.i, join.j, n_active, cf(join.dist, 3), cf(join.criterion, 3));
    }
}

pub fn set_dist_criterion(nj: &mut Nj, n_active: i32, hit: &mut BestHit) {
    if hit.i < nj.n_seq && hit.j < nj.n_seq {
        seq_dist_profiles(nj.prof(hit.i), nj.prof(hit.j), nj.n_pos, nj.distance_matrix.as_ref(), hit);
    } else {
        profile_dist(nj.prof(hit.i), nj.prof(hit.j), nj.n_pos, nj.distance_matrix.as_ref(), hit);
        hit.dist -= nj.diameter[hit.i as usize] + nj.diameter[hit.j as usize];
    }
    hit.dist += opts().constraint_weight * join_constraint_penalty(nj, hit.i, hit.j) as f64;
    set_criterion(nj, n_active, hit);
}

pub fn update_best_hit(nj: &mut Nj, n_active: i32, hit: &mut BestHit, b_update_dist: bool) -> bool {
    let i = active_ancestor(nj, hit.i);
    let j = active_ancestor(nj, hit.j);
    if i < 0 || j < 0 || i == j {
        hit.i = -1;
        hit.j = -1;
        hit.weight = 0.0;
        hit.dist = 1e20;
        hit.criterion = 1e20;
        return false;
    }
    if i != hit.i || j != hit.j {
        hit.i = i;
        hit.j = j;
        if b_update_dist {
            set_dist_criterion(nj, n_active, hit);
        } else {
            hit.dist = -1e20;
            hit.criterion = 1e20;
        }
    }
    true
}

pub fn get_visible(nj: &mut Nj, n_active: i32, tophits: &mut TopHits, i_node: i32, visible: &mut BestHit) -> bool {
    if i_node < 0 || nj.parent[i_node as usize] >= 0 {
        return false;
    }
    let v = tophits.visible[i_node as usize];
    if v.j < 0 || nj.parent[v.j as usize] >= 0 {
        return false;
    }
    *visible = hit_to_best_hit(i_node, v);
    set_criterion(nj, n_active, visible);
    true
}

pub fn active_ancestor(nj: &Nj, i_node: i32) -> i32 {
    if i_node < 0 {
        return i_node;
    }
    let mut i_node = i_node;
    while nj.parent[i_node as usize] >= 0 {
        i_node = nj.parent[i_node as usize];
    }
    i_node
}

pub fn init_top_hits(nj: &Nj, m: i32) -> TopHits {
    let o = opts();
    assert!(m > 0);
    let mut q = (0.5 + o.tophits2_mult * (m as f64).sqrt()) as i32;
    if !o.use_top_hits_2nd || q >= m {
        q = 0;
    }
    let maxnodes = nj.maxnodes;
    let n_top_visible = (0.5 + o.topvisible_mult * m as f64) as i32;
    TopHits {
        m,
        q,
        maxnodes,
        top_hits_lists: vec![TopHitsList { n_hits: 0, hits: Vec::new(), hit_source: -1, age: 0 }; maxnodes as usize],
        visible: vec![Hit { j: -1, dist: 1e20 }; maxnodes as usize],
        n_top_visible,
        topvisible: vec![-1; n_top_visible as usize], /* empty */
        topvisible_age: 0,
    }
}

/// Using the seed heuristic and the close global variable
pub fn set_all_leaf_top_hits(nj: &mut Nj, tophits: &mut TopHits) {
    let o = opts();
    let mut close = o.tophits_close;
    if close < 0.0 {
        if o.fastest && nj.n_seq >= 50000 {
            close = 0.99;
        } else {
            let log_n = (nj.n_seq as f64).ln() / 2.0f64.ln();
            close = log_n / (log_n + 2.0);
        }
    }
    /* Sort the potential seeds, by a combination of nGaps and NJ->outDistances
    We don't store nGaps so we need to compute that */
    let n_seq = nj.n_seq;
    let mut n_gaps: Vec<i32> = vec![0; n_seq as usize];
    for i_node in 0..n_seq as usize {
        n_gaps[i_node] = (0.5 + nj.n_pos as f64 - nj.selfweight[i_node]) as i32;
    }
    let mut seeds: Vec<i32> = (0..n_seq).collect();
    {
        let out_distances = &nj.out_distances;
        let gaps = &n_gaps;
        /* CompareSeeds: fewer gaps is better, then closer to more nodes is better */
        let compare_seeds = |a: &i32, b: &i32| -> Ordering {
            let (s1, s2) = (*a as usize, *b as usize);
            let gapdiff = gaps[s1] - gaps[s2];
            if gapdiff != 0 {
                return gapdiff.cmp(&0);
            }
            let outdiff = out_distances[s1] - out_distances[s2];
            if outdiff < 0.0 {
                return Ordering::Less;
            }
            if outdiff > 0.0 {
                return Ordering::Greater;
            }
            Ordering::Equal
        };
        c_qsort(&mut seeds, &compare_seeds);
    }

    /* For each seed, save its top 2*m hits and then look for close neighbors */
    let m = tophits.m;
    let q = tophits.q;
    assert!(2 * m <= n_seq);
    let mut n_has_top_hits: i32 = 0;
    let mut gpu_rows = crate::gpu::SeedRows::new(nj);
    for i_seed in 0..n_seq {
        let seed = seeds[i_seed as usize];
        if i_seed > 0 && (i_seed % 100) == 0 {
            progress_report("Top hits for %6d of %6d seqs (at seed %6d)",
                            n_has_top_hits as i64, n_seq as i64, i_seed as i64, 0);
        }
        if tophits.top_hits_lists[seed as usize].n_hits > 0 {
            if o.verbose > 2 {
                eprint!("Skipping seed {}\n", seed);
            }
            continue;
        }

        let mut besthits_seed = vec![BestHit::default(); n_seq as usize];
        let mut besthits_neighbor = vec![BestHit::default(); (2 * m) as usize];
        let mut bestjoin = BestHit::default();

        if o.verbose > 2 {
            eprint!("Trying seed {}\n", seed);
        }
        if let Some(g) = gpu_rows.as_mut() {
            let lists = &tophits.top_hits_lists;
            let (rd, rw) = g.row(i_seed as usize, &seeds, &|s| lists[s as usize].n_hits > 0);
            set_best_hit_seq_rows(seed, nj, n_seq, &mut bestjoin, &mut besthits_seed, rd, rw);
            g.clear_block();
        } else {
            set_best_hit(seed, nj, n_seq, &mut bestjoin, Some(&mut besthits_seed[..]));
        }

        /* sort & save top hits of self. besthitsSeed is now sorted. */
        sort_save_best_hits_prefix(seed, &mut besthits_seed, n_seq, m, (2 * m) as usize, tophits);
        n_has_top_hits += 1;

        /* find "close" neighbors and compute their top hits */
        let neardist = besthits_seed[(2 * m - 1) as usize].dist * close;
        /* must have at least average weight, rem higher is better
        and allow a bit more than average, e.g. if we are looking for within 30% away,
        20% more gaps than usual seems OK
        Alternatively, have a coverage requirement in case neighbor is short
        If fastest, consider the top q/2 hits to be close neighbors, regardless */
        let mut nearweight = 0.0;
        for i_close in 0..(2 * m) as usize {
            nearweight += besthits_seed[i_close].weight;
        }
        nearweight = nearweight / (2.0 * m as f64); /* average */
        nearweight *= 1.0 - 2.0 * neardist / 3.0;
        let nearcover = 1.0 - neardist / 2.0;

        if o.verbose > 2 {
            eprint!("Distance limit for close neighbors {} weight {} ungapped {}\n",
                    cf(neardist, 6), cf(nearweight, 6), nj.n_pos - n_gaps[seed as usize]);
        }
        for i_close in 0..m {
            let closehit = besthits_seed[i_close as usize];
            let close_node = closehit.j;
            if tophits.top_hits_lists[close_node as usize].n_hits > 0 {
                continue;
            }

            /* If within close-distance, or identical, use as close neighbor */
            let is_close = closehit.dist <= neardist
                && (closehit.weight >= nearweight
                    || closehit.weight >= ((nj.n_pos - n_gaps[close_node as usize]) as f64) * nearcover);
            let identical = closehit.dist < 1e-6
                && (closehit.weight - (nj.n_pos - n_gaps[seed as usize]) as f64).abs() < 1e-5
                && (closehit.weight - (nj.n_pos - n_gaps[close_node as usize]) as f64).abs() < 1e-5;
            if o.use_top_hits_2nd && i_close < q && (is_close || identical) {
                n_has_top_hits += 1;
                counters::inc(&N_CLOSE2_USED);
                let n_use = (q * o.tophits2_safety).min(2 * m);
                let mut besthits_close = vec![BestHit::default(); n_use as usize];
                transfer_leaf_best_hits(nj, n_seq, close_node, &besthits_seed[..n_use as usize],
                                        &mut besthits_close, &besthits_seed[..(2 * m) as usize], &mut gpu_rows);
                sort_save_best_hits(close_node, &mut besthits_close, n_use, q, tophits);
                tophits.top_hits_lists[close_node as usize].hit_source = seed;
            } else if is_close || identical || (o.fastest && i_close < (q + 1) / 2) {
                n_has_top_hits += 1;
                counters::inc(&N_CLOSE_USED);
                if o.verbose > 2 {
                    eprint!("Near neighbor {} (rank {} weight {} ungapped {} {})\n",
                            close_node, i_close, cf(besthits_seed[i_close as usize].weight, 6),
                            nj.n_pos - n_gaps[seed as usize], nj.n_pos - n_gaps[close_node as usize]);
                }

                /* compute top 2*m hits */
                transfer_leaf_best_hits(nj, n_seq, close_node, &besthits_seed[..(2 * m) as usize],
                                        &mut besthits_neighbor, &besthits_seed[..(2 * m) as usize], &mut gpu_rows);
                sort_save_best_hits(close_node, &mut besthits_neighbor, 2 * m, m, tophits);

                /* And then try for a second level of transfer. We assume we
                are in a good area, because of the 1st level of transfer, and in a small
                neighborhood, because q is small (32 for 1 million sequences), so we do
                not make any close checks. */
                let mut i_close2 = 0;
                while i_close2 < q && i_close2 < 2 * m {
                    let close_node2 = besthits_neighbor[i_close2 as usize].j;
                    assert!(close_node2 >= 0);
                    if tophits.top_hits_lists[close_node2 as usize].hits.is_empty() {
                        counters::inc(&N_CLOSE2_USED);
                        n_has_top_hits += 1;
                        let n_use = (q * o.tophits2_safety).min(2 * m);
                        let mut besthits_close2 = vec![BestHit::default(); n_use as usize];
                        transfer_leaf_best_hits(nj, n_seq, close_node2, &besthits_neighbor[..n_use as usize],
                                                &mut besthits_close2, &besthits_seed[..(2 * m) as usize],
                                                &mut gpu_rows);
                        sort_save_best_hits(close_node2, &mut besthits_close2, n_use, q, tophits);
                        tophits.top_hits_lists[close_node2 as usize].hit_source = close_node;
                    } /* end if should do 2nd-level transfer */
                    i_close2 += 1;
                }
            }
        } /* end loop over close candidates */
    } /* end loop over seeds */
    drop(gpu_rows);

    for i_node in 0..n_seq {
        let l = &tophits.top_hits_lists[i_node as usize];
        assert!(!l.hits.is_empty());
        assert!(l.hits[0].j >= 0);
        assert!(l.hits[0].j < n_seq);
        assert!(l.hits[0].j != i_node);
        tophits.visible[i_node as usize] = l.hits[0];
    }

    if o.verbose >= 2 {
        let n_close_used = counters::get(&N_CLOSE_USED);
        let n_close2_used = counters::get(&N_CLOSE2_USED);
        eprint!("#Close neighbors among leaves: 1st-level {} 2nd-level {} seeds {}\n",
                n_close_used, n_close2_used, n_seq as i64 - n_close_used - n_close2_used);
    }
    drop(n_gaps);
    drop(seeds);

    /* Now add a "checking phase" where we ensure that the q or 2*sqrt(m) hits
    of i are represented in j (if they should be) */
    let mut l_replace: i64 = 0;
    let n_check = if q > 0 { q } else { (0.5 + 2.0 * (m as f64).sqrt()) as i32 };
    for i_node in 0..n_seq {
        if (i_node % 100) == 0 {
            progress_report("Checking top hits for %6d of %6d seqs", (i_node + 1) as i64, n_seq as i64, 0, 0);
        }
        let mut i_hit = 0;
        while i_hit < n_check && i_hit < tophits.top_hits_lists[i_node as usize].n_hits {
            let mut bh = hit_to_best_hit(i_node, tophits.top_hits_lists[i_node as usize].hits[i_hit as usize]);
            set_criterion(nj, n_seq, &mut bh);
            let target = bh.j as usize;

            /* If this criterion is worse than the nCheck-1 entry of the target,
            then skip the check. This logic is based on assuming that the list is sorted,
            which is true initially but may not be true later. Still, is a good heuristic. */
            assert!(n_check > 0);
            assert!(n_check <= tophits.top_hits_lists[target].n_hits);
            let mut bh_check = hit_to_best_hit(bh.j, tophits.top_hits_lists[target].hits[(n_check - 1) as usize]);
            set_criterion(nj, n_seq, &mut bh_check);
            if bh_check.criterion < bh.criterion {
                i_hit += 1;
                continue; /* no check needed */
            }

            /* Check if this is present in the top-hit list */
            let mut b_found = false;
            {
                let lt = &tophits.top_hits_lists[target];
                let mut i_hit2 = 0;
                while i_hit2 < lt.n_hits && !b_found {
                    if lt.hits[i_hit2 as usize].j == i_node {
                        b_found = true;
                    }
                    i_hit2 += 1;
                }
            }
            if !b_found {
                /* Find the hit with the worst criterion and replace it with this one */
                let mut i_worst: i32 = -1;
                let mut d_worst_criterion = -1e20;
                for i_hit2 in 0..tophits.top_hits_lists[target].n_hits {
                    let mut bh2 = hit_to_best_hit(bh.j, tophits.top_hits_lists[target].hits[i_hit2 as usize]);
                    set_criterion(nj, n_seq, &mut bh2);
                    if bh2.criterion > d_worst_criterion {
                        i_worst = i_hit2;
                        d_worst_criterion = bh2.criterion;
                    }
                }
                if d_worst_criterion > bh.criterion {
                    assert!(i_worst >= 0);
                    let w = i_worst as usize;
                    tophits.top_hits_lists[target].hits[w].j = i_node;
                    tophits.top_hits_lists[target].hits[w].dist = bh.dist;
                    l_replace += 1;
                    /* and perhaps update visible */
                    let mut v = BestHit::default();
                    let b_success = get_visible(nj, n_seq, tophits, bh.j, &mut v);
                    assert!(b_success);
                    if bh.criterion < v.criterion {
                        tophits.visible[target] = tophits.top_hits_lists[target].hits[w];
                    }
                }
            }
            i_hit += 1;
        }
    }

    if o.verbose >= 2 {
        eprint!("Replaced {} top hit entries\n", l_replace);
    }
}

/// Updates out-distances but does not reset or update visible set
pub fn get_best_from_top_hits(i_node: i32, nj: &mut Nj, n_active: i32, tophits: &TopHits, bestjoin: &mut BestHit) {
    assert!(i_node >= 0);
    assert!(nj.parent[i_node as usize] < 0);
    let l = &tophits.top_hits_lists[i_node as usize];
    assert!(l.n_hits > 0);
    assert!(!l.hits.is_empty());

    if !opts().fastest {
        set_out_distance(nj, i_node, n_active); /* ensure out-distances are not stale */
    }

    bestjoin.i = -1;
    bestjoin.j = -1;
    bestjoin.dist = 1e20;
    bestjoin.criterion = 1e20;

    if crate::accel::fast_paths() && crate::pool::n_threads() > 1 && l.n_hits >= 8 && opts().verbose <= 2 {
        /* resolve ancestors, refresh stale out-distances, then compute the
           independent distances/criteria in parallel; pick the best in order */
        let mut cand: Vec<(BestHit, bool)> = Vec::with_capacity(l.n_hits as usize);
        for i_best in 0..l.n_hits as usize {
            let mut bh = hit_to_best_hit(i_node, l.hits[i_best]);
            let i = active_ancestor(nj, bh.i);
            let j = active_ancestor(nj, bh.j);
            if i < 0 || j < 0 || i == j {
                continue;
            }
            let moved = i != bh.i || j != bh.j;
            bh.i = i;
            bh.j = j;
            cand.push((bh, moved));
        }
        let hits: Vec<BestHit> = cand.iter().map(|c| c.0).collect();
        refresh_stale_for(nj, n_active, &hits);
        {
            let njr: &Nj = nj;
            let ptr = SyncCand(cand.as_mut_ptr());
            crate::pool::par_blocks(cand.len(), &|k| {
                // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
                let (bh, moved) = unsafe { &mut *ptr.at(k) };
                if *moved {
                    dist_only(njr, bh);
                }
                criterion_fresh(njr, n_active, bh);
            });
        }
        for (bh, _) in &cand {
            if bh.criterion < bestjoin.criterion {
                *bestjoin = *bh;
            }
        }
        assert!(bestjoin.j >= 0); /* a hit was found */
        assert!(bestjoin.i == i_node);
        return;
    }
    for i_best in 0..l.n_hits as usize {
        let mut bh = hit_to_best_hit(i_node, l.hits[i_best]);
        if update_best_hit(nj, n_active, &mut bh, true) {
            set_criterion(nj, n_active, &mut bh); /* make sure criterion is correct */
            if bh.criterion < bestjoin.criterion {
                *bestjoin = bh;
            }
        }
    }
    assert!(bestjoin.j >= 0); /* a hit was found */
    assert!(bestjoin.i == i_node);
}

/// nCombined == combined.len(); returns the first nUnique entries of uniqueList.
pub fn unique_best_hits(nj: &mut Nj, n_active: i32, combined: &mut [BestHit], n_unique_out: &mut i32) -> Vec<BestHit> {
    let n_combined = combined.len();
    for hit in combined.iter_mut() {
        update_best_hit(nj, n_active, hit, false);
    }
    c_qsort(combined, &compare_hits_by_ij);

    let mut unique_list: Vec<BestHit> = Vec::with_capacity(n_combined);
    let mut i_saved_last: i32 = -1;

    /* First build the new list */
    for i_hit in 0..n_combined {
        let hit = combined[i_hit];
        if hit.i < 0 || hit.j < 0 {
            continue;
        }
        if i_saved_last >= 0 {
            /* toss out duplicates */
            let saved = &combined[i_saved_last as usize];
            if saved.i == hit.i && saved.j == hit.j {
                continue;
            }
        }
        assert!(unique_list.len() < n_combined);
        assert!(hit.j >= 0 && nj.parent[hit.j as usize] < 0);
        unique_list.push(hit);
        i_saved_last = i_hit as i32;
    }
    *n_unique_out = unique_list.len() as i32;

    /* Then do any updates to the criterion or the distances */
    if crate::accel::fast_paths() && crate::pool::n_threads() > 1 && unique_list.len() >= 8 && opts().verbose <= 2 {
        /* Bring stale out-distances up to date first (the sequential loop does
           this lazily at the first hit touching a node; the values are the same),
           then the hits are independent. */
        refresh_stale_for(nj, n_active, &unique_list);
        let njr: &Nj = nj;
        let ptr = SyncHits(unique_list.as_mut_ptr());
        let n = unique_list.len();
        crate::pool::par_blocks(n, &|k| {
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            let hit = unsafe { &mut *ptr.at(k) };
            if hit.dist < 0.0 {
                dist_only(njr, hit);
            }
            criterion_fresh(njr, n_active, hit);
        });
    } else {
        for hit in unique_list.iter_mut() {
            if hit.dist < 0.0 {
                set_dist_criterion(nj, n_active, hit);
            } else {
                set_criterion(nj, n_active, hit);
            }
        }
    }
    unique_list
}

#[derive(Clone, Copy)]
struct SyncCand(*mut (BestHit, bool));
unsafe impl Send for SyncCand {}
unsafe impl Sync for SyncCand {}
impl SyncCand {
    #[inline(always)]
    fn at(&self, k: usize) -> *mut (BestHit, bool) {
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        unsafe { self.0.add(k) }
    }
}

#[derive(Clone, Copy)]
struct SyncHits(*mut BestHit);
unsafe impl Send for SyncHits {}
unsafe impl Sync for SyncHits {}
impl SyncHits {
    #[inline(always)]
    fn at(&self, k: usize) -> *mut BestHit {
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        unsafe { self.0.add(k) }
    }
}

/// The distance half of `set_dist_criterion` (no NJ state is modified).
fn dist_only(nj: &Nj, hit: &mut BestHit) {
    if hit.i < nj.n_seq && hit.j < nj.n_seq {
        seq_dist_profiles(nj.prof(hit.i), nj.prof(hit.j), nj.n_pos, nj.distance_matrix.as_ref(), hit);
    } else {
        profile_dist(nj.prof(hit.i), nj.prof(hit.j), nj.n_pos, nj.distance_matrix.as_ref(), hit);
        hit.dist -= nj.diameter[hit.i as usize] + nj.diameter[hit.j as usize];
    }
    hit.dist += opts().constraint_weight * join_constraint_penalty(nj, hit.i, hit.j) as f64;
}

/// `set_criterion` when no out-distance needs refreshing (asserted).
fn criterion_fresh(nj: &Nj, n_active: i32, join: &mut BestHit) {
    if join.i < 0 || join.j < 0 || nj.parent[join.i as usize] >= 0 || nj.parent[join.j as usize] >= 0 {
        return;
    }
    let (ji, jj) = (join.i as usize, join.j as usize);
    let o = opts();
    let n_diff_allow = if o.tophits_mult > 0.0 { (n_active as f64 * o.stale_out_limit) as i32 } else { 0 };
    assert!(nj.n_out_dist_active[ji] - n_active <= n_diff_allow && nj.n_out_dist_active[ji] >= n_active);
    assert!(nj.n_out_dist_active[jj] - n_active <= n_diff_allow && nj.n_out_dist_active[jj] >= n_active);
    let mut out_i = nj.out_distances[ji];
    if nj.n_out_dist_active[ji] != n_active {
        out_i *= ((n_active - 1) as f64) / ((nj.n_out_dist_active[ji] - 1) as f64);
    }
    let mut out_j = nj.out_distances[jj];
    if nj.n_out_dist_active[jj] != n_active {
        out_j *= ((n_active - 1) as f64) / ((nj.n_out_dist_active[jj] - 1) as f64);
    }
    join.criterion = join.dist - (out_i + out_j) / ((n_active - 2) as f64);
}

/// Create a top hit list for the new node, either from children (if there are enough best
/// hits left) or by a "refresh". Also set visible set for newnode. Also update visible set
/// for other nodes if we stumble across a "better" hit.
pub fn top_hit_join(newnode: i32, nj: &mut Nj, n_active: i32, tophits: &mut TopHits) {
    let o = opts();
    let start_profile_ops = counters::get(&PROFILE_OPS);
    let start_out_profile_ops = counters::get(&OUTPROFILE_OPS);
    let nn = newnode as usize;
    assert!(nj.child[nn].n_child == 2);
    assert!(tophits.top_hits_lists[nn].hits.is_empty());

    /* Copy the hits */
    let child = [nj.child[nn].child[0], nj.child[nn].child[1]];
    for i in 0..2 {
        let l = &tophits.top_hits_lists[child[i] as usize];
        assert!(!l.hits.is_empty() && l.n_hits > 0);
    }
    let n0 = tophits.top_hits_lists[child[0] as usize].n_hits as usize;
    let n1 = tophits.top_hits_lists[child[1] as usize].n_hits as usize;
    let n_combined = n0 + n1;
    let mut combined_list = vec![BestHit::default(); n_combined];
    hits_to_best_hits(&tophits.top_hits_lists[child[0] as usize].hits[..n0], child[0], &mut combined_list[..n0]);
    hits_to_best_hits(&tophits.top_hits_lists[child[1] as usize].hits[..n1], child[1], &mut combined_list[n0..]);
    let mut n_unique: i32 = 0;
    /* UniqueBestHits() replaces children (used in the calls to HitsToBestHits)
    with active ancestors, so all distances & criteria will be recomputed */
    let mut unique_list = unique_best_hits(nj, n_active, &mut combined_list, &mut n_unique);
    drop(combined_list);

    /* Forget the top-hit lists of the joined nodes */
    for i in 0..2 {
        let l = &mut tophits.top_hits_lists[child[i] as usize];
        l.hits = Vec::new();
        l.n_hits = 0;
    }

    /* Use the average age, rounded up, by 1 Versions 2.0 and earlier
    used the maximum age, which leads to more refreshes without
    improving the accuracy of the NJ phase. Intuitively, if one of
    them was just refreshed then another refresh is unlikely to help. */
    let age0 = tophits.top_hits_lists[child[0] as usize].age;
    let age1 = tophits.top_hits_lists[child[1] as usize].age;
    tophits.top_hits_lists[nn].age = (age0 + age1 + 1) / 2 + 1;

    /* If top hit ages always match (perfectly balanced), then a
    limit of log2(m) would mean a refresh after m joins, which is about what we want. */
    let tophit_age_limit = 1.max((0.5 + (tophits.m as f64).ln() / 2.0f64.ln()) as i32);

    /* Either use the merged list as candidate top hits, or
    move from 2nd level to 1st level, or do a refresh
    UniqueBestHits eliminates hits to self, so if nUnique==nActive-1,
    we've already done the exhaustive search.

    Either way, we set tophits, visible(newnode), update visible of its top hits,
    and modify topvisible: if we do a refresh, then we reset it, otherwise we update */
    let hit_source0 = tophits.top_hits_lists[child[0] as usize].hit_source;
    let hit_source1 = tophits.top_hits_lists[child[1] as usize].hit_source;
    let new_age = tophits.top_hits_lists[nn].age;
    let mut b_second_level = hit_source0 >= 0 && hit_source1 >= 0;
    let mut b_use_unique = n_unique == n_active - 1
        || (new_age <= tophit_age_limit
            && n_unique >= (if b_second_level {
                (0.5 + o.tophits2_refresh * tophits.q as f64) as i32
            } else {
                (0.5 + tophits.m as f64 * o.tophits_refresh) as i32
            }));
    if b_use_unique && o.verbose > 2 {
        eprint!("Top hits for {} from combined {} nActive={} tophitsage {} {}\n",
                newnode, n_unique, n_active, new_age, if b_second_level { "2ndlevel" } else { "1stlevel" });
    }

    if !b_use_unique && b_second_level && new_age <= tophit_age_limit {
        let mut source = active_ancestor(nj, hit_source0);
        if source == newnode {
            source = active_ancestor(nj, hit_source1);
        }
        /* In parallel mode, it is possible that we would select a node as the
        hit-source and then over-write that top hit with a short list.
        So we need this sanity check. */
        if source != newnode && source >= 0 && tophits.top_hits_lists[source as usize].hit_source < 0 {
            /* switch from 2nd-level to 1st-level top hits -- compute top hits list
            of node from what we have so far plus the active source plus its top hits */
            let su = source as usize;
            assert!(tophits.top_hits_lists[su].hit_source < 0);
            assert!(tophits.top_hits_lists[su].n_hits > 0);
            let src_n_hits = tophits.top_hits_lists[su].n_hits as usize;
            let n_merge = 1 + src_n_hits + n_unique as usize;
            let mut merge_list = vec![BestHit::default(); n_merge];
            merge_list[..n_unique as usize].copy_from_slice(&unique_list[..n_unique as usize]);

            let mut i_merge = n_unique as usize;
            merge_list[i_merge].i = newnode;
            merge_list[i_merge].j = source;
            hits_to_best_hits(&tophits.top_hits_lists[su].hits[..src_n_hits], newnode,
                              &mut merge_list[i_merge + 1..i_merge + 1 + src_n_hits]);
            set_dist_criterion_many(nj, n_active, &mut merge_list[i_merge..i_merge + 1 + src_n_hits]);
            i_merge += 1 + src_n_hits;
            assert!(i_merge == n_merge);

            unique_list = unique_best_hits(nj, n_active, &mut merge_list, &mut n_unique);
            drop(merge_list);

            assert!(n_unique > 0);
            b_use_unique = n_unique >= (0.5 + tophits.m as f64 * o.tophits_refresh) as i32;
            b_second_level = false;

            if b_use_unique && o.verbose > 2 {
                eprint!("Top hits for {} from children and source {}'s {} hits, nUnique {}\n",
                        newnode, source, tophits.top_hits_lists[su].n_hits, n_unique);
            }
        }
    }

    if b_use_unique {
        if b_second_level {
            /* pick arbitrarily */
            tophits.top_hits_lists[nn].hit_source = hit_source0;
        }
        let n_save = n_unique.min(if b_second_level { tophits.q } else { tophits.m });
        assert!(n_save > 0);
        if o.verbose > 2 {
            eprint!("Combined {} ops so far {}\n", n_unique, counters::get(&PROFILE_OPS) - start_profile_ops);
        }
        sort_save_best_hits(newnode, &mut unique_list, n_unique, n_save, tophits);
        assert!(!tophits.top_hits_lists[nn].hits.is_empty()); /* set by sort/save */
        tophits.visible[nn] = tophits.top_hits_lists[nn].hits[0];
        let vnew = tophits.visible[nn];
        update_top_visible(nj, n_active, newnode, &vnew, tophits);
        update_visible(nj, n_active, &unique_list[..n_save as usize], tophits);
    } else {
        /* need to refresh: set top hits for node and for its top hits */
        if o.verbose > 2 {
            eprint!("Top hits for {} by refresh ({} unique age {}) nActive={}\n",
                    newnode, n_unique, tophits.top_hits_lists[nn].age, n_active);
        }
        counters::inc(&N_REFRESH_TOP_HITS);
        tophits.top_hits_lists[nn].age = 0;

        /* ensure all out-distances are up to date ahead of time
        to avoid any data overwriting issues. */
        if !o.fastest && crate::accel::fast_paths() && crate::pool::n_threads() > 1 && o.verbose <= 3 {
            refresh_out_distances_par(nj, n_active);
        }
        for i_node in 0..nj.maxnode {
            if nj.parent[i_node as usize] < 0 {
                if o.fastest {
                    let mut bh = BestHit { i: i_node, j: i_node, dist: 0.0, ..Default::default() };
                    set_criterion(nj, n_active, &mut bh);
                } else {
                    set_out_distance(nj, i_node, n_active);
                }
            }
        }

        /* exhaustively get the best 2*m hits for newnode, set visible, and save the top m */
        let m = tophits.m;
        let mut allhits = vec![BestHit::default(); nj.maxnode as usize];
        assert!(2 * m <= nj.maxnode);
        let mut bh = BestHit::default();
        set_best_hit(newnode, nj, n_active, &mut bh, Some(&mut allhits[..]));
        c_qsort(&mut allhits, &compare_hits_by_criterion);
        let maxnode = nj.maxnode;
        sort_save_best_hits(newnode, &mut allhits, maxnode, m, tophits);

        /* Do not need to call UpdateVisible because we set visible below */

        /* And use the top 2*m entries to expand other best-hit lists, but only for top m */
        for i_hit in 0..m as usize {
            if allhits[i_hit].i < 0 {
                continue;
            }
            let i_node = allhits[i_hit].j;
            assert!(i_node >= 0);
            if nj.parent[i_node as usize] >= 0 {
                continue;
            }
            let iu = i_node as usize;
            let n_hits_old = tophits.top_hits_lists[iu].n_hits;
            assert!(n_hits_old <= m);
            tophits.top_hits_lists[iu].age = 0;

            /* Merge: old hits into 0->nHitsOld and hits from iNode above that */
            let mut both_list = vec![BestHit::default(); (3 * m) as usize];
            hits_to_best_hits(&tophits.top_hits_lists[iu].hits[..n_hits_old as usize], i_node,
                              &mut both_list[..n_hits_old as usize]); /* does not compute criterion */
            for i in 0..n_hits_old as usize {
                set_criterion(nj, n_active, &mut both_list[i]);
            }
            if n_active <= 2 * m {
                tophits.top_hits_lists[iu].hit_source = -1; /* abandon the 2nd-level top-hits heuristic */
            }
            let n_new_hits = if tophits.top_hits_lists[iu].hit_source >= 0 { tophits.q } else { m };
            assert!(n_new_hits > 0);

            let n_old = n_hits_old as usize;
            let n_xfer = (2 * n_new_hits) as usize;
            transfer_best_hits(nj, n_active, i_node, &allhits[..n_xfer],
                               &mut both_list[n_old..n_old + n_xfer],
                               false); /* rely on UniqueBestHits to update dist and/or criterion */
            let mut n_unique2: i32 = 0;
            let mut unique_list2 = unique_best_hits(nj, n_active, &mut both_list[..n_old + n_xfer], &mut n_unique2);
            assert!(n_unique2 > 0);
            drop(both_list);

            /* Note this will overwrite l, but we saved nHitsOld */
            sort_save_best_hits(i_node, &mut unique_list2, n_unique2, n_new_hits, tophits);
            /* will update topvisible below */
            tophits.visible[iu] = tophits.top_hits_lists[iu].hits[0];
        }

        reset_top_visible(nj, n_active, tophits); /* outside of the parallel phase */
    }
    drop(unique_list);
    if o.verbose > 2 {
        let l_new = &tophits.top_hits_lists[nn];
        let mut s = format!("New top-hit list for {} profile-ops {} (out-ops {}): source {} age {} members ",
                            newnode,
                            counters::get(&PROFILE_OPS) - start_profile_ops,
                            counters::get(&OUTPROFILE_OPS) - start_out_profile_ops,
                            l_new.hit_source, l_new.age);
        for i in 0..l_new.n_hits as usize {
            s.push_str(&format!(" {}", l_new.hits[i].j));
        }
        s.push('\n');
        eprint!("{}", s);
    }
}

/// nTopHits == tophits_node.len()
pub fn update_visible(nj: &mut Nj, n_active: i32, tophits_node: &[BestHit], tophits: &mut TopHits) {
    for hit in tophits_node.iter() {
        if hit.i < 0 {
            continue; /* possible empty entries */
        }
        assert!(nj.parent[hit.i as usize] < 0);
        assert!(hit.j >= 0 && nj.parent[hit.j as usize] < 0);
        let mut visible = BestHit::default();
        let b_success = get_visible(nj, n_active, tophits, hit.j, &mut visible);
        if !b_success || hit.criterion < visible.criterion {
            if b_success {
                counters::inc(&N_VISIBLE_UPDATE);
            }
            let ju = hit.j as usize;
            tophits.visible[ju].j = hit.i;
            tophits.visible[ju].dist = hit.dist;
            let v = tophits.visible[ju];
            update_top_visible(nj, n_active, hit.j, &v, tophits);
            if opts().verbose > 5 {
                eprint!("NewVisible {} {} {}\n", hit.j, v.j, cf(v.dist, 6));
            }
        }
    } /* end loop over hits */
}

/// Update the top-visible list to perhaps include visible[iNode].
/// `hit` is a copy of tophits.visible[i_in] (C passes a pointer into tophits->visible,
/// which this function does not modify).
/// NOTE: takes `&mut Nj` (stub had `&Nj`): GetVisible/SetCriterion may refresh stale out-distances.
pub fn update_top_visible(nj: &mut Nj, n_active: i32, i_in: i32, hit: &Hit, tophits: &mut TopHits) {
    let o = opts();
    let mut b_in = false; /* placed in the list */

    /* First, if the list is not full, put it in somewhere */
    let mut i = 0;
    while i < tophits.n_top_visible && !b_in {
        let i_node = tophits.topvisible[i as usize];
        if i_node == i_in {
            /* this node is already in the top hit list */
            b_in = true;
        } else if i_node < 0 || nj.parent[i_node as usize] >= 0 {
            /* found an empty spot */
            b_in = true;
            tophits.topvisible[i as usize] = i_in;
        }
        i += 1;
    }

    let mut i_pos_worst: i32 = -1;
    let mut d_criterion_worst = -1e20;
    if !b_in {
        /* Search for the worst hit */
        let mut i = 0;
        while i < tophits.n_top_visible && !b_in {
            let i_node = tophits.topvisible[i as usize];
            assert!(i_node >= 0 && nj.parent[i_node as usize] < 0 && i_node != i_in);
            let mut visible = BestHit::default();
            if !get_visible(nj, n_active, tophits, i_node, &mut visible) {
                /* found an empty spot */
                tophits.topvisible[i as usize] = i_in;
                b_in = true;
            } else if visible.i == hit.j && visible.j == i_in {
                /* the reverse hit is already in the top hit list */
                b_in = true;
            } else if visible.criterion >= d_criterion_worst {
                i_pos_worst = i;
                d_criterion_worst = visible.criterion;
            }
            i += 1;
        }
    }

    if !b_in && i_pos_worst >= 0 {
        let mut visible = hit_to_best_hit(i_in, *hit);
        set_criterion(nj, n_active, &mut visible);
        if visible.criterion < d_criterion_worst {
            if o.verbose > 2 {
                let i_old = tophits.topvisible[i_pos_worst as usize];
                eprint!("TopVisible replace {}=>{} with {}=>{}\n",
                        i_old, tophits.visible[i_old as usize].j, visible.i, visible.j);
            }
            tophits.topvisible[i_pos_worst as usize] = i_in;
        }
    }

    if o.verbose > 2 {
        let mut s = String::from("Updated TopVisible: ");
        for i in 0..tophits.n_top_visible as usize {
            let i_node = tophits.topvisible[i];
            if i_node >= 0 && nj.parent[i_node as usize] < 0 {
                let mut bh = hit_to_best_hit(i_node, tophits.visible[i_node as usize]);
                set_dist_criterion(nj, n_active, &mut bh);
                s.push_str(&format!(" {}=>{}:{}", bh.i, bh.j, cf(bh.criterion, 4)));
            }
        }
        s.push('\n');
        eprint!("{}", s);
    }
}

/// Recompute the topvisible list
pub fn reset_top_visible(nj: &mut Nj, n_active: i32, tophits: &mut TopHits) {
    let o = opts();
    let mut visible_sorted: Vec<BestHit> = Vec::with_capacity(n_active as usize);
    for i_node in 0..nj.maxnode {
        /* skip joins involving stale nodes */
        if nj.parent[i_node as usize] >= 0 {
            continue;
        }
        let mut v = BestHit::default();
        if get_visible(nj, n_active, tophits, i_node, &mut v) {
            assert!((visible_sorted.len() as i32) < n_active);
            visible_sorted.push(v);
        }
    }
    assert!(!visible_sorted.is_empty());
    let n_visible = visible_sorted.len();

    c_qsort(&mut visible_sorted, &compare_hits_by_criterion);

    /* Only keep the top m items, and try to avoid duplicating i->j with j->i
    Note that visible(i) -> j does not necessarily imply visible(j) -> i,
    so we store what the pairing was (or -1 for not used yet) */
    let mut in_top_visible: Vec<i32> = vec![-1; nj.maxnodes as usize];

    if o.verbose > 2 {
        eprint!("top-hit search: nActive {} nVisible {} considering up to {} items\n",
                n_active, n_visible, tophits.m);
    }

    /* save the sorted indices in topvisible */
    let mut i_save: i32 = 0;
    let mut i = 0;
    while i < n_visible && i_save < tophits.n_top_visible {
        let v = &visible_sorted[i];
        if in_top_visible[v.i as usize] != v.j {
            /* not seen already */
            tophits.topvisible[i_save as usize] = v.i;
            i_save += 1;
            in_top_visible[v.i as usize] = v.j;
            in_top_visible[v.j as usize] = v.i;
        }
        i += 1;
    }
    while i_save < tophits.n_top_visible {
        tophits.topvisible[i_save as usize] = -1;
        i_save += 1;
    }
    tophits.topvisible_age = 0;
    if o.verbose > 2 {
        let mut s = String::from("Reset TopVisible: ");
        for i in 0..tophits.n_top_visible as usize {
            let i_node = tophits.topvisible[i];
            if i_node < 0 {
                break;
            }
            s.push_str(&format!(" {}=>{}", i_node, tophits.visible[i_node as usize].j));
        }
        s.push('\n');
        eprint!("{}", s);
    }
}

/// Find best hit to do in O(N*log(N) + m*L*log(N)) time, by copying and sorting the visible
/// list, updating out-distances for the top (up to m) candidates, selecting the best hit;
/// if !fastest then local hill-climbing for a better join, using best-hit lists only.
pub fn top_hit_nj_search(nj: &mut Nj, n_active: i32, tophits: &mut TopHits, join: &mut BestHit) {
    let o = opts();
    /* first, do we have at least m/2 candidates in topvisible?
    And remember the best one */
    let mut n_candidate = 0;
    let mut i_node_best_candidate: i32 = -1;
    let mut d_best_criterion = 1e20;

    for i in 0..tophits.n_top_visible as usize {
        let i_node = tophits.topvisible[i];
        let mut visible = BestHit::default();
        if get_visible(nj, n_active, tophits, i_node, &mut visible) {
            n_candidate += 1;
            if i_node_best_candidate < 0 || visible.criterion < d_best_criterion {
                i_node_best_candidate = i_node;
                d_best_criterion = visible.criterion;
            }
        }
    }

    tophits.topvisible_age += 1;
    /* Note we may have only nActive/2 joins b/c we try to store them once */
    if 2 * tophits.topvisible_age > tophits.m
        || (3 * n_candidate < tophits.n_top_visible && 3 * n_candidate < n_active)
    {
        /* recompute top visible */
        if o.verbose > 2 {
            eprint!("Resetting the top-visible list at nActive={}\n", n_active);
        }

        /* If age is low, then our visible set is becoming too sparse, because we have
        recently recomputed the top visible subset. This is very rare but can happen
        with -fastest. A quick-and-dirty solution is to walk up
        the parents to get additional entries in top hit lists. To ensure that the
        visible set becomes full, pick an arbitrary node if walking up terminates at self. */
        if tophits.topvisible_age <= 2 {
            if o.verbose > 2 {
                eprint!("Expanding visible set by walking up to active nodes at nActive={}\n", n_active);
            }
            for i_node in 0..nj.maxnode {
                if nj.parent[i_node as usize] >= 0 {
                    continue;
                }
                let vj = tophits.visible[i_node as usize].j;
                let mut newj = active_ancestor(nj, vj);
                if newj >= 0 && newj != vj {
                    if newj == i_node {
                        /* pick arbitrarily */
                        newj = 0;
                        while nj.parent[newj as usize] >= 0 || newj == i_node {
                            newj += 1;
                        }
                    }
                    assert!(newj >= 0 && newj < nj.maxnodes && newj != i_node && nj.parent[newj as usize] < 0);

                    /* Set v to point to newj */
                    let mut bh = BestHit { i: i_node, j: newj, weight: -1e20, dist: -1e20, criterion: -1e20 };
                    set_dist_criterion(nj, n_active, &mut bh);
                    let v = &mut tophits.visible[i_node as usize];
                    v.j = newj;
                    v.dist = bh.dist;
                }
            }
        }
        reset_top_visible(nj, n_active, tophits);
        /* and recurse to try again */
        top_hit_nj_search(nj, n_active, tophits, join);
        return;
    }
    if o.verbose > 2 {
        eprint!("Top-visible list size {} (nActive {} m {})\n", n_candidate, n_active, tophits.m);
    }
    assert!(i_node_best_candidate >= 0 && nj.parent[i_node_best_candidate as usize] < 0);
    let b_success = get_visible(nj, n_active, tophits, i_node_best_candidate, join);
    assert!(b_success);
    assert!(join.i >= 0 && nj.parent[join.i as usize] < 0);
    assert!(join.j >= 0 && nj.parent[join.j as usize] < 0);

    if o.fastest {
        return;
    }

    loop {
        let mut changed = false;

        let mut best_i = BestHit::default();
        get_best_from_top_hits(join.i, nj, n_active, tophits, &mut best_i);
        assert!(best_i.i == join.i);
        if best_i.j != join.j && best_i.criterion < join.criterion {
            changed = true;
            if o.verbose > 2 {
                eprint!("BetterI\t{}\t{}\t{}\t{}\t{}\t{}\n", join.i, join.j, best_i.i, best_i.j,
                        cf(join.criterion, 6), cf(best_i.criterion, 6));
            }
            *join = best_i;
        }

        let mut best_j = BestHit::default();
        get_best_from_top_hits(join.j, nj, n_active, tophits, &mut best_j);
        assert!(best_j.i == join.j);
        if best_j.j != join.i && best_j.criterion < join.criterion {
            changed = true;
            if o.verbose > 2 {
                eprint!("BetterJ\t{}\t{}\t{}\t{}\t{}\t{}\n", join.i, join.j, best_j.i, best_j.j,
                        cf(join.criterion, 6), cf(best_j.criterion, 6));
            }
            *join = best_j;
        }
        if changed {
            counters::inc(&N_HILL_BETTER);
        }
        if !changed {
            break;
        }
    }
}

/// Must reproduce glibc 2.39 qsort (stable mergesort); used via c_qsort (exact msort replica)
pub fn compare_hits_by_criterion(a: &BestHit, b: &BestHit) -> Ordering {
    if a.criterion < b.criterion {
        return Ordering::Less;
    }
    if a.criterion > b.criterion {
        return Ordering::Greater;
    }
    Ordering::Equal
}

pub fn compare_hits_by_ij(a: &BestHit, b: &BestHit) -> Ordering {
    if a.i != b.i { (a.i - b.i).cmp(&0) } else { (a.j - b.j).cmp(&0) }
}

/// Puts into `v[..k]` exactly what the stable sort by criterion (`c_qsort`) puts there,
/// in the same order; `v[k..]` is left in unspecified order. The stable merge sort orders
/// ties by position, so it equals a sort by (criterion, position) when no criterion is NaN.
fn stable_sort_prefix(v: &mut [BestHit], k: usize) {
    if v.len() <= 2 * k.max(16) || v.iter().any(|h| h.criterion.is_nan()) {
        c_qsort(v, &compare_hits_by_criterion);
        return;
    }
    let key = |a: &(f64, u32), b: &(f64, u32)| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1));
    let mut keys: Vec<(f64, u32)> = v.iter().enumerate().map(|(i, h)| (h.criterion, i as u32)).collect();
    keys.select_nth_unstable_by(k - 1, key);
    keys[..k].sort_unstable_by(key);
    let mut taken = vec![false; v.len()];
    let mut out: Vec<BestHit> = Vec::with_capacity(v.len());
    for &(_, i) in &keys[..k] {
        out.push(v[i as usize]);
        taken[i as usize] = true;
    }
    out.extend(v.iter().zip(&taken).filter(|(_, &t)| !t).map(|(h, _)| *h));
    v.copy_from_slice(&out);
}

/// `sort_save_best_hits` for callers that read only `besthits[..k_sorted]` afterwards.
pub fn sort_save_best_hits_prefix(i_node: i32, besthits: &mut [BestHit], n_in: i32, n_out: i32, k_sorted: usize,
                                  tophits: &mut TopHits) {
    let n_in_u = n_in as usize;
    stable_sort_prefix(&mut besthits[..n_in_u], k_sorted.min(n_in_u));
    if !save_sorted_hits(i_node, &besthits[..k_sorted.min(n_in_u)], n_in_u, n_out, tophits) {
        /* needed more than the sorted prefix: sort everything (same order) */
        c_qsort(&mut besthits[..n_in_u], &compare_hits_by_criterion);
        assert!(save_sorted_hits(i_node, besthits, n_in_u, n_out, tophits));
    }
}

pub fn sort_save_best_hits(i_node: i32, besthits: &mut [BestHit], n_in: i32, n_out: i32, tophits: &mut TopHits) {
    assert!(n_in > 0);
    assert!(n_out > 0);
    let n_in_u = n_in as usize;
    c_qsort(&mut besthits[..n_in_u], &compare_hits_by_criterion);
    assert!(save_sorted_hits(i_node, &besthits[..n_in_u], n_in_u, n_out, tophits));
}

/// The saving half of SortSaveBestHits over the sorted `sorted` (a prefix of the n_in
/// sorted hits). Returns false, saving nothing, if the prefix ran out before n_out saves
/// while more hits remain.
fn save_sorted_hits(i_node: i32, sorted: &[BestHit], n_in_u: usize, n_out: i32, tophits: &mut TopHits) -> bool {
    assert!(n_out > 0);
    let besthits = sorted;
    let lim = sorted.len();

    /* First count how many we will save
    Not sure if removing duplicates is actually necessary. */
    let mut n_save: i32 = 0;
    let mut j_last: i32 = -1;
    let mut i_best = 0;
    while i_best < lim && n_save < n_out {
        if besthits[i_best].i < 0 {
            i_best += 1;
            continue;
        }
        assert!(besthits[i_best].i == i_node);
        let j = besthits[i_best].j;
        if j != i_node && j != j_last && j >= 0 {
            n_save += 1;
            j_last = j;
        }
        i_best += 1;
    }

    if n_save < n_out && lim < n_in_u {
        return false;
    }
    assert!(n_save > 0);

    let l = &mut tophits.top_hits_lists[i_node as usize];
    let mut hits: Vec<Hit> = Vec::with_capacity(n_save as usize);
    j_last = -1;
    let mut i_best = 0;
    while i_best < lim && (hits.len() as i32) < n_save {
        let j = besthits[i_best].j;
        if j != i_node && j != j_last && j >= 0 {
            hits.push(Hit { j, dist: besthits[i_best].dist });
            j_last = j;
        }
        i_best += 1;
    }
    assert!(hits.len() as i32 == n_save);
    l.hits = hits;
    l.n_hits = n_save;
    true
}

/// nOldHits == oldhits.len(); newhits must hold at least that many entries
pub fn transfer_best_hits(nj: &mut Nj, n_active: i32, i_node: i32, oldhits: &[BestHit], newhits: &mut [BestHit], update_distance: bool) {
    assert!(i_node >= 0);
    assert!(nj.parent[i_node as usize] < 0);
    assert!(newhits.len() >= oldhits.len());

    for (old, new) in oldhits.iter().zip(newhits.iter_mut()) {
        new.i = i_node;
        new.j = active_ancestor(nj, old.j);
        new.dist = old.dist; /* may get reset below */
        new.weight = old.weight;
        new.criterion = old.criterion;

        if new.j < 0 || new.j == i_node {
            new.weight = 0.0;
            new.dist = -1e20;
            new.criterion = 1e20;
        } else if new.i != old.i || new.j != old.j {
            if update_distance {
                set_dist_criterion(nj, n_active, new);
            } else {
                new.dist = -1e20;
                new.criterion = 1e20;
            }
        } else if update_distance {
            set_criterion(nj, n_active, new);
        } else {
            new.criterion = 1e20; /* leave dist alone */
        }
    }
}

/// nHits == hits.len()
pub fn hits_to_best_hits(hits: &[Hit], i_node: i32, newhits: &mut [BestHit]) {
    for (i, hit) in hits.iter().enumerate() {
        newhits[i] = hit_to_best_hit(i_node, *hit);
    }
}

pub fn hit_to_best_hit(i: i32, hit: Hit) -> BestHit {
    BestHit { i, j: hit.j, dist: hit.dist, criterion: 1e20, weight: -1.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msort_matches_stable_sort() {
        let _g = crate::opts::test_guard();
        let mut v: Vec<(i32, i32)> = (0..257).map(|k| ((k * 37) % 11, k)).collect();
        let mut w = v.clone();
        c_qsort(&mut v, &|a: &(i32, i32), b: &(i32, i32)| a.0.cmp(&b.0));
        w.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(v, w);
    }

    #[test]
    fn ij_order() {
        let _g = crate::opts::test_guard();
        let a = BestHit { i: 1, j: 5, ..Default::default() };
        let b = BestHit { i: 1, j: 3, ..Default::default() };
        assert_eq!(compare_hits_by_ij(&a, &b), Ordering::Greater);
    }
}
