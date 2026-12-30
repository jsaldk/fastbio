//! Minimum-evolution and ML NNIs, SPR moves, branch lengths, support values.
//! (FastTree.c 6253-7500 NNI..SHSupport)
//! OWNER: agent F
use crate::io::{print_nj_internal, progress_report};
use crate::mathx::knuth_rand;
use crate::ml::{choose_nni, ml_quartet_log_lk, ml_quartet_nni, ml_quartet_optimize, posterior_profile, tree_length,
                tree_log_lk};
use crate::opts::{counters, opts};
use crate::profile::{average_profile, corrected_pair_distances, log_correct, profile_dist, profile_dist_piece,
                     quartet_constraint_penalties, quartet_constraint_penalties_piece, split_violates_constraint};
use crate::tree::{delete_up_profile, free_up_profiles, get_up_profile, init_traversal, root_siblings, setup_abcd,
                  sibling, skip_traversal_into, traverse_postorder, up_profiles};
use crate::types::*;

const ABVSCD: usize = Nni::ABvsCD as usize;
const ACVSBD: usize = Nni::ACvsBD as usize;
const ADVSBC: usize = Nni::ADvsBC as usize;

/// Per-node SPR average_profile memo (active only inside `spr()` for balanced ME).
/// Stores up to 64 `(p1.id, p2.id, bw_bits) -> ProfileRef` entries per SPR pivot
/// node so unwound swaps and repeated up-profile builds hit in O(1) while preserving
/// bit-identical profiles and exact operation counters.
const SPR_CACHE_CAP: usize = 64;

struct SprAvgCache {
    active: bool,
    next: usize,
    entries: Vec<((u64, u64, u64), ProfileRef)>,
}

impl SprAvgCache {
    const fn new() -> Self {
        SprAvgCache { active: false, next: 0, entries: Vec::new() }
    }

    fn lookup(&self, key: (u64, u64, u64)) -> Option<ProfileRef> {
        if !self.active {
            return None;
        }
        for (k, p) in self.entries.iter().rev() {
            if *k == key {
                return Some(p.clone());
            }
        }
        None
    }

    fn insert(&mut self, key: (u64, u64, u64), p: ProfileRef) {
        if !self.active {
            return;
        }
        for (k, slot) in self.entries.iter_mut() {
            if *k == key {
                *slot = p;
                return;
            }
        }
        if self.entries.len() < SPR_CACHE_CAP {
            self.entries.push((key, p));
        } else {
            self.entries[self.next] = (key, p);
            self.next = (self.next + 1) % SPR_CACHE_CAP;
        }
    }
}

thread_local! {
    static SPR_AVG_CACHE: std::cell::RefCell<SprAvgCache> = const { std::cell::RefCell::new(SprAvgCache::new()) };
}

struct SprAvgScope(bool);

impl SprAvgScope {
    fn enter(enable: bool) -> Self {
        if enable {
            SPR_AVG_CACHE.with(|c| {
                let mut c = c.borrow_mut();
                c.entries.clear();
                c.next = 0;
                c.active = true;
            });
        }
        SprAvgScope(enable)
    }
}

impl Drop for SprAvgScope {
    fn drop(&mut self) {
        if self.0 {
            SPR_AVG_CACHE.with(|c| {
                let mut c = c.borrow_mut();
                c.active = false;
                c.entries.clear();
                c.next = 0;
            });
        }
    }
}

#[inline]
fn count_avg_hit(p: &Profile, n_pos: i32) {
    counters::add(&counters::N_PROFILE_FREQ_ALLOC, p.n_vectors as i64);
    counters::add(&counters::N_PROFILE_FREQ_AVOID, (n_pos - p.n_vectors) as i64);
    counters::inc(&counters::PROFILE_AVG_OPS);
}

#[inline]
pub(crate) fn average_profile_memo(p1: &Profile, p2: &Profile, n_pos: i32, n_constraints: i32,
                                   dmat: Option<&DistanceMatrix>, weight1: f64) -> ProfileRef {
    let bw = if weight1 < 0.0 { 0.5 } else { weight1 };
    let key = (p1.id, p2.id, bw.to_bits());
    if p1.id != 0 && p2.id != 0 {
        if let Some(hit) = SPR_AVG_CACHE.with(|c| c.borrow().lookup(key)) {
            count_avg_hit(&hit, n_pos);
            return hit;
        }
    }
    let out = average_profile(p1, p2, n_pos, n_constraints, dmat, weight1);
    if p1.id != 0 && p2.id != 0 {
        SPR_AVG_CACHE.with(|c| c.borrow_mut().insert(key, out.clone()));
    }
    out
}

/// Borrow the 4 Arc'd profiles filled in by setup_abcd.
#[inline]
fn refs4(p: &[Option<ProfileRef>; 4]) -> [&Profile; 4] {
    [
        p[0].as_deref().expect("missing profile A"),
        p[1].as_deref().expect("missing profile B"),
        p[2].as_deref().expect("missing profile C"),
        p[3].as_deref().expect("missing profile D"),
    ]
}

#[inline]
fn empty4() -> [Option<ProfileRef>; 4] {
    [None, None, None, None]
}

/// Frequency vector at position i (C GET_FREQ macro); advances *iv when used.
#[inline]
fn get_freq<'a>(p: &'a Profile, i: usize, iv: &mut usize, n_codes: usize) -> Option<&'a [f64]> {
    if p.weights[i] > 0.0 && p.codes[i] == NOCODE {
        let s = &p.vectors[n_codes * *iv..n_codes * (*iv + 1)];
        *iv += 1;
        Some(s)
    } else {
        None
    }
}

/* For each non-root node N, with children A,B, sibling C, and uncle D,
   we compare the current topology AB|CD to the alternate topologies
   AC|BD and AD|BC, by using the 4 relevant profiles.

   If useML is true, it uses quartet maximum likelihood, and it
   updates branch lengths as it goes.

   If useML is false, it uses the minimum-evolution criterion with
   log-corrected distances on profiles.  (If logdist is false, then
   the log correction is not done.) If useML is false, then NNI()
   does NOT modify the branch lengths.

   Regardless of whether it changes the topology, it recomputes the
   profile for the node, using the pairwise distances and BIONJ-like
   weightings (if bionj is set). When we change the parent's profile,
   this alters the uncle's up-profile, so we remove that. Finally, if
   the topology has changed, we remove the up-profiles of the nodes.

   If we do an NNI during post-order traversal, the result is a bit
   tricky: the profile of N may be slightly stale; this is corrected
   on the next round of NNIs.
*/
pub fn nni(nj: &mut Nj, i_round: i32, n_rounds: i32, use_ml: bool, stats: &mut [NniStats],
           max_delta_criterion: &mut f64) -> i32 {
    let o = opts();
    let support_threshold = if use_ml { o.tree_log_lk_delta } else { o.me_min_delta };
    *max_delta_criterion = 0.0;
    let mut n_nni_this_round = 0i32;

    if nj.n_seq <= 3 {
        return 0; /* nothing to do */
    }
    if o.verbose > 2 {
        eprintln!("Beginning round {} of NNIs with ml? {}", i_round, if use_ml { 1 } else { 0 });
        print_nj_internal(&mut std::io::stderr(), nj, use_ml && i_round > 0);
    }
    /* For each node the upProfile or NULL */
    let mut up = up_profiles(nj);

    let mut traversal = init_traversal(nj);

    /* Identify nodes we can skip traversing into */
    if o.fast_nni {
        for node in 0..nj.maxnode {
            let s = stats[node as usize];
            if node != nj.root
                && node >= nj.n_seq
                && s.age >= 2
                && s.subtree_age >= 2
                && s.support > support_threshold
            {
                let mut node_abcd = [0i32; 4];
                setup_abcd(nj, node, None, None, &mut node_abcd, use_ml);
                let mut i = 0;
                while i < 4 {
                    let si = stats[node_abcd[i] as usize];
                    if si.age == 0 && si.support > support_threshold {
                        break;
                    }
                    i += 1;
                }
                if i == 4 {
                    skip_traversal_into(node, &mut traversal);
                    if o.verbose > 2 {
                        eprintln!("Skipping subtree at {}: child {} {} parent {} age {} subtreeAge {} support {:.3}",
                                  node, node_abcd[0], node_abcd[1], nj.parent[node as usize],
                                  s.age, s.subtree_age, s.support);
                    }
                }
            }
        }
    }

    let mut i_done = 0i32;
    let mut b_up = false;
    let mut node = nj.root;
    loop {
        node = traverse_postorder(node, nj, &mut traversal, Some(&mut b_up));
        if node < 0 {
            break;
        }
        if node < nj.n_seq || node == nj.root {
            continue; /* nothing to do for leaves or root */
        }
        if b_up {
            if o.verbose > 2 {
                eprintln!("Going up back to node {}", node);
            }
            /* No longer needed */
            for i in 0..nj.child[node as usize].n_child as usize {
                let c = nj.child[node as usize].child[i];
                delete_up_profile(&mut up, nj, c);
            }
            delete_up_profile(&mut up, nj, node);
            recompute_profile(nj, &mut up, node, use_ml);
            continue;
        }
        if i_done % 100 == 0 {
            let mut buf = format!("{} NNI round %d of %d, %d of %d splits", if use_ml { "ML" } else { "ME" });
            if i_done > 0 {
                buf.push_str(&format!(", {} changes", n_nni_this_round));
            }
            if n_nni_this_round > 0 {
                buf.push_str(&format!(" (max delta {:.3})", *max_delta_criterion));
            }
            progress_report(&buf, (i_round + 1) as i64, n_rounds as i64, (i_done + 1) as i64,
                            (nj.maxnode - nj.n_seq) as i64);
        }
        i_done += 1;

        let mut profs = empty4();
        let mut node_abcd = [0i32; 4];
        /* Note -- during the first round of ML NNIs, we use the min-evo-based branch lengths,
        which may be suboptimal */
        setup_abcd(nj, node, Some(&mut profs), Some(&mut up), &mut node_abcd, use_ml);

        /* Given our 4 profiles, consider doing a swap */
        let node_a = node_abcd[0];
        let node_b = node_abcd[1];
        let node_c = node_abcd[2];
        let node_d = node_abcd[3];

        let choice: Nni;

        if o.verbose > 2 {
            eprintln!("Considering NNI around {}: Swap A={} B={} C={} D=up({}) or parent {}",
                      node, node_a, node_b, node_c, node_d, nj.parent[node as usize]);
        }
        if o.verbose > 3 && use_ml {
            let mut len = [nj.branchlength[node_a as usize], nj.branchlength[node_b as usize],
                           nj.branchlength[node_c as usize], nj.branchlength[node_d as usize],
                           nj.branchlength[node as usize]];
            for l in len.iter_mut() {
                if *l < ML_MIN_BRANCH_LENGTH {
                    *l = ML_MIN_BRANCH_LENGTH;
                }
            }
            let p = refs4(&profs);
            eprintln!("Starting quartet likelihood {:.3} len {:.3} {:.3} {:.3} {:.3} {:.3}",
                      ml_quartet_log_lk(p[0], p[1], p[2], p[3], nj.n_pos, nj.transmat.as_deref(), &nj.rates,
                                        &len, None),
                      len[0], len[1], len[2], len[3], len[4]);
        }

        let mut newlength = [0.0f64; 5];
        let mut criteria = [0.0f64; 3];
        {
            let p = refs4(&profs);
            if use_ml {
                for i in 0..4 {
                    newlength[i] = nj.branchlength[node_abcd[i] as usize];
                }
                newlength[4] = nj.branchlength[node as usize];
                let b_fast = o.ml_accuracy < 2 && stats[node as usize].age > 0;
                choice = ml_quartet_nni(p, nj.transmat.as_deref(), &nj.rates, nj.n_pos, nj.n_constraints,
                                        &mut criteria, &mut newlength, b_fast);
            } else {
                choice = choose_nni(p, nj.distance_matrix.as_ref(), nj.n_pos, nj.n_constraints, &mut criteria);
                /* invert criteria so that higher is better, as in ML case, to simplify code below */
                for c in criteria.iter_mut() {
                    *c = -*c;
                }
            }
        }
        drop(profs);

        if choice == Nni::ACvsBD {
            /* swap B and C */
            replace_child(nj, node, node_b, node_c);
            let parent = nj.parent[node as usize];
            replace_child(nj, parent, node_c, node_b);
        } else if choice == Nni::ADvsBC {
            /* swap A and C */
            replace_child(nj, node, node_a, node_c);
            let parent = nj.parent[node as usize];
            replace_child(nj, parent, node_c, node_a);
        }

        if use_ml {
            /* update branch length for the internal branch, and of any
            branches that lead to leaves, b/c those will not are not
            the internal branch for NNI and would not otherwise be set. */
            if choice == Nni::ADvsBC {
                /* For ADvsBC, MLQuartetNNI swaps B with D, but we swap A with C */
                let length2 = [newlength[LEN_C], newlength[LEN_D], newlength[LEN_A], newlength[LEN_B],
                               newlength[LEN_I]];
                newlength = length2;
                /* and swap A and C */
                newlength.swap(LEN_A, LEN_C);
            } else if choice == Nni::ACvsBD {
                /* swap B and C */
                newlength.swap(LEN_B, LEN_C);
            }

            nj.branchlength[node as usize] = newlength[LEN_I];
            nj.branchlength[node_a as usize] = newlength[LEN_A];
            nj.branchlength[node_b as usize] = newlength[LEN_B];
            nj.branchlength[node_c as usize] = newlength[LEN_C];
            nj.branchlength[node_d as usize] = newlength[LEN_D];
        }

        let ch = choice as usize;
        if o.verbose > 2 {
            eprintln!("NNI around {}: Swap A={} B={} C={} D=out(C) -- choose {} {} {:.4}",
                      node, node_a, node_b, node_c,
                      match choice { Nni::ACvsBD => "AC|BD", Nni::ABvsCD => "AB|CD", Nni::ADvsBC => "AD|BC" },
                      if use_ml { "delta-loglk" } else { "-deltaLen" },
                      criteria[ch] - criteria[ABVSCD]);
        }
        if o.verbose >= 3 && o.slow && use_ml {
            eprintln!("Old tree lk -- {:.4}", tree_log_lk(nj, None));
        }

        /* update stats, *dMaxDelta, etc. */
        if choice == Nni::ABvsCD {
            stats[node as usize].age += 1;
        } else {
            if use_ml {
                counters::inc(&counters::N_ML_NNI);
            } else {
                counters::inc(&counters::N_NNI);
            }
            n_nni_this_round += 1;
            stats[node as usize].age = 0;
            stats[node_a as usize].age = 0;
            stats[node_b as usize].age = 0;
            stats[node_c as usize].age = 0;
            stats[node_d as usize].age = 0;
        }
        stats[node as usize].delta = criteria[ch] - criteria[ABVSCD]; /* 0 if ABvsCD */
        if stats[node as usize].delta > *max_delta_criterion {
            *max_delta_criterion = stats[node as usize].delta;
        }

        /* support is improvement of score for self over better of alternatives */
        stats[node as usize].support = 1e20;
        for i in 0..3 {
            if ch != i && criteria[ch] - criteria[i] < stats[node as usize].support {
                stats[node as usize].support = criteria[ch] - criteria[i];
            }
        }

        /* subtreeAge is the number of rounds since self or descendent had a significant improvement */
        if stats[node as usize].delta > support_threshold {
            stats[node as usize].subtree_age = 0;
        } else {
            stats[node as usize].subtree_age += 1;
            for i in 0..2 {
                let child = nj.child[node as usize].child[i];
                if stats[node as usize].subtree_age > stats[child as usize].subtree_age {
                    stats[node as usize].subtree_age = stats[child as usize].subtree_age;
                }
            }
        }

        /* update profiles and free up unneeded up-profiles */
        if choice == Nni::ABvsCD {
            /* No longer needed */
            delete_up_profile(&mut up, nj, node_a);
            delete_up_profile(&mut up, nj, node_b);
            delete_up_profile(&mut up, nj, node_c);
            recompute_profile(nj, &mut up, node, use_ml);
            if o.slow && use_ml {
                update_for_nni(nj, node, &mut up, use_ml);
            }
        } else {
            update_for_nni(nj, node, &mut up, use_ml);
        }
        if o.verbose > 2 && o.slow && use_ml {
            /* Note we recomputed profiles back up to root already if slow */
            print_nj_internal(&mut std::io::stderr(), nj, true);
            eprintln!("New tree lk -- {:.4}", tree_log_lk(nj, None));
        }
    } /* end postorder traversal */
    drop(traversal);
    if o.verbose >= 2 {
        let mut n_up = 0;
        for i in 0..nj.maxnodes as usize {
            if up[i].is_some() {
                n_up += 1;
            }
        }
        eprintln!("N up profiles at end of NNI:  {}", n_up);
    }
    free_up_profiles(up, nj);
    n_nni_this_round
}

pub fn init_nni_stats(nj: &Nj) -> Vec<NniStats> {
    const LARGE_AGE: i32 = 1000000;
    let mut stats = vec![NniStats::default(); nj.maxnode as usize];
    for i in 0..nj.maxnode {
        let s = &mut stats[i as usize];
        s.delta = 0.0;
        s.support = 0.0;
        if i == nj.root || i < nj.n_seq {
            s.age = LARGE_AGE;
            s.subtree_age = LARGE_AGE;
        } else {
            s.age = 0;
            s.subtree_age = 0;
        }
    }
    stats
}

/// node = the node to move multiple times; parent = nodeAround, the sibling or parent
/// of node to NNI to start the chain. Returns the number of steps taken.
pub fn find_spr_steps(nj: &mut Nj, node: i32, parent: i32, up: &mut UpProfiles, steps: &mut [SprStep],
                      max_steps: i32, b_first_ac: bool) -> i32 {
    let node_move = node;
    let mut node_around = parent;
    let o = opts();
    let mut i_step = 0i32;
    while i_step < max_steps {
        if nj.child[node_around as usize].n_child != 2 {
            break; /* no further to go */
        }

        /* Consider the NNIs around nodeAround */
        let mut profs = empty4();
        let mut node_abcd = [0i32; 4];
        setup_abcd(nj, node_around, Some(&mut profs), Some(&mut *up), &mut node_abcd, false);
        let mut criteria = [0.0f64; 3];
        let _ = choose_nni(refs4(&profs), nj.distance_matrix.as_ref(), nj.n_pos, nj.n_constraints, &mut criteria);
        drop(profs);

        /* Do & save the swap */
        let step = &mut steps[i_step as usize];
        let ac = if i_step == 0 { b_first_ac } else { criteria[ACVSBD] < criteria[ADVSBC] };
        if ac {
            /* swap B & C to put AC together */
            step.delta_length = criteria[ACVSBD] - criteria[ABVSCD];
            step.nodes[0] = node_abcd[1];
            step.nodes[1] = node_abcd[2];
        } else {
            /* swap AC to put AD together */
            step.delta_length = criteria[ADVSBC] - criteria[ABVSCD];
            step.nodes[0] = node_abcd[0];
            step.nodes[1] = node_abcd[2];
        }
        let step = *step;

        if o.verbose > 3 {
            eprintln!("SPR chain step {} for {} around {} swap {} {} deltaLen {:.5}",
                      i_step + 1, node_around, node_move, step.nodes[0], step.nodes[1], step.delta_length);
            if o.verbose > 4 {
                print_nj_internal(&mut std::io::stderr(), nj, false);
            }
        }
        replace_child(nj, node_around, step.nodes[0], step.nodes[1]);
        let p = nj.parent[node_around as usize];
        replace_child(nj, p, step.nodes[1], step.nodes[0]);
        update_for_nni(nj, node_around, up, false);

        /* set the new nodeAround -- either parent(nodeMove) or sibling(nodeMove) --
        so that it different from current nodeAround */
        let mut new_around = [nj.parent[node_move as usize], sibling(nj, node_move)];
        if nj.parent[node_move as usize] == nj.root {
            root_siblings(nj, node_move, &mut new_around);
        }
        assert!(new_around[0] == node_around || new_around[1] == node_around);
        assert!(new_around[0] != new_around[1]);
        node_around = new_around[if new_around[0] == node_around { 1 } else { 0 }];
        i_step += 1;
    }
    i_step
}

pub fn unwind_spr_step(nj: &mut Nj, step: &SprStep, up: &mut UpProfiles) {
    let mut parents = [0i32; 2];
    for i in 0..2 {
        assert!(step.nodes[i] >= 0 && step.nodes[i] < nj.maxnodes);
        parents[i] = nj.parent[step.nodes[i] as usize];
        assert!(parents[i] >= 0);
    }
    assert!(parents[0] != parents[1]);
    replace_child(nj, parents[0], step.nodes[0], step.nodes[1]);
    replace_child(nj, parents[1], step.nodes[1], step.nodes[0]);
    let i_younger;
    if nj.parent[parents[0] as usize] == parents[1] {
        i_younger = 0;
    } else {
        assert!(nj.parent[parents[1] as usize] == parents[0]);
        i_younger = 1;
    }
    update_for_nni(nj, parents[i_younger], up, false);
}

/// Update the profile of node and its ancestor, and delete nearby out-profiles
pub fn update_for_nni(nj: &mut Nj, node: i32, up: &mut UpProfiles, use_ml: bool) {
    if opts().slow {
        /* exhaustive update */
        for i in 0..nj.maxnodes {
            delete_up_profile(up, nj, i);
        }

        /* update profiles back to root */
        let mut ancestor = node;
        while ancestor >= 0 {
            recompute_profile(nj, up, ancestor, use_ml);
            ancestor = nj.parent[ancestor as usize];
        }

        /* remove any up-profiles made while doing that*/
        for i in 0..nj.maxnodes {
            delete_up_profile(up, nj, i);
        }
    } else {
        /* if fast, only update around self
        note that upProfile(parent) is still OK after an NNI, but
        up-profiles of uncles may not be */
        delete_up_profile(up, nj, node);
        for i in 0..nj.child[node as usize].n_child as usize {
            let c = nj.child[node as usize].child[i];
            delete_up_profile(up, nj, c);
        }
        assert!(node != nj.root);
        let parent = nj.parent[node as usize];
        let mut neighbors = [parent, sibling(nj, node)];
        if parent == nj.root {
            root_siblings(nj, node, &mut neighbors);
        }
        delete_up_profile(up, nj, neighbors[0]);
        delete_up_profile(up, nj, neighbors[1]);
        let uncle = sibling(nj, parent);
        if uncle >= 0 {
            delete_up_profile(up, nj, uncle);
        }
        recompute_profile(nj, up, node, use_ml);
        recompute_profile(nj, up, parent, use_ml);
    }
}

/* Given a non-root node N with children A,B, sibling C, and uncle D,
   we can try to move A by doing three types of moves (4 choices):
   "down" -- swap A with a child of B (if B is not a leaf) [2 choices]
   "over" -- swap B with C
   "up" -- swap A with D
   We follow down moves with down moves, over moves with down moves, and
   up moves with either up or over moves. (Other choices are just backing
   up and hence useless.)

   As with NNIs, we keep track of up-profiles as we go. However, some of the regular
   profiles may also become "stale" so it is a bit trickier.

   We store the traversal before we do SPRs to avoid any possible infinite loop
*/
pub fn spr(nj: &mut Nj, max_spr_length: i32, i_round: i32, n_rounds: i32) {
    let o = opts();
    let mut last_tot_len = 0.0f64;
    if nj.n_seq <= 3 || max_spr_length < 1 {
        return;
    }
    if o.slow {
        last_tot_len = tree_length(nj, true);
    }
    let mut node_list: Vec<i32> = Vec::with_capacity(nj.maxnodes as usize);
    let mut traversal = init_traversal(nj);
    let mut node = nj.root;
    loop {
        node = traverse_postorder(node, nj, &mut traversal, None);
        if node < 0 {
            break;
        }
        node_list.push(node);
    }
    let node_list_len = node_list.len() as i32;
    assert!(node_list_len == nj.maxnode);
    drop(traversal);

    let mut up = up_profiles(nj);
    let mut steps = vec![SprStep::default(); max_spr_length as usize]; /* current chain of SPRs */

    for i in 0..node_list_len {
        node = node_list[i as usize];
        if i % 100 == 0 {
            progress_report("SPR round %3d of %3d, %d of %d nodes", (i_round + 1) as i64, n_rounds as i64,
                            (i + 1) as i64, node_list_len as i64);
        }
        if node == nj.root {
            continue; /* nothing to do for root */
        }
        let _spr_scope = SprAvgScope::enter(crate::accel::fast_paths() && !o.bionj && !o.slow && o.verbose <= 10);
        /* The nodes to NNI around */
        let mut node_around = [nj.parent[node as usize], sibling(nj, node)];
        if nj.parent[node as usize] == nj.root {
            /* NNI around both siblings instead */
            root_siblings(nj, node, &mut node_around);
        }
        let mut b_changed = false;
        let mut i_around = 0usize;
        while i_around < 2 && !b_changed {
            let mut ac_first = 0;
            while ac_first < 2 && !b_changed {
                if o.verbose > 3 {
                    print_nj_internal(&mut std::io::stderr(), nj, false);
                }
                let chain_length = find_spr_steps(nj, node, node_around[i_around], &mut up, &mut steps,
                                                  max_spr_length, ac_first != 0);
                let mut d_min_delta = 0.0f64;
                let mut i_c_best: i32 = -1;
                let mut d_tot_delta = 0.0f64;
                for i_c in 0..chain_length {
                    d_tot_delta += steps[i_c as usize].delta_length;
                    if d_tot_delta < d_min_delta {
                        d_min_delta = d_tot_delta;
                        i_c_best = i_c;
                    }
                }

                if o.verbose > 3 {
                    let mut s = format!("SPR {} {} around {} chainLength {} of {} deltaLength {:.5} swaps:",
                                        if i_c_best >= 0 { "move" } else { "abandoned" },
                                        node, node_around[i_around], i_c_best + 1, chain_length, d_min_delta);
                    for i_c in 0..chain_length as usize {
                        s.push_str(&format!(" ({},{}){:.4}", steps[i_c].nodes[0], steps[i_c].nodes[1],
                                            steps[i_c].delta_length));
                    }
                    eprintln!("{}", s);
                }
                let mut i_c = chain_length - 1;
                while i_c > i_c_best {
                    let st = steps[i_c as usize];
                    unwind_spr_step(nj, &st, &mut up);
                    i_c -= 1;
                }
                if o.verbose > 3 {
                    print_nj_internal(&mut std::io::stderr(), nj, false);
                }
                while o.slow && i_c_best >= 0 {
                    let expected_tot_len = last_tot_len + d_min_delta;
                    let new_tot_len = tree_length(nj, true);
                    if o.verbose > 2 {
                        eprintln!("Total branch-length is now {:.4} was {:.4} expected {:.4}",
                                  new_tot_len, last_tot_len, expected_tot_len);
                    }
                    if new_tot_len < last_tot_len {
                        last_tot_len = new_tot_len;
                        break; /* no rewinding necessary */
                    }
                    if o.verbose > 2 {
                        eprintln!("Rewinding SPR to {}", i_c_best);
                    }
                    let st = steps[i_c_best as usize];
                    unwind_spr_step(nj, &st, &mut up);
                    d_min_delta -= steps[i_c_best as usize].delta_length;
                    i_c_best -= 1;
                }
                if i_c_best >= 0 {
                    b_changed = true;
                }
                ac_first += 1;
            } /* loop over which step to take at 1st NNI */
            i_around += 1;
        } /* loop over which node to pivot around */

        if b_changed {
            counters::inc(&counters::N_SPR); /* the SPR move is OK */
            /* make sure all the profiles are OK */
            for j in 0..nj.maxnodes {
                delete_up_profile(&mut up, nj, j);
            }
            let mut ancestor = nj.parent[node as usize];
            while ancestor >= 0 {
                recompute_profile(nj, &mut up, ancestor, false);
                ancestor = nj.parent[ancestor as usize];
            }
        }
    } /* end loop over subtrees to prune & regraft */
    drop(steps);
    free_up_profiles(up, nj);
}

pub fn recompute_profile(nj: &mut Nj, up: &mut UpProfiles, node: i32, use_ml: bool) {
    if node < nj.n_seq || node == nj.root {
        return; /* no profile to compute */
    }
    assert!(nj.child[node as usize].n_child == 2);
    let o = opts();

    let mut profs = empty4();
    let mut weight = 0.5f64;
    let c0 = nj.child[node as usize].child[0];
    let c1 = nj.child[node as usize].child[1];
    if use_ml || !o.bionj {
        profs[0] = nj.profiles[c0 as usize].clone();
        profs[1] = nj.profiles[c1 as usize].clone();
    } else {
        let mut node_abcd = [0i32; 4];
        setup_abcd(nj, node, Some(&mut profs), Some(&mut *up), &mut node_abcd, use_ml);
        weight = quartet_weight(refs4(&profs), nj.distance_matrix.as_ref(), nj.n_pos);
    }
    if o.verbose > 3 {
        if use_ml {
            eprintln!("Recompute {} from {} {} lengths {:.4} {:.4}",
                      node, c0, c1, nj.branchlength[c0 as usize], nj.branchlength[c1 as usize]);
        } else {
            eprintln!("Recompute {} from {} {} weight {:.3}", node, c0, c1, weight);
        }
    }
    let p0 = profs[0].as_deref().expect("missing child profile");
    let p1 = profs[1].as_deref().expect("missing child profile");
    if crate::accel::fast_paths() && p0.id != 0 && p1.id != 0 {
        if !use_ml && !o.bionj && o.verbose <= 10 {
            let bw = if weight < 0.0 { 0.5 } else { weight };
            let key = (p0.id, p1.id, bw.to_bits());
            if let Some(cur) = nj.profiles[node as usize].as_ref() {
                if cur.avg_src == Some(key) {
                    count_avg_hit(cur, nj.n_pos);
                    return;
                }
                if let Some(old_key) = cur.avg_src {
                    SPR_AVG_CACHE.with(|c| c.borrow_mut().insert(old_key, cur.clone()));
                }
            }
            if let Some(hit) = SPR_AVG_CACHE.with(|c| c.borrow().lookup(key)) {
                count_avg_hit(&hit, nj.n_pos);
                nj.profiles[node as usize] = Some(hit);
                return;
            }
        } else if use_ml && o.exact_ml && o.verbose <= 1 {
            if let Some(tm) = nj.transmat.as_deref() {
                let l1 = nj.branchlength[c0 as usize].max(ML_MIN_BRANCH_LENGTH);
                let l2 = nj.branchlength[c1 as usize].max(ML_MIN_BRANCH_LENGTH);
                let sig = crate::ml::post_sig(tm, &nj.rates);
                let key = (p0.id, p1.id, l1.to_bits(), l2.to_bits(), sig);
                if let Some(cur) = nj.profiles[node as usize].as_ref() {
                    if cur.post_src == Some(key) {
                        if o.n_codes == 20 {
                            counters::add(&counters::N_AA_POSTERIOR_EXACT, cur.n_vectors as i64);
                        }
                        counters::add(&counters::N_PROFILE_FREQ_ALLOC, cur.n_vectors as i64);
                        counters::add(&counters::N_PROFILE_FREQ_AVOID, (nj.n_pos - cur.n_vectors) as i64);
                        counters::inc(&counters::N_POSTERIOR_COMPUTE);
                        return;
                    }
                }
            }
        }
    }
    nj.profiles[node as usize] = None;
    let newp = if use_ml {
        posterior_profile(p0, p1, nj.branchlength[c0 as usize], nj.branchlength[c1 as usize],
                          nj.transmat.as_deref(), &nj.rates, nj.n_pos, nj.n_constraints)
    } else {
        average_profile_memo(p0, p1, nj.n_pos, nj.n_constraints, nj.distance_matrix.as_ref(), weight)
    };
    nj.profiles[node as usize] = Some(newp);
}

/* The BIONJ-like formula for the weight of A when building a profile for AB is
     1/2 + (avgD(B,CD) - avgD(A,CD))/(2*d(A,B))
*/
pub fn quartet_weight(profiles: [&Profile; 4], dmat: Option<&DistanceMatrix>, n_pos: i32) -> f64 {
    if !opts().bionj {
        return -1.0; /* even weighting */
    }
    let mut d = [0.0f64; 6];
    corrected_pair_distances(&profiles, dmat, n_pos, &mut d);
    if d[Q_AB] < 0.01 {
        return -1.0;
    }
    let mut weight = 0.5 + ((d[Q_BC] + d[Q_BD]) - (d[Q_AC] + d[Q_AD])) / (4.0 * d[Q_AB]);
    if weight < 0.0 {
        weight = 0.0;
    }
    if weight > 1.0 {
        weight = 1.0;
    }
    weight
}

/// Resets the children entry of parent and also the parent entry of newchild
pub fn replace_child(nj: &mut Nj, parent: i32, oldchild: i32, newchild: i32) {
    nj.parent[newchild as usize] = parent;

    let ch = &mut nj.child[parent as usize];
    for i_child in 0..ch.n_child as usize {
        if ch.child[i_child] == oldchild {
            ch.child[i_child] = newchild;
            return;
        }
    }
    panic!("ReplaceChild: oldchild {} not a child of {}", oldchild, parent);
}

/* Recomputes all branch lengths

   For internal branches such as (A,B) vs. (C,D), uses the formula
   length(AB|CD) = (d(A,C)+d(A,D)+d(B,C)+d(B,D))/4 - d(A,B)/2 - d(C,D)/2
   (where all distances are profile distances - diameters).

   For external branches (e.g. to leaves) A vs. (B,C), use the formula
   length(A|BC) = (d(A,B)+d(A,C)-d(B,C))/2
*/
pub fn update_branch_lengths(nj: &mut Nj) {
    let o = opts();
    if nj.n_seq < 2 {
        return;
    } else if nj.n_seq == 2 {
        let root = nj.root;
        let node_a = nj.child[root as usize].child[0];
        let node_b = nj.child[root as usize].child[1];
        let mut h = BestHit::default();
        profile_dist(nj.prof(node_a), nj.prof(node_b), nj.n_pos, nj.distance_matrix.as_ref(), &mut h);
        if o.logdist {
            h.dist = log_correct(h.dist);
        }
        nj.branchlength[node_a as usize] = h.dist / 2.0;
        nj.branchlength[node_b as usize] = h.dist / 2.0;
        return;
    }

    let mut up = up_profiles(nj);
    let mut traversal = init_traversal(nj);
    let mut node = nj.root;

    if crate::accel::fast_paths() && crate::pool::n_threads() > 1 && nj.maxnode >= 64 {
        enum BlTask {
            Leaf(i32, [ProfileRef; 3]),
            Internal(i32, [ProfileRef; 4]),
        }
        let batch = (4 * crate::pool::n_threads()).max(16);
        let mut finished = false;
        while !finished {
            let mut tasks: Vec<BlTask> = Vec::with_capacity(batch);
            while tasks.len() < batch {
                node = traverse_postorder(node, nj, &mut traversal, None);
                if node < 0 {
                    finished = true;
                    break;
                }
                if node == nj.root {
                    continue;
                }
                if node < nj.n_seq {
                    let profile_a = nj.profiles[node as usize].clone().expect("missing profile");
                    let (profile_b, profile_c) = {
                        let sib = sibling(nj, node);
                        if sib == -1 {
                            let mut sibs = [0i32; 2];
                            root_siblings(nj, node, &mut sibs);
                            (
                                nj.profiles[sibs[0] as usize].clone().expect("missing profile"),
                                nj.profiles[sibs[1] as usize].clone().expect("missing profile"),
                            )
                        } else {
                            (
                                nj.profiles[sib as usize].clone().expect("missing profile"),
                                get_up_profile(&mut up, nj, nj.parent[node as usize], false),
                            )
                        }
                    };
                    tasks.push(BlTask::Leaf(node, [profile_a, profile_b, profile_c]));
                } else {
                    let mut profs = empty4();
                    let mut node_abcd = [0i32; 4];
                    setup_abcd(nj, node, Some(&mut profs), Some(&mut up), &mut node_abcd, false);
                    let [p0, p1, p2, p3] = profs;
                    tasks.push(BlTask::Internal(node, [p0.unwrap(), p1.unwrap(), p2.unwrap(), p3.unwrap()]));
                    delete_up_profile(&mut up, nj, node_abcd[0]);
                    delete_up_profile(&mut up, nj, node_abcd[1]);
                }
            }
            if tasks.is_empty() {
                break;
            }
            let mut bls = vec![0.0f64; tasks.len()];
            let dmat = nj.distance_matrix.as_ref();
            let n_pos = nj.n_pos;
            let bp = crate::pool::SyncMut::new(bls.as_mut_ptr());
            crate::pool::par_chunks(tasks.len(), &|k| {
                let len = match &tasks[k] {
                    BlTask::Leaf(_, p) => {
                        let profiles: [&Profile; 3] = [&p[0], &p[1], &p[2]];
                        let mut d = [0.0f64; 3];
                        corrected_pair_distances(&profiles, dmat, n_pos, &mut d);
                        (d[0] + d[1] - d[2]) / 2.0
                    }
                    BlTask::Internal(_, p) => {
                        let profiles: [&Profile; 4] = [&p[0], &p[1], &p[2], &p[3]];
                        let mut d = [0.0f64; 6];
                        corrected_pair_distances(&profiles, dmat, n_pos, &mut d);
                        (d[Q_AC] + d[Q_AD] + d[Q_BC] + d[Q_BD]) / 4.0 - (d[Q_AB] + d[Q_CD]) / 2.0
                    }
                };
                // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
                unsafe { *bp.at(k) = len };
            });
            for (k, t) in tasks.iter().enumerate() {
                let n = match t {
                    BlTask::Leaf(n, _) | BlTask::Internal(n, _) => *n,
                };
                nj.branchlength[n as usize] = bls[k];
            }
        }
        drop(traversal);
        free_up_profiles(up, nj);
        return;
    }

    loop {
        node = traverse_postorder(node, nj, &mut traversal, None);
        if node < 0 {
            break;
        }
        /* reset branch length of node (distance to its parent) */
        if node == nj.root {
            continue; /* no branch length to set */
        }
        if node < nj.n_seq {
            /* a leaf */
            let profile_a = nj.profiles[node as usize].clone().expect("missing profile");
            let profile_b: ProfileRef;
            let profile_c: ProfileRef;

            let sib = sibling(nj, node);
            if sib == -1 {
                /* at root, have 2 siblings */
                let mut sibs = [0i32; 2];
                root_siblings(nj, node, &mut sibs);
                profile_b = nj.profiles[sibs[0] as usize].clone().expect("missing profile");
                profile_c = nj.profiles[sibs[1] as usize].clone().expect("missing profile");
            } else {
                profile_b = nj.profiles[sib as usize].clone().expect("missing profile");
                profile_c = get_up_profile(&mut up, nj, nj.parent[node as usize], false);
            }
            let profiles: [&Profile; 3] = [&profile_a, &profile_b, &profile_c];
            let mut d = [0.0f64; 3]; /*AB,AC,BC*/
            corrected_pair_distances(&profiles, nj.distance_matrix.as_ref(), nj.n_pos, &mut d);
            /* d(A,BC) = (dAB+dAC-dBC)/2 */
            nj.branchlength[node as usize] = (d[0] + d[1] - d[2]) / 2.0;
        } else {
            let mut profs = empty4();
            let mut node_abcd = [0i32; 4];
            setup_abcd(nj, node, Some(&mut profs), Some(&mut up), &mut node_abcd, false);
            let mut d = [0.0f64; 6];
            corrected_pair_distances(&refs4(&profs), nj.distance_matrix.as_ref(), nj.n_pos, &mut d);
            nj.branchlength[node as usize] =
                (d[Q_AC] + d[Q_AD] + d[Q_BC] + d[Q_BD]) / 4.0 - (d[Q_AB] + d[Q_CD]) / 2.0;

            /* no longer needed */
            delete_up_profile(&mut up, nj, node_abcd[0]);
            delete_up_profile(&mut up, nj, node_abcd[1]);
        }
    }
    drop(traversal);
    free_up_profiles(up, nj);
}

/// Pick columns for resampling, stored as col[iBoot*nPos + j]
pub fn resample_columns(n_pos: i32, n_bootstrap: i32) -> Vec<i32> {
    let l_pos = n_pos as usize;
    let mut col = vec![0i32; l_pos * n_bootstrap.max(0) as usize];
    for i in 0..n_bootstrap as usize {
        for j in 0..l_pos {
            let mut pos = (knuth_rand() * n_pos as f64) as i32;
            if pos < 0 {
                pos = 0;
            } else if pos == n_pos {
                pos = n_pos - 1;
            }
            col[i * l_pos + j] = pos;
        }
    }
    if opts().verbose > 5 {
        let mut i = 0usize;
        while i < 3 && (i as i32) < n_bootstrap {
            let mut s = format!("Boot{}", i);
            for j in 0..l_pos {
                s.push_str(&format!("\t{}", col[i * l_pos + j]));
            }
            eprintln!("{}", s);
            i += 1;
        }
    }
    col
}

/* For each non-root node N, with children A,B, parent P, sibling C, and grandparent G,
   we test the reliability of the split (A,B) versus rest by comparing the profiles
   of A, B, C, and the "up-profile" of P.

   Each node's upProfile is the average of its sibling's (down)-profile + its parent's up-profile
   (If node's parent is the root, then there are two siblings and we don't need an up-profile)

   To save memory, we do depth-first-search down from the root, and we only keep
   up-profiles for nodes in the active path.
*/
pub fn reliability_nj(nj: &mut Nj, n_bootstrap: i32) {
    if nj.n_seq <= 3 || n_bootstrap <= 0 {
        return; /* nothing to do */
    }
    let col = resample_columns(nj.n_pos, n_bootstrap);

    let mut up = up_profiles(nj);
    let mut traversal = init_traversal(nj);
    let mut node = nj.root;
    let mut i_nodes_done = 0i32;
    loop {
        node = traverse_postorder(node, nj, &mut traversal, None);
        if node < 0 {
            break;
        }
        if node < nj.n_seq || node == nj.root {
            continue; /* nothing to do for leaves or root */
        }

        if i_nodes_done > 0 && i_nodes_done % 100 == 0 {
            progress_report("Local bootstrap for %6d of %6d internal splits", i_nodes_done as i64,
                            (nj.n_seq - 3) as i64, 0, 0);
        }
        i_nodes_done += 1;

        let mut profs = empty4();
        let mut node_abcd = [0i32; 4];
        setup_abcd(nj, node, Some(&mut profs), Some(&mut up), &mut node_abcd, false);

        let p = refs4(&profs);
        let s = split_support(p[0], p[1], p[2], p[3], nj.distance_matrix.as_ref(), nj.n_pos, n_bootstrap, &col);
        nj.support[node as usize] = s;

        /* no longer needed */
        delete_up_profile(&mut up, nj, node_abcd[0]);
        delete_up_profile(&mut up, nj, node_abcd[1]);
        delete_up_profile(&mut up, nj, node_abcd[2]);
    }
    drop(traversal);
    free_up_profiles(up, nj);
}

pub fn test_splits_ml(nj: &mut Nj, splitcount: &mut SplitCount, n_bootstrap: i32) {
    const TOLERANCE: f64 = 1e-6;
    let o = opts();
    splitcount.n_bad_splits = 0;
    splitcount.n_constraint_violations = 0;
    splitcount.n_bad_both = 0;
    splitcount.n_splits = 0;
    splitcount.d_worst_delta_unconstrained = 0.0;
    splitcount.d_worst_delta_constrained = 0.0;

    let mut up = up_profiles(nj);
    let mut traversal = init_traversal(nj);
    let mut node = nj.root;

    let col: Vec<i32> = if n_bootstrap > 0 { resample_columns(nj.n_pos, n_bootstrap) } else { Vec::new() };
    let n_pos = nj.n_pos as usize;

    let mut i_nodes_done = 0i32;
    /* Nodes are independent once their quartet profiles exist: set up a batch
       sequentially (same up-profile creation/deletion order as upstream), run
       the ML quartet tests of the batch in parallel, then account for the
       results in traversal order. */
    let batch = if crate::accel::fast_paths() && crate::pool::n_threads() > 1 { 4 * crate::pool::n_threads() } else { 1 };
    let mut gpu_sh = crate::gpu::ShBootstrap::new(n_pos, n_bootstrap, &col, batch);
    let offload = gpu_sh.is_some();
    let check = gpu_sh.as_ref().map_or(false, |sh| sh.check);
    let mut finished = false;
    while !finished {
        let mut tasks: Vec<(i32, [Option<ProfileRef>; 4], [f64; 5])> = Vec::with_capacity(batch);
        while tasks.len() < batch {
            node = traverse_postorder(node, nj, &mut traversal, None);
            if node < 0 {
                finished = true;
                break;
            }
            if node < nj.n_seq || node == nj.root {
                continue; /* nothing to do for leaves or root */
            }
            if i_nodes_done > 0 && i_nodes_done % 100 == 0 {
                progress_report("ML split tests for %6d of %6d internal splits", i_nodes_done as i64,
                                (nj.n_seq - 3) as i64, 0, 0);
            }
            i_nodes_done += 1;
            let mut profs = empty4();
            let mut node_abcd = [0i32; 4];
            setup_abcd(nj, node, Some(&mut profs), Some(&mut up), &mut node_abcd, true);
            let mut len = [0.0f64; 5];
            for i in 0..4 {
                len[i] = nj.branchlength[node_abcd[i] as usize];
            }
            len[4] = nj.branchlength[node as usize];
            /* No longer needed */
            delete_up_profile(&mut up, nj, node_abcd[0]);
            delete_up_profile(&mut up, nj, node_abcd[1]);
            delete_up_profile(&mut up, nj, node_abcd[2]);
            tasks.push((node, profs, len));
        }
        if tasks.is_empty() {
            break;
        }
        let njr: &Nj = nj;
        let mut results: Vec<Option<([f64; 3], f64)>> = vec![None; tasks.len()];
        // Keep only eligible site logs until the batch runs. The CPU path
        // does not retain site arrays or allocate a device staging buffer.
        let mut site_logs: Vec<Option<[Vec<f64>; 3]>> = (0..if offload { tasks.len() } else { 0 }).map(|_| None).collect();
        let res_ptr = crate::pool::SyncMut::new(results.as_mut_ptr());
        let sl_ptr = crate::pool::SyncMut::new(site_logs.as_mut_ptr());
        let run_one = |k: usize| {
            let (_, profs, len) = &tasks[k];
            let profiles = refs4(profs);
            let mut sl: [Vec<f64>; 3] = [vec![0.0; n_pos], vec![0.0; n_pos], vec![0.0; n_pos]];
            let mut loglk = [0.0f64; 3];
            let len_ab_vs_cd = [len[LEN_A], len[LEN_B], len[LEN_C], len[LEN_D], len[LEN_I]];
            let mut len_ac_vs_bd = [len[LEN_A], len[LEN_C], len[LEN_B], len[LEN_D], len[LEN_I]]; /* Swap B & C */
            let mut len_ad_vs_bc = [len[LEN_A], len[LEN_D], len[LEN_C], len[LEN_B], len[LEN_I]]; /* Swap B & D */
            let transmat = njr.transmat.as_deref();
            let rates = &njr.rates;
            let npos = njr.n_pos;
            {
                let [sl_ab, sl_ac, sl_ad] = &mut sl;
                /* Lengths are already optimized for ABvsCD */
                loglk[ABVSCD] = ml_quartet_log_lk(profiles[0], profiles[1], profiles[2], profiles[3], npos, transmat,
                                                  rates, &len_ab_vs_cd, Some(&mut sl_ab[..]));
                loglk[ACVSBD] = ml_quartet_optimize(profiles[0], profiles[2], profiles[1], profiles[3], npos,
                                                    transmat, rates, &mut len_ac_vs_bd, None, Some(&mut sl_ac[..]));
                loglk[ADVSBC] = ml_quartet_optimize(profiles[0], profiles[3], profiles[2], profiles[1], npos,
                                                    transmat, rates, &mut len_ad_vs_bc, None, Some(&mut sl_ad[..]));

                /* do a second pass on the better alternative if it is close */
                if loglk[ACVSBD] > loglk[ADVSBC] {
                    if o.ml_accuracy > 1 || loglk[ACVSBD] > loglk[ABVSCD] - o.close_log_lk_limit {
                        loglk[ACVSBD] = ml_quartet_optimize(profiles[0], profiles[2], profiles[1], profiles[3], npos,
                                                            transmat, rates, &mut len_ac_vs_bd, None,
                                                            Some(&mut sl_ac[..]));
                    }
                } else if o.ml_accuracy > 1 || loglk[ADVSBC] > loglk[ABVSCD] - o.close_log_lk_limit {
                    loglk[ADVSBC] = ml_quartet_optimize(profiles[0], profiles[3], profiles[2], profiles[1], npos,
                                                        transmat, rates, &mut len_ad_vs_bc, None,
                                                        Some(&mut sl_ad[..]));
                }
            }
            let choice = best_choice(&loglk);
            let bad_split = loglk[choice] > loglk[ABVSCD] + o.tree_log_lk_delta;
            let support = if n_bootstrap > 0 && !bad_split && (!offload || check) {
                sh_support(npos, n_bootstrap, &col, &loglk, [&sl[0][..], &sl[1][..], &sl[2][..]])
            } else {
                0.0
            };
            if offload && !bad_split {
                for sites in &mut sl {
                    for x in sites { *x = x.ln(); }
                }
                // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
                unsafe { *sl_ptr.at(k) = Some(sl) };
            }
            // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
            unsafe { *res_ptr.at(k) = Some((loglk, support)) };
        };
        crate::pool::par_chunks(tasks.len(), &run_one);
        if let Some(sh) = &mut gpu_sh {
            let mut input = Vec::with_capacity(tasks.len() * 3 * (n_pos + 1));
            let mut eligible = Vec::with_capacity(tasks.len());
            for (k, logs) in site_logs.iter_mut().enumerate() {
                if let Some(sites) = logs.take() {
                    let (ll, _) = results[k].unwrap();
                    input.extend_from_slice(&ll);
                    for row in sites { input.extend_from_slice(&row); }
                    eligible.push(k);
                }
            }
            if !eligible.is_empty() {
                let mut counts = vec![0i32; eligible.len()];
                sh.run(&input, &mut counts);
                for (k, count) in eligible.into_iter().zip(counts) {
                    let (_, support) = results[k].as_mut().unwrap();
                    let gpu = count as f64 / n_bootstrap as f64;
                    if check {
                        assert_eq!(gpu.to_bits(), support.to_bits(), "CUDA SH mismatch at node {}", tasks[k].0);
                    }
                    *support = gpu;
                }
            }
        }

        for (k, (node, profs, _)) in tasks.iter().enumerate() {
            let node = *node;
            let profiles = refs4(profs);
            let (loglk, support) = results[k].take().unwrap();
            let choice = best_choice(&loglk);
            let bad_split = loglk[choice] > loglk[ABVSCD] + o.tree_log_lk_delta; /* ignore small changes in likelihood */

            /* constraint penalties, indexed by nni_t (lower is better) */
            let mut p = [0.0f64; 3];
            quartet_constraint_penalties(profiles, nj.n_constraints, &mut p);
            let b_bad_constr = p[ABVSCD] > p[ACVSBD] + TOLERANCE || p[ABVSCD] > p[ADVSBC] + TOLERANCE;
            let mut violate_constraint = false;
            for i_c in 0..nj.n_constraints {
                if split_violates_constraint(profiles, i_c) {
                    violate_constraint = true;
                    break;
                }
            }
            splitcount.n_splits += 1;
            if violate_constraint {
                splitcount.n_constraint_violations += 1;
            }
            if bad_split {
                splitcount.n_bad_splits += 1;
            }
            if bad_split && b_bad_constr {
                splitcount.n_bad_both += 1;
            }
            if bad_split {
                let delta = loglk[choice] - loglk[ABVSCD];
                /* If ABvsCD is favored over the more likely NNI by constraints,
                then this is probably a bad split because of the constraint */
                if p[choice] > p[ABVSCD] + TOLERANCE {
                    splitcount.d_worst_delta_constrained = cmax(delta, splitcount.d_worst_delta_constrained);
                } else {
                    splitcount.d_worst_delta_unconstrained = cmax(delta, splitcount.d_worst_delta_unconstrained);
                }
            }
            if n_bootstrap > 0 {
                nj.support[node as usize] = if bad_split { 0.0 } else { support };
            }
        }
    }
    drop(traversal);
    free_up_profiles(up, nj);
}

/// Index of the most likely topology (ties favour ABvsCD, then ACvsBD).
#[inline]
fn best_choice(loglk: &[f64; 3]) -> usize {
    if loglk[ABVSCD] >= loglk[ACVSBD] && loglk[ABVSCD] >= loglk[ADVSBC] {
        ABVSCD
    } else if loglk[ACVSBD] >= loglk[ABVSCD] && loglk[ACVSBD] >= loglk[ADVSBC] {
        ACVSBD
    } else {
        ADVSBC
    }
}

/// C MAX macro: ((X) > (Y) ? (X) : (Y))
#[inline]
fn cmax(x: f64, y: f64) -> f64 {
    if x > y { x } else { y }
}

/// C MIN macro: ((X) < (Y) ? (X) : (Y))
#[inline]
fn cmin(x: f64, y: f64) -> f64 {
    if x < y { x } else { y }
}

pub fn test_splits_min_evo(nj: &mut Nj, splitcount: &mut SplitCount) {
    const TOLERANCE: f64 = 1e-6;
    let o = opts();
    splitcount.n_bad_splits = 0;
    splitcount.n_constraint_violations = 0;
    splitcount.n_bad_both = 0;
    splitcount.n_splits = 0;
    splitcount.d_worst_delta_unconstrained = 0.0;
    splitcount.d_worst_delta_constrained = 0.0;

    let mut up = up_profiles(nj);
    let mut traversal = init_traversal(nj);
    let mut node = nj.root;

    loop {
        node = traverse_postorder(node, nj, &mut traversal, None);
        if node < 0 {
            break;
        }
        if node < nj.n_seq || node == nj.root {
            continue; /* nothing to do for leaves or root */
        }

        let mut profs = empty4();
        let mut node_abcd = [0i32; 4];
        setup_abcd(nj, node, Some(&mut profs), Some(&mut up), &mut node_abcd, false);
        let profiles = refs4(&profs);

        if o.verbose > 2 {
            eprintln!("Testing Split around {}: A={} B={} C={} D=up({}) or node parent {}",
                      node, node_abcd[0], node_abcd[1], node_abcd[2], node_abcd[3], nj.parent[node as usize]);
        }

        let mut d = [0.0f64; 6]; /* distances, perhaps log-corrected distances, no constraint penalties */
        corrected_pair_distances(&profiles, nj.distance_matrix.as_ref(), nj.n_pos, &mut d);

        /* alignment-based scores for each split (lower is better) */
        let s_ab_vs_cd = d[Q_AB] + d[Q_CD];
        let s_ac_vs_bd = d[Q_AC] + d[Q_BD];
        let s_ad_vs_bc = d[Q_AD] + d[Q_BC];

        /* constraint penalties, indexed by nni_t (lower is better) */
        let mut p = [0.0f64; 3];
        quartet_constraint_penalties(profiles, nj.n_constraints, &mut p);

        let mut n_constraints_violated = 0;
        for i_c in 0..nj.n_constraints {
            if split_violates_constraint(profiles, i_c) {
                n_constraints_violated += 1;
                if o.verbose > 2 {
                    let mut penalty = [0.0f64; 3];
                    let _ = quartet_constraint_penalties_piece(profiles, i_c, &mut penalty);
                    let c = i_c as usize;
                    eprintln!("Violate constraint {} at {} (children {} {}) penalties {:.3} {:.3} {:.3} {}/{} {}/{} {}/{} {}/{}",
                              i_c, node, nj.child[node as usize].child[0], nj.child[node as usize].child[1],
                              penalty[ABVSCD], penalty[ACVSBD], penalty[ADVSBC],
                              profiles[0].n_on[c], profiles[0].n_off[c],
                              profiles[1].n_on[c], profiles[1].n_off[c],
                              profiles[2].n_on[c], profiles[2].n_off[c],
                              profiles[3].n_on[c], profiles[3].n_off[c]);
                }
            }
        }

        let delta = s_ab_vs_cd - cmin(s_ac_vs_bd, s_ad_vs_bc);
        let b_bad_dist = delta > TOLERANCE;
        let b_bad_constr = p[ABVSCD] > p[ACVSBD] + TOLERANCE || p[ABVSCD] > p[ADVSBC] + TOLERANCE;

        splitcount.n_splits += 1;
        if b_bad_dist {
            let choice = if s_ac_vs_bd < s_ad_vs_bc { ACVSBD } else { ADVSBC };
            /* If ABvsCD is favored over the shorter NNI by constraints,
            then this is probably a bad split because of the constraint */
            if p[choice] > p[ABVSCD] + TOLERANCE {
                splitcount.d_worst_delta_constrained = cmax(delta, splitcount.d_worst_delta_constrained);
            } else {
                splitcount.d_worst_delta_unconstrained = cmax(delta, splitcount.d_worst_delta_unconstrained);
            }
        }

        if n_constraints_violated > 0 {
            splitcount.n_constraint_violations += 1; /* count splits with any violations, not #constraints in a splits */
        }
        if b_bad_dist {
            splitcount.n_bad_splits += 1;
        }
        if b_bad_dist && b_bad_constr {
            splitcount.n_bad_both += 1;
        }
        if b_bad_constr && o.verbose > 2 {
            /* Which NNI would be better */
            let dist_advantage;
            let constraint_penalty;
            if p[ACVSBD] < p[ADVSBC] {
                dist_advantage = s_ac_vs_bd - s_ab_vs_cd;
                constraint_penalty = p[ABVSCD] - p[ACVSBD];
            } else {
                dist_advantage = s_ad_vs_bc - s_ab_vs_cd;
                constraint_penalty = p[ABVSCD] - p[ADVSBC];
            }
            let mut s = format!("Violate constraints {} distance_advantage {:.3} constraint_penalty {:.3} (children {} {}):",
                                node, dist_advantage, constraint_penalty,
                                nj.child[node as usize].child[0], nj.child[node as usize].child[1]);
            /* list the constraints with a penalty, meaning that ABCD all have non-zero
            values and that AB|CD worse than others */
            for i_c in 0..nj.n_constraints {
                /* Upstream passes a double[6] and reads entries 3..5, which
                QuartetConstraintPenaltiesPiece never writes (uninitialized in C);
                here they are zero. Diagnostic output only. */
                let mut ppart = [0.0f64; 6];
                let mut piece = [0.0f64; 3];
                if quartet_constraint_penalties_piece(profiles, i_c, &mut piece) {
                    ppart[..3].copy_from_slice(&piece);
                    if ppart[Q_AB] + ppart[Q_CD] > ppart[Q_AD] + ppart[Q_BC] + TOLERANCE
                        || ppart[Q_AB] + ppart[Q_CD] > ppart[Q_AC] + ppart[Q_BD] + TOLERANCE
                    {
                        let c = i_c as usize;
                        s.push_str(&format!(" {} ({}/{} {}/{} {}/{} {}/{})", i_c,
                                            profiles[0].n_on[c], profiles[0].n_off[c],
                                            profiles[1].n_on[c], profiles[1].n_off[c],
                                            profiles[2].n_on[c], profiles[2].n_off[c],
                                            profiles[3].n_on[c], profiles[3].n_off[c]));
                    }
                }
            }
            eprintln!("{}", s);
        }
        drop(profs);

        /* no longer needed */
        delete_up_profile(&mut up, nj, node_abcd[0]);
        delete_up_profile(&mut up, nj, node_abcd[1]);
    }
    drop(traversal);
    free_up_profiles(up, nj);
}

/// Computes support for (A,B),(C,D) compared to that for (A,C),(B,D) and (A,D),(B,C)
pub fn split_support(p_a: &Profile, p_b: &Profile, p_c: &Profile, p_d: &Profile, dmat: Option<&DistanceMatrix>,
                     n_pos: i32, n_bootstrap: i32, col: &[i32]) -> f64 {
    let o = opts();
    let n_codes = o.n_codes;
    let l_pos = n_pos as usize; /* to avoid overflow when multiplying */
    let np = n_pos as usize;

    /* Note distpieces are weighted */
    let mut distpieces: [Vec<f64>; 6] = std::array::from_fn(|_| vec![0.0f64; np]);
    let mut weights: [Vec<f64>; 6] = std::array::from_fn(|_| vec![0.0f64; np]);

    let mut i_freq_a = 0usize;
    let mut i_freq_b = 0usize;
    let mut i_freq_c = 0usize;
    let mut i_freq_d = 0usize;
    for i in 0..np {
        let f_a = get_freq(p_a, i, &mut i_freq_a, n_codes);
        let f_b = get_freq(p_b, i, &mut i_freq_b, n_codes);
        let f_c = get_freq(p_c, i, &mut i_freq_c, n_codes);
        let f_d = get_freq(p_d, i, &mut i_freq_d, n_codes);

        weights[Q_AB][i] = p_a.weights[i] * p_b.weights[i];
        weights[Q_AC][i] = p_a.weights[i] * p_c.weights[i];
        weights[Q_AD][i] = p_a.weights[i] * p_d.weights[i];
        weights[Q_BC][i] = p_b.weights[i] * p_c.weights[i];
        weights[Q_BD][i] = p_b.weights[i] * p_d.weights[i];
        weights[Q_CD][i] = p_c.weights[i] * p_d.weights[i];

        let (ca, cb, cc, cd) = (p_a.codes[i] as u32, p_b.codes[i] as u32, p_c.codes[i] as u32, p_d.codes[i] as u32);
        distpieces[Q_AB][i] = weights[Q_AB][i] * profile_dist_piece(ca, cb, f_a, f_b, dmat, None);
        distpieces[Q_AC][i] = weights[Q_AC][i] * profile_dist_piece(ca, cc, f_a, f_c, dmat, None);
        distpieces[Q_AD][i] = weights[Q_AD][i] * profile_dist_piece(ca, cd, f_a, f_d, dmat, None);
        distpieces[Q_BC][i] = weights[Q_BC][i] * profile_dist_piece(cb, cc, f_b, f_c, dmat, None);
        distpieces[Q_BD][i] = weights[Q_BD][i] * profile_dist_piece(cb, cd, f_b, f_d, dmat, None);
        distpieces[Q_CD][i] = weights[Q_CD][i] * profile_dist_piece(cc, cd, f_c, f_d, dmat, None);
    }
    assert!(i_freq_a as i32 == p_a.n_vectors);
    assert!(i_freq_b as i32 == p_b.n_vectors);
    assert!(i_freq_c as i32 == p_c.n_vectors);
    assert!(i_freq_d as i32 == p_d.n_vectors);

    let mut dists = [0.0f64; 6];
    for j in 0..6 {
        let mut totpieces = 0.0f64;
        let mut totweights = 0.0f64;
        for i in 0..np {
            totpieces += distpieces[j][i];
            totweights += weights[j][i];
        }
        dists[j] = if totweights > 0.01 { totpieces / totweights } else { 3.0 };
        if o.logdist {
            dists[j] = log_correct(dists[j]);
        }
    }

    /* Support1 = Support(AB|CD over AC|BD) = d(A,C)+d(B,D)-d(A,B)-d(C,D)
       Support2 = Support(AB|CD over AD|BC) = d(A,D)+d(B,C)-d(A,B)-d(C,D) */
    let mut support1 = dists[Q_AC] + dists[Q_BD] - dists[Q_AB] - dists[Q_CD];
    let mut support2 = dists[Q_AD] + dists[Q_BC] - dists[Q_AB] - dists[Q_CD];

    if support1 < 0.0 || support2 < 0.0 {
        counters::inc(&counters::N_SUBOPTIMAL_SPLITS); /* Another split seems superior */
    }

    assert!(n_bootstrap > 0);
    let mut n_support = 0i32;

    for i_boot in 0..n_bootstrap as usize {
        let colw = &col[l_pos * i_boot..l_pos * i_boot + np];

        for j in 0..6 {
            let mut totp = 0.0f64;
            let mut totw = 0.0f64;
            let d = &distpieces[j];
            let w = &weights[j];
            for i in 0..np {
                let c = colw[i] as usize;
                totp += d[c];
                totw += w[c];
            }
            dists[j] = if totw > 0.01 { totp / totw } else { 3.0 };
            if o.logdist {
                dists[j] = log_correct(dists[j]);
            }
        }
        support1 = dists[Q_AC] + dists[Q_BD] - dists[Q_AB] - dists[Q_CD];
        support2 = dists[Q_AD] + dists[Q_BC] - dists[Q_AB] - dists[Q_CD];
        if support1 > 0.0 && support2 > 0.0 {
            n_support += 1;
        }
    } /* end loop over bootstrap replicates */

    n_support as f64 / n_bootstrap as f64
}

pub fn sh_support(n_pos: i32, n_bootstrap: i32, col: &[i32], loglk: &[f64; 3], site_likelihoods: [&[f64]; 3]) -> f64 {
    let l_pos = n_pos as usize; /* to avoid overflow when multiplying */
    let np = n_pos as usize;
    assert!(n_bootstrap > 0);
    let delta1 = loglk[0] - loglk[1];
    let delta2 = loglk[0] - loglk[2];
    let delta = if delta1 < delta2 { delta1 } else { delta2 };

    if crate::accel::fast_paths() {
        let mut site4 = vec![0.0f64; np * 4];
        for j in 0..np {
            site4[j * 4] = site_likelihoods[0][j].ln();
            site4[j * 4 + 1] = site_likelihoods[1][j].ln();
            site4[j * 4 + 2] = site_likelihoods[2][j].ln();
        }
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        let n_support = unsafe {
            crate::kernels::ft_sh_support(n_pos, n_bootstrap, col.as_ptr(), loglk.as_ptr(), site4.as_ptr(), delta)
        };
        return n_support as f64 / n_bootstrap as f64;
    }

    let siteloglk: [Vec<f64>; 3] =
        std::array::from_fn(|i| (0..np).map(|j| site_likelihoods[i][j].ln()).collect());

    let mut n_support = 0i32;
    for i_boot in 0..n_bootstrap as usize {
        let mut resampled = [-loglk[0], -loglk[1], -loglk[2]];
        for j in 0..np {
            let pos = col[i_boot * l_pos + j] as usize;
            for i in 0..3 {
                resampled[i] += siteloglk[i][pos];
            }
        }
        let mut i_best = 0usize;
        for i in 1..3 {
            if resampled[i] > resampled[i_best] {
                i_best = i;
            }
        }
        let resample1 = resampled[i_best] - resampled[(i_best + 1) % 3];
        let resample2 = resampled[i_best] - resampled[(i_best + 2) % 3];
        let resample_delta = if resample1 < resample2 { resample1 } else { resample2 };
        if resample_delta < delta {
            n_support += 1;
        }
    }
    n_support as f64 / n_bootstrap as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sh_support_counts() {
        let _g = crate::opts::test_guard();
        // 2 sites, topology 0 clearly best; resampling column 0 twice keeps it best
        let site: [Vec<f64>; 3] = [vec![0.5, 0.5], vec![0.1, 0.4], vec![0.2, 0.3]];
        let loglk = [site[0].iter().map(|x| x.ln()).sum::<f64>(),
                     site[1].iter().map(|x| x.ln()).sum::<f64>(),
                     site[2].iter().map(|x| x.ln()).sum::<f64>()];
        let col = vec![0, 0, 1, 1];
        let s = sh_support(2, 2, &col, &loglk, [&site[0][..], &site[1][..], &site[2][..]]);
        // hand-computed: both replicates have resampled delta (0.405, 0.981) < delta 1.427
        assert_eq!(s, 1.0);
    }
}
