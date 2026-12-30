//! Tree helpers: SetupABCD, Sibling, RootSiblings, traversal, up-profiles, PathToRoot.
//! (FastTree.c 7031-7093, 9335-9487)
//! OWNER: agent F
use crate::opts::opts;
use crate::types::*;

/// profiles: Some(out) to fetch/compute the 4 profiles (Arc clones; the 4th is an
/// up-profile unless node's parent is root). up: required when profiles is Some.
pub fn setup_abcd(nj: &Nj, node: i32, profiles: Option<&mut [Option<ProfileRef>; 4]>,
                  up: Option<&mut UpProfiles>, node_abcd: &mut [i32; 4], use_ml: bool) {
    let parent = nj.parent[node as usize];
    assert!(parent >= 0);
    assert!(nj.child[node as usize].n_child == 2);
    node_abcd[0] = nj.child[node as usize].child[0]; /*A*/
    node_abcd[1] = nj.child[node as usize].child[1]; /*B*/

    let profile4: Option<ProfileRef>;
    if parent == nj.root {
        let mut sibs = [0i32; 2];
        root_siblings(nj, node, &mut sibs);
        node_abcd[2] = sibs[0];
        node_abcd[3] = sibs[1];
        let Some(profiles) = profiles else { return };
        profile4 = nj.profiles[sibs[1] as usize].clone();
        assert!(up.is_some());
        for i in 0..3 {
            profiles[i] = nj.profiles[node_abcd[i] as usize].clone();
        }
        profiles[3] = profile4;
    } else {
        node_abcd[2] = sibling(nj, node);
        assert!(node_abcd[2] >= 0);
        node_abcd[3] = parent;
        let Some(profiles) = profiles else { return };
        let up = up.expect("setup_abcd: upProfiles required");
        profile4 = Some(get_up_profile(up, nj, parent, use_ml));
        for i in 0..3 {
            profiles[i] = nj.profiles[node_abcd[i] as usize].clone();
        }
        profiles[3] = profile4;
    }
}

/// At root, no unique sibling so returns -1
pub fn sibling(nj: &Nj, node: i32) -> i32 {
    let parent = nj.parent[node as usize];
    if parent < 0 || parent == nj.root {
        return -1;
    }
    let ch = &nj.child[parent as usize];
    for i_child in 0..ch.n_child as usize {
        if ch.child[i_child] != node {
            return ch.child[i_child];
        }
    }
    unreachable!("Sibling: node not found among parent's children");
}

pub fn root_siblings(nj: &Nj, node: i32, sibs: &mut [i32; 2]) {
    assert!(nj.parent[node as usize] == nj.root);
    let ch = &nj.child[nj.root as usize];
    assert!(ch.n_child == 3);

    let mut n_sibs = 0usize;
    for i_child in 0..ch.n_child as usize {
        let child = ch.child[i_child];
        if child != node {
            sibs[n_sibs] = child;
            n_sibs += 1;
        }
    }
    assert!(n_sibs == 2);
}

pub fn init_traversal(nj: &Nj) -> Traversal {
    vec![false; nj.maxnodes as usize]
}

pub fn skip_traversal_into(node: i32, traversal: &mut Traversal) {
    traversal[node as usize] = true;
}

/// Returns the next node in postorder, or -1 when done. If p_up is given and the
/// walk moves up into an already-visited node (topology changed), that node is
/// returned with *p_up = true.
pub fn traverse_postorder(lastnode: i32, nj: &Nj, traversal: &mut Traversal, mut p_up: Option<&mut bool>) -> i32 {
    let mut node = lastnode;
    if let Some(u) = p_up.as_deref_mut() {
        *u = false;
    }
    loop {
        assert!(node >= 0);

        /* move to a child if possible */
        let mut found = false;
        let ch = &nj.child[node as usize];
        for i_child in 0..ch.n_child as usize {
            let child = ch.child[i_child];
            if !traversal[child as usize] {
                node = child;
                found = true;
                break;
            }
        }
        if found {
            continue; /* keep moving down */
        }
        if !traversal[node as usize] {
            traversal[node as usize] = true;
            return node;
        }
        /* If we've already done this node, need to move up */
        if node == nj.root {
            return -1; /* nowhere to go -- done traversing */
        }
        node = nj.parent[node as usize];
        /* If we go up to someplace that was already marked as visited, this is due
        to a change in topology, so return it marked as "up" */
        if let Some(u) = p_up.as_deref_mut() {
            if traversal[node as usize] {
                *u = true;
                return node;
            }
        }
    }
}

pub fn up_profiles(nj: &Nj) -> UpProfiles {
    vec![None; nj.maxnodes as usize]
}

pub fn get_up_profile(up: &mut UpProfiles, nj: &Nj, outnode: i32, use_ml: bool) -> ProfileRef {
    assert!(outnode != nj.root && outnode >= nj.n_seq); /* not for root or leaves */
    if let Some(p) = &up[outnode as usize] {
        return p.clone();
    }

    let mut depth = 0i32;
    let path = path_to_root(nj, outnode, &mut depth);
    /* depth-1 is root */
    let mut i = depth - 2;
    while i >= 0 {
        let node = path[i as usize];

        if up[node as usize].is_none() {
            /* Note -- SetupABCD may call GetUpProfile, but it should do it farther
            up in the path to the root */
            let mut profs: [Option<ProfileRef>; 4] = [None, None, None, None];
            let mut node_abcd = [0i32; 4];
            setup_abcd(nj, node, Some(&mut profs), Some(&mut *up), &mut node_abcd, use_ml);
            let p0 = profs[0].as_deref().expect("missing profile A");
            let p1 = profs[1].as_deref().expect("missing profile B");
            let p2 = profs[2].as_deref().expect("missing profile C");
            let p3 = profs[3].as_deref().expect("missing profile D");
            if use_ml {
                /* If node is a child of root, then the 4th profile is of the 2nd root-sibling of node
                Otherwise, the 4th profile is the up-profile of the parent of node, and that
                is the branch-length we need */
                let len_c = nj.branchlength[node_abcd[2] as usize];
                let len_d = nj.branchlength[node_abcd[3] as usize];
                if opts().verbose > 3 {
                    eprintln!("Computing UpProfile for node {} with lenC {:.4} lenD {:.4} pair-loglk {:.3}",
                              node, len_c, len_d,
                              crate::ml::pair_log_lk(p2, p3, len_c + len_d, nj.n_pos, nj.transmat.as_deref(),
                                                     &nj.rates, None));
                    crate::io::print_nj_internal(&mut std::io::stderr(), nj, true);
                }
                up[node as usize] = Some(crate::ml::posterior_profile(p2, p3, len_c, len_d,
                                                                      nj.transmat.as_deref(), &nj.rates,
                                                                      nj.n_pos, nj.n_constraints));
            } else {
                let weight = crate::nni::quartet_weight([p2, p3, p0, p1], nj.distance_matrix.as_ref(), nj.n_pos);
                if opts().verbose > 3 {
                    eprintln!("Compute upprofile of {} from {} and parents (vs. children {} {}) with weight {:.3}",
                              node, node_abcd[2], node_abcd[0], node_abcd[1], weight);
                }
                up[node as usize] = Some(crate::nni::average_profile_memo(p2, p3, nj.n_pos, nj.n_constraints,
                                                                          nj.distance_matrix.as_ref(), weight));
            }
        }
        i -= 1;
    }
    up[outnode as usize].clone().expect("GetUpProfile: up-profile not computed")
}

pub fn delete_up_profile(up: &mut UpProfiles, nj: &Nj, node: i32) {
    assert!(node >= 0 && node < nj.maxnodes);
    up[node as usize] = None;
}

/// FreeUpProfiles: drops all up-profiles (with the upstream verbose>=3 report).
pub fn free_up_profiles(up: UpProfiles, nj: &Nj) {
    let mut n_used = 0;
    for i in 0..nj.maxnodes as usize {
        if up[i].is_some() {
            n_used += 1;
        }
    }
    drop(up);
    if opts().verbose >= 3 {
        eprintln!("FreeUpProfiles -- freed {}", n_used);
    }
}

/// Returns the path node, parent(node), ..., root; depth = its length.
pub fn path_to_root(nj: &Nj, node: i32, depth: &mut i32) -> Vec<i32> {
    let mut path = Vec::new();
    let mut ancestor = node;
    while ancestor >= 0 {
        path.push(ancestor);
        ancestor = nj.parent[ancestor as usize];
    }
    *depth = path.len() as i32;
    path
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 4 leaves; node 4 = (0,1); root 5 = (4,2,3)
    fn small_tree() -> Nj {
        let mut nj = Nj { n_seq: 4, maxnode: 6, maxnodes: 6, root: 5, ..Default::default() };
        nj.parent = vec![4, 4, 5, 5, 5, -1];
        nj.child = vec![Children::default(); 6];
        nj.child[4] = Children { n_child: 2, child: [0, 1, -1] };
        nj.child[5] = Children { n_child: 3, child: [4, 2, 3] };
        nj
    }

    #[test]
    fn postorder_and_siblings() {
        let _g = crate::opts::test_guard();
        let nj = small_tree();
        let mut t = init_traversal(&nj);
        let mut order = Vec::new();
        let mut node = nj.root;
        loop {
            node = traverse_postorder(node, &nj, &mut t, None);
            if node < 0 {
                break;
            }
            order.push(node);
        }
        assert_eq!(order, vec![0, 1, 4, 2, 3, 5]);
        assert_eq!(sibling(&nj, 0), 1);
        assert_eq!(sibling(&nj, 4), -1);
        let mut sibs = [0; 2];
        root_siblings(&nj, 2, &mut sibs);
        assert_eq!(sibs, [4, 3]);
        let mut depth = 0;
        assert_eq!(path_to_root(&nj, 1, &mut depth), vec![1, 4, 5]);
        assert_eq!(depth, 3);
        let mut abcd = [0; 4];
        setup_abcd(&nj, 4, None, None, &mut abcd, false);
        assert_eq!(abcd, [0, 1, 2, 3]);
    }

    #[test]
    fn postorder_reports_up_after_swap() {
        let _g = crate::opts::test_guard();
        let mut nj = small_tree();
        let mut t = init_traversal(&nj);
        let mut up = false;
        let n = traverse_postorder(nj.root, &nj, &mut t, Some(&mut up));
        assert_eq!((n, up), (0, false));
        let n = traverse_postorder(n, &nj, &mut t, Some(&mut up));
        assert_eq!((n, up), (1, false));
        let n = traverse_postorder(n, &nj, &mut t, Some(&mut up));
        assert_eq!((n, up), (4, false));
        // swap leaf 1 (under 4) with leaf 2 (under root), as an NNI would
        crate::nni::replace_child(&mut nj, 4, 1, 2);
        crate::nni::replace_child(&mut nj, 5, 2, 1);
        // walk from 4: child 2 unvisited -> visit 2, then back up into visited 4 => up
        let n = traverse_postorder(n, &nj, &mut t, Some(&mut up));
        assert_eq!((n, up), (2, false));
        let n = traverse_postorder(n, &nj, &mut t, Some(&mut up));
        assert_eq!((n, up), (4, true));
    }
}
