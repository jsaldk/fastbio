use std::io::Write;
use regex::Regex;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::tree::{TextRef, Tree, TreeType, NONE, parse_newick};

// ==================== nw_reroot ====================

pub struct RerootOpts {
    pub deroot: bool,
    pub lax: bool,
    pub labels: Vec<Vec<u8>>,
}

pub fn reroot_tree(input: &[u8], opts: &RerootOpts) -> Result<Vec<u8>, String> {
    let mut tree = parse_newick(input)?;
    let mut out = Vec::with_capacity(input.len() + 32);

    if opts.deroot {
        let root = tree.root;
        if tree.nodes[root as usize].child_count != 2 {
            let _ = writeln!(
                std::io::stderr(),
                "ERROR: can't deroot tree: root does not have two children."
            );
            return Ok(out);
        }
        let c1 = tree.nodes[root as usize].first_child;
        let c2 = tree.nodes[c1 as usize].next_sibling;
        let n1 = tree.nodes[c1 as usize].child_count;
        let n2 = tree.nodes[c2 as usize].child_count;
        if n1 == n2 {
            let _ = writeln!(
                std::io::stderr(),
                "ERROR: can't decide which of root's children is the outgroup."
            );
            return Ok(out);
        }
        let ingroup = if n1 > n2 { c1 } else { c2 };
        let ig_len = tree.length_f64(ingroup);
        if let Some(add_l) = ig_len {
            let mut ch = tree.nodes[ingroup as usize].first_child;
            while ch != NONE {
                if let Some(cl) = tree.length_f64(ch) {
                    tree.set_length_f64(ch, cl + add_l);
                }
                ch = tree.nodes[ch as usize].next_sibling;
            }
        }
        tree.splice_children_in_place(root, ingroup);
        tree.write_newick(root, &mut out);
        return Ok(out);
    }

    let target = if opts.labels.is_empty() {
        // Reroot on longest branch (first encountered in post-order on ties).
        let post = tree.postorder_from(tree.root);
        let mut best: Option<(u32, f64)> = None;
        for &u in &post {
            if u == tree.root {
                continue;
            }
            if let Some(len) = tree.length_f64(u) {
                match best {
                    None => best = Some((u, len)),
                    Some((_, bl)) if len > bl => best = Some((u, len)),
                    _ => {}
                }
            }
        }
        match best {
            Some((u, _)) => u,
            None => {
                let _ = writeln!(
                    std::io::stderr(),
                    "ERROR: tree has no branch lengths - cannot reroot on longest branch."
                );
                return Ok(out);
            }
        }
    } else {
        let post = tree.postorder_from(tree.root);
        let target_set: FxHashSet<&[u8]> = opts.labels.iter().map(|v| v.as_slice()).collect();
        let mut matched = Vec::new();
        for &u in &post {
            let lbl = tree.label(u);
            if !lbl.is_empty() && target_set.contains(lbl) {
                matched.push(u);
            }
        }
        if matched.is_empty() {
            let _ = writeln!(
                std::io::stderr(),
                "ERROR: none of the specified outgroup labels were found."
            );
            return Ok(out);
        }
        let mut lca = tree.lca_many(&matched).unwrap();
        if lca == tree.root {
            if !opts.lax {
                let _ = writeln!(
                    std::io::stderr(),
                    "ERROR: Outgroup's LCA is tree's root - cannot reroot. Try -l."
                );
                return Ok(out);
            }
            // Lax mode: try ingroup (all leaves NOT in target_set)
            let mut ingroup_nodes = Vec::new();
            for &u in &post {
                if tree.nodes[u as usize].is_leaf() {
                    let lbl = tree.label(u);
                    if !target_set.contains(lbl) {
                        ingroup_nodes.push(u);
                    }
                }
            }
            if ingroup_nodes.is_empty() {
                let _ = writeln!(
                    std::io::stderr(),
                    "ERROR: Outgroup's LCA is tree's root - cannot reroot."
                );
                return Ok(out);
            }
            lca = tree.lca_many(&ingroup_nodes).unwrap();
            if lca == tree.root {
                let _ = writeln!(
                    std::io::stderr(),
                    "ERROR: Both outgroup and ingroup LCA are tree's root - cannot reroot."
                );
                return Ok(out);
            }
        }
        lca
    };

    reroot_on_edge(&mut tree, target);
    tree.write_newick(tree.root, &mut out);
    Ok(out)
}

fn reroot_on_edge(tree: &mut Tree<'_>, target: u32) {
    let old_root = tree.root;
    if target == old_root {
        return;
    }

    // Collect path: path[0] = target, path[1] = parent(target), ..., path[k] = old_root
    let mut path = Vec::new();
    let mut cur = target;
    while cur != NONE {
        path.push(cur);
        if cur == old_root {
            break;
        }
        cur = tree.nodes[cur as usize].parent;
    }

    let k = path.len() - 1;
    let orig_lengths: Vec<TextRef> = path.iter().map(|&u| tree.nodes[u as usize].length).collect();
    let target_len_f64 = tree.length_f64(target);

    // Detach all edges along the path
    for j in 0..k {
        tree.remove_child(path[j + 1], path[j]);
    }

    // Reverse edges along path[1] -> path[2] -> ... -> path[k]
    for j in 1..k {
        let new_parent = path[j];
        let new_child = path[j + 1];
        tree.append_child(new_parent, new_child);
        tree.nodes[new_child as usize].length = orig_lengths[j];
    }

    // Create new root with two children: [target, other_side]
    let new_root = tree.add_node(NONE);
    let mut other_side = path[1];

    // Assign half branch length to target and other_side
    if let Some(tl) = target_len_f64 {
        let half = tl * 0.5;
        tree.set_length_f64(target, half);
        tree.set_length_f64(other_side, half);
    } else {
        tree.nodes[target as usize].length = TextRef::EMPTY;
        tree.nodes[other_side as usize].length = TextRef::EMPTY;
    }

    // If old_root now has only 1 child, splice out old_root and sum lengths
    if tree.nodes[old_root as usize].child_count == 1 {
        let rem = tree.nodes[old_root as usize].first_child;
        let rem_len = tree.length_f64(rem);
        let old_root_len = tree.length_f64(old_root);
        match (rem_len, old_root_len) {
            (Some(a), Some(b)) => tree.set_length_f64(rem, a + b),
            (None, Some(b)) => tree.set_length_f64(rem, b),
            _ => {}
        }
        if k == 1 {
            // path[1] IS old_root
            other_side = rem;
        } else {
            let p_of_old_root = path[k - 1];
            tree.replace_child(p_of_old_root, old_root, rem);
        }
    }

    tree.append_child(new_root, target);
    tree.append_child(new_root, other_side);
    tree.root = new_root;
}

// ==================== nw_prune ====================

pub struct PruneOpts {
    pub reverse: bool,
    pub labels: Vec<Vec<u8>>,
}

pub fn prune_tree(input: &[u8], opts: &PruneOpts) -> Result<Vec<u8>, String> {
    let mut tree = parse_newick(input)?;
    let post = tree.postorder_from(tree.root);

    let to_prune: Vec<u32> = if opts.reverse {
        let keep_set: FxHashSet<&[u8]> = opts.labels.iter().map(|v| v.as_slice()).collect();
        let mut v = Vec::new();
        for &u in &post {
            if tree.nodes[u as usize].is_leaf() {
                let lbl = tree.label(u);
                if !keep_set.contains(lbl) {
                    v.push(u);
                }
            }
        }
        v
    } else if opts.labels.len() <= 256 {
        let mut target_idx: FxHashMap<&[u8], usize> =
            FxHashMap::with_capacity_and_hasher(opts.labels.len(), Default::default());
        for (idx, lbl) in opts.labels.iter().enumerate() {
            target_idx.entry(lbl.as_slice()).or_insert(idx);
        }
        let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); opts.labels.len()];
        for &u in &post {
            let lbl = tree.label(u);
            if !lbl.is_empty() {
                if let Some(&idx) = target_idx.get(lbl) {
                    buckets[idx].push(u);
                }
            }
        }
        let mut v = Vec::with_capacity(opts.labels.len());
        for (idx, lbl) in opts.labels.iter().enumerate() {
            let first_idx = target_idx[lbl.as_slice()];
            if buckets[first_idx].is_empty() {
                let _ = writeln!(
                    std::io::stderr(),
                    "WARNING: label '{}' not found.",
                    String::from_utf8_lossy(lbl)
                );
            } else if idx == first_idx {
                v.extend_from_slice(&buckets[first_idx]);
            }
        }
        v
    } else {
        let mut label_nodes: FxHashMap<&[u8], Vec<u32>> =
            FxHashMap::with_capacity_and_hasher(tree.nodes.len(), Default::default());
        for &u in &post {
            let lbl = tree.label(u);
            if !lbl.is_empty() {
                label_nodes.entry(lbl).or_default().push(u);
            }
        }
        let mut v = Vec::new();
        for lbl in &opts.labels {
            match label_nodes.get(lbl.as_slice()) {
                Some(nodes) => v.extend_from_slice(nodes),
                None => {
                    let _ = writeln!(
                        std::io::stderr(),
                        "WARNING: label '{}' not found.",
                        String::from_utf8_lossy(lbl)
                    );
                }
            }
        }
        v
    };

    let mut alive = vec![true; tree.nodes.len()];
    for u in to_prune {
        if !alive[u as usize] {
            continue;
        }
        prune_node(&mut tree, u, &mut alive);
    }

    let mut out = Vec::with_capacity(input.len());
    tree.write_newick(tree.root, &mut out);
    Ok(out)
}

fn mark_subtree_dead(tree: &Tree<'_>, start: u32, alive: &mut [bool]) {
    let mut stack = vec![start];
    while let Some(u) = stack.pop() {
        if !alive[u as usize] {
            continue;
        }
        alive[u as usize] = false;
        let mut c = tree.nodes[u as usize].first_child;
        while c != NONE {
            stack.push(c);
            c = tree.nodes[c as usize].next_sibling;
        }
    }
}

fn prune_node(tree: &mut Tree<'_>, mut u: u32, alive: &mut [bool]) {
    loop {
        if u == tree.root {
            return;
        }
        let parent = tree.nodes[u as usize].parent;
        if parent == NONE {
            return;
        }
        mark_subtree_dead(tree, u, alive);
        tree.remove_child(parent, u);

        let rem_cnt = tree.nodes[parent as usize].child_count;
        if rem_cnt == 0 {
            // Parent became empty; climb and prune parent too (unless it's root)
            u = parent;
            continue;
        }
        if rem_cnt == 1 {
            let only_child = tree.nodes[parent as usize].first_child;
            if parent == tree.root {
                // Promote only_child to new root (preserving only_child's own label and length)
                tree.nodes[only_child as usize].parent = NONE;
                tree.nodes[only_child as usize].next_sibling = NONE;
                alive[parent as usize] = false;
                tree.root = only_child;
            } else {
                let gp = tree.nodes[parent as usize].parent;
                let cl = tree.length_f64(only_child);
                let pl = tree.length_f64(parent);
                match (cl, pl) {
                    (Some(a), Some(b)) => tree.set_length_f64(only_child, a + b),
                    (None, Some(b)) => tree.set_length_f64(only_child, b),
                    _ => {}
                }
                tree.replace_child(gp, parent, only_child);
                alive[parent as usize] = false;
            }
        }
        return;
    }
}

// ==================== nw_clade ====================

pub struct CladeOpts {
    pub context_levels: usize,
    pub monophyletic: bool,
    pub use_regex: bool,
    pub siblings: bool,
    pub args: Vec<Vec<u8>>,
    pub compiled_re: Option<Regex>,
}

/// Converts a POSIX Basic Regular Expression (BRE) into an equivalent Rust regex pattern.
pub fn bre_to_rust_regex(bre: &str) -> String {
    let mut out = String::with_capacity(bre.len() + 16);
    let chars: Vec<char> = bre.chars().collect();
    let mut i = 0;
    let mut in_bracket = false;

    while i < chars.len() {
        let c = chars[i];
        if in_bracket {
            out.push(c);
            if c == ']' {
                in_bracket = false;
            }
            i += 1;
            continue;
        }
        if c == '[' {
            in_bracket = true;
            out.push(c);
            i += 1;
            if i < chars.len() && chars[i] == '^' {
                out.push('^');
                i += 1;
            }
            if i < chars.len() && chars[i] == ']' {
                out.push(']');
                i += 1;
            }
            continue;
        }
        if c == '\\' && i + 1 < chars.len() {
            let next = chars[i + 1];
            match next {
                '(' | ')' | '|' | '{' | '}' | '+' | '?' => out.push(next),
                _ => {
                    out.push('\\');
                    out.push(next);
                }
            }
            i += 2;
            continue;
        }
        match c {
            '(' | ')' | '|' | '{' | '}' | '+' | '?' => {
                out.push('\\');
                out.push(c);
            }
            _ => out.push(c),
        }
        i += 1;
    }
    out
}

pub fn clade_tree(input: &[u8], opts: &CladeOpts) -> Result<Vec<u8>, String> {
    let tree = parse_newick(input)?;
    let post = tree.postorder_from(tree.root);
    let mut matched = Vec::new();

    if opts.use_regex {
        let re = opts.compiled_re.as_ref().unwrap();
        for &u in &post {
            let lbl = tree.label(u);
            if !lbl.is_empty() {
                if let Ok(s) = std::str::from_utf8(lbl) {
                    if re.is_match(s) {
                        matched.push(u);
                    }
                }
            }
        }
        if matched.is_empty() {
            let pat = opts
                .args
                .first()
                .map(|v| String::from_utf8_lossy(v))
                .unwrap_or_default();
            let _ = writeln!(std::io::stderr(), "WARNING: no match for regexp /{}/", pat);
            return Ok(Vec::new());
        }
    } else {
        let target_set: FxHashSet<&[u8]> = opts.args.iter().map(|v| v.as_slice()).collect();
        for &u in &post {
            let lbl = tree.label(u);
            if !lbl.is_empty() && target_set.contains(lbl) {
                matched.push(u);
            }
        }
        if matched.is_empty() {
            return Ok(Vec::new());
        }
    }

    let mut clade_root = tree.lca_many(&matched).unwrap();

    if opts.monophyletic {
        // Monophyletic check: every leaf in clade_root must be in matched, and no extra non-leaf matches.
        let clade_post = tree.postorder_from(clade_root);
        let leaf_cnt = clade_post
            .iter()
            .filter(|&&u| tree.nodes[u as usize].is_leaf())
            .count();
        let all_leaves = matched.iter().all(|&u| tree.nodes[u as usize].is_leaf());
        if !all_leaves || leaf_cnt != matched.len() {
            return Ok(Vec::new());
        }
    }

    for _ in 0..opts.context_levels {
        let p = tree.nodes[clade_root as usize].parent;
        if p == NONE {
            break;
        }
        clade_root = p;
    }

    let mut out = Vec::with_capacity(input.len() / 2);
    if opts.siblings {
        let p = tree.nodes[clade_root as usize].parent;
        if p != NONE {
            let mut c = tree.nodes[p as usize].first_child;
            while c != NONE {
                if c != clade_root {
                    tree.write_newick(c, &mut out);
                }
                c = tree.nodes[c as usize].next_sibling;
            }
        }
    } else {
        tree.write_newick(clade_root, &mut out);
    }

    Ok(out)
}

// ==================== nw_order ====================

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum OrderCriterion {
    Alpha,
    NumDesc,
    Deladderize,
}

pub struct OrderOpts {
    pub criterion: OrderCriterion,
    pub reverse: bool,
}

pub fn order_tree(input: &[u8], opts: &OrderOpts) -> Result<Vec<u8>, String> {
    let mut tree = parse_newick(input)?;
    let post = tree.postorder_from(tree.root);
    let n = tree.nodes.len();

    match opts.criterion {
        OrderCriterion::Alpha => {
            let mut key_node = vec![0u32; n];
            let mut children = Vec::new();
            for &u in &post {
                if tree.nodes[u as usize].is_leaf() {
                    key_node[u as usize] = u;
                } else {
                    children.clear();
                    let mut c = tree.nodes[u as usize].first_child;
                    while c != NONE {
                        children.push(c);
                        c = tree.nodes[c as usize].next_sibling;
                    }
                    children.sort_by(|&a, &b| {
                        let la = tree.label(key_node[a as usize]);
                        let lb = tree.label(key_node[b as usize]);
                        if opts.reverse { lb.cmp(la) } else { la.cmp(lb) }
                    });
                    tree.set_children(u, &children);
                    key_node[u as usize] = if !tree.label(u).is_empty() {
                        u
                    } else {
                        key_node[children[0] as usize]
                    };
                }
            }
        }
        OrderCriterion::NumDesc => {
            let mut leaf_cnt = vec![0u32; n];
            let mut children = Vec::new();
            for &u in &post {
                if tree.nodes[u as usize].is_leaf() {
                    leaf_cnt[u as usize] = 1;
                } else {
                    children.clear();
                    let mut sum = 0u32;
                    let mut c = tree.nodes[u as usize].first_child;
                    while c != NONE {
                        children.push(c);
                        sum += leaf_cnt[c as usize];
                        c = tree.nodes[c as usize].next_sibling;
                    }
                    children.sort_by(|&a, &b| {
                        let ca = leaf_cnt[a as usize];
                        let cb = leaf_cnt[b as usize];
                        if opts.reverse { cb.cmp(&ca) } else { ca.cmp(&cb) }
                    });
                    tree.set_children(u, &children);
                    leaf_cnt[u as usize] = sum;
                }
            }
        }
        OrderCriterion::Deladderize => {
            let mut leaf_cnt = vec![0u32; n];
            let mut children = Vec::new();
            // Alternates ASC/DESC on each internal node in post-order (1st internal node ASC, 2nd DESC, ...)
            // matching Newick Utilities 1.6 on binary trees.
            let mut asc = true;
            for &u in &post {
                if tree.nodes[u as usize].is_leaf() {
                    leaf_cnt[u as usize] = 1;
                } else {
                    children.clear();
                    let mut sum = 0u32;
                    let mut c = tree.nodes[u as usize].first_child;
                    while c != NONE {
                        children.push(c);
                        sum += leaf_cnt[c as usize];
                        c = tree.nodes[c as usize].next_sibling;
                    }
                    let cur_asc = if opts.reverse { !asc } else { asc };
                    children.sort_by(|&a, &b| {
                        let ca = leaf_cnt[a as usize];
                        let cb = leaf_cnt[b as usize];
                        if cur_asc { ca.cmp(&cb) } else { cb.cmp(&ca) }
                    });
                    asc = !asc;
                    tree.set_children(u, &children);
                    leaf_cnt[u as usize] = sum;
                }
            }
        }
    }

    let mut out = Vec::with_capacity(input.len() + 4);
    tree.write_newick(tree.root, &mut out);
    Ok(out)
}

// ==================== nw_condense ====================

pub fn condense_tree(input: &[u8]) -> Result<Vec<u8>, String> {
    let mut tree = parse_newick(input)?;
    let post = tree.postorder_from(tree.root);
    let n = tree.nodes.len();
    // Some(TextRef) if subtree is pure (all leaves share exact same label), None otherwise.
    let mut pure: Vec<Option<TextRef>> = vec![None; n];

    for &u in &post {
        if tree.nodes[u as usize].is_leaf() {
            pure[u as usize] = Some(tree.nodes[u as usize].label);
        } else {
            let mut c = tree.nodes[u as usize].first_child;
            let first_p = pure[c as usize];
            let mut all_same = first_p.is_some();
            if let Some(fp) = first_p {
                let fp_bytes = fp.get(tree.input, &tree.extra);
                c = tree.nodes[c as usize].next_sibling;
                while c != NONE {
                    match pure[c as usize] {
                        Some(cp) if cp.get(tree.input, &tree.extra) == fp_bytes => {}
                        _ => {
                            all_same = false;
                            break;
                        }
                    }
                    c = tree.nodes[c as usize].next_sibling;
                }
                if all_same {
                    // Collapse pure clade into a single leaf keeping parent edge length.
                    tree.nodes[u as usize].first_child = NONE;
                    tree.nodes[u as usize].last_child = NONE;
                    tree.nodes[u as usize].child_count = 0;
                    tree.nodes[u as usize].label = fp;
                    pure[u as usize] = Some(fp);
                }
            }
        }
    }

    let mut out = Vec::with_capacity(input.len());
    tree.write_newick(tree.root, &mut out);
    Ok(out)
}

// ==================== nw_rename ====================

pub struct RenameOpts {
    pub leaves_only: bool,
    pub map: FxHashMap<Vec<u8>, Vec<u8>>,
}

pub fn rename_tree(input: &[u8], opts: &RenameOpts) -> Result<Vec<u8>, String> {
    let mut tree = parse_newick(input)?;
    let post = tree.postorder_from(tree.root);

    for &u in &post {
        if opts.leaves_only && !tree.nodes[u as usize].is_leaf() {
            continue;
        }
        let lbl = tree.label(u);
        if let Some(new_lbl) = opts.map.get(lbl) {
            let tr = tree.alloc_extra(new_lbl);
            tree.nodes[u as usize].label = tr;
        }
    }

    let mut out = Vec::with_capacity(input.len() + 64);
    tree.write_newick(tree.root, &mut out);
    Ok(out)
}

// ==================== nw_trim ====================

pub struct TrimOpts {
    pub by_ancestors: bool,
    pub max_depth: f64,
    pub max_ancestors: usize,
}

pub fn trim_tree(input: &[u8], opts: &TrimOpts) -> Result<Vec<u8>, String> {
    let mut tree = parse_newick(input)?;
    if opts.by_ancestors {
        let limit = opts.max_ancestors.max(1);
        let mut stack: Vec<(u32, usize)> = Vec::with_capacity(128);
        stack.push((tree.root, 0));
        while let Some((u, anc)) = stack.pop() {
            if anc >= limit {
                tree.nodes[u as usize].first_child = NONE;
                tree.nodes[u as usize].last_child = NONE;
                tree.nodes[u as usize].child_count = 0;
                continue;
            }
            let mut c = tree.nodes[u as usize].first_child;
            while c != NONE {
                stack.push((c, anc + 1));
                c = tree.nodes[c as usize].next_sibling;
            }
        }
    } else if tree.tree_type() != TreeType::Cladogram {
        let max_d = opts.max_depth;
        let mut stack: Vec<(u32, f64)> = Vec::with_capacity(128);
        stack.push((tree.root, 0.0));
        while let Some((u, u_depth)) = stack.pop() {
            let mut c = tree.nodes[u as usize].first_child;
            while c != NONE {
                let next_c = tree.nodes[c as usize].next_sibling;
                if let Some(len) = tree.length_f64(c) {
                    let c_depth = u_depth + len;
                    if c_depth > max_d {
                        let new_len = (max_d - u_depth).max(0.0);
                        tree.set_length_f64(c, new_len);
                        tree.nodes[c as usize].first_child = NONE;
                        tree.nodes[c as usize].last_child = NONE;
                        tree.nodes[c as usize].child_count = 0;
                    } else {
                        stack.push((c, c_depth));
                    }
                } else {
                    stack.push((c, u_depth));
                }
                c = next_c;
            }
        }
    }

    let mut out = Vec::with_capacity(input.len());
    tree.write_newick(tree.root, &mut out);
    Ok(out)
}
