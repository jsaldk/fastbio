use std::io::Write;
use regex::Regex;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::tree::{NONE, TextRef, Tree, TreeScratch, TreeType, parse_newick_with_bufs};

// ==================== nw_reroot ====================

pub struct RerootOpts {
    pub deroot: bool,
    pub lax: bool,
    pub labels: Vec<Vec<u8>>,
    pub label_set: FxHashSet<Vec<u8>>,
}

impl RerootOpts {
    pub fn new(deroot: bool, lax: bool, labels: Vec<Vec<u8>>) -> Self {
        let label_set: FxHashSet<Vec<u8>> = labels.iter().cloned().collect();
        Self {
            deroot,
            lax,
            labels,
            label_set,
        }
    }
}

pub fn reroot_tree_into(
    input: &[u8],
    opts: &RerootOpts,
    scratch: &mut TreeScratch,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let nodes = std::mem::take(&mut scratch.nodes);
    let extra = std::mem::take(&mut scratch.extra);
    let mut tree = parse_newick_with_bufs(input, nodes, extra)?;

    if opts.deroot {
        let root = tree.root;
        if tree.nodes[root as usize].child_count != 2 {
            let _ = writeln!(
                std::io::stderr(),
                "ERROR: can't deroot tree: root does not have two children."
            );
            let (nb, eb) = tree.into_bufs();
            scratch.nodes = nb;
            scratch.extra = eb;
            return Ok(());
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
            let (nb, eb) = tree.into_bufs();
            scratch.nodes = nb;
            scratch.extra = eb;
            return Ok(());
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
        tree.write_newick_into(root, out, &mut scratch.stack);
        let (nb, eb) = tree.into_bufs();
        scratch.nodes = nb;
        scratch.extra = eb;
        return Ok(());
    }

    tree.postorder_from_into(tree.root, &mut scratch.order, &mut scratch.stack);
    let target = if opts.labels.is_empty() {
        let mut best: Option<(u32, f64)> = None;
        for &u in &scratch.order {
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
                let (nb, eb) = tree.into_bufs();
                scratch.nodes = nb;
                scratch.extra = eb;
                return Ok(());
            }
        }
    } else {
        scratch.children.clear();
        for &u in &scratch.order {
            let lbl = tree.label(u);
            if !lbl.is_empty() && opts.label_set.contains(lbl) {
                scratch.children.push(u);
            }
        }
        if scratch.children.is_empty() {
            let _ = writeln!(
                std::io::stderr(),
                "ERROR: none of the specified outgroup labels were found."
            );
            let (nb, eb) = tree.into_bufs();
            scratch.nodes = nb;
            scratch.extra = eb;
            return Ok(());
        }
        let mut lca = tree
            .lca_many_into(&scratch.children, &mut scratch.depths, &mut scratch.u32_stack)
            .unwrap();
        if lca == tree.root {
            if !opts.lax {
                let _ = writeln!(
                    std::io::stderr(),
                    "ERROR: Outgroup's LCA is tree's root - cannot reroot. Try -l."
                );
                let (nb, eb) = tree.into_bufs();
                scratch.nodes = nb;
                scratch.extra = eb;
                return Ok(());
            }
            scratch.children.clear();
            for &u in &scratch.order {
                if tree.nodes[u as usize].is_leaf() {
                    let lbl = tree.label(u);
                    if !opts.label_set.contains(lbl) {
                        scratch.children.push(u);
                    }
                }
            }
            if scratch.children.is_empty() {
                let _ = writeln!(
                    std::io::stderr(),
                    "ERROR: Outgroup's LCA is tree's root - cannot reroot."
                );
                let (nb, eb) = tree.into_bufs();
                scratch.nodes = nb;
                scratch.extra = eb;
                return Ok(());
            }
            lca = tree
                .lca_many_into(&scratch.children, &mut scratch.depths, &mut scratch.u32_stack)
                .unwrap();
            if lca == tree.root {
                let _ = writeln!(
                    std::io::stderr(),
                    "ERROR: Both outgroup and ingroup LCA are tree's root - cannot reroot."
                );
                let (nb, eb) = tree.into_bufs();
                scratch.nodes = nb;
                scratch.extra = eb;
                return Ok(());
            }
        }
        lca
    };

    reroot_on_edge(
        &mut tree,
        target,
        &mut scratch.path,
        &mut scratch.extra_refs,
    );
    tree.write_newick_into(tree.root, out, &mut scratch.stack);
    let (nb, eb) = tree.into_bufs();
    scratch.nodes = nb;
    scratch.extra = eb;
    Ok(())
}

#[cfg(test)]
pub fn reroot_tree(input: &[u8], opts: &RerootOpts) -> Result<Vec<u8>, String> {
    let mut scratch = TreeScratch::default();
    let mut out = Vec::with_capacity(input.len() + 32);
    reroot_tree_into(input, opts, &mut scratch, &mut out)?;
    Ok(out)
}

fn reroot_on_edge(
    tree: &mut Tree<'_>,
    target: u32,
    path: &mut Vec<u32>,
    orig_lengths: &mut Vec<TextRef>,
) {
    let old_root = tree.root;
    if target == old_root {
        return;
    }

    path.clear();
    let mut cur = target;
    while cur != NONE {
        path.push(cur);
        if cur == old_root {
            break;
        }
        cur = tree.nodes[cur as usize].parent;
    }

    let k = path.len() - 1;
    orig_lengths.clear();
    orig_lengths.extend(path.iter().map(|&u| tree.nodes[u as usize].length));
    let target_len_f64 = tree.length_f64(target);

    for j in 0..k {
        tree.remove_child(path[j + 1], path[j]);
    }

    for j in 1..k {
        let new_parent = path[j];
        let new_child = path[j + 1];
        tree.append_child(new_parent, new_child);
        tree.nodes[new_child as usize].length = orig_lengths[j];
    }

    let new_root = tree.add_node(NONE);
    let mut other_side = path[1];

    if let Some(tl) = target_len_f64 {
        let half = tl * 0.5;
        tree.set_length_f64(target, half);
        tree.set_length_f64(other_side, half);
    } else {
        tree.nodes[target as usize].length = TextRef::EMPTY;
        tree.nodes[other_side as usize].length = TextRef::EMPTY;
    }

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
    pub label_set: FxHashSet<Vec<u8>>,
    pub target_idx: FxHashMap<Vec<u8>, usize>,
}

impl PruneOpts {
    pub fn new(reverse: bool, labels: Vec<Vec<u8>>) -> Self {
        let label_set: FxHashSet<Vec<u8>> = labels.iter().cloned().collect();
        let mut target_idx: FxHashMap<Vec<u8>, usize> =
            FxHashMap::with_capacity_and_hasher(labels.len(), Default::default());
        for (idx, lbl) in labels.iter().enumerate() {
            target_idx.entry(lbl.clone()).or_insert(idx);
        }
        Self {
            reverse,
            labels,
            label_set,
            target_idx,
        }
    }
}

pub fn prune_tree_into(
    input: &[u8],
    opts: &PruneOpts,
    scratch: &mut TreeScratch,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let nodes = std::mem::take(&mut scratch.nodes);
    let extra = std::mem::take(&mut scratch.extra);
    let mut tree = parse_newick_with_bufs(input, nodes, extra)?;
    tree.postorder_from_into(tree.root, &mut scratch.order, &mut scratch.stack);

    scratch.path.clear();
    if opts.reverse {
        for &u in &scratch.order {
            if tree.nodes[u as usize].is_leaf() {
                let lbl = tree.label(u);
                if !opts.label_set.contains(lbl) {
                    scratch.path.push(u);
                }
            }
        }
    } else if opts.labels.len() <= 256 {
        let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); opts.labels.len()];
        for &u in &scratch.order {
            let lbl = tree.label(u);
            if !lbl.is_empty()
                && let Some(&idx) = opts.target_idx.get(lbl)
            {
                buckets[idx].push(u);
            }
        }
        for (idx, lbl) in opts.labels.iter().enumerate() {
            let first_idx = opts.target_idx[lbl.as_slice()];
            if buckets[first_idx].is_empty() {
                let _ = writeln!(
                    std::io::stderr(),
                    "WARNING: label '{}' not found.",
                    String::from_utf8_lossy(lbl)
                );
            } else if idx == first_idx {
                scratch.path.extend_from_slice(&buckets[first_idx]);
            }
        }
    } else {
        let mut label_nodes: FxHashMap<&[u8], Vec<u32>> =
            FxHashMap::with_capacity_and_hasher(tree.nodes.len(), Default::default());
        for &u in &scratch.order {
            let lbl = tree.label(u);
            if !lbl.is_empty() {
                label_nodes.entry(lbl).or_default().push(u);
            }
        }
        for lbl in &opts.labels {
            match label_nodes.get(lbl.as_slice()) {
                Some(nodes) => scratch.path.extend_from_slice(nodes),
                None => {
                    let _ = writeln!(
                        std::io::stderr(),
                        "WARNING: label '{}' not found.",
                        String::from_utf8_lossy(lbl)
                    );
                }
            }
        }
    }

    scratch.bool_buf.clear();
    scratch.bool_buf.resize(tree.nodes.len(), true);
    for i in 0..scratch.path.len() {
        let u = scratch.path[i];
        if !scratch.bool_buf[u as usize] {
            continue;
        }
        prune_node(&mut tree, u, &mut scratch.bool_buf, &mut scratch.u32_stack);
    }

    tree.write_newick_into(tree.root, out, &mut scratch.stack);
    let (nb, eb) = tree.into_bufs();
    scratch.nodes = nb;
    scratch.extra = eb;
    Ok(())
}

#[cfg(test)]
pub fn prune_tree(input: &[u8], opts: &PruneOpts) -> Result<Vec<u8>, String> {
    let mut scratch = TreeScratch::default();
    let mut out = Vec::with_capacity(input.len());
    prune_tree_into(input, opts, &mut scratch, &mut out)?;
    Ok(out)
}

fn mark_subtree_dead(tree: &Tree<'_>, start: u32, alive: &mut [bool], stack: &mut Vec<u32>) {
    stack.clear();
    stack.push(start);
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

fn prune_node(tree: &mut Tree<'_>, mut u: u32, alive: &mut [bool], stack: &mut Vec<u32>) {
    loop {
        if u == tree.root {
            return;
        }
        let parent = tree.nodes[u as usize].parent;
        if parent == NONE {
            return;
        }
        mark_subtree_dead(tree, u, alive, stack);
        tree.remove_child(parent, u);

        let rem_cnt = tree.nodes[parent as usize].child_count;
        if rem_cnt == 0 {
            u = parent;
            continue;
        }
        if rem_cnt == 1 {
            let only_child = tree.nodes[parent as usize].first_child;
            if parent == tree.root {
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
    pub arg_set: FxHashSet<Vec<u8>>,
    pub compiled_re: Option<Regex>,
}

impl CladeOpts {
    pub fn new(
        context_levels: usize,
        monophyletic: bool,
        use_regex: bool,
        siblings: bool,
        args: Vec<Vec<u8>>,
        compiled_re: Option<Regex>,
    ) -> Self {
        let arg_set: FxHashSet<Vec<u8>> = if !use_regex {
            args.iter().cloned().collect()
        } else {
            FxHashSet::default()
        };
        Self {
            context_levels,
            monophyletic,
            use_regex,
            siblings,
            args,
            arg_set,
            compiled_re,
        }
    }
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

pub fn clade_tree_into(
    input: &[u8],
    opts: &CladeOpts,
    scratch: &mut TreeScratch,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let nodes = std::mem::take(&mut scratch.nodes);
    let extra = std::mem::take(&mut scratch.extra);
    let tree = parse_newick_with_bufs(input, nodes, extra)?;
    tree.postorder_from_into(tree.root, &mut scratch.order, &mut scratch.stack);
    scratch.children.clear();

    if opts.use_regex {
        let re = opts.compiled_re.as_ref().unwrap();
        for &u in &scratch.order {
            let lbl = tree.label(u);
            if !lbl.is_empty()
                && let Ok(s) = std::str::from_utf8(lbl)
                && re.is_match(s)
            {
                scratch.children.push(u);
            }
        }
        if scratch.children.is_empty() {
            let pat = opts
                .args
                .first()
                .map(|v| String::from_utf8_lossy(v))
                .unwrap_or_default();
            let _ = writeln!(std::io::stderr(), "WARNING: no match for regexp /{}/", pat);
            let (nb, eb) = tree.into_bufs();
            scratch.nodes = nb;
            scratch.extra = eb;
            return Ok(());
        }
    } else {
        for &u in &scratch.order {
            let lbl = tree.label(u);
            if !lbl.is_empty() && opts.arg_set.contains(lbl) {
                scratch.children.push(u);
            }
        }
        if scratch.children.is_empty() {
            let (nb, eb) = tree.into_bufs();
            scratch.nodes = nb;
            scratch.extra = eb;
            return Ok(());
        }
    }

    let mut clade_root = tree
        .lca_many_into(&scratch.children, &mut scratch.depths, &mut scratch.u32_stack)
        .unwrap();

    if opts.monophyletic {
        let all_leaves = scratch
            .children
            .iter()
            .all(|&u| tree.nodes[u as usize].is_leaf());
        let matched_len = scratch.children.len();
        tree.postorder_from_into(clade_root, &mut scratch.order, &mut scratch.stack);
        let leaf_cnt = scratch
            .order
            .iter()
            .filter(|&&u| tree.nodes[u as usize].is_leaf())
            .count();
        if !all_leaves || leaf_cnt != matched_len {
            let (nb, eb) = tree.into_bufs();
            scratch.nodes = nb;
            scratch.extra = eb;
            return Ok(());
        }
    }

    for _ in 0..opts.context_levels {
        let p = tree.nodes[clade_root as usize].parent;
        if p == NONE {
            break;
        }
        clade_root = p;
    }

    if opts.siblings {
        let p = tree.nodes[clade_root as usize].parent;
        if p != NONE {
            let mut c = tree.nodes[p as usize].first_child;
            while c != NONE {
                if c != clade_root {
                    tree.write_newick_into(c, out, &mut scratch.stack);
                }
                c = tree.nodes[c as usize].next_sibling;
            }
        }
    } else {
        tree.write_newick_into(clade_root, out, &mut scratch.stack);
    }

    let (nb, eb) = tree.into_bufs();
    scratch.nodes = nb;
    scratch.extra = eb;
    Ok(())
}

#[cfg(test)]
pub fn clade_tree(input: &[u8], opts: &CladeOpts) -> Result<Vec<u8>, String> {
    let mut scratch = TreeScratch::default();
    let mut out = Vec::with_capacity(input.len() / 2);
    clade_tree_into(input, opts, &mut scratch, &mut out)?;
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

pub fn order_tree_into(
    input: &[u8],
    opts: &OrderOpts,
    scratch: &mut TreeScratch,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let nodes = std::mem::take(&mut scratch.nodes);
    let extra = std::mem::take(&mut scratch.extra);
    let mut tree = parse_newick_with_bufs(input, nodes, extra)?;
    tree.postorder_from_into(tree.root, &mut scratch.order, &mut scratch.stack);
    let n = tree.nodes.len();

    scratch.key_buf.clear();
    scratch.key_buf.resize(n, 0);
    let children = &mut scratch.children;
    let key_buf = &mut scratch.key_buf;

    match opts.criterion {
        OrderCriterion::Alpha => {
            for &u in &scratch.order {
                if tree.nodes[u as usize].is_leaf() {
                    key_buf[u as usize] = u;
                } else {
                    let mut c = tree.nodes[u as usize].first_child;
                    let cnt = tree.nodes[u as usize].child_count;
                    if cnt == 2 {
                        let a = c;
                        let b = tree.nodes[c as usize].next_sibling;
                        let la = tree.label(key_buf[a as usize]);
                        let lb = tree.label(key_buf[b as usize]);
                        let swap = if opts.reverse { la < lb } else { la > lb };
                        if swap {
                            tree.nodes[u as usize].first_child = b;
                            tree.nodes[u as usize].last_child = a;
                            tree.nodes[b as usize].next_sibling = a;
                            tree.nodes[a as usize].next_sibling = NONE;
                            key_buf[u as usize] = if !tree.label(u).is_empty() {
                                u
                            } else {
                                key_buf[b as usize]
                            };
                        } else {
                            key_buf[u as usize] = if !tree.label(u).is_empty() {
                                u
                            } else {
                                key_buf[a as usize]
                            };
                        }
                    } else {
                        children.clear();
                        while c != NONE {
                            children.push(c);
                            c = tree.nodes[c as usize].next_sibling;
                        }
                        children.sort_by(|&a, &b| {
                            let la = tree.label(key_buf[a as usize]);
                            let lb = tree.label(key_buf[b as usize]);
                            if opts.reverse { lb.cmp(la) } else { la.cmp(lb) }
                        });
                        tree.set_children(u, children);
                        key_buf[u as usize] = if !tree.label(u).is_empty() {
                            u
                        } else {
                            key_buf[children[0] as usize]
                        };
                    }
                }
            }
        }
        OrderCriterion::NumDesc => {
            for &u in &scratch.order {
                if tree.nodes[u as usize].is_leaf() {
                    key_buf[u as usize] = 1;
                } else {
                    children.clear();
                    let mut sum = 0u32;
                    let mut c = tree.nodes[u as usize].first_child;
                    while c != NONE {
                        children.push(c);
                        sum += key_buf[c as usize];
                        c = tree.nodes[c as usize].next_sibling;
                    }
                    children.sort_by(|&a, &b| {
                        let ca = key_buf[a as usize];
                        let cb = key_buf[b as usize];
                        if opts.reverse { cb.cmp(&ca) } else { ca.cmp(&cb) }
                    });
                    tree.set_children(u, children);
                    key_buf[u as usize] = sum;
                }
            }
        }
        OrderCriterion::Deladderize => {
            let mut asc = true;
            for &u in &scratch.order {
                if tree.nodes[u as usize].is_leaf() {
                    key_buf[u as usize] = 1;
                } else {
                    children.clear();
                    let mut sum = 0u32;
                    let mut c = tree.nodes[u as usize].first_child;
                    while c != NONE {
                        children.push(c);
                        sum += key_buf[c as usize];
                        c = tree.nodes[c as usize].next_sibling;
                    }
                    let cur_asc = if opts.reverse { !asc } else { asc };
                    children.sort_by(|&a, &b| {
                        let ca = key_buf[a as usize];
                        let cb = key_buf[b as usize];
                        if cur_asc { ca.cmp(&cb) } else { cb.cmp(&ca) }
                    });
                    asc = !asc;
                    tree.set_children(u, children);
                    key_buf[u as usize] = sum;
                }
            }
        }
    }

    tree.write_newick_into(tree.root, out, &mut scratch.stack);
    let (nb, eb) = tree.into_bufs();
    scratch.nodes = nb;
    scratch.extra = eb;
    Ok(())
}

#[cfg(test)]
pub fn order_tree(input: &[u8], opts: &OrderOpts) -> Result<Vec<u8>, String> {
    let mut scratch = TreeScratch::default();
    let mut out = Vec::with_capacity(input.len() + 4);
    order_tree_into(input, opts, &mut scratch, &mut out)?;
    Ok(out)
}

// ==================== nw_condense ====================

pub fn condense_tree_into(
    input: &[u8],
    scratch: &mut TreeScratch,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let nodes = std::mem::take(&mut scratch.nodes);
    let extra = std::mem::take(&mut scratch.extra);
    let mut tree = parse_newick_with_bufs(input, nodes, extra)?;
    tree.postorder_from_into(tree.root, &mut scratch.order, &mut scratch.stack);
    let n = tree.nodes.len();
    scratch.opt_refs.clear();
    scratch.opt_refs.resize(n, None);

    for &u in &scratch.order {
        if tree.nodes[u as usize].is_leaf() {
            scratch.opt_refs[u as usize] = Some(tree.nodes[u as usize].label);
        } else {
            let mut c = tree.nodes[u as usize].first_child;
            let first_p = scratch.opt_refs[c as usize];
            let mut all_same = first_p.is_some();
            if let Some(fp) = first_p {
                let fp_bytes = fp.get(tree.input, &tree.extra);
                c = tree.nodes[c as usize].next_sibling;
                while c != NONE {
                    match scratch.opt_refs[c as usize] {
                        Some(cp) if cp.get(tree.input, &tree.extra) == fp_bytes => {}
                        _ => {
                            all_same = false;
                            break;
                        }
                    }
                    c = tree.nodes[c as usize].next_sibling;
                }
                if all_same {
                    tree.nodes[u as usize].first_child = NONE;
                    tree.nodes[u as usize].last_child = NONE;
                    tree.nodes[u as usize].child_count = 0;
                    tree.nodes[u as usize].label = fp;
                    scratch.opt_refs[u as usize] = Some(fp);
                }
            }
        }
    }

    tree.write_newick_into(tree.root, out, &mut scratch.stack);
    let (nb, eb) = tree.into_bufs();
    scratch.nodes = nb;
    scratch.extra = eb;
    Ok(())
}

#[cfg(test)]
pub fn condense_tree(input: &[u8]) -> Result<Vec<u8>, String> {
    let mut scratch = TreeScratch::default();
    let mut out = Vec::with_capacity(input.len());
    condense_tree_into(input, &mut scratch, &mut out)?;
    Ok(out)
}

// ==================== nw_rename ====================

pub struct RenameOpts {
    pub leaves_only: bool,
    pub map: FxHashMap<Vec<u8>, Vec<u8>>,
}

pub fn rename_tree_into(
    input: &[u8],
    opts: &RenameOpts,
    scratch: &mut TreeScratch,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let nodes = std::mem::take(&mut scratch.nodes);
    let extra = std::mem::take(&mut scratch.extra);
    let mut tree = parse_newick_with_bufs(input, nodes, extra)?;
    tree.postorder_from_into(tree.root, &mut scratch.order, &mut scratch.stack);

    for &u in &scratch.order {
        if opts.leaves_only && !tree.nodes[u as usize].is_leaf() {
            continue;
        }
        let lbl = tree.label(u);
        if let Some(new_lbl) = opts.map.get(lbl) {
            let tr = tree.alloc_extra(new_lbl);
            tree.nodes[u as usize].label = tr;
        }
    }

    tree.write_newick_into(tree.root, out, &mut scratch.stack);
    let (nb, eb) = tree.into_bufs();
    scratch.nodes = nb;
    scratch.extra = eb;
    Ok(())
}

#[cfg(test)]
pub fn rename_tree(input: &[u8], opts: &RenameOpts) -> Result<Vec<u8>, String> {
    let mut scratch = TreeScratch::default();
    let mut out = Vec::with_capacity(input.len() + 64);
    rename_tree_into(input, opts, &mut scratch, &mut out)?;
    Ok(out)
}

// ==================== nw_trim ====================

pub struct TrimOpts {
    pub by_ancestors: bool,
    pub max_depth: f64,
    pub max_ancestors: usize,
}

pub fn trim_tree_into(
    input: &[u8],
    opts: &TrimOpts,
    scratch: &mut TreeScratch,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let nodes = std::mem::take(&mut scratch.nodes);
    let extra = std::mem::take(&mut scratch.extra);
    let mut tree = parse_newick_with_bufs(input, nodes, extra)?;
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
    } else if tree.tree_type(&mut scratch.order, &mut scratch.stack) != TreeType::Cladogram {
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

    tree.write_newick_into(tree.root, out, &mut scratch.stack);
    let (nb, eb) = tree.into_bufs();
    scratch.nodes = nb;
    scratch.extra = eb;
    Ok(())
}

#[cfg(test)]
pub fn trim_tree(input: &[u8], opts: &TrimOpts) -> Result<Vec<u8>, String> {
    let mut scratch = TreeScratch::default();
    let mut out = Vec::with_capacity(input.len());
    trim_tree_into(input, opts, &mut scratch, &mut out)?;
    Ok(out)
}
