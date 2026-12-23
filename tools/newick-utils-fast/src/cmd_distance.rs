use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::fmt::push_c_g;
use crate::tree::{EulerRmq, Tree, NONE, parse_newick};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DistMode {
    Root,
    Lca,
    Parent,
    Matrix,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DistSelection {
    LabeledLeaves,
    AllNodes,
    LabeledNodes,
    InnerNodes,
    AllLeaves,
}

pub struct DistanceOpts {
    pub mode: DistMode,
    pub selection: DistSelection,
    pub show_labels: bool,
    pub tabular_or_tri: bool,
    pub targets: Vec<Vec<u8>>,
}

pub fn distance_tree(input: &[u8], opts: &DistanceOpts) -> Result<Vec<u8>, String> {
    let tree = parse_newick(input)?;
    let post = tree.postorder_from(tree.root);
    let is_cladogram = post.iter().all(|&u| !tree.has_length(u));

    // Compute per-node edge weight and depth from root in O(N).
    let n = tree.nodes.len();
    let mut edge_w = vec![0.0f64; n];
    let mut root_dist = vec![0.0f64; n];
    {
        let mut stack = Vec::with_capacity(128);
        stack.push(tree.root);
        while let Some(u) = stack.pop() {
            let ud = root_dist[u as usize];
            let mut c = tree.nodes[u as usize].first_child;
            while c != NONE {
                let w = if is_cladogram {
                    1.0
                } else {
                    tree.length_f64(c).unwrap_or(0.0)
                };
                edge_w[c as usize] = w;
                root_dist[c as usize] = ud + w;
                stack.push(c);
                c = tree.nodes[c as usize].next_sibling;
            }
        }
    }

    // Resolve selection in exact Newick (post-order) or CLI argument order.
    let selected: Vec<u32> = if !opts.targets.is_empty() {
        let mut map: FxHashMap<&[u8], u32> =
            FxHashMap::with_capacity_and_hasher(n, Default::default());
        for &u in &post {
            let lbl = tree.label(u);
            if !lbl.is_empty() {
                map.entry(lbl).or_insert(u);
            }
        }
        let mut sel = Vec::with_capacity(opts.targets.len());
        for t in &opts.targets {
            match map.get(t.as_slice()) {
                Some(&u) => sel.push(u),
                None => {
                    return Err(format!(
                        "label '{}' not found in tree",
                        String::from_utf8_lossy(t)
                    ));
                }
            }
        }
        sel
    } else {
        let mut sel = Vec::with_capacity(n);
        for &u in &post {
            let is_leaf = tree.nodes[u as usize].is_leaf();
            let has_lbl = !tree.label(u).is_empty();
            let keep = match opts.selection {
                DistSelection::LabeledLeaves => is_leaf && has_lbl,
                DistSelection::AllNodes => true,
                DistSelection::LabeledNodes => has_lbl,
                DistSelection::InnerNodes => !is_leaf && u != tree.root,
                DistSelection::AllLeaves => is_leaf,
            };
            if keep {
                sel.push(u);
            }
        }
        sel
    };

    if selected.is_empty() {
        return Ok(Vec::new());
    }

    match opts.mode {
        DistMode::Root | DistMode::Parent | DistMode::Lca => {
            let lca_dist = if opts.mode == DistMode::Lca {
                let lca = tree.lca_many(&selected).unwrap_or(tree.root);
                root_dist[lca as usize]
            } else {
                0.0
            };

            let mut out = Vec::with_capacity(selected.len() * 20);
            if opts.tabular_or_tri {
                if opts.show_labels {
                    for (idx, &u) in selected.iter().enumerate() {
                        if idx > 0 {
                            out.push(b'\t');
                        }
                        out.extend_from_slice(tree.label(u));
                    }
                    out.push(b'\n');
                }
                for (idx, &u) in selected.iter().enumerate() {
                    if idx > 0 {
                        out.push(b'\t');
                    }
                    let d = match opts.mode {
                        DistMode::Root => root_dist[u as usize],
                        DistMode::Parent => edge_w[u as usize],
                        DistMode::Lca => root_dist[u as usize] - lca_dist,
                        DistMode::Matrix => unreachable!(),
                    };
                    push_c_g(&mut out, d);
                }
                out.push(b'\n');
            } else {
                for &u in &selected {
                    if opts.show_labels {
                        out.extend_from_slice(tree.label(u));
                        out.push(b'\t');
                    }
                    let d = match opts.mode {
                        DistMode::Root => root_dist[u as usize],
                        DistMode::Parent => edge_w[u as usize],
                        DistMode::Lca => root_dist[u as usize] - lca_dist,
                        DistMode::Matrix => unreachable!(),
                    };
                    push_c_g(&mut out, d);
                    out.push(b'\n');
                }
            }
            Ok(out)
        }
        DistMode::Matrix => Ok(build_distance_matrix(
            &tree,
            &selected,
            &root_dist,
            opts.show_labels,
            opts.tabular_or_tri,
        )),
    }
}

fn build_distance_matrix(
    tree: &Tree<'_>,
    selected: &[u32],
    root_dist: &[f64],
    show_labels: bool,
    triangular: bool,
) -> Vec<u8> {
    let k = selected.len();
    let rmq = EulerRmq::build(tree);

    let format_row = |i: usize| -> Vec<u8> {
        let u = selected[i];
        let du = root_dist[u as usize];
        let cols = if triangular {
            if show_labels { i + 1 } else { i }
        } else {
            k
        };
        let mut row = Vec::with_capacity(cols * 10 + 32);
        if show_labels {
            row.extend_from_slice(tree.label(u));
        }
        for j in 0..cols {
            if show_labels || j > 0 {
                row.push(b'\t');
            }
            if i == j {
                row.push(b'0');
            } else {
                let v = selected[j];
                let anc = rmq.lca(u, v);
                let dist = du + root_dist[v as usize] - 2.0 * root_dist[anc as usize];
                push_c_g(&mut row, dist);
            }
        }
        row.push(b'\n');
        row
    };

    let start_row = if triangular && !show_labels { 1 } else { 0 };
    let rows: Vec<Vec<u8>> = if k >= 64 {
        (start_row..k).into_par_iter().map(format_row).collect()
    } else {
        (start_row..k).map(format_row).collect()
    };

    let header_len = if !triangular && show_labels {
        selected.iter().map(|&u| tree.label(u).len() + 1).sum::<usize>() + 1
    } else {
        0
    };
    let total_len = header_len + rows.iter().map(|r| r.len()).sum::<usize>();
    let mut out = Vec::with_capacity(total_len);

    if !triangular && show_labels {
        for &u in selected {
            out.push(b'\t');
            out.extend_from_slice(tree.label(u));
        }
        out.push(b'\n');
    }
    for r in rows {
        out.extend_from_slice(&r);
    }
    out
}
