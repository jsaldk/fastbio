use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::fmt::push_c_g;
use crate::tree::{EulerRmq, NONE, Tree, TreeScratch, parse_newick_with_bufs};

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

fn prepare_distance<'a>(
    input: &'a [u8],
    opts: &DistanceOpts,
    scratch: &mut TreeScratch,
) -> Result<(Tree<'a>, Vec<u32>), String> {
    let nodes = std::mem::take(&mut scratch.nodes);
    let extra = std::mem::take(&mut scratch.extra);
    let tree = parse_newick_with_bufs(input, nodes, extra)?;
    tree.postorder_from_into(tree.root, &mut scratch.order, &mut scratch.stack);
    let is_cladogram = scratch.order.iter().all(|&u| !tree.has_length(u));

    let n = tree.nodes.len();
    scratch.f64_a.clear();
    scratch.f64_a.resize(n, 0.0);
    scratch.f64_b.clear();
    scratch.f64_b.resize(n, 0.0);
    {
        scratch.u32_stack.clear();
        scratch.u32_stack.push(tree.root);
        while let Some(u) = scratch.u32_stack.pop() {
            let ud = scratch.f64_b[u as usize];
            let mut c = tree.nodes[u as usize].first_child;
            while c != NONE {
                let w = if is_cladogram {
                    1.0
                } else {
                    tree.length_f64(c).unwrap_or(0.0)
                };
                scratch.f64_a[c as usize] = w;
                scratch.f64_b[c as usize] = ud + w;
                scratch.u32_stack.push(c);
                c = tree.nodes[c as usize].next_sibling;
            }
        }
    }

    let selected: Vec<u32> = if !opts.targets.is_empty() {
        let mut map: FxHashMap<&[u8], u32> =
            FxHashMap::with_capacity_and_hasher(n, Default::default());
        for &u in &scratch.order {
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
                    let (nb, eb) = tree.into_bufs();
                    scratch.nodes = nb;
                    scratch.extra = eb;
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
        for &u in &scratch.order {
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

    Ok((tree, selected))
}

pub fn distance_tree_into(
    input: &[u8],
    opts: &DistanceOpts,
    scratch: &mut TreeScratch,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let (tree, selected) = prepare_distance(input, opts, scratch)?;
    if selected.is_empty() {
        let (nb, eb) = tree.into_bufs();
        scratch.nodes = nb;
        scratch.extra = eb;
        return Ok(());
    }

    match opts.mode {
        DistMode::Root | DistMode::Parent | DistMode::Lca => {
            let lca_dist = if opts.mode == DistMode::Lca {
                let lca = tree
                    .lca_many_into(&selected, &mut scratch.depths, &mut scratch.u32_stack)
                    .unwrap_or(tree.root);
                scratch.f64_b[lca as usize]
            } else {
                0.0
            };

            let edge_w = &scratch.f64_a;
            let root_dist = &scratch.f64_b;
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
                    push_c_g(out, d);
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
                    push_c_g(out, d);
                    out.push(b'\n');
                }
            }
        }
        DistMode::Matrix => {
            let chunks = build_distance_matrix_chunks(
                &tree,
                &selected,
                &scratch.f64_b,
                opts.show_labels,
                opts.tabular_or_tri,
            );
            for c in chunks {
                out.extend_from_slice(&c);
            }
        }
    }

    let (nb, eb) = tree.into_bufs();
    scratch.nodes = nb;
    scratch.extra = eb;
    Ok(())
}

/// Fast single-tree matrix path returning chunks directly to stdout writer
/// without a redundant single-threaded concat copy of the full matrix.
pub fn distance_matrix_single_chunks(
    input: &[u8],
    opts: &DistanceOpts,
) -> Result<Vec<Vec<u8>>, String> {
    let mut scratch = TreeScratch::default();
    let (tree, selected) = prepare_distance(input, opts, &mut scratch)?;
    if selected.is_empty() {
        return Ok(Vec::new());
    }
    Ok(build_distance_matrix_chunks(
        &tree,
        &selected,
        &scratch.f64_b,
        opts.show_labels,
        opts.tabular_or_tri,
    ))
}

#[cfg(test)]
pub fn distance_tree(input: &[u8], opts: &DistanceOpts) -> Result<Vec<u8>, String> {
    let mut scratch = TreeScratch::default();
    let mut out = Vec::new();
    distance_tree_into(input, opts, &mut scratch, &mut out)?;
    Ok(out)
}

fn build_distance_matrix_chunks(
    tree: &Tree<'_>,
    selected: &[u32],
    root_dist: &[f64],
    show_labels: bool,
    triangular: bool,
) -> Vec<Vec<u8>> {
    let k = selected.len();
    let rmq = EulerRmq::build(tree);

    // Flatten per-selected metadata so the O(k^2) inner loop has zero node indirection.
    let sel_occ: Vec<u32> = selected.iter().map(|&u| rmq.first_occ[u as usize]).collect();
    let sel_dist: Vec<f64> = selected.iter().map(|&u| root_dist[u as usize]).collect();
    let sel_labels: Vec<&[u8]> = if show_labels {
        selected.iter().map(|&u| tree.label(u)).collect()
    } else {
        Vec::new()
    };

    let format_chunk = |row_start: usize, row_end: usize| -> Vec<u8> {
        let rows_in_chunk = row_end - row_start;
        let est_cols = if triangular { (row_start + row_end) / 2 + 1 } else { k };
        let mut buf = Vec::with_capacity(rows_in_chunk * (est_cols * 9 + 16));

        for i in row_start..row_end {
            let occ_u = sel_occ[i];
            let du = sel_dist[i];
            let cols = if triangular {
                if show_labels { i + 1 } else { i }
            } else {
                k
            };
            if show_labels {
                buf.extend_from_slice(sel_labels[i]);
            }
            for j in 0..cols {
                if show_labels || j > 0 {
                    buf.push(b'\t');
                }
                if i == j {
                    buf.push(b'0');
                } else {
                    let anc = rmq.lca_occ(occ_u, sel_occ[j]);
                    let dist = du + sel_dist[j] - 2.0 * root_dist[anc as usize];
                    push_c_g(&mut buf, dist);
                }
            }
            buf.push(b'\n');
        }
        buf
    };

    let start_row = if triangular && !show_labels { 1 } else { 0 };
    let total_rows = k.saturating_sub(start_row);
    let mut chunks = Vec::new();

    if !triangular && show_labels {
        let header_len = sel_labels.iter().map(|l| l.len() + 1).sum::<usize>() + 1;
        let mut header = Vec::with_capacity(header_len);
        for lbl in &sel_labels {
            header.push(b'\t');
            header.extend_from_slice(lbl);
        }
        header.push(b'\n');
        chunks.push(header);
    }

    if total_rows == 0 {
        return chunks;
    }

    if k >= 64 {
        let chunk_rows = (total_rows / 64).clamp(1, 32);
        let n_chunks = total_rows.div_ceil(chunk_rows);
        let body: Vec<Vec<u8>> = (0..n_chunks)
            .into_par_iter()
            .map(|c| {
                let rs = start_row + c * chunk_rows;
                let re = (rs + chunk_rows).min(k);
                format_chunk(rs, re)
            })
            .collect();
        chunks.extend(body);
    } else {
        chunks.push(format_chunk(start_row, k));
    }

    chunks
}
