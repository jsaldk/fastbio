use std::fmt::Write as FmtWrite;

use crate::dist_matrix::SymMatrix;
use crate::io::AlignmentData;
use crate::params::INT_SCALE_FACTOR;

const BLANKDIST: f64 = -1.0;
const COMPARE_REL_EPSILON: f64 = 1e-14;

#[derive(Clone, Debug)]
struct UpgmaNode {
    left: Option<Box<UpgmaNode>>,
    right: Option<Box<UpgmaNode>>,
    size: usize,
    seq_num: i32,
    height: f64,
    order: i32,
    all_elements: Vec<usize>,
    row_offset: usize,
    num_dists: usize,
    min_dist: f64,
    index_to_min_dist: usize,
}

impl UpgmaNode {
    fn is_leaf(&self) -> bool {
        self.left.is_none() && self.right.is_none()
    }

    fn find_min_dist(&mut self, elements: &[f64]) {
        if self.num_dists == 0 {
            self.min_dist = f64::MAX;
            return;
        }
        let base = self.row_offset;
        let mut best_idx = 0usize;
        let mut best_val = elements[base];
        for k in 1..self.num_dists {
            let v = elements[base + k];
            if v >= 0.0 && v < best_val {
                best_val = v;
                best_idx = k;
            }
        }
        self.min_dist = best_val;
        self.index_to_min_dist = best_idx;
    }
}

pub struct UpgmaResult {
    pub newick: String,
    pub seq_weights: Vec<i32>,
    pub steps: Vec<Vec<i32>>,
}

fn fmt_cpp_double(v: f64) -> String {
    // C++ default ostream<<double uses precision 6 (significant digits)
    if v == 0.0 {
        return "0".to_string();
    }
    let raw = format!("{:.5e}", v);
    let parts: Vec<&str> = raw.split('e').collect();
    let exp: i32 = parts[1].parse().unwrap_or(0);
    if !(-4..6).contains(&exp) {
        let mant = parts[0].trim_end_matches('0').trim_end_matches('.');
        if exp >= 0 {
            format!("{mant}e+{exp:02}")
        } else {
            format!("{mant}e-{:02}", -exp)
        }
    } else {
        let prec = (5 - exp).max(0) as usize;
        let f = format!("{:.*}", prec, v);
        if f.contains('.') {
            f.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            f
        }
    }
}

fn phylip_traverse(node: &UpgmaNode, aln: &AlignmentData, out: &mut String) {
    if node.is_leaf() {
        let _ = write!(
            out,
            "{}:{}",
            aln.seqs[(node.seq_num - 1) as usize].name,
            fmt_cpp_double(node.height)
        );
    } else {
        out.push_str("(\n");
        if let Some(ref l) = node.left {
            phylip_traverse(l, aln, out);
        }
        out.push_str(",\n");
        if let Some(ref r) = node.right {
            phylip_traverse(r, aln, out);
        }
        let _ = write!(out, "):{}", fmt_cpp_double(node.height));
    }
}

fn calc_order_node(node: &mut UpgmaNode) -> i32 {
    if node.is_leaf() {
        node.order = 1;
        1
    } else {
        let lo = node.left.as_deref_mut().map(calc_order_node).unwrap_or(0);
        let ro = node.right.as_deref_mut().map(calc_order_node).unwrap_or(0);
        node.order = lo + ro;
        node.order
    }
}

fn do_weight_calc(weight_so_far: f32, weights: &mut [f32], node: &UpgmaNode) {
    if node.is_leaf() {
        weights[(node.seq_num - 1) as usize] = weight_so_far;
    } else {
        let w = weight_so_far + ((node.height as f32) / (node.order as f32));
        if let Some(ref l) = node.left {
            do_weight_calc(w, weights, l);
        }
        if let Some(ref r) = node.right {
            do_weight_calc(w, weights, r);
        }
    }
}

pub fn run_upgma(
    dist_mat: &SymMatrix,
    aln: &AlignmentData,
    no_weights: bool,
    distance_tree: bool,
) -> UpgmaResult {
    let n = aln.num_seqs();
    let mut steps: Vec<Vec<i32>> = Vec::new();

    if n == 2 {
        let d = (dist_mat.get(1, 2) / 2.0) as f32;
        let ds = fmt_cpp_double(d as f64);
        let newick = format!("({}:{},{}:{});\n", aln.seqs[0].name, ds, aln.seqs[1].name, ds);
        let mut step = vec![0i32; 3];
        step[1] = 1;
        step[2] = 2;
        steps.push(step);
        let w = INT_SCALE_FACTOR / 2;
        return UpgmaResult {
            newick,
            seq_weights: vec![w, w, 0],
            steps,
        };
    }

    let mut elements = dist_mat.elements.clone();
    // Initialize nodes list; active[k] = Some(node)
    let mut nodes: Vec<Option<UpgmaNode>> = Vec::with_capacity(n);
    let mut next_active: Vec<Option<usize>> = vec![None; n];

    nodes.push(Some(UpgmaNode {
        left: None,
        right: None,
        size: 1,
        seq_num: 1,
        height: 0.0,
        order: 0,
        all_elements: vec![1],
        row_offset: 0,
        num_dists: 0,
        min_dist: f64::MAX,
        index_to_min_dist: 0,
    }));

    let mut offset = 1usize;
    for idx in 1..n {
        let mut node = UpgmaNode {
            left: None,
            right: None,
            size: 1,
            seq_num: (idx + 1) as i32,
            height: 0.0,
            order: 0,
            all_elements: vec![idx + 1],
            row_offset: offset,
            num_dists: idx,
            min_dist: f64::MAX,
            index_to_min_dist: 0,
        };
        node.find_min_dist(&elements);
        nodes.push(Some(node));
        next_active[idx - 1] = Some(idx);
        offset += idx + 1;
    }

    while next_active[0].is_some() {
        // Step 1: find active node (after node 0) with minimum min_dist
        let mut min_distance = f64::MAX;
        let mut prev_to_min = 0usize;
        let mut min_node_idx = 0usize;
        let mut prev = 0usize;
        while let Some(cur) = next_active[prev] {
            let md = nodes[cur].as_ref().unwrap().min_dist;
            if md < min_distance {
                min_distance = md;
                prev_to_min = prev;
                min_node_idx = cur;
            }
            prev = cur;
        }

        let idx1 = nodes[min_node_idx].as_ref().unwrap().index_to_min_dist;
        let idx2 = min_node_idx;
        let order1 = nodes[idx1].as_ref().unwrap().size as f64;
        let order2 = nodes[idx2].as_ref().unwrap().size as f64;
        let order_new = order1 + order2;

        let row2_base = nodes[idx2].as_ref().unwrap().row_offset;
        let mut r2_pos = row2_base;

        // Step 2: recompute row for nodeToJoin1 (if idx1 != 0)
        if idx1 != 0 {
            let row1_base = nodes[idx1].as_ref().unwrap().row_offset;
            let n1_dists = nodes[idx1].as_ref().unwrap().num_dists;
            elements[row1_base] =
                (elements[row1_base] * order1 + elements[r2_pos] * order2) / order_new;
            let mut best_k = 0usize;
            let mut best_v = elements[row1_base];
            r2_pos += 1;
            for k in 1..n1_dists {
                if elements[row1_base + k] >= 0.0 {
                    let nv =
                        (elements[row1_base + k] * order1 + elements[r2_pos] * order2) / order_new;
                    elements[row1_base + k] = nv;
                    if nv < best_v {
                        best_v = nv;
                        best_k = k;
                    }
                }
                r2_pos += 1;
            }
            let n1 = nodes[idx1].as_mut().unwrap();
            n1.min_dist = best_v;
            n1.index_to_min_dist = best_k;
        }

        // Step 3A: nodes between idx1 and idx2
        while elements[r2_pos] < 0.0 {
            r2_pos += 1;
        }
        let mut cur_opt = next_active[idx1];
        while let Some(cur) = cur_opt {
            if cur == idx2 {
                break;
            }
            r2_pos += 1;
            while elements[r2_pos] < 0.0 {
                r2_pos += 1;
            }
            let row_c = nodes[cur].as_ref().unwrap().row_offset;
            let old_d = elements[row_c + idx1];
            let new_d = (old_d * order1 + elements[r2_pos] * order2) / order_new;
            elements[row_c + idx1] = new_d;

            let nc = nodes[cur].as_mut().unwrap();
            if new_d < nc.min_dist {
                nc.min_dist = new_d;
                nc.index_to_min_dist = idx1;
            } else if new_d > nc.min_dist && nc.index_to_min_dist == idx1 {
                nc.find_min_dist(&elements);
            }
            cur_opt = next_active[cur];
        }

        // Step 3B: nodes after idx2
        let mut cur_opt = next_active[idx2];
        while let Some(cur) = cur_opt {
            let row_c = nodes[cur].as_ref().unwrap().row_offset;
            let d1 = elements[row_c + idx1];
            let d2 = elements[row_c + idx2];
            let dist_update = (d1 * order1 + d2 * order2) / order_new;
            elements[row_c + idx1] = dist_update;

            let nc = nodes[cur].as_mut().unwrap();
            if dist_update < nc.min_dist
                && ((nc.min_dist - dist_update) / nc.min_dist > COMPARE_REL_EPSILON)
            {
                nc.min_dist = dist_update;
                nc.index_to_min_dist = idx1;
                elements[row_c + idx2] = BLANKDIST;
            } else if ((dist_update > nc.min_dist)
                && ((dist_update - nc.min_dist) / dist_update > COMPARE_REL_EPSILON)
                && (nc.index_to_min_dist == idx1))
                || (nc.index_to_min_dist == idx2)
            {
                elements[row_c + idx2] = BLANKDIST;
                nc.find_min_dist(&elements);
            } else {
                elements[row_c + idx2] = BLANKDIST;
            }
            cur_opt = next_active[cur];
        }

        // Step 4: record alignment step
        let mut group = vec![0i32; n + 1];
        for &e in &nodes[idx1].as_ref().unwrap().all_elements {
            if e <= n {
                group[e] = 1;
            }
        }
        for &e in &nodes[idx2].as_ref().unwrap().all_elements {
            if e <= n {
                group[e] = 2;
            }
        }
        steps.push(group);

        // Step 5: merge idx2 into idx1
        let height = min_distance / 2.0;
        let mut right_node = nodes[idx2].take().unwrap();
        let next_after_2 = next_active[idx2];
        next_active[prev_to_min] = next_after_2;
        next_active[idx2] = None;

        let mut left_node = nodes[idx1].take().unwrap();
        let mut merged_elems = left_node.all_elements.clone();
        merged_elems.extend_from_slice(&right_node.all_elements);
        right_node.all_elements.clear();

        let new_size = left_node.size + right_node.size;
        let saved_row_off = left_node.row_offset;
        let saved_num_dists = left_node.num_dists;
        let saved_min_dist = left_node.min_dist;
        let saved_idx_min = left_node.index_to_min_dist;

        left_node.height = height;
        right_node.height = height;

        nodes[idx1] = Some(UpgmaNode {
            left: Some(Box::new(left_node)),
            right: Some(Box::new(right_node)),
            size: new_size,
            seq_num: -1,
            height,
            order: 0,
            all_elements: merged_elems,
            row_offset: saved_row_off,
            num_dists: saved_num_dists,
            min_dist: saved_min_dist,
            index_to_min_dist: saved_idx_min,
        });
    }

    let mut root = nodes[0].take().unwrap();
    let mut newick = String::new();
    phylip_traverse(&root, aln, &mut newick);
    newick.push_str(";\n");

    // Calculate sequence weights (RootedGuideTree::calcSeqWeights)
    let mut seq_weights = vec![0i32; n + 1];
    if n >= 2 && distance_tree && !no_weights {
        calc_order_node(&mut root);
        let mut fweights = vec![0.0f32; n + 1];
        do_weight_calc(0.0, &mut fweights, &root);
        let mut sum = 0i32;
        for i in 0..n {
            seq_weights[i] = (fweights[i] * 100.0) as i32;
            sum += seq_weights[i];
        }
        if sum == 0 {
            for w in seq_weights.iter_mut().take(n) {
                *w = 1;
            }
            sum = n as i32;
        }
        for w in seq_weights.iter_mut().take(n) {
            *w = (*w * INT_SCALE_FACTOR) / sum;
            if *w < 1 {
                *w = 1;
            }
        }
    } else {
        let temp = (INT_SCALE_FACTOR / (n as i32)).max(1);
        for w in seq_weights.iter_mut().take(n) {
            *w = temp;
        }
    }

    UpgmaResult {
        newick,
        seq_weights,
        steps,
    }
}
