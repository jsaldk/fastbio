#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::write_with_newline,
    clippy::collapsible_if,
    clippy::manual_swap,
    clippy::manual_range_contains,
    clippy::manual_slice_fill,
    clippy::manual_clamp
)]

use std::fmt::Write as FmtWrite;
use std::fs;

use crate::dist_matrix::SymMatrix;
use crate::io::AlignmentData;
use crate::matrices::DAYHOFF_PAMS;
use crate::params::{
    aa_code, get_path_prefix, BootstrapLabels, UserParams, GAP_POS1, GAP_POS2, INT_SCALE_FACTOR,
    MAXNAMES, MAX_AA,
};

#[derive(Clone, Debug)]
pub struct PhyloTree {
    pub tree_desc: Vec<Vec<i32>>,
    pub left_branch: Vec<f64>,
    pub right_branch: Vec<f64>,
}

/// Exact ClustalW 2.1 Neighbor-Joining (NJTree::generateTree).
/// Note: mutates `dist_mat` in-place identically to upstream NJTree.
pub fn generate_nj_tree(dist_mat: &mut SymMatrix, first_seq: usize, last_seq: usize) -> PhyloTree {
    let n = last_seq - first_seq + 1;
    let mut tree = PhyloTree {
        tree_desc: vec![vec![0i32; n + 1]; n + 1],
        left_branch: vec![0.0; n + 2],
        right_branch: vec![0.0; n + 2],
    };

    if n <= 2 {
        return tree;
    }

    let mut av = vec![0.0f64; n + 1];
    let mut sum_cols = vec![0.0f64; n + 1];
    let mut sum_rows = vec![0.0f64; n + 1];
    let mut join = vec![0.0f64; n + 1];

    // Doubly linked list of active node IDs 1..=n (head = 0)
    let mut prev = vec![0usize; n + 1];
    let mut next = vec![0usize; n + 1];
    next[0] = 1;
    for i in 1..=n {
        dist_mat.set(i, i, 0.0);
        prev[i] = i - 1;
        next[i] = if i < n { i + 1 } else { 0 };
    }

    // Initial row and col sums (upper triangle: i < j)
    let mut j_cur = next[0];
    while j_cur != 0 {
        let mut tmp = 0.0;
        let mut i_cur = next[0];
        while i_cur != 0 && i_cur < j_cur {
            tmp += dist_mat.get(i_cur, j_cur);
            i_cur = next[i_cur];
        }
        sum_rows[j_cur] = tmp;

        let mut tmp_c = 0.0;
        if i_cur == j_cur {
            i_cur = next[i_cur];
        }
        while i_cur != 0 {
            tmp_c += dist_mat.get(j_cur, i_cur);
            i_cur = next[i_cur];
        }
        sum_cols[j_cur] = tmp_c;
        j_cur = next[j_cur];
    }

    let mut fnseqs = n as f64;

    for nc in 1..=(n - 3) {
        let mut sumd = 0.0;
        let mut p = next[0];
        while p != 0 {
            sumd += sum_cols[p];
            p = next[p];
        }

        let fnseqs2 = fnseqs - 2.0;
        let mut tmin = 99999.0 * 2.0 * fnseqs2;
        let mut mini = 0usize;
        let mut minj = 0usize;

        let mut jj = if next[0] == 1 { next[1] } else { next[0] };
        while jj != 0 {
            let djq = sum_cols[jj] + sum_rows[jj];
            let mut ii = next[0];
            while ii != 0 && ii < jj {
                let diq = sum_cols[ii] + sum_rows[ii];
                let dij = dist_mat.get(ii, jj);
                let total = fnseqs2 * dij + 2.0 * sumd - diq - djq;
                if total < tmin {
                    tmin = total;
                    mini = ii;
                    minj = jj;
                }
                ii = next[ii];
            }
            jj = next[jj];
        }

        let dio_sum = sum_cols[mini] + sum_rows[mini];
        let djo_sum = sum_cols[minj] + sum_rows[minj];
        let mut dmin = dist_mat.get(mini, minj);
        let dio = (dio_sum - dmin) / fnseqs2;
        let djo = (djo_sum - dmin) / fnseqs2;
        let mut bi = (dmin + dio - djo) * 0.5;
        let mut bj = dmin - bi;
        bi -= av[mini];
        bj -= av[minj];

        let typei = if av[mini] > 0.0 { 0 } else { 1 };
        let typej = if av[minj] > 0.0 { 0 } else { 1 };

        if bi.abs() < 0.0001 {
            bi = 0.0;
        }
        if bj.abs() < 0.0001 {
            bj = 0.0;
        }

        tree.left_branch[nc] = bi;
        tree.right_branch[nc] = bj;

        for v in &mut tree.tree_desc[nc][1..=n] {
            *v = 0;
        }

        if typei == 0 {
            for i in (1..nc).rev() {
                if tree.tree_desc[i][mini] == 1 {
                    for j in 1..=n {
                        if tree.tree_desc[i][j] == 1 {
                            tree.tree_desc[nc][j] = 1;
                        }
                    }
                    break;
                }
            }
        } else {
            tree.tree_desc[nc][mini] = 1;
        }

        if typej == 0 {
            for i in (1..nc).rev() {
                if tree.tree_desc[i][minj] == 1 {
                    for j in 1..=n {
                        if tree.tree_desc[i][j] == 1 {
                            tree.tree_desc[nc][j] = 1;
                        }
                    }
                    break;
                }
            }
        } else {
            tree.tree_desc[nc][minj] = 1;
        }

        if dmin <= 0.0 {
            dmin = 0.000001;
        }
        av[mini] = dmin * 0.5;

        fnseqs -= 1.0;

        // Remove minj from active list
        let pj = prev[minj];
        let nj = next[minj];
        next[pj] = nj;
        if nj != 0 {
            prev[nj] = pj;
        }
        prev[minj] = 0;
        next[minj] = 0;

        // Update sums and join distances
        let mut cur = next[0];
        while cur != 0 {
            let mut tmp_di = 0.0;
            let mut tmp_dj = 0.0;
            if cur < minj {
                tmp_dj = dist_mat.get(cur, minj);
                sum_cols[cur] -= tmp_dj;
            } else if cur > minj {
                tmp_dj = dist_mat.get(minj, cur);
                sum_rows[cur] -= tmp_dj;
            }
            if cur < mini {
                tmp_di = dist_mat.get(cur, mini);
                sum_cols[cur] -= tmp_di;
            } else if cur > mini {
                tmp_di = dist_mat.get(mini, cur);
                sum_rows[cur] -= tmp_di;
            }
            join[cur] = (tmp_dj + tmp_di) * 0.5;
            cur = next[cur];
        }

        let mut cur = next[0];
        while cur != 0 {
            if cur < mini {
                dist_mat.set(cur, mini, join[cur]);
                sum_cols[cur] += join[cur];
            } else if cur > mini {
                dist_mat.set(mini, cur, join[cur]);
                sum_rows[cur] += join[cur];
            }
            cur = next[cur];
        }

        let mut da = 0.0;
        let mut cur = next[0];
        while cur != 0 && cur < mini {
            da += join[cur];
            cur = next[cur];
        }
        sum_rows[mini] = da;
        if cur == mini {
            cur = next[cur];
        }
        let mut da_c = 0.0;
        while cur != 0 {
            da_c += join[cur];
            cur = next[cur];
        }
        sum_cols[mini] = da_c;

        sum_cols[minj] = 0.0;
        sum_rows[minj] = 0.0;
        for j in 1..=n {
            dist_mat.set(minj, j, 0.0);
            join[j] = 0.0;
        }
    }

    // Last cycle (3 sequences left)
    let mut l = [0usize; 4];
    let mut nude = 1usize;
    let mut cur = next[0];
    while cur != 0 {
        l[nude] = cur;
        nude += 1;
        cur = next[cur];
    }

    let b1 = (dist_mat.get(l[1], l[2]) + dist_mat.get(l[1], l[3]) - dist_mat.get(l[2], l[3])) * 0.5;
    let b2 = dist_mat.get(l[1], l[2]) - b1;
    let b3 = dist_mat.get(l[1], l[3]) - b1;

    let mut branch = [0.0f64; 4];
    branch[1] = b1 - av[l[1]];
    branch[2] = b2 - av[l[2]];
    branch[3] = b3 - av[l[3]];
    for b in &mut branch[1..=3] {
        if b.abs() < 0.0001 {
            *b = 0.0;
        }
    }

    tree.left_branch[n - 2] = branch[1];
    tree.left_branch[n - 1] = branch[2];
    tree.left_branch[n] = branch[3];

    for v in &mut tree.tree_desc[n - 2][1..=n] {
        *v = 0;
    }

    for i in 1..=3 {
        if av[l[i]] > 0.0 {
            for k in (1..=(n - 3)).rev() {
                if tree.tree_desc[k][l[i]] == 1 {
                    for j in 1..=n {
                        if tree.tree_desc[k][j] == 1 {
                            tree.tree_desc[n - 2][j] = i as i32;
                        }
                    }
                    break;
                }
            }
        } else {
            tree.tree_desc[n - 2][l[i]] = i as i32;
        }
    }

    tree
}

fn fmt_cpp_default_precision5(v: f32) -> String {
    // Matches C++ `setprecision(5)` WITHOUT `fixed` (used only for nSeqs == 2 in UnRootedClusterTree)
    // Wait: format `%.5g`-like C++ defaultfloat
    let s = format!("{v:.5}");
    // Wait: C++ defaultfloat setprecision(5) gives 5 significant digits without trailing zeros
    let abs = v.abs();
    if abs == 0.0 {
        return "0".to_string();
    }
    let _ = s;
    let raw = format!("{:.5e}", v);
    let parts: Vec<&str> = raw.split('e').collect();
    let exp: i32 = parts[1].parse().unwrap_or(0);
    if exp < -4 || exp >= 5 {
        let mant = parts[0].trim_end_matches('0').trim_end_matches('.');
        if exp >= 0 {
            format!("{mant}e+{exp:02}")
        } else {
            format!("{mant}e-{:02}", -exp)
        }
    } else {
        let prec = (4 - exp).max(0) as usize;
        let f = format!("{:.*}", prec, v);
        if f.contains('.') {
            f.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            f
        }
    }
}

pub fn format_phylip_tree_nj(
    tree: &mut PhyloTree,
    aln: &AlignmentData,
    dist_mat: &SymMatrix,
    first_seq: usize,
    last_seq: usize,
    bootstrap_mode: Option<BootstrapLabels>,
    boot_totals: &[i32],
    is_guide_tree_2seq: bool,
) -> String {
    let n = last_seq - first_seq + 1;
    let mut out = String::new();
    if n == 2 {
        if is_guide_tree_2seq {
            let dist = (dist_mat.get(first_seq, first_seq + 1) / 2.0) as f32;
            let ds = fmt_cpp_default_precision5(dist);
            let _ = writeln!(
                out,
                "({}:{},{}:{});",
                aln.seqs[first_seq - 1].name,
                ds,
                aln.seqs[first_seq].name,
                ds
            );
        } else {
            let d = dist_mat.get(first_seq, first_seq + 1);
            let _ = write!(
                out,
                "({}:{:.5},{}:{:.5});",
                aln.seqs[first_seq - 1].name,
                d,
                aln.seqs[first_seq].name,
                d
            );
        }
        return out;
    }

    out.push_str("(\n");
    let old_row = two_way_split(
        tree,
        &mut out,
        n - 2,
        1,
        n,
        first_seq,
        aln,
        bootstrap_mode,
        boot_totals,
    );
    let _ = write!(out, ":{:.5}", tree.left_branch[n - 2]);
    if bootstrap_mode == Some(BootstrapLabels::Branch)
        && old_row > 0
        && boot_totals.get(old_row).copied().unwrap_or(0) > 0
    {
        let _ = write!(out, "[{}]", boot_totals[old_row]);
    }
    out.push_str(",\n");

    let old_row = two_way_split(
        tree,
        &mut out,
        n - 2,
        2,
        n,
        first_seq,
        aln,
        bootstrap_mode,
        boot_totals,
    );
    let _ = write!(out, ":{:.5}", tree.left_branch[n - 1]);
    if bootstrap_mode == Some(BootstrapLabels::Branch)
        && old_row > 0
        && boot_totals.get(old_row).copied().unwrap_or(0) > 0
    {
        let _ = write!(out, "[{}]", boot_totals[old_row]);
    }
    out.push_str(",\n");

    let old_row = two_way_split(
        tree,
        &mut out,
        n - 2,
        3,
        n,
        first_seq,
        aln,
        bootstrap_mode,
        boot_totals,
    );
    let _ = write!(out, ":{:.5}", tree.left_branch[n]);
    if bootstrap_mode == Some(BootstrapLabels::Branch)
        && old_row > 0
        && boot_totals.get(old_row).copied().unwrap_or(0) > 0
    {
        let _ = write!(out, "[{}]", boot_totals[old_row]);
    }
    out.push(')');
    if bootstrap_mode == Some(BootstrapLabels::Node) {
        out.push_str("TRICHOTOMY");
    }
    out.push_str(";\n");
    out
}

#[allow(clippy::too_many_arguments)]
fn two_way_split(
    tree: &mut PhyloTree,
    out: &mut String,
    start_row: usize,
    flag: i32,
    n: usize,
    first_seq: usize,
    aln: &AlignmentData,
    bootstrap_mode: Option<BootstrapLabels>,
    boot_totals: &[i32],
) -> usize {
    if start_row != n - 2 {
        out.push_str("(\n");
    }

    let mut test_col = 0usize;
    for col in 1..=n {
        if tree.tree_desc[start_row][col] == flag {
            test_col = col;
            break;
        }
    }

    let mut single_seq = true;
    let mut new_row = 0usize;
    for row in (1..start_row).rev() {
        if tree.tree_desc[row][test_col] == 1 {
            single_seq = false;
            new_row = row;
            break;
        }
    }

    if single_seq {
        tree.tree_desc[start_row][test_col] = 0;
        out.push_str(&aln.seqs[test_col + first_seq - 2].name);
        if start_row == n - 2 {
            return 0;
        }
        let _ = write!(out, ":{:.5},\n", tree.left_branch[start_row]);
    } else {
        for col in 1..=n {
            if tree.tree_desc[start_row][col] == 1 && tree.tree_desc[new_row][col] == 1 {
                tree.tree_desc[start_row][col] = 0;
            }
        }
        let old_row = two_way_split(
            tree,
            out,
            new_row,
            1,
            n,
            first_seq,
            aln,
            bootstrap_mode,
            boot_totals,
        );
        if start_row == n - 2 {
            return new_row;
        }
        let _ = write!(out, ":{:.5}", tree.left_branch[start_row]);
        if bootstrap_mode == Some(BootstrapLabels::Branch)
            && boot_totals.get(old_row).copied().unwrap_or(0) > 0
        {
            let _ = write!(out, "[{}]", boot_totals[old_row]);
        }
        out.push_str(",\n");
    }

    for col in 1..=n {
        if tree.tree_desc[start_row][col] == flag {
            test_col = col;
            break;
        }
    }

    single_seq = true;
    new_row = 0;
    for row in (1..start_row).rev() {
        if tree.tree_desc[row][test_col] == 1 {
            single_seq = false;
            new_row = row;
            break;
        }
    }

    if single_seq {
        tree.tree_desc[start_row][test_col] = 0;
        out.push_str(&aln.seqs[test_col + first_seq - 2].name);
        let _ = write!(out, ":{:.5})\n", tree.right_branch[start_row]);
    } else {
        for col in 1..=n {
            if tree.tree_desc[start_row][col] == 1 && tree.tree_desc[new_row][col] == 1 {
                tree.tree_desc[start_row][col] = 0;
            }
        }
        let old_row = two_way_split(
            tree,
            out,
            new_row,
            1,
            n,
            first_seq,
            aln,
            bootstrap_mode,
            boot_totals,
        );
        let _ = write!(out, ":{:.5}", tree.right_branch[start_row]);
        if bootstrap_mode == Some(BootstrapLabels::Branch)
            && boot_totals.get(old_row).copied().unwrap_or(0) > 0
        {
            let _ = write!(out, "[{}]", boot_totals[old_row]);
        }
        out.push_str(")\n");
    }

    if bootstrap_mode == Some(BootstrapLabels::Node)
        && boot_totals.get(start_row).copied().unwrap_or(0) > 0
    {
        let _ = write!(out, "{}", boot_totals[start_row]);
    }

    start_row
}

// ---------------------------------------------------------------------------
// Guide Tree Parser, Rerooting, Weights, Similarities & AlignmentSteps (Tree.cpp)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct GuideNode {
    left: Option<usize>,
    right: Option<usize>,
    parent: Option<usize>,
    dist: f32,
    is_leaf: bool,
    order: i32,
    name: String,
}

pub struct GuideTree {
    nodes: Vec<GuideNode>,
    ptrs: Vec<usize>,
    lptr: Vec<usize>,
    olptr: Vec<usize>,
    root: usize,
    rooted_tree: bool,
    pub distance_tree: bool,
}

struct StrReader<'a> {
    bytes: &'a [u8],
    pos: usize,
    cur: Option<u8>,
}

impl<'a> StrReader<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
            cur: None,
        }
    }

    fn skip_space(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn get_char(&mut self) -> Option<u8> {
        if self.pos < self.bytes.len() {
            let c = self.bytes[self.pos];
            self.pos += 1;
            self.cur = Some(c);
            Some(c)
        } else {
            self.cur = None;
            None
        }
    }

    fn read_float(&mut self) -> f32 {
        self.skip_space();
        let start = self.pos;
        if self.pos < self.bytes.len()
            && (self.bytes[self.pos] == b'-' || self.bytes[self.pos] == b'+')
        {
            self.pos += 1;
        }
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_digit() || b == b'.' {
                self.pos += 1;
            } else if b == b'e' || b == b'E' {
                self.pos += 1;
                if self.pos < self.bytes.len()
                    && (self.bytes[self.pos] == b'-' || self.bytes[self.pos] == b'+')
                {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
        std::str::from_utf8(&self.bytes[start..self.pos])
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.0)
    }
}

impl GuideTree {
    fn alloc(&mut self) -> usize {
        let id = self.nodes.len();
        self.nodes.push(GuideNode {
            left: None,
            right: None,
            parent: None,
            dist: 0.0,
            is_leaf: false,
            order: 0,
            name: String::new(),
        });
        id
    }

    fn create_node(&mut self, pptr: usize, parent: Option<usize>) {
        self.nodes[pptr].parent = parent;
        let l = self.alloc();
        let r = self.alloc();
        self.nodes[pptr].left = Some(l);
        self.nodes[pptr].right = Some(r);
    }

    fn insert_node(&mut self, pptr: usize) -> usize {
        let newnode = self.alloc();
        let old_parent = self.nodes[pptr].parent;
        self.create_node(newnode, old_parent);
        self.nodes[newnode].left = Some(pptr);
        self.nodes[pptr].parent = Some(newnode);
        self.nodes[newnode].parent = Some(newnode); // matches Tree.cpp setInfo(newnode, pptr->parent, ...) wait!
        // Look at Tree.cpp lines 686-690:
        // newnode->left = pptr; pptr->parent = newnode; setInfo(newnode, pptr->parent, ...);
        // Wait: in Tree.cpp line 689 `pptr->parent` WAS ALREADY set to `newnode`? No, wait:
        // In Tree.cpp line 686: `createNode(newnode, pptr->parent)` sets `newnode->parent = old_parent`.
        // Then line 689 `pptr->parent = newnode`, then line 690 `setInfo(newnode, pptr->parent, ...)`!
        // WAIT! In C++ Tree.cpp line 646: `createTree` is called on root `seqTree` where `parent == NULL`,
        // then `ptree = insertNode(ptree)`, then line 673 `setInfo(ptree, parent, type, name, dist)` OVERWRITES
        // `ptree->parent = parent` (which is NULL for root)!
        // So `newnode->parent` is immediately overwritten to `parent` at line 673!
        self.nodes[newnode].parent = old_parent;
        self.nodes[newnode].is_leaf = false;
        self.nodes[newnode].dist = 0.0;
        self.nodes[newnode].order = 0;
        newnode
    }

    fn create_tree(&mut self, mut ptree: usize, parent: Option<usize>, r: &mut StrReader<'_>) {
        r.skip_space();
        let ch = r.get_char();
        let is_leaf: bool;
        let mut name = String::new();

        if ch == Some(b'(') {
            is_leaf = false;
            self.ptrs.push(ptree);
            self.create_node(ptree, parent);

            let left = self.nodes[ptree].left.unwrap();
            self.create_tree(left, Some(ptree), r);

            if r.cur == Some(b',') {
                let right = self.nodes[ptree].right.unwrap();
                self.create_tree(right, Some(ptree), r);
                if r.cur == Some(b',') {
                    ptree = self.insert_node(ptree);
                    self.ptrs.push(ptree);
                    let right2 = self.nodes[ptree].right.unwrap();
                    self.create_tree(right2, Some(ptree), r);
                    self.rooted_tree = false;
                }
            }
            r.skip_space();
            r.get_char();
        } else {
            is_leaf = true;
            self.ptrs.push(ptree);
            self.lptr.push(ptree);
            if let Some(c0) = ch {
                name.push(c0 as char);
            }
            let mut count = 1usize;
            while let Some(c) = r.get_char() {
                if c == b':' || c == b',' || c == b')' {
                    break;
                }
                if count < MAXNAMES {
                    name.push(c as char);
                    count += 1;
                }
            }
            if r.cur != Some(b':') {
                self.distance_tree = false;
            }
        }

        let mut dist = 0.0f32;
        if r.cur == Some(b':') {
            dist = r.read_float();
            r.skip_space();
            r.get_char();
        }

        let node = &mut self.nodes[ptree];
        node.parent = parent;
        node.is_leaf = is_leaf;
        node.dist = dist;
        node.order = 0;
        node.name = name;
        if is_leaf {
            node.left = None;
            node.right = None;
        }
    }

    pub fn from_newick(text: &str, aln: &AlignmentData) -> Result<Self, String> {
        let mut r = StrReader::new(text);
        r.skip_space();
        if r.bytes.get(r.pos) != Some(&b'(') {
            return Err("Wrong format in tree file: expected '('".to_string());
        }

        let nseqs = aln.num_seqs();
        let mut gt = Self {
            nodes: Vec::with_capacity(3 * (nseqs + 1)),
            ptrs: Vec::with_capacity(3 * (nseqs + 1)),
            lptr: Vec::with_capacity(nseqs + 1),
            olptr: vec![0; nseqs],
            root: 0,
            rooted_tree: true,
            distance_tree: true,
        };

        let seq_tree = gt.alloc();
        gt.create_tree(seq_tree, None, &mut r);

        if gt.lptr.len() != nseqs {
            return Err(format!(
                "Tree not compatible with alignment ({nseqs} sequences in alignment and {} in tree)",
                gt.lptr.len()
            ));
        }

        if !gt.distance_tree && !gt.rooted_tree {
            return Err("Input tree is unrooted and has no distances. Cannot align sequences".to_string());
        }

        if !gt.rooted_tree {
            gt.root = gt.re_root(seq_tree, nseqs + 1);
        } else {
            gt.root = seq_tree;
        }

        // Order nodes
        for &leaf in &gt.lptr {
            let mut cur = Some(leaf);
            while let Some(id) = cur {
                gt.nodes[id].order += 1;
                cur = gt.nodes[id].parent;
            }
        }

        // Map sequence index -> leaf node
        if nseqs >= 2 {
            for i in 0..nseqs {
                let name_seq = &aln.seqs[i].name;
                let name2: String = name_seq
                    .bytes()
                    .take(MAXNAMES)
                    .map(|mut c| {
                        if c > 0x40 && c < 0x5b {
                            c |= 0x20;
                        }
                        if c == b' ' {
                            c = b'_';
                        }
                        c as char
                    })
                    .collect();

                let mut found = false;
                for &leaf_id in &gt.lptr {
                    let name1: String = gt.nodes[leaf_id]
                        .name
                        .bytes()
                        .take(MAXNAMES)
                        .map(|mut c| {
                            if c > 0x40 && c < 0x5b {
                                c |= 0x20;
                            }
                            c as char
                        })
                        .collect();
                    if name1 == name2 {
                        gt.olptr[i] = leaf_id;
                        found = true;
                    }
                }
                if !found {
                    return Err(format!(
                        "Tree not compatible with alignment: {name2} not found"
                    ));
                }
            }
        }

        Ok(gt)
    }

    fn calc_mean(&self, target: usize, nseqs: usize) -> (f32, f32) {
        let mut path_to_root = Vec::with_capacity(nseqs);
        let mut dist_to_node = Vec::with_capacity(nseqs);
        let mut dist = 0.0f32;
        let mut cur = Some(target);
        while let Some(id) = cur {
            path_to_root.push(id);
            dist += self.nodes[id].dist;
            dist_to_node.push(dist);
            cur = self.nodes[id].parent;
        }

        let mut max_dist = 0.0f32;
        let mut left_sum = 0.0f32;
        let mut right_sum = 0.0f32;
        let mut num_left = 0i32;
        let mut num_right = 0i32;

        for &leaf in &self.lptr {
            let mut direction_right = false;
            let mut d = 0.0f32;
            let mut n_idx = 0usize;
            if leaf == target {
                direction_right = true;
            } else {
                let mut p = leaf;
                let mut found = false;
                while !found {
                    let Some(par) = self.nodes[p].parent else {
                        break;
                    };
                    for (j, &anc) in path_to_root.iter().enumerate() {
                        if par == anc {
                            found = true;
                            n_idx = j;
                        }
                    }
                    d += self.nodes[p].dist;
                    p = par;
                }
                if p == target {
                    direction_right = true;
                }
            }
            if !direction_right {
                left_sum += d;
                left_sum += dist_to_node[n_idx - 1];
                num_left += 1;
            } else {
                right_sum += d;
                num_right += 1;
            }
            if d > max_dist {
                max_dist = d;
            }
        }

        let left_mean = left_sum / (num_left as f32);
        let right_mean = right_sum / (num_right as f32);
        (left_mean - right_mean, max_dist)
    }

    fn re_root(&mut self, ptree: usize, nseqs: usize) -> usize {
        let mut root_ptr = ptree;
        let mut min_diff = 0.0f32;
        let mut min_depth = 1.0f32;
        let mut first = true;

        for &p in &self.ptrs {
            if self.nodes[p].parent.is_none() {
                continue;
            }
            let (diff, max_dist) = self.calc_mean(p, nseqs);
            if diff == 0.0 || (diff > 0.0 && diff < 2.0 * self.nodes[p].dist) {
                if max_dist < min_depth || first {
                    first = false;
                    root_ptr = p;
                    min_depth = max_dist;
                    min_diff = diff;
                }
            }
        }

        if root_ptr == ptree {
            let l = self.nodes[root_ptr].left.unwrap();
            let r = self.nodes[root_ptr].right.unwrap();
            min_diff = self.nodes[l].dist + self.nodes[r].dist;
            root_ptr = r;
        }

        self.insert_root(root_ptr, min_diff)
    }

    fn insert_root(&mut self, p: usize, diff: f32) -> usize {
        let newp = self.alloc();
        let t = self.nodes[p].parent.expect("insert_root: p->parent is None");
        let mut prev_dist = self.nodes[t].dist;

        self.nodes[p].parent = Some(newp);
        let dist = self.nodes[p].dist;
        let mut p_dist = diff / 2.0;
        if p_dist < 0.0 {
            p_dist = 0.0;
        }
        if p_dist > dist {
            p_dist = dist;
        }
        self.nodes[p].dist = p_dist;
        self.nodes[t].dist = dist - p_dist;

        self.nodes[newp].left = Some(t);
        self.nodes[newp].right = Some(p);
        self.nodes[newp].parent = None;
        self.nodes[newp].dist = 0.0;
        self.nodes[newp].is_leaf = false;

        let t_parent = self.nodes[t].parent;
        if self.nodes[t].left == Some(p) {
            self.nodes[t].left = t_parent;
        } else {
            self.nodes[t].right = t_parent;
        }

        let mut prev = t;
        let mut q_opt = t_parent;
        self.nodes[t].parent = Some(newp);

        while let Some(q) = q_opt {
            let qp = self.nodes[q].parent;
            if self.nodes[q].left == Some(prev) {
                self.nodes[q].left = qp;
                self.nodes[q].parent = Some(prev);
                let td = self.nodes[q].dist;
                self.nodes[q].dist = prev_dist;
                prev_dist = td;
                prev = q;
                q_opt = self.nodes[q].left;
            } else {
                self.nodes[q].right = qp;
                self.nodes[q].parent = Some(prev);
                let td = self.nodes[q].dist;
                self.nodes[q].dist = prev_dist;
                prev_dist = td;
                prev = q;
                q_opt = self.nodes[q].right;
            }
        }

        // Remove old root node (`prev`)
        let q_old = prev;
        let old_parent = self.nodes[prev].parent.unwrap();
        if self.nodes[q_old].left.is_none() {
            let d = self.nodes[q_old].dist;
            let child = self.nodes[q_old].right.unwrap();
            self.nodes[child].dist += d;
            self.nodes[child].parent = Some(old_parent);
            if self.nodes[old_parent].left == Some(prev) {
                self.nodes[old_parent].left = Some(child);
            } else {
                self.nodes[old_parent].right = Some(child);
            }
            self.nodes[prev].right = None;
        } else {
            let d = self.nodes[q_old].dist;
            let child = self.nodes[q_old].left.unwrap();
            self.nodes[child].dist += d;
            self.nodes[child].parent = Some(old_parent);
            if self.nodes[old_parent].left == Some(prev) {
                self.nodes[old_parent].left = Some(child);
            } else {
                self.nodes[old_parent].right = Some(child);
            }
            self.nodes[prev].left = None;
        }

        newp
    }

    pub fn calc_seq_weights(&self, nseqs: usize, no_weights: bool) -> Vec<i32> {
        let mut sweight = vec![0i32; nseqs + 1];
        if nseqs >= 2 && self.distance_tree && !no_weights {
            let mut weight = vec![0i32; nseqs];
            let mut sum = 0i32;
            for i in 0..nseqs {
                let mut w = 0.0f32;
                let mut p = self.olptr[i];
                while self.nodes[p].parent.is_some() {
                    w += self.nodes[p].dist / (self.nodes[p].order as f32);
                    p = self.nodes[p].parent.unwrap();
                }
                weight[i] = ((w as f64 * 100.0) as f32) as i32;
                sum += weight[i];
            }
            if sum == 0 {
                for w in &mut weight {
                    *w = 1;
                }
                sum = nseqs as i32;
            }
            for i in 0..nseqs {
                let mut v = (weight[i] * INT_SCALE_FACTOR) / sum;
                if v < 1 {
                    v = 1;
                }
                sweight[i] = v;
            }
        } else {
            let temp = (INT_SCALE_FACTOR / (nseqs as i32)).max(1);
            for w in sweight.iter_mut().take(nseqs) {
                *w = temp;
            }
        }
        sweight
    }

    pub fn calc_similarities(&self, nseqs: usize, dist_mat: &mut SymMatrix) {
        let mut dmat = vec![vec![0.0f64; nseqs]; nseqs];
        if nseqs >= 2 {
            let mut path_to_root = Vec::with_capacity(nseqs);
            let mut dist_to_node = Vec::with_capacity(nseqs);
            for i in 0..nseqs {
                path_to_root.clear();
                dist_to_node.clear();
                let mut d = 0.0f32;
                let mut cur = Some(self.olptr[i]);
                while let Some(id) = cur {
                    path_to_root.push(id);
                    d += self.nodes[id].dist;
                    dist_to_node.push(d);
                    cur = self.nodes[id].parent;
                }
                for j in 0..i {
                    let mut p = self.olptr[j];
                    let mut dj = 0.0f32;
                    let mut found = false;
                    let mut n_idx = 0usize;
                    while !found {
                        let Some(par) = self.nodes[p].parent else {
                            break;
                        };
                        for (k, &anc) in path_to_root.iter().enumerate() {
                            if par == anc {
                                found = true;
                                n_idx = k;
                            }
                        }
                        dj += self.nodes[p].dist;
                        p = par;
                    }
                    dmat[i][j] = (dj + dist_to_node[n_idx - 1]) as f64;
                }
            }
            for i in 0..nseqs {
                dmat[i][i] = 0.0;
                for j in 0..i {
                    if dmat[i][j] < 0.01 {
                        dmat[i][j] = 0.01;
                    }
                    if dmat[i][j] > 1.0 {
                        dmat[i][j] = 1.0;
                    }
                }
            }
        }
        for i in 0..nseqs {
            dist_mat.set(i + 1, i + 1, 0.0);
            for j in 0..i {
                let v = 100.0 - dmat[i][j] * 100.0;
                dist_mat.set(i + 1, j + 1, v);
            }
        }
    }

    pub fn create_steps(&self, nseqs: usize) -> Vec<Vec<i32>> {
        let mut steps = Vec::new();
        if nseqs >= 2 {
            let mut groups = vec![0i32; nseqs];
            self.group_seqs(self.root, &mut groups, nseqs, &mut steps);
        }
        steps
    }

    fn group_seqs(&self, p: usize, next_groups: &mut [i32], nseqs: usize, steps: &mut Vec<Vec<i32>>) {
        let mut tmp_groups = vec![0i32; nseqs];
        if let Some(left) = self.nodes[p].left {
            if !self.nodes[left].is_leaf {
                self.group_seqs(left, next_groups, nseqs, steps);
                for i in 0..nseqs {
                    if next_groups[i] != 0 {
                        tmp_groups[i] = 1;
                    }
                }
            } else {
                for i in 0..nseqs {
                    tmp_groups[i] = if self.olptr[i] == left { 1 } else { 0 };
                }
            }
        }
        if let Some(right) = self.nodes[p].right {
            if !self.nodes[right].is_leaf {
                self.group_seqs(right, next_groups, nseqs, steps);
                for i in 0..nseqs {
                    if next_groups[i] != 0 {
                        tmp_groups[i] = 2;
                    }
                }
            } else {
                for i in 0..nseqs {
                    if self.olptr[i] == right {
                        tmp_groups[i] = 2;
                    } else if tmp_groups[i] != 0 {
                        tmp_groups[i] = 1;
                    }
                }
            }
            let mut step = vec![0i32; nseqs + 1];
            step[1..=nseqs].copy_from_slice(&tmp_groups[..nseqs]);
            steps.push(step);
        }
        next_groups[..nseqs].copy_from_slice(&tmp_groups[..nseqs]);
    }
}

// ---------------------------------------------------------------------------
// Alignment-based Phylogenetic Tree (-TREE / -BOOTSTRAP / -KIMURA / -TOSSGAPS)
// ---------------------------------------------------------------------------

struct ClustalRng {
    a: [u64; 55],
    j: usize,
}

impl ClustalRng {
    fn new(seed: u64) -> Self {
        let mut a = [0u64; 55];
        a[0] = seed;
        for j in 1..55 {
            a[j] = (Self::mult(31, a[j - 1]) + 1) % 100_000_000;
        }
        Self { a, j: 54 }
    }

    fn mult(p: u64, q: u64) -> u64 {
        let m1 = 10_000u64;
        let m = 100_000_000u64;
        let p1 = p / m1;
        let p0 = p % m1;
        let q1 = q / m1;
        let q0 = q % m1;
        (((p0 * q1 + p1 * q0) % m1) * m1 + p0 * q0) % m
    }

    fn add_rand(&mut self, r: u64) -> u64 {
        let m = 100_000_000u64;
        let m1 = 10_000u64;
        self.j = (self.j + 1) % 55;
        let x = (self.j + 23) % 55;
        let y = (self.j + 54) % 55;
        self.a[self.j] = (self.a[x] + self.a[y]) % m;
        ((self.a[self.j] / m1) * r) / m1
    }
}

fn tree_gap_flags(aln: &AlignmentData) -> Vec<u8> {
    let n = aln.num_seqs();
    let len1 = aln.seq_len(1);
    let mut flags = vec![0u8; len1 + 1];
    for pos in 1..=len1 {
        for s in 1..=n {
            if pos > aln.seq_len(s) {
                break;
            }
            let r = aln.seqs[s - 1].encoded[pos];
            if r == GAP_POS1 || r == GAP_POS2 {
                flags[pos] = 1;
                break;
            }
        }
    }
    flags
}

fn is_dna_ambiguity(c: i32, use_ambig: bool) -> bool {
    if use_ambig {
        return false;
    }
    if c < 0 {
        return true;
    }
    !matches!(aa_code(c as u8), b'A' | b'C' | b'G' | b'T' | b'U')
}

fn is_transition(b1: i32, b2: i32) -> bool {
    (b1 == 0 && b2 == 6) || (b1 == 6 && b2 == 0) || (b1 == 17 && b2 == 2) || (b1 == 2 && b2 == 17)
}

pub fn quick_dist_matrix_from_aln(
    aln: &AlignmentData,
    params: &UserParams,
    boot_positions: &[usize],
) -> SymMatrix {
    let n = aln.num_seqs();
    let len1 = aln.seq_len(1);
    let gap_flags = tree_gap_flags(aln);
    let mut dm = SymMatrix::new(n);

    for m in 1..n {
        let sm = &aln.seqs[m - 1].encoded;
        let lm = aln.seq_len(m);
        for k_seq in (m + 1)..=n {
            let sn = &aln.seqs[k_seq - 1].encoded;
            let ln = aln.seq_len(k_seq);
            let mut p = 0.0f64;
            let mut q = 0.0f64;
            let mut e = 0.0f64;
            for &j in &boot_positions[1..=len1] {
                if params.toss_gaps && gap_flags[j] > 0 {
                    continue;
                }
                let res1: i32 = if j > lm {
                    if j == lm + 1 { -3 } else { 0 }
                } else {
                    sm[j] as i32
                };
                let res2: i32 = if j > ln {
                    if j == ln + 1 { -3 } else { 0 }
                } else {
                    sn[j] as i32
                };
                if res1 == GAP_POS1 as i32
                    || res1 == GAP_POS2 as i32
                    || res2 == GAP_POS1 as i32
                    || res2 == GAP_POS2 as i32
                {
                    continue;
                }
                if params.dna_flag {
                    if is_dna_ambiguity(res1, params.use_ambiguities)
                        || is_dna_ambiguity(res2, params.use_ambiguities)
                    {
                        continue;
                    }
                    e += 1.0;
                    if res1 != res2 {
                        if is_transition(res1, res2) {
                            p += 1.0;
                        } else {
                            q += 1.0;
                        }
                    }
                } else {
                    e += 1.0;
                    if res1 != res2 {
                        p += 1.0;
                    }
                }
            }

            let dist = if params.dna_flag {
                if !params.kimura {
                    if e == 0.0 { 0.0 } else { (p + q) / e }
                } else {
                    let pr = if e > 0.0 && p > 0.0 { p / e } else { 0.0 };
                    let qr = if e > 0.0 && q > 0.0 { q / e } else { 0.0 };
                    let a = if (2.0 * pr + qr) == 1.0 {
                        0.0
                    } else {
                        1.0 / (1.0 - 2.0 * pr - qr)
                    };
                    let b = if qr == 0.5 {
                        0.0
                    } else {
                        1.0 / (1.0 - 2.0 * qr)
                    };
                    if a <= 0.0 || b <= 0.0 {
                        3.5
                    } else {
                        0.5 * a.ln() + 0.25 * b.ln()
                    }
                }
            } else {
                let mut k = if p <= 0.0 { 0.0 } else { p / e };
                if params.kimura {
                    if k < 0.75 {
                        if k > 0.0 {
                            k = -(1.0 - k - (k * k / 5.0)).ln();
                        }
                    } else if k > 0.930 {
                        k = 10.0;
                    } else {
                        let idx = ((k * 1000.0) - 750.0) as usize;
                        k = (DAYHOFF_PAMS[idx.min(180)] as f64) / 100.0;
                    }
                }
                k
            };
            dm.set(m, k_seq, dist);
        }
    }
    dm
}

pub fn run_tree_from_alignment(aln: &AlignmentData, params: &UserParams) -> Result<(), String> {
    let n = aln.num_seqs();
    if n < 2 {
        return Err(format!("Alignment has only {n} sequences"));
    }
    let len1 = aln.seq_len(1);
    let boot_positions: Vec<usize> = (0..=len1).collect();
    let dm = quick_dist_matrix_from_aln(aln, params, &boot_positions);
    let prefix = get_path_prefix(&params.infile);

    if params.output_pim {
        let mut pim = String::new();
        let _ = writeln!(pim, "#\n#\n#  Percent Identity  Matrix - created by Clustal2.1 \n#\n#");
        let len_long = aln.length_longest();
        for i in 1..=n {
            let _ = write!(pim, "\n {:>5}: {:<width$}", i, aln.seqs[i - 1].name, width = aln.max_names);
            for j in 1..=n {
                let si = &aln.seqs[i - 1].encoded;
                let sj = &aln.seqs[j - 1].encoded;
                let li = aln.seq_len(i);
                let lj = aln.seq_len(j);
                let mut ident = 0.0f32;
                let mut nmatch = 0i32;
                for k in 1..=len_long {
                    if k > li || k > lj {
                        break;
                    }
                    let v1 = si[k];
                    let v2 = sj[k];
                    if (v1 as usize) > MAX_AA || (v2 as usize) > MAX_AA {
                        continue;
                    }
                    if v1 == v2 {
                        ident += 1.0;
                    }
                    nmatch += 1;
                }
                let pct = if nmatch > 0 { ident / (nmatch as f32) * 100.0 } else { 0.0 };
                let _ = write!(pim, "{:>8.0}", pct);
            }
        }
        pim.push('\n');
        fs::write(format!("{prefix}pim"), pim)
            .map_err(|e| format!("Cannot write pim file: {e}"))?;
    }

    if params.output_tree_distances {
        let mut dst = String::new();
        let _ = write!(dst, "{:>6}", n);
        for i in 1..=n {
            let _ = write!(dst, "\n{:<width$} ", aln.seqs[i - 1].name, width = aln.max_names);
            for j in 1..=n {
                let _ = write!(dst, " {:<6.3}", dm.get(i, j));
                if j % 8 == 0 && j != n {
                    dst.push_str("\n          ");
                }
            }
        }
        fs::write(format!("{prefix}dst"), dst)
            .map_err(|e| format!("Cannot write dst file: {e}"))?;
    }

    if params.output_tree_phylip {
        let mut dm_copy = dm.clone();
        let mut tree = generate_nj_tree(&mut dm_copy, 1, n);
        let text = format_phylip_tree_nj(&mut tree, aln, &dm, 1, n, None, &[], false);
        let out_path = if !params.outfile.is_empty() {
            params.outfile.clone()
        } else {
            format!("{prefix}ph")
        };
        fs::write(&out_path, text)
            .map_err(|e| format!("Cannot write tree file [{out_path}]: {e}"))?;
    }

    Ok(())
}

pub fn run_bootstrap_tree(aln: &AlignmentData, params: &UserParams) -> Result<(), String> {
    let n = aln.num_seqs();
    if n < 4 {
        return Err(format!("Alignment has only {n} sequences (bootstrap requires >= 4)"));
    }
    let len1 = aln.seq_len(1);
    let base_pos: Vec<usize> = (0..=len1).collect();
    let dm_base = quick_dist_matrix_from_aln(aln, params, &base_pos);
    let mut dm_work = dm_base.clone();
    let mut base_tree = generate_nj_tree(&mut dm_work, 1, n);

    let mut rng = ClustalRng::new(params.boot_ran_seed);
    let mut boot_totals = vec![0i32; n + 1];
    let mut boot_pos = vec![0usize; len1 + 1];

    for _ in 0..params.boot_num_trials {
        for slot in &mut boot_pos[1..=len1] {
            *slot = (rng.add_rand(len1 as u64) + 1) as usize;
        }
        let mut dm_s = quick_dist_matrix_from_aln(aln, params, &boot_pos);
        let sample_tree = generate_nj_tree(&mut dm_s, 1, n);
        for i in 1..=(n - 3) {
            for j in 1..=(n - 3) {
                let mut h1 = 0usize;
                let mut h2 = 0usize;
                for k in 1..=n {
                    if base_tree.tree_desc[i][k] == sample_tree.tree_desc[j][k] {
                        h1 += 1;
                    } else {
                        h2 += 1;
                    }
                }
                if h1 == n || h2 == n {
                    boot_totals[i] += 1;
                }
            }
        }
    }

    let prefix = get_path_prefix(&params.infile);
    let out_path = if !params.outfile.is_empty() {
        params.outfile.clone()
    } else {
        format!("{prefix}phb")
    };
    let text = format_phylip_tree_nj(
        &mut base_tree,
        aln,
        &dm_base,
        1,
        n,
        Some(params.bootstrap_labels),
        &boot_totals,
        false,
    );
    fs::write(&out_path, text)
        .map_err(|e| format!("Cannot write bootstrap tree file [{out_path}]: {e}"))?;
    Ok(())
}
