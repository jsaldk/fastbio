use memchr::memchr;
use crate::fmt::push_c_g;

pub const NONE: u32 = u32::MAX;

/// Compact 8-byte string reference into either the original input buffer or `Tree::extra`.
/// Bit 63: 0 = input slice, 1 = extra slice.
/// Bits 32..63: start offset (up to 2 GiB).
/// Bits 0..32: length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextRef(u64);

impl TextRef {
    pub const EMPTY: Self = Self(0);

    #[inline]
    pub fn from_input(start: usize, len: usize) -> Self {
        if len == 0 {
            Self::EMPTY
        } else {
            Self(((start as u64) << 32) | (len as u64))
        }
    }

    #[inline]
    pub fn from_extra(start: usize, len: usize) -> Self {
        if len == 0 {
            Self::EMPTY
        } else {
            Self((1u64 << 63) | ((start as u64) << 32) | (len as u64))
        }
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        (self.0 & 0xFFFF_FFFF) == 0
    }

    #[inline]
    pub fn get<'a>(self, input: &'a [u8], extra: &'a [u8]) -> &'a [u8] {
        let len = (self.0 & 0xFFFF_FFFF) as usize;
        if len == 0 {
            return &[];
        }
        let owned = (self.0 >> 63) != 0;
        let start = ((self.0 >> 32) & 0x7FFF_FFFF) as usize;
        if owned {
            &extra[start..start + len]
        } else {
            &input[start..start + len]
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Node {
    pub parent: u32,
    pub first_child: u32,
    pub last_child: u32,
    pub next_sibling: u32,
    pub child_count: u32,
    pub label: TextRef,
    pub length: TextRef,
}

impl Node {
    #[inline]
    pub fn new(parent: u32) -> Self {
        Self {
            parent,
            first_child: NONE,
            last_child: NONE,
            next_sibling: NONE,
            child_count: 0,
            label: TextRef::EMPTY,
            length: TextRef::EMPTY,
        }
    }

    #[inline]
    pub fn is_leaf(&self) -> bool {
        self.first_child == NONE
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreeType {
    Phylogram,
    Cladogram,
    Neither,
}

/// Reusable per-worker scratch buffers for tree parsing, traversal, and mutation.
#[derive(Default)]
pub struct TreeScratch {
    pub nodes: Vec<Node>,
    pub extra: Vec<u8>,
    pub stack: Vec<(u32, bool)>,
    pub u32_stack: Vec<u32>,
    pub order: Vec<u32>,
    pub depths: Vec<u32>,
    pub f64_a: Vec<f64>,
    pub f64_b: Vec<f64>,
    pub bool_buf: Vec<bool>,
    pub children: Vec<u32>,
    pub path: Vec<u32>,
    pub extra_refs: Vec<TextRef>,
    pub opt_refs: Vec<Option<TextRef>>,
    pub key_buf: Vec<u32>,
}

pub struct Tree<'a> {
    pub input: &'a [u8],
    pub extra: Vec<u8>,
    pub nodes: Vec<Node>,
    pub root: u32,
}

impl<'a> Tree<'a> {
    #[inline]
    pub fn into_bufs(self) -> (Vec<Node>, Vec<u8>) {
        (self.nodes, self.extra)
    }

    #[inline]
    pub fn label(&self, id: u32) -> &[u8] {
        self.nodes[id as usize].label.get(self.input, &self.extra)
    }

    #[inline]
    pub fn length_bytes(&self, id: u32) -> &[u8] {
        self.nodes[id as usize].length.get(self.input, &self.extra)
    }

    #[inline]
    pub fn has_length(&self, id: u32) -> bool {
        !self.nodes[id as usize].length.is_empty()
    }

    #[inline]
    pub fn length_f64(&self, id: u32) -> Option<f64> {
        parse_branch_len(self.length_bytes(id))
    }

    #[inline]
    pub fn alloc_extra(&mut self, bytes: &[u8]) -> TextRef {
        if bytes.is_empty() {
            return TextRef::EMPTY;
        }
        let start = self.extra.len();
        self.extra.extend_from_slice(bytes);
        TextRef::from_extra(start, bytes.len())
    }

    #[inline]
    pub fn set_length_f64(&mut self, id: u32, val: f64) {
        let start = self.extra.len();
        push_c_g(&mut self.extra, val);
        let len = self.extra.len() - start;
        self.nodes[id as usize].length = TextRef::from_extra(start, len);
    }

    #[inline]
    pub fn add_node(&mut self, parent: u32) -> u32 {
        let id = self.nodes.len() as u32;
        self.nodes.push(Node::new(parent));
        if parent != NONE {
            self.append_child(parent, id);
        }
        id
    }

    #[inline]
    pub fn append_child(&mut self, parent: u32, child: u32) {
        self.nodes[child as usize].parent = parent;
        self.nodes[child as usize].next_sibling = NONE;
        let last = self.nodes[parent as usize].last_child;
        if last == NONE {
            self.nodes[parent as usize].first_child = child;
            self.nodes[parent as usize].last_child = child;
        } else {
            self.nodes[last as usize].next_sibling = child;
            self.nodes[parent as usize].last_child = child;
        }
        self.nodes[parent as usize].child_count += 1;
    }

    pub fn remove_child(&mut self, parent: u32, child: u32) -> bool {
        let mut prev = NONE;
        let mut cur = self.nodes[parent as usize].first_child;
        while cur != NONE {
            if cur == child {
                let next = self.nodes[cur as usize].next_sibling;
                if prev == NONE {
                    self.nodes[parent as usize].first_child = next;
                } else {
                    self.nodes[prev as usize].next_sibling = next;
                }
                if self.nodes[parent as usize].last_child == cur {
                    self.nodes[parent as usize].last_child = prev;
                }
                self.nodes[cur as usize].next_sibling = NONE;
                self.nodes[cur as usize].parent = NONE;
                self.nodes[parent as usize].child_count -= 1;
                return true;
            }
            prev = cur;
            cur = self.nodes[cur as usize].next_sibling;
        }
        false
    }

    pub fn replace_child(&mut self, parent: u32, old_child: u32, new_child: u32) -> bool {
        let mut prev = NONE;
        let mut cur = self.nodes[parent as usize].first_child;
        while cur != NONE {
            if cur == old_child {
                let next = self.nodes[cur as usize].next_sibling;
                if prev == NONE {
                    self.nodes[parent as usize].first_child = new_child;
                } else {
                    self.nodes[prev as usize].next_sibling = new_child;
                }
                if self.nodes[parent as usize].last_child == cur {
                    self.nodes[parent as usize].last_child = new_child;
                }
                self.nodes[new_child as usize].next_sibling = next;
                self.nodes[new_child as usize].parent = parent;
                self.nodes[old_child as usize].next_sibling = NONE;
                self.nodes[old_child as usize].parent = NONE;
                return true;
            }
            prev = cur;
            cur = self.nodes[cur as usize].next_sibling;
        }
        false
    }

    /// Replaces `old_child` in `parent`'s child list with all children of `old_child` in-place.
    pub fn splice_children_in_place(&mut self, parent: u32, old_child: u32) {
        let sub_first = self.nodes[old_child as usize].first_child;
        let sub_last = self.nodes[old_child as usize].last_child;
        let sub_cnt = self.nodes[old_child as usize].child_count;

        if sub_first == NONE {
            self.remove_child(parent, old_child);
            return;
        }

        let mut c = sub_first;
        while c != NONE {
            self.nodes[c as usize].parent = parent;
            c = self.nodes[c as usize].next_sibling;
        }

        let mut prev = NONE;
        let mut cur = self.nodes[parent as usize].first_child;
        while cur != NONE {
            if cur == old_child {
                let next = self.nodes[cur as usize].next_sibling;
                if prev == NONE {
                    self.nodes[parent as usize].first_child = sub_first;
                } else {
                    self.nodes[prev as usize].next_sibling = sub_first;
                }
                self.nodes[sub_last as usize].next_sibling = next;
                if self.nodes[parent as usize].last_child == cur {
                    self.nodes[parent as usize].last_child = sub_last;
                }
                self.nodes[parent as usize].child_count =
                    self.nodes[parent as usize].child_count - 1 + sub_cnt;
                self.nodes[old_child as usize].first_child = NONE;
                self.nodes[old_child as usize].last_child = NONE;
                self.nodes[old_child as usize].child_count = 0;
                self.nodes[old_child as usize].parent = NONE;
                self.nodes[old_child as usize].next_sibling = NONE;
                return;
            }
            prev = cur;
            cur = self.nodes[cur as usize].next_sibling;
        }
    }

    /// Rebuilds the child linked list of `parent` from `children`.
    pub fn set_children(&mut self, parent: u32, children: &[u32]) {
        self.nodes[parent as usize].child_count = children.len() as u32;
        if children.is_empty() {
            self.nodes[parent as usize].first_child = NONE;
            self.nodes[parent as usize].last_child = NONE;
            return;
        }
        self.nodes[parent as usize].first_child = children[0];
        self.nodes[parent as usize].last_child = *children.last().unwrap();
        for i in 0..children.len() {
            let c = children[i];
            self.nodes[c as usize].parent = parent;
            self.nodes[c as usize].next_sibling = if i + 1 < children.len() {
                children[i + 1]
            } else {
                NONE
            };
        }
    }

    /// Iterative post-order traversal (exact Newick order) reusing `order` and `stack`.
    pub fn postorder_from_into(
        &self,
        start: u32,
        order: &mut Vec<u32>,
        stack: &mut Vec<(u32, bool)>,
    ) {
        order.clear();
        order.reserve(self.nodes.len());
        stack.clear();
        stack.push((start, false));
        while let Some((u, visited)) = stack.pop() {
            if visited {
                order.push(u);
            } else {
                stack.push((u, true));
                let first = self.nodes[u as usize].first_child;
                if first != NONE {
                    let base = stack.len();
                    let mut c = first;
                    while c != NONE {
                        stack.push((c, false));
                        c = self.nodes[c as usize].next_sibling;
                    }
                    stack[base..].reverse();
                }
            }
        }
    }

    #[cfg(test)]
    pub fn postorder_from(&self, start: u32) -> Vec<u32> {
        let mut order = Vec::with_capacity(self.nodes.len());
        let mut stack = Vec::with_capacity(128);
        self.postorder_from_into(start, &mut order, &mut stack);
        order
    }

    pub fn tree_type(&self, order: &mut Vec<u32>, stack: &mut Vec<(u32, bool)>) -> TreeType {
        self.postorder_from_into(self.root, order, stack);
        let n = order.len();
        if n == 1 {
            return if self.has_length(self.root) {
                TreeType::Phylogram
            } else {
                TreeType::Cladogram
            };
        }
        let mut non_root_with_len = 0usize;
        let mut non_root_total = 0usize;
        for &u in order.iter() {
            if u != self.root {
                non_root_total += 1;
                if self.has_length(u) {
                    non_root_with_len += 1;
                }
            }
        }
        if non_root_with_len == non_root_total {
            TreeType::Phylogram
        } else if non_root_with_len == 0 && !self.has_length(self.root) {
            TreeType::Cladogram
        } else {
            TreeType::Neither
        }
    }

    /// Computes depth (number of edges from root) for every node reusing `depth` and `stack`.
    pub fn depths_topo_into(&self, depth: &mut Vec<u32>, stack: &mut Vec<u32>) {
        depth.clear();
        depth.resize(self.nodes.len(), 0);
        stack.clear();
        stack.push(self.root);
        while let Some(u) = stack.pop() {
            let d = depth[u as usize] + 1;
            let mut c = self.nodes[u as usize].first_child;
            while c != NONE {
                depth[c as usize] = d;
                stack.push(c);
                c = self.nodes[c as usize].next_sibling;
            }
        }
    }

    #[cfg(test)]
    pub fn depths_topo(&self) -> Vec<u32> {
        let mut depth = Vec::with_capacity(self.nodes.len());
        let mut stack = Vec::with_capacity(128);
        self.depths_topo_into(&mut depth, &mut stack);
        depth
    }

    /// Computes LCA of two nodes in O(depth) using precomputed topological depths.
    #[inline]
    pub fn lca_pair(&self, mut a: u32, mut b: u32, depth: &[u32]) -> u32 {
        while depth[a as usize] > depth[b as usize] {
            a = self.nodes[a as usize].parent;
        }
        while depth[b as usize] > depth[a as usize] {
            b = self.nodes[b as usize].parent;
        }
        while a != b {
            a = self.nodes[a as usize].parent;
            b = self.nodes[b as usize].parent;
        }
        a
    }

    /// Computes LCA of a non-empty slice of nodes reusing `depth` and `stack`.
    pub fn lca_many_into(
        &self,
        targets: &[u32],
        depth: &mut Vec<u32>,
        stack: &mut Vec<u32>,
    ) -> Option<u32> {
        if targets.is_empty() {
            return None;
        }
        if targets.len() == 1 {
            return Some(targets[0]);
        }
        self.depths_topo_into(depth, stack);
        let mut acc = targets[0];
        for &t in &targets[1..] {
            acc = self.lca_pair(acc, t, depth);
            if acc == self.root {
                return Some(self.root);
            }
        }
        Some(acc)
    }

    /// Strictly iterative Newick serializer reusing `stack`.
    pub fn write_newick_into(&self, start: u32, out: &mut Vec<u8>, stack: &mut Vec<(u32, bool)>) {
        stack.clear();
        stack.push((start, false));

        while let Some((u, closing)) = stack.pop() {
            let node = &self.nodes[u as usize];
            if !closing {
                if node.first_child != NONE {
                    out.push(b'(');
                    stack.push((u, true));
                    let base = stack.len();
                    let mut c = node.first_child;
                    while c != NONE {
                        stack.push((c, false));
                        c = self.nodes[c as usize].next_sibling;
                    }
                    stack[base..].reverse();
                } else {
                    let lbl = node.label.get(self.input, &self.extra);
                    if !lbl.is_empty() {
                        out.extend_from_slice(lbl);
                    }
                    let len = node.length.get(self.input, &self.extra);
                    if !len.is_empty() {
                        out.push(b':');
                        out.extend_from_slice(len);
                    }
                    if u != start && node.next_sibling != NONE {
                        out.push(b',');
                    }
                }
            } else {
                out.push(b')');
                let lbl = node.label.get(self.input, &self.extra);
                if !lbl.is_empty() {
                    out.extend_from_slice(lbl);
                }
                let len = node.length.get(self.input, &self.extra);
                if !len.is_empty() {
                    out.push(b':');
                    out.extend_from_slice(len);
                }
                if u != start && node.next_sibling != NONE {
                    out.push(b',');
                }
            }
        }
        out.push(b';');
        out.push(b'\n');
    }
}

/// Euler Tour + Sparse Table RMQ for O(1) LCA queries on large trees.
pub struct EulerRmq {
    pub first_occ: Vec<u32>,
    euler_node: Vec<u32>,
    euler_depth: Vec<u32>,
    table: Vec<u32>,
    stride: usize,
}

impl EulerRmq {
    pub fn build(tree: &Tree<'_>) -> Self {
        let n = tree.nodes.len();
        let mut first_occ = vec![NONE; n];
        let mut euler_node = Vec::with_capacity(2 * n);
        let mut euler_depth = Vec::with_capacity(2 * n);

        let mut stack: Vec<(u32, u32, u32)> = Vec::with_capacity(128);
        stack.push((tree.root, 0, tree.nodes[tree.root as usize].first_child));
        first_occ[tree.root as usize] = 0;
        euler_node.push(tree.root);
        euler_depth.push(0);

        while let Some(top) = stack.last_mut() {
            let (_u, d, next_c) = *top;
            if next_c != NONE {
                top.2 = tree.nodes[next_c as usize].next_sibling;
                let cd = d + 1;
                if first_occ[next_c as usize] == NONE {
                    first_occ[next_c as usize] = euler_node.len() as u32;
                }
                euler_node.push(next_c);
                euler_depth.push(cd);
                let fc = tree.nodes[next_c as usize].first_child;
                stack.push((next_c, cd, fc));
            } else {
                stack.pop();
                if let Some(&(pu, pd, _)) = stack.last() {
                    euler_node.push(pu);
                    euler_depth.push(pd);
                }
            }
        }

        let m = euler_node.len();
        let levels = if m <= 1 {
            1
        } else {
            (usize::BITS - m.leading_zeros()) as usize
        };
        let mut table = vec![0u32; levels * m];
        for (i, slot) in table[..m].iter_mut().enumerate() {
            *slot = i as u32;
        }
        for k in 1..levels {
            let half = 1usize << (k - 1);
            let span = 1usize << k;
            let prev_row = (k - 1) * m;
            let cur_row = k * m;
            for i in 0..=(m.saturating_sub(span)) {
                let a = table[prev_row + i];
                let b = table[prev_row + i + half];
                table[cur_row + i] = if euler_depth[a as usize] <= euler_depth[b as usize] {
                    a
                } else {
                    b
                };
            }
        }

        Self {
            first_occ,
            euler_node,
            euler_depth,
            table,
            stride: m,
        }
    }

    /// O(1) LCA directly from precomputed Euler first-occurrence indices.
    #[inline(always)]
    pub fn lca_occ(&self, occ_u: u32, occ_v: u32) -> u32 {
        let l = occ_u.min(occ_v) as usize;
        let r = occ_u.max(occ_v) as usize;
        let len = r - l + 1;
        let k = (usize::BITS - 1 - len.leading_zeros()) as usize;
        let row = k * self.stride;
        let a = self.table[row + l];
        let b = self.table[row + r + 1 - (1usize << k)];
        if self.euler_depth[a as usize] <= self.euler_depth[b as usize] {
            self.euler_node[a as usize]
        } else {
            self.euler_node[b as usize]
        }
    }

    #[cfg(test)]
    #[inline]
    pub fn lca(&self, u: u32, v: u32) -> u32 {
        self.lca_occ(self.first_occ[u as usize], self.first_occ[v as usize])
    }
}

const DELIM_LUT: [bool; 256] = {
    let mut t = [false; 256];
    t[b'(' as usize] = true;
    t[b')' as usize] = true;
    t[b',' as usize] = true;
    t[b':' as usize] = true;
    t[b';' as usize] = true;
    t[b'[' as usize] = true;
    t[b']' as usize] = true;
    t[b' ' as usize] = true;
    t[b'\t' as usize] = true;
    t[b'\n' as usize] = true;
    t[b'\r' as usize] = true;
    t[0x0b] = true;
    t[0x0c] = true;
    t
};

#[inline(always)]
fn is_delim(b: u8) -> bool {
    DELIM_LUT[b as usize]
}

/// Fast IEEE-754-exact ASCII parser for common non-negative decimal branch lengths
/// (`<= 15` total digits, where both mantissa and `10^k` are exact in `f64`),
/// falling back to `str::parse::<f64>()` for scientific notation, signs, or long mantissas.
#[inline]
pub fn parse_branch_len(b: &[u8]) -> Option<f64> {
    if b.is_empty() {
        return None;
    }
    if b.len() <= 16 {
        let mut mantissa: u64 = 0;
        let mut digits: u32 = 0;
        let mut frac_digits: u32 = 0;
        let mut seen_dot = false;
        let mut simple = true;
        for &ch in b {
            let d = ch.wrapping_sub(b'0');
            if d < 10 {
                mantissa = mantissa * 10 + d as u64;
                digits += 1;
                if seen_dot {
                    frac_digits += 1;
                }
            } else if ch == b'.' && !seen_dot {
                seen_dot = true;
            } else {
                simple = false;
                break;
            }
        }
        if simple && digits > 0 && digits <= 15 {
            const POW10: [f64; 16] = [
                1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14,
                1e15,
            ];
            return Some((mantissa as f64) / POW10[frac_digits as usize]);
        }
    }
    std::str::from_utf8(b).ok()?.trim().parse::<f64>().ok()
}

#[inline(always)]
fn skip_ws_and_comments(input: &[u8], pos: usize) -> Result<usize, String> {
    if pos < input.len() {
        let b = input[pos];
        if b > b' ' && b != b'[' {
            return Ok(pos);
        }
    }
    skip_ws_and_comments_slow(input, pos)
}

#[cold]
fn skip_ws_and_comments_slow(input: &[u8], mut pos: usize) -> Result<usize, String> {
    let n = input.len();
    loop {
        while pos < n && input[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos < n && input[pos] == b'[' {
            pos += 1;
            let mut depth = 1usize;
            while depth > 0 {
                if pos >= n {
                    return Err("malformed Newick: unterminated comment".to_string());
                }
                match memchr(b']', &input[pos..]) {
                    None => return Err("malformed Newick: unterminated comment".to_string()),
                    Some(rel) => {
                        if let Some(orel) = memchr(b'[', &input[pos..pos + rel]) {
                            pos += orel + 1;
                            depth += 1;
                        } else {
                            pos += rel + 1;
                            depth -= 1;
                        }
                    }
                }
            }
        } else {
            return Ok(pos);
        }
    }
}

#[inline]
fn read_label(input: &[u8], pos: usize) -> Result<(TextRef, usize), String> {
    let n = input.len();
    if pos >= n {
        return Ok((TextRef::EMPTY, pos));
    }
    if input[pos] == b'\'' {
        let start = pos;
        let mut p = pos + 1;
        loop {
            match memchr(b'\'', &input[p..]) {
                None => return Err("malformed Newick: unterminated quoted label".to_string()),
                Some(rel) => {
                    p += rel + 1;
                    if p < n && input[p] == b'\'' {
                        p += 1;
                    } else {
                        return Ok((TextRef::from_input(start, p - start), p));
                    }
                }
            }
        }
    }
    let start = pos;
    let mut p = pos;
    while p < n && !is_delim(input[p]) {
        p += 1;
    }
    Ok((TextRef::from_input(start, p - start), p))
}

#[inline]
fn read_length(input: &[u8], mut pos: usize) -> Result<(TextRef, usize), String> {
    pos = skip_ws_and_comments(input, pos)?;
    let n = input.len();
    if pos >= n || input[pos] != b':' {
        return Ok((TextRef::EMPTY, pos));
    }
    pos += 1;
    pos = skip_ws_and_comments(input, pos)?;
    let start = pos;
    while pos < n && !is_delim(input[pos]) {
        pos += 1;
    }
    if pos == start {
        return Err("malformed Newick: empty branch length after ':'".to_string());
    }
    Ok((TextRef::from_input(start, pos - start), pos))
}

/// Strictly iterative flat-arena Newick parser reusing `nodes` and `extra` backing buffers.
pub fn parse_newick_with_bufs<'a>(
    input: &'a [u8],
    mut nodes: Vec<Node>,
    mut extra: Vec<u8>,
) -> Result<Tree<'a>, String> {
    nodes.clear();
    extra.clear();
    let est_nodes = (input.len() / 12).max(16);
    if nodes.capacity() < est_nodes {
        nodes.reserve(est_nodes - nodes.len());
    }
    let mut tree = Tree {
        input,
        extra,
        nodes,
        root: 0,
    };

    let mut pos = skip_ws_and_comments(input, 0)?;
    if pos >= input.len() {
        return Err("malformed Newick: empty input".to_string());
    }
    if input[pos] == b';' {
        return Err("malformed Newick: empty tree".to_string());
    }

    let root = tree.add_node(NONE);
    tree.root = root;
    let mut cur = root;
    let mut depth = 0usize;
    let mut node_done = false;

    loop {
        pos = skip_ws_and_comments(input, pos)?;
        if pos >= input.len() {
            return Err("malformed Newick: unexpected end of input".to_string());
        }

        match input[pos] {
            b'(' => {
                if node_done {
                    return Err("malformed Newick: unexpected '('".to_string());
                }
                depth += 1;
                pos += 1;
                cur = tree.add_node(cur);
            }
            b',' => {
                if depth == 0 {
                    return Err("malformed Newick: unexpected ',' outside parentheses".to_string());
                }
                let parent = tree.nodes[cur as usize].parent;
                pos += 1;
                cur = tree.add_node(parent);
                node_done = false;
            }
            b')' => {
                if depth == 0 {
                    return Err("malformed Newick: unmatched ')'".to_string());
                }
                depth -= 1;
                cur = tree.nodes[cur as usize].parent;
                pos += 1;
                pos = skip_ws_and_comments(input, pos)?;
                let (lbl, next_p) = read_label(input, pos)?;
                tree.nodes[cur as usize].label = lbl;
                let (len, next_p2) = read_length(input, next_p)?;
                tree.nodes[cur as usize].length = len;
                pos = next_p2;
                node_done = true;
            }
            b';' => {
                if depth != 0 {
                    return Err("malformed Newick: missing ')' before ';'".to_string());
                }
                pos += 1;
                pos = skip_ws_and_comments(input, pos)?;
                if pos != input.len() {
                    return Err("malformed Newick: trailing data after ';'".to_string());
                }
                return Ok(tree);
            }
            b':' => {
                if node_done {
                    return Err("malformed Newick: unexpected ':'".to_string());
                }
                let (len, next_p) = read_length(input, pos)?;
                tree.nodes[cur as usize].length = len;
                pos = next_p;
                node_done = true;
            }
            _ => {
                if node_done {
                    return Err("malformed Newick: unexpected token".to_string());
                }
                let (lbl, next_p) = read_label(input, pos)?;
                if lbl.is_empty() {
                    return Err("malformed Newick: unexpected token".to_string());
                }
                tree.nodes[cur as usize].label = lbl;
                let (len, next_p2) = read_length(input, next_p)?;
                tree.nodes[cur as usize].length = len;
                pos = next_p2;
                node_done = true;
            }
        }
    }
}

#[cfg(test)]
pub fn parse_newick(input: &[u8]) -> Result<Tree<'_>, String> {
    parse_newick_with_bufs(input, Vec::new(), Vec::new())
}
