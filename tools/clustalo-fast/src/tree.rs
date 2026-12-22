//! Rooted binary guide trees, MUSCLE-style UPGMA (`muscle_upgma.c`) and tree grafting
//! (`AppendTree`). Only topology and left/right orientation matter for the alignment order; branch
//! lengths are kept for `--guidetree-out`.

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TNode {
    Leaf(usize),
    Inner(usize, usize),
}

#[derive(Clone, Debug)]
pub struct Tree {
    pub nodes: Vec<TNode>,
    pub root: usize,
    /// Length of the edge from each node to its parent (unused for the root). `f32` like MUSCLE's
    /// `dist_t`, so the Newick output prints the same digits.
    pub len: Vec<f32>,
}

const INSANE: usize = 8888888;
const BIG_DIST: f32 = 1e29;

#[inline]
fn tri(i: usize, j: usize) -> usize {
    if i >= j {
        j + i * (i - 1) / 2
    } else {
        i + j * (j - 1) / 2
    }
}

/// UPGMA with average linkage, float distances, MUSCLE's approximate nearest-neighbour
/// bookkeeping. `dist(i, j)` is called for j < i and must return the double distance.
pub fn upgma<F: Fn(usize, usize) -> f64>(n: usize, dist: F) -> Tree {
    if n == 1 {
        return Tree::leaf();
    }
    let tsize = n * (n - 1) / 2;
    let mut g = vec![0f32; tsize];
    let mut node_index: Vec<usize> = (0..n).collect();
    let mut nn = vec![INSANE; n];
    let mut min_dist = vec![BIG_DIST; n];
    for i in 1..n {
        let base = tri(i, 0);
        for j in 0..i {
            let d = dist(i, j) as f32;
            g[base + j] = d;
            if d < min_dist[i] {
                min_dist[i] = d;
                nn[i] = j;
            }
            if d < min_dist[j] {
                min_dist[j] = d;
                nn[j] = i;
            }
        }
    }
    let mut left = vec![0usize; n - 1];
    let mut right = vec![0usize; n - 1];
    let mut height = vec![0f32; n - 1];
    let mut len = vec![0f32; 2 * n - 1];
    for inode in 0..n - 1 {
        let mut new_min = BIG_DIST;
        let mut new_nn = INSANE;
        let mut lmin = INSANE;
        let mut rmin = INSANE;
        let mut dmin = BIG_DIST;
        for j in 0..n {
            if node_index[j] == INSANE {
                continue;
            }
            let d = min_dist[j];
            if d < dmin {
                dmin = d;
                lmin = j;
                rmin = nn[j];
            }
        }
        assert!(
            lmin != INSANE && rmin != INSANE,
            "UPGMA: no nearest neighbour"
        );
        for j in 0..n {
            if j == lmin || j == rmin || node_index[j] == INSANE {
                continue;
            }
            let vl = tri(lmin, j);
            let vr = tri(rmin, j);
            let nd = (g[vl] + g[vr]) / 2.0f32;
            if nn[j] == rmin {
                nn[j] = lmin;
            }
            g[vl] = nd;
            if nd < new_min {
                new_min = nd;
                new_nn = j;
            }
        }
        left[inode] = node_index[lmin];
        right[inode] = node_index[rmin];
        // branch lengths as in MuscleUpgma2: new height = d(L,R)/2, edge = height - child height
        let h = g[tri(lmin, rmin)] / 2.0f32;
        let child_h = |nd: usize| if nd < n { 0.0f32 } else { height[nd - n] };
        len[left[inode]] = h - child_h(left[inode]);
        len[right[inode]] = h - child_h(right[inode]);
        height[inode] = h;
        node_index[lmin] = n + inode;
        nn[lmin] = new_nn;
        min_dist[lmin] = new_min;
        node_index[rmin] = INSANE;
    }
    let mut nodes = Vec::with_capacity(2 * n - 1);
    for i in 0..n {
        nodes.push(TNode::Leaf(i));
    }
    for i in 0..n - 1 {
        nodes.push(TNode::Inner(left[i], right[i]));
    }
    Tree {
        root: 2 * n - 2,
        nodes,
        len,
    }
}

impl Tree {
    /// A single leaf (id 0) that is also the root.
    pub fn leaf() -> Tree {
        Tree {
            nodes: vec![TNode::Leaf(0)],
            root: 0,
            len: vec![0.0],
        }
    }

    /// Map leaf ids through `map` (leaf id -> new id).
    pub fn relabel(&mut self, map: &[usize]) {
        for nd in self.nodes.iter_mut() {
            if let TNode::Leaf(id) = nd {
                *id = map[*id];
            }
        }
    }

    /// Node index of the leaf carrying `id`.
    pub fn leaf_nodes(&self) -> Vec<(usize, usize)> {
        self.nodes
            .iter()
            .enumerate()
            .filter_map(|(i, n)| {
                if let TNode::Leaf(id) = n {
                    Some((*id, i))
                } else {
                    None
                }
            })
            .collect()
    }

    /// Replace leaf node `at` by the whole `src` tree (AppendTree semantics: `at` keeps its own edge
    /// to its parent, the other src nodes keep theirs).
    pub fn graft(&mut self, at: usize, src: &Tree) {
        let off = self.nodes.len();
        let mut map = vec![0usize; src.nodes.len()];
        let mut k = 0;
        for i in 0..src.nodes.len() {
            if i == src.root {
                map[i] = at;
            } else {
                map[i] = off + k;
                k += 1;
            }
        }
        for i in 0..src.nodes.len() {
            if i == src.root {
                continue;
            }
            let nd = match src.nodes[i] {
                TNode::Leaf(id) => TNode::Leaf(id),
                TNode::Inner(l, r) => TNode::Inner(map[l], map[r]),
            };
            self.nodes.push(nd);
            self.len.push(src.len[i]);
        }
        self.nodes[at] = match src.nodes[src.root] {
            TNode::Leaf(id) => TNode::Leaf(id),
            TNode::Inner(l, r) => TNode::Inner(map[l], map[r]),
        };
    }

    /// Post-order (left, right, parent) node visit order, like TraverseTree.
    pub fn postorder(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.nodes.len());
        let mut stack: Vec<(usize, bool)> = vec![(self.root, false)];
        while let Some((nd, expanded)) = stack.pop() {
            match self.nodes[nd] {
                TNode::Leaf(_) => out.push(nd),
                TNode::Inner(l, r) => {
                    if expanded {
                        out.push(nd);
                    } else {
                        stack.push((nd, true));
                        stack.push((r, false));
                        stack.push((l, false));
                    }
                }
            }
        }
        out
    }

    /// Newick exactly as MUSCLE's `TreeToFileNodeRooted` writes it (`--guidetree-out`).
    pub fn newick(&self, names: &[String]) -> String {
        fn rec(t: &Tree, n: usize, names: &[String], s: &mut String) {
            let group = n == t.root || matches!(t.nodes[n], TNode::Inner(..));
            if group {
                s.push_str("(\n");
            }
            match t.nodes[n] {
                TNode::Leaf(id) => s.push_str(&names[id]),
                TNode::Inner(l, r) => {
                    rec(t, l, names, s);
                    s.push_str(",\n");
                    rec(t, r, names, s);
                }
            }
            if group {
                s.push(')');
            }
            if n != t.root {
                s.push(':');
                s.push_str(&fmt_g(t.len[n] as f64));
            }
            s.push('\n');
        }
        let mut s = String::new();
        rec(self, self.root, names, &mut s);
        s.push_str(";\n");
        s
    }
}

/// C `printf("%g", x)`, via the C library so rounding and exponent form match byte for byte.
fn fmt_g(x: f64) -> String {
    let mut buf = [0u8; 64];
    let n = unsafe {
        libc::snprintf(
            buf.as_mut_ptr() as *mut libc::c_char,
            buf.len(),
            c"%g".as_ptr(),
            x,
        )
    };
    String::from_utf8_lossy(&buf[..(n.max(0) as usize).min(buf.len() - 1)]).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fmt_g_matches_printf() {
        for (x, want) in [
            (0.0, "0"),
            (0.426259f32 as f64, "0.426259"),
            (0.01953125, "0.0195312"),
            (1.5e-5, "1.5e-05"),
            (-0.0123, "-0.0123"),
            (1234567.0, "1.23457e+06"),
        ] {
            assert_eq!(fmt_g(x), want);
        }
    }

    #[test]
    fn upgma_branch_lengths_and_newick() {
        // d(0,1)=0.2, d(0,2)=d(1,2)=0.6: ((a,b),c) with heights 0.1 and 0.3
        let d = |i: usize, j: usize| match (i.max(j), i.min(j)) {
            (1, 0) => 0.2,
            _ => 0.6,
        };
        let t = upgma(3, d);
        let names: Vec<String> = ["a", "b", "c"].iter().map(|s| s.to_string()).collect();
        assert_eq!(
            t.newick(&names),
            "(\n(\na:0.1\n,\nb:0.1\n):0.2\n,\nc:0.3\n)\n;\n"
        );
    }

    #[test]
    fn graft_keeps_replaced_leaf_edge() {
        let mut t = upgma(2, |_, _| 1.0); // (x:0.5, y:0.5)
        let mut sub = upgma(2, |_, _| 0.4); // (p:0.2, q:0.2)
        sub.relabel(&[2, 3]);
        let at = t
            .leaf_nodes()
            .into_iter()
            .find(|&(id, _)| id == 1)
            .unwrap()
            .1;
        t.graft(at, &sub);
        let names: Vec<String> = ["x", "y", "p", "q"].iter().map(|s| s.to_string()).collect();
        assert_eq!(
            t.newick(&names),
            "(\nx:0.5\n,\n(\np:0.2\n,\nq:0.2\n):0.5\n)\n;\n"
        );
    }
}
