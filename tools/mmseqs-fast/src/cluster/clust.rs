//! Port of MMseqs2 `clust` (Clustering + ClusteringAlgorithms + AlignmentSymmetry).
//!
//! Flat-CSR implementation with O(1) key->pos lookup, O(N) counting sort on lengths and
//! final clusters, and zero per-vertex `Vec` heap allocations while preserving exact
//! upstream `addMissingLinks` element ordering and set-cover tie-breaking.

/// One cluster: representative key followed by member keys.
pub type Cluster = Vec<u32>;

/// Build `order` sorted by `(Reverse(lens[i]), i)` using O(N) counting sort when lengths
/// fit in `<= 65535`, falling back to `sort_unstable_by`.
fn sort_by_length_desc(lens: &[u32]) -> Vec<u32> {
    let n = lens.len();
    let max_len = lens.iter().copied().max().unwrap_or(0) as usize;
    if max_len <= 65535 && n > 64 {
        let mut cnt = vec![0u32; max_len + 2];
        for &l in lens {
            cnt[max_len - l as usize + 1] += 1;
        }
        for i in 1..=max_len + 1 {
            cnt[i] += cnt[i - 1];
        }
        let mut order = vec![0u32; n];
        for (i, &l) in lens.iter().enumerate() {
            let b = max_len - l as usize;
            let p = cnt[b] as usize;
            cnt[b] = (p + 1) as u32;
            order[p] = i as u32;
        }
        order
    } else {
        let mut order: Vec<u32> = (0..n as u32).collect();
        order.sort_unstable_by(|&a, &b| lens[b as usize].cmp(&lens[a as usize]).then(a.cmp(&b)));
        order
    }
}

/// `keys[i]` ascending; `lens[i]` its sequence length; `sets[i]` the result list of `keys[i]`.
/// `empty_score` is the self score used for empty lists. `mode`: 0 set cover, 1 connected
/// component, 2/3 greedy.
pub fn clust(keys: &[u32], lens: &[u32], sets: &[Vec<(u32, u16)>], empty_score: u16, mode: u8, max_iter: i32) -> Vec<Cluster> {
    let n = keys.len();
    assert_eq!(sets.len(), n, "clust: result DB size != sequence DB size");
    if n == 0 {
        return Vec::new();
    }
    let order = sort_by_length_desc(lens);
    let mut pos_of = vec![0u32; n];
    for (s, &l) in order.iter().enumerate() {
        pos_of[l as usize] = s as u32;
    }

    // O(1) key -> sorted-position map.
    let is_identity_keys = keys.last().copied().unwrap_or(0) as usize + 1 == n && keys[0] == 0;
    let dense_map: Vec<u32> = if is_identity_keys {
        Vec::new()
    } else {
        let max_k = keys.last().copied().unwrap_or(0) as usize;
        if max_k <= (n * 8).max(1 << 20) {
            let mut m = vec![u32::MAX; max_k + 1];
            for (l, &k) in keys.iter().enumerate() {
                m[k as usize] = pos_of[l];
            }
            m
        } else {
            Vec::new()
        }
    };
    let key_pos = |key: u32| -> u32 {
        if is_identity_keys {
            return pos_of[key as usize];
        }
        if !dense_map.is_empty() {
            let p = dense_map.get(key as usize).copied().unwrap_or(u32::MAX);
            if p != u32::MAX {
                return p;
            }
            panic!("clust: element {key} contained in some alignment list, but not contained in the sequence database");
        }
        let l = keys.binary_search(&key).unwrap_or_else(|_| {
            panic!("clust: element {key} contained in some alignment list, but not contained in the sequence database")
        });
        pos_of[l]
    };

    let mut assigned = vec![u32::MAX; n];
    if mode >= 2 {
        for s in 0..n {
            let set = &sets[order[s] as usize];
            if assigned[s] != u32::MAX || set.len() <= 1 {
                continue;
            }
            for &(k, _) in set {
                let e = key_pos(k) as usize;
                if assigned[e] == u32::MAX {
                    assigned[e] = s as u32;
                }
            }
        }
        for (s, a) in assigned.iter_mut().enumerate() {
            if *a == u32::MAX {
                *a = s as u32;
            }
        }
    } else {
        // Build flat CSR of input adjacency lists (zero per-vertex Vec allocations).
        let mut orig_off = Vec::with_capacity(n + 1);
        orig_off.push(0u32);
        let mut total_in = 0usize;
        for s in 0..n {
            let l = sets[order[s] as usize].len().max(1);
            total_in += l;
            orig_off.push(total_in as u32);
        }
        let mut orig_adj = Vec::with_capacity(total_in);
        let mut orig_sc = Vec::with_capacity(total_in);
        for s in 0..n {
            let set = &sets[order[s] as usize];
            if set.is_empty() {
                orig_adj.push(s as u32);
                orig_sc.push(empty_score);
            } else {
                for &(k, sc) in set {
                    orig_adj.push(key_pos(k));
                    orig_sc.push(sc);
                }
            }
        }

        // For high-degree vertices (deg > 16), store sorted slices in a flat aux buffer for O(log deg) lookup.
        let mut hi_start = vec![u32::MAX; n];
        let mut hi_sorted: Vec<u32> = Vec::new();
        for e in 0..n {
            let a0 = orig_off[e] as usize;
            let a1 = orig_off[e + 1] as usize;
            if a1 - a0 > 16 {
                hi_start[e] = hi_sorted.len() as u32;
                let s0 = hi_sorted.len();
                hi_sorted.extend_from_slice(&orig_adj[a0..a1]);
                hi_sorted[s0..].sort_unstable();
            }
        }

        // Pass 1: findMissingLinks — count extra reverse edges per vertex and mark missing edges.
        let mut extra = vec![0u32; n];
        let mut is_missing = vec![0u8; total_in];
        let mut total_missing = 0usize;
        for s in 0..n {
            let s32 = s as u32;
            let a0 = orig_off[s] as usize;
            let a1 = orig_off[s + 1] as usize;
            for idx in a0..a1 {
                let e = orig_adj[idx] as usize;
                if e == s {
                    continue;
                }
                let e0 = orig_off[e] as usize;
                let e1 = orig_off[e + 1] as usize;
                let deg = e1 - e0;
                let found = if deg <= 16 {
                    orig_adj[e0..e1].contains(&s32)
                } else {
                    let hs = hi_start[e] as usize;
                    hi_sorted[hs..hs + deg].binary_search(&s32).is_ok()
                };
                if !found {
                    is_missing[idx] = 1;
                    extra[e] += 1;
                    total_missing += 1;
                }
            }
        }

        // Build symmetrized flat CSR preserving EXACT upstream addMissingLinks order:
        // original edges of `e` followed by missing reverse links `s` in ascending `s = 0..n` order.
        let mut off = Vec::with_capacity(n + 1);
        off.push(0u32);
        let mut cur = 0u32;
        for e in 0..n {
            let old_len = orig_off[e + 1] - orig_off[e];
            cur += old_len + extra[e];
            off.push(cur);
        }
        let total_sym = cur as usize;
        let (adj, sc) = if total_missing == 0 {
            (orig_adj, orig_sc)
        } else {
            let mut adj = vec![0u32; total_sym];
            let mut sc = vec![0u16; total_sym];
            let mut cursor = vec![0u32; n];
            for e in 0..n {
                let o0 = orig_off[e] as usize;
                let o1 = orig_off[e + 1] as usize;
                let d0 = off[e] as usize;
                let len_e = o1 - o0;
                adj[d0..d0 + len_e].copy_from_slice(&orig_adj[o0..o1]);
                sc[d0..d0 + len_e].copy_from_slice(&orig_sc[o0..o1]);
                cursor[e] = (d0 + len_e) as u32;
            }
            for s in 0..n {
                let s32 = s as u32;
                let a0 = orig_off[s] as usize;
                let a1 = orig_off[s + 1] as usize;
                for idx in a0..a1 {
                    if is_missing[idx] != 0 {
                        let e = orig_adj[idx] as usize;
                        let p = cursor[e] as usize;
                        cursor[e] = (p + 1) as u32;
                        adj[p] = s32;
                        sc[p] = orig_sc[idx];
                    }
                }
            }
            (adj, sc)
        };

        let mut sizes: Vec<i32> = Vec::with_capacity(n);
        let mut max_size = 0usize;
        for i in 0..n {
            let sz = (off[i + 1] - off[i]) as i32;
            if sz as usize > max_size {
                max_size = sz as usize;
            }
            sizes.push(sz);
        }

        // initClustersizes
        let mut abund = vec![0u32; max_size + 1];
        for &sz in &sizes {
            abund[sz as usize] += 1;
        }
        let mut borders = vec![0u32; max_size + 1];
        for i in 1..=max_size {
            borders[i] = borders[i - 1] + abund[i - 1];
        }
        let mut sorted_sizes = vec![0u32; n + 1];
        let mut id2pos = vec![0u32; n + 1];
        abund.fill(0);
        for i in 0..n {
            let sz = sizes[i] as usize;
            let p = borders[sz] + abund[sz];
            sorted_sizes[p as usize] = i as u32;
            id2pos[i] = p;
            abund[sz] += 1;
        }

        if mode == 0 {
            let mut best = vec![i16::MIN; n];
            for cl in (0..n).rev() {
                let rep = sorted_sizes[cl];
                if rep == u32::MAX {
                    continue;
                }
                let rep = rep as usize;
                // remove(rep)
                sizes[rep] = 0;
                sorted_sizes[id2pos[rep] as usize] = u32::MAX;
                id2pos[rep] = u32::MAX;
                assigned[rep] = rep as u32;
                let r0 = off[rep] as usize;
                let r1 = off[rep + 1] as usize;
                if r1 - r0 == 1 && adj[r0] as usize == rep {
                    // Singleton fast path: no other elements to update.
                    sizes[rep] = -1;
                    continue;
                }
                for ei in r0..r1 {
                    let e = adj[ei] as usize;
                    let sid = sc[ei] as i16;
                    if sid > best[e] {
                        assigned[e] = rep as u32;
                        best[e] = sid;
                    }
                    if e == rep || sizes[e] < 1 {
                        continue;
                    }
                    sizes[e] = 0;
                    sorted_sizes[id2pos[e] as usize] = u32::MAX;
                    id2pos[e] = u32::MAX;
                }
                for ei in r0..r1 {
                    let e = adj[ei] as usize;
                    if e == rep {
                        sizes[e] = -1;
                        continue;
                    }
                    if sizes[e] < 0 {
                        continue;
                    }
                    sizes[e] = -1;
                    let e0 = off[e] as usize;
                    let e1 = off[e + 1] as usize;
                    for &d_u32 in &adj[e0..e1] {
                        let d = d_u32 as usize;
                        let sd = sizes[d];
                        if sd == 1 {
                            eprintln!(
                                "clust: element {} deleted from {} that now is empty, but not assigned to a cluster",
                                keys[order[e] as usize],
                                keys[order[d] as usize]
                            );
                        } else if sd > 0 {
                            let old = id2pos[d];
                            let newp = borders[sd as usize];
                            let swap = sorted_sizes[newp as usize];
                            if swap != u32::MAX {
                                id2pos[swap as usize] = old;
                            }
                            sorted_sizes[old as usize] = swap;
                            sorted_sizes[newp as usize] = d as u32;
                            id2pos[d] = newp;
                            borders[sd as usize] += 1;
                            sizes[d] = sd - 1;
                        }
                    }
                }
            }
        } else {
            let mut q = std::collections::VecDeque::new();
            for cl in (0..n).rev() {
                let rep = sorted_sizes[cl] as usize;
                if assigned[rep] != u32::MAX {
                    continue;
                }
                assigned[rep] = rep as u32;
                q.push_back((rep, 0i32));
                while let Some((cur, it)) = q.pop_front() {
                    assigned[cur] = rep as u32;
                    let c0 = off[cur] as usize;
                    let c1 = off[cur + 1] as usize;
                    for &e_u32 in &adj[c0..c1] {
                        let e = e_u32 as usize;
                        if assigned[e] == u32::MAX && it < max_iter {
                            q.push_back((e, it + 1));
                        }
                        assigned[e] = rep as u32;
                    }
                }
            }
        }
    }

    // Group into clusters in ascending representative key order, members ascending (O(N) buckets).
    // `order[s]` is local index `l in 0..n` whose key is `keys[l]` (strictly ascending in `l`).
    let mut rep_local = vec![0u32; n];
    let mut cl_cnt = vec![0u32; n];
    let mut n_clusters = 0usize;
    for s in 0..n {
        let a = assigned[s];
        assert!(a != u32::MAX, "clust: sequence {} is not assigned to a cluster", keys[order[s] as usize]);
        let rl = order[a as usize];
        let ml = order[s];
        rep_local[ml as usize] = rl;
        if cl_cnt[rl as usize] == 0 {
            n_clusters += 1;
        }
        cl_cnt[rl as usize] += 1;
    }
    let mut cl_idx = vec![u32::MAX; n];
    let mut out: Vec<Cluster> = Vec::with_capacity(n_clusters);
    for l in 0..n {
        let c = cl_cnt[l];
        if c > 0 {
            cl_idx[l] = out.len() as u32;
            let mut v = Vec::with_capacity(c as usize);
            v.push(keys[l]);
            out.push(v);
        }
    }
    // Iterate `ml` in ascending order -> `keys[ml]` is already strictly ascending!
    for ml in 0..n {
        let rl = rep_local[ml] as usize;
        if ml != rl {
            out[cl_idx[rl] as usize].push(keys[ml]);
        }
    }
    out
}

/// `fastSeqIdToBuffer` then `atof(..) * 1000.0f` truncated to u16, as `clust` reads column 2.
#[inline]
pub fn seq_id_score(seq_id: f32) -> u16 {
    static LUT: std::sync::OnceLock<[u16; 1001]> = std::sync::OnceLock::new();
    let lut = LUT.get_or_init(|| {
        let mut t = [0u16; 1001];
        for (k, slot) in t.iter_mut().enumerate().take(1000) {
            let s = format!("0.{k:03}");
            *slot = (s.parse::<f64>().unwrap() * 1000.0) as u16;
        }
        t[1000] = 1000;
        t
    });
    if seq_id == 1.0 {
        return 1000;
    }
    if (0.0..1.0).contains(&seq_id) {
        let k = (seq_id * 1000.0) as i32;
        if (0..1000).contains(&k) {
            return lut[k as usize];
        }
    }
    let mut s = String::from("0.");
    if seq_id < 0.10 {
        s.push('0');
    }
    if seq_id < 0.01 {
        s.push('0');
    }
    s.push_str(&((seq_id * 1000.0) as i32).to_string());
    (s.parse::<f64>().unwrap() * 1000.0) as u16
}

/// Prefilter-format score as `clust` reads it: `|short(atoi(col1))|` as u16.
#[inline]
pub fn pref_score(score: i32) -> u16 {
    let s = score as i16;
    (if s > 0 { s } else { s.wrapping_neg() }) as u16
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn seq_id_text_roundtrip() {
        assert_eq!(seq_id_score(1.0), 1000);
        assert_eq!(seq_id_score(0.873), 873);
        assert_eq!(seq_id_score(0.05), 50);
        assert_eq!(seq_id_score(0.005), 5);
    }
    #[test]
    fn set_cover_small() {
        let keys = [0, 1, 2, 3];
        let lens = [10, 9, 8, 7];
        let sets = vec![vec![(0, 1000), (1, 900), (2, 950)], vec![(1, 1000), (0, 900)], vec![], vec![(3, 1000)]];
        let c = clust(&keys, &lens, &sets, 1000, 0, 1000);
        assert_eq!(c, vec![vec![0, 1, 2], vec![3]]);
    }
}
