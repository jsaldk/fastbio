//! Guide-tree construction: full k-tuple distance matrix + UPGMA for small inputs, mBed
//! (seed embedding + bisecting k-means + per-cluster UPGMA) above the cluster size
//! (`mbed.c`, `AlignmentOrder` in `clustal-omega.c`).

use crate::kmeans::{run_kmeans_pp_slab, KmNode};
use crate::ktuple::{ktuple_dist, max_aln_length, KSeq, KWork, KtupleParam};
use crate::rng::GlibcRand;
use crate::tree::{upgma, TNode, Tree};
use rayon::prelude::*;
use std::collections::VecDeque;

pub const RESTARTS_PER_SPLIT: usize = 10;

pub struct DistCtx<'a> {
    pub seqs: &'a [KSeq],
    pub param: KtupleParam,
    pub gpu: Option<&'a crate::gpu::GpuCtx>,
}

impl<'a> DistCtx<'a> {
    /// Distances for row sequences `rows` against `cols`: out[r*cols.len()+c] = d(rows[r], cols[c])
    /// computed with rows[r] as sequence 1. `mal` = max_aln_length for this call.
    pub fn block(&self, pairs: &[(u32, u32)], mal: usize) -> Vec<f64> {
        if let Some(g) = self.gpu {
            let mals = vec![mal as u32; pairs.len()];
            if let Some(v) = g.ktuple_pairs(self.seqs, &self.param, pairs, &mals) {
                return v;
            }
        }
        self.block_cpu(pairs, |_| mal)
    }

    /// Like `block` with a per-pair max_aln_length.
    pub fn block_multi(&self, pairs: &[(u32, u32)], mals: &[u32]) -> Vec<f64> {
        if let Some(g) = self.gpu {
            if let Some(v) = g.ktuple_pairs(self.seqs, &self.param, pairs, mals) {
                return v;
            }
        }
        self.block_cpu(pairs, |k| mals[k] as usize)
    }

    fn block_cpu(&self, pairs: &[(u32, u32)], mal: impl Fn(usize) -> usize + Sync) -> Vec<f64> {
        let chunk = 256;
        let mut out = vec![0.0f64; pairs.len()];
        out.par_chunks_mut(chunk)
            .enumerate()
            .for_each_init(KWork::new, |w, (ci, o)| {
                let base = ci * chunk;
                for (k, slot) in o.iter_mut().enumerate() {
                    let (a, b) = pairs[base + k];
                    *slot = ktuple_dist(
                        &self.seqs[a as usize],
                        &self.seqs[b as usize],
                        &self.param,
                        mal(base + k),
                        w,
                    );
                }
            });
        out
    }

    fn mal_of(&self, idx: &[usize]) -> usize {
        let m = idx
            .iter()
            .map(|&i| self.seqs[i].len as usize)
            .max()
            .unwrap_or(0);
        max_aln_length(m, &self.param)
    }

    fn mal_all(&self, n: usize) -> usize {
        let m = self.seqs[..n]
            .iter()
            .map(|s| s.len as usize)
            .max()
            .unwrap_or(0);
        max_aln_length(m, &self.param)
    }

    /// Full pairwise matrix over `idx` (lower index plays sequence 1), UPGMA, leaf ids = positions in idx.
    pub fn full_upgma(&self, idx: &[usize]) -> Tree {
        let n = idx.len();
        if n == 1 {
            return Tree::leaf();
        }
        let mal = self.mal_of(idx);
        if self.gpu.is_none() {
            let n_pairs = n * (n - 1) / 2;
            let rowstart: Vec<usize> = (0..n).map(|i| i * (2 * n - i - 1) / 2).collect();
            let mut d = vec![0.0f64; n_pairs];
            let base_addr = d.as_mut_ptr() as usize;
            let rs_ref = &rowstart;
            if n >= 32 {
                (0..n).into_par_iter().for_each_init(KWork::new, |w, i| {
                    let s1 = &self.seqs[idx[i]];
                    let row_ptr = (base_addr as *mut f64).wrapping_add(rs_ref[i]);
                    for j in (i + 1)..n {
                        let val = ktuple_dist(s1, &self.seqs[idx[j]], &self.param, mal, w);
                        // SAFETY: each row i writes disjoint upper-triangle slice [rs[i]..rs[i]+n-i-1].
                        unsafe { *row_ptr.add(j - i - 1) = val };
                    }
                });
            } else {
                let mut w = KWork::new();
                for i in 0..n {
                    let s1 = &self.seqs[idx[i]];
                    let off = rowstart[i];
                    for j in (i + 1)..n {
                        d[off + (j - i - 1)] =
                            ktuple_dist(s1, &self.seqs[idx[j]], &self.param, mal, &mut w);
                    }
                }
            }
            return upgma(n, |i, j| d[rowstart[j] + (i - j - 1)]);
        }
        let mut pairs = Vec::with_capacity(n * (n - 1) / 2);
        for i in 0..n {
            for j in i + 1..n {
                pairs.push((idx[i] as u32, idx[j] as u32));
            }
        }
        let d = self.block(&pairs, mal);
        upgma_from(n, &d)
    }

    fn pairs_of(&self, idx: &[usize]) -> Vec<(u32, u32)> {
        let n = idx.len();
        let mut pairs = Vec::with_capacity(n * (n - 1) / 2);
        for i in 0..n {
            for j in i + 1..n {
                pairs.push((idx[i] as u32, idx[j] as u32));
            }
        }
        pairs
    }
}

/// UPGMA over the condensed upper-triangle distances of n items.
fn upgma_from(n: usize, d: &[f64]) -> Tree {
    if n == 1 {
        return Tree::leaf();
    }
    {
        // pair (i,j), i<j at offset rowstart(i) + (j-i-1)
        let rowstart: Vec<usize> = (0..n).map(|i| i * (2 * n - i - 1) / 2).collect();
        upgma(n, |i, j| {
            // called with j < i
            d[rowstart[j] + (i - j - 1)]
        })
    }
}

/// Number of mBed seeds: (int) pow(log2(n), 2) with log2(x) = 1.442695041*log(x).
#[allow(clippy::approx_constant)]
fn num_seeds(n: usize) -> usize {
    let l = 1.442695041f64 * (n as f64).ln();
    let s = l.powf(2.0) as usize;
    if s >= n {
        n - 1
    } else {
        s
    }
}

pub fn build_guide_tree(ctx: &DistCtx, n: usize, cluster_size: usize, use_mbed: bool) -> Tree {
    if n == 2 {
        return Tree {
            nodes: vec![TNode::Leaf(0), TNode::Leaf(1), TNode::Inner(0, 1)],
            root: 2,
            len: vec![0.0; 3],
        };
    }
    if !use_mbed {
        let all: Vec<usize> = (0..n).collect();
        return ctx.full_upgma(&all);
    }
    mbed(ctx, n, cluster_size)
}

fn mbed(ctx: &DistCtx, n: usize, cluster_size: usize) -> Tree {
    let nseeds = num_seeds(n);
    // seeds: constant stride from length-sorted (descending, stable) sequences
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| ctx.seqs[b].len.cmp(&ctx.seqs[a].len));
    let step = n / nseeds;
    let mut seeds = Vec::with_capacity(nseeds);
    let mut si = 0;
    while seeds.len() < nseeds {
        seeds.push(order[si]);
        si += step;
    }
    // SeqToVec: swap seeds to the front, compute rows < nseeds
    let mut sorted_seeds = seeds.clone();
    sorted_seeds.sort();
    let mut perm: Vec<usize> = (0..n).collect(); // perm[pos] = original index
    for (k, &s) in sorted_seeds.iter().enumerate() {
        if s != k {
            perm.swap(s, k);
        }
    }
    let mal = ctx.mal_all(n);
    let tp = std::time::Instant::now();
    let dim = nseeds;
    let vecs = if ctx.gpu.is_none() {
        seed_vectors_cpu(ctx, &perm, dim, mal)
    } else {
        seed_vectors_batched(ctx, &perm, dim, mal)
    };
    crate::prof("mbed seed distances", tp);

    // bisecting k-means
    let tp = std::time::Instant::now();
    let mut rng = GlibcRand::new(1);
    let mut centers: Vec<Vec<f64>> = vec![vec![0.0; dim]];
    let mut members: Vec<Vec<usize>> = vec![(0..n).collect()];
    let mut queue: VecDeque<usize> = VecDeque::new();
    let mut slab = if n > cluster_size {
        queue.push_back(0);
        vec![0.0f64; 3 * n.saturating_sub(1) * dim]
    } else {
        Vec::new()
    };
    let mut node_slab = if n > cluster_size {
        vec![KmNode::default(); 2 * n]
    } else {
        Vec::new()
    };
    // FIFO bisection processed in waves: every split currently queued is independent of the
    // others except through the shared rand() stream, and a k=2 split with RESTARTS_PER_SPLIT
    // seedings consumes exactly DRAWS_PER_SPLIT draws (GetRandom = 2 draws, one cutoff draw; the
    // retry loop cannot trigger because the cutoff never exceeds the in-order total). Each split
    // therefore gets the stream advanced to its queue position, and the results are applied in
    // queue order: identical to the sequential reference.
    const DRAWS_PER_SPLIT: usize = RESTARTS_PER_SPLIT * 3;
    while !queue.is_empty() {
        let wave: Vec<usize> = queue.drain(..).collect();
        let mut jobs = Vec::with_capacity(wave.len());
        let mut slab_rem = slab.as_mut_slice();
        let mut node_rem = node_slab.as_mut_slice();
        for &cl in &wave {
            let start = rng.clone();
            rng.skip(DRAWS_PER_SPLIT);
            let m = members[cl].len();
            let (my_slab, rest_s) = slab_rem.split_at_mut(3 * (m - 1) * dim);
            slab_rem = rest_s;
            let (my_nodes, rest_n) = node_rem.split_at_mut(2 * m - 1);
            node_rem = rest_n;
            jobs.push((cl, start, my_nodes, my_slab));
        }
        let results: Vec<(Vec<f64>, Vec<i32>)> = jobs
            .into_par_iter()
            .map(|(cl, mut r, my_nodes, my_slab)| {
                let mem = &members[cl];
                let m = mem.len();
                let mut asg = vec![0i32; m];
                let mut kc = vec![0.0f64; 2 * dim];
                let mut expect = r.clone();
                expect.skip(DRAWS_PER_SPLIT);
                run_kmeans_pp_slab(
                    &mut r,
                    mem,
                    2,
                    dim,
                    &vecs,
                    RESTARTS_PER_SPLIT,
                    my_nodes,
                    my_slab,
                    &mut kc,
                    &mut asg,
                );
                assert!(
                    r == expect,
                    "k-means split consumed an unexpected number of rand() draws"
                );
                (kc, asg)
            })
            .collect();
        for (&cl, (kc, asg)) in wave.iter().zip(results) {
            if kc[0].is_nan() || kc[dim + 1].is_nan() {
                continue;
            }
            let newc = centers.len();
            centers[cl].copy_from_slice(&kc[0..dim]);
            centers.push(kc[dim..2 * dim].to_vec());
            let old = std::mem::take(&mut members[cl]);
            let mut a = Vec::new();
            let mut b = Vec::new();
            for (k, &o) in old.iter().enumerate() {
                if asg[k] == 0 {
                    a.push(o);
                } else {
                    b.push(o);
                }
            }
            members[cl] = a;
            members.push(b);
            if members[cl].len() > cluster_size {
                queue.push_back(cl);
            }
            if members[newc].len() > cluster_size {
                queue.push_back(newc);
            }
        }
    }
    drop(slab);
    drop(node_slab);
    drop(vecs);
    crate::prof("mbed bisecting k-means", tp);
    let tp = std::time::Instant::now();
    let nc = centers.len();
    // UPGMA on Euclidean distances between cluster centres
    let mut tree = upgma(nc, |i, j| {
        let mut s = 0.0f64;
        for k in 0..dim {
            let x = centers[j][k] - centers[i][k];
            s += x * x;
        }
        s.sqrt()
    });
    drop(centers);
    let leafnode: Vec<usize> = {
        let mut v = vec![0usize; nc];
        for (id, nd) in tree.leaf_nodes() {
            v[id] = nd;
        }
        v
    };
    // within-cluster full distances (clusters in parallel; inner block also parallel)
    let subtrees: Vec<Tree> = if ctx.gpu.is_some() {
        // one batched distance call over all clusters (per-cluster max_aln_length)
        let mut pairs = Vec::new();
        let mut mals = Vec::new();
        let mut spans = Vec::with_capacity(members.len());
        for mem in &members {
            let st = pairs.len();
            let mal = ctx.mal_of(mem) as u32;
            pairs.extend(ctx.pairs_of(mem));
            mals.resize(pairs.len(), mal);
            spans.push(st..pairs.len());
        }
        let d = ctx.block_multi(&pairs, &mals);
        members
            .par_iter()
            .zip(spans.into_par_iter())
            .map(|(mem, sp)| {
                let mut t = upgma_from(mem.len(), &d[sp]);
                t.relabel(mem);
                t
            })
            .collect()
    } else {
        members
            .par_iter()
            .map(|mem| {
                let mut t = ctx.full_upgma(mem);
                t.relabel(mem);
                t
            })
            .collect()
    };
    crate::prof("mbed cluster subtrees", tp);
    for (ci, st) in subtrees.iter().enumerate() {
        tree.graft(leafnode[ci], st);
    }
    tree
}

// Each worker owns whole rows in original sequence order. Only seeds need a
// cutoff: score each pair once, with the earlier seed as sequence 1, just
// like the packed upper triangle. Diagonals stay +0.0.
fn seed_vectors_cpu(ctx: &DistCtx, perm: &[usize], dim: usize, mal: usize) -> Vec<f64> {
    let seeds = &perm[..dim];
    let mut cutoff = vec![dim; perm.len()];
    for (s, &orig) in seeds.iter().enumerate() {
        cutoff[orig] = s;
    }
    let mut vecs = vec![0.0; perm.len() * dim];
    if dim == 0 {
        return vecs;
    }
    vecs.par_chunks_mut(dim)
        .enumerate()
        .for_each_init(KWork::new, |w, (orig, row)| {
            for s in 0..cutoff[orig] {
                row[s] = ktuple_dist(
                    &ctx.seqs[seeds[s]],
                    &ctx.seqs[orig],
                    &ctx.param,
                    mal,
                    w,
                );
            }
        });
    // Mirror only the seed-by-seed block after the parallel writes finish.
    for (r, &a) in seeds.iter().enumerate() {
        for (s, &b) in seeds[..r].iter().enumerate() {
            vecs[b * dim + r] = vecs[a * dim + s];
        }
    }
    vecs
}

// Keep one batch for CUDA and its automatic work threshold.
fn seed_vectors_batched(ctx: &DistCtx, perm: &[usize], nseeds: usize, mal: usize) -> Vec<f64> {
    let n = perm.len();
    let mut pairs = Vec::with_capacity(nseeds * n);
    for r in 0..nseeds {
        for c in (r + 1)..n {
            pairs.push((perm[r] as u32, perm[c] as u32));
        }
    }
    let d = ctx.block(&pairs, mal);
    drop(pairs);
    let mut rowstart = vec![0usize; nseeds];
    let mut acc = 0;
    for r in 0..nseeds {
        rowstart[r] = acc;
        acc += n - r - 1;
    }
    let get = |a: usize, b: usize| -> f64 {
        // symmetric value at positions (a, b) with min(a,b) < nseeds
        if a == b {
            0.0
        } else {
            let (r, c) = if a < b { (a, b) } else { (b, a) };
            d[rowstart[r] + (c - r - 1)]
        }
    };
    let dim = nseeds;
    let mut vecs = vec![0.0f64; n * dim];
    for pos in 0..n {
        let orig = perm[pos];
        for s in 0..dim {
            vecs[orig * dim + s] = get(pos, s);
        }
    }
    vecs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ktuple::PROTEIN_PARAM;

    #[test]
    fn cpu_seed_vectors_match_packed_pairs_bitwise() {
        let param = PROTEIN_PARAM;
        let seqs: Vec<_> = (0usize..67)
            .map(|i| {
                let seq: Vec<_> = (0..(12 + i % 23))
                    .map(|j| b"ACDEFGHIKLMNPQRSTVWY"[(i * 3 + j * 7 + j * i) % 20])
                    .collect();
                KSeq::new(&seq, false, &param)
            })
            .collect();
        let ctx = DistCtx {
            seqs: &seqs,
            param,
            gpu: None,
        };
        let n = seqs.len();
        // Nontrivial seed positions, unequal lengths, and multiple packed chunks.
        let perm: Vec<_> = (0..n).map(|i| (17 * i + 13) % n).collect();
        let mal = ctx.mal_of(&perm);
        for dim in [1, num_seeds(n), n - 1] {
            let expected = seed_vectors_batched(&ctx, &perm, dim, mal);
            let actual = seed_vectors_cpu(&ctx, &perm, dim, mal);
            assert_eq!(actual.len(), expected.len());
            for (i, (x, y)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "dim={dim}, offset={i}");
            }
        }
    }
}
