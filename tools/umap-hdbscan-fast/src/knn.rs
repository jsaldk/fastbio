use crate::metric::{cmp_dist_idx, MetricSpace};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[derive(Clone, Debug)]
pub struct KnnResult {
    pub n: usize,
    pub k: usize,
    pub indices: Vec<u32>,
    pub distances: Vec<f32>,
}

impl KnnResult {
    #[inline]
    pub fn row_indices(&self, i: usize) -> &[u32] {
        let s = i * self.k;
        &self.indices[s..s + self.k]
    }

    #[inline]
    pub fn row_distances(&self, i: usize) -> &[f32] {
        let s = i * self.k;
        &self.distances[s..s + self.k]
    }
}

#[derive(Clone, Copy)]
struct HeapEntry {
    dist: f32,
    idx: u32,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        cmp_dist_idx(self.dist, self.idx, other.dist, other.idx) == Ordering::Equal
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        cmp_dist_idx(self.dist, self.idx, other.dist, other.idx)
    }
}

pub fn exact_knn(space: &MetricSpace, k: usize, threads: usize) -> Result<KnnResult, String> {
    let n = space.rows;
    if k == 0 {
        return Err("k must be >= 1".to_string());
    }
    if n < 2 {
        return Err("exact kNN requires at least 2 points".to_string());
    }
    let eff_k = k.min(n - 1);
    let total = n
        .checked_mul(eff_k)
        .ok_or_else(|| "kNN output size overflow".to_string())?;
    let mut indices = vec![0u32; total];
    let mut distances = vec![0.0f32; total];

    let workers = threads.clamp(1, n);
    if workers == 1 {
        let mut buf: Vec<HeapEntry> = Vec::with_capacity(eff_k);
        let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(eff_k + 1);
        for i in 0..n {
            let s = i * eff_k;
            compute_row(
                space,
                i,
                eff_k,
                &mut indices[s..s + eff_k],
                &mut distances[s..s + eff_k],
                &mut buf,
                &mut heap,
            );
        }
    } else {
        let rows_per_worker = n.div_ceil(workers);
        std::thread::scope(|scope| {
            let mut idx_rest = indices.as_mut_slice();
            let mut dist_rest = distances.as_mut_slice();
            for chunk_id in 0..workers {
                let start = chunk_id * rows_per_worker;
                if start >= n {
                    break;
                }
                let end = (start + rows_per_worker).min(n);
                let count = end - start;
                let (idx_slice, idx_tail) = idx_rest.split_at_mut(count * eff_k);
                let (dist_slice, dist_tail) = dist_rest.split_at_mut(count * eff_k);
                idx_rest = idx_tail;
                dist_rest = dist_tail;
                scope.spawn(move || {
                    let mut buf: Vec<HeapEntry> = Vec::with_capacity(eff_k);
                    let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(eff_k + 1);
                    for local in 0..count {
                        let i = start + local;
                        let s = local * eff_k;
                        compute_row(
                            space,
                            i,
                            eff_k,
                            &mut idx_slice[s..s + eff_k],
                            &mut dist_slice[s..s + eff_k],
                            &mut buf,
                            &mut heap,
                        );
                    }
                });
            }
        });
    }

    Ok(KnnResult {
        n,
        k: eff_k,
        indices,
        distances,
    })
}

fn compute_row(
    space: &MetricSpace,
    i: usize,
    k: usize,
    out_idx: &mut [u32],
    out_dist: &mut [f32],
    sorted_buf: &mut Vec<HeapEntry>,
    heap: &mut BinaryHeap<HeapEntry>,
) {
    let n = space.rows;
    if k <= 32 {
        sorted_buf.clear();
        for j in 0..n {
            if j == i {
                continue;
            }
            let d = space.distance(i, j);
            let idx = j as u32;
            if sorted_buf.len() < k {
                let pos = sorted_buf
                    .iter()
                    .position(|e| cmp_dist_idx(d, idx, e.dist, e.idx) == Ordering::Less)
                    .unwrap_or(sorted_buf.len());
                sorted_buf.insert(pos, HeapEntry { dist: d, idx });
            } else {
                let worst = sorted_buf[k - 1];
                if cmp_dist_idx(d, idx, worst.dist, worst.idx) == Ordering::Less {
                    let mut pos = k - 1;
                    while pos > 0
                        && cmp_dist_idx(d, idx, sorted_buf[pos - 1].dist, sorted_buf[pos - 1].idx)
                            == Ordering::Less
                    {
                        sorted_buf[pos] = sorted_buf[pos - 1];
                        pos -= 1;
                    }
                    sorted_buf[pos] = HeapEntry { dist: d, idx };
                }
            }
        }
        for (slot, e) in sorted_buf.iter().enumerate() {
            out_idx[slot] = e.idx;
            out_dist[slot] = e.dist;
        }
    } else {
        heap.clear();
        for j in 0..n {
            if j == i {
                continue;
            }
            let d = space.distance(i, j);
            let entry = HeapEntry { dist: d, idx: j as u32 };
            if heap.len() < k {
                heap.push(entry);
            } else if let Some(&worst) = heap.peek() {
                if entry < worst {
                    heap.pop();
                    heap.push(entry);
                }
            }
        }
        sorted_buf.clear();
        sorted_buf.extend(heap.drain());
        sorted_buf.sort_unstable();
        for (slot, e) in sorted_buf.iter().enumerate() {
            out_idx[slot] = e.idx;
            out_dist[slot] = e.dist;
        }
    }
}
