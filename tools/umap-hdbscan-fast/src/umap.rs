use crate::knn::KnnResult;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

const SMOOTH_K_TOLERANCE: f64 = 1e-5;
const MIN_K_DIST_SCALE: f64 = 1e-3;
const DEFAULT_A: f64 = 1.576_943_460_405_378;
const DEFAULT_B: f64 = 0.895_060_878_122_785_9;

#[derive(Clone, Debug)]
pub struct FuzzyGraph {
    pub n: usize,
    pub edges: Vec<(u32, u32, f32)>,
}

#[derive(Clone, Debug)]
pub struct UmapResult {
    pub n: usize,
    pub n_edges: usize,
    pub epochs: usize,
    pub coords: Vec<[f32; 2]>,
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut z = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        self.state = z;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / (1u64 << 24) as f32)
    }

    #[inline]
    fn next_usize(&mut self, upper: usize) -> usize {
        ((self.next_u64() as u128 * upper as u128) >> 64) as usize
    }
}

pub fn smooth_knn_dist(knn: &KnnResult, k: usize, bandwidth: f64) -> (Vec<f32>, Vec<f32>) {
    let n = knn.n;
    let eff_k = k.min(knn.k);
    let target = (eff_k as f64).log2() * bandwidth;
    let mut sigmas = vec![0.0f32; n];
    let mut rhos = vec![0.0f32; n];

    let mut global_mean = 0.0f64;
    let mut global_cnt = 0usize;
    for &d in &knn.distances {
        global_mean += d as f64;
        global_cnt += 1;
    }
    let mean_dist = if global_cnt > 0 {
        global_mean / global_cnt as f64
    } else {
        0.0
    };

    for i in 0..n {
        let dists = &knn.row_distances(i)[..eff_k];
        let mut lo = 0.0f64;
        let mut hi = f64::INFINITY;
        let mut mid = 1.0f64;

        let rho = dists
            .iter()
            .copied()
            .map(f64::from)
            .find(|&d| d > 0.0)
            .unwrap_or(0.0);

        for _ in 0..64 {
            let mut psum = 0.0f64;
            for &d_f32 in dists {
                let d = d_f32 as f64 - rho;
                if d > 0.0 {
                    psum += (-d / mid).exp();
                } else {
                    psum += 1.0;
                }
            }
            if (psum - target).abs() < SMOOTH_K_TOLERANCE {
                break;
            }
            if psum > target {
                hi = mid;
                mid = (lo + hi) * 0.5;
            } else {
                lo = mid;
                if hi.is_infinite() {
                    mid *= 2.0;
                } else {
                    mid = (lo + hi) * 0.5;
                }
            }
        }

        let row_mean = if dists.is_empty() {
            0.0
        } else {
            dists.iter().map(|&d| d as f64).sum::<f64>() / dists.len() as f64
        };
        let min_sigma = if rho > 0.0 {
            MIN_K_DIST_SCALE * row_mean
        } else {
            MIN_K_DIST_SCALE * mean_dist
        };
        let final_sigma = if mid < min_sigma { min_sigma } else { mid };
        rhos[i] = rho as f32;
        sigmas[i] = if final_sigma > 0.0 {
            final_sigma as f32
        } else {
            1.0
        };
    }

    (sigmas, rhos)
}

pub fn build_fuzzy_graph(knn: &KnnResult) -> FuzzyGraph {
    let n = knn.n;
    let k = knn.k;
    let (sigma, rho) = smooth_knn_dist(knn, k, 1.0);

    let mut directed: Vec<(u32, u32, f32)> = Vec::with_capacity(n * k);
    for i in 0..n {
        let idxs = knn.row_indices(i);
        let dists = knn.row_distances(i);
        let r = rho[i] as f64;
        let s = sigma[i] as f64;
        for slot in 0..k {
            let j = idxs[slot];
            let d = dists[slot] as f64;
            let w = if d - r <= 0.0 || s <= 0.0 {
                1.0f32
            } else {
                (-(d - r) / s).exp() as f32
            };
            if w > 0.0 {
                let (u, v) = if (i as u32) < j {
                    (i as u32, j)
                } else {
                    (j, i as u32)
                };
                if u != v {
                    directed.push((u, v, w));
                }
            }
        }
    }

    directed.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut edges: Vec<(u32, u32, f32)> = Vec::with_capacity(directed.len());
    let mut idx = 0usize;
    while idx < directed.len() {
        let (u, v, w0) = directed[idx];
        if idx + 1 < directed.len() && directed[idx + 1].0 == u && directed[idx + 1].1 == v {
            let w1 = directed[idx + 1].2;
            let w_sym = w0 + w1 - w0 * w1;
            if w_sym > 0.0 {
                edges.push((u, v, w_sym));
            }
            idx += 2;
        } else {
            if w0 > 0.0 {
                edges.push((u, v, w0));
            }
            idx += 1;
        }
    }

    FuzzyGraph { n, edges }
}

fn spectral_or_random_init(graph: &FuzzyGraph, seed: u64) -> Vec<[f32; 2]> {
    let n = graph.n;
    let mut rng = SplitMix64::new(seed ^ 0x517c_c1b7_2722_0a95);
    let mut coords = vec![[0.0f32; 2]; n];
    for c in &mut coords {
        c[0] = (rng.next_f32() * 2.0 - 1.0) * 10.0;
        c[1] = (rng.next_f32() * 2.0 - 1.0) * 10.0;
    }

    if n < 4 || graph.edges.is_empty() {
        return coords;
    }

    let mut deg = vec![0.0f64; n];
    for &(u, v, w) in &graph.edges {
        let wf = w as f64;
        deg[u as usize] += wf;
        deg[v as usize] += wf;
    }
    let inv_sqrt_deg: Vec<f64> = deg
        .iter()
        .map(|&d| if d > 0.0 { 1.0 / d.sqrt() } else { 0.0 })
        .collect();

    let mut x = vec![0.0f64; n];
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        x[i] = rng.next_f32() as f64 - 0.5;
        y[i] = rng.next_f32() as f64 - 0.5;
    }

    let mut next_x = vec![0.0f64; n];
    let mut next_y = vec![0.0f64; n];
    let d_sqrt: Vec<f64> = deg.iter().map(|&d| d.sqrt()).collect();

    for _ in 0..40 {
        for i in 0..n {
            next_x[i] = 0.0;
            next_y[i] = 0.0;
        }
        for &(u, v, w) in &graph.edges {
            let ui = u as usize;
            let vi = v as usize;
            let s = (w as f64) * inv_sqrt_deg[ui] * inv_sqrt_deg[vi];
            next_x[ui] += s * x[vi];
            next_x[vi] += s * x[ui];
            next_y[ui] += s * y[vi];
            next_y[vi] += s * y[ui];
        }

        // Deflate trivial eigenvector proportional to sqrt(deg).
        let mut norm_d = 0.0f64;
        let mut dot_xd = 0.0f64;
        let mut dot_yd = 0.0f64;
        for i in 0..n {
            norm_d += d_sqrt[i] * d_sqrt[i];
            dot_xd += next_x[i] * d_sqrt[i];
            dot_yd += next_y[i] * d_sqrt[i];
        }
        if norm_d > 0.0 {
            let cx = dot_xd / norm_d;
            let cy = dot_yd / norm_d;
            for i in 0..n {
                next_x[i] -= cx * d_sqrt[i];
                next_y[i] -= cy * d_sqrt[i];
            }
        }

        let nx = normalize(&mut next_x);
        if nx < 1e-12 {
            return coords;
        }

        // Orthogonalize y against x.
        let mut dot_xy = 0.0f64;
        for i in 0..n {
            dot_xy += next_x[i] * next_y[i];
        }
        for i in 0..n {
            next_y[i] -= dot_xy * next_x[i];
        }
        let ny = normalize(&mut next_y);
        if ny < 1e-12 {
            return coords;
        }

        x.copy_from_slice(&next_x);
        y.copy_from_slice(&next_y);
    }

    let mut max_abs = 0.0f64;
    for i in 0..n {
        max_abs = max_abs.max(x[i].abs()).max(y[i].abs());
    }
    if max_abs > 1e-12 {
        let scale = 10.0 / max_abs;
        for i in 0..n {
            coords[i] = [(x[i] * scale) as f32, (y[i] * scale) as f32];
        }
    }
    coords
}

fn normalize(v: &mut [f64]) -> f64 {
    let mut sum = 0.0f64;
    for &x in v.iter() {
        sum += x * x;
    }
    let norm = sum.sqrt();
    if norm > 0.0 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
    norm
}

#[inline]
fn clip_grad(v: f32) -> f32 {
    v.clamp(-4.0, 4.0)
}

/// L1-resident lookup table for exact-exponent `x.powf(b)` over all normal
/// IEEE-754 `f32` values (`x = m * 2^e => 2^(b*e) * m^b`).
/// 5 KB total (1 KB exponent table + 4 KB 10-bit mantissa table), zero
/// branches, zero divisions, max relative error < 5e-4 on normal positive inputs.
struct PowLut {
    exp_tbl: [f32; 256],
    man_tbl: [f32; 1024],
}

impl PowLut {
    fn new(b: f32) -> Self {
        let bf = b as f64;
        let mut exp_tbl = [0.0f32; 256];
        for (e, slot) in exp_tbl.iter_mut().enumerate() {
            *slot = if e == 0 {
                0.0
            } else {
                2.0f64.powf((e as i32 - 127) as f64 * bf) as f32
            };
        }
        let mut man_tbl = [0.0f32; 1024];
        for (i, slot) in man_tbl.iter_mut().enumerate() {
            let m = 1.0 + (i as f64 + 0.5) / 1024.0;
            *slot = m.powf(bf) as f32;
        }
        Self { exp_tbl, man_tbl }
    }

    #[inline(always)]
    fn pow(&self, x: f32) -> f32 {
        let bits = x.to_bits();
        let e = ((bits >> 23) as usize) & 0xff;
        let m = ((bits >> 13) as usize) & 0x3ff;
        self.exp_tbl[e] * self.man_tbl[m]
    }
}

#[inline]
fn load_f32(a: &AtomicU32) -> f32 {
    f32::from_bits(a.load(Ordering::Relaxed))
}

#[inline]
fn store_f32(a: &AtomicU32, v: f32) {
    a.store(v.to_bits(), Ordering::Relaxed);
}

struct EpochBarrier {
    n_workers: usize,
    arrived: AtomicUsize,
    generation: AtomicUsize,
}

impl EpochBarrier {
    fn new(n_workers: usize) -> Self {
        Self {
            n_workers,
            arrived: AtomicUsize::new(0),
            generation: AtomicUsize::new(0),
        }
    }

    #[inline]
    fn wait(&self) {
        let gen = self.generation.load(Ordering::Acquire);
        if self.arrived.fetch_add(1, Ordering::AcqRel) + 1 == self.n_workers {
            self.arrived.store(0, Ordering::Relaxed);
            self.generation.fetch_add(1, Ordering::Release);
            return;
        }
        let mut spins = 0u32;
        while self.generation.load(Ordering::Acquire) == gen {
            if spins < 256 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
    }
}

pub fn run_umap(
    knn: &KnnResult,
    seed: u64,
    epochs_opt: Option<usize>,
    threads: usize,
) -> UmapResult {
    let graph = build_fuzzy_graph(knn);
    let n = graph.n;
    let epochs = epochs_opt.unwrap_or(if n <= 10_000 { 500 } else { 200 });
    let mut coords = spectral_or_random_init(&graph, seed);

    let max_weight = graph
        .edges
        .iter()
        .map(|e| e.2)
        .fold(0.0f32, f32::max);
    if max_weight <= 0.0 || graph.edges.is_empty() || epochs == 0 {
        let n_edges = graph.edges.len();
        return UmapResult {
            n,
            n_edges,
            epochs,
            coords,
        };
    }

    let neg_sample_rate = 5.0f32;
    let n_edges = graph.edges.len();
    let mut epochs_per_sample = vec![0.0f32; n_edges];
    let mut epoch_of_next_sample = vec![0.0f32; n_edges];
    let mut epochs_per_neg_sample = vec![0.0f32; n_edges];
    let mut epoch_of_next_neg_sample = vec![0.0f32; n_edges];

    for (idx, &(_, _, w)) in graph.edges.iter().enumerate() {
        let n_samples = (w / max_weight) * epochs as f32;
        if n_samples > 0.0 {
            let eps = epochs as f32 / n_samples;
            epochs_per_sample[idx] = eps;
            epoch_of_next_sample[idx] = eps;
            let neg_eps = eps / neg_sample_rate;
            epochs_per_neg_sample[idx] = neg_eps;
            epoch_of_next_neg_sample[idx] = neg_eps;
        } else {
            epochs_per_sample[idx] = f32::INFINITY;
            epoch_of_next_sample[idx] = f32::INFINITY;
            epochs_per_neg_sample[idx] = f32::INFINITY;
            epoch_of_next_neg_sample[idx] = f32::INFINITY;
        }
    }

    let a = DEFAULT_A as f32;
    let b = DEFAULT_B as f32;
    let pow_lut = PowLut::new(b);
    let neg_2ab = -2.0 * a * b;
    let two_b = 2.0 * b;
    let inv_epochs = 1.0 / epochs as f32;
    let n_workers = if threads <= 1 || n_edges < 4096 {
        1
    } else {
        threads.min(n_edges.div_ceil(1024)).max(1)
    };

    if n_workers == 1 {
        let mut rng = SplitMix64::new(seed);
        for epoch in 0..epochs {
            let alpha = 1.0 - (epoch as f32 * inv_epochs);
            let ef = epoch as f32;
            for (edge_idx, &(u, v, _)) in graph.edges.iter().enumerate() {
                if epoch_of_next_sample[edge_idx] > ef {
                    continue;
                }
                let ui = u as usize;
                let vi = v as usize;

                let dx = coords[ui][0] - coords[vi][0];
                let dy = coords[ui][1] - coords[vi][1];
                let dist_sq = dx * dx + dy * dy;
                if dist_sq > 0.0 {
                    let db = pow_lut.pow(dist_sq);
                    let grad_coeff = (neg_2ab * (db / dist_sq)) / (a * db + 1.0);
                    let gx = clip_grad(grad_coeff * dx) * alpha;
                    let gy = clip_grad(grad_coeff * dy) * alpha;
                    coords[ui][0] += gx;
                    coords[ui][1] += gy;
                    coords[vi][0] -= gx;
                    coords[vi][1] -= gy;
                }
                epoch_of_next_sample[edge_idx] += epochs_per_sample[edge_idx];

                let n_neg = ((ef - epoch_of_next_neg_sample[edge_idx])
                    / epochs_per_neg_sample[edge_idx]) as isize;
                if n_neg > 0 {
                    for _ in 0..n_neg {
                        let ki = rng.next_usize(n);
                        if ki == ui {
                            continue;
                        }
                        let dx = coords[ui][0] - coords[ki][0];
                        let dy = coords[ui][1] - coords[ki][1];
                        let dist_sq = dx * dx + dy * dy;
                        let grad_coeff = if dist_sq > 0.0 {
                            two_b / ((0.001 + dist_sq) * (a * pow_lut.pow(dist_sq) + 1.0))
                        } else {
                            0.0
                        };
                        let gx = if grad_coeff > 0.0 {
                            clip_grad(grad_coeff * dx) * alpha
                        } else {
                            4.0 * alpha
                        };
                        let gy = if grad_coeff > 0.0 {
                            clip_grad(grad_coeff * dy) * alpha
                        } else {
                            4.0 * alpha
                        };
                        coords[ui][0] += gx;
                        coords[ui][1] += gy;
                    }
                    epoch_of_next_neg_sample[edge_idx] +=
                        n_neg as f32 * epochs_per_neg_sample[edge_idx];
                }
            }
        }
    } else {
        // Store 2D coordinates as relaxed AtomicU32 bits for sound Hogwild SGD.
        let atomic_coords: Vec<AtomicU32> = coords
            .iter()
            .flat_map(|c| [AtomicU32::new(c[0].to_bits()), AtomicU32::new(c[1].to_bits())])
            .collect();
        let barrier = EpochBarrier::new(n_workers);
        let chunk_size = n_edges.div_ceil(n_workers);

        let edges_ref = &graph.edges;
        let eps_ref = &epochs_per_sample;
        let neg_eps_ref = &epochs_per_neg_sample;
        let acoords_ref = &atomic_coords;
        let barrier_ref = &barrier;
        let lut_ref = &pow_lut;

        std::thread::scope(|s| {
            let mut next_s_chunks: Vec<&mut [f32]> = Vec::with_capacity(n_workers);
            let mut next_n_chunks: Vec<&mut [f32]> = Vec::with_capacity(n_workers);
            let mut rem_s = epoch_of_next_sample.as_mut_slice();
            let mut rem_n = epoch_of_next_neg_sample.as_mut_slice();
            for _ in 0..n_workers {
                let take = chunk_size.min(rem_s.len());
                let (ls, rs) = rem_s.split_at_mut(take);
                let (ln, rn) = rem_n.split_at_mut(take);
                next_s_chunks.push(ls);
                next_n_chunks.push(ln);
                rem_s = rs;
                rem_n = rn;
            }

            for (tid, (next_s, next_n)) in next_s_chunks
                .into_iter()
                .zip(next_n_chunks.into_iter())
                .enumerate()
            {
                let start = tid * chunk_size;
                let end = (start + next_s.len()).min(n_edges);
                let edge_slice = &edges_ref[start..end];
                let eps_slice = &eps_ref[start..end];
                let neg_eps_slice = &neg_eps_ref[start..end];
                let worker_seed = seed ^ ((tid as u64).wrapping_add(1)).wrapping_mul(0x9e37_79b9_7f4a_7c15);

                s.spawn(move || {
                    let mut rng = SplitMix64::new(worker_seed);
                    for epoch in 0..epochs {
                        let alpha = 1.0 - (epoch as f32 * inv_epochs);
                        let ef = epoch as f32;
                        for local_idx in 0..edge_slice.len() {
                            if next_s[local_idx] > ef {
                                continue;
                            }
                            let (u, v, _) = edge_slice[local_idx];
                            let ui = u as usize * 2;
                            let vi = v as usize * 2;

                            let ux = load_f32(&acoords_ref[ui]);
                            let uy = load_f32(&acoords_ref[ui + 1]);
                            let vx = load_f32(&acoords_ref[vi]);
                            let vy = load_f32(&acoords_ref[vi + 1]);
                            let dx = ux - vx;
                            let dy = uy - vy;
                            let dist_sq = dx * dx + dy * dy;
                            let mut cur_ux = ux;
                            let mut cur_uy = uy;
                            if dist_sq > 0.0 {
                                let db = lut_ref.pow(dist_sq);
                                let grad_coeff = (neg_2ab * (db / dist_sq)) / (a * db + 1.0);
                                let gx = clip_grad(grad_coeff * dx) * alpha;
                                let gy = clip_grad(grad_coeff * dy) * alpha;
                                cur_ux += gx;
                                cur_uy += gy;
                                store_f32(&acoords_ref[vi], vx - gx);
                                store_f32(&acoords_ref[vi + 1], vy - gy);
                            }
                            next_s[local_idx] += eps_slice[local_idx];

                            let n_neg = ((ef - next_n[local_idx]) / neg_eps_slice[local_idx]) as isize;
                            if n_neg > 0 {
                                for _ in 0..n_neg {
                                    let ki = rng.next_usize(n) * 2;
                                    if ki == ui {
                                        continue;
                                    }
                                    let kx = load_f32(&acoords_ref[ki]);
                                    let ky = load_f32(&acoords_ref[ki + 1]);
                                    let dx = cur_ux - kx;
                                    let dy = cur_uy - ky;
                                    let dist_sq = dx * dx + dy * dy;
                                    let grad_coeff = if dist_sq > 0.0 {
                                        two_b
                                            / ((0.001 + dist_sq)
                                                * (a * lut_ref.pow(dist_sq) + 1.0))
                                    } else {
                                        0.0
                                    };
                                    let gx = if grad_coeff > 0.0 {
                                        clip_grad(grad_coeff * dx) * alpha
                                    } else {
                                        4.0 * alpha
                                    };
                                    let gy = if grad_coeff > 0.0 {
                                        clip_grad(grad_coeff * dy) * alpha
                                    } else {
                                        4.0 * alpha
                                    };
                                    cur_ux += gx;
                                    cur_uy += gy;
                                }
                                next_n[local_idx] += n_neg as f32 * neg_eps_slice[local_idx];
                            }
                            store_f32(&acoords_ref[ui], cur_ux);
                            store_f32(&acoords_ref[ui + 1], cur_uy);
                        }
                        barrier_ref.wait();
                    }
                });
            }
        });

        for i in 0..n {
            coords[i] = [
                load_f32(&atomic_coords[i * 2]),
                load_f32(&atomic_coords[i * 2 + 1]),
            ];
        }
    }

    UmapResult {
        n,
        n_edges,
        epochs,
        coords,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pow_lut_accuracy() {
        let b = DEFAULT_B as f32;
        let lut = PowLut::new(b);
        let mut max_rel = 0.0f32;
        let mut x = 1e-6f32;
        while x <= 1e4f32 {
            let exact = x.powf(b);
            let approx = lut.pow(x);
            let rel = ((approx - exact) / exact).abs();
            if rel > max_rel {
                max_rel = rel;
            }
            x *= 1.03;
        }
        assert!(max_rel < 1e-3, "max_rel={max_rel}");
    }
}
