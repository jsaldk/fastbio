use crate::graph::{GraspGraph, IncomingCsrGraph};
use crate::weights::{GraspWeights, HIDDEN_DIM, INPUT_DIM, NUM_LAYERS};
use std::sync::OnceLock;

pub const GRASP_CPU_AVX2: u32 = 1 << 0;
pub const GRASP_CPU_AVX512F: u32 = 1 << 1;

static SIMD_CACHE: OnceLock<SimdLevel> = OnceLock::new();

extern "C" {
    fn grasp_cpu_detect_caps() -> u32;

    fn grasp_linear_bt_base(
        a: *const f32,
        b_t: *const f32,
        bias: *const f32,
        c: *mut f32,
        i_start: i32,
        i_end: i32,
        n: i32,
        k: i32,
        apply_elu: i32,
    );
    fn grasp_linear_bt_avx2(
        a: *const f32,
        b_t: *const f32,
        bias: *const f32,
        c: *mut f32,
        i_start: i32,
        i_end: i32,
        n: i32,
        k: i32,
        apply_elu: i32,
    );
    fn grasp_linear_bt_avx512f(
        a: *const f32,
        b_t: *const f32,
        bias: *const f32,
        c: *mut f32,
        i_start: i32,
        i_end: i32,
        n: i32,
        k: i32,
        apply_elu: i32,
    );

    fn grasp_instance_norm_base(
        in_ptr: *const f32,
        residual: *const f32,
        weight: *const f32,
        bias: *const f32,
        out: *mut f32,
        m: i32,
        c: i32,
        apply_elu: i32,
    );
    fn grasp_instance_norm_avx2(
        in_ptr: *const f32,
        residual: *const f32,
        weight: *const f32,
        bias: *const f32,
        out: *mut f32,
        m: i32,
        c: i32,
        apply_elu: i32,
    );
    fn grasp_instance_norm_avx512f(
        in_ptr: *const f32,
        residual: *const f32,
        weight: *const f32,
        bias: *const f32,
        out: *mut f32,
        m: i32,
        c: i32,
        apply_elu: i32,
    );

    fn grasp_gatv2_layer_range_base(
        i_start: i32,
        i_end: i32,
        row_ptr: *const u32,
        src: *const u32,
        edge_attr: *const f32,
        x_l: *const f32,
        x_r: *const f32,
        lin_edge_w_t: *const f32,
        att: *const f32,
        aggr_w: *const f32,
        aggr_b: *const f32,
        out: *mut f32,
    );
    fn grasp_gatv2_layer_range_avx2(
        i_start: i32,
        i_end: i32,
        row_ptr: *const u32,
        src: *const u32,
        edge_attr: *const f32,
        x_l: *const f32,
        x_r: *const f32,
        lin_edge_w_t: *const f32,
        att: *const f32,
        aggr_w: *const f32,
        aggr_b: *const f32,
        out: *mut f32,
    );
    fn grasp_gatv2_layer_range_avx512f(
        i_start: i32,
        i_end: i32,
        row_ptr: *const u32,
        src: *const u32,
        edge_attr: *const f32,
        x_l: *const f32,
        x_r: *const f32,
        lin_edge_w_t: *const f32,
        att: *const f32,
        aggr_w: *const f32,
        aggr_b: *const f32,
        out: *mut f32,
    );
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdLevel {
    Base,
    Avx2,
    Avx512f,
}

impl SimdLevel {
    pub fn detect() -> Self {
        *SIMD_CACHE.get_or_init(|| {
            let caps = unsafe { grasp_cpu_detect_caps() };
            if (caps & GRASP_CPU_AVX512F) != 0 {
                SimdLevel::Avx512f
            } else if (caps & GRASP_CPU_AVX2) != 0 {
                SimdLevel::Avx2
            } else {
                SimdLevel::Base
            }
        })
    }

    pub fn name(&self) -> &'static str {
        match self {
            SimdLevel::Avx512f => "AVX-512F+FMA",
            SimdLevel::Avx2 => "AVX2+FMA",
            SimdLevel::Base => "Scalar",
        }
    }
}

/// Transpose `[rows, cols]` row-major matrix into `[cols, rows]` contiguous row-major.
fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let row = &src[r * cols..(r + 1) * cols];
        for c in 0..cols {
            dst[c * rows + r] = row[c];
        }
    }
    dst
}

pub struct CpuEngine {
    pub weights: GraspWeights,
    /// Pre-transposed [7, 64] edge weights per layer for contiguous SIMD access
    pub lin_edge_w_t: Vec<Vec<f32>>,
    /// Pre-transposed linear weights [in_dim, out_dim] for zero-hsum blocked SIMD GEMM
    enc0_w_t: Vec<f32>,
    enc3_w_t: Vec<f32>,
    lin_l_w_t: Vec<Vec<f32>>,
    lin_r_w_t: Vec<Vec<f32>>,
    decoder_w_t: Vec<Vec<f32>>,
    pub simd: SimdLevel,
}

impl CpuEngine {
    pub fn new(weights: GraspWeights) -> Self {
        Self::with_simd(weights, SimdLevel::detect())
    }

    pub fn with_simd(weights: GraspWeights, simd: SimdLevel) -> Self {
        let mut lin_edge_w_t = Vec::with_capacity(NUM_LAYERS);
        let mut lin_l_w_t = Vec::with_capacity(NUM_LAYERS);
        let mut lin_r_w_t = Vec::with_capacity(NUM_LAYERS);
        for l in 0..NUM_LAYERS {
            let lw = &weights.layers[l];
            lin_edge_w_t.push(transpose_2d(&lw.lin_edge_w, 64, 7));
            lin_l_w_t.push(transpose_2d(&lw.lin_l_w, HIDDEN_DIM, HIDDEN_DIM));
            lin_r_w_t.push(transpose_2d(&lw.lin_r_w, HIDDEN_DIM, HIDDEN_DIM));
        }
        let enc0_w_t = transpose_2d(&weights.enc0_w, HIDDEN_DIM, INPUT_DIM);
        let enc3_w_t = transpose_2d(&weights.enc3_w, HIDDEN_DIM, HIDDEN_DIM);
        let decoder_w_t: Vec<Vec<f32>> = weights
            .decoder
            .iter()
            .map(|d| transpose_2d(&d.weight, d.out_dim, d.in_dim))
            .collect();

        Self {
            weights,
            lin_edge_w_t,
            enc0_w_t,
            enc3_w_t,
            lin_l_w_t,
            lin_r_w_t,
            decoder_w_t,
            simd,
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn linear_bt_range(
        &self,
        a: &[f32],
        b_t: &[f32],
        bias: Option<&[f32]>,
        c: &mut [f32],
        i_start: usize,
        i_end: usize,
        n: usize,
        k: usize,
        mode: i32,
    ) {
        let bp = bias.map_or(std::ptr::null(), |s| s.as_ptr());
        unsafe {
            match self.simd {
                SimdLevel::Avx512f => grasp_linear_bt_avx512f(
                    a.as_ptr(),
                    b_t.as_ptr(),
                    bp,
                    c.as_mut_ptr(),
                    i_start as i32,
                    i_end as i32,
                    n as i32,
                    k as i32,
                    mode,
                ),
                SimdLevel::Avx2 => grasp_linear_bt_avx2(
                    a.as_ptr(),
                    b_t.as_ptr(),
                    bp,
                    c.as_mut_ptr(),
                    i_start as i32,
                    i_end as i32,
                    n as i32,
                    k as i32,
                    mode,
                ),
                SimdLevel::Base => grasp_linear_bt_base(
                    a.as_ptr(),
                    b_t.as_ptr(),
                    bp,
                    c.as_mut_ptr(),
                    i_start as i32,
                    i_end as i32,
                    n as i32,
                    k as i32,
                    mode,
                ),
            }
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn linear_bt(
        &self,
        a: &[f32],
        b_t: &[f32],
        bias: Option<&[f32]>,
        c: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        mode: i32,
        threads: usize,
    ) {
        let nt = threads.max(1);
        if nt <= 1 || m < 512 {
            self.linear_bt_range(a, b_t, bias, c, 0, m, n, k, mode);
            return;
        }
        // Align row chunk to 4 so every thread runs the exact same 4-row SIMD microkernel
        let chunk = ((m.div_ceil(nt) + 3) & !3).max(4);
        std::thread::scope(|s| {
            let mut offset = 0usize;
            for out_slice in c.chunks_mut(chunk * n) {
                let rows = out_slice.len() / n;
                let a_slice = &a[offset * k..(offset + rows) * k];
                s.spawn(move || {
                    self.linear_bt_range(a_slice, b_t, bias, out_slice, 0, rows, n, k, mode);
                });
                offset += rows;
            }
        });
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn instance_norm(
        &self,
        in_buf: &[f32],
        residual: Option<&[f32]>,
        w: &[f32],
        b: &[f32],
        out: &mut [f32],
        m: usize,
        c: usize,
        apply_elu: bool,
    ) {
        let rp = residual.map_or(std::ptr::null(), |s| s.as_ptr());
        let elu_flag = if apply_elu { 1 } else { 0 };
        unsafe {
            match self.simd {
                SimdLevel::Avx512f => grasp_instance_norm_avx512f(
                    in_buf.as_ptr(),
                    rp,
                    w.as_ptr(),
                    b.as_ptr(),
                    out.as_mut_ptr(),
                    m as i32,
                    c as i32,
                    elu_flag,
                ),
                SimdLevel::Avx2 => grasp_instance_norm_avx2(
                    in_buf.as_ptr(),
                    rp,
                    w.as_ptr(),
                    b.as_ptr(),
                    out.as_mut_ptr(),
                    m as i32,
                    c as i32,
                    elu_flag,
                ),
                SimdLevel::Base => grasp_instance_norm_base(
                    in_buf.as_ptr(),
                    rp,
                    w.as_ptr(),
                    b.as_ptr(),
                    out.as_mut_ptr(),
                    m as i32,
                    c as i32,
                    elu_flag,
                ),
            }
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn gatv2_layer(
        &self,
        n: usize,
        csr: &IncomingCsrGraph,
        x_l: &[f32],
        x_r: &[f32],
        layer_idx: usize,
        out: &mut [f32],
        threads: usize,
    ) {
        let lw = &self.weights.layers[layer_idx];
        let wt = &self.lin_edge_w_t[layer_idx];
        let nt = threads.max(1);
        let run_range = |i_start: usize, i_end: usize, out_base: *mut f32| unsafe {
            match self.simd {
                SimdLevel::Avx512f => grasp_gatv2_layer_range_avx512f(
                    i_start as i32,
                    i_end as i32,
                    csr.row_ptr.as_ptr(),
                    csr.src.as_ptr(),
                    csr.edge_attr.as_ptr(),
                    x_l.as_ptr(),
                    x_r.as_ptr(),
                    wt.as_ptr(),
                    lw.att.as_ptr(),
                    lw.aggr_w.as_ptr(),
                    lw.aggr_b.as_ptr(),
                    out_base,
                ),
                SimdLevel::Avx2 => grasp_gatv2_layer_range_avx2(
                    i_start as i32,
                    i_end as i32,
                    csr.row_ptr.as_ptr(),
                    csr.src.as_ptr(),
                    csr.edge_attr.as_ptr(),
                    x_l.as_ptr(),
                    x_r.as_ptr(),
                    wt.as_ptr(),
                    lw.att.as_ptr(),
                    lw.aggr_w.as_ptr(),
                    lw.aggr_b.as_ptr(),
                    out_base,
                ),
                SimdLevel::Base => grasp_gatv2_layer_range_base(
                    i_start as i32,
                    i_end as i32,
                    csr.row_ptr.as_ptr(),
                    csr.src.as_ptr(),
                    csr.edge_attr.as_ptr(),
                    x_l.as_ptr(),
                    x_r.as_ptr(),
                    wt.as_ptr(),
                    lw.att.as_ptr(),
                    lw.aggr_w.as_ptr(),
                    lw.aggr_b.as_ptr(),
                    out_base,
                ),
            }
        };

        if nt <= 1 || n < 512 {
            run_range(0, n, out.as_mut_ptr());
            return;
        }
        let chunk = n.div_ceil(nt);
        std::thread::scope(|s| {
            let mut i_start = 0usize;
            for out_slice in out.chunks_mut(chunk * HIDDEN_DIM) {
                let rows = out_slice.len() / HIDDEN_DIM;
                let i_end = i_start + rows;
                let out_ptr = unsafe { out_slice.as_mut_ptr().sub(i_start * HIDDEN_DIM) };
                let out_addr = out_ptr as usize;
                s.spawn(move || {
                    run_range(i_start, i_end, out_addr as *mut f32);
                });
                i_start = i_end;
            }
        });
    }

    /// Run exact GrASP GATv2 forward pass on CPU with configurable intra-graph threading.
    /// Returns `(logits [N*2], probs_pos [N])`.
    pub fn infer_csr_mt(
        &self,
        x_in: &[f32],
        csr: &IncomingCsrGraph,
        threads: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let n = csr.n_nodes;
        if n == 0 {
            return (Vec::new(), Vec::new());
        }
        let w = &self.weights;

        // 1. pre_norm
        let mut x0 = vec![0.0f32; n * INPUT_DIM];
        self.instance_norm(x_in, None, &w.pre_norm_w, &w.pre_norm_b, &mut x0, n, INPUT_DIM, false);

        // 2. encoder
        let mut buf_a = vec![0.0f32; n * HIDDEN_DIM];
        let mut cur_x = vec![0.0f32; n * HIDDEN_DIM];

        self.linear_bt(&x0, &self.enc0_w_t, None, &mut buf_a, n, HIDDEN_DIM, INPUT_DIM, 0, threads);
        drop(x0);
        self.instance_norm(&buf_a, None, &w.enc1_w, &w.enc1_b, &mut cur_x, n, HIDDEN_DIM, true);

        self.linear_bt(&cur_x, &self.enc3_w_t, None, &mut buf_a, n, HIDDEN_DIM, HIDDEN_DIM, 0, threads);
        self.instance_norm(&buf_a, None, &w.enc4_w, &w.enc4_b, &mut cur_x, n, HIDDEN_DIM, true);

        // Zero-JK streaming decoder[0] accumulation:
        // d0 = ELU(b0 + sum_{l=0..12} h_l @ W_{0,l}) eliminates the [N, 832] buffer & 13 scattered copies.
        let mut dec_even = vec![0.0f32; n * 256];
        let dec0_wt = &self.decoder_w_t[0];
        let blk = 64 * 256;
        self.linear_bt(
            &cur_x,
            &dec0_wt[0..blk],
            Some(&w.decoder[0].bias),
            &mut dec_even,
            n,
            256,
            64,
            0,
            threads,
        );

        // 3. 12 GATv2 blocks
        let mut x_l = vec![0.0f32; n * HIDDEN_DIM];
        let mut x_r = vec![0.0f32; n * HIDDEN_DIM];
        let mut next_x = vec![0.0f32; n * HIDDEN_DIM];

        for l in 0..NUM_LAYERS {
            let lw = &w.layers[l];
            self.linear_bt(&cur_x, &self.lin_l_w_t[l], None, &mut x_l, n, HIDDEN_DIM, HIDDEN_DIM, 0, threads);
            self.linear_bt(&cur_x, &self.lin_r_w_t[l], None, &mut x_r, n, HIDDEN_DIM, HIDDEN_DIM, 0, threads);

            self.gatv2_layer(n, csr, &x_l, &x_r, l, &mut buf_a, threads);
            self.instance_norm(&buf_a, Some(&cur_x), &lw.norm_w, &lw.norm_b, &mut next_x, n, HIDDEN_DIM, true);
            std::mem::swap(&mut cur_x, &mut next_x);

            let mode = if l + 1 == NUM_LAYERS { 3 } else { 2 };
            let w_off = (l + 1) * blk;
            self.linear_bt(&cur_x, &dec0_wt[w_off..w_off + blk], None, &mut dec_even, n, 256, 64, mode, threads);
        }
        drop(x_l);
        drop(x_r);
        drop(next_x);
        drop(cur_x);
        drop(buf_a);

        // 4. Remaining 5 MLP decoder layers with ping-pong buffer reuse
        let mut dec_odd = vec![0.0f32; n * 128];
        self.linear_bt(&dec_even, &self.decoder_w_t[1], Some(&w.decoder[1].bias), &mut dec_odd, n, 128, 256, 1, threads);
        self.linear_bt(&dec_odd, &self.decoder_w_t[2], Some(&w.decoder[2].bias), &mut dec_even[..n * 64], n, 64, 128, 1, threads);
        self.linear_bt(&dec_even[..n * 64], &self.decoder_w_t[3], Some(&w.decoder[3].bias), &mut dec_odd[..n * 32], n, 32, 64, 1, threads);
        self.linear_bt(&dec_odd[..n * 32], &self.decoder_w_t[4], Some(&w.decoder[4].bias), &mut dec_even[..n * 16], n, 16, 32, 1, threads);
        let mut logits = vec![0.0f32; n * 2];
        self.linear_bt(&dec_even[..n * 16], &self.decoder_w_t[5], Some(&w.decoder[5].bias), &mut logits, n, 2, 16, 0, threads);

        // 5. Softmax
        let mut probs = vec![0.0f32; n];
        for i in 0..n {
            let l0 = logits[i * 2];
            let l1 = logits[i * 2 + 1];
            let m = l0.max(l1);
            let e0 = (l0 - m).exp();
            let e1 = (l1 - m).exp();
            probs[i] = e1 / (e0 + e1);
        }

        (logits, probs)
    }

    /// Run exact GrASP GATv2 forward pass on CPU (single-threaded).
    pub fn infer_csr(&self, x_in: &[f32], csr: &IncomingCsrGraph) -> (Vec<f32>, Vec<f32>) {
        self.infer_csr_mt(x_in, csr, 1)
    }

    pub fn infer_graph(&self, g: &GraspGraph) -> (Vec<f32>, Vec<f32>) {
        let csr = g.to_incoming_csr();
        self.infer_csr_mt(&g.x, &csr, 1)
    }

    pub fn infer_graph_mt(&self, g: &GraspGraph, threads: usize) -> (Vec<f32>, Vec<f32>) {
        let csr = g.to_incoming_csr();
        self.infer_csr_mt(&g.x, &csr, threads)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::{GatLayerWeights, LinearLayer};

    fn make_synthetic_weights() -> GraspWeights {
        let fill = |n: usize, seed: f32| -> Vec<f32> {
            (0..n).map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.002 + seed).collect()
        };
        let fill_arr = |n: usize, seed: f32| fill(n, seed);
        let mut layers = Vec::with_capacity(NUM_LAYERS);
        for l in 0..NUM_LAYERS {
            let s = (l as f32) * 0.0005;
            layers.push(GatLayerWeights {
                att: fill_arr(HIDDEN_DIM, s).try_into().unwrap(),
                aggr_w: fill(16 * 32, s),
                aggr_b: fill_arr(16, s).try_into().unwrap(),
                lin_l_w: fill(HIDDEN_DIM * HIDDEN_DIM, s),
                lin_r_w: fill(HIDDEN_DIM * HIDDEN_DIM, -s),
                lin_edge_w: fill(HIDDEN_DIM * 7, s),
                norm_w: [1.0; HIDDEN_DIM],
                norm_b: [0.0; HIDDEN_DIM],
            });
        }
        let decoder = vec![
            LinearLayer { out_dim: 256, in_dim: 832, weight: fill(256 * 832, 0.001), bias: fill(256, 0.0) },
            LinearLayer { out_dim: 128, in_dim: 256, weight: fill(128 * 256, -0.001), bias: fill(128, 0.0) },
            LinearLayer { out_dim: 64, in_dim: 128, weight: fill(64 * 128, 0.001), bias: fill(64, 0.0) },
            LinearLayer { out_dim: 32, in_dim: 64, weight: fill(32 * 64, -0.001), bias: fill(32, 0.0) },
            LinearLayer { out_dim: 16, in_dim: 32, weight: fill(16 * 32, 0.001), bias: fill(16, 0.0) },
            LinearLayer { out_dim: 2, in_dim: 16, weight: fill(2 * 16, -0.001), bias: fill(2, 0.0) },
        ];
        GraspWeights {
            pre_norm_w: [1.0; INPUT_DIM],
            pre_norm_b: [0.0; INPUT_DIM],
            enc0_w: fill(HIDDEN_DIM * INPUT_DIM, 0.001),
            enc1_w: [1.0; HIDDEN_DIM],
            enc1_b: [0.0; HIDDEN_DIM],
            enc3_w: fill(HIDDEN_DIM * HIDDEN_DIM, -0.001),
            enc4_w: [1.0; HIDDEN_DIM],
            enc4_b: [0.0; HIDDEN_DIM],
            layers,
            decoder,
        }
    }

    fn make_synthetic_graph(n: usize) -> GraspGraph {
        let mut src = Vec::new();
        let mut dst = Vec::new();
        let mut edge_attr = Vec::new();
        for i in 0..n {
            for off in 1..=6 {
                let j = (i + off * 7) % n;
                if j == i {
                    continue;
                }
                src.push(j as u32);
                dst.push(i as u32);
                edge_attr.push(0.5);
                let bt = (i + off) % 6;
                for k in 0..6 {
                    edge_attr.push(if k == bt { 1.0 } else { 0.0 });
                }
            }
        }
        let n_edges = src.len();
        let x: Vec<f32> = (0..n * INPUT_DIM)
            .map(|i| (((i * 19 + 5) % 53) as f32 - 26.0) * 0.05)
            .collect();
        GraspGraph {
            n_nodes: n,
            n_edges,
            x,
            src,
            dst,
            edge_attr,
            surf_mask: vec![true; n],
            atom_index: (0..n as u32).collect(),
            coords: vec![[0.0, 0.0, 0.0]; n],
            meta: Vec::new(),
        }
    }

    #[test]
    fn test_simd_and_thread_parity() {
        let g = make_synthetic_graph(640);
        let w = make_synthetic_weights();
        let eng_base = CpuEngine::with_simd(w.clone(), SimdLevel::Base);
        let (l_base, p_base) = eng_base.infer_graph_mt(&g, 1);

        let detected = SimdLevel::detect();
        assert_eq!(detected, SimdLevel::detect());

        let eng_det = CpuEngine::with_simd(w.clone(), detected);
        let (l_1t, p_1t) = eng_det.infer_graph_mt(&g, 1);
        let (l_4t, p_4t) = eng_det.infer_graph_mt(&g, 4);

        let max_l_diff = l_base
            .iter()
            .zip(l_1t.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_p_diff = p_base
            .iter()
            .zip(p_1t.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_l_diff < 1e-4, "logit max diff too high: {max_l_diff}");
        assert!(max_p_diff < 1e-5, "prob max diff too high: {max_p_diff}");

        // Intra-graph multithreading must be bit-exact against single-thread
        assert_eq!(l_1t, l_4t, "1t vs 4t logits differ");
        assert_eq!(p_1t, p_4t, "1t vs 4t probs differ");
    }
}
