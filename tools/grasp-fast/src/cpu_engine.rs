use crate::graph::{GraspGraph, IncomingCsrGraph};
use crate::weights::{GraspWeights, HIDDEN_DIM, INPUT_DIM, NUM_LAYERS};

pub const GRASP_CPU_AVX2: u32 = 1 << 0;
pub const GRASP_CPU_AVX512F: u32 = 1 << 1;

extern "C" {
    fn grasp_cpu_detect_caps() -> u32;

    fn grasp_linear_base(
        a: *const f32,
        b: *const f32,
        bias: *const f32,
        c: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        apply_elu: i32,
    );
    fn grasp_linear_avx2(
        a: *const f32,
        b: *const f32,
        bias: *const f32,
        c: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        apply_elu: i32,
    );
    fn grasp_linear_avx512f(
        a: *const f32,
        b: *const f32,
        bias: *const f32,
        c: *mut f32,
        m: i32,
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

    fn grasp_gatv2_layer_base(
        n_nodes: i32,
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
    fn grasp_gatv2_layer_avx2(
        n_nodes: i32,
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
    fn grasp_gatv2_layer_avx512f(
        n_nodes: i32,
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

#[derive(Clone, Copy, Debug)]
pub enum SimdLevel {
    Base,
    Avx2,
    Avx512f,
}

impl SimdLevel {
    pub fn detect() -> Self {
        let caps = unsafe { grasp_cpu_detect_caps() };
        if (caps & GRASP_CPU_AVX512F) != 0 {
            SimdLevel::Avx512f
        } else if (caps & GRASP_CPU_AVX2) != 0 {
            SimdLevel::Avx2
        } else {
            SimdLevel::Base
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            SimdLevel::Avx512f => "AVX-512F+FMA",
            SimdLevel::Avx2 => "AVX2+FMA",
            SimdLevel::Base => "Scalar",
        }
    }
}

pub struct CpuEngine {
    pub weights: GraspWeights,
    /// Pre-transposed [7, 64] edge weights per layer for contiguous SIMD access
    pub lin_edge_w_t: Vec<Vec<f32>>,
    pub simd: SimdLevel,
}

impl CpuEngine {
    pub fn new(weights: GraspWeights) -> Self {
        let mut lin_edge_w_t = Vec::with_capacity(NUM_LAYERS);
        for l in 0..NUM_LAYERS {
            let mut wt = vec![0.0f32; 7 * 64];
            let src = &weights.layers[l].lin_edge_w; // [64, 7]
            for c in 0..64 {
                for d in 0..7 {
                    wt[d * 64 + c] = src[c * 7 + d];
                }
            }
            lin_edge_w_t.push(wt);
        }
        Self {
            weights,
            lin_edge_w_t,
            simd: SimdLevel::detect(),
        }
    }

    #[inline]
    fn linear(
        &self,
        a: &[f32],
        b: &[f32],
        bias: Option<&[f32]>,
        c: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        apply_elu: bool,
    ) {
        let bp = bias.map_or(std::ptr::null(), |s| s.as_ptr());
        let elu_flag = if apply_elu { 1 } else { 0 };
        unsafe {
            match self.simd {
                SimdLevel::Avx512f => grasp_linear_avx512f(
                    a.as_ptr(),
                    b.as_ptr(),
                    bp,
                    c.as_mut_ptr(),
                    m as i32,
                    n as i32,
                    k as i32,
                    elu_flag,
                ),
                SimdLevel::Avx2 => grasp_linear_avx2(
                    a.as_ptr(),
                    b.as_ptr(),
                    bp,
                    c.as_mut_ptr(),
                    m as i32,
                    n as i32,
                    k as i32,
                    elu_flag,
                ),
                SimdLevel::Base => grasp_linear_base(
                    a.as_ptr(),
                    b.as_ptr(),
                    bp,
                    c.as_mut_ptr(),
                    m as i32,
                    n as i32,
                    k as i32,
                    elu_flag,
                ),
            }
        }
    }

    #[inline]
    fn instance_norm(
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
        unsafe {
            grasp_instance_norm_base(
                in_buf.as_ptr(),
                rp,
                w.as_ptr(),
                b.as_ptr(),
                out.as_mut_ptr(),
                m as i32,
                c as i32,
                if apply_elu { 1 } else { 0 },
            );
        }
    }

    /// Run exact GrASP GATv2 forward pass on CPU.
    /// Returns `(logits [N*2], probs_pos [N])`.
    pub fn infer_csr(&self, x_in: &[f32], csr: &IncomingCsrGraph) -> (Vec<f32>, Vec<f32>) {
        let n = csr.n_nodes;
        if n == 0 {
            return (Vec::new(), Vec::new());
        }
        let w = &self.weights;

        // 1. pre_norm
        let mut x0 = vec![0.0f32; n * INPUT_DIM];
        Self::instance_norm(x_in, None, &w.pre_norm_w, &w.pre_norm_b, &mut x0, n, INPUT_DIM, false);

        // 2. encoder
        let mut buf_a = vec![0.0f32; n * HIDDEN_DIM];
        let mut cur_x = vec![0.0f32; n * HIDDEN_DIM];

        self.linear(&x0, &w.enc0_w, None, &mut buf_a, n, HIDDEN_DIM, INPUT_DIM, false);
        Self::instance_norm(&buf_a, None, &w.enc1_w, &w.enc1_b, &mut cur_x, n, HIDDEN_DIM, true);

        self.linear(&cur_x, &w.enc3_w, None, &mut buf_a, n, HIDDEN_DIM, HIDDEN_DIM, false);
        Self::instance_norm(&buf_a, None, &w.enc4_w, &w.enc4_b, &mut cur_x, n, HIDDEN_DIM, true);

        // JumpingKnowledge buffer: [N, 13 * 64 = 832]
        let mut jk = vec![0.0f32; n * 832];
        for i in 0..n {
            jk[i * 832..i * 832 + 64].copy_from_slice(&cur_x[i * 64..(i + 1) * 64]);
        }

        // 3. 12 GATv2 blocks
        let mut x_l = vec![0.0f32; n * HIDDEN_DIM];
        let mut x_r = vec![0.0f32; n * HIDDEN_DIM];
        let mut next_x = vec![0.0f32; n * HIDDEN_DIM];

        for l in 0..NUM_LAYERS {
            let lw = &w.layers[l];
            self.linear(&cur_x, &lw.lin_l_w, None, &mut x_l, n, HIDDEN_DIM, HIDDEN_DIM, false);
            self.linear(&cur_x, &lw.lin_r_w, None, &mut x_r, n, HIDDEN_DIM, HIDDEN_DIM, false);

            unsafe {
                match self.simd {
                    SimdLevel::Avx512f => grasp_gatv2_layer_avx512f(
                        n as i32,
                        csr.row_ptr.as_ptr(),
                        csr.src.as_ptr(),
                        csr.edge_attr.as_ptr(),
                        x_l.as_ptr(),
                        x_r.as_ptr(),
                        self.lin_edge_w_t[l].as_ptr(),
                        lw.att.as_ptr(),
                        lw.aggr_w.as_ptr(),
                        lw.aggr_b.as_ptr(),
                        buf_a.as_mut_ptr(),
                    ),
                    SimdLevel::Avx2 => grasp_gatv2_layer_avx2(
                        n as i32,
                        csr.row_ptr.as_ptr(),
                        csr.src.as_ptr(),
                        csr.edge_attr.as_ptr(),
                        x_l.as_ptr(),
                        x_r.as_ptr(),
                        self.lin_edge_w_t[l].as_ptr(),
                        lw.att.as_ptr(),
                        lw.aggr_w.as_ptr(),
                        lw.aggr_b.as_ptr(),
                        buf_a.as_mut_ptr(),
                    ),
                    SimdLevel::Base => grasp_gatv2_layer_base(
                        n as i32,
                        csr.row_ptr.as_ptr(),
                        csr.src.as_ptr(),
                        csr.edge_attr.as_ptr(),
                        x_l.as_ptr(),
                        x_r.as_ptr(),
                        self.lin_edge_w_t[l].as_ptr(),
                        lw.att.as_ptr(),
                        lw.aggr_w.as_ptr(),
                        lw.aggr_b.as_ptr(),
                        buf_a.as_mut_ptr(),
                    ),
                }
            }

            Self::instance_norm(&buf_a, Some(&cur_x), &lw.norm_w, &lw.norm_b, &mut next_x, n, HIDDEN_DIM, true);
            std::mem::swap(&mut cur_x, &mut next_x);

            let off = (l + 1) * 64;
            for i in 0..n {
                jk[i * 832 + off..i * 832 + off + 64].copy_from_slice(&cur_x[i * 64..(i + 1) * 64]);
            }
        }

        // 4. 6-layer MLP decoder
        let mut d0 = vec![0.0f32; n * 256];
        let mut d1 = vec![0.0f32; n * 128];
        let mut d2 = vec![0.0f32; n * 64];
        let mut d3 = vec![0.0f32; n * 32];
        let mut d4 = vec![0.0f32; n * 16];
        let mut logits = vec![0.0f32; n * 2];

        self.linear(&jk, &w.decoder[0].weight, Some(&w.decoder[0].bias), &mut d0, n, 256, 832, true);
        self.linear(&d0, &w.decoder[1].weight, Some(&w.decoder[1].bias), &mut d1, n, 128, 256, true);
        self.linear(&d1, &w.decoder[2].weight, Some(&w.decoder[2].bias), &mut d2, n, 64, 128, true);
        self.linear(&d2, &w.decoder[3].weight, Some(&w.decoder[3].bias), &mut d3, n, 32, 64, true);
        self.linear(&d3, &w.decoder[4].weight, Some(&w.decoder[4].bias), &mut d4, n, 16, 32, true);
        self.linear(&d4, &w.decoder[5].weight, Some(&w.decoder[5].bias), &mut logits, n, 2, 16, false);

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

    pub fn infer_graph(&self, g: &GraspGraph) -> (Vec<f32>, Vec<f32>) {
        let csr = g.to_incoming_csr();
        self.infer_csr(&g.x, &csr)
    }
}
