//! Packed samples and scores in task order. The default binary links no CUDA code.

pub(crate) struct Batch {
    pub rows: Vec<u8>,
    pub scores: Vec<[i32; 2]>,
    row_stride: usize,
    pair_stride: usize,
    #[cfg(feature = "cuda")]
    dimensions: (i32, i32, i32),
}

impl Batch {
    #[cfg(feature = "cuda")]
    pub fn new(tasks: usize, m: usize, width: usize) -> Result<Self, String> {
        if !(1..=1 << 20).contains(&tasks) || !(2..=51).contains(&m)
            || !(1..=1 << 20).contains(&width)
        {
            return Err("unsupported CUDA batch dimensions".into());
        }
        let row_stride = m * width;
        let pair_stride = m * (m - 1) / 2;
        if tasks > (128 << 20) / (row_stride + pair_stride * 8) {
            return Err("CUDA batch exceeds 128 MiB, reduce --n-iter or use CPU".into());
        }
        Ok(Self {
            rows: Vec::with_capacity(tasks * row_stride),
            scores: vec![[0; 2]; tasks * pair_stride],
            row_stride,
            pair_stride,
            dimensions: (tasks as i32, m as i32, width as i32),
        })
    }

    pub fn tree(&self, id: usize) -> (&[u8], &[[i32; 2]]) {
        let rows = &self.rows[id * self.row_stride..][..self.row_stride];
        let scores = &self.scores[id * self.pair_stride..][..self.pair_stride];
        (rows, scores)
    }

    #[cfg(feature = "cuda")]
    pub fn score(&mut self) -> Result<(), String> {
        use crate::matrices::{GAP_IDX, MATRICES};
        #[link(name = "jet2_pairs")]
        extern "C" {
            fn jet2_cuda_pairs_v1(
                rows: *const u8, tasks: i32, m: i32, width: i32,
                matrix: *const i32, out: *mut i32,
            ) -> i32;
        }

        let (tasks, m, width) = self.dimensions;
        let sm = &MATRICES[0];
        if !sm.is_int || sm.scale != 1.0 || GAP_IDX != 23
            || self.rows.len() != tasks as usize * self.row_stride
            || self.scores.len() != tasks as usize * self.pair_stride
        {
            return Err("incompatible CUDA batch or substitution matrix".into());
        }
        // SAFETY: new() bounds the dimensions and the checks above validate
        // both buffers. [i32; 2] is contiguous. The call is synchronous.
        let status = unsafe {
            jet2_cuda_pairs_v1(
                self.rows.as_ptr(), tasks, m, width, sm.scores_i32.as_ptr(),
                self.scores.as_mut_ptr().cast::<i32>(),
            )
        };
        if status != 0 {
            return Err(format!("CUDA pair scoring failed with status {status}"));
        }
        Ok(())
    }
}
