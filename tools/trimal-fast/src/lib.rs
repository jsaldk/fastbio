pub mod alignment;
pub mod cli;
pub mod formats;
pub mod matrix;
pub mod simd;
pub mod stats;
pub mod trim;

use std::ffi::CStr;

/// Modular compute backend boundary so an optional CUDA backend can plug in later
/// without changing alignment IO, statistics, or trimming semantics.
pub trait ComputeBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn pairwise_identities(
        &self,
        aln: &alignment::Alignment,
        need_ident: bool,
    ) -> simd::PairwiseIdentities;
    fn column_similarities(
        &self,
        aln: &alignment::Alignment,
        sim_mat: &matrix::SimilarityMatrix,
        ident: &simd::PairwiseIdentities,
        gaps_window: Option<&[i32]>,
    ) -> (Vec<f32>, Vec<f32>);
}

pub struct CpuSimdBackend;

impl ComputeBackend for CpuSimdBackend {
    fn name(&self) -> &'static str {
        simd_name()
    }

    fn pairwise_identities(
        &self,
        aln: &alignment::Alignment,
        need_ident: bool,
    ) -> simd::PairwiseIdentities {
        simd::compute_pairwise_identities(aln, need_ident)
    }

    fn column_similarities(
        &self,
        aln: &alignment::Alignment,
        sim_mat: &matrix::SimilarityMatrix,
        ident: &simd::PairwiseIdentities,
        gaps_window: Option<&[i32]>,
    ) -> (Vec<f32>, Vec<f32>) {
        simd::compute_column_similarities(aln, sim_mat, ident, gaps_window)
    }
}

pub fn simd_level() -> i32 {
    unsafe { simd::trimal_simd_level() }
}

pub fn simd_name() -> &'static str {
    unsafe {
        let ptr = simd::trimal_simd_name(simd::trimal_simd_level());
        CStr::from_ptr(ptr).to_str().unwrap_or("scalar")
    }
}
