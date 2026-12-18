//! emboss-align-fast: exact, fast drop-in replacement for EMBOSS 6.6.0
//! `needle` (Needleman-Wunsch) and `water` (Smith-Waterman).

pub mod align;
pub mod capi;
pub mod cfmt;
pub mod cli;
pub mod engine;
pub mod gpu;
pub mod kernels;
pub mod matrix;
pub mod reference;
pub mod report;
pub mod seqio;
pub mod simd;
