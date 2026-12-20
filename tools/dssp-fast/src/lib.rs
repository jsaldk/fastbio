//! dssp-fast: bit-exact, zero-dependency reimplementation of DSSP 2.0.4
//! (Kabsch & Sander 1983; mkdssp by M.L. Hekkelman) in Rust + C SIMD, with
//! optional CUDA acceleration loaded at run time.

pub mod capi;
pub mod cif;
pub mod cifout;
pub mod cxxsort;
pub mod driver;
pub mod dssp;
pub mod gpu;
pub mod grid;
pub mod gz;
pub mod model;
pub mod output;
pub mod pdb;
pub mod simd;
pub mod surface;
pub mod util;

pub const VERSION: &str = "2.0.4";
pub const FAST_VERSION: &str = env!("CARGO_PKG_VERSION");
