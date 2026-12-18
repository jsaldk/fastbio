//! fasttree-fast: a native Rust (+ C SIMD + CUDA) re-implementation of
//! FastTree 2.1.8 by Morgan N. Price, Paramvir S. Dehal and Adam P. Arkin
//! (PLoS ONE 2010, doi:10.1371/journal.pone.0009490), GPL-2.0-or-later.
//!
//! The module layout mirrors FastTree.c; every function keeps the upstream
//! name in snake_case and the upstream floating-point operation order, so the
//! default output is bit-identical to the upstream double-precision build.
#![allow(clippy::too_many_arguments, clippy::needless_range_loop, non_snake_case)]

pub mod types;
pub mod opts;
pub mod vecops;
pub mod mathx;
pub mod matrices;
pub mod transmat;
pub mod io;
pub mod profile;
pub mod nj;
pub mod ml;
pub mod nni;
pub mod tree;
pub mod usage;
pub mod kernels;
pub mod fastml;
pub mod fastme;
pub mod pool;
pub mod prof;
pub mod accel;
pub mod gpu;
pub mod cli;
pub mod capi;
