pub mod convert;
pub mod count;
pub mod coverage;
pub mod filter;
pub mod header;
pub mod merge;
pub mod sort;
pub mod split;
pub mod stats;

use crate::simd::SimdLevel;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Device {
    Cpu,
    Gpu,
}

#[derive(Clone, Debug)]
pub struct GlobalOpts {
    pub device: Device,
    pub simd: SimdLevel,
    pub threads: usize,
}
