//! hhsuite-fast: a native port of HH-suite 3.3.0 (`hhsearch`, `hhblits`, `hhmake`).
//!
//! Module map (mirrors the upstream C++ sources):
//! - `util`       numeric helpers with upstream-identical rounding (flog2, fpow2, ...)
//! - `params`     `Parameters` with upstream defaults (hhdecl.cpp)
//! - `matrices`   substitution matrices + background frequencies (hhmatrices.cpp)
//! - `hmm`        the profile-HMM data model (hhhmm.h) + parity-harness dump reader
//! - `hhm`        `.hhm` reader/writer (HMM::Read / HMM::WriteToFile)
//! - `alignment`  A3M/FASTA MSA handling, filtering, weighting (hhalignment.cpp)
//! - `pseudo`     transition / amino-acid pseudocounts, null model (hhhmm.cpp)
//! - `crf`        context-specific CRF pseudocounts (src/cs/*)
//! - `viterbi`    HMM-HMM Viterbi search + backtrace (hhviterbi*.cpp)
//! - `posterior`  Forward / Backward / MAC realignment (hhposteriordecoder*.cpp, hh*algorithm.cpp)
//! - `hit`        Hit record, P-values, E-values, probabilities (hhhit*.cpp, hhhitlist.cpp)
//! - `hhr`        `.hhr` result writer (hhhitlist.cpp PrintHitList/PrintAlignments, hhfullalignment.cpp)
//! - `ffindex`    ffindex database access
//! - `prefilter`  cs219 two-stage prefilter for hhblits (hhprefilter.cpp)
//! - `search`     the hhsearch / hhblits driver (hhblits.cpp)
//! - `gpu`        dlopen-based CUDA 13 / CUDA 12 backend

pub mod util;
pub mod params;
pub mod matrices;
pub mod hmm;
pub mod hhm;
pub mod alignment;
pub mod pseudo;
pub mod crf;
pub mod viterbi;
pub mod viterbi_simd;
pub mod pass1;
pub mod posterior;
pub mod hit;
pub mod hhr;
pub mod ffindex;
pub mod prefilter;
pub mod search;
pub mod uhash;
pub mod gpu;
pub mod cli;
