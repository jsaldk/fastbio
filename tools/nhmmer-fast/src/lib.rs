#![allow(
    clippy::absurd_extreme_comparisons,
    clippy::approx_constant,
    clippy::assign_op_pattern,
    clippy::collapsible_if,
    clippy::derivable_impls,
    clippy::excessive_precision,
    clippy::field_reassign_with_default,
    clippy::if_same_then_else,
    clippy::int_plus_one,
    clippy::large_enum_variant,
    clippy::manual_clamp,
    clippy::manual_div_ceil,
    clippy::manual_flatten,
    clippy::manual_range_contains,
    clippy::manual_slice_fill,
    clippy::missing_safety_doc,
    clippy::needless_borrow,
    clippy::needless_range_loop,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::neg_multiply,
    clippy::same_item_push,
    clippy::should_implement_trait,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::uninit_vec
)]

pub mod alidisplay;
pub mod alphabet;
pub mod bg;
pub mod calibrate;
pub mod cuda;
pub mod decoding;
pub mod domaindef;
pub mod easel;
pub mod fwdback;
pub mod gzip;
pub mod hmm;
pub mod hmmalign;
pub mod hmmbuild;
pub mod msa_io;
pub mod msv;
pub mod nhmmer;
pub mod null2;
pub mod optacc;
pub mod profile;
pub mod scoremat;
pub mod seqio;
pub mod simd;
pub mod stotrace;
pub mod trace;
pub mod types;
pub mod vit;
