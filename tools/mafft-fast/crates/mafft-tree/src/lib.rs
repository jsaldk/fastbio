//! Distance computation and guide tree construction for MAFFT.
//!
//! Ports the C `nj.c` (neighbor-joining), UPGMA variants from `mltaln9.c`,
//! k-tuple distance from `tddis.c`, and sequence weighting from tree topology.

mod distance;
mod nj;
mod upgma;
mod musclesupg;
mod addonetip;
pub mod parttree_dist;
pub mod parttree_pivot;
pub mod parttree_split;
pub mod parttree_splitseq;
mod topology;
mod weighting;
pub mod bsd_qsort;
pub mod newick;
pub mod treein;
pub mod memsavetree;

pub use distance::msadist::{
    msa_distance_matrix_fast, msa_distance_matrix_fast_with_mode, MsaDistMode,
};
pub use distance::postings::ProteinPostings;
pub use distance::sextet::{sextet_distance_matrix, sextet_distance_matrix_with_mode, SextetMode};
pub use distance::{
    DistanceMatrix, pairwise_identity_distance, ktuple_distance, ktuple_distance_typed,
    scoring_matrix_distance, KtupleSeq, KtupleScratch, ktuple_distances_from, ktuple_fill_row,
    MsaDistance, ScoredRow,
};
pub use nj::neighbor_joining;
pub use upgma::{upgma, upgma_int};
pub use musclesupg::{
    musclesupg, musclesupg_owned, musclesupg_compact, musclesupg_compact_owned, ClusterMethod,
};
pub use addonetip::{addonetip, addonetip_fragment, compute_distfromtip, generate_subalignments_table, AddResult};
pub use topology::{Topology, JoinStep, CompactTree, CompactStep, TreeChild};
pub use weighting::{sequence_weights, sequence_weights_compact, BranchWeights};
pub use newick::{topology_to_newick, compact_tree_to_newick};
pub use treein::{parse_mafft_tree, parse_mafft_tree_str};
