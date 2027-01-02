pub mod cli;
pub mod dist_matrix;
pub mod io;
pub mod iteration;
pub mod matrices;
pub mod output;
pub mod pairwise_fast;
pub mod pairwise_full;
pub mod params;
pub mod profile_align;
pub mod simd;
pub mod tree_nj;
pub mod tree_upgma;

use std::fs;

use crate::io::read_sequences;
use crate::iteration::remove_first_iterate;
use crate::output::{write_alignment, write_stats};
use crate::pairwise_fast::fast_pairwise_align;
use crate::pairwise_full::full_pairwise_align;
use crate::params::{get_path_prefix, Action, ClusterAlg, IterationMode, UserParams};
use crate::profile_align::multi_seq_align;
use crate::tree_nj::{
    format_phylip_tree_nj, generate_nj_tree, run_bootstrap_tree, run_tree_from_alignment, GuideTree,
};
use crate::tree_upgma::run_upgma;

pub fn run(mut params: UserParams) -> Result<(), String> {
    let infile = params.infile.clone();
    let mut aln = read_sequences(&infile, &mut params)?;
    params.apply_type_params();

    let nseqs = aln.num_seqs();
    match params.action {
        Action::Convert => {
            write_alignment(&aln, &params)?;
            Ok(())
        }
        Action::TreeFromAlign => {
            run_tree_from_alignment(&aln, &params)
        }
        Action::Bootstrap => {
            run_bootstrap_tree(&aln, &params)
        }
        Action::GuideTreeOnly => {
            if nseqs < 2 {
                return Err(
                    "Less than 2 sequences in memory. Phylogenetic tree cannot be built."
                        .to_string(),
                );
            }
            let mut dist_mat = if params.quick_pair_align {
                fast_pairwise_align(&aln, &params)
            } else {
                full_pairwise_align(&aln, &params)?
            };
            let tree_path = if !params.newtree.is_empty() {
                params.newtree.clone()
            } else {
                format!("{}dnd", get_path_prefix(&params.infile))
            };
            let newick = match params.cluster_alg {
                ClusterAlg::Nj => {
                    let tree = generate_nj_tree(&mut dist_mat, 1, nseqs);
                    format_phylip_tree_nj(&tree, &aln, &dist_mat, 1, nseqs, None, &[], true)
                }
                ClusterAlg::Upgma => {
                    run_upgma(&dist_mat, &aln, params.no_weights, params.distance_tree).newick
                }
            };
            fs::write(&tree_path, newick)
                .map_err(|e| format!("Cannot write guide tree [{tree_path}]: {e}"))?;
            Ok(())
        }
        Action::AlignUseOldTree => {
            if nseqs < 2 {
                return Err("Only 1 sequence, cannot do multiple alignment".to_string());
            }
            let tree_text = fs::read_to_string(&params.usetree)
                .map_err(|e| format!("Cannot open tree file [{}]: {e}", params.usetree))?;
            let gt = GuideTree::from_newick(&tree_text, &aln)?;
            params.distance_tree = gt.distance_tree;
            let mut seq_weights = gt.calc_seq_weights(nseqs, params.no_weights);
            let mut dist_mat = crate::dist_matrix::SymMatrix::new(nseqs);
            gt.calc_similarities(nseqs, &mut dist_mat);
            let steps = gt.create_steps(nseqs);

            multi_seq_align(&mut aln, &dist_mat, &mut seq_weights, &steps, &params)?;
            drop(dist_mat);
            drop(steps);
            drop(seq_weights);

            if params.iteration == IterationMode::Alignment {
                remove_first_iterate(&mut aln, &params)?;
            }
            if let Some(ref sp) = params.stats_file {
                write_stats(sp, &aln, &params)?;
            }
            write_alignment(&aln, &params)?;
            Ok(())
        }
        Action::Align => {
            if nseqs < 2 {
                return Err("Only 1 sequence, cannot do multiple alignment".to_string());
            }
            let mut dist_mat = if params.quick_pair_align {
                fast_pairwise_align(&aln, &params)
            } else {
                full_pairwise_align(&aln, &params)?
            };

            let dnd_path = if !params.newtree.is_empty() {
                params.newtree.clone()
            } else {
                format!("{}dnd", get_path_prefix(&params.infile))
            };

            let (mut seq_weights, steps) = match params.cluster_alg {
                ClusterAlg::Nj => {
                    let tree = generate_nj_tree(&mut dist_mat, 1, nseqs);
                    let newick = format_phylip_tree_nj(
                        &tree,
                        &aln,
                        &dist_mat,
                        1,
                        nseqs,
                        None,
                        &[],
                        true,
                    );
                    fs::write(&dnd_path, &newick)
                        .map_err(|e| format!("Cannot write guide tree [{dnd_path}]: {e}"))?;

                    // Parse back the exact formatted Newick (matching ClustalW 2.1 round-trip!)
                    let gt = GuideTree::from_newick(&newick, &aln)?;
                    params.distance_tree = gt.distance_tree;
                    let sw = gt.calc_seq_weights(nseqs, params.no_weights);
                    gt.calc_similarities(nseqs, &mut dist_mat);
                    let st = gt.create_steps(nseqs);
                    (sw, st)
                }
                ClusterAlg::Upgma => {
                    let res = run_upgma(&dist_mat, &aln, params.no_weights, params.distance_tree);
                    fs::write(&dnd_path, &res.newick)
                        .map_err(|e| format!("Cannot write guide tree [{dnd_path}]: {e}"))?;
                    dist_mat.make_similarity_matrix();
                    (res.seq_weights, res.steps)
                }
            };

            multi_seq_align(&mut aln, &dist_mat, &mut seq_weights, &steps, &params)?;
            drop(dist_mat);
            drop(steps);
            drop(seq_weights);

            if params.iteration == IterationMode::Alignment {
                remove_first_iterate(&mut aln, &params)?;
            }
            if let Some(ref sp) = params.stats_file {
                write_stats(sp, &aln, &params)?;
            }
            write_alignment(&aln, &params)?;
            Ok(())
        }
    }
}
