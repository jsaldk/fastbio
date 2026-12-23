//! Deterministic parallel Rayon non-parametric bootstrap support engine.
//!
//! Uses per-replicate SplitMix64 seeding derived from `(seed, rep_idx)` so
//! `1t` and `16t` produce byte-exact identical bootstrap trees and support values.

use std::collections::HashMap;
use rayon::prelude::*;

use crate::builders::{
    build_bionj, build_nj, build_taxadd_balme, build_taxadd_olsme, build_unj,
};
use crate::cli::{BranchMode, DataType, NniMode, Options, TreeMethod};
use crate::dna_dist::{compute_dna_from_packed, PackedDna};
use crate::io::{Alignment, DistanceMatrix};
use crate::nni::run_nni;
use crate::prot_dist::{compute_protein_from_encoded, EncodedProtein};
use crate::spr::run_spr_balme;
use crate::tree::Tree;

#[derive(Clone, Copy)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        SplitMix64 { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() % (bound as u64)) as usize
    }
}

/// Infer a single tree from a distance matrix following CLI options (without verbose logs).
pub fn infer_tree_from_matrix(
    dm: &DistanceMatrix,
    opts: &Options,
    user_tree: Option<&Tree>,
) -> (Tree, String) {
    let mut log = String::new();

    let mut tree = if let Some(ut) = user_tree {
        ut.clone()
    } else {
        match opts.method {
            TreeMethod::BioNj => build_bionj(dm),
            TreeMethod::Nj => build_nj(dm),
            TreeMethod::Unj => build_unj(dm),
            TreeMethod::TaxAddBalMe => build_taxadd_balme(dm),
            TreeMethod::TaxAddOlsMe => build_taxadd_olsme(dm),
        }
    };

    let has_nni = opts.nni != NniMode::None;
    let has_spr = opts.spr;

    if !has_nni && !has_spr {
        match opts.branch_mode {
            BranchMode::BalLs => {
                tree.assign_balls_lengths(dm);
            }
            BranchMode::Ols => {
                tree.assign_ols_lengths(dm);
            }
            BranchMode::None => {
                // Keep method's native branch lengths (BioNJ/NJ/UNJ)
            }
        }
        return (tree, log);
    }

    if has_nni && has_spr {
        log.push_str("\tTwo tree searches are performed, with NNIs and SPRs respectively.\n");
        let mut tree_nni = tree.clone();
        let bal_nni = opts.nni == NniMode::BalMe;
        let rep_nni = run_nni(&mut tree_nni, dm, bal_nni);
        append_search_log(&mut log, "NNI", &rep_nni);

        let mut tree_spr = tree;
        let rep_spr = run_spr_balme(&mut tree_spr, dm);
        append_search_log(&mut log, "SPR", &rep_spr);

        // Compare BME lengths (or respective final lengths) and keep the shorter tree
        let len_nni = if bal_nni {
            rep_nni.final_length
        } else {
            tree_nni.bme_length_from_ws(&tree_nni.compute_avg_workspace(dm, true))
        };
        if rep_spr.final_length <= len_nni {
            tree = tree_spr;
        } else {
            tree = tree_nni;
        }
    } else if has_nni {
        let bal_nni = opts.nni == NniMode::BalMe;
        let rep = run_nni(&mut tree, dm, bal_nni);
        append_search_log(&mut log, "NNI", &rep);
    } else if has_spr {
        let rep = run_spr_balme(&mut tree, dm);
        append_search_log(&mut log, "SPR", &rep);
    }

    (tree, log)
}

fn append_search_log(log: &mut String, kind: &str, rep: &crate::nni::SearchReport) {
    log.push_str(&format!(
        "\tBefore {}:     tree length is {:.6}.\n",
        kind, rep.initial_length
    ));
    for (i, &len) in rep.step_lengths.iter().enumerate() {
        log.push_str(&format!(
            "\t{} {:>6}: new tree length is {:.6}.\n",
            kind,
            i + 1,
            len
        ));
    }
    log.push_str(&format!("\tPerformed {} {}(s).\n", rep.moves, kind));
}

/// Run `opts.bootstrap` parallel deterministic replicates, map bipartition support onto
/// `main_tree`, and return formatted bootstrap Newick strings for `-B`.
pub fn run_bootstrap(
    aln: &Alignment,
    main_tree: &mut Tree,
    opts: &Options,
    user_tree: Option<&Tree>,
) -> Vec<String> {
    let n_reps = opts.bootstrap;
    let raw_len = aln.seq_len;
    let n_taxa = aln.n_taxa();

    // Pre-filter complete-deletion columns if -r is enabled
    let base_cols: Vec<usize> = if opts.remove_gap {
        match opts.data_type {
            DataType::Dna(_) => (0..raw_len)
                .filter(|&c| {
                    (0..n_taxa).all(|t| {
                        matches!(
                            aln.seqs[t][c],
                            b'A' | b'a' | b'C' | b'c' | b'G' | b'g' | b'T' | b't' | b'U' | b'u'
                        )
                    })
                })
                .collect(),
            DataType::Protein(m) => {
                if matches!(m, crate::cli::ProteinModel::PDist | crate::cli::ProteinModel::F81) {
                    (0..raw_len).collect()
                } else {
                    (0..raw_len)
                        .filter(|&c| {
                            (0..n_taxa)
                                .all(|t| crate::prot_dist::encode_aa_byte(aln.seqs[t][c]) < 20)
                        })
                        .collect()
                }
            }
            DataType::Matrix => unreachable!(),
        }
    } else {
        (0..raw_len).collect()
    };

    let n_base = base_cols.len().max(1);
    let precision = opts.precision;

    // Run each replicate independently in parallel with deterministic seed mixing
    let rep_results: Vec<(String, Vec<Vec<u64>>)> = (0..n_reps)
        .into_par_iter()
        .map(|rep_idx| {
            let rep_seed = opts
                .seed
                .wrapping_mul(0x517cc1b727220a95)
                .wrapping_add((rep_idx as u64).wrapping_add(1).wrapping_mul(0x9e3779b97f4a7c15));
            let mut rng = SplitMix64::new(rep_seed);
            let mut sampled_cols = Vec::with_capacity(n_base);
            if base_cols.is_empty() {
                for _ in 0..raw_len {
                    sampled_cols.push(rng.next_usize(raw_len));
                }
            } else {
                for _ in 0..n_base {
                    sampled_cols.push(base_cols[rng.next_usize(n_base)]);
                }
            }

            // Build distance matrix for this replicate (sequential inside each Rayon worker!)
            let dm = match opts.data_type {
                DataType::Dna(model) => {
                    let packed = PackedDna::from_alignment_cols(aln, &sampled_cols);
                    compute_dna_from_packed(&aln.names, &packed, model, opts.gamma_alpha, false)
                }
                DataType::Protein(model) => {
                    let enc = EncodedProtein::from_alignment_cols(aln, &sampled_cols);
                    compute_protein_from_encoded(
                        &aln.names,
                        &enc,
                        model,
                        opts.gamma_alpha,
                        opts.empirical_freqs,
                        false,
                    )
                }
                DataType::Matrix => unreachable!(),
            };

            let (rep_tree, _) = infer_tree_from_matrix(&dm, opts, user_tree);
            let nwk = rep_tree.to_newick(precision, false);
            let bips: Vec<Vec<u64>> = rep_tree
                .internal_bipartitions()
                .into_iter()
                .map(|(_, bs)| bs)
                .collect();
            (nwk, bips)
        })
        .collect();

    // Count bipartition frequencies across replicates
    let mut bip_counts: HashMap<Vec<u64>, usize> = HashMap::new();
    let mut boot_newicks = Vec::with_capacity(n_reps);
    for (nwk, bips) in rep_results {
        boot_newicks.push(nwk);
        for bs in bips {
            *bip_counts.entry(bs).or_insert(0) += 1;
        }
    }

    // Map support counts onto internal edges of main_tree
    let main_bips = main_tree.internal_bipartitions();
    for (eid, bs) in main_bips {
        let cnt = bip_counts.get(&bs).copied().unwrap_or(0);
        main_tree.edges[eid].support = Some(cnt);
    }

    boot_newicks
}
