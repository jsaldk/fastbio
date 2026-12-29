//! Deterministic parallel Rayon non-parametric bootstrap support engine.
//!
//! Uses per-replicate SplitMix64 seeding derived from `(seed, rep_idx)` so
//! `1t` and `16t` produce byte-exact identical bootstrap trees and support values.

use std::collections::HashMap;
use rayon::prelude::*;

use crate::builders::{
    build_bionj, build_nj, build_nj_family_with_scratch, build_taxadd_topology, build_unj,
    NjKind, NjScratch,
};
use crate::cli::{BranchMode, DataType, NniMode, Options, TreeMethod};
use crate::dna_dist::{compute_dna_from_packed_into, PackedDna, PreEncodedDna};
use crate::io::{Alignment, DistanceMatrix};
use crate::nni::{run_nni, run_nni_with_ws};
use crate::prot_dist::{
    compute_protein_from_encoded_into, EncodedProtein, PreEncodedProtein,
};
use crate::spr::{run_spr_balme, run_spr_balme_with_ws, DirStep};
use crate::tree::{AvgWorkspace, Tree};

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
    let has_nni = opts.nni != NniMode::None;
    let has_spr = opts.spr;
    let need_taxadd_lengths = !has_nni && !has_spr && opts.branch_mode == BranchMode::None;

    let mut tree = if let Some(ut) = user_tree {
        ut.clone()
    } else {
        match opts.method {
            TreeMethod::BioNj => build_bionj(dm),
            TreeMethod::Nj => build_nj(dm),
            TreeMethod::Unj => build_unj(dm),
            TreeMethod::TaxAddBalMe => build_taxadd_topology(dm, true, need_taxadd_lengths),
            TreeMethod::TaxAddOlsMe => build_taxadd_topology(dm, false, need_taxadd_lengths),
        }
    };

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
        let mut ws = AvgWorkspace::new(dm.n());
        let mut tree_nni = tree.clone();
        let bal_nni = opts.nni == NniMode::BalMe;
        let rep_nni = run_nni_with_ws(&mut tree_nni, dm, bal_nni, &mut ws);
        append_search_log(&mut log, "NNI", &rep_nni);

        let mut tree_spr = tree;
        let mut spr_steps = Vec::with_capacity(2 * ws.n_edges);
        let rep_spr = run_spr_balme_with_ws(&mut tree_spr, dm, &mut ws, &mut spr_steps);
        append_search_log(&mut log, "SPR", &rep_spr);

        // Compare BME lengths (or respective final lengths) and keep the shorter tree
        let len_nni = if bal_nni {
            rep_nni.final_length
        } else {
            ws.recompute(&tree_nni, dm, true);
            tree_nni.bme_length_from_ws(&ws)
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

/// Infer a bootstrap replicate tree reusing caller-owned `NjScratch`, `AvgWorkspace`, and `DirStep`.
fn infer_replicate_with_scratch(
    dm: &DistanceMatrix,
    opts: &Options,
    user_tree: Option<&Tree>,
    nj_scratch: &mut NjScratch,
    avg_ws: &mut Option<AvgWorkspace>,
    spr_steps: &mut Vec<DirStep>,
) -> Tree {
    let has_nni = opts.nni != NniMode::None;
    let has_spr = opts.spr;
    let need_taxadd_lengths = !has_nni && !has_spr && opts.branch_mode == BranchMode::None;

    let mut tree = if let Some(ut) = user_tree {
        ut.clone()
    } else {
        match opts.method {
            TreeMethod::BioNj => build_nj_family_with_scratch(dm, NjKind::BioNj, nj_scratch),
            TreeMethod::Nj => build_nj_family_with_scratch(dm, NjKind::Nj, nj_scratch),
            TreeMethod::Unj => build_nj_family_with_scratch(dm, NjKind::Unj, nj_scratch),
            TreeMethod::TaxAddBalMe => build_taxadd_topology(dm, true, need_taxadd_lengths),
            TreeMethod::TaxAddOlsMe => build_taxadd_topology(dm, false, need_taxadd_lengths),
        }
    };

    if !has_nni && !has_spr {
        if dm.n() > 2 {
            match opts.branch_mode {
                BranchMode::BalLs => {
                    let ws = avg_ws.get_or_insert_with(|| AvgWorkspace::new(dm.n()));
                    ws.recompute(&tree, dm, true);
                    tree.assign_balls_from_ws(ws);
                }
                BranchMode::Ols => {
                    let ws = avg_ws.get_or_insert_with(|| AvgWorkspace::new(dm.n()));
                    ws.recompute(&tree, dm, false);
                    tree.assign_ols_from_ws(ws);
                }
                BranchMode::None => {}
            }
        } else if opts.branch_mode != BranchMode::None {
            tree.assign_balls_lengths(dm);
        }
        return tree;
    }

    let ws = avg_ws.get_or_insert_with(|| AvgWorkspace::new(dm.n()));
    if has_nni && has_spr {
        let mut tree_nni = tree.clone();
        let bal_nni = opts.nni == NniMode::BalMe;
        let rep_nni = run_nni_with_ws(&mut tree_nni, dm, bal_nni, ws);
        let mut tree_spr = tree;
        let rep_spr = run_spr_balme_with_ws(&mut tree_spr, dm, ws, spr_steps);
        let len_nni = if bal_nni {
            rep_nni.final_length
        } else {
            ws.recompute(&tree_nni, dm, true);
            tree_nni.bme_length_from_ws(ws)
        };
        if rep_spr.final_length <= len_nni {
            tree = tree_spr;
        } else {
            tree = tree_nni;
        }
    } else if has_nni {
        let bal_nni = opts.nni == NniMode::BalMe;
        run_nni_with_ws(&mut tree, dm, bal_nni, ws);
    } else if has_spr {
        run_spr_balme_with_ws(&mut tree, dm, ws, spr_steps);
    }
    tree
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
    let sample_len = if base_cols.is_empty() { raw_len } else { n_base };

    // Pre-encode alignment once so replicates reuse lookup tables without ASCII re-decoding.
    enum PreEncoded {
        Dna(PreEncodedDna, crate::cli::DnaModel),
        Protein(PreEncodedProtein, crate::cli::ProteinModel),
    }
    let pre = match opts.data_type {
        DataType::Dna(model) => PreEncoded::Dna(PreEncodedDna::from_alignment(aln), model),
        DataType::Protein(model) => {
            PreEncoded::Protein(PreEncodedProtein::from_alignment(aln), model)
        }
        DataType::Matrix => unreachable!(),
    };

    struct BootScratch {
        sampled_cols: Vec<usize>,
        packed_dna: PackedDna,
        enc_prot: EncodedProtein,
        dm: DistanceMatrix,
        nj_scratch: NjScratch,
        avg_ws: Option<AvgWorkspace>,
        spr_steps: Vec<DirStep>,
        bip_order: Vec<(usize, usize)>,
        bip_stack: Vec<(usize, usize)>,
        bip_bits: Vec<u64>,
    }

    // Run each replicate independently in parallel with deterministic seed mixing,
    // per-thread reusable buffers, and streaming bipartition count folding to keep RSS low.
    let (mut indexed_newicks, bip_counts): (Vec<(usize, String)>, HashMap<Vec<u64>, usize>) =
        (0..n_reps)
            .into_par_iter()
            .fold(
                || {
                    (
                        BootScratch {
                            sampled_cols: Vec::with_capacity(sample_len),
                            packed_dna: match &pre {
                                PreEncoded::Dna(_, _) => PackedDna::new(n_taxa, sample_len),
                                PreEncoded::Protein(_, _) => PackedDna::new(0, 0),
                            },
                            enc_prot: match &pre {
                                PreEncoded::Dna(_, _) => EncodedProtein::new(0, 0),
                                PreEncoded::Protein(_, _) => EncodedProtein::new(n_taxa, sample_len),
                            },
                            dm: DistanceMatrix {
                                names: aln.names.clone(),
                                upper: vec![0.0f64; DistanceMatrix::upper_len(n_taxa)],
                            },
                            nj_scratch: NjScratch::default(),
                            avg_ws: None,
                            spr_steps: Vec::new(),
                            bip_order: Vec::new(),
                            bip_stack: Vec::new(),
                            bip_bits: Vec::new(),
                        },
                        Vec::<(usize, String)>::new(),
                        HashMap::<Vec<u64>, usize>::new(),
                    )
                },
                |(mut scratch, mut nwks, mut counts), rep_idx| {
                    let rep_seed = opts
                        .seed
                        .wrapping_mul(0x517cc1b727220a95)
                        .wrapping_add(
                            (rep_idx as u64)
                                .wrapping_add(1)
                                .wrapping_mul(0x9e3779b97f4a7c15),
                        );
                    let mut rng = SplitMix64::new(rep_seed);
                    scratch.sampled_cols.clear();
                    if base_cols.is_empty() {
                        for _ in 0..raw_len {
                            scratch.sampled_cols.push(rng.next_usize(raw_len));
                        }
                    } else {
                        for _ in 0..n_base {
                            scratch.sampled_cols.push(base_cols[rng.next_usize(n_base)]);
                        }
                    }

                    match &pre {
                        PreEncoded::Dna(pre_dna, model) => {
                            scratch
                                .packed_dna
                                .fill_from_preencoded_cols(pre_dna, &scratch.sampled_cols);
                            compute_dna_from_packed_into(
                                &scratch.packed_dna,
                                *model,
                                opts.gamma_alpha,
                                false,
                                &mut scratch.dm.upper,
                            );
                        }
                        PreEncoded::Protein(pre_prot, model) => {
                            scratch
                                .enc_prot
                                .fill_from_preencoded_cols(pre_prot, &scratch.sampled_cols);
                            compute_protein_from_encoded_into(
                                &scratch.enc_prot,
                                *model,
                                opts.gamma_alpha,
                                opts.empirical_freqs,
                                false,
                                &mut scratch.dm.upper,
                            );
                        }
                    }

                    let rep_tree = infer_replicate_with_scratch(
                        &scratch.dm,
                        opts,
                        user_tree,
                        &mut scratch.nj_scratch,
                        &mut scratch.avg_ws,
                        &mut scratch.spr_steps,
                    );
                    nwks.push((rep_idx, rep_tree.to_newick(precision, false)));
                    rep_tree.visit_internal_bipartitions(
                        &mut scratch.bip_order,
                        &mut scratch.bip_stack,
                        &mut scratch.bip_bits,
                        |_, bs| {
                            if let Some(c) = counts.get_mut(bs) {
                                *c += 1;
                            } else {
                                counts.insert(bs.to_vec(), 1);
                            }
                        },
                    );
                    (scratch, nwks, counts)
                },
            )
            .map(|(_, nwks, counts)| (nwks, counts))
            .reduce(
                || (Vec::new(), HashMap::new()),
                |(mut n1, mut c1), (mut n2, c2)| {
                    n1.append(&mut n2);
                    for (k, v) in c2 {
                        *c1.entry(k).or_insert(0) += v;
                    }
                    (n1, c1)
                },
            );

    indexed_newicks.sort_unstable_by_key(|(idx, _)| *idx);
    let boot_newicks: Vec<String> = indexed_newicks.into_iter().map(|(_, s)| s).collect();

    // Map support counts onto internal edges of main_tree
    let main_bips = main_tree.internal_bipartitions();
    for (eid, bs) in main_bips {
        let cnt = bip_counts.get(&bs).copied().unwrap_or(0);
        main_tree.edges[eid].support = Some(cnt);
    }

    boot_newicks
}
