pub mod aa_models;
pub mod alignment;
pub mod cli;
pub mod gpu;
pub mod likelihood;
pub mod model;
pub mod optimize;
pub mod output;
pub mod pool;
pub mod search;
pub mod simd;
pub mod support;
pub mod tree;

use alignment::Alignment;
use cli::{CliArgs, StartTreeArg, VERSION_STR};
use likelihood::TreeEvaluator;
use model::{parse_model_request, ModelRequest, SubstModel};
use optimize::optimize_tree_and_model;
use output::{write_outputs, RunReport};
use search::{run_model_finder, search_ml_tree, ModelFinderEntry};
use std::fmt::Write as _;
use std::time::Instant;
use support::{compute_rell_bootstrap, compute_sh_alrt};
use tree::UnrootedTree;

pub struct RunOutcome {
    pub tree: UnrootedTree,
    pub model: SubstModel,
    pub lnl: f64,
    pub elapsed_secs: f64,
    pub backend_label: String,
}

pub fn execute(args: &CliArgs) -> Result<RunOutcome, String> {
    let t0 = Instant::now();
    let mut log = String::new();
    let threads = args.effective_threads();

    let aln = Alignment::from_file(&args.alignment, args.data_type)?;
    let _ = writeln!(
        log,
        "{} | alignment={} | {} taxa x {} sites ({} patterns, {:?}) | threads={} | seed={}",
        VERSION_STR,
        args.alignment.display(),
        aln.n_taxa,
        aln.n_sites,
        aln.n_patterns,
        aln.seq_type,
        threads,
        args.seed
    );

    let req = parse_model_request(&args.model, aln.seq_type)?;

    // Determine initial tree
    let init_tree = if let Some(ref te_path) = args.fixed_tree {
        UnrootedTree::from_newick_file(te_path, &aln.names)?
    } else {
        match &args.start_tree {
            StartTreeArg::BioNj => UnrootedTree::build_bionj(&aln),
            StartTreeArg::Random => UnrootedTree::build_random(&aln, args.seed),
            StartTreeArg::File(p) => UnrootedTree::from_newick_file(p, &aln.names)?,
        }
    };

    // Resolve model (possibly via ModelFinder)
    let mut mf_entries: Option<Vec<ModelFinderEntry>> = None;
    let (spec, do_tree_search) = match req {
        ModelRequest::Single(s) => (s, args.fixed_tree.is_none()),
        ModelRequest::ModelFinder { infer_tree } => {
            let (best_spec, table) = run_model_finder(
                &aln,
                &init_tree,
                args.device,
                args.gpu_index,
                threads,
                args.blmin,
                args.blmax,
            )?;
            let _ = writeln!(
                log,
                "ModelFinder selected best-fit model (BIC): {} (lnL={:.6}, BIC={:.6})",
                best_spec.display_name(),
                table[0].lnl,
                table[0].bic
            );
            mf_entries = Some(table);
            (best_spec, infer_tree && args.fixed_tree.is_none())
        }
    };

    let mut model = SubstModel::new(spec, &aln);
    let mut eval = TreeEvaluator::new(&aln, &model, args.device, args.gpu_index, threads)?;
    let backend_info = eval.backend.clone();
    let _ = writeln!(
        log,
        "Backend: {} | Model: {}",
        backend_info.label,
        model.spec.display_name()
    );

    let (mut best_tree, best_lnl, candidates) = if !do_tree_search {
        let mut tree = init_tree;
        let lnl = optimize_tree_and_model(
            &mut tree,
            &mut model,
            &mut eval,
            args.blfix,
            args.blmin,
            args.blmax,
            args.epsilon,
            6,
        )?;
        (tree, lnl, Vec::new())
    } else {
        search_ml_tree(
            init_tree,
            &mut model,
            &mut eval,
            args.blmin,
            args.blmax,
            args.epsilon,
            args.seed,
            args.fast,
            args.ufboot.is_some(),
        )?
    };

    // Optional SH-aLRT and/or RELL ultrafast bootstrap support
    let alrt_map = if let Some(reps) = args.alrt {
        Some(compute_sh_alrt(
            &best_tree,
            &model,
            &mut eval,
            reps,
            args.blmin,
            args.blmax,
            args.seed,
        )?)
    } else {
        None
    };

    let boot_map = if let Some(reps) = args.ufboot {
        if candidates.is_empty() {
            // Fixed-tree mode with -bb: collect local 1-NNI candidates
            let mut cands = Vec::new();
            let root_tip = 0usize;
            let root_int = best_tree.adj[0][0].to;
            eval.ensure_edge(&best_tree, &model, root_tip, root_int)?;
            let (sl, tot) = eval.site_lnl_slots(
                &model,
                eval.node_to_slot(root_tip),
                eval.node_to_slot(root_int),
                best_tree.adj[0][0].length,
            )?;
            cands.push(search::CandidateTree {
                tree: best_tree.clone(),
                lnl: tot,
                site_lnl: sl,
            });
            let mut probe = best_tree.clone();
            let _ = search::nni_sweep(&mut probe, &model, &mut eval, args.blmin, args.blmax, Some(&mut cands))?;
            Some(compute_rell_bootstrap(&aln, &best_tree, &cands, reps, args.seed))
        } else {
            Some(compute_rell_bootstrap(&aln, &best_tree, &candidates, reps, args.seed))
        }
    } else {
        None
    };

    if alrt_map.is_some() || boot_map.is_some() {
        let edges = best_tree.internal_edges();
        for (u, v) in edges {
            let key = (u.min(v), u.max(v));
            let label = match (&alrt_map, &boot_map) {
                (Some(am), Some(bm)) => format!(
                    "{:.1}/{}",
                    am.get(&key).copied().unwrap_or(0.0),
                    bm.get(&key).copied().unwrap_or(0.0).round() as i32
                ),
                (Some(am), None) => format!("{:.1}", am.get(&key).copied().unwrap_or(0.0)),
                (None, Some(bm)) => format!("{}", bm.get(&key).copied().unwrap_or(0.0).round() as i32),
                (None, None) => continue,
            };
            best_tree.set_edge_support(u, v, label);
        }
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let _ = writeln!(
        log,
        "Best score found: {:.6} | Total tree length: {:.6} | Wall time: {:.4} s",
        best_lnl,
        best_tree.total_length(),
        elapsed
    );

    if !args.no_outfiles {
        let report = RunReport {
            args,
            aln: &aln,
            model: &model,
            tree: &best_tree,
            lnl: best_lnl,
            backend: &backend_info,
            elapsed_secs: elapsed,
            mf_table: mf_entries.as_deref(),
        };
        write_outputs(&report, &log)?;
    }

    if !args.quiet {
        print!("{}", log);
    }

    Ok(RunOutcome {
        tree: best_tree,
        model,
        lnl: best_lnl,
        elapsed_secs: elapsed,
        backend_label: backend_info.label,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::{parse_args, DataTypeArg, DeviceArg};
    use crate::model::{discrete_gamma_mean, ModelSpec};
    use crate::simd::{dispatch_branch_eval, dispatch_prune, SimdKind};

    const DNA_FA: &str = "\
>T1
ACGTACGTACGTAAAACCCCGGGGTTTTACGTACGTACGTACGTAAAACCCCGGGGTTTT
>T2
ACGTACGTACGTAACACCCCGGGGTTTGACGTACGTACGTACGTAACACCCCGGGGTTTG
>T3
ACGTTCGTACGTAAAACCCCGGCGTTTTACGTTCGTACGTACGTAAAACCCCGGCGTTTT
>T4
TCGTTCGTACGTAAAACTCCGGCGTTTTTCGTTCGTACGTACGTAAAACTCCGGCGTTTT
>T5
TCGTACGTACGTAAAACTCCGGGGTTTTTCGTACGTACGTACGTAAAACTCCGGGGTTTT
";

    const DNA_NWK: &str = "((T1:0.1,T2:0.15):0.05,(T3:0.12,T4:0.08):0.07,T5:0.2);";

    const AA_FA: &str = "\
>P1
ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY
>P2
ACDEFGHIKLMNPQRSTVWVACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWF
>P3
ACDEYGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSSVWYACDEFGHIKLMNPQRSTVWY
>P4
TCDEYGHIKLMNPQRSTVWYTCDEFGHIKLMNPQRSSVWYACDEFGHIKVMNPQRSTVWY
>P5
TCDEFGHIKLMNPQRSTVWYTCDEFGHIKLMNPQRSTVWYACDEFGHIKVMNPQRSTVWY
";

    const AA_NWK: &str = "((P1:0.1,P2:0.15):0.05,(P3:0.12,P4:0.08):0.07,P5:0.2);";

    #[test]
    fn test_yang_discrete_gamma() {
        let r = discrete_gamma_mean(0.5, 4);
        assert_eq!(r.len(), 4);
        let mean: f64 = r.iter().sum::<f64>() / 4.0;
        assert!((mean - 1.0).abs() < 1e-12);
        // Published Yang (1994) mean discrete Gamma(alpha=0.5, K=4): ~0.0334, 0.2519, 0.8203, 2.8944
        assert!((r[0] - 0.03338775).abs() < 1e-4, "r0={}", r[0]);
        assert!((r[3] - 2.8944).abs() < 1e-3, "r3={}", r[3]);
    }

    #[test]
    fn test_eigendecomposition_reconstruction() {
        let aln = Alignment::from_str(AA_FA, DataTypeArg::Aa).unwrap();
        for base in [
            model::BaseModel::Lg,
            model::BaseModel::Wag,
            model::BaseModel::Jtt,
            model::BaseModel::Dayhoff,
            model::BaseModel::Blosum62,
        ] {
            let spec = ModelSpec {
                base,
                freq_mode: model::FreqMode::ModelBuiltIn,
                has_invar: false,
                gamma_cats: 4,
            };
            let m = SubstModel::new(spec, &aln);
            let mut pt = vec![0.0; m.k * m.m * m.m];
            m.build_pt(0.25, &mut pt);
            // Each row i of P(t) = sum_j pt[j*M+i] must sum to 1.0
            for c in 0..m.k {
                for i in 0..m.m {
                    let mut row_sum = 0.0;
                    for j in 0..m.m {
                        row_sum += pt[c * 400 + j * 20 + i];
                    }
                    assert!(
                        (row_sum - 1.0).abs() < 1e-10,
                        "{:?} cat={} row={} sum={}",
                        base,
                        c,
                        i,
                        row_sum
                    );
                }
            }
        }
    }

    #[test]
    fn test_fixed_tree_jc_and_lg_exact_lnl() {
        // Check against black-box IQ-TREE 1.6.2 probe receipts:
        // DNA blfix JC => -178.0726
        // AA  blfix LG => -272.0833
        let dna = Alignment::from_str(DNA_FA, DataTypeArg::Dna).unwrap();
        let dtree = UnrootedTree::from_newick(DNA_NWK, &dna.names).unwrap();
        let dspec = match parse_model_request("JC", dna.seq_type).unwrap() {
            ModelRequest::Single(s) => s,
            _ => unreachable!(),
        };
        let dmodel = SubstModel::new(dspec, &dna);
        let mut deval = TreeEvaluator::new(&dna, &dmodel, DeviceArg::Cpu, None, 1).unwrap();
        let dlnl = deval.tree_lnl(&dtree, &dmodel).unwrap();
        assert!(
            (dlnl - (-178.0726)).abs() < 1e-3,
            "DNA JC blfix lnL={} expected -178.0726",
            dlnl
        );

        let aa = Alignment::from_str(AA_FA, DataTypeArg::Aa).unwrap();
        let atree = UnrootedTree::from_newick(AA_NWK, &aa.names).unwrap();
        let aspec = match parse_model_request("LG", aa.seq_type).unwrap() {
            ModelRequest::Single(s) => s,
            _ => unreachable!(),
        };
        let amodel = SubstModel::new(aspec, &aa);
        let mut aeval = TreeEvaluator::new(&aa, &amodel, DeviceArg::Cpu, None, 1).unwrap();
        let alnl = aeval.tree_lnl(&atree, &amodel).unwrap();
        assert!(
            (alnl - (-272.0833)).abs() < 1e-3,
            "AA LG blfix lnL={} expected -272.0833",
            alnl
        );
    }

    #[test]
    fn test_simd_scalar_vs_detected_parity() {
        let aa = Alignment::from_str(AA_FA, DataTypeArg::Aa).unwrap();
        let spec = match parse_model_request("LG+G4", aa.seq_type).unwrap() {
            ModelRequest::Single(s) => s,
            _ => unreachable!(),
        };
        let model = SubstModel::new(spec, &aa);
        let mut pt_l = vec![0.0; model.k * 400];
        let mut pt_r = vec![0.0; model.k * 400];
        let mut pt1 = vec![0.0; model.k * 400];
        let mut pt2 = vec![0.0; model.k * 400];
        model.build_pt(0.12, &mut pt_l);
        model.build_pt012(0.18, true, &mut pt_r, &mut pt1, &mut pt2);

        let s = aa.n_patterns;
        let mut out_sc = vec![0.0; model.k * s * 20];
        let mut exp_sc = vec![0i32; s];
        let mut out_hw = vec![0.0; model.k * s * 20];
        let mut exp_hw = vec![0i32; s];
        let hw = SimdKind::detect();

        unsafe {
            dispatch_prune(
                SimdKind::Scalar,
                20,
                4,
                s as i32,
                0,
                s as i32,
                pt_l.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                aa.tip_states[0].as_ptr(),
                aa.tip_masks[0].as_ptr(),
                pt_r.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                aa.tip_states[1].as_ptr(),
                aa.tip_masks[1].as_ptr(),
                out_sc.as_mut_ptr(),
                exp_sc.as_mut_ptr(),
            );
            dispatch_prune(
                hw,
                20,
                4,
                s as i32,
                0,
                s as i32,
                pt_l.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                aa.tip_states[0].as_ptr(),
                aa.tip_masks[0].as_ptr(),
                pt_r.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                aa.tip_states[1].as_ptr(),
                aa.tip_masks[1].as_ptr(),
                out_hw.as_mut_ptr(),
                exp_hw.as_mut_ptr(),
            );
        }
        for i in 0..out_sc.len() {
            assert!((out_sc[i] - out_hw[i]).abs() < 1e-14);
        }
        assert_eq!(exp_sc, exp_hw);

        let inv = aa.invar_likelihoods(&model.pi);
        let (mut l_sc, mut d1_sc, mut d2_sc) = (vec![0.0; s], vec![0.0; s], vec![0.0; s]);
        let (mut l_hw, mut d1_hw, mut d2_hw) = (vec![0.0; s], vec![0.0; s], vec![0.0; s]);
        unsafe {
            dispatch_branch_eval(
                SimdKind::Scalar,
                20,
                4,
                s as i32,
                0,
                s as i32,
                pt_r.as_ptr(),
                pt1.as_ptr(),
                pt2.as_ptr(),
                model.pi.as_ptr(),
                model.cat_weights.as_ptr(),
                0.0,
                inv.as_ptr(),
                out_sc.as_ptr(),
                exp_sc.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                aa.tip_states[2].as_ptr(),
                aa.tip_masks[2].as_ptr(),
                1,
                l_sc.as_mut_ptr(),
                d1_sc.as_mut_ptr(),
                d2_sc.as_mut_ptr(),
            );
            dispatch_branch_eval(
                hw,
                20,
                4,
                s as i32,
                0,
                s as i32,
                pt_r.as_ptr(),
                pt1.as_ptr(),
                pt2.as_ptr(),
                model.pi.as_ptr(),
                model.cat_weights.as_ptr(),
                0.0,
                inv.as_ptr(),
                out_hw.as_ptr(),
                exp_hw.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                aa.tip_states[2].as_ptr(),
                aa.tip_masks[2].as_ptr(),
                1,
                l_hw.as_mut_ptr(),
                d1_hw.as_mut_ptr(),
                d2_hw.as_mut_ptr(),
            );
        }
        for i in 0..s {
            assert!((l_sc[i] - l_hw[i]).abs() < 1e-13);
            assert!((d1_sc[i] - d1_hw[i]).abs() < 1e-12);
            assert!((d2_sc[i] - d2_hw[i]).abs() < 1e-11);
        }
    }

    #[test]
    fn test_phylip_and_nni_search_and_supports() {
        let phy = "5 24\n\
T1 ACGTACGTAAAA CCCCGGGGTTTT\n\
T2 ACGTACGTAACA CCCCGGGGTTTG\n\
T3 ACGTTCGTAAAA CCCCGGCGTTTT\n\
T4 TCGTTCGTAAAA CTCCGGCGTTTT\n\
T5 TCGTACGTAAAA CTCCGGGGTTTT\n";
        let aln = Alignment::from_str(phy, DataTypeArg::Auto).unwrap();
        assert_eq!(aln.n_taxa, 5);
        assert_eq!(aln.n_sites, 24);
        assert_eq!(aln.seq_type, alignment::SeqType::Dna);

        let bionj = UnrootedTree::build_bionj(&aln);
        bionj.validate().unwrap();
        let spec = match parse_model_request("GTR+G4", aln.seq_type).unwrap() {
            ModelRequest::Single(s) => s,
            _ => unreachable!(),
        };
        let mut model = SubstModel::new(spec, &aln);
        let mut eval = TreeEvaluator::new(&aln, &model, DeviceArg::Cpu, None, 1).unwrap();
        let (ml_tree, ml_lnl, cands) = search_ml_tree(
            bionj, &mut model, &mut eval, 1e-6, 100.0, 1e-4, 42, false, true,
        )
        .unwrap();
        assert!(ml_lnl.is_finite() && ml_lnl < 0.0);
        let alrt = compute_sh_alrt(&ml_tree, &model, &mut eval, 200, 1e-6, 100.0, 42).unwrap();
        assert_eq!(alrt.len(), 2);
        let boot = compute_rell_bootstrap(&aln, &ml_tree, &cands, 200, 42);
        assert_eq!(boot.len(), 2);
        assert_eq!(ml_tree.rf_distance(&ml_tree), 0);
    }

    #[test]
    fn test_fail_closed_cli_and_models() {
        let mk = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(parse_args(&mk(&["iqtree-fast", "-p", "part.nex", "-s", "a.fa"])).is_err());
        assert!(parse_args(&mk(&["iqtree-fast", "--unknown"])).is_err());
        assert!(parse_args(&mk(&["iqtree-fast", "-s", "a.fa", "-st", "CODON"])).is_err());
        assert!(parse_model_request("GTR+R4", alignment::SeqType::Dna).is_err());
        assert!(parse_model_request("LG+C60", alignment::SeqType::Aa).is_err());
        assert!(Alignment::from_str(">A\nACGT\n>B\nACGT\n", DataTypeArg::Dna).is_err());
        assert!(Alignment::from_str(">A\nACGT\n>B\nACG\n>C\nACGT\n", DataTypeArg::Dna).is_err());
    }
}
