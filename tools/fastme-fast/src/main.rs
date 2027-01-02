//! fastme-fast: Clean-room SIMD + Rayon pure-Rust drop-in replacement for FastME 2.1.5.

mod bootstrap;
mod builders;
mod cli;
mod dna_dist;
mod io;
mod nni;
mod prot_dist;
mod prot_models;
mod simd;
mod spr;
mod tree;

use std::fs;
use std::io::{BufWriter, Write};
use std::process;
use std::time::Instant;

use rayon::prelude::*;

use crate::bootstrap::{infer_tree_from_matrix, run_bootstrap};
use crate::cli::{help_string, parse_args, version_string, CliAction, DataType, Options};
use crate::dna_dist::compute_dna_distance_matrix;
use crate::io::{
    open_out_file, parse_alignments, parse_distance_matrices, parse_newick_trees,
    write_distance_matrix, write_info_file, DistanceMatrix,
};
use crate::prot_dist::compute_protein_distance_matrix;
use crate::tree::Tree;

fn main() {
    let action = match parse_args(std::env::args()) {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("Error: {}", msg);
            process::exit(1);
        }
    };

    match action {
        CliAction::PrintHelp => {
            print!("{}", help_string());
        }
        CliAction::PrintVersion => {
            println!("{}", version_string());
        }
        CliAction::Run(opts) => {
            if let Err(msg) = run(opts) {
                eprintln!("Error: {}", msg);
                process::exit(1);
            }
        }
    }
}

fn configure_threads(threads: Option<usize>) -> Result<(), String> {
    if let Some(t) = threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build_global()
            .map_err(|e| format!("Failed configuring thread pool ({} threads): {}", t, e))?;
    }
    Ok(())
}

/// Only native NJ-family trees can discard the initial distances immediately.
fn infer_consuming_matrix(
    dm: DistanceMatrix,
    opts: &Options,
    user_tree: Option<&Tree>,
) -> (Tree, String) {
    use crate::builders::{build_nj_family, NjKind};
    use crate::cli::{BranchMode, NniMode, TreeMethod};

    if user_tree.is_none() && opts.nni == NniMode::None && !opts.spr
        && opts.branch_mode == BranchMode::None
    {
        let kind = match opts.method {
            TreeMethod::BioNj => NjKind::BioNj,
            TreeMethod::Nj => NjKind::Nj,
            TreeMethod::Unj => NjKind::Unj,
            TreeMethod::TaxAddBalMe | TreeMethod::TaxAddOlsMe => {
                return infer_tree_from_matrix(&dm, opts, user_tree);
            }
        };
        return (build_nj_family(dm, kind), String::new());
    }
    infer_tree_from_matrix(&dm, opts, user_tree)
}

fn format_inferred_tree(tree: Tree, opts: &Options) -> String {
    use crate::cli::{BranchMode, NniMode, TreeMethod};
    if opts.method == TreeMethod::BioNj && opts.user_tree.is_none()
        && opts.nni == NniMode::None && !opts.spr && opts.bootstrap == 0
        && opts.branch_mode == BranchMode::None
        && std::env::var("FASTBIO_FASTME_BIONJ_ORDER").as_deref() == Ok("1")
    {
        // Stock writes a blank line after each complete Newick record.
        // The output writer supplies the second newline.
        let mut record = tree.into_bionj_newick(opts.precision);
        record.push('\n');
        record
    } else {
        tree.to_newick(opts.precision, false)
    }
}

fn run(opts: Options) -> Result<(), String> {
    let t_start = Instant::now();
    configure_threads(opts.threads)?;

    let input_content = fs::read_to_string(&opts.input_data).map_err(|e| {
        format!(
            "Cannot read input file '{}': {}",
            opts.input_data.display(),
            e
        )
    })?;
    if input_content.trim().is_empty() {
        return Err(format!("Input file '{}' is empty.", opts.input_data.display()));
    }

    let user_newicks = match &opts.user_tree {
        Some(path) => {
            let txt = fs::read_to_string(path)
                .map_err(|e| format!("Cannot read user tree '{}': {}", path.display(), e))?;
            Some(parse_newick_trees(&txt)?)
        }
        None => None,
    };

    let mut out_trees: Vec<String> = Vec::with_capacity(opts.datasets);
    let mut out_boot_trees: Vec<String> = Vec::new();
    let mut out_matrices: Vec<DistanceMatrix> = Vec::new();
    let mut dataset_logs: Vec<String> = Vec::with_capacity(opts.datasets);

    match opts.data_type {
        DataType::Matrix => {
            let matrices = parse_distance_matrices(&input_content, opts.datasets)?;
            drop(input_content);
            // Parallelize across multiple datasets when datasets > 1 and no inner parallelism needed
            if matrices.len() > 1 && matrices[0].n() < 256 {
                let results: Result<Vec<(String, String)>, String> = matrices
                    .into_par_iter()
                    .enumerate()
                    .map(|(idx, dm)| {
                        let ut = match &user_newicks {
                            Some(uts) => {
                                let nwk = &uts[idx.min(uts.len() - 1)];
                                Some(Tree::from_newick(nwk, &dm.names)?)
                            }
                            None => None,
                        };
                        let (tree, log) = infer_consuming_matrix(dm, &opts, ut.as_ref());
                        Ok((format_inferred_tree(tree, &opts), log))
                    })
                    .collect();
                for (nwk, log) in results? {
                    out_trees.push(nwk);
                    dataset_logs.push(log);
                }
            } else {
                for (idx, dm) in matrices.into_iter().enumerate() {
                    let ut = match &user_newicks {
                        Some(uts) => {
                            let nwk = &uts[idx.min(uts.len() - 1)];
                            Some(Tree::from_newick(nwk, &dm.names)?)
                        }
                        None => None,
                    };
                    let (tree, log) = infer_consuming_matrix(dm, &opts, ut.as_ref());
                    out_trees.push(format_inferred_tree(tree, &opts));
                    dataset_logs.push(log);
                }
            }
        }
        DataType::Dna(_) | DataType::Protein(_) => {
            let alns = parse_alignments(&input_content, opts.datasets)?;
            drop(input_content);
            for (idx, aln) in alns.iter().enumerate() {
                let dm = match opts.data_type {
                    DataType::Dna(model) => compute_dna_distance_matrix(
                        aln, model, opts.gamma_alpha, opts.remove_gap,
                    ),
                    DataType::Protein(model) => compute_protein_distance_matrix(
                        aln, model, opts.gamma_alpha, opts.remove_gap, opts.empirical_freqs,
                    ),
                    DataType::Matrix => unreachable!(),
                };
                if opts.matrix_only {
                    out_matrices.push(dm);
                    dataset_logs.push(String::new());
                    continue;
                }
                let ut = match &user_newicks {
                    Some(uts) => {
                        let nwk = &uts[idx.min(uts.len() - 1)];
                        Some(Tree::from_newick(nwk, &dm.names)?)
                    }
                    None => None,
                };
                let (mut tree, log) = if opts.output_matrix.is_some() {
                    let result = infer_tree_from_matrix(&dm, &opts, ut.as_ref());
                    out_matrices.push(dm);
                    result
                } else {
                    infer_consuming_matrix(dm, &opts, ut.as_ref())
                };
                if opts.bootstrap > 0 {
                    let boots = run_bootstrap(aln, &mut tree, &opts, ut.as_ref());
                    out_boot_trees.extend(boots);
                    out_trees.push(tree.to_newick(opts.precision, true));
                } else {
                    out_trees.push(format_inferred_tree(tree, &opts));
                }
                dataset_logs.push(log);
            }
        }
    }

    // Write output matrix(ces)
    if let Some(ref mat_path) = opts.output_matrix {
        for (i, mat) in out_matrices.iter().enumerate() {
            write_distance_matrix(mat_path, mat, opts.precision, opts.append || i > 0)?;
        }
    }

    // Write output tree(s)
    if !opts.matrix_only {
        let file = open_out_file(&opts.output_tree, opts.append)?;
        let mut w = BufWriter::new(file);
        for nwk in &out_trees {
            writeln!(w, "{}", nwk).map_err(|e| {
                format!(
                    "Failed writing output tree '{}': {}",
                    opts.output_tree.display(),
                    e
                )
            })?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    // Write bootstrap trees (-B)
    if opts.bootstrap > 0 {
        if let Some(ref boot_path) = opts.output_boot {
            let file = open_out_file(boot_path, opts.append)?;
            let mut w = BufWriter::new(file);
            for nwk in &out_boot_trees {
                writeln!(w, "{}", nwk).map_err(|e| {
                    format!(
                        "Failed writing bootstrap trees '{}': {}",
                        boot_path.display(),
                        e
                    )
                })?;
            }
            w.flush().map_err(|e| e.to_string())?;
        }
    }

    // Write info file (-I)
    write_info_file(&opts.output_info, &opts, &dataset_logs, opts.append)?;

    if opts.verbose > 0 {
        let secs = t_start.elapsed().as_secs_f64();
        eprintln!("fastme-fast: finished in {:.3}s", secs);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builders::{
        build_bionj, build_nj, build_taxadd_balme, build_taxadd_olsme, build_unj,
    };
    use crate::cli::{DnaModel, ProteinModel};
    use crate::io::{parse_alignments, parse_distance_matrices};
    use crate::nni::run_nni;
    use crate::spr::run_spr_balme;

    fn sample_dist_matrix() -> DistanceMatrix {
        let text = "\
5
TaxA  0.0 0.1 0.3 0.4 0.5
TaxB  0.1 0.0 0.25 0.35 0.45
TaxC  0.3 0.25 0.0 0.2 0.4
TaxD  0.4 0.35 0.2 0.0 0.3
TaxE  0.5 0.45 0.4 0.3 0.0
";
        parse_distance_matrices(text, 1).unwrap().pop().unwrap()
    }

    #[test]
    fn stock_order_recovers_surviving_slots_and_final_root() {
        let mut tree = Tree::with_leaves(["A", "B", "C", "D", "E"].map(String::from).to_vec());
        for (u, v) in [(5, 0), (5, 2), (6, 3), (6, 4), (7, 6), (7, 5), (7, 1)] {
            tree.add_edge(u, v, 1.0);
        }
        assert_eq!(tree.into_bionj_newick(1), "((B:1.0,(C:1.0,A:1.0):1.0):1.0,D:1.0,E:1.0);");
    }

    #[test]
    fn consuming_matrix_matches_borrowed_inference() {
        let dm = sample_dist_matrix();
        let pair = parse_distance_matrices("2\nA 0 0.125\nB 0.125 0\n", 1)
            .unwrap().pop().unwrap();
        let start = build_nj(&dm);
        let CliAction::Run(mut opts) = parse_args(
            ["fastme-fast", "-i", "test.phy"].map(String::from),
        ).unwrap() else { panic!("expected options") };
        let check = |dm: &DistanceMatrix, opts: &Options, ut: Option<&Tree>| {
            let (expected, log) = infer_tree_from_matrix(dm, opts, ut);
            let (actual, actual_log) = infer_consuming_matrix(dm.clone(), opts, ut);
            assert_eq!(actual_log, log);
            assert_eq!(actual.names, expected.names);
            assert_eq!(actual.edges.len(), expected.edges.len());
            for (a, b) in actual.edges.iter().zip(&expected.edges) {
                assert_eq!(
                    (a.u, a.v, a.length.to_bits(), a.support),
                    (b.u, b.v, b.length.to_bits(), b.support),
                );
            }
        };
        for method in [cli::TreeMethod::BioNj, cli::TreeMethod::Nj, cli::TreeMethod::Unj] {
            opts.method = method;
            check(&pair, &opts, None);
            check(&dm, &opts, None);
            check(&dm, &opts, Some(&start));
        }
        opts.branch_mode = cli::BranchMode::Ols;
        check(&dm, &opts, None);
        opts.branch_mode = cli::BranchMode::None;
        opts.nni = cli::NniMode::BalMe;
        check(&dm, &opts, None);
        opts.nni = cli::NniMode::None;
        opts.spr = true;
        check(&dm, &opts, None);
    }

    /// Direct Pauplin (2000) BME tree length `sum_{i<j} 2^{1 - p_ij} d_ij` via BFS on tree.
    fn direct_pauplin_bme(tree: &Tree, dm: &DistanceMatrix) -> f64 {
        let n = tree.n_leaves;
        let n_nodes = tree.deg.len();
        let mut total = 0.0;
        let mut dist = vec![0i32; n_nodes];
        let mut q = Vec::with_capacity(n_nodes);
        for i in 0..n {
            dist.fill(-1);
            dist[i] = 0;
            q.clear();
            q.push(i);
            let mut head = 0;
            while head < q.len() {
                let u = q[head];
                head += 1;
                for k in 0..(tree.deg[u] as usize) {
                    let v = tree.adj[u][k].to;
                    if dist[v] == -1 {
                        dist[v] = dist[u] + 1;
                        q.push(v);
                    }
                }
            }
            for (j, &p_ij) in dist.iter().enumerate().take(n).skip(i + 1) {
                total += 2.0f64.powi(1 - p_ij) * dm.get(i, j);
            }
        }
        total
    }

    #[test]
    fn balls_equals_pauplin_bme_exact() {
        let dm = sample_dist_matrix();
        let mut t = build_bionj(&dm);
        let l_balls = t.assign_balls_lengths(&dm);
        let l_pauplin = direct_pauplin_bme(&t, &dm);
        assert!(
            (l_balls - l_pauplin).abs() < 1e-12,
            "balls={} vs pauplin={}",
            l_balls,
            l_pauplin
        );
    }

    #[test]
    fn bionj_nj_unj_taxadd_match_exact_lengths() {
        let dm = sample_dist_matrix();
        let mut t_bionj = build_bionj(&dm);
        assert!((t_bionj.total_length() - 0.70).abs() < 1e-12, "bionj={}", t_bionj.total_length());
        let l_bal = t_bionj.assign_balls_lengths(&dm);
        let l_ols = t_bionj.assign_ols_lengths(&dm);
        assert!((l_bal - 0.70).abs() < 1e-12, "l_bal={}", l_bal);
        assert!((l_ols - 0.70).abs() < 1e-12, "l_ols={}", l_ols);

        let t_nj = build_nj(&dm);
        assert_eq!(t_nj.edges.len(), 7);
        assert!((t_nj.total_length() - 0.70).abs() < 1e-12);
        let t_unj = build_unj(&dm);
        assert_eq!(t_unj.edges.len(), 7);
        assert!((t_unj.total_length() - 0.70).abs() < 1e-12);
        let t_tb = build_taxadd_balme(&dm);
        assert!((t_tb.total_length() - 0.70).abs() < 1e-12);
        let t_to = build_taxadd_olsme(&dm);
        assert!((t_to.total_length() - 0.70).abs() < 1e-12);
    }

    #[test]
    fn spr_and_nni_strictly_reduce_or_preserve_bme_length() {
        // 12-taxon noisy non-additive matrix
        let n = 12usize;
        let mut data = vec![0.0f64; n * n];
        let mut s = 123456789u64;
        let mut next_f = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 33) as f64) / ((1u64 << 31) as f64)
        };
        let pts: Vec<[f64; 3]> = (0..n).map(|_| [next_f(), next_f(), next_f()]).collect();
        for i in 0..n {
            for j in (i + 1)..n {
                let dx = pts[i][0] - pts[j][0];
                let dy = pts[i][1] - pts[j][1];
                let dz = pts[i][2] - pts[j][2];
                let d = (dx * dx + dy * dy + dz * dz).sqrt() + 0.3 * next_f();
                data[i * n + j] = d;
                data[j * n + i] = d;
            }
        }
        let dm = DistanceMatrix {
            names: (0..n).map(|i| format!("T{:02}", i + 1)).collect(),
            data,
        };

        let mut t1 = build_bionj(&dm);
        let l0 = t1.assign_balls_lengths(&dm);
        assert!((l0 - direct_pauplin_bme(&t1, &dm)).abs() < 1e-11);

        let mut t_nni = t1.clone();
        let rep_nni = run_nni(&mut t_nni, &dm, true);
        assert!(rep_nni.final_length <= l0 + 1e-12);
        assert!((rep_nni.final_length - direct_pauplin_bme(&t_nni, &dm)).abs() < 1e-11);

        let mut t_spr = t1.clone();
        let rep_spr = run_spr_balme(&mut t_spr, &dm);
        assert!(rep_spr.final_length <= rep_nni.final_length + 1e-10);
        assert!((rep_spr.final_length - direct_pauplin_bme(&t_spr, &dm)).abs() < 1e-11);
    }

    #[test]
    fn dna_and_protein_models_smoke() {
        let dna_phy = "\
 4 40
A1        AAAAAAAAAACCCCCCCCCCGGGGGGGGGGTTTTTTTTTT
A2        AAAAAAAAAACCCCCCCCCCGGGGGGGGGGTTTTTTTTTC
A3        AAAAAAAAAGCCCCCCCCCCGGGGGGGGGGTTTTTTTTTT
A4        AAAAAAAAAACCCCCCCCCCGGGGGGGGGGTTTTTTTTCC
";
        let aln = parse_alignments(dna_phy, 1).unwrap().pop().unwrap();
        for m in [
            DnaModel::PDist,
            DnaModel::RySym,
            DnaModel::Ry,
            DnaModel::Jc69,
            DnaModel::K2p,
            DnaModel::F81,
            DnaModel::F84,
            DnaModel::Tn93,
            DnaModel::LogDet,
        ] {
            let dm = compute_dna_distance_matrix(&aln, m, None, false);
            assert_eq!(dm.n(), 4);
            assert!(dm.get(0, 1).is_finite());
        }

        let prot_phy = "\
 4 20
P1        ACDEFGHIKLMNPQRSTVWY
P2        ACDEFGHIKLMNPQRSTVWV
P3        ACDEFGHIKLMNPDRSTVWY
P4        ACDEFWHIKLMNPQRSTVWY
";
        let paln = parse_alignments(prot_phy, 1).unwrap().pop().unwrap();
        for m in [
            ProteinModel::PDist,
            ProteinModel::F81,
            ProteinModel::Lg,
            ProteinModel::Wag,
            ProteinModel::Jtt,
            ProteinModel::Dayhoff,
            ProteinModel::DcMut,
            ProteinModel::CpRev,
            ProteinModel::MtRev,
            ProteinModel::RtRev,
            ProteinModel::HivB,
            ProteinModel::HivW,
            ProteinModel::Flu,
            ProteinModel::ScoreDist,
        ] {
            let dm = compute_protein_distance_matrix(&paln, m, Some(0.5), false, false);
            assert_eq!(dm.n(), 4);
            assert!(dm.get(0, 1) > 0.0 && dm.get(0, 1).is_finite());
        }
    }

    #[test]
    fn triangular_matrices_and_user_tree_parse() {
        let lower = "\
4
A
B 0.1
C 0.3 0.25
D 0.4 0.35 0.2
";
        let dm = parse_distance_matrices(lower, 1).unwrap().pop().unwrap();
        assert!((dm.get(2, 1) - 0.25).abs() < 1e-12);
        assert!((dm.get(0, 3) - 0.4).abs() < 1e-12);

        let upper = "\
4
A 0.1 0.3 0.4
B 0.25 0.35
C 0.2
D
";
        let dm2 = parse_distance_matrices(upper, 1).unwrap().pop().unwrap();
        assert!((dm2.get(2, 1) - 0.25).abs() < 1e-12);
        assert!((dm2.get(0, 3) - 0.4).abs() < 1e-12);

        let nwk = parse_newick_trees("((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6);")
            .unwrap()
            .pop()
            .unwrap();
        let mut t = Tree::from_newick(&nwk, &dm.names).unwrap();
        assert_eq!(t.n_leaves, 4);
        assert_eq!(t.edges.len(), 5);
        let l = t.assign_balls_lengths(&dm);
        assert!(l.is_finite());
    }

    #[test]
    fn cli_fail_fast_and_aliases() {
        assert!(parse_args(["fastme-fast".to_string()]).is_err());
        assert!(parse_args(["fastme-fast".into(), "-i".into(), "x.phy".into(), "-Z".into()]).is_err());
        assert!(parse_args(["fastme-fast".into(), "-i".into(), "x.phy".into(), "-dQ".into()]).is_err());
        assert!(parse_args(["fastme-fast".into(), "-i".into(), "x.phy".into(), "-d4".into(), "-g-0.5".into()]).is_err());
        assert!(parse_args(["fastme-fast".into(), "-i".into(), "x.phy".into(), "-D".into(), "0".into()]).is_err());
        assert!(parse_args(["fastme-fast".into(), "-i".into(), "x.phy".into(), "-c".into()]).is_err());

        // Check valid FastME 2.1.5 & 2.1.6 aliases
        let act = parse_args([
            "fastme-fast".into(),
            "-i".into(),
            "in.phy".into(),
            "-P".into(),
            "WAG".into(),
            "-g".into(),
            "0.5".into(),
            "-m".into(),
            "B".into(),
            "-nO".into(),
            "-s".into(),
            "-T".into(),
            "4".into(),
        ])
        .unwrap();
        match act {
            CliAction::Run(o) => {
                assert_eq!(o.data_type, DataType::Protein(ProteinModel::Wag));
                assert_eq!(o.gamma_alpha, Some(0.5));
                assert_eq!(o.method, cli::TreeMethod::TaxAddBalMe);
                assert_eq!(o.nni, cli::NniMode::OlsMe);
                assert!(o.spr);
                assert_eq!(o.threads, Some(4));
            }
            _ => panic!("expected Run"),
        }
    }

    #[test]
    fn bootstrap_deterministic_and_fasta_interleaved_parse() {
        let fasta = ">T1\nACGTACGTACGTACGTACGTACGTACGTACGT\n>T2\nACGTACGTACGTACGTACGTACGTACGTACGC\n>T3\nTCGTACGTCCGTACGTACGTACGTACGTACGT\n>T4\nTTGTACGTACGTACGGACGTACGTACGTACGT\n";
        let aln = parse_alignments(fasta, 1).unwrap().pop().unwrap();
        assert_eq!(aln.n_taxa(), 4);
        assert_eq!(aln.seq_len, 32);

        let interleaved = "\
 4 20
T1        ACGTACGTAC
T2        ACGTACGTAT
T3        TCGTACGTAC
T4        TTGTACGTAC

GTACGTACGT
GTACGTACGT
GTCCGTACGT
GTACGGACGT
";
        let aln2 = parse_alignments(interleaved, 1).unwrap().pop().unwrap();
        assert_eq!(aln2.n_taxa(), 4);
        assert_eq!(aln2.seq_len, 20);
        assert_eq!(aln2.seqs[0], b"ACGTACGTACGTACGTACGT");

        let act = parse_args([
            "fastme-fast".into(),
            "-i".into(),
            "dummy.phy".into(),
            "-d4".into(),
            "-b".into(),
            "8".into(),
            "-z".into(),
            "123".into(),
        ])
        .unwrap();
        let opts = match act {
            CliAction::Run(o) => o,
            _ => panic!("expected Run"),
        };
        let dm = compute_dna_distance_matrix(&aln, DnaModel::F84, None, false);
        let (mut t1, _) = infer_tree_from_matrix(&dm, &opts, None);
        let (mut t2, _) = infer_tree_from_matrix(&dm, &opts, None);
        let b1 = run_bootstrap(&aln, &mut t1, &opts, None);
        let b2 = run_bootstrap(&aln, &mut t2, &opts, None);
        assert_eq!(b1, b2);
        assert_eq!(t1.to_newick(6, true), t2.to_newick(6, true));
    }

    #[test]
    fn reg_16a_nni_olsme_matches_exact_ols_length_40_taxa() {
        // 40-taxon noisy matrix where NNI_OLSME performs multiple swaps including leaf-0-side swaps
        let n = 40usize;
        let mut s = 42u64;
        let mut next_f = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f64) / ((1u64 << 31) as f64)
        };
        let pts: Vec<[f64; 4]> = (0..n)
            .map(|_| [next_f(), next_f(), next_f(), next_f()])
            .collect();
        let mut data = vec![0.0f64; n * n];
        for i in 0..n {
            for j in (i + 1)..n {
                let d = ((pts[i][0] - pts[j][0]).powi(2)
                    + (pts[i][1] - pts[j][1]).powi(2)
                    + (pts[i][2] - pts[j][2]).powi(2)
                    + (pts[i][3] - pts[j][3]).powi(2))
                .sqrt()
                    + 0.35 * next_f();
                data[i * n + j] = d;
                data[j * n + i] = d;
            }
        }
        let dm = DistanceMatrix {
            names: (0..n).map(|i| format!("T{:02}", i + 1)).collect(),
            data,
        };
        let mut t = build_bionj(&dm);
        let rep = run_nni(&mut t, &dm, false);
        assert!(rep.moves >= 3, "expected multiple OLS NNI moves, got {}", rep.moves);
        // Recompute OLS from scratch and verify exact match with maintained workspace!
        let mut t_chk = t.clone();
        let exact_ols = t_chk.assign_ols_lengths(&dm);
        assert!(
            (rep.final_length - exact_ols).abs() < 1e-10,
            "maintained={} vs recomputed={}",
            rep.final_length,
            exact_ols
        );
        // Verify local optimality: running NNI_OLSME again performs 0 swaps!
        let rep2 = run_nni(&mut t_chk, &dm, false);
        assert_eq!(rep2.moves, 0, "tree was not OLS NNI locally optimal");
    }

    #[test]
    fn reg_16b_global_freqs_with_gaps_and_ambig() {
        // S3 has 4 gaps/N: changes global pi = count / (N*L), affecting clean pair d(S1, S2)
        let phy_gap = "\
 3 40
S1        AAAAAAAAAAAAAAAAAAAACCCCCGGGGGTTTTTTTTTT
S2        AAAAAAAAAAAAAAAAAAAACCCCCGGGGGTTTTTTTTTC
S3        AAAAAAAAAAAAAAAA----CCCCCGGGGGTTTTTTTTTT
";
        let aln_g = parse_alignments(phy_gap, 1).unwrap().pop().unwrap();
        let d_f81 = compute_dna_distance_matrix(&aln_g, DnaModel::F81, None, false);
        let d_f84 = compute_dna_distance_matrix(&aln_g, DnaModel::F84, None, false);
        let d_tn93 = compute_dna_distance_matrix(&aln_g, DnaModel::Tn93, None, false);
        assert!((d_f81.get(0, 1) - 0.025463857201).abs() < 1e-10);
        assert!((d_f84.get(0, 1) - 0.025887102034).abs() < 1e-10);
        assert!((d_tn93.get(0, 1) - 0.027016573768).abs() < 1e-10);

        // Protein -W -e with 4 gaps in P3 adds n_gap/20 to each AA
        let prot_gap = "\
 3 40
P1        ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY
P2        ACDEFGHIKLMNPQRSTVWVACDEFGHIKLMNPQRSTVWY
P3        ACDEFGHIKLMNPQRS----ACDEFGHIKLMNPQRSTVWY
";
        let paln = parse_alignments(prot_gap, 1).unwrap().pop().unwrap();
        let dm_w = compute_protein_distance_matrix(&paln, ProteinModel::Wag, None, false, true);
        assert!((dm_w.get(0, 1) - 0.025863641676).abs() < 1e-7);
    }

    #[test]
    fn reg_16c_logdet_gapfree_and_gapped() {
        let phy = "\
 3 40
S1        AAAAAAAAAACCCCCCCCCCGGGGGGGGGGTTTTTTTTTT
S2        AAAAAAAACCCCCCCCCCAAGGGGGGGGGGTTTTTTTTTT
S3        AAAAAAAA--CCCCCCCCCCGGGGGGGGGGTTTTTTTTTT
";
        let aln = parse_alignments(phy, 1).unwrap().pop().unwrap();
        let dm = compute_dna_distance_matrix(&aln, DnaModel::LogDet, None, false);
        assert!((dm.get(0, 1) - 1.278738671311).abs() < 1e-10);
        assert!((dm.get(0, 2) - 1.020813013808).abs() < 1e-10);
    }

    #[test]
    fn reg_16d_dna_saturation_cap_5_0() {
        let phy = "\
 2 100
S1        AAAAAAAAAAAAAAAAAAAAAAAAACCCCCCCCCCCCCCCCCCCCCCCCCGGGGGGGGGGGGGGGGGGGGGGGGGTTTTTTTTTTTTTTTTTTTTTTTTT
S2        CCCCCCCCCCCCCCCCCCCCCCCCCGGGGGGGGGGGGGGGGGGGGGGGGGTTTTTTTTTTTTTTTTTTTTTTTTTAAAAAAAAAAAAAAAAAAAAAAAAA
";
        let aln = parse_alignments(phy, 1).unwrap().pop().unwrap();
        for m in [
            DnaModel::RySym,
            DnaModel::Ry,
            DnaModel::Jc69,
            DnaModel::K2p,
            DnaModel::F81,
            DnaModel::F84,
            DnaModel::Tn93,
            DnaModel::LogDet,
        ] {
            let dm = compute_dna_distance_matrix(&aln, m, Some(0.5), false);
            assert!(
                (dm.get(0, 1) - 5.0).abs() < 1e-12,
                "model {:?} expected 5.0 cap, got {}",
                m,
                dm.get(0, 1)
            );
        }
    }

    #[test]
    fn reg_16e_protein_pdist_and_f81_single_sided_gap_and_x() {
        let phy = "\
 4 10
S1        AAAAAAAAAA
S2        AAAA-AAAAA
S3        AAAAXAAAAA
S4        CCCCCCCCCC
";
        let aln = parse_alignments(phy, 1).unwrap().pop().unwrap();
        for rm in [false, true] {
            let dp = compute_protein_distance_matrix(&aln, ProteinModel::PDist, None, rm, false);
            assert!((dp.get(0, 1) - 0.1).abs() < 1e-12);
            assert!((dp.get(0, 2) - 0.1).abs() < 1e-12);
            assert!((dp.get(1, 2) - 0.0).abs() < 1e-12);
        }

        let phy3 = "\
 3 10
S1        AAAAAAAAAA
S2        AAAA-AAAAA
S3        CCCCCCCCCC
";
        let aln3 = parse_alignments(phy3, 1).unwrap().pop().unwrap();
        for rm in [false, true] {
            let df = compute_protein_distance_matrix(&aln3, ProteinModel::F81, None, rm, false);
            assert!((df.get(0, 1) - 0.111909631659).abs() < 1e-9);
        }
    }
}
