mod cli;
mod em;
mod index;
mod io;
mod kmer;
mod output;
mod pseudo;
mod simd;

use crate::cli::{parse_args, print_usage, Command, KALLISTO_VERSION};
use crate::em::run_quantification_and_write_bootstraps;
use crate::index::{build_index, inspect_index, KallistoIndex};
use crate::output::{write_pseudo_outputs, write_quant_outputs};
use crate::pseudo::run_pseudoalignment;
use std::process::ExitCode;

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let cmd = parse_args(&args)?;

    match cmd {
        Command::Version => {
            println!("kallisto, version {}", KALLISTO_VERSION);
        }
        Command::Cite => {
            println!(
                "When using this program in your research, please cite\n\n  \
                 Bray, N. L., Pimentel, H., Melsted, P. & Pachter, L.\n  \
                 Near-optimal probabilistic RNA-seq quantification,\n  \
                 Nature Biotechnology 34, 525-527(2016), doi:10.1038/nbt.3519"
            );
        }
        Command::Help => {
            print_usage();
        }
        Command::Index(idx_args) => {
            let idx = build_index(&idx_args).map_err(|e| format!("Index build failed: {}", e))?;
            idx.save(&idx_args.index_path)
                .map_err(|e| format!("Failed to write index: {}", e))?;
        }
        Command::Inspect(ins_args) => {
            let idx = KallistoIndex::load(&ins_args.index_path)
                .map_err(|e| format!("Failed to load index: {}", e))?;
            inspect_index(&idx, ins_args.gfa_path.as_deref())
                .map_err(|e| format!("Inspect failed: {}", e))?;
        }
        Command::Quant(q_args) => {
            if q_args.single {
                eprintln!(
                    "[quant] fragment length distribution is truncated gaussian with mean = {}, sd = {}",
                    q_args.fragment_length.unwrap_or(200.0),
                    q_args.sd.unwrap_or(20.0)
                );
            } else {
                eprintln!("[quant] fragment length distribution will be estimated from the data");
            }
            let idx = KallistoIndex::load(&q_args.index_path)
                .map_err(|e| format!("Failed to load index: {}", e))?;
            eprintln!("[index] k-mer length: {}", idx.k);
            eprintln!("[index] number of targets: {}", idx.num_targets());
            eprintln!("[index] number of k-mers: {}", idx.num_kmers);
            eprintln!("[index] number of equivalence classes: {}", idx.num_ecs());
            eprintln!("[simd ] active backend: {}", simd::simd_name());
            if q_args.single {
                eprintln!("[quant] running in single-end mode");
            } else {
                eprintln!("[quant] running in paired-end mode");
            }
            if q_args.pseudobam {
                eprintln!("[quant] warning: --pseudobam is ignored in this build");
            }
            let _ = q_args.plaintext;

            let se_fl_bound = if q_args.single {
                q_args.fragment_length.map(|v| v.floor() as i64)
            } else {
                None
            };

            let pseudo = run_pseudoalignment(
                &idx,
                &q_args.fastq_files,
                q_args.single,
                se_fl_bound,
                q_args.strand,
                q_args.bias,
                q_args.threads,
            )
            .map_err(|e| format!("Pseudoalignment failed: {}", e))?;

            eprintln!(
                "[quant] processed {} reads, {} reads pseudoaligned",
                pseudo.n_processed, pseudo.n_pseudoaligned
            );

            let em_res = run_quantification_and_write_bootstraps(
                &idx,
                &pseudo,
                q_args.single,
                q_args.fragment_length,
                q_args.sd,
                q_args.bias,
                q_args.bootstrap_samples,
                q_args.seed,
                q_args.threads,
                &q_args.output_dir,
            )
            .map_err(|e| format!("Quantification failed: {}", e))?;

            if !q_args.single {
                eprintln!(
                    "[quant] estimated average fragment length: {:.3}",
                    em_res.mean_fl
                );
            }
            eprintln!(
                "[   em] the Expectation-Maximization algorithm ran for {} rounds",
                em_res.rounds
            );

            write_quant_outputs(
                &q_args.output_dir,
                &idx,
                &pseudo,
                &em_res,
                q_args.bootstrap_samples,
                &q_args.raw_call,
            )
            .map_err(|e| format!("Failed to write quantification output: {}", e))?;
        }
        Command::Pseudo(p_args) => {
            let idx = KallistoIndex::load(&p_args.index_path)
                .map_err(|e| format!("Failed to load index: {}", e))?;
            eprintln!("[index] k-mer length: {}", idx.k);
            eprintln!("[index] number of targets: {}", idx.num_targets());
            eprintln!("[index] number of k-mers: {}", idx.num_kmers);
            eprintln!("[index] number of equivalence classes: {}", idx.num_ecs());
            eprintln!("[simd ] active backend: {}", simd::simd_name());
            if p_args.single {
                eprintln!("[quant] running in single-end mode");
            } else {
                eprintln!("[quant] running in paired-end mode");
            }

            let se_fl_bound = if p_args.single {
                p_args._fragment_length.map(|v| v.floor() as i64)
            } else {
                None
            };

            let pseudo = run_pseudoalignment(
                &idx,
                &p_args.fastq_files,
                p_args.single,
                se_fl_bound,
                p_args.strand,
                false,
                p_args.threads,
            )
            .map_err(|e| format!("Pseudoalignment failed: {}", e))?;

            eprintln!(
                "[quant] processed {} reads, {} reads pseudoaligned",
                pseudo.n_processed, pseudo.n_pseudoaligned
            );

            write_pseudo_outputs(&p_args.output_dir, &idx, &pseudo, &p_args.raw_call)
                .map_err(|e| format!("Failed to write pseudo output: {}", e))?;
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            if !msg.is_empty() {
                eprintln!("{}", msg);
            }
            ExitCode::FAILURE
        }
    }
}
