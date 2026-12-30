use famsa_fast::params::Params;
use famsa_fast::{print_info, run_pipeline, VERSION};
use std::process;

fn print_help() {
    println!("famsa-fast {} — Clean-room Rust + C + CUDA rewrite of FAMSA 2 (v2.5.2)", VERSION);
    println!();
    println!("Usage:");
    println!("  famsa-fast [options] <input_file> [<input_file_2>] <output_file>");
    println!();
    println!("Device & info options:");
    println!("  --device <auto|cuda|cpu>  Compute backend (default: auto)");
    println!("  --gpu-id <N>              CUDA device index (default: 0)");
    println!("  --info                    Print CPU SIMD ISA and CUDA runtime status");
    println!("  --version                 Print version");
    println!();
    println!("FAMSA 2.5.2 compatible options:");
    println!("  -t <value>                Number of CPU threads (0 = half logical cores)");
    println!("  -v                        Verbose mode with per-stage timing breakdown");
    println!("  -gt <sl|slink|upgma|upgma_modified|nj|import <file>>  Guide tree method (default: sl)");
    println!("  -medoidtree               Use medoid tree heuristic");
    println!("  -medoid_seeds <value>     Number of medoid seeds k (default: 100)");
    println!("  -medoid_threshold <val>   Minimum subset size M for medoid tree (default: 2000)");
    println!("  -gt_export                Export guide tree in Newick format");
    println!("  -dist_export              Export distance matrix in CSV format");
    println!("  -square_matrix            Square distance matrix instead of lower triangle");
    println!("  -pid                      Pairwise identity instead of distance");
    println!("  -keep_duplicates          Keep duplicate sequences during alignment");
    println!("  -gz / -gz_lev <0-9>       Gzipped FASTA output");
    println!("  -trim_columns <frac>      Remove columns with < frac non-gap characters");
    println!("  -refine_mode <on|off|auto> Iterative refinement mode (default: auto, <= 1000 seqs)");
    println!("  -r <value>                Refinement iterations (default: 100)");
    println!("  -sm <MIQS|PFASUM31|PFASUM43|PFASUM60>  Scoring matrix (default: PFASUM43)");
    println!("  -dist <indel_div_lcs|indel075_div_lcs> Pairwise distance measure (default: indel075_div_lcs)");
    println!("  -go/-ge/-tgo/-tge/-gsd/-gsl/-dgr/-dgo/-dsp  Gap & scoring parameters");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        print_help();
        process::exit(1);
    }

    let params = match Params::parse(&args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{}", e);
            process::exit(1);
        }
    };

    if params.show_help {
        print_help();
        return;
    }
    if params.show_version {
        println!("famsa-fast {}", VERSION);
        return;
    }
    if params.show_info {
        print_info(params.gpu_id);
        return;
    }

    let verbose = params.verbose_mode;
    match run_pipeline(params) {
        Ok(st) => {
            if verbose {
                eprintln!("famsa-fast {}", VERSION);
                eprintln!("Backend: {}", st.backend_label);
                eprintln!("stage1.mst_backend={}", st.stage1_backend);
                if let Some(ref reason) = st.stage1_fallback_reason {
                    eprintln!("stage1.mst_fallback_reason={}", reason);
                }
                eprintln!("stage2.aln_backend={}", st.stage2_backend);
                if st.stage2_gpu_waves > 0 || st.stage2_cpu_waves > 0 || st.stage2_gpu_fallbacks > 0 {
                    eprintln!("stage2.gpu_waves={}", st.stage2_gpu_waves);
                    eprintln!("stage2.cpu_waves={}", st.stage2_cpu_waves);
                    eprintln!("stage2.gpu_fallbacks={}", st.stage2_gpu_fallbacks);
                }
                eprintln!();
                eprintln!("Statistics:");
                eprintln!("alignment.length={}", st.alignment_length);
                eprintln!("input.n_duplicates={}", st.n_duplicates);
                eprintln!("input.n_sequences={}", st.n_sequences);
                if let Some(w) = st.mst_total_weight {
                    eprintln!("mst.total_weight={:.12}", w);
                }
                eprintln!("time.alignment={:.6}", st.time_alignment);
                eprintln!("time.refinement={:.6}", st.time_refinement);
                eprintln!("time.save={:.6}", st.time_save);
                eprintln!("time.sort={:.6}", st.time_sort);
                eprintln!("time.total={:.6}", st.time_total);
                eprintln!("time.tree_build={:.6}", st.time_tree_build);
                eprintln!("time.tree_store={:.6}", st.time_tree_store);
            }
        }
        Err(e) => {
            eprintln!("{}", e);
            process::exit(1);
        }
    }
}
