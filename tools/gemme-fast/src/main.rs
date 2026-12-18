use std::env;
use std::path::{Path, PathBuf};
use std::process;

use gemme_fast::engine::run_gemme;
use gemme_fast::io::{
    read_fasta_alignment, read_jet_trace, read_mutations, write_conservation_table,
    write_matrix_20x_npos, write_named_vector,
};
use gemme_fast::tables::ReducedAlphabet;

fn print_usage() {
    eprintln!(
        "gemme-fast 0.1.0 — Pure Rust + SIMD GEMME prediction engine\n\n\
         USAGE:\n\
         \x20 gemme-fast --ali <ali.fasta> --jet-res <prot_jet.res> [OPTIONS]\n\
         \x20 gemme-fast --compute-pred <prot> <ali.fasta> <TRUE|FALSE> <mutFile|none> [-t N]\n\n\
         OPTIONS:\n\
         \x20 --ali <FILE>            Input MSA in FASTA format (first seq = ungapped query)\n\
         \x20 --jet-res <FILE>        JET evolutionary trace file (<prot>_jet.res)\n\
         \x20 --prot <NAME>           Output prefix (default: extracted from query FASTA header)\n\
         \x20 --out-dir <DIR>         Output directory (default: current working directory)\n\
         \x20 -m, --mutations <FILE>  Mutation list file (default: all single mutants)\n\
         \x20 --alpha <FLOAT>         Combined model weight alpha (default: 0.6)\n\
         \x20 --alphabet <NAME|FILE>  Reduced alphabet (default: lz-bl.7)\n\
         \x20 --thresh <FLOAT>        Epistatic min-distance gap threshold (default: 5.0)\n\
         \x20 -t, --threads <N>       Number of worker threads (default: available CPUs)\n\
         \x20 --no-aux                Skip writing PSSM and conservation auxiliary tables\n\
         \x20 -h, --help              Print help\n\
         \x20 -v, --version           Print version"
    );
}

fn default_threads() -> usize {
    if let Ok(s) = env::var("GEMME_NUM_THREADS") {
        if let Ok(n) = s.parse::<usize>() {
            if n > 0 {
                return n;
            }
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

fn main() {
    if let Err(e) = run() {
        eprintln!("gemme-fast error: {}", e);
        process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        return Err("missing arguments".to_string());
    }

    let mut ali_path: Option<PathBuf> = None;
    let mut jet_res_path: Option<PathBuf> = None;
    let mut prot_override: Option<String> = None;
    let mut out_dir = PathBuf::from(".");
    let mut mut_file: Option<PathBuf> = None;
    let mut alpha = 0.6f64;
    let mut thresh = 5.0f64;
    let mut alphabet_spec = String::from("lz-bl.7");
    let mut num_threads = default_threads();
    let mut write_aux = true;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "-v" | "--version" => {
                println!("gemme-fast 0.1.0");
                return Ok(());
            }
            "--compute-pred" => {
                // Drop-in replacement for: Rscript computePred.R <prot> <aliFile> <TRUE|FALSE> <mutFile|none>
                if i + 4 >= args.len() {
                    return Err("--compute-pred requires 4 arguments: <prot> <aliFile> <TRUE|FALSE> <mutFile|none>".to_string());
                }
                let prot = args[i + 1].clone();
                ali_path = Some(PathBuf::from(&args[i + 2]));
                let simple = args[i + 3].eq_ignore_ascii_case("true");
                if !simple && args[i + 4] != "none" && !args[i + 4].is_empty() {
                    mut_file = Some(PathBuf::from(&args[i + 4]));
                }
                jet_res_path = Some(PathBuf::from(format!("{}_jet.res", prot)));
                prot_override = Some(prot);
                i += 5;
            }
            "--ali" => {
                i += 1;
                ali_path = Some(PathBuf::from(args.get(i).ok_or("--ali requires a path")?));
                i += 1;
            }
            "--jet-res" => {
                i += 1;
                jet_res_path = Some(PathBuf::from(args.get(i).ok_or("--jet-res requires a path")?));
                i += 1;
            }
            "--prot" => {
                i += 1;
                prot_override = Some(args.get(i).ok_or("--prot requires a name")?.clone());
                i += 1;
            }
            "--out-dir" => {
                i += 1;
                out_dir = PathBuf::from(args.get(i).ok_or("--out-dir requires a path")?);
                i += 1;
            }
            "-m" | "--mutations" => {
                i += 1;
                let s = args.get(i).ok_or("-m/--mutations requires a path")?;
                if !s.is_empty() && s != "none" {
                    mut_file = Some(PathBuf::from(s));
                }
                i += 1;
            }
            "--alpha" => {
                i += 1;
                alpha = args
                    .get(i)
                    .ok_or("--alpha requires a float")?
                    .parse::<f64>()
                    .map_err(|e| format!("invalid --alpha: {}", e))?;
                i += 1;
            }
            "--thresh" => {
                i += 1;
                thresh = args
                    .get(i)
                    .ok_or("--thresh requires a float")?
                    .parse::<f64>()
                    .map_err(|e| format!("invalid --thresh: {}", e))?;
                i += 1;
            }
            "--alphabet" => {
                i += 1;
                alphabet_spec = args.get(i).ok_or("--alphabet requires a name or path")?.clone();
                i += 1;
            }
            "-t" | "--threads" => {
                i += 1;
                num_threads = args
                    .get(i)
                    .ok_or("-t/--threads requires an integer")?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --threads: {}", e))?;
                if num_threads == 0 {
                    num_threads = 1;
                }
                i += 1;
            }
            "--no-aux" => {
                write_aux = false;
                i += 1;
            }
            other => {
                return Err(format!("unknown argument: {}", other));
            }
        }
    }

    let ali_p = ali_path.ok_or("missing required --ali <file>")?;
    let ali = read_fasta_alignment(&ali_p)?;
    let prot = prot_override.unwrap_or_else(|| ali.prot.clone());

    let jet_p = jet_res_path.unwrap_or_else(|| out_dir.join(format!("{}_jet.res", prot)));
    let trace = read_jet_trace(&jet_p)?;

    let alphabet = if alphabet_spec == "lz-bl.7" {
        ReducedAlphabet::lz_bl_7()
    } else {
        let p = Path::new(&alphabet_spec);
        if p.exists() {
            ReducedAlphabet::from_file(p)?
        } else if let Ok(gpath) = env::var("GEMME_PATH") {
            let candidate = Path::new(&gpath)
                .join("alphabets")
                .join(format!("{}.txt", alphabet_spec));
            ReducedAlphabet::from_file(&candidate)?
        } else {
            return Err(format!("alphabet '{}' not found", alphabet_spec));
        }
    };

    let muts = match &mut_file {
        Some(mp) => Some(read_mutations(mp, ali.npos)?),
        None => None,
    };

    let res = run_gemme(
        &ali,
        &trace,
        muts.as_deref(),
        alpha,
        &alphabet,
        thresh,
        num_threads,
    )?;

    std::fs::create_dir_all(&out_dir)
        .map_err(|e| format!("failed to create output dir {}: {}", out_dir.display(), e))?;

    if write_aux {
        if res.pssm_all.valid {
            write_matrix_20x_npos(
                &out_dir.join(format!("{}_pssm.txt", prot)),
                &res.pssm_all.pssm,
                res.npos,
            )?;
        }
        if res.pssm_60.valid {
            write_matrix_20x_npos(
                &out_dir.join(format!("{}_pssm60.txt", prot)),
                &res.pssm_60.pssm,
                res.npos,
            )?;
        }
        if res.pssm_80.valid {
            write_matrix_20x_npos(
                &out_dir.join(format!("{}_pssm80.txt", prot)),
                &res.pssm_80.pssm,
                res.npos,
            )?;
        }
        let cons_rows: Vec<(&str, &[f64])> = vec![
            ("trace", &res.trace),
            ("KL", &res.pssm_all.kl),
            ("SE", &res.pssm_all.se),
            ("gap", &res.gap_frac),
            ("KL60", &res.pssm_60.kl),
            ("SE60", &res.pssm_60.se),
            ("KL80", &res.pssm_80.kl),
            ("SE80", &res.pssm_80.se),
        ];
        write_conservation_table(
            &out_dir.join(format!("{}_conservation.txt", prot)),
            &cons_rows,
            res.npos,
        )?;
        write_matrix_20x_npos(
            &out_dir.join(format!("{}_pred_evolInd.txt", prot)),
            &res.pred_ind,
            res.npos,
        )?;
        write_matrix_20x_npos(
            &out_dir.join(format!("{}_pred_evolEpi.txt", prot)),
            &res.evol_dist,
            res.npos,
        )?;
    }

    if let Some(specs) = &muts {
        write_named_vector(
            &out_dir.join(format!("{}_normPred_evolInd.txt", prot)),
            specs,
            res.norm_pred_ind_vec.as_ref().unwrap(),
        )?;
        write_named_vector(
            &out_dir.join(format!("{}_normPred_evolEpi.txt", prot)),
            specs,
            res.norm_pred_epi_vec.as_ref().unwrap(),
        )?;
        write_named_vector(
            &out_dir.join(format!("{}_normPred_evolCombi.txt", prot)),
            specs,
            res.norm_pred_combi_vec.as_ref().unwrap(),
        )?;
    } else {
        write_matrix_20x_npos(
            &out_dir.join(format!("{}_normPred_evolInd.txt", prot)),
            res.norm_pred_ind_mat.as_ref().unwrap(),
            res.npos,
        )?;
        write_matrix_20x_npos(
            &out_dir.join(format!("{}_normPred_evolEpi.txt", prot)),
            res.norm_pred_epi_mat.as_ref().unwrap(),
            res.npos,
        )?;
        write_matrix_20x_npos(
            &out_dir.join(format!("{}_normPred_evolCombi.txt", prot)),
            res.norm_pred_combi_mat.as_ref().unwrap(),
            res.npos,
        )?;
    }

    Ok(())
}
