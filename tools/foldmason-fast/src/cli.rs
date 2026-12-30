//! Command-line parser and dispatch for foldmason-fast.

use crate::fsdb::{
    load_structures, load_structures_opts, read_foldseek_db_opts, write_foldseek_db, DbLoadOpts,
};
use crate::msa::{run_structuremsa, write_msa_outputs, DeviceMode, MsaOpts};
use crate::structure::ParseOpts;
use crate::util::effective_threads;
use std::collections::HashMap;
use std::time::Instant;

pub const VERSION: &str = "0.3.0";

fn print_help() {
    println!(
        "foldmason-fast {VERSION} - fast multiple protein structure aligner (FoldMason-compatible CLI)

usage: foldmason-fast <command> [<args>]

commands:
  easy-msa      Align PDB/mmCIF[.gz] structures directly to AA/3Di MSAs and guide tree
  structuremsa  Align a Foldseek/FoldMason structure DB to AA/3Di MSAs and guide tree
  createdb      Build a Foldseek/FoldMason-compatible structure DB from PDB/mmCIF[.gz]
  version       Print version information

common options:
  --gap-open TWIN               Gap open cost [aa:25,nucl:25]
  --gap-extend TWIN             Gap extension cost [aa:2,nucl:2]
  --sw-gap-open INT             All-vs-all SW gap open cost [9]
  --sw-gap-extend INT           All-vs-all SW gap extend cost [8]
  --wg BOOL                     Use global sequence weighting [1]
  --comp-bias-corr INT          Local composition bias correction [1]
  --bitfactor-aa FLOAT          AA substitution matrix scale [1.100]
  --bitfactor-3di FLOAT         3Di substitution matrix scale [2.100]
  --score-bias FLOAT            Match score bias [4.600]
  --score-bias-pssm FLOAT       Profile-profile score bias [-0.600]
  --mask-bfactor-threshold FLT  Mask residues with B-factor < threshold [0.000]
  --guide-tree STR              Input Newick guide tree
  --refine-iters INT            Iterative LDDT refinement iterations [0]
  --refine-seed INT             RNG seed for refinement [0]
  --fast BOOL                   Fast mode [0]
  --report-mode INT             0: AA/3Di FASTA + Newick [0]
  --device STR                  Execution device: cpu|gpu|auto [cpu]
  --gpu INT                     Force GPU (1) or CPU (0) [auto]
  --threads INT                 CPU threads (0 = auto) [0]
  -v INT                        Verbosity (0=quiet .. 3=info) [3]"
    );
}

fn parse_twin_aa_f32(val: &str, name: &str) -> Result<f32, String> {
    if let Some(rest) = val.split(',').find_map(|part| part.strip_prefix("aa:")) {
        return rest
            .parse::<f32>()
            .map_err(|_| format!("invalid value '{}' for {}", val, name));
    }
    let first = val.split(',').next().unwrap_or(val);
    first
        .parse::<f32>()
        .map_err(|_| format!("invalid value '{}' for {}", val, name))
}

fn parse_bool_flag(val: &str, name: &str) -> Result<bool, String> {
    match val {
        "1" | "true" | "TRUE" | "yes" => Ok(true),
        "0" | "false" | "FALSE" | "no" => Ok(false),
        _ => Err(format!("invalid boolean '{}' for {}", val, name)),
    }
}

struct ParsedArgs {
    pos: Vec<String>,
    flags: HashMap<String, String>,
}

fn parse_flags(args: &[String]) -> Result<ParsedArgs, String> {
    let mut pos = Vec::new();
    let mut flags = HashMap::new();
    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        if a == "--" {
            pos.extend_from_slice(&args[i + 1..]);
            break;
        }
        if a.starts_with("--") {
            if let Some((k, v)) = a.split_once('=') {
                flags.insert(k.to_string(), v.to_string());
                i += 1;
            } else if i + 1 < args.len() {
                flags.insert(a.clone(), args[i + 1].clone());
                i += 2;
            } else {
                flags.insert(a.clone(), "1".to_string());
                i += 1;
            }
        } else if a == "-v" {
            if i + 1 >= args.len() {
                return Err("missing value for -v".to_string());
            }
            flags.insert("-v".to_string(), args[i + 1].clone());
            i += 2;
        } else if a == "-h" {
            flags.insert("--help".to_string(), "1".to_string());
            i += 1;
        } else {
            pos.push(a.clone());
            i += 1;
        }
    }
    Ok(ParsedArgs { pos, flags })
}

fn build_msa_opts(flags: &HashMap<String, String>) -> Result<MsaOpts, String> {
    let mut o = MsaOpts::default();
    if let Some(v) = flags.get("--gap-open") {
        o.gap_open = parse_twin_aa_f32(v, "--gap-open")?;
    }
    if let Some(v) = flags.get("--gap-extend") {
        o.gap_extend = parse_twin_aa_f32(v, "--gap-extend")?;
    }
    if let Some(v) = flags.get("--sw-gap-open") {
        o.sw_gap_open = v
            .parse::<i32>()
            .map_err(|_| format!("invalid integer '{}' for --sw-gap-open", v))?;
    }
    if let Some(v) = flags.get("--sw-gap-extend") {
        o.sw_gap_extend = v
            .parse::<i32>()
            .map_err(|_| format!("invalid integer '{}' for --sw-gap-extend", v))?;
    }
    if let Some(v) = flags.get("--bitfactor-aa") {
        o.bitfactor_aa = v
            .parse::<f64>()
            .map_err(|_| format!("invalid float '{}' for --bitfactor-aa", v))?;
    }
    if let Some(v) = flags.get("--bitfactor-3di") {
        o.bitfactor_3di = v
            .parse::<f64>()
            .map_err(|_| format!("invalid float '{}' for --bitfactor-3di", v))?;
    }
    if let Some(v) = flags.get("--score-bias") {
        o.score_bias = v
            .parse::<f32>()
            .map_err(|_| format!("invalid float '{}' for --score-bias", v))?;
    }
    if let Some(v) = flags.get("--score-bias-pssm") {
        o.score_bias_pssm = v
            .parse::<f32>()
            .map_err(|_| format!("invalid float '{}' for --score-bias-pssm", v))?;
    }
    if let Some(v) = flags.get("--comp-bias-corr") {
        o.comp_bias_corr = parse_bool_flag(v, "--comp-bias-corr")?;
    }
    if let Some(v) = flags.get("--wg") {
        o.wg = parse_bool_flag(v, "--wg")?;
    }
    if let Some(v) = flags.get("--fast") {
        o.fast = parse_bool_flag(v, "--fast")?;
    }
    if let Some(v) = flags.get("--refine-iters") {
        o.refine_iters = v
            .parse::<usize>()
            .map_err(|_| format!("invalid integer '{}' for --refine-iters", v))?;
    }
    if let Some(v) = flags.get("--refine-seed") {
        let s = v
            .parse::<i64>()
            .map_err(|_| format!("invalid integer '{}' for --refine-seed", v))?;
        o.refine_seed = if s < 0 { 0 } else { s as u64 };
    }
    if let Some(v) = flags.get("--guide-tree") {
        if !v.is_empty() {
            o.guide_tree = Some(v.clone());
        }
    }
    if let Some(v) = flags.get("--report-mode") {
        let mode = v
            .parse::<i32>()
            .map_err(|_| format!("invalid integer '{}' for --report-mode", v))?;
        if mode != 0 {
            return Err(format!(
                "unsupported --report-mode {} (only 0: AA/3Di FASTA + Newick is implemented)",
                mode
            ));
        }
    }
    if let Some(v) = flags.get("--gpu") {
        let g = parse_bool_flag(v, "--gpu")?;
        o.device = if g { DeviceMode::Gpu } else { DeviceMode::Cpu };
    }
    if let Some(v) = flags.get("--device") {
        o.device = match v.as_str() {
            "auto" => DeviceMode::Auto,
            "cpu" => DeviceMode::Cpu,
            "gpu" => DeviceMode::Gpu,
            _ => return Err(format!("invalid --device '{}' (expected auto|cpu|gpu)", v)),
        };
    }
    let req_threads = if let Some(v) = flags.get("--threads") {
        v.parse::<usize>()
            .map_err(|_| format!("invalid integer '{}' for --threads", v))?
    } else {
        0
    };
    o.threads = effective_threads(req_threads);
    if let Some(v) = flags.get("-v") {
        o.verbosity = v
            .parse::<i32>()
            .map_err(|_| format!("invalid integer '{}' for -v", v))?;
    }
    Ok(o)
}

fn build_parse_opts(flags: &HashMap<String, String>) -> Result<ParseOpts, String> {
    let mut p = ParseOpts::default();
    if let Some(v) = flags.get("--chain-name-mode") {
        p.chain_name_mode = v
            .parse::<u8>()
            .map_err(|_| format!("invalid --chain-name-mode '{}'", v))?;
    }
    if let Some(v) = flags.get("--model-name-mode") {
        p.model_name_mode = v
            .parse::<u8>()
            .map_err(|_| format!("invalid --model-name-mode '{}'", v))?;
    }
    if let Some(v) = flags.get("--mask-bfactor-threshold") {
        p.mask_bfactor_thr = v
            .parse::<f32>()
            .map_err(|_| format!("invalid --mask-bfactor-threshold '{}'", v))?;
    }
    Ok(p)
}

fn cmd_easy_msa(args: &[String]) -> Result<(), String> {
    let parsed = parse_flags(args)?;
    if parsed.flags.contains_key("--help") {
        print_help();
        return Ok(());
    }
    if parsed.pos.len() < 3 {
        return Err(
            "usage: foldmason-fast easy-msa <i:PDB|mmCIF[.gz]> ... <o:alignmentFile> <tmpDir> [options]"
                .to_string(),
        );
    }
    let msa_opts = build_msa_opts(&parsed.flags)?;
    let parse_opts = build_parse_opts(&parsed.flags)?;

    let inputs = &parsed.pos[..parsed.pos.len() - 2];
    let out_prefix = &parsed.pos[parsed.pos.len() - 2];
    let _tmp_dir = &parsed.pos[parsed.pos.len() - 1];

    let t0 = Instant::now();
    let load_opts = DbLoadOpts::for_msa(msa_opts.refine_iters > 0);
    let db = load_structures_opts(inputs, parse_opts, load_opts, msa_opts.threads)?;
    let t_load = t0.elapsed();
    if db.n() == 0 {
        return Err("no valid protein structures found in inputs".to_string());
    }
    let t1 = Instant::now();
    let res = run_structuremsa(&db, &msa_opts)?;
    let t_msa = t1.elapsed();
    write_msa_outputs(out_prefix, &db, &res)?;

    if msa_opts.verbosity >= 3 {
        eprintln!(
            "Aligned {} structures (len={}, load={:.3}s, msa={:.3}s, total={:.3}s)",
            db.n(),
            res.aln_len,
            t_load.as_secs_f64(),
            t_msa.as_secs_f64(),
            t0.elapsed().as_secs_f64()
        );
        if let Some(lddt) = res.avg_lddt {
            eprintln!("Refined average MSA LDDT: {:.6}", lddt);
        }
    }
    Ok(())
}

fn cmd_structuremsa(args: &[String]) -> Result<(), String> {
    let parsed = parse_flags(args)?;
    if parsed.flags.contains_key("--help") {
        print_help();
        return Ok(());
    }
    if parsed.pos.len() != 2 {
        return Err("usage: foldmason-fast structuremsa <i:queryDB> <o:alignmentFile> [options]".to_string());
    }
    let msa_opts = build_msa_opts(&parsed.flags)?;
    let db_path = &parsed.pos[0];
    let out_prefix = &parsed.pos[1];

    let t0 = Instant::now();
    let load_opts = DbLoadOpts::for_msa(msa_opts.refine_iters > 0);
    let db = read_foldseek_db_opts(db_path, load_opts)?;
    let res = run_structuremsa(&db, &msa_opts)?;
    write_msa_outputs(out_prefix, &db, &res)?;
    if msa_opts.verbosity >= 3 {
        eprintln!(
            "Aligned {} structures (len={}, total={:.3}s)",
            db.n(),
            res.aln_len,
            t0.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

fn cmd_createdb(args: &[String]) -> Result<(), String> {
    let parsed = parse_flags(args)?;
    if parsed.flags.contains_key("--help") {
        print_help();
        return Ok(());
    }
    if parsed.pos.len() < 2 {
        return Err("usage: foldmason-fast createdb <i:PDB|mmCIF[.gz]> ... <o:sequenceDB> [options]".to_string());
    }
    let parse_opts = build_parse_opts(&parsed.flags)?;
    let req_threads = match parsed.flags.get("--threads") {
        Some(v) => v
            .parse::<usize>()
            .map_err(|_| format!("invalid integer '{}' for --threads", v))?,
        None => 0,
    };
    let threads = effective_threads(req_threads);
    let coord_mode = match parsed.flags.get("--coord-store-mode") {
        Some(v) => v
            .parse::<u8>()
            .map_err(|_| format!("invalid --coord-store-mode '{}'", v))?,
        None => 2,
    };
    let write_lookup = match parsed.flags.get("--write-lookup") {
        Some(v) => parse_bool_flag(v, "--write-lookup")?,
        None => true,
    };

    let inputs = &parsed.pos[..parsed.pos.len() - 1];
    let out_db = &parsed.pos[parsed.pos.len() - 1];
    #[cfg(feature = "experimental-stock-ca")]
    let parse_opts = ParseOpts { stock_diff16: coord_mode == 2, ..parse_opts };
    let db = load_structures(inputs, parse_opts, threads)?;
    write_foldseek_db(out_db, &db, coord_mode, write_lookup)?;
    Ok(())
}

pub fn dispatch(args: &[String]) -> i32 {
    if args.is_empty() {
        print_help();
        return 1;
    }
    let cmd = args[0].as_str();
    let res = match cmd {
        "-h" | "--help" | "help" => {
            print_help();
            Ok(())
        }
        "version" | "--version" | "-V" => {
            println!("foldmason-fast {VERSION}");
            Ok(())
        }
        "easy-msa" => cmd_easy_msa(&args[1..]),
        "structuremsa" => cmd_structuremsa(&args[1..]),
        "createdb" => cmd_createdb(&args[1..]),
        other => Err(format!(
            "unsupported command '{}' in foldmason-fast v{VERSION} (supported: easy-msa, structuremsa, createdb, version)",
            other
        )),
    };
    match res {
        Ok(()) => 0,
        Err(msg) => {
            eprintln!("error: {}", msg);
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn svec(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn device_and_gpu_flag_parsing() {
        let p = parse_flags(&svec(&[])).unwrap();
        assert_eq!(build_msa_opts(&p.flags).unwrap().device, DeviceMode::Cpu);

        let p = parse_flags(&svec(&["--device", "cpu"])).unwrap();
        assert_eq!(build_msa_opts(&p.flags).unwrap().device, DeviceMode::Cpu);

        let p = parse_flags(&svec(&["--device", "gpu"])).unwrap();
        assert_eq!(build_msa_opts(&p.flags).unwrap().device, DeviceMode::Gpu);

        let p = parse_flags(&svec(&["--gpu", "1"])).unwrap();
        assert_eq!(build_msa_opts(&p.flags).unwrap().device, DeviceMode::Gpu);

        let p = parse_flags(&svec(&["--gpu", "0"])).unwrap();
        assert_eq!(build_msa_opts(&p.flags).unwrap().device, DeviceMode::Cpu);

        // Explicit --device overrides --gpu
        let p = parse_flags(&svec(&["--gpu", "1", "--device", "cpu"])).unwrap();
        assert_eq!(build_msa_opts(&p.flags).unwrap().device, DeviceMode::Cpu);

        // Malformed flags fail closed
        let p = parse_flags(&svec(&["--device", "tpu"])).unwrap();
        assert!(build_msa_opts(&p.flags).is_err());

        let p = parse_flags(&svec(&["--gpu", "maybe"])).unwrap();
        assert!(build_msa_opts(&p.flags).is_err());

        let p = parse_flags(&svec(&["--report-mode", "2"])).unwrap();
        assert!(build_msa_opts(&p.flags).is_err());
    }

    #[test]
    fn dispatch_fail_closed_cases() {
        assert_eq!(dispatch(&svec(&["unsupported-cmd"])), 1);
        assert_eq!(dispatch(&svec(&["structuremsa"])), 1);
        assert_eq!(dispatch(&svec(&["easy-msa", "only_one"])), 1);
    }
}
