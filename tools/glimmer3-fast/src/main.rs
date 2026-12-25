//! Multi-call entry point for `glimmer3-fast` (v0.2.0).
//! Dispatches by `argv[0]` basename or explicit subcommand across:
//! `glimmer3`, `build-icm`, `long-orfs`, `extract`, `multi-extract`.

mod build_icm;
mod dna;
mod entropy;
mod extract;
mod glimmer3;
mod icm;
mod long_orfs;
mod simd;

use std::path::Path;
use std::process::ExitCode;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tool {
    Glimmer3,
    BuildIcm,
    LongOrfs,
    Extract,
    MultiExtract,
}

fn tool_from_name(name: &str) -> Option<Tool> {
    let base = Path::new(name)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(name);
    let stripped = base
        .strip_suffix("-fast")
        .or_else(|| base.strip_suffix("_fast"))
        .unwrap_or(base);
    match stripped {
        "glimmer3" => Some(Tool::Glimmer3),
        "build-icm" | "build_icm" => Some(Tool::BuildIcm),
        "long-orfs" | "long_orfs" => Some(Tool::LongOrfs),
        "extract" => Some(Tool::Extract),
        "multi-extract" | "multi_extract" => Some(Tool::MultiExtract),
        _ => None,
    }
}

/// Extract global `--threads N` / `--jobs N` / `-j N` (if not conflicting) before subcommand parsing.
fn extract_thread_flag(args: &[String]) -> Result<(Option<usize>, Vec<String>), String> {
    let mut threads: Option<usize> = None;
    let mut rest = Vec::with_capacity(args.len());
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--threads" || a == "--jobs" {
            i += 1;
            let v = args
                .get(i)
                .ok_or_else(|| format!("Missing value for {}", a))?;
            let n = v
                .parse::<usize>()
                .map_err(|_| format!("Invalid thread count {:?}", v))?;
            if n == 0 {
                return Err("Thread count must be >= 1".to_string());
            }
            threads = Some(n);
        } else if let Some(val) = a
            .strip_prefix("--threads=")
            .or_else(|| a.strip_prefix("--jobs="))
        {
            let n = val
                .parse::<usize>()
                .map_err(|_| format!("Invalid thread count {:?}", val))?;
            if n == 0 {
                return Err("Thread count must be >= 1".to_string());
            }
            threads = Some(n);
        } else {
            rest.push(args[i].clone());
        }
        i += 1;
    }
    Ok((threads, rest))
}

fn main() -> ExitCode {
    let raw_args: Vec<String> = std::env::args().collect();
    let argv0 = raw_args.first().map(|s| s.as_str()).unwrap_or("glimmer3-fast");
    let full_cmd = raw_args.join(" ");

    let (tool, sub_args_raw) = match tool_from_name(argv0) {
        Some(Tool::Glimmer3) => {
            // If invoked as `glimmer3-fast <subcmd> ...`, dispatch subcommand; otherwise default to glimmer3.
            if let Some(first) = raw_args.get(1) {
                if let Some(sub) = tool_from_name(first) {
                    (sub, &raw_args[2..])
                } else if first == "--version" || first == "-V" {
                    println!("glimmer3-fast 0.2.0");
                    return ExitCode::SUCCESS;
                } else {
                    (Tool::Glimmer3, &raw_args[1..])
                }
            } else {
                (Tool::Glimmer3, &raw_args[1..])
            }
        }
        Some(other) => (other, &raw_args[1..]),
        None => {
            if let Some(first) = raw_args.get(1) {
                if let Some(sub) = tool_from_name(first) {
                    (sub, &raw_args[2..])
                } else {
                    (Tool::Glimmer3, &raw_args[1..])
                }
            } else {
                (Tool::Glimmer3, &raw_args[1..])
            }
        }
    };

    let (threads_opt, sub_args) = match extract_thread_flag(sub_args_raw) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("ERROR: {}", e);
            return ExitCode::FAILURE;
        }
    };

    if let Some(t) = threads_opt {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build_global();
    }

    let res = match tool {
        Tool::Glimmer3 => glimmer3::run(&sub_args, &full_cmd),
        Tool::BuildIcm => build_icm::run(&sub_args),
        Tool::LongOrfs => long_orfs::run(&sub_args),
        Tool::Extract => extract::run_extract(&sub_args),
        Tool::MultiExtract => extract::run_multi_extract(&sub_args),
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ERROR: {}", e);
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dna::{codons_to_masks, parse_codon_list, parse_fasta_bytes, EncodedSeq};
    use crate::entropy::EntropyProfile;
    use crate::icm::{max_nodes_for_depth, write_icm_binary, IcmModel};
    use crate::simd::{encode_dna_and_count_gc, encode_dna_scalar, revcomp_ascii_lower, scan_stops_6frame};

    #[test]
    fn test_tool_dispatch_names() {
        assert_eq!(tool_from_name("glimmer3"), Some(Tool::Glimmer3));
        assert_eq!(tool_from_name("glimmer3-fast"), Some(Tool::Glimmer3));
        assert_eq!(tool_from_name("/usr/bin/glimmer3_fast"), Some(Tool::Glimmer3));
        assert_eq!(tool_from_name("build-icm"), Some(Tool::BuildIcm));
        assert_eq!(tool_from_name("build-icm-fast"), Some(Tool::BuildIcm));
        assert_eq!(tool_from_name("build-icm_fast"), Some(Tool::BuildIcm));
        assert_eq!(tool_from_name("long-orfs-fast"), Some(Tool::LongOrfs));
        assert_eq!(tool_from_name("extract_fast"), Some(Tool::Extract));
        assert_eq!(tool_from_name("multi-extract-fast"), Some(Tool::MultiExtract));
    }

    #[test]
    fn test_simd_encode_and_revcomp() {
        let seq = b"ACGTacgtNNgctagctagctagctagctagctagctagctagctagctagctagctagcTAGC";
        let mut simd_out = vec![0u8; seq.len()];
        let mut scalar_out = vec![0u8; seq.len()];
        let gc1 = encode_dna_and_count_gc(seq, &mut simd_out);
        let gc2 = encode_dna_scalar(seq, &mut scalar_out);
        assert_eq!(gc1, gc2);
        assert_eq!(simd_out, scalar_out);

        let mut rc1 = vec![0u8; seq.len()];
        revcomp_ascii_lower(seq, &mut rc1);
        let mut rc2 = vec![0u8; seq.len()];
        revcomp_ascii_lower(&rc1, &mut rc2);
        let expected: Vec<u8> = seq
            .iter()
            .map(|&b| match b.to_ascii_lowercase() {
                b'a' | b'c' | b'g' | b't' => b.to_ascii_lowercase(),
                _ => b'n',
            })
            .collect();
        assert_eq!(rc2, expected);
    }

    #[test]
    fn test_simd_stop_scanner_parity() {
        let seq = b"atgcccggttaaccctaggggtgattactatcagggatgcccggttaaccctaggggtgattactatcaggg";
        let enc = EncodedSeq::from_ascii(seq, 0);
        let stops = parse_codon_list("taa,tag,tga").unwrap();
        let (fm, rm) = codons_to_masks(&stops);
        let res = scan_stops_6frame(&enc.bases, seq.len() - 2, fm, rm);
        // Verify every reported stop matches directly.
        for (f, frame_stops) in res.iter().enumerate().take(3) {
            for &p in frame_stops {
                let p = p as usize;
                assert_eq!(p % 3, f);
                let cod = &seq[p..p + 3];
                assert!(cod == b"taa" || cod == b"tag" || cod == b"tga");
            }
        }
        for (f, frame_stops) in res.iter().enumerate().skip(3) {
            let fr = f - 3;
            for &p in frame_stops {
                let p = p as usize;
                assert_eq!(p % 3, fr);
                let cod = &seq[p..p + 3];
                assert!(cod == b"tta" || cod == b"cta" || cod == b"tca");
            }
        }
    }

    #[test]
    fn test_icm_build_and_binary_roundtrip() {
        let fasta = b">g1\natgaccgttgcacgtaccgttgcacgtaccgttgcacgtaccgttgcacgt\n>g2\natggctgccgcagcggctgccgcagcggctgccgcagcggctgccgcagcg\n";
        let recs = parse_fasta_bytes(fasta).unwrap();
        let cfg = build_icm::BuildIcmConfig {
            depth: 3,
            width: 6,
            period: 3,
            reverse: true,
            text_output: false,
            no_stops: false,
            verbose: 0,
            stop_codons: parse_codon_list("taa,tag,tga").unwrap(),
            output_path: "-".to_string(),
        };
        let num_nodes = max_nodes_for_depth(cfg.depth).unwrap();
        let trees = build_icm::build_trees(&recs, &cfg, num_nodes).unwrap();
        assert_eq!(trees.len(), 3);
        let mut buf = Vec::new();
        write_icm_binary(&mut buf, cfg.width, cfg.depth, cfg.period, num_nodes, &trees).unwrap();
        let loaded = IcmModel::from_bytes(&buf).unwrap();
        assert_eq!(loaded.model_len, 6);
        assert_eq!(loaded.model_depth, 3);
        assert_eq!(loaded.periodicity, 3);
        assert_eq!(loaded.num_nodes, num_nodes);
        assert_eq!(loaded.trees.len(), 3);
        let s = loaded.trees[0].score_full(&[0, 1, 2, 3, 0], 1);
        assert!(s.is_finite() && s <= 0.0);
    }

    #[test]
    fn test_entropy_profile() {
        let prof = EntropyProfile::default();
        let seq = b"gcttgtgatgaatttggtcacattaaactgatgaatccgcaacgttctaccgtttggtat";
        let enc = EncodedSeq::from_ascii(seq, 0);
        let d = prof.score_orf(&enc.bases, 0, seq.len(), true);
        assert!(d.is_finite() && d > 0.5 && d < 1.5, "got {}", d);
    }
}
