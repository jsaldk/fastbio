mod consense;
mod dnadist;
mod io;
mod neighbor;
mod prot_models;
mod protdist;
mod seqboot;
mod simd;

use std::path::Path;
use std::process;

fn normalize_tool_name(raw: &str) -> String {
    let base = Path::new(raw)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(raw)
        .to_ascii_lowercase();
    let base = base.strip_suffix(".exe").unwrap_or(&base);
    let base = base
        .strip_suffix("-fast")
        .or_else(|| base.strip_suffix("_fast"))
        .unwrap_or(base);
    base.to_string()
}

fn extract_threads(args: &[String]) -> Result<Option<usize>, String> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == "-t" || args[i] == "--threads" {
            let val = args
                .get(i + 1)
                .ok_or_else(|| "missing thread count after -t/--threads".to_string())?;
            let n: usize = val
                .parse()
                .map_err(|_| format!("invalid thread count '{}'", val))?;
            if n == 0 {
                return Err("thread count must be >= 1".to_string());
            }
            return Ok(Some(n));
        }
        i += 1;
    }
    Ok(None)
}

fn print_main_help() {
    println!(
        "phylip-fast 0.2.0 - SIMD & multi-threaded drop-in replacement for core PHYLIP 3.697 tools\n\
         \n\
         Usage:\n\
           phylip-fast <subcommand> [OPTIONS]\n\
           <tool>-fast [OPTIONS]         (via multi-call symlink)\n\
         \n\
         Subcommands:\n\
           neighbor    Neighbor-Joining and UPGMA tree reconstruction\n\
           dnadist     DNA distance matrices (F84, Kimura 2P, Jukes-Cantor, LogDet, Similarity)\n\
           protdist    Protein distance matrices (JTT, PMB, Dayhoff PAM, Kimura, Similarity, Categories)\n\
           seqboot     Bootstrap, jackknife, and permutation resampling\n\
           consense    Consensus trees (MRe, Strict, MR, Ml; rooted and unrooted)\n\
         \n\
         Each subcommand supports both classic PHYLIP 3.697 interactive stdin menus\n\
         and optional non-interactive CLI flags (-i, -o, --outtree, -t, -h, -V)."
    );
}

fn main() {
    let raw_args: Vec<String> = std::env::args().collect();
    let argv0 = raw_args.first().map(|s| s.as_str()).unwrap_or("phylip-fast");
    let invoked = normalize_tool_name(argv0);

    let (tool, tool_args): (String, Vec<String>) = match invoked.as_str() {
        "neighbor" | "dnadist" | "protdist" | "seqboot" | "consense" => {
            (invoked, raw_args[1..].to_vec())
        }
        _ => {
            if raw_args.len() < 2 {
                print_main_help();
                process::exit(0);
            }
            match raw_args[1].as_str() {
                "-h" | "--help" => {
                    print_main_help();
                    process::exit(0);
                }
                "-V" | "--version" => {
                    println!("phylip-fast 0.2.0");
                    process::exit(0);
                }
                sub => {
                    let norm = normalize_tool_name(sub);
                    match norm.as_str() {
                        "neighbor" | "dnadist" | "protdist" | "seqboot" | "consense" => {
                            (norm, raw_args[2..].to_vec())
                        }
                        _ => {
                            eprintln!("phylip-fast: unknown subcommand '{}'", sub);
                            eprintln!("Run 'phylip-fast --help' for usage.");
                            process::exit(2);
                        }
                    }
                }
            }
        }
    };

    match extract_threads(&tool_args) {
        Ok(Some(n)) => {
            let _ = rayon::ThreadPoolBuilder::new().num_threads(n).build_global();
        }
        Ok(None) => {}
        Err(e) => {
            eprintln!("error: {}", e);
            process::exit(2);
        }
    }

    let result = match tool.as_str() {
        "neighbor" => neighbor::run(&tool_args),
        "dnadist" => dnadist::run(&tool_args),
        "protdist" => protdist::run(&tool_args),
        "seqboot" => seqboot::run(&tool_args),
        "consense" => consense::run(&tool_args),
        _ => unreachable!(),
    };

    if let Err(e) = result {
        eprintln!("error: {}", e);
        process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize_tool_name() {
        assert_eq!(normalize_tool_name("/usr/bin/neighbor-fast"), "neighbor");
        assert_eq!(normalize_tool_name("dnadist_fast"), "dnadist");
        assert_eq!(normalize_tool_name("PROTDIST-fast"), "protdist");
        assert_eq!(normalize_tool_name("seqboot"), "seqboot");
        assert_eq!(normalize_tool_name("consense_fast"), "consense");
    }

    #[test]
    fn test_simd_nj_row_min_parity() {
        let mut row = vec![0.0f64; 131];
        let mut rs = vec![0.0f64; 131];
        for i in 0..131 {
            row[i] = ((i * 37) % 101) as f64 * 0.13;
            rs[i] = ((i * 19) % 53) as f64 * 0.07;
        }
        row[17] = f64::INFINITY;
        row[64] = f64::INFINITY;
        let s = simd::nj_row_min_scalar(&row, &rs, 5, 131);
        let v = simd::nj_row_min_f64(&row, &rs, 5, 131);
        assert_eq!(s, v);

        // Exact tie must prefer larger j
        let tie_row = vec![1.0, 2.0, 1.0, 3.0, 1.0, 2.0, 1.0, 4.0, 1.0];
        let tie_rs = vec![0.0; 9];
        assert_eq!(simd::nj_row_min_f64(&tie_row, &tie_rs, 0, 9), (1.0, 8));
    }

    #[test]
    fn test_simd_dna_counts_parity() {
        let mut a = Vec::with_capacity(259);
        let mut b = Vec::with_capacity(259);
        for i in 0..259 {
            a.push(((i * 7 + 1) % 5) as u8);
            b.push(((i * 11 + 3) % 5) as u8);
        }
        assert_eq!(
            simd::dna_pair_counts_7(&a, &b),
            simd::dna_pair_counts_7_scalar(&a, &b)
        );
    }

    #[test]
    fn test_simd_prot_counts_parity() {
        let mut a = Vec::with_capacity(211);
        let mut b = Vec::with_capacity(211);
        for i in 0..211 {
            a.push(((i * 13 + 2) % 21) as u8);
            b.push(((i * 17 + 5) % 21) as u8);
        }
        let (m_simd, v_simd) = simd::prot_pair_match_valid(&a, &b);
        let (counts, v_tbl, m_tbl) = simd::prot_pair_counts_upper(&a, &b);
        assert_eq!(m_simd, m_tbl);
        assert_eq!(v_simd, v_tbl);
        let sum_upper: u32 = counts.iter().sum();
        assert_eq!(sum_upper, v_tbl);
    }

    #[test]
    fn test_prot_models_stationary() {
        for model in [
            prot_models::build_jtt_model(),
            prot_models::build_pmb_model(),
            prot_models::build_pam_model(),
            prot_models::build_categories_model(),
        ] {
            let max_ev = model.evals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            assert!(max_ev.abs() < 1e-8, "expected stationary eigenvalue 0, got {}", max_ev);
            // At t=0, P_{aa}(0) = 1.0 and P_{ab}(0) = 0.0
            for a in 0..20 {
                let idx = prot_models::PAIR_INDEX[a * 20 + a] as usize;
                let s: f64 = model.weights[idx].iter().sum();
                assert!((s - 1.0).abs() < 1e-8, "P_aa(0) = {}", s);
            }
        }
    }

    #[test]
    fn test_malformed_inputs_reject_cleanly() {
        assert!(io::parse_msa_datasets(b"", true, 1).is_err());
        assert!(io::parse_msa_datasets(b"bad header\n", true, 1).is_err());
        assert!(io::parse_msa_datasets(b"  2  10\nA         ACGT\nB         ACGT\n", true, 1).is_err());
        assert!(io::parse_dist_datasets(b"", io::MatrixShape::Square, false, 1).is_err());
        assert!(io::parse_dist_datasets(b"  3\nA         0 1 2\nB         9 0 1\nC         2 1 0\n", io::MatrixShape::Square, false, 1).is_err());
    }

    #[test]
    fn test_simd_prot_ml_derivs_bit_exact() {
        let model = prot_models::build_jtt_model();
        let t = 0.42f64;
        let mut e0 = [0.0f64; 20];
        let mut e1 = [0.0f64; 20];
        let mut e2 = [0.0f64; 20];
        for k in 0..20 {
            let lam = model.evals[k];
            let ex = (lam * t).exp();
            e0[k] = ex;
            e1[k] = lam * ex;
            e2[k] = lam * lam * ex;
        }
        let nz_idx: Vec<u16> = (0..210).step_by(3).map(|x| x as u16).collect();
        let nz_cnt: Vec<f64> = (0..nz_idx.len()).map(|i| ((i * 7) % 13 + 1) as f64).collect();
        let (sg1, sg2) = simd::prot_ml_derivs_scalar(&model.weights, &nz_idx, &nz_cnt, &e0, &e1, &e2);
        let (vg1, vg2) = simd::prot_ml_derivs_with_level(
            simd::detect_simd(),
            &model.weights,
            &nz_idx,
            &nz_cnt,
            &e0,
            &e1,
            &e2,
        );
        assert_eq!(sg1.to_bits(), vg1.to_bits(), "non-FMA AVX2 g1 bit mismatch");
        assert_eq!(sg2.to_bits(), vg2.to_bits(), "non-FMA AVX2 g2 bit mismatch");
    }
}

