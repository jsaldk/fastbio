mod assemble;
mod pairhmm;

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use assemble::{assemble_local_debruijn, synthetic_active_region_reads};
use pairhmm::{
    generate_synthetic_matrix, load_fasta_or_fastq, pairhmm_log10_f64_ref, score_matrix,
    HaplotypeData, PrecisionMode, ReadData, SimdMode,
};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_help() {
    println!(
        "gatk-hc-fast {VERSION}\n\
         Zero-dependency Rust + C11 SIMD PairHMM Forward & local de Bruijn assembly pilot.\n\n\
         USAGE:\n\
         \tgatk-hc-fast pairhmm [OPTIONS]\n\
         \tgatk-hc-fast assemble [OPTIONS]\n\
         \tgatk-hc-fast smoke [--json]\n\
         \tgatk-hc-fast --version | --help\n\n\
         PAIRHMM OPTIONS:\n\
         \t--reads <N>             Synthetic read count (default: 256)\n\
         \t--haps <N>              Synthetic haplotype count (default: 64)\n\
         \t--read-len <N>          Synthetic read length bp (default: 150)\n\
         \t--hap-len <N>           Synthetic haplotype length bp (default: 200)\n\
         \t--reads-file <PATH>     Input reads FASTA/FASTQ (overrides synthetic)\n\
         \t--haps-file <PATH>      Input haplotypes FASTA/FASTQ (overrides synthetic)\n\
         \t--seed <U64>            Deterministic PRNG seed (default: 42)\n\
         \t--threads <N>           Worker threads (default: 1)\n\
         \t--simd <MODE>           auto|avx512|avx2|scalar (default: auto)\n\
         \t--precision <MODE>      auto|f32|f64 (default: auto)\n\
         \t--dump-scores <PATH>    Write TSV log10-likelihood matrix\n\
         \t--json                  Emit structured JSON output\n\n\
         ASSEMBLE OPTIONS:\n\
         \t--reads-file <PATH>     Input reads FASTA/FASTQ\n\
         \t--synthetic             Use built-in het SNP + 3bp del active region\n\
         \t--k <N>                 k-mer size (default: 25)\n\
         \t--min-support <N>       Min k-mer edge support (default: 2)\n\
         \t--max-haplotypes <N>    Max output haplotypes (default: 64)\n\
         \t--seed <U64>            Seed for --synthetic (default: 7)\n\
         \t--json                  Emit structured JSON output"
    );
}

fn next_arg(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(c),
        }
    }
    out
}

fn cmd_pairhmm(args: &[String]) -> Result<(), String> {
    let mut n_reads = 256_usize;
    let mut n_haps = 64_usize;
    let mut read_len = 150_usize;
    let mut hap_len = 200_usize;
    let mut seed = 42_u64;
    let mut threads = 1_usize;
    let mut simd = SimdMode::Auto;
    let mut precision = PrecisionMode::Auto;
    let mut reads_file: Option<PathBuf> = None;
    let mut haps_file: Option<PathBuf> = None;
    let mut dump_scores: Option<PathBuf> = None;
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--reads" => n_reads = next_arg(args, &mut i, "--reads")?.parse().map_err(|_| "invalid --reads")?,
            "--haps" => n_haps = next_arg(args, &mut i, "--haps")?.parse().map_err(|_| "invalid --haps")?,
            "--read-len" => read_len = next_arg(args, &mut i, "--read-len")?.parse().map_err(|_| "invalid --read-len")?,
            "--hap-len" => hap_len = next_arg(args, &mut i, "--hap-len")?.parse().map_err(|_| "invalid --hap-len")?,
            "--seed" => seed = next_arg(args, &mut i, "--seed")?.parse().map_err(|_| "invalid --seed")?,
            "--threads" => threads = next_arg(args, &mut i, "--threads")?.parse().map_err(|_| "invalid --threads")?,
            "--simd" => simd = SimdMode::parse(&next_arg(args, &mut i, "--simd")?)?,
            "--precision" => precision = PrecisionMode::parse(&next_arg(args, &mut i, "--precision")?)?,
            "--reads-file" => reads_file = Some(PathBuf::from(next_arg(args, &mut i, "--reads-file")?)),
            "--haps-file" => haps_file = Some(PathBuf::from(next_arg(args, &mut i, "--haps-file")?)),
            "--dump-scores" => dump_scores = Some(PathBuf::from(next_arg(args, &mut i, "--dump-scores")?)),
            "--json" => as_json = true,
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            other => return Err(format!("unknown pairhmm argument: {other}")),
        }
        i += 1;
    }

    if threads == 0 {
        return Err("--threads must be >= 1".to_string());
    }

    let (reads, haps) = match (reads_file, haps_file) {
        (Some(rf), Some(hf)) => {
            let r_recs = load_fasta_or_fastq(&rf, 30)?;
            let h_recs = load_fasta_or_fastq(&hf, 30)?;
            let r: Vec<ReadData> = r_recs
                .into_iter()
                .map(|(n, b, q)| ReadData::from_seq_qual(n, b, q))
                .collect();
            let h: Vec<HaplotypeData> = h_recs
                .into_iter()
                .map(|(n, b, _)| HaplotypeData::new(n, b))
                .collect();
            (r, h)
        }
        (None, None) => generate_synthetic_matrix(n_reads, n_haps, read_len, hap_len, seed),
        _ => return Err("provide both --reads-file and --haps-file, or neither for synthetic".to_string()),
    };

    let t0 = Instant::now();
    let res = score_matrix(&reads, &haps, threads, simd, precision);
    let elapsed_s = t0.elapsed().as_secs_f64();
    let elapsed_ms = elapsed_s * 1000.0;
    let gcups = if elapsed_s > 0.0 {
        (res.total_cells as f64) / (elapsed_s * 1.0e9)
    } else {
        0.0
    };

    let mut checksum = 0.0_f64;
    let mut finite_count = 0_usize;
    for &s in &res.scores {
        if s.is_finite() {
            checksum += s;
            finite_count += 1;
        }
    }

    if let Some(path) = dump_scores {
        let f = File::create(&path).map_err(|e| format!("failed to create '{}': {e}", path.display()))?;
        let mut w = BufWriter::new(f);
        writeln!(w, "read\thaplotype\tlog10_likelihood").map_err(|e| e.to_string())?;
        for (ri, r) in reads.iter().enumerate() {
            for (hi, h) in haps.iter().enumerate() {
                let v = res.scores[ri * haps.len() + hi];
                writeln!(w, "{}\t{}\t{v:.6}", r.name, h.name).map_err(|e| e.to_string())?;
            }
        }
    }

    if as_json {
        println!(
            "{{\"cmd\":\"pairhmm\",\"version\":\"{VERSION}\",\"reads\":{},\"haps\":{},\"threads\":{threads},\"simd\":\"{}\",\"simd_downgraded\":{},\"total_cells\":{},\"wall_ms\":{elapsed_ms:.3},\"gcups\":{gcups:.3},\"fallback_count\":{},\"finite_pairs\":{finite_count},\"score_sum\":{checksum:.6}}}",
            reads.len(),
            haps.len(),
            res.resolved_simd,
            res.simd_downgraded,
            res.total_cells,
            res.fallback_count,
        );
    } else {
        println!(
            "pairhmm reads={} haps={} threads={} simd={} wall_ms={elapsed_ms:.3} gcups={gcups:.3} fallback={} score_sum={checksum:.6}",
            reads.len(),
            haps.len(),
            threads,
            res.resolved_simd,
            res.fallback_count
        );
    }
    Ok(())
}

fn cmd_assemble(args: &[String]) -> Result<(), String> {
    let mut reads_file: Option<PathBuf> = None;
    let mut synthetic = false;
    let mut k = 25_usize;
    let mut min_support = 2_usize;
    let mut max_haplotypes = 64_usize;
    let mut seed = 7_u64;
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--reads-file" => reads_file = Some(PathBuf::from(next_arg(args, &mut i, "--reads-file")?)),
            "--synthetic" => synthetic = true,
            "--k" => k = next_arg(args, &mut i, "--k")?.parse().map_err(|_| "invalid --k")?,
            "--min-support" => min_support = next_arg(args, &mut i, "--min-support")?.parse().map_err(|_| "invalid --min-support")?,
            "--max-haplotypes" => max_haplotypes = next_arg(args, &mut i, "--max-haplotypes")?.parse().map_err(|_| "invalid --max-haplotypes")?,
            "--seed" => seed = next_arg(args, &mut i, "--seed")?.parse().map_err(|_| "invalid --seed")?,
            "--json" => as_json = true,
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            other => return Err(format!("unknown assemble argument: {other}")),
        }
        i += 1;
    }

    let reads: Vec<Vec<u8>> = if let Some(rf) = reads_file {
        load_fasta_or_fastq(&rf, 30)?
            .into_iter()
            .map(|(_, b, _)| b)
            .collect()
    } else if synthetic {
        synthetic_active_region_reads(seed).0
    } else {
        return Err("provide --reads-file <PATH> or --synthetic".to_string());
    };

    let t0 = Instant::now();
    let rep = assemble_local_debruijn(&reads, k, min_support, max_haplotypes)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if as_json {
        let haps_json: Vec<String> = rep
            .haplotypes
            .iter()
            .map(|h| {
                format!(
                    "{{\"length\":{},\"total_support\":{},\"min_support\":{},\"sequence\":\"{}\"}}",
                    h.length,
                    h.total_support,
                    h.min_support,
                    json_escape(&h.sequence)
                )
            })
            .collect();
        println!(
            "{{\"cmd\":\"assemble\",\"version\":\"{VERSION}\",\"reads\":{},\"k\":{},\"min_support\":{},\"nodes\":{},\"edges\":{},\"pruned_edges\":{},\"sources\":{},\"sinks\":{},\"wall_ms\":{elapsed_ms:.3},\"haplotypes\":[{}]}}",
            rep.num_reads,
            rep.k,
            rep.min_support,
            rep.num_nodes,
            rep.num_edges,
            rep.num_pruned_edges,
            rep.num_sources,
            rep.num_sinks,
            haps_json.join(",")
        );
    } else {
        println!(
            "assemble reads={} k={} nodes={} edges={} pruned={} sources={} sinks={} haplotypes={} wall_ms={elapsed_ms:.3}",
            rep.num_reads,
            rep.k,
            rep.num_nodes,
            rep.num_edges,
            rep.num_pruned_edges,
            rep.num_sources,
            rep.num_sinks,
            rep.haplotypes.len()
        );
        for (idx, h) in rep.haplotypes.iter().enumerate() {
            println!(
                "  hap_{idx}\tlen={}\ttotal_sup={}\tmin_sup={}\t{}",
                h.length, h.total_support, h.min_support, h.sequence
            );
        }
    }
    Ok(())
}

fn cmd_smoke(args: &[String]) -> Result<(), String> {
    let as_json = args.iter().any(|a| a == "--json");

    let (reads, haps) = generate_synthetic_matrix(32, 20, 120, 160, 123);
    let r_f64 = score_matrix(&reads, &haps, 1, SimdMode::Scalar, PrecisionMode::F64);
    let r_sc = score_matrix(&reads, &haps, 1, SimdMode::Scalar, PrecisionMode::Auto);
    let r_simd1 = score_matrix(&reads, &haps, 1, SimdMode::Auto, PrecisionMode::Auto);
    let r_simd4 = score_matrix(&reads, &haps, 4, SimdMode::Auto, PrecisionMode::Auto);

    let max_err_sc = max_abs_diff(&r_f64.scores, &r_sc.scores);
    let max_err_simd = max_abs_diff(&r_f64.scores, &r_simd1.scores);
    let det_err = max_abs_diff(&r_simd1.scores, &r_simd4.scores);

    if max_err_sc > 1.0e-4 || max_err_simd > 1.0e-4 || det_err > 0.0 {
        return Err(format!(
            "smoke parity failed: max_err_sc={max_err_sc:.3e} max_err_simd={max_err_simd:.3e} det_err={det_err:.3e}"
        ));
    }

    // Force f64 underflow fallback via high-divergence read.
    let div_read = ReadData::from_seq_qual(
        "div".to_string(),
        vec![b'A'; 120],
        vec![40; 120],
    );
    let div_hap = HaplotypeData::new("hap_t".to_string(), vec![b'T'; 120]);
    let div_res = score_matrix(
        std::slice::from_ref(&div_read),
        std::slice::from_ref(&div_hap),
        1,
        SimdMode::Auto,
        PrecisionMode::Auto,
    );
    let div_ref = pairhmm_log10_f64_ref(&div_read, &div_hap.bases);
    let div_err = (div_res.scores[0] - div_ref).abs();
    if div_res.fallback_count != 1 || div_err > 1.0e-12 {
        return Err(format!(
            "smoke fallback check failed: fb={} err={div_err:.3e}",
            div_res.fallback_count
        ));
    }

    let (pile, ref_s, alt_s) = synthetic_active_region_reads(7);
    let asm = assemble_local_debruijn(&pile, 25, 2, 16)?;
    let has_ref = asm.haplotypes.iter().any(|h| h.sequence == ref_s);
    let has_alt = asm.haplotypes.iter().any(|h| h.sequence == alt_s);
    if !has_ref || !has_alt || asm.num_pruned_edges == 0 {
        return Err(format!(
            "smoke assembly failed: has_ref={has_ref} has_alt={has_alt} pruned={}",
            asm.num_pruned_edges
        ));
    }

    if as_json {
        println!(
            "{{\"cmd\":\"smoke\",\"ok\":true,\"version\":\"{VERSION}\",\"simd\":\"{}\",\"max_err_scalar\":{max_err_sc:.3e},\"max_err_simd\":{max_err_simd:.3e},\"det_err_1v4\":{det_err:.3e},\"fallback_triggered\":{},\"fallback_err\":{div_err:.3e},\"asm_haps\":{},\"asm_pruned_edges\":{}}}",
            r_simd1.resolved_simd,
            div_res.fallback_count,
            asm.haplotypes.len(),
            asm.num_pruned_edges
        );
    } else {
        println!(
            "smoke OK simd={} max_err_scalar={max_err_sc:.3e} max_err_simd={max_err_simd:.3e} det_1v4={det_err:.3e} fallback_fb={} asm_haps={} pruned={}",
            r_simd1.resolved_simd,
            div_res.fallback_count,
            asm.haplotypes.len(),
            asm.num_pruned_edges
        );
    }
    Ok(())
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut m = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        if d > m {
            m = d;
        }
    }
    m
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_help();
        std::process::exit(2);
    }

    let res = match args[1].as_str() {
        "-h" | "--help" | "help" => {
            print_help();
            Ok(())
        }
        "-V" | "--version" => {
            println!("gatk-hc-fast {VERSION}");
            Ok(())
        }
        "pairhmm" => cmd_pairhmm(&args[2..]),
        "assemble" => cmd_assemble(&args[2..]),
        "smoke" => cmd_smoke(&args[2..]),
        other => Err(format!("unknown subcommand '{other}' (try --help)")),
    };

    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairhmm_exact_match_and_mismatch_parity() {
        let (reads, haps) = generate_synthetic_matrix(16, 25, 100, 140, 999);
        let r64 = score_matrix(&reads, &haps, 1, SimdMode::Scalar, PrecisionMode::F64);
        let r_sc = score_matrix(&reads, &haps, 1, SimdMode::Scalar, PrecisionMode::Auto);
        let r_auto = score_matrix(&reads, &haps, 1, SimdMode::Auto, PrecisionMode::Auto);
        let r_t4 = score_matrix(&reads, &haps, 4, SimdMode::Auto, PrecisionMode::Auto);

        assert!(max_abs_diff(&r64.scores, &r_sc.scores) < 1.0e-4);
        assert!(max_abs_diff(&r64.scores, &r_auto.scores) < 1.0e-4);
        assert_eq!(r_auto.scores, r_t4.scores);
    }

    #[test]
    fn pairhmm_variable_haplotype_lengths() {
        let reads = vec![
            ReadData::from_seq_qual("r1".into(), b"ACGTACGTACGTACGT".to_vec(), vec![30; 16]),
            ReadData::from_seq_qual("r2".into(), b"TTTTACGTACGTNNNN".to_vec(), vec![25; 16]),
        ];
        let mut haps = Vec::new();
        for i in 0..19 {
            let mut seq = b"ACGTACGTACGTACGTACGT".to_vec();
            seq.truncate(16 + (i % 5));
            haps.push(HaplotypeData::new(format!("h{i}"), seq));
        }
        let r64 = score_matrix(&reads, &haps, 1, SimdMode::Scalar, PrecisionMode::F64);
        let r_simd = score_matrix(&reads, &haps, 2, SimdMode::Auto, PrecisionMode::Auto);
        assert!(max_abs_diff(&r64.scores, &r_simd.scores) < 1.0e-4);
    }

    #[test]
    fn pairhmm_triggers_f64_fallback_on_underflow() {
        let r = ReadData::from_seq_qual("div".into(), vec![b'A'; 150], vec![40; 150]);
        let h = HaplotypeData::new("h".into(), vec![b'C'; 150]);
        let res = score_matrix(
            std::slice::from_ref(&r),
            std::slice::from_ref(&h),
            1,
            SimdMode::Auto,
            PrecisionMode::Auto,
        );
        let expected = pairhmm_log10_f64_ref(&r, &h.bases);
        assert_eq!(res.fallback_count, 1);
        assert!((res.scores[0] - expected).abs() < 1.0e-12);
    }

    #[test]
    fn debruijn_assembles_het_snp_and_deletion() {
        let (reads, ref_s, alt_s) = synthetic_active_region_reads(7);
        let rep = assemble_local_debruijn(&reads, 25, 2, 16).unwrap();
        assert!(rep.num_pruned_edges > 0);
        // Two separated bubbles (SNP at 32, 3bp del at 58..61, gap > k=25) yield 2x2=4 valid graph paths.
        assert_eq!(rep.haplotypes.len(), 4);
        let seqs: Vec<&str> = rep.haplotypes.iter().map(|h| h.sequence.as_str()).collect();
        assert!(seqs.contains(&ref_s.as_str()));
        assert!(seqs.contains(&alt_s.as_str()));
    }
}
