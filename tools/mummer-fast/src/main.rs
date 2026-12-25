mod delta;
mod delta_filter;
mod fasta;
mod mummer;
mod nucmer;
mod sais;
mod show_coords;
mod show_snps;
mod simd;

use std::env;
use std::path::Path;
use std::process;

const VERSION: &str = "0.2.0";

fn print_top_help() {
    println!(
        "mummer-fast v{} (SIMD: {})\n\
         Accelerated multi-call drop-in replacement for MUMmer 3.22.\n\n\
         Usage:\n\
         \x20 mummer-fast <command> [options] ...\n\
         \x20 <command> [options] ...   (via multi-call symlink)\n\n\
         Commands:\n\
         \x20 mummer        find maximal exact matches (MEMs/MUMs)\n\
         \x20 nucmer        align nucleotide sequences and emit .delta alignments\n\
         \x20 delta-filter  filter .delta alignments by identity, length, uniqueness, LIS\n\
         \x20 show-coords   format alignment coordinate tables from .delta files\n\
         \x20 show-snps     extract SNPs and indels from .delta files + FASTA sequences\n\n\
         Global options:\n\
         \x20 -h, --help     show this help\n\
         \x20 -V, --version  show version and SIMD level",
        VERSION,
        simd::simd_level_name()
    );
}

fn normalize_cmd(raw: &str) -> &str {
    let base = Path::new(raw)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(raw);
    let stripped = base
        .strip_suffix("-fast")
        .or_else(|| base.strip_suffix("_fast"))
        .unwrap_or(base);
    stripped
}

fn init_default_threads() {
    // Cap default thread pool at 16 threads unless overridden by a tool's -t flag.
    // Note: if a tool calls build_global() with explicit -t, we only want to cap defaults
    // AFTER parsing args; so tools that don't pass -t fall back to Rayon's pool initialized here
    // only when not explicitly set. We instead let each tool or env var control threads,
    // and cap default via RAYON_NUM_THREADS if unset before any Rayon work runs.
    if env::var_os("RAYON_NUM_THREADS").is_none() {
        let avail = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let default_t = avail.min(16);
        // Set thread pool only if no explicit -t flag is present in argv.
        let has_t = env::args().any(|a| a == "-t" || a == "--threads" || a.starts_with("--threads="));
        if !has_t {
            let _ = rayon::ThreadPoolBuilder::new()
                .num_threads(default_t)
                .build_global();
        }
    }
}

fn main() {
    let argv: Vec<String> = env::args().collect();
    let argv0 = argv.first().map(|s| s.as_str()).unwrap_or("mummer-fast");
    let invoked = normalize_cmd(argv0);

    let (cmd, rest): (&str, &[String]) = match invoked {
        "nucmer" | "delta-filter" | "show-coords" | "show-snps" => (invoked, &argv[1..]),
        "mummer" => {
            // Distinguish `mummer-fast <subcmd> ...` from symlink `mummer ...`
            let is_base_mummer_fast = Path::new(argv0)
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|b| b == "mummer-fast" || b == "mummer_fast");
            if is_base_mummer_fast {
                match argv.get(1).map(|s| s.as_str()) {
                    None | Some("-h") | Some("--help") | Some("-help") => {
                        print_top_help();
                        return;
                    }
                    Some("-V") | Some("--version") => {
                        println!(
                            "mummer-fast v{} (SIMD: {})",
                            VERSION,
                            simd::simd_level_name()
                        );
                        return;
                    }
                    Some(sub) => {
                        let sub_norm = normalize_cmd(sub);
                        match sub_norm {
                            "mummer" | "nucmer" | "delta-filter" | "show-coords" | "show-snps" => {
                                (sub_norm, &argv[2..])
                            }
                            _ => {
                                if sub.starts_with('-') || argv.len() >= 3 {
                                    ("mummer", &argv[1..])
                                } else {
                                    eprintln!("error: unknown subcommand '{}'\n", sub);
                                    print_top_help();
                                    process::exit(1);
                                }
                            }
                        }
                    }
                }
            } else {
                ("mummer", &argv[1..])
            }
        }
        _ => {
            match argv.get(1).map(|s| s.as_str()) {
                None | Some("-h") | Some("--help") | Some("-help") => {
                    print_top_help();
                    return;
                }
                Some("-V") | Some("--version") => {
                    println!(
                        "mummer-fast v{} (SIMD: {})",
                        VERSION,
                        simd::simd_level_name()
                    );
                    return;
                }
                Some(sub) => {
                    let sub_norm = normalize_cmd(sub);
                    match sub_norm {
                        "mummer" | "nucmer" | "delta-filter" | "show-coords" | "show-snps" => {
                            (sub_norm, &argv[2..])
                        }
                        _ => {
                            eprintln!("error: unknown subcommand '{}'\n", sub);
                            print_top_help();
                            process::exit(1);
                        }
                    }
                }
            }
        }
    };

    if matches!(cmd, "mummer" | "nucmer" | "show-snps") {
        init_default_threads();
    }

    let res = match cmd {
        "mummer" => mummer::run(rest),
        "nucmer" => nucmer::run(rest),
        "delta-filter" => delta_filter::run(rest),
        "show-coords" => show_coords::run(rest),
        "show-snps" => show_snps::run(rest),
        _ => unreachable!(),
    };

    if let Err(err) = res {
        eprintln!("error: {}", err);
        process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sais_and_lcp_basic() {
        let idx = sais::SuffixIndex::build(b"banana\x01anana\x00".to_vec());
        assert_eq!(idx.sa.len(), idx.text.len());
        // Verify sorted suffixes
        for i in 1..idx.sa.len() {
            let a = &idx.text[idx.sa[i - 1] as usize..];
            let b = &idx.text[idx.sa[i] as usize..];
            assert!(a < b, "SA not sorted at {}: {:?} >= {:?}", i, a, b);
            let true_lcp = a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count();
            assert_eq!(idx.lcp[i] as usize, true_lcp);
        }
        // Verify ISA
        for (rank, &pos) in idx.sa.iter().enumerate() {
            assert_eq!(idx.isa[pos as usize] as usize, rank);
        }
        // Verify parallel SA builder matches SA-IS identically on 150 kb synthetic DNA with repeats
        let mut big = Vec::with_capacity(150_005);
        let mut x: u64 = 0x1234_5678_9ABC_DEF0;
        let lut = [b'a', b'c', b'g', b't'];
        for _ in 0..140_000 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            big.push(lut[((x >> 32) & 3) as usize]);
        }
        let rep = big[1000..1500].to_vec();
        big.extend_from_slice(&rep);
        big.push(0x01);
        big.extend_from_slice(&rep);
        big.push(0x00);
        let idx_par = sais::SuffixIndex::build(big.clone());
        let sa_ref = sais::sais_u8(&big);
        assert_eq!(idx_par.sa, sa_ref);
    }

    #[test]
    fn test_simd_kernels() {
        let a = b"acgtacgtacgtacgtacgtacgtacgtacgtacgtacgtacgtacgtacgtacgtacgtacgtXXXX";
        let b = b"acgtacgtacgtacgtacgtacgtacgtacgtacgtacgtacgtacgtacgtacgtacgtacgtYYYY";
        assert_eq!(simd::lcp_extend(a, b), 64);
        let ar = b"XXXXacgtacgtacgtacgtacgtacgtacgtacgtacgtacgtacgtacgtacgtacgtacgtacgt";
        let br = b"YYYYacgtacgtacgtacgtacgtacgtacgtacgtacgtacgtacgtacgtacgtacgtacgtacgt";
        assert_eq!(simd::lcp_extend_rev(ar, br), 64);
        assert_eq!(simd::lcp_extend_rev(b"abc", b"xyz"), 0);
        assert_eq!(simd::lcp_extend_rev(b"abc", b"abc"), 3);
        assert_eq!(simd::count_mismatches(a, b), 4);
        let rc = simd::revcomp(b"ACGTacgtNN");
        assert_eq!(&rc, b"NNacgtACGT");
        let mut low = b"AcGtXyZ".to_vec();
        simd::to_lower_in_place(&mut low);
        assert_eq!(&low, b"acgtxyz");
        simd::to_upper_in_place(&mut low);
        assert_eq!(&low, b"ACGTXYZ");
    }

    #[test]
    fn test_fasta_validation() {
        assert!(fasta::parse_fasta_bytes(b"", fasta::SeqCase::Lower, "empty").is_err());
        assert!(fasta::parse_fasta_bytes(b"ACGT\n", fasta::SeqCase::Lower, "nohdr").is_err());
        assert!(fasta::parse_fasta_bytes(b">\nACGT\n", fasta::SeqCase::Lower, "noid").is_err());
        assert!(fasta::parse_fasta_bytes(b">a\n", fasta::SeqCase::Lower, "noseq").is_err());
        let ok = fasta::parse_fasta_bytes(b">a desc\nACGT\nTGCA\n", fasta::SeqCase::Lower, "ok")
            .unwrap();
        assert_eq!(ok.len(), 1);
        assert_eq!(ok[0].id, "a");
        assert_eq!(&ok[0].seq, b"acgttgca");
    }

    #[test]
    fn test_delta_validation() {
        assert!(delta::parse_delta_bytes(b"", "empty").is_err());
        assert!(delta::parse_delta_bytes(b"a b\nBADTYPE\n", "bad").is_err());
        assert!(delta::parse_delta_bytes(b"a b\nNUCMER\n>r q 10 10\n1 10 1 10 0 0 0\n", "trunc").is_err());
        let ok = delta::parse_delta_bytes(
            b"r.fa q.fa\nNUCMER\n>r1 q1 100 100\n1 100 1 100 2 2 0\n-50\n0\n",
            "ok",
        )
        .unwrap();
        assert_eq!(ok.records.len(), 1);
        assert_eq!(ok.records[0].aligns[0].deltas, vec![-50]);
    }
}
