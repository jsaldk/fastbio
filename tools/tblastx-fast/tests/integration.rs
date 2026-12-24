use tblastx_fast::cli::parse_args;
use tblastx_fast::engine::run_search;
use tblastx_fast::output::write_results;
use tblastx_fast::simd;

fn make_temp_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("tblastx_fast_test_{}_{}", name, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn cli_fail_closed_validation() {
    let bad_cases: &[&[&str]] = &[
        &["tblastx-fast"],
        &["tblastx-fast", "-query", "q.fa", "-db", "d", "-subject", "s.fa"],
        &["tblastx-fast", "-query", "q.fa", "-subject", "s.fa", "-matrix", "NOPE"],
        &["tblastx-fast", "-query", "q.fa", "-subject", "s.fa", "-query_gencode", "99"],
        &["tblastx-fast", "-query", "q.fa", "-subject", "s.fa", "-db_gencode", "7"],
        &["tblastx-fast", "-query", "q.fa", "-subject", "s.fa", "-outfmt", "99"],
        &["tblastx-fast", "-query", "q.fa", "-subject", "s.fa", "-outfmt", "6 badcol"],
        &["tblastx-fast", "-query", "q.fa", "-subject", "s.fa", "-strand", "sideways"],
        &["tblastx-fast", "-query", "q.fa", "-subject", "s.fa", "-evalue", "-1"],
        &["tblastx-fast", "-query", "q.fa", "-subject", "s.fa", "--device", "tpu"],
        &["tblastx-fast", "-query", "q.fa", "-subject", "s.fa", "--bogus-flag"],
    ];
    for case in bad_cases {
        let args: Vec<String> = case.iter().map(|s| s.to_string()).collect();
        assert!(parse_args(&args).is_err(), "expected failure for {:?}", case);
    }
}

#[test]
fn six_frame_coords_and_simd_determinism() {
    let dir = make_temp_dir("sixframe");
    // 120 nt real coding-like DNA sequence
    let dna = "ATGGTTCAGCTGATCCACGATTCTACCGGAAGAGATATAACCACCTTTCTCCATCTGGACCGCGGTTCTGAGTTGGTCGATCACCATTGCTTTTTCTTCTTCGAGGGACCTAGGTCGCAC";
    let rc: String = dna
        .chars()
        .rev()
        .map(|c| match c {
            'A' => 'T',
            'T' => 'A',
            'C' => 'G',
            'G' => 'C',
            _ => 'N',
        })
        .collect();

    let qpath = dir.join("q.fna");
    let spath = dir.join("s.fna");
    std::fs::write(&qpath, format!(">q1\n{dna}\n")).unwrap();
    std::fs::write(&spath, format!(">s_fwd\n{dna}\n>s_rc\n{rc}\n>s_sh1\nC{dna}\n")).unwrap();

    let run_with = |simd_lvl: &str, threads: &str| -> String {
        let args: Vec<String> = [
            "tblastx-fast",
            "-query",
            qpath.to_str().unwrap(),
            "-subject",
            spath.to_str().unwrap(),
            "-seg",
            "no",
            "-sum_stats",
            "false",
            "-evalue",
            "1e-5",
            "-num_threads",
            threads,
            "--simd",
            simd_lvl,
            "-outfmt",
            "6 qseqid sseqid qframe sframe qstart qend sstart send length pident score bitscore evalue",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let cfg = parse_args(&args).unwrap();
        let (res, mat, db, th, win) = run_search(&cfg).unwrap();
        let mut buf = Vec::new();
        write_results(&mut buf, &res, &cfg, &mat, &db, th, win).unwrap();
        String::from_utf8(buf).unwrap()
    };

    let out_scalar_1t = run_with("scalar", "1");
    let out_auto_1t = run_with("auto", "1");
    let out_auto_4t = run_with("auto", "4");

    assert_eq!(out_scalar_1t, out_auto_1t, "scalar vs auto mismatch");
    assert_eq!(out_scalar_1t, out_auto_4t, "1t vs 4t mismatch");

    // Verify exact +1/+1, +1/-1, +1/+2 hits exist with exact 1-based coords
    assert!(out_scalar_1t.contains("q1\ts_fwd\t1\t1\t1\t120\t1\t120\t40\t100.000"));
    assert!(out_scalar_1t.contains("q1\ts_rc\t1\t-1\t1\t120\t120\t1\t40\t100.000"));
    assert!(out_scalar_1t.contains("q1\ts_sh1\t1\t2\t1\t120\t2\t121\t40\t100.000"));

    // Reset override
    simd::set_override(None);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn all_five_matrices_and_outfmt_modes() {
    let dir = make_temp_dir("matrices");
    let dna = "ATGTGGTTTTACTGGTGGTTTTACTGGTGGTTTTACTGGTGGTACTGGTGGTTTTACTGGTGGTTTTACTGGTGG";
    let qpath = dir.join("q.fna");
    std::fs::write(&qpath, format!(">q1 test query\n{dna}\n")).unwrap();

    for mat_name in ["BLOSUM62", "BLOSUM45", "BLOSUM80", "PAM30", "PAM70"] {
        for fmt in ["0", "6", "7", "10"] {
            let args: Vec<String> = [
                "tblastx-fast",
                "-query",
                qpath.to_str().unwrap(),
                "-subject",
                qpath.to_str().unwrap(),
                "-seg",
                "no",
                "-matrix",
                mat_name,
                "-outfmt",
                fmt,
            ]
            .iter()
            .map(|s| s.to_string())
            .collect();
            let cfg = parse_args(&args).unwrap();
            let (res, mat, db, th, win) = run_search(&cfg).unwrap();
            let mut buf = Vec::new();
            write_results(&mut buf, &res, &cfg, &mat, &db, th, win).unwrap();
            let s = String::from_utf8(buf).unwrap();
            assert!(!s.is_empty(), "empty output for {mat_name} outfmt {fmt}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
