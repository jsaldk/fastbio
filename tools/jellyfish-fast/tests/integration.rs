use jellyfish_fast::cli::{self, Command};
use jellyfish_fast::counter;
use jellyfish_fast::db::DbReader;
use jellyfish_fast::gzip::GzipReader;
use jellyfish_fast::simd::{configure_simd, extract_kmers, JfKmerState, SimdMode};
use jellyfish_fast::subcmd;
use std::fs;
use std::io::Read;
use std::path::PathBuf;
use std::process::Command as ProcCmd;

fn temp_dir(name: &str) -> PathBuf {
    let base = std::env::var("CARGO_TARGET_TMPDIR")
        .or_else(|_| std::env::var("TMPDIR"))
        .unwrap_or_else(|_| "/var/tmp".into());
    let d = PathBuf::from(base).join(format!("jf_test_{}_{}", name, std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn simd_scalar_matches_avx2_and_auto() {
    let seq = b"ACGTACGTacgtNACGTACGTACGTACGTACGTACGTACGTACGTACGTTTGCAACGTACGTUACGTTTTTAAAAACGTACGTACGTACGTACGTACGTACGTACGT";
    let qual = b"IIIIIIIIIIIIII!!!IIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII";
    for &k in &[1usize, 4, 15, 21, 31] {
        for &canonical in &[false, true] {
            for &min_q in &[0u8, b'5'] {
                configure_simd(SimdMode::Scalar).unwrap();
                let mut st_s = JfKmerState::default();
                let mut out_s = Vec::new();
                extract_kmers(seq, Some(qual), min_q, k, canonical, &mut st_s, &mut out_s);

                configure_simd(SimdMode::Auto).unwrap();
                let mut st_a = JfKmerState::default();
                let mut out_a = Vec::new();
                extract_kmers(seq, Some(qual), min_q, k, canonical, &mut st_a, &mut out_a);

                assert_eq!(out_s, out_a, "mismatch for k={k} canonical={canonical} min_q={min_q}");
            }
        }
    }
}

#[test]
fn gzip_reader_roundtrip_real_gzip() {
    let dir = temp_dir("gzip");
    let raw_path = dir.join("sample.fa");
    let mut payload = String::new();
    for i in 0..200 {
        payload.push_str(&format!(">seq_{i}\nACGTACGTACGTACGTACGTACGTACGTACGT\nTTTTAAAACCCCGGGGACGT\n"));
    }
    fs::write(&raw_path, &payload).unwrap();
    let gz_path = dir.join("sample.fa.gz");
    let gz_out = ProcCmd::new("gzip")
        .arg("-c")
        .arg(&raw_path)
        .output()
        .expect("gzip command required for test");
    assert!(gz_out.status.success());
    fs::write(&gz_path, &gz_out.stdout).unwrap();

    let mut gr = GzipReader::new(fs::File::open(&gz_path).unwrap()).unwrap();
    let mut decoded = String::new();
    gr.read_to_string(&mut decoded).unwrap();
    assert_eq!(decoded, payload);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn end_to_end_count_stats_histo_dump_query_merge_info() {
    let dir = temp_dir("e2e");
    let fa1 = dir.join("a.fa");
    let fa2 = dir.join("b.fa");
    fs::write(&fa1, ">s1\nACGTACGTacgtNACGT\n>s2\nTTTTAAAAACGT\n").unwrap();
    fs::write(&fa2, ">s3\nACGTACGTACGT\n").unwrap();

    let jf1 = dir.join("a.jf");
    let jf2 = dir.join("b.jf");
    let jfm = dir.join("m.jf");

    // Count canonical k=4
    let argv1: Vec<String> = vec![
        "jellyfish-fast", "count", "-m", "4", "-s", "1K", "-t", "2", "-C",
        "-o", jf1.to_str().unwrap(), fa1.to_str().unwrap(),
    ].into_iter().map(String::from).collect();
    if let Command::Count(opts) = cli::parse_args(&argv1).unwrap() {
        let h = counter::run_count(&opts).unwrap();
        assert_eq!(h.k, 4);
        assert!(h.canonical);
        assert_eq!(h.unique, 3);
        assert_eq!(h.distinct, 8);
        assert_eq!(h.total, 19);
        assert_eq!(h.max_count, 5);
    } else {
        panic!("expected Count");
    }

    // Count second file
    let argv2: Vec<String> = vec![
        "jellyfish-fast", "count", "-m", "4", "-s", "1K", "-t", "1", "-C",
        "-o", jf2.to_str().unwrap(), fa2.to_str().unwrap(),
    ].into_iter().map(String::from).collect();
    if let Command::Count(opts) = cli::parse_args(&argv2).unwrap() {
        counter::run_count(&opts).unwrap();
    }

    // Merge sum
    let argvm: Vec<String> = vec![
        "jellyfish-fast", "merge", "-o", jfm.to_str().unwrap(),
        jf1.to_str().unwrap(), jf2.to_str().unwrap(),
    ].into_iter().map(String::from).collect();
    if let Command::Merge(opts) = cli::parse_args(&argvm).unwrap() {
        subcmd::run_merge(&opts).unwrap();
    }
    let dbm = DbReader::open(&jfm).unwrap();
    assert_eq!(dbm.header.total, 19 + 9);

    // Dump column to file and check sorted order
    let dump_out = dir.join("dump.txt");
    let argvd: Vec<String> = vec![
        "jellyfish-fast", "dump", "-c", "-o", dump_out.to_str().unwrap(), jf1.to_str().unwrap(),
    ].into_iter().map(String::from).collect();
    if let Command::Dump(opts) = cli::parse_args(&argvd).unwrap() {
        subcmd::run_dump(&opts).unwrap();
    }
    let dump_txt = fs::read_to_string(&dump_out).unwrap();
    assert_eq!(
        dump_txt,
        "AAAA 3\nAAAC 1\nAACG 1\nACGT 5\nCGTA 4\nGTAC 2\nTAAA 2\nTTAA 1\n"
    );

    // Stats output format
    let stats_out = dir.join("stats.txt");
    let argvs: Vec<String> = vec![
        "jellyfish-fast", "stats", "-o", stats_out.to_str().unwrap(), jf1.to_str().unwrap(),
    ].into_iter().map(String::from).collect();
    if let Command::Stats(opts) = cli::parse_args(&argvs).unwrap() {
        subcmd::run_stats(&opts).unwrap();
    }
    assert_eq!(
        fs::read_to_string(&stats_out).unwrap(),
        "Unique:    3\nDistinct:  8\nTotal:     19\nMax_count: 5\n"
    );

    // Query canonical both strands
    let q_out = dir.join("q.txt");
    let argvq: Vec<String> = vec![
        "jellyfish-fast", "query", "-o", q_out.to_str().unwrap(),
        jf1.to_str().unwrap(), "TTTT", "AAAA", "TACG", "GGGG",
    ].into_iter().map(String::from).collect();
    if let Command::Query(opts) = cli::parse_args(&argvq).unwrap() {
        subcmd::run_query(&opts).unwrap();
    }
    assert_eq!(
        fs::read_to_string(&q_out).unwrap(),
        "AAAA 3\nAAAA 3\nCGTA 4\nCCCC 0\n"
    );

    // Histo
    let h_out = dir.join("h.txt");
    let argvh: Vec<String> = vec![
        "jellyfish-fast", "histo", "-l", "1", "-h", "5", "-i", "2", "-f",
        "-o", h_out.to_str().unwrap(), jf1.to_str().unwrap(),
    ].into_iter().map(String::from).collect();
    if let Command::Histo(opts) = cli::parse_args(&argvh).unwrap() {
        subcmd::run_histo(&opts).unwrap();
    }
    assert_eq!(
        fs::read_to_string(&h_out).unwrap(),
        "0 3\n2 3\n4 2\n6 0\n"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn fail_closed_on_invalid_cli_and_corrupt_db() {
    assert!(cli::parse_args(&["jellyfish-fast".into()]).is_err());
    assert!(cli::parse_args(&["jellyfish-fast".into(), "bogus".into()]).is_err());
    assert!(cli::parse_args(&["jellyfish-fast".into(), "count".into(), "-m".into(), "0".into(), "a.fa".into()]).is_err());
    assert!(cli::parse_args(&["jellyfish-fast".into(), "count".into(), "-m".into(), "32".into(), "a.fa".into()]).is_err());
    assert!(cli::parse_args(&["jellyfish-fast".into(), "count".into(), "a.fa".into()]).is_err());

    let dir = temp_dir("corrupt");
    let bad = dir.join("bad.jf");
    fs::write(&bad, b"NOT_A_VALID_JFST_FILE").unwrap();
    assert!(DbReader::open(&bad).is_err());
    let _ = fs::remove_dir_all(&dir);
}
