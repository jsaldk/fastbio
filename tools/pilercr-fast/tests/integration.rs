use pilercr_fast::cli::{parse_args, CliAction, Config, DeviceMode};
use pilercr_fast::crispr::scan_params;
use pilercr_fast::engine::detect_all;
use pilercr_fast::fasta::parse_fasta_bytes;
use pilercr_fast::gzip::{crc32, decompress_gzip, is_gzip};
use pilercr_fast::report::format_report;
use std::path::PathBuf;

fn make_synthetic_crispr(repeat: &str, n_copies: usize, spacer_len: usize, seed: u64) -> String {
    let mut rng = seed;
    let bases = [b'A', b'C', b'G', b'T'];
    let mut next_base = || {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        bases[((rng >> 32) & 3) as usize] as char
    };
    let mut seq = String::new();
    for _ in 0..400 {
        seq.push(next_base());
    }
    for i in 0..n_copies {
        seq.push_str(repeat);
        if i + 1 < n_copies {
            let sl = spacer_len + (i % 3);
            for _ in 0..sl {
                seq.push(next_base());
            }
        }
    }
    for _ in 0..400 {
        seq.push(next_base());
    }
    seq
}

#[test]
fn test_cli_validation_fail_closed() {
    assert!(parse_args(&[]).is_err());
    assert!(parse_args(&["-in".into(), "a.fa".into()]).is_err());
    assert!(parse_args(&["-out".into(), "a.out".into()]).is_err());
    assert!(parse_args(&[
        "-in".into(),
        "a.fa".into(),
        "-out".into(),
        "a.out".into(),
        "-minarray".into(),
        "abc".into()
    ])
    .is_err());
    assert!(parse_args(&[
        "-in".into(),
        "a.fa".into(),
        "-out".into(),
        "a.out".into(),
        "-minrepeat".into(),
        "50".into(),
        "-maxrepeat".into(),
        "30".into()
    ])
    .is_err());
    assert!(parse_args(&[
        "-in".into(),
        "a.fa".into(),
        "-out".into(),
        "a.out".into(),
        "-minspacer".into(),
        "40".into(),
        "-maxspacer".into(),
        "10".into()
    ])
    .is_err());
    assert!(parse_args(&[
        "-in".into(),
        "a.fa".into(),
        "-out".into(),
        "a.out".into(),
        "-minid".into(),
        "1.5".into()
    ])
    .is_err());
    assert!(parse_args(&[
        "-in".into(),
        "a.fa".into(),
        "-out".into(),
        "a.out".into(),
        "--threads".into(),
        "0".into()
    ])
    .is_err());
    assert!(parse_args(&[
        "-in".into(),
        "a.fa".into(),
        "-out".into(),
        "a.out".into(),
        "--device".into(),
        "tpu".into()
    ])
    .is_err());

    match parse_args(&["-options".into()]).unwrap() {
        CliAction::PrintHelp(s) => assert!(s.contains("-minrepeat")),
        _ => panic!("expected PrintHelp"),
    }
    match parse_args(&["--version".into()]).unwrap() {
        CliAction::PrintVersion(s) => assert!(s.contains("pilercr-fast")),
        _ => panic!("expected PrintVersion"),
    }
    match parse_args(&["-in".into(), "a.fa".into(), "-out".into(), "b.out".into()]).unwrap() {
        CliAction::Run(cfg) => {
            assert_eq!(cfg.device, DeviceMode::Cpu);
            assert_eq!(cfg.min_array, 3);
            assert_eq!(cfg.min_repeat, 16);
            assert_eq!(cfg.max_repeat, 64);
            assert_eq!(cfg.min_spacer, 8);
            assert_eq!(cfg.max_spacer, 64);
            assert!((cfg.min_id - 0.94).abs() < 1e-9);
        }
        _ => panic!("expected Run"),
    }
}

#[test]
fn test_detect_planted_crispr_and_reject_tandem() {
    let rep = "GTTTTAGAGCTATGCTGTTTTGAATGGTCCCAAAAC";
    let crispr = make_synthetic_crispr(rep, 8, 32, 0x1234_5678);
    let tandem_unit = "ACGTCTAGCTGACTGATCGTACGTAGCTAGCTGACTGATCGTACGTCGATCGTAGCTAGCTGAT";
    let tandem = tandem_unit.repeat(8);
    let homo = "A".repeat(400);
    let dinuc = "AT".repeat(200);

    let fa = format!(">contig1\n{crispr}\n>tandem\n{tandem}\n>homo\n{homo}\n>dinuc\n{dinuc}\n");
    let mut cfg = Config {
        in_path: PathBuf::from("test.fa"),
        out_path: PathBuf::from("test.out"),
        seq_path: Some(PathBuf::from("test.seq")),
        threads: 2,
        ..Default::default()
    };

    let (d_min, d_max, seed_k, vlen, vmin) = scan_params(&cfg);
    let parsed = parse_fasta_bytes(fa.as_bytes(), d_max as usize).unwrap();
    let arrays = detect_all(&parsed, &cfg, d_min, d_max, seed_k, vlen, vmin).unwrap();

    assert_eq!(arrays.len(), 1, "expected 1 CRISPR array, got {}", arrays.len());
    assert_eq!(arrays[0].contig_idx, 0);
    assert_eq!(arrays[0].copies.len(), 8);
    assert_eq!(String::from_utf8_lossy(&arrays[0].consensus_ungapped), rep);

    // Determinism: 1t vs 4t exact report equality
    let (rep_2t, seq_2t) = format_report(&arrays, &parsed.contigs, &cfg);
    cfg.threads = 1;
    let arrays_1t = detect_all(&parsed, &cfg, d_min, d_max, seed_k, vlen, vmin).unwrap();
    let (rep_1t, seq_1t) = format_report(&arrays_1t, &parsed.contigs, &cfg);
    assert_eq!(rep_2t, rep_1t);
    assert_eq!(seq_2t, seq_1t);
    assert!(rep_2t.contains("1 putative CRISPR arrays found."));
    assert!(rep_2t.contains("DETAIL REPORT"));
    assert!(rep_2t.contains("SUMMARY BY SIMILARITY"));
    assert!(rep_2t.contains("SUMMARY BY POSITION"));
    assert!(seq_2t.contains(rep));
}

#[test]
fn test_threshold_sensitivity_and_trimseqs() {
    let rep = "GTTCCTAATGTACCGTGTGGAGTTGAAACC";
    let rc_rep = "GGTTTCAACTCCACACGGTACATTAGGAAC";
    let c1 = make_synthetic_crispr(rep, 4, 34, 0xAAAA_0001);
    let c2 = make_synthetic_crispr(rc_rep, 6, 34, 0xBBBB_0002);
    let fa = format!(">c1\n{c1}\n>c2\n{c2}\n");

    let mut cfg = Config {
        in_path: PathBuf::from("sim.fa"),
        out_path: PathBuf::from("sim.out"),
        seq_path: Some(PathBuf::from("sim.seq")),
        trim_seqs: true,
        threads: 2,
        ..Default::default()
    };

    let (d_min, d_max, seed_k, vlen, vmin) = scan_params(&cfg);
    let parsed = parse_fasta_bytes(fa.as_bytes(), d_max as usize).unwrap();
    let arrays = detect_all(&parsed, &cfg, d_min, d_max, seed_k, vlen, vmin).unwrap();
    assert_eq!(arrays.len(), 2);
    let (report, seq_fa) = format_report(&arrays, &parsed.contigs, &cfg);
    // Reverse-complement family should group together with '-' strand and trimseqs to 1 entry
    assert!(report.contains(" -  "));
    assert_eq!(seq_fa.lines().filter(|l| l.starts_with('>')).count(), 1);

    // Raising -minarray to 5 should exclude c1 (4 copies) and keep only c2 (6 copies)
    cfg.min_array = 5;
    let arrays5 = detect_all(&parsed, &cfg, d_min, d_max, seed_k, vlen, vmin).unwrap();
    assert_eq!(arrays5.len(), 1);
    assert_eq!(arrays5[0].contig_idx, 1);
}

#[test]
fn test_gzip_stored_roundtrip() {
    let payload = b">seq1\nACGTACGTACGT\n";
    let crc = crc32(payload);
    let len = payload.len() as u16;
    let nlen = !len;
    let mut gz = vec![0x1f, 0x8b, 0x08, 0x00, 0, 0, 0, 0, 0, 0xff];
    gz.push(0x01);
    gz.extend_from_slice(&len.to_le_bytes());
    gz.extend_from_slice(&nlen.to_le_bytes());
    gz.extend_from_slice(payload);
    gz.extend_from_slice(&crc.to_le_bytes());
    gz.extend_from_slice(&(payload.len() as u32).to_le_bytes());

    assert!(is_gzip(&gz));
    let dec = decompress_gzip(&gz).unwrap();
    assert_eq!(dec, payload);
}
