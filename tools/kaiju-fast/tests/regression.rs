// Copyright (c) 2026 jsaldk
// Licensed under GPL-3.0-or-later

use flate2::write::GzEncoder;
use flate2::Compression;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

fn bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_kaiju-fast"))
}

fn make_temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "kaiju_fast_test_{}_{}",
        name,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_tiny_db(dir: &Path) -> (PathBuf, PathBuf, PathBuf) {
    let nodes = dir.join("nodes.dmp");
    let names = dir.join("names.dmp");
    let faa = dir.join("db.faa");

    fs::write(
        &nodes,
        "1\t|\t1\t|\tno rank\t|\n\
         2\t|\t1\t|\tsuperkingdom\t|\n\
         1224\t|\t2\t|\tphylum\t|\n\
         561\t|\t1224\t|\tgenus\t|\n\
         562\t|\t561\t|\tspecies\t|\n\
         570\t|\t1224\t|\tgenus\t|\n\
         573\t|\t570\t|\tspecies\t|\n",
    )
    .unwrap();

    fs::write(
        &names,
        "1\t|\troot\t|\t\t|\tscientific name\t|\n\
         2\t|\tBacteria\t|\t\t|\tscientific name\t|\n\
         1224\t|\tProteobacteria\t|\t\t|\tscientific name\t|\n\
         561\t|\tEscherichia\t|\t\t|\tscientific name\t|\n\
         562\t|\tEscherichia coli\t|\t\t|\tscientific name\t|\n\
         570\t|\tKlebsiella\t|\t\t|\tscientific name\t|\n\
         573\t|\tKlebsiella pneumoniae\t|\t\t|\tscientific name\t|\n",
    )
    .unwrap();

    fs::write(
        &faa,
        ">1_562\nMKTLILAVLLAGFAAAQAPKDNTWYTGAKLGWSQYHDTGFINNNGPTHENQLGAGAFGGYQVNPYVGFEMGYDWLGRMPYKGSVENGAYKAQGVQLTAKLGYPITDDLDIYTRLGGMVWRADTKSNVYGKNHDTGVSPVFAGGVEYAITPEIATRLEYQWTNNIGDAHTIGTRPDNGMLSLGVSYRFGQGEAAPVVAPAPAPAPEVQTKHFTLKSDVLFNFNKATLKPEGQAALDQLYSQLSNLDPKDGSVVVLGYTDRIGSDAYNQGLSERRAQSVVDYLISKGIPADKISARGMGESNPVTGNTCDNVKQRAALIDCLAPDRRVEIEVKGIKDVVTQPQA\n\
         >2_573\nMKKTAIAIAVALAGFATVAQAAPKDNTWYAGAKLGWSQYHDTGFYGNGFQNNNGPTRNDQLGAGAFGGYQVNPYLGFEMGYDWLGRMPYKGSVENGAYKAQGVQLTAKLGYPITDDLDIYTRLGGMVWRADSKGNYASTGVSRSEHDTGVSPVFAGGVEWAVTRDIATRLEYQWVNNIGDAGTVGTRPDNGMLSLGVSYRFGQEDVAPVVAPAPAPAPEVATKHFTLKSDVLFNFNKATLKPEGQQALDQLYTQLSNMDPKDGSAVVLGYTDRIGSEQYNQKLSEKRAQSVVDYLVAKGIPAGKISARGMGESNPVTGNTCDNVKARAALIDCLAPDRRVEIEVKGVKDVVTQPQA\n",
    )
    .unwrap();

    let prefix = dir.join("db");
    let st1 = Command::new(bin_path())
        .args([
            "mkbwt",
            "-n",
            "2",
            "-a",
            "ACDEFGHIKLMNPQRSTVWY",
            "-o",
            prefix.to_str().unwrap(),
            faa.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st1.success(), "mkbwt failed");

    let st2 = Command::new(bin_path())
        .args(["mkfmi", prefix.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(st2.success(), "mkfmi failed");

    (nodes, names, dir.join("db.fmi"))
}

#[test]
fn test_variable_length_l_to_l_minus_2_and_qual_plus_cli() {
    let dir = make_temp_dir("varlen");
    let (nodes, _names, fmi) = write_tiny_db(&dir);

    // 45 bp -> 43 bp (L -> L-2) -> 41 bp with qual[0] == '+' (Q=10)
    // ATG AAA ACC CTG ATT CTG GCG GTG CTG CTG GCG GGC TTT GCG GCG = MKTLILAVLLAGFAA (15 AA, exact hit to 562)
    let fq = dir.join("varlen.fq");
    let seq1 = "ATGAAAACCCTGATTCTGGCGGTGCTGCTGGCGGGCTTTGCGGCG"; // 45 bp
    let seq2 = "ATGAAAACCCTGATTCTGGCGGTGCTGCTGGCGGGCTTTGCGG"; // 43 bp (L -> L-2)
    let seq3 = "ATGAAAACCCTGATTCTGGCGGTGCTGCTGGCGGGCTTTGC"; // 41 bp (L -> L-2 again)
    let q1 = format!("+{}", "I".repeat(seq1.len() - 1));
    let q2 = format!("++{}", "I".repeat(seq2.len() - 2));
    let q3 = format!("+{}", "I".repeat(seq3.len() - 1));
    fs::write(
        &fq,
        format!(
            "@r1\n{}\n+\n{}\n@r2\n{}\n+\n{}\n@r3\n{}\n+\n{}\n",
            seq1, q1, seq2, q2, seq3, q3
        ),
    )
    .unwrap();

    // Also test .gz input
    let fq_gz = dir.join("varlen.fq.gz");
    {
        let f = File::create(&fq_gz).unwrap();
        let mut enc = GzEncoder::new(f, Compression::fast());
        enc.write_all(&fs::read(&fq).unwrap()).unwrap();
        enc.finish().unwrap();
    }

    let out1 = dir.join("out_1t.tsv");
    let out4 = dir.join("out_4t.tsv");
    let out_gz = dir.join("out_gz.tsv");

    for (inp, outp, z) in [(&fq, &out1, "1"), (&fq, &out4, "4"), (&fq_gz, &out_gz, "4")] {
        let st = Command::new(bin_path())
            .args([
                "-t",
                nodes.to_str().unwrap(),
                "-f",
                fmi.to_str().unwrap(),
                "-i",
                inp.to_str().unwrap(),
                "-o",
                outp.to_str().unwrap(),
                "-z",
                z,
            ])
            .status()
            .unwrap();
        assert!(st.success(), "kaiju failed for z={}", z);
    }

    let s1 = fs::read_to_string(&out1).unwrap();
    let s4 = fs::read_to_string(&out4).unwrap();
    let sgz = fs::read_to_string(&out_gz).unwrap();
    assert_eq!(s1, s4, "-z 1 and -z 4 outputs must be byte-identical");
    assert_eq!(s1, sgz, "plain and .gz outputs must be byte-identical");
    assert_eq!(s1.lines().count(), 3);
    for line in s1.lines() {
        assert!(line.starts_with("C\t"), "expected hit, got: {}", line);
        assert!(line.ends_with("\t562"), "expected taxon 562, got: {}", line);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_malformed_inputs_fail_fast_no_deadlock() {
    let dir = make_temp_dir("deadlock");
    let (nodes, _names, fmi) = write_tiny_db(&dir);

    let trunc_fq = dir.join("trunc.fq");
    fs::write(&trunc_fq, "@r1\nACGTACGTACGT\n+\n").unwrap(); // missing qual line

    let bad_fq = dir.join("bad.fq");
    fs::write(&bad_fq, "GARBAGE_NOT_FASTQ\nACGT\n").unwrap();

    let good_fq = dir.join("good.fq");
    fs::write(&good_fq, "@r1/1\nACGTACGTACGTACGTACGTACGTACGTACGTACGT\n+\nIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII\n").unwrap();

    let mismatch_r2 = dir.join("mismatch_r2.fq");
    fs::write(&mismatch_r2, "@other/2\nACGTACGTACGTACGTACGTACGTACGTACGTACGT\n+\nIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII\n").unwrap();

    let corrupt_fmi = dir.join("corrupt.fmi");
    fs::write(&corrupt_fmi, b"NOT_A_VALID_FMI_HEADER_123456").unwrap();

    let bad_fa = dir.join("bad.fa");
    fs::write(&bad_fa, "GARBAGE_NOT_FASTA\nMKTLILAVLLAGFAAA\n").unwrap();

    let good_fa = dir.join("good.fa");
    fs::write(&good_fa, ">r1/1\nACGTACGTACGTACGTACGTACGTACGTACGTACGT\n").unwrap();

    let corrupt_gz = dir.join("corrupt.fq.gz");
    fs::write(
        &corrupt_gz,
        [0x1fu8, 0x8b, 0x08, 0x00, 0xde, 0xad, 0xbe, 0xef, 0x00, 0xff, 0x42, 0x42],
    )
    .unwrap();

    let trunc_gz = dir.join("trunc.fq.gz");
    {
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(b"@r1\nACGTACGTACGTACGTACGTACGTACGTACGTACGT\n+\nIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII\n")
            .unwrap();
        let full = enc.finish().unwrap();
        // Truncate inside the compressed payload/trailer
        fs::write(&trunc_gz, &full[..full.len() / 2]).unwrap();
    }

    for z in ["2", "4"] {
        // SE truncated FASTQ
        let t0 = Instant::now();
        let st = Command::new(bin_path())
            .args([
                "-t", nodes.to_str().unwrap(),
                "-f", fmi.to_str().unwrap(),
                "-i", trunc_fq.to_str().unwrap(),
                "-z", z,
            ])
            .output()
            .unwrap();
        assert!(!st.status.success(), "SE truncated FASTQ must fail at -z {}", z);
        assert!(t0.elapsed() < Duration::from_secs(2), "SE truncated FASTQ hung at -z {}", z);

        // SE malformed FASTQ header
        let t0 = Instant::now();
        let st = Command::new(bin_path())
            .args([
                "-t", nodes.to_str().unwrap(),
                "-f", fmi.to_str().unwrap(),
                "-i", bad_fq.to_str().unwrap(),
                "-z", z,
            ])
            .output()
            .unwrap();
        assert!(!st.status.success(), "SE malformed header must fail at -z {}", z);
        assert!(t0.elapsed() < Duration::from_secs(2), "SE malformed header hung at -z {}", z);

        // SE malformed FASTA
        let t0 = Instant::now();
        let st = Command::new(bin_path())
            .args([
                "-t", nodes.to_str().unwrap(),
                "-f", fmi.to_str().unwrap(),
                "-i", bad_fa.to_str().unwrap(),
                "-z", z,
            ])
            .output()
            .unwrap();
        assert!(!st.status.success(), "SE malformed FASTA must fail at -z {}", z);
        assert!(t0.elapsed() < Duration::from_secs(2), "SE malformed FASTA hung at -z {}", z);

        // PE malformed FASTA R2
        let t0 = Instant::now();
        let st = Command::new(bin_path())
            .args([
                "-t", nodes.to_str().unwrap(),
                "-f", fmi.to_str().unwrap(),
                "-i", good_fa.to_str().unwrap(),
                "-j", bad_fa.to_str().unwrap(),
                "-z", z,
            ])
            .output()
            .unwrap();
        assert!(!st.status.success(), "PE malformed FASTA R2 must fail at -z {}", z);
        assert!(t0.elapsed() < Duration::from_secs(2), "PE malformed FASTA R2 hung at -z {}", z);

        // PE truncated R2
        let t0 = Instant::now();
        let st = Command::new(bin_path())
            .args([
                "-t", nodes.to_str().unwrap(),
                "-f", fmi.to_str().unwrap(),
                "-i", good_fq.to_str().unwrap(),
                "-j", trunc_fq.to_str().unwrap(),
                "-z", z,
            ])
            .output()
            .unwrap();
        assert!(!st.status.success(), "PE truncated R2 must fail at -z {}", z);
        assert!(t0.elapsed() < Duration::from_secs(2), "PE truncated R2 hung at -z {}", z);

        // PE mismatched read names
        let t0 = Instant::now();
        let st = Command::new(bin_path())
            .args([
                "-t", nodes.to_str().unwrap(),
                "-f", fmi.to_str().unwrap(),
                "-i", good_fq.to_str().unwrap(),
                "-j", mismatch_r2.to_str().unwrap(),
                "-z", z,
            ])
            .output()
            .unwrap();
        assert!(!st.status.success(), "PE mismatched names must fail at -z {}", z);
        assert!(t0.elapsed() < Duration::from_secs(2), "PE mismatched names hung at -z {}", z);

        // SE corrupt .gz
        let t0 = Instant::now();
        let st = Command::new(bin_path())
            .args([
                "-t", nodes.to_str().unwrap(),
                "-f", fmi.to_str().unwrap(),
                "-i", corrupt_gz.to_str().unwrap(),
                "-z", z,
            ])
            .output()
            .unwrap();
        assert!(!st.status.success(), "SE corrupt .gz must fail at -z {}", z);
        assert!(t0.elapsed() < Duration::from_secs(2), "SE corrupt .gz hung at -z {}", z);

        // PE corrupt .gz (R2)
        let t0 = Instant::now();
        let st = Command::new(bin_path())
            .args([
                "-t", nodes.to_str().unwrap(),
                "-f", fmi.to_str().unwrap(),
                "-i", good_fq.to_str().unwrap(),
                "-j", corrupt_gz.to_str().unwrap(),
                "-z", z,
            ])
            .output()
            .unwrap();
        assert!(!st.status.success(), "PE corrupt .gz R2 must fail at -z {}", z);
        assert!(t0.elapsed() < Duration::from_secs(2), "PE corrupt .gz R2 hung at -z {}", z);

        // SE truncated .gz
        let t0 = Instant::now();
        let st = Command::new(bin_path())
            .args([
                "-t", nodes.to_str().unwrap(),
                "-f", fmi.to_str().unwrap(),
                "-i", trunc_gz.to_str().unwrap(),
                "-z", z,
            ])
            .output()
            .unwrap();
        assert!(!st.status.success(), "SE truncated .gz must fail at -z {}", z);
        assert!(t0.elapsed() < Duration::from_secs(2), "SE truncated .gz hung at -z {}", z);

        // Corrupt FMI
        let t0 = Instant::now();
        let st = Command::new(bin_path())
            .args([
                "-t", nodes.to_str().unwrap(),
                "-f", corrupt_fmi.to_str().unwrap(),
                "-i", good_fq.to_str().unwrap(),
                "-z", z,
            ])
            .output()
            .unwrap();
        assert!(!st.status.success(), "Corrupt FMI must fail at -z {}", z);
        assert!(t0.elapsed() < Duration::from_secs(2), "Corrupt FMI hung at -z {}", z);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_mkbwt_swar_a_nul_borrow_no_lf_cycle() {
    // Regression for Mycroft SWAR 0x01_00 ("A\0") borrow false-positive in mkbwt 8-byte prefix packing:
    // bucket "VKK" with >= 32 suffixes must strictly sort "VKK\0" before "VKKA\0" and produce zero LF cycles.
    let dir = make_temp_dir("mkbwt_swar");
    let faa = dir.join("swar.faa");
    let mut content = String::new();
    content.push_str(">p0_10\nMDDDDAVKKA\n");
    for i in 1..39 {
        content.push_str(&format!(">p{}_10\nMDDDDVKKG{}Q\n", i, (b'C' + (i as u8 % 15)) as char));
    }
    content.push_str(">p39_10\nMDDDDRVKK\n");
    fs::write(&faa, &content).unwrap();

    let pref = dir.join("swar_db");
    let st = Command::new(bin_path())
        .args(["mkbwt", "-n", "1", "-o", pref.to_str().unwrap(), faa.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(st.success(), "mkbwt failed");

    let raw = fs::read(dir.join("swar_db.bwt")).unwrap();
    let bwtlen = i64::from_ne_bytes(raw[0..8].try_into().unwrap()) as usize;
    let nseq = i32::from_ne_bytes(raw[8..12].try_into().unwrap()) as usize;
    let alen = i32::from_ne_bytes(raw[12..16].try_into().unwrap()) as usize;
    let bwt = &raw[16 + alen..16 + alen + bwtlen];
    assert_eq!(bwt.len(), bwtlen);

    let mut counts = vec![0usize; alen];
    for &c in bwt {
        counts[c as usize] += 1;
    }
    let mut c_off = vec![0usize; alen];
    let mut acc = 0usize;
    for a in 0..alen {
        c_off[a] = acc;
        acc += counts[a];
    }
    let mut occ = vec![0usize; alen];
    let mut lf = vec![0usize; bwtlen];
    for (i, &ch) in bwt.iter().enumerate() {
        let a = ch as usize;
        lf[i] = c_off[a] + occ[a];
        occ[a] += 1;
    }
    for start in 0..bwtlen {
        let mut cur = start;
        let mut reached_term = false;
        for _ in 0..64 {
            cur = lf[cur];
            if cur < nseq {
                reached_term = true;
                break;
            }
        }
        assert!(reached_term, "Orphan LF cycle detected starting at BWT pos {}", start);
    }

    let st2 = Command::new(bin_path())
        .args(["mkfmi", pref.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(st2.success(), "mkfmi failed");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_seg_trim_exact_f64_tiebreak() {
    // Regression for SEG trim_fast_nobogus i64 rounding tie-break:
    // LPVPASLCLLLLLPSVLPAAMPGGLSPRDVTDQEVQEAAVFAVEEYNAR must mask [0..=19] ("...VLPAA"),
    // leaving MPGGLSPRDVTD (score 65), NOT AMPGGLSPRDVTD -> SMPGGLSPRDVTD (score 66).
    let dir = make_temp_dir("seg_tie");
    let nodes = dir.join("nodes.dmp");
    fs::write(&nodes, "1\t|\t1\t|\tno rank\t|\n106\t|\t1\t|\tspecies\t|\n").unwrap();
    let db_faa = dir.join("db.faa");
    fs::write(&db_faa, ">p0_106\nKKKKKSMPGGLSPRDVTDKKKKK\n").unwrap();
    let pref = dir.join("db");
    assert!(Command::new(bin_path())
        .args(["mkbwt", "-n", "1", "-o", pref.to_str().unwrap(), db_faa.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert!(Command::new(bin_path())
        .args(["mkfmi", pref.to_str().unwrap()])
        .status()
        .unwrap()
        .success());

    let fq = dir.join("r.fq");
    let dna = "CTGCCGGTTCCGGCTTCTCTGTGCCTGCTGCTGCTGCTGCCGTCTGTTCTGCCGGCTGCTATGCCGGGTGGTCTGTCTCCGCGTGATGTTACCGATCAGGAAGTTCAGGAAGCTGCTGTTTTCGCTGTTGAAGAATACAACGCTCGTT";
    let qual = "I".repeat(dna.len());
    fs::write(&fq, format!("@read_009002\n{}\n+\n{}\n", dna, qual)).unwrap();

    let out = Command::new(bin_path())
        .args([
            "-t", nodes.to_str().unwrap(),
            "-f", &format!("{}.fmi", pref.display()),
            "-i", fq.to_str().unwrap(),
            "-a", "greedy", "-e", "3", "-x", "-v", "-z", "1",
        ])
        .output()
        .unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(
        stdout.trim(),
        "C\tread_009002\t106\t65\t106,\tMPGGLSPRDVTD,",
        "Unexpected SEG tie-break output: {}",
        stdout
    );
    let _ = fs::remove_dir_all(&dir);
}
