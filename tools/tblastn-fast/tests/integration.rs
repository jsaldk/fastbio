use std::process::Command;
use tblastn_fast::alphabet::{aa_to_ascii, ascii_to_nt};
use tblastn_fast::gencode::{frame_aa_to_nt_coords, genetic_code, translate_frame_scalar};
use tblastn_fast::simd;

#[test]
fn simd_translate_matches_scalar_all_six_frames() {
    let gc1 = genetic_code(1).unwrap();
    let gc11 = genetic_code(11).unwrap();
    let dna_str = "ATGAAAACCCTGCTGATCTTCGTTGCAGGCCTGGTTGCAGCCCAGGCACCACAGAGCACCGTTGGCTATTGGCTGAACGATCGCAAACCGGGCCATTGCTTTTATTGGATGTAANNNACGTACGT";
    let nt: Vec<u8> = dna_str.bytes().map(ascii_to_nt).collect();

    for gc in [&gc1, &gc11] {
        for &frame in &[1i8, 2, 3, -1, -2, -3] {
            let mut ref_aa = Vec::new();
            translate_frame_scalar(&nt, frame, gc, &mut ref_aa);
            let mut simd_aa = vec![0u8; ref_aa.len()];
            simd::translate_frame(&nt, frame, &gc.table, &mut simd_aa);
            assert_eq!(ref_aa, simd_aa, "mismatch for gencode={} frame={}", gc.id, frame);
        }
    }
}

#[test]
fn end_to_end_tblastn_and_blastx_all_six_frames_and_fail_closed() {
    let bin = env!("CARGO_BIN_EXE_tblastn-fast");
    let dir = std::env::temp_dir().join(format!("tblastn_fast_it_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let coding = "ATGAAAACCCTGCTGATCTTCGTTGCAGGCCTGGTTGCAGCCCAGGCACCACAGAGCACCGTTGGCTATTGGCTGAACGATCGCAAACCGGGCCATTGCTTTTATTGGATGTAA";
    let rc: String = coding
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

    let dna_fa = dir.join("dna.fa");
    let prot_fa = dir.join("prot.fa");
    std::fs::write(
        &dna_fa,
        format!(
            ">seq_p1 plus1\n{coding}\n\
             >seq_p2 plus2\nA{coding}CC\n\
             >seq_p3 plus3\nAA{coding}C\n\
             >seq_m1 minus1\nGG{rc}\n\
             >seq_m2 minus2\nG{rc}T\n\
             >seq_m3 minus3\n{rc}TT\n"
        ),
    )
    .unwrap();
    std::fs::write(
        &prot_fa,
        ">q1 synthetic\nMKTLLIFVAGLVAAQAPQSTVGYWLNDRKPGHCFYWM\n",
    )
    .unwrap();

    // 1. tblastn -subject (default pure-CPU, 1t vs 4t byte-identical)
    let out_t1 = dir.join("t1.tsv");
    let out_t4 = dir.join("t4.tsv");
    let cols = "6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore qlen slen qframe sframe qcovs btop";
    for (threads, out) in [("1", &out_t1), ("4", &out_t4)] {
        let st = Command::new(bin)
            .args([
                "tblastn",
                "-query", prot_fa.to_str().unwrap(),
                "-subject", dna_fa.to_str().unwrap(),
                "-comp_based_stats", "0",
                "-seg", "no",
                "-num_threads", threads,
                "-outfmt", cols,
                "-out", out.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(st.success(), "tblastn failed for {threads}t");
    }
    let s1 = std::fs::read_to_string(&out_t1).unwrap();
    let s4 = std::fs::read_to_string(&out_t4).unwrap();
    assert_eq!(s1, s4, "1t != 4t tblastn output");

    // Verify -outfmt 7, -strand minus, and -db_gencode 11
    let out_f7 = dir.join("f7.tsv");
    let st_f7 = Command::new(bin)
        .args([
            "tblastn",
            "-query", prot_fa.to_str().unwrap(),
            "-subject", dna_fa.to_str().unwrap(),
            "-comp_based_stats", "0",
            "-seg", "no",
            "-db_gencode", "11",
            "-strand", "minus",
            "-outfmt", "7",
            "-out", out_f7.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st_f7.success(), "tblastn -outfmt 7 -strand minus -db_gencode 11 failed");
    let f7_txt = std::fs::read_to_string(&out_f7).unwrap();
    assert!(f7_txt.contains("# TBLASTN 2.9.0+"));
    assert!(f7_txt.contains("# 3 hits found"));
    assert!(f7_txt.contains("# BLAST processed 1 queries"));
    let lines: Vec<&str> = s1.lines().collect();
    assert_eq!(lines.len(), 6, "expected 6 frame hits, got:\n{s1}");

    // Verify exact genomic coords incl. minus strand sstart > send
    for line in &lines {
        let f: Vec<&str> = line.split('\t').collect();
        let sid = f[1];
        let ss: usize = f[8].parse().unwrap();
        let se: usize = f[9].parse().unwrap();
        let sf: i8 = f[15].parse().unwrap();
        let btop = f[17];
        assert_eq!(btop, "37");
        match sid {
            "seq_p1" => { assert_eq!((ss, se, sf), (1, 111, 1)); }
            "seq_p2" => { assert_eq!((ss, se, sf), (2, 112, 2)); }
            "seq_p3" => { assert_eq!((ss, se, sf), (3, 113, 3)); }
            "seq_m1" => { assert_eq!((ss, se, sf), (116, 6, -1)); }
            "seq_m2" => { assert_eq!((ss, se, sf), (115, 5, -2)); }
            "seq_m3" => { assert_eq!((ss, se, sf), (114, 4, -3)); }
            _ => panic!("unexpected sid {sid}"),
        }
    }

    // 2. blastx -subject
    let out_bx = dir.join("bx.tsv");
    let st = Command::new(bin)
        .args([
            "blastx",
            "-query", dna_fa.to_str().unwrap(),
            "-subject", prot_fa.to_str().unwrap(),
            "-comp_based_stats", "0",
            "-seg", "no",
            "-num_threads", "2",
            "--device", "cpu",
            "-outfmt", cols,
            "-out", out_bx.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st.success(), "blastx failed");
    let bx = std::fs::read_to_string(&out_bx).unwrap();
    let blines: Vec<&str> = bx.lines().collect();
    assert_eq!(blines.len(), 6, "expected 6 blastx hits, got:\n{bx}");
    for line in &blines {
        let f: Vec<&str> = line.split('\t').collect();
        let qid = f[0];
        let qs: usize = f[6].parse().unwrap();
        let qe: usize = f[7].parse().unwrap();
        let qf: i8 = f[14].parse().unwrap();
        match qid {
            "seq_p1" => { assert_eq!((qs, qe, qf), (1, 111, 1)); }
            "seq_p2" => { assert_eq!((qs, qe, qf), (2, 112, 2)); }
            "seq_p3" => { assert_eq!((qs, qe, qf), (3, 113, 3)); }
            "seq_m1" => { assert_eq!((qs, qe, qf), (116, 6, -1)); }
            "seq_m2" => { assert_eq!((qs, qe, qf), (115, 5, -2)); }
            "seq_m3" => { assert_eq!((qs, qe, qf), (114, 4, -3)); }
            _ => panic!("unexpected qid {qid}"),
        }
    }

    // 3. Fail-closed checks
    // Unsupported -outfmt 5 (XML)
    let bad_fmt = Command::new(bin)
        .args([
            "tblastn",
            "-query", prot_fa.to_str().unwrap(),
            "-subject", dna_fa.to_str().unwrap(),
            "-outfmt", "5",
        ])
        .output()
        .unwrap();
    assert!(!bad_fmt.status.success(), "expected failure on -outfmt 5");

    // Unsupported genetic code
    let bad_gc = Command::new(bin)
        .args([
            "tblastn",
            "-query", prot_fa.to_str().unwrap(),
            "-subject", dna_fa.to_str().unwrap(),
            "-db_gencode", "99",
        ])
        .output()
        .unwrap();
    assert!(!bad_gc.status.success(), "expected failure on -db_gencode 99");

    // Missing query file
    let bad_file = Command::new(bin)
        .args([
            "tblastn",
            "-query", "/nonexistent/path/missing.fa",
            "-subject", dna_fa.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!bad_file.status.success(), "expected failure on missing file");

    // Malformed FASTA
    let bad_fa = dir.join("bad.fa");
    std::fs::write(&bad_fa, "NOT_A_FASTA_HEADER\nACGT\n").unwrap();
    let bad_parse = Command::new(bin)
        .args([
            "tblastn",
            "-query", prot_fa.to_str().unwrap(),
            "-subject", bad_fa.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!bad_parse.status.success(), "expected failure on malformed FASTA");

    let _ = std::fs::remove_dir_all(&dir);
    let _ = (aa_to_ascii, frame_aa_to_nt_coords);
}
