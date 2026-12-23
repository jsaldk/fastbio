use flate2::write::GzEncoder;
use flate2::Compression;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_vsearch-fast"))
}

fn temp_dir(tag: &str) -> PathBuf {
    let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let base = std::env::temp_dir().join(format!(
        "vsearch_fast_itest_{}_{}_{}",
        tag,
        std::process::id(),
        id
    ));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();
    base
}

fn run_vs(args: &[&str]) -> std::process::Output {
    Command::new(bin_path()).args(args).output().unwrap()
}

#[test]
fn test_version_and_help() {
    let v = run_vs(&["--version"]);
    assert!(v.status.success());
    assert!(String::from_utf8_lossy(&v.stdout).contains("vsearch-fast"));

    let h = run_vs(&["--help"]);
    assert!(h.status.success());
    assert!(String::from_utf8_lossy(&h.stdout).contains("--derep_fulllength"));
}

#[test]
fn test_fail_closed_unsupported_modes() {
    let d = temp_dir("unsupported");
    let f = d.join("in.fa");
    fs::write(&f, ">s1\nACGTACGTACGTACGTACGTACGTACGTACGTAAAA\n").unwrap();
    let fp = f.to_str().unwrap();

    for flag in &[
        "--uchime_denovo",
        "--uchime_ref",
        "--sff_convert",
        "--orient",
        "--sintax",
        "--cluster_unoise",
        "--allpairs_global",
    ] {
        let out = run_vs(&[flag, fp]);
        assert!(
            !out.status.success(),
            "Expected non-zero exit for unsupported mode {}",
            flag
        );
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            err.contains("Unsupported"),
            "Expected clear unsupported message for {}, got: {}",
            flag,
            err
        );
    }
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn test_malformed_and_missing_fail_fast() {
    let d = temp_dir("malformed");
    let bad = d.join("bad.fq");
    fs::write(&bad, "@r1\nACGT\n+\nII\n").unwrap(); // seq/qual len mismatch
    let out = run_vs(&["--fastq_filter", bad.to_str().unwrap(), "--fastqout", d.join("o.fq").to_str().unwrap()]);
    assert!(!out.status.success());

    let missing = run_vs(&["--derep_fulllength", d.join("nope.fa").to_str().unwrap()]);
    assert!(!missing.status.success());

    let junk = d.join("junk.fa");
    fs::write(&junk, "NOT_A_FASTA_FILE\n").unwrap();
    let out2 = run_vs(&["--derep_fulllength", junk.to_str().unwrap()]);
    assert!(!out2.status.success());

    let _ = fs::remove_dir_all(&d);
}

#[test]
fn test_derep_fulllength_strand_both_and_gzip() {
    let d = temp_dir("derep_gz");
    let fa_data = concat!(
        ">s1;size=3; desc\n",
        "ACGTACGTACGTACGTACGTACGTACGTACGTAAAA\n",
        ">s2;size=1;\n",
        "ACGTACGTACGTACGTACGTACGTACGTACGTAAAA\n",
        ">s3;size=2;\n",
        "TTTTACGTACGTACGTACGTACGTACGTACGTACGT\n",
        ">s4;size=5;\n",
        "ACGTACGTACGTACGTACGTACGTACGTACGTAAAACCCC\n",
    );
    let gz_path = d.join("in.fa.gz");
    {
        let mut enc = GzEncoder::new(fs::File::create(&gz_path).unwrap(), Compression::fast());
        enc.write_all(fa_data.as_bytes()).unwrap();
        enc.finish().unwrap();
    }

    let out1 = d.join("out_1t.fa");
    let out4 = d.join("out_4t.fa");
    let uc1 = d.join("out_1t.uc");
    let uc4 = d.join("out_4t.uc");

    let r1 = run_vs(&[
        "--derep_fulllength",
        gz_path.to_str().unwrap(),
        "--sizein",
        "--sizeout",
        "--strand",
        "both",
        "--threads",
        "1",
        "--output",
        out1.to_str().unwrap(),
        "--uc",
        uc1.to_str().unwrap(),
    ]);
    assert!(r1.status.success(), "{}", String::from_utf8_lossy(&r1.stderr));

    let r4 = run_vs(&[
        "--derep_fulllength",
        gz_path.to_str().unwrap(),
        "--sizein",
        "--sizeout",
        "--strand",
        "both",
        "--threads",
        "4",
        "--output",
        out4.to_str().unwrap(),
        "--uc",
        uc4.to_str().unwrap(),
    ]);
    assert!(r4.status.success());

    let s1 = fs::read_to_string(&out1).unwrap();
    let s4 = fs::read_to_string(&out4).unwrap();
    assert_eq!(s1, s4, "1t vs 4t derep output must be byte-exact");
    assert_eq!(
        fs::read_to_string(&uc1).unwrap(),
        fs::read_to_string(&uc4).unwrap(),
        "1t vs 4t UC must be byte-exact"
    );
    assert!(s1.contains(">s1;size=6\n"));
    assert!(s1.contains(">s4;size=5\n"));

    let _ = fs::remove_dir_all(&d);
}

#[test]
fn test_derep_prefix_rerep_sort() {
    let d = temp_dir("prefix_sort");
    let fa = d.join("in.fa");
    fs::write(
        &fa,
        concat!(
            ">short1;size=1\nACGTACGTACGTACGTACGTACGTACGTACGTAAAA\n",
            ">med_hi;size=10\nACGTACGTACGTACGTACGTACGTACGTACGTAAAACCCC\n",
            ">long_lo;size=2\nACGTACGTACGTACGTACGTACGTACGTACGTAAAAGGGGTT\n",
        ),
    )
    .unwrap();

    let dp_out = d.join("dp.fa");
    let r = run_vs(&[
        "--derep_prefix",
        fa.to_str().unwrap(),
        "--sizein",
        "--sizeout",
        "--output",
        dp_out.to_str().unwrap(),
    ]);
    assert!(r.status.success());
    let dp_str = fs::read_to_string(&dp_out).unwrap();
    assert!(dp_str.contains(">med_hi;size=11\n"));
    assert!(dp_str.contains(">long_lo;size=2\n"));
    assert!(!dp_str.contains("short1"));

    // Rereplicate
    let rerep_out = d.join("rerep.fa");
    let rr = run_vs(&[
        "--rereplicate",
        dp_out.to_str().unwrap(),
        "--xsize",
        "--output",
        rerep_out.to_str().unwrap(),
    ]);
    assert!(rr.status.success());
    let rerep_str = fs::read_to_string(&rerep_out).unwrap();
    assert_eq!(rerep_str.matches(">med_hi\n").count(), 11);
    assert_eq!(rerep_str.matches(">long_lo\n").count(), 2);

    // Sort by length
    let sbl = d.join("sbl.fa");
    assert!(run_vs(&[
        "--sortbylength",
        fa.to_str().unwrap(),
        "--sizein",
        "--sizeout",
        "--output",
        sbl.to_str().unwrap(),
    ])
    .status
    .success());
    let sbl_str = fs::read_to_string(&sbl).unwrap();
    assert!(sbl_str.starts_with(">long_lo;size=2\n"));

    // Sort by size
    let sbs = d.join("sbs.fa");
    assert!(run_vs(&[
        "--sortbysize",
        fa.to_str().unwrap(),
        "--sizein",
        "--sizeout",
        "--output",
        sbs.to_str().unwrap(),
    ])
    .status
    .success());
    let sbs_str = fs::read_to_string(&sbs).unwrap();
    assert!(sbs_str.starts_with(">med_hi;size=10\n"));

    let _ = fs::remove_dir_all(&d);
}

#[test]
fn test_fastq_filter_mergepairs_stats_revcomp_subsample() {
    let d = temp_dir("fastq_suite");
    let r1 = d.join("r1.fq");
    let r2 = d.join("r2.fq");
    fs::write(
        &r1,
        concat!(
            "@pair1 1:N:0:1\nAAAAAAAAAACCGGTTACGTACGTCCGGTT\n+\nIIIIIIIIIIHHHHHHHHHHHHHHHHHHHH\n",
            "@pair2 1:N:0:1\nAAAAAAAAAACCGGTTACGTACTTCCGGTT\n+\nIIIIIIIIIIHHHHHHHHHH5HHHHHHHHH\n",
            "@pair3_bad 1:N:0:1\nAAAAANAAAAAAAAAAAAAAAAAAAAAAAA\n+\n#####IIIIIIIIIIIIIIIIIIIIIIIII\n",
        ),
    )
    .unwrap();
    fs::write(
        &r2,
        concat!(
            "@pair1 2:N:0:1\nCCCCCCCCCCAACCGGACGTACGTAACCGG\n+\nIIIIIIIIIIFFFFFFFFFFFFFFFFFFFF\n",
            "@pair2 2:N:0:1\nCCCCCCCCCCAACCGGACGTACGTAACCGG\n+\nIIIIIIIIIIFFFFFFFFFFFFFFFFFFFF\n",
            "@pair3_bad 2:N:0:1\nTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT\n+\nIIIIIIIIIIIIIIIIIIIIIIIIIIIIII\n",
        ),
    )
    .unwrap();

    // fastq_filter
    let ff_out = d.join("ff.fq");
    let ff_disc = d.join("ff_disc.fq");
    assert!(run_vs(&[
        "--fastq_filter",
        r1.to_str().unwrap(),
        "--fastq_maxee",
        "1.0",
        "--fastq_maxns",
        "0",
        "--eeout",
        "--fastqout",
        ff_out.to_str().unwrap(),
        "--fastqout_discarded",
        ff_disc.to_str().unwrap(),
    ])
    .status
    .success());
    let ff_s = fs::read_to_string(&ff_out).unwrap();
    assert!(ff_s.contains("@pair1 1:N:0:1;ee="));
    assert!(!ff_s.contains("pair3_bad"));
    assert!(fs::read_to_string(&ff_disc).unwrap().contains("pair3_bad"));

    // fastq_mergepairs
    let m_fq = d.join("m.fq");
    let m_ee = d.join("m.ee");
    let nm1 = d.join("nm1.fq");
    assert!(run_vs(&[
        "--fastq_mergepairs",
        r1.to_str().unwrap(),
        "--reverse",
        r2.to_str().unwrap(),
        "--fastqout",
        m_fq.to_str().unwrap(),
        "--eetabbedout",
        m_ee.to_str().unwrap(),
        "--fastqout_notmerged_fwd",
        nm1.to_str().unwrap(),
    ])
    .status
    .success());
    let m_s = fs::read_to_string(&m_fq).unwrap();
    assert!(m_s.contains("AAAAAAAAAACCGGTTACGTACGTCCGGTTGGGGGGGGGG"));
    assert!(fs::read_to_string(&nm1).unwrap().contains("pair3_bad"));

    // fastq_stats
    let stats_log = d.join("stats.txt");
    assert!(run_vs(&[
        "--fastq_stats",
        r1.to_str().unwrap(),
        "--log",
        stats_log.to_str().unwrap(),
    ])
    .status
    .success());
    let st_s = fs::read_to_string(&stats_log).unwrap();
    assert!(st_s.contains("Read length distribution"));
    assert!(st_s.contains("Q score distribution"));

    // fastx_revcomp
    let rc_fq = d.join("rc.fq");
    assert!(run_vs(&[
        "--fastx_revcomp",
        r1.to_str().unwrap(),
        "--fastqout",
        rc_fq.to_str().unwrap(),
        "--label_suffix",
        "_rc",
    ])
    .status
    .success());
    let rc_s = fs::read_to_string(&rc_fq).unwrap();
    assert!(rc_s.contains("@pair1 1:N:0:1_rc\nAACCGGACGTACGTAACCGGTTTTTTTTTT"));

    // fastx_subsample deterministic
    let sub1 = d.join("sub1.fq");
    let sub2 = d.join("sub2.fq");
    assert!(run_vs(&[
        "--fastx_subsample",
        r1.to_str().unwrap(),
        "--sample_size",
        "2",
        "--randseed",
        "42",
        "--fastqout",
        sub1.to_str().unwrap(),
    ])
    .status
    .success());
    assert!(run_vs(&[
        "--fastx_subsample",
        r1.to_str().unwrap(),
        "--sample_size",
        "2",
        "--randseed",
        "42",
        "--fastqout",
        sub2.to_str().unwrap(),
    ])
    .status
    .success());
    assert_eq!(
        fs::read_to_string(&sub1).unwrap(),
        fs::read_to_string(&sub2).unwrap()
    );

    let _ = fs::remove_dir_all(&d);
}

#[test]
fn test_search_exact_usearch_global_iddef_and_clustering() {
    let d = temp_dir("search_cluster");
    let db = d.join("db.fa");
    let q = d.join("q.fa");

    fs::write(
        &db,
        concat!(
            ">db1;size=10\n",
            "ACTGCTAGTCAGCTGATCGTAGCTAGCTGATCGATCGTAGCTGATCGATGCTAGCTGATCGTAGCTGATCGATGCTAGCTGATCGTAGCTAGCTGATCGA\n",
            ">db2;size=5\n",
            "GCTAGCTAGTCAGTCAGTCATGCTAGTCAGTCTGATCGATGCTAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCA\n",
        ),
    )
    .unwrap();
    fs::write(
        &q,
        concat!(
            ">q_exact;sample=S1;size=3\n",
            "ACTGCTAGTCAGCTGATCGTAGCTAGCTGATCGATCGTAGCTGATCGATGCTAGCTGATCGTAGCTGATCGATGCTAGCTGATCGTAGCTAGCTGATCGA\n",
            ">q_indel;sample=S2;size=2\n",
            "TTACTGCTAGTCAGCTGATCGTAGCTAGCTGATCGATCGAGCTGATCGATGCTAGCTGATCGTAGCTGATCGAATGCTAGCTGATCGTAGCTAGCTGAT\n",
        ),
    )
    .unwrap();

    // search_exact
    let se_b6 = d.join("se.b6");
    let se_otu = d.join("se.otu");
    assert!(run_vs(&[
        "--search_exact",
        q.to_str().unwrap(),
        "--db",
        db.to_str().unwrap(),
        "--blast6out",
        se_b6.to_str().unwrap(),
        "--otutabout",
        se_otu.to_str().unwrap(),
    ])
    .status
    .success());
    let se_s = fs::read_to_string(&se_b6).unwrap();
    assert!(se_s.contains("q_exact;sample=S1;size=3\tdb1;size=10\t100.0"));
    assert!(!se_s.contains("q_indel"));

    // usearch_global iddef 0..4 exact identity parity
    let expected_ids = ["97.0", "93.2", "98.0", "96.0", "93.2"];
    for (iddef, exp) in expected_ids.iter().enumerate() {
        let uout = d.join(format!("u{}.tsv", iddef));
        let r = run_vs(&[
            "--usearch_global",
            q.to_str().unwrap(),
            "--db",
            db.to_str().unwrap(),
            "--id",
            "0.5",
            "--iddef",
            &iddef.to_string(),
            "--qmask",
            "none",
            "--dbmask",
            "none",
            "--userout",
            uout.to_str().unwrap(),
            "--userfields",
            "query+target+id+alnlen+mism+opens+caln",
        ]);
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        let u_s = fs::read_to_string(&uout).unwrap();
        let indel_line = u_s.lines().find(|l| l.starts_with("q_indel")).unwrap();
        let cols: Vec<&str> = indel_line.split('\t').collect();
        assert_eq!(cols[2], *exp, "iddef={} mismatch in line: {}", iddef, indel_line);
    }

    // cluster_fast & cluster_size & cluster_smallmem
    let cl_in = d.join("cl.fa");
    fs::write(
        &cl_in,
        concat!(
            ">a1;sample=S1;size=10\n",
            "ACTGCTAGTCAGCTGATCGTAGCTAGCTGATCGATCGTAGCTGATCGATGCTAGCTGATCGTAGCTGATCGATGCTAGCTGATCGTAGCTAGCTGATCGA\n",
            ">a2;sample=S1;size=4\n",
            "ACTGCTAGTCAGCTGATCGTAGCTAGCTGATCGATCGTAGCCGATCGATGCTAGCTGATCGTAGCTGATCGATGCTAGCTGATCGTAGCTAGCTGATCGA\n",
            ">a3;sample=S2;size=2\n",
            "ACTGCTAGTCAGCTGATCGTAGCTAGCTGATCGATCGTAGCTGATCGATGCTAGCTGATCGTAGCTGATCGATGCTAGCTGATCGTAGCTAGCTGATCGAAA\n",
            ">a4;sample=S2;size=8\n",
            "GCTAGCTAGTCAGTCAGTCATGCTAGTCAGTCTGATCGATGCTAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCAGTCA\n",
        ),
    )
    .unwrap();

    let cf_cent = d.join("cf.cent.fa");
    let cf_uc = d.join("cf.uc");
    let cf_cons = d.join("cf.cons.fa");
    let cf_otu = d.join("cf.otu");
    assert!(run_vs(&[
        "--cluster_fast",
        cl_in.to_str().unwrap(),
        "--id",
        "0.95",
        "--sizein",
        "--sizeout",
        "--qmask",
        "none",
        "--centroids",
        cf_cent.to_str().unwrap(),
        "--uc",
        cf_uc.to_str().unwrap(),
        "--consout",
        cf_cons.to_str().unwrap(),
        "--otutabout",
        cf_otu.to_str().unwrap(),
    ])
    .status
    .success());
    let cent_s = fs::read_to_string(&cf_cent).unwrap();
    assert!(cent_s.contains(">a3;sample=S2;size=16\n"));
    assert!(cent_s.contains(">a4;sample=S2;size=8\n"));

    // cluster_smallmem without --usersort fails on unsorted, succeeds with --usersort
    let sm_fail = run_vs(&[
        "--cluster_smallmem",
        cl_in.to_str().unwrap(),
        "--id",
        "0.95",
        "--centroids",
        d.join("sm_fail.fa").to_str().unwrap(),
    ]);
    assert!(!sm_fail.status.success());

    let sm_ok = run_vs(&[
        "--cluster_smallmem",
        cl_in.to_str().unwrap(),
        "--usersort",
        "--id",
        "0.95",
        "--sizein",
        "--sizeout",
        "--qmask",
        "none",
        "--centroids",
        d.join("sm_ok.fa").to_str().unwrap(),
    ]);
    assert!(sm_ok.status.success());

    let _ = fs::remove_dir_all(&d);
}

#[test]
fn test_parity_fixes_17a_to_17f() {
    let d = temp_dir("parity_17");

    // #17A: --rereplicate strips ;size=N; by default, emits ;size=1 with --sizeout
    let rr_in = d.join("rr_in.fa");
    let rr_def = d.join("rr_def.fa");
    let rr_sz = d.join("rr_sz.fa");
    fs::write(&rr_in, ">q0;size=3;\nACGTACGT\n>q1;sample=S1;size=2;\nTTTTGGGG\n").unwrap();
    assert!(run_vs(&["--rereplicate", rr_in.to_str().unwrap(), "--output", rr_def.to_str().unwrap()])
        .status
        .success());
    let def_s = fs::read_to_string(&rr_def).unwrap();
    assert_eq!(
        def_s,
        ">q0\nACGTACGT\n>q0\nACGTACGT\n>q0\nACGTACGT\n>q1;sample=S1\nTTTTGGGG\n>q1;sample=S1\nTTTTGGGG\n"
    );
    assert!(run_vs(&[
        "--rereplicate",
        rr_in.to_str().unwrap(),
        "--sizeout",
        "--output",
        rr_sz.to_str().unwrap(),
    ])
    .status
    .success());
    assert!(fs::read_to_string(&rr_sz).unwrap().contains(">q0;size=1\n"));

    // #17B: --usearch_global --otutabout uses stripped query ID when ;sample= is absent
    let otu_db = d.join("otu_db.fa");
    let otu_q = d.join("otu_q.fa");
    let otu_tab = d.join("otu.tsv");
    let s1 = "ACGTTGCAAACCGGTTACGTTGCAAACCGGTTACGTTGCAAACCGGTTACGTTGCAAACCGGTT";
    let s2 = "GCTAGCTAGTCAGTCAGCATGCTAGCTAGTCAGTCAGCATGCTAGCTAGTCAGTCAGCATGCTA";
    fs::write(&otu_db, format!(">OTU_1\n{}\n>OTU_2\n{}\n", s1, s2)).unwrap();
    fs::write(
        &otu_q,
        format!(">q0;size=5;\n{}\n>q1\n{}\n>q2;sample=S1;size=3;\n{}\n", s1, s2, s2),
    )
    .unwrap();
    assert!(run_vs(&[
        "--usearch_global",
        otu_q.to_str().unwrap(),
        "--db",
        otu_db.to_str().unwrap(),
        "--id",
        "0.9",
        "--otutabout",
        otu_tab.to_str().unwrap(),
    ])
    .status
    .success());
    let otu_s = fs::read_to_string(&otu_tab).unwrap();
    assert!(!otu_s.contains("unknown"), "otutabout fell back to unknown: {}", otu_s);
    assert_eq!(
        otu_s,
        "#OTU ID\tS1\tq0\tq1\nOTU_1\t0\t5\t0\nOTU_2\t3\t0\t1\n"
    );

    // #17C: affine gap penalty is gapopen + (len - 1) * gapext (internal and terminal)
    let g_db = d.join("g_db.fa");
    let g_q = d.join("g_q.fa");
    let g_out = d.join("g.tsv");
    let base = "ACGTTGCAAACCGGTTCGATCGTAACGTAGCTGACTGGATCCTAGCTTAGGCTAACCGGT";
    fs::write(&g_db, format!(">T\n{}\n", base)).unwrap();
    fs::write(
        &g_q,
        format!(
            ">intD_1\n{}A{}\n>intD_2\n{}AA{}\n>rightD_1\n{}A\n>rightD_4\n{}AAAA\n",
            &base[..30],
            &base[30..],
            &base[..30],
            &base[30..],
            base,
            base
        ),
    )
    .unwrap();
    assert!(run_vs(&[
        "--usearch_global",
        g_q.to_str().unwrap(),
        "--db",
        g_db.to_str().unwrap(),
        "--id",
        "0.5",
        "--qmask",
        "none",
        "--dbmask",
        "none",
        "--userout",
        g_out.to_str().unwrap(),
        "--userfields",
        "query+raw+caln",
    ])
    .status
    .success());
    let g_s = fs::read_to_string(&g_out).unwrap();
    assert!(g_s.contains("intD_1\t100\t30MD30M\n"), "{}", g_s);
    assert!(g_s.contains("intD_2\t98\t30M2D30M\n"), "{}", g_s);
    assert!(g_s.contains("rightD_1\t118\t60MD\n"), "{}", g_s);
    assert!(g_s.contains("rightD_4\t115\t60M4D\n"), "{}", g_s);

    // #17D: --fastq_mergepairs equal-quality mismatch picks reverse-complemented R2 base
    let b150 = format!("{}ACGTAC", "ACGTTGCAAACCGGTT".repeat(9));
    let mut r1_seq = b150.clone().into_bytes();
    r1_seq[75] = b'T';
    let mut r2_rc = b150.clone().into_bytes();
    r2_rc[75] = b'A';
    let r2_seq: String = r2_rc
        .iter()
        .rev()
        .map(|&b| match b {
            b'A' => 'T',
            b'T' => 'A',
            b'C' => 'G',
            b'G' => 'C',
            _ => 'N',
        })
        .collect();
    let q150 = "?".repeat(150);
    let pe1 = d.join("pe1.fq");
    let pe2 = d.join("pe2.fq");
    let pe_out = d.join("pe_out.fq");
    fs::write(&pe1, format!("@p1/1\n{}\n+\n{}\n", String::from_utf8(r1_seq).unwrap(), q150)).unwrap();
    fs::write(&pe2, format!("@p1/2\n{}\n+\n{}\n", r2_seq, q150)).unwrap();
    assert!(run_vs(&[
        "--fastq_mergepairs",
        pe1.to_str().unwrap(),
        "--reverse",
        pe2.to_str().unwrap(),
        "--fastqout",
        pe_out.to_str().unwrap(),
        "--fastq_minovlen",
        "50",
        "--fastq_maxdiffs",
        "5",
        "--fastq_maxdiffpct",
        "20",
    ])
    .status
    .success());
    let merged_lines: Vec<String> = fs::read_to_string(&pe_out)
        .unwrap()
        .lines()
        .map(|s| s.to_string())
        .collect();
    assert_eq!(merged_lines[1].as_bytes()[75], b'A', "equal-Q mismatch should pick reverse base");

    // #17E: --search_exact --matched/--notmatched applies default --qmask dust while preserving U
    let se_db = d.join("se_db.fa");
    let se_q = d.join("se_q.fa");
    let se_m = d.join("se_m.fa");
    let se_nm = d.join("se_nm.fa");
    let complex = "GAGAGGUGUUUUGCGGGUUAGAUUGCCGAGCGAAUCAUGGACGCGGGGUUUCGACUGCCU";
    let poly_a = "TGCGCGATGGTGAGTTTATCCCCTACTAATAGCGAGCCTCCGTTCTTTTTTCGTACCCAGAGCAAAAAAAATACC";
    fs::write(&se_db, format!(">D1\n{}\n", complex.replace('U', "T"))).unwrap();
    fs::write(&se_q, format!(">m_rna\n{}\n>nm_poly\n{}\n", complex.to_lowercase(), poly_a)).unwrap();
    assert!(run_vs(&[
        "--search_exact",
        se_q.to_str().unwrap(),
        "--db",
        se_db.to_str().unwrap(),
        "--strand",
        "both",
        "--matched",
        se_m.to_str().unwrap(),
        "--notmatched",
        se_nm.to_str().unwrap(),
    ])
    .status
    .success());
    assert!(fs::read_to_string(&se_m).unwrap().contains(&format!(">m_rna\n{}\n", complex)));
    assert!(fs::read_to_string(&se_nm).unwrap().contains("aaaaaaaa"));

    // #17F: --fastx_uniques quantized running-average consensus quality
    let fu_in = d.join("fu_in.fq");
    let fu_out = d.join("fu_out.fq");
    let qs = [35u8, 40, 10, 35, 38, 37, 39, 35, 38, 32, 34, 35, 38];
    let mut fq_txt = String::new();
    let seq32 = "ACGTACGT".repeat(4);
    for (i, &q) in qs.iter().enumerate() {
        fq_txt.push_str(&format!(
            "@r{}\n{}\n+\n{}\n",
            i,
            seq32,
            ((33 + q) as char).to_string().repeat(32)
        ));
    }
    fs::write(&fu_in, fq_txt).unwrap();
    assert!(run_vs(&[
        "--fastx_uniques",
        fu_in.to_str().unwrap(),
        "--sizeout",
        "--fastqout",
        fu_out.to_str().unwrap(),
    ])
    .status
    .success());
    let fu_lines: Vec<String> = fs::read_to_string(&fu_out)
        .unwrap()
        .lines()
        .map(|s| s.to_string())
        .collect();
    let cons_q = fu_lines[3].as_bytes()[0] - 33;
    assert_eq!(cons_q, 15, "expected stock quantized running-average Q=15, got {}", cons_q);

    let _ = fs::remove_dir_all(&d);
}
