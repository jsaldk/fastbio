use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_kmc-fast"))
}

fn temp_dir(tag: &str) -> PathBuf {
    let mut p = std::env::var_os("TMPDIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/var/tmp"));
    p.push(format!(
        "kmc_fast_test_{}_{}_{}",
        tag,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn end_to_end_kmc_dump_tools_and_determinism() {
    let dir = temp_dir("e2e");
    let work = dir.join("work");
    fs::create_dir_all(&work).unwrap();

    let fa_a = dir.join("a.fa");
    let fa_b = dir.join("b.fa");
    fs::write(
        &fa_a,
        concat!(
            ">s1\nACGTACGTACGTACGTACGTACGTACGT\n",
            ">s2\nACGTACGTACGTACGTACGTACGTACGT\n",
            ">s3\nACGTACGTACGTACGTACGTACGTACGT\n",
            ">s4\nTTTTGGGGCCCCAAAA\nTTTTGGGGCCCC\n",
            ">s5\nTTTTGGGGCCCCAAAATTTTGGGGCCCC\n",
            ">s6\nCGATCGATCGATCGATCGATCGATCGAT\n",
        ),
    )
    .unwrap();
    fs::write(
        &fa_b,
        concat!(
            ">b1\nACGTACGTACGTACGTACGTACGTACGT\n",
            ">b2\nTTTTGGGGCCCCAAAATTTTGGGGCCCC\n",
            ">b3\nTTTTGGGGCCCCAAAATTTTGGGGCCCC\n",
            ">b4\nTTTTGGGGCCCCAAAATTTTGGGGCCCC\n",
            ">b5\nTTTTGGGGCCCCAAAATTTTGGGGCCCC\n",
            ">b6\nGGGGAAAACCCCGGGGAAAACCCCGGGG\n",
        ),
    )
    .unwrap();

    let db_a1 = dir.join("db_a1");
    let db_a4 = dir.join("db_a4");
    let db_as = dir.join("db_as");
    let db_b = dir.join("db_b");

    // 1t, 4t, and scalar SIMD must be 100% bit-exact
    for (out, extra) in [
        (&db_a1, vec!["-t1"]),
        (&db_a4, vec!["-t4"]),
        (&db_as, vec!["-t2", "--simd", "scalar"]),
    ] {
        let mut cmd = Command::new(bin_path());
        cmd.args(["--tool", "kmc", "-k21", "-ci1", "-fm"])
            .args(&extra)
            .arg(&fa_a)
            .arg(out)
            .arg(&work);
        let st = cmd.status().unwrap();
        assert!(st.success(), "kmc failed for {extra:?}");
    }

    let pre1 = fs::read(format!("{}.kmc_pre", db_a1.display())).unwrap();
    let suf1 = fs::read(format!("{}.kmc_suf", db_a1.display())).unwrap();
    assert_eq!(pre1, fs::read(format!("{}.kmc_pre", db_a4.display())).unwrap());
    assert_eq!(suf1, fs::read(format!("{}.kmc_suf", db_a4.display())).unwrap());
    assert_eq!(pre1, fs::read(format!("{}.kmc_pre", db_as.display())).unwrap());
    assert_eq!(suf1, fs::read(format!("{}.kmc_suf", db_as.display())).unwrap());

    // Build db_b
    assert!(Command::new(bin_path())
        .args(["--tool", "kmc", "-k21", "-ci1", "-fm", "-t2"])
        .arg(&fa_b)
        .arg(&db_b)
        .arg(&work)
        .status()
        .unwrap()
        .success());

    // Dump and verify exact expected lines
    let dump_a = dir.join("a.txt");
    assert!(Command::new(bin_path())
        .args(["--tool", "kmc_dump"])
        .arg(&db_a1)
        .arg(&dump_a)
        .status()
        .unwrap()
        .success());
    let text_a = fs::read_to_string(&dump_a).unwrap();
    assert!(text_a.contains("ACGTACGTACGTACGTACGTA\t12\n"));
    assert!(text_a.contains("CAAAATTTTGGGGCCCCAAAA\t2\n"));
    assert!(text_a.contains("ATCGATCGATCGATCGATCGA\t4\n"));

    // Test -cs capping vs -cx exclusion
    let db_cap = dir.join("db_cap");
    assert!(Command::new(bin_path())
        .args(["--tool", "kmc", "-k21", "-ci1", "-cs3", "-cx5", "-fm", "-t2"])
        .arg(&fa_a)
        .arg(&db_cap)
        .arg(&work)
        .status()
        .unwrap()
        .success());
    let dump_cap = dir.join("cap.txt");
    assert!(Command::new(bin_path())
        .args(["--tool", "kmc_dump"])
        .arg(&db_cap)
        .arg(&dump_cap)
        .status()
        .unwrap()
        .success());
    let text_cap = fs::read_to_string(&dump_cap).unwrap();
    // ACGT... had true count 12 > cx=5 -> excluded!
    assert!(!text_cap.contains("ACGTACGTACGTACGTACGTA"));
    // ATCG... had true count 4 <= cx=5 -> kept and capped at cs=3!
    assert!(text_cap.contains("ATCGATCGATCGATCGATCGA\t3\n"));
    // CAAA... had true count 2 -> kept as 2
    assert!(text_cap.contains("CAAAATTTTGGGGCCCCAAAA\t2\n"));

    // Test kmc_tools simple ops (intersect, union, kmers_subtract, counters_subtract)
    let db_int = dir.join("int");
    let db_uni = dir.join("uni");
    let db_ksub = dir.join("ksub");
    let db_csub = dir.join("csub");
    assert!(Command::new(bin_path())
        .args(["--tool", "kmc_tools", "-t2", "simple"])
        .arg(&db_a1)
        .arg(&db_b)
        .args(["intersect"])
        .arg(&db_int)
        .args(["union"])
        .arg(&db_uni)
        .args(["kmers_subtract"])
        .arg(&db_ksub)
        .args(["counters_subtract"])
        .arg(&db_csub)
        .status()
        .unwrap()
        .success());

    let dump_int = dir.join("int.txt");
    assert!(Command::new(bin_path())
        .args(["--tool", "kmc_dump"])
        .arg(&db_int)
        .arg(&dump_int)
        .status()
        .unwrap()
        .success());
    let t_int = fs::read_to_string(&dump_int).unwrap();
    assert!(t_int.contains("ACGTACGTACGTACGTACGTA\t4\n"));
    assert!(t_int.contains("CAAAATTTTGGGGCCCCAAAA\t2\n"));
    assert!(!t_int.contains("ATCGATCGATCGATCGATCGA"));

    let dump_uni = dir.join("uni.txt");
    assert!(Command::new(bin_path())
        .args(["--tool", "kmc_dump"])
        .arg(&db_uni)
        .arg(&dump_uni)
        .status()
        .unwrap()
        .success());
    let t_uni = fs::read_to_string(&dump_uni).unwrap();
    assert!(t_uni.contains("ACGTACGTACGTACGTACGTA\t16\n"));

    let dump_csub = dir.join("csub.txt");
    assert!(Command::new(bin_path())
        .args(["--tool", "kmc_dump"])
        .arg(&db_csub)
        .arg(&dump_csub)
        .status()
        .unwrap()
        .success());
    let t_csub = fs::read_to_string(&dump_csub).unwrap();
    assert!(t_csub.contains("ACGTACGTACGTACGTACGTA\t8\n"));
    assert!(!t_csub.contains("CAAAATTTTGGGGCCCCAAAA"));

    // Test transform histogram, dump -s, reduce, compact, and info
    let histo = dir.join("histo.txt");
    let tdump = dir.join("tdump.txt");
    let red = dir.join("red");
    assert!(Command::new(bin_path())
        .args(["--tool", "kmc_tools", "transform"])
        .arg(&db_a1)
        .args(["histogram"])
        .arg(&histo)
        .args(["-ci1", "-cx15", "dump", "-s"])
        .arg(&tdump)
        .args(["reduce"])
        .arg(&red)
        .args(["-ci3"])
        .status()
        .unwrap()
        .success());
    assert_eq!(fs::read_to_string(&tdump).unwrap(), text_a);
    let h_text = fs::read_to_string(&histo).unwrap();
    assert_eq!(h_text.lines().count(), 15);
    assert!(h_text.contains("12\t2\n"));

    let info_out = Command::new(bin_path())
        .args(["--tool", "kmc_tools", "info"])
        .arg(&db_a1)
        .output()
        .unwrap();
    assert!(info_out.status.success());
    let info_s = String::from_utf8(info_out.stdout).unwrap();
    assert!(info_s.contains("k-mer length             : 21"));

    // Test wide k=35
    let fa_w = dir.join("wide.fa");
    fs::write(&fa_w, format!(">w\n{}\n", "ACGT".repeat(20))).unwrap();
    let db_w = dir.join("db_w");
    assert!(Command::new(bin_path())
        .args(["--tool", "kmc", "-k35", "-ci1", "-fm", "-t2"])
        .arg(&fa_w)
        .arg(&db_w)
        .arg(&work)
        .status()
        .unwrap()
        .success());
    let dump_w = dir.join("w.txt");
    assert!(Command::new(bin_path())
        .args(["--tool", "kmc_dump"])
        .arg(&db_w)
        .arg(&dump_w)
        .status()
        .unwrap()
        .success());
    let t_w = fs::read_to_string(&dump_w).unwrap();
    assert_eq!(
        t_w,
        "ACGTACGTACGTACGTACGTACGTACGTACGTACG\t24\nGTACGTACGTACGTACGTACGTACGTACGTACGTA\t22\n"
    );

    // Test @file_list
    let list_f = dir.join("files.lst");
    fs::write(&list_f, format!("{}\n{}\n", fa_a.display(), fa_b.display())).unwrap();
    let db_list = dir.join("db_list");
    assert!(Command::new(bin_path())
        .args(["--tool", "kmc", "-k21", "-ci1", "-fm", "-t2"])
        .arg(format!("@{}", list_f.display()))
        .arg(&db_list)
        .arg(&work)
        .status()
        .unwrap()
        .success());
    let dump_list = dir.join("list.txt");
    assert!(Command::new(bin_path())
        .args(["--tool", "kmc_dump"])
        .arg(&db_list)
        .arg(&dump_list)
        .status()
        .unwrap()
        .success());
    assert_eq!(fs::read_to_string(&dump_list).unwrap(), t_uni);

    // Regression test: KMC 1-byte counter width cap on union of cs=255 + cs=255
    let fa_rep = dir.join("rep.fa");
    let mut rep_s = String::new();
    for i in 0..80 {
        rep_s.push_str(&format!(">r{i}\nACGTACGTACGTACGTACGTACGTACGT\n"));
    }
    fs::write(&fa_rep, rep_s).unwrap();
    let db_r1 = dir.join("r1");
    let db_r2 = dir.join("r2");
    let db_ru = dir.join("ru");
    for d in [&db_r1, &db_r2] {
        assert!(Command::new(bin_path())
            .args(["--tool", "kmc", "-k25", "-ci2", "-cs255", "-fm", "-t2"])
            .arg(&fa_rep)
            .arg(d)
            .arg(&work)
            .status()
            .unwrap()
            .success());
    }
    assert!(Command::new(bin_path())
        .args(["--tool", "kmc_tools", "-t2", "simple"])
        .arg(&db_r1)
        .arg(&db_r2)
        .args(["union"])
        .arg(&db_ru)
        .status()
        .unwrap()
        .success());
    let dump_ru = dir.join("ru.txt");
    assert!(Command::new(bin_path())
        .args(["--tool", "kmc_dump"])
        .arg(&db_ru)
        .arg(&dump_ru)
        .status()
        .unwrap()
        .success());
    let t_ru = fs::read_to_string(&dump_ru).unwrap();
    assert!(t_ru.contains("ACGTACGTACGTACGTACGTACGTA\t255\n"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn fail_closed_negative_cases() {
    let dir = temp_dir("neg");
    let work = dir.join("work");
    fs::create_dir_all(&work).unwrap();
    let fa = dir.join("x.fa");
    fs::write(&fa, ">s\nACGTACGTACGTACGTACGTACGTACGT\n").unwrap();

    // Missing args
    assert!(!Command::new(bin_path())
        .args(["--tool", "kmc"])
        .status()
        .unwrap()
        .success());
    // Invalid k=0 / k=65
    assert!(!Command::new(bin_path())
        .args(["--tool", "kmc", "-k0", "-fm"])
        .arg(&fa)
        .arg(dir.join("o"))
        .arg(&work)
        .status()
        .unwrap()
        .success());
    assert!(!Command::new(bin_path())
        .args(["--tool", "kmc", "-k65", "-fm"])
        .arg(&fa)
        .arg(dir.join("o"))
        .arg(&work)
        .status()
        .unwrap()
        .success());
    // Missing input file
    assert!(!Command::new(bin_path())
        .args(["--tool", "kmc", "-k21", "-fm"])
        .arg(dir.join("missing.fa"))
        .arg(dir.join("o"))
        .arg(&work)
        .status()
        .unwrap()
        .success());
    // Format mismatch (-fq on FASTA)
    assert!(!Command::new(bin_path())
        .args(["--tool", "kmc", "-k21", "-fq"])
        .arg(&fa)
        .arg(dir.join("o"))
        .arg(&work)
        .status()
        .unwrap()
        .success());
    // Corrupted DB
    let bad = dir.join("bad");
    fs::write(format!("{}.kmc_pre", bad.display()), b"NOT_A_VALID_DB").unwrap();
    fs::write(format!("{}.kmc_suf", bad.display()), b"GARBAGE").unwrap();
    assert!(!Command::new(bin_path())
        .args(["--tool", "kmc_dump"])
        .arg(&bad)
        .arg(dir.join("out.txt"))
        .status()
        .unwrap()
        .success());
    // --device gpu with no GPU must fail closed
    assert!(!Command::new(bin_path())
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(["--tool", "kmc", "-k21", "-fm", "--device", "gpu"])
        .arg(&fa)
        .arg(dir.join("o"))
        .arg(&work)
        .status()
        .unwrap()
        .success());

    let _ = fs::remove_dir_all(&dir);
}
