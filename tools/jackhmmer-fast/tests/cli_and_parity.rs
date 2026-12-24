use std::process::Command;

fn bin() -> String {
    env!("CARGO_BIN_EXE_jackhmmer-fast").to_string()
}

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let base = std::env::var("CARGO_TARGET_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir());
    let d = base.join(format!("jackhmmer_fast_it_{}_{}", tag, std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

const Q_FA: &str = "\
>q_enz1 Alpha-amylase test query
MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALR
";

const DB_FA: &str = "\
>t_close1 Close homolog 1
MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALR
>t_hom2 Medium homolog 2
MKTAYVAKQRQLSFVKSHFSKQLEERLGLVEVQAPILSRVGNGTQDNLSGAEKAVQIKVKALPDAQFEVIHSLAKWKRQTLGNHDFSAGEGLYTHMKALR
>t_hom3 Divergent homolog 3
LKTGFIAKEREITFVKSHFTKQLDERLGLIDVQSPVLARVGDGSQENLTGAERAVQVRVRPLPDAEFEIVHALARWKKQSLGQHDFTAGEGMYSHMKVLR
>t_decoy1 Random unrelated sequence
GGGGGGGGGGGGGGGGGGGGPPPPPPPPPPPPPPPPPPPPWWWWWWWWWWWWWWWWWWWWCCCCCCCCCCCCCCCCCCCC
>t_decoy2 Another unrelated sequence
ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY
";

#[test]
fn phmmer_and_jackhmmer_end_to_end_and_gzip_parity() {
    let td = temp_dir("e2e");
    let q_path = td.join("q.fa");
    let db_path = td.join("db.fa");
    std::fs::write(&q_path, Q_FA).unwrap();
    std::fs::write(&db_path, DB_FA).unwrap();

    // Create .gz versions via system gzip
    let q_gz = td.join("q.fa.gz");
    let db_gz = td.join("db.fa.gz");
    for (src, dst) in [(&q_path, &q_gz), (&db_path, &db_gz)] {
        let out = Command::new("gzip").arg("-c").arg(src).output().unwrap();
        assert!(out.status.success());
        std::fs::write(dst, out.stdout).unwrap();
    }

    // 1. phmmer plain vs gzip -> identical tblout & domtblout & sto
    let p_tbl1 = td.join("p1.tbl");
    let p_dom1 = td.join("p1.dom");
    let p_pfam1 = td.join("p1.pfam");
    let p_sto1 = td.join("p1.sto");
    let st = Command::new(bin())
        .args(["phmmer", "--cpu", "1", "-o", "/dev/null", "--tblout"])
        .arg(&p_tbl1)
        .arg("--domtblout")
        .arg(&p_dom1)
        .arg("--pfamtblout")
        .arg(&p_pfam1)
        .arg("-A")
        .arg(&p_sto1)
        .arg(&q_path)
        .arg(&db_path)
        .status()
        .unwrap();
    assert!(st.success());

    let p_tbl2 = td.join("p2.tbl");
    let p_dom2 = td.join("p2.dom");
    let p_sto2 = td.join("p2.sto");
    let st = Command::new(bin())
        .args(["phmmer", "--cpu", "4", "-o", "/dev/null", "--tblout"])
        .arg(&p_tbl2)
        .arg("--domtblout")
        .arg(&p_dom2)
        .arg("-A")
        .arg(&p_sto2)
        .arg(&q_gz)
        .arg(&db_gz)
        .status()
        .unwrap();
    assert!(st.success());

    let strip_comments = |p: &std::path::Path| -> String {
        std::fs::read_to_string(p)
            .unwrap()
            .lines()
            .filter(|l| !l.starts_with('#'))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let t1 = strip_comments(&p_tbl1);
    let t2 = strip_comments(&p_tbl2);
    assert!(t1.contains("t_close1") && t1.contains("t_hom2") && t1.contains("t_hom3"));
    assert_eq!(t1, t2, "1t plain vs 4t gzip phmmer tblout must be byte-identical");
    assert_eq!(strip_comments(&p_dom1), strip_comments(&p_dom2));
    assert_eq!(std::fs::read_to_string(&p_sto1).unwrap(), std::fs::read_to_string(&p_sto2).unwrap());
    assert!(std::fs::read_to_string(&p_pfam1).unwrap().contains("t_close1"));

    // 2. jackhmmer -N 3 with checkpoints + portable ISA == avx2 ISA determinism
    let j_tbl1 = td.join("j1.tbl");
    let j_sto1 = td.join("j1.sto");
    let j_chk = td.join("chk");
    let st = Command::new(bin())
        .env("JACKHMMER_FAST_ISA", "portable")
        .args(["jackhmmer", "-N", "3", "--cpu", "1", "-o", "/dev/null", "--tblout"])
        .arg(&j_tbl1)
        .arg("-A")
        .arg(&j_sto1)
        .arg("--chkhmm")
        .arg(&j_chk)
        .arg("--chkali")
        .arg(&j_chk)
        .arg(&q_path)
        .arg(&db_path)
        .status()
        .unwrap();
    assert!(st.success());
    assert!(td.join("chk-1.hmm").exists());
    assert!(td.join("chk-1.sto").exists());

    let j_tbl2 = td.join("j2.tbl");
    let j_sto2 = td.join("j2.sto");
    let st = Command::new(bin())
        .args(["jackhmmer", "-N", "3", "--cpu", "4", "-o", "/dev/null", "--tblout"])
        .arg(&j_tbl2)
        .arg("-A")
        .arg(&j_sto2)
        .arg(&q_gz)
        .arg(&db_gz)
        .status()
        .unwrap();
    assert!(st.success());
    assert_eq!(strip_comments(&j_tbl1), strip_comments(&j_tbl2), "portable 1t vs SIMD 4t jackhmmer must be byte-identical");
    assert_eq!(std::fs::read_to_string(&j_sto1).unwrap(), std::fs::read_to_string(&j_sto2).unwrap());

    // 3. Test alternative weighting/prior/matrix options
    for extra in [
        vec!["--plaplace", "--wnone", "--enone"],
        vec!["--pnone", "--wblosum", "--wid", "0.62", "--eclust", "--eid", "0.62"],
        vec!["--wgsc", "--eset", "2.0", "--mx", "PAM250", "--max", "--nobias", "--nonull2"],
    ] {
        let mut cmd = Command::new(bin());
        cmd.args(["jackhmmer", "-N", "2", "--cpu", "2", "-o", "/dev/null"]);
        cmd.args(&extra);
        cmd.arg(&q_path).arg(&db_path);
        assert!(cmd.status().unwrap().success(), "failed with options {:?}", extra);
    }

    let _ = std::fs::remove_dir_all(&td);
}

#[test]
fn fail_closed_on_bad_inputs_and_flags() {
    let td = temp_dir("failclosed");
    let q_path = td.join("q.fa");
    let db_path = td.join("db.fa");
    let empty_path = td.join("empty.fa");
    let bad_fa = td.join("bad.fa");
    let bad_gz = td.join("bad.fa.gz");
    std::fs::write(&q_path, Q_FA).unwrap();
    std::fs::write(&db_path, DB_FA).unwrap();
    std::fs::write(&empty_path, "").unwrap();
    std::fs::write(&bad_fa, "NOT_A_FASTA_HEADER\nACDEFG\n").unwrap();
    std::fs::write(&bad_gz, [0x1f, 0x8b, 0x08, 0x00, 0, 0, 0, 0, 0, 0, 0xff, 0xff]).unwrap();

    let bad_cases: Vec<Vec<String>> = vec![
        vec!["phmmer".into(), "--unknown-flag".into(), q_path.display().to_string(), db_path.display().to_string()],
        vec!["phmmer".into(), "--tformat".into(), "embl".into(), q_path.display().to_string(), db_path.display().to_string()],
        vec!["phmmer".into(), "--qformat".into(), "stockholm".into(), q_path.display().to_string(), db_path.display().to_string()],
        vec!["phmmer".into(), "--seed".into(), "0".into(), q_path.display().to_string(), db_path.display().to_string()],
        vec!["phmmer".into(), "--mx".into(), "NO_SUCH_MATRIX".into(), q_path.display().to_string(), db_path.display().to_string()],
        vec!["phmmer".into(), "--popen".into(), "0.5".into(), q_path.display().to_string(), db_path.display().to_string()],
        vec!["jackhmmer".into(), "-N".into(), "0".into(), q_path.display().to_string(), db_path.display().to_string()],
        vec!["phmmer".into(), "/nonexistent/query.fa".into(), db_path.display().to_string()],
        vec!["phmmer".into(), q_path.display().to_string(), "/nonexistent/db.fa".into()],
        vec!["phmmer".into(), empty_path.display().to_string(), db_path.display().to_string()],
        vec!["phmmer".into(), bad_fa.display().to_string(), db_path.display().to_string()],
        vec!["phmmer".into(), q_path.display().to_string(), bad_gz.display().to_string()],
    ];

    for args in &bad_cases {
        let out = Command::new(bin()).args(args).output().unwrap();
        assert!(!out.status.success(), "expected failure for args {:?}", args);
    }

    // --device gpu / --gpu 1 must fail closed when CUDA_VISIBLE_DEVICES=""
    let out = Command::new(bin())
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(["phmmer", "--gpu", "1", "-o", "/dev/null"])
        .arg(&q_path)
        .arg(&db_path)
        .output()
        .unwrap();
    assert!(!out.status.success(), "--gpu 1 with no GPU must fail closed");

    // --device auto must fall back cleanly to CPU when CUDA_VISIBLE_DEVICES=""
    let out = Command::new(bin())
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(["phmmer", "--device", "auto", "-o", "/dev/null"])
        .arg(&q_path)
        .arg(&db_path)
        .output()
        .unwrap();
    assert!(out.status.success(), "--device auto with no GPU must fall back to CPU");

    let _ = std::fs::remove_dir_all(&td);
}
