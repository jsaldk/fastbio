use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_makeblastdb-fast"))
}

fn temp_dir(name: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("makeblastdb_fast_test_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn test_prot_roundtrip_and_determinism() {
    let d = temp_dir("prot");
    let fa = d.join("in.faa");
    fs::write(
        &fa,
        ">sp|P12345|PROT_HUMAN Human test protein\nACDEFGHIKLMNPQRSTVWYBZXUOJ\n\
         >gi|98765|ref|NP_001.2| RefSeq protein\nMKTLLVAAALLLGGG\n\
         >pdb|1ABC|A Chain A\nWWWWYYYYKKKK\n\
         >bare_id\nacdefghik\n",
    )
    .unwrap();

    let db1 = d.join("db_scalar");
    let db2 = d.join("db_avx2");
    for (db, simd, t) in [(&db1, "scalar", "1"), (&db2, "avx2", "4")] {
        let st = Command::new(bin_path())
            .args([
                "--program",
                "makeblastdb",
                "-in",
                fa.to_str().unwrap(),
                "-dbtype",
                "prot",
                "-out",
                db.to_str().unwrap(),
                "-title",
                "UnitProt",
                "-parse_seqids",
                "-hash_index",
                "-taxid",
                "9606",
                "--date",
                "Dec 24, 2026  8:00 AM",
                "--simd",
                simd,
                "-t",
                t,
            ])
            .status()
            .unwrap();
        assert!(st.success());
    }

    for ext in ["pin", "phr", "psq", "psi", "psd", "phi", "phd", "pni", "pnd", "pog"] {
        let a = fs::read(format!("{}.{ext}", db1.display())).unwrap();
        let b = fs::read(format!("{}.{ext}", db2.display())).unwrap();
        assert_eq!(a, b, "determinism mismatch in .{ext}");
    }

    let info = Command::new(bin_path())
        .args(["--program", "blastdbcmd", "-db", db1.to_str().unwrap(), "-info"])
        .output()
        .unwrap();
    assert!(info.status.success());
    let info_s = String::from_utf8(info.stdout).unwrap();
    assert!(info_s.contains("Database: UnitProt"));
    assert!(info_s.contains("4 sequences; 62 total residues"));

    let out = Command::new(bin_path())
        .args([
            "--program",
            "blastdbcmd",
            "-db",
            db1.to_str().unwrap(),
            "-entry",
            "P12345,NP_001.2,1ABC_A,bare_id",
            "-outfmt",
            "%o|%a|%T|%l|%s",
        ])
        .output()
        .unwrap();
    assert!(out.status.success());
    let s = String::from_utf8(out.stdout).unwrap();
    assert!(s.contains("0|P12345|9606|26|ACDEFGHIKLMNPQRSTVWYBZXUOJ"));
    assert!(s.contains("1|NP_001.2|9606|15|MKTLLVAAALLLGGG"));
    assert!(s.contains("2|1ABC_A|9606|12|WWWWYYYYKKKK"));
    assert!(s.contains("3|bare_id|9606|9|ACDEFGHIK"));

    let _ = fs::remove_dir_all(&d);
}

#[test]
fn test_nucl_ambiguities_range_and_revcomp() {
    let d = temp_dir("nucl");
    let fa = d.join("in.fna");
    let big_n = "N".repeat(5000);
    fs::write(
        &fa,
        format!(
            ">chr1 test nucl\nACGTMRWSYKVHDBNUacgt\n\
             >chr2 big gap\nAAAAACCCCC{big_n}GGGGGTTTTT\n"
        ),
    )
    .unwrap();

    let db = d.join("ndb");
    let st = Command::new(bin_path())
        .args([
            "--program",
            "makeblastdb",
            "-in",
            fa.to_str().unwrap(),
            "-dbtype",
            "nucl",
            "-out",
            db.to_str().unwrap(),
            "-parse_seqids",
            "-hash_index",
            "--date",
            "Dec 24, 2026  8:00 AM",
            "-t",
            "2",
        ])
        .status()
        .unwrap();
    assert!(st.success());

    let out = Command::new(bin_path())
        .args([
            "--program",
            "blastdbcmd",
            "-db",
            db.to_str().unwrap(),
            "-entry",
            "chr1",
            "-outfmt",
            "%s",
        ])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_eq!(
        String::from_utf8(out.stdout).unwrap().trim(),
        "ACGTMRWSYKVHDBNTACGT"
    );

    let rc = Command::new(bin_path())
        .args([
            "--program",
            "blastdbcmd",
            "-db",
            db.to_str().unwrap(),
            "-entry",
            "chr1",
            "-range",
            "1-4",
            "-strand",
            "minus",
            "-outfmt",
            "%s",
        ])
        .output()
        .unwrap();
    assert!(rc.status.success());
    assert_eq!(String::from_utf8(rc.stdout).unwrap().trim(), "ACGT");

    let gap = Command::new(bin_path())
        .args([
            "--program",
            "blastdbcmd",
            "-db",
            db.to_str().unwrap(),
            "-entry",
            "chr2",
            "-range",
            "6-5015",
            "-outfmt",
            "%s",
        ])
        .output()
        .unwrap();
    assert!(gap.status.success());
    let gap_s = String::from_utf8(gap.stdout).unwrap();
    assert_eq!(gap_s.trim(), format!("CCCCC{big_n}GGGGG"));

    let _ = fs::remove_dir_all(&d);
}

#[test]
fn test_fail_closed_invalid_inputs() {
    let d = temp_dir("fail");
    let cases: &[&[&str]] = &[
        &["--program", "makeblastdb"],
        &["--program", "makeblastdb", "-in", "nope.fa", "-dbtype", "prot"],
        &["--program", "makeblastdb", "-in", "nope.fa", "-dbtype", "invalid"],
        &["--program", "blastdbcmd", "-db", "no_such_db", "-info"],
    ];
    for args in cases {
        let st = Command::new(bin_path()).args(*args).status().unwrap();
        assert!(!st.success(), "expected failure for {args:?}");
    }
    let _ = fs::remove_dir_all(&d);
}
