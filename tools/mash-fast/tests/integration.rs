use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_mash-fast"))
}

fn temp_dir(name: &str) -> PathBuf {
    let mut d = std::env::temp_dir();
    d.push(format!("mash_fast_test_{}_{}", name, std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn test_version_and_help() {
    let out = Command::new(bin_path()).arg("--version").output().unwrap();
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "2.1");

    let out = Command::new(bin_path()).arg("-h").output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("sketch"));
    assert!(text.contains("dist"));
    assert!(text.contains("triangle"));
    assert!(text.contains("screen"));
    assert!(text.contains("paste"));
    assert!(text.contains("info"));
}

#[test]
fn test_known_murmur3_hashes_and_roundtrip_msh() {
    let dir = temp_dir("mm3_roundtrip");
    let fa = dir.join("seq.fa");
    fs::write(
        &fa,
        ">s1 first seq\nACGTACGTACGTACGTACGTACGTACGTACGTACGT\n>s2 second\nTTTTGGGGCCCCAAAAACGTACGTACGTACGTACGT\n",
    )
    .unwrap();

    // k=21 (64-bit)
    let out_prefix = dir.join("sk21");
    let st = Command::new(bin_path())
        .args(["sketch", "-o"])
        .arg(&out_prefix)
        .arg(&fa)
        .status()
        .unwrap();
    assert!(st.success());

    let msh = dir.join("sk21.msh");
    let info = Command::new(bin_path())
        .args(["info", "-d"])
        .arg(&msh)
        .output()
        .unwrap();
    assert!(info.status.success());
    let json = String::from_utf8_lossy(&info.stdout);
    // Known exact MurmurHash3_x64_128 canonical hashes for ACGT*5+A and CGT*5+AC
    assert!(json.contains("13036166743686632327"));
    assert!(json.contains("14156136840626709849"));
    assert!(json.contains("\"hashBits\" : 64"));
    assert!(json.contains("\"kmer\" : 21"));

    // k=16 (32-bit)
    let out16 = dir.join("sk16");
    let st = Command::new(bin_path())
        .args(["sketch", "-k", "16", "-o"])
        .arg(&out16)
        .arg(&fa)
        .status()
        .unwrap();
    assert!(st.success());
    let info16 = Command::new(bin_path())
        .args(["info", "-d"])
        .arg(dir.join("sk16.msh"))
        .output()
        .unwrap();
    let json16 = String::from_utf8_lossy(&info16.stdout);
    assert!(json16.contains("\"hashBits\" : 32"));
    assert!(json16.contains("2886031495"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_deterministic_multithreading_dist_triangle_screen_paste() {
    let dir = temp_dir("det_mt");
    let f1 = dir.join("g1.fa");
    let f2 = dir.join("g2.fa");

    // Deterministic synthetic 20kb genomes with ~2% divergence
    let mut s1 = Vec::with_capacity(20000);
    let mut s2 = Vec::with_capacity(20000);
    let bases = b"ACGT";
    let mut x: u64 = 0x123456789abcdef0;
    for i in 0..20000 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let b = bases[(x & 3) as usize];
        s1.push(b);
        if i % 50 == 0 {
            s2.push(bases[((x + 1) & 3) as usize]);
        } else {
            s2.push(b);
        }
    }
    fs::write(&f1, format!(">g1 ref\n{}\n", String::from_utf8(s1).unwrap())).unwrap();
    fs::write(&f2, format!(">g2 qry\n{}\n", String::from_utf8(s2).unwrap())).unwrap();

    // Sketch -p 1 vs -p 4
    let m1 = dir.join("m1");
    let m4 = dir.join("m4");
    assert!(Command::new(bin_path())
        .args(["sketch", "-p", "1", "-o"])
        .arg(&m1)
        .arg(&f1)
        .arg(&f2)
        .status()
        .unwrap()
        .success());
    assert!(Command::new(bin_path())
        .args(["sketch", "-p", "4", "-o"])
        .arg(&m4)
        .arg(&f1)
        .arg(&f2)
        .status()
        .unwrap()
        .success());

    let d1 = Command::new(bin_path())
        .args(["info", "-d"])
        .arg(dir.join("m1.msh"))
        .output()
        .unwrap();
    let d4 = Command::new(bin_path())
        .args(["info", "-d"])
        .arg(dir.join("m4.msh"))
        .output()
        .unwrap();
    assert_eq!(d1.stdout, d4.stdout);

    // Dist -p 1 vs -p 4
    let dist1 = Command::new(bin_path())
        .args(["dist", "-p", "1"])
        .arg(dir.join("m1.msh"))
        .arg(dir.join("m1.msh"))
        .output()
        .unwrap();
    let dist4 = Command::new(bin_path())
        .args(["dist", "-p", "4"])
        .arg(dir.join("m1.msh"))
        .arg(dir.join("m1.msh"))
        .output()
        .unwrap();
    assert!(dist1.status.success());
    assert_eq!(dist1.stdout, dist4.stdout);
    let dist_s = String::from_utf8_lossy(&dist1.stdout);
    assert!(dist_s.contains("1000/1000"));

    // Triangle -p 1 vs -p 4
    let tri1 = Command::new(bin_path())
        .args(["triangle", "-p", "1"])
        .arg(dir.join("m1.msh"))
        .output()
        .unwrap();
    let tri4 = Command::new(bin_path())
        .args(["triangle", "-p", "4"])
        .arg(dir.join("m1.msh"))
        .output()
        .unwrap();
    assert!(tri1.status.success());
    assert_eq!(tri1.stdout, tri4.stdout);

    // Screen -p 1 vs -p 4 (normal & -w)
    let scr1 = Command::new(bin_path())
        .args(["screen", "-p", "1"])
        .arg(dir.join("m1.msh"))
        .arg(&f1)
        .output()
        .unwrap();
    let scr4 = Command::new(bin_path())
        .args(["screen", "-p", "4"])
        .arg(dir.join("m1.msh"))
        .arg(&f1)
        .output()
        .unwrap();
    assert!(scr1.status.success());
    assert_eq!(scr1.stdout, scr4.stdout);

    // Paste
    let p_out = dir.join("pasted");
    assert!(Command::new(bin_path())
        .args(["paste"])
        .arg(&p_out)
        .arg(dir.join("m1.msh"))
        .arg(dir.join("m4.msh"))
        .status()
        .unwrap()
        .success());
    let info_p = Command::new(bin_path())
        .args(["info", "-H"])
        .arg(dir.join("pasted.msh"))
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&info_p.stdout).contains("Sketches:                      4"));

    // Error handling with -p 4 on missing file must exit cleanly without hanging!
    let err = Command::new(bin_path())
        .args(["screen", "-p", "4"])
        .arg(dir.join("m1.msh"))
        .arg(dir.join("does_not_exist.fq"))
        .output()
        .unwrap();
    assert!(!err.status.success());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_protein_and_reads_mode() {
    let dir = temp_dir("prot_reads");
    let prot = dir.join("p.faa");
    fs::write(&prot, ">p1 enz\nACDEFGHIKLMNPQRSTVWYACDEFGHIK\n").unwrap();
    let pm = dir.join("p");
    assert!(Command::new(bin_path())
        .args(["sketch", "-a", "-o"])
        .arg(&pm)
        .arg(&prot)
        .status()
        .unwrap()
        .success());
    let info = Command::new(bin_path())
        .args(["info", "-d"])
        .arg(dir.join("p.msh"))
        .output()
        .unwrap();
    let s = String::from_utf8_lossy(&info.stdout);
    assert!(s.contains("\"kmer\" : 9"));
    assert!(s.contains("\"alphabet\" : \"ACDEFGHIKLMNPQRSTVWY\""));
    assert!(s.contains("4466809907174975050"));

    // Reads mode with -r -m 2
    let fq = dir.join("r.fq");
    let seq = "ACGTACGTACGTACGTACGTACGTACGTACGTACGT";
    let qual = "I".repeat(seq.len());
    fs::write(
        &fq,
        format!("@r1\n{seq}\n+\n{qual}\n@r2\n{seq}\n+\n{qual}\n@r3\nTTTTGGGGCCCCAAAAACGTACGTACGTACGTACGT\n+\n{qual}\n"),
    )
    .unwrap();
    let rm = dir.join("rm2");
    assert!(Command::new(bin_path())
        .args(["sketch", "-r", "-m", "2", "-o"])
        .arg(&rm)
        .arg(&fq)
        .status()
        .unwrap()
        .success());
    let cnt = Command::new(bin_path())
        .args(["info", "-c"])
        .arg(dir.join("rm2.msh"))
        .output()
        .unwrap();
    assert!(cnt.status.success());
    assert!(String::from_utf8_lossy(&cnt.stdout).contains("#Sketch\tBin\tFrequency"));

    let _ = fs::remove_dir_all(&dir);
}
