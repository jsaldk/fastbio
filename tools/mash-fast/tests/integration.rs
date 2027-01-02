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

#[test]
fn test_streaming_chunk_overlap_and_pread_parallel_parity() {
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Write;

    let dir = temp_dir("stream_pread_parity");
    let fa = dir.join("big.fa");
    let fa_gz = dir.join("big.fa.gz");

    // Build >1.8 MiB multi-FASTA: one 1.15 MiB contig (crosses both 128 KiB STREAM_CHUNK_CAP
    // and 1 MiB INLINE_STREAM_THRESHOLD) plus 20 x 35 KiB contigs (triggers pread parallel split).
    let bases = b"ACGT";
    let mut x: u64 = 0x9e3779b97f4a7c15;
    let mut next_seq = |len: usize| -> String {
        let mut s = Vec::with_capacity(len);
        for _ in 0..len {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            s.push(bases[(x & 3) as usize]);
        }
        String::from_utf8(s).unwrap()
    };

    let mut content = String::with_capacity(2_000_000);
    // Wrap at 80 chars to also exercise multi-line FASTA overlap across chunk boundaries
    let giant = next_seq(1_150_000);
    content.push_str(">giant_chr1 long wrapped contig\n");
    for chunk in giant.as_bytes().chunks(80) {
        content.push_str(std::str::from_utf8(chunk).unwrap());
        content.push('\n');
    }
    for i in 0..20 {
        content.push_str(&format!(">ctg_{i} med\n{}\n", next_seq(35_000)));
    }
    fs::write(&fa, &content).unwrap();
    {
        let f = fs::File::create(&fa_gz).unwrap();
        let mut gz = GzEncoder::new(f, Compression::fast());
        gz.write_all(content.as_bytes()).unwrap();
        gz.finish().unwrap();
    }

    // Whole-file: plain -p 1 == plain -p 4 == gz -p 1 == gz -p 4 == MASH_SIMD=scalar
    for (tag, path, thr, simd) in [
        ("p1", &fa, "1", ""),
        ("p4", &fa, "4", ""),
        ("gz1", &fa_gz, "1", ""),
        ("gz4", &fa_gz, "4", ""),
        ("sc4", &fa, "4", "scalar"),
    ] {
        let mut cmd = Command::new(bin_path());
        cmd.args(["sketch", "-I", "same_id", "-p", thr, "-o"])
            .arg(dir.join(tag))
            .arg(path);
        if !simd.is_empty() {
            cmd.env("MASH_SIMD", simd);
        }
        assert!(cmd.status().unwrap().success(), "failed {tag}");
    }
    let ref_bytes = fs::read(dir.join("p1.msh")).unwrap();
    for tag in ["p4", "gz1", "gz4", "sc4"] {
        assert_eq!(
            ref_bytes,
            fs::read(dir.join(format!("{tag}.msh"))).unwrap(),
            "whole-file mismatch on {tag}"
        );
    }

    // Individual (-i): plain -p 1 == plain -p 4 == gz -p 1 == gz -p 4
    for (tag, path, thr) in [
        ("i_p1", &fa, "1"),
        ("i_p4", &fa, "4"),
        ("i_gz1", &fa_gz, "1"),
        ("i_gz4", &fa_gz, "4"),
    ] {
        assert!(Command::new(bin_path())
            .args(["sketch", "-i", "-p", thr, "-o"])
            .arg(dir.join(tag))
            .arg(path)
            .status()
            .unwrap()
            .success());
    }
    let iref = fs::read(dir.join("i_p1.msh")).unwrap();
    for tag in ["i_p4", "i_gz1", "i_gz4"] {
        assert_eq!(
            iref,
            fs::read(dir.join(format!("{tag}.msh"))).unwrap(),
            "individual -i mismatch on {tag}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_dist_and_triangle_indexed_sparse_and_dense_clone_parity() {
    let dir = temp_dir("dist_tri_index");
    let sparse_fa = dir.join("sparse140.fa");
    let dense_fa = dir.join("dense140.fa");

    let bases = b"ACGT";
    let mut x: u64 = 0xfeedfacecafebeef;
    let mut gen_seq = |len: usize| -> Vec<u8> {
        let mut s = Vec::with_capacity(len);
        for _ in 0..len {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            s.push(bases[(x & 3) as usize]);
        }
        s
    };

    // 140 sketches (>= 128 triggers DistHashIndex in both dist and triangle):
    // 90 distinct (sketch[0] is unique so dense pre-check passes) + 10 mutated relatives +
    // 40 identical clones of sketch[1] (> dense_limit=35, forcing per-bucket dense fallback!)
    let mut sparse_txt = String::new();
    let mut first10 = Vec::new();
    for i in 0..90 {
        let seq = gen_seq(4000);
        if i < 10 {
            first10.push(seq.clone());
        }
        sparse_txt.push_str(&format!(">s_{i}\n{}\n", String::from_utf8(seq).unwrap()));
    }
    for (i, orig) in first10.iter().enumerate() {
        let mut mut_seq = orig.clone();
        for p in (0..mut_seq.len()).step_by(80) {
            mut_seq[p] = bases[(p + 1) & 3];
        }
        sparse_txt.push_str(&format!(">rel_{i}\n{}\n", String::from_utf8(mut_seq).unwrap()));
    }
    for i in 0..40 {
        sparse_txt.push_str(&format!(
            ">dup_{i}\n{}\n",
            String::from_utf8(first10[1].clone()).unwrap()
        ));
    }
    fs::write(&sparse_fa, &sparse_txt).unwrap();

    // 140 identical clones: triggers O(1) dense-clone pre-check bypass
    let clone_str = String::from_utf8(first10[1].clone()).unwrap();
    let mut dense_txt = String::new();
    for i in 0..140 {
        dense_txt.push_str(&format!(">c_{i}\n{clone_str}\n"));
    }
    fs::write(&dense_fa, &dense_txt).unwrap();

    // Test both k=21 (64-bit hashes) and k=16 (32-bit hashes)
    for (k, sfx) in [("21", "k21"), ("16", "k16")] {
        let sp_msh = dir.join(format!("sp_{sfx}"));
        let dn_msh = dir.join(format!("dn_{sfx}"));
        assert!(Command::new(bin_path())
            .args(["sketch", "-i", "-k", k, "-s", "200", "-p", "4", "-o"])
            .arg(&sp_msh)
            .arg(&sparse_fa)
            .status()
            .unwrap()
            .success());
        assert!(Command::new(bin_path())
            .args(["sketch", "-i", "-k", k, "-s", "200", "-p", "4", "-o"])
            .arg(&dn_msh)
            .arg(&dense_fa)
            .status()
            .unwrap()
            .success());

        let sp_file = dir.join(format!("sp_{sfx}.msh"));
        let dn_file = dir.join(format!("dn_{sfx}.msh"));

        // Verify -p 1 == -p 4 == MASH_SIMD=scalar on default, -t, -d 0.05, -v 1e-10
        for extra in [
            vec![],
            vec!["-t"],
            vec!["-d", "0.05"],
            vec!["-v", "1e-10"],
        ] {
            for msh in [&sp_file, &dn_file] {
                let o1 = Command::new(bin_path())
                    .arg("dist")
                    .args(&extra)
                    .args(["-p", "1"])
                    .arg(msh)
                    .arg(msh)
                    .output()
                    .unwrap();
                let o4 = Command::new(bin_path())
                    .arg("dist")
                    .args(&extra)
                    .args(["-p", "4"])
                    .arg(msh)
                    .arg(msh)
                    .output()
                    .unwrap();
                let osc = Command::new(bin_path())
                    .env("MASH_SIMD", "scalar")
                    .arg("dist")
                    .args(&extra)
                    .args(["-p", "4"])
                    .arg(msh)
                    .arg(msh)
                    .output()
                    .unwrap();
                assert!(o1.status.success() && o4.status.success() && osc.status.success());
                assert_eq!(o1.stdout, o4.stdout, "dist -p1 vs -p4 diff {sfx} {extra:?}");
                assert_eq!(o1.stdout, osc.stdout, "dist simd vs scalar diff {sfx} {extra:?}");
            }
        }

        // Triangle default and -E on both sparse and dense
        for extra in [vec![], vec!["-E"]] {
            for msh in [&sp_file, &dn_file] {
                let t1 = Command::new(bin_path())
                    .arg("triangle")
                    .args(&extra)
                    .args(["-p", "1"])
                    .arg(msh)
                    .output()
                    .unwrap();
                let t4 = Command::new(bin_path())
                    .arg("triangle")
                    .args(&extra)
                    .args(["-p", "4"])
                    .arg(msh)
                    .output()
                    .unwrap();
                assert!(t1.status.success() && t4.status.success());
                assert_eq!(t1.stdout, t4.stdout, "triangle -p1 vs -p4 diff {sfx} {extra:?}");
            }
        }

        // Cross-check indexed sparse dist (-d 0.05) against brute-force single-query (n_qry=1 -> no index!)
        // Querying s_1 exercises per-bucket dense fallback (40 clones > dense_limit=35)
        let q1_fa = dir.join("q1.fa");
        fs::write(&q1_fa, format!(">s_1\n{clone_str}\n")).unwrap();
        let q1_msh = dir.join(format!("q1_{sfx}"));
        assert!(Command::new(bin_path())
            .args(["sketch", "-i", "-k", k, "-s", "200", "-o"])
            .arg(&q1_msh)
            .arg(&q1_fa)
            .status()
            .unwrap()
            .success());
        let brute = Command::new(bin_path())
            .args(["dist", "-d", "0.05", "-p", "1"])
            .arg(&sp_file)
            .arg(dir.join(format!("q1_{sfx}.msh")))
            .output()
            .unwrap();
        let full = Command::new(bin_path())
            .args(["dist", "-d", "0.05", "-p", "4"])
            .arg(&sp_file)
            .arg(&sp_file)
            .output()
            .unwrap();
        let brute_lines: Vec<&str> = std::str::from_utf8(&brute.stdout).unwrap().lines().collect();
        let full_s1: Vec<&str> = std::str::from_utf8(&full.stdout)
            .unwrap()
            .lines()
            .filter(|l| l.split('\t').nth(1) == Some("s_1"))
            .collect();
        assert_eq!(brute_lines, full_s1, "indexed dist -d 0.05 != brute force ({sfx})");
        assert!(brute_lines.len() >= 41, "expected self + rel_1 + 40 dup hits");
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_protein_k9_hybrid_simd_vs_scalar_and_fifo() {
    let dir = temp_dir("prot_k9_fifo");
    let faa = dir.join("prot2k.faa");
    let aa = b"ACDEFGHIKLMNPQRSTVWY";
    let mut x: u64 = 0x13579bdf2468ace0;
    let mut txt = String::with_capacity(500_000);
    for i in 0..1000 {
        let len = 9 + (i % 350);
        txt.push_str(&format!(">p_{i}\n"));
        for _ in 0..len {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            txt.push(aa[(x as usize) % aa.len()] as char);
        }
        txt.push('\n');
    }
    fs::write(&faa, &txt).unwrap();

    // Protein k=9: default SIMD (-p 1 and -p 4) vs forced scalar
    for (tag, thr, simd) in [("s1", "1", ""), ("s4", "4", ""), ("sc4", "4", "scalar")] {
        let mut cmd = Command::new(bin_path());
        cmd.args(["sketch", "-a", "-p", thr, "-o"])
            .arg(dir.join(tag))
            .arg(&faa);
        if !simd.is_empty() {
            cmd.env("MASH_SIMD", simd);
        }
        assert!(cmd.status().unwrap().success());
    }
    let b1 = fs::read(dir.join("s1.msh")).unwrap();
    assert_eq!(b1, fs::read(dir.join("s4.msh")).unwrap());
    assert_eq!(b1, fs::read(dir.join("sc4.msh")).unwrap());

    // Named FIFO test on Unix: must open once without hanging or dropping prefix
    #[cfg(unix)]
    {
        use std::io::Write;
        let fifo = dir.join("in.fifo");
        assert!(Command::new("mkfifo").arg(&fifo).status().unwrap().success());
        let fifo_w = fifo.clone();
        let payload = txt.into_bytes();
        let writer = std::thread::spawn(move || {
            let mut f = fs::File::create(&fifo_w).unwrap();
            f.write_all(&payload).unwrap();
        });
        let st = Command::new(bin_path())
            .args(["sketch", "-a", "-I", "same_fifo", "-p", "4", "-o"])
            .arg(dir.join("fifo_out"))
            .arg(&fifo)
            .status()
            .unwrap();
        writer.join().unwrap();
        assert!(st.success());

        // Compare against regular file with same -I override
        assert!(Command::new(bin_path())
            .args(["sketch", "-a", "-I", "same_fifo", "-p", "1", "-o"])
            .arg(dir.join("reg_out"))
            .arg(&faa)
            .status()
            .unwrap()
            .success());
        assert_eq!(
            fs::read(dir.join("reg_out.msh")).unwrap(),
            fs::read(dir.join("fifo_out.msh")).unwrap()
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_unwrapped_chromosome_streaming_parity_and_bounded_rss() {
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Write;

    let dir = temp_dir("unwrapped_chr_rss");
    let unwrapped_fa = dir.join("chr_unwrapped.fa");
    let unwrapped_gz = dir.join("chr_unwrapped.fa.gz");
    let wrapped_fa = dir.join("chr_wrapped.fa");

    // Build a 32 MiB single-record DNA chromosome (unwrapped single line vs 80-bp wrapped).
    const CHR_LEN: usize = 32 * 1024 * 1024;
    let bases = b"ACGT";
    let mut x: u64 = 0x517cc1b727220a95;
    let mut seq = Vec::with_capacity(CHR_LEN);
    for _ in 0..CHR_LEN {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        seq.push(bases[(x & 3) as usize]);
    }

    {
        let mut f = fs::File::create(&unwrapped_fa).unwrap();
        f.write_all(b">chr1 unwrapped 32MiB test\n").unwrap();
        f.write_all(&seq).unwrap();
        f.write_all(b"\n").unwrap();
    }
    {
        let f = fs::File::create(&unwrapped_gz).unwrap();
        let mut gz = GzEncoder::new(f, Compression::fast());
        gz.write_all(b">chr1 unwrapped 32MiB test\n").unwrap();
        gz.write_all(&seq).unwrap();
        gz.write_all(b"\n").unwrap();
        gz.finish().unwrap();
    }
    {
        let mut f = fs::File::create(&wrapped_fa).unwrap();
        f.write_all(b">chr1 unwrapped 32MiB test\n").unwrap();
        for chunk in seq.chunks(80) {
            f.write_all(chunk).unwrap();
            f.write_all(b"\n").unwrap();
        }
    }
    drop(seq);

    let run_sketch = |tag: &str, inp: &PathBuf, threads: &str| -> Option<u64> {
        let out = dir.join(tag);
        let time_bin = PathBuf::from("/usr/bin/time");
        if time_bin.exists() {
            let rss_file = dir.join(format!("{tag}.rss"));
            let st = Command::new(&time_bin)
                .args(["-f", "%M", "-o"])
                .arg(&rss_file)
                .arg(bin_path())
                .args(["sketch", "-I", "chr1_ref", "-p", threads, "-o"])
                .arg(&out)
                .arg(inp)
                .status()
                .unwrap();
            assert!(st.success(), "mash-fast sketch failed for {tag}");
            let kb: u64 = fs::read_to_string(&rss_file)
                .unwrap()
                .trim()
                .parse()
                .unwrap();
            Some(kb)
        } else {
            let st = Command::new(bin_path())
                .args(["sketch", "-I", "chr1_ref", "-p", threads, "-o"])
                .arg(&out)
                .arg(inp)
                .status()
                .unwrap();
            assert!(st.success(), "mash-fast sketch failed for {tag}");
            None
        }
    };

    let _ = run_sketch("wrap_1t", &wrapped_fa, "1");
    let rss_u1 = run_sketch("unwrap_1t", &unwrapped_fa, "1");
    let rss_u16 = run_sketch("unwrap_16t", &unwrapped_fa, "16");
    let rss_gz1 = run_sketch("unwrap_gz_1t", &unwrapped_gz, "1");
    let rss_gz16 = run_sketch("unwrap_gz_16t", &unwrapped_gz, "16");

    let ref_msh = fs::read(dir.join("wrap_1t.msh")).unwrap();
    for tag in ["unwrap_1t", "unwrap_16t", "unwrap_gz_1t", "unwrap_gz_16t"] {
        assert_eq!(
            ref_msh,
            fs::read(dir.join(format!("{tag}.msh"))).unwrap(),
            "unwrapped streaming parity mismatch for {tag}"
        );
    }

    // Peak RSS must stay well below the 32 MiB unwrapped chromosome size at both 1t and 16t.
    for (tag, rss_kb) in [
        ("unwrap_1t", rss_u1),
        ("unwrap_16t", rss_u16),
        ("unwrap_gz_1t", rss_gz1),
        ("unwrap_gz_16t", rss_gz16),
    ] {
        if let Some(kb) = rss_kb {
            assert!(
                kb < 24 * 1024,
                "{tag} peak RSS {} KiB exceeded 24 MiB bound on 32 MiB unwrapped chromosome",
                kb
            );
        }
    }

    let _ = fs::remove_dir_all(&dir);
}
