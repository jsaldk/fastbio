use flate2::write::GzEncoder;
use flate2::Compression;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static TEST_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn temp_dir(name: &str) -> PathBuf {
    let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let base = option_env!("CARGO_TARGET_TMPDIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let dir = base.join(format!("fastani_fast_it_{}_{}_{}", name, pid, id));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_fastani-fast")
}

fn gen_seq(len: usize, seed: u64) -> Vec<u8> {
    let bases = *b"ACGT";
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        out.push(bases[((s >> 60) as usize) & 3]);
    }
    out
}

fn mutate_seq(seq: &[u8], rate: f64, seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut out = seq.to_vec();
    for b in &mut out {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((s >> 11) as f64) / ((1u64 << 53) as f64);
        if u < rate {
            let alts: &[u8] = match *b {
                b'A' => b"CGT",
                b'C' => b"AGT",
                b'G' => b"ACT",
                _ => b"ACG",
            };
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = alts[((s >> 60) as usize) % 3];
        }
    }
    out
}

fn revcomp(seq: &[u8]) -> Vec<u8> {
    seq.iter()
        .rev()
        .map(|&b| match b {
            b'A' => b'T',
            b'C' => b'G',
            b'G' => b'C',
            b'T' => b'A',
            _ => b'N',
        })
        .collect()
}

fn write_fasta(path: &Path, records: &[(&str, &[u8])]) {
    let mut f = File::create(path).unwrap();
    for (name, seq) in records {
        writeln!(f, ">{}", name).unwrap();
        for chunk in seq.chunks(80) {
            f.write_all(chunk).unwrap();
            writeln!(f).unwrap();
        }
    }
}

fn write_fasta_gz(path: &Path, records: &[(&str, &[u8])]) {
    let f = File::create(path).unwrap();
    let mut gz = GzEncoder::new(f, Compression::fast());
    for (name, seq) in records {
        writeln!(gz, ">{}", name).unwrap();
        for chunk in seq.chunks(80) {
            gz.write_all(chunk).unwrap();
            writeln!(gz).unwrap();
        }
    }
    gz.finish().unwrap();
}

fn write_fastq(path: &Path, records: &[(&str, &[u8])]) {
    let mut f = File::create(path).unwrap();
    for (name, seq) in records {
        writeln!(f, "@{}", name).unwrap();
        f.write_all(seq).unwrap();
        writeln!(f).unwrap();
        writeln!(f, "+").unwrap();
        let qual = vec![b'I'; seq.len()];
        f.write_all(&qual).unwrap();
        writeln!(f).unwrap();
    }
}

#[test]
fn cli_help_and_version() {
    let out_v = Command::new(bin_path()).arg("-v").output().unwrap();
    assert!(out_v.status.success());
    assert_eq!(String::from_utf8_lossy(&out_v.stdout).trim(), "version 1.33");

    let out_h = Command::new(bin_path()).arg("-h").output().unwrap();
    assert!(out_h.status.success());
    assert!(String::from_utf8_lossy(&out_h.stdout).contains("--fragLen"));
}

#[test]
fn all_modes_formats_matrix_visualize_and_determinism() {
    let dir = temp_dir("modes");
    let g0 = gen_seq(90_000, 101);
    let g95 = mutate_seq(&g0, 0.05, 202);
    let g85 = mutate_seq(&g0, 0.15, 303);
    let g_unrel = gen_seq(90_000, 9999);
    let g0_rc = revcomp(&g0);

    let p0 = dir.join("g0.fa");
    let p95_gz = dir.join("g95.fa.gz");
    let p85_fq = dir.join("g85.fq");
    let p_unrel = dir.join("unrel.fa");
    let p_rc = dir.join("g0_rc.fa");

    write_fasta(&p0, &[("c1", &g0[..50_000]), ("short", &g0[50_000..51_500]), ("c2", &g0[51_500..])]);
    write_fasta_gz(&p95_gz, &[("chr1", &g95)]);
    write_fastq(&p85_fq, &[("r1", &g85)]);
    write_fasta(&p_unrel, &[("u1", &g_unrel)]);
    write_fasta(&p_rc, &[("rc1", &g0_rc)]);

    // 1. Single-pair + --visualize + RC invariance
    let out_rc = dir.join("rc.out");
    let st = Command::new(bin_path())
        .args([
            "-q",
            p0.to_str().unwrap(),
            "-r",
            p_rc.to_str().unwrap(),
            "-o",
            out_rc.to_str().unwrap(),
            "--visualize",
        ])
        .status()
        .unwrap();
    assert!(st.success());
    let rc_txt = fs::read_to_string(&out_rc).unwrap();
    let cols: Vec<&str> = rc_txt.trim().split('\t').collect();
    assert_eq!(cols.len(), 5);
    let ani: f64 = cols[2].parse().unwrap();
    assert!(ani > 99.5, "expected ~100% ANI for RC, got {}", ani);
    // 50000/3000 = 16, 1500/3000 = 0, 38500/3000 = 12 => total_frags = 28
    assert_eq!(cols[4], "28");

    let vis_txt = fs::read_to_string(dir.join("rc.out.visual")).unwrap();
    let first_vis_cols: Vec<&str> = vis_txt.lines().next().unwrap().split('\t').collect();
    assert_eq!(first_vis_cols.len(), 12);

    // 2. Many-to-many + --matrix + -t 1 == -t 4 determinism
    let list_p = dir.join("list.txt");
    {
        let mut lf = File::create(&list_p).unwrap();
        for p in [&p0, &p95_gz, &p85_fq, &p_unrel] {
            writeln!(lf, "{}", p.display()).unwrap();
        }
    }

    let out_t1 = dir.join("all_t1.out");
    let out_t4 = dir.join("all_t4.out");
    for (t, o) in [("1", &out_t1), ("4", &out_t4)] {
        let st = Command::new(bin_path())
            .args([
                "--ql",
                list_p.to_str().unwrap(),
                "--rl",
                list_p.to_str().unwrap(),
                "-o",
                o.to_str().unwrap(),
                "--matrix",
                "-t",
                t,
            ])
            .status()
            .unwrap();
        assert!(st.success());
    }

    assert_eq!(
        fs::read_to_string(&out_t1).unwrap(),
        fs::read_to_string(&out_t4).unwrap(),
        "-t 1 and -t 4 outputs must match bit-for-bit"
    );
    assert_eq!(
        fs::read_to_string(dir.join("all_t1.out.matrix")).unwrap(),
        fs::read_to_string(dir.join("all_t4.out.matrix")).unwrap(),
        "-t 1 and -t 4 matrix files must match bit-for-bit"
    );

    let mat = fs::read_to_string(dir.join("all_t1.out.matrix")).unwrap();
    let mat_lines: Vec<&str> = mat.lines().collect();
    assert_eq!(mat_lines.len(), 5);
    assert_eq!(mat_lines[0], "4");
    assert!(mat_lines[4].ends_with("\tNA\tNA\tNA"));

    // 3. One-to-many (-q + --rl) and many-to-one (--ql + -r)
    let out_1m = dir.join("1m.out");
    assert!(Command::new(bin_path())
        .args([
            "-q",
            p0.to_str().unwrap(),
            "--rl",
            list_p.to_str().unwrap(),
            "-o",
            out_1m.to_str().unwrap(),
            "-t",
            "2",
        ])
        .status()
        .unwrap()
        .success());
    assert_eq!(fs::read_to_string(&out_1m).unwrap().lines().count(), 3);

    let out_m1 = dir.join("m1.out");
    assert!(Command::new(bin_path())
        .args([
            "--ql",
            list_p.to_str().unwrap(),
            "-r",
            p0.to_str().unwrap(),
            "-o",
            out_m1.to_str().unwrap(),
            "-t",
            "2",
        ])
        .status()
        .unwrap()
        .success());
    assert_eq!(fs::read_to_string(&out_m1).unwrap().lines().count(), 3);

    // 4. --visualize rejected on multi-genome input
    let st_vis_err = Command::new(bin_path())
        .args([
            "--ql",
            list_p.to_str().unwrap(),
            "-r",
            p0.to_str().unwrap(),
            "-o",
            dir.join("vis_err.out").to_str().unwrap(),
            "--visualize",
        ])
        .output()
        .unwrap();
    assert!(!st_vis_err.status.success());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn multithreaded_errors_never_deadlock() {
    let dir = temp_dir("mt_err");
    let valid_seq = gen_seq(30_000, 777);
    let ok1 = dir.join("ok1.fa");
    let ok2 = dir.join("ok2.fa");
    let ok3 = dir.join("ok3.fa");
    write_fasta(&ok1, &[("c1", &valid_seq)]);
    write_fasta(&ok2, &[("c1", &valid_seq)]);
    write_fasta(&ok3, &[("c1", &valid_seq)]);

    // Case A: malformed FASTA (not starting with '>' or '@')
    let bad_fa = dir.join("bad.fa");
    fs::write(&bad_fa, b"NOT_A_FASTA_HEADER\nACGTACGT\n").unwrap();

    // Case B: truncated FASTQ
    let bad_fq = dir.join("bad.fq");
    fs::write(&bad_fq, b"@read1\nACGTACGTACGT\n+\nIII\n").unwrap();

    // Case C: corrupted gzip stream
    let bad_gz = dir.join("bad.fa.gz");
    fs::write(&bad_gz, b"\x1f\x8b\x08\x00CORRUPTED_GZIP_BYTES_123456").unwrap();

    // Case D: missing file
    let missing = dir.join("does_not_exist.fa");

    for (label, bad_path) in [
        ("bad_fa", &bad_fa),
        ("bad_fq", &bad_fq),
        ("bad_gz", &bad_gz),
        ("missing", &missing),
    ] {
        let list_p = dir.join(format!("list_{}.txt", label));
        {
            let mut lf = File::create(&list_p).unwrap();
            writeln!(lf, "{}", ok1.display()).unwrap();
            writeln!(lf, "{}", bad_path.display()).unwrap();
            writeln!(lf, "{}", ok2.display()).unwrap();
            writeln!(lf, "{}", ok3.display()).unwrap();
        }
        for threads in ["2", "4"] {
            let out_p = dir.join(format!("out_{}_{}.txt", label, threads));
            let res = Command::new(bin_path())
                .args([
                    "--ql",
                    list_p.to_str().unwrap(),
                    "--rl",
                    list_p.to_str().unwrap(),
                    "-o",
                    out_p.to_str().unwrap(),
                    "-t",
                    threads,
                ])
                .output()
                .unwrap();
            assert!(
                !res.status.success(),
                "expected failure for {} with -t {}",
                label,
                threads
            );
            let err_msg = String::from_utf8_lossy(&res.stderr);
            assert!(
                err_msg.contains("ERROR:"),
                "expected ERROR message for {} with -t {}, got: {}",
                label,
                threads,
                err_msg
            );
        }
    }

    let _ = fs::remove_dir_all(&dir);
}
