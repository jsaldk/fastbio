use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use flate2::write::GzEncoder;
use flate2::Compression;

static COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("clustalw_fast_test_{tag}_{pid}_{id}"));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create test tempdir");
        Self { path }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_clustalw-fast")
}

/// Deterministic LCG pseudo-random homologous sequence generator (zero external fixtures needed).
fn generate_protein_fasta(n_seqs: usize, base_len: usize, seed: u64) -> String {
    const AA: &[u8] = b"ACDEFGHIKLMNPQRSTVWY";
    let mut state = seed;
    let mut next_u64 = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        state
    };

    let ancestor: Vec<u8> = (0..base_len)
        .map(|_| AA[(next_u64() >> 33) as usize % AA.len()])
        .collect();

    let mut out = String::new();
    for s in 0..n_seqs {
        out.push_str(&format!(">prot_{:03}\n", s + 1));
        let mut seq = Vec::with_capacity(base_len + 16);
        let rate = 10 + (s % 5) * 8; // 10%..42% divergence
        for &ch in &ancestor {
            let r = ((next_u64() >> 33) % 100) as usize;
            if r < 2 {
                // small deletion
                continue;
            } else if r < 4 {
                // small insertion + residue
                seq.push(AA[(next_u64() >> 33) as usize % AA.len()]);
                seq.push(ch);
            } else if r < rate {
                seq.push(AA[(next_u64() >> 33) as usize % AA.len()]);
            } else {
                seq.push(ch);
            }
        }
        for chunk in seq.chunks(60) {
            out.push_str(std::str::from_utf8(chunk).unwrap());
            out.push('\n');
        }
    }
    out
}

fn generate_dna_fasta(n_seqs: usize, base_len: usize, seed: u64) -> String {
    const NT: &[u8] = b"ACGT";
    let mut state = seed;
    let mut next_u64 = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        state
    };

    let ancestor: Vec<u8> = (0..base_len)
        .map(|_| NT[(next_u64() >> 33) as usize % NT.len()])
        .collect();

    let mut out = String::new();
    for s in 0..n_seqs {
        out.push_str(&format!(">dna_{:03}\n", s + 1));
        let mut seq = Vec::with_capacity(base_len + 16);
        let rate = 8 + (s % 4) * 6;
        for &ch in &ancestor {
            let r = ((next_u64() >> 33) % 100) as usize;
            if r < 2 {
                continue;
            } else if r < 4 {
                seq.push(NT[(next_u64() >> 33) as usize % NT.len()]);
                seq.push(ch);
            } else if r < rate {
                seq.push(NT[(next_u64() >> 33) as usize % NT.len()]);
            } else {
                seq.push(ch);
            }
        }
        for chunk in seq.chunks(60) {
            out.push_str(std::str::from_utf8(chunk).unwrap());
            out.push('\n');
        }
    }
    out
}

fn run_ok(args: &[&str], env_extra: &[(&str, &str)]) -> std::process::Output {
    let mut cmd = Command::new(bin_path());
    cmd.args(args);
    for &(k, v) in env_extra {
        cmd.env(k, v);
    }
    let out = cmd.output().expect("spawn clustalw-fast");
    assert!(
        out.status.success(),
        "command {:?} failed: status={:?}\nstdout={}\nstderr={}",
        args,
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    out
}

fn write_text(path: &Path, text: &str) {
    fs::write(path, text).expect("write test file");
}

#[test]
fn test_help_and_version() {
    for flag in ["-HELP", "--help"] {
        let out = run_ok(&[flag], &[]);
        let s = String::from_utf8_lossy(&out.stdout);
        assert!(s.contains("CLUSTAL 2.1"), "help missing version: {s}");
        assert!(s.contains("-INFILE="), "help missing -INFILE: {s}");
    }
    for flag in ["-VERSION", "--version"] {
        let out = run_ok(&[flag], &[]);
        let s = String::from_utf8_lossy(&out.stdout);
        assert!(s.contains("CLUSTAL 2.1"), "version mismatch: {s}");
    }
}

#[test]
fn test_protein_align_all_formats() {
    let dir = TempDir::new("prot_fmts");
    let fasta = dir.file("prot.fa");
    write_text(&fasta, &generate_protein_fasta(12, 90, 42));

    let formats = [
        ("CLUSTAL", "out.aln", "CLUSTAL 2.1 multiple sequence alignment"),
        ("FASTA", "out.fasta", ">prot_"),
        ("PHYLIP", "out.phy", "12 "),
        ("NEXUS", "out.nxs", "#NEXUS"),
        ("PIR", "out.pir", ">P1;prot_"),
        ("GCG", "out.msf", "PileUp"),
        ("GDE", "out.gde", "%prot_"),
    ];

    for (fmt, fname, marker) in formats {
        let out_file = dir.file(fname);
        let dnd_file = dir.file(&format!("{fmt}.dnd"));
        run_ok(
            &[
                &format!("-INFILE={}", fasta.display()),
                "-ALIGN",
                &format!("-OUTPUT={fmt}"),
                &format!("-OUTFILE={}", out_file.display()),
                &format!("-NEWTREE={}", dnd_file.display()),
                "-THREADS=4",
                "-QUIET",
            ],
            &[],
        );
        let content = fs::read_to_string(&out_file).expect("read alignment output");
        assert!(
            content.contains(marker),
            "format {fmt} missing marker '{marker}': {}",
            &content[..content.len().min(200)]
        );
        let dnd = fs::read_to_string(&dnd_file).expect("read dnd");
        assert!(dnd.trim_end().ends_with(';'), "invalid Newick for {fmt}");
    }

    // Also test -OUTORDER=INPUT, -SEQNOS=ON, -STATS
    let out_ord = dir.file("ord.aln");
    let stats = dir.file("ord.stats");
    run_ok(
        &[
            &format!("-INFILE={}", fasta.display()),
            "-ALIGN",
            "-OUTORDER=INPUT",
            "-SEQNOS=ON",
            &format!("-OUTFILE={}", out_ord.display()),
            &format!("-STATS={}", stats.display()),
            "-THREADS=4",
            "-QUIET",
        ],
        &[],
    );
    let content = fs::read_to_string(&out_ord).unwrap();
    let first_seq_line = content
        .lines()
        .find(|l| l.starts_with("prot_"))
        .expect("has seq line");
    assert!(first_seq_line.starts_with("prot_001"), "expected INPUT order");
    let stats_text = fs::read_to_string(&stats).unwrap();
    assert!(stats_text.contains("nseqs: 12"));
    assert!(stats_text.contains("aln_len:"));
}

#[test]
fn test_dna_align_and_matrices() {
    let dir = TempDir::new("dna_modes");
    let fasta = dir.file("dna.fa");
    write_text(&fasta, &generate_dna_fasta(14, 120, 99));

    for (tag, extra) in [
        ("default", vec![]),
        ("quicktree", vec!["-QUICKTREE"]),
        ("clustalw", vec!["-DNAMATRIX=CLUSTALW"]),
        ("upgma", vec!["-CLUSTERING=UPGMA"]),
        ("explicit_dna", vec!["-TYPE=DNA"]),
    ] {
        let out_file = dir.file(&format!("{tag}.aln"));
        let dnd_file = dir.file(&format!("{tag}.dnd"));
        let mut args = vec![
            format!("-INFILE={}", fasta.display()),
            "-ALIGN".to_string(),
            format!("-OUTFILE={}", out_file.display()),
            format!("-NEWTREE={}", dnd_file.display()),
            "-THREADS=4".to_string(),
            "-QUIET".to_string(),
        ];
        for e in extra {
            args.push(e.to_string());
        }
        let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
        run_ok(&arg_refs, &[]);
        let s = fs::read_to_string(&out_file).unwrap();
        assert!(s.contains("CLUSTAL 2.1 multiple sequence alignment"));
        assert!(s.contains("dna_001"));
    }
}

#[test]
fn test_protein_matrices_gap_flags_and_iteration() {
    let dir = TempDir::new("prot_opts");
    let fasta = dir.file("prot.fa");
    write_text(&fasta, &generate_protein_fasta(10, 80, 777));

    for (tag, extra) in [
        ("blosum", vec!["-MATRIX=BLOSUM"]),
        ("pam", vec!["-MATRIX=PAM"]),
        ("id", vec!["-MATRIX=ID"]),
        ("quicktree", vec!["-QUICKTREE"]),
        ("upgma", vec!["-CLUSTERING=UPGMA"]),
        ("endgaps", vec!["-ENDGAPS"]),
        ("nopgap_nohgap", vec!["-NOPGAP", "-NOHGAP"]),
        ("maxdiv", vec!["-MAXDIV=50"]),
        ("iter_aln", vec!["-ITERATION=alignment", "-NUMITER=2"]),
    ] {
        let out_file = dir.file(&format!("{tag}.aln"));
        let dnd_file = dir.file(&format!("{tag}.dnd"));
        let mut args = vec![
            format!("-INFILE={}", fasta.display()),
            "-ALIGN".to_string(),
            format!("-OUTFILE={}", out_file.display()),
            format!("-NEWTREE={}", dnd_file.display()),
            "-THREADS=4".to_string(),
            "-QUIET".to_string(),
        ];
        for e in extra {
            args.push(e.to_string());
        }
        let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
        run_ok(&arg_refs, &[]);
        assert!(fs::metadata(&out_file).unwrap().len() > 100);
    }
}

#[test]
fn test_usetree_newtree_convert() {
    let dir = TempDir::new("trees_conv");
    let fasta = dir.file("prot.fa");
    write_text(&fasta, &generate_protein_fasta(12, 85, 314));

    let full_aln = dir.file("full.aln");
    let full_dnd = dir.file("full.dnd");
    run_ok(
        &[
            &format!("-INFILE={}", fasta.display()),
            "-ALIGN",
            &format!("-OUTFILE={}", full_aln.display()),
            &format!("-NEWTREE={}", full_dnd.display()),
            "-THREADS=4",
            "-QUIET",
        ],
        &[],
    );

    // -NEWTREE only (no -ALIGN) must match full_dnd byte-for-byte
    let only_dnd = dir.file("only.dnd");
    run_ok(
        &[
            &format!("-INFILE={}", fasta.display()),
            &format!("-NEWTREE={}", only_dnd.display()),
            "-THREADS=4",
            "-QUIET",
        ],
        &[],
    );
    assert_eq!(fs::read(&full_dnd).unwrap(), fs::read(&only_dnd).unwrap());

    // -ALIGN -USETREE and -USETREE alone must match full_aln byte-for-byte
    for (tag, with_align) in [("u1", true), ("u2", false)] {
        let out_aln = dir.file(&format!("{tag}.aln"));
        let mut args = vec![
            format!("-INFILE={}", fasta.display()),
            format!("-USETREE={}", full_dnd.display()),
            format!("-OUTFILE={}", out_aln.display()),
            "-THREADS=4".to_string(),
            "-QUIET".to_string(),
        ];
        if with_align {
            args.push("-ALIGN".to_string());
        }
        let refs: Vec<&str> = args.iter().map(String::as_str).collect();
        run_ok(&refs, &[]);
        assert_eq!(
            fs::read(&full_aln).unwrap(),
            fs::read(&out_aln).unwrap(),
            "usetree mismatch for {tag}"
        );
    }

    // -CONVERT
    let conv_fa = dir.file("conv.fasta");
    run_ok(
        &[
            &format!("-INFILE={}", full_aln.display()),
            "-CONVERT",
            "-OUTPUT=FASTA",
            &format!("-OUTFILE={}", conv_fa.display()),
            "-QUIET",
        ],
        &[],
    );
    assert!(fs::read_to_string(&conv_fa).unwrap().starts_with('>'));
}

#[test]
fn test_tree_and_bootstrap() {
    let dir = TempDir::new("phylo");
    let fasta = dir.file("prot.fa");
    write_text(&fasta, &generate_protein_fasta(10, 90, 555));
    let aln = dir.file("prot.aln");
    run_ok(
        &[
            &format!("-INFILE={}", fasta.display()),
            "-ALIGN",
            &format!("-OUTFILE={}", aln.display()),
            "-THREADS=4",
            "-QUIET",
        ],
        &[],
    );

    run_ok(
        &[
            &format!("-INFILE={}", aln.display()),
            "-TREE",
            "-KIMURA",
            "-TOSSGAPS",
            "-OUTPUTTREE=DIST",
            "-PIM",
            "-QUIET",
        ],
        &[],
    );
    assert!(dir.file("prot.ph").exists());
    assert!(dir.file("prot.dst").exists());
    assert!(dir.file("prot.pim").exists());

    let phb1 = dir.file("boot1.phb");
    let phb2 = dir.file("boot2.phb");
    for out in [&phb1, &phb2] {
        run_ok(
            &[
                &format!("-INFILE={}", aln.display()),
                "-BOOTSTRAP=25",
                "-SEED=111",
                &format!("-OUTFILE={}", out.display()),
                "-QUIET",
            ],
            &[],
        );
    }
    assert_eq!(
        fs::read(&phb1).unwrap(),
        fs::read(&phb2).unwrap(),
        "bootstrap with fixed seed must be deterministic"
    );
}

#[test]
fn test_gzip_input_parity() {
    let dir = TempDir::new("gz_in");
    let fasta_text = generate_protein_fasta(12, 95, 888);
    let plain = dir.file("input.fa");
    let gz = dir.file("input.fa.gz");
    write_text(&plain, &fasta_text);
    {
        let f = fs::File::create(&gz).unwrap();
        let mut enc = GzEncoder::new(f, Compression::default());
        enc.write_all(fasta_text.as_bytes()).unwrap();
        enc.finish().unwrap();
    }

    let plain_aln = dir.file("plain.aln");
    let plain_dnd = dir.file("plain.dnd");
    let gz_aln = dir.file("gz.aln");
    let gz_dnd = dir.file("gz.dnd");

    run_ok(
        &[
            &format!("-INFILE={}", plain.display()),
            "-ALIGN",
            &format!("-OUTFILE={}", plain_aln.display()),
            &format!("-NEWTREE={}", plain_dnd.display()),
            "-THREADS=4",
            "-QUIET",
        ],
        &[],
    );
    run_ok(
        &[
            &format!("-INFILE={}", gz.display()),
            "-ALIGN",
            &format!("-OUTFILE={}", gz_aln.display()),
            &format!("-NEWTREE={}", gz_dnd.display()),
            "-THREADS=4",
            "-QUIET",
        ],
        &[],
    );
    assert_eq!(fs::read(&plain_aln).unwrap(), fs::read(&gz_aln).unwrap());
    assert_eq!(fs::read(&plain_dnd).unwrap(), fs::read(&gz_dnd).unwrap());
}

#[test]
fn test_multithread_and_simd_determinism() {
    let dir = TempDir::new("det");
    let prot = dir.file("prot.fa");
    let dna = dir.file("dna.fa");
    write_text(&prot, &generate_protein_fasta(24, 150, 2026));
    write_text(&dna, &generate_dna_fasta(20, 180, 2027));

    // Protein: 1t == 4t == 8t == scalar
    let mut prot_alns = Vec::new();
    let mut prot_dnds = Vec::new();
    for (tag, args_th, env_simd) in [
        ("t1", vec!["-THREADS=1"], None),
        ("t4", vec!["-THREADS=4"], None),
        ("t8", vec!["--threads", "8"], None),
        ("scalar", vec!["-THREADS=1"], Some("scalar")),
    ] {
        let aln = dir.file(&format!("p_{tag}.aln"));
        let dnd = dir.file(&format!("p_{tag}.dnd"));
        let mut args = vec![
            format!("-INFILE={}", prot.display()),
            "-ALIGN".to_string(),
            format!("-OUTFILE={}", aln.display()),
            format!("-NEWTREE={}", dnd.display()),
            "-QUIET".to_string(),
        ];
        for a in args_th {
            args.push(a.to_string());
        }
        let refs: Vec<&str> = args.iter().map(String::as_str).collect();
        let env = env_simd.map(|v| vec![("CLUSTALW_SIMD", v)]).unwrap_or_default();
        run_ok(&refs, &env);
        prot_alns.push((tag, fs::read(&aln).unwrap()));
        prot_dnds.push((tag, fs::read(&dnd).unwrap()));
    }
    for i in 1..prot_alns.len() {
        assert_eq!(
            prot_alns[0].1, prot_alns[i].1,
            "protein aln mismatch: {} vs {}",
            prot_alns[0].0, prot_alns[i].0
        );
        assert_eq!(
            prot_dnds[0].1, prot_dnds[i].1,
            "protein dnd mismatch: {} vs {}",
            prot_dnds[0].0, prot_dnds[i].0
        );
    }

    // DNA: 1t == 4t == scalar
    let d1 = dir.file("d1.aln");
    let d4 = dir.file("d4.aln");
    let ds = dir.file("ds.aln");
    run_ok(&[&format!("-INFILE={}", dna.display()), "-ALIGN", &format!("-OUTFILE={}", d1.display()), "-THREADS=1", "-QUIET"], &[]);
    run_ok(&[&format!("-INFILE={}", dna.display()), "-ALIGN", &format!("-OUTFILE={}", d4.display()), "-THREADS=4", "-QUIET"], &[]);
    run_ok(&[&format!("-INFILE={}", dna.display()), "-ALIGN", &format!("-OUTFILE={}", ds.display()), "-THREADS=1", "-QUIET"], &[("CLUSTALW_SIMD", "scalar")]);
    assert_eq!(fs::read(&d1).unwrap(), fs::read(&d4).unwrap());
    assert_eq!(fs::read(&d1).unwrap(), fs::read(&ds).unwrap());
}

#[test]
fn test_deadlock_free_error_handling_multithreaded() {
    let dir = TempDir::new("errs");

    let empty = dir.file("empty.fa");
    write_text(&empty, "");

    let single = dir.file("single.fa");
    write_text(&single, ">only_one\nACDEFGHIKLMNPQRSTVWY\n");

    let dup = dir.file("dup.fa");
    write_text(&dup, ">same_name\nACDEFGHIKL\n>same_name\nACDEFGHIKM\n");

    let malformed = dir.file("bad.fa");
    write_text(&malformed, "not a valid sequence file at all\n\n");

    let valid = dir.file("ok.fa");
    write_text(&valid, &generate_protein_fasta(6, 50, 11));

    let bad_tree = dir.file("bad.dnd");
    write_text(&bad_tree, "(nonexistent_a:0.1,nonexistent_b:0.2);\n");

    let missing = dir.file("does_not_exist.fa");
    let bad_out = dir.file("no_such_subdir/out.aln");

    let error_cases: Vec<(&str, Vec<String>)> = vec![
        ("missing_file_eq", vec![format!("-INFILE={}", missing.display()), "-THREADS=4".into(), "-QUIET".into()]),
        ("missing_file_sp", vec![format!("-INFILE={}", missing.display()), "--threads".into(), "4".into(), "-QUIET".into()]),
        ("empty_file", vec![format!("-INFILE={}", empty.display()), "-THREADS=4".into(), "-QUIET".into()]),
        ("single_seq", vec![format!("-INFILE={}", single.display()), "-THREADS=4".into(), "-QUIET".into()]),
        ("duplicate_names", vec![format!("-INFILE={}", dup.display()), "-THREADS=4".into(), "-QUIET".into()]),
        ("malformed_input", vec![format!("-INFILE={}", malformed.display()), "--threads".into(), "4".into(), "-QUIET".into()]),
        ("unknown_flag", vec![format!("-INFILE={}", valid.display()), "-NOSUCHFLAG".into(), "-THREADS=4".into()]),
        ("zero_threads", vec![format!("-INFILE={}", valid.display()), "--threads".into(), "0".into()]),
        ("bad_usetree", vec![format!("-INFILE={}", valid.display()), format!("-USETREE={}", bad_tree.display()), "-THREADS=4".into(), "-QUIET".into()]),
        ("unwritable_out", vec![format!("-INFILE={}", valid.display()), format!("-OUTFILE={}", bad_out.display()), "-THREADS=4".into(), "-QUIET".into()]),
    ];

    for (name, args) in error_cases {
        let t0 = Instant::now();
        let out = Command::new(bin_path())
            .args(&args)
            .output()
            .expect("spawn clustalw-fast");
        let elapsed = t0.elapsed();
        assert!(
            !out.status.success(),
            "error case '{name}' unexpectedly succeeded (rc=0)"
        );
        assert!(
            elapsed < Duration::from_secs(5),
            "error case '{name}' took too long ({elapsed:?}) — possible deadlock"
        );
    }
}
