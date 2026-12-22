//! Byte-for-byte parity with CD-HIT 4.8.1 on small public fixtures (SwissProt proteins,
//! proGenomes genes). Expected outputs in tests/data/exp_* were produced by upstream
//! cd-hit / cd-hit-est / cd-hit-2d with the same arguments.
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static RUN_ID: AtomicUsize = AtomicUsize::new(0);

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn scratch(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run(tool: &str, args: &[&str], exp: &str, threads: &str, extra_env: &[(&str, &str)]) {
    let d = data();
    let id = RUN_ID.fetch_add(1, Ordering::Relaxed);
    let out = scratch(&format!("{}_{}_{}", exp, threads, id));
    let o = out.join(exp);
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_cdhit-fast"));
    cmd.arg(tool).current_dir(&d).env("CUDA_VISIBLE_DEVICES", "");
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    cmd.args(args).arg("-o").arg(&o).args(["-T", threads]);
    let st = cmd.output().unwrap();
    assert!(st.status.success(), "{} failed: {}", exp, String::from_utf8_lossy(&st.stderr));
    for suf in ["", ".clstr"] {
        let want = std::fs::read(d.join(format!("{}{}", exp, suf))).unwrap();
        let got = std::fs::read(format!("{}{}", o.display(), suf)).unwrap();
        assert!(want == got, "{}{} differs from upstream (threads {}, env {:?})", exp, suf, threads, extra_env);
    }
}

const CASES: &[(&str, &[&str], &str)] = &[
    ("cd-hit", &["-i", "prot600.fa", "-c", "0.9", "-n", "5", "-d", "0"], "exp_p_c90"),
    ("cd-hit", &["-i", "prot600.fa", "-c", "0.6", "-n", "3", "-g", "1", "-d", "0"], "exp_p_c60g1"),
    ("cd-hit", &["-i", "prot600.fa", "-c", "0.5", "-n", "2", "-d", "0"], "exp_p_c50n2"),
    ("cd-hit", &["-i", "prot600.fa", "-c", "0.8", "-n", "5", "-G", "0", "-aS", "0.8", "-p", "1", "-sc", "1"], "exp_p_local"),
    ("cd-hit-est", &["-i", "dna150.fa", "-c", "0.95", "-n", "10", "-d", "0"], "exp_d_c95"),
    ("cd-hit-est", &["-i", "dna150.fa", "-c", "0.9", "-n", "6", "-g", "1", "-d", "0"], "exp_d_c90g1"),
    ("cd-hit-2d", &["-i", "prot600.fa", "-i2", "prot600.fa", "-c", "0.9", "-n", "5", "-d", "0"], "exp_p2d"),
];

#[test]
fn parity_single_thread() {
    for (tool, args, exp) in CASES {
        run(tool, args, exp, "1", &[]);
    }
}

#[test]
fn parity_multi_thread() {
    for (tool, args, exp) in CASES {
        run(tool, args, exp, "8", &[]);
    }
}

#[test]
fn parity_small_windows_and_simd_levels() {
    for (tool, args, exp) in CASES {
        run(tool, args, exp, "4", &[("CDHIT_FAST_WINDOW", "7"), ("CDHIT_FAST_SIMD", "avx2")]);
        run(tool, args, exp, "3", &[("CDHIT_FAST_SIMD", "scalar"), ("CDHIT_FAST_DENSE", "0")]);
        run(tool, args, exp, "2", &[("CDHIT_FAST_BAND", "rust")]);
    }
}

#[test]
fn multi_block_memory_limit() {
    // -M 80 forces several table blocks on this input
    for t in ["1", "6"] {
        run("cd-hit", &["-i", "prot600.fa", "-c", "0.9", "-n", "5", "-d", "0", "-M", "80"], "exp_p_c90_M80", t, &[]);
    }
}

#[test]
fn subcommand_and_info() {
    let st = Command::new(env!("CARGO_BIN_EXE_cdhit-fast")).env("CUDA_VISIBLE_DEVICES", "").arg("--info").output().unwrap();
    assert!(st.status.success());
    let s = String::from_utf8_lossy(&st.stdout);
    assert!(s.contains("cpu:") && s.contains("gpu: none"), "{}", s);
}

/// Regression for short query against >=4k aa representative where the alignment band straddles
/// j = 3277 (upstream 32-bit int * int wrap in local_band_align top-edge init).
#[test]
fn parity_long_rep_band_edge_wrap() {
    const AA: &[u8] = b"ACDEFGHIKLMNPQRSTVWY";
    let mut x = 0x123456789abcdef1u64;
    let mut rep = Vec::with_capacity(4000);
    for _ in 0..4000 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        rep.push(AA[(x % 20) as usize]);
    }
    let mut q = rep[3273..3343].to_vec();
    for pos in [12, 24, 36, 48, 60] {
        let idx = AA.iter().position(|&b| b == q[pos]).unwrap();
        q[pos] = AA[(idx + 1) % 20];
    }
    let dir = scratch("long_rep_wrap");
    let fasta = dir.join("synth_long.fa");
    let rep_s = std::str::from_utf8(&rep).unwrap();
    let q_s = std::str::from_utf8(&q).unwrap();
    std::fs::write(&fasta, format!(">rep4k\n{}\n>short70\n{}\n", rep_s, q_s)).unwrap();

    // Expected .clstr outputs verified directly against upstream CD-HIT 4.8.1 -T 1.
    let cases: &[(&str, &[&str], &str, usize)] = &[
        (
            "c90",
            &["-c", "0.9", "-n", "5", "-d", "0"],
            ">Cluster 0\n0\t4000aa, >rep4k... *\n>Cluster 1\n0\t70aa, >short70... *\n",
            2,
        ),
        (
            "c85",
            &["-c", "0.85", "-n", "5", "-d", "0", "-p", "1"],
            ">Cluster 0\n0\t4000aa, >rep4k... *\n1\t70aa, >short70... at 1:70:1:3343/87.14%\n",
            1,
        ),
        (
            "c80U10",
            &["-c", "0.8", "-U", "10", "-n", "5", "-d", "0", "-p", "1"],
            ">Cluster 0\n0\t4000aa, >rep4k... *\n1\t70aa, >short70... at 1:70:1:3343/87.14%\n",
            1,
        ),
    ];
    let envs: &[(&str, &[(&str, &str)])] = &[
        ("def", &[]),
        ("rust", &[("CDHIT_FAST_BAND", "rust")]),
        ("scalar", &[("CDHIT_FAST_SIMD", "scalar")]),
        ("avx2", &[("CDHIT_FAST_SIMD", "avx2")]),
    ];
    for &(name, args, exp_clstr, exp_reps) in cases {
        for threads in ["1", "8"] {
            for &(etag, extra_env) in envs {
                let out = dir.join(format!("{}_T{}_{}", name, threads, etag));
                let mut cmd = Command::new(env!("CARGO_BIN_EXE_cdhit-fast"));
                cmd.arg("cd-hit")
                    .env("CUDA_VISIBLE_DEVICES", "")
                    .arg("-i")
                    .arg(&fasta)
                    .args(args)
                    .arg("-o")
                    .arg(&out)
                    .args(["-T", threads]);
                for &(k, v) in extra_env {
                    cmd.env(k, v);
                }
                let st = cmd.output().unwrap();
                assert!(st.status.success(), "{}: {}", name, String::from_utf8_lossy(&st.stderr));
                let clstr = std::fs::read_to_string(format!("{}.clstr", out.display())).unwrap();
                assert_eq!(clstr, exp_clstr, "{} T={} {}", name, threads, etag);
                let reps_fa = std::fs::read_to_string(&out).unwrap();
                assert_eq!(reps_fa.lines().filter(|l| l.starts_with('>')).count(), exp_reps);
            }
        }
    }
}

/// Regression for upstream CLI flags `-B 1` and `cd-hit-est -ap 1`.
#[test]
fn cli_flags_store_disk_and_align_pos() {
    run("cd-hit", &["-i", "prot600.fa", "-c", "0.9", "-n", "5", "-d", "0", "-B", "1"], "exp_p_c90", "1", &[]);
    run("cd-hit", &["-i", "prot600.fa", "-c", "0.9", "-n", "5", "-d", "0", "-B", "1", "-M", "80"], "exp_p_c90_M80", "4", &[]);
    run("cd-hit", &["-i", "prot600.fa", "-c", "0.9", "-n", "5", "-d", "0", "-ap", "1"], "exp_p_c90", "1", &[]);
    run("cd-hit-est", &["-i", "dna150.fa", "-c", "0.95", "-n", "10", "-d", "0", "-ap", "1"], "exp_d_c95", "4", &[]);

    // Verify `cd-hit-est -ap 1` disables reverse-strand clustering (option_r = 0), matching upstream 4.8.1.
    let dir = scratch("est_ap1");
    let fasta = dir.join("est_ap.fa");
    let s1 = "ATGCTAGCTAGCTAGGCTAGCTAGCTAGCTAGCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCG";
    let rc: String = s1
        .bytes()
        .rev()
        .map(|b| match b {
            b'A' => 'T',
            b'T' => 'A',
            b'C' => 'G',
            b'G' => 'C',
            _ => b as char,
        })
        .collect();
    let sub = &s1[15..75];
    std::fs::write(&fasta, format!(">s1\n{}\n>rc\n{}\n>sub\n{}\n", s1, rc, sub)).unwrap();

    let out_ap1 = dir.join("ap1");
    let st = Command::new(env!("CARGO_BIN_EXE_cdhit-fast"))
        .arg("cd-hit-est")
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(["-i", fasta.to_str().unwrap(), "-o", out_ap1.to_str().unwrap(), "-c", "0.9", "-n", "8", "-d", "0", "-p", "1", "-ap", "1", "-T", "1"])
        .output()
        .unwrap();
    assert!(st.status.success(), "-ap 1 failed: {}", String::from_utf8_lossy(&st.stderr));
    let clstr_ap1 = std::fs::read_to_string(format!("{}.clstr", out_ap1.display())).unwrap();
    assert_eq!(
        clstr_ap1,
        ">Cluster 0\n0\t82nt, >s1... *\n1\t60nt, >sub... at 1:60:16:75/+/100.00%\n>Cluster 1\n0\t82nt, >rc... *\n"
    );

    let out_ap0 = dir.join("ap0");
    let st = Command::new(env!("CARGO_BIN_EXE_cdhit-fast"))
        .arg("cd-hit-est")
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(["-i", fasta.to_str().unwrap(), "-o", out_ap0.to_str().unwrap(), "-c", "0.9", "-n", "8", "-d", "0", "-p", "1", "-ap", "0", "-T", "1"])
        .output()
        .unwrap();
    assert!(st.status.success(), "-ap 0 failed: {}", String::from_utf8_lossy(&st.stderr));
    let clstr_ap0 = std::fs::read_to_string(format!("{}.clstr", out_ap0.display())).unwrap();
    assert_eq!(
        clstr_ap0,
        ">Cluster 0\n0\t82nt, >s1... *\n1\t82nt, >rc... at 82:1:1:82/-/100.00%\n2\t60nt, >sub... at 1:60:16:75/+/100.00%\n"
    );
}
