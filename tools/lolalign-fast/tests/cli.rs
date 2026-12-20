//! End-to-end tests of the command-line tool on a subset of the Foldseek example structures.
//! `tests/data/expected_upstream.m8` is the output of the reference implementation
//! (`foldseek easy-search --alignment-type 3 --exhaustive-search 1 -e inf`) for these structures.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_lolalign-fast");

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

fn scratch(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Runs the tool; returns (success, stderr).
fn run(args: &[&str], envs: &[(&str, &str)]) -> (bool, String) {
    let mut c = Command::new(BIN);
    c.args(args);
    for (k, v) in envs {
        c.env(k, v);
    }
    let out = c.output().expect("failed to start lolalign-fast");
    (out.status.success(), String::from_utf8_lossy(&out.stderr).into_owned())
}

/// Short chains (12-20 residues, truncated test domains): their self alignments are not perfect upstream
/// (probability below 1; with `--lolalign-multidomain 0` some cover only 1-3 residues).
fn short_chains() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/short_chains")
}

/// Search the test structures against themselves; returns the m8 text.
fn search(tag: &str, extra: &[&str], envs: &[(&str, &str)]) -> Option<String> {
    search_in(&data(), tag, extra, envs)
}

/// Search the structures in `d` against themselves; returns the m8 text.
fn search_in(d: &Path, tag: &str, extra: &[&str], envs: &[(&str, &str)]) -> Option<String> {
    let dir = scratch(tag);
    let out = dir.join("out.m8");
    let tmp = dir.join("tmp");
    let mut args = vec![
        "easy-search", d.to_str().unwrap(), d.to_str().unwrap(), out.to_str().unwrap(), tmp.to_str().unwrap(),
        "--alignment-type", "3", "--exhaustive-search", "1", "-e", "inf", "--threads", "2",
    ];
    args.extend_from_slice(extra);
    let (ok, err) = run(&args, envs);
    if !ok {
        if err.contains("does not support") {
            return None; // requested instruction set not available on this machine
        }
        panic!("lolalign-fast failed: {}", err);
    }
    Some(std::fs::read_to_string(out).unwrap())
}

/// query -> its rows in output order
fn blocks(m8: &str) -> BTreeMap<String, Vec<String>> {
    let mut b: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for l in m8.lines() {
        b.entry(l.split('\t').next().unwrap().to_string()).or_default().push(l.to_string());
    }
    b
}

#[test]
fn matches_reference_output() {
    let expected = std::fs::read_to_string(data().join("expected_upstream.m8")).unwrap();
    let got = search("reference", &["--device", "cpu"], &[]).unwrap();
    // identical rows, identical hit order per query (query blocks may come in another order)
    assert_eq!(blocks(&got), blocks(&expected));
}

#[test]
fn instruction_sets_agree() {
    let base = search("isa_auto", &["--device", "cpu"], &[]).unwrap();
    for isa in ["scalar", "avx2", "avx512"] {
        if let Some(out) = search(&format!("isa_{}", isa), &["--device", "cpu"], &[("LOLALIGN_ISA", isa)]) {
            assert_eq!(out, base, "LOLALIGN_ISA={} differs", isa);
        }
    }
}

#[test]
fn falls_back_to_cpu_without_gpu() {
    let cpu = search("dev_cpu", &["--device", "cpu"], &[]).unwrap();
    let auto = search("dev_auto", &["--device", "auto", "--threads", "8"], &[("CUDA_VISIBLE_DEVICES", "")]).unwrap();
    assert_eq!(auto, cpu);
    let dir = scratch("dev_cuda");
    let d = data();
    let out = dir.join("o.m8");
    let (ok, err) = run(
        &[d.to_str().unwrap(), d.to_str().unwrap(), "-o", out.to_str().unwrap(), "--device", "cuda"],
        &[("CUDA_VISIBLE_DEVICES", "")],
    );
    assert!(!ok && err.contains("CUDA requested but unavailable"), "{}", err);
}

#[test]
fn self_search_aligns_self_pairs() {
    // Self pairs are aligned like any other pair, as upstream does, so the expected rows include
    // self hits with probability < 1 and, with --lolalign-multidomain 0, partial self alignments.
    let s = short_chains();
    let pdb = s.join("pdb");
    for md in ["1", "0"] {
        let expected = std::fs::read_to_string(s.join(format!("expected_upstream_md{}.m8", md))).unwrap();
        let got = search_in(&pdb, &format!("short_md{}", md), &["--device", "cpu", "--lolalign-multidomain", md], &[]).unwrap();
        assert_eq!(blocks(&got), blocks(&expected), "--lolalign-multidomain {}", md);
    }
}

fn gpu_available() -> bool {
    let probe = scratch("gpu_probe");
    let q = data().join("d1asha_");
    let (ok, _) = run(
        &[q.to_str().unwrap(), q.to_str().unwrap(), "-o", probe.join("p.m8").to_str().unwrap(), "--device", "cuda"],
        &[],
    );
    ok
}

#[test]
fn gpu_matches_cpu_when_available() {
    // skipped unless a CUDA device and the back-end library are present
    if !gpu_available() {
        return;
    }
    let cpu = search("gpu_cpu", &["--device", "cpu"], &[]).unwrap();
    let gpu = search("gpu_cuda", &["--device", "cuda"], &[]).unwrap();
    assert_eq!(blocks(&gpu), blocks(&cpu));
    let pdb = short_chains().join("pdb");
    for md in ["1", "0"] {
        let expected = std::fs::read_to_string(short_chains().join(format!("expected_upstream_md{}.m8", md))).unwrap();
        let gpu = search_in(&pdb, &format!("gpu_short_md{}", md), &["--device", "cuda", "--lolalign-multidomain", md], &[]).unwrap();
        assert_eq!(blocks(&gpu), blocks(&expected), "GPU, --lolalign-multidomain {}", md);
    }
}

#[test]
fn pairwise_query_against_directory() {
    let expected = std::fs::read_to_string(data().join("expected_upstream.m8")).unwrap();
    let want: Vec<&str> = expected.lines().filter(|l| l.starts_with("d1asha_\t")).collect();
    let dir = scratch("pairwise");
    let out = dir.join("o.m8");
    let d = data();
    let (ok, err) = run(
        &[d.join("d1asha_").to_str().unwrap(), d.to_str().unwrap(), "-o", out.to_str().unwrap(), "--threads", "3", "--device", "cpu"],
        &[],
    );
    assert!(ok, "{}", err);
    let got = std::fs::read_to_string(out).unwrap();
    assert_eq!(got.lines().collect::<Vec<_>>(), want);
}

#[test]
fn custom_columns() {
    let dir = scratch("columns");
    let out = dir.join("o.m8");
    let d = data();
    let (ok, err) = run(
        &[
            d.join("1tim.pdb.gz").to_str().unwrap(), d.to_str().unwrap(), "-o", out.to_str().unwrap(), "--device", "cpu",
            "--format-output", "query,target,prob,evalue,cigar",
        ],
        &[],
    );
    assert!(ok, "{}", err);
    let got = std::fs::read_to_string(out).unwrap();
    let rows: Vec<Vec<&str>> = got.lines().map(|l| l.split('\t').collect()).collect();
    assert_eq!(rows.len(), 2 * 6, "two chains against six chains");
    for r in &rows {
        assert_eq!(r.len(), 5);
        let p: f64 = r[2].parse().unwrap();
        assert!((0.0..=1.0).contains(&p), "probability out of range: {}", p);
        assert!(r[4].chars().all(|c| c.is_ascii_digit() || "MID".contains(c)));
    }
}
