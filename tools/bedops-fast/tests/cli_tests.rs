use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_bedops-fast")
}

fn temp_dir(tag: &str) -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "bedops_fast_test_{}_{}_{}",
        std::process::id(),
        id,
        tag
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create test dir");
    dir
}

fn write_file(dir: &Path, name: &str, content: &str) -> PathBuf {
    let p = dir.join(name);
    fs::write(&p, content).expect("write test fixture");
    p
}

#[test]
fn sort_bed_lexicographic_stable_and_flags() {
    let dir = temp_dir("sort");
    let raw = write_file(
        &dir,
        "raw.bed",
        "chr2\t10\t20\tz\nchr10\t5\t15\ta\nchr1\t10\t20\tfirst\nchr1\t10\t20\tsecond\nchr1\t10\t20\tfirst\nchr1\t5\t12\tx\n",
    );

    // Default stable sort matching BEDOPS order.
    let out = Command::new(bin())
        .args(["sort-bed", raw.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success());
    let expected = "chr1\t5\t12\tx\nchr1\t10\t20\tfirst\nchr1\t10\t20\tsecond\nchr1\t10\t20\tfirst\nchr10\t5\t15\ta\nchr2\t10\t20\tz\n";
    assert_eq!(String::from_utf8(out.stdout).unwrap(), expected);

    // --unique removes exact duplicate lines.
    let uniq = Command::new(bin())
        .args(["sort-bed", "--unique", raw.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(uniq.status.success());
    assert_eq!(
        String::from_utf8(uniq.stdout).unwrap(),
        "chr1\t5\t12\tx\nchr1\t10\t20\tfirst\nchr1\t10\t20\tsecond\nchr10\t5\t15\ta\nchr2\t10\t20\tz\n"
    );

    // --duplicates emits duplicate rows.
    let dups = Command::new(bin())
        .args(["sort-bed", "--duplicates", raw.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(dups.status.success());
    assert_eq!(
        String::from_utf8(dups.stdout).unwrap(),
        "chr1\t10\t20\tfirst\nchr1\t10\t20\tfirst\n"
    );

    // --check-sort fails on unsorted, passes on sorted.
    let chk_fail = Command::new(bin())
        .args(["sort-bed", "--check-sort", raw.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!chk_fail.status.success());

    let sorted = write_file(&dir, "sorted.bed", expected);
    let chk_ok = Command::new(bin())
        .args(["sort-bed", "--check-sort", sorted.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(chk_ok.status.success());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sort_bed_determinism_t1_vs_t16() {
    let dir = temp_dir("det");
    let mut data = String::new();
    let mut x: u64 = 0x1234_5678_9abc_def0;
    for i in 0..20_000u64 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
        let c = (x % 24) + 1;
        let s = (x >> 16) % 50_000;
        let e = s + ((x >> 32) % 200) + 1;
        data.push_str(&format!("chr{c}\t{s}\t{e}\tid_{i}\n"));
    }
    let f = write_file(&dir, "big.bed", &data);

    let o1 = Command::new(bin())
        .args(["sort-bed", "--threads", "1", f.to_str().unwrap()])
        .output()
        .unwrap();
    let o16 = Command::new(bin())
        .args(["sort-bed", "--threads", "16", f.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(o1.status.success() && o16.status.success());
    assert_eq!(o1.stdout, o16.stdout);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn malformed_bed_fail_fast_mt_no_deadlock() {
    let dir = temp_dir("malformed");
    let mut data = String::new();
    for i in 0..5000 {
        data.push_str(&format!("chr1\t{}\t{}\tid_{i}\n", i * 10, i * 10 + 5));
    }
    data.push_str("chr1\tnot_a_number\t100\tbad\n");
    for i in 5001..10000 {
        data.push_str(&format!("chr1\t{}\t{}\tid_{i}\n", i * 10, i * 10 + 5));
    }
    let bad = write_file(&dir, "bad.bed", &data);

    for t in ["1", "2", "4"] {
        let t0 = Instant::now();
        let out = Command::new(bin())
            .args(["sort-bed", "--threads", t, bad.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(!out.status.success(), "expected failure at t={t}");
        assert!(
            t0.elapsed().as_secs_f64() < 2.0,
            "malformed sort took too long at t={t}"
        );
    }

    // Also test start >= end and missing file across subcommands.
    let zero = write_file(&dir, "zero.bed", "chr1\t10\t10\n");
    let out_z = Command::new(bin())
        .args(["bedops", "-m", zero.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!out_z.status.success());

    let miss = Command::new(bin())
        .args(["bedextract", "--list-chr", "/nonexistent_bedops_fast_file.bed"])
        .output()
        .unwrap();
    assert!(!miss.status.success());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn bedops_all_ops_and_chop() {
    let dir = temp_dir("bedops");
    let a = write_file(&dir, "a.bed", "chr1\t10\t50\ta1\nchr1\t50\t80\ta2\nchr1\t100\t200\ta3\n");
    let b = write_file(&dir, "b.bed", "chr1\t20\t30\tb1\nchr1\t150\t250\tb2\n");

    let run_op = |args: &[&str]| -> String {
        let out = Command::new(bin())
            .arg("bedops")
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "bedops {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    };

    assert_eq!(run_op(&["-m", a.to_str().unwrap()]), "chr1\t10\t80\nchr1\t100\t200\n");
    assert_eq!(run_op(&["-i", a.to_str().unwrap(), b.to_str().unwrap()]), "chr1\t20\t30\nchr1\t150\t200\n");
    assert_eq!(run_op(&["-d", a.to_str().unwrap(), b.to_str().unwrap()]), "chr1\t10\t20\nchr1\t30\t80\nchr1\t100\t150\n");
    assert_eq!(run_op(&["-s", a.to_str().unwrap(), b.to_str().unwrap()]), "chr1\t10\t20\nchr1\t30\t80\nchr1\t100\t150\nchr1\t200\t250\n");
    assert_eq!(run_op(&["-c", a.to_str().unwrap()]), "chr1\t80\t100\n");
    assert_eq!(run_op(&["-c", "-L", a.to_str().unwrap()]), "chr1\t0\t10\nchr1\t80\t100\n");
    // Positive threshold syntax (-e 1, -e 50%) as well as -e -50%
    assert_eq!(run_op(&["-e", "1", a.to_str().unwrap(), b.to_str().unwrap()]), "chr1\t10\t50\ta1\nchr1\t100\t200\ta3\n");
    assert_eq!(run_op(&["-e", "50%", a.to_str().unwrap(), b.to_str().unwrap()]), "chr1\t100\t200\ta3\n");
    assert_eq!(run_op(&["-e", "-50%", a.to_str().unwrap(), b.to_str().unwrap()]), "chr1\t100\t200\ta3\n");
    assert_eq!(run_op(&["-n", "-50%", a.to_str().unwrap(), b.to_str().unwrap()]), "chr1\t10\t50\ta1\nchr1\t50\t80\ta2\n");
    // --chop with and without --stagger
    let c = write_file(&dir, "c.bed", "chr1\t0\t25\n");
    assert_eq!(run_op(&["--chop", "10", c.to_str().unwrap()]), "chr1\t0\t10\nchr1\t10\t20\nchr1\t20\t25\n");
    assert_eq!(
        run_op(&["--chop", "10", "--stagger", "5", c.to_str().unwrap()]),
        "chr1\t0\t10\nchr1\t5\t15\nchr1\t10\t20\nchr1\t15\t25\n"
    );

    // --ec rejects unsorted input
    let bad = write_file(&dir, "unsorted.bed", "chr2\t0\t10\nchr1\t0\t10\n");
    let ec_fail = Command::new(bin())
        .args(["bedops", "--ec", "-m", bad.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!ec_fail.status.success());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn bedmap_and_closest_and_bedextract_extensions() {
    let dir = temp_dir("ext");
    let r = write_file(&dir, "r.bed", "chr1\t10\t30\tr1\t1.0\nchr2\t50\t80\tr2\t2.0\n");
    let m = write_file(&dir, "m.bed", "chr1\t15\t25\tm1\t10.0\nchr2\t100\t120\tm2\t20.0\n");

    let bm = Command::new(bin())
        .args([
            "bedmap",
            "--sweep-all",
            "--echo-ref-name",
            "--echo-ref-size",
            "--count",
            "--mean",
            r.to_str().unwrap(),
            m.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(bm.status.success());
    assert_eq!(
        String::from_utf8(bm.stdout).unwrap(),
        "r1|20|1|10.000000\nr2|30|0|NAN\n"
    );

    // closest-features --no-query --dist
    let cf = Command::new(bin())
        .args([
            "closest-features",
            "--closest",
            "--dist",
            "--no-query",
            r.to_str().unwrap(),
            m.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(cf.status.success());
    assert_eq!(
        String::from_utf8(cf.stdout).unwrap(),
        "chr1\t10\t30\tr1\t1.0|0\nchr2\t50\t80\tr2\t2.0|21\n"
    );

    // bedextract --list-chr and chrom extraction
    let lc = Command::new(bin())
        .args(["bedextract", "--list-chr", r.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(lc.status.success());
    assert_eq!(String::from_utf8(lc.stdout).unwrap(), "chr1\nchr2\n");

    let ex = Command::new(bin())
        .args(["bedextract", "chr2", r.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(ex.status.success());
    assert_eq!(String::from_utf8(ex.stdout).unwrap(), "chr2\t50\t80\tr2\t2.0\n");

    // Stdin pipe smoke
    let mut child = Command::new(bin())
        .args(["bedops", "-m", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    use std::io::Write;
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(b"chr1\t10\t20\nchr1\t15\t30\n")
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "chr1\t10\t30\n");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_shortest_tmean_ceil_and_sci_echo_regressions() {
    let dir = temp_dir("bt_bugs_11");

    // Bug #11A: closest-features --shortest emits single closest element (like --closest)
    let q1 = dir.join("q1.bed");
    let t1 = dir.join("t1.bed");
    fs::write(&q1, "chr1\t1000\t1100\tq1\n").unwrap();
    fs::write(&t1, "chr1\t700\t900\tleft\nchr1\t1100\t1200\tright\n").unwrap();
    let cf = Command::new(bin())
        .args([
            "closest-features",
            "--shortest",
            "--dist",
            q1.to_str().unwrap(),
            t1.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(cf.status.success());
    assert_eq!(
        String::from_utf8(cf.stdout).unwrap(),
        "chr1\t1000\t1100\tq1|chr1\t1100\t1200\tright|1\n"
    );

    // Bug #11B: bedmap --tmean trims floor(p*n + 0.5) from each tail (n=1,2,4,5 exact vs stock 2.4.1)
    let q2 = dir.join("q2.bed");
    let t2 = dir.join("t2.bed");
    let t2_n1 = dir.join("t2_n1.bed");
    let t2_n2 = dir.join("t2_n2.bed");
    fs::write(&q2, "chr1\t10\t20\tq\n").unwrap();
    fs::write(&t2_n1, "chr1\t10\t20\ta\t10.0\n").unwrap();
    fs::write(&t2_n2, "chr1\t10\t20\ta\t10.0\nchr1\t10\t20\tb\t20.0\n").unwrap();
    fs::write(
        &t2,
        "chr1\t10\t20\ta\t-7.5\nchr1\t10\t20\tb\t5.0\nchr1\t10\t20\tc\t10.5\nchr1\t10\t20\td\t10.5\nchr1\t10\t20\te\t92.941\n",
    )
    .unwrap();
    for (tf, expect) in [(&t2_n1, "10.000000\n"), (&t2_n2, "15.000000\n"), (&t2, "8.666667\n")] {
        let tm = Command::new(bin())
            .args([
                "bedmap",
                "--tmean",
                "0.1",
                "0.1",
                q2.to_str().unwrap(),
                tf.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(tm.status.success());
        assert_eq!(String::from_utf8(tm.stdout).unwrap(), expect);
    }

    // Regression: bedmap --kth 0.0 returns minimum (matches stock BEDOPS 2.4.1) and --kth 1.0 returns maximum
    let kth0 = Command::new(bin())
        .args(["bedmap", "--kth", "0.0", q2.to_str().unwrap(), t2.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(kth0.status.success());
    assert_eq!(String::from_utf8(kth0.stdout).unwrap(), "-7.500000\n");

    let kth1 = Command::new(bin())
        .args(["bedmap", "--kth", "1.0", q2.to_str().unwrap(), t2.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(kth1.status.success());
    assert_eq!(String::from_utf8(kth1.stdout).unwrap(), "92.941000\n");

    // Bug #11C: bedmap --sci --echo keeps echoed ref col 5 fixed-point while stats use sci
    let q3 = dir.join("q3.bed");
    fs::write(&q3, "chr1\t10\t20\tid1\t10.5\t+\n").unwrap();
    let sc = Command::new(bin())
        .args(["bedmap", "--sci", "--echo", "--sum", q3.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(sc.status.success());
    assert_eq!(
        String::from_utf8(sc.stdout).unwrap(),
        "chr1\t10\t20\tid1\t10.500000\t+|1.050000e+01\n"
    );

    let _ = fs::remove_dir_all(&dir);
}
