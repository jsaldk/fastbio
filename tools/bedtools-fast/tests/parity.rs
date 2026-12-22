use flate2::write::GzEncoder;
use flate2::Compression;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_bedtools-fast")
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let mut p = std::env::temp_dir();
        let pid = std::process::id();
        p.push(format!("bedtools_fast_test_{}_{}", tag, pid));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }

    fn write(&self, name: &str, content: &str) -> String {
        let p = self.0.join(name);
        fs::write(&p, content).unwrap();
        p.to_string_lossy().into_owned()
    }

    fn write_gz(&self, name: &str, content: &str) -> String {
        let p = self.0.join(name);
        let f = fs::File::create(&p).unwrap();
        let mut enc = GzEncoder::new(f, Compression::fast());
        enc.write_all(content.as_bytes()).unwrap();
        enc.finish().unwrap();
        p.to_string_lossy().into_owned()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run_ok(args: &[&str]) -> String {
    let out = Command::new(bin()).args(args).output().unwrap();
    assert!(
        out.status.success(),
        "command {:?} failed: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

fn run_stdin_ok(args: &[&str], input: &str) -> String {
    let mut child = Command::new(bin())
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "command {:?} failed: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

const SAMPLE_A: &str = "\
chr1\t10\t30\ta1\t100\t+\n\
chr1\t20\t40\ta2\t200\t-\n\
chr1\t50\t50\ta0\t50\t+\n\
chr1\t60\t80\ta3\t300\t+\n\
chr2\t10\t50\ta4\t400\t-\n";

const SAMPLE_B: &str = "\
chr1\t15\t25\tb1\t10\t+\n\
chr1\t25\t35\tb2\t20\t-\n\
chr1\t45\t55\tb3\t30\t+\n\
chr1\t70\t90\tb4\t40\t-\n\
chr2\t100\t120\tb5\t50\t+\n";

const SAMPLE_GENOME: &str = "chr1\t100\nchr2\t150\nchr3\t50\n";

#[test]
fn test_version_and_info() {
    let v = run_ok(&["--version"]);
    assert_eq!(v.trim(), "bedtools v2.31.1");
    let info = run_ok(&["--info"]);
    assert!(info.contains("simd_backend:"));
    assert!(info.contains("BEDTools v2.31.1 compatible"));
}

#[test]
fn test_intersect_modes_and_edge_cases() {
    let td = TempDir::new("intersect");
    let a = td.write("a.bed", SAMPLE_A);
    let b = td.write("b.bed", SAMPLE_B);
    let agz = td.write_gz("a.bed.gz", SAMPLE_A);

    // Default clipped output including 0-length interval [50, 50)
    let def = run_ok(&["intersect", "-a", &a, "-b", &b]);
    assert_eq!(
        def,
        "chr1\t15\t25\ta1\t100\t+\n\
         chr1\t25\t30\ta1\t100\t+\n\
         chr1\t20\t25\ta2\t200\t-\n\
         chr1\t25\t35\ta2\t200\t-\n\
         chr1\t50\t50\ta0\t50\t+\n\
         chr1\t70\t80\ta3\t300\t+\n"
    );

    // -sorted exact parity
    let sorted = run_ok(&["intersect", "-a", &a, "-b", &b, "-sorted"]);
    assert_eq!(def, sorted);

    // -wao with NULL B formatting for BED6 (., -1, -1, ., -1, .)
    let wao = run_ok(&["intersect", "-a", &a, "-b", &b, "-wao"]);
    assert!(wao.ends_with("chr2\t10\t50\ta4\t400\t-\t.\t-1\t-1\t.\t-1\t.\t0\n"));
    assert!(wao.contains("chr1\t50\t50\ta0\t50\t+\tchr1\t45\t55\tb3\t30\t+\t0\n"));

    // -c, -u, -v, -s, -S, -f, -r, gz, stdin
    let cnt = run_ok(&["intersect", "-a", &a, "-b", &b, "-c"]);
    let cnt_gz = run_ok(&["intersect", "-a", &agz, "-b", &b, "-c"]);
    let cnt_stdin = run_stdin_ok(&["intersect", "-a", "stdin", "-b", &b, "-c"], SAMPLE_A);
    assert_eq!(cnt, cnt_gz);
    assert_eq!(cnt, cnt_stdin);
    assert_eq!(
        cnt,
        "chr1\t10\t30\ta1\t100\t+\t2\n\
         chr1\t20\t40\ta2\t200\t-\t2\n\
         chr1\t50\t50\ta0\t50\t+\t1\n\
         chr1\t60\t80\ta3\t300\t+\t1\n\
         chr2\t10\t50\ta4\t400\t-\t0\n"
    );

    let inv = run_ok(&["intersect", "-a", &a, "-b", &b, "-v"]);
    assert_eq!(inv, "chr2\t10\t50\ta4\t400\t-\n");

    let same_s = run_ok(&["intersect", "-a", &a, "-b", &b, "-s", "-u"]);
    assert_eq!(
        same_s,
        "chr1\t10\t30\ta1\t100\t+\n\
         chr1\t20\t40\ta2\t200\t-\n\
         chr1\t50\t50\ta0\t50\t+\n"
    );

    let recip = run_ok(&["intersect", "-a", &a, "-b", &b, "-f", "0.5", "-r", "-wo"]);
    assert_eq!(
        recip,
        "chr1\t10\t30\ta1\t100\t+\tchr1\t15\t25\tb1\t10\t+\t10\n\
         chr1\t20\t40\ta2\t200\t-\tchr1\t25\t35\tb2\t20\t-\t10\n\
         chr1\t60\t80\ta3\t300\t+\tchr1\t70\t90\tb4\t40\t-\t10\n"
    );
}

#[test]
fn test_merge_sort_subtract_closest() {
    let td = TempDir::new("core");
    let a = td.write("a.bed", SAMPLE_A);
    let b = td.write("b.bed", SAMPLE_B);
    let g = td.write("g.genome", SAMPLE_GENOME);

    // merge with multi-op stats
    let mg = run_ok(&[
        "merge", "-i", &a, "-c", "5", "-o", "mean,median,sum,min,max,count,distinct,first,last",
    ]);
    assert_eq!(
        mg,
        "chr1\t10\t40\t150\t150\t300\t100\t200\t2\t100,200\t100\t200\n\
         chr1\t50\t50\t50\t50\t50\t50\t50\t1\t50\t50\t50\n\
         chr1\t60\t80\t300\t300\t300\t300\t300\t1\t300\t300\t300\n\
         chr2\t10\t50\t400\t400\t400\t400\t400\t1\t400\t400\t400\n"
    );

    // merge -s
    let mgs = run_ok(&["merge", "-i", &a, "-s"]);
    assert_eq!(
        mgs,
        "chr1\t10\t30\nchr1\t20\t40\nchr1\t50\t50\nchr1\t60\t80\nchr2\t10\t50\n"
    );

    // sort with -g and -header
    let uns = td.write(
        "uns.bed",
        "#hdr\nchr2\t50\t60\tx\t5\t+\nchr1\t20\t30\ty\t10\t+\nchr1\t10\t25\tz\t2\t-\n",
    );
    let srt = run_ok(&["sort", "-i", &uns, "-g", &g, "-header"]);
    assert_eq!(
        srt,
        "#hdr\nchr1\t10\t25\tz\t2\t-\nchr1\t20\t30\ty\t10\t+\nchr2\t50\t60\tx\t5\t+\n"
    );

    // subtract
    let sub = run_ok(&["subtract", "-a", &a, "-b", &b]);
    assert_eq!(
        sub,
        "chr1\t10\t15\ta1\t100\t+\n\
         chr1\t35\t40\ta2\t200\t-\n\
         chr1\t60\t70\ta3\t300\t+\n\
         chr2\t10\t50\ta4\t400\t-\n"
    );

    // closest -D a -io
    let cl = run_ok(&["closest", "-a", &a, "-b", &b, "-D", "a", "-io"]);
    assert_eq!(
        cl,
        "chr1\t10\t30\ta1\t100\t+\tchr1\t45\t55\tb3\t30\t+\t16\n\
         chr1\t20\t40\ta2\t200\t-\tchr1\t45\t55\tb3\t30\t+\t-6\n\
         chr1\t50\t50\ta0\t50\t+\tchr1\t25\t35\tb2\t20\t-\t-15\n\
         chr1\t60\t80\ta3\t300\t+\tchr1\t45\t55\tb3\t30\t+\t-6\n\
         chr2\t10\t50\ta4\t400\t-\tchr2\t100\t120\tb5\t50\t+\t-51\n"
    );
}

#[test]
fn test_coverage_genomecov_misc_getfasta_jaccard() {
    let td = TempDir::new("rest");
    let a = td.write("a.bed", SAMPLE_A);
    let b = td.write("b.bed", SAMPLE_B);
    let g = td.write("g.genome", SAMPLE_GENOME);

    let cov = run_ok(&["coverage", "-a", &a, "-b", &b]);
    assert_eq!(
        cov,
        "chr1\t10\t30\ta1\t100\t+\t2\t15\t20\t0.7500000\n\
         chr1\t20\t40\ta2\t200\t-\t2\t15\t20\t0.7500000\n\
         chr1\t50\t50\ta0\t50\t+\t1\t2\t2\t1.0000000\n\
         chr1\t60\t80\ta3\t300\t+\t1\t10\t20\t0.5000000\n\
         chr2\t10\t50\ta4\t400\t-\t0\t0\t40\t0.0000000\n"
    );

    let bg = run_ok(&["genomecov", "-i", &b, "-g", &g, "-bg"]);
    assert_eq!(
        bg,
        "chr1\t15\t35\t1\nchr1\t45\t55\t1\nchr1\t70\t90\t1\nchr2\t100\t120\t1\n"
    );

    let comp = run_ok(&["complement", "-i", &b, "-g", &g, "-L"]);
    assert_eq!(
        comp,
        "chr1\t0\t15\nchr1\t35\t45\nchr1\t55\t70\nchr1\t90\t100\nchr2\t0\t100\nchr2\t120\t150\n"
    );

    let slop = run_ok(&["slop", "-i", &a, "-g", &g, "-b", "15"]);
    assert!(slop.starts_with("chr1\t0\t45\ta1\t100\t+\n"));

    let flank = run_ok(&["flank", "-i", &a, "-g", &g, "-b", "15"]);
    assert!(flank.contains("chr1\t34\t49\ta0\t50\t+\nchr1\t51\t66\ta0\t50\t+\n"));

    let win = run_ok(&["window", "-a", &a, "-b", &b, "-w", "10", "-c"]);
    assert_eq!(
        win,
        "chr1\t10\t30\ta1\t100\t+\t2\n\
         chr1\t20\t40\ta2\t200\t-\t3\n\
         chr1\t50\t50\ta0\t50\t+\t1\n\
         chr1\t60\t80\ta3\t300\t+\t2\n\
         chr2\t10\t50\ta4\t400\t-\t0\n"
    );

    let jac = run_ok(&["jaccard", "-a", &a, "-b", &b]);
    assert_eq!(
        jac,
        "intersection\tunion\tjaccard\tn_intersections\n32\t130\t0.246154\t3\n"
    );

    let fa = td.write(
        "ref.fa",
        ">chr1 desc\nACGTACGTACGTACGTACGT\nTTGGCCAATTGGCCAATTGG\n>chr2\nGGGGCCCCAAAATTTT\n",
    );
    let q = td.write(
        "q.bed",
        "chr1\t0\t10\tf1\t0\t+\nchr1\t5\t25\tf2\t0\t-\nchr2\t2\t8\tf3\t0\t-\n",
    );
    let gf = run_ok(&["getfasta", "-fi", &fa, "-bed", &q, "-name", "-s", "-tab"]);
    assert_eq!(
        gf,
        "f1::chr1:0-10(+)\tACGTACGTAC\n\
         f2::chr1:5-25(-)\tGCCAAACGTACGTACGTACG\n\
         f3::chr2:2-8(-)\tGGGGCC\n"
    );

    // Determinism across thread counts
    let t1 = run_ok(&["--threads", "1", "intersect", "-a", &a, "-b", &b, "-wo"]);
    let t4 = run_ok(&["--threads", "4", "intersect", "-a", &a, "-b", &b, "-wo"]);
    assert_eq!(t1, t4);
}
