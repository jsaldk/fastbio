//! End-to-end: synthetic genome -> `index` -> `mem` (single- and paired-end).
//! Checks that reads land where they were drawn from, that output does not
//! depend on the thread count, and that the CPU fallback works with every GPU
//! hidden, even when many threads share one core.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const BIN: &str = env!("CARGO_BIN_EXE_bwamem-fast");

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn revcomp(s: &[u8]) -> Vec<u8> {
    s.iter()
        .rev()
        .map(|&c| match c {
            b'A' => b'T',
            b'C' => b'G',
            b'G' => b'C',
            _ => b'A',
        })
        .collect()
}

struct Fixture {
    dir: PathBuf,
    r1: PathBuf,
    r2: PathBuf,
    /// (chromosome, 1-based leftmost position) of read 1 and read 2 of each pair
    truth: Vec<((String, u64), (String, u64))>,
}

fn fixture(name: &str) -> Fixture {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let mut rng = Lcg(0x5eed_u64 ^ name.len() as u64);
    let acgt = b"ACGT";
    let chroms: Vec<(String, Vec<u8>)> = [("chrA", 150_000usize), ("chrB", 90_000)]
        .iter()
        .map(|&(n, len)| (n.to_string(), (0..len).map(|_| acgt[rng.below(4) as usize]).collect()))
        .collect();
    let mut fa = fs::File::create(dir.join("ref.fa")).unwrap();
    for (n, s) in &chroms {
        writeln!(fa, ">{} synthetic", n).unwrap();
        for line in s.chunks(60) {
            fa.write_all(line).unwrap();
            fa.write_all(b"\n").unwrap();
        }
    }
    let (rl, n_pairs) = (100usize, 1500usize);
    let mut q1 = String::new();
    let mut q2 = String::new();
    let mut truth = Vec::new();
    for i in 0..n_pairs {
        let (cn, cs) = &chroms[rng.below(chroms.len() as u64) as usize];
        let ins = 300 + rng.below(80) as usize;
        let start = rng.below((cs.len() - ins) as u64) as usize;
        let frag = &cs[start..start + ins];
        let mut a = frag[..rl].to_vec();
        let mut b = revcomp(&frag[ins - rl..]);
        for r in [&mut a, &mut b] {
            for _ in 0..2 {
                let p = rng.below(rl as u64) as usize;
                r[p] = acgt[(acgt.iter().position(|&c| c == r[p]).unwrap() + 1 + rng.below(3) as usize) % 4];
            }
        }
        let qual = "I".repeat(rl);
        q1.push_str(&format!("@p{}/1\n{}\n+\n{}\n", i, String::from_utf8_lossy(&a), qual));
        q2.push_str(&format!("@p{}/2\n{}\n+\n{}\n", i, String::from_utf8_lossy(&b), qual));
        truth.push(((cn.clone(), start as u64 + 1), (cn.clone(), (start + ins - rl) as u64 + 1)));
    }
    let r1 = dir.join("r1.fq");
    let r2 = dir.join("r2.fq");
    fs::write(&r1, q1).unwrap();
    fs::write(&r2, q2).unwrap();
    let st = Command::new(BIN).arg("index").arg(dir.join("ref.fa")).stderr(Stdio::null()).status().unwrap();
    assert!(st.success(), "index failed");
    for ext in ["amb", "ann", "bwt", "pac", "sa"] {
        assert!(dir.join(format!("ref.fa.{}", ext)).exists(), "missing .{}", ext);
    }
    Fixture { dir, r1, r2, truth }
}

fn mem(f: &Fixture, extra: &[&str], paired: bool, envs: &[(&str, &str)]) -> String {
    let mut c = Command::new(BIN);
    c.arg("mem").args(extra).arg(f.dir.join("ref.fa")).arg(&f.r1);
    if paired {
        c.arg(&f.r2);
    }
    for (k, v) in envs {
        c.env(k, v);
    }
    let out = c.stderr(Stdio::null()).output().unwrap();
    assert!(out.status.success(), "mem failed");
    String::from_utf8(out.stdout).unwrap()
}

fn records(sam: &str) -> Vec<Vec<&str>> {
    sam.lines().filter(|l| !l.starts_with('@')).map(|l| l.split('\t').collect()).collect()
}

/// Fraction of primary records placed at their true position.
fn accuracy(f: &Fixture, sam: &str) -> f64 {
    let (mut ok, mut n) = (0usize, 0usize);
    for r in records(sam) {
        let flag: u32 = r[1].parse().unwrap();
        if flag & 0x900 != 0 {
            continue;
        }
        let i: usize = r[0][1..].parse().unwrap();
        let t = if flag & 0x80 != 0 { &f.truth[i].1 } else { &f.truth[i].0 };
        n += 1;
        if r[2] == t.0 && r[3].parse::<u64>().unwrap() == t.1 && r[5] == "100M" {
            ok += 1;
        }
    }
    ok as f64 / n as f64
}

#[test]
fn single_and_paired_end_map_to_truth() {
    let f = fixture("e2e_truth");
    let cpu = [("CUDA_VISIBLE_DEVICES", "")];
    let se = mem(&f, &["-t", "2", "--device", "cpu"], false, &cpu);
    assert!(se.starts_with("@SQ\tSN:chrA\tLN:150000\n@SQ\tSN:chrB\tLN:90000\n"));
    assert_eq!(records(&se).len(), f.truth.len());
    assert!(accuracy(&f, &se) > 0.99, "SE accuracy {}", accuracy(&f, &se));
    let pe = mem(&f, &["-t", "2", "--device", "cpu"], true, &cpu);
    assert_eq!(records(&pe).len(), 2 * f.truth.len());
    assert!(accuracy(&f, &pe) > 0.99, "PE accuracy {}", accuracy(&f, &pe));
    let proper = records(&pe).iter().filter(|r| r[1].parse::<u32>().unwrap() & 0x2 != 0).count();
    assert!(proper as f64 > 0.99 * (2 * f.truth.len()) as f64, "proper pairs {}", proper);
    for r in records(&pe) {
        assert!(r.iter().any(|t| t.starts_with("NM:i:")) || r[1].parse::<u32>().unwrap() & 0x4 != 0);
        assert!(r.iter().any(|t| t.starts_with("AS:i:")) || r[1].parse::<u32>().unwrap() & 0x4 != 0);
    }
}

#[test]
fn output_independent_of_threads_and_device_auto_falls_back() {
    let f = fixture("e2e_threads");
    let cpu = [("CUDA_VISIBLE_DEVICES", "")];
    let body = |s: String| s.lines().filter(|l| !l.starts_with("@PG")).collect::<Vec<_>>().join("\n");
    let t1 = body(mem(&f, &["-t", "1", "--device", "cpu"], true, &cpu));
    let t4 = body(mem(&f, &["-t", "4", "--device", "cpu"], true, &cpu));
    let auto = body(mem(&f, &["-t", "3"], true, &cpu));
    assert_eq!(t1, t4, "-t 1 and -t 4 differ");
    assert_eq!(t1, auto, "--device auto with no GPU differs from --device cpu");
}

#[test]
fn oversubscribed_single_core_completes() {
    if Command::new("taskset").arg("-V").stdout(Stdio::null()).stderr(Stdio::null()).status().is_err() {
        return;
    }
    let f = fixture("e2e_taskset");
    let t0 = Instant::now();
    let mut child = Command::new("taskset")
        .args(["-c", "0", BIN, "mem", "-t", "8"])
        .arg(f.dir.join("ref.fa"))
        .arg(&f.r1)
        .arg(&f.r2)
        .env("CUDA_VISIBLE_DEVICES", "")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    loop {
        if let Some(st) = child.try_wait().unwrap() {
            assert!(st.success());
            break;
        }
        if t0.elapsed() > Duration::from_secs(120) {
            let _ = child.kill();
            panic!("taskset -c 0 mem -t 8 did not finish in 120 s (livelock?)");
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}
