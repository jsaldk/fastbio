use flate2::write::GzEncoder;
use flate2::Compression;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

static TEST_COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "barrnap_fast_test_{}_{}_{}",
            std::process::id(),
            n,
            tag
        ));
        fs::create_dir_all(&p).expect("create temp dir");
        Self { path: p }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_barrnap-fast"))
}

/// Build a valid synthetic HMMER3/f DNA profile HMM for 5S_rRNA (M = 119) matching `consensus`.
fn write_synthetic_hmm(dir: &std::path::Path, consensus: &[u8]) {
    assert_eq!(consensus.len(), 119);
    let mut s = String::new();
    s.push_str("HMMER3/f [3.1b1 | May 2013]\n");
    s.push_str("NAME  5S_rRNA\n");
    s.push_str("LENG  119\n");
    s.push_str("MAXL  250\n");
    s.push_str("ALPH  DNA\n");
    s.push_str("RF    no\n");
    s.push_str("MM    no\n");
    s.push_str("CONS  yes\n");
    s.push_str("CS    no\n");
    s.push_str("MAP   yes\n");
    s.push_str("STATS LOCAL MSV      -6.0000  0.69315\n");
    s.push_str("STATS LOCAL VITERBI  -7.5000  0.69315\n");
    s.push_str("STATS LOCAL FORWARD  -3.0000  0.69315\n");
    s.push_str("HMM          A        C        G        T\n");
    s.push_str("            m->m     m->i     m->d     i->m     i->i     d->m     d->d\n");
    s.push_str("  COMPO   1.38629  1.38629  1.38629  1.38629\n");
    s.push_str("          1.38629  1.38629  1.38629  1.38629\n");
    s.push_str("          0.02020  4.60517  4.60517  0.69315  0.69315  0.00000        *\n");

    for (idx, &base) in consensus.iter().enumerate() {
        let k = idx + 1;
        let b_idx = match base {
            b'A' | b'a' => 0,
            b'C' | b'c' => 1,
            b'G' | b'g' => 2,
            _ => 3,
        };
        let mut p = [3.50656_f64; 4]; // p = 0.03
        p[b_idx] = 0.09431;            // p = 0.91
        s.push_str(&format!(
            "  {:5}  {:7.5}  {:7.5}  {:7.5}  {:7.5}  {}  {}  -  -\n",
            k, p[0], p[1], p[2], p[3], k, (base as char).to_ascii_lowercase()
        ));
        s.push_str("          1.38629  1.38629  1.38629  1.38629\n");
        if k < consensus.len() {
            s.push_str("          0.02020  4.60517  4.60517  0.69315  0.69315  0.69315  0.69315\n");
        } else {
            s.push_str("          0.01005  4.60517        *  0.69315  0.69315  0.00000        *\n");
        }
    }
    s.push_str("//\n");
    fs::write(dir.join("bac.hmm"), s).expect("write bac.hmm");
}

fn revcomp(seq: &[u8]) -> Vec<u8> {
    seq.iter()
        .rev()
        .map(|&b| match b {
            b'A' => b'T',
            b'T' => b'A',
            b'C' => b'G',
            b'G' => b'C',
            b'a' => b't',
            b't' => b'a',
            b'c' => b'g',
            b'g' => b'c',
            x => x,
        })
        .collect()
}

fn pseudo_dna(seed: u64, len: usize) -> Vec<u8> {
    const BASES: [u8; 4] = [b'A', b'C', b'G', b'T'];
    let mut x = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        out.push(BASES[((x >> 33) & 3) as usize]);
    }
    out
}

#[test]
fn cli_version_citation_help() {
    let out = Command::new(bin_path()).arg("--version").output().unwrap();
    assert!(out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("barrnap 0.9"), "stderr={}", stderr);

    let out = Command::new(bin_path()).arg("--citation").output().unwrap();
    assert!(out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("Seemann T"), "stderr={}", stderr);

    let out = Command::new(bin_path()).arg("--help").output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("--kingdom"), "stdout={}", stdout);
}

#[test]
fn synthetic_e2e_parity_outseq_incseq_stdin_gz_and_determinism() {
    let td = TempDir::new("e2e");
    let consensus = pseudo_dna(0xDEADBEEF_12345678, 119);
    write_synthetic_hmm(&td.path, &consensus);

    // Build a synthetic contig containing:
    //  1) Full-length '+' strand 5S_rRNA (mixed case to test --outseq case preservation)
    //  2) Full-length '-' strand 5S_rRNA
    //  3) Partial 5S_rRNA (65 bp = 54%, should be tagged "(partial)" under default --lencutoff 0.8)
    let mut fwd_gene = consensus.clone();
    fwd_gene[0] = fwd_gene[0].to_ascii_lowercase();
    fwd_gene[1] = fwd_gene[1].to_ascii_lowercase();
    let rev_gene = revcomp(&consensus);
    let partial_gene = consensus[..65].to_vec();

    let mut contig = Vec::new();
    contig.extend_from_slice(&pseudo_dna(1, 500));
    let fwd_start = contig.len();
    contig.extend_from_slice(&fwd_gene);
    contig.extend_from_slice(&pseudo_dna(2, 800));
    let rev_start = contig.len();
    contig.extend_from_slice(&rev_gene);
    contig.extend_from_slice(&pseudo_dna(3, 800));
    contig.extend_from_slice(&partial_gene);
    contig.extend_from_slice(&pseudo_dna(4, 500));

    let fa_path = td.path.join("genome.fna");
    {
        let mut f = fs::File::create(&fa_path).unwrap();
        writeln!(f, ">chr1 synthetic test").unwrap();
        for chunk in contig.chunks(60) {
            f.write_all(chunk).unwrap();
            writeln!(f).unwrap();
        }
    }

    let gz_path = td.path.join("genome.fna.gz");
    {
        let raw = fs::read(&fa_path).unwrap();
        let mut enc = GzEncoder::new(fs::File::create(&gz_path).unwrap(), Compression::default());
        enc.write_all(&raw).unwrap();
        enc.finish().unwrap();
    }

    let outseq_1 = td.path.join("out_1t.fa");
    let outseq_4 = td.path.join("out_4t.fa");

    let run_1 = Command::new(bin_path())
        .args([
            "--db",
            td.path.to_str().unwrap(),
            "--kingdom",
            "bac",
            "--threads",
            "1",
            "--quiet",
            "--outseq",
            outseq_1.to_str().unwrap(),
            fa_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(run_1.status.success(), "stderr={}", String::from_utf8_lossy(&run_1.stderr));
    let gff_1 = String::from_utf8(run_1.stdout).unwrap();
    let feat_lines: Vec<&str> = gff_1.lines().filter(|l| !l.starts_with('#')).collect();
    assert_eq!(feat_lines.len(), 3, "Expected 3 hits, got:\n{}", gff_1);
    assert!(feat_lines[0].contains("\t+\t.\tName=5S_rRNA;product=5S ribosomal RNA"));
    assert!(feat_lines[1].contains("\t-\t.\tName=5S_rRNA;product=5S ribosomal RNA"));
    assert!(feat_lines[2].contains("(partial);note=aligned only"));

    // Verify exact coordinates of the full-length '+' and '-' hits
    let cols0: Vec<&str> = feat_lines[0].split('\t').collect();
    assert_eq!(cols0[3].parse::<usize>().unwrap(), fwd_start + 1);
    assert_eq!(cols0[4].parse::<usize>().unwrap(), fwd_start + 119);
    let cols1: Vec<&str> = feat_lines[1].split('\t').collect();
    assert_eq!(cols1[3].parse::<usize>().unwrap(), rev_start + 1);
    assert_eq!(cols1[4].parse::<usize>().unwrap(), rev_start + 119);

    // Verify --outseq sequences preserve case and reverse-complement '-' hits back to consensus
    let outseq_txt = fs::read_to_string(&outseq_1).unwrap();
    assert!(outseq_txt.contains(&String::from_utf8(fwd_gene.clone()).unwrap()));
    assert!(outseq_txt.contains(&String::from_utf8(consensus.clone()).unwrap()));

    // Verify --threads 4 produces 100% byte-identical GFF3 and --outseq
    let run_4 = Command::new(bin_path())
        .args([
            "--db",
            td.path.to_str().unwrap(),
            "--kingdom",
            "bac",
            "--threads",
            "4",
            "--quiet",
            "--outseq",
            outseq_4.to_str().unwrap(),
            fa_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(run_4.status.success());
    assert_eq!(String::from_utf8(run_4.stdout).unwrap(), gff_1);
    assert_eq!(fs::read(&outseq_1).unwrap(), fs::read(&outseq_4).unwrap());

    // Verify .gz input produces byte-identical GFF3
    let run_gz = Command::new(bin_path())
        .args([
            "--db",
            td.path.to_str().unwrap(),
            "--kingdom",
            "bac",
            "--threads",
            "2",
            "--quiet",
            gz_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(run_gz.status.success());
    assert_eq!(String::from_utf8(run_gz.stdout).unwrap(), gff_1);

    // Verify stdin ('-') produces byte-identical GFF3
    let mut child = Command::new(bin_path())
        .args([
            "--db",
            td.path.to_str().unwrap(),
            "--kingdom",
            "bac",
            "--threads",
            "2",
            "--quiet",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.as_mut().unwrap().write_all(&fs::read(&fa_path).unwrap()).unwrap();
    let run_stdin = child.wait_with_output().unwrap();
    assert!(run_stdin.status.success());
    assert_eq!(String::from_utf8(run_stdin.stdout).unwrap(), gff_1);

    // Verify --incseq appends ##FASTA and input sequence
    let run_inc = Command::new(bin_path())
        .args([
            "--db",
            td.path.to_str().unwrap(),
            "--kingdom",
            "bac",
            "--threads",
            "2",
            "--quiet",
            "--incseq",
            fa_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(run_inc.status.success());
    let inc_out = String::from_utf8(run_inc.stdout).unwrap();
    assert!(inc_out.contains("##FASTA\n>chr1 synthetic test\n"));
}

#[test]
fn deadlock_free_multithreaded_error_handling() {
    let td = TempDir::new("errors");
    let consensus = pseudo_dna(42, 119);
    write_synthetic_hmm(&td.path, &consensus);

    let empty = td.path.join("empty.fna");
    fs::write(&empty, b"").unwrap();

    let no_hdr = td.path.join("malformed.fna");
    fs::write(&no_hdr, b"ACGTACGTACGT\n").unwrap();

    let zero_seq = td.path.join("zero.fna");
    fs::write(&zero_seq, b">seq1\n").unwrap();

    let protein = td.path.join("protein.faa");
    fs::write(&protein, b">prot1\nMKTLLVLLVPLLLAAQAPQEFQWYKRPEDL\n").unwrap();

    let missing = td.path.join("does_not_exist.fna");

    for threads in ["2", "4"] {
        for bad in [&empty, &no_hdr, &zero_seq, &protein, &missing] {
            let out = Command::new(bin_path())
                .args([
                    "--db",
                    td.path.to_str().unwrap(),
                    "--kingdom",
                    "bac",
                    "--threads",
                    threads,
                    "--quiet",
                    bad.to_str().unwrap(),
                ])
                .output()
                .unwrap();
            assert!(
                !out.status.success(),
                "Expected rc != 0 for {} at --threads {}",
                bad.display(),
                threads
            );
        }
    }
}
