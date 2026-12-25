use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_samtools-fast"))
}

fn temp_dir(name: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("samtools_fast_test_{}_{}", name, std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

const SAMPLE_SAM: &str = "\
@HD\tVN:1.5\tSO:unsorted
@SQ\tSN:chr1\tLN:500
@SQ\tSN:chr2\tLN:300
@RG\tID:rg1\tSM:s1
read10\t99\tchr1\t10\t60\t5M1I4M\t=\t50\t50\tACGTACGTAC\tIIIIIIIIII\tNM:i:1\tMD:Z:9\tRG:Z:rg1
read2\t147\tchr1\t50\t60\t5M2D5M\t=\t10\t-50\tGCTAGCTAGC\tJJJJJJJJJJ\tNM:i:2\tRG:Z:rg1\tXf:f:1.5\tXA:A:Z\tXB:B:i,1,-2,3
read3\t83\tchr1\t100\t30\t2S8M\tchr2\t20\t0\tAACCTTGGAA\t!!IIIIIIII\tNM:i:0
read3\t163\tchr2\t20\t4\t10M\tchr1\t100\t0\tTTGGCCAATT\tIIIIIIIIII
read4\t73\tchr1\t120\t50\t10M\t*\t0\t0\tACGTACGTAC\tIIIIIIIIII
read4\t133\tchr1\t120\t0\t*\t=\t120\t0\tTTTTTTTTTT\tIIIIIIIIII
read5\t355\tchr1\t130\t20\t10M\t=\t150\t30\tCCCCCCCCCC\tIIIIIIIIII
read6\t2067\tchr1\t140\t25\t5H5M\t=\t160\t30\tGGGGG\tIIIII
read7\t1123\tchr1\t150\t40\t10M\t=\t170\t30\tATATATATAT\tIIIIIIIIII
read8\t512\tchr1\t160\t40\t10M\t*\t0\t0\tCGCGCGCGCG\tIIIIIIIIII
read9\t4\t*\t0\t0\t*\t*\t0\t0\tNNNNNNNNNN\t##########
read1\t0\tchr1\t5\t35\t10M\t*\t0\t0\tACGTNACGTN\t!#$%&()*+,
";

#[test]
fn test_version_and_info() {
    let out = Command::new(bin_path()).arg("--version").output().unwrap();
    assert!(out.status.success());
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.contains(concat!("samtools 1.7 (samtools-fast ", env!("CARGO_PKG_VERSION"), ")")));

    let info = Command::new(bin_path()).arg("--info").output().unwrap();
    assert!(info.status.success());
    let is = String::from_utf8_lossy(&info.stdout);
    assert!(is.contains("simd_backend:"));
    assert!(is.contains("device: cpu"));

    let scalar = Command::new(bin_path())
        .args(["--simd", "scalar", "--device", "cpu", "--info"])
        .output()
        .unwrap();
    assert!(scalar.status.success());
    assert!(String::from_utf8_lossy(&scalar.stdout).contains("simd_backend: scalar"));
}

#[test]
fn test_end_to_end_pipeline_and_determinism() {
    let d = temp_dir("e2e");
    let sam = d.join("in.sam");
    let bam = d.join("in.bam");
    let sbam = d.join("sorted.bam");
    let sbam4 = d.join("sorted4.bam");
    let nbam = d.join("nsorted.bam");
    let mbam = d.join("merged.bam");
    fs::write(&sam, SAMPLE_SAM).unwrap();

    // SAM -> BAM
    let st = Command::new(bin_path())
        .args(["view", "-b", "-@", "2", "-o"])
        .arg(&bam)
        .arg(&sam)
        .status()
        .unwrap();
    assert!(st.success());

    // quickcheck passes
    let st = Command::new(bin_path())
        .args(["quickcheck"])
        .arg(&bam)
        .status()
        .unwrap();
    assert!(st.success());

    // sort coord 1t == 4t
    assert!(Command::new(bin_path())
        .args(["sort", "-o"])
        .arg(&sbam)
        .arg(&bam)
        .status()
        .unwrap()
        .success());
    assert!(Command::new(bin_path())
        .args(["sort", "-@", "3", "-o"])
        .arg(&sbam4)
        .arg(&bam)
        .status()
        .unwrap()
        .success());
    let v1 = Command::new(bin_path()).args(["view", "-h"]).arg(&sbam).output().unwrap();
    let v4 = Command::new(bin_path()).args(["view", "-h"]).arg(&sbam4).output().unwrap();
    assert_eq!(v1.stdout, v4.stdout);

    // index + idxstats + region query
    assert!(Command::new(bin_path())
        .args(["index", "-@", "2"])
        .arg(&sbam)
        .status()
        .unwrap()
        .success());
    let idx = Command::new(bin_path()).args(["idxstats"]).arg(&sbam).output().unwrap();
    assert!(idx.status.success());
    let idx_s = String::from_utf8_lossy(&idx.stdout);
    assert!(idx_s.contains("chr1\t500\t9\t1\n"));
    assert!(idx_s.contains("chr2\t300\t1\t0\n"));
    assert!(idx_s.contains("*\t0\t0\t1\n"));

    let reg = Command::new(bin_path())
        .args(["view"])
        .arg(&sbam)
        .arg("chr1:50-125")
        .output()
        .unwrap();
    assert!(reg.status.success());
    let reg_lines: Vec<&str> = std::str::from_utf8(&reg.stdout).unwrap().lines().collect();
    assert_eq!(reg_lines.len(), 4);

    // flagstat 1t == 4t
    let fs1 = Command::new(bin_path()).args(["flagstat"]).arg(&sbam).output().unwrap();
    let fs4 = Command::new(bin_path()).args(["flagstat", "-@", "3"]).arg(&sbam).output().unwrap();
    assert_eq!(fs1.stdout, fs4.stdout);
    let fs_s = String::from_utf8_lossy(&fs1.stdout);
    assert!(fs_s.contains("11 + 1 in total"));
    assert!(fs_s.contains("9 + 1 mapped (81.82% : 100.00%)"));

    // sort -n + fastq -1/-2/-s/-0 + fasta
    assert!(Command::new(bin_path())
        .args(["sort", "-n", "-@", "2", "-o"])
        .arg(&nbam)
        .arg(&bam)
        .status()
        .unwrap()
        .success());
    let r1 = d.join("r1.fq");
    let r2 = d.join("r2.fq");
    let rs = d.join("s.fq");
    let r0 = d.join("0.fq");
    assert!(Command::new(bin_path())
        .args(["fastq", "-1"])
        .arg(&r1)
        .arg("-2")
        .arg(&r2)
        .arg("-s")
        .arg(&rs)
        .arg("-0")
        .arg(&r0)
        .arg(&nbam)
        .status()
        .unwrap()
        .success());
    assert!(fs::read_to_string(&r1).unwrap().contains("TTCCAAGGTT")); // revcomp of AACCTTGGAA

    // depth
    let dep = Command::new(bin_path()).args(["depth"]).arg(&sbam).output().unwrap();
    assert!(dep.status.success());
    let dep_s = String::from_utf8_lossy(&dep.stdout);
    assert!(dep_s.contains("chr1\t55\t0\n")); // deletion position emitted as 0

    // merge
    assert!(Command::new(bin_path())
        .args(["merge", "-f", "-@", "2"])
        .arg(&mbam)
        .arg(&sbam)
        .arg(&sbam)
        .status()
        .unwrap()
        .success());
    let mc = Command::new(bin_path()).args(["view", "-c"]).arg(&mbam).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&mc.stdout).trim(), "24");

    // faidx
    let fa = d.join("ref.fa");
    fs::write(&fa, ">seq1 desc\nACGTACGTAC\nGGTTAACCGG\nTTAA\n>seq2\nCCCCGGGG\n").unwrap();
    assert!(Command::new(bin_path()).args(["faidx"]).arg(&fa).status().unwrap().success());
    let ext = Command::new(bin_path())
        .args(["faidx"])
        .arg(&fa)
        .arg("seq1:5-22")
        .output()
        .unwrap();
    assert!(ext.status.success());
    assert_eq!(
        String::from_utf8_lossy(&ext.stdout),
        ">seq1:5-22\nACGTACGGTTAACCGGTT\n"
    );

    let _ = fs::remove_dir_all(&d);
}

#[test]
fn test_malformed_sam_rejects_cleanly_multithreaded() {
    let d = temp_dir("bad_sam");
    // Missing fields + SEQ/QUAL length mismatch
    let bad1 = d.join("bad_fields.sam");
    fs::write(&bad1, "@SQ\tSN:chr1\tLN:100\nr1\t0\tchr1\t10\n").unwrap();
    let bad2 = d.join("bad_qual_len.sam");
    fs::write(
        &bad2,
        "@SQ\tSN:chr1\tLN:100\nr1\t0\tchr1\t10\t60\t4M\t*\t0\t0\tACGT\tII\n",
    )
    .unwrap();
    let bad3 = d.join("bad_cigar.sam");
    fs::write(
        &bad3,
        "@SQ\tSN:chr1\tLN:100\nr1\t0\tchr1\t10\t60\t4Z\t*\t0\t0\tACGT\tIIII\n",
    )
    .unwrap();

    for threads in ["2", "4"] {
        for bad in [&bad1, &bad2, &bad3] {
            let out_bam = d.join("out.bam");
            let st = Command::new(bin_path())
                .args(["view", "-b", "-@", threads, "-o"])
                .arg(&out_bam)
                .arg(bad)
                .output()
                .unwrap();
            assert!(
                !st.status.success(),
                "expected failure on {:?} at -@ {}",
                bad,
                threads
            );
        }
    }
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn test_corrupt_bgzf_and_truncated_bam_no_deadlock_multithreaded() {
    let d = temp_dir("bad_bgzf");
    let sam = d.join("in.sam");
    let bam = d.join("valid.bam");
    fs::write(&sam, SAMPLE_SAM).unwrap();
    assert!(Command::new(bin_path())
        .args(["view", "-b", "-o"])
        .arg(&bam)
        .arg(&sam)
        .status()
        .unwrap()
        .success());

    let raw = fs::read(&bam).unwrap();

    // 1. Corrupt payload byte -> CRC32 / inflate error
    let mut corrupt = raw.clone();
    let mid = raw.len() / 2;
    corrupt[mid] ^= 0xFF;
    let corrupt_path = d.join("corrupt.bam");
    fs::write(&corrupt_path, &corrupt).unwrap();

    // 2. Truncated BAM (missing EOF block -> quickcheck fails; truncated mid-block -> flagstat fails)
    let trunc_path = d.join("trunc.bam");
    fs::write(&trunc_path, &raw[..raw.len() / 2]).unwrap();

    let noeof_path = d.join("noeof.bam");
    fs::write(&noeof_path, &raw[..raw.len() - 28]).unwrap();

    // quickcheck must fail on noeof.bam
    let qc = Command::new(bin_path())
        .args(["quickcheck"])
        .arg(&noeof_path)
        .output()
        .unwrap();
    assert!(!qc.status.success());

    // Multi-threaded flagstat, view, sort, index MUST fail cleanly (no hang/deadlock!) at -@ 2 and -@ 4
    for threads in ["2", "4"] {
        for bad in [&corrupt_path, &trunc_path] {
            for sub in ["flagstat", "view", "index"] {
                let st = Command::new(bin_path())
                    .args([sub, "-@", threads])
                    .arg(bad)
                    .output()
                    .unwrap();
                assert!(
                    !st.status.success(),
                    "expected {} -@ {} to fail on {:?}",
                    sub,
                    threads,
                    bad
                );
            }
        }
    }

    let _ = fs::remove_dir_all(&d);
}
