use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_picard-fast"))
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "picard_fast_test_{}_{}_{}",
            prefix,
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_fixture_sam(path: &Path) {
    let mut lines: Vec<String> = vec![
        "@HD\tVN:1.6\tSO:unsorted".to_string(),
        "@SQ\tSN:chr1\tLN:100000".to_string(),
        "@SQ\tSN:chr2\tLN:50000".to_string(),
        "@RG\tID:rg1\tLB:lib1\tPL:ILLUMINA\tPU:unit1\tSM:samp1".to_string(),
        "@RG\tID:rg2\tLB:lib2\tPL:ILLUMINA\tPU:unit2\tSM:samp1".to_string(),
    ];
    let seq50 = "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTAC";
    let seq50r = "TGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATG";
    let hi_q = "IIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII";
    let mid_q = "BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB";
    let lo_q = "55555555555555555555555555555555555555555555555555";

    // Pair 1 (winner), Pair 2 (optical dup), Pair 3 (PCR dup), Pair 4 (soft-clipped dup)
    lines.push(format!("INST:1:FC:1:1101:1000:2000\t99\tchr1\t1000\t60\t50M\t=\t1200\t250\t{}\t{}\tRG:Z:rg1", seq50, hi_q));
    lines.push(format!("INST:1:FC:1:1101:1000:2000\t147\tchr1\t1200\t60\t50M\t=\t1000\t-250\t{}\t{}\tRG:Z:rg1", seq50r, hi_q));

    lines.push(format!("INST:1:FC:1:1101:1010:2015\t99\tchr1\t1000\t60\t50M\t=\t1200\t250\t{}\t{}\tRG:Z:rg1", seq50, lo_q));
    lines.push(format!("INST:1:FC:1:1101:1010:2015\t147\tchr1\t1200\t60\t50M\t=\t1000\t-250\t{}\t{}\tRG:Z:rg1", seq50r, lo_q));

    lines.push(format!("INST:1:FC:1:1102:5000:6000\t99\tchr1\t1000\t60\t50M\t=\t1200\t250\t{}\t{}\tRG:Z:rg1", seq50, mid_q));
    lines.push(format!("INST:1:FC:1:1102:5000:6000\t147\tchr1\t1200\t60\t50M\t=\t1000\t-250\t{}\t{}\tRG:Z:rg1", seq50r, mid_q));

    lines.push(format!("INST:1:FC:1:1103:8000:9000\t99\tchr1\t1005\t60\t5S45M\t=\t1200\t245\t{}\t{}\tRG:Z:rg1", seq50, lo_q));
    lines.push(format!("INST:1:FC:1:1103:8000:9000\t147\tchr1\t1200\t60\t45M5S\t=\t1005\t-245\t{}\t{}\tRG:Z:rg1", seq50r, lo_q));

    // Unpaired fragment at same 5' as Pair 1 -> marked duplicate
    lines.push(format!("INST:1:FC:1:1104:1000:1000\t0\tchr1\t1000\t60\t50M\t*\t0\t0\t{}\t{}\tRG:Z:rg1", seq50, hi_q));

    // Pair on chr2 in lib2
    lines.push(format!("INST:1:FC:1:2101:1000:2000\t99\tchr2\t500\t60\t50M\t=\t750\t300\t{}\t{}\tRG:Z:rg2", seq50, hi_q));
    lines.push(format!("INST:1:FC:1:2101:1000:2000\t147\tchr2\t750\t60\t50M\t=\t500\t-300\t{}\t{}\tRG:Z:rg2", seq50r, hi_q));

    // Unmapped pair
    lines.push(format!("INST:1:FC:1:2102:1000:2000\t77\t*\t0\t0\t*\t*\t0\t0\t{}\t{}\tRG:Z:rg2", seq50, hi_q));
    lines.push(format!("INST:1:FC:1:2102:1000:2000\t141\t*\t0\t0\t*\t*\t0\t0\t{}\t{}\tRG:Z:rg2", seq50r, hi_q));

    fs::write(path, lines.join("\n") + "\n").unwrap();
}

#[test]
fn test_all_nine_subcommands_end_to_end() {
    let dir = TempDir::new("e2e");
    let sam = dir.path().join("in.sam");
    write_fixture_sam(&sam);

    let coord_bam = dir.path().join("coord.bam");
    let st = Command::new(bin())
        .args([
            "SortSam",
            &format!("I={}", sam.display()),
            &format!("O={}", coord_bam.display()),
            "SORT_ORDER=coordinate",
            "CREATE_INDEX=true",
            "THREADS=2",
        ])
        .status()
        .unwrap();
    assert!(st.success());
    assert!(dir.path().join("coord.bai").is_file());

    // BuildBamIndex explicit output
    let explicit_bai = dir.path().join("explicit.bai");
    let st = Command::new(bin())
        .args([
            "BuildBamIndex",
            "-I",
            &coord_bam.to_string_lossy(),
            "-O",
            &explicit_bai.to_string_lossy(),
            "--THREADS",
            "2",
        ])
        .status()
        .unwrap();
    assert!(st.success());
    assert_eq!(
        fs::read(dir.path().join("coord.bai")).unwrap(),
        fs::read(&explicit_bai).unwrap()
    );

    // MarkDuplicates with TAGGING_POLICY=All
    let md_bam = dir.path().join("md.bam");
    let md_metrics = dir.path().join("md.metrics.txt");
    let st = Command::new(bin())
        .args([
            "-Xmx2g",
            "-jar",
            "picard.jar",
            "MarkDuplicates",
            &format!("I={}", coord_bam.display()),
            &format!("O={}", md_bam.display()),
            &format!("M={}", md_metrics.display()),
            "TAGGING_POLICY=All",
            "THREADS=2",
        ])
        .status()
        .unwrap();
    assert!(st.success());
    let metrics_txt = fs::read_to_string(&md_metrics).unwrap();
    assert!(metrics_txt.contains("lib1\t1\t4\t0\t0\t1\t3\t1\t0.777778\t1"));
    assert!(metrics_txt.contains("lib2\t0\t1\t0\t2\t0\t0\t0\t0\t"));

    // AddOrReplaceReadGroups
    let rg_bam = dir.path().join("rg.bam");
    let st = Command::new(bin())
        .args([
            "AddOrReplaceReadGroups",
            &format!("I={}", md_bam.display()),
            &format!("O={}", rg_bam.display()),
            "RGID=42",
            "RGLB=L42",
            "RGPL=ILLUMINA",
            "RGPU=U42",
            "RGSM=S42",
            "THREADS=2",
        ])
        .status()
        .unwrap();
    assert!(st.success());

    // CollectInsertSizeMetrics
    let ins_txt = dir.path().join("ins.txt");
    let st = Command::new(bin())
        .args([
            "CollectInsertSizeMetrics",
            &format!("I={}", coord_bam.display()),
            &format!("O={}", ins_txt.display()),
            &format!("H={}", dir.path().join("ins.pdf").display()),
            "THREADS=2",
        ])
        .status()
        .unwrap();
    assert!(st.success());
    let ins_str = fs::read_to_string(&ins_txt).unwrap();
    assert!(ins_str.contains("MEDIAN_INSERT_SIZE"));
    assert!(ins_str.contains("FR"));
    assert!(ins_str.contains("## HISTOGRAM"));

    // CollectAlignmentSummaryMetrics
    let aln_txt = dir.path().join("aln.txt");
    let st = Command::new(bin())
        .args([
            "CollectAlignmentSummaryMetrics",
            &format!("I={}", coord_bam.display()),
            &format!("O={}", aln_txt.display()),
            "THREADS=2",
        ])
        .status()
        .unwrap();
    assert!(st.success());
    let aln_str = fs::read_to_string(&aln_txt).unwrap();
    assert!(aln_str.contains("FIRST_OF_PAIR"));
    assert!(aln_str.contains("SECOND_OF_PAIR"));
    assert!(aln_str.contains("PAIR"));
    assert!(aln_str.contains("UNPAIRED"));

    // FixMateInformation
    let fix_sam = dir.path().join("fix.sam");
    let st = Command::new(bin())
        .args([
            "FixMateInformation",
            &format!("I={}", coord_bam.display()),
            &format!("O={}", fix_sam.display()),
            "ADD_MATE_CIGAR=true",
            "SORT_ORDER=coordinate",
            "THREADS=2",
        ])
        .status()
        .unwrap();
    assert!(st.success());
    let fix_str = fs::read_to_string(&fix_sam).unwrap();
    assert!(fix_str.contains("MC:Z:50M"));
    assert!(fix_str.contains("MQ:i:60"));

    // MergeSamFiles
    let merged_bam = dir.path().join("merged.bam");
    let st = Command::new(bin())
        .args([
            "MergeSamFiles",
            &format!("I={}", coord_bam.display()),
            &format!("I={}", rg_bam.display()),
            &format!("O={}", merged_bam.display()),
            "SORT_ORDER=coordinate",
            "CREATE_INDEX=true",
            "THREADS=2",
        ])
        .status()
        .unwrap();
    assert!(st.success());
    assert!(dir.path().join("merged.bai").is_file());

    // SamToFastq (.fq and .fq.gz)
    let r1 = dir.path().join("r1.fq");
    let r2 = dir.path().join("r2.fq");
    let un = dir.path().join("un.fq");
    let st = Command::new(bin())
        .args([
            "SamToFastq",
            &format!("I={}", coord_bam.display()),
            &format!("F={}", r1.display()),
            &format!("F2={}", r2.display()),
            &format!("FU={}", un.display()),
            "THREADS=2",
        ])
        .status()
        .unwrap();
    assert!(st.success());
    let r1_s = fs::read_to_string(&r1).unwrap();
    let r2_s = fs::read_to_string(&r2).unwrap();
    let un_s = fs::read_to_string(&un).unwrap();
    assert_eq!(r1_s.lines().count(), 6 * 4);
    assert_eq!(r2_s.lines().count(), 6 * 4);
    assert_eq!(un_s.lines().count(), 4);
    // Reverse-complement check on mapped reverse R2
    assert!(r2_s.contains("CATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCA"));
}

#[test]
fn test_corrupt_truncated_bam_fail_fast_no_deadlock() {
    let dir = TempDir::new("corrupt");
    let sam = dir.path().join("in.sam");
    write_fixture_sam(&sam);
    let good_bam = dir.path().join("good.bam");
    let st = Command::new(bin())
        .args([
            "SortSam",
            &format!("I={}", sam.display()),
            &format!("O={}", good_bam.display()),
            "SORT_ORDER=coordinate",
            "THREADS=1",
        ])
        .status()
        .unwrap();
    assert!(st.success());

    let raw = fs::read(&good_bam).unwrap();
    let trunc = dir.path().join("trunc.bam");
    fs::write(&trunc, &raw[..raw.len() / 2]).unwrap();

    let garbage = dir.path().join("garbage.bam");
    fs::write(&garbage, b"\x1f\x8b\x08\x04\x00\x00\x00\x00\x00\xff\x06\x00BC\x02\x00\x20\x00CORRUPT_DATA_BYTES_HERE").unwrap();

    let bad_sam = dir.path().join("bad.sam");
    fs::write(&bad_sam, "@HD\tVN:1.6\n@SQ\tSN:chr1\tLN:1000\nread1\tNOT_A_FLAG\tchr1\t1\t60\t10M\t*\t0\t0\tACGTACGTAC\tIIIIIIIIII\n").unwrap();

    for threads in [2, 4] {
        for bad_path in [&trunc, &garbage, &bad_sam] {
            let t0 = Instant::now();
            let out = Command::new(bin())
                .args([
                    "MarkDuplicates",
                    &format!("I={}", bad_path.display()),
                    &format!("O={}", dir.path().join("out.bam").display()),
                    &format!("M={}", dir.path().join("m.txt").display()),
                    &format!("THREADS={}", threads),
                ])
                .output()
                .unwrap();
            let elapsed = t0.elapsed();
            assert!(
                !out.status.success(),
                "expected non-zero exit for {:?} at t={}",
                bad_path,
                threads
            );
            assert!(
                elapsed < Duration::from_secs(2),
                "took {:?} >= 2s for {:?} at t={}",
                elapsed,
                bad_path,
                threads
            );
        }
    }
}

#[test]
fn test_strict_determinism_t1_vs_t4() {
    let dir = TempDir::new("det");
    let sam = dir.path().join("in.sam");
    write_fixture_sam(&sam);

    let bam = dir.path().join("coord.bam");
    let st = Command::new(bin())
        .args([
            "SortSam",
            &format!("I={}", sam.display()),
            &format!("O={}", bam.display()),
            "SORT_ORDER=coordinate",
            "THREADS=1",
        ])
        .status()
        .unwrap();
    assert!(st.success());

    let out_bam = dir.path().join("md.bam");
    let out_m = dir.path().join("md.txt");

    let st1 = Command::new(bin())
        .args([
            "MarkDuplicates",
            &format!("I={}", bam.display()),
            &format!("O={}", out_bam.display()),
            &format!("M={}", out_m.display()),
            "TAGGING_POLICY=All",
            "THREADS=1",
        ])
        .status()
        .unwrap();
    assert!(st1.success());
    let b1 = fs::read(&out_bam).unwrap();
    let m1 = fs::read(&out_m).unwrap();

    let st4 = Command::new(bin())
        .args([
            "MarkDuplicates",
            &format!("I={}", bam.display()),
            &format!("O={}", out_bam.display()),
            &format!("M={}", out_m.display()),
            "TAGGING_POLICY=All",
            "THREADS=4",
        ])
        .status()
        .unwrap();
    assert!(st4.success());
    let b4 = fs::read(&out_bam).unwrap();
    let m4 = fs::read(&out_m).unwrap();

    assert_eq!(b1, b4, "BAM output differed between t=1 and t=4");
    assert_eq!(m1, m4, "Metrics output differed between t=1 and t=4");
}
