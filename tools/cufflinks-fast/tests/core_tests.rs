use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_cufflinks-fast"))
}

fn temp_dir(name: &str) -> PathBuf {
    let base = std::env::var("TMPDIR").unwrap_or_else(|_| "/var/tmp".to_string());
    let dir = PathBuf::from(base).join(format!("cufflinks_fast_test_{}_{}", name, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn cli_help_and_version_work() {
    let out = Command::new(bin_path()).arg("--version").output().unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("cufflinks v2.2.1"));

    let out_h = Command::new(bin_path()).arg("-h").output().unwrap();
    assert!(out_h.status.success());
}

#[test]
fn cli_fails_closed_on_bad_inputs() {
    let st_missing = Command::new(bin_path())
        .arg("/var/tmp/does_not_exist_cufflinks_test.sam")
        .status()
        .unwrap();
    assert!(!st_missing.success());

    let st_flag = Command::new(bin_path())
        .arg("--bogus-flag-xyz")
        .status()
        .unwrap();
    assert!(!st_flag.success());

    let st_dev = Command::new(bin_path())
        .args(["--device", "tpu", "foo.sam"])
        .status()
        .unwrap();
    assert!(!st_dev.success());
}

#[test]
fn denovo_and_ref_quant_spliced_sam_parity() {
    let d = temp_dir("spliced");
    let sam = d.join("reads.sam");
    let gtf = d.join("ref.gtf");

    // 2-isoform gene:
    //   TX1: exons [101..300], [501..700], [901..1100]  (introns 300-500, 700-900)
    //   TX2: exons [101..300], [901..1100]              (exon-skip intron 300-900)
    let gtf_text = "\
chr1\ttest\texon\t101\t300\t.\t+\t.\tgene_id \"G1\"; transcript_id \"TX1\";
chr1\ttest\texon\t501\t700\t.\t+\t.\tgene_id \"G1\"; transcript_id \"TX1\";
chr1\ttest\texon\t901\t1100\t.\t+\t.\tgene_id \"G1\"; transcript_id \"TX1\";
chr1\ttest\texon\t101\t300\t.\t+\t.\tgene_id \"G1\"; transcript_id \"TX2\";
chr1\ttest\texon\t901\t1100\t.\t+\t.\tgene_id \"G1\"; transcript_id \"TX2\";
";
    fs::write(&gtf, gtf_text).unwrap();

    let mut sam_text = String::from("@HD\tVN:1.6\tSO:coordinate\n@SQ\tSN:chr1\tLN:5000\n");
    let seq50 = "A".repeat(50);
    let q50 = "I".repeat(50);
    // 60 reads spanning TX1 introns (200bp exon -> 200N -> 200bp -> 200N -> 200bp)
    for i in 0..60 {
        sam_text.push_str(&format!(
            "r1a_{i}\t0\tchr1\t276\t255\t25M200N25M\t*\t0\t0\t{seq50}\t{q50}\tXS:A:+\tNH:i:1\n"
        ));
        sam_text.push_str(&format!(
            "r1b_{i}\t0\tchr1\t676\t255\t25M200N25M\t*\t0\t0\t{seq50}\t{q50}\tXS:A:+\tNH:i:1\n"
        ));
    }
    // 20 reads spanning TX2 skip intron (600N)
    for i in 0..20 {
        sam_text.push_str(&format!(
            "r2_{i}\t0\tchr1\t276\t255\t25M600N25M\t*\t0\t0\t{seq50}\t{q50}\tXS:A:+\tNH:i:1\n"
        ));
    }
    // 20 shared unspliced reads in exon 1 overlapping r1a/r2 start
    for i in 0..20 {
        sam_text.push_str(&format!(
            "rs_{i}\t0\tchr1\t241\t255\t50M\t*\t0\t0\t{seq50}\t{q50}\tXS:A:+\tNH:i:1\n"
        ));
    }
    fs::write(&sam, sam_text).unwrap();

    // Run -G ref quant with scalar vs avx2
    let out_s = d.join("out_scalar");
    let out_a2 = d.join("out_avx2");
    let st_s = Command::new(bin_path())
        .args(["-q", "--simd", "scalar", "-G", gtf.to_str().unwrap(), "-o", out_s.to_str().unwrap(), sam.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(st_s.success());
    let st_a2 = Command::new(bin_path())
        .args(["-q", "--simd", "avx2", "-G", gtf.to_str().unwrap(), "-o", out_a2.to_str().unwrap(), sam.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(st_a2.success());

    let iso_s = fs::read_to_string(out_s.join("isoforms.fpkm_tracking")).unwrap();
    let iso_a2 = fs::read_to_string(out_a2.join("isoforms.fpkm_tracking")).unwrap();
    assert_eq!(iso_s, iso_a2, "scalar and avx2 outputs must be bit-identical");
    assert!(iso_s.contains("TX1") && iso_s.contains("TX2"));

    // Run de novo assembly
    let out_dn = d.join("out_denovo");
    let st_dn = Command::new(bin_path())
        .args(["-q", "-o", out_dn.to_str().unwrap(), sam.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(st_dn.success());
    let gtf_dn = fs::read_to_string(out_dn.join("transcripts.gtf")).unwrap();
    assert!(gtf_dn.contains("CUFF.1.1"));
    assert!(gtf_dn.contains("CUFF.1.2"));

    let _ = fs::remove_dir_all(&d);
}
