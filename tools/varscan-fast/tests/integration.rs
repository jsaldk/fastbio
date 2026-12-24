use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_varscan-fast"))
}

fn temp_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "varscan_fast_it_{}_{}_{}",
        tag,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&p).unwrap();
    p
}

fn sample_mpileup_1s() -> String {
    [
        "chr1\t100\tA\t20\t..........,,,,,,,,,,\tIIIIIIIIIIIIIIIIIIII",
        "chr1\t101\tA\t20\t.....,,,,,GGGGGggggg\tIIIIIIIIIIIIIIIIIIII",
        "chr1\t102\tA\t20\tGGGGGGGGGGgggggggggg\tIIIIIIIIIIIIIIIIIIII",
        "chr1\t103\tA\t45\t...............,,,,,,,,,,,,,,,GGGGGGGGGGGGGGG\tIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII",
        "chr1\t104\tA\t20\t.....,,,,,GGGGGggggg\tIIIIIIIIII55555!!!!!",
        "chr1\t105\tA\t20\t^].^].^].....$,,,,,^]G$GGGGggggg$\tIIIIIIIIIIIIIIIIIIII",
        "chr1\t106\tA\t20\t.....,,,,,..+2AT.+2AT.+2AT,+2at,+2at,+2at.+2AT,+2at..\tIIIIIIIIIIIIIIIIIIII",
        "chr1\t107\tA\t20\t.....,,,,,..-3CCG.-3CCG.-3CCG,-3ccg,-3ccg,-3ccg.-3CCG,-3ccg..\tIIIIIIIIIIIIIIIIIIII",
        "chr1\t108\tA\t20\t.....,,,,,**********\tIIIIIIIIIIIIIIIIIIII",
        "chr1\t109\tA\t20\t..,,,CCCCCcccccGGggg\tIIIIIIIIIIIIIIIIIIII",
        "chr1\t110\tA\t6\t..GGgg\tIIIIII",
        "chr1\t111\ta\t20\t.....,,,,,CCCCCccccc\tIIIIIIIIIIIIIIIIIIII",
    ]
    .join("\n")
        + "\n"
}

fn sample_somatic_mpileup() -> String {
    let i20 = "I".repeat(20);
    let r20 = format!("{}{}", ".".repeat(10), ",".repeat(10));
    let het_g = format!("{}{}{}{}", ".".repeat(5), ",".repeat(5), "G".repeat(5), "g".repeat(5));
    let hom_g = format!("{}{}", "G".repeat(10), "g".repeat(10));
    let het_c = format!("{}{}{}{}", ".".repeat(5), ",".repeat(5), "C".repeat(5), "c".repeat(5));
    let ins_at = format!(
        "{}{}{}{}",
        ".".repeat(5),
        ",".repeat(5),
        ".+2AT".repeat(5),
        ",+2at".repeat(5)
    );
    let del_cg = format!(
        "{}{}{}{}",
        ".".repeat(5),
        ",".repeat(5),
        ".-2CG".repeat(5),
        ",-2cg".repeat(5)
    );
    [
        format!("chr1\t100\tA\t20\t{r20}\t{i20}\t20\t{r20}\t{i20}"),
        format!("chr1\t101\tA\t20\t{r20}\t{i20}\t20\t{het_g}\t{i20}"),
        format!("chr1\t102\tA\t20\t{r20}\t{i20}\t20\t{hom_g}\t{i20}"),
        format!("chr1\t103\tA\t20\t{het_g}\t{i20}\t20\t{het_g}\t{i20}"),
        format!("chr1\t104\tA\t20\t{het_g}\t{i20}\t20\t{hom_g}\t{i20}"),
        format!("chr1\t105\tA\t20\t{het_g}\t{i20}\t20\t{r20}\t{i20}"),
        format!("chr1\t106\tA\t20\t{het_c}\t{i20}\t20\t{het_g}\t{i20}"),
        format!("chr1\t107\tA\t20\t{r20}\t{i20}\t20\t{ins_at}\t{i20}"),
        format!("chr1\t108\tA\t20\t{del_cg}\t{i20}\t20\t{del_cg}\t{i20}"),
    ]
    .join("\n")
        + "\n"
}

#[test]
fn test_mpileup_snp_indel_cns_tabular_and_vcf() {
    let dir = temp_dir("mpileup");
    let mp = dir.join("in.mpileup");
    fs::write(&mp, sample_mpileup_1s()).unwrap();

    // mpileup2snp tabular (chr1:103 fails strand filter!)
    let out = Command::new(bin_path())
        .args(["mpileup2snp", mp.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr={}", String::from_utf8_lossy(&out.stderr));
    let s = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<&str> = s.lines().collect();
    assert_eq!(lines.len(), 6); // header + 5 SNPs (101, 102, 105, 109, 111; 103 strand-filtered)
    assert!(s.contains("chr1\t101\tA\tG\tR:20:10:10:50%:2.1796E-4"));
    assert!(s.contains("chr1\t102\tA\tG\tG:20:0:20:100%:7.2544E-12"));
    assert!(!s.contains("chr1\t103\t"));

    // mpileup2snp --strand-filter 0 includes chr1:103
    let out_sf0 = Command::new(bin_path())
        .args(["mpileup2snp", mp.to_str().unwrap(), "--strand-filter", "0"])
        .output()
        .unwrap();
    assert!(out_sf0.status.success());
    let s0 = String::from_utf8(out_sf0.stdout).unwrap();
    assert!(s0.contains("chr1\t103\tA\tG\t"));

    // mpileup2indel VCF
    let slist = dir.join("samples.txt");
    fs::write(&slist, "MySample\n").unwrap();
    let out_ind = Command::new(bin_path())
        .args([
            "mpileup2indel",
            mp.to_str().unwrap(),
            "--output-vcf",
            "1",
            "--vcf-sample-list",
            slist.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out_ind.status.success());
    let si = String::from_utf8(out_ind.stdout).unwrap();
    assert!(si.contains("##fileformat=VCFv4.1"));
    assert!(si.contains("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tMySample"));
    assert!(si.contains("chr1\t106\t.\tA\tAAT\t.\tPASS"));
    assert!(si.contains("chr1\t107\t.\tACCG\tA\t.\tPASS"));

    // mpileup2cns --variants 1 VCF
    let out_cns = Command::new(bin_path())
        .args([
            "mpileup2cns",
            mp.to_str().unwrap(),
            "--variants",
            "1",
            "--output-vcf",
            "1",
        ])
        .output()
        .unwrap();
    assert!(out_cns.status.success());
    let sc = String::from_utf8(out_cns.stdout).unwrap();
    let data_lines: Vec<&str> = sc.lines().filter(|l| !l.starts_with('#')).collect();
    assert_eq!(data_lines.len(), 7); // 5 SNPs + 2 indels

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_simd_and_multithread_bit_exact_determinism() {
    let dir = temp_dir("det");
    let mp = dir.join("big.mpileup");
    let base_chunk = sample_mpileup_1s();
    let mut big = String::new();
    for rep in 0..400u32 {
        for line in base_chunk.lines() {
            let mut parts: Vec<&str> = line.split('\t').collect();
            let p: u32 = parts[1].parse().unwrap();
            let np = format!("{}", p + rep * 100);
            parts[1] = &np;
            big.push_str(&parts.join("\t"));
            big.push('\n');
        }
    }
    fs::write(&mp, &big).unwrap();

    let run = |extra: &[&str]| -> Vec<u8> {
        let mut args = vec!["mpileup2cns", mp.to_str().unwrap(), "--output-vcf", "1"];
        args.extend_from_slice(extra);
        let o = Command::new(bin_path()).args(&args).output().unwrap();
        assert!(o.status.success(), "stderr={}", String::from_utf8_lossy(&o.stderr));
        o.stdout
    };

    let ref_1t = run(&["--simd", "scalar", "-t", "1"]);
    let avx2_1t = run(&["--simd", "avx2", "-t", "1"]);
    let auto_4t = run(&["--simd", "auto", "-t", "4"]);
    assert_eq!(ref_1t, avx2_1t, "scalar vs avx2 mismatch");
    assert_eq!(ref_1t, auto_4t, "1t vs 4t mismatch");

    // Stdin parity
    let mut child = Command::new(bin_path())
        .args(["mpileup2cns", "--output-vcf", "1", "-t", "2"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.as_mut().unwrap().write_all(big.as_bytes()).unwrap();
    let o_stdin = child.wait_with_output().unwrap();
    assert!(o_stdin.status.success());
    assert_eq!(ref_1t, o_stdin.stdout, "stdin vs file mismatch");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_somatic_and_process_somatic_and_filter_and_readcounts() {
    let dir = temp_dir("som");
    let mp = dir.join("pair.mpileup");
    fs::write(&mp, sample_somatic_mpileup()).unwrap();

    let out_base = dir.join("som");
    let o = Command::new(bin_path())
        .args([
            "somatic",
            mp.to_str().unwrap(),
            out_base.to_str().unwrap(),
            "--mpileup",
            "1",
        ])
        .output()
        .unwrap();
    assert!(o.status.success(), "stderr={}", String::from_utf8_lossy(&o.stderr));
    let snp_txt = fs::read_to_string(dir.join("som.snp")).unwrap();
    let ind_txt = fs::read_to_string(dir.join("som.indel")).unwrap();
    assert!(snp_txt.contains("chr1\t101\tA\tG\t20\t0\t0%\tA\t10\t10\t50%\tR\tSomatic"));
    assert!(snp_txt.contains("chr1\t102\tA\tG\t20\t0\t0%\tA\t0\t20\t100%\tG\tSomatic"));
    assert!(snp_txt.contains("chr1\t103\tA\tG\t10\t10\t50%\tR\t10\t10\t50%\tR\tGermline"));
    assert!(snp_txt.contains("chr1\t104\tA\tG\t10\t10\t50%\tR\t0\t20\t100%\tG\tLOH"));
    assert!(snp_txt.contains("chr1\t105\tA\tG\t10\t10\t50%\tR\t20\t0\t0%\tA\tLOH"));
    assert!(snp_txt.contains("chr1\t106\tA\tC/G\t10\t10\t50%\tM\t10\t10\t50%\tR\tUnknown"));
    assert!(ind_txt.contains("chr1\t107\tA\t+AT\t20\t0\t0%\tA\t10\t10\t50%\t*/+AT\tSomatic"));
    assert!(ind_txt.contains("chr1\t108\tA\t-CG\t10\t10\t50%\t*/-CG\t10\t10\t50%\t*/-CG\tGermline"));

    // processSomatic
    let op = Command::new(bin_path())
        .args(["processSomatic", dir.join("som.snp").to_str().unwrap()])
        .output()
        .unwrap();
    assert!(op.status.success());
    let som_hc = fs::read_to_string(dir.join("som.snp.Somatic.hc")).unwrap();
    assert_eq!(som_hc.lines().count(), 3); // header + 101 + 102
    let germ = fs::read_to_string(dir.join("som.snp.Germline")).unwrap();
    assert_eq!(germ.lines().count(), 2); // header + 103
    let loh = fs::read_to_string(dir.join("som.snp.LOH")).unwrap();
    assert_eq!(loh.lines().count(), 3); // header + 104 + 105

    // filter with --indel-file
    let f_snps = dir.join("snps.txt");
    let f_inds = dir.join("inds.txt");
    let f_out = dir.join("filtered.txt");
    fs::write(
        &f_snps,
        "Chrom\tPosition\tRef\tCons\tReads1\tReads2\tVarFreq\tStrands1\tStrands2\tQual1\tQual2\tPvalue\tMapQual1\tMapQual2\tReads1Plus\tReads1Minus\tReads2Plus\tReads2Minus\tVarAllele\n\
         chr1\t98\tA\tR\t10\t10\t50%\t2\t2\t40\t40\t0.001\t1\t1\t5\t5\t5\t5\tG\n\
         chr1\t100\tA\tR\t10\t10\t50%\t2\t2\t40\t40\t0.001\t1\t1\t5\t5\t5\t5\tG\n\
         chr1\t102\tA\tR\t10\t10\t50%\t2\t2\t40\t40\t0.001\t1\t1\t5\t5\t5\t5\tG\n",
    )
    .unwrap();
    fs::write(
        &f_inds,
        "Chrom\tPosition\tRef\tCons\tReads1\tReads2\tVarFreq\tStrands1\tStrands2\tQual1\tQual2\tPvalue\tMapQual1\tMapQual2\tReads1Plus\tReads1Minus\tReads2Plus\tReads2Minus\tVarAllele\n\
         chr1\t100\tA\t*/+AT\t10\t10\t50%\t2\t2\t40\t40\t0.001\t1\t1\t5\t5\t5\t5\t+AT\n",
    )
    .unwrap();
    let of = Command::new(bin_path())
        .args([
            "filter",
            f_snps.to_str().unwrap(),
            "--indel-file",
            f_inds.to_str().unwrap(),
            "--output-file",
            f_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(of.status.success());
    let ftxt = fs::read_to_string(&f_out).unwrap();
    assert!(ftxt.contains("chr1\t98\t"));
    assert!(!ftxt.contains("chr1\t100\t"));
    assert!(ftxt.contains("chr1\t102\t"));

    // readcounts
    let p_single = dir.join("s.pileup");
    fs::write(&p_single, sample_mpileup_1s()).unwrap();
    let vars = dir.join("vars.txt");
    fs::write(&vars, "chr1\t101\tA\tG\nchr1\t106\tA\t+AT\n").unwrap();
    let rc_out = dir.join("rc.txt");
    let orc = Command::new(bin_path())
        .args([
            "readcounts",
            p_single.to_str().unwrap(),
            "--variants-file",
            vars.to_str().unwrap(),
            "--output-file",
            rc_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(orc.status.success());
    let rct = fs::read_to_string(&rc_out).unwrap();
    assert!(rct.contains("chr1\t101\tA\t20\t20\tA:10:2:40:1:5:5:0\tG\t10\t2\t40\t1\t5\t5\t"));
    assert!(rct.contains("INS-2-AT:8:2:40:1:4:4"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_fail_closed_and_auto_fallback() {
    // Unknown command
    let o1 = Command::new(bin_path()).arg("bogus_cmd").output().unwrap();
    assert!(!o1.status.success());

    // Missing input file
    let o2 = Command::new(bin_path())
        .args(["mpileup2snp", "/nonexistent/file/does_not_exist.mpileup"])
        .output()
        .unwrap();
    assert!(!o2.status.success());

    // Bad flag
    let o3 = Command::new(bin_path())
        .args(["mpileup2snp", "--totally-invalid-flag", "1"])
        .output()
        .unwrap();
    assert!(!o3.status.success());

    // Corrupt mpileup line
    let dir = temp_dir("bad");
    let bad = dir.join("bad.mpileup");
    fs::write(&bad, "chr1\tNOT_A_NUM\tA\t10\t..........\tIIIIIIIIII\n").unwrap();
    let o4 = Command::new(bin_path())
        .args(["mpileup2snp", bad.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!o4.status.success());

    // --device gpu with CUDA_VISIBLE_DEVICES="" MUST fail closed (rc != 0)
    let good = dir.join("good.mpileup");
    fs::write(&good, sample_mpileup_1s()).unwrap();
    let o5 = Command::new(bin_path())
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(["mpileup2snp", good.to_str().unwrap(), "--device", "gpu"])
        .output()
        .unwrap();
    assert!(!o5.status.success());

    // --device auto with CUDA_VISIBLE_DEVICES="" gracefully falls back to CPU
    let o6 = Command::new(bin_path())
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(["mpileup2snp", good.to_str().unwrap(), "--device", "auto"])
        .output()
        .unwrap();
    assert!(o6.status.success());
    let _ = fs::remove_dir_all(&dir);
}
