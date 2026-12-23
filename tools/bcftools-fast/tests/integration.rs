use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_bcftools-fast"))
}

fn make_temp_dir(tag: &str) -> PathBuf {
    let base = std::env::var("TMPDIR").unwrap_or_else(|_| ".".to_string());
    let dir = PathBuf::from(base).join(format!(
        "bcftools_fast_test_{}_{}",
        tag,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

const SAMPLE_VCF: &str = "\
##fileformat=VCFv4.2
##FILTER=<ID=PASS,Description=\"All filters passed\">
##FILTER=<ID=LowQual,Description=\"Low quality\">
##contig=<ID=chr1,length=1000>
##contig=<ID=chr2,length=1000>
##INFO=<ID=DP,Number=1,Type=Integer,Description=\"Depth\">
##INFO=<ID=AC,Number=A,Type=Integer,Description=\"Allele Count\">
##INFO=<ID=AN,Number=1,Type=Integer,Description=\"Total Alleles\">
##INFO=<ID=AF,Number=A,Type=Float,Description=\"Allele Frequency\">
##INFO=<ID=DB,Number=0,Type=Flag,Description=\"dbSNP\">
##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">
##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"Sample Depth\">
##FORMAT=<ID=GQ,Number=1,Type=Integer,Description=\"Genotype Quality\">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\tS3
chr1\t5\trs1\tA\tG\t50\tPASS\tDP=30;AC=1;AN=6;AF=0.166667;DB\tGT:DP:GQ\t0/1:15:40\t0/0:15:45\t0/0:10:50
chr1\t10\t.\tC\tT,G\t35.5\tLowQual\tDP=20;AC=2,1;AN=6;AF=0.333333,0.166667\tGT:DP:GQ\t1/2:10:30\t0/1:10:35\t0/0:8:25
chr1\t18\t.\tAA\tA\t60\tPASS\tDP=25;AC=2;AN=4;AF=0.5\tGT:DP:GQ\t1/1:12:50\t./.:13:.\t0/0:11:40
chr1\t25\trs3\tCG\tTT\t45\tPASS\tDP=40;AC=1;AN=6;AF=0.166667\tGT:DP:GQ\t0|1:20:38\t0|0:10:42\t0|0:10:41
chr2\t10\trs2\tC\tCA\t40\tPASS\tDP=18;AC=1;AN=4;AF=0.25;DB\tGT:DP:GQ\t0|1:18:38\t0/0:12:40\t./.:.:.
chr2\t30\t.\tA\tT\t80\tPASS\tDP=55;AC=3;AN=6;AF=0.5\tGT:DP:GQ\t1/1:20:60\t0/1:18:55\t0/0:17:50
";

const SAMPLE_FA: &str = "\
>chr1
ACGTACGTACGTAAAAAAAACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTA
>chr2
TTTTGGGGCCCCAAAACCCCGGGGTTTTAAAACCCCGGGGTTTTAAAACCCCGGGGTTTTAAAACCCCGGGGTTTTAAAACCCCGGGGTTTTAAAACCCC
";

#[test]
fn test_vcf_gz_bcf_roundtrip_and_index_queries() {
    let dir = make_temp_dir("roundtrip");
    let vcf = dir.join("in.vcf");
    let vcf_gz = dir.join("out.vcf.gz");
    let bcf = dir.join("out.bcf");
    fs::write(&vcf, SAMPLE_VCF).unwrap();

    // VCF -> VCF.GZ
    let st = Command::new(bin_path())
        .args(["view", "--no-version", "-O", "z", "-o"])
        .arg(&vcf_gz)
        .arg(&vcf)
        .status()
        .unwrap();
    assert!(st.success());

    // VCF -> BCF
    let st = Command::new(bin_path())
        .args(["view", "--no-version", "-O", "b", "-o"])
        .arg(&bcf)
        .arg(&vcf)
        .status()
        .unwrap();
    assert!(st.success());

    // BCF -> VCF exact match
    let out = Command::new(bin_path())
        .args(["view", "--no-version"])
        .arg(&bcf)
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_eq!(String::from_utf8(out.stdout).unwrap(), SAMPLE_VCF);

    // Index CSI & TBI + query -n / -s + region -r
    assert!(Command::new(bin_path())
        .args(["index"])
        .arg(&vcf_gz)
        .status()
        .unwrap()
        .success());
    assert!(Command::new(bin_path())
        .args(["index", "-t"])
        .arg(&vcf_gz)
        .status()
        .unwrap()
        .success());
    assert!(Command::new(bin_path())
        .args(["index"])
        .arg(&bcf)
        .status()
        .unwrap()
        .success());

    let nrec = Command::new(bin_path())
        .args(["index", "-n"])
        .arg(&bcf)
        .output()
        .unwrap();
    assert!(nrec.status.success());
    assert_eq!(String::from_utf8(nrec.stdout).unwrap().trim(), "6");

    let reg = Command::new(bin_path())
        .args(["view", "--no-version", "-H", "-r", "chr1:6-20"])
        .arg(&vcf_gz)
        .output()
        .unwrap();
    assert!(reg.status.success());
    let reg_s = String::from_utf8(reg.stdout).unwrap();
    assert_eq!(reg_s.lines().count(), 2);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_stats_query_filter_sort_norm_concat_isec_reheader() {
    let dir = make_temp_dir("all_cmds");
    let vcf = dir.join("a.vcf");
    let fa = dir.join("ref.fa");
    fs::write(&vcf, SAMPLE_VCF).unwrap();
    fs::write(&fa, SAMPLE_FA).unwrap();

    // stats -s -
    let st = Command::new(bin_path())
        .args(["stats", "-s", "-"])
        .arg(&vcf)
        .output()
        .unwrap();
    assert!(st.status.success());
    let s_out = String::from_utf8(st.stdout).unwrap();
    assert!(s_out.contains("SN\t0\tnumber of records:\t6"));
    assert!(s_out.contains("SN\t0\tnumber of SNPs:\t3"));
    assert!(s_out.contains("SN\t0\tnumber of indels:\t2"));
    assert!(s_out.contains("PSC\t0\tS1\t0\t1\t2\t2\t1\t2"));

    // query
    let q = Command::new(bin_path())
        .args(["query", "-f", "%CHROM:%POS:%REF>%ALT\n", "-i", "QUAL>=60"])
        .arg(&vcf)
        .output()
        .unwrap();
    assert!(q.status.success());
    assert_eq!(
        String::from_utf8(q.stdout).unwrap(),
        "chr1:18:AA>A\nchr2:30:A>T\n"
    );

    // filter -s + -S
    let f = Command::new(bin_path())
        .args(["filter", "--no-version", "-s", "LowDP", "-e", "INFO/DP<25"])
        .arg(&vcf)
        .output()
        .unwrap();
    assert!(f.status.success());
    let f_s = String::from_utf8(f.stdout).unwrap();
    assert!(f_s.contains("##FILTER=<ID=LowDP,"));
    assert!(f_s.contains("chr1\t10\t.\tC\tT,G\t35.5\tLowDP\t"));

    // sort
    let unsorted = dir.join("unsorted.vcf");
    let mut lines: Vec<&str> = SAMPLE_VCF.lines().collect();
    let split = lines.iter().position(|l| l.starts_with("#CHROM")).unwrap() + 1;
    lines[split..].reverse();
    fs::write(&unsorted, lines.join("\n") + "\n").unwrap();
    let s = Command::new(bin_path())
        .args(["sort", "--threads", "4"])
        .arg(&unsorted)
        .output()
        .unwrap();
    assert!(s.status.success());
    assert_eq!(String::from_utf8(s.stdout).unwrap(), SAMPLE_VCF);

    // norm -f ref.fa -m -any (homopolymer chr1:18 AA>A shifts left to chr1:12 TA>T!)
    let n = Command::new(bin_path())
        .args(["norm", "--no-version", "-f"])
        .arg(&fa)
        .args(["-m", "-any"])
        .arg(&vcf)
        .output()
        .unwrap();
    assert!(n.status.success());
    let n_s = String::from_utf8(n.stdout).unwrap();
    assert!(n_s.contains("chr1\t12\t.\tTA\tT\t60"));
    assert!(n_s.contains("chr1\t10\t.\tC\tT\t35.5"));
    assert!(n_s.contains("chr1\t10\t.\tC\tG\t35.5"));

    // concat -a -D (self-concat removes all duplicates)
    let c = Command::new(bin_path())
        .args(["concat", "--no-version", "-a", "-D"])
        .arg(&vcf)
        .arg(&vcf)
        .output()
        .unwrap();
    assert!(c.status.success());
    assert_eq!(String::from_utf8(c.stdout).unwrap(), SAMPLE_VCF);

    // isec -p dir
    let isec_dir = dir.join("isec_out");
    let is = Command::new(bin_path())
        .args(["isec", "--no-version", "-p"])
        .arg(&isec_dir)
        .arg(&vcf)
        .arg(&vcf)
        .status()
        .unwrap();
    assert!(is.success());
    let sites = fs::read_to_string(isec_dir.join("sites.txt")).unwrap();
    assert_eq!(sites.lines().count(), 6);
    assert!(sites.lines().all(|l| l.ends_with("\t11")));

    // reheader -s
    let smap = dir.join("smap.txt");
    fs::write(&smap, "S1\tN1\nS3\tN3\n").unwrap();
    let rh = Command::new(bin_path())
        .args(["reheader", "-s"])
        .arg(&smap)
        .arg(&vcf)
        .output()
        .unwrap();
    assert!(rh.status.success());
    let rh_s = String::from_utf8(rh.stdout).unwrap();
    assert!(rh_s.contains("\tFORMAT\tN1\tS2\tN3\n"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_fail_closed_and_malformed_inputs() {
    for bad in ["mpileup", "call", "csq", "cnv", "roh", "nonexistent_subcmd"] {
        let st = Command::new(bin_path()).arg(bad).output().unwrap();
        assert!(!st.status.success(), "subcommand {} must fail closed", bad);
    }

    let dir = make_temp_dir("malformed");
    let bad_vcf = dir.join("bad.vcf");
    fs::write(&bad_vcf, "not a vcf at all\n").unwrap();
    let st = Command::new(bin_path())
        .args(["view"])
        .arg(&bad_vcf)
        .output()
        .unwrap();
    assert!(!st.status.success());

    let missing = dir.join("does_not_exist.vcf.gz");
    let st2 = Command::new(bin_path())
        .args(["stats", "--threads", "4"])
        .arg(&missing)
        .output()
        .unwrap();
    assert!(!st2.status.success());

    // Truncated BGZF fails fast
    let trunc = dir.join("trunc.vcf.gz");
    fs::write(&trunc, [0x1f, 0x8b, 0x08, 0x04, 0x00, 0x00]).unwrap();
    let st3 = Command::new(bin_path())
        .args(["view", "--threads", "4"])
        .arg(&trunc)
        .output()
        .unwrap();
    assert!(!st3.status.success());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_regression_15a_concat_multi_record_same_pos_dedup() {
    let dir = make_temp_dir("reg_15a");
    let hdr = "##fileformat=VCFv4.2\n##contig=<ID=chr1,length=1000>\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n";
    let vcf_a = dir.join("a.vcf");
    let vcf_b = dir.join("b.vcf");
    fs::write(
        &vcf_a,
        format!(
            "{}chr1\t300\trs3\tA\tG,C\t50\tPASS\t.\nchr1\t300\trs3b\tAC\tA\t50\tPASS\t.\n",
            hdr
        ),
    )
    .unwrap();
    fs::write(
        &vcf_b,
        format!("{}chr1\t300\trs3\tA\tG,C\t50\tPASS\t.\n", hdr),
    )
    .unwrap();

    // -a -D must deduplicate rs3 across ALL records emitted at chr1:300 (2 records total, not 3)
    let out = Command::new(bin_path())
        .args(["concat", "--no-version", "-a", "-D"])
        .arg(&vcf_a)
        .arg(&vcf_b)
        .output()
        .unwrap();
    assert!(out.status.success());
    let body: Vec<&str> = std::str::from_utf8(&out.stdout)
        .unwrap()
        .lines()
        .filter(|l| !l.starts_with('#'))
        .collect();
    assert_eq!(body.len(), 2, "expected 2 deduped records, got {:?}", body);

    // -a -d both also deduplicates rs3 (SNP) while keeping rs3b (INDEL)
    let out2 = Command::new(bin_path())
        .args(["concat", "--no-version", "-a", "-d", "both"])
        .arg(&vcf_a)
        .arg(&vcf_b)
        .output()
        .unwrap();
    assert!(out2.status.success());
    let body2: Vec<&str> = std::str::from_utf8(&out2.stdout)
        .unwrap()
        .lines()
        .filter(|l| !l.starts_with('#'))
        .collect();
    assert_eq!(body2.len(), 2);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_regression_15b_stats_psc_singletons_hwe_padded_snp_and_multifile_failclosed() {
    let dir = make_temp_dir("reg_15b");
    let vcf = dir.join("p15b.vcf");
    fs::write(
        &vcf,
        "\
##fileformat=VCFv4.2
##contig=<ID=chr1,length=10000>
##FORMAT=<ID=GT,Number=1,Type=String,Description=\"GT\">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\tS3
chr1\t10\t.\tA\tG\t50\tPASS\t.\tGT\t0/1\t0/0\t0/0
chr1\t20\t.\tC\tT\t50\tPASS\t.\tGT\t1/1\t0/0\t0/0
chr1\t30\t.\tTTGGC\tTAGGC\t50\tPASS\t.\tGT\t0/0\t0/1\t0/0
",
    )
    .unwrap();

    let out = Command::new(bin_path())
        .args(["stats", "-s", "-"])
        .arg(&vcf)
        .output()
        .unwrap();
    assert!(out.status.success());
    let s = String::from_utf8(out.stdout).unwrap();
    // Padded TTGGC>TAGGC counted in SN (3 SNPs) and PSC (S2 nTv=1, nSingletons=1), excluded from TSTV/ST (2 Ts, 0 Tv)
    assert!(s.contains("SN\t0\tnumber of SNPs:\t3"));
    assert!(s.contains("TSTV\t0\t2\t0\t0.00\t2\t0\t0.00"));
    assert!(s.contains("ST\t0\tT>A\t0"));
    // PSC nSingletons: S1 has 2 (het 0/1 + hom-alt 1/1), S2 has 1 (padded SNP het 0/1), S3 has 0
    assert!(s.contains("PSC\t0\tS1\t1\t1\t1\t2\t0\t0\t0.0\t2\t0\t0\t0"));
    assert!(s.contains("PSC\t0\tS2\t2\t0\t1\t0\t1\t0\t0.0\t1\t0\t0\t0"));
    assert!(s.contains("PSC\t0\tS3\t3\t0\t0\t0\t0\t0\t0.0\t0\t0\t0\t0"));
    // HWE section present with exact percentiles
    assert!(s.contains("# HWE\n"));
    assert!(s.contains("HWE\t0\t0.000000\t2\t0.330000\t0.330000\t0.330000"));
    assert!(s.contains("HWE\t0\t0.330000\t1\t0.000000\t0.000000\t0.000000"));

    // 2-file stats must fail closed (never silently drop 2nd file)
    let st2 = Command::new(bin_path())
        .args(["stats"])
        .arg(&vcf)
        .arg(&vcf)
        .output()
        .unwrap();
    assert!(!st2.status.success(), "2-file stats must fail closed");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_regression_15c_norm_without_fasta_preserves_alleles() {
    let dir = make_temp_dir("reg_15c");
    let vcf = dir.join("p15c.vcf");
    fs::write(
        &vcf,
        "\
##fileformat=VCFv4.2
##contig=<ID=chr1,length=10000>
##INFO=<ID=AC,Number=A,Type=Integer,Description=\"AC\">
##FORMAT=<ID=GT,Number=1,Type=String,Description=\"GT\">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1
chr1\t10\t.\tAT\tATAT\t50\tPASS\tAC=1\tGT\t0/1
chr1\t20\t.\tTTGGC\tTAGGC\t50\tPASS\tAC=1\tGT\t0/1
chr1\t40\t.\tAT\tATAT,A\t50\tPASS\tAC=1,1\tGT\t1/2
",
    )
    .unwrap();

    // Without -f, alleles must NOT be trimmed by -m -any
    let out = Command::new(bin_path())
        .args(["norm", "--no-version", "-m", "-any"])
        .arg(&vcf)
        .output()
        .unwrap();
    assert!(out.status.success());
    let s = String::from_utf8(out.stdout).unwrap();
    assert!(s.contains("chr1\t10\t.\tAT\tATAT\t"));
    assert!(s.contains("chr1\t20\t.\tTTGGC\tTAGGC\t"));
    assert!(s.contains("chr1\t40\t.\tAT\tATAT\t50\tPASS\tAC=1\tGT\t1/0"));
    assert!(s.contains("chr1\t40\t.\tAT\tA\t50\tPASS\tAC=1\tGT\t0/1"));

    // Without -f, -m, -d, or -D, norm fails closed
    let st = Command::new(bin_path())
        .args(["norm", "--no-version"])
        .arg(&vcf)
        .output()
        .unwrap();
    assert!(!st.status.success());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_regression_15d_view_preexisting_info_ac_an() {
    let dir = make_temp_dir("reg_15d");
    let vcf = dir.join("p15d.vcf");
    fs::write(
        &vcf,
        "\
##fileformat=VCFv4.2
##contig=<ID=chr1,length=10000>
##INFO=<ID=AC,Number=A,Type=Integer,Description=\"AC\">
##INFO=<ID=AN,Number=1,Type=Integer,Description=\"AN\">
##FORMAT=<ID=GT,Number=1,Type=String,Description=\"GT\">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2
chr1\t10\t.\tA\tG\t50\tPASS\tAC=3;AN=4\tGT\t0/0\t0/0
chr1\t20\t.\tC\tT\t50\tPASS\tAC=0;AN=4\tGT\t1/1\t1/1
chr1\t30\t.\tG\tA\t50\tPASS\t.\tGT\t1/1\t0/0
",
    )
    .unwrap();

    // Without -s, view -q/-c trusts pre-existing INFO/AC,AN (keeps pos 10 & 30, drops pos 20)
    let out = Command::new(bin_path())
        .args(["view", "--no-version", "-H", "-q", "0.25", "-c", "2"])
        .arg(&vcf)
        .output()
        .unwrap();
    assert!(out.status.success());
    let s = String::from_utf8(out.stdout).unwrap();
    assert!(s.contains("chr1\t10\t"));
    assert!(!s.contains("chr1\t20\t"));
    assert!(s.contains("chr1\t30\t"));

    // With -s S1,S2, view recomputes from GT (drops pos 10, keeps pos 20 & 30)
    let out2 = Command::new(bin_path())
        .args(["view", "--no-version", "-H", "-s", "S1,S2", "-q", "0.25", "-c", "2"])
        .arg(&vcf)
        .output()
        .unwrap();
    assert!(out2.status.success());
    let s2 = String::from_utf8(out2.stdout).unwrap();
    assert!(!s2.contains("chr1\t10\t"));
    assert!(s2.contains("chr1\t20\t"));
    assert!(s2.contains("chr1\t30\t"));

    let _ = fs::remove_dir_all(&dir);
}

