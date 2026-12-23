use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

static TEST_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_glimmer3-fast"))
}

fn temp_dir(name: &str) -> PathBuf {
    let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut dir = std::env::temp_dir();
    dir.push(format!("glimmer3_fast_itest_{}_{}_{}", std::process::id(), name, id));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create test temp dir");
    dir
}

/// Deterministic synthetic bacterial genome generator with realistic 61-codon GC3 coding bias.
fn make_synthetic_genome(n_genes: usize, seed: u64) -> String {
    const SENSE: [&str; 61] = [
        "gct", "gcc", "gca", "gcg", "cgt", "cgc", "cga", "cgg", "aga", "agg", "aat", "aac", "gat",
        "gac", "tgt", "tgc", "caa", "cag", "gaa", "gag", "ggt", "ggc", "gga", "ggg", "cat", "cac",
        "att", "atc", "ata", "ctt", "ctc", "cta", "ctg", "tta", "ttg", "aaa", "aag", "atg", "ttt",
        "ttc", "cct", "ccc", "cca", "ccg", "tct", "tcc", "tca", "tcg", "agt", "agc", "act", "acc",
        "aca", "acg", "tgg", "tat", "tac", "gtt", "gtc", "gta", "gtg",
    ];
    // Build weighted pool favoring GC3 codons 3:1 over AT3 codons (realistic bacterial bias).
    let mut pool: Vec<&str> = Vec::with_capacity(140);
    for &c in &SENSE {
        let w = if matches!(c.as_bytes()[2], b'g' | b'c') { 3 } else { 1 };
        for _ in 0..w {
            pool.push(c);
        }
    }
    const STARTS: [&str; 6] = ["atg", "atg", "atg", "atg", "gtg", "ttg"];
    const STOPS: [&str; 3] = ["taa", "tag", "tga"];
    const BASES: [u8; 4] = [b'a', b'c', b'g', b't'];

    let mut state = seed;
    let mut next_u64 = || -> u64 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        state >> 32
    };

    let revcomp = |s: &str| -> String {
        s.bytes()
            .rev()
            .map(|b| match b {
                b'a' => 't',
                b'c' => 'g',
                b'g' => 'c',
                _ => 'a',
            })
            .collect()
    };

    let mut out = String::new();
    for g in 0..n_genes {
        let ig_len = 90 + (next_u64() as usize % 120);
        for _ in 0..ig_len {
            out.push(BASES[(next_u64() as usize) % 4] as char);
        }
        let codons = 200 + (next_u64() as usize % 250);
        let mut orf = String::with_capacity(codons * 3);
        orf.push_str(STARTS[(next_u64() as usize) % STARTS.len()]);
        for _ in 0..(codons - 2) {
            orf.push_str(pool[(next_u64() as usize) % pool.len()]);
        }
        orf.push_str(STOPS[(next_u64() as usize) % STOPS.len()]);
        if g % 2 == 1 {
            out.push_str(&revcomp(&orf));
        } else {
            out.push_str(&orf);
        }
    }
    for _ in 0..100 {
        out.push(BASES[(next_u64() as usize) % 4] as char);
    }
    out
}

#[test]
fn test_full_pipeline_and_determinism() {
    let dir = temp_dir("pipeline");
    let genome = make_synthetic_genome(40, 42);
    let fa_path = dir.join("genome.fa");
    fs::write(&fa_path, format!(">chr1 synthetic\n{}\n", genome)).unwrap();

    // 1. long-orfs
    let lo_1t = dir.join("lo_1t.txt");
    let lo_4t = dir.join("lo_4t.txt");
    for (t, out) in [("1", &lo_1t), ("4", &lo_4t)] {
        let st = Command::new(bin_path())
            .args(["long-orfs", "--threads", t, "-n", "-t", "1.15"])
            .arg(&fa_path)
            .arg(out)
            .status()
            .unwrap();
        assert!(st.success());
    }
    assert_eq!(fs::read(&lo_1t).unwrap(), fs::read(&lo_4t).unwrap());
    let lo_lines: Vec<String> = fs::read_to_string(&lo_1t)
        .unwrap()
        .lines()
        .map(String::from)
        .collect();
    assert!(lo_lines.len() >= 15, "expected >=15 long orfs, got {}", lo_lines.len());

    // 2. extract
    let ext_out = Command::new(bin_path())
        .args(["extract", "-t"])
        .arg(&fa_path)
        .arg(&lo_1t)
        .output()
        .unwrap();
    assert!(ext_out.status.success());
    let train_fa = dir.join("train.fa");
    fs::write(&train_fa, &ext_out.stdout).unwrap();
    assert!(ext_out.stdout.starts_with(b">00001"));

    // 3. build-icm (1t vs 4t deterministic binary)
    let icm_1t = dir.join("m1.icm");
    let icm_4t = dir.join("m4.icm");
    for (t, out) in [("1", &icm_1t), ("4", &icm_4t)] {
        let mut child = Command::new(bin_path())
            .args(["build-icm", "--threads", t, "-r"])
            .arg(out)
            .stdin(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.as_mut().unwrap().write_all(&ext_out.stdout).unwrap();
        assert!(child.wait().unwrap().success());
    }
    assert_eq!(fs::read(&icm_1t).unwrap(), fs::read(&icm_4t).unwrap());

    // Text mode (-t)
    let icm_txt = dir.join("m.txt");
    let mut child = Command::new(bin_path())
        .args(["build-icm", "-d", "2", "-w", "6", "-r", "-t"])
        .arg(&icm_txt)
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.as_mut().unwrap().write_all(&ext_out.stdout).unwrap();
    assert!(child.wait().unwrap().success());
    let txt_str = fs::read_to_string(&icm_txt).unwrap();
    assert!(txt_str.starts_with("ver = 2.00  len = 6  depth = 2  periodicity = 3"));

    // 4. glimmer3 (1t vs 4t deterministic predict & detail)
    let tag1 = dir.join("g1");
    let tag4 = dir.join("g4");
    for (t, tag) in [("1", &tag1), ("4", &tag4)] {
        let st = Command::new(bin_path())
            .args(["glimmer3", "--threads", t])
            .arg(&fa_path)
            .arg(&icm_1t)
            .arg(tag)
            .status()
            .unwrap();
        assert!(st.success());
    }
    assert_eq!(
        fs::read(dir.join("g1.predict")).unwrap(),
        fs::read(dir.join("g4.predict")).unwrap()
    );
    // Skip line 1 ("Command: ...") which includes the thread flag and output tag.
    let d1 = fs::read_to_string(dir.join("g1.detail")).unwrap();
    let d4 = fs::read_to_string(dir.join("g4.detail")).unwrap();
    assert_eq!(
        d1.lines().skip(1).collect::<Vec<_>>(),
        d4.lines().skip(1).collect::<Vec<_>>()
    );
    let pred_text = fs::read_to_string(dir.join("g1.predict")).unwrap();
    let n_pred = pred_text.lines().filter(|l| l.starts_with("orf")).count();
    assert!(n_pred >= 20, "expected >=20 predicted genes, got {}", n_pred);

    // 5. Test flags: -l, -X, -f, -A, -P, -g, -o, -t, -r, -b PWM, -L, -M
    let pwm_path = dir.join("rbs.pwm");
    fs::write(
        &pwm_path,
        "test_pwm\n4\na 0.25 0.5 0.5 0.25\nc 0.25 0.1 0.1 0.25\ng 0.25 0.3 0.3 0.25\nt 0.25 0.1 0.1 0.25\n",
    )
    .unwrap();
    let tag_flags = dir.join("gf");
    let st = Command::new(bin_path())
        .args([
            "glimmer3", "-l", "-X", "-f", "-r", "-g", "150", "-o", "20", "-t", "40",
            "-A", "atg,gtg", "-P", "0.7,0.3", "-b",
        ])
        .arg(&pwm_path)
        .arg(&fa_path)
        .arg(&icm_1t)
        .arg(&tag_flags)
        .status()
        .unwrap();
    assert!(st.success());

    let tag_l = dir.join("gl");
    let st = Command::new(bin_path())
        .args(["glimmer3", "-L"])
        .arg(&lo_1t)
        .arg(&fa_path)
        .arg(&icm_1t)
        .arg(&tag_l)
        .status()
        .unwrap();
    assert!(st.success());

    let tag_m = dir.join("gm");
    let st = Command::new(bin_path())
        .args(["glimmer3", "-M"])
        .arg(&train_fa)
        .arg(&icm_1t)
        .arg(&tag_m)
        .status()
        .unwrap();
    assert!(st.success());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_multi_extract_and_circular_wrap() {
    let dir = temp_dir("multi_extract");
    let fa = dir.join("multi.fa");
    fs::write(&fa, ">c1\naaaaccccggggtttt\n>c2\nccccggggttttaaaa\n").unwrap();
    let coords = dir.join("coords.txt");
    fs::write(&coords, "f1 c1 13 4 +1\nr1 c1 4 13 -1\ng2 c2 1 8 +1\n").unwrap();

    let out = Command::new(bin_path())
        .args(["multi-extract", "-d"])
        .arg(&fa)
        .arg(&coords)
        .output()
        .unwrap();
    assert!(out.status.success());
    let s = String::from_utf8(out.stdout).unwrap();
    assert!(s.contains(">f1  c1  13 4  len=8\nttttaaaa\n"));
    assert!(s.contains(">r1  c1  4 13  len=8\nttttaaaa\n"));
    assert!(s.contains(">g2  c2  1 8  len=8\nccccgggg\n"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_malformed_inputs_fail_fast() {
    let dir = temp_dir("malformed");
    let bad_icm = dir.join("bad.icm");
    fs::write(&bad_icm, b"not an icm file").unwrap();
    let bad_fa = dir.join("bad.fa");
    fs::write(&bad_fa, b"not a fasta file without gt").unwrap();

    for cmd_args in [
        vec!["glimmer3", "nonexistent.fa", "nonexistent.icm", "out"],
        vec!["long-orfs", "nonexistent.fa", "-"],
        vec!["extract", "nonexistent.fa", "nonexistent.coords"],
        vec!["multi-extract", "nonexistent.fa", "nonexistent.coords"],
        vec!["build-icm", "-d", "0", "out.icm"],
    ] {
        let out = Command::new(bin_path())
            .args(&cmd_args)
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert!(!out.status.success(), "expected failure for {:?}", cmd_args);
    }

    let out = Command::new(bin_path())
        .args(["glimmer3"])
        .arg(&bad_fa)
        .arg(&bad_icm)
        .arg(dir.join("x"))
        .output()
        .unwrap();
    assert!(!out.status.success());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_forward_icm_promotes_long_orfs_18a() {
    let dir = temp_dir("fwd_icm_18a");
    let genome = make_synthetic_genome(40, 42);
    let fa_path = dir.join("genome.fa");
    fs::write(&fa_path, format!(">chr1 synthetic\n{}\n", genome)).unwrap();

    let lo = dir.join("lo.txt");
    let st = Command::new(bin_path())
        .args(["long-orfs", "-n", "-t", "1.15"])
        .arg(&fa_path)
        .arg(&lo)
        .status()
        .unwrap();
    assert!(st.success());

    let ext = Command::new(bin_path())
        .args(["extract", "-t"])
        .arg(&fa_path)
        .arg(&lo)
        .output()
        .unwrap();
    assert!(ext.status.success());

    // Build forward (non-reverse) ICM.
    let fwd_icm = dir.join("fwd.icm");
    let mut child = Command::new(bin_path())
        .args(["build-icm"])
        .arg(&fwd_icm)
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.as_mut().unwrap().write_all(&ext.stdout).unwrap();
    assert!(child.wait().unwrap().success());

    let tag = dir.join("g_fwd");
    let st = Command::new(bin_path())
        .args(["glimmer3"])
        .arg(&fa_path)
        .arg(&fwd_icm)
        .arg(&tag)
        .status()
        .unwrap();
    assert!(st.success());

    let pred = fs::read_to_string(dir.join("g_fwd.predict")).unwrap();
    let n_pred = pred.lines().filter(|l| l.starts_with("orf")).count();
    assert!(
        n_pred >= 25,
        "forward ICM should promote long ORFs via ignore_score_len floor, got {} predictions",
        n_pred
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_long_orfs_circular_wrap_frame_and_fixed_18b() {
    let dir = temp_dir("wrap_18b");

    // 1. Overlapping forward (+1) and reverse (-1) circular wrap ORFs under -f -g 300.
    let l = 2001usize;
    let mut seq: Vec<u8> = b"gcg".repeat(l / 3);
    seq[1728..1731].copy_from_slice(b"taa");
    seq[1731..1734].copy_from_slice(b"atg");
    seq[327..330].copy_from_slice(b"taa");
    seq[42..45].copy_from_slice(b"tta");
    seq[36..39].copy_from_slice(b"cat");
    seq[1719..1722].copy_from_slice(b"tta");
    let fa_w = dir.join("w2.fa");
    fs::write(&fa_w, format!(">w2\n{}\n", String::from_utf8(seq).unwrap())).unwrap();

    let out = Command::new(bin_path())
        .args(["long-orfs", "-n", "-f", "-g", "300"])
        .arg(&fa_w)
        .arg("-")
        .output()
        .unwrap();
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    let rows: Vec<Vec<&str>> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split_ascii_whitespace().collect())
        .collect();
    assert_eq!(rows.len(), 2, "expected both wrap ORFs retained, got:\n{}", text);
    let mut got: Vec<(&str, &str, &str)> = rows.iter().map(|r| (r[1], r[2], r[3])).collect();
    got.sort_unstable();
    assert_eq!(got, vec![("1732", "330", "+1"), ("39", "1720", "-1")]);

    // 2. Forward wrap ORF frame on len % 3 == 0, 1, 2 matches (stop_1 % 3) + 1.
    for (extra, exp_stop, exp_frame) in [(0usize, "123", "+1"), (1, "122", "+3"), (2, "121", "+2")] {
        let len = 600 + extra;
        let mut s: Vec<u8> = b"gcc".repeat(len / 3 + 1)[..len].to_vec();
        s[417..420].copy_from_slice(b"taa");
        s[420..423].copy_from_slice(b"atg");
        let sp = 120 - extra;
        s[sp..sp + 3].copy_from_slice(b"taa");
        let fa = dir.join(format!("c_{}.fa", extra));
        fs::write(&fa, format!(">c{}\n{}\n", extra, String::from_utf8(s).unwrap())).unwrap();
        let o = Command::new(bin_path())
            .args(["long-orfs", "-n", "-f", "-g", "150"])
            .arg(&fa)
            .arg("-")
            .output()
            .unwrap();
        assert!(o.status.success());
        let t = String::from_utf8(o.stdout).unwrap();
        let line = t.lines().next().expect("expected wrap ORF line");
        let cols: Vec<&str> = line.split_ascii_whitespace().collect();
        assert_eq!(cols[1], "421");
        assert_eq!(cols[2], exp_stop);
        assert_eq!(cols[3], exp_frame, "extra={} line={}", extra, line);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_multi_extract_fasta_order_and_two_fields_18c() {
    let dir = temp_dir("multi_extract_18c");
    let fa = dir.join("m.fa");
    fs::write(
        &fa,
        ">contig_00\nacgtacgtacgtacgt\n>contig_03\ncgtacgtacgtacgta\n>contig_05\ngtactgactgactgac\n",
    )
    .unwrap();
    let coords = dir.join("m.coords");
    fs::write(
        &coords,
        "g1 contig_05 1 8\ng2 contig_00 5 12\ng3 contig_03 1 8\ng4 contig_00 1 6\n",
    )
    .unwrap();

    let out_def = Command::new(bin_path())
        .args(["multi-extract"])
        .arg(&fa)
        .arg(&coords)
        .output()
        .unwrap();
    assert!(out_def.status.success());
    let s_def = String::from_utf8(out_def.stdout).unwrap();
    let headers: Vec<&str> = s_def.lines().filter(|l| l.starts_with('>')).collect();
    assert_eq!(
        headers,
        vec![
            ">g2  contig_00  5 12  len=8",
            ">g4  contig_00  1 6  len=6",
            ">g3  contig_03  1 8  len=8",
            ">g1  contig_05  1 8  len=8",
        ]
    );

    let out_2 = Command::new(bin_path())
        .args(["multi-extract", "-2"])
        .arg(&fa)
        .arg(&coords)
        .output()
        .unwrap();
    assert!(out_2.status.success());
    let s_2 = String::from_utf8(out_2.stdout).unwrap();
    let lines_2: Vec<&str> = s_2.lines().collect();
    assert_eq!(
        lines_2,
        vec![
            "contig_00  acgtacgt",
            "contig_00  acgtac",
            "contig_03  cgtacgta",
            "contig_05  gtactgac",
        ]
    );

    let _ = fs::remove_dir_all(&dir);
}
