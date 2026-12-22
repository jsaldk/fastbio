//! End-to-end checks of the clustalo-fast CLI against outputs of unmodified Clustal Omega 1.2.4.

use std::path::PathBuf;
use std::process::Command;

fn data(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

fn expected(name: &str) -> String {
    std::fs::read_to_string(data(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// Run the binary on the CPU path and return stdout.
fn run(args: &[&str], env: &[(&str, &str)]) -> String {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_clustalo-fast"));
    cmd.args(args)
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(["--device", "cpu"]);
    for (k, v) in env {
        cmd.env(k, v);
    }
    let out = cmd.output().expect("run clustalo-fast");
    assert!(
        out.status.success(),
        "clustalo-fast {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("utf8 output")
}

fn align(input: &str, extra: &[&str]) -> String {
    let inp = data(input);
    let mut args = vec!["-i", inp.to_str().unwrap()];
    args.extend_from_slice(extra);
    run(&args, &[])
}

/// The MSF checksum line carries the current date and time.
fn mask_msf_date(s: &str) -> String {
    s.lines()
        .map(|l| match (l.find("Type: "), l.find("  Check: ")) {
            (Some(a), Some(b)) if l.starts_with(" squid.msf") && a < b => {
                format!("{}DATE{}", &l[..a + 9], &l[b..])
            }
            _ => l.to_string(),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn hemo100_every_output_format_matches_upstream() {
    for (fmt, file) in [
        ("fa", "up_hemo100.fa"),
        ("clu", "up_hemo100.clu"),
        ("phy", "up_hemo100.phy"),
        ("selex", "up_hemo100.selex"),
        ("st", "up_hemo100.st"),
        ("vie", "up_hemo100.vie"),
    ] {
        assert_eq!(
            align("hemo100.fa", &["--outfmt", fmt]),
            expected(file),
            "--outfmt {fmt}"
        );
    }
    assert_eq!(
        mask_msf_date(&align("hemo100.fa", &["--outfmt=msf"])),
        mask_msf_date(&expected("up_hemo100.msf"))
    );
}

#[test]
fn clustal_residue_numbers_wrap_and_tree_order() {
    assert_eq!(
        align("hemo100.fa", &["--outfmt=clu", "--resno", "--wrap=40"]),
        expected("up_hemo100.clu.resno.w40")
    );
    assert_eq!(
        align("hemo100.fa", &["--outfmt=clu", "--output-order=tree-order"]),
        expected("up_hemo100.clu.tree")
    );
    assert_eq!(
        align("three.fa", &["--wrap=40"]),
        expected("up_three.fa.w40")
    );
}

#[test]
fn descriptions_are_carried_like_upstream() {
    for (fmt, file) in [
        ("fa", "up_three_desc.fa"),
        ("clu", "up_three_desc.clu"),
        ("st", "up_three_desc.st"),
        ("selex", "up_three_desc.selex"),
    ] {
        assert_eq!(
            align("three_desc.fa", &["--outfmt", fmt]),
            expected(file),
            "--outfmt {fmt}"
        );
    }
    assert_eq!(
        mask_msf_date(&align("three_desc.fa", &["--outfmt", "msf"])),
        mask_msf_date(&expected("up_three_desc.msf"))
    );
}

#[test]
fn result_is_independent_of_threads_and_simd_level() {
    let reference = expected("up_hemo100.fa");
    let inp = data("hemo100.fa");
    let inp = inp.to_str().unwrap();
    for t in ["1", "4"] {
        assert_eq!(
            run(&["-i", inp, "--threads", t], &[]),
            reference,
            "--threads {t}"
        );
    }
    assert_eq!(
        run(
            &["-i", inp, "--threads", "4"],
            &[("CLUSTALO_FAST_SIMD", "scalar")]
        ),
        reference,
        "scalar SIMD level"
    );
}

#[test]
fn dealign_of_the_alignment_reproduces_it() {
    assert_eq!(
        align("up_hemo100.fa", &["--dealign"]),
        expected("up_hemo100.fa")
    );
}

#[test]
fn writes_output_file_and_refuses_to_overwrite_without_force() {
    let dir = std::env::temp_dir().join(format!("clustalo-fast-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join("out.clu");
    let (inp, outs) = (data("three.fa"), out.to_str().unwrap().to_string());
    let base = [
        "-i",
        inp.to_str().unwrap(),
        "-o",
        &outs,
        "--outfmt",
        "clustal",
    ];
    run(&base, &[]);
    let status = Command::new(env!("CARGO_BIN_EXE_clustalo-fast"))
        .args(base)
        .env("CUDA_VISIBLE_DEVICES", "")
        .output()
        .unwrap()
        .status;
    assert!(
        !status.success(),
        "overwrote an existing file without --force"
    );
    let mut forced = base.to_vec();
    forced.push("--force");
    run(&forced, &[]);
    let written = std::fs::read_to_string(&out).unwrap();
    assert!(written.starts_with("CLUSTAL O(1.2.4) multiple sequence alignment\n"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn guide_tree_file_matches_upstream() {
    let dir = std::env::temp_dir().join(format!("clustalo-fast-tree-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let dnd = dir.join("g.dnd");
    let dnds = dnd.to_str().unwrap();
    for (extra, want) in [
        (&[][..], "up_hemo100.dnd"),
        (&["--cluster-size", "10"][..], "up_hemo100.dnd.cs10"),
    ] {
        let mut args = vec!["--guidetree-out", dnds, "--force"];
        args.extend_from_slice(extra);
        align("hemo100.fa", &args);
        let got = std::fs::read_to_string(&dnd).unwrap();
        assert!(got == expected(want), "{want}: guide tree differs");
    }
    // upstream builds no tree for two sequences and writes no file
    std::fs::remove_file(&dnd).unwrap();
    let two = dir.join("two.fa");
    let three = expected("three.fa");
    let mut recs = three.split('>').filter(|r| !r.is_empty());
    std::fs::write(
        &two,
        format!(">{}>{}", recs.next().unwrap(), recs.next().unwrap()),
    )
    .unwrap();
    run(&["-i", two.to_str().unwrap(), "--guidetree-out", dnds], &[]);
    assert!(!dnd.exists(), "wrote a guide tree for two sequences");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn full_and_guidetree_out_parity_across_threads() {
    let dir = std::env::temp_dir().join(format!("clustalo-fast-full-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let dnd = dir.join("g.dnd");
    let dnds = dnd.to_str().unwrap();
    let want_aln = expected("up_hemo100.fa");
    let want_dnd = expected("up_hemo100.dnd");
    for threads in ["1", "4"] {
        assert_eq!(
            align("hemo100.fa", &["--full", "--threads", threads]),
            want_aln,
            "--full --threads {threads}"
        );
        assert_eq!(
            align(
                "hemo100.fa",
                &["--guidetree-out", dnds, "--force", "--threads", threads],
            ),
            want_aln,
            "--guidetree-out --threads {threads}"
        );
        assert_eq!(
            std::fs::read_to_string(&dnd).unwrap(),
            want_dnd,
            "dnd --threads {threads}"
        );
        assert_eq!(
            align(
                "hemo100.fa",
                &[
                    "--full",
                    "--guidetree-out",
                    dnds,
                    "--force",
                    "--threads",
                    threads,
                ],
            ),
            want_aln,
            "--full --guidetree-out --threads {threads}"
        );
        assert_eq!(
            std::fs::read_to_string(&dnd).unwrap(),
            want_dnd,
            "dnd --full --threads {threads}"
        );
    }
    assert_eq!(
        align(
            "hemo100.fa",
            &[
                "--full",
                "--cluster-size",
                "10",
                "--guidetree-out",
                dnds,
                "--force",
            ],
        ),
        want_aln,
        "--full must override --cluster-size < n"
    );
    assert_eq!(std::fs::read_to_string(&dnd).unwrap(), want_dnd);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn auto_and_use_kimura_cli_semantics() {
    let want = expected("up_hemo100.fa");
    assert_eq!(align("hemo100.fa", &["--use-kimura"]), want);

    let inp = data("hemo100.fa");
    let out = Command::new(env!("CARGO_BIN_EXE_clustalo-fast"))
        .args(["-i", inp.to_str().unwrap(), "--auto", "--device", "cpu"])
        .env("CUDA_VISIBLE_DEVICES", "")
        .output()
        .expect("run clustalo-fast --auto");
    assert!(
        !out.status.success(),
        "--auto on < 1000 seqs must exit non-zero because upstream enables --iter 1"
    );
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("--iter 1"), "unexpected stderr: {err}");

    let dir = std::env::temp_dir().join(format!("clustalo-fast-auto-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let big = dir.join("hemo1000_rep.fa");
    let base = expected("hemo100.fa");
    let mut buf = String::new();
    for rep in 0..10 {
        for rec in base.split('>').filter(|s| !s.is_empty()) {
            let (hdr, seq) = rec.split_once('\n').unwrap();
            buf.push_str(&format!(">{hdr}_r{rep}\n{seq}"));
        }
    }
    std::fs::write(&big, &buf).unwrap();
    let bigs = big.to_str().unwrap();
    let default_out = run(&["-i", bigs, "--threads", "4"], &[]);
    let auto_out = run(
        &[
            "-i",
            bigs,
            "--auto",
            "--full",
            "--iter",
            "2",
            "--threads",
            "4",
        ],
        &[],
    );
    assert_eq!(auto_out, default_out);
    std::fs::remove_dir_all(&dir).unwrap();
}
