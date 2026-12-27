//! FastBio opt-in vs MMseqs2 18-8cc5c, one-thread easy-linsearch with
//! --mask 0 --seed-sub-mat blosum62.out. These are synthetic inputs.
use std::fs;
use std::path::Path;
use std::process::Command;

const X: &str = "CNWYAITMSLQPAGTYNPPEWSVKYFWFFPVFWQTGWQNWTTIIKPHQRARRAPCYMRTCRVWALALNNNYKASGFCQKGAKQIFWCECKMHFWICWVGAEGRVGDRGVVPGYQTQIPFE";
const Y: &str = "CIFAAREAWKYHNMSPPVPGPMNPHQWASTQEQDPADKTCADCGRHAGCNGIPAAVCPILLWTSGKCSHFAFRYGVELVVRKRMGENWHIHRFCFNKGINNWVLITGMSIGIHLHWTGSP";
const Z: &str = "QLNAPPKEKMPKFREMFYMMLNDLMHDVESVQFITIIVQCEWKGTKYQCWVMVTDMNEIHSFSPTATPCGIPKFGSITKFRHGMNVRDLPWLNKPQPVKAPDWFSAAEVMGWMMTLEQVV";

#[test]
fn cli_preserves_default_and_respects_explicit_coverage_mode() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("stock_cli");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("q.fa"), format!(">q0\n{X}\n>q1\n{Y}\n>q2\n{Z}\n")).unwrap();
    fs::write(
        dir.join("t.fa"),
        format!(
            ">t0\n{X}\n>t1\n{}\n>t2\n{}\n>t3\n{}\n>t4\n{}{Z}\n",
            &X[..78],
            &Y[..80],
            &Y[..80],
            &X[..43]
        ),
    )
    .unwrap();
    let run = |toggle: Option<&str>, flags: &[&str]| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_mmseqs-fast"));
        cmd.current_dir(&dir).env_remove("FASTBIO_LINSEARCH_STOCK");
        if let Some(value) = toggle {
            cmd.env("FASTBIO_LINSEARCH_STOCK", value);
        }
        let output = cmd
            .args([
                "easy-linsearch",
                "q.fa",
                "t.fa",
                "out.m8",
                "tmp",
                "--mask",
                "0",
                "--seed-sub-mat",
                "blosum62.out",
                "--threads",
                "2",
            ])
            .args(flags)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        fs::read_to_string(dir.join("out.m8")).unwrap()
    };
    let default = run(None, &[]);
    assert_eq!(run(Some("0"), &[]), default);
    assert!(default.contains("q0\tt0\t") && default.contains("q1\tt3\t"));
    // The t2/t3 tie uses the smaller key. The reverse ungapped step removes
    // q2 only in default mode, since it covers q2 fully but not t4.
    let first = "q1\tt2\t1.000\t80\t0\t0\t1\t80\t1\t80\t4.353E-61\t187\n";
    let second = "q2\tt4\t1.000\t120\t0\t0\t1\t120\t44\t163\t9.423E-92\t268\n";
    assert_eq!(run(Some("1"), &[]), first);
    assert_eq!(
        run(Some("1"), &["--cov-mode", "0"]),
        format!("{first}{second}")
    );

    // Short storage affects the representative, but a hit beyond 32767
    // must keep its full coordinates through rescoring and alignment.
    let prefix = "X".repeat(34_100);
    fs::write(
        dir.join("t.fa"),
        format!(
            ">long\n{prefix}{}\n>short\n{}\n>long2\n{prefix}{}\n>long3\n{prefix}{}\n",
            &X[..100],
            &X[..100],
            &Y[..80],
            &Z[..108]
        ),
    )
    .unwrap();
    let long = concat!(
        "q0\tshort\t1.000\t100\t0\t0\t1\t100\t1\t100\t2.480E-76\t241\n",
        "q1\tlong2\t1.000\t80\t0\t0\t1\t80\t34101\t34180\t3.269E-57\t186\n",
    );
    assert_eq!(run(Some("1"), &[]), long);
    let extra = "q2\tlong3\t1.000\t108\t0\t0\t1\t108\t34101\t34208\t1.114E-76\t242\n";
    assert_eq!(
        run(Some("1"), &["--cov-mode", "0"]),
        format!("{long}{extra}")
    );
}
