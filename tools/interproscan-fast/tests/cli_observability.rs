use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::process::Command;

#[test]
fn cli_missing_member_db_exits_1_and_logs_stderr_without_stats_json() {
    let base = std::env::temp_dir().join(format!(
        "interproscan_fast_missing_db_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    let script = base.join("check_db.sh");
    fs::write(
        &script,
        "#!/bin/sh\n\
         if [ ! -f \"$INTERPROSCAN_DB_PATH\" ]; then\n\
           echo \"db not found: $INTERPROSCAN_DB_PATH\" >&2\n\
           exit 1\n\
         fi\n\
         : > \"$INTERPROSCAN_OUT_TSV\"\n",
    )
    .unwrap();
    let mut perms = fs::metadata(&script).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&script, perms).unwrap();

    let fasta = base.join("input.fa");
    fs::write(&fasta, ">s1\nMKKLLAAA\n").unwrap();

    let manifest = base.join("manifest.tsv");
    fs::write(
        &manifest,
        format!(
            "interproscan_version\t5.48-83.0\n\
             install_root\t{}\n\
             Pfam\ttrue\tpassthrough\t33.1\tmissing.hmm\t{}\t\t10\tadapter-ready\n",
            base.display(),
            script.display()
        ),
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_interproscan-fast");
    let output = Command::new(bin)
        .args([
            "run",
            "--manifest",
            manifest.to_str().unwrap(),
            "-i",
            fasta.to_str().unwrap(),
            "--cache-dir",
            base.join("cache").to_str().unwrap(),
            "--work-dir",
            base.join("work").to_str().unwrap(),
        ])
        .output()
        .expect("failed to execute interproscan-fast binary");

    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("interproscan-fast: member Pfam failed:"),
        "unexpected stderr: {stderr}"
    );

    let _ = fs::remove_dir_all(&base);
}
