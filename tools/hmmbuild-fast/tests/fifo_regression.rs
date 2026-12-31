#[cfg(unix)]
#[test]
fn test_single_writer_named_fifo_auto_format() {
    use std::fs::{self, File};
    use std::io::Write;
    use std::process::Command;
    use std::thread;

    let dir = std::env::temp_dir().join(format!(
        "hmmbuild_fifo_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();

    let bin = env!("CARGO_BIN_EXE_hmmbuild-fast");

    // Test both aligned FASTA and Stockholm through a single-writer named FIFO with no --informat.
    let cases = [
        (
            "afa",
            ">s1\nACDEFGHIKLMNPQRSTVWY\n>s2\nACDEFGHVKLMNPQRSTVWF\n>s3\nACDEFGHIKLMNPQRSTVWY\n",
        ),
        (
            "sto",
            "# STOCKHOLM 1.0\n#=GF ID fifo_sto\ns1 ACDEFGHIKLMNPQRSTVWY\ns2 ACDEFGHVKLMNPQRSTVWF\n//\n",
        ),
    ];

    for (tag, payload) in cases {
        let reg_in = dir.join(format!("in_{tag}.msa"));
        let reg_out = dir.join(format!("reg_{tag}.hmm"));
        let fifo_in = dir.join(format!("fifo_{tag}.msa"));
        let fifo_out = dir.join(format!("fifo_{tag}.hmm"));
        fs::write(&reg_in, payload).unwrap();

        let status = Command::new("mkfifo").arg(&fifo_in).status().unwrap();
        assert!(status.success(), "mkfifo failed for {tag}");

        let reg_status = Command::new(bin)
            .args([
                "-n",
                "fifotest",
                "--cpu",
                "1",
                reg_out.to_str().unwrap(),
                reg_in.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(reg_status.success(), "regular file hmmbuild failed for {tag}");

        let fifo_writer_path = fifo_in.clone();
        let bytes = payload.as_bytes().to_vec();
        let writer = thread::spawn(move || {
            let mut f = File::create(&fifo_writer_path).unwrap();
            f.write_all(&bytes).unwrap();
            f.flush().unwrap();
        });

        let fifo_status = Command::new(bin)
            .args([
                "-n",
                "fifotest",
                "--cpu",
                "1",
                fifo_out.to_str().unwrap(),
                fifo_in.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        writer.join().unwrap();
        assert!(fifo_status.success(), "FIFO hmmbuild failed for {tag}");

        let reg_hmm = fs::read_to_string(&reg_out).unwrap();
        let fifo_hmm = fs::read_to_string(&fifo_out).unwrap();
        assert_eq!(reg_hmm, fifo_hmm, "FIFO output differed from regular file for {tag}");
    }

    let _ = fs::remove_dir_all(&dir);
}
