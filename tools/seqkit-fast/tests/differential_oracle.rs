use flate2::write::{DeflateEncoder, GzEncoder};
use flate2::Compression;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

fn bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_seqkit-fast"))
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "seqkit_fast_oracle_{}_{}",
        name,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Pure reference implementation of FASTA `stats` and `fx2tab` for differential oracle checks.
fn ref_parse_fasta(raw: &[u8]) -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut recs: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    let mut cur_name: Option<Vec<u8>> = None;
    let mut cur_seq: Vec<u8> = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let end = raw[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .map(|r| pos + r)
            .unwrap_or(raw.len());
        let mut line = &raw[pos..end];
        if let Some(&b'\r') = line.last() {
            line = &line[..line.len() - 1];
        }
        pos = if end < raw.len() { end + 1 } else { raw.len() };
        if cur_name.is_none() && line.iter().all(|b| matches!(b, b' ' | b'\t')) {
            continue;
        }
        if let Some(rest) = line.strip_prefix(b">") {
            if let Some(name) = cur_name.take() {
                recs.push((name, std::mem::take(&mut cur_seq)));
            }
            cur_name = Some(rest.to_vec());
        } else if cur_name.is_some() {
            if !line.is_empty() {
                cur_seq.extend_from_slice(line);
            }
        }
    }
    if let Some(name) = cur_name.take() {
        recs.push((name, cur_seq));
    }
    recs
}

fn ref_fx2tab(recs: &[(Vec<u8>, Vec<u8>)], no_qual: bool) -> Vec<u8> {
    let mut out = Vec::new();
    for (name, seq) in recs {
        out.extend_from_slice(name);
        out.push(b'\t');
        out.extend_from_slice(seq);
        if !no_qual {
            out.push(b'\t');
        }
        out.push(b'\n');
    }
    out
}

fn build_synthetic_corpus(crlf: bool, trailing_nl: bool) -> Vec<u8> {
    let eol: &[u8] = if crlf { b"\r\n" } else { b"\n" };
    let mut buf = Vec::new();
    let alphabet = b"ACDEFGHIKLMNPQRSTVWYacdefghiklmnpqrstvwy";
    let mut state: u64 = 0x9e3779b97f4a7c15;
    let mut next_u64 = || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545F4914F6CDD1D)
    };

    for idx in 0..2400usize {
        if idx % 37 == 0 {
            buf.extend_from_slice(eol);
        }
        let header = if idx % 13 == 0 {
            format!(
                ">sp|P{:05}|LONG_HEADER_{}_with_spaces_and_extra_description_field_{}",
                idx,
                idx,
                "X".repeat(idx % 95)
            )
        } else {
            format!(">seq_{}", idx)
        };
        buf.extend_from_slice(header.as_bytes());
        buf.extend_from_slice(eol);

        let seq_len = match idx % 17 {
            0 => 0,
            1 => 1,
            2 => 31,
            3 => 32,
            4 => 33,
            5 => 60,
            6 => 64,
            7 => 127,
            8 => 256,
            _ => (next_u64() % 1100) as usize + 1,
        };
        let wrap = match idx % 5 {
            0 => 60,
            1 => 32,
            2 => 79,
            3 => 0,
            _ => 17,
        };
        let mut produced = 0usize;
        while produced < seq_len {
            let step = if wrap == 0 {
                seq_len - produced
            } else {
                wrap.min(seq_len - produced)
            };
            for _ in 0..step {
                let c = alphabet[(next_u64() as usize) % alphabet.len()];
                buf.push(c);
            }
            produced += step;
            if produced < seq_len || trailing_nl || idx + 1 < 2400 {
                buf.extend_from_slice(eol);
            }
        }
    }
    buf
}

fn make_gzip_member_with_fhcrc(payload: &[u8], corrupt_fhcrc: bool) -> Vec<u8> {
    let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
    enc.write_all(payload).unwrap();
    let cdata = enc.finish().unwrap();
    let mut hdr = vec![
        0x1f, 0x8b, 0x08, 0x02 | 0x08, // FHCRC | FNAME
        0, 0, 0, 0, 0, 255,
    ];
    hdr.extend_from_slice(b"member.fa\0");
    let mut crc16 = (crc32fast::hash(&hdr) & 0xFFFF) as u16;
    if corrupt_fhcrc {
        crc16 ^= 0x0101;
    }
    let mut out = hdr;
    out.extend_from_slice(&crc16.to_le_bytes());
    out.extend_from_slice(&cdata);
    out.extend_from_slice(&crc32fast::hash(payload).to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out
}

fn make_bgzf_block(payload: &[u8]) -> Vec<u8> {
    let mut enc = DeflateEncoder::new(Vec::new(), Compression::fast());
    enc.write_all(payload).unwrap();
    let cdata = enc.finish().unwrap();
    let bsize = 18 + cdata.len() + 8;
    assert!(bsize <= 65_536);
    let mut out = Vec::with_capacity(bsize);
    out.extend_from_slice(&[
        0x1f, 0x8b, 0x08, 0x04, // FEXTRA
        0, 0, 0, 0, 0, 255,
        6, 0, // XLEN = 6
        b'B', b'C', 2, 0,
    ]);
    out.extend_from_slice(&((bsize - 1) as u16).to_le_bytes());
    out.extend_from_slice(&cdata);
    out.extend_from_slice(&crc32fast::hash(payload).to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    assert_eq!(out.len(), bsize);
    out
}

fn run_with_timeout(mut cmd: Command, timeout: Duration) -> std::process::Output {
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().unwrap();
    let stdout = child.stdout.take().unwrap();
    let stderr = child.stderr.take().unwrap();
    let h_out = thread::spawn(move || {
        let mut v = Vec::new();
        let mut r = stdout;
        std::io::Read::read_to_end(&mut r, &mut v).unwrap();
        v
    });
    let h_err = thread::spawn(move || {
        let mut v = Vec::new();
        let mut r = stderr;
        std::io::Read::read_to_end(&mut r, &mut v).unwrap();
        v
    });

    let start = Instant::now();
    loop {
        match child.try_wait().unwrap() {
            Some(status) => {
                return std::process::Output {
                    status,
                    stdout: h_out.join().unwrap(),
                    stderr: h_err.join().unwrap(),
                };
            }
            None => {
                if start.elapsed() > timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("command timed out after {:?}", timeout);
                }
                thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

#[test]
fn differential_oracle_fasta_stats_and_fx2tab_unix_and_crlf_plain_and_gz() {
    let dir = temp_dir("fasta_parity");

    for (label, crlf, trailing_nl) in [
        ("unix_nl", false, true),
        ("unix_nonl", false, false),
        ("crlf_nl", true, true),
        ("crlf_nonl", true, false),
    ] {
        let raw = build_synthetic_corpus(crlf, trailing_nl);
        let recs = ref_parse_fasta(&raw);
        let expected_num = recs.len() as u64;
        let expected_sum: u64 = recs.iter().map(|(_, s)| s.len() as u64).sum();
        let expected_min: u64 = recs.iter().map(|(_, s)| s.len() as u64).min().unwrap_or(0);
        let expected_max: u64 = recs.iter().map(|(_, s)| s.len() as u64).max().unwrap_or(0);
        let expected_fx2tab = ref_fx2tab(&recs, false);
        let expected_fx2tab_q = ref_fx2tab(&recs, true);

        let fa_path = dir.join(format!("{}.fa", label));
        fs::write(&fa_path, &raw).unwrap();

        let gz_path = dir.join(format!("{}.fa.gz", label));
        {
            let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
            enc.write_all(&raw).unwrap();
            fs::write(&gz_path, enc.finish().unwrap()).unwrap();
        }

        for input in [&fa_path, &gz_path] {
            for simd in ["scalar", "avx2"] {
                for threads in ["1", "4"] {
                    let st = Command::new(bin_path())
                        .env("SEQKIT_SIMD", simd)
                        .args(["stats", "-T", "-j", threads, input.to_str().unwrap()])
                        .output()
                        .unwrap();
                    assert!(
                        st.status.success(),
                        "stats failed ({} {:?} {} -j {}): {}",
                        label,
                        input,
                        simd,
                        threads,
                        String::from_utf8_lossy(&st.stderr)
                    );
                    let stdout = String::from_utf8(st.stdout).unwrap();
                    let row = stdout.lines().nth(1).unwrap();
                    let cols: Vec<&str> = row.split('\t').collect();
                    assert_eq!(cols[1], "FASTA");
                    assert_eq!(cols[3].parse::<u64>().unwrap(), expected_num, "num_seqs {}", label);
                    assert_eq!(cols[4].parse::<u64>().unwrap(), expected_sum, "sum_len {}", label);
                    assert_eq!(cols[5].parse::<u64>().unwrap(), expected_min, "min_len {}", label);
                    assert_eq!(cols[7].parse::<u64>().unwrap(), expected_max, "max_len {}", label);

                    let fx = Command::new(bin_path())
                        .env("SEQKIT_SIMD", simd)
                        .args(["fx2tab", "-j", threads, input.to_str().unwrap()])
                        .output()
                        .unwrap();
                    assert!(fx.status.success());
                    assert_eq!(
                        fx.stdout, expected_fx2tab,
                        "fx2tab mismatch ({} {:?} {} -j {})",
                        label, input, simd, threads
                    );

                    let fxq = Command::new(bin_path())
                        .env("SEQKIT_SIMD", simd)
                        .args(["fx2tab", "-Q", "-j", threads, input.to_str().unwrap()])
                        .output()
                        .unwrap();
                    assert!(fxq.status.success());
                    assert_eq!(
                        fxq.stdout, expected_fx2tab_q,
                        "fx2tab -Q mismatch ({} {:?} {} -j {})",
                        label, input, simd, threads
                    );
                }
            }
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn fastgz_multimember_independent_crc32_isize_fhcrc_truncation_and_branch_trace() {
    let dir = temp_dir("fastgz_edge");
    // Build a >256 KiB concatenated multi-member gzip file so parallel multi-member triggers at -j 4.
    let part_a = build_synthetic_corpus(false, true);
    let part_b = build_synthetic_corpus(false, true);
    let mut full_raw = Vec::with_capacity(part_a.len() + part_b.len());
    full_raw.extend_from_slice(&part_a);
    full_raw.extend_from_slice(&part_b);

    let recs = ref_parse_fasta(&full_raw);
    let expected_num = recs.len() as u64;
    let expected_sum: u64 = recs.iter().map(|(_, s)| s.len() as u64).sum();
    let expected_fx = ref_fx2tab(&recs, false);

    let compress_one = |bytes: &[u8]| -> Vec<u8> {
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(bytes).unwrap();
        enc.finish().unwrap()
    };
    let mut concat_gz = Vec::new();
    let mut fhcrc_valid_gz = Vec::new();
    let mut fhcrc_corrupt_mid_gz = Vec::new();
    let chunks: Vec<&[u8]> = full_raw.chunks(full_raw.len() / 4 + 1).collect();
    for (i, chunk) in chunks.iter().enumerate() {
        concat_gz.extend_from_slice(&compress_one(chunk));
        fhcrc_valid_gz.extend_from_slice(&make_gzip_member_with_fhcrc(chunk, false));
        fhcrc_corrupt_mid_gz.extend_from_slice(&make_gzip_member_with_fhcrc(chunk, i == 2));
    }
    assert!(concat_gz.len() >= 128 * 1024);

    let multi_path = dir.join("concat_multi.fa.gz");
    fs::write(&multi_path, &concat_gz).unwrap();
    let fhcrc_ok_path = dir.join("fhcrc_valid_multi.fa.gz");
    fs::write(&fhcrc_ok_path, &fhcrc_valid_gz).unwrap();

    // Verify valid multi-member AND valid FHCRC multi-member, asserting exact reader branch!
    for path in [&multi_path, &fhcrc_ok_path] {
        for (threads, expected_trace) in [
            ("1", "fastgz_reader=stream_fastgz"),
            ("4", "fastgz_reader=parallel_multimember"),
        ] {
            let st = Command::new(bin_path())
                .env("SEQKIT_GZ_TRACE", "1")
                .args(["stats", "-T", "-j", threads, path.to_str().unwrap()])
                .output()
                .unwrap();
            assert!(
                st.status.success(),
                "multi-member stats {:?} -j {} failed: {}",
                path,
                threads,
                String::from_utf8_lossy(&st.stderr)
            );
            let stderr = String::from_utf8_lossy(&st.stderr);
            assert!(
                stderr.contains(expected_trace),
                "expected trace '{}' for {:?} -j {}, got stderr: {}",
                expected_trace,
                path,
                threads,
                stderr
            );
            let row = String::from_utf8(st.stdout).unwrap();
            let cols: Vec<&str> = row.lines().nth(1).unwrap().split('\t').collect();
            assert_eq!(cols[3].parse::<u64>().unwrap(), expected_num);
            assert_eq!(cols[4].parse::<u64>().unwrap(), expected_sum);

            let fx = Command::new(bin_path())
                .env("SEQKIT_GZ_TRACE", "1")
                .args(["fx2tab", "-j", threads, path.to_str().unwrap()])
                .output()
                .unwrap();
            assert!(fx.status.success());
            assert!(String::from_utf8_lossy(&fx.stderr).contains(expected_trace));
            assert_eq!(fx.stdout, expected_fx);
        }
    }

    // Independent fixtures:
    // 1. Truncated tail
    let trunc_path = dir.join("truncated.fa.gz");
    fs::write(&trunc_path, &concat_gz[..concat_gz.len() - 128]).unwrap();

    // 2. CRC-32 mutation ONLY (trailer bytes [len-8..len-4] -> byte len-6)
    let mut corrupt_crc32 = concat_gz.clone();
    let crc_idx = corrupt_crc32.len() - 6;
    corrupt_crc32[crc_idx] ^= 0xFF;
    let corrupt_crc32_path = dir.join("corrupt_crc32.fa.gz");
    fs::write(&corrupt_crc32_path, &corrupt_crc32).unwrap();

    // 3. ISIZE mutation ONLY (trailer bytes [len-4..len] -> byte len-3)
    let mut corrupt_isize = concat_gz.clone();
    let isize_idx = corrupt_isize.len() - 3;
    corrupt_isize[isize_idx] ^= 0xFF;
    let corrupt_isize_path = dir.join("corrupt_isize.fa.gz");
    fs::write(&corrupt_isize_path, &corrupt_isize).unwrap();

    // 4. FHCRC mutation ONLY (header CRC16 corrupted on middle member)
    let corrupt_fhcrc_path = dir.join("corrupt_fhcrc_multi.fa.gz");
    fs::write(&corrupt_fhcrc_path, &fhcrc_corrupt_mid_gz).unwrap();

    // 5. Single-member FHCRC mutation ONLY
    let single_fhcrc_bad_path = dir.join("corrupt_fhcrc_single.fa.gz");
    fs::write(&single_fhcrc_bad_path, make_gzip_member_with_fhcrc(b">a\nACGT\n", true)).unwrap();

    for (label, bad_path, expect_parallel_at_4) in [
        ("truncated", &trunc_path, true),
        ("crc32", &corrupt_crc32_path, true),
        ("isize", &corrupt_isize_path, true),
        ("fhcrc_multi", &corrupt_fhcrc_path, true),
        ("fhcrc_single", &single_fhcrc_bad_path, false),
    ] {
        for threads in ["1", "4"] {
            for cmd in ["stats", "fx2tab"] {
                let mut c = Command::new(bin_path());
                c.env("SEQKIT_GZ_TRACE", "1")
                    .args([cmd, "-j", threads, bad_path.to_str().unwrap()]);
                let out = run_with_timeout(c, Duration::from_secs(15));
                assert!(
                    !out.status.success(),
                    "expected non-zero exit for {} ({:?}) {} -j {} (never silent partial success!)",
                    label,
                    bad_path,
                    cmd,
                    threads
                );
                if threads == "4" && expect_parallel_at_4 {
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    assert!(
                        stderr.contains("fastgz_reader=parallel_multimember"),
                        "expected parallel_multimember branch for {} {} -j 4, got stderr: {}",
                        label,
                        cmd,
                        stderr
                    );
                }
            }
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn fastgz_bgzf_parallel_parity_and_corrupt_first_middle_final_blocks() {
    let dir = temp_dir("fastgz_bgzf");
    let raw = build_synthetic_corpus(false, true);
    let recs = ref_parse_fasta(&raw);
    let expected_num = recs.len() as u64;
    let expected_sum: u64 = recs.iter().map(|(_, s)| s.len() as u64).sum();
    let expected_fx = ref_fx2tab(&recs, false);

    // Split raw into >= 24 BGZF blocks (each <= 48 KiB uncompressed so compressed > 128 KiB total).
    let mut raw_blocks: Vec<Vec<u8>> = Vec::new();
    for chunk in raw.chunks(40_000) {
        raw_blocks.push(make_bgzf_block(chunk));
    }
    let eof_block = make_bgzf_block(&[]);

    let good_bgz = dir.join("valid.fa.bgz");
    {
        let mut f = fs::File::create(&good_bgz).unwrap();
        for b in &raw_blocks {
            f.write_all(b).unwrap();
        }
        f.write_all(&eof_block).unwrap();
    }
    assert!(fs::metadata(&good_bgz).unwrap().len() >= 128 * 1024);

    for (threads, expected_trace) in [
        ("1", "fastgz_reader=stream_fastgz"),
        ("8", "fastgz_reader=parallel_bgzf"),
    ] {
        let mut c_st = Command::new(bin_path());
        c_st.env("SEQKIT_GZ_TRACE", "1")
            .args(["stats", "-T", "-j", threads, good_bgz.to_str().unwrap()]);
        let st = run_with_timeout(c_st, Duration::from_secs(15));
        assert!(st.status.success(), "bgzf stats -j {} failed: {}", threads, String::from_utf8_lossy(&st.stderr));
        assert!(String::from_utf8_lossy(&st.stderr).contains(expected_trace));
        let stdout_s = String::from_utf8(st.stdout).unwrap();
        let cols: Vec<&str> = stdout_s
            .lines()
            .nth(1)
            .unwrap()
            .split('\t')
            .collect();
        assert_eq!(cols[3].parse::<u64>().unwrap(), expected_num);
        assert_eq!(cols[4].parse::<u64>().unwrap(), expected_sum);

        let mut c_fx = Command::new(bin_path());
        c_fx.env("SEQKIT_GZ_TRACE", "1")
            .args(["fx2tab", "-j", threads, good_bgz.to_str().unwrap()]);
        let fx = run_with_timeout(c_fx, Duration::from_secs(15));
        assert!(fx.status.success());
        assert!(String::from_utf8_lossy(&fx.stderr).contains(expected_trace));
        assert_eq!(fx.stdout, expected_fx);
    }

    // Corrupt first (0), second (1), middle, and final BGZF blocks under parallel load (-j 8).
    let n_blks = raw_blocks.len();
    for (label, bad_idx) in [
        ("first", 0usize),
        ("second", 1usize),
        ("middle", n_blks / 2),
        ("final", n_blks - 1),
    ] {
        let bad_path = dir.join(format!("corrupt_{}.bgz", label));
        {
            let mut f = fs::File::create(&bad_path).unwrap();
            for (i, b) in raw_blocks.iter().enumerate() {
                if i == bad_idx {
                    let mut c = b.clone();
                    let crc_off = c.len() - 6;
                    c[crc_off] ^= 0xFF;
                    f.write_all(&c).unwrap();
                } else {
                    f.write_all(b).unwrap();
                }
            }
            f.write_all(&eof_block).unwrap();
        }
        for cmd in ["stats", "fx2tab"] {
            for iter in 0..5 {
                let mut c = Command::new(bin_path());
                c.env("SEQKIT_GZ_TRACE", "1")
                    .args([cmd, "-j", "8", bad_path.to_str().unwrap()]);
                let out = run_with_timeout(c, Duration::from_secs(15));
                assert!(
                    !out.status.success(),
                    "corrupt BGZF {} block {} iter {} silently succeeded!",
                    label,
                    cmd,
                    iter
                );
                assert!(
                    String::from_utf8_lossy(&out.stderr).contains("fastgz_reader=parallel_bgzf"),
                    "expected parallel_bgzf on {} {} iter {}",
                    label,
                    cmd,
                    iter
                );
            }
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn named_fifo_process_substitution_and_fragmented_stdin_no_hang_no_prefix_loss() {
    let dir = temp_dir("fifo_procsub");

    let fasta_raw = b">seq1 desc\nACGTACGT\nTTAA\n>seq2\nGGGGCCCC\n".to_vec();
    let fasta_recs = ref_parse_fasta(&fasta_raw);
    let expected_fasta_fx = ref_fx2tab(&fasta_recs, false);
    let mut fasta_gz = Vec::new();
    {
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&fasta_raw).unwrap();
        fasta_gz.extend_from_slice(&enc.finish().unwrap());
    }

    // FASTQ payload to exercise fallback from FASTA probing on non-seekable FIFOs!
    let fastq_raw = b"@r1\nACGTACGT\n+\nIIIIIIII\n@r2\nGGGG\n+\nHHHH\n".to_vec();
    let expected_fastq_fx = b"r1\tACGTACGT\tIIIIIIII\nr2\tGGGG\tHHHH\n".to_vec();
    let mut fastq_gz = Vec::new();
    {
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&fastq_raw).unwrap();
        fastq_gz.extend_from_slice(&enc.finish().unwrap());
    }

    let test_one_writer_fifo = |name: &str,
                                payload: &[u8],
                                expected_fmt: &str,
                                expected_num: u64,
                                expected_sum: u64,
                                expected_fx: &[u8],
                                extra_env: Option<(&str, &str)>| {
        for threads in ["1", "4"] {
            for cmd in ["stats", "fx2tab"] {
                let fifo = dir.join(format!("{}_{}_{}.fifo", name, cmd, threads));
                let _ = fs::remove_file(&fifo);
                let mk = Command::new("mkfifo").arg(&fifo).status().unwrap();
                assert!(mk.success(), "mkfifo failed");

                let fifo_w = fifo.clone();
                let data_w = payload.to_vec();
                // Single one-shot writer thread: if consumer double-opens, writer exits on EPIPE
                // and second open hangs forever (caught by timeout!).
                let writer = thread::spawn(move || {
                    let mut f = fs::OpenOptions::new().write(true).open(&fifo_w).unwrap();
                    // Write first byte separately to also exercise fragmented FIFO reads.
                    if !data_w.is_empty() {
                        f.write_all(&data_w[..1]).unwrap();
                        f.flush().unwrap();
                        thread::sleep(Duration::from_millis(5));
                        f.write_all(&data_w[1..]).unwrap();
                    }
                    f.flush().unwrap();
                });

                let mut c = Command::new(bin_path());
                if let Some((k, v)) = extra_env {
                    c.env(k, v);
                }
                if cmd == "stats" {
                    c.args(["stats", "-T", "-j", threads, fifo.to_str().unwrap()]);
                } else {
                    c.args(["fx2tab", "-j", threads, fifo.to_str().unwrap()]);
                }
                let out = run_with_timeout(c, Duration::from_secs(10));
                writer.join().unwrap();
                assert!(
                    out.status.success(),
                    "FIFO {} {} -j {} failed: {}",
                    name,
                    cmd,
                    threads,
                    String::from_utf8_lossy(&out.stderr)
                );
                if cmd == "stats" {
                    let s = String::from_utf8(out.stdout).unwrap();
                    let cols: Vec<&str> = s.lines().nth(1).unwrap().split('\t').collect();
                    assert_eq!(cols[1], expected_fmt, "FIFO {} fmt", name);
                    assert_eq!(cols[3].parse::<u64>().unwrap(), expected_num, "FIFO {} num", name);
                    assert_eq!(cols[4].parse::<u64>().unwrap(), expected_sum, "FIFO {} sum", name);
                } else {
                    assert_eq!(out.stdout, expected_fx, "FIFO {} fx2tab -j {}", name, threads);
                }
            }
        }
    };

    test_one_writer_fifo("plain_fa", &fasta_raw, "FASTA", 2, 20, &expected_fasta_fx, None);
    test_one_writer_fifo("gz_fa", &fasta_gz, "FASTA", 2, 20, &expected_fasta_fx, None);
    test_one_writer_fifo(
        "gz_fa_flate2",
        &fasta_gz,
        "FASTA",
        2,
        20,
        &expected_fasta_fx,
        Some(("SEQKIT_GZ_BACKEND", "flate2")),
    );
    test_one_writer_fifo("plain_fq", &fastq_raw, "FASTQ", 2, 12, &expected_fastq_fx, None);
    test_one_writer_fifo("gz_fq", &fastq_gz, "FASTQ", 2, 12, &expected_fastq_fx, None);

    // Bash process substitution `<(...)` for plain and gzip, FASTA and FASTQ!
    let bin_str = bin_path().to_string_lossy().into_owned();
    for (label, bash_cmd, expected_fx) in [
        (
            "procsub_plain_fa",
            format!("'{}' fx2tab -j 4 <(printf '>seq1 desc\\nACGTACGT\\nTTAA\\n>seq2\\nGGGGCCCC\\n')", bin_str),
            expected_fasta_fx.clone(),
        ),
        (
            "procsub_gz_fa",
            format!("'{}' fx2tab -j 4 <(printf '>seq1 desc\\nACGTACGT\\nTTAA\\n>seq2\\nGGGGCCCC\\n' | gzip -c)", bin_str),
            expected_fasta_fx.clone(),
        ),
        (
            "procsub_gz_fq",
            format!("'{}' fx2tab -j 1 <(printf '@r1\\nACGTACGT\\n+\\nIIIIIIII\\n@r2\\nGGGG\\n+\\nHHHH\\n' | gzip -c)", bin_str),
            expected_fastq_fx.clone(),
        ),
    ] {
        let mut c = Command::new("bash");
        c.args(["-c", &bash_cmd]);
        let out = run_with_timeout(c, Duration::from_secs(10));
        assert!(
            out.status.success(),
            "{} failed: {}",
            label,
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(out.stdout, expected_fx, "{} stdout mismatch", label);
    }

    // Fragmented stdin: write 1 byte at a time across magic boundary for both plain & gzip.
    for (label, payload, expected_fx) in [
        ("frag_stdin_plain", &fasta_raw, &expected_fasta_fx),
        ("frag_stdin_gz", &fasta_gz, &expected_fasta_fx),
        ("frag_stdin_gz_fq", &fastq_gz, &expected_fastq_fx),
    ] {
        let mut child = Command::new(bin_path())
            .args(["fx2tab", "-j", "4"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut sin = child.stdin.take().unwrap();
        let data = payload.clone();
        let w = thread::spawn(move || {
            for (i, b) in data.iter().enumerate() {
                sin.write_all(&[*b]).unwrap();
                sin.flush().unwrap();
                if i < 4 {
                    thread::sleep(Duration::from_millis(5));
                }
            }
        });
        let out = child.wait_with_output().unwrap();
        w.join().unwrap();
        assert!(
            out.status.success(),
            "{} failed: {}",
            label,
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(&out.stdout, expected_fx, "{} mismatch", label);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn fastgz_high_ratio_compressible_multimember_parity() {
    let dir = temp_dir("fastgz_high_ratio");
    // 6 members each inflating to ~4 MiB of highly repetitive FASTA (high compression ratio!)
    // so total inflated is ~24 MiB while compressed is ~160 KiB (> 128 KiB parallel threshold).
    let mut member_raw = Vec::with_capacity(4 * 1024 * 1024);
    for i in 0..4000usize {
        member_raw.extend_from_slice(format!(">rep_{}\n", i).as_bytes());
        for _ in 0..16 {
            member_raw.extend_from_slice(b"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA\n");
        }
    }
    let mut concat_gz = Vec::new();
    let mut expected_num = 0u64;
    let mut expected_sum = 0u64;
    for m in 0..6usize {
        let mut enc = GzEncoder::new(Vec::new(), Compression::best());
        // Include a unique header salt per member so each member compresses to ~25-35 KiB.
        let mut salt = Vec::with_capacity(member_raw.len() + 64 * 1024);
        salt.extend_from_slice(&member_raw);
        let mut state: u64 = 0x123456789abcdef0u64.wrapping_add(m as u64 * 997);
        salt.extend_from_slice(format!(">salt_{}\n", m).as_bytes());
        let alpha = b"ACGT";
        for _ in 0..40_000 {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let x = state.wrapping_mul(0x2545F4914F6CDD1D);
            salt.push(alpha[(x as usize) & 3]);
        }
        salt.push(b'\n');
        enc.write_all(&salt).unwrap();
        concat_gz.extend_from_slice(&enc.finish().unwrap());
        expected_num += 4001;
        expected_sum += 4000 * 16 * 60 + 40_000;
    }
    assert!(concat_gz.len() >= 128 * 1024);

    let path = dir.join("high_ratio_mm.fa.gz");
    fs::write(&path, &concat_gz).unwrap();

    let mut c = Command::new(bin_path());
    c.env("SEQKIT_GZ_TRACE", "1")
        .args(["stats", "-T", "-j", "8", path.to_str().unwrap()]);
    let st = run_with_timeout(c, Duration::from_secs(20));
    assert!(st.status.success(), "high_ratio stats failed: {}", String::from_utf8_lossy(&st.stderr));
    assert!(
        String::from_utf8_lossy(&st.stderr).contains("fastgz_reader=parallel_multimember"),
        "expected parallel_multimember, got: {}",
        String::from_utf8_lossy(&st.stderr)
    );
    let stdout_s = String::from_utf8(st.stdout).unwrap();
    let cols: Vec<&str> = stdout_s
        .lines()
        .nth(1)
        .unwrap()
        .split('\t')
        .collect();
    assert_eq!(cols[3].parse::<u64>().unwrap(), expected_num);
    assert_eq!(cols[4].parse::<u64>().unwrap(), expected_sum);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn stdin_trailing_corrupt_bytes_and_corrupt_member_fail_closed() {
    let payload = b">s1\nACGTACGT\n";
    let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
    enc.write_all(payload).unwrap();
    let valid_gz = enc.finish().unwrap();

    // 1. Valid gzip member followed by trailing non-gzip garbage bytes on stdin.
    let mut trailing_garbage = valid_gz.clone();
    trailing_garbage.extend_from_slice(b"NOT_GZIP_GARBAGE_BYTES");

    // 2. Valid gzip member followed by a second gzip member with corrupted CRC-32 on stdin.
    let mut trailing_corrupt_member = valid_gz.clone();
    let mut bad_member = valid_gz.clone();
    let idx = bad_member.len() - 6;
    bad_member[idx] ^= 0xFF;
    trailing_corrupt_member.extend_from_slice(&bad_member);

    // 3. Valid gzip member followed by a truncated second gzip member on stdin.
    let mut trailing_trunc_member = valid_gz.clone();
    trailing_trunc_member.extend_from_slice(&valid_gz[..valid_gz.len() - 6]);

    for (label, stream) in [
        ("trailing_garbage", &trailing_garbage),
        ("trailing_corrupt_member", &trailing_corrupt_member),
        ("trailing_trunc_member", &trailing_trunc_member),
    ] {
        for cmd in ["stats", "fx2tab"] {
            let mut child = Command::new(bin_path())
                .args([cmd, "-j", "4"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            let mut sin = child.stdin.take().unwrap();
            let data = stream.clone();
            let w = thread::spawn(move || {
                let _ = sin.write_all(&data);
            });
            let out = child.wait_with_output().unwrap();
            w.join().unwrap();
            assert!(
                !out.status.success(),
                "stdin {} {} MUST fail closed with non-zero exit!",
                label,
                cmd
            );
        }
    }
}

#[cfg(unix)]
#[test]
fn sigpipe_exits_cleanly_matching_stock_seqkit_without_stderr_error() {
    let dir = temp_dir("sigpipe_parity");
    let raw = build_synthetic_corpus(false, true);
    let gz_path = dir.join("sigpipe.fa.gz");
    {
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&raw).unwrap();
        fs::write(&gz_path, enc.finish().unwrap()).unwrap();
    }

    let bin_str = bin_path().to_string_lossy().into_owned();
    let script = format!(
        "set -o pipefail; '{}' fx2tab -j 4 '{}' | head -n 5 >/dev/null",
        bin_str,
        gz_path.to_str().unwrap()
    );
    let mut c = Command::new("bash");
    c.args(["-c", &script]);
    let out = run_with_timeout(c, Duration::from_secs(10));
    assert_eq!(
        out.status.code(),
        Some(141),
        "expected SIGPIPE exit 141 under pipefail (matching stock seqkit), got {:?}, stderr={}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.stderr.is_empty(),
        "expected empty stderr on SIGPIPE, got: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn fastgz_mixed_bgzf_and_ordinary_gzip_over_128k_matches_1t() {
    let dir = temp_dir("mixed_bgzf_gzip");
    let mut mixed = Vec::new();
    for i in 0..6 {
        let mut p = Vec::new();
        p.extend_from_slice(format!(">bgzf_{}\n", i).as_bytes());
        for j in 0..500 {
            let b = b"ACGTN"[(i * 7 + j * 13) % 5];
            p.extend_from_slice(&[b; 50]);
            p.push(b'\n');
        }
        mixed.extend_from_slice(&make_bgzf_block(&p));
    }
    for m in 0..2 {
        let mut p = Vec::new();
        let mut state: u64 = 0x9e3779b97f4a7c15u64 ^ (m as u64 + 1);
        p.extend_from_slice(format!(">plain_gz_{}\n", m).as_bytes());
        for _ in 0..220_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            p.push(b"ACGT"[(state & 3) as usize]);
        }
        p.push(b'\n');
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&p).unwrap();
        mixed.extend_from_slice(&enc.finish().unwrap());
    }
    mixed.extend_from_slice(&make_bgzf_block(b">tail_bgzf\nTTTTCCCCAAAAGGGG\n"));
    mixed.extend_from_slice(&make_bgzf_block(b""));
    assert!(mixed.len() > 128 * 1024);

    let fpath = dir.join("mixed.fa.gz");
    fs::write(&fpath, &mixed).unwrap();

    for cmd in ["stats", "fx2tab"] {
        let mut c1 = Command::new(bin_path());
        c1.args([cmd, "-j", "1", fpath.to_str().unwrap()]);
        let o1 = run_with_timeout(c1, Duration::from_secs(20));
        assert!(o1.status.success(), "1t {} failed: {}", cmd, String::from_utf8_lossy(&o1.stderr));

        let mut c4 = Command::new(bin_path());
        c4.args([cmd, "-j", "4", fpath.to_str().unwrap()]);
        let o4 = run_with_timeout(c4, Duration::from_secs(20));
        assert!(
            o4.status.success(),
            "4t {} MUST handle mixed BGZF+gzip >128 KiB cleanly, stderr={}",
            cmd,
            String::from_utf8_lossy(&o4.stderr)
        );
        assert_eq!(o1.stdout, o4.stdout, "4t {} output must match 1t byte-for-byte", cmd);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn fastgz_multimember_early_inprocess_drop_never_deadlocks() {
    let dir = temp_dir("early_drop_deadlock");
    let mut mm = Vec::new();
    let mut big_member = Vec::new();
    for i in 0..40_000 {
        big_member.extend_from_slice(format!(">big_{}\n", i).as_bytes());
        big_member.extend_from_slice(b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT\n");
    }
    assert!(big_member.len() > 3 * 1024 * 1024);
    for _ in 0..4 {
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&big_member).unwrap();
        mm.extend_from_slice(&enc.finish().unwrap());
    }
    assert!(mm.len() > 128 * 1024);
    let fpath = dir.join("early_drop_mm.fa.gz");
    fs::write(&fpath, &mm).unwrap();

    for _ in 0..3 {
        let mut c = Command::new(bin_path());
        c.args(["sample", "-n", "1", "-j", "4", fpath.to_str().unwrap()]);
        let out = run_with_timeout(c, Duration::from_secs(10));
        assert!(
            out.status.success(),
            "early in-process drop on multi-member >3MiB front member failed/hung: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(!out.stdout.is_empty());
    }

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn fx2tab_large_single_record_streams_exact_at_1t_and_4t() {
    let dir = temp_dir("fx2tab_large_single_rec");
    let mut raw = Vec::with_capacity(18 * 1024 * 1024);
    raw.extend_from_slice(b">chr1_huge_single_record\n");
    let line = b"ACGTACGTNNACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTAC\n";
    for _ in 0..210_000 {
        raw.extend_from_slice(line);
    }
    let fa_path = dir.join("chr1.fa");
    fs::write(&fa_path, &raw).unwrap();

    let mut c1 = Command::new(bin_path());
    c1.args(["fx2tab", "-j", "1", fa_path.to_str().unwrap()]);
    let o1 = run_with_timeout(c1, Duration::from_secs(20));
    assert!(o1.status.success(), "1t fx2tab failed: {}", String::from_utf8_lossy(&o1.stderr));

    let mut c4 = Command::new(bin_path());
    c4.args(["fx2tab", "-j", "4", fa_path.to_str().unwrap()]);
    let o4 = run_with_timeout(c4, Duration::from_secs(20));
    assert!(o4.status.success(), "4t fx2tab failed: {}", String::from_utf8_lossy(&o4.stderr));
    assert_eq!(o1.stdout.len(), o4.stdout.len());
    assert_eq!(o1.stdout, o4.stdout, "4t streaming fx2tab must match 1t byte-for-byte on >16 MiB single record");

    // Regression for Carbon P0: plain regular FASTA >= 1 MiB with no `\n>` before EOF MUST NOT
    // spin forever in `compute_fasta_file_slices` at `stats -j 4`, and must match `stats -j 1`.
    let mut s1 = Command::new(bin_path());
    s1.args(["stats", "-j", "1", fa_path.to_str().unwrap()]);
    let so1 = run_with_timeout(s1, Duration::from_secs(10));
    assert!(so1.status.success(), "1t stats on >16 MiB single record failed: {}", String::from_utf8_lossy(&so1.stderr));

    let mut s4 = Command::new(bin_path());
    s4.args(["stats", "-j", "4", fa_path.to_str().unwrap()]);
    let so4 = run_with_timeout(s4, Duration::from_secs(10));
    assert!(so4.status.success(), "4t stats on >16 MiB single record failed/hung: {}", String::from_utf8_lossy(&so4.stderr));
    assert_eq!(so1.stdout, so4.stdout, "4t stats must match 1t byte-for-byte on >16 MiB single record");

    // Multi-file simple streaming fx2tab across 2 large single-record FASTAs (Astra P1)
    let fa_path2 = dir.join("chr2.fa");
    fs::write(&fa_path2, &raw).unwrap();
    let mut m1 = Command::new(bin_path());
    m1.args(["fx2tab", "-j", "1", fa_path.to_str().unwrap(), fa_path2.to_str().unwrap()]);
    let mo1 = run_with_timeout(m1, Duration::from_secs(20));
    assert!(mo1.status.success(), "1t 2-file fx2tab failed: {}", String::from_utf8_lossy(&mo1.stderr));
    let mut m4 = Command::new(bin_path());
    m4.args(["fx2tab", "-j", "4", fa_path.to_str().unwrap(), fa_path2.to_str().unwrap()]);
    let mo4 = run_with_timeout(m4, Duration::from_secs(20));
    assert!(mo4.status.success(), "4t 2-file fx2tab failed: {}", String::from_utf8_lossy(&mo4.stderr));
    assert_eq!(mo1.stdout.len(), o1.stdout.len() * 2);
    assert_eq!(mo1.stdout, mo4.stdout, "4t 2-file streaming fx2tab must match 1t byte-for-byte");

    let _ = fs::remove_dir_all(&dir);
}
