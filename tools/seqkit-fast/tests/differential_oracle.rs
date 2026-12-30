use flate2::write::GzEncoder;
use flate2::Compression;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;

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
    // Mix of short, exact 32B/60B/64B boundaries, multi-line wrapped, empty-seq, long headers,
    // blank lines between records, and sequences > 1 MiB chunk boundaries.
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
            format!(">sp|P{:05}|LONG_HEADER_{}_with_spaces_and_extra_description_field_{}", idx, idx, "X".repeat(idx % 95))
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
            let step = if wrap == 0 { seq_len - produced } else { wrap.min(seq_len - produced) };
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
fn fastgz_concatenated_multimember_and_corrupt_truncated_gz_gates() {
    let dir = temp_dir("fastgz_edge");
    // Build a >256 KiB concatenated multi-member gzip file (cat a.gz b.gz c.gz) so parallel
    // multi-member scan triggers at -j 4 and single-stream triggers at -j 1.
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
    // Split into 4 independent gzip members concatenated back-to-back
    for chunk in full_raw.chunks(full_raw.len() / 4 + 1) {
        concat_gz.extend_from_slice(&compress_one(chunk));
    }
    let multi_path = dir.join("concat_multi.fa.gz");
    fs::write(&multi_path, &concat_gz).unwrap();

    for threads in ["1", "4"] {
        let st = Command::new(bin_path())
            .args(["stats", "-T", "-j", threads, multi_path.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(st.status.success(), "multi-member stats -j {} failed: {}", threads, String::from_utf8_lossy(&st.stderr));
        let row = String::from_utf8(st.stdout).unwrap();
        let cols: Vec<&str> = row.lines().nth(1).unwrap().split('\t').collect();
        assert_eq!(cols[3].parse::<u64>().unwrap(), expected_num);
        assert_eq!(cols[4].parse::<u64>().unwrap(), expected_sum);

        let fx = Command::new(bin_path())
            .args(["fx2tab", "-j", threads, multi_path.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(fx.status.success(), "multi-member fx2tab -j {} failed: {}", threads, String::from_utf8_lossy(&fx.stderr));
        assert_eq!(fx.stdout, expected_fx, "concat multi-member fx2tab mismatch at -j {}", threads);
    }

    // Truncated .gz (chop off trailer + last 128 bytes of member) MUST exit non-zero
    let trunc_path = dir.join("truncated.fa.gz");
    fs::write(&trunc_path, &concat_gz[..concat_gz.len() - 128]).unwrap();

    // Corrupted .gz (flip CRC/payload bytes inside last member) MUST exit non-zero
    let mut corrupt = concat_gz.clone();
    let idx = corrupt.len() - 3;
    corrupt[idx] ^= 0xFF;
    let corrupt_path = dir.join("corrupt_crc.fa.gz");
    fs::write(&corrupt_path, &corrupt).unwrap();

    for bad_path in [&trunc_path, &corrupt_path] {
        for threads in ["1", "4"] {
            for cmd in ["stats", "fx2tab"] {
                let out = Command::new(bin_path())
                    .args([cmd, "-j", threads, bad_path.to_str().unwrap()])
                    .output()
                    .unwrap();
                assert!(
                    !out.status.success(),
                    "expected non-zero exit for {:?} {} -j {} (never silent partial success!)",
                    bad_path, cmd, threads
                );
            }
        }
    }

    let _ = fs::remove_dir_all(&dir);
}
