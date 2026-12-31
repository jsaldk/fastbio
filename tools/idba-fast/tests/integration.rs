use idba_fast::dbg::{count_edges_cpu, run_idba_ud, IdbaConfig};
use idba_fast::cli::DeviceMode;
use idba_fast::kmer::Kmer;
use idba_fast::seqio::{self, ReadLib};
use idba_fast::simd;

#[test]
fn test_simd_encode_and_revcomp_parity() {
    let alphabet = b"ACGTNacgtuRYSWKMBDHV0123456789@#!";
    for &len in &[0usize, 1, 7, 15, 31, 32, 33, 63, 64, 65, 127, 199, 513] {
        let mut src = Vec::with_capacity(len);
        for i in 0..len {
            src.push(alphabet[(i * 7 + 3) % alphabet.len()]);
        }

        simd::set_mode("scalar").unwrap();
        let enc_s = simd::encode_2bit(&src);
        let rc_s = simd::revcomp_2bit(&enc_s);

        let det = simd::detected_mode();
        if det >= simd::SIMD_AVX2 {
            simd::set_mode("avx2").unwrap();
            let enc_a2 = simd::encode_2bit(&src);
            let rc_a2 = simd::revcomp_2bit(&enc_a2);
            assert_eq!(enc_s, enc_a2, "encode avx2 mismatch at len={}", len);
            assert_eq!(rc_s, rc_a2, "revcomp avx2 mismatch at len={}", len);
        }
        if det >= simd::SIMD_AVX512 {
            simd::set_mode("avx512").unwrap();
            let enc_a5 = simd::encode_2bit(&src);
            let rc_a5 = simd::revcomp_2bit(&enc_a5);
            assert_eq!(enc_s, enc_a5, "encode avx512 mismatch at len={}", len);
            assert_eq!(rc_s, rc_a5, "revcomp avx512 mismatch at len={}", len);
        }
        simd::set_mode("auto").unwrap();
    }
}

#[test]
fn test_kmer_roundtrip_and_edges() {
    for &k in &[11usize, 20, 31, 32, 40, 63, 64, 80, 100] {
        let ek = k + 1;
        let seq: Vec<u8> = (0..ek).map(|i| ((i * 3 + 1) & 3) as u8).collect();
        let km = Kmer::from_2bit_msb_first(&seq).unwrap();
        assert_eq!(km.to_2bit_vec(ek), seq);

        let rc = km.revcomp(ek);
        assert_eq!(rc.revcomp(ek), km);

        let pref = km.edge_prefix();
        let suff = km.edge_suffix(k);
        assert_eq!(pref.to_2bit_vec(k), seq[..k]);
        assert_eq!(suff.to_2bit_vec(k), seq[1..]);

        let mut fwd = Kmer::zero();
        let mut rrc = Kmer::zero();
        for &b in &seq {
            fwd = fwd.push_right_masked(b, ek);
            rrc = rrc.push_left_masked(3 - b, ek);
        }
        assert_eq!(fwd, km);
        assert_eq!(rrc, rc);
    }
}

#[test]
fn test_edge_count_matches_single_and_multi_thread() {
    let mut lib = ReadLib::new();
    let seq = b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT";
    for _ in 0..5000 {
        lib.push_ascii(seq);
    }
    for &k in &[20usize, 40, 80] {
        let e1 = count_edges_cpu(&lib, &[], k, 2, 1);
        let e4 = count_edges_cpu(&lib, &[], k, 2, 4);
        assert!(!e1.is_empty());
        assert_eq!(e1, e4, "edge count mismatch at k={}", k);
    }
}

#[test]
fn test_fq2fa_merge_filter_and_assembly_determinism() {
    let base = std::env::temp_dir().join(format!("idba_fast_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    // Build a deterministic 2000 bp reference and tile 100 bp reads across it.
    let mut ref_seq = Vec::with_capacity(2000);
    let mut state = 0x123456789ABCDEF0u64;
    for _ in 0..2000 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let b = b"ACGT"[((state >> 32) & 3) as usize];
        ref_seq.push(b);
    }

    let r1 = base.join("r1.fq");
    let r2 = base.join("r2.fq");
    let merged = base.join("merged.fa");
    let mut s1 = String::new();
    let mut s2 = String::new();
    let qual = "I".repeat(100);
    for (i, pos) in (0..(ref_seq.len() - 100)).step_by(10).enumerate() {
        let read = std::str::from_utf8(&ref_seq[pos..pos + 100]).unwrap();
        s1.push_str(&format!("@r{}/1\n{}\n+\n{}\n", i, read, qual));
        s2.push_str(&format!("@r{}/2\n{}\n+\n{}\n", i, read, qual));
    }
    // Add one N-read pair to verify --filter drops both mates.
    s1.push_str(&format!("@bad/1\n{}N\n+\n{}\n", &"A".repeat(99), qual));
    s2.push_str(&format!("@bad/2\n{}\n+\n{}\n", &"C".repeat(100), qual));
    std::fs::write(&r1, s1).unwrap();
    std::fs::write(&r2, s2).unwrap();

    seqio::run_fq2fa(
        true,
        false,
        true,
        &[r1.to_string_lossy().into(), r2.to_string_lossy().into()],
        merged.to_str().unwrap(),
    )
    .unwrap();
    let fa_text = std::fs::read_to_string(&merged).unwrap();
    assert!(!fa_text.contains("@bad"), "filter should drop N read pair");

    let out1 = base.join("out1");
    let out4 = base.join("out4");
    for (out, t) in [(&out1, 1usize), (&out4, 4usize)] {
        run_idba_ud(&IdbaConfig {
            read_path: merged.to_string_lossy().into(),
            long_read_path: None,
            out_dir: out.to_string_lossy().into(),
            mink: 20,
            maxk: 60,
            step: 20,
            min_count: 2,
            min_support: 1,
            seed_kmer: 30,
            min_contig: 200,
            similar: 0.95,
            min_pairs: 3,
            no_bubble: false,
            no_coverage: false,
            num_threads: t,
            device: DeviceMode::Cpu,
        })
        .unwrap();
    }

    let c1 = std::fs::read_to_string(out1.join("contig.fa")).unwrap();
    let c4 = std::fs::read_to_string(out4.join("contig.fa")).unwrap();
    assert_eq!(c1, c4, "1t vs 4t assembly must be bit-exact");
    assert!(c1.contains(">contig-60_0"), "expected >contig-60_0 header");
    assert!(out1.join("scaffold.fa").exists(), "expected scaffold.fa");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn test_fail_closed_cli() {
    let rc = idba_fast::run_cli(&["idba_ud".into(), "--bogus-flag".into()]);
    assert_ne!(rc, 0);
    let rc2 = idba_fast::run_cli(&["idba_ud".into(), "-r".into(), "/nonexistent/file.fa".into()]);
    assert_ne!(rc2, 0);
    let rc3 = idba_fast::run_cli(&[
        "idba_ud".into(),
        "-r".into(),
        "x.fa".into(),
        "--mink".into(),
        "80".into(),
        "--maxk".into(),
        "40".into(),
    ]);
    assert_ne!(rc3, 0);
}

#[test]
fn test_multik_k81_kmer3_and_error_reads_determinism() {
    let base = std::env::temp_dir().join(format!("idba_fast_k81_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    let bases = b"ACGT";
    let mut state = 0xDEAD_BEEF_1357_2468u64;
    let mut next_u64 = || -> u64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        state
    };
    let mut ref_seq = Vec::with_capacity(4000);
    for _ in 0..4000 {
        ref_seq.push(bases[((next_u64() >> 32) & 3) as usize]);
    }
    let comp = |b: u8| match b {
        b'A' => b'T',
        b'C' => b'G',
        b'G' => b'C',
        _ => b'A',
    };

    let fa_path = base.join("pe.fa");
    let mut fa = String::new();
    let read_len = 125usize;
    let ins = 350usize;
    // Generate enough bases (>200k) to exercise the 2-pass SeenFilter + Kmer3 (k=81) path.
    let n_pairs = 1000usize;
    for i in 0..n_pairs {
        let pos = (next_u64() as usize) % (ref_seq.len() - ins);
        let mut r1 = ref_seq[pos..pos + read_len].to_vec();
        let mut r2: Vec<u8> = ref_seq[pos + ins - read_len..pos + ins]
            .iter()
            .rev()
            .map(|&b| comp(b))
            .collect();
        for r in [&mut r1, &mut r2] {
            for b in r.iter_mut() {
                if (next_u64() % 500) == 0 {
                    let cur = match *b {
                        b'A' => 0usize,
                        b'C' => 1,
                        b'G' => 2,
                        _ => 3,
                    };
                    *b = bases[(cur + 1 + ((next_u64() >> 16) as usize % 3)) & 3];
                }
            }
        }
        fa.push_str(&format!(
            ">r{}/1\n{}\n>r{}/2\n{}\n",
            i,
            std::str::from_utf8(&r1).unwrap(),
            i,
            std::str::from_utf8(&r2).unwrap()
        ));
    }
    std::fs::write(&fa_path, fa).unwrap();

    let out1 = base.join("out1");
    let out4 = base.join("out4");
    for (out, t) in [(&out1, 1usize), (&out4, 4usize)] {
        run_idba_ud(&IdbaConfig {
            read_path: fa_path.to_string_lossy().into(),
            long_read_path: None,
            out_dir: out.to_string_lossy().into(),
            mink: 21,
            maxk: 81,
            step: 20,
            min_count: 2,
            min_support: 1,
            seed_kmer: 30,
            min_contig: 200,
            similar: 0.95,
            min_pairs: 3,
            no_bubble: false,
            no_coverage: false,
            num_threads: t,
            device: DeviceMode::Cpu,
        })
        .unwrap();
    }

    let c1 = std::fs::read_to_string(out1.join("contig.fa")).unwrap();
    let c4 = std::fs::read_to_string(out4.join("contig.fa")).unwrap();
    let s1 = std::fs::read_to_string(out1.join("scaffold.fa")).unwrap();
    let s4 = std::fs::read_to_string(out4.join("scaffold.fa")).unwrap();
    assert_eq!(c1, c4, "1t vs 4t k=21..81 contigs must be bit-exact");
    assert_eq!(s1, s4, "1t vs 4t k=21..81 scaffolds must be bit-exact");
    let max_len = c1
        .lines()
        .filter(|l| !l.starts_with('>'))
        .map(|l| l.len())
        .max()
        .unwrap_or(0);
    assert!(
        max_len >= 3800,
        "expected >= 3800 bp contig on 4kb error-PE genome at k=21..81, got {}",
        max_len
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[cfg(unix)]
#[test]
fn test_paired_fifo_merge_and_split_magic_gzip_fifo() {
    use std::io::Write;
    use std::process::Command;
    use std::sync::mpsc;
    use std::time::Duration;

    fn make_stored_gzip(payload: &[u8]) -> Vec<u8> {
        assert!(payload.len() < 65535);
        let mut crc: u32 = 0xFFFF_FFFF;
        for &b in payload {
            crc ^= b as u32;
            for _ in 0..8 {
                crc = if (crc & 1) != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
            }
        }
        crc ^= 0xFFFF_FFFF;
        let len = payload.len() as u16;
        let mut gz = Vec::with_capacity(10 + 5 + payload.len() + 8);
        gz.extend_from_slice(&[0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 255]);
        gz.push(0x01); // BFINAL=1, BTYPE=00 (stored)
        gz.extend_from_slice(&len.to_le_bytes());
        gz.extend_from_slice(&(!len).to_le_bytes());
        gz.extend_from_slice(payload);
        gz.extend_from_slice(&crc.to_le_bytes());
        gz.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        gz
    }

    let base = std::env::temp_dir().join(format!("idba_fast_fifo_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    // 1. Paired single-producer FIFO fq2fa --merge (opens BOTH write ends before writing).
    let fifo1 = base.join("r1.fq.fifo");
    let fifo2 = base.join("r2.fq.fifo");
    let out_fa = base.join("merged_fifo.fa");
    assert!(Command::new("mkfifo").arg(&fifo1).status().unwrap().success());
    assert!(Command::new("mkfifo").arg(&fifo2).status().unwrap().success());

    let fq1 = b"@p1/1\nACGTACGTACGTACGTACGT\n+\nIIIIIIIIIIIIIIIIIIII\n";
    let fq2 = b"@p1/2\nTGCATGCATGCATGCATGCA\n+\nIIIIIIIIIIIIIIIIIIII\n";
    let f1_w = fifo1.clone();
    let f2_w = fifo2.clone();
    let prod = std::thread::spawn(move || {
        // Producer opens BOTH R1 and R2 before writing a single byte to either:
        // opening R1 and blocking in fill_buf() before opening R2 would deadlock.
        let mut w1 = std::fs::OpenOptions::new().write(true).open(&f1_w).unwrap();
        let mut w2 = std::fs::OpenOptions::new().write(true).open(&f2_w).unwrap();
        w1.write_all(fq1).unwrap();
        w2.write_all(fq2).unwrap();
    });

    let (tx, rx) = mpsc::channel();
    let p1s = fifo1.to_string_lossy().into_owned();
    let p2s = fifo2.to_string_lossy().into_owned();
    let out_s = out_fa.to_string_lossy().into_owned();
    let cons = std::thread::spawn(move || {
        let res = seqio::run_fq2fa(true, false, false, &[p1s, p2s], &out_s);
        let _ = tx.send(res);
    });
    let res = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("paired single-producer FIFO fq2fa --merge deadlocked");
    res.unwrap();
    prod.join().unwrap();
    cons.join().unwrap();
    let got = std::fs::read_to_string(&out_fa).unwrap();
    assert_eq!(got, ">p1/1\nACGTACGTACGTACGTACGT\n>p1/2\nTGCATGCATGCATGCATGCA\n");

    // 2. Split-magic compressed FIFO: delivers byte 0x1f first, pauses, then sends 0x8b + payload.
    let gz_fifo = base.join("split_magic.fa.gz.fifo");
    assert!(Command::new("mkfifo").arg(&gz_fifo).status().unwrap().success());
    let fa_payload = b">s1\nACGTACGTACGTACGTACGTACGTACGTACGT\n>s2\nTTTTCCCCAAAAGGGGTTTTCCCCAAAAGGGG\n";
    let gz_bytes = make_stored_gzip(fa_payload);
    let gzf_w = gz_fifo.clone();
    let prod2 = std::thread::spawn(move || {
        let mut w = std::fs::OpenOptions::new().write(true).open(&gzf_w).unwrap();
        w.write_all(&gz_bytes[..1]).unwrap();
        w.flush().unwrap();
        std::thread::sleep(Duration::from_millis(25));
        w.write_all(&gz_bytes[1..]).unwrap();
        w.flush().unwrap();
    });
    let lib = seqio::load_reads_fastx(&gz_fifo).expect("split-magic gzip FIFO must inflate cleanly");
    prod2.join().unwrap();
    assert_eq!(lib.num_reads(), 2);
    assert_eq!(lib.read_slice(0).len(), 32);
    assert_eq!(lib.read_slice(1).len(), 32);

    // 3. Sequential >64 KiB compressed FIFO producer: writes >128 KiB gzipped R1 to completion
    //    and closes R1 BEFORE opening R2 (would deadlock if consumer opened R1 then R2 synchronously).
    let seq_f1 = base.join("seq_r1.fq.gz.fifo");
    let seq_f2 = base.join("seq_r2.fq.gz.fifo");
    let seq_out = base.join("seq_merged.fa");
    assert!(Command::new("mkfifo").arg(&seq_f1).status().unwrap().success());
    assert!(Command::new("mkfifo").arg(&seq_f2).status().unwrap().success());
    let mut big_fq1 = Vec::with_capacity(140_000);
    let mut big_fq2 = Vec::with_capacity(140_000);
    for idx in 0..1800usize {
        use std::fmt::Write as _;
        let mut s1 = String::new();
        let mut s2 = String::new();
        let _ = writeln!(s1, "@sr{idx}/1\nACGTACGTACGTACGTACGTACGTACGTACGT\n+\nIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII");
        let _ = writeln!(s2, "@sr{idx}/2\nTGCATGCATGCATGCATGCATGCATGCATGCA\n+\nIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII");
        big_fq1.extend_from_slice(s1.as_bytes());
        big_fq2.extend_from_slice(s2.as_bytes());
    }
    let make_multi_stored_gzip = |data: &[u8]| -> Vec<u8> {
        let mut out = Vec::with_capacity(data.len() + 256);
        for chunk in data.chunks(32_000) {
            out.extend_from_slice(&make_stored_gzip(chunk));
        }
        out
    };
    let gz1 = make_multi_stored_gzip(&big_fq1);
    let gz2 = make_multi_stored_gzip(&big_fq2);
    assert!(gz1.len() > 128 * 1024 && gz2.len() > 128 * 1024);

    let sf1_w = seq_f1.clone();
    let sf2_w = seq_f2.clone();
    let prod3 = std::thread::spawn(move || {
        {
            let mut w1 = std::fs::OpenOptions::new().write(true).open(&sf1_w).unwrap();
            w1.write_all(&gz1).unwrap();
            w1.flush().unwrap();
        }
        {
            let mut w2 = std::fs::OpenOptions::new().write(true).open(&sf2_w).unwrap();
            w2.write_all(&gz2).unwrap();
            w2.flush().unwrap();
        }
    });
    let (tx3, rx3) = mpsc::channel();
    let sp1 = seq_f1.to_string_lossy().into_owned();
    let sp2 = seq_f2.to_string_lossy().into_owned();
    let sout = seq_out.to_string_lossy().into_owned();
    let cons3 = std::thread::spawn(move || {
        let res = seqio::run_fq2fa(true, false, false, &[sp1, sp2], &sout);
        let _ = tx3.send(res);
    });
    rx3.recv_timeout(Duration::from_secs(5))
        .expect("sequential >64 KiB compressed FIFO fq2fa --merge deadlocked")
        .unwrap();
    prod3.join().unwrap();
    cons3.join().unwrap();
    let seq_text = std::fs::read_to_string(&seq_out).unwrap();
    assert_eq!(seq_text.lines().filter(|l| l.starts_with('>')).count(), 3600);

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn test_even_k_palindrome_deletion_and_determinism() {
    let base = std::env::temp_dir().join(format!("idba_fast_pal_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    // Embed an exact 20-bp palindrome ("AAAAAAAAAATTTTTTTTTT") inside a 500 bp contig
    // plus a low-coverage dead-end tip branching off the palindrome so tip clipping invokes
    // delete_node on a neighbor of an even-k palindromic unitig.
    let left = "CGTACGCTAGCTAGGCTAGCTAGCTAGCTAGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGC";
    let pal20 = "AAAAAAAAAATTTTTTTTTT";
    let right = "GCATGCCGTAGCTAGCATGCTAGCTAGCTAGCTAGCGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT";
    let full = format!("{}{}{}", left, pal20, right);
    let tip_read = format!("{}{}CCCCCCCCCCCCCCCCCCCC", &left[left.len() - 40..], pal20);

    let fa_path = base.join("pal.fa");
    let mut fa = String::new();
    for pos in (0..=full.len() - 80).step_by(5) {
        for rep in 0..8 {
            fa.push_str(&format!(">r_{}_{}\n{}\n", pos, rep, &full[pos..pos + 80]));
        }
    }
    // Low-coverage tip (count=2, below contig coverage) attached right at the palindrome
    for rep in 0..2 {
        fa.push_str(&format!(">tip_{}\n{}\n", rep, tip_read));
    }
    std::fs::write(&fa_path, fa).unwrap();

    let out1 = base.join("out1");
    let out4 = base.join("out4");
    for (out, t) in [(&out1, 1usize), (&out4, 4usize)] {
        run_idba_ud(&IdbaConfig {
            read_path: fa_path.to_string_lossy().into(),
            long_read_path: None,
            out_dir: out.to_string_lossy().into(),
            mink: 20,
            maxk: 40,
            step: 20,
            min_count: 2,
            min_support: 1,
            seed_kmer: 20,
            min_contig: 100,
            similar: 0.95,
            min_pairs: 3,
            no_bubble: false,
            no_coverage: false,
            num_threads: t,
            device: DeviceMode::Cpu,
        })
        .unwrap();
    }
    let c1 = std::fs::read_to_string(out1.join("contig.fa")).unwrap();
    let c4 = std::fs::read_to_string(out4.join("contig.fa")).unwrap();
    let s1 = std::fs::read_to_string(out1.join("scaffold.fa")).unwrap();
    let s4 = std::fs::read_to_string(out4.join("scaffold.fa")).unwrap();
    assert_eq!(c1, c4, "even-k palindrome 1t vs 4t contig.fa mismatch");
    assert_eq!(s1, s4, "even-k palindrome 1t vs 4t scaffold.fa mismatch");
    assert!(c1.contains(pal20), "assembled contig must preserve the even-k palindrome");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn test_edge_coverage_exceeds_u16_max() {
    let base = std::env::temp_dir().join(format!("idba_fast_cov65536_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    let fa_path = base.join("cov65536.fa");
    let mut fa = String::with_capacity(65_536 * 22);
    for i in 0..65_536usize {
        use std::fmt::Write as _;
        let _ = writeln!(fa, ">r{}\nACGGTAGCTAAC", i);
    }
    std::fs::write(&fa_path, fa).unwrap();

    let out1 = base.join("out1");
    let out4 = base.join("out4");
    for (out, t) in [(&out1, 1usize), (&out4, 4usize)] {
        run_idba_ud(&IdbaConfig {
            read_path: fa_path.to_string_lossy().into(),
            long_read_path: None,
            out_dir: out.to_string_lossy().into(),
            mink: 11,
            maxk: 11,
            step: 1,
            min_count: 2,
            min_support: 1,
            seed_kmer: 11,
            min_contig: 12,
            similar: 0.95,
            min_pairs: 3,
            no_bubble: false,
            no_coverage: false,
            num_threads: t,
            device: DeviceMode::Cpu,
        })
        .unwrap();
    }

    let c1 = std::fs::read_to_string(out1.join("contig.fa")).unwrap();
    let c4 = std::fs::read_to_string(out4.join("contig.fa")).unwrap();
    assert_eq!(c1, c4, "1t vs 4t high-coverage contig.fa mismatch");
    assert!(
        c1.contains("length_12 read_count_65536"),
        "expected read_count_65536 without u16 saturation, got:\n{}",
        c1
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn test_isolated_cycle_polya_emits_closing_edge() {
    let base = std::env::temp_dir().join(format!("idba_fast_cycle_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    let fa_path = base.join("polya.fa");
    let mut fa = String::new();
    for i in 0..10usize {
        use std::fmt::Write as _;
        let _ = writeln!(fa, ">a{}\nAAAAAAAAAAAA", i);
    }
    std::fs::write(&fa_path, fa).unwrap();

    let out1 = base.join("out1");
    let out4 = base.join("out4");
    for (out, t) in [(&out1, 1usize), (&out4, 4usize)] {
        run_idba_ud(&IdbaConfig {
            read_path: fa_path.to_string_lossy().into(),
            long_read_path: None,
            out_dir: out.to_string_lossy().into(),
            mink: 11,
            maxk: 11,
            step: 1,
            min_count: 2,
            min_support: 1,
            seed_kmer: 11,
            min_contig: 12,
            similar: 0.95,
            min_pairs: 3,
            no_bubble: false,
            no_coverage: false,
            num_threads: t,
            device: DeviceMode::Cpu,
        })
        .unwrap();
    }

    let c1 = std::fs::read_to_string(out1.join("contig.fa")).unwrap();
    let c4 = std::fs::read_to_string(out4.join("contig.fa")).unwrap();
    assert_eq!(c1, c4);
    let headers: Vec<&str> = c1.lines().filter(|l| l.starts_with('>')).collect();
    assert_eq!(headers.len(), 1, "expected 1 poly-A cycle contig, got:\n{}", c1);
    assert!(
        c1.contains("length_12 read_count_10\nAAAAAAAAAAAA\n"),
        "unexpected poly-A contig output:\n{}",
        c1
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[cfg(unix)]
#[test]
fn test_sequential_plain_fifo_merge_no_deadlock() {
    use std::io::Write;
    use std::process::Command;
    use std::sync::mpsc;
    use std::time::Duration;

    let base = std::env::temp_dir().join(format!("idba_fast_plain_fifo_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    let mut big_fq1 = Vec::with_capacity(340_000);
    let mut big_fq2 = Vec::with_capacity(340_000);
    let n_reads = 4200usize;
    for idx in 0..n_reads {
        use std::fmt::Write as _;
        let mut s1 = String::new();
        let mut s2 = String::new();
        let _ = writeln!(s1, "@pf{idx}/1\nACGTACGTACGTACGTACGTACGTACGTACGT\n+\nIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII");
        let _ = writeln!(s2, "@pf{idx}/2\nTGCATGCATGCATGCATGCATGCATGCATGCA\n+\nIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII");
        big_fq1.extend_from_slice(s1.as_bytes());
        big_fq2.extend_from_slice(s2.as_bytes());
    }
    assert!(big_fq1.len() >= 300 * 1024 && big_fq2.len() >= 300 * 1024);

    for reverse_order in [false, true] {
        let f1 = base.join(format!("r1_{}.fifo", reverse_order));
        let f2 = base.join(format!("r2_{}.fifo", reverse_order));
        let out_fa = base.join(format!("out_{}.fa", reverse_order));
        assert!(Command::new("mkfifo").arg(&f1).status().unwrap().success());
        assert!(Command::new("mkfifo").arg(&f2).status().unwrap().success());

        let (p_first, d_first, p_second, d_second) = if reverse_order {
            (f2.clone(), big_fq2.clone(), f1.clone(), big_fq1.clone())
        } else {
            (f1.clone(), big_fq1.clone(), f2.clone(), big_fq2.clone())
        };
        let prod = std::thread::spawn(move || {
            {
                let mut w = std::fs::OpenOptions::new().write(true).open(&p_first).unwrap();
                w.write_all(&d_first).unwrap();
                w.flush().unwrap();
            }
            {
                let mut w = std::fs::OpenOptions::new().write(true).open(&p_second).unwrap();
                w.write_all(&d_second).unwrap();
                w.flush().unwrap();
            }
        });

        let (tx, rx) = mpsc::channel();
        let s1 = f1.to_string_lossy().into_owned();
        let s2 = f2.to_string_lossy().into_owned();
        let sout = out_fa.to_string_lossy().into_owned();
        let cons = std::thread::spawn(move || {
            let res = seqio::run_fq2fa(true, false, false, &[s1, s2], &sout);
            let _ = tx.send(res);
        });
        rx.recv_timeout(Duration::from_secs(5))
            .expect("sequential 300 KiB plain FIFO fq2fa --merge deadlocked")
            .unwrap();
        prod.join().unwrap();
        cons.join().unwrap();

        let text = std::fs::read_to_string(&out_fa).unwrap();
        assert_eq!(
            text.lines().filter(|l| l.starts_with('>')).count(),
            n_reads * 2
        );
    }

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn test_min_count_zero_ignores_empty_slots() {
    let mut short_lib = ReadLib::new();
    short_lib.push_ascii(b"ACGT");
    assert!(count_edges_cpu(&short_lib, &[], 11, 0, 1).is_empty());
    assert!(count_edges_cpu(&short_lib, &[], 11, 0, 4).is_empty());

    let base = std::env::temp_dir().join(format!("idba_fast_mincnt0_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    let fa_path = base.join("single.fa");
    std::fs::write(&fa_path, ">r0\nACGGTAGCTAAC\n").unwrap();
    let out1 = base.join("out1");
    let out4 = base.join("out4");
    for (out, t) in [(&out1, 1usize), (&out4, 4usize)] {
        run_idba_ud(&IdbaConfig {
            read_path: fa_path.to_string_lossy().into(),
            long_read_path: None,
            out_dir: out.to_string_lossy().into(),
            mink: 11,
            maxk: 11,
            step: 1,
            min_count: 0,
            min_support: 1,
            seed_kmer: 11,
            min_contig: 12,
            similar: 0.95,
            min_pairs: 3,
            no_bubble: false,
            no_coverage: false,
            num_threads: t,
            device: DeviceMode::Cpu,
        })
        .unwrap();
    }
    let c1 = std::fs::read_to_string(out1.join("contig.fa")).unwrap();
    let c4 = std::fs::read_to_string(out4.join("contig.fa")).unwrap();
    assert_eq!(c1, c4);
    assert_eq!(c1.lines().filter(|l| l.starts_with('>')).count(), 1);
    assert!(c1.contains("length_12 read_count_1\n"));

    let _ = std::fs::remove_dir_all(&base);
}
