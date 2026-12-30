use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use diamond_fast::align::{banded_sw_traceback, deduplicate_hits, SwScoreResult, SwTask, UngappedHit};
use diamond_fast::cli;
use diamond_fast::db::{build_dmnd, TargetDb};
use diamond_fast::fasta::{parse_fasta_bytes, SeqSet};
use diamond_fast::index::QuerySeedIndex;
use diamond_fast::scoring::{blosum62_32x32, KaParams, Sensitivity};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn scratch_dir(tag: &str) -> PathBuf {
    let base = std::env::var("DIAMOND_TEST_TMP").unwrap_or_else(|_| "/var/tmp/diamond_fast_test".into());
    let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let p = PathBuf::from(format!("{base}_{tag}_{}_{id}", std::process::id()));
    std::fs::create_dir_all(&p).unwrap();
    p
}

extern "C" {
    fn df_banded_sw_batch_scalar(
        tasks: *const SwTask,
        num_tasks: usize,
        q_seqs: *const u8,
        q_bias: *const i8,
        q_offsets: *const u64,
        q_lengths: *const u32,
        t_seqs: *const u8,
        t_offsets: *const u64,
        t_lengths: *const u32,
        mat32: *const i8,
        gap_open: i32,
        gap_extend: i32,
        out: *mut SwScoreResult,
    );
    #[cfg(target_arch = "x86_64")]
    fn df_banded_sw_batch_avx2(
        tasks: *const SwTask,
        num_tasks: usize,
        q_seqs: *const u8,
        q_bias: *const i8,
        q_offsets: *const u64,
        q_lengths: *const u32,
        t_seqs: *const u8,
        t_offsets: *const u64,
        t_lengths: *const u32,
        mat32: *const i8,
        gap_open: i32,
        gap_extend: i32,
        out: *mut SwScoreResult,
    );
}

#[test]
fn test_fasta_and_dmnd_roundtrip_and_fail_closed() {
    let fa = b">seq1 alpha dehydrogenase\nMKTLLLTLVVVTIVCLDLGYT\nACDEFGHIKLMNPQRSTVWY\n>seq2 beta kinase\nACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n";
    let set = parse_fasta_bytes(fa).unwrap();
    assert_eq!(set.len(), 2);
    assert_eq!(set.id_str(0), "seq1");
    assert_eq!(set.title_str(0), "seq1 alpha dehydrogenase");
    assert_eq!(set.lengths[0], 41);
    assert_eq!(set.lengths[1], 40);

    // Malformed FASTA fails closed
    assert!(parse_fasta_bytes(b"NOT_A_FASTA_FILE\nAAAA\n").is_err());
    assert!(parse_fasta_bytes(b"").is_err());

    let dir = scratch_dir("dmnd");
    let fa_path = dir.join("t.faa");
    let db_path = dir.join("t.dmnd");
    std::fs::write(&fa_path, fa).unwrap();
    let (n, l) = build_dmnd(&fa_path, &db_path, true).unwrap();
    assert_eq!(n, 2);
    assert_eq!(l, 81);

    let db = TargetDb::open(db_path.to_str().unwrap(), true).unwrap();
    assert_eq!(db.num_seqs(), 2);
    assert_eq!(db.total_letters(), 81);
    assert_eq!(db.id_str(0), "seq1");
    assert_eq!(db.title_str(1), "seq2 beta kinase");

    // Direct FASTA target loading works
    let db_fa = TargetDb::open(fa_path.to_str().unwrap(), true).unwrap();
    assert_eq!(db_fa.num_seqs(), 2);

    // Garbage binary file fails closed
    let bad = dir.join("bad.dmnd");
    std::fs::write(&bad, b"BADMAGIC12345678").unwrap();
    assert!(TargetDb::open(bad.to_str().unwrap(), true).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_simd_and_traceback_bit_exact_parity() {
    // Generate synthetic homologous pairs with indels, substitutions, and varying lengths.
    let mut fasta = String::new();
    let aa = b"ARNDCQEGHILKMFPSTWYV";
    let mut rng = 0x123456789ABCDEF0u64;
    let mut next_u64 = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    let mut base_seqs = Vec::new();
    for s in 0..16 {
        let len = 80 + (next_u64() % 220) as usize;
        let mut seq = Vec::with_capacity(len);
        for _ in 0..len {
            seq.push(aa[(next_u64() % 20) as usize]);
        }
        base_seqs.push(seq);
        fasta.push_str(&format!(">q{s}\n{}\n", std::str::from_utf8(&base_seqs[s]).unwrap()));
    }
    let qset: SeqSet = parse_fasta_bytes(fasta.as_bytes()).unwrap();

    let mut tfasta = String::new();
    for (s, base_seq) in base_seqs.iter().enumerate().take(16) {
        let mut seq = Vec::new();
        // Prefix flank
        let pre = (next_u64() % 35) as usize;
        for _ in 0..pre {
            seq.push(aa[(next_u64() % 20) as usize]);
        }
        // Mutate + insert + delete relative to base_seq
        for &c in base_seq {
            let r = next_u64() % 20;
            if r == 0 {
                continue; // deletion
            }
            if r == 1 {
                seq.push(aa[(next_u64() % 20) as usize]); // insertion
            }
            if r < 6 {
                seq.push(aa[(next_u64() % 20) as usize]); // substitution
            } else {
                seq.push(c);
            }
        }
        tfasta.push_str(&format!(">t{s}\n{}\n", std::str::from_utf8(&seq).unwrap()));
    }
    let tset: SeqSet = parse_fasta_bytes(tfasta.as_bytes()).unwrap();

    let mat32 = blosum62_32x32();
    let ka = KaParams::blosum62(11, 1);
    let qidx = QuerySeedIndex::build(&qset, 0, qset.len(), Sensitivity::Default.shapes(), &mat32, true, 1);

    let mut tasks = Vec::new();
    for i in 0..16u32 {
        for &diag in &[-20i32, 0, 15, -5] {
            for &bh in &[16i32, 48, 64] {
                tasks.push(SwTask {
                    qid: i,
                    tid: i,
                    center_diag: diag,
                    band_half: bh,
                });
            }
        }
    }

    let mut out_scalar = vec![SwScoreResult::default(); tasks.len()];
    unsafe {
        df_banded_sw_batch_scalar(
            tasks.as_ptr(),
            tasks.len(),
            qidx.q_seqs.as_ptr(),
            qidx.q_bias.as_ptr(),
            qidx.q_offsets.as_ptr(),
            qidx.q_lengths.as_ptr(),
            tset.seqs.as_ptr(),
            tset.offsets.as_ptr(),
            tset.lengths.as_ptr(),
            mat32.as_ptr(),
            11,
            1,
            out_scalar.as_mut_ptr(),
        );
    }

    // Verify traceback matches scalar score & endpoints exactly on every task!
    let mut tb_scratch = Vec::new();
    for (tk, sc) in tasks.iter().zip(out_scalar.iter()) {
        let qoff = qidx.q_offsets[tk.qid as usize] as usize;
        let qlen = qidx.q_lengths[tk.qid as usize] as usize;
        let aln = banded_sw_traceback(
            &qidx.q_seqs[qoff..qoff + qlen],
            &qidx.q_bias[qoff..qoff + qlen],
            tset.seq_slice(tk.tid as usize),
            tk.center_diag,
            tk.band_half,
            if sc.q_end >= 0 { Some(sc.q_end) } else { None },
            &mut tb_scratch,
            &mat32,
            &ka,
            tset.total_letters,
            tk.qid as usize,
            tk.tid as usize,
            true,
            false,
        );
        if sc.score > 0 {
            let a = aln.unwrap();
            assert_eq!(a.raw_score, sc.score);
            assert_eq!(a.qend as i32 - 1, sc.q_end);
            assert_eq!(a.send as i32 - 1, sc.t_end);
        }
    }

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        let mut out_avx2 = vec![SwScoreResult::default(); tasks.len()];
        unsafe {
            df_banded_sw_batch_avx2(
                tasks.as_ptr(),
                tasks.len(),
                qidx.q_seqs.as_ptr(),
                qidx.q_bias.as_ptr(),
                qidx.q_offsets.as_ptr(),
                qidx.q_lengths.as_ptr(),
                tset.seqs.as_ptr(),
                tset.offsets.as_ptr(),
                tset.lengths.as_ptr(),
                mat32.as_ptr(),
                11,
                1,
                out_avx2.as_mut_ptr(),
            );
        }
        assert_eq!(out_scalar, out_avx2, "AVX2 banded SW must be bit-identical to scalar");
    }
}

#[test]
fn test_dedup_order_independence_and_cli_fail_closed() {
    let h1 = vec![
        UngappedHit { qid: 0, tid: 5, diag: 10, d_lo: 10, d_hi: 10, score: 40 },
        UngappedHit { qid: 0, tid: 5, diag: 40, d_lo: 40, d_hi: 40, score: 55 },
        UngappedHit { qid: 1, tid: 2, diag: -5, d_lo: i32::MAX, d_hi: i32::MIN, score: 35 },
    ];
    let mut a = h1.clone();
    let mut b = h1;
    b.reverse();
    assert_eq!(deduplicate_hits(&mut a, 48), deduplicate_hits(&mut b, 48));

    // Fail closed on unsupported subcommands
    for bad in ["blastx", "cluster", "deepclust", "getseq", "view"] {
        assert!(cli::run(&[bad.to_string()]).is_err(), "{bad} must fail closed");
    }
    // Fail closed on missing required args
    assert!(cli::run(&["blastp".into()]).is_err());
    assert!(cli::run(&["makedb".into()]).is_err());
    // Succeed on --version and --help
    assert!(cli::run(&["--version".into()]).is_ok());
    assert!(cli::run(&["--help".into()]).is_ok());
}

#[repr(C)]
struct TestDfSeedCtx {
    q_seqs: *const u8,
    q_red: *const u8,
    q_offsets: *const u64,
    q_lengths: *const u32,
    num_queries: u32,
    shapes: *const diamond_fast::index::ShapeDesc,
    num_shapes: u32,
    bloom_words: *const u64,
    bucket_starts: *const u32,
    entry_keys: *const u64,
    entry_vals: *const u64,
    mat32: *const i8,
    xdrop_ungap: i32,
    ungapped_cutoff: i32,
}

type TestEmitFn = extern "C" fn(*mut std::ffi::c_void, UngappedHit);

extern "C" fn push_test_hit(ctx: *mut std::ffi::c_void, hit: UngappedHit) {
    let v = unsafe { &mut *(ctx as *mut Vec<UngappedHit>) };
    v.push(hit);
}

extern "C" {
    fn df_mask_tantan_periods_scalar(red: *const u8, len: usize, max_p: u32) -> u64;
    #[cfg(target_arch = "x86_64")]
    fn df_mask_tantan_periods_avx2(red: *const u8, len: usize, max_p: u32) -> u64;
    fn df_scan_targets_scalar(
        ctx: *const TestDfSeedCtx,
        t_seqs: *const u8,
        t_offsets: *const u64,
        t_lengths: *const u32,
        t_lo: u32,
        t_hi: u32,
        emit: TestEmitFn,
        emit_ctx: *mut std::ffi::c_void,
    );
    #[cfg(target_arch = "x86_64")]
    fn df_scan_targets_avx2(
        ctx: *const TestDfSeedCtx,
        t_seqs: *const u8,
        t_offsets: *const u64,
        t_lengths: *const u32,
        t_lo: u32,
        t_hi: u32,
        emit: TestEmitFn,
        emit_ctx: *mut std::ffi::c_void,
    );
}

#[test]
fn test_mask_tantan_periods_avx2_exact_oracle() {
    #[cfg(target_arch = "x86_64")]
    if !is_x86_feature_detected!("avx2") {
        return;
    }

    let mut rng = 0xDEADBEEF12345678u64;
    let mut next_u64 = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    // Cover short, boundary (35, 36, 70, 72, 96, 97), medium, and >4096 heap paths,
    // plus deliberate tandem repeats at every period 4..=48 and invalid bytes (>=13).
    let mut cases: Vec<Vec<u8>> = Vec::new();
    for &len in &[0usize, 10, 35, 36, 40, 70, 71, 72, 96, 97, 250, 4096, 4200] {
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            let r = (next_u64() % 15) as u8; // includes 13, 14 (invalid)
            v.push(r);
        }
        cases.push(v);
    }
    for p in 4..=48usize {
        // Exact tandem repeat of period p (should trigger bit 1<<p)
        let mut v = Vec::with_capacity(p * 6 + 20);
        for _ in 0..5 {
            v.push(13); // invalid prefix
        }
        let unit: Vec<u8> = (0..p).map(|k| ((k * 7 + p) % 13) as u8).collect();
        for _ in 0..5 {
            v.extend_from_slice(&unit);
        }
        // Also test near-threshold repeats with occasional mismatches & invalid bytes
        let mut noisy = v.clone();
        for idx in (0..noisy.len()).step_by(7) {
            noisy[idx] = 13;
        }
        cases.push(v);
        cases.push(noisy);
    }
    // All-invalid sequence (must return 0 — invalid must NEVER self-match!)
    cases.push(vec![13u8; 300]);
    cases.push(vec![255u8; 300]);

    for (ci, red) in cases.iter().enumerate() {
        let max_p = 48usize.min(red.len() / 2) as u32;
        let sc = unsafe { df_mask_tantan_periods_scalar(red.as_ptr(), red.len(), max_p) };
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            let av = unsafe { df_mask_tantan_periods_avx2(red.as_ptr(), red.len(), max_p) };
            assert_eq!(
                sc, av,
                "mask_tantan_periods mismatch on case {ci} len={} max_p={max_p}: scalar={sc:#x} avx2={av:#x}",
                red.len()
            );
        }
    }
}

#[test]
fn test_scan_targets_avx2_exact_oracle() {
    #[cfg(target_arch = "x86_64")]
    if !is_x86_feature_detected!("avx2") {
        return;
    }

    let aa = b"ARNDCQEGHILKMFPSTWYVX";
    let mut rng = 0x55AA33CC771199EEu64;
    let mut next_u64 = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    let mut q_fa = String::new();
    let mut base = Vec::new();
    for i in 0..12 {
        let len = 45 + (next_u64() % 180) as usize;
        let mut s = Vec::with_capacity(len);
        for _ in 0..len {
            s.push(aa[(next_u64() % 20) as usize]);
        }
        q_fa.push_str(&format!(">q{i}\n{}\n", std::str::from_utf8(&s).unwrap()));
        base.push(s);
    }
    let mut qset = parse_fasta_bytes(q_fa.as_bytes()).unwrap();
    diamond_fast::fasta::soft_mask_low_complexity(&mut qset.seqs, &qset.offsets, &qset.lengths);

    let mut t_fa = String::new();
    // Targets covering short boundary lengths, masked repeats, invalid X, and exact/mutated homologs
    for (i, bseq) in base.iter().enumerate() {
        let mut s = Vec::new();
        for _ in 0..(next_u64() % 25) {
            s.push(aa[(next_u64() % 21) as usize]);
        }
        for &c in bseq {
            let r = next_u64() % 16;
            if r == 0 {
                s.push(b'X');
            } else if r == 1 {
                s.push(aa[(next_u64() % 20) as usize]);
            } else {
                s.push(c);
            }
        }
        // Append poly-Q repeat to test AA_MASK_BIT (0x80) interaction
        s.extend_from_slice(b"QQQQQQQQQQQQQQQQQQ");
        t_fa.push_str(&format!(">t{i}\n{}\n", std::str::from_utf8(&s).unwrap()));
    }
    // Boundary lengths around span and 4-lane vector tails (len 8..=40)
    for len in 8..=40usize {
        let mut s = Vec::with_capacity(len);
        for k in 0..len {
            s.push(base[0][k % base[0].len()]);
        }
        t_fa.push_str(&format!(">tb_{len}\n{}\n", std::str::from_utf8(&s).unwrap()));
    }
    let mut tset = parse_fasta_bytes(t_fa.as_bytes()).unwrap();
    diamond_fast::fasta::soft_mask_low_complexity(&mut tset.seqs, &tset.offsets, &tset.lengths);

    let mat32 = blosum62_32x32();
    for sens in [Sensitivity::Default, Sensitivity::Sensitive] {
        let qidx = QuerySeedIndex::build(&qset, 0, qset.len(), sens.shapes(), &mat32, true, 1);
        let ctx = TestDfSeedCtx {
            q_seqs: qidx.q_seqs.as_ptr(),
            q_red: qidx.q_red.as_ptr(),
            q_offsets: qidx.q_offsets.as_ptr(),
            q_lengths: qidx.q_lengths.as_ptr(),
            num_queries: qidx.q_lengths.len() as u32,
            shapes: qidx.shapes.as_ptr(),
            num_shapes: qidx.shapes.len() as u32,
            bloom_words: qidx.bloom_words.as_ptr(),
            bucket_starts: qidx.bucket_starts.as_ptr(),
            entry_keys: qidx.entry_keys.as_ptr(),
            entry_vals: qidx.entry_vals.as_ptr(),
            mat32: mat32.as_ptr(),
            xdrop_ungap: sens.xdrop_ungap(),
            ungapped_cutoff: sens.ungapped_cutoff(),
        };
        let mut hits_scalar = Vec::new();
        let mut hits_avx2 = Vec::new();
        unsafe {
            df_scan_targets_scalar(
                &ctx,
                tset.seqs.as_ptr(),
                tset.offsets.as_ptr(),
                tset.lengths.as_ptr(),
                0,
                tset.len() as u32,
                push_test_hit,
                (&mut hits_scalar as *mut Vec<UngappedHit>) as *mut std::ffi::c_void,
            );
            #[cfg(target_arch = "x86_64")]
            df_scan_targets_avx2(
                &ctx,
                tset.seqs.as_ptr(),
                tset.offsets.as_ptr(),
                tset.lengths.as_ptr(),
                0,
                tset.len() as u32,
                push_test_hit,
                (&mut hits_avx2 as *mut Vec<UngappedHit>) as *mut std::ffi::c_void,
            );
        }
        assert!(!hits_scalar.is_empty(), "expected seed hits in oracle test");
        assert_eq!(
            hits_scalar, hits_avx2,
            "AVX2 scan_targets must be bit-identical to scalar for {sens:?}"
        );
    }
}

#[test]
fn test_parallel_fasta_loader_exact_and_fifo() {
    use diamond_fast::db::build_dmnd_threads;
    use diamond_fast::fasta::load_fasta_threads;

    let dir = scratch_dir("parfa");
    // 1. Multi-record >1 MiB FASTA with BOM, CRLF, repeat-rich proteins, and irregular line widths
    let multi_path = dir.join("multi.faa");
    {
        let mut data = Vec::with_capacity(1_600_000);
        data.extend_from_slice(&[0xEF, 0xBB, 0xBF]); // UTF-8 BOM
        let aa = b"ARNDCQEGHILKMFPSTWYV";
        let mut rng = 0xCAFEBABE11223344u64;
        let mut next = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for i in 0..2600 {
            let nl = if i % 3 == 0 { "\r\n" } else { "\n" };
            data.extend_from_slice(format!(">  prot_{i} desc field {i}{nl}").as_bytes());
            let len = 450 + (next() % 180) as usize;
            for k in 0..len {
                if i % 17 == 0 && k < 240 {
                    // Period-24 LRR-like tandem repeat
                    data.push(aa[(k % 24) % 20]);
                } else {
                    data.push(aa[(next() % 20) as usize]);
                }
                if (k + 1) % 70 == 0 {
                    data.extend_from_slice(nl.as_bytes());
                }
            }
            data.extend_from_slice(nl.as_bytes());
        }
        assert!(data.len() > 1_200_000);
        std::fs::write(&multi_path, &data).unwrap();
    }
    let dmnd1 = dir.join("m1.dmnd");
    let dmnd4 = dir.join("m4.dmnd");
    let dmnd8 = dir.join("m8.dmnd");
    build_dmnd_threads(&multi_path, &dmnd1, true, 1).unwrap();
    build_dmnd_threads(&multi_path, &dmnd4, true, 4).unwrap();
    build_dmnd_threads(&multi_path, &dmnd8, true, 8).unwrap();
    let b1 = std::fs::read(&dmnd1).unwrap();
    let b4 = std::fs::read(&dmnd4).unwrap();
    let b8 = std::fs::read(&dmnd8).unwrap();
    assert_eq!(b1, b4, "4t .dmnd must be byte-identical to 1t");
    assert_eq!(b1, b8, "8t .dmnd must be byte-identical to 1t");

    // 2. Single-record >1 MiB plain FASTA (verifies boundary scan reaches EOF cleanly without hang)
    let single_path = dir.join("single.faa");
    {
        let mut data = Vec::with_capacity(1_250_000);
        data.extend_from_slice(b">giant_single_record\n");
        let line = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n";
        for _ in 0..20_000 {
            data.extend_from_slice(line);
        }
        std::fs::write(&single_path, &data).unwrap();
    }
    let s1 = load_fasta_threads(&single_path, 1, true).unwrap();
    let s4 = load_fasta_threads(&single_path, 4, true).unwrap();
    assert_eq!(s1.len(), 1);
    assert_eq!(s1.seqs, s4.seqs);
    assert_eq!(s1.offsets, s4.offsets);
    assert_eq!(s1.lengths, s4.lengths);

    // 3. Large leading whitespace (>300 KiB) before first '>' in >1 MiB plain FASTA
    let ws_path = dir.join("lead_ws.faa");
    {
        let mut data = vec![b'\n'; 400_000];
        let line = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n";
        for i in 0..400 {
            data.extend_from_slice(format!(">ws_{i}\n").as_bytes());
            for _ in 0..35 {
                data.extend_from_slice(line);
            }
        }
        assert!(data.len() > 1_100_000);
        std::fs::write(&ws_path, &data).unwrap();
    }
    let w1 = dir.join("w1.dmnd");
    let w4 = dir.join("w4.dmnd");
    build_dmnd_threads(&ws_path, &w1, true, 1).unwrap();
    build_dmnd_threads(&ws_path, &w4, true, 4).unwrap();
    assert_eq!(std::fs::read(&w1).unwrap(), std::fs::read(&w4).unwrap());

    // 4. Non-seekable named FIFO (plain FASTA) must work with single open in BOTH load_fasta_threads & build_dmnd_threads
    #[cfg(unix)]
    {
        let fifo_path = dir.join("in.fifo");
        let st = std::process::Command::new("mkfifo")
            .arg(&fifo_path)
            .status()
            .unwrap();
        assert!(st.success());
        let writer_path = fifo_path.clone();
        let writer = std::thread::spawn(move || {
            std::fs::write(
                &writer_path,
                b">fifo1 test\nACDEFGHIKLMNPQRSTVWY\n>fifo2\nMKTLLLTLVVVTIVCLDLGYT\n",
            )
            .unwrap();
        });
        let fset = load_fasta_threads(&fifo_path, 4, true).unwrap();
        writer.join().unwrap();
        assert_eq!(fset.len(), 2);
        assert_eq!(fset.id_str(0), "fifo1");
        assert_eq!(fset.id_str(1), "fifo2");

        let fifo2_path = dir.join("in2.fifo");
        assert!(std::process::Command::new("mkfifo").arg(&fifo2_path).status().unwrap().success());
        let w2_path = fifo2_path.clone();
        let writer2 = std::thread::spawn(move || {
            std::fs::write(
                &w2_path,
                b">fifo_a alpha\nACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n>fifo_b beta\nMKTLLLTLVVVTIVCLDLGYT\n",
            )
            .unwrap();
        });
        let fifo_dmnd = dir.join("fifo.dmnd");
        let (nf, lf) = build_dmnd_threads(&fifo2_path, &fifo_dmnd, true, 4).unwrap();
        writer2.join().unwrap();
        assert_eq!(nf, 2);
        assert_eq!(lf, 61);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_parallel_fasta_truncation_and_dense_match_cap() {
    #[cfg(unix)]
    {
        use diamond_fast::fasta::load_plain_fasta_parallel_with_len;
        let dir = scratch_dir("trunc");
        let fa_path = dir.join("trunc.faa");
        let mut data = Vec::with_capacity(1_200_000);
        let line = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n";
        for i in 0..500 {
            data.extend_from_slice(format!(">seq_{i}\n").as_bytes());
            for _ in 0..40 {
                data.extend_from_slice(line);
            }
        }
        let actual_len = data.len() as u64;
        assert!(actual_len > 1_048_576);
        std::fs::write(&fa_path, &data).unwrap();
        // Exact length succeeds
        let ok = load_plain_fasta_parallel_with_len(&fa_path, actual_len, 4, true).unwrap();
        assert_eq!(ok.len(), 500);
        // Post-stat truncation (expected_len > actual file bytes) MUST fail closed with unexpected EOF
        let err = load_plain_fasta_parallel_with_len(&fa_path, actual_len + 4096, 4, true)
            .expect_err("truncated parallel FASTA must fail closed");
        assert!(err.contains("unexpected EOF"), "unexpected error message: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(target_arch = "x86_64")]
    extern "C" {
        fn df_avx2_reset_test_stats();
        fn df_avx2_read_test_stats(
            fallbacks: *mut u64,
            normal_batches: *mut u64,
            peak_combined_bytes: *mut u64,
        );
    }

    // Truncated multi-member gzip (complete member 1 + truncated <18B member 2) MUST fail closed
    // before DB creation rather than silently dropping member 2.
    {
        use diamond_fast::inflate::gunzip;
        // Minimal valid gzip stored-block helper (RFC 1952) for deterministic multi-member fixture.
        fn make_gzip_member(payload: &[u8]) -> Vec<u8> {
            fn crc32(data: &[u8]) -> u32 {
                let mut c = 0xFFFF_FFFFu32;
                for &b in data {
                    c ^= b as u32;
                    for _ in 0..8 {
                        c = if (c & 1) != 0 { (c >> 1) ^ 0xEDB8_8320 } else { c >> 1 };
                    }
                }
                !c
            }
            let len = payload.len() as u16;
            let nlen = !len;
            let mut gz = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 255];
            gz.push(0x01); // final stored deflate block
            gz.extend_from_slice(&len.to_le_bytes());
            gz.extend_from_slice(&nlen.to_le_bytes());
            gz.extend_from_slice(payload);
            gz.extend_from_slice(&crc32(payload).to_le_bytes());
            gz.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            gz
        }
        let m1 = make_gzip_member(b">m1\nMKTAYIAK\n");
        let m2 = make_gzip_member(b">m2\nGVLSLVAA\n");
        let mut both = m1.clone();
        both.extend_from_slice(&m2);
        let ok = gunzip(&both).expect("valid 2-member gzip must decompress");
        assert_eq!(ok, b">m1\nMKTAYIAK\n>m2\nGVLSLVAA\n");

        // Complete member 1 + 10-byte truncated member 2 (<18B guard!) MUST fail closed
        let mut trunc = m1.clone();
        trunc.extend_from_slice(&m2[..10]);
        let err = gunzip(&trunc).expect_err("truncated 2nd gzip member must fail closed");
        assert!(err.contains("truncated"), "unexpected error: {err}");

        // Corrupted payload in member 2 (bit 2 of byte 19 flips 'G' -> 'C' while staying valid DEFLATE/FASTA)
        let mut bad_payload = both.clone();
        bad_payload[m1.len() + 19] ^= 1 << 2;
        let p_err = gunzip(&bad_payload).expect_err("corrupted gzip payload must fail CRC32");
        assert!(p_err.contains("CRC32"), "unexpected payload error: {p_err}");

        // Corrupted CRC32 trailer in member 2
        let mut bad_crc = both.clone();
        let crc_idx = bad_crc.len() - 8;
        bad_crc[crc_idx] ^= 0x01;
        let c_err = gunzip(&bad_crc).expect_err("bad gzip CRC32 trailer must fail closed");
        assert!(c_err.contains("CRC32"), "unexpected crc error: {c_err}");

        // Corrupted ISIZE trailer in member 2
        let mut bad_isize = both.clone();
        let isz_idx = bad_isize.len() - 4;
        bad_isize[isz_idx] ^= 0x01;
        let i_err = gunzip(&bad_isize).expect_err("bad gzip ISIZE trailer must fail closed");
        assert!(i_err.contains("ISIZE"), "unexpected isize error: {i_err}");

        let dir = std::env::temp_dir().join(format!("df_trunc_gz_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        for (name, bytes, needle) in [
            ("trunc_multi.fa.gz", &trunc, "truncated"),
            ("bad_payload.fa.gz", &bad_payload, "CRC32"),
            ("bad_crc.fa.gz", &bad_crc, "CRC32"),
            ("bad_isize.fa.gz", &bad_isize, "ISIZE"),
        ] {
            let gz_path = dir.join(name);
            std::fs::write(&gz_path, bytes).unwrap();
            let f_err = match diamond_fast::fasta::load_fasta_threads(&gz_path, 4, false) {
                Ok(_) => panic!("load_fasta_threads must fail closed on {name}"),
                Err(e) => e,
            };
            assert!(f_err.contains(needle), "{name}: unexpected fasta error: {f_err}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    // Dense match cap (>65,536 POST-PRUNE buffered seed matches in batch 1 under --more-sensitive)
    // followed by batch 2 with 503 targets (~65,465 post-prune matches, exercising n_matches+1024
    // clamp to DF_AVX2_MAX_BATCH_MATCHES=65,536 in the sort scratch allocator). Asserts actual
    // fallback >= 1, subsequent AVX2 batch >= 1, combined matches+sorted <= 2 MiB, and exact parity.
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        let aa = b"ARNDCQEGHILKMFPSTWYV";
        let mut rng = 0x9988776655443322u64;
        let mut next = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut base = Vec::with_capacity(220);
        for _ in 0..220 {
            base.push(aa[(next() % 20) as usize]);
        }
        let base_str = std::str::from_utf8(&base).unwrap();
        let mut q_fa = String::new();
        for qi in 0..5usize {
            q_fa.push_str(&format!(">q{qi}\n{base_str}\n"));
        }
        let qset = parse_fasta_bytes(q_fa.as_bytes()).unwrap();

        let mut t_fa = String::new();
        for i in 0..1015usize {
            let mut s = base.clone();
            let slen = s.len();
            s[i % slen] = aa[(i + 7) % 20];
            t_fa.push_str(&format!(">t{i}\n{}\n", std::str::from_utf8(&s).unwrap()));
        }
        let tset = parse_fasta_bytes(t_fa.as_bytes()).unwrap();
        let mat32 = blosum62_32x32();
        let sens = Sensitivity::MoreSensitive;
        let qidx = QuerySeedIndex::build(&qset, 0, qset.len(), sens.shapes(), &mat32, true, 1);
        let ctx = TestDfSeedCtx {
            q_seqs: qidx.q_seqs.as_ptr(),
            q_red: qidx.q_red.as_ptr(),
            q_offsets: qidx.q_offsets.as_ptr(),
            q_lengths: qidx.q_lengths.as_ptr(),
            num_queries: qidx.q_lengths.len() as u32,
            shapes: qidx.shapes.as_ptr(),
            num_shapes: qidx.shapes.len() as u32,
            bloom_words: qidx.bloom_words.as_ptr(),
            bucket_starts: qidx.bucket_starts.as_ptr(),
            entry_keys: qidx.entry_keys.as_ptr(),
            entry_vals: qidx.entry_vals.as_ptr(),
            mat32: mat32.as_ptr(),
            xdrop_ungap: sens.xdrop_ungap(),
            ungapped_cutoff: sens.ungapped_cutoff(),
        };
        let mut hits_scalar = Vec::new();
        let mut hits_avx2 = Vec::new();
        let mut fallbacks = 0u64;
        let mut normal_batches = 0u64;
        let mut peak_bytes = 0u64;
        unsafe {
            df_scan_targets_scalar(
                &ctx, tset.seqs.as_ptr(), tset.offsets.as_ptr(), tset.lengths.as_ptr(),
                0, tset.len() as u32, push_test_hit,
                (&mut hits_scalar as *mut Vec<UngappedHit>) as *mut std::ffi::c_void,
            );
            df_avx2_reset_test_stats();
            df_scan_targets_avx2(
                &ctx, tset.seqs.as_ptr(), tset.offsets.as_ptr(), tset.lengths.as_ptr(),
                0, tset.len() as u32, push_test_hit,
                (&mut hits_avx2 as *mut Vec<UngappedHit>) as *mut std::ffi::c_void,
            );
            df_avx2_read_test_stats(&mut fallbacks, &mut normal_batches, &mut peak_bytes);
        }
        assert!(fallbacks >= 1, "dense batch 1 must trigger >=1 scalar fallback after prev-residue pruning, got {fallbacks}");
        assert!(normal_batches >= 1, "ordinary batch 2 must execute >=1 AVX2 batch after fallback, got {normal_batches}");
        assert_eq!(
            peak_bytes,
            2 * 1024 * 1024,
            "1015-target batch 2 (~65,465 matches) must clamp sorted scratch to exact 2 MiB combined bound, got {peak_bytes}"
        );
        assert_eq!(hits_scalar.len(), 5075);
        assert_eq!(hits_scalar, hits_avx2, "dense-cap fallback must be bit-exact and order-exact vs scalar");
    }
}
