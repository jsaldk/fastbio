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
