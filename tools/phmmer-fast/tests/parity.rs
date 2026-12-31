use phmmer_fast::fasta::{
    encode_aa, read_fasta, read_fasta_compact_aa, read_fasta_compact_dna, read_fasta_flat_aa,
};
use phmmer_fast::ffi::{
    cpu_simd_level, msv_pair_nmin, msv_plan_blocks, msv_u8, viterbi_i32, StripedMsvProfile,
    SIMD_AVX2, SIMD_AVX512, SIMD_SCALAR,
};
use phmmer_fast::hmm::{read_hmm_file, stream_hmm_stats};
use phmmer_fast::matrix::{build_single_seq_profile, SCORE_SCALE};
use phmmer_fast::null2::{
    compute_null2_bias, compute_null2_bias_fast, null2_prior_bias, precompute_emit_odds,
    Null2Work, NULL2_OMEGA,
};
use std::fs;
use std::path::PathBuf;
use std::process::Command;

#[test]
fn msv_striped_and_viterbi_simd_bit_exact() {
    let cap = cpu_simd_level();
    let levels: Vec<i32> = if cap >= SIMD_AVX512 {
        vec![SIMD_SCALAR, SIMD_AVX2, SIMD_AVX512]
    } else if cap >= SIMD_AVX2 {
        vec![SIMD_SCALAR, SIMD_AVX2]
    } else {
        vec![SIMD_SCALAR]
    };

    for &(k_alpha, m_len, seq_len) in &[
        (20usize, 1usize, 15usize),
        (20, 31, 40),
        (20, 32, 45),
        (20, 33, 50),
        (20, 63, 80),
        (20, 64, 80),
        (20, 65, 90),
        (20, 173, 210),
        (20, 513, 120),
        (4, 33, 120),
        (4, 129, 250),
    ] {
        let mut emit_u8 = vec![0u8; (k_alpha + 1) * m_len];
        let mut emit_i32 = vec![0i32; (k_alpha + 1) * m_len];
        for a in 0..=k_alpha {
            for j in 0..m_len {
                let h = ((a * 37 + j * 131 + k_alpha * 17) % 16) as i32;
                emit_u8[a * m_len + j] = h as u8;
                emit_i32[a * m_len + j] = (h - 4) * 512;
            }
        }
        let seq: Vec<u8> = (0..seq_len).map(|t| ((t * 7 + 3) % (k_alpha + 1)) as u8).collect();

        let mut work_u8 = vec![0u8; 2 * (m_len + 65)];
        let ref_msv = msv_u8(&seq, &emit_u8, m_len, k_alpha, 4, 4, 2, &mut work_u8, SIMD_SCALAR);
        let mut work_i32 = vec![0i32; 4 * (m_len + 1)];
        let ref_vit = viterbi_i32(&seq, &emit_i32, m_len, k_alpha, 5779, 1354, &mut work_i32, SIMD_SCALAR);

        for &lv in &levels {
            let striped = StripedMsvProfile::pack(&emit_u8, m_len, k_alpha, lv);
            let mut swork = vec![0u8; striped.work_bytes()];
            let m = striped.score(&seq, 4, &mut swork);
            assert_eq!(m, ref_msv, "striped MSV mismatch k={k_alpha} m={m_len} s={seq_len} lv={lv}");
            let v = viterbi_i32(&seq, &emit_i32, m_len, k_alpha, 5779, 1354, &mut work_i32, lv);
            assert_eq!(v, ref_vit, "Viterbi mismatch k={k_alpha} m={m_len} s={seq_len} lv={lv}");
        }
    }
}

#[test]
fn null2_penalizes_biased_composition_and_preserves_balanced() {
    let balanced_raw = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\
                         ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let biased_raw = b"AGSAGGSAGSAAGGSAGSAGGSAGSAAGGSAGSAGGSAGSAAGGSAGSAGGSAGSAAGGS\
                       AGSAGGSAGSAAGGSAGSAGGSAGSAAGGSAGSAGGSAGSAAGGSAGSAGGSAGSAAGGS";

    let bal_enc: Vec<u8> = balanced_raw.iter().map(|&b| encode_aa(b)).collect();
    let bias_enc: Vec<u8> = biased_raw.iter().map(|&b| encode_aa(b)).collect();

    let bal_prof = build_single_seq_profile(
        "bal".into(), "-".into(), "".into(), &bal_enc, 0.02, 0.4, "BLOSUM62",
    );
    let bias_prof = build_single_seq_profile(
        "bias".into(), "-".into(), "".into(), &bias_enc, 0.02, 0.4, "BLOSUM62",
    );

    let mut work_i32 = vec![0i32; 4 * (bal_prof.m_len + 1)];
    let mut n2_work = Null2Work::default();

    let (sc_bal, em_bal, et_bal) = viterbi_i32(
        &bal_enc, &bal_prof.emit_i32, bal_prof.m_len, bal_prof.k_alpha,
        bal_prof.gap_open, bal_prof.gap_ext, &mut work_i32, SIMD_SCALAR,
    );
    let r_bal = compute_null2_bias(
        &bal_enc, &bal_prof.emit_i32, bal_prof.m_len, bal_prof.k_alpha,
        bal_prof.gap_open, bal_prof.gap_ext, em_bal, et_bal, &mut n2_work,
    );

    let (sc_bias, em_bias, et_bias) = viterbi_i32(
        &bias_enc, &bias_prof.emit_i32, bias_prof.m_len, bias_prof.k_alpha,
        bias_prof.gap_open, bias_prof.gap_ext, &mut work_i32, SIMD_SCALAR,
    );
    let r_bias = compute_null2_bias(
        &bias_enc, &bias_prof.emit_i32, bias_prof.m_len, bias_prof.k_alpha,
        bias_prof.gap_open, bias_prof.gap_ext, em_bias, et_bias, &mut n2_work,
    );

    assert!(sc_bal > 0 && sc_bias > 0);
    assert!(r_bal.from_m >= 1 && r_bal.from_m <= em_bal);
    assert!(r_bal.from_t >= 1 && r_bal.from_t <= et_bal);
    assert!(r_bias.from_m >= 1 && r_bias.from_m <= em_bias);
    assert!(r_bias.from_t >= 1 && r_bias.from_t <= et_bias);
    assert!(r_bal.bias_bits < 1.0, "balanced bias too high: {}", r_bal.bias_bits);
    assert!(
        r_bias.bias_bits > 20.0,
        "biased decoy should receive strong null2 penalty, got {} (raw {:.1})",
        r_bias.bias_bits,
        sc_bias as f64 / SCORE_SCALE
    );
    assert!(null2_prior_bias(0.0, NULL2_OMEGA) < 0.01);
    assert!(null2_prior_bias(32.0, NULL2_OMEGA) > null2_prior_bias(16.0, NULL2_OMEGA));
}

#[test]
fn msv_tiled_long_query_and_long_target_bit_exact() {
    let cap = cpu_simd_level();
    let levels: Vec<i32> = if cap >= SIMD_AVX512 {
        vec![SIMD_SCALAR, SIMD_AVX2, SIMD_AVX512]
    } else if cap >= SIMD_AVX2 {
        vec![SIMD_SCALAR, SIMD_AVX2]
    } else {
        vec![SIMD_SCALAR]
    };

    // Exercise exact tile boundaries (255/256/257, 512/513, 1344) AND >4096 time-tile carry handoff.
    for &(m_len, seq_len) in &[
        (255usize, 180usize),
        (256, 180),
        (257, 220),
        (512, 300),
        (513, 4210),
        (1344, 4300),
    ] {
        let k_alpha = 20usize;
        let mut emit_u8 = vec![0u8; (k_alpha + 1) * m_len];
        for a in 0..=k_alpha {
            for j in 0..m_len {
                // Keep values moderate so score stays < 255 across long targets and exercises real carries.
                let v = ((a * 29 + j * 113 + 7) % 9) as u8;
                emit_u8[a * m_len + j] = v;
            }
        }
        let seq: Vec<u8> = (0..seq_len)
            .map(|t| ((t * 13 + (t >> 5) * 7 + 1) % (k_alpha + 1)) as u8)
            .collect();
        let mut work_sc = vec![0u8; 2 * (m_len + 65)];
        let ref_sc = msv_u8(&seq, &emit_u8, m_len, k_alpha, 4, 4, 2, &mut work_sc, SIMD_SCALAR);

        // Also test score_batch with 3 targets of different lengths
        let mut flat = Vec::new();
        let mut offs = vec![0u64];
        flat.extend_from_slice(&seq[..seq_len.min(90)]);
        offs.push(flat.len() as u64);
        flat.extend_from_slice(&seq);
        offs.push(flat.len() as u64);
        flat.extend_from_slice(&seq[..seq_len.min(137)]);
        offs.push(flat.len() as u64);

        let ref_batch: Vec<u8> = (0..3)
            .map(|i| {
                let s = &flat[offs[i] as usize..offs[i + 1] as usize];
                msv_u8(s, &emit_u8, m_len, k_alpha, 4, 4, 2, &mut work_sc, SIMD_SCALAR)
            })
            .collect();

        for &lv in &levels {
            let prof = StripedMsvProfile::pack(&emit_u8, m_len, k_alpha, lv);
            let mut work = vec![0u8; prof.work_bytes()];
            assert_eq!(
                prof.score(&seq, 4, &mut work),
                ref_sc,
                "tiled MSV score mismatch m={m_len} s={seq_len} lv={lv}"
            );
            let mut out = vec![0u8; 3];
            prof.score_batch(&flat, &offs, 0, 3, 4, &mut out, &mut work);
            assert_eq!(out, ref_batch, "tiled MSV batch mismatch m={m_len} lv={lv}");
        }
    }
}

#[test]
fn viterbi_and_null2_tb_simd_bit_exact() {
    let cap = cpu_simd_level();
    let levels: Vec<i32> = if cap >= SIMD_AVX512 {
        vec![SIMD_SCALAR, SIMD_AVX2, SIMD_AVX512]
    } else if cap >= SIMD_AVX2 {
        vec![SIMD_SCALAR, SIMD_AVX2]
    } else {
        vec![SIMD_SCALAR]
    };

    for &(k_alpha, m_len, seq_len, gap_open, gap_ext) in &[
        (20usize, 7usize, 30usize, 1200i32, 400i32),
        (20, 8, 35, 1200, 400),
        (20, 9, 40, 1200, 400),
        (20, 15, 50, 900, 300),
        (20, 16, 50, 900, 300),
        (20, 17, 50, 900, 300),
        (20, 67, 140, 500, 150),  // low gap penalty -> heavy D-chain prefix-max
        (20, 129, 200, 0, 200),   // zero gap_open edge case
        (4, 80, 300, 1500, 500),  // DNA nhmmscan shape
    ] {
        let mut emit_i32 = vec![0i32; (k_alpha + 1) * m_len];
        for a in 0..=k_alpha {
            for j in 0..m_len {
                let h = ((a * 53 + j * 97 + 11) % 19) as i32 - 5;
                emit_i32[a * m_len + j] = h * 410;
            }
        }
        let seq: Vec<u8> = (0..seq_len).map(|t| ((t * 11 + 5) % (k_alpha + 1)) as u8).collect();
        let odds = precompute_emit_odds(&emit_i32, m_len, k_alpha);

        let mut work_i32 = vec![0i32; 4 * (m_len + 1)];
        let ref_vit = viterbi_i32(&seq, &emit_i32, m_len, k_alpha, gap_open, gap_ext, &mut work_i32, SIMD_SCALAR);
        let mut n2_ref_w = Null2Work::default();
        let ref_n2 = compute_null2_bias_fast(
            &seq, &emit_i32, None, m_len, k_alpha, gap_open, gap_ext,
            ref_vit.1, ref_vit.2, SIMD_SCALAR, &mut n2_ref_w,
        );

        for &lv in &levels {
            let v = viterbi_i32(&seq, &emit_i32, m_len, k_alpha, gap_open, gap_ext, &mut work_i32, lv);
            assert_eq!(v, ref_vit, "viterbi mismatch m={m_len} s={seq_len} go={gap_open} lv={lv}");
            let mut n2_w = Null2Work::default();
            let r = compute_null2_bias_fast(
                &seq, &emit_i32, Some(&odds), m_len, k_alpha, gap_open, gap_ext,
                v.1, v.2, lv, &mut n2_w,
            );
            assert_eq!(r.from_m, ref_n2.from_m, "null2 from_m mismatch m={m_len} lv={lv}");
            assert_eq!(r.from_t, ref_n2.from_t, "null2 from_t mismatch m={m_len} lv={lv}");
            assert!(
                (r.bias_bits - ref_n2.bias_bits).abs() <= 1e-12,
                "null2 bias mismatch: {} vs {} (m={m_len} lv={lv})",
                r.bias_bits,
                ref_n2.bias_bits
            );
        }
    }
}

#[test]
fn parallel_fasta_and_cli_subcommands_parity() {
    let base = std::env::var("PHMMER_TEST_TMP")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir().join("phmmer_fast_tests"));
    let dir = base.join(format!("cli_parity_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // 1. >1.1 MiB multi-record protein FASTA exercising parallel pread chunking
    let big_fa = dir.join("big_prot.fa");
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let mut txt = String::with_capacity(1_200_000);
    for i in 0..4200usize {
        txt.push_str(&format!(">seq_{:04} desc number {}\n", i, i));
        for k in 0..240usize {
            if k > 0 && k % 60 == 0 { txt.push('\n'); }
            txt.push(alphabet[(i * 7 + k * 3 + (k / 17)) % 20] as char);
        }
        txt.push('\n');
    }
    assert!(txt.len() > 1_048_576);
    fs::write(&big_fa, &txt).unwrap();

    let c1 = read_fasta_compact_aa(&big_fa, true, 1).unwrap();
    let c4 = read_fasta_compact_aa(&big_fa, true, 4).unwrap();
    let f1 = read_fasta_flat_aa(&big_fa).unwrap();
    assert_eq!(c1.len(), 4200);
    assert_eq!(c1.len(), c4.len());
    assert_eq!(c1.seqs_flat, c4.seqs_flat);
    assert_eq!(c1.offsets, c4.offsets);
    assert_eq!(c1.names_buf, c4.names_buf);
    assert_eq!(c1.descs_buf, c4.descs_buf);
    assert_eq!(c1.tag, c4.tag);
    assert_eq!(c1.tag, f1.tag);

    // 2. >1.1 MiB single-record FASTA (no interior '\n>') must terminate cleanly without hanging
    let single_fa = dir.join("single_1mb.fa");
    let mut s1 = String::with_capacity(1_150_000);
    s1.push_str(">giant_single desc\n");
    for _ in 0..19_000 {
        s1.push_str("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n");
    }
    assert!(s1.len() > 1_048_576);
    fs::write(&single_fa, &s1).unwrap();
    let cs1 = read_fasta_compact_aa(&single_fa, true, 1).unwrap();
    let cs4 = read_fasta_compact_aa(&single_fa, true, 4).unwrap();
    assert_eq!(cs1.len(), 1);
    assert_eq!(cs1.seqs_flat, cs4.seqs_flat);
    assert_eq!(cs1.tag, cs4.tag);

    // 3. CLI phmmer 1t scalar vs 4t auto exact byte parity
    let q_fa = dir.join("query.fa");
    let mut qtxt = String::from(">q0 test query\n");
    for k in 0..240usize {
        qtxt.push(alphabet[(17 * 7 + k * 3 + (k / 17)) % 20] as char);
    }
    qtxt.push('\n');
    fs::write(&q_fa, &qtxt).unwrap();

    let bin = PathBuf::from(env!("CARGO_BIN_EXE_phmmer-fast"));
    let out1 = dir.join("p1.out");
    let tbl1 = dir.join("p1.tbl");
    let out4 = dir.join("p4.out");
    let tbl4 = dir.join("p4.tbl");
    let st1 = Command::new(&bin)
        .args(["phmmer", "--cpu", "1", "--simd", "scalar", "-o", out1.to_str().unwrap(), "--tblout", tbl1.to_str().unwrap(), q_fa.to_str().unwrap(), big_fa.to_str().unwrap()])
        .output().unwrap();
    assert!(st1.status.success(), "phmmer 1t failed: {}", String::from_utf8_lossy(&st1.stderr));
    let st4 = Command::new(&bin)
        .args(["phmmer", "--cpu", "4", "--simd", "auto", "-o", out4.to_str().unwrap(), "--tblout", tbl4.to_str().unwrap(), q_fa.to_str().unwrap(), big_fa.to_str().unwrap()])
        .output().unwrap();
    assert!(st4.status.success(), "phmmer 4t failed: {}", String::from_utf8_lossy(&st4.stderr));
    assert_eq!(fs::read(&out1).unwrap(), fs::read(&out4).unwrap());
    assert_eq!(fs::read(&tbl1).unwrap(), fs::read(&tbl4).unwrap());

    // 4. Streaming hmmstat vs read_hmm_file exact parity + hmmfetch --index & fetch
    let hmm_p = dir.join("mini.hmm");
    fs::write(&hmm_p, "\
HMMER3/f [3.4 | Aug 2023]
NAME  mini_dna
ACC   DF00001.1
DESC  tiny dna test model
LENG  4
ALPH  DNA
NSEQ  10
EFFN  4.50
HMM          A        C        G        T
            m->m     m->i     m->d     i->m     i->i     d->m     d->d
  COMPO   1.38629  1.38629  1.38629  1.38629
          1.38629  1.38629  1.38629  1.38629
          0.02020  4.60517  4.60517  0.91629  0.51083  0.91629  0.51083
      1   0.35667  2.30259  2.30259  2.30259      1 a - -
          1.38629  1.38629  1.38629  1.38629
          0.02020  4.60517  4.60517  0.91629  0.51083  0.91629  0.51083
      2   2.30259  0.35667  2.30259  2.30259      2 c - -
          1.38629  1.38629  1.38629  1.38629
          0.02020  4.60517  4.60517  0.91629  0.51083  0.91629  0.51083
      3   2.30259  2.30259  0.35667  2.30259      3 g - -
          1.38629  1.38629  1.38629  1.38629
          0.02020  4.60517  4.60517  0.91629  0.51083  0.91629  0.51083
      4   2.30259  2.30259  2.30259  0.35667      4 t - -
          1.38629  1.38629  1.38629  1.38629
          0.00000        *        *  0.91629  0.51083  0.00000        *
//
").unwrap();
    let full = read_hmm_file(&hmm_p).unwrap();
    let mut streamed = Vec::new();
    stream_hmm_stats(&hmm_p, |s| { streamed.push(s); Ok(()) }).unwrap();
    assert_eq!(full.len(), 1);
    assert_eq!(streamed.len(), 1);
    assert_eq!(streamed[0].name, full[0].name);
    assert_eq!(streamed[0].m_len, full[0].m_len);
    assert!((streamed[0].relent - full[0].relent()).abs() < 1e-12);
    assert!((streamed[0].comp_kl - full[0].comp_kl()).abs() < 1e-12);

    let idx_st = Command::new(&bin).args(["hmmfetch", "--index", hmm_p.to_str().unwrap()]).output().unwrap();
    assert!(idx_st.status.success());
    let fet_st = Command::new(&bin).args(["hmmfetch", hmm_p.to_str().unwrap(), "DF00001.1"]).output().unwrap();
    assert!(fet_st.status.success());
    assert_eq!(fet_st.stdout, fs::read(&hmm_p).unwrap());

    // 5. nhmmscan 1t vs 4t exact parity
    let dna_fa = dir.join("dna.fna");
    let mut dtxt = String::new();
    for ci in 0..12 {
        dtxt.push_str(&format!(">contig_{ci}\nACGTACGTACGTACGTNNNNACGTACGTACGT\n"));
    }
    fs::write(&dna_fa, &dtxt).unwrap();
    let n1 = dir.join("n1.out");
    let n4 = dir.join("n4.out");
    assert!(Command::new(&bin).args(["nhmmscan", "--cpu", "1", "-E", "1000", "-o", n1.to_str().unwrap(), hmm_p.to_str().unwrap(), dna_fa.to_str().unwrap()]).output().unwrap().status.success());
    assert!(Command::new(&bin).args(["nhmmscan", "--cpu", "4", "-E", "1000", "-o", n4.to_str().unwrap(), hmm_p.to_str().unwrap(), dna_fa.to_str().unwrap()]).output().unwrap().status.success());
    assert_eq!(fs::read(&n1).unwrap(), fs::read(&n4).unwrap());

    // 6. --device gpu with hidden GPU must fail closed
    let gpu_fail = Command::new(&bin)
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(["phmmer", "--device", "gpu", q_fa.to_str().unwrap(), big_fa.to_str().unwrap()])
        .output().unwrap();
    assert!(!gpu_fail.status.success());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn msv_64bit_length_and_tiled_block_boundaries_no_narrowing() {
    // 1. Paired MSV n_min must not narrow 64-bit chromosome lengths (>= 2^31) to negative i32.
    let short_len = 17usize;
    let chr_2gib = (i32::MAX as usize) + 1;
    let chr_3gib = (i32::MAX as usize) + 1_000_000_000;
    assert_eq!(msv_pair_nmin(short_len, chr_2gib), short_len);
    assert_eq!(msv_pair_nmin(chr_2gib, short_len), short_len);
    assert_eq!(msv_pair_nmin(chr_2gib, chr_3gib), chr_2gib);

    // 2. Tiled block stepping must not overflow signed int32 near or past INT32_MAX.
    for &(len, exp_blocks, exp_last) in &[
        (0usize, 0usize, 0usize),
        (1, 1, 1),
        (4096, 1, 4096),
        (4097, 2, 1),
        ((i32::MAX as usize) - 4095, 524_287, 4096),
        ((i32::MAX as usize) - 4094, 524_288, 1),
        (i32::MAX as usize, 524_288, 4095),
        ((i32::MAX as usize) + 1, 524_288, 4096),
        ((i32::MAX as usize) + 4097, 524_289, 4096),
        ((i32::MAX as usize) + 4098, 524_290, 1),
    ] {
        let (nb, last) = msv_plan_blocks(len);
        assert_eq!((nb, last), (exp_blocks, exp_last), "block plan mismatch at len={len}");
    }

    // 3. Real paired AVX2 / AVX-512 / scalar MSV batch with asymmetric short+long targets
    let k_alpha = 4usize;
    let m_len = 64usize;
    let mut emit_u8 = vec![0u8; (k_alpha + 1) * m_len];
    for a in 0..=k_alpha {
        for j in 0..m_len {
            emit_u8[a * m_len + j] = ((a * 19 + j * 31 + 3) % 11) as u8;
        }
    }
    let s0: Vec<u8> = (0..13).map(|t| (t % 4) as u8).collect();
    let s1: Vec<u8> = (0..5000).map(|t| ((t * 3 + 1) % 4) as u8).collect();
    let mut flat = Vec::new();
    let mut offs = vec![0u64];
    flat.extend_from_slice(&s0);
    offs.push(flat.len() as u64);
    flat.extend_from_slice(&s1);
    offs.push(flat.len() as u64);

    let mut work_sc = vec![0u8; 2 * (m_len + 65)];
    let ref0 = msv_u8(&s0, &emit_u8, m_len, k_alpha, 4, 4, 2, &mut work_sc, SIMD_SCALAR);
    let ref1 = msv_u8(&s1, &emit_u8, m_len, k_alpha, 4, 4, 2, &mut work_sc, SIMD_SCALAR);

    let cap = cpu_simd_level();
    for lv in [SIMD_SCALAR, SIMD_AVX2, SIMD_AVX512] {
        if lv > cap {
            continue;
        }
        let prof = StripedMsvProfile::pack(&emit_u8, m_len, k_alpha, lv);
        let mut work = vec![0u8; prof.work_bytes()];
        let mut out = [0u8; 2];
        prof.score_batch(&flat, &offs, 0, 2, 4, &mut out, &mut work);
        assert_eq!(out, [ref0, ref1], "paired batch mismatch at lv={lv}");
    }
}

#[test]
fn compact_fasta_rejects_invalid_utf8_headers() {
    let dir = std::env::temp_dir().join(format!("phmmer_utf8_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // Small file (single-thread reader path) with non-UTF-8 byte 0xFF in sequence name.
    let bad_small = dir.join("bad_small.fa");
    let mut bytes = b">ok_seq good desc\nACDEFGHIKLMNPQRSTVWY\n>bad_".to_vec();
    bytes.push(0xFF);
    bytes.extend_from_slice(b"_id desc\nACDEFGHIKLMNPQRSTVWY\n");
    fs::write(&bad_small, &bytes).unwrap();

    assert!(read_fasta(&bad_small).is_err(), "read_fasta must reject invalid UTF-8 header");
    assert!(
        read_fasta_compact_aa(&bad_small, false, 1).is_err(),
        "read_fasta_compact_aa 1t must reject invalid UTF-8 header"
    );
    assert!(
        read_fasta_compact_dna(&bad_small, false, 1).is_err(),
        "read_fasta_compact_dna 1t must reject invalid UTF-8 header"
    );

    // >1.1 MiB file (parallel pread path) with invalid UTF-8 in a late record header.
    let bad_big = dir.join("bad_big.fa");
    let mut big = Vec::with_capacity(1_200_000);
    for i in 0..4200usize {
        big.extend_from_slice(format!(">seq_{i:04} ok\n").as_bytes());
        big.extend_from_slice(b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n");
        big.extend_from_slice(b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n");
        big.extend_from_slice(b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n");
        big.extend_from_slice(b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n");
    }
    big.extend_from_slice(b">late_bad_");
    big.push(0xFE);
    big.extend_from_slice(b" desc\nACDEFGHIKLMNPQRSTVWY\n");
    assert!(big.len() > 1_048_576);
    fs::write(&bad_big, &big).unwrap();

    assert!(
        read_fasta_compact_aa(&bad_big, false, 4).is_err(),
        "read_fasta_compact_aa 4t parallel must reject invalid UTF-8 header"
    );

    // CLI phmmer must fail closed instead of printing an empty-name hit.
    let q_fa = dir.join("q.fa");
    fs::write(&q_fa, ">q1\nACDEFGHIKLMNPQRSTVWY\n").unwrap();
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_phmmer-fast"));
    let st = Command::new(&bin)
        .args(["phmmer", "--cpu", "1", q_fa.to_str().unwrap(), bad_small.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!st.status.success(), "phmmer CLI must fail closed on invalid UTF-8 header");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn concurrent_first_compute_null2_bias_thread_safe() {
    use std::sync::{Arc, Barrier};

    let raw = b"AGSAGGSAGSAAGGSAGSAGGSAGSAAGGSAGSAGGSAGSAAGGSAGSAGGSAGSAAGGS\
                AGSAGGSAGSAAGGSAGSAGGSAGSAAGGSAGSAGGSAGSAAGGSAGSAGGSAGSAAGGS";
    let enc: Vec<u8> = raw.iter().map(|&b| encode_aa(b)).collect();
    let prof = build_single_seq_profile(
        "bias".into(), "-".into(), "".into(), &enc, 0.02, 0.4, "BLOSUM62",
    );
    let mut work_i32 = vec![0i32; 4 * (prof.m_len + 1)];
    let (_, em, et) = viterbi_i32(
        &enc, &prof.emit_i32, prof.m_len, prof.k_alpha,
        prof.gap_open, prof.gap_ext, &mut work_i32, SIMD_SCALAR,
    );

    let n_threads = 16usize;
    let barrier = Arc::new(Barrier::new(n_threads));
    let enc_arc = Arc::new(enc);
    let emit_arc = Arc::new(prof.emit_i32);
    let m_len = prof.m_len;
    let k_alpha = prof.k_alpha;
    let gap_open = prof.gap_open;
    let gap_ext = prof.gap_ext;

    let mut handles = Vec::with_capacity(n_threads);
    for _ in 0..n_threads {
        let b = Arc::clone(&barrier);
        let s = Arc::clone(&enc_arc);
        let e = Arc::clone(&emit_arc);
        handles.push(std::thread::spawn(move || {
            let mut w = Null2Work::default();
            b.wait();
            compute_null2_bias(&s, &e, m_len, k_alpha, gap_open, gap_ext, em, et, &mut w)
        }));
    }

    let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    let r0 = results[0];
    assert!(r0.bias_bits > 20.0);
    for (ti, r) in results.iter().enumerate() {
        assert_eq!(r.from_m, r0.from_m, "thread {ti} from_m mismatch");
        assert_eq!(r.from_t, r0.from_t, "thread {ti} from_t mismatch");
        assert!(
            (r.bias_bits - r0.bias_bits).abs() <= 1e-12,
            "thread {ti} bias_bits mismatch: {} vs {}",
            r.bias_bits,
            r0.bias_bits
        );
    }
}
