use rpsblast_fast::alphabet::{ascii_to_ncbistdaa, AA_SIZE};
use rpsblast_fast::gencode::{frame_aa_to_dna_coords, translate_dna, Strand};
use rpsblast_fast::karlin::{compute_length_adjustment, score_to_bits_and_evalue};
use rpsblast_fast::matrix::blosum62_table;
use rpsblast_fast::rpsdb::{write_rps_db, RpsDb, WriteDbParams, WriteProfile};
use rpsblast_fast::simd::{
    detect_simd_mode, gapped_pssm_xdrop, set_simd_mode, ungapped_xdrop_batch, GappedScratch,
    RpsUngapResult, RPS_SIMD_AVX2, RPS_SIMD_AVX512, RPS_SIMD_SCALAR,
};

#[test]
fn test_gencode_6frame_and_minus_coords() {
    // AAA + ATG GCT TGC (M A C) + GGG -> len 15
    let dna = b"AAAATGGCTTGCGGG";
    let frames = translate_dna(dna, 1, Strand::Both).unwrap();
    assert_eq!(frames.len(), 6);
    // Frame +1: K M A C G
    assert_eq!(frames[0].frame, 1);
    assert_eq!(frames[0].aa_stdaa[1], ascii_to_ncbistdaa(b'M'));
    assert_eq!(frames[0].aa_stdaa[2], ascii_to_ncbistdaa(b'A'));
    assert_eq!(frames[0].aa_stdaa[3], ascii_to_ncbistdaa(b'C'));
    // Coords for aa 1..=3 in frame +1: 4..=12
    assert_eq!(frame_aa_to_dna_coords(1, 15, 1, 3), (4, 12));
    // Minus strand frame -1 for aa 1..=3 on len 15: qstart=12, qend=4 (reversed!)
    assert_eq!(frame_aa_to_dna_coords(-1, 15, 1, 3), (12, 4));
}

#[test]
fn test_karlin_length_adj_matches_blast() {
    // Empirically verified against NCBI BLAST+ 2.9.0 rpsblast & rpstblastn:
    // rpsblast: qlen=446, dblen=1346, nseq=5 -> eff_sp=465276 (adj=40)
    let (adj, sp) = compute_length_adjustment(
        446,
        1346,
        5,
        0.0492,
        42.6,
        -30.0,
        1.90 / 0.267,
        0.140,
    );
    assert!((adj - 40).abs() <= 1, "adj={adj}, sp={sp}");
    let (bits, ev) = score_to_bits_and_evalue(39, 1.0, 0.267, 0.04138309, true, sp);
    assert!((bits - 19.62).abs() < 0.15, "bits={bits}");
    assert!(ev > 0.4 && ev < 0.9, "ev={ev}");
}

#[test]
fn test_rpsdb_write_read_roundtrip_and_simd_parity() {
    let dir = std::env::temp_dir().join(format!("rpsblast_fast_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let prefix = dir.join("tiny_db");
    let prefix_s = prefix.to_str().unwrap();

    let b62 = blosum62_table();
    let seq_str = b"MENILDLWNQALAQIEKKLSKPSFETWMKSTKAHSLQGDTLTITAPNEFARDWLESRYLH";
    let seq_stdaa: Vec<u8> = seq_str.iter().map(|&b| ascii_to_ncbistdaa(b)).collect();
    let mut pssm = vec![-1i32; seq_stdaa.len() * AA_SIZE];
    for (c, &aa) in seq_stdaa.iter().enumerate() {
        for a in 0..AA_SIZE {
            pssm[c * AA_SIZE + a] = b62[aa as usize][a];
        }
    }

    let prof = WriteProfile {
        id: "TEST_0001".to_string(),
        title: "Test enzyme profile".to_string(),
        seq_stdaa: seq_stdaa.clone(),
        pssm: pssm.clone(),
        freq_ratios: None,
        karlin_k: 0.0413,
    };
    write_rps_db(
        &[prof],
        &WriteDbParams {
            out_prefix: prefix_s,
            title: "Tiny DB",
            matrix_name: "BLOSUM62",
            gap_open: 11,
            gap_extend: 1,
            scale_factor: 1.0,
            threshold: 9.82,
            write_index: true,
        },
    )
    .unwrap();

    let db = RpsDb::load(prefix_s).unwrap();
    assert_eq!(db.profiles.len(), 1);
    assert_eq!(db.profiles[0].id, "TEST_0001");
    assert_eq!(db.profiles[0].len, seq_stdaa.len());
    assert_eq!(db.pssm[0..AA_SIZE], pssm[0..AA_SIZE]);

    // Verify exact parity across scalar, AVX2, AVX-512 SIMD modes
    let n = 20usize;
    let q_pos: Vec<i32> = (0..n).map(|k| (k as i32 * 2 + 4).min(55)).collect();
    let db_pos: Vec<i32> = q_pos.clone();
    let ps: Vec<i32> = vec![0; n];
    let pe: Vec<i32> = vec![seq_stdaa.len() as i32; n];

    set_simd_mode(RPS_SIMD_SCALAR);
    let mut ref_out = vec![RpsUngapResult::default(); n];
    ungapped_xdrop_batch(&seq_stdaa, &db.pssm, &q_pos, &db_pos, &ps, &pe, 15, &mut ref_out);
    let mut scratch = GappedScratch::new(128);
    let ref_gap = gapped_pssm_xdrop(&seq_stdaa, &db.pssm, seq_stdaa.len(), 10, 10, 1, 11, 1, 38, &mut scratch);

    let hw = detect_simd_mode();
    for mode in [RPS_SIMD_AVX2, RPS_SIMD_AVX512] {
        if mode > hw {
            continue;
        }
        set_simd_mode(mode);
        let mut out = vec![RpsUngapResult::default(); n];
        ungapped_xdrop_batch(&seq_stdaa, &db.pssm, &q_pos, &db_pos, &ps, &pe, 15, &mut out);
        for i in 0..n {
            assert_eq!(out[i].score, ref_out[i].score, "mode {mode} score mismatch at {i}");
            assert_eq!(out[i].q_start, ref_out[i].q_start);
            assert_eq!(out[i].q_end, ref_out[i].q_end);
        }
        let gap = gapped_pssm_xdrop(&seq_stdaa, &db.pssm, seq_stdaa.len(), 10, 10, 1, 11, 1, 38, &mut scratch);
        assert_eq!(gap.score, ref_gap.score, "mode {mode} gapped score mismatch");
        assert_eq!(gap.best_q, ref_gap.best_q);
        assert_eq!(gap.best_s, ref_gap.best_s);
    }

    let _ = std::fs::remove_dir_all(&dir);
}
