use fasta3_fast::align::{traceback_banded_sw, traceback_sw};
use fasta3_fast::cli::{parse_args, CliAction, Program};
use fasta3_fast::fasta::parse_fasta_bytes;
use fasta3_fast::fasta_heur::{fasta_band_half, fasta_score_target, FastaScratch, QueryKtupIndex};
use fasta3_fast::matrix::{blosum50, blosum62, dna_5_4, pam120, pam250, reverse_complement, SeqKind};
use fasta3_fast::simd::{detect_simd, sw_banded_scalar, sw_scalar, SwProfile, SIMD_AVX2, SIMD_AVX512, SIMD_SCALAR};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn gen_seq(&mut self, len: usize, alpha: u8) -> Vec<u8> {
        (0..len).map(|_| ((self.next() >> 33) % alpha as u64) as u8).collect()
    }
}

#[test]
fn test_simd_exact_parity_against_scalar_all_matrices() {
    let detected = detect_simd();
    let modes: Vec<i32> = if detected >= SIMD_AVX512 {
        vec![SIMD_SCALAR, SIMD_AVX2, SIMD_AVX512]
    } else if detected >= SIMD_AVX2 {
        vec![SIMD_SCALAR, SIMD_AVX2]
    } else {
        vec![SIMD_SCALAR]
    };

    let mats = vec![
        (blosum50(), 12, 2),
        (blosum62(false), 8, 1),
        (blosum62(true), 11, 1),
        (pam250(), 12, 2),
        (pam120(), 20, 3),
        (dna_5_4(), 16, 4),
    ];

    let mut rng = Rng(0xDEADBEEF_12345678);
    let mut scratch = Vec::new();

    for (mat, gf, ge) in &mats {
        let q_lens = [1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 199, 350];
        for &qlen in &q_lens {
            let q = rng.gen_seq(qlen, mat.alpha_size as u8);
            // Build diverse targets: random, exact copy (forces u8 saturation!), gapped copies, short/long
            let mut targets: Vec<Vec<u8>> = Vec::new();
            targets.push(q.clone());
            // High-scoring doubled copy (tests u8 -> i16 fallback!)
            let mut doubled = q.clone();
            doubled.extend_from_slice(&q);
            targets.push(doubled);
            // Copy with 1, 2, 5, 17-residue gaps (tests lazy-F across stripe boundaries!)
            if qlen > 20 {
                let mut g1 = q.clone();
                g1.remove(qlen / 2);
                targets.push(g1);

                let mut g5 = q.clone();
                for _ in 0..5 {
                    g5.remove(qlen / 3);
                }
                targets.push(g5);

                let mut ins = q.clone();
                for k in 0..17 {
                    ins.insert(qlen / 2, (k % mat.alpha_size) as u8);
                }
                targets.push(ins);
            }
            for _ in 0..12 {
                let tlen = 1 + ((rng.next() >> 33) % 300) as usize;
                targets.push(rng.gen_seq(tlen, mat.alpha_size as u8));
            }

            let mut t_concat = Vec::new();
            let mut t_offsets = Vec::new();
            let mut t_lens = Vec::new();
            for t in &targets {
                t_offsets.push(t_concat.len() as u64);
                t_concat.extend_from_slice(t);
                t_lens.push(t.len() as u32);
            }

            let expected: Vec<i32> = targets
                .iter()
                .map(|t| sw_scalar(&q, t, &mat.scores, mat.alpha_size, *gf, *ge, &mut scratch))
                .collect();

            for &mode in &modes {
                let prof = SwProfile::new(&q, &mat.scores, mat.alpha_size, *gf, *ge, mode)
                    .expect("profile creation failed");
                let mut got = vec![0i32; targets.len()];
                prof.score_batch(&t_concat, &t_offsets, &t_lens, &mut got);
                assert_eq!(
                    got, expected,
                    "SIMD mode {mode} mismatch vs scalar for matrix {} qlen={qlen}",
                    mat.name
                );
            }
        }
    }
}

#[test]
fn test_gotoh_traceback_score_matches_sw_and_banded() {
    let mat = blosum50();
    let mut rng = Rng(0xCAFEBABE_99887766);
    let mut scratch = Vec::new();

    for case in 0..50 {
        let qlen = 15 + (case * 7) % 120;
        let tlen = 15 + (case * 11) % 140;
        let q = rng.gen_seq(qlen, 20);
        let mut t = if case % 3 == 0 {
            // Homologous mutated + gapped copy
            let mut v = q.clone();
            if v.len() > 10 {
                v.remove(v.len() / 2);
                v.remove(v.len() / 2);
                v.insert(3, 17);
                v[0] = (v[0] + 1) % 20;
            }
            v
        } else {
            rng.gen_seq(tlen, 20)
        };
        if t.is_empty() {
            t.push(0);
        }

        let sc = sw_scalar(&q, &t, &mat.scores, mat.alpha_size, 12, 2, &mut scratch);
        let aln = traceback_sw(&q, &t, &mat, 12, 2);
        assert_eq!(aln.score, sc, "traceback_sw score mismatch on case {case}");

        // Verify alignment string actually scores to `aln.score` under BL50 -12/-2!
        if aln.score > 0 {
            let mut recomputed = 0i32;
            let mut in_q_gap = false;
            let mut in_t_gap = false;
            for idx in 0..aln.aln_len {
                let qc = aln.q_aln[idx];
                let tc = aln.t_aln[idx];
                if qc == b'-' {
                    recomputed -= if in_q_gap { 2 } else { 12 };
                    in_q_gap = true;
                    in_t_gap = false;
                } else if tc == b'-' {
                    recomputed -= if in_t_gap { 2 } else { 12 };
                    in_t_gap = true;
                    in_q_gap = false;
                } else {
                    in_q_gap = false;
                    in_t_gap = false;
                    let qi = fasta3_fast::matrix::encode_protein_byte(qc);
                    let ti = fasta3_fast::matrix::encode_protein_byte(tc);
                    recomputed += mat.score(qi, ti);
                }
            }
            assert_eq!(
                recomputed, aln.score,
                "recomputed alignment score {recomputed} != DP score {} on case {case}",
                aln.score
            );
        }

        // Also test banded SW & banded traceback agreement
        let d_center = (t.len() as i32 - q.len() as i32) / 2;
        let bsc = sw_banded_scalar(&q, &t, &mat.scores, mat.alpha_size, 12, 2, d_center, 16, &mut scratch);
        let baln = traceback_banded_sw(&q, &t, &mat, 12, 2, d_center, 16);
        assert_eq!(baln.score, bsc, "banded traceback score mismatch on case {case}");
    }
}

#[test]
fn test_fasta_known_oracle_scores() {
    let raw_q = b">q1\nACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n";
    let raw_db = b">t_exact\nACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n>t_gap1\nACDEFGHIKLMNPQRSTVWACDEFGHIKLMNPQRSTVWY\n>t_gap2\nACDEFGHIKLMNPQRSTVACDEFGHIKLMNPQRSTVWY\n>t_gap3\nACDEFGHIKLMNPQRSTACDEFGHIKLMNPQRSTVWY\n>t_sub\nGCDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n";
    let qdb = parse_fasta_bytes(raw_q, SeqKind::Protein).unwrap();
    let tdb = parse_fasta_bytes(raw_db, SeqKind::Protein).unwrap();
    let mat = blosum50();
    let mut scratch = Vec::new();
    let got: Vec<i32> = (0..tdb.len())
        .map(|i| sw_scalar(qdb.seq(0), tdb.seq(i), &mat.scores, mat.alpha_size, 12, 2, &mut scratch))
        .collect();
    // Exact verified ssearch34 BL50 -12/-2 oracle scores!
    assert_eq!(got, vec![300, 280, 263, 256, 295]);

    // Verify FASTA heuristic finds identical opt scores on these homologs
    let qidx = QueryKtupIndex::build(qdb.seq(0), SeqKind::Protein, 2, &mat);
    let mut ws = FastaScratch::new();
    let bh = fasta_band_half(false, 2);
    let f_got: Vec<i32> = (0..tdb.len())
        .map(|i| fasta_score_target(qdb.seq(0), &qidx, tdb.seq(i), &mat, 12, 2, 20, bh, &mut ws).opt)
        .collect();
    assert_eq!(f_got, vec![300, 280, 263, 256, 295]);
}

#[test]
fn test_dna_reverse_complement_and_cli_fail_closed() {
    let qdb = parse_fasta_bytes(b">d1\nACGTACGT\n", SeqKind::Dna).unwrap();
    let rc = reverse_complement(qdb.seq(0));
    assert_eq!(rc, qdb.seq(0)); // ACGTACGT is self-reverse-complementary

    // Missing files must fail closed
    let args: Vec<String> = vec![
        "ssearch34".into(),
        "/nonexistent_query_xyz.fa".into(),
        "/nonexistent_db_xyz.fa".into(),
    ];
    assert!(parse_args(&args).is_err());

    // Help succeeds
    let help_args: Vec<String> = vec!["fasta34".into(), "--help".into()];
    assert!(matches!(parse_args(&help_args), Ok(CliAction::Help(_))));

    // Unknown flag fails closed
    let bad_args: Vec<String> = vec!["ssearch34".into(), "--bogus-flag".into()];
    assert!(parse_args(&bad_args).is_err());
    let _ = Program::Ssearch;
}
