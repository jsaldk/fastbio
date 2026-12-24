use viennarna_fast::eval::{eval_structure, parse_dot_bracket};
use viennarna_fast::fold::fold_mfe;
use viennarna_fast::io::{gunzip, parse_eval_records, parse_fold_records};
use viennarna_fast::params::{EnergyParams, FoldConfig};
use viennarna_fast::pf::compute_pf;

const TRNA: &str =
    "GGGCUAUUAGCUCAGUUGGUUAGAGCGCACCCCUGAUAAGGGUGAGGUCGCUGAUUCGAAUUCAGCAUAGCCCA";

#[test]
fn test_trna_mfe_all_modes_self_consistent() {
    let cases: [(&str, FoldConfig); 9] = [
        ("default_d2", FoldConfig::default()),
        (
            "d0",
            FoldConfig {
                dangles: 0,
                ..Default::default()
            },
        ),
        (
            "d1",
            FoldConfig {
                dangles: 1,
                ..Default::default()
            },
        ),
        (
            "noLP",
            FoldConfig {
                no_lp: true,
                ..Default::default()
            },
        ),
        (
            "noGU",
            FoldConfig {
                no_gu: true,
                ..Default::default()
            },
        ),
        (
            "noClosingGU",
            FoldConfig {
                no_closing_gu: true,
                ..Default::default()
            },
        ),
        (
            "circ",
            FoldConfig {
                circ: true,
                ..Default::default()
            },
        ),
        (
            "temp25",
            FoldConfig {
                temp_c: 25.0,
                ..Default::default()
            },
        ),
        (
            "temp60",
            FoldConfig {
                temp_c: 60.0,
                ..Default::default()
            },
        ),
    ];

    for (name, cfg) in &cases {
        let params = EnergyParams::new(cfg.temp_c);
        let res = fold_mfe(TRNA, &params, cfg, 1);
        let ev = eval_structure(TRNA, &res.structure, &params, cfg, false).unwrap();
        assert_eq!(
            res.energy_dcal, ev.energy_dcal,
            "mode {name}: fold={} vs eval={} for {}",
            res.energy_dcal, ev.energy_dcal, res.structure
        );
    }

    // Known exact Turner 2004 MFE values for tRNA (verified against ViennaRNA 2.5.1):
    let p37 = EnergyParams::new(37.0);
    assert_eq!(fold_mfe(TRNA, &p37, &FoldConfig::default(), 1).energy_dcal, -2990);
    assert_eq!(
        fold_mfe(TRNA, &p37, &FoldConfig { dangles: 0, ..Default::default() }, 1).energy_dcal,
        -2820
    );
    assert_eq!(
        fold_mfe(TRNA, &p37, &FoldConfig { no_lp: true, ..Default::default() }, 1).energy_dcal,
        -2890
    );
    assert_eq!(
        fold_mfe(TRNA, &p37, &FoldConfig { circ: true, ..Default::default() }, 1).energy_dcal,
        -1950
    );
    let p25 = EnergyParams::new(25.0);
    assert_eq!(
        fold_mfe(TRNA, &p25, &FoldConfig { temp_c: 25.0, ..Default::default() }, 1).energy_dcal,
        -3760
    );
}

#[test]
fn test_trna_pf_and_mea() {
    let cfg = FoldConfig {
        partfunc: true,
        mea: true,
        ..Default::default()
    };
    let params = EnergyParams::new(37.0);
    let mfe = fold_mfe(TRNA, &params, &cfg, 1);
    let pf = compute_pf(TRNA, mfe.energy_dcal, &params, &cfg);
    // Exact Turner 2004 values: G_ens = -31.43, diversity = 19.35, centroid = -23.70, MEA = 52.26
    assert!((pf.ensemble_kcal - (-31.43)).abs() <= 0.01, "G_ens={}", pf.ensemble_kcal);
    assert!((pf.diversity - 19.35).abs() <= 0.05, "div={}", pf.diversity);
    assert_eq!(pf.centroid_dcal, -2370);
    assert!((pf.mea_score.unwrap() - 52.26).abs() <= 0.05, "MEA={:?}", pf.mea_score);
}

#[test]
fn test_tiled_parallel_equals_sequential_bit_exact() {
    // 650-nt deterministic pseudo-random RNA (triggers tiled parallel path >= 600 nt)
    let bases = [b'A', b'C', b'G', b'U'];
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut seq = String::with_capacity(650);
    for _ in 0..650 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        seq.push(bases[((state >> 32) & 3) as usize] as char);
    }
    let cfg = FoldConfig::default();
    let params = EnergyParams::new(37.0);
    let r1 = fold_mfe(&seq, &params, &cfg, 1);
    let r4 = fold_mfe(&seq, &params, &cfg, 4);
    assert_eq!(r1.energy_dcal, r4.energy_dcal);
    assert_eq!(r1.structure, r4.structure);
    let ev = eval_structure(&seq, &r1.structure, &params, &cfg, false).unwrap();
    assert_eq!(ev.energy_dcal, r1.energy_dcal);
}

#[test]
fn test_short_sequences_and_malformed_inputs() {
    let params = EnergyParams::new(37.0);
    let cfg = FoldConfig {
        partfunc: true,
        mea: true,
        ..Default::default()
    };
    for s in ["A", "ACGU", "GAAAC", "GGAAACC", "GGGGAAAACCCC"] {
        let r = fold_mfe(s, &params, &cfg, 1);
        let pf = compute_pf(s, r.energy_dcal, &params, &cfg);
        assert_eq!(r.structure.len(), s.len());
        assert_eq!(pf.centroid_struct.len(), s.len());
    }
    assert!(parse_dot_bracket("(((..))").is_err());
    assert!(parse_dot_bracket("((..)))").is_err());
    assert!(parse_dot_bracket("((..x))").is_err());
    assert!(eval_structure("GAAAC", "(....)", &params, &cfg, false).is_err());
}

#[test]
fn test_io_parsers_and_gzip() {
    let fa = b">seq1\nGGGCU\nAUUAG\n>seq2\nACGUACGU\n";
    let recs = parse_fold_records(fa).unwrap();
    assert_eq!(recs.len(), 2);
    assert_eq!(recs[0].seq, "GGGCUAUUAG");

    let ev = b">s1\nGAAAC\n(...) (5.40)\n";
    let erecs = parse_eval_records(ev).unwrap();
    assert_eq!(erecs.len(), 1);
    assert_eq!(erecs[0].structure, "(...)");

    // Pre-encoded minimal RFC 1952 gzip of b">t\nGAAAC\n" (stored deflate block)
    let gz: [u8; 32] = [
        0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03,
        0x01, 0x09, 0x00, 0xf6, 0xff,
        b'>', b't', b'\n', b'G', b'A', b'A', b'A', b'C', b'\n',
        0x00, 0x00, 0x00, 0x00, 0x09, 0x00, 0x00, 0x00,
    ];
    let plain = gunzip(&gz).unwrap();
    assert_eq!(plain, b">t\nGAAAC\n");
}
