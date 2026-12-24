use minced_fast::cli::{self, CliAction, DeviceMode, SimdOverride};
use minced_fast::crt::{self, CrtParams};
use minced_fast::fasta;
use minced_fast::format::{self, SeqCrisprResult};
use minced_fast::simd;

fn default_params() -> CrtParams {
    CrtParams {
        search_wl: 8,
        min_nr: 3,
        min_rl: 23,
        max_rl: 47,
        min_sl: 26,
        max_sl: 50,
    }
}

fn pseudo_dna(len: usize, mut seed: u64) -> Vec<u8> {
    const BASES: [u8; 4] = [b'A', b'C', b'G', b'T'];
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        out.push(BASES[((seed >> 33) & 3) as usize]);
    }
    out
}

#[test]
fn test_planted_crispr_scalar_vs_auto_exact() {
    let mut seq = pseudo_dna(150, 1);
    let rep = b"GTTTTAGAGCTATGCTGTTTTGAATGGTCC"; // 30 bp
    let sp1 = b"ACACAACCCAAACCCACACACACCCAAACCCACAC"; // 35 bp (A/C)
    let sp2 = b"GTGTGGGGTTTGGGGTGTGTGTTTGGGGTTGGGTG"; // 35 bp (G/T)
    let sp3 = b"CTAGCTAGCATCGATCGTAGCTAGCATCGATCAGT"; // 35 bp
    seq.push(b'G');
    let expected_start = seq.len();
    seq.extend_from_slice(rep);
    seq.extend_from_slice(sp1);
    seq.extend_from_slice(rep);
    seq.extend_from_slice(sp2);
    seq.extend_from_slice(rep);
    seq.extend_from_slice(sp3);
    seq.extend_from_slice(rep);
    seq.push(b'T');
    seq.extend_from_slice(&pseudo_dna(150, 2));

    let params = default_params();
    simd::set_simd_override(SimdOverride::Scalar);
    let mut s_buf = Vec::new();
    let res_scalar = crt::detect_contig_cpu(&seq, params, &mut s_buf);

    simd::set_simd_override(SimdOverride::Auto);
    let mut a_buf = Vec::new();
    let res_auto = crt::detect_contig_cpu(&seq, params, &mut a_buf);

    assert_eq!(res_scalar, res_auto);
    assert_eq!(res_scalar.len(), 1);
    assert_eq!(res_scalar[0].num_repeats(), 4);
    assert_eq!(res_scalar[0].repeat_len, 30);
    assert_eq!(res_scalar[0].repeat_starts[0], expected_start);
}

#[test]
fn test_identical_spacers_rejected() {
    let mut seq = pseudo_dna(120, 7);
    let rep = b"GTTTTAGAGCTATGCTGTTTTGAATGGTCC";
    let sp = b"ACACAACCCAAACCCACACACACCCAAACCCACAC";
    seq.push(b'G');
    seq.extend_from_slice(rep);
    seq.extend_from_slice(sp);
    seq.extend_from_slice(rep);
    seq.extend_from_slice(sp);
    seq.extend_from_slice(rep);
    seq.push(b'T');
    seq.extend_from_slice(&pseudo_dna(120, 8));

    let mut buf = Vec::new();
    let res = crt::detect_contig_cpu(&seq, default_params(), &mut buf);
    assert!(res.is_empty(), "tandem repeats with identical spacers must be rejected");
}

#[test]
fn test_all_n_rejected() {
    let mut seq = vec![b'A'; 100];
    let rep = vec![b'N'; 30];
    let sp1 = pseudo_dna(35, 11);
    let sp2 = pseudo_dna(35, 12);
    seq.extend_from_slice(&rep);
    seq.extend_from_slice(&sp1);
    seq.extend_from_slice(&rep);
    seq.extend_from_slice(&sp2);
    seq.extend_from_slice(&rep);
    seq.extend_from_slice(&vec![b'T'; 100]);

    let mut buf = Vec::new();
    let res = crt::detect_contig_cpu(&seq, default_params(), &mut buf);
    assert!(res.is_empty());
}

#[test]
fn test_cli_validation_fail_closed() {
    // Default device is CPU
    let args = vec!["in.fa".to_string()];
    match cli::parse_args(&args).unwrap() {
        CliAction::Run(cfg) => {
            assert_eq!(cfg.device, DeviceMode::Cpu);
            assert_eq!(cfg.search_wl, 8);
            assert_eq!(cfg.min_nr, 3);
            assert_eq!(cfg.min_rl, 23);
            assert_eq!(cfg.max_rl, 47);
            assert_eq!(cfg.min_sl, 26);
            assert_eq!(cfg.max_sl, 50);
        }
        _ => panic!("expected Run"),
    }

    // Invalid -searchWL must fail closed
    assert!(cli::parse_args(&["-searchWL".into(), "5".into(), "in.fa".into()]).is_err());
    assert!(cli::parse_args(&["-searchWL".into(), "10".into(), "in.fa".into()]).is_err());
    assert!(cli::parse_args(&["-searchWL".into(), "abc".into(), "in.fa".into()]).is_err());
    assert!(cli::parse_args(&["-bogus".into(), "in.fa".into()]).is_err());
    assert!(cli::parse_args(&["-minRL".into(), "50".into(), "-maxRL".into(), "40".into(), "in.fa".into()]).is_err());
}

#[test]
fn test_fasta_parse_and_formatting() {
    let raw = b">seq1 description text\nacgtacgt\nACGT\n>seq2\tmore\nTTTT\n";
    let recs = fasta::parse_fasta_bytes(raw);
    assert_eq!(recs.len(), 2);
    assert_eq!(recs[0].id, "seq1");
    assert_eq!(recs[0].seq, b"ACGTACGTACGT");
    assert_eq!(recs[1].id, "seq2");
    assert_eq!(recs[1].seq, b"TTTT");

    // Empty results produce empty GFF when header_per_seq=false
    let empty_res = vec![SeqCrisprResult {
        seq_id: "seq1".into(),
        seq_len: 12,
        arrays: vec![],
        elapsed_ms: 0,
    }];
    let seqs: Vec<&[u8]> = vec![recs[0].seq.as_slice()];
    let mut gff = String::new();
    format::format_gff(&empty_res, &seqs, false, false, &mut gff);
    assert!(gff.is_empty());
}

#[test]
fn test_regression_23a_post_flank_boundary_extension() {
    // Regression for #23A: 3 exact-seeded repeats have 2/3 (0.667 < 0.75) at col -1 (G, C, C).
    // A diverged 4th repeat (rescued by flank scan, with equal Levenshtein distance at a 1-bp
    // frame-shifted offset) also carries C at col -1, raising consensus to 3/4 (0.75) -> rl = 31.
    let mut seq = pseudo_dna(120, 99);
    seq.push(b'T');
    let expected_start = seq.len();
    let r0 = b"GGTTTCTAATGTACCGTAGAGGAGTTGAAAC"; // 31 bp (starts with G)
    let r1 = b"CGTTTCTAATGTACCGTAGAGGAGTTGAAAC"; // 31 bp (starts with C)
    let r2 = b"CGTTTCTAATGTACCGTAGAGGAGTTGAAAC"; // 31 bp (starts with C)
    let r3 = b"CGTTTCTAATGTACCGTGTGGAGTTAAAACA"; // 31 bp (starts with C, 4 subst vs r1)
    let sp0 = b"CAGAACAATAAGAGAGCCGATTGATGAGAACGCAGA";
    let sp1 = b"AGATATGATACACCTGAAACATTCTTTTACATGGAC";
    let sp2 = b"CCGGCGGATATAAAAATCGCCTACCTATACGCCGTAATGG";
    seq.extend_from_slice(r0);
    seq.extend_from_slice(sp0);
    seq.extend_from_slice(r1);
    seq.extend_from_slice(sp1);
    seq.extend_from_slice(r2);
    seq.extend_from_slice(sp2);
    seq.extend_from_slice(r3);
    seq.push(b'T');
    seq.extend_from_slice(&pseudo_dna(120, 100));

    let mut buf = Vec::new();
    let res = crt::detect_contig_cpu(&seq, default_params(), &mut buf);
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].num_repeats(), 4);
    assert_eq!(res[0].repeat_len, 31);
    assert_eq!(res[0].repeat_starts[0], expected_start);
    assert_eq!(
        &seq[res[0].repeat_starts[1]..res[0].repeat_starts[1] + res[0].repeat_len],
        r1
    );
    assert_eq!(
        &seq[res[0].repeat_starts[3]..res[0].repeat_starts[3] + res[0].repeat_len],
        r3
    );
}

#[test]
fn test_regression_repeat_at_contig_beginning() {
    // Partial repeat at contig index 0 followed by 4 full 36-bp repeats:
    // index-0 partial repeat is dropped so full 36-bp repeat length is recovered.
    let rep = b"GTTGTGGTTTGATGTCAATTAAGGATTTAGGATATT"; // 36 bp
    let sp0 = b"CCATGACCTTCTTTGTCAGTTCGGTTATGG";
    let sp1 = b"TACACAACAAAATTTATCGCGCATAGCGAA";
    let sp2 = b"TGTATCATTTTGTGGCCGTACAGTTGTTAC";
    let sp3 = b"AACATTAAGTATCATATCAAATACCCACAC";

    let mut seq = Vec::new();
    seq.extend_from_slice(&rep[11..]); // 25-bp partial repeat at pos 0
    seq.extend_from_slice(sp0);
    let expected_first_full = seq.len();
    seq.extend_from_slice(rep);
    seq.extend_from_slice(sp1);
    seq.extend_from_slice(rep);
    seq.extend_from_slice(sp2);
    seq.extend_from_slice(rep);
    seq.extend_from_slice(sp3);
    seq.extend_from_slice(rep);
    seq.extend_from_slice(&pseudo_dna(80, 55));

    let mut buf = Vec::new();
    let res = crt::detect_contig_cpu(&seq, default_params(), &mut buf);
    assert_eq!(res.len(), 1);
    assert_eq!(res[0].num_repeats(), 4);
    assert_eq!(res[0].repeat_len, 36);
    assert_eq!(res[0].repeat_starts[0], expected_first_full);

    // Full repeat starting at contig index 0 followed by 4 more repeats:
    // index-0 repeat is dropped (matching MinCED 0.4.2 FULL_REPEAT_AT_BEGINNING) and not re-added shifted at index 1.
    let mut seq_full = Vec::new();
    seq_full.extend_from_slice(rep);
    seq_full.extend_from_slice(sp0); // starts C, ends G
    let expected_second = seq_full.len();
    seq_full.extend_from_slice(rep);
    seq_full.extend_from_slice(b"G");
    seq_full.extend_from_slice(&sp1[1..]); // starts G, ends A
    seq_full.extend_from_slice(rep);
    seq_full.extend_from_slice(sp2); // starts T, ends C
    seq_full.extend_from_slice(rep);
    seq_full.extend_from_slice(sp3); // starts A, ends C
    seq_full.extend_from_slice(rep);
    seq_full.push(b'C'); // distinct 4th post-repeat base (G, T, A, C)
    seq_full.extend_from_slice(&pseudo_dna(80, 56));

    let res2 = crt::detect_contig_cpu(&seq_full, default_params(), &mut buf);
    assert_eq!(res2.len(), 1);
    assert_eq!(res2[0].num_repeats(), 4);
    assert_eq!(res2[0].repeat_len, 36);
    assert_eq!(res2[0].repeat_starts[0], expected_second);
}
