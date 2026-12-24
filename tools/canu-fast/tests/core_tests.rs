use canu_fast::assemble::{assemble_reads, compute_contiguity};
use canu_fast::cli::{parse_args, parse_genome_size, DeviceMode, SimdMode, StageMode};
use canu_fast::io::gzip_stored;
use canu_fast::overlap::{find_overlaps, OverlapParams};
use canu_fast::seq::{encode_seq, revcomp, Read};
use canu_fast::simd;

#[test]
fn test_genome_size_parsing() {
    assert_eq!(parse_genome_size("500k").unwrap(), 500_000);
    assert_eq!(parse_genome_size("4.7m").unwrap(), 4_700_000);
    assert_eq!(parse_genome_size("1.2G").unwrap(), 1_200_000_000);
    assert_eq!(parse_genome_size("123456").unwrap(), 123_456);
    assert!(parse_genome_size("0").is_err());
    assert!(parse_genome_size("abc").is_err());
}

#[test]
fn test_cli_parse_canu_flags() {
    let args = vec![
        "-p", "ecoli",
        "-d", "/var/tmp/out",
        "genomeSize=500k",
        "useGrid=false",
        "maxThreads=8",
        "stopOnReadQuality=false",
        "--simd", "avx2",
        "--device", "cpu",
        "-pacbio-raw", "reads.fasta",
    ]
    .into_iter()
    .map(String::from);
    let cfg = parse_args(args).unwrap();
    assert_eq!(cfg.prefix, "ecoli");
    assert_eq!(cfg.genome_size, 500_000);
    assert_eq!(cfg.threads, 8);
    assert!(!cfg.use_grid);
    assert!(!cfg.stop_on_read_quality);
    assert_eq!(cfg.simd, SimdMode::Avx2);
    assert_eq!(cfg.device, DeviceMode::Cpu);
    assert_eq!(cfg.stage, StageMode::All);
    assert_eq!(cfg.inputs.len(), 1);
}

#[test]
fn test_simd_parity_all_available() {
    let raw = b"ACGTacgtNnUuACGTACGTacgtGGGGCCCCAAAATTTTACGTacgtACGTACGTacgtNnACGTACGTACGTACGTacgtACGTACGTACGTACGTacgtACGTACGTACGTACGTacgtACG";
    let mut enc_scalar = vec![0u8; raw.len()];
    let mut enc_avx2 = vec![0u8; raw.len()];
    let mut enc_avx512 = vec![0u8; raw.len()];
    simd::encode_acgt(SimdMode::Scalar, raw, &mut enc_scalar);
    simd::encode_acgt(SimdMode::Avx2, raw, &mut enc_avx2);
    simd::encode_acgt(SimdMode::Avx512, raw, &mut enc_avx512);
    assert_eq!(enc_scalar, enc_avx2);
    assert_eq!(enc_scalar, enc_avx512);

    let rc_s = revcomp(SimdMode::Scalar, &enc_scalar);
    let rc_2 = revcomp(SimdMode::Avx2, &enc_scalar);
    let rc_5 = revcomp(SimdMode::Avx512, &enc_scalar);
    assert_eq!(rc_s, rc_2);
    assert_eq!(rc_s, rc_5);
    assert_eq!(revcomp(SimdMode::Scalar, &rc_s), enc_scalar);

    let mut a: Vec<u64> = (0..137).map(|i| i * 3 + 1).collect();
    let mut b: Vec<u64> = (0..129).map(|i| i * 2 + 1).collect();
    a.sort_unstable();
    b.sort_unstable();
    let cs = simd::sorted_u64_intersect(SimdMode::Scalar, &a, &b);
    let c2 = simd::sorted_u64_intersect(SimdMode::Avx2, &a, &b);
    let c5 = simd::sorted_u64_intersect(SimdMode::Avx512, &a, &b);
    assert_eq!(cs, c2);
    assert_eq!(cs, c5);
    assert!(cs > 0);

    let ms = simd::count_matches_u8(SimdMode::Scalar, &enc_scalar, &rc_s);
    let m2 = simd::count_matches_u8(SimdMode::Avx2, &enc_scalar, &rc_s);
    let m5 = simd::count_matches_u8(SimdMode::Avx512, &enc_scalar, &rc_s);
    assert_eq!(ms, m2);
    assert_eq!(ms, m5);
}

#[test]
fn test_gzip_stored_magic_and_trailer() {
    let payload = b">read1\nACGTACGTACGT\n";
    let gz = gzip_stored(payload);
    assert_eq!(&gz[0..2], &[0x1f, 0x8b]);
    assert_eq!(gz[2], 0x08);
    let len_trailer = u32::from_le_bytes(gz[gz.len() - 4..].try_into().unwrap());
    assert_eq!(len_trailer as usize, payload.len());
}

#[test]
fn test_tiny_assembly_roundtrip() {
    // Deterministic 12 kb synthetic genome
    let mut state: u64 = 0x1234_5678_9abc_def0;
    let mut genome = Vec::with_capacity(12_000);
    let bases = [b'A', b'C', b'G', b'T'];
    for _ in 0..12_000 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        genome.push(bases[((state >> 62) & 3) as usize]);
    }
    let g2 = encode_seq(SimdMode::Scalar, &genome);

    let mut reads = Vec::new();
    let mut pos = 0usize;
    let mut idx = 0usize;
    while pos < 12_000 {
        let end = (pos + 4000).min(12_000);
        if end - pos >= 2000 {
            let seq = if idx % 2 == 0 {
                g2[pos..end].to_vec()
            } else {
                revcomp(SimdMode::Scalar, &g2[pos..end])
            };
            reads.push(Read {
                id: format!("r{idx}"),
                seq,
            });
            idx += 1;
        }
        if end == 12_000 {
            break;
        }
        pos += 2000;
    }

    let params = OverlapParams::for_assembly(500);
    let (ovls, _) = find_overlaps(&reads, params, 2, SimdMode::Auto, DeviceMode::Cpu);
    assert!(!ovls.is_empty(), "expected overlaps across tiled reads");
    let res = assemble_reads(&reads, &ovls, params.max_overhang, SimdMode::Auto);
    let (nc, total, largest, n50) = compute_contiguity(&res.contigs);
    assert!(nc >= 1);
    assert!(total >= 11_000, "total={total}");
    assert!(largest >= 11_000, "largest={largest}");
    assert!(n50 >= 11_000, "n50={n50}");
}
