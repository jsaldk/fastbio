use soapdenovo2_fast::graph::simplify_and_assemble;
use soapdenovo2_fast::kmer::{canonical_u64, count_edges_cpu_k31, revcomp_seq, revcomp_u64};
use soapdenovo2_fast::reads::ReadStore;
use soapdenovo2_fast::simd::{encode_dna_2bit, extract_canon_edges_u64, set_simd_mode, SimdMode};

#[test]
fn test_simd_encode_and_edge_parity() {
    let seq = b"acgtACGTuUnNxXACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT";
    let mut out_scalar = vec![0u8; seq.len()];
    let mut out_cur = vec![0u8; seq.len()];

    set_simd_mode(SimdMode::Scalar).unwrap();
    encode_dna_2bit(seq, &mut out_scalar);
    assert_eq!(&out_scalar[0..4], &[0, 1, 2, 3]);
    assert_eq!(&out_scalar[4..8], &[0, 1, 2, 3]);
    assert_eq!(&out_scalar[8..10], &[3, 3]);
    assert_eq!(&out_scalar[10..14], &[255, 255, 255, 255]);

    for mode in [SimdMode::Avx2, SimdMode::Avx512] {
        if set_simd_mode(mode).is_ok() {
            encode_dna_2bit(seq, &mut out_cur);
            assert_eq!(out_scalar, out_cur, "mismatch for {:?}", mode);

            let mut scratch = Vec::new();
            let mut e_s = Vec::new();
            let mut e_m = Vec::new();
            set_simd_mode(SimdMode::Scalar).unwrap();
            extract_canon_edges_u64(seq, 21, &mut scratch, &mut e_s);
            set_simd_mode(mode).unwrap();
            extract_canon_edges_u64(seq, 21, &mut scratch, &mut e_m);
            assert_eq!(e_s, e_m, "edge mismatch for {:?}", mode);
        }
    }
    let _ = set_simd_mode(SimdMode::Auto);
}

#[test]
fn test_revcomp_canonical_involution() {
    let v = 0x1b39_a4c2_0f1e_d728u64;
    for len in [14usize, 22, 32] {
        let mask = if len == 32 {
            u64::MAX
        } else {
            (1u64 << (2 * len)) - 1
        };
        let x = v & mask;
        let rc = revcomp_u64(x, len);
        assert_eq!(revcomp_u64(rc, len), x);
        assert_eq!(canonical_u64(x, len), canonical_u64(rc, len));
    }
}

#[test]
fn test_unitig_assembly_linear_genome() {
    // Construct a deterministic 300 bp synthetic genome and perfect 50 bp reads at 10x coverage.
    let mut genome = Vec::new();
    let bases = [b'A', b'C', b'G', b'T'];
    let mut rng: u64 = 0x1234_5678_9abc_def0;
    for _ in 0..300 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        genome.push(bases[((rng >> 32) & 3) as usize]);
    }
    let mut store = ReadStore::new();
    for start in (0..=250).step_by(5) {
        let r = &genome[start..start + 50];
        store.bytes.extend_from_slice(r);
        store.offsets.push(store.bytes.len() as u64);
    }
    let e1 = count_edges_cpu_k31(&store, 21, 1, 1);
    let e4 = count_edges_cpu_k31(&store, 21, 4, 1);
    assert_eq!(e1, e4, "thread determinism failed");

    let contigs = simplify_and_assemble(&e1, 21, 0, 1, 50);
    assert_eq!(contigs.len(), 1, "expected 1 contiguous unitig, got {}", contigs.len());
    let rc = revcomp_seq(&genome);
    let expected = if rc < genome { rc } else { genome };
    assert_eq!(contigs[0].seq, expected);
}

#[test]
fn test_map_reverse_strand_insert_size_exact() {
    use soapdenovo2_fast::graph::Contig;
    use soapdenovo2_fast::reads::LibReads;
    use soapdenovo2_fast::scaffold::map_reads_to_contigs;

    let mut contig_seq = Vec::with_capacity(600);
    let bases = [b'A', b'C', b'G', b'T'];
    let mut rng: u64 = 0xdead_beef_cafe_babe;
    for _ in 0..600 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        contig_seq.push(bases[((rng >> 32) & 3) as usize]);
    }
    let contig = Contig {
        id: 1,
        seq: contig_seq.clone(),
        cov: 30.0,
    };

    // Build a PE pair spanning [100..450] (insert = 350 bp), with an N at the start of R2
    // so its first anchor k-mer is offset deep inside the read, catching any rev-strand offset bug.
    let r1 = contig_seq[100..200].to_vec();
    let mut r2 = revcomp_seq(&contig_seq[350..450]);
    for b in &mut r2[..35] {
        *b = b'N';
    }

    let mut store = ReadStore::new();
    let s1 = store.n_reads();
    store.bytes.extend_from_slice(&r1);
    store.offsets.push(store.bytes.len() as u64);
    let s2 = store.n_reads();
    store.bytes.extend_from_slice(&r2);
    store.offsets.push(store.bytes.len() as u64);
    store.libs.push(LibReads {
        avg_ins: 350,
        reverse_seq: false,
        asm_flags: 3,
        rank: 1,
        paired_r1_start: s1,
        paired_r2_start: s2,
        paired_count: 1,
        single_start: 0,
        single_count: 0,
    });

    let mr = map_reads_to_contigs(&[contig], &store, 21, 100);
    assert_eq!(mr.mapped_pairs, 1);
    assert_eq!(mr.est_avg_ins, 350, "expected exact 350bp insert, got {}", mr.est_avg_ins);
}
