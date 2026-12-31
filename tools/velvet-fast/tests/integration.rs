use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};
use velvet_fast::assembly::{run_assembly, VelvetgOpts};
use velvet_fast::fast_graph::{run_assembly_fast_soa, FlatKmerIndex};
use velvet_fast::graph::{build_flat_kmers_cpu, build_kmer_table_cpu};
use velvet_fast::gzip::decompress_gzip;
use velvet_fast::seqio::ReadSet;
use velvet_fast::simd::{encode_dna, SimdMode};

fn tmp_dir(tag: &str) -> PathBuf {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!("velvet_fast_test_{tag}_{ns}"));
    fs::create_dir_all(&d).unwrap();
    d
}

fn synthetic_reads(genome: &[u8], read_len: usize, step: usize) -> ReadSet {
    let mut rs = ReadSet::new();
    let simd = SimdMode::Auto.resolve();
    let mut pos = 0;
    while pos + read_len <= genome.len() {
        let slice = &genome[pos..pos + read_len];
        let mut codes = vec![4u8; slice.len()];
        let valid = encode_dna(slice, &mut codes, simd);
        rs.valid_bases += valid as u64;
        rs.codes.extend_from_slice(&codes);
        rs.offsets.push(rs.codes.len() as u64);
        rs.categories.push(0);
        rs.is_mate2.push(false);
        pos += step;
    }
    rs
}

#[test]
fn simd_modes_agree_exactly() {
    let sample = b"ACGTacgtNNRYKMSWBDHVttttggggccccaaaaX!0123ACGTACGTACGTACGTacgtacgtacgtacgtACGTACGTACGTACGTacgtacgtacgtacgtNN";
    let mut out_scalar = vec![0u8; sample.len()];
    let vs = encode_dna(sample, &mut out_scalar, SimdMode::Scalar.resolve());

    let mut out_avx2 = vec![0u8; sample.len()];
    let v2 = encode_dna(sample, &mut out_avx2, SimdMode::Avx2.resolve());
    assert_eq!(out_scalar, out_avx2);
    assert_eq!(vs, v2);

    let mut out_512 = vec![0u8; sample.len()];
    let v5 = encode_dna(sample, &mut out_512, SimdMode::Avx512.resolve());
    assert_eq!(out_scalar, out_512);
    assert_eq!(vs, v5);
}

#[test]
fn linear_genome_assembles_single_contig_deterministically() {
    // Deterministic pseudo-random DNA genome (1200 bp)
    let bases = [b'A', b'C', b'G', b'T'];
    let mut state: u64 = 0x1234_5678_9ABC_DEF0;
    let mut genome = Vec::with_capacity(1200);
    for _ in 0..1200 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        genome.push(bases[((state >> 32) & 3) as usize]);
    }
    let rs = synthetic_reads(&genome, 60, 5);
    let mut t1 = build_kmer_table_cpu(&rs, 21, false, 1);
    let mut t4 = build_kmer_table_cpu(&rs, 21, false, 4);
    assert_eq!(t1.to_sorted_vec(), t4.to_sorted_vec());

    let opts = VelvetgOpts::new("unused".into());
    let r1 = run_assembly(&mut t1, &rs, &opts).unwrap();
    let r4 = run_assembly(&mut t4, &rs, &opts).unwrap();
    assert_eq!(r1.contigs.len(), 1);
    assert_eq!(r1.total_len, genome.len());
    assert_eq!(r1.contigs[0].seq, r4.contigs[0].seq);
}

#[test]
fn gzip_rejects_invalid_magic() {
    assert!(decompress_gzip(b"not gzip data").is_err());
}

#[test]
fn cli_fail_closed_on_bad_args() {
    let args = vec!["velvet-fast".into(), "--program".into(), "velveth".into(), "/nonexistent".into(), "20".into()];
    assert!(velvet_fast::cli::run(&args).is_err());

    let args2 = vec!["velvet-fast".into(), "--program".into(), "velveth".into(), "/nonexistent".into(), "21".into(), "-fastq".into(), "/definitely_missing_12345.fq".into()];
    assert!(velvet_fast::cli::run(&args2).is_err());

    let d = tmp_dir("missing_vidx");
    let args3 = vec!["velvet-fast".into(), "--program".into(), "velvetg".into(), d.to_string_lossy().into_owned()];
    assert!(velvet_fast::cli::run(&args3).is_err());
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn paired_end_error_reads_with_repeats_assemble_high_contiguity_auto() {
    let bases = [b'A', b'C', b'G', b'T'];
    let mut state: u64 = 0xCAFE_BABE_1234_5678;
    let mut next_u64 = || -> u64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        state
    };

    let mut genome = Vec::with_capacity(8000);
    for _ in 0..8000 {
        genome.push(bases[((next_u64() >> 32) & 3) as usize]);
    }
    // Embed a 50 bp exact repeat (> k=31, < read_len=125) and a 160 bp exact repeat (> read_len, < ins=350).
    let rep50 = genome[1800..1850].to_vec();
    genome[5200..5250].copy_from_slice(&rep50);
    let rep160 = genome[3200..3360].to_vec();
    genome[6500..6660].copy_from_slice(&rep160);

    let comp = |b: u8| match b {
        b'A' => b'T',
        b'C' => b'G',
        b'G' => b'C',
        _ => b'A',
    };

    let simd = SimdMode::Auto.resolve();
    let mut rs = ReadSet::new();
    let read_len = 125usize;
    let ins = 350usize;
    let n_pairs = (genome.len() * 20) / (2 * read_len);
    for _ in 0..n_pairs {
        let pos = (next_u64() as usize) % (genome.len() - ins);
        let mut r1 = genome[pos..pos + read_len].to_vec();
        let mut r2: Vec<u8> = genome[pos + ins - read_len..pos + ins]
            .iter()
            .rev()
            .map(|&b| comp(b))
            .collect();
        // Inject ~0.2% per-base substitutions creating >32-kmer error tips and bubbles.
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
        for (seq, mate2) in [(&r1, false), (&r2, true)] {
            let mut codes = vec![4u8; seq.len()];
            let valid = encode_dna(seq, &mut codes, simd);
            rs.valid_bases += valid as u64;
            rs.codes.extend_from_slice(&codes);
            rs.offsets.push(rs.codes.len() as u64);
            rs.categories.push(1);
            rs.is_mate2.push(mate2);
        }
    }

    let flat1 = build_flat_kmers_cpu(&rs, 31, false, 1);
    let flat4 = build_flat_kmers_cpu(&rs, 31, false, 4);
    assert_eq!(flat1, flat4, "1t vs 4t k-mer tables must match bit-for-bit");

    let mut opts = VelvetgOpts::new("unused".into());
    opts.exp_cov_auto = true;
    opts.cov_cutoff_auto = true;

    let r1 = run_assembly_fast_soa(FlatKmerIndex::from_sorted_flat(31, &flat1), &rs, &opts, 1).unwrap();
    let r4 = run_assembly_fast_soa(FlatKmerIndex::from_sorted_flat(31, &flat4), &rs, &opts, 4).unwrap();
    assert_eq!(r1.contigs.len(), r4.contigs.len());
    for (a, b) in r1.contigs.iter().zip(r4.contigs.iter()) {
        assert_eq!(a.seq, b.seq, "1t vs 4t contigs must be bit-exact");
    }
    assert!(
        r1.n50 >= 6000,
        "expected N50 >= 6000 on 8kb repeat+error PE genome with -exp_cov auto -cov_cutoff auto, got N50={} ctgs={} total={}",
        r1.n50,
        r1.contigs.len(),
        r1.total_len
    );
    assert!(
        r1.total_len >= 7800,
        "expected total_len >= 7800 without low-cov trough loss, got {}",
        r1.total_len
    );
}
