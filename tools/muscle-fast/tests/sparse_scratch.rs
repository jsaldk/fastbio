//! Exercise SIMD tails, growth and reuse of sparse output buffers, and
//! consistency chunks with unequal pair dimensions.
use muscle_fast::fasta::SeqRecord;
use muscle_fast::ffi::mf_force_isa;
use muscle_fast::hmm::HmmParams;
use muscle_fast::mpc::{calc_posteriors_cpu, run_consistency_cpu, SparseMatrices};

fn assert_same(a: &SparseMatrices, b: &SparseMatrices) {
    assert_eq!(a.row_off, b.row_off);
    assert_eq!(a.ent_off, b.ent_off);
    assert_eq!(a.offsets, b.offsets);
    assert_eq!(a.trow_off, b.trow_off);
    assert_eq!(a.toffsets, b.toffsets);
    for (x, y) in [(&a.entries, &b.entries), (&a.tentries, &b.tentries)] {
        assert_eq!(x.len(), y.len());
        for (lhs, rhs) in x.iter().zip(y) {
            assert_eq!(lhs.col, rhs.col);
            assert_eq!(lhs.p.to_bits(), rhs.p.to_bits());
        }
    }
}

#[test]
fn ragged_posteriors_and_consistency_match_scalar_bits() {
    // Separate integration-test process because mf_force_isa is global.
    let hmm = HmmParams::from_defaults(false).to_pair_hmm();
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let seqs: Vec<_> = (0..20usize)
        .map(|i| {
            let len = if i == 3 { 201 } else { 6 + i * 7 % 33 };
            SeqRecord {
                label: format!("s{i}"),
                seq: (0..len).map(|j| alphabet[(j + i) % alphabet.len()]).collect(),
            }
        })
        .collect();
    unsafe { mf_force_isa(0) };
    let (ea, mut scalar) = calc_posteriors_cpu(&hmm, &seqs, 1);
    unsafe { mf_force_isa(-1) };
    let (other, mut native) = calc_posteriors_cpu(&hmm, &seqs, 4);
    assert!(!scalar.entries.is_empty());
    assert_eq!(ea.len(), other.len());
    for (x, y) in ea.iter().zip(&other) {
        assert_eq!(x.to_bits(), y.to_bits());
    }
    assert_same(&scalar, &native);
    unsafe { mf_force_isa(0) };
    run_consistency_cpu(&mut scalar, 2, 1);
    unsafe { mf_force_isa(-1) };
    run_consistency_cpu(&mut native, 2, 4);
    assert_same(&scalar, &native);
}
