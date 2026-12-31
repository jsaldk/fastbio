use mmseqs_fast::{linsearch::run_linsearch, matrix::SubMatrix, params::Params, seqdb::SeqDb, workflow::Log};

#[test]
fn swap_serializes_identity_a_second_time() {
    // All substitutions have positive BLOSUM62 scores. The gapless optimum
    // has 99 identities in 197 columns and stores 0.502 on its first write.
    let m = SubMatrix::blosum62(2.0, 0.0);
    let mut query = SeqDb::empty();
    let mut target = SeqDb::empty();
    let letters = [b'I'; 197];
    let mut alternate = letters;
    for i in (1..197).step_by(2) {
        alternate[i] = b'V';
    }
    query.push_entry("query", &letters, &m);
    target.push_entry("target", &alternate, &m);
    for (result_direction, expected) in [(0, 0.502_f32), (1, 0.501_f32)] {
        let p = Params {
            threads: 1, device: "cpu".into(), result_direction,
            comp_bias_corr: false, ..Params::linsearch()
        };
        let hits = run_linsearch(&query, &target, &p, false, &Log::new(0));
        assert_eq!(hits[0].len(), 1);
        assert_eq!(hits[0][0].aln_len, 197);
        assert_eq!(hits[0][0].seq_id, expected);
    }
}
