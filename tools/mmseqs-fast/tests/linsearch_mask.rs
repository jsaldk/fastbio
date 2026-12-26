use mmseqs_fast::{cli, linsearch::linsearch_prefilter, matrix::SubMatrix, params::Params, seqdb::SeqDb};

fn settings(options: &[&str]) -> Params {
    let args: Vec<_> = options.iter().map(|s| s.to_string()).collect();
    cli::parse(&args, Params::easy_linsearch()).unwrap().params
}

#[test]
fn linear_mask_and_spacing_follow_the_workflow() {
    let easy = settings(&[]);
    let db = Params::linsearch();
    assert!(easy.spaced_kmer && easy.linsearch_target_mask && !easy.mask);
    assert!(!db.spaced_kmer && !db.linsearch_target_mask && !db.mask);
    let off = settings(&["--mask", "0", "--spaced-kmer-mode", "0"]);
    assert!(!off.spaced_kmer && !off.mask && !off.linsearch_target_mask);
    let both = settings(&["--mask", "1"]);
    assert!(both.mask && both.linsearch_target_mask);
}

#[test]
fn masking_precedes_selection_for_either_index_orientation() {
    let matrix = SubMatrix::blosum62(2.0, 0.0);
    for (qlen, tlen) in [(96, 128), (128, 96)] {
        let mut query = SeqDb::empty();
        let mut targets = SeqDb::empty();
        query.push_entry("query", &vec![b'A'; qlen], &matrix);
        targets.push_entry("target", &vec![b'A'; tlen], &matrix);
        let off = settings(&["--mask", "0"]);
        let easy = settings(&[]);
        for threads in [1, 4] {
            let unmasked = Params { threads, ..off.clone() };
            let masked = Params { threads, ..easy.clone() };
            assert_eq!(linsearch_prefilter(&query, &targets, &unmasked)[0].len(), 1);
            assert!(linsearch_prefilter(&query, &targets, &masked)[0].is_empty());
            assert_eq!(targets.raw_seq(0), vec![b'A'; tlen]);
            assert_eq!(query.raw_seq(0), vec![b'A'; qlen]);
        }
    }
}
