//! Linear search and ordinary search have different candidate budgets.
use mmseqs_fast::{cli, linsearch::linsearch_prefilter, matrix::SubMatrix, params::Params, seqdb::SeqDb};

#[test]
fn linear_search_keeps_candidates_after_rank_300_unless_explicitly_capped() {
    let matrix = SubMatrix::blosum62(2.0, 0.0);
    let mut query = SeqDb::empty();
    let mut targets = SeqDb::empty();
    let letters = b"ACDEFGHIKLMNPQRSTVWY";
    query.push_entry("query", letters, &matrix);
    // Identical scores force target ID to break every tie.
    for i in 0..305 {
        targets.push_entry(&format!("t{i}"), letters, &matrix);
    }

    assert_eq!(Params::easy_search().max_seqs, 300);
    assert_eq!(Params::default().max_seqs, 300);
    for mut defaults in [Params::easy_linsearch(), Params::linsearch()] {
        for threads in [1, 4] {
            defaults.threads = threads;
            for (cap, expected) in [(None, 305), (Some("0"), 305), (Some("300"), 300), (Some("1"), 1)] {
                let mut args = vec!["q".to_string(), "t".into(), "out".into(), "tmp".into()];
                if let Some(value) = cap {
                    args.extend(["--max-seqs".to_string(), value.to_string()]);
                }
                let params = cli::parse(&args, defaults.clone()).unwrap().params;
                let rows = linsearch_prefilter(&query, &targets, &params);
                let ids: Vec<_> = rows[0].iter().map(|hit| hit.target).collect();
                assert_eq!(ids, (0..expected).collect::<Vec<u32>>());
            }
        }
    }
}
