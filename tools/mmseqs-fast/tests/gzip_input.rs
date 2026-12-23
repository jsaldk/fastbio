use mmseqs_fast::matrix::SubMatrix;
use mmseqs_fast::seqdb::SeqDb;

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{}", env!("CARGO_MANIFEST_DIR"), name)
}

#[test]
fn gzip_and_plain_fasta_agree() {
    let m = SubMatrix::blosum62(2.0, 0.0);
    let plain = SeqDb::read_fasta(&fixture("synth.fasta"), &m).unwrap();
    for gz in ["synth.fasta.gz", "synth_stored.fasta.gz"] {
        let z = SeqDb::read_fasta(&fixture(gz), &m).unwrap();
        assert_eq!(plain.hdr_buf, z.hdr_buf, "{gz}");
        assert_eq!(plain.hdr_off, z.hdr_off, "{gz}");
        assert_eq!(plain.raw, z.raw, "{gz}");
    }
    assert_eq!(plain.n(), 60);
}
