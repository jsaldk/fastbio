use crate::annot::{annotate_hits_parallel, parse_and_filter_seed_hits, parse_go_evidence, AnnotParams, TargetOrthologs};
use crate::db::AnnotIndex;
use crate::output::write_annotations;
use crate::sha256::sha256_hex;
use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("eggnog_fast_test_{tag}_{nanos}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_fixture_tsv(dir: &std::path::Path) {
    fs::write(dir.join("version.txt"), "5.0.2\n").unwrap();
    fs::write(
        dir.join("taxa.tsv"),
        "9606\tHomo sapiens\n10090\tMus musculus\n7227\tDrosophila melanogaster\n",
    )
    .unwrap();
    fs::write(
        dir.join("og.tsv"),
        "COG0001\t1\tCOG0001\tAlpha-amylase catalytic protein\tG\n\
         28N9Q\t33208\t28N9Q\tMetazoan amylase family\tG\n",
    )
    .unwrap();
    fs::write(
        dir.join("events.tsv"),
        "10\t33208\t9606.P1\t10090.M1\n\
         11\t33208\t9606.P1\t10090.M2,10090.M3\n\
         12\t1\t9606.P1\t7227.D1\n",
    )
    .unwrap();
    // name ogs orthoindex pname gos ec ko pathway module reaction rclass brite tc cazy bigg pfam
    // eggNOG lists OGs from root (broad) to narrowest taxon level
    fs::write(
        dir.join("prots.tsv"),
        "9606.P1\tCOG0001@1|root,28N9Q@33208|Metazoa\t10,12\tAMY1\tP|GO:0004556|IDA,P|GO:0005975|IEA\t3.2.1.1\tko:K01176\tko00500\tM00001\tR02110\tRC00001\tko01000\t-\tGH13\t-\tAlpha-amylase,RareDom\n\
         10090.M1\tCOG0001@1|root,28N9Q@33208|Metazoa\t10\tAMY1\tP|GO:0004556|EXP,F|GO:0003824|IBA\t3.2.1.1\tko:K01176\tko00500\t-\t-\t-\t-\t-\tGH13\t-\tAlpha-amylase\n\
         7227.D1\tCOG0001@1|root\t12\tAMY_DM\tP|GO:0005975|ISS\t3.2.1.2\tko:K01177\t-\t-\t-\t-\t-\t-\tGH13\t-\tSharedFam\n",
    )
    .unwrap();
}

#[test]
fn sha256_known_vector() {
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn enmx_roundtrip_and_checksum_validation() {
    let dir = temp_dir("enmx");
    write_fixture_tsv(&dir);
    let idx = AnnotIndex::from_tsv_dir(&dir).unwrap();
    assert_eq!(idx.prot_count(), 3);
    assert_eq!(idx.og_count(), 2);
    assert_eq!(idx.event_count(), 3);

    let bin = dir.join("test.enmx");
    idx.save_enmx(&bin).unwrap();
    let loaded = AnnotIndex::load_enmx(&bin).unwrap();
    assert_eq!(loaded.content_sha256, idx.content_sha256);
    assert!(loaded.get_prot("9606.P1").is_some());
    assert!(loaded.get_prot("missing").is_none());

    // Tampering a byte must trigger checksum failure
    let mut raw = fs::read(&bin).unwrap();
    let last = raw.len() - 1;
    raw[last] ^= 0xff;
    fs::write(&bin, &raw).unwrap();
    assert!(AnnotIndex::load_enmx(&bin).is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn seed_filtering_and_annotation_semantics() {
    let dir = temp_dir("annot");
    write_fixture_tsv(&dir);
    let hits_file = dir.join("hits.tsv");
    fs::write(
        &hits_file,
        "q1\t9606.P1\t1e-50\t200.0\n\
         q1\t10090.M1\t1e-20\t120.0\n\
         q_low\t9606.P1\t1e-1\t40.0\n\
         q_nohit\tmissing.X1\t1e-40\t150.0\n",
    )
    .unwrap();

    let (hits, total) = parse_and_filter_seed_hits(&hits_file, 0.001, 60.0).unwrap();
    assert_eq!(total, 4);
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].query, "q1");
    assert_eq!(hits[0].seed_ortholog, "9606.P1");

    let db = AnnotIndex::from_tsv_dir(&dir).unwrap();
    let params = AnnotParams {
        tax_scope: Some("33208".to_string()),
        target_orthologs: TargetOrthologs::One2One,
        target_taxa: None,
        excluded_taxa: None,
        target_go_ev: parse_go_evidence("non-electronic"),
        excluded_go_ev: None,
        cpu: 1,
    };
    let rows = annotate_hits_parallel(&hits, &db, &params);
    assert_eq!(rows.len(), 2);
    assert!(rows[1].is_none()); // missing.X1 absent from DB

    let r0 = rows[0].as_ref().unwrap();
    assert_eq!(r0.max_annot_lvl, "33208|28N9Q");
    assert_eq!(r0.cog_category, "G");
    assert_eq!(r0.description, "Metazoan amylase family");
    // Preferred_name AMY1 occurs twice across 9606.P1 and 10090.M1
    assert_eq!(r0.fields[0], "AMY1");
    // IEA filtered out by non-electronic GO evidence
    assert_eq!(r0.fields[1], "GO:0003824,GO:0004556");
    // PFAM RareDom occurs once -> filtered out; Alpha-amylase occurs twice (>1 and >0.05) -> kept
    assert_eq!(r0.fields[12], "Alpha-amylase");

    // Excluded taxa removes 10090.M1 -> falls back to seed ortholog only (Preferred_name freq=1 -> "-")
    let mut excl = HashSet::new();
    excl.insert("10090".to_string());
    let params_excl = AnnotParams {
        excluded_taxa: Some(excl),
        ..params
    };
    let rows_excl = annotate_hits_parallel(&hits, &db, &params_excl);
    let re = rows_excl[0].as_ref().unwrap();
    assert_eq!(re.fields[0], "-");
    assert_eq!(re.fields[12], "-");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn deterministic_across_threads() {
    let dir = temp_dir("det");
    write_fixture_tsv(&dir);
    let hits_file = dir.join("hits.tsv");
    let mut buf = String::new();
    for i in 0..256 {
        buf.push_str(&format!("q{i:04}\t9606.P1\t1e-40\t180.0\n"));
    }
    fs::write(&hits_file, &buf).unwrap();

    let (hits, _) = parse_and_filter_seed_hits(&hits_file, 0.001, 60.0).unwrap();
    let db = AnnotIndex::from_tsv_dir(&dir).unwrap();

    let mut outputs = Vec::new();
    for cpu in [1usize, 4, 8] {
        let params = AnnotParams {
            tax_scope: Some("33208".to_string()),
            target_orthologs: TargetOrthologs::All,
            target_taxa: None,
            excluded_taxa: None,
            target_go_ev: parse_go_evidence("non-electronic"),
            excluded_go_ev: None,
            cpu,
        };
        let rows = annotate_hits_parallel(&hits, &db, &params);
        let out_p = dir.join(format!("out_{cpu}.tsv"));
        write_annotations(&out_p, &rows, true, "test", 0.0, false).unwrap();
        outputs.push(fs::read_to_string(&out_p).unwrap());
    }
    assert_eq!(outputs[0], outputs[1]);
    assert_eq!(outputs[1], outputs[2]);

    let _ = fs::remove_dir_all(&dir);
}
