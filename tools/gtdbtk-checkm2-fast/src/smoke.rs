//! Deterministic synthetic end-to-end adapter and parity smoke harness.

use std::io::Cursor;
use std::path::Path;

use crate::checkpoint::{is_completed, record_completed, CheckpointKey};
use crate::components::{parse_qualified_set, qualification_signature};
use crate::manifest::{validate_manifest_str, PipelineKind};
use crate::pipeline::{
    aggregate_hmmer_domtblout, parse_diamond_ko_hits, parse_fastani_tsv, parse_genome_fasta,
    parse_prodigal_faa, sort_genome_ids, CheckM2FeatureRow,
};
use crate::sha256::sha256_bytes;

const SYNTH_GTDB_MANIFEST: &str = "\
PIPELINE=gtdbtk
RELEASE_VERSION=2.3.2
UPSTREAM_COMMIT=synth-pin
DATA_RELEASE=r214
DATA_ROOT=/synth/gtdbtk_r214
LICENSE=GPL-3.0
";

const SYNTH_CHECKM2_MANIFEST: &str = "\
PIPELINE=checkm2
RELEASE_VERSION=1.0.1
UPSTREAM_COMMIT=synth-pin
MODEL_VERSION=checkm2-v1.0.1
DATA_ROOT=/synth/checkm2
DIAMOND_DB=CheckM2_database/uniref100.KO.1.dmnd
LICENSE=GPL-3.0
";

const SYNTH_FASTA: &str = "\
>ctg1
ATGCGCGCATGCGCGCATGCGCGCATGCGCGCATGCGCGCATGCGCGCATGCGCGCATGCGCGC
>ctg2
ATATATATGCGCGCGCATATATATGCGCGCGC
";

const SYNTH_FAA: &str = "\
>ctg1_2 # 20 # 61 # -1 # ID=1_2;partial=00
MKLIVGTR*
>ctg1_1 # 1 # 18 # 1 # ID=1_1;partial=00
MADKLP*
";

const SYNTH_DOMTBLOUT: &str = "\
# target name        accession  tlen query name           accession  qlen   E-value  score  bias   #  of  c-Evalue  i-Evalue  score
ctg1_1               -          6    PF00177.21           -          100    1e-20    90.0   0.0    1  1   1e-20     1e-20     90.0
ctg1_1               -          6    PF00164.25           -          100    1e-10    50.0   0.0    1  1   1e-10     1e-10     50.0
ctg1_2               -          8    PF00164.25           -          100    1e-18    82.0   0.0    1  1   1e-18     1e-18     82.0
ctg1_3               -          10   PF00164.25           -          100    1e-15    70.0   0.0    1  1   1e-15     1e-15     70.0
ctg1_4               -          10   PF00999.1            -          100    0.5      12.0   0.0    1  1   0.5       0.5       12.0
";

const SYNTH_FASTANI: &str = "\
bin_B.fa\tref_2.fa\t96.50\t48\t50
bin_A.fa\tref_1.fa\t98.10\t49\t50
bin_A.fa\tref_3.fa\t94.00\t10\t50
bin_A.fa\tref_0.fa\t99.00\t45\t50
";

const SYNTH_DIAMOND: &str = "\
ctg1_1\tUniRef100_X~K00001\t95.0\t100\t5\t0\t1\t100\t1\t100\t1e-30\t150.0
ctg1_1\tUniRef100_Y~K00002\t88.0\t100\t12\t0\t1\t100\t1\t100\t1e-20\t110.0
ctg1_2\tUniRef100_Z~K00001\t91.0\t100\t9\t0\t1\t100\t1\t100\t1e-25\t130.0
ctg1_3\tUniRef100_W~K00099\t20.0\t100\t80\t0\t1\t100\t1\t100\t1e-1\t30.0
";

#[derive(Debug)]
pub struct SmokeReport {
    pub passed: bool,
    pub checks_passed: usize,
    pub checks_total: usize,
    pub details: Vec<String>,
}

pub fn run_smoke(ckpt_root: Option<&Path>) -> SmokeReport {
    let mut details = Vec::new();
    let mut passed = 0usize;
    let total = 7usize;

    let gtdb = match validate_manifest_str(PipelineKind::GtdbTk, SYNTH_GTDB_MANIFEST, false, Some("r214")) {
        Ok(m) => m,
        Err(e) => {
            return SmokeReport {
                passed: false,
                checks_passed: 0,
                checks_total: total,
                details: vec![format!("FAIL manifest_gtdbtk: {e}")],
            };
        }
    };
    let cm2 = match validate_manifest_str(
        PipelineKind::CheckM2,
        SYNTH_CHECKM2_MANIFEST,
        false,
        Some("checkm2-v1.0.1"),
    ) {
        Ok(m) => m,
        Err(e) => {
            return SmokeReport {
                passed: false,
                checks_passed: 0,
                checks_total: total,
                details: vec![format!("FAIL manifest_checkm2: {e}")],
            };
        }
    };
    let conflate_gtdb = validate_manifest_str(PipelineKind::GtdbTk, SYNTH_CHECKM2_MANIFEST, false, None).is_err();
    let conflate_cm2 = validate_manifest_str(PipelineKind::CheckM2, SYNTH_GTDB_MANIFEST, false, None).is_err();
    let version_reject = validate_manifest_str(PipelineKind::GtdbTk, SYNTH_GTDB_MANIFEST, false, Some("r226")).is_err();
    if conflate_gtdb && conflate_cm2 && version_reject && gtdb.manifest_sha256 != cm2.manifest_sha256 {
        passed += 1;
        details.push("PASS manifest_separation: distinct pinned manifests validated; conflation & version drift rejected".to_string());
    } else {
        details.push("FAIL manifest_separation: negative controls did not all reject".to_string());
    }

    let stats = parse_genome_fasta("bin_A", Cursor::new(SYNTH_FASTA)).expect("fasta parse");
    if stats.contigs == 2 && stats.total_bp == 96 && stats.n50 == 64 && stats.gc_bp == 64 {
        passed += 1;
        details.push(format!(
            "PASS genome_stats: contigs={} bp={} n50={} gc={:.4}",
            stats.contigs,
            stats.total_bp,
            stats.n50,
            stats.gc_fraction()
        ));
    } else {
        details.push(format!("FAIL genome_stats: unexpected {stats:?}"));
    }

    let genes = parse_prodigal_faa(Cursor::new(SYNTH_FAA)).expect("faa parse");
    if genes.total_genes == 2
        && genes.genes[0].gene_id == "ctg1_1"
        && genes.genes[1].gene_id == "ctg1_2"
        && genes.total_coding_bp == 60
        && genes.total_aa == 14
    {
        passed += 1;
        details.push(format!(
            "PASS prodigal_faa: genes={} coding_bp={} total_aa={} deterministic_order=ok",
            genes.total_genes, genes.total_coding_bp, genes.total_aa
        ));
    } else {
        details.push(format!("FAIL prodigal_faa: unexpected {genes:?}"));
    }

    let markers = aggregate_hmmer_domtblout(Cursor::new(SYNTH_DOMTBLOUT), 1e-5).expect("domtblout parse");
    if markers.unique_markers == 2
        && markers.single_copy_markers == 1
        && markers.multi_copy_markers == 1
        && markers.total_genes_assigned == 3
    {
        passed += 1;
        details.push(format!(
            "PASS hmmer_markers: unique={} single={} multi={} assigned={}",
            markers.unique_markers,
            markers.single_copy_markers,
            markers.multi_copy_markers,
            markers.total_genes_assigned
        ));
    } else {
        details.push(format!("FAIL hmmer_markers: unexpected {markers:?}"));
    }

    let ani = parse_fastani_tsv(Cursor::new(SYNTH_FASTANI), 95.0, 0.5).expect("fastani parse");
    if ani.len() == 3
        && ani[0].query == "bin_A.fa"
        && ani[0].reference == "ref_0.fa"
        && ani[1].reference == "ref_1.fa"
        && ani[2].query == "bin_B.fa"
    {
        passed += 1;
        details.push(format!("PASS fastani_parse: hits={} sorted_and_af_filtered=ok", ani.len()));
    } else {
        details.push(format!("FAIL fastani_parse: unexpected {ani:?}"));
    }

    let kos = parse_diamond_ko_hits(Cursor::new(SYNTH_DIAMOND), 1e-5, 30.0).expect("diamond parse");
    let feat = CheckM2FeatureRow::build(&stats, &genes, &kos);
    let ordered_ids = sort_genome_ids(&["bin_B".into(), "bin_A".into(), "bin_A".into()]);
    if feat.total_ko_hits == 2
        && feat.unique_ko_hits == 1
        && feat.ko_counts.get("K00001") == Some(&2)
        && ordered_ids == vec!["bin_A".to_string(), "bin_B".to_string()]
    {
        passed += 1;
        details.push(format!("PASS checkm2_features: {}", feat.to_tsv_row()));
    } else {
        details.push(format!("FAIL checkm2_features: unexpected {feat:?}"));
    }

    if let Some(root) = ckpt_root {
        let q = parse_qualified_set("prodigal,hmmer,diamond,fastani").expect("qualify");
        let sig = qualification_signature(&q);
        let key = CheckpointKey::from_hashes(
            PipelineKind::CheckM2,
            "bin_A",
            sha256_bytes(SYNTH_FASTA.as_bytes()),
            &cm2.manifest_sha256,
            &sig,
        );
        let before = is_completed(root, &key);
        let rec_ok = record_completed(root, &key, &feat.to_tsv_row()).is_ok();
        let after = is_completed(root, &key);
        if !before && rec_ok && after {
            passed += 1;
            details.push(format!("PASS checkpoint_resume: wrote_and_verified digest={}", &key.digest[..12]));
        } else {
            details.push(format!("FAIL checkpoint_resume: before={before} rec_ok={rec_ok} after={after}"));
        }
    } else {
        let q = parse_qualified_set("prodigal,hmmer,diamond,fastani").expect("qualify");
        let sig = qualification_signature(&q);
        let k1 = CheckpointKey::from_hashes(
            PipelineKind::CheckM2,
            "bin_A",
            sha256_bytes(SYNTH_FASTA.as_bytes()),
            &cm2.manifest_sha256,
            &sig,
        );
        let k2 = CheckpointKey::from_hashes(
            PipelineKind::CheckM2,
            "bin_A",
            sha256_bytes(SYNTH_FASTA.as_bytes()),
            &gtdb.manifest_sha256,
            &sig,
        );
        if k1.digest != k2.digest {
            passed += 1;
            details.push(format!("PASS checkpoint_key: content_addressed digest={}", &k1.digest[..12]));
        } else {
            details.push("FAIL checkpoint_key: distinct manifests produced identical digest".to_string());
        }
    }

    SmokeReport {
        passed: passed == total,
        checks_passed: passed,
        checks_total: total,
        details,
    }
}
