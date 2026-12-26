use ips6_postproc::add_xrefs::{run_add_xrefs, run_add_xrefs_dir, AddXRefsOptions};
use ips6_postproc::combine::run_combine_matches;
use ips6_postproc::index::{build_index, format_lookup_json, IndexReader};
use ips6_postproc::parse_hmmer::{run_parse_hmmer, HmmerLibrary, ParseHmmerOptions};
use ips6_postproc::repr::{run_repr_locations, run_repr_locations_dir};
use ips6_postproc::seqdb::{load_sequences, LoadSequencesOptions};
use ips6_postproc::write_gff3::{run_write_gff3, WriteGff3Options};
use ips6_postproc::write_json::{run_write_json, WriteJsonOptions};
use ips6_postproc::write_tsv::{run_write_tsv, WriteTsvOptions};
use ips6_postproc::write_xml::{run_write_xml, WriteXmlOptions};
use ips6_postproc::xrefs::{format_xrefs_json, XRefDb};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

fn print_usage() {
    eprintln!(
        "ips6-postproc {version}
Zero-dependency InterProScan v6 ADD_XREFS indexer/lookup and REPRESENTATIVE_LOCATIONS prototype.

USAGE:
  ips6-postproc index <entries.json> <out.idx>
  ips6-postproc lookup <out.idx> <acc>...
  ips6-postproc xref-lookup <interpro_dir> <ipr_acc>...
  ips6-postproc parse-hmmer <domtblout> <library> <out.json> [--library-version <ver>] [--min-length <N>]
  ips6-postproc combine-matches <output_dir> <input.json|dir>... [--chunk-size <N>]
  ips6-postproc add-xrefs <matches.json> <entries.idx|-> <interpro_dir|-> <out.json> [--go] [--pathways] [--panther-paint <dir|->]
  ips6-postproc add-xrefs-dir <input_dir> <interpro_dir|-> <panther_paint_dir|-> <add_go_terms> <add_pathways> <output_dir> [--entries-idx <path|->]
  ips6-postproc repr-locations <matches.json> <out.json>
  ips6-postproc repr-locations-dir <input_dir> <output_dir>
  ips6-postproc load-sequences <input.fasta> <out.db> [--nucleic] [--translated] [--validate] [--split-dir <dir>] [--batch-size <N>]
  ips6-postproc write-tsv <seq.db> <out.tsv> <matches.json>... [--nucleic] [--date <dd-MM-yyyy>]
  ips6-postproc write-gff3 <seq.db> <out.gff3> <matches.json>... [--nucleic] [--interproscan-version <ver>] [--interpro-version <ver>]
  ips6-postproc write-json <seq.db> <out.json> <matches.json>... [--nucleic] [--interproscan-version <ver>] [--interpro-version <ver>] [--jsonlines]
  ips6-postproc write-xml <seq.db> <out.xml> <matches.json>... [--nucleic] [--interproscan-version <ver>] [--interpro-version <ver>]
  ips6-postproc --version
  ips6-postproc --help",
        version = env!("CARGO_PKG_VERSION")
    );
}

fn opt_path(raw: &str) -> Option<&Path> {
    if raw == "-" {
        None
    } else {
        Some(Path::new(raw))
    }
}

fn parse_bool_arg(raw: &str, name: &str) -> Result<bool, String> {
    match raw {
        "true" => Ok(true),
        "false" => Ok(false),
        other => Err(format!("{} must be 'true' or 'false', got '{}'", name, other)),
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        return Err("missing subcommand".to_string());
    }

    match args[1].as_str() {
        "--help" | "-h" => {
            print_usage();
            Ok(())
        }
        "--version" | "-V" => {
            println!("ips6-postproc {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "index" => {
            if args.len() != 4 {
                print_usage();
                return Err("index requires <entries.json> <out.idx>".to_string());
            }
            let stats = build_index(Path::new(&args[2]), Path::new(&args[3]))?;
            let ratio = if stats.input_bytes > 0 {
                (stats.output_bytes as f64 / stats.input_bytes as f64) * 100.0
            } else {
                0.0
            };
            eprintln!(
                "indexed {} entries: {} -> {} bytes ({:.1}%), dbs={}, types={}, rep_types={}",
                stats.entry_count,
                stats.input_bytes,
                stats.output_bytes,
                ratio,
                stats.db_count,
                stats.type_count,
                stats.rep_type_count
            );
            Ok(())
        }
        "lookup" => {
            if args.len() < 4 {
                print_usage();
                return Err("lookup requires <out.idx> <acc>...".to_string());
            }
            let mut reader = IndexReader::open(Path::new(&args[2]))?;
            let mut results = Vec::with_capacity(args.len() - 3);
            for acc in &args[3..] {
                let entry = reader.lookup(acc)?;
                results.push((acc.clone(), entry));
            }
            println!("{}", format_lookup_json(&results));
            Ok(())
        }
        "xref-lookup" => {
            if args.len() < 4 {
                print_usage();
                return Err("xref-lookup requires <interpro_dir> <ipr_acc>...".to_string());
            }
            let db = XRefDb::load_from_dir(Path::new(&args[2]))?;
            let mut results = Vec::with_capacity(args.len() - 3);
            for acc in &args[3..] {
                results.push(db.lookup(acc)?);
            }
            println!("{}", format_xrefs_json(&results));
            Ok(())
        }
        "parse-hmmer" => {
            if args.len() < 5 {
                print_usage();
                return Err(
                    "parse-hmmer requires <domtblout> <library> <out.json>".to_string(),
                );
            }
            let domtblout_path = Path::new(&args[2]);
            let library = HmmerLibrary::parse(&args[3])?;
            let out_path = Path::new(&args[4]);
            let mut opts = ParseHmmerOptions::new(library);
            let mut i = 5;
            while i < args.len() {
                match args[i].as_str() {
                    "--library-version" => {
                        i += 1;
                        if i >= args.len() {
                            return Err("--library-version requires a string".to_string());
                        }
                        opts.library_version = Some(args[i].clone());
                    }
                    "--min-length" => {
                        i += 1;
                        if i >= args.len() {
                            return Err("--min-length requires an integer".to_string());
                        }
                        opts.min_length = args[i]
                            .parse::<usize>()
                            .map_err(|e| format!("invalid --min-length '{}': {}", args[i], e))?;
                    }
                    flag => {
                        return Err(format!("unknown parse-hmmer option '{}'", flag));
                    }
                }
                i += 1;
            }
            let stats = run_parse_hmmer(domtblout_path, out_path, &opts)?;
            eprintln!(
                "parse-hmmer ({}): lines={}, comments={}, seqs={}, matches={}, locs={}, filtered={}",
                opts.library.canonical_name(),
                stats.lines,
                stats.comment_lines,
                stats.sequences,
                stats.matches,
                stats.locations,
                stats.filtered_locations
            );
            Ok(())
        }
        "combine-matches" => {
            let mut chunk_size = 1000usize;
            let mut positional: Vec<String> = Vec::new();
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--chunk-size" => {
                        i += 1;
                        if i >= args.len() {
                            return Err("--chunk-size requires an integer".to_string());
                        }
                        chunk_size = args[i]
                            .parse::<usize>()
                            .map_err(|e| format!("invalid --chunk-size '{}': {}", args[i], e))?;
                    }
                    flag if flag.starts_with("--") => {
                        return Err(format!("unknown combine-matches option '{}'", flag));
                    }
                    val => positional.push(val.to_string()),
                }
                i += 1;
            }
            if positional.len() < 2 {
                print_usage();
                return Err(
                    "combine-matches requires <output_dir> <input.json|dir>...".to_string(),
                );
            }
            let output_dir = Path::new(&positional[0]);
            let inputs: Vec<PathBuf> = positional[1..].iter().map(PathBuf::from).collect();
            let stats = run_combine_matches(&inputs, output_dir, chunk_size)?;
            eprintln!(
                "combine-matches: files={} (empty={}), seqs={}, matches={}, overwritten={}, out_files={}",
                stats.files,
                stats.empty_files,
                stats.sequences,
                stats.matches,
                stats.duplicate_keys_overwritten,
                stats.output_files
            );
            Ok(())
        }
        "add-xrefs" => {
            if args.len() < 6 {
                print_usage();
                return Err(
                    "add-xrefs requires <matches.json> <entries.idx|-> <interpro_dir|-> <out.json>"
                        .to_string(),
                );
            }
            let matches_path = Path::new(&args[2]);
            let idx_path = opt_path(&args[3]);
            let interpro_dir = opt_path(&args[4]);
            let out_path = Path::new(&args[5]);
            let mut opts = AddXRefsOptions::default();
            let mut i = 6;
            while i < args.len() {
                match args[i].as_str() {
                    "--go" => opts.add_go_terms = true,
                    "--pathways" => opts.add_pathways = true,
                    "--panther-paint" => {
                        i += 1;
                        if i >= args.len() {
                            return Err("--panther-paint requires a directory path".to_string());
                        }
                        if args[i] != "-" {
                            opts.panther_paint_dir = Some(PathBuf::from(&args[i]));
                        }
                    }
                    flag => {
                        return Err(format!("unknown add-xrefs option '{}'", flag));
                    }
                }
                i += 1;
            }
            let stats = run_add_xrefs(matches_path, idx_path, interpro_dir, out_path, &opts)?;
            eprintln!(
                "add-xrefs: seqs={} (no_match={}), matches={} (skipped_interpro_n={}), sigs={}, entries={}, go={}, pathways={}",
                stats.sequences,
                stats.no_match_sequences,
                stats.matches,
                stats.skipped_interpro_n,
                stats.enriched_signatures,
                stats.enriched_entries,
                stats.go_xrefs_added,
                stats.pathway_xrefs_added
            );
            Ok(())
        }
        "add-xrefs-dir" => {
            if args.len() < 8 {
                print_usage();
                return Err(
                    "add-xrefs-dir requires <input_dir> <interpro_dir|-> <panther_paint_dir|-> <add_go_terms> <add_pathways> <output_dir>"
                        .to_string(),
                );
            }
            let input_dir = Path::new(&args[2]);
            let interpro_dir = opt_path(&args[3]);
            let panther_paint_dir = opt_path(&args[4]).map(PathBuf::from);
            let add_go_terms = parse_bool_arg(&args[5], "add_go_terms")?;
            let add_pathways = parse_bool_arg(&args[6], "add_pathways")?;
            let output_dir = Path::new(&args[7]);
            let mut idx_path: Option<PathBuf> = None;
            let mut i = 8;
            while i < args.len() {
                match args[i].as_str() {
                    "--entries-idx" => {
                        i += 1;
                        if i >= args.len() {
                            return Err("--entries-idx requires a path or '-'".to_string());
                        }
                        idx_path = opt_path(&args[i]).map(PathBuf::from);
                    }
                    flag => {
                        return Err(format!("unknown add-xrefs-dir option '{}'", flag));
                    }
                }
                i += 1;
            }
            let opts = AddXRefsOptions {
                add_go_terms,
                add_pathways,
                panther_paint_dir,
            };
            let (stats, index_mode) = run_add_xrefs_dir(
                input_dir,
                idx_path.as_deref(),
                interpro_dir,
                output_dir,
                &opts,
            )?;
            eprintln!(
                "add-xrefs-dir ({}): files={}, seqs={} (no_match={}), matches={} (skipped_interpro_n={}), sigs={}, entries={}, go={}, pathways={}",
                index_mode,
                stats.files,
                stats.sequences,
                stats.no_match_sequences,
                stats.matches,
                stats.skipped_interpro_n,
                stats.enriched_signatures,
                stats.enriched_entries,
                stats.go_xrefs_added,
                stats.pathway_xrefs_added
            );
            Ok(())
        }
        "repr-locations" => {
            if args.len() != 4 {
                print_usage();
                return Err("repr-locations requires <matches.json> <out.json>".to_string());
            }
            let stats = run_repr_locations(Path::new(&args[2]), Path::new(&args[3]))?;
            eprintln!(
                "repr-locations: seqs={}, candidates={}, groups={}, repr={}, skipped_interpro_n={}",
                stats.sequences,
                stats.candidate_locations,
                stats.groups,
                stats.representative_locations,
                stats.skipped_interpro_n
            );
            Ok(())
        }
        "repr-locations-dir" => {
            if args.len() != 4 {
                print_usage();
                return Err("repr-locations-dir requires <input_dir> <output_dir>".to_string());
            }
            let stats = run_repr_locations_dir(Path::new(&args[2]), Path::new(&args[3]))?;
            eprintln!(
                "repr-locations-dir: files={}, seqs={}, candidates={}, groups={}, repr={}, skipped_interpro_n={}",
                stats.files,
                stats.sequences,
                stats.candidate_locations,
                stats.groups,
                stats.representative_locations,
                stats.skipped_interpro_n
            );
            Ok(())
        }
        "load-sequences" => {
            if args.len() < 4 {
                print_usage();
                return Err("load-sequences requires <input.fasta> <out.db>".to_string());
            }
            let mut opts = LoadSequencesOptions::default();
            let mut i = 4;
            while i < args.len() {
                match args[i].as_str() {
                    "--nucleic" => opts.is_nucleic = true,
                    "--translated" => opts.is_translated = true,
                    "--validate" => opts.validate = true,
                    "--split-dir" => {
                        i += 1;
                        if i >= args.len() {
                            return Err("--split-dir requires a directory path".to_string());
                        }
                        opts.split_dir = Some(PathBuf::from(&args[i]));
                    }
                    "--batch-size" => {
                        i += 1;
                        if i >= args.len() {
                            return Err("--batch-size requires an integer".to_string());
                        }
                        let n = args[i]
                            .parse::<usize>()
                            .map_err(|e| format!("invalid --batch-size '{}': {}", args[i], e))?;
                        if n == 0 {
                            return Err("--batch-size must be >= 1".to_string());
                        }
                        opts.batch_size = Some(n);
                    }
                    flag => {
                        return Err(format!("unknown load-sequences option '{}'", flag));
                    }
                }
                i += 1;
            }
            let stats = load_sequences(Path::new(&args[2]), Path::new(&args[3]), &opts)?;
            eprintln!(
                "load-sequences: records={}, unique={}, p2n={}, split_files={}",
                stats.records, stats.unique_sequences, stats.p2n_links, stats.split_files
            );
            Ok(())
        }
        "write-tsv" => {
            let mut opts = WriteTsvOptions::default();
            let mut positional: Vec<String> = Vec::new();
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--nucleic" => opts.nucleic = true,
                    "--date" => {
                        i += 1;
                        if i >= args.len() {
                            return Err("--date requires a dd-MM-yyyy string".to_string());
                        }
                        opts.date = Some(args[i].clone());
                    }
                    flag if flag.starts_with("--") => {
                        return Err(format!("unknown write-tsv option '{}'", flag));
                    }
                    val => positional.push(val.to_string()),
                }
                i += 1;
            }
            if positional.len() < 3 {
                print_usage();
                return Err(
                    "write-tsv requires <seq.db> <out.tsv> <matches.json>...".to_string(),
                );
            }
            let seq_db_path = Path::new(&positional[0]);
            let out_path = Path::new(&positional[1]);
            let inputs: Vec<PathBuf> = positional[2..].iter().map(PathBuf::from).collect();
            let stats = run_write_tsv(&inputs, seq_db_path, out_path, &opts)?;
            eprintln!(
                "write-tsv: files={}, seqs={}, rows={}",
                stats.files, stats.sequences, stats.rows
            );
            Ok(())
        }
        "write-gff3" => {
            let mut opts = WriteGff3Options::default();
            let mut positional: Vec<String> = Vec::new();
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--nucleic" => opts.nucleic = true,
                    "--interproscan-version" => {
                        i += 1;
                        if i >= args.len() {
                            return Err("--interproscan-version requires a string".to_string());
                        }
                        opts.interproscan_version = args[i].clone();
                    }
                    "--interpro-version" => {
                        i += 1;
                        if i >= args.len() {
                            return Err("--interpro-version requires a string".to_string());
                        }
                        opts.interpro_version = args[i].clone();
                    }
                    flag if flag.starts_with("--") => {
                        return Err(format!("unknown write-gff3 option '{}'", flag));
                    }
                    val => positional.push(val.to_string()),
                }
                i += 1;
            }
            if positional.len() < 3 {
                print_usage();
                return Err(
                    "write-gff3 requires <seq.db> <out.gff3> <matches.json>...".to_string(),
                );
            }
            let seq_db_path = Path::new(&positional[0]);
            let out_path = Path::new(&positional[1]);
            let inputs: Vec<PathBuf> = positional[2..].iter().map(PathBuf::from).collect();
            let stats = run_write_gff3(&inputs, seq_db_path, out_path, &opts)?;
            eprintln!(
                "write-gff3: files={}, seqs={}, features={}",
                stats.files, stats.sequences, stats.features
            );
            Ok(())
        }
        "write-json" => {
            let mut opts = WriteJsonOptions::default();
            let mut positional: Vec<String> = Vec::new();
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--nucleic" => opts.nucleic = true,
                    "--jsonlines" => opts.jsonlines = true,
                    "--interproscan-version" => {
                        i += 1;
                        if i >= args.len() {
                            return Err("--interproscan-version requires a string".to_string());
                        }
                        opts.interproscan_version = args[i].clone();
                    }
                    "--interpro-version" => {
                        i += 1;
                        if i >= args.len() {
                            return Err("--interpro-version requires a string".to_string());
                        }
                        opts.interpro_version = args[i].clone();
                    }
                    flag if flag.starts_with("--") => {
                        return Err(format!("unknown write-json option '{}'", flag));
                    }
                    val => positional.push(val.to_string()),
                }
                i += 1;
            }
            if positional.len() < 3 {
                print_usage();
                return Err(
                    "write-json requires <seq.db> <out.json> <matches.json>...".to_string(),
                );
            }
            let seq_db_path = Path::new(&positional[0]);
            let out_path = Path::new(&positional[1]);
            let inputs: Vec<PathBuf> = positional[2..].iter().map(PathBuf::from).collect();
            let stats = run_write_json(&inputs, seq_db_path, out_path, &opts)?;
            eprintln!(
                "write-json: files={}, seqs={}, matches={}",
                stats.files, stats.sequences, stats.matches
            );
            Ok(())
        }
        "write-xml" => {
            let mut opts = WriteXmlOptions::default();
            let mut positional: Vec<String> = Vec::new();
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--nucleic" => opts.nucleic = true,
                    "--interproscan-version" => {
                        i += 1;
                        if i >= args.len() {
                            return Err("--interproscan-version requires a string".to_string());
                        }
                        opts.interproscan_version = args[i].clone();
                    }
                    "--interpro-version" => {
                        i += 1;
                        if i >= args.len() {
                            return Err("--interpro-version requires a string".to_string());
                        }
                        opts.interpro_version = args[i].clone();
                    }
                    flag if flag.starts_with("--") => {
                        return Err(format!("unknown write-xml option '{}'", flag));
                    }
                    val => positional.push(val.to_string()),
                }
                i += 1;
            }
            if positional.len() < 3 {
                print_usage();
                return Err(
                    "write-xml requires <seq.db> <out.xml> <matches.json>...".to_string(),
                );
            }
            let seq_db_path = Path::new(&positional[0]);
            let out_path = Path::new(&positional[1]);
            let inputs: Vec<PathBuf> = positional[2..].iter().map(PathBuf::from).collect();
            let stats = run_write_xml(&inputs, seq_db_path, out_path, &opts)?;
            eprintln!(
                "write-xml: files={}, seqs={}, matches={}",
                stats.files, stats.sequences, stats.matches
            );
            Ok(())
        }
        other => {
            print_usage();
            Err(format!("unknown subcommand '{}'", other))
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {}", err);
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use ips6_postproc::index::{build_index_from_bytes, IndexReader};
    use std::path::PathBuf;

    fn temp_idx_path(name: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!("ips6_postproc_{}_{}.idx", name, std::process::id()));
        p
    }

    #[test]
    fn roundtrip_index_and_lookup() {
        let sample = br#"{
  "IPR000001": {
    "name": "Kringle",
    "description": "Kringle domain\nwith \"quotes\" and \u00e9",
    "type": "Domain",
    "integrated": null,
    "representative": {"type": "domain", "index": 0},
    "database": "InterPro"
  },
  "ANF00015": {
    "name": "Spurious_ORF_15",
    "description": "tRNA translation",
    "type": "Region",
    "integrated": null,
    "representative": {"type": null, "index": 0},
    "database": "AntiFam"
  },
  "PF00001": {
    "name": "7tm_1",
    "description": "7 transmembrane receptor",
    "type": "Family",
    "integrated": "IPR000276",
    "representative": {"type": "family", "index": 2},
    "database": "Pfam"
  }
}"#;
        let idx_path = temp_idx_path("roundtrip");
        let stats = build_index_from_bytes(sample, &idx_path).expect("build_index failed");
        assert_eq!(stats.entry_count, 3);
        assert_eq!(stats.db_count, 3);
        assert_eq!(stats.type_count, 3);
        assert_eq!(stats.rep_type_count, 2);

        let mut reader = IndexReader::open(&idx_path).expect("open failed");
        let anf = reader.lookup("ANF00015").unwrap().unwrap();
        assert_eq!(anf.name.as_deref(), Some("Spurious_ORF_15"));
        assert_eq!(anf.description.as_deref(), Some("tRNA translation"));
        assert_eq!(anf.entry_type.as_deref(), Some("Region"));
        assert_eq!(anf.integrated, None);
        assert_eq!(anf.representative_type, None);
        assert_eq!(anf.representative_index, 0);
        assert_eq!(anf.database.as_deref(), Some("AntiFam"));

        let ipr = reader.lookup("IPR000001").unwrap().unwrap();
        assert_eq!(
            ipr.description.as_deref(),
            Some("Kringle domain\nwith \"quotes\" and \u{00e9}")
        );
        assert_eq!(ipr.representative_type.as_deref(), Some("domain"));

        let pf = reader.lookup("PF00001").unwrap().unwrap();
        assert_eq!(pf.integrated.as_deref(), Some("IPR000276"));
        assert_eq!(pf.representative_type.as_deref(), Some("family"));
        assert_eq!(pf.representative_index, 2);

        assert!(reader.lookup("DOES_NOT_EXIST").unwrap().is_none());

        let _ = std::fs::remove_file(&idx_path);
    }
}
