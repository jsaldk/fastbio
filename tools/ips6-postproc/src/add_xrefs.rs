//! End-to-end InterProScan v6 `ADD_XREFS` enrichment matching `ProcessXrefs.groovy`.

use crate::index::{Entry, EntryIndex};
use crate::json::{parse_json, write_json_to, JsonValue};
use crate::xrefs::{map_go_category, map_pathway_database, XRefDb};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default)]
pub struct AddXRefsOptions {
    pub add_go_terms: bool,
    pub add_pathways: bool,
    pub panther_paint_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AddXRefsStats {
    pub files: usize,
    pub sequences: usize,
    pub no_match_sequences: usize,
    pub matches: usize,
    pub skipped_interpro_n: usize,
    pub enriched_signatures: usize,
    pub enriched_entries: usize,
    pub go_xrefs_added: usize,
    pub pathway_xrefs_added: usize,
}

impl AddXRefsStats {
    fn add_assign(&mut self, other: Self) {
        self.files += other.files;
        self.sequences += other.sequences;
        self.no_match_sequences += other.no_match_sequences;
        self.matches += other.matches;
        self.skipped_interpro_n += other.skipped_interpro_n;
        self.enriched_signatures += other.enriched_signatures;
        self.enriched_entries += other.enriched_entries;
        self.go_xrefs_added += other.go_xrefs_added;
        self.pathway_xrefs_added += other.pathway_xrefs_added;
    }
}

fn go_xref_to_json(name: &str, category: &str, id: &str) -> JsonValue {
    JsonValue::Object(vec![
        ("name".to_string(), JsonValue::String(name.to_string())),
        ("databaseName".to_string(), JsonValue::String("GO".to_string())),
        ("category".to_string(), JsonValue::String(category.to_string())),
        ("id".to_string(), JsonValue::String(id.to_string())),
    ])
}

fn pathway_xref_to_json(name: &str, database_name: &str, id: &str) -> JsonValue {
    JsonValue::Object(vec![
        ("name".to_string(), JsonValue::String(name.to_string())),
        (
            "databaseName".to_string(),
            JsonValue::String(database_name.to_string()),
        ),
        ("id".to_string(), JsonValue::String(id.to_string())),
    ])
}

fn lookup_cached(
    idx: &mut EntryIndex,
    cache: &mut HashMap<String, Option<Entry>>,
    acc: &str,
) -> Result<Option<Entry>, String> {
    if let Some(cached) = cache.get(acc) {
        return Ok(cached.clone());
    }
    let entry = idx.lookup(acc)?;
    cache.insert(acc.to_string(), entry.clone());
    Ok(entry)
}

fn update_panther_data(
    match_obj: &mut JsonValue,
    paint_dir: &Path,
    paint_cache: &mut HashMap<String, JsonValue>,
    signature_acc: &str,
    signature_info: Option<&Entry>,
    xrefs: &XRefDb,
) -> Result<usize, String> {
    let paint_doc = if let Some(cached) = paint_cache.get(signature_acc) {
        cached
    } else {
        let paint_path = paint_dir.join(format!("{}.json", signature_acc));
        let raw = fs::read(&paint_path)
            .map_err(|e| format!("failed to read {}: {}", paint_path.display(), e))?;
        let parsed = parse_json(&raw)?;
        paint_cache.entry(signature_acc.to_string()).or_insert(parsed)
    };

    let mut added_go = 0usize;
    let tg = match match_obj.get_mut("treegrafter") {
        Some(v @ JsonValue::Object(_)) => v,
        _ => return Ok(0),
    };

    let node_id = tg
        .get("ancestralNodeID")
        .and_then(JsonValue::as_str)
        .map(str::to_string);

    if let Some(node_id) = node_id {
        if let Some(node_data) = paint_doc.get(&node_id).and_then(JsonValue::as_array) {
            let subfamily_acc = node_data.first().and_then(JsonValue::as_str);
            tg.set("subfamilyAccession", JsonValue::opt_string(subfamily_acc));

            if let Some(go_csv) = node_data.get(1).and_then(JsonValue::as_str) {
                if !xrefs.go_terms.is_empty() {
                    let mut new_gos = Vec::new();
                    for go_id in go_csv.split(',') {
                        if let Some(term) = xrefs.go_terms.get(go_id) {
                            let category = map_go_category(&term.category_code).map_err(|e| {
                                format!("PANTHER '{}' GO term '{}': {}", signature_acc, go_id, e)
                            })?;
                            new_gos.push(go_xref_to_json(&term.name, category, go_id));
                        }
                    }
                    added_go = new_gos.len();
                    if let Some(go_arr) = tg.get_mut("goXRefs").and_then(JsonValue::as_array_mut) {
                        go_arr.extend(new_gos);
                    } else {
                        tg.set("goXRefs", JsonValue::Array(new_gos));
                    }
                }
            }

            let protein_class = node_data.get(2).and_then(JsonValue::as_str);
            tg.set("proteinClass", JsonValue::opt_string(protein_class));
            let graft_point = node_data.get(3).and_then(JsonValue::as_str);
            tg.set("graftPoint", JsonValue::opt_string(graft_point));
        }
    }

    if let Some(info) = signature_info {
        tg.set("subfamilyName", JsonValue::opt_string(info.name.as_deref()));
        tg.set(
            "subfamilyDescription",
            JsonValue::opt_string(info.description.as_deref()),
        );
    }

    Ok(added_go)
}

/// Applies `ProcessXrefs.groovy` enrichment in-place to a parsed matches JSON document.
pub fn apply_add_xrefs(
    matches: &mut JsonValue,
    idx: &mut EntryIndex,
    xrefs: &XRefDb,
    opts: &AddXRefsOptions,
) -> Result<AddXRefsStats, String> {
    let mut entry_cache = HashMap::new();
    let mut paint_cache = HashMap::new();
    apply_add_xrefs_with_caches(matches, idx, xrefs, opts, &mut entry_cache, &mut paint_cache)
}

fn apply_add_xrefs_with_caches(
    matches: &mut JsonValue,
    idx: &mut EntryIndex,
    xrefs: &XRefDb,
    opts: &AddXRefsOptions,
    entry_cache: &mut HashMap<String, Option<Entry>>,
    paint_cache: &mut HashMap<String, JsonValue>,
) -> Result<AddXRefsStats, String> {
    let seq_map = matches
        .as_object_mut()
        .ok_or_else(|| "matches JSON root must be an object".to_string())?;

    let mut stats = AddXRefsStats::default();

    for (_seq_md5, seq_val) in seq_map.iter_mut() {
        stats.sequences += 1;
        let model_map = seq_val
            .as_object_mut()
            .ok_or_else(|| "sequence entry must be an object".to_string())?;
        if model_map.is_empty() {
            stats.no_match_sequences += 1;
            continue;
        }

        for (model_acc, match_obj) in model_map.iter_mut() {
            stats.matches += 1;
            let source = match_obj
                .get("source")
                .and_then(JsonValue::as_str)
                .map(str::to_string);
            if source.as_deref() == Some("InterPro-N") {
                stats.skipped_interpro_n += 1;
                continue;
            }

            let sig_acc = match_obj
                .get("signature")
                .and_then(|s| s.get("accession"))
                .and_then(JsonValue::as_str)
                .map(str::to_string);
            let library = match_obj
                .get("signature")
                .and_then(|s| s.get("signatureLibraryRelease"))
                .and_then(|slr| slr.get("library"))
                .and_then(JsonValue::as_str)
                .map(str::to_string);
            let cur_version = match_obj
                .get("signature")
                .and_then(|s| s.get("signatureLibraryRelease"))
                .and_then(|slr| slr.get("version"))
                .and_then(JsonValue::as_str)
                .map(str::to_string);

            let sig_info = match sig_acc.as_deref() {
                Some(acc) => match lookup_cached(idx, entry_cache, acc)? {
                    Some(e) => Some(e),
                    None => lookup_cached(idx, entry_cache, model_acc)?,
                },
                None => lookup_cached(idx, entry_cache, model_acc)?,
            };

            let version_is_empty = match cur_version.as_deref() {
                None => true,
                Some("null") => true,
                Some("") => true,
                Some(_) => false,
            };
            if let (true, Some(info)) = (version_is_empty, sig_info.as_ref()) {
                let db_ver = info
                    .database
                    .as_deref()
                    .and_then(|db| xrefs.databases.get(db))
                    .map(String::as_str);
                if let Some(slr) = match_obj
                    .get_mut("signature")
                    .and_then(|s| s.get_mut("signatureLibraryRelease"))
                {
                    slr.set("version", JsonValue::opt_string(db_ver));
                }
            } else if library.as_deref() == Some("PIRSR") {
                if let Some(pirsr_ver) = xrefs.databases.get("PIRSR").map(String::as_str) {
                    if let Some(slr) = match_obj
                        .get_mut("signature")
                        .and_then(|s| s.get_mut("signatureLibraryRelease"))
                    {
                        slr.set("version", JsonValue::String(pirsr_ver.to_string()));
                    }
                }
            }

            if library.as_deref() == Some("PANTHER") {
                if let (Some(paint_dir), Some(acc)) =
                    (opts.panther_paint_dir.as_deref(), sig_acc.as_deref())
                {
                    stats.go_xrefs_added += update_panther_data(
                        match_obj,
                        paint_dir,
                        paint_cache,
                        acc,
                        sig_info.as_ref(),
                        xrefs,
                    )?;
                }
            }

            if let Some(info) = sig_info {
                stats.enriched_signatures += 1;
                let repr_val = JsonValue::Object(vec![
                    (
                        "type".to_string(),
                        JsonValue::opt_string(info.representative_type.as_deref()),
                    ),
                    (
                        "rank".to_string(),
                        JsonValue::Number(info.representative_index.to_string()),
                    ),
                ]);
                match_obj.set("representativeInfo", repr_val);

                let entry_val = if let Some(ipr_acc) = info.integrated.as_deref() {
                    let entry_info = lookup_cached(idx, entry_cache, ipr_acc)?.ok_or_else(
                        || format!("integrated InterPro entry '{}' not found in index", ipr_acc),
                    )?;
                    stats.enriched_entries += 1;

                    let mut go_items = Vec::new();
                    if opts.add_go_terms {
                        if let Some(go_ids) = xrefs.ipr_to_go.get(ipr_acc) {
                            go_items.reserve(go_ids.len());
                            for go_id in go_ids {
                                let term = xrefs.go_terms.get(go_id).ok_or_else(|| {
                                    format!(
                                        "accession '{}' references missing GO term '{}'",
                                        ipr_acc, go_id
                                    )
                                })?;
                                let category =
                                    map_go_category(&term.category_code).map_err(|e| {
                                        format!(
                                            "accession '{}', GO term '{}': {}",
                                            ipr_acc, go_id, e
                                        )
                                    })?;
                                go_items.push(go_xref_to_json(&term.name, category, go_id));
                            }
                            stats.go_xrefs_added += go_items.len();
                        }
                    }

                    let mut pa_items = Vec::new();
                    if opts.add_pathways {
                        if let Some(pa_ids) = xrefs.ipr_to_pathways.get(ipr_acc) {
                            pa_items.reserve(pa_ids.len());
                            for pa_id in pa_ids {
                                let pa = xrefs.pathways.get(pa_id).ok_or_else(|| {
                                    format!(
                                        "accession '{}' references missing pathway '{}'",
                                        ipr_acc, pa_id
                                    )
                                })?;
                                let db_name =
                                    map_pathway_database(&pa.db_code).map_err(|e| {
                                        format!(
                                            "accession '{}', pathway '{}': {}",
                                            ipr_acc, pa_id, e
                                        )
                                    })?;
                                pa_items.push(pathway_xref_to_json(&pa.name, db_name, pa_id));
                            }
                            stats.pathway_xrefs_added += pa_items.len();
                        }
                    }

                    Some(JsonValue::Object(vec![
                        ("accession".to_string(), JsonValue::String(ipr_acc.to_string())),
                        ("name".to_string(), JsonValue::opt_string(entry_info.name.as_deref())),
                        (
                            "description".to_string(),
                            JsonValue::opt_string(entry_info.description.as_deref()),
                        ),
                        (
                            "type".to_string(),
                            JsonValue::opt_string(entry_info.entry_type.as_deref()),
                        ),
                        ("goXRefs".to_string(), JsonValue::Array(go_items)),
                        ("pathwayXRefs".to_string(), JsonValue::Array(pa_items)),
                    ]))
                } else {
                    None
                };

                if let Some(sig) = match_obj.get_mut("signature") {
                    sig.set("name", JsonValue::opt_string(info.name.as_deref()));
                    sig.set(
                        "description",
                        JsonValue::opt_string(info.description.as_deref()),
                    );
                    sig.set("type", JsonValue::opt_string(info.entry_type.as_deref()));
                    if let Some(entry_val) = entry_val {
                        sig.set("entry", entry_val);
                    }
                }
            }
        }
    }

    Ok(stats)
}

pub(crate) fn write_json_file(output_path: &Path, value: &JsonValue) -> Result<(), String> {
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {}", parent.display(), e))?;
        }
    }
    let file = File::create(output_path)
        .map_err(|e| format!("failed to create {}: {}", output_path.display(), e))?;
    let mut writer = BufWriter::with_capacity(256 * 1024, file);
    write_json_to(&mut writer, value)
        .map_err(|e| format!("failed to write {}: {}", output_path.display(), e))?;
    writer
        .write_all(b"\n")
        .map_err(|e| format!("failed to write {}: {}", output_path.display(), e))?;
    writer
        .flush()
        .map_err(|e| format!("failed to flush {}: {}", output_path.display(), e))
}

fn collect_json_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("failed to read directory {}: {}", dir.display(), e))?;
    for entry in entries {
        let entry = entry
            .map_err(|e| format!("failed to read entry in {}: {}", dir.display(), e))?;
        let path = entry.path();
        if path.is_dir() {
            collect_json_files_recursive(&path, out)?;
        } else if path.is_file() {
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                if name.ends_with(".json") {
                    out.push(path);
                }
            }
        }
    }
    Ok(())
}

/// Recursively collects all `*.json` files under `input_dir`, sorted deterministically
/// by path relative to `input_dir`.
pub fn collect_json_files(input_dir: &Path) -> Result<Vec<PathBuf>, String> {
    if !input_dir.is_dir() {
        return Err(format!("input directory '{}' does not exist", input_dir.display()));
    }
    let mut files = Vec::new();
    collect_json_files_recursive(input_dir, &mut files)?;
    files.sort_by(|a, b| {
        let ra = a.strip_prefix(input_dir).unwrap_or(a);
        let rb = b.strip_prefix(input_dir).unwrap_or(b);
        ra.cmp(rb)
    });
    Ok(files)
}

fn load_resources(
    idx_path: Option<&Path>,
    interpro_dir: Option<&Path>,
    opts: &AddXRefsOptions,
) -> Result<(EntryIndex, XRefDb), String> {
    let idx = EntryIndex::open_with_fallback(idx_path, interpro_dir)?;
    let xrefs = match interpro_dir {
        None => XRefDb::empty(),
        Some(dir) => {
            let need_go_info = opts.add_go_terms || opts.panther_paint_dir.is_some();
            XRefDb::load_selective(dir, opts.add_go_terms, opts.add_pathways, need_go_info)?
        }
    };
    Ok((idx, xrefs))
}

/// Runs `add-xrefs` on a single matches file, streaming compact JSON via `BufWriter`.
pub fn run_add_xrefs(
    matches_path: &Path,
    idx_path: Option<&Path>,
    interpro_dir: Option<&Path>,
    output_path: &Path,
    opts: &AddXRefsOptions,
) -> Result<AddXRefsStats, String> {
    let raw_matches = fs::read(matches_path)
        .map_err(|e| format!("failed to read {}: {}", matches_path.display(), e))?;
    let mut matches = parse_json(&raw_matches)?;
    let (mut idx, xrefs) = load_resources(idx_path, interpro_dir, opts)?;
    let mut stats = apply_add_xrefs(&mut matches, &mut idx, &xrefs, opts)?;
    stats.files = 1;
    write_json_file(output_path, &matches)?;
    Ok(stats)
}

/// Nextflow-compatible directory-walk mode matching `bin/add-xrefs.groovy`:
/// recursively scans `input_dir` for `*.json` files in deterministic relative-path
/// order and writes enriched outputs to `output_dir/1.json`, `2.json`, ... while
/// sharing the entry index, xref DB, and lookup/paint caches across all files.
pub fn run_add_xrefs_dir(
    input_dir: &Path,
    idx_path: Option<&Path>,
    interpro_dir: Option<&Path>,
    output_dir: &Path,
    opts: &AddXRefsOptions,
) -> Result<(AddXRefsStats, &'static str), String> {
    let input_files = collect_json_files(input_dir)?;
    fs::create_dir_all(output_dir)
        .map_err(|e| format!("failed to create {}: {}", output_dir.display(), e))?;

    let (mut idx, xrefs) = load_resources(idx_path, interpro_dir, opts)?;
    let index_mode = idx.mode_name();
    let mut entry_cache = HashMap::new();
    let mut paint_cache = HashMap::new();
    let mut total = AddXRefsStats::default();

    for (i, in_path) in input_files.iter().enumerate() {
        let raw_matches = fs::read(in_path)
            .map_err(|e| format!("failed to read {}: {}", in_path.display(), e))?;
        let mut matches = parse_json(&raw_matches)?;
        let mut stats = apply_add_xrefs_with_caches(
            &mut matches,
            &mut idx,
            &xrefs,
            opts,
            &mut entry_cache,
            &mut paint_cache,
        )?;
        stats.files = 1;
        let out_path = output_dir.join(format!("{}.json", i + 1));
        write_json_file(&out_path, &matches)?;
        total.add_assign(stats);
    }

    Ok((total, index_mode))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::build_index_from_bytes;

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ips6_postproc_add_xrefs_{}_{}",
            label,
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_fixture_interpro(dir: &Path) -> PathBuf {
        fs::write(
            dir.join("databases.json"),
            br#"{"Pfam":"38.2","PANTHER":"19.0","PIRSR":"2025_05"}"#,
        )
        .unwrap();
        fs::write(
            dir.join("goterms.json"),
            br#"{
                "version":"2026-05-22",
                "terms":{
                    "GO:0001":["transport","P"],
                    "GO:0002":["membrane","C"],
                    "GO:0003":["kinase activity","F"]
                }
            }"#,
        )
        .unwrap();
        fs::write(
            dir.join("goterms.ipr.json"),
            br#"{"IPR000100":["GO:0001","GO:0003"]}"#,
        )
        .unwrap();
        fs::write(
            dir.join("pathways.json"),
            br#"{"PWY-1":["t","MetaCyc path"],"map00010":["k","Glycolysis"]}"#,
        )
        .unwrap();
        fs::write(
            dir.join("pathways.ipr.json"),
            br#"{"IPR000100":["PWY-1","map00010"]}"#,
        )
        .unwrap();

        let entries = br#"{
            "PF00001":{
                "name":"Kinase_dom",
                "description":"Kinase domain",
                "type":"Domain",
                "integrated":"IPR000100",
                "representative":{"type":"domain","index":0},
                "database":"Pfam"
            },
            "PF00002":{
                "name":"Helper_dom",
                "description":"Helper domain",
                "type":"Family",
                "integrated":"IPR000100",
                "representative":{"type":"family","index":2},
                "database":"Pfam"
            },
            "IPR000100":{
                "name":"Kinase_IPR",
                "description":"Kinase InterPro entry",
                "type":"Domain",
                "integrated":null,
                "representative":{"type":"domain","index":0},
                "database":"InterPro"
            },
            "PTHR10000":{
                "name":null,
                "description":"SAMPLE PANTHER FAMILY",
                "type":"Family",
                "integrated":null,
                "representative":{"type":"family","index":1},
                "database":"PANTHER"
            }
        }"#;
        let idx_path = dir.join("entries.idx");
        build_index_from_bytes(entries, &idx_path).unwrap();
        idx_path
    }

    #[test]
    fn enriches_multi_hit_go_pathways_no_match_and_skips_interpro_n() {
        let dir = temp_dir("multi");
        let idx_path = write_fixture_interpro(&dir);
        let matches_path = dir.join("matches.json");
        let out_path = dir.join("out.json");
        let paint_dir = dir.join("paint");
        fs::create_dir_all(&paint_dir).unwrap();
        fs::write(
            paint_dir.join("PTHR10000.json"),
            br#"{"AN12":["PTHR10000:SF3","GO:0002,GO:0003","PC00001","PTN001"]}"#,
        )
        .unwrap();

        fs::write(
            &matches_path,
            br#"{
                "seq_multi":{
                    "PF00001":{
                        "modelAccession":"PF00001",
                        "evalue":1.2e-30,
                        "score":120.5,
                        "bias":0.0,
                        "signature":{
                            "accession":"PF00001",
                            "name":null,
                            "description":null,
                            "type":null,
                            "signatureLibraryRelease":{"library":"Pfam","version":"null"},
                            "entry":null
                        },
                        "locations":[],
                        "included":true,
                        "representativeInfo":null,
                        "source":"Pfam",
                        "treegrafter":null,
                        "graphscan":null
                    },
                    "PF00002":{
                        "modelAccession":"PF00002",
                        "evalue":5.0e-10,
                        "score":44.0,
                        "bias":0.1,
                        "signature":{
                            "accession":"MISSING_SIG",
                            "name":null,
                            "description":null,
                            "type":null,
                            "signatureLibraryRelease":{"library":"Pfam","version":null},
                            "entry":null
                        },
                        "locations":[],
                        "included":true,
                        "representativeInfo":null,
                        "source":"Pfam",
                        "treegrafter":null,
                        "graphscan":null
                    },
                    "PTHR10000":{
                        "modelAccession":"PTHR10000",
                        "evalue":1e-50,
                        "score":200.0,
                        "bias":1.0,
                        "signature":{
                            "accession":"PTHR10000",
                            "name":null,
                            "description":null,
                            "type":null,
                            "signatureLibraryRelease":{"library":"PANTHER","version":null},
                            "entry":null
                        },
                        "locations":[],
                        "included":true,
                        "representativeInfo":null,
                        "source":"PANTHER",
                        "treegrafter":{
                            "ancestralNodeID":"AN12",
                            "graftPoint":null,
                            "subfamilyAccession":null,
                            "subfamilyName":null,
                            "subfamilyDescription":null,
                            "proteinClass":null,
                            "goXRefs":[]
                        },
                        "graphscan":null
                    },
                    "IPRN_1":{
                        "modelAccession":"IPRN_1",
                        "signature":{
                            "accession":"IPRN_1",
                            "name":"untouched",
                            "description":null,
                            "type":null,
                            "signatureLibraryRelease":{"library":"InterPro-N","version":"1.0"},
                            "entry":null
                        },
                        "locations":[],
                        "included":true,
                        "representativeInfo":null,
                        "source":"InterPro-N",
                        "treegrafter":null,
                        "graphscan":null
                    },
                    "PIRSR001":{
                        "modelAccession":"PIRSR001",
                        "signature":{
                            "accession":"PIRSR001",
                            "name":"PIRSR001",
                            "description":null,
                            "type":"Region",
                            "signatureLibraryRelease":{"library":"PIRSR","version":"old"},
                            "entry":null
                        },
                        "locations":[],
                        "included":true,
                        "representativeInfo":null,
                        "source":"PIRSR",
                        "treegrafter":null,
                        "graphscan":null
                    }
                },
                "seq_empty":{}
            }"#,
        )
        .unwrap();

        let opts = AddXRefsOptions {
            add_go_terms: true,
            add_pathways: true,
            panther_paint_dir: Some(paint_dir),
        };
        let stats =
            run_add_xrefs(&matches_path, Some(&idx_path), Some(&dir), &out_path, &opts).unwrap();
        assert_eq!(stats.files, 1);
        assert_eq!(stats.sequences, 2);
        assert_eq!(stats.no_match_sequences, 1);
        assert_eq!(stats.matches, 5);
        assert_eq!(stats.skipped_interpro_n, 1);
        assert_eq!(stats.enriched_signatures, 3);
        assert_eq!(stats.enriched_entries, 2);
        assert_eq!(stats.go_xrefs_added, 6);
        assert_eq!(stats.pathway_xrefs_added, 4);

        let out = parse_json(&fs::read(&out_path).unwrap()).unwrap();
        let pf1 = out.get("seq_multi").unwrap().get("PF00001").unwrap();
        assert_eq!(pf1.get("evalue"), Some(&JsonValue::Number("1.2e-30".to_string())));
        assert_eq!(
            pf1.get("signature")
                .unwrap()
                .get("signatureLibraryRelease")
                .unwrap()
                .get("version")
                .and_then(JsonValue::as_str),
            Some("38.2")
        );
        assert_eq!(
            pf1.get("representativeInfo").unwrap().get("type").and_then(JsonValue::as_str),
            Some("domain")
        );
        assert_eq!(
            pf1.get("representativeInfo").unwrap().get("rank"),
            Some(&JsonValue::Number("0".to_string()))
        );
        let entry = pf1.get("signature").unwrap().get("entry").unwrap();
        assert_eq!(entry.get("accession").and_then(JsonValue::as_str), Some("IPR000100"));
        assert_eq!(entry.get("goXRefs").unwrap().as_array().unwrap().len(), 2);
        assert_eq!(entry.get("pathwayXRefs").unwrap().as_array().unwrap().len(), 2);

        let pf2 = out.get("seq_multi").unwrap().get("PF00002").unwrap();
        assert_eq!(
            pf2.get("signature").unwrap().get("name").and_then(JsonValue::as_str),
            Some("Helper_dom")
        );
        assert_eq!(
            pf2.get("signature").unwrap().get("entry").unwrap().get("accession").and_then(JsonValue::as_str),
            Some("IPR000100")
        );

        let pthr = out.get("seq_multi").unwrap().get("PTHR10000").unwrap();
        let tg = pthr.get("treegrafter").unwrap();
        assert_eq!(tg.get("subfamilyAccession").and_then(JsonValue::as_str), Some("PTHR10000:SF3"));
        assert_eq!(tg.get("subfamilyDescription").and_then(JsonValue::as_str), Some("SAMPLE PANTHER FAMILY"));
        assert_eq!(tg.get("proteinClass").and_then(JsonValue::as_str), Some("PC00001"));
        assert_eq!(tg.get("graftPoint").and_then(JsonValue::as_str), Some("PTN001"));
        assert_eq!(tg.get("goXRefs").unwrap().as_array().unwrap().len(), 2);

        let iprn = out.get("seq_multi").unwrap().get("IPRN_1").unwrap();
        assert_eq!(
            iprn.get("signature").unwrap().get("name").and_then(JsonValue::as_str),
            Some("untouched")
        );

        let pirsr = out.get("seq_multi").unwrap().get("PIRSR001").unwrap();
        assert_eq!(
            pirsr
                .get("signature")
                .unwrap()
                .get("signatureLibraryRelease")
                .unwrap()
                .get("version")
                .and_then(JsonValue::as_str),
            Some("2025_05")
        );

        assert_eq!(out.get("seq_empty"), Some(&JsonValue::Object(vec![])));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn selective_flags_leave_go_and_pathway_lists_empty() {
        let dir = temp_dir("selective");
        let idx_path = write_fixture_interpro(&dir);
        let matches_path = dir.join("matches.json");
        let out_path = dir.join("out.json");
        fs::write(
            &matches_path,
            br#"{"s1":{"PF00001":{"modelAccession":"PF00001","signature":{"accession":"PF00001","name":null,"description":null,"type":null,"signatureLibraryRelease":{"library":"Pfam","version":null},"entry":null},"locations":[],"included":true,"representativeInfo":null,"source":"Pfam","treegrafter":null,"graphscan":null}}}"#,
        )
        .unwrap();

        let stats = run_add_xrefs(
            &matches_path,
            Some(&idx_path),
            Some(&dir),
            &out_path,
            &AddXRefsOptions::default(),
        )
        .unwrap();
        assert_eq!(stats.files, 1);
        assert_eq!(stats.enriched_entries, 1);
        assert_eq!(stats.go_xrefs_added, 0);
        assert_eq!(stats.pathway_xrefs_added, 0);

        let out = parse_json(&fs::read(&out_path).unwrap()).unwrap();
        let entry = out
            .get("s1")
            .unwrap()
            .get("PF00001")
            .unwrap()
            .get("signature")
            .unwrap()
            .get("entry")
            .unwrap();
        assert_eq!(entry.get("goXRefs"), Some(&JsonValue::Array(vec![])));
        assert_eq!(entry.get("pathwayXRefs"), Some(&JsonValue::Array(vec![])));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn dir_walk_orders_deterministically_and_auto_falls_back_to_entries_json() {
        let dir = temp_dir("dirwalk");
        let ipr_dir = dir.join("ipr");
        let in_dir = dir.join("inputs");
        let sub_dir = in_dir.join("nested");
        let out_dir = dir.join("outputs");
        fs::create_dir_all(&sub_dir).unwrap();
        fs::create_dir_all(&ipr_dir).unwrap();

        fs::write(ipr_dir.join("databases.json"), br#"{"Pfam":"38.2"}"#).unwrap();
        fs::write(
            ipr_dir.join("goterms.json"),
            br#"{"version":"2026-05-22","terms":{"GO:0001":["transport","P"]}}"#,
        )
        .unwrap();
        fs::write(ipr_dir.join("goterms.ipr.json"), br#"{"IPR000100":["GO:0001"]}"#).unwrap();
        fs::write(
            ipr_dir.join("entries.json"),
            br#"{
                "PF00001":{"name":"Kinase_dom","description":"Kinase domain","type":"Domain","integrated":"IPR000100","representative":{"type":"domain","index":0},"database":"Pfam"},
                "IPR000100":{"name":"Kinase_IPR","description":"Kinase InterPro entry","type":"Domain","integrated":null,"representative":{"type":"domain","index":0},"database":"InterPro"}
            }"#,
        )
        .unwrap();

        fs::write(in_dir.join("ignore.txt"), b"not json").unwrap();
        fs::write(
            in_dir.join("b.json"),
            br#"{"seq_b":{"PF00001":{"modelAccession":"PF00001","signature":{"accession":"PF00001","name":null,"description":null,"type":null,"signatureLibraryRelease":{"library":"Pfam","version":null},"entry":null},"locations":[],"included":true,"representativeInfo":null,"source":"Pfam","treegrafter":null,"graphscan":null}}}"#,
        )
        .unwrap();
        fs::write(in_dir.join("a.json"), br#"{"seq_a":{}}"#).unwrap();
        fs::write(sub_dir.join("c.json"), br#"{"seq_c":{}}"#).unwrap();

        let opts = AddXRefsOptions {
            add_go_terms: true,
            add_pathways: false,
            panther_paint_dir: None,
        };
        let (stats, mode) = run_add_xrefs_dir(&in_dir, None, Some(&ipr_dir), &out_dir, &opts).unwrap();
        assert_eq!(mode, "entries.json");
        assert_eq!(stats.files, 3);
        assert_eq!(stats.sequences, 3);
        assert_eq!(stats.no_match_sequences, 2);
        assert_eq!(stats.enriched_entries, 1);
        assert_eq!(stats.go_xrefs_added, 1);

        let o1 = parse_json(&fs::read(out_dir.join("1.json")).unwrap()).unwrap();
        let o2 = parse_json(&fs::read(out_dir.join("2.json")).unwrap()).unwrap();
        let o3 = parse_json(&fs::read(out_dir.join("3.json")).unwrap()).unwrap();
        assert!(o1.get("seq_a").is_some());
        assert!(o2.get("seq_b").is_some());
        assert!(o3.get("seq_c").is_some());
        assert!(!out_dir.join("4.json").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn panther_only_mode_without_interpro_dir_preserves_existing_fields() {
        let dir = temp_dir("panther_only");
        let in_dir = dir.join("inputs");
        let out_dir = dir.join("outputs");
        let paint_dir = dir.join("paint");
        fs::create_dir_all(&in_dir).unwrap();
        fs::create_dir_all(&paint_dir).unwrap();
        fs::write(
            paint_dir.join("PTHR10000.json"),
            br#"{"AN12":["PTHR10000:SF3","GO:0002","PC00001","PTN001"]}"#,
        )
        .unwrap();
        fs::write(
            in_dir.join("chunk.json"),
            br#"{
                "seq_p":{
                    "PTHR10000":{
                        "modelAccession":"PTHR10000",
                        "signature":{
                            "accession":"PTHR10000",
                            "name":null,
                            "description":null,
                            "type":null,
                            "signatureLibraryRelease":{"library":"PANTHER","version":"19.0"},
                            "entry":null
                        },
                        "locations":[],
                        "included":true,
                        "representativeInfo":null,
                        "source":"PANTHER",
                        "treegrafter":{
                            "ancestralNodeID":"AN12",
                            "graftPoint":null,
                            "subfamilyAccession":null,
                            "subfamilyName":null,
                            "subfamilyDescription":null,
                            "proteinClass":null,
                            "goXRefs":[{"name":"keep","databaseName":"GO","category":"MOLECULAR_FUNCTION","id":"GO:0000001"}]
                        },
                        "graphscan":null
                    },
                    "PIRSR001":{
                        "modelAccession":"PIRSR001",
                        "signature":{
                            "accession":"PIRSR001",
                            "name":"PIRSR001",
                            "description":null,
                            "type":"Region",
                            "signatureLibraryRelease":{"library":"PIRSR","version":"keep_ver"},
                            "entry":null
                        },
                        "locations":[],
                        "included":true,
                        "representativeInfo":null,
                        "source":"PIRSR",
                        "treegrafter":null,
                        "graphscan":null
                    }
                }
            }"#,
        )
        .unwrap();

        let opts = AddXRefsOptions {
            add_go_terms: false,
            add_pathways: false,
            panther_paint_dir: Some(paint_dir),
        };
        let (stats, mode) = run_add_xrefs_dir(&in_dir, None, None, &out_dir, &opts).unwrap();
        assert_eq!(mode, "none");
        assert_eq!(stats.files, 1);
        assert_eq!(stats.enriched_signatures, 0);
        assert_eq!(stats.go_xrefs_added, 0);

        let out = parse_json(&fs::read(out_dir.join("1.json")).unwrap()).unwrap();
        let tg = out.get("seq_p").unwrap().get("PTHR10000").unwrap().get("treegrafter").unwrap();
        assert_eq!(tg.get("subfamilyAccession").and_then(JsonValue::as_str), Some("PTHR10000:SF3"));
        assert_eq!(tg.get("proteinClass").and_then(JsonValue::as_str), Some("PC00001"));
        assert_eq!(tg.get("graftPoint").and_then(JsonValue::as_str), Some("PTN001"));
        assert_eq!(tg.get("goXRefs").unwrap().as_array().unwrap().len(), 1);

        let pirsr_ver = out
            .get("seq_p")
            .unwrap()
            .get("PIRSR001")
            .unwrap()
            .get("signature")
            .unwrap()
            .get("signatureLibraryRelease")
            .unwrap()
            .get("version")
            .and_then(JsonValue::as_str);
        assert_eq!(pirsr_ver, Some("keep_ver"));

        let _ = fs::remove_dir_all(&dir);
    }
}
