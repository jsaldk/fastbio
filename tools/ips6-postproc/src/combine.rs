//! InterProScan v6 `COMBINE_MATCHES` implementation matching `ProcessCombine.groovy`.

use crate::add_xrefs::{collect_json_files, write_json_file};
use crate::json::{parse_json, JsonValue};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CombineStats {
    pub files: usize,
    pub empty_files: usize,
    pub sequences: usize,
    pub matches: usize,
    pub duplicate_keys_overwritten: usize,
    pub output_files: usize,
}

#[derive(Default)]
struct MatchMap {
    entries: Vec<(String, JsonValue)>,
    index: HashMap<String, usize>,
}

impl MatchMap {
    fn insert(&mut self, model_acc: String, value: JsonValue) -> bool {
        if let Some(&idx) = self.index.get(&model_acc) {
            self.entries[idx].1 = value;
            true
        } else {
            let idx = self.entries.len();
            self.index.insert(model_acc.clone(), idx);
            self.entries.push((model_acc, value));
            false
        }
    }

    fn into_json(self) -> JsonValue {
        JsonValue::Object(self.entries)
    }
}

fn expand_inputs(inputs: &[PathBuf]) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    for input in inputs {
        if input.is_dir() {
            files.extend(collect_json_files(input)?);
        } else if input.is_file() {
            files.push(input.clone());
        } else {
            return Err(format!("input path '{}' does not exist", input.display()));
        }
    }
    Ok(files)
}

/// Merges per-member match JSON files keyed by sequence MD5 (`seqMd5 -> { modelAcc -> match }`),
/// sorts sequence MD5 keys lexicographically, preserves first-seen model key order with last-write-wins
/// semantics on duplicate `(seqMd5, modelAcc)` pairs (matching `LinkedHashMap.putAll`), and writes
/// `1.json`, `2.json`, ... in chunks of `chunk_size` (or a single `1.json` when `chunk_size == 0`
/// or all inputs are empty).
pub fn run_combine_matches(
    inputs: &[PathBuf],
    output_dir: &Path,
    chunk_size: usize,
) -> Result<CombineStats, String> {
    if inputs.is_empty() {
        return Err("combine-matches requires at least one input JSON file or directory".to_string());
    }
    let files = expand_inputs(inputs)?;
    fs::create_dir_all(output_dir)
        .map_err(|e| format!("failed to create {}: {}", output_dir.display(), e))?;

    let mut aggregated: BTreeMap<String, MatchMap> = BTreeMap::new();
    let mut stats = CombineStats {
        files: files.len(),
        ..CombineStats::default()
    };

    for path in &files {
        let raw = fs::read(path)
            .map_err(|e| format!("failed to read {}: {}", path.display(), e))?;
        let parsed = parse_json(&raw)
            .map_err(|e| format!("failed to parse {}: {}", path.display(), e))?;
        let JsonValue::Object(seq_entries) = parsed else {
            return Err(format!(
                "expected top-level JSON object in {}",
                path.display()
            ));
        };
        if seq_entries.is_empty() {
            stats.empty_files += 1;
            continue;
        }
        for (seq_md5, matches_val) in seq_entries {
            let JsonValue::Object(model_entries) = matches_val else {
                return Err(format!(
                    "expected match object for sequence '{}' in {}",
                    seq_md5,
                    path.display()
                ));
            };
            let match_map = aggregated.entry(seq_md5).or_default();
            for (model_acc, match_val) in model_entries {
                if match_map.insert(model_acc, match_val) {
                    stats.duplicate_keys_overwritten += 1;
                }
            }
        }
    }

    stats.sequences = aggregated.len();
    stats.matches = aggregated.values().map(|m| m.entries.len()).sum();

    if aggregated.is_empty() {
        let out_path = output_dir.join("1.json");
        write_json_file(&out_path, &JsonValue::Object(Vec::new()))?;
        stats.output_files = 1;
        return Ok(stats);
    }

    let per_file = if chunk_size == 0 {
        aggregated.len()
    } else {
        chunk_size
    };

    let mut file_index = 0usize;
    let mut chunk_entries = Vec::with_capacity(per_file.min(aggregated.len()));

    for (seq_md5, match_map) in aggregated {
        chunk_entries.push((seq_md5, match_map.into_json()));
        if chunk_entries.len() == per_file {
            file_index += 1;
            let out_path = output_dir.join(format!("{}.json", file_index));
            write_json_file(&out_path, &JsonValue::Object(std::mem::take(&mut chunk_entries)))?;
        }
    }
    if !chunk_entries.is_empty() {
        file_index += 1;
        let out_path = output_dir.join(format!("{}.json", file_index));
        write_json_file(&out_path, &JsonValue::Object(chunk_entries))?;
    }

    stats.output_files = file_index;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn make_temp_dir(label: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ips6_combine_test_{}_{}_{}",
            label,
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn merges_multi_member_and_sorts_md5_keys() {
        let dir = make_temp_dir("multi_member");
        let f1 = dir.join("pfam.json");
        let f2 = dir.join("panther.json");
        let out = dir.join("combined");

        fs::write(
            &f1,
            r#"{"ZZZZ":{"PF00001":{"score":1}},"AAAA":{"PF00002":{"score":2}}}"#,
        )
        .unwrap();
        fs::write(
            &f2,
            r#"{"MMMM":{"PTHR10000":{"score":3}},"AAAA":{"PTHR20000":{"score":4}}}"#,
        )
        .unwrap();

        let stats = run_combine_matches(&[f1, f2], &out, 1000).unwrap();
        assert_eq!(stats.files, 2);
        assert_eq!(stats.empty_files, 0);
        assert_eq!(stats.sequences, 3);
        assert_eq!(stats.matches, 4);
        assert_eq!(stats.duplicate_keys_overwritten, 0);
        assert_eq!(stats.output_files, 1);

        let text = fs::read_to_string(out.join("1.json")).unwrap();
        assert_eq!(
            text,
            "{\"AAAA\":{\"PF00002\":{\"score\":2},\"PTHR20000\":{\"score\":4}},\"MMMM\":{\"PTHR10000\":{\"score\":3}},\"ZZZZ\":{\"PF00001\":{\"score\":1}}}\n"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn duplicate_md5_and_model_overwrites_preserving_key_order() {
        let dir = make_temp_dir("dedup");
        let f1 = dir.join("a.json");
        let f2 = dir.join("b.json");
        let out = dir.join("combined");

        fs::write(
            &f1,
            r#"{"AAA":{"M1":{"v":1},"M2":{"v":2}}}"#,
        )
        .unwrap();
        fs::write(
            &f2,
            r#"{"AAA":{"M1":{"v":99},"M3":{"v":3}}}"#,
        )
        .unwrap();

        let stats = run_combine_matches(&[f1, f2], &out, 1000).unwrap();
        assert_eq!(stats.sequences, 1);
        assert_eq!(stats.matches, 3);
        assert_eq!(stats.duplicate_keys_overwritten, 1);

        let text = fs::read_to_string(out.join("1.json")).unwrap();
        assert_eq!(
            text,
            "{\"AAA\":{\"M1\":{\"v\":99},\"M2\":{\"v\":2},\"M3\":{\"v\":3}}}\n"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn handles_empty_and_no_match_files() {
        let dir = make_temp_dir("empty");
        let f1 = dir.join("empty.json");
        let f2 = dir.join("nomatch.json");
        let out = dir.join("combined");

        fs::write(&f1, "{}").unwrap();
        fs::write(&f2, r#"{"SEQ0":{"M1":{}},"SEQ1":{}}"#).unwrap();

        let stats = run_combine_matches(&[f1, f2], &out, 1000).unwrap();
        assert_eq!(stats.files, 2);
        assert_eq!(stats.empty_files, 1);
        assert_eq!(stats.sequences, 2);
        assert_eq!(stats.matches, 1);
        assert_eq!(stats.output_files, 1);

        let text = fs::read_to_string(out.join("1.json")).unwrap();
        assert_eq!(text, "{\"SEQ0\":{\"M1\":{}},\"SEQ1\":{}}\n");

        let all_empty_out = dir.join("all_empty");
        let e1 = dir.join("e1.json");
        fs::write(&e1, "{}\n").unwrap();
        let stats2 = run_combine_matches(&[e1], &all_empty_out, 1000).unwrap();
        assert_eq!(stats2.empty_files, 1);
        assert_eq!(stats2.sequences, 0);
        assert_eq!(stats2.output_files, 1);
        assert_eq!(
            fs::read_to_string(all_empty_out.join("1.json")).unwrap(),
            "{}\n"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn chunks_deterministically_and_reads_input_dir() {
        let dir = make_temp_dir("chunks");
        let in_dir = dir.join("in");
        fs::create_dir_all(&in_dir).unwrap();
        fs::write(in_dir.join("02.json"), r#"{"C":{"M":3},"E":{"M":5}}"#).unwrap();
        fs::write(in_dir.join("01.json"), r#"{"D":{"M":4},"A":{"M":1},"B":{"M":2}}"#).unwrap();
        let out = dir.join("out");

        let stats = run_combine_matches(std::slice::from_ref(&in_dir), &out, 2).unwrap();
        assert_eq!(stats.files, 2);
        assert_eq!(stats.sequences, 5);
        assert_eq!(stats.output_files, 3);

        assert_eq!(
            fs::read_to_string(out.join("1.json")).unwrap(),
            "{\"A\":{\"M\":1},\"B\":{\"M\":2}}\n"
        );
        assert_eq!(
            fs::read_to_string(out.join("2.json")).unwrap(),
            "{\"C\":{\"M\":3},\"D\":{\"M\":4}}\n"
        );
        assert_eq!(
            fs::read_to_string(out.join("3.json")).unwrap(),
            "{\"E\":{\"M\":5}}\n"
        );

        let out_single = dir.join("out_single");
        let stats_single = run_combine_matches(&[in_dir], &out_single, 0).unwrap();
        assert_eq!(stats_single.output_files, 1);
        assert_eq!(
            fs::read_to_string(out_single.join("1.json")).unwrap(),
            "{\"A\":{\"M\":1},\"B\":{\"M\":2},\"C\":{\"M\":3},\"D\":{\"M\":4},\"E\":{\"M\":5}}\n"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
