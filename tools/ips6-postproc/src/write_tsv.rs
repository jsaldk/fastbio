use crate::json::{parse_json, JsonValue};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[derive(Debug, Clone, Default)]
pub struct WriteTsvOptions {
    pub nucleic: bool,
    pub date: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct WriteTsvStats {
    pub files: usize,
    pub sequences: usize,
    pub rows: usize,
}

#[derive(Debug, Clone)]
struct SeqRow {
    id: String,
    length: usize,
}

pub(crate) fn sql_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

pub(crate) fn run_sqlite_query(db_path: &Path, sql: &str) -> Result<String, String> {
    let mut child = Command::new("sqlite3")
        .arg("-readonly")
        .arg("-noheader")
        .arg("-batch")
        .arg("-separator")
        .arg("\t")
        .arg(db_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn sqlite3: {}", e))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(sql.as_bytes())
            .map_err(|e| format!("failed to write sqlite3 stdin: {}", e))?;
    }

    let output = child
        .wait_with_output()
        .map_err(|e| format!("failed to wait for sqlite3: {}", e))?;
    if !output.status.success() {
        return Err(format!(
            "sqlite3 query failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    String::from_utf8(output.stdout)
        .map_err(|e| format!("sqlite3 stdout was not valid UTF-8: {}", e))
}

fn query_protein_seqs(
    db_path: &Path,
    md5s: &[&str],
) -> Result<HashMap<String, Vec<SeqRow>>, String> {
    let mut map: HashMap<String, Vec<SeqRow>> = HashMap::new();
    for chunk in md5s.chunks(1000) {
        if chunk.is_empty() {
            continue;
        }
        let placeholders = chunk
            .iter()
            .map(|m| sql_quote(m))
            .collect::<Vec<_>>()
            .join(", ");
        let sql = format!(
            "SELECT S.md5, P.id, length(trim(S.sequence, ' ' || char(9) || char(10) || char(11) || char(12) || char(13))) \
             FROM PROTEIN AS P \
             INNER JOIN PROTEIN_SEQUENCE AS S ON P.md5 = S.md5 \
             WHERE S.md5 IN ({});\n",
            placeholders
        );
        let stdout = run_sqlite_query(db_path, &sql)?;
        for line in stdout.lines() {
            if line.is_empty() {
                continue;
            }
            let mut parts = line.splitn(3, '\t');
            let md5 = parts
                .next()
                .ok_or_else(|| format!("malformed sqlite3 row (missing md5): {}", line))?;
            let id = parts
                .next()
                .ok_or_else(|| format!("malformed sqlite3 row (missing id): {}", line))?;
            let len_str = parts
                .next()
                .ok_or_else(|| format!("malformed sqlite3 row (missing length): {}", line))?;
            let length = len_str
                .parse::<usize>()
                .map_err(|e| format!("invalid sequence length '{}': {}", len_str, e))?;
            map.entry(md5.to_string()).or_default().push(SeqRow {
                id: id.to_string(),
                length,
            });
        }
    }
    Ok(map)
}

struct NucleicData {
    ordered_nt: Vec<(String, Vec<String>)>,
    nt_ids: HashMap<String, Vec<String>>,
    orf_map: HashMap<String, HashMap<String, Vec<SeqRow>>>,
}

fn query_nucleic_data(db_path: &Path, protein_md5s: &[&str]) -> Result<NucleicData, String> {
    let mut nt_order: Vec<String> = Vec::new();
    let mut nt_to_prots: HashMap<String, Vec<String>> = HashMap::new();
    let mut nt_to_prots_seen: HashMap<String, HashSet<String>> = HashMap::new();

    for chunk in protein_md5s.chunks(1000) {
        if chunk.is_empty() {
            continue;
        }
        let in_list = chunk
            .iter()
            .map(|m| sql_quote(m))
            .collect::<Vec<_>>()
            .join(", ");
        let sql = format!(
            "SELECT protein_md5, nt_md5 FROM PROTEIN_TO_NUCLEOTIDE WHERE protein_md5 IN ({});\n",
            in_list
        );
        let stdout = run_sqlite_query(db_path, &sql)?;
        for line in stdout.lines() {
            if line.is_empty() {
                continue;
            }
            let mut parts = line.splitn(2, '\t');
            let p_md5 = parts
                .next()
                .ok_or_else(|| format!("malformed P2N row: {}", line))?;
            let nt_md5 = parts
                .next()
                .ok_or_else(|| format!("malformed P2N row: {}", line))?;
            if !nt_to_prots.contains_key(nt_md5) {
                nt_order.push(nt_md5.to_string());
            }
            let seen = nt_to_prots_seen.entry(nt_md5.to_string()).or_default();
            if seen.insert(p_md5.to_string()) {
                nt_to_prots
                    .entry(nt_md5.to_string())
                    .or_default()
                    .push(p_md5.to_string());
            }
        }
    }

    let mut nt_ids: HashMap<String, Vec<String>> = HashMap::new();
    for chunk in nt_order.chunks(1000) {
        if chunk.is_empty() {
            continue;
        }
        let in_list = chunk
            .iter()
            .map(|m| sql_quote(m))
            .collect::<Vec<_>>()
            .join(", ");
        let sql = format!(
            "SELECT S.md5, N.id \
             FROM NUCLEOTIDE AS N \
             INNER JOIN NUCLEOTIDE_SEQUENCE AS S ON N.md5 = S.md5 \
             WHERE S.md5 IN ({});\n",
            in_list
        );
        let stdout = run_sqlite_query(db_path, &sql)?;
        for line in stdout.lines() {
            if line.is_empty() {
                continue;
            }
            let mut parts = line.splitn(2, '\t');
            let md5 = parts
                .next()
                .ok_or_else(|| format!("malformed nucleotide row: {}", line))?;
            let id = parts
                .next()
                .ok_or_else(|| format!("malformed nucleotide row: {}", line))?;
            nt_ids
                .entry(md5.to_string())
                .or_default()
                .push(id.to_string());
        }
    }

    let mut pairs: Vec<(String, String)> = Vec::new();
    let mut seen_pairs: HashSet<(String, String)> = HashSet::new();
    for nt_md5 in &nt_order {
        if let Some(p_list) = nt_to_prots.get(nt_md5) {
            for p_md5 in p_list {
                let key = (p_md5.clone(), nt_md5.clone());
                if seen_pairs.insert(key.clone()) {
                    pairs.push(key);
                }
            }
        }
    }

    let mut orf_map: HashMap<String, HashMap<String, Vec<SeqRow>>> = HashMap::new();
    for chunk in pairs.chunks(500) {
        if chunk.is_empty() {
            continue;
        }
        let conditions = chunk
            .iter()
            .map(|(p, n)| format!("(S.md5 = {} AND N.md5 = {})", sql_quote(p), sql_quote(n)))
            .collect::<Vec<_>>()
            .join(" OR ");
        let sql = format!(
            "SELECT P.md5, N.md5, P.id, length(trim(S.sequence, ' ' || char(9) || char(10) || char(11) || char(12) || char(13))) \
             FROM PROTEIN_SEQUENCE AS S \
             INNER JOIN PROTEIN AS P ON P.md5 = S.md5 \
             INNER JOIN PROTEIN_TO_NUCLEOTIDE AS N2P ON S.md5 = N2P.protein_md5 \
             INNER JOIN NUCLEOTIDE AS N ON N2P.nt_md5 = N.md5 \
             WHERE ({}) AND P.description LIKE 'source=' || N.id || '%';\n",
            conditions
        );
        let stdout = run_sqlite_query(db_path, &sql)?;
        for line in stdout.lines() {
            if line.is_empty() {
                continue;
            }
            let mut parts = line.splitn(4, '\t');
            let p_md5 = parts
                .next()
                .ok_or_else(|| format!("malformed ORF row: {}", line))?;
            let nt_md5 = parts
                .next()
                .ok_or_else(|| format!("malformed ORF row: {}", line))?;
            let id = parts
                .next()
                .ok_or_else(|| format!("malformed ORF row: {}", line))?;
            let len_str = parts
                .next()
                .ok_or_else(|| format!("malformed ORF row: {}", line))?;
            let length = len_str
                .parse::<usize>()
                .map_err(|e| format!("invalid ORF length '{}': {}", len_str, e))?;
            orf_map
                .entry(nt_md5.to_string())
                .or_default()
                .entry(p_md5.to_string())
                .or_default()
                .push(SeqRow {
                    id: id.to_string(),
                    length,
                });
        }
    }

    let ordered_nt: Vec<(String, Vec<String>)> = nt_order
        .into_iter()
        .map(|nt| {
            let prots = nt_to_prots.remove(&nt).unwrap_or_default();
            (nt, prots)
        })
        .collect();

    Ok(NucleicData {
        ordered_nt,
        nt_ids,
        orf_map,
    })
}

fn current_date_dd_mm_yyyy(override_date: Option<&str>) -> Result<String, String> {
    if let Some(d) = override_date {
        return Ok(d.to_string());
    }
    let output = Command::new("date")
        .arg("+%d-%m-%Y")
        .output()
        .map_err(|e| format!("failed to run 'date +%d-%m-%Y': {}", e))?;
    if !output.status.success() {
        return Err(format!(
            "date command failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

fn json_str_or_dash(val: Option<&JsonValue>) -> &str {
    match val {
        Some(JsonValue::String(s)) if !s.is_empty() => s.as_str(),
        _ => "-",
    }
}

fn json_scalar_str(val: Option<&JsonValue>) -> &str {
    match val {
        Some(JsonValue::Number(n)) => n.as_str(),
        Some(JsonValue::String(s)) => s.as_str(),
        _ => "null",
    }
}

fn write_match_rows<W: Write>(
    writer: &mut W,
    protein_md5: &str,
    parent_id: Option<&str>,
    seq_rows: &[SeqRow],
    match_val: &JsonValue,
    current_date: &str,
) -> Result<usize, String> {
    let locations = match match_val.get("locations").and_then(JsonValue::as_array) {
        Some(locs) if !locs.is_empty() => locs,
        _ => return Ok(0),
    };
    let sig = match_val
        .get("signature")
        .ok_or_else(|| format!("match for {} missing 'signature'", protein_md5))?;
    let library = sig
        .get("signatureLibraryRelease")
        .and_then(|r| r.get("library"))
        .and_then(JsonValue::as_str)
        .ok_or_else(|| {
            format!(
                "match for {} missing signature.signatureLibraryRelease.library",
                protein_md5
            )
        })?;
    let sig_acc = sig
        .get("accession")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| format!("match for {} missing signature.accession", protein_md5))?;
    let sig_desc = json_str_or_dash(sig.get("description"));
    let source = match_val
        .get("source")
        .and_then(JsonValue::as_str)
        .unwrap_or("null");

    let entry = sig.get("entry").filter(|v| !matches!(v, JsonValue::Null));
    let entry_acc = entry
        .map(|e| json_str_or_dash(e.get("accession")))
        .unwrap_or("-");
    let entry_desc = entry
        .map(|e| json_str_or_dash(e.get("description")))
        .unwrap_or("-");

    let appl = if source == "InterPro-N" {
        "interpro-n".to_string()
    } else {
        library.to_ascii_lowercase()
    };

    let mut go_terms: Vec<String> = Vec::new();
    if let Some(go_arr) = entry
        .and_then(|e| e.get("goXRefs"))
        .and_then(JsonValue::as_array)
    {
        for item in go_arr {
            if let Some(id) = item.get("id").and_then(JsonValue::as_str) {
                go_terms.push(format!("{}(InterPro)", id));
            }
        }
    }

    if appl == "panther" {
        if let Some(go_arr) = match_val
            .get("treegrafter")
            .and_then(|t| t.get("goXRefs"))
            .and_then(JsonValue::as_array)
        {
            for item in go_arr {
                if let Some(id) = item.get("id").and_then(JsonValue::as_str) {
                    go_terms.push(format!("{}(PANTHER)", id));
                }
            }
        }
    }

    let go_col = if go_terms.is_empty() {
        "-".to_string()
    } else {
        go_terms.join("|")
    };

    let mut pathways: Vec<String> = Vec::new();
    if let Some(pw_arr) = entry
        .and_then(|e| e.get("pathwayXRefs"))
        .and_then(JsonValue::as_array)
    {
        for item in pw_arr {
            if let (Some(db_name), Some(id)) = (
                item.get("databaseName").and_then(JsonValue::as_str),
                item.get("id").and_then(JsonValue::as_str),
            ) {
                pathways.push(format!("{}:{}", db_name, id));
            }
        }
    }

    let pw_col = if pathways.is_empty() {
        "-".to_string()
    } else {
        pathways.join("|")
    };

    let mut written = 0usize;
    for row in seq_rows {
        for loc in locations {
            let start = json_scalar_str(loc.get("start"));
            let end = json_scalar_str(loc.get("end"));
            let scoring = match appl.as_str() {
                "prints" | "panther" => json_scalar_str(match_val.get("evalue")),
                "signalp" | "hamap" | "interpro-n" | "prosite profiles" => {
                    json_scalar_str(loc.get("score"))
                }
                "coils" | "mobidb-lite" | "phobius" | "prosite patterns" | "deeptmhmm"
                | "deeptmhmm2" | "tmbed" => "-",
                _ => json_scalar_str(loc.get("evalue")),
            };

            if let Some(pid) = parent_id {
                write!(writer, "{}_{}", pid, row.id).map_err(|e| e.to_string())?;
            } else {
                writer.write_all(row.id.as_bytes()).map_err(|e| e.to_string())?;
            }
            writeln!(
                writer,
                "\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                protein_md5,
                row.length,
                library,
                sig_acc,
                sig_desc,
                start,
                end,
                scoring,
                source,
                current_date,
                entry_acc,
                entry_desc,
                go_col,
                pw_col
            )
            .map_err(|e| e.to_string())?;
            written += 1;
        }
    }

    Ok(written)
}

pub fn write_tsv_from_value<W: Write>(
    writer: &mut W,
    root: &JsonValue,
    seq_db_path: &Path,
    opts: &WriteTsvOptions,
    current_date: &str,
    seen_nucleic_md5s: &mut HashSet<String>,
) -> Result<(usize, usize), String> {
    let proteins = root
        .as_object()
        .ok_or_else(|| "top-level JSON must be an object keyed by protein MD5".to_string())?;
    if proteins.is_empty() {
        return Ok((0, 0));
    }

    let md5s: Vec<&str> = proteins.iter().map(|(k, _)| k.as_str()).collect();
    let mut rows_written = 0usize;

    if opts.nucleic {
        let data = query_nucleic_data(seq_db_path, &md5s)?;
        let protein_map: HashMap<&str, &JsonValue> =
            proteins.iter().map(|(k, v)| (k.as_str(), v)).collect();

        for (nt_md5, prot_md5s) in data.ordered_nt {
            if !seen_nucleic_md5s.insert(nt_md5.clone()) {
                continue;
            }
            let Some(parent_ids) = data.nt_ids.get(&nt_md5) else {
                continue;
            };
            for parent_id in parent_ids {
                for p_md5 in &prot_md5s {
                    let Some(matches_val) = protein_map.get(p_md5.as_str()) else {
                        continue;
                    };
                    let Some(matches_obj) = matches_val.as_object() else {
                        continue;
                    };
                    if matches_obj.is_empty() {
                        continue;
                    }
                    let Some(seq_rows) = data.orf_map.get(&nt_md5).and_then(|m| m.get(p_md5))
                    else {
                        continue;
                    };
                    for (_model_acc, match_val) in matches_obj {
                        rows_written += write_match_rows(
                            writer,
                            p_md5,
                            Some(parent_id),
                            seq_rows,
                            match_val,
                            current_date,
                        )?;
                    }
                }
            }
        }
    } else {
        let md5_to_seqs = query_protein_seqs(seq_db_path, &md5s)?;
        for (protein_md5, matches_val) in proteins {
            let Some(matches_obj) = matches_val.as_object() else {
                continue;
            };
            if matches_obj.is_empty() {
                continue;
            }
            let seq_rows = md5_to_seqs.get(protein_md5).ok_or_else(|| {
                format!(
                    "protein MD5 '{}' not found in {}",
                    protein_md5,
                    seq_db_path.display()
                )
            })?;
            for (_model_acc, match_val) in matches_obj {
                rows_written += write_match_rows(
                    writer,
                    protein_md5,
                    None,
                    seq_rows,
                    match_val,
                    current_date,
                )?;
            }
        }
    }

    Ok((proteins.len(), rows_written))
}

pub fn run_write_tsv(
    input_paths: &[PathBuf],
    seq_db_path: &Path,
    output_path: &Path,
    opts: &WriteTsvOptions,
) -> Result<WriteTsvStats, String> {
    if !seq_db_path.exists() {
        return Err(format!("seq db not found: {}", seq_db_path.display()));
    }
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {}", parent.display(), e))?;
        }
    }

    let current_date = current_date_dd_mm_yyyy(opts.date.as_deref())?;
    let out_file = File::create(output_path)
        .map_err(|e| format!("failed to create {}: {}", output_path.display(), e))?;
    let mut writer = BufWriter::with_capacity(256 * 1024, out_file);
    let mut seen_nucleic_md5s = HashSet::new();
    let mut stats = WriteTsvStats::default();
    let mut buf = Vec::new();

    for input_path in input_paths {
        buf.clear();
        File::open(input_path)
            .and_then(|mut f| f.read_to_end(&mut buf))
            .map_err(|e| format!("failed to read {}: {}", input_path.display(), e))?;
        let root = parse_json(&buf)
            .map_err(|e| format!("failed to parse {}: {}", input_path.display(), e))?;
        let (seqs, rows) = write_tsv_from_value(
            &mut writer,
            &root,
            seq_db_path,
            opts,
            &current_date,
            &mut seen_nucleic_md5s,
        )?;
        stats.files += 1;
        stats.sequences += seqs;
        stats.rows += rows;
    }

    writer
        .flush()
        .map_err(|e| format!("failed to flush {}: {}", output_path.display(), e))?;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seqdb::{load_sequences, LoadSequencesOptions};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "ips6_write_tsv_{}_{}_{}",
            name,
            std::process::id(),
            nanos
        ))
    }

    #[test]
    fn formats_multi_hit_go_pathway_scoring_and_nomatch() {
        let fasta_path = temp_path("sample.faa");
        let db_path = temp_path("sample.db");
        let json_path = temp_path("matches.json");
        let out_path = temp_path("out.tsv");

        fs::write(&fasta_path, ">seqA desc A\nMKTAYIAKQR\n>seqB desc B\nACDEFGHIKL\n>seqC\nACDEFGHIKL\n")
            .unwrap();
        let load_opts = LoadSequencesOptions {
            is_nucleic: false,
            is_translated: false,
            validate: true,
            split_dir: None,
            batch_size: None,
        };
        load_sequences(&fasta_path, &db_path, &load_opts).unwrap();

        let md5_a = crate::seqdb::md5_upper_hex(b"MKTAYIAKQR");
        let md5_b = crate::seqdb::md5_upper_hex(b"ACDEFGHIKL");
        let md5_nomatch = crate::seqdb::md5_upper_hex(b"GGGGGGGGGG");

        let payload = format!(
            r#"{{
  "{md5_a}": {{
    "PTHR10001": {{
      "modelAccession": "PTHR10001",
      "evalue": 1.2E-15,
      "source": "PANTHER",
      "signature": {{
        "accession": "PTHR10001",
        "description": "Test Panther",
        "signatureLibraryRelease": {{"library": "PANTHER", "version": "19.0"}},
        "entry": {{
          "accession": "IPR000100",
          "description": "Test Entry",
          "goXRefs": [{{"id": "GO:0000001"}}, {{"id": "GO:0000002"}}],
          "pathwayXRefs": [{{"databaseName": "Reactome", "id": "R-HSA-123"}}, {{"databaseName": "KEGG", "id": "map00010"}}]
        }}
      }},
      "treegrafter": {{
        "goXRefs": [{{"id": "GO:0000003"}}]
      }},
      "locations": [
        {{"start": 1, "end": 10, "evalue": 1.2E-15, "score": 45.0}}
      ]
    }}
  }},
  "{md5_nomatch}": {{}},
  "{md5_b}": {{
    "PS00010": {{
      "modelAccession": "PS00010",
      "evalue": null,
      "source": "PROSITE patterns",
      "signature": {{
        "accession": "PS00010",
        "description": null,
        "signatureLibraryRelease": {{"library": "PROSITE patterns", "version": "2026_01"}},
        "entry": null
      }},
      "locations": [
        {{"start": 2, "end": 5}},
        {{"start": 7, "end": 9}}
      ]
    }},
    "PF00001": {{
      "modelAccession": "PF00001",
      "evalue": 5.0E-8,
      "source": "InterPro-N",
      "signature": {{
        "accession": "PF00001",
        "description": "7tm_1",
        "signatureLibraryRelease": {{"library": "Pfam", "version": "38.2"}},
        "entry": null
      }},
      "locations": [
        {{"start": 1, "end": 10, "evalue": 5.0E-8, "score": 0.91}}
      ]
    }}
  }}
}}"#
        );
        fs::write(&json_path, payload).unwrap();

        let opts = WriteTsvOptions {
            nucleic: false,
            date: Some("26-12-2026".to_string()),
        };
        let stats =
            run_write_tsv(std::slice::from_ref(&json_path), &db_path, &out_path, &opts).unwrap();
        assert_eq!(stats.files, 1);
        assert_eq!(stats.sequences, 3);
        assert_eq!(stats.rows, 7);

        let got = fs::read_to_string(&out_path).unwrap();
        let expected = format!(
            "seqA\t{md5_a}\t10\tPANTHER\tPTHR10001\tTest Panther\t1\t10\t1.2E-15\tPANTHER\t26-12-2026\tIPR000100\tTest Entry\tGO:0000001(InterPro)|GO:0000002(InterPro)|GO:0000003(PANTHER)\tReactome:R-HSA-123|KEGG:map00010\n\
seqB\t{md5_b}\t10\tPROSITE patterns\tPS00010\t-\t2\t5\t-\tPROSITE patterns\t26-12-2026\t-\t-\t-\t-\n\
seqB\t{md5_b}\t10\tPROSITE patterns\tPS00010\t-\t7\t9\t-\tPROSITE patterns\t26-12-2026\t-\t-\t-\t-\n\
seqC\t{md5_b}\t10\tPROSITE patterns\tPS00010\t-\t2\t5\t-\tPROSITE patterns\t26-12-2026\t-\t-\t-\t-\n\
seqC\t{md5_b}\t10\tPROSITE patterns\tPS00010\t-\t7\t9\t-\tPROSITE patterns\t26-12-2026\t-\t-\t-\t-\n\
seqB\t{md5_b}\t10\tPfam\tPF00001\t7tm_1\t1\t10\t0.91\tInterPro-N\t26-12-2026\t-\t-\t-\t-\n\
seqC\t{md5_b}\t10\tPfam\tPF00001\t7tm_1\t1\t10\t0.91\tInterPro-N\t26-12-2026\t-\t-\t-\t-\n"
        );
        assert_eq!(got, expected);

        for p in [fasta_path, db_path, json_path, out_path] {
            let _ = fs::remove_file(p);
        }
    }

    #[test]
    fn handles_prints_and_empty_input() {
        let fasta_path = temp_path("prints.faa");
        let db_path = temp_path("prints.db");
        let json_path = temp_path("prints.json");
        let out_path = temp_path("prints.tsv");

        fs::write(&fasta_path, ">p1\nMKTAYIAKQR\n").unwrap();
        load_sequences(&fasta_path, &db_path, &LoadSequencesOptions::default()).unwrap();
        let md5_p1 = crate::seqdb::md5_upper_hex(b"MKTAYIAKQR");

        fs::write(
            &json_path,
            format!(
                r#"{{
  "{md5_p1}": {{
    "PR00001": {{
      "modelAccession": "PR00001",
      "evalue": 3.4E-9,
      "source": "PRINTS",
      "signature": {{
        "accession": "PR00001",
        "description": "Fingerprint",
        "signatureLibraryRelease": {{"library": "PRINTS", "version": "42.0"}},
        "entry": null
      }},
      "locations": [{{"start": 1, "end": 5, "evalue": null}}]
    }}
  }}
}}"#
            ),
        )
        .unwrap();

        let opts = WriteTsvOptions {
            nucleic: false,
            date: Some("01-01-2026".to_string()),
        };
        let stats =
            run_write_tsv(std::slice::from_ref(&json_path), &db_path, &out_path, &opts).unwrap();
        assert_eq!(stats.rows, 1);
        let got = fs::read_to_string(&out_path).unwrap();
        assert_eq!(
            got,
            format!("p1\t{md5_p1}\t10\tPRINTS\tPR00001\tFingerprint\t1\t5\t3.4E-9\tPRINTS\t01-01-2026\t-\t-\t-\t-\n")
        );

        fs::write(&json_path, "{}").unwrap();
        let empty_stats =
            run_write_tsv(std::slice::from_ref(&json_path), &db_path, &out_path, &opts).unwrap();
        assert_eq!(empty_stats.sequences, 0);
        assert_eq!(empty_stats.rows, 0);
        assert_eq!(fs::read_to_string(&out_path).unwrap(), "");

        for p in [fasta_path, db_path, json_path, out_path] {
            let _ = fs::remove_file(p);
        }
    }
}
