use crate::json::{parse_json, JsonValue};
use crate::write_tsv::{run_sqlite_query, sql_quote};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default)]
pub struct WriteGff3Options {
    pub nucleic: bool,
    pub interproscan_version: String,
    pub interpro_version: String,
}

#[derive(Debug, Clone, Default)]
pub struct WriteGff3Stats {
    pub files: usize,
    pub sequences: usize,
    pub features: usize,
}

struct ProteinSeqGroup {
    sequence: String,
    ids: Vec<String>,
}

fn query_protein_seqs(
    db_path: &Path,
    md5s: &[&str],
) -> Result<HashMap<String, ProteinSeqGroup>, String> {
    let mut map: HashMap<String, ProteinSeqGroup> = HashMap::new();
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
            "SELECT S.md5, P.id, trim(S.sequence, ' ' || char(9) || char(10) || char(11) || char(12) || char(13)) \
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
            let seq = parts
                .next()
                .ok_or_else(|| format!("malformed sqlite3 row (missing sequence): {}", line))?;
            let entry = map.entry(md5.to_string()).or_insert_with(|| ProteinSeqGroup {
                sequence: seq.to_string(),
                ids: Vec::new(),
            });
            entry.ids.push(id.to_string());
        }
    }
    Ok(map)
}

struct NtSeqRow {
    id: String,
    sequence: String,
}

struct OrfRow {
    id: String,
    description: String,
}

struct NucleicGff3Data {
    ordered_nt: Vec<(String, Vec<String>)>,
    nt_seqs: HashMap<String, Vec<NtSeqRow>>,
    orf_map: HashMap<String, HashMap<String, Vec<OrfRow>>>,
}

fn query_nucleic_data(db_path: &Path, protein_md5s: &[&str]) -> Result<NucleicGff3Data, String> {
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

    let mut nt_seqs: HashMap<String, Vec<NtSeqRow>> = HashMap::new();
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
            "SELECT S.md5, N.id, trim(S.sequence, ' ' || char(9) || char(10) || char(11) || char(12) || char(13)) \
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
            let mut parts = line.splitn(3, '\t');
            let md5 = parts
                .next()
                .ok_or_else(|| format!("malformed nucleotide row: {}", line))?;
            let id = parts
                .next()
                .ok_or_else(|| format!("malformed nucleotide row: {}", line))?;
            let seq = parts
                .next()
                .ok_or_else(|| format!("malformed nucleotide row: {}", line))?;
            nt_seqs.entry(md5.to_string()).or_default().push(NtSeqRow {
                id: id.to_string(),
                sequence: seq.to_string(),
            });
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

    let mut orf_map: HashMap<String, HashMap<String, Vec<OrfRow>>> = HashMap::new();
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
            "SELECT P.md5, N.md5, P.id, P.description \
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
            let description = parts
                .next()
                .ok_or_else(|| format!("malformed ORF row: {}", line))?;
            orf_map
                .entry(nt_md5.to_string())
                .or_default()
                .entry(p_md5.to_string())
                .or_default()
                .push(OrfRow {
                    id: id.to_string(),
                    description: description.to_string(),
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

    Ok(NucleicGff3Data {
        ordered_nt,
        nt_seqs,
        orf_map,
    })
}

pub(crate) fn parse_esl_coords(desc: &str) -> Result<(i64, i64, &'static str), String> {
    let rest = desc
        .strip_prefix("source=")
        .ok_or_else(|| format!("ORF description missing source=: {}", desc))?;
    let after_source = rest
        .split_once(char::is_whitespace)
        .ok_or_else(|| format!("ORF description missing whitespace after source: {}", desc))?
        .1
        .trim_start();
    if after_source.starts_with('"') {
        return Err(format!("invalid source in ORF description: {}", desc));
    }
    let after_coords = after_source
        .strip_prefix("coords=")
        .ok_or_else(|| format!("ORF description missing coords=: {}", desc))?;
    let (coords_tok, rest2) = after_coords
        .split_once(char::is_whitespace)
        .ok_or_else(|| format!("ORF description missing fields after coords=: {}", desc))?;
    let (start_s, end_s) = coords_tok
        .split_once("..")
        .ok_or_else(|| format!("ORF coords missing '..': {}", desc))?;
    let start = start_s
        .parse::<i64>()
        .map_err(|e| format!("invalid ORF start '{}': {}", start_s, e))?;
    let end = end_s
        .parse::<i64>()
        .map_err(|e| format!("invalid ORF end '{}': {}", end_s, e))?;

    let rest2 = rest2.trim_start();
    let after_len = rest2
        .strip_prefix("length=")
        .ok_or_else(|| format!("ORF description missing length=: {}", desc))?;
    let (len_tok, rest3) = after_len
        .split_once(char::is_whitespace)
        .ok_or_else(|| format!("ORF description missing fields after length=: {}", desc))?;
    if len_tok.is_empty() || !len_tok.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("invalid ORF length '{}': {}", len_tok, desc));
    }

    let rest3 = rest3.trim_start();
    let after_frame = rest3
        .strip_prefix("frame=")
        .ok_or_else(|| format!("ORF description missing frame=: {}", desc))?;
    let (frame_tok, rest4) = after_frame
        .split_once(char::is_whitespace)
        .ok_or_else(|| format!("ORF description missing desc= after frame=: {}", desc))?;
    let frame = frame_tok
        .parse::<i64>()
        .map_err(|e| format!("invalid ORF frame '{}': {}", frame_tok, e))?;

    if !rest4.trim_start().starts_with("desc=") {
        return Err(format!("ORF description missing desc=: {}", desc));
    }
    let strand = if frame < 4 { "+" } else { "-" };
    Ok((start, end, strand))
}

fn feature_type_for(
    member_db: &str,
    sig_acc: &str,
    sig_desc: Option<&str>,
    sig_type: Option<&str>,
) -> &'static str {
    match member_db {
        "CATH-Gene3D" | "CATH-FunFam" | "CDD" | "PROSITE profiles" | "SMART" | "SUPERFAMILY" => {
            "polypeptide_domain"
        }
        "NCBIFAM" | "Pfam" => match sig_type.map(|t| t.to_ascii_uppercase()).as_deref() {
            Some("DOMAIN") | Some("REPEAT") => "polypeptide_domain",
            _ => "polypeptide_region",
        },
        "PRINTS" | "PROSITE patterns" => "polypeptide_motif",
        "SignalP" => "signal_peptide",
        "AntiFam" => "spurious_protein",
        "COILS" => "coiled_coil",
        "TMHMM" | "DeepTMHMM" => match sig_acc.to_ascii_uppercase().as_str() {
            "TRANSMEMBRANE ALPHA HELIX" => "transmembrane_helix",
            "TRANSMEMBRANE BETA BARREL" => "transmembrane_polypeptide_region",
            "PERIPLASMIC DOMAIN" => "non_cytoplasmic_polypeptide_region",
            _ => "signal_peptide",
        },
        "DeepTMHMM2" => match sig_acc {
            "TM_HELIX" => "transmembrane_helix",
            "TM_BETA" => "transmembrane_polypeptide_region",
            "REENTRANT" | "INTERFACIAL" => "intramembrane_polypeptide_region",
            "INSIDE" | "OUTSIDE" => "polypeptide_region",
            "TRANSIT_PEPTIDE" => "transit_peptide",
            _ => "signal_peptide",
        },
        "Phobius" => match sig_desc
            .unwrap_or("")
            .to_ascii_uppercase()
            .as_str()
        {
            "CYTOPLASMIC DOMAIN" => "cytoplasmic_polypeptide_region",
            "NON CYTOPLASMIC DOMAIN" => "non_cytoplasmic_polypeptide_region",
            "TRANSMEMBRANE REGION" => "transmembrane_polypeptide_region",
            _ => "signal_peptide",
        },
        "TMbed" => match sig_acc.to_ascii_uppercase().as_str() {
            "TMHELIX_IN-TO-OUT" | "TMHELIX_OUT-TO-IN" => "transmembrane_helix",
            "TMBETA-OUT-TO-IN" | "TMBETA-IN-TO-OUT" => "transmembrane_polypeptide_region",
            _ => "signal_peptide",
        },
        _ => "polypeptide_region",
    }
}

fn json_score_str(val: Option<&JsonValue>) -> &str {
    match val {
        Some(JsonValue::Number(n)) => {
            if let Ok(v) = n.parse::<f64>() {
                if v == 0.0 {
                    return ".";
                }
            }
            n.as_str()
        }
        Some(JsonValue::String(s)) if !s.is_empty() => s.as_str(),
        _ => ".",
    }
}

fn json_i64(val: Option<&JsonValue>, field: &str) -> Result<i64, String> {
    match val {
        Some(JsonValue::Number(n)) => n
            .parse::<i64>()
            .map_err(|e| format!("invalid integer for '{}': '{}' ({})", field, n, e)),
        other => Err(format!("missing or non-numeric '{}': {:?}", field, other)),
    }
}

fn json_truthy_str(val: Option<&JsonValue>) -> Option<&str> {
    match val {
        Some(JsonValue::String(s)) if !s.is_empty() => Some(s.as_str()),
        _ => None,
    }
}

fn write_fasta_entry<W: Write>(writer: &mut W, id: &str, sequence: &str) -> Result<(), String> {
    writeln!(writer, ">{}", id).map_err(|e| e.to_string())?;
    let bytes = sequence.as_bytes();
    let mut pos = 0usize;
    while pos + 60 <= bytes.len() {
        writer
            .write_all(&bytes[pos..pos + 60])
            .map_err(|e| e.to_string())?;
        writer.write_all(b"\n").map_err(|e| e.to_string())?;
        pos += 60;
    }
    if pos < bytes.len() {
        writer.write_all(&bytes[pos..]).map_err(|e| e.to_string())?;
    }
    writer.write_all(b"\n").map_err(|e| e.to_string())?;
    Ok(())
}

fn write_feature_line<W: Write>(
    writer: &mut W,
    seq_id: &str,
    match_val: &JsonValue,
    loc: &JsonValue,
    parent_id: Option<&str>,
    cds_start: Option<i64>,
    strand: Option<&str>,
) -> Result<(), String> {
    let sig = match_val
        .get("signature")
        .ok_or_else(|| format!("match for {} missing 'signature'", seq_id))?;
    let member_db = sig
        .get("signatureLibraryRelease")
        .and_then(|r| r.get("library"))
        .and_then(JsonValue::as_str)
        .ok_or_else(|| {
            format!(
                "match for {} missing signature.signatureLibraryRelease.library",
                seq_id
            )
        })?;
    let sig_acc = sig
        .get("accession")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| format!("match for {} missing signature.accession", seq_id))?;
    let sig_desc = json_truthy_str(sig.get("description"));
    let sig_type = json_truthy_str(sig.get("type"));
    let sig_name = json_truthy_str(sig.get("name"));
    let source = match_val
        .get("source")
        .and_then(JsonValue::as_str)
        .unwrap_or("null");

    let entry = sig.get("entry").filter(|v| !matches!(v, JsonValue::Null));
    let interpro_acc = entry.and_then(|e| json_truthy_str(e.get("accession")));

    let mut go_terms: Vec<&str> = Vec::new();
    let mut go_seen: HashSet<&str> = HashSet::new();
    if member_db == "PANTHER" {
        if let Some(arr) = match_val
            .get("treegrafter")
            .and_then(|t| t.get("goXRefs"))
            .and_then(JsonValue::as_array)
        {
            for item in arr {
                if let Some(id) = item.get("id").and_then(JsonValue::as_str) {
                    if go_seen.insert(id) {
                        go_terms.push(id);
                    }
                }
            }
        }
    }
    if let Some(arr) = entry
        .and_then(|e| e.get("goXRefs"))
        .and_then(JsonValue::as_array)
    {
        for item in arr {
            if let Some(id) = item.get("id").and_then(JsonValue::as_str) {
                if go_seen.insert(id) {
                    go_terms.push(id);
                }
            }
        }
    }

    let feature_type = feature_type_for(member_db, sig_acc, sig_desc, sig_type);

    let score = if source == "InterPro-N" {
        json_score_str(loc.get("score"))
    } else if member_db == "PRINTS" {
        json_score_str(match_val.get("evalue"))
    } else if member_db == "SignalP" || member_db == "HAMAP" || member_db == "PROSITE profiles" {
        json_score_str(loc.get("score"))
    } else {
        json_score_str(loc.get("evalue"))
    };

    let (name, alias) = if let Some(n) = sig_name {
        (n, Some(sig_acc))
    } else {
        (sig_acc, None)
    };

    let (signalp_mode, signalp_org) = if member_db == "SignalP" {
        let model_acc = match_val
            .get("modelAccession")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| format!("SignalP match for {} missing modelAccession", seq_id))?;
        let parts: Vec<&str> = model_acc.split('_').collect();
        if parts.len() != 3 {
            return Err(format!(
                "SignalP modelAccession must have 3 '_'-separated parts, got '{}'",
                model_acc
            ));
        }
        (Some(parts[1]), Some(parts[2]))
    } else {
        (None, None)
    };

    let loc_start = json_i64(loc.get("start"), "start")?;
    let loc_end = json_i64(loc.get("end"), "end")?;
    let (feat_start, feat_end) = if let Some(cs) = cds_start {
        ((loc_start - 1) * 3 + cs, loc_end * 3 + cs - 1)
    } else {
        (loc_start, loc_end)
    };

    let phase = if parent_id.is_some() { "0" } else { "." };
    let strand_str = strand.unwrap_or(".");
    let representative = match loc.get("representative") {
        Some(JsonValue::Bool(b)) => *b,
        _ => false,
    };

    write!(
        writer,
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\tName={}",
        seq_id, source, feature_type, feat_start, feat_end, score, strand_str, phase, name
    )
    .map_err(|e| e.to_string())?;

    if let Some(a) = alias {
        write!(writer, ";Alias={}", a).map_err(|e| e.to_string())?;
    }
    if let Some(m) = signalp_mode {
        if !m.is_empty() {
            write!(writer, ";Mode={}", m).map_err(|e| e.to_string())?;
        }
    }
    if let Some(o) = signalp_org {
        if !o.is_empty() {
            write!(writer, ";Organism={}", o).map_err(|e| e.to_string())?;
        }
    }
    if let Some(pid) = parent_id {
        if !pid.is_empty() {
            write!(writer, ";Parent={}", pid).map_err(|e| e.to_string())?;
        }
    }
    if let Some(ipr) = interpro_acc {
        write!(writer, ";Dbxref=InterPro:{}", ipr).map_err(|e| e.to_string())?;
    }
    if source == "InterPro-N" {
        write!(writer, ";Dbxref={}:{}", member_db, sig_acc).map_err(|e| e.to_string())?;
    }
    if !go_terms.is_empty() {
        write!(writer, ";Ontology_term={}", go_terms[0]).map_err(|e| e.to_string())?;
        for term in &go_terms[1..] {
            write!(writer, ",{}", term).map_err(|e| e.to_string())?;
        }
    }
    if let Some(t) = sig_type {
        write!(writer, ";type={}", t).map_err(|e| e.to_string())?;
    }
    writeln!(writer, ";representative={}", representative).map_err(|e| e.to_string())?;
    Ok(())
}

fn write_gff3_from_value<W: Write, F: Write>(
    gff3_writer: &mut W,
    fasta_writer: &mut F,
    root: &JsonValue,
    seq_db_path: &Path,
    opts: &WriteGff3Options,
    seen_nucleic_md5s: &mut HashSet<String>,
) -> Result<(usize, usize), String> {
    let proteins = root
        .as_object()
        .ok_or_else(|| "top-level JSON must be an object keyed by protein MD5".to_string())?;
    if proteins.is_empty() {
        return Ok((0, 0));
    }

    let md5s: Vec<&str> = proteins.iter().map(|(k, _)| k.as_str()).collect();
    let mut seqs_written = 0usize;
    let mut features_written = 0usize;

    if opts.nucleic {
        let data = query_nucleic_data(seq_db_path, &md5s)?;
        let protein_map: HashMap<&str, &JsonValue> =
            proteins.iter().map(|(k, v)| (k.as_str(), v)).collect();

        for (nt_md5, prot_md5s) in data.ordered_nt {
            if !seen_nucleic_md5s.insert(nt_md5.clone()) {
                continue;
            }
            let Some(nt_rows) = data.nt_seqs.get(&nt_md5) else {
                continue;
            };
            for nt in nt_rows {
                let seq_len = nt.sequence.len();
                writeln!(gff3_writer, "##sequence-region {} 1 {}", nt.id, seq_len)
                    .map_err(|e| e.to_string())?;
                seqs_written += 1;

                for p_md5 in &prot_md5s {
                    let Some(orf_rows) = data.orf_map.get(&nt_md5).and_then(|m| m.get(p_md5))
                    else {
                        continue;
                    };
                    let matches_obj = protein_map
                        .get(p_md5.as_str())
                        .and_then(|v| v.as_object());
                    for row in orf_rows {
                        let (start, end, strand) = parse_esl_coords(&row.description)?;
                        let parent_id = format!("{}_{}", nt.id, row.id);
                        let (cds_out_start, cds_out_end, cds_base) = if strand == "+" {
                            (start, end, start)
                        } else {
                            (end, start, end)
                        };
                        writeln!(
                            gff3_writer,
                            "{}\tesl-translate\tCDS\t{}\t{}\t.\t{}\t0\tID={}",
                            nt.id, cds_out_start, cds_out_end, strand, parent_id
                        )
                        .map_err(|e| e.to_string())?;
                        if let Some(m_obj) = matches_obj {
                            for (_model_acc, match_val) in m_obj {
                                if let Some(locs) =
                                    match_val.get("locations").and_then(JsonValue::as_array)
                                {
                                    for loc in locs {
                                        write_feature_line(
                                            gff3_writer,
                                            &nt.id,
                                            match_val,
                                            loc,
                                            Some(&parent_id),
                                            Some(cds_base),
                                            Some(strand),
                                        )?;
                                        features_written += 1;
                                    }
                                }
                            }
                        }
                    }
                }

                write_fasta_entry(fasta_writer, &nt.id, &nt.sequence)?;
            }
        }
    } else {
        let md5_to_seqs = query_protein_seqs(seq_db_path, &md5s)?;
        for (protein_md5, matches_val) in proteins {
            let group = md5_to_seqs.get(protein_md5).ok_or_else(|| {
                format!(
                    "protein MD5 '{}' not found in {}",
                    protein_md5,
                    seq_db_path.display()
                )
            })?;
            let seq_len = group.sequence.len();
            let matches_obj = matches_val.as_object();
            for seq_id in &group.ids {
                writeln!(gff3_writer, "##sequence-region {} 1 {}", seq_id, seq_len)
                    .map_err(|e| e.to_string())?;
                seqs_written += 1;
                if let Some(m_obj) = matches_obj {
                    for (_model_acc, match_val) in m_obj {
                        if let Some(locs) =
                            match_val.get("locations").and_then(JsonValue::as_array)
                        {
                            for loc in locs {
                                write_feature_line(
                                    gff3_writer,
                                    seq_id,
                                    match_val,
                                    loc,
                                    None,
                                    None,
                                    None,
                                )?;
                                features_written += 1;
                            }
                        }
                    }
                }
                write_fasta_entry(fasta_writer, seq_id, &group.sequence)?;
            }
        }
    }

    Ok((seqs_written, features_written))
}

pub fn run_write_gff3(
    input_paths: &[PathBuf],
    seq_db_path: &Path,
    output_path: &Path,
    opts: &WriteGff3Options,
) -> Result<WriteGff3Stats, String> {
    if !seq_db_path.exists() {
        return Err(format!("seq db not found: {}", seq_db_path.display()));
    }
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {}", parent.display(), e))?;
        }
    }

    let file_name = output_path
        .file_name()
        .ok_or_else(|| format!("invalid output path: {}", output_path.display()))?
        .to_string_lossy();
    let temp_fasta_path = output_path.with_file_name(format!("{}.fasta", file_name));

    let out_file = File::create(output_path)
        .map_err(|e| format!("failed to create {}: {}", output_path.display(), e))?;
    let mut gff3_writer = BufWriter::with_capacity(256 * 1024, out_file);
    let fasta_file = File::create(&temp_fasta_path)
        .map_err(|e| format!("failed to create {}: {}", temp_fasta_path.display(), e))?;
    let mut fasta_writer = BufWriter::with_capacity(256 * 1024, fasta_file);

    writeln!(gff3_writer, "##gff-version 3.1.26").map_err(|e| e.to_string())?;
    writeln!(gff3_writer, "##interpro-version {}", opts.interpro_version)
        .map_err(|e| e.to_string())?;
    writeln!(
        gff3_writer,
        "##interproscan-version {}",
        opts.interproscan_version
    )
    .map_err(|e| e.to_string())?;
    writeln!(fasta_writer, "##FASTA").map_err(|e| e.to_string())?;

    let mut seen_nucleic_md5s = HashSet::new();
    let mut stats = WriteGff3Stats::default();
    let mut buf = Vec::new();

    for input_path in input_paths {
        buf.clear();
        File::open(input_path)
            .and_then(|mut f| f.read_to_end(&mut buf))
            .map_err(|e| format!("failed to read {}: {}", input_path.display(), e))?;
        let root = parse_json(&buf)
            .map_err(|e| format!("failed to parse {}: {}", input_path.display(), e))?;
        let (seqs, features) = write_gff3_from_value(
            &mut gff3_writer,
            &mut fasta_writer,
            &root,
            seq_db_path,
            opts,
            &mut seen_nucleic_md5s,
        )?;
        stats.files += 1;
        stats.sequences += seqs;
        stats.features += features;
    }

    fasta_writer
        .flush()
        .map_err(|e| format!("failed to flush {}: {}", temp_fasta_path.display(), e))?;
    drop(fasta_writer);

    let reader = BufReader::with_capacity(
        256 * 1024,
        File::open(&temp_fasta_path)
            .map_err(|e| format!("failed to reopen {}: {}", temp_fasta_path.display(), e))?,
    );
    for line in reader.lines() {
        let line = line.map_err(|e| e.to_string())?;
        writeln!(gff3_writer, "{}", line).map_err(|e| e.to_string())?;
    }
    gff3_writer
        .flush()
        .map_err(|e| format!("failed to flush {}: {}", output_path.display(), e))?;
    fs::remove_file(&temp_fasta_path)
        .map_err(|e| format!("failed to remove {}: {}", temp_fasta_path.display(), e))?;

    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seqdb::{load_sequences, md5_upper_hex, LoadSequencesOptions};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "ips6_write_gff3_{}_{}_{}",
            name,
            std::process::id(),
            nanos
        ))
    }

    #[test]
    fn formats_multi_hit_go_dedup_repr_signalp_interpron_and_nomatch() {
        let fasta_path = temp_path("sample.faa");
        let db_path = temp_path("sample.db");
        let json_path = temp_path("matches.json");
        let out_path = temp_path("out.gff3");

        let seq_60 = "M".repeat(60);
        fs::write(
            &fasta_path,
            format!(">seqA\nMKTAYIAKQR\n>seqExact60\n{}\n>seqNoMatch\nGGGGGGGGGG\n", seq_60),
        )
        .unwrap();
        load_sequences(&fasta_path, &db_path, &LoadSequencesOptions::default()).unwrap();

        let md5_a = md5_upper_hex(b"MKTAYIAKQR");
        let md5_60 = md5_upper_hex(seq_60.as_bytes());
        let md5_nomatch = md5_upper_hex(b"GGGGGGGGGG");

        let payload = format!(
            r#"{{
  "{md5_a}": {{
    "PTHR10001": {{
      "modelAccession": "PTHR10001",
      "evalue": 1.2E-15,
      "source": "PANTHER",
      "signature": {{
        "accession": "PTHR10001",
        "name": "Kinase",
        "description": "Test Panther",
        "type": "Family",
        "signatureLibraryRelease": {{"library": "PANTHER", "version": "19.0"}},
        "entry": {{
          "accession": "IPR000100",
          "goXRefs": [{{"id": "GO:0000002"}}, {{"id": "GO:0000003"}}]
        }}
      }},
      "treegrafter": {{
        "goXRefs": [{{"id": "GO:0000001"}}, {{"id": "GO:0000002"}}]
      }},
      "locations": [
        {{"start": 1, "end": 10, "evalue": 1.2E-15, "representative": true}}
      ]
    }},
    "SignalP_fast_eukarya": {{
      "modelAccession": "SignalP_fast_eukarya",
      "evalue": null,
      "source": "SignalP",
      "signature": {{
        "accession": "SP",
        "name": null,
        "description": "Signal peptide",
        "type": null,
        "signatureLibraryRelease": {{"library": "SignalP", "version": "6.0"}},
        "entry": null
      }},
      "locations": [
        {{"start": 1, "end": 5, "score": 0.99, "representative": false}}
      ]
    }},
    "PF00001": {{
      "modelAccession": "PF00001",
      "evalue": 0.0,
      "source": "InterPro-N",
      "signature": {{
        "accession": "PF00001",
        "name": "7tm_1",
        "description": "7tm",
        "type": "Domain",
        "signatureLibraryRelease": {{"library": "Pfam", "version": "38.2"}},
        "entry": {{"accession": "IPR000276"}}
      }},
      "locations": [
        {{"start": 2, "end": 4, "score": 0.0, "representative": false}},
        {{"start": 6, "end": 9, "score": 0.88, "representative": true}}
      ]
    }}
  }},
  "{md5_60}": {{
    "PR00001": {{
      "modelAccession": "PR00001",
      "evalue": 3.4E-9,
      "source": "PRINTS",
      "signature": {{
        "accession": "PR00001",
        "name": null,
        "description": "Fingerprint",
        "type": null,
        "signatureLibraryRelease": {{"library": "PRINTS", "version": "42.0"}},
        "entry": null
      }},
      "locations": [
        {{"start": 5, "end": 12, "evalue": null, "representative": false}}
      ]
    }}
  }},
  "{md5_nomatch}": {{}}
}}"#
        );
        fs::write(&json_path, payload).unwrap();

        let opts = WriteGff3Options {
            nucleic: false,
            interproscan_version: "6.0.3.0".to_string(),
            interpro_version: "109.0".to_string(),
        };
        let stats =
            run_write_gff3(std::slice::from_ref(&json_path), &db_path, &out_path, &opts).unwrap();
        assert_eq!(stats.files, 1);
        assert_eq!(stats.sequences, 3);
        assert_eq!(stats.features, 5);

        let got = fs::read_to_string(&out_path).unwrap();
        let expected = format!(
            "##gff-version 3.1.26\n\
##interpro-version 109.0\n\
##interproscan-version 6.0.3.0\n\
##sequence-region seqA 1 10\n\
seqA\tPANTHER\tpolypeptide_region\t1\t10\t1.2E-15\t.\t.\tName=Kinase;Alias=PTHR10001;Dbxref=InterPro:IPR000100;Ontology_term=GO:0000001,GO:0000002,GO:0000003;type=Family;representative=true\n\
seqA\tSignalP\tsignal_peptide\t1\t5\t0.99\t.\t.\tName=SP;Mode=fast;Organism=eukarya;representative=false\n\
seqA\tInterPro-N\tpolypeptide_domain\t2\t4\t.\t.\t.\tName=7tm_1;Alias=PF00001;Dbxref=InterPro:IPR000276;Dbxref=Pfam:PF00001;type=Domain;representative=false\n\
seqA\tInterPro-N\tpolypeptide_domain\t6\t9\t0.88\t.\t.\tName=7tm_1;Alias=PF00001;Dbxref=InterPro:IPR000276;Dbxref=Pfam:PF00001;type=Domain;representative=true\n\
##sequence-region seqExact60 1 60\n\
seqExact60\tPRINTS\tpolypeptide_motif\t5\t12\t3.4E-9\t.\t.\tName=PR00001;representative=false\n\
##sequence-region seqNoMatch 1 10\n\
##FASTA\n\
>seqA\n\
MKTAYIAKQR\n\
>seqExact60\n\
{seq_60}\n\
\n\
>seqNoMatch\n\
GGGGGGGGGG\n"
        );
        assert_eq!(got, expected);

        for p in [fasta_path, db_path, json_path, out_path] {
            let _ = fs::remove_file(p);
        }
    }

    #[test]
    fn maps_feature_types_and_handles_empty_input() {
        assert_eq!(
            feature_type_for("CATH-Gene3D", "G3DSA:1", None, None),
            "polypeptide_domain"
        );
        assert_eq!(
            feature_type_for("NCBIFAM", "NF1", None, Some("Repeat")),
            "polypeptide_domain"
        );
        assert_eq!(
            feature_type_for("Pfam", "PF1", None, Some("Family")),
            "polypeptide_region"
        );
        assert_eq!(
            feature_type_for("PROSITE patterns", "PS1", None, None),
            "polypeptide_motif"
        );
        assert_eq!(
            feature_type_for("AntiFam", "ANF1", None, None),
            "spurious_protein"
        );
        assert_eq!(feature_type_for("COILS", "Coil", None, None), "coiled_coil");
        assert_eq!(
            feature_type_for("DeepTMHMM2", "TRANSIT_PEPTIDE", None, None),
            "transit_peptide"
        );
        assert_eq!(
            feature_type_for("Phobius", "x", Some("CYTOPLASMIC DOMAIN"), None),
            "cytoplasmic_polypeptide_region"
        );
        assert_eq!(
            feature_type_for("TMbed", "TMHELIX_IN-TO-OUT", None, None),
            "transmembrane_helix"
        );

        let fasta_path = temp_path("empty.faa");
        let db_path = temp_path("empty.db");
        let json_path = temp_path("empty.json");
        let out_path = temp_path("empty.gff3");
        fs::write(&fasta_path, ">p1\nMKTAY\n").unwrap();
        load_sequences(&fasta_path, &db_path, &LoadSequencesOptions::default()).unwrap();
        fs::write(&json_path, "{}").unwrap();
        let opts = WriteGff3Options {
            nucleic: false,
            interproscan_version: "6.0.3.0".to_string(),
            interpro_version: "109.0".to_string(),
        };
        let stats =
            run_write_gff3(std::slice::from_ref(&json_path), &db_path, &out_path, &opts).unwrap();
        assert_eq!(stats.sequences, 0);
        assert_eq!(stats.features, 0);
        assert_eq!(
            fs::read_to_string(&out_path).unwrap(),
            "##gff-version 3.1.26\n##interpro-version 109.0\n##interproscan-version 6.0.3.0\n##FASTA\n"
        );
        for p in [fasta_path, db_path, json_path, out_path] {
            let _ = fs::remove_file(p);
        }
    }

    #[test]
    fn parses_esl_coords_and_nucleic_strands() {
        assert_eq!(
            parse_esl_coords("source=seq1 coords=10..99 length=30 frame=1 desc=abc").unwrap(),
            (10, 99, "+")
        );
        assert_eq!(
            parse_esl_coords("source=seq1 coords=99..10 length=30 frame=5 desc=abc").unwrap(),
            (99, 10, "-")
        );
        assert!(parse_esl_coords("invalid").is_err());
    }
}
