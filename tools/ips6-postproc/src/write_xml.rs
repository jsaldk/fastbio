use crate::json::{parse_json, JsonValue};
use crate::write_gff3::parse_esl_coords;
use crate::write_tsv::{run_sqlite_query, sql_quote};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default)]
pub struct WriteXmlOptions {
    pub nucleic: bool,
    pub interproscan_version: String,
    pub interpro_version: String,
}

#[derive(Debug, Clone, Default)]
pub struct WriteXmlStats {
    pub files: usize,
    pub sequences: usize,
    pub matches: usize,
}

#[derive(Debug, Clone)]
struct SeqRow {
    id: String,
    description: String,
    sequence: String,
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
            "SELECT S.md5, P.id, S.sequence, P.description \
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
            let mut parts = line.splitn(4, '\t');
            let md5 = parts
                .next()
                .ok_or_else(|| format!("malformed sqlite3 row (missing md5): {}", line))?;
            let id = parts
                .next()
                .ok_or_else(|| format!("malformed sqlite3 row (missing id): {}", line))?;
            let sequence = parts
                .next()
                .ok_or_else(|| format!("malformed sqlite3 row (missing sequence): {}", line))?;
            let description = parts.next().unwrap_or("");
            map.entry(md5.to_string()).or_default().push(SeqRow {
                id: id.to_string(),
                description: description.to_string(),
                sequence: sequence.to_string(),
            });
        }
    }
    Ok(map)
}

struct NucleicXmlData {
    ordered_nt: Vec<(String, Vec<String>)>,
    nt_seqs: HashMap<String, Vec<SeqRow>>,
    orf_map: HashMap<String, HashMap<String, Vec<SeqRow>>>,
}

fn query_nucleic_data(db_path: &Path, protein_md5s: &[&str]) -> Result<NucleicXmlData, String> {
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

    let mut nt_seqs: HashMap<String, Vec<SeqRow>> = HashMap::new();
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
            "SELECT S.md5, N.id, S.sequence, N.description \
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
            let mut parts = line.splitn(4, '\t');
            let md5 = parts
                .next()
                .ok_or_else(|| format!("malformed nucleotide row: {}", line))?;
            let id = parts
                .next()
                .ok_or_else(|| format!("malformed nucleotide row: {}", line))?;
            let sequence = parts
                .next()
                .ok_or_else(|| format!("malformed nucleotide row: {}", line))?;
            let description = parts.next().unwrap_or("");
            nt_seqs.entry(md5.to_string()).or_default().push(SeqRow {
                id: id.to_string(),
                description: description.to_string(),
                sequence: sequence.to_string(),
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
            "SELECT P.md5, N.md5, P.id, S.sequence, P.description \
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
            let mut parts = line.splitn(5, '\t');
            let p_md5 = parts
                .next()
                .ok_or_else(|| format!("malformed ORF row: {}", line))?;
            let nt_md5 = parts
                .next()
                .ok_or_else(|| format!("malformed ORF row: {}", line))?;
            let id = parts
                .next()
                .ok_or_else(|| format!("malformed ORF row: {}", line))?;
            let sequence = parts
                .next()
                .ok_or_else(|| format!("malformed ORF row: {}", line))?;
            let description = parts.next().unwrap_or("");
            orf_map
                .entry(nt_md5.to_string())
                .or_default()
                .entry(p_md5.to_string())
                .or_default()
                .push(SeqRow {
                    id: id.to_string(),
                    description: description.to_string(),
                    sequence: sequence.to_string(),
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

    Ok(NucleicXmlData {
        ordered_nt,
        nt_seqs,
        orf_map,
    })
}

/// Streams XML matching Jackson 2.x `XmlFactory` + Woodstox +
/// `DefaultXmlPrettyPrinter` (2-space indent, single-quoted XML declaration,
/// `<tag/>` for empty elements, LF line endings).
struct XmlWriter<'a, W: Write> {
    out: &'a mut W,
    depth: usize,
}

impl<'a, W: Write> XmlWriter<'a, W> {
    fn new(out: &'a mut W) -> Self {
        Self { out, depth: 0 }
    }

    fn write_declaration(&mut self) -> Result<(), String> {
        self.out
            .write_all(b"<?xml version='1.0' encoding='UTF-8'?>\n")
            .map_err(|e| e.to_string())
    }

    fn write_indent(&mut self) -> Result<(), String> {
        for _ in 0..self.depth {
            self.out.write_all(b"  ").map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn write_escaped_attr(&mut self, s: &str) -> Result<(), String> {
        let bytes = s.as_bytes();
        let mut start = 0;
        for (i, &b) in bytes.iter().enumerate() {
            let esc: Option<&[u8]> = match b {
                b'&' => Some(b"&amp;"),
                b'<' => Some(b"&lt;"),
                b'"' => Some(b"&quot;"),
                _ => None,
            };
            if let Some(repl) = esc {
                if i > start {
                    self.out
                        .write_all(&bytes[start..i])
                        .map_err(|e| e.to_string())?;
                }
                self.out.write_all(repl).map_err(|e| e.to_string())?;
                start = i + 1;
            }
        }
        if start < bytes.len() {
            self.out
                .write_all(&bytes[start..])
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn write_escaped_text(&mut self, s: &str) -> Result<(), String> {
        let bytes = s.as_bytes();
        let mut start = 0;
        for (i, &b) in bytes.iter().enumerate() {
            let esc: Option<&[u8]> = match b {
                b'&' => Some(b"&amp;"),
                b'<' => Some(b"&lt;"),
                b'>' => Some(b"&gt;"),
                _ => None,
            };
            if let Some(repl) = esc {
                if i > start {
                    self.out
                        .write_all(&bytes[start..i])
                        .map_err(|e| e.to_string())?;
                }
                self.out.write_all(repl).map_err(|e| e.to_string())?;
                start = i + 1;
            }
        }
        if start < bytes.len() {
            self.out
                .write_all(&bytes[start..])
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn write_attrs(&mut self, attrs: &[(&str, &str)]) -> Result<(), String> {
        for &(k, v) in attrs {
            self.out.write_all(b" ").map_err(|e| e.to_string())?;
            self.out
                .write_all(k.as_bytes())
                .map_err(|e| e.to_string())?;
            self.out.write_all(b"=\"").map_err(|e| e.to_string())?;
            self.write_escaped_attr(v)?;
            self.out.write_all(b"\"").map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn start_element(&mut self, name: &str, attrs: &[(&str, &str)]) -> Result<(), String> {
        self.write_indent()?;
        self.out.write_all(b"<").map_err(|e| e.to_string())?;
        self.out
            .write_all(name.as_bytes())
            .map_err(|e| e.to_string())?;
        self.write_attrs(attrs)?;
        self.out.write_all(b">\n").map_err(|e| e.to_string())?;
        self.depth += 1;
        Ok(())
    }

    fn end_element(&mut self, name: &str) -> Result<(), String> {
        self.depth -= 1;
        self.write_indent()?;
        self.out.write_all(b"</").map_err(|e| e.to_string())?;
        self.out
            .write_all(name.as_bytes())
            .map_err(|e| e.to_string())?;
        self.out.write_all(b">\n").map_err(|e| e.to_string())
    }

    fn empty_element(&mut self, name: &str, attrs: &[(&str, &str)]) -> Result<(), String> {
        self.write_indent()?;
        self.out.write_all(b"<").map_err(|e| e.to_string())?;
        self.out
            .write_all(name.as_bytes())
            .map_err(|e| e.to_string())?;
        self.write_attrs(attrs)?;
        self.out.write_all(b"/>\n").map_err(|e| e.to_string())
    }

    fn text_element(
        &mut self,
        name: &str,
        attrs: &[(&str, &str)],
        text: &str,
    ) -> Result<(), String> {
        if text.is_empty() {
            return self.empty_element(name, attrs);
        }
        self.write_indent()?;
        self.out.write_all(b"<").map_err(|e| e.to_string())?;
        self.out
            .write_all(name.as_bytes())
            .map_err(|e| e.to_string())?;
        self.write_attrs(attrs)?;
        self.out.write_all(b">").map_err(|e| e.to_string())?;
        self.write_escaped_text(text)?;
        self.out.write_all(b"</").map_err(|e| e.to_string())?;
        self.out
            .write_all(name.as_bytes())
            .map_err(|e| e.to_string())?;
        self.out.write_all(b">\n").map_err(|e| e.to_string())
    }
}

fn map_hmm_bounds(val: Option<&JsonValue>) -> Option<&'static str> {
    match val.and_then(JsonValue::as_str) {
        Some("[]") => Some("COMPLETE"),
        Some("[.") => Some("N_TERMINAL_COMPLETE"),
        Some(".]") => Some("C_TERMINAL_COMPLETE"),
        Some("..") => Some("INCOMPLETE"),
        _ => None,
    }
}

fn value_to_xml_string(val: Option<&JsonValue>) -> Option<String> {
    match val {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::String(s)) => Some(s.clone()),
        Some(JsonValue::Number(n)) => Some(n.clone()),
        Some(JsonValue::Bool(true)) => Some("true".to_string()),
        Some(JsonValue::Bool(false)) => Some("false".to_string()),
        Some(other) => {
            let mut s = String::new();
            crate::json::write_json(&mut s, other);
            Some(s)
        }
    }
}

fn value_to_xml_double(val: Option<&JsonValue>) -> Option<String> {
    match val {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::Number(n)) => {
            if n.contains('.') || n.contains('e') || n.contains('E') {
                Some(n.clone())
            } else {
                Some(format!("{}.0", n))
            }
        }
        Some(JsonValue::String(s)) => Some(s.clone()),
        Some(JsonValue::Bool(true)) => Some("true".to_string()),
        Some(JsonValue::Bool(false)) => Some("false".to_string()),
        Some(other) => {
            let mut s = String::new();
            crate::json::write_json(&mut s, other);
            Some(s)
        }
    }
}

fn value_to_xml_long(val: Option<&JsonValue>) -> Option<String> {
    match val {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::Number(n)) => {
            if let Some((int_part, _)) = n.split_once('.') {
                if !n.contains('e') && !n.contains('E') {
                    return Some(int_part.to_string());
                }
            }
            if let Ok(v) = n.parse::<f64>() {
                Some((v as i64).to_string())
            } else {
                Some(n.clone())
            }
        }
        Some(JsonValue::String(s)) => Some(s.clone()),
        Some(JsonValue::Bool(true)) => Some("true".to_string()),
        Some(JsonValue::Bool(false)) => Some("false".to_string()),
        Some(other) => {
            let mut s = String::new();
            crate::json::write_json(&mut s, other);
            Some(s)
        }
    }
}

fn push_opt_attr(attrs: &mut Vec<(&'static str, String)>, key: &'static str, val: Option<String>) {
    if let Some(v) = val {
        attrs.push((key, v));
    }
}

fn push_str_attr(attrs: &mut Vec<(&'static str, String)>, key: &'static str, val: &str) {
    attrs.push((key, val.to_string()));
}

fn attrs_as_refs<'a>(attrs: &'a [(&'static str, String)]) -> Vec<(&'a str, &'a str)> {
    attrs.iter().map(|(k, v)| (*k, v.as_str())).collect()
}

fn write_xrefs<W: Write>(xw: &mut XmlWriter<'_, W>, seq_data: &[SeqRow]) -> Result<(), String> {
    for row in seq_data {
        let name = if row.description.is_empty() {
            row.id.clone()
        } else {
            format!("{} {}", row.id, row.description)
        };
        let name_trimmed = name.trim();
        xw.empty_element("xref", &[("id", row.id.as_str()), ("name", name_trimmed)])?;
    }
    Ok(())
}

fn write_go_xref<W: Write>(xw: &mut XmlWriter<'_, W>, go: &JsonValue) -> Result<(), String> {
    let category = value_to_xml_string(go.get("category")).unwrap_or_default();
    let db = value_to_xml_string(go.get("databaseName")).unwrap_or_default();
    let id = value_to_xml_string(go.get("id")).unwrap_or_default();
    let name = value_to_xml_string(go.get("name")).unwrap_or_default();
    xw.empty_element(
        "go-xref",
        &[
            ("category", category.as_str()),
            ("db", db.as_str()),
            ("id", id.as_str()),
            ("name", name.as_str()),
        ],
    )
}

fn write_pathway_xref<W: Write>(xw: &mut XmlWriter<'_, W>, pw: &JsonValue) -> Result<(), String> {
    let db = value_to_xml_string(pw.get("databaseName")).unwrap_or_default();
    let id = value_to_xml_string(pw.get("id")).unwrap_or_default();
    let name = value_to_xml_string(pw.get("name")).unwrap_or_default();
    xw.empty_element(
        "pathway-xref",
        &[("db", db.as_str()), ("id", id.as_str()), ("name", name.as_str())],
    )
}

fn write_entry_node<W: Write>(xw: &mut XmlWriter<'_, W>, entry: &JsonValue) -> Result<(), String> {
    let ac = value_to_xml_string(entry.get("accession")).unwrap_or_default();
    let desc = value_to_xml_string(entry.get("description")).unwrap_or_default();
    let name = value_to_xml_string(entry.get("name")).unwrap_or_default();
    let entry_type = value_to_xml_string(entry.get("type")).unwrap_or_default();
    let attrs = [
        ("ac", ac.as_str()),
        ("desc", desc.as_str()),
        ("name", name.as_str()),
        ("type", entry_type.as_str()),
    ];

    let go_xrefs = entry
        .get("goXRefs")
        .and_then(JsonValue::as_array)
        .filter(|a| !a.is_empty());
    let pw_xrefs = entry
        .get("pathwayXRefs")
        .and_then(JsonValue::as_array)
        .filter(|a| !a.is_empty());

    if go_xrefs.is_none() && pw_xrefs.is_none() {
        return xw.empty_element("entry", &attrs);
    }

    xw.start_element("entry", &attrs)?;
    if let Some(gos) = go_xrefs {
        for go in gos {
            write_go_xref(xw, go)?;
        }
    }
    if let Some(pws) = pw_xrefs {
        for pw in pws {
            write_pathway_xref(xw, pw)?;
        }
    }
    xw.end_element("entry")
}

fn write_site_nodes<W: Write>(xw: &mut XmlWriter<'_, W>, sites: &[JsonValue]) -> Result<(), String> {
    xw.start_element("sites", &[])?;
    for site in sites {
        let desc = value_to_xml_string(site.get("description")).unwrap_or_default();
        let num_locs = value_to_xml_long(site.get("numLocations")).unwrap_or_default();
        xw.start_element(
            "site",
            &[
                ("description", desc.as_str()),
                ("numLocations", num_locs.as_str()),
            ],
        )?;
        let site_locs = site
            .get("siteLocations")
            .and_then(JsonValue::as_array)
            .unwrap_or(&[]);
        if site_locs.is_empty() {
            xw.empty_element("site-locations", &[])?;
        } else {
            xw.start_element("site-locations", &[])?;
            for sl in site_locs {
                let residue = value_to_xml_string(sl.get("residue")).unwrap_or_default();
                let start = value_to_xml_long(sl.get("start")).unwrap_or_default();
                let end = value_to_xml_long(sl.get("end")).unwrap_or_default();
                xw.empty_element(
                    "site-location",
                    &[
                        ("residue", residue.as_str()),
                        ("start", start.as_str()),
                        ("end", end.as_str()),
                    ],
                )?;
            }
            xw.end_element("site-locations")?;
        }
        xw.end_element("site")?;
    }
    xw.end_element("sites")
}

fn write_location_nodes<W: Write>(
    xw: &mut XmlWriter<'_, W>,
    appl: &str,
    match_obj: &JsonValue,
) -> Result<(), String> {
    let locs = match_obj
        .get("locations")
        .and_then(JsonValue::as_array)
        .unwrap_or(&[]);
    if locs.is_empty() {
        return xw.empty_element("locations", &[]);
    }

    xw.start_element("locations", &[])?;
    for loc in locs {
        let mut attrs: Vec<(&'static str, String)> = Vec::new();
        match appl {
            "antifam" | "cath-funfam" | "funfam" | "cath-gene3d" | "gene3d" | "ncbifam"
            | "pfam" | "pirsf" | "pirsr" | "sfld" => {
                push_opt_attr(&mut attrs, "start", value_to_xml_long(loc.get("start")));
                push_opt_attr(&mut attrs, "end", value_to_xml_long(loc.get("end")));
                push_opt_attr(
                    &mut attrs,
                    "representative",
                    value_to_xml_string(loc.get("representative")),
                );
                push_opt_attr(
                    &mut attrs,
                    "hmm-start",
                    value_to_xml_long(loc.get("hmmStart")),
                );
                push_opt_attr(&mut attrs, "hmm-end", value_to_xml_long(loc.get("hmmEnd")));
                push_opt_attr(
                    &mut attrs,
                    "hmm-length",
                    value_to_xml_long(loc.get("hmmLength")),
                );
                if let Some(hb) = map_hmm_bounds(loc.get("hmmBounds")) {
                    push_str_attr(&mut attrs, "hmm-bounds", hb);
                }
                push_opt_attr(&mut attrs, "evalue", value_to_xml_double(loc.get("evalue")));
                push_opt_attr(&mut attrs, "score", value_to_xml_double(loc.get("score")));
                push_opt_attr(
                    &mut attrs,
                    "env-start",
                    value_to_xml_long(loc.get("envelopeStart")),
                );
                push_opt_attr(
                    &mut attrs,
                    "env-end",
                    value_to_xml_long(loc.get("envelopeEnd")),
                );
            }
            "cdd" => {
                push_opt_attr(&mut attrs, "start", value_to_xml_long(loc.get("start")));
                push_opt_attr(&mut attrs, "end", value_to_xml_long(loc.get("end")));
                push_opt_attr(
                    &mut attrs,
                    "representative",
                    value_to_xml_string(loc.get("representative")),
                );
                push_opt_attr(&mut attrs, "evalue", value_to_xml_double(loc.get("evalue")));
                push_opt_attr(&mut attrs, "score", value_to_xml_double(loc.get("score")));
            }
            "coils" | "tmhmm" | "deeptmhmm" | "deeptmhmm2" | "tmbed" => {
                push_opt_attr(&mut attrs, "start", value_to_xml_long(loc.get("start")));
                push_opt_attr(&mut attrs, "end", value_to_xml_long(loc.get("end")));
                push_opt_attr(
                    &mut attrs,
                    "representative",
                    value_to_xml_string(loc.get("representative")),
                );
            }
            "hamap" | "interpro-n" | "phobius" | "prosite profiles" | "signalp" => {
                push_opt_attr(&mut attrs, "start", value_to_xml_long(loc.get("start")));
                push_opt_attr(&mut attrs, "end", value_to_xml_long(loc.get("end")));
                push_opt_attr(
                    &mut attrs,
                    "representative",
                    value_to_xml_string(loc.get("representative")),
                );
                push_opt_attr(&mut attrs, "score", value_to_xml_double(loc.get("score")));
            }
            "mobidb lite" | "mobidb-lite" | "mobidb_lite" => {
                push_opt_attr(&mut attrs, "start", value_to_xml_long(loc.get("start")));
                push_opt_attr(&mut attrs, "end", value_to_xml_long(loc.get("end")));
                push_opt_attr(
                    &mut attrs,
                    "representative",
                    value_to_xml_string(loc.get("representative")),
                );
                push_opt_attr(
                    &mut attrs,
                    "sequence-feature",
                    value_to_xml_string(loc.get("sequenceFeature")),
                );
            }
            "panther" => {
                push_opt_attr(&mut attrs, "start", value_to_xml_long(loc.get("start")));
                push_opt_attr(&mut attrs, "end", value_to_xml_long(loc.get("end")));
                push_opt_attr(
                    &mut attrs,
                    "representative",
                    value_to_xml_string(loc.get("representative")),
                );
                push_opt_attr(
                    &mut attrs,
                    "hmm-start",
                    value_to_xml_long(loc.get("hmmStart")),
                );
                push_opt_attr(&mut attrs, "hmm-end", value_to_xml_long(loc.get("hmmEnd")));
                push_opt_attr(
                    &mut attrs,
                    "hmm-length",
                    value_to_xml_long(loc.get("hmmLength")),
                );
                if let Some(hb) = map_hmm_bounds(loc.get("hmmBounds")) {
                    push_str_attr(&mut attrs, "hmm-bounds", hb);
                }
                push_opt_attr(
                    &mut attrs,
                    "env-start",
                    value_to_xml_long(loc.get("envelopeStart")),
                );
                push_opt_attr(
                    &mut attrs,
                    "env-end",
                    value_to_xml_long(loc.get("envelopeEnd")),
                );
                push_opt_attr(&mut attrs, "evalue", value_to_xml_double(loc.get("evalue")));
                push_opt_attr(&mut attrs, "score", value_to_xml_double(loc.get("score")));
            }
            "prints" => {
                push_opt_attr(&mut attrs, "start", value_to_xml_long(loc.get("start")));
                push_opt_attr(&mut attrs, "end", value_to_xml_long(loc.get("end")));
                push_opt_attr(
                    &mut attrs,
                    "representative",
                    value_to_xml_string(loc.get("representative")),
                );
                push_opt_attr(
                    &mut attrs,
                    "motifNumber",
                    value_to_xml_long(loc.get("motifNumber")),
                );
                push_opt_attr(&mut attrs, "pvalue", value_to_xml_double(loc.get("pvalue")));
                push_opt_attr(&mut attrs, "score", value_to_xml_double(loc.get("score")));
            }
            "prosite patterns" => {
                push_opt_attr(&mut attrs, "start", value_to_xml_long(loc.get("start")));
                push_opt_attr(&mut attrs, "end", value_to_xml_long(loc.get("end")));
                push_opt_attr(
                    &mut attrs,
                    "representative",
                    value_to_xml_string(loc.get("representative")),
                );
                push_opt_attr(&mut attrs, "level", value_to_xml_string(loc.get("level")));
            }
            "smart" => {
                push_opt_attr(&mut attrs, "start", value_to_xml_long(loc.get("start")));
                push_opt_attr(&mut attrs, "end", value_to_xml_long(loc.get("end")));
                push_opt_attr(
                    &mut attrs,
                    "representative",
                    value_to_xml_string(loc.get("representative")),
                );
                push_opt_attr(&mut attrs, "evalue", value_to_xml_double(loc.get("evalue")));
                push_opt_attr(&mut attrs, "score", value_to_xml_double(loc.get("score")));
                push_opt_attr(
                    &mut attrs,
                    "hmm-start",
                    value_to_xml_long(loc.get("hmmStart")),
                );
                push_opt_attr(&mut attrs, "hmm-end", value_to_xml_long(loc.get("hmmEnd")));
                push_opt_attr(
                    &mut attrs,
                    "hmm-length",
                    value_to_xml_long(loc.get("hmmLength")),
                );
                if let Some(hb) = map_hmm_bounds(loc.get("hmmBounds")) {
                    push_str_attr(&mut attrs, "hmm-bounds", hb);
                }
            }
            "superfamily" => {
                push_opt_attr(&mut attrs, "start", value_to_xml_long(loc.get("start")));
                push_opt_attr(&mut attrs, "end", value_to_xml_long(loc.get("end")));
                push_opt_attr(
                    &mut attrs,
                    "representative",
                    value_to_xml_string(loc.get("representative")),
                );
                push_opt_attr(&mut attrs, "evalue", value_to_xml_double(loc.get("evalue")));
                push_opt_attr(
                    &mut attrs,
                    "hmm-length",
                    value_to_xml_long(loc.get("hmmLength")),
                );
            }
            other => {
                return Err(format!("Unknown database for location: '{}'", other));
            }
        }

        let frags = loc
            .get("fragments")
            .and_then(JsonValue::as_array)
            .filter(|a| !a.is_empty());
        let has_align = matches!(appl, "hamap" | "prosite patterns" | "prosite profiles");
        let sites = loc
            .get("sites")
            .and_then(JsonValue::as_array)
            .filter(|a| !a.is_empty());

        let attr_refs = attrs_as_refs(&attrs);
        if frags.is_none() && !has_align && sites.is_none() {
            xw.empty_element("location", &attr_refs)?;
            continue;
        }

        xw.start_element("location", &attr_refs)?;
        if let Some(frag_list) = frags {
            xw.start_element("location-fragments", &[])?;
            for frag in frag_list {
                let start = value_to_xml_long(frag.get("start")).unwrap_or_default();
                let end = value_to_xml_long(frag.get("end")).unwrap_or_default();
                let dc = value_to_xml_string(frag.get("dcStatus")).unwrap_or_default();
                xw.empty_element(
                    "fragment",
                    &[
                        ("start", start.as_str()),
                        ("end", end.as_str()),
                        ("dc-status", dc.as_str()),
                    ],
                )?;
            }
            xw.end_element("location-fragments")?;
        }
        if has_align {
            let align = value_to_xml_string(loc.get("targetAlignment")).unwrap_or_default();
            let cigar = value_to_xml_string(loc.get("cigarAlignment")).unwrap_or_default();
            xw.text_element("alignment", &[], &align)?;
            xw.text_element("cigar-alignment", &[], &cigar)?;
        }
        if let Some(site_list) = sites {
            write_site_nodes(xw, site_list)?;
        }
        xw.end_element("location")?;
    }
    xw.end_element("locations")
}

fn write_match_node<W: Write>(
    xw: &mut XmlWriter<'_, W>,
    protein_md5: &str,
    match_obj: &JsonValue,
) -> Result<(), String> {
    let source = match_obj.get("source").and_then(JsonValue::as_str);
    let sig = match_obj.get("signature");
    let lib_rel = sig.and_then(|s| s.get("signatureLibraryRelease"));
    let library = lib_rel
        .and_then(|r| r.get("library"))
        .and_then(JsonValue::as_str)
        .unwrap_or("");
    let lib_version = lib_rel
        .and_then(|r| r.get("version"))
        .and_then(JsonValue::as_str)
        .unwrap_or("");

    let appl = if source == Some("InterPro-N") {
        "interpro-n".to_string()
    } else {
        library.to_ascii_lowercase()
    };

    let mut match_attrs: Vec<(&'static str, String)> = Vec::new();
    match appl.as_str() {
        "antifam" | "cath-gene3d" | "cath-funfam" | "hamap" | "ncbifam" | "pfam" | "phobius"
        | "pirsf" | "pirsr" | "prosite patterns" | "prosite profiles" | "sfld" | "smart" => {
            push_opt_attr(&mut match_attrs, "evalue", value_to_xml_string(match_obj.get("evalue")));
            push_opt_attr(&mut match_attrs, "score", value_to_xml_string(match_obj.get("score")));
            push_opt_attr(&mut match_attrs, "source", value_to_xml_string(match_obj.get("source")));
        }
        "cdd" | "coils" | "interpro-n" | "mobidb-lite" | "signalp" | "superfamily"
        | "deeptmhmm" | "deeptmhmm2" | "tmbed" => {
            push_opt_attr(&mut match_attrs, "source", value_to_xml_string(match_obj.get("source")));
        }
        "panther" => {
            let tg = match_obj.get("treegrafter");
            push_opt_attr(
                &mut match_attrs,
                "ac",
                value_to_xml_string(tg.and_then(|t| t.get("subfamilyAccession"))),
            );
            push_opt_attr(&mut match_attrs, "evalue", value_to_xml_string(match_obj.get("evalue")));
            push_opt_attr(
                &mut match_attrs,
                "protein-class",
                value_to_xml_string(tg.and_then(|t| t.get("proteinClass"))),
            );
            push_opt_attr(
                &mut match_attrs,
                "graft-point",
                value_to_xml_string(tg.and_then(|t| t.get("graftPoint"))),
            );
            push_opt_attr(
                &mut match_attrs,
                "ancestral-node",
                value_to_xml_string(tg.and_then(|t| t.get("ancestralNodeID"))),
            );
            push_opt_attr(
                &mut match_attrs,
                "name",
                value_to_xml_string(sig.and_then(|s| s.get("name"))),
            );
            push_opt_attr(&mut match_attrs, "score", value_to_xml_string(match_obj.get("score")));
            push_opt_attr(&mut match_attrs, "source", value_to_xml_string(match_obj.get("source")));
        }
        "prints" => {
            push_opt_attr(&mut match_attrs, "evalue", value_to_xml_string(match_obj.get("evalue")));
            push_opt_attr(
                &mut match_attrs,
                "graphscan",
                value_to_xml_string(match_obj.get("graphscan")),
            );
            push_opt_attr(&mut match_attrs, "source", value_to_xml_string(match_obj.get("source")));
        }
        other => {
            return Err(format!(
                "Unknown application '{}' for query protein with MD5 {}",
                other, protein_md5
            ));
        }
    }

    let match_attr_refs = attrs_as_refs(&match_attrs);
    xw.start_element("match", &match_attr_refs)?;

    let mut sig_attrs: Vec<(&'static str, String)> = Vec::new();
    push_opt_attr(
        &mut sig_attrs,
        "ac",
        value_to_xml_string(sig.and_then(|s| s.get("accession"))),
    );
    push_opt_attr(
        &mut sig_attrs,
        "name",
        value_to_xml_string(sig.and_then(|s| s.get("name"))),
    );
    push_opt_attr(
        &mut sig_attrs,
        "desc",
        value_to_xml_string(sig.and_then(|s| s.get("desc"))),
    );
    push_opt_attr(
        &mut sig_attrs,
        "type",
        value_to_xml_string(sig.and_then(|s| s.get("type"))),
    );
    let sig_attr_refs = attrs_as_refs(&sig_attrs);
    xw.start_element("signature", &sig_attr_refs)?;

    xw.empty_element(
        "signature-library-release",
        &[("library", library), ("version", lib_version)],
    )?;

    if let Some(entry) = sig.and_then(|s| s.get("entry")) {
        if !matches!(entry, JsonValue::Null) {
            write_entry_node(xw, entry)?;
        }
    }
    xw.end_element("signature")?;

    if source != Some("InterPro-N") && appl == "panther" {
        let tg = match_obj.get("treegrafter");
        let model_ac = tg
            .and_then(|t| t.get("subfamilyAccession"))
            .and_then(|v| match v {
                JsonValue::Null => None,
                JsonValue::String(s) if s.is_empty() => None,
                _ => value_to_xml_string(Some(v)),
            })
            .or_else(|| value_to_xml_string(match_obj.get("modelAccession")))
            .unwrap_or_default();
        xw.text_element("model-ac", &[], &model_ac)?;
        if let Some(gos) = tg.and_then(|t| t.get("goXRefs")).and_then(JsonValue::as_array) {
            for go in gos {
                write_go_xref(xw, go)?;
            }
        }
    } else {
        let model_ac = value_to_xml_string(match_obj.get("modelAccession")).unwrap_or_default();
        xw.text_element("model-ac", &[], &model_ac)?;
    }

    write_location_nodes(xw, &appl, match_obj)?;
    xw.end_element("match")
}

fn write_protein_node<W: Write>(
    xw: &mut XmlWriter<'_, W>,
    protein_md5: &str,
    protein_matches: &JsonValue,
    seq_data: &[SeqRow],
    stats: &mut WriteXmlStats,
) -> Result<(), String> {
    if seq_data.is_empty() {
        return Err(format!("protein MD5 '{}' not found in seq.db", protein_md5));
    }
    xw.start_element("protein", &[])?;
    xw.text_element(
        "sequence",
        &[("md5", protein_md5)],
        &seq_data[0].sequence,
    )?;
    write_xrefs(xw, seq_data)?;

    let matches_obj = protein_matches.as_object().unwrap_or(&[]);
    if matches_obj.is_empty() {
        xw.empty_element("matches", &[])?;
    } else {
        xw.start_element("matches", &[])?;
        for (_model_acc, match_val) in matches_obj {
            write_match_node(xw, protein_md5, match_val)?;
            stats.matches += 1;
        }
        xw.end_element("matches")?;
    }
    xw.end_element("protein")
}

fn write_nucleotide_node<W: Write>(
    xw: &mut XmlWriter<'_, W>,
    nt_md5: &str,
    protein_md5s: &[String],
    proteins_map: &HashMap<&str, &JsonValue>,
    nt_seq_data: &[SeqRow],
    prot_to_orfs: &HashMap<String, Vec<SeqRow>>,
    stats: &mut WriteXmlStats,
) -> Result<(), String> {
    if nt_seq_data.is_empty() {
        return Err(format!("nucleotide MD5 '{}' not found in seq.db", nt_md5));
    }
    xw.start_element("nucleotide-sequence", &[])?;
    xw.text_element("sequence", &[("md5", nt_md5)], &nt_seq_data[0].sequence)?;
    write_xrefs(xw, nt_seq_data)?;

    for p_md5 in protein_md5s {
        let Some(orf_rows) = prot_to_orfs.get(p_md5) else {
            continue;
        };
        let p_matches = proteins_map
            .get(p_md5.as_str())
            .ok_or_else(|| format!("missing protein matches for '{}'", p_md5))?;
        for row in orf_rows {
            let (start, end, strand_sym) = parse_esl_coords(&row.description)?;
            let strand = if strand_sym == "+" {
                "SENSE"
            } else {
                "ANTISENSE"
            };
            let start_s = start.to_string();
            let end_s = end.to_string();
            xw.start_element(
                "orf",
                &[
                    ("start", start_s.as_str()),
                    ("end", end_s.as_str()),
                    ("strand", strand),
                ],
            )?;
            write_protein_node(xw, p_md5, p_matches, orf_rows, stats)?;
            xw.end_element("orf")?;
        }
    }
    xw.end_element("nucleotide-sequence")
}

pub fn run_write_xml(
    input_paths: &[PathBuf],
    seq_db_path: &Path,
    output_path: &Path,
    opts: &WriteXmlOptions,
) -> Result<WriteXmlStats, String> {
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create output dir {:?}: {}", parent, e))?;
        }
    }

    let out_file = File::create(output_path)
        .map_err(|e| format!("failed to create {:?}: {}", output_path, e))?;
    let mut writer = BufWriter::with_capacity(256 * 1024, out_file);
    let mut xw = XmlWriter::new(&mut writer);

    xw.write_declaration()?;

    let mut root_attrs: Vec<(&'static str, String)> = Vec::new();
    push_str_attr(
        &mut root_attrs,
        "interproscan-version",
        &opts.interproscan_version,
    );
    if !opts.interpro_version.is_empty() {
        push_str_attr(&mut root_attrs, "interpro-version", &opts.interpro_version);
    }
    let root_attr_refs = attrs_as_refs(&root_attrs);

    let mut stats = WriteXmlStats::default();
    let mut seen_nucleic: HashSet<String> = HashSet::new();
    let mut opened_root = false;

    for input_path in input_paths {
        stats.files += 1;
        let mut raw = Vec::new();
        File::open(input_path)
            .and_then(|mut f| f.read_to_end(&mut raw))
            .map_err(|e| format!("failed to read {:?}: {}", input_path, e))?;
        let parsed = parse_json(&raw)
            .map_err(|e| format!("failed to parse JSON {:?}: {}", input_path, e))?;
        let proteins = parsed
            .as_object()
            .ok_or_else(|| format!("expected top-level JSON object in {:?}", input_path))?;
        if proteins.is_empty() {
            continue;
        }

        let md5s: Vec<&str> = proteins.iter().map(|(k, _)| k.as_str()).collect();
        if opts.nucleic {
            let mut proteins_map: HashMap<&str, &JsonValue> = HashMap::with_capacity(proteins.len());
            for (k, v) in proteins {
                proteins_map.insert(k.as_str(), v);
            }
            let nt_data = query_nucleic_data(seq_db_path, &md5s)?;
            for (nt_md5, prot_md5s) in &nt_data.ordered_nt {
                if seen_nucleic.insert(nt_md5.clone()) {
                    if !opened_root {
                        xw.start_element("results", &root_attr_refs)?;
                        opened_root = true;
                    }
                    let nt_seq_data = nt_data
                        .nt_seqs
                        .get(nt_md5)
                        .map(Vec::as_slice)
                        .unwrap_or(&[]);
                    let orf_rows = nt_data.orf_map.get(nt_md5).ok_or_else(|| {
                        format!("missing ORF map for nucleotide MD5 '{}'", nt_md5)
                    })?;
                    write_nucleotide_node(
                        &mut xw,
                        nt_md5,
                        prot_md5s,
                        &proteins_map,
                        nt_seq_data,
                        orf_rows,
                        &mut stats,
                    )?;
                    stats.sequences += 1;
                }
            }
        } else {
            let md5_to_seq = query_protein_seqs(seq_db_path, &md5s)?;
            for (protein_md5, protein_matches) in proteins {
                if !opened_root {
                    xw.start_element("results", &root_attr_refs)?;
                    opened_root = true;
                }
                let seq_data = md5_to_seq
                    .get(protein_md5.as_str())
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                write_protein_node(&mut xw, protein_md5, protein_matches, seq_data, &mut stats)?;
                stats.sequences += 1;
            }
        }
    }

    if opened_root {
        xw.end_element("results")?;
    } else {
        xw.empty_element("results", &root_attr_refs)?;
    }
    writer.flush().map_err(|e| e.to_string())?;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seqdb::{load_sequences, LoadSequencesOptions};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEST_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(name: &str) -> PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "ips6_write_xml_{}_{}_{}",
            name,
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn xml_escape_attr_and_text() {
        let mut buf = Vec::new();
        {
            let mut xw = XmlWriter::new(&mut buf);
            xw.text_element(
                "xref",
                &[("id", "a&b<c>d\"e'f"), ("name", "x<y & z>")],
                "1<2 & 3>4 \"q\" 's'",
            )
            .unwrap();
        }
        let s = String::from_utf8(buf).unwrap();
        assert_eq!(
            s,
            "<xref id=\"a&amp;b&lt;c>d&quot;e'f\" name=\"x&lt;y &amp; z>\">1&lt;2 &amp; 3&gt;4 \"q\" 's'</xref>\n"
        );
    }

    #[test]
    fn write_xml_protein_multi_hit_go_pathway_and_no_match() {
        let dir = temp_dir("multi_hit");
        let fasta = dir.join("in.faa");
        let db = dir.join("seq.db");
        let matches = dir.join("matches.json");
        let out = dir.join("out.xml");

        fs::write(
            &fasta,
            ">p1 desc with & <special> \"chars\"\nACDEFGHIKLMNPQRSTVWY\n>p2 no match\nMMMMMM\n",
        )
        .unwrap();
        load_sequences(&fasta, &db, &LoadSequencesOptions::default()).unwrap();

        let md5_out = run_sqlite_query(&db, "SELECT id, md5 FROM PROTEIN ORDER BY id;").unwrap();
        let mut id_to_md5 = HashMap::new();
        for line in md5_out.lines() {
            let (id, md5) = line.split_once('\t').unwrap();
            id_to_md5.insert(id.to_string(), md5.to_string());
        }
        let p1_md5 = id_to_md5.get("p1").unwrap();
        let p2_md5 = id_to_md5.get("p2").unwrap();
        let sample = format!(
            r#"{{
  "{p1_md5}": {{
    "PF00001": {{
      "evalue": 1.2E-10,
      "score": 42.5,
      "source": "Pfam",
      "modelAccession": "PF00001",
      "signature": {{
        "accession": "PF00001",
        "name": "7tm_1",
        "desc": "7 transmembrane <receptor> & friends",
        "type": "Family",
        "signatureLibraryRelease": {{"library": "Pfam", "version": "38.2"}},
        "entry": {{
          "accession": "IPR000276",
          "description": "G protein-coupled receptor",
          "name": "GPCR_Rhodpsn",
          "type": "Family",
          "goXRefs": [
            {{"category": "BIOLOGICAL_PROCESS", "databaseName": "GO", "id": "GO:0007186", "name": "GPCR signaling"}}
          ],
          "pathwayXRefs": [
            {{"databaseName": "Reactome", "id": "R-HSA-372790", "name": "Signaling by GPCR"}}
          ]
        }}
      }},
      "locations": [
        {{
          "start": 1,
          "end": 18,
          "representative": true,
          "hmmStart": 2,
          "hmmEnd": 19,
          "hmmLength": 20,
          "hmmBounds": "..",
          "evalue": 1.2E-10,
          "score": 42,
          "envelopeStart": 1,
          "envelopeEnd": 20,
          "fragments": [{{"start": 1, "end": 18, "dcStatus": "CONTINUOUS"}}],
          "sites": [
            {{
              "description": "Ca2+ & \"binding\" site",
              "numLocations": 1,
              "siteLocations": [{{"residue": "D", "start": 5, "end": 5}}]
            }}
          ]
        }}
      ]
    }},
    "PTHR12916": {{
      "evalue": 7.8E-20,
      "score": 99.0,
      "source": "PANTHER",
      "modelAccession": "PTHR12916",
      "treegrafter": {{
        "subfamilyAccession": "PTHR12916:SF12",
        "proteinClass": "PC00100",
        "graftPoint": "PTN001",
        "ancestralNodeID": "AN34",
        "goXRefs": [
          {{"category": "MOLECULAR_FUNCTION", "databaseName": "GO", "id": "GO:0005112", "name": "Notch binding"}}
        ]
      }},
      "signature": {{
        "accession": "PTHR12916",
        "name": null,
        "desc": null,
        "type": "Family",
        "signatureLibraryRelease": {{"library": "PANTHER", "version": "19.0"}}
      }},
      "locations": [
        {{
          "start": 2,
          "end": 15,
          "representative": false,
          "hmmStart": 1,
          "hmmEnd": 14,
          "hmmLength": 14,
          "hmmBounds": "[]",
          "envelopeStart": 2,
          "envelopeEnd": 15,
          "evalue": 7.8E-20,
          "score": 99.0,
          "fragments": []
        }}
      ]
    }},
    "PS00010": {{
      "source": "PROSITE patterns",
      "modelAccession": "PS00010",
      "signature": {{
        "accession": "PS00010",
        "name": "ASX_HYDROXYL",
        "type": "Conserved_site",
        "signatureLibraryRelease": {{"library": "PROSITE patterns", "version": "2026_01"}}
      }},
      "locations": [
        {{
          "start": 3,
          "end": 6,
          "representative": false,
          "level": "STRONG",
          "targetAlignment": "CDEF",
          "cigarAlignment": "",
          "fragments": [{{"start": 3, "end": 6, "dcStatus": "CONTINUOUS"}}]
        }}
      ]
    }}
  }},
  "{p2_md5}": {{}}
}}"#
        );
        fs::write(&matches, sample).unwrap();

        let opts = WriteXmlOptions {
            nucleic: false,
            interproscan_version: "6.0.3.0".to_string(),
            interpro_version: "109.0".to_string(),
        };
        let stats = run_write_xml(&[matches], &db, &out, &opts).unwrap();
        assert_eq!(stats.sequences, 2);
        assert_eq!(stats.matches, 3);

        let xml = fs::read_to_string(&out).unwrap();
        assert!(xml.starts_with("<?xml version='1.0' encoding='UTF-8'?>\n<results interproscan-version=\"6.0.3.0\" interpro-version=\"109.0\">\n"));
        assert!(xml.contains("name=\"p1 desc with &amp; &lt;special> &quot;chars&quot;\""));
        assert!(xml.contains("desc=\"7 transmembrane &lt;receptor> &amp; friends\""));
        assert!(xml.contains("<go-xref category=\"BIOLOGICAL_PROCESS\" db=\"GO\" id=\"GO:0007186\" name=\"GPCR signaling\"/>"));
        assert!(xml.contains("<pathway-xref db=\"Reactome\" id=\"R-HSA-372790\" name=\"Signaling by GPCR\"/>"));
        assert!(xml.contains("hmm-bounds=\"INCOMPLETE\" evalue=\"1.2E-10\" score=\"42.0\" env-start=\"1\" env-end=\"20\""));
        assert!(xml.contains("<site description=\"Ca2+ &amp; &quot;binding&quot; site\" numLocations=\"1\">"));
        assert!(xml.contains("<model-ac>PTHR12916:SF12</model-ac>"));
        assert!(xml.contains("<go-xref category=\"MOLECULAR_FUNCTION\" db=\"GO\" id=\"GO:0005112\" name=\"Notch binding\"/>"));
        assert!(xml.contains("hmm-bounds=\"COMPLETE\""));
        assert!(xml.contains("<alignment>CDEF</alignment>\n"));
        assert!(xml.contains("<cigar-alignment/>\n"));
        assert!(xml.contains("<matches/>\n"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_xml_nucleic_and_empty_input() {
        let dir = temp_dir("nucleic");
        let nt_fasta = dir.join("nt.fna");
        let orf_fasta = dir.join("orfs.faa");
        let db = dir.join("seq.db");
        let matches = dir.join("matches.json");
        let empty = dir.join("empty.json");
        let out = dir.join("out.xml");
        let out_empty = dir.join("empty.xml");

        fs::write(&nt_fasta, ">contig1 test nt\nATGAAATAA\n").unwrap();
        fs::write(
            &orf_fasta,
            ">orf1 source=contig1 coords=1..9 length=3 frame=1 desc=test nt\nMKT\n>orf2 source=contig1 coords=9..1 length=3 frame=5 desc=test nt\nVVV\n",
        )
        .unwrap();

        let nt_opts = LoadSequencesOptions {
            is_nucleic: true,
            ..Default::default()
        };
        load_sequences(&nt_fasta, &db, &nt_opts).unwrap();
        let tr_opts = LoadSequencesOptions {
            is_translated: true,
            ..Default::default()
        };
        load_sequences(&orf_fasta, &db, &tr_opts).unwrap();

        let p1_md5 = "12D5868D3B7DF06B5D5A62943C9A331D"; // MKT
        let p2_md5 = "B2C0A490C1C3C6C6C3A490B2C0A490C1"; // placeholder; lookup real md5 from db
        let md5_out = run_sqlite_query(&db, "SELECT id, md5 FROM PROTEIN ORDER BY id;").unwrap();
        let mut id_to_md5 = HashMap::new();
        for line in md5_out.lines() {
            let (id, md5) = line.split_once('\t').unwrap();
            id_to_md5.insert(id.to_string(), md5.to_string());
        }
        let m1 = id_to_md5.get("orf1").map(String::as_str).unwrap_or(p1_md5);
        let m2 = id_to_md5.get("orf2").map(String::as_str).unwrap_or(p2_md5);

        fs::write(&matches, format!("{{\"{}\": {{}}, \"{}\": {{}}}}", m1, m2)).unwrap();
        fs::write(&empty, "{}").unwrap();

        let opts = WriteXmlOptions {
            nucleic: true,
            interproscan_version: "6.0.3.0".to_string(),
            interpro_version: String::new(),
        };
        let stats = run_write_xml(&[matches], &db, &out, &opts).unwrap();
        assert_eq!(stats.sequences, 1);
        let xml = fs::read_to_string(&out).unwrap();
        assert!(xml.contains("<results interproscan-version=\"6.0.3.0\">\n"));
        assert!(!xml.contains("interpro-version="));
        assert!(xml.contains("<nucleotide-sequence>\n"));
        assert!(xml.contains("<orf start=\"1\" end=\"9\" strand=\"SENSE\">\n"));
        assert!(xml.contains("<orf start=\"9\" end=\"1\" strand=\"ANTISENSE\">\n"));

        let estats = run_write_xml(&[empty], &db, &out_empty, &opts).unwrap();
        assert_eq!(estats.sequences, 0);
        let exml = fs::read_to_string(&out_empty).unwrap();
        assert_eq!(
            exml,
            "<?xml version='1.0' encoding='UTF-8'?>\n<results interproscan-version=\"6.0.3.0\"/>\n"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
