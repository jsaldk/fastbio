use crate::json::{parse_json, write_json_string_to, JsonValue};
use crate::write_gff3::parse_esl_coords;
use crate::write_tsv::{run_sqlite_query, sql_quote};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default)]
pub struct WriteJsonOptions {
    pub nucleic: bool,
    pub interproscan_version: String,
    pub interpro_version: String,
    pub jsonlines: bool,
}

#[derive(Debug, Clone, Default)]
pub struct WriteJsonStats {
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

struct NucleicJsonData {
    ordered_nt: Vec<(String, Vec<String>)>,
    nt_seqs: HashMap<String, Vec<SeqRow>>,
    orf_map: HashMap<String, HashMap<String, Vec<SeqRow>>>,
}

fn query_nucleic_data(db_path: &Path, protein_md5s: &[&str]) -> Result<NucleicJsonData, String> {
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

    Ok(NucleicJsonData {
        ordered_nt,
        nt_seqs,
        orf_map,
    })
}

/// Formats JSON matching Jackson 2.x `DefaultPrettyPrinter` with
/// `indentArraysWith(DefaultIndenter.SYSTEM_LINEFEED_INSTANCE)` (pretty)
/// or compact single-line JSON (jsonlines).
struct JsonEmitter<'a, W: Write> {
    out: &'a mut W,
    pretty: bool,
    depth: usize,
    needs_comma: Vec<bool>,
}

impl<'a, W: Write> JsonEmitter<'a, W> {
    fn new(out: &'a mut W, pretty: bool) -> Self {
        Self {
            out,
            pretty,
            depth: 0,
            needs_comma: Vec::new(),
        }
    }

    fn write_indent(&mut self) -> Result<(), String> {
        if self.pretty {
            self.out.write_all(b"\n").map_err(|e| e.to_string())?;
            for _ in 0..self.depth {
                self.out.write_all(b"  ").map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    fn before_element(&mut self) -> Result<(), String> {
        if let Some(last) = self.needs_comma.last_mut() {
            if *last {
                self.out.write_all(b",").map_err(|e| e.to_string())?;
            }
            *last = true;
        }
        self.write_indent()
    }

    fn start_object(&mut self) -> Result<(), String> {
        self.out.write_all(b"{").map_err(|e| e.to_string())?;
        self.depth += 1;
        self.needs_comma.push(false);
        Ok(())
    }

    fn end_object(&mut self) -> Result<(), String> {
        let had_entries = self.needs_comma.pop().unwrap_or(false);
        self.depth -= 1;
        if had_entries {
            self.write_indent()?;
        } else if self.pretty {
            self.out.write_all(b" ").map_err(|e| e.to_string())?;
        }
        self.out.write_all(b"}").map_err(|e| e.to_string())
    }

    fn start_array(&mut self) -> Result<(), String> {
        self.out.write_all(b"[").map_err(|e| e.to_string())?;
        self.depth += 1;
        self.needs_comma.push(false);
        Ok(())
    }

    fn end_array(&mut self) -> Result<(), String> {
        let had_entries = self.needs_comma.pop().unwrap_or(false);
        self.depth -= 1;
        if had_entries {
            self.write_indent()?;
        } else if self.pretty {
            self.out.write_all(b" ").map_err(|e| e.to_string())?;
        }
        self.out.write_all(b"]").map_err(|e| e.to_string())
    }

    fn field_name(&mut self, name: &str) -> Result<(), String> {
        self.before_element()?;
        write_json_string_to(self.out, name).map_err(|e| e.to_string())?;
        if self.pretty {
            self.out.write_all(b" : ").map_err(|e| e.to_string())
        } else {
            self.out.write_all(b":").map_err(|e| e.to_string())
        }
    }

    fn string_field(&mut self, name: &str, value: &str) -> Result<(), String> {
        self.field_name(name)?;
        write_json_string_to(self.out, value).map_err(|e| e.to_string())
    }

    fn opt_string_field(&mut self, name: &str, value: Option<&str>) -> Result<(), String> {
        self.field_name(name)?;
        match value {
            Some(s) => write_json_string_to(self.out, s).map_err(|e| e.to_string()),
            None => self.out.write_all(b"null").map_err(|e| e.to_string()),
        }
    }

    fn raw_field(&mut self, name: &str, value: &JsonValue) -> Result<(), String> {
        self.field_name(name)?;
        self.write_value(value)
    }

    fn opt_field(&mut self, name: &str, value: Option<&JsonValue>) -> Result<(), String> {
        self.field_name(name)?;
        match value {
            Some(v) => self.write_value(v),
            None => self.out.write_all(b"null").map_err(|e| e.to_string()),
        }
    }

    fn write_value(&mut self, value: &JsonValue) -> Result<(), String> {
        match value {
            JsonValue::Null => self.out.write_all(b"null").map_err(|e| e.to_string()),
            JsonValue::Bool(true) => self.out.write_all(b"true").map_err(|e| e.to_string()),
            JsonValue::Bool(false) => self.out.write_all(b"false").map_err(|e| e.to_string()),
            JsonValue::Number(raw) => self
                .out
                .write_all(raw.as_bytes())
                .map_err(|e| e.to_string()),
            JsonValue::String(s) => write_json_string_to(self.out, s).map_err(|e| e.to_string()),
            JsonValue::Array(items) => {
                self.start_array()?;
                for item in items {
                    self.before_element()?;
                    self.write_value(item)?;
                }
                self.end_array()
            }
            JsonValue::Object(entries) => {
                self.start_object()?;
                for (k, v) in entries {
                    self.field_name(k)?;
                    self.write_value(v)?;
                }
                self.end_object()
            }
        }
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

fn write_fragments<W: Write>(
    em: &mut JsonEmitter<'_, W>,
    loc: &JsonValue,
) -> Result<(), String> {
    em.field_name("location-fragments")?;
    em.start_array()?;
    if let Some(frags) = loc.get("fragments").and_then(JsonValue::as_array) {
        for frag in frags {
            em.before_element()?;
            em.start_object()?;
            em.opt_field("start", frag.get("start"))?;
            em.opt_field("end", frag.get("end"))?;
            em.opt_field("dc-status", frag.get("dcStatus"))?;
            em.end_object()?;
        }
    }
    em.end_array()
}

fn write_sites<W: Write>(em: &mut JsonEmitter<'_, W>, loc: &JsonValue) -> Result<(), String> {
    em.field_name("sites")?;
    em.start_array()?;
    if let Some(sites) = loc.get("sites").and_then(JsonValue::as_array) {
        for site in sites {
            em.before_element()?;
            em.start_object()?;
            em.opt_field("description", site.get("description"))?;
            em.opt_field("numLocations", site.get("numLocations"))?;
            em.field_name("siteLocations")?;
            em.start_array()?;
            if let Some(site_locs) = site.get("siteLocations").and_then(JsonValue::as_array) {
                for sl in site_locs {
                    em.before_element()?;
                    em.start_object()?;
                    em.opt_field("start", sl.get("start"))?;
                    em.opt_field("end", sl.get("end"))?;
                    em.opt_field("residue", sl.get("residue"))?;
                    em.end_object()?;
                }
            }
            em.end_array()?;
            em.end_object()?;
        }
    }
    em.end_array()
}

fn write_loc_base<W: Write>(
    em: &mut JsonEmitter<'_, W>,
    loc: &JsonValue,
) -> Result<(), String> {
    em.opt_field("start", loc.get("start"))?;
    em.opt_field("end", loc.get("end"))?;
    em.opt_field("representative", loc.get("representative"))
}

fn locations_slice(m: &JsonValue) -> &[JsonValue] {
    m.get("locations")
        .and_then(JsonValue::as_array)
        .unwrap_or(&[])
}

fn write_match<W: Write>(
    em: &mut JsonEmitter<'_, W>,
    protein_md5: &str,
    m: &JsonValue,
) -> Result<(), String> {
    let source = m.get("source").and_then(JsonValue::as_str);
    let appl = if source == Some("InterPro-N") {
        "interpro-n".to_string()
    } else {
        m.get("signature")
            .and_then(|s| s.get("signatureLibraryRelease"))
            .and_then(|r| r.get("library"))
            .and_then(JsonValue::as_str)
            .ok_or_else(|| {
                format!(
                    "match for {} missing signature.signatureLibraryRelease.library",
                    protein_md5
                )
            })?
            .to_ascii_lowercase()
    };

    em.before_element()?;
    em.start_object()?;
    match appl.as_str() {
        "antifam" | "cath-gene3d" | "cath-funfam" | "ncbifam" | "pfam" | "pirsf" => {
            em.opt_field("signature", m.get("signature"))?;
            em.opt_field("model-ac", m.get("modelAccession"))?;
            em.opt_field("evalue", m.get("evalue"))?;
            em.opt_field("score", m.get("score"))?;
            em.opt_field("source", m.get("source"))?;
            em.field_name("locations")?;
            em.start_array()?;
            for loc in locations_slice(m) {
                em.before_element()?;
                em.start_object()?;
                write_loc_base(em, loc)?;
                em.opt_field("hmmStart", loc.get("hmmStart"))?;
                em.opt_field("hmmEnd", loc.get("hmmEnd"))?;
                em.opt_field("hmmLength", loc.get("hmmLength"))?;
                em.opt_string_field("hmmBounds", map_hmm_bounds(loc.get("hmmBounds")))?;
                em.opt_field("evalue", loc.get("evalue"))?;
                em.opt_field("score", loc.get("score"))?;
                em.opt_field("envelopeStart", loc.get("envelopeStart"))?;
                em.opt_field("envelopeEnd", loc.get("envelopeEnd"))?;
                write_fragments(em, loc)?;
                em.end_object()?;
            }
            em.end_array()?;
        }
        "cdd" => {
            em.opt_field("signature", m.get("signature"))?;
            em.opt_field("model-ac", m.get("modelAccession"))?;
            em.opt_field("source", m.get("source"))?;
            em.field_name("locations")?;
            em.start_array()?;
            for loc in locations_slice(m) {
                em.before_element()?;
                em.start_object()?;
                write_loc_base(em, loc)?;
                em.opt_field("evalue", loc.get("evalue"))?;
                em.opt_field("score", loc.get("score"))?;
                write_fragments(em, loc)?;
                em.field_name("sites")?;
                em.start_array()?;
                if let Some(sites) = loc.get("sites").and_then(JsonValue::as_array) {
                    for site in sites {
                        em.before_element()?;
                        em.start_object()?;
                        em.opt_field("description", site.get("description"))?;
                        em.opt_field("numLocations", site.get("numLocations"))?;
                        em.opt_field("siteLocations", site.get("siteLocations"))?;
                        em.end_object()?;
                    }
                }
                em.end_array()?;
                em.end_object()?;
            }
            em.end_array()?;
        }
        "coils" | "phobius" | "deeptmhmm" | "deeptmhmm2" | "tmbed" => {
            em.opt_field("signature", m.get("signature"))?;
            em.opt_field("model-ac", m.get("modelAccession"))?;
            em.opt_field("source", m.get("source"))?;
            em.field_name("locations")?;
            em.start_array()?;
            for loc in locations_slice(m) {
                em.before_element()?;
                em.start_object()?;
                write_loc_base(em, loc)?;
                write_fragments(em, loc)?;
                em.end_object()?;
            }
            em.end_array()?;
        }
        "hamap" | "prosite profiles" => {
            em.opt_field("signature", m.get("signature"))?;
            em.opt_field("model-ac", m.get("modelAccession"))?;
            em.opt_field("source", m.get("source"))?;
            em.field_name("locations")?;
            em.start_array()?;
            for loc in locations_slice(m) {
                em.before_element()?;
                em.start_object()?;
                write_loc_base(em, loc)?;
                em.opt_field("score", loc.get("score"))?;
                em.opt_field("cigarAlignment", loc.get("cigarAlignment"))?;
                em.opt_field("alignment", loc.get("targetAlignment"))?;
                write_fragments(em, loc)?;
                em.end_object()?;
            }
            em.end_array()?;
        }
        "interpro-n" => {
            em.opt_field("signature", m.get("signature"))?;
            em.opt_field("model-ac", m.get("modelAccession"))?;
            em.opt_field("source", m.get("source"))?;
            em.field_name("locations")?;
            em.start_array()?;
            for loc in locations_slice(m) {
                em.before_element()?;
                em.start_object()?;
                em.opt_field("start", loc.get("start"))?;
                em.opt_field("end", loc.get("end"))?;
                em.opt_field("score", loc.get("score"))?;
                em.opt_field("representative", loc.get("representative"))?;
                write_fragments(em, loc)?;
                em.end_object()?;
            }
            em.end_array()?;
        }
        "mobidb-lite" => {
            em.opt_field("signature", m.get("signature"))?;
            em.opt_field("model-ac", m.get("modelAccession"))?;
            em.opt_field("source", m.get("source"))?;
            em.field_name("locations")?;
            em.start_array()?;
            for loc in locations_slice(m) {
                em.before_element()?;
                em.start_object()?;
                write_loc_base(em, loc)?;
                write_fragments(em, loc)?;
                em.opt_field("sequence-feature", loc.get("sequenceFeature"))?;
                em.end_object()?;
            }
            em.end_array()?;
        }
        "panther" => {
            let tg = m.get("treegrafter");
            let model_ac = tg
                .and_then(|t| t.get("subfamilyAccession"))
                .filter(|v| match v {
                    JsonValue::Null => false,
                    JsonValue::String(s) => !s.is_empty(),
                    _ => true,
                })
                .or_else(|| m.get("modelAccession"));
            em.opt_field("signature", m.get("signature"))?;
            em.opt_field("model-ac", model_ac)?;
            em.opt_field("name", tg.and_then(|t| t.get("subfamilyDescription")))?;
            em.opt_field("evalue", m.get("evalue"))?;
            em.opt_field("score", m.get("score"))?;
            em.opt_field("proteinClass", tg.and_then(|t| t.get("proteinClass")))?;
            em.opt_field("graftPoint", tg.and_then(|t| t.get("graftPoint")))?;
            em.opt_field("ancestralNode", tg.and_then(|t| t.get("ancestralNodeID")))?;
            em.opt_field("goXRefs", tg.and_then(|t| t.get("goXRefs")))?;
            em.opt_field("source", m.get("source"))?;
            em.field_name("locations")?;
            em.start_array()?;
            for loc in locations_slice(m) {
                em.before_element()?;
                em.start_object()?;
                write_loc_base(em, loc)?;
                em.opt_field("evalue", loc.get("evalue"))?;
                em.opt_field("score", loc.get("score"))?;
                em.opt_field("hmmStart", loc.get("hmmStart"))?;
                em.opt_field("hmmEnd", loc.get("hmmEnd"))?;
                em.opt_field("hmmLength", loc.get("hmmLength"))?;
                em.opt_string_field("hmmBounds", map_hmm_bounds(loc.get("hmmBounds")))?;
                em.opt_field("envelopeStart", loc.get("envelopeStart"))?;
                em.opt_field("envelopeEnd", loc.get("envelopeEnd"))?;
                write_fragments(em, loc)?;
                em.end_object()?;
            }
            em.end_array()?;
        }
        "pirsr" | "sfld" => {
            em.opt_field("signature", m.get("signature"))?;
            em.opt_field("model-ac", m.get("modelAccession"))?;
            em.opt_field("evalue", m.get("evalue"))?;
            em.opt_field("score", m.get("score"))?;
            em.opt_field("source", m.get("source"))?;
            em.field_name("locations")?;
            em.start_array()?;
            for loc in locations_slice(m) {
                em.before_element()?;
                em.start_object()?;
                write_loc_base(em, loc)?;
                em.opt_field("hmmStart", loc.get("hmmStart"))?;
                em.opt_field("hmmEnd", loc.get("hmmEnd"))?;
                em.opt_field("hmmLength", loc.get("hmmLength"))?;
                em.opt_string_field("hmmBounds", map_hmm_bounds(loc.get("hmmBounds")))?;
                em.opt_field("evalue", loc.get("evalue"))?;
                em.opt_field("score", loc.get("score"))?;
                em.opt_field("envelopeStart", loc.get("envelopeStart"))?;
                em.opt_field("envelopeEnd", loc.get("envelopeEnd"))?;
                write_fragments(em, loc)?;
                write_sites(em, loc)?;
                em.end_object()?;
            }
            em.end_array()?;
        }
        "prints" => {
            em.opt_field("signature", m.get("signature"))?;
            em.opt_field("model-ac", m.get("modelAccession"))?;
            em.opt_field("evalue", m.get("evalue"))?;
            em.opt_field("graphscan", m.get("graphscan"))?;
            em.opt_field("source", m.get("source"))?;
            em.field_name("locations")?;
            em.start_array()?;
            for loc in locations_slice(m) {
                em.before_element()?;
                em.start_object()?;
                write_loc_base(em, loc)?;
                em.opt_field("pvalue", loc.get("pvalue"))?;
                em.opt_field("score", loc.get("score"))?;
                em.opt_field("motifNumber", loc.get("motifNumber"))?;
                write_fragments(em, loc)?;
                em.end_object()?;
            }
            em.end_array()?;
        }
        "prosite patterns" => {
            em.opt_field("signature", m.get("signature"))?;
            em.opt_field("model-ac", m.get("modelAccession"))?;
            em.opt_field("source", m.get("source"))?;
            em.field_name("locations")?;
            em.start_array()?;
            for loc in locations_slice(m) {
                em.before_element()?;
                em.start_object()?;
                write_loc_base(em, loc)?;
                em.opt_field("level", loc.get("level"))?;
                em.opt_field("cigarAlignment", loc.get("cigarAlignment"))?;
                em.opt_field("alignment", loc.get("targetAlignment"))?;
                write_fragments(em, loc)?;
                em.end_object()?;
            }
            em.end_array()?;
        }
        "signalp" => {
            em.opt_field("signature", m.get("signature"))?;
            em.opt_field("model-ac", m.get("modelAccession"))?;
            em.opt_field("source", m.get("source"))?;
            em.field_name("locations")?;
            em.start_array()?;
            for loc in locations_slice(m) {
                em.before_element()?;
                em.start_object()?;
                write_loc_base(em, loc)?;
                em.opt_field("score", loc.get("score"))?;
                write_fragments(em, loc)?;
                em.end_object()?;
            }
            em.end_array()?;
        }
        "smart" => {
            em.opt_field("signature", m.get("signature"))?;
            em.opt_field("model-ac", m.get("modelAccession"))?;
            em.opt_field("evalue", m.get("evalue"))?;
            em.opt_field("score", m.get("score"))?;
            em.opt_field("source", m.get("source"))?;
            em.field_name("locations")?;
            em.start_array()?;
            for loc in locations_slice(m) {
                em.before_element()?;
                em.start_object()?;
                write_loc_base(em, loc)?;
                em.opt_field("hmmStart", loc.get("hmmStart"))?;
                em.opt_field("hmmEnd", loc.get("hmmEnd"))?;
                em.opt_field("hmmLength", loc.get("hmmLength"))?;
                em.opt_string_field("hmmBounds", map_hmm_bounds(loc.get("hmmBounds")))?;
                em.opt_field("evalue", loc.get("evalue"))?;
                em.opt_field("score", loc.get("score"))?;
                write_fragments(em, loc)?;
                em.end_object()?;
            }
            em.end_array()?;
        }
        "superfamily" => {
            em.opt_field("signature", m.get("signature"))?;
            em.opt_field("model-ac", m.get("modelAccession"))?;
            em.opt_field("source", m.get("source"))?;
            em.field_name("locations")?;
            em.start_array()?;
            for loc in locations_slice(m) {
                em.before_element()?;
                em.start_object()?;
                write_loc_base(em, loc)?;
                em.opt_field("hmmLength", loc.get("hmmLength"))?;
                em.opt_field("evalue", loc.get("evalue"))?;
                write_fragments(em, loc)?;
                em.end_object()?;
            }
            em.end_array()?;
        }
        other => {
            return Err(format!(
                "Unknown application '{}' for query protein with MD5 {}",
                other, protein_md5
            ));
        }
    }
    em.end_object()
}

fn write_xref<W: Write>(em: &mut JsonEmitter<'_, W>, rows: &[SeqRow]) -> Result<(), String> {
    em.start_array()?;
    for row in rows {
        em.before_element()?;
        em.start_object()?;
        let name = format!("{} {}", row.id, row.description);
        em.string_field("name", name.trim())?;
        em.string_field("id", &row.id)?;
        em.end_object()?;
    }
    em.end_array()
}

fn write_protein<W: Write>(
    em: &mut JsonEmitter<'_, W>,
    protein_md5: &str,
    matches_val: &JsonValue,
    seq_rows: &[SeqRow],
) -> Result<usize, String> {
    if seq_rows.is_empty() {
        return Err(format!(
            "missing sequence metadata for protein MD5 {}",
            protein_md5
        ));
    }
    em.start_object()?;
    em.string_field("sequence", &seq_rows[0].sequence)?;
    em.string_field("md5", protein_md5)?;
    em.field_name("matches")?;
    em.start_array()?;
    let mut match_count = 0usize;
    if let Some(matches_obj) = matches_val.as_object() {
        for (_model_acc, match_val) in matches_obj {
            write_match(em, protein_md5, match_val)?;
            match_count += 1;
        }
    }
    em.end_array()?;
    em.field_name("xref")?;
    write_xref(em, seq_rows)?;
    em.end_object()?;
    Ok(match_count)
}

fn write_nucleic<W: Write>(
    em: &mut JsonEmitter<'_, W>,
    nucleic_md5: &str,
    protein_md5s: &[String],
    protein_map: &HashMap<&str, &JsonValue>,
    nt_rows: &[SeqRow],
    orf_for_nt: &HashMap<String, Vec<SeqRow>>,
) -> Result<usize, String> {
    if nt_rows.is_empty() {
        return Err(format!(
            "missing sequence metadata for nucleic MD5 {}",
            nucleic_md5
        ));
    }
    em.start_object()?;
    em.string_field("sequence", &nt_rows[0].sequence)?;
    em.string_field("md5", nucleic_md5)?;
    em.field_name("crossReferences")?;
    write_xref(em, nt_rows)?;
    em.field_name("openReadingFrames")?;
    em.start_array()?;
    let mut match_count = 0usize;
    for p_md5 in protein_md5s {
        let Some(protein_seq_data) = orf_for_nt.get(p_md5) else {
            continue;
        };
        let matches_val = protein_map
            .get(p_md5.as_str())
            .copied()
            .unwrap_or(&JsonValue::Null);
        for row in protein_seq_data {
            let (start, end, strand_pm) = parse_esl_coords(&row.description)?;
            let strand = if strand_pm == "+" {
                "SENSE"
            } else {
                "ANTISENSE"
            };
            em.before_element()?;
            em.start_object()?;
            em.raw_field("start", &JsonValue::Number(start.to_string()))?;
            em.raw_field("end", &JsonValue::Number(end.to_string()))?;
            em.string_field("strand", strand)?;
            em.field_name("protein")?;
            match_count += write_protein(em, p_md5, matches_val, protein_seq_data)?;
            em.end_object()?;
        }
    }
    em.end_array()?;
    em.end_object()?;
    Ok(match_count)
}

fn write_envelope_header<W: Write>(
    em: &mut JsonEmitter<'_, W>,
    opts: &WriteJsonOptions,
) -> Result<(), String> {
    em.start_object()?;
    em.string_field("interproscan-version", &opts.interproscan_version)?;
    if !opts.interpro_version.is_empty() {
        em.string_field("interpro-version", &opts.interpro_version)?;
    }
    em.field_name("results")?;
    em.start_array()
}

pub fn run_write_json(
    input_paths: &[PathBuf],
    seq_db_path: &Path,
    output_path: &Path,
    opts: &WriteJsonOptions,
) -> Result<WriteJsonStats, String> {
    if !seq_db_path.exists() {
        return Err(format!("seq db not found: {}", seq_db_path.display()));
    }
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {}", parent.display(), e))?;
        }
    }

    let out_file = File::create(output_path)
        .map_err(|e| format!("failed to create {}: {}", output_path.display(), e))?;
    let mut writer = BufWriter::with_capacity(256 * 1024, out_file);
    let mut seen_nucleic_md5s = HashSet::new();
    let mut stats = WriteJsonStats::default();
    let mut buf = Vec::new();

    if opts.jsonlines {
        for input_path in input_paths {
            buf.clear();
            File::open(input_path)
                .and_then(|mut f| f.read_to_end(&mut buf))
                .map_err(|e| format!("failed to read {}: {}", input_path.display(), e))?;
            let root = parse_json(&buf)
                .map_err(|e| format!("failed to parse {}: {}", input_path.display(), e))?;
            let proteins = root.as_object().ok_or_else(|| {
                format!(
                    "top-level JSON in {} must be an object keyed by protein MD5",
                    input_path.display()
                )
            })?;
            stats.files += 1;
            if proteins.is_empty() {
                continue;
            }
            let md5s: Vec<&str> = proteins.iter().map(|(k, _)| k.as_str()).collect();
            if opts.nucleic {
                let data = query_nucleic_data(seq_db_path, &md5s)?;
                let protein_map: HashMap<&str, &JsonValue> =
                    proteins.iter().map(|(k, v)| (k.as_str(), v)).collect();
                for (nt_md5, p_md5s) in data.ordered_nt {
                    if !seen_nucleic_md5s.insert(nt_md5.clone()) {
                        continue;
                    }
                    let nt_rows = data.nt_seqs.get(&nt_md5).ok_or_else(|| {
                        format!("nucleotide MD5 '{}' not found in {}", nt_md5, seq_db_path.display())
                    })?;
                    let orf_for_nt = data.orf_map.get(&nt_md5).ok_or_else(|| {
                        format!("ORF data for nucleotide MD5 '{}' not found", nt_md5)
                    })?;
                    let mut em = JsonEmitter::new(&mut writer, false);
                    write_envelope_header(&mut em, opts)?;
                    em.before_element()?;
                    stats.matches +=
                        write_nucleic(&mut em, &nt_md5, &p_md5s, &protein_map, nt_rows, orf_for_nt)?;
                    em.end_array()?;
                    em.end_object()?;
                    writer.write_all(b"\n").map_err(|e| e.to_string())?;
                    stats.sequences += 1;
                }
            } else {
                let md5_to_seqs = query_protein_seqs(seq_db_path, &md5s)?;
                for (protein_md5, matches_val) in proteins {
                    let seq_rows = md5_to_seqs.get(protein_md5).ok_or_else(|| {
                        format!(
                            "protein MD5 '{}' not found in {}",
                            protein_md5,
                            seq_db_path.display()
                        )
                    })?;
                    let mut em = JsonEmitter::new(&mut writer, false);
                    write_envelope_header(&mut em, opts)?;
                    em.before_element()?;
                    stats.matches += write_protein(&mut em, protein_md5, matches_val, seq_rows)?;
                    em.end_array()?;
                    em.end_object()?;
                    writer.write_all(b"\n").map_err(|e| e.to_string())?;
                    stats.sequences += 1;
                }
            }
        }
    } else {
        let mut em = JsonEmitter::new(&mut writer, true);
        write_envelope_header(&mut em, opts)?;
        for input_path in input_paths {
            buf.clear();
            File::open(input_path)
                .and_then(|mut f| f.read_to_end(&mut buf))
                .map_err(|e| format!("failed to read {}: {}", input_path.display(), e))?;
            let root = parse_json(&buf)
                .map_err(|e| format!("failed to parse {}: {}", input_path.display(), e))?;
            let proteins = root.as_object().ok_or_else(|| {
                format!(
                    "top-level JSON in {} must be an object keyed by protein MD5",
                    input_path.display()
                )
            })?;
            stats.files += 1;
            if proteins.is_empty() {
                continue;
            }
            let md5s: Vec<&str> = proteins.iter().map(|(k, _)| k.as_str()).collect();
            if opts.nucleic {
                let data = query_nucleic_data(seq_db_path, &md5s)?;
                let protein_map: HashMap<&str, &JsonValue> =
                    proteins.iter().map(|(k, v)| (k.as_str(), v)).collect();
                for (nt_md5, p_md5s) in data.ordered_nt {
                    if !seen_nucleic_md5s.insert(nt_md5.clone()) {
                        continue;
                    }
                    let nt_rows = data.nt_seqs.get(&nt_md5).ok_or_else(|| {
                        format!("nucleotide MD5 '{}' not found in {}", nt_md5, seq_db_path.display())
                    })?;
                    let orf_for_nt = data.orf_map.get(&nt_md5).ok_or_else(|| {
                        format!("ORF data for nucleotide MD5 '{}' not found", nt_md5)
                    })?;
                    em.before_element()?;
                    stats.matches +=
                        write_nucleic(&mut em, &nt_md5, &p_md5s, &protein_map, nt_rows, orf_for_nt)?;
                    stats.sequences += 1;
                }
            } else {
                let md5_to_seqs = query_protein_seqs(seq_db_path, &md5s)?;
                for (protein_md5, matches_val) in proteins {
                    let seq_rows = md5_to_seqs.get(protein_md5).ok_or_else(|| {
                        format!(
                            "protein MD5 '{}' not found in {}",
                            protein_md5,
                            seq_db_path.display()
                        )
                    })?;
                    em.before_element()?;
                    stats.matches += write_protein(&mut em, protein_md5, matches_val, seq_rows)?;
                    stats.sequences += 1;
                }
            }
        }
        em.end_array()?;
        em.end_object()?;
    }

    writer
        .flush()
        .map_err(|e| format!("failed to flush {}: {}", output_path.display(), e))?;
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
            "ips6_write_json_{}_{}_{}",
            name,
            std::process::id(),
            nanos
        ))
    }

    #[test]
    fn writes_multi_hit_go_pathway_and_nomatch_pretty_and_jsonlines() {
        let fasta_path = temp_path("sample.faa");
        let db_path = temp_path("sample.db");
        let json_path = temp_path("matches.json");
        let out_pretty = temp_path("out.json");
        let out_jsonl = temp_path("out.jsonl");

        fs::write(
            &fasta_path,
            ">seqA desc A\nMKTAYIAKQR\n>seqB desc B\nGGGGGGGGGG\n",
        )
        .unwrap();
        load_sequences(&fasta_path, &db_path, &LoadSequencesOptions::default()).unwrap();

        let md5_a = md5_upper_hex(b"MKTAYIAKQR");
        let md5_b = md5_upper_hex(b"GGGGGGGGGG");

        let payload = format!(
            r#"{{
  "{md5_a}": {{
    "PF00001": {{
      "modelAccession": "PF00001",
      "evalue": 1.2E-15,
      "score": 45.5,
      "source": "Pfam",
      "signature": {{
        "accession": "PF00001",
        "name": "7tm_1",
        "description": "7 transmembrane receptor",
        "type": "Family",
        "signatureLibraryRelease": {{"library": "Pfam", "version": "38.2"}},
        "entry": {{
          "accession": "IPR000276",
          "description": "GPCR",
          "goXRefs": [{{"id": "GO:0004930", "name": "G protein-coupled receptor activity", "category": "MOLECULAR_FUNCTION"}}],
          "pathwayXRefs": [{{"databaseName": "Reactome", "id": "R-HSA-123", "name": "Signaling"}}]
        }}
      }},
      "locations": [{{
        "start": 1,
        "end": 10,
        "representative": true,
        "hmmStart": 1,
        "hmmEnd": 10,
        "hmmLength": 10,
        "hmmBounds": "[]",
        "evalue": 1.2E-15,
        "score": 45.5,
        "envelopeStart": 1,
        "envelopeEnd": 10,
        "fragments": [{{"start": 1, "end": 10, "dcStatus": "CONTINUOUS"}}]
      }}]
    }},
    "PTHR10001": {{
      "modelAccession": "PTHR10001",
      "evalue": 2.0E-12,
      "score": 88.0,
      "source": "PANTHER",
      "signature": {{
        "accession": "PTHR10001",
        "description": "Test Panther",
        "signatureLibraryRelease": {{"library": "PANTHER", "version": "19.0"}},
        "entry": null
      }},
      "treegrafter": {{
        "subfamilyAccession": "PTHR10001:SF1",
        "subfamilyDescription": "Subfamily 1",
        "proteinClass": "PC00001",
        "graftPoint": "PTN0001",
        "ancestralNodeID": "AN1",
        "goXRefs": [{{"id": "GO:0000003"}}]
      }},
      "locations": [{{
        "start": 2,
        "end": 9,
        "representative": false,
        "hmmStart": 2,
        "hmmEnd": 9,
        "hmmLength": 12,
        "hmmBounds": "[.",
        "evalue": 2.0E-12,
        "score": 88.0,
        "envelopeStart": 1,
        "envelopeEnd": 10,
        "fragments": [{{"start": 2, "end": 9, "dcStatus": "CONTINUOUS"}}]
      }}]
    }}
  }},
  "{md5_b}": {{}}
}}"#
        );
        fs::write(&json_path, payload).unwrap();

        let pretty_opts = WriteJsonOptions {
            nucleic: false,
            interproscan_version: "6.0.3.0".to_string(),
            interpro_version: "109.0".to_string(),
            jsonlines: false,
        };
        let stats = run_write_json(
            std::slice::from_ref(&json_path),
            &db_path,
            &out_pretty,
            &pretty_opts,
        )
        .unwrap();
        assert_eq!(stats.files, 1);
        assert_eq!(stats.sequences, 2);
        assert_eq!(stats.matches, 2);

        let pretty_text = fs::read_to_string(&out_pretty).unwrap();
        let parsed = parse_json(pretty_text.as_bytes()).unwrap();
        assert_eq!(
            parsed.get("interproscan-version").and_then(JsonValue::as_str),
            Some("6.0.3.0")
        );
        assert_eq!(
            parsed.get("interpro-version").and_then(JsonValue::as_str),
            Some("109.0")
        );
        let results = parsed.get("results").and_then(JsonValue::as_array).unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].get("md5").and_then(JsonValue::as_str), Some(md5_a.as_str()));
        let matches0 = results[0].get("matches").and_then(JsonValue::as_array).unwrap();
        assert_eq!(matches0.len(), 2);
        assert_eq!(
            matches0[0].get("locations").unwrap().as_array().unwrap()[0]
                .get("hmmBounds")
                .and_then(JsonValue::as_str),
            Some("COMPLETE")
        );
        assert_eq!(
            matches0[1].get("model-ac").and_then(JsonValue::as_str),
            Some("PTHR10001:SF1")
        );
        assert_eq!(
            matches0[1].get("locations").unwrap().as_array().unwrap()[0]
                .get("hmmBounds")
                .and_then(JsonValue::as_str),
            Some("N_TERMINAL_COMPLETE")
        );
        assert_eq!(
            results[1].get("matches").and_then(JsonValue::as_array).unwrap().len(),
            0
        );
        assert!(pretty_text.contains("\"name\" : \"seqA desc A\""));

        let jsonl_opts = WriteJsonOptions {
            jsonlines: true,
            ..pretty_opts
        };
        run_write_json(
            std::slice::from_ref(&json_path),
            &db_path,
            &out_jsonl,
            &jsonl_opts,
        )
        .unwrap();
        let jsonl_text = fs::read_to_string(&out_jsonl).unwrap();
        let lines: Vec<&str> = jsonl_text.lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].starts_with("{\"interproscan-version\":\"6.0.3.0\""));
        assert!(lines[1].contains("\"matches\":[]"));

        for p in [fasta_path, db_path, json_path, out_pretty, out_jsonl] {
            let _ = fs::remove_file(p);
        }
    }

    #[test]
    fn handles_nucleic_orfs_and_empty_interpro_version() {
        let nt_fasta = temp_path("nt.fna");
        let prot_fasta = temp_path("orfs.faa");
        let db_path = temp_path("nt.db");
        let json_path = temp_path("nt_matches.json");
        let out_path = temp_path("nt_out.json");

        let nt_seq = "ATGAAACCCGGGTTTTAA";
        let prot_seq = "MKPGF";
        fs::write(&nt_fasta, format!(">nt1 test nt\n{}\n", nt_seq)).unwrap();
        fs::write(
            &prot_fasta,
            format!(
                ">orf1 source=nt1 coords=1..15 length=15 frame=1 desc=test\n{}\n",
                prot_seq
            ),
        )
        .unwrap();

        let nt_opts = LoadSequencesOptions {
            is_nucleic: true,
            is_translated: false,
            validate: true,
            split_dir: None,
            batch_size: None,
        };
        load_sequences(&nt_fasta, &db_path, &nt_opts).unwrap();
        let prot_opts = LoadSequencesOptions {
            is_nucleic: false,
            is_translated: true,
            validate: true,
            split_dir: None,
            batch_size: None,
        };
        load_sequences(&prot_fasta, &db_path, &prot_opts).unwrap();

        let p_md5 = md5_upper_hex(prot_seq.as_bytes());
        let nt_md5 = md5_upper_hex(nt_seq.as_bytes());
        fs::write(
            &json_path,
            format!(
                r#"{{
  "{p_md5}": {{
    "COILS": {{
      "modelAccession": "Coil",
      "source": "COILS",
      "signature": {{
        "accession": "Coil",
        "signatureLibraryRelease": {{"library": "COILS", "version": "2.2.1"}},
        "entry": null
      }},
      "locations": [{{
        "start": 1,
        "end": 5,
        "representative": false,
        "fragments": [{{"start": 1, "end": 5, "dcStatus": "CONTINUOUS"}}]
      }}]
    }}
  }}
}}"#
            ),
        )
        .unwrap();

        let opts = WriteJsonOptions {
            nucleic: true,
            interproscan_version: "6.0.3.0".to_string(),
            interpro_version: String::new(),
            jsonlines: false,
        };
        let stats =
            run_write_json(std::slice::from_ref(&json_path), &db_path, &out_path, &opts).unwrap();
        assert_eq!(stats.sequences, 1);
        assert_eq!(stats.matches, 1);

        let text = fs::read_to_string(&out_path).unwrap();
        let parsed = parse_json(text.as_bytes()).unwrap();
        assert!(parsed.get("interpro-version").is_none());
        let res = &parsed.get("results").and_then(JsonValue::as_array).unwrap()[0];
        assert_eq!(res.get("md5").and_then(JsonValue::as_str), Some(nt_md5.as_str()));
        let orf = &res
            .get("openReadingFrames")
            .and_then(JsonValue::as_array)
            .unwrap()[0];
        assert_eq!(orf.get("start").and_then(|v| match v { JsonValue::Number(n) => Some(n.as_str()), _ => None }), Some("1"));
        assert_eq!(orf.get("end").and_then(|v| match v { JsonValue::Number(n) => Some(n.as_str()), _ => None }), Some("15"));
        assert_eq!(orf.get("strand").and_then(JsonValue::as_str), Some("SENSE"));
        assert_eq!(
            orf.get("protein")
                .and_then(|p| p.get("matches"))
                .and_then(JsonValue::as_array)
                .unwrap()
                .len(),
            1
        );

        for p in [nt_fasta, prot_fasta, db_path, json_path, out_path] {
            let _ = fs::remove_file(p);
        }
    }
}
