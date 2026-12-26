//! Unified HMMER3 `--domtblout` parser emitting InterProScan v6 match JSON
//! compatible with `combine-matches`, `add-xrefs`, `repr-locations`, and `write-{tsv,gff3,json,xml}`.

use crate::json::{write_json_to, JsonValue};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HmmerLibrary {
    Pfam,
    NcbiFam,
    AntiFam,
    Sfld,
}

impl HmmerLibrary {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.to_ascii_lowercase().as_str() {
            "pfam" => Ok(Self::Pfam),
            "ncbifam" => Ok(Self::NcbiFam),
            "antifam" => Ok(Self::AntiFam),
            "sfld" => Ok(Self::Sfld),
            other => Err(format!(
                "unsupported HMMER library '{}' (expected Pfam, NCBIFAM, AntiFam, or SFLD)",
                other
            )),
        }
    }

    pub fn canonical_name(self) -> &'static str {
        match self {
            Self::Pfam => "Pfam",
            Self::NcbiFam => "NCBIFAM",
            Self::AntiFam => "AntiFam",
            Self::Sfld => "SFLD",
        }
    }

    pub fn strips_model_version(self) -> bool {
        matches!(self, Self::Pfam | Self::NcbiFam)
    }
}

#[derive(Debug, Clone)]
pub struct ParseHmmerOptions {
    pub library: HmmerLibrary,
    pub library_version: Option<String>,
    pub min_length: usize,
}

impl ParseHmmerOptions {
    pub fn new(library: HmmerLibrary) -> Self {
        Self {
            library,
            library_version: None,
            min_length: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ParseHmmerStats {
    pub lines: usize,
    pub comment_lines: usize,
    pub sequences: usize,
    pub matches: usize,
    pub locations: usize,
    pub filtered_locations: usize,
}

struct ParsedLocation {
    start: u32,
    end: u32,
    hmm_start: u32,
    hmm_end: u32,
    hmm_length: u32,
    hmm_bounds: &'static str,
    envelope_start: u32,
    envelope_end: u32,
    evalue: String,
    score: String,
    bias: String,
}

struct ParsedMatch {
    model_accession: String,
    evalue: String,
    score: String,
    bias: String,
    locations: Vec<ParsedLocation>,
}

#[derive(Default)]
struct SeqMatches {
    entries: Vec<ParsedMatch>,
    index: HashMap<String, usize>,
}

impl SeqMatches {
    fn add_location(
        &mut self,
        model_accession: String,
        seq_evalue: &str,
        seq_score: &str,
        seq_bias: &str,
        location: ParsedLocation,
    ) {
        if let Some(&idx) = self.index.get(&model_accession) {
            self.entries[idx].locations.push(location);
        } else {
            let idx = self.entries.len();
            self.index.insert(model_accession.clone(), idx);
            self.entries.push(ParsedMatch {
                model_accession,
                evalue: seq_evalue.to_string(),
                score: seq_score.to_string(),
                bias: seq_bias.to_string(),
                locations: vec![location],
            });
        }
    }
}

/// Computes HMMER3 `hmmBounds` marker from 1-based HMM coordinates and profile length.
pub fn hmm_bounds(hmm_start: u32, hmm_end: u32, hmm_length: u32) -> &'static str {
    match (hmm_start == 1, hmm_end == hmm_length) {
        (true, true) => "[]",
        (true, false) => "[.",
        (false, true) => ".]",
        (false, false) => "..",
    }
}

fn normalize_accession(query_acc: &str, query_name: &str, strip_version: bool) -> String {
    let raw = if query_acc == "-" || query_acc.is_empty() {
        query_name
    } else {
        query_acc
    };
    if strip_version {
        raw.split('.').next().unwrap_or(raw).to_string()
    } else {
        raw.to_string()
    }
}

fn format_number(raw: &str, line_no: usize, field_name: &str) -> Result<String, String> {
    let val = raw.parse::<f64>().map_err(|e| {
        format!(
            "line {}: invalid {} '{}': {}",
            line_no, field_name, raw, e
        )
    })?;
    if !val.is_finite() {
        return Err(format!(
            "line {}: non-finite {} '{}'",
            line_no, field_name, raw
        ));
    }
    if val == 0.0 {
        return Ok("0.0".to_string());
    }

    if let Some(e_pos) = raw.find(['e', 'E']) {
        let mantissa = raw[..e_pos]
            .strip_suffix(".0")
            .unwrap_or(&raw[..e_pos]);
        let exp_raw = &raw[e_pos + 1..];
        let (sign, digits) = if let Some(rest) = exp_raw.strip_prefix('-') {
            ("-", rest)
        } else if let Some(rest) = exp_raw.strip_prefix('+') {
            ("", rest)
        } else {
            ("", exp_raw)
        };
        let exp = digits.trim_start_matches('0');
        if exp.is_empty() {
            if mantissa.contains('.') {
                return Ok(mantissa.to_string());
            }
            return Ok(format!("{}.0", mantissa));
        }
        return Ok(format!("{}e{}{}", mantissa, sign, exp));
    }

    if raw.contains('.') {
        Ok(raw.to_string())
    } else {
        Ok(format!("{}.0", raw))
    }
}

fn parse_u32_field(raw: &str, line_no: usize, field_name: &str) -> Result<u32, String> {
    raw.parse::<u32>().map_err(|e| {
        format!(
            "line {}: invalid {} '{}': {}",
            line_no, field_name, raw, e
        )
    })
}

fn location_to_json(loc: &ParsedLocation) -> JsonValue {
    JsonValue::Object(vec![
        ("start".to_string(), JsonValue::Number(loc.start.to_string())),
        ("end".to_string(), JsonValue::Number(loc.end.to_string())),
        (
            "hmmStart".to_string(),
            JsonValue::Number(loc.hmm_start.to_string()),
        ),
        (
            "hmmEnd".to_string(),
            JsonValue::Number(loc.hmm_end.to_string()),
        ),
        (
            "hmmLength".to_string(),
            JsonValue::Number(loc.hmm_length.to_string()),
        ),
        (
            "hmmBounds".to_string(),
            JsonValue::String(loc.hmm_bounds.to_string()),
        ),
        (
            "envelopeStart".to_string(),
            JsonValue::Number(loc.envelope_start.to_string()),
        ),
        (
            "envelopeEnd".to_string(),
            JsonValue::Number(loc.envelope_end.to_string()),
        ),
        ("evalue".to_string(), JsonValue::Number(loc.evalue.clone())),
        ("score".to_string(), JsonValue::Number(loc.score.clone())),
        ("bias".to_string(), JsonValue::Number(loc.bias.clone())),
        ("queryAlignment".to_string(), JsonValue::Null),
        ("targetAlignment".to_string(), JsonValue::Null),
        ("sequenceFeature".to_string(), JsonValue::Null),
        ("pvalue".to_string(), JsonValue::Null),
        ("motifNumber".to_string(), JsonValue::Null),
        ("level".to_string(), JsonValue::Null),
        ("cigarAlignment".to_string(), JsonValue::Null),
        (
            "fragments".to_string(),
            JsonValue::Array(vec![JsonValue::Object(vec![
                ("start".to_string(), JsonValue::Number(loc.start.to_string())),
                ("end".to_string(), JsonValue::Number(loc.end.to_string())),
                (
                    "dcStatus".to_string(),
                    JsonValue::String("CONTINUOUS".to_string()),
                ),
            ])]),
        ),
        ("sites".to_string(), JsonValue::Array(Vec::new())),
        ("representative".to_string(), JsonValue::Bool(false)),
        ("included".to_string(), JsonValue::Bool(true)),
    ])
}

fn match_to_json(m: &ParsedMatch, library: &str, version: Option<&str>) -> JsonValue {
    let lib_release = JsonValue::Object(vec![
        ("library".to_string(), JsonValue::String(library.to_string())),
        ("version".to_string(), JsonValue::opt_string(version)),
    ]);
    let signature = JsonValue::Object(vec![
        (
            "accession".to_string(),
            JsonValue::String(m.model_accession.clone()),
        ),
        ("name".to_string(), JsonValue::Null),
        ("description".to_string(), JsonValue::Null),
        ("type".to_string(), JsonValue::Null),
        ("signatureLibraryRelease".to_string(), lib_release),
        ("entry".to_string(), JsonValue::Null),
    ]);
    let locations = m.locations.iter().map(location_to_json).collect();

    JsonValue::Object(vec![
        (
            "modelAccession".to_string(),
            JsonValue::String(m.model_accession.clone()),
        ),
        ("evalue".to_string(), JsonValue::Number(m.evalue.clone())),
        ("score".to_string(), JsonValue::Number(m.score.clone())),
        ("bias".to_string(), JsonValue::Number(m.bias.clone())),
        ("signature".to_string(), signature),
        ("locations".to_string(), JsonValue::Array(locations)),
        ("included".to_string(), JsonValue::Bool(true)),
        ("representativeInfo".to_string(), JsonValue::Null),
        ("source".to_string(), JsonValue::String(library.to_string())),
        ("treegrafter".to_string(), JsonValue::Null),
        ("graphscan".to_string(), JsonValue::Null),
    ])
}

/// Parses HMMER3 `--domtblout` lines into an InterProScan v6 `JsonValue` object
/// keyed by sequence ID (`seqMd5 -> { modelAcc -> match }`).
pub fn parse_hmmer_domtblout<R: BufRead>(
    reader: R,
    opts: &ParseHmmerOptions,
) -> Result<(JsonValue, ParseHmmerStats), String> {
    let strip_version = opts.library.strips_model_version();
    let library_name = opts.library.canonical_name();
    let mut hits: BTreeMap<String, SeqMatches> = BTreeMap::new();
    let mut stats = ParseHmmerStats::default();

    for (idx, line_res) in reader.lines().enumerate() {
        let line_no = idx + 1;
        let line = line_res.map_err(|e| format!("line {}: read error: {}", line_no, e))?;
        stats.lines += 1;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            stats.comment_lines += 1;
            continue;
        }

        let fields: Vec<&str> = trimmed.split_whitespace().collect();
        if fields.len() < 22 {
            return Err(format!(
                "line {}: expected at least 22 domtblout columns, got {}",
                line_no,
                fields.len()
            ));
        }

        let seq_id = fields[0];
        let query_name = fields[3];
        let query_acc = fields[4];
        let model_accession = normalize_accession(query_acc, query_name, strip_version);

        let hmm_length = parse_u32_field(fields[5], line_no, "qlen")?;
        let seq_evalue = format_number(fields[6], line_no, "seq_evalue")?;
        let seq_score = format_number(fields[7], line_no, "seq_score")?;
        let seq_bias = format_number(fields[8], line_no, "seq_bias")?;
        let dom_ievalue = format_number(fields[12], line_no, "i_evalue")?;
        let dom_score = format_number(fields[13], line_no, "dom_score")?;
        let dom_bias = format_number(fields[14], line_no, "dom_bias")?;
        let hmm_start = parse_u32_field(fields[15], line_no, "hmm_from")?;
        let hmm_end = parse_u32_field(fields[16], line_no, "hmm_to")?;
        let ali_start = parse_u32_field(fields[17], line_no, "ali_from")?;
        let ali_end = parse_u32_field(fields[18], line_no, "ali_to")?;
        let env_start = parse_u32_field(fields[19], line_no, "env_from")?;
        let env_end = parse_u32_field(fields[20], line_no, "env_to")?;

        let ali_len = ali_end.saturating_sub(ali_start).saturating_add(1) as usize;
        if opts.min_length > 0 && ali_len < opts.min_length {
            stats.filtered_locations += 1;
            continue;
        }

        let location = ParsedLocation {
            start: ali_start,
            end: ali_end,
            hmm_start,
            hmm_end,
            hmm_length,
            hmm_bounds: hmm_bounds(hmm_start, hmm_end, hmm_length),
            envelope_start: env_start,
            envelope_end: env_end,
            evalue: dom_ievalue,
            score: dom_score,
            bias: dom_bias,
        };

        hits.entry(seq_id.to_string()).or_default().add_location(
            model_accession,
            &seq_evalue,
            &seq_score,
            &seq_bias,
            location,
        );
        stats.locations += 1;
    }

    stats.sequences = hits.len();
    stats.matches = hits.values().map(|s| s.entries.len()).sum();

    let version = opts.library_version.as_deref();
    let seq_objects = hits
        .into_iter()
        .map(|(seq_id, seq_matches)| {
            let model_objects = seq_matches
                .entries
                .iter()
                .map(|m| {
                    (
                        m.model_accession.clone(),
                        match_to_json(m, library_name, version),
                    )
                })
                .collect();
            (seq_id, JsonValue::Object(model_objects))
        })
        .collect();

    Ok((JsonValue::Object(seq_objects), stats))
}

/// Parses a HMMER3 `--domtblout` file and streams InterProScan v6 match JSON to `output_path`.
pub fn run_parse_hmmer(
    domtblout_path: &Path,
    output_path: &Path,
    opts: &ParseHmmerOptions,
) -> Result<ParseHmmerStats, String> {
    let file = File::open(domtblout_path)
        .map_err(|e| format!("failed to open {}: {}", domtblout_path.display(), e))?;
    let reader = BufReader::new(file);
    let (json, stats) = parse_hmmer_domtblout(reader, opts)?;

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {}", parent.display(), e))?;
        }
    }
    let out_file = File::create(output_path)
        .map_err(|e| format!("failed to create {}: {}", output_path.display(), e))?;
    let mut writer = BufWriter::new(out_file);
    write_json_to(&mut writer, &json)
        .map_err(|e| format!("failed to write {}: {}", output_path.display(), e))?;
    writer
        .write_all(b"\n")
        .map_err(|e| format!("failed to write newline to {}: {}", output_path.display(), e))?;
    writer
        .flush()
        .map_err(|e| format!("failed to flush {}: {}", output_path.display(), e))?;

    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn num(v: &JsonValue) -> Option<&str> {
        match v {
            JsonValue::Number(s) => Some(s.as_str()),
            _ => None,
        }
    }

    #[test]
    fn computes_all_four_hmm_bounds() {
        assert_eq!(hmm_bounds(1, 100, 100), "[]");
        assert_eq!(hmm_bounds(1, 80, 100), "[.");
        assert_eq!(hmm_bounds(5, 100, 100), ".]");
        assert_eq!(hmm_bounds(5, 80, 100), "..");
    }

    #[test]
    fn parses_empty_and_comment_only_domtblout() {
        let input = "\
#                                                                            --- full sequence --- -------------- this domain -------------   hmm coord   ali coord   env coord
# target name        accession   tlen query name           accession   qlen   E-value  score  bias   #  of  c-Evalue  i-Evalue  score  bias  from    to  from    to  from    to  acc description of target
#------------------- ---------- ----- -------------------- ---------- ----- --------- ------ ----- --- --- --------- --------- ------ ----- ----- ----- ----- ----- ----- ---- ---------------------

# [ok]
";
        let (json, stats) =
            parse_hmmer_domtblout(Cursor::new(input), &ParseHmmerOptions::new(HmmerLibrary::Pfam))
                .unwrap();
        assert_eq!(stats.sequences, 0);
        assert_eq!(stats.matches, 0);
        assert_eq!(stats.locations, 0);
        assert_eq!(stats.comment_lines, 5);
        let mut out = String::new();
        crate::json::write_json(&mut out, &json);
        assert_eq!(out, "{}");
    }

    #[test]
    fn parses_multi_domain_hits_and_all_bounds_for_pfam() {
        let input = "\
# header
SEQ_B - 400 Alpha PF00001.21 100 9.0e-55 196.0 0.1 1 2 1e-50 1.2e-49 95.5 0.0 1 100 10 109 10 109 0.99 desc one
SEQ_B - 400 Alpha PF00001.21 100 9.0e-55 196.0 0.1 2 2 2e-40 3.0E-39 88 0 1 80 150 229 148 232 0.95 desc one
SEQ_A - 200 Beta - 50 1.5e-10 42.3 -0.0 1 2 5e-08 6e-08 21.0 0.0 5 50 2 47 1 47 0.91 desc two
SEQ_A - 200 Beta - 50 1.5e-10 42.3 -0.0 2 2 7e-06 8e-06 18.2 0.2 5 40 100 135 98 139 0.88 desc two
";
        let (json, stats) =
            parse_hmmer_domtblout(Cursor::new(input), &ParseHmmerOptions::new(HmmerLibrary::Pfam))
                .unwrap();
        assert_eq!(stats.sequences, 2);
        assert_eq!(stats.matches, 2);
        assert_eq!(stats.locations, 4);

        let JsonValue::Object(seqs) = &json else {
            panic!("expected top-level object");
        };
        assert_eq!(seqs[0].0, "SEQ_A");
        assert_eq!(seqs[1].0, "SEQ_B");

        let seq_b = &seqs[1].1;
        let pf = seq_b.get("PF00001").expect("version should be stripped for Pfam");
        assert_eq!(pf.get("modelAccession").and_then(JsonValue::as_str), Some("PF00001"));
        assert_eq!(pf.get("source").and_then(JsonValue::as_str), Some("Pfam"));
        let locs = pf.get("locations").and_then(JsonValue::as_array).unwrap();
        assert_eq!(locs.len(), 2);
        assert_eq!(locs[0].get("hmmBounds").and_then(JsonValue::as_str), Some("[]"));
        assert_eq!(locs[0].get("evalue").and_then(num), Some("1.2e-49"));
        assert_eq!(locs[1].get("hmmBounds").and_then(JsonValue::as_str), Some("[."));
        assert_eq!(locs[1].get("evalue").and_then(num), Some("3e-39"));
        assert_eq!(locs[1].get("score").and_then(num), Some("88.0"));
        assert_eq!(locs[1].get("bias").and_then(num), Some("0.0"));

        let seq_a = &seqs[0].1;
        let beta = seq_a.get("Beta").expect("fallback to query name when acc is '-'");
        let a_locs = beta.get("locations").and_then(JsonValue::as_array).unwrap();
        assert_eq!(a_locs[0].get("hmmBounds").and_then(JsonValue::as_str), Some(".]"));
        assert_eq!(a_locs[0].get("evalue").and_then(num), Some("6e-8"));
        assert_eq!(a_locs[1].get("hmmBounds").and_then(JsonValue::as_str), Some(".."));
        assert_eq!(beta.get("bias").and_then(num), Some("0.0"));
    }

    #[test]
    fn applies_library_specific_version_stripping_and_names() {
        let line = "SEQ1 - 120 Name NF003967.4 100 1.3e-44 162.4 0.0 1 1 1.4e-44 1.5e-44 162.2 0.0 2 99 6 103 5 104 0.99 desc\n";

        let mut ncbifam_opts = ParseHmmerOptions::new(HmmerLibrary::NcbiFam);
        ncbifam_opts.library_version = Some("19.0".to_string());
        let (ncbifam, _) = parse_hmmer_domtblout(Cursor::new(line), &ncbifam_opts).unwrap();
        let m = ncbifam.get("SEQ1").unwrap().get("NF003967").unwrap();
        assert_eq!(m.get("source").and_then(JsonValue::as_str), Some("NCBIFAM"));
        assert_eq!(
            m.get("signature")
                .unwrap()
                .get("signatureLibraryRelease")
                .unwrap()
                .get("library")
                .and_then(JsonValue::as_str),
            Some("NCBIFAM")
        );
        assert_eq!(
            m.get("signature")
                .unwrap()
                .get("signatureLibraryRelease")
                .unwrap()
                .get("version")
                .and_then(JsonValue::as_str),
            Some("19.0")
        );

        let (antifam, _) =
            parse_hmmer_domtblout(Cursor::new(line), &ParseHmmerOptions::new(HmmerLibrary::AntiFam))
                .unwrap();
        let m_af = antifam.get("SEQ1").unwrap().get("NF003967.4").unwrap();
        assert_eq!(m_af.get("source").and_then(JsonValue::as_str), Some("AntiFam"));
        assert!(matches!(
            m_af.get("signature")
                .unwrap()
                .get("signatureLibraryRelease")
                .unwrap()
                .get("version"),
            Some(JsonValue::Null)
        ));

        let (sfld, _) =
            parse_hmmer_domtblout(Cursor::new(line), &ParseHmmerOptions::new(HmmerLibrary::Sfld))
                .unwrap();
        let m_sf = sfld.get("SEQ1").unwrap().get("NF003967.4").unwrap();
        assert_eq!(m_sf.get("source").and_then(JsonValue::as_str), Some("SFLD"));
    }

    #[test]
    fn filters_short_locations_and_rejects_bad_rows() {
        let input = "\
SEQ1 - 100 Mod PF00001.1 50 1e-5 20.0 0.0 1 1 1e-5 1e-5 20.0 0.0 1 7 10 16 10 16 0.90 short
SEQ1 - 100 Mod PF00002.1 50 1e-5 20.0 0.0 1 1 1e-5 1e-5 20.0 0.0 1 8 10 17 10 17 0.90 keep
";
        let mut opts = ParseHmmerOptions::new(HmmerLibrary::Pfam);
        opts.min_length = 8;
        let (json, stats) = parse_hmmer_domtblout(Cursor::new(input), &opts).unwrap();
        assert_eq!(stats.locations, 1);
        assert_eq!(stats.filtered_locations, 1);
        assert!(json.get("SEQ1").unwrap().get("PF00001").is_none());
        assert!(json.get("SEQ1").unwrap().get("PF00002").is_some());

        let bad = "SEQ1 - 100 only_a_few_columns\n";
        let err = parse_hmmer_domtblout(Cursor::new(bad), &opts).unwrap_err();
        assert!(err.contains("22 domtblout columns"));
    }
}
