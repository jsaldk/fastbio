//! InterPro GO term, pathway, and database metadata loader and xref lookup.

use crate::json::{write_json_string, Cursor};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoTerm {
    pub name: String,
    pub category_code: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pathway {
    pub db_code: String,
    pub name: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoXRef {
    pub name: String,
    pub database_name: &'static str,
    pub category: &'static str,
    pub id: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathwayXRef {
    pub name: String,
    pub database_name: &'static str,
    pub id: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntryXRefs {
    pub accession: String,
    pub go_xrefs: Vec<GoXRef>,
    pub pathway_xrefs: Vec<PathwayXRef>,
}

#[derive(Debug, Clone)]
pub struct XRefDb {
    pub databases: HashMap<String, String>,
    pub go_version: Option<String>,
    pub go_terms: HashMap<String, GoTerm>,
    pub ipr_to_go: HashMap<String, Vec<String>>,
    pub pathways: HashMap<String, Pathway>,
    pub ipr_to_pathways: HashMap<String, Vec<String>>,
}

/// Maps InterPro single-letter GO category codes to `ProcessXrefs.groovy` names.
pub fn map_go_category(code: &str) -> Result<&'static str, String> {
    match code {
        "P" => Ok("BIOLOGICAL_PROCESS"),
        "C" => Ok("CELLULAR_COMPONENT"),
        "F" => Ok("MOLECULAR_FUNCTION"),
        other => Err(format!("unknown GO category code '{}'", other)),
    }
}

/// Maps InterPro single-letter pathway database codes to `ProcessXrefs.groovy` names.
pub fn map_pathway_database(code: &str) -> Result<&'static str, String> {
    match code {
        "t" => Ok("MetaCyc"),
        "w" => Ok("UniPathway"),
        "k" => Ok("KEGG"),
        "r" => Ok("Reactome"),
        other => Err(format!("unknown pathway database code '{}'", other)),
    }
}

fn ensure_eof(cur: &mut Cursor<'_>, label: &str) -> Result<(), String> {
    cur.skip_ws();
    if let Some(b) = cur.peek() {
        return Err(format!(
            "{}: trailing byte '{}' after JSON value",
            label, b as char
        ));
    }
    Ok(())
}

fn parse_string_map(bytes: &[u8], label: &str) -> Result<HashMap<String, String>, String> {
    let mut cur = Cursor::new(bytes);
    let mut map = HashMap::new();
    cur.expect_byte(b'{')?;
    if cur.eat_byte(b'}') {
        ensure_eof(&mut cur, label)?;
        return Ok(map);
    }
    let mut key = String::new();
    let mut val = String::new();
    loop {
        cur.parse_string_into(&mut key)?;
        cur.expect_byte(b':')?;
        cur.parse_string_into(&mut val)?;
        map.insert(key.clone(), val.clone());
        if cur.eat_byte(b',') {
            continue;
        }
        cur.expect_byte(b'}')?;
        break;
    }
    ensure_eof(&mut cur, label)?;
    Ok(map)
}

fn parse_string_pair(cur: &mut Cursor<'_>, label: &str) -> Result<(String, String), String> {
    cur.expect_byte(b'[')?;
    let mut first = String::new();
    let mut second = String::new();
    cur.parse_string_into(&mut first)?;
    cur.expect_byte(b',')?;
    cur.parse_string_into(&mut second)?;
    if !cur.eat_byte(b']') {
        return Err(format!("{}: expected 2-element string array", label));
    }
    Ok((first, second))
}

fn parse_ipr_id_lists(bytes: &[u8], label: &str) -> Result<HashMap<String, Vec<String>>, String> {
    let mut cur = Cursor::new(bytes);
    let mut map = HashMap::new();
    cur.expect_byte(b'{')?;
    if cur.eat_byte(b'}') {
        ensure_eof(&mut cur, label)?;
        return Ok(map);
    }
    let mut key = String::new();
    let mut item = String::new();
    loop {
        cur.parse_string_into(&mut key)?;
        cur.expect_byte(b':')?;
        cur.expect_byte(b'[')?;
        let mut ids = Vec::new();
        if !cur.eat_byte(b']') {
            loop {
                cur.parse_string_into(&mut item)?;
                ids.push(item.clone());
                if cur.eat_byte(b',') {
                    continue;
                }
                cur.expect_byte(b']')?;
                break;
            }
        }
        map.insert(key.clone(), ids);
        if cur.eat_byte(b',') {
            continue;
        }
        cur.expect_byte(b'}')?;
        break;
    }
    ensure_eof(&mut cur, label)?;
    Ok(map)
}

pub fn parse_databases_json(bytes: &[u8]) -> Result<HashMap<String, String>, String> {
    parse_string_map(bytes, "databases.json")
}

pub fn parse_goterms_json(bytes: &[u8]) -> Result<(Option<String>, HashMap<String, GoTerm>), String> {
    let mut cur = Cursor::new(bytes);
    let mut version = None;
    let mut terms: Option<HashMap<String, GoTerm>> = None;

    cur.expect_byte(b'{')?;
    if cur.eat_byte(b'}') {
        return Err("goterms.json: missing required 'terms' object".to_string());
    }
    let mut key = String::new();
    let mut val = String::new();
    loop {
        cur.parse_string_into(&mut key)?;
        cur.expect_byte(b':')?;
        match key.as_str() {
            "version" => {
                if cur.parse_opt_string_into(&mut val)? {
                    version = Some(val.clone());
                } else {
                    version = None;
                }
            }
            "terms" => {
                let mut map = HashMap::new();
                cur.expect_byte(b'{')?;
                if !cur.eat_byte(b'}') {
                    let mut go_id = String::new();
                    loop {
                        cur.parse_string_into(&mut go_id)?;
                        cur.expect_byte(b':')?;
                        let (name, category_code) = parse_string_pair(&mut cur, "goterms.json")?;
                        map.insert(
                            go_id.clone(),
                            GoTerm {
                                name,
                                category_code,
                            },
                        );
                        if cur.eat_byte(b',') {
                            continue;
                        }
                        cur.expect_byte(b'}')?;
                        break;
                    }
                }
                terms = Some(map);
            }
            _ => cur.skip_value()?,
        }
        if cur.eat_byte(b',') {
            continue;
        }
        cur.expect_byte(b'}')?;
        break;
    }
    ensure_eof(&mut cur, "goterms.json")?;

    let terms = terms.ok_or_else(|| "goterms.json: missing required 'terms' object".to_string())?;
    Ok((version, terms))
}

pub fn parse_goterms_ipr_json(bytes: &[u8]) -> Result<HashMap<String, Vec<String>>, String> {
    parse_ipr_id_lists(bytes, "goterms.ipr.json")
}

pub fn parse_pathways_json(bytes: &[u8]) -> Result<HashMap<String, Pathway>, String> {
    let mut cur = Cursor::new(bytes);
    let mut map = HashMap::new();
    cur.expect_byte(b'{')?;
    if cur.eat_byte(b'}') {
        ensure_eof(&mut cur, "pathways.json")?;
        return Ok(map);
    }
    let mut pa_id = String::new();
    loop {
        cur.parse_string_into(&mut pa_id)?;
        cur.expect_byte(b':')?;
        let (db_code, name) = parse_string_pair(&mut cur, "pathways.json")?;
        map.insert(pa_id.clone(), Pathway { db_code, name });
        if cur.eat_byte(b',') {
            continue;
        }
        cur.expect_byte(b'}')?;
        break;
    }
    ensure_eof(&mut cur, "pathways.json")?;
    Ok(map)
}

pub fn parse_pathways_ipr_json(bytes: &[u8]) -> Result<HashMap<String, Vec<String>>, String> {
    parse_ipr_id_lists(bytes, "pathways.ipr.json")
}

impl XRefDb {
    pub fn empty() -> Self {
        Self {
            databases: HashMap::new(),
            go_version: None,
            go_terms: HashMap::new(),
            ipr_to_go: HashMap::new(),
            pathways: HashMap::new(),
            ipr_to_pathways: HashMap::new(),
        }
    }

    pub fn load_from_dir(interpro_dir: &Path) -> Result<Self, String> {
        Self::load_selective(interpro_dir, true, true, true)
    }

    pub fn load_selective(
        interpro_dir: &Path,
        need_go_terms: bool,
        need_pathways: bool,
        need_go_info: bool,
    ) -> Result<Self, String> {
        let read = |name: &str| -> Result<Vec<u8>, String> {
            let path = interpro_dir.join(name);
            fs::read(&path).map_err(|e| format!("failed to read {}: {}", path.display(), e))
        };

        let databases = parse_databases_json(&read("databases.json")?)?;
        let (go_version, go_terms) = if need_go_terms || need_go_info {
            parse_goterms_json(&read("goterms.json")?)?
        } else {
            (None, HashMap::new())
        };
        let ipr_to_go = if need_go_terms {
            parse_goterms_ipr_json(&read("goterms.ipr.json")?)?
        } else {
            HashMap::new()
        };
        let pathways = if need_pathways {
            parse_pathways_json(&read("pathways.json")?)?
        } else {
            HashMap::new()
        };
        let ipr_to_pathways = if need_pathways {
            parse_pathways_ipr_json(&read("pathways.ipr.json")?)?
        } else {
            HashMap::new()
        };

        Ok(Self {
            databases,
            go_version,
            go_terms,
            ipr_to_go,
            pathways,
            ipr_to_pathways,
        })
    }

    pub fn lookup(&self, accession: &str) -> Result<EntryXRefs, String> {
        let mut go_xrefs = Vec::new();
        if let Some(go_ids) = self.ipr_to_go.get(accession) {
            go_xrefs.reserve(go_ids.len());
            for go_id in go_ids {
                let term = self.go_terms.get(go_id).ok_or_else(|| {
                    format!(
                        "accession '{}' references missing GO term '{}'",
                        accession, go_id
                    )
                })?;
                let category = map_go_category(&term.category_code).map_err(|e| {
                    format!("accession '{}', GO term '{}': {}", accession, go_id, e)
                })?;
                go_xrefs.push(GoXRef {
                    name: term.name.clone(),
                    database_name: "GO",
                    category,
                    id: go_id.clone(),
                });
            }
        }

        let mut pathway_xrefs = Vec::new();
        if let Some(pa_ids) = self.ipr_to_pathways.get(accession) {
            pathway_xrefs.reserve(pa_ids.len());
            for pa_id in pa_ids {
                let pa = self.pathways.get(pa_id).ok_or_else(|| {
                    format!(
                        "accession '{}' references missing pathway '{}'",
                        accession, pa_id
                    )
                })?;
                let database_name = map_pathway_database(&pa.db_code).map_err(|e| {
                    format!("accession '{}', pathway '{}': {}", accession, pa_id, e)
                })?;
                pathway_xrefs.push(PathwayXRef {
                    name: pa.name.clone(),
                    database_name,
                    id: pa_id.clone(),
                });
            }
        }

        Ok(EntryXRefs {
            accession: accession.to_string(),
            go_xrefs,
            pathway_xrefs,
        })
    }
}

/// Formats resolved xrefs as a JSON array of `{accession, goXRefs, pathwayXRefs}` objects.
pub fn format_xrefs_json(entries: &[EntryXRefs]) -> String {
    let mut out = String::from("[");
    for (i, entry) in entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"accession\":");
        write_json_string(&mut out, &entry.accession);
        out.push_str(",\"goXRefs\":[");
        for (j, go) in entry.go_xrefs.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            out.push_str("{\"name\":");
            write_json_string(&mut out, &go.name);
            out.push_str(",\"databaseName\":");
            write_json_string(&mut out, go.database_name);
            out.push_str(",\"category\":");
            write_json_string(&mut out, go.category);
            out.push_str(",\"id\":");
            write_json_string(&mut out, &go.id);
            out.push('}');
        }
        out.push_str("],\"pathwayXRefs\":[");
        for (j, pa) in entry.pathway_xrefs.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            out.push_str("{\"name\":");
            write_json_string(&mut out, &pa.name);
            out.push_str(",\"databaseName\":");
            write_json_string(&mut out, pa.database_name);
            out.push_str(",\"id\":");
            write_json_string(&mut out, &pa.id);
            out.push('}');
        }
        out.push_str("]}");
    }
    out.push(']');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_db() -> XRefDb {
        let databases = parse_databases_json(br#"{"InterPro":"109.0","Pfam":"38.2"}"#).unwrap();
        let (go_version, go_terms) = parse_goterms_json(
            br#"{
                "version": "2026-05-22",
                "terms": {
                    "GO:0001": ["transport", "P"],
                    "GO:0002": ["membrane", "C"],
                    "GO:0003": ["kinase activity", "F"],
                    "GO:0003673": ["obsolete Gene_Ontology", "R"]
                }
            }"#,
        )
        .unwrap();
        let ipr_to_go = parse_goterms_ipr_json(
            br#"{
                "IPR000100": ["GO:0001", "GO:0002", "GO:0003"],
                "IPR000200": ["GO:0003673"],
                "IPR000300": ["GO:9999"]
            }"#,
        )
        .unwrap();
        let pathways = parse_pathways_json(
            br#"{
                "PWY-1": ["t", "MetaCyc path"],
                "UPA-1": ["w", "UniPathway path"],
                "map00010": ["k", "Glycolysis"],
                "R-HSA-1": ["r", "Reactome path"]
            }"#,
        )
        .unwrap();
        let ipr_to_pathways = parse_pathways_ipr_json(
            br#"{
                "IPR000100": ["PWY-1", "UPA-1", "map00010", "R-HSA-1"],
                "IPR000400": ["MISSING-1"]
            }"#,
        )
        .unwrap();

        XRefDb {
            databases,
            go_version,
            go_terms,
            ipr_to_go,
            pathways,
            ipr_to_pathways,
        }
    }

    #[test]
    fn maps_all_go_categories_and_pathway_databases() {
        let db = sample_db();
        assert_eq!(db.databases.get("InterPro").map(String::as_str), Some("109.0"));
        assert_eq!(db.go_version.as_deref(), Some("2026-05-22"));

        let res = db.lookup("IPR000100").unwrap();
        assert_eq!(res.accession, "IPR000100");
        assert_eq!(
            res.go_xrefs,
            vec![
                GoXRef {
                    name: "transport".to_string(),
                    database_name: "GO",
                    category: "BIOLOGICAL_PROCESS",
                    id: "GO:0001".to_string(),
                },
                GoXRef {
                    name: "membrane".to_string(),
                    database_name: "GO",
                    category: "CELLULAR_COMPONENT",
                    id: "GO:0002".to_string(),
                },
                GoXRef {
                    name: "kinase activity".to_string(),
                    database_name: "GO",
                    category: "MOLECULAR_FUNCTION",
                    id: "GO:0003".to_string(),
                },
            ]
        );
        assert_eq!(
            res.pathway_xrefs,
            vec![
                PathwayXRef {
                    name: "MetaCyc path".to_string(),
                    database_name: "MetaCyc",
                    id: "PWY-1".to_string(),
                },
                PathwayXRef {
                    name: "UniPathway path".to_string(),
                    database_name: "UniPathway",
                    id: "UPA-1".to_string(),
                },
                PathwayXRef {
                    name: "Glycolysis".to_string(),
                    database_name: "KEGG",
                    id: "map00010".to_string(),
                },
                PathwayXRef {
                    name: "Reactome path".to_string(),
                    database_name: "Reactome",
                    id: "R-HSA-1".to_string(),
                },
            ]
        );
    }

    #[test]
    fn missing_accession_returns_empty_lists() {
        let db = sample_db();
        let res = db.lookup("IPR999999").unwrap();
        assert_eq!(res.accession, "IPR999999");
        assert!(res.go_xrefs.is_empty());
        assert!(res.pathway_xrefs.is_empty());
        assert_eq!(
            format_xrefs_json(&[res]),
            r#"[{"accession":"IPR999999","goXRefs":[],"pathwayXRefs":[]}]"#
        );
    }

    #[test]
    fn unknown_codes_and_dangling_refs_error_when_referenced() {
        let db = sample_db();
        assert!(db.lookup("IPR000200").unwrap_err().contains("unknown GO category code 'R'"));
        assert!(db.lookup("IPR000300").unwrap_err().contains("missing GO term 'GO:9999'"));
        assert!(db.lookup("IPR000400").unwrap_err().contains("missing pathway 'MISSING-1'"));
        assert!(map_pathway_database("x").unwrap_err().contains("unknown pathway database code 'x'"));
    }

    #[test]
    fn format_xrefs_json_escapes_strings() {
        let entries = vec![EntryXRefs {
            accession: "IPR000001".to_string(),
            go_xrefs: vec![GoXRef {
                name: "a \"quoted\"\nname".to_string(),
                database_name: "GO",
                category: "MOLECULAR_FUNCTION",
                id: "GO:0000001".to_string(),
            }],
            pathway_xrefs: Vec::new(),
        }];
        assert_eq!(
            format_xrefs_json(&entries),
            r#"[{"accession":"IPR000001","goXRefs":[{"name":"a \"quoted\"\nname","databaseName":"GO","category":"MOLECULAR_FUNCTION","id":"GO:0000001"}],"pathwayXRefs":[]}]"#
        );
    }
}
