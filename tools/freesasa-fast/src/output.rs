//! Output formatters compatible with FreeSASA 2.2.1 (`log`, `res`, `seq`, `pdb`, `rsa`, `json`)
//! plus a compact `tsv` summary format for multi-PDB batch runs.

use crate::classifier::ClassifierKind;
use crate::pdb::Structure;
use crate::sasa::{Algorithm, Parameters, SasaResult};
use std::collections::BTreeMap;
use std::fmt::Write as FmtWrite;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    Log,
    Res,
    Seq,
    Pdb,
    Rsa,
    Json,
    Tsv,
}

impl OutputFormat {
    pub fn from_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "log" => Some(OutputFormat::Log),
            "res" => Some(OutputFormat::Res),
            "seq" => Some(OutputFormat::Seq),
            "pdb" => Some(OutputFormat::Pdb),
            "rsa" => Some(OutputFormat::Rsa),
            "json" => Some(OutputFormat::Json),
            "tsv" => Some(OutputFormat::Tsv),
            _ => None,
        }
    }
}

pub fn format_result(
    format: OutputFormat,
    structure: &Structure,
    result: &SasaResult,
    params: &Parameters,
    classifier: ClassifierKind,
    json_include_atoms: bool,
) -> String {
    match format {
        OutputFormat::Log => format_log(structure, result, params, classifier),
        OutputFormat::Res => format_res(result),
        OutputFormat::Seq => format_seq(result),
        OutputFormat::Pdb => format_pdb(structure, result),
        OutputFormat::Rsa => format_rsa(structure, result, params),
        OutputFormat::Json => {
            format_json(structure, result, params, classifier, json_include_atoms)
        }
        OutputFormat::Tsv => format_tsv_row(structure, result),
    }
}

pub fn format_tsv_header() -> &'static str {
    "structure\tmodel\tn_atoms\tn_residues\ttotal\tpolar\tapolar\tunknown\tmainchain\tsidechain\n"
}

pub fn format_tsv_row(structure: &Structure, result: &SasaResult) -> String {
    format!(
        "{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\n",
        structure.label,
        structure.model,
        structure.n_atoms(),
        structure.residues.len(),
        result.classes.total,
        result.classes.polar,
        result.classes.apolar,
        result.classes.unknown,
        result.classes.main_chain,
        result.classes.side_chain,
    )
}

fn format_log(
    structure: &Structure,
    result: &SasaResult,
    params: &Parameters,
    classifier: ClassifierKind,
) -> String {
    let mut s = String::with_capacity(512);
    let _ = writeln!(s, "PARAMETERS");
    let _ = writeln!(s, "algorithm    : {}", params.algorithm.name());
    let _ = writeln!(s, "probe-radius : {:.3}", params.probe_radius);
    let _ = writeln!(s, "threads      : {}", params.n_threads);
    match params.algorithm {
        Algorithm::LeeRichards => {
            let _ = writeln!(s, "slices       : {}", params.n_slices);
        }
        Algorithm::ShrakeRupley => {
            let _ = writeln!(s, "testpoints   : {}", params.n_points);
        }
    }
    let _ = writeln!(s, "classifier   : {}", classifier.name());
    let _ = writeln!(s);
    let _ = writeln!(s, "INPUT");
    let _ = writeln!(s, "source : {}", structure.label);
    let chains: String = structure.chains.iter().map(|&c| c as char).collect();
    let _ = writeln!(s, "chains : {}", chains);
    let _ = writeln!(s, "model  : {}", structure.model);
    let _ = writeln!(s, "atoms  : {}", structure.n_atoms());
    let _ = writeln!(s);
    let _ = writeln!(s, "RESULTS (A^2)");
    let _ = writeln!(s, "Total   : {:10.2}", result.classes.total);
    let _ = writeln!(s, "Apolar  : {:10.2}", result.classes.apolar);
    let _ = writeln!(s, "Polar   : {:10.2}", result.classes.polar);
    if result.classes.unknown > 0.0 {
        let _ = writeln!(s, "Unknown : {:10.2}", result.classes.unknown);
    }
    let _ = writeln!(s, "Main    : {:10.2}", result.classes.main_chain);
    let _ = writeln!(s, "Side    : {:10.2}", result.classes.side_chain);
    for ch in &result.chains {
        let _ = writeln!(s, "CHAIN {} : {:10.2}", ch.chain as char, ch.total);
    }
    s
}

fn format_res(result: &SasaResult) -> String {
    let mut totals: BTreeMap<String, f64> = BTreeMap::new();
    for r in &result.residues {
        let key = std::str::from_utf8(&r.res_name)
            .unwrap_or("UNK")
            .trim()
            .to_string();
        *totals.entry(key).or_insert(0.0) += r.total;
    }
    let mut s = String::with_capacity(totals.len() * 24 + 32);
    let _ = writeln!(s, "# Residue types");
    for (res, area) in totals {
        let _ = writeln!(s, "RES {:3} : {:10.2}", res, area);
    }
    s
}

fn format_seq(result: &SasaResult) -> String {
    let mut s = String::with_capacity(result.residues.len() * 32 + 32);
    let _ = writeln!(s, "# Residues");
    for r in &result.residues {
        let rn = std::str::from_utf8(&r.res_name).unwrap_or("UNK");
        let num = std::str::from_utf8(&r.res_num).unwrap_or("    0");
        let _ = writeln!(s, "SEQ {} {} {} : {:7.2}", r.chain as char, num, rn, r.total);
    }
    s
}

fn format_pdb(structure: &Structure, result: &SasaResult) -> String {
    let mut s = String::with_capacity(structure.n_atoms() * 82 + 256);
    let _ = writeln!(
        s,
        "REMARK 999 This PDB file was generated by freesasa-fast (FreeSASA 2.2.1 compatible)."
    );
    let _ = writeln!(
        s,
        "REMARK 999 In the ATOM records temperature factors have been"
    );
    let _ = writeln!(
        s,
        "REMARK 999 replaced by the SASA of the atom, and the occupancy"
    );
    let _ = writeln!(
        s,
        "REMARK 999 by the radius used in the calculation."
    );
    let _ = writeln!(s, "MODEL     {:4}", structure.model);
    for i in 0..structure.n_atoms() {
        let m = &structure.atoms[i];
        let rec = if m.is_hetatm { "HETATM" } else { "ATOM  " };
        let _ = writeln!(
            s,
            "{}{:5} {}{}{} {}{}   {:8.3}{:8.3}{:8.3}{:6.2}{:6.2}          {}",
            rec,
            m.serial,
            m.atom_name_str(),
            m.altloc as char,
            m.res_name_str(),
            m.chain_char(),
            m.res_num_str(),
            structure.x[i],
            structure.y[i],
            structure.z[i],
            structure.radius[i],
            result.atom_areas[i],
            m.element_str(),
        );
    }
    let _ = writeln!(s, "ENDMDL");
    s
}

fn fmt_rsa_pct(rel: Option<f64>) -> String {
    match rel {
        Some(v) if v.is_finite() => format!("{:5.1}", v * 100.0),
        _ => "  N/A".to_string(),
    }
}

fn format_rsa(structure: &Structure, result: &SasaResult, params: &Parameters) -> String {
    let mut s = String::with_capacity(result.residues.len() * 84 + 512);
    let _ = writeln!(s, "REM  FreeSASA-fast (FreeSASA 2.2.1 compatible)");
    let _ = writeln!(
        s,
        "REM  Absolute and relative SASAs for {}",
        structure.label
    );
    let _ = writeln!(
        s,
        "REM  Algorithm: {}, probe radius: {:.2}",
        params.algorithm.name(),
        params.probe_radius
    );
    let _ = writeln!(
        s,
        "REM                All-atoms   Total-Side   Main-Chain    Non-polar    All polar"
    );
    let _ = writeln!(
        s,
        "REM                ABS   REL    ABS   REL    ABS   REL    ABS   REL    ABS   REL"
    );
    for r in &result.residues {
        let rn = std::str::from_utf8(&r.res_name).unwrap_or("UNK");
        let num = std::str::from_utf8(&r.res_num).unwrap_or("    0");
        let _ = writeln!(
            s,
            "RES {} {}{} {:6.2} {} {:6.2} {} {:6.2} {} {:6.2} {} {:6.2} {}",
            rn,
            r.chain as char,
            num,
            r.total,
            fmt_rsa_pct(r.rel_total),
            r.side_chain,
            fmt_rsa_pct(r.rel_side_chain),
            r.main_chain,
            fmt_rsa_pct(r.rel_main_chain),
            r.apolar,
            fmt_rsa_pct(r.rel_apolar),
            r.polar,
            fmt_rsa_pct(r.rel_polar),
        );
    }
    let _ = writeln!(s, "END  Absolute sums over single chains surface");
    for (idx, ch) in result.chains.iter().enumerate() {
        let mut main_c = 0.0;
        let mut side_c = 0.0;
        for r in &result.residues {
            if r.chain == ch.chain {
                main_c += r.main_chain;
                side_c += r.side_chain;
            }
        }
        let _ = writeln!(
            s,
            "CHAIN {:2} {} {:9.1}    {:9.1}    {:9.1}    {:9.1}    {:9.1}",
            idx + 1,
            ch.chain as char,
            ch.total,
            side_c,
            main_c,
            ch.apolar,
            ch.polar
        );
    }
    let _ = writeln!(s, "END  Absolute sums over all chains");
    let _ = writeln!(
        s,
        "TOTAL      {:9.1}    {:9.1}    {:9.1}    {:9.1}    {:9.1}",
        result.classes.total,
        result.classes.side_chain,
        result.classes.main_chain,
        result.classes.apolar,
        result.classes.polar
    );
    s
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn format_json(
    structure: &Structure,
    result: &SasaResult,
    params: &Parameters,
    classifier: ClassifierKind,
    include_atoms: bool,
) -> String {
    let mut s = String::with_capacity(1024 + result.residues.len() * 140);
    let _ = writeln!(s, "{{");
    let _ = writeln!(s, "  \"source\": \"{}\",", json_escape(&structure.label));
    let _ = writeln!(s, "  \"model\": {},", structure.model);
    let _ = writeln!(s, "  \"parameters\": {{");
    let _ = writeln!(s, "    \"algorithm\": \"{}\",", params.algorithm.name());
    let _ = writeln!(s, "    \"probe-radius\": {:.6},", params.probe_radius);
    let _ = writeln!(s, "    \"n-slices\": {},", params.n_slices);
    let _ = writeln!(s, "    \"n-points\": {},", params.n_points);
    let _ = writeln!(s, "    \"classifier\": \"{}\"", classifier.name());
    let _ = writeln!(s, "  }},");
    let _ = writeln!(s, "  \"area\": {{");
    let _ = writeln!(s, "    \"total\": {:.6},", result.classes.total);
    let _ = writeln!(s, "    \"polar\": {:.6},", result.classes.polar);
    let _ = writeln!(s, "    \"apolar\": {:.6},", result.classes.apolar);
    let _ = writeln!(s, "    \"unknown\": {:.6},", result.classes.unknown);
    let _ = writeln!(s, "    \"main-chain\": {:.6},", result.classes.main_chain);
    let _ = writeln!(s, "    \"side-chain\": {:.6}", result.classes.side_chain);
    let _ = writeln!(s, "  }},");
    let _ = writeln!(s, "  \"chains\": [");
    for (idx, ch) in result.chains.iter().enumerate() {
        let comma = if idx + 1 < result.chains.len() { "," } else { "" };
        let _ = writeln!(
            s,
            "    {{\"label\": \"{}\", \"total\": {:.6}, \"polar\": {:.6}, \"apolar\": {:.6}}}{}",
            ch.chain as char, ch.total, ch.polar, ch.apolar, comma
        );
    }
    let _ = writeln!(s, "  ],");
    let _ = writeln!(s, "  \"residues\": [");
    for (idx, r) in result.residues.iter().enumerate() {
        let comma = if idx + 1 < result.residues.len() { "," } else { "" };
        let rn = std::str::from_utf8(&r.res_name).unwrap_or("UNK").trim();
        let num = std::str::from_utf8(&r.res_num).unwrap_or("0").trim();
        let _ = writeln!(
            s,
            "    {{\"chain\": \"{}\", \"number\": \"{}\", \"name\": \"{}\", \"total\": {:.6}, \"polar\": {:.6}, \"apolar\": {:.6}, \"main-chain\": {:.6}, \"side-chain\": {:.6}}}{}",
            r.chain as char,
            json_escape(num),
            json_escape(rn),
            r.total,
            r.polar,
            r.apolar,
            r.main_chain,
            r.side_chain,
            comma
        );
    }
    let _ = write!(s, "  ]");
    if include_atoms {
        let _ = writeln!(s, ",");
        let _ = writeln!(s, "  \"atoms\": [");
        for (idx, &area) in result.atom_areas.iter().enumerate() {
            let m = &structure.atoms[idx];
            let comma = if idx + 1 < result.atom_areas.len() { "," } else { "" };
            let _ = writeln!(
                s,
                "    {{\"serial\": {}, \"name\": \"{}\", \"resname\": \"{}\", \"chain\": \"{}\", \"resnum\": \"{}\", \"radius\": {:.4}, \"class\": \"{}\", \"area\": {:.6}}}{}",
                m.serial,
                json_escape(m.atom_name_str().trim()),
                json_escape(m.res_name_str().trim()),
                m.chain_char(),
                json_escape(m.res_num_str().trim()),
                structure.radius[idx],
                m.class.as_str(),
                area,
                comma
            );
        }
        let _ = writeln!(s, "  ]");
    } else {
        let _ = writeln!(s);
    }
    let _ = writeln!(s, "}}");
    s
}
