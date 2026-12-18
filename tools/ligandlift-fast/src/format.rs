use std::io::{self, Write};

pub const ROW_COLUMNS: [&str; 21] = [
    "pdb", "receptor_chain", "resolution", "site", "ccd", "ligand_chain", "ligand_serial",
    "site_residues_pdb", "site_residues_renum", "catalytic_pdb", "catalytic_renum", "ec", "go",
    "affinity_manual", "affinity_moad", "affinity_pdbbind", "affinity_bindingdb",
    "uniprot", "pubmed", "ligand_resseq", "sequence",
];

pub const LIGAND_COLUMNS: [&str; 9] = [
    "ccd", "formula", "inchi", "inchikey", "smiles", "name", "chembl", "drugbank", "zinc",
];

pub const ASSEMBLY_HEADER: &str =
    "pdb\tassembly_id\tccd\tdonor_key\tligand_auth_asym_id\tligand_author_residues\tligand_instance\treceptors\tn_chains\tevidence_class\tsingle_chain_author_jaccard\n";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputFormat {
    Tsv,
    Json,
}

pub fn write_json_str<W: Write>(w: &mut W, s: &str) -> io::Result<()> {
    w.write_all(b"\"")?;
    let bytes = s.as_bytes();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let esc: Option<&[u8]> = match b {
            b'"' => Some(b"\\\""),
            b'\\' => Some(b"\\\\"),
            b'\x08' => Some(b"\\b"),
            b'\x0c' => Some(b"\\f"),
            b'\n' => Some(b"\\n"),
            b'\r' => Some(b"\\r"),
            b'\t' => Some(b"\\t"),
            0x00..=0x1f => None,
            _ => continue,
        };
        if i > start {
            w.write_all(&bytes[start..i])?;
        }
        if let Some(e) = esc {
            w.write_all(e)?;
        } else {
            write!(w, "\\u{:04x}", b)?;
        }
        start = i + 1;
    }
    if start < bytes.len() {
        w.write_all(&bytes[start..])?;
    }
    w.write_all(b"\"")
}

pub fn emit_row_json<W: Write>(w: &mut W, text20: &str, seq: &str) -> io::Result<()> {
    w.write_all(b" {\n")?;
    let mut it = text20.split('\t');
    for i in 0..20 {
        let val = it.next().unwrap_or("");
        w.write_all(b"  ")?;
        write_json_str(w, ROW_COLUMNS[i])?;
        w.write_all(b": ")?;
        write_json_str(w, val)?;
        w.write_all(b",\n")?;
    }
    w.write_all(b"  \"sequence\": ")?;
    write_json_str(w, seq)?;
    w.write_all(b"\n }")
}

pub fn emit_ligand_json<W: Write>(w: &mut W, fields9: &[&str; 9]) -> io::Result<()> {
    w.write_all(b" {\n")?;
    for i in 0..9 {
        w.write_all(b"  ")?;
        write_json_str(w, LIGAND_COLUMNS[i])?;
        w.write_all(b": ")?;
        write_json_str(w, fields9[i])?;
        if i + 1 < 9 {
            w.write_all(b",\n")?;
        } else {
            w.write_all(b"\n")?;
        }
    }
    w.write_all(b" }")
}
