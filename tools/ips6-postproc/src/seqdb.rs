use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const NUCLEIC_ALPHABET: &[u8] = b"ACGTURYMKSWHBVDN.";
const PROTEIN_ALPHABET: &[u8] = b"ACDEFGHIKLMNPQRSTVWYUOXBZJ";

const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS PROTEIN_SEQUENCE (
    md5          VARCHAR NOT NULL PRIMARY KEY,
    sequence     TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS PROTEIN (
    md5          VARCHAR NOT NULL,
    id           VARCHAR NOT NULL,
    description  VARCHAR NOT NULL,
    PRIMARY KEY (md5, id, description)
    FOREIGN KEY (md5) REFERENCES PROTEIN_SEQUENCE(md5)
);
CREATE TABLE IF NOT EXISTS NUCLEOTIDE_SEQUENCE (
    md5          VARCHAR NOT NULL PRIMARY KEY,
    sequence     TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS NUCLEOTIDE (
    md5          VARCHAR NOT NULL,
    id           VARCHAR NOT NULL,
    description  VARCHAR NOT NULL,
    PRIMARY KEY (md5, id, description),
    FOREIGN KEY (md5) REFERENCES NUCLEOTIDE_SEQUENCE(md5)
);
CREATE INDEX IF NOT EXISTS idx_nucleotide_id ON NUCLEOTIDE(id);
CREATE TABLE IF NOT EXISTS PROTEIN_TO_NUCLEOTIDE (
    protein_md5  VARCHAR NOT NULL,
    nt_md5       VARCHAR NOT NULL,
    PRIMARY KEY (protein_md5, nt_md5)
    FOREIGN KEY (protein_md5) REFERENCES PROTEIN(md5),
    FOREIGN KEY (nt_md5) REFERENCES NUCLEOTIDE(md5)
);
"#;

const MD5_S: [u32; 64] = [
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9,
    14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10, 15,
    21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
];

const MD5_K: [u32; 64] = [
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
    0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
    0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
    0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
    0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
];

#[derive(Debug, Clone, Default)]
pub struct LoadSequencesOptions {
    pub is_nucleic: bool,
    pub is_translated: bool,
    pub validate: bool,
    pub split_dir: Option<PathBuf>,
    pub batch_size: Option<usize>,
}

#[derive(Debug, Clone, Default)]
pub struct LoadSequencesStats {
    pub records: usize,
    pub unique_sequences: usize,
    pub p2n_links: usize,
    pub split_files: usize,
}

/// Pure-std RFC 1321 MD5 digest formatted as 32 uppercase hex characters.
pub fn md5_upper_hex(input: &[u8]) -> String {
    let mut a0: u32 = 0x67452301;
    let mut b0: u32 = 0xefcdab89;
    let mut c0: u32 = 0x98badcfe;
    let mut d0: u32 = 0x10325476;

    let bit_len = (input.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(input.len() + 72);
    padded.extend_from_slice(input);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_le_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut m = [0u32; 16];
        for (slot, word) in m.iter_mut().zip(chunk.chunks_exact(4)) {
            *slot = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
        }

        let mut a = a0;
        let mut b = b0;
        let mut c = c0;
        let mut d = d0;

        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | ((!b) & d), i),
                16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | (!d)), (7 * i) % 16),
            };
            let temp = d;
            d = c;
            c = b;
            let sum = a.wrapping_add(f).wrapping_add(MD5_K[i]).wrapping_add(m[g]);
            b = b.wrapping_add(sum.rotate_left(MD5_S[i]));
            a = temp;
        }

        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }

    let mut digest = [0u8; 16];
    digest[0..4].copy_from_slice(&a0.to_le_bytes());
    digest[4..8].copy_from_slice(&b0.to_le_bytes());
    digest[8..12].copy_from_slice(&c0.to_le_bytes());
    digest[12..16].copy_from_slice(&d0.to_le_bytes());

    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(32);
    for byte in digest {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

/// Validates FASTA characters identically to `uk.ac.ebi.interpro.FastaFile.validate`.
/// Returns `Ok(Some(seq_id))` on the first sequence containing an illegal character,
/// or `Ok(None)` when all sequence lines match the alphabet.
pub fn validate_fasta_alphabet(
    fasta_path: &Path,
    is_nucleic: bool,
) -> Result<Option<String>, String> {
    let allowed = if is_nucleic {
        NUCLEIC_ALPHABET
    } else {
        PROTEIN_ALPHABET
    };
    let file = File::open(fasta_path)
        .map_err(|e| format!("failed to open {}: {}", fasta_path.display(), e))?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut line = String::new();
    let mut seq_id = String::new();

    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("failed to read {}: {}", fasta_path.display(), e))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if let Some(rest) = trimmed.strip_prefix('>') {
            seq_id.clear();
            seq_id.push_str(rest.trim());
        } else if !first_invalid_byte_ok(trimmed.as_bytes(), allowed) {
            return Ok(Some(seq_id));
        }
    }
    Ok(None)
}

#[inline]
fn first_invalid_byte_ok(bytes: &[u8], allowed: &[u8]) -> bool {
    for &b in bytes {
        if b.is_ascii_whitespace() {
            continue;
        }
        if !allowed.contains(&b.to_ascii_uppercase()) {
            return false;
        }
    }
    true
}

fn split_header(header: &str) -> (&str, &str) {
    let mut parts = header.splitn(2, |c: char| c.is_whitespace());
    let id = parts.next().unwrap_or("");
    let description = parts.next().unwrap_or("").trim_start();
    (id, description)
}

fn parse_esl_source_id(description: &str) -> Option<&str> {
    let rest = description.strip_prefix("source=")?;
    let idx = rest.find("coords=")?;
    let before = &rest[..idx];
    if before.ends_with(|c: char| c.is_whitespace()) {
        Some(before.trim_end())
    } else {
        None
    }
}

fn write_sql_quoted<W: Write>(w: &mut W, s: &str) -> Result<(), String> {
    if s.as_bytes().contains(&0) {
        return Err("input contains embedded NUL byte, unsupported by sqlite3 CLI".to_string());
    }
    w.write_all(b"'").map_err(|e| e.to_string())?;
    let mut first = true;
    for seg in s.split('\'') {
        if !first {
            w.write_all(b"''").map_err(|e| e.to_string())?;
        }
        first = false;
        w.write_all(seg.as_bytes()).map_err(|e| e.to_string())?;
    }
    w.write_all(b"'").map_err(|e| e.to_string())?;
    Ok(())
}

fn temp_db_path(out_db: &Path) -> PathBuf {
    let parent = out_db
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = out_db
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("sequences.db");
    parent.join(format!(".{}.tmp.{}", file_name, std::process::id()))
}

fn cleanup_sqlite_sidecars(path: &Path) {
    let base = path.as_os_str().to_string_lossy();
    for suffix in ["", "-wal", "-shm", "-journal"] {
        let _ = fs::remove_file(format!("{}{}", base, suffix));
    }
}

fn write_fasta_batch(
    output_dir: &Path,
    file_index: usize,
    batch: &[(&str, &str)],
) -> Result<(), String> {
    let path = output_dir.join(format!("input.{}.fasta", file_index));
    let file = File::create(&path)
        .map_err(|e| format!("failed to create {}: {}", path.display(), e))?;
    let mut writer = BufWriter::with_capacity(64 * 1024, file);
    for (md5, seq) in batch {
        writer.write_all(b">").map_err(|e| e.to_string())?;
        writer.write_all(md5.as_bytes()).map_err(|e| e.to_string())?;
        writer.write_all(b"\n").map_err(|e| e.to_string())?;
        for chunk in seq.as_bytes().chunks(60) {
            writer.write_all(chunk).map_err(|e| e.to_string())?;
            writer.write_all(b"\n").map_err(|e| e.to_string())?;
        }
    }
    writer.flush().map_err(|e| e.to_string())?;
    Ok(())
}

fn split_fasta_from_map(
    sequences: &BTreeMap<String, String>,
    output_dir: &Path,
    max_per_file: usize,
) -> Result<usize, String> {
    fs::create_dir_all(output_dir)
        .map_err(|e| format!("failed to create {}: {}", output_dir.display(), e))?;
    let mut file_index = 1usize;
    let mut batch: Vec<(&str, &str)> = Vec::with_capacity(max_per_file);
    let mut current_md5: Option<&str> = None;

    for (md5, seq) in sequences {
        if let Some(prev) = current_md5 {
            if prev != md5.as_str() && batch.len() >= max_per_file {
                write_fasta_batch(output_dir, file_index, &batch)?;
                file_index += 1;
                batch.clear();
            }
        }
        batch.push((md5.as_str(), seq.as_str()));
        current_md5 = Some(md5.as_str());
    }

    if !batch.is_empty() {
        write_fasta_batch(output_dir, file_index, &batch)?;
        Ok(file_index)
    } else {
        Ok(file_index - 1)
    }
}

fn split_fasta_from_db_nucleic(
    db_path: &Path,
    output_dir: &Path,
    max_per_file: usize,
) -> Result<usize, String> {
    fs::create_dir_all(output_dir)
        .map_err(|e| format!("failed to create {}: {}", output_dir.display(), e))?;
    let query = "SELECT P2N.nt_md5, S.md5, S.sequence \
        FROM PROTEIN_SEQUENCE AS S \
        INNER JOIN PROTEIN AS P ON S.md5 = P.md5 \
        INNER JOIN PROTEIN_TO_NUCLEOTIDE AS P2N ON P.md5 = P2N.protein_md5 \
        ORDER BY P2N.nt_md5;";
    let output = Command::new("sqlite3")
        .arg("-readonly")
        .arg("-separator")
        .arg("\t")
        .arg(db_path)
        .arg(query)
        .output()
        .map_err(|e| format!("failed to run sqlite3 for split-fasta: {}", e))?;
    if !output.status.success() {
        return Err(format!(
            "sqlite3 split-fasta failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }

    let mut file_index = 1usize;
    let mut batch: Vec<(String, String)> = Vec::new();
    let mut current_nt_md5: Option<String> = None;
    let mut seen_protein_md5s: HashSet<String> = HashSet::new();

    let text = String::from_utf8_lossy(&output.stdout);
    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        let mut cols = line.splitn(3, '\t');
        let nt_md5 = match cols.next() {
            Some(v) => v,
            None => continue,
        };
        let prot_md5 = match cols.next() {
            Some(v) => v,
            None => continue,
        };
        let seq = match cols.next() {
            Some(v) => v,
            None => continue,
        };

        if let Some(ref prev) = current_nt_md5 {
            if prev.as_str() != nt_md5 && batch.len() >= max_per_file {
                let refs: Vec<(&str, &str)> = batch
                    .iter()
                    .map(|(m, s)| (m.as_str(), s.as_str()))
                    .collect();
                write_fasta_batch(output_dir, file_index, &refs)?;
                file_index += 1;
                batch.clear();
                seen_protein_md5s.clear();
            }
        }
        if seen_protein_md5s.insert(prot_md5.to_string()) {
            batch.push((prot_md5.to_string(), seq.to_string()));
        }
        current_nt_md5 = Some(nt_md5.to_string());
    }

    if !batch.is_empty() {
        let refs: Vec<(&str, &str)> = batch
            .iter()
            .map(|(m, s)| (m.as_str(), s.as_str()))
            .collect();
        write_fasta_batch(output_dir, file_index, &refs)?;
        Ok(file_index)
    } else {
        Ok(file_index - 1)
    }
}

fn fetch_nucleotide_md5s(db_path: &Path, ids: &[String]) -> Result<Vec<(String, String)>, String> {
    let mut out = Vec::new();
    for chunk in ids.chunks(100) {
        let mut sql = String::from("SELECT id, md5 FROM NUCLEOTIDE WHERE id IN (");
        for (i, id) in chunk.iter().enumerate() {
            if i > 0 {
                sql.push(',');
            }
            let mut buf = Vec::new();
            write_sql_quoted(&mut buf, id)?;
            sql.push_str(&String::from_utf8(buf).map_err(|e| e.to_string())?);
        }
        sql.push_str(");");
        let output = Command::new("sqlite3")
            .arg("-readonly")
            .arg("-separator")
            .arg("\t")
            .arg(db_path)
            .arg(&sql)
            .output()
            .map_err(|e| format!("failed to run sqlite3 for nucleotide lookup: {}", e))?;
        if !output.status.success() {
            return Err(format!(
                "sqlite3 nucleotide lookup failed: {}",
                String::from_utf8_lossy(&output.stderr)
            ));
        }
        for line in String::from_utf8_lossy(&output.stdout).lines() {
            if let Some((nt_id, nt_md5)) = line.split_once('\t') {
                out.push((nt_id.to_string(), nt_md5.to_string()));
            }
        }
    }
    Ok(out)
}

pub fn load_sequences(
    fasta_path: &Path,
    out_db: &Path,
    opts: &LoadSequencesOptions,
) -> Result<LoadSequencesStats, String> {
    if let Some(parent) = out_db.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {}", parent.display(), e))?;
        }
    }

    let tmp_db = temp_db_path(out_db);
    cleanup_sqlite_sidecars(&tmp_db);
    if opts.is_translated && out_db.exists() {
        fs::copy(out_db, &tmp_db).map_err(|e| {
            format!(
                "failed to copy existing DB {} to {}: {}",
                out_db.display(),
                tmp_db.display(),
                e
            )
        })?;
    }

    let table = if opts.is_nucleic {
        "NUCLEOTIDE"
    } else {
        "PROTEIN"
    };
    let seq_table = if opts.is_nucleic {
        "NUCLEOTIDE_SEQUENCE"
    } else {
        "PROTEIN_SEQUENCE"
    };

    let mut child = Command::new("sqlite3")
        .arg("-bail")
        .arg(&tmp_db)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn sqlite3: {}", e))?;

    let mut records = 0usize;
    let mut unique_seqs: BTreeMap<String, String> = BTreeMap::new();
    let mut nt_sequences: HashMap<String, BTreeSet<String>> = HashMap::new();
    let keep_in_memory_seqs = opts.split_dir.is_some() && !opts.is_nucleic && !opts.is_translated;

    let write_res = (|| -> Result<(), String> {
        let stdin = child
            .stdin
            .as_mut()
            .ok_or_else(|| "failed to open sqlite3 stdin".to_string())?;
        let mut sql = BufWriter::with_capacity(128 * 1024, stdin);
        sql.write_all(b"PRAGMA synchronous = OFF;\nPRAGMA journal_mode = MEMORY;\n")
            .map_err(|e| e.to_string())?;
        sql.write_all(SCHEMA_SQL.as_bytes())
            .map_err(|e| e.to_string())?;
        sql.write_all(b"BEGIN IMMEDIATE;\n")
            .map_err(|e| e.to_string())?;

        let file = File::open(fasta_path)
            .map_err(|e| format!("failed to open {}: {}", fasta_path.display(), e))?;
        let mut reader = BufReader::with_capacity(64 * 1024, file);
        let allowed = if opts.is_nucleic {
            NUCLEIC_ALPHABET
        } else {
            PROTEIN_ALPHABET
        };

        let mut line = String::new();
        let mut current_header: Option<String> = None;
        let mut current_seq = String::new();
        let mut upper_buf = Vec::new();
        let mut seen_md5s: HashSet<String> = HashSet::new();

        let mut flush_record = |header: &str, seq: &str| -> Result<(), String> {
            if header.is_empty() {
                return Ok(());
            }
            let (id, description) = split_header(header);
            upper_buf.clear();
            upper_buf.extend(seq.bytes().map(|b| b.to_ascii_uppercase()));
            let md5 = md5_upper_hex(&upper_buf);

            let is_new = if keep_in_memory_seqs {
                !unique_seqs.contains_key(&md5)
            } else {
                seen_md5s.insert(md5.clone())
            };

            if is_new {
                sql.write_all(b"INSERT OR IGNORE INTO ")
                    .map_err(|e| e.to_string())?;
                sql.write_all(seq_table.as_bytes())
                    .map_err(|e| e.to_string())?;
                sql.write_all(b" (md5, sequence) VALUES (")
                    .map_err(|e| e.to_string())?;
                write_sql_quoted(&mut sql, &md5)?;
                sql.write_all(b", ").map_err(|e| e.to_string())?;
                write_sql_quoted(&mut sql, seq)?;
                sql.write_all(b");\n").map_err(|e| e.to_string())?;
            }

            sql.write_all(b"INSERT OR IGNORE INTO ")
                .map_err(|e| e.to_string())?;
            sql.write_all(table.as_bytes()).map_err(|e| e.to_string())?;
            sql.write_all(b" (md5, id, description) VALUES (")
                .map_err(|e| e.to_string())?;
            write_sql_quoted(&mut sql, &md5)?;
            sql.write_all(b", ").map_err(|e| e.to_string())?;
            write_sql_quoted(&mut sql, id)?;
            sql.write_all(b", ").map_err(|e| e.to_string())?;
            write_sql_quoted(&mut sql, description)?;
            sql.write_all(b");\n").map_err(|e| e.to_string())?;

            if opts.is_translated {
                let source_id = parse_esl_source_id(description).ok_or_else(|| {
                    format!("invalid esl-translate FASTA header: {}", description)
                })?;
                nt_sequences
                    .entry(source_id.to_string())
                    .or_default()
                    .insert(md5.clone());
            }

            if is_new && keep_in_memory_seqs {
                unique_seqs.insert(md5, seq.to_string());
            }

            records += 1;
            Ok(())
        };

        loop {
            line.clear();
            let n = reader
                .read_line(&mut line)
                .map_err(|e| format!("failed to read {}: {}", fasta_path.display(), e))?;
            if n == 0 {
                break;
            }
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix('>') {
                if let Some(prev_header) = current_header.take() {
                    flush_record(&prev_header, &current_seq)?;
                }
                current_header = Some(rest.trim().to_string());
                current_seq.clear();
            } else {
                if opts.validate && !first_invalid_byte_ok(trimmed.as_bytes(), allowed) {
                    let bad_id = current_header.as_deref().unwrap_or("");
                    return Err(format!(
                        "invalid character(s) found in input FASTA sequence '{}'",
                        bad_id
                    ));
                }
                current_seq.push_str(trimmed);
            }
        }
        if let Some(prev_header) = current_header.take() {
            flush_record(&prev_header, &current_seq)?;
        }

        sql.write_all(b"COMMIT;\n").map_err(|e| e.to_string())?;
        sql.flush().map_err(|e| e.to_string())?;
        Ok(())
    })();

    drop(child.stdin.take());
    let output = child
        .wait_with_output()
        .map_err(|e| format!("failed waiting for sqlite3: {}", e))?;

    if let Err(err) = write_res {
        cleanup_sqlite_sidecars(&tmp_db);
        return Err(err);
    }
    if !output.status.success() {
        cleanup_sqlite_sidecars(&tmp_db);
        return Err(format!(
            "sqlite3 failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        ));
    }

    let mut p2n_links = 0usize;
    if opts.is_translated && !nt_sequences.is_empty() {
        let nt_ids: Vec<String> = nt_sequences.keys().cloned().collect();
        let pairs = match fetch_nucleotide_md5s(&tmp_db, &nt_ids) {
            Ok(p) => p,
            Err(e) => {
                cleanup_sqlite_sidecars(&tmp_db);
                return Err(e);
            }
        };
        let mut p2n_child = Command::new("sqlite3")
            .arg("-bail")
            .arg(&tmp_db)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| {
                cleanup_sqlite_sidecars(&tmp_db);
                format!("failed to spawn sqlite3 for PROTEIN_TO_NUCLEOTIDE: {}", e)
            })?;
        let p2n_res = (|| -> Result<(), String> {
            let stdin = p2n_child
                .stdin
                .as_mut()
                .ok_or_else(|| "failed to open sqlite3 stdin".to_string())?;
            let mut sql = BufWriter::with_capacity(64 * 1024, stdin);
            sql.write_all(b"PRAGMA synchronous = OFF;\nBEGIN IMMEDIATE;\n")
                .map_err(|e| e.to_string())?;
            for (nt_id, nt_md5) in &pairs {
                if let Some(prot_md5s) = nt_sequences.get(nt_id) {
                    for prot_md5 in prot_md5s {
                        sql.write_all(b"INSERT OR IGNORE INTO PROTEIN_TO_NUCLEOTIDE (protein_md5, nt_md5) VALUES (")
                            .map_err(|e| e.to_string())?;
                        write_sql_quoted(&mut sql, prot_md5)?;
                        sql.write_all(b", ").map_err(|e| e.to_string())?;
                        write_sql_quoted(&mut sql, nt_md5)?;
                        sql.write_all(b");\n").map_err(|e| e.to_string())?;
                        p2n_links += 1;
                    }
                }
            }
            sql.write_all(b"COMMIT;\n").map_err(|e| e.to_string())?;
            sql.flush().map_err(|e| e.to_string())
        })();
        drop(p2n_child.stdin.take());
        let p2n_out = p2n_child
            .wait_with_output()
            .map_err(|e| format!("failed waiting for sqlite3 p2n: {}", e))?;
        if let Err(err) = p2n_res {
            cleanup_sqlite_sidecars(&tmp_db);
            return Err(err);
        }
        if !p2n_out.status.success() {
            cleanup_sqlite_sidecars(&tmp_db);
            return Err(format!(
                "sqlite3 p2n failed: {}",
                String::from_utf8_lossy(&p2n_out.stderr)
            ));
        }
    }

    fs::rename(&tmp_db, out_db).map_err(|e| {
        cleanup_sqlite_sidecars(&tmp_db);
        format!(
            "failed to move {} to {}: {}",
            tmp_db.display(),
            out_db.display(),
            e
        )
    })?;

    let split_files = if let Some(ref split_dir) = opts.split_dir {
        let batch_size = opts.batch_size.unwrap_or(1000).max(1);
        if opts.is_nucleic || opts.is_translated {
            split_fasta_from_db_nucleic(out_db, split_dir, batch_size)?
        } else {
            split_fasta_from_map(&unique_seqs, split_dir, batch_size)?
        }
    } else {
        0
    };

    let unique_count_out = if keep_in_memory_seqs {
        unique_seqs.len()
    } else {
        let count_sql = format!("SELECT count(*) FROM {};", seq_table);
        let out = Command::new("sqlite3")
            .arg("-readonly")
            .arg(out_db)
            .arg(&count_sql)
            .output()
            .map_err(|e| format!("failed to count rows in sqlite3: {}", e))?;
        if !out.status.success() {
            return Err(format!(
                "sqlite3 count failed: {}",
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        String::from_utf8_lossy(&out.stdout)
            .trim()
            .parse::<usize>()
            .unwrap_or(0)
    };

    Ok(LoadSequencesStats {
        records,
        unique_sequences: unique_count_out,
        p2n_links,
        split_files,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "ips6_seqdb_test_{}_{}_{}",
            label,
            std::process::id(),
            n
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn sqlite_scalar(db: &Path, query: &str) -> String {
        let out = Command::new("sqlite3")
            .arg("-readonly")
            .arg("-separator")
            .arg("\t")
            .arg(db)
            .arg(query)
            .output()
            .expect("sqlite3 must be installed");
        assert!(
            out.status.success(),
            "sqlite3 failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    }

    #[test]
    fn md5_rfc1321_vectors() {
        assert_eq!(md5_upper_hex(b""), "D41D8CD98F00B204E9800998ECF8427E");
        assert_eq!(md5_upper_hex(b"a"), "0CC175B9C0F1B6A831C399E269772661");
        assert_eq!(md5_upper_hex(b"abc"), "900150983CD24FB0D6963F7D28E17F72");
        assert_eq!(
            md5_upper_hex(b"message digest"),
            "F96B697D7CB7938D525A2F31AAF161D0"
        );
        assert_eq!(
            md5_upper_hex(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"),
            "D174AB98D277D9F5A5611C2C9F419D9F"
        );
    }

    #[test]
    fn load_protein_dedup_and_sqlite_escaping() {
        let dir = temp_dir("protein_dedup");
        let fasta = dir.join("in.faa");
        let db = dir.join("sequences.db");
        fs::write(
            &fasta,
            ">seq1 O'Brien's enzyme; -- comment\n\
             acdefghiklmnpqrstvwy\n\
             >seq2  duplicate uppercase\n\
             ACDEFGHIKLMNPQRSTVWY\n\
             >seq3\n\
             \n",
        )
        .unwrap();

        let stats = load_sequences(&fasta, &db, &LoadSequencesOptions::default()).unwrap();
        assert_eq!(stats.records, 3);
        assert_eq!(stats.unique_sequences, 2);

        assert_eq!(
            sqlite_scalar(&db, "SELECT count(*) FROM PROTEIN_SEQUENCE;"),
            "2"
        );
        assert_eq!(sqlite_scalar(&db, "SELECT count(*) FROM PROTEIN;"), "3");
        assert_eq!(
            sqlite_scalar(
                &db,
                "SELECT description FROM PROTEIN WHERE id = 'seq1';"
            ),
            "O'Brien's enzyme; -- comment"
        );
        let empty_md5 = md5_upper_hex(b"");
        assert_eq!(
            sqlite_scalar(&db, "SELECT md5 FROM PROTEIN WHERE id = 'seq3';"),
            empty_md5
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn validation_accepts_valid_and_rejects_stop_dot_and_illegal() {
        let dir = temp_dir("validation");
        let valid_prot = dir.join("valid.faa");
        fs::write(
            &valid_prot,
            ">lower\nacdefghiklmnpqrstvwy\n>spaced\nACD EFG\tHIK\n\n>ext\nUOXBZJ\n",
        )
        .unwrap();
        assert_eq!(validate_fasta_alphabet(&valid_prot, false).unwrap(), None);

        let stop_prot = dir.join("stop.faa");
        fs::write(&stop_prot, ">has_stop\nACDEFG*\n").unwrap();
        assert_eq!(
            validate_fasta_alphabet(&stop_prot, false).unwrap().as_deref(),
            Some("has_stop")
        );
        let err = load_sequences(
            &stop_prot,
            &dir.join("out.db"),
            &LoadSequencesOptions {
                validate: true,
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(err.contains("has_stop"), "unexpected err: {}", err);

        let dot_prot = dir.join("dot.faa");
        fs::write(&dot_prot, ">has_dot\nACD.EFG\n").unwrap();
        assert_eq!(
            validate_fasta_alphabet(&dot_prot, false).unwrap().as_deref(),
            Some("has_dot")
        );

        let valid_nt = dir.join("valid.fna");
        fs::write(&valid_nt, ">nt1\nacgturymkswhbvdn.\n").unwrap();
        assert_eq!(validate_fasta_alphabet(&valid_nt, true).unwrap(), None);

        let bad_nt = dir.join("bad.fna");
        fs::write(&bad_nt, ">nt_bad\nACGT*NN\n").unwrap();
        assert_eq!(
            validate_fasta_alphabet(&bad_nt, true).unwrap().as_deref(),
            Some("nt_bad")
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn split_fasta_chunks_and_wraps_at_60() {
        let dir = temp_dir("split");
        let fasta = dir.join("in.faa");
        let db = dir.join("sequences.db");
        let split_dir = dir.join("chunks");
        let long_seq = "M".repeat(75);
        fs::write(
            &fasta,
            format!(
                ">s1\n{}\n>s2\nAAAA\n>s3\nCCCC\n>s4\nAAAA\n",
                long_seq
            ),
        )
        .unwrap();

        let stats = load_sequences(
            &fasta,
            &db,
            &LoadSequencesOptions {
                split_dir: Some(split_dir.clone()),
                batch_size: Some(2),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(stats.records, 4);
        assert_eq!(stats.unique_sequences, 3);
        assert_eq!(stats.split_files, 2);

        let c1 = fs::read_to_string(split_dir.join("input.1.fasta")).unwrap();
        let c2 = fs::read_to_string(split_dir.join("input.2.fasta")).unwrap();
        let h1 = c1.lines().filter(|l| l.starts_with('>')).count();
        let h2 = c2.lines().filter(|l| l.starts_with('>')).count();
        assert_eq!((h1, h2), (2, 1));

        let combined = format!("{}\n{}", c1, c2);
        assert!(combined.contains(&"M".repeat(60)));
        assert!(combined.contains(&format!("\n{}\n", "M".repeat(15))));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_nucleic_and_translated_orfs() {
        let dir = temp_dir("nucleic_orf");
        let fna = dir.join("in.fna");
        let orf = dir.join("orf.faa");
        let db = dir.join("sequences.db");
        let split_dir = dir.join("nt_chunks");

        fs::write(&fna, ">contig1 desc\nATGGCCATTGTAATGGGCCGC\n").unwrap();
        let s1 = load_sequences(
            &fna,
            &db,
            &LoadSequencesOptions {
                is_nucleic: true,
                validate: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(s1.records, 1);
        assert_eq!(s1.unique_sequences, 1);

        fs::write(
            &orf,
            ">orf1 source=contig1 coords=1..21\nMAIVMGR\n",
        )
        .unwrap();
        let s2 = load_sequences(
            &orf,
            &db,
            &LoadSequencesOptions {
                is_translated: true,
                split_dir: Some(split_dir.clone()),
                batch_size: Some(10),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(s2.p2n_links, 1);
        assert_eq!(s2.split_files, 1);
        assert_eq!(
            sqlite_scalar(&db, "SELECT count(*) FROM PROTEIN_TO_NUCLEOTIDE;"),
            "1"
        );
        let chunk = fs::read_to_string(split_dir.join("input.1.fasta")).unwrap();
        assert!(chunk.contains("MAIVMGR"));
        let _ = fs::remove_dir_all(&dir);
    }
}
