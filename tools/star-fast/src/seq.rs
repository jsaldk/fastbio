//! DNA base encoding, FASTA/FASTQ streaming readers (plain, built-in gzip, or --readFilesCommand).

use std::fs::File;
use std::io::{self, BufRead, BufReader, Cursor, Read};
use std::path::Path;
use std::process::{Child, Command, Stdio};

use crate::gzip;

/// Encode ASCII DNA base to 0=A, 1=C, 2=G, 3=T, 4=N/other.
#[inline]
pub fn encode_base(b: u8) -> u8 {
    match b {
        b'A' | b'a' => 0,
        b'C' | b'c' => 1,
        b'G' | b'g' => 2,
        b'T' | b't' | b'U' | b'u' => 3,
        _ => 4,
    }
}

/// Decode 0..=4 back to uppercase ASCII DNA base.
#[inline]
pub fn decode_base(b: u8) -> u8 {
    match b {
        0 => b'A',
        1 => b'C',
        2 => b'G',
        3 => b'T',
        _ => b'N',
    }
}

/// Reverse-complement ASCII sequence into a new Vec<u8>.
pub fn revcomp_ascii(seq: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(seq.len());
    for &b in seq.iter().rev() {
        out.push(match b {
            b'A' | b'a' => b'T',
            b'C' | b'c' => b'G',
            b'G' | b'g' => b'C',
            b'T' | b't' | b'U' | b'u' => b'A',
            _ => b'N',
        });
    }
    out
}

/// Trim read name at whitespace and at `read_name_sep` (e.g. '/').
pub fn clean_read_name(raw: &str, sep: &str) -> String {
    let s = raw.split_whitespace().next().unwrap_or(raw);
    if !sep.is_empty() && sep != "-" {
        if let Some(ch) = sep.chars().next() {
            if let Some(idx) = s.find(ch) {
                return s[..idx].to_string();
            }
        }
    }
    s.to_string()
}

/// One sequence record from FASTA or FASTQ.
#[derive(Clone, Debug)]
pub struct ReadRecord {
    pub name: String,
    pub seq_ascii: Vec<u8>,
    pub seq_enc: Vec<u8>,
    pub qual: Vec<u8>,
}

/// Read an entire FASTA file (plain or .gz) into `(name, encoded_bases)` chromosomes.
pub fn read_fasta_chroms(path: &Path) -> Result<Vec<(String, Vec<u8>)>, String> {
    let raw = std::fs::read(path)
        .map_err(|e| format!("failed to read FASTA '{}': {e}", path.display()))?;
    let bytes = if gzip::is_gzip(&raw) {
        gzip::decompress_gzip(&raw)
            .map_err(|e| format!("failed to decompress FASTA '{}': {e}", path.display()))?
    } else {
        raw
    };

    let mut chroms: Vec<(String, Vec<u8>)> = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_seq: Vec<u8> = Vec::new();

    for line in bytes.split(|&b| b == b'\n') {
        let line = if line.last() == Some(&b'\r') {
            &line[..line.len() - 1]
        } else {
            line
        };
        if line.is_empty() {
            continue;
        }
        if line[0] == b'>' {
            if let Some(name) = cur_name.take() {
                chroms.push((name, std::mem::take(&mut cur_seq)));
            }
            let hdr = std::str::from_utf8(&line[1..])
                .map_err(|_| format!("non-UTF8 FASTA header in '{}'", path.display()))?;
            let name = hdr.split_whitespace().next().unwrap_or("").to_string();
            if name.is_empty() {
                return Err(format!("empty FASTA contig name in '{}'", path.display()));
            }
            cur_name = Some(name);
        } else {
            if cur_name.is_none() {
                return Err(format!(
                    "FASTA sequence data before '>' header in '{}'",
                    path.display()
                ));
            }
            cur_seq.reserve(line.len());
            for &b in line {
                if !b.is_ascii_whitespace() {
                    cur_seq.push(encode_base(b));
                }
            }
        }
    }
    if let Some(name) = cur_name.take() {
        chroms.push((name, cur_seq));
    }
    if chroms.is_empty() {
        return Err(format!("no sequences found in FASTA '{}'", path.display()));
    }
    Ok(chroms)
}

enum InputSource {
    File(BufReader<File>),
    Mem(BufReader<Cursor<Vec<u8>>>),
    Child {
        reader: BufReader<std::process::ChildStdout>,
        child: Child,
    },
}

impl InputSource {
    fn read_line_bytes(&mut self, buf: &mut Vec<u8>) -> io::Result<usize> {
        buf.clear();
        let n = match self {
            InputSource::File(r) => r.read_until(b'\n', buf)?,
            InputSource::Mem(r) => r.read_until(b'\n', buf)?,
            InputSource::Child { reader, .. } => reader.read_until(b'\n', buf)?,
        };
        while buf.last() == Some(&b'\n') || buf.last() == Some(&b'\r') {
            buf.pop();
        }
        Ok(n)
    }
}

impl Drop for InputSource {
    fn drop(&mut self) {
        if let InputSource::Child { child, .. } = self {
            let _ = child.wait();
        }
    }
}

/// Streaming FASTQ/FASTA reader supporting plain files, transparent built-in gzip, and `--readFilesCommand`.
pub struct FastxReader {
    src: InputSource,
    line_buf: Vec<u8>,
    pending_header: Option<Vec<u8>>,
    name_sep: String,
    clip5p: usize,
    clip3p: usize,
    qs_add: i32,
}

impl FastxReader {
    pub fn open(
        path: &Path,
        read_files_command: &[String],
        name_sep: &str,
        clip5p: usize,
        clip3p: usize,
        qs_add: i32,
    ) -> Result<Self, String> {
        if !path.exists() {
            return Err(format!("read file not found: '{}'", path.display()));
        }
        // Check if command is standard gzip decompression (zcat / gunzip -c / gzip -dc)
        let is_builtin_gzip_cmd = if read_files_command.is_empty()
            || (read_files_command.len() == 1 && read_files_command[0] == "-")
        {
            false
        } else {
            let cmd0 = read_files_command[0].as_str();
            cmd0 == "zcat"
                || cmd0 == "gzcat"
                || ((cmd0 == "gunzip" || cmd0 == "gzip")
                    && read_files_command
                        .iter()
                        .skip(1)
                        .any(|a| a == "-c" || a == "-dc" || a == "-cd"))
        };

        let mut magic = [0u8; 2];
        let mut f = File::open(path)
            .map_err(|e| format!("failed to open read file '{}': {e}", path.display()))?;
        let n_read = f.read(&mut magic).unwrap_or(0);
        drop(f);
        let file_is_gz = n_read >= 2 && magic[0] == 0x1f && magic[1] == 0x8b;

        let src = if file_is_gz
            && (is_builtin_gzip_cmd
                || read_files_command.is_empty()
                || (read_files_command.len() == 1 && read_files_command[0] == "-"))
        {
            let raw = std::fs::read(path)
                .map_err(|e| format!("failed to read gzip '{}': {e}", path.display()))?;
            let dec = gzip::decompress_gzip(&raw)
                .map_err(|e| format!("failed to decompress '{}': {e}", path.display()))?;
            InputSource::Mem(BufReader::with_capacity(1 << 20, Cursor::new(dec)))
        } else if !read_files_command.is_empty() && read_files_command[0] != "-" {
            let mut cmd = Command::new(&read_files_command[0]);
            for a in &read_files_command[1..] {
                cmd.arg(a);
            }
            cmd.arg(path).stdout(Stdio::piped()).stderr(Stdio::null());
            let mut child = cmd.spawn().map_err(|e| {
                format!(
                    "failed to launch --readFilesCommand '{}' on '{}': {e}",
                    read_files_command[0],
                    path.display()
                )
            })?;
            let stdout = child
                .stdout
                .take()
                .ok_or_else(|| "failed to capture stdout of --readFilesCommand".to_string())?;
            InputSource::Child {
                reader: BufReader::with_capacity(1 << 20, stdout),
                child,
            }
        } else {
            let f = File::open(path)
                .map_err(|e| format!("failed to open read file '{}': {e}", path.display()))?;
            InputSource::File(BufReader::with_capacity(1 << 20, f))
        };

        Ok(Self {
            src,
            line_buf: Vec::with_capacity(512),
            pending_header: None,
            name_sep: name_sep.to_string(),
            clip5p,
            clip3p,
            qs_add,
        })
    }

    pub fn next_record(&mut self) -> Result<Option<ReadRecord>, String> {
        let header = if let Some(h) = self.pending_header.take() {
            h
        } else {
            loop {
                let n = self
                    .src
                    .read_line_bytes(&mut self.line_buf)
                    .map_err(|e| format!("read I/O error: {e}"))?;
                if n == 0 {
                    return Ok(None);
                }
                if !self.line_buf.is_empty() {
                    break self.line_buf.clone();
                }
            }
        };

        if header[0] == b'@' {
            // FASTQ
            let raw_name = std::str::from_utf8(&header[1..])
                .map_err(|_| "non-UTF8 FASTQ read name".to_string())?;
            let name = clean_read_name(raw_name, &self.name_sep);

            let n_seq = self
                .src
                .read_line_bytes(&mut self.line_buf)
                .map_err(|e| format!("FASTQ seq I/O error: {e}"))?;
            if n_seq == 0 {
                return Err(format!("truncated FASTQ record for '{name}'"));
            }
            let seq_raw = self.line_buf.clone();

            let n_plus = self
                .src
                .read_line_bytes(&mut self.line_buf)
                .map_err(|e| format!("FASTQ '+' I/O error: {e}"))?;
            if n_plus == 0 {
                return Err(format!("truncated FASTQ '+' line for '{name}'"));
            }

            let n_qual = self
                .src
                .read_line_bytes(&mut self.line_buf)
                .map_err(|e| format!("FASTQ qual I/O error: {e}"))?;
            if n_qual == 0 {
                return Err(format!("truncated FASTQ qual line for '{name}'"));
            }
            let qual_raw = self.line_buf.clone();

            Ok(Some(self.finalize_record(name, seq_raw, qual_raw)))
        } else if header[0] == b'>' {
            // FASTA
            let raw_name = std::str::from_utf8(&header[1..])
                .map_err(|_| "non-UTF8 FASTA read name".to_string())?;
            let name = clean_read_name(raw_name, &self.name_sep);
            let mut seq_raw = Vec::with_capacity(256);
            loop {
                let n = self
                    .src
                    .read_line_bytes(&mut self.line_buf)
                    .map_err(|e| format!("FASTA seq I/O error: {e}"))?;
                if n == 0 {
                    break;
                }
                if self.line_buf.is_empty() {
                    continue;
                }
                if self.line_buf[0] == b'>' {
                    self.pending_header = Some(self.line_buf.clone());
                    break;
                }
                seq_raw.extend_from_slice(&self.line_buf);
            }
            let qual_raw = vec![b'*'; 0];
            Ok(Some(self.finalize_record(name, seq_raw, qual_raw)))
        } else {
            Err(format!(
                "invalid FASTQ/FASTA header byte 0x{:02x} (expected '@' or '>')",
                header[0]
            ))
        }
    }

    fn finalize_record(&self, name: String, seq_raw: Vec<u8>, qual_raw: Vec<u8>) -> ReadRecord {
        let len = seq_raw.len();
        let start = self.clip5p.min(len);
        let end = len.saturating_sub(self.clip3p).max(start);
        let slice = &seq_raw[start..end];
        let mut seq_ascii = Vec::with_capacity(slice.len());
        let mut seq_enc = Vec::with_capacity(slice.len());
        for &b in slice {
            let enc = encode_base(b);
            seq_enc.push(enc);
            seq_ascii.push(decode_base(enc));
        }
        let qual = if qual_raw.len() == len {
            let mut q = qual_raw[start..end].to_vec();
            if self.qs_add != 0 {
                for qb in &mut q {
                    let v = (*qb as i32 + self.qs_add).clamp(33, 126);
                    *qb = v as u8;
                }
            }
            q
        } else {
            Vec::new()
        };
        ReadRecord {
            name,
            seq_ascii,
            seq_enc,
            qual,
        }
    }
}
