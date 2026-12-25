//! DNA base encoding, FASTA/FASTQ streaming readers (plain, built-in gzip, or --readFilesCommand).

use std::fs::File;
use std::io::{self, BufRead, BufReader, Cursor, Read};
use std::path::Path;
use std::process::{Child, Command, Stdio};

use crate::gzip;

const ENC_LUT: [u8; 256] = {
    let mut t = [4u8; 256];
    t[b'A' as usize] = 0;
    t[b'a' as usize] = 0;
    t[b'C' as usize] = 1;
    t[b'c' as usize] = 1;
    t[b'G' as usize] = 2;
    t[b'g' as usize] = 2;
    t[b'T' as usize] = 3;
    t[b't' as usize] = 3;
    t[b'U' as usize] = 3;
    t[b'u' as usize] = 3;
    t
};

const DEC_LUT: [u8; 5] = [b'A', b'C', b'G', b'T', b'N'];

/// Encode ASCII DNA base to 0=A, 1=C, 2=G, 3=T, 4=N/other.
#[inline]
pub fn encode_base(b: u8) -> u8 {
    ENC_LUT[b as usize]
}

/// Decode 0..=4 back to uppercase ASCII DNA base.
#[inline]
pub fn decode_base(b: u8) -> u8 {
    if b < 5 {
        DEC_LUT[b as usize]
    } else {
        b'N'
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
#[derive(Clone, Debug, Default)]
pub struct ReadRecord {
    pub name: String,
    pub seq_ascii: Vec<u8>,
    pub seq_enc: Vec<u8>,
    pub qual: Vec<u8>,
}

/// Trim read name at whitespace and at `read_name_sep` (e.g. '/'), writing into `dst`.
#[inline]
pub fn clean_read_name_into(raw: &str, sep: &str, dst: &mut String) {
    dst.clear();
    let s = raw.split_whitespace().next().unwrap_or(raw);
    if !sep.is_empty() && sep != "-" {
        if let Some(ch) = sep.chars().next() {
            if let Some(idx) = s.find(ch) {
                dst.push_str(&s[..idx]);
                return;
            }
        }
    }
    dst.push_str(s);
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
    hdr_buf: Vec<u8>,
    seq_buf: Vec<u8>,
    qual_buf: Vec<u8>,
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
            hdr_buf: Vec::with_capacity(256),
            seq_buf: Vec::with_capacity(512),
            qual_buf: Vec::with_capacity(512),
            line_buf: Vec::with_capacity(512),
            pending_header: None,
            name_sep: name_sep.to_string(),
            clip5p,
            clip3p,
            qs_add,
        })
    }

    pub fn next_record(&mut self) -> Result<Option<ReadRecord>, String> {
        let mut rec = ReadRecord::default();
        if self.next_record_into(&mut rec)? {
            Ok(Some(rec))
        } else {
            Ok(None)
        }
    }

    pub fn next_record_into(&mut self, dst: &mut ReadRecord) -> Result<bool, String> {
        if let Some(h) = self.pending_header.take() {
            self.hdr_buf = h;
        } else {
            loop {
                let n = self
                    .src
                    .read_line_bytes(&mut self.hdr_buf)
                    .map_err(|e| format!("read I/O error: {e}"))?;
                if n == 0 {
                    return Ok(false);
                }
                if !self.hdr_buf.is_empty() {
                    break;
                }
            }
        }

        if self.hdr_buf[0] == b'@' {
            // FASTQ
            let raw_name = std::str::from_utf8(&self.hdr_buf[1..])
                .map_err(|_| "non-UTF8 FASTQ read name".to_string())?;
            clean_read_name_into(raw_name, &self.name_sep, &mut dst.name);

            let n_seq = self
                .src
                .read_line_bytes(&mut self.seq_buf)
                .map_err(|e| format!("FASTQ seq I/O error: {e}"))?;
            if n_seq == 0 {
                return Err(format!("truncated FASTQ record for '{}'", dst.name));
            }

            let n_plus = self
                .src
                .read_line_bytes(&mut self.line_buf)
                .map_err(|e| format!("FASTQ '+' I/O error: {e}"))?;
            if n_plus == 0 {
                return Err(format!("truncated FASTQ '+' line for '{}'", dst.name));
            }

            let n_qual = self
                .src
                .read_line_bytes(&mut self.qual_buf)
                .map_err(|e| format!("FASTQ qual I/O error: {e}"))?;
            if n_qual == 0 {
                return Err(format!("truncated FASTQ qual line for '{}'", dst.name));
            }

            self.finalize_record_into(dst, true);
            Ok(true)
        } else if self.hdr_buf[0] == b'>' {
            // FASTA
            let raw_name = std::str::from_utf8(&self.hdr_buf[1..])
                .map_err(|_| "non-UTF8 FASTA read name".to_string())?;
            clean_read_name_into(raw_name, &self.name_sep, &mut dst.name);
            self.seq_buf.clear();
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
                self.seq_buf.extend_from_slice(&self.line_buf);
            }
            self.finalize_record_into(dst, false);
            Ok(true)
        } else {
            Err(format!(
                "invalid FASTQ/FASTA header byte 0x{:02x} (expected '@' or '>')",
                self.hdr_buf[0]
            ))
        }
    }

    fn finalize_record_into(&self, dst: &mut ReadRecord, has_qual: bool) {
        let len = self.seq_buf.len();
        let start = self.clip5p.min(len);
        let end = len.saturating_sub(self.clip3p).max(start);
        let slice = &self.seq_buf[start..end];
        let slen = slice.len();
        dst.seq_ascii.clear();
        dst.seq_enc.clear();
        dst.seq_ascii.reserve(slen);
        dst.seq_enc.reserve(slen);
        for &b in slice {
            let enc = encode_base(b);
            dst.seq_enc.push(enc);
            dst.seq_ascii.push(decode_base(enc));
        }
        dst.qual.clear();
        if has_qual && self.qual_buf.len() == len {
            dst.qual.extend_from_slice(&self.qual_buf[start..end]);
            if self.qs_add != 0 {
                for qb in &mut dst.qual {
                    let v = (*qb as i32 + self.qs_add).clamp(33, 126);
                    *qb = v as u8;
                }
            }
        }
    }
}
