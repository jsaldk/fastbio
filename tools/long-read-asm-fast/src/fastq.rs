use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadRecord {
    pub id: String,
    pub header_rest: String,
    pub seq: Vec<u8>,
    pub qual: Option<Vec<u8>>,
}

impl ReadRecord {
    pub fn len(&self) -> usize {
        self.seq.len()
    }

    pub fn is_empty(&self) -> bool {
        self.seq.is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeqFormat {
    Fastq,
    Fasta,
}

pub fn read_all_records(path: &Path) -> Result<(SeqFormat, Vec<ReadRecord>), String> {
    let file =
        File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let reader = BufReader::with_capacity(256 * 1024, file);
    parse_records_from_reader(reader)
}

pub fn parse_records_from_reader<R: BufRead>(
    mut reader: R,
) -> Result<(SeqFormat, Vec<ReadRecord>), String> {
    let mut line = String::new();
    let first_non_empty = loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("read error: {e}"))?;
        if n == 0 {
            return Ok((SeqFormat::Fastq, Vec::new()));
        }
        let trimmed = trim_line_end(&line);
        if !trimmed.is_empty() {
            break trimmed.to_string();
        }
    };

    if first_non_empty.starts_with('@') {
        let records = parse_fastq(first_non_empty, &mut reader)?;
        Ok((SeqFormat::Fastq, records))
    } else if first_non_empty.starts_with('>') {
        let records = parse_fasta(first_non_empty, &mut reader)?;
        Ok((SeqFormat::Fasta, records))
    } else {
        Err(format!(
            "unrecognized sequence format: expected '@' (FASTQ) or '>' (FASTA), got '{}'",
            first_non_empty
        ))
    }
}

fn trim_line_end(s: &str) -> &str {
    s.trim_end_matches(['\r', '\n'])
}

fn split_header(header: &str) -> (String, String) {
    let body = header.trim();
    if let Some(pos) = body.find(|c: char| c.is_ascii_whitespace()) {
        (
            body[..pos].to_string(),
            body[pos..].trim_start().to_string(),
        )
    } else {
        (body.to_string(), String::new())
    }
}

fn parse_fastq<R: BufRead>(first_header: String, reader: &mut R) -> Result<Vec<ReadRecord>, String> {
    let mut records = Vec::new();
    let mut header = first_header;
    let mut seq_buf = String::new();
    let mut plus_buf = String::new();
    let mut qual_buf = String::new();
    let mut record_idx = 0usize;

    loop {
        record_idx += 1;
        if !header.starts_with('@') {
            return Err(format!(
                "FASTQ record {record_idx}: expected '@' header, got '{header}'"
            ));
        }
        let (id, header_rest) = split_header(&header[1..]);

        seq_buf.clear();
        if reader
            .read_line(&mut seq_buf)
            .map_err(|e| format!("FASTQ record {record_idx} seq read error: {e}"))?
            == 0
        {
            return Err(format!("FASTQ record {record_idx} ('{id}'): truncated at sequence line"));
        }
        let seq_str = trim_line_end(&seq_buf);

        plus_buf.clear();
        if reader
            .read_line(&mut plus_buf)
            .map_err(|e| format!("FASTQ record {record_idx} '+' read error: {e}"))?
            == 0
        {
            return Err(format!("FASTQ record {record_idx} ('{id}'): truncated at '+' line"));
        }
        if !plus_buf.starts_with('+') {
            return Err(format!(
                "FASTQ record {record_idx} ('{id}'): expected '+' separator, got '{}'",
                trim_line_end(&plus_buf)
            ));
        }

        qual_buf.clear();
        if reader
            .read_line(&mut qual_buf)
            .map_err(|e| format!("FASTQ record {record_idx} qual read error: {e}"))?
            == 0
        {
            return Err(format!("FASTQ record {record_idx} ('{id}'): truncated at quality line"));
        }
        let qual_str = trim_line_end(&qual_buf);
        if seq_str.len() != qual_str.len() {
            return Err(format!(
                "FASTQ record {record_idx} ('{id}'): seq length {} != qual length {}",
                seq_str.len(),
                qual_str.len()
            ));
        }

        records.push(ReadRecord {
            id,
            header_rest,
            seq: seq_str.as_bytes().to_vec(),
            qual: Some(qual_str.as_bytes().to_vec()),
        });

        header.clear();
        let next = loop {
            header.clear();
            let n = reader
                .read_line(&mut header)
                .map_err(|e| format!("FASTQ read error: {e}"))?;
            if n == 0 {
                break false;
            }
            if !trim_line_end(&header).is_empty() {
                break true;
            }
        };
        if !next {
            break;
        }
        let trimmed = trim_line_end(&header).to_string();
        header = trimmed;
    }

    Ok(records)
}

fn parse_fasta<R: BufRead>(first_header: String, reader: &mut R) -> Result<Vec<ReadRecord>, String> {
    let mut records = Vec::new();
    let (mut cur_id, mut cur_rest) = split_header(&first_header[1..]);
    let mut cur_seq = Vec::new();
    let mut line = String::new();

    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("FASTA read error: {e}"))?;
        if n == 0 {
            break;
        }
        let trimmed = trim_line_end(&line);
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix('>') {
            records.push(ReadRecord {
                id: cur_id,
                header_rest: cur_rest,
                seq: std::mem::take(&mut cur_seq),
                qual: None,
            });
            let (id, header_rest) = split_header(rest);
            cur_id = id;
            cur_rest = header_rest;
        } else {
            cur_seq.extend_from_slice(trimmed.as_bytes());
        }
    }

    records.push(ReadRecord {
        id: cur_id,
        header_rest: cur_rest,
        seq: cur_seq,
        qual: None,
    });
    Ok(records)
}

pub fn write_fastq_record<W: io::Write>(writer: &mut W, rec: &ReadRecord) -> io::Result<()> {
    if rec.header_rest.is_empty() {
        writeln!(writer, "@{}", rec.id)?;
    } else {
        writeln!(writer, "@{} {}", rec.id, rec.header_rest)?;
    }
    writer.write_all(&rec.seq)?;
    writer.write_all(b"\n+\n")?;
    if let Some(q) = &rec.qual {
        writer.write_all(q)?;
    } else {
        let fallback = vec![b'I'; rec.seq.len()];
        writer.write_all(&fallback)?;
    }
    writer.write_all(b"\n")
}
