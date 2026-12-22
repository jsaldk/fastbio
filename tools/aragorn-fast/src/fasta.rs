use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::path::Path;

use flate2::read::MultiGzDecoder;

use crate::types::{
    AnnotatedGene, DataType, GeneType, SequenceRecord, BASE_A, BASE_AMBIG, BASE_C, BASE_G,
    BASE_NOBASE, BASE_T,
};

const MAP_SKIP: i8 = -4;
const MAP_GT: i8 = -2;
const MAP_SLASH: i8 = -3;
const MAP_L: i8 = -5;

const fn build_base_map() -> [i8; 256] {
    let mut m = [MAP_SKIP; 256];
    m[b'.' as usize] = BASE_NOBASE as i8;
    m[b'/' as usize] = MAP_SLASH;
    m[b'>' as usize] = MAP_GT;
    m[b'A' as usize] = BASE_A as i8;
    m[b'B' as usize] = BASE_AMBIG as i8;
    m[b'C' as usize] = BASE_C as i8;
    m[b'D' as usize] = BASE_AMBIG as i8;
    m[b'G' as usize] = BASE_G as i8;
    m[b'H' as usize] = BASE_AMBIG as i8;
    m[b'K' as usize] = BASE_AMBIG as i8;
    m[b'L' as usize] = MAP_L;
    m[b'M' as usize] = BASE_AMBIG as i8;
    m[b'N' as usize] = BASE_AMBIG as i8;
    m[b'R' as usize] = BASE_AMBIG as i8;
    m[b'S' as usize] = BASE_AMBIG as i8;
    m[b'T' as usize] = BASE_T as i8;
    m[b'U' as usize] = BASE_T as i8;
    m[b'V' as usize] = BASE_AMBIG as i8;
    m[b'W' as usize] = BASE_AMBIG as i8;
    m[b'Y' as usize] = BASE_AMBIG as i8;
    m[b'^' as usize] = -2; // INSERT in upstream map (index 94) -> wait: in move_forward ic>=Adenine skips negative!
    m[b'_' as usize] = BASE_NOBASE as i8;
    m[b'a' as usize] = BASE_A as i8;
    m[b'b' as usize] = BASE_AMBIG as i8;
    m[b'c' as usize] = BASE_C as i8;
    m[b'd' as usize] = BASE_AMBIG as i8;
    m[b'g' as usize] = BASE_G as i8;
    m[b'h' as usize] = BASE_AMBIG as i8;
    m[b'k' as usize] = BASE_AMBIG as i8;
    m[b'l' as usize] = MAP_L;
    m[b'm' as usize] = BASE_AMBIG as i8;
    m[b'n' as usize] = BASE_AMBIG as i8;
    m[b'r' as usize] = BASE_AMBIG as i8;
    m[b's' as usize] = BASE_AMBIG as i8;
    m[b't' as usize] = BASE_T as i8;
    m[b'u' as usize] = BASE_T as i8;
    m[b'v' as usize] = BASE_AMBIG as i8;
    m[b'w' as usize] = BASE_AMBIG as i8;
    m[b'y' as usize] = BASE_AMBIG as i8;
    m
}

static BASE_MAP: [i8; 256] = build_base_map();

pub struct SequenceReader {
    reader: BufReader<Box<dyn Read>>,
    pending_line: Option<Vec<u8>>,
    eof: bool,
}

impl SequenceReader {
    pub fn from_path(path: &Path) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let mut magic = [0u8; 2];
        let n = f.read(&mut magic)?;
        drop(f);
        let f = File::open(path)?;
        let boxed: Box<dyn Read> = if n == 2 && magic[0] == 0x1f && magic[1] == 0x8b {
            Box::new(MultiGzDecoder::new(f))
        } else {
            Box::new(f)
        };
        Ok(Self {
            reader: BufReader::with_capacity(256 * 1024, boxed),
            pending_line: None,
            eof: false,
        })
    }

    pub fn from_stdin() -> io::Result<Self> {
        let mut stdin = io::stdin();
        let mut magic = [0u8; 2];
        let mut read_n = 0usize;
        while read_n < 2 {
            let k = stdin.read(&mut magic[read_n..])?;
            if k == 0 {
                break;
            }
            read_n += k;
        }
        let prefix = io::Cursor::new(magic[..read_n].to_vec());
        let chained = prefix.chain(io::stdin());
        let boxed: Box<dyn Read> = if read_n == 2 && magic[0] == 0x1f && magic[1] == 0x8b {
            Box::new(MultiGzDecoder::new(chained))
        } else {
            Box::new(chained)
        };
        Ok(Self {
            reader: BufReader::with_capacity(256 * 1024, boxed),
            pending_line: None,
            eof: false,
        })
    }

    fn next_line(&mut self, buf: &mut Vec<u8>) -> io::Result<bool> {
        if let Some(line) = self.pending_line.take() {
            *buf = line;
            return Ok(true);
        }
        if self.eof {
            return Ok(false);
        }
        buf.clear();
        let n = self.reader.read_until(b'\n', buf)?;
        if n == 0 {
            self.eof = true;
            return Ok(false);
        }
        Ok(true)
    }

    pub fn next_record(&mut self) -> io::Result<Option<SequenceRecord>> {
        let mut line = Vec::with_capacity(256);

        // Skip leading whitespace-only lines
        let first_line = loop {
            if !self.next_line(&mut line)? {
                return Ok(None);
            }
            if line.iter().any(|&b| !is_space(b)) {
                break line.clone();
            }
        };

        let first_non_ws = first_line
            .iter()
            .position(|&b| !is_space(b))
            .unwrap_or(0);
        let first_byte = first_line[first_non_ws];

        if first_byte == b'>' {
            self.parse_fasta_record(&first_line[first_non_ws + 1..])
        } else if first_byte.eq_ignore_ascii_case(&b'L')
            && contains_ascii_ci(&first_line[first_non_ws + 1..], b"OCUS")
        {
            self.parse_genbank_record(&first_line[first_non_ws..])
        } else {
            // Raw unnamed sequence
            let trimmed = trim_line_end(&first_line);
            let mut prefix = String::from("Unnamed sequence ");
            let snippet = String::from_utf8_lossy(trimmed);
            prefix.extend(snippet.chars().take(50));
            let mut bases = Vec::with_capacity(4096);
            let mut ngc = 0usize;
            encode_fasta_line(&first_line, &mut bases, &mut ngc);
            loop {
                if !self.next_line(&mut line)? {
                    break;
                }
                let p = line.iter().position(|&b| !is_space(b));
                if let Some(idx) = p {
                    if line[idx] == b'>'
                        || (line[idx].eq_ignore_ascii_case(&b'L')
                            && contains_ascii_ci(&line[idx + 1..], b"OCUS"))
                    {
                        self.pending_line = Some(line);
                        break;
                    }
                }
                encode_fasta_line(&line, &mut bases, &mut ngc);
            }
            if bases.is_empty() {
                return Ok(None);
            }
            let gc = (ngc as f64) / (bases.len() as f64);
            Ok(Some(SequenceRecord {
                name: prefix,
                bases,
                gc,
                datatype: DataType::Fasta,
                annotated: Vec::new(),
                nagene: [0; 6],
            }))
        }
    }

    fn parse_fasta_record(&mut self, header_bytes: &[u8]) -> io::Result<Option<SequenceRecord>> {
        // Upstream behavior: keeps the FIRST header name, then skips consecutive '>' lines
        // (empty headers) before sequence bases start (matching MH: loop in process_sequence_heading).
        let name = String::from_utf8_lossy(trim_line_end(header_bytes)).into_owned();
        let mut bases = Vec::with_capacity(8192);
        let mut ngc = 0usize;
        let mut line = Vec::with_capacity(256);

        // Skip empty '>' lines immediately after header just like upstream MH: loop
        loop {
            if !self.next_line(&mut line)? {
                return Ok(None);
            }
            let Some(idx) = line.iter().position(|&b| !is_space(b)) else {
                continue;
            };
            if line[idx] == b'>' {
                continue;
            }
            if line[idx].eq_ignore_ascii_case(&b'L')
                && starts_with_locus(&line[idx..])
            {
                self.pending_line = Some(line);
                return Ok(None);
            }
            encode_fasta_line(&line, &mut bases, &mut ngc);
            break;
        }

        loop {
            if !self.next_line(&mut line)? {
                break;
            }
            if let Some(gt_pos) = line.iter().position(|&b| b == b'>') {
                if gt_pos > 0 {
                    encode_fasta_line(&line[..gt_pos], &mut bases, &mut ngc);
                }
                self.pending_line = Some(line[gt_pos..].to_vec());
                break;
            }
            if let Some(lpos) = find_locus_token(&line) {
                if lpos > 0 {
                    encode_fasta_line(&line[..lpos], &mut bases, &mut ngc);
                }
                self.pending_line = Some(line[lpos..].to_vec());
                break;
            }
            encode_fasta_line(&line, &mut bases, &mut ngc);
        }

        if bases.is_empty() {
            return Ok(None);
        }
        let gc = (ngc as f64) / (bases.len() as f64);
        Ok(Some(SequenceRecord {
            name,
            bases,
            gc,
            datatype: DataType::Fasta,
            annotated: Vec::new(),
            nagene: [0; 6],
        }))
    }

    fn parse_genbank_record(&mut self, locus_line: &[u8]) -> io::Result<Option<SequenceRecord>> {
        let locus_str = String::from_utf8_lossy(trim_line_end(locus_line));
        let mut seqname = String::new();
        if let Some(pos) = locus_str.to_ascii_uppercase().find("OCUS") {
            let after = locus_str[pos + 4..].trim_start();
            let tok = after.split_whitespace().next().unwrap_or("");
            seqname.push_str(tok);
            seqname.push(' ');
        }

        let mut line = Vec::with_capacity(256);
        if !self.next_line(&mut line)? {
            return Ok(None);
        }
        let def_str = String::from_utf8_lossy(trim_line_end(&line));
        if let Some(pos) = def_str.to_ascii_uppercase().find("DEFINITION") {
            seqname.push_str(def_str[pos + 10..].trim_start());
        } else {
            return Ok(None);
        }

        let mut annotated = Vec::new();
        let mut nagene = [0usize; 6];

        if !self.next_line(&mut line)? {
            return Ok(None);
        }
        loop {
            let s = String::from_utf8_lossy(&line).into_owned();
            if margin_find(&s, "ORIGIN", 10).is_some() {
                break;
            }
            if let Some(after_trna) = margin_find(&s, "tRNA", 10) {
                let comp = after_trna.to_ascii_lowercase().contains("complement");
                let (start, rest) = get_first_i64(after_trna);
                let (stop, _) = get_first_i64(rest);
                let mut species = String::from("tRNA-???");
                let mut antistart = -1i64;
                let mut antistop = -1i64;
                if !self.next_line(&mut line)? {
                    return Ok(None);
                }
                while !margin_detect(&String::from_utf8_lossy(&line), 10) {
                    let ls = String::from_utf8_lossy(&line);
                    let up = ls.to_ascii_uppercase();
                    if let Some(p) = up.find("PRODUCT=") {
                        let sub = &ls[p..];
                        if let Some(tp) = sub.to_ascii_uppercase().find("TRNA-") {
                            let val = sub[tp + 5..].trim_start();
                            let code: String = val.chars().take(3).collect();
                            species = format!("tRNA-{code}");
                        }
                    }
                    if let Some(p) = up.find("ANTICODON=") {
                        let sub = &ls[p + 10..];
                        let (a1, r1) = get_first_i64(sub);
                        let (a2, _) = get_first_i64(r1);
                        antistart = a1;
                        antistop = a2;
                    }
                    if !self.next_line(&mut line)? {
                        return Ok(None);
                    }
                }
                annotated.push(AnnotatedGene {
                    start,
                    stop,
                    comp,
                    antistart,
                    antistop,
                    genetype: GeneType::TRna,
                    species,
                });
                nagene[GeneType::TRna.idx()] += 1;
                continue;
            }
            if let Some(after_cds) =
                margin_find(&s, "CDS", 10).or_else(|| margin_find(&s, "mRNA", 10))
            {
                let comp = after_cds.to_ascii_lowercase().contains("complement");
                let (start, rest) = get_first_i64(after_cds);
                let (stop, _) = get_first_i64(rest);
                let mut species = String::from("???");
                if !self.next_line(&mut line)? {
                    return Ok(None);
                }
                while !margin_detect(&String::from_utf8_lossy(&line), 10) {
                    let ls = String::from_utf8_lossy(&line);
                    let up = ls.to_ascii_uppercase();
                    if let Some(p) = up.find("GENE=") {
                        species = quote_string(&ls[p + 5..], 50);
                    } else if let Some(p) = up.find("PRODUCT=") {
                        species = quote_string(&ls[p + 8..], 50);
                    }
                    if !self.next_line(&mut line)? {
                        return Ok(None);
                    }
                }
                annotated.push(AnnotatedGene {
                    start,
                    stop,
                    comp,
                    antistart: -1,
                    antistop: -1,
                    genetype: GeneType::Cds,
                    species,
                });
                nagene[GeneType::Cds.idx()] += 1;
                continue;
            }
            if let Some(after_rrna) = margin_find(&s, "rRNA", 10) {
                let comp = after_rrna.to_ascii_lowercase().contains("complement");
                let (start, rest) = get_first_i64(after_rrna);
                let (stop, _) = get_first_i64(rest);
                let mut species = String::from("???");
                if !self.next_line(&mut line)? {
                    return Ok(None);
                }
                while !margin_detect(&String::from_utf8_lossy(&line), 10) {
                    let ls = String::from_utf8_lossy(&line);
                    let up = ls.to_ascii_uppercase();
                    if let Some(p) = up.find("GENE=") {
                        species = quote_string(&ls[p + 5..], 50);
                    } else if let Some(p) = up.find("PRODUCT=") {
                        species = quote_string(&ls[p + 8..], 50);
                    }
                    if !self.next_line(&mut line)? {
                        return Ok(None);
                    }
                }
                annotated.push(AnnotatedGene {
                    start,
                    stop,
                    comp,
                    antistart: -1,
                    antistop: -1,
                    genetype: GeneType::RRna,
                    species,
                });
                nagene[GeneType::RRna.idx()] += 1;
                continue;
            }
            if !self.next_line(&mut line)? {
                return Ok(None);
            }
        }
        nagene[5] = annotated.len();

        let mut bases = Vec::with_capacity(8192);
        let mut ngc = 0usize;
        loop {
            if !self.next_line(&mut line)? {
                break;
            }
            if let Some(pos) = line.windows(2).position(|w| w == b"//") {
                if pos > 0 {
                    encode_fasta_line(&line[..pos], &mut bases, &mut ngc);
                }
                break;
            }
            encode_fasta_line(&line, &mut bases, &mut ngc);
        }
        if bases.is_empty() {
            return Ok(None);
        }
        let gc = (ngc as f64) / (bases.len() as f64);
        Ok(Some(SequenceRecord {
            name: seqname,
            bases,
            gc,
            datatype: DataType::GenBank,
            annotated,
            nagene,
        }))
    }
}

#[inline]
fn is_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

fn trim_line_end(mut b: &[u8]) -> &[u8] {
    while let Some(&last) = b.last() {
        if last == b'\n' || last == b'\r' {
            b = &b[..b.len() - 1];
        } else {
            break;
        }
    }
    b
}

fn contains_ascii_ci(hay: &[u8], needle: &[u8]) -> bool {
    hay.windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

fn starts_with_locus(s: &[u8]) -> bool {
    s.len() >= 5 && s[..5].eq_ignore_ascii_case(b"LOCUS")
}

fn find_locus_token(line: &[u8]) -> Option<usize> {
    if line.len() < 5 {
        return None;
    }
    for i in 0..=line.len() - 5 {
        if (line[i] == b'L' || line[i] == b'l') && line[i..i + 5].eq_ignore_ascii_case(b"LOCUS") {
            return Some(i);
        }
    }
    None
}

#[inline]
fn encode_fasta_line(line: &[u8], bases: &mut Vec<u8>, ngc: &mut usize) {
    bases.reserve(line.len());
    for &b in line {
        let code = BASE_MAP[b as usize];
        if code >= 0 {
            let u = code as u8;
            if u == BASE_C || u == BASE_G {
                *ngc += 1;
            }
            bases.push(u);
        }
    }
}

fn margin_find<'a>(line: &'a str, key: &str, margin: usize) -> Option<&'a str> {
    let bytes = line.as_bytes();
    let kb = key.as_bytes();
    let max_i = margin.min(bytes.len());
    for i in 0..max_i {
        if i + kb.len() <= bytes.len() && &bytes[i..i + kb.len()] == kb {
            return Some(&line[i..]);
        }
    }
    None
}

fn margin_detect(line: &str, margin: usize) -> bool {
    let mut i = 0usize;
    for b in line.bytes() {
        if !is_space(b) {
            return b != b'\n' && b != b'\r' && b != 0;
        }
        if b == b'\t' {
            i += 7;
        }
        i += 1;
        if i >= margin {
            return false;
        }
    }
    false
}

fn get_first_i64(s: &str) -> (i64, &str) {
    let bytes = s.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i].is_ascii_digit()
            || ((bytes[i] == b'-' || bytes[i] == b'+')
                && i + 1 < bytes.len()
                && bytes[i + 1].is_ascii_digit())
        {
            let mut j = i;
            let mut sgn = 1i64;
            if bytes[j] == b'-' {
                sgn = -1;
                j += 1;
            } else if bytes[j] == b'+' {
                j += 1;
            }
            let mut val = 0i64;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                val = val * 10 + (bytes[j] - b'0') as i64;
                j += 1;
            }
            return (val * sgn, &s[j..]);
        }
    }
    (-1, "")
}

fn quote_string(s: &str, max_len: usize) -> String {
    let mut out = String::new();
    let mut chars = s.chars();
    for c in chars.by_ref() {
        if c == '"' {
            for c2 in chars {
                if c2 == '"' {
                    break;
                }
                out.push(c2);
                if out.len() >= max_len {
                    break;
                }
            }
            break;
        }
    }
    out
}
