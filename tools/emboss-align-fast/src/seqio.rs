//! FASTA reading with EMBOSS 6.6.0 semantics (`seqReadNcbi`, `ajSeqParseNcbi`,
//! `ajSeqParseFasta`, `seqSetName`, `seqAppendWarn`, sequence type checks).

use std::fs;

#[derive(Clone, Debug)]
pub struct Seq {
    pub name: String,
    pub seq: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeqType {
    Protein,
    Nucleotide,
}

/// AJAX string tokenizer (`ajStrTokenAssignC` / `ajStrTokenNextParse`):
/// delimiters are skipped after every token and at the start; once the
/// string is exhausted the tokenizer is reset and every later call fails.
struct Tok<'a> {
    s: &'a [u8],
    pos: usize,
    delim: &'a [u8],
    dead: bool,
}

impl<'a> Tok<'a> {
    fn new(s: &'a [u8], delim: &'a [u8]) -> Self {
        let pos = s.iter().take_while(|c| delim.contains(c)).count();
        Tok { s, pos, delim, dead: false }
    }
    fn next_with(&mut self, delim: &'a [u8]) -> Option<&'a [u8]> {
        self.delim = delim;
        self.next()
    }
    fn next(&mut self) -> Option<&'a [u8]> {
        if self.dead || self.pos >= self.s.len() {
            self.dead = true;
            return None;
        }
        let rest = &self.s[self.pos..];
        let n = rest.iter().take_while(|c| !self.delim.contains(c)).count();
        let tok = &rest[..n];
        self.pos += n;
        self.pos += self.s[self.pos..].iter().take_while(|c| self.delim.contains(c)).count();
        Some(tok)
    }
    fn step(&mut self) -> bool {
        self.next().is_some()
    }
}

fn count_tokens(s: &[u8], delim: &[u8]) -> u32 {
    if s.is_empty() {
        return 0;
    }
    let mut t = Tok::new(s, delim);
    let mut n = 0;
    while t.step() {
        n += 1;
    }
    n
}

fn is_alpha(c: u8) -> bool {
    c.is_ascii_alphabetic()
}
fn is_digit(c: u8) -> bool {
    c.is_ascii_digit()
}

/// `ajSeqtestIsAccession`
pub fn is_accession(s: &[u8]) -> bool {
    if s.len() < 6 || !is_alpha(s[0]) {
        return false;
    }
    let mut i = 1;
    if is_alpha(s[i]) {
        i += 1;
        if i < s.len() && s[i] == b'_' {
            i += 1;
        }
        return s[i..].iter().all(|&c| is_digit(c));
    }
    if is_digit(s[i]) {
        i += 1;
        for _ in 0..3 {
            if i < s.len() && (is_alpha(s[i]) || is_digit(s[i])) {
                i += 1;
            } else {
                return false;
            }
        }
        if i >= s.len() || !is_digit(s[i]) {
            return false;
        }
        return s[i..].iter().all(|&c| is_digit(c));
    }
    false
}

/// `ajSeqtestIsSeqversion`: returns the accession part when `s` is acc.version.
pub fn is_seqversion(s: &[u8]) -> Option<Vec<u8>> {
    if s.len() < 8 || !is_alpha(s[0]) {
        return None;
    }
    let mut acc = vec![s[0]];
    let mut i = 1;
    let mut dot = false;
    let mut v = 0;
    let tail = |i: usize, acc: &mut Vec<u8>, dot: &mut bool, v: &mut u32| -> bool {
        for &c in &s[i..] {
            if is_digit(c) || c == b'.' {
                if c == b'.' {
                    if *dot {
                        return false;
                    }
                    *dot = true;
                } else if *dot {
                    *v += 1;
                } else {
                    acc.push(c);
                }
            } else {
                return false;
            }
        }
        true
    };
    if is_alpha(s[i]) {
        acc.push(s[i]);
        i += 1;
        if i < s.len() && is_alpha(s[i]) {
            acc.push(s[i]);
            i += 1;
        } else if i < s.len() && s[i] == b'_' {
            acc.push(s[i]);
            i += 1;
        }
        if !tail(i, &mut acc, &mut dot, &mut v) || v == 0 {
            return None;
        }
        return Some(acc);
    }
    if is_digit(s[i]) {
        acc.push(s[i]);
        i += 1;
        for _ in 0..3 {
            if i < s.len() && (is_alpha(s[i]) || is_digit(s[i])) {
                acc.push(s[i]);
                i += 1;
            } else {
                return None;
            }
        }
        if i >= s.len() || !is_digit(s[i]) {
            return None;
        }
        if !tail(i, &mut acc, &mut dot, &mut v) || v == 0 {
            return None;
        }
        return Some(acc);
    }
    None
}

/// `ajSeqParseFasta` (only the ID matters for alignment output).
fn parse_fasta_id(line: &[u8]) -> Option<Vec<u8>> {
    if !line.starts_with(b">") {
        return None;
    }
    let mut t = Tok::new(line, b"> ");
    Some(t.next_with(b" \t\n\r").unwrap_or(b"").to_vec())
}

/// `ajSeqParseNcbi`: returns the ID, or None when the line is not NCBI/FASTA.
pub fn parse_ncbi_id(line: &[u8]) -> Option<Vec<u8>> {
    if line.len() > 3 && line[3] == b';' {
        return None;
    }
    if !line.starts_with(b">") {
        return None;
    }
    let mut t = Tok::new(line, b"> \t\r\n");
    let idstr = t.next().unwrap_or(b"");
    if idstr.is_empty() || !idstr.contains(&b'|') {
        return parse_fasta_id(line);
    }
    let rest = t.next_with(b"\r\n").unwrap_or(b"").to_vec();

    let mut h = Tok::new(idstr, b"|");
    let mut prefix: Vec<u8> = h.next().unwrap_or(b"").to_vec();
    if prefix.starts_with(b"gi") {
        let gi = h.next().unwrap_or(b"").to_vec();
        match h.next() {
            None => return Some(gi),
            Some(p) => prefix = p.to_vec(),
        }
    }
    if idstr.starts_with(b"gnl|BL_ORD_ID|") {
        let mut r = b">".to_vec();
        r.extend_from_slice(&rest);
        return Some(parse_ncbi_id(&r).unwrap_or_default());
    }
    let q = prefix.as_slice();
    if q == b"bbs" || q == b"lcl" {
        return Some(h.next().unwrap_or(b"").to_vec());
    }
    if q == b"gnl" || q == b"pat" {
        h.step();
        return Some(h.next().unwrap_or(b"").to_vec());
    }
    if q == b"pdb" {
        let mut id = h.next().unwrap_or(b"").to_vec();
        if let Some(chain) = h.next() {
            id.extend_from_slice(chain);
        }
        return Some(id);
    }
    if [&b"gb"[..], b"emb", b"dbj", b"tpd", b"tpg", b"sp", b"ref"].contains(&q) {
        let acc = h.next().unwrap_or(b"").to_vec();
        return Some(match h.next() {
            Some(id) => id.to_vec(),
            None => acc,
        });
    }
    if q == b"pir" || q == b"prf" {
        return Some(h.next().unwrap_or(b"").to_vec());
    }

    // Generic: last two barred tokens hold [acc]|id. `nt` is unsigned in
    // EMBOSS, so nt < 3 underflows and the whole ID is consumed.
    let mut nt = count_tokens(idstr, b"|");
    if idstr.last() == Some(&b'|') {
        nt += 1;
    }
    if nt < 2 {
        return None;
    }
    let mut h = Tok::new(idstr, b"|");
    let skip = nt.wrapping_sub(3);
    let mut i = 0u32;
    while i < skip {
        if !h.step() {
            break;
        }
        i += 1;
    }
    let _db = h.next();
    let tok = h.next().unwrap_or(b"").to_vec();
    let mut id = match is_seqversion(&tok) {
        Some(acc) => acc,
        None => tok,
    };
    if let Some(t2) = h.next_with(b" \n\t\r") {
        if !t2.is_empty() {
            id = t2.to_vec();
        }
    }
    Some(id)
}

/// `seqSetName` for a whitespace-free ID.
fn set_name(id: &[u8], counter: &mut u32) -> String {
    if id.is_empty() {
        *counter += 1;
        return format!("EMBOSS_{:03}", *counter);
    }
    let mut name: Vec<u8> = Vec::new();
    let mut t = Tok::new(id, b":");
    while let Some(tok) = t.next() {
        if !tok.is_empty() {
            name = tok.to_vec();
        }
    }
    for c in name.iter_mut() {
        if *c == b',' || *c == b'/' || *c == b'\\' {
            *c = b'_';
        }
    }
    String::from_utf8_lossy(&name).into_owned()
}

/// Keeps what EMBOSS keeps after reading and type checking: letters and '*'.
/// Gap characters and the other symbols accepted by `seqAppendWarn` are
/// removed by the ACD sequence type check.
fn clean_line(line: &[u8], out: &mut Vec<u8>) {
    out.extend(line.iter().copied().filter(|c| c.is_ascii_alphabetic() || *c == b'*'));
}

const NUC_CHARS: &[u8] = b"ACGTUBDHKMNRSVWXY?.~-";

pub fn looks_nucleotide(seq: &[u8]) -> bool {
    seq.iter().all(|c| NUC_CHARS.contains(&c.to_ascii_uppercase()))
}

/// Reads every record of a FASTA file. `counter` is the global EMBOSS_nnn
/// counter shared by all inputs of one run.
pub fn read_fasta(path: &str, counter: &mut u32) -> Result<Vec<Seq>, String> {
    let data = fs::read(path).map_err(|e| format!("Unable to read sequence '{}': {}", path, e))?;
    parse_fasta(&data, path, counter)
}

pub fn parse_fasta(data: &[u8], path: &str, counter: &mut u32) -> Result<Vec<Seq>, String> {
    let mut out = Vec::new();
    let mut lines = data.split(|&c| c == b'\n').peekable();
    // Skip leading blank lines.
    while let Some(l) = lines.peek() {
        if l.iter().all(|c| c.is_ascii_whitespace()) {
            lines.next();
        } else {
            break;
        }
    }
    let mut cur: Option<Seq> = None;
    for raw in lines {
        let line = if raw.last() == Some(&b'\r') { &raw[..raw.len() - 1] } else { raw };
        if line.starts_with(b">") {
            if let Some(s) = cur.take() {
                out.push(s);
            }
            let id = parse_ncbi_id(line).ok_or_else(|| {
                format!("Unable to read sequence '{}': unsupported header '{}'", path, String::from_utf8_lossy(line))
            })?;
            cur = Some(Seq { name: set_name(&id, counter), seq: Vec::new() });
        } else {
            match cur.as_mut() {
                Some(s) => clean_line(line, &mut s.seq),
                None => {
                    return Err(format!(
                        "Unable to read sequence '{}': only FASTA input is supported",
                        path
                    ))
                }
            }
        }
    }
    if let Some(s) = cur.take() {
        out.push(s);
    }
    if out.is_empty() {
        return Err(format!("Unable to read sequence '{}'", path));
    }
    Ok(out)
}

/// Validates a `bsequence` record against the type chosen from `asequence`.
pub fn check_type(s: &Seq, ty: SeqType) -> Result<(), String> {
    match ty {
        SeqType::Protein => Ok(()),
        SeqType::Nucleotide => {
            if looks_nucleotide(&s.seq) {
                Ok(())
            } else {
                Err("Sequence is not nucleic".to_string())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn nm(h: &str) -> String {
        let mut c = 0;
        set_name(&parse_ncbi_id(h.as_bytes()).unwrap(), &mut c)
    }
    #[test]
    fn emboss_names() {
        assert_eq!(nm(">sp|P69905|HBA_HUMAN desc"), "HBA_HUMAN");
        assert_eq!(nm(">P69905"), "P69905");
        assert_eq!(nm(">UNIPROT:P69905 some desc"), "P69905");
        assert_eq!(nm(">gi|12345|gb|AAA12345.1| x"), "AAA12345.1");
        assert_eq!(nm(">ref|NP_000509.1| hemo"), "NP_000509.1");
        assert_eq!(nm(">tr|A0A0|A0A0_HUMAN"), "A0A0_HUMAN");
        assert_eq!(nm(">lcl|myseq foo"), "myseq");
        assert_eq!(nm(">my seq with spaces"), "my");
        assert_eq!(nm(">a/b\\c.d;e"), "a_b_c.d;e");
        assert_eq!(nm(">x|y"), "EMBOSS_001");
        assert_eq!(nm(">name1|"), "EMBOSS_001");
        assert_eq!(nm(">gnl|db|id123 d"), "id123");
        assert_eq!(nm(">emb|CAA123.1|"), "CAA123.1");
        assert_eq!(nm(">GENPEPT:CAL98715 Some protein"), "CAL98715");
        assert_eq!(nm(">pdb|1ABC|A chain"), "1ABCA");
        assert_eq!(nm(">sp|P69905"), "P69905");
        assert_eq!(nm(">foo:bar:baz"), "baz");
    }
}
