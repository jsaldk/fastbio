include!("../io.rs");

const ARGS: [&str; 2] = ["merge", "-i"];

fn number(s: &[u8]) -> Option<u32> {
    if s.is_empty() || (s.len() != 1 && s[0] == b'0') { return None; }
    let mut value = 0u64;
    for &c in s {
        if !c.is_ascii_digit() { return None; }
        value = value * 10 + (c - b'0') as u64;
        if value > i32::MAX as u64 { return None; }
    }
    Some(value as u32)
}

fn convert(data: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len()/2);
    let mut chrom: &[u8] = &[];
    let mut digits: &[u8] = &[];
    let (mut prior, mut max_end) = (0, 0);
    for line in data.strip_suffix(b"\n").unwrap_or(data).split(|&c| c == b'\n') {
        let mut fields = line.splitn(3, |&c| c == b'\t');
        let name = fields.next()?;
        if name.is_empty() || !name.iter().all(u8::is_ascii_graphic) { return None; }
        let start = number(fields.next()?)?;
        let span = fields.next()?;
        let end = number(span)?;
        if start >= end || name < chrom || (name == chrom && start < prior) { return None; }
        if name != chrom || start > max_end {
            if !digits.is_empty() {
                out.extend_from_slice(digits);
                out.push(b'\n');
            }
            out.extend_from_slice(&line[..line.len()-span.len()]);
            chrom = name;
            max_end = 0;
        }
        if end > max_end {
            max_end = end;
            digits = span;
        }
        prior = start;
    }
    out.extend_from_slice(digits);
    out.push(b'\n');
    Some(out)
}
