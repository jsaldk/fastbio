//! Sequence input (squid-compatible FASTA reader) and FASTA output as written by Clustal Omega.

use std::io::{self, Write};

pub struct Record {
    pub name: String,
    pub desc: Option<String>,
    pub seq: Vec<u8>,
}

const INFO_LEN: usize = 127; // SQINFO_NAMELEN/DESCLEN - 1

/// squid SetSeqinfoString: drop leading spaces and trailing whitespace, truncate; '-' means unset.
fn info_string(b: &[u8]) -> Option<String> {
    let mut s = b;
    while let Some((&b' ', rest)) = s.split_first() {
        s = rest;
    }
    while let Some((&c, rest)) = s.split_last() {
        if c.is_ascii_whitespace() {
            s = rest;
        } else {
            break;
        }
    }
    if s.is_empty() || s[0] == b'-' {
        return None;
    }
    let s = &s[..s.len().min(INFO_LEN)];
    Some(String::from_utf8_lossy(s).into_owned())
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SeqType {
    Protein,
    Dna,
    Rna,
    Unknown,
}

#[inline]
pub fn is_gap(c: u8) -> bool {
    matches!(c, b' ' | b'.' | b'_' | b'-' | b'~')
}

/// Parse FASTA the way squid does: name = first word of the header; sequence keeps every
/// printable, non-space, non-digit character (gaps included).
pub fn parse_fasta(data: &[u8]) -> Result<Vec<Record>, String> {
    let mut out: Vec<Record> = Vec::new();
    let mut cur: Option<Record> = None;
    for line in data.split(|&c| c == b'\n') {
        if line.first() == Some(&b'>') {
            if let Some(r) = cur.take() {
                out.push(r);
            }
            // strtok(buf+1, "\n\t ") then strtok(NULL, "\n")
            let h = &line[1..];
            let delim = |c: &u8| *c == b'\t' || *c == b' ';
            let start = h.iter().position(|c| !delim(c)).unwrap_or(h.len());
            let end = h[start..]
                .iter()
                .position(delim)
                .map(|e| start + e)
                .unwrap_or(h.len());
            let name = info_string(&h[start..end]).unwrap_or_default();
            let desc = if end < h.len() {
                info_string(&h[end + 1..])
            } else {
                None
            };
            cur = Some(Record {
                name,
                desc,
                seq: Vec::new(),
            });
        } else if let Some(r) = cur.as_mut() {
            r.seq.extend(
                line.iter()
                    .copied()
                    .filter(|&c| (0x20..0x7f).contains(&c) && c != b' ' && !c.is_ascii_digit()),
            );
        } else if line.iter().any(|c| !c.is_ascii_whitespace()) {
            return Err("input is not in FASTA format (data before the first '>' header)".into());
        }
    }
    if let Some(r) = cur.take() {
        out.push(r);
    }
    Ok(out)
}

/// squid Seqtype() as patched for Clustal Omega.
pub fn seqtype(seq: &[u8]) -> SeqType {
    const PROTONLY: &[u8] = b"EFIPQZ";
    const AMINOS: &[u8] = b"ABCDEFGHIKLMNPQRSTVWXYZ*";
    const PRIMENUC: &[u8] = b"ACGTUN";
    let (mut po, mut nt, mut nu, mut na, mut aa, mut no, mut saw) = (0, 0, 0, 0, 0, 0, 0);
    for &c0 in seq {
        if saw >= 300 {
            break;
        }
        let c = c0.to_ascii_uppercase();
        if is_gap(c) || !c.is_ascii_alphabetic() {
            continue;
        }
        let mut unknown = true;
        if PROTONLY.contains(&c) {
            po += 1;
            unknown = false;
        }
        if AMINOS.contains(&c) {
            aa += 1;
            unknown = false;
        }
        if PRIMENUC.contains(&c) {
            na += 1;
            unknown = false;
            if c == b'T' {
                nt += 1;
            } else if c == b'U' {
                nu += 1;
            }
        }
        if unknown {
            no += 1;
        }
        saw += 1;
    }
    if no > aa && no > na {
        return SeqType::Unknown;
    }
    if po > 0 || aa > na {
        return SeqType::Protein;
    }
    if nu > nt {
        SeqType::Rna
    } else {
        SeqType::Dna
    }
}

/// Read-time residue conversion (ReadSequences): unknown protein residues become 'X'.
pub fn convert_unknown(seq: &mut [u8]) {
    const AMINO: &[u8] = b"ACDEFGHIKLMNPQRSTVWY";
    for c in seq.iter_mut() {
        if is_gap(*c) {
            continue;
        }
        if !AMINO.contains(&c.to_ascii_uppercase()) {
            *c = b'X';
        }
    }
}

/// SanitiseUnknown: gaps -> '-', unknown residues -> 'X'.
pub fn sanitise(seq: &mut [u8]) {
    const AMINO: &[u8] = b"ACDEFGHIKLMNPQRSTVWY";
    for c in seq.iter_mut() {
        if is_gap(*c) {
            *c = b'-';
        } else if !AMINO.contains(&c.to_ascii_uppercase()) {
            *c = b'X';
        }
    }
}

/// TranslateUnknown2Ambiguity: restore original residues into the aligned sequence.
pub fn restore_original(aln: &mut [u8], orig: &[u8]) {
    let mut r = 0;
    let mut ro = 0;
    loop {
        while r < aln.len() && is_gap(aln[r]) {
            r += 1;
        }
        while ro < orig.len() && is_gap(orig[ro]) {
            ro += 1;
        }
        if r >= aln.len() || ro >= orig.len() {
            break;
        }
        aln[r] = orig[ro];
        r += 1;
        ro += 1;
    }
    if r < aln.len() || ro < orig.len() {
        panic!("inconsistency between aligned and original sequence");
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OutFmt {
    Fasta,
    Clustal,
    Msf,
    Phylip,
    Selex,
    Stockholm,
    Vienna,
}

impl OutFmt {
    pub fn parse(s: &str) -> Option<OutFmt> {
        Some(match s.to_ascii_lowercase().as_str() {
            "a2m" | "fa" | "fasta" => OutFmt::Fasta,
            "clu" | "clustal" => OutFmt::Clustal,
            "msf" => OutFmt::Msf,
            "phy" | "phylip" => OutFmt::Phylip,
            "selex" => OutFmt::Selex,
            "st" | "stockholm" => OutFmt::Stockholm,
            "vie" | "vienna" => OutFmt::Vienna,
            _ => return None,
        })
    }
}

/// Alignment output in any of Clustal Omega's formats (squid writers as patched for Clustal
/// Omega 1.2.4). `seqs` are the aligned rows (all the same length), in output order.
pub fn write_alignment<W: Write>(
    w: &mut W,
    fmt: OutFmt,
    recs: &[Record],
    seqs: &[Vec<u8>],
    wrap: i64,
    resno: bool,
) -> io::Result<()> {
    match fmt {
        OutFmt::Fasta => write_fasta(w, recs, seqs, wrap),
        OutFmt::Vienna => write_fasta(w, recs, seqs, i32::MAX as i64),
        OutFmt::Clustal => write_clustal(w, recs, seqs, wrap, resno),
        OutFmt::Msf => write_msf(w, recs, seqs),
        OutFmt::Phylip => write_phylip(w, recs, seqs),
        OutFmt::Selex => write_selex(w, recs, seqs),
        OutFmt::Stockholm => write_stockholm(w, recs, seqs),
    }
}

fn aln_len(seqs: &[Vec<u8>]) -> usize {
    seqs.first().map_or(0, |s| s.len())
}

/// Characters per line of the A2M and Clustal writers.
fn chars_per_line(alen: usize, wrap: i64) -> usize {
    let alen = alen as i64;
    (if alen < wrap {
        alen + 10
    } else if wrap > 0 {
        wrap
    } else {
        60
    }) as usize
}

/// strncpy(buf, aseq + pos, cpl): the slice of one block.
fn block(s: &[u8], pos: usize, cpl: usize) -> &[u8] {
    &s[pos.min(s.len())..(pos + cpl).min(s.len())]
}

/// WriteA2M (FASTA; Vienna is the same with an unlimited line length).
fn write_fasta<W: Write>(
    w: &mut W,
    recs: &[Record],
    seqs: &[Vec<u8>],
    wrap: i64,
) -> io::Result<()> {
    let cpl = chars_per_line(aln_len(seqs), wrap);
    for (r, s) in recs.iter().zip(seqs) {
        match &r.desc {
            Some(d) => writeln!(w, ">{} {}", r.name, d)?,
            None => writeln!(w, ">{}", r.name)?,
        }
        for chunk in s.chunks(cpl) {
            w.write_all(chunk)?;
            w.write_all(b"\n")?;
        }
    }
    Ok(())
}

/// Clustal's strong (`:`) and weak (`.`) conservation groups as bit sets per residue: a column
/// gets the mark when one group contains every sequence's residue.
fn conservation_groups(c: u8) -> (u16, u16) {
    let strong: &[u8] = match c {
        b'S' | b'T' | b'A' => &[0],
        b'N' => &[1, 2, 3],
        b'E' => &[1, 3],
        b'Q' => &[1, 2, 3, 4],
        b'K' => &[1, 2, 4],
        b'D' => &[3],
        b'R' => &[4],
        b'H' => &[2, 4, 7],
        b'M' | b'I' | b'L' => &[5, 6],
        b'V' => &[5],
        b'F' => &[6, 8],
        b'Y' => &[7, 8],
        b'W' => &[8],
        _ => &[],
    };
    let weak: &[u8] = match c {
        b'C' => &[0],
        b'S' => &[0, 2, 3, 4, 5, 6],
        b'A' => &[0, 1, 2, 4],
        b'T' => &[1, 3, 4],
        b'V' => &[1, 9],
        b'G' => &[2, 5],
        b'N' => &[3, 5, 6, 7, 8],
        b'K' => &[3, 6, 7, 8],
        b'D' => &[5, 6, 7],
        b'E' | b'Q' => &[6, 7, 8],
        b'H' => &[7, 8, 10],
        b'R' => &[8],
        b'F' => &[9, 10],
        b'L' | b'I' | b'M' => &[9],
        b'Y' => &[10],
        _ => &[],
    };
    let bits = |g: &[u8]| g.iter().fold(0u16, |m, &b| m | 1 << b);
    (bits(strong), bits(weak))
}

fn conservation_mark(seqs: &[Vec<u8>], col: usize) -> u8 {
    let first = seqs[0][col].to_ascii_uppercase();
    if seqs.iter().all(|s| s[col].to_ascii_uppercase() == first) {
        return b'*';
    }
    let (mut strong, mut weak) = (u16::MAX, u16::MAX);
    for s in seqs {
        let (st, wk) = conservation_groups(s[col].to_ascii_uppercase());
        strong &= st;
        weak &= wk;
    }
    if strong != 0 {
        b':'
    } else if weak != 0 {
        b'.'
    } else {
        b' '
    }
}

/// utf8len(): characters, not bytes.
fn utf8len(s: &str) -> usize {
    s.chars().count()
}

/// WriteClustal (protein: with strong/weak conservation marks).
fn write_clustal<W: Write>(
    w: &mut W,
    recs: &[Record],
    seqs: &[Vec<u8>],
    wrap: i64,
    resno: bool,
) -> io::Result<()> {
    let alen = aln_len(seqs);
    let cpl = chars_per_line(alen, wrap);
    let namelen = recs.iter().map(|r| utf8len(&r.name)).max().unwrap_or(0);
    let mut rescnt = vec![0usize; seqs.len()];
    write!(w, "CLUSTAL O(1.2.4) multiple sequence alignment\n\n")?;
    for pos in (0..alen).step_by(cpl) {
        w.write_all(b"\n")?;
        for (k, (r, s)) in recs.iter().zip(seqs).enumerate() {
            let buf = block(s, pos, cpl);
            write!(
                w,
                "{}{:pad$} ",
                r.name,
                "",
                pad = namelen + 5 - utf8len(&r.name)
            )?;
            w.write_all(buf)?;
            if resno {
                rescnt[k] += buf.iter().filter(|c| c.is_ascii_alphabetic()).count();
                write!(w, "\t{}", rescnt[k])?;
            }
            w.write_all(b"\n")?;
        }
        let marks: Vec<u8> = (pos..(pos + cpl).min(alen))
            .map(|col| conservation_mark(seqs, col))
            .collect();
        write!(w, "{:1$}", "", namelen + 6)?;
        w.write_all(&marks)?;
        w.write_all(b"\n")?;
    }
    Ok(())
}

/// GCGchecksum
fn gcg_checksum(s: &[u8]) -> u32 {
    s.iter().enumerate().fold(0u32, |chk, (i, &c)| {
        (chk + (i as u32 % 57 + 1) * c.to_ascii_uppercase() as u32) % 10000
    })
}

/// strftime("%B %d, %Y %H:%M") of the local time, as WriteMSF stamps it.
fn gcg_date() -> String {
    extern "C" {
        fn tzset();
    }
    let mut buf = [0u8; 64];
    // SAFETY: plain libc time calls on stack buffers; strftime writes at most 64 bytes.
    let n = unsafe {
        tzset();
        let now = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        libc::localtime_r(&now, &mut tm);
        libc::strftime(
            buf.as_mut_ptr() as *mut libc::c_char,
            buf.len(),
            c"%B %d, %Y %H:%M".as_ptr(),
            &tm,
        )
    };
    String::from_utf8_lossy(&buf[..n]).into_owned()
}

/// WriteMSF: GCG names (non-alphanumerics except - and _ become _), gaps as ~ (terminal) and .
fn write_msf<W: Write>(w: &mut W, recs: &[Record], seqs: &[Vec<u8>]) -> io::Result<()> {
    let alen = aln_len(seqs);
    let names: Vec<String> = recs
        .iter()
        .map(|r| {
            r.name
                .bytes()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == b'-' || c == b'_' {
                        c as char
                    } else {
                        '_'
                    }
                })
                .collect()
        })
        .collect();
    let gcg: Vec<Vec<u8>> = seqs
        .iter()
        .map(|s| {
            let mut g = s.clone();
            let lead = g.iter().take_while(|&&c| is_gap(c)).count();
            for (i, c) in g.iter_mut().enumerate() {
                if is_gap(*c) {
                    *c = if i < lead { b'~' } else { b'.' };
                }
            }
            let mut p = g.len().saturating_sub(1);
            while p > 0 && is_gap(s[p]) {
                g[p] = b'~';
                p -= 1;
            }
            g
        })
        .collect();
    let namelen = recs.iter().map(|r| r.name.len()).max().unwrap_or(0);
    // GuessAlignmentSeqtype
    let types: Vec<SeqType> = seqs.iter().map(|s| seqtype(s)).collect();
    let count = |t: SeqType| types.iter().filter(|&&x| x == t).count();
    let n = seqs.len();
    let ty = if count(SeqType::Unknown) > 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "WriteMSF(): couldn't guess whether that alignment is RNA or protein",
        ));
    } else if count(SeqType::Protein) == n {
        SeqType::Protein
    } else if count(SeqType::Dna) == n {
        SeqType::Dna
    } else if count(SeqType::Rna) == n || count(SeqType::Protein) == 0 {
        SeqType::Rna
    } else {
        SeqType::Protein
    };
    writeln!(
        w,
        "{}",
        if ty == SeqType::Protein {
            "!!AA_MULTIPLE_ALIGNMENT 1.0"
        } else {
            "!!NA_MULTIPLE_ALIGNMENT 1.0"
        }
    )?;
    let multchk = gcg.iter().fold(0u32, |c, g| (c + gcg_checksum(g)) % 10000);
    writeln!(
        w,
        " squid.msf  MSF: {}  Type: {}  {}  Check: {}  ..\n",
        alen,
        if ty == SeqType::Rna { 'N' } else { 'P' },
        gcg_date(),
        multchk
    )?;
    for (name, g) in names.iter().zip(&gcg) {
        writeln!(
            w,
            " Name: {:<namelen$}  Len:  {:5}  Check: {:4}  Weight: -1.00",
            name,
            alen,
            gcg_checksum(g)
        )?;
    }
    write!(w, "\n//\n")?;
    for pos in (0..alen).step_by(50) {
        w.write_all(b"\n")?;
        let len = (alen - pos).min(50);
        if len > 10 {
            writeln!(
                w,
                "{:namelen$}  {:<6}{:gap$}{:6}",
                "",
                pos + 1,
                "",
                pos + len,
                gap = len + (len - 1) / 10 - 12
            )?;
        } else {
            writeln!(w, "{:namelen$}  {:<6}", "", pos + 1)?;
        }
        for (name, g) in names.iter().zip(&gcg) {
            write!(w, "{:<namelen$} ", name)?;
            for (i, &c) in g[pos..pos + len].iter().enumerate() {
                if i % 10 == 0 {
                    w.write_all(b" ")?;
                }
                w.write_all(&[c])?;
            }
            w.write_all(b"\n")?;
        }
    }
    Ok(())
}

/// printf("%-W.Ws", name): left-justified, truncated to W bytes.
fn fixed(name: &str, width: usize) -> String {
    let b = &name.as_bytes()[..name.len().min(width)];
    format!("{:<width$}", String::from_utf8_lossy(b))
}

/// WritePhylip: interleaved, names truncated to 10 characters, 50 columns per block.
fn write_phylip<W: Write>(w: &mut W, recs: &[Record], seqs: &[Vec<u8>]) -> io::Result<()> {
    let alen = aln_len(seqs);
    writeln!(w, " {}  {}", seqs.len(), alen)?;
    for pos in (0..alen).step_by(50) {
        if pos > 0 {
            w.write_all(b"\n")?;
        }
        for (r, s) in recs.iter().zip(seqs) {
            if pos == 0 {
                w.write_all(fixed(&r.name, 10).as_bytes())?;
            }
            w.write_all(block(s, pos, 50))?;
            w.write_all(b"\n")?;
        }
    }
    Ok(())
}

/// WriteSELEX: #=SQ per-sequence lines (weight -1, description), 50 columns per block.
fn write_selex<W: Write>(w: &mut W, recs: &[Record], seqs: &[Vec<u8>]) -> io::Result<()> {
    let alen = aln_len(seqs);
    let nw = recs.iter().map(|r| r.name.len()).max().unwrap_or(0).max(6);
    for r in recs {
        writeln!(
            w,
            "#=SQ {} -1.0000 - - 0..0::0 {}",
            fixed(&r.name, nw),
            r.desc.as_deref().unwrap_or("-")
        )?;
    }
    w.write_all(b"\n")?;
    for pos in (0..alen).step_by(50) {
        if pos > 0 {
            w.write_all(b"\n")?;
        }
        for (r, s) in recs.iter().zip(seqs) {
            write!(w, "{} ", fixed(&r.name, nw))?;
            w.write_all(block(s, pos, 50))?;
            w.write_all(b"\n")?;
        }
    }
    Ok(())
}

/// WriteStockholm: #=GS DE lines for described sequences, 50 columns per block.
fn write_stockholm<W: Write>(w: &mut W, recs: &[Record], seqs: &[Vec<u8>]) -> io::Result<()> {
    let alen = aln_len(seqs);
    let nw = recs.iter().map(|r| r.name.len()).max().unwrap_or(0);
    w.write_all(b"# STOCKHOLM 1.0\n\n")?;
    if recs.iter().any(|r| r.desc.is_some()) {
        for r in recs {
            if let Some(d) = &r.desc {
                let name = &r.name.as_bytes()[..r.name.len().min(nw)];
                writeln!(w, "#=GS {:>nw$} DE    {}", String::from_utf8_lossy(name), d)?;
            }
        }
        w.write_all(b"\n")?;
    }
    for pos in (0..alen).step_by(50) {
        if pos > 0 {
            w.write_all(b"\n")?;
        }
        for (r, s) in recs.iter().zip(seqs) {
            write!(w, "{}  ", fixed(&r.name, nw))?;
            w.write_all(block(s, pos, 50))?;
            w.write_all(b"\n")?;
        }
    }
    w.write_all(b"//\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fasta_roundtrip_basic() {
        let r = parse_fasta(b">a  desc x \r\nAC1D E\r\n>b\nGG-\n").unwrap();
        assert_eq!(r[0].desc.as_deref(), Some("desc x"));
        assert_eq!(r[1].desc, None);
        assert_eq!(r.len(), 2);
        assert_eq!(r[0].name, "a");
        assert_eq!(r[0].seq, b"ACDE");
        assert_eq!(r[1].seq, b"GG-");
    }
    #[test]
    fn seqtype_protein_dna() {
        assert_eq!(seqtype(b"MKVLAAGIVGLLL"), SeqType::Protein);
        assert_eq!(seqtype(b"ACGTACGTTT"), SeqType::Dna);
        assert_eq!(seqtype(b"ACGUACGUUU"), SeqType::Rna);
    }
}
