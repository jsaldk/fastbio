use crate::cuda::CudaShim;
use crate::mmap::InputBuf;
use crate::simd::{find_byte, scan_lower_runs, BfInterval, SimdMode};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::thread;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MaskAlgo {
    Dust,
    Seg,
    WindowMasker,
    Repeat,
    Other,
}

impl MaskAlgo {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "dust" => Ok(MaskAlgo::Dust),
            "seg" => Ok(MaskAlgo::Seg),
            "windowmasker" => Ok(MaskAlgo::WindowMasker),
            "repeat" => Ok(MaskAlgo::Repeat),
            "other" => Ok(MaskAlgo::Other),
            other => Err(format!(
                "invalid -masking_algorithm '{other}' (expected dust, seg, windowmasker, repeat, or other)"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            MaskAlgo::Dust => "dust",
            MaskAlgo::Seg => "seg",
            MaskAlgo::WindowMasker => "windowmasker",
            MaskAlgo::Repeat => "repeat",
            MaskAlgo::Other => "other",
        }
    }

    pub fn id_num(self) -> u8 {
        match self {
            MaskAlgo::Dust => 10,
            MaskAlgo::Seg => 20,
            MaskAlgo::WindowMasker => 30,
            MaskAlgo::Repeat => 40,
            MaskAlgo::Other => 100,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MaskOutFmt {
    Interval,
    Asn1Text,
    Asn1Bin,
    Xml,
    Fasta,
}

impl MaskOutFmt {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "interval" => Ok(MaskOutFmt::Interval),
            "maskinfo_asn1_text" => Ok(MaskOutFmt::Asn1Text),
            "maskinfo_asn1_bin" => Ok(MaskOutFmt::Asn1Bin),
            "maskinfo_xml" => Ok(MaskOutFmt::Xml),
            "fasta" => Ok(MaskOutFmt::Fasta),
            other => Err(format!(
                "invalid -outfmt '{other}' (expected interval, maskinfo_asn1_text, maskinfo_asn1_bin, maskinfo_xml, or fasta)"
            )),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MaskInFmt {
    Fasta,
    Interval,
}

impl MaskInFmt {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "fasta" => Ok(MaskInFmt::Fasta),
            "interval" => Ok(MaskInFmt::Interval),
            other => Err(format!(
                "invalid -in_format '{other}' (expected fasta or interval)"
            )),
        }
    }
}

#[derive(Clone, Debug)]
pub enum ParsedSeqId {
    LocalId(u32),
    LocalStr(String),
    Gi(u64),
    SwissProt {
        name: Option<String>,
        accession: String,
        release: Option<String>,
        version: Option<u32>,
    },
    GenBank {
        accession: String,
        version: Option<u32>,
    },
    Embl {
        accession: String,
        version: Option<u32>,
    },
    Ddbj {
        accession: String,
        version: Option<u32>,
    },
    OtherRef {
        accession: String,
        version: Option<u32>,
    },
    General {
        db: String,
        tag_str: String,
    },
}

fn split_acc_ver(s: &str) -> (String, Option<u32>) {
    if let Some(dot) = s.rfind('.') {
        if let Ok(v) = s[dot + 1..].parse::<u32>() {
            return (s[..dot].to_string(), Some(v));
        }
    }
    (s.to_string(), None)
}

pub fn parse_seq_id(seq_index_1based: u32, header: &[u8], parse_seqids: bool) -> ParsedSeqId {
    if !parse_seqids {
        return ParsedSeqId::LocalId(seq_index_1based);
    }
    let s = std::str::from_utf8(header).unwrap_or("");
    let token = s.split_ascii_whitespace().next().unwrap_or("");
    if token.is_empty() {
        return ParsedSeqId::LocalId(seq_index_1based);
    }
    let parts: Vec<&str> = token.split('|').collect();
    if parts.len() >= 2 {
        match parts[0].to_ascii_lowercase().as_str() {
            "lcl" => return ParsedSeqId::LocalStr(parts[1].to_string()),
            "gi" => {
                if let Ok(g) = parts[1].parse::<u64>() {
                    return ParsedSeqId::Gi(g);
                }
            }
            "sp" => {
                let (acc, ver) = split_acc_ver(parts[1]);
                let name = parts.get(2).filter(|x| !x.is_empty()).map(|x| x.to_string());
                return ParsedSeqId::SwissProt {
                    name,
                    accession: acc,
                    release: Some("reviewed".to_string()),
                    version: ver,
                };
            }
            "tr" => {
                let (acc, ver) = split_acc_ver(parts[1]);
                let name = parts.get(2).filter(|x| !x.is_empty()).map(|x| x.to_string());
                return ParsedSeqId::SwissProt {
                    name,
                    accession: acc,
                    release: Some("unreviewed".to_string()),
                    version: ver,
                };
            }
            "gnl" if parts.len() >= 3 => {
                return ParsedSeqId::General {
                    db: parts[1].to_string(),
                    tag_str: parts[2].to_string(),
                };
            }
            "gb" => {
                let (acc, ver) = split_acc_ver(parts[1]);
                return ParsedSeqId::GenBank {
                    accession: acc,
                    version: ver,
                };
            }
            "emb" => {
                let (acc, ver) = split_acc_ver(parts[1]);
                return ParsedSeqId::Embl {
                    accession: acc,
                    version: ver,
                };
            }
            "dbj" => {
                let (acc, ver) = split_acc_ver(parts[1]);
                return ParsedSeqId::Ddbj {
                    accession: acc,
                    version: ver,
                };
            }
            "ref" => {
                let (acc, ver) = split_acc_ver(parts[1]);
                return ParsedSeqId::OtherRef {
                    accession: acc,
                    version: ver,
                };
            }
            _ => {}
        }
    }
    ParsedSeqId::LocalStr(token.to_string())
}

pub struct ConvertOpts {
    pub input: String,
    pub output: String,
    pub in_format: Option<MaskInFmt>,
    pub outfmt: MaskOutFmt,
    pub algo: MaskAlgo,
    pub options: String,
    pub parse_seqids: bool,
    pub threads: usize,
    pub simd: SimdMode,
    pub use_gpu: bool,
    pub auto_gpu: bool,
    pub gpu_id: i32,
    pub cuda_lib: Option<String>,
}

struct SeqSpan {
    hdr_start: usize,
    hdr_end: usize,
    body_start: usize,
    body_end: usize,
}

fn index_fasta_records(data: &[u8], simd: SimdMode) -> Vec<SeqSpan> {
    let mut spans = Vec::new();
    let len = data.len();
    let mut i = 0usize;
    while i < len {
        let rel = match find_byte(simd, &data[i..], b'>') {
            Some(r) => r,
            None => break,
        };
        let gt = i + rel;
        let hdr_start = gt + 1;
        let hdr_nl = find_byte(simd, &data[hdr_start..], b'\n')
            .map(|r| hdr_start + r)
            .unwrap_or(len);
        let mut hdr_end = hdr_nl;
        if hdr_end > hdr_start && data[hdr_end - 1] == b'\r' {
            hdr_end -= 1;
        }
        let body_start = if hdr_nl < len { hdr_nl + 1 } else { len };
        let body_end = find_byte(simd, &data[body_start..], b'>')
            .map(|r| body_start + r)
            .unwrap_or(len);
        spans.push(SeqSpan {
            hdr_start,
            hdr_end,
            body_start,
            body_end,
        });
        i = body_end;
    }
    spans
}

fn parse_interval_line(line: &str) -> Option<BfInterval> {
    let t = line.trim();
    let dash = t.find('-')?;
    let a_s = t[..dash].trim();
    let b_s = t[dash + 1..].trim();
    if a_s.is_empty() || b_s.is_empty() {
        return None;
    }
    if !a_s.bytes().all(|c| c.is_ascii_digit()) || !b_s.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let from = a_s.parse::<u32>().ok()?;
    let to = b_s.parse::<u32>().ok()?;
    Some(BfInterval { from, to })
}

fn detect_in_format(data: &[u8]) -> MaskInFmt {
    let mut pos = 0usize;
    while pos < data.len() {
        let nl = data[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .map(|r| pos + r)
            .unwrap_or(data.len());
        let line_bytes = &data[pos..nl];
        pos = if nl < data.len() { nl + 1 } else { data.len() };
        let line = match std::str::from_utf8(line_bytes) {
            Ok(s) => s.trim(),
            Err(_) => return MaskInFmt::Fasta,
        };
        if line.is_empty() || line.starts_with('>') {
            continue;
        }
        return if parse_interval_line(line).is_some() {
            MaskInFmt::Interval
        } else {
            MaskInFmt::Fasta
        };
    }
    MaskInFmt::Fasta
}

fn parse_interval_file(data: &[u8], parse_seqids: bool) -> Result<Vec<(ParsedSeqId, Vec<BfInterval>)>, String> {
    let mut seqs: Vec<(ParsedSeqId, Vec<BfInterval>)> = Vec::new();
    let mut cur_id = 1u32;
    let mut cur_hdr: Option<String> = None;
    let mut cur_list: Vec<BfInterval> = Vec::new();
    let text = std::str::from_utf8(data).map_err(|e| format!("invalid UTF-8 interval input: {e}"))?;
    for (lineno, line) in text.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if let Some(hdr) = t.strip_prefix('>') {
            if !cur_list.is_empty() {
                let hdr_bytes = cur_hdr.as_deref().unwrap_or("").as_bytes();
                let pid = parse_seq_id(cur_id, hdr_bytes, parse_seqids);
                seqs.push((pid, std::mem::take(&mut cur_list)));
                cur_id += 1;
            } else if cur_hdr.is_some() {
                cur_id += 1;
            }
            cur_hdr = Some(hdr.to_string());
            continue;
        }
        if let Some(iv) = parse_interval_line(t) {
            cur_list.push(iv);
        } else {
            return Err(format!("invalid interval line {}: '{t}'", lineno + 1));
        }
    }
    if !cur_list.is_empty() {
        let hdr_bytes = cur_hdr.as_deref().unwrap_or("").as_bytes();
        let pid = parse_seq_id(cur_id, hdr_bytes, parse_seqids);
        seqs.push((pid, cur_list));
    }
    Ok(seqs)
}

#[inline]
fn write_u32_fast(buf: &mut Vec<u8>, mut n: u32) {
    let mut tmp = [0u8; 10];
    let mut pos = 10usize;
    if n == 0 {
        buf.push(b'0');
        return;
    }
    while n > 0 {
        pos -= 1;
        tmp[pos] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    buf.extend_from_slice(&tmp[pos..]);
}

#[inline]
fn write_u64_fast(buf: &mut Vec<u8>, mut n: u64) {
    let mut tmp = [0u8; 20];
    let mut pos = 20usize;
    if n == 0 {
        buf.push(b'0');
        return;
    }
    while n > 0 {
        pos -= 1;
        tmp[pos] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    buf.extend_from_slice(&tmp[pos..]);
}

fn write_asn1_quoted(buf: &mut Vec<u8>, s: &str) {
    buf.push(b'"');
    for b in s.bytes() {
        if b == b'"' {
            buf.extend_from_slice(b"\"\"");
        } else {
            buf.push(b);
        }
    }
    buf.push(b'"');
}

fn write_xml_escaped(buf: &mut Vec<u8>, s: &str) {
    for b in s.bytes() {
        match b {
            b'&' => buf.extend_from_slice(b"&amp;"),
            b'<' => buf.extend_from_slice(b"&lt;"),
            b'>' => buf.extend_from_slice(b"&gt;"),
            b'"' => buf.extend_from_slice(b"&quot;"),
            b'\'' => buf.extend_from_slice(b"&apos;"),
            _ => buf.push(b),
        }
    }
}

fn write_asn1_text_seq_id(buf: &mut Vec<u8>, id: &ParsedSeqId) {
    match id {
        ParsedSeqId::LocalId(n) => {
            buf.extend_from_slice(b"local id ");
            write_u32_fast(buf, *n);
        }
        ParsedSeqId::LocalStr(s) => {
            buf.extend_from_slice(b"local str ");
            write_asn1_quoted(buf, s);
        }
        ParsedSeqId::Gi(g) => {
            buf.extend_from_slice(b"gi ");
            write_u64_fast(buf, *g);
        }
        ParsedSeqId::SwissProt {
            name,
            accession,
            release,
            version,
        } => {
            buf.extend_from_slice(b"swissprot {\n");
            let mut fields = Vec::new();
            if let Some(n) = name {
                fields.push(("name", n.as_str(), None));
            }
            fields.push(("accession", accession.as_str(), None));
            if let Some(r) = release {
                fields.push(("release", r.as_str(), None));
            }
            if let Some(v) = version {
                fields.push(("version", "", Some(*v)));
            }
            for (i, (k, sv, nv)) in fields.iter().enumerate() {
                buf.extend_from_slice(b"          ");
                buf.extend_from_slice(k.as_bytes());
                buf.push(b' ');
                if let Some(v) = nv {
                    write_u32_fast(buf, *v);
                } else {
                    write_asn1_quoted(buf, sv);
                }
                if i + 1 < fields.len() {
                    buf.push(b',');
                }
                buf.push(b'\n');
            }
            buf.extend_from_slice(b"        }");
        }
        ParsedSeqId::GenBank { accession, version } => {
            write_textseq_id(buf, b"genbank", accession, *version);
        }
        ParsedSeqId::Embl { accession, version } => {
            write_textseq_id(buf, b"embl", accession, *version);
        }
        ParsedSeqId::Ddbj { accession, version } => {
            write_textseq_id(buf, b"ddbj", accession, *version);
        }
        ParsedSeqId::OtherRef { accession, version } => {
            write_textseq_id(buf, b"other", accession, *version);
        }
        ParsedSeqId::General { db, tag_str } => {
            buf.extend_from_slice(b"general {\n          db ");
            write_asn1_quoted(buf, db);
            buf.extend_from_slice(b",\n          tag str ");
            write_asn1_quoted(buf, tag_str);
            buf.extend_from_slice(b"\n        }");
        }
    }
}

fn write_textseq_id(buf: &mut Vec<u8>, choice: &[u8], accession: &str, version: Option<u32>) {
    buf.extend_from_slice(choice);
    buf.extend_from_slice(b" {\n          accession ");
    write_asn1_quoted(buf, accession);
    if let Some(v) = version {
        buf.extend_from_slice(b",\n          version ");
        write_u32_fast(buf, v);
    }
    buf.extend_from_slice(b"\n        }");
}

fn write_asn1_text_seq_id_indented(buf: &mut Vec<u8>, id: &ParsedSeqId, base_indent: &[u8]) {
    // Packed-int items are indented 2 extra spaces relative to single int items.
    if base_indent.len() == 6 {
        write_asn1_text_seq_id(buf, id);
        return;
    }
    let mut tmp = Vec::with_capacity(64);
    write_asn1_text_seq_id(&mut tmp, id);
    let s = std::str::from_utf8(&tmp).unwrap_or("");
    for (li, line) in s.split('\n').enumerate() {
        if li > 0 {
            buf.push(b'\n');
            buf.extend_from_slice(b"  ");
        }
        buf.extend_from_slice(line.as_bytes());
    }
}

#[inline]
fn push_ind(buf: &mut Vec<u8>, ind: &[u8], extra: &[u8]) {
    buf.extend_from_slice(ind);
    buf.extend_from_slice(extra);
}

fn write_xml_seq_id(buf: &mut Vec<u8>, id: &ParsedSeqId, ind: &[u8]) {
    push_ind(buf, ind, b"<Seq-id>\n");
    match id {
        ParsedSeqId::LocalId(n) => {
            push_ind(buf, ind, b"  <Seq-id_local>\n");
            push_ind(buf, ind, b"    <Object-id>\n");
            push_ind(buf, ind, b"      <Object-id_id>");
            write_u32_fast(buf, *n);
            buf.extend_from_slice(b"</Object-id_id>\n");
            push_ind(buf, ind, b"    </Object-id>\n");
            push_ind(buf, ind, b"  </Seq-id_local>\n");
        }
        ParsedSeqId::LocalStr(s) => {
            push_ind(buf, ind, b"  <Seq-id_local>\n");
            push_ind(buf, ind, b"    <Object-id>\n");
            push_ind(buf, ind, b"      <Object-id_str>");
            write_xml_escaped(buf, s);
            buf.extend_from_slice(b"</Object-id_str>\n");
            push_ind(buf, ind, b"    </Object-id>\n");
            push_ind(buf, ind, b"  </Seq-id_local>\n");
        }
        ParsedSeqId::Gi(g) => {
            push_ind(buf, ind, b"  <Seq-id_gi>");
            write_u64_fast(buf, *g);
            buf.extend_from_slice(b"</Seq-id_gi>\n");
        }
        ParsedSeqId::SwissProt {
            name,
            accession,
            release,
            version,
        } => {
            push_ind(buf, ind, b"  <Seq-id_swissprot>\n");
            push_ind(buf, ind, b"    <Textseq-id>\n");
            if let Some(n) = name {
                push_ind(buf, ind, b"      <Textseq-id_name>");
                write_xml_escaped(buf, n);
                buf.extend_from_slice(b"</Textseq-id_name>\n");
            }
            push_ind(buf, ind, b"      <Textseq-id_accession>");
            write_xml_escaped(buf, accession);
            buf.extend_from_slice(b"</Textseq-id_accession>\n");
            if let Some(r) = release {
                push_ind(buf, ind, b"      <Textseq-id_release>");
                write_xml_escaped(buf, r);
                buf.extend_from_slice(b"</Textseq-id_release>\n");
            }
            if let Some(v) = version {
                push_ind(buf, ind, b"      <Textseq-id_version>");
                write_u32_fast(buf, *v);
                buf.extend_from_slice(b"</Textseq-id_version>\n");
            }
            push_ind(buf, ind, b"    </Textseq-id>\n");
            push_ind(buf, ind, b"  </Seq-id_swissprot>\n");
        }
        ParsedSeqId::GenBank { accession, version } => {
            write_xml_textseq(buf, ind, b"genbank", accession, *version);
        }
        ParsedSeqId::Embl { accession, version } => {
            write_xml_textseq(buf, ind, b"embl", accession, *version);
        }
        ParsedSeqId::Ddbj { accession, version } => {
            write_xml_textseq(buf, ind, b"ddbj", accession, *version);
        }
        ParsedSeqId::OtherRef { accession, version } => {
            write_xml_textseq(buf, ind, b"other", accession, *version);
        }
        ParsedSeqId::General { db, tag_str } => {
            push_ind(buf, ind, b"  <Seq-id_general>\n");
            push_ind(buf, ind, b"    <Dbtag>\n");
            push_ind(buf, ind, b"      <Dbtag_db>");
            write_xml_escaped(buf, db);
            buf.extend_from_slice(b"</Dbtag_db>\n");
            push_ind(buf, ind, b"      <Dbtag_tag>\n");
            push_ind(buf, ind, b"        <Object-id>\n");
            push_ind(buf, ind, b"          <Object-id_str>");
            write_xml_escaped(buf, tag_str);
            buf.extend_from_slice(b"</Object-id_str>\n");
            push_ind(buf, ind, b"        </Object-id>\n");
            push_ind(buf, ind, b"      </Dbtag_tag>\n");
            push_ind(buf, ind, b"    </Dbtag>\n");
            push_ind(buf, ind, b"  </Seq-id_general>\n");
        }
    }
    push_ind(buf, ind, b"</Seq-id>\n");
}

fn write_xml_textseq(buf: &mut Vec<u8>, ind: &[u8], choice: &[u8], acc: &str, ver: Option<u32>) {
    buf.extend_from_slice(ind);
    buf.extend_from_slice(b"  <Seq-id_");
    buf.extend_from_slice(choice);
    buf.extend_from_slice(b">\n");
    buf.extend_from_slice(ind);
    buf.extend_from_slice(b"    <Textseq-id>\n");
    buf.extend_from_slice(ind);
    buf.extend_from_slice(b"      <Textseq-id_accession>");
    write_xml_escaped(buf, acc);
    buf.extend_from_slice(b"</Textseq-id_accession>\n");
    if let Some(v) = ver {
        buf.extend_from_slice(ind);
        buf.extend_from_slice(b"      <Textseq-id_version>");
        write_u32_fast(buf, v);
        buf.extend_from_slice(b"</Textseq-id_version>\n");
    }
    buf.extend_from_slice(ind);
    buf.extend_from_slice(b"    </Textseq-id>\n");
    buf.extend_from_slice(ind);
    buf.extend_from_slice(b"  </Seq-id_");
    buf.extend_from_slice(choice);
    buf.extend_from_slice(b">\n");
}

/* ---- BER Indefinite-Length ASN.1 Binary Helpers (matching NCBI C++ ObjectOStreamAsnBinary) ---- */

fn ber_len(buf: &mut Vec<u8>, len: usize) {
    if len < 128 {
        buf.push(len as u8);
    } else {
        let mut tmp = [0u8; 8];
        let mut v = len;
        let mut k = 0usize;
        while v > 0 {
            tmp[k] = (v & 0xFF) as u8;
            v >>= 8;
            k += 1;
        }
        buf.push(0x80u8 | (k as u8));
        for i in (0..k).rev() {
            buf.push(tmp[i]);
        }
    }
}

fn ber_int_u64(buf: &mut Vec<u8>, v: u64) {
    buf.push(0x02);
    let mut bytes = [0u8; 9];
    let mut k = 0usize;
    let mut cur = v;
    loop {
        bytes[k] = (cur & 0xFF) as u8;
        k += 1;
        cur >>= 8;
        if cur == 0 {
            break;
        }
    }
    if (bytes[k - 1] & 0x80) != 0 {
        bytes[k] = 0;
        k += 1;
    }
    buf.push(k as u8);
    for i in (0..k).rev() {
        buf.push(bytes[i]);
    }
}

fn ber_visible_str(buf: &mut Vec<u8>, s: &str) {
    buf.push(0x1A);
    ber_len(buf, s.len());
    buf.extend_from_slice(s.as_bytes());
}

fn ber_ctx_open(buf: &mut Vec<u8>, tag_num: u8) {
    buf.push(0xA0u8 | tag_num);
    buf.push(0x80);
}

fn ber_seq_open(buf: &mut Vec<u8>) {
    buf.extend_from_slice(&[0x30, 0x80]);
}

fn ber_eoc(buf: &mut Vec<u8>) {
    buf.extend_from_slice(&[0x00, 0x00]);
}

fn ber_object_id(buf: &mut Vec<u8>, id: &ParsedSeqId) {
    match id {
        ParsedSeqId::LocalId(n) => {
            ber_ctx_open(buf, 0);
            ber_ctx_open(buf, 0);
            ber_int_u64(buf, *n as u64);
            ber_eoc(buf);
            ber_eoc(buf);
        }
        ParsedSeqId::LocalStr(s) => {
            ber_ctx_open(buf, 0);
            ber_ctx_open(buf, 1);
            ber_visible_str(buf, s);
            ber_eoc(buf);
            ber_eoc(buf);
        }
        ParsedSeqId::Gi(g) => {
            ber_ctx_open(buf, 11);
            ber_int_u64(buf, *g);
            ber_eoc(buf);
        }
        ParsedSeqId::SwissProt {
            name,
            accession,
            release,
            version,
        } => {
            ber_ctx_open(buf, 9);
            ber_seq_open(buf);
            if let Some(n) = name {
                ber_ctx_open(buf, 0);
                ber_visible_str(buf, n);
                ber_eoc(buf);
            }
            ber_ctx_open(buf, 1);
            ber_visible_str(buf, accession);
            ber_eoc(buf);
            if let Some(r) = release {
                ber_ctx_open(buf, 2);
                ber_visible_str(buf, r);
                ber_eoc(buf);
            }
            if let Some(v) = version {
                ber_ctx_open(buf, 3);
                ber_int_u64(buf, *v as u64);
                ber_eoc(buf);
            }
            ber_eoc(buf);
            ber_eoc(buf);
        }
        ParsedSeqId::GenBank { accession, version } => ber_textseq_id(buf, 4, accession, *version),
        ParsedSeqId::Embl { accession, version } => ber_textseq_id(buf, 5, accession, *version),
        ParsedSeqId::Ddbj { accession, version } => ber_textseq_id(buf, 12, accession, *version),
        ParsedSeqId::OtherRef { accession, version } => ber_textseq_id(buf, 10, accession, *version),
        ParsedSeqId::General { db, tag_str } => {
            ber_ctx_open(buf, 10);
            ber_seq_open(buf);
            ber_ctx_open(buf, 0);
            ber_visible_str(buf, db);
            ber_eoc(buf);
            ber_ctx_open(buf, 1);
            ber_ctx_open(buf, 1);
            ber_visible_str(buf, tag_str);
            ber_eoc(buf);
            ber_eoc(buf);
            ber_eoc(buf);
            ber_eoc(buf);
        }
    }
}

fn ber_textseq_id(buf: &mut Vec<u8>, choice: u8, acc: &str, ver: Option<u32>) {
    ber_ctx_open(buf, choice);
    ber_seq_open(buf);
    ber_ctx_open(buf, 1);
    ber_visible_str(buf, acc);
    ber_eoc(buf);
    if let Some(v) = ver {
        ber_ctx_open(buf, 3);
        ber_int_u64(buf, v as u64);
        ber_eoc(buf);
    }
    ber_eoc(buf);
    ber_eoc(buf);
}

fn ber_seq_interval(buf: &mut Vec<u8>, iv: BfInterval, id: &ParsedSeqId) {
    ber_seq_open(buf);
    ber_ctx_open(buf, 0);
    ber_int_u64(buf, iv.from as u64);
    ber_eoc(buf);
    ber_ctx_open(buf, 1);
    ber_int_u64(buf, iv.to as u64);
    ber_eoc(buf);
    ber_ctx_open(buf, 3);
    ber_object_id(buf, id);
    ber_eoc(buf);
    ber_eoc(buf);
}

fn format_seq_mask_entry(
    buf: &mut Vec<u8>,
    fmt: MaskOutFmt,
    id: &ParsedSeqId,
    intervals: &[BfInterval],
    is_first: &mut bool,
) {
    if intervals.is_empty() {
        return;
    }
    match fmt {
        MaskOutFmt::Interval => {
            for iv in intervals {
                write_u32_fast(buf, iv.from);
                buf.extend_from_slice(b" - ");
                write_u32_fast(buf, iv.to);
                buf.push(b'\n');
            }
        }
        MaskOutFmt::Asn1Text => {
            if !*is_first {
                buf.extend_from_slice(b",\n");
            }
            *is_first = false;
            if intervals.len() == 1 {
                let iv = intervals[0];
                buf.extend_from_slice(b"      int {\n        from ");
                write_u32_fast(buf, iv.from);
                buf.extend_from_slice(b",\n        to ");
                write_u32_fast(buf, iv.to);
                buf.extend_from_slice(b",\n        id ");
                write_asn1_text_seq_id_indented(buf, id, b"      ");
                buf.extend_from_slice(b"\n      }");
            } else {
                buf.extend_from_slice(b"      packed-int {\n");
                for (i, iv) in intervals.iter().enumerate() {
                    buf.extend_from_slice(b"        {\n          from ");
                    write_u32_fast(buf, iv.from);
                    buf.extend_from_slice(b",\n          to ");
                    write_u32_fast(buf, iv.to);
                    buf.extend_from_slice(b",\n          id ");
                    write_asn1_text_seq_id_indented(buf, id, b"        ");
                    buf.extend_from_slice(b"\n        }");
                    if i + 1 < intervals.len() {
                        buf.push(b',');
                    }
                    buf.push(b'\n');
                }
                buf.extend_from_slice(b"      }");
            }
        }
        MaskOutFmt::Xml => {
            buf.extend_from_slice(b"        <Seq-loc>\n");
            if intervals.len() == 1 {
                let iv = intervals[0];
                buf.extend_from_slice(b"          <Seq-loc_int>\n");
                buf.extend_from_slice(b"            <Seq-interval>\n");
                buf.extend_from_slice(b"              <Seq-interval_from>");
                write_u32_fast(buf, iv.from);
                buf.extend_from_slice(b"</Seq-interval_from>\n");
                buf.extend_from_slice(b"              <Seq-interval_to>");
                write_u32_fast(buf, iv.to);
                buf.extend_from_slice(b"</Seq-interval_to>\n");
                buf.extend_from_slice(b"              <Seq-interval_id>\n");
                write_xml_seq_id(buf, id, b"                ");
                buf.extend_from_slice(b"              </Seq-interval_id>\n");
                buf.extend_from_slice(b"            </Seq-interval>\n");
                buf.extend_from_slice(b"          </Seq-loc_int>\n");
            } else {
                buf.extend_from_slice(b"          <Seq-loc_packed-int>\n");
                buf.extend_from_slice(b"            <Packed-seqint>\n");
                for iv in intervals {
                    buf.extend_from_slice(b"              <Seq-interval>\n");
                    buf.extend_from_slice(b"                <Seq-interval_from>");
                    write_u32_fast(buf, iv.from);
                    buf.extend_from_slice(b"</Seq-interval_from>\n");
                    buf.extend_from_slice(b"                <Seq-interval_to>");
                    write_u32_fast(buf, iv.to);
                    buf.extend_from_slice(b"</Seq-interval_to>\n");
                    buf.extend_from_slice(b"                <Seq-interval_id>\n");
                    write_xml_seq_id(buf, id, b"                  ");
                    buf.extend_from_slice(b"                </Seq-interval_id>\n");
                    buf.extend_from_slice(b"              </Seq-interval>\n");
                }
                buf.extend_from_slice(b"            </Packed-seqint>\n");
                buf.extend_from_slice(b"          </Seq-loc_packed-int>\n");
            }
            buf.extend_from_slice(b"        </Seq-loc>\n");
        }
        MaskOutFmt::Asn1Bin => {
            if intervals.len() == 1 {
                ber_ctx_open(buf, 3);
                ber_seq_interval(buf, intervals[0], id);
                ber_eoc(buf);
            } else {
                ber_ctx_open(buf, 4);
                ber_seq_open(buf);
                for iv in intervals {
                    ber_seq_interval(buf, *iv, id);
                }
                ber_eoc(buf);
                ber_eoc(buf);
            }
        }
        MaskOutFmt::Fasta => {
            // Handled directly when input is FASTA.
        }
    }
}

fn write_header(buf: &mut Vec<u8>, fmt: MaskOutFmt, algo: MaskAlgo, options: &str) {
    match fmt {
        MaskOutFmt::Interval | MaskOutFmt::Fasta => {}
        MaskOutFmt::Asn1Text => {
            buf.extend_from_slice(b"Blast-db-mask-info ::= {\n  algo-id 0,\n  algo-program ");
            buf.extend_from_slice(algo.name().as_bytes());
            buf.extend_from_slice(b",\n  algo-options ");
            write_asn1_quoted(buf, options);
            buf.extend_from_slice(b",\n  masks {\n    masks {\n");
        }
        MaskOutFmt::Xml => {
            buf.extend_from_slice(
                b"<?xml version=\"1.0\"?>\n<!DOCTYPE Blast-db-mask-info PUBLIC \"-//NCBI//NCBI BlastDL/EN\" \"NCBI_BlastDL.dtd\">\n<Blast-db-mask-info>\n  <Blast-db-mask-info_algo-id>0</Blast-db-mask-info_algo-id>\n  <Blast-db-mask-info_algo-program>\n    <Blast-filter-program value=\"",
            );
            buf.extend_from_slice(algo.name().as_bytes());
            buf.extend_from_slice(b"\">");
            write_u32_fast(buf, algo.id_num() as u32);
            buf.extend_from_slice(b"</Blast-filter-program>\n  </Blast-db-mask-info_algo-program>\n  <Blast-db-mask-info_algo-options>");
            write_xml_escaped(buf, options);
            buf.extend_from_slice(b"</Blast-db-mask-info_algo-options>\n  <Blast-db-mask-info_masks>\n    <Blast-mask-list>\n      <Blast-mask-list_masks>\n");
        }
        MaskOutFmt::Asn1Bin => {
            ber_seq_open(buf);
            ber_ctx_open(buf, 0);
            ber_int_u64(buf, 0);
            ber_eoc(buf);
            ber_ctx_open(buf, 1);
            ber_int_u64(buf, algo.id_num() as u64);
            ber_eoc(buf);
            ber_ctx_open(buf, 2);
            ber_visible_str(buf, options);
            ber_eoc(buf);
            ber_ctx_open(buf, 3);
            ber_seq_open(buf);
            ber_ctx_open(buf, 0);
            ber_seq_open(buf);
        }
    }
}

fn write_trailer(buf: &mut Vec<u8>, fmt: MaskOutFmt, any_written: bool) {
    match fmt {
        MaskOutFmt::Interval | MaskOutFmt::Fasta => {}
        MaskOutFmt::Asn1Text => {
            if any_written {
                buf.push(b'\n');
            }
            buf.extend_from_slice(b"    },\n    more FALSE\n  }\n}\n");
        }
        MaskOutFmt::Xml => {
            buf.extend_from_slice(
                b"      </Blast-mask-list_masks>\n      <Blast-mask-list_more value=\"false\"/>\n    </Blast-mask-list>\n  </Blast-db-mask-info_masks>\n</Blast-db-mask-info>\n",
            );
        }
        MaskOutFmt::Asn1Bin => {
            ber_eoc(buf); // end masks SEQUENCE OF
            ber_eoc(buf); // end [0]
            ber_ctx_open(buf, 1);
            buf.extend_from_slice(&[0x01, 0x01, 0x00]); // BOOLEAN FALSE
            ber_eoc(buf);
            ber_eoc(buf); // end Blast-mask-list
            ber_eoc(buf); // end [3]
            ber_eoc(buf); // end Blast-db-mask-info
        }
    }
}

pub fn run(opts: &ConvertOpts) -> Result<(), String> {
    let input = InputBuf::open(&opts.input)
        .map_err(|e| format!("cannot open input '{}': {e}", opts.input))?;
    let data = input.as_bytes();
    let eff_in_format = opts.in_format.unwrap_or_else(|| detect_in_format(data));

    let mut out_writer: Box<dyn Write> = if opts.output == "-" {
        Box::new(BufWriter::with_capacity(1 << 20, io::stdout()))
    } else {
        let f = File::create(&opts.output)
            .map_err(|e| format!("cannot create output '{}': {e}", opts.output))?;
        Box::new(BufWriter::with_capacity(1 << 20, f))
    };

    if opts.outfmt == MaskOutFmt::Fasta && eff_in_format == MaskInFmt::Fasta {
        out_writer.write_all(data).map_err(|e| e.to_string())?;
        out_writer.flush().map_err(|e| e.to_string())?;
        return Ok(());
    }

    let mut header = Vec::with_capacity(512);
    write_header(&mut header, opts.outfmt, opts.algo, &opts.options);
    out_writer.write_all(&header).map_err(|e| e.to_string())?;

    let mut any_written = false;

    if eff_in_format == MaskInFmt::Interval {
        let seqs = parse_interval_file(data, opts.parse_seqids)?;
        let mut buf = Vec::with_capacity(64 * 1024);
        for (pid, ivs) in seqs {
            let mut local_first = !any_written;
            format_seq_mask_entry(&mut buf, opts.outfmt, &pid, &ivs, &mut local_first);
            if !buf.is_empty() {
                any_written = true;
            }
        }
        out_writer.write_all(&buf).map_err(|e| e.to_string())?;
    } else {
        let spans = index_fasta_records(data, opts.simd);
        let n_seqs = spans.len();

        // Optional GPU offload for large FASTA inputs.
        let mut gpu_done = false;
        if opts.use_gpu || (opts.auto_gpu && data.len() >= 1_000_000) {
            if let Some(shim) = CudaShim::try_load(opts.cuda_lib.as_deref()) {
                let starts: Vec<u64> = spans.iter().map(|s| s.body_start as u64).collect();
                let ends: Vec<u64> = spans.iter().map(|s| s.body_end as u64).collect();
                let gpu_res = if n_seqs == 1 {
                    shim.scan_lower_runs(
                        opts.gpu_id,
                        &data[spans[0].body_start..spans[0].body_end],
                    )
                    .map(|(ivs, _)| {
                        let offs = vec![0u64, ivs.len() as u64];
                        (ivs, offs)
                    })
                } else {
                    shim.scan_fasta_batch(opts.gpu_id, data, &starts, &ends)
                };
                if let Ok((intervals, offsets)) = gpu_res {
                    let mut buf = Vec::with_capacity((intervals.len() * 64).max(4096));
                    for i in 0..n_seqs {
                        let a = offsets[i] as usize;
                        let b = offsets[i + 1] as usize;
                        if a == b {
                            continue;
                        }
                        let pid = parse_seq_id(
                            (i + 1) as u32,
                            &data[spans[i].hdr_start..spans[i].hdr_end],
                            opts.parse_seqids,
                        );
                        let mut local_first = !any_written;
                        format_seq_mask_entry(
                            &mut buf,
                            opts.outfmt,
                            &pid,
                            &intervals[a..b],
                            &mut local_first,
                        );
                        if !local_first {
                            any_written = true;
                        }
                    }
                    out_writer.write_all(&buf).map_err(|e| e.to_string())?;
                    gpu_done = true;
                } else if opts.use_gpu {
                    return Err("GPU scan failed on CUDA device".to_string());
                }
            } else if opts.use_gpu {
                return Err("no CUDA device/library available for --device gpu".to_string());
            }
        }

        if !gpu_done {
            let n_threads = opts.threads.max(1).min(n_seqs.max(1));
            if n_threads == 1 || n_seqs < 16 || data.len() < 128 * 1024 {
                let mut ivs: Vec<BfInterval> = Vec::with_capacity(256);
                let mut buf: Vec<u8> = Vec::with_capacity(1 << 20);
                for (i, sp) in spans.iter().enumerate() {
                    ivs.clear();
                    let _ = scan_lower_runs(opts.simd, &data[sp.body_start..sp.body_end], &mut ivs);
                    if ivs.is_empty() {
                        continue;
                    }
                    let pid = parse_seq_id(
                        (i + 1) as u32,
                        &data[sp.hdr_start..sp.hdr_end],
                        opts.parse_seqids,
                    );
                    let mut local_first = !any_written;
                    format_seq_mask_entry(&mut buf, opts.outfmt, &pid, &ivs, &mut local_first);
                    if !local_first {
                        any_written = true;
                    }
                    if buf.len() >= (1 << 20) {
                        out_writer.write_all(&buf).map_err(|e| e.to_string())?;
                        buf.clear();
                    }
                }
                if !buf.is_empty() {
                    out_writer.write_all(&buf).map_err(|e| e.to_string())?;
                }
            } else {
                // Parallel scan + pre-format preserving 100% exact input order.
                let total_bytes = data.len().max(1);
                let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(n_threads);
                let mut cur = 0usize;
                for t in 0..n_threads {
                    if cur >= n_seqs {
                        break;
                    }
                    let target_end = ((t + 1) * total_bytes) / n_threads;
                    let mut end = cur + 1;
                    while end < n_seqs && spans[end].body_end < target_end {
                        end += 1;
                    }
                    if t + 1 == n_threads {
                        end = n_seqs;
                    }
                    ranges.push((cur, end));
                    cur = end;
                }

                let simd = opts.simd;
                let outfmt = opts.outfmt;
                let parse_seqids = opts.parse_seqids;
                let spans_ref = &spans;

                let results: Vec<(Vec<u8>, bool)> = thread::scope(|scope| {
                    let handles: Vec<_> = ranges
                        .iter()
                        .map(|&(lo, hi)| {
                            scope.spawn(move || {
                                let mut ivs = Vec::with_capacity(256);
                                let mut buf = Vec::with_capacity(64 * 1024);
                                let mut chunk_first = true;
                                for i in lo..hi {
                                    let sp = &spans_ref[i];
                                    ivs.clear();
                                    let _ = scan_lower_runs(
                                        simd,
                                        &data[sp.body_start..sp.body_end],
                                        &mut ivs,
                                    );
                                    if ivs.is_empty() {
                                        continue;
                                    }
                                    let pid = parse_seq_id(
                                        (i + 1) as u32,
                                        &data[sp.hdr_start..sp.hdr_end],
                                        parse_seqids,
                                    );
                                    format_seq_mask_entry(
                                        &mut buf,
                                        outfmt,
                                        &pid,
                                        &ivs,
                                        &mut chunk_first,
                                    );
                                }
                                let has_any = !buf.is_empty();
                                (buf, has_any)
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });

                for (buf, has_any) in results {
                    if !has_any {
                        continue;
                    }
                    if any_written && opts.outfmt == MaskOutFmt::Asn1Text {
                        out_writer.write_all(b",\n").map_err(|e| e.to_string())?;
                    }
                    out_writer.write_all(&buf).map_err(|e| e.to_string())?;
                    any_written = true;
                }
            }
        }
    }

    let mut trailer = Vec::with_capacity(256);
    write_trailer(&mut trailer, opts.outfmt, any_written);
    out_writer.write_all(&trailer).map_err(|e| e.to_string())?;
    out_writer.flush().map_err(|e| e.to_string())?;
    Ok(())
}
