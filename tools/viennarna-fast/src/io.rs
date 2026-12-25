use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct FastaRecord {
    pub header: Option<String>,
    pub seq: String,
}

#[derive(Clone, Debug)]
pub struct EvalRecord {
    pub header: Option<String>,
    pub seq: String,
    pub structure: String,
}

/// Minimal clean-room RFC 1952 gzip + RFC 1951 DEFLATE reader (pure Rust std, zero external crates).
pub fn read_file_maybe_gz(path: &Path) -> io::Result<Vec<u8>> {
    let mut f = File::open(path)?;
    let mut raw = Vec::new();
    f.read_to_end(&mut raw)?;
    if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        gunzip(&raw).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    } else {
        Ok(raw)
    }
}

pub fn read_stdin_all() -> io::Result<Vec<u8>> {
    let mut raw = Vec::new();
    io::stdin().read_to_end(&mut raw)?;
    if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        gunzip(&raw).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    } else {
        Ok(raw)
    }
}

pub fn parse_fold_records(data: &[u8]) -> Result<Vec<FastaRecord>, String> {
    let mut records = Vec::new();
    let reader = BufReader::new(data);
    let mut cur_header: Option<String> = None;
    let mut cur_seq = String::new();
    let mut fasta_mode = false;

    for line_res in reader.lines() {
        let line = line_res.map_err(|e| e.to_string())?;
        let trimmed = line.trim();
        if trimmed == "@" {
            break;
        }
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('>') {
            fasta_mode = true;
            if cur_header.is_some() || !cur_seq.is_empty() {
                records.push(FastaRecord {
                    header: cur_header.take(),
                    seq: std::mem::take(&mut cur_seq),
                });
            }
            cur_header = Some(trimmed.to_string());
        } else if fasta_mode {
            cur_seq.push_str(trimmed);
        } else {
            records.push(FastaRecord {
                header: None,
                seq: trimmed.to_string(),
            });
        }
    }
    if cur_header.is_some() || !cur_seq.is_empty() {
        records.push(FastaRecord {
            header: cur_header,
            seq: cur_seq,
        });
    }
    Ok(records)
}

pub fn parse_eval_records(data: &[u8]) -> Result<Vec<EvalRecord>, String> {
    let mut records = Vec::new();
    let reader = BufReader::new(data);
    let mut lines = Vec::new();
    for line_res in reader.lines() {
        let line = line_res.map_err(|e| e.to_string())?;
        let trimmed = line.trim();
        if trimmed == "@" {
            break;
        }
        if trimmed.is_empty() {
            continue;
        }
        lines.push(trimmed.to_string());
    }
    let mut idx = 0usize;
    while idx < lines.len() {
        let header = if lines[idx].starts_with('>') {
            let h = lines[idx].clone();
            idx += 1;
            Some(h)
        } else {
            None
        };
        if idx + 1 >= lines.len() {
            return Err("incomplete RNAeval input: missing structure line".to_string());
        }
        let seq = lines[idx].clone();
        // Strip optional trailing energy comment in structure line (e.g. "(((...))) (-2.10)")
        let struct_line = lines[idx + 1]
            .split_whitespace()
            .next()
            .unwrap_or("")
            .to_string();
        idx += 2;
        records.push(EvalRecord {
            header,
            seq,
            structure: struct_line,
        });
    }
    Ok(records)
}

// --- Pure-Rust RFC 1952 + RFC 1951 DEFLATE decompressor ---

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bitbuf: u64,
    bitcnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            bitbuf: 0,
            bitcnt: 0,
        }
    }
    #[inline]
    fn fill(&mut self, n: u32) -> Result<(), String> {
        while self.bitcnt < n {
            if self.pos >= self.data.len() {
                return Err("unexpected EOF in deflate stream".into());
            }
            self.bitbuf |= (self.data[self.pos] as u64) << self.bitcnt;
            self.pos += 1;
            self.bitcnt += 8;
        }
        Ok(())
    }
    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.fill(n)?;
        let val = (self.bitbuf & ((1u64 << n) - 1)) as u32;
        self.bitbuf >>= n;
        self.bitcnt -= n;
        Ok(val)
    }
    fn align_byte(&mut self) {
        let rem = self.bitcnt & 7;
        self.bitbuf >>= rem;
        self.bitcnt -= rem;
    }
    fn read_u16_aligned(&mut self) -> Result<u16, String> {
        self.align_byte();
        let lo = self.read_bits(8)?;
        let hi = self.read_bits(8)?;
        Ok((lo | (hi << 8)) as u16)
    }
}

struct HuffTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn build(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l as usize >= 16 {
                return Err("invalid huffman code length".into());
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for bits in 1..16 {
            offsets[bits] = total;
            total += counts[bits];
        }
        let mut symbols = vec![0u16; total as usize];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let idx = offsets[l as usize] as usize;
                offsets[l as usize] += 1;
                symbols[idx] = sym as u16;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..16 {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid huffman code".into())
    }
}

fn inflate_stream(br: &mut BitReader<'_>, out: &mut Vec<u8>) -> Result<(), String> {
    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        if btype == 0 {
            let len = br.read_u16_aligned()? as usize;
            let nlen = br.read_u16_aligned()? as usize;
            if (len ^ 0xffff) != nlen {
                return Err("corrupt stored deflate block".into());
            }
            for _ in 0..len {
                out.push(br.read_bits(8)? as u8);
            }
        } else if btype == 1 || btype == 2 {
            let (lit_tbl, dist_tbl) = if btype == 1 {
                let mut lit_len = [0u8; 288];
                for x in &mut lit_len[0..144] { *x = 8; }
                for x in &mut lit_len[144..256] { *x = 9; }
                for x in &mut lit_len[256..280] { *x = 7; }
                for x in &mut lit_len[280..288] { *x = 8; }
                let dist_len = [5u8; 32];
                (HuffTable::build(&lit_len)?, HuffTable::build(&dist_len)?)
            } else {
                let hlit = br.read_bits(5)? as usize + 257;
                let hdist = br.read_bits(5)? as usize + 1;
                let hclen = br.read_bits(4)? as usize + 4;
                let mut cl_lens = [0u8; 19];
                for i in 0..hclen {
                    cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                }
                let cl_tbl = HuffTable::build(&cl_lens)?;
                let mut all_lens = Vec::with_capacity(hlit + hdist);
                while all_lens.len() < hlit + hdist {
                    let sym = cl_tbl.decode(br)?;
                    match sym {
                        0..=15 => all_lens.push(sym as u8),
                        16 => {
                            let rep = br.read_bits(2)? as usize + 3;
                            let prev = *all_lens.last().ok_or("invalid repeat in huffman")?;
                            for _ in 0..rep { all_lens.push(prev); }
                        }
                        17 => {
                            let rep = br.read_bits(3)? as usize + 3;
                            all_lens.extend(std::iter::repeat_n(0, rep));
                        }
                        18 => {
                            let rep = br.read_bits(7)? as usize + 11;
                            all_lens.extend(std::iter::repeat_n(0, rep));
                        }
                        _ => return Err("invalid code length symbol".into()),
                    }
                }
                (
                    HuffTable::build(&all_lens[..hlit])?,
                    HuffTable::build(&all_lens[hlit..hlit + hdist])?,
                )
            };
            loop {
                let sym = lit_tbl.decode(br)?;
                if sym < 256 {
                    out.push(sym as u8);
                } else if sym == 256 {
                    break;
                } else {
                    let li = (sym - 257) as usize;
                    if li >= LEN_BASE.len() {
                        return Err("invalid length symbol".into());
                    }
                    let length = LEN_BASE[li] as usize + br.read_bits(LEN_EXTRA[li])? as usize;
                    let di = dist_tbl.decode(br)? as usize;
                    if di >= DIST_BASE.len() {
                        return Err("invalid distance symbol".into());
                    }
                    let dist = DIST_BASE[di] as usize + br.read_bits(DIST_EXTRA[di])? as usize;
                    if dist > out.len() {
                        return Err("deflate back-reference out of bounds".into());
                    }
                    let start = out.len() - dist;
                    for k in 0..length {
                        let b = out[start + k];
                        out.push(b);
                    }
                }
            }
        } else {
            return Err("invalid deflate block type 3".into());
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(())
}

pub fn gunzip(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        if pos + 10 > data.len() || data[pos] != 0x1f || data[pos + 1] != 0x8b {
            return Err("invalid gzip header".into());
        }
        if data[pos + 2] != 8 {
            return Err("unsupported gzip compression method".into());
        }
        let flg = data[pos + 3];
        pos += 10;
        if (flg & 0x04) != 0 {
            if pos + 2 > data.len() { return Err("truncated gzip extra".into()); }
            let xlen = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
            pos += 2 + xlen;
        }
        if (flg & 0x08) != 0 {
            while pos < data.len() && data[pos] != 0 { pos += 1; }
            pos += 1;
        }
        if (flg & 0x10) != 0 {
            while pos < data.len() && data[pos] != 0 { pos += 1; }
            pos += 1;
        }
        if (flg & 0x02) != 0 {
            pos += 2;
        }
        if pos > data.len() {
            return Err("truncated gzip header".into());
        }
        let mut br = BitReader::new(data, pos);
        inflate_stream(&mut br, &mut out)?;
        br.align_byte();
        let consumed_bytes = br.pos - (br.bitcnt as usize / 8);
        pos = consumed_bytes + 8; // skip CRC32 + ISIZE
        if pos > data.len() {
            return Err("truncated gzip trailer".into());
        }
    }
    Ok(out)
}
