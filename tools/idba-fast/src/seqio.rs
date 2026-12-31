use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::mpsc;

use crate::gzip;
use crate::simd;

#[derive(Clone)]
pub struct ReadLib {
    /// Concatenated 2-bit encoded bases (0=A, 1=C, 2=G, 3=T, 4=other/N).
    pub data: Vec<u8>,
    /// Start offset of each read in `data` (length = num_reads + 1).
    pub offsets: Vec<usize>,
}

impl ReadLib {
    pub fn new() -> Self {
        Self {
            data: Vec::new(),
            offsets: vec![0],
        }
    }

    pub fn num_reads(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    pub fn total_bases(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn read_slice(&self, idx: usize) -> &[u8] {
        let s = self.offsets[idx];
        let e = self.offsets[idx + 1];
        &self.data[s..e]
    }

    pub fn push_ascii(&mut self, seq: &[u8]) {
        let start = self.data.len();
        self.data.resize(start + seq.len(), 0);
        if !seq.is_empty() {
            let mut tmp = Vec::new();
            simd::encode_2bit_into(seq, &mut tmp);
            self.data[start..start + seq.len()].copy_from_slice(&tmp);
        }
        self.offsets.push(self.data.len());
    }

    pub fn append_encoded_batch(&mut self, ascii_seqs: &[&[u8]]) {
        let mut total_add = 0usize;
        for s in ascii_seqs {
            total_add += s.len();
        }
        let mut flat = Vec::with_capacity(total_add);
        for s in ascii_seqs {
            flat.extend_from_slice(s);
        }
        let enc = simd::encode_2bit(&flat);
        let mut cursor = 0usize;
        self.data.reserve(enc.len());
        self.offsets.reserve(ascii_seqs.len());
        for s in ascii_seqs {
            let n = s.len();
            self.data.extend_from_slice(&enc[cursor..cursor + n]);
            cursor += n;
            self.offsets.push(self.data.len());
        }
    }
}

impl Default for ReadLib {
    fn default() -> Self {
        Self::new()
    }
}

type PlainStream = BufReader<io::Chain<io::Cursor<Vec<u8>>, File>>;

enum OpenedInput {
    Plain(PlainStream, usize),
    Inflated(Vec<u8>),
}

/// Probe up to 2 magic bytes from an already-opened `File` (accumulating across short reads
/// and `EINTR`), returning either a live streaming `BufReader` preserving those bytes or the
/// inflated gzip payload. Does not reopen the path.
fn probe_opened_file(path: &Path, mut f: File) -> Result<OpenedInput, String> {
    let file_len = f.metadata().map(|m| m.len() as usize).unwrap_or(0);
    let mut magic = [0u8; 2];
    let mut got = 0usize;
    while got < 2 {
        match f.read(&mut magic[got..]) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("failed to read {}: {}", path.display(), e)),
        }
    }
    if got == 2 && magic[0] == 0x1f && magic[1] == 0x8b {
        let mut raw = Vec::with_capacity(file_len.max(4096));
        raw.extend_from_slice(&magic);
        f.read_to_end(&mut raw)
            .map_err(|e| format!("failed to read {}: {}", path.display(), e))?;
        let inflated = gzip::inflate_gzip(&raw)
            .map_err(|e| format!("failed to read {}: {}", path.display(), e))?;
        Ok(OpenedInput::Inflated(inflated))
    } else {
        let chained = io::Cursor::new(magic[..got].to_vec()).chain(f);
        Ok(OpenedInput::Plain(
            BufReader::with_capacity(1 << 18, chained),
            file_len,
        ))
    }
}

/// Open `path` once and classify as plain or gzip without double-opening.
fn open_input_single(path: &Path) -> Result<OpenedInput, String> {
    let f = File::open(path).map_err(|e| format!("failed to open {}: {}", path.display(), e))?;
    probe_opened_file(path, f)
}

pub fn load_reads_fastx(path: &Path) -> Result<ReadLib, String> {
    match open_input_single(path)? {
        OpenedInput::Plain(br, file_len) => load_reads_fastx_streaming(path, br, file_len),
        OpenedInput::Inflated(raw) => {
            let mut lib = ReadLib::new();
            let mut ascii_buf: Vec<u8> = Vec::with_capacity(raw.len() / 2 + 16);
            let mut lens: Vec<usize> = Vec::with_capacity(1024);

            let first = raw.iter().copied().find(|b| !b.is_ascii_whitespace());
            match first {
                None => return Ok(lib),
                Some(b'>') => parse_fasta_into(&raw, &mut ascii_buf, &mut lens)?,
                Some(b'@') => parse_fastq_into(&raw, &mut ascii_buf, &mut lens)?,
                Some(other) => {
                    return Err(format!(
                        "unrecognized FASTA/FASTQ header byte 0x{:02x} in {}",
                        other,
                        path.display()
                    ));
                }
            }
            drop(raw);

            lib.data = simd::encode_2bit(&ascii_buf);
            drop(ascii_buf);
            lib.offsets.reserve(lens.len());
            let mut off = 0usize;
            for l in lens {
                off += l;
                lib.offsets.push(off);
            }
            Ok(lib)
        }
    }
}

fn load_reads_fastx_streaming<R: BufRead>(path: &Path, mut br: R, file_len: usize) -> Result<ReadLib, String> {

    let mut lib = ReadLib::new();
    lib.data.reserve(file_len / 2 + 64);

    let mut line = Vec::with_capacity(512);
    let first_byte = loop {
        line.clear();
        let n = br
            .read_until(b'\n', &mut line)
            .map_err(|e| format!("read error in {}: {}", path.display(), e))?;
        if n == 0 {
            return Ok(lib);
        }
        trim_line_end(&mut line);
        if let Some(&b) = line.iter().find(|&&c| !c.is_ascii_whitespace()) {
            break b;
        }
    };

    let mut batch_ascii = Vec::with_capacity(1 << 20);
    let mut enc_scratch = Vec::with_capacity(1 << 20);
    let flush_batch = |batch: &mut Vec<u8>, scratch: &mut Vec<u8>, data: &mut Vec<u8>| {
        if !batch.is_empty() {
            simd::encode_2bit_into(batch, scratch);
            data.extend_from_slice(scratch);
            batch.clear();
        }
    };

    match first_byte {
        b'>' => {
            let mut cur_len = 0usize;
            let mut in_seq = true;
            loop {
                line.clear();
                let n = br
                    .read_until(b'\n', &mut line)
                    .map_err(|e| format!("read error in {}: {}", path.display(), e))?;
                if n == 0 {
                    break;
                }
                trim_line_end(&mut line);
                if line.is_empty() {
                    continue;
                }
                if line[0] == b'>' {
                    if in_seq {
                        let prev = *lib.offsets.last().unwrap_or(&0);
                        lib.offsets.push(prev + cur_len);
                        cur_len = 0;
                    }
                    in_seq = true;
                } else if in_seq {
                    batch_ascii.extend_from_slice(&line);
                    cur_len += line.len();
                    if batch_ascii.len() >= (1 << 20) {
                        flush_batch(&mut batch_ascii, &mut enc_scratch, &mut lib.data);
                    }
                }
            }
            if in_seq {
                let prev = *lib.offsets.last().unwrap_or(&0);
                lib.offsets.push(prev + cur_len);
            }
        }
        b'@' => {
            // `line` already holds the first '@' header line.
            let mut have_header = true;
            loop {
                if !have_header {
                    line.clear();
                    let n = br
                        .read_until(b'\n', &mut line)
                        .map_err(|e| format!("read error in {}: {}", path.display(), e))?;
                    if n == 0 {
                        break;
                    }
                    trim_line_end(&mut line);
                    if line.is_empty() {
                        continue;
                    }
                    if line[0] != b'@' {
                        return Err("malformed FASTQ: expected '@' header line".to_string());
                    }
                }
                have_header = false;

                line.clear();
                if br
                    .read_until(b'\n', &mut line)
                    .map_err(|e| format!("read error in {}: {}", path.display(), e))?
                    == 0
                {
                    return Err("malformed FASTQ: truncated after header".to_string());
                }
                trim_line_end(&mut line);
                batch_ascii.extend_from_slice(&line);
                let prev = *lib.offsets.last().unwrap_or(&0);
                lib.offsets.push(prev + line.len());
                if batch_ascii.len() >= (1 << 20) {
                    flush_batch(&mut batch_ascii, &mut enc_scratch, &mut lib.data);
                }

                line.clear();
                if br
                    .read_until(b'\n', &mut line)
                    .map_err(|e| format!("read error in {}: {}", path.display(), e))?
                    == 0
                {
                    return Err("malformed FASTQ: truncated before '+' line".to_string());
                }
                line.clear();
                if br
                    .read_until(b'\n', &mut line)
                    .map_err(|e| format!("read error in {}: {}", path.display(), e))?
                    == 0
                {
                    return Err("malformed FASTQ: truncated before quality line".to_string());
                }
            }
        }
        other => {
            return Err(format!(
                "unrecognized FASTA/FASTQ header byte 0x{:02x} in {}",
                other,
                path.display()
            ));
        }
    }

    flush_batch(&mut batch_ascii, &mut enc_scratch, &mut lib.data);
    Ok(lib)
}

fn parse_fasta_into(raw: &[u8], ascii_buf: &mut Vec<u8>, lens: &mut Vec<usize>) -> Result<(), String> {
    let mut in_seq = false;
    let mut cur_len = 0usize;
    for line in raw.split(|&b| b == b'\n') {
        let line = trim_cr(line);
        if line.is_empty() {
            continue;
        }
        if line[0] == b'>' {
            if in_seq {
                lens.push(cur_len);
                cur_len = 0;
            }
            in_seq = true;
        } else if in_seq {
            ascii_buf.extend_from_slice(line);
            cur_len += line.len();
        }
    }
    if in_seq {
        lens.push(cur_len);
    }
    Ok(())
}

fn parse_fastq_into(raw: &[u8], ascii_buf: &mut Vec<u8>, lens: &mut Vec<usize>) -> Result<(), String> {
    let mut pos = 0usize;
    let n = raw.len();
    while pos < n {
        // skip blank lines
        while pos < n && (raw[pos] == b'\n' || raw[pos] == b'\r') {
            pos += 1;
        }
        if pos >= n {
            break;
        }
        if raw[pos] != b'@' {
            return Err("malformed FASTQ: expected '@' header line".to_string());
        }
        let h_end = memchr_nl(raw, pos);
        pos = h_end + 1;
        if pos > n {
            return Err("malformed FASTQ: truncated after header".to_string());
        }
        let s_end = memchr_nl(raw, pos);
        let seq = trim_cr(&raw[pos..s_end]);
        ascii_buf.extend_from_slice(seq);
        lens.push(seq.len());
        pos = s_end + 1;
        if pos > n {
            return Err("malformed FASTQ: truncated before '+' line".to_string());
        }
        let p_end = memchr_nl(raw, pos);
        pos = p_end + 1;
        if pos > n {
            return Err("malformed FASTQ: truncated before quality line".to_string());
        }
        let q_end = memchr_nl(raw, pos);
        pos = q_end + 1;
    }
    Ok(())
}

#[inline]
fn memchr_nl(buf: &[u8], start: usize) -> usize {
    let mut i = start;
    while i < buf.len() && buf[i] != b'\n' {
        i += 1;
    }
    i
}

#[inline]
fn trim_cr(line: &[u8]) -> &[u8] {
    if let Some(&b'\r') = line.last() {
        &line[..line.len() - 1]
    } else {
        line
    }
}

#[inline]
fn contains_n(seq: &[u8]) -> bool {
    seq.iter().any(|&b| b == b'N' || b == b'n')
}

struct FqRec<'a> {
    header: &'a [u8],
    seq: &'a [u8],
}

fn parse_fastq_records(raw: &[u8]) -> Result<Vec<FqRec<'_>>, String> {
    let mut recs = Vec::new();
    let mut pos = 0usize;
    let n = raw.len();
    while pos < n {
        while pos < n && (raw[pos] == b'\n' || raw[pos] == b'\r') {
            pos += 1;
        }
        if pos >= n {
            break;
        }
        if raw[pos] != b'@' {
            return Err("malformed FASTQ record: missing '@'".to_string());
        }
        let h_end = memchr_nl(raw, pos);
        let header = trim_cr(&raw[pos + 1..h_end]);
        pos = h_end + 1;
        if pos > n {
            return Err("malformed FASTQ record: truncated sequence".to_string());
        }
        let s_end = memchr_nl(raw, pos);
        let seq = trim_cr(&raw[pos..s_end]);
        pos = s_end + 1;
        if pos > n {
            return Err("malformed FASTQ record: truncated '+' line".to_string());
        }
        let p_end = memchr_nl(raw, pos);
        pos = p_end + 1;
        if pos > n {
            return Err("malformed FASTQ record: truncated quality".to_string());
        }
        let q_end = memchr_nl(raw, pos);
        pos = q_end + 1;
        recs.push(FqRec { header, seq });
    }
    Ok(recs)
}

struct StreamFqRecord {
    header: Vec<u8>,
    seq: Vec<u8>,
    plus: Vec<u8>,
    qual: Vec<u8>,
}

impl StreamFqRecord {
    fn new() -> Self {
        Self {
            header: Vec::with_capacity(128),
            seq: Vec::with_capacity(256),
            plus: Vec::with_capacity(64),
            qual: Vec::with_capacity(256),
        }
    }

    fn next_from<R: BufRead>(&mut self, r: &mut R) -> Result<bool, String> {
        loop {
            self.header.clear();
            let n = r
                .read_until(b'\n', &mut self.header)
                .map_err(|e| format!("read error: {}", e))?;
            if n == 0 {
                return Ok(false);
            }
            trim_line_end(&mut self.header);
            if !self.header.is_empty() {
                break;
            }
        }
        if self.header[0] != b'@' {
            return Err("malformed FASTQ record: missing '@'".to_string());
        }
        self.seq.clear();
        if r.read_until(b'\n', &mut self.seq)
            .map_err(|e| format!("read error: {}", e))?
            == 0
        {
            return Err("malformed FASTQ record: truncated sequence".to_string());
        }
        trim_line_end(&mut self.seq);
        self.plus.clear();
        if r.read_until(b'\n', &mut self.plus)
            .map_err(|e| format!("read error: {}", e))?
            == 0
        {
            return Err("malformed FASTQ record: truncated '+' line".to_string());
        }
        self.qual.clear();
        if r.read_until(b'\n', &mut self.qual)
            .map_err(|e| format!("read error: {}", e))?
            == 0
        {
            return Err("malformed FASTQ record: truncated quality".to_string());
        }
        Ok(true)
    }
}

#[inline]
fn trim_line_end(buf: &mut Vec<u8>) {
    if buf.last() == Some(&b'\n') {
        buf.pop();
    }
    if buf.last() == Some(&b'\r') {
        buf.pop();
    }
}

type FqBatch = Vec<(Vec<u8>, Vec<u8>)>;

fn stream_fq_to_channel(path: &Path, tx: mpsc::Sender<Result<FqBatch, String>>) {
    const BATCH_CAP: usize = 256;
    let opened = match open_input_single(path) {
        Ok(o) => o,
        Err(e) => {
            let _ = tx.send(Err(e));
            return;
        }
    };
    match opened {
        OpenedInput::Plain(mut br, _) => {
            let mut rec = StreamFqRecord::new();
            let mut batch = Vec::with_capacity(BATCH_CAP);
            loop {
                match rec.next_from(&mut br) {
                    Ok(true) => {
                        batch.push((rec.header[1..].to_vec(), rec.seq.clone()));
                        if batch.len() >= BATCH_CAP {
                            let send_batch = std::mem::replace(&mut batch, Vec::with_capacity(BATCH_CAP));
                            if tx.send(Ok(send_batch)).is_err() {
                                return;
                            }
                        }
                    }
                    Ok(false) => {
                        if !batch.is_empty() {
                            let _ = tx.send(Ok(batch));
                        }
                        return;
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        return;
                    }
                }
            }
        }
        OpenedInput::Inflated(raw) => {
            let recs = match parse_fastq_records(&raw) {
                Ok(r) => r,
                Err(e) => {
                    let _ = tx.send(Err(e));
                    return;
                }
            };
            let mut batch = Vec::with_capacity(BATCH_CAP);
            for r in recs {
                batch.push((r.header.to_vec(), r.seq.to_vec()));
                if batch.len() >= BATCH_CAP {
                    let send_batch = std::mem::replace(&mut batch, Vec::with_capacity(BATCH_CAP));
                    if tx.send(Ok(send_batch)).is_err() {
                        return;
                    }
                }
            }
            if !batch.is_empty() {
                let _ = tx.send(Ok(batch));
            }
        }
    }
}

struct ChannelFqIter {
    rx: mpsc::Receiver<Result<FqBatch, String>>,
    buf: VecDeque<(Vec<u8>, Vec<u8>)>,
    eof: bool,
}

impl ChannelFqIter {
    fn new(rx: mpsc::Receiver<Result<FqBatch, String>>) -> Self {
        Self {
            rx,
            buf: VecDeque::new(),
            eof: false,
        }
    }

    fn next_rec(&mut self) -> Result<Option<(Vec<u8>, Vec<u8>)>, String> {
        loop {
            if let Some(item) = self.buf.pop_front() {
                return Ok(Some(item));
            }
            if self.eof {
                return Ok(None);
            }
            match self.rx.recv() {
                Ok(Ok(batch)) => self.buf.extend(batch),
                Ok(Err(e)) => return Err(e),
                Err(_) => {
                    self.eof = true;
                    return Ok(None);
                }
            }
        }
    }
}

pub fn run_fq2fa(
    merge: bool,
    paired: bool,
    filter: bool,
    inputs: &[String],
    out_path: &str,
) -> Result<(), String> {
    let out_file = File::create(out_path)
        .map_err(|e| format!("failed to create {}: {}", out_path, e))?;
    let mut w = BufWriter::with_capacity(1 << 18, out_file);

    if merge {
        if inputs.len() != 2 {
            return Err("fq2fa --merge requires exactly 2 input FASTQ files".to_string());
        }
        let p1 = Path::new(&inputs[0]);
        let p2 = Path::new(&inputs[1]);
        let m1 = std::fs::metadata(p1)
            .map_err(|e| format!("failed to open {}: {}", p1.display(), e))?;
        let m2 = std::fs::metadata(p2)
            .map_err(|e| format!("failed to open {}: {}", p2.display(), e))?;

        if m1.is_file() && m2.is_file() {
            match (open_input_single(p1)?, open_input_single(p2)?) {
                (OpenedInput::Plain(mut br1, _), OpenedInput::Plain(mut br2, _)) => {
                    let mut a = StreamFqRecord::new();
                    let mut b = StreamFqRecord::new();
                    while a.next_from(&mut br1)? && b.next_from(&mut br2)? {
                        if filter && (contains_n(&a.seq) || contains_n(&b.seq)) {
                            continue;
                        }
                        write_fa_record(&mut w, &a.header[1..], &a.seq)?;
                        write_fa_record(&mut w, &b.header[1..], &b.seq)?;
                    }
                }
                (in1, in2) => {
                    let to_vec = |o: OpenedInput, p: &str| -> Result<Vec<u8>, String> {
                        match o {
                            OpenedInput::Inflated(v) => Ok(v),
                            OpenedInput::Plain(mut br, _) => {
                                let mut v = Vec::new();
                                br.read_to_end(&mut v)
                                    .map_err(|e| format!("failed to read {}: {}", p, e))?;
                                Ok(v)
                            }
                        }
                    };
                    let r1 = to_vec(in1, &inputs[0])?;
                    let r2 = to_vec(in2, &inputs[1])?;
                    let recs1 = parse_fastq_records(&r1)?;
                    let recs2 = parse_fastq_records(&r2)?;
                    let count = recs1.len().min(recs2.len());
                    for i in 0..count {
                        let a = &recs1[i];
                        let b = &recs2[i];
                        if filter && (contains_n(a.seq) || contains_n(b.seq)) {
                            continue;
                        }
                        write_fa_record(&mut w, a.header, a.seq)?;
                        write_fa_record(&mut w, b.header, b.seq)?;
                    }
                }
            }
        } else {
            // Non-regular inputs (FIFOs/pipes): drain both streams concurrently on independent
            // reader threads so neither sequential (>pipe-buffer) plain/gzip producers nor
            // paired single-producer FIFOs can deadlock while waiting for the peer stream.
            std::thread::scope(|s| -> Result<(), String> {
                let (tx1, rx1) = mpsc::channel();
                let (tx2, rx2) = mpsc::channel();
                let h1 = s.spawn(move || stream_fq_to_channel(p1, tx1));
                let h2 = s.spawn(move || stream_fq_to_channel(p2, tx2));
                let mut it1 = ChannelFqIter::new(rx1);
                let mut it2 = ChannelFqIter::new(rx2);
                let loop_res: Result<(), String> = (|| {
                    while let (Some((h1_b, s1_b)), Some((h2_b, s2_b))) =
                        (it1.next_rec()?, it2.next_rec()?)
                    {
                        if filter && (contains_n(&s1_b) || contains_n(&s2_b)) {
                            continue;
                        }
                        write_fa_record(&mut w, &h1_b, &s1_b)?;
                        write_fa_record(&mut w, &h2_b, &s2_b)?;
                    }
                    Ok(())
                })();
                drop(it1);
                drop(it2);
                let _ = h1.join();
                let _ = h2.join();
                loop_res
            })?;
        }
    } else if paired {
        if inputs.len() != 1 {
            return Err("fq2fa --paired requires exactly 1 input FASTQ file".to_string());
        }
        match open_input_single(Path::new(&inputs[0]))? {
            OpenedInput::Plain(mut br, _) => {
                let mut a = StreamFqRecord::new();
                let mut b = StreamFqRecord::new();
                while a.next_from(&mut br)? && b.next_from(&mut br)? {
                    if filter && (contains_n(&a.seq) || contains_n(&b.seq)) {
                        continue;
                    }
                    write_fa_record(&mut w, &a.header[1..], &a.seq)?;
                    write_fa_record(&mut w, &b.header[1..], &b.seq)?;
                }
            }
            OpenedInput::Inflated(r) => {
                let recs = parse_fastq_records(&r)?;
                let mut i = 0usize;
                while i + 1 < recs.len() {
                    let a = &recs[i];
                    let b = &recs[i + 1];
                    i += 2;
                    if filter && (contains_n(a.seq) || contains_n(b.seq)) {
                        continue;
                    }
                    write_fa_record(&mut w, a.header, a.seq)?;
                    write_fa_record(&mut w, b.header, b.seq)?;
                }
            }
        }
    } else {
        for inp in inputs {
            match open_input_single(Path::new(inp))? {
                OpenedInput::Plain(mut br, _) => {
                    let mut a = StreamFqRecord::new();
                    while a.next_from(&mut br)? {
                        if filter && contains_n(&a.seq) {
                            continue;
                        }
                        write_fa_record(&mut w, &a.header[1..], &a.seq)?;
                    }
                }
                OpenedInput::Inflated(r) => {
                    let recs = parse_fastq_records(&r)?;
                    for a in &recs {
                        if filter && contains_n(a.seq) {
                            continue;
                        }
                        write_fa_record(&mut w, a.header, a.seq)?;
                    }
                }
            }
        }
    }

    w.flush().map_err(|e| format!("write error: {}", e))?;
    Ok(())
}

#[inline]
fn write_fa_record(w: &mut BufWriter<File>, header: &[u8], seq: &[u8]) -> Result<(), String> {
    let mut err = |e: io::Error| format!("write error: {}", e);
    w.write_all(b">").map_err(&mut err)?;
    w.write_all(header).map_err(&mut err)?;
    w.write_all(b"\n").map_err(&mut err)?;
    w.write_all(seq).map_err(&mut err)?;
    w.write_all(b"\n").map_err(&mut err)?;
    Ok(())
}
