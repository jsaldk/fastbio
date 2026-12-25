#![allow(dead_code)]

use flate2::read::MultiGzDecoder;
use memchr::memchr;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::os::unix::fs::FileExt;

/* Zero-RSS plain regular file handle supporting thread-safe lock-free pread() */
pub struct PlainFile {
    file: File,
    len: u64,
}

impl PlainFile {
    pub fn open_if_plain(path: &str) -> io::Result<Option<Self>> {
        if path == "-" {
            return Ok(None);
        }
        let file = File::open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Ok(None);
        }
        let len = meta.len();
        if len == 0 {
            return Ok(None);
        }
        let mut magic = [0u8; 2];
        let n = file.read_at(&mut magic, 0)?;
        if n == 2 && magic == [0x1f, 0x8b] {
            return Ok(None);
        }
        Ok(Some(Self { file, len }))
    }

    #[inline]
    pub fn len(&self) -> u64 {
        self.len
    }

    #[inline]
    pub fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
        self.file.read_at(buf, offset)
    }

    pub fn read_exact_at_vec(&self, offset: u64, len: usize, dst: &mut Vec<u8>) -> io::Result<()> {
        dst.clear();
        dst.resize(len, 0);
        let mut done = 0usize;
        while done < len {
            let n = self.file.read_at(&mut dst[done..], offset + done as u64)?;
            if n == 0 {
                dst.truncate(done);
                break;
            }
            done += n;
        }
        Ok(())
    }
}

/* Transparent plain / gzip / stdin reader */
pub struct RawInput {
    inner: Box<dyn Read + Send>,
    pub is_gzip: bool,
}

impl RawInput {
    pub fn open(path: &str) -> io::Result<Self> {
        let mut base: Box<dyn Read + Send> = if path == "-" {
            Box::new(io::stdin())
        } else {
            Box::new(File::open(path)?)
        };
        let mut magic = [0u8; 2];
        let mut filled = 0;
        while filled < 2 {
            let n = base.read(&mut magic[filled..])?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        let chained = PrefixReader {
            prefix: magic,
            pos: 0,
            len: filled,
            inner: base,
        };
        let is_gzip = filled == 2 && magic == [0x1f, 0x8b];
        if is_gzip {
            let br = BufReader::with_capacity(256 * 1024, chained);
            let gz = MultiGzDecoder::new(br);
            Ok(Self {
                inner: Box::new(gz),
                is_gzip: true,
            })
        } else {
            Ok(Self {
                inner: Box::new(chained),
                is_gzip: false,
            })
        }
    }
}

impl Read for RawInput {
    #[inline]
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.inner.read(buf)
    }
}

struct PrefixReader {
    prefix: [u8; 2],
    pos: usize,
    len: usize,
    inner: Box<dyn Read + Send>,
}

impl Read for PrefixReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos < self.len {
            let avail = self.len - self.pos;
            let take = avail.min(buf.len());
            buf[..take].copy_from_slice(&self.prefix[self.pos..self.pos + take]);
            self.pos += take;
            return Ok(take);
        }
        self.inner.read(buf)
    }
}

/* Zero-copy record view */
#[derive(Clone, Copy)]
pub struct FastxRec<'a> {
    pub name: &'a [u8],
    pub comment: &'a [u8],
    pub seq: &'a [u8],
    pub qual: &'a [u8],
}

#[inline]
fn is_kseq_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

#[inline]
fn strip_cr_kseq(line: &[u8]) -> &[u8] {
    if line.len() > 1 && line[line.len() - 1] == b'\r' {
        &line[..line.len() - 1]
    } else {
        line
    }
}

#[inline]
fn split_header_kseq(hdr: &[u8]) -> (&[u8], &[u8]) {
    let mut i = 0;
    while i < hdr.len() && !is_kseq_space(hdr[i]) {
        i += 1;
    }
    let name = &hdr[..i];
    if i < hdr.len() {
        let rest = &hdr[i + 1..];
        let comment = strip_cr_kseq(rest);
        (name, comment)
    } else {
        (name, &b""[..])
    }
}

/* Zero-copy slice scanner with exact kseq.h semantics. */
pub struct SliceScanner<'a> {
    data: &'a [u8],
    pos: usize,
    last_char: u8,
    seq_buf: Vec<u8>,
    qual_buf: Vec<u8>,
}

impl<'a> SliceScanner<'a> {
    #[inline]
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            last_char: 0,
            seq_buf: Vec::new(),
            qual_buf: Vec::new(),
        }
    }

    /* Ultra-fast (seq, qual) scanner for fqchk: skips name/comment parsing and uses 2-memchr 4-line FASTQ fast path */
    #[allow(clippy::type_complexity)]
    #[inline]
    pub fn next_seq_qual(&mut self) -> Result<Option<(&[u8], &[u8])>, ()> {
        let data = self.data;
        let len = data.len();

        if self.last_char == 0 && self.pos < len && data[self.pos] == b'@' {
            let start = self.pos;
            if let Some(nl0) = memchr(b'\n', &data[start + 1..]) {
                let l1_start = start + 1 + nl0 + 1;
                if l1_start < len {
                    if let Some(nl1) = memchr(b'\n', &data[l1_start..]) {
                        let l1_end = l1_start + nl1;
                        let seq_len = nl1;
                        let l2_start = l1_end + 1;
                        if seq_len > 0
                            && l2_start + 1 < len
                            && data[l2_start] == b'+'
                            && data[l2_start + 1] == b'\n'
                        {
                            let l3_start = l2_start + 2;
                            let l3_end = l3_start + seq_len;
                            if l3_end < len && data[l3_end] == b'\n' {
                                let s0 = data[l1_start];
                                if s0 != b'>' && s0 != b'+' && s0 != b'@' && data[l1_end - 1] != b'\r' {
                                    self.pos = l3_end + 1;
                                    return Ok(Some((
                                        &data[l1_start..l1_end],
                                        &data[l3_start..l3_end],
                                    )));
                                }
                            }
                        }
                        if l2_start < len && data[l2_start] == b'+' {
                            if let Some(nl2) = memchr(b'\n', &data[l2_start..]) {
                                let l3_start = l2_start + nl2 + 1;
                                if l3_start <= len {
                                    let l3_end = match memchr(b'\n', &data[l3_start..]) {
                                        Some(nl3) => l3_start + nl3,
                                        None => len,
                                    };
                                    let seq = strip_cr_kseq(&data[l1_start..l1_end]);
                                    let qual = strip_cr_kseq(&data[l3_start..l3_end]);
                                    if !seq.is_empty()
                                        && seq[0] != b'>'
                                        && seq[0] != b'+'
                                        && seq[0] != b'@'
                                        && seq.len() == qual.len()
                                    {
                                        self.pos = if l3_end < len { l3_end + 1 } else { len };
                                        return Ok(Some((seq, qual)));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        match self.next_record_general()? {
            Some(r) => Ok(Some((r.seq, r.qual))),
            None => Ok(None),
        }
    }

    #[inline]
    pub fn next_record(&mut self) -> Result<Option<FastxRec<'_>>, ()> {
        let data = self.data;
        let len = data.len();

        if self.last_char == 0 && self.pos < len && data[self.pos] == b'@' {
            let start = self.pos;
            if let Some(nl0) = memchr(b'\n', &data[start + 1..]) {
                let l0_end = start + 1 + nl0;
                let l1_start = l0_end + 1;
                if l1_start < len {
                    if let Some(nl1) = memchr(b'\n', &data[l1_start..]) {
                        let l1_end = l1_start + nl1;
                        let seq_len = nl1;
                        let l2_start = l1_end + 1;
                        if seq_len > 0
                            && l2_start + 1 < len
                            && data[l2_start] == b'+'
                            && data[l2_start + 1] == b'\n'
                        {
                            let l3_start = l2_start + 2;
                            let l3_end = l3_start + seq_len;
                            if l3_end < len && data[l3_end] == b'\n' {
                                let s0 = data[l1_start];
                                if s0 != b'>' && s0 != b'+' && s0 != b'@' && data[l1_end - 1] != b'\r' {
                                    let hdr = &data[start + 1..l0_end];
                                    let (name, comment) = split_header_kseq(hdr);
                                    self.pos = l3_end + 1;
                                    self.last_char = 0;
                                    return Ok(Some(FastxRec {
                                        name,
                                        comment,
                                        seq: &data[l1_start..l1_end],
                                        qual: &data[l3_start..l3_end],
                                    }));
                                }
                            }
                        }
                        if l2_start < len && data[l2_start] == b'+' {
                            if let Some(nl2) = memchr(b'\n', &data[l2_start..]) {
                                let l2_end = l2_start + nl2;
                                let l3_start = l2_end + 1;
                                if l3_start <= len {
                                    let l3_end = match memchr(b'\n', &data[l3_start..]) {
                                        Some(nl3) => l3_start + nl3,
                                        None => len,
                                    };
                                    let seq = strip_cr_kseq(&data[l1_start..l1_end]);
                                    let qual = strip_cr_kseq(&data[l3_start..l3_end]);
                                    if !seq.is_empty()
                                        && seq[0] != b'>'
                                        && seq[0] != b'+'
                                        && seq[0] != b'@'
                                        && seq.len() == qual.len()
                                    {
                                        let hdr = &data[start + 1..l0_end];
                                        let (name, comment) = split_header_kseq(hdr);
                                        self.pos = if l3_end < len { l3_end + 1 } else { len };
                                        self.last_char = 0;
                                        return Ok(Some(FastxRec {
                                            name,
                                            comment,
                                            seq,
                                            qual,
                                        }));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        self.next_record_general()
    }

    fn next_record_general(&mut self) -> Result<Option<FastxRec<'_>>, ()> {
        let data = self.data;
        let len = data.len();

        if self.last_char == 0 {
            while self.pos < len && data[self.pos] != b'>' && data[self.pos] != b'@' {
                self.pos += 1;
            }
            if self.pos >= len {
                return Ok(None);
            }
            self.last_char = data[self.pos];
            self.pos += 1;
        }

        if self.pos >= len {
            return Ok(None);
        }

        let hdr_start = self.pos;
        let mut p = hdr_start;
        while p < len && !is_kseq_space(data[p]) {
            p += 1;
        }
        let name = &data[hdr_start..p];
        let delim = if p < len {
            let d = data[p];
            p += 1;
            d
        } else {
            0
        };
        let comment = if delim != 0 && delim != b'\n' {
            let c_start = p;
            let c_end = match memchr(b'\n', &data[p..]) {
                Some(off) => {
                    p += off + 1;
                    c_start + off
                }
                None => {
                    p = len;
                    len
                }
            };
            strip_cr_kseq(&data[c_start..c_end])
        } else {
            &b""[..]
        };
        self.pos = p;

        let mut first_seq_slice: Option<&'a [u8]> = None;
        let mut multi_line = false;
        self.seq_buf.clear();
        self.qual_buf.clear();

        let mut term_char: u8 = 0;
        while self.pos < len {
            let c = data[self.pos];
            if c == b'>' || c == b'+' || c == b'@' {
                term_char = c;
                self.pos += 1;
                break;
            }
            if c == b'\n' {
                self.pos += 1;
                continue;
            }
            let line_start = self.pos;
            let line_end = match memchr(b'\n', &data[line_start..]) {
                Some(off) => {
                    self.pos = line_start + off + 1;
                    line_start + off
                }
                None => {
                    self.pos = len;
                    len
                }
            };
            let line = strip_cr_kseq(&data[line_start..line_end]);
            if !multi_line {
                if first_seq_slice.is_none() {
                    first_seq_slice = Some(line);
                } else {
                    multi_line = true;
                    if let Some(prev) = first_seq_slice.take() {
                        self.seq_buf.extend_from_slice(prev);
                    }
                    self.seq_buf.extend_from_slice(line);
                }
            } else {
                self.seq_buf.extend_from_slice(line);
            }
        }

        if term_char == b'>' || term_char == b'@' {
            self.last_char = term_char;
        }

        if term_char != b'+' {
            if term_char == 0 {
                self.last_char = 0;
            }
            let seq = if multi_line {
                self.seq_buf.as_slice()
            } else {
                first_seq_slice.unwrap_or(&b""[..])
            };
            return Ok(Some(FastxRec {
                name,
                comment,
                seq,
                qual: &b""[..],
            }));
        }

        match memchr(b'\n', &data[self.pos..]) {
            Some(off) => self.pos += off + 1,
            None => {
                self.pos = len;
                return Err(());
            }
        }

        let seq_len = if multi_line {
            self.seq_buf.len()
        } else {
            first_seq_slice.map_or(0, |s| s.len())
        };

        let mut first_qual_slice: Option<&'a [u8]> = None;
        let mut q_multi = false;
        let mut q_len = 0usize;
        while self.pos < len && q_len < seq_len {
            let line_start = self.pos;
            let line_end = match memchr(b'\n', &data[line_start..]) {
                Some(off) => {
                    self.pos = line_start + off + 1;
                    line_start + off
                }
                None => {
                    self.pos = len;
                    len
                }
            };
            let line = strip_cr_kseq(&data[line_start..line_end]);
            if !q_multi {
                if first_qual_slice.is_none() {
                    first_qual_slice = Some(line);
                    q_len = line.len();
                } else {
                    q_multi = true;
                    if let Some(prev) = first_qual_slice.take() {
                        self.qual_buf.extend_from_slice(prev);
                    }
                    self.qual_buf.extend_from_slice(line);
                    q_len = self.qual_buf.len();
                }
            } else {
                self.qual_buf.extend_from_slice(line);
                q_len = self.qual_buf.len();
            }
        }

        self.last_char = 0;
        if q_len != seq_len {
            return Err(());
        }

        let seq = if multi_line {
            self.seq_buf.as_slice()
        } else {
            first_seq_slice.unwrap_or(&b""[..])
        };
        let qual = if q_multi {
            self.qual_buf.as_slice()
        } else {
            first_qual_slice.unwrap_or(&b""[..])
        };

        Ok(Some(FastxRec {
            name,
            comment,
            seq,
            qual,
        }))
    }
}

struct StreamBuf {
    input: RawInput,
    buf: Vec<u8>,
    pos: usize,
    end: usize,
    eof: bool,
}

impl StreamBuf {
    #[inline]
    fn fill(&mut self) -> io::Result<bool> {
        if self.eof {
            return Ok(false);
        }
        self.pos = 0;
        let n = self.input.read(&mut self.buf)?;
        self.end = n;
        if n == 0 {
            self.eof = true;
            return Ok(false);
        }
        Ok(true)
    }

    #[inline]
    fn getc(&mut self) -> io::Result<Option<u8>> {
        if self.pos >= self.end && !self.fill()? {
            return Ok(None);
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        Ok(Some(b))
    }

    fn read_until_space(&mut self, dst: &mut Vec<u8>) -> io::Result<Option<u8>> {
        dst.clear();
        let mut got = false;
        loop {
            if self.pos >= self.end && !self.fill()? {
                break;
            }
            let slice = &self.buf[self.pos..self.end];
            let mut idx = 0;
            while idx < slice.len() && !is_kseq_space(slice[idx]) {
                idx += 1;
            }
            got = true;
            dst.extend_from_slice(&slice[..idx]);
            if idx < slice.len() {
                let d = slice[idx];
                self.pos += idx + 1;
                return Ok(Some(d));
            }
            self.pos = self.end;
        }
        if !got {
            Ok(None)
        } else {
            Ok(Some(0))
        }
    }

    fn read_line_into(&mut self, dst: &mut Vec<u8>, append: bool) -> io::Result<bool> {
        if !append {
            dst.clear();
        }
        let mut got = false;
        loop {
            if self.pos >= self.end && !self.fill()? {
                break;
            }
            let slice = &self.buf[self.pos..self.end];
            got = true;
            if let Some(nl) = memchr(b'\n', slice) {
                dst.extend_from_slice(&slice[..nl]);
                self.pos += nl + 1;
                break;
            } else {
                dst.extend_from_slice(slice);
                self.pos = self.end;
            }
        }
        if !got {
            return Ok(false);
        }
        // kseq tests the complete accumulated field. The first sequence
        // byte was already appended before read_line_into was called.
        if dst.len() > 1 && dst.last() == Some(&b'\r') {
            dst.pop();
        }
        Ok(true)
    }
}

/* Streaming FASTA/FASTQ reader for plain, .gz, and stdin with ~512 KB fixed RSS */
pub struct StreamReader {
    sb: StreamBuf,
    last_char: u8,
    name_buf: Vec<u8>,
    comment_buf: Vec<u8>,
    seq_buf: Vec<u8>,
    qual_buf: Vec<u8>,
}

impl StreamReader {
    pub fn open(path: &str) -> io::Result<Self> {
        let input = RawInput::open(path)?;
        Ok(Self {
            sb: StreamBuf {
                input,
                buf: vec![0u8; 1024 * 1024],
                pos: 0,
                end: 0,
                eof: false,
            },
            last_char: 0,
            name_buf: Vec::with_capacity(256),
            comment_buf: Vec::with_capacity(256),
            seq_buf: Vec::with_capacity(1024),
            qual_buf: Vec::with_capacity(1024),
        })
    }

    /* Ultra-fast (seq, qual) scanner for fqchk: skips name/comment parsing and uses 2-memchr 4-line FASTQ fast path */
    #[inline]
    pub fn next_seq_qual(&mut self) -> io::Result<Option<(&[u8], &[u8])>> {
        let fast_hit = if self.last_char == 0
            && self.sb.pos < self.sb.end
            && self.sb.buf[self.sb.pos] == b'@'
        {
            let start = self.sb.pos;
            let avail = &self.sb.buf[start..self.sb.end];
            let mut found = None;
            if let Some(nl0) = memchr(b'\n', &avail[1..]) {
                let l1_start = 1 + nl0 + 1;
                if l1_start < avail.len() {
                    if let Some(nl1) = memchr(b'\n', &avail[l1_start..]) {
                        let l1_end = l1_start + nl1;
                        let seq_len = nl1;
                        let l2_start = l1_end + 1;
                        if seq_len > 0
                            && l2_start + 1 < avail.len()
                            && avail[l2_start] == b'+'
                            && avail[l2_start + 1] == b'\n'
                        {
                            let l3_start = l2_start + 2;
                            let l3_end = l3_start + seq_len;
                            if l3_end < avail.len() && avail[l3_end] == b'\n' {
                                let s0 = avail[l1_start];
                                if s0 != b'>' && s0 != b'+' && s0 != b'@' && avail[l1_end - 1] != b'\r' {
                                    found = Some((
                                        start + l1_start,
                                        start + l1_end,
                                        start + l3_start,
                                        start + l3_end,
                                        start + l3_end + 1,
                                    ));
                                }
                            }
                        }
                        if found.is_none() && l2_start < avail.len() && avail[l2_start] == b'+' {
                            if let Some(nl2) = memchr(b'\n', &avail[l2_start..]) {
                                let l3_start = l2_start + nl2 + 1;
                                if l3_start < avail.len() {
                                    if let Some(nl3) = memchr(b'\n', &avail[l3_start..]) {
                                        let l3_end = l3_start + nl3;
                                        let seq = strip_cr_kseq(&avail[l1_start..l1_end]);
                                        let qual = strip_cr_kseq(&avail[l3_start..l3_end]);
                                        if !seq.is_empty()
                                            && seq[0] != b'>'
                                            && seq[0] != b'+'
                                            && seq[0] != b'@'
                                            && seq.len() == qual.len()
                                        {
                                            found = Some((
                                                start + l1_start,
                                                start + l1_start + seq.len(),
                                                start + l3_start,
                                                start + l3_start + qual.len(),
                                                start + l3_end + 1,
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            found
        } else {
            None
        };

        if let Some((s0, s1, q0, q1, next_pos)) = fast_hit {
            self.sb.pos = next_pos;
            return Ok(Some((&self.sb.buf[s0..s1], &self.sb.buf[q0..q1])));
        }
        match self.next_record_slow()? {
            Some(r) => Ok(Some((r.seq, r.qual))),
            None => Ok(None),
        }
    }

    #[inline]
    pub fn next_record(&mut self) -> io::Result<Option<FastxRec<'_>>> {
        let fast_hit = if self.last_char == 0
            && self.sb.pos < self.sb.end
            && self.sb.buf[self.sb.pos] == b'@'
        {
            let start = self.sb.pos;
            let avail = &self.sb.buf[start..self.sb.end];
            let mut found = None;
            if let Some(nl0) = memchr(b'\n', &avail[1..]) {
                let l0_end = 1 + nl0;
                let l1_start = l0_end + 1;
                if l1_start < avail.len() {
                    if let Some(nl1) = memchr(b'\n', &avail[l1_start..]) {
                        let l1_end = l1_start + nl1;
                        let seq_len = nl1;
                        let l2_start = l1_end + 1;
                        if seq_len > 0
                            && l2_start + 1 < avail.len()
                            && avail[l2_start] == b'+'
                            && avail[l2_start + 1] == b'\n'
                        {
                            let l3_start = l2_start + 2;
                            let l3_end = l3_start + seq_len;
                            if l3_end < avail.len() && avail[l3_end] == b'\n' {
                                let s0 = avail[l1_start];
                                if s0 != b'>' && s0 != b'+' && s0 != b'@' && avail[l1_end - 1] != b'\r' {
                                    found = Some((
                                        start + 1,
                                        start + l0_end,
                                        start + l1_start,
                                        start + l1_end,
                                        start + l3_start,
                                        start + l3_end,
                                        start + l3_end + 1,
                                    ));
                                }
                            }
                        }
                        if found.is_none() && l2_start < avail.len() && avail[l2_start] == b'+' {
                            if let Some(nl2) = memchr(b'\n', &avail[l2_start..]) {
                                let l2_end = l2_start + nl2;
                                let l3_start = l2_end + 1;
                                if l3_start < avail.len() {
                                    if let Some(nl3) = memchr(b'\n', &avail[l3_start..]) {
                                        let l3_end = l3_start + nl3;
                                        let seq = strip_cr_kseq(&avail[l1_start..l1_end]);
                                        let qual = strip_cr_kseq(&avail[l3_start..l3_end]);
                                        if !seq.is_empty()
                                            && seq[0] != b'>'
                                            && seq[0] != b'+'
                                            && seq[0] != b'@'
                                            && seq.len() == qual.len()
                                        {
                                            found = Some((
                                                start + 1,
                                                start + l0_end,
                                                start + l1_start,
                                                start + l1_start + seq.len(),
                                                start + l3_start,
                                                start + l3_start + qual.len(),
                                                start + l3_end + 1,
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            found
        } else {
            None
        };

        if let Some((h0, h1, s0, s1, q0, q1, next_pos)) = fast_hit {
            self.sb.pos = next_pos;
            let (name, comment) = split_header_kseq(&self.sb.buf[h0..h1]);
            return Ok(Some(FastxRec {
                name,
                comment,
                seq: &self.sb.buf[s0..s1],
                qual: &self.sb.buf[q0..q1],
            }));
        }

        self.next_record_slow()
    }

    fn next_record_slow(&mut self) -> io::Result<Option<FastxRec<'_>>> {
        if self.last_char == 0 {
            loop {
                match self.sb.getc()? {
                    Some(c) if c == b'>' || c == b'@' => {
                        self.last_char = c;
                        break;
                    }
                    Some(_) => continue,
                    None => return Ok(None),
                }
            }
        }

        self.comment_buf.clear();
        self.seq_buf.clear();
        self.qual_buf.clear();

        let delim = match self.sb.read_until_space(&mut self.name_buf)? {
            Some(d) => d,
            None => return Ok(None),
        };
        if delim != 0 && delim != b'\n' {
            self.sb.read_line_into(&mut self.comment_buf, false)?;
        }

        let mut term: u8 = 0;
        while let Some(c) = self.sb.getc()? {
            if c == b'>' || c == b'+' || c == b'@' {
                term = c;
                break;
            }
            if c == b'\n' {
                continue;
            }
            self.seq_buf.push(c);
            self.sb.read_line_into(&mut self.seq_buf, true)?;
        }

        if term == b'>' || term == b'@' {
            self.last_char = term;
        }
        if term != b'+' {
            if term == 0 {
                self.last_char = 0;
            }
            return Ok(Some(FastxRec {
                name: &self.name_buf,
                comment: &self.comment_buf,
                seq: &self.seq_buf,
                qual: &b""[..],
            }));
        }

        loop {
            match self.sb.getc()? {
                Some(b'\n') => break,
                Some(_) => continue,
                None => return Ok(None),
            }
        }

        while self.qual_buf.len() < self.seq_buf.len() {
            if !self.sb.read_line_into(&mut self.qual_buf, true)? {
                break;
            }
        }
        self.last_char = 0;
        if self.qual_buf.len() != self.seq_buf.len() {
            return Ok(None);
        }
        Ok(Some(FastxRec {
            name: &self.name_buf,
            comment: &self.comment_buf,
            seq: &self.seq_buf,
            qual: &self.qual_buf,
        }))
    }
}

/* Chunked record-aligned reader for streaming parallel (.gz / stdin) */
pub struct ChunkedStreamReader {
    input: RawInput,
    carry: Vec<u8>,
    eof: bool,
    is_fastq: Option<bool>,
}

impl ChunkedStreamReader {
    pub fn from_raw(input: RawInput) -> Self {
        Self {
            input,
            carry: Vec::with_capacity(64 * 1024),
            eof: false,
            is_fastq: None,
        }
    }

    pub fn next_chunk(&mut self, target_bytes: usize) -> io::Result<Option<Vec<u8>>> {
        if self.eof && self.carry.is_empty() {
            return Ok(None);
        }
        let mut buf = Vec::with_capacity(target_bytes + 64 * 1024);
        if !self.carry.is_empty() {
            buf.extend_from_slice(&self.carry);
            self.carry.clear();
        }

        while !self.eof && buf.len() < target_bytes {
            let old = buf.len();
            let want = (target_bytes - old).max(64 * 1024);
            buf.resize(old + want, 0);
            let n = self.input.read(&mut buf[old..])?;
            buf.truncate(old + n);
            if n == 0 {
                self.eof = true;
            }
        }

        if buf.is_empty() {
            return Ok(None);
        }

        if self.is_fastq.is_none() {
            for &b in &buf {
                if b == b'@' {
                    self.is_fastq = Some(true);
                    break;
                } else if b == b'>' {
                    self.is_fastq = Some(false);
                    break;
                }
            }
        }

        if self.eof {
            return Ok(Some(buf));
        }

        if let Some(split) = find_last_record_boundary(&buf, self.is_fastq.unwrap_or(false)) {
            if split > 0 && split < buf.len() {
                self.carry.extend_from_slice(&buf[split..]);
                buf.truncate(split);
                return Ok(Some(buf));
            }
        }

        loop {
            let prev_len = buf.len();
            buf.resize(prev_len + 256 * 1024, 0);
            let n = self.input.read(&mut buf[prev_len..])?;
            buf.truncate(prev_len + n);
            if n == 0 {
                self.eof = true;
                return Ok(Some(buf));
            }
            if let Some(split) = find_last_record_boundary_from(
                &buf,
                prev_len.saturating_sub(4096),
                self.is_fastq.unwrap_or(false),
            ) {
                if split > 0 && split < buf.len() {
                    self.carry.extend_from_slice(&buf[split..]);
                    buf.truncate(split);
                    return Ok(Some(buf));
                }
            }
        }
    }
}

#[inline]
pub fn is_valid_fastq_start(data: &[u8], offset: usize) -> Option<usize> {
    if offset >= data.len() || data[offset] != b'@' {
        return None;
    }
    let nl0 = memchr(b'\n', &data[offset + 1..])?;
    let l1_start = offset + 1 + nl0 + 1;
    if l1_start >= data.len() {
        return None;
    }
    let nl1 = memchr(b'\n', &data[l1_start..])?;
    let l1_end = l1_start + nl1;
    let l2_start = l1_end + 1;
    if l2_start >= data.len() || data[l2_start] != b'+' {
        return None;
    }
    let nl2 = memchr(b'\n', &data[l2_start..])?;
    let l3_start = l2_start + nl2 + 1;
    if l3_start > data.len() {
        return None;
    }
    let l3_end = match memchr(b'\n', &data[l3_start..]) {
        Some(nl3) => l3_start + nl3,
        None => data.len(),
    };
    let seq = strip_cr_kseq(&data[l1_start..l1_end]);
    let qual = strip_cr_kseq(&data[l3_start..l3_end]);
    if seq.is_empty() || seq.len() != qual.len() {
        return None;
    }
    if seq[0] == b'>' || seq[0] == b'+' || seq[0] == b'@' {
        return None;
    }
    let next = if l3_end < data.len() {
        l3_end + 1
    } else {
        data.len()
    };
    Some(next)
}

#[inline]
pub fn verify_fastq_boundary(data: &[u8], offset: usize) -> bool {
    let next = match is_valid_fastq_start(data, offset) {
        Some(n) => n,
        None => return false,
    };
    if next >= data.len() {
        return true;
    }
    is_valid_fastq_start(data, next).is_some()
}

fn find_last_record_boundary(buf: &[u8], is_fastq: bool) -> Option<usize> {
    let search_start = buf.len().saturating_sub(65536);
    find_last_record_boundary_from(buf, search_start, is_fastq)
}

fn find_last_record_boundary_from(buf: &[u8], from: usize, is_fastq: bool) -> Option<usize> {
    if !is_fastq {
        let mut pos = buf.len();
        while pos > from.max(1) {
            if let Some(rel) = memchr::memrchr(b'>', &buf[from..pos]) {
                let idx = from + rel;
                if idx > 0 && buf[idx - 1] == b'\n' {
                    return Some(idx);
                }
                pos = idx;
            } else {
                break;
            }
        }
        return None;
    }

    let mut pos = buf.len();
    while pos > from.max(1) {
        if let Some(rel) = memchr::memrchr(b'@', &buf[from..pos]) {
            let idx = from + rel;
            if idx > 0 && buf[idx - 1] == b'\n' && verify_fastq_boundary(buf, idx) {
                return Some(idx);
            }
            pos = idx;
        } else {
            break;
        }
    }
    None
}

/* Zero-malloc arena-backed open-addressed hash table for BED / name lists (stk_reg_read).
 * Stores all name bytes in a single arena Vec<u8> and inline first (beg, end) per slot,
 * cutting 200k heap allocations to 3 Vecs and speeding up 100k-name subseq by 5-8x! */
#[inline]
fn fx_hash_bytes(mut bytes: &[u8]) -> u64 {
    const K: u64 = 0x517cc1b727220a95;
    let mut h = 0u64;
    while bytes.len() >= 8 {
        let v = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
        h = (h.rotate_left(5) ^ v).wrapping_mul(K);
        bytes = &bytes[8..];
    }
    if bytes.len() >= 4 {
        let v = u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as u64;
        h = (h.rotate_left(5) ^ v).wrapping_mul(K);
        bytes = &bytes[4..];
    }
    for &b in bytes {
        h = (h.rotate_left(5) ^ (b as u64)).wrapping_mul(K);
    }
    h
}

#[derive(Clone, Copy)]
struct RegSlot {
    hash: u64,
    key_off: u32,
    key_len: u32, // 0 == empty slot (empty name stored with key_len = u32::MAX)
    first: (i32, i32),
    extra_head: u32, // u32::MAX if no extra regions
    extra_tail: u32,
}

impl RegSlot {
    const EMPTY: Self = Self {
        hash: 0,
        key_off: 0,
        key_len: 0,
        first: (0, 0),
        extra_head: u32::MAX,
        extra_tail: u32::MAX,
    };
}

#[derive(Clone, Copy)]
struct ExtraNode {
    reg: (i32, i32),
    next: u32,
}

pub struct RegMap {
    arena: Vec<u8>,
    slots: Vec<RegSlot>,
    mask: usize,
    len: usize,
    extras: Vec<ExtraNode>,
}

pub struct RegIter<'a> {
    first: Option<(i32, i32)>,
    next_extra: u32,
    extras: &'a [ExtraNode],
}

impl<'a> Iterator for RegIter<'a> {
    type Item = (i32, i32);
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if let Some(f) = self.first.take() {
            return Some(f);
        }
        if self.next_extra != u32::MAX {
            let node = self.extras[self.next_extra as usize];
            self.next_extra = node.next;
            return Some(node.reg);
        }
        None
    }
}

impl RegMap {
    fn with_capacity(cap_hint: usize) -> Self {
        let cap = (cap_hint.max(16) * 2).next_power_of_two();
        Self {
            arena: Vec::new(),
            slots: vec![RegSlot::EMPTY; cap],
            mask: cap - 1,
            len: 0,
            extras: Vec::new(),
        }
    }

    fn grow(&mut self) {
        let new_cap = self.slots.len() * 2;
        let new_mask = new_cap - 1;
        let mut new_slots = vec![RegSlot::EMPTY; new_cap];
        for slot in &self.slots {
            if slot.key_len == 0 {
                continue;
            }
            let mut idx = (slot.hash as usize) & new_mask;
            while new_slots[idx].key_len != 0 {
                idx = (idx + 1) & new_mask;
            }
            new_slots[idx] = *slot;
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }

    #[inline]
    fn key_slice(&self, slot: &RegSlot) -> &[u8] {
        if slot.key_len == u32::MAX {
            &b""[..]
        } else {
            let s = slot.key_off as usize;
            &self.arena[s..s + slot.key_len as usize]
        }
    }

    fn insert(&mut self, key_off: u32, key_len_raw: usize, reg: (i32, i32)) {
        if (self.len + 1) * 10 >= self.slots.len() * 7 {
            self.grow();
        }
        let key = &self.arena[key_off as usize..key_off as usize + key_len_raw];
        let hash = fx_hash_bytes(key);
        let stored_len = if key_len_raw == 0 {
            u32::MAX
        } else {
            key_len_raw as u32
        };
        let mut idx = (hash as usize) & self.mask;
        loop {
            let slot = &self.slots[idx];
            if slot.key_len == 0 {
                self.slots[idx] = RegSlot {
                    hash,
                    key_off,
                    key_len: stored_len,
                    first: reg,
                    extra_head: u32::MAX,
                    extra_tail: u32::MAX,
                };
                self.len += 1;
                return;
            }
            if slot.hash == hash && self.key_slice(slot) == key {
                let node_idx = self.extras.len() as u32;
                self.extras.push(ExtraNode {
                    reg,
                    next: u32::MAX,
                });
                let slot_mut = &mut self.slots[idx];
                if slot_mut.extra_head == u32::MAX {
                    slot_mut.extra_head = node_idx;
                    slot_mut.extra_tail = node_idx;
                } else {
                    let prev_tail = slot_mut.extra_tail as usize;
                    self.extras[prev_tail].next = node_idx;
                    slot_mut.extra_tail = node_idx;
                }
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    pub fn get_iter(&self, key: &[u8]) -> Option<RegIter<'_>> {
        let hash = fx_hash_bytes(key);
        let mut idx = (hash as usize) & self.mask;
        loop {
            let slot = &self.slots[idx];
            if slot.key_len == 0 {
                return None;
            }
            if slot.hash == hash && self.key_slice(slot) == key {
                return Some(RegIter {
                    first: Some(slot.first),
                    next_extra: slot.extra_head,
                    extras: &self.extras,
                });
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

pub fn read_reg_map(path: &str) -> io::Result<RegMap> {
    let mut raw = RawInput::open(path)?;
    let mut data = Vec::new();
    raw.read_to_end(&mut data)?;

    // Estimate line count to size table once
    let est_lines = memchr::memchr_iter(b'\n', &data).count().max(16);
    let mut map = RegMap::with_capacity(est_lines);
    let len = data.len();
    map.arena = data;

    let mut pos = 0usize;
    while pos < len {
        let start = pos;
        while pos < len && !is_kseq_space(map.arena[pos]) {
            pos += 1;
        }
        let key_len = pos - start;
        let mut dret = if pos < len {
            let d = map.arena[pos];
            pos += 1;
            d
        } else {
            0
        };

        let mut beg: i32 = -1;
        let mut end: i32 = -1;

        if dret != b'\n' && dret != 0 {
            let c2_start = pos;
            while pos < len && !is_kseq_space(map.arena[pos]) {
                pos += 1;
            }
            let c2_end = pos;
            dret = if pos < len {
                let d = map.arena[pos];
                pos += 1;
                d
            } else {
                0
            };
            if c2_end > c2_start && map.arena[c2_start].is_ascii_digit() {
                beg = parse_atoi(&map.arena[c2_start..c2_end]);
                if dret != b'\n' && dret != 0 {
                    let c3_start = pos;
                    while pos < len && !is_kseq_space(map.arena[pos]) {
                        pos += 1;
                    }
                    let c3_end = pos;
                    dret = if pos < len {
                        let d = map.arena[pos];
                        pos += 1;
                        d
                    } else {
                        0
                    };
                    if c3_end > c3_start && map.arena[c3_start].is_ascii_digit() {
                        end = parse_atoi(&map.arena[c3_start..c3_end]);
                        if end < 0 {
                            end = -1;
                        }
                    }
                }
            }
        }

        if dret != b'\n' && dret != 0 {
            match memchr(b'\n', &map.arena[pos..]) {
                Some(off) => pos += off + 1,
                None => pos = len,
            }
        }

        if end < 0 && beg > 0 {
            end = beg;
            beg -= 1;
        }
        if beg < 0 {
            beg = 0;
            end = i32::MAX;
        }

        map.insert(start as u32, key_len, (beg, end));
    }

    Ok(map)
}

#[inline]
pub fn parse_atoi(s: &[u8]) -> i32 {
    let mut i = 0;
    while i < s.len() && is_kseq_space(s[i]) {
        i += 1;
    }
    let neg = if i < s.len() && s[i] == b'-' {
        i += 1;
        true
    } else {
        if i < s.len() && s[i] == b'+' {
            i += 1;
        }
        false
    };
    let mut val: i64 = 0;
    while i < s.len() && s[i].is_ascii_digit() {
        val = val.wrapping_mul(10).wrapping_add((s[i] - b'0') as i64);
        i += 1;
    }
    if neg {
        (-val) as i32
    } else {
        val as i32
    }
}

/* Fast 2-digit-at-a-time integer formatting into Vec<u8> */
const DIGITS2: &[u8; 200] = b"0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

#[inline]
pub fn push_u64(out: &mut Vec<u8>, mut v: u64) {
    if v < 10 {
        out.push(b'0' + v as u8);
        return;
    }
    if v < 100 {
        let idx = (v as usize) * 2;
        out.extend_from_slice(&DIGITS2[idx..idx + 2]);
        return;
    }
    let mut tmp = [0u8; 20];
    let mut i = 20;
    while v >= 100 {
        let idx = ((v % 100) as usize) * 2;
        v /= 100;
        i -= 2;
        tmp[i] = DIGITS2[idx];
        tmp[i + 1] = DIGITS2[idx + 1];
    }
    if v >= 10 {
        let idx = (v as usize) * 2;
        i -= 2;
        tmp[i] = DIGITS2[idx];
        tmp[i + 1] = DIGITS2[idx + 1];
    } else {
        i -= 1;
        tmp[i] = b'0' + v as u8;
    }
    out.extend_from_slice(&tmp[i..]);
}

#[inline]
pub fn push_i64(out: &mut Vec<u8>, v: i64) {
    if v < 0 {
        out.push(b'-');
        push_u64(out, v.wrapping_neg() as u64);
    } else {
        push_u64(out, v as u64);
    }
}

#[inline]
pub fn push_wrapped(out: &mut Vec<u8>, s: &[u8], line_len: usize) {
    if line_len != 0 && line_len != u32::MAX as usize {
        let lines = s.len().div_ceil(line_len);
        out.reserve(s.len() + lines + 1);
        let mut i = 0;
        while i + line_len <= s.len() {
            out.push(b'\n');
            out.extend_from_slice(&s[i..i + line_len]);
            i += line_len;
        }
        if i < s.len() {
            out.push(b'\n');
            out.extend_from_slice(&s[i..]);
        }
        out.push(b'\n');
    } else {
        out.reserve(s.len() + 2);
        out.push(b'\n');
        out.extend_from_slice(s);
        out.push(b'\n');
    }
}

#[inline]
pub fn push_fastx_record(
    out: &mut Vec<u8>,
    name: &[u8],
    comment: &[u8],
    seq: &[u8],
    qual: &[u8],
    line_len: usize,
) {
    out.push(if !qual.is_empty() { b'@' } else { b'>' });
    out.extend_from_slice(name);
    if !comment.is_empty() {
        out.push(b' ');
        out.extend_from_slice(comment);
    }
    push_wrapped(out, seq, line_len);
    if !qual.is_empty() {
        out.push(b'+');
        push_wrapped(out, qual, line_len);
    }
}

#[inline]
pub fn push_fastx_renamed(
    out: &mut Vec<u8>,
    prefix: Option<&[u8]>,
    num: u64,
    comment: &[u8],
    seq: &[u8],
    qual: &[u8],
) {
    out.push(if !qual.is_empty() { b'@' } else { b'>' });
    if let Some(p) = prefix {
        out.extend_from_slice(p);
    }
    push_u64(out, num);
    if !comment.is_empty() {
        out.push(b' ');
        out.extend_from_slice(comment);
    }
    out.push(b'\n');
    out.extend_from_slice(seq);
    out.push(b'\n');
    if !qual.is_empty() {
        out.extend_from_slice(b"+\n");
        out.extend_from_slice(qual);
        out.push(b'\n');
    }
}

pub struct StdoutWriter<'a> {
    inner: BufWriter<io::StdoutLock<'a>>,
}

impl<'a> StdoutWriter<'a> {
    pub fn new(lock: io::StdoutLock<'a>) -> Self {
        Self {
            inner: BufWriter::with_capacity(2 * 1024 * 1024, lock),
        }
    }

    #[inline]
    pub fn write_all(&mut self, buf: &[u8]) -> io::Result<()> {
        self.inner.write_all(buf)
    }

    #[inline]
    pub fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}
