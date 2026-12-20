//! FASTA/FASTQ reader with klib kseq.h semantics (plain or gzip input).

use crate::mem::Read as Rec;
use std::fs::File;
use std::io::{self, BufReader, Read};

pub struct KStream {
    inner: Box<dyn Read + Send>,
    buf: Vec<u8>,
    begin: usize,
    end: usize,
    is_eof: bool,
}

const BUFSIZE: usize = 1 << 20;

impl KStream {
    pub fn open(path: &str) -> io::Result<KStream> {
        let mut f: Box<dyn Read + Send> = if path == "-" {
            Box::new(io::stdin())
        } else {
            Box::new(File::open(path)?)
        };
        let mut magic = [0u8; 2];
        let mut got = 0;
        while got < 2 {
            let n = f.read(&mut magic[got..])?;
            if n == 0 {
                break;
            }
            got += n;
        }
        let head = io::Cursor::new(magic[..got].to_vec());
        let chained: Box<dyn Read + Send> = Box::new(head.chain(f));
        let inner: Box<dyn Read + Send> = if got == 2 && magic == [0x1f, 0x8b] {
            Box::new(flate2::read::MultiGzDecoder::new(BufReader::with_capacity(1 << 20, chained)))
        } else {
            chained
        };
        Ok(KStream { inner, buf: vec![0; BUFSIZE], begin: 0, end: 0, is_eof: false })
    }

    fn fill(&mut self) -> bool {
        self.begin = 0;
        self.end = 0;
        loop {
            match self.inner.read(&mut self.buf) {
                Ok(0) => {
                    self.is_eof = true;
                    return false;
                }
                Ok(n) => {
                    self.end = n;
                    return true;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    eprintln!("[E::kseq] read error: {}", e);
                    std::process::exit(1);
                }
            }
        }
    }

    #[inline]
    fn getc(&mut self) -> i32 {
        if self.is_eof && self.begin >= self.end {
            return -1;
        }
        if self.begin >= self.end && !self.fill() {
            return -1;
        }
        let c = self.buf[self.begin];
        self.begin += 1;
        c as i32
    }

    /// ks_getuntil2. delim: 0 = space, 2 = line. Returns -1 on EOF with nothing read.
    fn getuntil(&mut self, delim: u8, s: &mut Vec<u8>, append: bool, dret: &mut i32) -> i64 {
        let mut gotany = false;
        *dret = 0;
        if !append {
            s.clear();
        }
        loop {
            if self.begin >= self.end {
                if !self.is_eof {
                    if !self.fill() {
                        break;
                    }
                } else {
                    break;
                }
            }
            let b = &self.buf[self.begin..self.end];
            let pos = if delim == 2 {
                b.iter().position(|&c| c == b'\n')
            } else {
                b.iter().position(|&c| c == b' ' || (9..=13).contains(&c))
            };
            let i = match pos {
                Some(p) => self.begin + p,
                None => self.end,
            };
            gotany = true;
            s.extend_from_slice(&self.buf[self.begin..i]);
            self.begin = i + 1;
            if i < self.end {
                *dret = self.buf[i] as i32;
                break;
            }
        }
        if !gotany && self.is_eof && self.begin >= self.end {
            return -1;
        }
        if delim == 2 && s.len() > 1 && s[s.len() - 1] == b'\r' {
            s.pop();
        }
        s.len() as i64
    }
}

pub struct KSeq {
    ks: KStream,
    last_char: i32,
    pub name: Vec<u8>,
    pub comment: Vec<u8>,
    pub seq: Vec<u8>,
    pub qual: Vec<u8>,
    pub is_fastq: bool,
}

impl KSeq {
    pub fn new(ks: KStream) -> KSeq {
        KSeq { ks, last_char: 0, name: vec![], comment: vec![], seq: vec![], qual: vec![], is_fastq: false }
    }

    /// Returns length >= 0, -1 on EOF, -2 on truncated quality.
    pub fn read(&mut self) -> i64 {
        let mut c: i32;
        if self.last_char == 0 {
            loop {
                c = self.ks.getc();
                if c == -1 || c == b'>' as i32 || c == b'@' as i32 {
                    break;
                }
            }
            if c == -1 {
                return -1;
            }
            self.last_char = c;
        }
        self.comment.clear();
        self.seq.clear();
        self.qual.clear();
        self.is_fastq = false;
        let mut d = 0;
        if self.ks.getuntil(0, &mut self.name, false, &mut d) < 0 {
            return -1;
        }
        if d != b'\n' as i32 {
            let mut d2 = 0;
            self.ks.getuntil(2, &mut self.comment, false, &mut d2);
        }
        loop {
            c = self.ks.getc();
            if c == -1 || c == b'>' as i32 || c == b'+' as i32 || c == b'@' as i32 {
                break;
            }
            if c == b'\n' as i32 {
                continue;
            }
            self.seq.push(c as u8);
            let mut d2 = 0;
            self.ks.getuntil(2, &mut self.seq, true, &mut d2);
        }
        if c == b'>' as i32 || c == b'@' as i32 {
            self.last_char = c;
        }
        if c != b'+' as i32 {
            return self.seq.len() as i64;
        }
        loop {
            c = self.ks.getc();
            if c == -1 || c == b'\n' as i32 {
                break;
            }
        }
        if c == -1 {
            return -2;
        }
        loop {
            let mut d2 = 0;
            if self.ks.getuntil(2, &mut self.qual, true, &mut d2) < 0 {
                break;
            }
            if self.qual.len() >= self.seq.len() {
                break;
            }
        }
        self.last_char = 0;
        self.is_fastq = true;
        if self.seq.len() != self.qual.len() {
            return -2;
        }
        self.seq.len() as i64
    }

    fn to_rec(&self, trim: bool) -> Rec {
        let mut name = self.name.clone();
        if trim {
            let l = name.len();
            if l > 2 && name[l - 2] == b'/' && name[l - 1].is_ascii_digit() {
                name.truncate(l - 2);
            }
        }
        Rec {
            name,
            comment: if self.comment.is_empty() { None } else { Some(self.comment.clone()) },
            seq: self.seq.clone(),
            qual: if self.is_fastq && !self.qual.is_empty() { Some(self.qual.clone()) } else { None },
            sam: Vec::new(),
        }
    }
}

/// bseq_read: read up to `chunk_size` bases (interleaving two files if given).
pub fn bseq_read(chunk_size: i64, ks1: &mut KSeq, ks2: Option<&mut KSeq>) -> Vec<Rec> {
    let mut seqs: Vec<Rec> = Vec::new();
    let mut size: i64 = 0;
    let mut ks2 = ks2;
    loop {
        if ks1.read() < 0 {
            break;
        }
        if let Some(k2) = ks2.as_deref_mut() {
            if k2.read() < 0 {
                eprintln!("[W::bseq_read] the 2nd file has fewer sequences.");
                break;
            }
        }
        let r = ks1.to_rec(true);
        size += r.seq.len() as i64;
        seqs.push(r);
        if let Some(k2) = ks2.as_deref_mut() {
            let r = k2.to_rec(true);
            size += r.seq.len() as i64;
            seqs.push(r);
        }
        if size >= chunk_size && (seqs.len() & 1) == 0 {
            break;
        }
    }
    if size == 0 {
        if let Some(k2) = ks2.as_deref_mut() {
            if k2.read() >= 0 {
                eprintln!("[W::bseq_read] the 1st file has fewer sequences.");
            }
        }
    }
    seqs
}
