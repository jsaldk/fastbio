use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use memmap2::Mmap;
use rayon::prelude::*;

use crate::bam::{BamHeader, BamReader};
use crate::bgzf::BgzfReader;
use crate::sam::{parse_sam_header, parse_sam_line_to_bam};

type ParsedSamChunk = (Vec<u8>, Vec<(usize, usize)>);

pub fn init_thread_pool(total_threads: usize) {
    let n = total_threads.max(1);
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build_global();
}

pub enum SamBacking {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

impl SamBacking {
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            SamBacking::Mmap(m) => m,
            SamBacking::Owned(v) => v,
        }
    }
}

pub enum AlignmentInput {
    Bam(BamReader),
    Sam {
        backing: SamBacking,
        header: BamHeader,
        pos: usize,
        threads: usize,
    },
}

impl AlignmentInput {
    pub fn open<P: AsRef<Path>>(path: P, threads: usize) -> io::Result<Self> {
        let p = path.as_ref();
        if p == Path::new("-") {
            return Self::from_stdin(threads);
        }
        let file = File::open(p)?;
        let meta = file.metadata()?;
        if meta.is_file() {
            if meta.len() == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "empty input alignment file",
                ));
            }
            let mmap = unsafe { Mmap::map(&file)? };
            let is_bam = (mmap.len() >= 2 && mmap[0] == 0x1f && mmap[1] == 0x8b)
                || (mmap.len() >= 4 && &mmap[0..4] == b"BAM\x01");
            if is_bam {
                drop(mmap);
                let bam = BamReader::open(p, threads)?;
                Ok(AlignmentInput::Bam(bam))
            } else {
                let (header, pos) = parse_sam_header(&mmap)?;
                Ok(AlignmentInput::Sam {
                    backing: SamBacking::Mmap(mmap),
                    header,
                    pos,
                    threads,
                })
            }
        } else {
            // FIFO / pipe / special file
            let mut reader = file;
            let mut head = [0u8; 4];
            let mut got = 0;
            while got < 4 {
                let n = reader.read(&mut head[got..])?;
                if n == 0 {
                    break;
                }
                got += n;
            }
            if got == 0 {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "empty input"));
            }
            let is_bam = (got >= 2 && head[0] == 0x1f && head[1] == 0x8b)
                || (got == 4 && &head == b"BAM\x01");
            let chained = io::Cursor::new(head[..got].to_vec()).chain(reader);
            if is_bam {
                let bgzf = BgzfReader::from_reader(Box::new(chained), threads)?;
                Ok(AlignmentInput::Bam(BamReader::from_bgzf(bgzf)?))
            } else {
                let mut data = Vec::new();
                let mut c = chained;
                c.read_to_end(&mut data)?;
                let (header, pos) = parse_sam_header(&data)?;
                Ok(AlignmentInput::Sam {
                    backing: SamBacking::Owned(data),
                    header,
                    pos,
                    threads,
                })
            }
        }
    }

    fn from_stdin(threads: usize) -> io::Result<Self> {
        let mut stdin = io::stdin();
        let mut head = [0u8; 4];
        let mut got = 0;
        while got < 4 {
            let n = stdin.read(&mut head[got..])?;
            if n == 0 {
                break;
            }
            got += n;
        }
        if got == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "empty stdin"));
        }
        let is_bam = (got >= 2 && head[0] == 0x1f && head[1] == 0x8b)
            || (got == 4 && &head == b"BAM\x01");
        let chained = io::Cursor::new(head[..got].to_vec()).chain(stdin);
        if is_bam {
            let bgzf = BgzfReader::from_reader(Box::new(chained), threads)?;
            Ok(AlignmentInput::Bam(BamReader::from_bgzf(bgzf)?))
        } else {
            let mut data = Vec::new();
            let mut c = chained;
            c.read_to_end(&mut data)?;
            let (header, pos) = parse_sam_header(&data)?;
            Ok(AlignmentInput::Sam {
                backing: SamBacking::Owned(data),
                header,
                pos,
                threads,
            })
        }
    }

    pub fn header(&self) -> &BamHeader {
        match self {
            AlignmentInput::Bam(b) => &b.header,
            AlignmentInput::Sam { header, .. } => header,
        }
    }

    /// Read the next batch of validated BAM record bodies into `slab` + `spans`.
    /// For SAM input, splits strictly on `\n` boundaries (never fixed-length skips)
    /// and parses lines in parallel across `threads`.
    pub fn next_record_batch(
        &mut self,
        max_bytes: usize,
        slab: &mut Vec<u8>,
        spans: &mut Vec<(usize, usize)>,
    ) -> io::Result<bool> {
        match self {
            AlignmentInput::Bam(b) => b.next_record_batch(max_bytes, slab, spans),
            AlignmentInput::Sam {
                backing,
                header,
                pos,
                threads,
            } => {
                slab.clear();
                spans.clear();
                let data = backing.as_bytes();
                if *pos >= data.len() {
                    return Ok(false);
                }
                let start = *pos;
                let approx_end = (start + max_bytes.max(1024 * 1024) * 2).min(data.len());
                let end = if approx_end >= data.len() {
                    data.len()
                } else {
                    match memchr::memchr(b'\n', &data[approx_end..]) {
                        Some(off) => approx_end + off + 1,
                        None => data.len(),
                    }
                };
                *pos = end;
                let chunk = &data[start..end];

                if *threads > 1 && chunk.len() >= 256 * 1024 {
                    let slices = split_newline_chunks(chunk, (*threads * 2).min(64));
                    let hdr_ref = &*header;
                    let parts: io::Result<Vec<ParsedSamChunk>> = slices
                        .par_iter()
                        .map(|&sub| parse_sam_chunk(sub, hdr_ref))
                        .collect();
                    for (part_slab, part_spans) in parts? {
                        let base = slab.len();
                        slab.extend_from_slice(&part_slab);
                        spans.reserve(part_spans.len());
                        for (s, e) in part_spans {
                            spans.push((base + s, base + e));
                        }
                    }
                } else {
                    let (part_slab, part_spans) = parse_sam_chunk(chunk, header)?;
                    *slab = part_slab;
                    *spans = part_spans;
                }
                Ok(!spans.is_empty())
            }
        }
    }
}

/// Partition `buf` into up to `n_parts` non-overlapping sub-slices aligned strictly to `\n`.
pub fn split_newline_chunks(buf: &[u8], n_parts: usize) -> Vec<&[u8]> {
    if buf.is_empty() || n_parts <= 1 {
        return vec![buf];
    }
    let step = buf.len().div_ceil(n_parts);
    let mut out = Vec::with_capacity(n_parts);
    let mut cur = 0;
    while cur < buf.len() {
        let target = (cur + step).min(buf.len());
        let end = if target >= buf.len() {
            buf.len()
        } else {
            match memchr::memchr(b'\n', &buf[target..]) {
                Some(off) => target + off + 1,
                None => buf.len(),
            }
        };
        if end > cur {
            out.push(&buf[cur..end]);
        }
        cur = end;
    }
    out
}

fn parse_sam_chunk(
    chunk: &[u8],
    hdr: &BamHeader,
) -> io::Result<ParsedSamChunk> {
    let mut slab = Vec::with_capacity(chunk.len() / 2);
    let mut spans = Vec::with_capacity(chunk.len() / 200);
    let mut p = 0;
    while p < chunk.len() {
        let nl = match memchr::memchr(b'\n', &chunk[p..]) {
            Some(off) => p + off,
            None => chunk.len(),
        };
        let line = &chunk[p..nl];
        p = (nl + 1).min(chunk.len());
        if line.is_empty() || line == b"\r" {
            continue;
        }
        if line[0] == b'@' {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "header line encountered after alignment records",
            ));
        }
        let s = slab.len();
        parse_sam_line_to_bam(line, hdr, &mut slab, false)?;
        spans.push((s, slab.len()));
    }
    Ok((slab, spans))
}
