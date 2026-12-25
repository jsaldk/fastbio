use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use rayon::prelude::*;

use crate::bai::default_picard_bai_path;
use crate::bam::{BamHeader, BamReader, BamRecRef};
use crate::bgzf::{BgzfReader, BgzfWriter};
use crate::sam::{format_bam_to_sam, parse_sam_header, parse_sam_line_to_bam};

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
        if p == Path::new("-") || p == Path::new("/dev/stdin") {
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

    /// Stream every record sequentially (pipelined BGZF for BAM, SIMD memchr for SAM).
    pub fn for_each_record<F>(&mut self, mut visit: F) -> io::Result<()>
    where
        F: FnMut(BamRecRef<'_>) -> io::Result<()> + Send,
    {
        match self {
            AlignmentInput::Bam(b) => b.for_each_record_pipelined(visit),
            AlignmentInput::Sam {
                backing,
                header,
                pos,
                threads,
            } => {
                let data = backing.as_bytes();
                let mut cur = *pos;
                let mut slab = Vec::new();
                let mut spans = Vec::new();
                let batch_target = 4 * 1024 * 1024;
                while cur < data.len() {
                    let approx_end = (cur + batch_target).min(data.len());
                    let end = if approx_end >= data.len() {
                        data.len()
                    } else {
                        match memchr::memchr(b'\n', &data[approx_end..]) {
                            Some(off) => approx_end + off + 1,
                            None => data.len(),
                        }
                    };
                    let chunk = &data[cur..end];
                    cur = end;
                    slab.clear();
                    spans.clear();
                    if *threads > 1 && chunk.len() >= 256 * 1024 {
                        let slices = split_newline_chunks(chunk, (*threads * 2).min(64));
                        let hdr_ref = &*header;
                        #[allow(clippy::type_complexity)]
                        let parts: io::Result<Vec<(Vec<u8>, Vec<(usize, usize)>)>> = slices
                            .par_iter()
                            .map(|&sub| parse_sam_chunk(sub, hdr_ref))
                            .collect();
                        for (ps, psp) in parts? {
                            let base = slab.len();
                            slab.extend_from_slice(&ps);
                            for (s, e) in psp {
                                spans.push((base + s, base + e));
                            }
                        }
                    } else {
                        let (ps, psp) = parse_sam_chunk(chunk, header)?;
                        slab = ps;
                        spans = psp;
                    }
                    for &(s, e) in &spans {
                        visit(BamRecRef::from_validated(&slab[s..e]))?;
                    }
                }
                *pos = cur;
                Ok(())
            }
        }
    }

    /// Zero-copy batch walker: yields `(&[u8], &[(usize, usize)])` directly from the BGZF
    /// decompression slab for BAM (zero per-record copying!) or parallel-parsed chunks for SAM.
    pub fn for_each_batch<F>(&mut self, mut visit: F) -> io::Result<()>
    where
        F: FnMut(&[u8], &[(usize, usize)]) -> io::Result<()>,
    {
        match self {
            AlignmentInput::Bam(b) => {
                let mut spans = Vec::with_capacity(65536);
                while let Some((slab, sp)) = b.next_zero_copy_batch(&mut spans)? {
                    visit(slab, sp)?;
                }
                Ok(())
            }
            AlignmentInput::Sam { .. } => {
                let mut slab = Vec::new();
                let mut spans = Vec::new();
                while self.next_record_batch(8 * 1024 * 1024, &mut slab, &mut spans)? {
                    visit(&slab, &spans)?;
                }
                Ok(())
            }
        }
    }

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
                    #[allow(clippy::type_complexity)]
                    let parts: io::Result<Vec<(Vec<u8>, Vec<(usize, usize)>)>> = slices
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

#[allow(clippy::type_complexity)]
fn parse_sam_chunk(
    chunk: &[u8],
    hdr: &BamHeader,
) -> io::Result<(Vec<u8>, Vec<(usize, usize)>)> {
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

pub enum AlignmentOutput {
    Bam {
        writer: BgzfWriter<Box<dyn Write + Send>>,
        bai_path: Option<PathBuf>,
    },
    Sam {
        writer: BufWriter<Box<dyn Write + Send>>,
        header: BamHeader,
        line_buf: Vec<u8>,
    },
}

impl AlignmentOutput {
    pub fn create<P: AsRef<Path>>(
        path: P,
        header: &BamHeader,
        compression_level: u32,
        threads: usize,
        create_index: bool,
    ) -> io::Result<Self> {
        let p = path.as_ref();
        let is_sam = p
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("sam"))
            .unwrap_or(false);

        let sink: Box<dyn Write + Send> = if p == Path::new("-") || p == Path::new("/dev/stdout") {
            Box::new(io::stdout())
        } else {
            Box::new(File::create(p)?)
        };

        if is_sam {
            let mut writer = BufWriter::with_capacity(1024 * 1024, sink);
            writer.write_all(&header.text)?;
            if !header.text.is_empty() && *header.text.last().unwrap() != b'\n' {
                writer.write_all(b"\n")?;
            }
            Ok(AlignmentOutput::Sam {
                writer,
                header: header.clone(),
                line_buf: Vec::with_capacity(1024),
            })
        } else {
            let mut writer = BgzfWriter::new(sink, compression_level, threads);
            let bai_path = if create_index && p != Path::new("-") && p != Path::new("/dev/stdout") {
                writer.enable_bai(header.refs.len());
                Some(default_picard_bai_path(p))
            } else {
                None
            };
            let mut hdr_bytes = Vec::with_capacity(header.text.len() + header.refs.len() * 24 + 16);
            header.encode_bam_header(&mut hdr_bytes);
            writer.write_all_bytes(&hdr_bytes)?;
            Ok(AlignmentOutput::Bam { writer, bai_path })
        }
    }

    #[inline]
    pub fn write_record(&mut self, raw: &[u8]) -> io::Result<()> {
        match self {
            AlignmentOutput::Bam { writer, bai_path } => {
                if bai_path.is_some() {
                    let beg_uoff = writer.current_uncompressed_offset();
                    writer.write_bam_record(raw)?;
                    let end_uoff = writer.current_uncompressed_offset();
                    let rec = BamRecRef::from_validated(raw);
                    writer.note_bai_record(
                        rec.tid(),
                        rec.pos(),
                        rec.end_pos(),
                        rec.is_unmapped(),
                        beg_uoff,
                        end_uoff,
                    );
                } else {
                    writer.write_bam_record(raw)?;
                }
                Ok(())
            }
            AlignmentOutput::Sam {
                writer,
                header,
                line_buf,
            } => {
                line_buf.clear();
                format_bam_to_sam(BamRecRef::from_validated(raw), header, line_buf);
                writer.write_all(line_buf)
            }
        }
    }

    #[inline]
    pub fn is_bam_without_index(&self) -> bool {
        matches!(self, AlignmentOutput::Bam { bai_path: None, .. })
    }

    #[inline]
    pub fn write_raw_bam_bytes(&mut self, bytes: &[u8]) -> io::Result<()> {
        match self {
            AlignmentOutput::Bam { writer, .. } => writer.write_all_bytes(bytes),
            AlignmentOutput::Sam { .. } => {
                Err(io::Error::new(io::ErrorKind::Unsupported, "not BAM output"))
            }
        }
    }

    pub fn finish(self) -> io::Result<()> {
        match self {
            AlignmentOutput::Bam { writer, bai_path } => {
                let (_w, bai) = writer.finish_with_bai()?;
                if let (Some(path), Some(idx)) = (bai_path, bai) {
                    idx.write_to_path(path)?;
                }
                Ok(())
            }
            AlignmentOutput::Sam { mut writer, .. } => writer.flush(),
        }
    }
}
