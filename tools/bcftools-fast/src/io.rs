use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::bcf::{
    decode_bcf_header, decode_bcf_record_to_vcf_with_scratch, encode_bcf_header,
    peek_bcf_record_coords, BcfDecodeScratch,
};
use crate::bgzf::{BgzfReader, BgzfWriter, FlatBatch, StreamCompression};
use crate::index::{Chunk, GenomicIndex};
use crate::region::RegionSet;
use crate::vcf::VcfHeader;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputFormat {
    Vcf,
    VcfGz,
    Bcf,
    BcfUncompressed,
}

impl OutputFormat {
    /// Parse `-O` argument (`v`, `z`, `b`, `u`, optionally followed by level digit `0..9`).
    pub fn parse(s: &str) -> io::Result<(Self, Option<u32>)> {
        let bytes = s.as_bytes();
        if bytes.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty -O format"));
        }
        let fmt = match bytes[0] {
            b'v' => OutputFormat::Vcf,
            b'z' => OutputFormat::VcfGz,
            b'b' => OutputFormat::Bcf,
            b'u' => OutputFormat::BcfUncompressed,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("unknown output type '{}', expected b|u|z|v", s),
                ));
            }
        };
        let lvl = if bytes.len() >= 2 && bytes[1].is_ascii_digit() {
            Some((bytes[1] - b'0') as u32)
        } else {
            None
        };
        Ok((fmt, lvl))
    }

    pub fn extension(&self) -> &'static str {
        match self {
            OutputFormat::Vcf => "vcf",
            OutputFormat::VcfGz => "vcf.gz",
            OutputFormat::Bcf | OutputFormat::BcfUncompressed => "bcf",
        }
    }

    pub fn is_bcf(&self) -> bool {
        matches!(self, OutputFormat::Bcf | OutputFormat::BcfUncompressed)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputKind {
    Vcf,
    Bcf,
}

/// High-throughput unified reader for plain VCF, BGZF VCF, plain-gzip VCF, BGZF BCF, and uncompressed BCF.
pub struct VariantReader {
    pub path: PathBuf,
    pub kind: InputKind,
    pub header: VcfHeader,
    pub bgzf: BgzfReader,
    batch: FlatBatch,
    cursor: usize,
    eof: bool,
    /// Optional indexed region-seek state
    indexed_chunks: Option<Vec<Chunk>>,
    chunk_idx: usize,
    current_chunk_end: u64,
    active_regions: Option<RegionSet>,
}

impl VariantReader {
    pub fn open<P: AsRef<Path>>(path: P, threads: usize) -> io::Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let mut bgzf = BgzfReader::open_path(&path_buf, threads)?;
        let mut batch = FlatBatch::new();

        // Read initial small batch to inspect magic & parse header
        let ok = bgzf.fill_flat_batch(&mut batch, 0, Some(2))?;
        if !ok || batch.slab.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "empty VCF/BCF input",
            ));
        }

        let is_bcf = batch.slab.len() >= 4 && &batch.slab[0..4] == b"BCF\x02";
        if is_bcf {
            // Ensure full BCF header is in slab
            while batch.slab.len() < 9 {
                let prev_len = batch.slab.len();
                if !bgzf.fill_flat_batch(&mut batch, prev_len, Some(2))? {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated BCF header",
                    ));
                }
            }
            let l_text =
                u32::from_le_bytes([batch.slab[5], batch.slab[6], batch.slab[7], batch.slab[8]])
                    as usize;
            let hdr_total = 9 + l_text;
            while batch.slab.len() < hdr_total {
                let prev_len = batch.slab.len();
                if !bgzf.fill_flat_batch(&mut batch, prev_len, Some(4))? {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated BCF header text",
                    ));
                }
            }
            let (header, consumed) = decode_bcf_header(&batch.slab)?;
            Ok(Self {
                path: path_buf,
                kind: InputKind::Bcf,
                header,
                bgzf,
                batch,
                cursor: consumed,
                eof: false,
                indexed_chunks: None,
                chunk_idx: 0,
                current_chunk_end: u64::MAX,
                active_regions: None,
            })
        } else {
            // Text VCF: read until `#CHROM` line ends with `\n`
            let mut scan_pos = 0usize;
            let header_end = loop {
                if let Some(end) = find_vcf_header_end(&batch.slab, &mut scan_pos)? {
                    break end;
                }
                let prev_len = batch.slab.len();
                if !bgzf.fill_flat_batch(&mut batch, prev_len, Some(4))? {
                    // Maybe header-only VCF with no trailing newline
                    if let Some(end) = find_vcf_header_end_eof(&batch.slab)? {
                        break end;
                    }
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "VCF input missing #CHROM header line",
                    ));
                }
            };
            let header = VcfHeader::parse_from_bytes(&batch.slab[..header_end])?;
            Ok(Self {
                path: path_buf,
                kind: InputKind::Vcf,
                header,
                bgzf,
                batch,
                cursor: header_end,
                eof: false,
                indexed_chunks: None,
                chunk_idx: 0,
                current_chunk_end: u64::MAX,
                active_regions: None,
            })
        }
    }

    pub fn compression(&self) -> StreamCompression {
        self.bgzf.compression()
    }

    /// For seekable BGZF inputs, return `(remaining_uncompressed_bytes_in_initial_slab, next_file_coffset)`
    /// right after the header so `reheader` can stream-copy the remaining raw BGZF blocks without recompressing!
    pub fn bgzf_tail_after_header(&self) -> Option<(&[u8], u64)> {
        if !self.bgzf.is_bgzf() || self.path == Path::new("-") {
            return None;
        }
        let next_coff = self.bgzf.current_coffset();
        Some((&self.batch.slab[self.cursor..], next_coff))
    }

    /// Activate indexed random-access querying for `regions` if a `.csi`/`.tbi` index exists
    /// and input is seekable BGZF. Returns `Ok(true)` if index jump activated, `Ok(false)` if streaming fallback.
    pub fn try_enable_region_index(&mut self, regions: &RegionSet) -> io::Result<bool> {
        if regions.exclude || regions.is_empty() || !self.bgzf.is_bgzf() || self.path == Path::new("-") {
            return Ok(false);
        }
        let Some(idx_path) = GenomicIndex::find_for_file(&self.path) else {
            return Ok(false);
        };
        let gidx = GenomicIndex::load(&idx_path)?;
        let mut all_chunks: Vec<Chunk> = Vec::new();
        for r in &regions.ordered {
            let fallback_tid = self.header.contig_map.get(&r.chrom).copied();
            if let Some(tid) = gidx.resolve_tid(&r.chrom, fallback_tid) {
                let beg0 = (r.beg.saturating_sub(1)) as i64;
                let end0 = if r.end == u64::MAX {
                    (1i64 << (gidx.min_shift + 3 * gidx.depth)) - 1
                } else {
                    r.end as i64
                };
                all_chunks.extend(gidx.query_chunks(tid, beg0, end0));
            }
        }
        if all_chunks.is_empty() {
            // Known empty result from index!
            self.indexed_chunks = Some(Vec::new());
            self.chunk_idx = 0;
            self.eof = true;
            self.batch.slab.clear();
            self.cursor = 0;
            return Ok(true);
        }
        // Sort and merge overlapping chunks across regions
        all_chunks.sort_unstable_by_key(|c| c.beg);
        let mut merged: Vec<Chunk> = Vec::with_capacity(all_chunks.len());
        for c in all_chunks {
            if let Some(last) = merged.last_mut() {
                if c.beg <= last.end || (c.beg >> 16) == (last.end >> 16) {
                    if c.end > last.end {
                        last.end = c.end;
                    }
                } else {
                    merged.push(c);
                }
            } else {
                merged.push(c);
            }
        }
        self.indexed_chunks = Some(merged);
        self.chunk_idx = 0;
        self.active_regions = Some(regions.clone());
        self.eof = false;
        self.seek_next_chunk()?;
        Ok(true)
    }

    fn seek_next_chunk(&mut self) -> io::Result<bool> {
        let Some(chunks) = self.indexed_chunks.as_ref() else {
            return Ok(false);
        };
        if self.chunk_idx >= chunks.len() {
            self.eof = true;
            self.batch.slab.clear();
            self.cursor = 0;
            return Ok(false);
        }
        let c = chunks[self.chunk_idx];
        self.chunk_idx += 1;
        let coff = c.beg >> 16;
        let uoff = (c.beg & 0xffff) as usize;
        self.bgzf.seek_coffset(coff)?;
        self.current_chunk_end = c.end;
        self.batch.slab.clear();
        self.batch.spans.clear();
        let ok = self.bgzf.fill_flat_batch(&mut self.batch, 0, Some(4))?;
        if !ok || uoff >= self.batch.slab.len() {
            return self.seek_next_chunk();
        }
        self.cursor = uoff;
        Ok(true)
    }

    /// Refill internal slab preserving unconsumed tail bytes `[cursor..]`.
    fn refill_slab(&mut self) -> io::Result<bool> {
        if self.eof {
            return Ok(false);
        }
        // If indexed chunk mode, check if we passed current_chunk_end
        if self.indexed_chunks.is_some() {
            let cur_voff = self.batch.voffset_at(self.cursor);
            if cur_voff >= self.current_chunk_end {
                return self.seek_next_chunk();
            }
        }
        let rem = self.batch.slab.len().saturating_sub(self.cursor);
        if self.cursor > 0 && rem > 0 {
            self.batch.slab.copy_within(self.cursor.., 0);
        }
        self.batch.slab.truncate(rem);
        self.cursor = 0;

        let ok = self.bgzf.fill_flat_batch(&mut self.batch, rem, None)?;
        if !ok {
            if self.indexed_chunks.is_some() {
                if rem > 0 {
                    return Ok(true);
                }
                return self.seek_next_chunk();
            }
            self.eof = true;
            return Ok(rem > 0);
        }
        Ok(true)
    }

    /// Read the next batch of complete VCF text lines (as a contiguous byte slab ending at `\n` or EOF).
    /// Only valid when `self.kind == InputKind::Vcf`.
    pub fn next_vcf_slab(&mut self, out: &mut Vec<u8>) -> io::Result<bool> {
        debug_assert_eq!(self.kind, InputKind::Vcf);
        out.clear();

        if self.indexed_chunks.is_some() {
            // In indexed chunk mode, read lines until chunk end or batch boundary
            loop {
                if self.eof {
                    return Ok(!out.is_empty());
                }
                if self.cursor >= self.batch.slab.len() {
                    if !self.refill_slab()? {
                        return Ok(!out.is_empty());
                    }
                    if self.batch.slab.is_empty() {
                        continue;
                    }
                }
                // Check voffset against current_chunk_end
                let cur_voff = self.batch.voffset_at(self.cursor);
                if cur_voff >= self.current_chunk_end {
                    if !self.seek_next_chunk()? {
                        return Ok(!out.is_empty());
                    }
                    continue;
                }
                let slice = &self.batch.slab[self.cursor..];
                if let Some(nl) = memchr::memchr(b'\n', slice) {
                    let line = &slice[..nl];
                    self.cursor += nl + 1;
                    if !line.is_empty() && line[0] != b'#' {
                        out.extend_from_slice(line);
                        out.push(b'\n');
                    }
                    if out.len() >= 1024 * 1024 {
                        return Ok(true);
                    }
                } else {
                    // Partial line at end of batch; refill
                    let prev_len = self.batch.slab.len() - self.cursor;
                    if !self.refill_slab()? {
                        let tail = &self.batch.slab[self.cursor..];
                        if !tail.is_empty() && tail[0] != b'#' {
                            out.extend_from_slice(tail);
                            out.push(b'\n');
                        }
                        self.cursor = self.batch.slab.len();
                        return Ok(!out.is_empty());
                    }
                    if self.batch.slab.len() == prev_len && self.eof {
                        let tail = &self.batch.slab[self.cursor..];
                        if !tail.is_empty() && tail[0] != b'#' {
                            out.extend_from_slice(tail);
                            out.push(b'\n');
                        }
                        self.cursor = self.batch.slab.len();
                        return Ok(!out.is_empty());
                    }
                }
            }
        }

        // Fast streaming mode: grab all complete lines in the current batch slab in O(1)
        loop {
            let avail = &self.batch.slab[self.cursor..];
            if !avail.is_empty() {
                if let Some(last_nl) = memchr::memrchr(b'\n', avail) {
                    out.extend_from_slice(&avail[..=last_nl]);
                    self.cursor += last_nl + 1;
                    return Ok(true);
                }
            }
            if self.eof {
                let tail = &self.batch.slab[self.cursor..];
                if !tail.is_empty() {
                    out.extend_from_slice(tail);
                    out.push(b'\n');
                    self.cursor = self.batch.slab.len();
                    return Ok(true);
                }
                return Ok(false);
            }
            let before = self.batch.slab.len() - self.cursor;
            let got = self.refill_slab()?;
            if !got {
                return Ok(false);
            }
            if self.eof && self.batch.slab.len() - self.cursor == before {
                let tail = &self.batch.slab[self.cursor..];
                if !tail.is_empty() {
                    out.extend_from_slice(tail);
                    out.push(b'\n');
                    self.cursor = self.batch.slab.len();
                    return Ok(true);
                }
                return Ok(false);
            }
        }
    }

    /// Read the next batch of complete raw BCF records into `out`, returning record byte ranges `(start, end)`.
    /// Only valid when `self.kind == InputKind::Bcf`.
    pub fn next_bcf_slab(&mut self, out: &mut Vec<u8>, ranges: &mut Vec<(usize, usize)>) -> io::Result<bool> {
        debug_assert_eq!(self.kind, InputKind::Bcf);
        out.clear();
        ranges.clear();

        loop {
            if self.eof {
                return Ok(!ranges.is_empty());
            }
            if self.indexed_chunks.is_some() {
                let cur_voff = self.batch.voffset_at(self.cursor);
                if cur_voff >= self.current_chunk_end {
                    if !self.seek_next_chunk()? {
                        return Ok(!ranges.is_empty());
                    }
                    continue;
                }
            }
            // Scan all complete records available in `self.batch.slab[self.cursor..]`
            let mut pos = self.cursor;
            let slab_len = self.batch.slab.len();
            let mut hit_chunk_end = false;

            while pos + 8 <= slab_len {
                if self.indexed_chunks.is_some() {
                    let voff = self.batch.voffset_at(pos);
                    if voff >= self.current_chunk_end {
                        hit_chunk_end = true;
                        break;
                    }
                }
                let l_shared = u32::from_le_bytes([
                    self.batch.slab[pos],
                    self.batch.slab[pos + 1],
                    self.batch.slab[pos + 2],
                    self.batch.slab[pos + 3],
                ]) as usize;
                let l_indiv = u32::from_le_bytes([
                    self.batch.slab[pos + 4],
                    self.batch.slab[pos + 5],
                    self.batch.slab[pos + 6],
                    self.batch.slab[pos + 7],
                ]) as usize;
                if l_shared < 24 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "corrupt BCF record (l_shared < 24)",
                    ));
                }
                let rec_len = 8 + l_shared + l_indiv;
                if pos + rec_len > slab_len {
                    break;
                }
                let dst_start = out.len();
                out.extend_from_slice(&self.batch.slab[pos..pos + rec_len]);
                ranges.push((dst_start, out.len()));
                pos += rec_len;
            }

            self.cursor = pos;
            if hit_chunk_end {
                if !self.seek_next_chunk()? {
                    return Ok(!ranges.is_empty());
                }
                if !ranges.is_empty() {
                    return Ok(true);
                }
                continue;
            }

            if !ranges.is_empty() {
                return Ok(true);
            }

            // Need more bytes for a complete record
            let rem_before = self.batch.slab.len() - self.cursor;
            let ok = self.refill_slab()?;
            if !ok {
                if rem_before > 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated BCF record at EOF",
                    ));
                }
                return Ok(false);
            }
            if self.eof && self.batch.slab.len() - self.cursor == rem_before {
                if rem_before > 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated BCF record at EOF",
                    ));
                }
                return Ok(false);
            }
        }
    }

    /// Unified batch reader that yields complete VCF text lines (converting BCF chunks in parallel when needed!).
    pub fn next_unified_vcf_slab(&mut self, out: &mut Vec<u8>, threads: usize) -> io::Result<bool> {
        match self.kind {
            InputKind::Vcf => self.next_vcf_slab(out),
            InputKind::Bcf => {
                debug_assert_eq!(self.kind, InputKind::Bcf);
                out.clear();
                let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(2048);

                let (slab_slice, hit_chunk_end) = loop {
                    if self.eof {
                        break (&self.batch.slab[..0], false);
                    }
                    if self.indexed_chunks.is_some() {
                        let cur_voff = self.batch.voffset_at(self.cursor);
                        if cur_voff >= self.current_chunk_end {
                            if !self.seek_next_chunk()? {
                                break (&self.batch.slab[..0], false);
                            }
                            continue;
                        }
                    }
                    ranges.clear();
                    let mut pos = self.cursor;
                    let slab_len = self.batch.slab.len();
                    let mut chunk_end = false;

                    while pos + 8 <= slab_len {
                        if self.indexed_chunks.is_some() {
                            let voff = self.batch.voffset_at(pos);
                            if voff >= self.current_chunk_end {
                                chunk_end = true;
                                break;
                            }
                        }
                        let l_shared = u32::from_le_bytes([
                            self.batch.slab[pos],
                            self.batch.slab[pos + 1],
                            self.batch.slab[pos + 2],
                            self.batch.slab[pos + 3],
                        ]) as usize;
                        let l_indiv = u32::from_le_bytes([
                            self.batch.slab[pos + 4],
                            self.batch.slab[pos + 5],
                            self.batch.slab[pos + 6],
                            self.batch.slab[pos + 7],
                        ]) as usize;
                        if l_shared < 24 {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "corrupt BCF record (l_shared < 24)",
                            ));
                        }
                        let rec_len = 8 + l_shared + l_indiv;
                        if pos + rec_len > slab_len {
                            break;
                        }
                        ranges.push((pos, pos + rec_len));
                        pos += rec_len;
                    }

                    if !ranges.is_empty() {
                        self.cursor = pos;
                        break (self.batch.slab.as_slice(), chunk_end);
                    }

                    if chunk_end {
                        if !self.seek_next_chunk()? {
                            break (&self.batch.slab[..0], false);
                        }
                        continue;
                    }

                    let rem_before = self.batch.slab.len() - self.cursor;
                    let ok = self.refill_slab()?;
                    if !ok {
                        if rem_before > 0 {
                            return Err(io::Error::new(
                                io::ErrorKind::UnexpectedEof,
                                "truncated BCF record at EOF",
                            ));
                        }
                        break (&self.batch.slab[..0], false);
                    }
                    if self.eof && self.batch.slab.len() - self.cursor == rem_before {
                        if rem_before > 0 {
                            return Err(io::Error::new(
                                io::ErrorKind::UnexpectedEof,
                                "truncated BCF record at EOF",
                            ));
                        }
                        break (&self.batch.slab[..0], false);
                    }
                };

                if ranges.is_empty() {
                    return Ok(false);
                }

                if threads > 1 && ranges.len() >= 256 {
                    use rayon::prelude::*;
                    let chunk_sz = ranges.len().div_ceil(threads);
                    let hdr = &self.header;
                    let parts: io::Result<Vec<Vec<u8>>> = ranges
                        .par_chunks(chunk_sz)
                        .map(|chunk| {
                            let mut buf = Vec::with_capacity(chunk.len() * 256);
                            let mut scratch = BcfDecodeScratch::new(hdr);
                            for &(s, e) in chunk {
                                let rec = &slab_slice[s..e];
                                let l_shared = u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]) as usize;
                                decode_bcf_record_to_vcf_with_scratch(
                                    &rec[8..8 + l_shared],
                                    &rec[8 + l_shared..],
                                    hdr,
                                    &mut scratch,
                                    &mut buf,
                                )?;
                                buf.push(b'\n');
                            }
                            Ok(buf)
                        })
                        .collect();
                    for p in parts? {
                        out.extend_from_slice(&p);
                    }
                } else {
                    out.reserve(ranges.len() * 256);
                    let mut scratch = BcfDecodeScratch::new(&self.header);
                    for &(s, e) in &ranges {
                        let rec = &slab_slice[s..e];
                        let l_shared = u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]) as usize;
                        decode_bcf_record_to_vcf_with_scratch(
                            &rec[8..8 + l_shared],
                            &rec[8 + l_shared..],
                            &self.header,
                            &mut scratch,
                            out,
                        )?;
                        out.push(b'\n');
                    }
                }

                if hit_chunk_end {
                    let _ = self.seek_next_chunk()?;
                }
                Ok(true)
            }
        }
    }

    /// Scan all records with exact BGZF virtual offsets `(tid, beg0, end0, voff_beg, voff_end)` for `index`.
    pub fn scan_for_index<F>(&mut self, mut on_record: F) -> io::Result<()>
    where
        F: FnMut(&[u8], i64, i64, u64, u64) -> io::Result<()>,
    {
        if !self.bgzf.is_bgzf() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "input must be BGZF compressed to build an index",
            ));
        }

        // We need a fresh stream from offset 0 so spans accurately track every byte from the start
        self.bgzf.seek_coffset(0)?;
        let mut batch = FlatBatch::new();
        let mut header_done = false;
        let mut skip_bytes = 0usize;
        let mut global_consumed = 0usize;
        if self.kind == InputKind::Bcf {
            let ok = self.bgzf.fill_flat_batch(&mut batch, 0, Some(2))?;
            if !ok || batch.slab.len() < 9 {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated BCF"));
            }
            let l_text =
                u32::from_le_bytes([batch.slab[5], batch.slab[6], batch.slab[7], batch.slab[8]])
                    as usize;
            skip_bytes = 9 + l_text;
            self.bgzf.seek_coffset(0)?;
            batch = FlatBatch::new();
        }
        let mut slab: Vec<u8> = Vec::new();
        let mut cur: usize;

        // Clean exact virtual-offset-preserving span tracker:
        #[derive(Clone, Copy)]
        struct SpanWithUoff {
            coffset: u64,
            next_coffset: u64,
            uoff_base: u16,
            start: usize,
            end: usize,
        }

        let lookup_voff_mono = |spv: &[SpanWithUoff], sp_idx: &mut usize, pos: usize| -> u64 {
            if spv.is_empty() {
                return 0;
            }
            while *sp_idx + 1 < spv.len() && spv[*sp_idx].end <= pos {
                *sp_idx += 1;
            }
            let sp = spv[*sp_idx];
            if pos >= sp.end {
                sp.next_coffset << 16
            } else {
                (sp.coffset << 16) | ((sp.uoff_base as u64) + ((pos - sp.start) as u64))
            }
        };

        let mut spv: Vec<SpanWithUoff> = Vec::new();
        cur = 0;

        loop {
            let rem = slab.len().saturating_sub(cur);
            if cur > 0 {
                if rem > 0 {
                    slab.copy_within(cur.., 0);
                }
                slab.truncate(rem);
                let mut kept = Vec::with_capacity(spv.len());
                for sp in spv {
                    if sp.end > cur {
                        if sp.start < cur {
                            let cut = cur - sp.start;
                            kept.push(SpanWithUoff {
                                coffset: sp.coffset,
                                next_coffset: sp.next_coffset,
                                uoff_base: sp.uoff_base + cut as u16,
                                start: 0,
                                end: sp.end - cur,
                            });
                        } else {
                            kept.push(SpanWithUoff {
                                coffset: sp.coffset,
                                next_coffset: sp.next_coffset,
                                uoff_base: sp.uoff_base,
                                start: sp.start - cur,
                                end: sp.end - cur,
                            });
                        }
                    }
                }
                spv = kept;
                cur = 0;
            }

            let ok = self.bgzf.fill_flat_batch(&mut batch, 0, None)?;
            if ok && !batch.slab.is_empty() {
                let base = slab.len();
                slab.extend_from_slice(&batch.slab);
                for bsp in &batch.spans {
                    if bsp.end > bsp.start {
                        spv.push(SpanWithUoff {
                            coffset: bsp.coffset,
                            next_coffset: bsp.next_coffset,
                            uoff_base: 0,
                            start: base + bsp.start,
                            end: base + bsp.end,
                        });
                    }
                }
            }

            let mut sp_idx = 0usize;

            if self.kind == InputKind::Bcf {
                if !header_done {
                    let need = skip_bytes.saturating_sub(global_consumed);
                    let avail = slab.len() - cur;
                    if avail < need {
                        global_consumed += avail;
                        cur = slab.len();
                        if !ok {
                            return Err(io::Error::new(
                                io::ErrorKind::UnexpectedEof,
                                "truncated BCF header",
                            ));
                        }
                        continue;
                    }
                    cur += need;
                    global_consumed += need;
                    header_done = true;
                }

                while cur + 8 <= slab.len() {
                    if let Some((cid, pos0, rlen, rec_len)) = peek_bcf_record_coords(&slab[cur..]) {
                        let vbeg = lookup_voff_mono(&spv, &mut sp_idx, cur);
                        let vend = lookup_voff_mono(&spv, &mut sp_idx, cur + rec_len);
                        let cname = self
                            .header
                            .contigs
                            .get(cid as usize)
                            .map(|c| c.id.as_bytes())
                            .ok_or_else(|| {
                                io::Error::new(io::ErrorKind::InvalidData, "invalid BCF contig id")
                            })?;
                        let beg0 = pos0 as i64;
                        let end0 = beg0 + (rlen.max(1) as i64);
                        on_record(cname, beg0, end0, vbeg, vend)?;
                        cur += rec_len;
                    } else {
                        break;
                    }
                }
                if !ok {
                    if cur < slab.len() {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "truncated BCF record at EOF",
                        ));
                    }
                    break;
                }
            } else {
                // Fast VCF.GZ coordinate-only scan (only needs first 4 tabs: CHROM, POS, ID, REF!)
                let has_end_tag = self.header.infos.contains_key("END");
                while let Some(rel) = memchr::memchr(b'\n', &slab[cur..]) {
                    let line_start = cur;
                    let line_end = cur + rel;
                    let next_cur = line_end + 1;
                    let line = &slab[line_start..line_end];
                    cur = next_cur;
                    if line.is_empty() || line[0] == b'#' {
                        continue;
                    }
                    let (tabs, ntabs) = crate::simd::find_first_tabs::<4>(line);
                    if ntabs < 4 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "malformed VCF record in index",
                        ));
                    }
                    let chrom = &line[..tabs[0]];
                    let pos1 = crate::simd::parse_u64_fast(&line[tabs[0] + 1..tabs[1]]).ok_or_else(
                        || io::Error::new(io::ErrorKind::InvalidData, "invalid VCF POS in index"),
                    )?;
                    let rlen = (tabs[3] - (tabs[2] + 1)).max(1) as u64;
                    let mut end1 = pos1 + rlen - 1;
                    if has_end_tag {
                        let (t8, n8) = crate::simd::find_first_tabs::<8>(line);
                        if n8 >= 7 {
                            let info = if n8 >= 8 {
                                &line[t8[6] + 1..t8[7]]
                            } else {
                                &line[t8[6] + 1..]
                            };
                            if let Some(Some(eb)) = crate::simd::info_field_lookup(info, b"END") {
                                if let Some(ev) = crate::simd::parse_u64_fast(eb) {
                                    if ev >= pos1 {
                                        end1 = ev;
                                    }
                                }
                            }
                        }
                    }
                    let beg0 = pos1.saturating_sub(1) as i64;
                    let end0 = end1 as i64;
                    let vbeg = lookup_voff_mono(&spv, &mut sp_idx, line_start);
                    let vend = lookup_voff_mono(&spv, &mut sp_idx, next_cur);
                    on_record(chrom, beg0, end0, vbeg, vend)?;
                }
                if !ok {
                    if cur < slab.len() {
                        let line = &slab[cur..];
                        if !line.is_empty() && line[0] != b'#' {
                            let view = crate::vcf::VcfLineView::parse(line)?;
                            let beg0 = view.pos.saturating_sub(1) as i64;
                            let end0 = view.end_pos() as i64;
                            let vbeg = lookup_voff_mono(&spv, &mut sp_idx, cur);
                            let vend = lookup_voff_mono(&spv, &mut sp_idx, slab.len());
                            on_record(view.chrom, beg0, end0, vbeg, vend)?;
                        }
                    }
                    break;
                }
            }
        }
        Ok(())
    }
}

fn find_vcf_header_end(buf: &[u8], scan_pos: &mut usize) -> io::Result<Option<usize>> {
    let mut pos = *scan_pos;
    while let Some(rel) = memchr::memchr(b'\n', &buf[pos..]) {
        let line = &buf[pos..pos + rel];
        let next = pos + rel + 1;
        if line.starts_with(b"##") {
            pos = next;
            continue;
        }
        if line.starts_with(b"#CHROM") {
            *scan_pos = next;
            return Ok(Some(next));
        }
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "VCF missing #CHROM header line before data records",
        ));
    }
    *scan_pos = pos;
    Ok(None)
}

fn find_vcf_header_end_eof(buf: &[u8]) -> io::Result<Option<usize>> {
    let mut pos = 0usize;
    while pos < buf.len() {
        let end = memchr::memchr(b'\n', &buf[pos..])
            .map(|r| pos + r)
            .unwrap_or(buf.len());
        let line = &buf[pos..end];
        if line.starts_with(b"#CHROM") {
            return Ok(Some(buf.len()));
        }
        if !line.starts_with(b"##") {
            return Ok(None);
        }
        pos = (end + 1).min(buf.len());
    }
    Ok(None)
}

/// Unified high-throughput writer for `-O v|z|b|u` to file or stdout (`-`).
pub enum VariantWriter {
    Plain(BufWriter<Box<dyn Write>>),
    Bgzf(BgzfWriter<Box<dyn Write>>),
}

impl VariantWriter {
    pub fn open(
        path: Option<&Path>,
        fmt: OutputFormat,
        level: u32,
        threads: usize,
    ) -> io::Result<Self> {
        let sink: Box<dyn Write> = match path {
            None => Box::new(io::stdout()),
            Some(p) if p == Path::new("-") => Box::new(io::stdout()),
            Some(p) => Box::new(File::create(p)?),
        };
        match fmt {
            OutputFormat::Vcf | OutputFormat::BcfUncompressed => {
                Ok(Self::Plain(BufWriter::with_capacity(2 * 1024 * 1024, sink)))
            }
            OutputFormat::VcfGz | OutputFormat::Bcf => {
                Ok(Self::Bgzf(BgzfWriter::new(sink, level, threads)))
            }
        }
    }

    pub fn write_header(&mut self, header: &VcfHeader, fmt: OutputFormat) -> io::Result<()> {
        if fmt.is_bcf() {
            let mut buf = Vec::with_capacity(4096);
            encode_bcf_header(header, &mut buf);
            self.write_bytes(&buf)
        } else {
            let text = header.to_vcf_string();
            self.write_bytes(text.as_bytes())
        }
    }

    #[inline]
    pub fn write_bytes(&mut self, data: &[u8]) -> io::Result<()> {
        match self {
            VariantWriter::Plain(w) => w.write_all(data),
            VariantWriter::Bgzf(w) => w.write_all_bytes(data),
        }
    }

    pub fn finish(self) -> io::Result<()> {
        match self {
            VariantWriter::Plain(mut w) => w.flush(),
            VariantWriter::Bgzf(w) => {
                let mut inner = w.finish()?;
                inner.flush()
            }
        }
    }
}

/// Streaming single-record cursor yielding VCF lines (both owned and zero-copy slice access).
pub struct LineCursor {
    pub reader: VariantReader,
    slab: Vec<u8>,
    pos: usize,
    cur_end: usize,
    next_pos: usize,
    has_line: bool,
    eof: bool,
    threads: usize,
}

impl LineCursor {
    pub fn new(reader: VariantReader, threads: usize) -> Self {
        Self {
            reader,
            slab: Vec::with_capacity(4 * 1024 * 1024),
            pos: 0,
            cur_end: 0,
            next_pos: 0,
            has_line: false,
            eof: false,
            threads,
        }
    }

    /// Ensure the next non-empty, non-comment VCF line is positioned in `self.slab[pos..cur_end]`.
    pub fn ensure_line(&mut self) -> io::Result<bool> {
        if self.has_line {
            return Ok(true);
        }
        if self.eof {
            return Ok(false);
        }
        loop {
            if self.pos < self.slab.len() {
                let rem = &self.slab[self.pos..];
                let (mut end, next_p) = match memchr::memchr(b'\n', rem) {
                    Some(nl) => (self.pos + nl, self.pos + nl + 1),
                    None => (self.slab.len(), self.slab.len()),
                };
                if end > self.pos && self.slab[end - 1] == b'\r' {
                    end -= 1;
                }
                if end > self.pos && self.slab[self.pos] != b'#' {
                    self.cur_end = end;
                    self.next_pos = next_p;
                    self.has_line = true;
                    return Ok(true);
                }
                self.pos = next_p;
                continue;
            }
            self.pos = 0;
            if !self.reader.next_unified_vcf_slab(&mut self.slab, self.threads)? {
                self.eof = true;
                return Ok(false);
            }
        }
    }

    #[inline(always)]
    pub fn current_line(&self) -> &[u8] {
        debug_assert!(self.has_line);
        &self.slab[self.pos..self.cur_end]
    }

    #[inline(always)]
    pub fn advance(&mut self) {
        self.pos = self.next_pos;
        self.has_line = false;
    }

    pub fn next_line(&mut self) -> io::Result<Option<Vec<u8>>> {
        if self.ensure_line()? {
            let v = self.current_line().to_vec();
            self.advance();
            Ok(Some(v))
        } else {
            Ok(None)
        }
    }
}
