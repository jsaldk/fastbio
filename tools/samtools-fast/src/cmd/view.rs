use std::fs::File;
use std::io::{self, BufWriter, Read, Write};

use rayon::prelude::*;

use crate::bai::{find_bai_path, BaiIndex};
use crate::bam::{BamHeader, BamReader, BamRecRef};
use crate::bgzf::{compress_bgzf_block, BgzfWriter, BGZF_BLOCK_SIZE, BGZF_EOF_BLOCK};
use crate::io_util::{init_thread_pool, split_newline_chunks, AlignmentInput};
use crate::region::{parse_region, BedIntervals, Region};
use crate::sam::{format_bam_to_sam, parse_sam_line_to_bam};

#[derive(Clone, Copy)]
struct ViewFilter {
    req_flags: u16,
    excl_flags: u16,
    excl_all_flags: u16,
    min_mapq: u8,
}

impl ViewFilter {
    #[inline(always)]
    fn passes(&self, rec: BamRecRef<'_>) -> bool {
        let f = rec.flag();
        if (f & self.req_flags) != self.req_flags {
            return false;
        }
        if (f & self.excl_flags) != 0 {
            return false;
        }
        if self.excl_all_flags != 0 && (f & self.excl_all_flags) == self.excl_all_flags {
            return false;
        }
        if rec.mapq() < self.min_mapq {
            return false;
        }
        true
    }
}

fn parse_flag_int(s: &str) -> io::Result<u16> {
    let v = if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u16::from_str_radix(hex, 16)
    } else {
        s.parse::<u16>()
    };
    v.map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, format!("invalid flag value '{}'", s)))
}

pub fn run(args: &[String]) -> io::Result<()> {
    let mut out_bam = false;
    let mut comp_level: u32 = 6;
    let mut include_header = false;
    let mut header_only = false;
    let mut count_only = false;
    let mut req_flags: u16 = 0;
    let mut excl_flags: u16 = 0;
    let mut excl_all_flags: u16 = 0;
    let mut min_mapq: u8 = 0;
    let mut bed_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut threads: usize = 1;
    let mut positional: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" {
            positional.extend(args[i + 1..].iter().cloned());
            break;
        } else if a == "--threads" {
            i += 1;
            let v = args.get(i).ok_or_else(|| missing_arg("--threads"))?;
            threads = parse_usize(v)? + 1;
        } else if a == "--output-fmt" {
            i += 1;
            let v = args.get(i).ok_or_else(|| missing_arg("--output-fmt"))?;
            apply_out_fmt(v, &mut out_bam)?;
        } else if a == "--input-fmt-option" || a == "--output-fmt-option" || a == "--reference" {
            i += 1;
        } else if a == "--help" {
            print_usage();
            return Ok(());
        } else if a.starts_with('-') && a.len() > 1 {
            // Support clustered short flags (e.g. -bhS, -b1, -f4, -@4)
            let bytes = a.as_bytes();
            let mut j = 1;
            while j < bytes.len() {
                match bytes[j] {
                    b'b' => out_bam = true,
                    b'u' => {
                        out_bam = true;
                        comp_level = 0;
                    }
                    b'1' => {
                        out_bam = true;
                        comp_level = 1;
                    }
                    b'S' => {} // auto-detected
                    b'h' => include_header = true,
                    b'H' => header_only = true,
                    b'c' => count_only = true,
                    b'?' => {
                        print_usage();
                        return Ok(());
                    }
                    b'f' | b'F' | b'G' | b'q' | b'L' | b'o' | b'O' | b'@' | b't' | b'T' | b'U' => {
                        let opt = bytes[j];
                        let val = if j + 1 < bytes.len() {
                            &a[j + 1..]
                        } else {
                            i += 1;
                            args.get(i)
                                .map(|s| s.as_str())
                                .ok_or_else(|| missing_arg(&format!("-{}", opt as char)))?
                        };
                        match opt {
                            b'f' => req_flags |= parse_flag_int(val)?,
                            b'F' => excl_flags |= parse_flag_int(val)?,
                            b'G' => excl_all_flags |= parse_flag_int(val)?,
                            b'q' => {
                                min_mapq = val.parse().map_err(|_| {
                                    io::Error::new(io::ErrorKind::InvalidInput, format!("invalid MAPQ '{}'", val))
                                })?;
                            }
                            b'L' => bed_path = Some(val.to_string()),
                            b'o' => out_path = Some(val.to_string()),
                            b'O' => apply_out_fmt(val, &mut out_bam)?,
                            b'@' => threads = parse_usize(val)? + 1,
                            _ => {}
                        }
                        break;
                    }
                    other => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("view: invalid option -- '{}'", other as char),
                        ));
                    }
                }
                j += 1;
            }
        } else {
            positional.push(a.to_string());
        }
        i += 1;
    }

    if positional.is_empty() {
        print_usage();
        return Ok(());
    }

    let in_path = &positional[0];
    let region_specs = &positional[1..];
    let filter = ViewFilter {
        req_flags,
        excl_flags,
        excl_all_flags,
        min_mapq,
    };

    init_thread_pool(threads);

    // Open output sink
    let out_writer: Box<dyn Write> = match &out_path {
        Some(p) if p != "-" => Box::new(File::create(p)?),
        _ => Box::new(io::stdout()),
    };

    // Region query path (requires BAM + BAI)
    if !region_specs.is_empty() {
        let mut bam = BamReader::open(in_path, threads)?;
        let hdr = bam.header.clone();
        let bed = match &bed_path {
            Some(bp) => Some(BedIntervals::from_path(bp, &hdr)?),
            None => None,
        };
        if header_only {
            return write_header_only(&hdr, out_bam, comp_level, threads, out_writer);
        }
        let bai_path = find_bai_path(in_path).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                "random alignment retrieval only works for indexed BAM files",
            )
        })?;
        let bai = BaiIndex::read_from_path(&bai_path)?;
        let mut regions = Vec::with_capacity(region_specs.len());
        for spec in region_specs {
            regions.push(parse_region(spec, &hdr)?);
        }

        return run_region_queries(
            &mut bam,
            &hdr,
            &bai,
            &regions,
            filter,
            bed.as_ref(),
            out_bam,
            comp_level,
            include_header,
            count_only,
            threads,
            out_writer,
        );
    }

    // Fast streaming SAM -> BAM path (avoids mmap RSS inflation on large SAM files).
    if out_bam && !count_only && !header_only && region_specs.is_empty() && in_path != "-" {
        let mut f = File::open(in_path)?;
        let meta = f.metadata()?;
        if meta.is_file() && meta.len() > 0 {
            let mut magic = [0u8; 4];
            let got = f.read(&mut magic)?;
            let is_bam = (got >= 2 && magic[0] == 0x1f && magic[1] == 0x8b)
                || (got == 4 && &magic == b"BAM\x01");
            if !is_bam {
                let chained = io::Cursor::new(magic[..got].to_vec()).chain(f);
                return stream_sam_to_bam(
                    chained,
                    filter,
                    bed_path.as_deref(),
                    comp_level,
                    threads,
                    out_writer,
                );
            }
        }
    }

    // Full-stream path (BAM or SAM)
    let mut input = AlignmentInput::open(in_path, threads)?;
    let hdr = input.header().clone();
    let bed = match &bed_path {
        Some(bp) => Some(BedIntervals::from_path(bp, &hdr)?),
        None => None,
    };

    if header_only {
        return write_header_only(&hdr, out_bam, comp_level, threads, out_writer);
    }

    if count_only {
        let mut count: u64 = 0;
        match (&mut input, bed.as_ref()) {
            (AlignmentInput::Bam(bam), None) => {
                bam.for_each_record_pipelined(|rec| {
                    if filter.passes(rec) {
                        count += 1;
                    }
                    Ok(())
                })?;
            }
            (AlignmentInput::Bam(bam), Some(bed_iv)) => {
                bam.for_each_record_pipelined(|rec| {
                    if filter.passes(rec) && bed_iv.overlaps(rec.tid(), rec.pos(), rec.end_pos()) {
                        count += 1;
                    }
                    Ok(())
                })?;
            }
            _ => {
                let mut slab = Vec::with_capacity(4 * 1024 * 1024);
                let mut spans = Vec::with_capacity(32768);
                while input.next_record_batch(4 * 1024 * 1024, &mut slab, &mut spans)? {
                    for &(s, e) in &spans {
                        let rec = BamRecRef::from_validated(&slab[s..e]);
                        if filter.passes(rec)
                            && bed
                                .as_ref()
                                .is_none_or(|b| b.overlaps(rec.tid(), rec.pos(), rec.end_pos()))
                        {
                            count += 1;
                        }
                    }
                }
            }
        }
        let mut w = BufWriter::new(out_writer);
        writeln!(w, "{}", count)?;
        return w.flush();
    }

    if out_bam {
        let no_filter = filter.req_flags == 0
            && filter.excl_flags == 0
            && filter.excl_all_flags == 0
            && filter.min_mapq == 0
            && bed.is_none();

        // Fused parallel SAM -> BAM -> BGZF fast path (zero intermediate BAM slab!)
        if let AlignmentInput::Sam {
            ref backing,
            pos,
            ..
        } = input
        {
            let sam_body = &backing.as_bytes()[pos..];
            let mut w = BufWriter::with_capacity(2 * 1024 * 1024, out_writer);
            let mut hdr_bytes = Vec::new();
            hdr.encode_bam_header(&mut hdr_bytes);
            for chunk in hdr_bytes.chunks(BGZF_BLOCK_SIZE) {
                w.write_all(&compress_bgzf_block(chunk, comp_level)?)?;
            }
            if !sam_body.is_empty() {
                let n_slices = if threads > 1 {
                    (sam_body.len() / (2 * 1024 * 1024)).clamp(threads * 2, 256)
                } else {
                    1
                };
                let slices = split_newline_chunks(sam_body, n_slices);
                let hdr_ref = &hdr;
                let bed_ref = bed.as_ref();
                let process_slice = |sub: &[u8]| -> io::Result<Vec<u8>> {
                    let mut raw_block = Vec::with_capacity(BGZF_BLOCK_SIZE + 4096);
                    let mut comp_out = Vec::with_capacity(sub.len() / 2);
                    let mut rec_tmp = Vec::with_capacity(512);
                    let mut p = 0;
                    while p < sub.len() {
                        let nl = match memchr::memchr(b'\n', &sub[p..]) {
                            Some(off) => p + off,
                            None => sub.len(),
                        };
                        let line = &sub[p..nl];
                        p = (nl + 1).min(sub.len());
                        if line.is_empty() || line == b"\r" {
                            continue;
                        }
                        if no_filter {
                            parse_sam_line_to_bam(line, hdr_ref, &mut raw_block, true)?;
                        } else {
                            rec_tmp.clear();
                            parse_sam_line_to_bam(line, hdr_ref, &mut rec_tmp, false)?;
                            let rec = BamRecRef::from_validated(&rec_tmp);
                            if !filter.passes(rec) {
                                continue;
                            }
                            if let Some(b) = bed_ref {
                                if !b.overlaps(rec.tid(), rec.pos(), rec.end_pos()) {
                                    continue;
                                }
                            }
                            raw_block.extend_from_slice(&(rec_tmp.len() as u32).to_le_bytes());
                            raw_block.extend_from_slice(&rec_tmp);
                        }
                        if raw_block.len() >= BGZF_BLOCK_SIZE {
                            let mut off = 0;
                            while off + BGZF_BLOCK_SIZE <= raw_block.len() {
                                let blk = compress_bgzf_block(
                                    &raw_block[off..off + BGZF_BLOCK_SIZE],
                                    comp_level,
                                )?;
                                comp_out.extend_from_slice(&blk);
                                off += BGZF_BLOCK_SIZE;
                            }
                            let rem = raw_block.len() - off;
                            if rem > 0 {
                                raw_block.copy_within(off.., 0);
                            }
                            raw_block.truncate(rem);
                        }
                    }
                    if !raw_block.is_empty() {
                        let blk = compress_bgzf_block(&raw_block, comp_level)?;
                        comp_out.extend_from_slice(&blk);
                    }
                    Ok(comp_out)
                };

                if threads > 1 && slices.len() > 1 {
                    // Process in bounded windows so peak RSS stays tiny on huge SAM inputs.
                    let window_slices = (threads * 2).max(4);
                    for win in slices.chunks(window_slices) {
                        let parts: io::Result<Vec<Vec<u8>>> =
                            win.par_iter().map(|&s| process_slice(s)).collect();
                        for part in parts? {
                            w.write_all(&part)?;
                        }
                    }
                } else {
                    // Single-threaded streaming: write each compressed BGZF block directly (low RSS!)
                    let mut raw_block = Vec::with_capacity(BGZF_BLOCK_SIZE + 4096);
                    let mut rec_tmp = Vec::with_capacity(512);
                    let mut p = 0;
                    while p < sam_body.len() {
                        let nl = match memchr::memchr(b'\n', &sam_body[p..]) {
                            Some(off) => p + off,
                            None => sam_body.len(),
                        };
                        let line = &sam_body[p..nl];
                        p = (nl + 1).min(sam_body.len());
                        if line.is_empty() || line == b"\r" {
                            continue;
                        }
                        if no_filter {
                            parse_sam_line_to_bam(line, hdr_ref, &mut raw_block, true)?;
                        } else {
                            rec_tmp.clear();
                            parse_sam_line_to_bam(line, hdr_ref, &mut rec_tmp, false)?;
                            let rec = BamRecRef::from_validated(&rec_tmp);
                            if !filter.passes(rec) {
                                continue;
                            }
                            if let Some(b) = bed_ref {
                                if !b.overlaps(rec.tid(), rec.pos(), rec.end_pos()) {
                                    continue;
                                }
                            }
                            raw_block.extend_from_slice(&(rec_tmp.len() as u32).to_le_bytes());
                            raw_block.extend_from_slice(&rec_tmp);
                        }
                        if raw_block.len() >= BGZF_BLOCK_SIZE {
                            let mut off = 0;
                            while off + BGZF_BLOCK_SIZE <= raw_block.len() {
                                let blk = compress_bgzf_block(
                                    &raw_block[off..off + BGZF_BLOCK_SIZE],
                                    comp_level,
                                )?;
                                w.write_all(&blk)?;
                                off += BGZF_BLOCK_SIZE;
                            }
                            let rem = raw_block.len() - off;
                            if rem > 0 {
                                raw_block.copy_within(off.., 0);
                            }
                            raw_block.truncate(rem);
                        }
                    }
                    if !raw_block.is_empty() {
                        w.write_all(&compress_bgzf_block(&raw_block, comp_level)?)?;
                    }
                }
            }
            w.write_all(&BGZF_EOF_BLOCK)?;
            return w.flush();
        }

        let mut bw = BgzfWriter::new(out_writer, comp_level, threads);
        let mut hdr_bytes = Vec::new();
        hdr.encode_bam_header(&mut hdr_bytes);
        bw.write_all_bytes(&hdr_bytes)?;

        let mut spans = Vec::with_capacity(65536);
        let mut out_buf = Vec::with_capacity(8 * 1024 * 1024);
        if let AlignmentInput::Bam(ref mut bam) = input {
            while let Some((slab_ref, rec_spans)) = bam.next_zero_copy_batch(&mut spans)? {
                out_buf.clear();
                for &(s, e) in rec_spans {
                    let raw = &slab_ref[s..e];
                    if !no_filter {
                        let rec = BamRecRef::from_validated(raw);
                        if !filter.passes(rec) {
                            continue;
                        }
                        if let Some(ref b) = bed {
                            if !b.overlaps(rec.tid(), rec.pos(), rec.end_pos()) {
                                continue;
                            }
                        }
                    }
                    out_buf.extend_from_slice(&(raw.len() as u32).to_le_bytes());
                    out_buf.extend_from_slice(raw);
                }
                if !out_buf.is_empty() {
                    bw.write_all_bytes(&out_buf)?;
                }
            }
        }
        bw.finish()?;
        Ok(())
    } else {
        // SAM output — zero-copy BAM batch + parallel SIMD formatting + direct writes!
        let mut w = out_writer;
        if include_header {
            w.write_all(&hdr.text)?;
            if !hdr.text.is_empty() && !hdr.text.ends_with(b"\n") {
                w.write_all(b"\n")?;
            }
        }
        let mut spans = Vec::with_capacity(65536);
        let mut single_buf = Vec::with_capacity(2 * 1024 * 1024);
        let hdr_ref = &hdr;
        let bed_ref = bed.as_ref();

        match &mut input {
            AlignmentInput::Bam(bam) => {
                while let Some((slab_ref, rec_spans)) = bam.next_zero_copy_batch(&mut spans)? {
                    if threads > 1 && rec_spans.len() >= 1024 {
                        let chunk_sz = rec_spans.len().div_ceil(threads * 2);
                        let formatted: Vec<Vec<u8>> = rec_spans
                            .par_chunks(chunk_sz)
                            .map(|ch| {
                                let mut local = Vec::with_capacity(ch.len() * 384);
                                for &(s, e) in ch {
                                    let rec = BamRecRef::from_validated(&slab_ref[s..e]);
                                    if !filter.passes(rec) {
                                        continue;
                                    }
                                    if let Some(b) = bed_ref {
                                        if !b.overlaps(rec.tid(), rec.pos(), rec.end_pos()) {
                                            continue;
                                        }
                                    }
                                    format_bam_to_sam(rec, hdr_ref, &mut local);
                                }
                                local
                            })
                            .collect();
                        for part in formatted {
                            if !part.is_empty() {
                                w.write_all(&part)?;
                            }
                        }
                    } else {
                        single_buf.clear();
                        for &(s, e) in rec_spans {
                            let rec = BamRecRef::from_validated(&slab_ref[s..e]);
                            if !filter.passes(rec) {
                                continue;
                            }
                            if let Some(b) = bed_ref {
                                if !b.overlaps(rec.tid(), rec.pos(), rec.end_pos()) {
                                    continue;
                                }
                            }
                            format_bam_to_sam(rec, hdr_ref, &mut single_buf);
                            if single_buf.len() >= 2 * 1024 * 1024 {
                                w.write_all(&single_buf)?;
                                single_buf.clear();
                            }
                        }
                        if !single_buf.is_empty() {
                            w.write_all(&single_buf)?;
                        }
                    }
                }
            }
            AlignmentInput::Sam { .. } => {
                let mut slab = Vec::with_capacity(8 * 1024 * 1024);
                while input.next_record_batch(8 * 1024 * 1024, &mut slab, &mut spans)? {
                    single_buf.clear();
                    for &(s, e) in &spans {
                        let rec = BamRecRef::from_validated(&slab[s..e]);
                        if !filter.passes(rec) {
                            continue;
                        }
                        if let Some(b) = bed_ref {
                            if !b.overlaps(rec.tid(), rec.pos(), rec.end_pos()) {
                                continue;
                            }
                        }
                        format_bam_to_sam(rec, hdr_ref, &mut single_buf);
                        if single_buf.len() >= 2 * 1024 * 1024 {
                            w.write_all(&single_buf)?;
                            single_buf.clear();
                        }
                    }
                    if !single_buf.is_empty() {
                        w.write_all(&single_buf)?;
                    }
                }
            }
        }
        w.flush()
    }
}

enum RegionSink {
    Count(BufWriter<Box<dyn Write>>, u64),
    Sam(BufWriter<Box<dyn Write>>, Vec<u8>),
    Bam(BgzfWriter<Box<dyn Write>>),
}

impl RegionSink {
    fn emit(&mut self, rec: BamRecRef<'_>, hdr: &BamHeader) -> io::Result<()> {
        match self {
            RegionSink::Count(_, c) => {
                *c += 1;
                Ok(())
            }
            RegionSink::Sam(w, buf) => {
                format_bam_to_sam(rec, hdr, buf);
                if buf.len() >= 256 * 1024 {
                    w.write_all(buf)?;
                    buf.clear();
                }
                Ok(())
            }
            RegionSink::Bam(bw) => {
                bw.write_all_bytes(&(rec.raw.len() as u32).to_le_bytes())?;
                bw.write_all_bytes(rec.raw)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_region_queries(
    bam: &mut BamReader,
    hdr: &BamHeader,
    bai: &BaiIndex,
    regions: &[Region],
    filter: ViewFilter,
    bed: Option<&BedIntervals>,
    out_bam: bool,
    comp_level: u32,
    include_header: bool,
    count_only: bool,
    threads: usize,
    out_writer: Box<dyn Write>,
) -> io::Result<()> {
    let mut sink = if count_only {
        RegionSink::Count(BufWriter::new(out_writer), 0)
    } else if out_bam {
        let mut bw = BgzfWriter::new(out_writer, comp_level, threads);
        let mut hb = Vec::new();
        hdr.encode_bam_header(&mut hb);
        bw.write_all_bytes(&hb)?;
        RegionSink::Bam(bw)
    } else {
        let mut bw = BufWriter::with_capacity(1024 * 1024, out_writer);
        if include_header {
            bw.write_all(&hdr.text)?;
            if !hdr.text.is_empty() && !hdr.text.ends_with(b"\n") {
                bw.write_all(b"\n")?;
            }
        }
        RegionSink::Sam(bw, Vec::with_capacity(256 * 1024))
    };

    for reg in regions {
        match *reg {
            Region::Interval { tid, beg, end } => {
                let chunks = bai.query_chunks(tid, beg, end);
                for chunk in chunks {
                    bam.seek_voffset(chunk.beg)?;
                    while let Some((rec, beg_voff, _)) = bam.next_record_with_voff()? {
                        if beg_voff >= chunk.end {
                            break;
                        }
                        let rtid = rec.tid();
                        if rtid != tid as i32 {
                            if rtid > tid as i32 || rtid < 0 {
                                break;
                            }
                            continue;
                        }
                        let rpos = rec.pos();
                        if rpos >= end {
                            break;
                        }
                        let rend = rec.end_pos();
                        if rend <= beg {
                            continue;
                        }
                        if !filter.passes(rec) {
                            continue;
                        }
                        if let Some(b) = bed {
                            if !b.overlaps(rtid, rpos, rend) {
                                continue;
                            }
                        }
                        sink.emit(rec, hdr)?;
                    }
                }
            }
            Region::Unplaced => {
                let start = bai.unplaced_start_voff();
                if start > 0 {
                    bam.seek_voffset(start)?;
                }
                while let Some((rec, _, _)) = bam.next_record_with_voff()? {
                    if rec.tid() != -1 {
                        continue;
                    }
                    if !filter.passes(rec) {
                        continue;
                    }
                    if bed.is_some() {
                        continue;
                    }
                    sink.emit(rec, hdr)?;
                }
            }
        }
    }

    match sink {
        RegionSink::Count(mut w, c) => {
            writeln!(w, "{}", c)?;
            w.flush()
        }
        RegionSink::Sam(mut w, buf) => {
            if !buf.is_empty() {
                w.write_all(&buf)?;
            }
            w.flush()
        }
        RegionSink::Bam(bw) => {
            bw.finish()?;
            Ok(())
        }
    }
}
fn stream_sam_to_bam<R: Read>(
    mut reader: R,
    filter: ViewFilter,
    bed_path: Option<&str>,
    comp_level: u32,
    threads: usize,
    out_writer: Box<dyn Write>,
) -> io::Result<()> {
    let mut header_bytes = Vec::with_capacity(64 * 1024);
    let mut chunk_buf = vec![0u8; 16 * 1024 * 1024];
    let mut valid = 0usize;
    let mut eof = false;
    let mut scan = 0usize;

    // Read until we have the complete SAM header (first non-'@' line or EOF).
    let hdr = loop {
        if !eof {
            if valid == chunk_buf.len() {
                chunk_buf.resize(chunk_buf.len() * 2, 0);
            }
            let n = reader.read(&mut chunk_buf[valid..])?;
            if n == 0 {
                eof = true;
            } else {
                valid += n;
            }
        }
        header_bytes.extend_from_slice(&chunk_buf[..valid]);
        let mut done = false;
        while scan < header_bytes.len() {
            if header_bytes[scan] != b'@' {
                done = true;
                break;
            }
            match memchr::memchr(b'\n', &header_bytes[scan..]) {
                Some(off) => scan += off + 1,
                None => break,
            }
        }
        if done || eof {
            let (hdr, pos) = crate::sam::parse_sam_header(&header_bytes)?;
            let remain = header_bytes.len() - pos;
            if remain > chunk_buf.len() {
                chunk_buf.resize(remain, 0);
            }
            chunk_buf[..remain].copy_from_slice(&header_bytes[pos..]);
            valid = remain;
            break hdr;
        }
        valid = 0;
    };

    let bed = match bed_path {
        Some(bp) => Some(BedIntervals::from_path(bp, &hdr)?),
        None => None,
    };
    let no_filter = filter.req_flags == 0
        && filter.excl_flags == 0
        && filter.excl_all_flags == 0
        && filter.min_mapq == 0
        && bed.is_none();

    let mut w = BufWriter::with_capacity(2 * 1024 * 1024, out_writer);
    let mut hdr_bytes = Vec::new();
    hdr.encode_bam_header(&mut hdr_bytes);
    for chunk in hdr_bytes.chunks(BGZF_BLOCK_SIZE) {
        w.write_all(&compress_bgzf_block(chunk, comp_level)?)?;
    }

    let hdr_ref = &hdr;
    let bed_ref = bed.as_ref();
    let process_slice = |sub: &[u8]| -> io::Result<Vec<u8>> {
        let mut raw_block = Vec::with_capacity(BGZF_BLOCK_SIZE + 4096);
        let mut comp_out = Vec::with_capacity(sub.len() / 2);
        let mut rec_tmp = Vec::with_capacity(512);
        let mut p = 0;
        while p < sub.len() {
            let nl = match memchr::memchr(b'\n', &sub[p..]) {
                Some(off) => p + off,
                None => sub.len(),
            };
            let line = &sub[p..nl];
            p = (nl + 1).min(sub.len());
            if line.is_empty() || line == b"\r" {
                continue;
            }
            if no_filter {
                parse_sam_line_to_bam(line, hdr_ref, &mut raw_block, true)?;
            } else {
                rec_tmp.clear();
                parse_sam_line_to_bam(line, hdr_ref, &mut rec_tmp, false)?;
                let rec = BamRecRef::from_validated(&rec_tmp);
                if !filter.passes(rec) {
                    continue;
                }
                if let Some(b) = bed_ref {
                    if !b.overlaps(rec.tid(), rec.pos(), rec.end_pos()) {
                        continue;
                    }
                }
                raw_block.extend_from_slice(&(rec_tmp.len() as u32).to_le_bytes());
                raw_block.extend_from_slice(&rec_tmp);
            }
            if raw_block.len() >= BGZF_BLOCK_SIZE {
                let mut off = 0;
                while off + BGZF_BLOCK_SIZE <= raw_block.len() {
                    let blk = compress_bgzf_block(
                        &raw_block[off..off + BGZF_BLOCK_SIZE],
                        comp_level,
                    )?;
                    comp_out.extend_from_slice(&blk);
                    off += BGZF_BLOCK_SIZE;
                }
                let rem = raw_block.len() - off;
                if rem > 0 {
                    raw_block.copy_within(off.., 0);
                }
                raw_block.truncate(rem);
            }
        }
        if !raw_block.is_empty() {
            let blk = compress_bgzf_block(&raw_block, comp_level)?;
            comp_out.extend_from_slice(&blk);
        }
        Ok(comp_out)
    };

    loop {
        if !eof {
            while valid < chunk_buf.len() {
                let n = reader.read(&mut chunk_buf[valid..])?;
                if n == 0 {
                    eof = true;
                    break;
                }
                valid += n;
            }
        }
        if valid == 0 {
            break;
        }
        let process_end = if eof {
            valid
        } else if let Some(last_nl) = memchr::memrchr(b'\n', &chunk_buf[..valid]) {
            last_nl + 1
        } else {
            // Single SAM line longer than current buffer; grow and keep reading.
            chunk_buf.resize(chunk_buf.len() * 2, 0);
            continue;
        };
        let window = &chunk_buf[..process_end];
        if !window.is_empty() {
            if threads > 1 && window.len() >= 256 * 1024 {
                let n_slices = (window.len() / (1024 * 1024)).clamp(threads, 64);
                let slices = split_newline_chunks(window, n_slices);
                let parts: io::Result<Vec<Vec<u8>>> =
                    slices.par_iter().map(|&s| process_slice(s)).collect();
                for part in parts? {
                    w.write_all(&part)?;
                }
            } else {
                w.write_all(&process_slice(window)?)?;
            }
        }
        let rem = valid - process_end;
        if rem > 0 {
            chunk_buf.copy_within(process_end..valid, 0);
        }
        valid = rem;
    }

    w.write_all(&BGZF_EOF_BLOCK)?;
    w.flush()
}

fn write_header_only(
    hdr: &BamHeader,
    out_bam: bool,
    comp_level: u32,
    threads: usize,
    out_writer: Box<dyn Write>,
) -> io::Result<()> {
    if out_bam {
        let mut bw = BgzfWriter::new(out_writer, comp_level, threads);
        let mut hb = Vec::new();
        hdr.encode_bam_header(&mut hb);
        bw.write_all_bytes(&hb)?;
        bw.finish()?;
        Ok(())
    } else {
        let mut w = BufWriter::new(out_writer);
        w.write_all(&hdr.text)?;
        if !hdr.text.is_empty() && !hdr.text.ends_with(b"\n") {
            w.write_all(b"\n")?;
        }
        w.flush()
    }
}

fn apply_out_fmt(fmt: &str, out_bam: &mut bool) -> io::Result<()> {
    let base = fmt.split(',').next().unwrap_or(fmt).to_ascii_uppercase();
    match base.as_str() {
        "BAM" => *out_bam = true,
        "SAM" => *out_bam = false,
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("unsupported output format '{}'", fmt),
            ));
        }
    }
    Ok(())
}

fn missing_arg(flag: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!("view: option '{}' requires an argument", flag),
    )
}

fn parse_usize(s: &str) -> io::Result<usize> {
    s.parse().map_err(|_| {
        io::Error::new(io::ErrorKind::InvalidInput, format!("invalid integer '{}'", s))
    })
}

fn print_usage() {
    eprintln!("Usage: samtools view [options] <in.bam>|<in.sam> [region ...]");
    eprintln!("Options:");
    eprintln!("  -b       output BAM");
    eprintln!("  -S       ignored (input format is auto-detected)");
    eprintln!("  -h       include header in SAM output");
    eprintln!("  -H       print SAM header only (no alignments)");
    eprintln!("  -c       print only the count of matching records");
    eprintln!("  -u       uncompressed BAM output (implies -b)");
    eprintln!("  -1       fast BAM compression (implies -b)");
    eprintln!("  -f INT   only include reads with all of the FLAGs in INT present [0]");
    eprintln!("  -F INT   only include reads with none of the FLAGS in INT present [0]");
    eprintln!("  -G INT   only EXCLUDE reads with all of the FLAGs in INT present [0]");
    eprintln!("  -q INT   only include reads with mapping quality >= INT [0]");
    eprintln!("  -L FILE  only include reads overlapping this BED FILE");
    eprintln!("  -o FILE  output file name [stdout]");
    eprintln!("  -O FMT   output format (SAM, BAM)");
    eprintln!("  -@ INT   number of additional threads to use [0]");
}
