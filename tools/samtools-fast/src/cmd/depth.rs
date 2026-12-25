use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};

use crate::bai::{find_bai_path, BaiIndex};
use crate::bam::{
    BamHeader, BamReader, BamRecRef, BAM_FDUP, BAM_FQCFAIL, BAM_FSECONDARY, BAM_FUNMAP,
};
use crate::io_util::init_thread_pool;
use crate::region::{parse_region, BedIntervals, Region};

const DEPTH_DEFAULT_EXCL: u16 = BAM_FUNMAP | BAM_FSECONDARY | BAM_FQCFAIL | BAM_FDUP;

/// Rolling ring-buffer coverage tracker for one BAM on the current chromosome.
struct DepthRing {
    /// When `min_baseq == 0`, uses O(n_cigar) difference array;
    /// when `min_baseq > 0`, uses per-base counts in `ring_cov`.
    use_diff: bool,
    ring_diff: Vec<i32>,
    ring_cov: Vec<u32>,
    mask: usize,
    cur_pos: i32,
    cur_cov: i32,
    max_span_end: i32,
    min_baseq: u8,
    max_depth: u32,
}

impl DepthRing {
    fn new(min_baseq: u8, max_depth: u32) -> Self {
        let cap = 65536usize; // power of 2
        Self {
            use_diff: min_baseq == 0,
            ring_diff: if min_baseq == 0 { vec![0i32; cap] } else { Vec::new() },
            ring_cov: if min_baseq > 0 { vec![0u32; cap] } else { Vec::new() },
            mask: cap - 1,
            cur_pos: 0,
            cur_cov: 0,
            max_span_end: 0,
            min_baseq,
            max_depth,
        }
    }

    fn reset(&mut self, start_pos: i32) {
        if self.use_diff {
            self.ring_diff.fill(0);
        } else {
            self.ring_cov.fill(0);
        }
        self.cur_pos = start_pos;
        self.cur_cov = 0;
        self.max_span_end = start_pos;
    }

    fn ensure_span(&mut self, needed_span: usize) {
        let cur_cap = self.mask + 1;
        if needed_span + 4 <= cur_cap {
            return;
        }
        let mut new_cap = cur_cap;
        while new_cap < needed_span + 4 {
            new_cap <<= 1;
        }
        let new_mask = new_cap - 1;
        if self.use_diff {
            let mut new_buf = vec![0i32; new_cap];
            // Copy active positions [cur_pos .. max_span_end + 1]
            let end_p = self.max_span_end.max(self.cur_pos) + 1;
            for p in self.cur_pos..=end_p {
                let v = self.ring_diff[(p as usize) & self.mask];
                if v != 0 {
                    new_buf[(p as usize) & new_mask] = v;
                }
            }
            self.ring_diff = new_buf;
        } else {
            let mut new_buf = vec![0u32; new_cap];
            let end_p = self.max_span_end.max(self.cur_pos);
            for p in self.cur_pos..end_p {
                let v = self.ring_cov[(p as usize) & self.mask];
                if v != 0 {
                    new_buf[(p as usize) & new_mask] = v;
                }
            }
            self.ring_cov = new_buf;
        }
        self.mask = new_mask;
    }

    #[inline]
    fn add_read(&mut self, rec: BamRecRef<'_>) {
        let rpos = rec.pos();
        let n_cigar = rec.n_cigar_op();
        if rpos < 0 || n_cigar == 0 {
            return;
        }
        let cigar_base = rec.cigar_offset();

        if self.use_diff {
            if n_cigar == 1 {
                let op_len = u32::from_le_bytes([
                    rec.raw[cigar_base],
                    rec.raw[cigar_base + 1],
                    rec.raw[cigar_base + 2],
                    rec.raw[cigar_base + 3],
                ]);
                let len = (op_len >> 4) as i32;
                let op = op_len & 0x0F;
                if (op == 0 || op == 7 || op == 8) && len > 0 {
                    let rend = rpos + len;
                    let needed = (rend - self.cur_pos.min(rpos)).max(0) as usize;
                    if needed + 4 > self.mask + 1 {
                        self.ensure_span(needed);
                    }
                    if rend > self.max_span_end {
                        self.max_span_end = rend;
                    }
                    if rend > self.cur_pos {
                        let mask = self.mask;
                        let adj_beg = rpos.max(self.cur_pos);
                        self.ring_diff[(adj_beg as usize) & mask] += 1;
                        self.ring_diff[(rend as usize) & mask] -= 1;
                    }
                }
                return;
            }
            let rend = rec.end_pos();
            if rend <= rpos {
                return;
            }
            let needed = (rend - self.cur_pos.min(rpos)).max(0) as usize;
            if needed + 4 > self.mask + 1 {
                self.ensure_span(needed);
            }
            if rend > self.max_span_end {
                self.max_span_end = rend;
            }
            let mask = self.mask;
            let mut ref_p = rpos;
            for i in 0..n_cigar {
                let off = cigar_base + i * 4;
                let op_len = u32::from_le_bytes([
                    rec.raw[off],
                    rec.raw[off + 1],
                    rec.raw[off + 2],
                    rec.raw[off + 3],
                ]);
                let len = (op_len >> 4) as i32;
                let op = op_len & 0x0F;
                match op {
                    0 | 7 | 8 => {
                        // M, =, X
                        let seg_beg = ref_p;
                        let seg_end = ref_p + len;
                        if seg_end > self.cur_pos {
                            let adj_beg = seg_beg.max(self.cur_pos);
                            self.ring_diff[(adj_beg as usize) & mask] += 1;
                            self.ring_diff[(seg_end as usize) & mask] -= 1;
                        }
                        ref_p = seg_end;
                    }
                    2 | 3 => {
                        // D, N: consume reference, contribute 0 to depth
                        ref_p += len;
                    }
                    _ => {}
                }
            }
        } else {
            let rend = rec.end_pos();
            if rend <= rpos {
                return;
            }
            let needed = (rend - self.cur_pos.min(rpos)).max(0) as usize;
            if needed + 4 > self.mask + 1 {
                self.ensure_span(needed);
            }
            if rend > self.max_span_end {
                self.max_span_end = rend;
            }
            let mask = self.mask;
            let qual = rec.qual();
            let has_qual = !qual.is_empty() && qual[0] != 0xFF;
            let min_q = self.min_baseq;
            let mut ref_p = rpos;
            let mut q_p = 0usize;
            for i in 0..n_cigar {
                let off = cigar_base + i * 4;
                let op_len = u32::from_le_bytes([
                    rec.raw[off],
                    rec.raw[off + 1],
                    rec.raw[off + 2],
                    rec.raw[off + 3],
                ]);
                let len = (op_len >> 4) as usize;
                let op = op_len & 0x0F;
                match op {
                    0 | 7 | 8 => {
                        // M, =, X
                        if has_qual {
                            let q_slice = &qual[q_p..(q_p + len).min(qual.len())];
                            for (k, &q) in q_slice.iter().enumerate() {
                                let p = ref_p + k as i32;
                                if p >= self.cur_pos && q >= min_q {
                                    self.ring_cov[(p as usize) & mask] += 1;
                                }
                            }
                        } else {
                            for k in 0..len {
                                let p = ref_p + k as i32;
                                if p >= self.cur_pos {
                                    self.ring_cov[(p as usize) & mask] += 1;
                                }
                            }
                        }
                        ref_p += len as i32;
                        q_p += len;
                    }
                    1 | 4 => {
                        // I, S: consume query only
                        q_p += len;
                    }
                    2 | 3 => {
                        // D, N: consume ref only
                        ref_p += len as i32;
                    }
                    _ => {}
                }
            }
        }
    }

    /// Consume and return the depth at `self.cur_pos`, advancing `self.cur_pos` by 1.
    #[inline(always)]
    fn pop_cur(&mut self) -> u32 {
        let idx = (self.cur_pos as usize) & self.mask;
        let raw_depth = if self.use_diff {
            self.cur_cov += self.ring_diff[idx];
            self.ring_diff[idx] = 0;
            self.cur_cov.max(0) as u32
        } else {
            let v = self.ring_cov[idx];
            self.ring_cov[idx] = 0;
            v
        };
        self.cur_pos += 1;
        if self.max_depth > 0 && raw_depth > self.max_depth {
            self.max_depth
        } else {
            raw_depth
        }
    }

    /// Fast-forward skipping output up to `target_pos` (maintaining diff invariants).
    #[inline]
    fn skip_to(&mut self, target_pos: i32) {
        if target_pos <= self.cur_pos {
            return;
        }
        if self.cur_pos >= self.max_span_end && self.cur_cov == 0 {
            self.cur_pos = target_pos;
            return;
        }
        let drain_end = target_pos.min(self.max_span_end + 1);
        while self.cur_pos < drain_end {
            let _ = self.pop_cur();
        }
        if self.cur_pos < target_pos {
            self.cur_pos = target_pos;
        }
    }
}

struct BamDepthCursor {
    reader: BamReader,
    peek_rec: Option<Vec<u8>>,
    min_mapq: u8,
    min_len: usize,
    chunk_end_voff: u64,
    use_chunk_limit: bool,
    chunks: Vec<crate::bai::Chunk>,
    chunk_idx: usize,
    reg_tid: i32,
    reg_beg: i32,
    reg_end: i32,
    ring: DepthRing,
}

impl BamDepthCursor {
    fn open(path: &str, threads: usize, min_baseq: u8, min_mapq: u8, min_len: usize, max_depth: u32) -> io::Result<Self> {
        let reader = BamReader::open(path, threads)?;
        Ok(Self {
            reader,
            peek_rec: None,
            min_mapq,
            min_len,
            chunk_end_voff: u64::MAX,
            use_chunk_limit: false,
            chunks: Vec::new(),
            chunk_idx: 0,
            reg_tid: -1,
            reg_beg: 0,
            reg_end: i32::MAX,
            ring: DepthRing::new(min_baseq, max_depth),
        })
    }

    fn setup_region(&mut self, path: &str, tid: usize, beg: i32, end: i32) -> io::Result<()> {
        self.reg_tid = tid as i32;
        self.reg_beg = beg;
        self.reg_end = end;
        self.peek_rec = None;
        if let Some(bai_path) = find_bai_path(path) {
            let bai = BaiIndex::read_from_path(&bai_path)?;
            self.chunks = bai.query_chunks(tid, beg, end);
            self.chunk_idx = 0;
            self.use_chunk_limit = true;
            if !self.chunks.is_empty() {
                self.reader.seek_voffset(self.chunks[0].beg)?;
                self.chunk_end_voff = self.chunks[0].end;
            } else {
                self.chunk_end_voff = 0;
            }
        }
        Ok(())
    }

    fn advance_peek(&mut self) -> io::Result<()> {
        self.peek_rec = None;
        let min_mapq = self.min_mapq;
        let min_len = self.min_len;
        let use_chunk_limit = self.use_chunk_limit;
        let reg_tid = self.reg_tid;
        let reg_beg = self.reg_beg;
        let reg_end = self.reg_end;
        loop {
            if use_chunk_limit && self.chunk_idx >= self.chunks.len() {
                return Ok(());
            }
            match self.reader.next_record_with_voff()? {
                Some((rec, beg_voff, _)) => {
                    if use_chunk_limit && beg_voff >= self.chunk_end_voff {
                        self.chunk_idx += 1;
                        if self.chunk_idx >= self.chunks.len() {
                            return Ok(());
                        }
                        self.reader.seek_voffset(self.chunks[self.chunk_idx].beg)?;
                        self.chunk_end_voff = self.chunks[self.chunk_idx].end;
                        continue;
                    }
                    if (rec.flag() & DEPTH_DEFAULT_EXCL) != 0
                        || rec.mapq() < min_mapq
                        || (min_len > 0 && rec.l_seq() < min_len)
                        || rec.tid() < 0
                        || rec.pos() < 0
                    {
                        continue;
                    }
                    if reg_tid >= 0 {
                        let rtid = rec.tid();
                        if rtid < reg_tid {
                            continue;
                        }
                        if rtid > reg_tid || rec.pos() >= reg_end {
                            if use_chunk_limit {
                                self.chunk_idx = self.chunks.len();
                            }
                            return Ok(());
                        }
                        if rec.end_pos() <= reg_beg {
                            continue;
                        }
                    }
                    self.peek_rec = Some(rec.raw.to_vec());
                    return Ok(());
                }
                None => {
                    if use_chunk_limit {
                        self.chunk_idx += 1;
                        if self.chunk_idx < self.chunks.len() {
                            self.reader.seek_voffset(self.chunks[self.chunk_idx].beg)?;
                            self.chunk_end_voff = self.chunks[self.chunk_idx].end;
                            continue;
                        }
                    }
                    return Ok(());
                }
            }
        }
    }

    #[inline]
    fn peek_tid_pos(&self) -> Option<(i32, i32)> {
        self.peek_rec.as_ref().map(|raw| {
            let rec = BamRecRef::from_validated(raw);
            (rec.tid(), rec.pos())
        })
    }

    fn consume_reads_at(&mut self, tid: i32, pos: i32) -> io::Result<()> {
        while let Some((rtid, rpos)) = self.peek_tid_pos() {
            if rtid != tid || rpos > pos {
                break;
            }
            let raw = self.peek_rec.take().unwrap();
            let rec = BamRecRef::from_validated(&raw);
            self.ring.add_read(rec);
            self.advance_peek()?;
        }
        Ok(())
    }
}

pub fn run(args: &[String]) -> io::Result<()> {
    let mut all_mode: u8 = 0; // 0 = default, 1 = -a, 2+ = -aa
    let mut max_depth: u32 = 8000;
    let mut min_baseq: u8 = 0;
    let mut min_mapq: u8 = 0;
    let mut min_len: usize = 0;
    let mut region_spec: Option<String> = None;
    let mut bed_path: Option<String> = None;
    let mut list_path: Option<String> = None;
    let mut threads: usize = 1;
    let mut bam_paths: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-a" {
            all_mode = all_mode.saturating_add(1);
        } else if a == "-aa" {
            all_mode = all_mode.saturating_add(2);
        } else if a == "-d" || a == "-m" {
            i += 1;
            let v = args.get(i).ok_or_else(|| missing_arg(a))?;
            max_depth = v.parse().map_err(|_| invalid_int(a, v))?;
        } else if a == "-q" {
            i += 1;
            let v = args.get(i).ok_or_else(|| missing_arg("-q"))?;
            min_baseq = v.parse().map_err(|_| invalid_int("-q", v))?;
        } else if a == "-Q" {
            i += 1;
            let v = args.get(i).ok_or_else(|| missing_arg("-Q"))?;
            min_mapq = v.parse().map_err(|_| invalid_int("-Q", v))?;
        } else if a == "-l" {
            i += 1;
            let v = args.get(i).ok_or_else(|| missing_arg("-l"))?;
            min_len = v.parse().map_err(|_| invalid_int("-l", v))?;
        } else if a == "-r" {
            i += 1;
            region_spec = Some(args.get(i).ok_or_else(|| missing_arg("-r"))?.clone());
        } else if a == "-b" {
            i += 1;
            bed_path = Some(args.get(i).ok_or_else(|| missing_arg("-b"))?.clone());
        } else if a == "-f" {
            i += 1;
            list_path = Some(args.get(i).ok_or_else(|| missing_arg("-f"))?.clone());
        } else if a == "-@" || a == "--threads" {
            i += 1;
            let v = args.get(i).ok_or_else(|| missing_arg("-@"))?;
            threads = v.parse::<usize>().map_err(|_| invalid_int("-@", v))? + 1;
        } else if let Some(rest) = a.strip_prefix("-@") {
            threads = rest.parse::<usize>().map_err(|_| invalid_int("-@", rest))? + 1;
        } else if a == "--input-fmt-option" || a == "--reference" {
            i += 1;
        } else if a == "-h" || a == "--help" {
            eprintln!("Usage: samtools depth [options] in1.bam [in2.bam [...]]");
            return Ok(());
        } else if a.starts_with('-') && a != "-" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("depth: invalid option '{}'", a),
            ));
        } else {
            bam_paths.push(a.to_string());
        }
        i += 1;
    }

    if let Some(lp) = list_path {
        let f = File::open(lp)?;
        for line in BufReader::new(f).lines() {
            let l = line?;
            let t = l.trim();
            if !t.is_empty() {
                bam_paths.push(t.to_string());
            }
        }
    }

    if bam_paths.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Usage: samtools depth [options] in1.bam [in2.bam [...]]",
        ));
    }

    init_thread_pool(threads);
    let per_reader_threads = if bam_paths.len() == 1 { threads } else { (threads / bam_paths.len()).max(1) };

    let mut cursors: Vec<BamDepthCursor> = Vec::with_capacity(bam_paths.len());
    for p in &bam_paths {
        cursors.push(BamDepthCursor::open(
            p,
            per_reader_threads,
            min_baseq,
            min_mapq,
            min_len,
            max_depth,
        )?);
    }

    let hdr: BamHeader = cursors[0].reader.header.clone();
    let bed = match &bed_path {
        Some(bp) => Some(BedIntervals::from_path(bp, &hdr)?),
        None => None,
    };

    let region_filter = match &region_spec {
        Some(rs) => Some(parse_region(rs, &hdr)?),
        None => None,
    };

    if let Some(Region::Interval { tid, beg, end }) = region_filter {
        for (c, p) in cursors.iter_mut().zip(bam_paths.iter()) {
            c.setup_region(p, tid, beg, end)?;
        }
    }

    for c in &mut cursors {
        c.advance_peek()?;
    }

    // Fast path for single BAM without BED/region (direct 1 MB stdout chunk writes, pipelined BGZF)
    if cursors.len() == 1 && bed.is_none() && region_filter.is_none() {
        let mut stdout = io::stdout();
        let mut line_buf = Vec::with_capacity(2 * 1024 * 1024);
        run_single_bam_fast(&mut cursors[0], &hdr, all_mode, &mut stdout, &mut line_buf)?;
        return stdout.flush();
    }

    let mut out = BufWriter::with_capacity(2 * 1024 * 1024, io::stdout().lock());
    let mut line_buf = Vec::with_capacity(1024 * 1024);
    let mut ibuf = itoa::Buffer::new();

    // General multi-BAM + region + BED sweep
    let n_ref = hdr.refs.len();
    for tid in 0..n_ref {
        let ref_len = hdr.refs[tid].1 as i32;
        let (win_beg, win_end) = match region_filter {
            Some(Region::Interval { tid: rtid, beg, end }) => {
                if tid != rtid {
                    continue;
                }
                (beg, end.min(ref_len))
            }
            Some(Region::Unplaced) => continue,
            None => (0, ref_len),
        };

        // Determine if any cursor has reads on this tid
        let has_reads_on_tid = cursors
            .iter()
            .any(|c| c.peek_tid_pos().is_some_and(|(t, _)| t == tid as i32));

        // Skip unused chromosome unless -aa or explicit -a with -r/-b
        let emit_unused = all_mode >= 2
            || (all_mode >= 1 && (region_filter.is_some() || bed.as_ref().is_some_and(|b| !b.by_tid[tid].is_empty())));
        if !has_reads_on_tid && !emit_unused {
            continue;
        }

        let rname = hdr.refs[tid].0.as_bytes();
        for c in &mut cursors {
            c.ring.reset(win_beg);
            // Ingest any reads starting before win_beg that overlap win_beg
            c.consume_reads_at(tid as i32, win_beg)?;
        }

        let intervals: Vec<(i32, i32)> = if let Some(ref b) = bed {
            b.by_tid[tid]
                .iter()
                .filter_map(|&(ib, ie)| {
                    let s = ib.max(win_beg);
                    let e = ie.min(win_end);
                    if s < e { Some((s, e)) } else { None }
                })
                .collect()
        } else {
            vec![(win_beg, win_end)]
        };

        for (seg_beg, seg_end) in intervals {
            let mut pos = seg_beg;
            while pos < seg_end {
                // Skip empty gaps when all_mode == 0
                if all_mode == 0 {
                    let any_active = cursors.iter().any(|c| pos < c.ring.max_span_end);
                    if !any_active {
                        let next_pos = cursors
                            .iter()
                            .filter_map(|c| c.peek_tid_pos())
                            .filter(|&(t, _)| t == tid as i32)
                            .map(|(_, p)| p)
                            .min();
                        match next_pos {
                            Some(np) if np < seg_end => {
                                if np > pos {
                                    pos = np;
                                    for c in &mut cursors {
                                        c.ring.skip_to(pos);
                                    }
                                }
                            }
                            _ => break,
                        }
                    }
                }

                for c in &mut cursors {
                    c.ring.skip_to(pos);
                    c.consume_reads_at(tid as i32, pos)?;
                }

                let covered = cursors.iter().any(|c| pos < c.ring.max_span_end);
                if covered || all_mode >= 1 {
                    line_buf.extend_from_slice(rname);
                    line_buf.push(b'\t');
                    line_buf.extend_from_slice(ibuf.format(pos + 1).as_bytes());
                    for c in &mut cursors {
                        let d = c.ring.pop_cur();
                        line_buf.push(b'\t');
                        line_buf.extend_from_slice(ibuf.format(d).as_bytes());
                    }
                    line_buf.push(b'\n');
                    if line_buf.len() >= 1024 * 1024 {
                        out.write_all(&line_buf)?;
                        line_buf.clear();
                    }
                } else {
                    for c in &mut cursors {
                        let _ = c.ring.pop_cur();
                    }
                }
                pos += 1;
            }
        }

        // Drain any remaining unread records on `tid` before moving to `tid + 1`
        for c in &mut cursors {
            while let Some((rtid, _)) = c.peek_tid_pos() {
                if rtid != tid as i32 {
                    break;
                }
                c.advance_peek()?;
            }
        }
    }

    if !line_buf.is_empty() {
        out.write_all(&line_buf)?;
    }
    out.flush()
}

/// Ultra-fast single-BAM streaming depth path (zero per-read heap allocations!).
fn run_single_bam_fast(
    cursor: &mut BamDepthCursor,
    hdr: &BamHeader,
    all_mode: u8,
    out: &mut io::Stdout,
    line_buf: &mut Vec<u8>,
) -> io::Result<()> {
    let mut ibuf = itoa::Buffer::new();
    let n_ref = hdr.refs.len();
    let min_mapq = cursor.min_mapq;
    let min_len = cursor.min_len;

    let mut cur_tid: i32 = -1;
    let mut cur_ref_len: i32 = 0;

    fn emit_positions(
        ring: &mut DepthRing,
        rname: &[u8],
        until_pos: i32,
        emit_zeros: bool,
        line_buf: &mut Vec<u8>,
        ibuf: &mut itoa::Buffer,
        out: &mut io::Stdout,
    ) -> io::Result<()> {
        if ring.cur_pos >= until_pos {
            return Ok(());
        }
        if !emit_zeros && ring.cur_pos >= ring.max_span_end {
            ring.skip_to(until_pos);
            return Ok(());
        }
        // Incremental ASCII position counter: avoids division/itoa on 90% of positions!
        let mut pos_ascii = [0u8; 12];
        let mut pos_start = 12usize;
        let mut init_p = (ring.cur_pos + 1) as u32;
        if init_p == 0 {
            pos_start = 11;
            pos_ascii[11] = b'0';
        } else {
            while init_p > 0 {
                pos_start -= 1;
                pos_ascii[pos_start] = b'0' + (init_p % 10) as u8;
                init_p /= 10;
            }
        }

        let stop = if emit_zeros {
            until_pos
        } else {
            until_pos.min(ring.max_span_end)
        };
        let rlen = rname.len();
        let max_line = rlen + 32;
        let flush_thresh = 1024 * 1024;
        if line_buf.capacity() < flush_thresh + max_line {
            line_buf.reserve(flush_thresh + max_line - line_buf.len());
        }

        let rname_ptr = rname.as_ptr();
        while ring.cur_pos < stop {
            let mut cur_len = line_buf.len();
            if cur_len >= flush_thresh {
                out.write_all(line_buf)?;
                line_buf.clear();
                cur_len = 0;
            }
            let avail_lines = (line_buf.capacity() - cur_len) / max_line;
            let batch_end = stop.min(ring.cur_pos.saturating_add(avail_lines.max(1) as i32));
            let base_ptr = line_buf.as_mut_ptr();
            while ring.cur_pos < batch_end {
                let d = ring.pop_cur();
                let pos_len = 12 - pos_start;
                unsafe {
                    let mut p = base_ptr.add(cur_len);
                    std::ptr::copy_nonoverlapping(rname_ptr, p, rlen);
                    p = p.add(rlen);
                    *p = b'\t';
                    p = p.add(1);
                    std::ptr::copy_nonoverlapping(pos_ascii.as_ptr().add(pos_start), p, pos_len);
                    p = p.add(pos_len);
                    *p = b'\t';
                    p = p.add(1);
                    if d < 10 {
                        *p = b'0' + d as u8;
                        p = p.add(1);
                    } else if d < 100 {
                        *p = b'0' + (d / 10) as u8;
                        *p.add(1) = b'0' + (d % 10) as u8;
                        p = p.add(2);
                    } else {
                        let s = ibuf.format(d).as_bytes();
                        std::ptr::copy_nonoverlapping(s.as_ptr(), p, s.len());
                        p = p.add(s.len());
                    }
                    *p = b'\n';
                    p = p.add(1);
                    cur_len = p.offset_from(base_ptr) as usize;
                }

                // Increment ASCII decimal counter in-place
                let mut k = 11usize;
                loop {
                    if pos_ascii[k] < b'9' {
                        pos_ascii[k] += 1;
                        break;
                    }
                    pos_ascii[k] = b'0';
                    if k == pos_start {
                        pos_start -= 1;
                        pos_ascii[pos_start] = b'1';
                        break;
                    }
                    k -= 1;
                }
            }
            unsafe {
                line_buf.set_len(cur_len);
            }
        }
        if ring.cur_pos < until_pos {
            ring.skip_to(until_pos);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_tid(
        ring: &mut DepthRing,
        tid: i32,
        hdr: &BamHeader,
        ref_len: i32,
        all_mode: u8,
        line_buf: &mut Vec<u8>,
        ibuf: &mut itoa::Buffer,
        out: &mut io::Stdout,
    ) -> io::Result<()> {
        if tid < 0 {
            return Ok(());
        }
        let rname = hdr.refs[tid as usize].0.as_bytes();
        let end_target = if all_mode >= 1 {
            ref_len
        } else {
            ring.max_span_end.min(ref_len)
        };
        emit_positions(ring, rname, end_target, all_mode >= 1, line_buf, ibuf, out)
    }

    fn emit_empty_tids(
        from_tid: i32,
        to_tid: i32,
        hdr: &BamHeader,
        line_buf: &mut Vec<u8>,
        ibuf: &mut itoa::Buffer,
        out: &mut io::Stdout,
    ) -> io::Result<()> {
        for t in from_tid..to_tid {
            let rname = hdr.refs[t as usize].0.as_bytes();
            let rlen = hdr.refs[t as usize].1 as i32;
            for p1 in 1..=rlen {
                line_buf.extend_from_slice(rname);
                line_buf.push(b'\t');
                line_buf.extend_from_slice(ibuf.format(p1).as_bytes());
                line_buf.extend_from_slice(b"\t0\n");
                if line_buf.len() >= 1024 * 1024 {
                    out.write_all(line_buf)?;
                    line_buf.clear();
                }
            }
        }
        Ok(())
    }

    let mut handle_rec = |rec: BamRecRef<'_>| -> io::Result<()> {
        if (rec.flag() & DEPTH_DEFAULT_EXCL) != 0 {
            return Ok(());
        }
        if rec.mapq() < min_mapq {
            return Ok(());
        }
        if min_len > 0 && rec.l_seq() < min_len {
            return Ok(());
        }
        let tid = rec.tid();
        let pos = rec.pos();
        if tid < 0 || pos < 0 || (tid as usize) >= n_ref {
            return Ok(());
        }
        if tid != cur_tid {
            finish_tid(&mut cursor.ring, cur_tid, hdr, cur_ref_len, all_mode, line_buf, &mut ibuf, out)?;
            if all_mode >= 2 {
                emit_empty_tids(cur_tid + 1, tid, hdr, line_buf, &mut ibuf, out)?;
            }
            cur_tid = tid;
            cur_ref_len = hdr.refs[tid as usize].1 as i32;
            cursor.ring.reset(0);
        }
        if pos > cursor.ring.cur_pos {
            let rname = hdr.refs[tid as usize].0.as_bytes();
            let until = pos.min(cur_ref_len);
            emit_positions(&mut cursor.ring, rname, until, all_mode >= 1, line_buf, &mut ibuf, out)?;
        }
        cursor.ring.add_read(rec);
        Ok(())
    };

    if let Some(first_raw) = cursor.peek_rec.take() {
        handle_rec(BamRecRef::from_validated(&first_raw))?;
    }

    cursor.reader.for_each_record_pipelined(handle_rec)?;

    finish_tid(&mut cursor.ring, cur_tid, hdr, cur_ref_len, all_mode, line_buf, &mut ibuf, out)?;
    if all_mode >= 2 {
        emit_empty_tids(cur_tid + 1, n_ref as i32, hdr, line_buf, &mut ibuf, out)?;
    }
    if !line_buf.is_empty() {
        out.write_all(line_buf)?;
        line_buf.clear();
    }
    Ok(())
}

fn missing_arg(flag: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!("depth: option '{}' requires an argument", flag),
    )
}

fn invalid_int(flag: &str, v: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!("depth: invalid integer '{}' for {}", v, flag),
    )
}
