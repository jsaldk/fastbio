use flate2::read::MultiGzDecoder;
use memchr::memchr;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

pub const DEFAULT_BATCH_RECORDS: usize = 2048;

#[derive(Debug, Clone, Copy)]
pub struct RecordSpan {
    pub hdr_start: u32,
    pub hdr_end: u32,
    pub seq_start: u32,
    pub seq_end: u32,
    pub qual_start: u32,
    pub qual_end: u32,
    pub raw_start: u32,
    pub raw_end: u32,
}

#[derive(Default)]
pub struct FastqBatch {
    pub r1_buf: Vec<u8>,
    pub r2_buf: Vec<u8>,
    pub r1_spans: Vec<RecordSpan>,
    pub r2_spans: Vec<RecordSpan>,
}

impl FastqBatch {
    pub fn clear(&mut self) {
        self.r1_buf.clear();
        self.r2_buf.clear();
        self.r1_spans.clear();
        self.r2_spans.clear();
    }

    pub fn len(&self) -> usize {
        self.r1_spans.len()
    }

    pub fn is_empty(&self) -> bool {
        self.r1_spans.is_empty()
    }
}

pub fn is_gzip_path(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .map(|ext| ext.eq_ignore_ascii_case("gz"))
        .unwrap_or(false)
}

#[allow(clippy::large_enum_variant)]
enum RawSource {
    Plain(BufReader<File>),
    Gzip(MultiGzDecoder<BufReader<File>>),
}

impl Read for RawSource {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            RawSource::Plain(r) => r.read(buf),
            RawSource::Gzip(r) => r.read(buf),
        }
    }
}

pub struct FastqReader {
    src: RawSource,
    stash: Vec<u8>,
    stash_pos: usize,
    stash_len: usize,
    eof: bool,
    path_label: String,
    records_read: u64,
}

impl FastqReader {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mut f = File::open(path)
            .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        let mut magic = [0u8; 2];
        let n = f
            .read(&mut magic)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let is_gz = (n == 2 && magic[0] == 0x1f && magic[1] == 0x8b) || is_gzip_path(path);

        // Reopen cleanly from offset 0
        let f2 = File::open(path)
            .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        let br = BufReader::with_capacity(256 * 1024, f2);
        let src = if is_gz {
            RawSource::Gzip(MultiGzDecoder::new(br))
        } else {
            RawSource::Plain(br)
        };

        Ok(Self {
            src,
            stash: vec![0u8; 512 * 1024],
            stash_pos: 0,
            stash_len: 0,
            eof: false,
            path_label: path.display().to_string(),
            records_read: 0,
        })
    }

    pub fn is_gzip(&self) -> bool {
        matches!(self.src, RawSource::Gzip(_))
    }

    fn refill(&mut self) -> Result<usize, String> {
        if self.stash_pos > 0 {
            let rem = self.stash_len - self.stash_pos;
            if rem > 0 {
                self.stash.copy_within(self.stash_pos..self.stash_len, 0);
            }
            self.stash_len = rem;
            self.stash_pos = 0;
        }
        if self.stash_len == self.stash.len() {
            let grow = self.stash.len().max(256 * 1024);
            self.stash.resize(self.stash.len() + grow, 0);
        }
        let n = self.src.read(&mut self.stash[self.stash_len..]).map_err(|e| {
            format!("read/decompress error in {}: {e}", self.path_label)
        })?;
        self.stash_len += n;
        if n == 0 {
            self.eof = true;
        }
        Ok(n)
    }

    /// Reads up to `max_records` FASTQ records into `dst_buf` and `dst_spans`
    /// using unconditional SIMD `memchr(b'\n')` line scanning.
    pub fn read_records(
        &mut self,
        max_records: usize,
        dst_buf: &mut Vec<u8>,
        dst_spans: &mut Vec<RecordSpan>,
    ) -> Result<usize, String> {
        let mut count = 0usize;
        while count < max_records {
            if self.stash_pos == self.stash_len {
                if self.eof {
                    break;
                }
                let n = self.refill()?;
                if n == 0 {
                    break;
                }
            }

            // Try to locate 4 complete lines unconditionally via SIMD memchr(b'\n').
            // Loop until we either have 4 lines or hit EOF.
            let (l1_end, l2_end, l3_end, l4_end, rec_end) = loop {
                let slice = &self.stash[self.stash_pos..self.stash_len];
                if let Some(n1) = memchr(b'\n', slice) {
                    let s2 = n1 + 1;
                    if let Some(n2_rel) = memchr(b'\n', &slice[s2..]) {
                        let n2 = s2 + n2_rel;
                        let s3 = n2 + 1;
                        if let Some(n3_rel) = memchr(b'\n', &slice[s3..]) {
                            let n3 = s3 + n3_rel;
                            let s4 = n3 + 1;
                            if let Some(n4_rel) = memchr(b'\n', &slice[s4..]) {
                                let n4 = s4 + n4_rel;
                                break (n1, n2, n3, n4, n4 + 1);
                            } else if self.eof {
                                // Last record without trailing newline
                                let len = slice.len();
                                break (n1, n2, n3, len, len);
                            }
                        } else if self.eof {
                            return Err(format!(
                                "truncated FASTQ record {} in {} (missing '+' / quality line)",
                                self.records_read + 1,
                                self.path_label
                            ));
                        }
                    } else if self.eof {
                        return Err(format!(
                            "truncated FASTQ record {} in {} (missing sequence line)",
                            self.records_read + 1,
                            self.path_label
                        ));
                    }
                } else if self.eof {
                    // Check if only empty trailing whitespace or truncated header
                    if slice.is_empty() {
                        break (0, 0, 0, 0, 0);
                    }
                    return Err(format!(
                        "truncated FASTQ record {} in {} (incomplete header)",
                        self.records_read + 1,
                        self.path_label
                    ));
                }

                let added = self.refill()?;
                if added == 0 && !self.eof {
                    self.eof = true;
                }
            };

            if rec_end == 0 {
                break;
            }

            let raw_start = dst_buf.len();
            let rec_slice = &self.stash[self.stash_pos..self.stash_pos + rec_end];

            // Validate and strip optional '\r'
            let trim_cr = |end: usize, start: usize| -> usize {
                if end > start && rec_slice[end - 1] == b'\r' {
                    end - 1
                } else {
                    end
                }
            };

            let h_end = trim_cr(l1_end, 0);
            let s_start = l1_end + 1;
            let s_end = trim_cr(l2_end, s_start);
            let p_start = l2_end + 1;
            let p_end = trim_cr(l3_end, p_start);
            let q_start = l3_end + 1;
            let q_end = trim_cr(l4_end, q_start);

            if h_end == 0 || rec_slice[0] != b'@' {
                return Err(format!(
                    "malformed FASTQ record {} in {}: header does not start with '@'",
                    self.records_read + 1,
                    self.path_label
                ));
            }
            if p_end <= p_start || rec_slice[p_start] != b'+' {
                return Err(format!(
                    "malformed FASTQ record {} in {}: separator line does not start with '+'",
                    self.records_read + 1,
                    self.path_label
                ));
            }
            let seq_len = s_end - s_start;
            let qual_len = q_end - q_start;
            if seq_len != qual_len {
                return Err(format!(
                    "malformed FASTQ record {} in {}: seq len ({seq_len}) != qual len ({qual_len})",
                    self.records_read + 1,
                    self.path_label
                ));
            }

            // Copy raw record into dst_buf (ensure trailing '\n' for raw passthrough)
            dst_buf.extend_from_slice(rec_slice);
            if rec_slice.last().copied() != Some(b'\n') {
                dst_buf.push(b'\n');
            }
            let raw_end = dst_buf.len();

            dst_spans.push(RecordSpan {
                hdr_start: (raw_start + 1) as u32,
                hdr_end: (raw_start + h_end) as u32,
                seq_start: (raw_start + s_start) as u32,
                seq_end: (raw_start + s_end) as u32,
                qual_start: (raw_start + q_start) as u32,
                qual_end: (raw_start + q_end) as u32,
                raw_start: raw_start as u32,
                raw_end: raw_end as u32,
            });

            self.stash_pos += rec_end;
            self.records_read += 1;
            count += 1;
        }
        Ok(count)
    }

    pub fn is_at_eof(&mut self) -> Result<bool, String> {
        if self.stash_pos < self.stash_len {
            return Ok(false);
        }
        if self.eof {
            return Ok(true);
        }
        let n = self.refill()?;
        Ok(n == 0)
    }
}

#[allow(clippy::large_enum_variant)]
pub enum PairReader {
    Paired(FastqReader, FastqReader),
    Interleaved(FastqReader, Vec<u8>, Vec<RecordSpan>),
}

impl PairReader {
    pub fn open(in1: &Path, in2: Option<&Path>) -> Result<Self, String> {
        let r1 = FastqReader::open(in1)?;
        match in2 {
            Some(p2) => {
                let r2 = FastqReader::open(p2)?;
                Ok(PairReader::Paired(r1, r2))
            }
            None => Ok(PairReader::Interleaved(r1, Vec::new(), Vec::new())),
        }
    }

    pub fn read_batch(
        &mut self,
        max_pairs: usize,
        batch: &mut FastqBatch,
        allow_parallel_gz: bool,
    ) -> Result<usize, String> {
        batch.clear();
        if max_pairs == 0 {
            return Ok(0);
        }
        match self {
            PairReader::Paired(r1, r2) => {
                let (n1, n2) = if allow_parallel_gz && r1.is_gzip() && r2.is_gzip() {
                    let (res1, res2) = std::thread::scope(|s| {
                        let h1 = s.spawn(|| {
                            r1.read_records(max_pairs, &mut batch.r1_buf, &mut batch.r1_spans)
                        });
                        let res2 =
                            r2.read_records(max_pairs, &mut batch.r2_buf, &mut batch.r2_spans);
                        let res1 = h1
                            .join()
                            .unwrap_or_else(|_| Err("R1 reader thread panicked".to_string()));
                        (res1, res2)
                    });
                    (res1?, res2?)
                } else {
                    let n1 = r1.read_records(max_pairs, &mut batch.r1_buf, &mut batch.r1_spans)?;
                    let n2 = r2.read_records(max_pairs, &mut batch.r2_buf, &mut batch.r2_spans)?;
                    (n1, n2)
                };
                if n1 != n2 {
                    return Err(format!(
                        "paired FASTQ record count mismatch: R1 has {n1} records in batch, R2 has {n2}"
                    ));
                }
                if n1 == 0 {
                    // Verify neither file has leftover data
                    if !r1.is_at_eof()? || !r2.is_at_eof()? {
                        return Err("paired FASTQ files have unequal record counts".to_string());
                    }
                }
                Ok(n1)
            }
            PairReader::Interleaved(r, tmp_buf, tmp_spans) => {
                // Read 2 * max_pairs records and split alternating R1/R2
                tmp_buf.clear();
                tmp_spans.clear();
                let n = r.read_records(max_pairs * 2, tmp_buf, tmp_spans)?;
                if n % 2 != 0 {
                    return Err(format!(
                        "interleaved FASTQ has odd record count ({n} records in batch)"
                    ));
                }
                let pairs = n / 2;
                batch.r1_spans.reserve(pairs);
                batch.r2_spans.reserve(pairs);
                for idx in 0..pairs {
                    let s1 = tmp_spans[idx * 2];
                    let s2 = tmp_spans[idx * 2 + 1];

                    let base1 = batch.r1_buf.len() as u32;
                    batch
                        .r1_buf
                        .extend_from_slice(&tmp_buf[s1.raw_start as usize..s1.raw_end as usize]);
                    let shift1 = base1.wrapping_sub(s1.raw_start);
                    batch.r1_spans.push(RecordSpan {
                        hdr_start: s1.hdr_start.wrapping_add(shift1),
                        hdr_end: s1.hdr_end.wrapping_add(shift1),
                        seq_start: s1.seq_start.wrapping_add(shift1),
                        seq_end: s1.seq_end.wrapping_add(shift1),
                        qual_start: s1.qual_start.wrapping_add(shift1),
                        qual_end: s1.qual_end.wrapping_add(shift1),
                        raw_start: s1.raw_start.wrapping_add(shift1),
                        raw_end: s1.raw_end.wrapping_add(shift1),
                    });

                    let base2 = batch.r2_buf.len() as u32;
                    batch
                        .r2_buf
                        .extend_from_slice(&tmp_buf[s2.raw_start as usize..s2.raw_end as usize]);
                    let shift2 = base2.wrapping_sub(s2.raw_start);
                    batch.r2_spans.push(RecordSpan {
                        hdr_start: s2.hdr_start.wrapping_add(shift2),
                        hdr_end: s2.hdr_end.wrapping_add(shift2),
                        seq_start: s2.seq_start.wrapping_add(shift2),
                        seq_end: s2.seq_end.wrapping_add(shift2),
                        qual_start: s2.qual_start.wrapping_add(shift2),
                        qual_end: s2.qual_end.wrapping_add(shift2),
                        raw_start: s2.raw_start.wrapping_add(shift2),
                        raw_end: s2.raw_end.wrapping_add(shift2),
                    });
                }
                Ok(pairs)
            }
        }
    }
}
