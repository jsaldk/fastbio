use std::fs::File;
use std::io::{self, Read};
use std::os::raw::{c_int, c_void};
use std::path::Path;

use crate::gzip;

extern "C" {
    fn memchr(s: *const c_void, c: c_int, n: usize) -> *const c_void;
}

#[inline(always)]
fn find_byte(slice: &[u8], needle: u8) -> Option<usize> {
    let p = unsafe { memchr(slice.as_ptr() as *const c_void, needle as c_int, slice.len()) };
    if p.is_null() {
        None
    } else {
        Some(p as usize - slice.as_ptr() as usize)
    }
}

pub struct FastaStore {
    /// Single contiguous backing buffer storing all sequences uppercased.
    pub buf: Vec<u8>,
    /// Per-record metadata: `(id, start_offset, end_offset)` into `buf`.
    pub records: Vec<FastaMeta>,
}

#[derive(Debug, Clone)]
pub struct FastaMeta {
    pub id: String,
    pub start: usize,
    pub end: usize,
}

impl FastaStore {
    #[inline]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    #[inline]
    pub fn seq(&self, idx: usize) -> &[u8] {
        let m = &self.records[idx];
        &self.buf[m.start..m.end]
    }
}

#[derive(Debug, Clone)]
pub struct FastaRecord {
    pub id: String,
    pub seq: Vec<u8>,
}

pub fn read_fasta_store(path: &Path) -> io::Result<FastaStore> {
    let raw = if path.as_os_str() == "-" {
        let mut buf = Vec::new();
        io::stdin().read_to_end(&mut buf)?;
        buf
    } else {
        if !path.exists() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("Input file {} does not exist.", path.display()),
            ));
        }
        let mut f = File::open(path)?;
        let meta_len = f.metadata().map(|m| m.len() as usize).unwrap_or(0);
        let mut buf = Vec::with_capacity(meta_len);
        f.read_to_end(&mut buf)?;
        buf
    };

    let bytes = if gzip::is_gzip(&raw) {
        gzip::decompress_gzip(&raw)?
    } else {
        raw
    };

    Ok(parse_fasta_in_place(bytes))
}

/// Copy and uppercase ASCII lowercase letters in-place inside `buf`.
/// Handles overlapping `dst <= src` ranges in a single forward L1-hot pass.
#[inline]
fn compact_and_upper(buf: &mut [u8], src: usize, dst: usize, len: usize) {
    if dst == src {
        for b in &mut buf[src..src + len] {
            b.make_ascii_uppercase();
        }
    } else {
        // SAFETY: `dst < src` always during compaction, so forward copy is overlap-safe.
        let mut i = 0usize;
        while i < len {
            buf[dst + i] = buf[src + i].to_ascii_uppercase();
            i += 1;
        }
    }
}

/// Compact FASTA sequences in-place inside `buf` using libc SIMD `memchr` with fused
/// single-pass copy + uppercase normalization (eliminating a second full-buffer sweep).
pub fn parse_fasta_in_place(mut buf: Vec<u8>) -> FastaStore {
    let n = buf.len();
    let mut records: Vec<FastaMeta> = Vec::new();
    let mut write_pos = 0usize;
    let mut read_pos = 0usize;
    let mut cur_id: Option<String> = None;
    let mut cur_start = 0usize;

    while read_pos < n {
        let line_start = read_pos;
        let line_end = match find_byte(&buf[line_start..], b'\n') {
            Some(off) => line_start + off,
            None => n,
        };
        read_pos = if line_end < n { line_end + 1 } else { n };

        let mut eff_end = line_end;
        while eff_end > line_start && buf[eff_end - 1] <= b' ' {
            eff_end -= 1;
        }
        if eff_end == line_start {
            continue;
        }

        if buf[line_start] == b'>' {
            if let Some(id) = cur_id.take() {
                records.push(FastaMeta {
                    id,
                    start: cur_start,
                    end: write_pos,
                });
            }
            let h_start = line_start + 1;
            let mut h_end = h_start;
            while h_end < eff_end && !buf[h_end].is_ascii_whitespace() {
                h_end += 1;
            }
            let id = String::from_utf8_lossy(&buf[h_start..h_end]).into_owned();
            cur_id = Some(id);
            cur_start = write_pos;
        } else if cur_id.is_some() {
            let len = eff_end - line_start;
            compact_and_upper(&mut buf, line_start, write_pos, len);
            write_pos += len;
        }
    }

    if let Some(id) = cur_id {
        records.push(FastaMeta {
            id,
            start: cur_start,
            end: write_pos,
        });
    }

    buf.truncate(write_pos);

    FastaStore { buf, records }
}

pub fn parse_fasta_bytes(bytes: &[u8]) -> Vec<FastaRecord> {
    let store = parse_fasta_in_place(bytes.to_vec());
    store
        .records
        .into_iter()
        .map(|m| FastaRecord {
            id: m.id,
            seq: store.buf[m.start..m.end].to_vec(),
        })
        .collect()
}
