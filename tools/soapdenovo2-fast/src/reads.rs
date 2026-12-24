use std::fs;
use std::path::Path;

use crate::config::SoapConfig;
use crate::gzip;

#[derive(Debug, Clone)]
pub struct LibReads {
    pub avg_ins: usize,
    pub reverse_seq: bool,
    pub asm_flags: u32,
    pub rank: usize,
    /// Indices into ReadStore: paired reads are (first_r1_idx + i, first_r2_idx + i)
    pub paired_r1_start: usize,
    pub paired_r2_start: usize,
    pub paired_count: usize,
    pub single_start: usize,
    pub single_count: usize,
}

#[derive(Debug, Clone)]
pub struct ReadStore {
    pub bytes: Vec<u8>,
    pub offsets: Vec<u64>, // len == n_reads + 1
    pub libs: Vec<LibReads>,
}

impl ReadStore {
    pub fn new() -> Self {
        Self {
            bytes: Vec::new(),
            offsets: vec![0],
            libs: Vec::new(),
        }
    }

    pub fn n_reads(&self) -> usize {
        self.offsets.len() - 1
    }

    #[inline]
    pub fn seq(&self, idx: usize) -> &[u8] {
        let s = self.offsets[idx] as usize;
        let e = self.offsets[idx + 1] as usize;
        &self.bytes[s..e]
    }

    #[inline]
    fn push_read(&mut self, seq: &[u8]) {
        self.bytes.extend_from_slice(seq);
        self.offsets.push(self.bytes.len() as u64);
    }

    fn append_file(&mut self, path: &str, max_rd_len: usize) -> Result<usize, String> {
        let p = Path::new(path);
        let raw = fs::read(p)
            .map_err(|e| format!("failed to read sequence file '{}': {e}", p.display()))?;
        let data = if gzip::is_gzip(&raw) {
            gzip::decompress_gzip(&raw)
                .map_err(|e| format!("failed to decompress '{}': {e}", p.display()))?
        } else {
            raw
        };
        let before = self.n_reads();
        self.bytes.reserve(data.len() / 2);
        parse_fastx_into(&data, max_rd_len, self)?;
        Ok(self.n_reads() - before)
    }

    pub fn load_from_config(cfg: &SoapConfig) -> Result<Self, String> {
        let mut store = Self::new();
        for lib in &cfg.libs {
            let mut lr = LibReads {
                avg_ins: lib.avg_ins,
                reverse_seq: lib.reverse_seq,
                asm_flags: lib.asm_flags,
                rank: lib.rank,
                paired_r1_start: 0,
                paired_r2_start: 0,
                paired_count: 0,
                single_start: 0,
                single_count: 0,
            };
            if let (Some(r1), Some(r2)) = (&lib.q1, &lib.q2) {
                let s1 = store.n_reads();
                let n1 = store.append_file(r1, cfg.max_rd_len)?;
                let s2 = store.n_reads();
                let n2 = store.append_file(r2, cfg.max_rd_len)?;
                lr.paired_r1_start = s1;
                lr.paired_r2_start = s2;
                lr.paired_count = n1.min(n2);
            } else if let (Some(r1), Some(r2)) = (&lib.f1, &lib.f2) {
                let s1 = store.n_reads();
                let n1 = store.append_file(r1, cfg.max_rd_len)?;
                let s2 = store.n_reads();
                let n2 = store.append_file(r2, cfg.max_rd_len)?;
                lr.paired_r1_start = s1;
                lr.paired_r2_start = s2;
                lr.paired_count = n1.min(n2);
            }
            let ss = store.n_reads();
            let mut sc = 0usize;
            for f in &lib.q {
                sc += store.append_file(f, cfg.max_rd_len)?;
            }
            for f in &lib.f {
                sc += store.append_file(f, cfg.max_rd_len)?;
            }
            lr.single_start = ss;
            lr.single_count = sc;
            store.libs.push(lr);
        }
        Ok(store)
    }
}

impl Default for ReadStore {
    fn default() -> Self {
        Self::new()
    }
}

fn parse_fastx_into(data: &[u8], max_rd_len: usize, out: &mut ReadStore) -> Result<(), String> {
    let mut pos = 0usize;
    while pos < data.len() && (data[pos] == b'\r' || data[pos] == b'\n' || data[pos] == b' ') {
        pos += 1;
    }
    if pos >= data.len() {
        return Ok(());
    }
    if data[pos] == b'@' {
        // FASTQ
        while pos < data.len() {
            if data[pos] != b'@' {
                while pos < data.len() && data[pos] != b'\n' {
                    pos += 1;
                }
                if pos < data.len() {
                    pos += 1;
                }
                continue;
            }
            // skip header line
            while pos < data.len() && data[pos] != b'\n' {
                pos += 1;
            }
            if pos >= data.len() {
                break;
            }
            pos += 1;
            // seq line
            let seq_start = pos;
            while pos < data.len() && data[pos] != b'\n' {
                pos += 1;
            }
            let mut seq_end = pos;
            if seq_end > seq_start && data[seq_end - 1] == b'\r' {
                seq_end -= 1;
            }
            let slice = &data[seq_start..seq_end];
            let slice = if max_rd_len > 0 && slice.len() > max_rd_len {
                &slice[..max_rd_len]
            } else {
                slice
            };
            out.push_read(slice);
            if pos < data.len() {
                pos += 1;
            }
            // skip '+' line
            while pos < data.len() && data[pos] != b'\n' {
                pos += 1;
            }
            if pos < data.len() {
                pos += 1;
            }
            // skip qual line
            while pos < data.len() && data[pos] != b'\n' {
                pos += 1;
            }
            if pos < data.len() {
                pos += 1;
            }
        }
        Ok(())
    } else if data[pos] == b'>' {
        // FASTA
        let mut seq_buf = Vec::with_capacity(256);
        let mut in_rec = false;
        while pos < data.len() {
            let line_start = pos;
            while pos < data.len() && data[pos] != b'\n' {
                pos += 1;
            }
            let mut line_end = pos;
            if line_end > line_start && data[line_end - 1] == b'\r' {
                line_end -= 1;
            }
            if pos < data.len() {
                pos += 1;
            }
            let line = &data[line_start..line_end];
            if line.is_empty() {
                continue;
            }
            if line[0] == b'>' {
                if in_rec {
                    let slice = if max_rd_len > 0 && seq_buf.len() > max_rd_len {
                        &seq_buf[..max_rd_len]
                    } else {
                        &seq_buf
                    };
                    out.push_read(slice);
                    seq_buf.clear();
                }
                in_rec = true;
            } else if in_rec {
                seq_buf.extend_from_slice(line);
            }
        }
        if in_rec {
            let slice = if max_rd_len > 0 && seq_buf.len() > max_rd_len {
                &seq_buf[..max_rd_len]
            } else {
                &seq_buf
            };
            out.push_read(slice);
        }
        Ok(())
    } else {
        Err(format!("unrecognized sequence format starting with byte 0x{:02x}", data[pos]))
    }
}
