//! Clean-room `.dmnd` binary database format (`DMDF0001`) with zero-copy `mmap` loading
//! and transparent direct FASTA (`.fa`/`.faa`/`.gz`) fallback.
//!
//! Layout (all sections 64-byte aligned, little-endian):
//!   Header (128 bytes):
//!     [0..8]   magic = b"DMDF0001"
//!     [8..12]  version = 1u32
//!     [12..16] flags (bit 0 = soft-masked)
//!     [16..24] num_seqs: u64
//!     [24..32] total_letters: u64
//!     [32..40] max_len: u64
//!     [40..48] seqs_off, [48..56] seqs_len
//!     [56..64] offsets_off
//!     [64..72] lengths_off
//!     [72..80] id_offsets_off
//!     [80..88] title_offsets_off
//!     [88..96] ids_off, [96..104] ids_len
//!     [104..112] titles_off, [112..120] titles_len
//!     [120..128] reserved (0)

use std::ffi::c_void;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

#[cfg(unix)]
use crate::fasta::{load_fasta_for_dmnd, ChunkParsed, LoadedFasta};
#[cfg(not(unix))]
use crate::fasta::load_fasta_threads;
use crate::fasta::{load_fasta, soft_mask_low_complexity_parallel, SeqSet};
#[cfg(unix)]
use crate::scoring::AA_SENTINEL;

const MAGIC: &[u8; 8] = b"DMDF0001";
const VERSION: u32 = 1;
const HEADER_SIZE: usize = 128;

const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;
const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> i32;
}

#[inline]
fn align64(v: u64) -> u64 {
    (v + 63) & !63
}

/// Resolve the database output path for `makedb -d <db>` (appends `.dmnd` if missing).
pub fn resolve_makedb_path(db: &str) -> PathBuf {
    if db.ends_with(".dmnd") {
        PathBuf::from(db)
    } else {
        PathBuf::from(format!("{db}.dmnd"))
    }
}

/// Write a `SeqSet` to a clean-room `.dmnd` binary database.
pub fn write_dmnd(path: &Path, set: &SeqSet, soft_masked: bool) -> Result<(), String> {
    let n = set.len() as u64;
    let seqs_off = HEADER_SIZE as u64;
    let seqs_len = set.seqs.len() as u64;
    let offsets_off = align64(seqs_off + seqs_len);
    let offsets_bytes = n * 8;
    let lengths_off = align64(offsets_off + offsets_bytes);
    let lengths_bytes = n * 4;
    let id_offsets_off = align64(lengths_off + lengths_bytes);
    let id_offsets_bytes = (n + 1) * 8;
    let title_offsets_off = align64(id_offsets_off + id_offsets_bytes);
    let title_offsets_bytes = (n + 1) * 8;
    let ids_off = align64(title_offsets_off + title_offsets_bytes);
    let ids_len = set.ids.len() as u64;
    let titles_off = align64(ids_off + ids_len);
    let titles_len = set.titles.len() as u64;

    let mut hdr = [0u8; HEADER_SIZE];
    hdr[0..8].copy_from_slice(MAGIC);
    hdr[8..12].copy_from_slice(&VERSION.to_le_bytes());
    let flags: u32 = if soft_masked { 1 } else { 0 };
    hdr[12..16].copy_from_slice(&flags.to_le_bytes());
    hdr[16..24].copy_from_slice(&n.to_le_bytes());
    hdr[24..32].copy_from_slice(&set.total_letters.to_le_bytes());
    hdr[32..40].copy_from_slice(&(set.max_len as u64).to_le_bytes());
    hdr[40..48].copy_from_slice(&seqs_off.to_le_bytes());
    hdr[48..56].copy_from_slice(&seqs_len.to_le_bytes());
    hdr[56..64].copy_from_slice(&offsets_off.to_le_bytes());
    hdr[64..72].copy_from_slice(&lengths_off.to_le_bytes());
    hdr[72..80].copy_from_slice(&id_offsets_off.to_le_bytes());
    hdr[80..88].copy_from_slice(&title_offsets_off.to_le_bytes());
    hdr[88..96].copy_from_slice(&ids_off.to_le_bytes());
    hdr[96..104].copy_from_slice(&ids_len.to_le_bytes());
    hdr[104..112].copy_from_slice(&titles_off.to_le_bytes());
    hdr[112..120].copy_from_slice(&titles_len.to_le_bytes());

    let f = File::create(path).map_err(|e| format!("failed to create {}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(8 * 1024 * 1024, f);
    let mut pos = 0u64;
    let pad_to = |w: &mut BufWriter<File>, pos: &mut u64, target: u64| -> Result<(), String> {
        if target > *pos {
            let zeros = [0u8; 64];
            let rem = (target - *pos) as usize;
            w.write_all(&zeros[..rem]).map_err(|e| format!("write error: {e}"))?;
            *pos = target;
        }
        Ok(())
    };

    w.write_all(&hdr).map_err(|e| format!("write error: {e}"))?;
    pos += HEADER_SIZE as u64;

    w.write_all(&set.seqs).map_err(|e| format!("write error: {e}"))?;
    pos += seqs_len;

    pad_to(&mut w, &mut pos, offsets_off)?;
    let off_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(set.offsets.as_ptr() as *const u8, set.offsets.len() * 8)
    };
    w.write_all(off_bytes).map_err(|e| format!("write error: {e}"))?;
    pos += offsets_bytes;

    pad_to(&mut w, &mut pos, lengths_off)?;
    let len_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(set.lengths.as_ptr() as *const u8, set.lengths.len() * 4)
    };
    w.write_all(len_bytes).map_err(|e| format!("write error: {e}"))?;
    pos += lengths_bytes;

    pad_to(&mut w, &mut pos, id_offsets_off)?;
    let ido_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            set.id_offsets.as_ptr() as *const u8,
            set.id_offsets.len() * 8,
        )
    };
    w.write_all(ido_bytes).map_err(|e| format!("write error: {e}"))?;
    pos += id_offsets_bytes;

    pad_to(&mut w, &mut pos, title_offsets_off)?;
    let tto_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            set.title_offsets.as_ptr() as *const u8,
            set.title_offsets.len() * 8,
        )
    };
    w.write_all(tto_bytes).map_err(|e| format!("write error: {e}"))?;
    pos += title_offsets_bytes;

    pad_to(&mut w, &mut pos, ids_off)?;
    w.write_all(&set.ids).map_err(|e| format!("write error: {e}"))?;
    pos += ids_len;

    pad_to(&mut w, &mut pos, titles_off)?;
    w.write_all(&set.titles).map_err(|e| format!("write error: {e}"))?;
    let _ = pos;
    w.flush().map_err(|e| format!("flush error: {e}"))?;
    Ok(())
}

/// Build a `.dmnd` database from a FASTA / `.fa.gz` file.
pub fn build_dmnd(in_path: &Path, out_path: &Path, mask: bool) -> Result<(usize, u64), String> {
    build_dmnd_threads(in_path, out_path, mask, 1)
}

#[cfg(unix)]
fn write_dmnd_chunks(path: &Path, chunks: &[ChunkParsed], soft_masked: bool) -> Result<(usize, u64), String> {
    let total_seqs: usize = chunks.iter().map(|c| c.lengths.len()).sum();
    if total_seqs == 0 {
        return Err("empty FASTA input".into());
    }
    let total_letters: u64 = chunks.iter().map(|c| c.total_letters).sum();
    let max_len: u32 = chunks.iter().map(|c| c.max_len).max().unwrap_or(0);
    let seqs_len: u64 = 1u64 + chunks.iter().map(|c| c.seqs.len() as u64).sum::<u64>();
    let ids_len: u64 = chunks.iter().map(|c| c.ids.len() as u64).sum();
    let titles_len: u64 = chunks.iter().map(|c| c.titles.len() as u64).sum();

    let n = total_seqs as u64;
    let seqs_off = HEADER_SIZE as u64;
    let offsets_off = align64(seqs_off + seqs_len);
    let offsets_bytes = n * 8;
    let lengths_off = align64(offsets_off + offsets_bytes);
    let lengths_bytes = n * 4;
    let id_offsets_off = align64(lengths_off + lengths_bytes);
    let id_offsets_bytes = (n + 1) * 8;
    let title_offsets_off = align64(id_offsets_off + id_offsets_bytes);
    let title_offsets_bytes = (n + 1) * 8;
    let ids_off = align64(title_offsets_off + title_offsets_bytes);
    let titles_off = align64(ids_off + ids_len);

    let mut hdr = [0u8; HEADER_SIZE];
    hdr[0..8].copy_from_slice(MAGIC);
    hdr[8..12].copy_from_slice(&VERSION.to_le_bytes());
    let flags: u32 = if soft_masked { 1 } else { 0 };
    hdr[12..16].copy_from_slice(&flags.to_le_bytes());
    hdr[16..24].copy_from_slice(&n.to_le_bytes());
    hdr[24..32].copy_from_slice(&total_letters.to_le_bytes());
    hdr[32..40].copy_from_slice(&(max_len as u64).to_le_bytes());
    hdr[40..48].copy_from_slice(&seqs_off.to_le_bytes());
    hdr[48..56].copy_from_slice(&seqs_len.to_le_bytes());
    hdr[56..64].copy_from_slice(&offsets_off.to_le_bytes());
    hdr[64..72].copy_from_slice(&lengths_off.to_le_bytes());
    hdr[72..80].copy_from_slice(&id_offsets_off.to_le_bytes());
    hdr[80..88].copy_from_slice(&title_offsets_off.to_le_bytes());
    hdr[88..96].copy_from_slice(&ids_off.to_le_bytes());
    hdr[96..104].copy_from_slice(&ids_len.to_le_bytes());
    hdr[104..112].copy_from_slice(&titles_off.to_le_bytes());
    hdr[112..120].copy_from_slice(&titles_len.to_le_bytes());

    let f = File::create(path).map_err(|e| format!("failed to create {}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(8 * 1024 * 1024, f);
    let mut pos = 0u64;
    let pad_to = |w: &mut BufWriter<File>, pos: &mut u64, target: u64| -> Result<(), String> {
        if target > *pos {
            let zeros = [0u8; 64];
            let rem = (target - *pos) as usize;
            w.write_all(&zeros[..rem]).map_err(|e| format!("write error: {e}"))?;
            *pos = target;
        }
        Ok(())
    };

    w.write_all(&hdr).map_err(|e| format!("write error: {e}"))?;
    pos += HEADER_SIZE as u64;

    w.write_all(&[AA_SENTINEL]).map_err(|e| format!("write error: {e}"))?;
    for ch in chunks {
        w.write_all(&ch.seqs).map_err(|e| format!("write error: {e}"))?;
    }
    pos += seqs_len;

    pad_to(&mut w, &mut pos, offsets_off)?;
    let mut seq_base = 1u64;
    let mut u64_batch = Vec::with_capacity(4096);
    for ch in chunks {
        for &off in &ch.offsets {
            u64_batch.push((seq_base + off).to_le());
            if u64_batch.len() == 4096 {
                let bytes = unsafe {
                    std::slice::from_raw_parts(u64_batch.as_ptr() as *const u8, u64_batch.len() * 8)
                };
                w.write_all(bytes).map_err(|e| format!("write error: {e}"))?;
                u64_batch.clear();
            }
        }
        seq_base += ch.seqs.len() as u64;
    }
    if !u64_batch.is_empty() {
        let bytes = unsafe {
            std::slice::from_raw_parts(u64_batch.as_ptr() as *const u8, u64_batch.len() * 8)
        };
        w.write_all(bytes).map_err(|e| format!("write error: {e}"))?;
        u64_batch.clear();
    }
    pos += offsets_bytes;

    pad_to(&mut w, &mut pos, lengths_off)?;
    for ch in chunks {
        let len_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(ch.lengths.as_ptr() as *const u8, ch.lengths.len() * 4)
        };
        w.write_all(len_bytes).map_err(|e| format!("write error: {e}"))?;
    }
    pos += lengths_bytes;

    pad_to(&mut w, &mut pos, id_offsets_off)?;
    let mut acc = 0u64;
    u64_batch.push(0u64.to_le());
    for ch in chunks {
        for &il in &ch.id_lens {
            acc += il as u64;
            u64_batch.push(acc.to_le());
            if u64_batch.len() == 4096 {
                let bytes = unsafe {
                    std::slice::from_raw_parts(u64_batch.as_ptr() as *const u8, u64_batch.len() * 8)
                };
                w.write_all(bytes).map_err(|e| format!("write error: {e}"))?;
                u64_batch.clear();
            }
        }
    }
    if !u64_batch.is_empty() {
        let bytes = unsafe {
            std::slice::from_raw_parts(u64_batch.as_ptr() as *const u8, u64_batch.len() * 8)
        };
        w.write_all(bytes).map_err(|e| format!("write error: {e}"))?;
        u64_batch.clear();
    }
    pos += id_offsets_bytes;

    pad_to(&mut w, &mut pos, title_offsets_off)?;
    acc = 0u64;
    u64_batch.push(0u64.to_le());
    for ch in chunks {
        for &tl in &ch.title_lens {
            acc += tl as u64;
            u64_batch.push(acc.to_le());
            if u64_batch.len() == 4096 {
                let bytes = unsafe {
                    std::slice::from_raw_parts(u64_batch.as_ptr() as *const u8, u64_batch.len() * 8)
                };
                w.write_all(bytes).map_err(|e| format!("write error: {e}"))?;
                u64_batch.clear();
            }
        }
    }
    if !u64_batch.is_empty() {
        let bytes = unsafe {
            std::slice::from_raw_parts(u64_batch.as_ptr() as *const u8, u64_batch.len() * 8)
        };
        w.write_all(bytes).map_err(|e| format!("write error: {e}"))?;
        u64_batch.clear();
    }
    pos += title_offsets_bytes;

    pad_to(&mut w, &mut pos, ids_off)?;
    for ch in chunks {
        w.write_all(&ch.ids).map_err(|e| format!("write error: {e}"))?;
    }
    pos += ids_len;

    pad_to(&mut w, &mut pos, titles_off)?;
    for ch in chunks {
        w.write_all(&ch.titles).map_err(|e| format!("write error: {e}"))?;
    }
    let _ = pos;
    w.flush().map_err(|e| format!("flush error: {e}"))?;
    Ok((total_seqs, total_letters))
}

pub fn build_dmnd_threads(
    in_path: &Path,
    out_path: &Path,
    mask: bool,
    threads: usize,
) -> Result<(usize, u64), String> {
    #[cfg(unix)]
    {
        match load_fasta_for_dmnd(in_path, threads, mask)? {
            LoadedFasta::Chunks(chunks) => write_dmnd_chunks(out_path, &chunks, mask),
            LoadedFasta::Single(set) => {
                write_dmnd(out_path, &set, mask)?;
                Ok((set.len(), set.total_letters))
            }
        }
    }
    #[cfg(not(unix))]
    {
        let set = load_fasta_threads(in_path, threads, mask)?;
        write_dmnd(out_path, &set, mask)?;
        Ok((set.len(), set.total_letters))
    }
}

struct MmapRegion {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for MmapRegion {}
unsafe impl Sync for MmapRegion {}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                munmap(self.ptr as *mut c_void, self.len);
            }
        }
    }
}

enum DbBacking {
    Mmap(MmapRegion),
    Owned(SeqSet),
}

/// Read-only view of a target protein database (zero-copy `mmap` `.dmnd` or owned FASTA `SeqSet`).
pub struct TargetDb {
    backing: DbBacking,
    num_seqs: usize,
    total_letters: u64,
    max_len: u32,
    seqs_off: usize,
    seqs_len: usize,
    offsets_off: usize,
    lengths_off: usize,
    id_offsets_off: usize,
    title_offsets_off: usize,
    ids_off: usize,
    ids_len: usize,
    titles_off: usize,
    titles_len: usize,
}

fn read_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

impl TargetDb {
    /// Open either `<db>`, `<db>.dmnd`, or a direct FASTA/FASTA.gz target file.
    pub fn open(db_arg: &str, soft_mask_fasta: bool) -> Result<Self, String> {
        let p = Path::new(db_arg);
        let resolved = if p.exists() {
            p.to_path_buf()
        } else {
            let with_ext = PathBuf::from(format!("{db_arg}.dmnd"));
            if with_ext.exists() {
                with_ext
            } else {
                return Err(format!("database file not found: {db_arg}"));
            }
        };

        // Peek first 8 bytes to detect DMDF0001 vs FASTA/gzip vs incompatible upstream .dmnd.
        let mut probe = [0u8; 8];
        let f = File::open(&resolved)
            .map_err(|e| format!("failed to open {}: {e}", resolved.display()))?;
        let file_len = f
            .metadata()
            .map_err(|e| format!("failed to stat {}: {e}", resolved.display()))?
            .len() as usize;
        if file_len == 0 {
            return Err(format!("empty database file: {}", resolved.display()));
        }
        {
            use std::io::Read;
            let mut rf = &f;
            let n = rf
                .read(&mut probe)
                .map_err(|e| format!("failed to read {}: {e}", resolved.display()))?;
            if n >= 8 && &probe == MAGIC {
                return Self::open_mmap(f, file_len, &resolved);
            }
            // Check for FASTA ('>' or leading whitespace) or gzip magic (0x1f 0x8b)
            let looks_fasta = probe[0] == b'>'
                || (n >= 2 && probe[0] == 0x1f && probe[1] == 0x8b)
                || probe[0].is_ascii_whitespace();
            if looks_fasta {
                let mut set = load_fasta(&resolved)?;
                if soft_mask_fasta {
                    soft_mask_low_complexity_parallel(&mut set.seqs, &set.offsets, &set.lengths, 1);
                }
                return Ok(Self::from_owned(set));
            }
        }
        Err(format!(
            "unsupported database format in {}: expected diamond-fast DMDF0001 .dmnd or FASTA(.gz). \
             Build with `diamond-fast makedb --in <seqs.fa> -d <db>` or pass FASTA directly to `-d`.",
            resolved.display()
        ))
    }

    fn open_mmap(f: File, file_len: usize, path: &Path) -> Result<Self, String> {
        if file_len < HEADER_SIZE {
            return Err(format!("truncated .dmnd header in {}", path.display()));
        }
        let ptr = unsafe { mmap(std::ptr::null_mut(), file_len, PROT_READ, MAP_PRIVATE, f.as_raw_fd(), 0) };
        if ptr == MAP_FAILED {
            return Err(format!("mmap failed on {}", path.display()));
        }
        let region = MmapRegion {
            ptr: ptr as *mut u8,
            len: file_len,
        };
        let bytes = unsafe { std::slice::from_raw_parts(region.ptr, region.len) };
        if &bytes[0..8] != MAGIC {
            return Err(format!("invalid DMDF magic in {}", path.display()));
        }
        let ver = read_u32(bytes, 8);
        if ver != VERSION {
            return Err(format!("unsupported DMDF version {ver} in {}", path.display()));
        }
        let num_seqs = read_u64(bytes, 16) as usize;
        let total_letters = read_u64(bytes, 24);
        let max_len = read_u64(bytes, 32) as u32;
        let seqs_off = read_u64(bytes, 40) as usize;
        let seqs_len = read_u64(bytes, 48) as usize;
        let offsets_off = read_u64(bytes, 56) as usize;
        let lengths_off = read_u64(bytes, 64) as usize;
        let id_offsets_off = read_u64(bytes, 72) as usize;
        let title_offsets_off = read_u64(bytes, 80) as usize;
        let ids_off = read_u64(bytes, 88) as usize;
        let ids_len = read_u64(bytes, 96) as usize;
        let titles_off = read_u64(bytes, 104) as usize;
        let titles_len = read_u64(bytes, 112) as usize;

        let check = |off: usize, len: usize| -> Result<(), String> {
            if off.checked_add(len).is_none_or(|end| end > file_len) {
                Err(format!("corrupt/truncated DMDF section in {}", path.display()))
            } else {
                Ok(())
            }
        };
        check(seqs_off, seqs_len)?;
        check(offsets_off, num_seqs * 8)?;
        check(lengths_off, num_seqs * 4)?;
        check(id_offsets_off, (num_seqs + 1) * 8)?;
        check(title_offsets_off, (num_seqs + 1) * 8)?;
        check(ids_off, ids_len)?;
        check(titles_off, titles_len)?;

        Ok(TargetDb {
            backing: DbBacking::Mmap(region),
            num_seqs,
            total_letters,
            max_len,
            seqs_off,
            seqs_len,
            offsets_off,
            lengths_off,
            id_offsets_off,
            title_offsets_off,
            ids_off,
            ids_len,
            titles_off,
            titles_len,
        })
    }

    pub fn from_owned(set: SeqSet) -> Self {
        let num_seqs = set.len();
        let total_letters = set.total_letters;
        let max_len = set.max_len;
        TargetDb {
            backing: DbBacking::Owned(set),
            num_seqs,
            total_letters,
            max_len,
            seqs_off: 0,
            seqs_len: 0,
            offsets_off: 0,
            lengths_off: 0,
            id_offsets_off: 0,
            title_offsets_off: 0,
            ids_off: 0,
            ids_len: 0,
            titles_off: 0,
            titles_len: 0,
        }
    }

    #[inline]
    pub fn num_seqs(&self) -> usize {
        self.num_seqs
    }

    #[inline]
    pub fn total_letters(&self) -> u64 {
        self.total_letters
    }

    #[inline]
    pub fn max_len(&self) -> u32 {
        self.max_len
    }

    #[inline]
    pub fn seqs_blob(&self) -> &[u8] {
        match &self.backing {
            DbBacking::Owned(s) => &s.seqs,
            DbBacking::Mmap(m) => unsafe {
                std::slice::from_raw_parts(m.ptr.add(self.seqs_off), self.seqs_len)
            },
        }
    }

    #[inline]
    pub fn offsets(&self) -> &[u64] {
        match &self.backing {
            DbBacking::Owned(s) => &s.offsets,
            DbBacking::Mmap(m) => unsafe {
                std::slice::from_raw_parts(m.ptr.add(self.offsets_off) as *const u64, self.num_seqs)
            },
        }
    }

    #[inline]
    pub fn lengths(&self) -> &[u32] {
        match &self.backing {
            DbBacking::Owned(s) => &s.lengths,
            DbBacking::Mmap(m) => unsafe {
                std::slice::from_raw_parts(m.ptr.add(self.lengths_off) as *const u32, self.num_seqs)
            },
        }
    }

    #[inline]
    pub fn seq_slice(&self, tid: usize) -> &[u8] {
        let off = self.offsets()[tid] as usize;
        let len = self.lengths()[tid] as usize;
        &self.seqs_blob()[off..off + len]
    }

    #[inline]
    pub fn id_str(&self, tid: usize) -> &str {
        match &self.backing {
            DbBacking::Owned(s) => s.id_str(tid),
            DbBacking::Mmap(m) => unsafe {
                let id_offs = std::slice::from_raw_parts(
                    m.ptr.add(self.id_offsets_off) as *const u64,
                    self.num_seqs + 1,
                );
                let ids = std::slice::from_raw_parts(m.ptr.add(self.ids_off), self.ids_len);
                let a = id_offs[tid] as usize;
                let b = id_offs[tid + 1] as usize;
                std::str::from_utf8(&ids[a..b]).unwrap_or("")
            },
        }
    }

    #[inline]
    pub fn title_str(&self, tid: usize) -> &str {
        match &self.backing {
            DbBacking::Owned(s) => s.title_str(tid),
            DbBacking::Mmap(m) => unsafe {
                let t_offs = std::slice::from_raw_parts(
                    m.ptr.add(self.title_offsets_off) as *const u64,
                    self.num_seqs + 1,
                );
                let titles =
                    std::slice::from_raw_parts(m.ptr.add(self.titles_off), self.titles_len);
                let a = t_offs[tid] as usize;
                let b = t_offs[tid + 1] as usize;
                std::str::from_utf8(&titles[a..b]).unwrap_or("")
            },
        }
    }
}
