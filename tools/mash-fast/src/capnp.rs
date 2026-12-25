//! Pure-Rust Cap'n Proto serializer and deserializer for Mash v2.1 `.msh` files.
//!
//! 100% bidirectional compatibility with upstream Mash v2.1:
//! - Reads single-segment and multi-segment `.msh` files (including far pointers and double-far pointers)
//! - Writes single-segment canonical Cap'n Proto `.msh` files readable by upstream Mash v2.1
//! - Supports both 32-bit (`hashes32`) and 64-bit (`hashes64`) hash lists and optional `counts32`

use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;

pub const DEFAULT_SEED: u32 = 42;
pub const DNA_ALPHABET: &str = "ACGT";
pub const AA_ALPHABET: &str = "ACDEFGHIKLMNPQRSTVWY";

#[derive(Debug, Clone)]
pub struct SketchEntry {
    pub name: String,
    pub comment: String,
    pub length: u64,
    pub hashes: Vec<u64>,
    pub counts: Option<Vec<u32>>,
}

#[derive(Debug, Clone)]
pub struct SketchFile {
    pub kmer_size: u32,
    pub min_hashes_per_window: u32,
    pub concat: bool,
    pub noncanonical: bool,
    pub preserve_case: bool,
    pub hash_seed: u32,
    pub alphabet: String,
    pub use64: bool,
    pub sketches: Vec<SketchEntry>,
}

impl SketchFile {
    /// Compute whether 64-bit hashes are used for a given alphabet size and k-mer size.
    /// Exact Mash v2.1 rule: `alphabet_len^k > 2^32`.
    pub fn compute_use64(alphabet_len: usize, kmer_size: u32) -> bool {
        let mut space: u128 = 1;
        let base = alphabet_len as u128;
        for _ in 0..kmer_size {
            space = space.saturating_mul(base);
            if space > (1u128 << 32) {
                return true;
            }
        }
        false
    }

    pub fn kmer_space(&self) -> f64 {
        (self.alphabet.len() as f64).powi(self.kmer_size as i32)
    }

    pub fn has_counts(&self) -> bool {
        self.sketches.iter().any(|s| s.counts.is_some())
    }
}

/* =========================================================================
 * Cap'n Proto Reader (supports multi-segment streams & far pointers)
 * ========================================================================= */

struct CapnpReader<'a> {
    segments: Vec<&'a [u8]>,
}

impl<'a> CapnpReader<'a> {
    fn from_bytes(data: &'a [u8]) -> io::Result<Self> {
        if data.len() < 8 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated .msh file (header < 8 bytes)",
            ));
        }
        let seg_count = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize + 1;
        let hdr_words = (seg_count + 2) / 2; // (1 + seg_count) u32s rounded up to u64
        let hdr_bytes = hdr_words * 8;
        if data.len() < hdr_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated .msh segment table",
            ));
        }
        let mut segments = Vec::with_capacity(seg_count);
        let mut offset = hdr_bytes;
        for i in 0..seg_count {
            let sz_off = 4 + i * 4;
            let words = u32::from_le_bytes(data[sz_off..sz_off + 4].try_into().unwrap()) as usize;
            let bytes = words
                .checked_mul(8)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "segment size overflow"))?;
            let end = offset
                .checked_add(bytes)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "segment end overflow"))?;
            if end > data.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "truncated .msh segment {}: need {} bytes, have {}",
                        i,
                        end,
                        data.len()
                    ),
                ));
            }
            segments.push(&data[offset..end]);
            offset = end;
        }
        Ok(Self { segments })
    }

    #[inline]
    fn word(&self, seg: usize, widx: usize) -> io::Result<u64> {
        let s = self
            .segments
            .get(seg)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid segment index"))?;
        let off = widx
            .checked_mul(8)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "word index overflow"))?;
        if off + 8 > s.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Cap'n Proto pointer out of bounds",
            ));
        }
        Ok(u64::from_le_bytes(s[off..off + 8].try_into().unwrap()))
    }

    #[inline]
    fn bytes_slice(&self, seg: usize, byte_off: usize, len: usize) -> io::Result<&'a [u8]> {
        let s = self
            .segments
            .get(seg)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid segment index"))?;
        let end = byte_off
            .checked_add(len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "slice overflow"))?;
        if end > s.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Cap'n Proto byte slice out of bounds",
            ));
        }
        Ok(&s[byte_off..end])
    }

    /// Resolve a pointer word at `(seg, ptr_widx)` (following far / double-far pointers).
    /// Returns `(target_seg, target_widx, resolved_ptr_word)`.
    /// If the pointer is null (0), returns `Ok(None)`.
    fn resolve_ptr(&self, seg: usize, ptr_widx: usize) -> io::Result<Option<(usize, usize, u64)>> {
        let raw = self.word(seg, ptr_widx)?;
        if raw == 0 {
            return Ok(None);
        }
        let kind = raw & 0x3;
        match kind {
            0 | 1 => {
                // Struct or List pointer
                let rel = ((raw as i32) >> 2) as isize;
                let target = (ptr_widx as isize + 1 + rel) as usize;
                Ok(Some((seg, target, raw)))
            }
            2 => {
                // Far pointer
                let is_double = ((raw >> 2) & 1) != 0;
                let pad_off = ((raw >> 3) & 0x1FFF_FFFF) as usize;
                let target_seg = (raw >> 32) as usize;
                if !is_double {
                    let pad_word = self.word(target_seg, pad_off)?;
                    let pad_kind = pad_word & 0x3;
                    if pad_kind != 0 && pad_kind != 1 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "invalid far pointer landing pad",
                        ));
                    }
                    let rel = ((pad_word as i32) >> 2) as isize;
                    let target = (pad_off as isize + 1 + rel) as usize;
                    Ok(Some((target_seg, target, pad_word)))
                } else {
                    // Double-far pointer: landing pad is 2 words:
                    // word 0: single-far pointer to actual content
                    // word 1: tag word (struct/list descriptor with offset=0)
                    let far2 = self.word(target_seg, pad_off)?;
                    let tag = self.word(target_seg, pad_off + 1)?;
                    if (far2 & 0x3) != 2 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "invalid double-far pointer landing pad",
                        ));
                    }
                    let content_off = ((far2 >> 3) & 0x1FFF_FFFF) as usize;
                    let content_seg = (far2 >> 32) as usize;
                    Ok(Some((content_seg, content_off, tag)))
                }
            }
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported Cap'n Proto capability pointer",
            )),
        }
    }

    fn read_struct(&self, seg: usize, ptr_widx: usize) -> io::Result<Option<(usize, usize, usize, usize)>> {
        let Some((tseg, twidx, ptr)) = self.resolve_ptr(seg, ptr_widx)? else {
            return Ok(None);
        };
        if (ptr & 0x3) != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "expected Cap'n Proto struct pointer",
            ));
        }
        let data_words = ((ptr >> 32) & 0xFFFF) as usize;
        let ptr_words = ((ptr >> 48) & 0xFFFF) as usize;
        Ok(Some((tseg, twidx, data_words, ptr_words)))
    }

    fn read_text(&self, seg: usize, ptr_widx: usize) -> io::Result<String> {
        let Some((tseg, twidx, ptr)) = self.resolve_ptr(seg, ptr_widx)? else {
            return Ok(String::new());
        };
        if (ptr & 0x3) != 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "expected Cap'n Proto list pointer for text",
            ));
        }
        let elem_sz = ((ptr >> 32) & 0x7) as u32;
        if elem_sz != 2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "expected byte list for Cap'n Proto text",
            ));
        }
        let count = ((ptr >> 35) & 0x1FFF_FFFF) as usize;
        if count == 0 {
            return Ok(String::new());
        }
        let raw = self.bytes_slice(tseg, twidx * 8, count)?;
        // Cap'n Proto Text includes a trailing NUL byte
        let trimmed = if raw.last() == Some(&0) {
            &raw[..raw.len() - 1]
        } else {
            raw
        };
        Ok(String::from_utf8_lossy(trimmed).into_owned())
    }

    fn read_u32_list(&self, seg: usize, ptr_widx: usize) -> io::Result<Option<Vec<u32>>> {
        let Some((tseg, twidx, ptr)) = self.resolve_ptr(seg, ptr_widx)? else {
            return Ok(None);
        };
        if (ptr & 0x3) != 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "expected Cap'n Proto list pointer for u32 list",
            ));
        }
        let elem_sz = ((ptr >> 32) & 0x7) as u32;
        if elem_sz != 4 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("expected 32-bit list (elem_sz=4), got {}", elem_sz),
            ));
        }
        let count = ((ptr >> 35) & 0x1FFF_FFFF) as usize;
        let raw = self.bytes_slice(tseg, twidx * 8, count * 4)?;
        let mut out = Vec::with_capacity(count);
        for chunk in raw.chunks_exact(4) {
            out.push(u32::from_le_bytes(chunk.try_into().unwrap()));
        }
        Ok(Some(out))
    }

    fn read_u64_list(&self, seg: usize, ptr_widx: usize) -> io::Result<Option<Vec<u64>>> {
        let Some((tseg, twidx, ptr)) = self.resolve_ptr(seg, ptr_widx)? else {
            return Ok(None);
        };
        if (ptr & 0x3) != 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "expected Cap'n Proto list pointer for u64 list",
            ));
        }
        let elem_sz = ((ptr >> 32) & 0x7) as u32;
        if elem_sz != 5 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("expected 64-bit list (elem_sz=5), got {}", elem_sz),
            ));
        }
        let count = ((ptr >> 35) & 0x1FFF_FFFF) as usize;
        let raw = self.bytes_slice(tseg, twidx * 8, count * 8)?;
        let mut out = Vec::with_capacity(count);
        for chunk in raw.chunks_exact(8) {
            out.push(u64::from_le_bytes(chunk.try_into().unwrap()));
        }
        Ok(Some(out))
    }
}

/// Read a Mash v2.1 `.msh` file from disk.
pub fn read_msh<P: AsRef<Path>>(path: P) -> io::Result<SketchFile> {
    let mut f = File::open(path)?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf)?;
    parse_msh_bytes(&buf)
}

/// Parse a Mash v2.1 `.msh` byte buffer.
pub fn parse_msh_bytes(data: &[u8]) -> io::Result<SketchFile> {
    let reader = CapnpReader::from_bytes(data)?;
    let Some((rseg, rwidx, rdata, rptrs)) = reader.read_struct(0, 0)? else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "empty Cap'n Proto root struct",
        ));
    };

    // Root MinHash data section:
    // word 0: u32 kmerSize (low), u32 windowSize (high)
    // word 1: u32 minHashesPerWindow (low), flags (high: bit0=concat, bit1=noncanonical, bit2=preserveCase)
    // word 2: u32 countsPresent/reserved (low), u32 hashSeed ^ 42 (high)
    let dw0 = if rdata >= 1 { reader.word(rseg, rwidx)? } else { 0 };
    let dw1 = if rdata >= 2 { reader.word(rseg, rwidx + 1)? } else { 0 };
    let dw2 = if rdata >= 3 { reader.word(rseg, rwidx + 2)? } else { 0 };

    let kmer_size = (dw0 & 0xFFFF_FFFF) as u32;
    let min_hashes_per_window = (dw1 & 0xFFFF_FFFF) as u32;
    let flags = (dw1 >> 32) as u32;
    let concat = (flags & 1) != 0;
    let noncanonical = (flags & 2) != 0;
    let preserve_case = (flags & 4) != 0;
    let hash_seed = ((dw2 >> 32) as u32) ^ DEFAULT_SEED;

    let ptr_base = rwidx + rdata;

    // Pointer 2: alphabet (defaults to "ACGT" if empty/absent)
    let alphabet_raw = if rptrs >= 3 {
        reader.read_text(rseg, ptr_base + 2)?
    } else {
        String::new()
    };
    let alphabet = if alphabet_raw.is_empty() {
        DNA_ALPHABET.to_string()
    } else {
        alphabet_raw
    };

    let mut use64 = SketchFile::compute_use64(alphabet.len(), kmer_size);
    let mut sketches = Vec::new();

    // Pointer 0: referenceList (struct with 1 pointer -> composite list of Reference structs)
    if rptrs >= 1 {
        if let Some((rl_seg, rl_widx, rl_data, rl_ptrs)) = reader.read_struct(rseg, ptr_base)? {
            if rl_ptrs >= 1 {
                if let Some((ls_seg, ls_widx, ls_ptr)) =
                    reader.resolve_ptr(rl_seg, rl_widx + rl_data)?
                {
                    if (ls_ptr & 0x3) != 1 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "expected list pointer for references",
                        ));
                    }
                    let elem_sz = ((ls_ptr >> 32) & 0x7) as u32;
                    if elem_sz != 7 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("expected composite list (elem_sz=7), got {}", elem_sz),
                        ));
                    }
                    // Tag word at ls_widx
                    let tag = reader.word(ls_seg, ls_widx)?;
                    let elem_count = ((tag >> 2) & 0x3FFF_FFFF) as usize;
                    let elem_data = ((tag >> 32) & 0xFFFF) as usize;
                    let elem_ptrs = ((tag >> 48) & 0xFFFF) as usize;
                    let stride = elem_data + elem_ptrs;

                    sketches.reserve(elem_count);
                    let mut saw_hash_type = false;

                    for idx in 0..elem_count {
                        let ew = ls_widx + 1 + idx * stride;
                        let length = if elem_data >= 2 {
                            reader.word(ls_seg, ew + 1)?
                        } else {
                            0
                        };
                        let ep = ew + elem_data;

                        let name = if elem_ptrs >= 3 {
                            reader.read_text(ls_seg, ep + 2)?
                        } else {
                            String::new()
                        };
                        let comment = if elem_ptrs >= 4 {
                            reader.read_text(ls_seg, ep + 3)?
                        } else {
                            String::new()
                        };

                        let h32 = if elem_ptrs >= 5 {
                            reader.read_u32_list(ls_seg, ep + 4)?
                        } else {
                            None
                        };
                        let h64 = if elem_ptrs >= 6 {
                            reader.read_u64_list(ls_seg, ep + 5)?
                        } else {
                            None
                        };
                        let counts = if elem_ptrs >= 7 {
                            reader.read_u32_list(ls_seg, ep + 6)?
                        } else {
                            None
                        };

                        let hashes = if let Some(v64) = h64 {
                            if !saw_hash_type && !v64.is_empty() {
                                use64 = true;
                                saw_hash_type = true;
                            }
                            v64
                        } else if let Some(v32) = h32 {
                            if !saw_hash_type && !v32.is_empty() {
                                use64 = false;
                                saw_hash_type = true;
                            }
                            v32.into_iter().map(|x| x as u64).collect()
                        } else {
                            Vec::new()
                        };

                        sketches.push(SketchEntry {
                            name,
                            comment,
                            length,
                            hashes,
                            counts,
                        });
                    }
                }
            }
        }
    }

    Ok(SketchFile {
        kmer_size,
        min_hashes_per_window,
        concat,
        noncanonical,
        preserve_case,
        hash_seed,
        alphabet,
        use64,
        sketches,
    })
}

/* =========================================================================
 * Cap'n Proto Writer (exact Mash v2.1 binary schema, single-segment fast emit)
 * ========================================================================= */

#[inline]
fn make_struct_ptr(offset_words: usize, data_words: u16, ptr_words: u16) -> u64 {
    let off = (offset_words as i32) as u32;
    ((off << 2) as u64) | ((data_words as u64) << 32) | ((ptr_words as u64) << 48)
}

#[inline]
fn make_list_ptr(offset_words: usize, elem_size: u32, count: usize) -> u64 {
    let off = (offset_words as i32) as u32;
    1u64 | ((off << 2) as u64) | ((elem_size as u64) << 32) | ((count as u64) << 35)
}

#[inline]
fn make_composite_tag(elem_count: usize, data_words: u16, ptr_words: u16) -> u64 {
    (((elem_count as u32) << 2) as u64)
        | ((data_words as u64) << 32)
        | ((ptr_words as u64) << 48)
}

/// Serialize a `SketchFile` into Mash v2.1-compatible Cap'n Proto bytes.
/// Note: Cap'n Proto single-segment size limit is 2^29 words (~4 GiB).
/// For standard sketch files (even 100k sketches x 1000 hashes = ~800 MB),
/// a single segment is faster, smaller, and directly accepted by upstream Mash v2.1.
pub fn write_msh<P: AsRef<Path>>(path: P, sf: &SketchFile) -> io::Result<()> {
    let words = build_msh_words(sf)?;
    let f = File::create(path)?;
    let mut w = BufWriter::with_capacity(1 << 20, f);

    // Framing header: 1 segment (seg_count - 1 = 0), segment size in words
    let hdr0: u32 = 0;
    let hdr1: u32 = u32::try_from(words.len()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "sketch file exceeds 32-bit Cap'n Proto segment word limit",
        )
    })?;
    w.write_all(&hdr0.to_le_bytes())?;
    w.write_all(&hdr1.to_le_bytes())?;

    // Write words in little-endian
    let byte_len = words.len() * 8;
    #[cfg(target_endian = "little")]
    {
        let slice = unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, byte_len) };
        w.write_all(slice)?;
    }
    #[cfg(target_endian = "big")]
    {
        for &word in &words {
            w.write_all(&word.to_le_bytes())?;
        }
    }
    w.flush()
}

fn push_text(words: &mut Vec<u64>, ptr_widx: usize, s: &str) {
    let bytes = s.as_bytes();
    let total_bytes = bytes.len() + 1; // NUL terminator
    let target_widx = words.len();
    let offset = target_widx - ptr_widx - 1;
    words[ptr_widx] = make_list_ptr(offset, 2, total_bytes);

    let nwords = total_bytes.div_ceil(8);
    let start = words.len();
    words.resize(start + nwords, 0u64);
    for (i, &b) in bytes.iter().enumerate() {
        let wi = start + (i / 8);
        let shift = (i % 8) * 8;
        words[wi] |= (b as u64) << shift;
    }
}

fn push_u32_list(words: &mut Vec<u64>, ptr_widx: usize, vals: &[u32]) {
    let target_widx = words.len();
    let offset = target_widx - ptr_widx - 1;
    words[ptr_widx] = make_list_ptr(offset, 4, vals.len());
    let nwords = vals.len().div_ceil(2);
    let start = words.len();
    words.resize(start + nwords, 0u64);
    for (i, &v) in vals.iter().enumerate() {
        let wi = start + (i / 2);
        if i % 2 == 0 {
            words[wi] |= v as u64;
        } else {
            words[wi] |= (v as u64) << 32;
        }
    }
}

fn push_u64_list(words: &mut Vec<u64>, ptr_widx: usize, vals: &[u64]) {
    let target_widx = words.len();
    let offset = target_widx - ptr_widx - 1;
    words[ptr_widx] = make_list_ptr(offset, 5, vals.len());
    words.extend_from_slice(vals);
}

fn build_msh_words(sf: &SketchFile) -> io::Result<Vec<u64>> {
    // Estimate capacity to avoid reallocations
    let n_sk = sf.sketches.len();
    let est_hashes: usize = sf.sketches.iter().map(|s| s.hashes.len()).sum();
    let mut words = Vec::with_capacity(16 + n_sk * 16 + est_hashes);

    // Word 0: root struct pointer -> data=3 words, ptrs=4 words, offset=0 (starts at word 1)
    words.push(make_struct_ptr(0, 3, 4));

    // Root data words (words 1..=3):
    let w1 = sf.kmer_size as u64;
    let mut flags: u32 = 0;
    if sf.concat {
        flags |= 1;
    }
    if sf.noncanonical {
        flags |= 2;
    }
    if sf.preserve_case {
        flags |= 4;
    }
    let w2 = (sf.min_hashes_per_window as u64) | ((flags as u64) << 32);
    let w3 = ((sf.hash_seed ^ DEFAULT_SEED) as u64) << 32;
    words.push(w1);
    words.push(w2);
    words.push(w3);

    // Root pointer words (words 4..=7):
    // ptr 0 (word 4): referenceList
    // ptr 1 (word 5): locusList (empty struct matching upstream)
    // ptr 2 (word 6): alphabet (Text)
    // ptr 3 (word 7): null
    let root_ptr0 = words.len(); // 4
    let root_ptr1 = root_ptr0 + 1; // 5
    let root_ptr2 = root_ptr0 + 2; // 6
    words.extend_from_slice(&[0u64; 4]);

    // ReferenceList struct (data=0, ptrs=1) at word 8:
    let reflist_widx = words.len();
    words[root_ptr0] = make_struct_ptr(reflist_widx - root_ptr0 - 1, 0, 1);
    let reflist_ptr0 = words.len();
    words.push(0u64); // pointer to composite list of Reference

    // Composite list of Reference structs (each Reference: data=2 words, ptrs=7 words => stride=9)
    const REF_DATA: usize = 2;
    const REF_PTRS: usize = 7;
    const REF_STRIDE: usize = REF_DATA + REF_PTRS;

    let list_tag_widx = words.len();
    let total_list_words = n_sk * REF_STRIDE;
    words[reflist_ptr0] = make_list_ptr(list_tag_widx - reflist_ptr0 - 1, 7, total_list_words);
    words.push(make_composite_tag(n_sk, REF_DATA as u16, REF_PTRS as u16));

    // Reserve inline bodies for all n_sk Reference structs
    let elems_start = words.len();
    words.resize(elems_start + total_list_words, 0u64);

    // Populate each Reference struct's inline data & out-of-line payloads
    for (idx, sk) in sf.sketches.iter().enumerate() {
        let ew = elems_start + idx * REF_STRIDE;
        // data[0] = 0, data[1] = length
        words[ew + 1] = sk.length;
        let ep = ew + REF_DATA;
        // ptr[2] = name
        push_text(&mut words, ep + 2, &sk.name);
        // ptr[3] = comment
        push_text(&mut words, ep + 3, &sk.comment);
        // ptr[4] = hashes32, ptr[5] = hashes64
        if sf.use64 {
            push_u64_list(&mut words, ep + 5, &sk.hashes);
        } else {
            let h32: Vec<u32> = sk.hashes.iter().map(|&x| x as u32).collect();
            push_u32_list(&mut words, ep + 4, &h32);
        }
        // ptr[6] = counts32 (optional)
        if let Some(ref cnts) = sk.counts {
            push_u32_list(&mut words, ep + 6, cnts);
        }
    }

    // Empty LocusList struct (data=0, ptrs=1 -> empty composite list of data=3, ptrs=0) matching Mash v2.1
    let locus_widx = words.len();
    words[root_ptr1] = make_struct_ptr(locus_widx - root_ptr1 - 1, 0, 1);
    let locus_ptr0 = words.len();
    words.push(0u64);
    let locus_tag_widx = words.len();
    words[locus_ptr0] = make_list_ptr(locus_tag_widx - locus_ptr0 - 1, 7, 0);
    words.push(make_composite_tag(0, 3, 0));

    // Alphabet text
    push_text(&mut words, root_ptr2, &sf.alphabet);

    Ok(words)
}
