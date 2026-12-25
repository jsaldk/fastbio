//! NCBI BLASTDB v4 String ISAM (`.psi`/`.psd`, `.nsi`/`.nsd`, `.phi`/`.phd`, `.nhi`/`.nhd`),
//! Numeric ISAM (`.pni`/`.pnd`, `.nni`/`.nnd`), and OID-to-GI (`.pog`/`.nog`) builders and readers.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

const STRING_ISAM_PAGE_SIZE: usize = 64;
const STRING_ISAM_MAX_LINE: u32 = 4096;
const NUMERIC_ISAM_PAGE_SIZE: usize = 256;

#[derive(Clone, Copy)]
pub struct IsamRef {
    pub off: u32,
    pub len: u32,
    pub oid: u32,
}

/// Flat arena storing String ISAM keys contiguously to avoid per-key heap allocations.
#[derive(Default)]
pub struct StringIsamBuilder {
    pub key_data: Vec<u8>,
    pub refs: Vec<IsamRef>,
}

impl StringIsamBuilder {
    pub fn with_capacity(bytes: usize, keys: usize) -> Self {
        Self {
            key_data: Vec::with_capacity(bytes),
            refs: Vec::with_capacity(keys),
        }
    }

    #[inline]
    pub fn push_raw(&mut self, key: &[u8], oid: u32) {
        let off = self.key_data.len() as u32;
        self.key_data.extend_from_slice(key);
        self.refs.push(IsamRef {
            off,
            len: key.len() as u32,
            oid,
        });
    }

    #[inline]
    pub fn push_lower(&mut self, key: &[u8], oid: u32) {
        let off = self.key_data.len() as u32;
        self.key_data.reserve(key.len());
        for &b in key {
            self.key_data.push(b.to_ascii_lowercase());
        }
        self.refs.push(IsamRef {
            off,
            len: key.len() as u32,
            oid,
        });
    }

    #[inline]
    pub fn push_parts_lower(&mut self, parts: &[&[u8]], oid: u32) {
        let off = self.key_data.len() as u32;
        let total: usize = parts.iter().map(|p| p.len()).sum();
        self.key_data.reserve(total);
        for &p in parts {
            for &b in p {
                self.key_data.push(b.to_ascii_lowercase());
            }
        }
        self.refs.push(IsamRef {
            off,
            len: total as u32,
            oid,
        });
    }

    #[inline]
    pub fn push_u32_key(&mut self, val: u32, oid: u32) {
        let mut buf = [0u8; 16];
        let s = format_u32(val, &mut buf);
        self.push_raw(s, oid);
    }

    pub fn append(&mut self, other: &mut Self) {
        if other.refs.is_empty() {
            return;
        }
        let base = self.key_data.len() as u32;
        self.key_data.extend_from_slice(&other.key_data);
        self.refs.reserve(other.refs.len());
        for mut r in other.refs.drain(..) {
            r.off += base;
            self.refs.push(r);
        }
        other.key_data.clear();
    }
}

/// Write exact BLAST4 String ISAM pair (`idx_path` = `.psi`/`.nsi`/`.phi`/`.nhi`,
/// `dat_path` = `.psd`/`.nsd`/`.phd`/`.nhd`) from a flat `StringIsamBuilder`.
pub fn write_string_isam_arena(
    idx_path: &Path,
    dat_path: &Path,
    mut arena: StringIsamBuilder,
    threads: usize,
) -> io::Result<()> {
    let key_data = &arena.key_data;
    let refs = &mut arena.refs;
    parallel_sort_refs(key_data, refs, threads);
    refs.dedup_by(|a, b| {
        a.oid == b.oid
            && a.len == b.len
            && key_data[a.off as usize..(a.off + a.len) as usize]
                == key_data[b.off as usize..(b.off + b.len) as usize]
    });

    let n_keys = refs.len();
    let n_pages = if n_keys == 0 {
        0
    } else {
        n_keys.div_ceil(STRING_ISAM_PAGE_SIZE)
    };

    let est_dat = key_data.len() + n_keys * 10;
    let mut dat = Vec::with_capacity(est_dat);
    let mut page_offs: Vec<u32> = Vec::with_capacity(n_pages + 1);
    let mut page_key_data: Vec<u8> = Vec::with_capacity(n_pages * 24);
    let mut page_key_rel_offs: Vec<u32> = Vec::with_capacity(n_pages + 1);

    let mut num_buf = [0u8; 16];
    for (idx, r) in refs.iter().enumerate() {
        let key = &key_data[r.off as usize..(r.off + r.len) as usize];
        let oid_bytes = format_u32(r.oid, &mut num_buf);
        if idx % STRING_ISAM_PAGE_SIZE == 0 {
            page_offs.push(dat.len() as u32);
            page_key_rel_offs.push(page_key_data.len() as u32);
            page_key_data.extend_from_slice(key);
            page_key_data.push(0x02);
            page_key_data.extend_from_slice(oid_bytes);
            page_key_data.push(0x00);
        }
        dat.extend_from_slice(key);
        dat.push(0x02);
        dat.extend_from_slice(oid_bytes);
        dat.push(b'\n');
    }
    page_offs.push(dat.len() as u32);
    page_key_rel_offs.push(page_key_data.len() as u32);

    let header_and_tables = 36 + 4 * (n_pages + 1) * 2;
    let mut idx_buf = Vec::with_capacity(header_and_tables + page_key_data.len());

    let hdr: [u32; 9] = [
        1,                       // version
        2,                       // ISAM type = string
        dat.len() as u32,        // data file size
        n_keys as u32,           // total keys
        n_pages as u32,          // number of pages
        STRING_ISAM_PAGE_SIZE as u32,
        STRING_ISAM_MAX_LINE,
        0,
        0,
    ];
    for w in hdr {
        idx_buf.extend_from_slice(&w.to_be_bytes());
    }
    for &po in &page_offs {
        idx_buf.extend_from_slice(&po.to_be_bytes());
    }
    let key_base = header_and_tables as u32;
    for &ro in &page_key_rel_offs {
        idx_buf.extend_from_slice(&(key_base + ro).to_be_bytes());
    }
    idx_buf.extend_from_slice(&page_key_data);

    write_all_fast(dat_path, &dat)?;
    write_all_fast(idx_path, &idx_buf)?;
    Ok(())
}

/// Write exact BLAST4 Numeric ISAM pair (`.pni`/`.pnd` or `.nni`/`.nnd`) for GI -> OID mapping.
pub fn write_numeric_isam(
    idx_path: &Path,
    dat_path: &Path,
    mut pairs: Vec<(u32, u32)>,
) -> io::Result<()> {
    pairs.sort_unstable();
    pairs.dedup();
    if pairs.is_empty() {
        return Ok(());
    }
    let n_keys = pairs.len();
    let n_pages = n_keys.div_ceil(NUMERIC_ISAM_PAGE_SIZE);

    let mut dat = Vec::with_capacity(n_keys * 8);
    for &(gi, oid) in &pairs {
        dat.extend_from_slice(&gi.to_be_bytes());
        dat.extend_from_slice(&oid.to_be_bytes());
    }

    let mut idx = Vec::with_capacity(36 + (n_pages + 1) * 8);
    let hdr: [u32; 9] = [
        1,                        // version
        0,                        // ISAM type = numeric
        dat.len() as u32,         // data file size
        n_keys as u32,            // num entries
        n_pages as u32,           // num pages
        NUMERIC_ISAM_PAGE_SIZE as u32,
        0,
        0,
        0,
    ];
    for w in hdr {
        idx.extend_from_slice(&w.to_be_bytes());
    }
    for p in 0..n_pages {
        let (gi, oid) = pairs[p * NUMERIC_ISAM_PAGE_SIZE];
        idx.extend_from_slice(&gi.to_be_bytes());
        idx.extend_from_slice(&oid.to_be_bytes());
    }
    // Sentinel entry
    idx.extend_from_slice(&0xFFFF_FFFFu32.to_be_bytes());
    idx.extend_from_slice(&0u32.to_be_bytes());

    write_all_fast(dat_path, &dat)?;
    write_all_fast(idx_path, &idx)?;
    Ok(())
}

/// Write exact BLAST4 OID-to-GI map (`.pog` / `.nog`).
/// `oids_to_gi` has length `nseq`, with `-1` for sequences lacking a GI.
pub fn write_oid_to_gi(path: &Path, oids_to_gi: &[i32]) -> io::Result<()> {
    let mut buf = Vec::with_capacity(32 + oids_to_gi.len() * 4);
    let hdr: [u32; 8] = [1, 0, 4, oids_to_gi.len() as u32, 0, 0, 0, 0];
    for w in hdr {
        buf.extend_from_slice(&w.to_be_bytes());
    }
    for &gi in oids_to_gi {
        buf.extend_from_slice(&gi.to_be_bytes());
    }
    write_all_fast(path, &buf)
}

fn write_all_fast(path: &Path, data: &[u8]) -> io::Result<()> {
    let f = File::create(path)?;
    let mut w = BufWriter::with_capacity(1 << 20, f);
    w.write_all(data)?;
    w.flush()
}

#[inline]
fn format_u32(mut v: u32, buf: &mut [u8; 16]) -> &[u8] {
    if v == 0 {
        buf[15] = b'0';
        return &buf[15..16];
    }
    let mut i = 16;
    while v > 0 {
        i -= 1;
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
    }
    &buf[i..16]
}

fn parallel_sort_refs(key_data: &[u8], refs: &mut Vec<IsamRef>, threads: usize) {
    let cmp_ref = |a: &IsamRef, b: &IsamRef| {
        let ka = &key_data[a.off as usize..(a.off + a.len) as usize];
        let kb = &key_data[b.off as usize..(b.off + b.len) as usize];
        ka.cmp(kb).then_with(|| a.oid.cmp(&b.oid))
    };
    let t = threads.clamp(1, 16);
    if t <= 1 || refs.len() < 4096 {
        refs.sort_unstable_by(cmp_ref);
        return;
    }
    // 256-way counting radix partition by first byte of key, then parallel sort each bucket.
    let mut counts = [0usize; 256];
    for r in refs.iter() {
        let b = if r.len > 0 { key_data[r.off as usize] as usize } else { 0 };
        counts[b] += 1;
    }
    let mut buckets: Vec<Vec<IsamRef>> = (0..256)
        .map(|i| Vec::with_capacity(counts[i]))
        .collect();
    for r in refs.drain(..) {
        let b = if r.len > 0 { key_data[r.off as usize] as usize } else { 0 };
        buckets[b].push(r);
    }
    let mut non_empty: Vec<Vec<IsamRef>> = buckets
        .into_iter()
        .filter(|v| !v.is_empty())
        .collect();
    let wlen = non_empty.len();
    let wchunk = wlen.div_ceil(t);
    std::thread::scope(|s| {
        for slice in non_empty.chunks_mut(wchunk.max(1)) {
            s.spawn(move || {
                for v in slice.iter_mut() {
                    v.sort_unstable_by(cmp_ref);
                }
            });
        }
    });
    for mut v in non_empty {
        refs.append(&mut v);
    }
}

/// Zero-copy String ISAM reader for fast `blastdbcmd` accession lookups.
pub struct StringIsamReader<'a> {
    idx: &'a [u8],
    dat: &'a [u8],
    n_pages: usize,
    page_offs_pos: usize,
    key_offs_pos: usize,
}

impl<'a> StringIsamReader<'a> {
    pub fn parse(idx: &'a [u8], dat: &'a [u8]) -> Option<Self> {
        if idx.len() < 36 {
            return None;
        }
        let ver = read_be_u32(idx, 0);
        let typ = read_be_u32(idx, 4);
        if ver != 1 || typ != 2 {
            return None;
        }
        let n_pages = read_be_u32(idx, 16) as usize;
        let page_offs_pos = 36;
        let key_offs_pos = 36 + 4 * (n_pages + 1);
        if key_offs_pos + 4 * (n_pages + 1) > idx.len() {
            return None;
        }
        Some(Self {
            idx,
            dat,
            n_pages,
            page_offs_pos,
            key_offs_pos,
        })
    }

    #[inline]
    fn page_key_only(&self, p: usize) -> &'a [u8] {
        let start = read_be_u32(self.idx, self.key_offs_pos + 4 * p) as usize;
        let end = read_be_u32(self.idx, self.key_offs_pos + 4 * (p + 1)) as usize;
        let slice = &self.idx[start..end.min(self.idx.len())];
        // Strip NUL and \x02<oid>
        let mut cut = slice.len();
        for (i, &b) in slice.iter().enumerate() {
            if b == 0x02 || b == 0x00 {
                cut = i;
                break;
            }
        }
        &slice[..cut]
    }

    /// Look up all matching OIDs for `key_lower` (already ASCII-lowercased).
    pub fn lookup(&self, key_lower: &[u8], out: &mut Vec<u32>) {
        if self.n_pages == 0 {
            return;
        }
        // Binary search the first page whose first key >= key_lower; start scanning at prev page
        let mut lo = 0usize;
        let mut hi = self.n_pages;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.page_key_only(mid) < key_lower {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let mut p = lo.saturating_sub(1);
        while p < self.n_pages {
            let dstart = read_be_u32(self.idx, self.page_offs_pos + 4 * p) as usize;
            let dend = read_be_u32(self.idx, self.page_offs_pos + 4 * (p + 1)) as usize;
            let page = &self.dat[dstart..dend.min(self.dat.len())];
            let mut pos = 0usize;
            let mut passed = false;
            while pos < page.len() {
                let nl = memchr_nl(&page[pos..]).map(|x| pos + x).unwrap_or(page.len());
                let line = &page[pos..nl];
                pos = (nl + 1).min(page.len());
                if let Some(sep) = line.iter().position(|&b| b == 0x02) {
                    let k = &line[..sep];
                    match k.cmp(key_lower) {
                        std::cmp::Ordering::Less => {}
                        std::cmp::Ordering::Equal => {
                            if let Some(oid) = parse_ascii_u32(&line[sep + 1..]) {
                                out.push(oid);
                            }
                        }
                        std::cmp::Ordering::Greater => {
                            passed = true;
                            break;
                        }
                    }
                }
            }
            if passed {
                break;
            }
            p += 1;
        }
    }
}

/// Zero-copy Numeric ISAM reader (GI -> OID).
pub struct NumericIsamReader<'a> {
    dat: &'a [u8],
    n_keys: usize,
}

impl<'a> NumericIsamReader<'a> {
    pub fn parse(idx: &'a [u8], dat: &'a [u8]) -> Option<Self> {
        if idx.len() < 36 {
            return None;
        }
        let ver = read_be_u32(idx, 0);
        let typ = read_be_u32(idx, 4);
        if ver != 1 || typ != 0 {
            return None;
        }
        let n_keys = (read_be_u32(idx, 12) as usize).min(dat.len() / 8);
        Some(Self { dat, n_keys })
    }

    pub fn lookup_gi(&self, gi: u32) -> Option<u32> {
        let mut lo = 0usize;
        let mut hi = self.n_keys;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let cur = read_be_u32(self.dat, mid * 8);
            match cur.cmp(&gi) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Some(read_be_u32(self.dat, mid * 8 + 4)),
            }
        }
        None
    }
}

#[inline]
fn read_be_u32(b: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn memchr_nl(s: &[u8]) -> Option<usize> {
    s.iter().position(|&b| b == b'\n')
}

#[inline]
fn parse_ascii_u32(s: &[u8]) -> Option<u32> {
    if s.is_empty() {
        return None;
    }
    let mut v: u32 = 0;
    for &b in s {
        if !b.is_ascii_digit() {
            return None;
        }
        v = v.checked_mul(10)?.checked_add((b - b'0') as u32)?;
    }
    Some(v)
}
