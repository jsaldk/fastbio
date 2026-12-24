//! NCBI BLASTDB v4 String ISAM (`.psi`/`.psd`, `.nsi`/`.nsd`, `.phi`/`.phd`, `.nhi`/`.nhd`),
//! Numeric ISAM (`.pni`/`.pnd`, `.nni`/`.nnd`), and OID-to-GI (`.pog`/`.nog`) builders and readers.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

const STRING_ISAM_PAGE_SIZE: usize = 64;
const STRING_ISAM_MAX_LINE: u32 = 4096;
const NUMERIC_ISAM_PAGE_SIZE: usize = 256;

/// Write exact BLAST4 String ISAM pair (`idx_path` = `.psi`/`.nsi`/`.phi`/`.nhi`,
/// `dat_path` = `.psd`/`.nsd`/`.phd`/`.nhd`).
/// `entries` must contain `(lowercased_key_bytes, oid)`; this function sorts and deduplicates them.
pub fn write_string_isam(
    idx_path: &Path,
    dat_path: &Path,
    mut entries: Vec<(Vec<u8>, u32)>,
    threads: usize,
) -> io::Result<()> {
    parallel_sort_entries(&mut entries, threads);
    entries.dedup();

    let n_keys = entries.len();
    let n_pages = if n_keys == 0 {
        0
    } else {
        (n_keys + STRING_ISAM_PAGE_SIZE - 1) / STRING_ISAM_PAGE_SIZE
    };

    // Build .psd data buffer and record page byte offsets + page boundary keys
    let est_dat: usize = entries.iter().map(|(k, _)| k.len() + 10).sum();
    let mut dat = Vec::with_capacity(est_dat);
    let mut page_offs: Vec<u32> = Vec::with_capacity(n_pages + 1);
    let mut page_keys: Vec<Vec<u8>> = Vec::with_capacity(n_pages);

    let mut num_buf = [0u8; 16];
    for (idx, (key, oid)) in entries.iter().enumerate() {
        let oid_bytes = format_u32(*oid, &mut num_buf);
        if idx % STRING_ISAM_PAGE_SIZE == 0 {
            page_offs.push(dat.len() as u32);
            let mut pk = Vec::with_capacity(key.len() + 1 + oid_bytes.len() + 1);
            pk.extend_from_slice(key);
            pk.push(0x02);
            pk.extend_from_slice(oid_bytes);
            pk.push(0x00);
            page_keys.push(pk);
        }
        dat.extend_from_slice(key);
        dat.push(0x02);
        dat.extend_from_slice(oid_bytes);
        dat.push(b'\n');
    }
    page_offs.push(dat.len() as u32);

    // Build .psi index buffer
    // Header: 9 BE u32s = 36 bytes
    // page_offs: (n_pages + 1) BE u32s
    // key_offs: (n_pages + 1) BE u32s
    // strings: concatenated NUL-terminated page_keys
    let header_and_tables = 36 + 4 * (n_pages + 1) * 2;
    let total_key_bytes: usize = page_keys.iter().map(|k| k.len()).sum();
    let mut idx_buf = Vec::with_capacity(header_and_tables + total_key_bytes);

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
    let mut cur_key_off = header_and_tables as u32;
    for pk in &page_keys {
        idx_buf.extend_from_slice(&cur_key_off.to_be_bytes());
        cur_key_off += pk.len() as u32;
    }
    idx_buf.extend_from_slice(&cur_key_off.to_be_bytes());
    for pk in &page_keys {
        idx_buf.extend_from_slice(pk);
    }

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
    let n_pages = (n_keys + NUMERIC_ISAM_PAGE_SIZE - 1) / NUMERIC_ISAM_PAGE_SIZE;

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
fn format_u32<'a>(mut v: u32, buf: &'a mut [u8; 16]) -> &'a [u8] {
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

fn parallel_sort_entries(entries: &mut Vec<(Vec<u8>, u32)>, threads: usize) {
    let t = threads.max(1).min(16);
    if t <= 1 || entries.len() < 4096 {
        entries.sort_unstable();
        return;
    }
    // 256-way radix partition by first byte of key -> sort each bucket in parallel!
    let mut buckets: Vec<Vec<(Vec<u8>, u32)>> = (0..256).map(|_| Vec::new()).collect();
    for item in entries.drain(..) {
        let b = item.0.first().copied().unwrap_or(0) as usize;
        buckets[b].push(item);
    }
    let non_empty: Vec<usize> = (0..256).filter(|&i| !buckets[i].is_empty()).collect();
    let chunk = (non_empty.len() + t - 1) / t;

    // Sort buckets in parallel via std::thread::scope
    let mut wrapped: Vec<(usize, Vec<(Vec<u8>, u32)>)> = buckets
        .into_iter()
        .enumerate()
        .filter(|(_, v)| !v.is_empty())
        .collect();
    let wlen = wrapped.len();
    let wchunk = (wlen + t - 1) / t.max(1);
    let _ = chunk;
    std::thread::scope(|s| {
        for slice in wrapped.chunks_mut(wchunk.max(1)) {
            s.spawn(move || {
                for (_, v) in slice.iter_mut() {
                    v.sort_unstable();
                }
            });
        }
    });
    for (_, mut v) in wrapped {
        entries.append(&mut v);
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
        if b < b'0' || b > b'9' {
            return None;
        }
        v = v.checked_mul(10)?.checked_add((b - b'0') as u32)?;
    }
    Some(v)
}
