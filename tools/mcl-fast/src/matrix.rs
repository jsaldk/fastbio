use crate::cli::MclConfig;
use crate::simd::inflate_norm_f32;
use crate::transform::TransformSpec;
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::os::unix::io::AsRawFd;

#[derive(Debug, Clone)]
pub struct CscMatrix {
    pub n: usize,
    pub col_ptr: Vec<usize>,
    pub row_idx: Vec<u32>,
    pub vals: Vec<f32>,
}

impl CscMatrix {
    pub fn empty(n: usize) -> Self {
        Self {
            n,
            col_ptr: vec![0; n + 1],
            row_idx: Vec::new(),
            vals: Vec::new(),
        }
    }

    #[inline]
    pub fn nnz(&self) -> usize {
        self.row_idx.len()
    }

    #[inline]
    pub fn col(&self, j: usize) -> (&[u32], &[f32]) {
        let s = self.col_ptr[j];
        let e = self.col_ptr[j + 1];
        (&self.row_idx[s..e], &self.vals[s..e])
    }

    pub fn write_mci(&self, path: &str) -> io::Result<()> {
        let file = File::create(path)?;
        let mut w = BufWriter::with_capacity(1 << 20, file);
        writeln!(w, "(mclheader")?;
        writeln!(w, "mcltype matrix")?;
        writeln!(w, "dimensions {}x{}", self.n, self.n)?;
        writeln!(w, ")")?;
        writeln!(w, "(mclmatrix")?;
        writeln!(w, "begin")?;
        for j in 0..self.n {
            let (rows, vals) = self.col(j);
            if rows.is_empty() {
                continue;
            }
            write!(w, "{}", j)?;
            for (&r, &v) in rows.iter().zip(vals.iter()) {
                write!(w, " {}:{:.7}", r, v)?;
            }
            writeln!(w, " $")?;
        }
        writeln!(w, ")")?;
        w.flush()
    }
}

pub struct LoadedGraph {
    pub matrix: CscMatrix,
    pub labels: Option<Vec<String>>,
}

/// Zero-copy read-only view of an input file (mmap when regular file, Vec fallback for stdin/pipe).
enum InputBuf {
    Mmap { ptr: *mut libc::c_void, len: usize },
    Owned(Vec<u8>),
}

unsafe impl Sync for InputBuf {}
unsafe impl Send for InputBuf {}

impl InputBuf {
    fn open(path: &str) -> io::Result<Self> {
        if path == "-" {
            let mut buf = Vec::new();
            io::stdin().read_to_end(&mut buf)?;
            return Ok(InputBuf::Owned(buf));
        }
        let file = File::open(path)?;
        let meta = file.metadata()?;
        let len = meta.len() as usize;
        if len == 0 {
            return Ok(InputBuf::Owned(Vec::new()));
        }
        if meta.is_file() {
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ,
                    libc::MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr != libc::MAP_FAILED {
                unsafe {
                    libc::madvise(ptr, len, libc::MADV_SEQUENTIAL);
                }
                return Ok(InputBuf::Mmap { ptr, len });
            }
        }
        let mut buf = Vec::with_capacity(len);
        let mut f = file;
        f.read_to_end(&mut buf)?;
        Ok(InputBuf::Owned(buf))
    }

    fn as_bytes(&self) -> &[u8] {
        match self {
            InputBuf::Mmap { ptr, len } => unsafe {
                std::slice::from_raw_parts(*ptr as *const u8, *len)
            },
            InputBuf::Owned(v) => v.as_slice(),
        }
    }
}

impl Drop for InputBuf {
    fn drop(&mut self) {
        if let InputBuf::Mmap { ptr, len } = *self {
            if len > 0 {
                unsafe {
                    libc::munmap(ptr, len);
                }
            }
        }
    }
}

/// Fast ASCII float parser for common decimal/scientific weights with exact stdlib fallback.
#[inline]
fn parse_f64_fast(bytes: &[u8]) -> Option<f64> {
    if bytes.is_empty() {
        return None;
    }
    let mut i = 0;
    let neg = if bytes[0] == b'-' {
        i = 1;
        true
    } else if bytes[0] == b'+' {
        i = 1;
        false
    } else {
        false
    };
    if i >= bytes.len() {
        return None;
    }

    let mut mant: u64 = 0;
    let mut digits: u32 = 0;
    let mut frac_digits: i32 = 0;
    let mut saw_dot = false;
    let mut saw_digit = false;

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_digit() {
            saw_digit = true;
            if digits < 18 {
                mant = mant * 10 + (b - b'0') as u64;
                digits += 1;
                if saw_dot {
                    frac_digits += 1;
                }
            } else {
                // Too many digits for exact u64 fast path; use exact stdlib parser.
                let s = std::str::from_utf8(bytes).ok()?;
                return s.parse::<f64>().ok();
            }
            i += 1;
        } else if b == b'.' && !saw_dot {
            saw_dot = true;
            i += 1;
        } else {
            break;
        }
    }

    if !saw_digit {
        let s = std::str::from_utf8(bytes).ok()?;
        return s.parse::<f64>().ok();
    }

    let mut exp: i32 = -frac_digits;
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        i += 1;
        let exp_neg = if i < bytes.len() && bytes[i] == b'-' {
            i += 1;
            true
        } else if i < bytes.len() && bytes[i] == b'+' {
            i += 1;
            false
        } else {
            false
        };
        let mut e_val: i32 = 0;
        let mut e_dig = false;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            e_dig = true;
            if e_val < 10_000 {
                e_val = e_val * 10 + (bytes[i] - b'0') as i32;
            }
            i += 1;
        }
        if !e_dig || i != bytes.len() {
            let s = std::str::from_utf8(bytes).ok()?;
            return s.parse::<f64>().ok();
        }
        exp += if exp_neg { -e_val } else { e_val };
    } else if i != bytes.len() {
        let s = std::str::from_utf8(bytes).ok()?;
        return s.parse::<f64>().ok();
    }

    if mant == 0 {
        return Some(if neg { -0.0 } else { 0.0 });
    }
    if (-22..=22).contains(&exp) {
        const POW10: [f64; 23] = [
            1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14,
            1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
        ];
        let v = if exp >= 0 {
            (mant as f64) * POW10[exp as usize]
        } else {
            (mant as f64) / POW10[(-exp) as usize]
        };
        Some(if neg { -v } else { v })
    } else {
        let s = std::str::from_utf8(bytes).ok()?;
        s.parse::<f64>().ok()
    }
}

#[inline]
fn fx_hash(bytes: &[u8]) -> u64 {
    const K: u64 = 0x517cc1b727220a95;
    let mut h: u64 = 0xcbf29ce484222325;
    let mut chunks = bytes.chunks_exact(8);
    for c in &mut chunks {
        let w = u64::from_ne_bytes(c.try_into().unwrap());
        h = (h.rotate_left(5) ^ w).wrapping_mul(K);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = [0u8; 8];
        tail[..rem.len()].copy_from_slice(rem);
        let w = u64::from_ne_bytes(tail);
        h = (h.rotate_left(5) ^ w).wrapping_mul(K);
    }
    h ^= bytes.len() as u64;
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h
}

/// Compact open-addressing byte-slice interner referencing the mmap buffer directly.
struct SliceInterner<'a> {
    slots: Vec<u32>,
    mask: usize,
    slices: Vec<&'a [u8]>,
    hashes: Vec<u64>,
}

impl<'a> SliceInterner<'a> {
    fn with_capacity(cap_hint: usize) -> Self {
        let cap = cap_hint.next_power_of_two().max(1024);
        Self {
            slots: vec![u32::MAX; cap],
            mask: cap - 1,
            slices: Vec::with_capacity(cap / 2),
            hashes: Vec::with_capacity(cap / 2),
        }
    }

    #[inline]
    fn grow(&mut self) {
        let new_cap = self.slots.len() * 2;
        let new_mask = new_cap - 1;
        let mut new_slots = vec![u32::MAX; new_cap];
        for (id, &h) in self.hashes.iter().enumerate() {
            let mut idx = (h as usize) & new_mask;
            while new_slots[idx] != u32::MAX {
                idx = (idx + 1) & new_mask;
            }
            new_slots[idx] = id as u32;
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }

    #[inline]
    fn intern(&mut self, s: &'a [u8]) -> u32 {
        let h = fx_hash(s);
        self.intern_with_hash(s, h)
    }

    #[inline]
    fn intern_with_hash(&mut self, s: &'a [u8], h: u64) -> u32 {
        if (self.slices.len() + 1) * 10 >= self.slots.len() * 7 {
            self.grow();
        }
        let mut idx = (h as usize) & self.mask;
        loop {
            let entry = self.slots[idx];
            if entry == u32::MAX {
                let id = self.slices.len() as u32;
                self.slots[idx] = id;
                self.slices.push(s);
                self.hashes.push(h);
                return id;
            }
            let e = entry as usize;
            if self.hashes[e] == h && self.slices[e] == s {
                return entry;
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

#[inline]
fn next_token<'a>(line: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
    let n = line.len();
    let mut p = *pos;
    while p < n && (line[p] == b' ' || line[p] == b'\t' || line[p] == b'\r') {
        p += 1;
    }
    if p >= n {
        *pos = p;
        return None;
    }
    let start = p;
    while p < n && line[p] != b' ' && line[p] != b'\t' && line[p] != b'\r' {
        p += 1;
    }
    *pos = p;
    Some(&line[start..p])
}

#[inline]
fn transform_abc_weight(
    w: f64,
    neg_log: bool,
    neg_log10: bool,
    abc_tf: Option<&TransformSpec>,
) -> Option<f32> {
    let mut val = w;
    if neg_log10 {
        val = if val <= 0.0 {
            f64::INFINITY
        } else {
            -val.log10()
        };
    } else if neg_log {
        val = if val <= 0.0 {
            f64::INFINITY
        } else {
            -val.ln()
        };
    }
    if let Some(tf) = abc_tf {
        val = tf.apply(val)?;
    }
    if !val.is_finite() {
        // Clamp un-capped infinities (e.g. -log10(0) without ceil) safely.
        val = if val.is_sign_positive() { 1.0e30 } else { return None };
    }
    Some(val as f32)
}

struct ChunkParsed<'a> {
    interner: SliceInterner<'a>,
    edges: Vec<(u32, u32, f32)>,
}

fn parse_abc_chunk<'a>(
    data: &'a [u8],
    neg_log: bool,
    neg_log10: bool,
    abc_tf: Option<&TransformSpec>,
) -> Result<ChunkParsed<'a>, String> {
    let est_edges = (data.len() / 24).max(16);
    let mut interner = SliceInterner::with_capacity((est_edges / 4).max(1024));
    let mut edges = Vec::with_capacity(est_edges);

    let mut pos = 0usize;
    let len = data.len();
    while pos < len {
        let line_start = pos;
        let line_end = match data[pos..].iter().position(|&b| b == b'\n') {
            Some(off) => {
                pos += off + 1;
                line_start + off
            }
            None => {
                pos = len;
                len
            }
        };
        let line = &data[line_start..line_end];
        let mut lp = 0usize;
        let Some(tok_a) = next_token(line, &mut lp) else {
            continue;
        };
        if tok_a.starts_with(b"#") {
            continue;
        }
        let Some(tok_b) = next_token(line, &mut lp) else {
            continue;
        };
        let raw_w = match next_token(line, &mut lp) {
            Some(tw) => parse_f64_fast(tw).ok_or_else(|| {
                format!(
                    "invalid weight '{}' in --abc input",
                    String::from_utf8_lossy(tw)
                )
            })?,
            None => 1.0,
        };
        let Some(w) = transform_abc_weight(raw_w, neg_log, neg_log10, abc_tf) else {
            continue;
        };
        let u = interner.intern(tok_a);
        let v = interner.intern(tok_b);
        edges.push((u, v, w));
    }

    Ok(ChunkParsed { interner, edges })
}

pub fn load_graph(cfg: &MclConfig) -> Result<LoadedGraph, String> {
    let abc_tf = match cfg.abc_tf {
        Some(ref s) => Some(TransformSpec::parse(s)?),
        None => None,
    };
    let tf = match cfg.tf {
        Some(ref s) => Some(TransformSpec::parse(s)?),
        None => None,
    };

    if cfg.abc_mode {
        load_abc(cfg, abc_tf.as_ref(), tf.as_ref())
    } else {
        load_mci(cfg, tf.as_ref())
    }
}

fn load_abc(
    cfg: &MclConfig,
    abc_tf: Option<&TransformSpec>,
    tf: Option<&TransformSpec>,
) -> Result<LoadedGraph, String> {
    let buf = InputBuf::open(&cfg.input)
        .map_err(|e| format!("failed to open '{}': {}", cfg.input, e))?;
    let bytes = buf.as_bytes();

    // Parallel chunking for inputs > 2 MiB while preserving exact first-appearance node IDs.
    let n_chunks = if cfg.threads > 1 && bytes.len() > (2 << 20) {
        cfg.threads.min(16)
    } else {
        1
    };

    let (n, labels, edges): (usize, Vec<String>, Vec<(u32, u32, f32)>) = if n_chunks == 1 {
        let parsed = parse_abc_chunk(bytes, cfg.abc_neg_log, cfg.abc_neg_log10, abc_tf)?;
        let n = parsed.interner.slices.len();
        let labels = parsed
            .interner
            .slices
            .iter()
            .map(|s| String::from_utf8_lossy(s).into_owned())
            .collect();
        (n, labels, parsed.edges)
    } else {
        let mut bounds = Vec::with_capacity(n_chunks + 1);
        bounds.push(0usize);
        for c in 1..n_chunks {
            let mut p = (bytes.len() * c) / n_chunks;
            while p < bytes.len() && bytes[p] != b'\n' {
                p += 1;
            }
            if p < bytes.len() {
                p += 1;
            }
            if p > *bounds.last().unwrap() {
                bounds.push(p);
            }
        }
        if *bounds.last().unwrap() < bytes.len() {
            bounds.push(bytes.len());
        }
        let slices: Vec<&[u8]> = bounds.windows(2).map(|w| &bytes[w[0]..w[1]]).collect();

        let chunks: Result<Vec<ChunkParsed<'_>>, String> = slices
            .par_iter()
            .map(|sl| parse_abc_chunk(sl, cfg.abc_neg_log, cfg.abc_neg_log10, abc_tf))
            .collect();
        let chunks = chunks?;

        // Merge local interners sequentially in chunk order -> exact first-appearance global IDs.
        let total_local_nodes: usize = chunks.iter().map(|c| c.interner.slices.len()).sum();
        let mut global = SliceInterner::with_capacity(total_local_nodes.clamp(1024, 1 << 20));
        let mut remaps: Vec<Vec<u32>> = Vec::with_capacity(chunks.len());
        for ch in &chunks {
            let mut map = Vec::with_capacity(ch.interner.slices.len());
            for (&s, &h) in ch.interner.slices.iter().zip(ch.interner.hashes.iter()) {
                map.push(global.intern_with_hash(s, h));
            }
            remaps.push(map);
        }

        let n = global.slices.len();
        let labels: Vec<String> = global
            .slices
            .par_iter()
            .map(|s| String::from_utf8_lossy(s).into_owned())
            .collect();

        // Parallel per-chunk degree counting & direct parallel scatter into CSC without an
        // intermediate global edge copy.
        let deg_chunks: Vec<Vec<u32>> = chunks
            .par_iter()
            .zip(remaps.par_iter())
            .map(|(ch, map)| {
                let mut d = vec![0u32; n];
                for &(u, v, _) in &ch.edges {
                    let gu = map[u as usize] as usize;
                    let gv = map[v as usize] as usize;
                    d[gu] += 1;
                    if gu != gv {
                        d[gv] += 1;
                    }
                }
                d
            })
            .collect();

        let n_ch = chunks.len();
        let mut col_ptr = vec![0usize; n + 1];
        let mut chunk_offs: Vec<Vec<usize>> = (0..n_ch).map(|_| vec![0usize; n]).collect();
        let mut running = 0usize;
        for j in 0..n {
            col_ptr[j] = running;
            for c in 0..n_ch {
                chunk_offs[c][j] = running;
                running += deg_chunks[c][j] as usize;
            }
        }
        col_ptr[n] = running;
        drop(deg_chunks);

        #[allow(clippy::uninit_vec)]
        let mut raw_pairs: Vec<(u32, f32)> = {
            let mut v = Vec::with_capacity(running);
            unsafe { v.set_len(running); }
            v
        };
        let raw_ptr = raw_pairs.as_mut_ptr() as usize;

        chunks
            .par_iter()
            .zip(remaps.par_iter())
            .zip(chunk_offs.into_par_iter())
            .for_each(|((ch, map), mut cursor)| {
                let rp = raw_ptr as *mut (u32, f32);
                for &(u, v, w) in &ch.edges {
                    let gu = map[u as usize];
                    let gv = map[v as usize];
                    let p1 = cursor[gu as usize];
                    cursor[gu as usize] = p1 + 1;
                    unsafe {
                        *rp.add(p1) = (gv, w);
                    }
                    if gu != gv {
                        let p2 = cursor[gv as usize];
                        cursor[gv as usize] = p2 + 1;
                        unsafe {
                            *rp.add(p2) = (gu, w);
                        }
                    }
                }
            });

        let matrix = finish_undirected_csc(n, col_ptr, raw_pairs, tf);
        return Ok(LoadedGraph {
            matrix,
            labels: Some(labels),
        });
    };

    let matrix = assemble_undirected_csc(n, &edges, tf);
    Ok(LoadedGraph {
        matrix,
        labels: Some(labels),
    })
}

/// Build symmetric CSC matrix from undirected edge list, deduplicating parallel/reverse edges by max weight.
fn assemble_undirected_csc(
    n: usize,
    edges: &[(u32, u32, f32)],
    tf: Option<&TransformSpec>,
) -> CscMatrix {
    if n == 0 {
        return CscMatrix::empty(0);
    }

    let mut deg = vec![0usize; n];
    for &(u, v, _) in edges {
        deg[u as usize] += 1;
        if u != v {
            deg[v as usize] += 1;
        }
    }

    let mut col_ptr = vec![0usize; n + 1];
    for j in 0..n {
        col_ptr[j + 1] = col_ptr[j] + deg[j];
    }
    let raw_nnz = col_ptr[n];

    #[allow(clippy::uninit_vec)]
    let mut raw_pairs: Vec<(u32, f32)> = {
        let mut v = Vec::with_capacity(raw_nnz);
        unsafe { v.set_len(raw_nnz); }
        v
    };
    let mut cursor = col_ptr[..n].to_vec();
    for &(u, v, w) in edges {
        let p1 = cursor[u as usize];
        raw_pairs[p1] = (v, w);
        cursor[u as usize] = p1 + 1;
        if u != v {
            let p2 = cursor[v as usize];
            raw_pairs[p2] = (u, w);
            cursor[v as usize] = p2 + 1;
        }
    }

    finish_undirected_csc(n, col_ptr, raw_pairs, tf)
}

fn finish_undirected_csc(
    n: usize,
    col_ptr: Vec<usize>,
    mut raw_pairs: Vec<(u32, f32)>,
    tf: Option<&TransformSpec>,
) -> CscMatrix {
    if n == 0 {
        return CscMatrix::empty(0);
    }

    // Sort & deduplicate (max weight) each column in parallel, apply -tf if requested.
    let mut col_slices: Vec<&mut [(u32, f32)]> = Vec::with_capacity(n);
    let mut rem = raw_pairs.as_mut_slice();
    for j in 0..n {
        let len = col_ptr[j + 1] - col_ptr[j];
        let (head, tail) = rem.split_at_mut(len);
        col_slices.push(head);
        rem = tail;
    }

    let knn = tf.and_then(|t| t.knn);
    let dedup_lens: Vec<usize> = col_slices
        .par_iter_mut()
        .map(|sl| {
            if sl.is_empty() {
                return 0;
            }
            if sl.len() > 1 {
                sl.sort_unstable_by_key(|&(r, _)| r);
            }
            // Deduplicate by max weight
            let mut wpos = 0usize;
            for i in 0..sl.len() {
                let (r, val) = sl[i];
                if wpos > 0 && sl[wpos - 1].0 == r {
                    if val > sl[wpos - 1].1 {
                        sl[wpos - 1].1 = val;
                    }
                } else {
                    sl[wpos] = (r, val);
                    wpos += 1;
                }
            }
            // Apply -tf value ops if present
            if let Some(t) = tf {
                if !t.ops.is_empty() {
                    let mut out = 0usize;
                    for i in 0..wpos {
                        let (r, v) = sl[i];
                        if let Some(nv) = t.apply(v as f64) {
                            if nv != 0.0 && nv.is_finite() {
                                sl[out] = (r, nv as f32);
                                out += 1;
                            }
                        }
                    }
                    wpos = out;
                }
            }
            if let Some(k) = knn {
                if wpos > k {
                    let slice = &mut sl[..wpos];
                    slice.select_nth_unstable_by(k, |a, b| {
                        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                    });
                    slice[..k].sort_unstable_by_key(|&(r, _)| r);
                    wpos = k;
                }
            }
            wpos
        })
        .collect();

    // Compact into final SoA CSC arrays in parallel without zero-fill overhead.
    let mut new_ptr = vec![0usize; n + 1];
    for j in 0..n {
        new_ptr[j + 1] = new_ptr[j] + dedup_lens[j];
    }
    let total_nnz = new_ptr[n];
    let mut row_idx: Vec<u32> = Vec::with_capacity(total_nnz);
    let mut vals: Vec<f32> = Vec::with_capacity(total_nnz);
    unsafe {
        row_idx.set_len(total_nnz);
        vals.set_len(total_nnz);
    }

    let r_ptr = row_idx.as_mut_ptr() as usize;
    let v_ptr = vals.as_mut_ptr() as usize;
    col_slices.par_iter().enumerate().for_each(|(j, sl)| {
        let len = dedup_lens[j];
        if len == 0 {
            return;
        }
        let dst = new_ptr[j];
        unsafe {
            let rp = (r_ptr as *mut u32).add(dst);
            let vp = (v_ptr as *mut f32).add(dst);
            for (k, &(r, v)) in sl[..len].iter().enumerate() {
                *rp.add(k) = r;
                *vp.add(k) = v;
            }
        }
    });

    CscMatrix {
        n,
        col_ptr: new_ptr,
        row_idx,
        vals,
    }
}

fn load_tab_file(path: &str, n: usize) -> Result<Vec<String>, String> {
    let content = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read -use-tab '{}': {}", path, e))?;
    let mut map: HashMap<usize, String> = HashMap::with_capacity(n);
    let mut max_id = n;
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(id_s) = parts.next() else { continue };
        let Some(lbl) = parts.next() else { continue };
        let id: usize = id_s
            .parse()
            .map_err(|_| format!("invalid node id '{}' in tab file '{}'", id_s, path))?;
        if id + 1 > max_id {
            max_id = id + 1;
        }
        map.insert(id, lbl.to_string());
    }
    let mut labels = Vec::with_capacity(max_id);
    for i in 0..max_id {
        labels.push(map.remove(&i).unwrap_or_else(|| i.to_string()));
    }
    Ok(labels)
}

fn load_mci(cfg: &MclConfig, tf: Option<&TransformSpec>) -> Result<LoadedGraph, String> {
    let buf = InputBuf::open(&cfg.input)
        .map_err(|e| format!("failed to open '{}': {}", cfg.input, e))?;
    let text = std::str::from_utf8(buf.as_bytes())
        .map_err(|_| format!("non-UTF-8 native .mci file '{}'", cfg.input))?;

    let mut n_rows = 0usize;
    let mut n_cols = 0usize;
    let mut in_matrix = false;
    let mut cur_col: Option<usize> = None;
    let mut cols: Vec<Vec<(u32, f32)>> = Vec::new();

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if !in_matrix {
            if let Some(rest) = trimmed.strip_prefix("dimensions") {
                let dim_tok = rest.trim();
                if let Some((rs, cs)) = dim_tok.split_once('x') {
                    n_rows = rs.trim().parse().map_err(|_| "invalid .mci dimensions")?;
                    n_cols = cs.trim().parse().map_err(|_| "invalid .mci dimensions")?;
                }
            } else if trimmed == "begin" {
                let n = n_rows.max(n_cols);
                cols = vec![Vec::new(); n];
                in_matrix = true;
            }
            continue;
        }
        if trimmed == ")" {
            break;
        }
        for tok in trimmed.split_whitespace() {
            if tok == "$" {
                cur_col = None;
                continue;
            }
            if let Some(c) = cur_col {
                let (r_str, v_str) = match tok.split_once(':') {
                    Some((r, v)) => (r, Some(v)),
                    None => (tok, None),
                };
                let r: u32 = r_str
                    .parse()
                    .map_err(|_| format!("invalid row id '{}' in .mci", r_str))?;
                let mut v: f64 = match v_str {
                    Some(vs) => vs
                        .parse()
                        .map_err(|_| format!("invalid value '{}' in .mci", vs))?,
                    None => 1.0,
                };
                if let Some(t) = tf {
                    match t.apply(v) {
                        Some(nv) if nv != 0.0 && nv.is_finite() => v = nv,
                        _ => continue,
                    }
                }
                if (r as usize) >= cols.len() {
                    cols.resize_with(r as usize + 1, Vec::new);
                }
                cols[c].push((r, v as f32));
            } else {
                let c: usize = tok
                    .parse()
                    .map_err(|_| format!("invalid column id '{}' in .mci", tok))?;
                if c >= cols.len() {
                    cols.resize_with(c + 1, Vec::new);
                }
                cur_col = Some(c);
            }
        }
    }

    let n = cols.len();
    let mut col_ptr = vec![0usize; n + 1];
    let mut row_idx = Vec::new();
    let mut vals = Vec::new();
    for (j, col) in cols.iter_mut().enumerate() {
        col.sort_unstable_by_key(|&(r, _)| r);
        // Deduplicate if repeated
        let mut w = 0usize;
        for i in 0..col.len() {
            if w > 0 && col[w - 1].0 == col[i].0 {
                col[w - 1].1 = col[w - 1].1.max(col[i].1);
            } else {
                col[w] = col[i];
                w += 1;
            }
        }
        col.truncate(w);
        for &(r, v) in col.iter() {
            row_idx.push(r);
            vals.push(v);
        }
        col_ptr[j + 1] = row_idx.len();
    }

    let labels = match cfg.use_tab {
        Some(ref tab_path) => Some(load_tab_file(tab_path, n)?),
        None => None,
    };

    Ok(LoadedGraph {
        matrix: CscMatrix {
            n,
            col_ptr,
            row_idx,
            vals,
        },
        labels,
    })
}

/// Apply loop addition (-discard-loops, --sum-loops, -c), pre-inflation (-pi),
/// and return the prepared column-stochastic matrix (and optionally write -write-graphx).
pub fn prepare_stochastic_matrix(raw: &CscMatrix, cfg: &MclConfig) -> Result<CscMatrix, String> {
    let n = raw.n;
    if n == 0 {
        return Ok(CscMatrix::empty(0));
    }

    let need_graphx = cfg.write_graphx.is_some();
    let normalize_inline = cfg.pre_inflation.is_none() && !need_graphx;

    // Build transformed (and, when -write-graphx is unused, directly normalized) columns in parallel.
    let cols_data: Vec<(Vec<u32>, Vec<f32>)> = (0..n)
        .into_par_iter()
        .map(|j| {
            let (rows, vals) = raw.col(j);
            let mut out_r = Vec::with_capacity(rows.len() + 1);
            let mut out_v = Vec::with_capacity(vals.len() + 1);

            if cfg.discard_loops {
                let mut max_off: f32 = 0.0;
                let mut sum_off: f64 = 0.0;
                let mut has_off = false;
                for (&r, &v) in rows.iter().zip(vals.iter()) {
                    if r as usize != j {
                        has_off = true;
                        if v > max_off {
                            max_off = v;
                        }
                        sum_off += v as f64;
                    }
                }
                let base_loop = if !has_off {
                    1.0f32
                } else if cfg.sum_loops {
                    sum_off as f32
                } else {
                    max_off
                };
                let loop_w = base_loop * cfg.center;

                let mut inserted = false;
                for (&r, &v) in rows.iter().zip(vals.iter()) {
                    if r as usize == j {
                        continue;
                    }
                    if !inserted && (r as usize) > j {
                        if loop_w != 0.0 {
                            out_r.push(j as u32);
                            out_v.push(loop_w);
                        }
                        inserted = true;
                    }
                    out_r.push(r);
                    out_v.push(v);
                }
                if !inserted && loop_w != 0.0 {
                    out_r.push(j as u32);
                    out_v.push(loop_w);
                }
            } else {
                for (&r, &v) in rows.iter().zip(vals.iter()) {
                    let nv = if r as usize == j { v * cfg.center } else { v };
                    out_r.push(r);
                    out_v.push(nv);
                }
            }

            if let Some(pi) = cfg.pre_inflation {
                let mut w = 0usize;
                for i in 0..out_v.len() {
                    if out_v[i] > 0.0 {
                        out_r[w] = out_r[i];
                        out_v[w] = out_v[i];
                        w += 1;
                    }
                }
                out_r.truncate(w);
                out_v.truncate(w);
                if out_v.is_empty() {
                    out_r.push(j as u32);
                    out_v.push(1.0);
                } else {
                    let _ = inflate_norm_f32(&mut out_v, pi);
                }
            } else if normalize_inline {
                let mut w = 0usize;
                let mut sum = 0.0f64;
                for i in 0..out_v.len() {
                    let v = out_v[i];
                    if v > 0.0 {
                        out_r[w] = out_r[i];
                        out_v[w] = v;
                        sum += v as f64;
                        w += 1;
                    }
                }
                if sum <= 0.0 || w == 0 {
                    out_r.clear();
                    out_v.clear();
                    out_r.push(j as u32);
                    out_v.push(1.0);
                } else {
                    let inv = (1.0 / sum) as f32;
                    let mut w2 = 0usize;
                    for i in 0..w {
                        let nv = out_v[i] * inv;
                        if nv >= 1.0e-15 {
                            out_r[w2] = out_r[i];
                            out_v[w2] = nv;
                            w2 += 1;
                        }
                    }
                    if w2 == 0 {
                        out_r.clear();
                        out_v.clear();
                        out_r.push(j as u32);
                        out_v.push(1.0);
                    } else {
                        out_r.truncate(w2);
                        out_v.truncate(w2);
                    }
                }
            }

            (out_r, out_v)
        })
        .collect();

    let mut col_ptr = vec![0usize; n + 1];
    for j in 0..n {
        col_ptr[j + 1] = col_ptr[j] + cols_data[j].0.len();
    }
    let total_nnz = col_ptr[n];
    let mut row_idx: Vec<u32> = Vec::with_capacity(total_nnz);
    let mut vals: Vec<f32> = Vec::with_capacity(total_nnz);
    unsafe {
        row_idx.set_len(total_nnz);
        vals.set_len(total_nnz);
    }
    let r_ptr = row_idx.as_mut_ptr() as usize;
    let v_ptr = vals.as_mut_ptr() as usize;
    cols_data.par_iter().enumerate().for_each(|(j, (rs, vs))| {
        if rs.is_empty() {
            return;
        }
        let dst = col_ptr[j];
        unsafe {
            std::ptr::copy_nonoverlapping(rs.as_ptr(), (r_ptr as *mut u32).add(dst), rs.len());
            std::ptr::copy_nonoverlapping(vs.as_ptr(), (v_ptr as *mut f32).add(dst), vs.len());
        }
    });

    let mut m = CscMatrix {
        n,
        col_ptr,
        row_idx,
        vals,
    };

    if let Some(ref gx) = cfg.write_graphx {
        m.write_mci(gx)
            .map_err(|e| format!("failed to write -write-graphx '{}': {}", gx, e))?;
    }

    if cfg.pre_inflation.is_none() && need_graphx {
        let norm_cols: Vec<(Vec<u32>, Vec<f32>)> = (0..n)
            .into_par_iter()
            .map(|j| {
                let (rows, vs) = m.col(j);
                let mut out_r = Vec::with_capacity(rows.len());
                let mut out_v = Vec::with_capacity(vs.len());
                let mut sum = 0.0f64;
                for (&r, &v) in rows.iter().zip(vs.iter()) {
                    if v > 0.0 {
                        out_r.push(r);
                        out_v.push(v);
                        sum += v as f64;
                    }
                }
                if sum <= 0.0 || out_v.is_empty() {
                    out_r.clear();
                    out_v.clear();
                    out_r.push(j as u32);
                    out_v.push(1.0);
                } else {
                    let inv = (1.0 / sum) as f32;
                    let mut w = 0usize;
                    for i in 0..out_v.len() {
                        let nv = out_v[i] * inv;
                        if nv >= 1.0e-15 {
                            out_r[w] = out_r[i];
                            out_v[w] = nv;
                            w += 1;
                        }
                    }
                    if w == 0 {
                        out_r.clear();
                        out_v.clear();
                        out_r.push(j as u32);
                        out_v.push(1.0);
                    } else {
                        out_r.truncate(w);
                        out_v.truncate(w);
                    }
                }
                (out_r, out_v)
            })
            .collect();

        let mut new_ptr = vec![0usize; n + 1];
        for j in 0..n {
            new_ptr[j + 1] = new_ptr[j] + norm_cols[j].0.len();
        }
        let mut new_r = Vec::with_capacity(new_ptr[n]);
        let mut new_v = Vec::with_capacity(new_ptr[n]);
        for (rs, vs) in norm_cols {
            new_r.extend_from_slice(&rs);
            new_v.extend_from_slice(&vs);
        }
        m = CscMatrix {
            n,
            col_ptr: new_ptr,
            row_idx: new_r,
            vals: new_v,
        };
    }

    Ok(m)
}
