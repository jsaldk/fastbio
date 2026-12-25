// Copyright (c) 2026 jsaldk
// Licensed under GPL-3.0-or-later

use memchr::memchr;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::fs::File;
use std::io::{self, Read};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::Path;

const DENSE_LIMIT: usize = 8_000_000;

pub struct Taxonomy {
    dense_parent: Vec<u32>,
    dense_depth: Vec<u16>,
    sparse_parent: FxHashMap<u64, u64>,
    sparse_depth: FxHashMap<u64, u32>,
    use_dense: bool,
}

/// Stream-process lines from a `Read` source in 2 MiB chunks using SIMD `memchr(b'\n')`.
fn for_each_line_stream<R: Read, F: FnMut(&[u8])>(
    reader: &mut R,
    err_ctx: &Path,
    mut cb: F,
) -> Result<(), String> {
    let mut buf = vec![0u8; 2 * 1024 * 1024];
    let mut filled = 0usize;
    let mut eof = false;

    loop {
        if !eof {
            loop {
                match reader.read(&mut buf[filled..]) {
                    Ok(0) => {
                        eof = true;
                        break;
                    }
                    Ok(n) => {
                        filled += n;
                        if filled == buf.len() {
                            break;
                        }
                    }
                    Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(format!("Error reading {}: {}", err_ctx.display(), e)),
                }
            }
        }
        if filled == 0 {
            break;
        }

        let mut pos = 0usize;
        while pos < filled {
            let line_end = match memchr(b'\n', &buf[pos..filled]) {
                Some(off) => pos + off,
                None => {
                    if eof {
                        filled
                    } else {
                        break;
                    }
                }
            };
            let mut end = line_end;
            if end > pos && buf[end - 1] == b'\r' {
                end -= 1;
            }
            cb(&buf[pos..end]);
            pos = if line_end < filled { line_end + 1 } else { filled };
        }

        let rem = filled - pos;
        if rem > 0 {
            if pos == 0 {
                let nl = buf.len() * 2;
                buf.resize(nl, 0);
            } else {
                buf.copy_within(pos..filled, 0);
                filled = rem;
            }
        } else {
            filled = 0;
        }
        if eof && filled == 0 {
            break;
        }
    }
    Ok(())
}

#[cfg(unix)]
fn read_exact_at_chunk(file: &File, mut off: u64, dst: &mut [u8]) -> io::Result<usize> {
    let mut total = 0usize;
    while total < dst.len() {
        match file.read_at(&mut dst[total..], off) {
            Ok(0) => break,
            Ok(n) => {
                total += n;
                off += n as u64;
            }
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(total)
}

#[cfg(unix)]
fn parse_nodes_file_range(
    file: &File,
    start: u64,
    end: u64,
) -> Result<(Vec<(u64, u64)>, u64), String> {
    let mut pairs = Vec::with_capacity(((end - start) as usize / 64).max(64));
    let mut max_id = 0u64;
    let mut buf = vec![0u8; 2 * 1024 * 1024];
    let mut cur = start;
    let mut filled = 0usize;
    let mut skip_first = start > 0;
    let mut eof = false;

    while !eof || filled > 0 {
        if !eof && cur < end {
            let want = ((end - cur) as usize).min(buf.len() - filled);
            if want > 0 {
                let n = read_exact_at_chunk(file, cur, &mut buf[filled..filled + want])
                    .map_err(|e| format!("Error reading nodes.dmp: {}", e))?;
                cur += n as u64;
                filled += n;
                if n == 0 {
                    eof = true;
                }
            }
        }
        if cur >= end {
            eof = true;
        }

        let mut pos = 0usize;
        if skip_first {
            if let Some(off) = memchr(b'\n', &buf[..filled]) {
                pos = off + 1;
                skip_first = false;
            } else {
                filled = 0;
                continue;
            }
        }

        while pos < filled {
            let line_end = match memchr(b'\n', &buf[pos..filled]) {
                Some(off) => pos + off,
                None => {
                    if eof {
                        filled
                    } else {
                        break;
                    }
                }
            };
            let mut lend = line_end;
            if lend > pos && buf[lend - 1] == b'\r' {
                lend -= 1;
            }
            let line = &buf[pos..lend];
            if !line.is_empty() {
                if let Some((node, parent)) = parse_node_parent(line) {
                    if node > max_id {
                        max_id = node;
                    }
                    if parent > max_id {
                        max_id = parent;
                    }
                    pairs.push((node, parent));
                } else {
                    eprintln!(
                        "Found bad number in line: {}",
                        String::from_utf8_lossy(line)
                    );
                }
            }
            pos = if line_end < filled { line_end + 1 } else { filled };
        }

        let rem = filled - pos;
        if rem > 0 {
            if pos == 0 {
                let nl = buf.len() * 2;
                buf.resize(nl, 0);
            } else {
                buf.copy_within(pos..filled, 0);
                filled = rem;
            }
        } else {
            filled = 0;
        }
    }
    Ok((pairs, max_id))
}

impl Taxonomy {
    pub fn load_nodes(path: &Path) -> Result<Self, String> {
        Self::load_nodes_with_threads(path, 1)
    }

    pub fn load_nodes_with_threads(path: &Path, num_threads: usize) -> Result<Self, String> {
        let mut file = File::open(path)
            .map_err(|e| format!("Error: Could not open file {}: {}", path.display(), e))?;
        let file_len = file.metadata().map(|m| m.len()).unwrap_or(0);

        // Low-RSS parallel path via pread chunks (zero whole-file 117 MiB allocation!)
        #[cfg(unix)]
        if num_threads > 1 && file_len >= 8 * 1024 * 1024 {
            let nt = num_threads.clamp(2, 8);
            let mut bounds = Vec::with_capacity(nt + 1);
            bounds.push(0u64);
            let mut probe = [0u8; 4096];
            for i in 1..nt {
                let approx = file_len * (i as u64) / (nt as u64);
                let n = read_exact_at_chunk(&file, approx, &mut probe)
                    .map_err(|e| format!("Error reading {}: {}", path.display(), e))?;
                let next_nl = memchr(b'\n', &probe[..n])
                    .map(|off| approx + off as u64 + 1)
                    .unwrap_or(approx);
                if next_nl > *bounds.last().unwrap() && next_nl < file_len {
                    bounds.push(next_nl);
                }
            }
            bounds.push(file_len);

            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(nt)
                .build()
                .map_err(|e| format!("Taxonomy thread pool error: {}", e))?;
            type NodeChunk = (Vec<(u64, u64)>, u64);
            let results: Result<Vec<NodeChunk>, String> = pool.install(|| {
                bounds
                    .windows(2)
                    .collect::<Vec<_>>()
                    .into_par_iter()
                    .map(|w| parse_nodes_file_range(&file, w[0], w[1]))
                    .collect()
            });
            let results = results?;
            let mut max_id = 0u64;
            for &(_, lm) in &results {
                if lm > max_id {
                    max_id = lm;
                }
            }
            return Ok(Self::build_from_chunks(&results, max_id));
        }

        // Low-RSS single-threaded streaming directly into dense_parent (no whole-file buffer!)
        let mut dense_parent: Vec<u32> = Vec::with_capacity(2_600_000);
        let mut sparse_pairs: Vec<(u64, u64)> = Vec::new();
        let mut overflow = false;

        for_each_line_stream(&mut file, path, |line| {
            if line.is_empty() {
                return;
            }
            if let Some((node, parent)) = parse_node_parent(line) {
                if !overflow && (node as usize) < DENSE_LIMIT && (parent as usize) < DENSE_LIMIT {
                    let need = (node.max(parent) as usize) + 1;
                    if need > dense_parent.len() {
                        dense_parent.resize(need, u32::MAX);
                    }
                    if dense_parent[node as usize] == u32::MAX {
                        dense_parent[node as usize] = parent as u32;
                    }
                } else {
                    if !overflow {
                        overflow = true;
                        for (idx, &p) in dense_parent.iter().enumerate() {
                            if p != u32::MAX {
                                sparse_pairs.push((idx as u64, p as u64));
                            }
                        }
                        dense_parent.clear();
                        dense_parent.shrink_to_fit();
                    }
                    sparse_pairs.push((node, parent));
                }
            } else {
                eprintln!(
                    "Found bad number in line: {}",
                    String::from_utf8_lossy(line)
                );
            }
        })?;

        if !overflow {
            let dense_depth = compute_dense_depths(&dense_parent);
            Ok(Self {
                dense_parent,
                dense_depth,
                sparse_parent: FxHashMap::default(),
                sparse_depth: FxHashMap::default(),
                use_dense: true,
            })
        } else {
            Ok(Self::build_sparse(&sparse_pairs))
        }
    }

    fn build_from_chunks(chunks: &[(Vec<(u64, u64)>, u64)], max_id: u64) -> Self {
        if (max_id as usize) < DENSE_LIMIT {
            let sz = (max_id as usize) + 1;
            let mut dense_parent = vec![u32::MAX; sz];
            for (chunk, _) in chunks {
                for &(node, parent) in chunk {
                    if dense_parent[node as usize] == u32::MAX {
                        dense_parent[node as usize] = parent as u32;
                    }
                }
            }
            let dense_depth = compute_dense_depths(&dense_parent);
            Self {
                dense_parent,
                dense_depth,
                sparse_parent: FxHashMap::default(),
                sparse_depth: FxHashMap::default(),
                use_dense: true,
            }
        } else {
            let mut all = Vec::new();
            for (c, _) in chunks {
                all.extend_from_slice(c);
            }
            Self::build_sparse(&all)
        }
    }

    fn build_sparse(pairs: &[(u64, u64)]) -> Self {
        let mut sparse_parent: FxHashMap<u64, u64> =
            FxHashMap::with_capacity_and_hasher(pairs.len(), Default::default());
        for &(node, parent) in pairs {
            sparse_parent.entry(node).or_insert(parent);
        }
        let mut sparse_depth: FxHashMap<u64, u32> =
            FxHashMap::with_capacity_and_hasher(pairs.len(), Default::default());
        for &(node, _) in pairs {
            if sparse_depth.contains_key(&node) {
                continue;
            }
            let mut depth = 1u32;
            let mut cur = node;
            let mut guard = 0usize;
            while let Some(&p) = sparse_parent.get(&cur) {
                if p == cur || guard > 1024 {
                    break;
                }
                depth += 1;
                cur = p;
                guard += 1;
            }
            sparse_depth.insert(node, depth);
        }
        Self {
            dense_parent: Vec::new(),
            dense_depth: Vec::new(),
            sparse_parent,
            sparse_depth,
            use_dense: false,
        }
    }

    #[inline]
    pub fn parent_of(&self, id: u64) -> Option<u64> {
        if self.use_dense {
            let idx = id as usize;
            if idx < self.dense_parent.len() {
                let p = self.dense_parent[idx];
                if p != u32::MAX {
                    return Some(p as u64);
                }
            }
            None
        } else {
            self.sparse_parent.get(&id).copied()
        }
    }

    #[inline]
    pub fn depth_of(&self, id: u64) -> Option<u32> {
        if self.use_dense {
            let idx = id as usize;
            if idx < self.dense_depth.len() {
                let d = self.dense_depth[idx];
                if d != 0 {
                    return Some(d as u32);
                }
            }
            None
        } else {
            self.sparse_depth.get(&id).copied()
        }
    }

    /// Exact match to stock Config::lca_from_ids.
    pub fn lca_from_ids(&self, ids: &[u64], verbose: bool, scratch: &mut Vec<u64>) -> u64 {
        if ids.is_empty() {
            return 0;
        }
        if ids.len() == 1 {
            return ids[0];
        }
        scratch.clear();
        let mut shallowest_depth: u32 = 100_000;
        for &id in ids {
            if let Some(d) = self.depth_of(id) {
                scratch.push(id);
                if d < shallowest_depth {
                    shallowest_depth = d;
                }
            } else if verbose {
                eprintln!(
                    "Warning: Taxon ID {} in database is not contained in taxonomic tree.",
                    id
                );
            }
        }
        if scratch.is_empty() {
            return 0;
        }
        if scratch.len() == 1 {
            return scratch[0];
        }

        for node in scratch.iter_mut() {
            let mut cur = *node;
            let d = self.depth_of(cur).unwrap_or(shallowest_depth);
            let mut steps = d.saturating_sub(shallowest_depth);
            while steps > 0 {
                if let Some(p) = self.parent_of(cur) {
                    cur = p;
                } else {
                    break;
                }
                steps -= 1;
            }
            *node = cur;
        }

        for _ in 0..2048 {
            let first = scratch[0];
            let mut all_eq = true;
            for node in scratch.iter_mut() {
                if *node != first {
                    all_eq = false;
                }
                if let Some(p) = self.parent_of(*node) {
                    *node = p;
                }
            }
            if all_eq {
                return first;
            }
        }
        scratch[0]
    }
}

fn compute_dense_depths(dense_parent: &[u32]) -> Vec<u16> {
    let sz = dense_parent.len();
    let mut dense_depth = vec![0u16; sz];
    let mut path_buf: Vec<usize> = Vec::with_capacity(64);
    for start in 0..sz {
        if dense_parent[start] == u32::MAX || dense_depth[start] != 0 {
            continue;
        }
        path_buf.clear();
        let mut cur = start;
        let base_depth: u32 = loop {
            if dense_depth[cur] != 0 {
                break dense_depth[cur] as u32;
            }
            let p = dense_parent[cur];
            if p == u32::MAX || p as usize == cur || path_buf.len() > 1024 {
                path_buf.push(cur);
                break 0;
            }
            path_buf.push(cur);
            cur = p as usize;
        };
        let mut d = base_depth;
        for &idx in path_buf.iter().rev() {
            d += 1;
            dense_depth[idx] = d.min(u16::MAX as u32) as u16;
        }
    }
    dense_depth
}

/// Compact taxonomy with interned ranks for `kaijuReport` and `addTaxonNames`.
/// Streams `nodes.dmp` in 2 MiB chunks (low peak RSS, zero per-node `String` allocations).
pub struct RankTaxonomy {
    dense_parent: Vec<u32>,
    dense_rank: Vec<u16>, // 0 = missing, 1.. = 1 + index into rank_names
    sparse_parent: FxHashMap<u64, u64>,
    sparse_rank: FxHashMap<u64, u16>,
    rank_names: Vec<String>,
    use_dense: bool,
}

impl RankTaxonomy {
    pub fn load(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path)
            .map_err(|e| format!("Error: Could not open file {}: {}", path.display(), e))?;

        let mut rank_to_id: FxHashMap<Vec<u8>, u16> = FxHashMap::default();
        let mut rank_names: Vec<String> = Vec::with_capacity(64);
        let mut dense_parent: Vec<u32> = Vec::with_capacity(2_600_000);
        let mut dense_rank: Vec<u16> = Vec::with_capacity(2_600_000);
        let mut sparse_parent: FxHashMap<u64, u64> = FxHashMap::default();
        let mut sparse_rank: FxHashMap<u64, u16> = FxHashMap::default();
        let mut overflow = false;

        for_each_line_stream(&mut file, path, |line| {
            if line.is_empty() {
                return;
            }
            if let Some((node, parent, rslice)) = parse_node_parent_rank_slice(line) {
                let rid = if let Some(&id) = rank_to_id.get(rslice) {
                    id
                } else {
                    let id = (rank_names.len() + 1) as u16;
                    rank_names.push(String::from_utf8_lossy(rslice).into_owned());
                    rank_to_id.insert(rslice.to_vec(), id);
                    id
                };
                if !overflow && (node as usize) < DENSE_LIMIT && (parent as usize) < DENSE_LIMIT {
                    let need = (node.max(parent) as usize) + 1;
                    if need > dense_parent.len() {
                        dense_parent.resize(need, u32::MAX);
                        dense_rank.resize(need, 0);
                    }
                    let ni = node as usize;
                    if dense_parent[ni] == u32::MAX {
                        dense_parent[ni] = parent as u32;
                        dense_rank[ni] = rid;
                    }
                } else {
                    if !overflow {
                        overflow = true;
                        for (idx, (&p, &r)) in
                            dense_parent.iter().zip(dense_rank.iter()).enumerate()
                        {
                            if p != u32::MAX {
                                sparse_parent.insert(idx as u64, p as u64);
                                sparse_rank.insert(idx as u64, r);
                            }
                        }
                        dense_parent.clear();
                        dense_parent.shrink_to_fit();
                        dense_rank.clear();
                        dense_rank.shrink_to_fit();
                    }
                    sparse_parent.entry(node).or_insert(parent);
                    sparse_rank.entry(node).or_insert(rid);
                }
            } else {
                eprintln!(
                    "Found bad number in line: {}",
                    String::from_utf8_lossy(line)
                );
            }
        })?;

        Ok(Self {
            dense_parent,
            dense_rank,
            sparse_parent,
            sparse_rank,
            rank_names,
            use_dense: !overflow,
        })
    }

    #[inline]
    pub fn contains(&self, id: u64) -> bool {
        self.parent_of(id).is_some()
    }

    #[inline]
    pub fn parent_of(&self, id: u64) -> Option<u64> {
        if self.use_dense {
            let idx = id as usize;
            if idx < self.dense_parent.len() {
                let p = self.dense_parent[idx];
                if p != u32::MAX {
                    return Some(p as u64);
                }
            }
            None
        } else {
            self.sparse_parent.get(&id).copied()
        }
    }

    #[inline]
    pub fn rank_of(&self, id: u64) -> Option<&str> {
        let rid = if self.use_dense {
            let idx = id as usize;
            if idx < self.dense_rank.len() {
                self.dense_rank[idx]
            } else {
                0
            }
        } else {
            self.sparse_rank.get(&id).copied().unwrap_or(0)
        };
        if rid == 0 {
            None
        } else {
            Some(self.rank_names[(rid - 1) as usize].as_str())
        }
    }

    #[inline]
    pub fn rank_id_of(&self, id: u64) -> u16 {
        if self.use_dense {
            let idx = id as usize;
            if idx < self.dense_rank.len() {
                self.dense_rank[idx]
            } else {
                0
            }
        } else {
            self.sparse_rank.get(&id).copied().unwrap_or(0)
        }
    }

    pub fn lookup_rank_id(&self, rank_name: &str) -> Option<u16> {
        self.rank_names
            .iter()
            .position(|r| r == rank_name)
            .map(|i| (i + 1) as u16)
    }

    pub fn max_dense_id(&self) -> usize {
        self.dense_parent.len()
    }
}

/// Compact O(1) bitset for filtering `names.dmp` down to only the taxon IDs actually needed.
pub struct NeededTaxonSet {
    bits: Vec<u64>,
    sparse: FxHashSet<u64>,
}

impl NeededTaxonSet {
    pub fn new(dense_limit: usize) -> Self {
        let words = dense_limit.div_ceil(64);
        Self {
            bits: vec![0u64; words],
            sparse: FxHashSet::default(),
        }
    }

    #[inline]
    pub fn insert(&mut self, id: u64) {
        let idx = id as usize;
        if idx < self.bits.len() * 64 {
            self.bits[idx >> 6] |= 1u64 << (idx & 63);
        } else {
            self.sparse.insert(id);
        }
    }

    #[inline]
    pub fn contains(&self, id: u64) -> bool {
        let idx = id as usize;
        if idx < self.bits.len() * 64 {
            ((self.bits[idx >> 6] >> (idx & 63)) & 1) != 0
        } else {
            self.sparse.contains(&id)
        }
    }
}

#[inline]
pub fn parse_node_parent(line: &[u8]) -> Option<(u64, u64)> {
    let mut i = 0usize;
    let n = line.len();
    if i >= n || !line[i].is_ascii_digit() {
        return None;
    }
    let mut node: u64 = 0;
    while i < n && line[i].is_ascii_digit() {
        node = node.checked_mul(10)?.checked_add((line[i] - b'0') as u64)?;
        i += 1;
    }
    while i < n && !line[i].is_ascii_digit() {
        i += 1;
    }
    if i >= n {
        return None;
    }
    let mut parent: u64 = 0;
    while i < n && line[i].is_ascii_digit() {
        parent = parent.checked_mul(10)?.checked_add((line[i] - b'0') as u64)?;
        i += 1;
    }
    Some((node, parent))
}

#[inline]
fn parse_node_parent_rank_slice(line: &[u8]) -> Option<(u64, u64, &[u8])> {
    let mut i = 0usize;
    let n = line.len();
    if i >= n || !line[i].is_ascii_digit() {
        return None;
    }
    let mut node: u64 = 0;
    while i < n && line[i].is_ascii_digit() {
        node = node.checked_mul(10)?.checked_add((line[i] - b'0') as u64)?;
        i += 1;
    }
    while i < n && !line[i].is_ascii_digit() {
        i += 1;
    }
    if i >= n {
        return None;
    }
    let mut parent: u64 = 0;
    while i < n && line[i].is_ascii_digit() {
        parent = parent.checked_mul(10)?.checked_add((line[i] - b'0') as u64)?;
        i += 1;
    }
    while i < n && !line[i].is_ascii_lowercase() {
        i += 1;
    }
    if i >= n {
        return None;
    }
    let rstart = i;
    while i < n && (line[i].is_ascii_lowercase() || line[i] == b' ') {
        i += 1;
    }
    Some((node, parent, &line[rstart..i]))
}

#[inline]
fn contains_scientific_name(slice: &[u8]) -> bool {
    const NEEDLE: &[u8] = b"scientific name";
    if slice.len() < NEEDLE.len() {
        return false;
    }
    let mut i = 0usize;
    let end = slice.len() - NEEDLE.len();
    while i <= end {
        if let Some(off) = memchr(b's', &slice[i..=end]) {
            let p = i + off;
            if &slice[p..p + NEEDLE.len()] == NEEDLE {
                return true;
            }
            i = p + 1;
        } else {
            return false;
        }
    }
    false
}

/// Stream-scan `names.dmp` with SIMD `memchr(b'\n')`, keeping ONLY scientific names for
/// taxon IDs present in `needed`. Skips >99% of lines in ~4 ns each with ~2 MiB buffer RAM.
pub fn load_scientific_names_filtered(
    path: &Path,
    needed: &NeededTaxonSet,
) -> Result<FxHashMap<u64, String>, String> {
    let mut file = File::open(path)
        .map_err(|e| format!("Error: Could not open file {}: {}", path.display(), e))?;
    let mut names: FxHashMap<u64, String> = FxHashMap::default();

    for_each_line_stream(&mut file, path, |line| {
        if line.is_empty() {
            return;
        }
        let mut i = 0usize;
        let n = line.len();
        while i < n && !line[i].is_ascii_digit() {
            i += 1;
        }
        let start = i;
        let mut node: u64 = 0;
        let mut ok = true;
        while i < n && line[i].is_ascii_digit() {
            match node
                .checked_mul(10)
                .and_then(|v| v.checked_add((line[i] - b'0') as u64))
            {
                Some(v) => node = v,
                None => {
                    ok = false;
                    break;
                }
            }
            i += 1;
        }
        if ok && i > start && needed.contains(node) && !names.contains_key(&node) && contains_scientific_name(&line[i..]) {
            while i < n && (line[i] == b'\t' || line[i] == b'|') {
                i += 1;
            }
            if i < n {
                let nstart = i;
                i += 1;
                while i < n && line[i] != b'\t' && line[i] != b'|' {
                    i += 1;
                }
                let name = String::from_utf8_lossy(&line[nstart..i]).into_owned();
                names.insert(node, name);
            }
        }
    })?;

    Ok(names)
}
