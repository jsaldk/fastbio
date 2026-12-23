pub mod concat;
pub mod filter;
pub mod index;
pub mod isec;
pub mod norm;
pub mod query;
pub mod reheader;
pub mod sort;
pub mod stats;
pub mod view;

use std::fs;
use std::io;
use std::path::Path;

use crate::vcf::VcfHeader;

/// Split a newline-delimited byte slab into up to `n_chunks` non-empty slices along `\n` boundaries.
pub fn split_slab_lines<'a>(slab: &'a [u8], n_chunks: usize) -> Vec<&'a [u8]> {
    if slab.is_empty() {
        return Vec::new();
    }
    if n_chunks <= 1 || slab.len() < 16 * 1024 {
        return vec![slab];
    }
    let target = (slab.len() + n_chunks - 1) / n_chunks;
    let mut out = Vec::with_capacity(n_chunks);
    let mut start = 0usize;
    while start < slab.len() {
        let approx = (start + target).min(slab.len());
        let end = if approx >= slab.len() {
            slab.len()
        } else {
            match memchr::memchr(b'\n', &slab[approx..]) {
                Some(rel) => approx + rel + 1,
                None => slab.len(),
            }
        };
        if end > start {
            out.push(&slab[start..end]);
        }
        start = end;
    }
    out
}

/// Resolve `-s` / `-S` sample selection against `header.samples`.
/// Returns `Ok(None)` if no subsetting requested, or `Ok(Some(selected_indices))`.
pub fn resolve_sample_selection(
    header: &VcfHeader,
    samples_arg: Option<&str>,
    samples_file: Option<&str>,
    force_samples: bool,
) -> io::Result<Option<Vec<usize>>> {
    if samples_arg.is_none() && samples_file.is_none() {
        return Ok(None);
    }
    let (exclude, names): (bool, Vec<String>) = if let Some(s) = samples_arg {
        if s == "-" {
            return Ok(Some((0..header.samples.len()).collect()));
        }
        if let Some(rest) = s.strip_prefix('^') {
            let list = if rest.is_empty() {
                Vec::new()
            } else {
                rest.split(',').map(|x| x.to_string()).collect()
            };
            (true, list)
        } else {
            let list = if s.is_empty() {
                Vec::new()
            } else {
                s.split(',').map(|x| x.to_string()).collect()
            };
            (false, list)
        }
    } else if let Some(sf) = samples_file {
        let (excl, path_str) = if let Some(rest) = sf.strip_prefix('^') {
            (true, rest)
        } else {
            (false, sf)
        };
        let content = fs::read_to_string(Path::new(path_str))?;
        let list: Vec<String> = content
            .lines()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty())
            .map(|l| l.split_whitespace().next().unwrap_or(l).to_string())
            .collect();
        (excl, list)
    } else {
        unreachable!()
    };

    if exclude {
        let mut excl_set = rustc_hash::FxHashSet::default();
        for name in &names {
            if let Some(&idx) = header.sample_map.get(name) {
                excl_set.insert(idx);
            } else if !force_samples {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("sample '{}' not found in header (use --force-samples to ignore)", name),
                ));
            }
        }
        let kept: Vec<usize> = (0..header.samples.len())
            .filter(|i| !excl_set.contains(i))
            .collect();
        Ok(Some(kept))
    } else {
        let mut kept = Vec::with_capacity(names.len());
        for name in &names {
            if let Some(&idx) = header.sample_map.get(name) {
                kept.push(idx);
            } else if !force_samples {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("sample '{}' not found in header (use --force-samples to ignore)", name),
                ));
            }
        }
        Ok(Some(kept))
    }
}

/// Check whether VCF FILTER field matches `-f <list>` (e.g., `"PASS,."`).
/// Returns true if at least one `;`-separated token in `filter` is in `allowed`.
#[inline]
pub fn filter_field_matches(filter: &[u8], allowed: &[Vec<u8>]) -> bool {
    if allowed.is_empty() {
        return true;
    }
    let mut s = 0usize;
    loop {
        let e = memchr::memchr(b';', &filter[s..])
            .map(|r| s + r)
            .unwrap_or(filter.len());
        let tok = &filter[s..e];
        if allowed.iter().any(|a| a.as_slice() == tok) {
            return true;
        }
        if e == filter.len() {
            break;
        }
        s = e + 1;
    }
    false
}

/// Parse `-f PASS,.` filter list into byte vectors.
pub fn parse_filter_list(spec: &str) -> Vec<Vec<u8>> {
    spec.split(',')
        .map(|s| s.as_bytes().to_vec())
        .collect()
}

/// Update `AC=` and `AN=` inside an INFO byte slice (only if those tags are already present).
pub fn update_info_ac_an(info: &[u8], ac: &[u64], an: u64, out: &mut Vec<u8>) {
    if info == b"." || info.is_empty() {
        out.push(b'.');
        return;
    }
    let mut ibuf = itoa::Buffer::new();
    let mut s = 0usize;
    let mut first = true;
    while s < info.len() {
        let e = memchr::memchr(b';', &info[s..])
            .map(|r| s + r)
            .unwrap_or(info.len());
        let entry = &info[s..e];
        if !first {
            out.push(b';');
        }
        first = false;
        if entry.starts_with(b"AC=") {
            out.extend_from_slice(b"AC=");
            for (i, &c) in ac.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                out.extend_from_slice(ibuf.format(c).as_bytes());
            }
        } else if entry.starts_with(b"AN=") {
            out.extend_from_slice(b"AN=");
            out.extend_from_slice(ibuf.format(an).as_bytes());
        } else {
            out.extend_from_slice(entry);
        }
        s = e + 1;
    }
}

/// Configure global rayon thread pool (called once at startup when threads > 1).
pub fn init_rayon_pool(threads: usize) {
    if threads > 1 {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global();
    }
}
