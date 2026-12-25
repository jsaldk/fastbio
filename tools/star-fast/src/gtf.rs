//! GTF/GFF3 annotation and `sjdbFileChrStartEnd` parser for splice junctions and gene exons.

use std::collections::HashMap;
use std::path::Path;

use crate::gzip;

/// Annotated splice junction (intron 0-based half-open `[start, end)` on `chr_idx`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AnnotatedSj {
    pub chr_idx: u32,
    pub start: u32, // 0-based inclusive intron start (first base of intron)
    pub end: u32,   // 0-based exclusive intron end (first base of next exon)
    pub strand: u8, // 0 = unknown, 1 = '+', 2 = '-'
}

/// Gene exon intervals for `--quantMode GeneCounts`.
#[derive(Clone, Debug)]
pub struct GeneModel {
    pub gene_id: String,
    pub chr_idx: u32,
    pub strand: u8, // 1 = '+', 2 = '-', 0 = unknown
    /// Sorted merged 0-based half-open `[start, end)` exon intervals.
    pub exons: Vec<(u32, u32)>,
}

fn parse_gtf_attr<'a>(attrs: &'a str, key: &str) -> Option<&'a str> {
    // Handles both GTF (`key "val";`) and GFF3 (`key=val;`)
    for field in attrs.split(';') {
        let f = field.trim();
        if f.is_empty() {
            continue;
        }
        if let Some(rest) = f.strip_prefix(key) {
            let rest = rest.trim_start();
            if let Some(val) = rest.strip_prefix('=') {
                return Some(val.trim().trim_matches('"'));
            }
            if rest.starts_with('"') || f.as_bytes().get(key.len()) == Some(&b' ') {
                let v = rest.trim().trim_matches('"');
                if !v.is_empty() {
                    return Some(v);
                }
            }
        }
    }
    None
}

fn read_text_maybe_gz(path: &Path) -> Result<String, String> {
    let raw = std::fs::read(path)
        .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    let bytes = if gzip::is_gzip(&raw) {
        gzip::decompress_gzip(&raw)
            .map_err(|e| format!("failed to decompress '{}': {e}", path.display()))?
    } else {
        raw
    };
    String::from_utf8(bytes).map_err(|_| format!("non-UTF8 text in '{}'", path.display()))
}

type ExonIntervalMap = HashMap<String, (u32, u8, Vec<(u32, u32)>)>;

pub fn parse_gtf_annotations(
    gtf_path: &Path,
    chr_to_idx: &HashMap<String, u32>,
    feature_exon: &str,
    tag_tx: &str,
    tag_gene: &str,
) -> Result<(Vec<AnnotatedSj>, Vec<GeneModel>), String> {
    let text = read_text_maybe_gz(gtf_path)?;

    // transcript_id -> (chr_idx, strand, Vec<(start0, end0)>)
    let mut tx_exons: ExonIntervalMap = HashMap::new();
    // Preserve gene appearance order matching STAR's ReadsPerGene.out.tab!
    let mut gene_order: Vec<String> = Vec::new();
    let mut gene_map: ExonIntervalMap = HashMap::new();

    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut cols = line.split('\t');
        let chr = match cols.next() {
            Some(c) => c,
            None => continue,
        };
        let _source = cols.next();
        let feature = match cols.next() {
            Some(f) => f,
            None => continue,
        };
        if feature != feature_exon {
            continue;
        }
        let start_1: u32 = match cols.next().and_then(|s| s.parse().ok()) {
            Some(v) if v >= 1 => v,
            _ => continue,
        };
        let end_1: u32 = match cols.next().and_then(|s| s.parse().ok()) {
            Some(v) if v >= start_1 => v,
            _ => continue,
        };
        let _score = cols.next();
        let strand = match cols.next() {
            Some("+") => 1u8,
            Some("-") => 2u8,
            _ => 0u8,
        };
        let _frame = cols.next();
        let attrs = cols.next().unwrap_or("");

        let &chr_idx = match chr_to_idx.get(chr) {
            Some(i) => i,
            None => continue,
        };
        let start0 = start_1 - 1;
        let end0 = end_1;

        if let Some(tid) = parse_gtf_attr(attrs, tag_tx) {
            let entry = tx_exons
                .entry(tid.to_string())
                .or_insert_with(|| (chr_idx, strand, Vec::new()));
            if entry.0 == chr_idx {
                entry.2.push((start0, end0));
            }
        }
        if let Some(gid) = parse_gtf_attr(attrs, tag_gene) {
            if !gene_map.contains_key(gid) {
                gene_order.push(gid.to_string());
                gene_map.insert(gid.to_string(), (chr_idx, strand, Vec::new()));
            }
            if let Some(entry) = gene_map.get_mut(gid) {
                if entry.0 == chr_idx {
                    entry.2.push((start0, end0));
                }
            }
        }
    }

    // Derive splice junctions from sorted exons per transcript
    let mut sjs: Vec<AnnotatedSj> = Vec::new();
    for (_tid, (chr_idx, strand, mut exons)) in tx_exons {
        if exons.len() < 2 {
            continue;
        }
        exons.sort_unstable();
        for w in exons.windows(2) {
            let (_, e1_end) = w[0];
            let (e2_start, _) = w[1];
            if e2_start > e1_end {
                sjs.push(AnnotatedSj {
                    chr_idx,
                    start: e1_end,
                    end: e2_start,
                    strand,
                });
            }
        }
    }
    sjs.sort_unstable();
    sjs.dedup_by(|a, b| a.chr_idx == b.chr_idx && a.start == b.start && a.end == b.end);

    // Merge overlapping exons per gene in original GTF order
    let mut genes = Vec::with_capacity(gene_order.len());
    for gid in gene_order {
        if let Some((chr_idx, strand, mut exons)) = gene_map.remove(&gid) {
            exons.sort_unstable();
            let mut merged: Vec<(u32, u32)> = Vec::with_capacity(exons.len());
            for (s, e) in exons {
                if let Some(last) = merged.last_mut() {
                    if s <= last.1 {
                        if e > last.1 {
                            last.1 = e;
                        }
                        continue;
                    }
                }
                merged.push((s, e));
            }
            genes.push(GeneModel {
                gene_id: gid,
                chr_idx,
                strand,
                exons: merged,
            });
        }
    }

    Ok((sjs, genes))
}

/// Parse STAR `--sjdbFileChrStartEnd` tab-separated files (`chr start end [strand]`, 1-based inclusive).
pub fn parse_sjdb_tab_files(
    paths: &[String],
    chr_to_idx: &HashMap<String, u32>,
) -> Result<Vec<AnnotatedSj>, String> {
    let mut sjs = Vec::new();
    for p in paths {
        if p == "-" {
            continue;
        }
        let text = read_text_maybe_gz(Path::new(p))?;
        for line in text.lines() {
            let l = line.trim();
            if l.is_empty() || l.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = l.split_whitespace().collect();
            if parts.len() < 3 {
                continue;
            }
            let &chr_idx = match chr_to_idx.get(parts[0]) {
                Some(i) => i,
                None => continue,
            };
            let s1: u32 = parts[1]
                .parse()
                .map_err(|_| format!("invalid SJ start '{}' in '{p}'", parts[1]))?;
            let e1: u32 = parts[2]
                .parse()
                .map_err(|_| format!("invalid SJ end '{}' in '{p}'", parts[2]))?;
            if s1 == 0 || e1 < s1 {
                continue;
            }
            let strand = match parts.get(3).copied() {
                Some("+") | Some("1") => 1u8,
                Some("-") | Some("2") => 2u8,
                _ => 0u8,
            };
            sjs.push(AnnotatedSj {
                chr_idx,
                start: s1 - 1,
                end: e1,
                strand,
            });
        }
    }
    sjs.sort_unstable();
    sjs.dedup_by(|a, b| a.chr_idx == b.chr_idx && a.start == b.start && a.end == b.end);
    Ok(sjs)
}
