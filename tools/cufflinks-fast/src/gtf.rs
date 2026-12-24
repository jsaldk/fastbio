// GTF reference annotation parser for -G/--GTF and -g/--GTF-guide.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefTranscript {
    pub chrom: String,
    pub strand: char,
    pub gene_id: String,
    pub transcript_id: String,
    pub exons: Vec<(u32, u32)>, // 0-based half-open [start, end), sorted
}

impl RefTranscript {
    pub fn span(&self) -> (u32, u32) {
        (
            self.exons.first().map(|e| e.0).unwrap_or(0),
            self.exons.last().map(|e| e.1).unwrap_or(0),
        )
    }

    #[allow(dead_code)]
    pub fn length(&self) -> u32 {
        self.exons.iter().map(|(s, e)| e.saturating_sub(*s)).sum()
    }

    pub fn introns(&self) -> Vec<(u32, u32)> {
        let mut out = Vec::with_capacity(self.exons.len().saturating_sub(1));
        for w in self.exons.windows(2) {
            if w[1].0 > w[0].1 {
                out.push((w[0].1, w[1].0));
            }
        }
        out
    }
}

fn parse_attr(attrs: &str, key: &str) -> Option<String> {
    for part in attrs.split(';') {
        let p = part.trim();
        if let Some(rest) = p.strip_prefix(key) {
            let rest = rest.trim_start();
            if rest.is_empty() {
                continue;
            }
            if let Some(val) = rest.strip_prefix('"') {
                let end = val.find('"').unwrap_or(val.len());
                return Some(val[..end].to_string());
            } else if let Some(val) = rest.strip_prefix('=') {
                let val = val.trim_matches('"');
                return Some(val.to_string());
            } else {
                let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
                return Some(rest[..end].trim_matches('"').to_string());
            }
        }
    }
    None
}

pub fn load_gtf(path: &Path) -> io::Result<Vec<RefTranscript>> {
    let f = File::open(path)?;
    let reader = BufReader::with_capacity(128 * 1024, f);
    let mut by_tx: HashMap<String, RefTranscript> = HashMap::new();
    let mut order: Vec<String> = Vec::new();

    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut fields = trimmed.split('\t');
        let chrom = match fields.next() {
            Some(s) => s,
            None => continue,
        };
        let _source = fields.next();
        let feature = match fields.next() {
            Some(s) => s,
            None => continue,
        };
        if feature != "exon" {
            continue;
        }
        let start_1b: u32 = match fields.next().and_then(|s| s.parse().ok()) {
            Some(v) if v >= 1 => v,
            _ => continue,
        };
        let end_1b: u32 = match fields.next().and_then(|s| s.parse().ok()) {
            Some(v) if v >= start_1b => v,
            _ => continue,
        };
        let _score = fields.next();
        let strand = fields
            .next()
            .and_then(|s| s.chars().next())
            .filter(|c| *c == '+' || *c == '-')
            .unwrap_or('.');
        let _frame = fields.next();
        let attrs = fields.next().unwrap_or("");

        let tx_id = match parse_attr(attrs, "transcript_id") {
            Some(s) if !s.is_empty() => s,
            _ => continue,
        };
        let gene_id = parse_attr(attrs, "gene_id").unwrap_or_else(|| tx_id.clone());

        let start = start_1b - 1;
        let end = end_1b;

        let entry = by_tx.entry(tx_id.clone()).or_insert_with(|| {
            order.push(tx_id.clone());
            RefTranscript {
                chrom: chrom.to_string(),
                strand,
                gene_id,
                transcript_id: tx_id,
                exons: Vec::new(),
            }
        });
        entry.exons.push((start, end));
    }

    let mut out = Vec::with_capacity(order.len());
    for tid in order {
        if let Some(mut tx) = by_tx.remove(&tid) {
            tx.exons.sort_unstable();
            // Merge overlapping/adjacent exon intervals.
            let mut merged: Vec<(u32, u32)> = Vec::with_capacity(tx.exons.len());
            for (s, e) in tx.exons {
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
            tx.exons = merged;
            out.push(tx);
        }
    }

    out.sort_by(|a, b| {
        a.chrom
            .cmp(&b.chrom)
            .then_with(|| a.span().0.cmp(&b.span().0))
            .then_with(|| a.span().1.cmp(&b.span().1))
            .then_with(|| a.transcript_id.cmp(&b.transcript_id))
    });
    Ok(out)
}
