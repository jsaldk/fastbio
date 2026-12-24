use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefTranscript {
    pub chrom: String,
    pub strand: char,
    pub gene_id: String,
    pub gene_name: String,
    pub tss_id: String,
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

#[derive(Clone, Debug)]
pub struct GeneLocus {
    pub gene_id: String,
    pub gene_name: String,
    pub chrom: String,
    pub start: u32, // 0-based
    pub end: u32,   // 0-based exclusive
    pub tx_indices: Vec<usize>,
}

impl GeneLocus {
    pub fn locus_str(&self) -> String {
        format!("{}:{}-{}", self.chrom, self.start, self.end)
    }
}

pub struct Reference {
    pub transcripts: Vec<RefTranscript>,
    pub genes: Vec<GeneLocus>,
    pub tx_to_gene: Vec<usize>,
    pub gtf_hash: u64,
}

fn parse_attr(attrs: &str, key: &str) -> Option<String> {
    for part in attrs.split(';') {
        let p = part.trim();
        if let Some(rest) = p.strip_prefix(key) {
            let first = rest.as_bytes().first().copied().unwrap_or(0);
            if first != b' ' && first != b'\t' && first != b'=' {
                continue;
            }
            let rest = rest.trim_start();
            if rest.is_empty() {
                continue;
            }
            if let Some(val) = rest.strip_prefix('"') {
                let end = val.find('"').unwrap_or(val.len());
                return Some(val[..end].to_string());
            } else if let Some(val) = rest.strip_prefix('=') {
                return Some(val.trim_matches('"').to_string());
            } else {
                let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
                return Some(rest[..end].trim_matches('"').to_string());
            }
        }
    }
    None
}

fn fnv1a_update(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x100000001b3);
    }
}

pub fn load_reference(path: &Path) -> io::Result<Reference> {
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
        let gene_name = parse_attr(attrs, "gene_name").unwrap_or_else(|| "-".to_string());
        let tss_id = parse_attr(attrs, "tss_id").unwrap_or_else(|| "-".to_string());

        let start = start_1b - 1;
        let end = end_1b;

        let entry = by_tx.entry(tx_id.clone()).or_insert_with(|| {
            order.push(tx_id.clone());
            RefTranscript {
                chrom: chrom.to_string(),
                strand,
                gene_id,
                gene_name,
                tss_id,
                transcript_id: tx_id,
                exons: Vec::new(),
            }
        });
        entry.exons.push((start, end));
    }

    let mut transcripts = Vec::with_capacity(order.len());
    for tid in order {
        if let Some(mut tx) = by_tx.remove(&tid) {
            tx.exons.sort_unstable();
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
            transcripts.push(tx);
        }
    }

    transcripts.sort_by(|a, b| {
        a.chrom
            .cmp(&b.chrom)
            .then_with(|| a.span().0.cmp(&b.span().0))
            .then_with(|| a.span().1.cmp(&b.span().1))
            .then_with(|| a.transcript_id.cmp(&b.transcript_id))
    });

    // Compute canonical signature hash of the reference annotation.
    let mut hash: u64 = 0xcbf29ce484222325;
    for tx in &transcripts {
        fnv1a_update(&mut hash, tx.chrom.as_bytes());
        fnv1a_update(&mut hash, tx.gene_id.as_bytes());
        fnv1a_update(&mut hash, tx.transcript_id.as_bytes());
        fnv1a_update(&mut hash, &(tx.length().to_le_bytes()));
    }

    // Group transcripts by gene_id (preserving canonical genomic order).
    let mut gene_map: HashMap<String, usize> = HashMap::new();
    let mut genes: Vec<GeneLocus> = Vec::new();
    let mut tx_to_gene: Vec<usize> = Vec::with_capacity(transcripts.len());

    for (ti, tx) in transcripts.iter().enumerate() {
        let (s, e) = tx.span();
        let gi = if let Some(&idx) = gene_map.get(&tx.gene_id) {
            let g = &mut genes[idx];
            if s < g.start {
                g.start = s;
            }
            if e > g.end {
                g.end = e;
            }
            g.tx_indices.push(ti);
            idx
        } else {
            let idx = genes.len();
            gene_map.insert(tx.gene_id.clone(), idx);
            genes.push(GeneLocus {
                gene_id: tx.gene_id.clone(),
                gene_name: tx.gene_name.clone(),
                chrom: tx.chrom.clone(),
                start: s,
                end: e,
                tx_indices: vec![ti],
            });
            idx
        };
        tx_to_gene.push(gi);
    }

    genes.sort_by(|a, b| {
        a.chrom
            .cmp(&b.chrom)
            .then_with(|| a.start.cmp(&b.start))
            .then_with(|| a.end.cmp(&b.end))
            .then_with(|| a.gene_id.cmp(&b.gene_id))
    });

    // Rebuild tx_to_gene after sorting genes.
    let mut gene_idx_map: HashMap<String, usize> = HashMap::with_capacity(genes.len());
    for (gi, g) in genes.iter().enumerate() {
        gene_idx_map.insert(g.gene_id.clone(), gi);
    }
    for (ti, tx) in transcripts.iter().enumerate() {
        tx_to_gene[ti] = gene_idx_map[&tx.gene_id];
    }

    Ok(Reference {
        transcripts,
        genes,
        tx_to_gene,
        gtf_hash: hash,
    })
}
