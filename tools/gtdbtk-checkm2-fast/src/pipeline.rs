//! Bounded streaming parsers and deterministic aggregators for GTDB-Tk and CheckM2 stages.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, BufRead};

/// Summary statistics for a genome FASTA stream.
#[derive(Debug, Clone, PartialEq)]
pub struct GenomeStats {
    pub genome_id: String,
    pub contigs: usize,
    pub total_bp: u64,
    pub gc_bp: u64,
    pub n50: u64,
}

impl GenomeStats {
    pub fn gc_fraction(&self) -> f64 {
        if self.total_bp == 0 {
            0.0
        } else {
            self.gc_bp as f64 / self.total_bp as f64
        }
    }
}

pub fn parse_genome_fasta<R: BufRead>(genome_id: &str, reader: R) -> io::Result<GenomeStats> {
    let mut lengths: Vec<u64> = Vec::new();
    let mut cur_len: u64 = 0;
    let mut gc_bp: u64 = 0;
    let mut total_bp: u64 = 0;
    let mut in_seq = false;

    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('>') {
            if in_seq {
                lengths.push(cur_len);
                cur_len = 0;
            }
            in_seq = true;
            continue;
        }
        for b in trimmed.bytes() {
            let ub = b.to_ascii_uppercase();
            if ub.is_ascii_alphabetic() {
                cur_len += 1;
                total_bp += 1;
                if ub == b'G' || ub == b'C' {
                    gc_bp += 1;
                }
            }
        }
    }
    if in_seq {
        lengths.push(cur_len);
    }

    lengths.sort_unstable_by(|a, b| b.cmp(a));
    let half = total_bp / 2;
    let mut acc = 0u64;
    let mut n50 = 0u64;
    for &l in &lengths {
        acc += l;
        if acc >= half {
            n50 = l;
            break;
        }
    }

    Ok(GenomeStats {
        genome_id: genome_id.to_string(),
        contigs: lengths.len(),
        total_bp,
        gc_bp,
        n50,
    })
}

/// Prodigal FAA gene-call record metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneCall {
    pub gene_id: String,
    pub contig_id: String,
    pub start: u64,
    pub end: u64,
    pub strand: i8,
    pub aa_len: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GeneCallSummary {
    pub total_genes: usize,
    pub total_coding_bp: u64,
    pub total_aa: usize,
    pub mean_aa_len: f64,
    pub genes: Vec<GeneCall>,
}

/// Parses Prodigal-format FAA headers (`>contig_1 # start # end # strand # ...`) in deterministic order.
pub fn parse_prodigal_faa<R: BufRead>(reader: R) -> Result<GeneCallSummary, String> {
    let mut genes = Vec::new();
    let mut cur: Option<GeneCall> = None;

    for (line_no, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| format!("line {}: {e}", line_no + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(header) = trimmed.strip_prefix('>') {
            if let Some(g) = cur.take() {
                genes.push(g);
            }
            let parts: Vec<&str> = header.split('#').map(str::trim).collect();
            if parts.len() < 4 {
                return Err(format!(
                    "line {}: invalid Prodigal FAA header '{}'",
                    line_no + 1,
                    trimmed
                ));
            }
            let gene_id = parts[0]
                .split_whitespace()
                .next()
                .unwrap_or("")
                .to_string();
            let contig_id = gene_id
                .rsplit_once('_')
                .map(|(c, _)| c.to_string())
                .unwrap_or_else(|| gene_id.clone());
            let start = parts[1]
                .parse::<u64>()
                .map_err(|_| format!("line {}: invalid start '{}'", line_no + 1, parts[1]))?;
            let end = parts[2]
                .parse::<u64>()
                .map_err(|_| format!("line {}: invalid end '{}'", line_no + 1, parts[2]))?;
            let strand = parts[3]
                .parse::<i8>()
                .map_err(|_| format!("line {}: invalid strand '{}'", line_no + 1, parts[3]))?;
            if end < start {
                return Err(format!(
                    "line {}: end ({end}) < start ({start}) for '{gene_id}'",
                    line_no + 1
                ));
            }
            cur = Some(GeneCall {
                gene_id,
                contig_id,
                start,
                end,
                strand,
                aa_len: 0,
            });
        } else if let Some(ref mut g) = cur {
            g.aa_len += trimmed.bytes().filter(|&b| b != b'*' && b.is_ascii_graphic()).count();
        } else {
            return Err(format!("line {}: sequence data before FASTA header", line_no + 1));
        }
    }
    if let Some(g) = cur {
        genes.push(g);
    }

    genes.sort_by(|a, b| a.gene_id.cmp(&b.gene_id));
    let total_genes = genes.len();
    let total_coding_bp: u64 = genes.iter().map(|g| g.end - g.start + 1).sum();
    let total_aa: usize = genes.iter().map(|g| g.aa_len).sum();
    let mean_aa_len = if total_genes == 0 {
        0.0
    } else {
        total_aa as f64 / total_genes as f64
    };

    Ok(GeneCallSummary {
        total_genes,
        total_coding_bp,
        total_aa,
        mean_aa_len,
        genes,
    })
}

/// Best HMMER marker hit per gene from domtblout.
#[derive(Debug, Clone, PartialEq)]
pub struct MarkerHit {
    pub gene_id: String,
    pub marker_id: String,
    pub evalue: f64,
    pub bitscore: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MarkerAggregation {
    pub unique_markers: usize,
    pub single_copy_markers: usize,
    pub multi_copy_markers: usize,
    pub total_genes_assigned: usize,
    pub marker_counts: BTreeMap<String, usize>,
}

/// Aggregates HMMER `--domtblout` lines into best-hit-per-gene marker counts.
pub fn aggregate_hmmer_domtblout<R: BufRead>(
    reader: R,
    max_evalue: f64,
) -> Result<MarkerAggregation, String> {
    let mut best_by_gene: BTreeMap<String, MarkerHit> = BTreeMap::new();

    for (line_no, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| format!("line {}: {e}", line_no + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split_whitespace().collect();
        if cols.len() < 14 {
            return Err(format!(
                "line {}: expected >=14 domtblout columns, got {}",
                line_no + 1,
                cols.len()
            ));
        }
        let gene_id = cols[0];
        let marker_id = cols[3];
        let evalue = cols[6]
            .parse::<f64>()
            .map_err(|_| format!("line {}: invalid evalue '{}'", line_no + 1, cols[6]))?;
        let bitscore = cols[7]
            .parse::<f64>()
            .map_err(|_| format!("line {}: invalid bitscore '{}'", line_no + 1, cols[7]))?;
        if evalue > max_evalue {
            continue;
        }
        let candidate = MarkerHit {
            gene_id: gene_id.to_string(),
            marker_id: marker_id.to_string(),
            evalue,
            bitscore,
        };
        let replace = match best_by_gene.get(gene_id) {
            None => true,
            Some(prev) => {
                candidate.bitscore > prev.bitscore
                    || (candidate.bitscore == prev.bitscore && candidate.marker_id < prev.marker_id)
            }
        };
        if replace {
            best_by_gene.insert(gene_id.to_string(), candidate);
        }
    }

    let mut marker_counts: BTreeMap<String, usize> = BTreeMap::new();
    for hit in best_by_gene.values() {
        *marker_counts.entry(hit.marker_id.clone()).or_insert(0) += 1;
    }
    let single_copy_markers = marker_counts.values().filter(|&&c| c == 1).count();
    let multi_copy_markers = marker_counts.values().filter(|&&c| c > 1).count();

    Ok(MarkerAggregation {
        unique_markers: marker_counts.len(),
        single_copy_markers,
        multi_copy_markers,
        total_genes_assigned: best_by_gene.len(),
        marker_counts,
    })
}

/// FastANI TSV hit record (`query ref ani frag_mapped frag_total`).
#[derive(Debug, Clone, PartialEq)]
pub struct AniHit {
    pub query: String,
    pub reference: String,
    pub ani: f64,
    pub mapped_frags: u64,
    pub total_frags: u64,
}

impl AniHit {
    pub fn alignment_fraction(&self) -> f64 {
        if self.total_frags == 0 {
            0.0
        } else {
            self.mapped_frags as f64 / self.total_frags as f64
        }
    }
}

pub fn parse_fastani_tsv<R: BufRead>(reader: R, min_ani: f64, min_af: f64) -> Result<Vec<AniHit>, String> {
    let mut hits = Vec::new();
    for (line_no, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| format!("line {}: {e}", line_no + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        if cols.len() < 5 {
            return Err(format!(
                "line {}: expected >=5 FastANI columns, got {}",
                line_no + 1,
                cols.len()
            ));
        }
        let ani = cols[2]
            .parse::<f64>()
            .map_err(|_| format!("line {}: invalid ANI '{}'", line_no + 1, cols[2]))?;
        let mapped_frags = cols[3]
            .parse::<u64>()
            .map_err(|_| format!("line {}: invalid mapped_frags '{}'", line_no + 1, cols[3]))?;
        let total_frags = cols[4]
            .parse::<u64>()
            .map_err(|_| format!("line {}: invalid total_frags '{}'", line_no + 1, cols[4]))?;
        let hit = AniHit {
            query: cols[0].to_string(),
            reference: cols[1].to_string(),
            ani,
            mapped_frags,
            total_frags,
        };
        if hit.ani >= min_ani && hit.alignment_fraction() >= min_af {
            hits.push(hit);
        }
    }
    hits.sort_by(|a, b| {
        a.query
            .cmp(&b.query)
            .then_with(|| b.ani.total_cmp(&a.ani))
            .then_with(|| a.reference.cmp(&b.reference))
    });
    Ok(hits)
}

/// DIAMOND blastfmt6 hit record for CheckM2 KO assignment.
#[derive(Debug, Clone, PartialEq)]
pub struct DiamondHit {
    pub query_id: String,
    pub subject_id: String,
    pub pident: f64,
    pub evalue: f64,
    pub bitscore: f64,
}

/// Extracts best DIAMOND hit per query gene and returns sorted unique KO counts.
pub fn parse_diamond_ko_hits<R: BufRead>(
    reader: R,
    max_evalue: f64,
    min_pident: f64,
) -> Result<BTreeMap<String, usize>, String> {
    let mut best: BTreeMap<String, DiamondHit> = BTreeMap::new();
    for (line_no, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| format!("line {}: {e}", line_no + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        if cols.len() < 12 {
            return Err(format!(
                "line {}: expected >=12 DIAMOND blastfmt6 columns, got {}",
                line_no + 1,
                cols.len()
            ));
        }
        let query_id = cols[0];
        let subject_id = cols[1];
        let pident = cols[2]
            .parse::<f64>()
            .map_err(|_| format!("line {}: invalid pident '{}'", line_no + 1, cols[2]))?;
        let evalue = cols[10]
            .parse::<f64>()
            .map_err(|_| format!("line {}: invalid evalue '{}'", line_no + 1, cols[10]))?;
        let bitscore = cols[11]
            .parse::<f64>()
            .map_err(|_| format!("line {}: invalid bitscore '{}'", line_no + 1, cols[11]))?;
        if evalue > max_evalue || pident < min_pident {
            continue;
        }
        let cand = DiamondHit {
            query_id: query_id.to_string(),
            subject_id: subject_id.to_string(),
            pident,
            evalue,
            bitscore,
        };
        let replace = match best.get(query_id) {
            None => true,
            Some(prev) => {
                cand.bitscore > prev.bitscore
                    || (cand.bitscore == prev.bitscore && cand.subject_id < prev.subject_id)
            }
        };
        if replace {
            best.insert(query_id.to_string(), cand);
        }
    }

    let mut ko_counts: BTreeMap<String, usize> = BTreeMap::new();
    for hit in best.values() {
        let ko = hit
            .subject_id
            .split('~')
            .nth(1)
            .unwrap_or(&hit.subject_id)
            .to_string();
        *ko_counts.entry(ko).or_insert(0) += 1;
    }
    Ok(ko_counts)
}

/// Deterministic CheckM2 feature row contract passed to upstream ML weights.
#[derive(Debug, Clone, PartialEq)]
pub struct CheckM2FeatureRow {
    pub genome_id: String,
    pub total_bp: u64,
    pub contigs: usize,
    pub n50: u64,
    pub gc_fraction: f64,
    pub coding_density: f64,
    pub cds_count: usize,
    pub mean_aa_len: f64,
    pub total_ko_hits: usize,
    pub unique_ko_hits: usize,
    pub ko_counts: BTreeMap<String, usize>,
}

impl CheckM2FeatureRow {
    pub fn build(
        stats: &GenomeStats,
        genes: &GeneCallSummary,
        ko_counts: &BTreeMap<String, usize>,
    ) -> Self {
        let coding_density = if stats.total_bp == 0 {
            0.0
        } else {
            (genes.total_coding_bp as f64 / stats.total_bp as f64).min(1.0)
        };
        let total_ko_hits: usize = ko_counts.values().sum();
        Self {
            genome_id: stats.genome_id.clone(),
            total_bp: stats.total_bp,
            contigs: stats.contigs,
            n50: stats.n50,
            gc_fraction: stats.gc_fraction(),
            coding_density,
            cds_count: genes.total_genes,
            mean_aa_len: genes.mean_aa_len,
            total_ko_hits,
            unique_ko_hits: ko_counts.len(),
            ko_counts: ko_counts.clone(),
        }
    }

    pub fn to_tsv_row(&self) -> String {
        let kos: Vec<String> = self
            .ko_counts
            .iter()
            .map(|(k, v)| format!("{k}:{v}"))
            .collect();
        format!(
            "{}\t{}\t{}\t{}\t{:.6}\t{:.6}\t{}\t{:.3}\t{}\t{}\t{}",
            self.genome_id,
            self.total_bp,
            self.contigs,
            self.n50,
            self.gc_fraction,
            self.coding_density,
            self.cds_count,
            self.mean_aa_len,
            self.total_ko_hits,
            self.unique_ko_hits,
            kos.join(",")
        )
    }
}

/// Deterministic ordering check helper for genome IDs.
pub fn sort_genome_ids(ids: &[String]) -> Vec<String> {
    let uniq: BTreeSet<String> = ids.iter().cloned().collect();
    uniq.into_iter().collect()
}
