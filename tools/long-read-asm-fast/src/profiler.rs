use std::collections::{HashMap, HashSet, VecDeque};
use std::thread;

use crate::device::{DeviceChoice, DeviceReport};
use crate::fastq::ReadRecord;
use crate::json::json_str;
use crate::minimizer::{extract_hpc_minimizers_into, fnv1a_64, MinimizerHit};

#[derive(Debug, Clone)]
pub struct ProfileConfig {
    pub k: usize,
    pub w: usize,
    pub min_len: usize,
    pub min_q: f64,
    pub min_shared: usize,
    pub max_bucket: usize,
    pub threads: usize,
    pub device: DeviceChoice,
}

impl Default for ProfileConfig {
    fn default() -> Self {
        Self {
            k: 15,
            w: 10,
            min_len: 0,
            min_q: 0.0,
            min_shared: 3,
            max_bucket: 64,
            threads: 1,
            device: DeviceChoice::Cpu,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TriageStatus {
    Keep,
    LowLength,
    LowQuality,
    Duplicate,
}

impl TriageStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Keep => "keep",
            Self::LowLength => "low_len",
            Self::LowQuality => "low_q",
            Self::Duplicate => "duplicate",
        }
    }
}

#[derive(Debug, Clone)]
pub struct PerReadResult {
    pub index: usize,
    pub id: String,
    pub length: usize,
    pub hpc_length: usize,
    pub gc_count: usize,
    pub q_sum: u64,
    pub q_count: u64,
    pub q_hist: [u64; 94],
    pub mean_q: f64,
    pub seq_hash: u64,
    pub minimizers: Vec<u64>,
    pub status: TriageStatus,
}

#[derive(Debug, Clone)]
pub struct GraphQcSummary {
    pub nodes: usize,
    pub edges: usize,
    pub components: usize,
    pub repeat_masked_minimizers: usize,
    pub isolated: usize,
    pub tips: usize,
    pub internal: usize,
    pub branching: usize,
    pub max_degree: usize,
    pub mean_degree: f64,
    pub bubble_risk_frac: f64,
}

#[derive(Debug, Clone)]
pub struct SketchSummary {
    pub k: usize,
    pub w: usize,
    pub total_minimizer_hits: u64,
    pub distinct_minimizers: u64,
    pub singleton_minimizers: u64,
    pub singleton_frac: f64,
    pub solid_minimizers: u64,
    pub peak_coverage: u64,
    pub mean_solid_coverage: f64,
    pub est_genome_size_bp: u64,
}

#[derive(Debug, Clone)]
pub struct ProfileReport {
    pub input_path: String,
    pub format: String,
    pub device: DeviceReport,
    pub threads_used: usize,
    pub total_reads: usize,
    pub kept_reads: usize,
    pub filtered_low_len: usize,
    pub filtered_low_q: usize,
    pub filtered_duplicate: usize,
    pub total_bases: u64,
    pub kept_bases: u64,
    pub min_len: usize,
    pub max_len: usize,
    pub mean_len: f64,
    pub median_len: f64,
    pub n50: usize,
    pub l50: usize,
    pub n90: usize,
    pub l90: usize,
    pub gc_frac: f64,
    pub has_qual: bool,
    pub mean_base_q: f64,
    pub q10_read_frac: f64,
    pub q20_read_frac: f64,
    pub q30_read_frac: f64,
    pub q_bins: [u64; 5],
    pub sketch: SketchSummary,
    pub graph: GraphQcSummary,
    pub per_read: Vec<PerReadResult>,
}

struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        if self.rank[ra] < self.rank[rb] {
            self.parent[ra] = rb;
        } else if self.rank[ra] > self.rank[rb] {
            self.parent[rb] = ra;
        } else {
            self.parent[rb] = ra;
            self.rank[ra] += 1;
        }
    }
}

pub fn compute_nxx(sorted_desc: &[usize], total: u64, pct: u64) -> (usize, usize) {
    if sorted_desc.is_empty() || total == 0 {
        return (0, 0);
    }
    let threshold = (total * pct).div_ceil(100);
    let mut cum: u64 = 0;
    for (idx, &len) in sorted_desc.iter().enumerate() {
        cum += len as u64;
        if cum >= threshold {
            return (len, idx + 1);
        }
    }
    let last = *sorted_desc.last().unwrap_or(&0);
    (last, sorted_desc.len())
}

fn process_read_slice(records: &[ReadRecord], base_idx: usize, k: usize, w: usize) -> Vec<PerReadResult> {
    let mut hpc_buf = Vec::new();
    let mut window = VecDeque::new();
    let mut hits: Vec<MinimizerHit> = Vec::new();
    let mut out = Vec::with_capacity(records.len());

    for (offset, rec) in records.iter().enumerate() {
        let mut gc_count = 0usize;
        for &b in &rec.seq {
            if matches!(b, b'G' | b'g' | b'C' | b'c') {
                gc_count += 1;
            }
        }

        let mut q_hist = [0u64; 94];
        let mut q_sum = 0u64;
        let mut q_count = 0u64;
        if let Some(qual) = &rec.qual {
            for &qb in qual {
                let q = qb.saturating_sub(33).min(93) as usize;
                q_hist[q] += 1;
                q_sum += q as u64;
                q_count += 1;
            }
        }
        let mean_q = if q_count > 0 {
            q_sum as f64 / q_count as f64
        } else {
            0.0
        };

        let seq_hash = fnv1a_64(&rec.seq);
        extract_hpc_minimizers_into(&rec.seq, k, w, &mut hpc_buf, &mut window, &mut hits);
        let hpc_length = hpc_buf.len();
        let mut minimizers: Vec<u64> = hits.iter().map(|h| h.hash).collect();
        minimizers.sort_unstable();
        minimizers.dedup();

        out.push(PerReadResult {
            index: base_idx + offset,
            id: rec.id.clone(),
            length: rec.seq.len(),
            hpc_length,
            gc_count,
            q_sum,
            q_count,
            q_hist,
            mean_q,
            seq_hash,
            minimizers,
            status: TriageStatus::Keep,
        });
    }

    out
}

pub fn profile_reads(
    input_path: &str,
    format: &str,
    records: &[ReadRecord],
    cfg: &ProfileConfig,
) -> ProfileReport {
    let device = DeviceReport::resolve(cfg.device);
    let threads_used = cfg.threads.max(1).min(records.len().max(1));

    let mut per_read: Vec<PerReadResult> = if threads_used <= 1 || records.len() < 16 {
        process_read_slice(records, 0, cfg.k, cfg.w)
    } else {
        let chunk_size = records.len().div_ceil(threads_used);
        let mut parts: Vec<Vec<PerReadResult>> = Vec::with_capacity(threads_used);
        thread::scope(|scope| {
            let mut handles = Vec::new();
            let mut start = 0usize;
            while start < records.len() {
                let end = (start + chunk_size).min(records.len());
                let slice = &records[start..end];
                let k = cfg.k;
                let w = cfg.w;
                let base_idx = start;
                handles.push(scope.spawn(move || process_read_slice(slice, base_idx, k, w)));
                start = end;
            }
            for h in handles {
                parts.push(h.join().expect("worker thread panicked"));
            }
        });
        let mut merged = Vec::with_capacity(records.len());
        for p in parts {
            merged.extend(p);
        }
        merged
    };

    let has_qual = records.iter().any(|r| r.qual.is_some());
    let mut seen_hashes: HashSet<u64> = HashSet::with_capacity(records.len());
    let mut filtered_low_len = 0usize;
    let mut filtered_low_q = 0usize;
    let mut filtered_duplicate = 0usize;
    let mut kept_reads = 0usize;
    let mut kept_bases = 0u64;
    let mut total_bases = 0u64;
    let mut total_gc = 0u64;
    let mut total_q_sum = 0u64;
    let mut total_q_count = 0u64;
    let mut q_bins = [0u64; 5]; // [0..10, 10..20, 20..30, 30..40, 40+]
    let mut q10_reads = 0usize;
    let mut q20_reads = 0usize;
    let mut q30_reads = 0usize;
    let mut lengths: Vec<usize> = Vec::with_capacity(per_read.len());

    let mut min_counts: HashMap<u64, Vec<usize>> = HashMap::new();
    let mut total_minimizer_hits = 0u64;

    for (i, r) in per_read.iter_mut().enumerate() {
        lengths.push(r.length);
        total_bases += r.length as u64;
        total_gc += r.gc_count as u64;
        total_q_sum += r.q_sum;
        total_q_count += r.q_count;
        for (q, &c) in r.q_hist.iter().enumerate() {
            if c == 0 {
                continue;
            }
            let bin = if q < 10 {
                0
            } else if q < 20 {
                1
            } else if q < 30 {
                2
            } else if q < 40 {
                3
            } else {
                4
            };
            q_bins[bin] += c;
        }
        if has_qual {
            if r.mean_q >= 10.0 {
                q10_reads += 1;
            }
            if r.mean_q >= 20.0 {
                q20_reads += 1;
            }
            if r.mean_q >= 30.0 {
                q30_reads += 1;
            }
        }

        if r.length < cfg.min_len {
            r.status = TriageStatus::LowLength;
            filtered_low_len += 1;
        } else if has_qual && r.mean_q < cfg.min_q {
            r.status = TriageStatus::LowQuality;
            filtered_low_q += 1;
        } else if !seen_hashes.insert(r.seq_hash) {
            r.status = TriageStatus::Duplicate;
            filtered_duplicate += 1;
        } else {
            r.status = TriageStatus::Keep;
            kept_reads += 1;
            kept_bases += r.length as u64;
            for &mh in &r.minimizers {
                total_minimizer_hits += 1;
                min_counts.entry(mh).or_default().push(i);
            }
        }
    }

    lengths.sort_unstable_by(|a, b| b.cmp(a));
    let total_reads = per_read.len();
    let max_len = lengths.first().copied().unwrap_or(0);
    let min_len = lengths.last().copied().unwrap_or(0);
    let mean_len = if total_reads > 0 {
        total_bases as f64 / total_reads as f64
    } else {
        0.0
    };
    let median_len = if lengths.is_empty() {
        0.0
    } else if lengths.len() % 2 == 1 {
        lengths[lengths.len() / 2] as f64
    } else {
        (lengths[lengths.len() / 2 - 1] + lengths[lengths.len() / 2]) as f64 / 2.0
    };
    let (n50, l50) = compute_nxx(&lengths, total_bases, 50);
    let (n90, l90) = compute_nxx(&lengths, total_bases, 90);
    let gc_frac = if total_bases > 0 {
        total_gc as f64 / total_bases as f64
    } else {
        0.0
    };
    let mean_base_q = if total_q_count > 0 {
        total_q_sum as f64 / total_q_count as f64
    } else {
        0.0
    };
    let q10_read_frac = if total_reads > 0 {
        q10_reads as f64 / total_reads as f64
    } else {
        0.0
    };
    let q20_read_frac = if total_reads > 0 {
        q20_reads as f64 / total_reads as f64
    } else {
        0.0
    };
    let q30_read_frac = if total_reads > 0 {
        q30_reads as f64 / total_reads as f64
    } else {
        0.0
    };

    let distinct_minimizers = min_counts.len() as u64;
    let mut singleton_minimizers = 0u64;
    let mut solid_minimizers = 0u64;
    let mut solid_cov_sum = 0u64;
    let mut cov_hist: HashMap<u64, u64> = HashMap::new();
    let mut repeat_masked_minimizers = 0usize;

    for list in min_counts.values() {
        let cov = list.len() as u64;
        *cov_hist.entry(cov).or_insert(0) += 1;
        if cov == 1 {
            singleton_minimizers += 1;
        } else {
            solid_minimizers += 1;
            solid_cov_sum += cov;
        }
        if list.len() > cfg.max_bucket {
            repeat_masked_minimizers += 1;
        }
    }

    let mut peak_coverage = 0u64;
    let mut peak_count = 0u64;
    for (&cov, &cnt) in &cov_hist {
        if cov >= 2 && (cnt > peak_count || (cnt == peak_count && cov < peak_coverage)) {
            peak_count = cnt;
            peak_coverage = cov;
        }
    }
    if peak_coverage == 0 && distinct_minimizers > 0 {
        peak_coverage = 1;
    }

    let singleton_frac = if distinct_minimizers > 0 {
        singleton_minimizers as f64 / distinct_minimizers as f64
    } else {
        0.0
    };
    let mean_solid_coverage = if solid_minimizers > 0 {
        solid_cov_sum as f64 / solid_minimizers as f64
    } else {
        0.0
    };
    let est_genome_size_bp = if peak_coverage > 0 {
        kept_bases / peak_coverage
    } else {
        0
    };

    // Build deterministic read-overlap graph over kept reads.
    let mut kept_map = vec![usize::MAX; total_reads];
    let mut kept_idx = 0usize;
    for (i, r) in per_read.iter().enumerate() {
        if r.status == TriageStatus::Keep {
            kept_map[i] = kept_idx;
            kept_idx += 1;
        }
    }

    let mut uf = UnionFind::new(kept_reads);
    let mut degrees = vec![0usize; kept_reads];
    let mut edges = 0usize;

    let mut seen_stamp = vec![0u32; kept_reads];
    let mut shared_counts = vec![0u32; kept_reads];
    let mut touched: Vec<usize> = Vec::new();
    let mut stamp: u32 = 0;

    for (orig_i, r) in per_read.iter().enumerate() {
        let ki = kept_map[orig_i];
        if ki == usize::MAX {
            continue;
        }
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            seen_stamp.fill(0);
            stamp = 1;
        }
        touched.clear();

        for &mh in &r.minimizers {
            let Some(bucket) = min_counts.get(&mh) else {
                continue;
            };
            if bucket.len() > cfg.max_bucket {
                continue;
            }
            for &orig_j in bucket {
                if orig_j <= orig_i {
                    continue;
                }
                let kj = kept_map[orig_j];
                if kj == usize::MAX {
                    continue;
                }
                if seen_stamp[kj] != stamp {
                    seen_stamp[kj] = stamp;
                    shared_counts[kj] = 1;
                    touched.push(kj);
                } else {
                    shared_counts[kj] += 1;
                }
            }
        }

        for &kj in &touched {
            if (shared_counts[kj] as usize) >= cfg.min_shared {
                edges += 1;
                degrees[ki] += 1;
                degrees[kj] += 1;
                uf.union(ki, kj);
            }
        }
    }

    let mut comp_roots: HashSet<usize> = HashSet::new();
    let mut isolated = 0usize;
    let mut tips = 0usize;
    let mut internal = 0usize;
    let mut branching = 0usize;
    let mut max_degree = 0usize;
    let mut deg_sum = 0usize;
    for (ki, &d) in degrees.iter().enumerate() {
        comp_roots.insert(uf.find(ki));
        deg_sum += d;
        if d > max_degree {
            max_degree = d;
        }
        match d {
            0 => isolated += 1,
            1 => tips += 1,
            2 => internal += 1,
            _ => branching += 1,
        }
    }
    let mean_degree = if kept_reads > 0 {
        deg_sum as f64 / kept_reads as f64
    } else {
        0.0
    };
    let bubble_risk_frac = if kept_reads > 0 {
        branching as f64 / kept_reads as f64
    } else {
        0.0
    };

    ProfileReport {
        input_path: input_path.to_string(),
        format: format.to_string(),
        device,
        threads_used,
        total_reads,
        kept_reads,
        filtered_low_len,
        filtered_low_q,
        filtered_duplicate,
        total_bases,
        kept_bases,
        min_len,
        max_len,
        mean_len,
        median_len,
        n50,
        l50,
        n90,
        l90,
        gc_frac,
        has_qual,
        mean_base_q,
        q10_read_frac,
        q20_read_frac,
        q30_read_frac,
        q_bins,
        sketch: SketchSummary {
            k: cfg.k,
            w: cfg.w,
            total_minimizer_hits,
            distinct_minimizers,
            singleton_minimizers,
            singleton_frac,
            solid_minimizers,
            peak_coverage,
            mean_solid_coverage,
            est_genome_size_bp,
        },
        graph: GraphQcSummary {
            nodes: kept_reads,
            edges,
            components: comp_roots.len(),
            repeat_masked_minimizers,
            isolated,
            tips,
            internal,
            branching,
            max_degree,
            mean_degree,
            bubble_risk_frac,
        },
        per_read,
    }
}

impl ProfileReport {
    pub fn to_json(&self) -> String {
        format!(
            concat!(
                "{{\n",
                "  \"schema\": \"long-read-asm-fast.profile.v1\",\n",
                "  \"input\": {},\n",
                "  \"format\": {},\n",
                "  \"device\": {{\"requested\":{},\"active\":{},\"fallback_used\":{},\"reason\":{}}},\n",
                "  \"threads_used\": {},\n",
                "  \"reads\": {{\n",
                "    \"total\": {},\n",
                "    \"kept\": {},\n",
                "    \"filtered_low_len\": {},\n",
                "    \"filtered_low_q\": {},\n",
                "    \"filtered_duplicate\": {},\n",
                "    \"total_bases\": {},\n",
                "    \"kept_bases\": {},\n",
                "    \"min_len\": {},\n",
                "    \"max_len\": {},\n",
                "    \"mean_len\": {:.2},\n",
                "    \"median_len\": {:.2},\n",
                "    \"n50\": {},\n",
                "    \"l50\": {},\n",
                "    \"n90\": {},\n",
                "    \"l90\": {},\n",
                "    \"gc_frac\": {:.6}\n",
                "  }},\n",
                "  \"quality\": {{\n",
                "    \"has_qual\": {},\n",
                "    \"mean_base_q\": {:.4},\n",
                "    \"q10_read_frac\": {:.6},\n",
                "    \"q20_read_frac\": {:.6},\n",
                "    \"q30_read_frac\": {:.6},\n",
                "    \"bins\": {{\"q0_9\":{},\"q10_19\":{},\"q20_29\":{},\"q30_39\":{},\"q40_plus\":{}}}\n",
                "  }},\n",
                "  \"hpc_sketch\": {{\n",
                "    \"k\": {},\n",
                "    \"w\": {},\n",
                "    \"total_minimizer_hits\": {},\n",
                "    \"distinct_minimizers\": {},\n",
                "    \"singleton_minimizers\": {},\n",
                "    \"singleton_frac\": {:.6},\n",
                "    \"solid_minimizers\": {},\n",
                "    \"peak_coverage\": {},\n",
                "    \"mean_solid_coverage\": {:.4},\n",
                "    \"est_genome_size_bp\": {}\n",
                "  }},\n",
                "  \"overlap_graph_qc\": {{\n",
                "    \"nodes\": {},\n",
                "    \"edges\": {},\n",
                "    \"components\": {},\n",
                "    \"repeat_masked_minimizers\": {},\n",
                "    \"isolated\": {},\n",
                "    \"tips\": {},\n",
                "    \"internal\": {},\n",
                "    \"branching\": {},\n",
                "    \"max_degree\": {},\n",
                "    \"mean_degree\": {:.4},\n",
                "    \"bubble_risk_frac\": {:.6}\n",
                "  }}\n",
                "}}\n"
            ),
            json_str(&self.input_path),
            json_str(&self.format),
            json_str(self.device.requested.as_str()),
            json_str(self.device.active),
            self.device.fallback_used,
            json_str(self.device.reason),
            self.threads_used,
            self.total_reads,
            self.kept_reads,
            self.filtered_low_len,
            self.filtered_low_q,
            self.filtered_duplicate,
            self.total_bases,
            self.kept_bases,
            self.min_len,
            self.max_len,
            self.mean_len,
            self.median_len,
            self.n50,
            self.l50,
            self.n90,
            self.l90,
            self.gc_frac,
            self.has_qual,
            self.mean_base_q,
            self.q10_read_frac,
            self.q20_read_frac,
            self.q30_read_frac,
            self.q_bins[0],
            self.q_bins[1],
            self.q_bins[2],
            self.q_bins[3],
            self.q_bins[4],
            self.sketch.k,
            self.sketch.w,
            self.sketch.total_minimizer_hits,
            self.sketch.distinct_minimizers,
            self.sketch.singleton_minimizers,
            self.sketch.singleton_frac,
            self.sketch.solid_minimizers,
            self.sketch.peak_coverage,
            self.sketch.mean_solid_coverage,
            self.sketch.est_genome_size_bp,
            self.graph.nodes,
            self.graph.edges,
            self.graph.components,
            self.graph.repeat_masked_minimizers,
            self.graph.isolated,
            self.graph.tips,
            self.graph.internal,
            self.graph.branching,
            self.graph.max_degree,
            self.graph.mean_degree,
            self.graph.bubble_risk_frac,
        )
    }

    pub fn to_text(&self) -> String {
        format!(
            concat!(
                "long-read-asm-fast profile\n",
                "input: {} ({})\n",
                "device: requested={} active={} fallback_used={} ({})\n",
                "threads: {}\n",
                "reads: total={} kept={} low_len={} low_q={} dup={}\n",
                "bases: total={} kept={} gc={:.4}\n",
                "length: min={} max={} mean={:.1} median={:.1} N50={} (L50={}) N90={} (L90={})\n",
                "quality: has_qual={} mean_q={:.2} Q10={:.3} Q20={:.3} Q30={:.3}\n",
                "hpc_sketch(k={},w={}): hits={} distinct={} singletons={} ({:.3}) peak_cov={} est_genome_bp={}\n",
                "graph_qc: nodes={} edges={} components={} repeat_masked={} isolated={} tips={} internal={} branching={} bubble_risk={:.4}\n"
            ),
            self.input_path,
            self.format,
            self.device.requested.as_str(),
            self.device.active,
            self.device.fallback_used,
            self.device.reason,
            self.threads_used,
            self.total_reads,
            self.kept_reads,
            self.filtered_low_len,
            self.filtered_low_q,
            self.filtered_duplicate,
            self.total_bases,
            self.kept_bases,
            self.gc_frac,
            self.min_len,
            self.max_len,
            self.mean_len,
            self.median_len,
            self.n50,
            self.l50,
            self.n90,
            self.l90,
            self.has_qual,
            self.mean_base_q,
            self.q10_read_frac,
            self.q20_read_frac,
            self.q30_read_frac,
            self.sketch.k,
            self.sketch.w,
            self.sketch.total_minimizer_hits,
            self.sketch.distinct_minimizers,
            self.sketch.singleton_minimizers,
            self.sketch.singleton_frac,
            self.sketch.peak_coverage,
            self.sketch.est_genome_size_bp,
            self.graph.nodes,
            self.graph.edges,
            self.graph.components,
            self.graph.repeat_masked_minimizers,
            self.graph.isolated,
            self.graph.tips,
            self.graph.internal,
            self.graph.branching,
            self.graph.bubble_risk_frac,
        )
    }

    pub fn to_read_tsv(&self) -> String {
        let mut out = String::with_capacity(self.per_read.len() * 64 + 64);
        out.push_str("read_idx\tread_id\tlength\thpc_length\tgc_frac\tmean_q\tn_minimizers\tstatus\n");
        for r in &self.per_read {
            let gc = if r.length > 0 {
                r.gc_count as f64 / r.length as f64
            } else {
                0.0
            };
            out.push_str(&format!(
                "{}\t{}\t{}\t{}\t{:.4}\t{:.2}\t{}\t{}\n",
                r.index,
                r.id,
                r.length,
                r.hpc_length,
                gc,
                r.mean_q,
                r.minimizers.len(),
                r.status.as_str()
            ));
        }
        out
    }
}
