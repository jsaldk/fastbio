use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

#[derive(Default, Clone)]
pub struct MergeStats {
    pub pairs: u64,
    pub joined: u64,
    pub ambiguous: u64,
    pub no_solution: u64,
    pub too_short: u64,
    pub ihist: Vec<u64>,
    pub adapter1_counts: Vec<[u64; 4]>,
    pub adapter2_counts: Vec<[u64; 4]>,
}

impl MergeStats {
    #[inline]
    pub fn record_insert(&mut self, insert: usize) {
        if insert >= self.ihist.len() {
            self.ihist.resize(insert + 1, 0);
        }
        self.ihist[insert] += 1;
    }

    #[inline]
    pub fn record_adapter(counts: &mut Vec<[u64; 4]>, seq: &[u8]) {
        if seq.len() > counts.len() {
            counts.resize(seq.len(), [0; 4]);
        }
        for (i, &b) in seq.iter().enumerate() {
            let idx = match b {
                b'A' | b'a' => 0,
                b'C' | b'c' => 1,
                b'G' | b'g' => 2,
                b'T' | b't' => 3,
                _ => continue,
            };
            counts[i][idx] += 1;
        }
    }

    pub fn merge_from(&mut self, other: &MergeStats) {
        self.pairs += other.pairs;
        self.joined += other.joined;
        self.ambiguous += other.ambiguous;
        self.no_solution += other.no_solution;
        self.too_short += other.too_short;

        if other.ihist.len() > self.ihist.len() {
            self.ihist.resize(other.ihist.len(), 0);
        }
        for (i, &c) in other.ihist.iter().enumerate() {
            self.ihist[i] += c;
        }

        if other.adapter1_counts.len() > self.adapter1_counts.len() {
            self.adapter1_counts.resize(other.adapter1_counts.len(), [0; 4]);
        }
        for (i, row) in other.adapter1_counts.iter().enumerate() {
            for (b, &cnt) in row.iter().enumerate() {
                self.adapter1_counts[i][b] += cnt;
            }
        }

        if other.adapter2_counts.len() > self.adapter2_counts.len() {
            self.adapter2_counts.resize(other.adapter2_counts.len(), [0; 4]);
        }
        for (i, row) in other.adapter2_counts.iter().enumerate() {
            for (b, &cnt) in row.iter().enumerate() {
                self.adapter2_counts[i][b] += cnt;
            }
        }
    }

    pub fn summary_metrics(&self) -> HistSummary {
        let total = self.joined;
        if total == 0 {
            return HistSummary::default();
        }
        let mut sum: f64 = 0.0;
        let mut mode_len: usize = 0;
        let mut mode_cnt: u64 = 0;
        let mut min_ins = usize::MAX;
        let mut max_ins = 0usize;

        for (len, &cnt) in self.ihist.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            if len < min_ins {
                min_ins = len;
            }
            if len > max_ins {
                max_ins = len;
            }
            sum += (len as f64) * (cnt as f64);
            if cnt > mode_cnt {
                mode_cnt = cnt;
                mode_len = len;
            }
        }
        let mean = sum / (total as f64);

        let mut var_sum: f64 = 0.0;
        for (len, &cnt) in self.ihist.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            let diff = (len as f64) - mean;
            var_sum += diff * diff * (cnt as f64);
        }
        let stdev = (var_sum / (total as f64)).sqrt();

        // Median: first insert size reaching >= half of merged reads (matching BBMerge)
        let half = total.div_ceil(2);
        let mut cum = 0u64;
        let mut median = 0usize;
        for (len, &cnt) in self.ihist.iter().enumerate() {
            cum += cnt;
            if cum >= half {
                median = len;
                break;
            }
        }

        let pct = if self.pairs > 0 {
            100.0 * (total as f64) / (self.pairs as f64)
        } else {
            0.0
        };

        HistSummary {
            mean,
            median,
            mode: mode_len,
            stdev,
            percent_of_pairs: pct,
            min_ins: if min_ins == usize::MAX { 0 } else { min_ins },
            max_ins,
        }
    }

    pub fn write_ihist(&self, path: &Path, show_stats: bool) -> Result<(), String> {
        let f = File::create(path)
            .map_err(|e| format!("failed to create ihist {}: {e}", path.display()))?;
        let mut w = BufWriter::new(f);
        if show_stats {
            let s = self.summary_metrics();
            writeln!(w, "#Mean\t{:.3}", s.mean).map_err(|e| e.to_string())?;
            writeln!(w, "#Median\t{}", s.median).map_err(|e| e.to_string())?;
            writeln!(w, "#Mode\t{}", s.mode).map_err(|e| e.to_string())?;
            writeln!(w, "#STDev\t{:.3}", s.stdev).map_err(|e| e.to_string())?;
            writeln!(w, "#PercentOfPairs\t{:.3}", s.percent_of_pairs)
                .map_err(|e| e.to_string())?;
        }
        writeln!(w, "#InsertSize\tCount").map_err(|e| e.to_string())?;
        for (len, &cnt) in self.ihist.iter().enumerate() {
            if cnt > 0 {
                writeln!(w, "{len}\t{cnt}").map_err(|e| e.to_string())?;
            }
        }
        w.flush().map_err(|e| e.to_string())
    }

    pub fn write_outadapter(&self, path: &Path) -> Result<(), String> {
        let f = File::create(path)
            .map_err(|e| format!("failed to create outadapter {}: {e}", path.display()))?;
        let mut w = BufWriter::new(f);
        let a1 = consensus_adapter(&self.adapter1_counts);
        let a2 = consensus_adapter(&self.adapter2_counts);
        writeln!(w, ">Read1_adapter").map_err(|e| e.to_string())?;
        writeln!(w, "{a1}").map_err(|e| e.to_string())?;
        writeln!(w, ">Read2_adapter").map_err(|e| e.to_string())?;
        writeln!(w, "{a2}").map_err(|e| e.to_string())?;
        w.flush().map_err(|e| e.to_string())
    }
}

#[derive(Default, Debug, Clone, Copy)]
pub struct HistSummary {
    pub mean: f64,
    pub median: usize,
    pub mode: usize,
    pub stdev: f64,
    pub percent_of_pairs: f64,
    pub min_ins: usize,
    pub max_ins: usize,
}

fn consensus_adapter(counts: &[[u64; 4]]) -> String {
    if counts.is_empty() {
        return "N".to_string();
    }
    // Determine max observed depth at position 0 to trim very low-coverage trailing positions
    let peak: u64 = counts
        .iter()
        .take(5)
        .map(|r| r.iter().sum::<u64>())
        .max()
        .unwrap_or(0);
    if peak == 0 {
        return "N".to_string();
    }
    let min_cov = (peak / 20).max(1);
    let mut last_good = 0usize;
    for (i, row) in counts.iter().enumerate() {
        let tot: u64 = row.iter().sum();
        if tot >= min_cov {
            last_good = i + 1;
        }
    }
    if last_good == 0 {
        return "N".to_string();
    }
    let bases = [b'A', b'C', b'G', b'T'];
    let mut out = String::with_capacity(last_good);
    for row in &counts[..last_good] {
        let tot: u64 = row.iter().sum();
        if tot == 0 {
            out.push('N');
            continue;
        }
        let mut best_b = 0usize;
        let mut best_c = 0u64;
        for (b, &c) in row.iter().enumerate() {
            if c > best_c {
                best_c = c;
                best_b = b;
            }
        }
        if best_c * 2 > tot {
            out.push(bases[best_b] as char);
        } else {
            out.push('N');
        }
    }
    while out.ends_with('N') {
        out.pop();
    }
    if out.is_empty() {
        "N".to_string()
    } else {
        out
    }
}
