use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufWriter, Write};

use rayon::prelude::*;

use crate::bam::{
    BamRecRef, BAM_FDUP, BAM_FMREVERSE, BAM_FMUNMAP, BAM_FPAIRED, BAM_FQCFAIL, BAM_FREAD1,
    BAM_FREVERSE, BAM_FSECONDARY, BAM_FSUPPLEMENTARY, BAM_FUNMAP,
};
use crate::cli::PicardArgs;
use crate::io_util::{init_thread_pool, AlignmentInput};
use crate::metrics::{format_picard_float, write_picard_metrics_header};

const DENSE_ISIZE_CAP: usize = 2048;

struct DenseHist {
    bins: Vec<u64>,
    overflow: BTreeMap<i32, u64>,
}

impl Default for DenseHist {
    fn default() -> Self {
        Self {
            bins: vec![0u64; DENSE_ISIZE_CAP],
            overflow: BTreeMap::new(),
        }
    }
}

impl DenseHist {
    #[inline]
    fn inc(&mut self, val: i32) {
        if val >= 0 && (val as usize) < DENSE_ISIZE_CAP {
            self.bins[val as usize] += 1;
        } else {
            *self.overflow.entry(val).or_insert(0) += 1;
        }
    }

    fn merge(&mut self, other: DenseHist) {
        for (a, b) in self.bins.iter_mut().zip(other.bins.iter()) {
            *a += *b;
        }
        for (k, v) in other.overflow {
            *self.overflow.entry(k).or_insert(0) += v;
        }
    }

    fn into_btree(self) -> BTreeMap<i32, u64> {
        let mut m = self.overflow;
        for (i, c) in self.bins.into_iter().enumerate() {
            if c > 0 {
                *m.entry(i as i32).or_insert(0) += c;
            }
        }
        m
    }
}

#[derive(Default)]
struct HistAccum {
    fr: DenseHist,
    rf: DenseHist,
    tandem: DenseHist,
}

impl HistAccum {
    fn merge(&mut self, other: HistAccum) {
        self.fr.merge(other.fr);
        self.rf.merge(other.rf);
        self.tandem.merge(other.tandem);
    }
}

pub fn run(raw_args: &[String]) -> io::Result<()> {
    let args = PicardArgs::parse(raw_args, &[("LEVEL", "METRIC_ACCUMULATION_LEVEL")])?;
    if args.help {
        println!(
            "USAGE: CollectInsertSizeMetrics INPUT=<in.bam> OUTPUT=<metrics.txt> [HISTOGRAM_FILE=<hist.pdf>] [DEVIATIONS=10.0] [MINIMUM_PCT=0.05] [INCLUDE_DUPLICATES=false]"
        );
        return Ok(());
    }
    let global = args.global_opts()?;
    init_thread_pool(global.threads);

    let input_path = args.require_str("INPUT")?;
    let output_path = args.require_str("OUTPUT")?;
    let _hist_pdf = args.get_str("HISTOGRAM_FILE"); // accepted gracefully without requiring R/Java
    let deviations = args.get_f64("DEVIATIONS", 10.0)?;
    let minimum_pct = args.get_f64("MINIMUM_PCT", 0.05)?;
    let include_dups = args.get_bool("INCLUDE_DUPLICATES", false)?;
    let stop_after = args.get_usize("STOP_AFTER", 0)?;

    let mut input = AlignmentInput::open(&input_path, global.threads)?;
    let mut accum = HistAccum::default();
    let mut seen: usize = 0;

    if global.threads > 1 && stop_after == 0 {
        input.for_each_batch(|slab, spans| {
            let chunk_sz = (spans.len() / (global.threads * 2)).max(1024);
            let local = spans
                .par_chunks(chunk_sz)
                .map(|chunk| {
                    let mut h = HistAccum::default();
                    for &(s, e) in chunk {
                        let rec = BamRecRef::from_validated(&slab[s..e]);
                        observe_record(rec, include_dups, &mut h);
                    }
                    h
                })
                .reduce(HistAccum::default, |mut a, b| {
                    a.merge(b);
                    a
                });
            accum.merge(local);
            Ok(())
        })?;
    } else {
        input.for_each_record(|rec| {
            if stop_after > 0 && seen >= stop_after {
                return Ok(());
            }
            seen += 1;
            observe_record(rec, include_dups, &mut accum);
            Ok(())
        })?;
    }

    let fr_map = accum.fr.into_btree();
    let rf_map = accum.rf.into_btree();
    let tandem_map = accum.tandem.into_btree();

    let total_pairs: u64 = fr_map.values().sum::<u64>()
        + rf_map.values().sum::<u64>()
        + tandem_map.values().sum::<u64>();

    let cmd_str = crate::cli::format_deterministic_cmd("CollectInsertSizeMetrics", raw_args);
    let f = File::create(&output_path)?;
    let mut w = BufWriter::new(f);
    write_picard_metrics_header(&mut w, &cmd_str, "picard.analysis.InsertSizeMetrics")?;
    writeln!(
        w,
        "MEDIAN_INSERT_SIZE\tMODE_INSERT_SIZE\tMEDIAN_ABSOLUTE_DEVIATION\tMIN_INSERT_SIZE\tMAX_INSERT_SIZE\tMEAN_INSERT_SIZE\tSTANDARD_DEVIATION\tREAD_PAIRS\tPAIR_ORIENTATION\tWIDTH_OF_10_PERCENT\tWIDTH_OF_20_PERCENT\tWIDTH_OF_30_PERCENT\tWIDTH_OF_40_PERCENT\tWIDTH_OF_50_PERCENT\tWIDTH_OF_60_PERCENT\tWIDTH_OF_70_PERCENT\tWIDTH_OF_80_PERCENT\tWIDTH_OF_90_PERCENT\tWIDTH_OF_95_PERCENT\tWIDTH_OF_99_PERCENT\tSAMPLE\tLIBRARY\tREAD_GROUP"
    )?;

    let mut emitted_hists: Vec<(&str, BTreeMap<i32, u64>)> = Vec::new();
    for (orient_name, col_suffix, hist) in [
        ("FR", "fr_count", &fr_map),
        ("RF", "rf_count", &rf_map),
        ("TANDEM", "tandem_count", &tandem_map),
    ] {
        let count: u64 = hist.values().sum();
        if count == 0 || total_pairs == 0 {
            continue;
        }
        if (count as f64) / (total_pairs as f64) < minimum_pct {
            continue;
        }

        let stats = compute_insert_stats(hist, count, deviations);
        writeln!(
            w,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t\t\t",
            format_picard_float(stats.median),
            stats.mode,
            format_picard_float(stats.mad),
            stats.min_val,
            stats.max_val,
            format_picard_float(stats.mean),
            format_picard_float(stats.sd),
            count,
            orient_name,
            stats.widths[0],
            stats.widths[1],
            stats.widths[2],
            stats.widths[3],
            stats.widths[4],
            stats.widths[5],
            stats.widths[6],
            stats.widths[7],
            stats.widths[8],
            stats.widths[9],
            stats.widths[10],
        )?;
        emitted_hists.push((col_suffix, stats.trimmed_hist));
    }

    if !emitted_hists.is_empty() {
        writeln!(w)?;
        writeln!(w, "## HISTOGRAM\tjava.lang.Integer")?;
        write!(w, "insert_size")?;
        for &(suf, _) in &emitted_hists {
            write!(w, "\tAll_Reads.{}", suf)?;
        }
        writeln!(w)?;

        let mut all_keys: Vec<i32> = emitted_hists
            .iter()
            .flat_map(|(_, h)| h.keys().copied())
            .collect();
        all_keys.sort_unstable();
        all_keys.dedup();
        for k in all_keys {
            write!(w, "{}", k)?;
            for (_, h) in &emitted_hists {
                write!(w, "\t{}", h.get(&k).copied().unwrap_or(0))?;
            }
            writeln!(w)?;
        }
    }
    w.flush()
}

#[inline]
fn observe_record(rec: BamRecRef<'_>, include_dups: bool, accum: &mut HistAccum) {
    let flag = rec.flag();
    if (flag & BAM_FPAIRED) == 0
        || (flag & BAM_FREAD1) == 0
        || (flag & (BAM_FUNMAP | BAM_FMUNMAP | BAM_FSECONDARY | BAM_FSUPPLEMENTARY | BAM_FQCFAIL))
            != 0
    {
        return;
    }
    if !include_dups && (flag & BAM_FDUP) != 0 {
        return;
    }
    let tid = rec.tid();
    if tid < 0 || tid != rec.mtid() {
        return;
    }
    let tlen = rec.tlen();
    if tlen == 0 {
        return;
    }
    let isize_val = tlen.abs();
    let is_rev = (flag & BAM_FREVERSE) != 0;
    let mate_rev = (flag & BAM_FMREVERSE) != 0;
    if is_rev == mate_rev {
        accum.tandem.inc(isize_val);
    } else if (tlen > 0) != is_rev {
        accum.fr.inc(isize_val);
    } else {
        accum.rf.inc(isize_val);
    }
}

struct InsertStats {
    median: f64,
    mode: i32,
    mad: f64,
    min_val: i32,
    max_val: i32,
    mean: f64,
    sd: f64,
    widths: [i32; 11],
    trimmed_hist: BTreeMap<i32, u64>,
}

fn compute_insert_stats(hist: &BTreeMap<i32, u64>, total: u64, deviations: f64) -> InsertStats {
    let min_val = *hist.keys().next().unwrap_or(&0);
    let max_val = *hist.keys().next_back().unwrap_or(&0);

    let mut mode = min_val;
    let mut mode_cnt = 0u64;
    for (&k, &c) in hist {
        if c > mode_cnt {
            mode_cnt = c;
            mode = k;
        }
    }

    let median = histogram_median(hist, total);

    // MAD = median(|x - median|)
    let mut abs_devs: BTreeMap<i64, u64> = BTreeMap::new();
    let med_x2 = (median * 2.0).round() as i64;
    for (&k, &c) in hist {
        let d_x2 = ((k as i64) * 2 - med_x2).abs();
        *abs_devs.entry(d_x2).or_insert(0) += c;
    }
    let mad = histogram_median_i64(&abs_devs, total) / 2.0;

    // Trimmed range for mean, SD, and printed histogram
    let (low_cut, high_cut) = if deviations > 0.0 {
        let spread = mad.max(1.0) * deviations;
        (median - spread, median + spread)
    } else {
        (f64::NEG_INFINITY, f64::INFINITY)
    };

    let mut trimmed_hist = BTreeMap::new();
    let mut trim_n = 0u64;
    let mut trim_sum = 0.0f64;
    for (&k, &c) in hist {
        let kf = k as f64;
        if kf >= low_cut && kf <= high_cut {
            trimmed_hist.insert(k, c);
            trim_n += c;
            trim_sum += kf * (c as f64);
        }
    }
    let mean = if trim_n > 0 {
        trim_sum / (trim_n as f64)
    } else {
        0.0
    };
    let sd = if trim_n > 1 {
        let mut sq = 0.0f64;
        for (&k, &c) in &trimmed_hist {
            let d = (k as f64) - mean;
            sq += d * d * (c as f64);
        }
        (sq / ((trim_n - 1) as f64)).sqrt()
    } else {
        0.0
    };

    // WIDTH_OF_XX_PERCENT (10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 99)
    let pcts = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99];
    let mut widths = [0i32; 11];
    // Expand window symmetrically around median
    let mut dist_counts: BTreeMap<i32, u64> = BTreeMap::new();
    let med_lo = median.floor() as i32;
    let med_hi = median.ceil() as i32;
    for (&k, &c) in hist {
        let d = if k < med_lo {
            med_lo - k
        } else if k > med_hi {
            k - med_hi
        } else {
            0
        };
        *dist_counts.entry(d).or_insert(0) += c;
    }
    let base_width = med_hi - med_lo + 1;
    let mut cum = 0u64;
    let mut pct_idx = 0usize;
    for (d, c) in dist_counts {
        cum += c;
        let frac = (cum as f64) / (total as f64);
        while pct_idx < pcts.len() && frac >= pcts[pct_idx] - 1e-12 {
            widths[pct_idx] = base_width + 2 * d;
            pct_idx += 1;
        }
    }

    InsertStats {
        median,
        mode,
        mad,
        min_val,
        max_val,
        mean,
        sd,
        widths,
        trimmed_hist,
    }
}

fn histogram_median(hist: &BTreeMap<i32, u64>, total: u64) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let mid1 = (total - 1) / 2;
    let mid2 = total / 2;
    let mut v1 = 0i32;
    let mut v2 = 0i32;
    let mut cum = 0u64;
    let mut got1 = false;
    for (&k, &c) in hist {
        cum += c;
        if !got1 && cum > mid1 {
            v1 = k;
            got1 = true;
        }
        if cum > mid2 {
            v2 = k;
            break;
        }
    }
    (v1 as f64 + v2 as f64) / 2.0
}

fn histogram_median_i64(hist: &BTreeMap<i64, u64>, total: u64) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let mid1 = (total - 1) / 2;
    let mid2 = total / 2;
    let mut v1 = 0i64;
    let mut v2 = 0i64;
    let mut cum = 0u64;
    let mut got1 = false;
    for (&k, &c) in hist {
        cum += c;
        if !got1 && cum > mid1 {
            v1 = k;
            got1 = true;
        }
        if cum > mid2 {
            v2 = k;
            break;
        }
    }
    (v1 as f64 + v2 as f64) / 2.0
}
