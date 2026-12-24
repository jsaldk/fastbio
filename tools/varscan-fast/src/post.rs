//! Post-calling tools: `filter`, `processSomatic`, and `readcounts`.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use crate::mmap::InputBytes;
use crate::pileup::{self, AlleleKind};
use crate::stats;

#[derive(Clone, Debug)]
pub struct FilterConfig {
    pub min_coverage: u32,
    pub min_reads2: u32,
    pub min_strands2: u32,
    pub min_avg_qual: u32,
    pub min_var_freq: f64,
    pub p_value: f64,
    pub indel_file: Option<String>,
    pub output_file: Option<String>,
}

impl Default for FilterConfig {
    fn default() -> Self {
        Self {
            min_coverage: 10,
            min_reads2: 2,
            min_strands2: 1,
            min_avg_qual: 15,
            min_var_freq: 0.20,
            p_value: 0.10,
            indel_file: None,
            output_file: None,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct FilterSummary {
    pub entries: u64,
    pub failed_cov: u64,
    pub failed_reads2: u64,
    pub failed_strands: u64,
    pub failed_qual: u64,
    pub failed_freq: u64,
    pub failed_pval: u64,
    pub near_indel: u64,
    pub passed: u64,
}

fn load_indel_exclusion_positions(path: &str) -> Result<HashSet<(String, u32)>, String> {
    let bytes = InputBytes::from_path(Path::new(path))
        .map_err(|e| format!("failed to open indel file '{path}': {e}"))?;
    let mut set = HashSet::new();
    let mut cols: Vec<&[u8]> = Vec::with_capacity(20);
    for (idx, raw) in bytes.as_slice().split(|&b| b == b'\n').enumerate() {
        let line = pileup::trim_line(raw);
        if line.is_empty() || line[0] == b'#' {
            continue;
        }
        pileup::split_tabs(line, &mut cols);
        if cols.len() < 2 {
            continue;
        }
        if idx == 0
            && (cols[0].eq_ignore_ascii_case(b"chrom") || cols[1].eq_ignore_ascii_case(b"position"))
        {
            continue;
        }
        if let (Ok(chr), Some(pos)) = (std::str::from_utf8(cols[0]), pileup::parse_u32(cols[1])) {
            let chr_s = chr.to_string();
            if pos > 0 {
                set.insert((chr_s.clone(), pos - 1));
            }
            set.insert((chr_s.clone(), pos));
            set.insert((chr_s, pos + 1));
        }
    }
    Ok(set)
}

fn parse_pct_to_frac(s: &str) -> Option<f64> {
    let t = s.trim();
    if let Some(num) = t.strip_suffix('%') {
        num.parse::<f64>().ok().map(|v| v / 100.0)
    } else {
        t.parse::<f64>().ok()
    }
}

pub fn run_filter<W: Write>(
    data: &[u8],
    cfg: &FilterConfig,
    w: &mut W,
) -> Result<FilterSummary, String> {
    let indel_excl = if let Some(ref p) = cfg.indel_file {
        load_indel_exclusion_positions(p)?
    } else {
        HashSet::new()
    };

    let mut summary = FilterSummary::default();
    let mut cols: Vec<&[u8]> = Vec::with_capacity(24);
    let mut out = String::with_capacity(65536);

    for (line_idx, raw) in data.split(|&b| b == b'\n').enumerate() {
        let line = pileup::trim_line(raw);
        if line.is_empty() {
            continue;
        }
        if line[0] == b'#' {
            out.push_str(&String::from_utf8_lossy(line));
            out.push('\n');
            continue;
        }
        pileup::split_tabs(line, &mut cols);
        if line_idx == 0
            && cols.len() >= 2
            && (cols[0].eq_ignore_ascii_case(b"chrom") || cols[1].eq_ignore_ascii_case(b"position"))
        {
            out.push_str(&String::from_utf8_lossy(line));
            out.push('\n');
            continue;
        }
        if cols.len() < 12 {
            return Err(format!(
                "corrupt variant line in filter (expected >= 12 columns, got {})",
                cols.len()
            ));
        }
        summary.entries += 1;

        let chrom = std::str::from_utf8(cols[0]).map_err(|_| "non-UTF8 chrom".to_string())?;
        let pos = pileup::parse_u32(cols[1]).ok_or_else(|| "invalid position in filter".to_string())?;
        let ref_s = std::str::from_utf8(cols[2]).unwrap_or("");
        let cons_s = std::str::from_utf8(cols[3]).unwrap_or("");
        let reads1 = pileup::parse_u32(cols[4])
            .ok_or_else(|| format!("invalid Reads1 '{}'", String::from_utf8_lossy(cols[4])))?;
        let reads2 = pileup::parse_u32(cols[5])
            .ok_or_else(|| format!("invalid Reads2 '{}'", String::from_utf8_lossy(cols[5])))?;
        let freq_s = std::str::from_utf8(cols[6]).unwrap_or("0%");
        let freq = parse_pct_to_frac(freq_s).unwrap_or(0.0);
        let strands2 = pileup::parse_u32(cols[8]).unwrap_or(0);
        let qual2 = pileup::parse_u32(cols[10]).unwrap_or(0);
        let pval_s = std::str::from_utf8(cols[11]).unwrap_or("1.0");
        let pval = pval_s.trim().parse::<f64>().unwrap_or(1.0);

        if cons_s.eq_ignore_ascii_case("N") || cons_s == ref_s {
            continue;
        }
        let cov = reads1 + reads2;
        if cov < cfg.min_coverage {
            summary.failed_cov += 1;
            continue;
        }
        if reads2 < cfg.min_reads2 {
            summary.failed_reads2 += 1;
            continue;
        }
        if strands2 < cfg.min_strands2 {
            summary.failed_strands += 1;
            continue;
        }
        if qual2 < cfg.min_avg_qual {
            summary.failed_qual += 1;
            continue;
        }
        if freq < cfg.min_var_freq {
            summary.failed_freq += 1;
            continue;
        }
        // VarScan 2.3.7 only filters p-value if pval <= 0.98? Wait: in Probe C pileup2snp has pval=0.98
        // and filter with default p-value=0.1 STILL PASSED all rows with pval=0.98!
        // Because in VarScan 2.3.7, `0.98` is the sentinel "no p-value calculated" value!
        if (pval - 0.98).abs() > 1e-12 && pval > cfg.p_value {
            summary.failed_pval += 1;
            continue;
        }
        if !indel_excl.is_empty() && indel_excl.contains(&(chrom.to_string(), pos)) {
            summary.near_indel += 1;
            continue;
        }

        summary.passed += 1;
        out.push_str(std::str::from_utf8(line).unwrap_or(""));
        out.push('\n');
        if out.len() >= 131072 {
            w.write_all(out.as_bytes())
                .map_err(|e| format!("write error: {e}"))?;
            out.clear();
        }
    }

    if !out.is_empty() {
        w.write_all(out.as_bytes())
            .map_err(|e| format!("write error: {e}"))?;
    }
    Ok(summary)
}

#[derive(Clone, Debug)]
pub struct ProcessSomaticConfig {
    pub min_tumor_freq: f64,
    pub max_normal_freq: f64,
    pub p_value: f64,
}

impl Default for ProcessSomaticConfig {
    fn default() -> Self {
        Self {
            min_tumor_freq: 0.10,
            max_normal_freq: 0.05,
            p_value: 0.07,
        }
    }
}

fn split_base_ext(path: &str) -> (&str, &str) {
    if let Some(stem) = path.strip_suffix(".vcf") {
        (stem, ".vcf")
    } else {
        (path, "")
    }
}

pub fn run_process_somatic(
    input_path: &str,
    data: &[u8],
    cfg: &ProcessSomaticConfig,
) -> Result<(), String> {
    let (base, ext) = split_base_ext(input_path);
    let is_vcf = ext == ".vcf";

    let open_w = |suffix: &str| -> Result<BufWriter<File>, String> {
        let p = format!("{base}.{suffix}{ext}");
        let f = File::create(&p).map_err(|e| format!("failed to create '{p}': {e}"))?;
        Ok(BufWriter::with_capacity(65536, f))
    };

    let mut w_som = open_w("Somatic")?;
    let mut w_som_hc = open_w("Somatic.hc")?;
    let mut w_germ = open_w("Germline")?;
    let mut w_germ_hc = open_w("Germline.hc")?;
    let mut w_loh = open_w("LOH")?;
    let mut w_loh_hc = open_w("LOH.hc")?;

    let write_all6 = |line: &[u8],
                      w1: &mut BufWriter<File>,
                      w2: &mut BufWriter<File>,
                      w3: &mut BufWriter<File>,
                      w4: &mut BufWriter<File>,
                      w5: &mut BufWriter<File>,
                      w6: &mut BufWriter<File>|
     -> io::Result<()> {
        for w in [w1, w2, w3, w4, w5, w6] {
            w.write_all(line)?;
            w.write_all(b"\n")?;
        }
        Ok(())
    };

    let mut cols: Vec<&[u8]> = Vec::with_capacity(28);
    for (idx, raw) in data.split(|&b| b == b'\n').enumerate() {
        let line = pileup::trim_line(raw);
        if line.is_empty() {
            continue;
        }
        if is_vcf && line[0] == b'#' {
            write_all6(
                line,
                &mut w_som,
                &mut w_som_hc,
                &mut w_germ,
                &mut w_germ_hc,
                &mut w_loh,
                &mut w_loh_hc,
            )
            .map_err(|e| format!("write error: {e}"))?;
            continue;
        }
        pileup::split_tabs(line, &mut cols);
        if !is_vcf && idx == 0 && !cols.is_empty() && cols[0].eq_ignore_ascii_case(b"chrom") {
            write_all6(
                line,
                &mut w_som,
                &mut w_som_hc,
                &mut w_germ,
                &mut w_germ_hc,
                &mut w_loh,
                &mut w_loh_hc,
            )
            .map_err(|e| format!("write error: {e}"))?;
            continue;
        }

        if is_vcf {
            if cols.len() < 11 {
                continue;
            }
            let info = std::str::from_utf8(cols[7]).unwrap_or("");
            let mut ss: Option<u8> = None;
            let mut spv = 1.0f64;
            let mut gpv = 1.0f64;
            for kv in info.split(';') {
                if let Some(v) = kv.strip_prefix("SS=") {
                    ss = v.parse::<u8>().ok();
                } else if let Some(v) = kv.strip_prefix("SPV=") {
                    spv = v.parse::<f64>().unwrap_or(1.0);
                } else if let Some(v) = kv.strip_prefix("GPV=") {
                    gpv = v.parse::<f64>().unwrap_or(1.0);
                }
            }
            // Normal is col 9, Tumor is col 10; FORMAT is GT:GQ:DP:RD:AD:FREQ:DP4 -> FREQ is index 5
            let norm_s = std::str::from_utf8(cols[9]).unwrap_or("");
            let tum_s = std::str::from_utf8(cols[10]).unwrap_or("");
            let norm_freq = norm_s
                .split(':')
                .nth(5)
                .and_then(parse_pct_to_frac)
                .unwrap_or(0.0);
            let tum_freq = tum_s
                .split(':')
                .nth(5)
                .and_then(parse_pct_to_frac)
                .unwrap_or(0.0);

            match ss {
                Some(2) => {
                    w_som.write_all(line).and_then(|_| w_som.write_all(b"\n")).map_err(|e| e.to_string())?;
                    if tum_freq >= cfg.min_tumor_freq
                        && norm_freq <= cfg.max_normal_freq
                        && spv <= cfg.p_value
                    {
                        w_som_hc.write_all(line).and_then(|_| w_som_hc.write_all(b"\n")).map_err(|e| e.to_string())?;
                    }
                }
                Some(1) => {
                    w_germ.write_all(line).and_then(|_| w_germ.write_all(b"\n")).map_err(|e| e.to_string())?;
                    if gpv <= cfg.p_value {
                        w_germ_hc.write_all(line).and_then(|_| w_germ_hc.write_all(b"\n")).map_err(|e| e.to_string())?;
                    }
                }
                Some(3) => {
                    w_loh.write_all(line).and_then(|_| w_loh.write_all(b"\n")).map_err(|e| e.to_string())?;
                    if spv <= cfg.p_value {
                        w_loh_hc.write_all(line).and_then(|_| w_loh_hc.write_all(b"\n")).map_err(|e| e.to_string())?;
                    }
                }
                _ => {}
            }
        } else {
            if cols.len() < 15 {
                continue;
            }
            let status = std::str::from_utf8(cols[12]).unwrap_or("");
            let norm_freq = parse_pct_to_frac(std::str::from_utf8(cols[6]).unwrap_or("0%")).unwrap_or(0.0);
            let tum_freq = parse_pct_to_frac(std::str::from_utf8(cols[10]).unwrap_or("0%")).unwrap_or(0.0);
            let _var_p = std::str::from_utf8(cols[13])
                .unwrap_or("1.0")
                .parse::<f64>()
                .unwrap_or(1.0);
            let som_p = std::str::from_utf8(cols[14])
                .unwrap_or("1.0")
                .parse::<f64>()
                .unwrap_or(1.0);

            if status.eq_ignore_ascii_case("Somatic") {
                w_som.write_all(line).and_then(|_| w_som.write_all(b"\n")).map_err(|e| e.to_string())?;
                if tum_freq >= cfg.min_tumor_freq
                    && norm_freq <= cfg.max_normal_freq
                    && som_p <= cfg.p_value
                {
                    w_som_hc.write_all(line).and_then(|_| w_som_hc.write_all(b"\n")).map_err(|e| e.to_string())?;
                }
            } else if status.eq_ignore_ascii_case("Germline") {
                w_germ.write_all(line).and_then(|_| w_germ.write_all(b"\n")).map_err(|e| e.to_string())?;
                if som_p <= cfg.p_value {
                    w_germ_hc.write_all(line).and_then(|_| w_germ_hc.write_all(b"\n")).map_err(|e| e.to_string())?;
                }
            } else if status.eq_ignore_ascii_case("LOH") {
                w_loh.write_all(line).and_then(|_| w_loh.write_all(b"\n")).map_err(|e| e.to_string())?;
                if som_p <= cfg.p_value {
                    w_loh_hc.write_all(line).and_then(|_| w_loh_hc.write_all(b"\n")).map_err(|e| e.to_string())?;
                }
            }
        }
    }

    for w in [
        &mut w_som,
        &mut w_som_hc,
        &mut w_germ,
        &mut w_germ_hc,
        &mut w_loh,
        &mut w_loh_hc,
    ] {
        w.flush().map_err(|e| format!("flush error: {e}"))?;
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct ReadcountsConfig {
    pub variants_file: Option<String>,
    pub output_file: Option<String>,
    pub min_coverage: u32,
    pub min_base_qual: u8,
}

impl Default for ReadcountsConfig {
    fn default() -> Self {
        Self {
            variants_file: None,
            output_file: None,
            min_coverage: 1,
            min_base_qual: 20,
        }
    }
}

fn load_variants_map(path: &str) -> Result<HashMap<(String, u32), Option<String>>, String> {
    let bytes = InputBytes::from_path(Path::new(path))
        .map_err(|e| format!("failed to open variants file '{path}': {e}"))?;
    let mut map = HashMap::new();
    let mut cols: Vec<&[u8]> = Vec::with_capacity(8);
    for (idx, raw) in bytes.as_slice().split(|&b| b == b'\n').enumerate() {
        let line = pileup::trim_line(raw);
        if line.is_empty() || line[0] == b'#' {
            continue;
        }
        pileup::split_tabs(line, &mut cols);
        if cols.len() < 2 {
            continue;
        }
        if idx == 0
            && (cols[0].eq_ignore_ascii_case(b"chrom") || cols[1].eq_ignore_ascii_case(b"position"))
        {
            continue;
        }
        if let (Ok(chr), Some(pos)) = (std::str::from_utf8(cols[0]), pileup::parse_u32(cols[1])) {
            let var = if cols.len() >= 4 {
                let s = std::str::from_utf8(cols[3]).unwrap_or("").trim();
                if s.is_empty() {
                    None
                } else {
                    Some(s.to_string())
                }
            } else {
                None
            };
            map.insert((chr.to_string(), pos), var);
        }
    }
    Ok(map)
}

pub fn run_readcounts<W: Write>(
    data: &[u8],
    cfg: &ReadcountsConfig,
    w: &mut W,
) -> Result<(u64, u64), String> {
    let variants_map = if let Some(ref p) = cfg.variants_file {
        Some(load_variants_map(p)?)
    } else {
        None
    };

    writeln!(
        w,
        "chrom\tposition\tref_base\tdepth\tq20_depth\tbase:reads:strands:avg_qual:map_qual:plus_reads:minus_reads"
    )
    .map_err(|e| format!("write error: {e}"))?;

    let mut cols: Vec<&[u8]> = Vec::with_capacity(12);
    let mut out = String::with_capacity(65536);
    let mut total_pos = 0u64;
    let mut reported = 0u64;

    for raw in data.split(|&b| b == b'\n') {
        let line = pileup::trim_line(raw);
        if line.is_empty() {
            continue;
        }
        pileup::split_tabs(line, &mut cols);
        if cols.len() < 6 {
            return Err(format!(
                "corrupt pileup line in readcounts (expected >= 6 columns, got {})",
                cols.len()
            ));
        }
        total_pos += 1;
        let chrom = std::str::from_utf8(cols[0]).map_err(|_| "non-UTF8 chrom".to_string())?;
        let pos = pileup::parse_u32(cols[1]).ok_or_else(|| "invalid pos in readcounts".to_string())?;

        let target_var_opt = if let Some(ref vmap) = variants_map {
            match vmap.get(&(chrom.to_string(), pos)) {
                Some(v) => Some(v.as_deref()),
                None => continue,
            }
        } else {
            None
        };

        let ref_base = if cols[2].is_empty() { b'N' } else { cols[2][0] };
        let ref_up = ref_base.to_ascii_uppercase();
        let (d_i, b_i, q_i) = if cols.len() == 10 { (7, 8, 9) } else { (3, 4, 5) };
        let raw_depth = pileup::parse_u32(cols[d_i]).ok_or_else(|| "invalid depth".to_string())?;
        let tally = pileup::parse_sample(raw_depth, ref_up, cols[b_i], cols[q_i], cfg.min_base_qual);
        if tally.qual_depth < cfg.min_coverage {
            continue;
        }
        reported += 1;

        let r1 = tally.ref_reads();
        let r1_strands = (tally.ref_fwd > 0) as u32 + (tally.ref_rev > 0) as u32;
        let r1_q = if r1 > 0 {
            (tally.ref_qsum / r1 as u64) as u32
        } else {
            0
        };
        let r1_mq = if r1 > 0 { 1 } else { 0 };

        let _ = write!(
            out,
            "{chrom}\t{pos}\t{}\t{raw_depth}\t{}\t{}:{r1}:{r1_strands}:{r1_q}:{r1_mq}:{}:{}:{}\t",
            ref_up as char,
            tally.qual_depth,
            ref_up as char,
            tally.ref_fwd,
            tally.ref_rev,
            tally.total_indel_reads,
        );

        if let Some(Some(req_var)) = target_var_opt {
            // Variants-file mode with specified allele (matches Probe C readcounts format!)
            let req_up = req_var.to_ascii_uppercase();
            let (cnt, strands, avgq, mq, fp, fm) = if req_up.len() == 1 {
                let code = stats::base_to_code(req_up.as_bytes()[0]) as usize;
                if code < 4 {
                    let bv = tally.stats_for_allele(&AlleleKind::Snp(req_up.as_bytes()[0]));
                    let st = (bv.reads2_plus > 0) as u32 + (bv.reads2_minus > 0) as u32;
                    let m = if bv.reads2 > 0 { 1 } else { 0 };
                    (bv.reads2, st, bv.avg_qual2, m, bv.reads2_plus, bv.reads2_minus)
                } else {
                    (0, 0, 0, 0, 0, 0)
                }
            } else {
                (0, 0, 0, 0, 0, 0)
            };
            let _ = write!(out, "{req_var}\t{cnt}\t{strands}\t{avgq}\t{mq}\t{fp}\t{fm}\t");
            for ind in &tally.indels {
                let icnt = ind.count();
                if icnt > 0 {
                    let st = (ind.fwd > 0) as u32 + (ind.rev > 0) as u32;
                    let aq = (ind.qsum / icnt as u64) as u32;
                    let _ = write!(
                        out,
                        "{}:{icnt}:{st}:{aq}:1:{}:{}\t",
                        ind.format_readcounts_tag(),
                        ind.fwd,
                        ind.rev
                    );
                }
            }
        } else {
            // Report all non-ref observed bases & indels
            for i in 0..4 {
                let cnt = tally.acgt_fwd[i] + tally.acgt_rev[i];
                if cnt > 0 {
                    let b = stats::code_to_base(i as u8) as char;
                    let st = (tally.acgt_fwd[i] > 0) as u32 + (tally.acgt_rev[i] > 0) as u32;
                    let aq = (tally.acgt_qsum[i] / cnt as u64) as u32;
                    let _ = write!(
                        out,
                        "{b}:{cnt}:{st}:{aq}:1:{}:{}\t",
                        tally.acgt_fwd[i], tally.acgt_rev[i]
                    );
                }
            }
            for ind in &tally.indels {
                let icnt = ind.count();
                if icnt > 0 {
                    let st = (ind.fwd > 0) as u32 + (ind.rev > 0) as u32;
                    let aq = (ind.qsum / icnt as u64) as u32;
                    let _ = write!(
                        out,
                        "{}:{icnt}:{st}:{aq}:1:{}:{}\t",
                        ind.format_readcounts_tag(),
                        ind.fwd,
                        ind.rev
                    );
                }
            }
        }
        out.push('\n');

        if out.len() >= 131072 {
            w.write_all(out.as_bytes())
                .map_err(|e| format!("write error: {e}"))?;
            out.clear();
        }
    }

    if !out.is_empty() {
        w.write_all(out.as_bytes())
            .map_err(|e| format!("write error: {e}"))?;
    }
    Ok((total_pos, reported))
}
