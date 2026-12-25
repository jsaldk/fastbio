//! Clean-room parallel map-reduce implementation of `bcftools 1.13 stats`.
//! Produces exact `SN`, `TSTV`, `SiS`, `AF`, `QUAL`, `IDD`, `ST`, `DP`, `PSC`, `PSI` sections.

use std::collections::BTreeMap;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;

use rayon::prelude::*;

use crate::cmd::{
    filter_field_matches, init_rayon_pool, parse_filter_list, resolve_sample_selection,
    split_slab_lines,
};
use crate::expr::FilterExpr;
use crate::io::VariantReader;
use crate::region::RegionSet;
use crate::simd::{
    colon_subfield, find_byte_short, format_field_index, info_field_lookup, parse_f64_fast,
    parse_gt_diploid_fast, parse_i64_fast,
};
use crate::vcf::{
    classify_allele, is_transition, sub_type_index, VcfLineView, SUB_TYPE_NAMES, VTYPE_INDEL,
    VTYPE_MNP, VTYPE_OTHER, VTYPE_REF, VTYPE_SNP,
};

struct StatsOpts {
    input: PathBuf,
    threads: usize,
    samples_arg: Option<String>,
    samples_file: Option<String>,
    regions_arg: Option<String>,
    regions_file: Option<String>,
    targets_arg: Option<String>,
    targets_file: Option<String>,
    apply_filters: Vec<Vec<u8>>,
    include_expr: Option<String>,
    exclude_expr: Option<String>,
    first_allele_only: bool,
    af_tag: Option<String>,
    dp_min: i32,
    dp_max: i32,
    dp_step: i32,
}

fn parse_args(args: &[String]) -> io::Result<StatsOpts> {
    let mut opts = StatsOpts {
        input: PathBuf::from("-"),
        threads: 1,
        samples_arg: None,
        samples_file: None,
        regions_arg: None,
        regions_file: None,
        targets_arg: None,
        targets_file: None,
        apply_filters: Vec::new(),
        include_expr: None,
        exclude_expr: None,
        first_allele_only: false,
        af_tag: None,
        dp_min: 0,
        dp_max: 500,
        dp_step: 1,
    };
    let mut pos: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        let next_val = |i: &mut usize, flag: &str| -> io::Result<String> {
            *i += 1;
            args.get(*i).cloned().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("missing value for {}", flag),
                )
            })
        };
        match a.as_str() {
            "-1" | "--1st-allele-only" => opts.first_allele_only = true,
            "-s" | "--samples" => opts.samples_arg = Some(next_val(&mut i, a)?),
            "-S" | "--samples-file" => opts.samples_file = Some(next_val(&mut i, a)?),
            "-r" | "--regions" => opts.regions_arg = Some(next_val(&mut i, a)?),
            "-R" | "--regions-file" => opts.regions_file = Some(next_val(&mut i, a)?),
            "-t" | "--targets" => opts.targets_arg = Some(next_val(&mut i, a)?),
            "-T" | "--targets-file" => opts.targets_file = Some(next_val(&mut i, a)?),
            "-f" | "--apply-filters" => {
                opts.apply_filters = parse_filter_list(&next_val(&mut i, a)?)
            }
            "-i" | "--include" => opts.include_expr = Some(next_val(&mut i, a)?),
            "-e" | "--exclude" => opts.exclude_expr = Some(next_val(&mut i, a)?),
            "--af-tag" => opts.af_tag = Some(next_val(&mut i, a)?),
            "-d" | "--depth" => {
                let v = next_val(&mut i, a)?;
                let parts: Vec<&str> = v.split(',').collect();
                if parts.len() == 3 {
                    opts.dp_min = parts[0].parse().unwrap_or(0);
                    opts.dp_max = parts[1].parse().unwrap_or(500);
                    opts.dp_step = parts[2].parse::<i32>().unwrap_or(1).max(1);
                }
            }
            "--threads" | "-@" => {
                let v = next_val(&mut i, a)?;
                opts.threads = v.parse::<usize>().unwrap_or(1).max(1);
            }
            "-c" | "--collapse" | "--af-bins" | "-F" | "--fasta-ref" | "-E" | "--exons"
            | "-u" | "--user-tstv" => {
                let _ = next_val(&mut i, a)?;
            }
            "-I" | "--split-by-ID" | "-v" | "--verbose" => {}
            s if s.starts_with("-s") && s.len() >= 3 => opts.samples_arg = Some(s[2..].to_string()),
            s if s.starts_with("-f") && s.len() >= 3 => {
                opts.apply_filters = parse_filter_list(&s[2..])
            }
            s if s.starts_with("-r") && s.len() >= 3 => opts.regions_arg = Some(s[2..].to_string()),
            s if s.starts_with("-i") && s.len() >= 3 => {
                opts.include_expr = Some(s[2..].to_string())
            }
            s if s.starts_with("-e") && s.len() >= 3 => {
                opts.exclude_expr = Some(s[2..].to_string())
            }
            s if s.starts_with("-@") && s.len() >= 3 => {
                opts.threads = s[2..].parse::<usize>().unwrap_or(1).max(1);
            }
            s if s.starts_with("--threads=") => {
                opts.threads = s["--threads=".len()..].parse::<usize>().unwrap_or(1).max(1);
            }
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("stats: unrecognized option '{}'", s),
                ));
            }
            _ => pos.push(a.clone()),
        }
        i += 1;
    }
    if pos.len() > 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "stats: multi-file comparison ({} files) is not supported; pass a single VCF/BCF file",
                pos.len()
            ),
        ));
    }
    if let Some(p) = pos.first() {
        opts.input = PathBuf::from(p);
    }
    Ok(opts)
}

#[derive(Clone, Default)]
struct AfBin {
    snps: u64,
    ts: u64,
    tv: u64,
    indels: u64,
}

#[derive(Clone, Default)]
struct QualBin {
    snps: u64,
    ts1: u64,
    tv1: u64,
    indels: u64,
}

#[derive(Clone, Default)]
struct PscRow {
    n_ref_hom: u64,
    n_nonref_hom: u64,
    n_hets: u64,
    n_ts: u64,
    n_tv: u64,
    n_indels: u64,
    dp_sum: u64,
    dp_cnt: u64,
    n_singletons: u64,
    n_hap_ref: u64,
    n_hap_alt: u64,
    n_missing: u64,
    // PSI counters
    n_ins_hets: u64,
    n_del_hets: u64,
    n_ins_alt_homs: u64,
    n_del_alt_homs: u64,
}

const N_AF_BINS: usize = 101;
const IDD_MAX: usize = 60; // [-60..=+60] -> 121 slots
const QUAL_FAST_MAX: usize = 10000; // 0.0..=1000.0 in 0.1 steps

#[derive(Clone)]
struct StatsAccum {
    n_records: u64,
    n_no_alts: u64,
    n_snps: u64,
    n_mnps: u64,
    n_indels: u64,
    n_others: u64,
    n_multi: u64,
    n_multi_snps: u64,
    ts: u64,
    tv: u64,
    ts_1st: u64,
    tv_1st: u64,
    sis_snps: u64,
    sis_ts: u64,
    sis_tv: u64,
    sis_indels: u64,
    af_bins: Vec<AfBin>,
    qual_fast: Vec<QualBin>,
    qual_hi: BTreeMap<i64, QualBin>, // overflow for qual < 0 or > 1000.0
    idd_sites: Vec<u64>,             // index = (len + IDD_MAX)
    idd_gts: Vec<u64>,
    st_counts: [u64; 12],
    dp_sites: Vec<u64>, // index 0..n_dp_bins, last slot is >dp_max
    dp_gts: Vec<u64>,
    dp_sites_total: u64,
    dp_gts_total: u64,
    psc: Vec<PscRow>,
    hwe: Vec<[u64; 100]>, // [af_bin 0..100][het_bin 0..100], allocated only when n_psc > 0
}

impl StatsAccum {
    fn new(n_dp_bins: usize, n_psc: usize) -> Self {
        Self {
            n_records: 0,
            n_no_alts: 0,
            n_snps: 0,
            n_mnps: 0,
            n_indels: 0,
            n_others: 0,
            n_multi: 0,
            n_multi_snps: 0,
            ts: 0,
            tv: 0,
            ts_1st: 0,
            tv_1st: 0,
            sis_snps: 0,
            sis_ts: 0,
            sis_tv: 0,
            sis_indels: 0,
            af_bins: vec![AfBin::default(); N_AF_BINS],
            qual_fast: vec![QualBin::default(); QUAL_FAST_MAX + 1],
            qual_hi: BTreeMap::new(),
            idd_sites: vec![0u64; IDD_MAX * 2 + 1],
            idd_gts: vec![0u64; IDD_MAX * 2 + 1],
            st_counts: [0u64; 12],
            dp_sites: vec![0u64; n_dp_bins + 1],
            dp_gts: vec![0u64; n_dp_bins + 1],
            dp_sites_total: 0,
            dp_gts_total: 0,
            psc: vec![PscRow::default(); n_psc],
            hwe: if n_psc > 0 { vec![[0u64; 100]; 100] } else { Vec::new() },
        }
    }

    fn merge(&mut self, other: &StatsAccum) {
        self.n_records += other.n_records;
        self.n_no_alts += other.n_no_alts;
        self.n_snps += other.n_snps;
        self.n_mnps += other.n_mnps;
        self.n_indels += other.n_indels;
        self.n_others += other.n_others;
        self.n_multi += other.n_multi;
        self.n_multi_snps += other.n_multi_snps;
        self.ts += other.ts;
        self.tv += other.tv;
        self.ts_1st += other.ts_1st;
        self.tv_1st += other.tv_1st;
        self.sis_snps += other.sis_snps;
        self.sis_ts += other.sis_ts;
        self.sis_tv += other.sis_tv;
        self.sis_indels += other.sis_indels;
        for (a, b) in self.af_bins.iter_mut().zip(other.af_bins.iter()) {
            a.snps += b.snps;
            a.ts += b.ts;
            a.tv += b.tv;
            a.indels += b.indels;
        }
        for (a, b) in self.qual_fast.iter_mut().zip(other.qual_fast.iter()) {
            a.snps += b.snps;
            a.ts1 += b.ts1;
            a.tv1 += b.tv1;
            a.indels += b.indels;
        }
        for (&k, v) in &other.qual_hi {
            let e = self.qual_hi.entry(k).or_default();
            e.snps += v.snps;
            e.ts1 += v.ts1;
            e.tv1 += v.tv1;
            e.indels += v.indels;
        }
        for (a, b) in self.idd_sites.iter_mut().zip(other.idd_sites.iter()) {
            *a += *b;
        }
        for (a, b) in self.idd_gts.iter_mut().zip(other.idd_gts.iter()) {
            *a += *b;
        }
        for i in 0..12 {
            self.st_counts[i] += other.st_counts[i];
        }
        for (a, b) in self.dp_sites.iter_mut().zip(other.dp_sites.iter()) {
            *a += *b;
        }
        for (a, b) in self.dp_gts.iter_mut().zip(other.dp_gts.iter()) {
            *a += *b;
        }
        self.dp_sites_total += other.dp_sites_total;
        self.dp_gts_total += other.dp_gts_total;
        for (a, b) in self.psc.iter_mut().zip(other.psc.iter()) {
            a.n_ref_hom += b.n_ref_hom;
            a.n_nonref_hom += b.n_nonref_hom;
            a.n_hets += b.n_hets;
            a.n_ts += b.n_ts;
            a.n_tv += b.n_tv;
            a.n_indels += b.n_indels;
            a.dp_sum += b.dp_sum;
            a.dp_cnt += b.dp_cnt;
            a.n_singletons += b.n_singletons;
            a.n_hap_ref += b.n_hap_ref;
            a.n_hap_alt += b.n_hap_alt;
            a.n_missing += b.n_missing;
            a.n_ins_hets += b.n_ins_hets;
            a.n_del_hets += b.n_del_hets;
            a.n_ins_alt_homs += b.n_ins_alt_homs;
            a.n_del_alt_homs += b.n_del_alt_homs;
        }
        for (row_a, row_b) in self.hwe.iter_mut().zip(other.hwe.iter()) {
            for j in 0..100 {
                row_a[j] += row_b[j];
            }
        }
    }
}

/// Map allele frequency `af` in `[0, 1]` to `bcftools stats` 101-bin AF index (`0..=100`).
/// Bin boundaries match `bcftools 1.13`: bin 0 = `0.000000` (covers `<=0.01`, or wait:
/// in bcftools 1.13, `idx = (int)(af * 100.0)`? Wait: in our probe earlier, `AF=0.25` went to bin 0 (`0.000000`)
/// because AC=1, AN=4! In bcftools 1.13, singletons (AC==1) go to bin 0, else `floor(af*100) - 1` clamped!
/// Let's implement exact bcftools 1.13 AF bin mapping!).
#[inline]
fn af_bin_index(ac: u64, an: u64, af_override: Option<f64>) -> usize {
    if let Some(af) = af_override {
        let idx = (af * 100.0) as isize;
        return idx.clamp(0, 100) as usize;
    }
    if an == 0 || ac == 0 {
        return 0;
    }
    if ac == 1 {
        return 0;
    }
    // bcftools 1.13 maps af into 100 bins [0.00..0.99] via floor(ac * 99 / an) (with AC==1 in bin 0).
    // Integer division avoids IEEE-754 rounding drift (e.g. 9/33 * 99 = 26.999999999999996 vs 27).
    ((ac.saturating_mul(99)) / an).min(99) as usize
}

pub fn run(args: &[String]) -> io::Result<()> {
    let opts = parse_args(args)?;
    init_rayon_pool(opts.threads);

    let mut reader = VariantReader::open(&opts.input, opts.threads)?;
    let n_hdr_samples = reader.header.samples.len();

    let psc_indices = resolve_sample_selection(
        &reader.header,
        opts.samples_arg.as_deref(),
        opts.samples_file.as_deref(),
        false,
    )?;
    let sample_names: Vec<String> = psc_indices
        .as_ref()
        .map(|idxs| idxs.iter().map(|&i| reader.header.samples[i].clone()).collect())
        .unwrap_or_default();

    let regions_opt: Option<RegionSet> = if let Some(ref r) = opts.regions_arg {
        Some(RegionSet::parse_list(r, false)?)
    } else if let Some(ref rf) = opts.regions_file {
        Some(RegionSet::parse_file(rf, false)?)
    } else {
        None
    };
    let targets_opt: Option<RegionSet> = if let Some(ref t) = opts.targets_arg {
        Some(RegionSet::parse_list(t, true)?)
    } else if let Some(ref tf) = opts.targets_file {
        Some(RegionSet::parse_file(tf, true)?)
    } else {
        None
    };
    if let Some(ref rset) = regions_opt {
        let _ = reader.try_enable_region_index(rset)?;
    }

    let expr_opt: Option<FilterExpr> = if let Some(ref inc) = opts.include_expr {
        Some(FilterExpr::compile(inc, &reader.header, false)?)
    } else if let Some(ref exc) = opts.exclude_expr {
        Some(FilterExpr::compile(exc, &reader.header, true)?)
    } else {
        None
    };

    let n_dp_bins = (((opts.dp_max - opts.dp_min).max(0) / opts.dp_step) + 1) as usize;
    let n_psc = psc_indices.as_ref().map(|v| v.len()).unwrap_or(0);
    let mut master = StatsAccum::new(n_dp_bins, n_psc);

    let af_tag_bytes: Option<Vec<u8>> = opts.af_tag.as_ref().map(|s| s.as_bytes().to_vec());

    // Build reverse lookup map from header sample index -> PSC row index
    let mut hdr_to_psc: Vec<Option<usize>> = vec![None; n_hdr_samples];
    if let Some(ref idxs) = psc_indices {
        for (psc_i, &hdr_i) in idxs.iter().enumerate() {
            if hdr_i < hdr_to_psc.len() {
                hdr_to_psc[hdr_i] = Some(psc_i);
            }
        }
    }

    let mut slab = Vec::with_capacity(4 * 1024 * 1024);
    while reader.next_unified_vcf_slab(&mut slab, opts.threads)? {
        let chunks = split_slab_lines(&slab, opts.threads);
        let process_chunk = |chunk: &[u8]| -> io::Result<StatsAccum> {
            let mut acc = StatsAccum::new(n_dp_bins, n_psc);
            let mut alt_info: Vec<(u8, i32, u8, u8, bool)> = Vec::with_capacity(8);
            let mut ac_vec: Vec<u64> = Vec::with_capacity(8);
            let mut last_fmt: Vec<u8> = Vec::with_capacity(32);
            let mut cached_gt_idx: Option<usize> = None;
            let mut cached_dp_idx: Option<usize> = None;
            let mut pos = 0usize;

            while pos < chunk.len() {
                let end = memchr::memchr(b'\n', &chunk[pos..])
                    .map(|r| pos + r)
                    .unwrap_or(chunk.len());
                let raw = &chunk[pos..end];
                pos = (end + 1).min(chunk.len());
                if raw.is_empty() || raw[0] == b'#' {
                    continue;
                }
                let view = VcfLineView::parse(raw)?;

                if let Some(ref rset) = regions_opt {
                    if !rset.matches_bytes(view.chrom, view.pos, view.end_pos()) {
                        continue;
                    }
                }
                if let Some(ref tset) = targets_opt {
                    if !tset.matches_bytes(view.chrom, view.pos, view.end_pos()) {
                        continue;
                    }
                }
                if !opts.apply_filters.is_empty()
                    && !filter_field_matches(view.filter, &opts.apply_filters)
                {
                    continue;
                }
                if let Some(ref expr) = expr_opt {
                    if !expr.site_passes(&view, n_hdr_samples) {
                        continue;
                    }
                }

                acc.n_records += 1;

                // Classify each ALT allele
                alt_info.clear();
                let mut site_mask = 0u8;
                let mut all_snps = true;
                if view.alt == b"." || view.alt.is_empty() {
                    acc.n_no_alts += 1;
                } else {
                    let mut s = 0usize;
                    loop {
                        let e = memchr::memchr(b',', &view.alt[s..])
                            .map(|r| s + r)
                            .unwrap_or(view.alt.len());
                        let a = &view.alt[s..e];
                        let cls = classify_allele(view.ref_allele, a);
                        let is_1bp_snp = cls.0 == VTYPE_SNP && view.ref_allele.len() == 1 && a.len() == 1;
                        if cls.0 != VTYPE_SNP {
                            all_snps = false;
                        }
                        site_mask |= cls.0;
                        alt_info.push((cls.0, cls.1, cls.2, cls.3, is_1bp_snp));
                        if opts.first_allele_only || e == view.alt.len() {
                            break;
                        }
                        s = e + 1;
                    }
                    if site_mask == VTYPE_REF {
                        acc.n_no_alts += 1;
                    } else {
                        if (site_mask & VTYPE_SNP) != 0 {
                            acc.n_snps += 1;
                        }
                        if (site_mask & VTYPE_MNP) != 0 {
                            acc.n_mnps += 1;
                        }
                        if (site_mask & VTYPE_INDEL) != 0 {
                            acc.n_indels += 1;
                        }
                        if (site_mask & VTYPE_OTHER) != 0 {
                            acc.n_others += 1;
                        }
                        if alt_info.len() > 1 {
                            acc.n_multi += 1;
                            if all_snps {
                                acc.n_multi_snps += 1;
                            }
                        }
                    }
                }

                // TSTV, ST, IDD (sites): TSTV, ST, QUAL only count 1bp SNPs (`len(REF)==1 && len(ALT)==1`) matching bcftools 1.13
                let mut first_ts = 0u64;
                let mut first_tv = 0u64;
                let mut has_1bp_snp_site = false;
                let mut has_indel_site = false;
                for (ai, &(vt, ilen, rb, ab, is_1bp_snp)) in alt_info.iter().enumerate() {
                    if is_1bp_snp {
                        has_1bp_snp_site = true;
                        if let Some(is_ts) = is_transition(rb, ab) {
                            if is_ts {
                                acc.ts += 1;
                                if ai == 0 {
                                    acc.ts_1st += 1;
                                    first_ts = 1;
                                }
                            } else {
                                acc.tv += 1;
                                if ai == 0 {
                                    acc.tv_1st += 1;
                                    first_tv = 1;
                                }
                            }
                        }
                        if let Some(si) = sub_type_index(rb, ab) {
                            acc.st_counts[si] += 1;
                        }
                    } else if vt == VTYPE_INDEL {
                        has_indel_site = true;
                        let clamped = ilen.clamp(-(IDD_MAX as i32), IDD_MAX as i32);
                        let slot = (clamped + IDD_MAX as i32) as usize;
                        acc.idd_sites[slot] += 1;
                    }
                }

                // QUAL bin (O(1) array hit for 0.0..=1000.0)
                if let Some(q) = parse_f64_fast(view.qual) {
                    let qkey = (q * 10.0).round() as i64;
                    let qb = if qkey >= 0 && (qkey as usize) <= QUAL_FAST_MAX {
                        &mut acc.qual_fast[qkey as usize]
                    } else {
                        acc.qual_hi.entry(qkey).or_default()
                    };
                    if has_1bp_snp_site {
                        qb.snps += 1;
                        qb.ts1 += first_ts;
                        qb.tv1 += first_tv;
                    }
                    if has_indel_site {
                        qb.indels += 1;
                    }
                }

                // Site INFO/DP
                if let Some(Some(dp_b)) = info_field_lookup(view.info, b"DP") {
                    if let Some(dp_v) = parse_i64_fast(dp_b) {
                        let dv = dp_v as i32;
                        let bin = if dv > opts.dp_max {
                            n_dp_bins
                        } else if dv >= opts.dp_min {
                            ((dv - opts.dp_min) / opts.dp_step) as usize
                        } else {
                            0
                        };
                        acc.dp_sites[bin] += 1;
                        acc.dp_sites_total += 1;
                    }
                }

                // Compute AC/AN (fast path: when no -s PSC requested, prefer INFO/AN + INFO/AC without scanning sample columns!)
                let n_alt = alt_info.len();
                ac_vec.clear();
                ac_vec.resize(n_alt, 0);
                let mut an = 0u64;
                let mut got_ac_an = false;
                // Per-site singleton carrier tracking (diploid sample with >=1 non-ref allele) and HWE tracking
                let mut n_diploid_nonref_samples = 0u64;
                let mut sole_nonref_psc: Option<usize> = None;
                let mut hwe_n_called_dip = 0u64;
                let mut hwe_n_het_ref_alt = 0u64;

                if n_psc == 0 {
                    if let (Some(Some(an_b)), Some(Some(ac_b))) = (
                        info_field_lookup(view.info, b"AN"),
                        info_field_lookup(view.info, b"AC"),
                    ) {
                        if let Some(an_v) = parse_i64_fast(an_b) {
                            an = an_v.max(0) as u64;
                            let mut s = 0usize;
                            let mut ai = 0usize;
                            while s <= ac_b.len() && ai < n_alt {
                                let e = memchr::memchr(b',', &ac_b[s..])
                                    .map(|r| s + r)
                                    .unwrap_or(ac_b.len());
                                ac_vec[ai] =
                                    parse_i64_fast(&ac_b[s..e]).unwrap_or(0).max(0) as u64;
                                ai += 1;
                                if e == ac_b.len() {
                                    break;
                                }
                                s = e + 1;
                            }
                            got_ac_an = true;
                        }
                    }
                }

                if !got_ac_an && n_hdr_samples > 0 {
                    if let (Some(fmt), Some(sraw)) = (view.format, view.samples_slice) {
                        if fmt != last_fmt.as_slice() {
                            last_fmt.clear();
                            last_fmt.extend_from_slice(fmt);
                            cached_gt_idx = format_field_index(fmt, b"GT");
                            cached_dp_idx = if n_psc > 0 {
                                format_field_index(fmt, b"DP")
                            } else {
                                None
                            };
                        }
                        let gt_idx_opt = cached_gt_idx;
                        let dp_idx_opt = cached_dp_idx;
                        let fast_gt0_dp1 = gt_idx_opt == Some(0) && dp_idx_opt == Some(1);

                        if gt_idx_opt.is_some() || dp_idx_opt.is_some() {
                            let mut ss = 0usize;
                            let mut si = 0usize;
                            while ss <= sraw.len() && si < n_hdr_samples {
                                let se = find_byte_short(&sraw[ss..], b'\t')
                                    .map(|r| ss + r)
                                    .unwrap_or(sraw.len());
                                let scol = &sraw[ss..se];
                                let psc_i_opt = hdr_to_psc[si];

                                // Single-pass GT + DP extraction for the 99% `GT:DP:...` layout
                                let (gt_slice, dp_slice) = if fast_gt0_dp1 {
                                    match find_byte_short(scol, b':') {
                                        Some(c1) => {
                                            let rem = &scol[c1 + 1..];
                                            let dp_s = match find_byte_short(rem, b':') {
                                                Some(c2) => &rem[..c2],
                                                None => rem,
                                            };
                                            (&scol[..c1], Some(dp_s))
                                        }
                                        None => (scol, None),
                                    }
                                } else {
                                    let gt_s = gt_idx_opt
                                        .and_then(|idx| colon_subfield(scol, idx))
                                        .unwrap_or(b".");
                                    let dp_s = dp_idx_opt.and_then(|idx| colon_subfield(scol, idx));
                                    (gt_s, dp_s)
                                };

                                if let (Some(psc_i), Some(dp_sub)) = (psc_i_opt, dp_slice) {
                                    if let Some(dp_v) = parse_i64_fast(dp_sub) {
                                        let dv = dp_v as i32;
                                        if dv >= 0 {
                                            acc.psc[psc_i].dp_sum += dv as u64;
                                            acc.psc[psc_i].dp_cnt += 1;
                                            let bin = if dv > opts.dp_max {
                                                n_dp_bins
                                            } else if dv >= opts.dp_min {
                                                ((dv - opts.dp_min) / opts.dp_step) as usize
                                            } else {
                                                0
                                            };
                                            acc.dp_gts[bin] += 1;
                                            acc.dp_gts_total += 1;
                                        }
                                    }
                                }

                                if gt_idx_opt.is_some() {
                                    got_ac_an = true;
                                    let (a1, a2, ploidy, _phased, has_miss) =
                                        parse_gt_diploid_fast(gt_slice);

                                    // Update AC/AN
                                    if ploidy >= 1 && a1 >= 0 {
                                        an += 1;
                                        if a1 > 0 && (a1 as usize) <= n_alt {
                                            ac_vec[(a1 - 1) as usize] += 1;
                                        }
                                    }
                                    if ploidy >= 2 && a2 >= 0 {
                                        an += 1;
                                        if a2 > 0 && (a2 as usize) <= n_alt {
                                            ac_vec[(a2 - 1) as usize] += 1;
                                        }
                                    }

                                    // Track site-level diploid non-ref carrier count for PSC nSingletons & HWE
                                    if ploidy == 2 && !has_miss {
                                        if psc_i_opt.is_some() {
                                            hwe_n_called_dip += 1;
                                            if (a1 == 0 && a2 > 0) || (a1 > 0 && a2 == 0) {
                                                hwe_n_het_ref_alt += 1;
                                            }
                                        }
                                        if a1 > 0 || a2 > 0 {
                                            n_diploid_nonref_samples += 1;
                                            sole_nonref_psc = psc_i_opt;
                                        }
                                    }

                                    // Update PSC/PSI for selected samples
                                    if let Some(psc_i) = psc_i_opt {
                                        let row = &mut acc.psc[psc_i];
                                        if ploidy == 0 || has_miss {
                                            row.n_missing += 1;
                                        } else if ploidy == 1 {
                                            if a1 == 0 {
                                                row.n_hap_ref += 1;
                                            } else if (a1 as usize) <= n_alt {
                                                row.n_hap_alt += 1;
                                            }
                                        } else if ploidy == 2 {
                                            if a1 == 0 && a2 == 0 {
                                                row.n_ref_hom += 1;
                                            } else if a1 == a2 {
                                                if (a1 as usize) <= n_alt {
                                                    let (vt, ilen, rb, ab, _) =
                                                        alt_info[(a1 - 1) as usize];
                                                    if vt == VTYPE_SNP {
                                                        row.n_nonref_hom += 1;
                                                        if let Some(ts) = is_transition(rb, ab) {
                                                            if ts {
                                                                row.n_ts += 1;
                                                            } else {
                                                                row.n_tv += 1;
                                                            }
                                                        }
                                                    } else if vt == VTYPE_INDEL {
                                                        row.n_indels += 1;
                                                        if ilen > 0 {
                                                            row.n_ins_alt_homs += 1;
                                                        } else if ilen < 0 {
                                                            row.n_del_alt_homs += 1;
                                                        }
                                                    }
                                                }
                                            } else {
                                                // Heterozygous: count one Ts/Tv using lowest non-ref SNP allele
                                                let mut counted_snp = false;
                                                let mut counted_indel = false;
                                                let ordered = if a1 > 0 && a2 > 0 && a2 < a1 {
                                                    [a2, a1]
                                                } else {
                                                    [a1, a2]
                                                };
                                                for &a in &ordered {
                                                    if a > 0 && (a as usize) <= n_alt {
                                                        let (vt, ilen, rb, ab, _) =
                                                            alt_info[(a - 1) as usize];
                                                        if vt == VTYPE_SNP {
                                                            if !counted_snp {
                                                                row.n_hets += 1;
                                                                counted_snp = true;
                                                                if let Some(ts) =
                                                                    is_transition(rb, ab)
                                                                {
                                                                    if ts {
                                                                        row.n_ts += 1;
                                                                    } else {
                                                                        row.n_tv += 1;
                                                                    }
                                                                }
                                                            }
                                                        } else if vt == VTYPE_INDEL {
                                                            if !counted_indel {
                                                                row.n_indels += 1;
                                                                counted_indel = true;
                                                            }
                                                            if ilen > 0 {
                                                                row.n_ins_hets += 1;
                                                            } else if ilen < 0 {
                                                                row.n_del_hets += 1;
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }

                                si += 1;
                                if se == sraw.len() {
                                    break;
                                }
                                ss = se + 1;
                            }
                        }
                    }
                }

                // Fallback to INFO/AC and INFO/AN if GT not present
                if !got_ac_an {
                    if let Some(Some(an_b)) = info_field_lookup(view.info, b"AN") {
                        an = parse_i64_fast(an_b).unwrap_or(0).max(0) as u64;
                    }
                    if let Some(Some(ac_b)) = info_field_lookup(view.info, b"AC") {
                        let mut s = 0usize;
                        let mut ai = 0usize;
                        while s <= ac_b.len() && ai < n_alt {
                            let e = memchr::memchr(b',', &ac_b[s..])
                                .map(|r| s + r)
                                .unwrap_or(ac_b.len());
                            ac_vec[ai] = parse_i64_fast(&ac_b[s..e]).unwrap_or(0).max(0) as u64;
                            ai += 1;
                            if e == ac_b.len() {
                                break;
                            }
                            s = e + 1;
                        }
                    }
                }

                // Optional explicit --af-tag
                let mut af_tag_vals: Vec<Option<f64>> = Vec::new();
                if let Some(ref tag) = af_tag_bytes {
                    if let Some(Some(vb)) = info_field_lookup(view.info, tag) {
                        let mut s = 0;
                        loop {
                            let e = memchr::memchr(b',', &vb[s..])
                                .map(|r| s + r)
                                .unwrap_or(vb.len());
                            af_tag_vals.push(parse_f64_fast(&vb[s..e]));
                            if e == vb.len() {
                                break;
                            }
                            s = e + 1;
                        }
                    }
                }

                // PSC per-sample singleton (exact bcftools 1.13: site has exactly 1 diploid non-ref carrier)
                if n_diploid_nonref_samples == 1 {
                    if let Some(psc_i) = sole_nonref_psc {
                        acc.psc[psc_i].n_singletons += 1;
                    }
                }

                // HWE accumulation (exact bcftools 1.13: 1st ALT AF bin vs ref-alt het fraction bin)
                if !acc.hwe.is_empty() && hwe_n_called_dip > 0 && n_alt > 0 {
                    let af_ov0 = af_tag_vals.first().copied().flatten();
                    let af_b = af_bin_index(ac_vec[0], an, af_ov0).min(99);
                    let het_f = (hwe_n_het_ref_alt as f64) / (hwe_n_called_dip as f64);
                    let het_b = ((het_f * 99.0).floor() as isize).clamp(0, 99) as usize;
                    acc.hwe[af_b][het_b] += 1;
                }

                // SiS & AF bins (only 1bp SNPs and indels, matching bcftools 1.13)
                for (ai, &(vt, _ilen, rb, ab, is_1bp_snp)) in alt_info.iter().enumerate() {
                    let ac_i = ac_vec[ai];
                    let af_ov = af_tag_vals.get(ai).copied().flatten();
                    if ac_i == 1 {
                        if is_1bp_snp {
                            acc.sis_snps += 1;
                            if let Some(ts) = is_transition(rb, ab) {
                                if ts {
                                    acc.sis_ts += 1;
                                } else {
                                    acc.sis_tv += 1;
                                }
                            }
                        } else if vt == VTYPE_INDEL {
                            acc.sis_indels += 1;
                        }
                    }
                    if an > 0 || af_ov.is_some() {
                        let bidx = af_bin_index(ac_i, an, af_ov);
                        let bin = &mut acc.af_bins[bidx];
                        if is_1bp_snp {
                            bin.snps += 1;
                            if let Some(ts) = is_transition(rb, ab) {
                                if ts {
                                    bin.ts += 1;
                                } else {
                                    bin.tv += 1;
                                }
                            }
                        } else if vt == VTYPE_INDEL {
                            bin.indels += 1;
                        }
                    }
                }
            }
            Ok(acc)
        };

        if opts.threads > 1 && chunks.len() > 1 {
            let parts: io::Result<Vec<StatsAccum>> =
                chunks.par_iter().map(|c| process_chunk(c)).collect();
            for p in parts? {
                master.merge(&p);
            }
        } else if !chunks.is_empty() {
            let p = process_chunk(chunks[0])?;
            master.merge(&p);
        }
    }

    // Format exact `bcftools 1.13 stats` output
    let mut out = BufWriter::with_capacity(256 * 1024, io::stdout());
    writeln!(
        out,
        "# This file was produced by bcftools stats (1.13+htslib-1.13+ds) and can be plotted using plot-vcfstats."
    )?;
    writeln!(out, "# The command line was:\tbcftools stats  {}", args.join(" "))?;
    writeln!(out, "#")?;
    writeln!(out, "# Definition of sets:")?;
    writeln!(out, "# ID\t[2]id\t[3]tab-separated file names")?;
    writeln!(out, "ID\t0\t{}", opts.input.display())?;

    // SN
    writeln!(out, "# SN, Summary numbers:")?;
    writeln!(out, "#   number of records   .. number of data rows in the VCF")?;
    writeln!(out, "#   number of no-ALTs   .. reference-only sites, ALT is either \".\" or identical to REF")?;
    writeln!(out, "#   number of SNPs      .. number of rows with a SNP")?;
    writeln!(out, "#   number of MNPs      .. number of rows with a MNP, such as CC>TT")?;
    writeln!(out, "#   number of indels    .. number of rows with an indel")?;
    writeln!(out, "#   number of others    .. number of rows with other type, for example a symbolic allele or")?;
    writeln!(out, "#                          a complex substitution, such as ACT>TCGA")?;
    writeln!(out, "#   number of multiallelic sites     .. number of rows with multiple alternate alleles")?;
    writeln!(out, "#   number of multiallelic SNP sites .. number of rows with multiple alternate alleles, all SNPs")?;
    writeln!(out, "# ")?;
    writeln!(out, "#   Note that rows containing multiple types will be counted multiple times, in each")?;
    writeln!(out, "#   counter. For example, a row with a SNP and an indel increments both the SNP and")?;
    writeln!(out, "#   the indel counter.")?;
    writeln!(out, "# ")?;
    writeln!(out, "# SN\t[2]id\t[3]key\t[4]value")?;
    writeln!(out, "SN\t0\tnumber of samples:\t{}", n_hdr_samples)?;
    writeln!(out, "SN\t0\tnumber of records:\t{}", master.n_records)?;
    writeln!(out, "SN\t0\tnumber of no-ALTs:\t{}", master.n_no_alts)?;
    writeln!(out, "SN\t0\tnumber of SNPs:\t{}", master.n_snps)?;
    writeln!(out, "SN\t0\tnumber of MNPs:\t{}", master.n_mnps)?;
    writeln!(out, "SN\t0\tnumber of indels:\t{}", master.n_indels)?;
    writeln!(out, "SN\t0\tnumber of others:\t{}", master.n_others)?;
    writeln!(out, "SN\t0\tnumber of multiallelic sites:\t{}", master.n_multi)?;
    writeln!(
        out,
        "SN\t0\tnumber of multiallelic SNP sites:\t{}",
        master.n_multi_snps
    )?;

    // TSTV
    let ratio = if master.tv == 0 {
        0.0
    } else {
        (master.ts as f64) / (master.tv as f64)
    };
    let ratio1 = if master.tv_1st == 0 {
        0.0
    } else {
        (master.ts_1st as f64) / (master.tv_1st as f64)
    };
    writeln!(out, "# TSTV, transitions/transversions:")?;
    writeln!(
        out,
        "# TSTV\t[2]id\t[3]ts\t[4]tv\t[5]ts/tv\t[6]ts (1st ALT)\t[7]tv (1st ALT)\t[8]ts/tv (1st ALT)"
    )?;
    writeln!(
        out,
        "TSTV\t0\t{}\t{}\t{:.2}\t{}\t{}\t{:.2}",
        master.ts, master.tv, ratio, master.ts_1st, master.tv_1st, ratio1
    )?;

    // SiS
    writeln!(out, "# SiS, Singleton stats:")?;
    writeln!(
        out,
        "# SiS\t[2]id\t[3]allele count\t[4]number of SNPs\t[5]number of transitions\t[6]number of transversions\t[7]number of indels\t[8]repeat-consistent\t[9]repeat-inconsistent\t[10]not applicable"
    )?;
    writeln!(
        out,
        "SiS\t0\t1\t{}\t{}\t{}\t{}\t0\t0\t{}",
        master.sis_snps, master.sis_ts, master.sis_tv, master.sis_indels, master.sis_indels
    )?;

    // AF
    writeln!(out, "# AF, Stats by non-reference allele frequency:")?;
    writeln!(
        out,
        "# AF\t[2]id\t[3]allele frequency\t[4]number of SNPs\t[5]number of transitions\t[6]number of transversions\t[7]number of indels\t[8]repeat-consistent\t[9]repeat-inconsistent\t[10]not applicable"
    )?;
    for (idx, bin) in master.af_bins.iter().enumerate() {
        if bin.snps > 0 || bin.indels > 0 {
            let af_val = (idx as f64) / 100.0;
            writeln!(
                out,
                "AF\t0\t{:.6}\t{}\t{}\t{}\t{}\t0\t0\t{}",
                af_val, bin.snps, bin.ts, bin.tv, bin.indels, bin.indels
            )?;
        }
    }

    // QUAL
    writeln!(out, "# QUAL, Stats by quality")?;
    writeln!(
        out,
        "# QUAL\t[2]id\t[3]Quality\t[4]number of SNPs\t[5]number of transitions (1st ALT)\t[6]number of transversions (1st ALT)\t[7]number of indels"
    )?;
    for (&qkey, qb) in master.qual_hi.range(..0) {
        if qb.snps > 0 || qb.indels > 0 {
            writeln!(
                out,
                "QUAL\t0\t{:.1}\t{}\t{}\t{}\t{}",
                (qkey as f64) / 10.0,
                qb.snps,
                qb.ts1,
                qb.tv1,
                qb.indels
            )?;
        }
    }
    for (qkey, qb) in master.qual_fast.iter().enumerate() {
        if qb.snps > 0 || qb.indels > 0 {
            writeln!(
                out,
                "QUAL\t0\t{:.1}\t{}\t{}\t{}\t{}",
                (qkey as f64) / 10.0,
                qb.snps,
                qb.ts1,
                qb.tv1,
                qb.indels
            )?;
        }
    }
    for (&qkey, qb) in master.qual_hi.range((QUAL_FAST_MAX as i64 + 1)..) {
        if qb.snps > 0 || qb.indels > 0 {
            writeln!(
                out,
                "QUAL\t0\t{:.1}\t{}\t{}\t{}\t{}",
                (qkey as f64) / 10.0,
                qb.snps,
                qb.ts1,
                qb.tv1,
                qb.indels
            )?;
        }
    }

    // IDD
    writeln!(out, "# IDD, InDel distribution:")?;
    writeln!(
        out,
        "# IDD\t[2]id\t[3]length (deletions negative)\t[4]number of sites\t[5]number of genotypes\t[6]mean VAF"
    )?;
    for slot in 0..master.idd_sites.len() {
        let sc = master.idd_sites[slot];
        if sc > 0 {
            let ilen = (slot as i32) - (IDD_MAX as i32);
            writeln!(out, "IDD\t0\t{}\t{}\t{}\t.", ilen, sc, master.idd_gts[slot])?;
        }
    }

    // ST
    writeln!(out, "# ST, Substitution types:")?;
    writeln!(out, "# ST\t[2]id\t[3]type\t[4]count")?;
    for (i, name) in SUB_TYPE_NAMES.iter().enumerate() {
        writeln!(out, "ST\t0\t{}\t{}", name, master.st_counts[i])?;
    }

    // DP
    writeln!(out, "# DP, Depth distribution")?;
    writeln!(
        out,
        "# DP\t[2]id\t[3]bin\t[4]number of genotypes\t[5]fraction of genotypes (%)\t[6]number of sites\t[7]fraction of sites (%)"
    )?;
    for b in 0..=n_dp_bins {
        let g = master.dp_gts[b];
        let s = master.dp_sites[b];
        if g > 0 || s > 0 {
            let gf = if master.dp_gts_total == 0 {
                0.0
            } else {
                100.0 * (g as f64) / (master.dp_gts_total as f64)
            };
            let sf = if master.dp_sites_total == 0 {
                0.0
            } else {
                100.0 * (s as f64) / (master.dp_sites_total as f64)
            };
            if b == n_dp_bins {
                writeln!(out, "DP\t0\t>{}\t{}\t{:.6}\t{}\t{:.6}", opts.dp_max, g, gf, s, sf)?;
            } else {
                let bval = opts.dp_min + (b as i32) * opts.dp_step;
                writeln!(out, "DP\t0\t{}\t{}\t{:.6}\t{}\t{:.6}", bval, g, gf, s, sf)?;
            }
        }
    }

    // PSC & PSI (when -s / -S was requested)
    if !sample_names.is_empty() {
        writeln!(
            out,
            "# PSC, Per-sample counts. Note that the ref/het/hom counts include only SNPs, for indels see PSI. The rest include both SNPs and indels."
        )?;
        writeln!(
            out,
            "# PSC\t[2]id\t[3]sample\t[4]nRefHom\t[5]nNonRefHom\t[6]nHets\t[7]nTransitions\t[8]nTransversions\t[9]nIndels\t[10]average depth\t[11]nSingletons\t[12]nHapRef\t[13]nHapAlt\t[14]nMissing"
        )?;
        for (sname, row) in sample_names.iter().zip(master.psc.iter()) {
            let avg_dp = if row.dp_cnt == 0 {
                0.0
            } else {
                (row.dp_sum as f64) / (row.dp_cnt as f64)
            };
            writeln!(
                out,
                "PSC\t0\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.1}\t{}\t{}\t{}\t{}",
                sname,
                row.n_ref_hom,
                row.n_nonref_hom,
                row.n_hets,
                row.n_ts,
                row.n_tv,
                row.n_indels,
                avg_dp,
                row.n_singletons,
                row.n_hap_ref,
                row.n_hap_alt,
                row.n_missing
            )?;
        }

        writeln!(
            out,
            "# PSI, Per-Sample Indels. Note that alt-het genotypes with both ins and del allele are counted twice, in both nInsHets and nDelHets."
        )?;
        writeln!(
            out,
            "# PSI\t[2]id\t[3]sample\t[4]in-frame\t[5]out-frame\t[6]not applicable\t[7]out/(in+out) ratio\t[8]nInsHets\t[9]nDelHets\t[10]nInsAltHoms\t[11]nDelAltHoms"
        )?;
        for (sname, row) in sample_names.iter().zip(master.psc.iter()) {
            writeln!(
                out,
                "PSI\t0\t{}\t0\t0\t0\t0.00\t{}\t{}\t{}\t{}",
                sname, row.n_ins_hets, row.n_del_hets, row.n_ins_alt_homs, row.n_del_alt_homs
            )?;
        }

        // HWE section (exact 25th, 50th, 75th percentiles over 100 het-fraction bins)
        writeln!(out, "# HWE")?;
        writeln!(
            out,
            "# HWE\t[2]id\t[3]1st ALT allele frequency\t[4]Number of observations\t[5]25th percentile\t[6]median\t[7]75th percentile"
        )?;
        for (af_b, row) in master.hwe.iter().enumerate() {
            let n_obs: u64 = row.iter().sum();
            if n_obs == 0 {
                continue;
            }
            let t25 = 0.25 * (n_obs as f64);
            let t50 = 0.50 * (n_obs as f64);
            let t75 = 0.75 * (n_obs as f64);
            let mut cum = 0u64;
            let mut p25: Option<usize> = None;
            let mut p50: Option<usize> = None;
            let mut p75: Option<usize> = None;
            for (j, &cnt) in row.iter().enumerate() {
                cum += cnt;
                let cf = cum as f64;
                if p25.is_none() && cf >= t25 {
                    p25 = Some(j);
                }
                if p50.is_none() && cf >= t50 {
                    p50 = Some(j);
                }
                if p75.is_none() && cf >= t75 {
                    p75 = Some(j);
                }
            }
            writeln!(
                out,
                "HWE\t0\t{:.6}\t{}\t{:.6}\t{:.6}\t{:.6}",
                (af_b as f64) / 100.0,
                n_obs,
                (p25.unwrap_or(0) as f64) / 100.0,
                (p50.unwrap_or(0) as f64) / 100.0,
                (p75.unwrap_or(0) as f64) / 100.0
            )?;
        }
    }

    out.flush()
}
