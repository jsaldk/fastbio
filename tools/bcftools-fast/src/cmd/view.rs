use std::io;
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use crate::bcf::{encode_vcf_line_to_bcf, BcfEncodeScratch};
use crate::cmd::{
    filter_field_matches, init_rayon_pool, parse_filter_list, resolve_sample_selection,
    split_slab_lines, update_info_ac_an,
};
use crate::expr::{compute_site_gt_stats, FilterExpr};
use crate::io::{InputKind, OutputFormat, VariantReader, VariantWriter};
use crate::region::RegionSet;
use crate::vcf::{
    classify_site, VcfLineView, VTYPE_BND, VTYPE_INDEL, VTYPE_MNP, VTYPE_OTHER, VTYPE_REF,
    VTYPE_SNP,
};

#[derive(Clone, Copy, Debug)]
enum CountMode {
    Nref,
    Alt1,
    Minor,
    Major,
    NonMajor,
}

impl CountMode {
    fn parse(s: &str) -> io::Result<Self> {
        match s {
            "nref" => Ok(Self::Nref),
            "alt1" => Ok(Self::Alt1),
            "minor" => Ok(Self::Minor),
            "major" => Ok(Self::Major),
            "nonmajor" => Ok(Self::NonMajor),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("unknown allele count type '{}'", s),
            )),
        }
    }

    fn extract(&self, ac: &[u64], an: u64) -> u64 {
        let nref: u64 = ac.iter().sum();
        let ref_c = an.saturating_sub(nref);
        match self {
            CountMode::Nref => nref,
            CountMode::Alt1 => ac.first().copied().unwrap_or(0),
            CountMode::Minor => {
                let mut mn = ref_c;
                for &c in ac {
                    if c < mn {
                        mn = c;
                    }
                }
                mn
            }
            CountMode::Major => {
                let mut mx = ref_c;
                for &c in ac {
                    if c > mx {
                        mx = c;
                    }
                }
                mx
            }
            CountMode::NonMajor => {
                let mut mx = ref_c;
                for &c in ac {
                    if c > mx {
                        mx = c;
                    }
                }
                an.saturating_sub(mx)
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum GtFilter {
    Hom,
    Het,
    Miss,
    Ref,
    Alt,
}

struct ViewOpts {
    input: PathBuf,
    output: Option<PathBuf>,
    out_fmt: OutputFormat,
    comp_level: u32,
    threads: usize,
    header_only: bool,
    no_header: bool,
    no_version: bool,
    drop_genotypes: bool,
    no_update: bool,
    trim_alt: bool,
    force_samples: bool,
    samples_arg: Option<String>,
    samples_file: Option<String>,
    regions_arg: Option<String>,
    regions_file: Option<String>,
    targets_arg: Option<String>,
    targets_file: Option<String>,
    pos_regions: Vec<String>,
    include_types: Option<u8>,
    exclude_types: Option<u8>,
    apply_filters: Vec<Vec<u8>>,
    min_alleles: Option<usize>,
    max_alleles: Option<usize>,
    min_ac: Option<(u64, CountMode)>,
    max_ac: Option<(u64, CountMode)>,
    min_af: Option<(f64, CountMode)>,
    max_af: Option<(f64, CountMode)>,
    gt_filter: Option<(bool, GtFilter)>, // (negate, filter)
    known_only: bool,
    novel_only: bool,
    phased_only: bool,
    exclude_phased: bool,
    uncalled_only: bool,
    exclude_uncalled: bool,
    include_expr: Option<String>,
    exclude_expr: Option<String>,
}

fn parse_type_mask(spec: &str) -> io::Result<u8> {
    let mut mask = 0u8;
    for tok in spec.split(',') {
        match tok.trim() {
            "snps" => mask |= VTYPE_SNP,
            "indels" => mask |= VTYPE_INDEL,
            "mnps" => mask |= VTYPE_MNP,
            "ref" => mask |= 1 << 7, // sentinel for VTYPE_REF
            "bnd" => mask |= VTYPE_BND,
            "other" => mask |= VTYPE_OTHER,
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("unknown variant type '{}'", other),
                ));
            }
        }
    }
    Ok(mask)
}

fn parse_ac_spec(s: &str) -> io::Result<(u64, CountMode)> {
    if let Some((num, mode)) = s.split_once(':') {
        let v = num.parse::<u64>().map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, format!("invalid AC '{}'", s))
        })?;
        Ok((v, CountMode::parse(mode)?))
    } else {
        let v = s.parse::<u64>().map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, format!("invalid AC '{}'", s))
        })?;
        Ok((v, CountMode::Nref))
    }
}

fn parse_af_spec(s: &str) -> io::Result<(f64, CountMode)> {
    if let Some((num, mode)) = s.split_once(':') {
        let v = num.parse::<f64>().map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, format!("invalid AF '{}'", s))
        })?;
        Ok((v, CountMode::parse(mode)?))
    } else {
        let v = s.parse::<f64>().map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, format!("invalid AF '{}'", s))
        })?;
        Ok((v, CountMode::Nref))
    }
}

fn parse_args(args: &[String]) -> io::Result<ViewOpts> {
    let mut opts = ViewOpts {
        input: PathBuf::from("-"),
        output: None,
        out_fmt: OutputFormat::Vcf,
        comp_level: 6,
        threads: 1,
        header_only: false,
        no_header: false,
        no_version: false,
        drop_genotypes: false,
        no_update: false,
        trim_alt: false,
        force_samples: false,
        samples_arg: None,
        samples_file: None,
        regions_arg: None,
        regions_file: None,
        targets_arg: None,
        targets_file: None,
        pos_regions: Vec::new(),
        include_types: None,
        exclude_types: None,
        apply_filters: Vec::new(),
        min_alleles: None,
        max_alleles: None,
        min_ac: None,
        max_ac: None,
        min_af: None,
        max_af: None,
        gt_filter: None,
        known_only: false,
        novel_only: false,
        phased_only: false,
        exclude_phased: false,
        uncalled_only: false,
        exclude_uncalled: false,
        include_expr: None,
        exclude_expr: None,
    };

    let mut pos_args: Vec<String> = Vec::new();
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
            "-h" | "--header-only" => opts.header_only = true,
            "-H" | "--no-header" => opts.no_header = true,
            "--no-version" => opts.no_version = true,
            "-G" | "--drop-genotypes" => opts.drop_genotypes = true,
            "-I" | "--no-update" => opts.no_update = true,
            "-a" | "--trim-alt-alleles" => opts.trim_alt = true,
            "--force-samples" => opts.force_samples = true,
            "-k" | "--known" => opts.known_only = true,
            "-n" | "--novel" => opts.novel_only = true,
            "-p" | "--phased" => opts.phased_only = true,
            "-P" | "--exclude-phased" => opts.exclude_phased = true,
            "-u" | "--uncalled" => opts.uncalled_only = true,
            "-U" | "--exclude-uncalled" => opts.exclude_uncalled = true,
            "-o" | "--output" => opts.output = Some(PathBuf::from(next_val(&mut i, a)?)),
            "-O" | "--output-type" => {
                let v = next_val(&mut i, a)?;
                let (f, lvl) = OutputFormat::parse(&v)?;
                opts.out_fmt = f;
                if let Some(l) = lvl {
                    opts.comp_level = l;
                }
            }
            "-l" | "--compression-level" => {
                let v = next_val(&mut i, a)?;
                let n: i32 = v.parse().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, format!("invalid level '{}'", v))
                })?;
                opts.comp_level = if n < 0 { 6 } else { (n as u32).min(9) };
            }
            "--threads" | "-@" => {
                let v = next_val(&mut i, a)?;
                let n: usize = v.parse().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, format!("invalid threads '{}'", v))
                })?;
                opts.threads = n.max(1);
            }
            "-s" | "--samples" => opts.samples_arg = Some(next_val(&mut i, a)?),
            "-S" | "--samples-file" => opts.samples_file = Some(next_val(&mut i, a)?),
            "-r" | "--regions" => opts.regions_arg = Some(next_val(&mut i, a)?),
            "-R" | "--regions-file" => opts.regions_file = Some(next_val(&mut i, a)?),
            "-t" | "--targets" => opts.targets_arg = Some(next_val(&mut i, a)?),
            "-T" | "--targets-file" => opts.targets_file = Some(next_val(&mut i, a)?),
            "-v" | "--types" => opts.include_types = Some(parse_type_mask(&next_val(&mut i, a)?)?),
            "-V" | "--exclude-types" => {
                opts.exclude_types = Some(parse_type_mask(&next_val(&mut i, a)?)?)
            }
            "-f" | "--apply-filters" => {
                opts.apply_filters = parse_filter_list(&next_val(&mut i, a)?)
            }
            "-m" | "--min-alleles" => {
                opts.min_alleles = Some(next_val(&mut i, a)?.parse().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "invalid -m value")
                })?);
            }
            "-M" | "--max-alleles" => {
                opts.max_alleles = Some(next_val(&mut i, a)?.parse().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "invalid -M value")
                })?);
            }
            "-c" | "--min-ac" => opts.min_ac = Some(parse_ac_spec(&next_val(&mut i, a)?)?),
            "-C" | "--max-ac" => opts.max_ac = Some(parse_ac_spec(&next_val(&mut i, a)?)?),
            "-q" | "--min-af" => opts.min_af = Some(parse_af_spec(&next_val(&mut i, a)?)?),
            "-Q" | "--max-af" => opts.max_af = Some(parse_af_spec(&next_val(&mut i, a)?)?),
            "-g" | "--genotype" => {
                let v = next_val(&mut i, a)?;
                let (neg, body) = if let Some(r) = v.strip_prefix('^') {
                    (true, r)
                } else {
                    (false, v.as_str())
                };
                let gf = match body {
                    "hom" => GtFilter::Hom,
                    "het" => GtFilter::Het,
                    "miss" => GtFilter::Miss,
                    "ref" => GtFilter::Ref,
                    "alt" => GtFilter::Alt,
                    _ => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("unknown -g genotype '{}'", v),
                        ));
                    }
                };
                opts.gt_filter = Some((neg, gf));
            }
            "-i" | "--include" => opts.include_expr = Some(next_val(&mut i, a)?),
            "-e" | "--exclude" => opts.exclude_expr = Some(next_val(&mut i, a)?),
            s if s.starts_with("-O") && s.len() >= 3 => {
                let (f, lvl) = OutputFormat::parse(&s[2..])?;
                opts.out_fmt = f;
                if let Some(l) = lvl {
                    opts.comp_level = l;
                }
            }
            s if s.starts_with("-o") && s.len() >= 3 => opts.output = Some(PathBuf::from(&s[2..])),
            s if s.starts_with("-m") && s.len() >= 3 => {
                opts.min_alleles = Some(s[2..].parse().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "invalid -m value")
                })?);
            }
            s if s.starts_with("-M") && s.len() >= 3 => {
                opts.max_alleles = Some(s[2..].parse().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "invalid -M value")
                })?);
            }
            s if s.starts_with("-c") && s.len() >= 3 => opts.min_ac = Some(parse_ac_spec(&s[2..])?),
            s if s.starts_with("-C") && s.len() >= 3 => opts.max_ac = Some(parse_ac_spec(&s[2..])?),
            s if s.starts_with("-q") && s.len() >= 3 => opts.min_af = Some(parse_af_spec(&s[2..])?),
            s if s.starts_with("-Q") && s.len() >= 3 => opts.max_af = Some(parse_af_spec(&s[2..])?),
            s if s.starts_with("-v") && s.len() >= 3 => {
                opts.include_types = Some(parse_type_mask(&s[2..])?)
            }
            s if s.starts_with("-V") && s.len() >= 3 => {
                opts.exclude_types = Some(parse_type_mask(&s[2..])?)
            }
            s if s.starts_with("-f") && s.len() >= 3 => {
                opts.apply_filters = parse_filter_list(&s[2..])
            }
            s if s.starts_with("-s") && s.len() >= 3 => opts.samples_arg = Some(s[2..].to_string()),
            s if s.starts_with("-S") && s.len() >= 3 => {
                opts.samples_file = Some(s[2..].to_string())
            }
            s if s.starts_with("-r") && s.len() >= 3 => opts.regions_arg = Some(s[2..].to_string()),
            s if s.starts_with("-R") && s.len() >= 3 => {
                opts.regions_file = Some(s[2..].to_string())
            }
            s if s.starts_with("-t") && s.len() >= 3 => opts.targets_arg = Some(s[2..].to_string()),
            s if s.starts_with("-T") && s.len() >= 3 => {
                opts.targets_file = Some(s[2..].to_string())
            }
            s if s.starts_with("-i") && s.len() >= 3 => {
                opts.include_expr = Some(s[2..].to_string())
            }
            s if s.starts_with("-e") && s.len() >= 3 => {
                opts.exclude_expr = Some(s[2..].to_string())
            }
            s if s.starts_with("-@") && s.len() >= 3 => {
                let n: usize = s[2..].parse().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "invalid -@ threads")
                })?;
                opts.threads = n.max(1);
            }
            s if s.starts_with("-l") && s.len() >= 3 => {
                let n: i32 = s[2..].parse().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "invalid -l level")
                })?;
                opts.comp_level = if n < 0 { 6 } else { (n as u32).min(9) };
            }
            s if s.starts_with("--threads=") => {
                let n: usize = s["--threads=".len()..].parse().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "invalid --threads")
                })?;
                opts.threads = n.max(1);
            }
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("view: unrecognized option '{}'", s),
                ));
            }
            _ => pos_args.push(a.clone()),
        }
        i += 1;
    }

    if !pos_args.is_empty() {
        opts.input = PathBuf::from(&pos_args[0]);
        if pos_args.len() > 1 {
            opts.pos_regions = pos_args[1..].to_vec();
        }
    }
    Ok(opts)
}

pub fn run(args: &[String]) -> io::Result<()> {
    let opts = parse_args(args)?;
    init_rayon_pool(opts.threads);

    let mut reader = VariantReader::open(&opts.input, opts.threads)?;
    let sample_sel = resolve_sample_selection(
        &reader.header,
        opts.samples_arg.as_deref(),
        opts.samples_file.as_deref(),
        opts.force_samples,
    )?;

    // Build output header
    let mut out_header = if opts.drop_genotypes {
        reader.header.drop_samples()
    } else if let Some(ref sel) = sample_sel {
        reader.header.subset_samples(sel)
    } else {
        reader.header.clone()
    };
    if !opts.no_version {
        let mut cmd_args = vec!["view".to_string()];
        cmd_args.extend_from_slice(args);
        out_header.append_version_lines("view", &cmd_args[1..]);
    }

    let mut writer = VariantWriter::open(
        opts.output.as_deref(),
        opts.out_fmt,
        opts.comp_level,
        opts.threads,
    )?;

    if !opts.no_header || opts.out_fmt.is_bcf() {
        writer.write_header(&out_header, opts.out_fmt)?;
    }
    if opts.header_only {
        return writer.finish();
    }

    // Build RegionSet / TargetSet
    let mut regions_opt: Option<RegionSet> = None;
    if let Some(ref r) = opts.regions_arg {
        regions_opt = Some(RegionSet::parse_list(r, false)?);
    } else if let Some(ref rf) = opts.regions_file {
        regions_opt = Some(RegionSet::parse_file(rf, false)?);
    } else if !opts.pos_regions.is_empty() {
        let joined = opts.pos_regions.join(",");
        regions_opt = Some(RegionSet::parse_list(&joined, false)?);
    }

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
        Some(FilterExpr::compile(inc, &out_header, false)?)
    } else if let Some(ref exc) = opts.exclude_expr {
        Some(FilterExpr::compile(exc, &out_header, true)?)
    } else {
        None
    };

    // Fast path: raw passthrough (no filters, no sample subset, no drop genotypes, same format or simple VCF<->BCF)
    let has_filters = regions_opt.is_some()
        || targets_opt.is_some()
        || opts.include_types.is_some()
        || opts.exclude_types.is_some()
        || !opts.apply_filters.is_empty()
        || opts.min_alleles.is_some()
        || opts.max_alleles.is_some()
        || opts.min_ac.is_some()
        || opts.max_ac.is_some()
        || opts.min_af.is_some()
        || opts.max_af.is_some()
        || opts.gt_filter.is_some()
        || opts.known_only
        || opts.novel_only
        || opts.phased_only
        || opts.exclude_phased
        || opts.uncalled_only
        || opts.exclude_uncalled
        || expr_opt.is_some();

    let mutating_samples = sample_sel.is_some() || opts.drop_genotypes;

    // Ultra-fast zero-copy passthrough when VCF->VCF/VCF.GZ with no filters/subsetting
    if !has_filters && !mutating_samples && reader.kind == InputKind::Vcf && !opts.out_fmt.is_bcf() {
        let mut slab = Vec::with_capacity(4 * 1024 * 1024);
        while reader.next_vcf_slab(&mut slab)? {
            writer.write_bytes(&slab)?;
        }
        return writer.finish();
    }

    // Ultra-fast raw BCF->BCF passthrough when no filters/subsetting
    if !has_filters && !mutating_samples && reader.kind == InputKind::Bcf && opts.out_fmt.is_bcf() {
        let mut raw = Vec::with_capacity(4 * 1024 * 1024);
        let mut ranges = Vec::new();
        while reader.next_bcf_slab(&mut raw, &mut ranges)? {
            writer.write_bytes(&raw)?;
        }
        return writer.finish();
    }

    // Ultra-fast parallel BCF->VCF/VCF.GZ passthrough (skip redundant VCF re-parsing!)
    if !has_filters && !mutating_samples && reader.kind == InputKind::Bcf && !opts.out_fmt.is_bcf() {
        let mut slab = Vec::with_capacity(4 * 1024 * 1024);
        while reader.next_unified_vcf_slab(&mut slab, opts.threads)? {
            writer.write_bytes(&slab)?;
        }
        return writer.finish();
    }

    let n_out_samples = out_header.samples.len();
    let need_gt_stats = opts.min_ac.is_some()
        || opts.max_ac.is_some()
        || opts.min_af.is_some()
        || opts.max_af.is_some()
        || opts.gt_filter.is_some()
        || opts.phased_only
        || opts.exclude_phased
        || opts.uncalled_only
        || opts.exclude_uncalled
        || (sample_sel.is_some() && !opts.no_update);

    let mut slab = Vec::with_capacity(4 * 1024 * 1024);
    while reader.next_unified_vcf_slab(&mut slab, opts.threads)? {
        let chunks = split_slab_lines(&slab, opts.threads);
        let process_chunk = |chunk: &[u8]| -> io::Result<Vec<u8>> {
            let mut out_buf = Vec::with_capacity(chunk.len());
            let mut line_buf = Vec::with_capacity(1024);
            let mut bcf_scratch = BcfEncodeScratch::new();
            let mut pos = 0usize;
            while pos < chunk.len() {
                let end = memchr::memchr(b'\n', &chunk[pos..])
                    .map(|r| pos + r)
                    .unwrap_or(chunk.len());
                let raw_line = &chunk[pos..end];
                pos = (end + 1).min(chunk.len());
                if raw_line.is_empty() || raw_line[0] == b'#' {
                    continue;
                }
                let orig_view = VcfLineView::parse(raw_line)?;

                // Region & Target filtering
                if let Some(ref rset) = regions_opt {
                    if !rset.matches_bytes(orig_view.chrom, orig_view.pos, orig_view.end_pos()) {
                        continue;
                    }
                }
                if let Some(ref tset) = targets_opt {
                    if !tset.matches_bytes(orig_view.chrom, orig_view.pos, orig_view.end_pos()) {
                        continue;
                    }
                }

                // Known / novel
                if opts.known_only && orig_view.id == b"." {
                    continue;
                }
                if opts.novel_only && orig_view.id != b"." {
                    continue;
                }

                // FILTER status
                if !opts.apply_filters.is_empty()
                    && !filter_field_matches(orig_view.filter, &opts.apply_filters)
                {
                    continue;
                }

                // Variant type & allele count filters
                if opts.include_types.is_some()
                    || opts.exclude_types.is_some()
                    || opts.min_alleles.is_some()
                    || opts.max_alleles.is_some()
                {
                    let (tmask, n_alt) = classify_site(orig_view.ref_allele, orig_view.alt);
                    let n_alleles = n_alt + 1;
                    if let Some(ma) = opts.min_alleles {
                        if n_alleles < ma {
                            continue;
                        }
                    }
                    if let Some(ma) = opts.max_alleles {
                        if n_alleles > ma {
                            continue;
                        }
                    }
                    if let Some(inc) = opts.include_types {
                        let ref_wanted = (inc & (1 << 7)) != 0;
                        let other_mask = inc & !(1 << 7);
                        let matched = (tmask == VTYPE_REF && ref_wanted) || ((tmask & other_mask) != 0);
                        if !matched {
                            continue;
                        }
                    }
                    if let Some(exc) = opts.exclude_types {
                        let ref_excl = (exc & (1 << 7)) != 0;
                        let other_mask = exc & !(1 << 7);
                        let excluded = (tmask == VTYPE_REF && ref_excl) || ((tmask & other_mask) != 0);
                        if excluded {
                            continue;
                        }
                    }
                }

                // Materialize subsetted / genotype-dropped line if requested
                let active_line: &[u8] = if mutating_samples {
                    line_buf.clear();
                    build_subset_line(
                        &orig_view,
                        sample_sel.as_deref(),
                        opts.drop_genotypes,
                        !opts.no_update,
                        &mut line_buf,
                    )?;
                    &line_buf
                } else {
                    orig_view.raw
                };

                let view = if mutating_samples {
                    VcfLineView::parse(active_line)?
                } else {
                    orig_view
                };

                // Genotype / AC / AF / phased / uncalled filters
                if need_gt_stats {
                    let gs = compute_site_gt_stats(&view, n_out_samples);
                    // Bug #15D: when NOT subsetting samples (-s/-S), bcftools 1.13 trusts pre-existing
                    // INFO/AC and INFO/AN for -c/-C/-q/-Q if both tags are present!
                    let (ac_for_flt, an_for_flt): (Vec<u64>, u64) = if sample_sel.is_none()
                        && (opts.min_ac.is_some()
                            || opts.max_ac.is_some()
                            || opts.min_af.is_some()
                            || opts.max_af.is_some())
                    {
                        if let (Some(Some(an_b)), Some(Some(ac_b))) = (
                            crate::simd::info_field_lookup(view.info, b"AN"),
                            crate::simd::info_field_lookup(view.info, b"AC"),
                        ) {
                            if let Some(an_v) = crate::simd::parse_i64_fast(an_b) {
                                let mut ac_v = Vec::with_capacity(gs.ac.len().max(1));
                                let mut s = 0usize;
                                loop {
                                    let e = memchr::memchr(b',', &ac_b[s..])
                                        .map(|r| s + r)
                                        .unwrap_or(ac_b.len());
                                    ac_v.push(
                                        crate::simd::parse_i64_fast(&ac_b[s..e])
                                            .unwrap_or(0)
                                            .max(0) as u64,
                                    );
                                    if e == ac_b.len() {
                                        break;
                                    }
                                    s = e + 1;
                                }
                                (ac_v, an_v.max(0) as u64)
                            } else {
                                (gs.ac.clone(), gs.an)
                            }
                        } else {
                            (gs.ac.clone(), gs.an)
                        }
                    } else {
                        (gs.ac.clone(), gs.an)
                    };

                    if let Some((min_c, mode)) = opts.min_ac {
                        if mode.extract(&ac_for_flt, an_for_flt) < min_c {
                            continue;
                        }
                    }
                    if let Some((max_c, mode)) = opts.max_ac {
                        if mode.extract(&ac_for_flt, an_for_flt) > max_c {
                            continue;
                        }
                    }
                    if let Some((min_f, mode)) = opts.min_af {
                        let af = if an_for_flt == 0 {
                            0.0
                        } else {
                            (mode.extract(&ac_for_flt, an_for_flt) as f64) / (an_for_flt as f64)
                        };
                        if af < min_f {
                            continue;
                        }
                    }
                    if let Some((max_f, mode)) = opts.max_af {
                        let af = if an_for_flt == 0 {
                            0.0
                        } else {
                            (mode.extract(&ac_for_flt, an_for_flt) as f64) / (an_for_flt as f64)
                        };
                        if af > max_f {
                            continue;
                        }
                    }
                    if let Some((neg, gf)) = opts.gt_filter {
                        let cond = match gf {
                            GtFilter::Hom => gs.n_hom_ref > 0 || gs.n_hom_alt > 0,
                            GtFilter::Het => gs.n_het > 0,
                            GtFilter::Miss => gs.n_missing_samples > 0,
                            GtFilter::Ref => gs.n_hom_ref > 0,
                            GtFilter::Alt => gs.n_hom_alt > 0 || gs.n_het > 0,
                        };
                        if neg {
                            if cond {
                                continue;
                            }
                        } else if !cond {
                            continue;
                        }
                    }
                    if opts.phased_only && !gs.all_phased {
                        continue;
                    }
                    if opts.exclude_phased && gs.all_phased {
                        continue;
                    }
                    if opts.uncalled_only && gs.an > 0 {
                        continue;
                    }
                    if opts.exclude_uncalled && gs.an == 0 {
                        continue;
                    }
                }

                // Expression filter (-i / -e)
                if let Some(ref expr) = expr_opt {
                    if !expr.site_passes(&view, n_out_samples) {
                        continue;
                    }
                }

                // Emit record
                if opts.out_fmt.is_bcf() {
                    encode_vcf_line_to_bcf(&view, &out_header, &mut bcf_scratch, &mut out_buf)?;
                } else {
                    out_buf.extend_from_slice(view.raw);
                    out_buf.push(b'\n');
                }
            }
            Ok(out_buf)
        };

        if opts.threads > 1 && chunks.len() > 1 {
            let parts: io::Result<Vec<Vec<u8>>> = chunks.par_iter().map(|c| process_chunk(c)).collect();
            for p in parts? {
                writer.write_bytes(&p)?;
            }
        } else if !chunks.is_empty() {
            let p = process_chunk(chunks[0])?;
            writer.write_bytes(&p)?;
        }
    }

    writer.finish()
}

fn build_subset_line(
    orig: &VcfLineView<'_>,
    sample_sel: Option<&[usize]>,
    drop_gt: bool,
    update_ac_an: bool,
    out: &mut Vec<u8>,
) -> io::Result<()> {
    // First 7 columns
    out.extend_from_slice(orig.chrom);
    out.push(b'\t');
    out.extend_from_slice(orig.pos_bytes);
    out.push(b'\t');
    out.extend_from_slice(orig.id);
    out.push(b'\t');
    out.extend_from_slice(orig.ref_allele);
    out.push(b'\t');
    out.extend_from_slice(orig.alt);
    out.push(b'\t');
    out.extend_from_slice(orig.qual);
    out.push(b'\t');
    out.extend_from_slice(orig.filter);
    out.push(b'\t');

    if drop_gt {
        out.extend_from_slice(orig.info);
        return Ok(());
    }

    let Some(sel) = sample_sel else {
        out.extend_from_slice(orig.info);
        if let Some(fmt) = orig.format {
            out.push(b'\t');
            out.extend_from_slice(fmt);
            if let Some(sraw) = orig.samples_slice {
                out.push(b'\t');
                out.extend_from_slice(sraw);
            }
        }
        return Ok(());
    };

    if sel.is_empty() {
        out.extend_from_slice(orig.info);
        return Ok(());
    }

    // Collect sample slices
    let sraw = orig.samples_slice.unwrap_or(b"");
    let mut slices: Vec<&[u8]> = Vec::new();
    let mut ss = 0usize;
    while ss <= sraw.len() && !sraw.is_empty() {
        let se = memchr::memchr(b'\t', &sraw[ss..])
            .map(|r| ss + r)
            .unwrap_or(sraw.len());
        slices.push(&sraw[ss..se]);
        if se == sraw.len() {
            break;
        }
        ss = se + 1;
    }

    // Compute updated AC/AN on the subset if requested
    let mut sub_samples_buf = Vec::with_capacity(sel.len() * 16);
    for (k, &idx) in sel.iter().enumerate() {
        if k > 0 {
            sub_samples_buf.push(b'\t');
        }
        if let Some(s) = slices.get(idx) {
            sub_samples_buf.extend_from_slice(s);
        } else {
            sub_samples_buf.push(b'.');
        }
    }

    if update_ac_an && orig.format.is_some() {
        let tmp_view = VcfLineView {
            samples_slice: Some(&sub_samples_buf),
            ..*orig
        };
        let gs = compute_site_gt_stats(&tmp_view, sel.len());
        update_info_ac_an(orig.info, &gs.ac, gs.an, out);
    } else {
        out.extend_from_slice(orig.info);
    }

    if let Some(fmt) = orig.format {
        out.push(b'\t');
        out.extend_from_slice(fmt);
        out.push(b'\t');
        out.extend_from_slice(&sub_samples_buf);
    }
    Ok(())
}

pub fn check_path_exists(p: &Path) -> io::Result<()> {
    if p != Path::new("-") && !p.exists() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("file not found: {}", p.display()),
        ));
    }
    Ok(())
}
