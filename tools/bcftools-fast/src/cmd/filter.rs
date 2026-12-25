//! Clean-room parallel implementation of `bcftools 1.13 filter`.
//! Supports `-i`/`-e`, `-s <FILTER>`, `-m +|x`, `-S .|0`, `--SnpGap`/`-g`, `--IndelGap`/`-G`.

use std::collections::VecDeque;
use std::io;
use std::path::PathBuf;

use rayon::prelude::*;

use crate::bcf::{encode_vcf_line_to_bcf, BcfEncodeScratch};
use crate::cmd::{init_rayon_pool, split_slab_lines};
use crate::expr::FilterExpr;
use crate::io::{LineCursor, OutputFormat, VariantReader, VariantWriter};
use crate::region::RegionSet;
use crate::simd::format_field_index;
use crate::vcf::{classify_site, VcfLineView, VTYPE_INDEL, VTYPE_SNP};

struct FilterOpts {
    input: PathBuf,
    output: Option<PathBuf>,
    out_fmt: OutputFormat,
    comp_level: u32,
    threads: usize,
    no_version: bool,
    include_expr: Option<String>,
    exclude_expr: Option<String>,
    soft_filter: Option<String>,
    mode_add: bool,
    mode_reset: bool,
    set_gts: Option<u8>, // b'.' or b'0'
    snp_gap: Option<u64>,
    indel_gap: Option<u64>,
    regions_arg: Option<String>,
    regions_file: Option<String>,
    targets_arg: Option<String>,
    targets_file: Option<String>,
}

fn parse_args(args: &[String]) -> io::Result<FilterOpts> {
    let mut opts = FilterOpts {
        input: PathBuf::from("-"),
        output: None,
        out_fmt: OutputFormat::Vcf,
        comp_level: 6,
        threads: 1,
        no_version: false,
        include_expr: None,
        exclude_expr: None,
        soft_filter: None,
        mode_add: false,
        mode_reset: false,
        set_gts: None,
        snp_gap: None,
        indel_gap: None,
        regions_arg: None,
        regions_file: None,
        targets_arg: None,
        targets_file: None,
    };
    let mut pos = Vec::new();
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
            "--no-version" => opts.no_version = true,
            "-i" | "--include" => opts.include_expr = Some(next_val(&mut i, a)?),
            "-e" | "--exclude" => opts.exclude_expr = Some(next_val(&mut i, a)?),
            "-s" | "--soft-filter" => opts.soft_filter = Some(next_val(&mut i, a)?),
            "-m" | "--mode" => {
                let v = next_val(&mut i, a)?;
                if v.contains('+') {
                    opts.mode_add = true;
                }
                if v.contains('x') {
                    opts.mode_reset = true;
                }
            }
            "-S" | "--set-GTs" => {
                let v = next_val(&mut i, a)?;
                opts.set_gts = match v.as_str() {
                    "." | "./." => Some(b'.'),
                    "0" | "0/0" => Some(b'0'),
                    _ => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("filter -S expects '.' or '0', got '{}'", v),
                        ));
                    }
                };
            }
            "-g" | "--SnpGap" => {
                let v = next_val(&mut i, a)?;
                let num = v.split(':').next().unwrap_or(&v);
                opts.snp_gap = Some(num.parse::<u64>().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, format!("invalid -g '{}'", v))
                })?);
            }
            "-G" | "--IndelGap" => {
                let v = next_val(&mut i, a)?;
                opts.indel_gap = Some(v.parse::<u64>().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, format!("invalid -G '{}'", v))
                })?);
            }
            "-o" | "--output" => opts.output = Some(PathBuf::from(next_val(&mut i, a)?)),
            "-O" | "--output-type" => {
                let (f, lvl) = OutputFormat::parse(&next_val(&mut i, a)?)?;
                opts.out_fmt = f;
                if let Some(l) = lvl {
                    opts.comp_level = l;
                }
            }
            "-l" | "--compression-level" => {
                let n: i32 = next_val(&mut i, a)?.parse().unwrap_or(6);
                opts.comp_level = if n < 0 { 6 } else { (n as u32).min(9) };
            }
            "-r" | "--regions" => opts.regions_arg = Some(next_val(&mut i, a)?),
            "-R" | "--regions-file" => opts.regions_file = Some(next_val(&mut i, a)?),
            "-t" | "--targets" => opts.targets_arg = Some(next_val(&mut i, a)?),
            "-T" | "--targets-file" => opts.targets_file = Some(next_val(&mut i, a)?),
            "--threads" | "-@" => {
                opts.threads = next_val(&mut i, a)?.parse::<usize>().unwrap_or(1).max(1);
            }
            s if s.starts_with("-O") && s.len() >= 3 => {
                let (f, lvl) = OutputFormat::parse(&s[2..])?;
                opts.out_fmt = f;
                if let Some(l) = lvl {
                    opts.comp_level = l;
                }
            }
            s if s.starts_with("-o") && s.len() >= 3 => opts.output = Some(PathBuf::from(&s[2..])),
            s if s.starts_with("-s") && s.len() >= 3 => opts.soft_filter = Some(s[2..].to_string()),
            s if s.starts_with("-m") && s.len() >= 3 => {
                if s[2..].contains('+') {
                    opts.mode_add = true;
                }
                if s[2..].contains('x') {
                    opts.mode_reset = true;
                }
            }
            s if s.starts_with("-S") && s.len() >= 3 => {
                opts.set_gts = if &s[2..] == "0" { Some(b'0') } else { Some(b'.') };
            }
            s if s.starts_with("-i") && s.len() >= 3 => {
                opts.include_expr = Some(s[2..].to_string())
            }
            s if s.starts_with("-e") && s.len() >= 3 => {
                opts.exclude_expr = Some(s[2..].to_string())
            }
            s if s.starts_with("-g") && s.len() >= 3 => {
                let num = s[2..].split(':').next().unwrap_or(&s[2..]);
                opts.snp_gap = Some(num.parse().unwrap_or(0));
            }
            s if s.starts_with("-G") && s.len() >= 3 => {
                opts.indel_gap = Some(s[2..].parse().unwrap_or(0));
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
                    format!("filter: unrecognized option '{}'", s),
                ));
            }
            _ => pos.push(a.clone()),
        }
        i += 1;
    }
    if let Some(p) = pos.first() {
        opts.input = PathBuf::from(p);
    }
    Ok(opts)
}

pub fn run(args: &[String]) -> io::Result<()> {
    let opts = parse_args(args)?;
    init_rayon_pool(opts.threads);

    let mut reader = VariantReader::open(&opts.input, opts.threads)?;
    let mut out_header = reader.header.clone();

    let soft_name = opts.soft_filter.as_ref().map(|s| {
        if s == "+" {
            "Filter".to_string()
        } else {
            s.clone()
        }
    });

    if let Some(ref fname) = soft_name {
        let desc = if let Some(ref e) = opts.exclude_expr {
            format!("Set if true: {}", e)
        } else if let Some(ref i) = opts.include_expr {
            format!("Set if not true: {}", i)
        } else {
            "Filtered".to_string()
        };
        out_header.add_filter_meta(fname, &desc);
    }
    if let Some(gap) = opts.snp_gap {
        out_header.add_filter_meta(
            "SnpGap",
            &format!("SNP within {} bp of an indel", gap),
        );
    }
    if let Some(gap) = opts.indel_gap {
        out_header.add_filter_meta(
            "IndelGap",
            &format!("Cluster of indels separated by {} or fewer base pairs allowing only one to pass", gap),
        );
    }
    if !opts.no_version {
        out_header.append_version_lines("filter", args);
    }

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
        Some(FilterExpr::compile(inc, &out_header, false)?)
    } else if let Some(ref exc) = opts.exclude_expr {
        Some(FilterExpr::compile(exc, &out_header, true)?)
    } else {
        None
    };

    let mut writer = VariantWriter::open(
        opts.output.as_deref(),
        opts.out_fmt,
        opts.comp_level,
        opts.threads,
    )?;
    writer.write_header(&out_header, opts.out_fmt)?;

    let n_samples = out_header.samples.len();

    // If gap filters are active, use streaming window processor
    if opts.snp_gap.is_some() || opts.indel_gap.is_some() {
        run_gap_filtered(
            reader,
            &out_header,
            &opts,
            soft_name.as_deref(),
            expr_opt.as_ref(),
            regions_opt.as_ref(),
            targets_opt.as_ref(),
            &mut writer,
        )?;
        return writer.finish();
    }

    // Ultra-fast parallel chunk processing
    let mut slab = Vec::with_capacity(4 * 1024 * 1024);
    while reader.next_unified_vcf_slab(&mut slab, opts.threads)? {
        let chunks = split_slab_lines(&slab, opts.threads);
        let process_chunk = |chunk: &[u8]| -> io::Result<Vec<u8>> {
            let mut out_buf = Vec::with_capacity(chunk.len());
            let mut mod_line = Vec::with_capacity(1024);
            let mut bcf_scratch = BcfEncodeScratch::new();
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

                let (passed, sample_mask) = if let Some(ref expr) = expr_opt {
                    if opts.set_gts.is_some() {
                        let (p, sm) = expr.eval_with_samples(&view, n_samples);
                        (p, Some(sm))
                    } else {
                        (expr.site_passes(&view, n_samples), None)
                    }
                } else {
                    (true, None)
                };

                // Hard filter drop if no -s and no -S
                if !passed && soft_name.is_none() && opts.set_gts.is_none() {
                    continue;
                }

                // Determine whether line needs rewriting
                let need_rewrite = soft_name.is_some()
                    || opts.mode_reset
                    || (opts.set_gts.is_some() && sample_mask.as_ref().map(|m| m.iter().any(|&b| !b)).unwrap_or(false));

                let final_bytes: &[u8] = if need_rewrite {
                    mod_line.clear();
                    rewrite_filtered_line(
                        &view,
                        passed,
                        soft_name.as_deref(),
                        opts.mode_add,
                        opts.mode_reset,
                        opts.set_gts,
                        sample_mask.as_deref(),
                        &mut mod_line,
                    );
                    &mod_line
                } else {
                    view.raw
                };

                if opts.out_fmt.is_bcf() {
                    let fview = VcfLineView::parse(final_bytes)?;
                    encode_vcf_line_to_bcf(&fview, &out_header, &mut bcf_scratch, &mut out_buf)?;
                } else {
                    out_buf.extend_from_slice(final_bytes);
                    out_buf.push(b'\n');
                }
            }
            Ok(out_buf)
        };

        if opts.threads > 1 && chunks.len() > 1 {
            let parts: io::Result<Vec<Vec<u8>>> =
                chunks.par_iter().map(|c| process_chunk(c)).collect();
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

#[allow(clippy::too_many_arguments)]
fn rewrite_filtered_line(
    view: &VcfLineView<'_>,
    passed: bool,
    soft_name: Option<&str>,
    mode_add: bool,
    mode_reset: bool,
    set_gts: Option<u8>,
    sample_mask: Option<&[bool]>,
    out: &mut Vec<u8>,
) {
    out.extend_from_slice(view.chrom);
    out.push(b'\t');
    out.extend_from_slice(view.pos_bytes);
    out.push(b'\t');
    out.extend_from_slice(view.id);
    out.push(b'\t');
    out.extend_from_slice(view.ref_allele);
    out.push(b'\t');
    out.extend_from_slice(view.alt);
    out.push(b'\t');
    out.extend_from_slice(view.qual);
    out.push(b'\t');

    // FILTER column
    if let Some(fname) = soft_name {
        if passed {
            if mode_reset || view.filter == b"." {
                out.extend_from_slice(b"PASS");
            } else {
                out.extend_from_slice(view.filter);
            }
        } else if mode_add && view.filter != b"." && view.filter != b"PASS" {
            out.extend_from_slice(view.filter);
            // Avoid duplicate tag
            let already = view
                .filter
                .split(|&b| b == b';')
                .any(|t| t == fname.as_bytes());
            if !already {
                out.push(b';');
                out.extend_from_slice(fname.as_bytes());
            }
        } else {
            out.extend_from_slice(fname.as_bytes());
        }
    } else if passed && mode_reset {
        out.extend_from_slice(b"PASS");
    } else {
        out.extend_from_slice(view.filter);
    }

    out.push(b'\t');

    // If -S masked genotypes, build masked sample block first so we can update INFO/AC and INFO/AN
    if let (Some(fmt), Some(sraw), Some(rep_ch), Some(smask)) =
        (view.format, view.samples_slice, set_gts, sample_mask)
    {
        if let Some(gt_idx) = format_field_index(fmt, b"GT") {
            let mut masked_samples = Vec::with_capacity(sraw.len());
            let mut ss = 0usize;
            let mut si = 0usize;
            while ss <= sraw.len() {
                let se = memchr::memchr(b'\t', &sraw[ss..])
                    .map(|r| ss + r)
                    .unwrap_or(sraw.len());
                if si > 0 {
                    masked_samples.push(b'\t');
                }
                let scol = &sraw[ss..se];
                let spass = smask.get(si).copied().unwrap_or(true);
                if spass {
                    masked_samples.extend_from_slice(scol);
                } else {
                    mask_sample_gt(scol, gt_idx, rep_ch, &mut masked_samples);
                }
                si += 1;
                if se == sraw.len() {
                    break;
                }
                ss = se + 1;
            }
            let tmp_view = VcfLineView {
                samples_slice: Some(&masked_samples),
                ..*view
            };
            let gs = crate::expr::compute_site_gt_stats(&tmp_view, si);
            crate::cmd::update_info_ac_an(view.info, &gs.ac, gs.an, out);
            out.push(b'\t');
            out.extend_from_slice(fmt);
            out.push(b'\t');
            out.extend_from_slice(&masked_samples);
            return;
        }
    }

    out.extend_from_slice(view.info);
    if let Some(fmt) = view.format {
        out.push(b'\t');
        out.extend_from_slice(fmt);
        if let Some(sraw) = view.samples_slice {
            out.push(b'\t');
            out.extend_from_slice(sraw);
        }
    }
}

fn mask_sample_gt(scol: &[u8], gt_idx: usize, rep_ch: u8, out: &mut Vec<u8>) {
    let mut fi = 0usize;
    let mut s = 0usize;
    while s <= scol.len() {
        let e = memchr::memchr(b':', &scol[s..])
            .map(|r| s + r)
            .unwrap_or(scol.len());
        if fi > 0 {
            out.push(b':');
        }
        let tok = &scol[s..e];
        if fi == gt_idx {
            let mut in_num = false;
            for &b in tok {
                if b == b'/' || b == b'|' {
                    out.push(if rep_ch == b'.' { b'/' } else { b });
                    in_num = false;
                } else if (b.is_ascii_digit() || b == b'.') && !in_num {
                    out.push(rep_ch);
                    in_num = true;
                }
            }
        } else {
            out.extend_from_slice(tok);
        }
        fi += 1;
        if e == scol.len() {
            break;
        }
        s = e + 1;
    }
}

struct GapRec {
    raw: Vec<u8>,
    chrom: Vec<u8>,
    pos: u64,
    end: u64,
    is_snp: bool,
    is_indel: bool,
    qual: f64,
    extra_filter: Option<&'static str>,
}

#[allow(clippy::too_many_arguments)]
fn run_gap_filtered(
    reader: VariantReader,
    out_header: &crate::vcf::VcfHeader,
    opts: &FilterOpts,
    soft_name: Option<&str>,
    expr_opt: Option<&FilterExpr>,
    regions_opt: Option<&RegionSet>,
    targets_opt: Option<&RegionSet>,
    writer: &mut VariantWriter,
) -> io::Result<()> {
    let mut cursor = LineCursor::new(reader, opts.threads);
    let mut window: VecDeque<GapRec> = VecDeque::new();
    let max_gap = opts.snp_gap.unwrap_or(0).max(opts.indel_gap.unwrap_or(0));
    let n_samples = out_header.samples.len();
    let mut bcf_scratch = BcfEncodeScratch::new();
    let mut out_buf = Vec::with_capacity(64 * 1024);

    let emit_rec = |rec: &GapRec,
                    out_buf: &mut Vec<u8>,
                    bcf_scratch: &mut BcfEncodeScratch|
     -> io::Result<()> {
        let view = VcfLineView::parse(&rec.raw)?;
        let (mut passed, smask) = if let Some(expr) = expr_opt {
            if opts.set_gts.is_some() {
                let (p, sm) = expr.eval_with_samples(&view, n_samples);
                (p, Some(sm))
            } else {
                (expr.site_passes(&view, n_samples), None)
            }
        } else {
            (true, None)
        };
        let mut fname_to_apply = soft_name;
        if let Some(gf) = rec.extra_filter {
            passed = false;
            if fname_to_apply.is_none() {
                fname_to_apply = Some(gf);
            }
        }
        if !passed && fname_to_apply.is_none() && opts.set_gts.is_none() {
            return Ok(());
        }
        let mut line_buf = Vec::with_capacity(rec.raw.len() + 32);
        rewrite_filtered_line(
            &view,
            passed,
            fname_to_apply,
            opts.mode_add,
            opts.mode_reset,
            opts.set_gts,
            smask.as_deref(),
            &mut line_buf,
        );
        if opts.out_fmt.is_bcf() {
            let fv = VcfLineView::parse(&line_buf)?;
            encode_vcf_line_to_bcf(&fv, out_header, bcf_scratch, out_buf)?;
        } else {
            out_buf.extend_from_slice(&line_buf);
            out_buf.push(b'\n');
        }
        Ok(())
    };

    while let Some(raw) = cursor.next_line()? {
        let view = VcfLineView::parse(&raw)?;
        if let Some(rset) = regions_opt {
            if !rset.matches_bytes(view.chrom, view.pos, view.end_pos()) {
                continue;
            }
        }
        if let Some(tset) = targets_opt {
            if !tset.matches_bytes(view.chrom, view.pos, view.end_pos()) {
                continue;
            }
        }
        let (tmask, _) = classify_site(view.ref_allele, view.alt);
        let is_snp = (tmask & VTYPE_SNP) != 0;
        let is_indel = (tmask & VTYPE_INDEL) != 0;
        let qual = crate::simd::parse_f64_fast(view.qual).unwrap_or(-1.0);
        let cur_chrom = view.chrom.to_vec();
        let cur_pos = view.pos;
        let cur_end = view.end_pos();

        // Flush records that are out of gap range or on previous chrom
        while let Some(front) = window.front() {
            if front.chrom != cur_chrom || front.end + max_gap < cur_pos {
                let rec = window.pop_front().unwrap();
                emit_rec(&rec, &mut out_buf, &mut bcf_scratch)?;
                if out_buf.len() >= 256 * 1024 {
                    writer.write_bytes(&out_buf)?;
                    out_buf.clear();
                }
            } else {
                break;
            }
        }

        let mut new_rec = GapRec {
            raw,
            chrom: cur_chrom,
            pos: cur_pos,
            end: cur_end,
            is_snp,
            is_indel,
            qual,
            extra_filter: None,
        };

        // Check interactions with records currently in window
        for prev in window.iter_mut() {
            if let Some(sg) = opts.snp_gap {
                if prev.is_indel && new_rec.is_snp && new_rec.pos <= prev.end + sg {
                    new_rec.extra_filter = Some("SnpGap");
                }
                if prev.is_snp && new_rec.is_indel && prev.pos + sg >= new_rec.pos {
                    prev.extra_filter = Some("SnpGap");
                }
            }
            if let Some(ig) = opts.indel_gap {
                if prev.is_indel
                    && new_rec.is_indel
                    && new_rec.pos <= prev.end + ig
                    && prev.extra_filter.is_none()
                    && new_rec.extra_filter.is_none()
                {
                    if new_rec.qual > prev.qual {
                        prev.extra_filter = Some("IndelGap");
                    } else {
                        new_rec.extra_filter = Some("IndelGap");
                    }
                }
            }
        }
        window.push_back(new_rec);
    }

    while let Some(rec) = window.pop_front() {
        emit_rec(&rec, &mut out_buf, &mut bcf_scratch)?;
    }
    if !out_buf.is_empty() {
        writer.write_bytes(&out_buf)?;
    }
    Ok(())
}
