//! Clean-room parallel implementation of `bcftools 1.13 query`.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use rayon::prelude::*;

use crate::cmd::{init_rayon_pool, resolve_sample_selection, split_slab_lines};
use crate::expr::FilterExpr;
use crate::io::VariantReader;
use crate::region::RegionSet;
use crate::simd::{colon_subfield, format_field_index, info_field_lookup};
use crate::vcf::{
    classify_site, VcfHeader, VcfLineView, VTYPE_BND, VTYPE_INDEL, VTYPE_MNP, VTYPE_OTHER,
    VTYPE_REF, VTYPE_SNP,
};

struct QueryOpts {
    input: PathBuf,
    output: Option<PathBuf>,
    format: Option<String>,
    list_samples: bool,
    print_header: bool,
    allow_undef: bool,
    samples_arg: Option<String>,
    samples_file: Option<String>,
    regions_arg: Option<String>,
    regions_file: Option<String>,
    targets_arg: Option<String>,
    targets_file: Option<String>,
    include_expr: Option<String>,
    exclude_expr: Option<String>,
    threads: usize,
}

fn parse_args(args: &[String]) -> io::Result<QueryOpts> {
    let mut opts = QueryOpts {
        input: PathBuf::from("-"),
        output: None,
        format: None,
        list_samples: false,
        print_header: false,
        allow_undef: false,
        samples_arg: None,
        samples_file: None,
        regions_arg: None,
        regions_file: None,
        targets_arg: None,
        targets_file: None,
        include_expr: None,
        exclude_expr: None,
        threads: 1,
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
            "-l" | "--list-samples" => opts.list_samples = true,
            "-H" | "--print-header" => opts.print_header = true,
            "-u" | "--allow-undef-tags" => opts.allow_undef = true,
            "-f" | "--format" => opts.format = Some(next_val(&mut i, a)?),
            "-o" | "--output" => opts.output = Some(PathBuf::from(next_val(&mut i, a)?)),
            "-s" | "--samples" => opts.samples_arg = Some(next_val(&mut i, a)?),
            "-S" | "--samples-file" => opts.samples_file = Some(next_val(&mut i, a)?),
            "-r" | "--regions" => opts.regions_arg = Some(next_val(&mut i, a)?),
            "-R" | "--regions-file" => opts.regions_file = Some(next_val(&mut i, a)?),
            "-t" | "--targets" => opts.targets_arg = Some(next_val(&mut i, a)?),
            "-T" | "--targets-file" => opts.targets_file = Some(next_val(&mut i, a)?),
            "-i" | "--include" => opts.include_expr = Some(next_val(&mut i, a)?),
            "-e" | "--exclude" => opts.exclude_expr = Some(next_val(&mut i, a)?),
            "--threads" | "-@" => {
                opts.threads = next_val(&mut i, a)?.parse::<usize>().unwrap_or(1).max(1);
            }
            s if s.starts_with("-f") && s.len() >= 3 => opts.format = Some(s[2..].to_string()),
            s if s.starts_with("-o") && s.len() >= 3 => opts.output = Some(PathBuf::from(&s[2..])),
            s if s.starts_with("-s") && s.len() >= 3 => opts.samples_arg = Some(s[2..].to_string()),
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
                    format!("query: unrecognized option '{}'", s),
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

#[derive(Clone, Debug)]
enum FmtOp {
    Lit(Vec<u8>),
    Chrom,
    Pos,
    Id,
    Ref,
    Alt,
    FirstAlt,
    Qual,
    Filter,
    Type,
    Line,
    InfoRaw,
    InfoTag(Vec<u8>),
    SampleBlock(Vec<SampleOp>),
}

#[derive(Clone, Debug)]
enum SampleOp {
    Lit(Vec<u8>),
    SampleName,
    FmtTag(Vec<u8>),
    Chrom,
    Pos,
    Ref,
    Alt,
}

fn compile_format(spec: &str, header: &VcfHeader, allow_undef: bool) -> io::Result<Vec<FmtOp>> {
    let b = spec.as_bytes();
    let mut ops = Vec::new();
    let mut lit = Vec::new();
    let mut i = 0;

    let flush_lit = |lit: &mut Vec<u8>, ops: &mut Vec<FmtOp>| {
        if !lit.is_empty() {
            ops.push(FmtOp::Lit(std::mem::take(lit)));
        }
    };

    while i < b.len() {
        match b[i] {
            b'\\' => {
                if i + 1 < b.len() {
                    match b[i + 1] {
                        b'n' => lit.push(b'\n'),
                        b't' => lit.push(b'\t'),
                        b'r' => lit.push(b'\r'),
                        other => lit.push(other),
                    }
                    i += 2;
                } else {
                    lit.push(b'\\');
                    i += 1;
                }
            }
            b'[' => {
                flush_lit(&mut lit, &mut ops);
                i += 1;
                let start = i;
                while i < b.len() && b[i] != b']' {
                    if b[i] == b'\\' && i + 1 < b.len() {
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
                if i >= b.len() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "unclosed '[' in query format",
                    ));
                }
                let inner = &spec[start..i];
                i += 1; // skip ']'
                ops.push(FmtOp::SampleBlock(compile_sample_block(inner, header, allow_undef)?));
            }
            b'%' => {
                flush_lit(&mut lit, &mut ops);
                i += 1;
                if i < b.len() && b[i] == b'%' {
                    lit.push(b'%');
                    i += 1;
                    continue;
                }
                let (tag, next_i) = read_tag_name(spec, i)?;
                i = next_i;
                let op = match tag {
                    "CHROM" => FmtOp::Chrom,
                    "POS" => FmtOp::Pos,
                    "ID" => FmtOp::Id,
                    "REF" => FmtOp::Ref,
                    "ALT" => FmtOp::Alt,
                    "FIRST_ALT" => FmtOp::FirstAlt,
                    "QUAL" => FmtOp::Qual,
                    "FILTER" => FmtOp::Filter,
                    "TYPE" => FmtOp::Type,
                    "LINE" => FmtOp::Line,
                    "INFO" => FmtOp::InfoRaw,
                    other => {
                        let key = other.strip_prefix("INFO/").unwrap_or(other);
                        if !allow_undef && !header.infos.contains_key(key) {
                            // Tolerate standard tags if absent or error? bcftools errors unless -u
                            // Wait: allow common INFO tags if present in header, otherwise return "." when -u
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidInput,
                                format!("tag '{}' not found in header (use -u to print '.')", other),
                            ));
                        }
                        FmtOp::InfoTag(key.as_bytes().to_vec())
                    }
                };
                ops.push(op);
            }
            c => {
                lit.push(c);
                i += 1;
            }
        }
    }
    flush_lit(&mut lit, &mut ops);
    Ok(ops)
}

fn compile_sample_block(
    inner: &str,
    header: &VcfHeader,
    allow_undef: bool,
) -> io::Result<Vec<SampleOp>> {
    let b = inner.as_bytes();
    let mut ops = Vec::new();
    let mut lit = Vec::new();
    let mut i = 0;

    let flush_lit = |lit: &mut Vec<u8>, ops: &mut Vec<SampleOp>| {
        if !lit.is_empty() {
            ops.push(SampleOp::Lit(std::mem::take(lit)));
        }
    };

    while i < b.len() {
        match b[i] {
            b'\\' => {
                if i + 1 < b.len() {
                    match b[i + 1] {
                        b'n' => lit.push(b'\n'),
                        b't' => lit.push(b'\t'),
                        b'r' => lit.push(b'\r'),
                        other => lit.push(other),
                    }
                    i += 2;
                } else {
                    lit.push(b'\\');
                    i += 1;
                }
            }
            b'%' => {
                flush_lit(&mut lit, &mut ops);
                i += 1;
                let (tag, next_i) = read_tag_name(inner, i)?;
                i = next_i;
                let op = match tag {
                    "SAMPLE" => SampleOp::SampleName,
                    "CHROM" => SampleOp::Chrom,
                    "POS" => SampleOp::Pos,
                    "REF" => SampleOp::Ref,
                    "ALT" => SampleOp::Alt,
                    other => {
                        let key = other
                            .strip_prefix("FMT/")
                            .or_else(|| other.strip_prefix("FORMAT/"))
                            .unwrap_or(other);
                        if !allow_undef && key != "GT" && !header.formats.contains_key(key) {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidInput,
                                format!("FORMAT tag '{}' not found in header", key),
                            ));
                        }
                        SampleOp::FmtTag(key.as_bytes().to_vec())
                    }
                };
                ops.push(op);
            }
            c => {
                lit.push(c);
                i += 1;
            }
        }
    }
    flush_lit(&mut lit, &mut ops);
    Ok(ops)
}

fn read_tag_name(s: &str, start: usize) -> io::Result<(&str, usize)> {
    let b = s.as_bytes();
    if start < b.len() && b[start] == b'{' {
        let mut i = start + 1;
        while i < b.len() && b[i] != b'}' {
            i += 1;
        }
        if i >= b.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "unclosed '{' in format tag",
            ));
        }
        Ok((&s[start + 1..i], i + 1))
    } else {
        let mut i = start;
        while i < b.len()
            && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'/' || b[i] == b'.')
        {
            i += 1;
        }
        Ok((&s[start..i], i))
    }
}

fn format_header_line(ops: &[FmtOp], samples: &[String], sel: &[usize]) -> String {
    let mut out = String::from("# ");
    let mut col = 1usize;
    for op in ops {
        match op {
            FmtOp::Lit(l) => {
                let s = String::from_utf8_lossy(l);
                if s != "\n" {
                    out.push_str(&s);
                }
            }
            FmtOp::Chrom => {
                out.push_str(&format!("[{}]CHROM", col));
                col += 1;
            }
            FmtOp::Pos => {
                out.push_str(&format!("[{}]POS", col));
                col += 1;
            }
            FmtOp::Id => {
                out.push_str(&format!("[{}]ID", col));
                col += 1;
            }
            FmtOp::Ref => {
                out.push_str(&format!("[{}]REF", col));
                col += 1;
            }
            FmtOp::Alt => {
                out.push_str(&format!("[{}]ALT", col));
                col += 1;
            }
            FmtOp::FirstAlt => {
                out.push_str(&format!("[{}]FIRST_ALT", col));
                col += 1;
            }
            FmtOp::Qual => {
                out.push_str(&format!("[{}]QUAL", col));
                col += 1;
            }
            FmtOp::Filter => {
                out.push_str(&format!("[{}]FILTER", col));
                col += 1;
            }
            FmtOp::Type => {
                out.push_str(&format!("[{}]TYPE", col));
                col += 1;
            }
            FmtOp::Line => {
                out.push_str(&format!("[{}]LINE", col));
                col += 1;
            }
            FmtOp::InfoRaw => {
                out.push_str(&format!("[{}]INFO", col));
                col += 1;
            }
            FmtOp::InfoTag(k) => {
                out.push_str(&format!("[{}]{}", col, String::from_utf8_lossy(k)));
                col += 1;
            }
            FmtOp::SampleBlock(sops) => {
                for &si in sel {
                    let sname = &samples[si];
                    for sop in sops {
                        match sop {
                            SampleOp::Lit(l) => out.push_str(&String::from_utf8_lossy(l)),
                            SampleOp::SampleName => {
                                out.push_str(&format!("[{}]{}", col, sname));
                                col += 1;
                            }
                            SampleOp::FmtTag(k) => {
                                out.push_str(&format!(
                                    "[{}]{}:{}",
                                    col,
                                    sname,
                                    String::from_utf8_lossy(k)
                                ));
                                col += 1;
                            }
                            SampleOp::Chrom => {
                                out.push_str(&format!("[{}]CHROM", col));
                                col += 1;
                            }
                            SampleOp::Pos => {
                                out.push_str(&format!("[{}]POS", col));
                                col += 1;
                            }
                            SampleOp::Ref => {
                                out.push_str(&format!("[{}]REF", col));
                                col += 1;
                            }
                            SampleOp::Alt => {
                                out.push_str(&format!("[{}]ALT", col));
                                col += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    out.push('\n');
    out
}

pub fn run(args: &[String]) -> io::Result<()> {
    let opts = parse_args(args)?;
    init_rayon_pool(opts.threads);

    let mut reader = VariantReader::open(&opts.input, opts.threads)?;

    let mut out_sink: BufWriter<Box<dyn Write>> = match opts.output.as_deref() {
        None => BufWriter::with_capacity(2 * 1024 * 1024, Box::new(io::stdout())),
        Some(p) if p == Path::new("-") => {
            BufWriter::with_capacity(2 * 1024 * 1024, Box::new(io::stdout()))
        }
        Some(p) => BufWriter::with_capacity(2 * 1024 * 1024, Box::new(File::create(p)?)),
    };

    if opts.list_samples {
        for s in &reader.header.samples {
            writeln!(out_sink, "{}", s)?;
        }
        return out_sink.flush();
    }

    let fmt_str = opts.format.as_deref().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "query: missing required -f/--format argument",
        )
    })?;
    let ops = compile_format(fmt_str, &reader.header, opts.allow_undef)?;

    let sel_indices: Vec<usize> = resolve_sample_selection(
        &reader.header,
        opts.samples_arg.as_deref(),
        opts.samples_file.as_deref(),
        false,
    )?
    .unwrap_or_else(|| (0..reader.header.samples.len()).collect());

    if opts.print_header {
        let hline = format_header_line(&ops, &reader.header.samples, &sel_indices);
        out_sink.write_all(hline.as_bytes())?;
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
        Some(FilterExpr::compile(inc, &reader.header, false)?)
    } else if let Some(ref exc) = opts.exclude_expr {
        Some(FilterExpr::compile(exc, &reader.header, true)?)
    } else {
        None
    };

    let sample_names = reader.header.samples.clone();
    let n_hdr_samples = sample_names.len();
    let has_sample_block = ops.iter().any(|o| matches!(o, FmtOp::SampleBlock(_)));

    let mut slab = Vec::with_capacity(4 * 1024 * 1024);
    while reader.next_unified_vcf_slab(&mut slab, opts.threads)? {
        let chunks = split_slab_lines(&slab, opts.threads);
        let process_chunk = |chunk: &[u8]| -> io::Result<Vec<u8>> {
            let mut buf = Vec::with_capacity(chunk.len());
            let mut sample_slices: Vec<&[u8]> = Vec::with_capacity(n_hdr_samples);
            let mut last_fmt: Vec<u8> = Vec::with_capacity(32);
            let mut cached_fidxs: Vec<Option<usize>> = Vec::with_capacity(8);
            let mut cached_block_idx: usize = usize::MAX;
            let mut col_spans: Vec<(usize, usize)> = Vec::with_capacity(8);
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
                if let Some(ref expr) = expr_opt {
                    if !expr.site_passes(&view, n_hdr_samples) {
                        continue;
                    }
                }

                if has_sample_block {
                    sample_slices.clear();
                    if let Some(sraw) = view.samples_slice {
                        let mut ss = 0usize;
                        while ss <= sraw.len() && !sraw.is_empty() {
                            let se = memchr::memchr(b'\t', &sraw[ss..])
                                .map(|r| ss + r)
                                .unwrap_or(sraw.len());
                            sample_slices.push(&sraw[ss..se]);
                            if se == sraw.len() {
                                break;
                            }
                            ss = se + 1;
                        }
                    }
                }

                let mut block_idx = 0usize;
                for op in &ops {
                    match op {
                        FmtOp::Lit(l) => buf.extend_from_slice(l),
                        FmtOp::Chrom => buf.extend_from_slice(view.chrom),
                        FmtOp::Pos => buf.extend_from_slice(view.pos_bytes),
                        FmtOp::Id => buf.extend_from_slice(view.id),
                        FmtOp::Ref => buf.extend_from_slice(view.ref_allele),
                        FmtOp::Alt => buf.extend_from_slice(view.alt),
                        FmtOp::FirstAlt => {
                            let first = match memchr::memchr(b',', view.alt) {
                                Some(c) => &view.alt[..c],
                                None => view.alt,
                            };
                            buf.extend_from_slice(first);
                        }
                        FmtOp::Qual => buf.extend_from_slice(view.qual),
                        FmtOp::Filter => buf.extend_from_slice(view.filter),
                        FmtOp::Type => {
                            let (mask, _) = classify_site(view.ref_allele, view.alt);
                            if mask == VTYPE_REF {
                                buf.extend_from_slice(b"REF");
                            } else {
                                let mut first = true;
                                for &(bit, name) in &[
                                    (VTYPE_SNP, b"SNP".as_slice()),
                                    (VTYPE_MNP, b"MNP".as_slice()),
                                    (VTYPE_INDEL, b"INDEL".as_slice()),
                                    (VTYPE_BND, b"BND".as_slice()),
                                    (VTYPE_OTHER, b"OTHER".as_slice()),
                                ] {
                                    if (mask & bit) != 0 {
                                        if !first {
                                            buf.push(b',');
                                        }
                                        first = false;
                                        buf.extend_from_slice(name);
                                    }
                                }
                            }
                        }
                        FmtOp::Line => {
                            buf.extend_from_slice(view.raw);
                            buf.push(b'\n');
                        }
                        FmtOp::InfoRaw => buf.extend_from_slice(view.info),
                        FmtOp::InfoTag(k) => match info_field_lookup(view.info, k) {
                            None => buf.push(b'.'),
                            Some(None) => buf.push(b'1'),
                            Some(Some(vb)) => buf.extend_from_slice(vb),
                        },
                        FmtOp::SampleBlock(sops) => {
                            let fmt_b = view.format.unwrap_or(b"");
                            if fmt_b != last_fmt.as_slice() || cached_block_idx != block_idx {
                                last_fmt.clear();
                                last_fmt.extend_from_slice(fmt_b);
                                cached_block_idx = block_idx;
                                cached_fidxs.clear();
                                for sop in sops {
                                    cached_fidxs.push(match sop {
                                        SampleOp::FmtTag(k) => format_field_index(fmt_b, k),
                                        _ => None,
                                    });
                                }
                            }
                            block_idx += 1;
                            let max_needed_fi = cached_fidxs.iter().filter_map(|&x| x).max();
                            let single_tag = cached_fidxs.iter().filter(|x| x.is_some()).count() <= 1;
                            for &si in &sel_indices {
                                let scol = sample_slices.get(si).copied().unwrap_or(b".");
                                if !single_tag {
                                    col_spans.clear();
                                    if let Some(mfi) = max_needed_fi {
                                        let mut cs = 0usize;
                                        for _ in 0..=mfi {
                                            if cs > scol.len() {
                                                break;
                                            }
                                            let ce = memchr::memchr(b':', &scol[cs..])
                                                .map(|r| cs + r)
                                                .unwrap_or(scol.len());
                                            col_spans.push((cs, ce));
                                            if ce == scol.len() {
                                                break;
                                            }
                                            cs = ce + 1;
                                        }
                                    }
                                }
                                for (oi, sop) in sops.iter().enumerate() {
                                    match sop {
                                        SampleOp::Lit(l) => buf.extend_from_slice(l),
                                        SampleOp::SampleName => {
                                            buf.extend_from_slice(sample_names[si].as_bytes())
                                        }
                                        SampleOp::Chrom => buf.extend_from_slice(view.chrom),
                                        SampleOp::Pos => buf.extend_from_slice(view.pos_bytes),
                                        SampleOp::Ref => buf.extend_from_slice(view.ref_allele),
                                        SampleOp::Alt => buf.extend_from_slice(view.alt),
                                        SampleOp::FmtTag(_) => {
                                            if let Some(fi) = cached_fidxs[oi] {
                                                let sub = if !single_tag {
                                                    col_spans
                                                        .get(fi)
                                                        .map(|&(s, e)| &scol[s..e])
                                                        .unwrap_or(b".")
                                                } else {
                                                    colon_subfield(scol, fi).unwrap_or(b".")
                                                };
                                                buf.extend_from_slice(sub);
                                            } else {
                                                buf.push(b'.');
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Ok(buf)
        };

        if opts.threads > 1 && chunks.len() > 1 {
            let parts: io::Result<Vec<Vec<u8>>> =
                chunks.par_iter().map(|c| process_chunk(c)).collect();
            for p in parts? {
                out_sink.write_all(&p)?;
            }
        } else if !chunks.is_empty() {
            let p = process_chunk(chunks[0])?;
            out_sink.write_all(&p)?;
        }
    }

    out_sink.flush()
}
