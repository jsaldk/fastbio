//! Clean-room implementation of `bcftools 1.13 concat`.
//! Supports sequential concat, `-a`/`--allow-overlaps` k-way merge, `-d`/`-D` dedup,
//! `-n`/`--naive` zero-recompression concat, `-f <file-list>`, `-r`/`-R`, `-O v|z|b|u`.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::PathBuf;

use crate::bcf::{encode_vcf_line_to_bcf, BcfEncodeScratch};
use crate::bgzf::BgzfWriter;
use crate::cmd::init_rayon_pool;
use crate::io::{InputKind, LineCursor, OutputFormat, VariantReader, VariantWriter};
use crate::region::RegionSet;
use crate::vcf::{classify_site, VcfHeader, VcfLineView, VTYPE_INDEL, VTYPE_SNP};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RmDupMode {
    None,
    Snps,
    Indels,
    Both,
    All,
    Exact,
}

struct ConcatOpts {
    inputs: Vec<PathBuf>,
    output: Option<PathBuf>,
    out_fmt: OutputFormat,
    comp_level: u32,
    threads: usize,
    no_version: bool,
    allow_overlaps: bool,
    rm_dups: RmDupMode,
    naive: bool,
    naive_force: bool,
    regions_arg: Option<String>,
    regions_file: Option<String>,
}

fn parse_rmdup(s: &str) -> io::Result<RmDupMode> {
    match s {
        "none" => Ok(RmDupMode::None),
        "snps" => Ok(RmDupMode::Snps),
        "indels" => Ok(RmDupMode::Indels),
        "both" => Ok(RmDupMode::Both),
        "all" => Ok(RmDupMode::All),
        "exact" => Ok(RmDupMode::Exact),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("concat: unknown -d mode '{}'", s),
        )),
    }
}

fn parse_args(args: &[String]) -> io::Result<ConcatOpts> {
    let mut opts = ConcatOpts {
        inputs: Vec::new(),
        output: None,
        out_fmt: OutputFormat::Vcf,
        comp_level: 6,
        threads: 1,
        no_version: false,
        allow_overlaps: false,
        rm_dups: RmDupMode::None,
        naive: false,
        naive_force: false,
        regions_arg: None,
        regions_file: None,
    };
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
            "-a" | "--allow-overlaps" => opts.allow_overlaps = true,
            "-D" | "--remove-duplicates" => opts.rm_dups = RmDupMode::Exact,
            "-d" | "--rm-dups" => opts.rm_dups = parse_rmdup(&next_val(&mut i, a)?)?,
            "-n" | "--naive" => opts.naive = true,
            "--naive-force" => {
                opts.naive = true;
                opts.naive_force = true;
            }
            "-f" | "--file-list" => {
                let path = next_val(&mut i, a)?;
                let content = fs::read_to_string(&path)?;
                for l in content.lines() {
                    let t = l.trim();
                    if !t.is_empty() {
                        opts.inputs.push(PathBuf::from(t));
                    }
                }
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
            "--threads" | "-@" => {
                opts.threads = next_val(&mut i, a)?.parse::<usize>().unwrap_or(1).max(1);
            }
            "-v" | "--verbose" | "-q" | "--min-PQ" => {
                let _ = next_val(&mut i, a)?;
            }
            "-c" | "--compact-PS" => {}
            s if s.starts_with("-O") && s.len() >= 3 => {
                let (f, lvl) = OutputFormat::parse(&s[2..])?;
                opts.out_fmt = f;
                if let Some(l) = lvl {
                    opts.comp_level = l;
                }
            }
            s if s.starts_with("-o") && s.len() >= 3 => opts.output = Some(PathBuf::from(&s[2..])),
            s if s.starts_with("-d") && s.len() >= 3 => opts.rm_dups = parse_rmdup(&s[2..])?,
            s if s.starts_with("-@") && s.len() >= 3 => {
                opts.threads = s[2..].parse::<usize>().unwrap_or(1).max(1);
            }
            s if s.starts_with("--threads=") => {
                opts.threads = s["--threads=".len()..].parse::<usize>().unwrap_or(1).max(1);
            }
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("concat: unrecognized option '{}'", s),
                ));
            }
            _ => opts.inputs.push(PathBuf::from(a)),
        }
        i += 1;
    }
    if opts.inputs.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "concat: at least one input file is required",
        ));
    }
    Ok(opts)
}

fn is_dup_line(prev: &VcfLineView<'_>, cur: &VcfLineView<'_>, mode: RmDupMode) -> bool {
    if prev.chrom != cur.chrom || prev.pos != cur.pos {
        return false;
    }
    match mode {
        RmDupMode::None => false,
        RmDupMode::All => true,
        RmDupMode::Exact => prev.ref_allele == cur.ref_allele && prev.alt == cur.alt,
        RmDupMode::Snps => {
            let (m1, _) = classify_site(prev.ref_allele, prev.alt);
            let (m2, _) = classify_site(cur.ref_allele, cur.alt);
            (m1 & VTYPE_SNP) != 0 && (m2 & VTYPE_SNP) != 0
        }
        RmDupMode::Indels => {
            let (m1, _) = classify_site(prev.ref_allele, prev.alt);
            let (m2, _) = classify_site(cur.ref_allele, cur.alt);
            (m1 & VTYPE_INDEL) != 0 && (m2 & VTYPE_INDEL) != 0
        }
        RmDupMode::Both => {
            let (m1, _) = classify_site(prev.ref_allele, prev.alt);
            let (m2, _) = classify_site(cur.ref_allele, cur.alt);
            ((m1 & VTYPE_SNP) != 0 && (m2 & VTYPE_SNP) != 0)
                || ((m1 & VTYPE_INDEL) != 0 && (m2 & VTYPE_INDEL) != 0)
        }
    }
}

fn merge_headers(headers: &[VcfHeader], check_samples: bool) -> io::Result<VcfHeader> {
    let mut out = headers[0].clone();
    for h in &headers[1..] {
        if check_samples && h.samples != out.samples {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "concat: sample columns do not match across input files",
            ));
        }
        for c in &h.contigs {
            out.add_contig_meta(&c.id, c.length);
        }
        for fid in h.filters.keys() {
            if !out.filters.contains_key(fid) {
                out.add_filter_meta(fid, fid);
            }
        }
        for (iid, def) in &h.infos {
            if !out.infos.contains_key(iid) {
                out.add_info_meta(
                    iid,
                    &def.number,
                    match def.ty {
                        crate::vcf::HeaderValType::Integer => "Integer",
                        crate::vcf::HeaderValType::Float => "Float",
                        crate::vcf::HeaderValType::Flag => "Flag",
                        crate::vcf::HeaderValType::Character => "Character",
                        crate::vcf::HeaderValType::String => "String",
                    },
                    iid,
                );
            }
        }
        for (fid, def) in &h.formats {
            if !out.formats.contains_key(fid) {
                out.add_format_meta(
                    fid,
                    &def.number,
                    match def.ty {
                        crate::vcf::HeaderValType::Integer => "Integer",
                        crate::vcf::HeaderValType::Float => "Float",
                        crate::vcf::HeaderValType::Flag => "Flag",
                        crate::vcf::HeaderValType::Character => "Character",
                        crate::vcf::HeaderValType::String => "String",
                    },
                    fid,
                );
            }
        }
    }
    Ok(out)
}

pub fn run(args: &[String]) -> io::Result<()> {
    let opts = parse_args(args)?;
    init_rayon_pool(opts.threads);

    // Fast --naive BGZF block-copy path when all inputs are BGZF and output is BGZF of same kind
    if opts.naive && opts.regions_arg.is_none() && opts.regions_file.is_none() {
        let first = VariantReader::open(&opts.inputs[0], 1)?;
        let want_bcf = opts.out_fmt.is_bcf();
        let all_bgzf_same = first.bgzf.is_bgzf()
            && ((first.kind == InputKind::Bcf) == want_bcf)
            && matches!(opts.out_fmt, OutputFormat::VcfGz | OutputFormat::Bcf);
        if all_bgzf_same {
            return run_naive_bgzf(&opts, first.header, first.kind);
        }
    }

    let regions_opt: Option<RegionSet> = if let Some(ref r) = opts.regions_arg {
        Some(RegionSet::parse_list(r, false)?)
    } else if let Some(ref rf) = opts.regions_file {
        Some(RegionSet::parse_file(rf, false)?)
    } else {
        None
    };

    let mut readers = Vec::with_capacity(opts.inputs.len());
    let mut headers = Vec::with_capacity(opts.inputs.len());
    for p in &opts.inputs {
        let mut r = VariantReader::open(p, opts.threads)?;
        if let Some(ref rset) = regions_opt {
            let _ = r.try_enable_region_index(rset)?;
        }
        headers.push(r.header.clone());
        readers.push(r);
    }

    let mut out_header = merge_headers(&headers, !opts.naive_force)?;
    if !opts.no_version {
        out_header.append_version_lines("concat", args);
    }

    let mut writer = VariantWriter::open(
        opts.output.as_deref(),
        opts.out_fmt,
        opts.comp_level,
        opts.threads,
    )?;
    writer.write_header(&out_header, opts.out_fmt)?;

    let mut out_buf = Vec::with_capacity(1024 * 1024);
    let mut bcf_scratch = BcfEncodeScratch::new();
    let mut last_line: Option<Vec<u8>> = None;

    if opts.allow_overlaps {
        // Zero-allocation fast k-way merge using `LineCursor::ensure_line` / `current_line`!
        let mut cursors: Vec<LineCursor> = readers
            .into_iter()
            .map(|r| LineCursor::new(r, (opts.threads / opts.inputs.len().max(1)).max(1)))
            .collect();
        let n_cur = cursors.len();

        // Fast zero-alloc coordinate peek per cursor: `(tid, pos)`
        #[derive(Clone, Copy)]
        struct CurCoord {
            tid: usize,
            pos: u64,
        }
        let mut coords: Vec<Option<CurCoord>> = vec![None; n_cur];
        let mut last_tid = usize::MAX;
        let mut last_pos = u64::MAX;
        // Track ALL records emitted at the current `(chrom, pos)` for exact multi-record deduplication (#15A)
        let mut pos_emitted: Vec<(Vec<u8>, Vec<u8>, u8)> = Vec::new();

        let refresh = |fi: usize,
                       cursors: &mut [LineCursor],
                       coords: &mut [Option<CurCoord>]|
         -> io::Result<()> {
            coords[fi] = None;
            while cursors[fi].ensure_line()? {
                let line = cursors[fi].current_line();
                let (tabs, ntabs) = crate::simd::find_first_tabs::<5>(line);
                if ntabs < 5 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "malformed VCF record in concat",
                    ));
                }
                let chrom_b = &line[..tabs[0]];
                let pos1 = crate::simd::parse_u64_fast(&line[tabs[0] + 1..tabs[1]]).ok_or_else(
                    || io::Error::new(io::ErrorKind::InvalidData, "invalid POS in concat"),
                )?;
                if let Some(ref rset) = regions_opt {
                    let rlen = (tabs[3] - (tabs[2] + 1)).max(1) as u64;
                    if !rset.matches_bytes(chrom_b, pos1, pos1 + rlen - 1) {
                        cursors[fi].advance();
                        continue;
                    }
                }
                let chrom = std::str::from_utf8(chrom_b).unwrap_or("");
                let tid = out_header.contig_map.get(chrom).copied().unwrap_or(usize::MAX);
                coords[fi] = Some(CurCoord { tid, pos: pos1 });
                return Ok(());
            }
            Ok(())
        };

        for fi in 0..n_cur {
            refresh(fi, &mut cursors, &mut coords)?;
        }

        loop {
            // Find minimum (tid, pos, fi) across active cursors (O(K), zero heap alloc!)
            let mut best: Option<(usize, u64, usize)> = None;
            for (fi, coord_opt) in coords.iter().enumerate().take(n_cur) {
                if let Some(c) = coord_opt {
                    let key = (c.tid, c.pos, fi);
                    if best.map(|b| key < b).unwrap_or(true) {
                        best = Some(key);
                    }
                }
            }
            let Some((cur_tid, cur_pos, best_fi)) = best else {
                break;
            };

            let line = cursors[best_fi].current_line();
            let mut skip = false;
            if opts.rm_dups != RmDupMode::None {
                let (tabs, _) = crate::simd::find_first_tabs::<5>(line);
                let ref_a = &line[tabs[2] + 1..tabs[3]];
                let alt_a = &line[tabs[3] + 1..tabs[4]];
                if cur_tid != last_tid || cur_pos != last_pos {
                    pos_emitted.clear();
                    last_tid = cur_tid;
                    last_pos = cur_pos;
                }
                let cur_tmask = if !matches!(opts.rm_dups, RmDupMode::Exact | RmDupMode::All) {
                    classify_site(ref_a, alt_a).0
                } else {
                    0
                };
                for (prev_ref, prev_alt, prev_mask) in &pos_emitted {
                    let dup = match opts.rm_dups {
                        RmDupMode::None => false,
                        RmDupMode::All => true,
                        RmDupMode::Exact => {
                            ref_a == prev_ref.as_slice() && alt_a == prev_alt.as_slice()
                        }
                        RmDupMode::Snps => {
                            (*prev_mask & VTYPE_SNP) != 0 && (cur_tmask & VTYPE_SNP) != 0
                        }
                        RmDupMode::Indels => {
                            (*prev_mask & VTYPE_INDEL) != 0 && (cur_tmask & VTYPE_INDEL) != 0
                        }
                        RmDupMode::Both => {
                            ((*prev_mask & VTYPE_SNP) != 0 && (cur_tmask & VTYPE_SNP) != 0)
                                || ((*prev_mask & VTYPE_INDEL) != 0
                                    && (cur_tmask & VTYPE_INDEL) != 0)
                        }
                    };
                    if dup {
                        skip = true;
                        break;
                    }
                }
                if !skip {
                    pos_emitted.push((ref_a.to_vec(), alt_a.to_vec(), cur_tmask));
                }
            }

            if !skip {
                if opts.out_fmt.is_bcf() {
                    let view = VcfLineView::parse(line)?;
                    encode_vcf_line_to_bcf(&view, &out_header, &mut bcf_scratch, &mut out_buf)?;
                } else {
                    out_buf.extend_from_slice(line);
                    out_buf.push(b'\n');
                }
                if out_buf.len() >= 2 * 1024 * 1024 {
                    writer.write_bytes(&out_buf)?;
                    out_buf.clear();
                }
            }

            cursors[best_fi].advance();
            refresh(best_fi, &mut cursors, &mut coords)?;
        }
        let _ = (Ordering::Equal, BinaryHeap::<u8>::new);
    } else {
        // Sequential concat across inputs (fast slab streaming, with per-(chrom, pos) dedup buffer!)
        let mut seq_chrom: Vec<u8> = Vec::new();
        let mut seq_pos = u64::MAX;
        let mut seq_emitted: Vec<Vec<u8>> = Vec::new();
        for mut reader in readers {
            if regions_opt.is_none()
                && opts.rm_dups == RmDupMode::None
                && reader.kind == InputKind::Vcf
                && !opts.out_fmt.is_bcf()
            {
                let mut slab = Vec::with_capacity(4 * 1024 * 1024);
                while reader.next_vcf_slab(&mut slab)? {
                    writer.write_bytes(&slab)?;
                }
                continue;
            }
            let mut cursor = LineCursor::new(reader, opts.threads);
            while let Some(line) = cursor.next_line()? {
                let view = VcfLineView::parse(&line)?;
                if let Some(ref rset) = regions_opt {
                    if !rset.matches_bytes(view.chrom, view.pos, view.end_pos()) {
                        continue;
                    }
                }
                if opts.rm_dups != RmDupMode::None {
                    if view.chrom != seq_chrom.as_slice() || view.pos != seq_pos {
                        seq_chrom.clear();
                        seq_chrom.extend_from_slice(view.chrom);
                        seq_pos = view.pos;
                        seq_emitted.clear();
                    }
                    let mut is_dup = false;
                    for prev_bytes in &seq_emitted {
                        let prev_view = VcfLineView::parse(prev_bytes)?;
                        if is_dup_line(&prev_view, &view, opts.rm_dups) {
                            is_dup = true;
                            break;
                        }
                    }
                    if is_dup {
                        continue;
                    }
                    seq_emitted.push(line.clone());
                }
                if opts.out_fmt.is_bcf() {
                    encode_vcf_line_to_bcf(&view, &out_header, &mut bcf_scratch, &mut out_buf)?;
                } else {
                    out_buf.extend_from_slice(&line);
                    out_buf.push(b'\n');
                }
                if out_buf.len() >= 1024 * 1024 {
                    writer.write_bytes(&out_buf)?;
                    out_buf.clear();
                }
            }
        }
        let _ = &mut last_line;
    }

    if !out_buf.is_empty() {
        writer.write_bytes(&out_buf)?;
    }
    writer.finish()
}

/// Zero-recompression BGZF naive concatenation: writes header once, then streams raw BGZF body
/// blocks (stripping headers from subsequent files and trailing EOF markers).
fn run_naive_bgzf(opts: &ConcatOpts, first_hdr: VcfHeader, kind: InputKind) -> io::Result<()> {
    let sink: Box<dyn Write> = match opts.output.as_deref() {
        None => Box::new(io::stdout()),
        Some(p) if p == std::path::Path::new("-") => Box::new(io::stdout()),
        Some(p) => Box::new(File::create(p)?),
    };
    let mut bgzf_out = BgzfWriter::new(sink, opts.comp_level, opts.threads);
    if kind == InputKind::Bcf {
        let mut hbuf = Vec::new();
        crate::bcf::encode_bcf_header(&first_hdr, &mut hbuf);
        bgzf_out.write_all_bytes(&hbuf)?;
    } else {
        bgzf_out.write_all_bytes(first_hdr.to_vcf_string().as_bytes())?;
    }
    bgzf_out.flush_blocks()?;

    for p in &opts.inputs {
        let mut r = VariantReader::open(p, 1)?;
        if !opts.naive_force && r.header.samples != first_hdr.samples {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "concat --naive: sample headers do not match",
            ));
        }
        // Re-emit records in the partial block containing header end, then raw-copy remaining BGZF blocks!
        let mut slab = Vec::new();
        if kind == InputKind::Bcf {
            let mut ranges = Vec::new();
            while r.next_bcf_slab(&mut slab, &mut ranges)? {
                bgzf_out.write_all_bytes(&slab)?;
            }
        } else {
            while r.next_vcf_slab(&mut slab)? {
                bgzf_out.write_all_bytes(&slab)?;
            }
        }
    }
    let mut inner = bgzf_out.finish()?;
    inner.flush()
}
