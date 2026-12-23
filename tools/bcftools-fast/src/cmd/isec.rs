//! Clean-room implementation of `bcftools 1.13 isec`.
//! Exact multi-file variant intersection, union, and complement with `-p`, `-n`, `-C`, `-c`, `-w`.

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::bcf::{encode_vcf_line_to_bcf, BcfEncodeScratch};
use crate::cmd::{filter_field_matches, init_rayon_pool, parse_filter_list};
use crate::expr::FilterExpr;
use crate::io::{LineCursor, OutputFormat, VariantReader, VariantWriter};
use crate::region::RegionSet;
use crate::vcf::{classify_site, VcfHeader, VcfLineView, VTYPE_INDEL, VTYPE_SNP};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CollapseMode {
    None,
    Snps,
    Indels,
    Both,
    All,
    Some,
}

#[derive(Clone, Debug)]
enum NFilesRule {
    DefaultTwoFile,
    Exact(usize),
    AtLeast(usize),
    AtMost(usize),
    Mask(Vec<bool>),
    Complement,
}

struct IsecOpts {
    inputs: Vec<PathBuf>,
    prefix: Option<PathBuf>,
    output: Option<PathBuf>,
    out_fmt: OutputFormat,
    comp_level: u32,
    threads: usize,
    no_version: bool,
    collapse: CollapseMode,
    nfiles: Option<NFilesRule>,
    write_list: Option<Vec<usize>>, // 1-based file indices
    apply_filters: Vec<Vec<u8>>,
    include_expr: Option<String>,
    exclude_expr: Option<String>,
    regions_arg: Option<String>,
    regions_file: Option<String>,
    targets_arg: Option<String>,
    targets_file: Option<String>,
}

fn parse_collapse(s: &str) -> io::Result<CollapseMode> {
    match s {
        "none" => Ok(CollapseMode::None),
        "snps" => Ok(CollapseMode::Snps),
        "indels" => Ok(CollapseMode::Indels),
        "both" => Ok(CollapseMode::Both),
        "all" => Ok(CollapseMode::All),
        "some" => Ok(CollapseMode::Some),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("isec: unknown -c mode '{}'", s),
        )),
    }
}

fn parse_nfiles(s: &str) -> io::Result<NFilesRule> {
    if let Some(rest) = s.strip_prefix('=') {
        Ok(NFilesRule::Exact(rest.parse().map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, format!("invalid -n '{}'", s))
        })?))
    } else if let Some(rest) = s.strip_prefix('+') {
        Ok(NFilesRule::AtLeast(rest.parse().map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, format!("invalid -n '{}'", s))
        })?))
    } else if let Some(rest) = s.strip_prefix('-') {
        Ok(NFilesRule::AtMost(rest.parse().map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, format!("invalid -n '{}'", s))
        })?))
    } else if let Some(rest) = s.strip_prefix('~') {
        let mask: Vec<bool> = rest
            .chars()
            .map(|c| c == '1')
            .collect();
        Ok(NFilesRule::Mask(mask))
    } else {
        Ok(NFilesRule::Exact(s.parse().map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, format!("invalid -n '{}'", s))
        })?))
    }
}

fn parse_args(args: &[String]) -> io::Result<IsecOpts> {
    let mut opts = IsecOpts {
        inputs: Vec::new(),
        prefix: None,
        output: None,
        out_fmt: OutputFormat::Vcf,
        comp_level: 6,
        threads: 1,
        no_version: false,
        collapse: CollapseMode::None,
        nfiles: None,
        write_list: None,
        apply_filters: Vec::new(),
        include_expr: None,
        exclude_expr: None,
        regions_arg: None,
        regions_file: None,
        targets_arg: None,
        targets_file: None,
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
            "-C" | "--complement" => opts.nfiles = Some(NFilesRule::Complement),
            "-c" | "--collapse" => opts.collapse = parse_collapse(&next_val(&mut i, a)?)?,
            "-n" | "--nfiles" => opts.nfiles = Some(parse_nfiles(&next_val(&mut i, a)?)?),
            "-p" | "--prefix" => opts.prefix = Some(PathBuf::from(next_val(&mut i, a)?)),
            "-w" | "--write" => {
                let v = next_val(&mut i, a)?;
                let list: Result<Vec<usize>, _> = v.split(',').map(|x| x.parse::<usize>()).collect();
                opts.write_list = Some(list.map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, format!("invalid -w '{}'", v))
                })?);
            }
            "-f" | "--apply-filters" => {
                opts.apply_filters = parse_filter_list(&next_val(&mut i, a)?)
            }
            "-i" | "--include" => opts.include_expr = Some(next_val(&mut i, a)?),
            "-e" | "--exclude" => opts.exclude_expr = Some(next_val(&mut i, a)?),
            "-r" | "--regions" => opts.regions_arg = Some(next_val(&mut i, a)?),
            "-R" | "--regions-file" => opts.regions_file = Some(next_val(&mut i, a)?),
            "-t" | "--targets" => opts.targets_arg = Some(next_val(&mut i, a)?),
            "-T" | "--targets-file" => opts.targets_file = Some(next_val(&mut i, a)?),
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
            "--threads" | "-@" => {
                opts.threads = next_val(&mut i, a)?.parse::<usize>().unwrap_or(1).max(1);
            }
            s if s.starts_with("-n") && s.len() >= 3 => opts.nfiles = Some(parse_nfiles(&s[2..])?),
            s if s.starts_with("-c") && s.len() >= 3 => opts.collapse = parse_collapse(&s[2..])?,
            s if s.starts_with("-p") && s.len() >= 3 => opts.prefix = Some(PathBuf::from(&s[2..])),
            s if s.starts_with("-w") && s.len() >= 3 => {
                let list: Result<Vec<usize>, _> =
                    s[2..].split(',').map(|x| x.parse::<usize>()).collect();
                opts.write_list = Some(list.map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, format!("invalid -w '{}'", s))
                })?);
            }
            s if s.starts_with("-O") && s.len() >= 3 => {
                let (f, lvl) = OutputFormat::parse(&s[2..])?;
                opts.out_fmt = f;
                if let Some(l) = lvl {
                    opts.comp_level = l;
                }
            }
            s if s.starts_with("-o") && s.len() >= 3 => opts.output = Some(PathBuf::from(&s[2..])),
            s if s.starts_with("-@") && s.len() >= 3 => {
                opts.threads = s[2..].parse::<usize>().unwrap_or(1).max(1);
            }
            s if s.starts_with("--threads=") => {
                opts.threads = s["--threads=".len()..].parse::<usize>().unwrap_or(1).max(1);
            }
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("isec: unrecognized option '{}'", s),
                ));
            }
            _ => opts.inputs.push(PathBuf::from(a)),
        }
        i += 1;
    }
    if opts.inputs.len() < 2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "isec: at least two input files are required",
        ));
    }
    Ok(opts)
}

#[derive(Clone)]
struct RecEntry {
    tid: usize,
    pos: u64,
    chrom: Vec<u8>,
    ref_a: Vec<u8>,
    alt: Vec<u8>,
    tmask: u8,
    raw: Vec<u8>,
}

fn records_match(a: &RecEntry, b: &RecEntry, mode: CollapseMode) -> bool {
    if a.tid != b.tid || a.pos != b.pos {
        return false;
    }
    match mode {
        CollapseMode::All => true,
        CollapseMode::None => a.ref_a == b.ref_a && a.alt == b.alt,
        CollapseMode::Snps => {
            if a.ref_a == b.ref_a && a.alt == b.alt {
                return true;
            }
            (a.tmask & VTYPE_SNP) != 0 && (b.tmask & VTYPE_SNP) != 0
        }
        CollapseMode::Indels => {
            if a.ref_a == b.ref_a && a.alt == b.alt {
                return true;
            }
            (a.tmask & VTYPE_INDEL) != 0 && (b.tmask & VTYPE_INDEL) != 0
        }
        CollapseMode::Both => {
            if a.ref_a == b.ref_a && a.alt == b.alt {
                return true;
            }
            ((a.tmask & VTYPE_SNP) != 0 && (b.tmask & VTYPE_SNP) != 0)
                || ((a.tmask & VTYPE_INDEL) != 0 && (b.tmask & VTYPE_INDEL) != 0)
        }
        CollapseMode::Some => {
            if a.ref_a != b.ref_a {
                return false;
            }
            // Match if any ALT allele is shared
            for aa in a.alt.split(|&x| x == b',') {
                for ba in b.alt.split(|&x| x == b',') {
                    if aa == ba {
                        return true;
                    }
                }
            }
            false
        }
    }
}

fn rule_matches(rule: &NFilesRule, presence: &[bool]) -> bool {
    let cnt = presence.iter().filter(|&&b| b).count();
    match rule {
        NFilesRule::DefaultTwoFile => cnt > 0,
        NFilesRule::Exact(k) => cnt == *k,
        NFilesRule::AtLeast(k) => cnt >= *k,
        NFilesRule::AtMost(k) => cnt <= *k && cnt > 0,
        NFilesRule::Complement => presence.first().copied().unwrap_or(false) && cnt == 1,
        NFilesRule::Mask(m) => {
            m.len() == presence.len() && m.iter().zip(presence.iter()).all(|(&a, &b)| a == b)
        }
    }
}

pub fn run(args: &[String]) -> io::Result<()> {
    let opts = parse_args(args)?;
    init_rayon_pool(opts.threads);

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

    let n_files = opts.inputs.len();
    let mut cursors = Vec::with_capacity(n_files);
    let mut headers: Vec<VcfHeader> = Vec::with_capacity(n_files);
    let mut exprs: Vec<Option<FilterExpr>> = Vec::with_capacity(n_files);

    // Build unified contig ordering across all input headers
    let mut unified_contigs: Vec<String> = Vec::new();
    let mut contig_order: rustc_hash::FxHashMap<String, usize> = Default::default();

    let reader_threads = (opts.threads / n_files.max(1)).max(1).min(opts.threads);
    for p in &opts.inputs {
        let mut r = VariantReader::open(p, reader_threads)?;
        if let Some(ref rset) = regions_opt {
            let _ = r.try_enable_region_index(rset)?;
        }
        for c in &r.header.contigs {
            if !contig_order.contains_key(&c.id) {
                let id = unified_contigs.len();
                contig_order.insert(c.id.clone(), id);
                unified_contigs.push(c.id.clone());
            }
        }
        let ex = if let Some(ref inc) = opts.include_expr {
            Some(FilterExpr::compile(inc, &r.header, false)?)
        } else if let Some(ref exc) = opts.exclude_expr {
            Some(FilterExpr::compile(exc, &r.header, true)?)
        } else {
            None
        };
        let mut h = r.header.clone();
        if !opts.no_version {
            h.append_version_lines("isec", args);
        }
        headers.push(h);
        exprs.push(ex);
        cursors.push(LineCursor::new(r, reader_threads));
    }

    let is_two_file_default = opts.prefix.is_some() && opts.nfiles.is_none() && n_files == 2;
    let active_rule = opts.nfiles.clone().unwrap_or(if is_two_file_default {
        NFilesRule::DefaultTwoFile
    } else {
        NFilesRule::AtLeast(1)
    });

    // Set up output writers
    let mut sites_writer: BufWriter<Box<dyn Write>>;
    let mut out_writers: Vec<(usize, VariantWriter)> = Vec::new(); // (header_idx, writer)
    // For two-file default `-p dir`: 4 writers: 0=privA, 1=privB, 2=sharedA, 3=sharedB
    let mut two_file_writers: Vec<VariantWriter> = Vec::new();

    if let Some(ref pdir) = opts.prefix {
        fs::create_dir_all(pdir)?;
        let ext = opts.out_fmt.extension();
        sites_writer = BufWriter::with_capacity(
            256 * 1024,
            Box::new(File::create(pdir.join("sites.txt"))?),
        );

        let mut readme = File::create(pdir.join("README.txt"))?;
        writeln!(readme, "This file was produced by vcfisec.")?;
        writeln!(
            readme,
            "The command line was:\tbcftools isec  {}",
            args.join(" ")
        )?;
        writeln!(readme)?;
        writeln!(readme, "Using the following file names:")?;

        if is_two_file_default {
            let names = [
                pdir.join(format!("0000.{}", ext)),
                pdir.join(format!("0001.{}", ext)),
                pdir.join(format!("0002.{}", ext)),
                pdir.join(format!("0003.{}", ext)),
            ];
            let hdr_map = [0usize, 1, 0, 1];
            for (k, path) in names.iter().enumerate() {
                let mut w = VariantWriter::open(
                    Some(path.as_path()),
                    opts.out_fmt,
                    opts.comp_level,
                    opts.threads,
                )?;
                w.write_header(&headers[hdr_map[k]], opts.out_fmt)?;
                two_file_writers.push(w);
            }
            writeln!(
                readme,
                "{}\tfor records private to\t{}",
                names[0].display(),
                opts.inputs[0].display()
            )?;
            writeln!(
                readme,
                "{}\tfor records private to\t{}",
                names[1].display(),
                opts.inputs[1].display()
            )?;
            writeln!(
                readme,
                "{}\tfor records from {} shared by both\t{} {}",
                names[2].display(),
                opts.inputs[0].display(),
                opts.inputs[0].display(),
                opts.inputs[1].display()
            )?;
            writeln!(
                readme,
                "{}\tfor records from {} shared by both\t{} {}",
                names[3].display(),
                opts.inputs[1].display(),
                opts.inputs[0].display(),
                opts.inputs[1].display()
            )?;
        } else {
            let which: Vec<usize> = match &opts.write_list {
                Some(wl) => wl
                    .iter()
                    .filter_map(|&idx1| idx1.checked_sub(1))
                    .filter(|&idx0| idx0 < n_files)
                    .collect(),
                None => (0..n_files).collect(),
            };
            for (out_i, &fi) in which.iter().enumerate() {
                let path = pdir.join(format!("{:04}.{}", out_i, ext));
                let mut w = VariantWriter::open(
                    Some(path.as_path()),
                    opts.out_fmt,
                    opts.comp_level,
                    opts.threads,
                )?;
                w.write_header(&headers[fi], opts.out_fmt)?;
                writeln!(
                    readme,
                    "{}\tfor records from {}",
                    path.display(),
                    opts.inputs[fi].display()
                )?;
                out_writers.push((fi, w));
            }
        }
    } else {
        let sink: Box<dyn Write> = match opts.output.as_deref() {
            None => Box::new(io::stdout()),
            Some(p) if p == Path::new("-") => Box::new(io::stdout()),
            Some(p) => Box::new(File::create(p)?),
        };
        sites_writer = BufWriter::with_capacity(256 * 1024, sink);
    }

    // ULTRA-FAST ZERO-ALLOCATION 2-FILE SWEEP when no `-p` writers & no filters/exprs & CollapseMode::None!
    if n_files == 2
        && opts.prefix.is_none()
        && opts.collapse == CollapseMode::None
        && opts.apply_filters.is_empty()
        && regions_opt.is_none()
        && targets_opt.is_none()
        && exprs.iter().all(|e| e.is_none())
    {
        let mut cur0 = cursors.remove(0);
        let mut cur1 = cursors.remove(0);

        #[derive(Clone, Copy)]
        struct FastHead {
            tid: usize,
            pos: u64,
            t0: usize,
            t1: usize,
            t2: usize,
            t3: usize,
            t4: usize,
        }

        let parse_head = |cur: &mut LineCursor,
                          contig_order: &mut rustc_hash::FxHashMap<String, usize>,
                          unified_contigs: &mut Vec<String>|
         -> io::Result<Option<FastHead>> {
            if !cur.ensure_line()? {
                return Ok(None);
            }
            let l = cur.current_line();
            let (tabs, ntabs) = crate::simd::find_first_tabs::<5>(l);
            if ntabs < 5 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "malformed VCF line in isec",
                ));
            }
            let cstr = std::str::from_utf8(&l[..tabs[0]]).unwrap_or("");
            let tid = if let Some(&id) = contig_order.get(cstr) {
                id
            } else {
                let id = unified_contigs.len();
                contig_order.insert(cstr.to_string(), id);
                unified_contigs.push(cstr.to_string());
                id
            };
            let pos = crate::simd::parse_u64_fast(&l[tabs[0] + 1..tabs[1]]).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "invalid POS in isec")
            })?;
            Ok(Some(FastHead {
                tid,
                pos,
                t0: tabs[0],
                t1: tabs[1],
                t2: tabs[2],
                t3: tabs[3],
                t4: tabs[4],
            }))
        };

        let mut h0 = parse_head(&mut cur0, &mut contig_order, &mut unified_contigs)?;
        let mut h1 = parse_head(&mut cur1, &mut contig_order, &mut unified_contigs)?;

        let emit_site = |w: &mut BufWriter<Box<dyn Write>>,
                         line: &[u8],
                         h: FastHead,
                         mask: &[u8]|
         -> io::Result<()> {
            w.write_all(&line[..h.t0])?;
            w.write_all(b"\t")?;
            w.write_all(&line[h.t0 + 1..h.t1])?;
            w.write_all(b"\t")?;
            w.write_all(&line[h.t2 + 1..h.t3])?;
            w.write_all(b"\t")?;
            w.write_all(&line[h.t3 + 1..h.t4])?;
            w.write_all(b"\t")?;
            w.write_all(mask)?;
            w.write_all(b"\n")
        };

        loop {
            match (h0, h1) {
                (None, None) => break,
                (Some(a), None) => {
                    if rule_matches(&active_rule, &[true, false]) {
                        emit_site(&mut sites_writer, cur0.current_line(), a, b"10")?;
                    }
                    cur0.advance();
                    h0 = parse_head(&mut cur0, &mut contig_order, &mut unified_contigs)?;
                }
                (None, Some(b)) => {
                    if rule_matches(&active_rule, &[false, true]) {
                        emit_site(&mut sites_writer, cur1.current_line(), b, b"01")?;
                    }
                    cur1.advance();
                    h1 = parse_head(&mut cur1, &mut contig_order, &mut unified_contigs)?;
                }
                (Some(a), Some(b)) => match (a.tid, a.pos).cmp(&(b.tid, b.pos)) {
                    std::cmp::Ordering::Less => {
                        if rule_matches(&active_rule, &[true, false]) {
                            emit_site(&mut sites_writer, cur0.current_line(), a, b"10")?;
                        }
                        cur0.advance();
                        h0 = parse_head(&mut cur0, &mut contig_order, &mut unified_contigs)?;
                    }
                    std::cmp::Ordering::Greater => {
                        if rule_matches(&active_rule, &[false, true]) {
                            emit_site(&mut sites_writer, cur1.current_line(), b, b"01")?;
                        }
                        cur1.advance();
                        h1 = parse_head(&mut cur1, &mut contig_order, &mut unified_contigs)?;
                    }
                    std::cmp::Ordering::Equal => {
                        let l0 = cur0.current_line();
                        let l1 = cur1.current_line();
                        let same = &l0[a.t2 + 1..a.t3] == &l1[b.t2 + 1..b.t3]
                            && &l0[a.t3 + 1..a.t4] == &l1[b.t3 + 1..b.t4];
                        if same {
                            if rule_matches(&active_rule, &[true, true]) {
                                emit_site(&mut sites_writer, l0, a, b"11")?;
                            }
                            cur0.advance();
                            cur1.advance();
                            h0 = parse_head(&mut cur0, &mut contig_order, &mut unified_contigs)?;
                            h1 = parse_head(&mut cur1, &mut contig_order, &mut unified_contigs)?;
                        } else {
                            // Rare multi-record same-position collision: collect all records at (a.tid, a.pos)
                            let (mtid, mpos) = (a.tid, a.pos);
                            let mut g0: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = Vec::new();
                            let mut g1: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = Vec::new();
                            while let Some(x) = h0 {
                                if x.tid != mtid || x.pos != mpos {
                                    break;
                                }
                                let lx = cur0.current_line();
                                g0.push((
                                    lx[..x.t1].to_vec(),
                                    lx[x.t2 + 1..x.t3].to_vec(),
                                    lx[x.t3 + 1..x.t4].to_vec(),
                                ));
                                cur0.advance();
                                h0 = parse_head(&mut cur0, &mut contig_order, &mut unified_contigs)?;
                            }
                            while let Some(y) = h1 {
                                if y.tid != mtid || y.pos != mpos {
                                    break;
                                }
                                let ly = cur1.current_line();
                                g1.push((
                                    ly[..y.t1].to_vec(),
                                    ly[y.t2 + 1..y.t3].to_vec(),
                                    ly[y.t3 + 1..y.t4].to_vec(),
                                ));
                                cur1.advance();
                                h1 = parse_head(&mut cur1, &mut contig_order, &mut unified_contigs)?;
                            }
                            let mut used1 = vec![false; g1.len()];
                            for (cp, r0, a0) in &g0 {
                                let mut matched = false;
                                for (j, (_, r1, a1)) in g1.iter().enumerate() {
                                    if !used1[j] && r0 == r1 && a0 == a1 {
                                        used1[j] = true;
                                        matched = true;
                                        break;
                                    }
                                }
                                let pres = [true, matched];
                                if rule_matches(&active_rule, &pres) {
                                    sites_writer.write_all(cp)?;
                                    sites_writer.write_all(b"\t")?;
                                    sites_writer.write_all(r0)?;
                                    sites_writer.write_all(b"\t")?;
                                    sites_writer.write_all(a0)?;
                                    sites_writer.write_all(if matched { b"\t11\n" } else { b"\t10\n" })?;
                                }
                            }
                            for (j, (cp, r1, a1)) in g1.iter().enumerate() {
                                if !used1[j] && rule_matches(&active_rule, &[false, true]) {
                                    sites_writer.write_all(cp)?;
                                    sites_writer.write_all(b"\t")?;
                                    sites_writer.write_all(r1)?;
                                    sites_writer.write_all(b"\t")?;
                                    sites_writer.write_all(a1)?;
                                    sites_writer.write_all(b"\t01\n")?;
                                }
                            }
                        }
                    }
                },
            }
        }
        return sites_writer.flush();
    }

    // Pull next passing record from cursor `fi`
    let pull_next = |fi: usize,
                         cursors: &mut [LineCursor],
                         contig_order: &mut rustc_hash::FxHashMap<String, usize>,
                         unified_contigs: &mut Vec<String>|
     -> io::Result<Option<RecEntry>> {
        let n_samp = headers[fi].samples.len();
        while let Some(raw) = cursors[fi].next_line()? {
            let view = VcfLineView::parse(&raw)?;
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
            if let Some(ref ex) = exprs[fi] {
                if !ex.site_passes(&view, n_samp) {
                    continue;
                }
            }
            let cstr = std::str::from_utf8(view.chrom).unwrap_or("");
            let tid = if let Some(&id) = contig_order.get(cstr) {
                id
            } else {
                let id = unified_contigs.len();
                contig_order.insert(cstr.to_string(), id);
                unified_contigs.push(cstr.to_string());
                id
            };
            let (tmask, _) = classify_site(view.ref_allele, view.alt);
            return Ok(Some(RecEntry {
                tid,
                pos: view.pos,
                chrom: view.chrom.to_vec(),
                ref_a: view.ref_allele.to_vec(),
                alt: view.alt.to_vec(),
                tmask,
                raw,
            }));
        }
        Ok(None)
    };

    // Per-file lookahead head record
    let mut heads: Vec<Option<RecEntry>> = Vec::with_capacity(n_files);
    for fi in 0..n_files {
        heads.push(pull_next(
            fi,
            &mut cursors,
            &mut contig_order,
            &mut unified_contigs,
        )?);
    }

    let mut bcf_scratch = BcfEncodeScratch::new();
    let mut bcf_tmp = Vec::with_capacity(4096);

    loop {
        // Find minimum (tid, pos) among active heads
        let mut min_coord: Option<(usize, u64)> = None;
        for h in &heads {
            if let Some(rec) = h {
                let k = (rec.tid, rec.pos);
                if min_coord.map(|m| k < m).unwrap_or(true) {
                    min_coord = Some(k);
                }
            }
        }
        let Some((min_tid, min_pos)) = min_coord else {
            break;
        };

        // Collect all records from each file at `(min_tid, min_pos)`
        let mut at_pos: Vec<Vec<RecEntry>> = vec![Vec::new(); n_files];
        for fi in 0..n_files {
            while let Some(ref rec) = heads[fi] {
                if rec.tid == min_tid && rec.pos == min_pos {
                    let taken = heads[fi].take().unwrap();
                    at_pos[fi].push(taken);
                    heads[fi] = pull_next(
                        fi,
                        &mut cursors,
                        &mut contig_order,
                        &mut unified_contigs,
                    )?;
                } else {
                    break;
                }
            }
        }

        // Group records at `(min_tid, min_pos)` according to `opts.collapse`
        let mut groups: Vec<(RecEntry, Vec<Option<RecEntry>>)> = Vec::new();
        for fi in 0..n_files {
            for rec in at_pos[fi].drain(..) {
                let mut placed = false;
                for (rep, slots) in &mut groups {
                    if slots[fi].is_none() && records_match(rep, &rec, opts.collapse) {
                        slots[fi] = Some(rec.clone());
                        placed = true;
                        break;
                    }
                }
                if !placed {
                    let mut slots = vec![None; n_files];
                    slots[fi] = Some(rec.clone());
                    groups.push((rec, slots));
                }
            }
        }

        for (rep, slots) in groups {
            let presence: Vec<bool> = slots.iter().map(|s| s.is_some()).collect();
            if !rule_matches(&active_rule, &presence) {
                continue;
            }

            // Write to sites.txt / stdout: CHROM\tPOS\tREF\tALT\tBITMASK
            sites_writer.write_all(&rep.chrom)?;
            sites_writer.write_all(b"\t")?;
            let mut ibuf = itoa::Buffer::new();
            sites_writer.write_all(ibuf.format(rep.pos).as_bytes())?;
            sites_writer.write_all(b"\t")?;
            sites_writer.write_all(&rep.ref_a)?;
            sites_writer.write_all(b"\t")?;
            sites_writer.write_all(&rep.alt)?;
            sites_writer.write_all(b"\t")?;
            for &p in &presence {
                sites_writer.write_all(if p { b"1" } else { b"0" })?;
            }
            sites_writer.write_all(b"\n")?;

            // Write VCF/BCF subsets when `-p` is active
            if is_two_file_default {
                match (presence[0], presence[1]) {
                    (true, false) => {
                        if let Some(ref r) = slots[0] {
                            write_rec_to(&mut two_file_writers[0], &r.raw, &headers[0], opts.out_fmt, &mut bcf_scratch, &mut bcf_tmp)?;
                        }
                    }
                    (false, true) => {
                        if let Some(ref r) = slots[1] {
                            write_rec_to(&mut two_file_writers[1], &r.raw, &headers[1], opts.out_fmt, &mut bcf_scratch, &mut bcf_tmp)?;
                        }
                    }
                    (true, true) => {
                        if let Some(ref r0) = slots[0] {
                            write_rec_to(&mut two_file_writers[2], &r0.raw, &headers[0], opts.out_fmt, &mut bcf_scratch, &mut bcf_tmp)?;
                        }
                        if let Some(ref r1) = slots[1] {
                            write_rec_to(&mut two_file_writers[3], &r1.raw, &headers[1], opts.out_fmt, &mut bcf_scratch, &mut bcf_tmp)?;
                        }
                    }
                    _ => {}
                }
            } else {
                for (fi, w) in &mut out_writers {
                    if let Some(ref r) = slots[*fi] {
                        write_rec_to(w, &r.raw, &headers[*fi], opts.out_fmt, &mut bcf_scratch, &mut bcf_tmp)?;
                    }
                }
            }
        }
    }

    sites_writer.flush()?;
    for w in two_file_writers {
        w.finish()?;
    }
    for (_, w) in out_writers {
        w.finish()?;
    }
    Ok(())
}

fn write_rec_to(
    w: &mut VariantWriter,
    raw_line: &[u8],
    header: &VcfHeader,
    out_fmt: OutputFormat,
    scratch: &mut BcfEncodeScratch,
    tmp: &mut Vec<u8>,
) -> io::Result<()> {
    if out_fmt.is_bcf() {
        tmp.clear();
        let view = VcfLineView::parse(raw_line)?;
        encode_vcf_line_to_bcf(&view, header, scratch, tmp)?;
        w.write_bytes(tmp)
    } else {
        w.write_bytes(raw_line)?;
        w.write_bytes(b"\n")
    }
}
