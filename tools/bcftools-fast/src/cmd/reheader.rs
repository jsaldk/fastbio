//! Clean-room implementation of `bcftools 1.13 reheader`.
//! Supports `-h <header.txt>`, `-s <samples.txt>`, `-f <ref.fai>`, `-o <out>`, `--threads`.

use std::fs;
use std::io;
use std::path::PathBuf;

use rustc_hash::FxHashMap;

use crate::bgzf::StreamCompression;
use crate::cmd::init_rayon_pool;
use crate::io::{InputKind, OutputFormat, VariantReader, VariantWriter};
use crate::vcf::VcfHeader;

struct ReheaderOpts {
    input: PathBuf,
    output: Option<PathBuf>,
    header_file: Option<PathBuf>,
    samples_file: Option<PathBuf>,
    fai_file: Option<PathBuf>,
    threads: usize,
}

fn parse_args(args: &[String]) -> io::Result<ReheaderOpts> {
    let mut opts = ReheaderOpts {
        input: PathBuf::from("-"),
        output: None,
        header_file: None,
        samples_file: None,
        fai_file: None,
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
            "-h" | "--header" => opts.header_file = Some(PathBuf::from(next_val(&mut i, a)?)),
            "-s" | "--samples" => opts.samples_file = Some(PathBuf::from(next_val(&mut i, a)?)),
            "-f" | "--fai" => opts.fai_file = Some(PathBuf::from(next_val(&mut i, a)?)),
            "-o" | "--output" => opts.output = Some(PathBuf::from(next_val(&mut i, a)?)),
            "-T" | "--temp-prefix" => {
                let _ = next_val(&mut i, a)?;
            }
            "--threads" | "-@" => {
                opts.threads = next_val(&mut i, a)?.parse::<usize>().unwrap_or(1).max(1);
            }
            s if s.starts_with("-h") && s.len() >= 3 => {
                opts.header_file = Some(PathBuf::from(&s[2..]))
            }
            s if s.starts_with("-s") && s.len() >= 3 => {
                opts.samples_file = Some(PathBuf::from(&s[2..]))
            }
            s if s.starts_with("-f") && s.len() >= 3 => {
                opts.fai_file = Some(PathBuf::from(&s[2..]))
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
                    format!("reheader: unrecognized option '{}'", s),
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

    let mut reader = VariantReader::open(&opts.input, 1)?;

    // Preserve exact input format (VCF -> VCF, VCF.GZ -> VCF.GZ, BCF -> BCF, uncompressed BCF -> u)
    let out_fmt = match (reader.kind, reader.compression()) {
        (InputKind::Vcf, StreamCompression::Plain) => OutputFormat::Vcf,
        (InputKind::Vcf, _) => OutputFormat::VcfGz,
        (InputKind::Bcf, StreamCompression::Plain) => OutputFormat::BcfUncompressed,
        (InputKind::Bcf, _) => OutputFormat::Bcf,
    };

    let mut new_header = if let Some(ref hpath) = opts.header_file {
        let bytes = fs::read(hpath)?;
        VcfHeader::parse_from_bytes(&bytes)?
    } else {
        reader.header.clone()
    };

    // Apply `-f <ref.fai>` contig additions/updates
    if let Some(ref fai_path) = opts.fai_file {
        let content = fs::read_to_string(fai_path)?;
        for line in content.lines() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            let mut cols = t.split('\t');
            let Some(name) = cols.next() else { continue };
            let len = cols.next().and_then(|s| s.parse::<u64>().ok());
            if let Some(&idx) = new_header.contig_map.get(name) {
                if new_header.contigs[idx].length.is_none() && len.is_some() {
                    new_header.contigs[idx].length = len;
                    let prefix = format!("##contig=<ID={}", name);
                    for m in &mut new_header.meta_lines {
                        if m.starts_with(&prefix) && !m.contains("length=") {
                            *m = format!("##contig=<ID={},length={}>", name, len.unwrap());
                            break;
                        }
                    }
                }
            } else {
                new_header.add_contig_meta(name, len);
            }
        }
    }

    // Apply `-s <samples.txt>` sample renames (supports 1-column positional OR 2-column `old new`)
    if let Some(ref spath) = opts.samples_file {
        let content = fs::read_to_string(spath)?;
        let lines: Vec<&str> = content
            .lines()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty())
            .collect();
        let is_two_col = lines.iter().any(|l| l.split_whitespace().count() >= 2);
        if is_two_col {
            let mut map: FxHashMap<&str, &str> = FxHashMap::default();
            for l in &lines {
                let mut it = l.split_whitespace();
                if let (Some(old), Some(new)) = (it.next(), it.next()) {
                    map.insert(old, new);
                }
            }
            for s in &mut new_header.samples {
                if let Some(&new_name) = map.get(s.as_str()) {
                    *s = new_name.to_string();
                }
            }
        } else {
            if lines.len() != new_header.samples.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "reheader: sample file has {} names, but VCF has {} samples",
                        lines.len(),
                        new_header.samples.len()
                    ),
                ));
            }
            new_header.samples = lines.into_iter().map(|s| s.to_string()).collect();
        }
        new_header.sample_map.clear();
        for (i, s) in new_header.samples.iter().enumerate() {
            new_header.sample_map.insert(s.clone(), i);
        }
    }

    // Ultra-fast zero-recompression raw BGZF body copy!
    // Only recompresses the new header + leftover uncompressed tail of the header block,
    // then streams the raw compressed BGZF blocks from `next_coffset..EOF` untouched!
    if matches!(out_fmt, OutputFormat::VcfGz | OutputFormat::Bcf) {
        if let Some((leftover, next_coff)) = reader.bgzf_tail_after_header() {
            use std::fs::File;
            use std::io::{Seek, SeekFrom, Write};
            let sink: Box<dyn Write> = match opts.output.as_deref() {
                None => Box::new(io::stdout()),
                Some(p) if p == std::path::Path::new("-") => Box::new(io::stdout()),
                Some(p) => Box::new(File::create(p)?),
            };
            let mut bgzf_w = crate::bgzf::BgzfWriter::new(sink, 6, 1);
            if out_fmt.is_bcf() {
                let mut hbuf = Vec::with_capacity(4096);
                crate::bcf::encode_bcf_header(&new_header, &mut hbuf);
                bgzf_w.write_all_bytes(&hbuf)?;
            } else {
                bgzf_w.write_all_bytes(new_header.to_vcf_string().as_bytes())?;
            }
            if !leftover.is_empty() {
                bgzf_w.write_all_bytes(leftover)?;
            }
            bgzf_w.flush_blocks()?;
            // Now stream-copy raw compressed bytes from `next_coff..EOF` directly
            let mut src = File::open(&opts.input)?;
            let total_len = src.metadata()?.len();
            if next_coff < total_len {
                src.seek(SeekFrom::Start(next_coff))?;
                let mut buf = vec![0u8; 1024 * 1024];
                let mut copied_any = false;
                loop {
                    let n = io::Read::read(&mut src, &mut buf)?;
                    if n == 0 {
                        break;
                    }
                    copied_any = true;
                    bgzf_w.write_raw_bgzf(&buf[..n])?;
                }
                if copied_any {
                    // Input file already ends with its own BGZF EOF marker (or flush)
                    return bgzf_w.flush();
                }
            }
            let mut inner = bgzf_w.finish()?;
            return inner.flush();
        }
    }

    init_rayon_pool(opts.threads);
    let mut writer = VariantWriter::open(opts.output.as_deref(), out_fmt, 6, opts.threads)?;
    writer.write_header(&new_header, out_fmt)?;

    // Fast body passthrough (zero parsing/re-encoding!)
    match reader.kind {
        InputKind::Vcf => {
            let mut slab = Vec::with_capacity(4 * 1024 * 1024);
            while reader.next_vcf_slab(&mut slab)? {
                writer.write_bytes(&slab)?;
            }
        }
        InputKind::Bcf => {
            let mut raw = Vec::with_capacity(4 * 1024 * 1024);
            let mut ranges = Vec::new();
            while reader.next_bcf_slab(&mut raw, &mut ranges)? {
                writer.write_bytes(&raw)?;
            }
        }
    }

    writer.finish()
}
