//! Clean-room parallel implementation of `bcftools 1.13 index`.
//! Builds exact `.csi` (default) and `.tbi` (`-t`) BGZF indices, plus O(1) `-n` and `-s` queries.

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::PathBuf;

use crate::cmd::init_rayon_pool;
use crate::index::{GenomicIndex, IndexBuilder};
use crate::io::{InputKind, VariantReader};

struct IndexOpts {
    input: PathBuf,
    output: Option<PathBuf>,
    tbi: bool,
    force: bool,
    min_shift: i32,
    nrecords: bool,
    stats: bool,
    threads: usize,
}

fn parse_args(args: &[String]) -> io::Result<IndexOpts> {
    let mut opts = IndexOpts {
        input: PathBuf::new(),
        output: None,
        tbi: false,
        force: false,
        min_shift: 14,
        nrecords: false,
        stats: false,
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
            "-c" | "--csi" => opts.tbi = false,
            "-t" | "--tbi" => opts.tbi = true,
            "-f" | "--force" => opts.force = true,
            "-n" | "--nrecords" => opts.nrecords = true,
            "-s" | "--stats" => opts.stats = true,
            "-m" | "--min-shift" => {
                opts.min_shift = next_val(&mut i, a)?.parse().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "invalid -m/--min-shift")
                })?;
            }
            "-o" | "--output" => opts.output = Some(PathBuf::from(next_val(&mut i, a)?)),
            "--threads" | "-@" => {
                opts.threads = next_val(&mut i, a)?.parse::<usize>().unwrap_or(1).max(1);
            }
            s if s.starts_with("-m") && s.len() >= 3 => {
                opts.min_shift = s[2..].parse().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "invalid -m")
                })?;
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
                    format!("index: unrecognized option '{}'", s),
                ));
            }
            _ => pos.push(a.clone()),
        }
        i += 1;
    }
    if pos.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "index: missing input file",
        ));
    }
    opts.input = PathBuf::from(&pos[0]);
    Ok(opts)
}

pub fn run(args: &[String]) -> io::Result<()> {
    let opts = parse_args(args)?;
    init_rayon_pool(opts.threads);

    // O(1) index query modes (`-n`, `-s`)
    if opts.nrecords || opts.stats {
        let idx_path = GenomicIndex::find_for_file(&opts.input).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("no .csi or .tbi index found for {}", opts.input.display()),
            )
        })?;
        let gidx = GenomicIndex::load(&idx_path)?;
        let stdout = io::stdout();
        let mut out = stdout.lock();
        if opts.nrecords {
            writeln!(out, "{}", gidx.total_records())?;
            return Ok(());
        }
        // `-s`: print `contig\tlength\tn_records` for contigs with >0 records
        let reader = VariantReader::open(&opts.input, 1)?;
        for (i, ri) in gidx.refs.iter().enumerate() {
            if ri.n_mapped == 0 {
                continue;
            }
            let cname = if let Some(n) = gidx.names.get(i) {
                n.as_str()
            } else if let Some(c) = reader.header.contigs.get(i) {
                c.id.as_str()
            } else {
                "."
            };
            let clen = reader
                .header
                .contig_map
                .get(cname)
                .and_then(|&ci| reader.header.contigs[ci].length)
                .map(|l| l.to_string())
                .unwrap_or_else(|| ".".to_string());
            writeln!(out, "{}\t{}\t{}", cname, clen, ri.n_mapped)?;
        }
        return Ok(());
    }

    // Build index mode
    let mut reader = VariantReader::open(&opts.input, opts.threads)?;
    if !reader.bgzf.is_bgzf() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "index: '{}' is not BGZF compressed",
                opts.input.display()
            ),
        ));
    }
    if opts.tbi && reader.kind == InputKind::Bcf {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "index: TBI format is only supported for VCF.GZ files, not BCF",
        ));
    }

    let out_path = opts.output.clone().unwrap_or_else(|| {
        let ext = if opts.tbi { "tbi" } else { "csi" };
        PathBuf::from(format!("{}.{}", opts.input.display(), ext))
    });
    if out_path.exists() && !opts.force {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!(
                "index file '{}' already exists (use -f to overwrite)",
                out_path.display()
            ),
        ));
    }

    let is_bcf = reader.kind == InputKind::Bcf;
    let init_names: Vec<String> = if is_bcf {
        reader.header.contigs.iter().map(|c| c.id.clone()).collect()
    } else {
        Vec::new()
    };

    // Choose CSI depth matching htslib: for VCF.GZ default depth=5 (up to 512Mb with min_shift=14);
    // for BCF compute depth from max contig length if present, else 5.
    let depth = if opts.tbi {
        5
    } else if is_bcf {
        let max_len = reader
            .header
            .contigs
            .iter()
            .filter_map(|c| c.length)
            .max()
            .unwrap_or(1 << 29);
        let mut d = 0i32;
        while d < 10 && ((1u64 << (opts.min_shift + 3 * d)) < max_len) {
            d += 1;
        }
        d
    } else {
        5
    };

    let mut builder = if opts.tbi {
        IndexBuilder::new_tbi(init_names)
    } else {
        IndexBuilder::new_csi(is_bcf, opts.min_shift, depth, init_names)
    };

    let mut last_chrom_bytes: Vec<u8> = Vec::new();
    let mut last_tid: usize = 0;
    let mut last_pos: i64 = -1;

    reader.scan_for_index(|chrom_b, beg0, end0, vbeg, vend| {
        let tid = if chrom_b == last_chrom_bytes.as_slice() && !last_chrom_bytes.is_empty() {
            if beg0 < last_pos {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "index: input file is not coordinate-sorted",
                ));
            }
            last_tid
        } else {
            let cname = std::str::from_utf8(chrom_b).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "non-UTF8 contig name")
            })?;
            let t = builder.ensure_ref(cname);
            last_chrom_bytes.clear();
            last_chrom_bytes.extend_from_slice(chrom_b);
            last_tid = t;
            t
        };
        last_pos = beg0;
        builder.add_record(tid, beg0, end0, vbeg, vend);
        Ok(())
    })?;

    let bytes = builder.encode_bytes()?;
    let tmp_path = out_path.with_extension("tmp_idx");
    {
        let mut f = File::create(&tmp_path)?;
        f.write_all(&bytes)?;
        f.flush()?;
    }
    fs::rename(&tmp_path, &out_path)?;
    Ok(())
}
