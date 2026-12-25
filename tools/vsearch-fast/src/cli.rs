use std::env;

pub const VERSION_STR: &str = "vsearch-fast v0.2.0 (VSEARCH 2.21.1 CLI-compatible, pure-Rust SIMD + Rayon + zlib-rs)";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Mode {
    DerepFulllength(String),
    DerepPrefix(String),
    FastxUniques(String),
    Rereplicate(String),
    SortByLength(String),
    SortBySize(String),
    FastqFilter(String),
    FastxFilter(String),
    FastqMergePairs(String),
    FastqStats(String),
    FastxRevcomp(String),
    FastxSubsample(String),
    SearchExact(String),
    UsearchGlobal(String),
    ClusterFast(String),
    ClusterSize(String),
    ClusterSmallmem(String),
    Help,
    Version,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strand {
    Plus,
    Both,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskMethod {
    None,
    Dust,
    Soft,
}

#[derive(Debug, Clone)]
pub struct GapPenalty {
    pub internal: i32,
    pub external_left: i32,
    pub external_right: i32,
}

#[derive(Debug, Clone)]
pub struct Options {
    pub mode: Option<Mode>,
    // General
    pub threads: usize,
    pub quiet: bool,
    pub no_progress: bool,
    pub fasta_width: usize,
    pub minseqlength: Option<usize>,
    pub maxseqlength: usize,
    pub notrunclabels: bool,
    pub gzip_decompress: bool,
    pub bzip2_decompress: bool,
    pub log_file: Option<String>,
    // Common annotations / relabel
    pub sizein: bool,
    pub sizeout: bool,
    pub xsize: bool,
    pub eeout: bool,
    pub fastq_eeout: bool,
    pub xee: bool,
    pub relabel: Option<String>,
    pub relabel_keep: bool,
    pub relabel_self: bool,
    pub relabel_md5: bool,
    pub relabel_sha1: bool,
    pub label_suffix: Option<String>,
    pub strand: Strand,
    // Derep / sort
    pub output: Option<String>,
    pub uc: Option<String>,
    pub tabbedout: Option<String>,
    pub minuniquesize: u64,
    pub maxuniquesize: u64,
    pub minsize: Option<u64>,
    pub maxsize: Option<u64>,
    pub topn: Option<usize>,
    // FASTQ I/O & filter & mergepairs & subsample
    pub reverse: Option<String>,
    pub fastaout: Option<String>,
    pub fastqout: Option<String>,
    pub fastaout_discarded: Option<String>,
    pub fastqout_discarded: Option<String>,
    pub fastaout_rev: Option<String>,
    pub fastqout_rev: Option<String>,
    pub fastaout_discarded_rev: Option<String>,
    pub fastqout_discarded_rev: Option<String>,
    pub fastaout_notmerged_fwd: Option<String>,
    pub fastaout_notmerged_rev: Option<String>,
    pub fastqout_notmerged_fwd: Option<String>,
    pub fastqout_notmerged_rev: Option<String>,
    pub eetabbedout: Option<String>,
    pub fastq_ascii: i32,
    pub fastq_asciiout: i32,
    pub fastq_qmin: i32,
    pub fastq_qmax: i32,
    pub fastq_qminout: i32,
    pub fastq_qmaxout: i32,
    pub fastq_maxee: Option<f64>,
    pub fastq_maxee_rate: Option<f64>,
    pub fastq_maxns: Option<usize>,
    pub fastq_minlen: Option<usize>,
    pub fastq_maxlen: Option<usize>,
    pub fastq_trunclen: Option<usize>,
    pub fastq_trunclen_keep: Option<usize>,
    pub fastq_truncqual: Option<i32>,
    pub fastq_truncee: Option<f64>,
    pub fastq_stripleft: usize,
    pub fastq_stripright: usize,
    pub fastq_minovlen: usize,
    pub fastq_maxdiffs: usize,
    pub fastq_maxdiffpct: f64,
    pub fastq_minmergelen: Option<usize>,
    pub fastq_maxmergelen: Option<usize>,
    pub fastq_allowmergestagger: bool,
    // Subsample
    pub sample_size: Option<usize>,
    pub sample_pct: Option<f64>,
    pub randseed: u64,
    // Search & Cluster
    pub db: Option<String>,
    pub id: Option<f64>,
    pub maxid: Option<f64>,
    pub mid: Option<f64>,
    pub iddef: u8,
    pub wordlength: usize,
    pub minwordmatches: usize,
    pub maxaccepts: usize,
    pub maxrejects: usize,
    pub maxhits: usize,
    pub top_hits_only: bool,
    pub qmask: MaskMethod,
    pub dbmask: MaskMethod,
    pub hardmask: bool,
    pub match_score: i32,
    pub mismatch_score: i32,
    pub gapopen: GapPenalty,
    pub gapext: GapPenalty,
    pub mincols: usize,
    pub maxdiffs: Option<usize>,
    pub maxgaps: Option<usize>,
    pub maxsubs: Option<usize>,
    pub query_cov: Option<f64>,
    pub target_cov: Option<f64>,
    pub minqt: Option<f64>,
    pub maxqt: Option<f64>,
    pub minsl: Option<f64>,
    pub maxsl: Option<f64>,
    pub idprefix: usize,
    pub idsuffix: usize,
    pub leftjust: bool,
    pub rightjust: bool,
    pub self_exclude: bool,
    pub selfid: bool,
    pub output_no_hits: bool,
    pub uc_allhits: bool,
    pub blast6out: Option<String>,
    pub userout: Option<String>,
    pub userfields: Option<String>,
    pub matched: Option<String>,
    pub notmatched: Option<String>,
    pub dbmatched: Option<String>,
    pub dbnotmatched: Option<String>,
    pub otutabout: Option<String>,
    // Cluster specific
    pub usersort: bool,
    pub centroids: Option<String>,
    pub consout: Option<String>,
    pub cons_truncate: bool,
    pub clusterout_id: bool,
    pub clusterout_sort: bool,
    pub sizeorder: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            mode: None,
            threads: 0,
            quiet: false,
            no_progress: false,
            fasta_width: 80,
            minseqlength: None,
            maxseqlength: 50000,
            notrunclabels: false,
            gzip_decompress: false,
            bzip2_decompress: false,
            log_file: None,
            sizein: false,
            sizeout: false,
            xsize: false,
            eeout: false,
            fastq_eeout: false,
            xee: false,
            relabel: None,
            relabel_keep: false,
            relabel_self: false,
            relabel_md5: false,
            relabel_sha1: false,
            label_suffix: None,
            strand: Strand::Plus,
            output: None,
            uc: None,
            tabbedout: None,
            minuniquesize: 1,
            maxuniquesize: u64::MAX,
            minsize: None,
            maxsize: None,
            topn: None,
            reverse: None,
            fastaout: None,
            fastqout: None,
            fastaout_discarded: None,
            fastqout_discarded: None,
            fastaout_rev: None,
            fastqout_rev: None,
            fastaout_discarded_rev: None,
            fastqout_discarded_rev: None,
            fastaout_notmerged_fwd: None,
            fastaout_notmerged_rev: None,
            fastqout_notmerged_fwd: None,
            fastqout_notmerged_rev: None,
            eetabbedout: None,
            fastq_ascii: 33,
            fastq_asciiout: 33,
            fastq_qmin: 0,
            fastq_qmax: 41,
            fastq_qminout: 0,
            fastq_qmaxout: 41,
            fastq_maxee: None,
            fastq_maxee_rate: None,
            fastq_maxns: None,
            fastq_minlen: None,
            fastq_maxlen: None,
            fastq_trunclen: None,
            fastq_trunclen_keep: None,
            fastq_truncqual: None,
            fastq_truncee: None,
            fastq_stripleft: 0,
            fastq_stripright: 0,
            fastq_minovlen: 10,
            fastq_maxdiffs: 10,
            fastq_maxdiffpct: 100.0,
            fastq_minmergelen: None,
            fastq_maxmergelen: None,
            fastq_allowmergestagger: false,
            sample_size: None,
            sample_pct: None,
            randseed: 0,
            db: None,
            id: None,
            maxid: None,
            mid: None,
            iddef: 2,
            wordlength: 8,
            minwordmatches: 12,
            maxaccepts: 1,
            maxrejects: 32,
            maxhits: 0,
            top_hits_only: false,
            qmask: MaskMethod::Dust,
            dbmask: MaskMethod::Dust,
            hardmask: false,
            match_score: 2,
            mismatch_score: -4,
            gapopen: GapPenalty {
                internal: 20,
                external_left: 2,
                external_right: 2,
            },
            gapext: GapPenalty {
                internal: 2,
                external_left: 1,
                external_right: 1,
            },
            mincols: 0,
            maxdiffs: None,
            maxgaps: None,
            maxsubs: None,
            query_cov: None,
            target_cov: None,
            minqt: None,
            maxqt: None,
            minsl: None,
            maxsl: None,
            idprefix: 0,
            idsuffix: 0,
            leftjust: false,
            rightjust: false,
            self_exclude: false,
            selfid: false,
            output_no_hits: false,
            uc_allhits: false,
            blast6out: None,
            userout: None,
            userfields: None,
            matched: None,
            notmatched: None,
            dbmatched: None,
            dbnotmatched: None,
            otutabout: None,
            usersort: false,
            centroids: None,
            consout: None,
            cons_truncate: false,
            clusterout_id: false,
            clusterout_sort: false,
            sizeorder: false,
        }
    }
}

impl Options {
    pub fn effective_minseqlength(&self) -> usize {
        if let Some(m) = self.minseqlength {
            return m;
        }
        match self.mode {
            Some(
                Mode::DerepFulllength(_)
                | Mode::DerepPrefix(_)
                | Mode::FastxUniques(_)
                | Mode::SearchExact(_)
                | Mode::UsearchGlobal(_)
                | Mode::ClusterFast(_)
                | Mode::ClusterSize(_)
                | Mode::ClusterSmallmem(_),
            ) => 32,
            _ => 1,
        }
    }
}

const UNSUPPORTED_MODES: &[&str] = &[
    "uchime_denovo",
    "uchime2_denovo",
    "uchime3_denovo",
    "uchime_ref",
    "sff_convert",
    "orient",
    "sintax",
    "cluster_unoise",
    "allpairs_global",
    "derep_id",
    "fasta2fastq",
    "fastq_convert",
    "fastq_chars",
    "fastq_eestats",
    "fastq_eestats2",
    "fastx_mask",
    "maskfasta",
    "fastq_join",
    "cut",
    "shuffle",
    "makeudb_usearch",
    "udb2fasta",
    "udbinfo",
    "udbstats",
];

fn parse_gap_penalty(s: &str, default: &GapPenalty) -> Result<GapPenalty, String> {
    if let Ok(v) = s.parse::<i32>() {
        return Ok(GapPenalty {
            internal: v,
            external_left: v,
            external_right: v,
        });
    }
    let mut gp = default.clone();
    for part in s.split('/') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let upper = p.to_ascii_uppercase();
        if let Some(num) = upper.strip_suffix('I') {
            gp.internal = num
                .parse::<i32>()
                .map_err(|_| format!("Invalid gap penalty '{}'", s))?;
        } else if let Some(num) = upper.strip_suffix('E') {
            let v = num
                .parse::<i32>()
                .map_err(|_| format!("Invalid gap penalty '{}'", s))?;
            gp.external_left = v;
            gp.external_right = v;
        } else if let Some(num) = upper.strip_suffix("QL") {
            gp.external_left = num
                .parse::<i32>()
                .map_err(|_| format!("Invalid gap penalty '{}'", s))?;
        } else if let Some(num) = upper.strip_suffix("QR") {
            gp.external_right = num
                .parse::<i32>()
                .map_err(|_| format!("Invalid gap penalty '{}'", s))?;
        } else if let Some(num) = upper.strip_suffix('L') {
            gp.external_left = num
                .parse::<i32>()
                .map_err(|_| format!("Invalid gap penalty '{}'", s))?;
        } else if let Some(num) = upper.strip_suffix('R') {
            gp.external_right = num
                .parse::<i32>()
                .map_err(|_| format!("Invalid gap penalty '{}'", s))?;
        } else if let Ok(v) = upper.parse::<i32>() {
            gp.internal = v;
        } else {
            return Err(format!("Invalid gap penalty specification: '{}'", s));
        }
    }
    Ok(gp)
}

fn parse_mask(s: &str) -> Result<MaskMethod, String> {
    match s.to_ascii_lowercase().as_str() {
        "none" => Ok(MaskMethod::None),
        "dust" => Ok(MaskMethod::Dust),
        "soft" => Ok(MaskMethod::Soft),
        _ => Err(format!("Invalid mask method '{}' (expected none|dust|soft)", s)),
    }
}

fn parse_strand(s: &str) -> Result<Strand, String> {
    match s.to_ascii_lowercase().as_str() {
        "plus" => Ok(Strand::Plus),
        "both" => Ok(Strand::Both),
        _ => Err(format!("Invalid strand '{}' (expected plus|both)", s)),
    }
}

pub fn parse_args_from<I, S>(iter: I) -> Result<Options, String>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let args: Vec<String> = iter.into_iter().map(Into::into).collect();
    if args.len() <= 1 {
        return Ok(Options {
            mode: Some(Mode::Help),
            ..Options::default()
        });
    }

    let mut opts = Options::default();
    let mut i = 1usize;

    let set_mode = |opts: &mut Options, m: Mode| -> Result<(), String> {
        if opts.mode.is_some() {
            return Err("Multiple commands specified on command line".to_string());
        }
        opts.mode = Some(m);
        Ok(())
    };

    while i < args.len() {
        let raw = &args[i];
        if !raw.starts_with('-') || raw == "-" {
            return Err(format!("Unexpected positional argument '{}'", raw));
        }

        let stripped = raw.trim_start_matches('-');
        let (key, inline_val) = match stripped.split_once('=') {
            Some((k, v)) => (k, Some(v.to_string())),
            None => (stripped, None),
        };

        let mut next_val = |flag: &str| -> Result<String, String> {
            if let Some(v) = inline_val.clone() {
                Ok(v)
            } else {
                i += 1;
                if i >= args.len() {
                    Err(format!("Missing argument for --{}", flag))
                } else {
                    Ok(args[i].clone())
                }
            }
        };

        if UNSUPPORTED_MODES.contains(&key) {
            return Err(format!(
                "Unsupported VSEARCH command '--{}': not implemented in vsearch-fast v0.1.0",
                key
            ));
        }

        match key {
            "h" | "help" => {
                opts.mode = Some(Mode::Help);
                return Ok(opts);
            }
            "v" | "version" => {
                opts.mode = Some(Mode::Version);
                return Ok(opts);
            }
            // Commands
            "derep_fulllength" => {
                let v = next_val(key)?;
                set_mode(&mut opts, Mode::DerepFulllength(v))?;
            }
            "derep_prefix" => {
                let v = next_val(key)?;
                set_mode(&mut opts, Mode::DerepPrefix(v))?;
            }
            "fastx_uniques" => {
                let v = next_val(key)?;
                set_mode(&mut opts, Mode::FastxUniques(v))?;
            }
            "rereplicate" => {
                let v = next_val(key)?;
                set_mode(&mut opts, Mode::Rereplicate(v))?;
            }
            "sortbylength" => {
                let v = next_val(key)?;
                set_mode(&mut opts, Mode::SortByLength(v))?;
            }
            "sortbysize" => {
                let v = next_val(key)?;
                set_mode(&mut opts, Mode::SortBySize(v))?;
            }
            "fastq_filter" => {
                let v = next_val(key)?;
                set_mode(&mut opts, Mode::FastqFilter(v))?;
            }
            "fastx_filter" => {
                let v = next_val(key)?;
                set_mode(&mut opts, Mode::FastxFilter(v))?;
            }
            "fastq_mergepairs" => {
                let v = next_val(key)?;
                set_mode(&mut opts, Mode::FastqMergePairs(v))?;
            }
            "fastq_stats" => {
                let v = next_val(key)?;
                set_mode(&mut opts, Mode::FastqStats(v))?;
            }
            "fastx_revcomp" => {
                let v = next_val(key)?;
                set_mode(&mut opts, Mode::FastxRevcomp(v))?;
            }
            "fastx_subsample" => {
                let v = next_val(key)?;
                set_mode(&mut opts, Mode::FastxSubsample(v))?;
            }
            "search_exact" => {
                let v = next_val(key)?;
                set_mode(&mut opts, Mode::SearchExact(v))?;
            }
            "usearch_global" => {
                let v = next_val(key)?;
                set_mode(&mut opts, Mode::UsearchGlobal(v))?;
            }
            "cluster_fast" => {
                let v = next_val(key)?;
                set_mode(&mut opts, Mode::ClusterFast(v))?;
            }
            "cluster_size" => {
                let v = next_val(key)?;
                set_mode(&mut opts, Mode::ClusterSize(v))?;
            }
            "cluster_smallmem" => {
                let v = next_val(key)?;
                set_mode(&mut opts, Mode::ClusterSmallmem(v))?;
            }

            // General options
            "threads" => {
                opts.threads = next_val(key)?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --threads integer")?;
            }
            "quiet" => opts.quiet = true,
            "no_progress" => opts.no_progress = true,
            "fasta_width" => {
                opts.fasta_width = next_val(key)?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --fasta_width integer")?;
            }
            "minseqlength" => {
                opts.minseqlength = Some(
                    next_val(key)?
                        .parse::<usize>()
                        .map_err(|_| "Invalid --minseqlength integer")?,
                );
            }
            "maxseqlength" => {
                opts.maxseqlength = next_val(key)?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --maxseqlength integer")?;
            }
            "notrunclabels" => opts.notrunclabels = true,
            "gzip_decompress" => opts.gzip_decompress = true,
            "bzip2_decompress" => {
                opts.bzip2_decompress = true;
                return Err("Unsupported option '--bzip2_decompress': bzip2 decompression is not supported".to_string());
            }
            "log" => opts.log_file = Some(next_val(key)?),

            // Common annotations / relabel
            "sizein" => opts.sizein = true,
            "sizeout" => opts.sizeout = true,
            "xsize" => opts.xsize = true,
            "eeout" => opts.eeout = true,
            "fastq_eeout" => opts.fastq_eeout = true,
            "xee" => opts.xee = true,
            "relabel" => opts.relabel = Some(next_val(key)?),
            "relabel_keep" => opts.relabel_keep = true,
            "relabel_self" => opts.relabel_self = true,
            "relabel_md5" => opts.relabel_md5 = true,
            "relabel_sha1" => opts.relabel_sha1 = true,
            "label_suffix" => opts.label_suffix = Some(next_val(key)?),
            "strand" => opts.strand = parse_strand(&next_val(key)?)?,

            // Output & derep/sort
            "output" => opts.output = Some(next_val(key)?),
            "uc" => opts.uc = Some(next_val(key)?),
            "tabbedout" => opts.tabbedout = Some(next_val(key)?),
            "minuniquesize" => {
                opts.minuniquesize = next_val(key)?
                    .parse::<u64>()
                    .map_err(|_| "Invalid --minuniquesize integer")?;
            }
            "maxuniquesize" => {
                opts.maxuniquesize = next_val(key)?
                    .parse::<u64>()
                    .map_err(|_| "Invalid --maxuniquesize integer")?;
            }
            "minsize" => {
                opts.minsize = Some(
                    next_val(key)?
                        .parse::<u64>()
                        .map_err(|_| "Invalid --minsize integer")?,
                );
            }
            "maxsize" => {
                opts.maxsize = Some(
                    next_val(key)?
                        .parse::<u64>()
                        .map_err(|_| "Invalid --maxsize integer")?,
                );
            }
            "topn" => {
                opts.topn = Some(
                    next_val(key)?
                        .parse::<usize>()
                        .map_err(|_| "Invalid --topn integer")?,
                );
            }

            // FASTQ options
            "reverse" => opts.reverse = Some(next_val(key)?),
            "fastaout" => opts.fastaout = Some(next_val(key)?),
            "fastqout" => opts.fastqout = Some(next_val(key)?),
            "fastaout_discarded" => opts.fastaout_discarded = Some(next_val(key)?),
            "fastqout_discarded" => opts.fastqout_discarded = Some(next_val(key)?),
            "fastaout_rev" => opts.fastaout_rev = Some(next_val(key)?),
            "fastqout_rev" => opts.fastqout_rev = Some(next_val(key)?),
            "fastaout_discarded_rev" => opts.fastaout_discarded_rev = Some(next_val(key)?),
            "fastqout_discarded_rev" => opts.fastqout_discarded_rev = Some(next_val(key)?),
            "fastaout_notmerged_fwd" => opts.fastaout_notmerged_fwd = Some(next_val(key)?),
            "fastaout_notmerged_rev" => opts.fastaout_notmerged_rev = Some(next_val(key)?),
            "fastqout_notmerged_fwd" => opts.fastqout_notmerged_fwd = Some(next_val(key)?),
            "fastqout_notmerged_rev" => opts.fastqout_notmerged_rev = Some(next_val(key)?),
            "eetabbedout" => opts.eetabbedout = Some(next_val(key)?),
            "fastq_ascii" => {
                opts.fastq_ascii = next_val(key)?
                    .parse::<i32>()
                    .map_err(|_| "Invalid --fastq_ascii integer")?;
            }
            "fastq_asciiout" => {
                opts.fastq_asciiout = next_val(key)?
                    .parse::<i32>()
                    .map_err(|_| "Invalid --fastq_asciiout integer")?;
            }
            "fastq_qmin" => {
                opts.fastq_qmin = next_val(key)?
                    .parse::<i32>()
                    .map_err(|_| "Invalid --fastq_qmin integer")?;
            }
            "fastq_qmax" => {
                opts.fastq_qmax = next_val(key)?
                    .parse::<i32>()
                    .map_err(|_| "Invalid --fastq_qmax integer")?;
            }
            "fastq_qminout" => {
                opts.fastq_qminout = next_val(key)?
                    .parse::<i32>()
                    .map_err(|_| "Invalid --fastq_qminout integer")?;
            }
            "fastq_qmaxout" => {
                opts.fastq_qmaxout = next_val(key)?
                    .parse::<i32>()
                    .map_err(|_| "Invalid --fastq_qmaxout integer")?;
            }
            "fastq_maxee" => {
                opts.fastq_maxee = Some(
                    next_val(key)?
                        .parse::<f64>()
                        .map_err(|_| "Invalid --fastq_maxee float")?,
                );
            }
            "fastq_maxee_rate" => {
                opts.fastq_maxee_rate = Some(
                    next_val(key)?
                        .parse::<f64>()
                        .map_err(|_| "Invalid --fastq_maxee_rate float")?,
                );
            }
            "fastq_maxns" => {
                opts.fastq_maxns = Some(
                    next_val(key)?
                        .parse::<usize>()
                        .map_err(|_| "Invalid --fastq_maxns integer")?,
                );
            }
            "fastq_minlen" => {
                opts.fastq_minlen = Some(
                    next_val(key)?
                        .parse::<usize>()
                        .map_err(|_| "Invalid --fastq_minlen integer")?,
                );
            }
            "fastq_maxlen" => {
                opts.fastq_maxlen = Some(
                    next_val(key)?
                        .parse::<usize>()
                        .map_err(|_| "Invalid --fastq_maxlen integer")?,
                );
            }
            "fastq_trunclen" => {
                opts.fastq_trunclen = Some(
                    next_val(key)?
                        .parse::<usize>()
                        .map_err(|_| "Invalid --fastq_trunclen integer")?,
                );
            }
            "fastq_trunclen_keep" => {
                opts.fastq_trunclen_keep = Some(
                    next_val(key)?
                        .parse::<usize>()
                        .map_err(|_| "Invalid --fastq_trunclen_keep integer")?,
                );
            }
            "fastq_truncqual" => {
                opts.fastq_truncqual = Some(
                    next_val(key)?
                        .parse::<i32>()
                        .map_err(|_| "Invalid --fastq_truncqual integer")?,
                );
            }
            "fastq_truncee" => {
                opts.fastq_truncee = Some(
                    next_val(key)?
                        .parse::<f64>()
                        .map_err(|_| "Invalid --fastq_truncee float")?,
                );
            }
            "fastq_stripleft" => {
                opts.fastq_stripleft = next_val(key)?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --fastq_stripleft integer")?;
            }
            "fastq_stripright" => {
                opts.fastq_stripright = next_val(key)?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --fastq_stripright integer")?;
            }
            "fastq_minovlen" => {
                opts.fastq_minovlen = next_val(key)?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --fastq_minovlen integer")?;
            }
            "fastq_maxdiffs" => {
                opts.fastq_maxdiffs = next_val(key)?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --fastq_maxdiffs integer")?;
            }
            "fastq_maxdiffpct" => {
                opts.fastq_maxdiffpct = next_val(key)?
                    .parse::<f64>()
                    .map_err(|_| "Invalid --fastq_maxdiffpct float")?;
            }
            "fastq_minmergelen" => {
                opts.fastq_minmergelen = Some(
                    next_val(key)?
                        .parse::<usize>()
                        .map_err(|_| "Invalid --fastq_minmergelen integer")?,
                );
            }
            "fastq_maxmergelen" => {
                opts.fastq_maxmergelen = Some(
                    next_val(key)?
                        .parse::<usize>()
                        .map_err(|_| "Invalid --fastq_maxmergelen integer")?,
                );
            }
            "fastq_allowmergestagger" => opts.fastq_allowmergestagger = true,
            "fastq_nostagger" => opts.fastq_allowmergestagger = false,

            // Subsample
            "sample_size" => {
                opts.sample_size = Some(
                    next_val(key)?
                        .parse::<usize>()
                        .map_err(|_| "Invalid --sample_size integer")?,
                );
            }
            "sample_pct" => {
                opts.sample_pct = Some(
                    next_val(key)?
                        .parse::<f64>()
                        .map_err(|_| "Invalid --sample_pct float")?,
                );
            }
            "randseed" => {
                opts.randseed = next_val(key)?
                    .parse::<u64>()
                    .map_err(|_| "Invalid --randseed integer")?;
            }

            // Search & Cluster
            "db" => opts.db = Some(next_val(key)?),
            "id" => {
                let v = next_val(key)?
                    .parse::<f64>()
                    .map_err(|_| "Invalid --id float")?;
                if !(0.0..=1.0).contains(&v) {
                    return Err(format!("--id must be in [0.0, 1.0], got {}", v));
                }
                opts.id = Some(v);
            }
            "maxid" => {
                opts.maxid = Some(
                    next_val(key)?
                        .parse::<f64>()
                        .map_err(|_| "Invalid --maxid float")?,
                );
            }
            "mid" => {
                opts.mid = Some(
                    next_val(key)?
                        .parse::<f64>()
                        .map_err(|_| "Invalid --mid float")?,
                );
            }
            "iddef" => {
                let v = next_val(key)?
                    .parse::<u8>()
                    .map_err(|_| "Invalid --iddef integer")?;
                if v > 4 {
                    return Err(format!("--iddef must be 0..4, got {}", v));
                }
                opts.iddef = v;
            }
            "wordlength" => {
                let v = next_val(key)?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --wordlength integer")?;
                if !(3..=15).contains(&v) {
                    return Err(format!("--wordlength must be 3..15, got {}", v));
                }
                opts.wordlength = v;
            }
            "minwordmatches" => {
                opts.minwordmatches = next_val(key)?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --minwordmatches integer")?;
            }
            "maxaccepts" => {
                opts.maxaccepts = next_val(key)?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --maxaccepts integer")?;
            }
            "maxrejects" => {
                opts.maxrejects = next_val(key)?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --maxrejects integer")?;
            }
            "maxhits" => {
                opts.maxhits = next_val(key)?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --maxhits integer")?;
            }
            "top_hits_only" => opts.top_hits_only = true,
            "qmask" => opts.qmask = parse_mask(&next_val(key)?)?,
            "dbmask" => opts.dbmask = parse_mask(&next_val(key)?)?,
            "hardmask" => opts.hardmask = true,
            "fulldp" => {} // always full/exact DP when needed
            "pattern" | "slots" => {
                let _ = next_val(key)?;
            }
            "match" => {
                opts.match_score = next_val(key)?
                    .parse::<i32>()
                    .map_err(|_| "Invalid --match integer")?;
            }
            "mismatch" => {
                opts.mismatch_score = next_val(key)?
                    .parse::<i32>()
                    .map_err(|_| "Invalid --mismatch integer")?;
            }
            "gapopen" => {
                let v = next_val(key)?;
                opts.gapopen = parse_gap_penalty(&v, &opts.gapopen)?;
            }
            "gapext" => {
                let v = next_val(key)?;
                opts.gapext = parse_gap_penalty(&v, &opts.gapext)?;
            }
            "mincols" => {
                opts.mincols = next_val(key)?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --mincols integer")?;
            }
            "maxdiffs" => {
                opts.maxdiffs = Some(
                    next_val(key)?
                        .parse::<usize>()
                        .map_err(|_| "Invalid --maxdiffs integer")?,
                );
            }
            "maxgaps" => {
                opts.maxgaps = Some(
                    next_val(key)?
                        .parse::<usize>()
                        .map_err(|_| "Invalid --maxgaps integer")?,
                );
            }
            "maxsubs" => {
                opts.maxsubs = Some(
                    next_val(key)?
                        .parse::<usize>()
                        .map_err(|_| "Invalid --maxsubs integer")?,
                );
            }
            "query_cov" => {
                opts.query_cov = Some(
                    next_val(key)?
                        .parse::<f64>()
                        .map_err(|_| "Invalid --query_cov float")?,
                );
            }
            "target_cov" => {
                opts.target_cov = Some(
                    next_val(key)?
                        .parse::<f64>()
                        .map_err(|_| "Invalid --target_cov float")?,
                );
            }
            "minqt" => {
                opts.minqt = Some(
                    next_val(key)?
                        .parse::<f64>()
                        .map_err(|_| "Invalid --minqt float")?,
                );
            }
            "maxqt" => {
                opts.maxqt = Some(
                    next_val(key)?
                        .parse::<f64>()
                        .map_err(|_| "Invalid --maxqt float")?,
                );
            }
            "minsl" => {
                opts.minsl = Some(
                    next_val(key)?
                        .parse::<f64>()
                        .map_err(|_| "Invalid --minsl float")?,
                );
            }
            "maxsl" => {
                opts.maxsl = Some(
                    next_val(key)?
                        .parse::<f64>()
                        .map_err(|_| "Invalid --maxsl float")?,
                );
            }
            "idprefix" => {
                opts.idprefix = next_val(key)?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --idprefix integer")?;
            }
            "idsuffix" => {
                opts.idsuffix = next_val(key)?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --idsuffix integer")?;
            }
            "leftjust" => opts.leftjust = true,
            "rightjust" => opts.rightjust = true,
            "self" => opts.self_exclude = true,
            "selfid" => opts.selfid = true,
            "output_no_hits" => opts.output_no_hits = true,
            "uc_allhits" => opts.uc_allhits = true,
            "blast6out" => opts.blast6out = Some(next_val(key)?),
            "userout" => opts.userout = Some(next_val(key)?),
            "userfields" => opts.userfields = Some(next_val(key)?),
            "matched" => opts.matched = Some(next_val(key)?),
            "notmatched" => opts.notmatched = Some(next_val(key)?),
            "dbmatched" => opts.dbmatched = Some(next_val(key)?),
            "dbnotmatched" => opts.dbnotmatched = Some(next_val(key)?),
            "otutabout" => opts.otutabout = Some(next_val(key)?),
            // Cluster specific
            "usersort" => opts.usersort = true,
            "centroids" => opts.centroids = Some(next_val(key)?),
            "consout" => opts.consout = Some(next_val(key)?),
            "cons_truncate" => opts.cons_truncate = true,
            "clusterout_id" => opts.clusterout_id = true,
            "clusterout_sort" => opts.clusterout_sort = true,
            "sizeorder" => opts.sizeorder = true,

            other => {
                return Err(format!("Unrecognized option '--{}'", other));
            }
        }
        i += 1;
    }

    if opts.mode.is_none() {
        return Err("No command specified (use --help for usage)".to_string());
    }

    Ok(opts)
}

pub fn parse_args() -> Result<Options, String> {
    parse_args_from(env::args())
}

pub fn print_help() {
    println!(
        "{}\n\n\
Usage: vsearch-fast [OPTIONS]\n\n\
General options:\n\
  --fasta_width INT           width of FASTA seq lines, 0 for no wrap (80)\n\
  --gzip_decompress           decompress gzip input (auto-detected for files, required for stdin)\n\
  --help | -h                 display help information\n\
  --log FILENAME              write log / fastq_stats output to file\n\
  --maxseqlength INT          maximum sequence length (50000)\n\
  --minseqlength INT          minimum sequence length (clust/derep/search: 32, other: 1)\n\
  --no_progress               suppress progress output\n\
  --notrunclabels             do not truncate labels at first space\n\
  --quiet                     suppress informational stderr output\n\
  --threads INT               number of threads to use, 0 for all cores (0)\n\
  --version | -v              display version information\n\n\
Dereplication, rereplication & sorting:\n\
  --derep_fulllength FILE     dereplicate identical sequences\n\
  --derep_prefix FILE         dereplicate sequences by prefix\n\
  --fastx_uniques FILE        dereplicate FASTA/FASTQ sequences\n\
  --rereplicate FILE          expand size-annotated sequences\n\
  --sortbylength FILE         sort sequences by decreasing length\n\
  --sortbysize FILE           sort sequences by decreasing abundance\n\n\
FASTQ QC, filtering, merging & conversion:\n\
  --fastq_filter FILE         trim and filter FASTQ sequences\n\
  --fastx_filter FILE         trim and filter FASTA/FASTQ sequences\n\
  --fastq_mergepairs FILE     merge paired-end FASTQ reads (with --reverse FILE)\n\
  --fastq_stats FILE          compute FASTQ quality and length statistics\n\
  --fastx_revcomp FILE        reverse-complement FASTA/FASTQ sequences\n\
  --fastx_subsample FILE      subsample FASTA/FASTQ sequences\n\n\
Searching & clustering:\n\
  --search_exact FILE         exact match search against --db FILE\n\
  --usearch_global FILE       global alignment search against --db FILE\n\
  --cluster_fast FILE         greedy centroid clustering sorted by length\n\
  --cluster_size FILE         greedy centroid clustering sorted by abundance\n\
  --cluster_smallmem FILE     greedy centroid clustering in input order (--usersort)",
        VERSION_STR
    );
}
