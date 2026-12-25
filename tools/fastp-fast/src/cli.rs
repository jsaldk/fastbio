use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

pub const FASTP_COMPAT_VERSION: &str = "0.23.1";
pub const FASTP_FAST_VERSION: &str = "0.2.0";

#[derive(Clone, Debug)]
pub struct Options {
    pub in1: String,
    pub in2: String,
    pub out1: String,
    pub out2: String,
    pub unpaired1: String,
    pub unpaired2: String,
    pub overlapped_out: String,
    pub failed_out: String,

    pub merge: bool,
    pub merged_out: String,
    pub include_unmerged: bool,

    pub phred64: bool,
    pub compression: u32,
    pub stdin: bool,
    pub stdout: bool,
    pub interleaved_in: bool,
    pub reads_to_process: usize,
    pub dont_overwrite: bool,
    pub fix_mgi_id: bool,
    pub verbose: bool,

    pub disable_adapter_trimming: bool,
    pub adapter_sequence: Option<String>,    // None => "auto"
    pub adapter_sequence_r2: Option<String>, // None => "auto"
    pub adapter_fasta: String,
    pub fasta_adapters: Vec<Vec<u8>>,
    pub detect_adapter_for_pe: bool,

    pub trim_front1: usize,
    pub trim_tail1: usize,
    pub max_len1: usize,
    pub trim_front2: usize,
    pub trim_tail2: usize,
    pub max_len2: usize,

    pub dedup: bool,
    pub dont_eval_duplication: bool,

    pub force_trim_poly_g: bool,
    pub disable_trim_poly_g: bool,
    pub poly_g_min_len: usize,
    pub trim_poly_x: bool,
    pub poly_x_min_len: usize,

    pub cut_front: bool,
    pub cut_tail: bool,
    pub cut_right: bool,
    pub cut_front_window_size: usize,
    pub cut_front_mean_quality: u8,
    pub cut_tail_window_size: usize,
    pub cut_tail_mean_quality: u8,
    pub cut_right_window_size: usize,
    pub cut_right_mean_quality: u8,

    pub disable_quality_filtering: bool,
    pub qualified_quality_phred: u8,
    pub unqualified_percent_limit: usize,
    pub n_base_limit: usize,
    pub average_qual: u32,

    pub disable_length_filtering: bool,
    pub length_required: usize,
    pub length_limit: usize,

    pub low_complexity_filter: bool,
    pub complexity_threshold: usize,

    pub correction: bool,
    pub overlap_len_require: i32,
    pub overlap_diff_limit: i32,
    pub overlap_diff_percent_limit: i32,

    pub umi: bool,
    pub umi_loc: String,
    pub umi_len: usize,
    pub umi_prefix: String,
    pub umi_skip: usize,

    pub json_file: String,
    pub html_file: String,
    pub report_title: String,
    pub threads: usize,
    pub simd_mode: String,

    pub command_line: String,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            in1: String::new(),
            in2: String::new(),
            out1: String::new(),
            out2: String::new(),
            unpaired1: String::new(),
            unpaired2: String::new(),
            overlapped_out: String::new(),
            failed_out: String::new(),
            merge: false,
            merged_out: String::new(),
            include_unmerged: false,
            phred64: false,
            compression: 4,
            stdin: false,
            stdout: false,
            interleaved_in: false,
            reads_to_process: 0,
            dont_overwrite: false,
            fix_mgi_id: false,
            verbose: false,
            disable_adapter_trimming: false,
            adapter_sequence: None,
            adapter_sequence_r2: None,
            adapter_fasta: String::new(),
            fasta_adapters: Vec::new(),
            detect_adapter_for_pe: false,
            trim_front1: 0,
            trim_tail1: 0,
            max_len1: 0,
            trim_front2: 0,
            trim_tail2: 0,
            max_len2: 0,
            dedup: false,
            dont_eval_duplication: false,
            force_trim_poly_g: false,
            disable_trim_poly_g: false,
            poly_g_min_len: 10,
            trim_poly_x: false,
            poly_x_min_len: 10,
            cut_front: false,
            cut_tail: false,
            cut_right: false,
            cut_front_window_size: 4,
            cut_front_mean_quality: 20,
            cut_tail_window_size: 4,
            cut_tail_mean_quality: 20,
            cut_right_window_size: 4,
            cut_right_mean_quality: 20,
            disable_quality_filtering: false,
            qualified_quality_phred: 15,
            unqualified_percent_limit: 40,
            n_base_limit: 5,
            average_qual: 0,
            disable_length_filtering: false,
            length_required: 15,
            length_limit: 0,
            low_complexity_filter: false,
            complexity_threshold: 30,
            correction: false,
            overlap_len_require: 30,
            overlap_diff_limit: 5,
            overlap_diff_percent_limit: 20,
            umi: false,
            umi_loc: String::new(),
            umi_len: 0,
            umi_prefix: String::new(),
            umi_skip: 0,
            json_file: "fastp.json".to_string(),
            html_file: "fastp.html".to_string(),
            report_title: "fastp report".to_string(),
            threads: 3,
            simd_mode: "auto".to_string(),
            command_line: String::new(),
        }
    }
}

impl Options {
    pub fn is_paired(&self) -> bool {
        !self.in2.is_empty() || self.interleaved_in
    }
}

pub enum CliAction {
    Run(Box<Options>),
    PrintVersion,
    PrintHelp,
}

pub fn print_help(prog: &str) {
    eprintln!(
        "usage: {} [options] ...
options:
  -i, --in1                            read1 input file name
  -o, --out1                           read1 output file name
  -I, --in2                            read2 input file name
  -O, --out2                           read2 output file name
      --unpaired1                      for PE input, read1 passed QC but read2 not
      --unpaired2                      for PE input, read2 passed QC but read1 not
      --overlapped_out                 output overlapped region if no mismatch
      --failed_out                     specify the file to store failed reads
  -m, --merge                          merge overlapped PE reads
      --merged_out                     file name to store merged output
      --include_unmerged               write unmerged/unpaired reads to merged_out
  -6, --phred64                        input uses phred64 scoring (converted to phred33)
  -z, --compression                    compression level for gzip output (1~9, default 4)
      --stdin                          input from STDIN
      --stdout                         stream passing reads to STDOUT
      --interleaved_in                 in1 is interleaved paired-end FASTQ
      --reads_to_process               number of reads/pairs to process (0 = all)
      --dont_overwrite                 do not overwrite existing output files
      --fix_mgi_id                     fix MGI FASTQ IDs
  -V, --verbose                        verbose progress logging
  -A, --disable_adapter_trimming       disable adapter trimming
  -a, --adapter_sequence               adapter sequence for read1 (default: auto)
      --adapter_sequence_r2            adapter sequence for read2 (PE only)
      --adapter_fasta                  FASTA file of adapter sequences to trim
      --detect_adapter_for_pe          enable adapter auto-detection for PE data
  -f, --trim_front1                    trim bases in front for read1 (default 0)
  -t, --trim_tail1                     trim bases in tail for read1 (default 0)
  -b, --max_len1                       max length for read1 (0 = unlimited)
  -F, --trim_front2                    trim bases in front for read2 (follows read1 if unset)
  -T, --trim_tail2                     trim bases in tail for read2 (follows read1 if unset)
  -B, --max_len2                       max length for read2 (follows read1 if unset)
  -D, --dedup                          enable deduplication
      --dont_eval_duplication          skip duplication rate evaluation
  -g, --trim_poly_g                    force polyG tail trimming
      --poly_g_min_len                 minimum length to detect polyG tail (default 10)
  -G, --disable_trim_poly_g            disable polyG tail trimming
  -x, --trim_poly_x                    enable polyX trimming in 3' ends
      --poly_x_min_len                 minimum length to detect polyX tail (default 10)
  -5, --cut_front                      sliding window quality trimming from 5' front
  -3, --cut_tail                       sliding window quality trimming from 3' tail
  -r, --cut_right                      sliding window quality trimming from 5' to 3'
  -W, --cut_window_size                shared sliding window size (default 4)
  -M, --cut_mean_quality               shared sliding window mean quality (default 20)
      --cut_front_window_size          window size for cut_front
      --cut_front_mean_quality         mean quality for cut_front
      --cut_tail_window_size           window size for cut_tail
      --cut_tail_mean_quality          mean quality for cut_tail
      --cut_right_window_size          window size for cut_right
      --cut_right_mean_quality         mean quality for cut_right
  -Q, --disable_quality_filtering      disable quality filtering
  -q, --qualified_quality_phred        qualified base quality threshold (default 15)
  -u, --unqualified_percent_limit      max percent of unqualified bases (default 40)
  -n, --n_base_limit                   max allowed N bases per read (default 5)
  -e, --average_qual                   minimum average read quality (default 0)
  -L, --disable_length_filtering       disable length filtering
  -l, --length_required                minimum read length (default 15)
      --length_limit                   maximum read length (0 = unlimited)
  -y, --low_complexity_filter          enable low complexity filter
  -Y, --complexity_threshold           low complexity threshold 0~100 (default 30)
  -c, --correction                     enable base correction in PE overlapped regions
      --overlap_len_require            minimum overlap length for PE analysis (default 30)
      --overlap_diff_limit             max mismatched bases in PE overlap (default 5)
      --overlap_diff_percent_limit     max mismatch percent in PE overlap (default 20)
  -j, --json                           JSON report file name (default fastp.json)
  -h, --html                           HTML report file name (default fastp.html)
  -R, --report_title                   report title (default \"fastp report\")
  -w, --thread                         worker thread count (default 3)
      --simd                           SIMD mode: auto, avx512, avx2, scalar (default auto)
  -v, --version                        print version
  -?, --help                           print this message",
        prog
    );
}

fn load_adapter_fasta(path: &str) -> Result<Vec<Vec<u8>>, String> {
    let f = File::open(path).map_err(|e| format!("Failed to open adapter_fasta '{}': {}", path, e))?;
    let reader = BufReader::new(f);
    let mut adapters = Vec::new();
    let mut cur = Vec::new();
    for line in reader.lines() {
        let line = line.map_err(|e| format!("Error reading adapter_fasta '{}': {}", path, e))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('>') {
            if !cur.is_empty() {
                adapters.push(std::mem::take(&mut cur));
            }
        } else {
            for &b in trimmed.as_bytes() {
                if !b.is_ascii_whitespace() {
                    cur.push(b.to_ascii_uppercase());
                }
            }
        }
    }
    if !cur.is_empty() {
        adapters.push(cur);
    }
    Ok(adapters)
}

pub fn parse_args(args: &[String]) -> Result<CliAction, String> {
    let mut opt = Options {
        command_line: args.join(" "),
        ..Default::default()
    };

    let mut cut_w_shared: Option<usize> = None;
    let mut cut_m_shared: Option<u8> = None;
    let mut cut_fw: Option<usize> = None;
    let mut cut_fm: Option<u8> = None;
    let mut cut_tw: Option<usize> = None;
    let mut cut_tm: Option<u8> = None;
    let mut cut_rw: Option<usize> = None;
    let mut cut_rm: Option<u8> = None;

    let mut set_f2 = false;
    let mut set_t2 = false;
    let mut set_b2 = false;
    let mut set_adapter_r2 = false;

    let mut i = 1;
    while i < args.len() {
        let raw = &args[i];
        if raw == "-?" || raw == "--help" {
            return Ok(CliAction::PrintHelp);
        }
        if raw == "-v" || raw == "--version" {
            return Ok(CliAction::PrintVersion);
        }

        // Split --flag=val
        let (flag, inline_val): (String, Option<String>) = if raw.starts_with("--") {
            if let Some(eq) = raw.find('=') {
                (raw[..eq].to_string(), Some(raw[eq + 1..].to_string()))
            } else {
                (raw.clone(), None)
            }
        } else if raw.starts_with('-') && raw.len() > 2 {
            // Check if short flag taking value with attached argument (e.g., -w4, -q20)
            let short = &raw[..2];
            let takes_val = matches!(
                short,
                "-i" | "-o"
                    | "-I"
                    | "-O"
                    | "-z"
                    | "-a"
                    | "-f"
                    | "-t"
                    | "-b"
                    | "-F"
                    | "-T"
                    | "-B"
                    | "-W"
                    | "-M"
                    | "-q"
                    | "-u"
                    | "-n"
                    | "-e"
                    | "-l"
                    | "-Y"
                    | "-P"
                    | "-j"
                    | "-h"
                    | "-R"
                    | "-w"
                    | "-s"
                    | "-S"
                    | "-d"
            );
            if takes_val {
                (short.to_string(), Some(raw[2..].to_string()))
            } else {
                (raw.clone(), None)
            }
        } else {
            (raw.clone(), None)
        };

        let next_val = |idx: &mut usize, inline: Option<String>, name: &str| -> Result<String, String> {
            if let Some(v) = inline {
                Ok(v)
            } else if *idx + 1 < args.len() {
                *idx += 1;
                Ok(args[*idx].clone())
            } else {
                Err(format!("Option '{}' requires an argument", name))
            }
        };

        match flag.as_str() {
            "-i" | "--in1" => opt.in1 = next_val(&mut i, inline_val, &flag)?,
            "-o" | "--out1" => opt.out1 = next_val(&mut i, inline_val, &flag)?,
            "-I" | "--in2" => opt.in2 = next_val(&mut i, inline_val, &flag)?,
            "-O" | "--out2" => opt.out2 = next_val(&mut i, inline_val, &flag)?,
            "--unpaired1" => opt.unpaired1 = next_val(&mut i, inline_val, &flag)?,
            "--unpaired2" => opt.unpaired2 = next_val(&mut i, inline_val, &flag)?,
            "--overlapped_out" => opt.overlapped_out = next_val(&mut i, inline_val, &flag)?,
            "--failed_out" => opt.failed_out = next_val(&mut i, inline_val, &flag)?,
            "-m" | "--merge" => opt.merge = true,
            "--merged_out" => opt.merged_out = next_val(&mut i, inline_val, &flag)?,
            "--include_unmerged" => opt.include_unmerged = true,
            "-6" | "--phred64" => opt.phred64 = true,
            "-z" | "--compression" => {
                let v = next_val(&mut i, inline_val, &flag)?;
                let lvl: u32 = v
                    .parse()
                    .map_err(|_| format!("Invalid compression level: {}", v))?;
                if !(1..=9).contains(&lvl) {
                    return Err("Compression level must be between 1 and 9".into());
                }
                opt.compression = lvl;
            }
            "--stdin" => opt.stdin = true,
            "--stdout" => opt.stdout = true,
            "--interleaved_in" => opt.interleaved_in = true,
            "--reads_to_process" => {
                let v = next_val(&mut i, inline_val, &flag)?;
                opt.reads_to_process = v
                    .parse()
                    .map_err(|_| format!("Invalid reads_to_process: {}", v))?;
            }
            "--dont_overwrite" => opt.dont_overwrite = true,
            "--fix_mgi_id" => opt.fix_mgi_id = true,
            "-V" | "--verbose" => opt.verbose = true,
            "-A" | "--disable_adapter_trimming" => opt.disable_adapter_trimming = true,
            "-a" | "--adapter_sequence" => {
                let v = next_val(&mut i, inline_val, &flag)?;
                if v.eq_ignore_ascii_case("auto") || v.is_empty() {
                    opt.adapter_sequence = None;
                } else {
                    opt.adapter_sequence = Some(v.to_ascii_uppercase());
                }
            }
            "--adapter_sequence_r2" => {
                set_adapter_r2 = true;
                let v = next_val(&mut i, inline_val, &flag)?;
                if v.eq_ignore_ascii_case("auto") || v.is_empty() {
                    opt.adapter_sequence_r2 = None;
                } else {
                    opt.adapter_sequence_r2 = Some(v.to_ascii_uppercase());
                }
            }
            "--adapter_fasta" => opt.adapter_fasta = next_val(&mut i, inline_val, &flag)?,
            "--detect_adapter_for_pe" => opt.detect_adapter_for_pe = true,
            "-f" | "--trim_front1" => {
                opt.trim_front1 = next_val(&mut i, inline_val, &flag)?
                    .parse()
                    .map_err(|_| "Invalid trim_front1".to_string())?;
            }
            "-t" | "--trim_tail1" => {
                opt.trim_tail1 = next_val(&mut i, inline_val, &flag)?
                    .parse()
                    .map_err(|_| "Invalid trim_tail1".to_string())?;
            }
            "-b" | "--max_len1" => {
                opt.max_len1 = next_val(&mut i, inline_val, &flag)?
                    .parse()
                    .map_err(|_| "Invalid max_len1".to_string())?;
            }
            "-F" | "--trim_front2" => {
                set_f2 = true;
                opt.trim_front2 = next_val(&mut i, inline_val, &flag)?
                    .parse()
                    .map_err(|_| "Invalid trim_front2".to_string())?;
            }
            "-T" | "--trim_tail2" => {
                set_t2 = true;
                opt.trim_tail2 = next_val(&mut i, inline_val, &flag)?
                    .parse()
                    .map_err(|_| "Invalid trim_tail2".to_string())?;
            }
            "-B" | "--max_len2" => {
                set_b2 = true;
                opt.max_len2 = next_val(&mut i, inline_val, &flag)?
                    .parse()
                    .map_err(|_| "Invalid max_len2".to_string())?;
            }
            "-D" | "--dedup" => opt.dedup = true,
            "--dup_calc_accuracy" => {
                let _ = next_val(&mut i, inline_val, &flag)?;
            }
            "--dont_eval_duplication" => opt.dont_eval_duplication = true,
            "-g" | "--trim_poly_g" => opt.force_trim_poly_g = true,
            "-G" | "--disable_trim_poly_g" => opt.disable_trim_poly_g = true,
            "--poly_g_min_len" => {
                opt.poly_g_min_len = next_val(&mut i, inline_val, &flag)?
                    .parse()
                    .map_err(|_| "Invalid poly_g_min_len".to_string())?;
            }
            "-x" | "--trim_poly_x" => opt.trim_poly_x = true,
            "--poly_x_min_len" => {
                opt.poly_x_min_len = next_val(&mut i, inline_val, &flag)?
                    .parse()
                    .map_err(|_| "Invalid poly_x_min_len".to_string())?;
            }
            "-5" | "--cut_front" | "--cut_by_quality5" => opt.cut_front = true,
            "-3" | "--cut_tail" | "--cut_by_quality3" => opt.cut_tail = true,
            "-r" | "--cut_right" | "--cut_by_quality_aggressive" => opt.cut_right = true,
            "-W" | "--cut_window_size" => {
                cut_w_shared = Some(
                    next_val(&mut i, inline_val, &flag)?
                        .parse()
                        .map_err(|_| "Invalid cut_window_size".to_string())?,
                );
            }
            "-M" | "--cut_mean_quality" => {
                cut_m_shared = Some(
                    next_val(&mut i, inline_val, &flag)?
                        .parse()
                        .map_err(|_| "Invalid cut_mean_quality".to_string())?,
                );
            }
            "--cut_front_window_size" => {
                cut_fw = Some(
                    next_val(&mut i, inline_val, &flag)?
                        .parse()
                        .map_err(|_| "Invalid cut_front_window_size".to_string())?,
                );
            }
            "--cut_front_mean_quality" => {
                cut_fm = Some(
                    next_val(&mut i, inline_val, &flag)?
                        .parse()
                        .map_err(|_| "Invalid cut_front_mean_quality".to_string())?,
                );
            }
            "--cut_tail_window_size" => {
                cut_tw = Some(
                    next_val(&mut i, inline_val, &flag)?
                        .parse()
                        .map_err(|_| "Invalid cut_tail_window_size".to_string())?,
                );
            }
            "--cut_tail_mean_quality" => {
                cut_tm = Some(
                    next_val(&mut i, inline_val, &flag)?
                        .parse()
                        .map_err(|_| "Invalid cut_tail_mean_quality".to_string())?,
                );
            }
            "--cut_right_window_size" => {
                cut_rw = Some(
                    next_val(&mut i, inline_val, &flag)?
                        .parse()
                        .map_err(|_| "Invalid cut_right_window_size".to_string())?,
                );
            }
            "--cut_right_mean_quality" => {
                cut_rm = Some(
                    next_val(&mut i, inline_val, &flag)?
                        .parse()
                        .map_err(|_| "Invalid cut_right_mean_quality".to_string())?,
                );
            }
            "-Q" | "--disable_quality_filtering" => opt.disable_quality_filtering = true,
            "-q" | "--qualified_quality_phred" => {
                opt.qualified_quality_phred = next_val(&mut i, inline_val, &flag)?
                    .parse()
                    .map_err(|_| "Invalid qualified_quality_phred".to_string())?;
            }
            "-u" | "--unqualified_percent_limit" => {
                opt.unqualified_percent_limit = next_val(&mut i, inline_val, &flag)?
                    .parse()
                    .map_err(|_| "Invalid unqualified_percent_limit".to_string())?;
            }
            "-n" | "--n_base_limit" => {
                opt.n_base_limit = next_val(&mut i, inline_val, &flag)?
                    .parse()
                    .map_err(|_| "Invalid n_base_limit".to_string())?;
            }
            "-e" | "--average_qual" => {
                opt.average_qual = next_val(&mut i, inline_val, &flag)?
                    .parse()
                    .map_err(|_| "Invalid average_qual".to_string())?;
            }
            "-L" | "--disable_length_filtering" => opt.disable_length_filtering = true,
            "-l" | "--length_required" => {
                opt.length_required = next_val(&mut i, inline_val, &flag)?
                    .parse()
                    .map_err(|_| "Invalid length_required".to_string())?;
            }
            "--length_limit" => {
                opt.length_limit = next_val(&mut i, inline_val, &flag)?
                    .parse()
                    .map_err(|_| "Invalid length_limit".to_string())?;
            }
            "-y" | "--low_complexity_filter" => opt.low_complexity_filter = true,
            "-Y" | "--complexity_threshold" => {
                opt.complexity_threshold = next_val(&mut i, inline_val, &flag)?
                    .parse()
                    .map_err(|_| "Invalid complexity_threshold".to_string())?;
            }
            "-c" | "--correction" => opt.correction = true,
            "--overlap_len_require" => {
                opt.overlap_len_require = next_val(&mut i, inline_val, &flag)?
                    .parse()
                    .map_err(|_| "Invalid overlap_len_require".to_string())?;
            }
            "--overlap_diff_limit" => {
                opt.overlap_diff_limit = next_val(&mut i, inline_val, &flag)?
                    .parse()
                    .map_err(|_| "Invalid overlap_diff_limit".to_string())?;
            }
            "--overlap_diff_percent_limit" => {
                opt.overlap_diff_percent_limit = next_val(&mut i, inline_val, &flag)?
                    .parse()
                    .map_err(|_| "Invalid overlap_diff_percent_limit".to_string())?;
            }
            "-U" | "--umi" => opt.umi = true,
            "--umi_loc" => opt.umi_loc = next_val(&mut i, inline_val, &flag)?,
            "--umi_len" => {
                opt.umi_len = next_val(&mut i, inline_val, &flag)?
                    .parse()
                    .map_err(|_| "Invalid umi_len".to_string())?;
            }
            "--umi_prefix" => opt.umi_prefix = next_val(&mut i, inline_val, &flag)?,
            "--umi_skip" => {
                opt.umi_skip = next_val(&mut i, inline_val, &flag)?
                    .parse()
                    .map_err(|_| "Invalid umi_skip".to_string())?;
            }
            "-p" | "--overrepresentation_analysis" => {}
            "-P" | "--overrepresentation_sampling" => {
                let _ = next_val(&mut i, inline_val, &flag)?;
            }
            "-j" | "--json" => opt.json_file = next_val(&mut i, inline_val, &flag)?,
            "-h" | "--html" => opt.html_file = next_val(&mut i, inline_val, &flag)?,
            "-R" | "--report_title" => opt.report_title = next_val(&mut i, inline_val, &flag)?,
            "-w" | "--thread" => {
                let t: usize = next_val(&mut i, inline_val, &flag)?
                    .parse()
                    .map_err(|_| "Invalid thread count".to_string())?;
                opt.threads = t.max(1);
            }
            "--simd" => {
                let m = next_val(&mut i, inline_val, &flag)?.to_ascii_lowercase();
                if !matches!(m.as_str(), "auto" | "avx512" | "avx2" | "scalar") {
                    return Err(format!(
                        "Invalid --simd mode '{}' (expected auto, avx512, avx2, or scalar)",
                        m
                    ));
                }
                opt.simd_mode = m;
            }
            "--discard_unmerged" => {}
            _ => {
                return Err(format!("Unknown option: {}", raw));
            }
        }
        i += 1;
    }

    // Apply shared window / mean quality defaults
    let sw = cut_w_shared.unwrap_or(4);
    let sm = cut_m_shared.unwrap_or(20);
    opt.cut_front_window_size = cut_fw.unwrap_or(sw).max(1);
    opt.cut_front_mean_quality = cut_fm.unwrap_or(sm);
    opt.cut_tail_window_size = cut_tw.unwrap_or(sw).max(1);
    opt.cut_tail_mean_quality = cut_tm.unwrap_or(sm);
    opt.cut_right_window_size = cut_rw.unwrap_or(sw).max(1);
    opt.cut_right_mean_quality = cut_rm.unwrap_or(sm);

    // fastp 0.23.1: cut_right disables cut_tail
    if opt.cut_right && opt.cut_tail {
        opt.cut_tail = false;
    }

    // read2 trim settings follow read1 when not explicitly specified
    if !set_f2 {
        opt.trim_front2 = opt.trim_front1;
    }
    if !set_t2 {
        opt.trim_tail2 = opt.trim_tail1;
    }
    if !set_b2 {
        opt.max_len2 = opt.max_len1;
    }
    if !set_adapter_r2 && opt.adapter_sequence.is_some() {
        opt.adapter_sequence_r2 = opt.adapter_sequence.clone();
    }

    // If unpaired1 is set and unpaired2 is not, fastp defaults unpaired2 = unpaired1
    if !opt.unpaired1.is_empty() && opt.unpaired2.is_empty() {
        opt.unpaired2 = opt.unpaired1.clone();
    }

    // Validate inputs
    if !opt.stdin && opt.in1.is_empty() {
        return Err("Input file (--in1 / -i) or --stdin is required".into());
    }
    if opt.merge && !opt.is_paired() {
        return Err("--merge requires paired-end input (--in2 / -I or --interleaved_in)".into());
    }
    if opt.dont_overwrite {
        for p in [
            &opt.out1,
            &opt.out2,
            &opt.merged_out,
            &opt.unpaired1,
            &opt.unpaired2,
            &opt.failed_out,
        ] {
            if !p.is_empty() && Path::new(p).exists() {
                return Err(format!("Output file '{}' already exists (--dont_overwrite)", p));
            }
        }
    }

    if !opt.adapter_fasta.is_empty() {
        opt.fasta_adapters = load_adapter_fasta(&opt.adapter_fasta)?;
    }

    Ok(CliAction::Run(Box::new(opt)))
}
