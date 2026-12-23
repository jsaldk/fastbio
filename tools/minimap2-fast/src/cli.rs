//! Drop-in minimap2 CLI parser, presets, and fail-closed validation.

use crate::util::parse_si_u64;
use std::path::PathBuf;

pub const VERSION_STR: &str = "0.1.0 (minimap2-compatible)";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceMode {
    Auto,
    Cpu,
    Gpu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CsMode {
    None,
    Short,
    Long,
}

#[derive(Clone, Debug)]
pub struct Config {
    // Indexing options
    pub k: usize,
    pub w: usize,
    pub hpc: bool,
    pub dump_index: Option<PathBuf>,
    pub batch_index_bases: u64,

    // Mapping / chaining options
    pub occ_frac: f64,
    pub max_occ_override: Option<u32>,
    pub max_gap: i32,
    pub max_gap_ref: i32,
    pub max_frag_len: i32,
    pub bw: i32,
    pub bw_long: i32,
    pub min_cnt: i32,
    pub min_chain_score: i32,
    pub max_chain_iter: i32,
    pub pri_ratio: f64,
    pub mask_level: f64,
    pub best_n: usize,
    pub secondary: bool,
    pub sr_mode: bool,

    // Alignment scoring options
    pub match_a: i32,
    pub mismatch_b: i32,
    pub ambig: i32,
    pub o1: i32,
    pub e1: i32,
    pub o2: i32,
    pub e2: i32,
    pub zdrop: i32,
    pub zdrop_inv: i32,
    pub end_bonus: i32,
    pub min_dp_score: i32,

    // Output options
    pub out_sam: bool,
    pub out_cigar: bool,
    pub eqx: bool,
    pub md_tag: bool,
    pub cs_mode: CsMode,
    pub soft_clip_supp: bool,
    pub read_group: Option<String>,
    pub out_file: Option<PathBuf>,

    // Runtime options
    pub threads: usize,
    pub minibatch_bases: u64,
    pub device: DeviceMode,
    pub gpu_id: i32,
    pub preset: Option<String>,
    pub show_info: bool,

    // Positional inputs
    pub target: PathBuf,
    pub queries: Vec<PathBuf>,
    pub cmdline: String,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            k: 15,
            w: 10,
            hpc: false,
            dump_index: None,
            batch_index_bases: 4_000_000_000,

            occ_frac: 0.0002,
            max_occ_override: None,
            max_gap: 5000,
            max_gap_ref: 5000,
            max_frag_len: 800,
            bw: 500,
            bw_long: 20000,
            min_cnt: 3,
            min_chain_score: 40,
            max_chain_iter: 128,
            pri_ratio: 0.8,
            mask_level: 0.5,
            best_n: 5,
            secondary: true,
            sr_mode: false,

            match_a: 2,
            mismatch_b: 4,
            ambig: -1,
            o1: 4,
            e1: 2,
            o2: 24,
            e2: 1,
            zdrop: 400,
            zdrop_inv: 200,
            end_bonus: 5,
            min_dp_score: 80,

            out_sam: false,
            out_cigar: false,
            eqx: false,
            md_tag: false,
            cs_mode: CsMode::None,
            soft_clip_supp: false,
            read_group: None,
            out_file: None,

            threads: 3,
            minibatch_bases: 500_000_000,
            device: DeviceMode::Cpu,
            gpu_id: 0,
            preset: None,
            show_info: false,

            target: PathBuf::new(),
            queries: Vec::new(),
            cmdline: String::new(),
        }
    }
}

impl Config {
    pub fn apply_preset(&mut self, name: &str) -> Result<(), String> {
        match name {
            "map-ont" => {
                self.k = 15;
                self.w = 10;
                self.hpc = false;
                self.match_a = 2;
                self.mismatch_b = 4;
                self.o1 = 4;
                self.e1 = 2;
                self.o2 = 24;
                self.e2 = 1;
                self.zdrop = 400;
                self.zdrop_inv = 200;
                self.bw = 500;
                self.max_gap = 5000;
                self.max_gap_ref = 5000;
                self.min_cnt = 3;
                self.min_chain_score = 40;
                self.min_dp_score = 80;
                self.end_bonus = 5;
                self.sr_mode = false;
                self.max_chain_iter = 128;
            }
            "map-pb" => {
                self.k = 19;
                self.w = 10;
                self.hpc = true;
                self.match_a = 2;
                self.mismatch_b = 4;
                self.o1 = 4;
                self.e1 = 2;
                self.o2 = 24;
                self.e2 = 1;
                self.zdrop = 400;
                self.zdrop_inv = 200;
                self.bw = 500;
                self.max_gap = 5000;
                self.max_gap_ref = 5000;
                self.min_cnt = 3;
                self.min_chain_score = 40;
                self.min_dp_score = 80;
                self.end_bonus = 5;
                self.sr_mode = false;
                self.max_chain_iter = 128;
            }
            "map-hifi" => {
                self.k = 19;
                self.w = 19;
                self.hpc = false;
                self.match_a = 1;
                self.mismatch_b = 4;
                self.o1 = 6;
                self.e1 = 2;
                self.o2 = 26;
                self.e2 = 1;
                self.zdrop = 400;
                self.zdrop_inv = 200;
                self.bw = 500;
                self.max_gap = 10000;
                self.max_gap_ref = 10000;
                self.min_cnt = 3;
                self.min_chain_score = 40;
                self.min_dp_score = 200;
                self.end_bonus = 5;
                self.sr_mode = false;
                self.max_chain_iter = 128;
            }
            "sr" => {
                self.k = 21;
                self.w = 11;
                self.hpc = false;
                self.match_a = 2;
                self.mismatch_b = 8;
                self.o1 = 12;
                self.e1 = 2;
                self.o2 = 24;
                self.e2 = 1;
                self.zdrop = 100;
                self.zdrop_inv = 100;
                self.bw = 100;
                self.max_gap = 100;
                self.max_gap_ref = 100;
                self.max_frag_len = 800;
                self.min_cnt = 2;
                self.min_chain_score = 25;
                self.min_dp_score = 40;
                self.pri_ratio = 0.5;
                self.end_bonus = 10;
                self.sr_mode = true;
                self.max_chain_iter = 64;
            }
            "asm5" => {
                self.k = 19;
                self.w = 19;
                self.hpc = false;
                self.match_a = 1;
                self.mismatch_b = 19;
                self.o1 = 39;
                self.e1 = 3;
                self.o2 = 81;
                self.e2 = 1;
                self.zdrop = 200;
                self.zdrop_inv = 200;
                self.bw = 10000;
                self.max_gap = 10000;
                self.max_gap_ref = 10000;
                self.min_cnt = 3;
                self.min_chain_score = 200;
                self.min_dp_score = 200;
                self.end_bonus = 5;
                self.sr_mode = false;
                self.max_chain_iter = 128;
            }
            "asm10" => {
                self.k = 19;
                self.w = 19;
                self.hpc = false;
                self.match_a = 1;
                self.mismatch_b = 9;
                self.o1 = 16;
                self.e1 = 2;
                self.o2 = 41;
                self.e2 = 1;
                self.zdrop = 200;
                self.zdrop_inv = 200;
                self.bw = 10000;
                self.max_gap = 10000;
                self.max_gap_ref = 10000;
                self.min_cnt = 3;
                self.min_chain_score = 200;
                self.min_dp_score = 200;
                self.end_bonus = 5;
                self.sr_mode = false;
                self.max_chain_iter = 128;
            }
            "asm20" => {
                self.k = 19;
                self.w = 10;
                self.hpc = false;
                self.match_a = 1;
                self.mismatch_b = 4;
                self.o1 = 6;
                self.e1 = 2;
                self.o2 = 26;
                self.e2 = 1;
                self.zdrop = 200;
                self.zdrop_inv = 200;
                self.bw = 10000;
                self.max_gap = 10000;
                self.max_gap_ref = 10000;
                self.min_cnt = 3;
                self.min_chain_score = 200;
                self.min_dp_score = 200;
                self.end_bonus = 5;
                self.sr_mode = false;
                self.max_chain_iter = 128;
            }
            "splice" | "splice:hq" | "ava-pb" | "ava-ont" => {
                return Err(format!(
                    "[ERROR] preset '{}' is not supported in minimap2-fast v0.1.0 (supported: map-ont, map-pb, map-hifi, sr, asm5, asm10, asm20)",
                    name
                ));
            }
            _ => {
                return Err(format!(
                    "[ERROR] unknown preset '{}' (supported: map-ont, map-pb, map-hifi, sr, asm5, asm10, asm20)",
                    name
                ));
            }
        }
        self.preset = Some(name.to_string());
        Ok(())
    }
}

pub enum CliAction {
    Run(Config),
    Help,
    Version,
    Info(Config),
}

pub fn print_help() {
    eprintln!(
        "Usage: minimap2-fast [options] <target.fa>|<target.mmi> [query.fa] [...]
Options:
  Indexing:
    -H               use homopolymer-compressed k-mer (preferable for PacBio)
    -k INT           k-mer size (4..28) [15]
    -w INT           minimizer window size [10]
    -I NUM           split index for every ~NUM input bases [4G]
    -d FILE          dump binary .mmi index to FILE []
  Mapping:
    -f FLOAT         filter out top FLOAT fraction of repetitive minimizers [0.0002]
    -g NUM           stop chain elongation if no minimizers in INT-bp [5000]
    -F NUM           max fragment length (effective with -x sr) [800]
    -r NUM           bandwidth used in chaining and DP-based alignment [500]
    -n INT           minimal number of minimizers on a chain [3]
    -m INT           minimal chaining score [40]
    -p FLOAT         min secondary-to-primary score ratio [0.8]
    -N INT           retain at most INT secondary alignments [5]
    --secondary=STR  whether to output secondary alignments (yes|no) [yes]
  Alignment:
    -A INT           matching score [2]
    -B INT           mismatch penalty [4]
    -O INT[,INT]     gap open penalty [4,24]
    -E INT[,INT]     gap extension penalty [2,1]
    -z INT[,INT]     Z-drop score and inversion Z-drop score [400,200]
    -s INT           minimal peak DP alignment score [80]
  Input/Output:
    -a               output in SAM format (PAF by default)
    -o FILE          output alignments to FILE [stdout]
    -R STR           SAM read group line (e.g. '@RG\\tID:foo\\tSM:bar') []
    -c               output CIGAR in PAF
    --cs[=STR]       output the cs tag ('short' or 'long') [none]
    --MD             output the MD tag in SAM
    --eqx            write =/X CIGAR operators
    -Y               use soft clipping for supplementary alignments
    -t INT           number of threads [3]
    -K NUM           minibatch size for mapping [500M]
  Preset:
    -x STR           preset (applied before other options):
                     map-ont, map-pb, map-hifi, sr, asm5, asm10, asm20
  Acceleration:
    --device STR     compute backend: cpu|gpu|auto [cpu]
    --gpu INT        CUDA device index [0]
    --info           print CPU SIMD ISA and CUDA runtime capabilities
    --version        show version number
    -h, --help       show this help message"
    );
}

fn parse_pair_i32(s: &str, opt: &str) -> Result<(i32, Option<i32>), String> {
    if let Some((a, b)) = s.split_once(',') {
        let v1: i32 = a
            .parse()
            .map_err(|_| format!("[ERROR] invalid integer '{}' for {}", a, opt))?;
        let v2: i32 = b
            .parse()
            .map_err(|_| format!("[ERROR] invalid integer '{}' for {}", b, opt))?;
        Ok((v1, Some(v2)))
    } else {
        let v1: i32 = s
            .parse()
            .map_err(|_| format!("[ERROR] invalid integer '{}' for {}", s, opt))?;
        Ok((v1, None))
    }
}

pub fn parse_args(args: &[String]) -> Result<CliAction, String> {
    if args.len() <= 1 {
        return Ok(CliAction::Help);
    }

    let mut cfg = Config::default();
    cfg.cmdline = args.join(" ");

    // Pass 1: find -x preset (minimap2 always applies -x before other flags), -h/--help, --version
    let mut i = 1usize;
    let mut preset_val: Option<String> = None;
    while i < args.len() {
        let a = &args[i];
        if a == "--" {
            break;
        }
        if a == "-h" || a == "--help" {
            return Ok(CliAction::Help);
        }
        if a == "--version" {
            return Ok(CliAction::Version);
        }
        if a == "-x" {
            if i + 1 >= args.len() {
                return Err("[ERROR] -x requires a preset name".into());
            }
            preset_val = Some(args[i + 1].clone());
            i += 2;
            continue;
        } else if let Some(rest) = a.strip_prefix("-x") {
            if !rest.is_empty() {
                preset_val = Some(rest.to_string());
                i += 1;
                continue;
            }
        }
        i += 1;
    }

    if let Some(p) = preset_val {
        cfg.apply_preset(&p)?;
    }

    // Pass 2: parse all options and positional arguments
    let mut pos_args: Vec<String> = Vec::new();
    let mut i = 1usize;
    let mut after_dd = false;

    while i < args.len() {
        let a = &args[i];
        if after_dd {
            pos_args.push(a.clone());
            i += 1;
            continue;
        }
        if a == "--" {
            after_dd = true;
            i += 1;
            continue;
        }
        if !a.starts_with('-') || a == "-" {
            pos_args.push(a.clone());
            i += 1;
            continue;
        }

        // Long options
        if a.starts_with("--") {
            if a == "--info" {
                cfg.show_info = true;
            } else if a == "--eqx" {
                cfg.eqx = true;
            } else if a == "--MD" {
                cfg.md_tag = true;
            } else if a == "--cs" {
                cfg.cs_mode = CsMode::Short;
            } else if let Some(v) = a.strip_prefix("--cs=") {
                cfg.cs_mode = match v {
                    "short" => CsMode::Short,
                    "long" => CsMode::Long,
                    "none" => CsMode::None,
                    _ => return Err(format!("[ERROR] invalid --cs mode '{}'", v)),
                };
            } else if let Some(v) = a.strip_prefix("--secondary=") {
                cfg.secondary = match v {
                    "yes" | "true" | "1" => true,
                    "no" | "false" | "0" => false,
                    _ => return Err(format!("[ERROR] invalid --secondary value '{}'", v)),
                };
            } else if a == "--device" {
                if i + 1 >= args.len() {
                    return Err("[ERROR] --device requires auto|cpu|gpu".into());
                }
                i += 1;
                cfg.device = parse_device(&args[i])?;
            } else if let Some(v) = a.strip_prefix("--device=") {
                cfg.device = parse_device(v)?;
            } else if a == "--gpu" {
                if i + 1 >= args.len() {
                    return Err("[ERROR] --gpu requires an integer device index".into());
                }
                i += 1;
                cfg.gpu_id = args[i]
                    .parse()
                    .map_err(|_| format!("[ERROR] invalid --gpu index '{}'", args[i]))?;
            } else if let Some(v) = a.strip_prefix("--gpu=") {
                cfg.gpu_id = v
                    .parse()
                    .map_err(|_| format!("[ERROR] invalid --gpu index '{}'", v))?;
            } else if a == "--sr" {
                cfg.sr_mode = true;
            } else if a == "--frag=yes" {
                cfg.sr_mode = true;
            } else if a == "--frag=no" {
                cfg.sr_mode = false;
            } else {
                return Err(format!("[ERROR] unsupported option '{}'", a));
            }
            i += 1;
            continue;
        }

        // Short options (supports bundled flags like -ac, or attached value like -t16, -xmap-ont)
        let bytes = a.as_bytes();
        let mut j = 1usize;
        while j < bytes.len() {
            let ch = bytes[j] as char;
            let take_val = |args: &[String], i: &mut usize, j: usize, a: &str| -> Result<String, String> {
                if j + 1 < a.len() {
                    Ok(a[j + 1..].to_string())
                } else if *i + 1 < args.len() {
                    *i += 1;
                    Ok(args[*i].clone())
                } else {
                    Err(format!("[ERROR] option -{} requires an argument", ch))
                }
            };
            match ch {
                'H' => {
                    cfg.hpc = true;
                    j += 1;
                }
                'a' => {
                    cfg.out_sam = true;
                    j += 1;
                }
                'c' => {
                    cfg.out_cigar = true;
                    j += 1;
                }
                'Y' => {
                    cfg.soft_clip_supp = true;
                    j += 1;
                }
                'L' => {
                    j += 1;
                }
                'x' => {
                    let _ = take_val(args, &mut i, j, a)?;
                    break;
                }
                'k' => {
                    let v = take_val(args, &mut i, j, a)?;
                    cfg.k = v
                        .parse()
                        .map_err(|_| format!("[ERROR] invalid -k '{}'", v))?;
                    if cfg.k < 4 || cfg.k > 28 {
                        return Err(format!("[ERROR] -k {} out of range [4, 28]", cfg.k));
                    }
                    break;
                }
                'w' => {
                    let v = take_val(args, &mut i, j, a)?;
                    cfg.w = v
                        .parse()
                        .map_err(|_| format!("[ERROR] invalid -w '{}'", v))?;
                    if cfg.w < 1 || cfg.w > 256 {
                        return Err(format!("[ERROR] -w {} out of range [1, 256]", cfg.w));
                    }
                    break;
                }
                'I' => {
                    let v = take_val(args, &mut i, j, a)?;
                    cfg.batch_index_bases = parse_si_u64(&v)?;
                    break;
                }
                'K' => {
                    let v = take_val(args, &mut i, j, a)?;
                    cfg.minibatch_bases = parse_si_u64(&v)?;
                    break;
                }
                'd' => {
                    let v = take_val(args, &mut i, j, a)?;
                    cfg.dump_index = Some(PathBuf::from(v));
                    break;
                }
                'o' => {
                    let v = take_val(args, &mut i, j, a)?;
                    cfg.out_file = Some(PathBuf::from(v));
                    break;
                }
                'R' => {
                    let v = take_val(args, &mut i, j, a)?;
                    cfg.read_group = Some(v);
                    break;
                }
                't' => {
                    let v = take_val(args, &mut i, j, a)?;
                    cfg.threads = v
                        .parse()
                        .map_err(|_| format!("[ERROR] invalid -t '{}'", v))?;
                    if cfg.threads == 0 {
                        return Err("[ERROR] -t must be >= 1".into());
                    }
                    break;
                }
                'f' => {
                    let v = take_val(args, &mut i, j, a)?;
                    let fv: f64 = v
                        .parse()
                        .map_err(|_| format!("[ERROR] invalid -f '{}'", v))?;
                    if !fv.is_finite() || fv < 0.0 {
                        return Err(format!("[ERROR] invalid -f '{}'", v));
                    }
                    if fv >= 1.0 {
                        cfg.max_occ_override = Some(fv.round() as u32);
                    } else {
                        cfg.occ_frac = fv;
                        cfg.max_occ_override = None;
                    }
                    break;
                }
                'g' => {
                    let v = take_val(args, &mut i, j, a)?;
                    cfg.max_gap = parse_si_u64(&v)? as i32;
                    cfg.max_gap_ref = cfg.max_gap;
                    break;
                }
                'F' => {
                    let v = take_val(args, &mut i, j, a)?;
                    cfg.max_frag_len = parse_si_u64(&v)? as i32;
                    break;
                }
                'r' => {
                    let v = take_val(args, &mut i, j, a)?;
                    if let Some((b1, b2)) = v.split_once(',') {
                        cfg.bw = parse_si_u64(b1)? as i32;
                        cfg.bw_long = parse_si_u64(b2)? as i32;
                    } else {
                        cfg.bw = parse_si_u64(&v)? as i32;
                    }
                    break;
                }
                'n' => {
                    let v = take_val(args, &mut i, j, a)?;
                    cfg.min_cnt = v
                        .parse()
                        .map_err(|_| format!("[ERROR] invalid -n '{}'", v))?;
                    break;
                }
                'm' => {
                    let v = take_val(args, &mut i, j, a)?;
                    cfg.min_chain_score = v
                        .parse()
                        .map_err(|_| format!("[ERROR] invalid -m '{}'", v))?;
                    break;
                }
                'p' => {
                    let v = take_val(args, &mut i, j, a)?;
                    cfg.pri_ratio = v
                        .parse()
                        .map_err(|_| format!("[ERROR] invalid -p '{}'", v))?;
                    break;
                }
                'N' => {
                    let v = take_val(args, &mut i, j, a)?;
                    cfg.best_n = v
                        .parse()
                        .map_err(|_| format!("[ERROR] invalid -N '{}'", v))?;
                    break;
                }
                'A' => {
                    let v = take_val(args, &mut i, j, a)?;
                    cfg.match_a = v
                        .parse()
                        .map_err(|_| format!("[ERROR] invalid -A '{}'", v))?;
                    break;
                }
                'B' => {
                    let v = take_val(args, &mut i, j, a)?;
                    cfg.mismatch_b = v
                        .parse()
                        .map_err(|_| format!("[ERROR] invalid -B '{}'", v))?;
                    break;
                }
                'O' => {
                    let v = take_val(args, &mut i, j, a)?;
                    let (v1, v2) = parse_pair_i32(&v, "-O")?;
                    cfg.o1 = v1;
                    if let Some(x) = v2 {
                        cfg.o2 = x;
                    }
                    break;
                }
                'E' => {
                    let v = take_val(args, &mut i, j, a)?;
                    let (v1, v2) = parse_pair_i32(&v, "-E")?;
                    cfg.e1 = v1;
                    if let Some(x) = v2 {
                        cfg.e2 = x;
                    }
                    break;
                }
                'z' => {
                    let v = take_val(args, &mut i, j, a)?;
                    let (v1, v2) = parse_pair_i32(&v, "-z")?;
                    cfg.zdrop = v1;
                    if let Some(x) = v2 {
                        cfg.zdrop_inv = x;
                    }
                    break;
                }
                's' => {
                    let v = take_val(args, &mut i, j, a)?;
                    cfg.min_dp_score = v
                        .parse()
                        .map_err(|_| format!("[ERROR] invalid -s '{}'", v))?;
                    break;
                }
                'G' => {
                    let _ = take_val(args, &mut i, j, a)?;
                    return Err("[ERROR] -G (spliced intron length) is not supported in minimap2-fast v0.1.0".into());
                }
                'u' => {
                    let v = take_val(args, &mut i, j, a)?;
                    if v != "n" {
                        return Err(format!("[ERROR] -u {} (spliced strand) is not supported in minimap2-fast v0.1.0", v));
                    }
                    break;
                }
                _ => {
                    return Err(format!("[ERROR] unrecognized option '-{}'", ch));
                }
            }
        }
        i += 1;
    }

    if cfg.show_info {
        return Ok(CliAction::Info(cfg));
    }

    if pos_args.is_empty() {
        return Err("[ERROR] missing <target.fa>|<target.mmi> argument".into());
    }
    cfg.target = PathBuf::from(&pos_args[0]);
    for q in &pos_args[1..] {
        cfg.queries.push(PathBuf::from(q));
    }

    if cfg.queries.is_empty() && cfg.dump_index.is_none() {
        return Err("[ERROR] no query files provided and -d <index.mmi> not specified".into());
    }

    Ok(CliAction::Run(cfg))
}

fn parse_device(s: &str) -> Result<DeviceMode, String> {
    match s {
        "auto" => Ok(DeviceMode::Auto),
        "cpu" => Ok(DeviceMode::Cpu),
        "gpu" | "cuda" => Ok(DeviceMode::Gpu),
        _ => Err(format!(
            "[ERROR] invalid --device '{}' (expected auto|cpu|gpu)",
            s
        )),
    }
}
