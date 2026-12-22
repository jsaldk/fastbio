//! Drop-in CLI parser compatible with Infernal 1.1.2 `cmsearch` and `cmscan`.

use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunMode {
    CmSearch,
    CmScan,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CutoffMode {
    EValue(f64),
    BitScore(f32),
    Ga,
    Nc,
    Tc,
}

#[derive(Debug, Clone)]
pub struct CliConfig {
    pub mode: RunMode,
    pub cm_path: PathBuf,
    pub seq_path: PathBuf,
    pub output_path: Option<PathBuf>,
    pub tblout_path: Option<PathBuf>,
    pub tbl_fmt: u8, // 1 or 2
    pub acc: bool,
    pub noali: bool,
    pub notextw: bool,
    pub textw: usize,
    pub glocal: bool,
    pub z_mb: Option<f64>,
    pub fz_mb: Option<f64>,
    pub cutoff: CutoffMode,
    pub inc_e: f64,
    pub inc_t: Option<f32>,
    pub rfam: bool,
    pub mid: bool,
    pub fmid: f64,
    pub nohmm: bool,
    pub max: bool,
    pub hmmonly: bool,
    pub notrunc: bool,
    pub nonull3: bool,
    pub cyk: bool,
    pub toponly: bool,
    pub bottomonly: bool,
    pub cpu: usize,
    pub device: String,
    pub verbose: bool,
    pub show_help: bool,
    pub show_version: bool,
    pub show_info: bool,
    pub raw_cmdline: String,
}

impl CliConfig {
    pub fn default_for(mode: RunMode) -> Self {
        let default_cpus = std::thread::available_parallelism()
            .map(|n| n.get().min(16))
            .unwrap_or(1);
        Self {
            mode,
            cm_path: PathBuf::new(),
            seq_path: PathBuf::new(),
            output_path: None,
            tblout_path: None,
            tbl_fmt: 1,
            acc: false,
            noali: false,
            notextw: false,
            textw: 120,
            glocal: false,
            z_mb: None,
            fz_mb: None,
            cutoff: CutoffMode::EValue(10.0),
            inc_e: 0.01,
            inc_t: None,
            rfam: false,
            mid: false,
            fmid: 0.02,
            nohmm: false,
            max: false,
            hmmonly: false,
            notrunc: false,
            nonull3: false,
            cyk: false,
            toponly: false,
            bottomonly: false,
            cpu: default_cpus,
            device: "auto".to_string(),
            verbose: false,
            show_help: false,
            show_version: false,
            show_info: false,
            raw_cmdline: String::new(),
        }
    }
}

pub fn parse_args(forced_mode: Option<RunMode>, args: &[String]) -> Result<CliConfig, String> {
    let raw_cmdline = args.join(" ");
    let mut idx = 1usize;

    let mode = if let Some(m) = forced_mode {
        m
    } else {
        let prog = args
            .first()
            .map(|s| s.as_str())
            .unwrap_or("infernal-fast");
        let base = std::path::Path::new(prog)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(prog);
        if base.starts_with("cmscan") {
            RunMode::CmScan
        } else if base.starts_with("cmsearch") {
            RunMode::CmSearch
        } else if idx < args.len() && args[idx] == "cmscan" {
            idx += 1;
            RunMode::CmScan
        } else if idx < args.len() && args[idx] == "cmsearch" {
            idx += 1;
            RunMode::CmSearch
        } else {
            RunMode::CmSearch
        }
    };

    let mut cfg = CliConfig::default_for(mode);
    cfg.raw_cmdline = raw_cmdline;
    let mut positional: Vec<String> = Vec::new();

    while idx < args.len() {
        let a = args[idx].as_str();
        match a {
            "-h" | "--help" => {
                cfg.show_help = true;
                return Ok(cfg);
            }
            "--version" | "-V" => {
                cfg.show_version = true;
                return Ok(cfg);
            }
            "--info" => {
                cfg.show_info = true;
                return Ok(cfg);
            }
            "-g" => cfg.glocal = true,
            "--acc" => cfg.acc = true,
            "--noali" => cfg.noali = true,
            "--notextw" => cfg.notextw = true,
            "--verbose" => cfg.verbose = true,
            "--cut_ga" => cfg.cutoff = CutoffMode::Ga,
            "--cut_nc" => cfg.cutoff = CutoffMode::Nc,
            "--cut_tc" => cfg.cutoff = CutoffMode::Tc,
            "--rfam" => cfg.rfam = true,
            "--default" => {
                cfg.rfam = false;
                cfg.mid = false;
                cfg.nohmm = false;
                cfg.max = false;
            }
            "--mid" => cfg.mid = true,
            "--nohmm" => cfg.nohmm = true,
            "--max" => cfg.max = true,
            "--hmmonly" => cfg.hmmonly = true,
            "--notrunc" => cfg.notrunc = true,
            "--anytrunc" => {}
            "--nonull3" => cfg.nonull3 = true,
            "--cyk" => cfg.cyk = true,
            "--acyk" => {}
            "--toponly" => cfg.toponly = true,
            "--bottomonly" => cfg.bottomonly = true,
            "--oskip" | "--oclan" => {}
            "-o" => {
                idx += 1;
                let v = args.get(idx).ok_or("-o requires an argument")?;
                cfg.output_path = Some(PathBuf::from(v));
            }
            "--tblout" => {
                idx += 1;
                let v = args.get(idx).ok_or("--tblout requires an argument")?;
                cfg.tblout_path = Some(PathBuf::from(v));
            }
            "--fmt" => {
                idx += 1;
                let v = args.get(idx).ok_or("--fmt requires an argument")?;
                let n: u8 = v.parse().map_err(|_| format!("invalid --fmt: {}", v))?;
                if n != 1 && n != 2 {
                    return Err(format!("--fmt must be 1 or 2, got {}", n));
                }
                cfg.tbl_fmt = n;
            }
            "--textw" => {
                idx += 1;
                let v = args.get(idx).ok_or("--textw requires an argument")?;
                cfg.textw = v.parse().map_err(|_| format!("invalid --textw: {}", v))?;
            }
            "-Z" => {
                idx += 1;
                let v = args.get(idx).ok_or("-Z requires an argument")?;
                cfg.z_mb = Some(v.parse().map_err(|_| format!("invalid -Z: {}", v))?);
            }
            "--FZ" => {
                idx += 1;
                let v = args.get(idx).ok_or("--FZ requires an argument")?;
                cfg.fz_mb = Some(v.parse().map_err(|_| format!("invalid --FZ: {}", v))?);
            }
            "-E" => {
                idx += 1;
                let v = args.get(idx).ok_or("-E requires an argument")?;
                let e: f64 = v.parse().map_err(|_| format!("invalid -E: {}", v))?;
                cfg.cutoff = CutoffMode::EValue(e);
            }
            "-T" => {
                idx += 1;
                let v = args.get(idx).ok_or("-T requires an argument")?;
                let t: f32 = v.parse().map_err(|_| format!("invalid -T: {}", v))?;
                cfg.cutoff = CutoffMode::BitScore(t);
            }
            "--incE" => {
                idx += 1;
                let v = args.get(idx).ok_or("--incE requires an argument")?;
                cfg.inc_e = v.parse().map_err(|_| format!("invalid --incE: {}", v))?;
            }
            "--incT" => {
                idx += 1;
                let v = args.get(idx).ok_or("--incT requires an argument")?;
                cfg.inc_t = Some(v.parse().map_err(|_| format!("invalid --incT: {}", v))?);
            }
            "--Fmid" => {
                idx += 1;
                let v = args.get(idx).ok_or("--Fmid requires an argument")?;
                cfg.fmid = v.parse().map_err(|_| format!("invalid --Fmid: {}", v))?;
            }
            "--cpu" => {
                idx += 1;
                let v = args.get(idx).ok_or("--cpu requires an argument")?;
                let c: usize = v.parse().map_err(|_| format!("invalid --cpu: {}", v))?;
                cfg.cpu = c.max(1);
            }
            "--device" => {
                idx += 1;
                let v = args.get(idx).ok_or("--device requires an argument")?;
                if v != "auto" && v != "cpu" {
                    return Err(format!("unsupported --device '{}': expected auto|cpu", v));
                }
                cfg.device = v.clone();
            }
            "-A" | "--tformat" | "--qformat" | "--mxsize" | "--smxsize" | "--wcx" | "--clanin" => {
                // Consume optional parameter value for Infernal CLI compatibility
                idx += 1;
                if idx >= args.len() {
                    return Err(format!("{} requires an argument", a));
                }
            }
            s if s.starts_with('-') && s != "-" => {
                return Err(format!("unrecognized option: {}", s));
            }
            _ => positional.push(args[idx].clone()),
        }
        idx += 1;
    }

    if positional.len() != 2 {
        return Err(format!(
            "expected 2 positional arguments (<cmfile> <seqfile>), got {}",
            positional.len()
        ));
    }
    cfg.cm_path = PathBuf::from(&positional[0]);
    cfg.seq_path = PathBuf::from(&positional[1]);
    Ok(cfg)
}

pub fn help_text(mode: RunMode) -> String {
    let prog = match mode {
        RunMode::CmSearch => "cmsearch",
        RunMode::CmScan => "cmscan",
    };
    let usage = match mode {
        RunMode::CmSearch => "Usage: cmsearch [options] <cmfile> <seqdb>",
        RunMode::CmScan => "Usage: cmscan [options] <cmdb> <seqfile>",
    };
    format!(
        "# {} :: infernal-fast (clean-room Rust + C SIMD accelerator for Infernal 1.1.2)\n\
         # Algorithm: Nawrocki & Eddy, Bioinformatics 29:2933-2935 (2013)\n\
         # License: BSD-3-Clause\n\
         # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -\n\
         {}\n\n\
         Options:\n\
           -h, --help       : show this help\n\
           --version        : show version\n\
           --info           : show detected SIMD backend and runtime capabilities\n\
           -g               : configure CM for glocal alignment [default: local]\n\
           -Z <x>           : set search space size in Mb for E-value calculations\n\
           -o <f>           : direct main output to file <f>\n\
           --tblout <f>     : save parseable hit table to file <f>\n\
           --fmt <1|2>      : tabular output format (cmscan supports 1 or 2) [1]\n\
           --noali          : omit alignments from output\n\
           --notextw        : unlimit output line width\n\
           -E <x>           : report hits with E-value <= <x> [10.0]\n\
           -T <x>           : report hits with bit score >= <x>\n\
           --incE <x>       : inclusion E-value threshold [0.01]\n\
           --incT <x>       : inclusion bit score threshold\n\
           --cut_ga         : use CM GA gathering cutoffs\n\
           --cut_nc         : use CM NC noise cutoffs\n\
           --cut_tc         : use CM TC trusted cutoffs\n\
           --rfam           : set heuristic filters at Rfam-level (fast)\n\
           --mid            : skip SSV & Viterbi HMM filter stages\n\
           --nohmm          : skip HMM filter stages (use QDB CM only)\n\
           --max            : turn all heuristic filters off\n\
           --hmmonly        : report HMM filter hits only\n\
           --notrunc        : disable terminal truncated hit search\n\
           --nonull3        : disable NULL3 composition bias correction\n\
           --cyk            : use CM CYK instead of Inside for final scoring\n\
           --toponly        : search top strand only\n\
           --bottomonly     : search bottom strand only\n\
           --cpu <n>        : number of parallel CPU worker threads\n\
           --device auto|cpu: compute backend selection [auto]\n",
        prog, usage
    )
}
