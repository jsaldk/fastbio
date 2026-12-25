//! Command-line options, mirroring CD-HIT v4.8.1 `Options::SetOptions` / `Validate`.

use crate::cfmt::{c_atof, c_atoi, c_atoll, num_procs_allowed};
use crate::naa_stat::{NAA_STAT, NAA_STAT_START_PERCENT};

pub const MAX_SEQ: i64 = 655360;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Prog {
    Aa,
    Est,
    Aa2d,
    Est2d,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Device {
    Auto,
    Cuda,
    Cpu,
}

#[derive(Clone, Debug)]
pub struct Options {
    #[allow(dead_code)]
    pub prog: Prog,
    pub naa: i32,
    pub naa_top_limit: i32,
    pub max_memory: u64,
    pub min_length: i32,
    pub cluster_best: bool,
    pub global_identity: bool,
    pub band_width: i32,
    pub cluster_thd: f64,
    pub diff_cutoff: f64,
    pub diff_cutoff2: f64,
    pub diff_cutoff_aa: i32,
    pub diff_cutoff_aa2: i32,
    pub tolerance: i32,
    pub long_coverage: f64,
    pub long_control: i32,
    pub short_coverage: f64,
    pub short_control: i32,
    pub min_control: i32,
    pub long_unmatch_per: f64,
    pub short_unmatch_per: f64,
    pub unmatch_len: i32,
    pub print: i32,
    pub des_len: i32,
    pub option_r: i32,
    pub store_disk: bool,
    pub align_pos: i32,
    pub threads: usize,
    pub backup_file: bool,
    pub sort_output: i32,
    pub sort_outputf: i32,
    pub input: String,
    pub input2: String,
    pub output: String,
    pub is_est: bool,
    pub has2d: bool,
    // EST scoring overrides (raw, unscaled)
    pub gap: Option<i32>,
    pub gap_ext: Option<i32>,
    pub match_score: Option<i32>,
    pub mismatch_score: Option<i32>,
    pub mask: Vec<u8>,
    // cdhit-fast extensions
    pub device: Device,
    pub info: bool,
    pub version: bool,
    pub quiet: bool,
}

impl Options {
    pub fn new(prog: Prog) -> Options {
        let est = matches!(prog, Prog::Est | Prog::Est2d);
        Options {
            prog,
            naa: if est { 10 } else { 5 },
            naa_top_limit: if est { 12 } else { 5 },
            max_memory: 800_000_000,
            min_length: 10,
            cluster_best: false,
            global_identity: true,
            band_width: 20,
            cluster_thd: if est { 0.95 } else { 0.9 },
            diff_cutoff: 0.0,
            diff_cutoff2: 1.0,
            diff_cutoff_aa: 99999999,
            diff_cutoff_aa2: 0,
            tolerance: 2,
            long_coverage: 0.0,
            long_control: 99999999,
            short_coverage: 0.0,
            short_control: 99999999,
            min_control: 0,
            long_unmatch_per: 1.0,
            short_unmatch_per: 1.0,
            unmatch_len: 99999999,
            print: 0,
            des_len: 20,
            option_r: 1,
            store_disk: false,
            align_pos: 0,
            threads: 1,
            backup_file: false,
            sort_output: 0,
            sort_outputf: 0,
            input: String::new(),
            input2: String::new(),
            output: String::new(),
            is_est: est,
            has2d: matches!(prog, Prog::Aa2d | Prog::Est2d),
            gap: None,
            gap_ext: None,
            match_score: None,
            mismatch_score: None,
            mask: Vec::new(),
            device: std::env::var("CDHIT_FAST_DEVICE").ok().and_then(|v| parse_device(&v)).unwrap_or(Device::Auto),
            info: false,
            version: false,
            quiet: false,
        }
    }

    fn set_common(&mut self, flag: &str, value: &str) -> Result<bool, String> {
        let intval = c_atoi(value);
        match flag {
            "-i" => self.input = value.to_string(),
            "-o" => self.output = value.to_string(),
            "-M" => self.max_memory = (c_atoll(value) as u64).wrapping_mul(1_000_000),
            "-l" => self.min_length = intval,
            "-c" => self.cluster_thd = c_atof(value),
            "-b" => self.band_width = intval,
            "-n" => self.naa = intval,
            "-d" => self.des_len = intval,
            "-s" => self.diff_cutoff = c_atof(value),
            "-S" => self.diff_cutoff_aa = intval,
            "-B" => self.store_disk = intval != 0,
            "-ap" => self.align_pos = intval,
            "-p" => self.print = intval,
            "-g" => self.cluster_best = intval != 0,
            "-G" => self.global_identity = intval != 0,
            "-aL" => self.long_coverage = c_atof(value),
            "-AL" => self.long_control = intval,
            "-aS" => self.short_coverage = c_atof(value),
            "-AS" => self.short_control = intval,
            "-A" => self.min_control = intval,
            "-uL" => self.long_unmatch_per = c_atof(value),
            "-uS" => self.short_unmatch_per = c_atof(value),
            "-U" => self.unmatch_len = intval,
            "-tmp" => {}
            "-bak" => self.backup_file = intval != 0,
            "-sc" => self.sort_output = intval,
            "-sf" => self.sort_outputf = intval,
            "-T" => {
                let cpu = num_procs_allowed() as i32;
                let mut t = intval;
                if t > cpu {
                    t = cpu;
                } else if t < 0 {
                    t += cpu;
                    if t < 0 {
                        t = 0;
                    }
                }
                if t == 0 {
                    t = cpu;
                }
                self.threads = t.max(1) as usize;
            }
            "-D" | "-P" | "-j" | "-op" | "-cx" | "-cy" => {
                return Err(format!("option {} is not supported by cdhit-fast", flag));
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn set_option(&mut self, flag: &str, value: &str) -> Result<bool, String> {
        if self.set_common(flag, value)? {
            return Ok(true);
        }
        match flag {
            "-t" => {
                self.tolerance = c_atoi(value);
                return Ok(true);
            }
            "-F" => {
                if c_atoi(value) != 0 {
                    return Err("option -F (fragment mode) is not supported by cdhit-fast".into());
                }
                return Ok(true);
            }
            _ => {}
        }
        if self.has2d {
            match flag {
                "-i2" => {
                    self.input2 = value.to_string();
                    return Ok(true);
                }
                "-s2" => {
                    self.diff_cutoff2 = c_atof(value);
                    return Ok(true);
                }
                "-S2" => {
                    self.diff_cutoff_aa2 = c_atoi(value);
                    return Ok(true);
                }
                "-j2" => return Err("option -j2 is not supported by cdhit-fast".into()),
                _ => {}
            }
        }
        if self.is_est {
            match flag {
                "-r" => self.option_r = c_atoi(value),
                "-gap" => self.gap = Some(c_atoi(value)),
                "-gap-ext" => self.gap_ext = Some(c_atoi(value)),
                "-match" => self.match_score = Some(c_atoi(value)),
                "-mismatch" => self.mismatch_score = Some(c_atoi(value)),
                "-mask" => {
                    for ch in value.bytes() {
                        let c = ch.to_ascii_uppercase();
                        if c.is_ascii_uppercase() {
                            self.mask.push(c);
                        }
                    }
                }
                _ => return Ok(false),
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// Parse argv (without the program name). Returns Err(None) for a usage error.
    pub fn parse(&mut self, args: &[String]) -> Result<(), Option<String>> {
        let mut rest: Vec<&str> = Vec::new();
        let mut i = 0;
        while i < args.len() {
            let a = args[i].as_str();
            if let Some(v) = a.strip_prefix("--device=") {
                self.device = parse_device(v).ok_or_else(|| Some(format!("invalid --device {}", v)))?;
            } else if a == "--device" {
                let v = args.get(i + 1).ok_or(None)?;
                self.device = parse_device(v).ok_or_else(|| Some(format!("invalid --device {}", v)))?;
                i += 1;
            } else if a == "--info" {
                self.info = true;
            } else if a == "--version" || a == "-V" {
                self.version = true;
            } else if a == "--quiet" {
                self.quiet = true;
            } else {
                rest.push(a);
            }
            i += 1;
        }
        if (self.info || self.version) && rest.is_empty() {
            return Ok(());
        }
        let mut i = 0;
        while i + 1 < rest.len() {
            match self.set_option(rest[i], rest[i + 1]) {
                Ok(true) => {}
                Ok(false) => return Err(None),
                Err(e) => return Err(Some(e)),
            }
            i += 2;
        }
        if i < rest.len() {
            return Err(None);
        }
        Ok(())
    }

    /// Port of `Options::Validate`. Returns the fatal message on error; prints advisories.
    pub fn validate(&mut self) -> Result<(), String> {
        if self.is_est {
            if self.cluster_thd > 1.0 || self.cluster_thd < 0.8 {
                return Err("invalid clstr threshold, should >=0.8".into());
            }
        } else if self.cluster_thd > 1.0 || self.cluster_thd < 0.4 {
            return Err("invalid clstr".into());
        }
        if self.input.is_empty() {
            return Err("no input file".into());
        }
        if self.output.is_empty() {
            return Err("no output file".into());
        }
        if self.is_est && self.align_pos == 1 {
            self.option_r = 0;
        }
        if self.band_width < 1 {
            return Err("invalid band width".into());
        }
        if self.naa < 2 || self.naa > self.naa_top_limit {
            return Err("invalid word length".into());
        }
        if self.des_len < 0 {
            return Err("too short description, not enough to identify sequences".into());
        }
        if !self.is_est && (self.tolerance < 0 || self.tolerance > 5) {
            return Err("invalid tolerance".into());
        }
        if self.diff_cutoff < 0.0 || self.diff_cutoff > 1.0 {
            return Err("invalid value for -s".into());
        }
        if self.diff_cutoff_aa < 0 {
            return Err("invalid value for -S".into());
        }
        if self.has2d {
            if self.diff_cutoff2 < 0.0 || self.diff_cutoff2 > 1.0 {
                return Err("invalid value for -s2".into());
            }
            if self.diff_cutoff_aa2 < 0 {
                return Err("invalid value for -S2".into());
            }
        }
        if !self.global_identity {
            self.print = 1;
        }
        if self.short_coverage < self.long_coverage {
            self.short_coverage = self.long_coverage;
        }
        if self.short_control > self.long_control {
            self.short_control = self.long_control;
        }
        if !self.global_identity && self.short_coverage == 0.0 && self.min_control == 0 {
            return Err("You are using local identity, but no -aS -aL -A option".into());
        }
        let naa = self.naa;
        let msg = |a: i32, b: i32| println!("Your word length is {}, using {} may be faster!", a, b);
        if !self.is_est && self.tolerance != 0 {
            let clstr_idx = (self.cluster_thd * 100.0) as i32 - NAA_STAT_START_PERCENT;
            let tcutoff = NAA_STAT[(self.tolerance - 1) as usize][clstr_idx as usize][(5 - naa) as usize];
            if tcutoff < 5 {
                return Err("Too low cluster threshold for the word length.\n\
                            Increase the threshold or the tolerance, or decrease the word length."
                    .into());
            }
            let mut i = 5;
            while i > naa {
                if NAA_STAT[(self.tolerance - 1) as usize][clstr_idx as usize][(5 - i) as usize] > 10 {
                    msg(naa, i);
                    break;
                }
                i -= 1;
            }
        } else if self.is_est {
            let c = self.cluster_thd;
            if c > 0.9 && naa < 8 {
                msg(naa, 8)
            } else if c > 0.87 && naa < 5 {
                msg(naa, 5)
            } else if c > 0.80 && naa < 4 {
                msg(naa, 4)
            } else if c > 0.75 && naa < 3 {
                msg(naa, 3)
            }
        } else {
            let c = self.cluster_thd;
            if c > 0.85 && naa < 5 {
                msg(naa, 5)
            } else if c > 0.80 && naa < 4 {
                msg(naa, 4)
            } else if c > 0.75 && naa < 3 {
                msg(naa, 3)
            }
        }
        if (self.min_length + 1) < naa {
            return Err("Too short -l, redefine it".into());
        }
        Ok(())
    }
}

fn parse_device(v: &str) -> Option<Device> {
    match v {
        "auto" => Some(Device::Auto),
        "cuda" | "gpu" => Some(Device::Cuda),
        "cpu" => Some(Device::Cpu),
        _ => None,
    }
}

pub fn usage(prog: Prog, argv0: &str) -> String {
    let mut s = String::new();
    s.push_str("\t\t====== cdhit-fast (drop-in for CD-HIT version 4.8.1) ======\n\n");
    s.push_str(&format!("Usage: {} [Options] \n\nOptions\n\n", argv0));
    let two = matches!(prog, Prog::Aa2d | Prog::Est2d);
    let est = matches!(prog, Prog::Est | Prog::Est2d);
    let mut opt = |f: &str, t: &str| s.push_str(&format!("   {}\t{}\n", f, t));
    if two {
        opt("-i", "input filename for db1 in fasta format, required");
        opt("-i2", "input filename for db2 in fasta format, required");
    } else {
        opt("-i", "input filename in fasta format, required, can be in .gz format");
    }
    opt("-o", "output filename, required");
    opt("-c", if est { "sequence identity threshold, default 0.95" } else { "sequence identity threshold, default 0.9" });
    opt("-G", "use global sequence identity, default 1");
    opt("-b", "band_width of alignment, default 20");
    opt("-M", "memory limit (in MB) for the program, default 800; 0 for unlimitted;");
    opt("-T", "number of threads, default 1; with 0, all CPUs will be used");
    opt("-n", if est { "word_length, default 10" } else { "word_length, default 5" });
    opt("-l", "length of throw_away_sequences, default 10");
    if !est {
        opt("-t", "tolerance for redundance, default 2");
    }
    opt("-d", "length of description in .clstr file, default 20; 0 = up to first space");
    opt("-s", "length difference cutoff, default 0.0");
    opt("-S", "length difference cutoff in amino acid, default 999999");
    if two {
        opt("-s2", "length difference cutoff for db1, default 1.0");
        opt("-S2", "length difference cutoff, default 0");
    }
    opt("-aL", "alignment coverage for the longer sequence, default 0.0");
    opt("-AL", "alignment coverage control for the longer sequence, default 99999999");
    opt("-aS", "alignment coverage for the shorter sequence, default 0.0");
    opt("-AS", "alignment coverage control for the shorter sequence, default 99999999");
    opt("-A", "minimal alignment coverage control for the both sequences, default 0");
    opt("-uL", "maximum unmatched percentage for the longer sequence, default 1.0");
    opt("-uS", "maximum unmatched percentage for the shorter sequence, default 1.0");
    opt("-U", "maximum unmatched length, default 99999999");
    opt("-B", "1 or 0, default 0 (accepted for upstream compatibility; sequences stay in RAM)");
    opt("-p", "1 or 0, default 0; if set to 1, print alignment overlap in .clstr file");
    opt("-g", "1 or 0, default 0; 1 = cluster into the most similar cluster");
    if est {
        opt("-ap", "1 or 0, default 0; when 1, only +/+ strand alignment is performed");
        opt("-r", "1 or 0, default 1, do both +/+ & +/- alignments");
        opt("-mask", "masking letters (e.g. -mask NX)");
        opt("-match", "matching score, default 2 (1 for T-U and N-N)");
        opt("-mismatch", "mismatching score, default -2");
        opt("-gap", "gap opening score, default -6");
        opt("-gap-ext", "gap extension score, default -1");
    }
    opt("-bak", "write backup cluster file (1 or 0, default 0)");
    if !two {
        opt("-sc", "sort clusters by size (number of sequences), default 0");
        opt("-sf", "sort fasta/fastq by cluster size, default 0 (paired-end only upstream)");
    }
    opt("--device", "auto|cuda|cpu, default auto (cdhit-fast)");
    opt("--info", "print build/CPU/GPU information (cdhit-fast)");
    opt("-h", "print this help");
    s.push_str("\n   Results are identical to CD-HIT 4.8.1 run with -T 1, for any -T.\n");
    s.push_str("   Please cite CD-HIT: Li & Godzik, Bioinformatics (2006) 22:1658-1659;\n");
    s.push_str("   Fu, Niu, Zhu, Wu & Li, Bioinformatics (2012) 28:3150-3152.\n\n");
    s
}
