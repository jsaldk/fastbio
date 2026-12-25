//! Command-line front end for `phmmer` and `jackhmmer` (100% HMMER 3.4 syntax + optional GPU control).
//!
//! Strict default: PURE CPU (`--device cpu`, 0 MiB VRAM, zero CUDA dlopen/init).
//! Opt-in GPU: `--device gpu` / `--device cuda` / `--gpu 1` (fail-closed if unavailable) or `--device auto`.

use crate::calibrate::CalibConfig;
use crate::driver::{self, RunOpts};
use crate::engine::Engine;
use crate::hmmbuild::{BuildConfig, EffNseqMode, PriorMode, WeightMode};
use crate::output::OptEcho;
use crate::pipeline::PliConfig;
use crate::scoremat::ScoreMatrix;
use std::io::{BufWriter, Write};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn die(msg: impl std::fmt::Display) -> ! {
    eprintln!("\nError: {msg}");
    std::process::exit(1);
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Device {
    Cpu,
    Gpu,
    Auto,
}

fn usage(prog: &str) -> String {
    format!("Usage: {prog} [-options] <seqfile> <seqdb>")
}

fn help(prog: &str) -> String {
    let is_jack = prog == "jackhmmer";
    let mut s = format!(
        "# {prog} :: jackhmmer-fast {VERSION} (HMMER 3.4 compatible; clean-room Rust/SIMD + optional CUDA)\n\
{u}\n\n\
Basic options:\n  -h     : show brief help on version and usage\n",
        u = usage(prog)
    );
    if is_jack {
        s.push_str("  -N <n> : set maximum number of iterations to <n>  [5]  (n>0)\n");
    }
    s.push_str(
        "\nOptions directing output:\n\
  -o <f>           : direct output to file <f>, not stdout\n\
  -A <f>           : save multiple alignment of hits to file <f>\n\
  --tblout <f>     : save parseable table of per-sequence hits to file <f>\n\
  --domtblout <f>  : save parseable table of per-domain hits to file <f>\n\
  --pfamtblout <f> : save table of hits and domains to file, in Pfam format <f>\n",
    );
    if is_jack {
        s.push_str(
            "  --chkhmm <f>     : save HMM checkpoints to files <f>-<iteration>.hmm\n\
  --chkali <f>     : save alignment checkpoints to files <f>-<iteration>.sto\n",
        );
    }
    s.push_str(
        "  --acc            : prefer accessions over names in output\n\
  --noali          : don't output alignments, so output is smaller\n\
  --notextw        : unlimit ASCII text output line width\n\
  --textw <n>      : set max width of ASCII text output lines  [120]  (n>=120)\n\n\
Options controlling scoring system:\n\
  --popen <x>   : gap open probability  [0.02]  (0<=x<0.5)\n\
  --pextend <x> : gap extend probability  [0.4]  (0<=x<1)\n\
  --mx <s>      : substitution score matrix choice  [BLOSUM62]\n\
  --mxfile <f>  : read substitution score matrix from file <f>\n\n\
Options controlling reporting thresholds:\n\
  -E <x>     : report sequences <= this E-value threshold in output  [10.0]  (x>0)\n\
  -T <x>     : report sequences >= this score threshold in output\n\
  --domE <x> : report domains <= this E-value threshold in output  [10.0]  (x>0)\n\
  --domT <x> : report domains >= this score cutoff in output\n\n\
Options controlling inclusion (significance) thresholds:\n\
  --incE <x>    : consider sequences <= this E-value threshold as significant\n\
  --incT <x>    : consider sequences >= this score threshold as significant\n\
  --incdomE <x> : consider domains <= this E-value threshold as significant\n\
  --incdomT <x> : consider domains >= this score threshold as significant\n\n\
Options controlling acceleration heuristics:\n\
  --max    : Turn all heuristic filters off (less speed, more power)\n\
  --F1 <x> : Stage 1 (MSV) threshold: promote hits w/ P <= F1  [0.02]\n\
  --F2 <x> : Stage 2 (Vit) threshold: promote hits w/ P <= F2  [1e-3]\n\
  --F3 <x> : Stage 3 (Fwd) threshold: promote hits w/ P <= F3  [1e-5]\n\
  --nobias : turn off composition bias filter\n",
    );
    if is_jack {
        s.push_str(
            "\nOptions controlling model construction after first iteration:\n\
  --fragthresh <x> : if L <= x*alen, tag sequence as a fragment  [0.5]\n\
  --symfrac <x>    : optional match column occupancy cutoff (overrides RF)\n\
  --wpb / --wgsc / --wblosum / --wnone : relative sequence weighting  [--wpb]\n\
  --wid <x>        : for --wblosum: set identity cutoff  [0.62]\n\
  --eent / --eentexp / --eclust / --enone / --eset <x> : effective seq #  [--eent]\n\
  --ere <x>        : relative entropy target/position  [0.59]\n\
  --esigma <x>     : minimum total relative entropy  [45.0]\n\
  --eid <x>        : for --eclust: identity cutoff  [0.62]\n\
  --pnone / --plaplace : prior strategy  [Dirichlet mixture]\n",
        );
    }
    s.push_str(
        "\nOptions controlling E value calibration:\n\
  --EmL <n> : length of sequences for MSV Gumbel mu fit  [200]\n\
  --EmN <n> : number of sequences for MSV Gumbel mu fit  [200]\n\
  --EvL <n> : length of sequences for Viterbi Gumbel mu fit  [200]\n\
  --EvN <n> : number of sequences for Viterbi Gumbel mu fit  [200]\n\
  --EfL <n> : length of sequences for Forward exp tail tau fit  [100]\n\
  --EfN <n> : number of sequences for Forward exp tail tau fit  [200]\n\
  --Eft <x> : tail mass for Forward exponential tail tau fit  [0.04]\n\n\
Other expert options:\n\
  --nonull2     : turn off biased composition score corrections\n\
  -Z <x>        : set # of comparisons done, for E-value calculation\n\
  --domZ <x>    : set # of significant seqs, for domain E-value calculation\n\
  --seed <n>    : set RNG seed to <n>  [42]\n\
  --qformat <s> : assert query <seqfile> format (fasta)\n\
  --tformat <s> : assert target <seqdb> format (fasta)\n\
  --cpu <n>     : number of parallel CPU workers (alias --threads)  [all available]\n\n\
jackhmmer-fast options:\n\
  --device <s>  : cpu|gpu|auto  [cpu] (pure CPU default, 0 VRAM)\n\
  --gpu <0|1>   : 0 = pure CPU [default], 1 = require CUDA GPU\n\
  --info        : print build, CPU ISA and GPU backend information and exit\n",
    );
    s
}

fn real_arg(opt: &str, v: &str, positive: bool) -> f64 {
    let x: f64 = v
        .trim()
        .parse()
        .unwrap_or_else(|_| die(format!("Option {opt} takes real number arg; got {v}")));
    if !x.is_finite() || (positive && !(x > 0.0)) {
        die(format!("Option {opt} takes real number arg; got {v}, which is out of range"));
    }
    x
}

fn real_range(opt: &str, v: &str, lo: f64, hi: f64, hi_open: bool) -> f64 {
    let x = real_arg(opt, v, false);
    let hi_ok = if hi_open { x < hi } else { x <= hi };
    if x < lo || !hi_ok {
        die(format!("Option {opt} value {v} out of range"));
    }
    x
}

fn int_arg(opt: &str, v: &str, min: i64) -> i64 {
    let x: i64 = v
        .trim()
        .parse()
        .unwrap_or_else(|_| die(format!("Option {opt} takes integer arg; got {v}")));
    if x < min {
        die(format!("Option {opt} takes integer arg; got {v}, which is not n>={min}"));
    }
    x
}

pub struct Parsed {
    pub prog: String,
    pub opts: OptEcho,
    pub pli: PliConfig,
    pub matrix: ScoreMatrix,
    pub popen: f32,
    pub pextend: f32,
    pub calib: CalibConfig,
    pub build: BuildConfig,
    pub max_iters: usize,
    pub threads: usize,
    pub device: Device,
    pub info: bool,
}

pub fn parse(prog: &str, argv0: &str, args: &[String]) -> Parsed {
    let is_jack = prog == "jackhmmer";
    let mut o = OptEcho { prog: prog.to_string(), argv0: argv0.to_string(), ..Default::default() };
    let mut device = Device::Cpu; // STRICT DEFAULT: pure CPU, 0 VRAM, zero CUDA init
    let mut info = false;
    let mut threads: Option<usize> = None;
    let mut popen = 0.02f32;
    let mut pextend = 0.4f32;
    let mut mx_name = "BLOSUM62".to_string();
    let mut mx_file: Option<String> = None;
    let mut max_iters = 5usize;
    let mut calib = CalibConfig::default();
    let mut build = BuildConfig::default();

    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        if a == "-" || !a.starts_with('-') || a.len() == 1 {
            o.args.push(a.clone());
            i += 1;
            continue;
        }
        if a == "--" {
            o.args.extend(args[i + 1..].iter().cloned());
            break;
        }
        let (name, inline) = match a.split_once('=') {
            Some((n, v)) if a.starts_with("--") => (n.to_string(), Some(v.to_string())),
            _ => (a.clone(), None),
        };
        let val = |i: &mut usize| -> String {
            if let Some(v) = &inline {
                return v.clone();
            }
            *i += 1;
            args.get(*i)
                .cloned()
                .unwrap_or_else(|| die(format!("Option {name} requires an argument\n\n{}", usage(prog))))
        };

        match name.as_str() {
            "-h" | "--help" => {
                print!("{}", help(prog));
                std::process::exit(0);
            }
            "--version" => {
                println!("jackhmmer-fast {VERSION} (HMMER 3.4 compatible phmmer/jackhmmer)");
                std::process::exit(0);
            }
            "--info" => info = true,
            "-N" if is_jack => {
                let v = val(&mut i);
                max_iters = int_arg("-N", &v, 1) as usize;
                o.n_iters = Some(v);
            }
            "-o" => o.o = Some(val(&mut i)),
            "-A" => o.msa_out = Some(val(&mut i)),
            "--tblout" => o.tblout = Some(val(&mut i)),
            "--domtblout" | "--domtbl" => o.domtblout = Some(val(&mut i)),
            "--pfamtblout" => o.pfamtblout = Some(val(&mut i)),
            "--chkhmm" if is_jack => o.chkhmm = Some(val(&mut i)),
            "--chkali" if is_jack => o.chkali = Some(val(&mut i)),
            "--acc" => o.acc = true,
            "--noali" => o.noali = true,
            "--notextw" => o.notextw = true,
            "--textw" => {
                let v = val(&mut i);
                int_arg("--textw", &v, 120);
                o.textw = Some(v);
            }
            "--popen" => {
                let v = val(&mut i);
                popen = real_range("--popen", &v, 0.0, 0.5, true) as f32;
                o.popen = Some(v);
            }
            "--pextend" => {
                let v = val(&mut i);
                pextend = real_range("--pextend", &v, 0.0, 1.0, true) as f32;
                o.pextend = Some(v);
            }
            "--mx" => {
                let v = val(&mut i);
                mx_name = v.clone();
                o.mx = Some(v);
            }
            "--mxfile" => {
                let v = val(&mut i);
                mx_file = Some(v.clone());
                o.mxfile = Some(v);
            }
            "-E" => {
                let v = val(&mut i);
                real_arg("-E", &v, true);
                o.e = Some(v);
            }
            "-T" => {
                let v = val(&mut i);
                real_arg("-T", &v, false);
                o.t = Some(v);
            }
            "--domE" => {
                let v = val(&mut i);
                real_arg("--domE", &v, true);
                o.dom_e = Some(v);
            }
            "--domT" => {
                let v = val(&mut i);
                real_arg("--domT", &v, false);
                o.dom_t = Some(v);
            }
            "--incE" => {
                let v = val(&mut i);
                real_arg("--incE", &v, true);
                o.inc_e = Some(v);
            }
            "--incT" => {
                let v = val(&mut i);
                real_arg("--incT", &v, false);
                o.inc_t = Some(v);
            }
            "--incdomE" => {
                let v = val(&mut i);
                real_arg("--incdomE", &v, true);
                o.incdom_e = Some(v);
            }
            "--incdomT" => {
                let v = val(&mut i);
                real_arg("--incdomT", &v, false);
                o.incdom_t = Some(v);
            }
            "--max" => o.max = true,
            "--F1" => {
                let v = val(&mut i);
                real_range("--F1", &v, 0.0, 1.0, false);
                o.f1 = Some(v);
            }
            "--F2" => {
                let v = val(&mut i);
                real_range("--F2", &v, 0.0, 1.0, false);
                o.f2 = Some(v);
            }
            "--F3" => {
                let v = val(&mut i);
                real_range("--F3", &v, 0.0, 1.0, false);
                o.f3 = Some(v);
            }
            "--nobias" => o.nobias = true,
            "--nonull2" => o.nonull2 = true,
            "--fragthresh" if is_jack => {
                let v = val(&mut i);
                build.fragthresh = real_range("--fragthresh", &v, 0.0, 1.0, false);
            }
            "--symfrac" if is_jack => {
                let v = val(&mut i);
                build.symfrac = Some(real_range("--symfrac", &v, 0.0, 1.0, false));
            }
            "--wpb" if is_jack => build.wmode = WeightMode::Pb,
            "--wgsc" if is_jack => build.wmode = WeightMode::Gsc,
            "--wblosum" if is_jack => build.wmode = WeightMode::Blosum,
            "--wnone" if is_jack => build.wmode = WeightMode::None,
            "--wid" if is_jack => {
                let v = val(&mut i);
                build.wid = real_range("--wid", &v, 0.0, 1.0, false);
            }
            "--eent" if is_jack => build.emode = EffNseqMode::Entropy,
            "--eentexp" if is_jack => build.emode = EffNseqMode::EntropyExp,
            "--eclust" if is_jack => build.emode = EffNseqMode::Cluster,
            "--enone" if is_jack => build.emode = EffNseqMode::None,
            "--eset" if is_jack => {
                let v = val(&mut i);
                build.emode = EffNseqMode::Set;
                build.eset = real_arg("--eset", &v, true);
            }
            "--ere" if is_jack => {
                let v = val(&mut i);
                build.ere = real_arg("--ere", &v, true);
            }
            "--esigma" if is_jack => {
                let v = val(&mut i);
                build.esigma = real_arg("--esigma", &v, true);
            }
            "--eid" if is_jack => {
                let v = val(&mut i);
                build.eid = real_range("--eid", &v, 0.0, 1.0, false);
            }
            "--pnone" if is_jack => build.pmode = PriorMode::None,
            "--plaplace" if is_jack => build.pmode = PriorMode::Laplace,
            "--EmL" => {
                let v = val(&mut i);
                calib.em_l = int_arg("--EmL", &v, 1) as usize;
            }
            "--EmN" => {
                let v = val(&mut i);
                calib.em_n = int_arg("--EmN", &v, 1) as usize;
            }
            "--EvL" => {
                let v = val(&mut i);
                calib.ev_l = int_arg("--EvL", &v, 1) as usize;
            }
            "--EvN" => {
                let v = val(&mut i);
                calib.ev_n = int_arg("--EvN", &v, 1) as usize;
            }
            "--EfL" => {
                let v = val(&mut i);
                calib.ef_l = int_arg("--EfL", &v, 1) as usize;
            }
            "--EfN" => {
                let v = val(&mut i);
                calib.ef_n = int_arg("--EfN", &v, 1) as usize;
            }
            "--Eft" => {
                let v = val(&mut i);
                calib.ef_t = real_range("--Eft", &v, 1e-6, 1.0, true);
            }
            "-Z" => {
                let v = val(&mut i);
                real_arg("-Z", &v, true);
                o.z = Some(v);
            }
            "--domZ" => {
                let v = val(&mut i);
                real_arg("--domZ", &v, true);
                o.dom_z = Some(v);
            }
            "--seed" => {
                let v = val(&mut i);
                let s = int_arg("--seed", &v, 0) as u32;
                if s == 0 {
                    die("--seed 0 (non-deterministic arbitrary seed) is not supported; pass a positive integer seed");
                }
                o.seed = Some(v);
            }
            "--qformat" | "--tformat" => {
                let v = val(&mut i);
                if !v.eq_ignore_ascii_case("fasta") {
                    die(format!("{name} '{v}' is not supported; jackhmmer-fast supports FASTA (plain or .gz) only"));
                }
            }
            "--cpu" | "--threads" | "-threads" => {
                let v = val(&mut i);
                let n = int_arg(&name, &v, 0) as usize;
                threads = Some(n.max(1));
                o.cpu = Some(v);
            }
            "--device" => {
                let v = val(&mut i);
                device = match v.to_ascii_lowercase().as_str() {
                    "cpu" => Device::Cpu,
                    "gpu" | "cuda" => Device::Gpu,
                    "auto" => Device::Auto,
                    _ => die(format!("--device expects cpu, gpu, cuda, or auto; got '{v}'")),
                };
            }
            "--gpu" => {
                let v = val(&mut i);
                device = match v.trim() {
                    "0" => Device::Cpu,
                    "1" => Device::Gpu,
                    _ => die(format!("--gpu expects 0 or 1; got '{v}'")),
                };
            }
            _ => die(format!("Unsupported or unrecognized option '{name}'\n\n{}", usage(prog))),
        }
        i += 1;
    }

    if o.e.is_some() && o.t.is_some() {
        die("Options -E and -T are incompatible");
    }
    if o.dom_e.is_some() && o.dom_t.is_some() {
        die("Options --domE and --domT are incompatible");
    }
    if o.inc_e.is_some() && o.inc_t.is_some() {
        die("Options --incE and --incT are incompatible");
    }
    if o.incdom_e.is_some() && o.incdom_t.is_some() {
        die("Options --incdomE and --incdomT are incompatible");
    }
    if o.notextw && o.textw.is_some() {
        die("Options --notextw and --textw are incompatible");
    }
    if o.mx.is_some() && o.mxfile.is_some() {
        die("Options --mx and --mxfile are incompatible");
    }

    let matrix = if let Some(path) = &mx_file {
        ScoreMatrix::from_file(path).unwrap_or_else(|e| die(e))
    } else {
        ScoreMatrix::builtin(&mx_name).unwrap_or_else(|e| die(e))
    };

    let mut pli = if is_jack { PliConfig::new_jackhmmer() } else { PliConfig::new_phmmer() };
    if let Some(v) = &o.e { pli.e = crate::hmm::atof(v); pli.by_e = true; }
    if let Some(v) = &o.t { pli.t = crate::hmm::atof(v); pli.by_e = false; }
    if let Some(v) = &o.dom_e { pli.dom_e = crate::hmm::atof(v); pli.dom_by_e = true; }
    if let Some(v) = &o.dom_t { pli.dom_t = crate::hmm::atof(v); pli.dom_by_e = false; }
    if let Some(v) = &o.inc_e { pli.inc_e = crate::hmm::atof(v); pli.inc_by_e = true; }
    if let Some(v) = &o.inc_t { pli.inc_t = crate::hmm::atof(v); pli.inc_by_e = false; }
    if let Some(v) = &o.incdom_e { pli.incdom_e = crate::hmm::atof(v); pli.incdom_by_e = true; }
    if let Some(v) = &o.incdom_t { pli.incdom_t = crate::hmm::atof(v); pli.incdom_by_e = false; }
    if o.max { pli.set_max(); }
    if let Some(v) = &o.f1 { pli.f1 = crate::hmm::atof(v); }
    if let Some(v) = &o.f2 { pli.f2 = crate::hmm::atof(v); }
    if let Some(v) = &o.f3 { pli.f3 = crate::hmm::atof(v); }
    if o.nobias { pli.do_biasfilter = false; }
    if o.nonull2 { pli.do_null2 = false; }
    if let Some(v) = &o.z { pli.z = crate::hmm::atof(v); pli.z_set_by_option = true; }
    if let Some(v) = &o.dom_z { pli.dom_z = crate::hmm::atof(v); pli.domz_set_by_option = true; }
    if let Some(v) = &o.seed {
        let s = crate::hmm::atoi(v) as u32;
        pli.seed = s;
        calib.seed = s;
    }
    build.calib = calib;

    if threads.is_none() {
        if let Ok(env) = std::env::var("HMMER_NCPU") {
            if let Ok(n) = env.trim().parse::<usize>() {
                threads = Some(n.max(1));
                o.cpu = Some(env.trim().to_string());
            }
        }
    }
    let threads = threads.unwrap_or_else(|| {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    });

    Parsed {
        prog: prog.to_string(),
        opts: o,
        pli,
        matrix,
        popen,
        pextend,
        calib,
        build,
        max_iters,
        threads,
        device,
        info,
    }
}

fn open_out(path: &str) -> Box<dyn Write + Send> {
    let f = std::fs::File::create(path)
        .unwrap_or_else(|e| die(format!("Failed to open output file {path} for writing: {e}")));
    Box::new(BufWriter::with_capacity(1 << 16, f))
}

pub fn run(prog: &str, argv0: &str, args: &[String]) {
    let p = parse(prog, argv0, args);
    let isa = crate::simd::detect();

    if p.info {
        println!("jackhmmer-fast {VERSION}");
        println!("cpu_isa: {}", isa.name());
        println!("threads: {}", p.threads);
        println!("default_device: cpu (pure CPU, 0 VRAM; pass --device gpu / --gpu 1 / --device auto for CUDA)");
        if p.device == Device::Cpu && std::env::var("JACKHMMER_FAST_CUDA_LIB").is_err() {
            println!("gpu: disabled (pure CPU mode; pass --device gpu or --device auto to probe CUDA)");
        } else {
            match crate::cuda::Gpu::load(0) {
                Ok(g) => {
                    println!("gpu: {} ({} SMs, {} MiB) via {}", g.name, g.sm_count, g.total_mem >> 20, g.lib);
                    for s in &g.skipped {
                        println!("gpu_skipped: {s}");
                    }
                }
                Err(e) => println!("gpu: unavailable ({e})"),
            }
        }
        return;
    }

    if p.opts.args.len() != 2 {
        die(format!(
            "Incorrect number of command line arguments (expected <seqfile> <seqdb>, got {})\n\n{}",
            p.opts.args.len(),
            usage(prog)
        ));
    }

    // STRICT GUARDRAIL: Only call dlopen/CUDA init when GPU is explicitly requested or --device auto!
    let gpu = match p.device {
        Device::Cpu => None,
        Device::Gpu => Some(
            crate::cuda::Gpu::load(0)
                .unwrap_or_else(|e| die(format!("--device gpu / --gpu 1 requested, but no CUDA GPU backend usable: {e}"))),
        ),
        Device::Auto => crate::cuda::Gpu::load(0).ok(),
    };

    if std::env::var("JACKHMMER_FAST_VERBOSE").ok().as_deref() == Some("1") {
        match &gpu {
            Some(g) => eprintln!("[jackhmmer-fast] mode={} device=gpu ({}, {} SMs, lib={}) isa={} threads={}", p.prog, g.name, g.sm_count, g.lib, isa.name(), p.threads),
            None => eprintln!("[jackhmmer-fast] mode={} device=cpu (0 VRAM) isa={} threads={}", p.prog, isa.name(), p.threads),
        }
    }

    let eng = Engine { isa, threads: p.threads, gpu };
    let out: Box<dyn Write + Send> = match &p.opts.o {
        Some(path) => open_out(path),
        None => Box::new(BufWriter::with_capacity(1 << 16, std::io::stdout())),
    };
    let tbl = p.opts.tblout.as_deref().map(open_out);
    let dom = p.opts.domtblout.as_deref().map(open_out);
    let pfam = p.opts.pfamtblout.as_deref().map(open_out);
    let msa_out = p.opts.msa_out.as_deref().map(open_out);

    let ro = RunOpts {
        seqfile: p.opts.args[0].clone(),
        seqdb: p.opts.args[1].clone(),
        chkhmm: p.opts.chkhmm.clone(),
        chkali: p.opts.chkali.clone(),
        opts: p.opts,
        pli: p.pli,
        matrix: p.matrix,
        popen: p.popen,
        pextend: p.pextend,
        calib: p.calib,
        build: p.build,
        max_iters: p.max_iters,
        out,
        tbl,
        dom,
        pfam,
        msa_out,
        model_budget: 256 << 20,
        batch_res: 40_000_000,
        // Cache up to 400M residues in RAM (~500 MB) so full 575k Swiss-Prot (209M res) is read once
        db_cache_res: 400_000_000,
    };

    match prog {
        "phmmer" => driver::phmmer(&eng, ro),
        "jackhmmer" => driver::jackhmmer(&eng, ro),
        _ => unreachable!(),
    }
    crate::prof::report();
}
