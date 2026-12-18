//! Upstream-compatible command line driver: a line-by-line port of FastTree.c main()
//! plus the fasttree-fast extensions (-lg, -threads, --device, --info).

use crate::io::{self, HashStrings};
use crate::matrices;
use crate::ml;
use crate::nj;
use crate::nni;
use crate::opts::{self, counters as C, opts, Opts};
use crate::profile;
use crate::transmat;
use crate::types::*;
use crate::usage::{EXPERT_USAGE, USAGE};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, IsTerminal, Write};
use std::time::Instant;

pub const FT_VERSION: &str = "2.1.8";
/// Same precision tag as the upstream reference build (USE_DOUBLE).
pub const SSE_STRING: &str = "Double precision (No SSE3)";

/// C atoi(): optional whitespace, sign, digits; 0 if none.
pub fn c_atoi(s: &str) -> i64 {
    let t = s.trim_start();
    let b = t.as_bytes();
    let mut i = 0;
    let mut neg = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        neg = b[i] == b'-';
        i += 1;
    }
    let mut v: i64 = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        v = v.wrapping_mul(10).wrapping_add((b[i] - b'0') as i64);
        i += 1;
    }
    if neg {
        -v
    } else {
        v
    }
}

/// C atof(): longest valid floating prefix; 0.0 if none.
pub fn c_atof(s: &str) -> f64 {
    let t = s.trim_start();
    let b = t.as_bytes();
    let mut end = 0;
    let mut i = 0;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    let mut digits = false;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
        digits = true;
    }
    if i < b.len() && b[i] == b'.' {
        i += 1;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
            digits = true;
        }
    }
    if digits {
        end = i;
        if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
            let mut k = i + 1;
            if k < b.len() && (b[k] == b'+' || b[k] == b'-') {
                k += 1;
            }
            let st = k;
            while k < b.len() && b[k].is_ascii_digit() {
                k += 1;
            }
            if k > st {
                end = k;
            }
        }
    }
    if end == 0 {
        return 0.0;
    }
    t[..end].parse::<f64>().unwrap_or(0.0)
}

fn die(msg: &str) -> ! {
    eprint!("{}", msg);
    let _ = std::io::stderr().flush();
    std::process::exit(1);
}

fn openmp_string() -> String {
    let t = opts().threads;
    if t > 1 {
        format!(", OpenMP ({} threads)", t)
    } else {
        String::new()
    }
}

/// Device selection for the accelerated kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Auto,
    Cuda,
    Cpu,
}

fn default_threads() -> usize {
    if let Ok(v) = std::env::var("OMP_NUM_THREADS") {
        let n = c_atoi(v.split(',').next().unwrap_or(""));
        if n >= 1 {
            return n as usize;
        }
    }
    1
}

struct Out {
    w: Box<dyn Write>,
}

pub fn main_entry(args: Vec<String>) -> i32 {
    let argc = args.len();
    let mut o = Opts::default();
    o.threads = default_threads();
    let mut n_align: i64 = 1;
    let mut matrix_prefix: Option<String> = None;
    let mut make_matrix = false;
    let mut constraints_file: Option<String> = None;
    let mut intree_file: Option<String> = None;
    let mut intree1 = false;
    let mut nni_rounds: i64 = -1;
    let mut spr: i64 = 2;
    let mut max_spr_length: i64 = 10;
    let mut ml_nni: i64 = -1;
    let mut ml_len = false;
    let mut n_bootstrap: i64 = 1000;
    let mut n_rate_cats: i64 = N_DEFAULT_RATE_CATS as i64;
    let mut logfile: Option<String> = None;
    let mut b_use_gtr = false;
    let mut b_use_wag = false;
    let mut b_use_lg = false;
    let mut b_use_gtr_rates = false;
    let mut gtrrates = [1.0f64; 6];
    let mut b_use_gtr_freq = false;
    let mut gtrfreq = [0.25f64; 4];
    let mut b_quote = false;
    let mut out_file: Option<String> = None;
    let mut device = Device::Auto;
    let mut show_info = false;
    let mut gpu_selftest: Option<usize> = None;

    if argc == 1 && std::io::stdin().is_terminal() {
        set_opts_now(&o);
        eprint!("Usage for FastTree version {} {}{}:\n{}", FT_VERSION, SSE_STRING, openmp_string(), USAGE);
        return 0;
    }

    let mut i_arg = 1;
    while i_arg < argc {
        let a = args[i_arg].as_str();
        let has_next = i_arg < argc - 1;
        match a {
            "-makematrix" => make_matrix = true,
            "-logdist" => eprintln!("Warning: logdist is now on by default and obsolete"),
            "-rawdist" => o.logdist = false,
            "-verbose" if has_next => {
                i_arg += 1;
                o.verbose = c_atoi(&args[i_arg]) as i32;
            }
            "-quiet" => {
                o.verbose = 0;
                o.show_progress = false;
            }
            "-nopr" => o.show_progress = false,
            "-slow" => o.slow = true,
            "-fastest" => {
                o.fastest = true;
                o.tophits_refresh = 0.5;
                o.use_top_hits_2nd = true;
            }
            "-2nd" => o.use_top_hits_2nd = true,
            "-no2nd" => o.use_top_hits_2nd = false,
            "-slownni" => o.fast_nni = false,
            "-matrix" if has_next => {
                i_arg += 1;
                matrix_prefix = Some(args[i_arg].clone());
            }
            "-nomatrix" => o.use_matrix = false,
            "-n" if has_next => {
                i_arg += 1;
                n_align = c_atoi(&args[i_arg]);
                if n_align < 1 {
                    die(&format!("-n argument for #input alignments must be > 0 not {}\n", args[i_arg]));
                }
            }
            "-quote" => b_quote = true,
            "-nt" => o.n_codes = 4,
            "-intree" if has_next => {
                i_arg += 1;
                intree_file = Some(args[i_arg].clone());
            }
            "-intree1" if has_next => {
                i_arg += 1;
                intree_file = Some(args[i_arg].clone());
                intree1 = true;
            }
            "-nj" => o.bionj = false,
            "-bionj" => o.bionj = true,
            "-boot" if has_next => {
                i_arg += 1;
                n_bootstrap = c_atoi(&args[i_arg]);
            }
            "-noboot" | "-nosupport" => n_bootstrap = 0,
            "-seed" if has_next => {
                i_arg += 1;
                crate::mathx::ran_start(c_atoi(&args[i_arg]));
            }
            "-top" => {
                if o.tophits_mult < 0.01 {
                    o.tophits_mult = 1.0;
                }
            }
            "-notop" => o.tophits_mult = 0.0,
            "-topm" if has_next => {
                i_arg += 1;
                o.tophits_mult = c_atof(&args[i_arg]);
            }
            "-close" if has_next => {
                i_arg += 1;
                o.tophits_close = c_atof(&args[i_arg]);
                if o.tophits_mult <= 0.0 {
                    die("Cannot use -close unless -top is set above 0\n");
                }
                if o.tophits_close <= 0.0 || o.tophits_close >= 1.0 {
                    die("-close argument must be between 0 and 1\n");
                }
            }
            "-refresh" if has_next => {
                i_arg += 1;
                o.tophits_refresh = c_atof(&args[i_arg]);
                if o.tophits_mult <= 0.0 {
                    die("Cannot use -refresh unless -top is set above 0\n");
                }
                if o.tophits_refresh <= 0.0 || o.tophits_refresh >= 1.0 {
                    die("-refresh argument must be between 0 and 1\n");
                }
            }
            "-nni" if has_next => {
                i_arg += 1;
                nni_rounds = c_atoi(&args[i_arg]);
                if nni_rounds == 0 {
                    spr = 0;
                }
            }
            "-spr" if has_next => {
                i_arg += 1;
                spr = c_atoi(&args[i_arg]);
            }
            "-sprlength" if has_next => {
                i_arg += 1;
                max_spr_length = c_atoi(&args[i_arg]);
            }
            "-mlnni" if has_next => {
                i_arg += 1;
                ml_nni = c_atoi(&args[i_arg]);
            }
            "-noml" => ml_nni = 0,
            "-mllen" => {
                ml_nni = 0;
                ml_len = true;
            }
            "-nome" => {
                spr = 0;
                nni_rounds = 0;
            }
            "-help" => {
                set_opts_now(&o);
                eprint!("FastTree {} {}{}:\n{}", FT_VERSION, SSE_STRING, openmp_string(), USAGE);
                return 0;
            }
            "-expert" => {
                set_opts_now(&o);
                eprint!("Detailed usage for FastTree {} {}{}:\n{}", FT_VERSION, SSE_STRING, openmp_string(), EXPERT_USAGE);
                return 0;
            }
            "-pseudo" => {
                if i_arg < argc - 1 && args[i_arg + 1].as_bytes().first().map_or(false, |c| c.is_ascii_digit()) {
                    i_arg += 1;
                    o.pseudo_weight = c_atof(&args[i_arg]);
                    if o.pseudo_weight < 0.0 {
                        die(&format!("Illegal argument to -pseudo: {}\n", args[i_arg]));
                    }
                } else {
                    o.pseudo_weight = 1.0;
                }
            }
            "-constraints" if has_next => {
                i_arg += 1;
                constraints_file = Some(args[i_arg].clone());
            }
            "-constraintWeight" if has_next => {
                i_arg += 1;
                o.constraint_weight = c_atof(&args[i_arg]);
                if o.constraint_weight <= 0.0 {
                    die(&format!(
                        "Illegal argument to -constraintWeight (must be greater than zero): {}\n",
                        args[i_arg]
                    ));
                }
            }
            "-mlacc" if has_next => {
                i_arg += 1;
                o.ml_accuracy = c_atoi(&args[i_arg]) as i32;
                if o.ml_accuracy < 1 {
                    die(&format!("Illlegal -mlacc argument: {}\n", args[i_arg]));
                }
            }
            "-exactml" | "-mlexact" => {
                eprintln!("-exactml is not required -- exact posteriors is the default now")
            }
            "-approxml" | "-mlapprox" => o.exact_ml = false,
            "-cat" if has_next => {
                i_arg += 1;
                n_rate_cats = c_atoi(&args[i_arg]);
                if n_rate_cats < 1 {
                    die(&format!(
                        "Illlegal argument to -ncat (must be greater than zero): {}\n",
                        args[i_arg]
                    ));
                }
            }
            "-nocat" => n_rate_cats = 1,
            "-wag" => b_use_wag = true,
            "-lg" => b_use_lg = true,
            "-gtr" => b_use_gtr = true,
            "-gtrrates" if i_arg + 6 < argc => {
                b_use_gtr = true;
                b_use_gtr_rates = true;
                for i in 0..6 {
                    i_arg += 1;
                    gtrrates[i] = c_atof(&args[i_arg]);
                    if gtrrates[i] < 1e-5 {
                        die(&format!("Illegal or too small value of GTR rate: {}\n", args[i_arg]));
                    }
                }
            }
            "-gtrfreq" if i_arg + 4 < argc => {
                b_use_gtr = true;
                b_use_gtr_freq = true;
                let mut sum = 0.0;
                for i in 0..4 {
                    i_arg += 1;
                    gtrfreq[i] = c_atof(&args[i_arg]);
                    sum += gtrfreq[i];
                    if gtrfreq[i] < 1e-5 {
                        die(&format!("Illegal or too small value of GTR frequency: {}\n", args[i_arg]));
                    }
                }
                if (1.0 - sum).abs() > 0.01 {
                    die("-gtrfreq values do not sum to 1\n");
                }
                for i in 0..4 {
                    gtrfreq[i] /= sum;
                }
            }
            "-log" if has_next => {
                i_arg += 1;
                logfile = Some(args[i_arg].clone());
            }
            "-gamma" => o.gamma_log_lk = true,
            "-out" if has_next => {
                i_arg += 1;
                if File::create(&args[i_arg]).is_err() {
                    die(&format!("Cannot write to {}\n", args[i_arg]));
                }
                out_file = Some(args[i_arg].clone());
            }
            /* fasttree-fast extensions */
            "-threads" | "--threads" | "--cpu" | "-cpu" if has_next => {
                i_arg += 1;
                let n = c_atoi(&args[i_arg]);
                if n < 1 {
                    die(&format!("Illegal argument to {}: {}\n", a, args[i_arg]));
                }
                o.threads = n as usize;
            }
            "--device" | "-device" if has_next => {
                i_arg += 1;
                device = match args[i_arg].as_str() {
                    "auto" => Device::Auto,
                    "cuda" | "gpu" => Device::Cuda,
                    "cpu" => Device::Cpu,
                    other => die(&format!("--device must be auto, cuda or cpu, not {}\n", other)),
                };
            }
            "--info" | "-info" => show_info = true,
            /* hidden: GPU vs CPU seq_dist check over all pairs of the first N unique sequences (0 = all) */
            "--gpu-selftest" if has_next => {
                i_arg += 1;
                let n = c_atoi(&args[i_arg]);
                if n < 0 {
                    die(&format!("Illegal argument to {}: {}\n", a, args[i_arg]));
                }
                gpu_selftest = Some(n as usize);
            }
            _ => {
                if a.starts_with('-') {
                    die(&format!("Unknown or incorrect use of option {}\n{}", a, USAGE));
                } else {
                    break;
                }
            }
        }
        i_arg += 1;
    }
    if i_arg + 1 < argc {
        die(USAGE);
    }

    o.codes_string = if o.n_codes == 20 { opts::CODES_STRING_AA } else { opts::CODES_STRING_NT };
    if o.n_codes == 4 && matrix_prefix.is_none() {
        o.use_matrix = false; /* no default nucleotide matrix */
    }
    let file_name: Option<String> = if i_arg == argc - 1 { Some(args[argc - 1].clone()) } else { None };

    if o.slow && o.fastest {
        die("Cannot be both slow and fastest\n");
    }
    if o.slow && o.tophits_mult > 0.0 {
        o.tophits_mult = 0.0;
    }
    if b_use_wag && b_use_lg {
        die("Cannot use both -wag and -lg\n");
    }
    set_opts_now(&o);
    crate::accel::init(device, o.threads);
    if show_info {
        eprint!("{}", crate::accel::info_string());
        if file_name.is_none() {
            return 0;
        }
    }

    let mut fp_log: Option<BufWriter<File>> = None;
    if let Some(lf) = &logfile {
        match File::create(lf) {
            Ok(f) => fp_log = Some(BufWriter::new(f)),
            Err(_) => die(&format!("Cannot write to: {}\n", lf)),
        }
        let l = fp_log.as_mut().unwrap();
        let _ = write!(l, "Command:");
        for a in &args {
            let _ = write!(l, " {}", a);
        }
        let _ = writeln!(l);
        let _ = l.flush();
    }

    let verbose = o.verbose;
    let n_codes = o.n_codes;

    macro_rules! to_fps {
        ($($arg:tt)*) => {{
            let s = format!($($arg)*);
            if verbose > 0 { eprint!("{}", s); }
            if let Some(l) = fp_log.as_mut() { let _ = l.write_all(s.as_bytes()); }
        }};
    }

    if !make_matrix {
        /* Report settings */
        let mut tophit_string = String::from("no");
        let mut tophits_close_str = String::from("default");
        if o.tophits_close > 0.0 {
            tophits_close_str = format!("{:.2}", o.tophits_close);
        }
        if o.tophits_mult > 0.0 {
            tophit_string = format!(
                "{:.2}*sqrtN close={} refresh={:.2}",
                o.tophits_mult, tophits_close_str, o.tophits_refresh
            );
        }
        let mut support_string = String::from("none");
        if n_bootstrap > 0 {
            if ml_nni != 0 || ml_len {
                support_string = format!("SH-like {}", n_bootstrap);
            } else {
                support_string = format!("Local boot {}", n_bootstrap);
            }
        }
        let mut nni_string = String::from("(no NNI)");
        if nni_rounds > 0 {
            nni_string = format!("+NNI ({} rounds)", nni_rounds);
        }
        if nni_rounds == -1 {
            nni_string = String::from("+NNI");
        }
        let mut spr_string = String::from("(no SPR)");
        if spr > 0 {
            spr_string = format!("+SPR ({} rounds range {})", spr, max_spr_length);
        }
        let mut mlnni_string = String::from("(no ML-NNI)");
        if ml_nni > 0 {
            mlnni_string = format!("+ML-NNI ({} rounds)", ml_nni);
        } else if ml_nni == -1 {
            mlnni_string = String::from("+ML-NNI");
        } else if ml_len {
            mlnni_string = String::from("+ML branch lengths");
        }
        if (ml_len || ml_nni != 0) && !o.exact_ml {
            mlnni_string.push_str(" approx");
        }
        if ml_nni != 0 {
            mlnni_string.push_str(&format!(" opt-each={}", o.ml_accuracy));
        }

        let mut s = String::new();
        s.push_str(&format!(
            "FastTree Version {} {}{}\nAlignment: {}",
            FT_VERSION,
            SSE_STRING,
            openmp_string(),
            file_name.as_deref().unwrap_or("standard input")
        ));
        if n_align > 1 {
            s.push_str(&format!(" ({} alignments)", n_align));
        }
        let dist_name = match &matrix_prefix {
            Some(p) => p.clone(),
            None => {
                if o.use_matrix {
                    "BLOSUM45".to_string()
                } else if n_codes == 4 && o.logdist {
                    "Jukes-Cantor".to_string()
                } else {
                    "%different".to_string()
                }
            }
        };
        s.push_str(&format!(
            "\n{} distances: {} Joins: {} Support: {}\n",
            if n_codes == 20 { "Amino acid" } else { "Nucleotide" },
            dist_name,
            if o.bionj { "weighted" } else { "balanced" },
            support_string
        ));
        if intree_file.is_none() {
            s.push_str(&format!(
                "Search: {}{} {} {} {}\nTopHits: {}\n",
                if o.slow {
                    "Exhaustive (slow)"
                } else if o.fastest {
                    "Fastest"
                } else {
                    "Normal"
                },
                if o.use_top_hits_2nd { "+2nd" } else { "" },
                nni_string,
                spr_string,
                mlnni_string,
                tophit_string
            ));
        } else {
            s.push_str(&format!(
                "Start at tree from {} {} {}\n",
                intree_file.as_deref().unwrap(),
                nni_string,
                spr_string
            ));
        }
        if ml_nni != 0 || ml_len {
            let model = if n_codes == 4 {
                if b_use_gtr {
                    "Generalized Time-Reversible"
                } else {
                    "Jukes-Cantor"
                }
            } else if b_use_wag {
                "Whelan-And-Goldman"
            } else if b_use_lg {
                "Le-Gascuel 2008"
            } else {
                "Jones-Taylor-Thorton"
            };
            s.push_str(&format!("ML Model: {},", model));
            if n_rate_cats == 1 {
                s.push_str(" No rate variation across sites");
            } else {
                s.push_str(&format!(" CAT approximation with {} rate categories", n_rate_cats));
            }
            s.push('\n');
            if n_codes == 4 && b_use_gtr_rates {
                s.push_str(&format!(
                    "GTR rates(ac ag at cg ct gt) {:.4} {:.4} {:.4} {:.4} {:.4} {:.4}\n",
                    gtrrates[0], gtrrates[1], gtrrates[2], gtrrates[3], gtrrates[4], gtrrates[5]
                ));
            }
            if n_codes == 4 && b_use_gtr_freq {
                s.push_str(&format!(
                    "GTR frequencies(A C G T) {:.4} {:.4} {:.4} {:.4}\n",
                    gtrfreq[0], gtrfreq[1], gtrfreq[2], gtrfreq[3]
                ));
            }
        }
        if let Some(cf) = &constraints_file {
            s.push_str(&format!("Constraints: {} Weight: {:.3}\n", cf, o.constraint_weight));
        }
        if o.pseudo_weight > 0.0 {
            s.push_str(&format!(
                "Pseudocount weight for comparing sequences with little overlap: {:.3}\n",
                o.pseudo_weight
            ));
        }
        to_fps!("{}", s);
        if let Some(l) = fp_log.as_mut() {
            let _ = l.flush();
        }
    }

    let distance_matrix: Option<DistanceMatrix> = if let Some(p) = &matrix_prefix {
        if !o.use_matrix {
            die("Cannot use both -matrix and -nomatrix arguments!");
        }
        Some(transmat::read_distance_matrix(p))
    } else if o.use_matrix {
        assert!(n_codes == 20);
        let mut d = matrices::blosum45();
        transmat::setup_distance_matrix(&mut d);
        Some(d)
    } else {
        None
    };

    let mut fp_in: Box<dyn BufRead> = match &file_name {
        Some(f) => match File::open(f) {
            Ok(h) => Box::new(BufReader::with_capacity(1 << 20, h)),
            Err(_) => die(&format!("Cannot read {}\n", f)),
        },
        None => Box::new(BufReader::with_capacity(1 << 20, std::io::stdin())),
    };
    let mut fp_constraints: Option<Box<dyn BufRead>> = None;
    if let Some(cf) = &constraints_file {
        match File::open(cf) {
            Ok(h) => fp_constraints = Some(Box::new(BufReader::new(h))),
            Err(_) => die(&format!("Cannot read {}\n", cf)),
        }
    }
    let mut fp_in_tree: Option<Box<dyn BufRead>> = None;
    if let Some(tf) = &intree_file {
        match File::open(tf) {
            Ok(h) => fp_in_tree = Some(Box::new(BufReader::new(h))),
            Err(_) => die(&format!("Cannot read {}\n", tf)),
        }
    }

    let stdout = std::io::stdout();
    let mut fp_out = Out {
        w: match &out_file {
            Some(f) => Box::new(BufWriter::new(File::create(f).unwrap_or_else(|_| die(&format!("Cannot write to {}\n", f))))),
            None => Box::new(BufWriter::new(stdout.lock())),
        },
    };

    for i_aln in 0..n_align {
        let aln = io::read_alignment(&mut *fp_in, b_quote);
        if aln.n_seq < 1 {
            die("No alignment sequences\n");
        }
        if let Some(l) = fp_log.as_mut() {
            let _ = writeln!(l, "Read {} sequences, {} positions", aln.n_seq, aln.n_pos);
            let _ = l.flush();
        }
        let clock_start = Instant::now();
        let clock_diff = || clock_start.elapsed().as_secs_f64();
        io::progress_report("Read alignment", 0, 0, 0, 0);

        /* Check that all names in alignment are unique */
        let hashnames: HashStrings = io::make_hashtable(&aln.names);
        for i in 0..aln.n_seq as usize {
            if hashnames.count(&aln.names[i]) != 1 {
                die(&format!(
                    "Non-unique name '{}' in the alignment\n",
                    String::from_utf8_lossy(&aln.names[i])
                ));
            }
        }

        io::progress_report("Hashed the names", 0, 0, 0, 0);
        if make_matrix {
            let seqs: Vec<&[u8]> = aln.seqs.iter().map(|s| s.as_slice()).collect();
            let njm = nj::init_nj(&seqs, aln.n_seq, aln.n_pos, Vec::new(), 0, distance_matrix.clone(), None);
            let w = &mut fp_out.w;
            let _ = writeln!(w, "   {}", aln.n_seq);
            for i in 0..njm.n_seq as usize {
                let _ = w.write_all(&aln.names[i]);
                for j in 0..njm.n_seq as usize {
                    let mut hit = BestHit::default();
                    profile::seq_dist(
                        &njm.prof(i as i32).codes,
                        &njm.prof(j as i32).codes,
                        njm.n_pos,
                        njm.distance_matrix.as_ref(),
                        &mut hit,
                    );
                    if opts().logdist {
                        hit.dist = profile::log_correct(hit.dist);
                    }
                    /* Make sure -0 prints as 0 */
                    let _ = write!(w, " {:.6}", if hit.dist <= 0.0 { 0.0 } else { hit.dist });
                }
                let _ = writeln!(w);
            }
            let _ = w.flush();
            continue;
        }

        C::reset_all();
        let unique = io::uniquify_aln(&aln);
        io::progress_report("Identified unique sequences", 0, 0, 0, 0);

        /* read constraints */
        let mut constraints: Option<Alignment> = None;
        let mut uniq_constraints: Vec<Option<Vec<u8>>> = Vec::new();
        if let Some(fc) = fp_constraints.as_mut() {
            let c = io::read_alignment(&mut **fc, b_quote);
            if c.n_seq < 4 {
                eprint!(
                    "Warning: constraints file with less than 4 sequences ignored:\nalignment #{} in {}\n",
                    i_aln + 1,
                    constraints_file.as_deref().unwrap()
                );
            } else {
                uniq_constraints = io::aln_to_constraints(&c, &unique, &hashnames);
                io::progress_report("Read the constraints", 0, 0, 0, 0);
                constraints = Some(c);
            }
        }

        let transmat: Option<Box<TransMat>> = if n_codes == 20 {
            Some(if b_use_wag {
                transmat::create_transition_matrix(&matrices::MATRIX_WAG01, &matrices::STAT_WAG01)
            } else if b_use_lg {
                transmat::create_transition_matrix(&matrices::MATRIX_LG08, &matrices::STAT_LG08)
            } else {
                transmat::create_transition_matrix(&matrices::MATRIX_JTT92, &matrices::STAT_JTT92)
            })
        } else if n_codes == 4 && b_use_gtr && (b_use_gtr_rates || b_use_gtr_freq) {
            Some(transmat::create_gtr(&gtrrates, &gtrfreq))
        } else {
            None
        };
        let n_constraints = if constraints.is_some() { constraints.as_ref().unwrap().n_pos } else { 0 };
        let useqs: Vec<&[u8]> = unique.unique_seq.iter().map(|&k| aln.seqs[k].as_slice()).collect();
        let mut njt = nj::init_nj(
            &useqs,
            unique.n_unique,
            aln.n_pos,
            uniq_constraints,
            n_constraints,
            distance_matrix.clone(),
            transmat,
        );
        drop(useqs);
        if let Some(k) = gpu_selftest {
            let bad = crate::gpu::selftest(&njt, k);
            return if bad == 0 { 0 } else { 1 };
        }
        if verbose > 2 {
            eprintln!(
                "read {} seqs {} ({} unique) positions {} nameLast {} seqLast {}",
                file_name.as_deref().unwrap_or("standard input"),
                aln.n_seq,
                unique.n_unique,
                aln.n_pos,
                String::from_utf8_lossy(&aln.names[aln.n_seq as usize - 1]),
                String::from_utf8_lossy(&aln.seqs[aln.n_seq as usize - 1])
            );
        }
        if intree_file.is_some() {
            if intree1 {
                let tf = intree_file.as_deref().unwrap();
                fp_in_tree = Some(Box::new(BufReader::new(
                    File::open(tf).unwrap_or_else(|_| die(&format!("Cannot read {}\n", tf))),
                )));
            }
            io::read_tree(&mut njt, &unique, &hashnames, &mut **fp_in_tree.as_mut().unwrap());
            if verbose > 2 {
                eprintln!("Read tree from {}", intree_file.as_deref().unwrap());
                let mut e = std::io::stderr();
                io::print_nj(&mut e, &njt, &aln.names, &unique, false, b_quote);
            }
        } else {
            nj::fast_nj(&mut njt);
        }
        log_tree(&mut fp_log, "NJ", &njt, &aln.names, &unique, b_quote);

        let n_seq_f = njt.n_seq as f64;
        let nni_to_do = if nni_rounds == -1 { (0.5 + 4.0 * n_seq_f.ln() / 2f64.ln()) as i64 } else { nni_rounds };
        let mut spr_remaining = spr;
        let ml_nni_to_do = if ml_nni != -1 { ml_nni } else { (0.5 + 2.0 * n_seq_f.ln() / 2f64.ln()) as i64 };
        if verbose > 0 {
            if intree_file.is_none() {
                eprintln!("Initial topology in {:.2} seconds", clock_diff());
            }
            if spr > 0 || nni_to_do > 0 || ml_nni_to_do > 0 {
                eprintln!(
                    "Refining topology: {} rounds ME-NNIs, {} rounds ME-SPRs, {} rounds ML-NNIs",
                    nni_to_do, spr, ml_nni_to_do
                );
            }
        }

        if nni_to_do > 0 {
            let mut b_converged = false;
            let mut nni_stats = nni::init_nni_stats(&njt);
            for i in 0..nni_to_do {
                let mut max_delta = 0.0;
                if !b_converged {
                    let n_change = nni::nni(&mut njt, i as i32, nni_to_do as i32, false, &mut nni_stats, &mut max_delta);
                    log_tree(&mut fp_log, &format!("ME_NNI{}", i + 1), &njt, &aln.names, &unique, b_quote);
                    if n_change == 0 {
                        b_converged = true;
                        if verbose > 1 {
                            eprintln!("Min_evolution NNIs converged at round {} -- skipping some rounds", i + 1);
                        }
                        if let Some(l) = fp_log.as_mut() {
                            let _ = writeln!(l, "Min_evolution NNIs converged at round {} -- skipping some rounds", i + 1);
                        }
                    }
                }
                /* Interleave SPRs with NNIs (typically 1/3rd NNI, SPR, 1/3rd NNI, SPR, 1/3rd NNI */
                if spr_remaining > 0 && (nni_to_do / (spr + 1) > 0 && ((i + 1) % (nni_to_do / (spr + 1))) == 0) {
                    nni::spr(&mut njt, max_spr_length as i32, (spr - spr_remaining) as i32, spr as i32);
                    log_tree(&mut fp_log, &format!("ME_SPR{}", spr - spr_remaining + 1), &njt, &aln.names, &unique, b_quote);
                    spr_remaining -= 1;
                    /* Restart the NNIs -- set all ages to 0, etc. */
                    b_converged = false;
                    nni_stats = nni::init_nni_stats(&njt);
                }
            }
        }
        while spr_remaining > 0 {
            /* do any remaining SPR rounds */
            nni::spr(&mut njt, max_spr_length as i32, (spr - spr_remaining) as i32, spr as i32);
            log_tree(&mut fp_log, &format!("ME_SPR{}", spr - spr_remaining + 1), &njt, &aln.names, &unique, b_quote);
            spr_remaining -= 1;
        }

        /* In minimum-evolution mode, update branch lengths, even if no NNIs or SPRs, ... */
        nni::update_branch_lengths(&mut njt);
        log_tree(&mut fp_log, "ME_Lengths", &njt, &aln.names, &unique, b_quote);

        let mut total_len = 0.0;
        for i_node in 0..njt.maxnode as usize {
            total_len += njt.branchlength[i_node].abs();
        }
        if verbose > 0 {
            eprintln!("Total branch-length {:.3} after {:.2} sec", total_len, clock_diff());
        }
        if let Some(l) = fp_log.as_mut() {
            let _ = writeln!(l, "Total branch-length {:.3} after {:.2} sec", total_len, clock_diff());
        }

        let mut splitcount = SplitCount::default();

        if ml_nni_to_do > 0 || ml_len {
            let warn_len = total_len / (njt.maxnode as f64) < 0.001
                && ML_MIN_BRANCH_LENGTH_TOLERANCE > 1.0 / aln.n_pos as f64;
            let warn = warn_len || (total_len / (njt.maxnode as f64) < 0.001 && aln.n_pos >= 10000);
            if warn {
                eprint!("\nWARNING! This alignment consists of closely-related and very-long sequences.\n");
            }
            if warn_len {
                eprint!(
                    "This version of FastTree may not report reasonable branch lengths!\nConsider changing MLMinBranchLengthTolerance.\nFor more information, visit\nhttp://www.microbesonline.org/fasttree/#BranchLen\n\n"
                );
            }
            if warn {
                eprint!("WARNING! FastTree (or other standard maximum-likelihood tools)\nmay not be appropriate for aligments of very closely-related sequences\nlike this one, as FastTree does not account for recombination or gene conversion\n\n");
            }

            /* Do maximum-likelihood computations */
            /* Convert profiles to use the transition matrix */
            let tmat_as_dist = transmat::trans_mat_to_distance_mat(njt.transmat.as_deref());
            ml::recompute_profiles(&mut njt, tmat_as_dist.as_ref());
            drop(tmat_as_dist);
            let mut lastloglk = -1e20;
            let mut nni_stats = nni::init_nni_stats(&njt);
            let reset_gtr = n_codes == 4 && b_use_gtr && !b_use_gtr_rates;
            let freq_opt: Option<&[f64; 4]> = if b_use_gtr_freq { Some(&gtrfreq) } else { None };

            if ml_len {
                let max_round = (0.5 + n_seq_f.ln() / 2f64.ln()) as i64;
                let mut d_last_log_lk = -1e20;
                for i_round in 1..=max_round {
                    let oldlength: Vec<f64> = njt.branchlength[..njt.maxnode as usize].to_vec();
                    ml::optimize_all_branch_lengths(&mut njt);
                    log_tree(&mut fp_log, "ML_Lengths", &njt, &aln.names, &unique, b_quote);
                    let mut d_max_change = 0.0;
                    for node in 0..njt.maxnode as usize {
                        let d = (oldlength[node] - njt.branchlength[node]).abs();
                        if d_max_change < d {
                            d_max_change = d;
                        }
                    }
                    let loglk = ml::tree_log_lk(&njt, None);
                    let b_converged = i_round > 1 && (d_max_change < 0.001 || loglk < (d_last_log_lk + opts().tree_log_lk_delta));
                    if verbose > 0 {
                        eprintln!(
                            "{} rounds ML lengths: LogLk {}= {:.3} Max-change {:.4}{} Time {:.2}",
                            i_round,
                            if opts().exact_ml || n_codes != 20 { "" } else { "~" },
                            loglk,
                            d_max_change,
                            if b_converged { " (converged)" } else { "" },
                            clock_diff()
                        );
                    }
                    if let Some(l) = fp_log.as_mut() {
                        let _ = writeln!(l, "TreeLogLk\tLength{}\t{:.4}\tMaxChange\t{:.4}", i_round, loglk, d_max_change);
                    }
                    if i_round == 1 {
                        if reset_gtr {
                            ml::set_ml_gtr(&mut njt, freq_opt, fp_log.as_mut().map(|w| w as &mut dyn Write));
                        }
                        ml::set_ml_rates(&mut njt, n_rate_cats as i32);
                        io::log_ml_rates(fp_log.as_mut().map(|w| w as &mut dyn Write), &njt);
                    }
                    if b_converged {
                        break;
                    }
                    /* NB: upstream never updates dLastLogLk (kept for parity) */
                    let _ = &mut d_last_log_lk;
                }
            }

            if ml_nni_to_do > 0 {
                /* This may help us converge faster, and is fast */
                ml::optimize_all_branch_lengths(&mut njt);
                log_tree(&mut fp_log, "ML_Lengths1", &njt, &aln.names, &unique, b_quote);
            }

            let mut max_delta = 0.0;
            let mut b_converged = false;
            for i_ml_nni in 0..ml_nni_to_do {
                let changes = nni::nni(&mut njt, i_ml_nni as i32, ml_nni_to_do as i32, true, &mut nni_stats, &mut max_delta);
                log_tree(&mut fp_log, &format!("ML_NNI{}", i_ml_nni + 1), &njt, &aln.names, &unique, b_quote);
                let loglk = ml::tree_log_lk(&njt, None);
                let tld = opts().tree_log_lk_delta;
                let b_converged_here = (i_ml_nni > 0) && ((loglk < lastloglk + tld) || max_delta < tld);
                if verbose > 0 {
                    eprintln!(
                        "ML-NNI round {}: LogLk {}= {:.3} NNIs {} max delta {:.2} Time {:.2}{}",
                        i_ml_nni + 1,
                        if opts().exact_ml || n_codes != 20 { "" } else { "~" },
                        loglk,
                        changes,
                        max_delta,
                        clock_diff(),
                        if b_converged { " (final)" } else { "" }
                    );
                }
                if let Some(l) = fp_log.as_mut() {
                    let _ = writeln!(l, "TreeLogLk\tML_NNI{}\t{:.4}\tMaxChange\t{:.4}", i_ml_nni + 1, loglk, max_delta);
                }
                if b_converged {
                    break; /* we did our extra round */
                }
                if b_converged_here {
                    b_converged = true;
                }
                if b_converged || i_ml_nni == ml_nni_to_do - 2 {
                    /* last round uses high-accuracy seettings -- reset NNI stats to tone down heuristics */
                    nni_stats = nni::init_nni_stats(&njt);
                    if verbose > 0 {
                        eprintln!(
                            "Turning off heuristics for final round of ML NNIs{}",
                            if b_converged_here { " (converged)" } else { "" }
                        );
                    }
                    if let Some(l) = fp_log.as_mut() {
                        let _ = writeln!(
                            l,
                            "Turning off heuristics for final round of ML NNIs{}",
                            if b_converged_here { " (converged)" } else { "" }
                        );
                    }
                }
                lastloglk = loglk;
                if i_ml_nni == 0 && njt.rates.n_rate_categories == 1 {
                    if reset_gtr {
                        ml::set_ml_gtr(&mut njt, freq_opt, fp_log.as_mut().map(|w| w as &mut dyn Write));
                    }
                    ml::set_ml_rates(&mut njt, n_rate_cats as i32);
                    io::log_ml_rates(fp_log.as_mut().map(|w| w as &mut dyn Write), &njt);
                }
            }
            drop(nni_stats);

            /* This does not take long and improves the results */
            if ml_nni_to_do > 0 {
                ml::optimize_all_branch_lengths(&mut njt);
                log_tree(&mut fp_log, "ML_Lengths2", &njt, &aln.names, &unique, b_quote);
                if verbose > 0 || fp_log.is_some() {
                    let loglk = ml::tree_log_lk(&njt, None);
                    if verbose > 0 {
                        eprintln!(
                            "Optimize all lengths: LogLk {}= {:.3} Time {:.2}",
                            if opts().exact_ml || n_codes != 20 { "" } else { "~" },
                            loglk,
                            clock_diff()
                        );
                    }
                    if let Some(l) = fp_log.as_mut() {
                        let _ = writeln!(l, "TreeLogLk\tML_Lengths{}\t{:.4}", 2, loglk);
                        let _ = l.flush();
                    }
                }
            }

            /* Count bad splits and compute SH-like supports if desired */
            if (ml_nni_to_do > 0 && !opts().fastest) || n_bootstrap > 0 {
                nni::test_splits_ml(&mut njt, &mut splitcount, n_bootstrap as i32);
            }

            /* Compute gamma-based likelihood? */
            if opts().gamma_log_lk && n_rate_cats > 1 {
                let rates = ml::ml_site_rates(n_rate_cats as i32);
                let site_loglk = ml::ml_site_likelihoods_by_rate_mut(&mut njt, &rates, n_rate_cats as i32);
                let scale = ml::rescale_gamma_log_lk(
                    njt.n_pos,
                    n_rate_cats as i32,
                    &rates,
                    &site_loglk,
                    fp_log.as_mut().map(|w| w as &mut dyn Write),
                );
                for i in 0..njt.maxnodes as usize {
                    njt.branchlength[i] *= scale;
                }
            }
        } else {
            /* Minimum evolution supports */
            nni::test_splits_min_evo(&mut njt, &mut splitcount);
            if n_bootstrap > 0 {
                nni::reliability_nj(&mut njt, n_bootstrap as i32);
            }
        }

        {
            let mut s = format!(
                "Total time: {:.2} seconds Unique: {}/{} Bad splits: {}/{}",
                clock_diff(),
                njt.n_seq,
                aln.n_seq,
                splitcount.n_bad_splits,
                splitcount.n_splits
            );
            if splitcount.d_worst_delta_unconstrained > 0.0 {
                s.push_str(&format!(
                    " Worst {}delta-{} {:.3}",
                    if constraints.is_some() { "unconstrained " } else { "" },
                    if ml_nni_to_do > 0 || ml_len { "LogLk" } else { "Len" },
                    splitcount.d_worst_delta_unconstrained
                ));
            }
            s.push('\n');
            if njt.n_seq > 3 && njt.n_constraints > 0 {
                s.push_str(&format!(
                    "Violating constraints: {} both bad: {}",
                    splitcount.n_constraint_violations, splitcount.n_bad_both
                ));
                if splitcount.d_worst_delta_constrained > 0.0 {
                    s.push_str(&format!(
                        " Worst delta-{} due to constraints: {:.3}",
                        if ml_nni_to_do > 0 || ml_len { "LogLk" } else { "Len" },
                        splitcount.d_worst_delta_constrained
                    ));
                }
                s.push('\n');
            }
            let mut extra = String::new();
            {
                let d_n2 = njt.n_seq as f64 * njt.n_seq as f64;
                extra.push_str(&format!(
                    "Dist/N**2: by-profile {:.3} (out {:.3}) by-leaf {:.3} avg-prof {:.3}\n",
                    C::get(&C::PROFILE_OPS) as f64 / d_n2,
                    C::get(&C::OUTPROFILE_OPS) as f64 / d_n2,
                    C::get(&C::SEQ_OPS) as f64 / d_n2,
                    C::get(&C::PROFILE_AVG_OPS) as f64 / d_n2
                ));
                let n_close = C::get(&C::N_CLOSE_USED);
                let n_close2 = C::get(&C::N_CLOSE2_USED);
                let n_refresh = C::get(&C::N_REFRESH_TOP_HITS);
                if n_close > 0 || n_close2 > 0 || n_refresh > 0 {
                    extra.push_str(&format!(
                        "Top hits: close neighbors {}/{} 2nd-level {} refreshes {}",
                        n_close, njt.n_seq, n_close2, n_refresh
                    ));
                }
                if !opts().slow {
                    extra.push_str(&format!(
                        " Hill-climb: {} Update-best: {}\n",
                        C::get(&C::N_HILL_BETTER),
                        C::get(&C::N_VISIBLE_UPDATE)
                    ));
                }
                if nni_to_do > 0 || spr > 0 || ml_nni_to_do > 0 {
                    extra.push_str(&format!(
                        "NNI: {} SPR: {} ML-NNI: {}\n",
                        C::get(&C::N_NNI),
                        C::get(&C::N_SPR),
                        C::get(&C::N_ML_NNI)
                    ));
                }
                if ml_nni_to_do > 0 {
                    extra.push_str(&format!(
                        "Max-lk operations: lk {} posterior {}",
                        C::get(&C::N_LK_COMPUTE),
                        C::get(&C::N_POSTERIOR_COMPUTE)
                    ));
                    let ex = C::get(&C::N_AA_POSTERIOR_EXACT);
                    let ro = C::get(&C::N_AA_POSTERIOR_ROUGH);
                    if ex > 0 || ro > 0 {
                        extra.push_str(&format!(
                            " approximate-posteriors {:.2}%",
                            (100.0 * ro as f64) / (ex + ro) as f64
                        ));
                    }
                    if opts().ml_accuracy < 2 {
                        extra.push_str(&format!(" star-only {}", C::get(&C::N_STAR_TESTS)));
                    }
                    extra.push('\n');
                }
            }
            if verbose > 0 {
                eprint!("{}", s);
                if verbose > 1 {
                    eprint!("{}", extra);
                }
            }
            if let Some(l) = fp_log.as_mut() {
                let _ = l.write_all(s.as_bytes());
                let _ = l.write_all(extra.as_bytes());
                let _ = l.flush();
            }
        }
        io::print_nj(&mut fp_out.w, &njt, &aln.names, &unique, n_bootstrap > 0, b_quote);
        let _ = fp_out.w.flush();
        if let Some(l) = fp_log.as_mut() {
            let _ = writeln!(l, "TreeCompleted");
            let _ = l.flush();
        }
    }
    if let Some(l) = fp_log.as_mut() {
        let _ = l.flush();
    }
    let _ = fp_out.w.flush();
    0
}

fn set_opts_now(o: &Opts) {
    opts::set_opts(o.clone());
}

fn log_tree(
    fp_log: &mut Option<BufWriter<File>>,
    label: &str,
    nj: &Nj,
    names: &[Vec<u8>],
    unique: &Uniquify,
    quote: bool,
) {
    if let Some(l) = fp_log.as_mut() {
        io::log_tree(label, Some(l as &mut dyn Write), nj, names, unique, quote);
    }
}
