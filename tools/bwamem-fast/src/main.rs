//! bwamem-fast: drop-in `bwa index` / `bwa mem` (BWA 0.7.17-r1188 compatible).

mod bntseq;
mod bwt;
mod gpu;
mod index;
mod ksw;
mod mem;
mod opt;
mod pair;
mod pipeline;
mod prof;
mod sais;
mod seqio;
mod sw_batch;
mod sw_wide;
mod util;

use opt::*;
use std::io::Write;

pub const PACKAGE_VERSION: &str = "0.7.17-r1188";
pub const FAST_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Minimal GNU getopt (with argument permutation) for single-char options.
pub struct GetOpt {
    pub opts: Vec<(char, Option<String>)>,
    pub free: Vec<String>,
}

pub fn getopt(args: &[String], spec: &str) -> Result<GetOpt, String> {
    let mut takes = std::collections::HashMap::new();
    let sb: Vec<char> = spec.chars().collect();
    let mut i = 0;
    while i < sb.len() {
        let c = sb[i];
        let arg = i + 1 < sb.len() && sb[i + 1] == ':';
        takes.insert(c, arg);
        i += if arg { 2 } else { 1 };
    }
    let mut opts = Vec::new();
    let mut free = Vec::new();
    let mut k = 0;
    while k < args.len() {
        let a = &args[k];
        if a == "--" {
            free.extend(args[k + 1..].iter().cloned());
            break;
        }
        if a.len() > 1 && a.starts_with('-') {
            let cs: Vec<char> = a[1..].chars().collect();
            let mut j = 0;
            while j < cs.len() {
                let c = cs[j];
                match takes.get(&c) {
                    None => return Err(format!("invalid option -- '{}'", c)),
                    Some(false) => {
                        opts.push((c, None));
                        j += 1;
                    }
                    Some(true) => {
                        let rest: String = cs[j + 1..].iter().collect();
                        if !rest.is_empty() {
                            opts.push((c, Some(rest)));
                        } else {
                            k += 1;
                            if k >= args.len() {
                                return Err(format!("option requires an argument -- '{}'", c));
                            }
                            opts.push((c, Some(args[k].clone())));
                        }
                        j = cs.len();
                    }
                }
            }
        } else {
            free.push(a.clone());
        }
        k += 1;
    }
    Ok(GetOpt { opts, free })
}

/// C strtol(base 10): returns (value, rest)
pub fn strtol(s: &str) -> (i64, &str) {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() && (b[i] == b' ' || (9..=13).contains(&b[i])) {
        i += 1;
    }
    let st = i;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    let ds = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if i == ds {
        return (0, s);
    }
    (s[st..i].parse::<i64>().unwrap_or(0), &s[i..])
}

pub fn atoi(s: &str) -> i32 {
    strtol(s).0 as i32
}

/// C strtod (decimal subset): returns (value, rest)
pub fn strtod(s: &str) -> (f64, &str) {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() && (b[i] == b' ' || (9..=13).contains(&b[i])) {
        i += 1;
    }
    let st = i;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    let mut nd = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
        nd += 1;
    }
    if i < b.len() && b[i] == b'.' {
        i += 1;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
            nd += 1;
        }
    }
    if nd == 0 {
        return (0.0, s);
    }
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        let mut j = i + 1;
        if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
            j += 1;
        }
        let es = j;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        if j > es {
            i = j;
        }
    }
    (s[st..i].parse::<f64>().unwrap_or(0.0), &s[i..])
}

pub fn atof(s: &str) -> f64 {
    strtod(s).0
}

#[inline]
fn punct_digit(p: &str) -> bool {
    let b = p.as_bytes();
    b.len() >= 2 && b[0].is_ascii_punctuation() && b[1].is_ascii_digit()
}

fn bwa_escape(s: &str) -> String {
    let mut out = String::new();
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        if c == '\\' {
            match it.next() {
                Some('t') => out.push('\t'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some(o) => out.push(o),
                None => break,
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn insert_header(s: &str, hdr: Option<String>) -> Option<String> {
    if !s.starts_with('@') {
        return hdr;
    }
    match hdr {
        Some(h) => Some(format!("{}\n{}", h, bwa_escape(s))),
        None => Some(bwa_escape(s)),
    }
}

fn idx_infer_prefix(hint: &str) -> Option<String> {
    let p64 = format!("{}.64", hint);
    if std::path::Path::new(&format!("{}.bwt", p64)).exists() {
        return Some(p64);
    }
    if std::path::Path::new(&format!("{}.bwt", hint)).exists() {
        return Some(hint.to_string());
    }
    None
}

#[derive(PartialEq, Clone, Copy, Debug)]
pub enum Device {
    Auto,
    Cuda,
    Cpu,
}

fn usage_main() {
    eprintln!();
    eprintln!("Program: bwamem-fast (native BWA-MEM; alignment via Burrows-Wheeler transformation)");
    eprintln!("Version: {} (bwamem-fast {})", PACKAGE_VERSION, FAST_VERSION);
    eprintln!("Original: bwa by Heng Li <lh3@sanger.ac.uk>; please cite arXiv:1303.3997");
    eprintln!();
    eprintln!("Usage:   bwa <command> [options]");
    eprintln!();
    eprintln!("Command: index         index sequences in the FASTA format");
    eprintln!("         mem           BWA-MEM algorithm");
    eprintln!("         version       print version number");
    eprintln!();
    eprintln!("Extra:   --device cpu|cuda|gpu|auto   select the compute device for `mem` [cpu]");
    eprintln!("         --info                   print CPU/GPU dispatch information and exit");
    eprintln!();
}

fn main() {
    prof::init();
    let args: Vec<String> = std::env::args().collect();
    // pull out long options
    let mut device: Option<Device> = None;
    let mut info = false;
    let mut rest: Vec<String> = Vec::new();
    let mut i = 1;
    while i < args.len() {
        let a = &args[i];
        if a == "--info" {
            info = true;
        } else if a == "--device" && i + 1 < args.len() {
            device = Some(parse_device(&args[i + 1]));
            i += 1;
        } else if let Some(v) = a.strip_prefix("--device=") {
            device = Some(parse_device(v));
        } else {
            rest.push(a.clone());
        }
        i += 1;
    }
    let device = device.unwrap_or_else(|| {
        if let Ok(v) = std::env::var("BWAMEM_FAST_DEVICE") {
            parse_device(&v)
        } else if std::env::var("BWAMEM_FAST_GPU").map(|v| matches!(v.as_str(), "1" | "true" | "yes")).unwrap_or(false) {
            Device::Cuda
        } else {
            Device::Cpu
        }
    });
    if info {
        print_info(device);
        if rest.is_empty() {
            return;
        }
    }
    if rest.is_empty() {
        usage_main();
        std::process::exit(1);
    }
    let pg = {
        let mut s = format!("@PG\tID:bwa\tPN:bwa\tVN:{}\tCL:{}", PACKAGE_VERSION, args[0]);
        for a in &args[1..] {
            s.push(' ');
            s.push_str(a);
        }
        s
    };
    let rc = match rest[0].as_str() {
        "mem" => main_mem(&rest[1..], &pg, device),
        "index" => index::main_index(&rest[1..]),
        "version" => {
            println!("{}", PACKAGE_VERSION);
            0
        }
        _ => {
            eprintln!("[main] unrecognized command '{}'", rest[0]);
            1
        }
    };
    prof::report();
    if rc == 0 && rest[0] != "version" {
        eprintln!("[main] Version: {} (bwamem-fast {})", PACKAGE_VERSION, FAST_VERSION);
        let cl: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
        eprintln!("[main] CMD: {}", cl.join(" "));
        eprintln!("[main] Real time: {:.3} sec; CPU: {:.3} sec", util::realtime(), util::cputime());
    }
    std::process::exit(rc);
}

fn parse_device(s: &str) -> Device {
    match s {
        "cuda" | "gpu" => Device::Cuda,
        "cpu" => Device::Cpu,
        "auto" => Device::Auto,
        _ => {
            eprintln!("[E::main] unknown --device '{}' (cpu|cuda|gpu|auto)", s);
            std::process::exit(1);
        }
    }
}

fn print_info(device: Device) {
    eprintln!("bwamem-fast {} (BWA-MEM {} compatible)", FAST_VERSION, PACKAGE_VERSION);
    #[cfg(target_arch = "x86_64")]
    {
        eprintln!(
            "cpu: avx512bw={} avx2={} popcnt={} sse4.2={}",
            is_x86_feature_detected!("avx512bw"),
            is_x86_feature_detected!("avx2"),
            is_x86_feature_detected!("popcnt"),
            is_x86_feature_detected!("sse4.2")
        );
    }
    eprintln!("cpu kernel: {}", ksw_simd_name());
    match gpu::probe(device) {
        Some(d) => eprintln!("gpu: {}", d),
        None => eprintln!("gpu: none (CPU path)"),
    }
}

pub fn ksw_simd_name() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512bw") {
            return "avx512bw";
        }
        if is_x86_feature_detected!("avx2") {
            return "avx2";
        }
    }
    "scalar"
}

fn main_mem(argv: &[String], pg: &str, device: Device) -> i32 {
    let mut opt = MemOpt::default();
    // opt0: which options were explicitly set
    let mut set = std::collections::HashSet::<&'static str>::new();
    let mut verbose = 3;
    let mut ignore_alt = false;
    let mut no_mt_io = false;
    let mut fixed_chunk_size: i64 = -1;
    let mut rg_line: Option<String> = None;
    let mut rg_id = String::new();
    let mut hdr_line: Option<String> = None;
    let mut mode: Option<String> = None;
    let mut copy_comment = false;
    let mut out_path: Option<String> = None;
    let mut pes0: Option<[pair::PeStat; 4]> = None;
    let g = match getopt(argv, "51qpaMCSPVYjuk:c:v:s:r:t:R:A:B:O:E:U:w:L:d:T:Q:D:m:I:N:o:f:W:x:G:h:y:K:X:H:F:") {
        Ok(g) => g,
        Err(e) => {
            eprintln!("bwa mem: {}", e);
            return 1;
        }
    };
    for (c, v) in &g.opts {
        let v = v.as_deref().unwrap_or("");
        match c {
            'k' => {
                opt.min_seed_len = atoi(v);
                set.insert("k");
            }
            '1' => no_mt_io = true,
            'x' => mode = Some(v.to_string()),
            'w' => {
                opt.w = atoi(v);
                set.insert("w");
            }
            'A' => {
                opt.a = atoi(v);
                set.insert("a");
            }
            'B' => {
                opt.b = atoi(v);
                set.insert("b");
            }
            'T' => {
                opt.t = atoi(v);
                set.insert("T");
            }
            'U' => {
                opt.pen_unpaired = atoi(v);
                set.insert("U");
            }
            't' => {
                opt.n_threads = atoi(v).max(1);
            }
            'P' => opt.flag |= MEM_F_NOPAIRING,
            'a' => opt.flag |= MEM_F_ALL,
            'p' => opt.flag |= MEM_F_PE | MEM_F_SMARTPE,
            'M' => opt.flag |= MEM_F_NO_MULTI,
            'S' => opt.flag |= MEM_F_NO_RESCUE,
            'Y' => opt.flag |= MEM_F_SOFTCLIP,
            'V' => opt.flag |= MEM_F_REF_HDR,
            '5' => opt.flag |= MEM_F_PRIMARY5 | MEM_F_KEEP_SUPP_MAPQ,
            'q' => opt.flag |= MEM_F_KEEP_SUPP_MAPQ,
            'u' => opt.flag |= MEM_F_XB,
            'c' => {
                opt.max_occ = atoi(v);
                set.insert("c");
            }
            'd' => {
                opt.zdrop = atoi(v);
                set.insert("d");
            }
            'v' => verbose = atoi(v),
            'j' => ignore_alt = true,
            'r' => {
                opt.split_factor = atof(v) as f32;
                set.insert("r");
            }
            'D' => {
                opt.drop_ratio = atof(v) as f32;
                set.insert("D");
            }
            'm' => {
                opt.max_matesw = atoi(v);
                set.insert("m");
            }
            's' => {
                opt.split_width = atoi(v);
                set.insert("s");
            }
            'G' => {
                opt.max_chain_gap = atoi(v);
                set.insert("G");
            }
            'N' => {
                opt.max_chain_extend = atoi(v);
                set.insert("N");
            }
            'o' | 'f' => out_path = Some(v.to_string()),
            'W' => {
                opt.min_chain_weight = atoi(v);
                set.insert("W");
            }
            'y' => {
                opt.max_mem_intv = strtol(v).0 as u64;
                set.insert("y");
            }
            'C' => copy_comment = true,
            'K' => fixed_chunk_size = atoi(v) as i64,
            'X' => opt.mask_level = atof(v) as f32,
            'F' => {}
            'h' => {
                let (x, p) = strtol(v);
                opt.max_xa_hits = x as i32;
                opt.max_xa_hits_alt = x as i32;
                if punct_digit(p) {
                    opt.max_xa_hits_alt = strtol(&p[1..]).0 as i32;
                }
            }
            'Q' => {
                opt.mapq_coef_len = atoi(v) as f32;
                opt.mapq_coef_fac = if opt.mapq_coef_len > 0.0 { (opt.mapq_coef_len as f64).ln() as i32 } else { 0 };
            }
            'O' => {
                set.insert("o_del");
                set.insert("o_ins");
                let (x, p) = strtol(v);
                opt.o_del = x as i32;
                opt.o_ins = x as i32;
                if punct_digit(p) {
                    opt.o_ins = strtol(&p[1..]).0 as i32;
                }
            }
            'E' => {
                set.insert("e_del");
                set.insert("e_ins");
                let (x, p) = strtol(v);
                opt.e_del = x as i32;
                opt.e_ins = x as i32;
                if punct_digit(p) {
                    opt.e_ins = strtol(&p[1..]).0 as i32;
                }
            }
            'L' => {
                set.insert("clip5");
                set.insert("clip3");
                let (x, p) = strtol(v);
                opt.pen_clip5 = x as i32;
                opt.pen_clip3 = x as i32;
                if punct_digit(p) {
                    opt.pen_clip3 = strtol(&p[1..]).0 as i32;
                }
            }
            'R' => {
                if !v.starts_with("@RG") {
                    eprintln!("[E::bwa_set_rg] the read group line is not started with @RG");
                    return 1;
                }
                if v.contains('\t') {
                    eprintln!("[E::bwa_set_rg] the read group line contained literal <tab> characters -- replace with escaped tabs: \\t");
                    return 1;
                }
                let l = bwa_escape(v);
                match l.find("\tID:") {
                    None => {
                        eprintln!("[E::bwa_set_rg] no ID within the read group line");
                        return 1;
                    }
                    Some(p) => {
                        let id: String = l[p + 4..].chars().take_while(|&c| c != '\t' && c != '\n').collect();
                        if id.len() + 1 > 256 {
                            eprintln!("[E::bwa_set_rg] @RG:ID is longer than 255 characters");
                            return 1;
                        }
                        rg_id = id;
                    }
                }
                rg_line = Some(l);
            }
            'H' => {
                if !v.starts_with('@') {
                    if let Ok(txt) = std::fs::read_to_string(v) {
                        for line in txt.lines() {
                            hdr_line = insert_header(line, hdr_line);
                        }
                    }
                } else {
                    hdr_line = insert_header(v, hdr_line);
                }
            }
            'I' => {
                let mut p = [pair::PeStat { failed: true, ..Default::default() }; 4];
                p[1].failed = false;
                let (avg, r) = strtod(v);
                p[1].avg = avg;
                p[1].std = avg * 0.1;
                let mut r = r;
                if punct_digit(r) {
                    let (s, r2) = strtod(&r[1..]);
                    p[1].std = s;
                    r = r2;
                }
                p[1].high = (p[1].avg + 4.0 * p[1].std + 0.499) as i32;
                p[1].low = (p[1].avg - 4.0 * p[1].std + 0.499) as i32;
                if p[1].low < 1 {
                    p[1].low = 1;
                }
                if punct_digit(r) {
                    let (h, r2) = strtod(&r[1..]);
                    p[1].high = (h + 0.499) as i32;
                    r = r2;
                }
                if punct_digit(r) {
                    let (l, _r2) = strtod(&r[1..]);
                    p[1].low = (l + 0.499) as i32;
                }
                if verbose >= 3 {
                    eprintln!(
                        "[M::main_mem] mean insert size: {:.3}, stddev: {:.3}, max: {}, min: {}",
                        p[1].avg, p[1].std, p[1].high, p[1].low
                    );
                }
                pes0 = Some(p);
            }
            _ => return 1,
        }
    }
    if let Some(l) = rg_line.take() {
        hdr_line = insert_header(&l, hdr_line);
    }
    let free = &g.free;
    if free.len() < 2 || free.len() > 3 {
        mem_usage(&opt);
        return 1;
    }
    if let Some(m) = &mode {
        match m.as_str() {
            "intractg" => {
                if !set.contains("o_del") {
                    opt.o_del = 16;
                }
                if !set.contains("o_ins") {
                    opt.o_ins = 16;
                }
                if !set.contains("b") {
                    opt.b = 9;
                }
                if !set.contains("clip5") {
                    opt.pen_clip5 = 5;
                }
                if !set.contains("clip3") {
                    opt.pen_clip3 = 5;
                }
            }
            "pacbio" | "pbref" | "ont2d" => {
                for (k, f) in [("o_del", 0), ("e_del", 1), ("o_ins", 2), ("e_ins", 3), ("b", 4)] {
                    if !set.contains(k) {
                        match f {
                            0 => opt.o_del = 1,
                            1 => opt.e_del = 1,
                            2 => opt.o_ins = 1,
                            3 => opt.e_ins = 1,
                            _ => opt.b = 1,
                        }
                    }
                }
                if !set.contains("r") {
                    opt.split_factor = 10.0;
                }
                let ont = m == "ont2d";
                if !set.contains("W") {
                    opt.min_chain_weight = if ont { 20 } else { 40 };
                }
                if !set.contains("k") {
                    opt.min_seed_len = if ont { 14 } else { 17 };
                }
                if !set.contains("clip5") {
                    opt.pen_clip5 = 0;
                }
                if !set.contains("clip3") {
                    opt.pen_clip3 = 0;
                }
            }
            _ => {
                eprintln!("[E::main_mem] unknown read type '{}'", m);
                return 1;
            }
        }
    } else if set.contains("a") {
        if !set.contains("b") {
            opt.b *= opt.a;
        }
        if !set.contains("T") {
            opt.t *= opt.a;
        }
        if !set.contains("o_del") {
            opt.o_del *= opt.a;
        }
        if !set.contains("e_del") {
            opt.e_del *= opt.a;
        }
        if !set.contains("o_ins") {
            opt.o_ins *= opt.a;
        }
        if !set.contains("e_ins") {
            opt.e_ins *= opt.a;
        }
        if !set.contains("d") {
            opt.zdrop *= opt.a;
        }
        if !set.contains("clip5") {
            opt.pen_clip5 *= opt.a;
        }
        if !set.contains("clip3") {
            opt.pen_clip3 *= opt.a;
        }
        if !set.contains("U") {
            opt.pen_unpaired *= opt.a;
        }
    }
    opt.mat = fill_scmat(opt.a, opt.b);

    // load index
    let t0 = util::realtime();
    let prefix = match idx_infer_prefix(&free[0]) {
        Some(p) => p,
        None => {
            eprintln!("[E::bwa_idx_load_from_disk] fail to locate the index files");
            return 1;
        }
    };
    let bwt = match bwt::Bwt::restore(&prefix) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("[E::bwa_idx_load] {}: {}", prefix, e);
            return 1;
        }
    };
    let mut bns = match bntseq::Bns::restore(&prefix) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("[E::bns_restore] {}: {}", prefix, e);
            return 1;
        }
    };
    let n_alt = bns.anns.iter().filter(|a| a.is_alt).count();
    if verbose >= 3 {
        eprintln!("[M::bwa_idx_load_from_disk] read {} ALT contigs", n_alt);
    }
    let pac = match bntseq::Bns::load_pac(&prefix, bns.l_pac) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("[E::bwa_idx_load] {}.pac: {}", prefix, e);
            return 1;
        }
    };
    if ignore_alt {
        for a in bns.anns.iter_mut() {
            a.is_alt = false;
        }
    }
    if verbose >= 3 {
        eprintln!("[M::main_mem] loaded index in {:.2} sec", util::realtime() - t0);
    }
    // inputs
    let ks1 = match seqio::KStream::open(&free[1]) {
        Ok(k) => k,
        Err(_) => {
            eprintln!("[E::main_mem] fail to open file `{}'.", free[1]);
            return 1;
        }
    };
    let mut ks1 = seqio::KSeq::new(ks1);
    let mut ks2: Option<seqio::KSeq> = None;
    if free.len() == 3 {
        if opt.flag & MEM_F_PE != 0 {
            if verbose >= 2 {
                eprintln!("[W::main_mem] when '-p' is in use, the second query file is ignored.");
            }
        } else {
            match seqio::KStream::open(&free[2]) {
                Ok(k) => ks2 = Some(seqio::KSeq::new(k)),
                Err(_) => {
                    eprintln!("[E::main_mem] fail to open file `{}'.", free[2]);
                    return 1;
                }
            }
            opt.flag |= MEM_F_PE;
        }
    }
    // output
    let out: Box<dyn Write + Send> = match &out_path {
        Some(p) => match std::fs::File::create(p) {
            Ok(f) => Box::new(f),
            Err(e) => {
                eprintln!("[E::main_mem] fail to open `{}': {}", p, e);
                return 1;
            }
        },
        None => Box::new(std::io::stdout()),
    };
    let mut out = std::io::BufWriter::with_capacity(8 << 20, out);
    // header
    {
        let mut n_sq = 0;
        if let Some(h) = &hdr_line {
            let mut p = 0;
            while let Some(k) = h[p..].find("@SQ\t") {
                let at = p + k;
                if at == 0 || h.as_bytes()[at - 1] == b'\n' {
                    n_sq += 1;
                }
                p = at + 4;
            }
        }
        let mut hs = String::new();
        if n_sq == 0 {
            for a in &bns.anns {
                hs.push_str(&format!("@SQ\tSN:{}\tLN:{}", a.name, a.len));
                hs.push_str(if a.is_alt { "\tAH:*\n" } else { "\n" });
            }
        } else if n_sq != bns.n_seqs && verbose >= 2 {
            eprintln!(
                "[W::bwa_print_sam_hdr] {} @SQ lines provided with -H; {} sequences in the index. Continue anyway.",
                n_sq, bns.n_seqs
            );
        }
        if let Some(h) = &hdr_line {
            hs.push_str(h);
            hs.push('\n');
        }
        hs.push_str(pg);
        hs.push('\n');
        if out.write_all(hs.as_bytes()).is_err() {
            return 1;
        }
    }
    let gpu_dev = gpu::open(device, &bwt, &bns, &pac, verbose);
    if device == Device::Cuda && gpu_dev.is_none() {
        eprintln!("[E::main_mem] --device cuda requested but no usable CUDA device/library was found");
        return 1;
    }
    let actual_chunk_size: i64 = if fixed_chunk_size > 0 { fixed_chunk_size } else { opt.chunk_size as i64 * opt.n_threads as i64 };
    let rg_bytes = rg_id.into_bytes();
    let ctx = mem::Ctx { opt: &opt, bwt: &bwt, bns: &bns, pac: &pac, rg_id: &rg_bytes };
    let mut eng = pipeline::Engine {
        ctx,
        auxs: (0..opt.n_threads).map(|_| mem::Aux::default()).collect(),
        verbose,
        gpu: gpu_dev.as_ref(),
    };
    let opt_ref = &opt;
    let mut n_processed: i64 = 0;
    let pes0_ref = pes0.as_ref();
    let read_batch = |ks1: &mut seqio::KSeq, ks2: &mut Option<seqio::KSeq>| -> Vec<mem::Read> {
        let mut seqs = seqio::bseq_read(actual_chunk_size, ks1, ks2.as_mut());
        if !copy_comment {
            for s in seqs.iter_mut() {
                s.comment = None;
            }
        }
        if verbose >= 3 && !seqs.is_empty() {
            let size: usize = seqs.iter().map(|s| s.seq.len()).sum();
            eprintln!("[M::process] read {} sequences ({} bp)...", seqs.len(), size);
        }
        seqs
    };
    let write_batch = |out: &mut std::io::BufWriter<Box<dyn Write + Send>>, seqs: Vec<mem::Read>| -> bool {
        for s in &seqs {
            if out.write_all(&s.sam).is_err() {
                return false;
            }
        }
        true
    };
    if no_mt_io {
        loop {
            let mut seqs = read_batch(&mut ks1, &mut ks2);
            if seqs.is_empty() {
                break;
            }
            eng.process_batch(opt_ref, n_processed, &mut seqs, pes0_ref);
            n_processed += seqs.len() as i64;
            if !write_batch(&mut out, seqs) {
                eprintln!("[E::main_mem] write error");
                return 1;
            }
        }
    } else {
        let ok = std::thread::scope(|sc| {
            let (tx_in, rx_in) = std::sync::mpsc::sync_channel::<Vec<mem::Read>>(1);
            let (tx_out, rx_out) = std::sync::mpsc::sync_channel::<Vec<mem::Read>>(2);
            sc.spawn(move || loop {
                let seqs = read_batch(&mut ks1, &mut ks2);
                let done = seqs.is_empty();
                if tx_in.send(seqs).is_err() || done {
                    break;
                }
            });
            let writer = sc.spawn(move || {
                let mut ok = true;
                for seqs in rx_out {
                    if ok && !write_batch(&mut out, seqs) {
                        ok = false;
                    }
                }
                ok && out.flush().is_ok()
            });
            for mut seqs in rx_in {
                if seqs.is_empty() {
                    break;
                }
                eng.process_batch(opt_ref, n_processed, &mut seqs, pes0_ref);
                n_processed += seqs.len() as i64;
                if tx_out.send(seqs).is_err() {
                    break;
                }
            }
            drop(tx_out);
            writer.join().unwrap_or(false)
        });
        if !ok {
            eprintln!("[E::main_mem] write error");
            return 1;
        }
        return 0;
    }
    if out.flush().is_err() {
        return 1;
    }
    0
}

fn mem_usage(opt: &MemOpt) {
    let o = opt;
    eprintln!();
    eprintln!("Usage: bwa mem [options] <idxbase> <in1.fq> [in2.fq]");
    eprintln!();
    eprintln!("Algorithm options:");
    eprintln!();
    eprintln!("       -t INT        number of threads [{}]", o.n_threads);
    eprintln!("       -k INT        minimum seed length [{}]", o.min_seed_len);
    eprintln!("       -w INT        band width for banded alignment [{}]", o.w);
    eprintln!("       -d INT        off-diagonal X-dropoff [{}]", o.zdrop);
    eprintln!("       -r FLOAT      look for internal seeds inside a seed longer than {{-k}} * FLOAT [{}]", o.split_factor);
    eprintln!("       -y INT        seed occurrence for the 3rd round seeding [{}]", o.max_mem_intv);
    eprintln!("       -c INT        skip seeds with more than INT occurrences [{}]", o.max_occ);
    eprintln!("       -D FLOAT      drop chains shorter than FLOAT fraction of the longest overlapping chain [{:.2}]", o.drop_ratio);
    eprintln!("       -W INT        discard a chain if seeded bases shorter than INT [0]");
    eprintln!("       -m INT        perform at most INT rounds of mate rescues for each read [{}]", o.max_matesw);
    eprintln!("       -S            skip mate rescue");
    eprintln!("       -P            skip pairing; mate rescue performed unless -S also in use");
    eprintln!();
    eprintln!("Scoring options:");
    eprintln!();
    eprintln!("       -A INT        score for a sequence match, which scales options -TdBOELU unless overridden [{}]", o.a);
    eprintln!("       -B INT        penalty for a mismatch [{}]", o.b);
    eprintln!("       -O INT[,INT]  gap open penalties for deletions and insertions [{},{}]", o.o_del, o.o_ins);
    eprintln!("       -E INT[,INT]  gap extension penalty; a gap of size k cost '{{-O}} + {{-E}}*k' [{},{}]", o.e_del, o.e_ins);
    eprintln!("       -L INT[,INT]  penalty for 5'- and 3'-end clipping [{},{}]", o.pen_clip5, o.pen_clip3);
    eprintln!("       -U INT        penalty for an unpaired read pair [{}]", o.pen_unpaired);
    eprintln!();
    eprintln!("       -x STR        read type. Setting -x changes multiple parameters unless overridden [null]");
    eprintln!("                     pacbio: -k17 -W40 -r10 -A1 -B1 -O1 -E1 -L0  (PacBio reads to ref)");
    eprintln!("                     ont2d: -k14 -W20 -r10 -A1 -B1 -O1 -E1 -L0  (Oxford Nanopore 2D-reads to ref)");
    eprintln!("                     intractg: -B9 -O16 -L5  (intra-species contigs to ref)");
    eprintln!();
    eprintln!("Input/output options:");
    eprintln!();
    eprintln!("       -p            smart pairing (ignoring in2.fq)");
    eprintln!("       -R STR        read group header line such as '@RG\\tID:foo\\tSM:bar' [null]");
    eprintln!("       -H STR/FILE   insert STR to header if it starts with @; or insert lines in FILE [null]");
    eprintln!("       -o FILE       sam file to output results to [stdout]");
    eprintln!("       -j            treat ALT contigs as part of the primary assembly (i.e. ignore <idxbase>.alt file)");
    eprintln!("       -5            for split alignment, take the alignment with the smallest coordinate as primary");
    eprintln!("       -q            don't modify mapQ of supplementary alignments");
    eprintln!("       -K INT        process INT input bases in each batch regardless of nThreads (for reproducibility) []");
    eprintln!();
    eprintln!("       -v INT        verbosity level: 1=error, 2=warning, 3=message, 4+=debugging [3]");
    eprintln!("       -T INT        minimum score to output [{}]", o.t);
    eprintln!("       -h INT[,INT]  if there are <INT hits with score >80% of the max score, output all in XA [{},{}]", o.max_xa_hits, o.max_xa_hits_alt);
    eprintln!("       -a            output all alignments for SE or unpaired PE");
    eprintln!("       -C            append FASTA/FASTQ comment to SAM output");
    eprintln!("       -V            output the reference FASTA header in the XR tag");
    eprintln!("       -Y            use soft clipping for supplementary alignments");
    eprintln!("       -M            mark shorter split hits as secondary");
    eprintln!();
    eprintln!("       -I FLOAT[,FLOAT[,INT[,INT]]]");
    eprintln!("                     specify the mean, standard deviation (10% of the mean if absent), max");
    eprintln!("                     (4 sigma from the mean if absent) and min of the insert size distribution.");
    eprintln!("                     FR orientation only. [inferred]");
    eprintln!();
    eprintln!("Extra (bwamem-fast): --device cpu|cuda|gpu|auto [cpu]   --info");
    eprintln!();
}
