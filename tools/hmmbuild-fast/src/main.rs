use hmmbuild_fast::align::{align_sequences, format_alignment, AlignOpts, OutFormat};
use hmmbuild_fast::alphabet::Alphabet;
use hmmbuild_fast::emit::{emit, EmitOpts};
use hmmbuild_fast::fasta::read_fasta;
use hmmbuild_fast::ffi::{self, Device};
use hmmbuild_fast::hmm::HmmProfile;
use hmmbuild_fast::msa::{
    open_and_detect_format, parse_stockholm_block_flat, read_aligned_fasta_flat_reader,
    read_msas_from_reader, split_stockholm_blocks, FlatMsa,
};
use hmmbuild_fast::pool;
use hmmbuild_fast::profile_build::{
    build_profile_flat, BuildOpts, EffnMode, PriorMode, WeightMode,
};
use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;
use std::process;

fn main() {
    let args: Vec<String> = env::args().collect();
    let prog = Path::new(args.first().map(|s| s.as_str()).unwrap_or("hmmbuild-fast"))
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("hmmbuild-fast")
        .to_ascii_lowercase();

    let (mode, rest): (&str, &[String]) = if prog.contains("hmmalign") {
        ("hmmalign", &args[1..])
    } else if prog.contains("hmmemit") {
        ("hmmemit", &args[1..])
    } else if prog.contains("hmmbuild") && !prog.contains("hmmbuild-fast") {
        ("hmmbuild", &args[1..])
    } else if args.len() > 1 {
        match args[1].as_str() {
            "hmmbuild" | "build" => ("hmmbuild", &args[2..]),
            "hmmalign" | "align" => ("hmmalign", &args[2..]),
            "hmmemit" | "emit" => ("hmmemit", &args[2..]),
            "-h" | "--help" => {
                print_root_help();
                return;
            }
            "-V" | "--version" => {
                println!("hmmbuild-fast 0.2.0 (HMMER 3.4 compatible clean-room CLI)");
                return;
            }
            _ => ("hmmbuild", &args[1..]),
        }
    } else {
        print_root_help();
        return;
    };

    let res = match mode {
        "hmmbuild" => run_hmmbuild(rest),
        "hmmalign" => run_hmmalign(rest),
        "hmmemit" => run_hmmemit(rest),
        _ => Err(format!("unknown mode '{mode}'")),
    };

    if let Err(e) = res {
        eprintln!("Error: {e}");
        process::exit(1);
    }
}

fn print_root_help() {
    println!(
        "hmmbuild-fast 0.2.0 :: clean-room HMMER 3.4 profile suite\n\
         Usage:\n\
         \thmmbuild-fast hmmbuild [options] <hmmfile_out> <msafile>\n\
         \thmmbuild-fast hmmalign [options] <hmmfile> <seqfile>\n\
         \thmmbuild-fast hmmemit  [options] <hmmfile>\n\
         Extra flags: --device {{cpu,gpu,cuda}}  --simd {{auto,avx512,avx2,scalar}}"
    );
}

fn run_hmmbuild(args: &[String]) -> Result<(), String> {
    let mut opts = BuildOpts::default();
    let mut summary_file: Option<String> = None;
    let mut informat: Option<String> = None;
    let mut pos: Vec<String> = Vec::new();
    let mut i = 0;

    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => {
                println!(
                    "# hmmbuild :: profile HMM construction (hmmbuild-fast 0.2.0)\n\
                     Usage: hmmbuild [-options] <hmmfile_out> <msafile>\n\
                     Options: -n <s>, -o <f>, -O <f>, --amino, --dna, --rna, --fast, --hand,\n\
                       --symfrac <x>, --wpb, --wnone, --wgiven, --eent, --enone, --eset <x>,\n\
                       --ere <x>, --esigma <x>, --plaplace, --pnone, --cpu <n>, --informat <s>,\n\
                       --seed <n>, --device {{cpu,gpu,cuda}}, --simd {{auto,avx512,avx2,scalar}}"
                );
                return Ok(());
            }
            "-n" => {
                i += 1;
                opts.name = Some(req_val(args, i, "-n")?.to_string());
            }
            "-o" => {
                i += 1;
                summary_file = Some(req_val(args, i, "-o")?.to_string());
            }
            "-O" => {
                i += 1;
                let _ = req_val(args, i, "-O")?;
            }
            "--amino" => opts.alphabet = Some(Alphabet::Amino),
            "--dna" => opts.alphabet = Some(Alphabet::Dna),
            "--rna" => opts.alphabet = Some(Alphabet::Rna),
            "--fast" => opts.hand = false,
            "--hand" => opts.hand = true,
            "--symfrac" => {
                i += 1;
                opts.symfrac = parse_f64(req_val(args, i, "--symfrac")?, "--symfrac")?;
            }
            "--fragthresh" | "--wid" | "--eid" | "--popen" | "--pextend" | "--Eft" | "--w_beta" => {
                i += 1;
                let _ = req_val(args, i, a)?;
            }
            "--wpb" | "--wgsc" | "--wblosum" => opts.weight_mode = WeightMode::Pb,
            "--wnone" => opts.weight_mode = WeightMode::None,
            "--wgiven" => opts.weight_mode = WeightMode::Given,
            "--eent" | "--eclust" => opts.effn_mode = EffnMode::Entropy,
            "--enone" => opts.effn_mode = EffnMode::None,
            "--eset" => {
                i += 1;
                let v = parse_f64(req_val(args, i, "--eset")?, "--eset")?;
                opts.effn_mode = EffnMode::Set(v.to_bits());
            }
            "--ere" => {
                i += 1;
                opts.ere = Some(parse_f64(req_val(args, i, "--ere")?, "--ere")?);
            }
            "--esigma" => {
                i += 1;
                opts.esigma = parse_f64(req_val(args, i, "--esigma")?, "--esigma")?;
            }
            "--plaplace" => opts.prior_mode = PriorMode::Laplace,
            "--pnone" => opts.prior_mode = PriorMode::None,
            "--cpu" => {
                i += 1;
                opts.cpu = parse_usize(req_val(args, i, "--cpu")?, "--cpu")?;
            }
            "--informat" => {
                i += 1;
                informat = Some(req_val(args, i, "--informat")?.to_string());
            }
            "--seed" | "--EmL" | "--EmN" | "--EvL" | "--EvN" | "--EfL" | "--EfN"
            | "--w_length" | "--maxinsertlen" | "--mx" | "--mxfile" => {
                i += 1;
                let _ = req_val(args, i, a)?;
            }
            "--device" => {
                i += 1;
                opts.device = Device::parse(req_val(args, i, "--device")?)?;
            }
            "--simd" => {
                i += 1;
                opts.simd = ffi::parse_simd(req_val(args, i, "--simd")?)?;
            }
            "--singlemx" | "--stall" => {}
            _ if a.starts_with('-') => {
                return Err(format!("unrecognized hmmbuild option '{a}'"));
            }
            _ => pos.push(a.to_string()),
        }
        i += 1;
    }

    if pos.len() != 2 {
        return Err("usage: hmmbuild [options] <hmmfile_out> <msafile>".to_string());
    }

    let hmm_out = Path::new(&pos[0]);
    let msa_path = Path::new(&pos[1]);
    let default_name = msa_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unnamed")
        .to_string();
    let (fmt, mut stream, file_len) = open_and_detect_format(msa_path, informat.as_deref())?;

    type BuiltRow = (String, String, usize, usize, usize, f64);
    let built: Vec<Result<BuiltRow, String>> = match fmt.as_str() {
        "fasta" | "afa" | "a2m" => {
            let flat = read_aligned_fasta_flat_reader(stream, default_name, file_len, msa_path)?;
            let alen = flat.alen();
            vec![build_profile_flat(&flat, &opts).map(|prof| {
                (
                    prof.to_hmmer3_string(),
                    prof.name,
                    prof.nseq,
                    alen,
                    prof.length,
                    prof.effn,
                )
            })]
        }
        "stockholm" | "pfam" | "sto" => {
            let mut raw = Vec::with_capacity(file_len);
            stream
                .read_to_end(&mut raw)
                .map_err(|e| format!("failed to read MSA '{}': {e}", msa_path.display()))?;
            let blocks = split_stockholm_blocks(&raw);
            if blocks.is_empty() {
                return Err(format!("no alignments found in '{}'", msa_path.display()));
            }
            let multi = blocks.len() > 1;
            let indexed: Vec<(usize, &[u8])> = blocks.into_iter().enumerate().collect();
            let parsed_built: Vec<Result<Option<BuiltRow>, String>> =
                if multi && opts.cpu > 1 {
                    pool::parallel_map_with_state(
                        &indexed,
                        opts.cpu,
                        || (),
                        |_, &(idx, blk)| {
                            let Some(flat) = parse_stockholm_block_flat(blk, &default_name)? else {
                                return Ok(None);
                            };
                            let mut local_opts = opts.clone();
                            local_opts.cpu = 1;
                            if idx > 0 {
                                local_opts.name = None;
                            }
                            let alen = flat.alen();
                            build_profile_flat(&flat, &local_opts).map(|prof| {
                                Some((
                                    prof.to_hmmer3_string(),
                                    prof.name,
                                    prof.nseq,
                                    alen,
                                    prof.length,
                                    prof.effn,
                                ))
                            })
                        },
                    )
                } else {
                    indexed
                        .into_iter()
                        .map(|(idx, blk)| {
                            let Some(flat) = parse_stockholm_block_flat(blk, &default_name)? else {
                                return Ok(None);
                            };
                            let mut local_opts = opts.clone();
                            if multi && idx > 0 {
                                local_opts.name = None;
                            }
                            let alen = flat.alen();
                            build_profile_flat(&flat, &local_opts).map(|prof| {
                                Some((
                                    prof.to_hmmer3_string(),
                                    prof.name,
                                    prof.nseq,
                                    alen,
                                    prof.length,
                                    prof.effn,
                                ))
                            })
                        })
                        .collect()
                };
            let mut rows = Vec::with_capacity(parsed_built.len());
            for item in parsed_built {
                if let Some(row) = item? {
                    rows.push(Ok(row));
                }
            }
            if rows.is_empty() {
                return Err(format!("no alignments found in '{}'", msa_path.display()));
            }
            rows
        }
        _ => {
            let msas = read_msas_from_reader(stream, &default_name, Some(&fmt), msa_path)?;
            msas.iter()
                .enumerate()
                .map(|(idx, msa)| {
                    let mut local_opts = opts.clone();
                    if msas.len() > 1 && idx > 0 {
                        local_opts.name = None;
                    }
                    let flat = FlatMsa::from_msa(msa);
                    let alen = flat.alen();
                    build_profile_flat(&flat, &local_opts).map(|prof| {
                        (
                            prof.to_hmmer3_string(),
                            prof.name,
                            prof.nseq,
                            alen,
                            prof.length,
                            prof.effn,
                        )
                    })
                })
                .collect()
        }
    };

    let mut out_text = String::with_capacity(built.len() * 16_384);
    let mut summary = String::new();
    summary.push_str("# hmmbuild :: profile HMM construction (hmmbuild-fast 0.2.0)\n");
    summary.push_str("# idx  name                 nseq  alen  mlen     eff_n\n");

    for (idx, res) in built.into_iter().enumerate() {
        let (hmm_str, name, nseq, alen, mlen, effn) = res?;
        out_text.push_str(&hmm_str);
        summary.push_str(&format!(
            "{:<5} {:<20} {:>5} {:>5} {:>5} {:>9.2}\n",
            idx + 1,
            name,
            nseq,
            alen,
            mlen,
            effn
        ));
    }

    fs::write(hmm_out, out_text)
        .map_err(|e| format!("failed to write '{}': {e}", hmm_out.display()))?;

    if let Some(sf) = summary_file {
        fs::write(&sf, summary).map_err(|e| format!("failed to write '{sf}': {e}"))?;
    } else {
        let mut stdout = io::stdout().lock();
        let _ = stdout.write_all(summary.as_bytes());
    }
    Ok(())
}

fn run_hmmalign(args: &[String]) -> Result<(), String> {
    let mut opts = AlignOpts::default();
    let mut out_file: Option<String> = None;
    let mut pos: Vec<String> = Vec::new();
    let mut i = 0;

    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => {
                println!(
                    "# hmmalign :: align sequences to a profile HMM (hmmbuild-fast 0.2.0)\n\
                     Usage: hmmalign [-options] <hmmfile> <seqfile>\n\
                     Options: -o <f>, --trim, --amino, --dna, --rna, --mapali <f>,\n\
                       --informat <s>, --outformat {{stockholm,pfam,afa,a2m}}, --cpu <n>,\n\
                       --device {{cpu,gpu,cuda}}, --simd {{auto,avx512,avx2,scalar}}"
                );
                return Ok(());
            }
            "-o" => {
                i += 1;
                out_file = Some(req_val(args, i, "-o")?.to_string());
            }
            "--trim" => opts.trim = true,
            "--amino" => opts.alphabet = Some(Alphabet::Amino),
            "--dna" => opts.alphabet = Some(Alphabet::Dna),
            "--rna" => opts.alphabet = Some(Alphabet::Rna),
            "--mapali" | "--informat" => {
                i += 1;
                let _ = req_val(args, i, a)?;
            }
            "--outformat" => {
                i += 1;
                opts.outformat = OutFormat::parse(req_val(args, i, "--outformat")?)?;
            }
            "--cpu" => {
                i += 1;
                opts.cpu = parse_usize(req_val(args, i, "--cpu")?, "--cpu")?;
            }
            "--device" => {
                i += 1;
                opts.device = Device::parse(req_val(args, i, "--device")?)?;
            }
            "--simd" => {
                i += 1;
                opts.simd = ffi::parse_simd(req_val(args, i, "--simd")?)?;
            }
            _ if a.starts_with('-') => {
                return Err(format!("unrecognized hmmalign option '{a}'"));
            }
            _ => pos.push(a.to_string()),
        }
        i += 1;
    }

    if pos.len() != 2 {
        return Err("usage: hmmalign [options] <hmmfile> <seqfile>".to_string());
    }

    let hmm_path = Path::new(&pos[0]);
    let seq_path = Path::new(&pos[1]);
    let hmms = HmmProfile::read_file(hmm_path)?;
    let seqs = read_fasta(seq_path)?;
    let aligned = align_sequences(&hmms[0], &seqs, &opts)?;
    let text = format_alignment(&hmms[0], &aligned, opts.outformat);

    if let Some(of) = out_file {
        fs::write(&of, text).map_err(|e| format!("failed to write '{of}': {e}"))?;
    } else {
        let mut stdout = io::stdout().lock();
        stdout
            .write_all(text.as_bytes())
            .map_err(|e| format!("stdout write failed: {e}"))?;
    }
    Ok(())
}

fn run_hmmemit(args: &[String]) -> Result<(), String> {
    let mut opts = EmitOpts::default();
    let mut out_file: Option<String> = None;
    let mut pos: Vec<String> = Vec::new();
    let mut i = 0;

    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => {
                println!(
                    "# hmmemit :: sample sequences from a profile HMM (hmmbuild-fast 0.2.0)\n\
                     Usage: hmmemit [-options] <hmmfile>\n\
                     Options: -o <f>, -N <n>, -a, -c, -C, -p, -L <n>, --minl <x>, --minu <x>, --seed <n>"
                );
                return Ok(());
            }
            "-o" => {
                i += 1;
                out_file = Some(req_val(args, i, "-o")?.to_string());
            }
            "-N" => {
                i += 1;
                opts.count = parse_usize(req_val(args, i, "-N")?, "-N")?;
            }
            "-a" => opts.alignment = true,
            "-c" => opts.consensus = true,
            "-C" => opts.fancy_consensus = true,
            "-p" => opts.profile_mode = true,
            "-L" => {
                i += 1;
                opts.length = parse_usize(req_val(args, i, "-L")?, "-L")?;
            }
            "--minl" => {
                i += 1;
                opts.minl = parse_f64(req_val(args, i, "--minl")?, "--minl")?;
            }
            "--minu" => {
                i += 1;
                opts.minu = parse_f64(req_val(args, i, "--minu")?, "--minu")?;
            }
            "--seed" => {
                i += 1;
                opts.seed = parse_u64(req_val(args, i, "--seed")?, "--seed")?;
            }
            "--local" | "--unilocal" | "--glocal" | "--uniglocal" => {}
            "--device" | "--simd" => {
                i += 1;
                let _ = req_val(args, i, a)?;
            }
            _ if a.starts_with('-') => {
                return Err(format!("unrecognized hmmemit option '{a}'"));
            }
            _ => pos.push(a.to_string()),
        }
        i += 1;
    }

    if pos.len() != 1 {
        return Err("usage: hmmemit [options] <hmmfile>".to_string());
    }

    let hmms = HmmProfile::read_file(Path::new(&pos[0]))?;
    let text = emit(&hmms[0], &opts);

    if let Some(of) = out_file {
        fs::write(&of, text).map_err(|e| format!("failed to write '{of}': {e}"))?;
    } else {
        let mut stdout = io::stdout().lock();
        stdout
            .write_all(text.as_bytes())
            .map_err(|e| format!("stdout write failed: {e}"))?;
    }
    Ok(())
}

fn req_val<'a>(args: &'a [String], i: usize, flag: &str) -> Result<&'a str, String> {
    args.get(i)
        .map(|s| s.as_str())
        .ok_or_else(|| format!("option '{flag}' requires an argument"))
}

fn parse_f64(s: &str, flag: &str) -> Result<f64, String> {
    s.parse::<f64>()
        .map_err(|e| format!("invalid float for '{flag}': '{s}' ({e})"))
}

fn parse_usize(s: &str, flag: &str) -> Result<usize, String> {
    s.parse::<usize>()
        .map_err(|e| format!("invalid integer for '{flag}': '{s}' ({e})"))
}

fn parse_u64(s: &str, flag: &str) -> Result<u64, String> {
    s.parse::<u64>()
        .map_err(|e| format!("invalid integer for '{flag}': '{s}' ({e})"))
}
