use crate::io::{
    format_phylip_name, open_output_writer, parse_msa_datasets, MenuReader, MsaDataset,
};
use rayon::prelude::*;
use std::fs;
use std::io::{self, Write};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeqbootMode {
    Bootstrap,
    Jackknife,
    Permute,
    Rewrite,
}

impl SeqbootMode {
    fn next(self) -> Self {
        match self {
            Self::Bootstrap => Self::Jackknife,
            Self::Jackknife => Self::Permute,
            Self::Permute => Self::Rewrite,
            Self::Rewrite => Self::Bootstrap,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Bootstrap => "Bootstrap",
            Self::Jackknife => "Delete-half jackknife",
            Self::Permute => "Permute species for each character",
            Self::Rewrite => "Rewrite data",
        }
    }
}

#[derive(Clone, Debug)]
pub struct SeqbootConfig {
    pub input_path: String,
    pub output_path: String,
    pub mode: SeqbootMode,
    pub sample_frac: f64, // default 1.0 for bootstrap, 0.5 for jackknife
    pub custom_frac: bool,
    pub block_size: usize,
    pub replicates: usize,
    pub weights_only: bool,
    pub interleaved: bool,
    pub seed: u64,
    pub print_data: bool,
    pub print_progress: bool,
    pub interactive: bool,
}

impl Default for SeqbootConfig {
    fn default() -> Self {
        Self {
            input_path: "infile".to_string(),
            output_path: "outfile".to_string(),
            mode: SeqbootMode::Bootstrap,
            sample_frac: 1.0,
            custom_frac: false,
            block_size: 1,
            replicates: 100,
            weights_only: false,
            interleaved: true,
            seed: 5,
            print_data: false,
            print_progress: true,
            interactive: true,
        }
    }
}

pub fn print_help() {
    println!(
        "seqboot-fast (phylip-fast 0.2.0) - Multi-threaded PHYLIP bootstrap / jackknife / permute\n\
         \n\
         Usage:\n\
           seqboot-fast                        Interactive PHYLIP 3.697 stdin menu (reads infile)\n\
           seqboot-fast [OPTIONS]              Non-interactive mode when I/O or mode flags given\n\
         \n\
         Options:\n\
           -i, --input <FILE>       Input PHYLIP alignment (default: infile)\n\
           -o, --output <FILE>      Output multi-dataset file (default: outfile)\n\
           -t, --threads <N>        Number of worker threads\n\
               --mode <M>           bootstrap (default), jackknife, permute, rewrite\n\
           -r, --replicates <R>     Number of replicates (default: 100)\n\
               --block <B>          Block size for block-bootstrap (default: 1)\n\
               --fraction <F>       Sampling fraction (default: 1.0 bootstrap, 0.5 jackknife)\n\
               --seed <ODD>         Odd random seed (default: 5)\n\
               --sequential         Input/output sequential format (default: interleaved)\n\
               --weights-only       Write replicate site weights instead of full alignments\n\
           -y, --non-interactive    Skip interactive menu\n\
           -h, --help               Show this help\n\
           -V, --version            Show version"
    );
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut cfg = SeqbootConfig::default();
    let mut i = 0;
    let mut explicit_cli = false;

    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            "-V" | "--version" => {
                println!("phylip-fast 0.2.0 (seqboot)");
                return Ok(());
            }
            "-i" | "--input" => {
                i += 1;
                cfg.input_path = args.get(i).ok_or("missing value for --input")?.clone();
                explicit_cli = true;
            }
            "-o" | "--output" => {
                i += 1;
                cfg.output_path = args.get(i).ok_or("missing value for --output")?.clone();
                explicit_cli = true;
            }
            "-t" | "--threads" => {
                i += 1;
                let _ = args.get(i).ok_or("missing value for --threads")?;
            }
            "--mode" => {
                i += 1;
                let m = args.get(i).ok_or("missing value for --mode")?.to_ascii_lowercase();
                cfg.mode = match m.as_str() {
                    "bootstrap" | "boot" => SeqbootMode::Bootstrap,
                    "jackknife" | "jack" => SeqbootMode::Jackknife,
                    "permute" | "perm" => SeqbootMode::Permute,
                    "rewrite" => SeqbootMode::Rewrite,
                    _ => return Err(format!("unknown seqboot mode '{}'", m)),
                };
                explicit_cli = true;
            }
            "-r" | "--replicates" => {
                i += 1;
                cfg.replicates = args
                    .get(i)
                    .ok_or("missing value for --replicates")?
                    .parse()
                    .map_err(|_| "invalid --replicates")?;
                if cfg.replicates == 0 {
                    return Err("--replicates must be >= 1".to_string());
                }
                explicit_cli = true;
            }
            "--block" => {
                i += 1;
                cfg.block_size = args
                    .get(i)
                    .ok_or("missing value for --block")?
                    .parse()
                    .map_err(|_| "invalid --block")?;
                if cfg.block_size == 0 {
                    return Err("--block must be >= 1".to_string());
                }
                explicit_cli = true;
            }
            "--fraction" => {
                i += 1;
                cfg.sample_frac = args
                    .get(i)
                    .ok_or("missing value for --fraction")?
                    .parse()
                    .map_err(|_| "invalid --fraction")?;
                if !(cfg.sample_frac > 0.0 && cfg.sample_frac <= 10.0) {
                    return Err("--fraction must be in (0, 10]".to_string());
                }
                cfg.custom_frac = true;
                explicit_cli = true;
            }
            "--seed" => {
                i += 1;
                cfg.seed = args
                    .get(i)
                    .ok_or("missing value for --seed")?
                    .parse()
                    .map_err(|_| "invalid --seed")?;
                explicit_cli = true;
            }
            "--sequential" => {
                cfg.interleaved = false;
                explicit_cli = true;
            }
            "--weights-only" => {
                cfg.weights_only = true;
                explicit_cli = true;
            }
            "-y" | "--non-interactive" => {
                explicit_cli = true;
            }
            other => return Err(format!("unknown option for seqboot: {}", other)),
        }
        i += 1;
    }

    cfg.interactive = !explicit_cli;

    let raw_data = fs::read(&cfg.input_path)
        .map_err(|e| format!("cannot open input file '{}': {}", cfg.input_path, e))?;
    if raw_data.is_empty() {
        return Err(format!("input file '{}' is empty", cfg.input_path));
    }

    let mut menu = if cfg.interactive {
        Some(MenuReader::new())
    } else {
        None
    };

    let (mut out_writer, out_path) =
        open_output_writer("seqboot", &cfg.output_path, cfg.interactive, menu.as_mut())?;

    if cfg.interactive {
        let m = menu.as_mut().unwrap();
        loop {
            print_menu(&cfg);
            let line = m.read_line_trimmed()?;
            let ch = line.chars().next().unwrap_or('\0').to_ascii_uppercase();
            match ch {
                'Y' => break,
                'D' => {}
                'J' => {
                    cfg.mode = cfg.mode.next();
                    if !cfg.custom_frac {
                        cfg.sample_frac = if cfg.mode == SeqbootMode::Jackknife {
                            0.5
                        } else {
                            1.0
                        };
                    }
                }
                '%' => {
                    cfg.custom_frac = !cfg.custom_frac;
                    if cfg.custom_frac {
                        let pct = m.read_f64("Percentage of characters to sample (e.g. 50)?")?;
                        if pct <= 0.0 {
                            return Err("sampling percentage must be positive".to_string());
                        }
                        cfg.sample_frac = pct / 100.0;
                    } else {
                        cfg.sample_frac = if cfg.mode == SeqbootMode::Jackknife {
                            0.5
                        } else {
                            1.0
                        };
                    }
                }
                'B' => {
                    cfg.block_size = m.read_usize("Block size?")?;
                }
                'R' => {
                    cfg.replicates = m.read_usize("Number of replicates?")?;
                }
                'W' | 'C' => {}
                'S' => cfg.weights_only = !cfg.weights_only,
                'I' => cfg.interleaved = !cfg.interleaved,
                '0' => {}
                '1' => cfg.print_data = !cfg.print_data,
                '2' => cfg.print_progress = !cfg.print_progress,
                _ => return Err(format!("invalid menu option '{}'", line)),
            }
        }
        if cfg.mode != SeqbootMode::Rewrite {
            cfg.seed = m.read_odd_seed()?;
        }
    } else if !cfg.custom_frac && cfg.mode == SeqbootMode::Jackknife {
        cfg.sample_frac = 0.5;
    }

    let datasets = parse_msa_datasets(&raw_data, cfg.interleaved, 1)?;
    let ds = &datasets[0];

    let reps = if cfg.mode == SeqbootMode::Rewrite {
        1
    } else {
        cfg.replicates
    };

    // Precompute formatted 10-char taxon names once
    let padded_names: Vec<[u8; 10]> = ds
        .names
        .iter()
        .map(|s| {
            let f = format_phylip_name(s);
            let mut arr = [b' '; 10];
            let b = f.as_bytes();
            arr[..b.len().min(10)].copy_from_slice(&b[..b.len().min(10)]);
            arr
        })
        .collect();

    // Stream replicates in bounded parallel batches to keep peak RSS low while preserving
    // byte-exact deterministic ordering across thread counts (1t == 16t).
    let batch_size = (rayon::current_num_threads() * 4).clamp(16, 64);
    let mut batch_bufs: Vec<Vec<u8>> = Vec::with_capacity(batch_size);
    let mut rep_start = 0usize;
    while rep_start < reps {
        let rep_end = (rep_start + batch_size).min(reps);
        batch_bufs.clear();
        (rep_start..rep_end)
            .into_par_iter()
            .map(|rep_idx| render_replicate(ds, &padded_names, &cfg, rep_idx))
            .collect_into_vec(&mut batch_bufs);
        for buf in &batch_bufs {
            out_writer.write_all(buf).map_err(|e| e.to_string())?;
        }
        rep_start = rep_end;
    }
    out_writer.flush().map_err(|e| e.to_string())?;

    if cfg.print_progress {
        println!("\nOutput written to file \"{}\"\n\nDone.\n", out_path);
    }

    Ok(())
}

fn print_menu(cfg: &SeqbootConfig) {
    println!("\nBootstrapping algorithm, version 3.697\n");
    println!("Settings for this run:");
    println!("  D      Sequence, Morph, Rest., Gene Freqs?  Molecular sequences");
    println!(
        "  J  Bootstrap, Jackknife, Permute, Rewrite?  {}",
        cfg.mode.label()
    );
    println!(
        "  %    Regular or altered sampling fraction?  {}",
        if cfg.custom_frac {
            format!("{:.1}%", cfg.sample_frac * 100.0)
        } else {
            "regular".to_string()
        }
    );
    println!(
        "  B      Block size for block-bootstrapping?  {}",
        if cfg.block_size == 1 {
            "1 (regular bootstrap)".to_string()
        } else {
            format!("{}", cfg.block_size)
        }
    );
    println!("  R                     How many replicates?  {}", cfg.replicates);
    println!("  W              Read weights of characters?  No");
    println!("  C                Read categories of sites?  No");
    println!(
        "  S     Write out data sets or just weights?  {}",
        if cfg.weights_only {
            "Weights"
        } else {
            "Data sets"
        }
    );
    println!(
        "  I             Input sequences interleaved?  {}",
        if cfg.interleaved { "Yes" } else { "No, sequential" }
    );
    println!("  0      Terminal type (IBM PC, ANSI, none)?  ANSI");
    println!(
        "  1       Print out the data at start of run  {}",
        if cfg.print_data { "Yes" } else { "No" }
    );
    println!(
        "  2     Print indications of progress of run  {}",
        if cfg.print_progress { "Yes" } else { "No" }
    );
    println!("\n  Y to accept these or type the letter for one to change");
    let _ = io::stdout().flush();
}

/// Deterministic fast SplitMix64 PRNG seeded per replicate for exact thread-count invariance.
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    fn from_seed_and_rep(seed: u64, rep: usize) -> Self {
        let mut z = seed
            .wrapping_add((rep as u64).wrapping_mul(0x9e3779b97f4a7c15))
            .wrapping_add(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        Self(z ^ (z >> 31))
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_bounded(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

fn render_replicate(
    ds: &MsaDataset,
    padded_names: &[[u8; 10]],
    cfg: &SeqbootConfig,
    rep_idx: usize,
) -> Vec<u8> {
    let ntaxa = ds.ntaxa;
    let nsites = ds.nsites;
    let block = cfg.block_size.max(1).min(nsites);
    let n_blocks = (nsites + block - 1) / block;
    let mut rng = SplitMix64::from_seed_and_rep(cfg.seed, rep_idx);

    if cfg.weights_only {
        let mut weights = vec![0usize; nsites];
        match cfg.mode {
            SeqbootMode::Bootstrap => {
                let draws = ((n_blocks as f64) * cfg.sample_frac).round().max(1.0) as usize;
                for _ in 0..draws {
                    let b = rng.next_bounded(n_blocks);
                    let start = b * block;
                    let end = (start + block).min(nsites);
                    for p in start..end {
                        weights[p] += 1;
                    }
                }
            }
            SeqbootMode::Jackknife => {
                let keep = ((n_blocks as f64) * cfg.sample_frac)
                    .round()
                    .clamp(1.0, n_blocks as f64) as usize;
                let mut order: Vec<usize> = (0..n_blocks).collect();
                for i in 0..keep {
                    let j = i + rng.next_bounded(n_blocks - i);
                    order.swap(i, j);
                }
                for &b in &order[..keep] {
                    let start = b * block;
                    let end = (start + block).min(nsites);
                    for p in start..end {
                        weights[p] = 1;
                    }
                }
            }
            _ => {
                weights.fill(1);
            }
        }
        let mut out = Vec::with_capacity(nsites * 2 + 16);
        for (idx, &w) in weights.iter().enumerate() {
            if idx > 0 && idx % 60 == 0 {
                out.push(b'\n');
            }
            let ch = if w < 10 {
                b'0' + (w as u8)
            } else if w < 36 {
                b'A' + ((w - 10) as u8)
            } else {
                b'Z'
            };
            out.push(ch);
        }
        out.push(b'\n');
        return out;
    }

    // Build sampled column list or permuted matrix
    match cfg.mode {
        SeqbootMode::Permute => {
            // Permute taxa independently within each column
            let mut rep_seqs: Vec<Vec<u8>> = (0..ntaxa).map(|_| vec![0u8; nsites]).collect();
            let mut perm: Vec<usize> = (0..ntaxa).collect();
            for col in 0..nsites {
                for i in (1..ntaxa).rev() {
                    let j = rng.next_bounded(i + 1);
                    perm.swap(i, j);
                }
                for t in 0..ntaxa {
                    rep_seqs[t][col] = ds.seqs[perm[t]][col];
                }
            }
            format_msa_buffer(padded_names, &rep_seqs, nsites, cfg.interleaved)
        }
        _ => {
            let cols: Vec<usize> = match cfg.mode {
                SeqbootMode::Bootstrap => {
                    let draws = ((n_blocks as f64) * cfg.sample_frac).round().max(1.0) as usize;
                    let mut v = Vec::with_capacity(draws * block);
                    for _ in 0..draws {
                        let b = rng.next_bounded(n_blocks);
                        let start = b * block;
                        let end = (start + block).min(nsites);
                        for p in start..end {
                            v.push(p);
                        }
                    }
                    // Preserve exact original length when regular bootstrap with block==1
                    if !cfg.custom_frac && block == 1 {
                        v.truncate(nsites);
                    }
                    v
                }
                SeqbootMode::Jackknife => {
                    let keep = ((n_blocks as f64) * cfg.sample_frac)
                        .round()
                        .clamp(1.0, n_blocks as f64) as usize;
                    let mut order: Vec<usize> = (0..n_blocks).collect();
                    for i in 0..keep {
                        let j = i + rng.next_bounded(n_blocks - i);
                        order.swap(i, j);
                    }
                    order[..keep].sort_unstable();
                    let mut v = Vec::with_capacity(keep * block);
                    for &b in &order[..keep] {
                        let start = b * block;
                        let end = (start + block).min(nsites);
                        for p in start..end {
                            v.push(p);
                        }
                    }
                    v
                }
                SeqbootMode::Rewrite => (0..nsites).collect(),
                SeqbootMode::Permute => unreachable!(),
            };
            format_msa_from_cols(padded_names, &ds.seqs, &cols, cfg.interleaved)
        }
    }
}

fn format_msa_from_cols(
    padded_names: &[[u8; 10]],
    seqs: &[Vec<u8>],
    cols: &[usize],
    interleaved: bool,
) -> Vec<u8> {
    let ntaxa = padded_names.len();
    let out_sites = cols.len();
    let est = 32 + ntaxa * (out_sites + out_sites / 10 + 24);
    let mut out = Vec::with_capacity(est);

    let _ = write!(&mut out, "{:5}{:6}\n", ntaxa, out_sites);

    if interleaved {
        let mut pos = 0usize;
        while pos < out_sites {
            let block_end = (pos + 60).min(out_sites);
            for t in 0..ntaxa {
                if pos == 0 {
                    out.extend_from_slice(&padded_names[t]);
                    out.push(b' ');
                } else {
                    out.extend_from_slice(b"           ");
                }
                let seq = &seqs[t];
                let mut c = pos;
                while c < block_end {
                    let chunk_end = (c + 10).min(block_end);
                    for &col in &cols[c..chunk_end] {
                        out.push(seq[col]);
                    }
                    if chunk_end < block_end || chunk_end < out_sites {
                        out.push(b' ');
                    }
                    c = chunk_end;
                }
                out.push(b'\n');
            }
            pos = block_end;
            if pos < out_sites {
                out.push(b'\n');
            }
        }
    } else {
        for t in 0..ntaxa {
            out.extend_from_slice(&padded_names[t]);
            let seq = &seqs[t];
            let mut pos = 0usize;
            while pos < out_sites {
                let line_end = (pos + 60).min(out_sites);
                if pos > 0 {
                    out.extend_from_slice(b"          ");
                }
                let start_len = out.len();
                let chunk_len = line_end - pos;
                out.reserve(chunk_len + 1);
                out.extend(cols[pos..line_end].iter().map(|&c| seq[c]));
                debug_assert_eq!(out.len(), start_len + chunk_len);
                out.push(b'\n');
                pos = line_end;
            }
        }
    }
    out
}

fn format_msa_buffer(
    padded_names: &[[u8; 10]],
    seqs: &[Vec<u8>],
    out_sites: usize,
    interleaved: bool,
) -> Vec<u8> {
    let cols: Vec<usize> = (0..out_sites).collect();
    format_msa_from_cols(padded_names, seqs, &cols, interleaved)
}
