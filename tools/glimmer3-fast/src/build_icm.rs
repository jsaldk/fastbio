//! Parallel packed-u32 radix-partitioned `build-icm` implementation.
//! Builds 100% binary-compatible Glimmer 3.02 `.icm` models.

use std::fs::File;
use std::io::{self, BufWriter};

use rayon::prelude::*;

use crate::dna::{
    codons_to_masks, parse_codon_list, read_fasta_from_reader, stop_codons_for_table,
};
use crate::icm::{max_nodes_for_depth, write_icm_binary, write_icm_text, SparseIcmNode};

const DEFAULT_DEPTH: usize = 7;
const DEFAULT_WIDTH: usize = 12;
const DEFAULT_PERIOD: usize = 3;
const SAMPLE_SIZE_BOUND: f64 = 400.0;
const MIN_PROB_FLOOR: f64 = 6.25e-7;

pub struct BuildIcmConfig {
    pub depth: usize,
    pub width: usize,
    pub period: usize,
    pub reverse: bool,
    pub text_output: bool,
    pub no_stops: bool,
    pub verbose: u32,
    pub stop_codons: Vec<u8>,
    pub output_path: String,
}

fn print_help() {
    eprintln!(
        "USAGE:  build-icm [options] output_file < input-file\n\
         \n\
         Read sequences from standard input and output to output_file\n\
         the interpolated context model built from them.\n\
         If <output-file> is \"-\", then output goes to standard output.\n\
         \n\
         Options:\n\
          -d, --depth <num>        Set depth of model to <num> (default 7)\n\
          -F, --no_stops           Ignore input strings with in-frame stop codons\n\
          -h, --help               Print this message\n\
          -p, --period <num>       Set period of model to <num> (default 3)\n\
          -r, --reverse            Use the reverse of input strings to build the model\n\
          -t, --text               Output model as text (for debugging only)\n\
          -v, --verbose <num>      Set verbose level\n\
          -w, --width <num>        Set length of model window to <num> (default 12)\n\
          -z, --trans_table <num>  Use GenBank translation table for stop codons\n\
          -Z, --stop_codons <list> Comma-separated stop codons\n\
          --threads <num>          Number of worker threads"
    );
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut depth = DEFAULT_DEPTH;
    let mut width = DEFAULT_WIDTH;
    let mut period = DEFAULT_PERIOD;
    let mut reverse = false;
    let mut text_output = false;
    let mut no_stops = false;
    let mut verbose = 0u32;
    let mut trans_table = 11u32;
    let mut custom_stops: Option<Vec<u8>> = None;
    let mut positional = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            "-d" | "--depth" => {
                i += 1;
                let v = args.get(i).ok_or("Missing argument for -d/--depth")?;
                depth = v
                    .parse::<usize>()
                    .map_err(|_| format!("Bad model depth value {:?}", v))?;
            }
            "-w" | "--width" => {
                i += 1;
                let v = args.get(i).ok_or("Missing argument for -w/--width")?;
                width = v
                    .parse::<usize>()
                    .map_err(|_| format!("Bad model width value {:?}", v))?;
            }
            "-p" | "--period" => {
                i += 1;
                let v = args.get(i).ok_or("Missing argument for -p/--period")?;
                period = v
                    .parse::<usize>()
                    .map_err(|_| format!("Bad model period value {:?}", v))?;
            }
            "-v" | "--verbose" => {
                i += 1;
                let v = args.get(i).ok_or("Missing argument for -v/--verbose")?;
                verbose = v
                    .parse::<u32>()
                    .map_err(|_| format!("Bad verbose value {:?}", v))?;
            }
            "-z" | "--trans_table" => {
                i += 1;
                let v = args.get(i).ok_or("Missing argument for -z/--trans_table")?;
                trans_table = v
                    .parse::<u32>()
                    .map_err(|_| format!("Bad translation table {:?}", v))?;
            }
            "-Z" | "--stop_codons" => {
                i += 1;
                let v = args.get(i).ok_or("Missing argument for -Z/--stop_codons")?;
                custom_stops = Some(parse_codon_list(v)?);
            }
            "-F" | "--no_stops" => no_stops = true,
            "-r" | "--reverse" => reverse = true,
            "-t" | "--text" => text_output = true,
            _ if a.starts_with('-') && a != "-" => {
                // Support compact short flags like -d3 or -w12 or -rF.
                if a.starts_with("-d") && a.len() > 2 {
                    depth = a[2..]
                        .parse::<usize>()
                        .map_err(|_| format!("Bad model depth value {:?}", &a[2..]))?;
                } else if a.starts_with("-w") && a.len() > 2 {
                    width = a[2..]
                        .parse::<usize>()
                        .map_err(|_| format!("Bad model width value {:?}", &a[2..]))?;
                } else if a.starts_with("-p") && a.len() > 2 {
                    period = a[2..]
                        .parse::<usize>()
                        .map_err(|_| format!("Bad model period value {:?}", &a[2..]))?;
                } else if a.starts_with("-v") && a.len() > 2 {
                    verbose = a[2..]
                        .parse::<u32>()
                        .map_err(|_| format!("Bad verbose value {:?}", &a[2..]))?;
                } else {
                    return Err(format!("Unrecognized option: {}", a));
                }
            }
            _ => positional.push(a.to_string()),
        }
        i += 1;
    }

    if positional.len() != 1 {
        return Err("USAGE: build-icm [options] output_file < input-file".to_string());
    }
    if !(1..=14).contains(&depth) {
        return Err(format!("Bad model depth value \"{}\"", depth));
    }
    if !(2..=32).contains(&width) {
        return Err(format!("Bad model width value \"{}\"", width));
    }
    if depth >= width {
        return Err(format!(
            "Model depth ({}) must be less than window width ({})",
            depth, width
        ));
    }
    if period < 1 {
        return Err(format!("Bad model period value \"{}\"", period));
    }

    let stop_codons = match custom_stops {
        Some(v) => v,
        None => stop_codons_for_table(trans_table)?,
    };

    let cfg = BuildIcmConfig {
        depth,
        width,
        period,
        reverse,
        text_output,
        no_stops,
        verbose,
        stop_codons,
        output_path: positional.remove(0),
    };

    let stdin = io::stdin();
    let records = read_fasta_from_reader(stdin.lock())
        .map_err(|e| format!("Failed to read training FASTA from stdin: {}", e))?;
    if records.is_empty() {
        return Err("No training sequences provided on stdin".to_string());
    }

    let num_nodes = max_nodes_for_depth(cfg.depth)
        .ok_or_else(|| format!("Depth {} exceeds supported maximum", cfg.depth))?;

    let sparse_trees = build_trees(&records, &cfg, num_nodes)?;

    if cfg.output_path == "-" {
        let stdout = io::stdout();
        let lock = stdout.lock();
        if cfg.text_output {
            write_icm_text(lock, cfg.width, cfg.depth, cfg.period, num_nodes, &sparse_trees)
        } else {
            write_icm_binary(lock, cfg.width, cfg.depth, cfg.period, num_nodes, &sparse_trees)
        }
        .map_err(|e| format!("Failed writing ICM to stdout: {}", e))?;
    } else {
        let f = File::create(&cfg.output_path)
            .map_err(|e| format!("Cannot open output file {:?}: {}", cfg.output_path, e))?;
        let bw = BufWriter::with_capacity(256 * 1024, f);
        if cfg.text_output {
            write_icm_text(bw, cfg.width, cfg.depth, cfg.period, num_nodes, &sparse_trees)
        } else {
            write_icm_binary(bw, cfg.width, cfg.depth, cfg.period, num_nodes, &sparse_trees)
        }
        .map_err(|e| format!("Failed writing ICM to {:?}: {}", cfg.output_path, e))?;
    }

    Ok(())
}

/// Fast error function approximation (Abramowitz & Stegun 7.1.26, max err 1.5e-7).
#[inline]
fn erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    sign * y
}

/// Exact CDF of chi-square distribution with 3 degrees of freedom:
/// `P(Chi2_3 <= x) = erf(sqrt(x/2)) - sqrt(2*x/pi) * exp(-x/2)`.
#[inline]
fn chi2_cdf_df3(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 60.0 {
        return 1.0;
    }
    let s = (0.5 * x).sqrt();
    let val = erf_approx(s) - (2.0 * x / std::f64::consts::PI).sqrt() * (-0.5 * x).exp();
    val.clamp(0.0, 1.0)
}

#[inline]
fn compute_probs_and_lambda(
    counts: &[u32; 4],
    parent_probs: Option<&[f64; 4]>,
) -> [f64; 4] {
    let total: u32 = counts[0] + counts[1] + counts[2] + counts[3];
    if total == 0 {
        return match parent_probs {
            Some(p) => *p,
            None => [0.25, 0.25, 0.25, 0.25],
        };
    }
    let n = total as f64;
    let emp = [
        counts[0] as f64 / n,
        counts[1] as f64 / n,
        counts[2] as f64 / n,
        counts[3] as f64 / n,
    ];

    let mut probs = match parent_probs {
        None => emp,
        Some(par) => {
            let lam = if n >= SAMPLE_SIZE_BOUND {
                1.0
            } else {
                // Chi-square statistic against parent distribution.
                let mut chi2 = 0.0f64;
                for b in 0..4 {
                    let exp_c = n * par[b];
                    if exp_c > 1e-12 {
                        let d = counts[b] as f64 - exp_c;
                        chi2 += (d * d) / exp_c;
                    }
                }
                let conf = chi2_cdf_df3(chi2);
                (n / SAMPLE_SIZE_BOUND) * conf
            };
            let one_m = 1.0 - lam;
            [
                lam * emp[0] + one_m * par[0],
                lam * emp[1] + one_m * par[1],
                lam * emp[2] + one_m * par[2],
                lam * emp[3] + one_m * par[3],
            ]
        }
    };

    // Apply tiny floor matching Glimmer3 log-probability clamp for zero counts.
    let mut sum = 0.0f64;
    for p in &mut probs {
        if *p < MIN_PROB_FLOOR {
            *p = MIN_PROB_FLOOR;
        }
        sum += *p;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for p in &mut probs {
            *p *= inv;
        }
    }
    probs
}

/// Trait abstracting packed window words (`u32` for `width <= 16`, `u64` for `17..=32`).
trait WinWord: Copy + Send + Sync {
    fn zero() -> Self;
    fn from_u64(v: u64) -> Self;
    fn to_u64(self) -> u64;
}

impl WinWord for u32 {
    #[inline(always)]
    fn zero() -> Self {
        0
    }
    #[inline(always)]
    fn from_u64(v: u64) -> Self {
        v as u32
    }
    #[inline(always)]
    fn to_u64(self) -> u64 {
        self as u64
    }
}

impl WinWord for u64 {
    #[inline(always)]
    fn zero() -> Self {
        0
    }
    #[inline(always)]
    fn from_u64(v: u64) -> Self {
        v
    }
    #[inline(always)]
    fn to_u64(self) -> u64 {
        self
    }
}

/// Pack windows into `W` (`u32` for `width <= 16`, `u64` for `17..=32`; 2 bits/base).
fn extract_windows<W: WinWord>(
    records: &[crate::dna::FastaRecord],
    cfg: &BuildIcmConfig,
) -> Vec<Vec<W>> {
    let w = cfg.width;
    let p = cfg.period;
    let mask: u64 = if w == 32 { !0u64 } else { (1u64 << (2 * w)) - 1 };
    let (fwd_stops, _) = codons_to_masks(&cfg.stop_codons);

    let per_rec: Vec<Vec<Vec<W>>> = records
        .par_iter()
        .map(|rec| {
            let mut local = vec![Vec::new(); p];
            let seq = &rec.seq;
            if seq.len() < w {
                return local;
            }
            if cfg.no_stops {
                let mut pos = 0usize;
                while pos + 3 <= seq.len() {
                    let b0 = base_strict(seq[pos]);
                    let b1 = base_strict(seq[pos + 1]);
                    let b2 = base_strict(seq[pos + 2]);
                    if b0 < 4 && b1 < 4 && b2 < 4 {
                        let c = (b0 << 4) | (b1 << 2) | b2;
                        if (fwd_stops & (1u64 << c)) != 0 && pos + 3 < seq.len() {
                            return local;
                        }
                    }
                    pos += 3;
                }
            }

            let n = seq.len();
            let mut win = 0u64;
            let mut valid_run = 0usize;
            for idx in 0..n {
                let raw = if cfg.reverse { seq[n - 1 - idx] } else { seq[idx] };
                let b = base_strict(raw);
                if b < 4 {
                    win = ((win << 2) | (b as u64)) & mask;
                    valid_run += 1;
                    if valid_run >= w {
                        let tree_idx = (idx + 1) % p;
                        local[tree_idx].push(W::from_u64(win));
                    }
                } else {
                    valid_run = 0;
                    win = 0;
                }
            }
            local
        })
        .collect();

    let mut totals = vec![0usize; p];
    for r in &per_rec {
        for t in 0..p {
            totals[t] += r[t].len();
        }
    }
    let mut by_period: Vec<Vec<W>> = totals.into_iter().map(Vec::with_capacity).collect();
    for r in per_rec {
        for (t, v) in r.into_iter().enumerate() {
            by_period[t].extend_from_slice(&v);
        }
    }
    by_period
}

#[inline(always)]
fn base_strict(b: u8) -> u8 {
    match b | 0x20 {
        b'a' => 0,
        b'c' => 1,
        b'g' => 2,
        b't' | b'u' => 3,
        _ => 4,
    }
}

/// Compute target counts `[4]` and 4x4 joint counts `[ctx_len][16]` for all available context positions
/// using stack-allocated arrays (zero heap allocations per tree node).
    type JointTables = ([u32; 4], [(usize, usize); 32], [[u32; 16]; 32], usize);
fn count_joint_tables<W: WinWord>(
    windows: &[W],
    ctx_len: usize,
    avail_mask: u32,
) -> JointTables {
    let mut avail_positions = [(0usize, 0usize); 32];
    let mut m = 0usize;
    for pos in 0..ctx_len {
        if (avail_mask & (1u32 << pos)) != 0 {
            avail_positions[m] = (pos, 2 * (ctx_len - pos));
            m += 1;
        }
    }

    // Parallel chunk reduction for large slices (top levels of tree).
    if windows.len() >= 32_768 && m > 0 {
        let (tot_y, tot_xy) = windows
            .par_chunks(16_384)
            .map(|chunk| {
                let mut y = [0u32; 4];
                let mut xy = [[0u32; 16]; 32];
                for &win_w in chunk {
                    let win = win_w.to_u64();
                    let tb = (win & 3) as usize;
                    y[tb] += 1;
                    for (k, &(_, shift)) in avail_positions[..m].iter().enumerate() {
                        let xb = ((win >> shift) & 3) as usize;
                        xy[k][(xb << 2) | tb] += 1;
                    }
                }
                (y, xy)
            })
            .reduce(
                || ([0u32; 4], [[0u32; 16]; 32]),
                |(mut y1, mut xy1), (y2, xy2)| {
                    for b in 0..4 {
                        y1[b] += y2[b];
                    }
                    for k in 0..m {
                        for j in 0..16 {
                            xy1[k][j] += xy2[k][j];
                        }
                    }
                    (y1, xy1)
                },
            );
        return (tot_y, avail_positions, tot_xy, m);
    }

    let mut y = [0u32; 4];
    let mut xy = [[0u32; 16]; 32];
    for &win_w in windows {
        let win = win_w.to_u64();
        let tb = (win & 3) as usize;
        y[tb] += 1;
        for (k, &(_, shift)) in avail_positions[..m].iter().enumerate() {
            let xb = ((win >> shift) & 3) as usize;
            xy[k][(xb << 2) | tb] += 1;
        }
    }
    (y, avail_positions, xy, m)
}

/// Mutual information I(X; Y) in nats from 4x4 joint contingency table `xy[x*4 + y]`.
#[inline]
fn mutual_info_nats(xy: &[u32; 16], y_counts: &[u32; 4], total: u32) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let n = total as f64;
    let inv_n = 1.0 / n;
    let mut mi = 0.0f64;
    for x in 0..4 {
        let row_off = x << 2;
        let x_cnt = xy[row_off] + xy[row_off + 1] + xy[row_off + 2] + xy[row_off + 3];
        if x_cnt == 0 {
            continue;
        }
        let px = x_cnt as f64 * inv_n;
        for y in 0..4 {
            let c = xy[row_off + y];
            if c == 0 {
                continue;
            }
            let py = y_counts[y] as f64 * inv_n;
            let pxy = c as f64 * inv_n;
            mi += pxy * (pxy / (px * py)).ln();
        }
    }
    if mi < 0.0 {
        0.0
    } else {
        mi
    }
}

/// Partition `windows` using a hoisted `scratch` buffer into 4 contiguous buckets
/// by the 2-bit base at `pos` (`shift = 2 * (ctx_len - pos)`). Returns the 4 bucket lengths.
fn partition_by_pos<W: WinWord>(windows: &mut [W], scratch: &mut [W], shift: usize) -> [usize; 4] {
    let n = windows.len();
    let dst = &mut scratch[..n];
    let mut counts = [0usize; 4];
    for &w in windows.iter() {
        counts[((w.to_u64() >> shift) & 3) as usize] += 1;
    }
    let mut cur = [
        0usize,
        counts[0],
        counts[0] + counts[1],
        counts[0] + counts[1] + counts[2],
    ];
    for &w in windows.iter() {
        let b = ((w.to_u64() >> shift) & 3) as usize;
        dst[cur[b]] = w;
        cur[b] += 1;
    }
    windows.copy_from_slice(dst);
    counts
}

/// Recursively build subtree rooted at `node_id` at current `level` (`0..=max_depth`).
#[allow(clippy::too_many_arguments)]
fn build_subtree<W: WinWord>(
    windows: &mut [W],
    scratch: &mut [W],
    node_id: usize,
    level: usize,
    max_depth: usize,
    ctx_len: usize,
    avail_mask: u32,
    parent_probs: Option<[f64; 4]>,
    out: &mut Vec<SparseIcmNode>,
) {
    let total = windows.len() as u32;
    let (y_counts, avail_pos, tables, m) = if level <= max_depth && avail_mask != 0 && total > 0 {
        count_joint_tables(windows, ctx_len, avail_mask)
    } else {
        let mut y = [0u32; 4];
        for &w in windows.iter() {
            y[(w.to_u64() & 3) as usize] += 1;
        }
        (y, [(0usize, 0usize); 32], [[0u32; 16]; 32], 0usize)
    };

    let probs = compute_probs_and_lambda(&y_counts, parent_probs.as_ref());
    let log_probs = [
        probs[0].ln() as f32,
        probs[1].ln() as f32,
        probs[2].ln() as f32,
        probs[3].ln() as f32,
    ];

    // Pick split position with highest mutual information (even at max_depth for -t display,
    // though binary children are only expanded when `level < max_depth`).
    let mut best_pos: i16 = -1;
    let mut best_mi = 0.0f64;
    if total > 0 {
        for k in 0..m {
            let pos = avail_pos[k].0;
            let mi = mutual_info_nats(&tables[k], &y_counts, total);
            if mi > best_mi {
                best_mi = mi;
                best_pos = pos as i16;
            }
        }
    }

    // At leaf level (level == max_depth), Glimmer stores mut_info_pos = -1 in binary if not expanded,
    // or best_pos when children are absent. Setting -1 at max_depth matches `syn.icm` leaf nodes.
    let stored_mut_pos = if level == max_depth || best_pos < 0 || best_mi <= 1e-12 {
        -1i16
    } else {
        best_pos
    };

    out.push(SparseIcmNode {
        id: node_id as i32,
        log_probs,
        mut_info_pos: stored_mut_pos,
        mut_info_val: best_mi,
    });

    if level == max_depth || stored_mut_pos < 0 {
        return;
    }

    let split_pos = stored_mut_pos as usize;
    let shift = 2 * (ctx_len - split_pos);
    let counts = partition_by_pos(windows, scratch, shift);
    let child_mask = avail_mask & !(1u32 << split_pos);

    let (b0, rest) = windows.split_at_mut(counts[0]);
    let (b1, rest) = rest.split_at_mut(counts[1]);
    let (b2, b3) = rest.split_at_mut(counts[2]);
    let (s0, srest) = scratch.split_at_mut(counts[0]);
    let (s1, srest) = srest.split_at_mut(counts[1]);
    let (s2, s3) = srest.split_at_mut(counts[2]);
    let mut pairs = [(b0, s0), (b1, s1), (b2, s2), (b3, s3)];

    // Parallelize across the 4 children at shallow levels with substantial data.
    if level <= 2 && total >= 4096 {
        let child_results: Vec<Vec<SparseIcmNode>> = pairs
            .par_iter_mut()
            .enumerate()
            .map(|(b, (sl, sc))| {
                let mut local = Vec::new();
                let cid = (node_id << 2) + 1 + b;
                build_subtree(
                    sl,
                    sc,
                    cid,
                    level + 1,
                    max_depth,
                    ctx_len,
                    child_mask,
                    Some(probs),
                    &mut local,
                );
                local
            })
            .collect();
        for mut v in child_results {
            out.append(&mut v);
        }
    } else {
        for (b, (sl, sc)) in pairs.iter_mut().enumerate() {
            let cid = (node_id << 2) + 1 + b;
            build_subtree(
                sl,
                sc,
                cid,
                level + 1,
                max_depth,
                ctx_len,
                child_mask,
                Some(probs),
                out,
            );
        }
    }
}

fn build_trees_generic<W: WinWord>(
    records: &[crate::dna::FastaRecord],
    cfg: &BuildIcmConfig,
) -> Vec<Vec<SparseIcmNode>> {
    let mut by_period: Vec<Vec<W>> = extract_windows::<W>(records, cfg);
    let ctx_len = cfg.width - 1;
    let init_mask: u32 = if ctx_len == 32 {
        !0u32
    } else {
        (1u32 << ctx_len) - 1
    };

    by_period
        .par_iter_mut()
        .map(|windows| {
            let mut scratch = vec![W::zero(); windows.len()];
            let mut nodes = Vec::new();
            build_subtree(
                windows.as_mut_slice(),
                scratch.as_mut_slice(),
                0,
                0,
                cfg.depth,
                ctx_len,
                init_mask,
                None,
                &mut nodes,
            );
            nodes.sort_unstable_by_key(|n| n.id);
            nodes
        })
        .collect()
}

pub fn build_trees(
    records: &[crate::dna::FastaRecord],
    cfg: &BuildIcmConfig,
    _num_nodes: usize,
) -> Result<Vec<Vec<SparseIcmNode>>, String> {
    let trees = if cfg.width <= 16 {
        build_trees_generic::<u32>(records, cfg)
    } else {
        build_trees_generic::<u64>(records, cfg)
    };

    if cfg.verbose > 0 {
        for lv in 1..=cfg.depth {
            eprintln!("Training done for level {}", lv);
        }
    }

    Ok(trees)
}
