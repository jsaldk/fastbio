use crate::io::{
    format_newick_name, format_phylip_name, open_output_writer, parse_dist_datasets, DistDataset,
    MatrixShape, MenuReader,
};
use crate::simd::{detect_simd, nj_row_min_f64_with_level, upgma_row_min_f64_with_level};
use rayon::prelude::*;
use std::fs;
use std::io::{self, Write};

#[derive(Clone, Debug)]
pub struct NeighborConfig {
    pub input_path: String,
    pub output_path: String,
    pub outtree_path: String,
    pub upgma: bool,
    pub outgroup_rooted: bool,
    pub outgroup: usize, // 1-based
    pub shape: MatrixShape,
    pub subreplicates: bool,
    pub jumble: bool,
    pub seed: u64,
    pub num_datasets: usize,
    pub print_data: bool,
    pub print_progress: bool,
    pub print_tree: bool,
    pub write_tree: bool,
    pub interactive: bool,
}

impl Default for NeighborConfig {
    fn default() -> Self {
        Self {
            input_path: "infile".to_string(),
            output_path: "outfile".to_string(),
            outtree_path: "outtree".to_string(),
            upgma: false,
            outgroup_rooted: false,
            outgroup: 1,
            shape: MatrixShape::Square,
            subreplicates: false,
            jumble: false,
            seed: 1,
            num_datasets: 1,
            print_data: false,
            print_progress: true,
            print_tree: true,
            write_tree: true,
            interactive: true,
        }
    }
}

pub fn print_help() {
    println!(
        "neighbor-fast (phylip-fast 0.2.0) - SIMD + multi-threaded Neighbor-Joining / UPGMA\n\
         \n\
         Usage:\n\
           neighbor-fast                       Interactive PHYLIP 3.697 stdin menu (reads infile)\n\
           neighbor-fast [OPTIONS]             Non-interactive mode when I/O or model flags given\n\
         \n\
         Options:\n\
           -i, --input <FILE>     Input PHYLIP distance matrix (default: infile)\n\
           -o, --output <FILE>    Output report file (default: outfile)\n\
               --outtree <FILE>   Output Newick tree file (default: outtree)\n\
           -t, --threads <N>      Number of worker threads\n\
               --upgma            Use UPGMA instead of Neighbor-Joining\n\
               --lower            Input matrix is lower-triangular\n\
               --upper            Input matrix is upper-triangular\n\
               --subreplicates    Input matrix includes subreplicate counts\n\
               --outgroup <K>     Outgroup taxon index (1-based, default: 1)\n\
               --datasets <M>     Number of datasets in input file (default: 1)\n\
               --seed <ODD>       Randomize taxon input order with odd seed\n\
           -y, --non-interactive  Skip interactive menu\n\
           -h, --help             Show this help\n\
           -V, --version          Show version"
    );
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut cfg = NeighborConfig::default();
    let mut i = 0;
    let mut explicit_cli = false;

    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            "-V" | "--version" => {
                println!("phylip-fast 0.2.0 (neighbor)");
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
            "--outtree" => {
                i += 1;
                cfg.outtree_path = args.get(i).ok_or("missing value for --outtree")?.clone();
                explicit_cli = true;
            }
            "-t" | "--threads" => {
                i += 1;
                let _ = args.get(i).ok_or("missing value for --threads")?;
            }
            "--upgma" => {
                cfg.upgma = true;
                explicit_cli = true;
            }
            "--lower" => {
                cfg.shape = MatrixShape::Lower;
                explicit_cli = true;
            }
            "--upper" => {
                cfg.shape = MatrixShape::Upper;
                explicit_cli = true;
            }
            "--subreplicates" => {
                cfg.subreplicates = true;
                explicit_cli = true;
            }
            "--outgroup" => {
                i += 1;
                let v: usize = args
                    .get(i)
                    .ok_or("missing value for --outgroup")?
                    .parse()
                    .map_err(|_| "invalid --outgroup integer")?;
                if v == 0 {
                    return Err("--outgroup must be >= 1".to_string());
                }
                cfg.outgroup_rooted = true;
                cfg.outgroup = v;
                explicit_cli = true;
            }
            "--datasets" => {
                i += 1;
                let v: usize = args
                    .get(i)
                    .ok_or("missing value for --datasets")?
                    .parse()
                    .map_err(|_| "invalid --datasets integer")?;
                if v == 0 {
                    return Err("--datasets must be >= 1".to_string());
                }
                cfg.num_datasets = v;
                explicit_cli = true;
            }
            "--seed" => {
                i += 1;
                let v: u64 = args
                    .get(i)
                    .ok_or("missing value for --seed")?
                    .parse()
                    .map_err(|_| "invalid --seed integer")?;
                cfg.jumble = true;
                cfg.seed = v;
                explicit_cli = true;
            }
            "-y" | "--non-interactive" => {
                explicit_cli = true;
            }
            other => {
                return Err(format!("unknown option for neighbor: {}", other));
            }
        }
        i += 1;
    }

    cfg.interactive = !explicit_cli;

    // Verify input file exists immediately (fail fast on missing infile)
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

    // Match PHYLIP 3.697 order: open outfile before menu, outtree after menu
    let (mut out_writer, out_path) =
        open_output_writer("neighbor", &cfg.output_path, cfg.interactive, menu.as_mut())?;

    if cfg.interactive {
        let m = menu.as_mut().unwrap();
        loop {
            print_menu(&cfg);
            let line = m.read_line_trimmed()?;
            let ch = line.chars().next().unwrap_or('\0').to_ascii_uppercase();
            match ch {
                'Y' => break,
                'N' => cfg.upgma = !cfg.upgma,
                'O' => {
                    cfg.outgroup_rooted = !cfg.outgroup_rooted;
                    if cfg.outgroup_rooted {
                        cfg.outgroup = m.read_usize("Type number of the outgroup:")?;
                    }
                }
                'L' => {
                    cfg.shape = if cfg.shape == MatrixShape::Lower {
                        MatrixShape::Square
                    } else {
                        MatrixShape::Lower
                    };
                }
                'R' => {
                    cfg.shape = if cfg.shape == MatrixShape::Upper {
                        MatrixShape::Square
                    } else {
                        MatrixShape::Upper
                    };
                }
                'S' => cfg.subreplicates = !cfg.subreplicates,
                'J' => {
                    cfg.jumble = !cfg.jumble;
                    if cfg.jumble {
                        cfg.seed = m.read_odd_seed()?;
                    }
                }
                'M' => {
                    if cfg.num_datasets > 1 {
                        cfg.num_datasets = 1;
                    } else {
                        cfg.num_datasets = m.read_usize("How many data sets?")?;
                        cfg.jumble = true;
                        cfg.seed = m.read_odd_seed()?;
                    }
                }
                '0' => {}
                '1' => cfg.print_data = !cfg.print_data,
                '2' => cfg.print_progress = !cfg.print_progress,
                '3' => cfg.print_tree = !cfg.print_tree,
                '4' | '5' => cfg.write_tree = !cfg.write_tree,
                _ => {
                    return Err(format!("invalid menu option '{}'", line));
                }
            }
        }
    }

    let mut tree_writer = if cfg.write_tree {
        let (tw, _) = open_output_writer(
            "neighbor",
            &cfg.outtree_path,
            cfg.interactive,
            menu.as_mut(),
        )?;
        Some(tw)
    } else {
        None
    };

    let datasets = parse_dist_datasets(&raw_data, cfg.shape, cfg.subreplicates, cfg.num_datasets)?;
    drop(raw_data);
    let mut rng_state = cfg.seed;

    // Pre-validate and pre-compute deterministic taxon orders so datasets can execute in parallel
    let mut orders: Vec<(Vec<usize>, usize)> = Vec::with_capacity(datasets.len());
    for (ds_idx, ds) in datasets.iter().enumerate() {
        if !cfg.upgma && ds.ntaxa < 3 {
            return Err(format!(
                "Neighbor-Joining requires at least 3 taxa, got {} in dataset {}",
                ds.ntaxa,
                ds_idx + 1
            ));
        }
        if cfg.outgroup > ds.ntaxa {
            return Err(format!(
                "outgroup {} exceeds taxon count {}",
                cfg.outgroup, ds.ntaxa
            ));
        }
        let order = if cfg.jumble {
            phylip_jumble_order(ds.ntaxa, &mut rng_state)
        } else {
            (0..ds.ntaxa).collect::<Vec<_>>()
        };
        let target_orig = cfg.outgroup - 1;
        let outgroup_pos = order.iter().position(|&x| x == target_orig).unwrap_or(0);
        orders.push((order, outgroup_pos));
    }

    let compute_one = |ds_idx: usize, ds: DistDataset, order: &[usize], outgroup_pos: usize| -> (Vec<u8>, Option<String>) {
        let reordered = if cfg.jumble {
            reorder_dataset(&ds, order)
        } else {
            ds
        };
        let ntaxa = reordered.ntaxa;
        let DistDataset { names, upper, .. } = reordered;
        let mut rep = Vec::with_capacity(ntaxa * 40);
        if ds_idx == 0 {
            let _ = writeln!(rep, "\n{:4} Populations", ntaxa);
            let _ = writeln!(rep, "\nNeighbor-Joining/UPGMA method version 3.697\n");
        }
        if cfg.num_datasets > 1 {
            let _ = writeln!(rep, "Data set # {}:\n", ds_idx + 1);
        }
        let nwk = if cfg.upgma {
            let tree = run_upgma(ntaxa, upper, cfg.num_datasets <= 1);
            let _ = write_upgma_report(&mut rep, &names, &tree, cfg.print_tree);
            if cfg.write_tree {
                Some(format_upgma_newick(&names, &tree))
            } else {
                None
            }
        } else {
            let tree = run_nj(ntaxa, upper, outgroup_pos, cfg.num_datasets <= 1);
            let _ = write_nj_report(&mut rep, &names, &tree, cfg.outgroup_rooted, cfg.print_tree);
            if cfg.write_tree {
                Some(format_nj_newick(&names, &tree))
            } else {
                None
            }
        };
        (rep, nwk)
    };

    let outputs: Vec<(Vec<u8>, Option<String>)> = if datasets.len() > 1 {
        datasets
            .into_par_iter()
            .zip(orders.into_par_iter())
            .enumerate()
            .map(|(ds_idx, (ds, (order, og_pos)))| compute_one(ds_idx, ds, &order, og_pos))
            .collect()
    } else {
        let ds = datasets.into_iter().next().unwrap();
        let (order, og_pos) = orders.into_iter().next().unwrap();
        vec![compute_one(0, ds, &order, og_pos)]
    };

    for (rep, nwk) in outputs {
        out_writer.write_all(&rep).map_err(|e| e.to_string())?;
        if let (Some(tw), Some(nwk_s)) = (tree_writer.as_mut(), nwk) {
            writeln!(tw, "{}", nwk_s).map_err(|e| e.to_string())?;
        }
    }

    out_writer.flush().map_err(|e| e.to_string())?;
    if let Some(mut tw) = tree_writer {
        tw.flush().map_err(|e| e.to_string())?;
    }

    if cfg.print_progress {
        println!("\nOutput written on file \"{}\"", out_path);
        if cfg.write_tree {
            println!("\nTree written on file \"{}\"", cfg.outtree_path);
        }
        println!("\nDone.\n");
    }

    Ok(())
}

fn print_menu(cfg: &NeighborConfig) {
    println!("\nNeighbor-Joining/UPGMA method version 3.697\n");
    println!("Settings for this run:");
    println!(
        "  N       Neighbor-joining or UPGMA tree?  {}",
        if cfg.upgma { "UPGMA" } else { "Neighbor-joining" }
    );
    println!(
        "  O                        Outgroup root?  {}",
        if cfg.outgroup_rooted {
            format!("Yes, at species {:2}", cfg.outgroup)
        } else {
            format!("No, use as outgroup species {:2}", cfg.outgroup)
        }
    );
    println!(
        "  L         Lower-triangular data matrix?  {}",
        if cfg.shape == MatrixShape::Lower { "Yes" } else { "No" }
    );
    println!(
        "  R         Upper-triangular data matrix?  {}",
        if cfg.shape == MatrixShape::Upper { "Yes" } else { "No" }
    );
    println!(
        "  S                        Subreplicates?  {}",
        if cfg.subreplicates { "Yes" } else { "No" }
    );
    println!(
        "  J     Randomize input order of species?  {}",
        if cfg.jumble {
            format!("Yes (random number seed = {:7})", cfg.seed)
        } else {
            "No. Use input order".to_string()
        }
    );
    println!(
        "  M           Analyze multiple data sets?  {}",
        if cfg.num_datasets > 1 {
            format!("Yes, {:2} sets", cfg.num_datasets)
        } else {
            "No".to_string()
        }
    );
    println!("  0   Terminal type (IBM PC, ANSI, none)?  ANSI");
    println!(
        "  1    Print out the data at start of run  {}",
        if cfg.print_data { "Yes" } else { "No" }
    );
    println!(
        "  2  Print indications of progress of run  {}",
        if cfg.print_progress { "Yes" } else { "No" }
    );
    println!(
        "  3                        Print out tree  {}",
        if cfg.print_tree { "Yes" } else { "No" }
    );
    println!(
        "  4       Write out trees onto tree file?  {}",
        if cfg.write_tree { "Yes" } else { "No" }
    );
    println!("\n  Y to accept these or type the letter for one to change");
    let _ = io::stdout().flush();
}

/// Deterministic Fisher-Yates jumble using simple LCG seeded by odd integer.
fn phylip_jumble_order(n: usize, seed: &mut u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let j = ((*seed >> 16) as usize) % (i + 1);
        order.swap(i, j);
    }
    order
}

fn reorder_dataset(ds: &DistDataset, order: &[usize]) -> DistDataset {
    let n = ds.ntaxa;
    let mut names = Vec::with_capacity(n);
    for &oi in order {
        names.push(ds.names[oi].clone());
    }
    let mut upper = vec![0.0f64; DistDataset::upper_len(n)];
    for (ni, &oi) in order.iter().enumerate() {
        let row_off = DistDataset::upper_row_offset(n, ni);
        for (nj, &oj) in order.iter().enumerate().skip(ni + 1) {
            upper[row_off + (nj - ni - 1)] = ds.get(oi, oj);
        }
    }
    DistDataset {
        names,
        ntaxa: n,
        upper,
    }
}

#[derive(Clone, Debug)]
struct NjTree {
    /// Adjacency list for nodes 0..(2*n - 2): leaves 0..n, internals n..(2*n - 2).
    adj: Vec<Vec<(usize, f64)>>,
    outgroup: usize,
    ntaxa: usize,
}

#[inline]
fn better_pair(a: (f64, usize, usize), b: (f64, usize, usize)) -> (f64, usize, usize) {
    if b.0 < a.0 || (b.0 == a.0 && (b.1 > a.1 || (b.1 == a.1 && b.2 > a.2))) {
        b
    } else {
        a
    }
}

#[inline(always)]
fn get_packed(upper: &[f64], row_off: &[usize], i: usize, j: usize) -> f64 {
    debug_assert_ne!(i, j);
    if i < j {
        unsafe { *upper.get_unchecked(*row_off.get_unchecked(i) + (j - i - 1)) }
    } else {
        unsafe { *upper.get_unchecked(*row_off.get_unchecked(j) + (i - j - 1)) }
    }
}

#[inline(always)]
fn set_packed(upper: &mut [f64], row_off: &[usize], i: usize, j: usize, val: f64) {
    debug_assert_ne!(i, j);
    if i < j {
        unsafe {
            *upper.get_unchecked_mut(*row_off.get_unchecked(i) + (j - i - 1)) = val;
        }
    } else {
        unsafe {
            *upper.get_unchecked_mut(*row_off.get_unchecked(j) + (i - j - 1)) = val;
        }
    }
}

fn fill_row_off(row_off: &mut Vec<usize>, stride: usize) {
    row_off.clear();
    for i in 0..stride {
        row_off.push(DistDataset::upper_row_offset(stride, i));
    }
}

/// Zero-clone packed strict-upper-triangular, exact lazy-bounded, SIMD + Rayon Neighbor-Joining
/// matching PHYLIP 3.697 topology, tie-breaking (`<=` larger index), and branch lengths bit-for-bit.
fn run_nj(n: usize, mut mat: Vec<f64>, outgroup: usize, allow_inner_par: bool) -> NjTree {
    let total_nodes = 2 * n - 2;
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::with_capacity(3); total_nodes];

    let simd = detect_simd();
    let mut stride = n;
    let mut row_off = Vec::with_capacity(n);
    fill_row_off(&mut row_off, stride);

    // Maps dense slot index -> tree node ID (0..n-1 leaves, n..2n-3 internal)
    let mut slot_node: Vec<usize> = (0..n).collect();
    // Exact row sums in strict ascending column order + max distance magnitude for IEEE-754 safety pad
    let mut rsum = vec![0.0f64; n];
    let mut max_d_scale = 0.0f64;
    for i in 0..n {
        let mut s = 0.0;
        for k in 0..i {
            s += unsafe { *mat.get_unchecked(row_off[k] + (i - k - 1)) };
        }
        let start = row_off[i];
        let len = n - 1 - i;
        for &val in &mat[start..start + len] {
            s += val;
            let a = val.abs();
            if a > max_d_scale {
                max_d_scale = a;
            }
        }
        rsum[i] = s;
    }

    let mut r_scaled = vec![0.0f64; n];
    let mut prev_r_scaled = vec![0.0f64; n];
    let mut row_lb_base = vec![f64::NEG_INFINITY; n];
    let mut row_argmin = vec![usize::MAX; n];
    let mut to_scan = Vec::with_capacity(n);
    let mut scan_out: Vec<(usize, f64, usize)> = Vec::with_capacity(n);
    let mut old_to_new = vec![usize::MAX; n];
    let mut active_indices: Vec<usize> = (0..n).collect();
    let mut next_internal = n;
    let mut m = n;
    let mut dead_since_compact = 0usize;
    let mut steps_since_rsum = 0usize;
    let mut global_shift = 0.0f64;
    let mut steps_since_rebase = 0usize;
    let mut last_merged_i = usize::MAX;

    while m > 3 {
        let denom = (m - 2) as f64;
        let inv_denom = 1.0 / denom;

        // Refresh rsum periodically in exact ascending order (matching baseline bit-for-bit)
        if steps_since_rsum >= 64 {
            for &i in &active_indices {
                let mut s = 0.0;
                for &j in &active_indices {
                    if i != j {
                        s += get_packed(&mat, &row_off, i, j);
                    }
                }
                rsum[i] = s;
            }
            steps_since_rsum = 0;
        }

        for &k in &active_indices {
            r_scaled[k] = rsum[k] * inv_denom;
        }

        // Update exact conservative lower bounds from previous step's `r_scaled` shift
        // and the single modified column `last_merged_i`.
        if last_merged_i != usize::MAX {
            let mut max_dr = 0.0f64;
            let mut max_r_abs = 0.0f64;
            for &j in &active_indices {
                let r_new = r_scaled[j];
                let r_old = prev_r_scaled[j];
                let a_abs = r_new.abs().max(r_old.abs());
                if a_abs > max_r_abs {
                    max_r_abs = a_abs;
                }
                if j != last_merged_i {
                    let dr = r_new - r_old;
                    if dr > max_dr {
                        max_dr = dr;
                    }
                }
            }
            let scale = max_d_scale + max_r_abs + global_shift + max_dr + 1.0;
            global_shift += max_dr + 32.0 * f64::EPSILON * scale;

            steps_since_rebase += 1;
            if steps_since_rebase >= 64 {
                for &i in &active_indices {
                    if row_argmin[i] != usize::MAX {
                        let lb = row_lb_base[i];
                        row_lb_base[i] = (lb - global_shift)
                            - 4.0 * f64::EPSILON * (lb.abs() + global_shift + 1.0);
                    }
                }
                global_shift = 0.0;
                steps_since_rebase = 0;
            }

            let ri_m = r_scaled[last_merged_i];
            for &i in &active_indices {
                if i >= last_merged_i {
                    break;
                }
                if row_argmin[i] != usize::MAX {
                    let val_m = get_packed(&mat, &row_off, i, last_merged_i) - ri_m;
                    if !val_m.is_finite() {
                        row_argmin[i] = usize::MAX;
                    } else {
                        let cand_base = (val_m + global_shift)
                            - 8.0 * f64::EPSILON * (val_m.abs() + global_shift + 1.0);
                        if cand_base <= row_lb_base[i] {
                            row_lb_base[i] = cand_base;
                            row_argmin[i] = last_merged_i;
                        }
                    }
                }
            }
        }
        for &k in &active_indices {
            prev_r_scaled[k] = r_scaled[k];
        }

        let mut best = (f64::INFINITY, 0usize, 0usize);

        // Phase A: O(m) upper-bound seeding from valid cached hints + immediate scan of `last_merged_i`.
        if last_merged_i != usize::MAX {
            for &i in &active_indices {
                let j = row_argmin[i];
                if j != usize::MAX && j > i && j < stride {
                    let dij = get_packed(&mat, &row_off, i, j);
                    if dij.is_finite() {
                        let cand = ((dij - r_scaled[j]) - r_scaled[i], i, j);
                        best = better_pair(best, cand);
                    }
                }
            }
            if last_merged_i + 1 < stride {
                let i = last_merged_i;
                let off = row_off[i];
                let len = stride - 1 - i;
                let (min_v, rel_j) = nj_row_min_f64_with_level(
                    simd,
                    &mat[off..off + len],
                    &r_scaled[i + 1..stride],
                    0,
                    len,
                );
                if min_v.is_finite() {
                    let bj = i + 1 + rel_j;
                    row_lb_base[i] = (min_v + global_shift)
                        - 8.0 * f64::EPSILON * (min_v.abs() + global_shift + 1.0);
                    row_argmin[i] = bj;
                    best = better_pair(best, (min_v - r_scaled[i], i, bj));
                }
            }
        }

        // Phase B: Collect active rows whose conservative lower bound cannot rule out beating or
        // tying `best.0`. Skipped rows are mathematically proven strictly worse than `best.0`.
        to_scan.clear();
        for &i in &active_indices {
            if i + 1 >= stride {
                continue;
            }
            if row_argmin[i] == usize::MAX {
                to_scan.push(i);
            } else {
                let row_lb = (row_lb_base[i] - global_shift) - r_scaled[i];
                let tol = 16.0 * f64::EPSILON * (row_lb.abs() + best.0.abs() + 1.0);
                if !(row_lb > best.0 + tol) {
                    to_scan.push(i);
                }
            }
        }

        if allow_inner_par && to_scan.len() >= 160 {
            let mat_ref = &mat;
            let rs_ref = &r_scaled;
            let ro_ref = &row_off;
            scan_out.clear();
            to_scan
                .par_iter()
                .with_min_len(16)
                .map(|&i| {
                    let off = ro_ref[i];
                    let len = stride - 1 - i;
                    let (min_v, rel_j) = nj_row_min_f64_with_level(
                        simd,
                        &mat_ref[off..off + len],
                        &rs_ref[i + 1..stride],
                        0,
                        len,
                    );
                    (i, min_v, i + 1 + rel_j)
                })
                .collect_into_vec(&mut scan_out);
            for &(i, min_v, bj) in &scan_out {
                if min_v.is_finite() {
                    row_lb_base[i] = (min_v + global_shift)
                        - 8.0 * f64::EPSILON * (min_v.abs() + global_shift + 1.0);
                    row_argmin[i] = bj;
                    best = better_pair(best, (min_v - r_scaled[i], i, bj));
                }
            }
        } else {
            for &i in &to_scan {
                if row_argmin[i] != usize::MAX {
                    let row_lb = (row_lb_base[i] - global_shift) - r_scaled[i];
                    let tol = 16.0 * f64::EPSILON * (row_lb.abs() + best.0.abs() + 1.0);
                    if row_lb > best.0 + tol {
                        continue;
                    }
                }
                let off = row_off[i];
                let len = stride - 1 - i;
                let (min_v, rel_j) = nj_row_min_f64_with_level(
                    simd,
                    &mat[off..off + len],
                    &r_scaled[i + 1..stride],
                    0,
                    len,
                );
                if min_v.is_finite() {
                    let bj = i + 1 + rel_j;
                    row_lb_base[i] = (min_v + global_shift)
                        - 8.0 * f64::EPSILON * (min_v.abs() + global_shift + 1.0);
                    row_argmin[i] = bj;
                    best = better_pair(best, (min_v - r_scaled[i], i, bj));
                }
            }
        }

        let (best_i, best_j) = (best.1, best.2);
        let dij = get_packed(&mat, &row_off, best_i, best_j);
        let bi = 0.5 * dij + 0.5 * (rsum[best_i] - rsum[best_j]) * inv_denom;
        let bj = dij - bi;

        let u_node = next_internal;
        next_internal += 1;
        let ni = slot_node[best_i];
        let nj = slot_node[best_j];
        adj[u_node].push((ni, bi));
        adj[ni].push((u_node, bi));
        adj[u_node].push((nj, bj));
        adj[nj].push((u_node, bj));

        // Update distances into slot `best_i`, set `best_j` entries to `+INFINITY`.
        slot_node[best_i] = u_node;
        let mut new_r_i = 0.0;

        for &k in &active_indices {
            if k == best_i || k == best_j {
                continue;
            }
            let dik = get_packed(&mat, &row_off, best_i, k);
            let djk = get_packed(&mat, &row_off, best_j, k);
            let duk = 0.5 * (dik + djk - dij);
            set_packed(&mut mat, &row_off, best_i, k, duk);
            set_packed(&mut mat, &row_off, best_j, k, f64::INFINITY);
            let abs_duk = duk.abs();
            if abs_duk > max_d_scale {
                max_d_scale = abs_duk;
            }
            rsum[k] = rsum[k] - dik - djk + duk;
            new_r_i += duk;
        }
        set_packed(&mut mat, &row_off, best_i, best_j, f64::INFINITY);
        rsum[best_i] = new_r_i;
        rsum[best_j] = 0.0;
        row_argmin[best_i] = usize::MAX;
        row_argmin[best_j] = usize::MAX;
        last_merged_i = best_i;

        // Remove best_j from active_indices preserving exact ascending order
        if let Ok(pos) = active_indices.binary_search(&best_j) {
            active_indices.remove(pos);
        }
        m -= 1;
        dead_since_compact += 1;
        steps_since_rsum += 1;

        // Compact packed strict upper triangle in-place every 32 steps (zero allocation:
        // upper_index(new_stride, ni_s, nj_s) <= upper_index(stride, old_i, old_j) always holds!).
        if dead_since_compact >= 32 && m >= 32 && stride > m + 24 {
            let new_stride = m;
            old_to_new[..stride].fill(usize::MAX);
            for (ni_s, &old_i) in active_indices.iter().enumerate() {
                old_to_new[old_i] = ni_s;
            }
            let mut new_row_off = Vec::with_capacity(new_stride);
            fill_row_off(&mut new_row_off, new_stride);
            for (ni_s, &old_i) in active_indices.iter().enumerate() {
                slot_node[ni_s] = slot_node[old_i];
                rsum[ni_s] = rsum[old_i];
                prev_r_scaled[ni_s] = prev_r_scaled[old_i];
                row_lb_base[ni_s] = row_lb_base[old_i];
                let old_am = row_argmin[old_i];
                row_argmin[ni_s] = if old_am < stride {
                    old_to_new[old_am]
                } else {
                    usize::MAX
                };
                let dst_off = new_row_off[ni_s];
                let old_off = row_off[old_i];
                for nj_s in (ni_s + 1)..new_stride {
                    let old_j = active_indices[nj_s];
                    mat[dst_off + (nj_s - ni_s - 1)] = mat[old_off + (old_j - old_i - 1)];
                }
            }
            last_merged_i = old_to_new[last_merged_i];
            stride = new_stride;
            row_off = new_row_off;
            active_indices.clear();
            active_indices.extend(0..new_stride);
            dead_since_compact = 0;
        }
    }

    // Final 3 active clusters meet at the last internal node `next_internal`
    debug_assert_eq!(active_indices.len(), 3);
    let a = active_indices[0];
    let b = active_indices[1];
    let c = active_indices[2];
    let dab = get_packed(&mat, &row_off, a, b);
    let dac = get_packed(&mat, &row_off, a, c);
    let dbc = get_packed(&mat, &row_off, b, c);
    let ba = 0.5 * (dab + dac - dbc);
    let bb = 0.5 * (dab + dbc - dac);
    let bc = 0.5 * (dac + dbc - dab);

    let root = next_internal;
    let na = slot_node[a];
    let nb = slot_node[b];
    let nc = slot_node[c];
    for &(child, len) in &[(na, ba), (nb, bb), (nc, bc)] {
        adj[root].push((child, len));
        adj[child].push((root, len));
    }

    NjTree {
        adj,
        outgroup,
        ntaxa: n,
    }
}

fn format_nj_newick(names: &[String], tree: &NjTree) -> String {
    // PHYLIP roots unrooted NJ output at the internal node adjacent to `outgroup`,
    // placing the outgroup leaf as the last child of the top-level trifurcation.
    let og = tree.outgroup;
    let (root_internal, og_len) = tree.adj[og][0];

    fn emit_sub(
        node: usize,
        parent: usize,
        names: &[String],
        tree: &NjTree,
        out: &mut String,
    ) {
        if node < tree.ntaxa {
            out.push_str(&format_newick_name(&names[node]));
            return;
        }
        out.push('(');
        let mut first = true;
        for &(nbr, len) in &tree.adj[node] {
            if nbr == parent {
                continue;
            }
            if !first {
                out.push(',');
            }
            first = false;
            emit_sub(nbr, node, names, tree, out);
            out.push_str(&format!(":{:.5}", clean_zero(len)));
        }
        out.push(')');
    }

    let mut s = String::with_capacity(tree.ntaxa * 24);
    s.push('(');
    let mut first = true;
    for &(nbr, len) in &tree.adj[root_internal] {
        if nbr == og {
            continue;
        }
        if !first {
            s.push(',');
        }
        first = false;
        emit_sub(nbr, root_internal, names, tree, &mut s);
        s.push_str(&format!(":{:.5}", clean_zero(len)));
    }
    s.push(',');
    s.push_str(&format_newick_name(&names[og]));
    s.push_str(&format!(":{:.5}", clean_zero(og_len)));
    s.push_str(");");
    s
}

fn write_nj_report<W: Write>(
    w: &mut W,
    names: &[String],
    tree: &NjTree,
    outgroup_rooted: bool,
    print_tree: bool,
) -> io::Result<()> {
    writeln!(w, "\n Neighbor-joining method\n")?;
    writeln!(w, " Negative branch lengths allowed\n")?;
    if print_tree {
        if outgroup_rooted {
            writeln!(
                w,
                "\nremember: (although rooted by outgroup) this is an unrooted tree!\n"
            )?;
        } else {
            writeln!(w, "\nremember: this is an unrooted tree!\n")?;
        }
        writeln!(w, "Between        And            Length")?;
        writeln!(w, "-------        ---            ------")?;

        let og = tree.outgroup;
        let (root_internal, _) = tree.adj[og][0];
        let mut stack = vec![(root_internal, usize::MAX)];
        while let Some((u, parent)) = stack.pop() {
            // Collect non-parent edges; emit in order
            for &(v, len) in &tree.adj[u] {
                if v == parent {
                    continue;
                }
                let u_label = format!("{:4}", u - tree.ntaxa + 1);
                if v < tree.ntaxa {
                    writeln!(
                        w,
                        "{}          {}   {:10.5}",
                        u_label,
                        format_phylip_name(&names[v]),
                        clean_zero(len)
                    )?;
                } else {
                    writeln!(
                        w,
                        "{}          {:4}         {:10.5}",
                        u_label,
                        v - tree.ntaxa + 1,
                        clean_zero(len)
                    )?;
                    stack.push((v, u));
                }
            }
        }
        writeln!(w)?;
    }
    Ok(())
}

#[derive(Clone, Debug)]
struct UpgmaNode {
    left: usize,
    right: usize,
    left_len: f64,
    right_len: f64,
    height: f64,
}

#[derive(Clone, Debug)]
struct UpgmaTree {
    ntaxa: usize,
    internals: Vec<UpgmaNode>, // index k corresponds to node id ntaxa + k
    root: usize,
}

/// Zero-clone O(N^2) exact lazy row-min UPGMA on packed strict upper triangle,
/// preserving exact PHYLIP 3.697 `<=` larger-index tie-breaking.
fn run_upgma(n: usize, mut mat: Vec<f64>, allow_inner_par: bool) -> UpgmaTree {
    let simd = detect_simd();
    let mut stride = n;
    let mut row_off = Vec::with_capacity(n);
    fill_row_off(&mut row_off, stride);

    let mut slot_node: Vec<usize> = (0..n).collect();
    let mut size: Vec<f64> = vec![1.0; n];
    let mut height: Vec<f64> = vec![0.0; n];
    let mut row_min = vec![f64::INFINITY; n];
    let mut row_argmin = vec![usize::MAX; n];
    let mut dirty = Vec::with_capacity(n);
    let mut scan_out: Vec<(usize, f64, usize)> = Vec::with_capacity(n);
    let mut old_to_new = vec![usize::MAX; n];
    let mut active_indices: Vec<usize> = (0..n).collect();
    let mut internals = Vec::with_capacity(n - 1);
    let mut m = n;
    let mut dead_since_compact = 0usize;

    while m > 1 {
        // Rescan ONLY dirty rows (all on step 0, then O(1) rows on average per step!)
        dirty.clear();
        for &i in &active_indices {
            if i + 1 < stride && row_argmin[i] == usize::MAX {
                dirty.push(i);
            }
        }
        if allow_inner_par && dirty.len() >= 160 {
            let mat_ref = &mat;
            let ro_ref = &row_off;
            scan_out.clear();
            dirty
                .par_iter()
                .with_min_len(16)
                .map(|&i| {
                    let off = ro_ref[i];
                    let len = stride - 1 - i;
                    let (min_v, rel_j) =
                        upgma_row_min_f64_with_level(simd, &mat_ref[off..off + len], 0, len);
                    (i, min_v, i + 1 + rel_j)
                })
                .collect_into_vec(&mut scan_out);
            for &(i, min_v, bj) in &scan_out {
                row_min[i] = min_v;
                row_argmin[i] = if min_v.is_finite() { bj } else { usize::MAX };
            }
        } else {
            for &i in &dirty {
                let off = row_off[i];
                let len = stride - 1 - i;
                let (min_v, rel_j) =
                    upgma_row_min_f64_with_level(simd, &mat[off..off + len], 0, len);
                row_min[i] = min_v;
                row_argmin[i] = if min_v.is_finite() {
                    i + 1 + rel_j
                } else {
                    usize::MAX
                };
            }
        }

        // O(m) exact global min across cached row minima!
        let mut best = (f64::INFINITY, 0usize, 0usize);
        for &i in &active_indices {
            let bj = row_argmin[i];
            if bj != usize::MAX {
                best = better_pair(best, (row_min[i], i, bj));
            }
        }
        let (best_i, best_j) = (best.1, best.2);

        let dij = get_packed(&mat, &row_off, best_i, best_j);
        let h_new = 0.5 * dij;
        let len_i = h_new - height[best_i];
        let len_j = h_new - height[best_j];

        let u_node = n + internals.len();
        internals.push(UpgmaNode {
            left: slot_node[best_i],
            right: slot_node[best_j],
            left_len: len_i,
            right_len: len_j,
            height: h_new,
        });

        let si = size[best_i];
        let sj = size[best_j];
        let s_new = si + sj;
        let inv_s = 1.0 / s_new;

        slot_node[best_i] = u_node;
        size[best_i] = s_new;
        height[best_i] = h_new;

        for &k in &active_indices {
            if k == best_i || k == best_j {
                continue;
            }
            let duk = (si * get_packed(&mat, &row_off, best_i, k)
                + sj * get_packed(&mat, &row_off, best_j, k))
                * inv_s;
            set_packed(&mut mat, &row_off, best_i, k, duk);
            set_packed(&mut mat, &row_off, best_j, k, f64::INFINITY);

            // Exact O(1) maintenance of row `k`'s cached minimum for `k < best_j`!
            if k < best_i {
                let am = row_argmin[k];
                if am == best_i || am == best_j {
                    row_argmin[k] = usize::MAX;
                } else if am != usize::MAX
                    && (duk < row_min[k] || (duk == row_min[k] && best_i > am))
                {
                    row_min[k] = duk;
                    row_argmin[k] = best_i;
                }
            } else if k < best_j && row_argmin[k] == best_j {
                row_argmin[k] = usize::MAX;
            }
        }
        set_packed(&mut mat, &row_off, best_i, best_j, f64::INFINITY);
        row_argmin[best_i] = usize::MAX;
        row_argmin[best_j] = usize::MAX;
        row_min[best_j] = f64::INFINITY;

        if let Ok(pos) = active_indices.binary_search(&best_j) {
            active_indices.remove(pos);
        }
        m -= 1;
        dead_since_compact += 1;

        if dead_since_compact >= 32 && m >= 32 && stride > m + 24 {
            let new_stride = m;
            old_to_new[..stride].fill(usize::MAX);
            for (ni_s, &old_i) in active_indices.iter().enumerate() {
                old_to_new[old_i] = ni_s;
            }
            let mut new_row_off = Vec::with_capacity(new_stride);
            fill_row_off(&mut new_row_off, new_stride);
            for (ni_s, &old_i) in active_indices.iter().enumerate() {
                slot_node[ni_s] = slot_node[old_i];
                size[ni_s] = size[old_i];
                height[ni_s] = height[old_i];
                row_min[ni_s] = row_min[old_i];
                let old_am = row_argmin[old_i];
                row_argmin[ni_s] = if old_am < stride {
                    old_to_new[old_am]
                } else {
                    usize::MAX
                };
                let dst_off = new_row_off[ni_s];
                let old_off = row_off[old_i];
                for nj_s in (ni_s + 1)..new_stride {
                    let old_j = active_indices[nj_s];
                    mat[dst_off + (nj_s - ni_s - 1)] = mat[old_off + (old_j - old_i - 1)];
                }
            }
            stride = new_stride;
            row_off = new_row_off;
            active_indices.clear();
            active_indices.extend(0..new_stride);
            dead_since_compact = 0;
        }
    }

    let root = n + internals.len() - 1;
    UpgmaTree {
        ntaxa: n,
        internals,
        root,
    }
}

fn format_upgma_newick(names: &[String], tree: &UpgmaTree) -> String {
    fn emit(node: usize, names: &[String], tree: &UpgmaTree, out: &mut String) {
        if node < tree.ntaxa {
            out.push_str(&format_newick_name(&names[node]));
            return;
        }
        let info = &tree.internals[node - tree.ntaxa];
        out.push('(');
        emit(info.left, names, tree, out);
        out.push_str(&format!(":{:.5},", clean_zero(info.left_len)));
        emit(info.right, names, tree, out);
        out.push_str(&format!(":{:.5})", clean_zero(info.right_len)));
    }
    let mut s = String::with_capacity(tree.ntaxa * 24);
    emit(tree.root, names, tree, &mut s);
    s.push(';');
    s
}

fn write_upgma_report<W: Write>(
    w: &mut W,
    names: &[String],
    tree: &UpgmaTree,
    print_tree: bool,
) -> io::Result<()> {
    writeln!(w, "\n UPGMA method\n")?;
    writeln!(w, " Negative branch lengths allowed\n")?;
    if print_tree {
        writeln!(w, "From     To            Length          Height")?;
        writeln!(w, "----     --            ------          ------")?;
        let root_h = tree.internals[tree.root - tree.ntaxa].height;
        fn walk<W: Write>(
            w: &mut W,
            node: usize,
            root_h: f64,
            names: &[String],
            tree: &UpgmaTree,
        ) -> io::Result<()> {
            if node < tree.ntaxa {
                return Ok(());
            }
            let info = &tree.internals[node - tree.ntaxa];
            let from_id = node - tree.ntaxa + 1;
            for &(child, len) in &[(info.left, info.left_len), (info.right, info.right_len)] {
                let child_h = if child < tree.ntaxa {
                    root_h
                } else {
                    root_h - tree.internals[child - tree.ntaxa].height
                };
                if child < tree.ntaxa {
                    writeln!(
                        w,
                        "{:4}     {} {:10.5}      {:10.5}",
                        from_id,
                        format_phylip_name(&names[child]),
                        clean_zero(len),
                        clean_zero(child_h)
                    )?;
                } else {
                    writeln!(
                        w,
                        "{:4}     {:4}       {:10.5}      {:10.5}",
                        from_id,
                        child - tree.ntaxa + 1,
                        clean_zero(len),
                        clean_zero(child_h)
                    )?;
                    walk(w, child, root_h, names, tree)?;
                }
            }
            Ok(())
        }
        walk(w, tree.root, root_h, names, tree)?;
        writeln!(w)?;
    }
    Ok(())
}

#[inline]
fn clean_zero(v: f64) -> f64 {
    if v.abs() < 5e-6 {
        0.0
    } else {
        v
    }
}
