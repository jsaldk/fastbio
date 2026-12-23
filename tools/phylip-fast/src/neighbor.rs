use crate::io::{
    format_newick_name, format_phylip_name, open_output_writer, parse_dist_datasets, DistDataset,
    MatrixShape, MenuReader,
};
use crate::simd::{nj_row_min_f64, upgma_row_min_f64};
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
        "neighbor-fast (phylip-fast 0.1.0) - SIMD + multi-threaded Neighbor-Joining / UPGMA\n\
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
                println!("phylip-fast 0.1.0 (neighbor)");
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

    let compute_one = |ds_idx: usize, ds: &DistDataset, order: &[usize], outgroup_pos: usize| -> (Vec<u8>, Option<String>) {
        let reordered = if cfg.jumble {
            reorder_dataset(ds, order)
        } else {
            ds.clone()
        };
        let mut rep = Vec::with_capacity(ds.ntaxa * 40);
        if ds_idx == 0 {
            let _ = writeln!(rep, "\n{:4} Populations", ds.ntaxa);
            let _ = writeln!(rep, "\nNeighbor-Joining/UPGMA method version 3.697\n");
        }
        if cfg.num_datasets > 1 {
            let _ = writeln!(rep, "Data set # {}:\n", ds_idx + 1);
        }
        let nwk = if cfg.upgma {
            let tree = run_upgma(&reordered, cfg.num_datasets <= 1);
            let _ = write_upgma_report(&mut rep, &reordered, &tree, cfg.print_tree);
            if cfg.write_tree {
                Some(format_upgma_newick(&reordered, &tree))
            } else {
                None
            }
        } else {
            let tree = run_nj(&reordered, outgroup_pos, cfg.num_datasets <= 1);
            let _ = write_nj_report(&mut rep, &reordered, &tree, cfg.outgroup_rooted, cfg.print_tree);
            if cfg.write_tree {
                Some(format_nj_newick(&reordered, &tree))
            } else {
                None
            }
        };
        (rep, nwk)
    };

    let outputs: Vec<(Vec<u8>, Option<String>)> = if datasets.len() > 1 {
        datasets
            .par_iter()
            .enumerate()
            .map(|(ds_idx, ds)| {
                let (ref order, og_pos) = orders[ds_idx];
                compute_one(ds_idx, ds, order, og_pos)
            })
            .collect()
    } else {
        let (ref order, og_pos) = orders[0];
        vec![compute_one(0, &datasets[0], order, og_pos)]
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
    let mut dist = vec![0.0f64; n * n];
    for (ni, &oi) in order.iter().enumerate() {
        names.push(ds.names[oi].clone());
        for (nj, &oj) in order.iter().enumerate() {
            dist[ni * n + nj] = ds.dist[oi * n + oj];
        }
    }
    DistDataset {
        names,
        ntaxa: n,
        dist,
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

/// Cache-blocked, SIMD + Rayon accelerated Neighbor-Joining matching PHYLIP 3.697 topology & branch lengths.
fn run_nj(ds: &DistDataset, outgroup: usize, allow_inner_par: bool) -> NjTree {
    let n = ds.ntaxa;
    let total_nodes = 2 * n - 2;
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::with_capacity(3); total_nodes];

    // Active flat matrix `mat` of dimension `stride x stride`, compacted periodically.
    let mut stride = n;
    let mut mat = ds.dist.clone();
    let mut alive: Vec<bool> = vec![true; n];
    // Maps dense slot index -> tree node ID (0..n-1 leaves, n..2n-3 internal)
    let mut slot_node: Vec<usize> = (0..n).collect();
    // Row sums for each active slot
    let mut rsum = vec![0.0f64; n];
    for i in 0..n {
        let mut s = 0.0;
        let row = &mat[i * stride..(i + 1) * stride];
        for j in 0..n {
            s += row[j];
        }
        rsum[i] = s;
    }

    let mut r_scaled = vec![0.0f64; n];
    let mut active_indices: Vec<usize> = (0..n).collect();
    let mut next_internal = n;
    let mut m = n;
    let mut dead_since_compact = 0usize;
    let mut steps_since_rsum = 0usize;

    while m > 3 {
        let denom = (m - 2) as f64;
        let inv_denom = 1.0 / denom;

        // Refresh rsum periodically to avoid FP accumulation drift
        if steps_since_rsum >= 64 {
            for &i in &active_indices {
                let row = &mat[i * stride..(i + 1) * stride];
                let mut s = 0.0;
                for &j in &active_indices {
                    if i != j {
                        s += row[j];
                    }
                }
                rsum[i] = s;
            }
            steps_since_rsum = 0;
        }

        for k in 0..stride {
            r_scaled[k] = if alive[k] {
                rsum[k] * inv_denom
            } else {
                0.0
            };
        }

        // Find pair (best_i, best_j) minimizing d[i,j] - r_scaled[i] - r_scaled[j]
        // Note: dead columns have mat[i*stride + j] = +INFINITY so SIMD skips them branchlessly!
        let (best_i, best_j) = if allow_inner_par && m >= 96 {
            let best = active_indices
                .par_iter()
                .map(|&i| {
                    let row = &mat[i * stride..(i + 1) * stride];
                    let (min_v, best_j) = nj_row_min_f64(row, &r_scaled, i + 1, stride);
                    if min_v.is_finite() {
                        (min_v - r_scaled[i], i, best_j)
                    } else {
                        (f64::INFINITY, 0, 0)
                    }
                })
                .reduce(|| (f64::INFINITY, 0, 0), better_pair);
            (best.1, best.2)
        } else {
            let mut best = (f64::INFINITY, 0usize, 0usize);
            for &i in &active_indices {
                if i + 1 >= stride {
                    continue;
                }
                let row = &mat[i * stride..(i + 1) * stride];
                let (min_v, bj) = nj_row_min_f64(row, &r_scaled, i + 1, stride);
                if min_v.is_finite() {
                    let cand = (min_v - r_scaled[i], i, bj);
                    best = better_pair(best, cand);
                }
            }
            (best.1, best.2)
        };

        let dij = mat[best_i * stride + best_j];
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

        // Update distances into slot `best_i`, mark `best_j` dead.
        slot_node[best_i] = u_node;
        alive[best_j] = false;
        let mut new_r_i = 0.0;

        for &k in &active_indices {
            if k == best_i || k == best_j {
                continue;
            }
            let dik = mat[best_i * stride + k];
            let djk = mat[best_j * stride + k];
            let duk = 0.5 * (dik + djk - dij);
            mat[best_i * stride + k] = duk;
            mat[k * stride + best_i] = duk;
            mat[k * stride + best_j] = f64::INFINITY;
            mat[best_j * stride + k] = f64::INFINITY;
            rsum[k] = rsum[k] - dik - djk + duk;
            new_r_i += duk;
        }
        mat[best_i * stride + best_i] = 0.0;
        mat[best_i * stride + best_j] = f64::INFINITY;
        mat[best_j * stride + best_i] = f64::INFINITY;
        mat[best_j * stride + best_j] = f64::INFINITY;
        rsum[best_i] = new_r_i;
        rsum[best_j] = 0.0;

        // Remove best_j from active_indices preserving exact ascending order
        if let Ok(pos) = active_indices.binary_search(&best_j) {
            active_indices.remove(pos);
        }
        m -= 1;
        dead_since_compact += 1;
        steps_since_rsum += 1;

        // Compact active matrix every 32 steps when stride is significantly larger than m
        if dead_since_compact >= 32 && m >= 32 && stride > m + 24 {
            let new_stride = m;
            let mut new_mat = vec![0.0f64; new_stride * new_stride];
            let mut new_slot_node = Vec::with_capacity(new_stride);
            let mut new_rsum = Vec::with_capacity(new_stride);
            for (ni_s, &old_i) in active_indices.iter().enumerate() {
                new_slot_node.push(slot_node[old_i]);
                new_rsum.push(rsum[old_i]);
                let old_row = &mat[old_i * stride..(old_i + 1) * stride];
                let dst_row = &mut new_mat[ni_s * new_stride..(ni_s + 1) * new_stride];
                for (nj_s, &old_j) in active_indices.iter().enumerate() {
                    dst_row[nj_s] = old_row[old_j];
                }
            }
            mat = new_mat;
            stride = new_stride;
            slot_node = new_slot_node;
            rsum = new_rsum;
            alive = vec![true; new_stride];
            r_scaled.resize(new_stride, 0.0);
            active_indices = (0..new_stride).collect();
            dead_since_compact = 0;
        }
    }

    // Final 3 active clusters meet at the last internal node `next_internal`
    debug_assert_eq!(active_indices.len(), 3);
    let a = active_indices[0];
    let b = active_indices[1];
    let c = active_indices[2];
    let dab = mat[a * stride + b];
    let dac = mat[a * stride + c];
    let dbc = mat[b * stride + c];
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

fn format_nj_newick(ds: &DistDataset, tree: &NjTree) -> String {
    // PHYLIP roots unrooted NJ output at the internal node adjacent to `outgroup`,
    // placing the outgroup leaf as the last child of the top-level trifurcation.
    let og = tree.outgroup;
    let (root_internal, og_len) = tree.adj[og][0];

    fn emit_sub(
        node: usize,
        parent: usize,
        ds: &DistDataset,
        tree: &NjTree,
        out: &mut String,
    ) {
        if node < tree.ntaxa {
            out.push_str(&format_newick_name(&ds.names[node]));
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
            emit_sub(nbr, node, ds, tree, out);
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
        emit_sub(nbr, root_internal, ds, tree, &mut s);
        s.push_str(&format!(":{:.5}", clean_zero(len)));
    }
    s.push(',');
    s.push_str(&format_newick_name(&ds.names[og]));
    s.push_str(&format!(":{:.5}", clean_zero(og_len)));
    s.push_str(");");
    s
}

fn write_nj_report<W: Write>(
    w: &mut W,
    ds: &DistDataset,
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
                        format_phylip_name(&ds.names[v]),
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

fn run_upgma(ds: &DistDataset, allow_inner_par: bool) -> UpgmaTree {
    let n = ds.ntaxa;
    let mut stride = n;
    let mut mat = ds.dist.clone();
    let mut alive = vec![true; n];
    let mut slot_node: Vec<usize> = (0..n).collect();
    let mut size: Vec<f64> = vec![1.0; n];
    let mut height: Vec<f64> = vec![0.0; n];
    let mut active_indices: Vec<usize> = (0..n).collect();
    let mut internals = Vec::with_capacity(n - 1);
    let mut m = n;
    let mut dead_since_compact = 0usize;

    while m > 1 {
        let (best_i, best_j) = if allow_inner_par && m >= 96 {
            let best = active_indices
                .par_iter()
                .map(|&i| {
                    let row = &mat[i * stride..(i + 1) * stride];
                    let (min_v, bj) = upgma_row_min_f64(row, i + 1, stride);
                    if min_v.is_finite() {
                        (min_v, i, bj)
                    } else {
                        (f64::INFINITY, 0, 0)
                    }
                })
                .reduce(|| (f64::INFINITY, 0, 0), better_pair);
            (best.1, best.2)
        } else {
            let mut best = (f64::INFINITY, 0usize, 0usize);
            for &i in &active_indices {
                if i + 1 >= stride {
                    continue;
                }
                let row = &mat[i * stride..(i + 1) * stride];
                let (min_v, bj) = upgma_row_min_f64(row, i + 1, stride);
                if min_v.is_finite() {
                    best = better_pair(best, (min_v, i, bj));
                }
            }
            (best.1, best.2)
        };

        let dij = mat[best_i * stride + best_j];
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
        alive[best_j] = false;

        for &k in &active_indices {
            if k == best_i || k == best_j {
                continue;
            }
            let duk = (si * mat[best_i * stride + k] + sj * mat[best_j * stride + k]) * inv_s;
            mat[best_i * stride + k] = duk;
            mat[k * stride + best_i] = duk;
            mat[k * stride + best_j] = f64::INFINITY;
            mat[best_j * stride + k] = f64::INFINITY;
        }
        mat[best_i * stride + best_i] = 0.0;
        mat[best_i * stride + best_j] = f64::INFINITY;
        mat[best_j * stride + best_i] = f64::INFINITY;
        mat[best_j * stride + best_j] = f64::INFINITY;

        if let Ok(pos) = active_indices.binary_search(&best_j) {
            active_indices.remove(pos);
        }
        m -= 1;
        dead_since_compact += 1;

        if dead_since_compact >= 32 && m >= 32 && stride > m + 24 {
            let new_stride = m;
            let mut new_mat = vec![0.0f64; new_stride * new_stride];
            let mut new_slot_node = Vec::with_capacity(new_stride);
            let mut new_size = Vec::with_capacity(new_stride);
            let mut new_height = Vec::with_capacity(new_stride);
            for (ni_s, &old_i) in active_indices.iter().enumerate() {
                new_slot_node.push(slot_node[old_i]);
                new_size.push(size[old_i]);
                new_height.push(height[old_i]);
                let old_row = &mat[old_i * stride..(old_i + 1) * stride];
                let dst_row = &mut new_mat[ni_s * new_stride..(ni_s + 1) * new_stride];
                for (nj_s, &old_j) in active_indices.iter().enumerate() {
                    dst_row[nj_s] = old_row[old_j];
                }
            }
            mat = new_mat;
            stride = new_stride;
            slot_node = new_slot_node;
            size = new_size;
            height = new_height;
            alive = vec![true; new_stride];
            active_indices = (0..new_stride).collect();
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

fn format_upgma_newick(ds: &DistDataset, tree: &UpgmaTree) -> String {
    fn emit(node: usize, ds: &DistDataset, tree: &UpgmaTree, out: &mut String) {
        if node < tree.ntaxa {
            out.push_str(&format_newick_name(&ds.names[node]));
            return;
        }
        let info = &tree.internals[node - tree.ntaxa];
        out.push('(');
        emit(info.left, ds, tree, out);
        out.push_str(&format!(":{:.5},", clean_zero(info.left_len)));
        emit(info.right, ds, tree, out);
        out.push_str(&format!(":{:.5})", clean_zero(info.right_len)));
    }
    let mut s = String::with_capacity(tree.ntaxa * 24);
    emit(tree.root, ds, tree, &mut s);
    s.push(';');
    s
}

fn write_upgma_report<W: Write>(
    w: &mut W,
    ds: &DistDataset,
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
            ds: &DistDataset,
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
                        format_phylip_name(&ds.names[child]),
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
                    walk(w, child, root_h, ds, tree)?;
                }
            }
            Ok(())
        }
        walk(w, tree.root, root_h, ds, tree)?;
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
