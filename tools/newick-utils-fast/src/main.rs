mod cmd_distance;
mod cmd_ops;
mod fast_scan;
mod fmt;
mod splitter;
mod tree;

use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;
use std::process;

use regex::Regex;
use rustc_hash::FxHashMap;

use cmd_distance::{
    DistMode, DistSelection, DistanceOpts, distance_matrix_single_chunks, distance_tree_into,
};
use cmd_ops::{
    CladeOpts, OrderCriterion, OrderOpts, PruneOpts, RenameOpts, RerootOpts, TrimOpts,
    bre_to_rust_regex, clade_tree_into, condense_tree_into, order_tree_into, prune_tree_into,
    rename_tree_into, reroot_tree_into, trim_tree_into,
};
use fast_scan::{
    LabelsOpts, TopologyOpts, indent_bytes_into, labels_tree_into, stats_tree_into,
    topology_tree_into,
};
use splitter::{process_trees_chunked, split_trees};
use tree::TreeScratch;

const VERSION: &str = "0.2.0";

const SUBCOMMANDS: &[&str] = &[
    "nw_stats",
    "nw_labels",
    "nw_distance",
    "nw_reroot",
    "nw_prune",
    "nw_clade",
    "nw_topology",
    "nw_order",
    "nw_condense",
    "nw_rename",
    "nw_trim",
    "nw_indent",
];

fn normalize_cmd(raw: &str) -> &str {
    let base = Path::new(raw)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(raw);
    base.strip_suffix("-fast")
        .or_else(|| base.strip_suffix("_fast"))
        .unwrap_or(base)
}

fn read_input(path: &str) -> Result<Vec<u8>, String> {
    if path == "-" {
        let mut buf = Vec::new();
        io::stdin()
            .read_to_end(&mut buf)
            .map_err(|e| format!("failed to read stdin: {e}"))?;
        Ok(buf)
    } else {
        fs::read(path).map_err(|e| format!("{path}: {e}"))
    }
}

fn write_chunks(chunks: Vec<Vec<u8>>) -> Result<(), String> {
    let stdout = io::stdout();
    let mut handle = io::BufWriter::with_capacity(1 << 20, stdout.lock());
    for chunk in chunks {
        handle
            .write_all(&chunk)
            .map_err(|e| format!("write error: {e}"))?;
    }
    handle.flush().map_err(|e| format!("flush error: {e}"))
}

fn print_main_help() {
    println!(
        "newick-utils-fast {VERSION} - accelerated multi-call Newick tree toolkit\n\n\
Usage:\n  newick-utils-fast <subcommand> [options] <tree|-> [args...]\n  <subcommand> [options] <tree|-> [args...]\n\n\
Subcommands:\n  \
nw_stats     Print tree summary statistics\n  \
nw_labels    Extract node labels\n  \
nw_distance  Compute root, parent, LCA, or pairwise matrix distances\n  \
nw_reroot    Reroot on outgroup LCA or longest branch, or deroot\n  \
nw_prune     Remove (or retain with -v) nodes by label\n  \
nw_clade     Extract clade or sibling subtrees\n  \
nw_topology  Strip branch lengths and/or node labels\n  \
nw_order     Canonicalize child node ordering\n  \
nw_condense  Collapse pure clades sharing identical leaf labels\n  \
nw_rename    Rename labels via map file or single replacement pair\n  \
nw_trim      Trim tree at maximum branch-length depth or ancestor count\n  \
nw_indent    Pretty-print or compact Newick structure"
    );
}

fn run_stats(args: &[String]) -> Result<(), String> {
    let mut line_format = false;
    let mut pos_args = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-h" || a == "--help" {
            println!("Usage: nw_stats [-hH] [-f l|c] <tree|->");
            return Ok(());
        } else if a == "-H" {
            i += 1;
        } else if a == "-f" {
            i += 1;
            let val = args.get(i).ok_or("nw_stats: -f requires an argument (l or c)")?;
            match val.as_bytes().first() {
                Some(b'l') => line_format = true,
                Some(b'c') => line_format = false,
                _ => return Err(format!("nw_stats: invalid format '{val}' (expected l or c)")),
            }
            i += 1;
        } else if let Some(rest) = a.strip_prefix("-f") {
            match rest.as_bytes().first() {
                Some(b'l') => line_format = true,
                Some(b'c') => line_format = false,
                _ => return Err(format!("nw_stats: invalid format '{rest}' (expected l or c)")),
            }
            i += 1;
        } else if a == "--" {
            pos_args.extend_from_slice(&args[i + 1..]);
            break;
        } else if a.starts_with('-') && a.len() > 1 {
            return Err(format!("nw_stats: unknown option '{a}'"));
        } else {
            pos_args.push(a.clone());
            i += 1;
        }
    }
    let path = pos_args.first().map(|s| s.as_str()).unwrap_or("-");
    let data = read_input(path)?;
    let out = process_trees_chunked(
        &data,
        || Vec::with_capacity(64),
        |t, stack, buf| stats_tree_into(t, line_format, stack, buf),
    )?;
    write_chunks(out)
}

fn run_labels(args: &[String]) -> Result<(), String> {
    let mut opts = LabelsOpts {
        no_inner: false,
        no_leaves: false,
        root_only: false,
        tab_sep: false,
    };
    let mut pos_args = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-h" || a == "--help" {
            println!("Usage: nw_labels [-hILrt] <tree|->");
            return Ok(());
        } else if a == "--" {
            pos_args.extend_from_slice(&args[i + 1..]);
            break;
        } else if a.starts_with('-') && a.len() > 1 {
            for ch in a[1..].chars() {
                match ch {
                    'I' => opts.no_inner = true,
                    'L' => opts.no_leaves = true,
                    'r' => opts.root_only = true,
                    't' => opts.tab_sep = true,
                    'h' => {
                        println!("Usage: nw_labels [-hILrt] <tree|->");
                        return Ok(());
                    }
                    _ => return Err(format!("nw_labels: unknown option '-{ch}'")),
                }
            }
            i += 1;
        } else {
            pos_args.push(a.clone());
            i += 1;
        }
    }
    let path = pos_args.first().map(|s| s.as_str()).unwrap_or("-");
    let data = read_input(path)?;
    let out = process_trees_chunked(&data, || (), |t, _, buf| labels_tree_into(t, opts, buf))?;
    write_chunks(out)
}

fn run_distance(args: &[String]) -> Result<(), String> {
    let mut mode = DistMode::Root;
    let mut selection = DistSelection::LabeledLeaves;
    let mut show_labels = false;
    let mut tabular_or_tri = false;
    let mut pos_args = Vec::new();
    let mut i = 0;

    let parse_mode = |val: &str| -> Result<DistMode, String> {
        match val.as_bytes().first() {
            Some(b'r') => Ok(DistMode::Root),
            Some(b'l') => Ok(DistMode::Lca),
            Some(b'p') => Ok(DistMode::Parent),
            Some(b'm') => Ok(DistMode::Matrix),
            _ => Err(format!("nw_distance: invalid mode '{val}'")),
        }
    };
    let parse_sel = |val: &str| -> Result<DistSelection, String> {
        match val.as_bytes().first() {
            Some(b'a') => Ok(DistSelection::AllNodes),
            Some(b'l') => Ok(DistSelection::LabeledNodes),
            Some(b'i') => Ok(DistSelection::InnerNodes),
            Some(b'f') => Ok(DistSelection::AllLeaves),
            _ => Err(format!("nw_distance: invalid selection '{val}'")),
        }
    };

    while i < args.len() {
        let a = &args[i];
        if a == "-h" || a == "--help" {
            println!("Usage: nw_distance [-hnt] [-m r|l|p|m] [-s a|l|i|f] <tree|-> [label...]");
            return Ok(());
        } else if a == "--" {
            pos_args.extend_from_slice(&args[i + 1..]);
            break;
        } else if a.starts_with('-') && a.len() > 1 {
            let bytes = a.as_bytes();
            let mut j = 1;
            while j < bytes.len() {
                match bytes[j] {
                    b'n' => show_labels = true,
                    b't' => tabular_or_tri = true,
                    b'h' => {
                        println!(
                            "Usage: nw_distance [-hnt] [-m r|l|p|m] [-s a|l|i|f] <tree|-> [label...]"
                        );
                        return Ok(());
                    }
                    b'm' => {
                        if j + 1 < bytes.len() {
                            mode = parse_mode(&a[j + 1..])?;
                            break;
                        } else {
                            i += 1;
                            let val = args.get(i).ok_or("nw_distance: -m requires an argument")?;
                            mode = parse_mode(val)?;
                            break;
                        }
                    }
                    b's' => {
                        if j + 1 < bytes.len() {
                            selection = parse_sel(&a[j + 1..])?;
                            break;
                        } else {
                            i += 1;
                            let val = args.get(i).ok_or("nw_distance: -s requires an argument")?;
                            selection = parse_sel(val)?;
                            break;
                        }
                    }
                    c => return Err(format!("nw_distance: unknown option '-{}'", c as char)),
                }
                j += 1;
            }
            i += 1;
        } else {
            pos_args.push(a.clone());
            i += 1;
        }
    }

    let path = pos_args.first().map(|s| s.as_str()).unwrap_or("-");
    let targets: Vec<Vec<u8>> = if pos_args.len() > 1 {
        pos_args[1..].iter().map(|s| s.as_bytes().to_vec()).collect()
    } else {
        Vec::new()
    };
    let opts = DistanceOpts {
        mode,
        selection,
        show_labels,
        tabular_or_tri,
        targets,
    };
    let data = read_input(path)?;
    if opts.mode == DistMode::Matrix {
        let slices = split_trees(&data)?;
        if slices.is_empty() {
            return Ok(());
        }
        if slices.len() == 1 {
            let chunks = distance_matrix_single_chunks(slices[0], &opts)?;
            return write_chunks(chunks);
        }
    }
    let out = process_trees_chunked(&data, TreeScratch::default, |t, sc, buf| {
        distance_tree_into(t, &opts, sc, buf)
    })?;
    write_chunks(out)
}

fn run_reroot(args: &[String]) -> Result<(), String> {
    let mut deroot = false;
    let mut lax = false;
    let mut pos_args = Vec::new();
    let mut i = 0;

    while i < args.len() {
        let a = &args[i];
        if a == "-h" || a == "--help" {
            println!("Usage: nw_reroot [-dhl] <tree|-> [label...]");
            return Ok(());
        } else if a == "--" {
            pos_args.extend_from_slice(&args[i + 1..]);
            break;
        } else if a.starts_with('-') && a.len() > 1 {
            for ch in a[1..].chars() {
                match ch {
                    'd' => deroot = true,
                    'l' => lax = true,
                    'h' => {
                        println!("Usage: nw_reroot [-dhl] <tree|-> [label...]");
                        return Ok(());
                    }
                    _ => return Err(format!("nw_reroot: unknown option '-{ch}'")),
                }
            }
            i += 1;
        } else {
            pos_args.push(a.clone());
            i += 1;
        }
    }

    let path = pos_args.first().map(|s| s.as_str()).unwrap_or("-");
    let labels = if pos_args.len() > 1 {
        pos_args[1..].iter().map(|s| s.as_bytes().to_vec()).collect()
    } else {
        Vec::new()
    };
    let opts = RerootOpts::new(deroot, lax, labels);
    let data = read_input(path)?;
    let out = process_trees_chunked(&data, TreeScratch::default, |t, sc, buf| {
        reroot_tree_into(t, &opts, sc, buf)
    })?;
    write_chunks(out)
}

fn run_prune(args: &[String]) -> Result<(), String> {
    let mut reverse = false;
    let mut label_file: Option<String> = None;
    let mut pos_args = Vec::new();
    let mut i = 0;

    while i < args.len() {
        let a = &args[i];
        if a == "-h" || a == "--help" {
            println!("Usage: nw_prune [-hv] [-f <labels_file>] <tree|-> [label...]");
            return Ok(());
        } else if a == "--" {
            pos_args.extend_from_slice(&args[i + 1..]);
            break;
        } else if a == "-f" {
            i += 1;
            let f = args.get(i).ok_or("nw_prune: -f requires a filename")?;
            label_file = Some(f.clone());
            i += 1;
        } else if let Some(rest) = a.strip_prefix("-f") {
            label_file = Some(rest.to_string());
            i += 1;
        } else if a.starts_with('-') && a.len() > 1 {
            for ch in a[1..].chars() {
                match ch {
                    'v' => reverse = true,
                    'h' => {
                        println!("Usage: nw_prune [-hv] [-f <labels_file>] <tree|-> [label...]");
                        return Ok(());
                    }
                    _ => return Err(format!("nw_prune: unknown option '-{ch}'")),
                }
            }
            i += 1;
        } else {
            pos_args.push(a.clone());
            i += 1;
        }
    }

    let path = pos_args.first().ok_or("nw_prune: missing tree file argument")?;
    let mut labels: Vec<Vec<u8>> = pos_args[1..]
        .iter()
        .map(|s| s.as_bytes().to_vec())
        .collect();
    if let Some(lf) = label_file {
        let content = fs::read_to_string(&lf).map_err(|e| format!("{lf}: {e}"))?;
        for line in content.lines() {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                labels.push(trimmed.as_bytes().to_vec());
            }
        }
    }
    let opts = PruneOpts::new(reverse, labels);
    let data = read_input(path)?;
    let out = process_trees_chunked(&data, TreeScratch::default, |t, sc, buf| {
        prune_tree_into(t, &opts, sc, buf)
    })?;
    write_chunks(out)
}

fn run_clade(args: &[String]) -> Result<(), String> {
    let mut context_levels = 0usize;
    let mut monophyletic = false;
    let mut use_regex = false;
    let mut siblings = false;
    let mut pos_args = Vec::new();
    let mut i = 0;

    while i < args.len() {
        let a = &args[i];
        if a == "-h" || a == "--help" {
            println!("Usage: nw_clade [-hmrs] [-c <levels>] <tree|-> <label|regexp> [label...]");
            return Ok(());
        } else if a == "--" {
            pos_args.extend_from_slice(&args[i + 1..]);
            break;
        } else if a.starts_with('-') && a.len() > 1 {
            let bytes = a.as_bytes();
            let mut j = 1;
            while j < bytes.len() {
                match bytes[j] {
                    b'm' => monophyletic = true,
                    b'r' => use_regex = true,
                    b's' => siblings = true,
                    b'h' => {
                        println!(
                            "Usage: nw_clade [-hmrs] [-c <levels>] <tree|-> <label|regexp> [label...]"
                        );
                        return Ok(());
                    }
                    b'c' => {
                        let val = if j + 1 < bytes.len() {
                            &a[j + 1..]
                        } else {
                            i += 1;
                            args.get(i).ok_or("nw_clade: -c requires an integer")?
                        };
                        context_levels = val
                            .parse::<usize>()
                            .map_err(|_| format!("nw_clade: invalid -c value '{val}'"))?;
                        break;
                    }
                    c => return Err(format!("nw_clade: unknown option '-{}'", c as char)),
                }
                j += 1;
            }
            i += 1;
        } else {
            pos_args.push(a.clone());
            i += 1;
        }
    }

    if pos_args.len() < 2 {
        return Err("nw_clade: requires tree file and at least one label/regexp".to_string());
    }
    let path = &pos_args[0];
    let target_args: Vec<Vec<u8>> = pos_args[1..]
        .iter()
        .map(|s| s.as_bytes().to_vec())
        .collect();
    let compiled_re = if use_regex {
        let pat = bre_to_rust_regex(&pos_args[1]);
        Some(Regex::new(&pat).map_err(|e| format!("nw_clade: invalid regexp: {e}"))?)
    } else {
        None
    };

    let opts = CladeOpts::new(
        context_levels,
        monophyletic,
        use_regex,
        siblings,
        target_args,
        compiled_re,
    );
    let data = read_input(path)?;
    let out = process_trees_chunked(&data, TreeScratch::default, |t, sc, buf| {
        clade_tree_into(t, &opts, sc, buf)
    })?;
    write_chunks(out)
}

fn run_topology(args: &[String]) -> Result<(), String> {
    let mut opts = TopologyOpts {
        keep_lengths: false,
        drop_inner_labels: false,
        drop_leaf_labels: false,
    };
    let mut pos_args = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-h" || a == "--help" {
            println!("Usage: nw_topology [-bhIL] <tree|->");
            return Ok(());
        } else if a == "--" {
            pos_args.extend_from_slice(&args[i + 1..]);
            break;
        } else if a.starts_with('-') && a.len() > 1 {
            for ch in a[1..].chars() {
                match ch {
                    'b' => opts.keep_lengths = true,
                    'I' => opts.drop_inner_labels = true,
                    'L' => opts.drop_leaf_labels = true,
                    'h' => {
                        println!("Usage: nw_topology [-bhIL] <tree|->");
                        return Ok(());
                    }
                    _ => return Err(format!("nw_topology: unknown option '-{ch}'")),
                }
            }
            i += 1;
        } else {
            pos_args.push(a.clone());
            i += 1;
        }
    }
    let path = pos_args.first().map(|s| s.as_str()).unwrap_or("-");
    let data = read_input(path)?;
    let out = process_trees_chunked(&data, || (), |t, _, buf| topology_tree_into(t, opts, buf))?;
    write_chunks(out)
}

fn run_order(args: &[String]) -> Result<(), String> {
    let mut criterion = OrderCriterion::Alpha;
    let mut reverse = false;
    let mut pos_args = Vec::new();
    let mut i = 0;

    let parse_crit = |val: &str| -> Result<OrderCriterion, String> {
        match val.as_bytes().first() {
            Some(b'a') => Ok(OrderCriterion::Alpha),
            Some(b'n') => Ok(OrderCriterion::NumDesc),
            Some(b'd') => Ok(OrderCriterion::Deladderize),
            _ => Err(format!("nw_order: invalid criterion '{val}' (expected a, n, or d)")),
        }
    };

    while i < args.len() {
        let a = &args[i];
        if a == "-h" || a == "--help" {
            println!("Usage: nw_order [-hr] [-c a|n|d] <tree|->");
            return Ok(());
        } else if a == "--" {
            pos_args.extend_from_slice(&args[i + 1..]);
            break;
        } else if a.starts_with('-') && a.len() > 1 {
            let bytes = a.as_bytes();
            let mut j = 1;
            while j < bytes.len() {
                match bytes[j] {
                    b'r' => reverse = true,
                    b'h' => {
                        println!("Usage: nw_order [-hr] [-c a|n|d] <tree|->");
                        return Ok(());
                    }
                    b'c' => {
                        let val = if j + 1 < bytes.len() {
                            &a[j + 1..]
                        } else {
                            i += 1;
                            args.get(i).ok_or("nw_order: -c requires an argument")?
                        };
                        criterion = parse_crit(val)?;
                        break;
                    }
                    c => return Err(format!("nw_order: unknown option '-{}'", c as char)),
                }
                j += 1;
            }
            i += 1;
        } else {
            pos_args.push(a.clone());
            i += 1;
        }
    }

    let path = pos_args.first().map(|s| s.as_str()).unwrap_or("-");
    let opts = OrderOpts { criterion, reverse };
    let data = read_input(path)?;
    let out = process_trees_chunked(&data, TreeScratch::default, |t, sc, buf| {
        order_tree_into(t, &opts, sc, buf)
    })?;
    write_chunks(out)
}

fn run_condense(args: &[String]) -> Result<(), String> {
    let mut pos_args = Vec::new();
    for a in args {
        if a == "-h" || a == "--help" {
            println!("Usage: nw_condense [-h] <tree|->");
            return Ok(());
        } else if a.starts_with('-') && a.len() > 1 {
            return Err(format!("nw_condense: unknown option '{a}'"));
        } else {
            pos_args.push(a.clone());
        }
    }
    let path = pos_args.first().map(|s| s.as_str()).unwrap_or("-");
    let data = read_input(path)?;
    let out = process_trees_chunked(&data, TreeScratch::default, condense_tree_into)?;
    write_chunks(out)
}

fn run_rename(args: &[String]) -> Result<(), String> {
    let mut leaves_only = false;
    let mut pos_args = Vec::new();
    let mut i = 0;

    while i < args.len() {
        let a = &args[i];
        if a == "-h" || a == "--help" {
            println!(
                "Usage: nw_rename [-hl] <tree|-> <map_file>\n       nw_rename [-hl] <tree|-> <old_label> <new_label>"
            );
            return Ok(());
        } else if a == "--" {
            pos_args.extend_from_slice(&args[i + 1..]);
            break;
        } else if a.starts_with('-') && a.len() > 1 {
            for ch in a[1..].chars() {
                match ch {
                    'l' => leaves_only = true,
                    'h' => {
                        println!(
                            "Usage: nw_rename [-hl] <tree|-> <map_file>\n       nw_rename [-hl] <tree|-> <old_label> <new_label>"
                        );
                        return Ok(());
                    }
                    _ => return Err(format!("nw_rename: unknown option '-{ch}'")),
                }
            }
            i += 1;
        } else {
            pos_args.push(a.clone());
            i += 1;
        }
    }

    if pos_args.len() < 2 {
        return Err("nw_rename: requires <tree|-> and <map_file> or <old> <new>".to_string());
    }
    let path = &pos_args[0];
    let mut map: FxHashMap<Vec<u8>, Vec<u8>> = FxHashMap::default();
    if pos_args.len() == 2 {
        let map_data = fs::read_to_string(&pos_args[1])
            .map_err(|e| format!("{}: {e}", pos_args[1]))?;
        for line in map_data.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut parts = trimmed.split_whitespace();
            if let Some(old) = parts.next() {
                let new_val = parts.next().unwrap_or("");
                map.insert(old.as_bytes().to_vec(), new_val.as_bytes().to_vec());
            }
        }
    } else {
        map.insert(
            pos_args[1].as_bytes().to_vec(),
            pos_args[2].as_bytes().to_vec(),
        );
    }

    let opts = RenameOpts { leaves_only, map };
    let data = read_input(path)?;
    let out = process_trees_chunked(&data, TreeScratch::default, |t, sc, buf| {
        rename_tree_into(t, &opts, sc, buf)
    })?;
    write_chunks(out)
}

fn run_trim(args: &[String]) -> Result<(), String> {
    let mut by_ancestors = false;
    let mut pos_args = Vec::new();
    let mut i = 0;

    while i < args.len() {
        let a = &args[i];
        if a == "-h" || a == "--help" {
            println!("Usage: nw_trim [-ah] <tree|-> <max_depth>");
            return Ok(());
        } else if a == "--" {
            pos_args.extend_from_slice(&args[i + 1..]);
            break;
        } else if a.starts_with('-') && a.len() > 1 {
            for ch in a[1..].chars() {
                match ch {
                    'a' => by_ancestors = true,
                    'h' => {
                        println!("Usage: nw_trim [-ah] <tree|-> <max_depth>");
                        return Ok(());
                    }
                    _ => return Err(format!("nw_trim: unknown option '-{ch}'")),
                }
            }
            i += 1;
        } else {
            pos_args.push(a.clone());
            i += 1;
        }
    }

    if pos_args.len() < 2 {
        return Err("nw_trim: requires <tree|-> and <max_depth>".to_string());
    }
    let path = &pos_args[0];
    let depth_str = &pos_args[1];
    let max_depth = depth_str
        .parse::<f64>()
        .map_err(|_| format!("nw_trim: invalid depth '{depth_str}'"))?;
    let max_ancestors = if by_ancestors {
        depth_str
            .parse::<usize>()
            .map_err(|_| format!("nw_trim: invalid ancestor count '{depth_str}'"))?
    } else {
        0
    };

    let opts = TrimOpts {
        by_ancestors,
        max_depth,
        max_ancestors,
    };
    let data = read_input(path)?;
    let out = process_trees_chunked(&data, TreeScratch::default, |t, sc, buf| {
        trim_tree_into(t, &opts, sc, buf)
    })?;
    write_chunks(out)
}

fn run_indent(args: &[String]) -> Result<(), String> {
    let mut compact = false;
    let mut indent_text = "  ".to_string();
    let mut pos_args = Vec::new();
    let mut i = 0;

    while i < args.len() {
        let a = &args[i];
        if a == "-h" || a == "--help" {
            println!("Usage: nw_indent [-ch] [-t <indent_text>] <tree|->");
            return Ok(());
        } else if a == "--" {
            pos_args.extend_from_slice(&args[i + 1..]);
            break;
        } else if a.starts_with('-') && a.len() > 1 {
            let bytes = a.as_bytes();
            let mut j = 1;
            while j < bytes.len() {
                match bytes[j] {
                    b'c' => compact = true,
                    b'h' => {
                        println!("Usage: nw_indent [-ch] [-t <indent_text>] <tree|->");
                        return Ok(());
                    }
                    b't' => {
                        if j + 1 < bytes.len() {
                            indent_text = a[j + 1..].to_string();
                            break;
                        } else {
                            i += 1;
                            indent_text = args
                                .get(i)
                                .ok_or("nw_indent: -t requires an argument")?
                                .clone();
                            break;
                        }
                    }
                    c => return Err(format!("nw_indent: unknown option '-{}'", c as char)),
                }
                j += 1;
            }
            i += 1;
        } else {
            pos_args.push(a.clone());
            i += 1;
        }
    }

    let path = pos_args.first().map(|s| s.as_str()).unwrap_or("-");
    let data = read_input(path)?;
    let out = process_trees_chunked(&data, || (), |t, _, buf| {
        indent_bytes_into(t, compact, indent_text.as_bytes(), buf)
    })?;
    write_chunks(out)
}

fn dispatch(cmd: &str, args: &[String]) -> Result<(), String> {
    match cmd {
        "nw_stats" => run_stats(args),
        "nw_labels" => run_labels(args),
        "nw_distance" => run_distance(args),
        "nw_reroot" => run_reroot(args),
        "nw_prune" => run_prune(args),
        "nw_clade" => run_clade(args),
        "nw_topology" => run_topology(args),
        "nw_order" => run_order(args),
        "nw_condense" => run_condense(args),
        "nw_rename" => run_rename(args),
        "nw_trim" => run_trim(args),
        "nw_indent" => run_indent(args),
        _ => Err(format!("unknown subcommand '{cmd}'")),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.is_empty() {
        print_main_help();
        process::exit(1);
    }

    let argv0_cmd = normalize_cmd(&args[0]);
    let res = if SUBCOMMANDS.contains(&argv0_cmd) {
        dispatch(argv0_cmd, &args[1..])
    } else if args.len() < 2 {
        print_main_help();
        Ok(())
    } else {
        match args[1].as_str() {
            "-h" | "--help" => {
                print_main_help();
                Ok(())
            }
            "-V" | "--version" => {
                println!("newick-utils-fast {VERSION}");
                Ok(())
            }
            sub => {
                let norm = normalize_cmd(sub);
                if SUBCOMMANDS.contains(&norm) {
                    dispatch(norm, &args[2..])
                } else {
                    Err(format!(
                        "unknown subcommand '{sub}'. Run with --help to list subcommands."
                    ))
                }
            }
        }
    };

    if let Err(e) = res {
        let _ = writeln!(io::stderr(), "error: {e}");
        process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cmd_distance::distance_tree;
    use cmd_ops::{clade_tree, condense_tree, order_tree, prune_tree, rename_tree, reroot_tree, trim_tree};
    use fast_scan::{indent_bytes, labels_tree, stats_tree, topology_tree};

    const T1: &[u8] =
        b"(((Homo:0.21,Pan:0.22)Hominini:0.15,Gorilla:0.35)Homininae:0.12,Pongo:0.45,Hylobates:0.50)Hominoidea:0.05;";

    #[test]
    fn test_normalize_cmd() {
        assert_eq!(normalize_cmd("nw_stats"), "nw_stats");
        assert_eq!(normalize_cmd("/usr/local/bin/nw_stats-fast"), "nw_stats");
        assert_eq!(normalize_cmd("nw_distance_fast"), "nw_distance");
    }

    #[test]
    fn test_malformed_newick_rejected() {
        for bad in [
            &b"((A:1,B:2;"[..],
            &b"((A:1,B:2))"[..],
            &b"((A:1,B:2)));"[..],
            &b"('unterminated:1,B:2);"[..],
            &b"([unterminated comment A:1,B:2);"[..],
            &b"(A B);"[..],
            &b"(A:);"[..],
            &b";"[..],
        ] {
            assert!(tree::parse_newick(bad).is_err(), "expected error for {:?}", String::from_utf8_lossy(bad));
            assert!(stats_tree(bad, false).is_err());
            assert!(labels_tree(bad, LabelsOpts { no_inner: false, no_leaves: false, root_only: false, tab_sep: false }).is_err());
            assert!(topology_tree(bad, TopologyOpts { keep_lengths: false, drop_inner_labels: false, drop_leaf_labels: false }).is_err());
        }
    }

    #[test]
    fn test_splitter_quotes_and_comments() {
        let data = b"('A;B':1,[semi;comment]C:2);\n(D:3,E:4);\n";
        let trees = splitter::split_trees(data).unwrap();
        assert_eq!(trees.len(), 2);
        assert_eq!(trees[0], b"('A;B':1,[semi;comment]C:2);");
        assert_eq!(trees[1], b"(D:3,E:4);");
    }

    #[test]
    fn test_all_twelve_ops_smoke() {
        assert_eq!(
            String::from_utf8(stats_tree(T1, true).unwrap()).unwrap(),
            "Phylogram\t8\t5\t2\t5\t2\n"
        );
        assert_eq!(
            String::from_utf8(
                labels_tree(T1, LabelsOpts { no_inner: true, no_leaves: false, root_only: false, tab_sep: true }).unwrap()
            ).unwrap(),
            "Homo\tPan\tGorilla\tPongo\tHylobates\n"
        );
        assert_eq!(
            String::from_utf8(
                distance_tree(T1, &DistanceOpts {
                    mode: DistMode::Lca,
                    selection: DistSelection::LabeledLeaves,
                    show_labels: true,
                    tabular_or_tri: false,
                    targets: vec![b"Homo".to_vec(), b"Gorilla".to_vec()],
                }).unwrap()
            ).unwrap(),
            "Homo\t0.36\nGorilla\t0.35\n"
        );
        assert_eq!(
            String::from_utf8(
                reroot_tree(T1, &RerootOpts::new(false, false, vec![b"Homo".to_vec()])).unwrap()
            ).unwrap(),
            "(Homo:0.105,(Pan:0.22,(Gorilla:0.35,(Pongo:0.45,Hylobates:0.50)Hominoidea:0.12)Homininae:0.15)Hominini:0.105);\n"
        );
        assert_eq!(
            String::from_utf8(
                prune_tree(T1, &PruneOpts::new(false, vec![b"Homo".to_vec(), b"Pan".to_vec()])).unwrap()
            ).unwrap(),
            "(Gorilla:0.47,Pongo:0.45,Hylobates:0.50)Hominoidea:0.05;\n"
        );
        assert_eq!(
            String::from_utf8(
                clade_tree(T1, &CladeOpts::new(
                    0,
                    true,
                    false,
                    false,
                    vec![b"Homo".to_vec(), b"Pan".to_vec()],
                    None,
                )).unwrap()
            ).unwrap(),
            "(Homo:0.21,Pan:0.22)Hominini:0.15;\n"
        );
        assert_eq!(
            String::from_utf8(
                topology_tree(T1, TopologyOpts { keep_lengths: false, drop_inner_labels: true, drop_leaf_labels: false }).unwrap()
            ).unwrap(),
            "(((Homo,Pan),Gorilla),Pongo,Hylobates);\n"
        );
        assert_eq!(
            String::from_utf8(
                order_tree(b"((Z:1,A:2)ZA:3,(M:4,(D:5,B:6,C:7)DBC:8)MDBC:9,K:10)Root;", &OrderOpts {
                    criterion: OrderCriterion::Alpha,
                    reverse: false,
                }).unwrap()
            ).unwrap(),
            "(K:10,((B:6,C:7,D:5)DBC:8,M:4)MDBC:9,(A:2,Z:1)ZA:3)Root;\n"
        );
        assert_eq!(
            String::from_utf8(condense_tree(b"((A:1,A:2)90:0.5,(B:1,(B:2,B:3)80:0.4)70:0.6,C:1);").unwrap()).unwrap(),
            "(A:0.5,B:0.6,C:1);\n"
        );
        let mut rmap = FxHashMap::default();
        rmap.insert(b"Homo".to_vec(), b"Human".to_vec());
        assert!(
            String::from_utf8(rename_tree(T1, &RenameOpts { leaves_only: false, map: rmap }).unwrap())
                .unwrap()
                .contains("Human:0.21")
        );
        assert_eq!(
            String::from_utf8(trim_tree(T1, &TrimOpts { by_ancestors: true, max_depth: 0.0, max_ancestors: 1 }).unwrap()).unwrap(),
            "(Homininae:0.12,Pongo:0.45,Hylobates:0.50)Hominoidea:0.05;\n"
        );
        let indented = indent_bytes(T1, false, b"  ").unwrap();
        let compacted = indent_bytes(&indented, true, b"  ").unwrap();
        assert_eq!(compacted, [T1, b"\n"].concat());
    }

    #[test]
    fn test_parse_branch_len_bit_exact() {
        for i in 0u64..10000 {
            let s = format!("{}.{:05}", i / 100, (i * 7919) % 100_000);
            let a = tree::parse_branch_len(s.as_bytes()).unwrap();
            let b = s.parse::<f64>().unwrap();
            assert_eq!(a.to_bits(), b.to_bits(), "mismatch for {s}");
        }
        assert_eq!(
            tree::parse_branch_len(b"1.23456e-7").unwrap().to_bits(),
            "1.23456e-7".parse::<f64>().unwrap().to_bits()
        );
        assert_eq!(
            tree::parse_branch_len(b"-0.5").unwrap().to_bits(),
            "-0.5".parse::<f64>().unwrap().to_bits()
        );
    }

    #[test]
    fn test_euler_rmq_exact() {
        let t = tree::parse_newick(T1).unwrap();
        let rmq = tree::EulerRmq::build(&t);
        let depths = t.depths_topo();
        let post = t.postorder_from(t.root);
        for &u in &post {
            for &v in &post {
                assert_eq!(rmq.lca(u, v), t.lca_pair(u, v, &depths));
            }
        }
    }
}
