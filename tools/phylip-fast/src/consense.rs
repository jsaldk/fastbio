use crate::io::{open_output_writer, MenuReader};
use memchr::memchr_iter;
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs;
use std::io::{self, Write};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConsensusType {
    MRe,
    Strict,
    MR,
    Ml,
}

impl ConsensusType {
    fn next(self) -> Self {
        match self {
            Self::MRe => Self::Strict,
            Self::Strict => Self::MR,
            Self::MR => Self::Ml,
            Self::Ml => Self::MRe,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::MRe => "Majority rule (extended)",
            Self::Strict => "Strict",
            Self::MR => "Majority rule",
            Self::Ml => "M_l",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ConsenseConfig {
    pub intree_path: String,
    pub output_path: String,
    pub outtree_path: String,
    pub ctype: ConsensusType,
    pub ml_frac: f64,
    pub outgroup_rooted: bool,
    pub outgroup: usize, // 1-based
    pub rooted: bool,
    pub print_sets: bool,
    pub print_progress: bool,
    pub print_tree: bool,
    pub write_tree: bool,
    pub interactive: bool,
}

impl Default for ConsenseConfig {
    fn default() -> Self {
        Self {
            intree_path: "intree".to_string(),
            output_path: "outfile".to_string(),
            outtree_path: "outtree".to_string(),
            ctype: ConsensusType::MRe,
            ml_frac: 0.5,
            outgroup_rooted: false,
            outgroup: 1,
            rooted: false,
            print_sets: true,
            print_progress: true,
            print_tree: true,
            write_tree: true,
            interactive: true,
        }
    }
}

pub fn print_help() {
    println!(
        "consense-fast (phylip-fast 0.2.0) - Parallel Newick consensus tree builder\n\
         \n\
         Usage:\n\
           consense-fast                       Interactive PHYLIP 3.697 stdin menu (reads intree)\n\
           consense-fast [OPTIONS]             Non-interactive mode when I/O or mode flags given\n\
         \n\
         Options:\n\
           -i, --input <FILE>      Input Newick tree file (default: intree)\n\
           -o, --output <FILE>     Output consensus report (default: outfile)\n\
               --outtree <FILE>    Output consensus Newick tree (default: outtree)\n\
           -t, --threads <N>       Number of worker threads\n\
               --type <T>          mre (default), strict, mr, ml\n\
               --ml-frac <F>       Threshold fraction in [0.5, 1.0] for ml (default: 0.5)\n\
               --rooted            Treat input trees as rooted\n\
               --outgroup <K>      Outgroup species index (1-based, default: 1)\n\
           -y, --non-interactive   Skip interactive menu\n\
           -h, --help              Show this help\n\
           -V, --version           Show version"
    );
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut cfg = ConsenseConfig::default();
    let mut i = 0;
    let mut explicit_cli = false;

    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            "-V" | "--version" => {
                println!("phylip-fast 0.2.0 (consense)");
                return Ok(());
            }
            "-i" | "--input" | "--intree" => {
                i += 1;
                cfg.intree_path = args.get(i).ok_or("missing value for --input")?.clone();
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
            "--type" => {
                i += 1;
                let t = args.get(i).ok_or("missing value for --type")?.to_ascii_lowercase();
                cfg.ctype = match t.as_str() {
                    "mre" => ConsensusType::MRe,
                    "strict" => ConsensusType::Strict,
                    "mr" => ConsensusType::MR,
                    "ml" => ConsensusType::Ml,
                    _ => return Err(format!("unknown consensus type '{}'", t)),
                };
                explicit_cli = true;
            }
            "--ml-frac" => {
                i += 1;
                cfg.ml_frac = args
                    .get(i)
                    .ok_or("missing value for --ml-frac")?
                    .parse()
                    .map_err(|_| "invalid --ml-frac")?;
                if !(0.5..=1.0).contains(&cfg.ml_frac) {
                    return Err("--ml-frac must be in [0.5, 1.0]".to_string());
                }
                cfg.ctype = ConsensusType::Ml;
                explicit_cli = true;
            }
            "--rooted" => {
                cfg.rooted = true;
                explicit_cli = true;
            }
            "--outgroup" => {
                i += 1;
                let v: usize = args
                    .get(i)
                    .ok_or("missing value for --outgroup")?
                    .parse()
                    .map_err(|_| "invalid --outgroup")?;
                if v == 0 {
                    return Err("--outgroup must be >= 1".to_string());
                }
                cfg.outgroup_rooted = true;
                cfg.outgroup = v;
                explicit_cli = true;
            }
            "-y" | "--non-interactive" => {
                explicit_cli = true;
            }
            other => return Err(format!("unknown option for consense: {}", other)),
        }
        i += 1;
    }

    cfg.interactive = !explicit_cli;

    let raw_data = fs::read(&cfg.intree_path)
        .map_err(|e| format!("cannot open input tree file '{}': {}", cfg.intree_path, e))?;
    if raw_data.is_empty() {
        return Err(format!("input tree file '{}' is empty", cfg.intree_path));
    }

    let mut menu = if cfg.interactive {
        Some(MenuReader::new())
    } else {
        None
    };

    let (mut out_writer, out_path) =
        open_output_writer("consense", &cfg.output_path, cfg.interactive, menu.as_mut())?;

    if cfg.interactive {
        let m = menu.as_mut().unwrap();
        loop {
            print_menu(&cfg);
            let line = m.read_line_trimmed()?;
            let ch = line.chars().next().unwrap_or('\0').to_ascii_uppercase();
            match ch {
                'Y' => break,
                'C' => {
                    cfg.ctype = cfg.ctype.next();
                }
                'O' => {
                    cfg.outgroup_rooted = !cfg.outgroup_rooted;
                    if cfg.outgroup_rooted {
                        cfg.outgroup = m.read_usize("Type number of the outgroup:")?;
                    }
                }
                'R' => cfg.rooted = !cfg.rooted,
                'T' | '0' => {}
                '1' => cfg.print_sets = !cfg.print_sets,
                '2' => cfg.print_progress = !cfg.print_progress,
                '3' => cfg.print_tree = !cfg.print_tree,
                '4' => cfg.write_tree = !cfg.write_tree,
                _ => return Err(format!("invalid menu option '{}'", line)),
            }
        }
        if cfg.ctype == ConsensusType::Ml {
            let frac = m.read_f64("\nFraction (l) of times a branch must appear")?;
            if !(0.5..=1.0).contains(&frac) {
                return Err("M_l fraction must be in [0.5, 1.0]".to_string());
            }
            cfg.ml_frac = frac;
        }
    }

    let tree_writer = if cfg.write_tree {
        let (tw, _) = open_output_writer(
            "consense",
            &cfg.outtree_path,
            cfg.interactive,
            menu.as_mut(),
        )?;
        Some(tw)
    } else {
        None
    };

    // Unconditional SIMD newline scan for quick validation + semicolon splitting for Newick trees
    let _nl_count = memchr_iter(b'\n', &raw_data).count();
    let tree_slices = split_newick_trees(&raw_data)?;
    if tree_slices.is_empty() {
        return Err("no valid Newick trees found in input file".to_string());
    }

    // Parse first tree to establish species order (exact PHYLIP 3.697 species ordering)
    let first_parsed = parse_newick_node(tree_slices[0])?;
    let mut species: Vec<String> = Vec::new();
    let mut name_to_id: HashMap<String, usize> = HashMap::new();
    collect_leaf_order(&first_parsed.root, &mut species, &mut name_to_id)?;
    let ntaxa = species.len();
    if ntaxa < 3 {
        return Err(format!(
            "consense requires at least 3 species, found {}",
            ntaxa
        ));
    }
    if cfg.outgroup > ntaxa {
        return Err(format!(
            "outgroup {} exceeds species count {}",
            cfg.outgroup, ntaxa
        ));
    }
    let outgroup_idx = cfg.outgroup - 1;
    let nwords = (ntaxa + 63) / 64;

    // Extract & aggregate canonical splits in chunked parallel streaming batches (fixed chunk size
    // merged in deterministic chunk order -> 1t == 16t byte-exact without materializing all per-tree
    // split vectors in memory simultaneously!).
    let chunk_size = 16usize;
    let chunk_maps: Result<Vec<(f64, HashMap<Vec<u64>, f64>)>, String> = tree_slices
        .par_chunks(chunk_size)
        .enumerate()
        .map_init(
            || {
                (
                    Vec::<u64>::with_capacity(ntaxa * 2 * nwords),
                    Vec::<Vec<u64>>::with_capacity(ntaxa),
                )
            },
            |(bit_stack, split_buf), (c_idx, chunk)| {
                let mut local_w = 0.0f64;
                let mut local_counts: HashMap<Vec<u64>, f64> = HashMap::new();
                for (offset, slice) in chunk.iter().enumerate() {
                    let t_idx = c_idx * chunk_size + offset;
                    let w = extract_splits_streaming_into(
                        slice,
                        &name_to_id,
                        ntaxa,
                        nwords,
                        cfg.rooted,
                        outgroup_idx,
                        bit_stack,
                        split_buf,
                    )
                    .map_err(|e| format!("tree {}: {}", t_idx + 1, e))?;
                    local_w += w;
                    for s in split_buf.drain(..) {
                        if let Some(entry) = local_counts.get_mut(&s) {
                            *entry += w;
                        } else {
                            local_counts.insert(s, w);
                        }
                    }
                }
                Ok((local_w, local_counts))
            },
        )
        .collect();
    let chunk_maps = chunk_maps?;
    drop(raw_data);

    let mut total_weight = 0.0f64;
    let mut counts: HashMap<Vec<u64>, f64> = HashMap::new();
    for (cw, cmap) in chunk_maps {
        total_weight += cw;
        for (s, w) in cmap {
            if let Some(entry) = counts.get_mut(&s) {
                *entry += w;
            } else {
                counts.insert(s, w);
            }
        }
    }

    // Sort all splits deterministically: count DESC, then popcount DESC, then bitset lexicographic
    let mut all_splits: Vec<(Vec<u64>, f64)> = counts.into_iter().collect();
    all_splits.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| popcount(&b.0).cmp(&popcount(&a.0)))
            .then_with(|| cmp_bits_phylip(&a.0, &b.0, ntaxa))
    });

    // Apply consensus rule
    let mut included: Vec<(Vec<u64>, f64)> = Vec::new();
    let mut excluded: Vec<(Vec<u64>, f64)> = Vec::new();

    match cfg.ctype {
        ConsensusType::Strict => {
            for item in all_splits {
                if item.1 >= total_weight - 1e-9 {
                    included.push(item);
                } else {
                    excluded.push(item);
                }
            }
        }
        ConsensusType::MR => {
            let thresh = 0.5 * total_weight + 1e-9;
            for item in all_splits {
                if item.1 > thresh {
                    included.push(item);
                } else {
                    excluded.push(item);
                }
            }
        }
        ConsensusType::Ml => {
            let thresh = cfg.ml_frac * total_weight + 1e-9;
            for item in all_splits {
                if item.1 > thresh {
                    included.push(item);
                } else {
                    excluded.push(item);
                }
            }
        }
        ConsensusType::MRe => {
            let max_splits = if cfg.rooted {
                ntaxa.saturating_sub(2)
            } else {
                ntaxa.saturating_sub(3)
            };
            let mut inc_flat: Vec<u64> = Vec::with_capacity(max_splits * nwords);
            for item in all_splits {
                if included.len() >= max_splits {
                    // Tree is already fully resolved (binary): no further split can be compatible.
                    excluded.push(item);
                    continue;
                }
                let mut compat = true;
                for chunk in inc_flat.chunks_exact(nwords) {
                    if !bits_compatible(&item.0, chunk) {
                        compat = false;
                        break;
                    }
                }
                if compat {
                    inc_flat.extend_from_slice(&item.0);
                    included.push(item);
                } else {
                    excluded.push(item);
                }
            }
        }
    }

    // Build consensus Newick string from `included`
    let newick = build_consensus_newick(
        &species,
        &included,
        total_weight,
        cfg.rooted,
        outgroup_idx,
        cfg.ctype != ConsensusType::Strict,
    );

    if let Some(mut tw) = tree_writer {
        writeln!(tw, "{}", newick).map_err(|e| e.to_string())?;
        tw.flush().map_err(|e| e.to_string())?;
    }

    write_consense_outfile(
        &mut out_writer,
        &species,
        &included,
        &excluded,
        total_weight,
        &cfg,
    )
    .map_err(|e| e.to_string())?;
    out_writer.flush().map_err(|e| e.to_string())?;

    if cfg.print_progress {
        if cfg.write_tree {
            println!("\nConsensus tree written to file \"{}\"", cfg.outtree_path);
        }
        println!("\nOutput written to file \"{}\"\n\nDone.\n", out_path);
    }

    Ok(())
}

fn print_menu(cfg: &ConsenseConfig) {
    println!("\nConsensus tree program, version 3.697\n");
    println!("Settings for this run:");
    println!(
        " C         Consensus type (MRe, strict, MR, Ml):  {}",
        cfg.ctype.label()
    );
    println!(
        " O                                Outgroup root:  {}",
        if cfg.outgroup_rooted {
            format!("Yes, at species {:2}", cfg.outgroup)
        } else {
            format!("No, use as outgroup species {:2}", cfg.outgroup)
        }
    );
    println!(
        " R                Trees to be treated as Rooted:  {}",
        if cfg.rooted { "Yes" } else { "No" }
    );
    println!(" T           Terminal type (IBM PC, ANSI, none):  ANSI");
    println!(
        " 1                Print out the sets of species:  {}",
        if cfg.print_sets { "Yes" } else { "No" }
    );
    println!(
        " 2         Print indications of progress of run:  {}",
        if cfg.print_progress { "Yes" } else { "No" }
    );
    println!(
        " 3                               Print out tree:  {}",
        if cfg.print_tree { "Yes" } else { "No" }
    );
    println!(
        " 4               Write out trees onto tree file:  {}",
        if cfg.write_tree { "Yes" } else { "No" }
    );
    println!("\nAre these settings correct? (type Y or the letter for one to change)");
    let _ = io::stdout().flush();
}

/// Split raw bytes into individual Newick tree slices ending before `;`.
fn split_newick_trees(data: &[u8]) -> Result<Vec<&[u8]>, String> {
    let mut trees = Vec::new();
    let mut start = 0usize;
    for semi in memchr_iter(b';', data) {
        let slice = &data[start..semi];
        if slice.iter().any(|b| !b.is_ascii_whitespace()) {
            trees.push(slice);
        }
        start = semi + 1;
    }
    // Reject trailing non-whitespace garbage after last ';' (or missing ';')
    let rem = &data[start..];
    if rem.iter().any(|b| !b.is_ascii_whitespace()) {
        // Check if it's just a trailing integer count header? No, PHYLIP trees end with ';'
        return Err("malformed Newick input: trailing data without terminating ';'".to_string());
    }
    Ok(trees)
}

#[derive(Debug)]
struct RawNode {
    label: Option<String>,
    children: Vec<RawNode>,
}

#[allow(dead_code)]
struct ParsedTree {
    root: RawNode,
    weight: f64,
}

fn parse_newick_node(slice: &[u8]) -> Result<ParsedTree, String> {
    let mut pos = 0usize;
    let len = slice.len();
    let mut weight = 1.0f64;

    fn skip_ws_and_comments(slice: &[u8], pos: &mut usize, weight: &mut f64) -> Result<(), String> {
        while *pos < slice.len() {
            let b = slice[*pos];
            if b.is_ascii_whitespace() {
                *pos += 1;
            } else if b == b'[' {
                *pos += 1;
                let cstart = *pos;
                while *pos < slice.len() && slice[*pos] != b']' {
                    *pos += 1;
                }
                if *pos >= slice.len() {
                    return Err("unclosed '[' comment in Newick tree".to_string());
                }
                let comment = std::str::from_utf8(&slice[cstart..*pos]).unwrap_or("").trim();
                if let Ok(w) = comment.parse::<f64>() {
                    if w > 0.0 && w.is_finite() {
                        *weight = w;
                    }
                }
                *pos += 1;
            } else {
                break;
            }
        }
        Ok(())
    }

    fn skip_branch_len(slice: &[u8], pos: &mut usize, weight: &mut f64) -> Result<(), String> {
        skip_ws_and_comments(slice, pos, weight)?;
        if *pos < slice.len() && slice[*pos] == b':' {
            *pos += 1;
            skip_ws_and_comments(slice, pos, weight)?;
            let start = *pos;
            while *pos < slice.len() {
                let b = slice[*pos];
                if b == b',' || b == b')' || b == b'[' || b.is_ascii_whitespace() {
                    break;
                }
                *pos += 1;
            }
            if *pos == start {
                return Err("empty branch length after ':'".to_string());
            }
        }
        Ok(())
    }

    fn parse_label(slice: &[u8], pos: &mut usize, weight: &mut f64) -> Result<String, String> {
        skip_ws_and_comments(slice, pos, weight)?;
        if *pos >= slice.len() {
            return Ok(String::new());
        }
        if slice[*pos] == b'\'' {
            *pos += 1;
            let mut s = String::new();
            while *pos < slice.len() {
                if slice[*pos] == b'\'' {
                    if *pos + 1 < slice.len() && slice[*pos + 1] == b'\'' {
                        s.push('\'');
                        *pos += 2;
                    } else {
                        *pos += 1;
                        return Ok(s);
                    }
                } else {
                    s.push(slice[*pos] as char);
                    *pos += 1;
                }
            }
            return Err("unterminated quoted label in Newick tree".to_string());
        }
        let start = *pos;
        while *pos < slice.len() {
            let b = slice[*pos];
            if b == b',' || b == b')' || b == b'(' || b == b':' || b == b'[' {
                break;
            }
            *pos += 1;
        }
        let raw = std::str::from_utf8(&slice[start..*pos])
            .map_err(|_| "invalid UTF-8 in Newick label".to_string())?
            .trim();
        Ok(raw.to_string())
    }

    fn parse_sub(slice: &[u8], pos: &mut usize, weight: &mut f64) -> Result<RawNode, String> {
        skip_ws_and_comments(slice, pos, weight)?;
        if *pos >= slice.len() {
            return Err("unexpected end of Newick tree".to_string());
        }
        if slice[*pos] == b'(' {
            *pos += 1;
            let mut children = Vec::new();
            loop {
                let child = parse_sub(slice, pos, weight)?;
                children.push(child);
                skip_ws_and_comments(slice, pos, weight)?;
                if *pos >= slice.len() {
                    return Err("unclosed '(' in Newick tree".to_string());
                }
                if slice[*pos] == b',' {
                    *pos += 1;
                } else if slice[*pos] == b')' {
                    *pos += 1;
                    break;
                } else {
                    return Err(format!(
                        "unexpected character '{}' inside Newick group",
                        slice[*pos] as char
                    ));
                }
            }
            let _internal_label = parse_label(slice, pos, weight)?;
            skip_branch_len(slice, pos, weight)?;
            Ok(RawNode {
                label: None,
                children,
            })
        } else {
            let lbl = parse_label(slice, pos, weight)?;
            if lbl.is_empty() {
                return Err("empty leaf label in Newick tree".to_string());
            }
            skip_branch_len(slice, pos, weight)?;
            Ok(RawNode {
                label: Some(lbl),
                children: Vec::new(),
            })
        }
    }

    let root = parse_sub(slice, &mut pos, &mut weight)?;
    skip_ws_and_comments(slice, &mut pos, &mut weight)?;
    if pos != len {
        return Err(format!(
            "unexpected trailing token '{}' in Newick tree",
            slice[pos] as char
        ));
    }
    Ok(ParsedTree { root, weight })
}

fn collect_leaf_order(
    node: &RawNode,
    species: &mut Vec<String>,
    map: &mut HashMap<String, usize>,
) -> Result<(), String> {
    if node.children.is_empty() {
        let name = node
            .label
            .as_ref()
            .ok_or_else(|| "leaf missing label".to_string())?;
        if map.contains_key(name) {
            return Err(format!("duplicate leaf '{}' in tree", name));
        }
        let id = species.len();
        species.push(name.clone());
        map.insert(name.clone(), id);
    } else {
        for ch in &node.children {
            collect_leaf_order(ch, species, map)?;
        }
    }
    Ok(())
}

#[inline]
fn popcount(bits: &[u64]) -> usize {
    bits.iter().map(|w| w.count_ones() as usize).sum()
}

#[inline]
fn get_bit(bits: &[u64], idx: usize) -> bool {
    (bits[idx >> 6] & (1u64 << (idx & 63))) != 0
}

#[inline]
fn set_bit(bits: &mut [u64], idx: usize) {
    bits[idx >> 6] |= 1u64 << (idx & 63);
}

#[inline]
fn invert_bits(bits: &mut [u64], ntaxa: usize) {
    for w in bits.iter_mut() {
        *w = !*w;
    }
    let rem = ntaxa & 63;
    if rem != 0 {
        let last = bits.len() - 1;
        bits[last] &= (1u64 << rem) - 1;
    }
}

/// Two splits (both with outgroup bit == 0, or two rooted clades) are compatible iff
/// disjoint, A subset B, or B subset A.
#[inline]
fn bits_compatible(a: &[u64], b: &[u64]) -> bool {
    let mut has_inter = false;
    let mut a_minus_b = false;
    let mut b_minus_a = false;
    for (&wa, &wb) in a.iter().zip(b.iter()) {
        if (wa & wb) != 0 {
            has_inter = true;
        }
        if (wa & !wb) != 0 {
            a_minus_b = true;
        }
        if (wb & !wa) != 0 {
            b_minus_a = true;
        }
        if has_inter && a_minus_b && b_minus_a {
            return false;
        }
    }
    true
}

#[inline]
fn is_subset(sub: &[u64], sup: &[u64]) -> bool {
    sub.iter().zip(sup.iter()).all(|(&a, &b)| (a & !b) == 0)
}

fn cmp_bits_phylip(a: &[u64], b: &[u64], ntaxa: usize) -> std::cmp::Ordering {
    for i in 0..ntaxa {
        let ba = get_bit(a, i);
        let bb = get_bit(b, i);
        if ba != bb {
            return bb.cmp(&ba); // '*' before '.'
        }
    }
    std::cmp::Ordering::Equal
}

fn extract_splits_streaming_into(
    slice: &[u8],
    map: &HashMap<String, usize>,
    ntaxa: usize,
    nwords: usize,
    rooted: bool,
    outgroup_idx: usize,
    bit_stack: &mut Vec<u64>,
    splits: &mut Vec<Vec<u64>>,
) -> Result<f64, String> {
    let mut pos = 0usize;
    let len = slice.len();
    let mut weight = 1.0f64;
    let mut seen_leaves = 0usize;
    splits.clear();
    bit_stack.clear();

    #[inline]
    fn skip_ws_and_comments(
        slice: &[u8],
        pos: &mut usize,
        weight: &mut f64,
    ) -> Result<(), String> {
        while *pos < slice.len() {
            let b = slice[*pos];
            if b.is_ascii_whitespace() {
                *pos += 1;
            } else if b == b'[' {
                *pos += 1;
                let cstart = *pos;
                while *pos < slice.len() && slice[*pos] != b']' {
                    *pos += 1;
                }
                if *pos >= slice.len() {
                    return Err("unclosed '[' comment in Newick tree".to_string());
                }
                let comment = std::str::from_utf8(&slice[cstart..*pos]).unwrap_or("").trim();
                if let Ok(w) = comment.parse::<f64>() {
                    if w > 0.0 && w.is_finite() {
                        *weight = w;
                    }
                }
                *pos += 1;
            } else {
                break;
            }
        }
        Ok(())
    }

    #[inline]
    fn skip_branch_len(
        slice: &[u8],
        pos: &mut usize,
        weight: &mut f64,
    ) -> Result<(), String> {
        skip_ws_and_comments(slice, pos, weight)?;
        if *pos < slice.len() && slice[*pos] == b':' {
            *pos += 1;
            skip_ws_and_comments(slice, pos, weight)?;
            let start = *pos;
            while *pos < slice.len() {
                let b = slice[*pos];
                if b == b',' || b == b')' || b == b'[' || b.is_ascii_whitespace() {
                    break;
                }
                *pos += 1;
            }
            if *pos == start {
                return Err("empty branch length after ':'".to_string());
            }
        }
        Ok(())
    }

    #[inline]
    fn parse_label_borrow<'a>(
        slice: &'a [u8],
        pos: &mut usize,
        weight: &mut f64,
        scratch: &mut String,
    ) -> Result<&'a str, String> {
        skip_ws_and_comments(slice, pos, weight)?;
        if *pos >= slice.len() {
            return Ok("");
        }
        if slice[*pos] == b'\'' {
            *pos += 1;
            scratch.clear();
            while *pos < slice.len() {
                if slice[*pos] == b'\'' {
                    if *pos + 1 < slice.len() && slice[*pos + 1] == b'\'' {
                        scratch.push('\'');
                        *pos += 2;
                    } else {
                        *pos += 1;
                        return Err("__QUOTED__".to_string());
                    }
                } else {
                    scratch.push(slice[*pos] as char);
                    *pos += 1;
                }
            }
            return Err("unterminated quoted label in Newick tree".to_string());
        }
        let start = *pos;
        while *pos < slice.len() {
            let b = slice[*pos];
            if b == b',' || b == b')' || b == b'(' || b == b':' || b == b'[' {
                break;
            }
            *pos += 1;
        }
        let raw = std::str::from_utf8(&slice[start..*pos])
            .map_err(|_| "invalid UTF-8 in Newick label".to_string())?
            .trim();
        Ok(raw)
    }

    let mut q_scratch = String::new();
    let mut depth = 0usize;
    let mut expect_node = true;

    loop {
        skip_ws_and_comments(slice, &mut pos, &mut weight)?;
        if expect_node {
            if pos >= len {
                return Err("unexpected end of Newick tree".to_string());
            }
            if slice[pos] == b'(' {
                pos += 1;
                let base = bit_stack.len();
                bit_stack.resize(base + nwords, 0);
                depth += 1;
                expect_node = true;
            } else {
                let lbl = match parse_label_borrow(slice, &mut pos, &mut weight, &mut q_scratch) {
                    Ok(s) => s,
                    Err(ref e) if e == "__QUOTED__" => q_scratch.as_str(),
                    Err(e) => return Err(e),
                };
                if lbl.is_empty() {
                    return Err("empty leaf label in Newick tree".to_string());
                }
                let &id = map
                    .get(lbl)
                    .ok_or_else(|| format!("unknown species '{}' not present in first tree", lbl))?;
                seen_leaves += 1;
                if depth > 0 {
                    let top = bit_stack.len() - nwords;
                    set_bit(&mut bit_stack[top..top + nwords], id);
                } else {
                    let base = bit_stack.len();
                    bit_stack.resize(base + nwords, 0);
                    set_bit(&mut bit_stack[base..base + nwords], id);
                }
                skip_branch_len(slice, &mut pos, &mut weight)?;
                expect_node = false;
            }
        } else {
            if depth == 0 {
                break;
            }
            if pos >= len {
                return Err("unclosed '(' in Newick tree".to_string());
            }
            match slice[pos] {
                b',' => {
                    pos += 1;
                    expect_node = true;
                }
                b')' => {
                    pos += 1;
                    let _internal =
                        match parse_label_borrow(slice, &mut pos, &mut weight, &mut q_scratch) {
                            Ok(s) => s,
                            Err(ref e) if e == "__QUOTED__" => q_scratch.as_str(),
                            Err(e) => return Err(e),
                        };
                    skip_branch_len(slice, &mut pos, &mut weight)?;

                    let child_start = bit_stack.len() - nwords;
                    depth -= 1;

                    let sz = popcount(&bit_stack[child_start..child_start + nwords]);
                    if depth > 0 {
                        // Record split for this child clade (matching extract_splits)
                        if rooted {
                            if sz >= 2 && sz < ntaxa {
                                splits.push(bit_stack[child_start..child_start + nwords].to_vec());
                            }
                        } else if sz >= 2 && sz <= ntaxa - 2 {
                            let mut canon = bit_stack[child_start..child_start + nwords].to_vec();
                            if get_bit(&canon, outgroup_idx) {
                                invert_bits(&mut canon, ntaxa);
                            }
                            let csz = popcount(&canon);
                            if csz >= 2 && csz <= ntaxa - 2 {
                                splits.push(canon);
                            }
                        }
                        // OR child bits into parent frame
                        let parent_start = child_start - nwords;
                        for w in 0..nwords {
                            bit_stack[parent_start + w] |= bit_stack[child_start + w];
                        }
                        bit_stack.truncate(child_start);
                    }
                    expect_node = false;
                }
                other => {
                    return Err(format!(
                        "unexpected character '{}' inside Newick group",
                        other as char
                    ));
                }
            }
        }
    }

    skip_ws_and_comments(slice, &mut pos, &mut weight)?;
    if pos != len {
        return Err(format!(
            "unexpected trailing token '{}' in Newick tree",
            slice[pos] as char
        ));
    }
    if bit_stack.len() != nwords || seen_leaves != ntaxa || popcount(bit_stack) != ntaxa {
        return Err(format!(
            "tree has {} leaves (expected {} distinct matching species)",
            seen_leaves, ntaxa
        ));
    }
    splits.sort_unstable();
    splits.dedup();
    Ok(weight)
}

#[allow(dead_code)]
fn extract_splits(
    node: &RawNode,
    map: &HashMap<String, usize>,
    ntaxa: usize,
    nwords: usize,
    rooted: bool,
    outgroup_idx: usize,
    out_splits: &mut Vec<Vec<u64>>,
    seen_leaves: &mut usize,
) -> Result<Vec<u64>, String> {
    let mut bits = vec![0u64; nwords];
    if node.children.is_empty() {
        let name = node
            .label
            .as_ref()
            .ok_or_else(|| "leaf missing label".to_string())?;
        let &id = map
            .get(name)
            .ok_or_else(|| format!("unknown species '{}' not present in first tree", name))?;
        set_bit(&mut bits, id);
        *seen_leaves += 1;
        return Ok(bits);
    }

    for ch in &node.children {
        let cb = extract_splits(
            ch,
            map,
            ntaxa,
            nwords,
            rooted,
            outgroup_idx,
            out_splits,
            seen_leaves,
        )?;
        for (dst, &src) in bits.iter_mut().zip(cb.iter()) {
            *dst |= src;
        }
        let sz = popcount(&cb);
        if rooted {
            if sz >= 2 && sz < ntaxa {
                out_splits.push(cb);
            }
        } else if sz >= 2 && sz <= ntaxa - 2 {
            let mut canon = cb;
            if get_bit(&canon, outgroup_idx) {
                invert_bits(&mut canon, ntaxa);
            }
            let csz = popcount(&canon);
            if csz >= 2 && csz <= ntaxa - 2 {
                out_splits.push(canon);
            }
        }
    }

    Ok(bits)
}

fn build_consensus_newick(
    species: &[String],
    included: &[(Vec<u64>, f64)],
    total_weight: f64,
    rooted: bool,
    outgroup_idx: usize,
    with_lengths: bool,
) -> String {
    let ntaxa = species.len();
    let nwords = (ntaxa + 63) / 64;

    // Build root bitset
    let mut root_bits = vec![0u64; nwords];
    for i in 0..ntaxa {
        if rooted || i != outgroup_idx {
            set_bit(&mut root_bits, i);
        }
    }

    // Internal nodes: node 0 is the clade of all non-outgroup leaves (or all leaves if rooted)
    struct CNode {
        bits: Vec<u64>,
        size: usize,
        support: f64,
        children: Vec<usize>, // indices into nodes; leaf i has id = nodes.len() + i? Better: enum!
        leaves: Vec<usize>,
    }

    let mut nodes: Vec<CNode> = Vec::with_capacity(included.len() + 1);
    nodes.push(CNode {
        bits: root_bits.clone(),
        size: popcount(&root_bits),
        support: total_weight,
        children: Vec::new(),
        leaves: Vec::new(),
    });

    // Sort included clades by size DESC so parents always precede children
    let mut sorted_inc: Vec<(Vec<u64>, f64, usize)> = included
        .iter()
        .map(|(b, w)| (b.clone(), *w, popcount(b)))
        .collect();
    sorted_inc.sort_by(|a, b| {
        b.2.cmp(&a.2)
            .then_with(|| cmp_bits_phylip(&a.0, &b.0, ntaxa))
    });

    for (bits, w, sz) in sorted_inc {
        if bits == root_bits {
            continue;
        }
        // Find smallest existing node that strictly contains `bits`
        let mut parent = 0usize;
        let mut best_sz = nodes[0].size;
        for (idx, nd) in nodes.iter().enumerate() {
            if nd.size > sz && nd.size < best_sz && is_subset(&bits, &nd.bits) {
                best_sz = nd.size;
                parent = idx;
            }
        }
        let new_id = nodes.len();
        nodes.push(CNode {
            bits,
            size: sz,
            support: w,
            children: Vec::new(),
            leaves: Vec::new(),
        });
        nodes[parent].children.push(new_id);
    }

    // Attach each leaf (except outgroup when unrooted) to smallest containing clade
    for leaf in 0..ntaxa {
        if !rooted && leaf == outgroup_idx {
            continue;
        }
        let mut parent = 0usize;
        let mut best_sz = nodes[0].size;
        for (idx, nd) in nodes.iter().enumerate() {
            if get_bit(&nd.bits, leaf) && nd.size <= best_sz {
                best_sz = nd.size;
                parent = idx;
            }
        }
        nodes[parent].leaves.push(leaf);
    }

    fn emit_node(
        idx: usize,
        nodes: &[CNode],
        species: &[String],
        total_weight: f64,
        with_lengths: bool,
        out: &mut String,
    ) {
        let nd = &nodes[idx];
        out.push('(');
        let mut first = true;
        for &lf in &nd.leaves {
            if !first {
                out.push(',');
            }
            first = false;
            out.push_str(&species[lf]);
            if with_lengths {
                out.push_str(&format!(":{:.2}", total_weight));
            }
        }
        for &ch in &nd.children {
            if !first {
                out.push(',');
            }
            first = false;
            emit_node(ch, nodes, species, total_weight, with_lengths, out);
            if with_lengths {
                out.push_str(&format!(":{:.2}", nodes[ch].support));
            }
        }
        out.push(')');
    }

    let mut s = String::with_capacity(ntaxa * 20);
    if rooted {
        emit_node(0, &nodes, species, total_weight, with_lengths, &mut s);
        s.push(';');
    } else {
        // PHYLIP unrooted consense format: ((rest...):total,Outgroup:total);
        s.push('(');
        emit_node(0, &nodes, species, total_weight, with_lengths, &mut s);
        if with_lengths {
            s.push_str(&format!(":{:.2}", total_weight));
        }
        s.push(',');
        s.push_str(&species[outgroup_idx]);
        if with_lengths {
            s.push_str(&format!(":{:.2}", total_weight));
        }
        s.push_str(");");
    }
    s
}

fn write_split_pattern_into(buf: &mut Vec<u8>, bits: &[u64], ntaxa: usize) {
    buf.clear();
    let mut idx = 0usize;
    for &word in bits {
        let mut w = word;
        let lim = (ntaxa - idx).min(64);
        for _ in 0..lim {
            if idx > 0 && idx % 10 == 0 {
                buf.push(b' ');
            }
            buf.push(if (w & 1) != 0 { b'*' } else { b'.' });
            w >>= 1;
            idx += 1;
        }
    }
    while buf.len() < 26 {
        buf.push(b' ');
    }
}

fn write_consense_outfile<W: Write>(
    w: &mut W,
    species: &[String],
    included: &[(Vec<u64>, f64)],
    excluded: &[(Vec<u64>, f64)],
    total_weight: f64,
    cfg: &ConsenseConfig,
) -> io::Result<()> {
    let ntaxa = species.len();
    writeln!(w, "\nConsensus tree program, version 3.697\n")?;
    writeln!(w, "Species in order: \n")?;
    for (i, name) in species.iter().enumerate() {
        writeln!(w, "{:3}. {}", i + 1, name)?;
    }

    if cfg.print_sets {
        let mut pat_buf = Vec::with_capacity(ntaxa + ntaxa / 10 + 32);
        writeln!(w, "\n\nSets included in the consensus tree\n")?;
        writeln!(
            w,
            "Set (species in order)     How many times out of {:7.2}\n",
            total_weight
        )?;
        if included.is_empty() {
            writeln!(w, " NONE")?;
        } else {
            for (bits, count) in included {
                write_split_pattern_into(&mut pat_buf, bits, ntaxa);
                w.write_all(&pat_buf)?;
                writeln!(w, " {:6.2}", count)?;
            }
        }

        if cfg.ctype != ConsensusType::MRe || excluded.is_empty() {
            writeln!(w, "\n\nSets NOT included in consensus tree: NONE")?;
        } else {
            writeln!(w, "\n\nSets NOT included in consensus tree:\n")?;
            writeln!(
                w,
                "Set (species in order)     How many times out of {:7.2}\n",
                total_weight
            )?;
            for (bits, count) in excluded {
                write_split_pattern_into(&mut pat_buf, bits, ntaxa);
                w.write_all(&pat_buf)?;
                writeln!(w, " {:6.2}", count)?;
            }
        }
    }

    writeln!(w)?;
    match cfg.ctype {
        ConsensusType::MRe => writeln!(w, "\nExtended majority rule consensus tree\n")?,
        ConsensusType::Strict => writeln!(w, "\nStrict consensus tree\n")?,
        ConsensusType::MR => writeln!(w, "\nMajority rule consensus tree\n")?,
        ConsensusType::Ml => {
            writeln!(w, "\nM_l consensus tree (l = {:.2})\n", cfg.ml_frac)?;
        }
    }
    if !cfg.rooted {
        writeln!(w, "  remember: this is an unrooted tree!\n")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn run_consense_case(tag: &str, trees: &str, extra_args: &[&str]) -> String {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!(
            "phylip_fast_consense_{}_{}_{}",
            tag,
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&base).unwrap();
        let intree = base.join("intree");
        let outfile = base.join("outfile");
        let outtree = base.join("outtree");
        fs::write(&intree, trees).unwrap();

        let mut args: Vec<String> = vec![
            "-i".to_string(),
            intree.to_string_lossy().into_owned(),
            "-o".to_string(),
            outfile.to_string_lossy().into_owned(),
            "--outtree".to_string(),
            outtree.to_string_lossy().into_owned(),
        ];
        for a in extra_args {
            args.push((*a).to_string());
        }
        run(&args).unwrap();
        let tree_str = fs::read_to_string(&outtree).unwrap();
        let _ = fs::remove_dir_all(&base);
        tree_str
    }

    #[test]
    fn test_consense_ml_strict_boundary() {
        let t1 = "((T0,T1),(T2,(T3,T4)));\n";
        let t2 = "((T0,T2),(T1,(T3,T4)));\n";
        let mut trees = String::new();
        for _ in 0..30 {
            trees.push_str(t1);
        }
        for _ in 0..10 {
            trees.push_str(t2);
        }

        // Split {T0,T1} | {T2,T3,T4} occurs in 30/40 = 0.75 trees.
        // Stock PHYLIP 3.697 M_l uses strict count > l * n_trees:
        // l=0.74 -> included (:30.00), l=0.75 -> excluded, l=0.76 -> excluded.
        let tree_74 = run_consense_case("ml74", &trees, &["--type", "ml", "--ml-frac", "0.74"]);
        let tree_75 = run_consense_case("ml75", &trees, &["--type", "ml", "--ml-frac", "0.75"]);
        let tree_76 = run_consense_case("ml76", &trees, &["--type", "ml", "--ml-frac", "0.76"]);

        assert!(
            tree_74.contains(":30.00"),
            "expected 30/40 split included at l=0.74, got: {}",
            tree_74
        );
        assert!(
            !tree_75.contains(":30.00"),
            "expected 30/40 split excluded at exact l=0.75 boundary, got: {}",
            tree_75
        );
        assert!(
            !tree_76.contains(":30.00"),
            "expected 30/40 split excluded at l=0.76, got: {}",
            tree_76
        );
        assert_eq!(tree_75, tree_76);
    }
}
