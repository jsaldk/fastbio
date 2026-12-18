//! Alignment / tree I/O, uniquify, hashing, progress + log helpers.
//! (FastTree.c 2486-2544, 3143-3905, 9206-9334)
//! OWNER: agent A
use crate::opts::opts;
use crate::types::*;
use std::collections::HashMap;
use std::io::{BufRead, IsTerminal, Write};
use std::sync::Mutex;
use std::time::Instant;

/// hashstrings_t: string -> (count, first index)
#[derive(Clone, Debug, Default)]
pub struct HashStrings {
    pub map: HashMap<Vec<u8>, (i32, i32)>,
}
impl HashStrings {
    /// FindMatch + HashCount: number of times seen (0 if absent)
    pub fn count(&self, s: &[u8]) -> i32 {
        self.map.get(s).map_or(0, |e| e.0)
    }
    /// FindMatch + HashFirst: index of first entry, or -1 if absent
    pub fn first(&self, s: &[u8]) -> i32 {
        self.map.get(s).map_or(-1, |e| e.1)
    }
}

/// MakeHashtable: count = number of occurrences, first = index of the first occurrence
pub fn make_hashtable(strings: &[Vec<u8>]) -> HashStrings {
    let mut map: HashMap<Vec<u8>, (i32, i32)> = HashMap::with_capacity(strings.len());
    for (i, s) in strings.iter().enumerate() {
        map.entry(s.clone()).and_modify(|e| e.0 += 1).or_insert((1, i as i32));
    }
    HashStrings { map }
}

/* ------------------------------------------------------------------------- */
/* C printf emulation                                                        */
/* ------------------------------------------------------------------------- */

/// C printf `%.<prec>f` (glibc: exact decimal expansion, round-half-even, "nan"/"-nan"/"inf").
/// Verified byte-identical to glibc 2.39 printf on 250k cases (see tests).
pub fn fmt_f(x: f64, prec: usize) -> String {
    if x.is_nan() {
        return if x.is_sign_negative() { "-nan".into() } else { "nan".into() };
    }
    if x.is_infinite() {
        return if x < 0.0 { "-inf".into() } else { "inf".into() };
    }
    format!("{:.*}", prec, x)
}

/// C printf `%.<prec>e`
pub fn fmt_e(x: f64, prec: usize) -> String {
    if !x.is_finite() {
        return fmt_f(x, prec);
    }
    let s = format!("{:.*e}", prec, x);
    let (mant, exp) = s.split_once('e').expect("exponent");
    let exp: i32 = exp.parse().expect("exponent value");
    format!("{}e{}{:02}", mant, if exp < 0 { '-' } else { '+' }, exp.abs())
}

/// C printf `%.<prec>g` (no '#' flag); plain `%g` is prec 6.
pub fn fmt_g(x: f64, prec: usize) -> String {
    if !x.is_finite() {
        return fmt_f(x, prec);
    }
    let p = if prec == 0 { 1 } else { prec };
    // X = exponent of the %e conversion with precision P-1 (after rounding)
    let e = format!("{:.*e}", p - 1, x);
    let x_exp: i64 = e.split_once('e').expect("exponent").1.parse().expect("exponent value");
    let s = if (p as i64) > x_exp && x_exp >= -4 {
        fmt_f(x, (p as i64 - 1 - x_exp) as usize)
    } else {
        fmt_e(x, p - 1)
    };
    // remove trailing zeros from the fraction, then a trailing '.'
    let (body, tail) = match s.find('e') {
        Some(k) => s.split_at(k),
        None => (s.as_str(), ""),
    };
    if body.contains('.') {
        format!("{}{}", body.trim_end_matches('0').trim_end_matches('.'), tail)
    } else {
        s
    }
}

/// Minimal printf for the progress formats (%d, %Nd, %-Nd, %i, %%).
/// Supports flags '-', '0', '+', ' ', a width, a precision and the d/i/u conversions
/// (length modifiers h/l are skipped). Missing arguments print as 0.
pub fn cfmt(fmt: &str, args: &[i64]) -> String {
    let b = fmt.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(b.len() + 16);
    let mut iarg = 0usize;
    let mut k = 0usize;
    while k < b.len() {
        let c = b[k];
        if c != b'%' {
            out.push(c);
            k += 1;
            continue;
        }
        k += 1;
        if k < b.len() && b[k] == b'%' {
            out.push(b'%');
            k += 1;
            continue;
        }
        let (mut left, mut zero, mut plus, mut space) = (false, false, false, false);
        while k < b.len() {
            match b[k] {
                b'-' => left = true,
                b'0' => zero = true,
                b'+' => plus = true,
                b' ' => space = true,
                _ => break,
            }
            k += 1;
        }
        let mut width = 0usize;
        while k < b.len() && b[k].is_ascii_digit() {
            width = width * 10 + (b[k] - b'0') as usize;
            k += 1;
        }
        let mut prec: Option<usize> = None;
        if k < b.len() && b[k] == b'.' {
            k += 1;
            let mut p = 0usize;
            while k < b.len() && b[k].is_ascii_digit() {
                p = p * 10 + (b[k] - b'0') as usize;
                k += 1;
            }
            prec = Some(p);
        }
        while k < b.len() && (b[k] == b'l' || b[k] == b'h') {
            k += 1;
        }
        assert!(k < b.len(), "cfmt: truncated conversion in {:?}", fmt);
        let conv = b[k];
        k += 1;
        assert!(conv == b'd' || conv == b'i' || conv == b'u', "cfmt: unsupported conversion in {:?}", fmt);
        let v = args.get(iarg).copied().unwrap_or(0);
        iarg += 1;
        let mut digits = v.unsigned_abs().to_string();
        if let Some(p) = prec {
            if p == 0 && v == 0 {
                digits.clear();
            }
            while digits.len() < p {
                digits.insert(0, '0');
            }
        }
        let sign = if v < 0 {
            "-"
        } else if plus {
            "+"
        } else if space {
            " "
        } else {
            ""
        };
        let len = sign.len() + digits.len();
        let pad = width.saturating_sub(len);
        if left {
            out.extend_from_slice(sign.as_bytes());
            out.extend_from_slice(digits.as_bytes());
            out.extend(std::iter::repeat(b' ').take(pad));
        } else if zero && prec.is_none() {
            out.extend_from_slice(sign.as_bytes());
            out.extend(std::iter::repeat(b'0').take(pad));
            out.extend_from_slice(digits.as_bytes());
        } else {
            out.extend(std::iter::repeat(b' ').take(pad));
            out.extend_from_slice(sign.as_bytes());
            out.extend_from_slice(digits.as_bytes());
        }
    }
    String::from_utf8(out).expect("cfmt output is valid UTF-8")
}

/* ------------------------------------------------------------------------- */
/* ProgressReport / LogMLRates / LogTree  (FastTree.c 2486-2544)             */
/* ------------------------------------------------------------------------- */

/// (time_begin, time_last); None == !time_set
static PROGRESS_TIMES: Mutex<Option<(Instant, Instant)>> = Mutex::new(None);

/// ProgressReport: prints only if >0.1 s since last report (global timer state)
pub fn progress_report(fmt: &str, i1: i64, i2: i64, i3: i64, i4: i64) {
    let o = opts();
    if !o.show_progress {
        return;
    }
    let mut guard = PROGRESS_TIMES.lock().expect("progress timer lock");
    let time_now = Instant::now();
    let (time_begin, time_last) = *guard.get_or_insert((time_now, time_now));
    let elapsed = time_now.duration_since(time_last);
    // C: elapsed.tv_sec > 1 || elapsed.tv_usec > 100*1000 || verbose > 1
    if elapsed.as_secs() > 1 || elapsed.subsec_micros() > 100 * 1000 || o.verbose > 1 {
        let total = time_now.duration_since(time_begin);
        let mut s = format!("{:7}.{:02} seconds: ", total.as_secs() as i32, (total.subsec_micros() / 10000) as i32);
        s.push_str(&cfmt(fmt, &[i1, i2, i3, i4]));
        if o.verbose > 1 || !std::io::stderr().is_terminal() {
            s.push('\n');
        } else {
            s.push_str("   \r");
        }
        let mut err = std::io::stderr().lock();
        err.write_all(s.as_bytes()).expect("write to stderr");
        err.flush().expect("flush stderr");
        *guard = Some((time_begin, time_now));
    }
}

/// LogMLRates
pub fn log_ml_rates(fp_log: Option<&mut dyn Write>, nj: &Nj) {
    if let Some(fp) = fp_log {
        let rates = &nj.rates;
        let mut s = format!("NCategories\t{}\nRates", rates.n_rate_categories);
        assert!(rates.n_rate_categories > 0);
        for i_rate in 0..rates.n_rate_categories as usize {
            s.push(' ');
            s.push_str(&fmt_f(rates.rates[i_rate], 6));
        }
        s.push_str("\nSiteCategories");
        for i_pos in 0..nj.n_pos as usize {
            let i_rate = rates.ratecat[i_pos] as i32;
            s.push_str(&format!(" {}", i_rate + 1));
        }
        s.push('\n');
        fp.write_all(s.as_bytes()).expect("write to log file");
        fp.flush().expect("flush log file");
    }
}

/// LogTree: writes `label` (already formatted), a tab, then the tree without support
pub fn log_tree(label: &str, fp_log: Option<&mut dyn Write>, nj: &Nj, names: &[Vec<u8>], unique: &Uniquify, quote: bool) {
    if let Some(fp) = fp_log {
        fp.write_all(label.as_bytes()).expect("write to log file");
        fp.write_all(b"\t").expect("write to log file");
        print_nj(fp, nj, names, unique, /*support*/ false, quote);
        fp.flush().expect("flush log file");
    }
}

/* ------------------------------------------------------------------------- */
/* Tree reading (FastTree.c 3143-3462)                                       */
/* ------------------------------------------------------------------------- */

/// C isspace() in the "C" locale
#[inline]
fn c_isspace(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r')
}

/// The C-string view of a buffer (up to the first NUL)
#[inline]
fn cstr(s: &[u8]) -> &[u8] {
    match s.iter().position(|&c| c == 0) {
        Some(k) => &s[..k],
        None => s,
    }
}

/// fgetc without consuming (ungetc is then "do not consume"); None == EOF (or read error)
fn peek_byte(fp: &mut dyn BufRead) -> Option<u8> {
    loop {
        match fp.fill_buf() {
            Ok(b) => return b.first().copied(),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }
}

fn read_tree_token(fp: &mut dyn BufRead) -> Option<Vec<u8>> {
    let mut buf: Vec<u8> = Vec::new();
    while let Some(c) = peek_byte(fp) {
        if c == b'(' || c == b')' || c == b':' || c == b';' || c == b',' {
            /* standalone token */
            if buf.is_empty() {
                fp.consume(1);
                buf.push(c);
            }
            /* else leave c in the stream (ungetc) */
            return Some(buf);
        }
        fp.consume(1);
        if c_isspace(c) {
            if !buf.is_empty() {
                return Some(buf);
            }
            /* else ignore whitespace at beginning of token */
        } else {
            /* not whitespace or standalone token */
            buf.push(c);
            if buf.len() >= BUFFER_SIZE {
                let mut err = std::io::stderr().lock();
                let _ = err.write_all(b"Token too long in tree file, token begins with\n");
                let _ = err.write_all(cstr(&buf[..BUFFER_SIZE - 1]));
                let _ = err.write_all(b"\n");
                std::process::exit(1);
            }
        }
    }
    if !buf.is_empty() {
        /* return the token we have so far */
        return Some(buf);
    }
    None
}

fn read_tree_error(err: &str, token: Option<&[u8]>) -> ! {
    let mut e = std::io::stderr().lock();
    let _ = e.write_all(b"Tree parse error: unexpected token '");
    let _ = e.write_all(match token {
        None => b"(End of file)",
        Some(t) => cstr(t),
    });
    let _ = e.write_all(format!("' -- {}\n", err).as_bytes());
    std::process::exit(1);
}

#[inline]
fn tok_first(t: &[u8]) -> u8 {
    t.first().copied().unwrap_or(0)
}

fn read_tree_add_child(parent: i32, child: i32, parents: &mut [i32], children: &mut [Children]) {
    assert!(parent >= 0);
    assert!(child >= 0);
    assert!(parents[child as usize] < 0);
    let pc = &mut children[parent as usize];
    assert!(pc.n_child < 3);
    parents[child as usize] = parent;
    pc.child[pc.n_child as usize] = child;
    pc.n_child += 1;
}

fn read_tree_maybe_add_leaf(parent: i32, name: &[u8], hashnames: &HashStrings, unique: &Uniquify,
                            parents: &mut [i32], children: &mut [Children]) {
    let name = cstr(name);
    if hashnames.count(name) != 1 {
        read_tree_error("not recognized as a sequence name", Some(name));
    }
    let i_seq_nonunique = hashnames.first(name);
    assert!(i_seq_nonunique >= 0 && i_seq_nonunique < unique.n_seq);
    let i_seq_unique = unique.aln_to_uniq[i_seq_nonunique as usize];
    assert!(i_seq_unique >= 0 && i_seq_unique < unique.n_unique);
    /* Either record this leaves' parent (if it is -1) or ignore this leaf (if already seen) */
    if parents[i_seq_unique as usize] < 0 {
        read_tree_add_child(parent, i_seq_unique, parents, children);
        if opts().verbose > 5 {
            eprintln!("Found leaf uniq{} name {} child of {}", i_seq_unique, String::from_utf8_lossy(name), parent);
        }
    } else if opts().verbose > 5 {
        eprintln!("Skipped redundant leaf uniq{} name {}", i_seq_unique, String::from_utf8_lossy(name));
    }
}

fn read_tree_remove(parents: &mut [i32], children: &mut [Children], node: i32) {
    if opts().verbose > 5 {
        eprintln!("Removing node {} parent {}", node, parents[node as usize]);
    }
    assert!(parents[node as usize] >= 0);
    let parent = parents[node as usize];
    parents[node as usize] = -1;
    let mut pc = children[parent as usize];
    let mut oldn = 0;
    while oldn < pc.n_child {
        if pc.child[oldn as usize] == node {
            break;
        }
        oldn += 1;
    }
    assert!(oldn < pc.n_child);

    /* move successor nodes back in child list and shorten list */
    for i in oldn..pc.n_child - 1 {
        pc.child[i as usize] = pc.child[i as usize + 1];
    }
    pc.n_child -= 1;

    /* add its children to parent's child list */
    let nc = &mut children[node as usize];
    if nc.n_child > 0 {
        assert!(nc.n_child <= 2);
        assert!(pc.n_child < 3);
        assert!(pc.n_child + nc.n_child <= 3);
        for j in 0..nc.n_child as usize {
            if opts().verbose > 5 {
                eprintln!("Repointing parent {} to child {}", parent, nc.child[j]);
            }
            pc.child[pc.n_child as usize] = nc.child[j];
            pc.n_child += 1;
            parents[nc.child[j] as usize] = parent;
        }
        nc.n_child = 0;
    }
    children[parent as usize] = pc;
}

pub fn read_tree(nj: &mut Nj, unique: &Uniquify, hashnames: &HashStrings, fp: &mut dyn BufRead) {
    assert!(nj.n_seq == unique.n_unique);
    let verbose = opts().verbose;
    /* First, do a preliminary parse of the tree to with non-unique leaves ignored
       We need to store this separately from NJ because it may have too many internal nodes
       (matching sequences show up once in the NJ but could be in multiple places in the tree)
       Will use iUnique as the index of nodes, as in the NJ structure
    */
    let maxnodes = unique.n_seq * 2;
    let mut maxnode = unique.n_seq;
    let mut parent: Vec<i32> = vec![-1; maxnodes as usize];
    let mut children: Vec<Children> = vec![Children { n_child: 0, child: [0; 3] }; maxnodes as usize];
    let mut root = maxnode;
    maxnode += 1;

    /* The stack is the current path to the root, with the root at the first (top) position */
    let mut stack: Vec<i32> = Vec::with_capacity(maxnodes as usize);
    stack.push(root);
    let mut n_down: i32 = 0;
    let mut n_up: i32 = 0;

    let token = read_tree_token(fp);
    match &token {
        Some(t) if tok_first(t) == b'(' => {}
        _ => read_tree_error("No '(' at start", token.as_deref()),
    }
    /* nDown is still 0 because we have created the root */

    while let Some(token) = read_tree_token(fp) {
        let t0 = tok_first(&token);
        if n_down > 0 {
            /* In a stream of parentheses */
            if t0 == b'(' {
                n_down += 1;
            } else if t0 == b',' || t0 == b';' || t0 == b':' || t0 == b')' {
                read_tree_error("while reading parentheses", Some(&token));
            } else {
                /* Add intermediate nodes if nDown was > 1 (for nDown=1, the only new node is the leaf) */
                while n_down > 0 {
                    n_down -= 1;
                    let new = maxnode;
                    maxnode += 1;
                    assert!(new < maxnodes);
                    let top = *stack.last().unwrap();
                    read_tree_add_child(top, new, &mut parent, &mut children);
                    if verbose > 5 {
                        eprintln!("Added internal child {} of {}, stack size increase to {}", new, top, stack.len() + 1);
                    }
                    stack.push(new);
                    assert!((stack.len() as i32) < maxnodes);
                }
                n_down = -1; /* C: `while (nDown-- > 0)` exits with nDown == -1 (acts like 0) */
                read_tree_maybe_add_leaf(*stack.last().unwrap(), &token, hashnames, unique, &mut parent, &mut children);
            }
        } else if n_up > 0 {
            if t0 == b';' {
                /* end the tree? */
                if n_up != stack.len() as i32 {
                    read_tree_error("unbalanced parentheses", Some(&token));
                } else {
                    break;
                }
            } else if t0 == b')' {
                n_up += 1;
            } else if t0 == b'(' {
                read_tree_error("unexpected '(' after ')'", Some(&token));
            } else if t0 == b':' {
                let t = read_tree_token(fp);
                /* Read the branch length and ignore it */
                match &t {
                    Some(t) if tok_first(t) == b'-' || tok_first(t).is_ascii_digit() => {}
                    _ => read_tree_error("not recognized as a branch length", t.as_deref()),
                }
            } else if t0 == b',' {
                /* Go back up the stack the correct #times */
                while n_up > 0 {
                    n_up -= 1;
                    stack.pop();
                    if verbose > 5 && !stack.is_empty() {
                        eprintln!("Up to nUp={} stack size {} at {}", n_up, stack.len(), stack[stack.len() - 1]);
                    }
                    if stack.is_empty() {
                        read_tree_error("too many ')'", Some(&token));
                    }
                }
                n_up = 0;
            } else if t0 == b'-' || t0.is_ascii_digit() {
                /* ignore bootstrap value */
            } else {
                let mut e = std::io::stderr().lock();
                let _ = e.write_all(b"Warning while parsing tree: non-numeric label ");
                let _ = e.write_all(cstr(&token));
                let _ = e.write_all(b" for internal node\n");
            }
        } else if t0 == b'(' {
            n_down = 1;
        } else if t0 == b')' {
            n_up = 1;
        } else if t0 == b':' {
            let t = read_tree_token(fp);
            match &t {
                Some(t) if tok_first(t) == b'-' || tok_first(t).is_ascii_digit() => {}
                _ => read_tree_error("not recognized as a branch length", t.as_deref()),
            }
        } else if t0 == b',' {
            /* do nothing */
        } else if t0 == b';' {
            read_tree_error("unexpected token", Some(&token));
        } else {
            read_tree_maybe_add_leaf(*stack.last().unwrap(), &token, hashnames, unique, &mut parent, &mut children);
        }
    }

    /* Verify that all sequences were seen */
    for i in 0..unique.n_unique as usize {
        if parent[i] < 0 {
            eprint!(
                "Alignment sequence {} (unique {}) absent from input tree\n\
                 The starting tree (the argument to -intree) must include all sequences in the alignment!\n",
                unique.unique_first[i], i
            );
            std::process::exit(1);
        }
    }

    /* Simplify the tree -- remove all internal nodes with < 2 children
       Keep trying until no nodes get removed
    */
    loop {
        let mut n_removed = 0;
        /* Here stack is the list of nodes we haven't visited yet while doing
           a tree traversal */
        stack.clear();
        stack.push(root);
        while let Some(node) = stack.pop() {
            if node >= unique.n_unique {
                /* internal node */
                if children[node as usize].n_child <= 1 {
                    if node != root {
                        read_tree_remove(&mut parent, &mut children, node);
                        n_removed += 1;
                    } else if children[node as usize].n_child == 1 {
                        let newroot = children[node as usize].child[0];
                        parent[newroot as usize] = -1;
                        children[root as usize].n_child = 0;
                        n_removed += 1;
                        if verbose > 5 {
                            eprintln!("Changed root from {} to {}", root, newroot);
                        }
                        root = newroot;
                        stack.push(newroot);
                    }
                } else {
                    for j in 0..children[node as usize].n_child as usize {
                        assert!((stack.len() as i32) < maxnodes);
                        stack.push(children[node as usize].child[j]);
                        if verbose > 5 {
                            eprintln!("Added {} to stack", stack[stack.len() - 1]);
                        }
                    }
                }
            }
        }
        if n_removed == 0 {
            break;
        }
    }

    /* Simplify the root node to 3 children if it has 2 */
    if children[root as usize].n_child == 2 {
        for i in 0..2 {
            let child = children[root as usize].child[i];
            assert!(child >= 0 && child < maxnodes);
            if children[child as usize].n_child == 2 {
                read_tree_remove(&mut parent, &mut children, child); /* replace root -> child -> A,B with root->A,B */
                break;
            }
        }
    }

    if verbose > 5 {
        for i in 0..maxnodes as usize {
            eprintln!("Simplfied node {} has parent {} nchild {}", i, parent[i], children[i].n_child);
        }
    }

    /* Map the remaining internal nodes to NJ nodes */
    let mut map: Vec<i32> = vec![-1; maxnodes as usize];
    for i in 0..unique.n_unique {
        map[i as usize] = i;
    }
    stack.clear();
    stack.push(root);
    while let Some(node) = stack.pop() {
        if node >= unique.n_unique {
            /* internal node */
            assert!(node == root || children[node as usize].n_child > 1);
            map[node as usize] = nj.maxnode;
            nj.maxnode += 1;
            for i in 0..children[node as usize].n_child as usize {
                assert!((stack.len() as i32) < maxnodes);
                stack.push(children[node as usize].child[i]);
            }
        }
    }
    if verbose > 5 {
        for i in 0..maxnodes as usize {
            eprintln!("Map {} to {} (parent {} nchild {})", i, map[i], parent[i], children[i].n_child);
        }
    }

    /* Set NJ->parent, NJ->children, NJ->root */
    nj.root = map[root as usize];
    for node in 0..maxnodes as usize {
        let njnode = map[node];
        if njnode >= 0 {
            let c = children[node];
            let njc = &mut nj.child[njnode as usize];
            njc.n_child = c.n_child;
            for i in 0..c.n_child as usize {
                assert!(c.child[i] >= 0 && c.child[i] < maxnodes);
                njc.child[i] = map[c.child[i] as usize];
            }
            if parent[node] >= 0 {
                nj.parent[njnode as usize] = map[parent[node] as usize];
            }
        }
    }

    /* Make sure that parent/child relationships match */
    for i in 0..nj.maxnode {
        let c = nj.child[i as usize];
        for j in 0..c.n_child as usize {
            assert!(c.child[j] >= 0 && c.child[j] < nj.maxnode && nj.parent[c.child[j] as usize] == i);
        }
    }
    assert!(nj.parent[nj.root as usize] < 0);

    /* Compute profiles as balanced -- the NNI stage will recompute these
       profiles anyway
    */
    let mut traversal = crate::tree::init_traversal(nj);
    let mut node = nj.root;
    loop {
        node = crate::tree::traverse_postorder(node, nj, &mut traversal, None);
        if node < 0 {
            break;
        }
        if node >= nj.n_seq && node != nj.root {
            crate::profile::set_profile(nj, node, /*noweight*/ -1.0);
        }
    }
}

/* ------------------------------------------------------------------------- */
/* Tree printing (FastTree.c 3463-3628)                                      */
/* ------------------------------------------------------------------------- */

/// Print topology using node indices as node names
pub fn print_nj_internal(fp: &mut dyn Write, nj: &Nj, use_len: bool) {
    if nj.n_seq < 4 {
        return;
    }
    let mut out: Vec<u8> = Vec::new();
    /* (node, end) */
    let mut stack: Vec<(i32, bool)> = Vec::with_capacity(nj.maxnodes as usize);
    stack.push((nj.root, false));

    while let Some((node, end)) = stack.pop() {
        if node < nj.n_seq {
            if nj.child[nj.parent[node as usize] as usize].child[0] != node {
                out.push(b',');
            }
            out.extend_from_slice(node.to_string().as_bytes());
            if use_len {
                out.push(b':');
                out.extend_from_slice(fmt_f(nj.branchlength[node as usize], 4).as_bytes());
            }
        } else if end {
            out.push(b')');
            out.extend_from_slice(node.to_string().as_bytes());
            if use_len {
                out.push(b':');
                out.extend_from_slice(fmt_f(nj.branchlength[node as usize], 4).as_bytes());
            }
        } else {
            if node != nj.root && nj.child[nj.parent[node as usize] as usize].child[0] != node {
                out.push(b',');
            }
            out.push(b'(');
            stack.push((node, true));
            let c = &nj.child[node as usize];
            /* put children on in reverse order because we use the last one first */
            for i in (0..c.n_child as usize).rev() {
                stack.push((c.child[i], false));
            }
        }
    }
    out.extend_from_slice(b";\n");
    fp.write_all(&out).expect("write tree");
}

#[inline]
fn push_name(out: &mut Vec<u8>, name: &[u8], quote: bool) {
    if quote {
        out.push(b'\'');
    }
    out.extend_from_slice(cstr(name));
    if quote {
        out.push(b'\'');
    }
}

pub fn print_nj(fp: &mut dyn Write, nj: &Nj, names: &[Vec<u8>], unique: &Uniquify, show_support: bool, quote_names: bool) {
    /* And print the tree: depth first search
     * The stack contains
     * list of remaining children with their depth
     * parent node, with a flag of -1 so I know to print right-paren
     */
    let mut out: Vec<u8> = Vec::new();
    if nj.n_seq == 1 && unique.aln_next[unique.unique_first[0] as usize] >= 0 {
        /* Special case -- otherwise we end up with double parens */
        let first = unique.unique_first[0];
        assert!(first >= 0 && first < unique.n_seq);
        out.push(b'(');
        push_name(&mut out, &names[first as usize], quote_names);
        out.extend_from_slice(b":0.0");
        let mut i_name = unique.aln_next[first as usize];
        while i_name >= 0 {
            assert!(i_name < unique.n_seq);
            out.push(b',');
            push_name(&mut out, &names[i_name as usize], quote_names);
            out.extend_from_slice(b":0.0");
            i_name = unique.aln_next[i_name as usize];
        }
        out.extend_from_slice(b");\n");
        fp.write_all(&out).expect("write tree");
        return;
    }

    /* (node, end) */
    let mut stack: Vec<(i32, bool)> = Vec::with_capacity(nj.maxnodes as usize);
    stack.push((nj.root, false));

    while let Some((node, end)) = stack.pop() {
        if node < nj.n_seq {
            if nj.child[nj.parent[node as usize] as usize].child[0] != node {
                out.push(b',');
            }
            let first = unique.unique_first[node as usize];
            assert!(first >= 0 && first < unique.n_seq);
            /* Print the name, or the subtree of duplicate names */
            if unique.aln_next[first as usize] == -1 {
                push_name(&mut out, &names[first as usize], quote_names);
            } else {
                out.push(b'(');
                push_name(&mut out, &names[first as usize], quote_names);
                out.extend_from_slice(b":0.0");
                let mut i_name = unique.aln_next[first as usize];
                while i_name >= 0 {
                    assert!(i_name < unique.n_seq);
                    out.push(b',');
                    push_name(&mut out, &names[i_name as usize], quote_names);
                    out.extend_from_slice(b":0.0");
                    i_name = unique.aln_next[i_name as usize];
                }
                out.push(b')');
            }
            /* Print the branch length (USE_DOUBLE: FP_FORMAT "%.9f") */
            out.push(b':');
            out.extend_from_slice(fmt_f(nj.branchlength[node as usize], 9).as_bytes());
        } else if end {
            if node == nj.root {
                out.push(b')');
            } else if show_support {
                out.push(b')');
                out.extend_from_slice(fmt_f(nj.support[node as usize], 3).as_bytes());
                out.push(b':');
                out.extend_from_slice(fmt_f(nj.branchlength[node as usize], 9).as_bytes());
            } else {
                out.extend_from_slice(b"):");
                out.extend_from_slice(fmt_f(nj.branchlength[node as usize], 9).as_bytes());
            }
        } else {
            if node != nj.root && nj.child[nj.parent[node as usize] as usize].child[0] != node {
                out.push(b',');
            }
            out.push(b'(');
            stack.push((node, true));
            let c = &nj.child[node as usize];
            /* put children on in reverse order because we use the last one first */
            for i in (0..c.n_child as usize).rev() {
                stack.push((c.child[i], false));
            }
        }
    }
    out.extend_from_slice(b";\n");
    fp.write_all(&out).expect("write tree");
}

/* ------------------------------------------------------------------------- */
/* Alignment reading (FastTree.c 3629-3905)                                  */
/* ------------------------------------------------------------------------- */

/// fgets(buf, BUFFER_SIZE, fp) on a BufRead: reads up to BUFFER_SIZE-1 bytes, stopping
/// after a '\n'; consumes exactly those bytes. The result is cut at the first NUL
/// (every C use is via the C string). Returns false at EOF with nothing read, or on a
/// read error (which sets *ferror).
fn fgets(fp: &mut dyn BufRead, buf: &mut Vec<u8>, ferror: &mut bool) -> bool {
    buf.clear();
    let max = BUFFER_SIZE - 1;
    let mut done = false;
    while !done {
        let avail = match fp.fill_buf() {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => {
                *ferror = true;
                return false;
            }
        };
        if avail.is_empty() {
            break;
        }
        let take = (max - buf.len()).min(avail.len());
        let n = match avail[..take].iter().position(|&c| c == b'\n') {
            Some(k) => {
                done = true;
                k + 1
            }
            None => take,
        };
        buf.extend_from_slice(&avail[..n]);
        fp.consume(n);
        if buf.len() >= max {
            done = true;
        }
    }
    if buf.is_empty() {
        return false;
    }
    if let Some(k) = buf.iter().position(|&c| c == 0) {
        buf.truncate(k);
    }
    true
}

/// sscanf(buf, "%d%d", &a, &b) == 2
fn scan_two_ints(buf: &[u8]) -> Option<(i32, i32)> {
    fn scan_int(b: &[u8], k: &mut usize) -> Option<i32> {
        while *k < b.len() && c_isspace(b[*k]) {
            *k += 1;
        }
        let mut neg = false;
        if *k < b.len() && (b[*k] == b'+' || b[*k] == b'-') {
            neg = b[*k] == b'-';
            *k += 1;
        }
        let start = *k;
        let mut v: i64 = 0;
        while *k < b.len() && b[*k].is_ascii_digit() {
            v = v.saturating_mul(10).saturating_add((b[*k] - b'0') as i64);
            *k += 1;
        }
        if *k == start {
            return None;
        }
        Some((if neg { -v } else { v }) as i32)
    }
    let mut k = 0;
    let a = scan_int(buf, &mut k)?;
    let b = scan_int(buf, &mut k)?;
    Some((a, b))
}

fn exit_msg(parts: &[&[u8]]) -> ! {
    let mut e = std::io::stderr().lock();
    for p in parts {
        let _ = e.write_all(p);
    }
    std::process::exit(1);
}

/// ReadAlignment: fasta or phylip interleaved; exits(1) with upstream messages on errors.
pub fn read_alignment(fp: &mut dyn BufRead, quote: bool) -> Alignment {
    /* bQuote supports the -quote option */
    let mut ferror = false;
    let mut n_seq: i32 = 0;
    let mut n_pos: i32 = 0;
    let mut names: Vec<Vec<u8>>;
    let mut seqs: Vec<Vec<u8>>;
    let mut buf: Vec<u8> = Vec::with_capacity(BUFFER_SIZE);
    if !fgets(fp, &mut buf, &mut ferror) {
        eprint!("Error reading header line\n");
        std::process::exit(1);
    }
    if buf.first() == Some(&b'>') {
        /* FASTA, truncate names at any of these */
        let name_stop: &[u8] = if quote { b"'\t\r\n" } else { b"(),: \t\r\n" };
        let seq_skip: &[u8] = b" \t\r\n"; /* skip these characters in the sequence */
        names = Vec::new();
        /* None == C NULL sequence */
        let mut oseqs: Vec<Option<Vec<u8>>> = Vec::new();
        loop {
            /* loop over lines */
            if buf.first() == Some(&b'>') {
                /* truncate the name */
                let end = buf[1..].iter().position(|c| name_stop.contains(c)).map_or(buf.len(), |k| k + 1);
                n_seq += 1;
                names.push(buf[1..end].to_vec());
                oseqs.push(None);
            } else {
                /* count non-space characters and append to sequence */
                let cur = oseqs.last_mut().expect("sequence slot");
                let n_old = cur.as_ref().map_or(0, |s| s.len());
                if cur.is_some() && n_old == 0 {
                    /* C: myrealloc(data!=NULL, szOld=0, ...) */
                    eprint!("Empty myrealloc\n");
                    std::process::exit(1);
                }
                let s = cur.get_or_insert_with(Vec::new);
                s.extend(buf.iter().copied().filter(|c| !seq_skip.contains(c)));
                if s.len() as i32 > n_pos {
                    n_pos = s.len() as i32;
                }
            }
            if !fgets(fp, &mut buf, &mut ferror) {
                break;
            }
        }
        if oseqs[n_seq as usize - 1].is_none() {
            exit_msg(&[b"No sequence data for last entry ", &names[n_seq as usize - 1], b"\n"]);
        }
        seqs = oseqs
            .into_iter()
            .enumerate()
            .map(|(i, s)| s.unwrap_or_else(|| panic!("NULL sequence for entry {} (upstream strlen(NULL) crash)", i)))
            .collect();
    } else {
        /* PHYLIP interleaved-like format
           Allow arbitrary length names, require spaces between names and sequences
           Allow multiple alignments, either separated by a single empty line (e.g. seqboot output)
           or not.
        */
        if buf.first() == Some(&b'\n') || buf.first() == Some(&b'\r') {
            if !fgets(fp, &mut buf, &mut ferror) {
                eprint!("Empty header line followed by EOF\n");
                std::process::exit(1);
            }
        }
        match scan_two_ints(&buf) {
            Some((a, b)) if a >= 1 && b >= 1 => {
                n_seq = a;
                n_pos = b;
            }
            _ => exit_msg(&[b"Error parsing header line:", &buf, b"\n"]),
        }
        let mut onames: Vec<Option<Vec<u8>>> = vec![None; n_seq as usize];
        seqs = (0..n_seq).map(|_| Vec::with_capacity(n_pos as usize)).collect();
        let mut i_seq: i32 = 0;

        while fgets(fp, &mut buf, &mut ferror) {
            let b0 = buf.first().copied().unwrap_or(0);
            if (b0 == b'\n' || b0 == b'\r') && (i_seq == n_seq || i_seq == 0) {
                i_seq = 0;
            } else {
                let mut j = 0usize; /* character just past end of name */
                if b0 == b' ' {
                    assert!(i_seq < n_seq, "phylip continuation line past the last sequence (upstream reads out of bounds)");
                    if onames[i_seq as usize].is_none() {
                        exit_msg(&[b"No name in phylip line ", &buf]);
                    }
                } else {
                    while j < buf.len() && buf[j] != b'\n' && buf[j] != b' ' {
                        j += 1;
                    }
                    if j >= buf.len() || buf[j] != b' ' || j == 0 {
                        exit_msg(&[b"No sequence in phylip line ", &buf]);
                    }
                    if i_seq >= n_seq {
                        eprint!("No empty line between sequence blocks (is the sequence count wrong?)\n");
                        std::process::exit(1);
                    }
                    match &onames[i_seq as usize] {
                        None => {
                            /* save the name */
                            onames[i_seq as usize] = Some(buf[..j].to_vec());
                        }
                        Some(name) => {
                            /* check the name */
                            if name[..] != buf[..j] {
                                exit_msg(&[b"Wrong name in phylip line ", &buf, b"\nExpected ", name, b"\n"]);
                            }
                        }
                    }
                }
                let seq = &mut seqs[i_seq as usize];
                while j < buf.len() && buf[j] != b'\n' {
                    if buf[j] != b' ' {
                        if seq.len() as i32 >= n_pos {
                            exit_msg(&[
                                format!("Too many characters (expected {}) for sequence named ", n_pos).as_bytes(),
                                onames[i_seq as usize].as_deref().unwrap(),
                                b"\nSo far have:\n",
                                seq,
                                b"\n",
                            ]);
                        }
                        seq.push(buf[j].to_ascii_uppercase());
                    }
                    j += 1;
                }
                if opts().verbose > 10 {
                    eprintln!(
                        "Read iSeq {} name {} seqsofar {}",
                        i_seq,
                        String::from_utf8_lossy(onames[i_seq as usize].as_deref().unwrap()),
                        String::from_utf8_lossy(seq)
                    );
                }
                i_seq += 1;
                if i_seq == n_seq && seqs[0].len() as i32 == n_pos {
                    break; /* finished alignment */
                }
            } /* end else non-empty phylip line */
        }
        if i_seq != n_seq && i_seq != 0 {
            eprint!("Wrong number of sequences: expected {}\n", n_seq);
            std::process::exit(1);
        }
        names = onames
            .into_iter()
            .map(|n| n.unwrap_or_else(|| panic!("phylip sequence without a name (upstream NULL name)")))
            .collect();
    }
    /* Check lengths of sequences */
    for i in 0..n_seq as usize {
        let seqlen = seqs[i].len() as i32;
        if seqlen != n_pos {
            exit_msg(&[
                b"Wrong number of characters for ",
                &names[i],
                format!(
                    ": expected {} but have {} instead.\n\
                     This sequence may be truncated, or another sequence may be too long.\n",
                    n_pos, seqlen
                )
                .as_bytes(),
            ]);
        }
    }
    /* Replace "." with "-" and warn if we find any */
    /* If nucleotide sequences, replace U with T and N with X */
    let nt = opts().n_codes == 4;
    let mut find_dot = false;
    for s in seqs.iter_mut() {
        for p in s.iter_mut() {
            if *p == b'.' {
                find_dot = true;
                *p = b'-';
            }
            if nt && *p == b'U' {
                *p = b'T';
            }
            if nt && *p == b'N' {
                *p = b'X';
            }
        }
    }
    if find_dot {
        eprint!("Warning! Found \".\" character(s). These are treated as gaps\n");
    }

    if ferror {
        eprint!("Error reading input file\n");
        std::process::exit(1);
    }

    Alignment { n_pos, n_seq, names, seqs }
}

/* ------------------------------------------------------------------------- */
/* Constraints and uniquify (FastTree.c 3880-3905, 9277-9320)                */
/* ------------------------------------------------------------------------- */

/// Indexed by iUnique; None == NULL string
pub fn aln_to_constraints(constraints: &Alignment, unique: &Uniquify, hashnames: &HashStrings) -> Vec<Option<Vec<u8>>> {
    /* look up constraints as names and map to unique-space */
    let mut uniq_constraints: Vec<Option<Vec<u8>>> = vec![None; unique.n_unique as usize];
    for i in 0..constraints.n_seq as usize {
        let name = &constraints.names[i];
        let constraint_seq = &constraints.seqs[i];
        if hashnames.count(name) != 1 {
            exit_msg(&[b"Sequence ", name, b" from constraints file is not in the alignment\n"]);
        }
        let i_seq_nonunique = hashnames.first(name);
        assert!(i_seq_nonunique >= 0 && i_seq_nonunique < unique.n_seq);
        let i_seq_unique = unique.aln_to_uniq[i_seq_nonunique as usize];
        assert!(i_seq_unique >= 0 && i_seq_unique < unique.n_unique);
        match &uniq_constraints[i_seq_unique as usize] {
            Some(existing) => {
                /* Already set a constraint for this group of sequences!
                   Warn that we are ignoring this one unless the constraints match */
                if existing != constraint_seq {
                    let mut e = std::io::stderr().lock();
                    let _ = e.write_all(b"Warning: ignoring constraints for ");
                    let _ = e.write_all(name);
                    let _ = e.write_all(b":\n");
                    let _ = e.write_all(constraint_seq);
                    let _ = e.write_all(b"\nAnother sequence has the same sequence but different constraints\n");
                }
            }
            None => uniq_constraints[i_seq_unique as usize] = Some(constraint_seq.clone()),
        }
    }
    uniq_constraints
}

/// UniquifyAln. As in C, unique_first/aln_next/aln_to_uniq have n_seq entries
/// (unique_first is -1 past n_unique); unique_seq has n_unique entries.
pub fn uniquify_aln(aln: &Alignment) -> Uniquify {
    let n = aln.n_seq as usize;
    let mut unique_seq: Vec<usize> = Vec::new(); /* iUnique -> index of seq in aln */
    let mut unique_first: Vec<i32> = vec![-1; n]; /* iUnique -> iFirst in aln */
    let mut aln_next: Vec<i32> = vec![-1; n]; /* i in aln -> next, or -1 */
    let mut aln_to_uniq: Vec<i32> = vec![-1; n]; /* i in aln -> iUnique */
    /* last member of each unique group (C walks alnNext from first; same result) */
    let mut unique_last: Vec<i32> = Vec::new();
    let mut hashseqs: HashMap<&[u8], i32> = HashMap::with_capacity(n);
    let mut n_unique_seq: i32 = 0;
    for i in 0..n {
        let first = *hashseqs.entry(&aln.seqs[i][..]).or_insert(i as i32);
        if first == i as i32 {
            unique_seq.push(i);
            unique_first[n_unique_seq as usize] = i as i32;
            aln_to_uniq[i] = n_unique_seq;
            unique_last.push(i as i32);
            n_unique_seq += 1;
        } else {
            let iu = aln_to_uniq[first as usize];
            let last = unique_last[iu as usize];
            assert!(last >= 0 && aln_next[last as usize] == -1);
            aln_next[last as usize] = i as i32;
            assert!(aln_to_uniq[last as usize] >= 0 && aln_to_uniq[last as usize] < n_unique_seq);
            aln_to_uniq[i] = aln_to_uniq[last as usize];
            unique_last[iu as usize] = i as i32;
        }
    }
    assert!(n_unique_seq > 0);
    Uniquify { n_seq: aln.n_seq, n_unique: n_unique_seq, unique_first, aln_next, aln_to_uniq, unique_seq }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Expected strings produced by glibc 2.39 printf (gcc, this host); fmt_* also matched
    /// glibc on 253k random/tie/special cases during the port (scratch-a/fmt).
    #[test]
    fn fmt_matches_glibc() {
        let _g = crate::opts::test_guard();
        let cases: &[(f64, &str, &str)] = &[
            (0.0, "%.9f", "0.000000000"),
            (-0.0, "%.9f", "-0.000000000"),
            (0.125, "%.2f", "0.12"),
            (0.375, "%.2f", "0.38"),
            (2.5, "%.0f", "2"),
            (-0.5, "%.0f", "-0"),
            (-1e-10, "%.9f", "-0.000000000"),
            (5e-10, "%.9f", "0.000000001"),
            (2.5e-9, "%.9f", "0.000000003"),
            (0.9995, "%.3f", "1.000"),
            (99.5, "%.4f", "99.5000"),
            (1e22, "%f", "10000000000000000000000.000000"),
            (1e300, "%.3g", "1e+300"),
            (123456.0, "%g", "123456"),
            (1234567.0, "%g", "1.23457e+06"),
            (999999.5, "%g", "1e+06"),
            (0.0001, "%g", "0.0001"),
            (9.9999e-5, "%g", "9.9999e-05"),
            (0.00001234, "%g", "1.234e-05"),
            (2.0 / 3.0, "%.17g", "0.66666666666666663"),
            (0.0, "%g", "0"),
            (-0.0, "%g", "-0"),
            (1.5, "%.0e", "2e+00"),
            (4.9e-324, "%e", "4.940656e-324"),
            (f64::INFINITY, "%f", "inf"),
            (f64::NEG_INFINITY, "%g", "-inf"),
            (f64::NAN, "%.3f", "nan"),
            (-f64::NAN, "%.3f", "-nan"),
        ];
        for &(x, f, want) in cases {
            let conv = f.as_bytes()[f.len() - 1];
            let prec = if f.len() > 2 { f[2..f.len() - 1].parse().unwrap() } else { 6 };
            let got = match conv {
                b'f' => fmt_f(x, prec),
                b'e' => fmt_e(x, prec),
                b'g' => fmt_g(x, prec),
                _ => unreachable!(),
            };
            assert_eq!(got, want, "{} of {:e}", f, x);
        }
    }

    #[test]
    fn cfmt_matches_glibc() {
        let _g = crate::opts::test_guard();
        assert_eq!(cfmt("Joined %6d of %6d", &[12, 3456, 0, 0]), "Joined     12 of   3456");
        assert_eq!(cfmt("SPR round %3d of %3d, %d of %d nodes", &[1, 2, 30, 400]), "SPR round   1 of   2, 30 of 400 nodes");
        assert_eq!(cfmt("%-5d|%05d|%2.2i|%i|%%|%+d", &[-3, -42, 7, 9, 5]), "-3   |-0042|07|9|%|+5");
        assert_eq!(cfmt("Read alignment", &[0, 0, 0, 0]), "Read alignment");
    }

    fn read(s: &str) -> (Alignment, Vec<u8>) {
        let mut cur = std::io::Cursor::new(s.as_bytes().to_vec());
        let a = read_alignment(&mut cur, false);
        let pos = cur.position() as usize;
        (a, s.as_bytes()[pos..].to_vec())
    }

    #[test]
    fn fasta_and_phylip() {
        let _g = crate::opts::test_guard();
        let (a, _) = read(">x1 desc\nac-\n.GT\n>y(2)\nAC GTTT\r\n");
        assert_eq!(a.names, vec![b"x1".to_vec(), b"y".to_vec()]);
        assert_eq!(a.seqs, vec![b"ac--GT".to_vec(), b"ACGTTT".to_vec()]);
        // interleaved phylip, two alignments on one stream
        let (a, rest) = read("2 6\nA  ac g\nBB TTT\n\n  tc a\n   GGG\n2 1\nA a\nB c\n");
        assert_eq!(a.names, vec![b"A".to_vec(), b"BB".to_vec()]);
        assert_eq!(a.seqs, vec![b"ACGTCA".to_vec(), b"TTTGGG".to_vec()]);
        assert_eq!(rest, b"2 1\nA a\nB c\n");
        let u = uniquify_aln(&Alignment {
            n_pos: 1,
            n_seq: 5,
            names: vec![vec![]; 5],
            seqs: vec![b"A".to_vec(), b"C".to_vec(), b"A".to_vec(), b"C".to_vec(), b"A".to_vec()],
        });
        assert_eq!(u.n_unique, 2);
        assert_eq!(u.unique_first, vec![0, 1, -1, -1, -1]);
        assert_eq!(u.aln_next, vec![2, 3, 4, -1, -1]);
        assert_eq!(u.aln_to_uniq, vec![0, 1, 0, 1, 0]);
        assert_eq!(u.unique_seq, vec![0, 1]);
    }
}
