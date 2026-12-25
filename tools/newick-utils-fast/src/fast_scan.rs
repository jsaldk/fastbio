use memchr::memchr;
use crate::fmt::push_usize;

const DELIM_LUT: [bool; 256] = {
    let mut t = [false; 256];
    t[b'(' as usize] = true;
    t[b')' as usize] = true;
    t[b',' as usize] = true;
    t[b':' as usize] = true;
    t[b';' as usize] = true;
    t[b'[' as usize] = true;
    t[b']' as usize] = true;
    t[b' ' as usize] = true;
    t[b'\t' as usize] = true;
    t[b'\n' as usize] = true;
    t[b'\r' as usize] = true;
    t[0x0b] = true;
    t[0x0c] = true;
    t
};

#[inline(always)]
fn is_delim(b: u8) -> bool {
    DELIM_LUT[b as usize]
}

#[inline(always)]
fn skip_ws_comments(input: &[u8], pos: usize) -> Result<usize, String> {
    if pos < input.len() {
        let b = input[pos];
        if b > b' ' && b != b'[' {
            return Ok(pos);
        }
    }
    skip_ws_comments_slow(input, pos)
}

#[cold]
fn skip_ws_comments_slow(input: &[u8], mut pos: usize) -> Result<usize, String> {
    let n = input.len();
    loop {
        while pos < n && input[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos < n && input[pos] == b'[' {
            pos += 1;
            let mut depth = 1usize;
            while depth > 0 {
                if pos >= n {
                    return Err("malformed Newick: unterminated comment".to_string());
                }
                match memchr(b']', &input[pos..]) {
                    None => return Err("malformed Newick: unterminated comment".to_string()),
                    Some(rel) => {
                        if let Some(orel) = memchr(b'[', &input[pos..pos + rel]) {
                            pos += orel + 1;
                            depth += 1;
                        } else {
                            pos += rel + 1;
                            depth -= 1;
                        }
                    }
                }
            }
        } else {
            return Ok(pos);
        }
    }
}

#[inline]
fn scan_label(input: &[u8], pos: usize) -> Result<(&[u8], usize), String> {
    let n = input.len();
    if pos >= n {
        return Ok((&[], pos));
    }
    if input[pos] == b'\'' {
        let start = pos;
        let mut p = pos + 1;
        loop {
            match memchr(b'\'', &input[p..]) {
                None => return Err("malformed Newick: unterminated quoted label".to_string()),
                Some(rel) => {
                    p += rel + 1;
                    if p < n && input[p] == b'\'' {
                        p += 1;
                    } else {
                        return Ok((&input[start..p], p));
                    }
                }
            }
        }
    }
    let start = pos;
    let mut p = pos;
    while p < n && !is_delim(input[p]) {
        p += 1;
    }
    Ok((&input[start..p], p))
}

#[inline]
fn scan_length(input: &[u8], mut pos: usize) -> Result<(&[u8], usize), String> {
    pos = skip_ws_comments(input, pos)?;
    let n = input.len();
    if pos >= n || input[pos] != b':' {
        return Ok((&[], pos));
    }
    pos += 1;
    pos = skip_ws_comments(input, pos)?;
    let start = pos;
    while pos < n && !is_delim(input[pos]) {
        pos += 1;
    }
    if pos == start {
        return Err("malformed Newick: empty branch length after ':'".to_string());
    }
    Ok((&input[start..pos], pos))
}

/// Zero-tree-allocation single-pass streaming `nw_stats` reusing `stack` and appending into `out`.
pub fn stats_tree_into(
    input: &[u8],
    line_format: bool,
    stack: &mut Vec<u32>,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let mut pos = skip_ws_comments(input, 0)?;
    if pos >= input.len() || input[pos] == b';' {
        return Err("malformed Newick: empty tree".to_string());
    }

    let mut nodes: usize = 0;
    let mut leaves: usize = 0;
    let mut dichotomies: usize = 0;
    let mut leaf_labels: usize = 0;
    let mut inner_labels: usize = 0;
    let mut non_root_with_len: usize = 0;
    let root_has_len;

    stack.clear();
    let mut node_done = false;
    let mut cur_has_children = false;
    let mut cur_has_label = false;
    let mut cur_has_len = false;

    loop {
        pos = skip_ws_comments(input, pos)?;
        if pos >= input.len() {
            return Err("malformed Newick: unexpected end of input".to_string());
        }

        match input[pos] {
            b'(' => {
                if node_done {
                    return Err("malformed Newick: unexpected '('".to_string());
                }
                stack.push(1);
                pos += 1;
                cur_has_children = false;
                cur_has_label = false;
                cur_has_len = false;
            }
            b',' => {
                let top = match stack.last_mut() {
                    Some(t) => t,
                    None => {
                        return Err(
                            "malformed Newick: unexpected ',' outside parentheses".to_string()
                        );
                    }
                };
                nodes += 1;
                if cur_has_len {
                    non_root_with_len += 1;
                }
                if cur_has_children {
                    if cur_has_label {
                        inner_labels += 1;
                    }
                } else {
                    leaves += 1;
                    if cur_has_label {
                        leaf_labels += 1;
                    }
                }
                *top += 1;
                pos += 1;
                node_done = false;
                cur_has_children = false;
                cur_has_label = false;
                cur_has_len = false;
            }
            b')' => {
                let child_cnt = match stack.pop() {
                    Some(c) => c,
                    None => return Err("malformed Newick: unmatched ')'".to_string()),
                };
                nodes += 1;
                if cur_has_len {
                    non_root_with_len += 1;
                }
                if cur_has_children {
                    if cur_has_label {
                        inner_labels += 1;
                    }
                } else {
                    leaves += 1;
                    if cur_has_label {
                        leaf_labels += 1;
                    }
                }

                if child_cnt == 2 {
                    dichotomies += 1;
                }
                pos += 1;
                pos = skip_ws_comments(input, pos)?;
                let (lbl, p1) = scan_label(input, pos)?;
                let (len, p2) = scan_length(input, p1)?;
                pos = p2;
                cur_has_children = true;
                cur_has_label = !lbl.is_empty();
                cur_has_len = !len.is_empty();
                node_done = true;
            }
            b';' => {
                if !stack.is_empty() {
                    return Err("malformed Newick: missing ')' before ';'".to_string());
                }
                nodes += 1;
                root_has_len = cur_has_len;
                if !cur_has_children {
                    leaves += 1;
                    if cur_has_label {
                        leaf_labels += 1;
                    }
                }
                pos += 1;
                pos = skip_ws_comments(input, pos)?;
                if pos != input.len() {
                    return Err("malformed Newick: trailing data after ';'".to_string());
                }
                break;
            }
            b':' => {
                if node_done {
                    return Err("malformed Newick: unexpected ':'".to_string());
                }
                let (len, p2) = scan_length(input, pos)?;
                cur_has_len = !len.is_empty();
                pos = p2;
                node_done = true;
            }
            _ => {
                if node_done {
                    return Err("malformed Newick: unexpected token".to_string());
                }
                let (lbl, p1) = scan_label(input, pos)?;
                if lbl.is_empty() {
                    return Err("malformed Newick: unexpected token".to_string());
                }
                let (len, p2) = scan_length(input, p1)?;
                cur_has_label = !lbl.is_empty();
                cur_has_len = !len.is_empty();
                pos = p2;
                node_done = true;
            }
        }
    }

    let type_str: &[u8] = if nodes == 1 {
        if root_has_len {
            b"Phylogram"
        } else {
            b"Cladogram"
        }
    } else if non_root_with_len == nodes - 1 {
        b"Phylogram"
    } else if non_root_with_len == 0 && !root_has_len {
        b"Cladogram"
    } else {
        b"Neither"
    };

    if line_format {
        out.extend_from_slice(type_str);
        out.push(b'\t');
        push_usize(out, nodes);
        out.push(b'\t');
        push_usize(out, leaves);
        out.push(b'\t');
        push_usize(out, dichotomies);
        out.push(b'\t');
        push_usize(out, leaf_labels);
        out.push(b'\t');
        push_usize(out, inner_labels);
        out.push(b'\n');
    } else {
        out.extend_from_slice(b"Type:\t");
        out.extend_from_slice(type_str);
        out.extend_from_slice(b"\n#nodes:\t");
        push_usize(out, nodes);
        out.extend_from_slice(b"\n#leaves:\t");
        push_usize(out, leaves);
        out.extend_from_slice(b"\n#dichotomies:\t");
        push_usize(out, dichotomies);
        out.extend_from_slice(b"\n#leaf labels:\t");
        push_usize(out, leaf_labels);
        out.extend_from_slice(b"\n#inner labels:\t");
        push_usize(out, inner_labels);
        out.push(b'\n');
    }
    Ok(())
}

#[cfg(test)]
pub fn stats_tree(input: &[u8], line_format: bool) -> Result<Vec<u8>, String> {
    let mut stack = Vec::with_capacity(64);
    let mut out = Vec::with_capacity(128);
    stats_tree_into(input, line_format, &mut stack, &mut out)?;
    Ok(out)
}

#[derive(Clone, Copy)]
pub struct LabelsOpts {
    pub no_inner: bool,
    pub no_leaves: bool,
    pub root_only: bool,
    pub tab_sep: bool,
}

/// Zero-tree-allocation single-pass streaming `nw_labels` appending into `out`.
pub fn labels_tree_into(input: &[u8], opts: LabelsOpts, out: &mut Vec<u8>) -> Result<(), String> {
    let mut pos = skip_ws_comments(input, 0)?;
    if pos >= input.len() || input[pos] == b';' {
        return Err("malformed Newick: empty tree".to_string());
    }

    let mut depth: usize = 0;
    let mut node_done = false;
    let mut cur_is_inner = false;
    let mut cur_label: &[u8] = &[];
    let mut emitted_any = false;

    let emit = |lbl: &[u8], is_inner: bool, out: &mut Vec<u8>, emitted: &mut bool| {
        if lbl.is_empty() {
            return;
        }
        if is_inner && opts.no_inner {
            return;
        }
        if !is_inner && opts.no_leaves {
            return;
        }
        if opts.tab_sep {
            if *emitted {
                out.push(b'\t');
            }
            out.extend_from_slice(lbl);
        } else {
            out.extend_from_slice(lbl);
            out.push(b'\n');
        }
        *emitted = true;
    };

    loop {
        pos = skip_ws_comments(input, pos)?;
        if pos >= input.len() {
            return Err("malformed Newick: unexpected end of input".to_string());
        }

        match input[pos] {
            b'(' => {
                if node_done {
                    return Err("malformed Newick: unexpected '('".to_string());
                }
                depth += 1;
                pos += 1;
                cur_is_inner = false;
                cur_label = &[];
            }
            b',' => {
                if depth == 0 {
                    return Err("malformed Newick: unexpected ',' outside parentheses".to_string());
                }
                if !opts.root_only {
                    emit(cur_label, cur_is_inner, out, &mut emitted_any);
                }
                pos += 1;
                node_done = false;
                cur_is_inner = false;
                cur_label = &[];
            }
            b')' => {
                if depth == 0 {
                    return Err("malformed Newick: unmatched ')'".to_string());
                }
                if !opts.root_only {
                    emit(cur_label, cur_is_inner, out, &mut emitted_any);
                }
                depth -= 1;
                pos += 1;
                pos = skip_ws_comments(input, pos)?;
                let (lbl, p1) = scan_label(input, pos)?;
                let (_, p2) = scan_length(input, p1)?;
                pos = p2;
                cur_is_inner = true;
                cur_label = lbl;
                node_done = true;
            }
            b';' => {
                if depth != 0 {
                    return Err("malformed Newick: missing ')' before ';'".to_string());
                }
                if opts.root_only {
                    out.extend_from_slice(cur_label);
                    out.push(b'\n');
                } else {
                    emit(cur_label, cur_is_inner, out, &mut emitted_any);
                    if opts.tab_sep && emitted_any {
                        out.push(b'\n');
                    }
                }
                pos += 1;
                pos = skip_ws_comments(input, pos)?;
                if pos != input.len() {
                    return Err("malformed Newick: trailing data after ';'".to_string());
                }
                return Ok(());
            }
            b':' => {
                if node_done {
                    return Err("malformed Newick: unexpected ':'".to_string());
                }
                let (_, p2) = scan_length(input, pos)?;
                pos = p2;
                node_done = true;
            }
            _ => {
                if node_done {
                    return Err("malformed Newick: unexpected token".to_string());
                }
                let (lbl, p1) = scan_label(input, pos)?;
                if lbl.is_empty() {
                    return Err("malformed Newick: unexpected token".to_string());
                }
                let (_, p2) = scan_length(input, p1)?;
                cur_label = lbl;
                pos = p2;
                node_done = true;
            }
        }
    }
}

#[cfg(test)]
pub fn labels_tree(input: &[u8], opts: LabelsOpts) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len() / 2);
    labels_tree_into(input, opts, &mut out)?;
    Ok(out)
}

#[derive(Clone, Copy)]
pub struct TopologyOpts {
    pub keep_lengths: bool,
    pub drop_inner_labels: bool,
    pub drop_leaf_labels: bool,
}

/// Zero-tree-allocation single-pass streaming `nw_topology` appending into `out`.
pub fn topology_tree_into(
    input: &[u8],
    opts: TopologyOpts,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let mut pos = skip_ws_comments(input, 0)?;
    if pos >= input.len() || input[pos] == b';' {
        return Err("malformed Newick: empty tree".to_string());
    }

    let mut depth: usize = 0;
    let mut node_done = false;

    loop {
        pos = skip_ws_comments(input, pos)?;
        if pos >= input.len() {
            return Err("malformed Newick: unexpected end of input".to_string());
        }

        match input[pos] {
            b'(' => {
                if node_done {
                    return Err("malformed Newick: unexpected '('".to_string());
                }
                depth += 1;
                out.push(b'(');
                pos += 1;
            }
            b',' => {
                if depth == 0 {
                    return Err("malformed Newick: unexpected ',' outside parentheses".to_string());
                }
                out.push(b',');
                pos += 1;
                node_done = false;
            }
            b')' => {
                if depth == 0 {
                    return Err("malformed Newick: unmatched ')'".to_string());
                }
                depth -= 1;
                out.push(b')');
                pos += 1;
                pos = skip_ws_comments(input, pos)?;
                let (lbl, p1) = scan_label(input, pos)?;
                let (len, p2) = scan_length(input, p1)?;
                if !opts.drop_inner_labels && !lbl.is_empty() {
                    out.extend_from_slice(lbl);
                }
                if opts.keep_lengths && !len.is_empty() {
                    out.push(b':');
                    out.extend_from_slice(len);
                }
                pos = p2;
                node_done = true;
            }
            b';' => {
                if depth != 0 {
                    return Err("malformed Newick: missing ')' before ';'".to_string());
                }
                out.push(b';');
                out.push(b'\n');
                pos += 1;
                pos = skip_ws_comments(input, pos)?;
                if pos != input.len() {
                    return Err("malformed Newick: trailing data after ';'".to_string());
                }
                return Ok(());
            }
            b':' => {
                if node_done {
                    return Err("malformed Newick: unexpected ':'".to_string());
                }
                let (len, p2) = scan_length(input, pos)?;
                if opts.keep_lengths && !len.is_empty() {
                    out.push(b':');
                    out.extend_from_slice(len);
                }
                pos = p2;
                node_done = true;
            }
            _ => {
                if node_done {
                    return Err("malformed Newick: unexpected token".to_string());
                }
                let (lbl, p1) = scan_label(input, pos)?;
                if lbl.is_empty() {
                    return Err("malformed Newick: unexpected token".to_string());
                }
                let (len, p2) = scan_length(input, p1)?;
                if !opts.drop_leaf_labels && !lbl.is_empty() {
                    out.extend_from_slice(lbl);
                }
                if opts.keep_lengths && !len.is_empty() {
                    out.push(b':');
                    out.extend_from_slice(len);
                }
                pos = p2;
                node_done = true;
            }
        }
    }
}

#[cfg(test)]
pub fn topology_tree(input: &[u8], opts: TopologyOpts) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len());
    topology_tree_into(input, opts, &mut out)?;
    Ok(out)
}

/// Purely lexical `nw_indent` appending into `out` (supports default indent, `-t <text>`, and `-c` compact).
pub fn indent_bytes_into(
    input: &[u8],
    compact: bool,
    indent_text: &[u8],
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let n = input.len();
    let mut pos = 0usize;

    if compact {
        while pos < n {
            let b = input[pos];
            if b.is_ascii_whitespace() {
                pos += 1;
            } else if b == b'\'' {
                let start = pos;
                pos += 1;
                loop {
                    match memchr(b'\'', &input[pos..]) {
                        None => {
                            return Err("malformed Newick: unterminated quoted label".to_string())
                        }
                        Some(rel) => {
                            pos += rel + 1;
                            if pos < n && input[pos] == b'\'' {
                                pos += 1;
                            } else {
                                break;
                            }
                        }
                    }
                }
                out.extend_from_slice(&input[start..pos]);
            } else if b == b'[' {
                let start = pos;
                pos += 1;
                let mut depth = 1usize;
                while depth > 0 {
                    if pos >= n {
                        return Err("malformed Newick: unterminated comment".to_string());
                    }
                    match memchr(b']', &input[pos..]) {
                        None => return Err("malformed Newick: unterminated comment".to_string()),
                        Some(rel) => {
                            if let Some(orel) = memchr(b'[', &input[pos..pos + rel]) {
                                pos += orel + 1;
                                depth += 1;
                            } else {
                                pos += rel + 1;
                                depth -= 1;
                            }
                        }
                    }
                }
                out.extend_from_slice(&input[start..pos]);
            } else if b == b';' {
                out.push(b';');
                out.push(b'\n');
                pos += 1;
            } else {
                // Copy maximal contiguous run of ordinary bytes in one slice copy.
                let start = pos;
                pos += 1;
                while pos < n {
                    let nb = input[pos];
                    if nb <= b' ' || nb == b'\'' || nb == b'[' || nb == b';' {
                        break;
                    }
                    pos += 1;
                }
                out.extend_from_slice(&input[start..pos]);
            }
        }
        return Ok(());
    }

    let mut depth: usize = 0;
    let mut at_line_start = true;
    let mut after_close_paren = false;

    let push_indent = |out: &mut Vec<u8>, d: usize| {
        for _ in 0..d {
            out.extend_from_slice(indent_text);
        }
    };

    while pos < n {
        let b = input[pos];
        if b.is_ascii_whitespace() {
            pos += 1;
            continue;
        }
        match b {
            b'(' => {
                if !at_line_start {
                    out.push(b'\n');
                }
                push_indent(out, depth);
                out.push(b'(');
                out.push(b'\n');
                depth += 1;
                at_line_start = true;
                after_close_paren = false;
                pos += 1;
            }
            b')' => {
                if !at_line_start {
                    out.push(b'\n');
                }
                depth = depth.saturating_sub(1);
                push_indent(out, depth);
                out.push(b')');
                at_line_start = false;
                after_close_paren = true;
                pos += 1;
            }
            b',' => {
                out.push(b',');
                out.push(b'\n');
                at_line_start = true;
                after_close_paren = false;
                pos += 1;
            }
            b';' => {
                out.push(b';');
                out.push(b'\n');
                depth = 0;
                at_line_start = true;
                after_close_paren = false;
                pos += 1;
            }
            b'[' => {
                let start = pos;
                pos += 1;
                let mut cdepth = 1usize;
                while cdepth > 0 {
                    if pos >= n {
                        return Err("malformed Newick: unterminated comment".to_string());
                    }
                    match memchr(b']', &input[pos..]) {
                        None => return Err("malformed Newick: unterminated comment".to_string()),
                        Some(rel) => {
                            if let Some(orel) = memchr(b'[', &input[pos..pos + rel]) {
                                pos += orel + 1;
                                cdepth += 1;
                            } else {
                                pos += rel + 1;
                                cdepth -= 1;
                            }
                        }
                    }
                }
                if !at_line_start {
                    out.push(b'\n');
                }
                push_indent(out, depth);
                out.extend_from_slice(&input[start..pos]);
                out.push(b'\n');
                at_line_start = true;
                after_close_paren = false;
            }
            b':' => {
                if at_line_start {
                    push_indent(out, depth);
                    at_line_start = false;
                }
                out.push(b':');
                pos += 1;
                while pos < n && input[pos].is_ascii_whitespace() {
                    pos += 1;
                }
                let start = pos;
                while pos < n && !is_delim(input[pos]) {
                    pos += 1;
                }
                out.extend_from_slice(&input[start..pos]);
                after_close_paren = false;
            }
            b'\'' => {
                let start = pos;
                pos += 1;
                loop {
                    match memchr(b'\'', &input[pos..]) {
                        None => {
                            return Err("malformed Newick: unterminated quoted label".to_string())
                        }
                        Some(rel) => {
                            pos += rel + 1;
                            if pos < n && input[pos] == b'\'' {
                                pos += 1;
                            } else {
                                break;
                            }
                        }
                    }
                }
                if at_line_start {
                    push_indent(out, depth);
                    at_line_start = false;
                } else if !after_close_paren {
                    out.push(b'\n');
                    push_indent(out, depth);
                }
                out.extend_from_slice(&input[start..pos]);
                after_close_paren = false;
            }
            _ => {
                let start = pos;
                while pos < n && !is_delim(input[pos]) {
                    pos += 1;
                }
                if at_line_start {
                    push_indent(out, depth);
                    at_line_start = false;
                } else if !after_close_paren {
                    out.push(b'\n');
                    push_indent(out, depth);
                }
                out.extend_from_slice(&input[start..pos]);
                after_close_paren = false;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
pub fn indent_bytes(input: &[u8], compact: bool, indent_text: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len() * 2);
    indent_bytes_into(input, compact, indent_text, &mut out)?;
    Ok(out)
}
