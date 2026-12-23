use memchr::{memchr, memchr3};
use rayon::prelude::*;

/// Splits raw Newick bytes into individual tree slices (each ending with ';')
/// using SIMD memchr3 scanning while respecting single-quoted labels and `[...]` comments.
pub fn split_trees(input: &[u8]) -> Result<Vec<&[u8]>, String> {
    let mut trees = Vec::new();
    let mut pos = 0usize;
    let n = input.len();

    while pos < n {
        // Skip leading whitespace
        while pos < n && input[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= n {
            break;
        }
        let start = pos;
        let mut found_semi = false;

        while pos < n {
            match memchr3(b';', b'\'', b'[', &input[pos..]) {
                None => {
                    return Err("malformed Newick: missing terminating ';'".to_string());
                }
                Some(rel) => {
                    pos += rel;
                    match input[pos] {
                        b';' => {
                            pos += 1;
                            trees.push(&input[start..pos]);
                            found_semi = true;
                            break;
                        }
                        b'\'' => {
                            pos += 1;
                            loop {
                                match memchr(b'\'', &input[pos..]) {
                                    None => {
                                        return Err(
                                            "malformed Newick: unterminated quoted label"
                                                .to_string(),
                                        );
                                    }
                                    Some(qrel) => {
                                        pos += qrel + 1;
                                        if pos < n && input[pos] == b'\'' {
                                            // Escaped single quote ''
                                            pos += 1;
                                        } else {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        b'[' => {
                            pos += 1;
                            let mut depth = 1usize;
                            while depth > 0 {
                                match memchr3(b']', b'[', b']', &input[pos..]) {
                                    None => {
                                        return Err(
                                            "malformed Newick: unterminated comment".to_string()
                                        );
                                    }
                                    Some(crel) => {
                                        pos += crel;
                                        if input[pos] == b'[' {
                                            depth += 1;
                                        } else {
                                            depth -= 1;
                                        }
                                        pos += 1;
                                    }
                                }
                            }
                        }
                        _ => unreachable!(),
                    }
                }
            }
        }
        if !found_semi {
            return Err("malformed Newick: missing terminating ';'".to_string());
        }
    }

    Ok(trees)
}

/// Runs a per-tree function across all trees in `input`.
/// Single-tree inputs execute directly without thread-pool overhead.
/// Multi-tree inputs execute in parallel via Rayon and merge results in strict input order.
pub fn process_trees_parallel<F>(input: &[u8], f: F) -> Result<Vec<Vec<u8>>, String>
where
    F: Fn(&[u8]) -> Result<Vec<u8>, String> + Sync,
{
    let slices = split_trees(input)?;
    if slices.is_empty() {
        return Ok(Vec::new());
    }
    if slices.len() == 1 {
        return Ok(vec![f(slices[0])?]);
    }
    slices.par_iter().map(|&s| f(s)).collect()
}
