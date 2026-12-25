use memchr::{memchr, memchr2, memchr3};
use rayon::prelude::*;

/// Splits raw Newick bytes into individual tree slices (each ending with ';')
/// using SIMD memchr3 scanning while respecting single-quoted labels and `[...]` comments.
pub fn split_trees(input: &[u8]) -> Result<Vec<&[u8]>, String> {
    let mut trees = Vec::new();
    let mut pos = 0usize;
    let n = input.len();

    while pos < n {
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
                                match memchr2(b'[', b']', &input[pos..]) {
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

/// Runs a per-tree function across all trees in `input` in deterministic input order.
/// Single-tree inputs execute directly without thread-pool overhead.
/// Multi-tree inputs are processed in contiguous chunks so each Rayon worker reuses
/// one scratch struct and appends into a single output buffer per chunk.
pub fn process_trees_chunked<S, M, F>(
    input: &[u8],
    make_scratch: M,
    f: F,
) -> Result<Vec<Vec<u8>>, String>
where
    M: Fn() -> S + Sync,
    F: Fn(&[u8], &mut S, &mut Vec<u8>) -> Result<(), String> + Sync,
{
    let slices = split_trees(input)?;
    if slices.is_empty() {
        return Ok(Vec::new());
    }
    if slices.len() == 1 {
        let mut scratch = make_scratch();
        let mut out = Vec::with_capacity(slices[0].len().min(64 * 1024 * 1024));
        f(slices[0], &mut scratch, &mut out)?;
        return Ok(vec![out]);
    }
    let chunk_size = (slices.len() / 64).clamp(1, 32);
    slices
        .par_chunks(chunk_size)
        .map(|chunk| {
            let mut scratch = make_scratch();
            let est: usize = chunk.iter().map(|s| s.len()).sum();
            let mut out = Vec::with_capacity(est);
            for &s in chunk {
                f(s, &mut scratch, &mut out)?;
            }
            Ok(out)
        })
        .collect()
}
