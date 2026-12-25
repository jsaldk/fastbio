//! Exact PLMC FASTA/A2M + native A3M + .gz alignment parsing, focus filtering,
//! offset mapping, and marginal statistics.

use anyhow::{bail, Context, Result};
use flate2::read::MultiGzDecoder;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

pub const CODES_AA: &str = "-ACDEFGHIKLMNPQRSTVWY";

#[derive(Debug, Clone)]
pub struct Alignment {
    /// Number of valid (retained) sequences
    pub n_seqs: usize,
    /// Number of modeled sites (after focus filtering if any)
    pub n_sites: usize,
    /// Number of states in alphabet BEFORE gap-reduce (i.e. full alphabet length)
    pub full_n_codes: usize,
    /// Number of modeled states (full_n_codes - 1 if gap_reduce, else full_n_codes)
    pub n_codes: usize,
    /// Full alphabet bytes (e.g. b"-ACDEFGHIKLMNPQRSTVWY")
    pub alphabet: Vec<u8>,
    /// Whether the default protein alphabet was used
    pub is_default_aa: bool,
    /// Row-major sequences [n_seqs, n_sites] in [0, full_n_codes - 1]
    pub seq_row_major: Vec<u8>,
    /// Number of skipped (out-of-alphabet) sequences
    pub n_skipped_seqs: usize,
    /// Sorted indices (in original alignment) of skipped sequences
    pub skipped_seqs: Vec<usize>,
    /// Focus sequence index in retained sequences (-1 if no focus)
    pub target: isize,
    /// 1-based residue offsets (length n_sites)
    pub offsets: Vec<i32>,
    /// Sequence weights (length n_seqs)
    pub weights: Vec<f64>,
    /// Effective sample size (sum of weights)
    pub n_eff: f64,
    /// Single-site marginals fi[i * n_codes + a]
    pub fi: Vec<f64>,
    /// Optional pairwise marginals fij[pair_idx(i<j) * n_codes * n_codes + ai * n_codes + aj] (float32)
    pub fij: Option<Vec<f32>>,
}

#[derive(Debug, Clone, Copy)]
pub struct ReadOptions<'a> {
    pub alphabet: &'a str,
    pub is_default_aa: bool,
    pub target: Option<&'a str>,
    pub gap_reduce: bool,
    pub force_a3m: bool,
    pub quiet: bool,
}

fn open_reader(path: &Path) -> Result<Box<dyn BufRead>> {
    let file = File::open(path).with_context(|| format!("Error opening alignment file {}", path.display()))?;
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if name.ends_with(".gz") {
        Ok(Box::new(BufReader::with_capacity(256 * 1024, MultiGzDecoder::new(file))))
    } else {
        Ok(Box::new(BufReader::with_capacity(256 * 1024, file)))
    }
}

/// Exact PLMC `MSAReadCode`:
/// - If `is_default_aa` and `c == b'.'`, map to `b'-'`.
/// - Uppercase match at index `i` in `[0, n_codes - 1]` -> returns `i as i32`.
/// - Lowercase version of alphabet letter at index `i` -> returns `(i as i32) - (n_codes as i32)`.
/// - Out-of-alphabet character -> returns `n_codes as i32`.
#[inline]
fn msa_read_code(mut c: u8, alphabet: &[u8], is_default_aa: bool) -> i32 {
    let n_codes = alphabet.len();
    if is_default_aa && c == b'.' {
        c = b'-';
    }
    let cu = c.to_ascii_uppercase();
    let mut i = 0usize;
    while i < n_codes - 1 && cu != alphabet[i] {
        i += 1;
    }
    let mut code = i as i32;
    if c != alphabet[i] && cu == alphabet[i] {
        code -= n_codes as i32;
    }
    if code > 0 && cu != alphabet[i] {
        code = n_codes as i32;
    }
    code
}

/// Exact integer cutoff matching PLMC's `(double)id >= (1.0 - theta) * (double)nSites`.
pub fn exact_reweight_cutoff(theta: f64, n_sites: usize) -> i32 {
    let thresh = (1.0 - theta) * (n_sites as f64);
    let mut c = thresh.ceil() as i32;
    while c > 0 && ((c - 1) as f64) >= thresh {
        c -= 1;
    }
    while (c as f64) < thresh {
        c += 1;
    }
    c
}

/// Pair index for `0 <= i < j < n_sites` in row-major upper triangle order:
/// matches `for i in 0..L-1 { for j in i+1..L }` used in PLMC `.params` and `.ec`.
#[inline]
pub fn pair_idx(i: usize, j: usize, n_sites: usize) -> usize {
    debug_assert!(i < j && j < n_sites);
    (i * (2 * n_sites - i - 1)) / 2 + (j - i - 1)
}

/// Build transposed sequence matrix `seq_t[site * n_seqs + seq]` ready for inference kernels.
/// In gap-reduce mode (`gap_reduce == true`), code 0 (gap) becomes `255u8` and valid codes `1..=q`
/// are shifted down to `0..q-1`.
pub fn build_seq_transposed(ali: &Alignment, gap_reduce: bool) -> Vec<u8> {
    let n_sites = ali.n_sites;
    let n_seqs = ali.n_seqs;
    let mut seq_t = vec![0u8; n_sites * n_seqs];
    if gap_reduce {
        for s in 0..n_seqs {
            let row = &ali.seq_row_major[s * n_sites..(s + 1) * n_sites];
            for i in 0..n_sites {
                let c = row[i];
                seq_t[i * n_seqs + s] = if c == 0 { 255u8 } else { c - 1 };
            }
        }
    } else {
        for s in 0..n_seqs {
            let row = &ali.seq_row_major[s * n_sites..(s + 1) * n_sites];
            for i in 0..n_sites {
                seq_t[i * n_seqs + s] = row[i];
            }
        }
    }
    seq_t
}

/// Read FASTA / A2M / A3M (plain or `.gz`) matching PLMC `MSARead` semantics.
pub fn read_msa(path: &Path, opts: &ReadOptions<'_>) -> Result<Alignment> {
    let alphabet = opts.alphabet.as_bytes().to_vec();
    let full_n_codes = alphabet.len();
    if full_n_codes < 2 {
        bail!("Alphabet must contain at least 2 characters");
    }

    let mut reader = open_reader(path)?;
    let mut names: Vec<String> = Vec::new();
    let mut raw_seqs: Vec<Vec<u8>> = Vec::new();

    let mut line = String::new();
    let mut cur_seq: Vec<u8> = Vec::new();
    let mut seen_first = false;

    loop {
        line.clear();
        let n_read = reader.read_line(&mut line)?;
        if n_read == 0 {
            break;
        }
        // Trim trailing '\n' and '\r' (exact match to PLMC fgetstr)
        while line.ends_with('\n') || line.ends_with('\r') {
            line.pop();
        }
        if line.is_empty() && !seen_first {
            continue;
        }
        if let Some(rest) = line.strip_prefix('>') {
            if seen_first {
                raw_seqs.push(std::mem::take(&mut cur_seq));
            }
            seen_first = true;
            names.push(rest.to_string());
        } else {
            if !seen_first {
                bail!("Error reading alignment: First line should start with >");
            }
            cur_seq.extend_from_slice(line.as_bytes());
        }
    }
    if seen_first {
        raw_seqs.push(cur_seq);
    }

    if raw_seqs.is_empty() {
        bail!("Alignment file contains no sequences");
    }

    // Detect whether A3M lowercase-insertion stripping is needed:
    // - Always if `--a3m` was explicitly passed.
    // - Automatically if filename ends in `.a3m` or `.a3m.gz` AND sequence lengths differ (true A3M).
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let is_a3m_ext = fname.ends_with(".a3m") || fname.ends_with(".a3m.gz");
    let first_len = raw_seqs[0].len();
    let lengths_uniform = raw_seqs.iter().all(|s| s.len() == first_len);
    let strip_a3m = opts.force_a3m || (is_a3m_ext && !lengths_uniform);

    if strip_a3m {
        if !opts.quiet && !opts.force_a3m {
            eprintln!("Detected unaligned A3M insertions; stripping lowercase/dot insert characters");
        }
        for seq in &mut raw_seqs {
            seq.retain(|&b| !b.is_ascii_lowercase() && b != b'.');
        }
    }

    let orig_n_seqs = raw_seqs.len();
    let orig_n_sites = raw_seqs[0].len();
    if orig_n_sites == 0 {
        bail!("Alignment has 0 sites");
    }
    for (idx, seq) in raw_seqs.iter().enumerate().skip(1) {
        if seq.len() != orig_n_sites {
            bail!(
                "Incompatible sequence length ({} should be {}) for {}",
                seq.len(),
                orig_n_sites,
                names[idx]
            );
        }
    }

    // Build lookup table for MSAReadCode (256 entries)
    let mut lut = [0i32; 256];
    for b in 0..=255u8 {
        lut[b as usize] = msa_read_code(b, &alphabet, opts.is_default_aa);
    }

    // Encode full alignment block into signed codes [-full_n_codes, full_n_codes]
    let mut codes = vec![0i32; orig_n_seqs * orig_n_sites];
    for (s, seq) in raw_seqs.iter().enumerate() {
        let dst = &mut codes[s * orig_n_sites..(s + 1) * orig_n_sites];
        for i in 0..orig_n_sites {
            dst[i] = lut[seq[i] as usize];
        }
    }

    // Focus mode: locate focus sequence by prefix match (exact PLMC semantics: keeps FIRST match)
    let mut target_orig: isize = -1;
    if let Some(target_prefix) = opts.target {
        for (s, name) in names.iter().enumerate() {
            if name.starts_with(target_prefix) {
                if target_orig >= 0 {
                    if !opts.quiet {
                        eprintln!(
                            "Multiple sequences start with {}, picking sequence {}",
                            target_prefix,
                            s + 1
                        );
                    }
                } else {
                    target_orig = s as isize;
                }
            }
        }
        if !opts.quiet {
            if target_orig >= 0 {
                eprintln!("Found focus {} as sequence {}", target_prefix, target_orig + 1);
            } else {
                eprintln!(
                    "Could not find {}, proceeding without focus sequence",
                    target_prefix
                );
            }
        }
    }

    // Discard any sequences containing out-of-alphabet characters (code == full_n_codes)
    let n_codes_i32 = full_n_codes as i32;
    let mut seq_valid = vec![true; orig_n_seqs];
    let mut n_valid_seqs = 0usize;
    let mut skipped_seqs = Vec::new();
    for s in 0..orig_n_seqs {
        let row = &codes[s * orig_n_sites..(s + 1) * orig_n_sites];
        let ok = row.iter().all(|&c| c >= -n_codes_i32 && c < n_codes_i32);
        seq_valid[s] = ok;
        if ok {
            n_valid_seqs += 1;
        } else {
            skipped_seqs.push(s);
        }
    }
    if !opts.quiet {
        eprintln!("{} valid sequences out of {} ", n_valid_seqs, orig_n_seqs);
    }
    if n_valid_seqs == 0 {
        bail!("No valid sequences remaining after alphabet filtering");
    }

    // Focus mode column filtering (exact PLMC plm.c lines 374-393)
    let mut site_valid = vec![true; orig_n_sites];
    let mut n_valid_sites = orig_n_sites;
    if target_orig >= 0 {
        let t = target_orig as usize;
        let trow = &codes[t * orig_n_sites..(t + 1) * orig_n_sites];
        for i in 0..orig_n_sites {
            if opts.is_default_aa && trow[i] < 0 {
                site_valid[i] = false;
            }
            if (opts.is_default_aa || opts.gap_reduce) && trow[i] == 0 {
                site_valid[i] = false;
            }
        }
        n_valid_sites = site_valid.iter().filter(|&&v| v).count();
        if !opts.quiet {
            eprintln!("{} sites out of {}", n_valid_sites, orig_n_sites);
        }
    } else if !opts.quiet {
        eprintln!("{} sites", orig_n_sites);
    }
    if n_valid_sites == 0 {
        bail!("No valid sites remaining after focus column filtering");
    }

    // Focus mode region start parsing (`NAME/START_IX-END_IX`) and offset map
    let mut offsets = vec![0i32; n_valid_sites];
    let mut target_reduced: isize = -1;
    if target_orig >= 0 {
        let target_prefix = opts.target.unwrap();
        let focus_name = names[target_orig as usize].as_bytes();
        let mut left_offset: i32 = 0;
        if focus_name.len() > target_prefix.len() + 1 && focus_name[target_prefix.len()] == b'/' {
            let reg_left = target_prefix.len() + 1;
            if focus_name[reg_left].is_ascii_digit() {
                let mut end = reg_left;
                while end + 1 < focus_name.len() && focus_name[end + 1].is_ascii_digit() {
                    end += 1;
                }
                let mut val: i32 = 0;
                for &ch in &focus_name[reg_left..=end] {
                    val = val * 10 + (ch - b'0') as i32;
                }
                left_offset = val - 1;
                if !opts.quiet {
                    eprintln!("Region starts at {}", left_offset + 1);
                }
            } else if !opts.quiet {
                eprintln!("Error parsing region, assuming start at 1");
            }
        }
        let mut ix = 0usize;
        for (i, &valid) in site_valid.iter().enumerate().take(orig_n_sites) {
            if valid {
                offsets[ix] = (i as i32) + 1 + left_offset;
                ix += 1;
            }
        }
        let mut shift: isize = -1;
        for &valid in seq_valid.iter().take((target_orig as usize) + 1) {
            if valid {
                shift += 1;
            }
        }
        target_reduced = shift;
    } else {
        for (i, off) in offsets.iter_mut().enumerate().take(n_valid_sites) {
            *off = (i as i32) + 1;
        }
    }

    // Pack retained rows & columns, shifting negative (lowercase) codes back to uppercase
    let mut seq_row_major = vec![0u8; n_valid_seqs * n_valid_sites];
    let mut sx = 0usize;
    for s in 0..orig_n_seqs {
        if !seq_valid[s] {
            continue;
        }
        let src = &codes[s * orig_n_sites..(s + 1) * orig_n_sites];
        let dst = &mut seq_row_major[sx * n_valid_sites..(sx + 1) * n_valid_sites];
        let mut ix = 0usize;
        for i in 0..orig_n_sites {
            if site_valid[i] {
                let mut c = src[i];
                if c < 0 {
                    c += n_codes_i32;
                }
                dst[ix] = c as u8;
                ix += 1;
            }
        }
        sx += 1;
    }

    let modeled_n_codes = if opts.gap_reduce {
        full_n_codes - 1
    } else {
        full_n_codes
    };
    if modeled_n_codes < 2 {
        bail!("Modeled alphabet after gap-reduce must have at least 2 states");
    }

    let weights = vec![1.0f64; n_valid_seqs];
    let n_eff = n_valid_seqs as f64;

    Ok(Alignment {
        n_seqs: n_valid_seqs,
        n_sites: n_valid_sites,
        full_n_codes,
        n_codes: modeled_n_codes,
        alphabet,
        is_default_aa: opts.is_default_aa,
        seq_row_major,
        n_skipped_seqs: skipped_seqs.len(),
        skipped_seqs,
        target: target_reduced,
        offsets,
        weights,
        n_eff,
        fi: Vec::new(),
        fij: None,
    })
}

/// Compute single-site marginals `fi` (always needed for ML field initialization).
pub fn count_single_marginals(ali: &mut Alignment, gap_reduce: bool) {
    let l = ali.n_sites;
    let n = ali.n_seqs;
    let q = ali.n_codes;
    let mut fi = vec![0.0f64; l * q];

    if gap_reduce {
        for s in 0..n {
            let w = ali.weights[s];
            let row = &ali.seq_row_major[s * l..(s + 1) * l];
            for i in 0..l {
                let c = row[i];
                if c > 0 {
                    fi[i * q + (c as usize - 1)] += w;
                }
            }
        }
        for i in 0..l {
            let row = &mut fi[i * q..(i + 1) * q];
            let fsum: f64 = row.iter().sum();
            if fsum != 0.0 {
                let inv = 1.0 / fsum;
                for v in row.iter_mut() {
                    *v *= inv;
                }
            } else {
                let flat = 1.0 / (q as f64);
                for v in row.iter_mut() {
                    *v = flat;
                }
            }
        }
    } else {
        let z_inv = 1.0 / ali.n_eff;
        for s in 0..n {
            let w = ali.weights[s] * z_inv;
            let row = &ali.seq_row_major[s * l..(s + 1) * l];
            for i in 0..l {
                let c = row[i] as usize;
                fi[i * q + c] += w;
            }
        }
    }

    ali.fi = fi;
}

/// Initialize parameter vector `x` matching PLMC `InferPairModel` lines 98-116.
/// Layout: `x[0 .. L*q]` = `hi[i * q + a]`, `x[L*q ..]` = `eij[pair_idx(i,j)*q*q + ai*q + aj]`.
pub fn init_params(ali: &Alignment, zero_apc: bool) -> Vec<f64> {
    let l = ali.n_sites;
    let q = ali.n_codes;
    let n_pairs = l * (l - 1) / 2;
    let n_params = l * q + n_pairs * q * q;
    let mut x = vec![0.0f64; n_params];
    if !zero_apc {
        for i in 0..l {
            let mut h_sum = 0.0;
            for a in 0..q {
                let v = (ali.fi[i * q + a] * ali.n_eff + 1.0).ln();
                x[i * q + a] = v;
                h_sum += v;
            }
            let h_shift = h_sum / (q as f64);
            for a in 0..q {
                x[i * q + a] -= h_shift;
            }
        }
    }
    x
}
