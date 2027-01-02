use crate::io::{
    open_output_writer, parse_msa_datasets, write_dist_matrix_upper, write_similarity_table_upper,
    DistDataset, MenuReader, MsaDataset,
};
use crate::prot_models::{
    build_categories_model, build_jtt_model, build_pam_model, build_pmb_model, ProteinEigenModel,
};
use crate::simd::{
    detect_simd, prot_ml_derivs_with_level, prot_pair_match_valid_with_level, SimdLevel,
};
use rayon::prelude::*;
use std::fs;
use std::io::{self, Write};

const PAIR_INDEX_20: [u16; 400] = {
    let mut tbl = [0u16; 400];
    let mut idx = 0u16;
    let mut r = 0usize;
    while r < 20 {
        let mut c = r;
        while c < 20 {
            tbl[r * 20 + c] = idx;
            tbl[c * 20 + r] = idx;
            idx += 1;
            c += 1;
        }
        r += 1;
    }
    tbl
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProtModelKind {
    Jtt,
    Pmb,
    Pam,
    Kimura,
    Similarity,
    Categories,
}

impl ProtModelKind {
    fn next(self) -> Self {
        match self {
            Self::Jtt => Self::Pmb,
            Self::Pmb => Self::Pam,
            Self::Pam => Self::Kimura,
            Self::Kimura => Self::Similarity,
            Self::Similarity => Self::Categories,
            Self::Categories => Self::Jtt,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Jtt => "Jones-Taylor-Thornton matrix",
            Self::Pmb => "Henikoff/Tillier PMB matrix",
            Self::Pam => "Dayhoff PAM matrix",
            Self::Kimura => "Kimura formula",
            Self::Similarity => "Similarity table",
            Self::Categories => "Categories model",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ProtDistConfig {
    pub input_path: String,
    pub output_path: String,
    pub model: ProtModelKind,
    pub gamma_mode: u8, // 0=No, 1=Yes
    pub gamma_cv: f64,
    pub lower_triangular: bool,
    pub num_datasets: usize,
    pub interleaved: bool,
    pub print_data: bool,
    pub print_progress: bool,
    pub interactive: bool,
}

impl Default for ProtDistConfig {
    fn default() -> Self {
        Self {
            input_path: "infile".to_string(),
            output_path: "outfile".to_string(),
            model: ProtModelKind::Jtt,
            gamma_mode: 0,
            gamma_cv: 1.0,
            lower_triangular: false,
            num_datasets: 1,
            interleaved: true,
            print_data: false,
            print_progress: true,
            interactive: true,
        }
    }
}

pub fn print_help() {
    println!(
        "protdist-fast (phylip-fast 0.2.0) - SIMD + multi-threaded protein distance matrices\n\
         \n\
         Usage:\n\
           protdist-fast                       Interactive PHYLIP 3.697 stdin menu (reads infile)\n\
           protdist-fast [OPTIONS]             Non-interactive mode when I/O or model flags given\n\
         \n\
         Options:\n\
           -i, --input <FILE>      Input PHYLIP protein alignment (default: infile)\n\
           -o, --output <FILE>     Output distance matrix (default: outfile)\n\
           -t, --threads <N>       Number of worker threads\n\
               --model <M>         jtt (default), pmb, pam, kimura, sim, categories\n\
               --gamma-cv <CV>     Gamma rate variation coefficient of variation (1/sqrt(alpha))\n\
               --lower             Write lower-triangular distance matrix\n\
               --sequential        Input sequences are sequential (default: interleaved)\n\
               --datasets <M>      Number of datasets in input file (default: 1)\n\
           -y, --non-interactive   Skip interactive menu\n\
           -h, --help              Show this help\n\
           -V, --version           Show version"
    );
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut cfg = ProtDistConfig::default();
    let mut i = 0;
    let mut explicit_cli = false;

    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            "-V" | "--version" => {
                println!("phylip-fast 0.2.0 (protdist)");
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
            "-t" | "--threads" => {
                i += 1;
                let _ = args.get(i).ok_or("missing value for --threads")?;
            }
            "--model" => {
                i += 1;
                let m = args.get(i).ok_or("missing value for --model")?.to_ascii_lowercase();
                cfg.model = match m.as_str() {
                    "jtt" => ProtModelKind::Jtt,
                    "pmb" => ProtModelKind::Pmb,
                    "pam" | "dayhoff" => ProtModelKind::Pam,
                    "kimura" | "kim" => ProtModelKind::Kimura,
                    "sim" | "similarity" => ProtModelKind::Similarity,
                    "cat" | "categories" => ProtModelKind::Categories,
                    _ => return Err(format!("unknown protdist model '{}'", m)),
                };
                explicit_cli = true;
            }
            "--gamma-cv" => {
                i += 1;
                cfg.gamma_cv = args
                    .get(i)
                    .ok_or("missing value for --gamma-cv")?
                    .parse()
                    .map_err(|_| "invalid --gamma-cv")?;
                if cfg.gamma_cv <= 0.0 {
                    return Err("--gamma-cv must be positive".to_string());
                }
                cfg.gamma_mode = 1;
                explicit_cli = true;
            }
            "--lower" => {
                cfg.lower_triangular = true;
                explicit_cli = true;
            }
            "--sequential" => {
                cfg.interleaved = false;
                explicit_cli = true;
            }
            "--datasets" => {
                i += 1;
                cfg.num_datasets = args
                    .get(i)
                    .ok_or("missing value for --datasets")?
                    .parse()
                    .map_err(|_| "invalid --datasets")?;
                if cfg.num_datasets == 0 {
                    return Err("--datasets must be >= 1".to_string());
                }
                explicit_cli = true;
            }
            "-y" | "--non-interactive" => {
                explicit_cli = true;
            }
            other => return Err(format!("unknown option for protdist: {}", other)),
        }
        i += 1;
    }

    cfg.interactive = !explicit_cli;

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

    let (mut out_writer, out_path) =
        open_output_writer("protdist", &cfg.output_path, cfg.interactive, menu.as_mut())?;

    if cfg.interactive {
        let m = menu.as_mut().unwrap();
        loop {
            print_menu(&cfg);
            let line = m.read_line_trimmed()?;
            let ch = line.chars().next().unwrap_or('\0').to_ascii_uppercase();
            match ch {
                'Y' => break,
                'P' => cfg.model = cfg.model.next(),
                'G' => cfg.gamma_mode = if cfg.gamma_mode == 0 { 1 } else { 0 },
                'L' => cfg.lower_triangular = !cfg.lower_triangular,
                'C' | 'W' | 'U' | 'A' | 'E' | 'T' | 'F' | '0' => {}
                'M' => {
                    if cfg.num_datasets > 1 {
                        cfg.num_datasets = 1;
                    } else {
                        println!("Multiple data sets or multiple weights? (type D or W)");
                        let _ = io::stdout().flush();
                        let _dw = m.read_line_trimmed()?;
                        cfg.num_datasets = m.read_usize("How many data sets?")?;
                    }
                }
                'I' => cfg.interleaved = !cfg.interleaved,
                '1' => cfg.print_data = !cfg.print_data,
                '2' => cfg.print_progress = !cfg.print_progress,
                _ => return Err(format!("invalid menu option '{}'", line)),
            }
        }
        if cfg.gamma_mode >= 1
            && matches!(
                cfg.model,
                ProtModelKind::Jtt
                    | ProtModelKind::Pmb
                    | ProtModelKind::Pam
                    | ProtModelKind::Categories
            )
        {
            let cv = m.read_f64(
                "\nCoefficient of variation of substitution rate among sites (must be positive)\n \
                 In gamma distribution parameters, this is 1/(square root of alpha)",
            )?;
            if cv <= 0.0 {
                return Err("gamma CV must be positive".to_string());
            }
            cfg.gamma_cv = cv;
        }
    }

    let datasets = parse_msa_datasets(&raw_data, cfg.interleaved, cfg.num_datasets)?;
    drop(raw_data);

    // Build precomputed eigensystem once for all datasets
    let eigen_model: Option<ProteinEigenModel> = match cfg.model {
        ProtModelKind::Jtt => Some(build_jtt_model()),
        ProtModelKind::Pmb => Some(build_pmb_model()),
        ProtModelKind::Pam => Some(build_pam_model()),
        ProtModelKind::Categories => Some(build_categories_model()),
        ProtModelKind::Kimura | ProtModelKind::Similarity => None,
    };

    if datasets.len() > 1 {
        let bufs: Vec<Vec<u8>> = datasets
            .par_iter()
            .map(|ds| {
                let upper = compute_protdist_upper(ds, &cfg, eigen_model.as_ref(), false);
                let mut buf = Vec::with_capacity(ds.ntaxa * ds.ntaxa * 11);
                if cfg.model == ProtModelKind::Similarity {
                    let _ = write_similarity_table_upper(&mut buf, &ds.names, &upper, true);
                } else {
                    let _ = write_dist_matrix_upper(
                        &mut buf,
                        &ds.names,
                        &upper,
                        cfg.lower_triangular,
                        true,
                    );
                }
                buf
            })
            .collect();
        for buf in &bufs {
            out_writer.write_all(buf).map_err(|e| e.to_string())?;
        }
    } else {
        let ds = &datasets[0];
        let upper = compute_protdist_upper(ds, &cfg, eigen_model.as_ref(), true);
        if cfg.model == ProtModelKind::Similarity {
            write_similarity_table_upper(&mut out_writer, &ds.names, &upper, true)
                .map_err(|e| e.to_string())?;
        } else {
            write_dist_matrix_upper(
                &mut out_writer,
                &ds.names,
                &upper,
                cfg.lower_triangular,
                true,
            )
            .map_err(|e| e.to_string())?;
        }
    }

    out_writer.flush().map_err(|e| e.to_string())?;
    if cfg.print_progress {
        println!("\nOutput written to file \"{}\"\n\nDone.\n", out_path);
    }

    Ok(())
}

fn print_menu(cfg: &ProtDistConfig) {
    println!("\nProtein distance algorithm, version 3.697\n");
    println!("Settings for this run:");
    println!(
        "  P  Use JTT, PMB, PAM, Kimura, categories model?  {}",
        cfg.model.label()
    );
    println!(
        "  G  Gamma distribution of rates among positions?  {}",
        if cfg.gamma_mode > 0 { "Yes" } else { "No" }
    );
    println!("  C           One category of substitution rates?  Yes");
    println!("  W                    Use weights for positions?  No");
    println!(
        "  M                   Analyze multiple data sets?  {}",
        if cfg.num_datasets > 1 {
            format!("Yes, {:2} data sets", cfg.num_datasets)
        } else {
            "No".to_string()
        }
    );
    println!(
        "  I                  Input sequences interleaved?  {}",
        if cfg.interleaved { "Yes" } else { "No, sequential" }
    );
    println!("  0                 Terminal type (IBM PC, ANSI)?  ANSI");
    println!(
        "  1            Print out the data at start of run  {}",
        if cfg.print_data { "Yes" } else { "No" }
    );
    println!(
        "  2          Print indications of progress of run  {}",
        if cfg.print_progress { "Yes" } else { "No" }
    );
    println!("\nAre these settings correct? (type Y or the letter for one to change)");
    let _ = io::stdout().flush();
}

/// Encode amino acid byte in canonical PAML order `ARNDCQEGHILKMFPSTWYV` (0..19), 20 for gap/X/other.
#[inline]
fn encode_aa(b: u8) -> u8 {
    match b {
        b'A' => 0,
        b'R' => 1,
        b'N' => 2,
        b'D' => 3,
        b'C' => 4,
        b'Q' => 5,
        b'E' => 6,
        b'G' => 7,
        b'H' => 8,
        b'I' => 9,
        b'L' => 10,
        b'K' => 11,
        b'M' => 12,
        b'F' => 13,
        b'P' => 14,
        b'S' => 15,
        b'T' => 16,
        b'W' => 17,
        b'Y' => 18,
        b'V' => 19,
        _ => 20,
    }
}

fn solve_prot_ml(
    simd: SimdLevel,
    model: &ProteinEigenModel,
    counts_210: &[u32; 210],
    valid: u32,
    matches: u32,
    alpha: Option<f64>,
) -> f64 {
    if valid == 0 {
        return -1.0;
    }
    if matches == valid {
        return 0.000010;
    }

    // Extract sparse nonzero compact upper-triangular pairs (idx_210, count_f64)
    let mut nz_idx = [0u16; 210];
    let mut nz_cnt = [0.0f64; 210];
    let mut nnz = 0usize;
    for (idx, &v) in counts_210.iter().enumerate() {
        if v > 0 {
            nz_idx[nnz] = idx as u16;
            nz_cnt[nnz] = v as f64;
            nnz += 1;
        }
    }

    let p_diff = (valid - matches) as f64 / valid as f64;
    let kim_arg = 1.0 - p_diff - 0.2 * p_diff * p_diff;
    let mut t = if kim_arg > 0.05 {
        (-kim_arg.ln()).clamp(1e-5, 4.0)
    } else {
        2.0
    };

    let evals = &model.evals;
    let weights = &model.weights;

    let mut lo = 1e-6f64;
    let mut hi = 25.0f64;

    let mut e0 = [0.0f64; 20];
    let mut e1 = [0.0f64; 20];
    let mut e2 = [0.0f64; 20];

    for _ in 0..30 {
        if let Some(a) = alpha {
            let inv_a = 1.0 / a;
            for k in 0..20 {
                let lam = evals[k];
                let base = (1.0 - lam * t * inv_a).max(1e-300);
                let pow = base.powf(-a);
                e0[k] = pow;
                e1[k] = lam * pow / base;
                e2[k] = lam * lam * (1.0 + inv_a) * pow / (base * base);
            }
        } else {
            for k in 0..20 {
                let lam = evals[k];
                let ex = (lam * t).exp();
                e0[k] = ex;
                e1[k] = lam * ex;
                e2[k] = lam * lam * ex;
            }
        }

        let (g1, g2) = prot_ml_derivs_with_level(
            simd,
            weights,
            &nz_idx[..nnz],
            &nz_cnt[..nnz],
            &e0,
            &e1,
            &e2,
        );

        if g1 > 0.0 {
            lo = lo.max(t);
        } else {
            hi = hi.min(t);
        }
        if g1.abs() < 1e-10 || (hi - lo) < 1e-10 {
            break;
        }
        let next_t = if g2 < -1e-15 {
            let cand = t - g1 / g2;
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        if (next_t - t).abs() < 1e-10 {
            t = next_t;
            break;
        }
        t = next_t;
    }

    t
}

/// Bit-parallel sparse 20x20 AA pair counter skipping all gap/X positions via 64-bit `valid_bits`
/// AND + `tzcnt` (exact match to dense `prot_pair_counts_210`, 5x-8x faster on gappy HomFam MSAs).
#[inline]
fn count_pair_210_sparse(
    seq_a: &[u8],
    seq_b: &[u8],
    bits_a: &[u64],
    bits_b: &[u64],
    out: &mut [u32; 210],
) -> (u32, u32) {
    out.fill(0);
    let mut valid = 0u32;
    let mut matches = 0u32;
    for w in 0..bits_a.len() {
        let mut mask = unsafe { *bits_a.get_unchecked(w) & *bits_b.get_unchecked(w) };
        let base = w << 6;
        while mask != 0 {
            let pos = base + (mask.trailing_zeros() as usize);
            mask &= mask - 1;
            let a = unsafe { *seq_a.get_unchecked(pos) } as usize;
            let b = unsafe { *seq_b.get_unchecked(pos) } as usize;
            let pidx = unsafe { *PAIR_INDEX_20.get_unchecked(a * 20 + b) } as usize;
            unsafe {
                *out.get_unchecked_mut(pidx) += 1;
            }
            valid += 1;
            if a == b {
                matches += 1;
            }
        }
    }
    (valid, matches)
}

#[inline]
fn count_pair_210_dense(a: &[u8], b: &[u8], out: &mut [u32; 210]) -> (u32, u32) {
    let mut c441 = [0u32; 441];
    let n = a.len();
    let mut i = 0usize;
    while i + 4 <= n {
        unsafe {
            *c441.get_unchecked_mut(*a.get_unchecked(i) as usize * 21 + *b.get_unchecked(i) as usize) += 1;
            *c441.get_unchecked_mut(*a.get_unchecked(i + 1) as usize * 21 + *b.get_unchecked(i + 1) as usize) += 1;
            *c441.get_unchecked_mut(*a.get_unchecked(i + 2) as usize * 21 + *b.get_unchecked(i + 2) as usize) += 1;
            *c441.get_unchecked_mut(*a.get_unchecked(i + 3) as usize * 21 + *b.get_unchecked(i + 3) as usize) += 1;
        }
        i += 4;
    }
    while i < n {
        c441[a[i] as usize * 21 + b[i] as usize] += 1;
        i += 1;
    }
    let mut valid = 0u32;
    let mut matches = 0u32;
    let mut pidx = 0usize;
    for r in 0..20 {
        let diag = c441[r * 21 + r];
        out[pidx] = diag;
        pidx += 1;
        valid += diag;
        matches += diag;
        for c in (r + 1)..20 {
            let v = c441[r * 21 + c] + c441[c * 21 + r];
            out[pidx] = v;
            pidx += 1;
            valid += v;
        }
    }
    (valid, matches)
}

fn compute_protdist_upper(
    ds: &MsaDataset,
    cfg: &ProtDistConfig,
    eigen_model: Option<&ProteinEigenModel>,
    allow_par: bool,
) -> Vec<f64> {
    let n = ds.ntaxa;
    let raw_len = ds.nsites;
    let simd = detect_simd();

    // Strip all-gap columns once and build 64-bit `valid_bits` masks for gappy alignments.
    let mut keep_cols = Vec::with_capacity(raw_len);
    for c in 0..raw_len {
        let mut valid_in_col = 0usize;
        for t in 0..n {
            if encode_aa(ds.seqs[t][c]) < 20 {
                valid_in_col += 1;
                if valid_in_col >= 2 {
                    keep_cols.push(c);
                    break;
                }
            }
        }
    }
    let clen = keep_cols.len();
    let n_words = clen.div_ceil(64);
    let mut total_valid = 0usize;
    let mut encoded: Vec<Vec<u8>> = Vec::with_capacity(n);
    let mut valid_bits: Vec<Vec<u64>> = Vec::with_capacity(n);

    for t in 0..n {
        let raw = &ds.seqs[t];
        let mut seq = Vec::with_capacity(clen);
        let mut bits = vec![0u64; n_words];
        for (pos, &col) in keep_cols.iter().enumerate() {
            let code = encode_aa(raw[col]);
            seq.push(code);
            if code < 20 {
                bits[pos >> 6] |= 1u64 << (pos & 63);
                total_valid += 1;
            }
        }
        encoded.push(seq);
        valid_bits.push(bits);
    }

    let use_sparse = clen > 0 && (total_valid as f64) < 0.65 * ((n * clen) as f64);

    let alpha = if cfg.gamma_mode > 0 {
        Some(1.0 / (cfg.gamma_cv * cfg.gamma_cv))
    } else {
        None
    };

    let mut upper = vec![0.0f64; DistDataset::upper_len(n)];
    if n < 2 {
        return upper;
    }

    let eval_pair = |i: usize, j: usize, counts: &mut [u32; 210]| -> f64 {
        let ei = &encoded[i];
        let ej = &encoded[j];
        match cfg.model {
            ProtModelKind::Kimura => {
                let (matches, valid) = prot_pair_match_valid_with_level(simd, ei, ej);
                if valid == 0 {
                    -1.0
                } else if matches == valid {
                    0.0
                } else {
                    let p = (valid - matches) as f64 / valid as f64;
                    let arg = 1.0 - p - 0.2 * p * p;
                    if arg <= 0.0 {
                        -1.0
                    } else {
                        -arg.ln()
                    }
                }
            }
            ProtModelKind::Similarity => {
                let (matches, valid) = prot_pair_match_valid_with_level(simd, ei, ej);
                if valid == 0 {
                    0.0
                } else {
                    matches as f64 / valid as f64
                }
            }
            ProtModelKind::Jtt
            | ProtModelKind::Pmb
            | ProtModelKind::Pam
            | ProtModelKind::Categories => {
                let model = eigen_model.unwrap();
                let (valid, matches) = if use_sparse {
                    count_pair_210_sparse(ei, ej, &valid_bits[i], &valid_bits[j], counts)
                } else {
                    count_pair_210_dense(ei, ej, counts)
                };
                solve_prot_ml(simd, model, counts, valid, matches, alpha)
            }
        }
    };

    if allow_par && n >= 16 {
        #[derive(Clone, Copy)]
        struct SendPtr(*mut f64);
        // SAFETY: Each row `i` writes strictly to its disjoint slice in `upper`.
        unsafe impl Send for SendPtr {}
        unsafe impl Sync for SendPtr {}

        let ptr = SendPtr(upper.as_mut_ptr());
        let n_rows = n - 1;
        let half = n_rows.div_ceil(2);
        // Folded `(k, n-2-k)` pairing balances work evenly across all threads.
        (0..half).into_par_iter().for_each_init(
            || [0u32; 210],
            |counts, k| {
                let p = ptr;
                let base = p.0;
                let rows = [k, n_rows - 1 - k];
                let rcnt = if rows[0] == rows[1] { 1 } else { 2 };
                for &i in &rows[..rcnt] {
                    let row_off = DistDataset::upper_row_offset(n, i);
                    unsafe {
                        let dst = base.add(row_off);
                        for j in (i + 1)..n {
                            *dst.add(j - i - 1) = eval_pair(i, j, counts);
                        }
                    }
                }
            },
        );
    } else {
        let mut counts = [0u32; 210];
        for i in 0..(n - 1) {
            let row_off = DistDataset::upper_row_offset(n, i);
            for j in (i + 1)..n {
                upper[row_off + (j - i - 1)] = eval_pair(i, j, &mut counts);
            }
        }
    }

    upper
}
