use crate::output::{gene_name, gene_position};
use crate::types::{wrap_pos, Config, Gene, GeneType, INACTIVE, MINCTRNALEN};

const PROXIMITY: i64 = (7 * MINCTRNALEN as i64) / 10;

pub fn nearest_trna_gene(psmax: i64, genes: &[Gene], t: &Gene, cfg: &Config) -> Option<usize> {
    let comp = t.comp;
    let mtrna = cfg.mtrna;
    let mtcompov = cfg.mtcompov;
    let maxintronlen = cfg.maxintronlen;

    let mut best_idx: Option<usize> = None;
    let mut best_energy = INACTIVE;

    let mut a = t.start;
    let mut b = t.stop;
    let mut thresh = b - a;

    let check_candidate =
        |i: usize, g: &Gene, a: i64, b: i64, c: i64, e: i64, thresh: i64, best_idx: &mut Option<usize>, best_energy: &mut f64| {
            if a > e || b < c {
                return;
            }
            if g.genetype != GeneType::TRna {
                return;
            }
            if g.comp != comp && (!mtrna || mtcompov) {
                return;
            }
            if maxintronlen > 0 {
                let ilength = e - c;
                if 2 * thresh > 5 * ilength || 2 * ilength > 5 * thresh {
                    return;
                }
            }
            let score = if a >= c {
                if b >= e {
                    e - a
                } else {
                    thresh
                }
            } else if b >= e {
                thresh
            } else {
                b - c
            };
            if score >= PROXIMITY && g.energy < *best_energy {
                *best_idx = Some(i);
                *best_energy = g.energy;
            }
        };

    if b < a {
        b += psmax;
        thresh += psmax;
        for (i, g) in genes.iter().enumerate() {
            let mut c = g.start;
            let mut e = g.stop;
            if e < c {
                e += psmax;
                check_candidate(i, g, a, b, c, e, thresh, &mut best_idx, &mut best_energy);
                c -= psmax;
                e -= psmax;
            }
            check_candidate(i, g, a, b, c, e, thresh, &mut best_idx, &mut best_energy);
        }
        a -= psmax;
        b -= psmax;
    }

    for (i, g) in genes.iter().enumerate() {
        let mut c = g.start;
        let mut e = g.stop;
        if e < c {
            e += psmax;
            check_candidate(i, g, a, b, c, e, thresh, &mut best_idx, &mut best_energy);
            c -= psmax;
            e -= psmax;
        }
        check_candidate(i, g, a, b, c, e, thresh, &mut best_idx, &mut best_energy);
    }

    best_idx
}

pub fn nearest_tmrna_gene(psmax: i64, genes: &[Gene], t: &Gene) -> Option<usize> {
    let comp = t.comp;
    let mut smax = -1i64;
    let mut best_idx: Option<usize> = None;

    let mut a = t.start;
    let mut b = t.stop;
    let mut thresh = b - a;

    let check_candidate = |i: usize,
                           g: &Gene,
                           a: i64,
                           b: i64,
                           c: i64,
                           e: i64,
                           thresh: i64,
                           genes: &[Gene],
                           best_idx: &mut Option<usize>,
                           smax: &mut i64| {
        if a > e || b < c {
            return;
        }
        if g.genetype != GeneType::TmRna || g.comp != comp {
            return;
        }
        let score = if a >= c {
            if b >= e {
                e - a
            } else {
                thresh
            }
        } else if b >= e {
            thresh
        } else {
            b - c
        };
        if score >= *smax {
            if score > *smax {
                *best_idx = Some(i);
                *smax = score;
            } else if let Some(bi) = *best_idx {
                if g.energy < genes[bi].energy {
                    *best_idx = Some(i);
                }
            }
        }
    };

    if b < a {
        b += psmax;
        thresh += psmax;
        for (i, g) in genes.iter().enumerate() {
            let mut c = g.start;
            let mut e = g.stop;
            if e < c {
                e += psmax;
                check_candidate(i, g, a, b, c, e, thresh, genes, &mut best_idx, &mut smax);
                c -= psmax;
                e -= psmax;
            }
            check_candidate(i, g, a, b, c, e, thresh, genes, &mut best_idx, &mut smax);
        }
        a -= psmax;
        b -= psmax;
    }

    for (i, g) in genes.iter().enumerate() {
        let mut c = g.start;
        let mut e = g.stop;
        if e < c {
            e += psmax;
            check_candidate(i, g, a, b, c, e, thresh, genes, &mut best_idx, &mut smax);
            c -= psmax;
            e -= psmax;
        }
        check_candidate(i, g, a, b, c, e, thresh, genes, &mut best_idx, &mut smax);
    }

    if 10 * smax > 9 * thresh {
        best_idx
    } else {
        None
    }
}

/// Exact port of `find_slot`: normalizes coordinates, checks nearest overlapping
/// gene, and either discards, replaces in-place, or appends to `genes`.
pub fn insert_gene_slot(
    seqname: &str,
    psmax: i64,
    genes: &mut Vec<Gene>,
    mut t: Gene,
    window_start: i64,
    comp: bool,
    cfg: &Config,
) {
    if comp {
        t.stop = window_start - t.start - 1;
        t.start = t.stop - (t.nbase as i64) - (t.nintron as i64) + 1;
        t.comp = true;
    } else {
        t.start += window_start;
        t.stop = t.start + (t.nbase as i64) + (t.nintron as i64) - 1;
        t.comp = false;
    }
    if !cfg.linear {
        t.start = wrap_pos(t.start, psmax);
        t.stop = wrap_pos(t.stop, psmax);
    }

    let existing = match t.genetype {
        GeneType::TRna => nearest_trna_gene(psmax, genes, &t, cfg),
        GeneType::TmRna => nearest_tmrna_gene(psmax, genes, &t),
        _ => None,
    };

    if let Some(idx) = existing {
        if t.energy <= genes[idx].energy {
            return;
        }
        t.name = genes[idx].name.clone();
        if cfg.verbose {
            let s1 = gene_name(&t, cfg);
            let s3 = gene_position(&t, cfg);
            let s2 = gene_name(&genes[idx], cfg);
            let s4 = gene_position(&genes[idx], cfg);
            if cfg.energydisp > 0 {
                eprintln!(
                    "{s1} {s3} ({}) replacing {s2} {s4} ({})",
                    fmt_g(cfg.nenergy(&t)),
                    fmt_g(cfg.nenergy(&genes[idx]))
                );
            } else {
                eprintln!("{s1} {s3} replacing {s2} {s4}");
            }
        }
        genes[idx] = t;
    } else {
        t.name = seqname.chars().take(79).collect();
        if cfg.verbose {
            let s1 = gene_name(&t, cfg);
            let s2 = gene_position(&t, cfg);
            if cfg.energydisp > 0 {
                eprintln!("{s1} at {s2} ({})", fmt_g(cfg.nenergy(&t)));
            } else {
                eprintln!("{s1} at {s2}");
            }
        }
        genes.push(t);
    }
}

pub fn remove_overlapping_trna(psmax: i64, genes: &mut [Gene], cfg: &Config) {
    let nt = genes.len();
    let ioverlay = cfg.ioverlay;

    for n in 0..nt {
        if genes[n].genetype != GeneType::TRna
            || genes[n].energy < 0.0
            || genes[n].nintron <= 0
        {
            continue;
        }
        let a = genes[n].start;
        let mut b = genes[n].stop;
        if b < a {
            b += psmax;
        }
        let len = b - a;
        let comp_n = genes[n].comp;
        let energy_n = genes[n].energy;
        let mut drop_n = false;
        for i in 0..nt {
            if i == n {
                continue;
            }
            if genes[i].genetype != GeneType::TRna
                || genes[i].comp != comp_n
                || genes[i].energy < 0.0
            {
                continue;
            }
            let c = genes[i].start;
            let mut e = genes[i].stop;
            if e < c {
                e += psmax;
            }
            let leni = e - c;
            if ioverlay && (2 * len > 5 * leni || 2 * leni > 5 * len) {
                continue;
            }
            let ov = if a >= c {
                if b >= e { e - a } else { len }
            } else if b >= e {
                len
            } else {
                b - c
            };
            if ov >= PROXIMITY && energy_n < genes[i].energy {
                drop_n = true;
                break;
            }
        }
        if drop_n {
            if cfg.verbose {
                let s1 = gene_name(&genes[n], cfg);
                let s2 = gene_position(&genes[n], cfg);
                if cfg.energydisp > 0 {
                    eprintln!("Removing {s1} at {s2} ({})", fmt_g(cfg.nenergy(&genes[n])));
                } else {
                    eprintln!("Removing {s1} at {s2}");
                }
            }
            genes[n].energy = -1.0;
        }
    }

    if nt < 2 {
        return;
    }
    for n in 0..nt - 1 {
        if genes[n].genetype != GeneType::TRna || genes[n].energy < 0.0 {
            continue;
        }
        let a = genes[n].start;
        let mut b = genes[n].stop;
        if b < a {
            b += psmax;
        }
        let len = b - a;
        let comp_n = genes[n].comp;
        for i in (n + 1)..nt {
            if genes[i].genetype != GeneType::TRna
                || genes[i].comp != comp_n
                || genes[i].energy < 0.0
            {
                continue;
            }
            let c = genes[i].start;
            let mut e = genes[i].stop;
            if e < c {
                e += psmax;
            }
            let leni = e - c;
            if ioverlay && (2 * len > 5 * leni || 2 * leni > 5 * len) {
                continue;
            }
            let ov = if a >= c {
                if b >= e { e - a } else { len }
            } else if b >= e {
                len
            } else {
                b - c
            };
            if ov >= PROXIMITY {
                if genes[n].energy < genes[i].energy {
                    if cfg.verbose {
                        let s1 = gene_name(&genes[n], cfg);
                        let s2 = gene_position(&genes[n], cfg);
                        if cfg.energydisp > 0 {
                            eprintln!("Removing {s1} at {s2} ({})", fmt_g(cfg.nenergy(&genes[n])));
                        } else {
                            eprintln!("Removing {s1} at {s2}");
                        }
                    }
                    genes[n].energy = -1.0;
                    break;
                } else if genes[i].energy < genes[n].energy {
                    if cfg.verbose {
                        let s1 = gene_name(&genes[i], cfg);
                        let s2 = gene_position(&genes[i], cfg);
                        if cfg.energydisp > 0 {
                            eprintln!("Removing {s1} at {s2} ({})", fmt_g(cfg.nenergy(&genes[i])));
                        } else {
                            eprintln!("Removing {s1} at {s2}");
                        }
                    }
                    genes[i].energy = -1.0;
                }
            }
        }
    }
}

/// Exact port of `gene_sort` (including exact tie-breaking order).
pub fn gene_sort(psmax: i64, genes: &[Gene], cfg: &Config) -> Vec<usize> {
    let mut sort: Vec<usize> = Vec::with_capacity(genes.len());
    for (i, g) in genes.iter().enumerate() {
        if g.energy >= 0.0 {
            if cfg.ireportminintronlen
                && g.genetype == GeneType::TRna
                && g.nintron < cfg.minintronlenreport
            {
                continue;
            }
            sort.push(i);
        }
    }
    let n = sort.len();
    if n < 2 {
        return sort;
    }
    for i in 0..n - 1 {
        for j in (i + 1)..n {
            let mut starti = genes[sort[i]].start;
            let mut startj = genes[sort[j]].start;
            let mut stopi = genes[sort[i]].stop;
            let mut stopj = genes[sort[j]].stop;
            if stopi < starti {
                if (psmax - starti) < stopi {
                    starti -= psmax;
                } else {
                    stopi += psmax;
                }
            }
            if stopj < startj {
                if (psmax - startj) < stopj {
                    startj -= psmax;
                } else {
                    stopj += psmax;
                }
            }
            if starti > startj || (starti == startj && stopi < stopj) {
                sort.swap(i, j);
            }
        }
    }
    sort
}

/// Formats an `f64` identically to C's `printf("%g", x)` (6 significant digits, no trailing zeros).
pub fn fmt_g(val: f64) -> String {
    // Use libc snprintf("%g") via a tiny stack buffer for 100% exact glibc printf("%g") parity!
    let mut buf = [0u8; 64];
    let n = unsafe {
        libc::snprintf(
            buf.as_mut_ptr() as *mut libc::c_char,
            buf.len(),
            b"%g\0".as_ptr() as *const libc::c_char,
            val,
        )
    };
    if n > 0 && (n as usize) < buf.len() {
        String::from_utf8_lossy(&buf[..n as usize]).into_owned()
    } else {
        format!("{val}")
    }
}
