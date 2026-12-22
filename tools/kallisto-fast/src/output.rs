use crate::cli::KALLISTO_VERSION;
use crate::em::EmResult;
use crate::index::{KallistoIndex, KALLISTO_INDEX_VERSION};
use crate::pseudo::PseudoResult;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

/// Zero-allocation formatter matching C++ `std::ostream` default 6-sig-fig general format.
#[inline]
fn write_g6<W: Write>(w: &mut W, v: f64) -> io::Result<()> {
    if !v.is_finite() || v == 0.0 {
        return w.write_all(b"0");
    }
    let mut stack = [0u8; 40];
    let abs = v.abs();
    let len = {
        let mut cur = io::Cursor::new(&mut stack[..]);
        if abs >= 1e6 || abs < 1e-4 {
            let _ = write!(cur, "{:.5e}", v);
        } else {
            let dec: usize = if abs >= 1e5 {
                0
            } else if abs >= 1e4 {
                1
            } else if abs >= 1e3 {
                2
            } else if abs >= 1e2 {
                3
            } else if abs >= 1e1 {
                4
            } else if abs >= 1.0 {
                5
            } else if abs >= 1e-1 {
                6
            } else if abs >= 1e-2 {
                7
            } else if abs >= 1e-3 {
                8
            } else {
                9
            };
            let _ = write!(cur, "{:.*}", dec, v);
        }
        cur.position() as usize
    };
    let mut s = &stack[..len];
    if !s.contains(&b'e') && s.contains(&b'.') {
        while s.ends_with(b"0") {
            s = &s[..s.len() - 1];
        }
        if s.ends_with(b".") {
            s = &s[..s.len() - 1];
        }
    }
    w.write_all(s)
}

/// Pre-formatted `target_id\tlength\teff_length\t` prefixes for fast bootstrap TSV emission.
pub struct AbundancePrefixes {
    pub data: Vec<u8>,
    pub offsets: Vec<u32>,
}

pub fn build_abundance_prefixes(index: &KallistoIndex, eff_lens: &[f64]) -> AbundancePrefixes {
    let n = index.num_targets();
    let target_lens = index.target_lens();
    let mut data = Vec::with_capacity(n * 32);
    let mut offsets = Vec::with_capacity(n + 1);
    offsets.push(0);
    for i in 0..n {
        data.extend_from_slice(index.target_names[i].as_bytes());
        let _ = write!(&mut data, "\t{}\t", target_lens[i]);
        let _ = write_g6(&mut data, eff_lens[i]);
        data.push(b'\t');
        offsets.push(data.len() as u32);
    }
    AbundancePrefixes { data, offsets }
}

pub fn write_abundance_tsv_prefixed(
    path: &Path,
    prefixes: &AbundancePrefixes,
    est_counts: &[f64],
    tpm: &[f64],
) -> io::Result<()> {
    let f = File::create(path)?;
    let mut w = BufWriter::with_capacity(512 * 1024, f);
    w.write_all(b"target_id\tlength\teff_length\test_counts\ttpm\n")?;
    let n = est_counts.len();
    for i in 0..n {
        let s = prefixes.offsets[i] as usize;
        let e = prefixes.offsets[i + 1] as usize;
        w.write_all(&prefixes.data[s..e])?;
        if est_counts[i] == 0.0 && tpm[i] == 0.0 {
            w.write_all(b"0\t0\n")?;
        } else {
            write_g6(&mut w, est_counts[i])?;
            w.write_all(b"\t")?;
            write_g6(&mut w, tpm[i])?;
            w.write_all(b"\n")?;
        }
    }
    w.flush()?;
    Ok(())
}

pub fn write_abundance_tsv(
    path: &Path,
    index: &KallistoIndex,
    eff_lens: &[f64],
    est_counts: &[f64],
    tpm: &[f64],
) -> io::Result<()> {
    let f = File::create(path)?;
    let mut w = BufWriter::with_capacity(256 * 1024, f);
    let target_lens = index.target_lens();
    w.write_all(b"target_id\tlength\teff_length\test_counts\ttpm\n")?;
    for i in 0..index.num_targets() {
        w.write_all(index.target_names[i].as_bytes())?;
        write!(w, "\t{}\t", target_lens[i])?;
        write_g6(&mut w, eff_lens[i])?;
        if est_counts[i] == 0.0 && tpm[i] == 0.0 {
            w.write_all(b"\t0\t0\n")?;
        } else {
            w.write_all(b"\t")?;
            write_g6(&mut w, est_counts[i])?;
            w.write_all(b"\t")?;
            write_g6(&mut w, tpm[i])?;
            w.write_all(b"\n")?;
        }
    }
    w.flush()?;
    Ok(())
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

pub fn write_run_info_json(
    path: &Path,
    n_targets: usize,
    n_bootstraps: usize,
    n_processed: u64,
    n_pseudoaligned: u64,
    n_unique: u64,
    call: &str,
) -> io::Result<()> {
    let p_pseudo = if n_processed > 0 {
        (n_pseudoaligned as f64) * 100.0 / (n_processed as f64)
    } else {
        0.0
    };
    let p_uniq = if n_processed > 0 {
        (n_unique as f64) * 100.0 / (n_processed as f64)
    } else {
        0.0
    };
    let f = File::create(path)?;
    let mut w = BufWriter::new(f);
    writeln!(w, "{{")?;
    writeln!(w, "\t\"n_targets\": {},", n_targets)?;
    writeln!(w, "\t\"n_bootstraps\": {},", n_bootstraps)?;
    writeln!(w, "\t\"n_processed\": {},", n_processed)?;
    writeln!(w, "\t\"n_pseudoaligned\": {},", n_pseudoaligned)?;
    writeln!(w, "\t\"n_unique\": {},", n_unique)?;
    writeln!(w, "\t\"p_pseudoaligned\": {:.1},", p_pseudo)?;
    writeln!(w, "\t\"p_unique\": {:.1},", p_uniq)?;
    writeln!(w, "\t\"kallisto_version\": \"{}\",", KALLISTO_VERSION)?;
    writeln!(w, "\t\"index_version\": {},", KALLISTO_INDEX_VERSION)?;
    writeln!(w, "\t\"call\": \"{}\"", json_escape(call))?;
    writeln!(w, "}}")?;
    w.flush()?;
    Ok(())
}

pub fn write_quant_outputs(
    out_dir: &Path,
    index: &KallistoIndex,
    pseudo: &PseudoResult,
    em: &EmResult,
    n_bootstraps: usize,
    call: &str,
) -> io::Result<()> {
    fs::create_dir_all(out_dir)?;
    write_abundance_tsv(
        &out_dir.join("abundance.tsv"),
        index,
        &em.eff_lens,
        &em.est_counts,
        &em.tpm,
    )?;
    write_run_info_json(
        &out_dir.join("run_info.json"),
        index.num_targets(),
        n_bootstraps,
        pseudo.n_processed,
        pseudo.n_pseudoaligned,
        pseudo.n_unique,
        call,
    )?;
    Ok(())
}

pub fn write_pseudo_outputs(
    out_dir: &Path,
    index: &KallistoIndex,
    pseudo: &PseudoResult,
    call: &str,
) -> io::Result<()> {
    fs::create_dir_all(out_dir)?;
    {
        let f = File::create(out_dir.join("pseudoalignments.ec"))?;
        let mut w = BufWriter::with_capacity(256 * 1024, f);
        for ec_id in 0..index.num_ecs() {
            write!(w, "{}\t", ec_id)?;
            let sl = index.ec_slice(ec_id as u32);
            for (j, &t) in sl.iter().enumerate() {
                if j > 0 {
                    write!(w, ",")?;
                }
                write!(w, "{}", t)?;
            }
            writeln!(w)?;
        }
        let base_dyn = index.num_ecs();
        for (i, (txs, _)) in pseudo.dynamic_ecs.iter().enumerate() {
            write!(w, "{}\t", base_dyn + i)?;
            for (j, &t) in txs.iter().enumerate() {
                if j > 0 {
                    write!(w, ",")?;
                }
                write!(w, "{}", t)?;
            }
            writeln!(w)?;
        }
        w.flush()?;
    }

    {
        let f = File::create(out_dir.join("pseudoalignments.tsv"))?;
        let mut w = BufWriter::with_capacity(256 * 1024, f);
        for (ec_id, &cnt) in pseudo.static_ec_counts.iter().enumerate() {
            writeln!(w, "{}\t{}", ec_id, cnt)?;
        }
        let base_dyn = index.num_ecs();
        for (i, (_, cnt)) in pseudo.dynamic_ecs.iter().enumerate() {
            writeln!(w, "{}\t{}", base_dyn + i, cnt)?;
        }
        w.flush()?;
    }

    write_run_info_json(
        &out_dir.join("run_info.json"),
        index.num_targets(),
        0,
        pseudo.n_processed,
        pseudo.n_pseudoaligned,
        pseudo.n_unique,
        call,
    )?;
    Ok(())
}
