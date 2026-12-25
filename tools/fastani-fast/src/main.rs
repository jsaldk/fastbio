mod cli;
mod index;
mod mapper;
mod params;
mod seqio;
mod simd;

use cli::{help_text, parse_args, CliAction, Config};
use index::build_sketches_and_index;
use mapper::{map_all_queries, PairResult};
use params::compute_window_size;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::process::ExitCode;

/// Write a floating-point ANI value matching C++ default std::ostream precision (6 sig figs)
/// without allocating a heap String.
#[inline]
fn write_ani_g6<W: Write>(w: &mut W, val: f64) -> std::io::Result<()> {
    if (val - 100.0).abs() < 5e-5 {
        return w.write_all(b"100");
    }
    let abs = val.abs();
    let decimals = if abs >= 100.0 {
        3
    } else if abs >= 10.0 {
        4
    } else if abs >= 1.0 {
        5
    } else {
        6
    };
    let mut buf = [0u8; 32];
    let mut cur = std::io::Cursor::new(&mut buf[..]);
    write!(cur, "{:.*}", decimals, val)?;
    let n = cur.position() as usize;
    let bytes = &buf[..n];
    if bytes.contains(&b'.') {
        let mut end = n;
        while end > 0 && bytes[end - 1] == b'0' {
            end -= 1;
        }
        if end > 0 && bytes[end - 1] == b'.' {
            end -= 1;
        }
        w.write_all(&bytes[..end])
    } else {
        w.write_all(bytes)
    }
}

fn write_outputs(
    cfg: &Config,
    results: &[PairResult],
    seq_genome_offset: &[u32],
) -> Result<(), String> {
    let out_f = File::create(&cfg.output_file)
        .map_err(|e| format!("Failed to create output file '{}': {}", cfg.output_file, e))?;
    let mut out = BufWriter::with_capacity(64 * 1024, out_f);

    for r in results {
        write!(
            out,
            "{}\t{}\t",
            cfg.query_files[r.query_id],
            cfg.ref_files[r.ref_id],
        )
        .and_then(|()| write_ani_g6(&mut out, r.ani))
        .and_then(|()| writeln!(out, "\t{}\t{}", r.mapped_frags, r.total_frags))
        .map_err(|e| format!("Failed writing '{}': {}", cfg.output_file, e))?;
    }
    out.flush()
        .map_err(|e| format!("Failed flushing '{}': {}", cfg.output_file, e))?;

    if cfg.visualize {
        let vis_path = format!("{}.visual", cfg.output_file);
        let vis_f = File::create(&vis_path)
            .map_err(|e| format!("Failed to create '{}': {}", vis_path, e))?;
        let mut vis = BufWriter::with_capacity(64 * 1024, vis_f);
        if let Some(r) = results.first() {
            let qname = &cfg.query_files[r.query_id];
            let rname = &cfg.ref_files[r.ref_id];
            for m in &r.mappings {
                let q_end = m.q_start + cfg.frag_len - 1;
                let r_global = seq_genome_offset[m.r_seq_id as usize].saturating_add(m.r_start);
                let r_end = r_global + cfg.frag_len - 1;
                write!(vis, "{}\t{}\t", qname, rname)
                    .and_then(|()| write_ani_g6(&mut vis, m.ani))
                    .and_then(|()| {
                        writeln!(
                            vis,
                            "\tNA\tNA\tNA\t{}\t{}\t{}\t{}\tNA\tNA",
                            m.q_start, q_end, r_global, r_end
                        )
                    })
                    .map_err(|e| format!("Failed writing '{}': {}", vis_path, e))?;
            }
        }
        vis.flush()
            .map_err(|e| format!("Failed flushing '{}': {}", vis_path, e))?;
    }

    if cfg.matrix {
        let mat_path = format!("{}.matrix", cfg.output_file);
        let mat_f = File::create(&mat_path)
            .map_err(|e| format!("Failed to create '{}': {}", mat_path, e))?;
        let mut mat = BufWriter::new(mat_f);

        // Unique genome list in order: queries first, then any unseen references
        let mut genome_to_idx: HashMap<&str, usize> = HashMap::new();
        let mut genomes: Vec<&str> = Vec::new();
        for q in &cfg.query_files {
            if !genome_to_idx.contains_key(q.as_str()) {
                let idx = genomes.len();
                genome_to_idx.insert(q.as_str(), idx);
                genomes.push(q.as_str());
            }
        }
        for r in &cfg.ref_files {
            if !genome_to_idx.contains_key(r.as_str()) {
                let idx = genomes.len();
                genome_to_idx.insert(r.as_str(), idx);
                genomes.push(r.as_str());
            }
        }

        let mut pair_ani: HashMap<(usize, usize), f64> = HashMap::new();
        for r in results {
            let qi = genome_to_idx[cfg.query_files[r.query_id].as_str()];
            let ri = genome_to_idx[cfg.ref_files[r.ref_id].as_str()];
            pair_ani.insert((qi, ri), r.ani);
        }

        writeln!(mat, "{}", genomes.len())
            .map_err(|e| format!("Failed writing '{}': {}", mat_path, e))?;
        for (i, gname) in genomes.iter().enumerate() {
            write!(mat, "{}", gname)
                .map_err(|e| format!("Failed writing '{}': {}", mat_path, e))?;
            for j in 0..i {
                match (pair_ani.get(&(i, j)), pair_ani.get(&(j, i))) {
                    (Some(&a), Some(&b)) => {
                        write!(mat, "\t{:.6}", 0.5 * (a + b))
                    }
                    (Some(&a), None) | (None, Some(&a)) => {
                        write!(mat, "\t{:.6}", a)
                    }
                    (None, None) => write!(mat, "\tNA"),
                }
                .map_err(|e| format!("Failed writing '{}': {}", mat_path, e))?;
            }
            writeln!(mat).map_err(|e| format!("Failed writing '{}': {}", mat_path, e))?;
        }
        mat.flush()
            .map_err(|e| format!("Failed flushing '{}': {}", mat_path, e))?;
    }

    Ok(())
}

fn run(cfg: Config) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    let w = compute_window_size(cfg.kmer_size, cfg.frag_len);
    eprintln!(
        "INFO, fastani-fast ({}), k={}, fragLen={}, window={}, threads={}, queries={}, refs={}",
        simd::simd_level_name(),
        cfg.kmer_size,
        cfg.frag_len,
        w,
        cfg.threads,
        cfg.query_files.len(),
        cfg.ref_files.len(),
    );

    let (ref_index, query_sketches) = build_sketches_and_index(
        &cfg.query_files,
        &cfg.ref_files,
        cfg.kmer_size,
        w,
        cfg.frag_len,
        cfg.threads,
    )?;
    let t_sketch = t0.elapsed().as_secs_f64();

    let t1 = std::time::Instant::now();
    let results = map_all_queries(
        &query_sketches,
        &ref_index,
        cfg.kmer_size,
        cfg.frag_len,
        cfg.min_fraction,
        cfg.visualize,
        cfg.threads,
    );
    let t_map = t1.elapsed().as_secs_f64();

    write_outputs(&cfg, &results, &ref_index.seq_genome_offset)?;
    eprintln!(
        "INFO, fastani-fast, sketch+index={:.3}s map={:.3}s total={:.3}s pairs={}",
        t_sketch,
        t_map,
        t0.elapsed().as_secs_f64(),
        results.len()
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let prog = args
        .first()
        .map(String::as_str)
        .unwrap_or("fastani-fast");
    match parse_args(&args) {
        Ok(CliAction::Help) => {
            print!("{}", help_text(prog));
            ExitCode::SUCCESS
        }
        Ok(CliAction::Version) => {
            println!("version 1.33");
            ExitCode::SUCCESS
        }
        Ok(CliAction::Run(cfg)) => match run(cfg) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("ERROR: {}", e);
                ExitCode::FAILURE
            }
        },
        Err(e) => {
            eprintln!("ERROR: {}", e);
            ExitCode::FAILURE
        }
    }
}
