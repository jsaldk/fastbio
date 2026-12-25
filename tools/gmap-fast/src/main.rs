#![allow(clippy::too_many_arguments)]
mod align_gmap;
mod align_gsnap;
mod ffi;
mod index;
mod seq;
mod splice;

use align_gmap::{
    align_cdna_buf, format_gmap_record, write_sam_header, GmapConfig, GmapFormat, GmapScratch,
};
use align_gsnap::{
    align_chunk_se_cuda, align_single_read_buf, format_gsnap_pe_sam, format_gsnap_se_sam,
    GsnapConfig, GsnapScratch,
};
use ffi::{simd_active_name, simd_init, CudaBackend, SIMD_AUTO, SIMD_AVX2, SIMD_AVX512, SIMD_SCALAR};
use index::GenomeIndex;
use seq::{SeqReader, SeqRecord};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Gmap,
    Gsnap,
    Build,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Device {
    Cpu,
    Cuda,
}

fn parse_simd_arg(s: &str) -> Result<i32, String> {
    match s {
        "auto" => Ok(SIMD_AUTO),
        "avx512" => Ok(SIMD_AVX512),
        "avx2" => Ok(SIMD_AVX2),
        "scalar" => Ok(SIMD_SCALAR),
        _ => Err(format!("invalid --simd value '{s}' (expected auto|avx512|avx2|scalar)")),
    }
}

fn parse_device_arg(s: &str) -> Result<Device, String> {
    match s {
        "cpu" | "auto" => Ok(Device::Cpu),
        "cuda" | "gpu" => Ok(Device::Cuda),
        _ => Err(format!(
            "invalid --device value '{s}' (expected cpu|cuda|gpu|auto)"
        )),
    }
}

fn detect_mode(args: &[String]) -> (Mode, usize) {
    let prog = Path::new(&args[0])
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("gmap-fast");
    if args.len() > 1 {
        match args[1].as_str() {
            "build" | "gmap_build" => return (Mode::Build, 2),
            "gsnap" => return (Mode::Gsnap, 2),
            "gmap" => return (Mode::Gmap, 2),
            _ => {}
        }
    }
    if prog.starts_with("gmap_build") {
        (Mode::Build, 1)
    } else if prog.starts_with("gsnap") {
        (Mode::Gsnap, 1)
    } else {
        (Mode::Gmap, 1)
    }
}

fn print_version(mode: Mode) {
    let name = match mode {
        Mode::Build => "gmap_build-fast",
        Mode::Gsnap => "gsnap-fast",
        Mode::Gmap => "gmap-fast",
    };
    println!(
        "{name} v0.3.0 (clean-room MIT drop-in for GMAP/GSNAP 2019-09-12; simd={})",
        simd_active_name()
    );
}

fn run_build(args: &[String]) -> Result<(), String> {
    let mut dir = PathBuf::from(".");
    let mut db: Option<String> = None;
    let mut k: usize = 15;
    let mut sampling: usize = 1;
    let mut fastas: Vec<PathBuf> = Vec::new();
    let mut i = 0;

    while i < args.len() {
        let a = &args[i];
        if a == "--help" || a == "-h" {
            println!("Usage: gmap_build-fast -D <dir> -d <db> [-k 8..15] [-q 1..3] <fasta...>");
            return Ok(());
        } else if a == "--version" {
            simd_init(SIMD_AUTO);
            print_version(Mode::Build);
            return Ok(());
        } else if a == "-D" || a == "--dir" {
            i += 1;
            dir = PathBuf::from(args.get(i).ok_or("missing arg for -D")?);
        } else if let Some(v) = a.strip_prefix("--dir=") {
            dir = PathBuf::from(v);
        } else if a == "-d" || a == "--db" {
            i += 1;
            db = Some(args.get(i).ok_or("missing arg for -d")?.clone());
        } else if let Some(v) = a.strip_prefix("--db=") {
            db = Some(v.to_string());
        } else if a == "-k" || a == "--kmer" {
            i += 1;
            k = args.get(i).ok_or("missing arg for -k")?.parse().map_err(|_| "bad -k")?;
        } else if let Some(v) = a.strip_prefix("--kmer=") {
            k = v.parse().map_err(|_| "bad --kmer")?;
        } else if a == "-q" {
            i += 1;
            sampling = args.get(i).ok_or("missing arg for -q")?.parse().map_err(|_| "bad -q")?;
        } else if a == "--simd" {
            i += 1;
            let _ = parse_simd_arg(args.get(i).ok_or("missing arg for --simd")?)?;
        } else if a == "--device" {
            i += 1;
            let _ = parse_device_arg(args.get(i).ok_or("missing arg for --device")?)?;
        } else if a.starts_with('-') {
            // ignore unsupported optional flags gracefully
        } else {
            fastas.push(PathBuf::from(a));
        }
        i += 1;
    }

    let db = db.ok_or("must specify genome database name with -d")?;
    if fastas.is_empty() {
        return Err("must provide at least one input FASTA file".to_string());
    }
    let idx = GenomeIndex::build(&fastas, k, sampling)?;
    let out_path = idx.save(&dir, &db)?;
    eprintln!(
        "gmap_build-fast: indexed {} chroms ({} bp, k={}, q={}) -> {}",
        idx.chroms.len(),
        idx.genome.len(),
        idx.k,
        idx.sampling,
        out_path.display()
    );
    Ok(())
}

fn run_gmap(args: &[String]) -> Result<(), String> {
    let mut dir = PathBuf::from(".");
    let mut db: Option<String> = None;
    let mut cfg = GmapConfig::default();
    let mut simd_req = SIMD_AUTO;
    let mut device = Device::Cpu;
    let mut inputs: Vec<PathBuf> = Vec::new();
    let mut i = 0;

    while i < args.len() {
        let a = &args[i];
        if a == "--help" || a == "-h" {
            println!("Usage: gmap-fast -D <dir> -d <db> [-t N] [-f samse|gff3_gene|psl] [-n N] [--simd auto|avx512|avx2|scalar] [--device cpu|cuda|gpu|auto] <fasta...>");
            return Ok(());
        } else if a == "--version" {
            simd_init(simd_req);
            print_version(Mode::Gmap);
            return Ok(());
        } else if a == "-D" || a == "--dir" {
            i += 1;
            dir = PathBuf::from(args.get(i).ok_or("missing arg for -D")?);
        } else if let Some(v) = a.strip_prefix("--dir=") {
            dir = PathBuf::from(v);
        } else if a == "-d" || a == "--db" {
            i += 1;
            db = Some(args.get(i).ok_or("missing arg for -d")?.clone());
        } else if let Some(v) = a.strip_prefix("--db=") {
            db = Some(v.to_string());
        } else if a == "-t" || a == "--nthreads" {
            i += 1;
            cfg.nthreads = args.get(i).ok_or("missing arg for -t")?.parse::<usize>().map_err(|_| "bad -t")?.max(1);
        } else if let Some(v) = a.strip_prefix("--nthreads=") {
            cfg.nthreads = v.parse::<usize>().map_err(|_| "bad --nthreads")?.max(1);
        } else if a == "-n" || a == "--npaths" {
            i += 1;
            cfg.npaths = args.get(i).ok_or("missing arg for -n")?.parse().map_err(|_| "bad -n")?;
        } else if a == "-B" || a == "--batch" {
            i += 1; // accept and ignore batch mode (always in-memory fast load)
        } else if a == "-f" || a == "--format" {
            i += 1;
            let f = args.get(i).ok_or("missing arg for -f")?;
            cfg.format = match f.as_str() {
                "samse" | "sampe" | "sam" => GmapFormat::Sam,
                "gff3_gene" | "gff3" => GmapFormat::Gff3Gene,
                "psl" => GmapFormat::Psl,
                _ => GmapFormat::Default,
            };
        } else if let Some(v) = a.strip_prefix("--format=") {
            cfg.format = match v {
                "samse" | "sampe" | "sam" => GmapFormat::Sam,
                "gff3_gene" | "gff3" => GmapFormat::Gff3Gene,
                "psl" => GmapFormat::Psl,
                _ => GmapFormat::Default,
            };
        } else if a == "--nosplicing" {
            cfg.nosplicing = true;
        } else if a == "--no-sam-headers" {
            cfg.no_sam_headers = true;
        } else if let Some(v) = a.strip_prefix("--min-intronlength=") {
            cfg.min_intron = v.parse().map_err(|_| "bad --min-intronlength")?;
        } else if let Some(v) = a.strip_prefix("--max-intronlength-middle=") {
            cfg.max_intron_middle = v.parse().map_err(|_| "bad --max-intronlength-middle")?;
        } else if let Some(v) = a.strip_prefix("--max-intronlength-ends=") {
            cfg.max_intron_ends = v.parse().map_err(|_| "bad --max-intronlength-ends")?;
        } else if a == "-K" || a == "--intronlength" {
            i += 1;
            let v: usize = args.get(i).ok_or("missing arg for -K")?.parse().map_err(|_| "bad -K")?;
            cfg.max_intron_middle = v;
            cfg.max_intron_ends = v;
        } else if a == "--simd" {
            i += 1;
            simd_req = parse_simd_arg(args.get(i).ok_or("missing arg for --simd")?)?;
        } else if let Some(v) = a.strip_prefix("--simd=") {
            simd_req = parse_simd_arg(v)?;
        } else if a == "--device" {
            i += 1;
            device = parse_device_arg(args.get(i).ok_or("missing arg for --device")?)?;
        } else if let Some(v) = a.strip_prefix("--device=") {
            device = parse_device_arg(v)?;
        } else if a.starts_with('-') {
            // ignore unsupported flags cleanly
        } else {
            inputs.push(PathBuf::from(a));
        }
        i += 1;
    }

    let db = db.ok_or("must specify genome database with -d")?;
    let active_simd = simd_init(simd_req);
    let idx = GenomeIndex::load(&dir, &db)?;
    let _cuda_note = if device == Device::Cuda {
        match CudaBackend::try_load(&idx.genome) {
            Ok(cb) => {
                eprintln!("gmap-fast: CUDA ready ({}), simd={active_simd}", cb.info);
                Some(cb)
            }
            Err(e) => {
                eprintln!("gmap-fast: CUDA unavailable ({e}), falling back to CPU simd={active_simd}");
                None
            }
        }
    } else {
        None
    };

    let stdout = io::stdout();
    let mut out = BufWriter::with_capacity(1 << 20, stdout.lock());
    if cfg.format == GmapFormat::Sam && !cfg.no_sam_headers {
        write_sam_header(&mut out, &idx, "gmap-fast").map_err(|e| e.to_string())?;
    } else if cfg.format == GmapFormat::Gff3Gene {
        writeln!(out, "##gff-version 3").map_err(|e| e.to_string())?;
    }

    let process_records = |records: Vec<SeqRecord>, out: &mut BufWriter<_>| -> Result<(), String> {
        let nt = cfg.nthreads.min(records.len()).max(1);
        if nt == 1 {
            let mut buf = String::with_capacity(4096);
            let mut scratch = GmapScratch::default();
            for rec in &records {
                buf.clear();
                let alns = align_cdna_buf(&idx, rec, &cfg, &mut scratch);
                format_gmap_record(&mut buf, &idx, rec, &alns, &cfg);
                out.write_all(buf.as_bytes()).map_err(|e| e.to_string())?;
            }
            return Ok(());
        }
        let chunk_sz = records.len().div_ceil(nt);
        let mut results: Vec<String> = vec![String::new(); nt];
        std::thread::scope(|s| {
            let idx_ref = &idx;
            let cfg_ref = &cfg;
            for (slice, dst) in records.chunks(chunk_sz).zip(results.iter_mut()) {
                s.spawn(move || {
                    let mut local = String::with_capacity(slice.len() * 256);
                    let mut scratch = GmapScratch::default();
                    for rec in slice {
                        let alns = align_cdna_buf(idx_ref, rec, cfg_ref, &mut scratch);
                        format_gmap_record(&mut local, idx_ref, rec, &alns, cfg_ref);
                    }
                    *dst = local;
                });
            }
        });
        for chunk_out in results {
            out.write_all(chunk_out.as_bytes()).map_err(|e| e.to_string())?;
        }
        Ok(())
    };

    if inputs.is_empty() {
        let stdin = io::stdin();
        let mut reader = SeqReader::new(stdin.lock());
        loop {
            let recs = reader.read_chunk(4096).map_err(|e| e.to_string())?;
            if recs.is_empty() {
                break;
            }
            process_records(recs, &mut out)?;
        }
    } else {
        for p in inputs {
            let f = File::open(&p).map_err(|e| format!("failed opening {}: {e}", p.display()))?;
            let mut reader = SeqReader::new(f);
            loop {
                let recs = reader.read_chunk(4096).map_err(|e| e.to_string())?;
                if recs.is_empty() {
                    break;
                }
                process_records(recs, &mut out)?;
            }
        }
    }

    out.flush().map_err(|e| e.to_string())?;
    Ok(())
}

fn run_gsnap(args: &[String]) -> Result<(), String> {
    let mut dir = PathBuf::from(".");
    let mut db: Option<String> = None;
    let mut cfg = GsnapConfig::default();
    let mut simd_req = SIMD_AUTO;
    let mut device = Device::Cpu;
    let mut inputs: Vec<PathBuf> = Vec::new();
    let mut i = 0;

    while i < args.len() {
        let a = &args[i];
        if a == "--help" || a == "-h" {
            println!("Usage: gsnap-fast -D <dir> -d <db> [-t N] [-A sam] [-N 0|1] [-m M] [--simd auto|avx512|avx2|scalar] [--device cpu|cuda|gpu|auto] <reads1> [reads2]");
            return Ok(());
        } else if a == "--version" {
            simd_init(simd_req);
            print_version(Mode::Gsnap);
            return Ok(());
        } else if a == "-D" || a == "--dir" {
            i += 1;
            dir = PathBuf::from(args.get(i).ok_or("missing arg for -D")?);
        } else if let Some(v) = a.strip_prefix("--dir=") {
            dir = PathBuf::from(v);
        } else if a == "-d" || a == "--db" {
            i += 1;
            db = Some(args.get(i).ok_or("missing arg for -d")?.clone());
        } else if let Some(v) = a.strip_prefix("--db=") {
            db = Some(v.to_string());
        } else if a == "-t" || a == "--nthreads" {
            i += 1;
            cfg.nthreads = args.get(i).ok_or("missing arg for -t")?.parse::<usize>().map_err(|_| "bad -t")?.max(1);
        } else if let Some(v) = a.strip_prefix("--nthreads=") {
            cfg.nthreads = v.parse::<usize>().map_err(|_| "bad --nthreads")?.max(1);
        } else if a == "-N" || a == "--novelsplicing" {
            i += 1;
            let v: i32 = args.get(i).ok_or("missing arg for -N")?.parse().map_err(|_| "bad -N")?;
            cfg.novel_splicing = v != 0;
        } else if let Some(v) = a.strip_prefix("--novelsplicing=") {
            cfg.novel_splicing = v != "0";
        } else if a == "-m" || a == "--max-mismatches" {
            i += 1;
            let v: f64 = args.get(i).ok_or("missing arg for -m")?.parse().map_err(|_| "bad -m")?;
            if v >= 1.0 {
                cfg.max_mismatches = Some(v as usize);
            }
        } else if a == "-n" || a == "--npaths" {
            i += 1;
            cfg.npaths = args.get(i).ok_or("missing arg for -n")?.parse().map_err(|_| "bad -n")?;
        } else if a == "-A" || a == "--format" || a == "-B" || a == "--batch" {
            i += 1; // SAM is default output; batch is always in-memory
        } else if let Some(v) = a.strip_prefix("--orientation=") {
            cfg.orientation = v.to_uppercase();
        } else if a == "--no-sam-headers" {
            cfg.no_sam_headers = true;
        } else if a == "--simd" {
            i += 1;
            simd_req = parse_simd_arg(args.get(i).ok_or("missing arg for --simd")?)?;
        } else if let Some(v) = a.strip_prefix("--simd=") {
            simd_req = parse_simd_arg(v)?;
        } else if a == "--device" {
            i += 1;
            device = parse_device_arg(args.get(i).ok_or("missing arg for --device")?)?;
        } else if let Some(v) = a.strip_prefix("--device=") {
            device = parse_device_arg(v)?;
        } else if a.starts_with('-') {
            // ignore unsupported optional flags gracefully
        } else {
            inputs.push(PathBuf::from(a));
        }
        i += 1;
    }

    let db = db.ok_or("must specify genome database with -d")?;
    let active_simd = simd_init(simd_req);
    let idx = GenomeIndex::load(&dir, &db)?;
    let cuda = if device == Device::Cuda {
        match CudaBackend::try_load(&idx.genome) {
            Ok(cb) => {
                eprintln!("gsnap-fast: CUDA ready ({}), simd={active_simd}", cb.info);
                Some(cb)
            }
            Err(e) => {
                eprintln!("gsnap-fast: CUDA unavailable ({e}), falling back to CPU simd={active_simd}");
                None
            }
        }
    } else {
        None
    };

    let stdout = io::stdout();
    let mut out = BufWriter::with_capacity(1 << 20, stdout.lock());
    if !cfg.no_sam_headers {
        write_sam_header(&mut out, &idx, "gsnap-fast").map_err(|e| e.to_string())?;
    }

    if inputs.len() == 2 {
        // Paired-end mode
        let f1 = File::open(&inputs[0]).map_err(|e| format!("open {}: {e}", inputs[0].display()))?;
        let f2 = File::open(&inputs[1]).map_err(|e| format!("open {}: {e}", inputs[1].display()))?;
        let mut r1 = SeqReader::new(f1);
        let mut r2 = SeqReader::new(f2);
        let chunk_cap = 16384;
        loop {
            let c1 = r1.read_chunk(chunk_cap).map_err(|e| e.to_string())?;
            let c2 = r2.read_chunk(chunk_cap).map_err(|e| e.to_string())?;
            if c1.is_empty() || c2.is_empty() {
                break;
            }
            let pairs = c1.len().min(c2.len());
            if let Some(ref cb) = cuda {
                let h1 = align_chunk_se_cuda(&idx, &c1[..pairs], &cfg, cb)?;
                let h2 = align_chunk_se_cuda(&idx, &c2[..pairs], &cfg, cb)?;
                let mut buf = String::with_capacity(pairs * 320);
                for i in 0..pairs {
                    format_gsnap_pe_sam(&mut buf, &idx, &c1[i], &h1[i], &c2[i], &h2[i], &cfg);
                }
                out.write_all(buf.as_bytes()).map_err(|e| e.to_string())?;
            } else {
                let nt = cfg.nthreads.min(pairs).max(1);
                if nt == 1 {
                    let mut buf = String::with_capacity(8192);
                    let mut scratch = GsnapScratch::default();
                    for (a, b) in c1[..pairs].iter().zip(c2[..pairs].iter()) {
                        buf.clear();
                        let ha = align_single_read_buf(&idx, &a.seq, &cfg, &mut scratch);
                        let hb = align_single_read_buf(&idx, &b.seq, &cfg, &mut scratch);
                        format_gsnap_pe_sam(&mut buf, &idx, a, &ha, b, &hb, &cfg);
                        out.write_all(buf.as_bytes()).map_err(|e| e.to_string())?;
                    }
                } else {
                    let chunk_sz = pairs.div_ceil(nt);
                    let mut results = vec![String::new(); nt];
                    std::thread::scope(|s| {
                        let idx_ref = &idx;
                        let cfg_ref = &cfg;
                        let s1 = &c1[..pairs];
                        let s2 = &c2[..pairs];
                        for ((p1, p2), dst) in s1
                            .chunks(chunk_sz)
                            .zip(s2.chunks(chunk_sz))
                            .zip(results.iter_mut())
                        {
                            s.spawn(move || {
                                let mut local = String::with_capacity(p1.len() * 320);
                                let mut scratch = GsnapScratch::default();
                                for (a, b) in p1.iter().zip(p2.iter()) {
                                    let ha = align_single_read_buf(idx_ref, &a.seq, cfg_ref, &mut scratch);
                                    let hb = align_single_read_buf(idx_ref, &b.seq, cfg_ref, &mut scratch);
                                    format_gsnap_pe_sam(&mut local, idx_ref, a, &ha, b, &hb, cfg_ref);
                                }
                                *dst = local;
                            });
                        }
                    });
                    for chunk_out in results {
                        out.write_all(chunk_out.as_bytes()).map_err(|e| e.to_string())?;
                    }
                }
            }
        }
    } else {
        // Single-end mode
        let chunk_cap = 16384;
        let process_se = |recs: Vec<SeqRecord>, out: &mut BufWriter<_>| -> Result<(), String> {
            if let Some(ref cb) = cuda {
                let hits = align_chunk_se_cuda(&idx, &recs, &cfg, cb)?;
                let mut buf = String::with_capacity(recs.len() * 180);
                for (r, h) in recs.iter().zip(hits.iter()) {
                    format_gsnap_se_sam(&mut buf, &idx, r, h);
                }
                out.write_all(buf.as_bytes()).map_err(|e| e.to_string())?;
                return Ok(());
            }
            let nt = cfg.nthreads.min(recs.len()).max(1);
            if nt == 1 {
                let mut buf = String::with_capacity(4096);
                let mut scratch = GsnapScratch::default();
                for r in &recs {
                    buf.clear();
                    let h = align_single_read_buf(&idx, &r.seq, &cfg, &mut scratch);
                    format_gsnap_se_sam(&mut buf, &idx, r, &h);
                    out.write_all(buf.as_bytes()).map_err(|e| e.to_string())?;
                }
                return Ok(());
            }
            let chunk_sz = recs.len().div_ceil(nt);
            let mut results = vec![String::new(); nt];
            std::thread::scope(|s| {
                let idx_ref = &idx;
                let cfg_ref = &cfg;
                for (slice, dst) in recs.chunks(chunk_sz).zip(results.iter_mut()) {
                    s.spawn(move || {
                        let mut local = String::with_capacity(slice.len() * 180);
                        let mut scratch = GsnapScratch::default();
                        for r in slice {
                            let h = align_single_read_buf(idx_ref, &r.seq, cfg_ref, &mut scratch);
                            format_gsnap_se_sam(&mut local, idx_ref, r, &h);
                        }
                        *dst = local;
                    });
                }
            });
            for chunk_out in results {
                out.write_all(chunk_out.as_bytes()).map_err(|e| e.to_string())?;
            }
            Ok(())
        };

        if inputs.is_empty() {
            let stdin = io::stdin();
            let mut reader = SeqReader::new(stdin.lock());
            loop {
                let recs = reader.read_chunk(chunk_cap).map_err(|e| e.to_string())?;
                if recs.is_empty() {
                    break;
                }
                process_se(recs, &mut out)?;
            }
        } else {
            let f = File::open(&inputs[0]).map_err(|e| format!("open {}: {e}", inputs[0].display()))?;
            let mut reader = SeqReader::new(f);
            loop {
                let recs = reader.read_chunk(chunk_cap).map_err(|e| e.to_string())?;
                if recs.is_empty() {
                    break;
                }
                process_se(recs, &mut out)?;
            }
        }
    }

    out.flush().map_err(|e| e.to_string())?;
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (mode, start) = detect_mode(&args);
    let rest = &args[start..];
    let res = match mode {
        Mode::Build => run_build(rest),
        Mode::Gmap => run_gmap(rest),
        Mode::Gsnap => run_gsnap(rest),
    };
    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::align_gmap::align_cdna;
    use crate::align_gsnap::align_single_read;
    use crate::ffi::{count_mismatches, prefix_matches, suffix_matches};

    #[test]
    fn simd_kernels_match_scalar() {
        let a = b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTNACT";
        let b = b"ACGTACGTACGTACCTACGTACGTACGTACGTACGTACGTACGTAGGTACGTACGTACGTACGTACGTACGTACGTAACT";
        simd_init(SIMD_SCALAR);
        let mm_s = count_mismatches(a, b);
        let mut p_s = vec![0u32; a.len() + 1];
        let mut s_s = vec![0u32; a.len() + 1];
        prefix_matches(a, b, &mut p_s);
        suffix_matches(a, b, &mut s_s);

        simd_init(SIMD_AVX2);
        assert_eq!(count_mismatches(a, b), mm_s);
        let mut p_a = vec![0u32; a.len() + 1];
        let mut s_a = vec![0u32; a.len() + 1];
        prefix_matches(a, b, &mut p_a);
        suffix_matches(a, b, &mut s_a);
        assert_eq!(p_a, p_s);
        assert_eq!(s_a, s_s);

        // Verify exact mismatch count (2 substitutions + 1 N)
        assert_eq!(mm_s, 3);
    }

    #[test]
    fn gmap_and_gsnap_find_exact_gt_ag_splice() {
        let exon1 = b"ATGGCTAGCTGACTGACTGACTGACTGACTGACTGACTGACTGACTGACT"; // 50 bp
        let intron = b"GTAAGTTACGTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAG"; // 97 bp GT..AG
        let exon2 = b"GCTAGCTGACTGACTGACTGACTGACTGACTGACTGACTGACTGACTAAA"; // 50 bp
        let flank = b"CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC"; // 50 bp

        let mut genome = Vec::new();
        genome.extend_from_slice(flank);
        genome.extend_from_slice(exon1);
        genome.extend_from_slice(intron);
        genome.extend_from_slice(exon2);
        genome.extend_from_slice(flank);

        let mut cdna = Vec::new();
        cdna.extend_from_slice(exon1);
        cdna.extend_from_slice(exon2);

        let work = std::env::temp_dir().join("gmap_fast_unit_test");
        let _ = std::fs::remove_dir_all(&work);
        std::fs::create_dir_all(&work).unwrap();
        let fa = work.join("ref.fa");
        std::fs::write(&fa, format!(">chr1\n{}\n", std::str::from_utf8(&genome).unwrap())).unwrap();

        let idx = GenomeIndex::build(&[fa], 12, 1).unwrap();
        simd_init(SIMD_AUTO);

        let rec = SeqRecord {
            name: "tx1".to_string(),
            seq: cdna.clone(),
            qual: Vec::new(),
        };
        let alns = align_cdna(&idx, &rec, &GmapConfig::default());
        assert!(!alns.is_empty(), "expected gmap alignment");
        assert_eq!(alns[0].exons.len(), 2, "expected 2 exons");
        assert_eq!(alns[0].exons[0].g_start, flank.len());
        assert_eq!(alns[0].exons[0].g_end, flank.len() + exon1.len());
        assert_eq!(alns[0].exons[1].g_start, flank.len() + exon1.len() + intron.len());
        assert_eq!(alns[0].xs_strand, '+');
        assert_eq!(alns[0].total_mismatches, 0);

        let mut pref = Vec::new();
        let mut suff = Vec::new();
        let gcfg = GsnapConfig {
            novel_splicing: true,
            ..Default::default()
        };
        let hits = align_single_read(&idx, &cdna, &gcfg, &mut pref, &mut suff);
        assert!(!hits.is_empty(), "expected gsnap spliced hit");
        assert_eq!(hits[0].n_splices, 1);
        assert_eq!(hits[0].splices[0], (exon1.len(), intron.len()));
        assert_eq!(hits[0].xs_strand, '+');
        assert_eq!(hits[0].mismatches, 0);

        let _ = std::fs::remove_dir_all(&work);
    }

    #[test]
    fn gsnap_find_double_intron_and_short_overhang() {
        let flank = b"CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC"; // 50 bp
        let exon1 = b"ATGCGTACGTACGTTAG"; // 17 bp
        let int1 = b"GTAAGTTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAG"; // 65 bp GT..AG
        let exon2 = b"GACTGACCTAGTCGATCGTAGCTGACTGACCTAGTCGATCGTAGCTGACTGACCTAGTCGATCGTA"; // 66 bp
        let int2 = b"GCAAGTCCAGTCCAGTCCAGTCCAGTCCAGTCCAGTCCAGTCCAGTCCAGTCCAGTCCAGTCCAG"; // 65 bp GC..AG
        let exon3 = b"CTAGCTTCGA"; // 10 bp short overhang!

        let mut genome = Vec::new();
        genome.extend_from_slice(flank);
        genome.extend_from_slice(exon1);
        genome.extend_from_slice(int1);
        genome.extend_from_slice(exon2);
        genome.extend_from_slice(int2);
        genome.extend_from_slice(exon3);
        genome.extend_from_slice(flank);

        let mut read = Vec::new();
        read.extend_from_slice(exon1);
        read.extend_from_slice(exon2);
        read.extend_from_slice(exon3);

        let work = std::env::temp_dir().join("gmap_fast_unit_test_2intron");
        let _ = std::fs::remove_dir_all(&work);
        std::fs::create_dir_all(&work).unwrap();
        let fa = work.join("ref.fa");
        std::fs::write(&fa, format!(">chr1\n{}\n", std::str::from_utf8(&genome).unwrap())).unwrap();

        let idx = GenomeIndex::build(&[fa], 12, 1).unwrap();
        simd_init(SIMD_AUTO);
        let mut pref = Vec::new();
        let mut suff = Vec::new();
        let gcfg = GsnapConfig {
            novel_splicing: true,
            ..Default::default()
        };
        let hits = align_single_read(&idx, &read, &gcfg, &mut pref, &mut suff);
        assert!(!hits.is_empty(), "expected 2-intron hit");
        assert_eq!(hits[0].n_splices, 2, "expected 2 splices, got {:?}", hits[0]);
        assert_eq!(hits[0].splices[0], (exon1.len(), int1.len()));
        assert_eq!(hits[0].splices[1], (exon1.len() + exon2.len(), int2.len()));
        assert_eq!(hits[0].mismatches, 0);
        assert_eq!(hits[0].xs_strand, '+');
        assert_eq!(
            hits[0].cigar(read.len()),
            format!("{}M{}N{}M{}N{}M", exon1.len(), int1.len(), exon2.len(), int2.len(), exon3.len())
        );

        let _ = std::fs::remove_dir_all(&work);
    }
}
