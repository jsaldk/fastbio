use std::io::Write;
use std::process::ExitCode;

use emboss_align_fast::align::aj_round_float;
use emboss_align_fast::cfmt::{emboss_real, rundate};
use emboss_align_fast::cli::{self, Options};
use emboss_align_fast::engine::{AlignParams, Device, Engine, WindowBuf};
use emboss_align_fast::matrix::Matrix;
use emboss_align_fast::report::{self, Program, ReportCtx};
use emboss_align_fast::seqio::{self, FastaReader, Seq, SeqType};
use emboss_align_fast::simd::Isa;

const CHUNK: usize = 16384;
const STREAM_WINDOW_SEQS: usize = 1024;
const STREAM_WINDOW_BYTES: usize = 1 << 20;

fn program_from(name: &str) -> Option<Program> {
    let base = name.rsplit('/').next().unwrap_or(name);
    let base = base.strip_suffix("-fast").or_else(|| base.strip_suffix("_fast")).unwrap_or(base);
    match base {
        "needle" => Some(Program::Needle),
        "water" => Some(Program::Water),
        _ => None,
    }
}

fn info() -> String {
    let gpu = match emboss_align_fast::gpu::Gpu::open() {
        Ok(g) => g.describe(),
        Err(e) => format!("unavailable ({})", e),
    };
    format!(
        "emboss-align-fast {}\nreplaces: EMBOSS 6.6.0.0 needle, water\ncpu simd: {} ({} lanes)\nthreads: {}\ncuda: {}\nbuiltin matrices: {}\n",
        env!("CARGO_PKG_VERSION"),
        Isa::detect().name(),
        Isa::detect().lanes(),
        default_threads(),
        gpu,
        Matrix::builtin_names().len()
    )
}

fn default_threads() -> usize {
    if let Some(n) = std::env::var("EAF_THREADS").ok().and_then(|v| v.parse::<usize>().ok()) {
        return n.max(1);
    }
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().collect();
    let (program, rest) = match program_from(&argv[0]) {
        Some(p) => (p, &argv[1..]),
        None => match argv.get(1).and_then(|a| program_from(a)) {
            Some(p) => (p, &argv[2..]),
            None => {
                if argv.iter().any(|a| a == "--info") {
                    print!("{}", info());
                    return ExitCode::SUCCESS;
                }
                eprintln!("usage: emboss-align-fast needle|water [EMBOSS qualifiers] [--device auto|cuda|cpu] [--threads N]\n       (or invoke through a symlink named needle / water)");
                return ExitCode::from(1);
            }
        },
    };
    let opts = match cli::parse(program, rest) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("{}", e);
            return ExitCode::from(1);
        }
    };
    if opts.info {
        print!("{}", info());
        return ExitCode::SUCCESS;
    }
    if opts.help {
        print!("{}", cli::usage(program));
        return ExitCode::SUCCESS;
    }
    if opts.version {
        println!("EMBOSS:6.6.0.0");
        return ExitCode::SUCCESS;
    }
    match run(opts) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{}", e);
            ExitCode::from(1)
        }
    }
}

fn run(o: Options) -> Result<(), String> {
    if !o.auto {
        let doc = match o.program {
            Program::Needle => "Needleman-Wunsch global alignment of two sequences",
            Program::Water => "Smith-Waterman local alignment of sequences",
        };
        eprintln!("{}", doc);
    }
    let apath = o.asequence.clone().ok_or("Error: asequence is required")?;
    let bpath = o.bsequence.clone().ok_or("Error: bsequence is required")?;
    let mut counter = 0u32;
    let a_all = seqio::read_fasta(&apath, &mut counter)?;
    let a_list: Vec<Seq> = if o.mvn { a_all } else { vec![a_all.into_iter().next().unwrap()] };
    for s in &a_list {
        if s.seq.is_empty() {
            return Err(format!("Error: Sequence '{}' is empty", s.name));
        }
    }
    let a_protein = match o.a_protein {
        Some(p) => p,
        None => !seqio::looks_nucleotide(&a_list[0].seq),
    };
    let btype = match o.b_protein {
        Some(true) => SeqType::Protein,
        Some(false) => SeqType::Nucleotide,
        None => {
            if a_protein {
                SeqType::Protein
            } else {
                SeqType::Nucleotide
            }
        }
    };

    let mname = o.datafile.clone().unwrap_or_else(|| if a_protein { "EBLOSUM62".into() } else { "EDNAFULL".into() });
    let matrix = Matrix::load(&mname)?;

    let gapopen = aj_round_float(o.gapopen, 8);
    let gapextend = aj_round_float(o.gapextend, 8);
    let params = AlignParams {
        program: o.program,
        gapopen,
        gapextend,
        endopen: o.endopen,
        endextend: o.endextend,
        endweight: o.endweight,
    };
    let device = match o.device.as_str() {
        "cuda" => Device::Cuda,
        "cpu" => Device::Cpu,
        _ => Device::Auto,
    };
    let threads = o.threads.unwrap_or_else(default_threads);
    let engine = Engine::new(&matrix, params, threads, device)?;

    let bfile_bytes = std::fs::metadata(&bpath).map(|m| m.len()).unwrap_or(0);
    let est_cells = (a_list[0].seq.len() as u64).saturating_mul(bfile_bytes);
    let use_stream_cpu = !o.mvn && !engine.has_gpu_for(est_cells);

    let ctx = ReportCtx {
        program: o.program,
        matrix: &matrix,
        gap_penalty: emboss_real(gapopen),
        extend_penalty: emboss_real(gapextend),
        brief: o.brief,
        format: o.format,
        width: o.width,
    };

    let make_out = |a_first: &Seq| -> Result<(String, Box<dyn Write + Send>), String> {
        if o.stdout || o.outfile.as_deref() == Some("stdout") {
            Ok(("stdout".into(), Box::new(std::io::BufWriter::with_capacity(1 << 20, std::io::stdout()))))
        } else {
            let name = o
                .outfile
                .clone()
                .unwrap_or_else(|| format!("{}.{}", a_first.name.to_ascii_lowercase(), o.program.name()));
            let f = std::fs::File::create(&name).map_err(|e| format!("Error: Unable to create '{}': {}", name, e))?;
            Ok((name, Box::new(std::io::BufWriter::with_capacity(1 << 20, f))))
        }
    };

    if use_stream_cpu {
        let mut reader = FastaReader::open(&bpath)?;
        let mut first_win = WindowBuf::default();
        let n0 = first_win.fill_from_reader(
            &mut reader, &bpath, btype, &matrix, &mut counter, STREAM_WINDOW_SEQS, STREAM_WINDOW_BYTES,
        )?;
        if n0 == 0 {
            return Err(format!("Unable to read sequence '{}'", bpath));
        }
        let (report_file, out) = make_out(&a_list[0])?;
        let header = report::global_header(o.program, &o.echo, o.format, &report_file, &rundate());
        let acodes: Vec<u8> = a_list[0].seq.iter().map(|&c| matrix.code(c)).collect();
        engine.stream_format_cpu(&a_list[0], &acodes, &ctx, &header, out, first_win, |w| {
            w.fill_from_reader(&mut reader, &bpath, btype, &matrix, &mut counter, STREAM_WINDOW_SEQS, STREAM_WINDOW_BYTES)
        })?;
    } else {
        let bs = seqio::read_fasta(&bpath, &mut counter)?;
        for b in &bs {
            seqio::check_type(b, btype).map_err(|e| format!("Error: {}\nError: Unable to read sequence '{}'", e, bpath))?;
            if b.seq.is_empty() {
                return Err(format!("Error: Sequence '{}' is empty", b.name));
            }
        }
        let (report_file, mut out) = make_out(&a_list[0])?;
        let header = report::global_header(o.program, &o.echo, o.format, &report_file, &rundate());
        let werr = |e: std::io::Error| format!("Error: write failed: {}", e);
        let mut wrote_header = false;
        let bcodes: Vec<Vec<u8>> = bs.iter().map(|b| b.seq.iter().map(|&c| matrix.code(c)).collect()).collect();

        for a in &a_list {
            let acodes: Vec<u8> = a.seq.iter().map(|&c| matrix.code(c)).collect();
            for start in (0..bs.len()).step_by(CHUNK) {
                let end = (start + CHUNK).min(bs.len());
                let refs: Vec<&[u8]> = bcodes[start..end].iter().map(|v| v.as_slice()).collect();
                let t0 = std::time::Instant::now();
                let alns = engine.align_many(&acodes, &refs);
                let t1 = std::time::Instant::now();
                let blocks = format_parallel(&ctx, a, &bs[start..end], &alns, threads);
                emboss_align_fast::engine::prof_add(2, (t1 - t0).as_nanos() as u64);
                emboss_align_fast::engine::prof_add(3, t1.elapsed().as_nanos() as u64);
                if !wrote_header && !blocks.is_empty() {
                    out.write_all(header.as_bytes()).map_err(werr)?;
                    wrote_header = true;
                }
                for blk in blocks {
                    out.write_all(&blk).map_err(werr)?;
                }
            }
        }
        out.write_all(report::global_tail().as_bytes()).map_err(werr)?;
        out.flush().map_err(werr)?;
    }
    if std::env::var("EAF_PROFILE").is_ok() {
        let g = |i: usize| emboss_align_fast::engine::PROF[i].load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9;
        eprintln!("profile: dp(cpu-sum) {:.3}s traceback(cpu-sum) {:.3}s align(wall) {:.3}s format(cpu/wall) {:.3}s", g(0), g(1), g(2), g(3));
    }
    Ok(())
}

fn format_parallel(
    ctx: &ReportCtx,
    a: &Seq,
    bs: &[Seq],
    alns: &[emboss_align_fast::align::Aln],
    threads: usize,
) -> Vec<Vec<u8>> {
    let n = bs.len();
    let nt = threads.min(n.div_ceil(64)).max(1);
    let per = n.div_ceil(nt);
    let mut parts: Vec<Vec<u8>> = vec![Vec::new(); nt];
    std::thread::scope(|sc| {
        for (t, part) in parts.iter_mut().enumerate() {
            let lo = t * per;
            let hi = ((t + 1) * per).min(n);
            sc.spawn(move || {
                let mut rsc = report::ReportScratch::default();
                for k in lo..hi {
                    report::write_alignment_into(part, ctx, &a.name, &bs[k].name, &a.seq, &bs[k].seq, &alns[k], &mut rsc);
                }
            });
        }
    });
    parts
}
