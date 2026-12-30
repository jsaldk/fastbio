use clustalo_fast::seqio::{self, OutFmt};
use clustalo_fast::tree::TNode;
use clustalo_fast::{align, gpu, simd, Options};
use std::io::{Read, Write};
use std::process::exit;

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn usage() -> String {
    format!(
        "clustalo-fast {VERSION} - native reimplementation of Clustal Omega 1.2.4\n\n\
Usage: clustalo-fast -i <in.fa|-> [-o <out|->] [options]\n\n\
  -i, --in, --infile <file>         input sequences (FASTA; - for stdin)\n\
  -o, --out, --outfile <file>       output alignment (default stdout)\n\
  --outfmt <a2m=fa[sta]|clu[stal]|msf|phy[lip]|selex|st[ockholm]|vie[nna]>\n\
                                    output format (default fasta)\n\
  --residuenumber, --resno          in Clustal format print residue numbers\n\
  --wrap <n>                        residues per output line (fasta, clustal; default 60)\n\
  --output-order <input-order|tree-order>\n\
  --dealign                         remove gaps from the input before aligning\n\
  --full                            full distance matrix guide tree instead of mBed\n\
  --cluster-size <n>                mBed cluster size (default 100)\n\
  --guidetree-out <file>            write the guide tree (Newick)\n\
  --auto                            set options automatically (>=1000 seqs: mBed, iter 0)\n\
  --use-kimura                      accepted (only applies to aligned/iterated inputs)\n\
  --iter, --iterations <n>          combined iterations (only 0 supported)\n\
  --max-guidetree-iterations <n>    (only meaningful with --iter)\n\
  --max-hmm-iterations <n>          (only meaningful with --iter)\n\
  -t, --seqtype <Protein>           force sequence type (protein only)\n\
  --threads <n>                     worker threads (default: all available)\n\
  --device <auto|cuda|cpu>          compute device (default auto)\n\
  --force                           overwrite existing output files\n\
  -v, --verbose                     verbose output (repeat for more)\n\
  --info                            print build/runtime capabilities and exit\n\
  -h, --help / --version\n\n\
Clustal Omega: Sievers et al., Mol Syst Biol 7:539 (2011), doi:10.1038/msb.2011.75\n"
    )
}

fn die(msg: &str) -> ! {
    eprintln!("FATAL: {msg}");
    exit(1);
}

struct Cli {
    input: Option<String>,
    output: Option<String>,
    outfmt: OutFmt,
    wrap: i64,
    resno: bool,
    tree_order: bool,
    dealign: bool,
    full: bool,
    auto: bool,
    cluster_size: usize,
    guidetree_out: Option<String>,
    iter: i64,
    threads: Option<usize>,
    device: String,
    force: bool,
    verbose: u32,
    info: bool,
    maxnumseq: Option<usize>,
    maxseqlen: Option<usize>,
}

fn parse_args() -> Cli {
    let mut c = Cli {
        input: None,
        output: None,
        outfmt: OutFmt::Fasta,
        wrap: 60,
        resno: false,
        tree_order: false,
        dealign: false,
        full: false,
        auto: false,
        cluster_size: 100,
        guidetree_out: None,
        iter: 0,
        threads: None,
        device: "auto".into(),
        force: false,
        verbose: 0,
        info: false,
        maxnumseq: None,
        maxseqlen: None,
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].clone();
        let (key, inline): (String, Option<String>) = if a.starts_with("--") {
            match a.split_once('=') {
                Some((k, v)) => (k.to_string(), Some(v.to_string())),
                None => (a.clone(), None),
            }
        } else if a.starts_with('-')
            && a.len() > 2
            && !a.starts_with("--")
            && matches!(&a[..2], "-i" | "-o" | "-t" | "-l")
        {
            (a[..2].to_string(), Some(a[2..].to_string()))
        } else {
            (a.clone(), None)
        };
        let mut val = |name: &str| -> String {
            if let Some(v) = inline.clone() {
                return v;
            }
            i += 1;
            match args.get(i) {
                Some(v) => v.clone(),
                None => die(&format!("option {name} needs a value")),
            }
        };
        let num = |s: String, name: &str| -> i64 {
            s.trim()
                .parse::<i64>()
                .unwrap_or_else(|_| die(&format!("option {name}: '{s}' is not an integer")))
        };
        match key.as_str() {
            "-i" | "--in" | "--infile" => c.input = Some(val(&key)),
            "-o" | "--out" | "--outfile" => c.output = Some(val(&key)),
            "--outfmt" => {
                let v = val(&key);
                c.outfmt = OutFmt::parse(&v)
                    .unwrap_or_else(|| die(&format!("unknown output format '{v}'")));
            }
            "--wrap" => c.wrap = num(val(&key), &key),
            "--residuenumber" | "--resno" => c.resno = true,
            "--output-order" => match val(&key).as_str() {
                "input-order" => c.tree_order = false,
                "tree-order" => c.tree_order = true,
                o => die(&format!("unknown output order '{o}'")),
            },
            "--dealign" => c.dealign = true,
            "--full" => c.full = true,
            "--full-iter" => {}
            "--auto" => c.auto = true,
            "--use-kimura" => {}
            "--cluster-size" => {
                let v = num(val(&key), &key);
                if v < 1 {
                    die("--cluster-size must be >= 1");
                }
                c.cluster_size = v as usize
            }
            "--guidetree-out" => c.guidetree_out = Some(val(&key)),
            "--iter" | "--iterations" => c.iter = num(val(&key), &key),
            "--max-guidetree-iterations" | "--max-hmm-iterations" => {
                let _ = num(val(&key), &key);
            }
            "-t" | "--seqtype" => {
                let v = val(&key);
                if !v.eq_ignore_ascii_case("protein") {
                    die(&format!(
                        "sequence type '{v}' is not supported by clustalo-fast (protein only)"
                    ));
                }
            }
            "--infmt" => {
                let v = val(&key);
                if !matches!(
                    v.to_ascii_lowercase().as_str(),
                    "a2m" | "fa" | "fasta" | "vie" | "vienna"
                ) {
                    die(&format!(
                        "input format '{v}' is not implemented in clustalo-fast (FASTA only)"
                    ));
                }
            }
            "--threads" => {
                let v = num(val(&key), &key);
                if v < 1 {
                    die("--threads must be >= 1");
                }
                c.threads = Some(v as usize)
            }
            "--maxnumseq" => c.maxnumseq = Some(num(val(&key), &key).max(0) as usize),
            "--maxseqlen" => c.maxseqlen = Some(num(val(&key), &key).max(0) as usize),
            "--device" => {
                let v = val(&key);
                if !matches!(v.as_str(), "auto" | "cuda" | "cpu") {
                    die(&format!("--device must be auto, cuda or cpu (got '{v}')"));
                }
                c.device = v
            }
            "--force" => c.force = true,
            "-v" | "--verbose" => c.verbose += 1,
            "-vv" => c.verbose += 2,
            "-vvv" => c.verbose += 3,
            "--info" => c.info = true,
            "-h" | "--help" => {
                print!("{}", usage());
                exit(0)
            }
            "--version" => {
                println!("1.2.4 (clustalo-fast {VERSION})");
                exit(0)
            }
            "-l" | "--log" => {
                let _ = val(&key);
            }
            _ => die(&format!("unknown option '{a}' (see --help)")),
        }
        i += 1;
    }
    c
}

fn main() {
    let cli = parse_args();
    if let Some(t) = cli.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build_global()
            .unwrap_or_else(|e| die(&format!("thread pool: {e}")));
    }
    let device = match cli.device.as_str() {
        "cuda" => gpu::Device::Cuda,
        "cpu" => gpu::Device::Cpu,
        _ => gpu::Device::Auto,
    };
    let gpu_ctx = gpu::GpuCtx::new(device, cli.verbose > 0);
    if cli.info {
        println!("clustalo-fast {VERSION}");
        println!("cpu_simd: {:?}", simd::level());
        println!("threads: {}", rayon::current_num_threads());
        match gpu_ctx.describe() {
            Some(d) => println!("gpu: {d}"),
            None => println!("gpu: none (CPU path)"),
        }
        exit(0);
    }
    if device == gpu::Device::Cuda {
        gpu_ctx.describe();
    }
    if !cli.auto && cli.iter != 0 {
        die("--iter > 0 (HMM/guide-tree iteration) is not implemented in clustalo-fast");
    }
    let input = cli
        .input
        .clone()
        .unwrap_or_else(|| die("no input file given (-i); see --help"));
    let data = if input == "-" {
        let mut v = Vec::new();
        std::io::stdin()
            .read_to_end(&mut v)
            .unwrap_or_else(|e| die(&format!("reading stdin: {e}")));
        v
    } else {
        std::fs::read(&input).unwrap_or_else(|e| die(&format!("cannot read '{input}': {e}")))
    };
    let mut recs = seqio::parse_fasta(&data).unwrap_or_else(|e| die(&format!("{input}: {e}")));
    drop(data);
    if let Some(m) = cli.maxnumseq {
        if recs.len() > m {
            die(&format!("Maximum number of sequences (={m}) exceeded"));
        }
    }
    if let Some(m) = cli.maxseqlen {
        if let Some(r) = recs.iter().find(|r| r.seq.len() > m) {
            die(&format!("Sequence '{}' has {} residues and is therefore longer than allowed (max. sequence length is {m})", r.name, r.seq.len()));
        }
    }
    for path in [cli.output.as_ref(), cli.guidetree_out.as_ref()]
        .into_iter()
        .flatten()
    {
        if path != "-" && !cli.force && std::path::Path::new(path).exists() {
            die(&format!("Cowardly refusing to overwrite already existing file '{path}'. Use --force to force overwriting."));
        }
    }
    if cli.verbose > 0 {
        eprintln!(
            "Read {} sequences from {}; threads {}; simd {:?}; device {:?}",
            recs.len(),
            input,
            rayon::current_num_threads(),
            simd::level(),
            device
        );
    }
    let (use_mbed, eff_iter) = if cli.auto {
        (true, if recs.len() >= 1000 { 0 } else { 1 })
    } else {
        (!cli.full, cli.iter)
    };
    if eff_iter != 0 {
        die("--auto with < 1000 sequences enables --iter 1 (HMM/guide-tree iteration), which is not implemented in clustalo-fast");
    }
    let opts = Options {
        dealign: cli.dealign,
        use_mbed,
        cluster_size: cli.cluster_size,
        verbose: cli.verbose,
    };
    let mut res = align(
        &recs,
        &opts,
        if device == gpu::Device::Cpu {
            None
        } else {
            Some(&gpu_ctx)
        },
    )
    .unwrap_or_else(|e| die(&e));
    if cli.verbose > 0 {
        if let Some(v) = gpu_ctx.peak_vram() {
            eprintln!("cuda: peak device memory {:.1} MiB", v as f64 / 1048576.0);
        }
    }
    // Release raw input sequences now that alignment is complete.
    for r in &mut recs {
        r.seq = Vec::new();
    }
    // upstream computes no tree (and writes no file) for two sequences
    if let Some(p) = cli.guidetree_out.as_ref().filter(|_| recs.len() > 2) {
        let names: Vec<String> = recs.iter().map(|r| r.name.clone()).collect();
        std::fs::write(p, res.tree.newick(&names))
            .unwrap_or_else(|e| die(&format!("writing '{p}': {e}")));
    }
    // TraverseTree: sequences in depth-first leaf order of the guide tree (input order for a pair)
    let (orecs, orows): (Vec<seqio::Record>, Vec<Vec<u8>>) = if cli.tree_order && recs.len() > 2 {
        let order: Vec<usize> = res
            .tree
            .postorder()
            .into_iter()
            .filter_map(|n| match res.tree.nodes[n] {
                TNode::Leaf(id) => Some(id),
                TNode::Inner(..) => None,
            })
            .collect();
        drop(res.tree);
        let mut rec_slots: Vec<Option<seqio::Record>> = recs.into_iter().map(Some).collect();
        let mut row_slots: Vec<Option<Vec<u8>>> = res.rows.into_iter().map(Some).collect();
        let mut orecs = Vec::with_capacity(order.len());
        let mut orows = Vec::with_capacity(order.len());
        for k in order {
            orecs.push(rec_slots[k].take().unwrap());
            orows.push(row_slots[k].take().unwrap());
        }
        (orecs, orows)
    } else {
        drop(res.tree);
        (recs, res.rows)
    };
    match cli.output.as_deref() {
        None | Some("-") => {
            let so = std::io::stdout();
            let mut bw = std::io::BufWriter::with_capacity(256 * 1024, so.lock());
            seqio::write_alignment(&mut bw, cli.outfmt, &orecs, &orows, cli.wrap, cli.resno)
                .unwrap_or_else(|e| die(&format!("writing stdout: {e}")));
            bw.flush()
                .unwrap_or_else(|e| die(&format!("flushing stdout: {e}")));
        }
        Some(p) => {
            let f = std::fs::File::create(p)
                .unwrap_or_else(|e| die(&format!("writing '{p}': {e}")));
            let mut bw = std::io::BufWriter::with_capacity(256 * 1024, f);
            seqio::write_alignment(&mut bw, cli.outfmt, &orecs, &orows, cli.wrap, cli.resno)
                .unwrap_or_else(|e| die(&format!("writing '{p}': {e}")));
            bw.flush()
                .unwrap_or_else(|e| die(&format!("flushing '{p}': {e}")));
        }
    }
}
