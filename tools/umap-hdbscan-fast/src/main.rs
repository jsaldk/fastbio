mod hdbscan;
mod io;
mod knn;
mod metric;
mod umap;

use crate::hdbscan::run_hdbscan;
use crate::io::load_matrix;
use crate::knn::exact_knn;
use crate::metric::{Metric, MetricSpace};
use crate::umap::run_umap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Algo {
    Knn,
    Umap,
    Hdbscan,
}

impl Algo {
    fn as_str(self) -> &'static str {
        match self {
            Algo::Knn => "knn",
            Algo::Umap => "umap",
            Algo::Hdbscan => "hdbscan",
        }
    }

    fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "knn" => Ok(Algo::Knn),
            "umap" => Ok(Algo::Umap),
            "hdbscan" => Ok(Algo::Hdbscan),
            other => Err(format!(
                "unsupported --algo '{other}' (expected knn, umap, or hdbscan)"
            )),
        }
    }
}

struct Cli {
    input: PathBuf,
    output: Option<PathBuf>,
    algo: Algo,
    metric: Metric,
    k: usize,
    min_samples: usize,
    min_cluster_size: usize,
    n_epochs: Option<usize>,
    seed: u64,
    threads: usize,
    json: bool,
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(1)
}

fn print_help() {
    println!(
        "\
umap-hdbscan-fast {VERSION}
Pure-CPU exact kNN, UMAP fuzzy graph + SGD 2D layout, and HDBSCAN clustering.

USAGE:
  umap-hdbscan-fast [OPTIONS] <input.{{csv,tsv,npy}}>

OPTIONS:
  --algo <knn|umap|hdbscan>   Algorithm to run (default: hdbscan)
  --metric <euclidean|cosine> Distance metric (default: euclidean)
  --k <N>                     Number of neighbors for kNN / UMAP (default: 15)
  --min-samples <N>           HDBSCAN core distance k (default: 5)
  --min-cluster-size <N>      HDBSCAN minimum cluster size (default: 5)
  --n-epochs <N>              UMAP SGD epochs (default: 500 for n<=10k, else 200)
  --seed <U64>                RNG seed for UMAP initialization and SGD (default: 42)
  --threads <N>               Worker threads (default: min(ncpus, 8), max 64)
  --out <FILE>                Write TSV/JSON output to FILE instead of stdout
  --json                      Emit structured JSON output
  -V, --version               Print version and exit
  -h, --help                  Print help and exit"
    );
}

fn parse_args() -> Result<Option<Cli>, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        return Err("missing input file (try --help)".to_string());
    }

    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut algo = Algo::Hdbscan;
    let mut metric = Metric::Euclidean;
    let mut k = 15usize;
    let mut min_samples = 5usize;
    let mut min_cluster_size = 5usize;
    let mut n_epochs: Option<usize> = None;
    let mut seed = 42u64;
    let mut threads = default_threads();
    let mut json = false;

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-h" | "--help" => {
                print_help();
                return Ok(None);
            }
            "-V" | "--version" => {
                println!("umap-hdbscan-fast {VERSION}");
                return Ok(None);
            }
            "--json" => {
                json = true;
            }
            "--algo" => {
                i += 1;
                let v = args.get(i).ok_or("--algo requires a value")?;
                algo = Algo::parse(v)?;
            }
            "--metric" => {
                i += 1;
                let v = args.get(i).ok_or("--metric requires a value")?;
                metric = Metric::parse(v)?;
            }
            "--k" => {
                i += 1;
                let v = args.get(i).ok_or("--k requires a value")?;
                k = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --k value '{v}'"))?;
            }
            "--min-samples" => {
                i += 1;
                let v = args.get(i).ok_or("--min-samples requires a value")?;
                min_samples = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --min-samples value '{v}'"))?;
            }
            "--min-cluster-size" => {
                i += 1;
                let v = args.get(i).ok_or("--min-cluster-size requires a value")?;
                min_cluster_size = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --min-cluster-size value '{v}'"))?;
            }
            "--n-epochs" => {
                i += 1;
                let v = args.get(i).ok_or("--n-epochs requires a value")?;
                n_epochs = Some(
                    v.parse::<usize>()
                        .map_err(|_| format!("invalid --n-epochs value '{v}'"))?,
                );
            }
            "--seed" => {
                i += 1;
                let v = args.get(i).ok_or("--seed requires a value")?;
                seed = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --seed value '{v}'"))?;
            }
            "--threads" => {
                i += 1;
                let v = args.get(i).ok_or("--threads requires a value")?;
                let parsed = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --threads value '{v}'"))?;
                if parsed == 0 || parsed > 64 {
                    return Err("--threads must be in 1..=64".to_string());
                }
                threads = parsed;
            }
            "--out" => {
                i += 1;
                let v = args.get(i).ok_or("--out requires a file path")?;
                output = Some(PathBuf::from(v));
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option '{other}' (try --help)"));
            }
            other => {
                if input.is_some() {
                    return Err(format!("unexpected extra positional argument '{other}'"));
                }
                input = Some(PathBuf::from(other));
            }
        }
        i += 1;
    }

    let input = input.ok_or("missing input file (try --help)")?;
    Ok(Some(Cli {
        input,
        output,
        algo,
        metric,
        k,
        min_samples,
        min_cluster_size,
        n_epochs,
        seed,
        threads,
        json,
    }))
}

fn open_writer(path: Option<&PathBuf>) -> Result<Box<dyn Write>, String> {
    match path {
        Some(p) => {
            let f = File::create(p).map_err(|e| format!("create {}: {e}", p.display()))?;
            Ok(Box::new(BufWriter::new(f)))
        }
        None => Ok(Box::new(BufWriter::new(std::io::stdout().lock()))),
    }
}

fn run() -> Result<(), String> {
    let Some(cli) = parse_args()? else {
        return Ok(());
    };

    let t_total = Instant::now();
    let matrix = load_matrix(&cli.input)?;
    let space = MetricSpace::new(&matrix, cli.metric);
    let mut out = open_writer(cli.output.as_ref())?;

    match cli.algo {
        Algo::Knn => {
            let t0 = Instant::now();
            let res = exact_knn(&space, cli.k, cli.threads)?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if cli.json {
                write!(
                    out,
                    "{{\"version\":\"{VERSION}\",\"algo\":\"knn\",\"metric\":\"{}\",\"simd\":\"{}\",\"n\":{},\"d\":{},\"k\":{},\"threads\":{},\"elapsed_ms\":{:.3},\"indices\":[",
                    cli.metric.as_str(),
                    space.simd_name(),
                    res.n,
                    matrix.cols,
                    res.k,
                    cli.threads,
                    elapsed_ms
                )
                .map_err(|e| format!("write error: {e}"))?;
                for i in 0..res.n {
                    if i > 0 {
                        write!(out, ",").map_err(|e| format!("write error: {e}"))?;
                    }
                    write!(out, "[").map_err(|e| format!("write error: {e}"))?;
                    for (j, &idx) in res.row_indices(i).iter().enumerate() {
                        if j > 0 {
                            write!(out, ",").map_err(|e| format!("write error: {e}"))?;
                        }
                        write!(out, "{idx}").map_err(|e| format!("write error: {e}"))?;
                    }
                    write!(out, "]").map_err(|e| format!("write error: {e}"))?;
                }
                write!(out, "],\"distances\":[").map_err(|e| format!("write error: {e}"))?;
                for i in 0..res.n {
                    if i > 0 {
                        write!(out, ",").map_err(|e| format!("write error: {e}"))?;
                    }
                    write!(out, "[").map_err(|e| format!("write error: {e}"))?;
                    for (j, &d) in res.row_distances(i).iter().enumerate() {
                        if j > 0 {
                            write!(out, ",").map_err(|e| format!("write error: {e}"))?;
                        }
                        write!(out, "{d:.7}").map_err(|e| format!("write error: {e}"))?;
                    }
                    write!(out, "]").map_err(|e| format!("write error: {e}"))?;
                }
                writeln!(out, "]}}").map_err(|e| format!("write error: {e}"))?;
            } else {
                writeln!(out, "row\trank\tneighbor\tdistance")
                    .map_err(|e| format!("write error: {e}"))?;
                for i in 0..res.n {
                    let idxs = res.row_indices(i);
                    let dists = res.row_distances(i);
                    for r in 0..res.k {
                        writeln!(out, "{i}\t{r}\t{}\t{:.7}", idxs[r], dists[r])
                            .map_err(|e| format!("write error: {e}"))?;
                    }
                }
            }
        }
        Algo::Umap => {
            let t0 = Instant::now();
            let knn = exact_knn(&space, cli.k, cli.threads)?;
            let knn_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = Instant::now();
            let res = run_umap(&knn, cli.seed, cli.n_epochs, cli.threads);
            let umap_ms = t1.elapsed().as_secs_f64() * 1000.0;
            let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
            if cli.json {
                write!(
                    out,
                    "{{\"version\":\"{VERSION}\",\"algo\":\"umap\",\"metric\":\"{}\",\"simd\":\"{}\",\"n\":{},\"d\":{},\"k\":{},\"seed\":{},\"epochs\":{},\"n_edges\":{},\"threads\":{},\"knn_ms\":{:.3},\"umap_ms\":{:.3},\"total_ms\":{:.3},\"embedding\":[",
                    cli.metric.as_str(),
                    space.simd_name(),
                    res.n,
                    matrix.cols,
                    knn.k,
                    cli.seed,
                    res.epochs,
                    res.n_edges,
                    cli.threads,
                    knn_ms,
                    umap_ms,
                    total_ms
                )
                .map_err(|e| format!("write error: {e}"))?;
                for (i, c) in res.coords.iter().enumerate() {
                    if i > 0 {
                        write!(out, ",").map_err(|e| format!("write error: {e}"))?;
                    }
                    write!(out, "[{:.6},{:.6}]", c[0], c[1])
                        .map_err(|e| format!("write error: {e}"))?;
                }
                writeln!(out, "]}}").map_err(|e| format!("write error: {e}"))?;
            } else {
                writeln!(out, "row\tx\ty").map_err(|e| format!("write error: {e}"))?;
                for (i, c) in res.coords.iter().enumerate() {
                    writeln!(out, "{i}\t{:.6}\t{:.6}", c[0], c[1])
                        .map_err(|e| format!("write error: {e}"))?;
                }
            }
        }
        Algo::Hdbscan => {
            let t0 = Instant::now();
            let res = run_hdbscan(&space, cli.min_samples, cli.min_cluster_size, cli.threads)?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if cli.json {
                write!(
                    out,
                    "{{\"version\":\"{VERSION}\",\"algo\":\"{}\",\"metric\":\"{}\",\"simd\":\"{}\",\"n\":{},\"d\":{},\"min_samples\":{},\"min_cluster_size\":{},\"threads\":{},\"n_clusters\":{},\"n_noise\":{},\"mst_total_weight\":{:.8},\"elapsed_ms\":{:.3},\"labels\":[",
                    cli.algo.as_str(),
                    cli.metric.as_str(),
                    space.simd_name(),
                    res.n,
                    matrix.cols,
                    cli.min_samples,
                    cli.min_cluster_size,
                    cli.threads,
                    res.n_clusters,
                    res.n_noise,
                    res.mst_total_weight,
                    elapsed_ms
                )
                .map_err(|e| format!("write error: {e}"))?;
                for (i, &l) in res.labels.iter().enumerate() {
                    if i > 0 {
                        write!(out, ",").map_err(|e| format!("write error: {e}"))?;
                    }
                    write!(out, "{l}").map_err(|e| format!("write error: {e}"))?;
                }
                write!(out, "],\"probabilities\":[").map_err(|e| format!("write error: {e}"))?;
                for (i, &p) in res.probabilities.iter().enumerate() {
                    if i > 0 {
                        write!(out, ",").map_err(|e| format!("write error: {e}"))?;
                    }
                    write!(out, "{p:.6}").map_err(|e| format!("write error: {e}"))?;
                }
                writeln!(out, "]}}").map_err(|e| format!("write error: {e}"))?;
            } else {
                writeln!(out, "row\tlabel\tprobability\tcore_distance")
                    .map_err(|e| format!("write error: {e}"))?;
                for i in 0..res.n {
                    writeln!(
                        out,
                        "{i}\t{}\t{:.6}\t{:.7}",
                        res.labels[i], res.probabilities[i], res.core_distances[i]
                    )
                    .map_err(|e| format!("write error: {e}"))?;
                }
            }
        }
    }

    out.flush().map_err(|e| format!("flush error: {e}"))?;
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("umap-hdbscan-fast: error: {err}");
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::Matrix;
    use crate::metric::{dot_scalar, sq_l2_scalar};

    fn make_blobs() -> Matrix {
        let mut data = Vec::new();
        let centers = [[0.0f32, 0.0], [10.0, 0.0], [0.0, 10.0]];
        let offsets = [
            [-0.10f32, -0.05],
            [0.08, -0.06],
            [-0.04, 0.09],
            [0.06, 0.07],
            [0.00, 0.00],
            [0.12, 0.02],
            [-0.09, 0.04],
            [0.03, -0.11],
        ];
        for c in centers {
            for o in offsets {
                data.push(c[0] + o[0]);
                data.push(c[1] + o[1]);
            }
        }
        // Two clear outliers.
        data.extend_from_slice(&[50.0, 50.0, -40.0, 35.0]);
        Matrix::from_vec(26, 2, data).unwrap()
    }

    #[test]
    fn exact_knn_tie_break_and_determinism() {
        // Points 1 and 2 are equidistant from point 0; index 1 must precede index 2.
        let mat = Matrix::from_vec(
            4,
            2,
            vec![0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 3.0, 0.0],
        )
        .unwrap();
        let space = MetricSpace::new(&mat, Metric::Euclidean);
        let r1 = exact_knn(&space, 3, 1).unwrap();
        let r8 = exact_knn(&space, 3, 8).unwrap();
        assert_eq!(r1.indices, r8.indices);
        assert_eq!(r1.distances, r8.distances);
        assert_eq!(r1.row_indices(0), &[1, 2, 3]);
        assert!((r1.row_distances(0)[0] - 1.0).abs() < 1e-6);
        assert!((r1.row_distances(0)[1] - 1.0).abs() < 1e-6);
        assert!((r1.row_distances(0)[2] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn simd_matches_scalar_metrics() {
        let a: Vec<f32> = (0..37).map(|i| (i as f32 * 0.37).sin()).collect();
        let b: Vec<f32> = (0..37).map(|i| (i as f32 * 0.53).cos()).collect();
        let mut data = a.clone();
        data.extend_from_slice(&b);
        let mat = Matrix::from_vec(2, 37, data).unwrap();

        let euc = MetricSpace::new(&mat, Metric::Euclidean);
        let expected_euc = sq_l2_scalar(&a, &b).sqrt();
        assert!((euc.distance(0, 1) - expected_euc).abs() < 1e-5);

        let cos = MetricSpace::new(&mat, Metric::Cosine);
        let expected_cos = 1.0 - dot_scalar(cos.row(0), cos.row(1));
        assert!((cos.distance(0, 1) - expected_cos).abs() < 1e-5);
    }

    #[test]
    fn cosine_zero_vector_handled() {
        let mat = Matrix::from_vec(3, 3, vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 0.0]).unwrap();
        let space = MetricSpace::new(&mat, Metric::Cosine);
        assert!((space.distance(0, 1) - 1.0).abs() < 1e-6);
        assert!((space.distance(1, 2) - 1.0).abs() < 1e-6);
        assert_eq!(space.distance(0, 0), 0.0);
    }

    #[test]
    fn nan_rejected_with_coords() {
        let mat = Matrix::from_vec(2, 2, vec![1.0, 2.0, f32::NAN, 4.0]).unwrap();
        let err = mat.validate_finite().unwrap_err();
        assert!(err.contains("row 1") && err.contains("col 0"), "got: {err}");
    }

    #[test]
    fn hdbscan_blobs_and_outliers_deterministic() {
        let mat = make_blobs();
        let space = MetricSpace::new(&mat, Metric::Euclidean);
        let r1 = run_hdbscan(&space, 4, 5, 1).unwrap();
        let r8 = run_hdbscan(&space, 4, 5, 8).unwrap();
        assert_eq!(r1.labels, r8.labels);
        assert_eq!(r1.probabilities, r8.probabilities);
        assert!((r1.mst_total_weight - r8.mst_total_weight).abs() < 1e-12);
        assert_eq!(r1.n_clusters, 3);
        assert_eq!(r1.n_noise, 2);
        assert_eq!(r1.labels[24], -1);
        assert_eq!(r1.labels[25], -1);
        assert_eq!(r1.probabilities[24], 0.0);
        assert_eq!(r1.probabilities[25], 0.0);
        for c in 0..3 {
            let lbl = r1.labels[c * 8];
            assert!(lbl >= 0);
            for k in 1..8 {
                assert_eq!(r1.labels[c * 8 + k], lbl);
            }
        }
    }

    #[test]
    fn umap_deterministic_and_finite() {
        let mat = make_blobs();
        let space = MetricSpace::new(&mat, Metric::Euclidean);
        let k1 = exact_knn(&space, 6, 1).unwrap();
        let k8 = exact_knn(&space, 6, 8).unwrap();
        let u1 = run_umap(&k1, 42, Some(100), 1);
        let u8 = run_umap(&k8, 42, Some(100), 1);
        assert_eq!(u1.n_edges, u8.n_edges);
        for i in 0..mat.rows {
            assert!(u1.coords[i][0].is_finite() && u1.coords[i][1].is_finite());
            assert_eq!(u1.coords[i][0].to_bits(), u8.coords[i][0].to_bits());
            assert_eq!(u1.coords[i][1].to_bits(), u8.coords[i][1].to_bits());
        }
    }

    #[test]
    fn hdbscan_parallel_prim_exact_match() {
        let n = 600usize;
        let d = 8usize;
        let mut data = Vec::with_capacity(n * d);
        let mut s = 0x1234_5678_9abc_def0u64;
        for i in 0..n {
            let center = (i % 3) as f32 * 8.0;
            for j in 0..d {
                s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^= z >> 31;
                let u = ((z >> 40) as f32) * (1.0 / (1u64 << 24) as f32) - 0.5;
                data.push((if j == 0 { center } else { 0.0 }) + u);
            }
        }
        let mat = Matrix::from_vec(n, d, data).unwrap();
        let space = MetricSpace::new(&mat, Metric::Euclidean);
        let r1 = run_hdbscan(&space, 5, 10, 1).unwrap();
        let r4 = run_hdbscan(&space, 5, 10, 4).unwrap();
        assert_eq!(r1.mst_total_weight.to_bits(), r4.mst_total_weight.to_bits());
        assert_eq!(r1.labels, r4.labels);
        assert_eq!(r1.probabilities, r4.probabilities);
    }
}
