//! Runs the exhaustive ungapped prefilter on two FASTA files and writes
//! `query_key target_key score diag` lines (keys = 0-based FASTA order).
//! usage: ungapped_tool <query.fasta> <target.fasta|same> <out.tsv> [--device auto|cpu|gpu] [--threads N] [--max-seqs N] [--shuffle 1]
//! --shuffle 1 renumbers both databases like upstream createdb (default --shuffle 1).
use mmseqs_fast::params::Params;
use mmseqs_fast::seqdb::SeqDb;
use mmseqs_fast::ungapped;
use std::io::Write;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: {} <query.fasta> <target.fasta|same> <out.tsv> [--device D] [--threads N] [--max-seqs N]", a[0]);
        std::process::exit(2);
    }
    let mut p = Params::default();
    let mut shuffle = false;
    let mut i = 4;
    while i < a.len() {
        let v = a.get(i + 1).unwrap_or_else(|| panic!("missing value for {}", a[i]));
        match a[i].as_str() {
            "--device" => p.device = v.clone(),
            "--threads" => p.threads = v.parse().expect("--threads"),
            "--max-seqs" => p.max_seqs = v.parse().expect("--max-seqs"),
            "--min-ungapped-score" => p.min_ungapped_score = v.parse().expect("--min-ungapped-score"),
            "--shuffle" => shuffle = v == "1",
            o => panic!("unknown option {o}"),
        }
        i += 2;
    }
    let m = ungapped::prefilter_matrix();
    let t0 = std::time::Instant::now();
    let q = SeqDb::read_fasta(&a[1], &m).unwrap_or_else(|e| panic!("{e}"));
    let q = if shuffle { q.createdb_shuffled() } else { q };
    let same = a[2] == "same";
    let t = if same { None } else { Some(SeqDb::read_fasta(&a[2], &m).unwrap_or_else(|e| panic!("{e}"))) };
    let t = t.map(|t| if shuffle { t.createdb_shuffled() } else { t });
    let t = t.as_ref().unwrap_or(&q);
    let t1 = std::time::Instant::now();
    let res = ungapped::ungapped_prefilter(&q, t, &p, same);
    let secs = t1.elapsed().as_secs_f64();
    let cells = q.total_residues() as f64 * t.total_residues() as f64;
    eprintln!(
        "read {:.2}s prefilter {:.3}s cells {:.3e} -> {:.3} TCUPS (device {}, isa {:?})",
        (t1 - t0).as_secs_f64(),
        secs,
        cells,
        cells / secs / 1e12,
        p.device,
        ungapped::detect_isa()
    );
    if let Some(info) = mmseqs_fast::gpu::gpu_available() {
        let ks = mmseqs_fast::gpu::last_kernel_seconds();
        eprintln!("gpu {} cc {}.{} sms {} shim {} driver {}; scoring kernels {:.3}s -> {:.3} TCUPS", info.name, info.cc_major, info.cc_minor, info.sms, info.flavor, info.driver_version, ks, if ks > 0.0 { cells / ks / 1e12 } else { 0.0 });
    } else {
        eprintln!("no gpu: {}", mmseqs_fast::gpu::gpu_unavailable_reason().unwrap_or_default());
    }
    let mut out = std::io::BufWriter::new(std::fs::File::create(&a[3]).expect("create output"));
    for (qi, hits) in res.iter().enumerate() {
        for h in hits {
            writeln!(out, "{}\t{}\t{}\t{}", qi, h.target, h.score, h.diag).unwrap();
        }
    }
}

