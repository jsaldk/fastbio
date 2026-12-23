//! Alignment parity against an upstream easy-search reference kit.
//! usage: aln_parity <query.fasta> <target.fasta> <upstream_dbs_dir> <out_dir> [--threads N] [--scalar 1]
//! <upstream_dbs_dir> holds the upstream `result` DB and `search_tmp/latest/pref_0`. Feeds the
//! upstream prefilter to `align_all` (easy-search defaults and `-a`), writes our result DB entries,
//! `res.m8`, `full.m8`, `full_cigar.m8` into <out_dir>, and compares the result DB per query.
use mmseqs_fast::align::{self, AlignOpts};
use mmseqs_fast::matrix::SubMatrix;
use mmseqs_fast::params::Params;
use mmseqs_fast::prefilter::PrefHit;
use mmseqs_fast::seqdb::SeqDb;
use std::time::Instant;

const FULL: &str = "query,target,fident,pident,nident,alnlen,mismatch,gapopen,qstart,qend,qlen,tstart,tend,tlen,evalue,bits,raw,qcov,tcov";
const CIGAR: &str = "query,target,fident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits,raw,cigar";

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        eprintln!("usage: {} <query.fasta> <target.fasta> <upstream_dbs_dir> <out_dir> [--threads N] [--scalar 1]", a[0]);
        std::process::exit(2);
    }
    let mut p = Params::easy_search();
    let mut o = AlignOpts::default();
    let mut i = 5;
    while i < a.len() {
        let v = &a[i + 1];
        match a[i].as_str() {
            "--threads" => p.threads = v.parse().unwrap(),
            "--scalar" => o.force_scalar = v == "1",
            x => panic!("unknown option {x}"),
        }
        i += 2;
    }
    let m = SubMatrix::blosum62(2.0, 0.0);
    let q = SeqDb::read_fasta(&a[1], &m).unwrap().createdb_shuffled();
    let t = SeqDb::read_fasta(&a[2], &m).unwrap().createdb_shuffled();
    let dbs = &a[3];
    let out = &a[4];
    std::fs::create_dir_all(out).unwrap();
    let raw = mmseqs_fast::mmdb::read_raw(&format!("{dbs}/search_tmp/latest/pref_0")).unwrap();
    let mut pref: Vec<Vec<PrefHit>> = vec![Vec::new(); q.n()];
    for k in 0..raw.index.len() {
        let key = raw.index[k].0 as usize;
        for line in std::str::from_utf8(raw.entry(k)).unwrap().lines() {
            let f: Vec<i32> = line.split('\t').map(|x| x.parse().unwrap()).collect();
            pref[key].push(PrefHit { target: f[0] as u32, score: f[1], diag: f[2] });
        }
    }
    let t0 = Instant::now();
    let res = align::align_all_opts(&q, &t, &pref, &p, false, &o);
    let el = t0.elapsed().as_secs_f64();
    let nhits: usize = res.iter().map(|v| v.len()).sum();
    let npairs: usize = pref.iter().map(|v| v.len()).sum();
    println!("align_all: {npairs} pairs -> {nhits} hits in {el:.3}s (threads {}, scalar {})", p.threads, o.force_scalar);

    compare_db(&format!("{dbs}/result"), &q, &res, "result DB");
    let write = |name: &str, res: &[Vec<align::AlnHit>], fmt: Option<&str>| {
        let mut pp = p.clone();
        pp.format_output = fmt.map(|s| s.to_string());
        let mut w = std::io::BufWriter::new(std::fs::File::create(format!("{out}/{name}")).unwrap());
        align::write_m8(&mut w, &q, &t, res, &pp).unwrap();
    };
    write("res.m8", &res, None);
    write("full.m8", &res, Some(FULL));
    let mut pa = p.clone();
    pa.add_backtrace = true;
    let t1 = Instant::now();
    let resa = align::align_all_opts(&q, &t, &pref, &pa, false, &o);
    println!("align_all -a: {:.3}s", t1.elapsed().as_secs_f64());
    write("full_cigar.m8", &resa, Some(CIGAR));
    compare_db(&format!("{dbs}/result_a"), &q, &resa, "result_a DB (-a)");
}

fn compare_db(path: &str, q: &SeqDb, res: &[Vec<align::AlnHit>], label: &str) {
    let up = mmseqs_fast::mmdb::read_raw(path).unwrap();
    let mut up_entries: Vec<Vec<u8>> = vec![Vec::new(); q.n()];
    for k in 0..up.index.len() {
        up_entries[up.index[k].0 as usize] = up.entry(k).to_vec();
    }
    let (mut same, mut diff, mut lines_up, mut lines_same) = (0, 0, 0usize, 0usize);
    let mut shown = 0;
    for qi in 0..q.n() {
        let mut buf = Vec::new();
        for h in &res[qi] {
            align::write_result_line(&mut buf, h, h.target);
        }
        let ul: Vec<&[u8]> = up_entries[qi].split(|&c| c == b'\n').filter(|l| !l.is_empty()).collect();
        let ol: Vec<&[u8]> = buf.split(|&c| c == b'\n').filter(|l| !l.is_empty()).collect();
        lines_up += ul.len();
        let us: std::collections::HashSet<&[u8]> = ul.iter().copied().collect();
        lines_same += ol.iter().filter(|l| us.contains(*l)).count();
        if buf == up_entries[qi] {
            same += 1;
        } else {
            diff += 1;
            if shown < 3 {
                shown += 1;
                eprintln!("{label} query {} ({}):\n up:\n{}\n ours:\n{}", qi, q.id(qi), String::from_utf8_lossy(&up_entries[qi]), String::from_utf8_lossy(&buf));
            }
        }
    }
    println!("{label}: {same} queries identical, {diff} differ; lines {lines_same}/{lines_up} identical");
}
