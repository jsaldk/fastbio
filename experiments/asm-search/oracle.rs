//! Test-only reference. Use the existing FastBio profile builder and scorer.
#[cfg(fold)]
use foldseek_fast::{matrix::SubMatrix, prefilter::{UngappedProfile, UngappedScorer as Scorer}, util::detect_isa};
#[cfg(not(fold))]
use mmseqs_fast::{matrix::SubMatrix, ungapped::{UngappedProfile, Scorer, detect_isa}};
use std::{io::{self, Write, BufRead, BufReader}, fs::File};

fn fasta(path: &str, m: &SubMatrix, target: bool) -> Vec<Vec<u8>> {
    let mut rows: Vec<Vec<u8>> = Vec::new();
    for line in BufReader::new(File::open(path).unwrap()).split(b'\n') {
        let line = line.unwrap();
        if line.first() == Some(&b'>') {
            rows.push(Vec::new());
        } else {
            for c in line.into_iter().filter(|c| !c.is_ascii_whitespace()) {
                assert!(c.is_ascii_alphabetic());
                let masked = target && !cfg!(fold) && c.is_ascii_lowercase();
                rows.last_mut().unwrap().push(if masked {20} else {m.aa2num[c as usize]});
            }
        }
    }
    assert!(!rows.is_empty() && rows.iter().all(|s| !s.is_empty()));
    rows
}

fn main() {
    let a: Vec<_> = std::env::args().collect();
    assert_eq!(a.len(), 7);
    #[cfg(fold)]
    let m = SubMatrix::mat3di(2.0);
    #[cfg(not(fold))]
    let m = SubMatrix::blosum62(2.0, 0.0);
    let same = a[2] == "=";
    let q = fasta(&a[1], &m, false);
    let t = fasta(if same { &a[1] } else { &a[2] }, &m, true);
    let threads: usize = a[3].parse().unwrap();
    let top: usize = a[4].parse().unwrap();
    let floor: i32 = a[5].parse().unwrap();
    let corr = a[6] == "1";
    assert!((1..=256).contains(&threads));
    let mut out = io::BufWriter::new(io::stdout().lock());
    for (batch, chunk) in q.chunks(32).enumerate() {
        let blocks = threads.div_ceil(chunk.len()).min(t.len());
        let tasks = chunk.len() * blocks;
        let count = t.len().div_ceil(blocks);
        let mut rows = vec![vec![0u8; t.len()]; chunk.len()];
        let tiles: Vec<_> = rows.iter_mut().enumerate().flat_map(|(i, row)| {
            row.chunks_mut(count).enumerate().map(move |(j, dst)| (i,j,dst))
        }).collect();
        let work = std::sync::Mutex::new(tiles.into_iter());
        std::thread::scope(|s| {
            let mut workers = Vec::new();
            for _ in 0..threads.min(tasks) {
                workers.push(s.spawn(|| {
                    loop {
                        let item = work.lock().unwrap().next();
                        let Some((i, j, dst)) = item else {break};
                        let p = UngappedProfile::new(&chunk[i], &m, corr, 1.);
                        let mut sc = Scorer::new(&p, detect_isa());
                        for (z, score) in dst.iter_mut().enumerate() {
                            *score = sc.score(&t[j*count + z]) as u8;
                        }
                    }
                }));
            }
            for w in workers { w.join().unwrap(); }
        });
        for (i, row) in rows.iter().enumerate() {
            let qi = 32 * batch + i;
            let mut hits = Vec::new();
            for (ti, &v) in row.iter().enumerate() {
                let identity = same && qi == ti;
                if identity || i32::from(v) > floor {
                    hits.push((std::cmp::Reverse(if identity && cfg!(fold) {255} else {v}), ti));
                }
            }
            hits.sort_unstable();
            for (std::cmp::Reverse(score), ti) in hits.into_iter().take(top) {
                writeln!(out, "{qi}\t{ti}\t{score}\t0").unwrap();
            }
        }
    }
    out.flush().unwrap();
}
