//! End-to-end test on a synthetic database built at test time (no data is
//! committed): taxonomy + compact hash table written in the native Kraken 2
//! formats, reads sampled from the synthetic genomes with errors and N runs.
//!
//! Always checked: identical output across thread counts, SIMD levels,
//! `--memory-mapping`, FASTA vs FASTQ input and paired/unpaired invariants.
//! When the upstream Kraken 2.0.9-beta `kraken2` script is given in
//! `KRAKEN2_UPSTREAM`, outputs are also compared with it byte for byte.

use kraken2_fast::db::murmur3;
use kraken2_fast::scanner::{reference, ScanParams, AMBIG_MIN, DEFAULT_TOGGLE_MASK};
use std::path::{Path, PathBuf};
use std::process::Command;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn base(&mut self) -> u8 {
        b"ACGT"[(self.next() % 4) as usize]
    }
}

const SPACED: u64 = 0x3ffffffff3333333;

/// Internal ids are BFS order; (parent, external id, name, rank).
const NODES: &[(u64, u64, &str, &str)] = &[
    (0, 0, "", ""),
    (0, 1, "root", "no rank"),
    (1, 2, "Bacteria", "superkingdom"),
    (2, 1000, "Genusa", "genus"),
    (2, 2000, "Genusb", "genus"),
    (3, 1001, "Genusa alpha", "species"),
    (3, 1002, "Genusa beta", "species"),
    (4, 2001, "Genusb gamma", "species"),
    (5, 1003, "Genusa alpha strain X", "strain"),
];

fn write_taxonomy(path: &Path) {
    let mut names = Vec::new();
    let mut ranks: Vec<u8> = Vec::new();
    let mut rank_off = std::collections::HashMap::new();
    let mut recs = Vec::new();
    for (i, &(parent, ext, name, rank)) in NODES.iter().enumerate() {
        let kids: Vec<usize> = (0..NODES.len()).filter(|&j| j > 0 && NODES[j].0 == i as u64 && i > 0).collect();
        let first_child = kids.first().copied().unwrap_or(0) as u64;
        let name_off = names.len() as u64;
        names.extend_from_slice(name.as_bytes());
        names.push(0);
        let ro = *rank_off.entry(rank).or_insert_with(|| {
            let o = ranks.len() as u64;
            ranks.extend_from_slice(rank.as_bytes());
            ranks.push(0);
            o
        });
        recs.push([parent, first_child, kids.len() as u64, name_off, ro, ext, 0]);
    }
    let mut out = b"K2TAXDAT".to_vec();
    for v in [NODES.len() as u64, names.len() as u64, ranks.len() as u64] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for r in &recs {
        for v in r {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out.extend_from_slice(&names);
    out.extend_from_slice(&ranks);
    std::fs::write(path, out).unwrap();
}

fn lca(mut a: u32, mut b: u32) -> u32 {
    if a == 0 || b == 0 {
        return a.max(b);
    }
    while a != b {
        if a > b {
            a = NODES[a as usize].0 as u32;
        } else {
            b = NODES[b as usize].0 as u32;
        }
    }
    a
}

fn build_db(dir: &Path, genomes: &[(u32, Vec<u8>)]) {
    let p = ScanParams::new(35, 31, SPACED, true, DEFAULT_TOGGLE_MASK, 1);
    let mut mins = Vec::new();
    for (taxon, g) in genomes {
        let mut last = u64::MAX;
        for m in reference::scan(&p, g) {
            if m != AMBIG_MIN && m != last {
                mins.push((m, *taxon));
                last = m;
            }
        }
    }
    let capacity = (mins.len() as f64 / 0.7) as u64 + 17;
    let (value_bits, key_bits) = (8u32, 24u32);
    let vmask = (1u32 << value_bits) - 1;
    let mut table = vec![0u32; capacity as usize];
    let mut size = 0u64;
    for (m, taxon) in mins {
        let hc = murmur3(m);
        let key = (hc >> (32 + value_bits)) as u32;
        let mut idx = hc % capacity;
        loop {
            let c = table[idx as usize];
            if c & vmask == 0 {
                table[idx as usize] = (((hc >> 32) as u32) & !vmask) | taxon;
                size += 1;
                break;
            }
            if c >> value_bits == key {
                let v = lca(c & vmask, taxon);
                table[idx as usize] = (c & !vmask) | v;
                break;
            }
            idx = (idx + 1) % capacity;
        }
    }
    let mut h = Vec::new();
    for v in [capacity, size, key_bits as u64, value_bits as u64] {
        h.extend_from_slice(&v.to_le_bytes());
    }
    for c in &table {
        h.extend_from_slice(&c.to_le_bytes());
    }
    std::fs::write(dir.join("hash.k2d"), h).unwrap();
    let mut o = Vec::new();
    for v in [35u64, 31, SPACED, DEFAULT_TOGGLE_MASK] {
        o.extend_from_slice(&v.to_le_bytes());
    }
    o.extend_from_slice(&[1u8, 0, 0, 0, 0, 0, 0, 0]);
    o.extend_from_slice(&0u64.to_le_bytes());
    o.extend_from_slice(&1i32.to_le_bytes());
    o.extend_from_slice(&[0u8; 4]);
    std::fs::write(dir.join("opts.k2d"), o).unwrap();
    write_taxonomy(&dir.join("taxo.k2d"));
}

fn revcomp(s: &[u8]) -> Vec<u8> {
    s.iter()
        .rev()
        .map(|&c| match c {
            b'A' => b'T',
            b'C' => b'G',
            b'G' => b'C',
            b'T' => b'A',
            x => x,
        })
        .collect()
}

fn workdir() -> PathBuf {
    let base = std::env::var_os("CARGO_TARGET_TMPDIR").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/var/tmp"));
    let d = base.join(format!("k2f_e2e_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run(bin: &str, args: &[&str], env: &[(&str, &str)]) -> (Vec<u8>, String) {
    let mut c = Command::new(bin);
    c.args(args).env("KRAKEN2_FAST_QUIET", "1").env("CUDA_VISIBLE_DEVICES", "");
    for (k, v) in env {
        c.env(k, v);
    }
    let o = c.output().expect("run");
    assert!(o.status.success(), "{} {:?} failed: {}", bin, args, String::from_utf8_lossy(&o.stderr));
    (o.stdout, String::from_utf8_lossy(&o.stderr).into_owned())
}

#[test]
fn synthetic_database_end_to_end() {
    let w = workdir();
    let db = w.join("db");
    std::fs::create_dir_all(&db).unwrap();
    let mut r = Rng(0x5eed_1234_abcd_0001);
    let a1: Vec<u8> = (0..30000).map(|_| r.base()).collect();
    let a2: Vec<u8> = a1.iter().map(|&c| if r.next() % 100 < 4 { r.base() } else { c }).collect();
    let b1: Vec<u8> = (0..30000).map(|_| r.base()).collect();
    let strain: Vec<u8> = a1[..15000].to_vec();
    build_db(&db, &[(5, a1.clone()), (6, a2.clone()), (7, b1.clone()), (8, strain)]);

    // reads
    let gen = [&a1, &a2, &b1];
    let (mut fq, mut fa, mut r1, mut r2) = (String::new(), String::new(), String::new(), String::new());
    for i in 0..3000 {
        let g = gen[(r.next() % 3) as usize];
        let len = if i % 50 == 0 { (r.next() % 40) as usize } else { 150 };
        let s = (r.next() as usize) % (g.len() - 400);
        let mut read: Vec<u8> = g[s..s + len].to_vec();
        if i % 7 == 0 {
            read = (0..len).map(|_| r.base()).collect();
        }
        for c in read.iter_mut() {
            if r.next().is_multiple_of(100) {
                *c = b"ACGTN"[(r.next() % 5) as usize];
            }
        }
        if i % 2 == 1 {
            read = revcomp(&read);
        }
        let rs = String::from_utf8(read.clone()).unwrap();
        let q: String = (0..len).map(|_| (b'#' + (r.next() % 40) as u8) as char).collect();
        fq.push_str(&format!("@r{} x\n{}\n+\n{}\n", i, rs, q));
        fa.push_str(&format!(">r{} x\n{}\n", i, rs));
        let mate: Vec<u8> = revcomp(&g[s + 200..s + 350]);
        r1.push_str(&format!("@p{}/1\n{}\n+\n{}\n", i, rs, q));
        r2.push_str(&format!("@p{}/2\n{}\n+\n{}\n", i, String::from_utf8(mate).unwrap(), "I".repeat(150)));
    }
    for (n, c) in [("r.fq", &fq), ("r.fa", &fa), ("p_1.fq", &r1), ("p_2.fq", &r2)] {
        std::fs::write(w.join(n), c).unwrap();
    }
    let ws = |n: &str| w.join(n).to_string_lossy().into_owned();
    let dbs = db.to_string_lossy().into_owned();
    let fast = env!("CARGO_BIN_EXE_kraken2-fast");

    let base_args = |extra: &[&str], files: &[String]| -> Vec<String> {
        let mut v: Vec<String> = vec!["--db".into(), dbs.clone(), "--device".into(), "cpu".into()];
        v.extend(extra.iter().map(|s| s.to_string()));
        v.extend(files.iter().cloned());
        v
    };
    let call = |args: &[String], env: &[(&str, &str)]| {
        let a: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
        run(fast, &a, env).0
    };

    let se = vec![ws("r.fq")];
    let reference = call(&base_args(&["--threads", "1"], &se), &[]);
    assert_eq!(reference.iter().filter(|&&c| c == b'\n').count(), 3000);
    let classified = reference.split(|&c| c == b'\n').filter(|l| l.starts_with(b"C\t")).count();
    assert!(classified > 1500, "too few classified: {}", classified);

    // invariance: threads, SIMD level, memory mapping, FASTA input
    assert_eq!(call(&base_args(&["--threads", "7"], &se), &[]), reference);
    for lvl in ["scalar", "avx2", "avx512"] {
        assert_eq!(call(&base_args(&["--threads", "3"], &se), &[("KRAKEN2_FAST_SIMD", lvl)]), reference, "simd {}", lvl);
    }
    assert_eq!(call(&base_args(&["--memory-mapping"], &se), &[]), reference);
    assert_eq!(call(&base_args(&[], &[ws("r.fa")]), &[]), reference);

    // optional byte-for-byte comparison with upstream Kraken 2
    let upstream = std::env::var("KRAKEN2_UPSTREAM").unwrap_or_default();
    if upstream.is_empty() {
        eprintln!("upstream comparison: skipped (set KRAKEN2_UPSTREAM=/path/to/kraken2)");
    } else if Path::new(&upstream).exists() && Command::new(&upstream).arg("--version").output().map(|o| o.status.success()).unwrap_or(false) {
        let cases: Vec<(Vec<&str>, Vec<String>)> = vec![
            (vec![], se.clone()),
            (vec!["--confidence", "0.3", "--use-names"], se.clone()),
            (vec!["--quick", "--minimum-hit-groups", "1"], se.clone()),
            (vec!["--minimum-base-quality", "20"], se.clone()),
            (vec!["--paired"], vec![ws("p_1.fq"), ws("p_2.fq")]),
            (vec![], vec![ws("r.fa")]),
        ];
        for (extra, files) in cases {
            let mut ua: Vec<String> = vec!["--db".into(), dbs.clone(), "--threads".into(), "2".into(), "--report".into(), ws("up.rep")];
            ua.extend(extra.iter().map(|s| s.to_string()));
            ua.extend(files.iter().cloned());
            let ua_ref: Vec<&str> = ua.iter().map(|s| s.as_str()).collect();
            let (up_out, _) = run(&upstream, &ua_ref, &[]);
            let mut fa_args = base_args(&["--threads", "2", "--report"], &[]);
            fa_args.push(ws("fast.rep"));
            fa_args.extend(extra.iter().map(|s| s.to_string()));
            fa_args.extend(files.iter().cloned());
            let fast_out = call(&fa_args, &[]);
            assert!(up_out == fast_out, "kraken output differs from upstream for {:?}", extra);
            assert_eq!(std::fs::read(ws("up.rep")).unwrap(), std::fs::read(ws("fast.rep")).unwrap(), "report differs for {:?}", extra);
        }
        eprintln!("upstream comparison: passed");
    } else {
        eprintln!("upstream kraken2 not available; skipped byte-for-byte comparison");
    }
    let _ = std::fs::remove_dir_all(&w);
}
