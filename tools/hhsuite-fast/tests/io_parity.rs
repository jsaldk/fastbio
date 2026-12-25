//! Parity tests for the io unit: ffindex access, the cs219 prefilter and the .hhr writer.
//!
//! Harness-backed tests read `HHSF_HARNESS` (default /var/tmp/hhsuite-fast/harness) and
//! `HHSF_DATA` (default /var/tmp/hhsuite-fast/data) and skip with a message when absent.

use hhsuite_fast::ffindex::{FFindexDatabase, HHblitsDatabase};
use hhsuite_fast::hmm::dump::read_hmm_dumps;
use hhsuite_fast::params::Parameters;
use hhsuite_fast::prefilter::{std_sort, Cs219Lib, Kernel, Prefilter};
use std::path::{Path, PathBuf};

fn env_dir(var: &str, default: &str) -> Option<PathBuf> {
    let d = PathBuf::from(std::env::var(var).unwrap_or_else(|_| default.to_string()));
    if d.is_dir() {
        Some(d)
    } else {
        eprintln!("skipping: {var} directory {} not found", d.display());
        None
    }
}

fn harness() -> Option<PathBuf> {
    env_dir("HHSF_HARNESS", "/var/tmp/hhsuite-fast/harness")
}

fn data() -> Option<PathBuf> {
    env_dir("HHSF_DATA", "/var/tmp/hhsuite-fast/data")
}

fn scratch(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("io-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn lines(p: &Path) -> Vec<String> {
    std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display())).lines().map(String::from).collect()
}

#[test]
fn ffindex_parse_lookup_and_data() {
    let d = scratch("ffindex");
    let (data, index) = (d.join("x.ffdata"), d.join("x.ffindex"));
    std::fs::write(&data, b"BBB\0A\0CC\0").unwrap();
    std::fs::write(&index, b"a\t4\t2\nb\t0\t4\nc\t6\t3\n").unwrap();
    let db = FFindexDatabase::open(data.to_str().unwrap(), index.to_str().unwrap(), false);
    assert_eq!(db.n_entries(), 3);
    assert_eq!(db.name(db.entry(1)), "b");
    assert_eq!(db.data(db.entry_by_name("b").unwrap()), b"BBB\0");
    assert_eq!(db.data(db.entry_by_name("c").unwrap()), b"CC\0");
    assert_eq!(db.entry_index_by_name("a"), Some(0));
    assert!(db.entry_by_name("d").is_none());
    drop(db);
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
#[should_panic(expected = "exceeds")]
fn ffindex_rejects_out_of_range_entry() {
    let d = scratch("range");
    let (data, index) = (d.join("x.ffdata"), d.join("x.ffindex"));
    std::fs::write(&data, b"AB\0").unwrap();
    std::fs::write(&index, b"a\t0\t9\n").unwrap();
    FFindexDatabase::open(data.to_str().unwrap(), index.to_str().unwrap(), false);
}

#[test]
fn database_members_and_entry_listing() {
    let Some(data) = data() else { return };
    let base = data.join("pdbdev");
    let db = HHblitsDatabase::open(base.to_str().unwrap(), true);
    assert!(db.hhm_database.is_some() && db.a3m_database.is_some());
    // both a3m and hhm exist: upstream queries the a3m member
    assert_eq!(db.query_kind, hhsuite_fast::ffindex::DbKind::A3m);
    let entries = db.init_no_prefilter();
    let cs = db.cs219();
    assert_eq!(entries.len(), cs.n_entries());
    for (k, e) in entries.iter().enumerate() {
        assert_eq!(e.kind, hhsuite_fast::ffindex::DbKind::Hhm, "hhm preferred");
        assert_eq!(db.entry_name(e), cs.name(cs.entry(k)));
        assert_eq!(e.sequence_length as u64, cs.entry(k).length);
        assert!(db.entry_data(e).starts_with(b"HH"));
    }
    let noh = HHblitsDatabase::open(data.join("pdbdevnoh").to_str().unwrap(), true);
    assert!(noh.hhm_database.is_none());
    assert!(noh.init_no_prefilter().iter().all(|e| e.kind == hhsuite_fast::ffindex::DbKind::A3m));
}

/// Builtin cs219 library equals the upstream data/cs219.lib file when that is available.
#[test]
fn builtin_cs219_matches_file() {
    let p = std::env::var("HHSF_CS219_LIB")
        .unwrap_or_else(|_| "/var/tmp/hhsuite-fast/upstream-src/hh-suite/data/cs219.lib".to_string());
    let Ok(text) = std::fs::read_to_string(&p) else {
        eprintln!("skipping: {p} not found");
        return;
    };
    let a = Cs219Lib::parse(&text);
    let b = Cs219Lib::builtin();
    for k in 0..a.probs.len() {
        for x in 0..20 {
            assert_eq!(a.probs[k][x].to_bits(), b.probs[k][x].to_bits());
        }
    }
}

/// pre1_raw (every score), pre1_kept (order) and pre2_kept (E-value bits + order) of every
/// hhblits round, with both kernels and with 1 and 3 threads.
#[test]
fn prefilter_parity() {
    let (Some(h), Some(d)) = (harness(), data()) else { return };
    let db = HHblitsDatabase::open(d.join("pdbdevnoh").to_str().unwrap(), true);
    let cs = db.cs219();
    let kernels: Vec<Kernel> =
        [Kernel::Scalar, Kernel::Avx2, Kernel::Avx512].into_iter().filter(|k| k.supported()).collect();
    eprintln!("prefilter kernels under test: {kernels:?}");
    let mut checked = 0;
    for case in ["blits_n1_101m_A", "blits_n1_3rep_A", "blits_n2_101m_A", "blits_n2_3rep_A"] {
        let dir = h.join(case);
        if !dir.is_dir() {
            eprintln!("skipping missing case {case}");
            continue;
        }
        let qs = read_hmm_dumps(dir.join("q_prefilter.dump").to_str().unwrap());
        let raw = lines(&dir.join("pre1_raw.dump"));
        let kept1 = lines(&dir.join("pre1_kept.dump"));
        let kept2 = lines(&dir.join("pre2_kept.dump"));
        assert_eq!(raw.len(), qs.len() * cs.n_entries(), "{case}: one pre1_raw block per round");
        for &kernel in &kernels {
            let pf = Prefilter::new(Cs219Lib::builtin(), cs).with_kernel(kernel);
            let (mut k1, mut k2) = (0usize, 0usize);
            for (round, qd) in qs.iter().enumerate() {
                let q = qd.to_hmm();
                for threads in [1, 3] {
                    let par = Parameters { threads, ..Parameters::default() };
                    let r = pf.prefilter_db(cs, &q, &|_| false, &par);
                    let base = round * cs.n_entries();
                    for (n, s) in r.pre1_raw.iter().enumerate() {
                        let want = format!("{s}\t{n}\t{}\t{}", cs.name(cs.entry(n)), cs.entry(n).length - 1);
                        assert_eq!(raw[base + n], want, "{case} round {round} {kernel:?} pre1_raw entry {n}");
                    }
                    for (i, (s, n)) in r.pre1_kept.iter().enumerate() {
                        let want = format!("{s}\t{n}\t{}", cs.name(cs.entry(*n)));
                        assert_eq!(kept1[k1 + i], want, "{case} round {round} {kernel:?} pre1_kept #{i}");
                    }
                    for (i, (e, n)) in r.pre2_kept.iter().enumerate() {
                        let want = format!("{:016x}\t{n}\t{}", e.to_bits(), cs.name(cs.entry(*n)));
                        assert_eq!(kept2[k2 + i], want, "{case} round {round} {kernel:?} pre2_kept #{i}");
                    }
                    if threads == 3 {
                        k1 += r.pre1_kept.len();
                        k2 += r.pre2_kept.len();
                        checked += r.pre1_raw.len() + r.pre1_kept.len() + r.pre2_kept.len();
                    }
                }
            }
            assert_eq!(k1, kept1.len(), "{case}: all pre1_kept records consumed");
            assert_eq!(k2, kept2.len(), "{case}: all pre2_kept records consumed");
        }
    }
    eprintln!("prefilter parity: {checked} records bit-identical");
}

/// All kernels agree on random profiles and sequences, including saturation: scalar (32 lanes)
/// vs AVX2 (32 lanes) vs AVX-512 (64 lanes, ungapped only).
#[test]
fn kernels_bit_identical_random() {
    use hhsuite_fast::prefilter::{sw_striped_byte, ungapped_score, StripedProfile, CS219_SIZE, LANES};
    let mut x: u64 = 0x9e3779b97f4a7c15;
    let mut rnd = |m: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % m
    };
    let kernels: Vec<Kernel> = [Kernel::Avx2, Kernel::Avx512].into_iter().filter(|k| k.supported()).collect();
    if kernels.is_empty() {
        eprintln!("skipping: no vector kernel supported on this CPU");
        return;
    }
    for iter in 0..400 {
        let lq = 1 + rnd(400) as usize;
        let hi = if iter % 3 == 0 { 256 } else { 80 };
        let dense: Vec<u8> = (0..(CS219_SIZE + 1) * lq).map(|_| rnd(hi) as u8).collect();
        let db: Vec<u8> = (0..1 + rnd(600)).map(|_| rnd(CS219_SIZE as u64 + 1) as u8).collect();
        let p32 = StripedProfile::new(&dense, lq, LANES, 50);
        let mut ws = vec![0u8; 3 * p32.w * LANES];
        let u_ref = ungapped_score(Kernel::Scalar, &p32, &db, 50, &mut ws);
        let sw_ref = sw_striped_byte(Kernel::Scalar, &p32, &db, 24, 4, 50, &mut ws);
        for &k in &kernels {
            let p = StripedProfile::new(&dense, lq, k.ungapped_lanes(), 50);
            let mut ws1 = vec![0u8; 2 * p.w * p.lanes];
            assert_eq!(ungapped_score(k, &p, &db, 50, &mut ws1), u_ref, "{k:?} ungapped iter {iter}");
            assert_eq!(sw_striped_byte(k, &p32, &db, 24, 4, 50, &mut ws), sw_ref, "{k:?} sw iter {iter}");
        }
    }
}

/// `std::sort` of `(key, index)` pairs by key alone, checked against g++ 13 libstdc++: FNV-1a
/// hashes of the resulting index order. `R` cases use LCG keys (n, key range); `H` cases
/// sort McIlroy's antiqsort adversary input for libstdc++ (forces the heap-sort fallback)
/// with keys divided by 1, 3, 10 (ties).
#[test]
fn std_sort_matches_libstdcxx() {
    #[rustfmt::skip]
    const R: [(usize, u32, u64); 65] = [
        (0, 1, 1469598103934665603),
        (0, 2, 1469598103934665603),
        (0, 5, 1469598103934665603),
        (0, 50, 1469598103934665603),
        (0, 1000000, 1469598103934665603),
        (1, 1, 4953163356653287321),
        (1, 2, 4953163356653287321),
        (1, 5, 4953163356653287321),
        (1, 50, 4953163356653287321),
        (1, 1000000, 4953163356653287321),
        (2, 1, 11126444148914698056),
        (2, 2, 11126444148914698056),
        (2, 5, 11126444148914698056),
        (2, 50, 11125488673309971922),
        (2, 1000000, 11126444148914698056),
        (3, 1, 12195995521320448702),
        (3, 2, 12198861948134627104),
        (3, 5, 11572782435010236528),
        (3, 50, 12195995521320448702),
        (3, 1000000, 10947662795537084930),
        (15, 1, 8637538703190335550),
        (15, 2, 15092322132706939774),
        (15, 5, 8182780993566713924),
        (15, 50, 9934729366604619034),
        (15, 1000000, 13990246985639943408),
        (16, 1, 615731795747517251),
        (16, 2, 14074937474037969949),
        (16, 5, 13176541717462249787),
        (16, 50, 9380969777159683133),
        (16, 1000000, 14715058665244953513),
        (17, 1, 12142191458066772073),
        (17, 2, 11116530151663390237),
        (17, 5, 10108967659298273547),
        (17, 50, 4280511212722277339),
        (17, 1000000, 12297853927257244229),
        (31, 1, 14074308581311334692),
        (31, 2, 11924719397100590374),
        (31, 5, 2676930916040952218),
        (31, 50, 14319684488122267062),
        (31, 1000000, 9069208353748414268),
        (33, 1, 4342150641277792007),
        (33, 2, 1327560968019921405),
        (33, 5, 7430122993180904079),
        (33, 50, 15509030312789693249),
        (33, 1000000, 1363674953385592517),
        (100, 1, 1494447923934049643),
        (100, 2, 13803287741367762921),
        (100, 5, 15811439614892199117),
        (100, 50, 10015284830454594105),
        (100, 1000000, 4575856490728457441),
        (257, 1, 9451109056036632721),
        (257, 2, 506373875728508125),
        (257, 5, 1909143117659141535),
        (257, 50, 17815702323140337323),
        (257, 1000000, 18422915468677471963),
        (1000, 1, 12134223775326807227),
        (1000, 2, 13117818988363095691),
        (1000, 5, 15629513777998901919),
        (1000, 50, 13942406661199840773),
        (1000, 1000000, 76557646991855515),
        (5000, 1, 7884124110981860555),
        (5000, 2, 14721374366492090309),
        (5000, 5, 448623823966510091),
        (5000, 50, 15663816181287620763),
        (5000, 1000000, 16720140885285492067),
    ];
    #[rustfmt::skip]
    const ADVERSARY: [i32; 300] = [
        285, 1, 179, 3, 239, 5, 177, 7, 269, 9, 175, 11, 237, 13, 173, 15, 300, 17, 171, 19,
        235, 21, 169, 23, 267, 25, 167, 27, 233, 29, 32, 31, 298, 296, 294, 292, 290, 288, 286, 284,
        282, 280, 278, 276, 274, 272, 270, 268, 266, 264, 262, 260, 258, 256, 254, 252, 250, 248, 246, 244,
        242, 240, 238, 236, 234, 232, 230, 228, 226, 224, 222, 220, 218, 216, 214, 212, 210, 208, 206, 204,
        202, 200, 198, 196, 194, 192, 190, 188, 186, 184, 182, 180, 178, 176, 174, 172, 170, 168, 283, 231,
        265, 229, 291, 227, 263, 225, 281, 223, 261, 221, 295, 219, 259, 217, 279, 215, 257, 213, 289, 211,
        255, 209, 277, 207, 253, 205, 297, 203, 251, 201, 275, 199, 249, 197, 287, 195, 247, 193, 273, 191,
        245, 189, 293, 187, 243, 185, 271, 183, 241, 181, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18,
        20, 22, 24, 26, 28, 30, 166, 163, 164, 161, 162, 159, 160, 157, 158, 155, 156, 153, 154, 151,
        152, 149, 150, 147, 148, 145, 146, 143, 144, 141, 142, 139, 140, 137, 138, 135, 136, 133, 134, 131,
        132, 129, 130, 127, 128, 125, 126, 123, 124, 121, 122, 119, 120, 117, 118, 115, 116, 113, 114, 111,
        112, 109, 110, 107, 108, 105, 106, 103, 104, 101, 102, 99, 100, 97, 98, 95, 96, 93, 94, 91,
        92, 89, 90, 87, 88, 85, 86, 83, 84, 81, 82, 79, 80, 77, 78, 75, 76, 73, 74, 71,
        72, 69, 70, 67, 68, 65, 66, 63, 64, 61, 62, 59, 60, 57, 58, 55, 56, 53, 54, 51,
        52, 49, 50, 47, 48, 45, 46, 43, 44, 41, 42, 39, 40, 37, 38, 35, 36, 33, 34, 165,
    ];
    const H: [(i32, u64); 3] = [(1, 14253610226616633905), (3, 12732769693028684593), (10, 3013540356020450919)];
    fn fnv(v: &[(i32, usize)]) -> u64 {
        let mut h: u64 = 1469598103934665603;
        for p in v {
            h ^= p.1 as u64;
            h = h.wrapping_mul(1099511628211);
        }
        h
    }
    for &(n, k, want) in &R {
        let mut st: u64 = n as u64 * 1000003 + k as u64;
        let mut v: Vec<(i32, usize)> = (0..n)
            .map(|i| {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((st >> 33) as u32 % k) as i32, i)
            })
            .collect();
        std_sort(&mut v, |a, b| a.0 < b.0);
        assert_eq!(fnv(&v), want, "n={n} k={k}");
    }
    for &(div, want) in &H {
        let mut v: Vec<(i32, usize)> = ADVERSARY.iter().enumerate().map(|(i, &x)| (x / div, i)).collect();
        std_sort(&mut v, |a, b| a.0 < b.0);
        assert_eq!(fnv(&v), want, "adversary div={div}");
    }
}

// ---------------------------------------------------------------------------------------------
// .hhr / -blasttab / -scores writer parity against `hhr_in.dump` (dump point right before
// HitList::PrintHHR in the instrumented upstream; see the unit report for the patch).
// ---------------------------------------------------------------------------------------------

mod hhr_dump {
    use hhsuite_fast::hhr::{DisplaySeqs, HhrHit, HhrQuery};

    pub struct Run {
        pub n_searched: i32,
        pub argv: Vec<String>,
        pub q_tmp: HhrQuery,
        pub q: HhrQuery,
        pub hits: Vec<HhrHit>,
    }

    fn unescape(s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        let mut it = s.chars();
        while let Some(c) = it.next() {
            if c == '\\' {
                match it.next() {
                    Some('t') => out.push('\t'),
                    Some('n') => out.push('\n'),
                    Some('\\') => out.push('\\'),
                    o => panic!("bad escape {o:?}"),
                }
            } else {
                out.push(c);
            }
        }
        out
    }
    fn hf(s: &str) -> f32 {
        f32::from_bits(u32::from_str_radix(s, 16).unwrap())
    }
    fn hd(s: &str) -> f64 {
        f64::from_bits(u64::from_str_radix(s, 16).unwrap())
    }
    fn int(s: &str) -> i32 {
        s.parse().unwrap()
    }
    fn display(c: &[&str]) -> DisplaySeqs {
        DisplaySeqs {
            n_display: int(c[0]),
            nfirst: int(c[1]),
            nss_dssp: int(c[2]),
            nsa_dssp: int(c[3]),
            nss_pred: int(c[4]),
            nss_conf: int(c[5]),
            ncons: int(c[6]),
            ..Default::default()
        }
    }

    pub fn read(path: &std::path::Path) -> Run {
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let mut run = Run { n_searched: 0, argv: vec![], q_tmp: HhrQuery::default(), q: HhrQuery::default(), hits: vec![] };
        enum Cur {
            None,
            Query(String, HhrQuery),
            Hit(HhrHit),
        }
        let mut cur = Cur::None;
        for line in text.lines() {
            let c: Vec<&str> = line.split('\t').collect();
            match c[0] {
                "RUN" => {
                    run.n_searched = int(c[1]);
                    run.argv = c[2..].iter().map(|s| unescape(s)).collect();
                }
                "QUERY" => {
                    let q = HhrQuery {
                        name: unescape(c[2]),
                        longname: unescape(c[3]),
                        file: unescape(c[4]),
                        fam: unescape(c[5]),
                        sfam: unescape(c[6]),
                        fold: unescape(c[7]),
                        cl: unescape(c[8]),
                        l: int(c[9]),
                        n_in: int(c[10]),
                        n_filtered: int(c[11]),
                        neff_hmm: hf(c[12]),
                        seqs: display(&c[13..20]),
                    };
                    cur = Cur::Query(c[1].to_string(), q);
                }
                "HIT" => {
                    let mut h = HhrHit {
                        name: unescape(c[1]),
                        longname: unescape(c[2]),
                        file: unescape(c[3]),
                        fam: unescape(c[4]),
                        sfam: unescape(c[5]),
                        fold: unescape(c[6]),
                        cl: unescape(c[7]),
                        l: int(c[9]),
                        score: hf(c[10]),
                        score_ss: hf(c[11]),
                        score_aass: hf(c[12]),
                        pval: hd(c[13]),
                        log_pval: hd(c[14]),
                        eval: hd(c[15]),
                        log_eval: hd(c[16]),
                        probab: hf(c[17]),
                        i1: int(c[18]),
                        i2: int(c[19]),
                        j1: int(c[20]),
                        j2: int(c[21]),
                        matched_cols: int(c[22]),
                        sum_of_probs: hf(c[23]),
                        neff_hmm: hf(c[24]),
                        nsteps: int(c[25]),
                        seqs: display(&c[26..33]),
                        ..Default::default()
                    };
                    let n = h.nsteps as usize + 1;
                    h.i = vec![0; n];
                    h.j = vec![0; n];
                    h.states = vec![0; n];
                    h.s = vec![0.0; n];
                    cur = Cur::Hit(h);
                }
                "STEPS" => {
                    let Cur::Hit(h) = &mut cur else { panic!("STEPS outside HIT") };
                    let mut post = Vec::new();
                    for (k, f) in c[1..].iter().enumerate() {
                        let v: Vec<&str> = f.split(':').collect();
                        let s = k + 1;
                        h.i[s] = int(v[0]);
                        h.j[s] = int(v[1]);
                        h.states[s] = int(v[2]) as u8;
                        h.s[s] = hf(v[3]);
                        if v.len() == 5 {
                            post.resize(s + 1, 0.0);
                            post[s] = hf(v[4]);
                        }
                    }
                    assert_eq!(c.len() - 1, h.nsteps as usize);
                    if !post.is_empty() {
                        h.p_posterior = Some(post);
                    }
                }
                "SEQ" => {
                    let seqs = match &mut cur {
                        Cur::Query(_, q) => &mut q.seqs,
                        Cur::Hit(h) => &mut h.seqs,
                        Cur::None => panic!("SEQ outside record"),
                    };
                    assert_eq!(int(c[1]) as usize, seqs.seq.len());
                    seqs.sname.push(unescape(c[2]));
                    seqs.seq.push(unescape(c[3]).into_bytes());
                }
                "END" => match std::mem::replace(&mut cur, Cur::None) {
                    Cur::Query(tag, q) if tag == "q_tmp" => run.q_tmp = q,
                    Cur::Query(tag, q) if tag == "q" => run.q = q,
                    Cur::Hit(h) => run.hits.push(h),
                    _ => panic!("unexpected END"),
                },
                t => panic!("unknown record {t}"),
            }
        }
        run
    }
}

/// Writer parameters from the dumped argv (only the options the writers read).
fn writer_params(argv: &[String]) -> Parameters {
    let mut par = Parameters { argv: argv.to_vec(), ..Parameters::default() };
    let mut it = argv.iter().skip(1);
    while let Some(a) = it.next() {
        let mut val = || it.next().expect("option value").clone();
        match a.as_str() {
            "-aliw" => par.aliwidth = val().parse().unwrap(),
            "-Z" => par.big_z = val().parse().unwrap(),
            "-B" => par.big_b = val().parse().unwrap(),
            "-z" => par.z = val().parse().unwrap(),
            "-b" => par.b = val().parse().unwrap(),
            "-p" => par.p = val().parse().unwrap(),
            "-E" => par.big_e = val().parse().unwrap(),
            "-seq" => par.nseqdis = val().parse().unwrap(),
            "-hide_cons" => par.showcons = false,
            "-hide_pred" => par.showpred = false,
            "-hide_dssp" => par.showdssp = false,
            "-show_ssconf" => par.showconf = true,
            _ => {}
        }
    }
    par
}

#[test]
fn hhr_writer_parity() {
    use hhsuite_fast::hhr::{write_blasttab, write_hhr, write_scores};
    use hhsuite_fast::matrices::SubstMatrices;
    let Some(root) = env_dir("HHSF_HARNESS_IO", "/var/tmp/hhsuite-fast/harness-w4") else { return };
    let s = SubstMatrices::new(Parameters::default().matrix).s;
    let mut cases: Vec<PathBuf> = std::fs::read_dir(&root)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.join("hhr_in.dump").is_file())
        .collect();
    cases.sort();
    assert!(!cases.is_empty(), "no hhr_in.dump cases under {}", root.display());
    let mut total_bytes = 0;
    for dir in &cases {
        let case = dir.file_name().unwrap().to_string_lossy().to_string();
        let run = hhr_dump::read(&dir.join("hhr_in.dump"));
        let par = writer_params(&run.argv);
        let want = std::fs::read(dir.join("out.hhr")).unwrap();
        let date_line = String::from_utf8_lossy(&want)
            .lines()
            .find_map(|l| l.strip_prefix("Date          ").map(|d| format!("{d}\n")))
            .expect("Date line");
        let mut got = Vec::new();
        write_hhr(&mut got, &run.q_tmp, &run.hits, &par, &s, run.n_searched, &date_line);
        assert_same(&case, "out.hhr", &got, &want);
        let mut m8 = Vec::new();
        write_blasttab(&mut m8, &run.q, &run.hits, par.nseqdis, par.p, par.b, par.big_e);
        assert_same(&case, "out.m8", &m8, &std::fs::read(dir.join("out.m8")).unwrap());
        let mut sc = Vec::new();
        write_scores(&mut sc, &run.q, &run.hits);
        assert_same(&case, "out.scores", &sc, &std::fs::read(dir.join("out.scores")).unwrap());
        total_bytes += got.len() + m8.len() + sc.len();
    }
    eprintln!("hhr writer parity: {} cases, {total_bytes} bytes identical", cases.len());
}

fn assert_same(case: &str, what: &str, got: &[u8], want: &[u8]) {
    if got == want {
        return;
    }
    let g = String::from_utf8_lossy(got);
    let w = String::from_utf8_lossy(want);
    for (n, (a, b)) in g.lines().zip(w.lines()).enumerate() {
        if a != b {
            panic!("{case} {what} line {}:\n got: {a:?}\nwant: {b:?}", n + 1);
        }
    }
    panic!("{case} {what}: lengths differ ({} vs {} bytes)", got.len(), want.len());
}
