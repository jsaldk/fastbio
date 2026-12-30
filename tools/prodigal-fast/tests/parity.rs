//! End-to-end tests on deterministic synthetic genomes and metagenomes.
//!
//! * Self-consistency (always run): every SIMD level, thread count, input
//!   route (file, stdin, gzip) and the internal cross-checks of the fast
//!   paths (PF_CHECK_LITE, PF_CHECK_DEQUE) give byte-identical output.
//! * Upstream parity (run when a Prodigal v2.6.3 binary is available, via
//!   `PRODIGAL_UPSTREAM_BIN` or `third_party/prodigal/prodigal` built by
//!   `scripts/fetch_upstream.sh --build`): every output file, stdout, and the
//!   exit status match upstream byte for byte over a flag matrix.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

const BIN: &str = env!("CARGO_BIN_EXE_prodigal-fast");

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn range(&mut self, a: u64, b: u64) -> u64 {
        a + self.below(b - a)
    }
}

fn revcomp(s: &[u8]) -> Vec<u8> {
    s.iter()
        .rev()
        .map(|&c| match c {
            b'A' => b'T',
            b'T' => b'A',
            b'G' => b'C',
            b'C' => b'G',
            x => x,
        })
        .collect()
}

/// A contig of synthetic genes: RBS + spacer + start + codon-biased body +
/// stop, on both strands, separated by random intergenic DNA.
fn contig(r: &mut Rng, len: usize, gc: u64) -> Vec<u8> {
    let base = |r: &mut Rng| -> u8 {
        if r.below(100) < gc {
            if r.below(2) == 0 { b'G' } else { b'C' }
        } else if r.below(2) == 0 {
            b'A'
        } else {
            b'T'
        }
    };
    // a fixed preferred codon set gives the coding statistics a signal
    let pref: Vec<[u8; 3]> = {
        let mut rr = Rng(0x9E37_79B9_7F4A_7C15);
        let mut v = Vec::new();
        while v.len() < 24 {
            let c = [b"ACGT"[rr.below(4) as usize], b"ACGT"[rr.below(4) as usize], b"ACGT"[rr.below(4) as usize]];
            if !matches!(&c, b"TAA" | b"TAG" | b"TGA") && !v.contains(&c) {
                v.push(c);
            }
        }
        v
    };
    let mut s = Vec::with_capacity(len + 4000);
    while s.len() < len {
        for _ in 0..r.range(20, 260) {
            s.push(base(r));
        }
        let mut g = Vec::new();
        if r.below(10) < 8 {
            g.extend_from_slice([b"AGGAGG".as_slice(), b"GGAGG", b"AGGA", b"GGAG"][r.below(4) as usize]);
        }
        for _ in 0..r.range(4, 11) {
            g.push(base(r));
        }
        g.extend_from_slice([b"ATG", b"ATG", b"ATG", b"GTG", b"TTG"][r.below(5) as usize]);
        for _ in 0..r.range(60, 700) {
            if r.below(100) < 70 {
                g.extend_from_slice(&pref[r.below(pref.len() as u64) as usize]);
            } else {
                loop {
                    let c = [base(r), base(r), base(r)];
                    if !matches!(&c, b"TAA" | b"TAG" | b"TGA") {
                        g.extend_from_slice(&c);
                        break;
                    }
                }
            }
        }
        g.extend_from_slice([b"TAA", b"TAG", b"TGA"][r.below(3) as usize]);
        if r.below(2) == 0 {
            g = revcomp(&g);
        }
        s.extend_from_slice(&g);
    }
    s.truncate(len);
    s
}

fn fasta(recs: &[(String, Vec<u8>, usize)]) -> Vec<u8> {
    let mut o = Vec::new();
    for (h, s, w) in recs {
        o.extend_from_slice(format!(">{h}\n").as_bytes());
        for line in s.chunks(*w) {
            o.extend_from_slice(line);
            o.push(b'\n');
        }
    }
    o
}

struct Data {
    dir: PathBuf,
    genome: PathBuf,
    meta: PathBuf,
    meta_gz: PathBuf,
}

fn data() -> &'static Data {
    static D: OnceLock<Data> = OnceLock::new();
    D.get_or_init(|| {
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("parity");
        std::fs::create_dir_all(&dir).unwrap();
        let mut r = Rng(0x5EED_0001);
        // single genome: two replicons (one with a run of Ns for -m, IUPAC
        // codes, lowercase, a 15 kbp line wider than upstream's fgets buffer)
        let mut chrom = contig(&mut r, 420_000, 52);
        for (i, c) in chrom[200_000..200_150].iter_mut().enumerate() {
            *c = if i < 120 { b'N' } else { *c };
        }
        chrom[100_007] = b'R';
        chrom[150_011] = b'Y';
        for c in &mut chrom[300_000..300_500] {
            c.make_ascii_lowercase();
        }
        let plasmid = contig(&mut r, 38_000, 48);
        let genome = dir.join("genome.fna");
        let mut g = fasta(&[("chrom1 synthetic chromosome".into(), chrom, 70), ("plasmid1".into(), plasmid, 80)]);
        let big_line = contig(&mut r, 15_000, 50);
        g.extend_from_slice(b">wide_line\n");
        g.extend_from_slice(&big_line);
        g.push(b'\n');
        std::fs::write(&genome, g).unwrap();
        // metagenome: many contigs over a GC range, incl. tiny and big ones
        let mut recs = Vec::new();
        for i in 0..60 {
            let len = match i {
                0 => 120_000,
                1 => 45,
                2 => 300,
                _ => r.range(800, 22_000) as usize,
            };
            let gc = r.range(30, 72);
            let mut s = contig(&mut r, len, gc);
            if i == 5 && s.len() > 600 {
                for c in &mut s[300..360] {
                    *c = b'N';
                }
            }
            recs.push((format!("ctg{i} len={len} gc={gc}"), s, 60 + (i % 3) * 10));
        }
        let meta = dir.join("meta.fna");
        let m = fasta(&recs);
        std::fs::write(&meta, &m).unwrap();
        let meta_gz = dir.join("meta.fna.gz");
        let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        enc.write_all(&m).unwrap();
        std::fs::write(&meta_gz, enc.finish().unwrap()).unwrap();
        Data { dir, genome, meta, meta_gz }
    })
}

fn upstream() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("PRODIGAL_UPSTREAM_BIN") {
        return Some(PathBuf::from(p));
    }
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("third_party/prodigal/prodigal");
    p.exists().then_some(p)
}

/// Output of one run: exit status, stdout, and the files written (by the
/// option letter that named them).
#[derive(PartialEq, Eq)]
struct Out {
    code: Option<i32>,
    stdout: Vec<u8>,
    files: Vec<(String, Vec<u8>)>,
}

impl std::fmt::Debug for Out {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "exit {:?}, stdout {} B", self.code, self.stdout.len())?;
        for (k, v) in &self.files {
            write!(f, ", {k} {} B", v.len())?;
        }
        Ok(())
    }
}

/// Run `bin` with `args`; `@x` in an argument is replaced with a fresh output
/// path (collected afterwards as file "x").
fn run(bin: &Path, tag: &str, args: &[&str], stdin: Option<&Path>, env: &[(&str, &str)]) -> Out {
    let dir = data().dir.join(tag);
    std::fs::create_dir_all(&dir).unwrap();
    let mut outs = Vec::new();
    let argv: Vec<String> = args
        .iter()
        .map(|a| {
            if let Some(k) = a.strip_prefix('@') {
                let p = dir.join(k);
                let _ = std::fs::remove_file(&p);
                outs.push((k.to_string(), p.clone()));
                p.to_string_lossy().into_owned()
            } else {
                a.to_string()
            }
        })
        .collect();
    let mut c = Command::new(bin);
    c.args(&argv).env("CUDA_VISIBLE_DEVICES", "").stdout(Stdio::piped()).stderr(Stdio::piped());
    for (k, v) in env {
        c.env(k, v);
    }
    c.stdin(match stdin {
        Some(p) => Stdio::from(std::fs::File::open(p).unwrap()),
        None => Stdio::null(),
    });
    let o = c.output().unwrap();
    let files = outs.into_iter().map(|(k, p)| (k, std::fs::read(p).unwrap_or_default())).collect();
    Out { code: o.status.code(), stdout: o.stdout, files }
}

fn ours(tag: &str, args: &[&str]) -> Out {
    run(Path::new(BIN), tag, args, None, &[])
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn outputs_are_nonempty() {
    let d = data();
    let o = ours("ne", &["-i", s(&d.genome), "-o", "@o", "-a", "@a", "-d", "@d", "-s", "@s", "-q"]);
    assert_eq!(o.code, Some(0));
    for (k, v) in &o.files {
        assert!(v.len() > 1000, "{k} too small: {} B", v.len());
    }
    let n = o.files[1].1.iter().filter(|&&c| c == b'>').count();
    assert!(n > 200, "only {n} genes called on the synthetic genome");
}

#[test]
fn threads_simd_and_input_routes_agree() {
    let d = data();
    let args = |i: &str| vec!["-p", "meta", "-i", i, "-f", "gff", "-o", "@o", "-a", "@a", "-d", "@d", "-s", "@s", "-q"].into_iter().map(String::from).collect::<Vec<_>>();
    let a = args(s(&d.meta));
    let a: Vec<&str> = a.iter().map(|x| x.as_str()).collect();
    let base = run(Path::new(BIN), "r1", &[&a[..], &["--threads", "1"]].concat(), None, &[]);
    assert_eq!(base.code, Some(0));
    for (tag, extra, env) in [
        ("r8", vec!["--threads", "8"], vec![]),
        ("rscalar", vec!["--threads", "4"], vec![("PF_SIMD", "scalar")]),
        ("ravx2", vec!["--threads", "4"], vec![("PF_SIMD", "avx2")]),
        ("rlite", vec!["--threads", "4"], vec![("PF_CHECK_LITE", "1")]),
        ("rdeque", vec!["--threads", "4"], vec![("PF_CHECK_DEQUE", "1")]),
    ] {
        let o = run(Path::new(BIN), tag, &[&a[..], &extra[..]].concat(), None, &env);
        assert_eq!(o, base, "{tag} differs from 1 thread");
    }
    let g = args(s(&d.meta_gz));
    let g: Vec<&str> = g.iter().map(|x| x.as_str()).collect();
    assert_eq!(run(Path::new(BIN), "rgz", &g, None, &[]), base, "gzip input differs");
    // stdin, output to stdout
    let o = run(Path::new(BIN), "rstdin", &["-p", "meta", "-f", "gff", "-q"], Some(&d.meta), &[]);
    assert_eq!(o.stdout, base.files[0].1, "stdin/stdout route differs");
}

#[test]
fn single_mode_threads_agree() {
    let d = data();
    let a = ["-i", s(&d.genome), "-o", "@o", "-a", "@a", "-d", "@d", "-s", "@s", "-q"];
    let one = run(Path::new(BIN), "s1", &[&a[..], &["--threads", "1"]].concat(), None, &[]);
    let many = run(Path::new(BIN), "s8", &[&a[..], &["--threads", "8"]].concat(), None, &[("PF_CHECK_DEQUE", "1")]);
    assert_eq!(one, many);
}

/// The flag matrix compared against upstream. `@t` (training file) is
/// written by the -t write case and read back by later cases.
fn matrix() -> Vec<(&'static str, Vec<String>)> {
    let d = data();
    let g = s(&d.genome).to_string();
    let m = s(&d.meta).to_string();
    let v = |x: &[&str]| x.iter().map(|y| y.to_string()).collect::<Vec<_>>();
    vec![
        ("single_gbk", v(&["-i", &g, "-o", "@o", "-a", "@a", "-d", "@d", "-s", "@s"])),
        ("single_gff", v(&["-i", &g, "-f", "gff", "-o", "@o", "-a", "@a", "-d", "@d", "-q"])),
        ("single_sco", v(&["-i", &g, "-f", "sco", "-q"])),
        ("single_c_m", v(&["-i", &g, "-c", "-m", "-f", "gff", "-o", "@o", "-a", "@a", "-q"])),
        ("single_n", v(&["-i", &g, "-n", "-f", "gff", "-o", "@o", "-s", "@s", "-q"])),
        ("single_g4", v(&["-i", &g, "-g", "4", "-f", "gff", "-o", "@o", "-a", "@a", "-q"])),
        ("single_g25", v(&["-i", &g, "-g", "25", "-o", "@o", "-q"])),
        ("meta_gff", v(&["-p", "meta", "-i", &m, "-f", "gff", "-o", "@o", "-a", "@a", "-d", "@d", "-s", "@s"])),
        ("meta_gbk", v(&["-p", "meta", "-i", &m, "-o", "@o", "-q"])),
        ("meta_sco_c", v(&["-p", "meta", "-i", &m, "-f", "sco", "-c", "-q"])),
        ("meta_m", v(&["-p", "meta", "-i", &m, "-m", "-f", "gff", "-o", "@o", "-a", "@a", "-q"])),
        ("meta_on_genome", v(&["-p", "meta", "-i", &g, "-f", "gff", "-o", "@o", "-q"])),
        ("bad_format", v(&["-i", &g, "-f", "xyz", "-q"])),
        ("bad_mode", v(&["-p", "foo", "-i", &g, "-q"])),
        ("missing_input", v(&["-i", "/nonexistent/x.fna", "-q"])),
    ]
}

#[test]
fn upstream_parity() {
    let Some(up) = upstream() else {
        eprintln!("upstream_parity: SKIPPED (set PRODIGAL_UPSTREAM_BIN or run scripts/fetch_upstream.sh --build)");
        return;
    };
    let d = data();
    for (tag, args) in matrix() {
        let a: Vec<&str> = args.iter().map(|x| x.as_str()).collect();
        let u = run(&up, &format!("up_{tag}"), &a, None, &[]);
        let o = run(Path::new(BIN), &format!("pf_{tag}"), &[&a[..], &["--threads", "4"]].concat(), None, &[]);
        assert_eq!(o, u, "{tag}: differs from upstream");
        for (k, v) in &o.files {
            assert!(!v.is_empty() || o.code != Some(0), "{tag}: empty {k}");
        }
    }
    // training file: written identically, and read back identically
    let g = s(&d.genome);
    let u = run(&up, "up_trn", &["-i", g, "-t", "@t", "-q"], None, &[]);
    let o = ours("pf_trn", &["-i", g, "-t", "@t", "-q"]);
    assert_eq!(o, u, "-t write differs");
    let trn = d.dir.join("up_trn/t");
    let t = s(&trn);
    let u = run(&up, "up_trnr", &["-i", s(&d.meta), "-t", t, "-f", "gff", "-o", "@o", "-a", "@a", "-q"], None, &[]);
    let o = ours("pf_trnr", &["-i", s(&d.meta), "-t", t, "-f", "gff", "-o", "@o", "-a", "@a", "-q"]);
    assert_eq!(o, u, "-t read differs");
    // stdin
    let u = run(&up, "up_stdin", &["-p", "meta", "-f", "sco", "-q"], Some(&d.meta), &[]);
    let o = run(Path::new(BIN), "pf_stdin", &["-p", "meta", "-f", "sco", "-q"], Some(&d.meta), &[]);
    assert_eq!(o, u, "stdin differs");
}

#[test]
fn batch_ramp_over_65_batches_never_wraps_or_drops_records() {
    // Regression for Astra P1: doubling cap *= 2 wrapped to 0 after batch 59 on 64-bit release,
    // silently dropping all remaining sequences. Force 75 batches via PF_BATCH_BASES=100.
    let d = data();
    let p = d.dir.join("many_batches.fna");
    let mut fa = Vec::new();
    // 75 tiny contigs with valid ORFs (>120bp each) -> 75 batches at PF_BATCH_BASES=100
    let seq = "ATGAAACGCATTAGCACCACCATTACCACCACCATCACCATTACCACAGGTAACGGTGCGGGCTGACGCGTACAGGAAACACAGAAAAAAGCCCGCACCTGACAGTGCGGGCTTTTTTTTTCGACCAAAGGTAACGAGGTAACAACCATGCGAGTGTTGAAGTTCGGCGGTACATCAGTGGCAAATGCAGAACGTTTTCTGCGTGTTGCCGATATTCTGGAAAGCAATGCCAGGCAGGGGCAGGTGGCCACCTAA";
    for i in 0..75 {
        use std::io::Write as _;
        writeln!(fa, ">contig_{i}").unwrap();
        writeln!(fa, "{seq}").unwrap();
    }
    std::fs::write(&p, &fa).unwrap();

    let ref_o = run(Path::new(BIN), "mb_ref", &["-p", "meta", "--threads", "1", "-f", "gff", "-i", s(&p), "-o", "@o", "-q"], None, &[]);
    assert_eq!(ref_o.code, Some(0));
    let ramped_o = run(
        Path::new(BIN),
        "mb_75batches",
        &["-p", "meta", "--threads", "1", "-f", "gff", "-i", s(&p), "-o", "@o", "-q"],
        None,
        &[("PF_BATCH_BASES", "100")],
    );
    assert_eq!(ramped_o.code, Some(0));
    assert_eq!(ramped_o.files[0].1, ref_o.files[0].1, "batch ramp >59 batches dropped or altered records");
}

#[test]
fn corrupt_gzip_after_valid_record_exits_fatal_5() {
    // Regression for Astra P1: read error (e.g. corrupt/truncated gzip) after valid FASTA records
    // must fail fatally with exit code 5 rather than returning exit 0 with a silent partial prefix.
    use std::io::Write as _;
    let d = data();
    let raw = std::fs::read(&d.meta).unwrap();
    let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    enc.write_all(&raw).unwrap();
    let mut gz = enc.finish().unwrap();
    // Corrupt CRC32/trailer bytes after full valid records so earlier records parse before error.
    let len = gz.len();
    gz[len - 6] ^= 0xFF;
    let bad_gz = d.dir.join("corrupt_after_valid.fna.gz");
    std::fs::write(&bad_gz, &gz).unwrap();

    let o_file = run(Path::new(BIN), "eio_file", &["-p", "meta", "--threads", "1", "-f", "gff", "-i", s(&bad_gz), "-o", "@o", "-q"], None, &[]);
    assert_eq!(o_file.code, Some(5), "corrupt gzip file after valid records must exit 5, got {:?}", o_file.code);

    let o_stdin = run(Path::new(BIN), "eio_stdin", &["-p", "meta", "--threads", "1", "-f", "gff", "-o", "@o", "-q"], Some(&bad_gz), &[]);
    assert_eq!(o_stdin.code, Some(5), "corrupt gzip stdin after valid records must exit 5, got {:?}", o_stdin.code);
}

#[test]
fn library_soundness_and_metabin_invariants() {
    use prodigal_fast::{dpfast, node, pipeline, sequence, simd, training};

    // 1. 137-P1-1: chain_contig rejects AVX-512 16-col overread (stride=12, nm=9),
    //    non-monotonic ev, and out-of-range terms (>=4096).
    let dc12 = vec![0.0f64; 4096 * 12];
    let mut out = vec![0.0f64; 16 * 4];
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            simd::chain_contig(&[0u16, 4095], &[[2, 0]], &dc12, 12, 0, 9, &mut out, 4);
        })).is_err(),
        "chain_contig must reject stride=12 with nm=9 (AVX-512 needs 16 cols)"
    );
    let dc16 = vec![0.0f64; 4096 * 16];
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            simd::chain_contig(&[0u16, 1], &[[2, 0], [1, 1]], &dc16, 16, 0, 9, &mut out, 4);
        })).is_err(),
        "chain_contig must reject non-monotonic ev"
    );
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            simd::chain_contig(&[4096u16], &[[1, 0]], &dc16, 16, 0, 8, &mut out, 4);
        })).is_err(),
        "chain_contig must reject term >= 4096"
    );
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            simd::chain_multi(&[4096u16], &[[1, 0]], &dc16, &[0], &mut out, 4);
        })).is_err(),
        "chain_multi must reject term >= 4096"
    );

    // 2. 137-P1-3: MetaBin.tinf.to_bytes() emits exact TRAINING_BYTES matching dense META_BLOB,
    //    and find_best_upstream_motif works cleanly on uses_sd == 0 meta bins.
    let bins = training::meta_bins();
    let mm = pipeline::MetaModels::load();
    let parse_rec = |s: &[u8]| -> (sequence::EncSeq, sequence::Record) {
        let codes: Vec<u8> = s.iter().map(|&b| match b {
            b'A' | b'a' => 0,
            b'G' | b'g' => 1,
            b'C' | b'c' => 2,
            _ => 3,
        }).collect();
        let gc = s.iter().filter(|&&b| matches!(b, b'G' | b'g' | b'C' | b'c')).count() as f64 / s.len() as f64;
        let useq = vec![0u8; codes.len()];
        let enc = sequence::EncSeq::new(codes, useq);
        let rec = sequence::Record { num: 1, header: b"t".to_vec(), seq: Vec::new(), useq: Vec::new(), gc, masks: Vec::new() };
        (enc, rec)
    };
    let mut dense = Vec::with_capacity(training::MOT_LEN);
    let mut tested_no_sd = false;
    let base_seq = b"ATGAAACGCATTAGCACCACCATTACCACCACCATCACCATTACCACAGGTAACGGTGCGGGCTGACGCGTACAGGAAACACAGAAAAAAGCCCGCACCTGACAGTGCGGGCTTTTTTTTTCGACCAAAGGTAACGAGGTAACAACCATGCGAGTGTTGAAGTTCGGCGGTACATCAGTGGCAAATGCAGAACGTTTTCTGCGTGTTGCCGATATTCTGGAAAGCAATGCCAGGCAGGGGCAGGTGGCCACCTAA";
    for (m, bin) in bins.iter().enumerate() {
        let raw = bin.tinf.to_bytes();
        assert_eq!(raw.len(), training::TRAINING_BYTES);
        let rt = training::Training::from_bytes(&raw);
        dense.clear();
        training::meta_mot_wt_dense(m, &mut dense);
        assert_eq!(rt.mot_wt, dense, "meta bin {m} to_bytes mot_wt mismatch");
        if bin.tinf.uses_sd == 0 && !tested_no_sd {
            let (enc, rec) = parse_rec(base_seq);
            let mut nods = Vec::new();
            node::add_nodes(&enc, false, &rec.masks, bin.tinf.trans_table, &mut nods);
            let lf = node::LenFactor::new(&bin.tinf);
            node::score_nodes(&enc, &mut nods, &bin.tinf, &lf, false, true);
            tested_no_sd = true;
        }
    }
    assert!(tested_no_sd);

    // 3. 137-P1-2: Reusing EvalScratch/DpScratch across two different Groups without manual
    //    reset_star_ptr must auto-reset star_ptr and match fresh scratch bit-for-bit.
    let s1 = base_seq.repeat(4);
    let s2 = b"GTGTTGAAGTTCGGCGGTACATCAGTGGCAAATGCAGAACGTTTTCTGCGTGTTGCCGATATTCTGGAAAGCAATGCCAGGCAGGGGCAGGTGGCCACCTAAGTGAAACGCATTAGCACCACCATTACCACCACCATCACCATTACCACAGGTAACGGTGCGGGCTGACGCGTACAGGAAACACAGAAAAAAGCCCGCACCTGACAGTGCGGGCTTTTTTTTTCGACCAAAGGTAACGAGGTAACAACCATGTAA".repeat(2);
    let (enc1, rec1) = parse_rec(&s1);
    let (enc2, rec2) = parse_rec(&s2);
    let g1 = pipeline::Group::build(&enc1, &rec1, 11, false, true, &mm);
    let g2 = pipeline::Group::build(&enc2, &rec2, 11, false, true, &mm);
    let mut reused = pipeline::EvalScratch::default();
    let mut fresh = pipeline::EvalScratch::default();
    let _ = pipeline::meta_eval_score(&enc1, &g1, false, 0, &mm, false, None, &mut reused);
    let v_reused = pipeline::meta_eval_score(&enc2, &g2, false, 0, &mm, false, None, &mut reused);
    let v_fresh = pipeline::meta_eval_score(&enc2, &g2, false, 0, &mm, false, None, &mut fresh);
    assert_eq!(v_reused.to_bits(), v_fresh.to_bits(), "stale star_ptr leaked across Groups");
    // Direct dprog_lite_score check too:
    let mut dp_reused = dpfast::DpScratch::default();
    let mut dp_fresh = dpfast::DpScratch::default();
    let mut sc1 = prodigal_fast::mscore::Scores::default();
    sc1.resize(g1.lite.len());
    let mut sc2 = prodigal_fast::mscore::Scores::default();
    sc2.resize(g2.lite.len());
    dp_reused.cs_ss.resize(g1.lite.len().max(g2.lite.len()), 0.0);
    dp_fresh.cs_ss.resize(g2.lite.len(), 0.0);
    let _ = dpfast::dprog_lite_score(&g1.lite, &sc1, bins[0].tinf.st_wt, &g1.plan, &g1.ovlp, &mut dp_reused);
    let d1 = dpfast::dprog_lite_score(&g2.lite, &sc2, bins[0].tinf.st_wt, &g2.plan, &g2.ovlp, &mut dp_reused);
    let d2 = dpfast::dprog_lite_score(&g2.lite, &sc2, bins[0].tinf.st_wt, &g2.plan, &g2.ovlp, &mut dp_fresh);
    assert_eq!(d1.to_bits(), d2.to_bits(), "dprog_lite_score stale star_ptr mismatch");
}
