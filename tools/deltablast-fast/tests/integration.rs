use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use deltablast_fast::alphabet::{aa_to_ncbistdaa, ascii_to_aa, RPS_AA_SIZE};
use deltablast_fast::matrix::load_matrix;
use deltablast_fast::pssm::Pssm;
use deltablast_fast::rps_search::{search_domains_batch, RpsLookupIndex};
use deltablast_fast::rpsdb::{ProfileMeta, RpsDb, RPS_MAGIC_28};

fn bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_deltablast-fast"))
}

fn make_temp_dir(tag: &str) -> PathBuf {
    let base = std::env::var("TMPDIR").unwrap_or_else(|_| "/var/tmp".into());
    let dir = PathBuf::from(base).join(format!(
        "deltablast_fast_itest_{tag}_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Write a minimal valid synthetic NCBI DELTA-BLAST RPS database (`.pin`, `.phr`, `.psq`,
/// `.rps`, `.aux`, `.wcounts`, `.obsr`) for self-contained offline integration testing.
fn write_synthetic_rpsdb(prefix: &Path, seq_ascii: &[u8]) {
    let mat = load_matrix("BLOSUM62", None, None).unwrap();
    let len = seq_ascii.len();
    let seq_compact: Vec<u8> = seq_ascii.iter().map(|&c| ascii_to_aa(c)).collect();
    let seq_ncaa: Vec<u8> = seq_compact.iter().map(|&c| aa_to_ncbistdaa(c)).collect();

    // .psq: leading 0 + seq_ncaa + trailing 0
    let mut psq = Vec::with_capacity(len + 2);
    psq.push(0);
    psq.extend_from_slice(&seq_ncaa);
    psq.push(0);
    fs::write(format!("{}.psq", prefix.display()), &psq).unwrap();

    // .phr: minimal ASN.1 BER Blast-def-line-set with local str "DOM_TEST_1" and title "Synthetic Domain"
    let mut phr = Vec::new();
    let title_b = b"Synthetic Conserved Domain";
    let id_b = b"DOM_TEST_1";
    // Build inner Seq-id local str
    let mut obj_id_str = vec![0x1A, id_b.len() as u8];
    obj_id_str.extend_from_slice(id_b);
    let mut obj_id_choice = vec![0xA1, obj_id_str.len() as u8];
    obj_id_choice.extend_from_slice(&obj_id_str);
    let mut seq_id_local = vec![0xA0, obj_id_choice.len() as u8];
    seq_id_local.extend_from_slice(&obj_id_choice);
    let mut seq_of = vec![0x30, seq_id_local.len() as u8];
    seq_of.extend_from_slice(&seq_id_local);
    let mut field_seqid = vec![0xA1, seq_of.len() as u8];
    field_seqid.extend_from_slice(&seq_of);

    let mut title_vs = vec![0x1A, title_b.len() as u8];
    title_vs.extend_from_slice(title_b);
    let mut field_title = vec![0xA0, title_vs.len() as u8];
    field_title.extend_from_slice(&title_vs);

    let mut defline = vec![0x30, (field_title.len() + field_seqid.len()) as u8];
    defline.extend_from_slice(&field_title);
    defline.extend_from_slice(&field_seqid);

    phr.push(0x30);
    phr.push(defline.len() as u8);
    phr.extend_from_slice(&defline);
    fs::write(format!("{}.phr", prefix.display()), &phr).unwrap();

    // .pin v4
    let mut pin = Vec::new();
    pin.extend_from_slice(&4u32.to_be_bytes()); // version 4
    pin.extend_from_slice(&1u32.to_be_bytes()); // protein
    let title = b"SynthDeltaDB";
    pin.extend_from_slice(&(title.len() as u32).to_be_bytes());
    pin.extend_from_slice(title);
    let ctime = b"Jan 01, 2026 00:00 AM";
    pin.extend_from_slice(&(ctime.len() as u32).to_be_bytes());
    pin.extend_from_slice(ctime);
    pin.extend_from_slice(&1u32.to_be_bytes()); // num_seqs = 1
    pin.extend_from_slice(&(len as u64).to_le_bytes()); // vol_len
    pin.extend_from_slice(&(len as u32).to_be_bytes()); // max_len
    pin.extend_from_slice(&0u32.to_be_bytes());
    pin.extend_from_slice(&(phr.len() as u32).to_be_bytes());
    pin.extend_from_slice(&1u32.to_be_bytes());
    pin.extend_from_slice(&(psq.len() as u32).to_be_bytes());
    fs::write(format!("{}.pin", prefix.display()), &pin).unwrap();

    // .rps & .wcounts (1 profile, len + 1 cols including sentinel)
    let total_cols = len + 1;
    let mut rps = Vec::new();
    rps.extend_from_slice(&RPS_MAGIC_28.to_le_bytes());
    rps.extend_from_slice(&1u32.to_le_bytes());
    rps.extend_from_slice(&0u32.to_le_bytes());
    rps.extend_from_slice(&(total_cols as u32).to_le_bytes());

    let mut wcounts = rps.clone();
    for &aa in seq_compact.iter().take(len) {
        for ncaa in 0..RPS_AA_SIZE {
            if ncaa == 0 {
                rps.extend_from_slice(&(-32768i32).to_le_bytes());
                wcounts.extend_from_slice(&0i32.to_le_bytes());
            } else {
                let comp = deltablast_fast::alphabet::ncbistdaa_to_aa(ncaa as u8);
                let sc = mat.score(aa, comp);
                rps.extend_from_slice(&sc.to_le_bytes());
                let wf = if (comp as usize) < 20 {
                    (mat.cond_target[aa as usize][comp as usize] * 1000.0).floor()
                        as i32
                } else {
                    0
                };
                wcounts.extend_from_slice(&wf.to_le_bytes());
            }
        }
    }
    for _ in 0..RPS_AA_SIZE {
        rps.extend_from_slice(&(-32768i32).to_le_bytes());
        wcounts.extend_from_slice(&0i32.to_le_bytes());
    }
    fs::write(format!("{}.rps", prefix.display()), &rps).unwrap();
    fs::write(format!("{}.wcounts", prefix.display()), &wcounts).unwrap();

    // .obsr (RLE: 1 pair = (26000, len))
    let mut obsr = Vec::new();
    obsr.extend_from_slice(&RPS_MAGIC_28.to_le_bytes());
    obsr.extend_from_slice(&1u32.to_le_bytes());
    obsr.extend_from_slice(&0u32.to_le_bytes());
    obsr.extend_from_slice(&2u32.to_le_bytes());
    obsr.extend_from_slice(&26000u32.to_le_bytes());
    obsr.extend_from_slice(&(len as u32).to_le_bytes());
    fs::write(format!("{}.obsr", prefix.display()), &obsr).unwrap();

    // .aux
    let aux = format!("BLOSUM62\n11\n1\n0\n0\n0\n0\n1.0\n{len}\n0.041\n");
    fs::write(format!("{}.aux", prefix.display()), aux).unwrap();
}

#[test]
fn unit_rps_lookup_and_domain_pssm_fallback() {
    let dir = make_temp_dir("unit_pssm");
    let seq = b"MAKSPEVEHPVKAFGWAARDTSGHLSPFHFSRRATGEHDVQFKVLYCGICHSDLHMIKNEWGFTKYPIVPGHEIVGIVTEVGSKVEKFKVGDKVGVGCLVGSCRKCDMCTKDLENYCPGQ";
    let db_pref = dir.join("synth_cdd");
    write_synthetic_rpsdb(&db_pref, seq);

    let rps_db = RpsDb::load(&db_pref.to_string_lossy()).expect("load synthetic rpsdb");
    assert_eq!(rps_db.profiles.len(), 1);
    assert!(rps_db.wcounts.is_some());
    assert!(rps_db.obsr.is_some());

    let lk = RpsLookupIndex::build(&rps_db, 9.82, 2);
    let q_hit: Vec<u8> = seq.iter().map(|&c| ascii_to_aa(c)).collect();
    let q_miss: Vec<u8> = b"WWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW"
        .iter()
        .map(|&c| ascii_to_aa(c))
        .collect();
    let hits = search_domains_batch(&[&q_hit, &q_miss], &rps_db, &lk, 0.05, 2, true);
    assert!(!hits[0].is_empty(), "expected domain hit on matching query");
    assert!(hits[1].is_empty(), "expected no domain hit on unrelated query");

    let mat = load_matrix("BLOSUM62", None, None).unwrap();
    let pssm_dom = Pssm::build_from_domains(&q_hit, &hits[0], &rps_db, &mat, 0);
    assert!(pssm_dom.is_profile, "domain-guided PSSM should set is_profile=true");

    let pssm_fb = Pssm::build_from_domains(&q_miss, &hits[1], &rps_db, &mat, 0);
    assert!(!pssm_fb.is_profile, "no-domain query must fall back to BLOSUM62");
    assert_eq!(pssm_fb.score(0, ascii_to_aa(b'W')), mat.score(ascii_to_aa(b'W'), ascii_to_aa(b'W')));

    // Verify ProfileMeta fields loaded cleanly
    let meta: &ProfileMeta = &rps_db.profiles[0];
    assert_eq!(meta.id, "DOM_TEST_1");
    assert_eq!(meta.len, seq.len());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_end_to_end_simd_parity_and_formats() {
    let dir = make_temp_dir("e2e_cli");
    let seq = b"MAKSPEVEHPVKAFGWAARDTSGHLSPFHFSRRATGEHDVQFKVLYCGICHSDLHMIKNEWGFTKYPIVPGHEIVGIVTEVGSKVEKFKVGDKVGVGCLVGSCRKCDMCTKDLENYCPGQ";
    let mut homolog = seq.to_vec();
    homolog[10] = b'R';
    homolog[30] = b'K';
    homolog[50] = b'N';

    let rps_pref = dir.join("cdd_test");
    write_synthetic_rpsdb(&rps_pref, seq);

    let q_path = dir.join("q.fa");
    let s_path = dir.join("subj.fa");
    let mut qf = File::create(&q_path).unwrap();
    writeln!(qf, ">q_dom Synthetic dehydrogenase").unwrap();
    qf.write_all(seq).unwrap();
    writeln!(qf, "\n>q_nodom Unrelated poly-Q").unwrap();
    writeln!(qf, "QQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQ").unwrap();

    let mut sf = File::create(&s_path).unwrap();
    writeln!(sf, ">s_exact Exact match").unwrap();
    sf.write_all(seq).unwrap();
    writeln!(sf, "\n>s_hom Homolog").unwrap();
    sf.write_all(&homolog).unwrap();
    writeln!(sf).unwrap();

    let bin = bin_path();
    let out_scalar = dir.join("out_scalar.tsv");
    let out_avx2 = dir.join("out_avx2.tsv");
    let out_auto = dir.join("out_auto.tsv");
    let out_csv = dir.join("out10.csv");
    let out_f7 = dir.join("out7.tsv");
    let out_f0 = dir.join("out0.txt");
    let out_pssm = dir.join("out.pssm");
    let out_asn1 = dir.join("out.smp");

    for (simd_arg, out_p) in [
        ("scalar", &out_scalar),
        ("avx2", &out_avx2),
        ("auto", &out_auto),
    ] {
        let st = Command::new(&bin)
            .args([
                "-query",
                q_path.to_str().unwrap(),
                "-rpsdb",
                rps_pref.to_str().unwrap(),
                "-subject",
                s_path.to_str().unwrap(),
                "-evalue",
                "1e-5",
                "-num_iterations",
                "2",
                "-outfmt",
                "6",
                "-num_threads",
                "2",
                "--simd",
                simd_arg,
                "-out",
                out_p.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(st.success(), "run failed for --simd {simd_arg}");
    }

    let b_sc = fs::read(&out_scalar).unwrap();
    let b_a2 = fs::read(&out_avx2).unwrap();
    let b_au = fs::read(&out_auto).unwrap();
    assert!(!b_sc.is_empty(), "expected tabular hits");
    assert_eq!(b_sc, b_a2, "scalar != avx2");
    assert_eq!(b_sc, b_au, "scalar != auto");

    // Check -outfmt 10 with custom delim, -outfmt 7, -outfmt 0, -out_ascii_pssm, -out_pssm
    let st10 = Command::new(&bin)
        .args([
            "-query",
            q_path.to_str().unwrap(),
            "-rpsdb",
            rps_pref.to_str().unwrap(),
            "-subject",
            s_path.to_str().unwrap(),
            "-outfmt",
            "10 delim=; qseqid sseqid evalue bitscore",
            "-out_ascii_pssm",
            out_pssm.to_str().unwrap(),
            "-out_pssm",
            out_asn1.to_str().unwrap(),
            "-out",
            out_csv.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st10.success());
    let csv_txt = fs::read_to_string(&out_csv).unwrap();
    assert!(csv_txt.contains(";s_exact;"));
    assert!(fs::read_to_string(&out_pssm).unwrap().contains("PSI Gapped"));
    assert!(fs::read_to_string(&out_asn1)
        .unwrap()
        .contains("PssmWithParameters ::="));

    let st7 = Command::new(&bin)
        .args([
            "-query",
            q_path.to_str().unwrap(),
            "-rpsdb",
            rps_pref.to_str().unwrap(),
            "-subject",
            s_path.to_str().unwrap(),
            "-outfmt",
            "7",
            "-out",
            out_f7.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st7.success());
    assert!(fs::read_to_string(&out_f7)
        .unwrap()
        .contains("# DELTABLAST 2.9.0+"));

    let st0 = Command::new(&bin)
        .args([
            "-query",
            q_path.to_str().unwrap(),
            "-rpsdb",
            rps_pref.to_str().unwrap(),
            "-subject",
            s_path.to_str().unwrap(),
            "-outfmt",
            "0",
            "-out",
            out_f0.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st0.success());
    assert!(fs::read_to_string(&out_f0)
        .unwrap()
        .contains("DELTABLAST 2.9.0+"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_fail_closed_checks() {
    let bin = bin_path();

    // Bad flag -> rc != 0
    let st = Command::new(&bin).arg("-definitely_invalid_flag").output().unwrap();
    assert!(!st.status.success());

    // Missing -db/-subject -> rc != 0
    let st = Command::new(&bin).args(["-rpsdb", "nonexistent"]).output().unwrap();
    assert!(!st.status.success());

    // Missing -rpsdb files -> rc != 0
    let st = Command::new(&bin)
        .args(["-rpsdb", "/nonexistent/rpsdb", "-db", "/nonexistent/db", "-query", "/nonexistent/q.fa"])
        .output()
        .unwrap();
    assert!(!st.status.success());

    // Explicit --device gpu with CUDA_VISIBLE_DEVICES="" -> fail closed rc != 0
    let dir = make_temp_dir("fail_gpu");
    let seq = b"MAKSPEVEHPVKAFGWAARDTSGHLSPFHFSRRATGEHDVQFKVLYCGICHSDLHMIKNEWGFTKYPIVPGHEIVGIVTEVGSKVEKFKVGDKVGVGCLVGSCRKCDMCTKDLENYCPGQ";
    let rps_pref = dir.join("cdd_g");
    write_synthetic_rpsdb(&rps_pref, seq);
    let q_path = dir.join("q.fa");
    fs::write(&q_path, format!(">q1\n{}\n", std::str::from_utf8(seq).unwrap())).unwrap();

    let st_gpu = Command::new(&bin)
        .env("CUDA_VISIBLE_DEVICES", "")
        .args([
            "-query",
            q_path.to_str().unwrap(),
            "-rpsdb",
            rps_pref.to_str().unwrap(),
            "-subject",
            q_path.to_str().unwrap(),
            "--device",
            "gpu",
        ])
        .output()
        .unwrap();
    assert!(!st_gpu.status.success(), "--device gpu must fail closed when no GPU visible");

    // --device auto with CUDA_VISIBLE_DEVICES="" -> clean CPU fallback rc == 0
    let st_auto = Command::new(&bin)
        .env("CUDA_VISIBLE_DEVICES", "")
        .args([
            "-query",
            q_path.to_str().unwrap(),
            "-rpsdb",
            rps_pref.to_str().unwrap(),
            "-subject",
            q_path.to_str().unwrap(),
            "--device",
            "auto",
            "-outfmt",
            "6",
        ])
        .output()
        .unwrap();
    assert!(st_auto.status.success(), "--device auto must fall back cleanly to CPU");
    assert!(!st_auto.stdout.is_empty());

    let _ = fs::remove_dir_all(&dir);
}
