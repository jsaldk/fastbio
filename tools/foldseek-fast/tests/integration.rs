use foldseek_fast::align::{align_hits, compute_query_cb, format_cigar_from_ops, sw_exact_i32, AlignParams};
use foldseek_fast::cluster::clust_indices;
use foldseek_fast::fsdb::{decode_ca, encode_ca, read_foldseek_db, read_foldseek_db_opts, write_foldseek_db, StructDb};
use foldseek_fast::matrix::{build_aa2num, SubMatrix};
use foldseek_fast::prefilter::{ungapped_score_scalar, PrefHit, UngappedProfile, UngappedScorer};
use foldseek_fast::structure::{parse_structure_bytes, EncodedChain, ParseOpts};
use foldseek_fast::tmscore::{compute_lddt, compute_tm_metrics};
use foldseek_fast::util::{detect_isa, Isa};
use std::path::PathBuf;
use std::process::Command;

fn bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_foldseek-fast"))
}

fn temp_dir(tag: &str) -> PathBuf {
    let base = std::env::temp_dir();
    let p = base.join(format!("fsf_test_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

/// Generate a synthetic 40-residue ideal alpha-helix PDB string.
fn make_helix_pdb(seed_shift: f64, mutate_every: usize) -> String {
    let resnames = ["ALA", "LEU", "GLU", "LYS", "VAL", "ILE", "ARG", "GLN", "ASP", "SER"];
    let mut out = String::from("TITLE     SYNTHETIC HELIX\n");
    let mut atom_id = 1;
    for i in 0..40 {
        let t = i as f64;
        let ang = t * 1.74532925; // ~100 deg per residue
        let r = 2.3;
        let ca = [r * ang.cos() + seed_shift, r * ang.sin(), t * 1.5];
        let n = [ca[0] - 0.8, ca[1] - 0.6, ca[2] - 0.9];
        let c = [ca[0] + 0.8, ca[1] + 0.6, ca[2] + 0.9];
        let cb = [ca[0] * 1.35 - 0.35 * seed_shift, ca[1] * 1.35, ca[2] + 0.2];
        let idx = if mutate_every > 0 && i % mutate_every == 0 {
            (i + 3) % resnames.len()
        } else {
            i % resnames.len()
        };
        let rn = resnames[idx];
        for (an, p) in [(" N  ", n), (" CA ", ca), (" C  ", c), (" CB ", cb)] {
            out.push_str(&format!(
                "ATOM  {:5} {} {} A{:4}    {:8.3}{:8.3}{:8.3}  1.00 20.00           C\n",
                atom_id,
                an,
                rn,
                i + 1,
                p[0],
                p[1],
                p[2]
            ));
            atom_id += 1;
        }
    }
    out.push_str("TER\nEND\n");
    out
}

#[test]
fn ca_encode_decode_roundtrip_both_modes() {
    let ca: Vec<[f32; 3]> = (0..50)
        .map(|i| [i as f32 * 1.532 - 12.4, (i as f32 * 0.3).sin() * 8.125, -3.777 + i as f32 * 0.41])
        .collect();
    let mut buf = Vec::new();
    for mode in [1u8, 2u8] {
        encode_ca(&ca, mode, &mut buf);
        let dec = decode_ca(&buf, ca.len());
        assert_eq!(dec.len(), ca.len());
        for (a, b) in ca.iter().zip(dec.iter()) {
            for k in 0..3 {
                assert!((a[k] - b[k]).abs() < 0.002, "mode {mode} coord mismatch: {:?} vs {:?}", a, b);
            }
        }
    }
}

#[test]
fn ungapped_simd_matches_scalar() {
    let m = SubMatrix::mat3di(2.0);
    let mut state = 0x9e3779b97f4a7c15u64;
    let mut next_seq = |len: usize| -> Vec<u8> {
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state % 20) as u8
            })
            .collect()
    };
    let isa = detect_isa();
    for &ql in &[5usize, 16, 31, 32, 33, 64, 100, 300] {
        let q = next_seq(ql);
        let prof = UngappedProfile::new(&q, &m, true, 1.0);
        let mut sc = UngappedScorer::new(&prof, isa);
        let mut h = Vec::new();
        for &tl in &[5usize, 40, 200] {
            let t = next_seq(tl);
            let got = sc.score(&t);
            let want = ungapped_score_scalar(&prof, &t, &mut h);
            assert_eq!(got, want, "isa={isa:?} ql={ql} tl={tl}");
        }
        assert_eq!(sc.score(&q), ungapped_score_scalar(&prof, &q, &mut h));
    }
}

#[test]
fn dual_sw_simd_matches_exact_scalar() {
    let aa2num = build_aa2num();
    let mat_ss = SubMatrix::mat3di(2.1);
    let mat_aa = SubMatrix::blosum62(1.4);
    let p1 = make_helix_pdb(0.0, 0);
    let p2 = make_helix_pdb(0.2, 5);
    let c1 = parse_structure_bytes("h1.pdb", p1.as_bytes(), ParseOpts::default()).unwrap().remove(0);
    let c2 = parse_structure_bytes("h2.pdb", p2.as_bytes(), ParseOpts::default()).unwrap().remove(0);

    let mut db = StructDb::empty();
    db.push_chain(0, c1, 0, &aa2num);
    db.push_chain(1, c2, 1, &aa2num);

    let cb0 = compute_query_cb(db.ss(0), db.aa(0), &mat_ss, &mat_aa, true, true, 1.0);
    let exact = sw_exact_i32(db.ss(0), db.aa(0), &cb0, db.ss(1), db.aa(1), &mat_ss.sub, &mat_aa.sub, true, false, 20, 2, None);
    assert!(exact.score > 100);

    let pref = vec![vec![PrefHit { target: 1, score: 100, diag: 0 }], vec![]];
    let ap = AlignParams {
        alignment_type: 2,
        gap_open: 10,
        gap_extend: 1,
        comp_bias_corr: true,
        comp_bias_corr_scale: 1.0,
        evalue_thr: 10.0,
        min_seq_id: 0.0,
        seq_id_mode: 0,
        min_aln_len: 0,
        cov: 0.0,
        cov_mode: 0,
        tmscore_thr: 0.0,
        tmscore_thr_mode: 0,
        lddt_thr: 0.0,
        sort_by_structure_bits: true,
        need_cigar: true,
        need_trace: true,
        need_tm: true,
        need_lddt: true,
        need_tm_full: true,
        max_accept: 100,
        max_rejected: 100,
        threads: 1,
        device: "cpu".into(),
        same_db: false,
    };
    let alns = align_hits(&db, &db, &pref, &ap).unwrap();
    assert_eq!(alns[0].len(), 1);
    assert_eq!(alns[0][0].raw_score, exact.score);
    assert!(alns[0][0].alntmscore > 0.9);
    assert!(alns[0][0].lddt > 0.9);
}

#[test]
fn tmscore_and_lddt_self_is_one() {
    let p1 = make_helix_pdb(0.0, 0);
    let c1 = parse_structure_bytes("h1.pdb", p1.as_bytes(), ParseOpts::default()).unwrap().remove(0);
    let pairs: Vec<(usize, usize)> = (0..c1.ca.len()).map(|i| (i, i)).collect();
    let tm = compute_tm_metrics(&c1.ca, &c1.ca, &pairs);
    let ld = compute_lddt(&c1.ca, &c1.ca, &pairs);
    assert!((tm.alntmscore - 1.0).abs() < 1e-4);
    assert!((tm.qtmscore - 1.0).abs() < 1e-4);
    assert!((ld - 1.0).abs() < 1e-4);
}

#[test]
fn cli_end_to_end_determinism_and_fail_closed() {
    let dir = temp_dir("e2e");
    let pdbs = dir.join("pdbs");
    std::fs::create_dir_all(&pdbs).unwrap();
    std::fs::write(pdbs.join("h1.pdb"), make_helix_pdb(0.0, 0)).unwrap();
    std::fs::write(pdbs.join("h2.pdb"), make_helix_pdb(0.1, 4)).unwrap();
    std::fs::write(pdbs.join("h3.pdb"), make_helix_pdb(5.0, 2)).unwrap();

    let bin = bin_path();

    // 1. createdb + roundtrip read
    let db_path = dir.join("db");
    let st = Command::new(&bin)
        .args(["createdb", pdbs.to_str().unwrap(), db_path.to_str().unwrap(), "--threads", "2", "-v", "0"])
        .status()
        .unwrap();
    assert!(st.success());
    let loaded = read_foldseek_db(db_path.to_str().unwrap()).unwrap();
    assert_eq!(loaded.n(), 3);

    // 2. easy-search determinism: 1t == 4t byte-exact
    let m8_1 = dir.join("out_1t.m8");
    let m8_4 = dir.join("out_4t.m8");
    let cols = "query,target,fident,pident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits,alntmscore,qtmscore,ttmscore,lddt,qcov,tcov,qlen,tlen,cigar,qaln,taln,prob";
    for (t, out) in [("1", &m8_1), ("4", &m8_4)] {
        let st = Command::new(&bin)
            .args([
                "easy-search",
                pdbs.to_str().unwrap(),
                pdbs.to_str().unwrap(),
                out.to_str().unwrap(),
                dir.join("tmp").to_str().unwrap(),
                "--format-mode",
                "4",
                "--format-output",
                cols,
                "--threads",
                t,
                "-v",
                "0",
            ])
            .status()
            .unwrap();
        assert!(st.success());
    }
    let b1 = std::fs::read(&m8_1).unwrap();
    let b4 = std::fs::read(&m8_4).unwrap();
    assert_eq!(b1, b4, "1t vs 4t output must be byte-identical");
    assert!(String::from_utf8_lossy(&b1).starts_with("query\ttarget\t"));

    // 3. search + convertalis must preserve exact forward raw scores across alignment_type,
    // --comp-bias-corr 0/1, and with/without -a, and fail closed when sidecar is missing.
    let q100_chain = EncodedChain {
        name: "af_A0A023GPK8_21_130_2.60.40.10".to_string(),
        header: "af_A0A023GPK8_21_130_2.60.40.10".to_string(),
        aa: b"GDDSLDTREGVDLVLKCRFTEHYDSTDFTFYWARWTCCPTLFENVAIGDVQLNSNYRLDFRPSRGIYDLQIKNTSYNRDNGRFECRIKAKGTGADVHQEFYNLTVLTAPH".to_vec(),
        ss: b"DAAEDEAAQQDKDKDWQFDDDQDDPVFKKKWKWWDDPDNVDIDTQAIQCDGPDPQWHWPRDSVHRTTMIIGGRDDQVPFQGKMKIFMATPPVRDTPDMHIYRYHHDDDDD".to_vec(),
        ca: (0..110).map(|i| [i as f32 * 3.8, 0.0, 0.0]).collect(),
    };
    let q100_db = dir.join("q100_self");
    let aa2num = foldseek_fast::matrix::build_aa2num();
    let mut q100_sdb = foldseek_fast::fsdb::StructDb::empty();
    q100_sdb.sources.push("q100_self".to_string());
    q100_sdb.push_chain(0, q100_chain, 0, &aa2num);
    write_foldseek_db(q100_db.to_str().unwrap(), &q100_sdb, 2, true).unwrap();
    let raw_cols = "query,target,raw,bits,qstart,qend,tstart,tend";
    for (tag, extra_args, expected_raw) in [
        ("t0_no_a", vec!["--alignment-type", "0"], Some("742")),
        ("t2_no_a", vec!["--alignment-type", "2"], Some("2390")),
        ("t2_a_cb1", vec!["--alignment-type", "2", "-a"], Some("2390")),
        ("t2_a_cb0", vec!["--alignment-type", "2", "-a", "--comp-bias-corr", "0"], Some("2411")),
    ] {
        let aln_db = dir.join(format!("aln_{tag}"));
        let easy_raw = dir.join(format!("easy_{tag}.m8"));
        let conv_raw = dir.join(format!("conv_{tag}.m8"));
        let mut easy_cmd = Command::new(&bin);
        easy_cmd.args([
            "easy-search",
            q100_db.to_str().unwrap(),
            q100_db.to_str().unwrap(),
            easy_raw.to_str().unwrap(),
            dir.join(format!("tmpe_{tag}")).to_str().unwrap(),
            "--format-output",
            raw_cols,
            "--threads",
            "1",
            "-v",
            "0",
        ]);
        for &arg in &extra_args {
            if arg != "-a" {
                easy_cmd.arg(arg);
            }
        }
        assert!(easy_cmd.status().unwrap().success());

        let mut search_cmd = Command::new(&bin);
        search_cmd.args([
            "search",
            q100_db.to_str().unwrap(),
            q100_db.to_str().unwrap(),
            aln_db.to_str().unwrap(),
            dir.join(format!("tmps_{tag}")).to_str().unwrap(),
            "--threads",
            "1",
            "-v",
            "0",
        ]);
        search_cmd.args(&extra_args);
        assert!(search_cmd.status().unwrap().success());

        assert!(Command::new(&bin)
            .args([
                "convertalis",
                q100_db.to_str().unwrap(),
                q100_db.to_str().unwrap(),
                aln_db.to_str().unwrap(),
                conv_raw.to_str().unwrap(),
                "--format-output",
                raw_cols,
                "-v",
                "0",
            ])
            .status()
            .unwrap()
            .success());
        let easy_txt = std::fs::read_to_string(&easy_raw).unwrap();
        let conv_txt = std::fs::read_to_string(&conv_raw).unwrap();
        assert!(!easy_txt.is_empty());
        assert_eq!(
            conv_txt, easy_txt,
            "convertalis --format-output raw must match easy-search for {tag}"
        );
        if let Some(exp) = expected_raw {
            let got_raw = conv_txt.lines().next().unwrap().split('\t').nth(2).unwrap();
            assert_eq!(got_raw, exp, "unexpected raw score for {tag}: {conv_txt}");
        }
    }

    // External/sidecarless alnDB: convertalis without `raw` succeeds, with `raw` fails closed.
    let no_sidecar_aln = dir.join("aln_t2_no_a");
    std::fs::remove_file(format!("{}.fsfast_raw", no_sidecar_aln.to_str().unwrap())).unwrap();
    let conv_ok = dir.join("conv_noraw.m8");
    assert!(Command::new(&bin)
        .args([
            "convertalis",
            q100_db.to_str().unwrap(),
            q100_db.to_str().unwrap(),
            no_sidecar_aln.to_str().unwrap(),
            conv_ok.to_str().unwrap(),
            "--format-output",
            "query,target,bits",
            "-v",
            "0",
        ])
        .status()
        .unwrap()
        .success());
    let conv_fail = Command::new(&bin)
        .args([
            "convertalis",
            q100_db.to_str().unwrap(),
            q100_db.to_str().unwrap(),
            no_sidecar_aln.to_str().unwrap(),
            dir.join("conv_fail_raw.m8").to_str().unwrap(),
            "--format-output",
            raw_cols,
            "-v",
            "0",
        ])
        .output()
        .unwrap();
    assert!(!conv_fail.status.success(), "convertalis --format-output raw without sidecar must fail closed");
    assert!(!conv_fail.stderr.is_empty());

    // Sidecar integrity checks: (a) 1-bit flip in raw_score (e.g. 2390->2391) must fail closed;
    // (b) equal-length replacement alnDB with same bits must fail closed via content hash.
    let valid_aln = dir.join("aln_t2_a_cb1");
    let valid_sc_path = format!("{}.fsfast_raw", valid_aln.to_str().unwrap());
    let orig_sc = std::fs::read(&valid_sc_path).unwrap();
    // (a) Flip LSB of raw_score field (byte offset 48 + 12 = 60)
    let corrupt_aln = dir.join("q100_aln_corrupt_sc");
    for ext in ["", ".index", ".dbtype"] {
        std::fs::copy(
            format!("{}{}", valid_aln.to_str().unwrap(), ext),
            format!("{}{}", corrupt_aln.to_str().unwrap(), ext),
        )
        .unwrap();
    }
    let mut bad_sc = orig_sc.clone();
    bad_sc[60] ^= 0x01;
    std::fs::write(format!("{}.fsfast_raw", corrupt_aln.to_str().unwrap()), &bad_sc).unwrap();
    let corrupt_fail = Command::new(&bin)
        .args([
            "convertalis",
            q100_db.to_str().unwrap(),
            q100_db.to_str().unwrap(),
            corrupt_aln.to_str().unwrap(),
            dir.join("conv_corrupt_raw.m8").to_str().unwrap(),
            "--format-output",
            raw_cols,
            "-v",
            "0",
        ])
        .output()
        .unwrap();
    assert!(!corrupt_fail.status.success(), "single-bit corrupted raw sidecar must fail closed");

    // (b) Equal-length modified alnDB paired with stale sidecar must fail closed
    let stale_aln = dir.join("q100_aln_stale_db");
    for ext in ["", ".index", ".dbtype", ".fsfast_raw"] {
        std::fs::copy(
            format!("{}{}", valid_aln.to_str().unwrap(), ext),
            format!("{}{}", stale_aln.to_str().unwrap(), ext),
        )
        .unwrap();
    }
    let mut mod_aln = std::fs::read(&stale_aln).unwrap();
    let pos = mod_aln.iter().position(|&b| b == b'.').unwrap();
    mod_aln[pos + 1] = if mod_aln[pos + 1] == b'0' { b'1' } else { b'0' };
    std::fs::write(&stale_aln, &mod_aln).unwrap();
    let stale_fail = Command::new(&bin)
        .args([
            "convertalis",
            q100_db.to_str().unwrap(),
            q100_db.to_str().unwrap(),
            stale_aln.to_str().unwrap(),
            dir.join("conv_stale_raw.m8").to_str().unwrap(),
            "--format-output",
            raw_cols,
            "-v",
            "0",
        ])
        .output()
        .unwrap();
    assert!(!stale_fail.status.success(), "equal-length modified alnDB with stale sidecar must fail closed");

    // 4. easy-cluster outputs
    let clu_pfx = dir.join("clu");
    assert!(Command::new(&bin)
        .args(["easy-cluster", pdbs.to_str().unwrap(), clu_pfx.to_str().unwrap(), dir.join("tmpc").to_str().unwrap(), "--threads", "2", "-v", "0"])
        .status()
        .unwrap()
        .success());
    assert!(dir.join("clu_cluster.tsv").is_file());
    assert!(dir.join("clu_rep_seq.fasta").is_file());
    assert!(dir.join("clu_all_seqs.fasta").is_file());

    // 5. Fail-closed checks: unsupported commands, bad flags, missing inputs
    let missing_out = dir.join("x.m8").to_string_lossy().into_owned();
    let missing_tmp = dir.join("t").to_string_lossy().into_owned();
    for bad in [
        vec!["easy-multimersearch", "a", "b", "c", "d"],
        vec!["multimersearch", "a", "b", "c", "d"],
        vec!["easy-rbh", "a", "b", "c", "d"],
        vec!["structureto3didescriptor", "a", "b"],
        vec!["easy-search", "/nonexistent/path/xyz.pdb", "/nonexistent/path/xyz.pdb", missing_out.as_str(), missing_tmp.as_str()],
        vec!["easy-search", "--unknown-flag-xyz", "a", "b", "c", "d"],
    ] {
        let t0 = std::time::Instant::now();
        let out = Command::new(&bin).args(&bad).output().unwrap();
        assert!(!out.status.success(), "expected failure for {:?}", bad);
        assert!(t0.elapsed().as_millis() < 200, "fail-closed too slow for {:?}", bad);
        assert!(!out.stderr.is_empty(), "expected clear stderr message for {:?}", bad);
    }

    let _ = (write_foldseek_db, clust_indices, EncodedChain { name: String::new(), header: String::new(), aa: vec![], ss: vec![], ca: vec![] }, Isa::Scalar);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn lazy_ca_decode_and_cigar_ops_and_gpu_fail_closed() {
    assert_eq!(format_cigar_from_ops(b"MMMIIDDMM"), "3M2I2D2M");
    assert_eq!(format_cigar_from_ops(b"M"), "1M");

    let dir = temp_dir("lazy_ca");
    let pdbs = dir.join("pdbs");
    std::fs::create_dir_all(&pdbs).unwrap();
    let p1 = make_helix_pdb(0.0, 0);
    std::fs::write(pdbs.join("h1.pdb"), &p1).unwrap();
    let c1 = parse_structure_bytes("h1.pdb", p1.as_bytes(), ParseOpts::default()).unwrap().remove(0);

    let bin = bin_path();
    let db_path = dir.join("db");
    assert!(Command::new(&bin)
        .args(["createdb", pdbs.to_str().unwrap(), db_path.to_str().unwrap(), "--threads", "2", "-v", "0"])
        .status()
        .unwrap()
        .success());

    let lazy = read_foldseek_db_opts(db_path.to_str().unwrap(), true, 2).unwrap();
    assert!(lazy.has_ca);
    assert!(!lazy.has_eager_ca());
    let mut decoded = Vec::new();
    lazy.decode_ca_into(0, &mut decoded);
    assert_eq!(decoded.len(), c1.ca.len());
    for (a, b) in c1.ca.iter().zip(decoded.iter()) {
        for k in 0..3 {
            assert!((a[k] - b[k]).abs() < 0.002);
        }
    }

    let no_ca = read_foldseek_db_opts(db_path.to_str().unwrap(), false, 2).unwrap();
    assert!(!no_ca.has_ca);
    assert!(no_ca.ca_raw.is_empty());

    // Forced GPU with CUDA_VISIBLE_DEVICES="" must fail closed immediately
    let out = Command::new(&bin)
        .env("CUDA_VISIBLE_DEVICES", "")
        .args([
            "easy-search",
            db_path.to_str().unwrap(),
            db_path.to_str().unwrap(),
            dir.join("out.m8").to_str().unwrap(),
            dir.join("tmp").to_str().unwrap(),
            "--gpu",
            "1",
            "-v",
            "0",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success(), "--gpu 1 with no visible GPU must fail closed");
    assert!(!out.stderr.is_empty());

    let _ = std::fs::remove_dir_all(&dir);
}
