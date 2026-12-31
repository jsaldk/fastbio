use std::process::Command;

fn bin() -> String {
    env!("CARGO_BIN_EXE_jackhmmer-fast").to_string()
}

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let base = std::env::var("CARGO_TARGET_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir());
    let d = base.join(format!("jackhmmer_fast_it_{}_{}", tag, std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

const Q_FA: &str = "\
>q_enz1 Alpha-amylase test query
MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALR
";

const DB_FA: &str = "\
>t_close1 Close homolog 1
MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALR
>t_hom2 Medium homolog 2
MKTAYVAKQRQLSFVKSHFSKQLEERLGLVEVQAPILSRVGNGTQDNLSGAEKAVQIKVKALPDAQFEVIHSLAKWKRQTLGNHDFSAGEGLYTHMKALR
>t_hom3 Divergent homolog 3
LKTGFIAKEREITFVKSHFTKQLDERLGLIDVQSPVLARVGDGSQENLTGAERAVQVRVRPLPDAEFEIVHALARWKKQSLGQHDFTAGEGMYSHMKVLR
>t_decoy1 Random unrelated sequence
GGGGGGGGGGGGGGGGGGGGPPPPPPPPPPPPPPPPPPPPWWWWWWWWWWWWWWWWWWWWCCCCCCCCCCCCCCCCCCCC
>t_decoy2 Another unrelated sequence
ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY
";

#[test]
fn phmmer_and_jackhmmer_end_to_end_and_gzip_parity() {
    let td = temp_dir("e2e");
    let q_path = td.join("q.fa");
    let db_path = td.join("db.fa");
    std::fs::write(&q_path, Q_FA).unwrap();
    std::fs::write(&db_path, DB_FA).unwrap();

    // Create .gz versions via system gzip
    let q_gz = td.join("q.fa.gz");
    let db_gz = td.join("db.fa.gz");
    for (src, dst) in [(&q_path, &q_gz), (&db_path, &db_gz)] {
        let out = Command::new("gzip").arg("-c").arg(src).output().unwrap();
        assert!(out.status.success());
        std::fs::write(dst, out.stdout).unwrap();
    }

    // 1. phmmer plain vs gzip -> identical tblout & domtblout & sto
    let p_tbl1 = td.join("p1.tbl");
    let p_dom1 = td.join("p1.dom");
    let p_pfam1 = td.join("p1.pfam");
    let p_sto1 = td.join("p1.sto");
    let st = Command::new(bin())
        .args(["phmmer", "--cpu", "1", "-o", "/dev/null", "--tblout"])
        .arg(&p_tbl1)
        .arg("--domtblout")
        .arg(&p_dom1)
        .arg("--pfamtblout")
        .arg(&p_pfam1)
        .arg("-A")
        .arg(&p_sto1)
        .arg(&q_path)
        .arg(&db_path)
        .status()
        .unwrap();
    assert!(st.success());

    let p_tbl2 = td.join("p2.tbl");
    let p_dom2 = td.join("p2.dom");
    let p_sto2 = td.join("p2.sto");
    let st = Command::new(bin())
        .args(["phmmer", "--cpu", "4", "-o", "/dev/null", "--tblout"])
        .arg(&p_tbl2)
        .arg("--domtblout")
        .arg(&p_dom2)
        .arg("-A")
        .arg(&p_sto2)
        .arg(&q_gz)
        .arg(&db_gz)
        .status()
        .unwrap();
    assert!(st.success());

    let strip_comments = |p: &std::path::Path| -> String {
        std::fs::read_to_string(p)
            .unwrap()
            .lines()
            .filter(|l| !l.starts_with('#'))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let t1 = strip_comments(&p_tbl1);
    let t2 = strip_comments(&p_tbl2);
    assert!(t1.contains("t_close1") && t1.contains("t_hom2") && t1.contains("t_hom3"));
    assert_eq!(t1, t2, "1t plain vs 4t gzip phmmer tblout must be byte-identical");
    assert_eq!(strip_comments(&p_dom1), strip_comments(&p_dom2));
    assert_eq!(std::fs::read_to_string(&p_sto1).unwrap(), std::fs::read_to_string(&p_sto2).unwrap());
    assert!(std::fs::read_to_string(&p_pfam1).unwrap().contains("t_close1"));

    // 2. jackhmmer -N 3 with checkpoints + portable ISA == avx2 ISA determinism
    let j_tbl1 = td.join("j1.tbl");
    let j_sto1 = td.join("j1.sto");
    let j_chk = td.join("chk");
    let st = Command::new(bin())
        .env("JACKHMMER_FAST_ISA", "portable")
        .args(["jackhmmer", "-N", "3", "--cpu", "1", "-o", "/dev/null", "--tblout"])
        .arg(&j_tbl1)
        .arg("-A")
        .arg(&j_sto1)
        .arg("--chkhmm")
        .arg(&j_chk)
        .arg("--chkali")
        .arg(&j_chk)
        .arg(&q_path)
        .arg(&db_path)
        .status()
        .unwrap();
    assert!(st.success());
    assert!(td.join("chk-1.hmm").exists());
    assert!(td.join("chk-1.sto").exists());

    let j_tbl2 = td.join("j2.tbl");
    let j_sto2 = td.join("j2.sto");
    let st = Command::new(bin())
        .args(["jackhmmer", "-N", "3", "--cpu", "4", "-o", "/dev/null", "--tblout"])
        .arg(&j_tbl2)
        .arg("-A")
        .arg(&j_sto2)
        .arg(&q_gz)
        .arg(&db_gz)
        .status()
        .unwrap();
    assert!(st.success());
    assert_eq!(strip_comments(&j_tbl1), strip_comments(&j_tbl2), "portable 1t vs SIMD 4t jackhmmer must be byte-identical");
    assert_eq!(std::fs::read_to_string(&j_sto1).unwrap(), std::fs::read_to_string(&j_sto2).unwrap());

    // 3. Test alternative weighting/prior/matrix options
    for extra in [
        vec!["--plaplace", "--wnone", "--enone"],
        vec!["--pnone", "--wblosum", "--wid", "0.62", "--eclust", "--eid", "0.62"],
        vec!["--wgsc", "--eset", "2.0", "--mx", "PAM250", "--max", "--nobias", "--nonull2"],
    ] {
        let mut cmd = Command::new(bin());
        cmd.args(["jackhmmer", "-N", "2", "--cpu", "2", "-o", "/dev/null"]);
        cmd.args(&extra);
        cmd.arg(&q_path).arg(&db_path);
        assert!(cmd.status().unwrap().success(), "failed with options {:?}", extra);
    }

    let _ = std::fs::remove_dir_all(&td);
}

#[test]
fn fail_closed_on_bad_inputs_and_flags() {
    let td = temp_dir("failclosed");
    let q_path = td.join("q.fa");
    let db_path = td.join("db.fa");
    let empty_path = td.join("empty.fa");
    let bad_fa = td.join("bad.fa");
    let bad_gz = td.join("bad.fa.gz");
    std::fs::write(&q_path, Q_FA).unwrap();
    std::fs::write(&db_path, DB_FA).unwrap();
    std::fs::write(&empty_path, "").unwrap();
    std::fs::write(&bad_fa, "NOT_A_FASTA_HEADER\nACDEFG\n").unwrap();
    std::fs::write(&bad_gz, [0x1f, 0x8b, 0x08, 0x00, 0, 0, 0, 0, 0, 0, 0xff, 0xff]).unwrap();

    let bad_cases: Vec<Vec<String>> = vec![
        vec!["phmmer".into(), "--unknown-flag".into(), q_path.display().to_string(), db_path.display().to_string()],
        vec!["phmmer".into(), "--tformat".into(), "embl".into(), q_path.display().to_string(), db_path.display().to_string()],
        vec!["phmmer".into(), "--qformat".into(), "stockholm".into(), q_path.display().to_string(), db_path.display().to_string()],
        vec!["phmmer".into(), "--seed".into(), "0".into(), q_path.display().to_string(), db_path.display().to_string()],
        vec!["phmmer".into(), "--mx".into(), "NO_SUCH_MATRIX".into(), q_path.display().to_string(), db_path.display().to_string()],
        vec!["phmmer".into(), "--popen".into(), "0.5".into(), q_path.display().to_string(), db_path.display().to_string()],
        vec!["jackhmmer".into(), "-N".into(), "0".into(), q_path.display().to_string(), db_path.display().to_string()],
        vec!["phmmer".into(), "/nonexistent/query.fa".into(), db_path.display().to_string()],
        vec!["phmmer".into(), q_path.display().to_string(), "/nonexistent/db.fa".into()],
        vec!["phmmer".into(), empty_path.display().to_string(), db_path.display().to_string()],
        vec!["phmmer".into(), bad_fa.display().to_string(), db_path.display().to_string()],
        vec!["phmmer".into(), q_path.display().to_string(), bad_gz.display().to_string()],
    ];

    for args in &bad_cases {
        let out = Command::new(bin()).args(args).output().unwrap();
        assert!(!out.status.success(), "expected failure for args {:?}", args);
    }

    // --device gpu / --gpu 1 must fail closed when CUDA_VISIBLE_DEVICES=""
    let out = Command::new(bin())
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(["phmmer", "--gpu", "1", "-o", "/dev/null"])
        .arg(&q_path)
        .arg(&db_path)
        .output()
        .unwrap();
    assert!(!out.status.success(), "--gpu 1 with no GPU must fail closed");

    // --device auto must fall back cleanly to CPU when CUDA_VISIBLE_DEVICES=""
    let out = Command::new(bin())
        .env("CUDA_VISIBLE_DEVICES", "")
        .args(["phmmer", "--device", "auto", "-o", "/dev/null"])
        .arg(&q_path)
        .arg(&db_path)
        .output()
        .unwrap();
    assert!(out.status.success(), "--device auto with no GPU must fall back to CPU");

    let _ = std::fs::remove_dir_all(&td);
}

#[test]
fn parallel_pread_2mib_fasta_2row_vit_and_mt_calib_parity() {
    let td = temp_dir("pread_vit_calib");
    let q_path = td.join("q2.fa");
    let db_path = td.join("db_big.fa");
    let bad_big = td.join("db_bad_big.fa");

    // 2 queries: one short (100 aa) and one medium (420 aa, nb=14 -> exercises balanced SSV tiling)
    let aa = b"ACDEFGHIKLMNPQRSTVWY";
    let mut x: u64 = 0x517cc1b727220a95;
    let mut gen_seq = |len: usize| -> String {
        let mut s = Vec::with_capacity(len);
        for _ in 0..len {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            s.push(aa[(x as usize) % aa.len()]);
        }
        String::from_utf8(s).unwrap()
    };
    let q_short = gen_seq(100);
    let q_long = gen_seq(420);
    std::fs::write(&q_path, format!(">qs short query\n{q_short}\n>ql long query\n{q_long}\n")).unwrap();

    // >2.4 MiB target DB (triggers try_read_plain_fasta_parallel >= 2 MiB) including tandem repeat
    // multi-domain strong hits (triggers speculative 2-row Viterbi rollback when xj > BASE_W!)
    let mut db_txt = String::with_capacity(2_600_000);
    let tandem_short = format!("{q_short}GGGGG{q_short}GGGGG{q_short}");
    let tandem_long = format!("{q_long}AAAAA{q_long}");
    db_txt.push_str(&format!(">hit_tandem_s tandem 3x short\n{tandem_short}\n"));
    db_txt.push_str(&format!(">hit_tandem_l tandem 2x long\n{tandem_long}\n"));
    for i in 0..7500 {
        let seq = if i % 1000 == 17 {
            let mut b = q_long.as_bytes().to_vec();
            for p in (0..b.len()).step_by(12) {
                b[p] = aa[(p + i) % aa.len()];
            }
            String::from_utf8(b).unwrap()
        } else {
            gen_seq(300)
        };
        db_txt.push_str(&format!(">bg_{i} background seq {i}\n{seq}\n"));
    }
    assert!(db_txt.len() > 2_300_000, "DB must exceed 2 MiB parallel pread threshold");
    std::fs::write(&db_path, &db_txt).unwrap();

    // Also test fail-closed illegal character inside a >2 MiB file parsed in parallel
    let mut bad_txt = db_txt.clone();
    bad_txt.push_str(">bad_tail\nACDEFG!HIKLMN\n");
    std::fs::write(&bad_big, &bad_txt).unwrap();

    let strip_comments = |p: &std::path::Path| -> String {
        std::fs::read_to_string(p)
            .unwrap()
            .lines()
            .filter(|l| !l.starts_with('#'))
            .collect::<Vec<_>>()
            .join("\n")
    };

    // 1. phmmer: portable 1t == SIMD 1t == SIMD 4t (parallel pread + mt calib + 2-row Vit + 256b decoding)
    for (tag, thr, isa) in [("p1_port", "1", "portable"), ("p1_simd", "1", ""), ("p4_simd", "4", "")] {
        let mut cmd = Command::new(bin());
        if !isa.is_empty() {
            cmd.env("JACKHMMER_FAST_ISA", isa);
        }
        let st = cmd
            .args(["phmmer", "--cpu", thr, "--noali", "-o", "/dev/null", "--tblout"])
            .arg(td.join(format!("{tag}.tbl")))
            .arg("--domtblout")
            .arg(td.join(format!("{tag}.dom")))
            .arg(&q_path)
            .arg(&db_path)
            .status()
            .unwrap();
        assert!(st.success(), "phmmer failed for {tag}");
    }
    let ref_tbl = strip_comments(&td.join("p1_port.tbl"));
    let ref_dom = strip_comments(&td.join("p1_port.dom"));
    assert!(ref_tbl.contains("hit_tandem_s") && ref_tbl.contains("hit_tandem_l"));
    for tag in ["p1_simd", "p4_simd"] {
        assert_eq!(ref_tbl, strip_comments(&td.join(format!("{tag}.tbl"))), "tbl mismatch {tag}");
        assert_eq!(ref_dom, strip_comments(&td.join(format!("{tag}.dom"))), "dom mismatch {tag}");
    }

    // 2. jackhmmer -N 2: portable 1t == SIMD 4t (exercises SeqDb compact cache + multi-thread calib)
    for (tag, thr, isa) in [("j1_port", "1", "portable"), ("j4_simd", "4", "")] {
        let mut cmd = Command::new(bin());
        if !isa.is_empty() {
            cmd.env("JACKHMMER_FAST_ISA", isa);
        }
        let st = cmd
            .args(["jackhmmer", "-N", "2", "--cpu", thr, "--noali", "-o", "/dev/null", "--tblout"])
            .arg(td.join(format!("{tag}.tbl")))
            .arg("--domtblout")
            .arg(td.join(format!("{tag}.dom")))
            .arg(&q_path)
            .arg(&db_path)
            .status()
            .unwrap();
        assert!(st.success(), "jackhmmer failed for {tag}");
    }
    assert_eq!(
        strip_comments(&td.join("j1_port.tbl")),
        strip_comments(&td.join("j4_simd.tbl")),
        "jackhmmer 1t portable vs 4t SIMD tbl mismatch"
    );
    assert_eq!(
        strip_comments(&td.join("j1_port.dom")),
        strip_comments(&td.join("j4_simd.dom")),
        "jackhmmer 1t portable vs 4t SIMD dom mismatch"
    );

    // 3. Fail-closed on illegal residue in >2 MiB parallel-parsed FASTA
    let bad_out = Command::new(bin())
        .args(["phmmer", "--cpu", "4", "--noali", "-o", "/dev/null"])
        .arg(&q_path)
        .arg(&bad_big)
        .output()
        .unwrap();
    assert!(!bad_out.status.success(), "illegal char in >2 MiB parallel FASTA must fail closed");

    // 4. Verify public SeqBatch API compatibility (`names` & `descs` fields remain populated by `read_all`)
    let sb = jackhmmer_fast::seqio::read_all(q_path.to_str().unwrap()).unwrap();
    assert_eq!(sb.n(), 2);
    assert_eq!(sb.names[0], "qs");
    assert_eq!(sb.descs[0], "short query");
    assert_eq!(sb.names[1], "ql");

    // 5. Verify direct `vit_batch` 2-row fused kernel matches scalar `vit_reference` bit-for-bit
    //    including tandem strong hits triggering speculative rollback
    let bg = jackhmmer_fast::bg::Bg::new();
    let mat = jackhmmer_fast::scoremat::ScoreMatrix::builtin("BLOSUM62").unwrap();
    let cond = mat.conditional_probs(&bg.f).unwrap();
    let hmm = jackhmmer_fast::scoremat::hmm_from_single_seq(
        "qs", None, sb.dsq(0), sb.len[0], &cond, 0.02, 0.4, &bg,
    );
    let gm = jackhmmer_fast::profile::Profile::config(&hmm, &bg, 200);
    let vp = jackhmmer_fast::vit::VitProfile::new(&gm);
    let db_sb = jackhmmer_fast::seqio::read_all(db_path.to_str().unwrap()).unwrap();
    let n_check = 40.min(db_sb.n());
    let targets: Vec<jackhmmer_fast::vit::Target> = (0..n_check)
        .map(|i| jackhmmer_fast::vit::Target { dsq: db_sb.dsq(i), l: db_sb.len[i] })
        .collect();
    let mut got = vec![0.0f32; n_check];
    let mut vws = jackhmmer_fast::vit::VitWorkspace::default();
    jackhmmer_fast::vit::vit_batch(&vp, jackhmmer_fast::simd::detect(), &targets, &mut got, &mut vws);
    for (i, tg) in targets.iter().enumerate() {
        let want = jackhmmer_fast::vit::vit_reference(&vp, tg.dsq, tg.l);
        assert_eq!(got[i].to_bits(), want.to_bits(), "vit_batch != vit_reference at target {i}");
    }

    let _ = std::fs::remove_dir_all(&td);
}
