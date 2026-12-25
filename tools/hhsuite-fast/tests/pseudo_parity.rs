//! Bit-parity of pseudocounts / null model against the instrumented upstream dumps.
//!
//! Harness roots: `HHSF_HARNESS` (default /var/tmp/hhsuite-fast/harness) and
//! `HHSF_HARNESS_W2` (default /var/tmp/hhsuite-fast/harness-w2; adds more queries, a
//! tagged query and the `q_seq` dump of the query's first sequence for NeutralizeTags).
//! Missing roots are skipped with a message so `cargo test` passes anywhere.
//!
//! - query:     q_read -> NeutralizeTags -> PrepareQueryHMM == q_prep (first round)
//! - templates: t_read -> PrepareTemplateHMM(q_prep) == t_prep (every record)
//! - prefilter: q_read -> NeutralizeTags -> prefilter profile == q_prefilter (first round)
//! - options:   `opt_*` cases (hhsearch with the flags in their `args` file): query + templates
//!
//! `fast_log2` table variant: upstream keeps ONE process-global table built by whichever call
//! site runs first. In the source build the dumps come from (`util::Log2Reference::SourceBuild`),
//! hhalignment.cpp builds it from `logf`, hhhmm.cpp from double `log`. A
//! multi-sequence a3m query reaches hhalignment first (logf); an `.hhm` or single-sequence
//! query reaches `AddTransitionPseudocounts` first (log). Cases whose variant differs from
//! `util` reproduces this (first caller wins, once per process), so each test re-runs itself
//! in one child process per table variant (`HHSF_LOG2_SITE`) and checks exactly the cases
//! whose upstream process used that variant: every record must be bit-identical.

use hhsuite_fast::crf::CrfEngine;
use hhsuite_fast::hmm::dump::{read_hmm_dumps, HmmDump};
use hhsuite_fast::hmm::Hmm;
use hhsuite_fast::matrices::SubstMatrices;
use hhsuite_fast::params::Parameters;
use hhsuite_fast::pseudo;
use hhsuite_fast::util::{fast_log2_init, set_log2_reference, Log2Reference, Log2Site};
use std::path::{Path, PathBuf};

fn roots() -> Vec<PathBuf> {
    let mut v = Vec::new();
    for (var, def) in [
        ("HHSF_HARNESS", "/var/tmp/hhsuite-fast/harness"),
        ("HHSF_HARNESS_W2", "/var/tmp/hhsuite-fast/harness-w2"),
    ] {
        let p = PathBuf::from(std::env::var(var).unwrap_or_else(|_| def.to_string()));
        if p.is_dir() {
            v.push(p);
        } else {
            eprintln!("skipping harness root {} (missing)", p.display());
        }
    }
    v
}

/// Default-parameter case dirs (sorted) under all roots that contain `file`; option cases
/// (with an `args` file) are handled by `option_cases_parity`.
fn cases_with(file: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for r in roots() {
        let mut ds: Vec<PathBuf> = std::fs::read_dir(&r)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.join(file).is_file() && p.join("q_read.dump").is_file() && !p.join("args").exists())
            .collect();
        ds.sort();
        out.extend(ds);
    }
    out
}

/// `seq[nfirst]` of the query: from the case's own `q_seq.dump`, else from the W2 harness
/// case built from the same query file.
fn query_seq(case: &Path) -> Option<Vec<u8>> {
    let name = case.file_name().unwrap().to_str().unwrap();
    let mut cands = vec![case.join("q_seq.dump")];
    let w2 =
        PathBuf::from(std::env::var("HHSF_HARNESS_W2").unwrap_or_else(|_| "/var/tmp/hhsuite-fast/harness-w2".into()));
    let q = name.split_once('_').map(|x| x.1).unwrap_or("");
    let q = q.strip_prefix("n1_").or_else(|| q.strip_prefix("n2_")).unwrap_or(q);
    if name.starts_with("hhm_") {
        cands.push(w2.join(format!("hhm_{q}/q_seq.dump")));
    } else {
        cands.push(w2.join(format!("a3m_{q}/q_seq.dump")));
    }
    for c in cands {
        if let Ok(s) = std::fs::read(&c) {
            let line = s.split(|&b| b == b'\n').next().unwrap();
            let tab = line.iter().position(|&b| b == b'\t').expect("q_seq format");
            return Some(line[tab + 1..].to_vec());
        }
    }
    None
}

fn bits20(a: &[f32; 20]) -> [u32; 20] {
    a.map(f32::to_bits)
}

/// Bitwise differences between our HMM and an upstream dump record: one entry per
/// differing field (first differing row and the two values), empty when identical.
fn diff(h: &Hmm, d: &HmmDump) -> Option<String> {
    if h.l != d.l {
        return Some(format!("L {} vs {}", h.l, d.l));
    }
    let mut out: Vec<String> = Vec::new();
    if h.neff_hmm.to_bits() != d.neff_hmm.to_bits() {
        out.push("Neff_HMM".into());
    }
    if h.trans_lin != d.trans_lin || h.has_pseudocounts != d.has_pseudocounts {
        out.push(format!(
            "flags trans_lin {} vs {}, has_pc {} vs {}",
            h.trans_lin, d.trans_lin, h.has_pseudocounts, d.has_pseudocounts
        ));
    }
    if bits20(&h.pav) != bits20(&d.pav) {
        out.push(format!("pav {:?} vs {:?}", h.pav, d.pav));
    }
    let rows = |name: &str, n: usize, eq: &dyn Fn(usize) -> bool, show: &dyn Fn(usize) -> String| {
        let bad: Vec<usize> = (0..n).filter(|&i| !eq(i)).collect();
        bad.first()
            .map(|&i| format!("{name}: {} rows differ, first [{i}] {}", bad.len(), show(i)))
    };
    let n = h.l + 2;
    out.extend(rows("f", n, &|i| bits20(&h.f[i]) == bits20(&d.f[i]), &|i| {
        format!("{:?} vs {:?}", h.f[i], d.f[i])
    }));
    out.extend(rows("g", n, &|i| bits20(&h.g[i]) == bits20(&d.g[i]), &|i| {
        format!("{:?} vs {:?}", h.g[i], d.g[i])
    }));
    out.extend(rows("p", n, &|i| bits20(&h.p[i]) == bits20(&d.p[i]), &|i| {
        format!("{:?} vs {:?}", h.p[i], d.p[i])
    }));
    out.extend(rows(
        "tr",
        n,
        &|i| h.tr[i].map(f32::to_bits) == d.tr[i].map(f32::to_bits),
        &|i| format!("{:?} vs {:?}", h.tr[i], d.tr[i]),
    ));
    out.extend(rows(
        "neff",
        n,
        &|i| {
            [h.neff_m[i], h.neff_i[i], h.neff_d[i]].map(f32::to_bits)
                == [d.neff_m[i], d.neff_i[i], d.neff_d[i]].map(f32::to_bits)
        },
        &|i| format!("{} vs {}", h.neff_m[i], d.neff_m[i]),
    ));
    if out.is_empty() {
        None
    } else {
        Some(out.join("\n    "))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Log2Table {
    /// built in hhalignment.cpp: `log(float)` resolves to `logf`
    Logf,
    /// built in hhhmm.cpp: `log` on a double argument
    Log,
}

/// In the parent test process: re-run `test` once per table variant in a child process and
/// return None. In a child: build that variant's table and return it.
fn table_process(test: &str) -> Option<Log2Table> {
    // the CRF splits columns over workers; results must not depend on the count
    hhsuite_fast::util::set_workers(3);
    if std::env::var_os("HHSF_LOG2_SITE").is_some() {
        // the dumps come from a source build of upstream (see util::Log2Reference)
        set_log2_reference(Log2Reference::SourceBuild);
    }
    match std::env::var("HHSF_LOG2_SITE").as_deref() {
        Ok("logf") => {
            assert_eq!(fast_log2_init(Log2Site::Alignment), Log2Site::Alignment);
            Some(Log2Table::Logf)
        }
        Ok("log") => {
            assert_eq!(fast_log2_init(Log2Site::Hhm), Log2Site::Hhm);
            Some(Log2Table::Log)
        }
        Ok(other) => panic!("HHSF_LOG2_SITE={other}: expected logf or log"),
        Err(_) => {
            let exe = std::env::current_exe().unwrap();
            for site in ["logf", "log"] {
                let st = std::process::Command::new(&exe)
                    .args([test, "--exact", "--nocapture", "--test-threads=1"])
                    .env("HHSF_LOG2_SITE", site)
                    .status()
                    .unwrap();
                assert!(st.success(), "{test} failed for fast_log2 table {site}");
            }
            None
        }
    }
}

/// The table variant the upstream process of this case used (see module docs).
fn case_table(case: &Path) -> Log2Table {
    let hhm_query = case.file_name().unwrap().to_str().unwrap().starts_with("hhm_");
    let n_in = read_hmm_dumps(case.join("q_read.dump").to_str().unwrap())[0].n_in;
    if hhm_query || n_in <= 1 {
        Log2Table::Log
    } else {
        Log2Table::Logf
    }
}

/// Outcome of one record: identical, blocked by the table variant (tr-only diff in a case
/// whose variant util does not use), or a real mismatch.
enum Outcome {
    Ok,
    Blocked,
    Bad(String),
}

fn classify(res: Option<String>, blocked_case: bool) -> Outcome {
    match res {
        None => Outcome::Ok,
        Some(e) if blocked_case && e.starts_with("tr:") && !e.contains('\n') => Outcome::Blocked,
        Some(e) => Outcome::Bad(e),
    }
}

/// Query after ReadQueryFile + NeutralizeTags, and the background `pb` current at that
/// point: reading an `.hhm` overwrites upstream's global `pb` with the file's NULL line,
/// which HMM::Read also stores in f[0].
fn read_query(case: &Path, par: &Parameters, m: &SubstMatrices) -> (Hmm, [f32; 20], bool) {
    let qr = read_hmm_dumps(case.join("q_read.dump").to_str().unwrap());
    let mut h = qr[0].to_hmm();
    let hhm_query = case.file_name().unwrap().to_str().unwrap().starts_with("hhm_");
    let pb = if hhm_query { h.f[0] } else { m.pb };
    let seq = query_seq(case);
    let tagged = seq.is_some();
    if let Some(s) = seq {
        h.seq = vec![s];
        h.nfirst = 0;
        if par.notags {
            pseudo::neutralize_tags(&mut h, &pb);
        }
    }
    (h, pb, tagged)
}

/// Templates come from a `_hhm` database (pdbdev) in the hhsearch `a3m_*` / `hhm_*` cases.
fn templates_from_hhm(case: &Path) -> bool {
    let n = case.file_name().unwrap().to_str().unwrap();
    n.starts_with("a3m_") || n.starts_with("hhm_")
}

#[test]
fn query_prepare_parity() {
    let Some(table) = table_process("query_prepare_parity") else { return };
    let par = Parameters::default();
    let m = SubstMatrices::new(par.matrix);
    let engine = CrfEngine::default_engine();
    let (mut ok, mut blocked, mut bad) = (0, 0, 0);
    for case in cases_with("q_prep.dump") {
        if case_table(&case) != table {
            continue;
        }
        let (mut h, pb, tagged) = read_query(&case, &par, &m);
        let qp = read_hmm_dumps(case.join("q_prep.dump").to_str().unwrap());
        let t0 = std::time::Instant::now();
        pseudo::prepare_query_hmm(&par, pseudo::FORMAT_HHM, &mut h, Some(engine), &m, &pb);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let variant = case_table(&case);
        let res = classify(diff(&h, &qp[0]), false);
        let tag = match res {
            Outcome::Ok => {
                ok += 1;
                "ok"
            }
            Outcome::Blocked => {
                blocked += 1;
                "blocked(tr, fast_log2 table)"
            }
            Outcome::Bad(e) => {
                bad += 1;
                eprintln!("q_prep MISMATCH {}: {e}", case.display());
                "MISMATCH"
            }
        };
        eprintln!(
            "q_prep {} L={} {ms:.1} ms table={variant:?} q_seq={tagged}: {tag}",
            case.display(),
            h.l
        );
    }
    eprintln!("q_prep: {ok} bit-identical, {blocked} table-variant blocked, {bad} mismatches (util table {table:?})");
    assert_eq!(bad + blocked, 0);
}

#[test]
fn template_prepare_parity() {
    let Some(table) = table_process("template_prepare_parity") else { return };
    let par = Parameters::default();
    let m = SubstMatrices::new(par.matrix);
    let (mut ok, mut blocked, mut bad) = (0usize, 0usize, 0usize);
    for case in cases_with("t_prep.dump") {
        if case_table(&case) != table {
            continue;
        }
        let blocked_case = false;
        // one query record per search round; template records are in round order
        let qs: Vec<Hmm> = read_hmm_dumps(case.join("q_prep.dump").to_str().unwrap())
            .iter()
            .map(|d| d.to_hmm())
            .collect();
        let (_, query_pb, _) = read_query(&case, &par, &m);
        let hhm_db = templates_from_hhm(&case);
        let tr = read_hmm_dumps(case.join("t_read.dump").to_str().unwrap());
        let tp = read_hmm_dumps(case.join("t_prep.dump").to_str().unwrap());
        assert_eq!(tr.len(), tp.len(), "{}", case.display());
        let (mut cok, mut cblocked, mut cbad, mut round) = (0, 0, 0, 0usize);
        for (r, p) in tr.iter().zip(&tp) {
            let pb = if hhm_db { r.f[0] } else { query_pb };
            let prep = |q: &Hmm| {
                let mut t = r.to_hmm();
                pseudo::prepare_template_hmm(&par, q, &mut t, pseudo::FORMAT_HHM, false, &m, &pb);
                diff(&t, p)
            };
            let mut res = classify(prep(&qs[round]), blocked_case);
            if matches!(res, Outcome::Bad(_)) && round + 1 < qs.len() {
                let next = classify(prep(&qs[round + 1]), blocked_case);
                if !matches!(next, Outcome::Bad(_)) {
                    round += 1;
                    res = next;
                }
            }
            match res {
                Outcome::Ok => cok += 1,
                Outcome::Blocked => cblocked += 1,
                Outcome::Bad(e) => {
                    if cbad < 3 {
                        eprintln!("t_prep MISMATCH {} {}: {e}", case.display(), r.name);
                    }
                    cbad += 1;
                }
            }
        }
        eprintln!(
            "t_prep {}: {cok} ok, {cblocked} table-variant blocked, {cbad} mismatches, rounds {}",
            case.display(),
            round + 1
        );
        ok += cok;
        blocked += cblocked;
        bad += cbad;
    }
    eprintln!("t_prep: {ok} bit-identical, {blocked} table-variant blocked, {bad} mismatches (util table {table:?})");
    assert_eq!(bad + blocked, 0);
}

#[test]
fn prefilter_profile_parity() {
    if table_process("prefilter_profile_parity").is_none() {
        return;
    }
    let par = Parameters::default();
    let m = SubstMatrices::new(par.matrix);
    let engine = CrfEngine::default_engine();
    let (mut ok, mut bad) = (0, 0);
    for case in cases_with("q_prefilter.dump") {
        let (h, pb, _) = read_query(&case, &par, &m);
        let qf = read_hmm_dumps(case.join("q_prefilter.dump").to_str().unwrap());
        let pf = pseudo::prefilter_profile(&par, &h, Some(engine), &m, &pb);
        match diff(&pf, &qf[0]) {
            None => ok += 1,
            Some(e) => {
                bad += 1;
                eprintln!("q_prefilter MISMATCH {}: {e}", case.display());
            }
        }
    }
    eprintln!("q_prefilter: {ok} bit-identical, {bad} mismatches");
    assert_eq!(bad, 0);
}

/// Apply the hhsearch command-line flags of an option case (subset relevant here).
fn apply_args(par: &mut Parameters, args: &str) {
    use hhsuite_fast::params::AdmixMode;
    let a: Vec<&str> = args.split_whitespace().collect();
    let mut i = 0;
    while i < a.len() {
        let val = || a[i + 1];
        let f = |s: &str| s.parse::<f64>().unwrap();
        let mut take = true;
        match a[i] {
            "-nocontxt" => {
                par.nocontxt = true;
                take = false;
            }
            "-pc_hhm_nocontxt_mode" => par.pc_hhm_nocontext_mode = val().parse().unwrap(),
            "-pc_hhm_nocontxt_a" => par.pc_hhm_nocontext_a = f(val()) as f32,
            "-pc_hhm_nocontxt_b" => par.pc_hhm_nocontext_b = f(val()) as f32,
            "-pc_hhm_nocontxt_c" => par.pc_hhm_nocontext_c = f(val()) as f32,
            "-pc_hhm_contxt_mode" => {
                par.pc_hhm_context_engine.admix = match val() {
                    "1" => AdmixMode::Constant,
                    "2" => AdmixMode::HHsearch,
                    "3" => AdmixMode::CSBlast,
                    m => panic!("admix mode {m}"),
                }
            }
            "-pc_hhm_contxt_a" => par.pc_hhm_context_engine.pca = f(val()),
            "-pc_hhm_contxt_b" => par.pc_hhm_context_engine.pcb = f(val()),
            "-pc_hhm_contxt_c" => par.pc_hhm_context_engine.pcc = f(val()),
            "-sc" => par.columnscore = val().parse().unwrap(),
            "-gapb" => par.gapb = (f(val()) as f32).max(0.01),
            "-gapd" => par.gapd = f(val()) as f32,
            "-gape" => par.gape = f(val()) as f32,
            o => panic!("option case flag {o} not handled by the test"),
        }
        i += if take { 2 } else { 1 };
    }
}

#[test]
fn option_cases_parity() {
    let Some(table) = table_process("option_cases_parity") else { return };
    let m = SubstMatrices::new(0);
    let engine = CrfEngine::default_engine();
    let (mut ok, mut blocked, mut bad, mut ncases) = (0usize, 0usize, 0usize, 0usize);
    for r in roots() {
        let mut cases: Vec<PathBuf> = std::fs::read_dir(&r)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.join("args").is_file())
            .collect();
        cases.sort();
        for case in cases {
            if !case.join("t_prep.dump").is_file() {
                eprintln!("skipping incomplete option case {}", case.display());
                continue;
            }
            ncases += 1;
            let mut par = Parameters::default();
            let args = std::fs::read_to_string(case.join("args")).unwrap();
            apply_args(&mut par, &args);
            if case_table(&case) != table {
            continue;
        }
        let blocked_case = false;
            let (mut q, pb, _) = read_query(&case, &par, &m);
            let qp = read_hmm_dumps(case.join("q_prep.dump").to_str().unwrap());
            let engine = if par.nocontxt { None } else { Some(engine) };
            pseudo::prepare_query_hmm(&par, pseudo::FORMAT_HHM, &mut q, engine, &m, &pb);
            let mut record = |res: Option<String>, what: &str| match classify(res, blocked_case) {
                Outcome::Ok => ok += 1,
                Outcome::Blocked => blocked += 1,
                Outcome::Bad(e) => {
                    if bad < 5 {
                        eprintln!("{what} MISMATCH {} [{}]: {e}", case.display(), args.trim());
                    }
                    bad += 1;
                }
            };
            record(diff(&q, &qp[0]), "q_prep");
            let mut q_up = qp[0].to_hmm();
            // not part of the dump; set by PrepareQueryHMM for -sc 5
            q_up.divided_by_local_bg_freqs = q.divided_by_local_bg_freqs;
            let tr = read_hmm_dumps(case.join("t_read.dump").to_str().unwrap());
            let tp = read_hmm_dumps(case.join("t_prep.dump").to_str().unwrap());
            assert_eq!(tr.len(), tp.len());
            for (r, p) in tr.iter().zip(&tp) {
                let mut t = r.to_hmm();
                let tpb = r.f[0]; // templates read from the _hhm database
                pseudo::prepare_template_hmm(&par, &q_up, &mut t, pseudo::FORMAT_HHM, false, &m, &tpb);
                record(diff(&t, p), "t_prep");
            }
            eprintln!(
                "option case {} [{}]: {} templates",
                case.display(),
                args.trim(),
                tr.len()
            );
        }
    }
    eprintln!("options: {ncases} cases, {ok} records bit-identical, {blocked} table-variant blocked, {bad} mismatches");
    assert_eq!(bad + blocked, 0);
}
