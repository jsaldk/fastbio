//! Bit-parity tests of the Viterbi search, hit scoring and MAC realignment against dumps of the
//! instrumented upstream build.
//!
//! Inputs: `HHSF_HARNESS_W3` (default /var/tmp/hhsuite-fast/harness-w3) holding one directory per
//! case with `q_prep`, `t_prep`, `q_realign`, `t_realign`, `vit`, `hits_scored`, `hits_realigned`,
//! `hits_final`, `hits_final_post` dumps, and `HHSF_DATA` (default /var/tmp/hhsuite-fast/data) for
//! the cs219 ffindex indices (entry order and sequence lengths). Skips when absent.
//!
//! The `fast_log2` table is process-global and, in the source build the dumps come from
//! (`util::Log2Reference::SourceBuild`), built by whichever upstream site runs first: an
//! hhm query or single-sequence a3m builds it in hhhmm.cpp (double `log`), a multi-sequence a3m
//! query in hhalignment.cpp (`logf`). The test therefore re-runs itself once per variant in a
//! child process, and each child checks only the cases that used its variant.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use hhsuite_fast::hit::{Hit, HitList};
use hhsuite_fast::hmm::dump::{read_hit_dumps, read_hmm_dumps, HitDump};
use hhsuite_fast::hmm::Hmm;
use hhsuite_fast::params::{Parameters, MINCOLS_REALIGN};
use hhsuite_fast::posterior;
use hhsuite_fast::util::{fast_log2_init, set_log2_reference, Log2Reference, Log2Site};
use hhsuite_fast::viterbi::{self, DbEntry};

fn harness_dir() -> PathBuf {
    PathBuf::from(std::env::var("HHSF_HARNESS_W3").unwrap_or_else(|_| "/var/tmp/hhsuite-fast/harness-w3".into()))
}
fn data_dir() -> PathBuf {
    PathBuf::from(std::env::var("HHSF_DATA").unwrap_or_else(|_| "/var/tmp/hhsuite-fast/data".into()))
}

/// ffindex index: (name, length) in file order.
fn read_ffindex(path: &Path) -> Vec<(String, i32)> {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .lines()
        .map(|l| {
            let c: Vec<&str> = l.split('\t').collect();
            (c[0].to_string(), c[2].parse().unwrap())
        })
        .collect()
}

struct Case {
    dir: PathBuf,
    par: Parameters,
    q: Hmm,
    templates: HashMap<String, Hmm>,
    /// (entry name, sequence_length) in upstream's pre-sort order
    order: Vec<(String, i32)>,
}

fn s(p: &Path) -> String {
    p.to_str().unwrap().to_string()
}

fn load_case(name: &str) -> Case {
    let dir = harness_dir().join(name);
    let cmd = std::fs::read_to_string(dir.join("out.hhr")).unwrap();
    let cmdline = cmd.lines().find(|l| l.starts_with("Command")).unwrap().to_string();
    let db = cmdline.split_whitespace().skip_while(|w| *w != "-d").nth(1).unwrap().to_string();
    let blits = name.starts_with("blits_");
    let mut par = Parameters { threads: 1, ..Default::default() };
    let cs219 = read_ffindex(&data_dir().join(format!("{db}_cs219.ffindex")));
    par.dbsize = cs219.len() as i32;
    let order: Vec<(String, i32)> = if blits {
        par.prefilter = true;
        par.early_stopping_filter = true;
        par.filter_thresh = 0.01;
        let len: HashMap<&str, i32> = cs219.iter().map(|(n, l)| (n.as_str(), *l - 1)).collect();
        let mut seen = std::collections::HashSet::new();
        std::fs::read_to_string(dir.join("pre2_kept.dump"))
            .unwrap()
            .lines()
            .filter_map(|l| {
                let n = l.split('\t').nth(2).unwrap().to_string();
                seen.insert(n.clone()).then(|| (n.clone(), len[n.as_str()]))
            })
            .collect()
    } else {
        cs219.clone()
    };
    let qd = read_hmm_dumps(&s(&dir.join("q_prep.dump")));
    let mut q = qd.last().unwrap().to_hmm();
    q.file = q.name.clone();
    let mut templates = HashMap::new();
    for d in read_hmm_dumps(&s(&dir.join("t_prep.dump"))) {
        let mut t = d.to_hmm();
        t.file = t.name.clone();
        templates.insert(t.name.clone(), t);
    }
    Case { dir, par, q, templates, order }
}

fn cases() -> Vec<String> {
    let dir = harness_dir();
    if !dir.is_dir() || !data_dir().is_dir() {
        return vec![];
    }
    let mut v: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|n| n.starts_with("a3m_") || n.starts_with("hhm_") || n.starts_with("a3mdb_") || n.starts_with("blits_n1_"))
        .collect();
    v.sort();
    v
}

/// Compare one hit with its dump record; `irep` is skipped for vit dumps (uninitialised upstream).
fn hit_diffs(h: &Hit, d: &HitDump, check_irep: bool, check_stats: bool) -> Vec<String> {
    let mut out = vec![];
    macro_rules! chk {
        ($a:expr, $b:expr, $what:expr) => {
            if $a != $b {
                out.push(format!("{} {:?} != {:?}", $what, $a, $b));
            }
        };
    }
    chk!(h.name.as_str(), d.name.as_str(), "name");
    chk!(h.file.as_str(), d.file.as_str(), "file");
    if check_irep {
        chk!(h.irep, d.irep, "irep");
    }
    chk!(h.score.to_bits(), d.score.to_bits(), "score");
    chk!(h.score_ss.to_bits(), d.score_ss.to_bits(), "score_ss");
    chk!(h.score_aass.to_bits(), d.score_aass.to_bits(), "score_aass");
    if check_stats {
        chk!(h.pval.to_bits(), d.pval.to_bits(), "Pval");
        chk!(h.log_pval.to_bits(), d.log_pval.to_bits(), "logPval");
        chk!(h.eval.to_bits(), d.eval.to_bits(), "Eval");
        chk!(h.log_eval.to_bits(), d.log_eval.to_bits(), "logEval");
        chk!(h.probab.to_bits(), d.probab.to_bits(), "Probab");
    }
    chk!(h.i1, d.i1, "i1");
    chk!(h.i2, d.i2, "i2");
    chk!(h.j1, d.j1, "j1");
    chk!(h.j2, d.j2, "j2");
    chk!(h.matched_cols, d.matched_cols, "matched_cols");
    chk!(h.nsteps, d.nsteps, "nsteps");
    chk!(h.sum_of_probs.to_bits(), d.sum_of_probs.to_bits(), "sum_of_probs");
    let steps: Vec<(i32, i32, i32)> =
        (1..=h.nsteps as usize).rev().map(|k| (h.i[k], h.j[k], h.states[k] as i32)).collect();
    chk!(steps, d.steps, "steps");
    out
}

/// Compare a hit list with a dump; returns (identical records, mismatching records).
fn compare_list(case: &str, tag: &str, hits: &[Hit], dumps: &[HitDump], check_irep: bool, check_stats: bool) -> (usize, usize) {
    let mut bad = 0;
    if hits.len() != dumps.len() {
        eprintln!("{case} {tag}: {} hits vs {} dump records", hits.len(), dumps.len());
        bad += hits.len().abs_diff(dumps.len());
    }
    let mut ok = 0;
    for (k, (h, d)) in hits.iter().zip(dumps).enumerate() {
        let diffs = hit_diffs(h, d, check_irep, check_stats);
        if diffs.is_empty() {
            ok += 1;
        } else {
            bad += 1;
            if bad <= 5 {
                eprintln!("{case} {tag} #{k} {}: {}", d.name, diffs.join("; "));
            }
        }
    }
    (ok, bad)
}

/// Template provider for realignment: serves the upstream `t_realign` dump records in execution
/// order, checking that the requested entry matches.
struct DumpTemplates {
    recs: Vec<Hmm>,
    next: usize,
}

impl posterior::RealignTemplates for DumpTemplates {
    fn template(&mut self, hit: &Hit, _q: &Hmm) -> Hmm {
        let t = self.recs.get(self.next).unwrap_or_else(|| panic!("no t_realign record left for {}", hit.name)).clone();
        assert_eq!(t.name, hit.name, "t_realign record {} out of order", self.next);
        self.next += 1;
        t
    }
}

/// The `fast_log2` table variant the upstream process of `case` built (see module docs).
fn case_site(case: &str) -> Log2Site {
    let n_in = read_hmm_dumps(&s(&harness_dir().join(case).join("q_read.dump")))[0].n_in;
    if case.starts_with("hhm_") || n_in <= 1 {
        Log2Site::Hhm
    } else {
        Log2Site::Alignment
    }
}

/// In the parent process: re-run `test` once per table variant in a child process and return
/// None. In a child: build that variant's table and return it.
fn table_process(test: &str) -> Option<Log2Site> {
    let site = match std::env::var("HHSF_LOG2_SITE").as_deref() {
        Ok("logf") => Log2Site::Alignment,
        Ok("log") => Log2Site::Hhm,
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
            return None;
        }
    };
    // the dumps come from a source build of upstream (see util::Log2Reference)
    set_log2_reference(Log2Reference::SourceBuild);
    assert_eq!(fast_log2_init(site), site);
    Some(site)
}

#[test]
fn dp_parity_all_cases() {
    let cases = cases();
    if cases.is_empty() {
        eprintln!("dp_parity: harness or data dir missing, skipping");
        return;
    }
    let Some(site) = table_process("dp_parity_all_cases") else { return };
    let mut total_bad = 0;
    for name in cases.into_iter().filter(|c| case_site(c) == site) {
        let c = load_case(&name);
        let entries: Vec<DbEntry> = c
            .order
            .iter()
            .map(|(n, len)| DbEntry {
                name: n,
                seq_len: *len,
                hmm: c.templates.get(n).unwrap_or_else(|| panic!("{name}: no t_prep for {n}")),
            })
            .collect();

        // (a) Viterbi, all altali passes
        let hits = viterbi::search(&c.par, &c.q, &entries);
        let vit = read_hit_dumps(&s(&c.dir.join("vit.dump")));
        let (va, vb) = compare_list(&name, "vit", &hits, &vit, false, false);

        // (b) sorting, P-values, E-values
        let mut list = HitList::new();
        list.n_searched = c.order.len() as i32;
        list.push_all(hits);
        list.sort_list();
        list.calculate_pvalues(&c.q, c.par.loc, c.par.ssm, c.par.ssw);
        if c.par.prefilter {
            list.calculate_hhblits_evalues(&c.q, c.par.dbsize, c.par.alphaa, c.par.alphab, c.par.alphac, c.par.prefilter_evalue_thresh);
        }
        let scored = read_hit_dumps(&s(&c.dir.join("hits_scored.dump")));
        let (sa, sb) = compare_list(&name, "hits_scored", &list.hits, &scored, true, true);

        // (c) premerge + MAC realignment, then deletion of short alignments
        let q_realign: Vec<Hmm> = read_hmm_dumps(&s(&c.dir.join("q_realign.dump"))).iter().map(|d| d.to_hmm()).collect();
        let mut prepared = c.q.clone();
        posterior::prepare_query(&mut prepared);
        let q0_ok = hmm_bits_equal(&prepared, &q_realign[0]);
        let mut templates = DumpTemplates {
            recs: read_hmm_dumps(&s(&c.dir.join("t_realign.dump"))).iter().map(|d| d.to_hmm()).collect(),
            next: 0,
        };
        let mut q = q_realign[0].clone();
        let mut next_q = 1;
        posterior::premerge(&c.par, &mut q, &mut list, &mut templates, &mut |_hit: &Hit, q: &mut Hmm| {
            *q = q_realign[next_q].clone();
            next_q += 1;
        });
        // each premerge merge rebuilds the query; the last rebuilt query is used by perform_realign
        assert_eq!(next_q, q_realign.len(), "{name}: premerge count");
        posterior::realign_selected(&c.par, &mut q, &mut list, &mut templates);
        let before_deletion = list.hits.clone();
        posterior::delete_short_alignments(&c.par, &mut list, MINCOLS_REALIGN);
        assert_eq!(templates.next, templates.recs.len(), "{name}: unused t_realign records");
        let realigned = read_hit_dumps(&s(&c.dir.join("hits_realigned.dump")));
        let (ra, rb) = compare_list(&name, "hits_realigned", &before_deletion, &realigned, true, true);
        let fin = read_hit_dumps(&s(&c.dir.join("hits_final.dump")));
        let (fa, fb) = compare_list(&name, "hits_final", &list.hits, &fin, true, true);
        let (pa, pb) = compare_post(&name, &list.hits, &c.dir.join("hits_final_post.dump"));

        eprintln!(
            "{name}: vit {va} ok/{vb} bad; scored {sa}/{sb}; realigned {ra}/{rb}; final {fa}/{fb}; final S+P_posterior {pa}/{pb}; q_realign derived from q_prep {}",
            if q0_ok { "identical" } else { "DIFFERS" }
        );
        total_bad += vb + sb + rb + fb + pb + (!q0_ok) as usize;
    }
    assert_eq!(total_bad, 0, "parity mismatches");
}

fn hmm_bits_equal(a: &Hmm, b: &Hmm) -> bool {
    let bits = |v: &[[f32; 7]]| v.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>();
    let pbits = |v: &[[f32; 20]]| v.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>();
    a.l == b.l && a.trans_lin == b.trans_lin && bits(&a.tr) == bits(&b.tr) && pbits(&a.p) == pbits(&b.p)
}

/// Compare per-step S and P_posterior with the `hits_final_post` dump.
fn compare_post(case: &str, hits: &[Hit], path: &Path) -> (usize, usize) {
    let text = std::fs::read_to_string(path).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    let (mut ok, mut bad) = (0, hits.len().abs_diff(lines.len()));
    for (h, l) in hits.iter().zip(&lines) {
        let c: Vec<&str> = l.split('\t').collect();
        let mut want = vec![c[1].to_string(), c[2].to_string(), c[3].to_string()];
        want.extend(c[4..].iter().map(|x| x.to_string()));
        let mut got = vec![h.name.clone(), h.irep.to_string(), h.nsteps.to_string()];
        for k in (1..=h.nsteps as usize).rev() {
            let pp = match &h.p_posterior {
                Some(p) => format!("{:08x}", p[k].to_bits()),
                None => "-".to_string(),
            };
            got.push(format!("{:08x}:{:08x}:{}", h.s[k].to_bits(), h.s_ss[k].to_bits(), pp));
        }
        if got == want {
            ok += 1;
        } else {
            bad += 1;
            if bad <= 3 {
                let k = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(0);
                eprintln!("{case} post {}: field {k}: {:?} != {:?}", h.name, got.get(k), want.get(k));
            }
        }
    }
    (ok, bad)
}
