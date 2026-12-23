//! Bit-parity of the `.hhm` reader, A3M -> HMM construction, `hhmake` and the
//! MergeMasterSlave / a3m writer against upstream HH-suite 3.3.0.
//!
//! Roots (missing roots are skipped with a message so `cargo test` passes anywhere):
//! - `HHSF_HARNESS`    (default /var/tmp/hhsuite-fast/harness): q_read / t_read dumps
//! - `HHSF_HARNESS_W1` (default /var/tmp/hhsuite-fast/harness-w1): `hhmake_ref/*.hhm`
//!   (upstream `hhmake -v 0 -i X -o Y`) and `merge_<case>/` (hhblits rerun with the
//!   `merge_hits` dump of every hit passed to `Qali->MergeMasterSlave`)
//! - `HHSF_DATA`       (default /var/tmp/hhsuite-fast/data): databases and queries
//!
//! `fast_log2` uses one process-global table whose variant is chosen by the first
//! upstream call site (in the source build the dumps come from, hhalignment.cpp: logf,
//! hhhmm.cpp: log; see `util::Log2Reference`). To reproduce each
//! upstream process, every job runs in a fresh child process (this test binary
//! re-executed on the ignored `child` test) where the port's own call order picks the
//! table, exactly as upstream did.

use hhsuite_fast::alignment::{Alignment, MergeHit};
use hhsuite_fast::ffindex::FFindexDatabase;
use hhsuite_fast::hhm::{hhmake, hhmake_params, read_query, template_from_entry};
use hhsuite_fast::hmm::dump::{read_hmm_dumps, HmmDump};
use hhsuite_fast::hmm::Hmm;
use hhsuite_fast::matrices::SubstMatrices;
use hhsuite_fast::params::{Parameters, MAXSEQDIS};
use hhsuite_fast::util::{fast_log2_init, fast_log2_site, set_log2_reference, Log2Reference, Log2Site};
use std::path::{Path, PathBuf};
use std::process::Command;

fn root(var: &str, def: &str) -> Option<PathBuf> {
    let p = PathBuf::from(std::env::var(var).unwrap_or_else(|_| def.to_string()));
    if p.is_dir() {
        Some(p)
    } else {
        eprintln!("skipping: {var}={} missing", p.display());
        None
    }
}
fn harness() -> Option<PathBuf> {
    root("HHSF_HARNESS", "/var/tmp/hhsuite-fast/harness")
}
fn harness_w1() -> Option<PathBuf> {
    root("HHSF_HARNESS_W1", "/var/tmp/hhsuite-fast/harness-w1")
}
fn data() -> Option<PathBuf> {
    root("HHSF_DATA", "/var/tmp/hhsuite-fast/data")
}

/// Query name of a harness case (`a3m_<q>`, `hhm_<q>`, `a3mdb_<q>`, `blits_n<k>_<q>`).
fn query_of(case: &str) -> String {
    let rest = case.split_once('_').unwrap().1;
    if case.starts_with("blits") {
        rest.split_once('_').unwrap().1.to_string()
    } else {
        rest.to_string()
    }
}

/// Upstream parameters of the harness runs (hhblits sets Ndiff=1000).
fn params_for(case: &str) -> Parameters {
    let mut p = Parameters::default();
    if case.starts_with("blits") {
        p.ndiff = 1000;
    }
    p
}

/// Compare the fields HMM::Read / FrequenciesAndTransitions produce. Returns a
/// mismatch description or None.
fn compare(h: &Hmm, d: &HmmDump) -> Option<String> {
    if h.l != d.l {
        return Some(format!("L {} vs {}", h.l, d.l));
    }
    if h.neff_hmm.to_bits() != d.neff_hmm.to_bits() {
        return Some(format!("Neff_HMM {} vs {}", h.neff_hmm, d.neff_hmm));
    }
    for i in 1..=h.l {
        for a in 0..20 {
            if h.f[i][a].to_bits() != d.f[i][a].to_bits() {
                return Some(format!("f[{i}][{a}] {} vs {}", h.f[i][a], d.f[i][a]));
            }
        }
    }
    for i in 0..=h.l {
        for a in 0..7 {
            if h.tr[i][a].to_bits() != d.tr[i][a].to_bits() {
                return Some(format!("tr[{i}][{a}] {} vs {}", h.tr[i][a], d.tr[i][a]));
            }
        }
        for (nm, x, y) in [("M", &h.neff_m, &d.neff_m), ("I", &h.neff_i, &d.neff_i), ("D", &h.neff_d, &d.neff_d)] {
            if x[i].to_bits() != y[i].to_bits() {
                return Some(format!("Neff_{nm}[{i}] {} vs {}", x[i], y[i]));
            }
        }
    }
    None
}

fn report(tag: &str, results: &[(String, Option<String>)]) -> usize {
    let bad: Vec<_> = results.iter().filter(|r| r.1.is_some()).collect();
    println!("RESULT {tag}: {} / {} bit-identical", results.len() - bad.len(), results.len());
    for (n, m) in bad.iter().take(10) {
        println!("  MISMATCH {n}: {}", m.as_ref().unwrap());
    }
    bad.len()
}

fn job_query(case: &str) -> usize {
    let (h, d) = (harness().unwrap(), data().unwrap());
    let qname = query_of(case);
    let ext = if case.starts_with("hhm_") { "hhm" } else { "a3m" };
    let par = params_for(case);
    let m = SubstMatrices::new(par.matrix);
    let mut pb = m.pb;
    let path = d.join("queries").join(format!("{qname}.{ext}"));
    let (hmm, _) = read_query(&par, path.to_str().unwrap(), MAXSEQDIS, &mut pb, &m);
    let dumps = read_hmm_dumps(h.join(case).join("q_read.dump").to_str().unwrap());
    report(&format!("q_read {case}"), &[(qname, compare(&hmm, &dumps[0]))])
}

fn job_templates(case: &str) -> usize {
    let (h, d) = (harness().unwrap(), data().unwrap());
    let a3mdb = case.starts_with("a3mdb");
    let par = params_for(case);
    let m = SubstMatrices::new(par.matrix);
    let mut pb = m.pb;
    // Upstream reads the query first; for an a3m query that may fix the fast_log2 table.
    let qname = query_of(case);
    let qext = if case.starts_with("hhm_") { "hhm" } else { "a3m" };
    let qpath = d.join("queries").join(format!("{qname}.{qext}"));
    read_query(&par, qpath.to_str().unwrap(), MAXSEQDIS, &mut pb.clone(), &m);
    if fast_log2_site().is_none() {
        // PrepareQueryHMM -> AddTransitionPseudocounts (hhhmm.cpp) is the next caller.
        fast_log2_init(Log2Site::Hhm);
    }
    let db = if a3mdb { "pdbdevnoh_a3m" } else { "pdbdev_hhm" };
    let ff = FFindexDatabase::open(
        d.join(format!("{db}.ffdata")).to_str().unwrap(),
        d.join(format!("{db}.ffindex")).to_str().unwrap(),
        false,
    );
    let dumps = read_hmm_dumps(h.join(case).join("t_read.dump").to_str().unwrap());
    let mut res = Vec::new();
    for dmp in &dumps {
        let e = ff.entry_by_name(&dmp.name).unwrap_or_else(|| panic!("{} not in {db}", dmp.name));
        let (t, format) = template_from_entry(&par, ff.data(e), &dmp.name, true, &mut pb, &m);
        assert_eq!(format, 0);
        res.push((dmp.name.clone(), compare(&t, dmp)));
    }
    report(&format!("t_read {case} ({db})"), &res)
}

/// hhmake on one input; compares with the upstream reference ignoring COM and DATE.
fn job_hhmake(input: &str, reference: &str) -> usize {
    let par = hhmake_params();
    let out = hhmake(&par, input, &[], "");
    let refb = std::fs::read(reference).unwrap();
    let strip = |b: &[u8]| -> Vec<Vec<u8>> {
        b.split(|&c| c == b'\n')
            .filter(|l| !l.starts_with(b"COM   ") && !l.starts_with(b"DATE  "))
            .map(|l| l.to_vec())
            .collect()
    };
    let (a, b) = (strip(&out), strip(&refb));
    let mism = if a == b {
        None
    } else {
        let n = a.iter().zip(b.iter()).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()));
        Some(format!(
            "line {n}: ours {:?} upstream {:?}",
            a.get(n).map(|l| String::from_utf8_lossy(l).into_owned()),
            b.get(n).map(|l| String::from_utf8_lossy(l).into_owned())
        ))
    };
    report(&format!("hhmake {input}"), &[(input.to_string(), mism)])
}

/// One `merge_hits` dump record: a call boundary or a merged hit.
enum MergeEvent {
    /// start of a mergeHitsToQuery call with its cov_tot
    Begin(i32),
    Hit { name: String, i1: i32, i2: i32, j1: i32, j2: i32, path: Vec<(i32, i32)>, interim: bool },
    End,
}

fn read_merge_dump(path: &Path) -> Vec<MergeEvent> {
    let text = std::fs::read_to_string(path).unwrap();
    let mut ev = Vec::new();
    let mut lines = text.lines();
    while let Some(l) = lines.next() {
        let c: Vec<&str> = l.split('\t').collect();
        match c[0] {
            "MBEGIN" => ev.push(MergeEvent::Begin(c[1].parse().unwrap())),
            "MEND" => ev.push(MergeEvent::End),
            "MHIT" => {
                let steps = lines.next().unwrap();
                let path = steps
                    .split('\t')
                    .skip(1)
                    .map(|s| {
                        let v: Vec<i32> = s.split(':').map(|x| x.parse().unwrap()).collect();
                        (v[0], v[1])
                    })
                    .collect();
                ev.push(MergeEvent::Hit {
                    name: c[1].to_string(),
                    i1: c[2].parse().unwrap(),
                    i2: c[3].parse().unwrap(),
                    j1: c[4].parse().unwrap(),
                    j2: c[5].parse().unwrap(),
                    interim: c[6] == "1",
                    path,
                });
            }
            other => panic!("unknown merge dump record {other}"),
        }
    }
    ev
}

/// Replays HHblits::mergeHitsToQuery from the dumped hits and compares Qali's a3m.
fn job_merge(case: &str) -> usize {
    let (w1, d) = (harness_w1().unwrap(), data().unwrap());
    let dir = w1.join(case);
    let qname = std::fs::read_to_string(dir.join("query")).unwrap().trim().to_string();
    let mut par = params_for("blits");
    let m = SubstMatrices::new(par.matrix);
    let mut pb = m.pb;
    let qpath = d.join("queries").join(format!("{qname}.a3m"));
    let (mut q, mut qali) = read_query(&par, qpath.to_str().unwrap(), MAXSEQDIS, &mut pb, &m);
    let ff = FFindexDatabase::open(
        d.join("pdbdevnoh_a3m.ffdata").to_str().unwrap(),
        d.join("pdbdevnoh_a3m.ffindex").to_str().unwrap(),
        false,
    );
    par.nseqdis = par.nseqdis.min(MAXSEQDIS as i32 - 3 - par.showcons as i32);
    let mut cov_tot = 0;
    let mut nmerged = 0;
    for e in read_merge_dump(&dir.join("merge_hits.dump")) {
        match e {
            MergeEvent::Begin(c) => {
                let exp = ((25.0f32 / qali.l as f32 * 100.0) as f64 + 0.5) as i32;
                cov_tot = exp.min(70).max(par.coverage);
                assert_eq!(cov_tot, c, "cov_tot");
            }
            MergeEvent::Hit { name, i1, i2, j1, j2, path, interim } => {
                let ent = ff.entry_by_name(&name).unwrap_or_else(|| panic!("{name} not in db"));
                let raw = ff.data(ent);
                let end = raw.iter().rposition(|&b| b != 0).map_or(0, |p| p + 1);
                let mut tali = Alignment::read(&raw[..end], &name, &par);
                tali.compress(&name, par.m_template);
                tali.n_filtered =
                    tali.filter(par.max_seqid_db, &m.s, par.coverage_db, par.qid_db, par.qsc_db, par.ndiff_db);
                if interim {
                    qali.n_filtered = qali.filter(par.max_seqid, &m.s, cov_tot, par.qid, par.qsc, par.ndiff);
                    qali.shrink();
                }
                qali.merge_master_slave(&MergeHit { i1, i2, j1, j2, path: &path }, &tali);
                nmerged += 1;
            }
            MergeEvent::End => {
                qali.compress("merged A3M file", 1);
                qali.filter_for_display(par.max_seqid, par.mark, &m.s, par.coverage, par.qid, par.qsc, par.nseqdis);
                qali.n_filtered = qali.filter(par.max_seqid, &m.s, cov_tot, par.qid, par.qsc, par.ndiff);
                qali.frequencies_and_transitions(&mut q, par.wg, &par, MAXSEQDIS, &pb, &m.sim);
            }
        }
    }
    let ours = qali.write_a3m();
    let theirs = std::fs::read(dir.join("out.a3m")).unwrap();
    let mism = if ours == theirs {
        None
    } else {
        let a: Vec<&[u8]> = ours.split(|&c| c == b'\n').collect();
        let b: Vec<&[u8]> = theirs.split(|&c| c == b'\n').collect();
        let n = a.iter().zip(b.iter()).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()));
        Some(format!("{} vs {} lines; first diff at line {n}", a.len(), b.len()))
    };
    report(&format!("merge {case} ({nmerged} hits merged)"), &[(case.to_string(), mism)])
}

/// Child entry point: runs the job named in HHSF_W1_JOB in this fresh process.
#[test]
#[ignore]
fn child() {
    let Ok(job) = std::env::var("HHSF_W1_JOB") else { return };
    // the dumps come from a source build of upstream (see util::Log2Reference)
    set_log2_reference(Log2Reference::SourceBuild);
    let (kind, arg) = job.split_once(':').unwrap();
    let bad = match kind {
        "query" => job_query(arg),
        "templates" => job_templates(arg),
        "hhmake" => {
            let (i, r) = arg.split_once('|').unwrap();
            job_hhmake(i, r)
        }
        "merge" => job_merge(arg),
        _ => panic!("unknown job {job}"),
    };
    assert_eq!(bad, 0, "{job}: {bad} mismatches");
}

/// Runs `jobs` in child processes; returns (passed, failed) and prints child output.
fn run_jobs(jobs: &[String], verbose: bool) -> (usize, usize) {
    let exe = std::env::current_exe().unwrap();
    let (mut ok, mut bad) = (0, 0);
    for j in jobs {
        let out = Command::new(&exe)
            .args(["--ignored", "--exact", "child", "--nocapture", "--test-threads=1"])
            .env("HHSF_W1_JOB", j)
            .output()
            .unwrap();
        let so = String::from_utf8_lossy(&out.stdout);
        // libtest prints "test child ... " without a newline before the first output line
        let lines: Vec<&str> = so
            .lines()
            .filter_map(|l| l.find("RESULT").or_else(|| l.find("  MISMATCH")).map(|p| &l[p..]))
            .collect();
        if out.status.success() {
            ok += 1;
            if verbose {
                lines.iter().for_each(|l| println!("{l}"));
            }
        } else {
            bad += 1;
            lines.iter().for_each(|l| println!("{l}"));
            if lines.is_empty() {
                println!("FAILED {j}: {}", String::from_utf8_lossy(&out.stderr).lines().rev().take(5).collect::<Vec<_>>().join(" | "));
            }
        }
    }
    (ok, bad)
}

fn cases(prefix: &str) -> Vec<String> {
    let Some(h) = harness() else { return vec![] };
    let mut v: Vec<String> = std::fs::read_dir(h)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with(prefix))
        .collect();
    v.sort();
    v
}

#[test]
fn hhm_reader_and_a3m_to_hmm() {
    if harness().is_none() || data().is_none() {
        return;
    }
    let mut jobs: Vec<String> = Vec::new();
    for c in cases("hhm_").iter().chain(cases("a3m_").iter()) {
        jobs.push(format!("query:{c}"));
        jobs.push(format!("templates:{c}"));
    }
    for c in cases("blits_") {
        jobs.push(format!("query:{c}"));
    }
    for c in cases("a3mdb_") {
        jobs.push(format!("query:{c}"));
        jobs.push(format!("templates:{c}"));
    }
    let (ok, bad) = run_jobs(&jobs, true);
    println!("hhm/a3m parity jobs: {ok} passed, {bad} failed");
    assert_eq!(bad, 0);
}

#[test]
fn hhmake_byte_identical() {
    let (Some(w1), Some(d)) = (harness_w1(), data()) else { return };
    let refdir = w1.join("hhmake_ref");
    if !refdir.is_dir() {
        eprintln!("skipping: {} missing", refdir.display());
        return;
    }
    let mut jobs = Vec::new();
    let mut files: Vec<_> = std::fs::read_dir(d.join("pdbdev_a3m_files")).unwrap().map(|e| e.unwrap().path()).collect();
    files.sort();
    for f in files {
        let n = f.file_name().unwrap().to_string_lossy().into_owned();
        jobs.push(format!("hhmake:{}|{}", f.display(), refdir.join(format!("{n}.hhm")).display()));
    }
    let mut qs: Vec<_> = std::fs::read_dir(d.join("queries")).unwrap().map(|e| e.unwrap().path()).collect();
    qs.sort();
    for f in qs {
        let n = f.file_name().unwrap().to_string_lossy().into_owned();
        jobs.push(format!("hhmake:{}|{}", f.display(), refdir.join(format!("q_{n}.hhm")).display()));
    }
    let (ok, bad) = run_jobs(&jobs, false);
    println!("RESULT hhmake: {ok} / {} byte-identical (COM and DATE lines ignored)", ok + bad);
    assert_eq!(bad, 0);
}

#[test]
fn merge_master_slave_a3m() {
    let Some(w1) = harness_w1() else { return };
    if data().is_none() {
        return;
    }
    let mut jobs: Vec<String> = std::fs::read_dir(&w1)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("merge_"))
        .map(|n| format!("merge:{n}"))
        .collect();
    jobs.sort();
    if jobs.is_empty() {
        eprintln!("skipping: no merge_* cases in {}", w1.display());
        return;
    }
    let (ok, bad) = run_jobs(&jobs, true);
    println!("merge jobs: {ok} passed, {bad} failed");
    assert_eq!(bad, 0);
}
