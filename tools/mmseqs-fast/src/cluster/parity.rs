//! Stage-by-stage parity checks against upstream intermediate databases (ignored tests).
//! Set MMSF_LIN_TMP to the linclust tmp dir of an upstream `easy-linclust --remove-tmp-files 0`
//! run (the directory holding `input`, `clu`, `clu_tmp/<hash>/`) and run with `--ignored`.

use super::*;
use super::kmermatcher::kmermatcher;
use crate::matrix::SubMatrix;
use crate::mmdb::read_raw;

/// `easy-cluster` defaults after `cluster_automagic` (no user options).
fn default_cluster_params() -> Params {
    let mut p = easy_cluster_params();
    cluster_automagic(&mut p, &ClusterAutoSet::default());
    p
}

fn lines(path: &str) -> Vec<(u32, Vec<Vec<String>>)> {
    let db = read_raw(path).unwrap();
    (0..db.index.len())
        .map(|i| {
            let e = std::str::from_utf8(db.entry(i)).unwrap();
            (db.index[i].0, e.lines().map(|l| l.split('\t').map(|s| s.to_string()).collect()).collect())
        })
        .collect()
}

fn pref_db(path: &str) -> Vec<(u32, Vec<PrefHit>)> {
    lines(path)
        .into_iter()
        .map(|(k, v)| (k, v.iter().map(|c| PrefHit { target: c[0].parse().unwrap(), score: c[1].parse().unwrap(), diag: c[2].parse().unwrap() }).collect()))
        .collect()
}

fn clu_db(path: &str) -> Vec<Vec<u32>> {
    lines(path).into_iter().map(|(_, v)| v.iter().map(|c| c[0].parse().unwrap()).collect()).collect()
}

fn cmp_pref(name: &str, ours: &[(u32, &Vec<PrefHit>)], up: &[(u32, Vec<PrefHit>)]) {
    assert_eq!(ours.len(), up.len(), "{name}: entry count");
    let mut bad = 0;
    for ((k, a), (uk, b)) in ours.iter().zip(up) {
        assert_eq!(k, uk, "{name}: key order");
        if *a != b {
            if bad < 5 {
                eprintln!("{name} key {k}:\n ours {:?}\n up   {:?}", a, b);
            }
            bad += 1;
        }
    }
    eprintln!("{name}: {} entries, {bad} differ", ours.len());
    assert_eq!(bad, 0, "{name} mismatch");
}

fn hash_dir(d: &str) -> String {
    std::fs::read_dir(d).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).find(|p| p.is_dir() && !p.ends_with("latest")).unwrap().to_str().unwrap().to_string()
}

/// Check every linclust stage in tmp dir `t` (upstream `aln` used for the alignment step);
/// returns the merged clustering.
fn check_linclust(db: &crate::seqdb::SeqDb, t: &str, p: &Params) -> Clustering {
    let n = db.n();
    let kp = KmerParams::resolve(p, LINCLUST_ALPH_SIZE, db.total_residues());
    eprintln!("kmermatcher k={} alph={} spaced={}", kp.kmer_size, kp.alph_size, kp.spaced);
    let pref = kmermatcher(db, &kp, 8);
    let ours: Vec<(u32, &Vec<PrefHit>)> = pref.iter().enumerate().map(|(k, v)| (k as u32, v)).collect();
    cmp_pref("pref", &ours, &pref_db(&format!("{t}/pref")));
    let all: Vec<u32> = (0..n as u32).collect();
    let rp1 = RescoreParams { mode: 0, filter_hits: false, evalue: p.evalue, cov: p.cov.max(0.5), cov_mode: p.cov_mode, min_seq_id: p.min_seq_id.max(0.5), seq_id_mode: 0, min_aln_len: 0 };
    let r1 = rescore(db, &all, &pref, &rp1, db.total_residues(), 8);
    let ours: Vec<(u32, &Vec<PrefHit>)> = r1.iter().enumerate().map(|(k, v)| (k as u32, v)).collect();
    cmp_pref("pref_rescore1", &ours, &pref_db(&format!("{t}/pref_rescore1")));
    let pre = clust(&all, &db.len, &pref_sets(&r1), u16::MAX, p.cluster_mode, MAX_ITERATIONS);
    assert_eq!(pre, clu_db(&format!("{t}/pre_clust")), "pre_clust");
    eprintln!("pre_clust: {} clusters identical", pre.len());
    let red = reps(&pre);
    let mut in_red = vec![false; n];
    red.iter().for_each(|&k| in_red[k as usize] = true);
    let filtered: Vec<Vec<PrefHit>> = red.iter().map(|&k| pref[k as usize].iter().filter(|h| in_red[h.target as usize]).copied().collect()).collect();
    let rp2 = RescoreParams { mode: 1, filter_hits: true, cov: p.cov, min_seq_id: p.min_seq_id, ..rp1 };
    let r2 = rescore(db, &red, &filtered, &rp2, residues(db, &red), 8);
    let ours: Vec<(u32, &Vec<PrefHit>)> = red.iter().copied().zip(r2.iter()).collect();
    cmp_pref("pref_rescore2", &ours, &pref_db(&format!("{t}/pref_rescore2")));
    let lens: Vec<u32> = red.iter().map(|&k| db.len[k as usize]).collect();
    let c2 = clust(&red, &lens, &aln_db(&format!("{t}/aln")), 1000, p.cluster_mode, MAX_ITERATIONS);
    assert_eq!(c2, clu_db(&format!("{t}/clust")), "clust");
    merge_clusters(n, &[pre, c2])
}

fn aln_db(path: &str) -> Vec<Vec<(u32, u16)>> {
    lines(path)
        .into_iter()
        .map(|(_, v)| v.iter().map(|c| (c[0].parse().unwrap(), (c[2].parse::<f64>().unwrap() * 1000.0) as u16)).collect())
        .collect()
}

#[test]
#[ignore]
fn linclust_stages_match_upstream() {
    let dir = std::env::var("MMSF_LIN_TMP").expect("set MMSF_LIN_TMP");
    let t = hash_dir(&format!("{dir}/clu_tmp"));
    let m = SubMatrix::blosum62(2.0, 0.0);
    // soft createdb: `input` is the FASTA itself (keys in FASTA order)
    let db = crate::seqdb::SeqDb::read_fasta(&format!("{dir}/input"), &m).unwrap();
    let p = Params { threads: 8, ..easy_linclust_params() };
    let merged = check_linclust(&db, &t, &p);
    let up = clu_db(&format!("{dir}/clu"));
    assert_eq!(merged.clusters, up, "clu");
    eprintln!("clu: {} clusters identical", up.len());
}

/// MMSF_CLU_TMP: tmp dir of `easy-cluster --remove-tmp-files 0` (upstream `aln_step*` used).
#[test]
#[ignore]
fn cascade_stages_match_upstream() {
    let dir = std::env::var("MMSF_CLU_TMP").expect("set MMSF_CLU_TMP");
    let c = hash_dir(&format!("{dir}/clu_tmp"));
    let t = hash_dir(&format!("{c}/linclust"));
    let m = SubMatrix::blosum62(2.0, 0.0);
    let db = crate::seqdb::SeqDb::read_fasta(&format!("{dir}/input"), &m).unwrap();
    let p = Params { threads: 8, ..default_cluster_params() };
    let lp = Params { kmer_size: 0, mask: false, ..p.clone() };
    let lin = check_linclust(&db, &t, &lp);
    assert_eq!(lin.clusters, clu_db(&format!("{c}/clu_redundancy")), "clu_redundancy");
    eprintln!("clu_redundancy: {} clusters identical", lin.clusters.len());
    let mut steps = vec![lin.clusters];
    for step in 0..p.cluster_steps {
        let input = reps(steps.last().unwrap());
        let lens: Vec<u32> = input.iter().map(|&k| db.len[k as usize]).collect();
        let cs = clust(&input, &lens, &aln_db(&format!("{c}/aln_step{step}")), 1000, p.cluster_mode, MAX_ITERATIONS);
        assert_eq!(cs, clu_db(&format!("{c}/clu_step{step}")), "clu_step{step}");
        eprintln!("clu_step{step}: {} clusters identical", cs.len());
        steps.push(cs);
    }
    let merged = merge_clusters(db.n(), &steps);
    assert_eq!(merged.clusters, clu_db(&format!("{dir}/clu")), "clu");
    eprintln!("clu: {} clusters identical", merged.clusters.len());
}

/// MMSF_REF1: dir with upstream `--threads 1` outputs lin1_* and clu1_* of the runs whose tmp
/// dirs are MMSF_LIN_TMP / MMSF_CLU_TMP; our writer must reproduce them byte for byte.
#[test]
#[ignore]
fn easy_outputs_match_upstream() {
    let refd = std::env::var("MMSF_REF1").expect("set MMSF_REF1");
    let m = SubMatrix::blosum62(2.0, 0.0);
    for (var, name) in [("MMSF_LIN_TMP", "lin1"), ("MMSF_CLU_TMP", "clu1")] {
        let dir = std::env::var(var).unwrap();
        let db = crate::seqdb::SeqDb::read_fasta(&format!("{dir}/input"), &m).unwrap();
        let c = Clustering { clusters: clu_db(&format!("{dir}/clu")) };
        let out = format!("{}/{}_ours", std::env::temp_dir().display(), name);
        write_easy_outputs(&db, &c, &out).unwrap();
        for suf in ["_cluster.tsv", "_rep_seq.fasta", "_all_seqs.fasta"] {
            let a = std::fs::read(format!("{out}{suf}")).unwrap();
            let b = std::fs::read(format!("{refd}/{name}{suf}")).unwrap();
            assert!(a == b, "{name}{suf} differs");
            eprintln!("{name}{suf}: identical ({} bytes)", a.len());
        }
    }
}

/// Fraction of members whose representative agrees, plus cluster counts.
pub fn compare_clusterings(a: &Clustering, b: &Clustering, n: usize) -> (f64, usize, usize) {
    let (ra, rb) = (a.rep_of(n), b.rep_of(n));
    let same = ra.iter().zip(&rb).filter(|(x, y)| x == y).count();
    (same as f64 / n.max(1) as f64, a.n_clusters(), b.n_clusters())
}

fn tsv_clustering(path: &str, db: &crate::seqdb::SeqDb) -> Clustering {
    let mut id2key = std::collections::HashMap::new();
    for i in 0..db.n() {
        id2key.insert(db.id(i).to_string(), i as u32);
    }
    let mut clusters: Vec<Cluster> = Vec::new();
    for line in std::fs::read_to_string(path).unwrap().lines() {
        let (r, m) = line.split_once('\t').unwrap();
        let (r, m) = (id2key[r], id2key[m]);
        if clusters.last().map(|c| c[0] != r).unwrap_or(true) {
            clusters.push(vec![r]);
        }
        if m != r {
            clusters.last_mut().unwrap().push(m);
        }
    }
    Clustering { clusters }
}

/// End to end on MMSF_E2E_FASTA vs upstream `--threads 1` outputs `MMSF_REF1/{lin1,clu1}_*`.
#[test]
#[ignore]
fn end_to_end_vs_upstream() {
    let fasta = std::env::var("MMSF_E2E_FASTA").expect("set MMSF_E2E_FASTA");
    let refd = std::env::var("MMSF_REF1").expect("set MMSF_REF1");
    let which = std::env::var("MMSF_E2E_WHICH").unwrap_or_else(|_| "lin1,clu1".into());
    let threads: usize = std::env::var("MMSF_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let m = SubMatrix::blosum62(2.0, 0.0);
    let db = crate::seqdb::SeqDb::read_fasta(&fasta, &m).unwrap();
    for name in which.split(',') {
        let t = std::time::Instant::now();
        let c = if name.starts_with("lin") {
            linclust(&db, &Params { threads, ..easy_linclust_params() })
        } else {
            cascaded_cluster(&db, &Params { threads, ..default_cluster_params() })
        };
        let secs = t.elapsed().as_secs_f64();
        let up = tsv_clustering(&format!("{refd}/{name}_cluster.tsv"), &db);
        let (frac, na, nb) = compare_clusterings(&c, &up, db.n());
        let out = format!("{}/{}_e2e", std::env::temp_dir().display(), name);
        write_easy_outputs(&db, &c, &out).unwrap();
        let mut ident = Vec::new();
        for suf in ["_cluster.tsv", "_rep_seq.fasta", "_all_seqs.fasta"] {
            ident.push(std::fs::read(format!("{out}{suf}")).unwrap() == std::fs::read(format!("{refd}/{name}{suf}")).unwrap());
        }
        eprintln!("{name}: {secs:.2}s, clusters ours {na} upstream {nb}, same rep {:.4}%, files identical {ident:?}", 100.0 * frac);
    }
}

/// Timing of the linclust stages before alignment on MMSF_BENCH_FASTA.
#[test]
#[ignore]
fn bench_linclust_front() {
    let fasta = std::env::var("MMSF_BENCH_FASTA").expect("set MMSF_BENCH_FASTA");
    let threads: usize = std::env::var("MMSF_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let m = SubMatrix::blosum62(2.0, 0.0);
    let db = crate::seqdb::SeqDb::read_fasta(&fasta, &m).unwrap();
    let p = Params { threads, ..easy_linclust_params() };
    let n = db.n();
    let t = std::time::Instant::now();
    let kp = KmerParams::resolve(&p, LINCLUST_ALPH_SIZE, db.total_residues());
    let pref = kmermatcher(&db, &kp, threads);
    let t1 = t.elapsed().as_secs_f64();
    let all: Vec<u32> = (0..n as u32).collect();
    let rp1 = RescoreParams { mode: 0, filter_hits: false, evalue: p.evalue, cov: 0.8, cov_mode: 0, min_seq_id: 0.9, seq_id_mode: 0, min_aln_len: 0 };
    let r1 = rescore(&db, &all, &pref, &rp1, db.total_residues(), threads);
    let t2 = t.elapsed().as_secs_f64();
    let pre = clust(&all, &db.len, &pref_sets(&r1), u16::MAX, 0, MAX_ITERATIONS);
    let t3 = t.elapsed().as_secs_f64();
    eprintln!("n={n} kmermatcher {t1:.3}s rescore {:.3}s clust {:.3}s -> {} clusters", t2 - t1, t3 - t2, pre.len());
}
