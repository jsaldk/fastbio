use crate::delta::{write_delta, DeltaAlignment, DeltaFile, DeltaRecord};
use crate::fasta::{read_fasta, SeqCase};
use crate::mummer::{find_matches, sanitize_query, MatchMode, RawMatch, RefIndex};
use crate::show_coords::{write_coords, ShowCoordsOpts};
use crate::simd::{banded_row, count_mismatches, lcp_extend, lcp_extend_rev, revcomp};
use rayon::prelude::*;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct NucmerOpts {
    pub mode: MatchMode,
    pub breaklen: usize,
    pub mincluster: usize,
    pub diagdiff: i64,
    pub diagfactor: f64,
    pub extend: bool,
    pub forward_only: bool,
    pub reverse_only: bool,
    pub maxgap: i64,
    pub minmatch: usize,
    pub minalign: i64,
    pub optimize: bool,
    pub simplify: bool,
    pub prefix: String,
    pub write_coords: bool,
    pub write_delta: bool,
    pub threads: Option<usize>,
    pub ref_path: String,
    pub qry_path: String,
}

impl Default for NucmerOpts {
    fn default() -> Self {
        Self {
            mode: MatchMode::MumReference,
            breaklen: 200,
            mincluster: 65,
            diagdiff: 5,
            diagfactor: 0.12,
            extend: true,
            forward_only: false,
            reverse_only: false,
            maxgap: 90,
            minmatch: 20,
            minalign: 0,
            optimize: true,
            simplify: true,
            prefix: "out".to_string(),
            write_coords: false,
            write_delta: true,
            threads: None,
            ref_path: String::new(),
            qry_path: String::new(),
        }
    }
}

pub fn print_help() {
    println!(
        "nucmer (mummer-fast v0.2.0)\n\
         Native multi-threaded nucleotide aligner emitting MUMmer 3 .delta alignments.\n\n\
         Usage: nucmer [options] <Reference> <Query>\n\n\
         Options:\n\
         \x20 --mum              anchor matches unique in both reference and query\n\
         \x20 --mumcand          same as --mumreference\n\
         \x20 --mumreference     anchor matches unique in reference (default)\n\
         \x20 --maxmatch         all anchor matches regardless of uniqueness\n\
         \x20 -b, --breaklen N   alignment extension drop distance (default 200)\n\
         \x20 -c, --mincluster N minimum cluster match length (default 65)\n\
         \x20 -D, --diagdiff N   maximum diagonal difference floor (default 5)\n\
         \x20 -d, --diagfactor F diagonal difference separation factor (default 0.12)\n\
         \x20 --[no]extend       toggle cluster extension (default --extend)\n\
         \x20 -f, --forward      align forward strand of query only\n\
         \x20 -g, --maxgap N     maximum gap between adjacent matches in a cluster (default 90)\n\
         \x20 -l, --minmatch N   minimum exact seed match length (default 20)\n\
         \x20 -L, --minalign N   minimum alignment length to output (default 0)\n\
         \x20 --[no]optimize     backtrack end extensions to peak score (default --optimize)\n\
         \x20 -r, --reverse      align reverse complement of query only\n\
         \x20 --[no]simplify     remove shadowed clusters (default --simplify)\n\
         \x20 -p, --prefix STR   output filename prefix (default \"out\")\n\
         \x20 -o, --coords       also write <prefix>.coords table\n\
         \x20 --[no]delta        toggle writing <prefix>.delta (default --delta)\n\
         \x20 -t, --threads N    worker threads (default: available cores, capped at 16)\n\
         \x20 -V, --version      show version information\n\
         \x20 -h, --help         show this help"
    );
}

fn split_opt_val(arg: &str) -> (&str, Option<&str>) {
    if let Some(eq) = arg.find('=') {
        (&arg[..eq], Some(&arg[eq + 1..]))
    } else {
        (arg, None)
    }
}

pub fn parse_args(args: &[String]) -> Result<Option<NucmerOpts>, String> {
    let mut opts = NucmerOpts::default();
    let mut pos: Vec<String> = Vec::new();
    let mut i = 0;

    while i < args.len() {
        let raw = args[i].as_str();
        let (flag, inline_val) = split_opt_val(raw);

        let take_val = |i: &mut usize, name: &str| -> Result<String, String> {
            if let Some(v) = inline_val {
                Ok(v.to_string())
            } else {
                *i += 1;
                args.get(*i)
                    .cloned()
                    .ok_or_else(|| format!("missing argument for {}", name))
            }
        };

        match flag {
            "-h" | "--help" | "-help" => {
                print_help();
                return Ok(None);
            }
            "-V" | "--version" | "-version" => {
                println!("nucmer (mummer-fast v0.2.0, MUMmer 3.22 / NUCmer 3.07 compatible)");
                return Ok(None);
            }
            "--mum" | "-mum" => opts.mode = MatchMode::Mum,
            "--mumreference" | "-mumreference" | "--mumcand" | "-mumcand" => {
                opts.mode = MatchMode::MumReference
            }
            "--maxmatch" | "-maxmatch" => opts.mode = MatchMode::MaxMatch,
            "--extend" => opts.extend = true,
            "--noextend" => opts.extend = false,
            "--optimize" => opts.optimize = true,
            "--nooptimize" => opts.optimize = false,
            "--simplify" => opts.simplify = true,
            "--nosimplify" => opts.simplify = false,
            "--delta" => opts.write_delta = true,
            "--nodelta" => opts.write_delta = false,
            "-o" | "--coords" => opts.write_coords = true,
            "-f" | "--forward" => opts.forward_only = true,
            "-r" | "--reverse" => opts.reverse_only = true,
            "-b" | "--breaklen" | "-breaklen" => {
                let v = take_val(&mut i, flag)?;
                opts.breaklen = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid breaklen '{}'", v))?;
            }
            "-c" | "--mincluster" | "-mincluster" => {
                let v = take_val(&mut i, flag)?;
                opts.mincluster = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid mincluster '{}'", v))?;
            }
            "-D" | "--diagdiff" | "-diagdiff" => {
                let v = take_val(&mut i, flag)?;
                opts.diagdiff = v
                    .parse::<i64>()
                    .map_err(|_| format!("invalid diagdiff '{}'", v))?;
            }
            "-d" | "--diagfactor" | "-diagfactor" => {
                let v = take_val(&mut i, flag)?;
                opts.diagfactor = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid diagfactor '{}'", v))?;
            }
            "-g" | "--maxgap" | "-maxgap" => {
                let v = take_val(&mut i, flag)?;
                opts.maxgap = v
                    .parse::<i64>()
                    .map_err(|_| format!("invalid maxgap '{}'", v))?;
            }
            "-l" | "--minmatch" | "-minmatch" => {
                let v = take_val(&mut i, flag)?;
                opts.minmatch = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid minmatch '{}'", v))?;
                if opts.minmatch == 0 {
                    return Err("minmatch must be >= 1".to_string());
                }
            }
            "-L" | "--minalign" | "-minalign" => {
                let v = take_val(&mut i, flag)?;
                opts.minalign = v
                    .parse::<i64>()
                    .map_err(|_| format!("invalid minalign '{}'", v))?;
            }
            "-p" | "--prefix" | "-prefix" => {
                opts.prefix = take_val(&mut i, flag)?;
            }
            "-t" | "--threads" => {
                let v = take_val(&mut i, flag)?;
                let t = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid threads '{}'", v))?;
                if t == 0 {
                    return Err("threads must be >= 1".to_string());
                }
                opts.threads = Some(t);
            }
            _ if raw.starts_with('-') => {
                return Err(format!("unknown nucmer option '{}'", raw));
            }
            _ => pos.push(args[i].clone()),
        }
        i += 1;
    }

    if opts.forward_only && opts.reverse_only {
        return Err("cannot specify both --forward and --reverse".to_string());
    }
    if pos.len() != 2 {
        return Err("nucmer requires <Reference> and <Query> FASTA files".to_string());
    }
    opts.ref_path = pos[0].clone();
    opts.qry_path = pos[1].clone();
    Ok(Some(opts))
}

#[derive(Copy, Clone, Debug)]
struct Anchor {
    r0: usize,
    q0: usize,
    len: usize,
}

#[derive(Clone, Debug)]
struct Cluster {
    ref_idx: usize,
    qry_idx: usize,
    is_rev: bool,
    anchors: Vec<Anchor>,
    cov_len: usize,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum EditOp {
    MatchOrSub,
    InsQ, // gap in reference (negative delta)
    DelQ, // gap in query (positive delta)
}

const SCORE_MATCH: i32 = 3;
const SCORE_MISMATCH: i32 = -7;
const GAP_OPEN: i32 = 6;
const GAP_EXT: i32 = 4;
const NEG_INF: i32 = -1_000_000_000;

pub fn run(args: &[String]) -> Result<(), String> {
    let opts = match parse_args(args)? {
        Some(o) => o,
        None => return Ok(()),
    };

    if let Some(t) = opts.threads {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build_global();
    }

    let ref_p = Path::new(&opts.ref_path);
    let qry_p = Path::new(&opts.qry_path);
    let ref_recs = read_fasta(ref_p, SeqCase::Lower)?;
    let qry_recs = read_fasta(qry_p, SeqCase::Lower)?;

    let abs_ref = fs::canonicalize(ref_p)
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| opts.ref_path.clone());
    let abs_qry = fs::canonicalize(qry_p)
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| opts.qry_path.clone());

    let ref_idx = RefIndex::build(&ref_recs, true);

    let do_fwd = !opts.reverse_only;
    let do_rev = !opts.forward_only;

    // Precompute reverse complements of queries in parallel when needed
    let qry_rcs: Vec<Vec<u8>> = if do_rev {
        qry_recs.par_iter().map(|q| revcomp(&q.seq)).collect()
    } else {
        Vec::new()
    };

    // Stage 1 & 2: Seed and cluster per (query, strand)
    let mut query_strands: Vec<(usize, bool)> = Vec::with_capacity(qry_recs.len() * 2);
    for qi in 0..qry_recs.len() {
        if do_fwd {
            query_strands.push((qi, false));
        }
        if do_rev {
            query_strands.push((qi, true));
        }
    }

    let clusters_per_qs: Vec<Vec<Cluster>> = query_strands
        .par_iter()
        .map(|&(qi, is_rev)| {
            let qseq = if is_rev {
                &qry_rcs[qi]
            } else {
                &qry_recs[qi].seq
            };
            let q_san = sanitize_query(qseq, true);
            let raw = find_matches(&ref_idx, &q_san, opts.mode, opts.minmatch);
            cluster_matches(&ref_idx, &raw, qi, is_rev, &opts)
        })
        .collect();

    let mut all_clusters: Vec<Cluster> = Vec::new();
    for v in clusters_per_qs {
        all_clusters.extend(v);
    }

    // Bridge & merge consecutive collinear clusters on the same (ref_idx, qry_idx, is_rev)
    // that are separated by repeats or short unanchored regions.
    let mut by_rqs: std::collections::BTreeMap<(usize, usize, bool), Vec<Cluster>> =
        std::collections::BTreeMap::new();
    for cl in all_clusters {
        by_rqs
            .entry((cl.ref_idx, cl.qry_idx, cl.is_rev))
            .or_default()
            .push(cl);
    }
    let rqs_groups: Vec<((usize, usize, bool), Vec<Cluster>)> = by_rqs.into_iter().collect();
    let merged_groups: Vec<Vec<Cluster>> = rqs_groups
        .into_par_iter()
        .map(|((ri, qi, is_rev), cls)| {
            let rseq = &ref_recs[ri].seq;
            let qseq = if is_rev {
                &qry_rcs[qi]
            } else {
                &qry_recs[qi].seq
            };
            bridge_collinear_clusters(cls, rseq, qseq, &opts)
        })
        .collect();

    let mut bridged_clusters: Vec<Cluster> = Vec::new();
    for v in merged_groups {
        bridged_clusters.extend(v);
    }

    // Stage 3: Extend all clusters in parallel with hoisted per-thread DP scratch buffers
    let extended_per_cluster: Vec<(usize, usize, Vec<DeltaAlignment>)> = bridged_clusters
        .par_iter()
        .map_init(GapScratch::default, |scratch, cl| {
            let rseq = &ref_recs[cl.ref_idx].seq;
            let qseq = if cl.is_rev {
                &qry_rcs[cl.qry_idx]
            } else {
                &qry_recs[cl.qry_idx].seq
            };
            let alns = extend_cluster(cl, rseq, qseq, &opts, scratch);
            (cl.ref_idx, cl.qry_idx, alns)
        })
        .collect();

    // Stage 4: Group alignments by (ref_idx, qry_idx), deduplicate shadowed/identical, deterministic sort
    let mut grouped: std::collections::BTreeMap<(usize, usize), Vec<DeltaAlignment>> =
        std::collections::BTreeMap::new();
    for (ri, qi, alns) in extended_per_cluster {
        let entry = grouped.entry((ri, qi)).or_default();
        for aln in alns {
            if aln.len_r() >= opts.minalign && aln.len_q() >= opts.minalign {
                entry.push(aln);
            }
        }
    }

    let mut records: Vec<DeltaRecord> = Vec::with_capacity(grouped.len());
    for ((ri, qi), mut alns) in grouped {
        if alns.is_empty() {
            continue;
        }
        alns.sort_by(|a, b| {
            a.lo_r()
                .cmp(&b.lo_r())
                .then_with(|| a.hi_r().cmp(&b.hi_r()))
                .then_with(|| a.s_q.cmp(&b.s_q))
                .then_with(|| a.e_q.cmp(&b.e_q))
                .then_with(|| a.errors.cmp(&b.errors))
        });
        if opts.simplify {
            alns = remove_shadowed_alignments(alns);
        }
        if !alns.is_empty() {
            records.push(DeltaRecord {
                ref_id: ref_recs[ri].id.clone(),
                qry_id: qry_recs[qi].id.clone(),
                ref_len: ref_recs[ri].seq.len() as i64,
                qry_len: qry_recs[qi].seq.len() as i64,
                aligns: alns,
            });
        }
    }

    let delta = DeltaFile {
        ref_path: abs_ref,
        qry_path: abs_qry,
        data_type: "NUCMER".to_string(),
        records,
    };

    if opts.write_delta {
        let delta_path = format!("{}.delta", opts.prefix);
        let f = File::create(&delta_path)
            .map_err(|e| format!("failed to create '{}': {}", delta_path, e))?;
        let mut out = BufWriter::with_capacity(1 << 20, f);
        write_delta(&delta, &mut out).map_err(|e| e.to_string())?;
        out.flush().map_err(|e| e.to_string())?;
    }

    if opts.write_coords {
        let coords_path = format!("{}.coords", opts.prefix);
        let f = File::create(&coords_path)
            .map_err(|e| format!("failed to create '{}': {}", coords_path, e))?;
        let mut out = BufWriter::with_capacity(1 << 20, f);
        let sc_opts = ShowCoordsOpts::default();
        write_coords(&delta, &sc_opts, &mut out)?;
        out.flush().map_err(|e| e.to_string())?;
    }

    Ok(())
}

fn cluster_matches(
    ref_idx: &RefIndex,
    raw: &[RawMatch],
    qry_idx: usize,
    is_rev: bool,
    opts: &NucmerOpts,
) -> Vec<Cluster> {
    if raw.is_empty() {
        return Vec::new();
    }

    // Group raw matches by reference contig
    let mut by_ref: rustc_hash::FxHashMap<usize, Vec<Anchor>> = rustc_hash::FxHashMap::default();
    for m in raw {
        let (cid, local_r0) = ref_idx.locate(m.ref_global_pos as usize);
        by_ref.entry(cid).or_default().push(Anchor {
            r0: local_r0,
            q0: m.qry_pos as usize,
            len: m.len as usize,
        });
    }

    let mut ref_ids: Vec<usize> = by_ref.keys().copied().collect();
    ref_ids.sort_unstable();

    let mut out_clusters: Vec<Cluster> = Vec::new();

    for cid in ref_ids {
        let mut anchors = by_ref.remove(&cid).unwrap();
        if anchors.is_empty() {
            continue;
        }

        // Sort by (q0 ASC, r0 ASC, len DESC)
        anchors.sort_unstable_by(|a, b| {
            a.q0.cmp(&b.q0)
                .then_with(|| a.r0.cmp(&b.r0))
                .then_with(|| b.len.cmp(&a.len))
        });

        // Deduplicate exact identical anchors
        anchors.dedup_by(|a, b| a.r0 == b.r0 && a.q0 == b.q0 && a.len == b.len);

        let m = anchors.len();
        let mut parent: Vec<usize> = (0..m).collect();

        fn find(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }
        fn union(parent: &mut [usize], a: usize, b: usize) {
            let ra = find(parent, a);
            let rb = find(parent, b);
            if ra != rb {
                if ra < rb {
                    parent[rb] = ra;
                } else {
                    parent[ra] = rb;
                }
            }
        }

        let maxgap = opts.maxgap;
        let diagdiff = opts.diagdiff;
        let diagfactor = opts.diagfactor;

        // Sweep-line union-find over active window of matches within maxgap on q
        let mut active_start = 0usize;
        for j in 0..m {
            let aj = anchors[j];
            let rj = aj.r0 as i64;
            let qj = aj.q0 as i64;
            let diag_j = rj - qj;

            while active_start < j {
                let a_old = anchors[active_start];
                let q_end_old = (a_old.q0 + a_old.len) as i64;
                if qj - q_end_old > maxgap {
                    active_start += 1;
                } else {
                    break;
                }
            }

            // Look back up to 256 candidates in the active window (covers dense repeats cleanly)
            let scan_lo = active_start.max(j.saturating_sub(256));
            for i in (scan_lo..j).rev() {
                let ai = anchors[i];
                let ri = ai.r0 as i64;
                let qi = ai.q0 as i64;
                let ri_end = ri + ai.len as i64;
                let qi_end = qi + ai.len as i64;

                let q_gap = qj - qi_end;
                if q_gap > maxgap {
                    continue;
                }
                let r_gap = rj - ri_end;
                if r_gap > maxgap || rj < ri || (rj + aj.len as i64) <= ri_end {
                    continue;
                }
                if (qj + aj.len as i64) <= qi_end {
                    continue;
                }

                let diag_i = ri - qi;
                let ddiff = (diag_j - diag_i).abs();
                let sep = (rj - ri).max(qj - qi).max(1);
                let adj = r_gap.max(q_gap).max(0);
                let max_ddiff = diagdiff.max(((diagfactor * (sep.max(adj) as f64)).ceil()) as i64);
                if ddiff <= max_ddiff {
                    union(&mut parent, i, j);
                }
            }
        }

        // Collect connected components
        let mut comps: rustc_hash::FxHashMap<usize, Vec<usize>> = rustc_hash::FxHashMap::default();
        for i in 0..m {
            let root = find(&mut parent, i);
            comps.entry(root).or_default().push(i);
        }

        let mut comp_roots: Vec<usize> = comps.keys().copied().collect();
        comp_roots.sort_unstable();

        let mut local_clusters: Vec<Cluster> = Vec::new();
        for root in comp_roots {
            let idxs = &comps[&root];
            let k = idxs.len();

            if k == 1 {
                let a = anchors[idxs[0]];
                if a.len >= opts.mincluster {
                    local_clusters.push(Cluster {
                        ref_idx: cid,
                        qry_idx,
                        is_rev,
                        anchors: vec![a],
                        cov_len: a.len,
                    });
                }
                continue;
            }

            // Extract best consistent chain (LIS maximizing non-overlapping match bases)
            let mut score = vec![0i64; k];
            let mut prev: Vec<Option<usize>> = vec![None; k];
            let mut best_end = 0usize;
            let mut best_score = 0i64;

            for jj in 0..k {
                let aj = anchors[idxs[jj]];
                let rj = aj.r0 as i64;
                let qj = aj.q0 as i64;
                let rj_end = rj + aj.len as i64;
                let qj_end = qj + aj.len as i64;
                let diag_j = rj - qj;

                let mut bs = aj.len as i64;
                let mut bp = None;

                let scan_lo = jj.saturating_sub(128);
                for ii in (scan_lo..jj).rev() {
                    let ai = anchors[idxs[ii]];
                    let ri = ai.r0 as i64;
                    let qi = ai.q0 as i64;
                    let ri_end = ri + ai.len as i64;
                    let qi_end = qi + ai.len as i64;

                    let q_gap = qj - qi_end;
                    if q_gap > maxgap {
                        break;
                    }
                    if ri >= rj || qi >= qj || ri_end >= rj_end || qi_end >= qj_end {
                        continue;
                    }
                    let r_gap = rj - ri_end;
                    if r_gap > maxgap {
                        continue;
                    }
                    let ddiff = (diag_j - (ri - qi)).abs();
                    let sep = (rj - ri).max(qj - qi).max(1);
                    let adj = r_gap.max(q_gap).max(0);
                    let max_ddiff = diagdiff.max(((diagfactor * (sep.max(adj) as f64)).ceil()) as i64);
                    if ddiff > max_ddiff {
                        continue;
                    }

                    let ov = (ri_end - rj).max(qi_end - qj).max(0);
                    let add = (aj.len as i64 - ov).max(0);
                    let cand = score[ii] + add;
                    if cand > bs {
                        bs = cand;
                        bp = Some(ii);
                    }
                }

                score[jj] = bs;
                prev[jj] = bp;
                if bs > best_score {
                    best_score = bs;
                    best_end = jj;
                }
            }

            if (best_score as usize) >= opts.mincluster {
                let mut chain: Vec<Anchor> = Vec::new();
                let mut cur = Some(best_end);
                while let Some(u) = cur {
                    chain.push(anchors[idxs[u]]);
                    cur = prev[u];
                }
                chain.reverse();
                local_clusters.push(Cluster {
                    ref_idx: cid,
                    qry_idx,
                    is_rev,
                    anchors: chain,
                    cov_len: best_score as usize,
                });
            }
        }

        if opts.simplify && local_clusters.len() > 1 {
            local_clusters = simplify_clusters(local_clusters);
        }
        out_clusters.extend(local_clusters);
    }

    out_clusters
}

fn bridge_collinear_clusters(
    mut clusters: Vec<Cluster>,
    rseq: &[u8],
    qseq: &[u8],
    opts: &NucmerOpts,
) -> Vec<Cluster> {
    if clusters.len() <= 1 || !opts.extend {
        return clusters;
    }
    clusters.sort_by(|a, b| {
        a.anchors[0]
            .r0
            .cmp(&b.anchors[0].r0)
            .then_with(|| a.anchors[0].q0.cmp(&b.anchors[0].q0))
    });

    let mut merged: Vec<Cluster> = Vec::with_capacity(clusters.len());
    let mut scratch = GapScratch::default();
    for cl in clusters {
        let mut did_merge = false;
        if let Some(prev) = merged.last_mut() {
            let p_last = *prev.anchors.last().unwrap();
            let c_first = cl.anchors[0];
            let pr_e = p_last.r0 + p_last.len;
            let pq_e = p_last.q0 + p_last.len;

            if c_first.r0 >= pr_e && c_first.q0 >= pq_e {
                let r_gap = c_first.r0 - pr_e;
                let q_gap = c_first.q0 - pq_e;
                let diff = r_gap.abs_diff(q_gap);
                if r_gap <= 65_536
                    && q_gap <= 65_536
                    && diff <= opts.breaklen
                    && matches!(
                        align_gap(
                            &rseq[pr_e..c_first.r0],
                            &qseq[pq_e..c_first.q0],
                            opts.breaklen,
                            &mut scratch,
                        ),
                        GapResult::Connected(_)
                    )
                {
                    prev.anchors.extend(cl.anchors.iter().copied());
                    prev.cov_len += cl.cov_len;
                    did_merge = true;
                }
            }
        }
        if !did_merge {
            merged.push(cl);
        }
    }
    merged
}

fn simplify_clusters(mut clusters: Vec<Cluster>) -> Vec<Cluster> {
    // Sort by covered length DESC, drop clusters completely contained in a higher-scoring cluster
    clusters.sort_by(|a, b| {
        b.cov_len
            .cmp(&a.cov_len)
            .then_with(|| a.anchors[0].r0.cmp(&b.anchors[0].r0))
    });
    let mut kept: Vec<Cluster> = Vec::with_capacity(clusters.len());
    for c in clusters {
        let cr_s = c.anchors.first().unwrap().r0;
        let cr_e = c.anchors.last().unwrap().r0 + c.anchors.last().unwrap().len;
        let cq_s = c.anchors.first().unwrap().q0;
        let cq_e = c.anchors.last().unwrap().q0 + c.anchors.last().unwrap().len;
        let shadowed = kept.iter().any(|k| {
            let kr_s = k.anchors.first().unwrap().r0;
            let kr_e = k.anchors.last().unwrap().r0 + k.anchors.last().unwrap().len;
            let kq_s = k.anchors.first().unwrap().q0;
            let kq_e = k.anchors.last().unwrap().q0 + k.anchors.last().unwrap().len;
            kr_s <= cr_s && kr_e >= cr_e && kq_s <= cq_s && kq_e >= cq_e
        });
        if !shadowed {
            kept.push(c);
        }
    }
    kept
}

/// Remove strictly duplicate or shadowed alignments on the same `(ref, qry)` pair.
fn remove_shadowed_alignments(alns: Vec<DeltaAlignment>) -> Vec<DeltaAlignment> {
    if alns.len() <= 1 {
        return alns;
    }
    let n = alns.len();
    let mut keep = vec![true; n];
    for i in 0..n {
        if !keep[i] {
            continue;
        }
        let ai = &alns[i];
        let fi = ai.frame_q();
        let len_i = ai.len_r();
        for j in (i + 1)..n {
            if !keep[j] {
                continue;
            }
            let aj = &alns[j];
            if aj.lo_r() > ai.hi_r() {
                break;
            }
            if aj.frame_q() != fi {
                continue;
            }
            let len_j = aj.len_r();
            // Exact containment on both ref and query
            if ai.lo_r() <= aj.lo_r()
                && ai.hi_r() >= aj.hi_r()
                && ai.lo_q() <= aj.lo_q()
                && ai.hi_q() >= aj.hi_q()
            {
                if len_i > len_j || (len_i == len_j && ai.errors <= aj.errors) {
                    keep[j] = false;
                } else {
                    keep[i] = false;
                    break;
                }
            } else if aj.lo_r() <= ai.lo_r()
                && aj.hi_r() >= ai.hi_r()
                && aj.lo_q() <= ai.lo_q()
                && aj.hi_q() >= ai.hi_q()
                && len_j >= len_i
            {
                keep[i] = false;
                break;
            }
        }
    }
    alns.into_iter()
        .enumerate()
        .filter_map(|(i, a)| if keep[i] { Some(a) } else { None })
        .collect()
}

/// Trim overlapping anchors so consecutive anchors have non-negative gaps in both ref and query.
fn normalize_anchors(anchors: &[Anchor]) -> Vec<Anchor> {
    let mut out: Vec<Anchor> = Vec::with_capacity(anchors.len());
    for &a in anchors {
        if let Some(prev) = out.last() {
            let pr_e = prev.r0 + prev.len;
            let pq_e = prev.q0 + prev.len;
            let ov_r = pr_e.saturating_sub(a.r0);
            let ov_q = pq_e.saturating_sub(a.q0);
            let trim = ov_r.max(ov_q);
            if trim >= a.len {
                continue;
            }
            out.push(Anchor {
                r0: a.r0 + trim,
                q0: a.q0 + trim,
                len: a.len - trim,
            });
        } else {
            out.push(a);
        }
    }
    out
}

#[derive(Default)]
struct GapScratch {
    j_starts: Vec<usize>,
    j_lens: Vec<usize>,
    row_offsets: Vec<usize>,
    tb: Vec<u8>,
    prev_h: Vec<i32>,
    prev_e: Vec<i32>,
    cur_h: Vec<i32>,
    cur_e: Vec<i32>,
    ph_buf: Vec<i32>,
    pe_buf: Vec<i32>,
    r_rev: Vec<u8>,
    q_rev: Vec<u8>,
}

enum GapResult {
    Connected(Vec<EditOp>),
    Split,
}

fn align_gap(
    r_sub: &[u8],
    q_sub: &[u8],
    breaklen: usize,
    scratch: &mut GapScratch,
) -> GapResult {
    let rl_orig = r_sub.len();
    let ql_orig = q_sub.len();

    // Fast path 1: touching anchors
    if rl_orig == 0 && ql_orig == 0 {
        return GapResult::Connected(Vec::new());
    }
    // Fast path 2: pure insertion in query
    if rl_orig == 0 {
        if ql_orig > breaklen {
            return GapResult::Split;
        }
        return GapResult::Connected(vec![EditOp::InsQ; ql_orig]);
    }
    // Fast path 3: pure deletion in query
    if ql_orig == 0 {
        if rl_orig > breaklen {
            return GapResult::Split;
        }
        return GapResult::Connected(vec![EditOp::DelQ; rl_orig]);
    }
    // Fast path 4: single SNP (most common case in closely related genomes)
    if rl_orig == 1 && ql_orig == 1 {
        return GapResult::Connected(vec![EditOp::MatchOrSub]);
    }

    // Strip exact matching prefix & suffix using SIMD (turns most indel gaps into O(1) zero-DP!)
    let pref = lcp_extend(r_sub, q_sub);
    let r_mid0 = &r_sub[pref..];
    let q_mid0 = &q_sub[pref..];
    let suff = lcp_extend_rev(r_mid0, q_mid0);
    let r_sub = &r_mid0[..r_mid0.len() - suff];
    let q_sub = &q_mid0[..q_mid0.len() - suff];
    let rl = r_sub.len();
    let ql = q_sub.len();

    let wrap_ops = |mid_ops: Vec<EditOp>| -> GapResult {
        if pref == 0 && suff == 0 {
            return GapResult::Connected(mid_ops);
        }
        let mut full = Vec::with_capacity(pref + mid_ops.len() + suff);
        full.resize(pref, EditOp::MatchOrSub);
        full.extend(mid_ops);
        full.resize(full.len() + suff, EditOp::MatchOrSub);
        GapResult::Connected(full)
    };

    if rl == 0 && ql == 0 {
        return wrap_ops(Vec::new());
    }
    if rl == 0 {
        if ql > breaklen {
            return GapResult::Split;
        }
        return wrap_ops(vec![EditOp::InsQ; ql]);
    }
    if ql == 0 {
        if rl > breaklen {
            return GapResult::Split;
        }
        return wrap_ops(vec![EditOp::DelQ; rl]);
    }
    if rl == 1 && ql == 1 {
        return wrap_ops(vec![EditOp::MatchOrSub]);
    }
    // Equal length with <= 1 mismatch (provably optimal ungapped)
    if rl == ql && rl <= 256 {
        let mm = count_mismatches(r_sub, q_sub);
        if mm <= 1 {
            return wrap_ops(vec![EditOp::MatchOrSub; rl]);
        }
    }

    // Check band width vs breaklen
    let diff = rl.abs_diff(ql);
    if diff > breaklen {
        return GapResult::Split;
    }

    // Banded affine-gap Gotoh global alignment using C11 AVX-512/AVX2/scalar SIMD row kernel
    let band_half = (diff + 24).min(breaklen + 32);
    let max_dim = rl.max(ql);
    if max_dim > 65_536 {
        return GapResult::Split;
    }

    let j_width = 2 * band_half + 1;
    // DP over i = 0..=rl, j in [j_lo(i), j_hi(i)] relative to diagonal center = (i * ql) / rl
    scratch.j_starts.resize(rl + 1, 0);
    scratch.j_lens.resize(rl + 1, 0);
    scratch.row_offsets.resize(rl + 1, 0);
    let mut total_cells = 0usize;

    for i in 0..=rl {
        let center = if rl == 0 { 0 } else { (i * ql) / rl };
        let j_lo = center.saturating_sub(band_half);
        let j_hi = (center + band_half).min(ql);
        let jlen = j_hi - j_lo + 1;
        scratch.j_starts[i] = j_lo;
        scratch.j_lens[i] = jlen;
        scratch.row_offsets[i] = total_cells;
        total_cells += jlen;
    }

    scratch.tb.clear();
    scratch.tb.resize(total_cells, 0);

    scratch.prev_h.clear();
    scratch.prev_h.resize(ql + 2, NEG_INF);
    scratch.prev_e.clear();
    scratch.prev_e.resize(ql + 2, NEG_INF);
    scratch.cur_h.clear();
    scratch.cur_h.resize(j_width + 2, NEG_INF);
    scratch.cur_e.clear();
    scratch.cur_e.resize(j_width + 2, NEG_INF);
    scratch.ph_buf.clear();
    scratch.ph_buf.resize(j_width + 2, NEG_INF);
    scratch.pe_buf.clear();
    scratch.pe_buf.resize(j_width + 2, NEG_INF);

    let j_starts = &scratch.j_starts;
    let j_lens = &scratch.j_lens;
    let row_offsets = &scratch.row_offsets;
    let tb = &mut scratch.tb;
    let prev_h = &mut scratch.prev_h;
    let prev_e = &mut scratch.prev_e;
    let cur_h = &mut scratch.cur_h;
    let cur_e = &mut scratch.cur_e;
    let ph_buf = &mut scratch.ph_buf;
    let pe_buf = &mut scratch.pe_buf;

    // Row 0 initialization
    prev_h[0] = 0;
    for j in 1..=j_lens[0] - 1 {
        prev_h[j] = -(GAP_OPEN + GAP_EXT * (j as i32));
        tb[j] = 2 | if j > 1 { 8 } else { 0 };
    }

    let xdrop = (breaklen as i32) * 7;
    let mut max_seen = 0i32;

    for i in 1..=rl {
        let j_lo = j_starts[i];
        let j_len = j_lens[i];
        let j_hi = j_lo + j_len - 1;
        let tb_off = row_offsets[i];

        // Column j = 0 (if inside band) is handled first; SIMD runs over j = max(1, j_lo)..=j_hi
        let simd_j_start = j_lo.max(1);
        let simd_len = if j_hi >= simd_j_start {
            j_hi - simd_j_start + 1
        } else {
            0
        };

        if j_lo == 0 {
            let e_val = -(GAP_OPEN + GAP_EXT * (i as i32));
            cur_h[0] = e_val;
            cur_e[0] = e_val;
            tb[tb_off] = 1 | if i > 1 { 4 } else { 0 };
        }

        if simd_len > 0 {
            for k in 0..=simd_len {
                let col = simd_j_start - 1 + k;
                ph_buf[k] = prev_h[col];
                pe_buf[k] = prev_e[col];
            }
            let out_off = simd_j_start - j_lo;
            banded_row(
                &ph_buf[..=simd_len],
                &pe_buf[..=simd_len],
                &mut cur_h[out_off..out_off + simd_len],
                &mut cur_e[out_off..out_off + simd_len],
                &mut tb[tb_off + out_off..tb_off + out_off + simd_len],
                &q_sub[simd_j_start - 1..simd_j_start - 1 + simd_len],
                r_sub[i - 1],
                SCORE_MATCH,
                SCORE_MISMATCH,
                GAP_OPEN,
                GAP_EXT,
            );
            if j_lo == 0 {
                let mut f = cur_h[0] - GAP_OPEN - GAP_EXT;
                let mut f_from_ext = 0u8;
                for k in 1..j_len {
                    if f > cur_h[k] {
                        cur_h[k] = f;
                        let tb_val = tb[tb_off + k];
                        tb[tb_off + k] = (tb_val & 0xF4) | 2 | f_from_ext;
                        let f_open = cur_h[k] - GAP_OPEN - GAP_EXT;
                        let f_ext = f - GAP_EXT;
                        if f_open >= f_ext {
                            f = f_open;
                            f_from_ext = 0;
                        } else {
                            f = f_ext;
                            f_from_ext = 8;
                        }
                    } else {
                        break;
                    }
                }
            }
        }

        let prev_lo = j_starts[i - 1];
        let prev_len = j_lens[i - 1];
        for col in prev_lo..prev_lo + prev_len {
            prev_h[col] = NEG_INF;
            prev_e[col] = NEG_INF;
        }
        let mut row_max = NEG_INF;
        for k in 0..j_len {
            let h = cur_h[k];
            prev_h[j_lo + k] = h;
            prev_e[j_lo + k] = cur_e[k];
            if h > row_max {
                row_max = h;
            }
        }
        if row_max > max_seen {
            max_seen = row_max;
        }
        if row_max < max_seen - xdrop {
            return GapResult::Split;
        }
    }

    let end_score = prev_h[ql];
    if end_score <= NEG_INF / 2 || end_score < max_seen - xdrop {
        return GapResult::Split;
    }

    let mut ops: Vec<EditOp> = Vec::with_capacity(rl + ql);
    let mut i = rl;
    let mut j = ql;
    let mut state = 0u8;

    while i > 0 || j > 0 {
        let j_lo = j_starts[i];
        if j < j_lo || j >= j_lo + j_lens[i] {
            return GapResult::Split;
        }
        let code = tb[row_offsets[i] + (j - j_lo)];
        if state == 0 {
            let dir = code & 3;
            if dir == 0 {
                ops.push(EditOp::MatchOrSub);
                i -= 1;
                j -= 1;
            } else if dir == 1 {
                state = 1;
            } else {
                state = 2;
            }
        } else if state == 1 {
            ops.push(EditOp::DelQ);
            let stay = (code & 4) != 0;
            i -= 1;
            if !stay {
                state = 0;
            }
        } else {
            ops.push(EditOp::InsQ);
            let stay = (code & 8) != 0;
            j -= 1;
            if !stay {
                state = 0;
            }
        }
    }
    ops.reverse();
    wrap_ops(ops)
}

/// Banded X-drop end extension (forward direction; pass reversed slices for left extension).
/// Returns `(r_ext_len, q_ext_len, edits_in_forward_order)`.
fn extend_end_xdrop(
    r_slice: &[u8],
    q_slice: &[u8],
    breaklen: usize,
    optimize: bool,
    scratch: &mut GapScratch,
) -> (usize, usize, Vec<EditOp>) {
    if r_slice.is_empty() || q_slice.is_empty() || breaklen == 0 {
        return (0, 0, Vec::new());
    }

    // Fast exact match prefix first via SIMD
    let exact_pref = lcp_extend(r_slice, q_slice);
    let r_rem = &r_slice[exact_pref..];
    let q_rem = &q_slice[exact_pref..];
    if r_rem.is_empty() || q_rem.is_empty() {
        return (exact_pref, exact_pref, vec![EditOp::MatchOrSub; exact_pref]);
    }

    // Limit extension window to avoid runaway on huge unaligned tails
    let xdrop = (breaklen as i32) * 7;
    let max_steps = r_rem.len().min(q_rem.len() + breaklen).min(16_384);
    let max_q = q_rem.len().min(max_steps + breaklen).min(16_384);
    let band_half = (breaklen / 2 + 16).min(160);
    let j_width = 2 * band_half + 2;

    scratch.j_starts.clear();
    scratch.j_lens.clear();
    scratch.row_offsets.clear();
    scratch.tb.clear();

    scratch.prev_h.clear();
    scratch.prev_h.resize(max_q + 2, NEG_INF);
    scratch.prev_e.clear();
    scratch.prev_e.resize(max_q + 2, NEG_INF);
    scratch.cur_h.clear();
    scratch.cur_h.resize(j_width + 2, NEG_INF);
    scratch.cur_e.clear();
    scratch.cur_e.resize(j_width + 2, NEG_INF);
    scratch.ph_buf.clear();
    scratch.ph_buf.resize(j_width + 2, NEG_INF);
    scratch.pe_buf.clear();
    scratch.pe_buf.resize(j_width + 2, NEG_INF);

    let j_starts = &mut scratch.j_starts;
    let j_lens = &mut scratch.j_lens;
    let row_offsets = &mut scratch.row_offsets;
    let tb = &mut scratch.tb;
    let prev_h = &mut scratch.prev_h;
    let prev_e = &mut scratch.prev_e;
    let cur_h = &mut scratch.cur_h;
    let cur_e = &mut scratch.cur_e;
    let ph_buf = &mut scratch.ph_buf;
    let pe_buf = &mut scratch.pe_buf;

    // Row 0
    let j0_len = (band_half + 1).min(max_q + 1);
    j_starts.push(0);
    j_lens.push(j0_len);
    row_offsets.push(0);
    tb.resize(j0_len, 0);
    prev_h[0] = 0;
    for j in 1..j0_len {
        prev_h[j] = -(GAP_OPEN + GAP_EXT * (j as i32));
        tb[j] = 2 | if j > 1 { 8 } else { 0 };
    }

    let mut best_score = 0i32;
    let mut best_i = 0usize;
    let mut best_j = 0usize;
    let mut end_hit_score = NEG_INF;
    let mut end_hit_ij: Option<(usize, usize)> = None;
    let mut center_j = 0usize;

    for i in 1..=max_steps {
        let j_lo = center_j.saturating_sub(band_half);
        let j_hi = (center_j + band_half).min(max_q);
        let j_len = j_hi - j_lo + 1;

        let tb_off = tb.len();
        row_offsets.push(tb_off);
        j_starts.push(j_lo);
        j_lens.push(j_len);
        tb.resize(tb_off + j_len, 0);

        let simd_j_start = j_lo.max(1);
        let simd_len = if j_hi >= simd_j_start {
            j_hi - simd_j_start + 1
        } else {
            0
        };

        if j_lo == 0 {
            let e_val = -(GAP_OPEN + GAP_EXT * (i as i32));
            cur_h[0] = e_val;
            cur_e[0] = e_val;
            tb[tb_off] = 1 | if i > 1 { 4 } else { 0 };
        }

        if simd_len > 0 {
            for k in 0..=simd_len {
                let col = simd_j_start - 1 + k;
                ph_buf[k] = prev_h[col];
                pe_buf[k] = prev_e[col];
            }
            let out_off = simd_j_start - j_lo;
            banded_row(
                &ph_buf[..=simd_len],
                &pe_buf[..=simd_len],
                &mut cur_h[out_off..out_off + simd_len],
                &mut cur_e[out_off..out_off + simd_len],
                &mut tb[tb_off + out_off..tb_off + out_off + simd_len],
                &q_rem[simd_j_start - 1..simd_j_start - 1 + simd_len],
                r_rem[i - 1],
                SCORE_MATCH,
                SCORE_MISMATCH,
                GAP_OPEN,
                GAP_EXT,
            );
            if j_lo == 0 {
                let mut f = cur_h[0] - GAP_OPEN - GAP_EXT;
                let mut f_from_ext = 0u8;
                for k in 1..j_len {
                    if f > cur_h[k] {
                        cur_h[k] = f;
                        let tb_val = tb[tb_off + k];
                        tb[tb_off + k] = (tb_val & 0xF4) | 2 | f_from_ext;
                        let f_open = cur_h[k] - GAP_OPEN - GAP_EXT;
                        let f_ext = f - GAP_EXT;
                        if f_open >= f_ext {
                            f = f_open;
                            f_from_ext = 0;
                        } else {
                            f = f_ext;
                            f_from_ext = 8;
                        }
                    } else {
                        break;
                    }
                }
            }
        }

        // Clear old prev band and write cur
        let prev_lo = j_starts[i - 1];
        let prev_len = j_lens[i - 1];
        for col in prev_lo..prev_lo + prev_len {
            prev_h[col] = NEG_INF;
            prev_e[col] = NEG_INF;
        }

        let mut row_max = NEG_INF;
        let mut row_max_j = j_lo;
        for k in 0..j_len {
            let h = cur_h[k];
            let col = j_lo + k;
            prev_h[col] = h;
            prev_e[col] = cur_e[k];
            if h > row_max {
                row_max = h;
                row_max_j = col;
            }
            if !optimize && (i == r_rem.len() || col == q_rem.len()) && h > end_hit_score {
                end_hit_score = h;
                end_hit_ij = Some((i, col));
            }
        }

        if row_max > best_score {
            best_score = row_max;
            best_i = i;
            best_j = row_max_j;
        }
        center_j = row_max_j + 1;

        if row_max < best_score - xdrop {
            break;
        }
    }

    let (target_i, target_j) = if !optimize {
        if let Some((ei, ej)) = end_hit_ij {
            if end_hit_score >= best_score - xdrop {
                (ei, ej)
            } else {
                (best_i, best_j)
            }
        } else {
            (best_i, best_j)
        }
    } else {
        (best_i, best_j)
    };

    if target_i == 0 && target_j == 0 {
        return (exact_pref, exact_pref, vec![EditOp::MatchOrSub; exact_pref]);
    }

    // Backtrack from (target_i, target_j) to (0, 0)
    let mut ops: Vec<EditOp> = Vec::with_capacity(exact_pref + target_i + target_j);
    let mut i = target_i;
    let mut j = target_j;
    let mut state = 0u8;
    while i > 0 || j > 0 {
        let j_lo = j_starts[i];
        let code = tb[row_offsets[i] + (j - j_lo)];
        if state == 0 {
            let dir = code & 3;
            if dir == 0 {
                ops.push(EditOp::MatchOrSub);
                i -= 1;
                j -= 1;
            } else if dir == 1 {
                state = 1;
            } else {
                state = 2;
            }
        } else if state == 1 {
            ops.push(EditOp::DelQ);
            let stay = (code & 4) != 0;
            i -= 1;
            if !stay {
                state = 0;
            }
        } else {
            ops.push(EditOp::InsQ);
            let stay = (code & 8) != 0;
            j -= 1;
            if !stay {
                state = 0;
            }
        }
    }
    ops.reverse();

    if exact_pref > 0 {
        let mut full = Vec::with_capacity(exact_pref + ops.len());
        full.resize(exact_pref, EditOp::MatchOrSub);
        full.extend(ops);
        (exact_pref + target_i, exact_pref + target_j, full)
    } else {
        (target_i, target_j, ops)
    }
}

fn extend_cluster(
    cl: &Cluster,
    rseq: &[u8],
    qseq: &[u8],
    opts: &NucmerOpts,
    scratch: &mut GapScratch,
) -> Vec<DeltaAlignment> {
    let anchors = normalize_anchors(&cl.anchors);
    if anchors.is_empty() {
        return Vec::new();
    }

    // Align all inter-anchor gaps (parallelize inside huge clusters!)
    let n_gaps = anchors.len() - 1;
    let gap_results: Vec<GapResult> = if n_gaps >= 256 {
        (0..n_gaps)
            .into_par_iter()
            .map_init(GapScratch::default, |sc, k| {
                let a = anchors[k];
                let b = anchors[k + 1];
                align_gap(
                    &rseq[a.r0 + a.len..b.r0],
                    &qseq[a.q0 + a.len..b.q0],
                    opts.breaklen,
                    sc,
                )
            })
            .collect()
    } else {
        (0..n_gaps)
            .map(|k| {
                let a = anchors[k];
                let b = anchors[k + 1];
                align_gap(
                    &rseq[a.r0 + a.len..b.r0],
                    &qseq[a.q0 + a.len..b.q0],
                    opts.breaklen,
                    scratch,
                )
            })
            .collect()
    };

    // Split into contiguous sub-segments wherever a gap returned GapResult::Split
    let mut sub_ranges: Vec<(usize, usize)> = Vec::new();
    let mut seg_start = 0usize;
    for (k, res) in gap_results.iter().enumerate() {
        if matches!(res, GapResult::Split) {
            sub_ranges.push((seg_start, k));
            seg_start = k + 1;
        }
    }
    sub_ranges.push((seg_start, anchors.len() - 1));

    let qlen = qseq.len();
    let mut alignments: Vec<DeltaAlignment> = Vec::with_capacity(sub_ranges.len());

    for (s_idx, e_idx) in sub_ranges {
        let first_a = anchors[s_idx];
        let last_a = anchors[e_idx];

        // Optional left extension before first_a
        let (left_r, left_q, left_ops) = if opts.extend && first_a.r0 > 0 && first_a.q0 > 0 {
            let max_left = (first_a.r0.min(first_a.q0 + opts.breaklen)).min(16_384);
            let max_left_q = (first_a.q0.min(first_a.r0 + opts.breaklen)).min(16_384);
            let mut r_rev = std::mem::take(&mut scratch.r_rev);
            let mut q_rev = std::mem::take(&mut scratch.q_rev);
            r_rev.clear();
            r_rev.extend(rseq[first_a.r0 - max_left..first_a.r0].iter().rev().copied());
            q_rev.clear();
            q_rev.extend(qseq[first_a.q0 - max_left_q..first_a.q0].iter().rev().copied());
            let (lr, lq, mut ops) =
                extend_end_xdrop(&r_rev, &q_rev, opts.breaklen, opts.optimize, scratch);
            scratch.r_rev = r_rev;
            scratch.q_rev = q_rev;
            ops.reverse();
            (lr, lq, ops)
        } else {
            (0, 0, Vec::new())
        };

        // Optional right extension after last_a
        let last_r_end = last_a.r0 + last_a.len;
        let last_q_end = last_a.q0 + last_a.len;
        let (right_r, right_q, right_ops) =
            if opts.extend && last_r_end < rseq.len() && last_q_end < qseq.len() {
                extend_end_xdrop(
                    &rseq[last_r_end..],
                    &qseq[last_q_end..],
                    opts.breaklen,
                    opts.optimize,
                    scratch,
                )
            } else {
                (0, 0, Vec::new())
            };

        let r0_start = first_a.r0 - left_r;
        let q0_start = first_a.q0 - left_q;
        let r0_end = last_r_end + right_r; // exclusive
        let q0_end = last_q_end + right_q; // exclusive

        // Encode into MUMmer 3 signed delta offsets and count exact errors
        let mut deltas: Vec<i64> = Vec::new();
        let mut errors: i64 = 0;
        let mut r_cur = r0_start;
        let mut q_cur = q0_start;
        let mut step: i64 = 1;

        #[allow(clippy::too_many_arguments)]
        fn apply_ops(
            ops: &[EditOp],
            rseq: &[u8],
            qseq: &[u8],
            r_cur: &mut usize,
            q_cur: &mut usize,
            step: &mut i64,
            errors: &mut i64,
            deltas: &mut Vec<i64>,
        ) {
            for &op in ops {
                match op {
                    EditOp::MatchOrSub => {
                        let rb = rseq[*r_cur];
                        let qb = qseq[*q_cur];
                        if rb != qb || !matches!(rb, b'a' | b'c' | b'g' | b't') {
                            *errors += 1;
                        }
                        *r_cur += 1;
                        *q_cur += 1;
                        *step += 1;
                    }
                    EditOp::InsQ => {
                        deltas.push(-*step);
                        *step = 1;
                        *q_cur += 1;
                        *errors += 1;
                    }
                    EditOp::DelQ => {
                        deltas.push(*step);
                        *step = 1;
                        *r_cur += 1;
                        *errors += 1;
                    }
                }
            }
        }

        apply_ops(
            &left_ops,
            rseq,
            qseq,
            &mut r_cur,
            &mut q_cur,
            &mut step,
            &mut errors,
            &mut deltas,
        );
        for k in s_idx..=e_idx {
            let a = anchors[k];
            // Anchor itself is an exact ACGT match of length a.len!
            r_cur += a.len;
            q_cur += a.len;
            step += a.len as i64;
            if k < e_idx {
                if let GapResult::Connected(ref ops) = gap_results[k] {
                    apply_ops(
                        ops,
                        rseq,
                        qseq,
                        &mut r_cur,
                        &mut q_cur,
                        &mut step,
                        &mut errors,
                        &mut deltas,
                    );
                }
            }
        }
        apply_ops(
            &right_ops,
            rseq,
            qseq,
            &mut r_cur,
            &mut q_cur,
            &mut step,
            &mut errors,
            &mut deltas,
        );

        debug_assert_eq!(r_cur, r0_end);
        debug_assert_eq!(q_cur, q0_end);

        let s_r = (r0_start + 1) as i64;
        let e_r = r0_end as i64;
        let (s_q, e_q) = if cl.is_rev {
            ((qlen - q0_start) as i64, (qlen - q0_end + 1) as i64)
        } else {
            ((q0_start + 1) as i64, q0_end as i64)
        };

        alignments.push(DeltaAlignment {
            s_r,
            e_r,
            s_q,
            e_q,
            errors,
            sim_errors: errors,
            non_alpha: 0,
            deltas,
        });
    }

    alignments
}
