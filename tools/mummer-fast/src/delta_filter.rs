use crate::delta::{read_delta, write_delta, DeltaAlignment, DeltaFile};
use rustc_hash::FxHashMap;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::io::{self, BufWriter, Write};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct DeltaFilterOpts {
    pub one_to_one: bool,
    pub global: bool,
    pub many_to_many: bool,
    pub qry_lis: bool,
    pub ref_lis: bool,
    pub min_idy: f32,
    pub min_len: i64,
    pub min_uniq: f32,
    pub max_olap: f32,
    pub delta_path: String,
}

pub fn print_help() {
    println!(
        "delta-filter (mummer-fast v0.2.0)\n\
         Filter a MUMmer .delta alignment file by identity, length, uniqueness, and LIS.\n\n\
         Usage: delta-filter [options] <deltafile>\n\n\
         Options:\n\
         \x20 -1          1-to-1 alignment allowing rearrangements (intersection of -r and -q)\n\
         \x20 -g          1-to-1 global alignment without rearrangements\n\
         \x20 -m          many-to-many alignment allowing rearrangements (union of -r and -q)\n\
         \x20 -q          query LIS (maps each query position to best ref hit)\n\
         \x20 -r          reference LIS (maps each ref position to best query hit)\n\
         \x20 -i <float>  minimum percent identity [0, 100] (default 0)\n\
         \x20 -l <int>    minimum alignment length (default 0)\n\
         \x20 -u <float>  minimum alignment uniqueness [0, 100] (default 0)\n\
         \x20 -o <float>  maximum alignment overlap percent for -r/-q [0, 100] (default 100)\n\
         \x20 -h          show this help"
    );
}

pub fn parse_args(args: &[String]) -> Result<Option<DeltaFilterOpts>, String> {
    let mut opts = DeltaFilterOpts {
        one_to_one: false,
        global: false,
        many_to_many: false,
        qry_lis: false,
        ref_lis: false,
        min_idy: 0.0,
        min_len: 0,
        min_uniq: 0.0,
        max_olap: 100.0,
        delta_path: String::new(),
    };

    let mut pos: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-h" || a == "--help" {
            print_help();
            return Ok(None);
        } else if a == "-i" || a == "-l" || a == "-u" || a == "-o" {
            i += 1;
            let v = args
                .get(i)
                .ok_or_else(|| format!("missing argument for {}", a))?;
            match a {
                "-i" => {
                    opts.min_idy = v
                        .parse::<f32>()
                        .map_err(|_| format!("invalid -i value '{}'", v))?;
                }
                "-l" => {
                    opts.min_len = v
                        .parse::<i64>()
                        .map_err(|_| format!("invalid -l value '{}'", v))?;
                }
                "-u" => {
                    opts.min_uniq = v
                        .parse::<f32>()
                        .map_err(|_| format!("invalid -u value '{}'", v))?;
                }
                "-o" => {
                    opts.max_olap = v
                        .parse::<f32>()
                        .map_err(|_| format!("invalid -o value '{}'", v))?;
                }
                _ => unreachable!(),
            }
        } else if a.starts_with('-') && a.len() > 1 && !a.starts_with("--") {
            let bytes = a.as_bytes();
            let mut j = 1;
            while j < bytes.len() {
                match bytes[j] {
                    b'1' => opts.one_to_one = true,
                    b'g' => opts.global = true,
                    b'm' => opts.many_to_many = true,
                    b'q' => opts.qry_lis = true,
                    b'r' => opts.ref_lis = true,
                    b'h' => {
                        print_help();
                        return Ok(None);
                    }
                    b'i' | b'l' | b'u' | b'o' => {
                        let rest = &a[j + 1..];
                        let val_str = if !rest.is_empty() {
                            rest
                        } else {
                            i += 1;
                            args.get(i)
                                .ok_or_else(|| format!("missing argument for -{}", bytes[j] as char))?
                                .as_str()
                        };
                        match bytes[j] {
                            b'i' => {
                                opts.min_idy = val_str
                                    .parse::<f32>()
                                    .map_err(|_| format!("invalid -i value '{}'", val_str))?;
                            }
                            b'l' => {
                                opts.min_len = val_str
                                    .parse::<i64>()
                                    .map_err(|_| format!("invalid -l value '{}'", val_str))?;
                            }
                            b'u' => {
                                opts.min_uniq = val_str
                                    .parse::<f32>()
                                    .map_err(|_| format!("invalid -u value '{}'", val_str))?;
                            }
                            b'o' => {
                                opts.max_olap = val_str
                                    .parse::<f32>()
                                    .map_err(|_| format!("invalid -o value '{}'", val_str))?;
                            }
                            _ => unreachable!(),
                        }
                        break;
                    }
                    c => return Err(format!("unknown delta-filter option '-{}'", c as char)),
                }
                j += 1;
            }
        } else if a.starts_with('-') {
            return Err(format!("unknown delta-filter option '{}'", a));
        } else {
            pos.push(args[i].clone());
        }
        i += 1;
    }

    if pos.len() != 1 {
        return Err("delta-filter requires exactly one <deltafile> argument".to_string());
    }
    opts.delta_path = pos.into_iter().next().unwrap();
    Ok(Some(opts))
}

#[derive(Clone)]
struct FlatAln {
    rec_idx: usize,
    aln_idx: usize,
    ref_seq_id: usize,
    qry_seq_id: usize,
    lo_r: i64,
    hi_r: i64,
    lo_q: i64,
    hi_q: i64,
    frame_r: i32,
    frame_q: i32,
    idy: f64,
    alive: bool,
}

pub fn filter_delta(delta: &mut DeltaFile, opts: &DeltaFilterOpts) {
    let mut ref_map: FxHashMap<String, usize> = FxHashMap::default();
    let mut qry_map: FxHashMap<String, usize> = FxHashMap::default();
    let mut flat: Vec<FlatAln> = Vec::new();

    for (ri, rec) in delta.records.iter().enumerate() {
        let r_sid = if let Some(&id) = ref_map.get(&rec.ref_id) {
            id
        } else {
            let id = ref_map.len();
            ref_map.insert(rec.ref_id.clone(), id);
            id
        };
        let q_sid = if let Some(&id) = qry_map.get(&rec.qry_id) {
            id
        } else {
            let id = qry_map.len();
            qry_map.insert(rec.qry_id.clone(), id);
            id
        };

        for (ai, aln) in rec.aligns.iter().enumerate() {
            let idy = aln.idy_f32();
            let pass_i = idy >= opts.min_idy;
            let pass_l = aln.len_r() >= opts.min_len && aln.len_q() >= opts.min_len;
            flat.push(FlatAln {
                rec_idx: ri,
                aln_idx: ai,
                ref_seq_id: r_sid,
                qry_seq_id: q_sid,
                lo_r: aln.lo_r(),
                hi_r: aln.hi_r(),
                lo_q: aln.lo_q(),
                hi_q: aln.hi_q(),
                frame_r: aln.frame_r(),
                frame_q: aln.frame_q(),
                idy: idy as f64,
                alive: pass_i && pass_l,
            });
        }
    }

    // Order of operations: -i -l -u -q -r -g -m -1
    if opts.min_uniq > 0.0 {
        apply_uniqueness(&mut flat, ref_map.len(), qry_map.len(), opts.min_uniq as f64);
    }

    let max_olap = (opts.max_olap as f64 / 100.0).clamp(0.0, 1.0);

    if opts.qry_lis {
        let keep = compute_axis_lis(&flat, qry_map.len(), false, max_olap);
        for (i, f) in flat.iter_mut().enumerate() {
            f.alive &= keep[i];
        }
    }

    if opts.ref_lis {
        let keep = compute_axis_lis(&flat, ref_map.len(), true, max_olap);
        for (i, f) in flat.iter_mut().enumerate() {
            f.alive &= keep[i];
        }
    }

    if opts.global {
        let keep = compute_global_lis(&flat, delta.records.len(), max_olap);
        for (i, f) in flat.iter_mut().enumerate() {
            f.alive &= keep[i];
        }
    }

    if opts.many_to_many {
        let keep_r = compute_axis_lis(&flat, ref_map.len(), true, max_olap);
        let keep_q = compute_axis_lis(&flat, qry_map.len(), false, max_olap);
        for (i, f) in flat.iter_mut().enumerate() {
            f.alive &= keep_r[i] || keep_q[i];
        }
    }

    if opts.one_to_one {
        let keep_r = compute_axis_lis(&flat, ref_map.len(), true, max_olap);
        let keep_q = compute_axis_lis(&flat, qry_map.len(), false, max_olap);
        for (i, f) in flat.iter_mut().enumerate() {
            f.alive &= keep_r[i] && keep_q[i];
        }
    }

    // Rebuild records preserving exact original order
    let mut keep_flags: Vec<Vec<bool>> = delta
        .records
        .iter()
        .map(|r| vec![false; r.aligns.len()])
        .collect();
    for f in &flat {
        if f.alive {
            keep_flags[f.rec_idx][f.aln_idx] = true;
        }
    }

    for (ri, rec) in delta.records.iter_mut().enumerate() {
        let flags = &keep_flags[ri];
        let mut new_aligns: Vec<DeltaAlignment> = Vec::new();
        for (ai, aln) in rec.aligns.drain(..).enumerate() {
            if flags[ai] {
                new_aligns.push(aln);
            }
        }
        rec.aligns = new_aligns;
    }
    delta.records.retain(|r| !r.aligns.is_empty());
}

fn apply_uniqueness(flat: &mut [FlatAln], n_ref: usize, n_qry: usize, min_uniq: f64) {
    let mut ref_groups: Vec<Vec<usize>> = vec![Vec::new(); n_ref];
    let mut qry_groups: Vec<Vec<usize>> = vec![Vec::new(); n_qry];
    for (i, f) in flat.iter().enumerate() {
        if f.alive {
            ref_groups[f.ref_seq_id].push(i);
            qry_groups[f.qry_seq_id].push(i);
        }
    }

    let mut pass = vec![true; flat.len()];
    for grp in &ref_groups {
        check_group_uniq(flat, grp, true, min_uniq, &mut pass);
    }
    for grp in &qry_groups {
        check_group_uniq(flat, grp, false, min_uniq, &mut pass);
    }
    for (i, f) in flat.iter_mut().enumerate() {
        f.alive &= pass[i];
    }
}

fn check_group_uniq(
    flat: &[FlatAln],
    grp: &[usize],
    is_ref: bool,
    min_uniq: f64,
    pass: &mut [bool],
) {
    if grp.len() <= 1 {
        return;
    }
    // Coordinate-compressed overlap count via events
    let mut events: Vec<(i64, i32)> = Vec::with_capacity(grp.len() * 2);
    for &idx in grp {
        let (lo, hi) = if is_ref {
            (flat[idx].lo_r, flat[idx].hi_r)
        } else {
            (flat[idx].lo_q, flat[idx].hi_q)
        };
        events.push((lo, 1));
        events.push((hi + 1, -1));
    }
    events.sort_unstable();

    // Build unique segments where coverage == 1
    let mut uniq_segs: Vec<(i64, i64)> = Vec::new();
    let mut cov = 0i32;
    let mut i = 0;
    while i < events.len() {
        let pos = events[i].0;
        while i < events.len() && events[i].0 == pos {
            cov += events[i].1;
            i += 1;
        }
        if cov == 1 && i < events.len() {
            let next_pos = events[i].0;
            if next_pos > pos {
                uniq_segs.push((pos, next_pos - 1));
            }
        }
    }

    // Prefix sum of unique segment lengths for O(log N) query per interval
    let mut pref: Vec<i64> = Vec::with_capacity(uniq_segs.len() + 1);
    pref.push(0);
    for &(a, b) in &uniq_segs {
        pref.push(pref.last().unwrap() + (b - a + 1));
    }

    for &idx in grp {
        let (lo, hi) = if is_ref {
            (flat[idx].lo_r, flat[idx].hi_r)
        } else {
            (flat[idx].lo_q, flat[idx].hi_q)
        };
        let len = hi - lo + 1;
        let first = uniq_segs.partition_point(|&(_, b)| b < lo);
        let mut uniq_bases = 0i64;
        for &(a, b) in &uniq_segs[first..] {
            if a > hi {
                break;
            }
            let ov_lo = a.max(lo);
            let ov_hi = b.min(hi);
            if ov_hi >= ov_lo {
                uniq_bases += ov_hi - ov_lo + 1;
            }
        }
        let pct = (uniq_bases as f64 / len as f64) * 100.0;
        if pct < min_uniq {
            pass[idx] = false;
        }
    }
}

/// Weighted LIS per sequence along either Reference (`is_ref=true`) or Query (`is_ref=false`) axis.
fn compute_axis_lis(flat: &[FlatAln], n_seqs: usize, is_ref: bool, max_olap: f64) -> Vec<bool> {
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); n_seqs];
    for (i, f) in flat.iter().enumerate() {
        if f.alive {
            let sid = if is_ref { f.ref_seq_id } else { f.qry_seq_id };
            groups[sid].push(i);
        }
    }

    let mut keep = vec![false; flat.len()];

    for grp in &mut groups {
        if grp.is_empty() {
            continue;
        }
        if grp.len() == 1 {
            keep[grp[0]] = true;
            continue;
        }

        // Sort by (lo ASC, hi ASC, original index ASC)
        grp.sort_by(|&a, &b| {
            let (la, ha) = if is_ref {
                (flat[a].lo_r, flat[a].hi_r)
            } else {
                (flat[a].lo_q, flat[a].hi_q)
            };
            let (lb, hb) = if is_ref {
                (flat[b].lo_r, flat[b].hi_r)
            } else {
                (flat[b].lo_q, flat[b].hi_q)
            };
            la.cmp(&lb).then_with(|| ha.cmp(&hb)).then_with(|| a.cmp(&b))
        });

        let m = grp.len();
        let mut score = vec![0.0f64; m];
        let mut prev: Vec<Option<usize>> = vec![None; m];

        // Track finished intervals (hi < current lo) with a min-heap keyed by hi
        let mut active: Vec<usize> = Vec::new();
        let mut heap: BinaryHeap<Reverse<(i64, usize)>> = BinaryHeap::new();
        let mut best_done_score: f64 = -1.0;
        let mut best_done_idx: Option<usize> = None;

        let mut global_best_score: f64 = -1.0;
        let mut global_best_idx: usize = 0;

        for j in 0..m {
            let fj = &flat[grp[j]];
            let (loj, hij) = if is_ref { (fj.lo_r, fj.hi_r) } else { (fj.lo_q, fj.hi_q) };
            let lenj = (hij - loj + 1) as f64;
            let weight_j = lenj * fj.idy;

            // Pop all intervals strictly before loj into best_done
            let mut popped_any = false;
            while let Some(&Reverse((hi_i, idx_i))) = heap.peek() {
                if hi_i < loj {
                    heap.pop();
                    popped_any = true;
                    if score[idx_i] >= best_done_score {
                        best_done_score = score[idx_i];
                        best_done_idx = Some(idx_i);
                    }
                } else {
                    break;
                }
            }
            if popped_any {
                active.retain(|&idx_i| {
                    let fi = &flat[grp[idx_i]];
                    let hi_i = if is_ref { fi.hi_r } else { fi.hi_q };
                    hi_i >= loj
                });
            }

            let mut best_s = weight_j;
            let mut best_p: Option<usize> = None;

            if let Some(di) = best_done_idx {
                let cand = best_done_score + weight_j;
                if cand >= best_s {
                    best_s = cand;
                    best_p = Some(di);
                }
            }

            // Check overlapping active intervals
            for &i in &active {
                let fi = &flat[grp[i]];
                let (loi, hii) = if is_ref { (fi.lo_r, fi.hi_r) } else { (fi.lo_q, fi.hi_q) };
                if loi >= loj || hii >= hij {
                    continue;
                }
                let leni = (hii - loi + 1) as f64;
                let ov = (hii - loj + 1).max(0) as f64;
                if ov > max_olap * leni || ov > max_olap * lenj {
                    continue;
                }
                let cand = score[i] + (lenj - ov) * fj.idy;
                if cand > best_s || (cand == best_s && best_p.is_none()) {
                    best_s = cand;
                    best_p = Some(i);
                }
            }

            score[j] = best_s;
            prev[j] = best_p;
            active.push(j);
            heap.push(Reverse((hij, j)));

            if best_s >= global_best_score {
                global_best_score = best_s;
                global_best_idx = j;
            }
        }

        let mut cur = Some(global_best_idx);
        while let Some(u) = cur {
            keep[grp[u]] = true;
            cur = prev[u];
        }
    }

    keep
}

/// Global 1-to-1 mutually consistent LIS per `(ref_id, qry_id)` pair (`-g`).
fn compute_global_lis(flat: &[FlatAln], n_recs: usize, max_olap: f64) -> Vec<bool> {
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); n_recs];
    for (i, f) in flat.iter().enumerate() {
        if f.alive {
            groups[f.rec_idx].push(i);
        }
    }

    let mut keep = vec![false; flat.len()];

    for grp in &mut groups {
        if grp.is_empty() {
            continue;
        }
        if grp.len() == 1 {
            keep[grp[0]] = true;
            continue;
        }

        grp.sort_by(|&a, &b| {
            flat[a]
                .lo_r
                .cmp(&flat[b].lo_r)
                .then_with(|| flat[a].hi_r.cmp(&flat[b].hi_r))
                .then_with(|| a.cmp(&b))
        });

        let m = grp.len();
        let mut score = vec![0.0f64; m];
        let mut prev: Vec<Option<usize>> = vec![None; m];
        let mut global_best_score: f64 = -1.0;
        let mut global_best_idx: usize = 0;

        for j in 0..m {
            let fj = &flat[grp[j]];
            let len_rj = (fj.hi_r - fj.lo_r + 1) as f64;
            let len_qj = (fj.hi_q - fj.lo_q + 1) as f64;
            let base_j = (len_rj + len_qj) * 0.5 * fj.idy;
            let mut best_s = base_j;
            let mut best_p: Option<usize> = None;

            for i in 0..j {
                let fi = &flat[grp[i]];
                if fi.frame_r != fj.frame_r || fi.frame_q != fj.frame_q {
                    continue;
                }
                if fi.lo_r >= fj.lo_r || fi.hi_r >= fj.hi_r {
                    continue;
                }
                let q_ok = if fj.frame_q > 0 {
                    fi.lo_q < fj.lo_q && fi.hi_q < fj.hi_q
                } else {
                    fi.lo_q > fj.lo_q && fi.hi_q > fj.hi_q
                };
                if !q_ok {
                    continue;
                }
                let len_ri = (fi.hi_r - fi.lo_r + 1) as f64;
                let len_qi = (fi.hi_q - fi.lo_q + 1) as f64;
                let ov_r = (fi.hi_r - fj.lo_r + 1).max(0) as f64;
                let ov_q = if fj.frame_q > 0 {
                    (fi.hi_q - fj.lo_q + 1).max(0) as f64
                } else {
                    (fj.hi_q - fi.lo_q + 1).max(0) as f64
                };
                if ov_r > max_olap * len_ri
                    || ov_r > max_olap * len_rj
                    || ov_q > max_olap * len_qi
                    || ov_q > max_olap * len_qj
                {
                    continue;
                }
                let eff_r = (len_rj - ov_r).max(0.0);
                let eff_q = (len_qj - ov_q).max(0.0);
                let cand = score[i] + (eff_r + eff_q) * 0.5 * fj.idy;
                if cand > best_s {
                    best_s = cand;
                    best_p = Some(i);
                }
            }

            score[j] = best_s;
            prev[j] = best_p;
            if best_s >= global_best_score {
                global_best_score = best_s;
                global_best_idx = j;
            }
        }

        let mut cur = Some(global_best_idx);
        while let Some(u) = cur {
            keep[grp[u]] = true;
            cur = prev[u];
        }
    }

    keep
}

pub fn run(args: &[String]) -> Result<(), String> {
    let opts = match parse_args(args)? {
        Some(o) => o,
        None => return Ok(()),
    };
    let mut delta = read_delta(Path::new(&opts.delta_path))?;
    filter_delta(&mut delta, &opts);

    let stdout = io::stdout();
    let mut out = BufWriter::with_capacity(1 << 20, stdout.lock());
    write_delta(&delta, &mut out).map_err(|e| e.to_string())?;
    out.flush().map_err(|e| e.to_string())
}
