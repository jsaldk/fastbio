//! Multimer / Oligomer complex alignment (`-mm 1`), circular permutation
//! (`-mm 3` / `-cp`), and residue-index / sequence-dependent alignment (`-byresi`).
//!
//! Multimer alignment follows US-align / MM-align (Zhang et al. 2022 Nature Methods;
//! Mukherjee & Zhang 2009 NAR):
//! 1. Compute pairwise chain-to-chain TM-score matrix across compatible molecule types.
//! 2. Solve exact Kuhn-Munkres (Hungarian) linear sum assignment for initial chain mapping.
//! 3. Refine iteratively with chain-constrained complex-level SIMD DP + Hungarian
//!    chain re-assignment + joint Kabsch superposition, seeding from both the initial
//!    Hungarian joint superposition and top pairwise chain superpositions.

use crate::ffi::{d0_formula, kabsch_u3b, AlignResult, UsaOpts, Workspace};
use crate::structure::{Chain, Structure};

/// Result of aligning two structures (monomer, multimer, or CP), ready for formatting.
#[derive(Clone)]
pub struct PairReport {
    pub name1: String,
    pub name2: String,
    pub len1: usize,
    pub len2: usize,
    pub res: AlignResult,
    /// Aligned display strings (line1 = seq1 with '-'/'*', line_mid = ':'/'.'/' '/'*', line2 = seq2 with '-'/'*')
    pub aln1: String,
    pub aln_mid: String,
    pub aln2: String,
    pub is_cp: Option<bool>, // Some(true/false) when -mm 3 / -cp
    pub d_cut_display: f32,
    pub raw_name1: String,
    pub raw_name2: String,
}

/// Exact Kuhn-Munkres (Hungarian) algorithm for maximum-weight bipartite matching
/// on an `n1 x n2` non-negative score matrix. Returns pairs `(i, j)` sorted by `i`.
pub fn hungarian_max(scores: &[Vec<f64>]) -> Vec<(usize, usize)> {
    let n1 = scores.len();
    if n1 == 0 {
        return Vec::new();
    }
    let n2 = scores[0].len();
    if n2 == 0 {
        return Vec::new();
    }
    let n = n1.max(n2);
    let mut max_s = 0.0f64;
    for row in scores {
        for &v in row {
            if v > max_s {
                max_s = v;
            }
        }
    }
    // Scale to exact i64 fixed-point to guarantee 100% deterministic tie-breaking.
    const SCALE: f64 = 1_000_000.0;
    let max_i = (max_s * SCALE).round() as i64;
    let mut cost = vec![vec![max_i; n + 1]; n + 1];
    for i in 0..n1 {
        for j in 0..n2 {
            let v = if scores[i][j] > 0.0 {
                (scores[i][j] * SCALE).round() as i64
            } else {
                0
            };
            cost[i + 1][j + 1] = max_i - v;
        }
    }

    let inf = i64::MAX / 4;
    let mut u = vec![0i64; n + 1];
    let mut v = vec![0i64; n + 1];
    let mut p = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![inf; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = inf;
            let mut j1 = 0usize;
            for j in 1..=n {
                if !used[j] {
                    let cur = cost[i0][j] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut row_to_col = vec![None; n1];
    for j in 1..=n {
        if p[j] >= 1 && p[j] <= n1 && j <= n2 {
            row_to_col[p[j] - 1] = Some(j - 1);
        }
    }
    let mut out = Vec::new();
    for i in 0..n1 {
        if let Some(j) = row_to_col[i] {
            if scores[i][j] > 0.0 {
                out.push((i, j));
            }
        }
    }
    out
}

/// Build the 3-line gapped alignment display (`seq1`, `mid`, `seq2`) for a single chain pair.
pub fn format_chain_alignment(
    c1: &Chain,
    c2: &Chain,
    m1: &[i32],
    m2: &[i32],
    dpair: &[f32],
    l_ali: usize,
    d_cut: f32,
) -> (String, String, String) {
    let mut s1 = String::with_capacity(c1.n + c2.n);
    let mut sm = String::with_capacity(c1.n + c2.n);
    let mut s2 = String::with_capacity(c1.n + c2.n);
    let mut i1 = 1usize;
    let mut i2 = 1usize;
    for k in 1..=l_ali {
        let a = m1[k] as usize;
        let b = m2[k] as usize;
        while i1 < a {
            s1.push(c1.seq[i1] as char);
            sm.push(' ');
            s2.push('-');
            i1 += 1;
        }
        while i2 < b {
            s1.push('-');
            sm.push(' ');
            s2.push(c2.seq[i2] as char);
            i2 += 1;
        }
        s1.push(c1.seq[a] as char);
        sm.push(if dpair[k] < d_cut { ':' } else { '.' });
        s2.push(c2.seq[b] as char);
        i1 = a + 1;
        i2 = b + 1;
    }
    while i1 <= c1.n {
        s1.push(c1.seq[i1] as char);
        sm.push(' ');
        s2.push('-');
        i1 += 1;
    }
    while i2 <= c2.n {
        s1.push('-');
        sm.push(' ');
        s2.push(c2.seq[i2] as char);
        i2 += 1;
    }
    (s1, sm, s2)
}

/// Build a PairReport for a single monomer pair result.
#[allow(clippy::too_many_arguments)]
pub fn make_monomer_report_fmt(
    raw1: &str,
    raw2: &str,
    c1: &Chain,
    c2: &Chain,
    res: AlignResult,
    include_model: bool,
    d_cut: f32,
    is_cp: Option<bool>,
    need_aln_strings: bool,
) -> PairReport {
    let name1 = format!("{}{}", raw1, c1.label_suffix(include_model));
    let name2 = format!("{}{}", raw2, c2.label_suffix(include_model));
    let (aln1, aln_mid, aln2) = if need_aln_strings {
        format_chain_alignment(c1, c2, &res.m1, &res.m2, &res.dpair, res.l_ali, d_cut)
    } else {
        (String::new(), String::new(), String::new())
    };
    PairReport {
        name1,
        name2,
        len1: c1.n,
        len2: c2.n,
        res,
        aln1,
        aln_mid,
        aln2,
        is_cp,
        d_cut_display: d_cut,
        raw_name1: raw1.to_string(),
        raw_name2: raw2.to_string(),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn make_monomer_report(
    raw1: &str,
    raw2: &str,
    c1: &Chain,
    c2: &Chain,
    res: AlignResult,
    include_model: bool,
    d_cut: f32,
    is_cp: Option<bool>,
) -> PairReport {
    make_monomer_report_fmt(raw1, raw2, c1, c2, res, include_model, d_cut, is_cp, true)
}

/// Align two oligomeric/multimeric complexes (`-mm 1`).
pub fn align_multimer(
    ws: &mut Workspace,
    raw1: &str,
    st1: &Structure,
    raw2: &str,
    st2: &Structure,
    opts: &UsaOpts,
    d_cut: f32,
) -> PairReport {
    let k1 = st1.chains.len();
    let k2 = st2.chains.len();
    if k1 == 1 && k2 == 1 {
        let mut o = *opts;
        o.is_rna = if st1.chains[0].is_rna && st2.chains[0].is_rna { 1 } else { 0 };
        let res = ws.align_monomer(&st1.chains[0], &st2.chains[0], &o, None);
        return make_monomer_report(raw1, raw2, &st1.chains[0], &st2.chains[0], res, true, d_cut, None);
    }

    let l1_tot: usize = st1.total_len();
    let l2_tot: usize = st2.total_len();
    let lmin_tot = l1_tot.min(l2_tot).max(1);
    let any_prot = st1.chains.iter().any(|c| !c.is_rna) || st2.chains.iter().any(|c| !c.is_rna);
    let complex_is_rna = !any_prot;
    let d0_complex = d0_formula(lmin_tot as f32, complex_is_rna);
    let d0_search = d0_complex.clamp(if complex_is_rna { 2.5 } else { 4.5 }, 8.0);
    let rc_complex = 1.0f32 / (d0_complex * d0_complex);

    // Step 1: Pairwise chain-to-chain alignments
    let mut pair_res: Vec<Vec<Option<AlignResult>>> = vec![vec![None; k2]; k1];
    let mut pair_score: Vec<Vec<f64>> = vec![vec![0.0; k2]; k1];
    let mut seeds: Vec<(f64, [[f64; 3]; 3], [f64; 3])> = Vec::new();

    for a in 0..k1 {
        for b in 0..k2 {
            let ca = &st1.chains[a];
            let cb = &st2.chains[b];
            if ca.is_rna != cb.is_rna {
                continue;
            }
            let mut o = *opts;
            o.is_rna = if ca.is_rna { 1 } else { 0 };
            let r = ws.align_monomer(ca, cb, &o, None);
            // Weight by matched TM contribution (length-scaled, like MM-align / US-align)
            let w_sc = (r.tm2 as f64) * (cb.n as f64);
            pair_score[a][b] = w_sc;
            seeds.push((w_sc, r.u, r.t));
            pair_res[a][b] = Some(r);
        }
    }

    // Step 2: Initial Hungarian chain assignment from pairwise chain scores
    let init_map = hungarian_max(&pair_score);
    let mut candidate_rots: Vec<([[f64; 3]; 3], [f64; 3])> = Vec::new();

    // Joint Kabsch superposition from initial Hungarian mapping
    if !init_map.is_empty() {
        let mut x1 = Vec::new();
        let mut x2 = Vec::new();
        for &(a, b) in &init_map {
            if let Some(ref r) = pair_res[a][b] {
                let ca = &st1.chains[a];
                let cb = &st2.chains[b];
                for q in 1..=r.l_ali {
                    let i = r.m1[q] as usize;
                    let j = r.m2[q] as usize;
                    x1.push(ca.x[i] as f64);
                    x1.push(ca.y[i] as f64);
                    x1.push(ca.z[i] as f64);
                    x2.push(cb.x[j] as f64);
                    x2.push(cb.y[j] as f64);
                    x2.push(cb.z[j] as f64);
                }
            }
        }
        let np = x1.len() / 3;
        if np >= 3 {
            let (_, u0, t0) = kabsch_u3b(&x1, &x2, np, 1);
            candidate_rots.push((u0, t0));
        }
    }

    // Also add top pairwise chain rotations as seeds (crucial for symmetric oligomers!)
    seeds.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let max_seeds = if opts.fast != 0 { 4 } else { 12 };
    for &(_, u, t) in seeds.iter().take(max_seeds) {
        let dup = candidate_rots.iter().any(|(eu, et)| {
            let mut diff = 0.0;
            for r in 0..3 {
                diff += (et[r] - t[r]).abs() * 0.05;
                for c in 0..3 {
                    diff += (eu[r][c] - u[r][c]).abs();
                }
            }
            diff < 0.05
        });
        if !dup {
            candidate_rots.push((u, t));
        }
    }

    // Step 3: Iterative complex-level refinement per candidate rotation
    let max_iter = if opts.fast != 0 { 3 } else { 10 };
    let mut best_complex_tm = -1.0f64;
    let mut best_mapping: Vec<(usize, usize)> = init_map.clone();
    let mut best_invmaps: Vec<Vec<i32>> = Vec::new();
    let mut best_u = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut best_t = [0.0; 3];

    // Pre-allocate scratch invmap table
    let mut invmaps_grid: Vec<Vec<Vec<i32>>> = (0..k1)
        .map(|_| (0..k2).map(|b| vec![-1i32; st2.chains[b].n + 1]).collect())
        .collect();

    for (u_seed, t_seed) in candidate_rots {
        let mut u = u_seed;
        let mut t = t_seed;
        let mut prev_map: Vec<(usize, usize)> = Vec::new();

        for _it in 0..max_iter {
            let mut s_mat = vec![vec![0.0f64; k2]; k1];
            for a in 0..k1 {
                for b in 0..k2 {
                    if st1.chains[a].is_rna != st2.chains[b].is_rna {
                        continue;
                    }
                    let sc = ws.dp_under_rot(
                        &st1.chains[a],
                        &st2.chains[b],
                        &u,
                        &t,
                        d0_search,
                        -0.6,
                        &mut invmaps_grid[a][b],
                    );
                    s_mat[a][b] = sc as f64;
                }
            }
            let cur_map = hungarian_max(&s_mat);
            if cur_map.is_empty() {
                break;
            }

            // Evaluate complex TM under current (u, t) and collect coordinates for joint Kabsch
            let mut x1 = Vec::new();
            let mut x2 = Vec::new();
            let mut tm_sum = 0.0f64;
            let d_cut_ref = (d0_complex + 1.0).max(4.5);
            let d_cut2 = d_cut_ref * d_cut_ref;
            let mut x1_close = Vec::new();
            let mut x2_close = Vec::new();

            for &(a, b) in &cur_map {
                let ca = &st1.chains[a];
                let cb = &st2.chains[b];
                let inv = &invmaps_grid[a][b];
                for (j, &i) in inv.iter().enumerate().take(cb.n + 1).skip(1) {
                    if i >= 1 && (i as usize) <= ca.n {
                        let iu = i as usize;
                        let px = ca.x[iu] as f64;
                        let py = ca.y[iu] as f64;
                        let pz = ca.z[iu] as f64;
                        let rx = (u[0][0] * px + u[0][1] * py + t[0] + u[0][2] * pz) as f32;
                        let ry = (u[1][0] * px + u[1][1] * py + t[1] + u[1][2] * pz) as f32;
                        let rz = (u[2][0] * px + u[2][1] * py + t[2] + u[2][2] * pz) as f32;
                        let dx = rx - cb.x[j];
                        let dy = ry - cb.y[j];
                        let dz = rz - cb.z[j];
                        let d2 = (dx * dx + dy * dy) + dz * dz;
                        tm_sum += (1.0f32 / (d2 * rc_complex + 1.0f32)) as f64;
                        x1.push(px); x1.push(py); x1.push(pz);
                        x2.push(cb.x[j] as f64); x2.push(cb.y[j] as f64); x2.push(cb.z[j] as f64);
                        if d2 < d_cut2 {
                            x1_close.push(px); x1_close.push(py); x1_close.push(pz);
                            x2_close.push(cb.x[j] as f64); x2_close.push(cb.y[j] as f64); x2_close.push(cb.z[j] as f64);
                        }
                    }
                }
            }

            let complex_tm = tm_sum / (lmin_tot as f64);
            if complex_tm > best_complex_tm {
                best_complex_tm = complex_tm;
                best_mapping = cur_map.clone();
                best_invmaps = cur_map.iter().map(|&(a, b)| invmaps_grid[a][b].clone()).collect();
                best_u = u;
                best_t = t;
            }

            let use_close = x1_close.len() / 3 >= 4;
            let (rx1, rx2) = if use_close { (&x1_close, &x2_close) } else { (&x1, &x2) };
            let np = rx1.len() / 3;
            if np < 3 {
                break;
            }
            let (_, u_new, t_new) = kabsch_u3b(rx1, rx2, np, 1);
            let mut delta = 0.0;
            for r in 0..3 {
                delta += (t_new[r] - t[r]).abs() * 0.05;
                for c in 0..3 {
                    delta += (u_new[r][c] - u[r][c]).abs();
                }
            }
            u = u_new;
            t = t_new;
            if cur_map == prev_map && delta < 1e-4 {
                break;
            }
            prev_map = cur_map;
        }
    }

    // Fallback if somehow no invmaps were populated
    if best_invmaps.is_empty() && !best_mapping.is_empty() {
        for &(a, b) in &best_mapping {
            let mut inv = vec![-1i32; st2.chains[b].n + 1];
            if let Some(ref r) = pair_res[a][b] {
                for q in 1..=r.l_ali {
                    inv[r.m2[q] as usize] = r.m1[q];
                }
            }
            best_invmaps.push(inv);
        }
    }

    // Step 4: Concatenate chains in mapped order (plus unmapped chains at tail) for exact final TM-score
    let mut used1 = vec![false; k1];
    let mut used2 = vec![false; k2];
    let mut order1 = Vec::with_capacity(k1);
    let mut order2 = Vec::with_capacity(k2);
    for &(a, b) in &best_mapping {
        used1[a] = true;
        used2[b] = true;
        order1.push(a);
        order2.push(b);
    }
    for (a, &u) in used1.iter().enumerate().take(k1) {
        if !u { order1.push(a); }
    }
    for (b, &u) in used2.iter().enumerate().take(k2) {
        if !u { order2.push(b); }
    }

    let mut cat1 = Chain::new(String::new(), 1, complex_is_rna);
    let mut off1 = vec![0usize; k1];
    for &a in &order1 {
        off1[a] = cat1.n;
        let ca = &st1.chains[a];
        for i in 1..=ca.n {
            cat1.push(ca.x[i], ca.y[i], ca.z[i], ca.resi[i], ca.ins[i], ca.resn[i], ca.seq[i]);
        }
    }
    let mut cat2 = Chain::new(String::new(), 1, complex_is_rna);
    let mut off2 = vec![0usize; k2];
    for &b in &order2 {
        off2[b] = cat2.n;
        let cb = &st2.chains[b];
        for j in 1..=cb.n {
            cat2.push(cb.x[j], cb.y[j], cb.z[j], cb.resi[j], cb.ins[j], cb.resn[j], cb.seq[j]);
        }
    }

    // Filter aligned residue pairs within d8 under best_u, best_t
    let d8 = 1.5f32 * (lmin_tot as f32).powf(0.3f32) + 3.5f32;
    let d82 = d8 * d8;
    let mut m1_cat = vec![0i32];
    let mut m2_cat = vec![0i32];
    let mut per_pair_ranges: Vec<(usize, usize, usize, usize)> = Vec::new(); // (a, b, start_k, end_k)

    for (idx, &(a, b)) in best_mapping.iter().enumerate() {
        let ca = &st1.chains[a];
        let cb = &st2.chains[b];
        let inv = &best_invmaps[idx];
        let start_k = m1_cat.len();
        for (j, &i) in inv.iter().enumerate().take(cb.n + 1).skip(1) {
            if i >= 1 && (i as usize) <= ca.n {
                let iu = i as usize;
                let rx = (best_u[0][0] * ca.x[iu] as f64 + best_u[0][1] * ca.y[iu] as f64 + best_t[0] + best_u[0][2] * ca.z[iu] as f64) as f32;
                let ry = (best_u[1][0] * ca.x[iu] as f64 + best_u[1][1] * ca.y[iu] as f64 + best_t[1] + best_u[1][2] * ca.z[iu] as f64) as f32;
                let rz = (best_u[2][0] * ca.x[iu] as f64 + best_u[2][1] * ca.y[iu] as f64 + best_t[2] + best_u[2][2] * ca.z[iu] as f64) as f32;
                let dx = rx - cb.x[j];
                let dy = ry - cb.y[j];
                let dz = rz - cb.z[j];
                let d2 = (dx * dx + dy * dy) + dz * dz;
                if d2 <= d82 {
                    m1_cat.push((off1[a] + iu) as i32);
                    m2_cat.push((off2[b] + j) as i32);
                }
            }
        }
        let end_k = m1_cat.len();
        per_pair_ranges.push((a, b, start_k, end_k));
    }

    let n_pairs = m1_cat.len() - 1;
    let mut fo = *opts;
    fo.is_rna = if complex_is_rna { 1 } else { 0 };
    let res = ws.score_fixed(&cat1, &cat2, &fo, &m1_cat, &m2_cat, n_pairs);

    // Format *-delimited multimer alignment and chain-list names
    let mut name1 = raw1.to_string();
    let mut name2 = raw2.to_string();
    for &a in &order1 {
        name1.push_str(&st1.chains[a].label_suffix(true));
    }
    for &b in &order2 {
        name2.push_str(&st2.chains[b].label_suffix(true));
    }

    let mut aln1 = String::new();
    let mut aln_mid = String::new();
    let mut aln2 = String::new();
    for (a, b, sk, ek) in per_pair_ranges {
        let ca = &st1.chains[a];
        let cb = &st2.chains[b];
        let mut lm1 = vec![0i32];
        let mut lm2 = vec![0i32];
        let mut ldp = vec![0.0f32];
        for k in sk..ek {
            lm1.push(res.m1[k] - off1[a] as i32);
            lm2.push(res.m2[k] - off2[b] as i32);
            ldp.push(res.dpair[k]);
        }
        let (s1, sm, s2) = format_chain_alignment(ca, cb, &lm1, &lm2, &ldp, ek - sk, d_cut);
        aln1.push_str(&s1); aln1.push('*');
        aln_mid.push_str(&sm); aln_mid.push('*');
        aln2.push_str(&s2); aln2.push('*');
    }
    // Append unmapped chains with gaps + '*'
    for &a in &order1[best_mapping.len()..] {
        let ca = &st1.chains[a];
        for i in 1..=ca.n {
            aln1.push(ca.seq[i] as char);
            aln_mid.push(' ');
            aln2.push('-');
        }
        aln1.push('*'); aln_mid.push('*'); aln2.push('*');
    }
    for &b in &order2[best_mapping.len()..] {
        let cb = &st2.chains[b];
        for j in 1..=cb.n {
            aln1.push('-');
            aln_mid.push(' ');
            aln2.push(cb.seq[j] as char);
        }
        aln1.push('*'); aln_mid.push('*'); aln2.push('*');
    }

    PairReport {
        name1,
        name2,
        len1: l1_tot,
        len2: l2_tot,
        res,
        aln1,
        aln_mid,
        aln2,
        is_cp: None,
        d_cut_display: d_cut,
        raw_name1: raw1.to_string(),
        raw_name2: raw2.to_string(),
    }
}

/// Circular permutation alignment (`-mm 3` / `-cp`): duplicates Chain 1 (A+A) and checks
/// whether a circularly permuted alignment improves TM-score over sequential alignment.
pub fn align_cp(
    ws: &mut Workspace,
    raw1: &str,
    c1: &Chain,
    raw2: &str,
    c2: &Chain,
    opts: &UsaOpts,
    d_cut: f32,
) -> PairReport {
    let base = ws.align_monomer(c1, c2, opts, None);
    let mut dbl = Chain::new(c1.chain_id.clone(), c1.model_num, c1.is_rna);
    for _ in 0..2 {
        for i in 1..=c1.n {
            dbl.push(c1.x[i], c1.y[i], c1.z[i], c1.resi[i], c1.ins[i], c1.resn[i], c1.seq[i]);
        }
    }
    let cp_raw = ws.align_monomer(&dbl, c2, opts, None);

    // Pick best window of aligned pairs covering unique original indices in 1..=c1.n
    let mut best_m1 = Vec::new();
    let mut best_m2 = Vec::new();
    let mut seen = vec![false; c1.n + 1];
    let mut wrapped = false;
    for k in 1..=cp_raw.l_ali {
        let orig = ((cp_raw.m1[k] as usize - 1) % c1.n) + 1;
        if cp_raw.m1[k] as usize > c1.n {
            wrapped = true;
        }
        if !seen[orig] {
            seen[orig] = true;
            best_m1.push(orig as i32);
            best_m2.push(cp_raw.m2[k]);
        }
    }

    if wrapped && best_m1.len() >= 3 {
        let mut m1_1b = vec![0i32];
        let mut m2_1b = vec![0i32];
        m1_1b.extend_from_slice(&best_m1);
        m2_1b.extend_from_slice(&best_m2);
        let cp_res = ws.score_fixed(c1, c2, opts, &m1_1b, &m2_1b, best_m1.len());
        if cp_res.tm2 > base.tm2 + 0.01 {
            // Check if index order actually wraps (non-monotonic in c1)
            let is_nonmono = (2..=cp_res.l_ali).any(|k| cp_res.m1[k] < cp_res.m1[k - 1]);
            if is_nonmono {
                let mut s1 = String::new();
                let mut sm = String::new();
                let mut s2 = String::new();
                for k in 1..=cp_res.l_ali {
                    let a = cp_res.m1[k] as usize;
                    let b = cp_res.m2[k] as usize;
                    s1.push(c1.seq[a] as char);
                    sm.push(if cp_res.dpair[k] < d_cut { ':' } else { '.' });
                    s2.push(c2.seq[b] as char);
                }
                return PairReport {
                    name1: format!("{}{}", raw1, c1.label_suffix(false)),
                    name2: format!("{}{}", raw2, c2.label_suffix(false)),
                    len1: c1.n,
                    len2: c2.n,
                    res: cp_res,
                    aln1: s1,
                    aln_mid: sm,
                    aln2: s2,
                    is_cp: Some(true),
                    d_cut_display: d_cut,
                    raw_name1: raw1.to_string(),
                    raw_name2: raw2.to_string(),
                };
            }
        }
    }

    make_monomer_report(raw1, raw2, c1, c2, base, false, d_cut, Some(false))
}

/// `-byresi` / `-TMscore` modes (1 = same residue number, 2 = same chain + residue number, 5 = sequence NW).
#[allow(clippy::too_many_arguments)]
pub fn align_byresi(
    ws: &mut Workspace,
    raw1: &str,
    c1: &Chain,
    raw2: &str,
    c2: &Chain,
    mode: i32,
    opts: &UsaOpts,
    d_cut: f32,
) -> PairReport {
    let mut m1 = vec![0i32];
    let mut m2 = vec![0i32];

    if mode == 1 || mode == 2 {
        let same_chain = mode == 1 || c1.chain_id == c2.chain_id;
        if same_chain {
            let mut j_start = 1usize;
            for i in 1..=c1.n {
                for j in j_start..=c2.n {
                    if c1.resi[i] == c2.resi[j] && c1.ins[i] == c2.ins[j] {
                        m1.push(i as i32);
                        m2.push(j as i32);
                        j_start = j + 1;
                        break;
                    }
                }
            }
        }
    } else if mode == 5 {
        // Global sequence NW alignment
        let n1 = c1.n;
        let n2 = c2.n;
        let w = n2 + 1;
        let mut dp = vec![0i32; (n1 + 1) * w];
        let mut bt = vec![0u8; (n1 + 1) * w]; // 1=diag, 2=up, 3=left
        let gap = -2i32;
        for i in 1..=n1 {
            dp[i * w] = (i as i32) * gap;
            bt[i * w] = 2;
        }
        for j in 1..=n2 {
            dp[j] = (j as i32) * gap;
            bt[j] = 3;
        }
        for i in 1..=n1 {
            for j in 1..=n2 {
                let sub = if c1.seq[i] == c2.seq[j] { 2 } else { -1 };
                let d = dp[(i - 1) * w + (j - 1)] + sub;
                let u = dp[(i - 1) * w + j] + gap;
                let l = dp[i * w + (j - 1)] + gap;
                if d >= u && d >= l {
                    dp[i * w + j] = d;
                    bt[i * w + j] = 1;
                } else if u >= l {
                    dp[i * w + j] = u;
                    bt[i * w + j] = 2;
                } else {
                    dp[i * w + j] = l;
                    bt[i * w + j] = 3;
                }
            }
        }
        let mut pairs = Vec::new();
        let (mut i, mut j) = (n1, n2);
        while i > 0 || j > 0 {
            match bt[i * w + j] {
                1 => { pairs.push((i as i32, j as i32)); i -= 1; j -= 1; }
                2 => { i -= 1; }
                _ => { j -= 1; }
            }
        }
        pairs.reverse();
        for (a, b) in pairs {
            m1.push(a);
            m2.push(b);
        }
    }

    let n_pairs = m1.len() - 1;
    let res = ws.score_fixed(c1, c2, opts, &m1, &m2, n_pairs);
    make_monomer_report(raw1, raw2, c1, c2, res, false, d_cut, None)
}
