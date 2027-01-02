#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::write_with_newline,
    clippy::collapsible_if,
    clippy::manual_swap,
    clippy::manual_range_contains,
    clippy::manual_slice_fill,
    clippy::manual_clamp
)]

use std::collections::HashMap;
use std::fmt::Write as FmtWrite;
use std::fs;

use crate::dist_matrix::SymMatrix;
use crate::io::AlignmentData;
use crate::matrices::DAYHOFF_PAMS;
use crate::params::{
    aa_code, get_path_prefix, BootstrapLabels, UserParams, GAP_POS1, GAP_POS2, INT_SCALE_FACTOR,
    MAXNAMES, MAX_AA,
};
use crate::simd::nj_scan_block_f64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NjChild {
    Leaf(usize),     // 1..=n
    Internal(usize), // 1..=(n - 3)
}

#[derive(Clone, Debug)]
pub struct PhyloTree {
    pub n: usize,
    pub left_child: Vec<NjChild>,  // 1..=(n - 3)
    pub right_child: Vec<NjChild>, // 1..=(n - 3)
    pub root_children: [NjChild; 3],
    pub left_branch: Vec<f64>,
    pub right_branch: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepChild {
    Empty,
    Leaf(usize),  // 1-indexed sequence ID
    Node(usize),  // 0-indexed earlier TreeStep index
    Multi(usize), // index into AlignmentSteps::multi_leaves
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeStep {
    pub left: StepChild,
    pub right: StepChild,
}

#[derive(Clone, Debug)]
pub struct AlignmentSteps {
    pub steps: Vec<TreeStep>,
    pub multi_leaves: Vec<Vec<usize>>,
}

const NJ_BLK: usize = 64;

#[inline]
fn nj_row_off(a: usize) -> usize {
    (a * (a + 1)) >> 1
}

#[inline]
fn nj_rescan_block(
    elems: &[f64],
    alive: &[bool],
    jj: usize,
    b: usize,
    blk_row_off: &[usize],
    block_min_d: &mut [f64],
) {
    let roff = nj_row_off(jj);
    let b_start = b << 6;
    let b_end = (b_start + NJ_BLK).min(jj);
    let mut mn = f64::INFINITY;
    for ii in b_start..b_end {
        if alive[ii] {
            let v = elems[roff + ii];
            if v < mn {
                mn = v;
            }
        }
    }
    block_min_d[blk_row_off[jj] + b] = mn;
}

#[inline]
fn nj_recompute_row_min(
    elems: &[f64],
    alive: &[bool],
    jj: usize,
    blk_row_off: &[usize],
    block_min_d: &[f64],
    row_min_d: &mut [f64],
    row_argmin: &mut [u32],
) {
    let base = blk_row_off[jj];
    let n_b = blk_row_off[jj + 1] - base;
    let mut best_b_min = f64::INFINITY;
    for b in 0..n_b {
        let v = block_min_d[base + b];
        if v < best_b_min {
            best_b_min = v;
        }
    }
    if best_b_min.is_infinite() {
        row_min_d[jj] = f64::INFINITY;
        row_argmin[jj] = u32::MAX;
        return;
    }
    let roff = nj_row_off(jj);
    for b in 0..n_b {
        if block_min_d[base + b] == best_b_min {
            let b_start = b << 6;
            let b_end = (b_start + NJ_BLK).min(jj);
            for ii in b_start..b_end {
                if alive[ii] && elems[roff + ii] == best_b_min {
                    row_min_d[jj] = best_b_min;
                    row_argmin[jj] = ii as u32;
                    return;
                }
            }
        }
    }
}

fn nj_rebuild_blocks(
    elems: &[f64],
    alive: &[bool],
    cap: usize,
    blk_row_off: &mut Vec<usize>,
    block_min_d: &mut Vec<f64>,
    row_min_d: &mut [f64],
    row_argmin: &mut [u32],
) {
    blk_row_off.clear();
    blk_row_off.reserve(cap + 1);
    let mut off = 0usize;
    blk_row_off.push(0);
    for jj in 0..cap {
        off += jj.div_ceil(NJ_BLK);
        blk_row_off.push(off);
    }
    block_min_d.resize(off, f64::INFINITY);
    for jj in 0..cap {
        if !alive[jj] || jj == 0 {
            row_min_d[jj] = f64::INFINITY;
            row_argmin[jj] = u32::MAX;
            continue;
        }
        let roff = nj_row_off(jj);
        let base = blk_row_off[jj];
        let n_b = blk_row_off[jj + 1] - base;
        let mut rmin = f64::INFINITY;
        let mut rarg = u32::MAX;
        for b in 0..n_b {
            let b_start = b << 6;
            let b_end = (b_start + NJ_BLK).min(jj);
            let mut bmin = f64::INFINITY;
            let mut barg = u32::MAX;
            for ii in b_start..b_end {
                if alive[ii] {
                    let v = elems[roff + ii];
                    if v < bmin {
                        bmin = v;
                        barg = ii as u32;
                    }
                }
            }
            block_min_d[base + b] = bmin;
            if bmin < rmin {
                rmin = bmin;
                rarg = barg;
            }
        }
        row_min_d[jj] = rmin;
        row_argmin[jj] = rarg;
    }
}

/// Exact ClustalW 2.1 Neighbor-Joining (NJTree::generateTree).
/// Uses IEEE-754 exact Block-64 Branch-and-Bound, periodic in-place compaction,
/// and contiguous non-FMA AVX2/AVX-512 row-block scans.
/// Note: mutates `dist_mat` in-place identically to upstream NJTree (untouched for `n <= 2`).
pub fn generate_nj_tree(dist_mat: &mut SymMatrix, first_seq: usize, last_seq: usize) -> PhyloTree {
    let n = last_seq - first_seq + 1;
    let mut tree = PhyloTree {
        n,
        left_child: vec![NjChild::Leaf(0); n.saturating_sub(2)],
        right_child: vec![NjChild::Leaf(0); n.saturating_sub(2)],
        root_children: [NjChild::Leaf(0); 3],
        left_branch: vec![0.0; n + 2],
        right_branch: vec![0.0; n + 2],
    };

    if n <= 2 {
        return tree;
    }

    let mut av = vec![0.0f64; n + 1];
    let mut last_node = vec![0usize; n + 1];

    let mut cap = n;
    let mut live_cnt = n;
    let mut alive = vec![true; cap];
    let mut orig_id: Vec<usize> = (1..=n).collect();
    let mut sum_cols = vec![0.0f64; cap];
    let mut sum_rows = vec![0.0f64; cap];
    let mut r_sum = vec![0.0f64; cap];
    let mut join = vec![0.0f64; cap];

    let elems = &mut dist_mat.elements;
    let mut all_finite = true;

    // Zero diagonal and compute initial row/col sums in exact ascending ID order.
    for j in 0..cap {
        let roff = nj_row_off(j);
        elems[roff + j] = 0.0;
        let mut tmp = 0.0;
        for i in 0..j {
            let d = elems[roff + i];
            all_finite &= d.is_finite();
            tmp += d;
        }
        sum_rows[j] = tmp;

        let mut tmp_c = 0.0;
        for i in (j + 1)..cap {
            tmp_c += elems[nj_row_off(i) + j];
        }
        sum_cols[j] = tmp_c;
        r_sum[j] = tmp_c + tmp;
    }

    let mut blk_row_off: Vec<usize> = Vec::with_capacity(cap + 1);
    let mut block_min_d: Vec<f64> = Vec::new();
    let mut row_min_d = vec![f64::INFINITY; cap];
    let mut row_argmin = vec![u32::MAX; cap];
    let mut block_max_r = vec![f64::NEG_INFINITY; cap.div_ceil(NJ_BLK)];
    let mut prefix_max_r = vec![f64::NEG_INFINITY; cap];
    let mut alive_pos = Vec::with_capacity(cap);

    if all_finite {
        nj_rebuild_blocks(
            elems,
            &alive,
            cap,
            &mut blk_row_off,
            &mut block_min_d,
            &mut row_min_d,
            &mut row_argmin,
        );
    }

    let mut fnseqs = n as f64;

    for nc in 1..=(n - 3) {
        // Periodic in-place compaction preserves strictly ascending original ID order
        // while keeping contiguous lower-triangle rows dense and L2/L3-hot.
        if cap >= 128 && live_cnt * 4 <= cap * 3 {
            alive_pos.clear();
            for p in 0..cap {
                if alive[p] {
                    alive_pos.push(p);
                }
            }
            debug_assert_eq!(alive_pos.len(), live_cnt);
            for new_j in 0..live_cnt {
                let old_j = alive_pos[new_j];
                let dst_off = nj_row_off(new_j);
                let src_off = nj_row_off(old_j);
                for new_i in 0..new_j {
                    let old_i = alive_pos[new_i];
                    elems[dst_off + new_i] = elems[src_off + old_i];
                }
                elems[dst_off + new_j] = 0.0;
                orig_id[new_j] = orig_id[old_j];
                sum_cols[new_j] = sum_cols[old_j];
                sum_rows[new_j] = sum_rows[old_j];
                r_sum[new_j] = r_sum[old_j];
            }
            cap = live_cnt;
            alive.truncate(cap);
            alive.fill(true);
            orig_id.truncate(cap);
            sum_cols.truncate(cap);
            sum_rows.truncate(cap);
            r_sum.truncate(cap);
            join.truncate(cap);
            row_min_d.truncate(cap);
            row_argmin.truncate(cap);
            prefix_max_r.truncate(cap);
            block_max_r.truncate(cap.div_ceil(NJ_BLK));
            if all_finite {
                nj_rebuild_blocks(
                    elems,
                    &alive,
                    cap,
                    &mut blk_row_off,
                    &mut block_min_d,
                    &mut row_min_d,
                    &mut row_argmin,
                );
            }
        }

        let mut sumd = 0.0;
        for p in 0..cap {
            if alive[p] {
                sumd += sum_cols[p];
            }
        }

        let fnseqs2 = fnseqs - 2.0;
        let two_sumd = 2.0 * sumd;
        let tmin_init = 99999.0 * 2.0 * fnseqs2;
        let mut mini = 0usize;
        let mut minj = 0usize;

        if all_finite && two_sumd.is_finite() {
            // Compute block_max_r and prefix_max_r in O(cap).
            let n_total_blks = cap.div_ceil(NJ_BLK);
            for b in 0..n_total_blks {
                let b_start = b << 6;
                let b_end = (b_start + NJ_BLK).min(cap);
                let mut mx = f64::NEG_INFINITY;
                for ii in b_start..b_end {
                    let r = r_sum[ii];
                    if r > mx {
                        mx = r;
                    }
                }
                block_max_r[b] = mx;
            }
            let mut pref_mx = f64::NEG_INFINITY;
            for jj in 0..cap {
                prefix_max_r[jj] = pref_mx;
                let r = r_sum[jj];
                if r > pref_mx {
                    pref_mx = r;
                }
            }

            // O(cap) warm-start from per-row minimum distance argmins.
            let mut best_val = tmin_init;
            let mut best_j = usize::MAX;
            let mut best_i = usize::MAX;
            for jj in 1..cap {
                if !alive[jj] {
                    continue;
                }
                let ii = row_argmin[jj] as usize;
                if ii >= jj {
                    continue;
                }
                let val = ((fnseqs2 * row_min_d[jj]) + two_sumd) - r_sum[ii] - r_sum[jj];
                if val < best_val {
                    best_val = val;
                    best_j = jj;
                    best_i = ii;
                }
            }

            // Exact IEEE-754 monotone Block-64 B&B + contiguous non-FMA SIMD scan.
            for jj in 1..cap {
                if !alive[jj] || row_argmin[jj] == u32::MAX {
                    continue;
                }
                let djq = r_sum[jj];
                let row_lb = ((fnseqs2 * row_min_d[jj]) + two_sumd) - prefix_max_r[jj] - djq;
                if best_j == usize::MAX || jj > best_j {
                    if row_lb >= best_val {
                        continue;
                    }
                } else if row_lb > best_val {
                    continue;
                }

                let roff = nj_row_off(jj);
                let base = blk_row_off[jj];
                let n_b = blk_row_off[jj + 1] - base;
                for b in 0..n_b {
                    let b_min = block_min_d[base + b];
                    if b_min.is_infinite() {
                        continue;
                    }
                    let b_start = b << 6;
                    let blk_lb = ((fnseqs2 * b_min) + two_sumd) - block_max_r[b] - djq;
                    if best_j == usize::MAX || jj > best_j {
                        if blk_lb >= best_val {
                            continue;
                        }
                    } else if jj < best_j {
                        if blk_lb > best_val {
                            continue;
                        }
                    } else if blk_lb > best_val || (blk_lb == best_val && b_start > best_i) {
                        continue;
                    }

                    let b_end = (b_start + NJ_BLK).min(jj);
                    let (b_val, b_off) = nj_scan_block_f64(
                        &elems[roff + b_start..roff + b_end],
                        &r_sum[b_start..b_end],
                        fnseqs2,
                        two_sumd,
                        djq,
                    );
                    if b_off >= 0 && b_val < tmin_init {
                        let ii = b_start + (b_off as usize);
                        if b_val < best_val
                            || (b_val == best_val
                                && (jj < best_j || (jj == best_j && ii < best_i)))
                        {
                            best_val = b_val;
                            best_j = jj;
                            best_i = ii;
                        }
                    }
                }
            }

            if best_j != usize::MAX {
                mini = best_i;
                minj = best_j;
            }
        } else {
            let mut tmin = tmin_init;
            for jj in 1..cap {
                if !alive[jj] {
                    continue;
                }
                let djq = r_sum[jj];
                let roff = nj_row_off(jj);
                for ii in 0..jj {
                    if !alive[ii] {
                        continue;
                    }
                    let total = ((fnseqs2 * elems[roff + ii]) + two_sumd) - r_sum[ii] - djq;
                    if total < tmin {
                        tmin = total;
                        mini = ii;
                        minj = jj;
                    }
                }
            }
        }

        let oid_i = orig_id[mini];
        let oid_j = orig_id[minj];
        let dio_sum = sum_cols[mini] + sum_rows[mini];
        let djo_sum = sum_cols[minj] + sum_rows[minj];
        let mut dmin = elems[nj_row_off(minj) + mini];
        let dio = (dio_sum - dmin) / fnseqs2;
        let djo = (djo_sum - dmin) / fnseqs2;
        let mut bi = (dmin + dio - djo) * 0.5;
        let mut bj = dmin - bi;
        bi -= av[oid_i];
        bj -= av[oid_j];

        if bi.abs() < 0.0001 {
            bi = 0.0;
        }
        if bj.abs() < 0.0001 {
            bj = 0.0;
        }

        tree.left_branch[nc] = bi;
        tree.right_branch[nc] = bj;

        tree.left_child[nc] = if last_node[oid_i] != 0 {
            NjChild::Internal(last_node[oid_i])
        } else {
            NjChild::Leaf(oid_i)
        };
        tree.right_child[nc] = if last_node[oid_j] != 0 {
            NjChild::Internal(last_node[oid_j])
        } else {
            NjChild::Leaf(oid_j)
        };
        last_node[oid_i] = nc;

        if dmin <= 0.0 {
            dmin = 0.000001;
        }
        av[oid_i] = dmin * 0.5;

        fnseqs -= 1.0;

        // Deactivate minj. Setting r_sum[minj] = -inf guarantees dead columns evaluate
        // to +inf inside branchless SIMD block scans without touching elements.
        alive[minj] = false;
        live_cnt -= 1;
        sum_cols[minj] = 0.0;
        sum_rows[minj] = 0.0;
        r_sum[minj] = f64::NEG_INFINITY;
        row_min_d[minj] = f64::INFINITY;
        row_argmin[minj] = u32::MAX;

        let b_mini = mini >> 6;
        let b_minj = minj >> 6;
        let roff_mini = nj_row_off(mini);
        let roff_minj = nj_row_off(minj);

        // Update sums, join distances, matrix entries, and block/row mins.
        for cur in 0..cap {
            if !alive[cur] || cur == mini {
                continue;
            }
            let tmp_dj = if cur < minj {
                let d = elems[roff_minj + cur];
                sum_cols[cur] -= d;
                d
            } else {
                let d = elems[nj_row_off(cur) + minj];
                sum_rows[cur] -= d;
                d
            };
            let tmp_di = if cur < mini {
                let d = elems[roff_mini + cur];
                sum_cols[cur] -= d;
                d
            } else {
                let d = elems[nj_row_off(cur) + mini];
                sum_rows[cur] -= d;
                d
            };
            let jval = (tmp_dj + tmp_di) * 0.5;
            join[cur] = jval;
            all_finite &= jval.is_finite();

            if cur < mini {
                elems[roff_mini + cur] = jval;
                sum_cols[cur] += jval;
            } else {
                let roff_cur = nj_row_off(cur);
                elems[roff_cur + mini] = jval;
                sum_rows[cur] += jval;

                if all_finite {
                    let base_cur = blk_row_off[cur];
                    let mut need_row_min = false;
                    // Column minj died in row cur (when cur > minj).
                    if cur > minj {
                        if tmp_dj <= block_min_d[base_cur + b_minj] {
                            nj_rescan_block(
                                elems,
                                &alive,
                                cur,
                                b_minj,
                                &blk_row_off,
                                &mut block_min_d,
                            );
                        }
                        if row_argmin[cur] == minj as u32 {
                            need_row_min = true;
                        }
                    }
                    // Column mini updated from tmp_di -> jval in row cur.
                    if jval < block_min_d[base_cur + b_mini] {
                        block_min_d[base_cur + b_mini] = jval;
                    } else if tmp_di <= block_min_d[base_cur + b_mini] && jval > tmp_di {
                        nj_rescan_block(
                            elems,
                            &alive,
                            cur,
                            b_mini,
                            &blk_row_off,
                            &mut block_min_d,
                        );
                    }
                    if !need_row_min {
                        if jval < row_min_d[cur]
                            || (jval == row_min_d[cur] && (mini as u32) < row_argmin[cur])
                        {
                            row_min_d[cur] = jval;
                            row_argmin[cur] = mini as u32;
                        } else if row_argmin[cur] == mini as u32 && jval > tmp_di {
                            need_row_min = true;
                        }
                    }
                    if need_row_min {
                        nj_recompute_row_min(
                            elems,
                            &alive,
                            cur,
                            &blk_row_off,
                            &block_min_d,
                            &mut row_min_d,
                            &mut row_argmin,
                        );
                    }
                }
            }
            r_sum[cur] = sum_cols[cur] + sum_rows[cur];
        }

        // Exact ascending sum_rows[mini] and sum_cols[mini].
        let mut da = 0.0;
        for cur in 0..mini {
            if alive[cur] {
                da += join[cur];
            }
        }
        sum_rows[mini] = da;
        let mut da_c = 0.0;
        for cur in (mini + 1)..cap {
            if alive[cur] {
                da_c += join[cur];
            }
        }
        sum_cols[mini] = da_c;
        r_sum[mini] = da_c + da;

        // Recompute block_min_d and row_min for updated row mini (O(mini)).
        if all_finite && mini > 0 {
            let base = blk_row_off[mini];
            let n_b = blk_row_off[mini + 1] - base;
            let mut rmin = f64::INFINITY;
            let mut rarg = u32::MAX;
            for b in 0..n_b {
                let b_start = b << 6;
                let b_end = (b_start + NJ_BLK).min(mini);
                let mut bmin = f64::INFINITY;
                let mut barg = u32::MAX;
                for ii in b_start..b_end {
                    if alive[ii] {
                        let v = elems[roff_mini + ii];
                        if v < bmin {
                            bmin = v;
                            barg = ii as u32;
                        }
                    }
                }
                block_min_d[base + b] = bmin;
                if bmin < rmin {
                    rmin = bmin;
                    rarg = barg;
                }
            }
            row_min_d[mini] = rmin;
            row_argmin[mini] = rarg;
        }
    }

    // Last cycle (3 sequences left, in strictly ascending original ID order).
    let mut l = [0usize; 3];
    let mut nude = 0usize;
    for p in 0..cap {
        if alive[p] {
            l[nude] = p;
            nude += 1;
        }
    }
    debug_assert_eq!(nude, 3);

    let d12 = elems[nj_row_off(l[1]) + l[0]];
    let d13 = elems[nj_row_off(l[2]) + l[0]];
    let d23 = elems[nj_row_off(l[2]) + l[1]];
    let b1 = (d12 + d13 - d23) * 0.5;
    let b2 = d12 - b1;
    let b3 = d13 - b1;

    let mut branch = [
        b1 - av[orig_id[l[0]]],
        b2 - av[orig_id[l[1]]],
        b3 - av[orig_id[l[2]]],
    ];
    for b in &mut branch {
        if b.abs() < 0.0001 {
            *b = 0.0;
        }
    }

    tree.left_branch[n - 2] = branch[0];
    tree.left_branch[n - 1] = branch[1];
    tree.left_branch[n] = branch[2];

    for i in 0..3 {
        let oid = orig_id[l[i]];
        tree.root_children[i] = if last_node[oid] != 0 {
            NjChild::Internal(last_node[oid])
        } else {
            NjChild::Leaf(oid)
        };
    }

    tree
}

fn fmt_cpp_default_precision5(v: f32) -> String {
    // Matches C++ `setprecision(5)` WITHOUT `fixed` (used only for nSeqs == 2 in UnRootedClusterTree)
    // Wait: format `%.5g`-like C++ defaultfloat
    let s = format!("{v:.5}");
    // Wait: C++ defaultfloat setprecision(5) gives 5 significant digits without trailing zeros
    let abs = v.abs();
    if abs == 0.0 {
        return "0".to_string();
    }
    let _ = s;
    let raw = format!("{:.5e}", v);
    let parts: Vec<&str> = raw.split('e').collect();
    let exp: i32 = parts[1].parse().unwrap_or(0);
    if exp < -4 || exp >= 5 {
        let mant = parts[0].trim_end_matches('0').trim_end_matches('.');
        if exp >= 0 {
            format!("{mant}e+{exp:02}")
        } else {
            format!("{mant}e-{:02}", -exp)
        }
    } else {
        let prec = (4 - exp).max(0) as usize;
        let f = format!("{:.*}", prec, v);
        if f.contains('.') {
            f.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            f
        }
    }
}

pub fn format_phylip_tree_nj(
    tree: &PhyloTree,
    aln: &AlignmentData,
    dist_mat: &SymMatrix,
    first_seq: usize,
    last_seq: usize,
    bootstrap_mode: Option<BootstrapLabels>,
    boot_totals: &[i32],
    is_guide_tree_2seq: bool,
) -> String {
    let n = last_seq - first_seq + 1;
    let mut out = String::new();
    if n == 2 {
        if is_guide_tree_2seq {
            let dist = (dist_mat.get(first_seq, first_seq + 1) / 2.0) as f32;
            let ds = fmt_cpp_default_precision5(dist);
            let _ = writeln!(
                out,
                "({}:{},{}:{});",
                aln.seqs[first_seq - 1].name,
                ds,
                aln.seqs[first_seq].name,
                ds
            );
        } else {
            let d = dist_mat.get(first_seq, first_seq + 1);
            let _ = write!(
                out,
                "({}:{:.5},{}:{:.5});",
                aln.seqs[first_seq - 1].name,
                d,
                aln.seqs[first_seq].name,
                d
            );
        }
        return out;
    }

    out.push_str("(\n");
    for b in 0..3 {
        let old_row = format_nj_child(
            tree,
            &mut out,
            tree.root_children[b],
            first_seq,
            aln,
            bootstrap_mode,
            boot_totals,
        );
        let _ = write!(out, ":{:.5}", tree.left_branch[n - 2 + b]);
        if bootstrap_mode == Some(BootstrapLabels::Branch)
            && old_row > 0
            && boot_totals.get(old_row).copied().unwrap_or(0) > 0
        {
            let _ = write!(out, "[{}]", boot_totals[old_row]);
        }
        if b < 2 {
            out.push_str(",\n");
        }
    }
    out.push(')');
    if bootstrap_mode == Some(BootstrapLabels::Node) {
        out.push_str("TRICHOTOMY");
    }
    out.push_str(";\n");
    out
}

fn format_nj_child(
    tree: &PhyloTree,
    out: &mut String,
    child: NjChild,
    first_seq: usize,
    aln: &AlignmentData,
    bootstrap_mode: Option<BootstrapLabels>,
    boot_totals: &[i32],
) -> usize {
    match child {
        NjChild::Leaf(col) => {
            out.push_str(&aln.seqs[col + first_seq - 2].name);
            0
        }
        NjChild::Internal(start_row) => {
            // Iterative DFS avoids call-stack overflow on skewed trees.
            let mut stack: Vec<(usize, u8)> = Vec::with_capacity(64);
            stack.push((start_row, 0));
            while let Some((row, state)) = stack.pop() {
                match state {
                    0 => {
                        out.push_str("(\n");
                        match tree.left_child[row] {
                            NjChild::Leaf(col) => {
                                out.push_str(&aln.seqs[col + first_seq - 2].name);
                                let _ = write!(out, ":{:.5},\n", tree.left_branch[row]);
                                stack.push((row, 2));
                            }
                            NjChild::Internal(child_row) => {
                                stack.push((row, 1));
                                stack.push((child_row, 0));
                            }
                        }
                    }
                    1 => {
                        let NjChild::Internal(old_row) = tree.left_child[row] else {
                            unreachable!()
                        };
                        let _ = write!(out, ":{:.5}", tree.left_branch[row]);
                        if bootstrap_mode == Some(BootstrapLabels::Branch)
                            && boot_totals.get(old_row).copied().unwrap_or(0) > 0
                        {
                            let _ = write!(out, "[{}]", boot_totals[old_row]);
                        }
                        out.push_str(",\n");
                        stack.push((row, 2));
                    }
                    2 => match tree.right_child[row] {
                        NjChild::Leaf(col) => {
                            out.push_str(&aln.seqs[col + first_seq - 2].name);
                            let _ = write!(out, ":{:.5})\n", tree.right_branch[row]);
                            if bootstrap_mode == Some(BootstrapLabels::Node)
                                && boot_totals.get(row).copied().unwrap_or(0) > 0
                            {
                                let _ = write!(out, "{}", boot_totals[row]);
                            }
                        }
                        NjChild::Internal(child_row) => {
                            stack.push((row, 3));
                            stack.push((child_row, 0));
                        }
                    },
                    _ => {
                        let NjChild::Internal(old_row) = tree.right_child[row] else {
                            unreachable!()
                        };
                        let _ = write!(out, ":{:.5}", tree.right_branch[row]);
                        if bootstrap_mode == Some(BootstrapLabels::Branch)
                            && boot_totals.get(old_row).copied().unwrap_or(0) > 0
                        {
                            let _ = write!(out, "[{}]", boot_totals[old_row]);
                        }
                        out.push_str(")\n");
                        if bootstrap_mode == Some(BootstrapLabels::Node)
                            && boot_totals.get(row).copied().unwrap_or(0) > 0
                        {
                            let _ = write!(out, "{}", boot_totals[row]);
                        }
                    }
                }
            }
            start_row
        }
    }
}

/// Compact canonical bipartition bitsets for `1..=(n - 3)`, used only by `run_bootstrap_tree`.
/// Each split is canonicalized so leaf 1 (bit 0) is always 0, making split/complement equality exact.
fn build_canonical_bipartitions(tree: &PhyloTree) -> Vec<Vec<u64>> {
    let n = tree.n;
    let m = n.saturating_sub(3);
    let words = n.div_ceil(64);
    let mut splits: Vec<Vec<u64>> = vec![vec![0u64; words]; m + 1];

    for nc in 1..=m {
        let mut bits = vec![0u64; words];
        match tree.left_child[nc] {
            NjChild::Leaf(col) => {
                let b = col - 1;
                bits[b / 64] |= 1u64 << (b % 64);
            }
            NjChild::Internal(c) => {
                for w in 0..words {
                    bits[w] |= splits[c][w];
                }
            }
        }
        match tree.right_child[nc] {
            NjChild::Leaf(col) => {
                let b = col - 1;
                bits[b / 64] |= 1u64 << (b % 64);
            }
            NjChild::Internal(c) => {
                for w in 0..words {
                    bits[w] |= splits[c][w];
                }
            }
        }
        splits[nc] = bits;
    }

    let rem = n % 64;
    let last_mask = if rem == 0 { u64::MAX } else { (1u64 << rem) - 1 };
    for nc in 1..=m {
        if (splits[nc][0] & 1) != 0 {
            for w in 0..words {
                splits[nc][w] = !splits[nc][w];
            }
            splits[nc][words - 1] &= last_mask;
        }
    }
    splits
}

// ---------------------------------------------------------------------------
// Guide Tree Parser, Rerooting, Weights, Similarities & AlignmentSteps (Tree.cpp)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct GuideNode {
    left: Option<usize>,
    right: Option<usize>,
    parent: Option<usize>,
    dist: f32,
    is_leaf: bool,
    order: i32,
    name: String,
}

pub struct GuideTree {
    nodes: Vec<GuideNode>,
    ptrs: Vec<usize>,
    lptr: Vec<usize>,
    olptr: Vec<usize>,
    root: usize,
    rooted_tree: bool,
    pub distance_tree: bool,
}

struct StrReader<'a> {
    bytes: &'a [u8],
    pos: usize,
    cur: Option<u8>,
}

impl<'a> StrReader<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
            cur: None,
        }
    }

    fn skip_space(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn get_char(&mut self) -> Option<u8> {
        if self.pos < self.bytes.len() {
            let c = self.bytes[self.pos];
            self.pos += 1;
            self.cur = Some(c);
            Some(c)
        } else {
            self.cur = None;
            None
        }
    }

    fn read_float(&mut self) -> f32 {
        self.skip_space();
        let start = self.pos;
        if self.pos < self.bytes.len()
            && (self.bytes[self.pos] == b'-' || self.bytes[self.pos] == b'+')
        {
            self.pos += 1;
        }
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_digit() || b == b'.' {
                self.pos += 1;
            } else if b == b'e' || b == b'E' {
                self.pos += 1;
                if self.pos < self.bytes.len()
                    && (self.bytes[self.pos] == b'-' || self.bytes[self.pos] == b'+')
                {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
        std::str::from_utf8(&self.bytes[start..self.pos])
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.0)
    }
}

impl GuideTree {
    fn alloc(&mut self) -> usize {
        let id = self.nodes.len();
        self.nodes.push(GuideNode {
            left: None,
            right: None,
            parent: None,
            dist: 0.0,
            is_leaf: false,
            order: 0,
            name: String::new(),
        });
        id
    }

    fn create_node(&mut self, pptr: usize, parent: Option<usize>) {
        self.nodes[pptr].parent = parent;
        let l = self.alloc();
        let r = self.alloc();
        self.nodes[pptr].left = Some(l);
        self.nodes[pptr].right = Some(r);
    }

    fn insert_node(&mut self, pptr: usize) -> usize {
        let newnode = self.alloc();
        let old_parent = self.nodes[pptr].parent;
        self.create_node(newnode, old_parent);
        self.nodes[newnode].left = Some(pptr);
        self.nodes[pptr].parent = Some(newnode);
        self.nodes[newnode].parent = Some(newnode); // matches Tree.cpp setInfo(newnode, pptr->parent, ...) wait!
        // Look at Tree.cpp lines 686-690:
        // newnode->left = pptr; pptr->parent = newnode; setInfo(newnode, pptr->parent, ...);
        // Wait: in Tree.cpp line 689 `pptr->parent` WAS ALREADY set to `newnode`? No, wait:
        // In Tree.cpp line 686: `createNode(newnode, pptr->parent)` sets `newnode->parent = old_parent`.
        // Then line 689 `pptr->parent = newnode`, then line 690 `setInfo(newnode, pptr->parent, ...)`!
        // WAIT! In C++ Tree.cpp line 646: `createTree` is called on root `seqTree` where `parent == NULL`,
        // then `ptree = insertNode(ptree)`, then line 673 `setInfo(ptree, parent, type, name, dist)` OVERWRITES
        // `ptree->parent = parent` (which is NULL for root)!
        // So `newnode->parent` is immediately overwritten to `parent` at line 673!
        self.nodes[newnode].parent = old_parent;
        self.nodes[newnode].is_leaf = false;
        self.nodes[newnode].dist = 0.0;
        self.nodes[newnode].order = 0;
        newnode
    }

    fn create_tree(&mut self, mut ptree: usize, parent: Option<usize>, r: &mut StrReader<'_>) {
        r.skip_space();
        let ch = r.get_char();
        let is_leaf: bool;
        let mut name = String::new();

        if ch == Some(b'(') {
            is_leaf = false;
            self.ptrs.push(ptree);
            self.create_node(ptree, parent);

            let left = self.nodes[ptree].left.unwrap();
            self.create_tree(left, Some(ptree), r);

            if r.cur == Some(b',') {
                let right = self.nodes[ptree].right.unwrap();
                self.create_tree(right, Some(ptree), r);
                if r.cur == Some(b',') {
                    ptree = self.insert_node(ptree);
                    self.ptrs.push(ptree);
                    let right2 = self.nodes[ptree].right.unwrap();
                    self.create_tree(right2, Some(ptree), r);
                    self.rooted_tree = false;
                }
            }
            r.skip_space();
            r.get_char();
        } else {
            is_leaf = true;
            self.ptrs.push(ptree);
            self.lptr.push(ptree);
            if let Some(c0) = ch {
                name.push(c0 as char);
            }
            let mut count = 1usize;
            while let Some(c) = r.get_char() {
                if c == b':' || c == b',' || c == b')' {
                    break;
                }
                if count < MAXNAMES {
                    name.push(c as char);
                    count += 1;
                }
            }
            if r.cur != Some(b':') {
                self.distance_tree = false;
            }
        }

        let mut dist = 0.0f32;
        if r.cur == Some(b':') {
            dist = r.read_float();
            r.skip_space();
            r.get_char();
        }

        let node = &mut self.nodes[ptree];
        node.parent = parent;
        node.is_leaf = is_leaf;
        node.dist = dist;
        node.order = 0;
        node.name = name;
        if is_leaf {
            node.left = None;
            node.right = None;
        }
    }

    pub fn from_newick(text: &str, aln: &AlignmentData) -> Result<Self, String> {
        let mut r = StrReader::new(text);
        r.skip_space();
        if r.bytes.get(r.pos) != Some(&b'(') {
            return Err("Wrong format in tree file: expected '('".to_string());
        }

        let nseqs = aln.num_seqs();
        let mut gt = Self {
            nodes: Vec::with_capacity(3 * (nseqs + 1)),
            ptrs: Vec::with_capacity(3 * (nseqs + 1)),
            lptr: Vec::with_capacity(nseqs + 1),
            olptr: vec![0; nseqs],
            root: 0,
            rooted_tree: true,
            distance_tree: true,
        };

        let seq_tree = gt.alloc();
        gt.create_tree(seq_tree, None, &mut r);

        if gt.lptr.len() != nseqs {
            return Err(format!(
                "Tree not compatible with alignment ({nseqs} sequences in alignment and {} in tree)",
                gt.lptr.len()
            ));
        }

        if !gt.distance_tree && !gt.rooted_tree {
            return Err("Input tree is unrooted and has no distances. Cannot align sequences".to_string());
        }

        if !gt.rooted_tree {
            gt.root = gt.re_root(seq_tree, nseqs + 1);
        } else {
            gt.root = seq_tree;
        }

        // Order nodes in O(N) iterative post-order
        {
            let mut stack: Vec<(usize, bool)> = Vec::with_capacity(gt.nodes.len());
            stack.push((gt.root, false));
            while let Some((u, done)) = stack.pop() {
                if done {
                    let mut ord = if gt.nodes[u].is_leaf { 1 } else { 0 };
                    if let Some(l) = gt.nodes[u].left {
                        ord += gt.nodes[l].order;
                    }
                    if let Some(r) = gt.nodes[u].right {
                        ord += gt.nodes[r].order;
                    }
                    gt.nodes[u].order = ord;
                } else {
                    stack.push((u, true));
                    if let Some(r) = gt.nodes[u].right {
                        stack.push((r, false));
                    }
                    if let Some(l) = gt.nodes[u].left {
                        stack.push((l, false));
                    }
                }
            }
        }

        // Map sequence index -> leaf node in O(N) via HashMap (retaining last match for duplicates)
        if nseqs >= 2 {
            let mut leaf_map: HashMap<String, usize> = HashMap::with_capacity(gt.lptr.len());
            for &leaf_id in &gt.lptr {
                let name1: String = gt.nodes[leaf_id]
                    .name
                    .bytes()
                    .take(MAXNAMES)
                    .map(|mut c| {
                        if c > 0x40 && c < 0x5b {
                            c |= 0x20;
                        }
                        c as char
                    })
                    .collect();
                leaf_map.insert(name1, leaf_id);
            }

            for i in 0..nseqs {
                let name_seq = &aln.seqs[i].name;
                let name2: String = name_seq
                    .bytes()
                    .take(MAXNAMES)
                    .map(|mut c| {
                        if c > 0x40 && c < 0x5b {
                            c |= 0x20;
                        }
                        if c == b' ' {
                            c = b'_';
                        }
                        c as char
                    })
                    .collect();

                if let Some(&leaf_id) = leaf_map.get(&name2) {
                    gt.olptr[i] = leaf_id;
                } else {
                    return Err(format!(
                        "Tree not compatible with alignment: {name2} not found"
                    ));
                }
            }
        }

        Ok(gt)
    }

    /// Exact O(N^2) heavy-path reroot preserving bit-identical f32 bottom-up addition order,
    /// `self.lptr` leaf accumulation order, and `self.ptrs` tie-break order.
    fn re_root(&mut self, ptree: usize, _nseqs: usize) -> usize {
        let mut true_root = ptree;
        while let Some(par) = self.nodes[true_root].parent {
            true_root = par;
        }

        let num_nodes = self.nodes.len();
        let n_leaves = self.lptr.len();

        let mut leaf_idx_of_node = vec![usize::MAX; num_nodes];
        for (li, &nid) in self.lptr.iter().enumerate() {
            leaf_idx_of_node[nid] = li;
        }

        let mut depth = vec![0usize; num_nodes];
        let mut euler_leaves = Vec::with_capacity(n_leaves);
        let mut leaf_start = vec![0usize; num_nodes];
        let mut leaf_end = vec![0usize; num_nodes];
        let mut leaf_euler_pos = vec![0usize; n_leaves];
        let mut heavy_child: Vec<Option<usize>> = vec![None; num_nodes];
        let mut light_child: Vec<Option<usize>> = vec![None; num_nodes];

        {
            let mut stack: Vec<(usize, bool)> = Vec::with_capacity(num_nodes);
            stack.push((true_root, false));
            while let Some((u, done)) = stack.pop() {
                if !done {
                    leaf_start[u] = euler_leaves.len();
                    let li = leaf_idx_of_node[u];
                    if li != usize::MAX {
                        leaf_euler_pos[li] = euler_leaves.len();
                        euler_leaves.push(li);
                    }
                    stack.push((u, true));
                    if let Some(r) = self.nodes[u].right {
                        depth[r] = depth[u] + 1;
                        stack.push((r, false));
                    }
                    if let Some(l) = self.nodes[u].left {
                        depth[l] = depth[u] + 1;
                        stack.push((l, false));
                    }
                } else {
                    leaf_end[u] = euler_leaves.len();
                    let l_opt = self.nodes[u]
                        .left
                        .filter(|&c| leaf_end[c] > leaf_start[c]);
                    let r_opt = self.nodes[u]
                        .right
                        .filter(|&c| leaf_end[c] > leaf_start[c]);
                    match (l_opt, r_opt) {
                        (Some(l), Some(r)) => {
                            let sl = leaf_end[l] - leaf_start[l];
                            let sr = leaf_end[r] - leaf_start[r];
                            if sl >= sr {
                                heavy_child[u] = Some(l);
                                light_child[u] = Some(r);
                            } else {
                                heavy_child[u] = Some(r);
                                light_child[u] = Some(l);
                            }
                        }
                        (Some(c), None) | (None, Some(c)) => {
                            heavy_child[u] = Some(c);
                        }
                        (None, None) => {}
                    }
                }
            }
        }

        struct RerootCtx<'a> {
            nodes: &'a [GuideNode],
            leaf_idx_of_node: &'a [usize],
            depth: &'a [usize],
            euler_leaves: &'a [usize],
            leaf_start: &'a [usize],
            leaf_end: &'a [usize],
            leaf_euler_pos: &'a [usize],
            heavy_child: &'a [Option<usize>],
            light_child: &'a [Option<usize>],
            d_up: Vec<f32>,
            anc_depth: Vec<usize>,
            dist_to_node: Vec<f32>,
            fill_stack: Vec<(usize, bool)>,
            results: Vec<(f32, f32)>,
        }

        impl<'a> RerootCtx<'a> {
            fn fill_subtree_bottom_up(&mut self, root_sub: usize) {
                self.fill_stack.clear();
                self.fill_stack.push((root_sub, false));
                while let Some((u, done)) = self.fill_stack.pop() {
                    if !done {
                        let li = self.leaf_idx_of_node[u];
                        if li != usize::MAX {
                            self.d_up[li] = 0.0f32 + self.nodes[u].dist;
                        } else {
                            self.fill_stack.push((u, true));
                            if let Some(r) = self.nodes[u].right {
                                self.fill_stack.push((r, false));
                            }
                            if let Some(l) = self.nodes[u].left {
                                self.fill_stack.push((l, false));
                            }
                        }
                    } else {
                        let du = self.nodes[u].dist;
                        let s = self.leaf_start[u];
                        let e = self.leaf_end[u];
                        for &li in &self.euler_leaves[s..e] {
                            self.d_up[li] += du;
                        }
                    }
                }
            }

            fn eval_node(&mut self, target: usize) -> (f32, f32) {
                self.dist_to_node.clear();
                let mut acc = 0.0f32;
                let mut cur = Some(target);
                while let Some(id) = cur {
                    acc += self.nodes[id].dist;
                    self.dist_to_node.push(acc);
                    cur = self.nodes[id].parent;
                }

                let l_start = self.leaf_start[target];
                let l_end = self.leaf_end[target];
                let depth_u = self.depth[target];
                let n_leaves = self.d_up.len();

                let mut max_dist = 0.0f32;
                let mut left_sum = 0.0f32;
                let mut right_sum = 0.0f32;
                let mut num_left = 0i32;
                let mut num_right = 0i32;

                for li in 0..n_leaves {
                    let d = self.d_up[li];
                    let ep = self.leaf_euler_pos[li];
                    if ep >= l_start && ep < l_end {
                        right_sum += d;
                        num_right += 1;
                    } else {
                        let n_idx = depth_u - self.anc_depth[li];
                        left_sum += d;
                        left_sum += self.dist_to_node[n_idx - 1];
                        num_left += 1;
                    }
                    if d > max_dist {
                        max_dist = d;
                    }
                }

                let left_mean = left_sum / (num_left as f32);
                let right_mean = right_sum / (num_right as f32);
                (left_mean - right_mean, max_dist)
            }

            fn solve_heavy_path(&mut self, start: usize) {
                let mut path = Vec::new();
                let mut cur = start;
                loop {
                    path.push(cur);
                    if let Some(h) = self.heavy_child[cur] {
                        cur = h;
                    } else {
                        break;
                    }
                }

                // Walk down: prepare exact d_up and anc_depth for all light side subtrees.
                for &u in &path {
                    if let Some(light) = self.light_child[u] {
                        self.fill_subtree_bottom_up(light);
                        let du = self.depth[u];
                        let s = self.leaf_start[light];
                        let e = self.leaf_end[light];
                        for &li in &self.euler_leaves[s..e] {
                            self.anc_depth[li] = du;
                        }
                    }
                }

                // Walk up: evaluate every node on the heavy path and recurse into light children.
                for idx in (0..path.len()).rev() {
                    let u = path[idx];
                    if idx == path.len() - 1 {
                        let li = self.leaf_idx_of_node[u];
                        if li != usize::MAX {
                            self.d_up[li] = 0.0f32;
                        }
                        if self.nodes[u].parent.is_some() {
                            self.results[u] = self.eval_node(u);
                        }
                        if li != usize::MAX {
                            self.d_up[li] = 0.0f32 + self.nodes[u].dist;
                        }
                    } else {
                        let heavy = path[idx + 1];
                        if self.nodes[u].parent.is_some() {
                            self.results[u] = self.eval_node(u);
                        }
                        if let Some(light) = self.light_child[u] {
                            let du = self.depth[u];
                            let hs = self.leaf_start[heavy];
                            let he = self.leaf_end[heavy];
                            for &li in &self.euler_leaves[hs..he] {
                                self.anc_depth[li] = du;
                            }
                            self.solve_heavy_path(light);
                        }
                        let du = self.nodes[u].dist;
                        let s = self.leaf_start[u];
                        let e = self.leaf_end[u];
                        for &li in &self.euler_leaves[s..e] {
                            self.d_up[li] += du;
                        }
                    }
                }
            }
        }

        let mut ctx = RerootCtx {
            nodes: &self.nodes,
            leaf_idx_of_node: &leaf_idx_of_node,
            depth: &depth,
            euler_leaves: &euler_leaves,
            leaf_start: &leaf_start,
            leaf_end: &leaf_end,
            leaf_euler_pos: &leaf_euler_pos,
            heavy_child: &heavy_child,
            light_child: &light_child,
            d_up: vec![0.0f32; n_leaves],
            anc_depth: vec![0usize; n_leaves],
            dist_to_node: Vec::with_capacity(n_leaves + 2),
            fill_stack: Vec::with_capacity(64),
            results: vec![(0.0f32, 0.0f32); num_nodes],
        };
        ctx.solve_heavy_path(true_root);

        let mut root_ptr = ptree;
        let mut min_diff = 0.0f32;
        let mut min_depth = 1.0f32;
        let mut first = true;

        for &p in &self.ptrs {
            if self.nodes[p].parent.is_none() {
                continue;
            }
            let (diff, max_dist) = ctx.results[p];
            if diff == 0.0 || (diff > 0.0 && diff < 2.0 * self.nodes[p].dist) {
                if max_dist < min_depth || first {
                    first = false;
                    root_ptr = p;
                    min_depth = max_dist;
                    min_diff = diff;
                }
            }
        }

        if root_ptr == ptree {
            let l = self.nodes[root_ptr].left.unwrap();
            let r = self.nodes[root_ptr].right.unwrap();
            min_diff = self.nodes[l].dist + self.nodes[r].dist;
            root_ptr = r;
        }

        self.insert_root(root_ptr, min_diff)
    }

    fn insert_root(&mut self, p: usize, diff: f32) -> usize {
        let newp = self.alloc();
        let t = self.nodes[p].parent.expect("insert_root: p->parent is None");
        let mut prev_dist = self.nodes[t].dist;

        self.nodes[p].parent = Some(newp);
        let dist = self.nodes[p].dist;
        let mut p_dist = diff / 2.0;
        if p_dist < 0.0 {
            p_dist = 0.0;
        }
        if p_dist > dist {
            p_dist = dist;
        }
        self.nodes[p].dist = p_dist;
        self.nodes[t].dist = dist - p_dist;

        self.nodes[newp].left = Some(t);
        self.nodes[newp].right = Some(p);
        self.nodes[newp].parent = None;
        self.nodes[newp].dist = 0.0;
        self.nodes[newp].is_leaf = false;

        let t_parent = self.nodes[t].parent;
        if self.nodes[t].left == Some(p) {
            self.nodes[t].left = t_parent;
        } else {
            self.nodes[t].right = t_parent;
        }

        let mut prev = t;
        let mut q_opt = t_parent;
        self.nodes[t].parent = Some(newp);

        while let Some(q) = q_opt {
            let qp = self.nodes[q].parent;
            if self.nodes[q].left == Some(prev) {
                self.nodes[q].left = qp;
                self.nodes[q].parent = Some(prev);
                let td = self.nodes[q].dist;
                self.nodes[q].dist = prev_dist;
                prev_dist = td;
                prev = q;
                q_opt = self.nodes[q].left;
            } else {
                self.nodes[q].right = qp;
                self.nodes[q].parent = Some(prev);
                let td = self.nodes[q].dist;
                self.nodes[q].dist = prev_dist;
                prev_dist = td;
                prev = q;
                q_opt = self.nodes[q].right;
            }
        }

        // Remove old root node (`prev`)
        let q_old = prev;
        let old_parent = self.nodes[prev].parent.unwrap();
        if self.nodes[q_old].left.is_none() {
            let d = self.nodes[q_old].dist;
            let child = self.nodes[q_old].right.unwrap();
            self.nodes[child].dist += d;
            self.nodes[child].parent = Some(old_parent);
            if self.nodes[old_parent].left == Some(prev) {
                self.nodes[old_parent].left = Some(child);
            } else {
                self.nodes[old_parent].right = Some(child);
            }
            self.nodes[prev].right = None;
        } else {
            let d = self.nodes[q_old].dist;
            let child = self.nodes[q_old].left.unwrap();
            self.nodes[child].dist += d;
            self.nodes[child].parent = Some(old_parent);
            if self.nodes[old_parent].left == Some(prev) {
                self.nodes[old_parent].left = Some(child);
            } else {
                self.nodes[old_parent].right = Some(child);
            }
            self.nodes[prev].left = None;
        }

        newp
    }

    pub fn calc_seq_weights(&self, nseqs: usize, no_weights: bool) -> Vec<i32> {
        let mut sweight = vec![0i32; nseqs + 1];
        if nseqs >= 2 && self.distance_tree && !no_weights {
            let mut weight = vec![0i32; nseqs];
            let mut sum = 0i32;
            for i in 0..nseqs {
                let mut w = 0.0f32;
                let mut p = self.olptr[i];
                while self.nodes[p].parent.is_some() {
                    w += self.nodes[p].dist / (self.nodes[p].order as f32);
                    p = self.nodes[p].parent.unwrap();
                }
                weight[i] = ((w as f64 * 100.0) as f32) as i32;
                sum += weight[i];
            }
            if sum == 0 {
                for w in &mut weight {
                    *w = 1;
                }
                sum = nseqs as i32;
            }
            for i in 0..nseqs {
                let mut v = (weight[i] * INT_SCALE_FACTOR) / sum;
                if v < 1 {
                    v = 1;
                }
                sweight[i] = v;
            }
        } else {
            let temp = (INT_SCALE_FACTOR / (nseqs as i32)).max(1);
            for w in sweight.iter_mut().take(nseqs) {
                *w = temp;
            }
        }
        sweight
    }

    pub fn calc_similarities(&self, nseqs: usize, dist_mat: &mut SymMatrix) {
        for i in 1..=nseqs {
            dist_mat.set(i, i, 0.0);
        }
        if nseqs < 2 {
            return;
        }

        let num_nodes = self.nodes.len();
        let mut leaf_seq: Vec<i32> = vec![-1; num_nodes];
        let mut dup_leaves: HashMap<usize, Vec<usize>> = HashMap::new();
        for s in 0..nseqs {
            let lid = self.olptr[s];
            if leaf_seq[lid] == -1 {
                leaf_seq[lid] = s as i32;
            } else {
                dup_leaves.entry(lid).or_default().push(s);
            }
        }

        // Exact O(N^2) bottom-up post-order DFS in O(N) auxiliary memory, writing directly
        // into `dist_mat` with bit-identical left-associative f32 bottom-up path sums.
        let mut call_stack: Vec<(usize, bool)> = Vec::with_capacity(num_nodes);
        let mut val_stack: Vec<Vec<(usize, f32)>> = Vec::with_capacity(64);
        call_stack.push((self.root, false));

        while let Some((u, done)) = call_stack.pop() {
            if !done {
                if self.nodes[u].is_leaf {
                    let d0 = 0.0f32 + self.nodes[u].dist;
                    let mut list = Vec::new();
                    if leaf_seq[u] >= 0 {
                        list.push((leaf_seq[u] as usize, d0));
                    }
                    if let Some(extras) = dup_leaves.get(&u) {
                        for &s in extras {
                            for &(prev_s, prev_d) in &list {
                                let mut d = (d0 + prev_d) as f64;
                                if d < 0.01 {
                                    d = 0.01;
                                }
                                if d > 1.0 {
                                    d = 1.0;
                                }
                                dist_mat.set(s + 1, prev_s + 1, 100.0 - d * 100.0);
                            }
                            list.push((s, d0));
                        }
                    }
                    val_stack.push(list);
                } else {
                    call_stack.push((u, true));
                    if let Some(r) = self.nodes[u].right {
                        call_stack.push((r, false));
                    }
                    if let Some(l) = self.nodes[u].left {
                        call_stack.push((l, false));
                    }
                }
            } else {
                let has_l = self.nodes[u].left.is_some();
                let has_r = self.nodes[u].right.is_some();
                let mut merged = match (has_l, has_r) {
                    (true, true) => {
                        let mut right_list = val_stack.pop().unwrap();
                        let mut left_list = val_stack.pop().unwrap();
                        for &(s, ds) in &left_list {
                            for &(t, dt) in &right_list {
                                let mut d = (ds + dt) as f64;
                                if d < 0.01 {
                                    d = 0.01;
                                }
                                if d > 1.0 {
                                    d = 1.0;
                                }
                                dist_mat.set(s + 1, t + 1, 100.0 - d * 100.0);
                            }
                        }
                        if left_list.len() < right_list.len() {
                            std::mem::swap(&mut left_list, &mut right_list);
                        }
                        left_list.extend(right_list);
                        left_list
                    }
                    (true, false) | (false, true) => val_stack.pop().unwrap(),
                    (false, false) => Vec::new(),
                };
                let du = self.nodes[u].dist;
                for &mut (_, ref mut d) in &mut merged {
                    *d += du;
                }
                val_stack.push(merged);
            }
        }
    }

    pub fn create_steps(&self, nseqs: usize) -> AlignmentSteps {
        let mut steps = Vec::with_capacity(nseqs.saturating_sub(1));
        let mut multi_leaves: Vec<Vec<usize>> = Vec::new();
        if nseqs < 2 {
            return AlignmentSteps {
                steps,
                multi_leaves,
            };
        }

        let num_nodes = self.nodes.len();
        let mut leaf_child = vec![StepChild::Empty; num_nodes];
        for i in 0..nseqs {
            let lid = self.olptr[i];
            let seq_id = i + 1;
            leaf_child[lid] = match leaf_child[lid] {
                StepChild::Empty => StepChild::Leaf(seq_id),
                StepChild::Leaf(first) => {
                    let idx = multi_leaves.len();
                    multi_leaves.push(vec![first, seq_id]);
                    StepChild::Multi(idx)
                }
                StepChild::Multi(idx) => {
                    multi_leaves[idx].push(seq_id);
                    StepChild::Multi(idx)
                }
                StepChild::Node(_) => unreachable!(),
            };
        }

        let mut node_step = vec![StepChild::Empty; num_nodes];
        let mut stack: Vec<(usize, bool)> = Vec::with_capacity(num_nodes);
        stack.push((self.root, false));
        while let Some((p, done)) = stack.pop() {
            if !done {
                stack.push((p, true));
                if let Some(right) = self.nodes[p].right {
                    if !self.nodes[right].is_leaf {
                        stack.push((right, false));
                    }
                }
                if let Some(left) = self.nodes[p].left {
                    if !self.nodes[left].is_leaf {
                        stack.push((left, false));
                    }
                }
            } else {
                let left_ref = match self.nodes[p].left {
                    Some(left) => {
                        if self.nodes[left].is_leaf {
                            leaf_child[left]
                        } else {
                            node_step[left]
                        }
                    }
                    None => StepChild::Empty,
                };
                if let Some(right) = self.nodes[p].right {
                    let right_ref = if self.nodes[right].is_leaf {
                        leaf_child[right]
                    } else {
                        node_step[right]
                    };
                    let step_idx = steps.len();
                    steps.push(TreeStep {
                        left: left_ref,
                        right: right_ref,
                    });
                    node_step[p] = StepChild::Node(step_idx);
                } else {
                    node_step[p] = left_ref;
                }
            }
        }

        AlignmentSteps {
            steps,
            multi_leaves,
        }
    }
}

// ---------------------------------------------------------------------------
// Alignment-based Phylogenetic Tree (-TREE / -BOOTSTRAP / -KIMURA / -TOSSGAPS)
// ---------------------------------------------------------------------------

struct ClustalRng {
    a: [u64; 55],
    j: usize,
}

impl ClustalRng {
    fn new(seed: u64) -> Self {
        let mut a = [0u64; 55];
        a[0] = seed;
        for j in 1..55 {
            a[j] = (Self::mult(31, a[j - 1]) + 1) % 100_000_000;
        }
        Self { a, j: 54 }
    }

    fn mult(p: u64, q: u64) -> u64 {
        let m1 = 10_000u64;
        let m = 100_000_000u64;
        let p1 = p / m1;
        let p0 = p % m1;
        let q1 = q / m1;
        let q0 = q % m1;
        (((p0 * q1 + p1 * q0) % m1) * m1 + p0 * q0) % m
    }

    fn add_rand(&mut self, r: u64) -> u64 {
        let m = 100_000_000u64;
        let m1 = 10_000u64;
        self.j = (self.j + 1) % 55;
        let x = (self.j + 23) % 55;
        let y = (self.j + 54) % 55;
        self.a[self.j] = (self.a[x] + self.a[y]) % m;
        ((self.a[self.j] / m1) * r) / m1
    }
}

fn tree_gap_flags(aln: &AlignmentData) -> Vec<u8> {
    let n = aln.num_seqs();
    let len1 = aln.seq_len(1);
    let mut flags = vec![0u8; len1 + 1];
    for pos in 1..=len1 {
        for s in 1..=n {
            if pos > aln.seq_len(s) {
                break;
            }
            let r = aln.seqs[s - 1].encoded[pos];
            if r == GAP_POS1 || r == GAP_POS2 {
                flags[pos] = 1;
                break;
            }
        }
    }
    flags
}

fn is_dna_ambiguity(c: i32, use_ambig: bool) -> bool {
    if use_ambig {
        return false;
    }
    if c < 0 {
        return true;
    }
    !matches!(aa_code(c as u8), b'A' | b'C' | b'G' | b'T' | b'U')
}

fn is_transition(b1: i32, b2: i32) -> bool {
    (b1 == 0 && b2 == 6) || (b1 == 6 && b2 == 0) || (b1 == 17 && b2 == 2) || (b1 == 2 && b2 == 17)
}

pub fn quick_dist_matrix_from_aln(
    aln: &AlignmentData,
    params: &UserParams,
    boot_positions: &[usize],
) -> SymMatrix {
    let n = aln.num_seqs();
    let len1 = aln.seq_len(1);
    let gap_flags = tree_gap_flags(aln);
    let mut dm = SymMatrix::new(n);

    for m in 1..n {
        let sm = &aln.seqs[m - 1].encoded;
        let lm = aln.seq_len(m);
        for k_seq in (m + 1)..=n {
            let sn = &aln.seqs[k_seq - 1].encoded;
            let ln = aln.seq_len(k_seq);
            let mut p = 0.0f64;
            let mut q = 0.0f64;
            let mut e = 0.0f64;
            for &j in &boot_positions[1..=len1] {
                if params.toss_gaps && gap_flags[j] > 0 {
                    continue;
                }
                let res1: i32 = if j > lm {
                    if j == lm + 1 { -3 } else { 0 }
                } else {
                    sm[j] as i32
                };
                let res2: i32 = if j > ln {
                    if j == ln + 1 { -3 } else { 0 }
                } else {
                    sn[j] as i32
                };
                if res1 == GAP_POS1 as i32
                    || res1 == GAP_POS2 as i32
                    || res2 == GAP_POS1 as i32
                    || res2 == GAP_POS2 as i32
                {
                    continue;
                }
                if params.dna_flag {
                    if is_dna_ambiguity(res1, params.use_ambiguities)
                        || is_dna_ambiguity(res2, params.use_ambiguities)
                    {
                        continue;
                    }
                    e += 1.0;
                    if res1 != res2 {
                        if is_transition(res1, res2) {
                            p += 1.0;
                        } else {
                            q += 1.0;
                        }
                    }
                } else {
                    e += 1.0;
                    if res1 != res2 {
                        p += 1.0;
                    }
                }
            }

            let dist = if params.dna_flag {
                if !params.kimura {
                    if e == 0.0 { 0.0 } else { (p + q) / e }
                } else {
                    let pr = if e > 0.0 && p > 0.0 { p / e } else { 0.0 };
                    let qr = if e > 0.0 && q > 0.0 { q / e } else { 0.0 };
                    let a = if (2.0 * pr + qr) == 1.0 {
                        0.0
                    } else {
                        1.0 / (1.0 - 2.0 * pr - qr)
                    };
                    let b = if qr == 0.5 {
                        0.0
                    } else {
                        1.0 / (1.0 - 2.0 * qr)
                    };
                    if a <= 0.0 || b <= 0.0 {
                        3.5
                    } else {
                        0.5 * a.ln() + 0.25 * b.ln()
                    }
                }
            } else {
                let mut k = if p <= 0.0 { 0.0 } else { p / e };
                if params.kimura {
                    if k < 0.75 {
                        if k > 0.0 {
                            k = -(1.0 - k - (k * k / 5.0)).ln();
                        }
                    } else if k > 0.930 {
                        k = 10.0;
                    } else {
                        let idx = ((k * 1000.0) - 750.0) as usize;
                        k = (DAYHOFF_PAMS[idx.min(180)] as f64) / 100.0;
                    }
                }
                k
            };
            dm.set(m, k_seq, dist);
        }
    }
    dm
}

pub fn run_tree_from_alignment(aln: &AlignmentData, params: &UserParams) -> Result<(), String> {
    let n = aln.num_seqs();
    if n < 2 {
        return Err(format!("Alignment has only {n} sequences"));
    }
    let len1 = aln.seq_len(1);
    let boot_positions: Vec<usize> = (0..=len1).collect();
    let mut dm = quick_dist_matrix_from_aln(aln, params, &boot_positions);
    let prefix = get_path_prefix(&params.infile);

    if params.output_pim {
        let mut pim = String::new();
        let _ = writeln!(pim, "#\n#\n#  Percent Identity  Matrix - created by Clustal2.1 \n#\n#");
        let len_long = aln.length_longest();
        for i in 1..=n {
            let _ = write!(pim, "\n {:>5}: {:<width$}", i, aln.seqs[i - 1].name, width = aln.max_names);
            for j in 1..=n {
                let si = &aln.seqs[i - 1].encoded;
                let sj = &aln.seqs[j - 1].encoded;
                let li = aln.seq_len(i);
                let lj = aln.seq_len(j);
                let mut ident = 0.0f32;
                let mut nmatch = 0i32;
                for k in 1..=len_long {
                    if k > li || k > lj {
                        break;
                    }
                    let v1 = si[k];
                    let v2 = sj[k];
                    if (v1 as usize) > MAX_AA || (v2 as usize) > MAX_AA {
                        continue;
                    }
                    if v1 == v2 {
                        ident += 1.0;
                    }
                    nmatch += 1;
                }
                let pct = if nmatch > 0 { ident / (nmatch as f32) * 100.0 } else { 0.0 };
                let _ = write!(pim, "{:>8.0}", pct);
            }
        }
        pim.push('\n');
        fs::write(format!("{prefix}pim"), pim)
            .map_err(|e| format!("Cannot write pim file: {e}"))?;
    }

    if params.output_tree_distances {
        let mut dst = String::new();
        let _ = write!(dst, "{:>6}", n);
        for i in 1..=n {
            let _ = write!(dst, "\n{:<width$} ", aln.seqs[i - 1].name, width = aln.max_names);
            for j in 1..=n {
                let _ = write!(dst, " {:<6.3}", dm.get(i, j));
                if j % 8 == 0 && j != n {
                    dst.push_str("\n          ");
                }
            }
        }
        fs::write(format!("{prefix}dst"), dst)
            .map_err(|e| format!("Cannot write dst file: {e}"))?;
    }

    if params.output_tree_phylip {
        let tree = generate_nj_tree(&mut dm, 1, n);
        let text = format_phylip_tree_nj(&tree, aln, &dm, 1, n, None, &[], false);
        let out_path = if !params.outfile.is_empty() {
            params.outfile.clone()
        } else {
            format!("{prefix}ph")
        };
        fs::write(&out_path, text)
            .map_err(|e| format!("Cannot write tree file [{out_path}]: {e}"))?;
    }

    Ok(())
}

pub fn run_bootstrap_tree(aln: &AlignmentData, params: &UserParams) -> Result<(), String> {
    let n = aln.num_seqs();
    if n < 4 {
        return Err(format!("Alignment has only {n} sequences (bootstrap requires >= 4)"));
    }
    let len1 = aln.seq_len(1);
    let base_pos: Vec<usize> = (0..=len1).collect();
    let mut dm_base = quick_dist_matrix_from_aln(aln, params, &base_pos);
    let base_tree = generate_nj_tree(&mut dm_base, 1, n);
    let base_splits = build_canonical_bipartitions(&base_tree);

    let mut rng = ClustalRng::new(params.boot_ran_seed);
    let mut boot_totals = vec![0i32; n + 1];
    let mut boot_pos = vec![0usize; len1 + 1];
    let mut sample_counts: HashMap<Vec<u64>, i32> = HashMap::with_capacity(n);

    for _ in 0..params.boot_num_trials {
        for slot in &mut boot_pos[1..=len1] {
            *slot = (rng.add_rand(len1 as u64) + 1) as usize;
        }
        let mut dm_s = quick_dist_matrix_from_aln(aln, params, &boot_pos);
        let sample_tree = generate_nj_tree(&mut dm_s, 1, n);
        let sample_splits = build_canonical_bipartitions(&sample_tree);
        sample_counts.clear();
        for split in sample_splits.into_iter().skip(1) {
            *sample_counts.entry(split).or_insert(0) += 1;
        }
        for i in 1..=(n - 3) {
            if let Some(&cnt) = sample_counts.get(&base_splits[i]) {
                boot_totals[i] += cnt;
            }
        }
    }

    let prefix = get_path_prefix(&params.infile);
    let out_path = if !params.outfile.is_empty() {
        params.outfile.clone()
    } else {
        format!("{prefix}phb")
    };
    let text = format_phylip_tree_nj(
        &base_tree,
        aln,
        &dm_base,
        1,
        n,
        Some(params.bootstrap_labels),
        &boot_totals,
        false,
    );
    fs::write(&out_path, text)
        .map_err(|e| format!("Cannot write bootstrap tree file [{out_path}]: {e}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{AlignmentData, SeqRecord};

    fn naive_calc_mean(gt: &GuideTree, target: usize) -> (f32, f32) {
        let mut path_to_root = Vec::new();
        let mut dist_to_node = Vec::new();
        let mut dist = 0.0f32;
        let mut cur = Some(target);
        while let Some(id) = cur {
            path_to_root.push(id);
            dist += gt.nodes[id].dist;
            dist_to_node.push(dist);
            cur = gt.nodes[id].parent;
        }

        let mut max_dist = 0.0f32;
        let mut left_sum = 0.0f32;
        let mut right_sum = 0.0f32;
        let mut num_left = 0i32;
        let mut num_right = 0i32;

        for &leaf in &gt.lptr {
            let mut direction_right = false;
            let mut d = 0.0f32;
            let mut n_idx = 0usize;
            if leaf == target {
                direction_right = true;
            } else {
                let mut p = leaf;
                let mut found = false;
                while !found {
                    let Some(par) = gt.nodes[p].parent else {
                        break;
                    };
                    for (j, &anc) in path_to_root.iter().enumerate() {
                        if par == anc {
                            found = true;
                            n_idx = j;
                        }
                    }
                    d += gt.nodes[p].dist;
                    p = par;
                }
                if p == target {
                    direction_right = true;
                }
            }
            if !direction_right {
                left_sum += d;
                left_sum += dist_to_node[n_idx - 1];
                num_left += 1;
            } else {
                right_sum += d;
                num_right += 1;
            }
            if d > max_dist {
                max_dist = d;
            }
        }
        (
            (left_sum / (num_left as f32)) - (right_sum / (num_right as f32)),
            max_dist,
        )
    }

    fn naive_calc_similarities(gt: &GuideTree, nseqs: usize) -> SymMatrix {
        let mut dm = SymMatrix::new(nseqs);
        let mut path_to_root = Vec::with_capacity(nseqs);
        let mut dist_to_node = Vec::with_capacity(nseqs);
        for i in 0..nseqs {
            path_to_root.clear();
            dist_to_node.clear();
            let mut d = 0.0f32;
            let mut cur = Some(gt.olptr[i]);
            while let Some(id) = cur {
                path_to_root.push(id);
                d += gt.nodes[id].dist;
                dist_to_node.push(d);
                cur = gt.nodes[id].parent;
            }
            for j in 0..i {
                let mut p = gt.olptr[j];
                let mut dj = 0.0f32;
                let mut found = false;
                let mut n_idx = 0usize;
                while !found {
                    let Some(par) = gt.nodes[p].parent else {
                        break;
                    };
                    for (k, &anc) in path_to_root.iter().enumerate() {
                        if par == anc {
                            found = true;
                            n_idx = k;
                        }
                    }
                    dj += gt.nodes[p].dist;
                    p = par;
                }
                let mut val = (dj + dist_to_node[n_idx - 1]) as f64;
                if val < 0.01 {
                    val = 0.01;
                }
                if val > 1.0 {
                    val = 1.0;
                }
                dm.set(i + 1, j + 1, 100.0 - val * 100.0);
            }
        }
        dm
    }

    fn dummy_aln(n: usize) -> AlignmentData {
        let seqs = (0..n)
            .map(|i| SeqRecord {
                name: format!("s{i:04}"),
                title: String::new(),
                encoded: vec![0, 0, 1, 2],
                raw_chars: Vec::new(),
                unique_id: i + 1,
            })
            .collect();
        AlignmentData {
            seqs,
            seq_weights: vec![1; n + 1],
            output_index: (1..=n).collect(),
            max_names: 10,
            max_aln_len: 10,
        }
    }

    fn make_caterpillar_newick(n: usize) -> String {
        // Unrooted trichotomy with a deep caterpillar branch
        let mut s = format!("s0000:0.01234");
        for i in 1..(n - 2) {
            let d1 = 0.005 + ((i * 37) % 97) as f32 * 0.0013;
            let d2 = 0.002 + ((i * 53) % 89) as f32 * 0.0007;
            s = format!("({s},s{i:04}:{d1:.5}):{d2:.5}");
        }
        format!(
            "({s},s{:04}:0.04321,s{:04}:0.08765);\n",
            n - 2,
            n - 1
        )
    }

    #[test]
    fn test_fast_reroot_and_similarities_bit_exact() {
        for n in [6usize, 25, 80] {
            let aln = dummy_aln(n);
            let mut dm_in = SymMatrix::new(n);
            let mut st = 123456789u64 ^ (n as u64);
            for i in 1..=n {
                for j in (i + 1)..=n {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let d = (((st >> 33) % 1000) as f64) / 1000.0;
                    dm_in.set(i, j, d);
                }
            }
            let tree = generate_nj_tree(&mut dm_in, 1, n);
            let nj_newick = format_phylip_tree_nj(&tree, &aln, &dm_in, 1, n, None, &[], true);

            for newick in [nj_newick, make_caterpillar_newick(n)] {
                // Parse without rerooting to compare re_root selection directly against naive_calc_mean
                let mut r = StrReader::new(&newick);
                r.skip_space();
                let mut raw_gt = GuideTree {
                    nodes: Vec::with_capacity(3 * (n + 1)),
                    ptrs: Vec::with_capacity(3 * (n + 1)),
                    lptr: Vec::with_capacity(n + 1),
                    olptr: vec![0; n],
                    root: 0,
                    rooted_tree: true,
                    distance_tree: true,
                };
                let seq_tree = raw_gt.alloc();
                raw_gt.create_tree(seq_tree, None, &mut r);
                assert!(!raw_gt.rooted_tree);

                // Compute naive selection
                let mut naive_root_ptr = seq_tree;
                let mut naive_min_diff = 0.0f32;
                let mut naive_min_depth = 1.0f32;
                let mut first = true;
                for &p in &raw_gt.ptrs {
                    if raw_gt.nodes[p].parent.is_none() {
                        continue;
                    }
                    let (diff, max_dist) = naive_calc_mean(&raw_gt, p);
                    if diff == 0.0 || (diff > 0.0 && diff < 2.0 * raw_gt.nodes[p].dist) {
                        if max_dist < naive_min_depth || first {
                            first = false;
                            naive_root_ptr = p;
                            naive_min_depth = max_dist;
                            naive_min_diff = diff;
                        }
                    }
                }
                if naive_root_ptr == seq_tree {
                    let l = raw_gt.nodes[naive_root_ptr].left.unwrap();
                    let r_c = raw_gt.nodes[naive_root_ptr].right.unwrap();
                    naive_min_diff = raw_gt.nodes[l].dist + raw_gt.nodes[r_c].dist;
                    naive_root_ptr = r_c;
                }
                let mut naive_gt = GuideTree {
                    nodes: raw_gt.nodes.clone(),
                    ptrs: raw_gt.ptrs.clone(),
                    lptr: raw_gt.lptr.clone(),
                    olptr: raw_gt.olptr.clone(),
                    root: 0,
                    rooted_tree: raw_gt.rooted_tree,
                    distance_tree: raw_gt.distance_tree,
                };
                naive_gt.root = naive_gt.insert_root(naive_root_ptr, naive_min_diff);

                // Compare with fast GuideTree::from_newick
                let fast_gt = GuideTree::from_newick(&newick, &aln).expect("from_newick");
                assert_eq!(fast_gt.root, naive_gt.root);
                assert_eq!(fast_gt.nodes.len(), naive_gt.nodes.len());
                for idx in 0..fast_gt.nodes.len() {
                    assert_eq!(
                        fast_gt.nodes[idx].dist.to_bits(),
                        naive_gt.nodes[idx].dist.to_bits(),
                        "reroot dist mismatch at node {idx} (n={n})"
                    );
                    assert_eq!(fast_gt.nodes[idx].left, naive_gt.nodes[idx].left);
                    assert_eq!(fast_gt.nodes[idx].right, naive_gt.nodes[idx].right);
                    assert_eq!(fast_gt.nodes[idx].parent, naive_gt.nodes[idx].parent);
                }

                // Compare calc_similarities bit-for-bit
                let mut fast_sim = SymMatrix::new(n);
                fast_gt.calc_similarities(n, &mut fast_sim);
                let naive_sim = naive_calc_similarities(&fast_gt, n);
                for i in 1..=n {
                    for j in 1..=n {
                        assert_eq!(
                            fast_sim.get(i, j).to_bits(),
                            naive_sim.get(i, j).to_bits(),
                            "calc_similarities mismatch at ({i},{j}) n={n}"
                        );
                    }
                }
            }
        }
    }

    fn naive_generate_nj_tree(dist_mat: &mut SymMatrix, n: usize) -> PhyloTree {
        let mut tree = PhyloTree {
            n,
            left_child: vec![NjChild::Leaf(0); n.saturating_sub(2)],
            right_child: vec![NjChild::Leaf(0); n.saturating_sub(2)],
            root_children: [NjChild::Leaf(0); 3],
            left_branch: vec![0.0; n + 2],
            right_branch: vec![0.0; n + 2],
        };
        if n <= 2 {
            return tree;
        }
        let mut av = vec![0.0f64; n + 1];
        let mut last_node = vec![0usize; n + 1];
        let mut sum_cols = vec![0.0f64; n + 1];
        let mut sum_rows = vec![0.0f64; n + 1];
        let mut join = vec![0.0f64; n + 1];
        let mut prev = vec![0usize; n + 1];
        let mut next = vec![0usize; n + 1];
        next[0] = 1;
        for i in 1..=n {
            dist_mat.set(i, i, 0.0);
            prev[i] = i - 1;
            next[i] = if i < n { i + 1 } else { 0 };
        }
        let mut j_cur = next[0];
        while j_cur != 0 {
            let mut tmp = 0.0;
            let mut i_cur = next[0];
            while i_cur != 0 && i_cur < j_cur {
                tmp += dist_mat.get(i_cur, j_cur);
                i_cur = next[i_cur];
            }
            sum_rows[j_cur] = tmp;
            let mut tmp_c = 0.0;
            if i_cur == j_cur {
                i_cur = next[i_cur];
            }
            while i_cur != 0 {
                tmp_c += dist_mat.get(j_cur, i_cur);
                i_cur = next[i_cur];
            }
            sum_cols[j_cur] = tmp_c;
            j_cur = next[j_cur];
        }
        let mut fnseqs = n as f64;
        for nc in 1..=(n - 3) {
            let mut sumd = 0.0;
            let mut p = next[0];
            while p != 0 {
                sumd += sum_cols[p];
                p = next[p];
            }
            let fnseqs2 = fnseqs - 2.0;
            let mut tmin = 99999.0 * 2.0 * fnseqs2;
            let mut mini = 0usize;
            let mut minj = 0usize;
            let mut jj = if next[0] == 1 { next[1] } else { next[0] };
            while jj != 0 {
                let djq = sum_cols[jj] + sum_rows[jj];
                let mut ii = next[0];
                while ii != 0 && ii < jj {
                    let diq = sum_cols[ii] + sum_rows[ii];
                    let dij = dist_mat.get(ii, jj);
                    let total = fnseqs2 * dij + 2.0 * sumd - diq - djq;
                    if total < tmin {
                        tmin = total;
                        mini = ii;
                        minj = jj;
                    }
                    ii = next[ii];
                }
                jj = next[jj];
            }
            let dio_sum = sum_cols[mini] + sum_rows[mini];
            let djo_sum = sum_cols[minj] + sum_rows[minj];
            let mut dmin = dist_mat.get(mini, minj);
            let dio = (dio_sum - dmin) / fnseqs2;
            let djo = (djo_sum - dmin) / fnseqs2;
            let mut bi = (dmin + dio - djo) * 0.5;
            let mut bj = dmin - bi;
            bi -= av[mini];
            bj -= av[minj];
            if bi.abs() < 0.0001 {
                bi = 0.0;
            }
            if bj.abs() < 0.0001 {
                bj = 0.0;
            }
            tree.left_branch[nc] = bi;
            tree.right_branch[nc] = bj;
            tree.left_child[nc] = if last_node[mini] != 0 {
                NjChild::Internal(last_node[mini])
            } else {
                NjChild::Leaf(mini)
            };
            tree.right_child[nc] = if last_node[minj] != 0 {
                NjChild::Internal(last_node[minj])
            } else {
                NjChild::Leaf(minj)
            };
            last_node[mini] = nc;
            if dmin <= 0.0 {
                dmin = 0.000001;
            }
            av[mini] = dmin * 0.5;
            fnseqs -= 1.0;
            let pj = prev[minj];
            let nj = next[minj];
            next[pj] = nj;
            if nj != 0 {
                prev[nj] = pj;
            }
            prev[minj] = 0;
            next[minj] = 0;
            let mut cur = next[0];
            while cur != 0 {
                let mut tmp_di = 0.0;
                let mut tmp_dj = 0.0;
                if cur < minj {
                    tmp_dj = dist_mat.get(cur, minj);
                    sum_cols[cur] -= tmp_dj;
                } else if cur > minj {
                    tmp_dj = dist_mat.get(minj, cur);
                    sum_rows[cur] -= tmp_dj;
                }
                if cur < mini {
                    tmp_di = dist_mat.get(cur, mini);
                    sum_cols[cur] -= tmp_di;
                } else if cur > mini {
                    tmp_di = dist_mat.get(mini, cur);
                    sum_rows[cur] -= tmp_di;
                }
                join[cur] = (tmp_dj + tmp_di) * 0.5;
                cur = next[cur];
            }
            let mut cur = next[0];
            while cur != 0 {
                if cur < mini {
                    dist_mat.set(cur, mini, join[cur]);
                    sum_cols[cur] += join[cur];
                } else if cur > mini {
                    dist_mat.set(mini, cur, join[cur]);
                    sum_rows[cur] += join[cur];
                }
                cur = next[cur];
            }
            let mut da = 0.0;
            let mut cur = next[0];
            while cur != 0 && cur < mini {
                da += join[cur];
                cur = next[cur];
            }
            sum_rows[mini] = da;
            if cur == mini {
                cur = next[cur];
            }
            let mut da_c = 0.0;
            while cur != 0 {
                da_c += join[cur];
                cur = next[cur];
            }
            sum_cols[mini] = da_c;
            sum_cols[minj] = 0.0;
            sum_rows[minj] = 0.0;
            for j in 1..=n {
                dist_mat.set(minj, j, 0.0);
                join[j] = 0.0;
            }
        }
        let mut l = [0usize; 4];
        let mut nude = 1usize;
        let mut cur = next[0];
        while cur != 0 {
            l[nude] = cur;
            nude += 1;
            cur = next[cur];
        }
        let b1 = (dist_mat.get(l[1], l[2]) + dist_mat.get(l[1], l[3]) - dist_mat.get(l[2], l[3])) * 0.5;
        let b2 = dist_mat.get(l[1], l[2]) - b1;
        let b3 = dist_mat.get(l[1], l[3]) - b1;
        let mut branch = [0.0f64; 4];
        branch[1] = b1 - av[l[1]];
        branch[2] = b2 - av[l[2]];
        branch[3] = b3 - av[l[3]];
        for b in &mut branch[1..=3] {
            if b.abs() < 0.0001 {
                *b = 0.0;
            }
        }
        tree.left_branch[n - 2] = branch[1];
        tree.left_branch[n - 1] = branch[2];
        tree.left_branch[n] = branch[3];
        for i in 0..3 {
            let li = l[i + 1];
            tree.root_children[i] = if last_node[li] != 0 {
                NjChild::Internal(last_node[li])
            } else {
                NjChild::Leaf(li)
            };
        }
        tree
    }

    #[test]
    fn test_nj_block64_bnb_matches_naive_bit_exact() {
        for n in [3usize, 4, 17, 64, 65, 130, 200] {
            let aln = dummy_aln(n);
            for mode in 0..3 {
                let mut dm1 = SymMatrix::new(n);
                let mut st = 0x9e3779b97f4a7c15u64 ^ ((n as u64) << 8) ^ (mode as u64);
                for i in 1..=n {
                    for j in (i + 1)..=n {
                        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        let d = match mode {
                            0 => (((st >> 33) % 10000) as f64) / 10000.0,
                            1 => (((st >> 40) % 4) as f64) * 0.25, // heavy ties!
                            _ => 0.5, // all identical!
                        };
                        dm1.set(i, j, d);
                    }
                }
                let mut dm2 = dm1.clone();
                let fast = generate_nj_tree(&mut dm1, 1, n);
                let naive = naive_generate_nj_tree(&mut dm2, n);
                assert_eq!(fast.left_child, naive.left_child, "n={n} mode={mode}");
                assert_eq!(fast.right_child, naive.right_child, "n={n} mode={mode}");
                assert_eq!(fast.root_children, naive.root_children, "n={n} mode={mode}");
                for k in 0..fast.left_branch.len() {
                    assert_eq!(
                        fast.left_branch[k].to_bits(),
                        naive.left_branch[k].to_bits(),
                        "left_branch[{k}] n={n} mode={mode}"
                    );
                    assert_eq!(
                        fast.right_branch[k].to_bits(),
                        naive.right_branch[k].to_bits(),
                        "right_branch[{k}] n={n} mode={mode}"
                    );
                }
                let nw1 = format_phylip_tree_nj(&fast, &aln, &dm1, 1, n, None, &[], true);
                let nw2 = format_phylip_tree_nj(&naive, &aln, &dm2, 1, n, None, &[], true);
                assert_eq!(nw1, nw2, "newick n={n} mode={mode}");
            }
        }
    }
}
