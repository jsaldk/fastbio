//! Exact port of MUSCLE 5.3 `UPGMA5::FixEADistMx` + `UPGMA5::Run(LINKAGE_Biased)`.

use crate::tree::Tree;

#[inline]
pub fn tri_sub(i: usize, j: usize) -> usize {
    if i >= j {
        j + (i * (i - 1)) / 2
    } else {
        i + (j * (j - 1)) / 2
    }
}

/// Build the MUSCLE 5.3 biased-UPGMA guide tree from a lower-triangular EA
/// similarity vector indexed by `tri_sub(i, j)` (values in [0, 1]), converted
/// to distances in place.
pub fn build_upgma5_biased(labels: &[String], mut dist: Vec<f32>) -> Tree {
    let n = labels.len();
    assert!(n >= 2);
    let tri_size = (n * (n - 1)) / 2;
    assert_eq!(dist.len(), tri_size);
    let internal_count = n - 1;

    let mut node_index: Vec<u32> = (0..n as u32).collect();
    let mut nearest = vec![u32::MAX; n];
    let mut min_dist = vec![f32::MAX; n];

    let mut left = vec![u32::MAX; internal_count];
    let mut right = vec![u32::MAX; internal_count];
    let mut height = vec![f32::MAX; internal_count];
    let mut left_len = vec![f32::MAX; internal_count];
    let mut right_len = vec![f32::MAX; internal_count];

    // FixEADistMx: d = 1 - ea, then clamp < 0 to 0 in Run
    for i in 1..n {
        let mut base = tri_sub(i, 0);
        for j in 0..i {
            let mut d = 1.0f32 - dist[base];
            if d < 0.0 {
                d = 0.0;
            }
            dist[base] = d;
            base += 1;
            if d < min_dist[i] {
                min_dist[i] = d;
                nearest[i] = j as u32;
            }
            if d < min_dist[j] {
                min_dist[j] = d;
                nearest[j] = i as u32;
            }
        }
    }

    for k in 0..internal_count {
        let mut lmin = usize::MAX;
        let mut rmin = usize::MAX;
        let mut dt_min = f32::MAX;
        for j in 0..n {
            if node_index[j] == u32::MAX {
                continue;
            }
            let d = min_dist[j];
            if d < dt_min {
                dt_min = d;
                lmin = j;
                rmin = nearest[j] as usize;
            }
        }

        let mut new_min = f32::MAX;
        let mut new_nn = u32::MAX;
        for j in 0..n {
            if j == lmin || j == rmin || node_index[j] == u32::MAX {
                continue;
            }
            let vl = tri_sub(lmin, j);
            let vr = tri_sub(rmin, j);
            let dl = dist[vl];
            let dr = dist[vr];
            // Upstream GCC -ffast-math -march=native compiles:
            //   0.1f * ((dL + dR) / 2) + 0.9f * min(dL, dR)
            // as fmaf(dL + dR, 0.05f, 0.9f * min(dL, dR)).
            let mn = if dl < dr { dl } else { dr };
            let new_d = (dl + dr).mul_add(0.05f32, 0.9f32 * mn);

            if nearest[j] == rmin as u32 {
                nearest[j] = lmin as u32;
            }
            dist[vl] = new_d;
            if new_d < new_min {
                new_min = new_d;
                new_nn = j as u32;
            }
        }

        let v = tri_sub(lmin, rmin);
        let dlr = dist[v];
        let h_new = dlr * 0.5f32;
        let u_left = node_index[lmin];
        let u_right = node_index[rmin];
        let h_left = if (u_left as usize) < n { 0.0 } else { height[(u_left as usize) - n] };
        let h_right = if (u_right as usize) < n { 0.0 } else { height[(u_right as usize) - n] };

        left[k] = u_left;
        right[k] = u_right;
        left_len[k] = h_new - h_left;
        right_len[k] = h_new - h_right;
        height[k] = h_new;

        node_index[lmin] = (n + k) as u32;
        nearest[lmin] = new_nn;
        min_dist[lmin] = new_min;
        node_index[rmin] = u32::MAX;
    }

    let ids: Vec<u32> = (0..n as u32).collect();
    let root = (n - 2) as u32;
    Tree::from_upgma(n, root, &left, &right, &left_len, &right_len, &ids, labels)
}
