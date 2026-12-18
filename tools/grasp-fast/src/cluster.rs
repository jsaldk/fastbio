use crate::graph::AtomMeta;
use std::collections::BTreeSet;

#[derive(Clone, Debug)]
pub struct Pocket {
    pub rank: usize,
    pub name: String,
    pub score: f64,
    pub probability: f64,
    pub max_atom_probability: f64,
    pub surf_atoms: usize,
    pub center: [f64; 3],
    pub residue_keys: Vec<String>,
}

/// Exact UPGMA (`AgglomerativeClustering(n_clusters=None, distance_threshold=15.0, linkage='average')`)
/// matching upstream GrASP `site_metrics.py` & PocketAtlas `cluster_grasp_surface_atoms`.
pub fn cluster_agglomerative(
    coords: &[[f32; 3]],
    probs: &[f32],
    surf_mask: &[bool],
    meta: &[AtomMeta],
    prob_threshold: f32,
    distance_threshold: f64,
) -> Vec<Pocket> {
    let mut sel: Vec<usize> = Vec::new();
    for i in 0..coords.len() {
        if surf_mask[i] && probs[i] > prob_threshold {
            sel.push(i);
        }
    }
    let m = sel.len();
    if m == 0 {
        return Vec::new();
    }

    // Active clusters: each stores member indices into `sel`
    let mut clusters: Vec<Vec<usize>> = (0..m).map(|k| vec![k]).collect();
    let mut active = vec![true; m];

    // Pairwise Euclidean distance matrix between clusters (average linkage)
    let mut dist = vec![0.0f64; m * m];
    for a in 0..m {
        let ca = coords[sel[a]];
        for b in (a + 1)..m {
            let cb = coords[sel[b]];
            let dx = (ca[0] - cb[0]) as f64;
            let dy = (ca[1] - cb[1]) as f64;
            let dz = (ca[2] - cb[2]) as f64;
            let d = (dx * dx + dy * dy + dz * dz).sqrt();
            dist[a * m + b] = d;
            dist[b * m + a] = d;
        }
    }

    // UPGMA merge loop
    loop {
        let mut best_d = f64::INFINITY;
        let mut best_a = 0usize;
        let mut best_b = 0usize;
        for a in 0..m {
            if !active[a] {
                continue;
            }
            for b in (a + 1)..m {
                if !active[b] {
                    continue;
                }
                let d = dist[a * m + b];
                if d < best_d {
                    best_d = d;
                    best_a = a;
                    best_b = b;
                }
            }
        }
        if best_d >= distance_threshold {
            break;
        }
        // Merge best_b into best_a using exact UPGMA size-weighted average update
        let na = clusters[best_a].len() as f64;
        let nb = clusters[best_b].len() as f64;
        let n_ab = na + nb;
        for c in 0..m {
            if !active[c] || c == best_a || c == best_b {
                continue;
            }
            let d_new = (na * dist[best_a * m + c] + nb * dist[best_b * m + c]) / n_ab;
            dist[best_a * m + c] = d_new;
            dist[c * m + best_a] = d_new;
        }
        let mut moved = std::mem::take(&mut clusters[best_b]);
        clusters[best_a].append(&mut moved);
        active[best_b] = false;
    }

    let mut groups: Vec<Vec<usize>> = Vec::new();
    for a in 0..m {
        if active[a] {
            groups.push(clusters[a].iter().map(|&k| sel[k]).collect());
        }
    }

    // Rank by descending sum(p^2), tie-break by smallest atom index
    groups.sort_by(|g1, g2| {
        let s1: f64 = g1.iter().map(|&i| (probs[i] as f64).powi(2)).sum();
        let s2: f64 = g2.iter().map(|&i| (probs[i] as f64).powi(2)).sum();
        s2.partial_cmp(&s1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| g1.iter().min().cmp(&g2.iter().min()))
    });

    let mut pockets = Vec::with_capacity(groups.len());
    for (idx, g) in groups.into_iter().enumerate() {
        let mut sq_sum = 0.0f64;
        let mut p_sum = 0.0f64;
        let mut p_max = 0.0f64;
        let mut cx = 0.0f64;
        let mut cy = 0.0f64;
        let mut cz = 0.0f64;
        let mut rset: BTreeSet<String> = BTreeSet::new();

        for &i in &g {
            let p = probs[i] as f64;
            sq_sum += p * p;
            p_sum += p;
            if p > p_max {
                p_max = p;
            }
            cx += coords[i][0] as f64;
            cy += coords[i][1] as f64;
            cz += coords[i][2] as f64;
            if i < meta.len() {
                let am = &meta[i];
                let ic = if am.icode == ' ' {
                    String::new()
                } else {
                    am.icode.to_string()
                };
                rset.insert(format!("{}:{}{}", am.chain, am.resseq, ic));
            }
        }
        let cnt = g.len() as f64;
        let rank = idx + 1;
        pockets.push(Pocket {
            rank,
            name: format!("grasp_pocket{rank}"),
            score: sq_sum,
            probability: p_sum / cnt,
            max_atom_probability: p_max,
            surf_atoms: g.len(),
            center: [cx / cnt, cy / cnt, cz / cnt],
            residue_keys: rset.into_iter().collect(),
        });
    }
    pockets
}
