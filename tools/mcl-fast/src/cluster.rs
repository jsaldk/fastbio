use crate::cli::{OverlapMode, SortMode};
use crate::matrix::CscMatrix;
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{self, BufWriter, Write};

struct Dsu {
    parent: Vec<usize>,
}

impl Dsu {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            if ra < rb {
                self.parent[rb] = ra;
            } else {
                self.parent[ra] = rb;
            }
        }
    }
}

/// Extract clusters from the converged column-stochastic MCL limit matrix.
pub fn extract_clusters(
    limit: &CscMatrix,
    orig: Option<&CscMatrix>,
    overlap: OverlapMode,
    force_connected: bool,
    sort_mode: SortMode,
) -> Vec<Vec<u32>> {
    let n = limit.n;
    if n == 0 {
        return Vec::new();
    }

    // Step 1: Identify column maxima and attractor nodes (nodes with significant diagonal entry).
    let mut col_max = vec![0.0f32; n];
    let mut is_attractor = vec![false; n];
    for j in 0..n {
        let (rows, vals) = limit.col(j);
        let mut mx = 0.0f32;
        for &v in vals {
            if v > mx {
                mx = v;
            }
        }
        col_max[j] = mx;
        if mx > 0.0 {
            if let Ok(pos) = rows.binary_search(&(j as u32)) {
                if vals[pos] >= mx * 0.5 {
                    is_attractor[j] = true;
                }
            }
        }
    }

    // Step 2: Merge mutually-connected attractors into attractor systems.
    let mut dsu = Dsu::new(n);
    for j in 0..n {
        if !is_attractor[j] {
            continue;
        }
        let thresh = col_max[j] * 0.5;
        let (rows, vals) = limit.col(j);
        for (&r, &v) in rows.iter().zip(vals.iter()) {
            let ru = r as usize;
            if is_attractor[ru] && v >= thresh {
                dsu.union(j, ru);
            }
        }
    }

    // Assign compact system IDs to attractor roots in ascending root order.
    let mut root_to_sys: HashMap<usize, usize> = HashMap::new();
    let mut sys_count = 0usize;
    for (i, &attr) in is_attractor.iter().enumerate() {
        if attr {
            let r = dsu.find(i);
            if let std::collections::hash_map::Entry::Vacant(e) = root_to_sys.entry(r) {
                e.insert(sys_count);
                sys_count += 1;
            }
        }
    }

    // Step 3: Assign every node j to its reached attractor system(s).
    let mut clusters: Vec<Vec<u32>> = vec![Vec::new(); sys_count];
    let mut split_map: HashMap<Vec<usize>, Vec<u32>> = HashMap::new();
    let mut orphan_clusters: Vec<Vec<u32>> = Vec::new();

    // Small reusable buffer for per-column system mass aggregation.
    let mut sys_mass: Vec<(usize, f64)> = Vec::with_capacity(8);

    for (j, &mx) in col_max.iter().enumerate() {
        let (rows, vals) = limit.col(j);
        if rows.is_empty() || mx <= 0.0 {
            orphan_clusters.push(vec![j as u32]);
            continue;
        }

        sys_mass.clear();
        let entry_thresh = mx * 0.5;
        for (&r, &v) in rows.iter().zip(vals.iter()) {
            if v < entry_thresh {
                continue;
            }
            let ru = r as usize;
            if is_attractor[ru] {
                let sys = root_to_sys[&dsu.find(ru)];
                if let Some(slot) = sys_mass.iter_mut().find(|x| x.0 == sys) {
                    slot.1 += v as f64;
                } else {
                    sys_mass.push((sys, v as f64));
                }
            }
        }

        // Fallback if column had no marked attractor (e.g. truncated early): follow strongest row.
        if sys_mass.is_empty() {
            let mut best_r = rows[0] as usize;
            let mut best_v = vals[0];
            for (&r, &v) in rows.iter().zip(vals.iter()) {
                if v > best_v {
                    best_v = v;
                    best_r = r as usize;
                }
            }
            // Follow pointer chain at most 16 hops to reach an attractor.
            let mut cur = best_r;
            let mut found = None;
            for _ in 0..16 {
                if is_attractor[cur] {
                    found = Some(root_to_sys[&dsu.find(cur)]);
                    break;
                }
                let (cr, cv) = limit.col(cur);
                if cr.is_empty() {
                    break;
                }
                let mut br = cr[0] as usize;
                let mut bv = cv[0];
                for (&r, &v) in cr.iter().zip(cv.iter()) {
                    if v > bv {
                        bv = v;
                        br = r as usize;
                    }
                }
                if br == cur {
                    break;
                }
                cur = br;
            }
            if let Some(sys) = found {
                sys_mass.push((sys, 1.0));
            } else {
                orphan_clusters.push(vec![j as u32]);
                continue;
            }
        }

        if sys_mass.len() == 1 {
            clusters[sys_mass[0].0].push(j as u32);
        } else {
            // Multiple attractor systems reached: check whether genuinely tied within tolerance.
            let mut best_m = 0.0f64;
            for &(_, mass) in &sys_mass {
                if mass > best_m {
                    best_m = mass;
                }
            }
            let tied: Vec<usize> = sys_mass
                .iter()
                .filter(|&&(_, mass)| mass >= best_m * 0.999)
                .map(|&(s, _)| s)
                .collect();
            if tied.len() == 1 {
                clusters[tied[0]].push(j as u32);
            } else {
                match overlap {
                    OverlapMode::Cut => {
                        // Deterministic tie-break: highest mass, then smallest system id.
                        let best_sys = sys_mass
                            .iter()
                            .copied()
                            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                            .unwrap()
                            .0;
                        clusters[best_sys].push(j as u32);
                    }
                    OverlapMode::Keep => {
                        for s in tied {
                            clusters[s].push(j as u32);
                        }
                    }
                    OverlapMode::Split => {
                        let mut key = tied;
                        key.sort_unstable();
                        split_map.entry(key).or_default().push(j as u32);
                    }
                }
            }
        }
    }

    let mut result: Vec<Vec<u32>> = clusters
        .into_iter()
        .filter(|c| !c.is_empty())
        .collect();
    result.extend(split_map.into_values());
    result.extend(orphan_clusters);

    if force_connected {
        if let Some(orig_mat) = orig {
            result = enforce_connected(result, orig_mat);
        }
    }

    for c in &mut result {
        c.sort_unstable();
    }

    match sort_mode {
        SortMode::Size => {
            result.sort_unstable_by(|a, b| b.len().cmp(&a.len()).then_with(|| a[0].cmp(&b[0])));
        }
        SortMode::RevSize => {
            result.sort_unstable_by(|a, b| a.len().cmp(&b.len()).then_with(|| a[0].cmp(&b[0])));
        }
        SortMode::Lex => {
            result.sort_unstable();
        }
        SortMode::None => {}
    }

    result
}

fn enforce_connected(clusters: Vec<Vec<u32>>, orig: &CscMatrix) -> Vec<Vec<u32>> {
    let n = orig.n;
    let mut member_tag = vec![0u32; n];
    let mut visited_tag = vec![0u32; n];
    let mut tag = 0u32;
    let mut queue = VecDeque::new();
    let mut out = Vec::with_capacity(clusters.len());

    for c in clusters {
        if c.len() <= 1 {
            out.push(c);
            continue;
        }
        tag = tag.wrapping_add(1);
        if tag == 0 {
            member_tag.fill(0);
            visited_tag.fill(0);
            tag = 1;
        }
        for &u in &c {
            member_tag[u as usize] = tag;
        }
        for &start in &c {
            if visited_tag[start as usize] == tag {
                continue;
            }
            let mut comp = Vec::new();
            visited_tag[start as usize] = tag;
            queue.push_back(start);
            while let Some(u) = queue.pop_front() {
                comp.push(u);
                let (nbrs, _) = orig.col(u as usize);
                for &v in nbrs {
                    let vu = v as usize;
                    if member_tag[vu] == tag && visited_tag[vu] != tag {
                        visited_tag[vu] = tag;
                        queue.push_back(v);
                    }
                }
            }
            out.push(comp);
        }
    }
    out
}

pub fn write_clusters(
    out_path: &str,
    clusters: &[Vec<u32>],
    labels: Option<&[String]>,
    n_nodes: usize,
) -> io::Result<()> {
    if out_path == "-" {
        let stdout = io::stdout();
        let mut w = BufWriter::with_capacity(1 << 20, stdout.lock());
        write_clusters_to(&mut w, clusters, labels, n_nodes)?;
        w.flush()
    } else {
        let file = File::create(out_path)?;
        let mut w = BufWriter::with_capacity(1 << 20, file);
        write_clusters_to(&mut w, clusters, labels, n_nodes)?;
        w.flush()
    }
}

#[inline]
fn write_u32_ascii<W: Write>(w: &mut W, mut v: u32) -> io::Result<()> {
    let mut buf = [0u8; 10];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    w.write_all(&buf[i..])
}

fn write_clusters_to<W: Write>(
    w: &mut W,
    clusters: &[Vec<u32>],
    labels: Option<&[String]>,
    n_nodes: usize,
) -> io::Result<()> {
    if let Some(lbls) = labels {
        for c in clusters {
            for (i, &u) in c.iter().enumerate() {
                if i > 0 {
                    w.write_all(b"\t")?;
                }
                w.write_all(lbls[u as usize].as_bytes())?;
            }
            w.write_all(b"\n")?;
        }
    } else {
        // Native MCL matrix output format.
        writeln!(w, "(mclheader")?;
        writeln!(w, "mcltype matrix")?;
        writeln!(w, "dimensions {}x{}", n_nodes, clusters.len())?;
        writeln!(w, ")")?;
        writeln!(w, "(mclmatrix")?;
        writeln!(w, "begin")?;
        for (cid, c) in clusters.iter().enumerate() {
            write_u32_ascii(w, cid as u32)?;
            for &u in c {
                w.write_all(b" ")?;
                write_u32_ascii(w, u)?;
            }
            w.write_all(b" $\n")?;
        }
        writeln!(w, ")")?;
    }
    Ok(())
}
