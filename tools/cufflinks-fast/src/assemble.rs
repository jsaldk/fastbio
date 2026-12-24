// Bundle grouping + splice-chain overlap DAG + minimum path cover (Kuhn matching)
// for de novo and reference-guided isoform assembly.

use std::collections::HashMap;

use crate::gtf::RefTranscript;
use crate::sam_bam::{read_introns, AlignmentStore};

#[derive(Clone, Debug)]
pub struct AssembledTranscript {
    #[allow(dead_code)]
    pub chrom_id: u32,
    pub chrom: String,
    pub strand: char,
    pub gene_id: String,
    pub transcript_id: String,
    pub exons: Vec<(u32, u32)>,
}

#[derive(Clone, Debug)]
pub struct Locus {
    #[allow(dead_code)]
    pub chrom_id: u32,
    pub start: u32,
    pub end: u32,
    pub aln_range: (usize, usize),
    pub transcripts: Vec<AssembledTranscript>,
}

pub struct AssemblyConfig<'a> {
    pub label: &'a str,
    pub overlap_radius: u32,
    pub min_frags_per_transfrag: u32,
    #[allow(dead_code)]
    pub min_isoform_frac: f64,
    #[allow(dead_code)]
    pub pre_mrna_frac: f64,
    pub max_bundle_length: u32,
    pub max_bundle_frags: usize,
}

/// Group sorted alignments into connected genomic bundles.
pub fn build_bundles(
    store: &AlignmentStore,
    overlap_radius: u32,
    max_bundle_length: u32,
) -> Vec<(u32, u32, u32, usize, usize)> {
    let mut bundles = Vec::new();
    let alns = &store.alignments;
    if alns.is_empty() {
        return bundles;
    }

    let mut cur_chr = alns[0].chrom_id;
    let mut cur_start = alns[0].start;
    let mut cur_end = alns[0].end;
    let mut beg = 0usize;

    for (i, a) in alns.iter().enumerate().skip(1) {
        let same_chr = a.chrom_id == cur_chr;
        let overlaps = a.start <= cur_end.saturating_add(overlap_radius);
        let within_max = a.end.saturating_sub(cur_start) <= max_bundle_length;
        if same_chr && overlaps && within_max {
            if a.end > cur_end {
                cur_end = a.end;
            }
        } else {
            bundles.push((cur_chr, cur_start, cur_end, beg, i));
            cur_chr = a.chrom_id;
            cur_start = a.start;
            cur_end = a.end;
            beg = i;
        }
    }
    bundles.push((cur_chr, cur_start, cur_end, beg, alns.len()));
    bundles
}

/// Build loci for `-G/--GTF` reference quantification mode.
pub fn build_ref_loci(
    store: &AlignmentStore,
    refs: &[RefTranscript],
    overlap_radius: u32,
) -> Vec<Locus> {
    // Group reference transcripts by chrom into connected gene-like loci.
    let mut by_chrom: HashMap<&str, Vec<&RefTranscript>> = HashMap::new();
    for tx in refs {
        by_chrom.entry(tx.chrom.as_str()).or_default().push(tx);
    }

    // Build chrom -> alignment slice index for fast binary-search overlap.
    let mut chr_aln_range: HashMap<u32, (usize, usize)> = HashMap::new();
    let mut i = 0usize;
    while i < store.alignments.len() {
        let cid = store.alignments[i].chrom_id;
        let mut j = i + 1;
        while j < store.alignments.len() && store.alignments[j].chrom_id == cid {
            j += 1;
        }
        chr_aln_range.insert(cid, (i, j));
        i = j;
    }

    let mut loci = Vec::new();
    for (chrom_id, chrom_name) in store.chrom_names.iter().enumerate() {
        let cid = chrom_id as u32;
        let mut txs = match by_chrom.remove(chrom_name.as_str()) {
            Some(v) => v,
            None => continue,
        };
        txs.sort_by(|a, b| {
            a.span()
                .0
                .cmp(&b.span().0)
                .then_with(|| a.span().1.cmp(&b.span().1))
                .then_with(|| a.transcript_id.cmp(&b.transcript_id))
        });

        let (chr_beg, chr_end) = chr_aln_range.get(&cid).copied().unwrap_or((0, 0));
        let mut grp_beg = 0usize;
        let mut cur_s = txs[0].span().0;
        let mut cur_e = txs[0].span().1;

        let mut flush = |g_start: u32, g_end: u32, slice: &[&RefTranscript]| {
            let sub = &store.alignments[chr_beg..chr_end];
            // Find alignments overlapping [g_start, g_end].
            let lo = sub.partition_point(|a| a.end <= g_start);
            let mut hi = lo;
            while hi < sub.len() && sub[hi].start < g_end {
                hi += 1;
            }
            let transcripts = slice
                .iter()
                .map(|r| AssembledTranscript {
                    chrom_id: cid,
                    chrom: r.chrom.clone(),
                    strand: r.strand,
                    gene_id: r.gene_id.clone(),
                    transcript_id: r.transcript_id.clone(),
                    exons: r.exons.clone(),
                })
                .collect();
            loci.push(Locus {
                chrom_id: cid,
                start: g_start,
                end: g_end,
                aln_range: (chr_beg + lo, chr_beg + hi),
                transcripts,
            });
        };

        for idx in 1..txs.len() {
            let (s, e) = txs[idx].span();
            if s <= cur_e.saturating_add(overlap_radius) {
                if e > cur_e {
                    cur_e = e;
                }
            } else {
                flush(cur_s, cur_e, &txs[grp_beg..idx]);
                grp_beg = idx;
                cur_s = s;
                cur_e = e;
            }
        }
        flush(cur_s, cur_e, &txs[grp_beg..]);
    }

    loci.sort_by(|a, b| {
        a.chrom_id
            .cmp(&b.chrom_id)
            .then_with(|| a.start.cmp(&b.start))
            .then_with(|| a.end.cmp(&b.end))
    });
    loci
}

#[derive(Clone, Debug)]
struct SpliceNode {
    introns: Vec<(u32, u32)>,
    start: u32,
    end: u32,
    support: u32,
}

fn is_covered(intervals: &[(u32, u32)], start: u32, end: u32) -> bool {
    if start >= end {
        return true;
    }
    let mut cur = start;
    for &(s, e) in intervals {
        if e <= cur {
            continue;
        }
        if s > cur {
            return false;
        }
        if e >= end {
            return true;
        }
        cur = e;
    }
    false
}

/// Check if two intron chains are splice-compatible across their overlapping genomic region,
/// and whether `a` strictly precedes/extends upstream relative to `b`.
fn can_chain(a: &SpliceNode, b: &SpliceNode, covered: &[(u32, u32)]) -> bool {
    if a.start > b.start || a.end >= b.end {
        return false;
    }
    if a.start == b.start && a.introns.len() >= b.introns.len() {
        return false;
    }
    // Check overlap of introns: every intron of `a` lying inside [b.first_start, b.last_end]
    // must appear in `b.introns`, and vice versa.
    let ov_start = a.introns[0].0.max(b.introns[0].0);
    let ov_end = a.introns.last().unwrap().1.min(b.introns.last().unwrap().1);
    if ov_start >= ov_end {
        // Adjacent non-overlapping chains link when the intervening exon is continuously covered.
        let last_a = a.introns.last().unwrap().1;
        let first_b = b.introns[0].0;
        if last_a <= first_b {
            return a.end >= b.start || is_covered(covered, a.end, b.start);
        }
        return false;
    }

    // Require at least one shared intron for strong chaining compatibility.
    let mut shared = 0usize;
    for ia in &a.introns {
        if ia.1 >= ov_start && ia.0 <= ov_end {
            if b.introns.contains(ia) {
                shared += 1;
            } else {
                return false;
            }
        }
    }
    for ib in &b.introns {
        if ib.1 >= ov_start && ib.0 <= ov_end && !a.introns.contains(ib) {
            return false;
        }
    }
    shared > 0
}

/// Minimum path cover of a DAG using Kuhn's bipartite matching algorithm,
/// followed by maximal compatible upstream/downstream extension through shared junctions
/// so sibling isoforms sharing a common 3'/5' suffix are not truncated.
fn min_path_cover(nodes: &[SpliceNode], covered: &[(u32, u32)]) -> Vec<Vec<usize>> {
    let n = nodes.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![vec![0]];
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut rev_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        for j in 0..n {
            if i != j && can_chain(&nodes[i], &nodes[j], covered) {
                adj[i].push(j);
                rev_adj[j].push(i);
            }
        }
    }

    // Match right vertex v -> left vertex u
    let mut match_r: Vec<Option<usize>> = vec![None; n];
    let mut match_l: Vec<Option<usize>> = vec![None; n];

    fn try_kuhn(
        u: usize,
        adj: &[Vec<usize>],
        visited: &mut [bool],
        match_r: &mut [Option<usize>],
    ) -> bool {
        for &v in &adj[u] {
            if visited[v] {
                continue;
            }
            visited[v] = true;
            if match_r[v].is_none() || try_kuhn(match_r[v].unwrap(), adj, visited, match_r) {
                match_r[v] = Some(u);
                return true;
            }
        }
        false
    }

    let mut visited = vec![false; n];
    for u in 0..n {
        visited.fill(false);
        try_kuhn(u, &adj, &mut visited, &mut match_r);
    }
    for (v, mu) in match_r.iter().enumerate() {
        if let Some(u) = *mu {
            match_l[u] = Some(v);
        }
    }

    // Reconstruct directed paths from every vertex with no matched predecessor.
    let mut raw_paths = Vec::new();
    for start in 0..n {
        if match_r[start].is_none() {
            let mut path = Vec::new();
            let mut cur = Some(start);
            while let Some(u) = cur {
                path.push(u);
                cur = match_l[u];
            }
            raw_paths.push(path);
        }
    }

    // Helper: check if candidate node's introns are compatible with all introns currently in path.
    fn compat_with_chain(chain: &[(u32, u32)], cand: &SpliceNode) -> bool {
        if chain.is_empty() {
            return true;
        }
        let ov_s = chain[0].0.max(cand.introns[0].0);
        let ov_e = chain.last().unwrap().1.min(cand.introns.last().unwrap().1);
        if ov_s >= ov_e {
            return true;
        }
        for ia in chain {
            if ia.1 >= ov_s && ia.0 <= ov_e && !cand.introns.contains(ia) {
                return false;
            }
        }
        for ib in &cand.introns {
            if ib.1 >= ov_s && ib.0 <= ov_e && !chain.contains(ib) {
                return false;
            }
        }
        true
    }

    // Extend each path maximally downstream and upstream through compatible shared nodes.
    let mut paths = Vec::with_capacity(raw_paths.len());
    for mut path in raw_paths {
        let mut chain: Vec<(u32, u32)> = Vec::new();
        for &ni in &path {
            for &intr in &nodes[ni].introns {
                if !chain.contains(&intr) {
                    chain.push(intr);
                }
            }
        }
        chain.sort_unstable();

        // Downstream extension
        loop {
            let last = *path.last().unwrap();
            let best = adj[last]
                .iter()
                .copied()
                .filter(|&nxt| !path.contains(&nxt) && compat_with_chain(&chain, &nodes[nxt]))
                .max_by_key(|&nxt| (nodes[nxt].introns.len(), nodes[nxt].support));
            if let Some(nxt) = best {
                path.push(nxt);
                for &intr in &nodes[nxt].introns {
                    if !chain.contains(&intr) {
                        chain.push(intr);
                    }
                }
                chain.sort_unstable();
            } else {
                break;
            }
        }

        // Upstream extension
        loop {
            let first = path[0];
            let best = rev_adj[first]
                .iter()
                .copied()
                .filter(|&prv| !path.contains(&prv) && compat_with_chain(&chain, &nodes[prv]))
                .max_by_key(|&prv| (nodes[prv].introns.len(), nodes[prv].support));
            if let Some(prv) = best {
                path.insert(0, prv);
                for &intr in &nodes[prv].introns {
                    if !chain.contains(&intr) {
                        chain.push(intr);
                    }
                }
                chain.sort_unstable();
            } else {
                break;
            }
        }

        paths.push(path);
    }

    // Remove paths whose intron chain is a strict contiguous sub-chain of another longer path.
    let chains: Vec<Vec<(u32, u32)>> = paths
        .iter()
        .map(|p| {
            let mut c = Vec::new();
            for &ni in p {
                for &intr in &nodes[ni].introns {
                    if !c.contains(&intr) {
                        c.push(intr);
                    }
                }
            }
            c.sort_unstable();
            c
        })
        .collect();

    let mut keep = vec![true; paths.len()];
    for i in 0..paths.len() {
        if chains[i].is_empty() {
            continue;
        }
        for j in 0..paths.len() {
            if i == j || chains[j].len() <= chains[i].len() {
                continue;
            }
            // Check if chains[i] is an exact subset of chains[j] AND all introns of chains[j]
            // overlapping [chains[i].first, chains[i].last] equal chains[i].
            if chains[i].iter().all(|x| chains[j].contains(x)) {
                let s = chains[i][0].0;
                let e = chains[i].last().unwrap().1;
                let same_inside = chains[j]
                    .iter()
                    .filter(|x| x.1 >= s && x.0 <= e)
                    .all(|x| chains[i].contains(x));
                if same_inside {
                    keep[i] = false;
                    break;
                }
            }
        }
    }

    paths
        .into_iter()
        .zip(keep)
        .filter_map(|(p, k)| if k { Some(p) } else { None })
        .collect()
}

fn exons_from_introns(start: u32, end: u32, introns: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let mut exons = Vec::with_capacity(introns.len() + 1);
    let mut cur = start;
    for &(is, ie) in introns {
        if is > cur {
            exons.push((cur, is));
        }
        if ie > cur {
            cur = ie;
        }
    }
    if end > cur {
        exons.push((cur, end));
    }
    exons
}

/// Assemble transcripts inside a single bundle (de novo or reference-guided).
pub fn assemble_loci(
    store: &AlignmentStore,
    guide_refs: Option<&[RefTranscript]>,
    cfg: &AssemblyConfig<'_>,
) -> Vec<Locus> {
    let bundles = build_bundles(store, cfg.overlap_radius, cfg.max_bundle_length);
    let mut guide_by_chrom: HashMap<&str, Vec<&RefTranscript>> = HashMap::new();
    if let Some(refs) = guide_refs {
        for r in refs {
            guide_by_chrom.entry(r.chrom.as_str()).or_default().push(r);
        }
    }

    let mut loci = Vec::new();
    let mut gene_counter = 1u64;

    for (cid, b_start, b_end, a_beg, a_end) in bundles {
        let chrom = &store.chrom_names[cid as usize];
        let slice = &store.alignments[a_beg..a_end];
        if slice.is_empty() || slice.len() > cfg.max_bundle_frags {
            continue;
        }

        // Split bundle reads by strand (1='+', 2='-', 0='.').
        let mut has_plus = false;
        let mut has_minus = false;
        for a in slice {
            if a.strand == 1 {
                has_plus = true;
            } else if a.strand == 2 {
                has_minus = true;
            }
        }
        let strands: Vec<u8> = if has_plus && has_minus {
            vec![1, 2]
        } else if has_plus {
            vec![1]
        } else if has_minus {
            vec![2]
        } else {
            vec![0]
        };

        let mut locus_txs: Vec<AssembledTranscript> = Vec::new();
        let gid = format!("{}.{}", cfg.label, gene_counter);
        let mut tx_idx = 1u32;

        // Seed with guide reference transcripts if provided (-g/--GTF-guide).
        let mut seen_chains: HashMap<Vec<(u32, u32)>, ()> = HashMap::new();
        if let Some(glist) = guide_by_chrom.get(chrom.as_str()) {
            for r in glist {
                let (rs, re) = r.span();
                if rs < b_end && re > b_start {
                    let chain = r.introns();
                    seen_chains.insert(chain, ());
                    locus_txs.push(AssembledTranscript {
                        chrom_id: cid,
                        chrom: chrom.clone(),
                        strand: r.strand,
                        gene_id: gid.clone(),
                        transcript_id: format!("{gid}.{tx_idx}"),
                        exons: r.exons.clone(),
                    });
                    tx_idx += 1;
                }
            }
        }

        for st in strands {
            let strand_char = match st {
                1 => '+',
                2 => '-',
                _ => '.',
            };

            // Group spliced reads by exact intron chain.
            let mut chain_map: HashMap<Vec<(u32, u32)>, (u32, u32, u32)> = HashMap::new();
            let mut unspliced_count = 0u32;
            let mut unspliced_min = u32::MAX;
            let mut unspliced_max = 0u32;

            for a in slice {
                if st != 0 && a.strand != 0 && a.strand != st {
                    continue;
                }
                let ex = store.aln_exons(a);
                if ex.len() >= 2 {
                    let introns = read_introns(ex);
                    let entry = chain_map
                        .entry(introns)
                        .or_insert((a.start, a.end, 0));
                    if a.start < entry.0 {
                        entry.0 = a.start;
                    }
                    if a.end > entry.1 {
                        entry.1 = a.end;
                    }
                    entry.2 += 1;
                } else {
                    unspliced_count += 1;
                    if a.start < unspliced_min {
                        unspliced_min = a.start;
                    }
                    if a.end > unspliced_max {
                        unspliced_max = a.end;
                    }
                }
            }

            if !chain_map.is_empty() {
                // Keep splice chains with minimum support (at least 1 for short/sparse or max(1, min_frags/5)).
                let min_chain_sup = (cfg.min_frags_per_transfrag / 5).max(1);
                let mut nodes: Vec<SpliceNode> = chain_map
                    .into_iter()
                    .filter(|(_, (_, _, sup))| *sup >= min_chain_sup)
                    .map(|(introns, (start, end, support))| SpliceNode {
                        introns,
                        start,
                        end,
                        support,
                    })
                    .collect();

                nodes.sort_by(|a, b| {
                    a.start
                        .cmp(&b.start)
                        .then_with(|| a.end.cmp(&b.end))
                        .then_with(|| a.introns.cmp(&b.introns))
                });

                // Build merged exonic coverage intervals on this strand to bridge adjacent junctions.
                let mut raw_cov: Vec<(u32, u32)> = Vec::new();
                for a in slice {
                    if st != 0 && a.strand != 0 && a.strand != st {
                        continue;
                    }
                    raw_cov.extend_from_slice(store.aln_exons(a));
                }
                raw_cov.sort_unstable();
                let mut covered: Vec<(u32, u32)> = Vec::with_capacity(raw_cov.len() / 2 + 1);
                for (s, e) in raw_cov {
                    if let Some(last) = covered.last_mut() {
                        if s <= last.1 {
                            if e > last.1 {
                                last.1 = e;
                            }
                            continue;
                        }
                    }
                    covered.push((s, e));
                }

                // Extend terminal exon boundaries using overlapping unspliced reads.
                if unspliced_count > 0 {
                    for a in slice {
                        if st != 0 && a.strand != 0 && a.strand != st {
                            continue;
                        }
                        if a.exon_len == 1 {
                            for node in &mut nodes {
                                let first_intron_s = node.introns[0].0;
                                let last_intron_e = node.introns.last().unwrap().1;
                                if a.start < node.start && a.end > node.start && a.end <= first_intron_s {
                                    node.start = a.start;
                                }
                                if a.end > node.end && a.start < node.end && a.start >= last_intron_e {
                                    node.end = a.end;
                                }
                            }
                        }
                    }
                }

                // Run minimum path cover via Kuhn bipartite matching.
                let paths = min_path_cover(&nodes, &covered);
                for path in paths {
                    let mut introns: Vec<(u32, u32)> = Vec::new();
                    let mut p_start = u32::MAX;
                    let mut p_end = 0u32;
                    let mut p_sup = 0u32;
                    for ni in path {
                        let nd = &nodes[ni];
                        if nd.start < p_start {
                            p_start = nd.start;
                        }
                        if nd.end > p_end {
                            p_end = nd.end;
                        }
                        p_sup = p_sup.saturating_add(nd.support);
                        for &intr in &nd.introns {
                            if !introns.contains(&intr) {
                                introns.push(intr);
                            }
                        }
                    }
                    introns.sort_unstable();
                    introns.dedup();

                    if seen_chains.contains_key(&introns) {
                        continue;
                    }
                    if p_sup < 1 {
                        continue;
                    }
                    let exons = exons_from_introns(p_start, p_end, &introns);
                    if exons.is_empty() {
                        continue;
                    }
                    seen_chains.insert(introns, ());
                    locus_txs.push(AssembledTranscript {
                        chrom_id: cid,
                        chrom: chrom.clone(),
                        strand: strand_char,
                        gene_id: gid.clone(),
                        transcript_id: format!("{gid}.{tx_idx}"),
                        exons,
                    });
                    tx_idx += 1;
                }
            } else if unspliced_count >= cfg.min_frags_per_transfrag && unspliced_min < unspliced_max
            {
                let empty_chain = Vec::new();
                if !seen_chains.contains_key(&empty_chain) {
                    seen_chains.insert(empty_chain, ());
                    locus_txs.push(AssembledTranscript {
                        chrom_id: cid,
                        chrom: chrom.clone(),
                        strand: strand_char,
                        gene_id: gid.clone(),
                        transcript_id: format!("{gid}.{tx_idx}"),
                        exons: vec![(unspliced_min, unspliced_max)],
                    });
                    tx_idx += 1;
                }
            }
        }

        if !locus_txs.is_empty() {
            loci.push(Locus {
                chrom_id: cid,
                start: b_start,
                end: b_end,
                aln_range: (a_beg, a_end),
                transcripts: locus_txs,
            });
            gene_counter += 1;
        }
    }

    loci
}
