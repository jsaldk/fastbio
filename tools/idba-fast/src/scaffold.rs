use crate::kmer::{base_to_ascii, FastMap, Kmer};
use crate::seqio::ReadLib;

#[derive(Clone, Debug)]
struct Hit {
    contig: u32,
    pos: u32,
    rev: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
struct LinkKey {
    a: u32,
    a_end: bool, // true = 3' end of a, false = 5' end of a
    b: u32,
    b_start: bool, // true = 5' end of b, false = 3' end of b
}

const AMBIG_CONTIG: u32 = u32::MAX;

pub fn build_scaffolds(
    contigs: &[Vec<u8>],
    reads: &ReadLib,
    n_pe_reads: usize,
    seed_kmer: usize,
    min_pairs: usize,
    min_contig: usize,
) -> Vec<Vec<u8>> {
    if contigs.len() < 2 || n_pe_reads < 2 || !n_pe_reads.is_multiple_of(2) {
        return contigs.to_vec();
    }
    let sk = seed_kmer.clamp(15, 31);

    // Index unique seed k-mers across contigs (sentinel AMBIG_CONTIG marks repeats).
    let mut index: FastMap<Kmer, Hit> = FastMap::default();
    for (ci, seq) in contigs.iter().enumerate() {
        if seq.len() < sk {
            continue;
        }
        for pos in 0..=(seq.len() - sk) {
            let Some(fwd) = Kmer::from_2bit_msb_first(&seq[pos..pos + sk]) else {
                continue;
            };
            let rc = fwd.revcomp(sk);
            let (can, is_rev) = fwd.canonical_with_rc(&rc);
            match index.entry(can) {
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(Hit {
                        contig: ci as u32,
                        pos: pos as u32,
                        rev: is_rev,
                    });
                }
                std::collections::hash_map::Entry::Occupied(mut e) => {
                    e.get_mut().contig = AMBIG_CONTIG;
                }
            }
        }
    }

    // Collect concordant insert sizes and cross-contig links.
    let n_pairs = n_pe_reads / 2;
    let mut same_inserts: Vec<i64> = Vec::new();
    let mut links: std::collections::BTreeMap<LinkKey, (usize, i64)> =
        std::collections::BTreeMap::new();

    for pi in 0..n_pairs {
        let r1 = reads.read_slice(pi * 2);
        let r2 = reads.read_slice(pi * 2 + 1);
        let Some(h1) = map_read(r1, sk, &index) else {
            continue;
        };
        let Some(h2) = map_read(r2, sk, &index) else {
            continue;
        };
        if h1.contig == h2.contig {
            let d = (h2.pos as i64 - h1.pos as i64).abs() + r2.len() as i64;
            if d > 0 && d < 2000 {
                same_inserts.push(d);
            }
            continue;
        }
        let c1_len = contigs[h1.contig as usize].len() as i64;
        let c2_len = contigs[h2.contig as usize].len() as i64;
        let d1 = if !h1.rev { c1_len - h1.pos as i64 } else { h1.pos as i64 };
        let d2 = if h2.rev { h2.pos as i64 } else { c2_len - h2.pos as i64 };
        if d1 > 1000 || d2 > 1000 {
            continue;
        }
        let key = if h1.contig < h2.contig {
            LinkKey {
                a: h1.contig,
                a_end: !h1.rev,
                b: h2.contig,
                b_start: h2.rev,
            }
        } else {
            LinkKey {
                a: h2.contig,
                a_end: !h2.rev,
                b: h1.contig,
                b_start: h1.rev,
            }
        };
        let entry = links.entry(key).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += d1 + d2;
    }

    let mean_insert = if same_inserts.is_empty() {
        350i64
    } else {
        same_inserts.sort_unstable();
        same_inserts[same_inserts.len() / 2]
    };

    // Build best outgoing link per contig end (deterministic by count desc, then id asc).
    let mut best_links: Vec<(usize, LinkKey, i64)> = Vec::new();
    for (k, (cnt, sum_d)) in links {
        if cnt >= min_pairs {
            let avg_d = sum_d / cnt as i64;
            let gap = (mean_insert - avg_d).max(10);
            best_links.push((cnt, k, gap));
        }
    }
    best_links.sort_by(|x, y| y.0.cmp(&x.0).then_with(|| x.1.cmp(&y.1)));

    let mut used = vec![false; contigs.len()];
    let mut next_edge: Vec<Option<(usize, bool, i64)>> = vec![None; contigs.len()];
    let mut has_prev = vec![false; contigs.len()];

    for (_cnt, lk, gap) in best_links {
        let a = lk.a as usize;
        let b = lk.b as usize;
        if lk.a_end && lk.b_start && next_edge[a].is_none() && !has_prev[b] && a != b {
            next_edge[a] = Some((b, false, gap));
            has_prev[b] = true;
        }
    }

    let mut scaffolds: Vec<Vec<u8>> = Vec::new();
    for start in 0..contigs.len() {
        if used[start] || has_prev[start] {
            continue;
        }
        let mut scaf = Vec::new();
        let mut cur = start;
        loop {
            if used[cur] {
                break;
            }
            used[cur] = true;
            scaf.extend_from_slice(&contigs[cur]);
            if let Some((nxt, _rev, gap)) = next_edge[cur] {
                if !used[nxt] {
                    scaf.resize(scaf.len() + gap as usize, 4u8); // 'N'
                    cur = nxt;
                    continue;
                }
            }
            break;
        }
        if scaf.len() >= min_contig {
            scaffolds.push(scaf);
        }
    }

    for (ci, c) in contigs.iter().enumerate() {
        if !used[ci] && c.len() >= min_contig {
            scaffolds.push(c.clone());
        }
    }

    scaffolds.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    scaffolds
}

fn map_read(seq: &[u8], sk: usize, index: &FastMap<Kmer, Hit>) -> Option<Hit> {
    if seq.len() < sk {
        return None;
    }
    for &pos in &[0usize, seq.len().saturating_sub(sk) / 2, seq.len() - sk] {
        let Some(fwd) = Kmer::from_2bit_msb_first(&seq[pos..pos + sk]) else {
            continue;
        };
        let rc = fwd.revcomp(sk);
        let (can, is_rev) = fwd.canonical_with_rc(&rc);
        if let Some(h) = index.get(&can) {
            if h.contig != AMBIG_CONTIG {
                return Some(Hit {
                    contig: h.contig,
                    pos: h.pos,
                    rev: h.rev ^ is_rev,
                });
            }
        }
    }
    None
}

pub fn format_fasta_2bit(seq: &[u8]) -> Vec<u8> {
    seq.iter().map(|&b| base_to_ascii(b)).collect()
}
