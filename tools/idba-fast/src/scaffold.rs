use crate::kmer::{base_to_ascii, mix64, revcomp_word};
use crate::seqio::ReadLib;

#[derive(Clone, Copy, Debug)]
struct Hit {
    contig: u32,
    pos: u32,
    rev: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
struct LinkKey {
    a: u32,
    a_end: bool,
    b: u32,
    b_start: bool,
}

const EMPTY_SLOT: u32 = u32::MAX;
const AMBIG_CONTIG: u32 = u32::MAX - 1;

struct SeedIndex {
    keys: Vec<u64>,
    contigs: Vec<u32>,
    pos_rev: Vec<u32>, // bit 31 = rev, bits 0..31 = pos
    mask: usize,
}

impl SeedIndex {
    fn build(contigs: &[Vec<u8>], sk: usize) -> Self {
        let est_kmers: usize = contigs
            .iter()
            .map(|s| s.len().saturating_sub(sk - 1))
            .sum();
        let cap = (est_kmers * 2).next_power_of_two().max(64);
        let mask = cap - 1;
        let mut keys = vec![0u64; cap];
        let mut cids = vec![EMPTY_SLOT; cap];
        let mut pos_rev = vec![0u32; cap];

        let k_mask = if sk >= 32 { u64::MAX } else { (1u64 << (sk << 1)) - 1 };
        let rc_shift = (sk - 1) << 1;

        for (ci, seq) in contigs.iter().enumerate() {
            if seq.len() < sk {
                continue;
            }
            let mut fwd = 0u64;
            let mut rc = 0u64;
            let mut valid = 0usize;
            for (i, &b) in seq.iter().enumerate() {
                if b >= 4 {
                    fwd = 0;
                    rc = 0;
                    valid = 0;
                    continue;
                }
                fwd = ((fwd << 2) | b as u64) & k_mask;
                rc = (rc >> 2) | ((3u64 - b as u64) << rc_shift);
                valid += 1;
                if valid >= sk {
                    let (can, is_rev) = if fwd <= rc { (fwd, false) } else { (rc, true) };
                    let pos = (i + 1 - sk) as u32;
                    let mut slot = (mix64(can) as usize) & mask;
                    loop {
                        let cur = cids[slot];
                        if cur == EMPTY_SLOT {
                            keys[slot] = can;
                            cids[slot] = ci as u32;
                            pos_rev[slot] = pos | ((is_rev as u32) << 31);
                            break;
                        }
                        if keys[slot] == can {
                            cids[slot] = AMBIG_CONTIG;
                            break;
                        }
                        slot = (slot + 1) & mask;
                    }
                }
            }
        }
        Self {
            keys,
            contigs: cids,
            pos_rev,
            mask,
        }
    }

    #[inline(always)]
    fn get(&self, can: u64) -> Option<Hit> {
        let mut slot = (mix64(can) as usize) & self.mask;
        loop {
            let cur = self.contigs[slot];
            if cur == EMPTY_SLOT {
                return None;
            }
            if self.keys[slot] == can {
                if cur == AMBIG_CONTIG {
                    return None;
                }
                let pr = self.pos_rev[slot];
                return Some(Hit {
                    contig: cur,
                    pos: pr & 0x7FFF_FFFF,
                    rev: (pr >> 31) != 0,
                });
            }
            slot = (slot + 1) & self.mask;
        }
    }
}

pub fn build_scaffolds(
    contigs: &[Vec<u8>],
    reads: &ReadLib,
    n_pe_reads: usize,
    seed_kmer: usize,
    min_pairs: usize,
    min_contig: usize,
    num_threads: usize,
) -> Vec<Vec<u8>> {
    if contigs.len() < 2 || n_pe_reads < 2 || !n_pe_reads.is_multiple_of(2) {
        return contigs.to_vec();
    }
    let sk = seed_kmer.clamp(15, 31);
    let index = SeedIndex::build(contigs, sk);

    let n_pairs = n_pe_reads / 2;
    let n_threads = num_threads.clamp(1, 64);

    let mut same_inserts: Vec<i64> = Vec::new();
    let mut links: std::collections::BTreeMap<LinkKey, (usize, i64)> =
        std::collections::BTreeMap::new();

    if n_threads <= 1 || n_pairs < 4096 {
        scan_pairs(
            0,
            n_pairs,
            contigs,
            reads,
            sk,
            &index,
            &mut same_inserts,
            &mut links,
        );
    } else {
        let chunk = n_pairs.div_ceil(n_threads);
        let partials: Vec<(Vec<i64>, std::collections::BTreeMap<LinkKey, (usize, i64)>)> =
            std::thread::scope(|sc| {
                let mut handles = Vec::with_capacity(n_threads);
                for t in 0..n_threads {
                    let s = t * chunk;
                    if s >= n_pairs {
                        break;
                    }
                    let e = (s + chunk).min(n_pairs);
                    let idx_ref = &index;
                    handles.push(sc.spawn(move || {
                        let mut loc_ins = Vec::new();
                        let mut loc_links = std::collections::BTreeMap::new();
                        scan_pairs(s, e, contigs, reads, sk, idx_ref, &mut loc_ins, &mut loc_links);
                        (loc_ins, loc_links)
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
        for (li, ll) in partials {
            same_inserts.extend(li);
            for (k, (cnt, sum_d)) in ll {
                let e = links.entry(k).or_insert((0, 0));
                e.0 += cnt;
                e.1 += sum_d;
            }
        }
    }

    let mean_insert = if same_inserts.is_empty() {
        350i64
    } else {
        same_inserts.sort_unstable();
        same_inserts[same_inserts.len() / 2]
    };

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
                    scaf.resize(scaf.len() + gap as usize, 4u8);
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

#[allow(clippy::too_many_arguments)]
fn scan_pairs(
    start: usize,
    end: usize,
    contigs: &[Vec<u8>],
    reads: &ReadLib,
    sk: usize,
    index: &SeedIndex,
    same_inserts: &mut Vec<i64>,
    links: &mut std::collections::BTreeMap<LinkKey, (usize, i64)>,
) {
    let shift_rc = 64 - (sk << 1);
    for pi in start..end {
        let r1 = reads.read_slice(pi * 2);
        let r2 = reads.read_slice(pi * 2 + 1);
        let Some(h1) = map_read_u64(r1, sk, shift_rc, index) else {
            continue;
        };
        let Some(h2) = map_read_u64(r2, sk, shift_rc, index) else {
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
}

#[inline(always)]
fn pack_kmer_u64(slice: &[u8]) -> Option<u64> {
    let mut v = 0u64;
    for &b in slice {
        if b >= 4 {
            return None;
        }
        v = (v << 2) | (b as u64);
    }
    Some(v)
}

#[inline]
fn map_read_u64(seq: &[u8], sk: usize, shift_rc: usize, index: &SeedIndex) -> Option<Hit> {
    if seq.len() < sk {
        return None;
    }
    for &pos in &[0usize, seq.len().saturating_sub(sk) / 2, seq.len() - sk] {
        let Some(fwd) = pack_kmer_u64(&seq[pos..pos + sk]) else {
            continue;
        };
        let rc = revcomp_word(fwd) >> shift_rc;
        let (can, is_rev) = if fwd <= rc { (fwd, false) } else { (rc, true) };
        if let Some(h) = index.get(can) {
            return Some(Hit {
                contig: h.contig,
                pos: h.pos,
                rev: h.rev ^ is_rev,
            });
        }
    }
    None
}

pub fn format_fasta_2bit(seq: &[u8]) -> Vec<u8> {
    seq.iter().map(|&b| base_to_ascii(b)).collect()
}
