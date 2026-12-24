use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;

use crate::graph::Contig;
use crate::kmer::{base_to_2bit, kmer_mask, revcomp_seq, revcomp_u64, FlatEdgeMap};
use crate::reads::ReadStore;

/// Packed anchor mapping: (contig_idx << 32) | (pos << 1) | strand (0=fwd, 1=rev)
#[derive(Debug, Clone, Copy)]
pub struct ReadHit {
    pub ctg: u32,
    pub pos: u32,
    pub rev: bool,
}

#[derive(Debug, Clone)]
pub struct LinkEdge {
    pub a: u32,
    pub b: u32,
    pub a_rev: bool,
    pub b_rev: bool,
    pub weight: u32,
    pub est_gap: i64,
}

pub struct MapResult {
    pub links: Vec<LinkEdge>,
    pub est_avg_ins: usize,
    pub mapped_pairs: usize,
}

/// Build a unique canonical k-mer index over contigs with length >= min_contig_len.
/// Value stored in FlatEdgeMap:
///   u32::MAX means duplicate/repetitive (ignored)
///   else (ctg_idx_u16 << 16) | ... wait: contigs can exceed 65k, so store index into Vec<u64>.
struct AnchorIndex {
    k: usize,
    map: FlatEdgeMap,
    hits: Vec<(u32, u32, u8)>, // (ctg_idx, pos, is_canon_rc)
}

impl AnchorIndex {
    fn build(contigs: &[Contig], k: usize, min_contig_len: usize) -> Self {
        let total_kmers: usize = contigs
            .iter()
            .filter(|c| c.seq.len() >= min_contig_len && c.seq.len() >= k)
            .map(|c| c.seq.len() - k + 1)
            .sum();
        let mut map = FlatEdgeMap::with_capacity(total_kmers.max(64));
        let mut hits: Vec<(u32, u32, u8)> = Vec::with_capacity(total_kmers.min(1 << 22));
        let mask_k = kmer_mask(k);

        for (ci, c) in contigs.iter().enumerate() {
            if c.seq.len() < min_contig_len || c.seq.len() < k {
                continue;
            }
            let mut fwd = 0u64;
            let mut run = 0usize;
            for (pos, &b) in c.seq.iter().enumerate() {
                if let Some(v) = base_to_2bit(b) {
                    fwd = ((fwd << 2) | v) & mask_k;
                    run += 1;
                    if run >= k {
                        let rc = revcomp_u64(fwd, k);
                        let (ck, is_rc) = if rc < fwd { (rc, 1u8) } else { (fwd, 0u8) };
                        let hidx = hits.len() as u32;
                        if hidx < u32::MAX - 1 {
                            let kstart = (pos + 1 - k) as u32;
                            if map.insert_or_mark_dup(ck, hidx) {
                                hits.push((ci as u32, kstart, is_rc));
                            }
                        }
                    }
                } else {
                    fwd = 0;
                    run = 0;
                }
            }
        }
        Self { k, map, hits }
    }

    /// Map a read using first unique anchor k-mer hit (plus one fallback near midpoint).
    fn map_read(&self, seq: &[u8]) -> Option<ReadHit> {
        let k = self.k;
        if seq.len() < k {
            return None;
        }
        let mask_k = kmer_mask(k);
        let mut fwd = 0u64;
        let mut run = 0usize;
        for (pos, &b) in seq.iter().enumerate() {
            if let Some(v) = base_to_2bit(b) {
                fwd = ((fwd << 2) | v) & mask_k;
                run += 1;
                if run >= k {
                    let rc = revcomp_u64(fwd, k);
                    let (ck, r_rc) = if rc < fwd { (rc, 1u8) } else { (fwd, 0u8) };
                    if let Some(hidx) = self.map.get(ck) {
                        if hidx != u32::MAX {
                            let (ctg, cpos, c_rc) = self.hits[hidx as usize];
                            let rev = (r_rc ^ c_rc) != 0;
                            let r_off = pos + 1 - k;
                            let start_pos = if !rev {
                                cpos.saturating_sub(r_off as u32)
                            } else {
                                // On reverse strand, RC(read) aligns forward; k-mer at r_off
                                // in read is at (seq.len() - r_off - k) in RC(read).
                                let rc_off = seq.len().saturating_sub(r_off + k);
                                cpos.saturating_sub(rc_off as u32)
                            };
                            return Some(ReadHit {
                                ctg,
                                pos: start_pos,
                                rev,
                            });
                        }
                    }
                }
            } else {
                fwd = 0;
                run = 0;
            }
        }
        None
    }
}

pub fn map_reads_to_contigs(
    contigs: &[Contig],
    reads: &ReadStore,
    k_map: usize,
    min_contig_len: usize,
) -> MapResult {
    let k = k_map.min(31);
    let idx = AnchorIndex::build(contigs, k, min_contig_len);
    let mut link_acc: HashMap<(u32, u32, bool, bool), (u32, i64)> = HashMap::new();
    let mut ins_samples: Vec<usize> = Vec::new();
    let mut mapped_pairs = 0usize;

    for lib in &reads.libs {
        let cfg_ins = lib.avg_ins.max(100);
        let mut lib_ins_sum: u64 = 0;
        let mut lib_ins_cnt: u64 = 0;

        let mut raw_cross: Vec<(u32, u32, bool, bool, i64)> = Vec::new();

        for i in 0..lib.paired_count {
            let s1 = reads.seq(lib.paired_r1_start + i);
            let s2 = reads.seq(lib.paired_r2_start + i);
            let Some(h1) = idx.map_read(s1) else { continue };
            let Some(h2) = idx.map_read(s2) else { continue };
            mapped_pairs += 1;

            if h1.ctg == h2.ctg {
                // Concordant check (FR orientation by default, RF if reverse_seq)
                let (left, right) = if h1.pos <= h2.pos { (h1, h2) } else { (h2, h1) };
                let ok_ori = if !lib.reverse_seq {
                    !left.rev && right.rev
                } else {
                    left.rev && !right.rev
                };
                if ok_ori {
                    let span = (right.pos as usize).saturating_sub(left.pos as usize) + s2.len();
                    if span >= s1.len() && span <= cfg_ins * 3 {
                        lib_ins_sum += span as u64;
                        lib_ins_cnt += 1;
                        if ins_samples.len() < 10_000 {
                            ins_samples.push(span);
                        }
                    }
                }
            } else {
                // Canonical directed link ordering: a < b
                let l1 = contigs[h1.ctg as usize].seq.len() as i64;
                let l2 = contigs[h2.ctg as usize].seq.len() as i64;
                let r1_to_end = if !h1.rev {
                    l1 - h1.pos as i64
                } else {
                    h1.pos as i64 + s1.len() as i64
                };
                let r2_to_end = if !h2.rev {
                    l2 - h2.pos as i64
                } else {
                    h2.pos as i64 + s2.len() as i64
                };
                let est_gap = cfg_ins as i64 - r1_to_end - r2_to_end;
                let (a, b, a_rev, b_rev) = if h1.ctg < h2.ctg {
                    (h1.ctg, h2.ctg, h1.rev, !h2.rev)
                } else {
                    (h2.ctg, h1.ctg, h2.rev, !h1.rev)
                };
                if lib.reverse_seq {
                    raw_cross.push((a, b, !a_rev, !b_rev, est_gap));
                } else {
                    raw_cross.push((a, b, a_rev, b_rev, est_gap));
                }
            }
        }

        let eff_ins = if lib_ins_cnt >= 32 {
            (lib_ins_sum / lib_ins_cnt) as i64
        } else {
            cfg_ins as i64
        };
        let delta = eff_ins - cfg_ins as i64;

        for (a, b, a_rev, b_rev, g) in raw_cross {
            let adj_g = (g + delta).clamp(-200, eff_ins * 2);
            let e = link_acc.entry((a, b, a_rev, b_rev)).or_insert((0, 0));
            e.0 += 1;
            e.1 += adj_g;
        }
    }

    let mut links: Vec<LinkEdge> = link_acc
        .into_iter()
        .filter(|&(_, (w, _))| w >= 3)
        .map(|((a, b, a_rev, b_rev), (w, gsum))| LinkEdge {
            a,
            b,
            a_rev,
            b_rev,
            weight: w,
            est_gap: gsum / w as i64,
        })
        .collect();

    // Deterministic order: highest link weight first, then (a, b, a_rev, b_rev).
    links.sort_unstable_by(|x, y| {
        y.weight
            .cmp(&x.weight)
            .then_with(|| x.a.cmp(&y.a))
            .then_with(|| x.b.cmp(&y.b))
            .then_with(|| x.a_rev.cmp(&y.a_rev))
            .then_with(|| x.b_rev.cmp(&y.b_rev))
    });

    let est_avg_ins = if !ins_samples.is_empty() {
        (ins_samples.iter().sum::<usize>() / ins_samples.len()).max(100)
    } else {
        reads.libs.first().map(|l| l.avg_ins).unwrap_or(300)
    };

    MapResult {
        links,
        est_avg_ins,
        mapped_pairs,
    }
}

pub fn save_map(path: &Path, m: &MapResult) -> Result<(), String> {
    let f = File::create(path)
        .map_err(|e| format!("failed to create map file '{}': {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(b"SD2M").map_err(|e| e.to_string())?;
    w.write_all(&(m.est_avg_ins as u64).to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&(m.mapped_pairs as u64).to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&(m.links.len() as u64).to_le_bytes())
        .map_err(|e| e.to_string())?;
    for l in &m.links {
        w.write_all(&l.a.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&l.b.to_le_bytes()).map_err(|e| e.to_string())?;
        let flags = (l.a_rev as u8) | ((l.b_rev as u8) << 1);
        w.write_all(&[flags, 0, 0, 0]).map_err(|e| e.to_string())?;
        w.write_all(&l.weight.to_le_bytes())
            .map_err(|e| e.to_string())?;
        w.write_all(&l.est_gap.to_le_bytes())
            .map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

pub fn load_map(path: &Path) -> Result<MapResult, String> {
    let mut f = File::open(path)
        .map_err(|e| format!("failed to open map file '{}': {e}", path.display()))?;
    let mut hdr = [0u8; 28];
    f.read_exact(&mut hdr).map_err(|e| e.to_string())?;
    if &hdr[0..4] != b"SD2M" {
        return Err(format!("invalid map magic in '{}'", path.display()));
    }
    let est_avg_ins = u64::from_le_bytes(hdr[4..12].try_into().unwrap()) as usize;
    let mapped_pairs = u64::from_le_bytes(hdr[12..20].try_into().unwrap()) as usize;
    let n = u64::from_le_bytes(hdr[20..28].try_into().unwrap()) as usize;
    let mut raw = vec![0u8; n * 24];
    f.read_exact(&mut raw).map_err(|e| e.to_string())?;
    let mut links = Vec::with_capacity(n);
    for i in 0..n {
        let o = i * 24;
        let a = u32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
        let b = u32::from_le_bytes(raw[o + 4..o + 8].try_into().unwrap());
        let flags = raw[o + 8];
        let weight = u32::from_le_bytes(raw[o + 12..o + 16].try_into().unwrap());
        let est_gap = i64::from_le_bytes(raw[o + 16..o + 24].try_into().unwrap());
        links.push(LinkEdge {
            a,
            b,
            a_rev: (flags & 1) != 0,
            b_rev: (flags & 2) != 0,
            weight,
            est_gap,
        });
    }
    Ok(MapResult {
        links,
        est_avg_ins,
        mapped_pairs,
    })
}

pub struct Scaffold {
    pub id: usize,
    pub seq: Vec<u8>,
}

fn reverse_chain(chain: &mut [(usize, bool, i64)]) {
    let len = chain.len();
    if len == 0 {
        return;
    }
    let gaps: Vec<i64> = chain.iter().map(|x| x.2).collect();
    chain.reverse();
    for i in 0..len {
        chain[i].1 = !chain[i].1;
        chain[i].2 = if i + 1 < len { gaps[len - 2 - i] } else { 0 };
    }
}

/// Deterministic greedy scaffold chaining with full chain orientation flipping
/// and exact overlap stitching when possible.
pub fn build_scaffolds(
    contigs: &[Contig],
    map: &MapResult,
    min_contig_len: usize,
) -> Vec<Scaffold> {
    let n = contigs.len();
    if n == 0 {
        return Vec::new();
    }
    // Each scaffold chain is a Vec<(ctg_idx, is_rev, gap_after)>
    let mut chain_id: Vec<usize> = (0..n).collect();
    let mut chains: Vec<Vec<(usize, bool, i64)>> = (0..n)
        .map(|i| vec![(i, false, 0)])
        .collect();

    for l in &map.links {
        let a = l.a as usize;
        let b = l.b as usize;
        if a >= n || b >= n {
            continue;
        }
        if contigs[a].seq.len() < min_contig_len || contigs[b].seq.len() < min_contig_len {
            continue;
        }
        let ca = chain_id[a];
        let cb = chain_id[b];
        if ca == cb {
            continue;
        }
        // Determine whether `a` is an endpoint of `ca` and `b` is an endpoint of `cb`.
        let a_is_head = chains[ca].first().map(|x| x.0) == Some(a);
        let a_is_tail = chains[ca].last().map(|x| x.0) == Some(a);
        let b_is_head = chains[cb].first().map(|x| x.0) == Some(b);
        let b_is_tail = chains[cb].last().map(|x| x.0) == Some(b);
        if !(a_is_head || a_is_tail) || !(b_is_head || b_is_tail) {
            continue;
        }

        // Desired oriented merge: [ ... , (a, l.a_rev) ] --gap--> [ (b, l.b_rev), ... ]
        // A chain can be kept as-is or reversed (which swaps head/tail and flips orientation).
        let a_can_tail_match = (a_is_tail && chains[ca].last().unwrap().1 == l.a_rev)
            || (a_is_head && chains[ca].first().unwrap().1 != l.a_rev);
        let b_can_head_match = (b_is_head && chains[cb].first().unwrap().1 == l.b_rev)
            || (b_is_tail && chains[cb].last().unwrap().1 != l.b_rev);

        // Also check the reverse-complement link: [ ... , (b, !l.b_rev) ] --gap--> [ (a, !l.a_rev), ... ]
        let (left, right, flip_left, flip_right) = if a_can_tail_match && b_can_head_match {
            let fl = !(a_is_tail && chains[ca].last().unwrap().1 == l.a_rev);
            let fr = !(b_is_head && chains[cb].first().unwrap().1 == l.b_rev);
            (ca, cb, fl, fr)
        } else {
            let b_can_tail = (b_is_tail && chains[cb].last().unwrap().1 != l.b_rev)
                || (b_is_head && chains[cb].first().unwrap().1 == l.b_rev);
            let a_can_head = (a_is_head && chains[ca].first().unwrap().1 != l.a_rev)
                || (a_is_tail && chains[ca].last().unwrap().1 == l.a_rev);
            if b_can_tail && a_can_head {
                let fl = !(b_is_tail && chains[cb].last().unwrap().1 != l.b_rev);
                let fr = !(a_is_head && chains[ca].first().unwrap().1 != l.a_rev);
                (cb, ca, fl, fr)
            } else {
                continue;
            }
        };

        if flip_left {
            reverse_chain(&mut chains[left]);
        }
        if flip_right {
            reverse_chain(&mut chains[right]);
        }
        let tail_idx = chains[left].len() - 1;
        chains[left][tail_idx].2 = l.est_gap;
        let moved = std::mem::take(&mut chains[right]);
        for &(ci, _, _) in &moved {
            chain_id[ci] = left;
        }
        chains[left].extend(moved);
    }

    let mut scaffolds: Vec<Scaffold> = Vec::new();
    for ch in chains {
        if ch.is_empty() {
            continue;
        }
        let mut seq = Vec::new();
        for (idx, &(ci, is_rev, gap)) in ch.iter().enumerate() {
            let piece = if is_rev {
                revcomp_seq(&contigs[ci].seq)
            } else {
                contigs[ci].seq.clone()
            };
            if idx == 0 {
                seq.extend_from_slice(&piece);
            } else {
                // Check for exact suffix/prefix overlap if gap <= 0
                let mut stitched = false;
                if gap <= 10 {
                    let max_ov = seq.len().min(piece.len()).min(80);
                    for ov in (15..=max_ov).rev() {
                        if seq[seq.len() - ov..] == piece[..ov] {
                            seq.extend_from_slice(&piece[ov..]);
                            stitched = true;
                            break;
                        }
                    }
                }
                if !stitched {
                    let ngap = gap.max(1) as usize;
                    seq.resize(seq.len() + ngap, b'N');
                    seq.extend_from_slice(&piece);
                }
            }
        }
        scaffolds.push(Scaffold { id: 0, seq });
    }

    scaffolds.sort_unstable_by(|a, b| b.seq.len().cmp(&a.seq.len()).then_with(|| a.seq.cmp(&b.seq)));
    for (i, s) in scaffolds.iter_mut().enumerate() {
        s.id = i + 1;
    }
    scaffolds
}

fn calc_nx(lengths: &[usize], frac: f64) -> usize {
    let total: usize = lengths.iter().sum();
    if total == 0 {
        return 0;
    }
    let target = (total as f64 * frac) as usize;
    let mut acc = 0usize;
    for &l in lengths {
        acc += l;
        if acc >= target {
            return l;
        }
    }
    0
}

pub fn write_scaffolds(
    scaf_path: &Path,
    stats_path: &Path,
    scaffolds: &[Scaffold],
    contigs: &[Contig],
) -> Result<(), String> {
    let f = File::create(scaf_path)
        .map_err(|e| format!("failed to create scafSeq '{}': {e}", scaf_path.display()))?;
    let mut w = BufWriter::new(f);
    for s in scaffolds {
        writeln!(w, ">scaffold{}", s.id).map_err(|e| e.to_string())?;
        for chunk in s.seq.chunks(60) {
            w.write_all(chunk).map_err(|e| e.to_string())?;
            w.write_all(b"\n").map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| e.to_string())?;

    let mut slens: Vec<usize> = scaffolds.iter().map(|s| s.seq.len()).collect();
    slens.sort_unstable_by(|a, b| b.cmp(a));
    let mut clens: Vec<usize> = contigs.iter().map(|c| c.seq.len()).collect();
    clens.sort_unstable_by(|a, b| b.cmp(a));

    let sf = File::create(stats_path)
        .map_err(|e| format!("failed to create stats '{}': {e}", stats_path.display()))?;
    let mut sw = BufWriter::new(sf);
    writeln!(sw, "Scaffold_num\t{}", slens.len()).map_err(|e| e.to_string())?;
    writeln!(sw, "Scaffold_total_len\t{}", slens.iter().sum::<usize>())
        .map_err(|e| e.to_string())?;
    writeln!(sw, "Scaffold_N50\t{}", calc_nx(&slens, 0.5)).map_err(|e| e.to_string())?;
    writeln!(sw, "Scaffold_N90\t{}", calc_nx(&slens, 0.9)).map_err(|e| e.to_string())?;
    writeln!(sw, "Scaffold_max\t{}", slens.first().copied().unwrap_or(0))
        .map_err(|e| e.to_string())?;
    writeln!(sw, "Contig_num\t{}", clens.len()).map_err(|e| e.to_string())?;
    writeln!(sw, "Contig_total_len\t{}", clens.iter().sum::<usize>())
        .map_err(|e| e.to_string())?;
    writeln!(sw, "Contig_N50\t{}", calc_nx(&clens, 0.5)).map_err(|e| e.to_string())?;
    writeln!(sw, "Contig_N90\t{}", calc_nx(&clens, 0.9)).map_err(|e| e.to_string())?;
    writeln!(sw, "Contig_max\t{}", clens.first().copied().unwrap_or(0))
        .map_err(|e| e.to_string())?;
    sw.flush().map_err(|e| e.to_string())
}
