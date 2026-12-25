use crate::simd;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufRead, BufReader};

const LOG10_4: f32 = 0.60206;
const INTERLEAVE: usize = 4;

#[inline]
fn calc_single_mask(rem: usize) -> u64 {
    if rem >= 16 {
        u64::MAX
    } else if rem == 0 {
        0
    } else {
        u64::MAX << ((16 - rem) * 4)
    }
}

#[inline]
fn pack_ch_fwd(c: u8) -> u64 {
    match c {
        b'A' => 1,
        b'T' => 2,
        b'C' => 4,
        b'G' => 8,
        _ => 0,
    }
}

fn pack_seq_external_vec(seq: &[u8]) -> Vec<u64> {
    let mut out = vec![0u64; seq.len()];
    let mut pack = 0u64;
    let mut offset = 0usize;
    for _ in 0..15 {
        let ch = if offset < seq.len() {
            pack_ch_fwd(seq[offset])
        } else {
            0
        };
        pack = (pack << 4) | ch;
        offset += 1;
    }
    for slot in out.iter_mut() {
        let ch = if offset < seq.len() {
            pack_ch_fwd(seq[offset])
        } else {
            0
        };
        pack = (pack << 4) | ch;
        *slot = pack;
        offset += 1;
    }
    out
}

fn pack_seq_internal_fwd(seq: &[u8]) -> Vec<u64> {
    if seq.len() < 16 {
        return Vec::new();
    }
    let mut out = vec![0u64; seq.len() - 15];
    let mut pack = 0u64;
    for (i, &b) in seq.iter().enumerate() {
        pack = (pack << 4) | pack_ch_fwd(b);
        if i >= 15 {
            out[i - 15] = pack;
        }
    }
    out
}

#[inline]
fn comp_ch(c: u8) -> u8 {
    match c {
        b'A' => b'T',
        b'C' => b'G',
        b'G' => b'C',
        b'T' => b'A',
        _ => b'N',
    }
}

#[derive(Clone, Debug)]
struct PrefixPair {
    prefix1: Vec<u8>,
    prefix2: Vec<u8>,
}

impl PrefixPair {
    fn new(p1: String, p2: String) -> Self {
        eprintln!("Using PrefixPair: '{}' and '{}'", p1, p2);
        let b1 = p1.as_bytes();
        let b2 = p2.as_bytes();
        let min_len = b1.len().min(b2.len());
        let prefix1 = b1[b1.len() - min_len..].to_vec();
        let prefix2 = b2[b2.len() - min_len..].to_vec();
        Self { prefix1, prefix2 }
    }
}

#[derive(Clone, Debug)]
enum ClipKind {
    Short { mask: u64 },
    Medium,
    Long,
}

#[derive(Clone, Debug)]
struct ClippingSeq {
    seq: Vec<u8>,
    pack: Vec<u64>,
    kind: ClipKind,
}

impl ClippingSeq {
    fn new(seq_str: &str) -> Self {
        let seq = seq_str.as_bytes().to_vec();
        if seq.len() < 16 {
            eprintln!("Using Short Clipping Sequence: '{}'", seq_str);
            let mask = calc_single_mask(seq.len());
            let pack = pack_seq_external_vec(&seq);
            Self {
                seq,
                pack,
                kind: ClipKind::Short { mask },
            }
        } else if seq.len() < 24 {
            eprintln!("Using Medium Clipping Sequence: '{}'", seq_str);
            let pack = pack_seq_internal_fwd(&seq);
            Self {
                seq,
                pack,
                kind: ClipKind::Medium,
            }
        } else {
            eprintln!("Using Long Clipping Sequence: '{}'", seq_str);
            let full = pack_seq_internal_fwd(&seq);
            let n = full.len().div_ceil(INTERLEAVE);
            let mut pack = Vec::with_capacity(n);
            let mut i = 0;
            while i < full.len() {
                pack.push(full[i]);
                i += INTERLEAVE;
            }
            Self {
                seq,
                pack,
                kind: ClipKind::Long,
            }
        }
    }
}

pub struct IlluminaScratch {
    pub read_pack: Vec<u64>,
    pub pack1: Vec<u64>,
    pub pack2: Vec<u64>,
    pub offsets: Vec<i32>,
    pub hits: Vec<simd::SeedHit>,
}

impl IlluminaScratch {
    pub fn new() -> Self {
        Self {
            read_pack: Vec::with_capacity(512),
            pack1: Vec::with_capacity(512),
            pack2: Vec::with_capacity(512),
            offsets: Vec::with_capacity(256),
            hits: Vec::with_capacity(256),
        }
    }
}

#[derive(Clone, Debug)]
struct PigeonholeIndex {
    lut0: Box<[u64; 1024]>,
    lut1: Box<[u64; 1024]>,
    lut2: Box<[u64; 1024]>,
    lut_packed: Option<Box<[u64; 1024]>>,
    seed_ascii16: Vec<u8>,
    seed_j_off: Vec<i32>,
    seed_adapter_idx: Vec<u32>,
    adapters: Vec<Vec<u8>>,
}

fn encode_5mer(s: &[u8]) -> Option<usize> {
    let mut code = 0usize;
    for &b in s {
        let v = match b {
            b'A' => 0,
            b'C' => 1,
            b'G' => 2,
            b'T' => 3,
            _ => return None,
        };
        code = (code << 2) | v;
    }
    Some(code)
}

#[inline]
fn encode_5mer_ascii_rev(s: &[u8]) -> usize {
    let mut code = 0usize;
    for (idx, &b) in s.iter().enumerate() {
        code |= (((b >> 1) & 3) as usize) << (idx * 2);
    }
    code
}

impl PigeonholeIndex {
    fn build(primary: &[ClippingSeq], common: &[ClippingSeq], seed_max_miss: i32) -> Option<(Self, Vec<ClippingSeq>)> {
        if !(0..=2).contains(&seed_max_miss) {
            return None;
        }
        let mut lut0 = Box::new([0u64; 1024]);
        let mut lut1 = Box::new([0u64; 1024]);
        let mut lut2 = Box::new([0u64; 1024]);
        let mut seed_ascii16 = Vec::new();
        let mut seed_j_off = Vec::new();
        let mut seed_adapter_idx = Vec::new();
        let mut adapters = Vec::new();
        let mut short_seqs = Vec::new();

        for cs in primary.iter().chain(common.iter()) {
            match cs.kind {
                ClipKind::Short { .. } => {
                    short_seqs.push(cs.clone());
                }
                ClipKind::Medium | ClipKind::Long => {
                    let stride = match cs.kind {
                        ClipKind::Long => INTERLEAVE,
                        _ => 1,
                    };
                    if cs.seq.len() < 16 {
                        return None;
                    }
                    let ad_idx = adapters.len() as u32;
                    adapters.push(cs.seq.clone());
                    let n_internal = cs.seq.len() - 15;
                    let mut j = 0usize;
                    while j < n_internal {
                        let s_idx = seed_j_off.len();
                        if s_idx >= 64 {
                            return None;
                        }
                        let seed = &cs.seq[j..j + 16];
                        if !seed.iter().all(|&b| matches!(b, b'A' | b'C' | b'G' | b'T')) {
                            return None;
                        }
                        let c0 = encode_5mer(&seed[0..5])?;
                        let c1 = encode_5mer(&seed[5..10])?;
                        let c2 = encode_5mer(&seed[10..15])?;
                        let bit = 1u64 << s_idx;
                        lut0[c0] |= bit;
                        lut1[c1] |= bit;
                        lut2[c2] |= bit;
                        seed_ascii16.extend_from_slice(seed);
                        seed_j_off.push(j as i32);
                        seed_adapter_idx.push(ad_idx);
                        j += stride;
                    }
                }
            }
        }

        if seed_j_off.is_empty() {
            return None;
        }

        let lut_packed = if seed_j_off.len() <= 21 {
            let mut lp = Box::new([0u64; 1024]);
            for s_idx in 0..seed_j_off.len() {
                let seed = &seed_ascii16[s_idx * 16..(s_idx + 1) * 16];
                let bit = 1u64 << s_idx;
                lp[encode_5mer_ascii_rev(&seed[0..5])] |= bit;
                lp[encode_5mer_ascii_rev(&seed[5..10])] |= bit << 21;
                lp[encode_5mer_ascii_rev(&seed[10..15])] |= bit << 42;
            }
            Some(lp)
        } else {
            None
        };

        Some((
            Self {
                lut0,
                lut1,
                lut2,
                lut_packed,
                seed_ascii16,
                seed_j_off,
                seed_adapter_idx,
                adapters,
            },
            short_seqs,
        ))
    }
}

#[derive(Clone, Copy)]
pub struct ReadSlice<'a> {
    pub seq: &'a [u8],
    pub qual: &'a [u8],
    pub phred: i32,
}

#[derive(Clone, Debug)]
pub struct IlluminaClipper {
    seed_max_miss: i32,
    min_palindrome_likelihood: i32,
    min_sequence_likelihood: i32,
    min_sequence_overlap: usize,
    min_prefix: i32,
    palindrome_keep_both: bool,
    prefix_pairs: Vec<PrefixPair>,
    forward_seqs: Vec<ClippingSeq>,
    reverse_seqs: Vec<ClippingSeq>,
    common_seqs: Vec<ClippingSeq>,
    fast_fwd: Option<(PigeonholeIndex, Vec<ClippingSeq>)>,
    fast_rev: Option<(PigeonholeIndex, Vec<ClippingSeq>)>,
}

impl IlluminaClipper {
    pub fn from_args(args: &str) -> io::Result<Self> {
        let parts: Vec<&str> = args.split(':').collect();
        if parts.len() < 4 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Invalid ILLUMINACLIP specification: {}", args),
            ));
        }
        let fasta_path = parts[0];
        let seed_max_miss: i32 = parts[1]
            .parse()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, format!("{}", e)))?;
        let min_palindrome_likelihood: i32 = parts[2]
            .parse()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, format!("{}", e)))?;
        let min_sequence_likelihood: i32 = parts[3]
            .parse()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, format!("{}", e)))?;
        let min_prefix: i32 = if parts.len() > 4 {
            parts[4]
                .parse()
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, format!("{}", e)))?
        } else {
            8
        };
        let palindrome_keep_both: bool = if parts.len() > 5 {
            parts[5].eq_ignore_ascii_case("true")
        } else {
            false
        };

        let min_sequence_overlap =
            (((min_sequence_likelihood as f32) / LOG10_4) as i32).clamp(0, 15);

        let mut clipper = Self {
            seed_max_miss,
            min_palindrome_likelihood,
            min_sequence_likelihood,
            min_sequence_overlap: min_sequence_overlap as usize,
            min_prefix,
            palindrome_keep_both,
            prefix_pairs: Vec::new(),
            forward_seqs: Vec::new(),
            reverse_seqs: Vec::new(),
            common_seqs: Vec::new(),
            fast_fwd: None,
            fast_rev: None,
        };
        clipper.load_sequences(fasta_path)?;
        clipper.fast_fwd = PigeonholeIndex::build(&clipper.forward_seqs, &clipper.common_seqs, clipper.seed_max_miss);
        clipper.fast_rev = PigeonholeIndex::build(&clipper.reverse_seqs, &clipper.common_seqs, clipper.seed_max_miss);
        Ok(clipper)
    }

    fn load_sequences(&mut self, path: &str) -> io::Result<()> {
        let records = parse_fasta(path)?;

        let mut forward_map: HashMap<String, String> = HashMap::new();
        let mut reverse_map: HashMap<String, String> = HashMap::new();
        let mut common_map: HashMap<String, String> = HashMap::new();
        let mut forward_order: Vec<String> = Vec::new();
        let mut reverse_order: Vec<String> = Vec::new();
        let mut common_order: Vec<String> = Vec::new();
        let mut forward_prefix: HashSet<String> = HashSet::new();
        let mut reverse_prefix: HashSet<String> = HashSet::new();
        let mut prefix_order: Vec<String> = Vec::new();

        for (name, seq) in records {
            if let Some(stem) = name.strip_suffix("/1") {
                if !forward_map.contains_key(&name) {
                    forward_order.push(name.clone());
                }
                forward_map.insert(name.clone(), seq);
                if name.starts_with("Prefix") && forward_prefix.insert(stem.to_string()) {
                    prefix_order.push(stem.to_string());
                }
            } else if let Some(stem) = name.strip_suffix("/2") {
                if !reverse_map.contains_key(&name) {
                    reverse_order.push(name.clone());
                }
                reverse_map.insert(name.clone(), seq);
                if name.starts_with("Prefix") {
                    reverse_prefix.insert(stem.to_string());
                }
            } else {
                if !common_map.contains_key(&name) {
                    common_order.push(name.clone());
                }
                common_map.insert(name, seq);
            }
        }

        for prefix in prefix_order {
            if reverse_prefix.contains(&prefix) {
                let k1 = format!("{}/1", prefix);
                let k2 = format!("{}/2", prefix);
                if let (Some(s1), Some(s2)) = (forward_map.remove(&k1), reverse_map.remove(&k2)) {
                    self.prefix_pairs.push(PrefixPair::new(s1, s2));
                }
            }
        }

        self.forward_seqs = map_clipping_set(&forward_map, &forward_order);
        self.reverse_seqs = map_clipping_set(&reverse_map, &reverse_order);
        self.common_seqs = map_clipping_set(&common_map, &common_order);

        eprintln!(
            "ILLUMINACLIP: Using {} prefix pairs, {} forward/reverse sequences, {} forward only sequences, {} reverse only sequences",
            self.prefix_pairs.len(),
            self.common_seqs.len(),
            self.forward_seqs.len(),
            self.reverse_seqs.len()
        );
        Ok(())
    }

    /// Returns `(keep_r1, keep_r2)` where `None` = unchanged, `Some(k)` = clip to `k` (`k <= 0` drops read).
    pub fn process_pair(
        &self,
        r1: Option<ReadSlice<'_>>,
        r2: Option<ReadSlice<'_>>,
        scratch: &mut IlluminaScratch,
    ) -> (Option<i32>, Option<i32>) {
        let mut to_keep_fwd: Option<i32> = None;
        let mut to_keep_rev: Option<i32> = None;

        if let (Some(a), Some(b)) = (r1, r2) {
            for pp in &self.prefix_pairs {
                if let Some(clip) = self.palindrome_compare(pp, a, b, scratch) {
                    to_keep_fwd = min_opt(to_keep_fwd, Some(clip));
                    if self.palindrome_keep_both {
                        to_keep_rev = min_opt(to_keep_rev, Some(clip));
                    } else {
                        to_keep_rev = Some(0);
                    }
                }
            }
        }

        if let Some(a) = r1 {
            if to_keep_fwd.is_none_or(|k| k > 0)
                && (!self.forward_seqs.is_empty() || !self.common_seqs.is_empty())
            {
                let clip = self.clip_direction(
                    a.seq,
                    a.qual,
                    a.phred,
                    &self.forward_seqs,
                    &self.fast_fwd,
                    scratch,
                );
                to_keep_fwd = min_opt(to_keep_fwd, clip);
            }
        }

        if let Some(b) = r2 {
            if to_keep_rev.is_none_or(|k| k > 0)
                && (!self.reverse_seqs.is_empty() || !self.common_seqs.is_empty())
            {
                let clip = self.clip_direction(
                    b.seq,
                    b.qual,
                    b.phred,
                    &self.reverse_seqs,
                    &self.fast_rev,
                    scratch,
                );
                to_keep_rev = min_opt(to_keep_rev, clip);
            }
        }

        (to_keep_fwd, to_keep_rev)
    }

    pub fn process_single(
        &self,
        seq1: &[u8],
        qual1: &[u8],
        phred1: i32,
        scratch: &mut IlluminaScratch,
    ) -> Option<i32> {
        if self.forward_seqs.is_empty() && self.common_seqs.is_empty() {
            return None;
        }
        self.clip_direction(
            seq1,
            qual1,
            phred1,
            &self.forward_seqs,
            &self.fast_fwd,
            scratch,
        )
    }

    fn clip_direction(
        &self,
        seq: &[u8],
        qual: &[u8],
        phred: i32,
        dir_seqs: &[ClippingSeq],
        fast_idx: &Option<(PigeonholeIndex, Vec<ClippingSeq>)>,
        scratch: &mut IlluminaScratch,
    ) -> Option<i32> {
        if let Some((ref idx, ref short_seqs)) = fast_idx {
            let max_i = seq.len().saturating_sub(self.min_sequence_overlap);
            let scan_res = if let Some(ref lp) = idx.lut_packed {
                simd::scan_pigeonhole_3x5_packed(
                    seq,
                    max_i,
                    lp,
                    &idx.seed_ascii16,
                    &idx.seed_j_off,
                    &idx.seed_adapter_idx,
                    self.seed_max_miss,
                    &mut scratch.hits,
                )
            } else {
                simd::scan_pigeonhole_3x5(
                    seq,
                    max_i,
                    &idx.lut0,
                    &idx.lut1,
                    &idx.lut2,
                    &idx.seed_ascii16,
                    &idx.seed_j_off,
                    &idx.seed_adapter_idx,
                    self.seed_max_miss,
                    &mut scratch.hits,
                )
            };
            if let Some(hit_n) = scan_res {
                let mut best: Option<i32> = None;
                if hit_n > 0 {
                    if scratch.hits.len() > 1 {
                        scratch.hits.sort_unstable();
                        scratch.hits.dedup();
                    }
                    let rlen_i = seq.len() as i32;
                    let min_ov = self.min_sequence_overlap as i32;
                    let min_lik = self.min_sequence_likelihood as f32;
                    for h in &scratch.hits {
                        let adapt = &idx.adapters[h.adapter_idx as usize];
                        let offset = h.offset;
                        let seqlen1 = if offset > 0 { rlen_i - offset } else { rlen_i };
                        let seqlen2 = if offset < 0 {
                            (adapt.len() as i32) + offset
                        } else {
                            adapt.len() as i32
                        };
                        let overlap = seqlen1.min(seqlen2);
                        if overlap > min_ov {
                            let score = calc_simple_diff_quality(
                                seq,
                                qual,
                                phred,
                                adapt,
                                overlap as usize,
                                offset,
                            );
                            if score >= min_lik {
                                best = Some(offset);
                                break;
                            }
                        }
                    }
                }
                if !short_seqs.is_empty() {
                    simd::pack_external(seq, &mut scratch.read_pack);
                    for cs in short_seqs {
                        let clip = self.simple_compare(cs, seq, qual, phred, scratch);
                        best = min_opt(best, clip);
                    }
                }
                return best;
            }
        }

        let mut best: Option<i32> = None;
        simd::pack_external(seq, &mut scratch.read_pack);
        for cs in dir_seqs {
            let clip = self.simple_compare(cs, seq, qual, phred, scratch);
            best = min_opt(best, clip);
        }
        for cs in &self.common_seqs {
            let clip = self.simple_compare(cs, seq, qual, phred, scratch);
            best = min_opt(best, clip);
        }
        best
    }

    fn palindrome_compare(
        &self,
        pp: &PrefixPair,
        r1: ReadSlice<'_>,
        r2: ReadSlice<'_>,
        scratch: &mut IlluminaScratch,
    ) -> Option<i32> {
        let prefix_len = pp.prefix1.len();
        let seqlen1 = r1.seq.len() + prefix_len;
        let seqlen2 = r2.seq.len() + prefix_len;
        if seqlen1 < 16 || seqlen2 < 16 {
            return None;
        }
        let max_bits = self.seed_max_miss * 2;
        let max_count = (seqlen1.max(seqlen2) as i32) - 15 - self.min_prefix;
        let mut count = if prefix_len > 16 {
            (prefix_len - 16) as i32
        } else {
            0
        };

        let mut use_packed = false;
        while count < max_count {
            let hit = if !use_packed {
                let h = simd::find_palindrome_hit_ascii(
                    &pp.prefix1,
                    r1.seq,
                    &pp.prefix2,
                    r2.seq,
                    count,
                    max_count,
                    self.seed_max_miss,
                );
                if h == -2 {
                    use_packed = true;
                    simd::pack_palindrome(&pp.prefix1, r1.seq, false, &mut scratch.pack1);
                    simd::pack_palindrome(&pp.prefix2, r2.seq, true, &mut scratch.pack2);
                    if prefix_len >= scratch.pack1.len() || prefix_len >= scratch.pack2.len() {
                        return None;
                    }
                    simd::find_palindrome_hit(
                        &scratch.pack1,
                        &scratch.pack2,
                        prefix_len,
                        count,
                        max_count,
                        max_bits,
                    )
                } else {
                    h
                }
            } else {
                simd::find_palindrome_hit(
                    &scratch.pack1,
                    &scratch.pack2,
                    prefix_len,
                    count,
                    max_count,
                    max_bits,
                )
            };
            if hit < 0 {
                return None;
            }
            let total_overlap = (hit as usize) + prefix_len + 16;
            let skip1 = total_overlap.saturating_sub(seqlen2);
            let skip2 = total_overlap.saturating_sub(seqlen1);
            let actual_overlap = total_overlap - skip1 - skip2;

            let score = calc_palindrome_diff_quality(
                &pp.prefix1,
                &pp.prefix2,
                r1,
                r2,
                actual_overlap,
                skip1,
                skip2,
            );
            if score >= self.min_palindrome_likelihood as f32 {
                return Some((total_overlap as i32) - (prefix_len as i32) * 2);
            }
            count = hit + 1;
        }
        None
    }

    fn simple_compare(
        &self,
        cs: &ClippingSeq,
        seq: &[u8],
        qual: &[u8],
        phred: i32,
        scratch: &mut IlluminaScratch,
    ) -> Option<i32> {
        let max_bits = self.seed_max_miss * 2;
        let read_len = seq.len();
        let max_i = read_len.saturating_sub(self.min_sequence_overlap);
        if max_i == 0 {
            return None;
        }

        let (num_seeds, fixed_mask, stride) = match cs.kind {
            ClipKind::Short { mask } => {
                let nj = cs.pack.len().saturating_sub(self.min_sequence_overlap);
                (nj, mask, 1i32)
            }
            ClipKind::Medium => (cs.pack.len(), u64::MAX, 1i32),
            ClipKind::Long => (cs.pack.len(), u64::MAX, INTERLEAVE as i32),
        };
        if num_seeds == 0 {
            return None;
        }

        simd::scan_seeds_masked(
            &scratch.read_pack,
            read_len,
            max_i,
            simd::SeedScan {
                adapt_pack: &cs.pack[..num_seeds],
                fixed_mask,
                stride,
                max_bits,
            },
            &mut scratch.offsets,
        );

        if scratch.offsets.is_empty() {
            return None;
        }
        if scratch.offsets.len() > 1 {
            scratch.offsets.sort_unstable();
            scratch.offsets.dedup();
        }

        let adapt_len = cs.seq.len() as i32;
        let rlen_i = read_len as i32;
        let min_ov = self.min_sequence_overlap as i32;
        let min_lik = self.min_sequence_likelihood as f32;

        for idx in 0..scratch.offsets.len() {
            let offset = scratch.offsets[idx];
            let seqlen1 = if offset > 0 { rlen_i - offset } else { rlen_i };
            let seqlen2 = if offset < 0 {
                adapt_len + offset
            } else {
                adapt_len
            };
            let overlap = seqlen1.min(seqlen2);
            if overlap > min_ov {
                let score = calc_simple_diff_quality(
                    seq,
                    qual,
                    phred,
                    &cs.seq,
                    overlap as usize,
                    offset,
                );
                if score >= min_lik {
                    return Some(offset);
                }
            }
        }
        None
    }
}

#[inline]
fn min_opt(a: Option<i32>, b: Option<i32>) -> Option<i32> {
    match (a, b) {
        (None, x) | (x, None) => x,
        (Some(x), Some(y)) => Some(if x < y { x } else { y }),
    }
}

/// Exact Trimmomatic v0.32 palindrome scoring (including integer division `-min(q1, q2) / 10`).
fn calc_palindrome_diff_quality(
    prefix1: &[u8],
    prefix2: &[u8],
    r1: ReadSlice<'_>,
    r2: ReadSlice<'_>,
    overlap: usize,
    skip1: usize,
    skip2: usize,
) -> f32 {
    let plen = prefix1.len();
    let mut total = 0.0f32;
    for i in 0..overlap {
        let p1 = i + skip1;
        let p2 = skip2 + overlap - i - 1;

        let (c1, q1) = if p1 < plen {
            (prefix1[p1], 100i32)
        } else {
            let idx = p1 - plen;
            let b = r1.seq[idx];
            let q = if b == b'N' {
                0
            } else {
                (r1.qual[idx] as i32) - r1.phred
            };
            (b, q)
        };

        let (c2_raw, q2) = if p2 < plen {
            (prefix2[p2], 100i32)
        } else {
            let idx = p2 - plen;
            let b = r2.seq[idx];
            let q = if b == b'N' {
                0
            } else {
                (r2.qual[idx] as i32) - r2.phred
            };
            (b, q)
        };
        let c2 = comp_ch(c2_raw);

        let val = if c1 == b'N' || c2 == b'N' {
            0.0f32
        } else if c1 != c2 {
            let qm = if q1 < q2 { q1 } else { q2 };
            ((-qm) / 10) as f32
        } else {
            LOG10_4
        };
        total += val;
    }
    total
}

/// Exact Trimmomatic v0.32 simple scoring + `calculateMaximumRange`.
/// Note: in v0.32 `ListIterator.previous()` immediately after `next()` returns `val` itself
/// (which is < 0), so the merge check `prev > -val` is always false and the result is the
/// maximum contiguous same-sign run sum (with zeros staying in the current run).
fn calc_simple_diff_quality(
    seq: &[u8],
    qual: &[u8],
    phred: i32,
    adapt: &[u8],
    overlap: usize,
    offset: i32,
) -> f32 {
    let mut pos1 = if offset > 0 { offset as usize } else { 0 };
    let mut pos2 = if offset < 0 { (-offset) as usize } else { 0 };

    let mut accum = 0.0f32;
    let mut max_val = 0.0f32;
    for _ in 0..overlap {
        let c1 = seq[pos1];
        let c2 = adapt[pos2];
        let v = if c1 == b'N' || c2 == b'N' {
            0.0f32
        } else if c1 != c2 {
            let q = (qual[pos1] as i32) - phred;
            ((-q) as f32) / 10.0f32
        } else {
            LOG10_4
        };
        if (accum > 0.0f32 && v < 0.0f32) || (accum < 0.0f32 && v > 0.0f32) {
            if accum > max_val {
                max_val = accum;
            }
            accum = v;
        } else {
            accum += v;
        }
        pos1 += 1;
        pos2 += 1;
    }
    if accum > max_val {
        max_val = accum;
    }
    max_val
}

fn map_clipping_set(map: &HashMap<String, String>, order: &[String]) -> Vec<ClippingSeq> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out = Vec::new();
    for k in order {
        if let Some(seq) = map.get(k) {
            if seen.contains(seq) {
                eprintln!("Skipping duplicate Clipping Sequence: '{}'", seq);
            } else {
                seen.insert(seq.clone());
                out.push(ClippingSeq::new(seq));
            }
        }
    }
    out
}

fn parse_fasta(path: &str) -> io::Result<Vec<(String, String)>> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut records = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_seq = String::new();

    for line_res in reader.lines() {
        let line = line_res?;
        if let Some(rest) = line.strip_prefix('>') {
            if let Some(name) = cur_name.take() {
                records.push((name, std::mem::take(&mut cur_seq)));
            }
            let trimmed = rest.trim();
            let name = trimmed
                .split(['|', ' '])
                .next()
                .unwrap_or("")
                .to_string();
            cur_name = Some(name);
        } else if cur_name.is_some() && !line.starts_with(';') {
            cur_seq.push_str(line.trim());
        }
    }
    if let Some(name) = cur_name {
        records.push((name, cur_seq));
    }
    Ok(records)
}
