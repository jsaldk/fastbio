// MIT, see LICENSE. Replace collect_candidates_into in a scratch copy of
// snap-fast. Keep stock codecs, scoring, SIMD dispatch and SAM generation.
pub fn collect_candidates_into(
    idx: &GenomeIndex,
    enc: &[u8],
    _enc_rc: &[u8],
    args: &AlignArgs,
    counts: &mut Vec<(u64, bool, u32)>,
    out: &mut Vec<(u64, bool, u32)>,
) {
    out.clear();
    counts.clear();
    let k = idx.seed_size;
    if enc.len() < args.min_read_len || enc.len() < k {
        return;
    }
    let n = seed_count_for(enc.len(), k, args);
    let last = enc.len() - k;
    let mut previous = None;
    let mut packed = Vec::with_capacity(n * 2);
    for seed in 0..n {
        let start = seed * last / (n - 1).max(1);
        if previous == Some(start) {
            continue;
        }
        previous = Some(start);
        if let Some((f, r)) = extract_seed_pair(enc, start, k) {
            for (key, offset, strand) in [(f, start, 0), (r, last - start, 1)] {
                let mut vote = |pos: u64| {
                    if pos >= offset as u64 {
                        packed.push((pos - offset as u64) * 2 + strand);
                    }
                };
                match idx.lookup(key) {
                    SeedHits::Single(p) => vote(p),
                    SeedHits::Multi(ps) if ps.len() <= args.max_hits => {
                        for &p in ps { vote(p as u64); }
                    }
                    _ => {}
                }
            }
        }
    }
    packed.sort_unstable();
    let mut p = 0;
    while p < packed.len() {
        let start = p;
        let key = packed[p];
        while p < packed.len() && packed[p] == key { p += 1; }
        let count = p - start;
        if count >= args.min_seed_matches {
            counts.push((key >> 1, key & 1 != 0, count as u32));
        }
    }
    counts.sort_unstable_by_key(|&(pos, rc, count)| (std::cmp::Reverse(count), pos, rc));
    for &(pos, rc, count) in counts.iter() {
        if out.iter().any(|&(p, r, _)| r == rc && pos.abs_diff(p) <= 3) {
            continue;
        }
        out.push((pos, rc, count));
        if out.len() == 128 { break; }
    }
}

// Bounded to this single CPU stream. Verify every byte on collisions. The
// SAM writer always receives the current name, sequence and quality fields.
pub struct Cache(Vec<Option<(Vec<u8>, AlignResult)>>);

impl Cache {
    pub fn new() -> Self {
        Self(vec![None; 512])
    }

    pub fn get(&mut self, seq: &[u8], score: impl FnOnce() -> AlignResult) -> AlignResult {
        let hash = seq.iter().fold(0usize, |h, &b| h.wrapping_mul(131).wrapping_add(b as usize));
        let slot = &mut self.0[hash & 511];
        if let Some((key, result)) = slot.as_ref() {
            if key.as_slice() == seq { return result.clone(); }
        }
        let result = score();
        *slot = Some((seq.to_vec(), result.clone()));
        result
    }
}
