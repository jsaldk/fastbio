use crate::cli::Config;
use crate::fastq::read_reference_sequences;
use crate::simd::{self, BbdukKfilterScanResult, BbdukKmerTableView, BbdukKtrimScanResult};

const EMPTY_KEY: u64 = u64::MAX;

#[inline(always)]
pub fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x ^ (x >> 27)
}

#[inline(always)]
pub fn base_to_num0(b: u8) -> u64 {
    match b {
        b'A' | b'a' => 0,
        b'C' | b'c' => 1,
        b'G' | b'g' => 2,
        b'T' | b't' | b'U' | b'u' => 3,
        _ => 0,
    }
}

#[inline(always)]
pub fn base_to_comp0(b: u8) -> u64 {
    match b {
        b'A' | b'a' => 3,
        b'C' | b'c' => 2,
        b'G' | b'g' => 1,
        b'T' | b't' | b'U' | b'u' => 0,
        _ => 0,
    }
}

#[inline(always)]
pub fn is_defined_base(b: u8) -> bool {
    matches!(b, b'A' | b'C' | b'G' | b'T' | b'U' | b'a' | b'c' | b'g' | b't' | b'u')
}

#[allow(dead_code)]
#[inline(always)]
pub fn rcomp_kmer(mut kmer: u64, len: usize) -> u64 {
    let mut rc = 0u64;
    for _ in 0..len {
        let base = kmer & 3;
        rc = (rc << 2) | (3 - base);
        kmer >>= 2;
    }
    rc
}

pub struct KmerTable {
    bloom: Vec<u64>,
    bloom_mask: u64,
    keys: Vec<u64>,
    vals: Vec<u32>,
    table_mask: u64,
    pub stored_kmers: usize,
    #[allow(dead_code)]
    pub ref_reads: u64,
    #[allow(dead_code)]
    pub ref_bases: u64,
    pub ref_kmers: u64,
    pub scaffold_names: Vec<String>,
    #[allow(dead_code)]
    pub scaffold_lengths: Vec<usize>,

    pub k: usize,
    pub mink: usize,
    pub use_short_kmers: bool,
    pub rcomp: bool,
    pub forbid_ns: bool,
    pub qskip: usize,
    pub speed: u8,
    pub qhdist: usize,
    pub qhdist2: usize,

    pub mask: u64,
    pub shift2: u32,
    pub middle_mask: u64,
    pub kmask: u64,
    pub minlen: usize,
    pub minlen2: usize,
    pub length_masks: [u64; 32],
    pub right_masks: [u64; 32],
}

impl KmerTable {
    pub fn build(cfg: &Config) -> Result<Self, String> {
        let k = cfg.k;
        let shift = 2 * k;
        let shift2 = (shift - 2) as u32;
        let mask = if shift >= 64 { u64::MAX } else { (1u64 << shift) - 1 };
        let mut length_masks = [0u64; 32];
        let mut right_masks = [0u64; 32];
        for i in 0..32 {
            length_masks[i] = 1u64 << (2 * i);
            right_masks[i] = if i == 0 { 0 } else { (1u64 << (2 * i)) - 1 };
        }
        let kmask = length_masks[k];
        let middle_mask = if cfg.mask_middle {
            !(3u64 << (2 * (k / 2)))
        } else {
            u64::MAX
        };
        let minlen = k - 1;
        let minlen2 = if cfg.mask_middle { k / 2 } else { k };

        let mut scaffold_names = vec![String::new()]; // index 0 unused; IDs start at 1
        let mut scaffold_lengths = vec![0usize];
        let mut ref_seqs: Vec<(u32, Vec<u8>)> = Vec::new();
        let mut ref_reads = 0u64;
        let mut ref_bases = 0u64;

        for path in &cfg.refs {
            let seqs = read_reference_sequences(path, cfg.trd)?;
            for (name, seq) in seqs {
                let id = scaffold_names.len() as u32;
                ref_reads += 1;
                ref_bases += seq.len() as u64;
                scaffold_names.push(name);
                scaffold_lengths.push(seq.len());
                ref_seqs.push((id, seq));
            }
        }
        for (idx, lit) in cfg.literals.iter().enumerate() {
            let seq = lit.as_bytes().to_vec();
            let id = scaffold_names.len() as u32;
            ref_reads += 1;
            ref_bases += seq.len() as u64;
            scaffold_names.push(format!("literal_{}", idx + 1));
            scaffold_lengths.push(seq.len());
            ref_seqs.push((id, seq));
        }

        if ref_seqs.is_empty() {
            return Ok(Self {
                bloom: vec![0u64; 1],
                bloom_mask: 0,
                keys: vec![EMPTY_KEY; 2],
                vals: vec![0u32; 2],
                table_mask: 1,
                stored_kmers: 0,
                ref_reads: 0,
                ref_bases: 0,
                ref_kmers: 0,
                scaffold_names,
                scaffold_lengths,
                k,
                mink: cfg.mink,
                use_short_kmers: cfg.use_short_kmers,
                rcomp: cfg.rcomp,
                forbid_ns: cfg.forbid_ns,
                qskip: cfg.qskip,
                speed: cfg.speed,
                qhdist: cfg.qhdist,
                qhdist2: cfg.qhdist2,
                mask,
                shift2,
                middle_mask,
                kmask,
                minlen,
                minlen2,
                length_masks,
                right_masks,
            });
        }

        // Estimate key count for initial hash table sizing
        let mut est_raw_kmers: usize = 0;
        let mut est_short_kmers: usize = 0;
        for (_, seq) in &ref_seqs {
            if seq.len() >= k {
                est_raw_kmers += seq.len() - k + 1;
                if cfg.use_short_kmers && cfg.mink < k {
                    est_short_kmers += 2 * (k - cfg.mink);
                }
            }
        }
        let mult_main = match cfg.hdist {
            0 => 1,
            1 => 1 + 3 * k,
            _ => 1 + 3 * k + (9 * k * (k.saturating_sub(1))) / 2,
        };
        let mult_short = match cfg.hdist2 {
            0 => 1,
            1 => 1 + 3 * k,
            _ => 1 + 3 * k + (9 * k * (k.saturating_sub(1))) / 2,
        };
        let est_total = est_raw_kmers
            .saturating_mul(mult_main)
            .saturating_add(est_short_kmers.saturating_mul(mult_short))
            .max(64);
        let init_cap = (est_total.saturating_mul(2))
            .next_power_of_two()
            .clamp(1024, 1 << 26);

        let mut table = Self {
            bloom: Vec::new(),
            bloom_mask: 0,
            keys: vec![EMPTY_KEY; init_cap],
            vals: vec![0u32; init_cap],
            table_mask: (init_cap - 1) as u64,
            stored_kmers: 0,
            ref_reads,
            ref_bases,
            ref_kmers: 0,
            scaffold_names,
            scaffold_lengths,
            k,
            mink: cfg.mink,
            use_short_kmers: cfg.use_short_kmers,
            rcomp: cfg.rcomp,
            forbid_ns: cfg.forbid_ns,
            qskip: cfg.qskip,
            speed: cfg.speed,
            qhdist: cfg.qhdist,
            qhdist2: cfg.qhdist2,
            mask,
            shift2,
            middle_mask,
            kmask,
            minlen,
            minlen2,
            length_masks,
            right_masks,
        };

        let hdist = cfg.hdist;
        let hdist2 = cfg.hdist2;
        let k2 = k - 1;

        for (id, bases) in &ref_seqs {
            if bases.len() < k {
                continue;
            }
            let mut kmer = 0u64;
            let mut rkmer = 0u64;
            let mut len = 0usize;
            for (i, &b) in bases.iter().enumerate() {
                let x = base_to_num0(b);
                let x2 = base_to_comp0(b);
                kmer = ((kmer << 2) | x) & mask;
                rkmer = ((rkmer >> 2) | (x2 << shift2)) & mask;
                if is_defined_base(b) {
                    len += 1;
                } else {
                    len = 0;
                    rkmer = 0;
                }
                if len >= k {
                    table.ref_kmers += 1;
                    table.add_kmer_mutated(kmer, rkmer, k, *id, hdist);
                    if table.use_short_kmers {
                        if i == k2 {
                            // addToMapRightShift: prefixes of ref[0..k]
                            let mut tk = kmer;
                            let mut trk = rkmer;
                            for slen in (table.mink..k).rev() {
                                tk >>= 2;
                                trk &= table.right_masks[slen];
                                table.add_kmer_mutated(tk, trk, slen, *id, hdist2);
                            }
                        }
                        if i == bases.len() - 1 {
                            // addToMapLeftShift: suffixes of ref[len-k..len]
                            let mut tk = kmer;
                            let mut trk = rkmer;
                            for slen in (table.mink..k).rev() {
                                tk &= table.right_masks[slen];
                                trk >>= 2;
                                table.add_kmer_mutated(tk, trk, slen, *id, hdist2);
                            }
                        }
                    }
                }
            }
        }

        table.build_bloom();
        Ok(table)
    }

    #[inline(always)]
    fn to_value(&self, kmer: u64, rkmer: u64, len: usize) -> u64 {
        let val = if self.rcomp && rkmer > kmer { rkmer } else { kmer };
        (val & self.middle_mask) | self.length_masks[len]
    }

    #[inline(always)]
    fn passes_speed(&self, key: u64) -> bool {
        self.speed == 0 || ((key & 0x7fff_ffff_ffff_ffff) % 17) >= (self.speed as u64)
    }

    #[inline(always)]
    fn insert_if_absent(&mut self, key: u64, id: u32) {
        if !self.passes_speed(key) {
            return;
        }
        if (self.stored_kmers + 1) * 10 >= self.keys.len() * 6 {
            self.grow();
        }
        let h = mix64(key);
        let mut idx = (h & self.table_mask) as usize;
        loop {
            let cur = self.keys[idx];
            if cur == key {
                return;
            }
            if cur == EMPTY_KEY {
                self.keys[idx] = key;
                self.vals[idx] = id;
                self.stored_kmers += 1;
                return;
            }
            idx = (idx + 1) & (self.table_mask as usize);
        }
    }

    fn grow(&mut self) {
        let new_cap = self.keys.len() * 2;
        let new_mask = (new_cap - 1) as u64;
        let mut new_keys = vec![EMPTY_KEY; new_cap];
        let mut new_vals = vec![0u32; new_cap];
        for i in 0..self.keys.len() {
            let k = self.keys[i];
            if k != EMPTY_KEY {
                let mut idx = (mix64(k) & new_mask) as usize;
                while new_keys[idx] != EMPTY_KEY {
                    idx = (idx + 1) & (new_mask as usize);
                }
                new_keys[idx] = k;
                new_vals[idx] = self.vals[i];
            }
        }
        self.keys = new_keys;
        self.vals = new_vals;
        self.table_mask = new_mask;
    }

    fn add_kmer_mutated(&mut self, kmer: u64, rkmer: u64, len: usize, id: u32, hdist: usize) {
        let key0 = self.to_value(kmer, rkmer, len);
        self.insert_if_absent(key0, id);
        if hdist == 0 {
            return;
        }
        // Distance 1 mutations
        for i in 0..len {
            let shift = 2 * i;
            let orig = (kmer >> shift) & 3;
            let clear = !(3u64 << shift);
            let rshift = 2 * (len - 1 - i);
            let rclear = !(3u64 << rshift);
            for b in 0..4u64 {
                if b == orig {
                    continue;
                }
                let mk = (kmer & clear) | (b << shift);
                let mrk = (rkmer & rclear) | ((3 - b) << rshift);
                let key1 = self.to_value(mk, mrk, len);
                self.insert_if_absent(key1, id);

                if hdist >= 2 {
                    for i2 in (i + 1)..len {
                        let shift2 = 2 * i2;
                        let orig2 = (mk >> shift2) & 3;
                        let clear2 = !(3u64 << shift2);
                        let rshift2 = 2 * (len - 1 - i2);
                        let rclear2 = !(3u64 << rshift2);
                        for b2 in 0..4u64 {
                            if b2 == orig2 {
                                continue;
                            }
                            let mk2 = (mk & clear2) | (b2 << shift2);
                            let mrk2 = (mrk & rclear2) | ((3 - b2) << rshift2);
                            let key2 = self.to_value(mk2, mrk2, len);
                            self.insert_if_absent(key2, id);
                        }
                    }
                }
            }
        }
    }

    fn build_bloom(&mut self) {
        // 16 bits/key with 4 hash bits per 64-bit block (~0.24% FP rate, ~19x fewer L3/DRAM table misses
        // than the old 8-bits/2-hash filter). Cap at 1 MiB for <= 600K keys (fits in L2/L3 cache).
        let raw_blocks = ((self.stored_kmers.max(64) * 16) / 64)
            .next_power_of_two()
            .max(64);
        let blocks = if self.stored_kmers <= 600_000 {
            raw_blocks.min(131_072) // <= 1 MiB
        } else {
            raw_blocks
        };
        let bloom_mask = (blocks - 1) as u64;
        let mut bloom = vec![0u64; blocks];
        for &k in &self.keys {
            if k != EMPTY_KEY {
                let h = mix64(k);
                let block = (h & bloom_mask) as usize;
                let bmask = (1u64 << ((h >> 32) & 63))
                    | (1u64 << ((h >> 38) & 63))
                    | (1u64 << ((h >> 44) & 63))
                    | (1u64 << ((h >> 50) & 63));
                bloom[block] |= bmask;
            }
        }
        self.bloom = bloom;
        self.bloom_mask = bloom_mask;
    }

    #[inline(always)]
    pub fn as_view(&self) -> BbdukKmerTableView {
        BbdukKmerTableView {
            bloom: self.bloom.as_ptr(),
            bloom_mask: self.bloom_mask,
            keys: self.keys.as_ptr(),
            vals: self.vals.as_ptr(),
            table_mask: self.table_mask,
            mask: self.mask,
            middle_mask: self.middle_mask,
            kmask: self.kmask,
            k: self.k as u32,
            shift2: self.shift2,
            minlen: self.minlen as u32,
            minlen2: self.minlen2 as u32,
            qskip: self.qskip as u32,
            rcomp: self.rcomp as u8,
            forbid_ns: self.forbid_ns as u8,
            speed: self.speed,
        }
    }

    #[inline(always)]
    pub fn lookup_key(&self, key: u64) -> u32 {
        if !self.passes_speed(key) {
            return 0;
        }
        let h = mix64(key);
        let bmask = (1u64 << ((h >> 32) & 63))
            | (1u64 << ((h >> 38) & 63))
            | (1u64 << ((h >> 44) & 63))
            | (1u64 << ((h >> 50) & 63));
        if (self.bloom[(h & self.bloom_mask) as usize] & bmask) != bmask {
            return 0;
        }
        let mut idx = (h & self.table_mask) as usize;
        loop {
            let k = self.keys[idx];
            if k == key {
                return self.vals[idx];
            }
            if k == EMPTY_KEY {
                return 0;
            }
            idx = (idx + 1) & (self.table_mask as usize);
        }
    }

    #[inline]
    pub fn get_value(&self, kmer: u64, rkmer: u64, len: usize, qpos: usize, qhdist: usize) -> u32 {
        if self.qskip > 1 && !qpos.is_multiple_of(self.qskip) {
            return 0;
        }
        let key = self.to_value(kmer, rkmer, len);
        let id = self.lookup_key(key);
        if id > 0 || qhdist == 0 {
            return id;
        }
        // Query Hamming distance recursion
        for j in 0..4u64 {
            for i in 0..len {
                let shift = 2 * i;
                let orig = (kmer >> shift) & 3;
                if j == orig {
                    continue;
                }
                let mk = (kmer & !(3u64 << shift)) | (j << shift);
                let rshift = 2 * (len - 1 - i);
                let mrk = (rkmer & !(3u64 << rshift)) | ((3 - j) << rshift);
                let id2 = self.get_value(mk, mrk, len, qpos, qhdist - 1);
                if id2 > 0 {
                    return id2;
                }
            }
        }
        0
    }

    pub fn scan_ktrim_main(
        &self,
        bases: &[u8],
        start: usize,
        stop: usize,
        early_exit_first: bool,
    ) -> BbdukKtrimScanResult {
        if self.qhdist == 0 {
            let view = self.as_view();
            return simd::ktrim_scan(bases, start, stop, early_exit_first, &view);
        }
        let mut res = BbdukKtrimScanResult {
            found: 0,
            first_id: 0,
            min_loc: 999_999_999,
            max_loc: -1,
        };
        let mut kmer = 0u64;
        let mut rkmer = 0u64;
        let mut len = 0usize;
        for (i, &b) in bases.iter().enumerate().take(stop).skip(start) {
            let x = base_to_num0(b);
            let x2 = base_to_comp0(b);
            kmer = ((kmer << 2) | x) & self.mask;
            rkmer = ((rkmer >> 2) | (x2 << self.shift2)) & self.mask;
            if self.forbid_ns && !is_defined_base(b) {
                len = 0;
                rkmer = 0;
            } else {
                len += 1;
            }
            if len >= self.minlen2 && i >= self.minlen {
                let id = self.get_value(kmer, rkmer, self.k, i, self.qhdist);
                if id > 0 {
                    if res.first_id == 0 {
                        res.first_id = id;
                    }
                    let loc = (i as i32) - (self.k as i32) + 1;
                    if loc < res.min_loc {
                        res.min_loc = loc;
                    }
                    res.max_loc = i as i32;
                    res.found += 1;
                }
            }
        }
        res
    }

    pub fn scan_ktrim_short(
        &self,
        bases: &[u8],
        start: usize,
        stop: usize,
        trim_left: bool,
        trim_right: bool,
    ) -> (u32, u32, i32, i32, i32, i32) {
        let mut found = 0u32;
        let mut first_id = 0u32;
        let mut min_loc = 999_999_999i32;
        let mut min_loc_excl = 999_999_999i32;
        let mut max_loc = -1i32;
        let mut max_loc_excl = -1i32;

        if trim_left {
            let mut kmer = 0u64;
            let mut rkmer = 0u64;
            let mut len = 0usize;
            let lim = self.k.min(stop);
            for (i, &b) in bases.iter().enumerate().take(lim).skip(start) {
                let x = base_to_num0(b);
                let x2 = base_to_comp0(b);
                kmer = ((kmer << 2) | x) & self.mask;
                rkmer |= x2 << (2 * len);
                len += 1;
                if len >= self.mink {
                    let id = self.get_value(kmer, rkmer, len, i, self.qhdist2);
                    if id > 0 {
                        if first_id == 0 {
                            first_id = id;
                        }
                        min_loc = 0;
                        min_loc_excl = min_loc_excl.min((i + 1) as i32);
                        max_loc = max_loc.max(i as i32);
                        max_loc_excl = max_loc_excl.max(0);
                        found += 1;
                    }
                }
            }
        }

        if trim_right {
            let mut kmer = 0u64;
            let mut rkmer = 0u64;
            let mut len = 0usize;
            let lim = stop.saturating_sub(self.k);
            let mut idx = stop;
            while idx > lim {
                idx -= 1;
                let b = bases[idx];
                let x = base_to_num0(b);
                let x2 = base_to_comp0(b);
                kmer |= x << (2 * len);
                rkmer = ((rkmer << 2) | x2) & self.mask;
                len += 1;
                if len >= self.mink {
                    let id = self.get_value(kmer, rkmer, len, idx, self.qhdist2);
                    if id > 0 {
                        if first_id == 0 {
                            first_id = id;
                        }
                        min_loc = idx as i32;
                        min_loc_excl = min_loc_excl.min(bases.len() as i32);
                        max_loc = (bases.len() as i32) - 1;
                        max_loc_excl = max_loc_excl.max((idx as i32) - 1);
                        found += 1;
                    }
                }
            }
        }

        (found, first_id, min_loc, max_loc, min_loc_excl, max_loc_excl)
    }

    pub fn scan_kfilter(
        &self,
        bases: &[u8],
        start: usize,
        stop: usize,
        max_bad_kmers: usize,
    ) -> BbdukKfilterScanResult {
        if self.qhdist == 0 {
            let view = self.as_view();
            return simd::kfilter_scan(bases, start, stop, max_bad_kmers as u32, &view);
        }
        let mut res = BbdukKfilterScanResult {
            found: 0,
            trigger_id: 0,
        };
        let mut kmer = 0u64;
        let mut rkmer = 0u64;
        let mut len = 0usize;
        for (i, &b) in bases.iter().enumerate().take(stop).skip(start) {
            let x = base_to_num0(b);
            let x2 = base_to_comp0(b);
            kmer = ((kmer << 2) | x) & self.mask;
            rkmer = ((rkmer >> 2) | (x2 << self.shift2)) & self.mask;
            if self.forbid_ns && !is_defined_base(b) {
                len = 0;
                rkmer = 0;
            } else {
                len += 1;
            }
            if len >= self.minlen2 && i >= self.minlen {
                let id = self.get_value(kmer, rkmer, self.k, i, self.qhdist);
                if id > 0 {
                    if (res.found as usize) == max_bad_kmers {
                        res.trigger_id = id;
                        res.found += 1;
                        return res;
                    }
                    res.found += 1;
                }
            }
        }
        res
    }
}

pub fn num_valid_kmers(bases: &[u8], k: usize) -> usize {
    if bases.len() < k {
        return 0;
    }
    let mut len = 0usize;
    let mut count = 0usize;
    for &b in bases {
        if is_defined_base(b) {
            len += 1;
            if len >= k {
                count += 1;
            }
        } else {
            len = 0;
        }
    }
    count
}
