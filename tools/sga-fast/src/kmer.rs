use crate::seqio::SeqRecord;
use std::sync::Mutex;

#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
pub fn revcomp_kmer(mut kmer: u64, k: usize) -> u64 {
    let mut rc = 0u64;
    for _ in 0..k {
        rc = (rc << 2) | (3 - (kmer & 3));
        kmer >>= 2;
    }
    rc
}

#[inline]
pub fn canonical(fwd: u64, rev: u64) -> u64 {
    if fwd <= rev { fwd } else { rev }
}

#[inline]
pub fn base_to_2bit(c: u8) -> u8 {
    match c & 0xDF {
        b'A' => 0,
        b'C' => 1,
        b'G' => 2,
        b'T' | b'U' => 3,
        _ => 4,
    }
}

pub fn revcomp_seq(seq: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(seq.len());
    for &b in seq.iter().rev() {
        out.push(match b & 0xDF {
            b'A' => b'T',
            b'C' => b'G',
            b'G' => b'C',
            b'T' | b'U' => b'A',
            _ => b'N',
        });
    }
    out
}

pub fn hash_seq_64(seq: &[u8]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in seq {
        h ^= (b & 0xDF) as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    splitmix64(h)
}

#[inline]
pub fn canonical_seq_hash(seq: &[u8]) -> u64 {
    let h1 = hash_seq_64(seq);
    let mut h2: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in seq.iter().rev() {
        let rc = match b & 0xDF {
            b'A' => b'T',
            b'C' => b'G',
            b'G' => b'C',
            b'T' | b'U' => b'A',
            other => other,
        };
        h2 ^= rc as u64;
        h2 = h2.wrapping_mul(0x0000_0100_0000_01B3);
    }
    let h2 = splitmix64(h2);
    h1.min(h2)
}

const EMPTY_KEY: u64 = u64::MAX;

pub struct KmerShard {
    keys: Vec<u64>,
    vals: Vec<u32>,
    mask: usize,
    len: usize,
}

impl KmerShard {
    pub fn with_capacity(cap_pow2: usize) -> Self {
        let cap = cap_pow2.max(1024).next_power_of_two();
        Self {
            keys: vec![EMPTY_KEY; cap],
            vals: vec![0u32; cap],
            mask: cap - 1,
            len: 0,
        }
    }

    fn grow(&mut self) {
        let new_cap = self.keys.len() * 2;
        let new_mask = new_cap - 1;
        let mut new_keys = vec![EMPTY_KEY; new_cap];
        let mut new_vals = vec![0u32; new_cap];
        for i in 0..self.keys.len() {
            let k = self.keys[i];
            if k != EMPTY_KEY {
                let mut idx = (splitmix64(k) as usize) & new_mask;
                while new_keys[idx] != EMPTY_KEY {
                    idx = (idx + 1) & new_mask;
                }
                new_keys[idx] = k;
                new_vals[idx] = self.vals[i];
            }
        }
        self.keys = new_keys;
        self.vals = new_vals;
        self.mask = new_mask;
    }

    #[inline]
    pub fn inc(&mut self, key: u64) {
        if self.len * 10 >= self.keys.len() * 7 {
            self.grow();
        }
        let mut idx = (splitmix64(key) as usize) & self.mask;
        loop {
            let k = self.keys[idx];
            if k == key {
                self.vals[idx] = self.vals[idx].saturating_add(1);
                return;
            }
            if k == EMPTY_KEY {
                self.keys[idx] = key;
                self.vals[idx] = 1;
                self.len += 1;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    pub fn get(&self, key: u64) -> u32 {
        let mut idx = (splitmix64(key) as usize) & self.mask;
        loop {
            let k = self.keys[idx];
            if k == key {
                return self.vals[idx];
            }
            if k == EMPTY_KEY {
                return 0;
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

pub const N_SHARDS: usize = 64;

pub struct KmerTable {
    shards: Vec<KmerShard>,
    pub k: usize,
}

impl KmerTable {
    pub fn build(records: &[SeqRecord], k: usize, threads: usize) -> Self {
        assert!((1..=31).contains(&k), "k must be in 1..=31");
        let n_threads = threads.max(1).min(records.len().max(1));
        let k_mask: u64 = (1u64 << (2 * k)) - 1;
        let rc_shift: usize = 2 * (k - 1);

        let shard_mutexes: Vec<Mutex<KmerShard>> = (0..N_SHARDS)
            .map(|_| Mutex::new(KmerShard::with_capacity(4096)))
            .collect();

        let chunk_size = (records.len() + n_threads - 1) / n_threads;
        std::thread::scope(|s| {
            for chunk in records.chunks(chunk_size.max(1)) {
                let shard_mutexes = &shard_mutexes;
                s.spawn(move || {
                    let mut local_bufs: Vec<Vec<u64>> = (0..N_SHARDS)
                        .map(|_| Vec::with_capacity(64))
                        .collect();
                    let flush_threshold = 256usize;
                    for rec in chunk {
                        let seq = &rec.seq;
                        if seq.len() < k {
                            continue;
                        }
                        let mut fwd = 0u64;
                        let mut rev = 0u64;
                        let mut valid = 0usize;
                        for &b in seq {
                            let c = base_to_2bit(b);
                            if c < 4 {
                                fwd = ((fwd << 2) | c as u64) & k_mask;
                                rev = (rev >> 2) | (((3 - c) as u64) << rc_shift);
                                valid += 1;
                                if valid >= k {
                                    let ck = canonical(fwd, rev);
                                    let si = (splitmix64(ck) as usize) & (N_SHARDS - 1);
                                    let buf = &mut local_bufs[si];
                                    buf.push(ck);
                                    if buf.len() >= flush_threshold {
                                        let mut g = shard_mutexes[si].lock().unwrap();
                                        for &item in buf.iter() {
                                            g.inc(item);
                                        }
                                        buf.clear();
                                    }
                                }
                            } else {
                                fwd = 0;
                                rev = 0;
                                valid = 0;
                            }
                        }
                    }
                    for (si, buf) in local_bufs.iter_mut().enumerate() {
                        if !buf.is_empty() {
                            let mut g = shard_mutexes[si].lock().unwrap();
                            for &item in buf.iter() {
                                g.inc(item);
                            }
                            buf.clear();
                        }
                    }
                });
            }
        });

        let shards = shard_mutexes
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect();
        Self { shards, k }
    }

    #[inline]
    pub fn get_canonical(&self, ck: u64) -> u32 {
        let si = (splitmix64(ck) as usize) & (N_SHARDS - 1);
        self.shards[si].get(ck)
    }

    #[inline]
    pub fn get_seq(&self, kmer_bytes: &[u8]) -> u32 {
        if kmer_bytes.len() != self.k {
            return 0;
        }
        let mut fwd = 0u64;
        let mut rev = 0u64;
        let rc_shift = 2 * (self.k - 1);
        for &b in kmer_bytes {
            let c = base_to_2bit(b);
            if c >= 4 {
                return 0;
            }
            fwd = (fwd << 2) | c as u64;
            rev = (rev >> 2) | (((3 - c) as u64) << rc_shift);
        }
        self.get_canonical(canonical(fwd, rev))
    }

    pub fn learn_threshold(&self) -> u32 {
        let mut hist = [0u64; 256];
        for sh in &self.shards {
            for i in 0..sh.keys.len() {
                if sh.keys[i] != EMPTY_KEY {
                    let c = (sh.vals[i] as usize).min(255);
                    hist[c] += 1;
                }
            }
        }
        // Find first local minimum after count=1
        let mut best_x = 3usize;
        for x in 2..40 {
            if hist[x] <= hist[x - 1] && hist[x] <= hist[x + 1] {
                best_x = x + 1;
                break;
            }
        }
        (best_x as u32).max(2)
    }
}
