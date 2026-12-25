//! Parallel radix-bucketed CSR + inline-singleton minimizer index with .mmi binary I/O.

use crate::fastx::{encode_seq_nt4, FastxStore, SeqRecord};
use crate::sketch::{sketch_nt4, Minimizer};
use crate::util::par_for;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::Mutex;

pub const MMI_MAGIC: &[u8; 8] = b"MM2FIDX1";
const MMI_VERSION: u32 = 1;
const SINGLETON_BIT: u64 = 1u64 << 63;

#[derive(Clone, Debug)]
pub struct ContigMeta {
    pub name: String,
    pub len: u32,
    pub seq_off: u64,
}

pub struct MinimizerIndex {
    pub k: u8,
    pub w: u8,
    pub hpc: bool,
    pub occ_max: u32,
    pub contigs: Vec<ContigMeta>,
    pub ref_seq: Vec<u8>, // concatenated 0..4 NT4 sequence bytes
    pub ht_mask: usize,
    pub ht_keys: Vec<u64>,
    pub ht_vals: Vec<u64>,
    pub positions: Vec<u64>, // packed (rid << 32) | (pos << 1) | strand
}

#[derive(Clone, Copy)]
pub enum LookupHit<'a> {
    None,
    Filtered,
    Single(u64),
    Multi(&'a [u64]),
}

impl MinimizerIndex {
    #[inline]
    pub fn pack_val(rid: u32, pos: u32, strand: u8) -> u64 {
        ((rid as u64) << 32) | ((pos as u64) << 1) | ((strand as u64) & 1)
    }

    #[inline]
    pub fn unpack_val(val: u64) -> (u32, u32, u8) {
        let rid = ((val >> 32) & 0x7FFF_FFFF) as u32;
        let pos = ((val >> 1) & 0x7FFF_FFFF) as u32;
        let strand = (val & 1) as u8;
        (rid, pos, strand)
    }

    #[inline]
    pub fn contig_seq(&self, rid: usize) -> &[u8] {
        let m = &self.contigs[rid];
        let s = m.seq_off as usize;
        &self.ref_seq[s..s + m.len as usize]
    }

    /// O(1) inline-singleton lookup in the flat open-addressing table.
    #[inline]
    pub fn lookup(&self, hash: u64) -> LookupHit<'_> {
        let mask = self.ht_mask;
        let mut slot = (hash as usize) & mask;
        loop {
            let k = unsafe { *self.ht_keys.get_unchecked(slot) };
            if k == hash {
                let v = unsafe { *self.ht_vals.get_unchecked(slot) };
                if (v & SINGLETON_BIT) != 0 {
                    return LookupHit::Single(v & !SINGLETON_BIT);
                }
                let cnt = (v & 0xFFFF_FFFF) as usize;
                if cnt == 0 {
                    return LookupHit::Filtered;
                }
                let off = (v >> 32) as usize;
                return LookupHit::Multi(&self.positions[off..off + cnt]);
            }
            if k == u64::MAX {
                return LookupHit::None;
            }
            slot = (slot + 1) & mask;
        }
    }

    /// Build a deterministic minimizer index from a zero-copy `FastxStore`.
    pub fn build_from_store(
        store: &FastxStore,
        k: usize,
        w: usize,
        hpc: bool,
        occ_frac: f64,
        max_occ_override: Option<u32>,
        n_threads: usize,
    ) -> Self {
        let mut contigs = Vec::with_capacity(store.len());
        let mut total_len = 0usize;
        for rid in 0..store.len() {
            let slen = store.seq(rid).len();
            contigs.push(ContigMeta {
                name: store.name(rid).to_string(),
                len: slen as u32,
                seq_off: total_len as u64,
            });
            total_len += slen;
        }
        let mut ref_seq = vec![0u8; total_len];

        let ref_ptr = ref_seq.as_mut_ptr() as usize;
        par_for(store.len(), 1, n_threads, |rid| {
            let off = contigs[rid].seq_off as usize;
            let src = store.seq(rid);
            let dst = unsafe {
                std::slice::from_raw_parts_mut((ref_ptr as *mut u8).add(off), src.len())
            };
            let tbl = &crate::fastx::NT4_TABLE;
            for (d, &b) in dst.iter_mut().zip(src.iter()) {
                *d = tbl[b as usize];
            }
        });
        Self::build_from_encoded(contigs, ref_seq, k, w, hpc, occ_frac, max_occ_override, n_threads)
    }

    /// Build a deterministic minimizer index from reference FASTA/FASTQ records.
    /// Produces bit-identical index regardless of `n_threads`.
    pub fn build(
        records: &[SeqRecord],
        k: usize,
        w: usize,
        hpc: bool,
        occ_frac: f64,
        max_occ_override: Option<u32>,
        n_threads: usize,
    ) -> Self {
        let mut contigs = Vec::with_capacity(records.len());
        let mut total_len = 0usize;
        for rec in records {
            contigs.push(ContigMeta {
                name: rec.name.clone(),
                len: rec.seq.len() as u32,
                seq_off: total_len as u64,
            });
            total_len += rec.seq.len();
        }
        let mut ref_seq = vec![0u8; total_len];

        let ref_ptr = ref_seq.as_mut_ptr() as usize;
        par_for(records.len(), 1, n_threads, |rid| {
            let off = contigs[rid].seq_off as usize;
            let src = &records[rid].seq;
            let dst = unsafe {
                std::slice::from_raw_parts_mut((ref_ptr as *mut u8).add(off), src.len())
            };
            let tbl = &crate::fastx::NT4_TABLE;
            for (d, &b) in dst.iter_mut().zip(src.iter()) {
                *d = tbl[b as usize];
            }
        });
        Self::build_from_encoded(contigs, ref_seq, k, w, hpc, occ_frac, max_occ_override, n_threads)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_from_encoded(
        contigs: Vec<ContigMeta>,
        ref_seq: Vec<u8>,
        k: usize,
        w: usize,
        hpc: bool,
        occ_frac: f64,
        max_occ_override: Option<u32>,
        n_threads: usize,
    ) -> Self {

        // Build deterministic sketching tasks: split large contigs into 1 Mbp chunks
        // Wait: to keep window boundaries 100% identical to full-contig sketching while
        // still getting full parallelism on single-contig genomes, we sketch each contig
        // whole if n_contigs >= n_threads, OR chunk with exact (k + w) overlap and dedup by pos!
        const CHUNK_BP: usize = 1_000_000;
        let overlap = if hpc { (k + w) * 8 } else { k + w + 2 };

        struct SketchTask {
            rid: u32,
            start: usize,
            end: usize,
            keep_from: usize,
        }
        let mut tasks = Vec::new();
        for (rid, m) in contigs.iter().enumerate() {
            let clen = m.len as usize;
            if clen < k {
                continue;
            }
            if hpc || clen <= CHUNK_BP {
                tasks.push(SketchTask {
                    rid: rid as u32,
                    start: 0,
                    end: clen,
                    keep_from: 0,
                });
            } else {
                let mut pos = 0usize;
                while pos < clen {
                    let keep_from = pos;
                    let start = pos.saturating_sub(overlap);
                    let end = (pos + CHUNK_BP).min(clen);
                    tasks.push(SketchTask {
                        rid: rid as u32,
                        start,
                        end,
                        keep_from,
                    });
                    pos += CHUNK_BP;
                }
            }
        }

        // 256 radix buckets protected by per-bucket mutexes. Each worker thread reuses
        // its own local bucket vectors and flushes once when finished (zero per-task allocs!).
        let buckets: Vec<Mutex<Vec<(u64, u64)>>> =
            (0..256).map(|_| Mutex::new(Vec::new())).collect();
        let next_task = std::sync::atomic::AtomicUsize::new(0);
        let t_workers = n_threads.max(1).min(tasks.len().max(1));

        std::thread::scope(|s| {
            for _ in 0..t_workers {
                let next_ref = &next_task;
                let tasks_ref = &tasks;
                let contigs_ref = &contigs;
                let ref_seq_ref = &ref_seq;
                let buckets_ref = &buckets;
                s.spawn(move || {
                    let mut mins: Vec<Minimizer> = Vec::new();
                    let mut local: Vec<Vec<(u64, u64)>> = (0..256).map(|_| Vec::new()).collect();
                    loop {
                        let ti = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if ti >= tasks_ref.len() {
                            break;
                        }
                        let t = &tasks_ref[ti];
                        let m = &contigs_ref[t.rid as usize];
                        let slice =
                            &ref_seq_ref[m.seq_off as usize + t.start..m.seq_off as usize + t.end];
                        sketch_nt4(slice, k, w, hpc, &mut mins);

                        for mn in mins.iter() {
                            let abs_pos = t.start + mn.pos as usize;
                            if t.keep_from > 0 && abs_pos < t.keep_from {
                                continue;
                            }
                            let val = Self::pack_val(t.rid, abs_pos as u32, mn.strand);
                            let b = (mn.hash & 255) as usize;
                            local[b].push((mn.hash, val));
                        }
                    }
                    for (b, lv) in local.iter_mut().enumerate() {
                        if !lv.is_empty() {
                            let mut g = buckets_ref[b].lock().unwrap();
                            if g.is_empty() {
                                std::mem::swap(&mut *g, lv);
                            } else {
                                g.extend_from_slice(lv);
                            }
                        }
                    }
                });
            }
        });

        // Sort each of the 256 buckets in parallel by (hash, val) and compute per-bucket distinct counts
        let mut bucket_vecs: Vec<Vec<(u64, u64)>> = buckets
            .into_iter()
            .map(|m| m.into_inner().unwrap())
            .collect();

        let bucket_freqs: Vec<Mutex<Vec<u32>>> =
            (0..256).map(|_| Mutex::new(Vec::new())).collect();

        let bv_ptr = bucket_vecs.as_mut_ptr() as usize;
        par_for(256, 4, n_threads, |b| {
            let v = unsafe { &mut *(bv_ptr as *mut Vec<(u64, u64)>).add(b) };
            v.sort_unstable();
            v.dedup();
            let mut freqs = Vec::new();
            let mut i = 0;
            while i < v.len() {
                let h = v[i].0;
                let mut j = i + 1;
                while j < v.len() && v[j].0 == h {
                    j += 1;
                }
                freqs.push((j - i) as u32);
                i = j;
            }
            *bucket_freqs[b].lock().unwrap() = freqs;
        });

        let mut total_pos_est = 0usize;
        let mut all_freqs: Vec<u32> = Vec::new();
        for bf in bucket_freqs {
            let f = bf.into_inner().unwrap();
            for &c in &f {
                if c > 1 {
                    total_pos_est += c as usize;
                }
            }
            all_freqs.extend_from_slice(&f);
        }
        let n_distinct = all_freqs.len();

        let occ_max: u32 = if let Some(cap) = max_occ_override {
            cap.max(1)
        } else if n_distinct == 0 || occ_frac <= 0.0 {
            u32::MAX
        } else {
            all_freqs.sort_unstable();
            let idx = (((1.0 - occ_frac.clamp(0.0, 0.9999)) * (n_distinct as f64)).floor()
                as usize)
                .min(n_distinct - 1);
            // Floor at 50 to avoid filtering valid low-copy repeats on small genomes
            all_freqs[idx].max(50)
        };
        drop(all_freqs);

        // Allocate flat open-addressing hash table (load factor <= 0.5 for fast probing)
        let mut cap = 1024usize;
        while cap < n_distinct.saturating_mul(2).saturating_add(64) {
            cap <<= 1;
        }
        let ht_mask = cap - 1;
        let mut ht_keys = vec![u64::MAX; cap];
        let mut ht_vals = vec![0u64; cap];
        let mut positions: Vec<u64> = Vec::with_capacity(total_pos_est.min(bucket_vecs.iter().map(|v| v.len()).sum::<usize>()));

        for v in &mut bucket_vecs {
            let mut i = 0;
            while i < v.len() {
                let h = v[i].0;
                let mut j = i + 1;
                while j < v.len() && v[j].0 == h {
                    j += 1;
                }
                let cnt = j - i;
                let mut slot = (h as usize) & ht_mask;
                while ht_keys[slot] != u64::MAX {
                    slot = (slot + 1) & ht_mask;
                }
                ht_keys[slot] = h;
                if cnt == 1 {
                    ht_vals[slot] = SINGLETON_BIT | v[i].1;
                } else if cnt as u32 > occ_max {
                    ht_vals[slot] = 0; // filtered repetitive minimizer
                } else {
                    let off = positions.len() as u64;
                    for item in &v[i..j] {
                        positions.push(item.1);
                    }
                    ht_vals[slot] = (off << 32) | (cnt as u64);
                }
                i = j;
            }
            // Free bucket memory as soon as it is inserted into the table.
            *v = Vec::new();
        }

        Self {
            k: k as u8,
            w: w as u8,
            hpc,
            occ_max,
            contigs,
            ref_seq,
            ht_mask,
            ht_keys,
            ht_vals,
            positions,
        }
    }

    pub fn is_mmi_file(path: &Path) -> bool {
        if let Ok(mut f) = File::open(path) {
            let mut magic = [0u8; 8];
            if f.read_exact(&mut magic).is_ok() {
                return &magic == MMI_MAGIC;
            }
        }
        false
    }

    pub fn save_mmi(&self, path: &Path) -> Result<(), String> {
        let f = File::create(path)
            .map_err(|e| format!("cannot create index '{}': {e}", path.display()))?;
        let mut w = BufWriter::new(f);

        let write_u32 = |w: &mut BufWriter<File>, v: u32| -> Result<(), String> {
            w.write_all(&v.to_le_bytes())
                .map_err(|e| format!("write error: {e}"))
        };
        let write_u64 = |w: &mut BufWriter<File>, v: u64| -> Result<(), String> {
            w.write_all(&v.to_le_bytes())
                .map_err(|e| format!("write error: {e}"))
        };

        w.write_all(MMI_MAGIC)
            .map_err(|e| format!("write error: {e}"))?;
        write_u32(&mut w, MMI_VERSION)?;
        w.write_all(&[self.k, self.w, if self.hpc { 1 } else { 0 }, 0])
            .map_err(|e| format!("write error: {e}"))?;
        write_u32(&mut w, self.occ_max)?;

        write_u64(&mut w, self.contigs.len() as u64)?;
        for c in &self.contigs {
            let nb = c.name.as_bytes();
            write_u32(&mut w, nb.len() as u32)?;
            w.write_all(nb).map_err(|e| format!("write error: {e}"))?;
            write_u32(&mut w, c.len)?;
            write_u64(&mut w, c.seq_off)?;
        }

        write_u64(&mut w, self.ref_seq.len() as u64)?;
        w.write_all(&self.ref_seq)
            .map_err(|e| format!("write error: {e}"))?;

        write_u64(&mut w, self.ht_keys.len() as u64)?;
        write_u64_slice(&mut w, &self.ht_keys)?;
        write_u64_slice(&mut w, &self.ht_vals)?;

        write_u64(&mut w, self.positions.len() as u64)?;
        write_u64_slice(&mut w, &self.positions)?;

        w.flush().map_err(|e| format!("flush error: {e}"))?;
        Ok(())
    }

    pub fn load_mmi(path: &Path) -> Result<Self, String> {
        let f = File::open(path)
            .map_err(|e| format!("cannot open index '{}': {e}", path.display()))?;
        let mut r = BufReader::new(f);

        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)
            .map_err(|e| format!("truncated index '{}': {e}", path.display()))?;
        if &magic != MMI_MAGIC {
            return Err(format!("invalid .mmi index magic in '{}'", path.display()));
        }
        let ver = read_u32(&mut r)?;
        if ver != MMI_VERSION {
            return Err(format!("unsupported .mmi version {}", ver));
        }
        let mut hdr = [0u8; 4];
        r.read_exact(&mut hdr)
            .map_err(|e| format!("truncated index header: {e}"))?;
        let k = hdr[0];
        let w = hdr[1];
        let hpc = hdr[2] != 0;
        let occ_max = read_u32(&mut r)?;

        let n_contigs = read_u64(&mut r)? as usize;
        let mut contigs = Vec::with_capacity(n_contigs);
        for _ in 0..n_contigs {
            let nlen = read_u32(&mut r)? as usize;
            let mut nbuf = vec![0u8; nlen];
            r.read_exact(&mut nbuf)
                .map_err(|e| format!("truncated contig name: {e}"))?;
            let name = String::from_utf8_lossy(&nbuf).into_owned();
            let len = read_u32(&mut r)?;
            let seq_off = read_u64(&mut r)?;
            contigs.push(ContigMeta { name, len, seq_off });
        }

        let seq_len = read_u64(&mut r)? as usize;
        let mut ref_seq = vec![0u8; seq_len];
        r.read_exact(&mut ref_seq)
            .map_err(|e| format!("truncated ref_seq: {e}"))?;

        let ht_cap = read_u64(&mut r)? as usize;
        if ht_cap == 0 || (ht_cap & (ht_cap - 1)) != 0 {
            return Err("corrupted .mmi hash table capacity".into());
        }
        let ht_keys = read_u64_vec(&mut r, ht_cap)?;
        let ht_vals = read_u64_vec(&mut r, ht_cap)?;

        let pos_len = read_u64(&mut r)? as usize;
        let positions = read_u64_vec(&mut r, pos_len)?;

        Ok(Self {
            k,
            w,
            hpc,
            occ_max,
            contigs,
            ref_seq,
            ht_mask: ht_cap - 1,
            ht_keys,
            ht_vals,
            positions,
        })
    }
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| format!("read error: {e}"))?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| format!("read error: {e}"))?;
    Ok(u64::from_le_bytes(b))
}

fn write_u64_slice<W: Write>(w: &mut W, slice: &[u64]) -> Result<(), String> {
    #[cfg(target_endian = "little")]
    {
        let bytes = unsafe {
            std::slice::from_raw_parts(slice.as_ptr() as *const u8, slice.len() * 8)
        };
        w.write_all(bytes).map_err(|e| format!("write error: {e}"))
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &v in slice {
            w.write_all(&v.to_le_bytes())
                .map_err(|e| format!("write error: {e}"))?;
        }
        Ok(())
    }
}

fn read_u64_vec<R: Read>(r: &mut R, len: usize) -> Result<Vec<u64>, String> {
    let mut v = vec![0u64; len];
    #[cfg(target_endian = "little")]
    {
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, len * 8)
        };
        r.read_exact(bytes).map_err(|e| format!("read error: {e}"))?;
        Ok(v)
    }
    #[cfg(not(target_endian = "little"))]
    {
        for slot in &mut v {
            *slot = read_u64(r)?;
        }
        Ok(v)
    }
}

/// Helper to encode a query ASCII slice into NT4 quickly.
#[inline]
pub fn encode_query_nt4(ascii: &[u8]) -> Vec<u8> {
    let mut v = Vec::new();
    encode_seq_nt4(ascii, &mut v);
    v
}
