use crate::cli::Strand;
use crate::index::KallistoIndex;
use crate::io::{BoundedQueue, FastqReader, QueueCloseGuard, ReadBatch};
use crate::kmer::{canon_from_enc, kmer_from_enc, kmer_from_enc_clean, revcomp_kmer};
use crate::simd::{encode_2bit, intersect_u32, probe_batch, EMPTY_KEY, MISS_CONTIG};
use std::collections::HashMap;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;

pub const MAX_FRAG_LEN: usize = 1000;
const BATCH_READS: usize = 4096;
const MINI_BATCH: usize = 64;

#[derive(Clone, Copy, Debug)]
struct HitInfo {
    contig_id: u32,
    cpos: u32,
    rpos: u32,
    read_on_contig_fwd: bool,
}

pub struct PseudoResult {
    pub n_processed: u64,
    pub n_pseudoaligned: u64,
    pub n_unique: u64,
    pub static_ec_counts: Vec<u64>,
    pub dynamic_ecs: Vec<(Vec<u32>, u64)>,
    pub fld: Vec<u64>,
    pub obs_bias_hex: [u64; 4096],
}

struct WorkerState {
    n_processed: u64,
    n_pseudoaligned: u64,
    n_unique: u64,
    static_ec_counts: Vec<u64>,
    dynamic_ecs: HashMap<Vec<u32>, u64>,
    fld: Vec<u64>,
    obs_bias_hex: [u64; 4096],

    enc_buf: Vec<u8>,
    enc_offsets: Vec<usize>,
    read_clean: Vec<bool>,
    first_pos: Vec<u32>,
    first_kmers: Vec<u64>,
    first_sense: Vec<u8>,
    first_contig: Vec<u32>,
    first_pos_sense: Vec<u32>,

    hits1: Vec<HitInfo>,
    hits2: Vec<HitInfo>,
    ec_buf_a: Vec<u32>,
    ec_buf_b: Vec<u32>,
    ec_buf_c: Vec<u32>,
}

impl WorkerState {
    fn new(num_static_ecs: usize) -> Self {
        Self {
            n_processed: 0,
            n_pseudoaligned: 0,
            n_unique: 0,
            static_ec_counts: vec![0u64; num_static_ecs],
            dynamic_ecs: HashMap::new(),
            fld: vec![0u64; MAX_FRAG_LEN],
            obs_bias_hex: [0u64; 4096],
            enc_buf: vec![0u8; MINI_BATCH * 2 * 256],
            enc_offsets: Vec::with_capacity(MINI_BATCH * 2 + 1),
            read_clean: Vec::with_capacity(MINI_BATCH * 2),
            first_pos: Vec::with_capacity(MINI_BATCH * 2),
            first_kmers: Vec::with_capacity(MINI_BATCH * 2),
            first_sense: Vec::with_capacity(MINI_BATCH * 2),
            first_contig: Vec::with_capacity(MINI_BATCH * 2),
            first_pos_sense: Vec::with_capacity(MINI_BATCH * 2),
            hits1: Vec::with_capacity(16),
            hits2: Vec::with_capacity(16),
            ec_buf_a: Vec::with_capacity(256),
            ec_buf_b: Vec::with_capacity(256),
            ec_buf_c: Vec::with_capacity(256),
        }
    }

    fn merge_from(&mut self, other: WorkerState) {
        self.n_processed += other.n_processed;
        self.n_pseudoaligned += other.n_pseudoaligned;
        self.n_unique += other.n_unique;
        for (dst, src) in self
            .static_ec_counts
            .iter_mut()
            .zip(other.static_ec_counts.iter())
        {
            *dst += *src;
        }
        for (k, v) in other.dynamic_ecs {
            *self.dynamic_ecs.entry(k).or_insert(0) += v;
        }
        for (dst, src) in self.fld.iter_mut().zip(other.fld.iter()) {
            *dst += *src;
        }
        for i in 0..4096 {
            self.obs_bias_hex[i] += other.obs_bias_hex[i];
        }
    }
}

#[inline(always)]
fn find_first_kmer(enc: &[u8], k: u32) -> Option<(u32, u64, u8)> {
    let k_usize = k as usize;
    let len = enc.len();
    if len < k_usize {
        return None;
    }
    let mask = (1u64 << (2 * k)) - 1;
    let rev_shift = 2 * (k - 1);
    let mut fwd = 0u64;
    let mut rev = 0u64;
    let mut valid_run = 0u32;

    for i in 0..len {
        let b = unsafe { *enc.get_unchecked(i) };
        if b < 4 {
            fwd = ((fwd << 2) | (b as u64)) & mask;
            rev = (rev >> 2) | (((b ^ 3) as u64) << rev_shift);
            valid_run += 1;
            if valid_run == k {
                let pos = (i + 1 - k_usize) as u32;
                return if fwd <= rev {
                    Some((pos, fwd, 1))
                } else {
                    Some((pos, rev, 0))
                };
            }
        } else {
            fwd = 0;
            rev = 0;
            valid_run = 0;
        }
    }
    None
}

#[inline(always)]
fn find_first_kmer_clean(enc: &[u8], k: u32) -> Option<(u32, u64, u8)> {
    let k_usize = k as usize;
    if enc.len() < k_usize {
        return None;
    }
    let fwd = kmer_from_enc_clean(unsafe { enc.get_unchecked(..k_usize) });
    let rev = revcomp_kmer(fwd, k);
    if fwd <= rev {
        Some((0, fwd, 1))
    } else {
        Some((0, rev, 0))
    }
}

#[inline(always)]
fn kmer_matches_contig_clean(
    index: &KallistoIndex,
    enc: &[u8],
    rpos: usize,
    seq_base_offset: u64,
    cpos: u32,
    k: u32,
    read_on_contig_fwd: bool,
) -> bool {
    let k_usize = k as usize;
    let read_fwd = kmer_from_enc_clean(unsafe { enc.get_unchecked(rpos..rpos + k_usize) });
    let contig_fwd = index.get_contig_kmer_fwd(seq_base_offset + cpos as u64, k);
    if read_on_contig_fwd {
        read_fwd == contig_fwd
    } else {
        revcomp_kmer(read_fwd, k) == contig_fwd
    }
}

#[inline(always)]
fn kmer_matches_contig(
    index: &KallistoIndex,
    enc: &[u8],
    rpos: usize,
    seq_base_offset: u64,
    cpos: u32,
    k: u32,
    read_on_contig_fwd: bool,
) -> bool {
    let k_usize = k as usize;
    let Some(read_fwd) = kmer_from_enc(&enc[rpos..rpos + k_usize]) else {
        return false;
    };
    let contig_fwd = index.get_contig_kmer_fwd(seq_base_offset + cpos as u64, k);
    if read_on_contig_fwd {
        read_fwd == contig_fwd
    } else {
        revcomp_kmer(read_fwd, k) == contig_fwd
    }
}

#[allow(clippy::too_many_arguments)]
fn align_single_read(
    index: &KallistoIndex,
    enc: &[u8],
    is_clean: bool,
    first_pos: u32,
    first_sense: u8,
    first_contig: u32,
    first_ps: u32,
    hits_out: &mut Vec<HitInfo>,
) {
    hits_out.clear();
    let k = index.k;
    let k_usize = k as usize;
    let len = enc.len();
    if len < k_usize || first_pos == u32::MAX {
        return;
    }
    let last_kmer_pos = len - k_usize;
    let contigs = index.contigs();
    let mask = (1u64 << (2 * k)) - 1;
    let rev_shift = 2 * (k - 1);

    let mut pos = first_pos as usize;
    let mut use_preprobed = true;
    // Rolling forward/revcomp k-mer cache valid when `roll_pos == pos` (clean reads only).
    let mut roll_pos = usize::MAX;
    let mut roll_fwd = 0u64;
    let mut roll_rev = 0u64;

    while pos <= last_kmer_pos {
        let hit_opt = if use_preprobed {
            use_preprobed = false;
            if first_contig != MISS_CONTIG {
                Some((
                    first_contig,
                    first_ps & 0x7FFF_FFFF,
                    (first_ps >> 31) != 0,
                    first_sense != 0,
                ))
            } else {
                None
            }
        } else if is_clean {
            if roll_pos + 1 == pos {
                let b = unsafe { *enc.get_unchecked(pos + k_usize - 1) } as u64;
                roll_fwd = ((roll_fwd << 2) | b) & mask;
                roll_rev = (roll_rev >> 2) | ((b ^ 3) << rev_shift);
                roll_pos = pos;
            } else {
                roll_fwd = kmer_from_enc_clean(unsafe { enc.get_unchecked(pos..pos + k_usize) });
                roll_rev = revcomp_kmer(roll_fwd, k);
                roll_pos = pos;
            }
            let (canon, r_sense) = if roll_fwd <= roll_rev {
                (roll_fwd, true)
            } else {
                (roll_rev, false)
            };
            index
                .lookup_kmer(canon)
                .map(|(cid, cpos, c_sense)| (cid, cpos, c_sense, r_sense))
        } else if let Some((canon, r_sense)) = canon_from_enc(&enc[pos..pos + k_usize], k) {
            index
                .lookup_kmer(canon)
                .map(|(cid, cpos, c_sense)| (cid, cpos, c_sense, r_sense))
        } else {
            if let Some(rel_bad) = enc[pos..pos + k_usize].iter().rposition(|&b| b >= 4) {
                pos += rel_bad + 1;
            } else {
                pos += 1;
            }
            continue;
        };

        let Some((cid, cpos, c_sense, r_sense)) = hit_opt else {
            pos += 1;
            continue;
        };

        let read_on_contig_fwd = r_sense == c_sense;
        let meta = unsafe { *contigs.get_unchecked(cid as usize) };

        if !hits_out.iter().any(|h| h.contig_id == cid) {
            hits_out.push(HitInfo {
                contig_id: cid,
                cpos,
                rpos: pos as u32,
                read_on_contig_fwd,
            });
        }

        let rem_contig = if read_on_contig_fwd {
            meta.len_kmers - 1 - cpos
        } else {
            cpos
        } as usize;
        let rem_read = last_kmer_pos - pos;
        let jump = rem_contig.min(rem_read);

        if jump > 0 {
            let mut all_match = true;
            let mut verified = 0usize;
            let mut chk = k_usize.min(jump);
            loop {
                let chk_rpos = pos + chk;
                let chk_cpos = if read_on_contig_fwd {
                    cpos + chk as u32
                } else {
                    cpos - chk as u32
                };
                let ok = if is_clean {
                    kmer_matches_contig_clean(
                        index,
                        enc,
                        chk_rpos,
                        meta.seq_base_offset,
                        chk_cpos,
                        k,
                        read_on_contig_fwd,
                    )
                } else {
                    kmer_matches_contig(
                        index,
                        enc,
                        chk_rpos,
                        meta.seq_base_offset,
                        chk_cpos,
                        k,
                        read_on_contig_fwd,
                    )
                };
                if !ok {
                    all_match = false;
                    break;
                }
                verified = chk;
                if chk == jump {
                    break;
                }
                chk = (chk + k_usize).min(jump);
            }
            if all_match {
                pos = pos + jump + 1;
                continue;
            }
            let mut step = verified + 1;
            while step < jump {
                let r_base = unsafe { *enc.get_unchecked(pos + k_usize - 1 + step) };
                if !is_clean && r_base >= 4 {
                    break;
                }
                let c_base = if read_on_contig_fwd {
                    index.get_contig_base(
                        meta.seq_base_offset + (cpos as u64) + (k_usize - 1 + step) as u64,
                    )
                } else {
                    let c_idx = (cpos as u64).checked_sub(step as u64).unwrap_or(u64::MAX);
                    if c_idx == u64::MAX {
                        break;
                    }
                    index.get_contig_base(meta.seq_base_offset + c_idx) ^ 3
                };
                if r_base != c_base {
                    break;
                }
                step += 1;
            }
            pos += step;
        } else {
            pos += 1;
        }
    }
}

fn intersect_hits(
    index: &KallistoIndex,
    hits: &[HitInfo],
    out_ec: &mut Vec<u32>,
    tmp_ec: &mut Vec<u32>,
) -> Result<Option<u32>, ()> {
    if hits.is_empty() {
        return Err(());
    }
    let contigs = index.contigs();
    let first_ec = contigs[hits[0].contig_id as usize].ec_id;
    let mut all_same = true;
    for h in &hits[1..] {
        let ec = contigs[h.contig_id as usize].ec_id;
        if ec != first_ec {
            all_same = false;
            break;
        }
    }
    if all_same {
        return Ok(Some(first_ec));
    }

    out_ec.clear();
    out_ec.extend_from_slice(index.ec_slice(first_ec));
    let mut prev_ec = first_ec;

    for h in &hits[1..] {
        let ec = contigs[h.contig_id as usize].ec_id;
        if ec == prev_ec {
            continue;
        }
        prev_ec = ec;
        let b = index.ec_slice(ec);
        tmp_ec.resize(out_ec.len().min(b.len()), 0);
        let n = intersect_u32(out_ec, b, tmp_ec);
        if n == 0 {
            return Err(());
        }
        tmp_ec.truncate(n);
        std::mem::swap(out_ec, tmp_ec);
    }
    Ok(None)
}

fn filter_strand(index: &KallistoIndex, hits: &[HitInfo], want_fwd: bool, txs: &mut Vec<u32>) {
    if hits.is_empty() || txs.is_empty() {
        return;
    }
    txs.retain(|&tx_id| {
        hits.iter().all(|h| {
            let occs = index.contig_occ_slice(h.contig_id);
            if let Ok(mut idx) = occs.binary_search_by_key(&tx_id, |o| o.tx_id) {
                while idx > 0 && occs[idx - 1].tx_id == tx_id {
                    idx -= 1;
                }
                while idx < occs.len() && occs[idx].tx_id == tx_id {
                    let read_on_tx_fwd = h.read_on_contig_fwd == occs[idx].sense();
                    if read_on_tx_fwd == want_fwd {
                        return true;
                    }
                    idx += 1;
                }
                false
            } else {
                false
            }
        })
    });
}

#[inline]
fn hit_tx_coord(index: &KallistoIndex, hit: HitInfo, tx_id: u32) -> Option<(bool, i64)> {
    let occ = index.find_contig_tx_occ(hit.contig_id, tx_id)?;
    let meta = index.contigs()[hit.contig_id as usize];
    let contig_on_tx_fwd = occ.sense();
    let read_on_tx_fwd = hit.read_on_contig_fwd == contig_on_tx_fwd;
    let kmer_tx_start = if contig_on_tx_fwd {
        occ.pos() as i64 + hit.cpos as i64
    } else {
        occ.pos() as i64 + (meta.len_kmers as i64 - 1 - hit.cpos as i64)
    };
    let coord = if read_on_tx_fwd {
        kmer_tx_start - hit.rpos as i64
    } else {
        kmer_tx_start + index.k as i64 + hit.rpos as i64
    };
    Some((read_on_tx_fwd, coord))
}

/// Filter SE transcripts by kallisto v0.43.0's fragment-length boundary check:
/// a read on `+` strand must satisfy `start_pos + fl < tx_len`; on `-` strand `end_pos > fl`.
#[inline]
fn se_tx_in_bounds(index: &KallistoIndex, hit: HitInfo, tx_id: u32, fl_bound: i64) -> bool {
    let Some((fwd, coord)) = hit_tx_coord(index, hit, tx_id) else {
        return false;
    };
    let tx_len = index.target_lens()[tx_id as usize] as i64;
    if fwd {
        coord >= 0 && coord + fl_bound < tx_len
    } else {
        coord >= fl_bound && coord <= tx_len
    }
}

#[inline]
fn record_bias_hex(index: &KallistoIndex, tx_id: u32, start_pos: i64, obs_hex: &mut [u64; 4096]) {
    let tx_len = index.target_lens()[tx_id as usize] as i64;
    if start_pos < 2 || start_pos + 4 > tx_len {
        return;
    }
    let base_off = index.target_seq_offsets()[tx_id as usize] + (start_pos - 2) as u64;
    let hex = index.get_target_kmer_fwd(base_off, 6) as usize;
    obs_hex[hex & 4095] += 1;
}

fn process_se_batch(
    index: &KallistoIndex,
    batch: &ReadBatch,
    strand: Strand,
    do_bias: bool,
    se_fl_bound: Option<i64>,
    state: &mut WorkerState,
) {
    let k = index.k;
    let n_reads = batch.len();
    state.n_processed += n_reads as u64;
    let kmer_table = index.kmer_table();

    let mut base = 0usize;
    while base < n_reads {
        let m = (n_reads - base).min(MINI_BATCH);

        let mut enc_len = 0usize;
        state.enc_offsets.clear();
        state.enc_offsets.push(0);
        state.read_clean.clear();
        for j in 0..m {
            let seq = batch.seq(base + j);
            let need = enc_len + seq.len();
            if state.enc_buf.len() < need {
                state.enc_buf.resize(need, 0);
            }
            let inv = encode_2bit(seq, &mut state.enc_buf[enc_len..need]);
            state.read_clean.push(inv == 0);
            enc_len = need;
            state.enc_offsets.push(enc_len);
        }

        state.first_pos.clear();
        state.first_kmers.clear();
        state.first_sense.clear();
        for j in 0..m {
            let enc = &state.enc_buf[state.enc_offsets[j]..state.enc_offsets[j + 1]];
            let fk = if state.read_clean[j] {
                find_first_kmer_clean(enc, k)
            } else {
                find_first_kmer(enc, k)
            };
            if let Some((pos, canon, sense)) = fk {
                state.first_pos.push(pos);
                state.first_kmers.push(canon);
                state.first_sense.push(sense);
            } else {
                state.first_pos.push(u32::MAX);
                state.first_kmers.push(EMPTY_KEY);
                state.first_sense.push(0);
            }
        }

        state.first_contig.resize(m, MISS_CONTIG);
        state.first_pos_sense.resize(m, 0);
        probe_batch(
            kmer_table,
            &state.first_kmers,
            &mut state.first_contig,
            &mut state.first_pos_sense,
        );

        for j in 0..m {
            let enc = &state.enc_buf[state.enc_offsets[j]..state.enc_offsets[j + 1]];
            align_single_read(
                index,
                enc,
                state.read_clean[j],
                state.first_pos[j],
                state.first_sense[j],
                state.first_contig[j],
                state.first_pos_sense[j],
                &mut state.hits1,
            );
            if state.hits1.is_empty() {
                continue;
            }
            let Ok(mut static_ec_opt) = intersect_hits(
                index,
                &state.hits1,
                &mut state.ec_buf_a,
                &mut state.ec_buf_b,
            ) else {
                continue;
            };

            // Fast check for SE fragment-length bounds (avoid copying EC slice when all transcripts are in bounds!)
            if let Some(fl_b) = se_fl_bound {
                let first_hit = state.hits1[0];
                if let Some(ec_id) = static_ec_opt {
                    let sl = index.ec_slice(ec_id);
                    state.ec_buf_a.clear();
                    let mut dropped = false;
                    for &tx in sl {
                        if se_tx_in_bounds(index, first_hit, tx, fl_b) {
                            state.ec_buf_a.push(tx);
                        } else {
                            dropped = true;
                        }
                    }
                    if dropped {
                        if state.ec_buf_a.is_empty() {
                            continue;
                        }
                        static_ec_opt = None;
                    }
                } else {
                    state
                        .ec_buf_a
                        .retain(|&tx| se_tx_in_bounds(index, first_hit, tx, fl_b));
                    if state.ec_buf_a.is_empty() {
                        continue;
                    }
                }
            }

            if strand != Strand::Unstranded {
                let want_fwd = strand == Strand::FrStranded;
                if let Some(ec_id) = static_ec_opt {
                    state.ec_buf_a.clear();
                    state.ec_buf_a.extend_from_slice(index.ec_slice(ec_id));
                }
                filter_strand(index, &state.hits1, want_fwd, &mut state.ec_buf_a);
                if state.ec_buf_a.is_empty() {
                    continue;
                }
                if let Some(ec_id) = static_ec_opt {
                    if state.ec_buf_a.len() != index.ec_slice(ec_id).len() {
                        static_ec_opt = None;
                    }
                }
            }

            if let Some(ec_id) = static_ec_opt {
                let txs = index.ec_slice(ec_id);
                if do_bias && txs.len() == 1 {
                    if let Some((fwd, coord)) = hit_tx_coord(index, state.hits1[0], txs[0]) {
                        let start = if fwd { coord } else { coord - enc.len() as i64 };
                        record_bias_hex(index, txs[0], start, &mut state.obs_bias_hex);
                    }
                }
                state.n_pseudoaligned += 1;
                state.static_ec_counts[ec_id as usize] += 1;
                if txs.len() == 1 {
                    state.n_unique += 1;
                }
            } else if state.ec_buf_a.len() == 1 {
                let tx = state.ec_buf_a[0];
                if do_bias {
                    if let Some((fwd, coord)) = hit_tx_coord(index, state.hits1[0], tx) {
                        let start = if fwd { coord } else { coord - enc.len() as i64 };
                        record_bias_hex(index, tx, start, &mut state.obs_bias_hex);
                    }
                }
                state.n_pseudoaligned += 1;
                state.static_ec_counts[tx as usize] += 1;
                state.n_unique += 1;
            } else {
                state.n_pseudoaligned += 1;
                if let Some(cnt) = state.dynamic_ecs.get_mut(&state.ec_buf_a) {
                    *cnt += 1;
                } else {
                    state.dynamic_ecs.insert(state.ec_buf_a.clone(), 1);
                }
            }
        }
        base += m;
    }
}

fn process_pe_batch(
    index: &KallistoIndex,
    b1: &ReadBatch,
    b2: &ReadBatch,
    strand: Strand,
    do_bias: bool,
    state: &mut WorkerState,
) {
    let k = index.k;
    let n_pairs = b1.len();
    state.n_processed += n_pairs as u64;
    let kmer_table = index.kmer_table();

    let mut base = 0usize;
    while base < n_pairs {
        let m = (n_pairs - base).min(MINI_BATCH);
        let m2 = m * 2;

        let mut enc_len = 0usize;
        state.enc_offsets.clear();
        state.enc_offsets.push(0);
        state.read_clean.clear();
        for j in 0..m {
            let s1 = b1.seq(base + j);
            let n1 = enc_len + s1.len();
            if state.enc_buf.len() < n1 {
                state.enc_buf.resize(n1, 0);
            }
            let inv1 = encode_2bit(s1, &mut state.enc_buf[enc_len..n1]);
            state.read_clean.push(inv1 == 0);
            enc_len = n1;
            state.enc_offsets.push(enc_len);

            let s2 = b2.seq(base + j);
            let n2 = enc_len + s2.len();
            if state.enc_buf.len() < n2 {
                state.enc_buf.resize(n2, 0);
            }
            let inv2 = encode_2bit(s2, &mut state.enc_buf[enc_len..n2]);
            state.read_clean.push(inv2 == 0);
            enc_len = n2;
            state.enc_offsets.push(enc_len);
        }

        state.first_pos.clear();
        state.first_kmers.clear();
        state.first_sense.clear();
        for idx in 0..m2 {
            let enc = &state.enc_buf[state.enc_offsets[idx]..state.enc_offsets[idx + 1]];
            let fk = if state.read_clean[idx] {
                find_first_kmer_clean(enc, k)
            } else {
                find_first_kmer(enc, k)
            };
            if let Some((pos, canon, sense)) = fk {
                state.first_pos.push(pos);
                state.first_kmers.push(canon);
                state.first_sense.push(sense);
            } else {
                state.first_pos.push(u32::MAX);
                state.first_kmers.push(EMPTY_KEY);
                state.first_sense.push(0);
            }
        }

        state.first_contig.resize(m2, MISS_CONTIG);
        state.first_pos_sense.resize(m2, 0);
        probe_batch(
            kmer_table,
            &state.first_kmers,
            &mut state.first_contig,
            &mut state.first_pos_sense,
        );

        for j in 0..m {
            let i1 = 2 * j;
            let i2 = 2 * j + 1;
            let enc1 = &state.enc_buf[state.enc_offsets[i1]..state.enc_offsets[i1 + 1]];
            let enc2 = &state.enc_buf[state.enc_offsets[i2]..state.enc_offsets[i2 + 1]];

            align_single_read(
                index,
                enc1,
                state.read_clean[i1],
                state.first_pos[i1],
                state.first_sense[i1],
                state.first_contig[i1],
                state.first_pos_sense[i1],
                &mut state.hits1,
            );
            align_single_read(
                index,
                enc2,
                state.read_clean[i2],
                state.first_pos[i2],
                state.first_sense[i2],
                state.first_contig[i2],
                state.first_pos_sense[i2],
                &mut state.hits2,
            );

            let has1 = !state.hits1.is_empty();
            let has2 = !state.hits2.is_empty();
            if !has1 && !has2 {
                continue;
            }

            let mut static_ec_final: Option<u32> = None;
            if has1 && has2 {
                let Ok(ec1_opt) = intersect_hits(
                    index,
                    &state.hits1,
                    &mut state.ec_buf_a,
                    &mut state.ec_buf_c,
                ) else {
                    continue;
                };
                let Ok(ec2_opt) = intersect_hits(
                    index,
                    &state.hits2,
                    &mut state.ec_buf_b,
                    &mut state.ec_buf_c,
                ) else {
                    continue;
                };
                match (ec1_opt, ec2_opt) {
                    (Some(e1), Some(e2)) if e1 == e2 => {
                        static_ec_final = Some(e1);
                    }
                    (Some(e1), Some(e2)) => {
                        let s1 = index.ec_slice(e1);
                        let s2 = index.ec_slice(e2);
                        state.ec_buf_a.resize(s1.len().min(s2.len()), 0);
                        let n = intersect_u32(s1, s2, &mut state.ec_buf_a);
                        if n == 0 {
                            continue;
                        }
                        state.ec_buf_a.truncate(n);
                    }
                    (Some(e1), None) => {
                        let s1 = index.ec_slice(e1);
                        state.ec_buf_a.resize(s1.len().min(state.ec_buf_b.len()), 0);
                        let n = intersect_u32(s1, &state.ec_buf_b, &mut state.ec_buf_a);
                        if n == 0 {
                            continue;
                        }
                        state.ec_buf_a.truncate(n);
                    }
                    (None, Some(e2)) => {
                        let s2 = index.ec_slice(e2);
                        state.ec_buf_c.resize(state.ec_buf_a.len().min(s2.len()), 0);
                        let n = intersect_u32(&state.ec_buf_a, s2, &mut state.ec_buf_c);
                        if n == 0 {
                            continue;
                        }
                        state.ec_buf_c.truncate(n);
                        std::mem::swap(&mut state.ec_buf_a, &mut state.ec_buf_c);
                    }
                    (None, None) => {
                        state
                            .ec_buf_c
                            .resize(state.ec_buf_a.len().min(state.ec_buf_b.len()), 0);
                        let n =
                            intersect_u32(&state.ec_buf_a, &state.ec_buf_b, &mut state.ec_buf_c);
                        if n == 0 {
                            continue;
                        }
                        state.ec_buf_c.truncate(n);
                        std::mem::swap(&mut state.ec_buf_a, &mut state.ec_buf_c);
                    }
                }
            } else if has1 {
                let Ok(ec1_opt) = intersect_hits(
                    index,
                    &state.hits1,
                    &mut state.ec_buf_a,
                    &mut state.ec_buf_c,
                ) else {
                    continue;
                };
                static_ec_final = ec1_opt;
            } else {
                let Ok(ec2_opt) = intersect_hits(
                    index,
                    &state.hits2,
                    &mut state.ec_buf_a,
                    &mut state.ec_buf_c,
                ) else {
                    continue;
                };
                static_ec_final = ec2_opt;
            }

            if strand != Strand::Unstranded {
                if let Some(ec_id) = static_ec_final {
                    state.ec_buf_a.clear();
                    state.ec_buf_a.extend_from_slice(index.ec_slice(ec_id));
                }
                let want_r1_fwd = strand == Strand::FrStranded;
                if has1 {
                    filter_strand(index, &state.hits1, want_r1_fwd, &mut state.ec_buf_a);
                }
                if has2 && !state.ec_buf_a.is_empty() {
                    filter_strand(index, &state.hits2, !want_r1_fwd, &mut state.ec_buf_a);
                }
                if state.ec_buf_a.is_empty() {
                    continue;
                }
                if let Some(ec_id) = static_ec_final {
                    if state.ec_buf_a.len() != index.ec_slice(ec_id).len() {
                        static_ec_final = None;
                    }
                }
            }

            let unique_tx = match static_ec_final {
                Some(ec_id) => {
                    let sl = index.ec_slice(ec_id);
                    if sl.len() == 1 { Some(sl[0]) } else { None }
                }
                None => {
                    if state.ec_buf_a.len() == 1 {
                        Some(state.ec_buf_a[0])
                    } else {
                        None
                    }
                }
            };

            if let Some(tx_id) = unique_tx {
                if has1 && has2 {
                    if let (Some((f1, c1)), Some((f2, c2))) = (
                        hit_tx_coord(index, state.hits1[0], tx_id),
                        hit_tx_coord(index, state.hits2[0], tx_id),
                    ) {
                        if f1 != f2 {
                            let (frag_start, fl) = if f1 { (c1, c2 - c1) } else { (c2, c1 - c2) };
                            if fl > 0 && (fl as usize) < MAX_FRAG_LEN {
                                state.fld[fl as usize] += 1;
                                if do_bias {
                                    record_bias_hex(index, tx_id, frag_start, &mut state.obs_bias_hex);
                                }
                            }
                        }
                    }
                }
            }

            if let Some(ec_id) = static_ec_final {
                state.n_pseudoaligned += 1;
                state.static_ec_counts[ec_id as usize] += 1;
                if unique_tx.is_some() {
                    state.n_unique += 1;
                }
            } else if let Some(tx_id) = unique_tx {
                state.n_pseudoaligned += 1;
                state.static_ec_counts[tx_id as usize] += 1;
                state.n_unique += 1;
            } else {
                state.n_pseudoaligned += 1;
                if let Some(cnt) = state.dynamic_ecs.get_mut(&state.ec_buf_a) {
                    *cnt += 1;
                } else {
                    state.dynamic_ecs.insert(state.ec_buf_a.clone(), 1);
                }
            }
        }
        base += m;
    }
}

enum WorkItem {
    Se(ReadBatch),
    Pe(ReadBatch, ReadBatch),
}

pub fn run_pseudoalignment(
    index: &KallistoIndex,
    fastq_files: &[PathBuf],
    single: bool,
    se_fl_bound: Option<i64>,
    strand: Strand,
    do_bias: bool,
    threads: usize,
) -> io::Result<PseudoResult> {
    let threads = threads.max(1);
    let num_static_ecs = index.num_ecs();

    if threads == 1 {
        let mut state = WorkerState::new(num_static_ecs);
        let mut scratch = Vec::with_capacity(1024);
        let mut tmp_seq = Vec::with_capacity(512);
        if single {
            let mut batch = ReadBatch::with_capacity(BATCH_READS, BATCH_READS * 128);
            for (idx, path) in fastq_files.iter().enumerate() {
                eprintln!("[quant] will process file {}: {}", idx + 1, path.display());
                let mut reader = FastqReader::open(path)?;
                while reader.read_batch(BATCH_READS, &mut batch, &mut scratch, &mut tmp_seq)? > 0 {
                    process_se_batch(index, &batch, strand, do_bias, se_fl_bound, &mut state);
                }
            }
        } else {
            let mut b1 = ReadBatch::with_capacity(BATCH_READS, BATCH_READS * 128);
            let mut b2 = ReadBatch::with_capacity(BATCH_READS, BATCH_READS * 128);
            for (pair_idx, pair) in fastq_files.chunks_exact(2).enumerate() {
                eprintln!(
                    "[quant] will process pair {}: {}\n                             {}",
                    pair_idx + 1,
                    pair[0].display(),
                    pair[1].display()
                );
                let mut r1 = FastqReader::open(&pair[0])?;
                let mut r2 = FastqReader::open(&pair[1])?;
                loop {
                    let n1 = r1.read_batch(BATCH_READS, &mut b1, &mut scratch, &mut tmp_seq)?;
                    let n2 = r2.read_batch(BATCH_READS, &mut b2, &mut scratch, &mut tmp_seq)?;
                    if n1 != n2 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "Paired FASTQ files have different read counts ({} vs {})",
                                pair[0].display(),
                                pair[1].display()
                            ),
                        ));
                    }
                    if n1 == 0 {
                        break;
                    }
                    process_pe_batch(index, &b1, &b2, strand, do_bias, &mut state);
                }
            }
        }
        return Ok(finalize_state(state));
    }

    // Multi-threaded deadlock-free bounded pipeline with ReadBatch recycling + parallel PE reader!
    let queue_cap = (threads * 2).max(4);
    let work_q = Arc::new(BoundedQueue::<WorkItem>::new(queue_cap));
    let free_q = Arc::new(BoundedQueue::<ReadBatch>::new(queue_cap * 3));
    let abort_flag = Arc::new(AtomicBool::new(false));

    let result: io::Result<WorkerState> = thread::scope(|scope| {
        let mut workers = Vec::with_capacity(threads);
        for _ in 0..threads {
            let wq = Arc::clone(&work_q);
            let fq = Arc::clone(&free_q);
            let ab = Arc::clone(&abort_flag);
            workers.push(scope.spawn(move || {
                let mut local = WorkerState::new(num_static_ecs);
                while let Some(item) = wq.pop() {
                    if ab.load(Ordering::Relaxed) {
                        continue;
                    }
                    match item {
                        WorkItem::Se(b) => {
                            process_se_batch(index, &b, strand, do_bias, se_fl_bound, &mut local);
                            let _ = fq.push(b);
                        }
                        WorkItem::Pe(b1, b2) => {
                            process_pe_batch(index, &b1, &b2, strand, do_bias, &mut local);
                            let _ = fq.push(b1);
                            let _ = fq.push(b2);
                        }
                    }
                }
                local
            }));
        }

        let prod_res: io::Result<()> = (|| {
            let _close_work = QueueCloseGuard::new(&work_q);
            let _close_free = QueueCloseGuard::new(&free_q);
            let mut scratch = Vec::with_capacity(1024);
            let mut tmp_seq = Vec::with_capacity(512);

            let alloc_batch = |fq: &BoundedQueue<ReadBatch>| -> ReadBatch {
                fq.try_pop()
                    .unwrap_or_else(|| ReadBatch::with_capacity(BATCH_READS, BATCH_READS * 128))
            };

            if single {
                for (idx, path) in fastq_files.iter().enumerate() {
                    eprintln!("[quant] will process file {}: {}", idx + 1, path.display());
                    let mut reader = FastqReader::open(path)?;
                    loop {
                        let mut batch = alloc_batch(&free_q);
                        let n = reader.read_batch(
                            BATCH_READS,
                            &mut batch,
                            &mut scratch,
                            &mut tmp_seq,
                        )?;
                        if n == 0 {
                            break;
                        }
                        if work_q.push(WorkItem::Se(batch)).is_err() {
                            break;
                        }
                    }
                }
            } else {
                // Parallel R1 & R2 reader threads for PE mode (2x faster .fq.gz decompression!)
                for (pair_idx, pair) in fastq_files.chunks_exact(2).enumerate() {
                    eprintln!(
                        "[quant] will process pair {}: {}\n                             {}",
                        pair_idx + 1,
                        pair[0].display(),
                        pair[1].display()
                    );
                    let r2_q = Arc::new(BoundedQueue::<io::Result<ReadBatch>>::new(4));
                    let r2_path = pair[1].clone();
                    let r2_q_prod = Arc::clone(&r2_q);
                    let fq_r2 = Arc::clone(&free_q);

                    let r2_handle = scope.spawn(move || {
                        let _close_r2 = QueueCloseGuard::new(&r2_q_prod);
                        let mut r2 = match FastqReader::open(&r2_path) {
                            Ok(r) => r,
                            Err(e) => {
                                let _ = r2_q_prod.push(Err(e));
                                return;
                            }
                        };
                        let mut s2 = Vec::with_capacity(1024);
                        let mut t2 = Vec::with_capacity(512);
                        loop {
                            let mut b2 = fq_r2.try_pop().unwrap_or_else(|| {
                                ReadBatch::with_capacity(BATCH_READS, BATCH_READS * 128)
                            });
                            match r2.read_batch(BATCH_READS, &mut b2, &mut s2, &mut t2) {
                                Ok(0) => break,
                                Ok(_) => {
                                    if r2_q_prod.push(Ok(b2)).is_err() {
                                        break;
                                    }
                                }
                                Err(e) => {
                                    let _ = r2_q_prod.push(Err(e));
                                    break;
                                }
                            }
                        }
                    });

                    let pair_res: io::Result<()> = (|| {
                        let mut r1 = FastqReader::open(&pair[0])?;
                        loop {
                            let mut b1 = alloc_batch(&free_q);
                            let n1 = r1.read_batch(BATCH_READS, &mut b1, &mut scratch, &mut tmp_seq)?;
                            let b2_opt = match r2_q.pop() {
                                Some(Ok(b2)) => Some(b2),
                                Some(Err(e)) => return Err(e),
                                None => None,
                            };
                            match (n1, b2_opt) {
                                (0, None) => break,
                                (n1, Some(b2)) if n1 == b2.len() => {
                                    if work_q.push(WorkItem::Pe(b1, b2)).is_err() {
                                        break;
                                    }
                                }
                                _ => {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        format!(
                                            "Paired FASTQ files have different read counts ({} vs {})",
                                            pair[0].display(),
                                            pair[1].display()
                                        ),
                                    ));
                                }
                            }
                        }
                        Ok(())
                    })();

                    // Always close r2_q and join r2_handle before propagating any error!
                    r2_q.close();
                    let _ = r2_handle.join();
                    pair_res?;
                }
            }
            Ok(())
        })();

        if prod_res.is_err() {
            abort_flag.store(true, Ordering::Relaxed);
            work_q.close();
            free_q.close();
        }

        let mut merged = WorkerState::new(num_static_ecs);
        for h in workers {
            let local = h.join().expect("worker thread panicked");
            merged.merge_from(local);
        }

        prod_res?;
        Ok(merged)
    });

    Ok(finalize_state(result?))
}

fn finalize_state(state: WorkerState) -> PseudoResult {
    let mut dynamic_ecs: Vec<(Vec<u32>, u64)> = state.dynamic_ecs.into_iter().collect();
    dynamic_ecs.sort_unstable_by(|a, b| a.0.cmp(&b.0));

    PseudoResult {
        n_processed: state.n_processed,
        n_pseudoaligned: state.n_pseudoaligned,
        n_unique: state.n_unique,
        static_ec_counts: state.static_ec_counts,
        dynamic_ecs,
        fld: state.fld,
        obs_bias_hex: state.obs_bias_hex,
    }
}
