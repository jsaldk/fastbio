//! Read preprocessing (quality trimming, base encoding, reverse-complement),
//! consensus merging, uncalled-base filtering, and deterministic FASTQ formatting.

use crate::cli::Config;
use crate::fastq::FastqBatch;
use crate::simd::{align_pair_simd, PearAlignConfigC, PearAlignResult};

const fn make_enc_lut() -> [u8; 256] {
    let mut t = [0x80u8; 256];
    t[b'A' as usize] = 0;
    t[b'a' as usize] = 0;
    t[b'C' as usize] = 1;
    t[b'c' as usize] = 1;
    t[b'G' as usize] = 2;
    t[b'g' as usize] = 2;
    t[b'T' as usize] = 3;
    t[b't' as usize] = 3;
    t
}

const fn make_comp_enc_lut() -> [u8; 256] {
    let mut t = [0x80u8; 256];
    t[b'A' as usize] = 3;
    t[b'a' as usize] = 3;
    t[b'C' as usize] = 2;
    t[b'c' as usize] = 2;
    t[b'G' as usize] = 1;
    t[b'g' as usize] = 1;
    t[b'T' as usize] = 0;
    t[b't' as usize] = 0;
    t
}

const fn make_comp_ascii_lut() -> [u8; 256] {
    let mut t = [b'N'; 256];
    t[b'A' as usize] = b'T';
    t[b'a' as usize] = b'T';
    t[b'C' as usize] = b'G';
    t[b'c' as usize] = b'G';
    t[b'G' as usize] = b'C';
    t[b'g' as usize] = b'C';
    t[b'T' as usize] = b'A';
    t[b't' as usize] = b'A';
    t
}

static ENC_LUT: [u8; 256] = make_enc_lut();
static COMP_ENC_LUT: [u8; 256] = make_comp_enc_lut();
static COMP_ASCII_LUT: [u8; 256] = make_comp_ascii_lut();
static DEC_LUT: [u8; 4] = [b'A', b'C', b'G', b'T'];

/// Encode ASCII nucleotide into internal 0/1/2/3/0x80 code (A=0, C=1, G=2, T=3, N=0x80).
#[inline(always)]
pub fn encode_base(b: u8) -> u8 {
    ENC_LUT[b as usize]
}

/// Complement of an encoded base (A<->T, C<->G, N->N).
#[inline(always)]
pub fn comp_encoded(b: u8) -> u8 {
    if (b & 0x80) != 0 {
        0x80
    } else {
        3 - b
    }
}

/// Decode internal base code back to uppercase ASCII.
#[inline(always)]
pub fn decode_base(b: u8) -> u8 {
    if b < 4 {
        DEC_LUT[b as usize]
    } else {
        b'N'
    }
}

/// ASCII complement for raw FASTQ sequence bytes.
#[inline(always)]
pub fn comp_ascii(b: u8) -> u8 {
    COMP_ASCII_LUT[b as usize]
}

/// Quality trimming per PEAR specification:
/// If two consecutive bases have Phred quality strictly less than `q_thresh`,
/// trim the rest of the read starting after the first of the pair (length = i + 1).
#[inline(always)]
pub fn trimmed_len(qual_ascii: &[u8], phred_base: u8, q_thresh: u8) -> usize {
    if q_thresh == 0 || qual_ascii.len() < 2 {
        return qual_ascii.len();
    }
    let thresh_byte = phred_base.saturating_add(q_thresh);
    for i in 0..(qual_ascii.len() - 1) {
        if qual_ascii[i] < thresh_byte && qual_ascii[i + 1] < thresh_byte {
            return i + 1;
        }
    }
    qual_ascii.len()
}

#[inline(always)]
fn exceeds_uncalled(n_cnt: usize, total_len: usize, max_u: f64) -> bool {
    if max_u >= 1.0 {
        return false;
    }
    if max_u <= 0.0 {
        return n_cnt > 0;
    }
    if total_len == 0 {
        return true;
    }
    (n_cnt as f64 / total_len as f64) > max_u
}

pub struct WorkerOutputs {
    pub assembled_buf: Vec<u8>,
    pub unassembled_fwd_buf: Vec<u8>,
    pub unassembled_rev_buf: Vec<u8>,
    pub discarded_buf: Vec<u8>,
    pub assembled_cnt: u64,
    pub unassembled_cnt: u64,
    pub discarded_cnt: u64,
    // Recycled per-worker scratch buffers (zero per-batch allocations)
    r1_enc: Vec<u8>,
    r1_q: Vec<u8>,
    r2_rc_enc: Vec<u8>,
    r2_rc_q: Vec<u8>,
    merge_qual: Vec<u8>,
}

impl Default for WorkerOutputs {
    fn default() -> Self {
        Self {
            assembled_buf: Vec::new(),
            unassembled_fwd_buf: Vec::new(),
            unassembled_rev_buf: Vec::new(),
            discarded_buf: Vec::new(),
            assembled_cnt: 0,
            unassembled_cnt: 0,
            discarded_cnt: 0,
            r1_enc: Vec::with_capacity(512),
            r1_q: Vec::with_capacity(512),
            r2_rc_enc: Vec::with_capacity(512),
            r2_rc_q: Vec::with_capacity(512),
            merge_qual: Vec::with_capacity(512),
        }
    }
}

impl WorkerOutputs {
    pub fn clear(&mut self) {
        self.assembled_buf.clear();
        self.unassembled_fwd_buf.clear();
        self.unassembled_rev_buf.clear();
        self.discarded_buf.clear();
        self.assembled_cnt = 0;
        self.unassembled_cnt = 0;
        self.discarded_cnt = 0;
    }
}

#[inline(always)]
fn append_qual_clamped(dst: &mut Vec<u8>, qual: &[u8], max_byte: u8) {
    if max_byte >= b'~' || !qual.iter().any(|&qb| qb > max_byte) {
        dst.extend_from_slice(qual);
    } else {
        dst.extend(qual.iter().map(|&qb| qb.min(max_byte)));
    }
}

#[inline(always)]
fn append_record_fwd(
    dst: &mut Vec<u8>,
    hdr: &[u8],
    seq: &[u8],
    qual: &[u8],
    phred_base: u8,
    max_q: u8,
) {
    dst.reserve(hdr.len() + seq.len() + qual.len() + 5);
    dst.extend_from_slice(hdr);
    dst.push(b'\n');
    dst.extend_from_slice(seq);
    dst.extend_from_slice(b"\n+\n");
    let max_byte = phred_base.saturating_add(max_q);
    append_qual_clamped(dst, qual, max_byte);
    dst.push(b'\n');
}

#[inline(always)]
fn append_record_rev(
    dst: &mut Vec<u8>,
    hdr: &[u8],
    seq: &[u8],
    qual: &[u8],
    keep_original: bool,
    phred_base: u8,
    max_q: u8,
) {
    dst.reserve(hdr.len() + seq.len() + qual.len() + 5);
    dst.extend_from_slice(hdr);
    dst.push(b'\n');
    let max_byte = phred_base.saturating_add(max_q);
    if keep_original {
        dst.extend_from_slice(seq);
        dst.extend_from_slice(b"\n+\n");
        append_qual_clamped(dst, qual, max_byte);
    } else {
        dst.extend(seq.iter().rev().map(|&b| COMP_ASCII_LUT[b as usize]));
        dst.extend_from_slice(b"\n+\n");
        if max_byte >= b'~' || !qual.iter().any(|&qb| qb > max_byte) {
            dst.extend(qual.iter().rev().copied());
        } else {
            dst.extend(qual.iter().rev().map(|&qb| qb.min(max_byte)));
        }
    }
    dst.push(b'\n');
}

/// Merge consensus sequence & quality from encoded R1 and R2_rc and format output record.
#[allow(clippy::too_many_arguments)]
pub fn finalize_pair(
    cfg: &Config,
    hdr1: &[u8],
    raw_seq1: &[u8],
    raw_qual1: &[u8],
    hdr2: &[u8],
    raw_seq2: &[u8],
    raw_qual2: &[u8],
    r1_enc: &[u8],
    r1_q: &[u8],
    r2_rc_enc: &[u8],
    r2_rc_q: &[u8],
    trim_failed: bool,
    aln: PearAlignResult,
    merge_qual_scratch: &mut Vec<u8>,
    out: &mut WorkerOutputs,
) {
    let max_ascii_q = 126u8.saturating_sub(cfg.phred_base);
    let max_q = if cfg.cap > 0 {
        cfg.cap.min(max_ascii_q)
    } else {
        max_ascii_q
    };

    if trim_failed {
        append_record_fwd(
            &mut out.discarded_buf,
            hdr1,
            raw_seq1,
            raw_qual1,
            cfg.phred_base,
            max_q,
        );
        append_record_rev(
            &mut out.discarded_buf,
            hdr2,
            raw_seq2,
            raw_qual2,
            cfg.keep_original,
            cfg.phred_base,
            max_q,
        );
        out.discarded_cnt += 1;
        return;
    }

    if aln.assembled != 0 {
        let pos1 = aln.best_pos1 as usize;
        let pos2 = aln.best_pos2 as usize;
        let ovl = aln.best_ovl as usize;
        let n = r1_enc.len();
        let m = r2_rc_enc.len();
        let alen = if pos2 == 0 { pos1 + ovl + (m - ovl) } else { ovl };

        let start_len = out.assembled_buf.len();
        out.assembled_buf.reserve(hdr1.len() + alen + alen + 5);
        out.assembled_buf.extend_from_slice(hdr1);
        out.assembled_buf.push(b'\n');

        merge_qual_scratch.clear();
        merge_qual_scratch.reserve(alen);
        let mut n_cnt = 0usize;
        let phred = cfg.phred_base;

        // Normal overlap (pos2 == 0): left flank R1[0..pos1] + overlap + right flank R2_rc[ovl..m]
        // Read-through (pos1 == 0 && pos2 > 0): ONLY overlap insert [0..ovl]
        if pos2 == 0 {
            for i in 0..pos1 {
                let b = r1_enc[i];
                if (b & 0x80) != 0 {
                    n_cnt += 1;
                }
                out.assembled_buf.push(decode_base(b));
                merge_qual_scratch.push(phred + r1_q[i].min(max_q));
            }
        }

        for k in 0..ovl {
            let a = r1_enc[pos1 + k];
            let b = r2_rc_enc[pos2 + k];
            let qa = r1_q[pos1 + k];
            let qb = r2_rc_q[pos2 + k];

            let (out_b, out_q) = if ((a | b) & 0x80) == 0 {
                if a == b {
                    (a, qa.saturating_add(qb).min(max_q))
                } else if qa > qb {
                    (a, qa.min(max_q))
                } else {
                    (b, qb.min(max_q))
                }
            } else if (a & 0x80) != 0 && (b & 0x80) == 0 {
                (b, qb.min(max_q))
            } else if (a & 0x80) == 0 && (b & 0x80) != 0 {
                (a, qa.min(max_q))
            } else {
                n_cnt += 1;
                (0x80, qa.min(qb).min(max_q))
            };
            out.assembled_buf.push(decode_base(out_b));
            merge_qual_scratch.push(phred + out_q);
        }

        if pos2 == 0 {
            for i in ovl..m {
                let b = r2_rc_enc[i];
                if (b & 0x80) != 0 {
                    n_cnt += 1;
                }
                out.assembled_buf.push(decode_base(b));
                merge_qual_scratch.push(phred + r2_rc_q[i].min(max_q));
            }
        }

        if exceeds_uncalled(n_cnt, alen, cfg.max_uncalled_base) {
            out.assembled_buf.truncate(start_len);
            append_record_fwd(
                &mut out.discarded_buf,
                hdr1,
                &raw_seq1[..n],
                &raw_qual1[..n],
                phred,
                max_q,
            );
            append_record_rev(
                &mut out.discarded_buf,
                hdr2,
                &raw_seq2[..m],
                &raw_qual2[..m],
                cfg.keep_original,
                phred,
                max_q,
            );
            out.discarded_cnt += 1;
        } else {
            out.assembled_buf.extend_from_slice(b"\n+\n");
            out.assembled_buf.extend_from_slice(merge_qual_scratch);
            out.assembled_buf.push(b'\n');
            out.assembled_cnt += 1;
        }
    } else {
        let n = r1_enc.len();
        let m = r2_rc_enc.len();
        let mut discard = false;
        if cfg.max_uncalled_base < 1.0 {
            let n1 = r1_enc.iter().filter(|&&b| (b & 0x80) != 0).count();
            let n2 = r2_rc_enc.iter().filter(|&&b| (b & 0x80) != 0).count();
            if exceeds_uncalled(n1, n, cfg.max_uncalled_base)
                || exceeds_uncalled(n2, m, cfg.max_uncalled_base)
            {
                discard = true;
            }
        }
        if discard {
            append_record_fwd(
                &mut out.discarded_buf,
                hdr1,
                &raw_seq1[..n],
                &raw_qual1[..n],
                cfg.phred_base,
                max_q,
            );
            append_record_rev(
                &mut out.discarded_buf,
                hdr2,
                &raw_seq2[..m],
                &raw_qual2[..m],
                cfg.keep_original,
                cfg.phred_base,
                max_q,
            );
            out.discarded_cnt += 1;
        } else {
            append_record_fwd(
                &mut out.unassembled_fwd_buf,
                hdr1,
                &raw_seq1[..n],
                &raw_qual1[..n],
                cfg.phred_base,
                max_q,
            );
            append_record_rev(
                &mut out.unassembled_rev_buf,
                hdr2,
                &raw_seq2[..m],
                &raw_qual2[..m],
                cfg.keep_original,
                cfg.phred_base,
                max_q,
            );
            out.unassembled_cnt += 1;
        }
    }
}

/// Process a contiguous slice `[start..end)` of a paired FASTQ batch on CPU (SIMD).
pub fn process_slice_cpu(
    cfg: &Config,
    aln_cfg: &PearAlignConfigC,
    b1: &FastqBatch,
    b2: &FastqBatch,
    start: usize,
    end: usize,
    out: &mut WorkerOutputs,
) {
    out.clear();
    let mut r1_enc = std::mem::take(&mut out.r1_enc);
    let mut r1_q = std::mem::take(&mut out.r1_q);
    let mut r2_rc_enc = std::mem::take(&mut out.r2_rc_enc);
    let mut r2_rc_q = std::mem::take(&mut out.r2_rc_q);
    let mut merge_qual = std::mem::take(&mut out.merge_qual);

    let phred = cfg.phred_base;
    let q_thresh = cfg.quality_threshold;
    let min_trim = cfg.min_trim_length;

    for i in start..end {
        let s1 = b1.seq(i);
        let q1 = b1.qual(i);
        let s2 = b2.seq(i);
        let q2 = b2.qual(i);

        let t1 = trimmed_len(q1, phred, q_thresh);
        let t2 = trimmed_len(q2, phred, q_thresh);
        let trim_failed = t1 < min_trim || t2 < min_trim;

        r1_enc.clear();
        r1_q.clear();
        r2_rc_enc.clear();
        r2_rc_q.clear();

        let aln = if trim_failed {
            PearAlignResult::default()
        } else {
            r1_enc.reserve(t1);
            r1_q.reserve(t1);
            r2_rc_enc.reserve(t2);
            r2_rc_q.reserve(t2);
            r1_enc.extend(s1[..t1].iter().map(|&b| ENC_LUT[b as usize]));
            r1_q.extend(q1[..t1].iter().map(|&q| q.saturating_sub(phred).min(93)));
            r2_rc_enc.extend(s2[..t2].iter().rev().map(|&b| COMP_ENC_LUT[b as usize]));
            r2_rc_q.extend(
                q2[..t2]
                    .iter()
                    .rev()
                    .map(|&q| q.saturating_sub(phred).min(93)),
            );
            align_pair_simd(&r1_enc, &r1_q, &r2_rc_enc, &r2_rc_q, aln_cfg)
        };

        finalize_pair(
            cfg,
            b1.header(i),
            s1,
            q1,
            b2.header(i),
            s2,
            q2,
            &r1_enc,
            &r1_q,
            &r2_rc_enc,
            &r2_rc_q,
            trim_failed,
            aln,
            &mut merge_qual,
            out,
        );
    }

    out.r1_enc = r1_enc;
    out.r1_q = r1_q;
    out.r2_rc_enc = r2_rc_enc;
    out.r2_rc_q = r2_rc_q;
    out.merge_qual = merge_qual;
}

/// Packed GPU input buffers prepared from a FastqBatch.
pub struct PackedGpuBatch {
    pub r1_seq: Vec<u8>,
    pub r1_qual: Vec<u8>,
    pub r1_off: Vec<u32>,
    pub r1_len: Vec<u32>,
    pub r2_seq: Vec<u8>,
    pub r2_qual: Vec<u8>,
    pub r2_off: Vec<u32>,
    pub r2_len: Vec<u32>,
    pub trim_failed: Vec<u8>,
    pub results: Vec<PearAlignResult>,
}

impl PackedGpuBatch {
    pub fn with_capacity(max_pairs: usize) -> Self {
        Self {
            r1_seq: Vec::with_capacity(max_pairs * 160),
            r1_qual: Vec::with_capacity(max_pairs * 160),
            r1_off: Vec::with_capacity(max_pairs),
            r1_len: Vec::with_capacity(max_pairs),
            r2_seq: Vec::with_capacity(max_pairs * 160),
            r2_qual: Vec::with_capacity(max_pairs * 160),
            r2_off: Vec::with_capacity(max_pairs),
            r2_len: Vec::with_capacity(max_pairs),
            trim_failed: Vec::with_capacity(max_pairs),
            results: Vec::with_capacity(max_pairs),
        }
    }

    pub fn pack(&mut self, cfg: &Config, b1: &FastqBatch, b2: &FastqBatch) {
        let n_pairs = b1.len();
        self.r1_seq.clear();
        self.r1_qual.clear();
        self.r1_off.clear();
        self.r1_len.clear();
        self.r2_seq.clear();
        self.r2_qual.clear();
        self.r2_off.clear();
        self.r2_len.clear();
        self.trim_failed.clear();
        self.results.resize(n_pairs, PearAlignResult::default());

        let phred = cfg.phred_base;
        let q_thresh = cfg.quality_threshold;
        let min_trim = cfg.min_trim_length;

        for i in 0..n_pairs {
            let s1 = b1.seq(i);
            let q1 = b1.qual(i);
            let s2 = b2.seq(i);
            let q2 = b2.qual(i);
            let t1 = trimmed_len(q1, phred, q_thresh);
            let t2 = trimmed_len(q2, phred, q_thresh);
            let failed = t1 < min_trim || t2 < min_trim;
            self.trim_failed.push(if failed { 1 } else { 0 });

            let o1 = self.r1_seq.len() as u32;
            let o2 = self.r2_seq.len() as u32;
            self.r1_off.push(o1);
            self.r2_off.push(o2);
            if failed {
                self.r1_len.push(0);
                self.r2_len.push(0);
            } else {
                self.r1_len.push(t1 as u32);
                self.r2_len.push(t2 as u32);
                self.r1_seq
                    .extend(s1[..t1].iter().map(|&b| ENC_LUT[b as usize]));
                self.r1_qual
                    .extend(q1[..t1].iter().map(|&q| q.saturating_sub(phred).min(93)));
                self.r2_seq
                    .extend(s2[..t2].iter().rev().map(|&b| COMP_ENC_LUT[b as usize]));
                self.r2_qual.extend(
                    q2[..t2]
                        .iter()
                        .rev()
                        .map(|&q| q.saturating_sub(phred).min(93)),
                );
            }
        }
    }
}

/// Finalize a slice `[start..end)` of GPU alignment results into formatted FASTQ output buffers.
pub fn finalize_slice_gpu(
    cfg: &Config,
    b1: &FastqBatch,
    b2: &FastqBatch,
    packed: &PackedGpuBatch,
    start: usize,
    end: usize,
    out: &mut WorkerOutputs,
) {
    out.clear();
    let mut merge_qual = std::mem::take(&mut out.merge_qual);

    for i in start..end {
        let failed = packed.trim_failed[i] != 0;
        let o1 = packed.r1_off[i] as usize;
        let l1 = packed.r1_len[i] as usize;
        let o2 = packed.r2_off[i] as usize;
        let l2 = packed.r2_len[i] as usize;

        finalize_pair(
            cfg,
            b1.header(i),
            b1.seq(i),
            b1.qual(i),
            b2.header(i),
            b2.seq(i),
            b2.qual(i),
            &packed.r1_seq[o1..o1 + l1],
            &packed.r1_qual[o1..o1 + l1],
            &packed.r2_seq[o2..o2 + l2],
            &packed.r2_qual[o2..o2 + l2],
            failed,
            packed.results[i],
            &mut merge_qual,
            out,
        );
    }

    out.merge_qual = merge_qual;
}
