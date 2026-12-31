// Copyright (c) 2026 jsaldk
// Licensed under GPL-3.0-or-later

use crate::fastx::FastxReader;
use crate::fmi::{kaiju_dna_to_2bit_pair, KaijuIndex, KaijuMatch};
use crate::seg::SegScratch;
use crate::taxonomy::Taxonomy;
use crossbeam_channel::{bounded, Receiver, Sender};
use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::Mutex;

const CHUNK_READS: usize = 512;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SearchMode {
    Mem,
    GreedyBlosum,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ClassifyKind {
    Kaiju,
    KaijuX,
    KaijuP,
}

pub struct ClassifyConfig {
    pub kind: ClassifyKind,
    pub mode: SearchMode,
    pub min_score: u32,
    pub min_fragment_length: usize,
    pub seed_length: usize,
    pub mismatches: u32,
    pub seg: bool,
    pub input_is_protein: bool,
    pub verbose: bool,
    pub num_threads: usize,
}

// ============================================================================
// BLOSUM62 & Genetic Code Tables (exact match to stock Kaiju ConsumerThread.cpp)
// ============================================================================

const AA_TO_IDX: [u8; 256] = {
    let mut t = [0xFFu8; 256];
    t[b'A' as usize] = 0;
    t[b'R' as usize] = 1;
    t[b'N' as usize] = 2;
    t[b'D' as usize] = 3;
    t[b'C' as usize] = 4;
    t[b'Q' as usize] = 5;
    t[b'E' as usize] = 6;
    t[b'G' as usize] = 7;
    t[b'H' as usize] = 8;
    t[b'I' as usize] = 9;
    t[b'L' as usize] = 10;
    t[b'K' as usize] = 11;
    t[b'M' as usize] = 12;
    t[b'F' as usize] = 13;
    t[b'P' as usize] = 14;
    t[b'S' as usize] = 15;
    t[b'T' as usize] = 16;
    t[b'W' as usize] = 17;
    t[b'Y' as usize] = 18;
    t[b'V' as usize] = 19;
    t
};

const BLOSUM62_DIAG: [i8; 20] = [
    4, 5, 6, 6, 9, 5, 5, 6, 8, 4, 4, 5, 5, 6, 7, 4, 5, 11, 7, 4,
];

const B62: [[i8; 20]; 20] = [
    // A   R   N   D   C   Q   E   G   H   I   L   K   M   F   P   S   T   W   Y   V
    [  4, -1, -2, -2,  0, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -3, -2,  0], // A
    [ -1,  5,  0, -2, -3,  1,  0, -2,  0, -3, -2,  2, -1, -3, -2, -1, -1, -3, -2, -3], // R
    [ -2,  0,  6,  1, -3,  0,  0,  0,  1, -3, -3,  0, -2, -3, -2,  1,  0, -4, -2, -3], // N
    [ -2, -2,  1,  6, -3,  0,  2, -1, -1, -3, -4, -1, -3, -3, -1,  0, -1, -4, -3, -3], // D
    [  0, -3, -3, -3,  9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1], // C
    [ -1,  1,  0,  0, -3,  5,  2, -2,  0, -3, -2,  1,  0, -3, -1,  0, -1, -2, -1, -2], // Q
    [ -1,  0,  0,  2, -4,  2,  5, -2,  0, -3, -3,  1, -2, -3, -1,  0, -1, -3, -2, -2], // E
    [  0, -2,  0, -1, -3, -2, -2,  6, -2, -4, -4, -2, -3, -3, -2,  0, -2, -2, -3, -3], // G
    [ -2,  0,  1, -1, -3,  0,  0, -2,  8, -3, -3, -1, -2, -1, -2, -1, -2, -2,  2, -3], // H
    [ -1, -3, -3, -3, -1, -3, -3, -4, -3,  4,  2, -3,  1,  0, -3, -2, -1, -3, -1,  3], // I
    [ -1, -2, -3, -4, -1, -2, -3, -4, -3,  2,  4, -2,  2,  0, -3, -2, -1, -2, -1,  1], // L
    [ -1,  2,  0, -1, -3,  1,  1, -2, -1, -3, -2,  5, -1, -3, -1,  0, -1, -3, -2, -2], // K
    [ -1, -1, -2, -3, -1,  0, -2, -3, -2,  1,  2, -1,  5,  0, -2, -1, -1, -1, -1,  1], // M
    [ -2, -3, -3, -3, -2, -3, -3, -3, -1,  0,  0, -3,  0,  6, -4, -2, -2,  1,  3, -1], // F
    [ -1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4,  7, -1, -1, -4, -3, -2], // P
    [  1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -2,  0, -1, -2, -1,  4,  1, -3, -2, -2], // S
    [  0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1,  1,  5, -2, -2,  0], // T
    [ -3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1,  1, -4, -3, -2, 11,  2, -3], // W
    [ -2, -2, -2, -3, -2, -1, -2, -3,  2, -1, -1, -2, -1,  3, -3, -2, -2,  2,  7, -1], // Y
    [  0, -3, -3, -3, -1, -2, -2, -3, -3,  3,  1, -2,  1, -1, -2, -2,  0, -3, -1,  4], // V
];

const BLOSUM_SUBST: [[u8; 19]; 20] = [
    *b"SVTGCPMKLIEQRYFHDNW", // A
    *b"KQHENTSMAYPLGDVWFIC", // R
    *b"SHDTKGEQRYPMAVFLICW", // N
    *b"ENSQTPKHGRAVYFMICWL", // D
    *b"AVTSMLIYWFPKHGQDNRE", // C
    *b"EKRSMHDNYTPAVWLGFIC", // Q
    *b"QDKSHNRTPAVYMGWFLIC", // E
    *b"SNADWTPKHEQRVYFMCLI", // G
    *b"YNEQRSFKDWTPMGAVLIC", // H
    *b"VLMFYTCASWPKHEDQNRG", // I
    *b"MIVFYTCAWSKQRPHENGD", // L
    *b"REQSNTPMHDAVYLGWFIC", // K
    *b"LVIFQYWTSKCRAPHENGD", // M
    *b"YWMLIVHTSCAKGEQDNRP", // F
    *b"TSKEQDAVMHGNRYLICWF", // P
    *b"TNAKGEQDPMHCRVYFLIW", // S
    *b"SVNAPMKLIEQCDRYWFHG", // T
    *b"YFMTLHGQCVSKIERAPDN", // W
    *b"FWHVMLIQTSKECNRAPGD", // Y
    *b"IMLTAYFCSPKEQWHGDNR", // V
];

/// Standard genetic code indexed by (b0 << 4) | (b1 << 2) | b2 with A=0, C=1, G=2, T/U=3.
/// Indices >= 64 (resulting from any 0xFF non-ACGTU base) map to b'*'.
const CODON_TO_AA: [u8; 256] = {
    let mut t = [b'*'; 256];
    // A = 0, C = 1, G = 2, T = 3, index = (b0 << 4) | (b1 << 2) | b2
    // AA*
    t[0] = b'K'; // AAA
    t[1] = b'N'; // AAC
    t[2] = b'K'; // AAG
    t[3] = b'N'; // AAT
    // AC*
    t[4] = b'T'; // ACA
    t[5] = b'T'; // ACC
    t[6] = b'T'; // ACG
    t[7] = b'T'; // ACT
    // AG*
    t[8] = b'R'; // AGA
    t[9] = b'S'; // AGC
    t[10] = b'R'; // AGG
    t[11] = b'S'; // AGT
    // AT*
    t[12] = b'I'; // ATA
    t[13] = b'I'; // ATC
    t[14] = b'M'; // ATG
    t[15] = b'I'; // ATT
    // CA*
    t[16] = b'Q'; // CAA
    t[17] = b'H'; // CAC
    t[18] = b'Q'; // CAG
    t[19] = b'H'; // CAT
    // CC*
    t[20] = b'P'; // CCA
    t[21] = b'P'; // CCC
    t[22] = b'P'; // CCG
    t[23] = b'P'; // CCT
    // CG*
    t[24] = b'R'; // CGA
    t[25] = b'R'; // CGC
    t[26] = b'R'; // CGG
    t[27] = b'R'; // CGT
    // CT*
    t[28] = b'L'; // CTA
    t[29] = b'L'; // CTC
    t[30] = b'L'; // CTG
    t[31] = b'L'; // CTT
    // GA*
    t[32] = b'E'; // GAA
    t[33] = b'D'; // GAC
    t[34] = b'E'; // GAG
    t[35] = b'D'; // GAT
    // GC*
    t[36] = b'A'; // GCA
    t[37] = b'A'; // GCC
    t[38] = b'A'; // GCG
    t[39] = b'A'; // GCT
    // GG*
    t[40] = b'G'; // GGA
    t[41] = b'G'; // GGC
    t[42] = b'G'; // GGG
    t[43] = b'G'; // GGT
    // GT*
    t[44] = b'V'; // GTA
    t[45] = b'V'; // GTC
    t[46] = b'V'; // GTG
    t[47] = b'V'; // GTT
    // TA*
    t[48] = b'*'; // TAA
    t[49] = b'Y'; // TAC
    t[50] = b'*'; // TAG
    t[51] = b'Y'; // TAT
    // TC*
    t[52] = b'S'; // TCA
    t[53] = b'S'; // TCC
    t[54] = b'S'; // TCG
    t[55] = b'S'; // TCT
    // TG*
    t[56] = b'*'; // TGA
    t[57] = b'C'; // TGC
    t[58] = b'W'; // TGG
    t[59] = b'C'; // TGT
    // TT*
    t[60] = b'L'; // TTA
    t[61] = b'F'; // TTC
    t[62] = b'L'; // TTG
    t[63] = b'F'; // TTT
    t
};

#[inline]
fn calc_score(seq: &[u8], diff: i32) -> u32 {
    let mut s: i32 = 0;
    for &b in seq {
        let idx = AA_TO_IDX[b as usize];
        if idx < 20 {
            s += BLOSUM62_DIAG[idx as usize] as i32;
        }
    }
    s += diff;
    if s > 0 { s as u32 } else { 0 }
}

// ============================================================================
// Fragment Priority Queue (Arena-backed, Zero Heap Alloc per Read)
// ============================================================================

#[derive(Clone, Copy)]
struct FragEntry {
    key: u32,
    order: Reverse<u32>,
    pool_off: u32,
    pool_len: u32,
    num_mm: u16,
    seg_checked: bool,
    diff: i32,
    si0: u64,
    si1: u64,
    matchlen: i32,
}

impl PartialEq for FragEntry {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key && self.order == other.order
    }
}
impl Eq for FragEntry {}

impl PartialOrd for FragEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for FragEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.key
            .cmp(&other.key)
            .then_with(|| self.order.cmp(&other.order))
    }
}

// ============================================================================
// Packed Read Chunk for Lock-Free Parallel Pipeline
// ============================================================================

struct ReadChunk {
    chunk_id: u64,
    paired: bool,
    names: Vec<u8>,
    name_offs: Vec<u32>,
    seqs1: Vec<u8>,
    seq1_offs: Vec<u32>,
    seqs2: Vec<u8>,
    seq2_offs: Vec<u32>,
}

impl ReadChunk {
    fn new(chunk_id: u64, paired: bool) -> Self {
        let mut c = Self {
            chunk_id,
            paired,
            names: Vec::with_capacity(CHUNK_READS * 32),
            name_offs: Vec::with_capacity(CHUNK_READS + 1),
            seqs1: Vec::with_capacity(CHUNK_READS * 160),
            seq1_offs: Vec::with_capacity(CHUNK_READS + 1),
            seqs2: Vec::with_capacity(if paired { CHUNK_READS * 160 } else { 0 }),
            seq2_offs: Vec::with_capacity(if paired { CHUNK_READS + 1 } else { 0 }),
        };
        c.name_offs.push(0);
        c.seq1_offs.push(0);
        if paired {
            c.seq2_offs.push(0);
        }
        c
    }

    #[inline]
    fn clear(&mut self, chunk_id: u64) {
        self.chunk_id = chunk_id;
        self.names.clear();
        self.name_offs.clear();
        self.name_offs.push(0);
        self.seqs1.clear();
        self.seq1_offs.clear();
        self.seq1_offs.push(0);
        if self.paired {
            self.seqs2.clear();
            self.seq2_offs.clear();
            self.seq2_offs.push(0);
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.name_offs.len() - 1
    }
}

// ============================================================================
// Per-Thread Classification Scratch State
// ============================================================================

const SUFFIX_CACHE_BITS: usize = 12; // 4096 entries = 64 KB per worker (L2 resident)
const SUFFIX_CACHE_SIZE: usize = 1 << SUFFIX_CACHE_BITS;
const SUFFIX_CACHE_MASK: usize = SUFFIX_CACHE_SIZE - 1;

const LCA_CACHE_BITS: usize = 11; // 2048 entries = 32 KB per worker (L1/L2 resident)
const LCA_CACHE_SIZE: usize = 1 << LCA_CACHE_BITS;
const LCA_CACHE_MASK: usize = LCA_CACHE_SIZE - 1;

/// Combined codon lookup: low byte = ASCII amino acid (or b'*'), high byte = BLOSUM62 diagonal score.
/// Eliminates the dependent second table lookup `BLOSUM62_DIAG_ASCII[aa]` in the 6-frame inner loop.
const CODON_INFO: [u16; 256] = {
    let mut t = [0u16; 256];
    let mut i = 0usize;
    while i < 256 {
        let aa = CODON_TO_AA[i];
        let sc = BLOSUM62_DIAG_ASCII[aa as usize];
        t[i] = (aa as u16) | ((sc as u16) << 8);
        i += 1;
    }
    t
};
const BLOSUM62_DIAG_ASCII: [u32; 256] = {
    let mut t = [0u32; 256];
    t[b'A' as usize] = 4;
    t[b'R' as usize] = 5;
    t[b'N' as usize] = 6;
    t[b'D' as usize] = 6;
    t[b'C' as usize] = 9;
    t[b'Q' as usize] = 5;
    t[b'E' as usize] = 5;
    t[b'G' as usize] = 6;
    t[b'H' as usize] = 8;
    t[b'I' as usize] = 4;
    t[b'L' as usize] = 4;
    t[b'K' as usize] = 5;
    t[b'M' as usize] = 5;
    t[b'F' as usize] = 6;
    t[b'P' as usize] = 7;
    t[b'S' as usize] = 4;
    t[b'T' as usize] = 5;
    t[b'W' as usize] = 11;
    t[b'Y' as usize] = 7;
    t[b'V' as usize] = 4;
    t
};

#[derive(Clone, Copy)]
enum ChunkReadOutcome {
    Unclassified,
    CachedLca(u64),
    Pending {
        tid_start: u32,
        tid_len: u32,
        lca_key: u64, // u64::MAX if not cacheable
    },
}

struct WorkerState {
    fwd_2bit: Vec<u8>,
    rc_2bit: Vec<u8>,
    frames: [Vec<u8>; 3],
    frag_pool: Vec<u8>,
    frag_heap: BinaryHeap<FragEntry>,
    next_seq_no: u32,
    seq_num_buf: Vec<u8>,
    match_buf: Vec<KaijuMatch>,
    next_idx: Vec<usize>,
    samelen_idx: Vec<usize>,
    best_matches_si: Vec<KaijuMatch>,
    best_matches_verbose: Vec<(u32, u32)>,
    match_ids_u64: Vec<u64>,
    match_ids_iseq: Vec<usize>,
    lca_scratch: Vec<u64>,
    seg_scratch: SegScratch,
    seg_locs: Vec<(usize, usize)>,
    best_match_score: u32,
    // Fast batched suffix resolution + per-thread memoization caches
    pending_ks: Vec<u64>,
    pending_fixups: Vec<u32>,
    batch_iseqs: Vec<u32>,
    chunk_outcomes: Vec<ChunkReadOutcome>,
    chunk_tids: Vec<u64>,
    suffix_cache_k: Vec<u64>,   // u64::MAX = empty
    suffix_cache_v: Vec<u32>,   // iseq
    lca_cache_k: Vec<u64>,      // packed (start << 20) | len, u64::MAX = empty
    lca_cache_v: Vec<u64>,      // lca
}

impl WorkerState {
    fn new() -> Self {
        Self {
            fwd_2bit: Vec::with_capacity(1024),
            rc_2bit: Vec::with_capacity(1024),
            frames: [
                Vec::with_capacity(512),
                Vec::with_capacity(512),
                Vec::with_capacity(512),
            ],
            frag_pool: Vec::with_capacity(8192),
            frag_heap: BinaryHeap::with_capacity(128),
            next_seq_no: 0,
            seq_num_buf: Vec::with_capacity(512),
            match_buf: Vec::with_capacity(256),
            next_idx: Vec::with_capacity(64),
            samelen_idx: Vec::with_capacity(64),
            best_matches_si: Vec::with_capacity(32),
            best_matches_verbose: Vec::with_capacity(32),
            match_ids_u64: Vec::with_capacity(64),
            match_ids_iseq: Vec::with_capacity(64),
            lca_scratch: Vec::with_capacity(64),
            seg_scratch: SegScratch::new(),
            seg_locs: Vec::with_capacity(16),
            best_match_score: 0,
            pending_ks: Vec::with_capacity(1024),
            pending_fixups: Vec::with_capacity(1024),
            batch_iseqs: Vec::with_capacity(1024),
            chunk_outcomes: Vec::with_capacity(CHUNK_READS),
            chunk_tids: Vec::with_capacity(1024),
            suffix_cache_k: vec![u64::MAX; SUFFIX_CACHE_SIZE],
            suffix_cache_v: vec![0u32; SUFFIX_CACHE_SIZE],
            lca_cache_k: vec![u64::MAX; LCA_CACHE_SIZE],
            lca_cache_v: vec![0u64; LCA_CACHE_SIZE],
        }
    }

    #[inline]
    fn reset_read(&mut self) {
        self.frag_pool.clear();
        self.frag_heap.clear();
        self.next_seq_no = 0;
        self.best_matches_si.clear();
        self.best_matches_verbose.clear();
        self.best_match_score = 0;
    }

    #[inline]
    fn extract_dna_fragments(&mut self, dna: &[u8], cfg: &ClassifyConfig) {
        if cfg.mode == SearchMode::GreedyBlosum {
            self.extract_dna_fragments_impl::<true>(dna, cfg);
        } else {
            self.extract_dna_fragments_impl::<false>(dna, cfg);
        }
    }

    /// Monomorphized 3x-unrolled 6-frame translation with combined CODON_INFO table (1 load per codon)
    /// and direct unchecked writes into pre-reserved frame buffers (zero capacity branch per codon).
    fn extract_dna_fragments_impl<const IS_GREEDY: bool>(
        &mut self,
        dna: &[u8],
        cfg: &ClassifyConfig,
    ) {
        let n = dna.len();
        if n < 3 {
            return;
        }
        self.fwd_2bit.resize(n, 0);
        self.rc_2bit.resize(n, 0);
        unsafe {
            kaiju_dna_to_2bit_pair(
                dna.as_ptr(),
                n,
                self.fwd_2bit.as_mut_ptr(),
                self.rc_2bit.as_mut_ptr(),
            );
        }

        let min_len = cfg.min_fragment_length;
        let min_score = cfg.min_score;
        let n_codons = n - 2;
        let cap = n / 3 + 2;
        for f in &mut self.frames {
            f.clear();
            if f.capacity() < cap {
                f.reserve(cap - f.capacity());
            }
        }
        let mut fscores = [0u32; 3];
        let mut flens = [0usize; 3];
        let fptrs = [
            self.frames[0].as_mut_ptr(),
            self.frames[1].as_mut_ptr(),
            self.frames[2].as_mut_ptr(),
        ];

        // Helper macro to emit one codon into frame buffer `fidx`
        macro_rules! push_codon {
            ($fidx:expr, $code:expr) => {{
                let fi = $fidx;
                let info = CODON_INFO[$code & 0xFF];
                let aa = info as u8;
                if aa == b'*' {
                    let flen = flens[fi];
                    if flen >= min_len {
                        let key = if IS_GREEDY { fscores[fi] } else { flen as u32 };
                        if !IS_GREEDY || key >= min_score {
                            let off = self.frag_pool.len() as u32;
                            unsafe {
                                self.frag_pool
                                    .extend_from_slice(std::slice::from_raw_parts(fptrs[fi], flen));
                            }
                            let order = Reverse(self.next_seq_no);
                            self.next_seq_no += 1;
                            self.frag_heap.push(FragEntry {
                                key,
                                order,
                                pool_off: off,
                                pool_len: flen as u32,
                                num_mm: 0,
                                seg_checked: false,
                                diff: 0,
                                si0: 0,
                                si1: 0,
                                matchlen: 0,
                            });
                        }
                    }
                    flens[fi] = 0;
                    fscores[fi] = 0;
                } else {
                    let fl = flens[fi];
                    unsafe {
                        *fptrs[fi].add(fl) = aa;
                    }
                    flens[fi] = fl + 1;
                    if IS_GREEDY {
                        fscores[fi] += (info >> 8) as u32;
                    }
                }
            }};
        }

        macro_rules! flush_frames {
            () => {{
                for fi in 0..3usize {
                    let flen = flens[fi];
                    if flen >= min_len {
                        let key = if IS_GREEDY { fscores[fi] } else { flen as u32 };
                        if !IS_GREEDY || key >= min_score {
                            let off = self.frag_pool.len() as u32;
                            unsafe {
                                self.frag_pool
                                    .extend_from_slice(std::slice::from_raw_parts(fptrs[fi], flen));
                            }
                            let order = Reverse(self.next_seq_no);
                            self.next_seq_no += 1;
                            self.frag_heap.push(FragEntry {
                                key,
                                order,
                                pool_off: off,
                                pool_len: flen as u32,
                                num_mm: 0,
                                seg_checked: false,
                                diff: 0,
                                si0: 0,
                                si1: 0,
                                matchlen: 0,
                            });
                        }
                    }
                    flens[fi] = 0;
                    fscores[fi] = 0;
                }
            }};
        }

        // Forward 3 frames (3x unrolled)
        let fwd = self.fwd_2bit.as_ptr();
        let mut pos = 0usize;
        while pos + 3 <= n_codons {
            let b0 = unsafe { *fwd.add(pos) as usize };
            let b1 = unsafe { *fwd.add(pos + 1) as usize };
            let b2 = unsafe { *fwd.add(pos + 2) as usize };
            let b3 = unsafe { *fwd.add(pos + 3) as usize };
            let b4 = unsafe { *fwd.add(pos + 4) as usize };
            push_codon!(0, (b0 << 4) | (b1 << 2) | b2);
            push_codon!(1, (b1 << 4) | (b2 << 2) | b3);
            push_codon!(2, (b2 << 4) | (b3 << 2) | b4);
            pos += 3;
        }
        let mut fidx = 0usize;
        while pos < n_codons {
            let code = unsafe {
                ((*fwd.add(pos) as usize) << 4)
                    | ((*fwd.add(pos + 1) as usize) << 2)
                    | (*fwd.add(pos + 2) as usize)
            };
            push_codon!(fidx, code);
            pos += 1;
            fidx += 1;
        }
        flush_frames!();

        // Reverse complement 3 frames (peel head until rpos % 3 == 0, then 3x unrolled, exact frame parity!)
        let rc = self.rc_2bit.as_ptr();
        let mut rpos = n_codons;
        let rem = rpos % 3;
        if rem == 2 {
            rpos -= 2;
            let b3 = unsafe { *rc.add(rpos + 3) as usize };
            let b2 = unsafe { *rc.add(rpos + 2) as usize };
            let b1 = unsafe { *rc.add(rpos + 1) as usize };
            let b0 = unsafe { *rc.add(rpos) as usize };
            push_codon!(1, (b3 << 4) | (b2 << 2) | b1);
            push_codon!(0, (b2 << 4) | (b1 << 2) | b0);
        } else if rem == 1 {
            rpos -= 1;
            let b2 = unsafe { *rc.add(rpos + 2) as usize };
            let b1 = unsafe { *rc.add(rpos + 1) as usize };
            let b0 = unsafe { *rc.add(rpos) as usize };
            push_codon!(0, (b2 << 4) | (b1 << 2) | b0);
        }
        while rpos >= 3 {
            rpos -= 3;
            let b4 = unsafe { *rc.add(rpos + 4) as usize };
            let b3 = unsafe { *rc.add(rpos + 3) as usize };
            let b2 = unsafe { *rc.add(rpos + 2) as usize };
            let b1 = unsafe { *rc.add(rpos + 1) as usize };
            let b0 = unsafe { *rc.add(rpos) as usize };
            push_codon!(2, (b4 << 4) | (b3 << 2) | b2);
            push_codon!(1, (b3 << 4) | (b2 << 2) | b1);
            push_codon!(0, (b2 << 4) | (b1 << 2) | b0);
        }
        flush_frames!();
    }

    fn extract_protein_fragments(&mut self, prot: &[u8], cfg: &ClassifyConfig) {
        self.frames[0].clear();
        let min_len = cfg.min_fragment_length;
        let is_greedy = cfg.mode == SearchMode::GreedyBlosum;
        let min_score = cfg.min_score;
        for &b in prot {
            let up = b.to_ascii_uppercase();
            if AA_TO_IDX[up as usize] < 20 {
                self.frames[0].push(up);
            } else {
                let flen = self.frames[0].len();
                if flen >= min_len {
                    let key = if is_greedy {
                        calc_score(&self.frames[0], 0)
                    } else {
                        flen as u32
                    };
                    if !is_greedy || key >= min_score {
                        let off = self.frag_pool.len() as u32;
                        self.frag_pool.extend_from_slice(&self.frames[0]);
                        let order = Reverse(self.next_seq_no);
                        self.next_seq_no += 1;
                        self.frag_heap.push(FragEntry {
                            key,
                            order,
                            pool_off: off,
                            pool_len: flen as u32,
                            num_mm: 0,
                            seg_checked: false,
                            diff: 0,
                            si0: 0,
                            si1: 0,
                            matchlen: 0,
                        });
                    }
                }
                self.frames[0].clear();
            }
        }
        let flen = self.frames[0].len();
        if flen >= min_len {
            let key = if is_greedy {
                calc_score(&self.frames[0], 0)
            } else {
                flen as u32
            };
            if !is_greedy || key >= min_score {
                let off = self.frag_pool.len() as u32;
                self.frag_pool.extend_from_slice(&self.frames[0]);
                let order = Reverse(self.next_seq_no);
                self.next_seq_no += 1;
                self.frag_heap.push(FragEntry {
                    key,
                    order,
                    pool_off: off,
                    pool_len: flen as u32,
                    num_mm: 0,
                    seg_checked: false,
                    diff: 0,
                    si0: 0,
                    si1: 0,
                    matchlen: 0,
                });
            }
        }
    }

    fn get_next_fragment(&mut self, min_key: u32, cfg: &ClassifyConfig) -> Option<FragEntry> {
        let top = self.frag_heap.peek()?;
        if top.key < min_key {
            return None;
        }
        let mut f = self.frag_heap.pop()?;

        while cfg.seg && !f.seg_checked {
            let off = f.pool_off as usize;
            let len = f.pool_len as usize;
            let has_seg = self
                .seg_scratch
                .seg_filter(&self.frag_pool[off..off + len], &mut self.seg_locs);
            if has_seg {
                // Exact match to stock ConsumerThread.cpp lines 337 & 353: strict `>` min_fragment_length!
                let mut start = 0usize;
                for i in 0..self.seg_locs.len() {
                    let (left, right) = self.seg_locs[i];
                    let piece_len = left.saturating_sub(start);
                    if piece_len > cfg.min_fragment_length {
                        let p_off = off + start;
                        match cfg.mode {
                            SearchMode::GreedyBlosum => {
                                let score = calc_score(&self.frag_pool[p_off..p_off + piece_len], 0);
                                if score >= cfg.min_score {
                                    let order = Reverse(self.next_seq_no);
                                    self.next_seq_no += 1;
                                    self.frag_heap.push(FragEntry {
                                        key: score,
                                        order,
                                        pool_off: p_off as u32,
                                        pool_len: piece_len as u32,
                                        num_mm: 0,
                                        seg_checked: true,
                                        diff: 0,
                                        si0: 0,
                                        si1: 0,
                                        matchlen: 0,
                                    });
                                }
                            }
                            SearchMode::Mem => {
                                let order = Reverse(self.next_seq_no);
                                self.next_seq_no += 1;
                                self.frag_heap.push(FragEntry {
                                    key: piece_len as u32,
                                    order,
                                    pool_off: p_off as u32,
                                    pool_len: piece_len as u32,
                                    num_mm: 0,
                                    seg_checked: true,
                                    diff: 0,
                                    si0: 0,
                                    si1: 0,
                                    matchlen: 0,
                                });
                            }
                        }
                    }
                    start = right + 1;
                }
                let len_last = len.saturating_sub(start);
                if len_last > cfg.min_fragment_length {
                    let p_off = off + start;
                    match cfg.mode {
                        SearchMode::GreedyBlosum => {
                            let score = calc_score(&self.frag_pool[p_off..p_off + len_last], 0);
                            if score >= cfg.min_score {
                                let order = Reverse(self.next_seq_no);
                                self.next_seq_no += 1;
                                self.frag_heap.push(FragEntry {
                                    key: score,
                                    order,
                                    pool_off: p_off as u32,
                                    pool_len: len_last as u32,
                                    num_mm: 0,
                                    seg_checked: true,
                                    diff: 0,
                                    si0: 0,
                                    si1: 0,
                                    matchlen: 0,
                                });
                            }
                        }
                        SearchMode::Mem => {
                            let order = Reverse(self.next_seq_no);
                            self.next_seq_no += 1;
                            self.frag_heap.push(FragEntry {
                                key: len_last as u32,
                                order,
                                pool_off: p_off as u32,
                                pool_len: len_last as u32,
                                num_mm: 0,
                                seg_checked: true,
                                diff: 0,
                                si0: 0,
                                si1: 0,
                                matchlen: 0,
                            });
                        }
                    }
                }
                match self.frag_heap.peek() {
                    Some(top) if top.key >= min_key => {
                        f = self.frag_heap.pop().unwrap();
                    }
                    _ => return None,
                }
            } else {
                return Some(f);
            }
        }
        Some(f)
    }

    #[inline]
    fn translate_to_nums(&mut self, pool_off: usize, pool_len: usize, index: &KaijuIndex) {
        self.seq_num_buf.resize(pool_len, 0);
        let trans = &index.trans;
        for (dst, &b) in self.seq_num_buf[..pool_len]
            .iter_mut()
            .zip(&self.frag_pool[pool_off..pool_off + pool_len])
        {
            *dst = trans[(b & 0x7F) as usize];
        }
    }

    fn add_mismatch_variants(
        &mut self,
        f: &FragEntry,
        pos: usize,
        erase_pos: Option<usize>,
        si: KaijuMatch,
        index: &KaijuIndex,
        cfg: &ClassifyConfig,
    ) {
        let orig_off = f.pool_off as usize;
        let orig_len = f.pool_len as usize;
        let new_len = match erase_pos {
            Some(ep) if ep < orig_len => ep,
            _ => orig_len,
        };
        let orig_char = self.frag_pool[orig_off + pos];
        let orig_aa = AA_TO_IDX[orig_char as usize] as usize;
        if orig_aa >= 20 {
            return;
        }
        let frag_score = if new_len == orig_len {
            f.key as i32
        } else {
            calc_score(&self.frag_pool[orig_off..orig_off + new_len], f.diff) as i32
        };
        let base_score = frag_score - (BLOSUM62_DIAG[orig_aa] as i32);
        let min_thresh = (self.best_match_score.max(cfg.min_score)) as i32;

        let si0 = si.start;
        let si1 = si.start + (si.len as u64);

        // Ultra-fast singleton interval path: read the single BWT byte directly -> 0 or 1 occ call!
        if si.len == 1 && index.is_fast() {
            let sym = index.bwt_at(si0);
            if (sym as usize) < 32 {
                let itv = index.sym_to_aa[sym as usize];
                if itv != orig_char {
                    let itv_aa = AA_TO_IDX[itv as usize] as usize;
                    if itv_aa < 20 {
                        let score_after = base_score + (B62[orig_aa][itv_aa] as i32);
                        if score_after >= min_thresh {
                            let n0 = index.occ_single(sym, si0);
                            let new_off = self.frag_pool.len();
                            self.frag_pool
                                .extend_from_within(orig_off..orig_off + new_len);
                            self.frag_pool[new_off + pos] = itv;
                            let d = (B62[orig_aa][itv_aa] as i32) - (BLOSUM62_DIAG[itv_aa] as i32);
                            let order = Reverse(self.next_seq_no);
                            self.next_seq_no += 1;
                            self.frag_heap.push(FragEntry {
                                key: score_after as u32,
                                order,
                                pool_off: new_off as u32,
                                pool_len: new_len as u32,
                                num_mm: f.num_mm + 1,
                                seg_checked: true,
                                diff: f.diff + d,
                                si0: n0,
                                si1: n0 + 1,
                                matchlen: si.ql + 1,
                            });
                        }
                    }
                }
            }
            return;
        }

        // Fast bitmask pre-filter for small intervals (avoids up to 19 wasted UpdateSI calls!)
        let present_mask = if si.len <= 32 && index.is_fast() {
            index.bwt_mask_small(si0, si1)
        } else {
            u32::MAX
        };

        let subst_row = &BLOSUM_SUBST[orig_aa];
        for &itv in subst_row {
            let itv_aa = AA_TO_IDX[itv as usize] as usize;
            let score_after = base_score + (B62[orig_aa][itv_aa] as i32);
            if score_after < min_thresh {
                break;
            }
            let sym = index.trans[itv as usize];
            if (sym as usize) < 24 && (present_mask & (1u32 << sym)) == 0 {
                continue;
            }
            if let Some((n0, n1)) = index.update_si(sym, si0, si1) {
                let new_off = self.frag_pool.len();
                self.frag_pool
                    .extend_from_within(orig_off..orig_off + new_len);
                self.frag_pool[new_off + pos] = itv;
                let d = (B62[orig_aa][itv_aa] as i32) - (BLOSUM62_DIAG[itv_aa] as i32);
                let order = Reverse(self.next_seq_no);
                self.next_seq_no += 1;
                self.frag_heap.push(FragEntry {
                    key: score_after as u32,
                    order,
                    pool_off: new_off as u32,
                    pool_len: new_len as u32,
                    num_mm: f.num_mm + 1,
                    seg_checked: true,
                    diff: f.diff + d,
                    si0: n0,
                    si1: n1,
                    matchlen: si.ql + 1,
                });
            }
        }
    }

    /// Reconstruct exact stock insert_SI_sorted linked-list structure (head, next_idx, samelen_idx)
    /// over `self.match_buf[0..n]`.
    fn build_stock_si_list(&mut self, n: usize) -> usize {
        self.next_idx.clear();
        self.samelen_idx.clear();
        self.next_idx.resize(n, usize::MAX);
        self.samelen_idx.resize(n, usize::MAX);

        let mut head = 0usize;
        for idx in 1..n {
            let new_ql = self.match_buf[idx].ql;
            if self.match_buf[head].ql < new_ql {
                self.next_idx[idx] = head;
                head = idx;
                continue;
            }
            let mut tmp = head;
            while self.next_idx[tmp] != usize::MAX
                && self.match_buf[self.next_idx[tmp]].ql >= new_ql
            {
                tmp = self.next_idx[tmp];
            }
            if self.match_buf[tmp].ql == new_ql {
                self.samelen_idx[idx] = self.samelen_idx[tmp];
                self.samelen_idx[tmp] = idx;
            } else {
                self.next_idx[idx] = self.next_idx[tmp];
                self.next_idx[tmp] = idx;
            }
        }
        head
    }

    fn eval_match_scores_rec(
        &mut self,
        idx: usize,
        f: &FragEntry,
        cfg: &ClassifyConfig,
    ) {
        if idx == usize::MAX {
            return;
        }
        let sl = self.samelen_idx[idx];
        let nx = self.next_idx[idx];
        if sl != usize::MAX {
            self.eval_match_scores_rec(sl, f, cfg);
        }
        if nx != usize::MAX && (self.match_buf[nx].ql as usize) >= cfg.min_fragment_length {
            self.eval_match_scores_rec(nx, f, cfg);
        }

        let m = self.match_buf[idx];
        let off = f.pool_off as usize + m.qi as usize;
        let ql = m.ql as usize;
        let score = calc_score(&self.frag_pool[off..off + ql], f.diff);
        if score < cfg.min_score {
            return;
        }
        if score > self.best_match_score {
            self.best_matches_si.clear();
            self.best_matches_si.push(m);
            self.best_match_score = score;
            if cfg.verbose {
                self.best_matches_verbose.clear();
                self.best_matches_verbose.push((off as u32, ql as u32));
            }
        } else if score == self.best_match_score {
            self.best_matches_si.push(m);
            if cfg.verbose {
                self.best_matches_verbose.push((off as u32, ql as u32));
            }
        }
    }

    /// MEM classification (exact match to stock classify_length).
    /// Returns `(best_len, has_hits)`.
    fn classify_mem(&mut self, index: &KaijuIndex, cfg: &ClassifyConfig) -> (u32, bool) {
        let mut longest_len: u32 = 0;
        self.best_matches_si.clear();
        self.best_matches_verbose.clear();

        while let Some(f) = self.get_next_fragment(longest_len, cfg) {
            let off = f.pool_off as usize;
            let len = f.pool_len as usize;
            self.translate_to_nums(off, len, index);
            let min_l = (cfg.min_fragment_length as u32).max(longest_len) as i32;
            let n = index.greedy_exact(&self.seq_num_buf, min_l, &mut self.match_buf);
            if n == 0 {
                continue;
            }
            let ql = self.match_buf[0].ql as u32;
            // In stock greedyExact, nodes are prepended to `first`, so `first` is the LAST discovered
            // match (`match_buf[n - 1]`). Keep `match_buf[n - 1]` for verbose substring parity.
            let head_match = self.match_buf[n - 1];
            if ql > longest_len {
                self.best_matches_si.clear();
                self.best_matches_si.extend_from_slice(&self.match_buf[..n]);
                longest_len = ql;
                if cfg.verbose {
                    self.best_matches_verbose.clear();
                    self.best_matches_verbose
                        .push((f.pool_off + head_match.qi as u32, head_match.ql as u32));
                }
            } else if ql == longest_len {
                self.best_matches_si.extend_from_slice(&self.match_buf[..n]);
                if cfg.verbose {
                    self.best_matches_verbose
                        .push((f.pool_off + head_match.qi as u32, head_match.ql as u32));
                }
            }
        }

        (longest_len, !self.best_matches_si.is_empty())
    }

    /// GreedyBLOSUM classification (exact match to stock classify_greedyblosum).
    /// Returns `(best_score, has_hits)`.
    fn classify_greedy(&mut self, index: &KaijuIndex, cfg: &ClassifyConfig) -> (u32, bool) {
        self.best_matches_si.clear();
        self.best_matches_verbose.clear();
        self.best_match_score = 0;

        while let Some(f) = self.get_next_fragment(self.best_match_score, cfg) {
            let off = f.pool_off as usize;
            let len = f.pool_len as usize;
            let num_mm = f.num_mm as u32;
            self.translate_to_nums(off, len, index);

            if num_mm > 0 {
                let min_l = if num_mm == cfg.mismatches {
                    cfg.min_fragment_length as i32
                } else {
                    f.matchlen
                };
                let Some(m) = index.extend_with_start(
                    &self.seq_num_buf,
                    min_l,
                    f.si0,
                    f.si1,
                    f.matchlen,
                ) else {
                    continue;
                };
                if cfg.mismatches > 0 && num_mm < cfg.mismatches {
                    let right_end = (m.qi + m.ql - 1) as usize;
                    if m.qi > 0 && right_end + 1 >= cfg.min_fragment_length {
                        let erase_pos = if right_end < len - 1 {
                            Some(right_end + 1)
                        } else {
                            None
                        };
                        self.add_mismatch_variants(&f, (m.qi - 1) as usize, erase_pos, m, index, cfg);
                    }
                }
                if (m.ql as usize) < cfg.min_fragment_length {
                    continue;
                }
                let m_off = off + m.qi as usize;
                let ql = m.ql as usize;
                let score = calc_score(&self.frag_pool[m_off..m_off + ql], f.diff);
                if score >= cfg.min_score {
                    if score > self.best_match_score {
                        self.best_matches_si.clear();
                        self.best_matches_si.push(m);
                        self.best_match_score = score;
                        if cfg.verbose {
                            self.best_matches_verbose.clear();
                            self.best_matches_verbose.push((m_off as u32, ql as u32));
                        }
                    } else if score == self.best_match_score {
                        self.best_matches_si.push(m);
                        if cfg.verbose {
                            self.best_matches_verbose.push((m_off as u32, ql as u32));
                        }
                    }
                }
            } else {
                // Compute exact score-bound j_min: smallest j where prefix_score[0..=j] >= max(best_match_score, min_score).
                let thresh = self.best_match_score.max(cfg.min_score);
                let mut acc = 0u32;
                let mut j_min = len as i32;
                for (pos, &aa) in self.frag_pool[off..off + len].iter().enumerate() {
                    acc += BLOSUM62_DIAG_ASCII[aa as usize];
                    if acc >= thresh {
                        j_min = pos as i32;
                        break;
                    }
                }
                let n = index.max_matches(
                    &self.seq_num_buf,
                    cfg.seed_length as i32,
                    0,
                    j_min,
                    &mut self.match_buf,
                );
                if n == 0 {
                    continue;
                }
                let head = self.build_stock_si_list(n);
                let longest_ql = self.match_buf[head].ql as usize;

                if cfg.mismatches > 0 && num_mm < cfg.mismatches {
                    // Exact match to stock line 485: si_it = si_it->samelen ? si_it->samelen : si_it->next;
                    let mut cur = head;
                    while cur != usize::MAX {
                        let m = self.match_buf[cur];
                        let right_end = (m.qi + m.ql - 1) as usize;
                        if m.qi > 0 && right_end + 1 >= cfg.min_fragment_length {
                            let erase_pos = if right_end < len - 1 {
                                Some(right_end + 1)
                            } else {
                                None
                            };
                            self.add_mismatch_variants(
                                &f,
                                (m.qi - 1) as usize,
                                erase_pos,
                                m,
                                index,
                                cfg,
                            );
                        }
                        let sl = self.samelen_idx[cur];
                        cur = if sl != usize::MAX {
                            sl
                        } else {
                            self.next_idx[cur]
                        };
                    }
                }

                if longest_ql < cfg.min_fragment_length {
                    continue;
                }
                self.eval_match_scores_rec(head, &f, cfg);
            }
        }

        (self.best_match_score, !self.best_matches_si.is_empty())
    }

    #[allow(clippy::too_many_arguments)]
    fn classify_read_into(
        &mut self,
        name: &[u8],
        seq1: &[u8],
        seq2: Option<&[u8]>,
        index: &KaijuIndex,
        taxonomy: Option<&Taxonomy>,
        cfg: &ClassifyConfig,
        out: &mut Vec<u8>,
    ) {
        self.reset_read();

        // Short-read early exit matching stock Kaiju/KaijuX/KaijuP
        if cfg.input_is_protein || cfg.kind == ClassifyKind::KaijuP {
            if seq1.len() < cfg.min_fragment_length {
                out.extend_from_slice(b"U\t");
                out.extend_from_slice(name);
                out.extend_from_slice(b"\t0\n");
                return;
            }
            self.extract_protein_fragments(seq1, cfg);
            if cfg.kind == ClassifyKind::KaijuP && self.frag_heap.is_empty() {
                out.extend_from_slice(b"U\t");
                out.extend_from_slice(name);
                out.extend_from_slice(b"\t0\n");
                return;
            }
        } else {
            let min_nt = cfg.min_fragment_length * 3;
            let too_short = match seq2 {
                Some(s2) => seq1.len() < min_nt && s2.len() < min_nt,
                None => seq1.len() < min_nt,
            };
            if too_short {
                out.extend_from_slice(b"U\t");
                out.extend_from_slice(name);
                out.extend_from_slice(b"\t0\n");
                return;
            }
            self.extract_dna_fragments(seq1, cfg);
            if let Some(s2) = seq2 {
                self.extract_dna_fragments(s2, cfg);
            }
        }

        let (best_val, has_hits) = match cfg.mode {
            SearchMode::Mem => self.classify_mem(index, cfg),
            SearchMode::GreedyBlosum => self.classify_greedy(index, cfg),
        };

        if !has_hits {
            out.extend_from_slice(b"U\t");
            out.extend_from_slice(name);
            if cfg.kind == ClassifyKind::Kaiju {
                out.extend_from_slice(b"\t0\n");
            } else {
                out.push(b'\n');
            }
            return;
        }

        match cfg.kind {
            ClassifyKind::Kaiju => {
                // Ultra-fast single-interval LCA cache (non-verbose mode)
                let mut lca_cached: Option<u64> = None;
                if !cfg.verbose && self.best_matches_si.len() == 1 {
                    let m = self.best_matches_si[0];
                    if m.start < (1u64 << 44) && m.len < (1u32 << 20) {
                        let key = (m.start << 20) | (m.len as u64);
                        let slot =
                            ((key.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> (64 - LCA_CACHE_BITS))
                                as usize
                                & LCA_CACHE_MASK;
                        if self.lca_cache_k[slot] == key {
                            lca_cached = Some(self.lca_cache_v[slot]);
                        }
                    }
                }

                let lca = if let Some(cached) = lca_cached {
                    cached
                } else {
                    self.match_ids_u64.clear();
                    self.pending_ks.clear();
                    for &m in &self.best_matches_si {
                        for k in m.start..m.start + (m.len as u64) {
                            let slot = ((k.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                                >> (64 - SUFFIX_CACHE_BITS))
                                as usize
                                & SUFFIX_CACHE_MASK;
                            if self.suffix_cache_k[slot] == k {
                                let iseq = self.suffix_cache_v[slot] as usize;
                                let tid = index.seq_taxon_ids[iseq];
                                if tid != u64::MAX {
                                    self.match_ids_u64.push(tid);
                                }
                            } else {
                                self.pending_ks.push(k);
                            }
                        }
                    }
                    if !self.pending_ks.is_empty() {
                        if self.pending_ks.len() >= 3 && index.is_fast() {
                            index.get_suffix_iseq_batch(&self.pending_ks, &mut self.batch_iseqs);
                            for (&k, &iseq_u32) in
                                self.pending_ks.iter().zip(self.batch_iseqs.iter())
                            {
                                let slot = ((k.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                                    >> (64 - SUFFIX_CACHE_BITS))
                                    as usize
                                    & SUFFIX_CACHE_MASK;
                                self.suffix_cache_k[slot] = k;
                                self.suffix_cache_v[slot] = iseq_u32;
                                let tid = index.seq_taxon_ids[iseq_u32 as usize];
                                if tid != u64::MAX {
                                    self.match_ids_u64.push(tid);
                                }
                            }
                        } else {
                            for &k in &self.pending_ks {
                                let iseq = index.get_suffix_iseq(k);
                                let slot = ((k.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                                    >> (64 - SUFFIX_CACHE_BITS))
                                    as usize
                                    & SUFFIX_CACHE_MASK;
                                self.suffix_cache_k[slot] = k;
                                self.suffix_cache_v[slot] = iseq as u32;
                                let tid = index.seq_taxon_ids[iseq];
                                if tid != u64::MAX {
                                    self.match_ids_u64.push(tid);
                                }
                            }
                        }
                    }
                    self.match_ids_u64.sort_unstable();
                    self.match_ids_u64.dedup();
                    let tax = taxonomy.expect("taxonomy required in kaiju mode");
                    let computed =
                        tax.lca_from_ids(&self.match_ids_u64, cfg.verbose, &mut self.lca_scratch);
                    if !cfg.verbose && self.best_matches_si.len() == 1 {
                        let m = self.best_matches_si[0];
                        if m.start < (1u64 << 44) && m.len < (1u32 << 20) {
                            let key = (m.start << 20) | (m.len as u64);
                            let slot = ((key.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                                >> (64 - LCA_CACHE_BITS))
                                as usize
                                & LCA_CACHE_MASK;
                            self.lca_cache_k[slot] = key;
                            self.lca_cache_v[slot] = computed;
                        }
                    }
                    computed
                };
                if lca > 0 {
                    out.extend_from_slice(b"C\t");
                    out.extend_from_slice(name);
                    out.push(b'\t');
                    write_u64_ascii(lca, out);
                    if cfg.verbose {
                        out.push(b'\t');
                        write_u64_ascii(best_val as u64, out);
                        out.push(b'\t');
                        for &tid in &self.match_ids_u64 {
                            write_u64_ascii(tid, out);
                            out.push(b',');
                        }
                        out.push(b'\t');
                        for &(moff, mlen) in &self.best_matches_verbose {
                            out.extend_from_slice(
                                &self.frag_pool[moff as usize..(moff + mlen) as usize],
                            );
                            out.push(b',');
                        }
                    }
                    out.push(b'\n');
                } else {
                    out.extend_from_slice(b"U\t");
                    out.extend_from_slice(name);
                    out.extend_from_slice(b"\t0\n");
                }
            }
            ClassifyKind::KaijuX | ClassifyKind::KaijuP => {
                self.match_ids_iseq.clear();
                for &m in &self.best_matches_si {
                    for k in m.start..m.start + (m.len as u64) {
                        let iseq = index.get_suffix_iseq(k);
                        self.match_ids_iseq.push(iseq);
                    }
                }
                self.match_ids_iseq.sort_unstable();
                self.match_ids_iseq.dedup();

                out.extend_from_slice(b"C\t");
                out.extend_from_slice(name);
                out.push(b'\t');
                write_u64_ascii(best_val as u64, out);
                out.push(b'\t');
                for &iseq in &self.match_ids_iseq {
                    out.extend_from_slice(index.ids[iseq].as_bytes());
                    out.push(b',');
                }
                out.push(b'\t');
                for &(moff, mlen) in &self.best_matches_verbose {
                    out.extend_from_slice(&self.frag_pool[moff as usize..(moff + mlen) as usize]);
                    out.push(b',');
                }
                out.push(b'\n');
            }
        }
    }

    /// Two-pass chunk processor for non-verbose `kaiju` mode:
    /// Pass 1 collects all uncached suffix-array positions across the entire 512-read chunk,
    /// then resolves them in ONE 8-way software-pipelined batch (8x MLP even for single-hit reads!),
    /// then Pass 2 computes LCAs and formats exact TSV output in original read order.
    fn process_chunk_into(
        &mut self,
        chunk: &ReadChunk,
        index: &KaijuIndex,
        taxonomy: Option<&Taxonomy>,
        cfg: &ClassifyConfig,
        out: &mut Vec<u8>,
    ) {
        let n = chunk.len();
        if cfg.kind != ClassifyKind::Kaiju || cfg.verbose || !index.is_fast() {
            for i in 0..n {
                let name =
                    &chunk.names[chunk.name_offs[i] as usize..chunk.name_offs[i + 1] as usize];
                let s1 =
                    &chunk.seqs1[chunk.seq1_offs[i] as usize..chunk.seq1_offs[i + 1] as usize];
                let s2 = if chunk.paired {
                    Some(&chunk.seqs2[chunk.seq2_offs[i] as usize..chunk.seq2_offs[i + 1] as usize])
                } else {
                    None
                };
                self.classify_read_into(name, s1, s2, index, taxonomy, cfg, out);
            }
            return;
        }

        self.chunk_outcomes.clear();
        self.chunk_tids.clear();
        self.pending_ks.clear();
        self.pending_fixups.clear();

        // Pass 1: classify reads & enqueue all uncached suffix positions across the chunk
        for i in 0..n {
            let s1 = &chunk.seqs1[chunk.seq1_offs[i] as usize..chunk.seq1_offs[i + 1] as usize];
            let s2 = if chunk.paired {
                Some(&chunk.seqs2[chunk.seq2_offs[i] as usize..chunk.seq2_offs[i + 1] as usize])
            } else {
                None
            };

            self.reset_read();
            let short = if cfg.input_is_protein {
                if s1.len() < cfg.min_fragment_length {
                    true
                } else {
                    self.extract_protein_fragments(s1, cfg);
                    false
                }
            } else {
                let min_nt = cfg.min_fragment_length * 3;
                let too_short = match s2 {
                    Some(b2) => s1.len() < min_nt && b2.len() < min_nt,
                    None => s1.len() < min_nt,
                };
                if too_short {
                    true
                } else {
                    self.extract_dna_fragments(s1, cfg);
                    if let Some(b2) = s2 {
                        self.extract_dna_fragments(b2, cfg);
                    }
                    false
                }
            };

            if short {
                self.chunk_outcomes.push(ChunkReadOutcome::Unclassified);
                continue;
            }

            let (_best_val, has_hits) = match cfg.mode {
                SearchMode::Mem => self.classify_mem(index, cfg),
                SearchMode::GreedyBlosum => self.classify_greedy(index, cfg),
            };
            if !has_hits {
                self.chunk_outcomes.push(ChunkReadOutcome::Unclassified);
                continue;
            }

            let mut lca_key = u64::MAX;
            if self.best_matches_si.len() == 1 {
                let m = self.best_matches_si[0];
                if m.start < (1u64 << 44) && m.len < (1u32 << 20) {
                    let key = (m.start << 20) | (m.len as u64);
                    let slot = ((key.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> (64 - LCA_CACHE_BITS))
                        as usize
                        & LCA_CACHE_MASK;
                    if self.lca_cache_k[slot] == key {
                        self.chunk_outcomes
                            .push(ChunkReadOutcome::CachedLca(self.lca_cache_v[slot]));
                        continue;
                    }
                    lca_key = key;
                }
            }

            let tid_start = self.chunk_tids.len() as u32;
            for &m in &self.best_matches_si {
                for k in m.start..m.start + (m.len as u64) {
                    let slot = ((k.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> (64 - SUFFIX_CACHE_BITS))
                        as usize
                        & SUFFIX_CACHE_MASK;
                    if self.suffix_cache_k[slot] == k {
                        let iseq = self.suffix_cache_v[slot] as usize;
                        self.chunk_tids.push(index.seq_taxon_ids[iseq]);
                    } else {
                        let dst_idx = self.chunk_tids.len() as u32;
                        self.chunk_tids.push(u64::MAX);
                        self.pending_ks.push(k);
                        self.pending_fixups.push(dst_idx);
                    }
                }
            }
            let tid_len = (self.chunk_tids.len() as u32) - tid_start;
            self.chunk_outcomes.push(ChunkReadOutcome::Pending {
                tid_start,
                tid_len,
                lca_key,
            });
        }

        // Batch 8-way software-pipelined SA checkpoint walk across the entire chunk!
        if !self.pending_ks.is_empty() {
            index.get_suffix_iseq_batch(&self.pending_ks, &mut self.batch_iseqs);
            for ((&k, &iseq_u32), &dst_idx) in self
                .pending_ks
                .iter()
                .zip(self.batch_iseqs.iter())
                .zip(self.pending_fixups.iter())
            {
                let slot = ((k.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> (64 - SUFFIX_CACHE_BITS))
                    as usize
                    & SUFFIX_CACHE_MASK;
                self.suffix_cache_k[slot] = k;
                self.suffix_cache_v[slot] = iseq_u32;
                self.chunk_tids[dst_idx as usize] = index.seq_taxon_ids[iseq_u32 as usize];
            }
        }

        // Pass 2: compute LCA and format output lines in exact read order
        let tax = taxonomy.expect("taxonomy required in kaiju mode");
        for i in 0..n {
            let name = &chunk.names[chunk.name_offs[i] as usize..chunk.name_offs[i + 1] as usize];
            match self.chunk_outcomes[i] {
                ChunkReadOutcome::Unclassified => {
                    out.extend_from_slice(b"U\t");
                    out.extend_from_slice(name);
                    out.extend_from_slice(b"\t0\n");
                }
                ChunkReadOutcome::CachedLca(lca) => {
                    if lca > 0 {
                        out.extend_from_slice(b"C\t");
                        out.extend_from_slice(name);
                        out.push(b'\t');
                        write_u64_ascii(lca, out);
                        out.push(b'\n');
                    } else {
                        out.extend_from_slice(b"U\t");
                        out.extend_from_slice(name);
                        out.extend_from_slice(b"\t0\n");
                    }
                }
                ChunkReadOutcome::Pending {
                    tid_start,
                    tid_len,
                    lca_key,
                } => {
                    self.match_ids_u64.clear();
                    let s = tid_start as usize;
                    let e = s + tid_len as usize;
                    for &tid in &self.chunk_tids[s..e] {
                        if tid != u64::MAX {
                            self.match_ids_u64.push(tid);
                        }
                    }
                    let lca = if self.match_ids_u64.len() == 1 {
                        self.match_ids_u64[0]
                    } else {
                        self.match_ids_u64.sort_unstable();
                        self.match_ids_u64.dedup();
                        tax.lca_from_ids(&self.match_ids_u64, false, &mut self.lca_scratch)
                    };
                    if lca_key != u64::MAX {
                        let slot =
                            ((lca_key.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> (64 - LCA_CACHE_BITS))
                                as usize
                                & LCA_CACHE_MASK;
                        self.lca_cache_k[slot] = lca_key;
                        self.lca_cache_v[slot] = lca;
                    }
                    if lca > 0 {
                        out.extend_from_slice(b"C\t");
                        out.extend_from_slice(name);
                        out.push(b'\t');
                        write_u64_ascii(lca, out);
                        out.push(b'\n');
                    } else {
                        out.extend_from_slice(b"U\t");
                        out.extend_from_slice(name);
                        out.extend_from_slice(b"\t0\n");
                    }
                }
            }
        }
    }
}

#[cfg(not(feature = "blood-backport"))]
#[inline]
fn write_u64_ascii(mut v: u64, out: &mut Vec<u8>) {
    if v == 0 {
        out.push(b'0');
        return;
    }
    let mut buf = [0u8; 20];
    let mut i = 20usize;
    while v > 0 {
        i -= 1;
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
    }
    out.extend_from_slice(&buf[i..]);
}

#[cfg(feature = "blood-backport")]
mod packed_decimal {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../shared/packed_decimal.rs"));
}

#[cfg(feature = "blood-backport")]
#[inline]
fn write_u64_ascii(v: u64, out: &mut Vec<u8>) {
    packed_decimal::push_u64(out, v);
}

#[cfg(all(test, feature = "blood-backport"))]
#[test]
fn packed_output_matches_display() {
    let mut bytes = vec![b'#'];
    for n in [0, 9, 10, 99, 100, 99_999_999, 100_000_000, u64::MAX] {
        bytes.truncate(1);
        write_u64_ascii(n, &mut bytes);
        assert_eq!(bytes, format!("#{n}").as_bytes());
    }
}

// ============================================================================
// Public Entrypoint: Single-Threaded Fast Path & Deadlock-Free Multi-Threaded Pipeline
// ============================================================================

pub fn run_classify(
    in1_path: &Path,
    in2_path: Option<&Path>,
    out_path: Option<&Path>,
    index: &KaijuIndex,
    taxonomy: Option<&Taxonomy>,
    cfg: &ClassifyConfig,
) -> Result<(), String> {
    let paired = in2_path.is_some();
    let mut reader1 = FastxReader::open(in1_path, paired)?;
    let mut reader2 = match in2_path {
        Some(p2) => Some(FastxReader::open(p2, true)?),
        None => None,
    };

    let writer: Box<dyn Write + Send> = match out_path {
        Some(p) => {
            let f = File::create(p)
                .map_err(|e| format!("Could not open file {} for writing: {}", p.display(), e))?;
            Box::new(BufWriter::with_capacity(1 << 20, f))
        }
        None => Box::new(BufWriter::with_capacity(1 << 20, io::stdout())),
    };

    if cfg.num_threads <= 1 {
        return run_single_threaded(
            &mut reader1,
            reader2.as_mut(),
            writer,
            in1_path,
            in2_path,
            index,
            taxonomy,
            cfg,
        );
    }

    run_multi_threaded(
        reader1,
        reader2,
        writer,
        in1_path,
        in2_path,
        index,
        taxonomy,
        cfg,
    )
}

#[allow(clippy::too_many_arguments)]
fn read_next_chunk(
    reader1: &mut FastxReader,
    reader2: Option<&mut FastxReader>,
    chunk: &mut ReadChunk,
    chunk_id: u64,
    in1_path: &Path,
    in2_path: Option<&Path>,
    name2: &mut Vec<u8>,
    line_scratch: &mut Vec<u8>,
) -> Result<bool, String> {
    chunk.clear(chunk_id);
    let mut r2_opt = reader2;

    for _ in 0..CHUNK_READS {
        let name_start = chunk.names.len();
        let got1 = reader1.next_record_append(&mut chunk.names, &mut chunk.seqs1, line_scratch)?;
        if !got1 {
            // Check if file2 has extra reads (matches stock Kaiju warning)
            if let Some(ref mut r2) = r2_opt {
                name2.clear();
                if r2.next_record_append(name2, &mut chunk.seqs2, line_scratch)? {
                    if let Some(p2) = in2_path {
                        eprintln!(
                            "Warning: File {} has more reads then file {}",
                            p2.display(),
                            in1_path.display()
                        );
                    }
                }
            }
            break;
        }
        chunk.name_offs.push(chunk.names.len() as u32);
        chunk.seq1_offs.push(chunk.seqs1.len() as u32);
        if let Some(ref mut r2) = r2_opt {
            name2.clear();
            let got2 = r2.next_record_append(name2, &mut chunk.seqs2, line_scratch)?;
            if !got2 {
                return Err(format!(
                    "Error: File {} contains more reads then file {}",
                    in1_path.display(),
                    in2_path.unwrap().display()
                ));
            }
            if &chunk.names[name_start..] != name2.as_slice() {
                return Err(
                    "Error: Read names are not identical between the two input files. Probably reads are not in the same order in both files.".to_string()
                );
            }
            chunk.seq2_offs.push(chunk.seqs2.len() as u32);
        }
    }

    Ok(chunk.len() > 0)
}

#[allow(clippy::too_many_arguments)]
fn run_single_threaded(
    reader1: &mut FastxReader,
    mut reader2: Option<&mut FastxReader>,
    mut writer: Box<dyn Write + Send>,
    in1_path: &Path,
    in2_path: Option<&Path>,
    index: &KaijuIndex,
    taxonomy: Option<&Taxonomy>,
    cfg: &ClassifyConfig,
) -> Result<(), String> {
    let mut state = WorkerState::new();
    let mut name2 = Vec::with_capacity(128);
    let mut line_scratch = Vec::with_capacity(512);
    let mut out_buf = Vec::with_capacity(1 << 18);
    let mut chunk = ReadChunk::new(0, reader2.is_some());
    let mut chunk_id: u64 = 0;

    while read_next_chunk(
        reader1,
        reader2.as_deref_mut(),
        &mut chunk,
        chunk_id,
        in1_path,
        in2_path,
        &mut name2,
        &mut line_scratch,
    )? {
        chunk_id += 1;
        state.process_chunk_into(&chunk, index, taxonomy, cfg, &mut out_buf);
        if out_buf.len() >= (1 << 18) {
            writer
                .write_all(&out_buf)
                .map_err(|e| format!("Write error: {}", e))?;
            out_buf.clear();
        }
    }

    if !out_buf.is_empty() {
        writer
            .write_all(&out_buf)
            .map_err(|e| format!("Write error: {}", e))?;
    }
    writer.flush().map_err(|e| format!("Flush error: {}", e))?;
    Ok(())
}

fn record_error(abort: &AtomicBool, err_slot: &Mutex<Option<String>>, msg: String) {
    abort.store(true, AtomicOrdering::Release);
    if let Ok(mut guard) = err_slot.lock() {
        if guard.is_none() {
            *guard = Some(msg);
        }
    }
}

struct R2Batch {
    names: Vec<u8>,
    name_offs: Vec<u32>,
    seqs: Vec<u8>,
    seq_offs: Vec<u32>,
}

impl R2Batch {
    fn new() -> Self {
        let mut b = Self {
            names: Vec::with_capacity(CHUNK_READS * 32),
            name_offs: Vec::with_capacity(CHUNK_READS + 1),
            seqs: Vec::with_capacity(CHUNK_READS * 160),
            seq_offs: Vec::with_capacity(CHUNK_READS + 1),
        };
        b.name_offs.push(0);
        b.seq_offs.push(0);
        b
    }

    #[inline]
    fn clear(&mut self) {
        self.names.clear();
        self.name_offs.clear();
        self.name_offs.push(0);
        self.seqs.clear();
        self.seq_offs.clear();
        self.seq_offs.push(0);
    }

    #[inline]
    fn len(&self) -> usize {
        self.name_offs.len() - 1
    }
}

type OutChunk = (u64, Vec<u8>);

#[allow(clippy::too_many_arguments)]
fn run_multi_threaded(
    mut reader1: FastxReader,
    reader2: Option<FastxReader>,
    mut writer: Box<dyn Write + Send>,
    in1_path: &Path,
    in2_path: Option<&Path>,
    index: &KaijuIndex,
    taxonomy: Option<&Taxonomy>,
    cfg: &ClassifyConfig,
) -> Result<(), String> {
    let paired = reader2.is_some();
    let cap = (cfg.num_threads * 4).clamp(8, 64);
    let (work_tx, work_rx): (Sender<ReadChunk>, Receiver<ReadChunk>) = bounded(cap);
    let (out_tx, out_rx): (Sender<OutChunk>, Receiver<OutChunk>) = bounded(cap);
    // Non-blocking recycle pools eliminate per-chunk heap churn with zero deadlock risk.
    let (free_chunk_tx, free_chunk_rx): (Sender<ReadChunk>, Receiver<ReadChunk>) = bounded(cap + 2);
    let (free_buf_tx, free_buf_rx): (Sender<Vec<u8>>, Receiver<Vec<u8>>) = bounded(cap + 2);

    let abort = AtomicBool::new(false);
    let first_err: Mutex<Option<String>> = Mutex::new(None);

    std::thread::scope(|scope| {
        // 0. Optional concurrent R2 reader thread for PE mode (overlaps R1/R2 .gz inflate & parsing)
        let r2_channels = reader2.map(|mut r2| {
            let (r2_tx, r2_rx): (Sender<R2Batch>, Receiver<R2Batch>) = bounded(6);
            let (r2_free_tx, r2_free_rx): (Sender<R2Batch>, Receiver<R2Batch>) = bounded(8);
            let abort_r2 = &abort;
            let err_r2 = &first_err;
            scope.spawn(move || {
                let mut scratch = Vec::with_capacity(512);
                loop {
                    if abort_r2.load(AtomicOrdering::Acquire) {
                        break;
                    }
                    let mut batch = r2_free_rx.try_recv().unwrap_or_else(|_| R2Batch::new());
                    batch.clear();
                    for _ in 0..CHUNK_READS {
                        match r2.next_record_append(&mut batch.names, &mut batch.seqs, &mut scratch)
                        {
                            Ok(true) => {
                                batch.name_offs.push(batch.names.len() as u32);
                                batch.seq_offs.push(batch.seqs.len() as u32);
                            }
                            Ok(false) => break,
                            Err(msg) => {
                                record_error(abort_r2, err_r2, msg);
                                return;
                            }
                        }
                    }
                    if batch.len() == 0 {
                        break;
                    }
                    if r2_tx.send(batch).is_err() {
                        break;
                    }
                }
            });
            (r2_rx, r2_free_tx)
        });

        // 1. Writer thread: owns out_rx exclusively. On write error, drops out_rx + sets abort.
        let abort_ref = &abort;
        let err_ref = &first_err;
        let buf_ret = free_buf_tx;
        scope.spawn(move || {
            let rx = out_rx;
            let mut pending: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
            let mut next_id: u64 = 0;

            while let Ok((cid, buf)) = rx.recv() {
                if abort_ref.load(AtomicOrdering::Acquire) {
                    break;
                }
                pending.insert(cid, buf);
                while let Some(mut data) = pending.remove(&next_id) {
                    if let Err(e) = writer.write_all(&data) {
                        record_error(abort_ref, err_ref, format!("Write error: {}", e));
                        drop(rx);
                        return;
                    }
                    data.clear();
                    let _ = buf_ret.try_send(data);
                    next_id += 1;
                }
            }
            if !abort_ref.load(AtomicOrdering::Acquire) {
                while let Some(data) = pending.remove(&next_id) {
                    if let Err(e) = writer.write_all(&data) {
                        record_error(abort_ref, err_ref, format!("Write error: {}", e));
                        break;
                    }
                    next_id += 1;
                }
                if let Err(e) = writer.flush() {
                    record_error(abort_ref, err_ref, format!("Flush error: {}", e));
                }
            }
            // rx is dropped unconditionally here
        });

        // 2. Worker threads: each owns a clone of work_rx and out_tx; dropped unconditionally on exit.
        for _ in 0..cfg.num_threads {
            let rx = work_rx.clone();
            let tx = out_tx.clone();
            let chunk_ret = free_chunk_tx.clone();
            let buf_pool = free_buf_rx.clone();
            let abort_w = &abort;
            scope.spawn(move || {
                let mut state = WorkerState::new();
                while let Ok(chunk) = rx.recv() {
                    if abort_w.load(AtomicOrdering::Acquire) {
                        break;
                    }
                    let cid = chunk.chunk_id;
                    let mut buf = buf_pool
                        .try_recv()
                        .unwrap_or_else(|_| Vec::with_capacity(chunk.len() * 40));
                    buf.clear();
                    state.process_chunk_into(&chunk, index, taxonomy, cfg, &mut buf);
                    let _ = chunk_ret.try_send(chunk);
                    if tx.send((cid, buf)).is_err() {
                        break;
                    }
                }
                // rx and tx dropped unconditionally here
            });
        }
        // Drop parent copies so channels close immediately when reader/workers finish!
        drop(work_rx);
        drop(out_tx);
        drop(free_chunk_tx);
        drop(free_buf_rx);

        // 3. Reader runs on main thread inside scope, owning work_tx exclusively.
        // Any error drops work_tx immediately, unblocking all workers cleanly!
        let mut line_scratch = Vec::with_capacity(512);
        let mut chunk_id: u64 = 0;
        let mut r2_cur: Option<R2Batch> = None;
        let mut r2_idx: usize = 0;

        loop {
            if abort.load(AtomicOrdering::Acquire) {
                break;
            }
            let mut chunk = free_chunk_rx
                .try_recv()
                .unwrap_or_else(|_| ReadChunk::new(chunk_id, paired));

            if let Some((ref r2_rx, ref r2_free_tx)) = r2_channels {
                chunk.clear(chunk_id);
                let mut read_err: Option<String> = None;
                for _ in 0..CHUNK_READS {
                    let name_start = chunk.names.len();
                    match reader1.next_record_append(
                        &mut chunk.names,
                        &mut chunk.seqs1,
                        &mut line_scratch,
                    ) {
                        Ok(true) => {
                            chunk.name_offs.push(chunk.names.len() as u32);
                            chunk.seq1_offs.push(chunk.seqs1.len() as u32);
                        }
                        Ok(false) => {
                            let has_more_r2 = if let Some(ref b) = r2_cur {
                                r2_idx < b.len()
                            } else {
                                r2_rx.recv().is_ok()
                            };
                            if has_more_r2 {
                                if let Some(p2) = in2_path {
                                    eprintln!(
                                        "Warning: File {} has more reads then file {}",
                                        p2.display(),
                                        in1_path.display()
                                    );
                                }
                            }
                            break;
                        }
                        Err(msg) => {
                            read_err = Some(msg);
                            break;
                        }
                    }

                    // Fetch matching R2 record from concurrent R2Batch stream
                    let mut got_r2 = false;
                    loop {
                        if let Some(ref b) = r2_cur {
                            if r2_idx < b.len() {
                                got_r2 = true;
                                break;
                            }
                        }
                        if let Some(old) = r2_cur.take() {
                            let _ = r2_free_tx.try_send(old);
                        }
                        match r2_rx.recv() {
                            Ok(next_b) => {
                                r2_cur = Some(next_b);
                                r2_idx = 0;
                            }
                            Err(_) => break,
                        }
                    }
                    if !got_r2 {
                        read_err = Some(format!(
                            "Error: File {} contains more reads then file {}",
                            in1_path.display(),
                            in2_path.unwrap().display()
                        ));
                        break;
                    }
                    let b = r2_cur.as_ref().unwrap();
                    let n2 = &b.names[b.name_offs[r2_idx] as usize..b.name_offs[r2_idx + 1] as usize];
                    if &chunk.names[name_start..] != n2 {
                        read_err = Some(
                            "Error: Read names are not identical between the two input files. Probably reads are not in the same order in both files.".to_string(),
                        );
                        break;
                    }
                    let s2 = &b.seqs[b.seq_offs[r2_idx] as usize..b.seq_offs[r2_idx + 1] as usize];
                    chunk.seqs2.extend_from_slice(s2);
                    chunk.seq2_offs.push(chunk.seqs2.len() as u32);
                    r2_idx += 1;
                }
                if let Some(msg) = read_err {
                    record_error(&abort, &first_err, msg);
                    break;
                }
                if chunk.len() == 0 {
                    break;
                }
                chunk_id += 1;
                if work_tx.send(chunk).is_err() {
                    break;
                }
            } else {
                let mut name2 = Vec::new();
                match read_next_chunk(
                    &mut reader1,
                    None,
                    &mut chunk,
                    chunk_id,
                    in1_path,
                    in2_path,
                    &mut name2,
                    &mut line_scratch,
                ) {
                    Ok(true) => {
                        chunk_id += 1;
                        if work_tx.send(chunk).is_err() {
                            break;
                        }
                    }
                    Ok(false) => break,
                    Err(msg) => {
                        record_error(&abort, &first_err, msg);
                        break;
                    }
                }
            }
        }
        drop(r2_channels);
        // Unconditionally close work_tx BEFORE scope joins workers & writer!
        drop(work_tx);
    });

    if let Some(err) = first_err.into_inner().unwrap_or(None) {
        return Err(err);
    }
    Ok(())
}
