//! Exact SAMtools pileup/mpileup base and quality string parser with SIMD fast path
//! and full indel (`+Nseq` / `-Nseq`) support.

use crate::gpu::VsGpuSampleOut;
use crate::simd::{self, VsPileupCounts};
use crate::stats;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndelAllele {
    pub is_del: bool,
    pub seq: Vec<u8>, // uppercase inserted/deleted sequence
    pub fwd: u32,
    pub rev: u32,
    pub qsum: u64,
}

impl IndelAllele {
    #[inline]
    pub fn count(&self) -> u32 {
        self.fwd + self.rev
    }

    #[allow(dead_code)]
    pub fn format_var(&self) -> String {
        let mut s = String::with_capacity(self.seq.len() + 1);
        s.push(if self.is_del { '-' } else { '+' });
        for &b in &self.seq {
            s.push(b as char);
        }
        s
    }

    pub fn format_readcounts_tag(&self) -> String {
        let kind = if self.is_del { "DEL" } else { "INS" };
        let seq = std::str::from_utf8(&self.seq).unwrap_or("");
        format!("{kind}-{}-{seq}", self.seq.len())
    }
}

#[derive(Clone, Debug, Default)]
pub struct SampleTally {
    pub raw_depth: u32,
    pub qual_depth: u32,
    pub ref_fwd: u32,
    pub ref_rev: u32,
    pub ref_qsum: u64,
    pub acgt_fwd: [u32; 4],
    pub acgt_rev: [u32; 4],
    pub acgt_qsum: [u64; 4],
    pub star_cnt: u32,
    pub n_cnt: u32,
    pub indels: Vec<IndelAllele>,
    pub total_indel_reads: u32,
    /// Optional precomputed best SNP variant p-value from GPU.
    pub gpu_best_var_pval: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AlleleKind {
    None,
    Snp(u8),            // 'A','C','G','T'
    Indel(bool, Vec<u8>), // (is_del, uppercase seq)
}

impl AlleleKind {
    pub fn is_indel(&self) -> bool {
        matches!(self, AlleleKind::Indel(_, _))
    }

    pub fn is_snp(&self) -> bool {
        matches!(self, AlleleKind::Snp(_))
    }

    #[allow(dead_code)]
    pub fn format_var(&self) -> String {
        match self {
            AlleleKind::None => ".".to_string(),
            AlleleKind::Snp(b) => (*b as char).to_string(),
            AlleleKind::Indel(is_del, seq) => {
                let mut s = String::with_capacity(seq.len() + 1);
                s.push(if *is_del { '-' } else { '+' });
                for &c in seq {
                    s.push(c as char);
                }
                s
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct BestVariant {
    pub allele: AlleleKind,
    pub reads1: u32,
    pub reads2: u32,
    pub reads1_plus: u32,
    pub reads1_minus: u32,
    pub reads2_plus: u32,
    pub reads2_minus: u32,
    pub avg_qual1: u32,
    pub avg_qual2: u32,
    pub freq: f64,
}

impl SampleTally {
    #[inline]
    pub fn ref_reads(&self) -> u32 {
        self.ref_fwd + self.ref_rev
    }

    pub fn from_simd_counts(raw_depth: u32, ref_code: u8, c: &VsPileupCounts) -> Self {
        let mut t = SampleTally {
            raw_depth,
            qual_depth: c.qual_depth,
            ref_fwd: c.ref_fwd,
            ref_rev: c.ref_rev,
            ref_qsum: c.ref_qsum,
            acgt_fwd: [c.a_fwd, c.c_fwd, c.g_fwd, c.t_fwd],
            acgt_rev: [c.a_rev, c.c_rev, c.g_rev, c.t_rev],
            acgt_qsum: [c.a_qsum, c.c_qsum, c.g_qsum, c.t_qsum],
            star_cnt: c.star_cnt,
            n_cnt: c.n_cnt,
            indels: Vec::new(),
            total_indel_reads: 0,
            gpu_best_var_pval: None,
        };
        if (ref_code as usize) < 4 {
            let ri = ref_code as usize;
            t.ref_fwd += t.acgt_fwd[ri];
            t.ref_rev += t.acgt_rev[ri];
            t.ref_qsum += t.acgt_qsum[ri];
            t.acgt_fwd[ri] = 0;
            t.acgt_rev[ri] = 0;
            t.acgt_qsum[ri] = 0;
        }
        t
    }

    pub fn from_gpu_out(raw_depth: u32, ref_code: u8, o: &VsGpuSampleOut) -> Self {
        let mut t = SampleTally {
            raw_depth,
            qual_depth: o.qual_depth,
            ref_fwd: o.ref_fwd,
            ref_rev: o.ref_rev,
            ref_qsum: o.ref_qsum as u64,
            acgt_fwd: [o.a_fwd, o.c_fwd, o.g_fwd, o.t_fwd],
            acgt_rev: [o.a_rev, o.c_rev, o.g_rev, o.t_rev],
            acgt_qsum: [
                o.a_qsum as u64,
                o.c_qsum as u64,
                o.g_qsum as u64,
                o.t_qsum as u64,
            ],
            star_cnt: o.star_cnt,
            n_cnt: o.n_cnt,
            indels: Vec::new(),
            total_indel_reads: 0,
            gpu_best_var_pval: Some(o.best_var_pval),
        };
        if (ref_code as usize) < 4 {
            let ri = ref_code as usize;
            t.ref_fwd += t.acgt_fwd[ri];
            t.ref_rev += t.acgt_rev[ri];
            t.ref_qsum += t.acgt_qsum[ri];
            t.acgt_fwd[ri] = 0;
            t.acgt_rev[ri] = 0;
            t.acgt_qsum[ri] = 0;
        }
        t
    }

    /// Count all allele stats for a specific target allele.
    pub fn stats_for_allele(&self, allele: &AlleleKind) -> BestVariant {
        let r1 = self.ref_fwd + self.ref_rev;
        let avg_q1 = if r1 > 0 {
            (self.ref_qsum / r1 as u64) as u32
        } else {
            0
        };
        let (r2p, r2m, q2sum) = match allele {
            AlleleKind::None => (0, 0, 0),
            AlleleKind::Snp(b) => {
                let idx = stats::base_to_code(*b) as usize;
                if idx < 4 {
                    (self.acgt_fwd[idx], self.acgt_rev[idx], self.acgt_qsum[idx])
                } else {
                    (0, 0, 0)
                }
            }
            AlleleKind::Indel(is_del, seq) => {
                if let Some(ind) = self
                    .indels
                    .iter()
                    .find(|x| x.is_del == *is_del && x.seq == *seq)
                {
                    (ind.fwd, ind.rev, ind.qsum)
                } else {
                    (0, 0, 0)
                }
            }
        };
        let r2 = r2p + r2m;
        let avg_q2 = if r2 > 0 { (q2sum / r2 as u64) as u32 } else { 0 };
        let denom = self.qual_depth.max(r1 + r2);
        let freq = if denom > 0 {
            (r2 as f64) / (denom as f64)
        } else {
            0.0
        };
        BestVariant {
            allele: allele.clone(),
            reads1: r1,
            reads2: r2,
            reads1_plus: self.ref_fwd,
            reads1_minus: self.ref_rev,
            reads2_plus: r2p,
            reads2_minus: r2m,
            avg_qual1: avg_q1,
            avg_qual2: avg_q2,
            freq,
        }
    }

    /// Pick the highest-support non-reference allele (SNP or indel).
    /// Ties break deterministically in order A, C, G, T, then indels.
    pub fn best_variant(&self) -> BestVariant {
        let mut best_kind = AlleleKind::None;
        let mut best_cnt = 0u32;

        for i in 0..4 {
            let cnt = self.acgt_fwd[i] + self.acgt_rev[i];
            if cnt > best_cnt {
                best_cnt = cnt;
                best_kind = AlleleKind::Snp(stats::code_to_base(i as u8));
            }
        }
        for ind in &self.indels {
            let cnt = ind.count();
            if cnt > best_cnt {
                best_cnt = cnt;
                best_kind = AlleleKind::Indel(ind.is_del, ind.seq.clone());
            }
        }
        self.stats_for_allele(&best_kind)
    }

    /// Return all candidate variant alleles meeting `min_reads2` (used by `pileup2snp`/`pileup2indel`).
    pub fn all_snp_alleles(&self, min_reads2: u32) -> Vec<BestVariant> {
        let mut out = Vec::new();
        for i in 0..4 {
            let cnt = self.acgt_fwd[i] + self.acgt_rev[i];
            if cnt >= min_reads2 {
                out.push(self.stats_for_allele(&AlleleKind::Snp(stats::code_to_base(i as u8))));
            }
        }
        out
    }

    pub fn all_indel_alleles(&self, min_reads2: u32) -> Vec<BestVariant> {
        let mut out = Vec::new();
        for ind in &self.indels {
            if ind.count() >= min_reads2 {
                out.push(
                    self.stats_for_allele(&AlleleKind::Indel(ind.is_del, ind.seq.clone())),
                );
            }
        }
        out
    }
}

/// Parse one sample's `(raw_depth, bases, quals)` into `SampleTally`.
/// Uses C11 AVX-512/AVX2/scalar SIMD fast path when no `+`/`-` indels are present,
/// and falls back seamlessly to the exact indel-aware parser when indels occur.
pub fn parse_sample(
    raw_depth: u32,
    ref_base: u8,
    bases: &[u8],
    quals: &[u8],
    min_qual: u8,
) -> SampleTally {
    if raw_depth == 0 || bases.is_empty() || (bases.len() == 1 && bases[0] == b'*' && quals.is_empty()) {
        return SampleTally {
            raw_depth,
            ..Default::default()
        };
    }
    let min_qual_ascii = min_qual.saturating_add(33);
    let ref_code = stats::base_to_code(ref_base);

    if let Some(c) = simd::scan_pileup_fast(bases, quals, min_qual_ascii) {
        return SampleTally::from_simd_counts(raw_depth, ref_code, &c);
    }

    parse_sample_with_indels(raw_depth, ref_code, bases, quals, min_qual_ascii)
}

/// Exact pileup parser handling `^X`, `$`, `+Nseq`, `-Nseq`, `*`, `<`, `>`, `N`.
pub fn parse_sample_with_indels(
    raw_depth: u32,
    ref_code: u8,
    bases: &[u8],
    quals: &[u8],
    min_qual_ascii: u8,
) -> SampleTally {
    let mut t = SampleTally {
        raw_depth,
        ..Default::default()
    };

    let blen = bases.len();
    let qlen = quals.len();
    let mut bi = 0usize;
    let mut qi = 0usize;

    while bi < blen {
        let b = bases[bi];
        if b == b'^' {
            bi += 2;
            continue;
        }
        if b == b'$' {
            bi += 1;
            continue;
        }
        if b == b'+' || b == b'-' {
            // Orphan indel without preceding base: skip safely
            bi += 1;
            let mut n = 0usize;
            while bi < blen && bases[bi].is_ascii_digit() {
                n = n.saturating_mul(10).saturating_add((bases[bi] - b'0') as usize);
                bi += 1;
            }
            bi = (bi + n).min(blen);
            continue;
        }

        let q = if qi < qlen { quals[qi] } else { 0 };
        bi += 1;
        qi += 1;

        // Check if an indel immediately follows this base (skipping optional '$' end marker?
        // In SAMtools mpileup, indel '+Nseq'/'-Nseq' immediately follows the anchor base,
        // before any '$').
        let mut attached_indel: Option<(bool, &[u8])> = None;
        if bi < blen && (bases[bi] == b'+' || bases[bi] == b'-') {
            let is_del = bases[bi] == b'-';
            bi += 1;
            let mut n = 0usize;
            while bi < blen && bases[bi].is_ascii_digit() {
                n = n.saturating_mul(10).saturating_add((bases[bi] - b'0') as usize);
                bi += 1;
            }
            let end = (bi + n).min(blen);
            let seq = &bases[bi..end];
            bi = end;
            if !seq.is_empty() {
                attached_indel = Some((is_del, seq));
            }
        }

        if q < min_qual_ascii {
            continue;
        }
        let phred = (q - 33) as u64;

        if let Some((is_del, raw_seq)) = attached_indel {
            t.qual_depth += 1;
            t.total_indel_reads += 1;
            let is_fwd = raw_seq[0].is_ascii_uppercase();
            let mut up = Vec::with_capacity(raw_seq.len());
            for &ch in raw_seq {
                up.push(ch.to_ascii_uppercase());
            }
            if let Some(existing) = t
                .indels
                .iter_mut()
                .find(|x| x.is_del == is_del && x.seq == up)
            {
                if is_fwd {
                    existing.fwd += 1;
                } else {
                    existing.rev += 1;
                }
                existing.qsum += phred;
            } else {
                t.indels.push(IndelAllele {
                    is_del,
                    seq: up,
                    fwd: if is_fwd { 1 } else { 0 },
                    rev: if is_fwd { 0 } else { 1 },
                    qsum: phred,
                });
            }
            continue;
        }

        match b {
            b'.' => {
                t.ref_fwd += 1;
                t.ref_qsum += phred;
                t.qual_depth += 1;
            }
            b',' => {
                t.ref_rev += 1;
                t.ref_qsum += phred;
                t.qual_depth += 1;
            }
            b'A' => {
                if ref_code == 0 {
                    t.ref_fwd += 1;
                    t.ref_qsum += phred;
                } else {
                    t.acgt_fwd[0] += 1;
                    t.acgt_qsum[0] += phred;
                }
                t.qual_depth += 1;
            }
            b'a' => {
                if ref_code == 0 {
                    t.ref_rev += 1;
                    t.ref_qsum += phred;
                } else {
                    t.acgt_rev[0] += 1;
                    t.acgt_qsum[0] += phred;
                }
                t.qual_depth += 1;
            }
            b'C' => {
                if ref_code == 1 {
                    t.ref_fwd += 1;
                    t.ref_qsum += phred;
                } else {
                    t.acgt_fwd[1] += 1;
                    t.acgt_qsum[1] += phred;
                }
                t.qual_depth += 1;
            }
            b'c' => {
                if ref_code == 1 {
                    t.ref_rev += 1;
                    t.ref_qsum += phred;
                } else {
                    t.acgt_rev[1] += 1;
                    t.acgt_qsum[1] += phred;
                }
                t.qual_depth += 1;
            }
            b'G' => {
                if ref_code == 2 {
                    t.ref_fwd += 1;
                    t.ref_qsum += phred;
                } else {
                    t.acgt_fwd[2] += 1;
                    t.acgt_qsum[2] += phred;
                }
                t.qual_depth += 1;
            }
            b'g' => {
                if ref_code == 2 {
                    t.ref_rev += 1;
                    t.ref_qsum += phred;
                } else {
                    t.acgt_rev[2] += 1;
                    t.acgt_qsum[2] += phred;
                }
                t.qual_depth += 1;
            }
            b'T' => {
                if ref_code == 3 {
                    t.ref_fwd += 1;
                    t.ref_qsum += phred;
                } else {
                    t.acgt_fwd[3] += 1;
                    t.acgt_qsum[3] += phred;
                }
                t.qual_depth += 1;
            }
            b't' => {
                if ref_code == 3 {
                    t.ref_rev += 1;
                    t.ref_qsum += phred;
                } else {
                    t.acgt_rev[3] += 1;
                    t.acgt_qsum[3] += phred;
                }
                t.qual_depth += 1;
            }
            b'*' => {
                t.star_cnt += 1;
                t.qual_depth += 1;
            }
            b'N' | b'n' => {
                t.n_cnt += 1;
                t.qual_depth += 1;
            }
            b'<' | b'>' => {}
            _ => {}
        }
    }

    t
}

/// Fast ASCII decimal unsigned integer parser.
#[inline]
pub fn parse_u32(bytes: &[u8]) -> Option<u32> {
    if bytes.is_empty() {
        return None;
    }
    let mut v = 0u32;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        v = v.checked_mul(10)?.checked_add((b - b'0') as u32)?;
    }
    Some(v)
}

/// Split a tab-separated pileup/mpileup line (without trailing `\r`/`\n`) into slices.
#[inline]
pub fn split_tabs<'a>(line: &'a [u8], out: &mut Vec<&'a [u8]>) {
    out.clear();
    let mut start = 0usize;
    for (i, &b) in line.iter().enumerate() {
        if b == b'\t' {
            out.push(&line[start..i]);
            start = i + 1;
        }
    }
    out.push(&line[start..]);
}

#[inline]
pub fn trim_line(line: &[u8]) -> &[u8] {
    let mut end = line.len();
    while end > 0 && (line[end - 1] == b'\n' || line[end - 1] == b'\r') {
        end -= 1;
    }
    &line[..end]
}
