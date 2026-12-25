use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

pub const INITIAL_CONSTANT_F32: f64 = 1.329_227_995_784_916e36;

pub const SIMD_SCALAR: i32 = 0;
pub const SIMD_AVX2: i32 = 1;
pub const SIMD_AVX512: i32 = 2;

#[repr(C)]
struct GatkPhmmReadC {
    bases: *const u8,
    match_emit: *const f32,
    mismatch_emit: *const f32,
    m2m: *const f32,
    m2i: *const f32,
    m2d: *const f32,
    i2m: *const f32,
    i2i: *const f32,
    d2m: *const f32,
    d2d: *const f32,
    len: usize,
}

extern "C" {
    fn gatk_phmm_detect_simd() -> i32;
    fn gatk_phmm_has_avx2() -> i32;
    fn gatk_phmm_has_avx512() -> i32;
    fn gatk_phmm_dispatch_batch(
        mode: i32,
        read: *const GatkPhmmReadC,
        haps: *const *const u8,
        hap_lens: *const usize,
        num_haps: usize,
        out_raw: *mut f32,
        out_fallback: *mut u8,
        scratch_f32: *mut f32,
        scratch_hap: *mut u8,
    );
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdMode {
    Auto,
    Avx512,
    Avx2,
    Scalar,
}

impl SimdMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "avx512" | "avx-512" => Ok(Self::Avx512),
            "avx2" => Ok(Self::Avx2),
            "scalar" => Ok(Self::Scalar),
            other => Err(format!(
                "invalid --simd value '{other}' (expected auto|avx512|avx2|scalar)"
            )),
        }
    }

    pub fn resolve(self) -> (i32, &'static str, bool) {
        unsafe {
            let detected = gatk_phmm_detect_simd();
            match self {
                Self::Auto => (detected, mode_name(detected), false),
                Self::Avx512 => {
                    if gatk_phmm_has_avx512() != 0 {
                        (SIMD_AVX512, "avx512", false)
                    } else {
                        (detected, mode_name(detected), true)
                    }
                }
                Self::Avx2 => {
                    if gatk_phmm_has_avx2() != 0 {
                        (SIMD_AVX2, "avx2", false)
                    } else {
                        (SIMD_SCALAR, "scalar", true)
                    }
                }
                Self::Scalar => (SIMD_SCALAR, "scalar", false),
            }
        }
    }
}

pub fn mode_name(mode: i32) -> &'static str {
    match mode {
        SIMD_AVX512 => "avx512",
        SIMD_AVX2 => "avx2",
        _ => "scalar",
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrecisionMode {
    Auto,
    F32,
    F64,
}

impl PrecisionMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" | "f32" => {
                if s.eq_ignore_ascii_case("f32") {
                    Ok(Self::F32)
                } else {
                    Ok(Self::Auto)
                }
            }
            "f64" => Ok(Self::F64),
            other => Err(format!(
                "invalid --precision value '{other}' (expected auto|f32|f64)"
            )),
        }
    }
}

#[inline]
pub fn phred_to_prob_f64(q: u8) -> f64 {
    let clamped = q.min(93) as f64;
    10.0_f64.powf(-clamped / 10.0)
}

#[derive(Clone, Debug)]
pub struct ReadData {
    pub name: String,
    pub bases: Vec<u8>,
    pub qual: Vec<u8>,
    pub ins_gop: Vec<u8>,
    pub del_gop: Vec<u8>,
    pub gcp: Vec<u8>,
    match_emit_f32: Vec<f32>,
    mismatch_emit_f32: Vec<f32>,
    m2m_f32: Vec<f32>,
    m2i_f32: Vec<f32>,
    m2d_f32: Vec<f32>,
    i2m_f32: Vec<f32>,
    i2i_f32: Vec<f32>,
    d2m_f32: Vec<f32>,
    d2d_f32: Vec<f32>,
}

impl ReadData {
    pub fn new(
        name: String,
        mut bases: Vec<u8>,
        qual: Vec<u8>,
        ins_gop: Vec<u8>,
        del_gop: Vec<u8>,
        gcp: Vec<u8>,
    ) -> Self {
        for b in &mut bases {
            *b = normalize_base(*b);
        }
        let n = bases.len();
        debug_assert_eq!(qual.len(), n);
        debug_assert_eq!(ins_gop.len(), n);
        debug_assert_eq!(del_gop.len(), n);
        debug_assert_eq!(gcp.len(), n);

        let mut match_emit_f32 = Vec::with_capacity(n);
        let mut mismatch_emit_f32 = Vec::with_capacity(n);
        let mut m2m_f32 = Vec::with_capacity(n);
        let mut m2i_f32 = Vec::with_capacity(n);
        let mut m2d_f32 = Vec::with_capacity(n);
        let mut i2m_f32 = Vec::with_capacity(n);
        let mut i2i_f32 = Vec::with_capacity(n);
        let mut d2m_f32 = Vec::with_capacity(n);
        let mut d2d_f32 = Vec::with_capacity(n);

        for r in 0..n {
            let e = phred_to_prob_f64(qual[r]);
            let alpha = phred_to_prob_f64(ins_gop[r]);
            let beta = phred_to_prob_f64(del_gop[r]);
            let gamma = phred_to_prob_f64(gcp[r]);
            let m2m = (1.0 - (alpha + beta)).max(1e-12);
            let cont = (1.0 - gamma).max(1e-12);

            match_emit_f32.push((1.0 - e) as f32);
            mismatch_emit_f32.push((e / 3.0) as f32);
            m2m_f32.push(m2m as f32);
            m2i_f32.push(alpha as f32);
            m2d_f32.push(beta as f32);
            i2m_f32.push(cont as f32);
            i2i_f32.push(gamma as f32);
            d2m_f32.push(cont as f32);
            d2d_f32.push(gamma as f32);
        }

        Self {
            name,
            bases,
            qual,
            ins_gop,
            del_gop,
            gcp,
            match_emit_f32,
            mismatch_emit_f32,
            m2m_f32,
            m2i_f32,
            m2d_f32,
            i2m_f32,
            i2i_f32,
            d2m_f32,
            d2d_f32,
        }
    }

    pub fn from_seq_qual(name: String, bases: Vec<u8>, qual: Vec<u8>) -> Self {
        let n = bases.len();
        Self::new(
            name,
            bases,
            qual,
            vec![45; n],
            vec![45; n],
            vec![10; n],
        )
    }

    fn as_c(&self) -> GatkPhmmReadC {
        GatkPhmmReadC {
            bases: self.bases.as_ptr(),
            match_emit: self.match_emit_f32.as_ptr(),
            mismatch_emit: self.mismatch_emit_f32.as_ptr(),
            m2m: self.m2m_f32.as_ptr(),
            m2i: self.m2i_f32.as_ptr(),
            m2d: self.m2d_f32.as_ptr(),
            i2m: self.i2m_f32.as_ptr(),
            i2i: self.i2i_f32.as_ptr(),
            d2m: self.d2m_f32.as_ptr(),
            d2d: self.d2d_f32.as_ptr(),
            len: self.bases.len(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct HaplotypeData {
    pub name: String,
    pub bases: Vec<u8>,
}

impl HaplotypeData {
    pub fn new(name: String, mut bases: Vec<u8>) -> Self {
        for b in &mut bases {
            *b = normalize_base(*b);
        }
        Self { name, bases }
    }
}

#[inline]
pub fn normalize_base(b: u8) -> u8 {
    match b.to_ascii_uppercase() {
        b'A' => b'A',
        b'C' => b'C',
        b'G' => b'G',
        b'T' | b'U' => b'T',
        _ => b'N',
    }
}

/// Exact f64 Forward PairHMM with dynamic per-row rescaling to prevent overflow/underflow
/// at any read/haplotype length. Returns log10 likelihood.
pub fn pairhmm_log10_f64_ref(read: &ReadData, hap: &[u8]) -> f64 {
    let rlen = read.bases.len();
    let hlen = hap.len();
    if rlen == 0 || hlen == 0 {
        return f64::NEG_INFINITY;
    }

    let cols = hlen + 1;
    let mut pm = vec![0.0_f64; cols];
    let mut pi = vec![0.0_f64; cols];
    let mut pd = vec![1.0_f64 / (hlen as f64); cols];

    let mut log10_scale = 0.0_f64;

    for r in 0..rlen {
        let rb = read.bases[r];
        let r_is_n = rb == b'N';
        let e = phred_to_prob_f64(read.qual[r]);
        let me = 1.0 - e;
        let mm = e / 3.0;

        let alpha = phred_to_prob_f64(read.ins_gop[r]);
        let beta = phred_to_prob_f64(read.del_gop[r]);
        let gamma = phred_to_prob_f64(read.gcp[r]);
        let m2m = (1.0 - (alpha + beta)).max(1e-12);
        let cont = (1.0 - gamma).max(1e-12);

        let mut diag_m = pm[0];
        let mut diag_i = pi[0];
        let mut diag_d = pd[0];
        pm[0] = 0.0;
        pi[0] = 0.0;
        pd[0] = 0.0;

        let mut left_m = 0.0_f64;
        let mut left_d = 0.0_f64;
        let mut row_max = 0.0_f64;

        for j in 1..=hlen {
            let hb = hap[j - 1];
            let prior = if r_is_n || hb == b'N' {
                1.0
            } else if rb == hb {
                me
            } else {
                mm
            };

            let up_m = pm[j];
            let up_i = pi[j];
            let up_d = pd[j];

            let cm = prior * (diag_m * m2m + diag_i * cont + diag_d * cont);
            let ci = up_m * alpha + up_i * gamma;
            let cd = left_m * beta + left_d * gamma;

            diag_m = up_m;
            diag_i = up_i;
            diag_d = up_d;

            pm[j] = cm;
            pi[j] = ci;
            pd[j] = cd;

            left_m = cm;
            left_d = cd;

            let m = cm.max(ci).max(cd);
            if m > row_max {
                row_max = m;
            }
        }

        if row_max > 0.0 && !(1.0e-150..=1.0e150).contains(&row_max) {
            let factor = 1.0 / row_max;
            for j in 1..=hlen {
                pm[j] *= factor;
                pi[j] *= factor;
                pd[j] *= factor;
            }
            log10_scale += factor.log10();
        }
    }

    let mut acc = 0.0_f64;
    for j in 1..=hlen {
        acc += pm[j] + pi[j];
    }
    if acc <= 0.0 || !acc.is_finite() {
        return f64::NEG_INFINITY;
    }
    acc.log10() - log10_scale
}

pub struct MatrixResult {
    pub scores: Vec<f64>,
    pub fallback_count: usize,
    pub total_cells: u64,
    pub resolved_simd: &'static str,
    pub simd_downgraded: bool,
}

pub fn score_matrix(
    reads: &[ReadData],
    haps: &[HaplotypeData],
    threads: usize,
    simd_mode: SimdMode,
    precision: PrecisionMode,
) -> MatrixResult {
    let n_reads = reads.len();
    let n_haps = haps.len();
    let (mode_id, resolved_simd, simd_downgraded) = if precision == PrecisionMode::F64 {
        (SIMD_SCALAR, "scalar-f64", false)
    } else {
        simd_mode.resolve()
    };

    let mut total_hap_len = 0_u64;
    let mut max_hap_len = 0_usize;
    let hap_ptrs: Vec<*const u8> = haps.iter().map(|h| h.bases.as_ptr()).collect();
    let hap_lens: Vec<usize> = haps
        .iter()
        .map(|h| {
            let l = h.bases.len();
            total_hap_len += l as u64;
            if l > max_hap_len {
                max_hap_len = l;
            }
            l
        })
        .collect();

    let total_read_len: u64 = reads.iter().map(|r| r.bases.len() as u64).sum();
    let total_cells = total_read_len * total_hap_len;

    if n_reads == 0 || n_haps == 0 {
        return MatrixResult {
            scores: vec![],
            fallback_count: 0,
            total_cells,
            resolved_simd,
            simd_downgraded,
        };
    }

    // Wrap raw pointers in a Send+Sync carrier for read-only sharing across scoped threads.
    struct SharedHaps {
        ptrs: Vec<*const u8>,
        lens: Vec<usize>,
    }
    unsafe impl Send for SharedHaps {}
    unsafe impl Sync for SharedHaps {}

    let shared_haps = SharedHaps {
        ptrs: hap_ptrs,
        lens: hap_lens,
    };

    let log10_init = INITIAL_CONSTANT_F32.log10();
    let eff_threads = threads.max(1).min(n_reads);
    let chunk_reads = n_reads.div_ceil(eff_threads);
    let mut scores = vec![0.0_f64; n_reads * n_haps];
    let mut fallback_counts = vec![0_usize; eff_threads];

    std::thread::scope(|s| {
        let mut rem_scores = scores.as_mut_slice();
        for (tid, fb_slot) in fallback_counts.iter_mut().enumerate() {
            let start = tid * chunk_reads;
            if start >= n_reads {
                break;
            }
            let end = (start + chunk_reads).min(n_reads);
            let count = end - start;
            let (out_slice, rest) = rem_scores.split_at_mut(count * n_haps);
            rem_scores = rest;

            let reads_chunk = &reads[start..end];
            let sh = &shared_haps;

            s.spawn(move || {
                let mut local_fb = 0_usize;
                if precision == PrecisionMode::F64 {
                    for (ri, r) in reads_chunk.iter().enumerate() {
                        let row = &mut out_slice[ri * n_haps..(ri + 1) * n_haps];
                        for (hi, h) in haps.iter().enumerate() {
                            row[hi] = pairhmm_log10_f64_ref(r, &h.bases);
                        }
                    }
                    *fb_slot = 0;
                    return;
                }

                let lane_w = match mode_id {
                    SIMD_AVX512 => 16_usize,
                    SIMD_AVX2 => 8_usize,
                    _ => 1_usize,
                };
                let mut scratch_f32 = if lane_w > 1 {
                    vec![0.0_f32; 3 * (max_hap_len + 1) * lane_w]
                } else {
                    Vec::new()
                };
                let mut scratch_hap = if lane_w > 1 {
                    vec![0_u8; max_hap_len * lane_w]
                } else {
                    Vec::new()
                };
                let mut raw = vec![0.0_f32; n_haps];
                let mut fb = vec![0_u8; n_haps];

                for (ri, r) in reads_chunk.iter().enumerate() {
                    let rc = r.as_c();
                    unsafe {
                        gatk_phmm_dispatch_batch(
                            mode_id,
                            &rc,
                            sh.ptrs.as_ptr(),
                            sh.lens.as_ptr(),
                            n_haps,
                            raw.as_mut_ptr(),
                            fb.as_mut_ptr(),
                            scratch_f32.as_mut_ptr(),
                            scratch_hap.as_mut_ptr(),
                        );
                    }
                    let row = &mut out_slice[ri * n_haps..(ri + 1) * n_haps];
                    for hi in 0..n_haps {
                        if fb[hi] != 0 {
                            local_fb += 1;
                            row[hi] = pairhmm_log10_f64_ref(r, &haps[hi].bases);
                        } else {
                            row[hi] = (raw[hi] as f64).log10() - log10_init;
                        }
                    }
                }
                *fb_slot = local_fb;
            });
        }
    });

    MatrixResult {
        scores,
        fallback_count: fallback_counts.into_iter().sum(),
        total_cells,
        resolved_simd,
        simd_downgraded,
    }
}

pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn next_base(&mut self) -> u8 {
        const BASES: [u8; 4] = [b'A', b'C', b'G', b'T'];
        BASES[(self.next_u64() & 3) as usize]
    }
}

pub fn generate_synthetic_matrix(
    n_reads: usize,
    n_haps: usize,
    read_len: usize,
    hap_len: usize,
    seed: u64,
) -> (Vec<ReadData>, Vec<HaplotypeData>) {
    let mut rng = SplitMix64::new(seed);
    let mut ref_hap = Vec::with_capacity(hap_len);
    for _ in 0..hap_len {
        ref_hap.push(rng.next_base());
    }

    let mut haps = Vec::with_capacity(n_haps);
    for hi in 0..n_haps {
        let mut seq = ref_hap.clone();
        if hi > 0 {
            let n_mut = 1 + ((rng.next_u64() as usize) % 4);
            for _ in 0..n_mut {
                let pos = (rng.next_u64() as usize) % hap_len;
                let mut alt = rng.next_base();
                if alt == seq[pos] {
                    alt = match alt {
                        b'A' => b'C',
                        b'C' => b'G',
                        b'G' => b'T',
                        _ => b'A',
                    };
                }
                seq[pos] = alt;
            }
        }
        haps.push(HaplotypeData::new(format!("hap_{hi}"), seq));
    }

    let mut reads = Vec::with_capacity(n_reads);
    for ri in 0..n_reads {
        let src_hap = (rng.next_u64() as usize) % n_haps;
        let hseq = &haps[src_hap].bases;
        let max_start = hap_len.saturating_sub(read_len);
        let start = if max_start == 0 {
            0
        } else {
            (rng.next_u64() as usize) % (max_start + 1)
        };
        let mut seq = Vec::with_capacity(read_len);
        let mut qual = Vec::with_capacity(read_len);
        for i in 0..read_len {
            let mut b = hseq[(start + i) % hap_len];
            let r = rng.next_u64() % 100;
            let q = 22 + ((rng.next_u64() % 16) as u8);
            if r < 2 {
                b = rng.next_base();
            }
            seq.push(b);
            qual.push(q);
        }
        reads.push(ReadData::from_seq_qual(format!("read_{ri}"), seq, qual));
    }

    (reads, haps)
}

pub type SeqRecord = (String, Vec<u8>, Vec<u8>);

/// Read sequences from FASTA or FASTQ file. FASTA entries receive uniform default Q30.
pub fn load_fasta_or_fastq(path: &Path, default_qual: u8) -> Result<Vec<SeqRecord>, String> {
    let file = File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut records = Vec::new();
    let mut line = String::new();

    let mut first = String::new();
    while first.trim().is_empty() {
        let n = reader
            .read_line(&mut first)
            .map_err(|e| format!("read error in '{}': {e}", path.display()))?;
        if n == 0 {
            return Ok(records);
        }
    }

    if let Some(rest) = first.strip_prefix('>') {
        let mut cur_name = rest.trim().to_string();
        let mut cur_seq = Vec::new();
        loop {
            line.clear();
            let n = reader
                .read_line(&mut line)
                .map_err(|e| format!("read error in '{}': {e}", path.display()))?;
            if n == 0 {
                if !cur_seq.is_empty() {
                    let q = vec![default_qual; cur_seq.len()];
                    records.push((cur_name, cur_seq, q));
                }
                break;
            }
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            if let Some(rest) = t.strip_prefix('>') {
                if !cur_seq.is_empty() {
                    let q = vec![default_qual; cur_seq.len()];
                    records.push((cur_name, cur_seq, q));
                    cur_seq = Vec::new();
                }
                cur_name = rest.trim().to_string();
            } else {
                cur_seq.extend_from_slice(t.as_bytes());
            }
        }
    } else if first.starts_with('@') {
        let mut header = first;
        loop {
            let name = header[1..].trim().to_string();
            let mut seq_s = String::new();
            let mut plus_s = String::new();
            let mut qual_s = String::new();
            if reader.read_line(&mut seq_s).map_err(|e| e.to_string())? == 0
                || reader.read_line(&mut plus_s).map_err(|e| e.to_string())? == 0
                || reader.read_line(&mut qual_s).map_err(|e| e.to_string())? == 0
            {
                return Err(format!("truncated FASTQ record for '{name}'"));
            }
            let seq = seq_s.trim().as_bytes().to_vec();
            let q: Vec<u8> = qual_s
                .trim()
                .bytes()
                .map(|c| c.saturating_sub(33).min(93))
                .collect();
            if q.len() != seq.len() {
                return Err(format!(
                    "FASTQ sequence/quality length mismatch for '{name}' ({} vs {})",
                    seq.len(),
                    q.len()
                ));
            }
            records.push((name, seq, q));

            header.clear();
            let mut eof = false;
            while header.trim().is_empty() {
                if reader.read_line(&mut header).map_err(|e| e.to_string())? == 0 {
                    eof = true;
                    break;
                }
            }
            if eof {
                break;
            }
            if !header.starts_with('@') {
                return Err(format!("invalid FASTQ header: {}", header.trim()));
            }
        }
    } else {
        return Err(format!(
            "unrecognized sequence format in '{}' (expected '>' FASTA or '@' FASTQ)",
            path.display()
        ));
    }

    Ok(records)
}
