/// Fast Plan 7 Viterbi alignment of query sequences against an HMMER3/f profile.
/// Uses C11 runtime-dispatched AVX-512/AVX2/scalar row kernels on CPU, and
/// optional batched CUDA scoring on GPU.
use crate::alphabet::Alphabet;
use crate::fasta::SeqRecord;
use crate::ffi::{self, Device};
use crate::hmm::{HmmProfile, T_DD, T_DM, T_II, T_IM, T_MD, T_MI, T_MM};
use crate::pool;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutFormat {
    Stockholm,
    Pfam,
    Afa,
    A2m,
}

impl OutFormat {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "stockholm" | "sto" => Ok(OutFormat::Stockholm),
            "pfam" => Ok(OutFormat::Pfam),
            "afa" | "fasta" => Ok(OutFormat::Afa),
            "a2m" => Ok(OutFormat::A2m),
            other => Err(format!(
                "unsupported --outformat '{other}' (expected stockholm|pfam|afa|a2m)"
            )),
        }
    }
}

#[derive(Clone, Debug)]
pub struct AlignOpts {
    pub trim: bool,
    pub outformat: OutFormat,
    pub alphabet: Option<Alphabet>,
    pub cpu: usize,
    pub simd: i32,
    pub device: Device,
}

impl Default for AlignOpts {
    fn default() -> Self {
        Self {
            trim: false,
            outformat: OutFormat::Stockholm,
            alphabet: None,
            cpu: 2,
            simd: ffi::SIMD_AUTO,
            device: Device::Cpu,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct AlignedSeq {
    pub name: String,
    /// Per-node match char (or `-` if deleted) for nodes `1..=M`.
    pub match_ch: Vec<u8>,
    /// Flat insert residue bytes referenced by `ins_runs`.
    pub ins_data: Vec<u8>,
    /// Sorted `(slot, start, len)` runs where slot `0` = N-tail, `1..M` = after node `k`, `M` = C-tail.
    pub ins_runs: Vec<(u32, u32, u32)>,
    pub score: f32,
}

struct AlignScratch {
    encoded: Vec<u8>,
    dp_buf: Vec<f32>,
    tb: Vec<u8>,
}

impl AlignScratch {
    fn new(m_len: usize) -> Self {
        Self {
            encoded: Vec::with_capacity(512),
            dp_buf: vec![0.0f32; 6 * (m_len + 1)],
            tb: Vec::with_capacity(512 * (m_len + 1)),
        }
    }

    #[inline]
    fn ensure_tb(&mut self, needed: usize) {
        if self.tb.len() < needed {
            self.tb.resize(needed, 0u8);
        }
    }
}

struct ModelTables {
    m_len: usize,
    k_alpha: usize,
    t_mm: Vec<f32>,
    t_im: Vec<f32>,
    t_dm: Vec<f32>,
    t_mi: Vec<f32>,
    t_ii: Vec<f32>,
    t_md: Vec<f32>,
    t_dd: Vec<f32>,
    /// Match log-odds scores stored by symbol `a * (m_len + 1) + k` for SIMD contiguous loads.
    emit_m: Vec<f32>,
    /// Insert log-odds scores stored by symbol `a * (m_len + 1) + k` (zero for neutral).
    emit_i: Vec<f32>,
    /// Node-major match log-odds `[k][a]` with stride `em_stride = k_alpha + 1` for batch8 L1 hits.
    emit_m_ka: Vec<f32>,
    /// Node-major insert log-odds `[k][a]` with stride `em_stride = k_alpha + 1`.
    emit_i_ka: Vec<f32>,
    em_stride: usize,
    entry_bias: f32,
}

impl ModelTables {
    fn from_hmm(hmm: &HmmProfile) -> Self {
        let m = hmm.length;
        let k_alpha = hmm.alphabet.k();
        let bg = hmm.alphabet.bg();
        let neg_inf = -1.0e20f32;

        let mut t_mm = vec![neg_inf; m + 1];
        let mut t_im = vec![neg_inf; m + 1];
        let mut t_dm = vec![neg_inf; m + 1];
        let mut t_mi = vec![neg_inf; m + 1];
        let mut t_ii = vec![neg_inf; m + 1];
        let mut t_md = vec![neg_inf; m + 1];
        let mut t_dd = vec![neg_inf; m + 1];

        let to_score = |nlp: f64| -> f32 {
            if nlp.is_finite() {
                (-nlp) as f32
            } else {
                neg_inf
            }
        };

        for k in 0..=m {
            t_mm[k] = to_score(hmm.tr_nlp(k, T_MM));
            t_im[k] = to_score(hmm.tr_nlp(k, T_IM));
            t_dm[k] = to_score(hmm.tr_nlp(k, T_DM));
            t_mi[k] = to_score(hmm.tr_nlp(k, T_MI));
            t_ii[k] = to_score(hmm.tr_nlp(k, T_II));
            t_md[k] = to_score(hmm.tr_nlp(k, T_MD));
            t_dd[k] = to_score(hmm.tr_nlp(k, T_DD));
        }

        // Transpose emit_m and emit_i to [a][k] layout so row updates are contiguous in k!
        // Include extra row `k_alpha` (ambiguous/unknown) with 0.0 log-odds.
        let mut emit_m = vec![0.0f32; (k_alpha + 1) * (m + 1)];
        let mut emit_i = vec![0.0f32; (k_alpha + 1) * (m + 1)];
        for a in 0..k_alpha {
            let log_bg = bg[a].ln();
            let row_m = &mut emit_m[a * (m + 1)..(a + 1) * (m + 1)];
            let row_i = &mut emit_i[a * (m + 1)..(a + 1) * (m + 1)];
            for k in 1..=m {
                let mn = hmm.mat_nlp(k, a);
                row_m[k] = if mn.is_finite() {
                    (-mn - log_bg) as f32
                } else {
                    -10.0
                };
                let inlp = hmm.ins_nlp(k, a);
                row_i[k] = if inlp.is_finite() {
                    (-inlp - log_bg) as f32
                } else {
                    0.0
                };
            }
        }

        let em_stride = k_alpha + 1;
        let mut emit_m_ka = vec![0.0f32; (m + 1) * em_stride];
        let mut emit_i_ka = vec![0.0f32; (m + 1) * em_stride];
        for a in 0..k_alpha {
            let row_m = &emit_m[a * (m + 1)..(a + 1) * (m + 1)];
            let row_i = &emit_i[a * (m + 1)..(a + 1) * (m + 1)];
            for k in 1..=m {
                emit_m_ka[k * em_stride + a] = row_m[k];
                emit_i_ka[k * em_stride + a] = row_i[k];
            }
        }

        // Local entry penalty (~ ln(2 / (M*(M+1))))
        let entry_bias = -(2.0 / ((m * (m + 1)).max(2) as f64)).ln().abs() as f32;

        Self {
            m_len: m,
            k_alpha,
            t_mm,
            t_im,
            t_dm,
            t_mi,
            t_ii,
            t_md,
            t_dd,
            emit_m,
            emit_i,
            emit_m_ka,
            emit_i_ka,
            em_stride,
            entry_bias,
        }
    }
}

struct BatchScratch {
    enc: Vec<u8>,
    dp_buf: Vec<f32>,
    tb: Vec<u8>,
    single: AlignScratch,
}

impl BatchScratch {
    fn new(m_len: usize) -> Self {
        Self {
            enc: Vec::with_capacity(512 * 8),
            dp_buf: vec![0.0f32; 6 * (m_len + 1) * 8],
            tb: Vec::with_capacity(512 * (m_len + 1) * 8),
            single: AlignScratch::new(m_len),
        }
    }

    #[inline]
    fn ensure_tb(&mut self, needed: usize) {
        if self.tb.len() < needed {
            self.tb.resize(needed, 0u8);
        }
    }
}

#[inline]
fn traceback_from_tb(
    rec: &SeqRecord,
    m: usize,
    tb: &[u8],
    tb_step: usize,
    tb_lane: usize,
    best_score: f32,
    best_i: usize,
    best_k: usize,
    trim: bool,
) -> AlignedSeq {
    let l = rec.seq.len();
    let stride = m + 1;
    let neg_inf = -1.0e20f32;

    let mut match_ch = vec![b'-'; m];
    let mut ins_data = Vec::new();
    let mut ins_runs: Vec<(u32, u32, u32)> = Vec::new();

    if best_score <= neg_inf * 0.5 || best_i == 0 {
        if !trim && l > 0 {
            ins_data.reserve(l);
            for &b in &rec.seq {
                ins_data.push(b.to_ascii_lowercase());
            }
            ins_runs.push((0, 0, l as u32));
        }
        return AlignedSeq {
            name: rec.name.clone(),
            match_ch,
            ins_data,
            ins_runs,
            score: 0.0,
        };
    }

    // C-terminal unaligned tail (slot m)
    if !trim && best_i < l {
        let start = ins_data.len() as u32;
        for j in best_i..l {
            ins_data.push(rec.seq[j].to_ascii_lowercase());
        }
        let len = (ins_data.len() as u32) - start;
        if len > 0 {
            ins_runs.push((m as u32, start, len));
        }
    }

    let mut i = best_i;
    let mut k = best_k;
    // state: 0=M, 1=I, 2=D
    let mut state = 0u8;

    while i > 0 && k >= 1 {
        let code = tb[(i * stride + k) * tb_step + tb_lane];
        match state {
            0 => {
                match_ch[k - 1] = rec.seq[i - 1].to_ascii_uppercase();
                let src = code & 3;
                i -= 1;
                k -= 1;
                if src == 3 {
                    break;
                }
                state = src;
            }
            1 => {
                let slot = k as u32;
                let ch = rec.seq[i - 1].to_ascii_lowercase();
                if let Some(last) = ins_runs.last_mut() {
                    if last.0 == slot {
                        ins_data.push(ch);
                        last.2 += 1;
                    } else {
                        let start = ins_data.len() as u32;
                        ins_data.push(ch);
                        ins_runs.push((slot, start, 1));
                    }
                } else {
                    let start = ins_data.len() as u32;
                    ins_data.push(ch);
                    ins_runs.push((slot, start, 1));
                }
                let src = (code >> 2) & 1;
                i -= 1;
                state = src;
            }
            _ => {
                match_ch[k - 1] = b'-';
                let src = (code >> 3) & 1;
                k -= 1;
                state = if src == 1 { 2 } else { 0 };
            }
        }
    }

    // Reverse internal inserts (slots 1..m) pushed backwards during traceback
    let m_u32 = m as u32;
    for &(slot, start, len) in &ins_runs {
        if slot >= 1 && slot < m_u32 && len > 1 {
            let s = start as usize;
            ins_data[s..s + len as usize].reverse();
        }
    }

    // N-terminal unaligned tail (slot 0)
    if !trim && i > 0 {
        let start = ins_data.len() as u32;
        for j in 0..i {
            ins_data.push(rec.seq[j].to_ascii_lowercase());
        }
        ins_runs.push((0, start, i as u32));
    }

    if ins_runs.len() > 1 {
        ins_runs.sort_unstable_by_key(|r| r.0);
    }

    AlignedSeq {
        name: rec.name.clone(),
        match_ch,
        ins_data,
        ins_runs,
        score: best_score,
    }
}

fn align_one_cpu(
    scratch: &mut AlignScratch,
    rec: &SeqRecord,
    alph: Alphabet,
    tbl: &ModelTables,
    trim: bool,
    simd: i32,
) -> AlignedSeq {
    let m = tbl.m_len;
    let l = rec.seq.len();

    if l == 0 || m == 0 {
        return AlignedSeq {
            name: rec.name.clone(),
            match_ch: vec![b'-'; m],
            ins_data: Vec::new(),
            ins_runs: Vec::new(),
            score: 0.0,
        };
    }

    scratch.encoded.clear();
    scratch.encoded.reserve(l);
    for &b in &rec.seq {
        scratch.encoded.push(alph.encode(b));
    }

    let stride = m + 1;
    let tb_needed = (l + 1) * stride;
    scratch.ensure_tb(tb_needed);

    let res = ffi::viterbi_dp(
        m,
        &scratch.encoded,
        tbl.k_alpha,
        &tbl.t_mm,
        &tbl.t_im,
        &tbl.t_dm,
        &tbl.t_mi,
        &tbl.t_ii,
        &tbl.t_md,
        &tbl.t_dd,
        &tbl.emit_m,
        &tbl.emit_i,
        tbl.entry_bias,
        &mut scratch.dp_buf,
        &mut scratch.tb[..tb_needed],
        simd,
    );

    traceback_from_tb(
        rec,
        m,
        &scratch.tb[..tb_needed],
        1,
        0,
        res.score,
        res.best_i as usize,
        res.best_k as usize,
        trim,
    )
}

fn align_batch8_indexed(
    scratch: &mut BatchScratch,
    seqs: &[SeqRecord],
    idxs: &[usize],
    alph: Alphabet,
    tbl: &ModelTables,
    trim: bool,
    simd: i32,
) -> Vec<AlignedSeq> {
    let m = tbl.m_len;
    if idxs.len() < 8 || m == 0 {
        return idxs
            .iter()
            .map(|&idx| align_one_cpu(&mut scratch.single, &seqs[idx], alph, tbl, trim, simd))
            .collect();
    }

    let mut seq_lens = [0i32; 8];
    let mut max_len = 0usize;
    for (s, &idx) in idxs.iter().enumerate() {
        let len = seqs[idx].seq.len();
        seq_lens[s] = len as i32;
        if len > max_len {
            max_len = len;
        }
    }
    if max_len == 0 {
        return idxs
            .iter()
            .map(|&idx| AlignedSeq {
                name: seqs[idx].name.clone(),
                match_ch: vec![b'-'; m],
                ins_data: Vec::new(),
                ins_runs: Vec::new(),
                score: 0.0,
            })
            .collect();
    }

    let enc_needed = max_len * 8;
    scratch.enc.clear();
    scratch.enc.resize(enc_needed, tbl.k_alpha as u8);
    let enc_lut = alph.encode_lut();
    let k_max = tbl.k_alpha as u8;
    for (s, &idx) in idxs.iter().enumerate() {
        for (i, &b) in seqs[idx].seq.iter().enumerate() {
            scratch.enc[i * 8 + s] = enc_lut[b as usize].min(k_max);
        }
    }

    let tb_needed = (max_len + 1) * (m + 1) * 8;
    scratch.ensure_tb(tb_needed);

    let mut out_scores = [0.0f32; 8];
    let mut out_best_i = [0i32; 8];
    let mut out_best_k = [1i32; 8];

    ffi::viterbi_dp_batch8(
        m,
        max_len,
        &seq_lens,
        &scratch.enc[..enc_needed],
        tbl.em_stride,
        &tbl.t_mm,
        &tbl.t_im,
        &tbl.t_dm,
        &tbl.t_mi,
        &tbl.t_ii,
        &tbl.t_md,
        &tbl.t_dd,
        &tbl.emit_m_ka,
        &tbl.emit_i_ka,
        tbl.entry_bias,
        &mut scratch.dp_buf,
        &mut scratch.tb[..tb_needed],
        &mut out_scores,
        &mut out_best_i,
        &mut out_best_k,
        simd,
    );

    let tb = &scratch.tb[..tb_needed];
    let mut out = Vec::with_capacity(8);
    for (s, &idx) in idxs.iter().enumerate() {
        out.push(traceback_from_tb(
            &seqs[idx],
            m,
            tb,
            8,
            s,
            out_scores[s],
            out_best_i[s] as usize,
            out_best_k[s] as usize,
            trim,
        ));
    }
    out
}

pub fn align_sequences(
    hmm: &HmmProfile,
    seqs: &[SeqRecord],
    opts: &AlignOpts,
) -> Result<Vec<AlignedSeq>, String> {
    let alph = opts.alphabet.unwrap_or(hmm.alphabet);
    let tbl = ModelTables::from_hmm(hmm);

    if opts.device == Device::Gpu {
        // Compute exact DP scores/endpoints on GPU (batched across all SMs), then
        // trace back only the alignment paths using the exact same deterministic model.
        let cuda = ffi::load_cuda()?;
        let n = seqs.len();
        let mut seq_data = Vec::new();
        let mut seq_offsets = Vec::with_capacity(n);
        let mut seq_lengths = Vec::with_capacity(n);
        for rec in seqs {
            seq_offsets.push(seq_data.len() as i32);
            seq_lengths.push(rec.seq.len() as i32);
            for &b in &rec.seq {
                seq_data.push(alph.encode(b));
            }
        }
        let mut scores = vec![0.0f32; n];
        let mut end_i = vec![0i32; n];
        let mut end_k = vec![0i32; n];
        cuda.viterbi_batch(
            tbl.m_len,
            tbl.k_alpha,
            &seq_data,
            &seq_offsets,
            &seq_lengths,
            &tbl.t_mm,
            &tbl.t_im,
            &tbl.t_dm,
            &tbl.t_mi,
            &tbl.t_ii,
            &tbl.t_md,
            &tbl.t_dd,
            &tbl.emit_m,
            &tbl.emit_i,
            tbl.entry_bias,
            &mut scores,
            &mut end_i,
            &mut end_k,
        )?;
        let mut aligned = pool::parallel_map_with_state(
            seqs,
            opts.cpu,
            || AlignScratch::new(tbl.m_len),
            |scratch, rec| align_one_cpu(scratch, rec, alph, &tbl, opts.trim, opts.simd),
        );
        for (idx, al) in aligned.iter_mut().enumerate() {
            al.score = scores[idx];
        }
        return Ok(aligned);
    }

    if ffi::resolve_simd(opts.simd) >= ffi::SIMD_AVX2 && seqs.len() >= 8 {
        // Pair sequences of similar length into lockstep 8-wide AVX2 batches so short sequences
        // do not pay the full DP cost of much longer neighbors; scatter back to original order.
        let mut order: Vec<usize> = (0..seqs.len()).collect();
        if seqs.len() >= 16 {
            order.sort_by_key(|&idx| seqs[idx].seq.len());
        }
        let chunks: Vec<&[usize]> = order.chunks(8).collect();
        let nested = pool::parallel_map_with_state(
            &chunks,
            opts.cpu,
            || BatchScratch::new(tbl.m_len),
            |scratch, idxs| align_batch8_indexed(scratch, seqs, idxs, alph, &tbl, opts.trim, opts.simd),
        );
        let mut out: Vec<Option<AlignedSeq>> = (0..seqs.len()).map(|_| None).collect();
        for (idxs, group) in chunks.into_iter().zip(nested.into_iter()) {
            for (&orig_idx, aln) in idxs.iter().zip(group.into_iter()) {
                out[orig_idx] = Some(aln);
            }
        }
        return Ok(out.into_iter().map(|v| v.unwrap()).collect());
    }

    Ok(pool::parallel_map_with_state(
        seqs,
        opts.cpu,
        || AlignScratch::new(tbl.m_len),
        |scratch, rec| align_one_cpu(scratch, rec, alph, &tbl, opts.trim, opts.simd),
    ))
}

pub fn format_alignment(hmm: &HmmProfile, aligned: &[AlignedSeq], fmt: OutFormat) -> String {
    let m = hmm.length;
    // Compute max insert width at each slot 0..=M for column-aligned Stockholm/Pfam/AFA
    let mut max_ins = vec![0usize; m + 1];
    for a in aligned {
        for &(slot, _, len) in &a.ins_runs {
            let s = slot as usize;
            let l = len as usize;
            if s <= m && l > max_ins[s] {
                max_ins[s] = l;
            }
        }
    }

    let total_ins: usize = max_ins.iter().sum();
    let row_len = m + total_ins;
    let name_w = aligned.iter().map(|a| a.name.len()).max().unwrap_or(8).max(8);
    let est = aligned.len() * (row_len + name_w + 4) + row_len + 256;
    let mut out = Vec::with_capacity(est);

    match fmt {
        OutFormat::Stockholm | OutFormat::Pfam => {
            out.extend_from_slice(b"# STOCKHOLM 1.0\n#=GF ID ");
            out.extend_from_slice(hmm.name.as_bytes());
            out.push(b'\n');

            for a in aligned {
                out.extend_from_slice(a.name.as_bytes());
                push_repeat(&mut out, b' ', (name_w + 2).saturating_sub(a.name.len()));
                write_aligned_row(&mut out, a, m, &max_ins, b'.');
                out.push(b'\n');
            }

            let rf_label = b"#=GC RF";
            out.extend_from_slice(rf_label);
            push_repeat(&mut out, b' ', (name_w + 2).saturating_sub(rf_label.len()));
            push_repeat(&mut out, b'.', max_ins[0]);
            for k in 0..m {
                out.push(b'x');
                push_repeat(&mut out, b'.', max_ins[k + 1]);
            }
            out.push(b'\n');
            out.extend_from_slice(b"//\n");
        }
        OutFormat::Afa => {
            for a in aligned {
                out.push(b'>');
                out.extend_from_slice(a.name.as_bytes());
                out.push(b'\n');
                write_aligned_row(&mut out, a, m, &max_ins, b'-');
                out.push(b'\n');
            }
        }
        OutFormat::A2m => {
            for a in aligned {
                out.push(b'>');
                out.extend_from_slice(a.name.as_bytes());
                out.push(b'\n');
                let mut r_idx = 0usize;
                let runs = &a.ins_runs;
                if r_idx < runs.len() && runs[r_idx].0 == 0 {
                    let (_, start, len) = runs[r_idx];
                    out.extend_from_slice(&a.ins_data[start as usize..(start + len) as usize]);
                    r_idx += 1;
                }
                for k in 0..m {
                    out.push(a.match_ch[k]);
                    let slot = (k + 1) as u32;
                    if r_idx < runs.len() && runs[r_idx].0 == slot {
                        let (_, start, len) = runs[r_idx];
                        out.extend_from_slice(&a.ins_data[start as usize..(start + len) as usize]);
                        r_idx += 1;
                    }
                }
                out.push(b'\n');
            }
        }
    }
    String::from_utf8(out).unwrap_or_else(|e| String::from_utf8_lossy(&e.into_bytes()).into_owned())
}

#[inline]
fn push_repeat(out: &mut Vec<u8>, byte: u8, count: usize) {
    if count > 0 {
        out.resize(out.len() + count, byte);
    }
}

#[inline]
fn write_aligned_row(out: &mut Vec<u8>, a: &AlignedSeq, m: usize, max_ins: &[usize], ins_gap: u8) {
    let mut r_idx = 0usize;
    let runs = &a.ins_runs;

    let ins0_len = if r_idx < runs.len() && runs[r_idx].0 == 0 {
        let (_, start, len) = runs[r_idx];
        out.extend_from_slice(&a.ins_data[start as usize..(start + len) as usize]);
        r_idx += 1;
        len as usize
    } else {
        0
    };
    push_repeat(out, ins_gap, max_ins[0] - ins0_len);

    for k in 0..m {
        out.push(a.match_ch[k]);
        let slot = (k + 1) as u32;
        let ilen = if r_idx < runs.len() && runs[r_idx].0 == slot {
            let (_, start, len) = runs[r_idx];
            out.extend_from_slice(&a.ins_data[start as usize..(start + len) as usize]);
            r_idx += 1;
            len as usize
        } else {
            0
        };
        push_repeat(out, ins_gap, max_ins[k + 1] - ilen);
    }
}
