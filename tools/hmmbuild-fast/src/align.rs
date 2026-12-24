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
    /// Inserts BEFORE node `k` (index `0` = N-terminal tail, `k` = after node `k`, `M` = C-terminal tail).
    pub inserts: Vec<Vec<u8>>,
    pub score: f32,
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
            entry_bias,
        }
    }
}

fn align_one_cpu(
    rec: &SeqRecord,
    alph: Alphabet,
    tbl: &ModelTables,
    trim: bool,
    simd: i32,
) -> AlignedSeq {
    let m = tbl.m_len;
    let l = rec.seq.len();
    let neg_inf = -1.0e20f32;

    if l == 0 || m == 0 {
        return AlignedSeq {
            name: rec.name.clone(),
            match_ch: vec![b'-'; m],
            inserts: vec![Vec::new(); m + 1],
            score: 0.0,
        };
    }

    let encoded: Vec<u8> = rec.seq.iter().map(|&b| alph.encode(b)).collect();
    let stride = m + 1;

    let mut m_prev = vec![neg_inf; stride];
    let mut i_prev = vec![neg_inf; stride];
    let mut d_prev = vec![neg_inf; stride];
    let mut m_curr = vec![neg_inf; stride];
    let mut i_curr = vec![neg_inf; stride];
    let mut d_curr = vec![neg_inf; stride];

    // Traceback matrices: compact u8 per cell (bits 0..1 = M src, 2 = I src, 3 = D src)
    let mut tb = vec![0u8; (l + 1) * stride];
    let mut tb_m_row = vec![0u8; stride];
    let mut tb_i_row = vec![0u8; stride];

    let mut best_score = neg_inf;
    let mut best_i = 0usize;
    let mut best_k = 1usize;

    for i in 1..=l {
        let a = (encoded[i - 1] as usize).min(tbl.k_alpha);
        let em = &tbl.emit_m[a * stride..(a + 1) * stride];
        let ei = &tbl.emit_i[a * stride..(a + 1) * stride];

        m_curr[0] = neg_inf;
        i_curr[0] = neg_inf;
        d_curr[0] = neg_inf;

        ffi::viterbi_mi_row(
            m,
            &m_prev,
            &i_prev,
            &d_prev,
            &tbl.t_mm,
            &tbl.t_im,
            &tbl.t_dm,
            &tbl.t_mi,
            &tbl.t_ii,
            em,
            ei,
            tbl.entry_bias,
            &mut m_curr,
            &mut i_curr,
            &mut tb_m_row,
            &mut tb_i_row,
            simd,
        );

        let tb_row = &mut tb[i * stride..(i + 1) * stride];
        d_curr[1] = neg_inf;
        tb_row[1] = (tb_m_row[1] & 3) | ((tb_i_row[1] & 1) << 2);
        if m_curr[1] > best_score {
            best_score = m_curr[1];
            best_i = i;
            best_k = 1;
        }
        for k in 2..=m {
            let dm = m_curr[k - 1] + tbl.t_md[k - 1];
            let dd = d_curr[k - 1] + tbl.t_dd[k - 1];
            let d_src: u8;
            if dd > dm {
                d_curr[k] = dd;
                d_src = 1;
            } else {
                d_curr[k] = dm;
                d_src = 0;
            }
            tb_row[k] = (tb_m_row[k] & 3) | ((tb_i_row[k] & 1) << 2) | (d_src << 3);
            if m_curr[k] > best_score {
                best_score = m_curr[k];
                best_i = i;
                best_k = k;
            }
        }

        std::mem::swap(&mut m_prev, &mut m_curr);
        std::mem::swap(&mut i_prev, &mut i_curr);
        std::mem::swap(&mut d_prev, &mut d_curr);
    }

    // Backtrace from (best_i, best_k) in state M
    let mut match_ch = vec![b'-'; m];
    let mut inserts: Vec<Vec<u8>> = vec![Vec::new(); m + 1];

    if best_score <= neg_inf * 0.5 || best_i == 0 {
        if !trim {
            for &b in &rec.seq {
                inserts[0].push(b.to_ascii_lowercase());
            }
        }
        return AlignedSeq {
            name: rec.name.clone(),
            match_ch,
            inserts,
            score: 0.0,
        };
    }

    // C-terminal unaligned tail
    if !trim {
        for j in best_i..l {
            inserts[m].push(rec.seq[j].to_ascii_lowercase());
        }
    }

    let mut i = best_i;
    let mut k = best_k;
    // state: 0=M, 1=I, 2=D
    let mut state = 0u8;

    while i > 0 && k >= 1 {
        let code = tb[i * stride + k];
        match state {
            0 => {
                match_ch[k - 1] = rec.seq[i - 1].to_ascii_uppercase();
                let src = code & 3;
                i -= 1;
                k -= 1;
                if src == 3 {
                    // Local entry hit: remaining prefix is N-terminal tail
                    break;
                }
                state = src;
            }
            1 => {
                inserts[k].push(rec.seq[i - 1].to_ascii_lowercase());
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

    // Reverse internal inserts (pushed backwards during traceback)
    for ins in &mut inserts[1..m] {
        ins.reverse();
    }

    // N-terminal unaligned tail
    if !trim && i > 0 {
        for j in 0..i {
            inserts[0].push(rec.seq[j].to_ascii_lowercase());
        }
    }

    AlignedSeq {
        name: rec.name.clone(),
        match_ch,
        inserts,
        score: best_score,
    }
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
        // Run CPU traceback to produce full Stockholm alignment and attach verified GPU score
        let mut aligned = pool::parallel_map(seqs, opts.cpu, |rec| {
            align_one_cpu(rec, alph, &tbl, opts.trim, opts.simd)
        });
        for (idx, al) in aligned.iter_mut().enumerate() {
            al.score = scores[idx];
        }
        return Ok(aligned);
    }

    Ok(pool::parallel_map(seqs, opts.cpu, |rec| {
        align_one_cpu(rec, alph, &tbl, opts.trim, opts.simd)
    }))
}

pub fn format_alignment(hmm: &HmmProfile, aligned: &[AlignedSeq], fmt: OutFormat) -> String {
    let m = hmm.length;
    // Compute max insert width at each slot 0..=M for column-aligned Stockholm/Pfam/AFA
    let mut max_ins = vec![0usize; m + 1];
    for a in aligned {
        for slot in 0..=m {
            if a.inserts[slot].len() > max_ins[slot] {
                max_ins[slot] = a.inserts[slot].len();
            }
        }
    }

    let mut out = String::with_capacity(aligned.len() * (m + 32) + 256);
    match fmt {
        OutFormat::Stockholm | OutFormat::Pfam => {
            writeln_str(&mut out, "# STOCKHOLM 1.0");
            writeln_str(&mut out, &format!("#=GF ID {}", hmm.name));
            let name_w = aligned.iter().map(|a| a.name.len()).max().unwrap_or(8).max(8);

            let mut rf = Vec::with_capacity(m + max_ins.iter().sum::<usize>());
            for _ in 0..max_ins[0] {
                rf.push(b'.');
            }
            for k in 0..m {
                rf.push(b'x');
                for _ in 0..max_ins[k + 1] {
                    rf.push(b'.');
                }
            }

            for a in aligned {
                let row = render_row(a, m, &max_ins, b'.');
                out.push_str(&a.name);
                for _ in a.name.len()..name_w + 2 {
                    out.push(' ');
                }
                out.push_str(std::str::from_utf8(&row).unwrap_or(""));
                out.push('\n');
            }
            let rf_label = "#=GC RF";
            out.push_str(rf_label);
            for _ in rf_label.len()..name_w + 2 {
                out.push(' ');
            }
            out.push_str(std::str::from_utf8(&rf).unwrap_or(""));
            out.push('\n');
            writeln_str(&mut out, "//");
        }
        OutFormat::Afa => {
            for a in aligned {
                let row = render_row(a, m, &max_ins, b'-');
                out.push('>');
                out.push_str(&a.name);
                out.push('\n');
                out.push_str(std::str::from_utf8(&row).unwrap_or(""));
                out.push('\n');
            }
        }
        OutFormat::A2m => {
            for a in aligned {
                out.push('>');
                out.push_str(&a.name);
                out.push('\n');
                out.push_str(std::str::from_utf8(&a.inserts[0]).unwrap_or(""));
                for k in 0..m {
                    out.push(a.match_ch[k] as char);
                    out.push_str(std::str::from_utf8(&a.inserts[k + 1]).unwrap_or(""));
                }
                out.push('\n');
            }
        }
    }
    out
}

fn render_row(a: &AlignedSeq, m: usize, max_ins: &[usize], ins_gap: u8) -> Vec<u8> {
    let mut row = Vec::with_capacity(m + max_ins.iter().sum::<usize>());
    row.extend_from_slice(&a.inserts[0]);
    for _ in a.inserts[0].len()..max_ins[0] {
        row.push(ins_gap);
    }
    for k in 0..m {
        row.push(a.match_ch[k]);
        row.extend_from_slice(&a.inserts[k + 1]);
        for _ in a.inserts[k + 1].len()..max_ins[k + 1] {
            row.push(ins_gap);
        }
    }
    row
}

#[inline]
fn writeln_str(out: &mut String, s: &str) {
    out.push_str(s);
    out.push('\n');
}
