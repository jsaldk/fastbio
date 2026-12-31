/// `nhmmscan`: search DNA/RNA query sequence(s) against a DNA `.hmm` profile database
/// on both strands (`+` and `-`) with runtime-dispatched AVX-512/AVX2/scalar or CUDA kernels.
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::fasta::{append_revcomp_dna_encoded, read_fasta_compact_dna};
use crate::ffi::{load_cuda_plugin, resolve_simd, viterbi_i32, Device, StripedMsvProfile, SIMD_AUTO};
use crate::hmm::read_hmm_file;
use crate::matrix::{evalue_from_bits, msv_threshold_u8, SCORE_SCALE};
use crate::null2::{compute_null2_bias_fast, precompute_emit_odds, Null2Work};

#[derive(Clone, Debug)]
struct Nhit {
    model_idx: usize,
    strand: char,
    bits: f64,
    score_i32: i32,
    evalue: f64,
    bias: f64,
    from_m: i32,
    from_t: i32,
    end_m: i32,
    end_t: i32,
    q_len: usize,
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn build_nhit(
    model_idx: usize,
    strand: char,
    q_len: usize,
    tseq: &[u8],
    prof: &crate::matrix::SearchProfile,
    emit_odds: Option<&[f64]>,
    raw_sc_i32: i32,
    end_m: i32,
    end_t: i32,
    total_bp: u64,
    n_models: usize,
    eval_thresh: f64,
    score_thresh: Option<f64>,
    use_null2: bool,
    simd: i32,
    n2_work: &mut Null2Work,
) -> Option<Nhit> {
    let raw_bits = raw_sc_i32 as f64 / SCORE_SCALE;
    if raw_bits <= 0.0 {
        return None;
    }
    let raw_eval = evalue_from_bits(raw_bits, prof.m_len, total_bp, n_models, prof.mu, prof.lambda);
    let raw_pass = match score_thresh {
        Some(t) => raw_bits >= t,
        None => raw_eval <= eval_thresh,
    };
    if !raw_pass {
        return None;
    }
    let (bias, from_m, from_t) = if use_null2 {
        let r = compute_null2_bias_fast(
            tseq,
            &prof.emit_i32,
            emit_odds,
            prof.m_len,
            prof.k_alpha,
            prof.gap_open,
            prof.gap_ext,
            end_m,
            end_t,
            simd,
            n2_work,
        );
        (r.bias_bits, r.from_m, r.from_t)
    } else {
        let fm = (end_m - prof.m_len.min(end_m.max(0) as usize) as i32 + 1).max(1);
        let ft = (end_t - prof.m_len.min(end_t.max(0) as usize) as i32 + 1).max(1);
        (0.0, fm, ft)
    };
    let bits = (raw_bits - bias).max(0.0);
    let adj_score_i32 = (bits * SCORE_SCALE).round() as i32;
    let evalue = evalue_from_bits(bits, prof.m_len, total_bp, n_models, prof.mu, prof.lambda);
    let pass = match score_thresh {
        Some(t) => bits >= t,
        None => evalue <= eval_thresh,
    };
    if pass && bits > 0.0 {
        Some(Nhit {
            model_idx,
            strand,
            bits,
            score_i32: adj_score_i32,
            evalue,
            bias,
            from_m,
            from_t,
            end_m,
            end_t,
            q_len,
        })
    } else {
        None
    }
}

pub fn print_help() {
    println!(
        "# nhmmscan :: search DNA sequence(s) against a DNA profile database\n\
         # phmmer-fast 0.3.0 (clean-room HMMER 3.4 compatible)\n\
         Usage: nhmmscan [-options] <hmmdb> <seqfile>\n\n\
         Basic options:\n\
         \x20 -h               : show brief help on version and usage\n\
         \x20 --cpu <n>        : number of parallel CPU workers  [1]\n\
         \x20 --device <d>     : cpu | gpu | cuda  [cpu]\n\
         \x20 --simd <s>       : auto | avx512 | avx2 | scalar  [auto]\n\n\
         Output options:\n\
         \x20 -o <f>           : direct output to file <f>, not stdout\n\
         \x20 --tblout <f>     : parseable per-sequence hits table\n\
         \x20 --noali          : don't output alignments\n\n\
         Threshold options:\n\
         \x20 -E <x>           : report models <= E-value  [10.0]\n\
         \x20 -T <x>           : report models >= bit score\n\
         \x20 --max            : disable MSV heuristic filter\n\
         \x20 --nobias         : turn off null2 composition bias correction\n\
         \x20 --F1 <x>         : MSV P-value threshold  [0.02]"
    );
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut cpu: usize = 1;
    let mut device = Device::Cpu;
    let mut simd_req = SIMD_AUTO;
    let mut out_path: Option<String> = None;
    let mut tblout_path: Option<String> = None;
    let mut _noali = false;
    let mut max_mode = false;
    let mut use_null2 = true;
    let mut eval_thresh: f64 = 10.0;
    let mut score_thresh: Option<f64> = None;
    let mut f1: f64 = 0.02;
    let mut pos = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "-h" | "--help" => { print_help(); return Ok(()); }
            "--noali" | "--acc" | "--notextw" | "--cut_ga" | "--cut_nc" | "--cut_tc" | "--dna" | "--rna" => _noali = true,
            "--nobias" | "--nonull2" => use_null2 = false,
            "--max" => max_mode = true,
            "--cpu" => {
                i += 1;
                cpu = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(1).max(1);
            }
            "--device" => {
                i += 1;
                device = Device::parse(args.get(i).ok_or("--device requires a value")?)?;
            }
            "--simd" => {
                i += 1;
                simd_req = crate::ffi::parse_simd(args.get(i).ok_or("--simd requires a value")?)?;
            }
            "-o" => { i += 1; out_path = args.get(i).cloned(); }
            "--tblout" => { i += 1; tblout_path = args.get(i).cloned(); }
            "-E" => { i += 1; eval_thresh = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(10.0); }
            "-T" => { i += 1; score_thresh = args.get(i).and_then(|s| s.parse().ok()); }
            "--F1" => { i += 1; f1 = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0.02); }
            "--incE" | "--incT" | "--F2" | "--F3" | "--textw" | "-Z" | "--seed" | "--w_beta" | "--dfamtblout" | "--qformat" => {
                i += 1;
            }
            s if s.starts_with("--device=") => device = Device::parse(&s[9..])?,
            s if s.starts_with("--simd=") => simd_req = crate::ffi::parse_simd(&s[7..])?,
            s if s.starts_with("--cpu=") => cpu = s[6..].parse().unwrap_or(1).max(1),
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(format!("unknown option '{s}'"));
            }
            _ => pos.push(a.clone()),
        }
        i += 1;
    }

    if pos.len() != 2 {
        return Err("Usage: nhmmscan [-options] <hmmdb> <seqfile>".to_string());
    }
    let hmm_path = &pos[0];
    let seq_path = &pos[1];
    let simd = resolve_simd(simd_req);

    let models = read_hmm_file(hmm_path).map_err(|e| format!("failed to read HMM DB {hmm_path}: {e}"))?;
    let profiles: Vec<_> = models.iter().map(|m| m.to_search_profile()).collect();
    drop(models);

    let mut qdb = read_fasta_compact_dna(seq_path, false, cpu)
        .map_err(|e| format!("failed to read DNA queries {seq_path}: {e}"))?;
    let n_q = qdb.len();
    let n_m = profiles.len();

    // Append reverse-complement strands directly into `qdb.seqs_flat` (indices 0..n_q are '+', n_q..2*n_q are '-').
    let fwd_len = qdb.seqs_flat.len();
    qdb.seqs_flat.reserve(fwd_len);
    qdb.offsets.reserve(n_q);
    for qi in 0..n_q {
        let s = qdb.offsets[qi] as usize;
        let e = qdb.offsets[qi + 1] as usize;
        let cur_len = qdb.seqs_flat.len();
        qdb.seqs_flat.resize(cur_len + (e - s), 0);
        // Copy revcomp directly from [s..e] into [cur_len..cur_len+(e-s)] without intermediate Vec.
        const RC: [u8; 5] = [3, 2, 1, 0, 4];
        let mut dst = cur_len;
        let mut src = e;
        while src > s {
            src -= 1;
            let c = qdb.seqs_flat[src] as usize;
            qdb.seqs_flat[dst] = if c < 5 { RC[c] } else { 4 };
            dst += 1;
        }
        qdb.offsets.push(qdb.seqs_flat.len() as u64);
    }
    let _ = append_revcomp_dna_encoded;
    if device == Device::Gpu {
        let mut hash: u64 = 0xcbf29ce484222325u64;
        for &e in &qdb.seqs_flat {
            hash ^= e as u64;
            hash = hash.wrapping_mul(0x100000001b3u64);
        }
        qdb.tag = hash | 1;
    }

    let n_strands = 2 * n_q;
    let total_bp = qdb.seqs_flat.len() as u64;

    let mut per_query_hits: Vec<Vec<Nhit>> = vec![Vec::new(); n_q];

    if device == Device::Gpu {
        let gpu = load_cuda_plugin()?;
        gpu.upload_db(&qdb.seqs_flat, &qdb.offsets, n_strands, qdb.tag)?;
        let mut msv_scores = vec![0u8; n_strands];
        let mut n2_work = Null2Work::default();
        for (mi, prof) in profiles.iter().enumerate() {
            let msv_cut = if max_mode { 0u8 } else { msv_threshold_u8(f1, prof.m_len, prof.msv_scale, prof.bias_b) };
            let emit_odds = if use_null2 {
                Some(precompute_emit_odds(&prof.emit_i32, prof.m_len, prof.k_alpha))
            } else {
                None
            };
            gpu.msv_batch(&prof.emit_u8, prof.m_len, prof.k_alpha, prof.bias_b, prof.tbm_b, prof.tec_b, n_strands, &mut msv_scores)?;
            let cands: Vec<i32> = msv_scores
                .iter()
                .enumerate()
                .filter_map(|(si, &s)| if max_mode || s >= msv_cut { Some(si as i32) } else { None })
                .collect();
            if cands.is_empty() {
                continue;
            }
            let mut v_sc = vec![0i32; cands.len()];
            let mut v_em = vec![0i32; cands.len()];
            let mut v_et = vec![0i32; cands.len()];
            gpu.viterbi_batch(&cands, &prof.emit_i32, prof.m_len, prof.k_alpha, prof.gap_open, prof.gap_ext, &mut v_sc, &mut v_em, &mut v_et)?;
            for (ci, &si_i32) in cands.iter().enumerate() {
                let si = si_i32 as usize;
                let qi = if si < n_q { si } else { si - n_q };
                let strand = if si < n_q { '+' } else { '-' };
                let q_len = (qdb.offsets[qi + 1] - qdb.offsets[qi]) as usize;
                if let Some(h) = build_nhit(
                    mi,
                    strand,
                    q_len,
                    qdb.seq(si),
                    prof,
                    emit_odds.as_deref(),
                    v_sc[ci],
                    v_em[ci],
                    v_et[ci],
                    total_bp,
                    n_m.max(1),
                    eval_thresh,
                    score_thresh,
                    use_null2,
                    simd,
                    &mut n2_work,
                ) {
                    per_query_hits[qi].push(h);
                }
            }
        }
    } else if n_m > 0 && n_strands > 0 {
        let striped_profs: Vec<StripedMsvProfile> = profiles
            .iter()
            .map(|p| StripedMsvProfile::pack(&p.emit_u8, p.m_len, p.k_alpha, simd))
            .collect();
        let emit_odds_all: Vec<Option<Vec<f64>>> = profiles
            .iter()
            .map(|p| {
                if use_null2 {
                    Some(precompute_emit_odds(&p.emit_i32, p.m_len, p.k_alpha))
                } else {
                    None
                }
            })
            .collect();

        // Parallelize across (model, strand) pairs when `n_m < cpu * 2` so single-model
        // or small-DB searches saturate all CPU cores; otherwise dynamic-steal across models.
        let total_pairs = n_m * n_strands;
        let n_workers = cpu.min(total_pairs).max(1);
        let pair_mode = n_m < cpu.saturating_mul(2);

        if n_workers <= 1 {
            let mut work_u8 = Vec::new();
            let mut work_i32 = Vec::new();
            let mut n2_work = Null2Work::default();
            let mut batch_scores = if max_mode { Vec::new() } else { vec![0u8; n_strands] };
            for mi in 0..n_m {
                let prof = &profiles[mi];
                let striped = &striped_profs[mi];
                let msv_cut = if max_mode { 0u8 } else { msv_threshold_u8(f1, prof.m_len, prof.msv_scale, prof.bias_b) };
                if work_u8.len() < striped.work_bytes() {
                    work_u8.resize(striped.work_bytes(), 0);
                }
                if work_i32.len() < 4 * (prof.m_len + 1) {
                    work_i32.resize(4 * (prof.m_len + 1), 0);
                }
                if !max_mode {
                    striped.score_batch(&qdb.seqs_flat, &qdb.offsets, 0, n_strands, prof.bias_b, &mut batch_scores, &mut work_u8);
                }
                for si in 0..n_strands {
                    if !max_mode && batch_scores[si] < msv_cut {
                        continue;
                    }
                    let tseq = qdb.seq(si);
                    let (sc_i32, end_m, end_t) = viterbi_i32(
                        tseq, &prof.emit_i32, prof.m_len, prof.k_alpha,
                        prof.gap_open, prof.gap_ext, &mut work_i32, simd,
                    );
                    let qi = if si < n_q { si } else { si - n_q };
                    let strand = if si < n_q { '+' } else { '-' };
                    let q_len = (qdb.offsets[qi + 1] - qdb.offsets[qi]) as usize;
                    if let Some(h) = build_nhit(
                        mi, strand, q_len, tseq, prof, emit_odds_all[mi].as_deref(),
                        sc_i32, end_m, end_t, total_bp, n_m.max(1),
                        eval_thresh, score_thresh, use_null2, simd, &mut n2_work,
                    ) {
                        per_query_hits[qi].push(h);
                    }
                }
            }
        } else if pair_mode {
            // Sort strand indices by descending length (LPT scheduling) so the longest
            // contigs start first and never form a serial tail at the end of the run.
            let mut strand_order: Vec<usize> = (0..n_strands).collect();
            strand_order.sort_by(|&a, &b| {
                let la = qdb.offsets[a + 1] - qdb.offsets[a];
                let lb = qdb.offsets[b + 1] - qdb.offsets[b];
                lb.cmp(&la).then_with(|| a.cmp(&b))
            });
            let next_task = AtomicUsize::new(0);
            let mut worker_hits: Vec<Vec<(usize, Nhit)>> = (0..n_workers).map(|_| Vec::new()).collect();
            let qdb_ref = &qdb;
            let profs_ref = &profiles;
            let striped_ref = &striped_profs;
            let odds_ref = &emit_odds_all;
            let order_ref = &strand_order;
            std::thread::scope(|sc| {
                for slot in &mut worker_hits {
                    let nt_ref = &next_task;
                    sc.spawn(move || {
                        let mut work_u8 = Vec::new();
                        let mut work_i32 = Vec::new();
                        let mut n2_work = Null2Work::default();
                        loop {
                            let tid = nt_ref.fetch_add(1, Ordering::Relaxed);
                            if tid >= total_pairs { break; }
                            let mi = tid / n_strands;
                            let si = order_ref[tid % n_strands];
                            let prof = &profs_ref[mi];
                            let striped = &striped_ref[mi];
                            let tseq = qdb_ref.seq(si);
                            if !max_mode {
                                let msv_cut = msv_threshold_u8(f1, prof.m_len, prof.msv_scale, prof.bias_b);
                                if work_u8.len() < striped.work_bytes() {
                                    work_u8.resize(striped.work_bytes(), 0);
                                }
                                let ms = striped.score(tseq, prof.bias_b, &mut work_u8);
                                if ms < msv_cut {
                                    continue;
                                }
                            }
                            if work_i32.len() < 4 * (prof.m_len + 1) {
                                work_i32.resize(4 * (prof.m_len + 1), 0);
                            }
                            let (sc_i32, end_m, end_t) = viterbi_i32(
                                tseq, &prof.emit_i32, prof.m_len, prof.k_alpha,
                                prof.gap_open, prof.gap_ext, &mut work_i32, simd,
                            );
                            let qi = if si < n_q { si } else { si - n_q };
                            let strand = if si < n_q { '+' } else { '-' };
                            let q_len = (qdb_ref.offsets[qi + 1] - qdb_ref.offsets[qi]) as usize;
                            if let Some(h) = build_nhit(
                                mi, strand, q_len, tseq, prof, odds_ref[mi].as_deref(),
                                sc_i32, end_m, end_t, total_bp, n_m.max(1),
                                eval_thresh, score_thresh, use_null2, simd, &mut n2_work,
                            ) {
                                slot.push((qi, h));
                            }
                        }
                    });
                }
            });
            for batch in worker_hits {
                for (qi, h) in batch {
                    per_query_hits[qi].push(h);
                }
            }
        } else {
            let next_m = AtomicUsize::new(0);
            let mut worker_hits: Vec<Vec<(usize, Nhit)>> = (0..n_workers).map(|_| Vec::new()).collect();
            let qdb_ref = &qdb;
            let profs_ref = &profiles;
            let striped_ref = &striped_profs;
            let odds_ref = &emit_odds_all;
            std::thread::scope(|sc| {
                for slot in &mut worker_hits {
                    let nm_ref = &next_m;
                    sc.spawn(move || {
                        let mut work_u8 = Vec::new();
                        let mut work_i32 = Vec::new();
                        let mut n2_work = Null2Work::default();
                        let mut batch_scores = if max_mode { Vec::new() } else { vec![0u8; n_strands] };
                        loop {
                            let mi = nm_ref.fetch_add(1, Ordering::Relaxed);
                            if mi >= n_m { break; }
                            let prof = &profs_ref[mi];
                            let striped = &striped_ref[mi];
                            let msv_cut = if max_mode { 0u8 } else { msv_threshold_u8(f1, prof.m_len, prof.msv_scale, prof.bias_b) };
                            if work_u8.len() < striped.work_bytes() {
                                work_u8.resize(striped.work_bytes(), 0);
                            }
                            if work_i32.len() < 4 * (prof.m_len + 1) {
                                work_i32.resize(4 * (prof.m_len + 1), 0);
                            }
                            if !max_mode {
                                striped.score_batch(&qdb_ref.seqs_flat, &qdb_ref.offsets, 0, n_strands, prof.bias_b, &mut batch_scores, &mut work_u8);
                            }
                            for si in 0..n_strands {
                                if !max_mode && batch_scores[si] < msv_cut {
                                    continue;
                                }
                                let tseq = qdb_ref.seq(si);
                                let (sc_i32, end_m, end_t) = viterbi_i32(
                                    tseq, &prof.emit_i32, prof.m_len, prof.k_alpha,
                                    prof.gap_open, prof.gap_ext, &mut work_i32, simd,
                                );
                                let qi = if si < n_q { si } else { si - n_q };
                                let strand = if si < n_q { '+' } else { '-' };
                                let q_len = (qdb_ref.offsets[qi + 1] - qdb_ref.offsets[qi]) as usize;
                                if let Some(h) = build_nhit(
                                    mi, strand, q_len, tseq, prof, odds_ref[mi].as_deref(),
                                    sc_i32, end_m, end_t, total_bp, n_m.max(1),
                                    eval_thresh, score_thresh, use_null2, simd, &mut n2_work,
                                ) {
                                    slot.push((qi, h));
                                }
                            }
                        }
                    });
                }
            });
            for batch in worker_hits {
                for (qi, h) in batch {
                    per_query_hits[qi].push(h);
                }
            }
        }
    }

    let mut out_w: Box<dyn Write> = if let Some(ref p) = out_path {
        Box::new(BufWriter::with_capacity(1 << 18, File::create(p).map_err(|e| format!("cannot create {p}: {e}"))?))
    } else {
        Box::new(BufWriter::with_capacity(1 << 18, io::stdout().lock()))
    };
    let mut tbl_w: Option<BufWriter<File>> = match tblout_path {
        Some(ref p) => Some(BufWriter::with_capacity(1 << 18, File::create(p).map_err(|e| format!("cannot create {p}: {e}"))?)),
        None => None,
    };

    writeln!(out_w, "# nhmmscan :: search DNA sequence(s) against a DNA profile database").map_err(|e| e.to_string())?;
    writeln!(out_w, "# phmmer-fast 0.3.0 (clean-room HMMER 3.4 compatible)").map_err(|e| e.to_string())?;
    writeln!(out_w, "# query sequence file:             {seq_path}").map_err(|e| e.to_string())?;
    writeln!(out_w, "# target HMM database:             {hmm_path}").map_err(|e| e.to_string())?;
    writeln!(out_w, "# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -").map_err(|e| e.to_string())?;

    if let Some(ref mut tw) = tbl_w {
        writeln!(tw, "# target name          accession  query name           accession  hmmfrom hmm to alifrom  ali to envfrom  env to  sq len strand   E-value  score  bias  description of target").map_err(|e| e.to_string())?;
        writeln!(tw, "#------------------- ---------- -------------------- ---------- ------- ------- ------- ------- ------- ------- ------- ------ --------- ------ ----- ---------------------").map_err(|e| e.to_string())?;
    }

    for qi in 0..n_q {
        let q_name = qdb.name(qi);
        let q_len = (qdb.offsets[qi + 1] - qdb.offsets[qi]) as usize;
        let hits = &mut per_query_hits[qi];
        // Strict deterministic order: score_i32 desc, model_idx asc, strand asc
        hits.sort_by(|a, b| {
            b.score_i32
                .cmp(&a.score_i32)
                .then_with(|| a.model_idx.cmp(&b.model_idx))
                .then_with(|| a.strand.cmp(&b.strand))
        });

        writeln!(out_w, "\nQuery:       {}  [L={}]", q_name, q_len).map_err(|e| e.to_string())?;
        writeln!(out_w, "Scores for complete hits:").map_err(|e| e.to_string())?;
        writeln!(out_w, "    E-value  score  bias  Model                strand  Description").map_err(|e| e.to_string())?;
        writeln!(out_w, "    ------- ------ -----  -------------------  ------  -----------").map_err(|e| e.to_string())?;

        for h in hits.iter() {
            let prof = &profiles[h.model_idx];
            let acc = if prof.acc.is_empty() { "-" } else { prof.acc.as_str() };
            writeln!(
                out_w,
                "  {:>9.2e} {:>6.1} {:>5.1}  {:<20} {:^6}  {}",
                h.evalue, h.bits, h.bias, prof.name, h.strand, prof.desc
            )
            .map_err(|e| e.to_string())?;

            if let Some(ref mut tw) = tbl_w {
                writeln!(
                    tw,
                    "{:<20} {:<10} {:<20} {:<10} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:^6} {:>9.2e} {:>6.1} {:>5.1} {}",
                    prof.name, acc, q_name, "-", h.from_m, h.end_m, h.from_t, h.end_t, h.from_t, h.end_t,
                    h.q_len, h.strand, h.evalue, h.bits, h.bias, prof.desc
                )
                .map_err(|e| e.to_string())?;
            }
        }
        writeln!(out_w, "//").map_err(|e| e.to_string())?;
    }

    writeln!(out_w, "[ok]").map_err(|e| e.to_string())?;
    out_w.flush().map_err(|e| e.to_string())?;
    if let Some(ref mut tw) = tbl_w {
        writeln!(tw, "# [ok]").map_err(|e| e.to_string())?;
        tw.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}
