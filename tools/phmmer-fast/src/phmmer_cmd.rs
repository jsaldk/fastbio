/// `phmmer`: protein sequence(s) vs protein FASTA database.
/// Runs runtime-dispatched AVX-512/AVX2/scalar or opt-in CUDA batch MSV +
/// exact fixed-point int32 local Viterbi, emitting deterministic HMMER 3.4 tables.
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::fasta::{encode_aa, read_fasta, read_fasta_compact_aa};
use crate::ffi::{load_cuda_plugin, resolve_simd, viterbi_i32, Device, StripedMsvProfile, SIMD_AUTO};
use crate::matrix::{build_single_seq_profile, evalue_from_bits, msv_threshold_u8, SCORE_SCALE};
use crate::null2::{compute_null2_bias_fast, precompute_emit_odds, Null2Work};

#[derive(Clone, Debug)]
struct Hit {
    target_idx: usize,
    bits: f64,
    score_i32: i32,
    evalue: f64,
    bias: f64,
    from_m: i32,
    from_t: i32,
    end_m: i32,
    end_t: i32,
    m_len: usize,
    t_len: usize,
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn build_hit(
    target_idx: usize,
    tseq: &[u8],
    prof: &crate::matrix::SearchProfile,
    emit_odds: Option<&[f64]>,
    raw_sc_i32: i32,
    end_m: i32,
    end_t: i32,
    db_len: u64,
    n_targets: usize,
    eval_thresh: f64,
    score_thresh: Option<f64>,
    use_null2: bool,
    simd: i32,
    n2_work: &mut Null2Work,
) -> Option<Hit> {
    let raw_bits = raw_sc_i32 as f64 / SCORE_SCALE;
    if raw_bits <= 0.0 {
        return None;
    }
    // Pre-filter on raw score since null2 bias is non-negative.
    let raw_eval = evalue_from_bits(raw_bits, prof.m_len, db_len, n_targets, prof.mu, prof.lambda);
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
    let evalue = evalue_from_bits(bits, prof.m_len, db_len, n_targets, prof.mu, prof.lambda);
    let pass = match score_thresh {
        Some(t) => bits >= t,
        None => evalue <= eval_thresh,
    };
    if pass && bits > 0.0 {
        Some(Hit {
            target_idx,
            bits,
            score_i32: adj_score_i32,
            evalue,
            bias,
            from_m,
            from_t,
            end_m,
            end_t,
            m_len: prof.m_len,
            t_len: tseq.len(),
        })
    } else {
        None
    }
}

pub fn print_help() {
    println!(
        "# phmmer :: search a protein sequence against a protein database\n\
         # phmmer-fast 0.3.0 (clean-room HMMER 3.4 compatible)\n\
         Usage: phmmer [-options] <seqfile> <seqdb>\n\n\
         Basic options:\n\
         \x20 -h               : show brief help on version and usage\n\
         \x20 --cpu <n>        : number of parallel CPU workers  [1]\n\
         \x20 --device <d>     : cpu | gpu | cuda  [cpu]\n\
         \x20 --simd <s>       : auto | avx512 | avx2 | scalar  [auto]\n\n\
         Output options:\n\
         \x20 -o <f>           : direct output to file <f>, not stdout\n\
         \x20 --tblout <f>     : parseable per-sequence hits table\n\
         \x20 --domtblout <f>  : parseable per-domain hits table\n\
         \x20 --noali          : don't output alignments\n\n\
         Scoring & threshold options:\n\
         \x20 --popen <x>      : gap open probability  [0.02]\n\
         \x20 --pextend <x>    : gap extend probability  [0.4]\n\
         \x20 --mx <s>         : substitution matrix  [BLOSUM62]\n\
         \x20 -E <x>           : report sequences <= E-value  [10.0]\n\
         \x20 -T <x>           : report sequences >= bit score\n\
         \x20 --domE <x>       : report domains <= E-value  [10.0]\n\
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
    let mut domtblout_path: Option<String> = None;
    let mut _noali = false;
    let mut max_mode = false;
    let mut use_null2 = true;
    let mut popen: f64 = 0.02;
    let mut pextend: f64 = 0.4;
    let mut mx = "BLOSUM62".to_string();
    let mut eval_thresh: f64 = 10.0;
    let mut score_thresh: Option<f64> = None;
    let mut dom_eval_thresh: f64 = 10.0;
    let mut f1: f64 = 0.02;
    let mut pos: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "-h" | "--help" => { print_help(); return Ok(()); }
            "--noali" | "--acc" | "--notextw" | "--amino" => _noali = true,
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
            "--domtblout" => { i += 1; domtblout_path = args.get(i).cloned(); }
            "--popen" => { i += 1; popen = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0.02); }
            "--pextend" => { i += 1; pextend = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0.4); }
            "--mx" => { i += 1; if let Some(v) = args.get(i) { mx = v.clone(); } }
            "-E" => { i += 1; eval_thresh = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(10.0); }
            "-T" => { i += 1; score_thresh = args.get(i).and_then(|s| s.parse().ok()); }
            "--domE" => { i += 1; dom_eval_thresh = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(10.0); }
            "--F1" => { i += 1; f1 = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0.02); }
            "--incE" | "--incdomE" | "--incT" | "--incdomT" | "--domT" | "--F2" | "--F3" | "--textw" | "-Z" | "--seed" | "-A" | "--pfamtblout" | "--mxfile" => {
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
        return Err("Usage: phmmer [-options] <seqfile> <seqdb>".to_string());
    }
    let query_path = &pos[0];
    let db_path = &pos[1];
    let simd = resolve_simd(simd_req);

    let queries = read_fasta(query_path).map_err(|e| format!("failed to read query {query_path}: {e}"))?;
    let db = read_fasta_compact_aa(db_path, device == Device::Gpu, cpu)
        .map_err(|e| format!("failed to read db {db_path}: {e}"))?;
    let n_targets = db.len();
    let db_len = db.seqs_flat.len() as u64;

    let cuda = if device == Device::Gpu {
        let p = load_cuda_plugin()?;
        p.upload_db(&db.seqs_flat, &db.offsets, n_targets, db.tag)?;
        Some(p)
    } else {
        None
    };

    let mut out_w: Box<dyn Write> = if let Some(ref p) = out_path {
        Box::new(BufWriter::with_capacity(1 << 18, File::create(p).map_err(|e| format!("cannot create {p}: {e}"))?))
    } else {
        Box::new(BufWriter::with_capacity(1 << 18, io::stdout().lock()))
    };

    let mut tbl_w: Option<BufWriter<File>> = match tblout_path {
        Some(ref p) => Some(BufWriter::with_capacity(1 << 18, File::create(p).map_err(|e| format!("cannot create {p}: {e}"))?)),
        None => None,
    };
    let mut dom_w: Option<BufWriter<File>> = match domtblout_path {
        Some(ref p) => Some(BufWriter::with_capacity(1 << 18, File::create(p).map_err(|e| format!("cannot create {p}: {e}"))?)),
        None => None,
    };

    writeln!(out_w, "# phmmer :: search a protein sequence against a protein database").map_err(|e| e.to_string())?;
    writeln!(out_w, "# phmmer-fast 0.3.0 (clean-room HMMER 3.4 compatible)").map_err(|e| e.to_string())?;
    writeln!(out_w, "# query sequence file:             {query_path}").map_err(|e| e.to_string())?;
    writeln!(out_w, "# target sequence database:        {db_path}").map_err(|e| e.to_string())?;
    writeln!(out_w, "# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -").map_err(|e| e.to_string())?;

    if let Some(ref mut w) = tbl_w {
        writeln!(w, "#                                                               --- full sequence ---- --- best 1 domain ----").map_err(|e| e.to_string())?;
        writeln!(w, "# target name        accession  query name           accession    E-value  score  bias   E-value  score  bias description of target").map_err(|e| e.to_string())?;
        writeln!(w, "#------------------- ---------- -------------------- ---------- --------- ------ ----- --------- ------ ----- ---------------------").map_err(|e| e.to_string())?;
    }
    if let Some(ref mut w) = dom_w {
        writeln!(w, "#                                                                            --- full sequence --- -------------- this domain -------------   hmm coord   ali coord").map_err(|e| e.to_string())?;
        writeln!(w, "# target name        accession   tlen query name           accession   qlen   E-value  score  bias   #  of  c-Evalue  i-Evalue  score  bias  from    to  from    to description of target").map_err(|e| e.to_string())?;
        writeln!(w, "#------------------- ---------- ----- -------------------- ---------- ----- --------- ------ ----- --- --- --------- --------- ------ ----- ----- ----- ----- ----- ---------------------").map_err(|e| e.to_string())?;
    }

    let mut msv_scores = if cuda.is_some() { vec![0u8; n_targets] } else { Vec::new() };
    let mut single_n2_work = Null2Work::default();

    for q in &queries {
        let q_enc: Vec<u8> = q.seq.iter().map(|&b| encode_aa(b)).collect();
        let prof = build_single_seq_profile(q.name.clone(), "-".to_string(), q.desc.clone(), &q_enc, popen, pextend, &mx);
        let msv_cut = if max_mode { 0u8 } else { msv_threshold_u8(f1, prof.m_len, prof.msv_scale, prof.bias_b) };
        let emit_odds = if use_null2 {
            Some(precompute_emit_odds(&prof.emit_i32, prof.m_len, prof.k_alpha))
        } else {
            None
        };

        let mut hits: Vec<Hit> = if let Some(gpu) = cuda {
            gpu.msv_batch(
                &prof.emit_u8,
                prof.m_len,
                prof.k_alpha,
                prof.bias_b,
                prof.tbm_b,
                prof.tec_b,
                n_targets,
                &mut msv_scores,
            )?;
            let cands: Vec<i32> = msv_scores
                .iter()
                .enumerate()
                .filter_map(|(idx, &s)| if max_mode || s >= msv_cut { Some(idx as i32) } else { None })
                .collect();
            if cands.is_empty() {
                Vec::new()
            } else {
                let mut v_sc = vec![0i32; cands.len()];
                let mut v_em = vec![0i32; cands.len()];
                let mut v_et = vec![0i32; cands.len()];
                gpu.viterbi_batch(
                    &cands,
                    &prof.emit_i32,
                    prof.m_len,
                    prof.k_alpha,
                    prof.gap_open,
                    prof.gap_ext,
                    &mut v_sc,
                    &mut v_em,
                    &mut v_et,
                )?;
                let mut out = Vec::new();
                for (ci, &tidx_i32) in cands.iter().enumerate() {
                    let tidx = tidx_i32 as usize;
                    if let Some(h) = build_hit(
                        tidx,
                        db.seq(tidx),
                        &prof,
                        emit_odds.as_deref(),
                        v_sc[ci],
                        v_em[ci],
                        v_et[ci],
                        db_len,
                        n_targets,
                        eval_thresh,
                        score_thresh,
                        use_null2,
                        simd,
                        &mut single_n2_work,
                    ) {
                        out.push(h);
                    }
                }
                out
            }
        } else if n_targets == 0 {
            Vec::new()
        } else {
            let striped = StripedMsvProfile::pack(&prof.emit_u8, prof.m_len, prof.k_alpha, simd);
            let n_workers = cpu.min(n_targets).max(1);
            let block_sz: usize = if max_mode { 64 } else { 512 };
            let n_blocks = (n_targets + block_sz - 1) / block_sz;
            if n_workers <= 1 {
                let mut work_u8 = vec![0u8; striped.work_bytes()];
                let mut work_i32 = vec![0i32; 4 * (prof.m_len + 1)];
                let mut batch_scores = if max_mode { Vec::new() } else { vec![0u8; block_sz] };
                let mut local = Vec::new();
                for bi in 0..n_blocks {
                    let start = bi * block_sz;
                    let end = (start + block_sz).min(n_targets);
                    if max_mode {
                        for tidx in start..end {
                            let tseq = db.seq(tidx);
                            let (sc_i32, end_m, end_t) = viterbi_i32(
                                tseq, &prof.emit_i32, prof.m_len, prof.k_alpha,
                                prof.gap_open, prof.gap_ext, &mut work_i32, simd,
                            );
                            if let Some(h) = build_hit(
                                tidx, tseq, &prof, emit_odds.as_deref(), sc_i32, end_m, end_t,
                                db_len, n_targets, eval_thresh, score_thresh, use_null2, simd, &mut single_n2_work,
                            ) {
                                local.push(h);
                            }
                        }
                    } else {
                        let bcnt = end - start;
                        striped.score_batch(
                            &db.seqs_flat, &db.offsets, start, end, prof.bias_b,
                            &mut batch_scores[..bcnt], &mut work_u8,
                        );
                        for k in 0..bcnt {
                            if batch_scores[k] < msv_cut { continue; }
                            let tidx = start + k;
                            let tseq = db.seq(tidx);
                            let (sc_i32, end_m, end_t) = viterbi_i32(
                                tseq, &prof.emit_i32, prof.m_len, prof.k_alpha,
                                prof.gap_open, prof.gap_ext, &mut work_i32, simd,
                            );
                            if let Some(h) = build_hit(
                                tidx, tseq, &prof, emit_odds.as_deref(), sc_i32, end_m, end_t,
                                db_len, n_targets, eval_thresh, score_thresh, use_null2, simd, &mut single_n2_work,
                            ) {
                                local.push(h);
                            }
                        }
                    }
                }
                local
            } else {
                let next_blk = AtomicUsize::new(0);
                let mut worker_hits: Vec<Vec<Hit>> = (0..n_workers).map(|_| Vec::new()).collect();
                let db_ref = &db;
                let prof_ref = &prof;
                let striped_ref = &striped;
                let odds_ref = emit_odds.as_deref();
                std::thread::scope(|sc| {
                    for slot in &mut worker_hits {
                        let nb_ref = &next_blk;
                        sc.spawn(move || {
                            let mut work_u8 = vec![0u8; striped_ref.work_bytes()];
                            let mut work_i32 = vec![0i32; 4 * (prof_ref.m_len + 1)];
                            let mut batch_scores = if max_mode { Vec::new() } else { vec![0u8; block_sz] };
                            let mut n2_work = Null2Work::default();
                            loop {
                                let bi = nb_ref.fetch_add(1, Ordering::Relaxed);
                                if bi >= n_blocks { break; }
                                let start = bi * block_sz;
                                let end = (start + block_sz).min(n_targets);
                                if max_mode {
                                    for tidx in start..end {
                                        let tseq = db_ref.seq(tidx);
                                        let (sc_i32, end_m, end_t) = viterbi_i32(
                                            tseq, &prof_ref.emit_i32, prof_ref.m_len, prof_ref.k_alpha,
                                            prof_ref.gap_open, prof_ref.gap_ext, &mut work_i32, simd,
                                        );
                                        if let Some(h) = build_hit(
                                            tidx, tseq, prof_ref, odds_ref, sc_i32, end_m, end_t,
                                            db_len, n_targets, eval_thresh, score_thresh, use_null2, simd, &mut n2_work,
                                        ) {
                                            slot.push(h);
                                        }
                                    }
                                } else {
                                    let bcnt = end - start;
                                    striped_ref.score_batch(
                                        &db_ref.seqs_flat, &db_ref.offsets, start, end, prof_ref.bias_b,
                                        &mut batch_scores[..bcnt], &mut work_u8,
                                    );
                                    for k in 0..bcnt {
                                        if batch_scores[k] < msv_cut { continue; }
                                        let tidx = start + k;
                                        let tseq = db_ref.seq(tidx);
                                        let (sc_i32, end_m, end_t) = viterbi_i32(
                                            tseq, &prof_ref.emit_i32, prof_ref.m_len, prof_ref.k_alpha,
                                            prof_ref.gap_open, prof_ref.gap_ext, &mut work_i32, simd,
                                        );
                                        if let Some(h) = build_hit(
                                            tidx, tseq, prof_ref, odds_ref, sc_i32, end_m, end_t,
                                            db_len, n_targets, eval_thresh, score_thresh, use_null2, simd, &mut n2_work,
                                        ) {
                                            slot.push(h);
                                        }
                                    }
                                }
                            }
                        });
                    }
                });
                worker_hits.into_iter().flatten().collect()
            }
        };

        // Strict deterministic order: highest exact int32 score first, then target_idx ascending
        hits.sort_by(|a, b| b.score_i32.cmp(&a.score_i32).then_with(|| a.target_idx.cmp(&b.target_idx)));

        writeln!(out_w, "\nQuery:       {}  [L={}]", prof.name, prof.m_len).map_err(|e| e.to_string())?;
        if !prof.desc.is_empty() {
            writeln!(out_w, "Description: {}", prof.desc).map_err(|e| e.to_string())?;
        }
        writeln!(out_w, "Scores for complete sequence (score includes all domains):").map_err(|e| e.to_string())?;
        writeln!(out_w, "   --- full sequence ---   --- best 1 domain ---").map_err(|e| e.to_string())?;
        writeln!(out_w, "    E-value  score  bias    E-value  score  bias    Sequence  Description").map_err(|e| e.to_string())?;
        writeln!(out_w, "    ------- ------ -----    ------- ------ -----    --------  -----------").map_err(|e| e.to_string())?;

        for h in &hits {
            let tname = db.name(h.target_idx);
            let tdesc = db.desc(h.target_idx);
            writeln!(
                out_w,
                "  {:>9.2e} {:>6.1} {:>5.1}  {:>9.2e} {:>6.1} {:>5.1}    {:<8}  {}",
                h.evalue, h.bits, h.bias, h.evalue, h.bits, h.bias, tname, tdesc
            )
            .map_err(|e| e.to_string())?;

            if let Some(ref mut tw) = tbl_w {
                writeln!(
                    tw,
                    "{:<20} {:<10} {:<20} {:<10} {:>9.2e} {:>6.1} {:>5.1} {:>9.2e} {:>6.1} {:>5.1} {}",
                    tname, "-", prof.name, "-", h.evalue, h.bits, h.bias, h.evalue, h.bits, h.bias, tdesc
                )
                .map_err(|e| e.to_string())?;
            }
            if let Some(ref mut dw) = dom_w {
                if h.evalue <= dom_eval_thresh {
                    writeln!(
                        dw,
                        "{:<20} {:<10} {:>5} {:<20} {:<10} {:>5} {:>9.2e} {:>6.1} {:>5.1} {:>3} {:>3} {:>9.2e} {:>9.2e} {:>6.1} {:>5.1} {:>5} {:>5} {:>5} {:>5} {}",
                        tname, "-", h.t_len, prof.name, "-", h.m_len,
                        h.evalue, h.bits, h.bias, 1, 1, h.evalue, h.evalue, h.bits, h.bias,
                        h.from_m, h.end_m, h.from_t, h.end_t, tdesc
                    )
                    .map_err(|e| e.to_string())?;
                }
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
    if let Some(ref mut dw) = dom_w {
        writeln!(dw, "# [ok]").map_err(|e| e.to_string())?;
        dw.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}
