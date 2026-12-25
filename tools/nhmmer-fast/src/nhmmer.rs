//! Clean-room HMMER 3.4 `nhmmer`: nucleotide profile HMM / MSA / sequence search
//! against both strands of a DNA/RNA sequence database (plain & .gz).
//!
//! Architecture:
//!   - Pure-CPU AVX-512/AVX2 SIMD by default (`--device cpu`, 0 MiB VRAM, zero CUDA init)
//!   - Optional dual CUDA 13 / CUDA 12 GPU offload (`--device gpu` / `--gpu 1` / `--device auto`)
//!   - Deterministic overlapping-segment sub-window SSV (integer-exact between scalar, AVX2,
//!     AVX-512, CUDA 13, and CUDA 12) -> candidate interval merging -> Bias -> Viterbi ->
//!     Forward/Backward -> Posterior Envelope Segmentation -> Unihit Envelope Forward + Null2
//!     + OA Alignment -> Exact Genomic Strand Coordinates (`alifrom > alito` on `-` strand!)

use crate::alidisplay::{alidisplay_create, SeqInfo};
use crate::alphabet::{Alphabet, MAX_KP, NT_COMP, NT_KP, SENTINEL};
use crate::bg::Bg;
use crate::calibrate::{calibrate_hmm_threads, CalibConfig};
use crate::cuda::{gpu_ssv_table, DeviceMode, Gpu, SsvSegJob, VitJob, GPU_MAX_P, VIT_OVERFLOW};
use crate::decoding::{decoding, domain_decoding};
use crate::domaindef::DomainDef;
use crate::easel::{exp_surv, flogsum, gumbel_surv, CONST_LOG2};
use crate::fwdback::{backward, forward, forward_parser_pair, FbProfile, Omx};
use crate::hmm::{read_all_hmms, write_hmm_ascii, Hmm, FLAMBDA, FTAU, GA1, MLAMBDA, MMU, NC1, TC1, VLAMBDA, VMU};
use crate::hmmbuild::{build_hmm_from_msa, BuildConfig};
use crate::msa_io::{read_msas, sniff_file_kind, write_stockholm, FileKind, Msa, MsaFormat, MsaSeq};
use crate::msv::{isa_width, ssv_scan_subwindows, MsvProfile};
use crate::null2::null2_by_expectation;
use crate::optacc::{oa_trace, optimal_accuracy};
use crate::profile::{Mode, Profile};
use crate::scoremat::{build_single_seq_hmm, ScoreMatrix};
use crate::seqio::{read_all, read_all_fast, FastaReader, SeqBatch};
use crate::simd::{detect, hmmer_fp_init, Isa};
use crate::trace::{Trace, T_I, T_M};
use crate::types::{NhmmerHit, PipelineStats};
use crate::vit::{vit_batch, Target, VitProfile, VitWorkspace};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

#[derive(Clone, Debug)]
struct NhmmerOpts {
    query_path: String,
    target_path: String,
    out_path: Option<String>,
    tblout_path: Option<String>,
    dfamtblout_path: Option<String>,
    ali_out_path: Option<String>,
    aliscores_path: Option<String>,
    hmmout_path: Option<String>,
    acc: bool,
    noali: bool,
    textw: usize,
    // thresholds
    rep_e: f64,
    rep_t: Option<f64>,
    inc_e: f64,
    inc_t: Option<f64>,
    cut_ga: bool,
    cut_nc: bool,
    cut_tc: bool,
    // acceleration
    max_mode: bool,
    f1: f64,
    f2: f64,
    f3: f64,
    nobias: bool,
    nonull2: bool,
    // alphabet & query scoring
    alph_override: Option<Alphabet>,
    qsingle_seqs: bool,
    singlemx: bool,
    popen: f64,
    pextend: f64,
    mxfile: Option<String>,
    // search options
    watson: bool,
    crick: bool,
    z_mb: Option<f64>,
    seed: u32,
    w_beta: f64,
    w_length: Option<i32>,
    block_length: usize,
    cpu: usize,
    device: DeviceMode,
    gpu_dev: i32,
}

impl Default for NhmmerOpts {
    fn default() -> Self {
        NhmmerOpts {
            query_path: String::new(),
            target_path: String::new(),
            out_path: None,
            tblout_path: None,
            dfamtblout_path: None,
            ali_out_path: None,
            aliscores_path: None,
            hmmout_path: None,
            acc: false,
            noali: false,
            textw: 120,
            rep_e: 10.0,
            rep_t: None,
            inc_e: 0.01,
            inc_t: None,
            cut_ga: false,
            cut_nc: false,
            cut_tc: false,
            max_mode: false,
            f1: 0.02,
            f2: 3e-3,
            f3: 3e-5,
            nobias: false,
            nonull2: false,
            alph_override: None,
            qsingle_seqs: false,
            singlemx: false,
            popen: 0.03125,
            pextend: 0.75,
            mxfile: None,
            watson: true,
            crick: true,
            z_mb: None,
            seed: 42,
            w_beta: 1e-7,
            w_length: None,
            block_length: 64 * 1024 * 1024,
            cpu: 2,
            device: DeviceMode::Cpu,
            gpu_dev: 0,
        }
    }
}

fn print_help() {
    println!(
"# nhmmer :: search a DNA model, alignment, or sequence against a DNA database (nhmmer-fast v0.2.0)
# Clean-room pure-Rust AVX-512/AVX2 SIMD + optional dual CUDA 13/12 drop-in for HMMER 3.4
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
Usage: nhmmer [options] <query hmmfile|alignfile|seqfile> <target seqfile>

Basic & output options:
  -h                 : show brief help on version and usage
  -o <f>             : direct output to file <f>, not stdout
  -A <f>             : save multiple alignment of all included hits to file <f>
  --tblout <f>       : save parseable table of hits to file <f>
  --dfamtblout <f>   : save table of hits to file, in Dfam format <f>
  --aliscoresout <f> : save posterior scores for each alignment to <f>
  --hmmout <f>       : if input is alignment/seq(s), write produced HMMs to <f>
  --acc              : prefer accessions over names in output
  --noali            : don't output alignments
  --notextw          : unlimit ASCII text output line width
  --textw <n>        : set max width of ASCII text output lines  [120]

Thresholds & filters:
  -E <x>             : report hits <= this E-value threshold  [10.0]
  -T <x>             : report hits >= this bit score threshold
  --incE <x>         : consider hits <= this E-value as significant  [0.01]
  --incT <x>         : consider hits >= this bit score as significant
  --cut_ga/--cut_nc/--cut_tc : use model GA/NC/TC cutoffs
  --max              : turn all heuristic filters off
  --F1 <x>           : Stage 1 (SSV) P-value threshold  [0.02]
  --F2 <x>           : Stage 2 (Vit) P-value threshold  [3e-3]
  --F3 <x>           : Stage 3 (Fwd) P-value threshold  [3e-5]
  --nobias           : turn off composition bias filter
  --nonull2          : turn off null2 score corrections

Strands, alphabet & execution:
  --dna / --rna      : select query/target nucleotide alphabet
  --watson/--toponly : search top (+) strand only
  --crick/--bottomonly : search bottom (-) strand only
  -Z <x>             : set database size (Megabases) for E-values
  --w_beta <x>       : tail mass for window length MAXL  [1e-7]
  --w_length <n>     : override window length
  --seed <n>         : set RNG seed  [42]
  --cpu <n>          : number of parallel CPU workers  [2]
  --device <s>       : cpu|gpu|auto  [cpu] (pure CPU default, 0 MiB VRAM)
  --gpu <0|1>        : shortcut for --device cpu|gpu  [0]"
    );
}

fn parse_opts(args: &[String]) -> Result<Option<NhmmerOpts>, String> {
    let mut o = NhmmerOpts::default();
    let mut pos: Vec<String> = Vec::new();
    let mut only_w = false;
    let mut only_c = false;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |i: &mut usize, flag: &str| -> Result<String, String> {
            *i += 1;
            args.get(*i).cloned().ok_or_else(|| format!("Option {flag} requires an argument"))
        };
        let next_f64 = |i: &mut usize, flag: &str| -> Result<f64, String> {
            let s = next(i, flag)?;
            s.parse::<f64>().map_err(|_| format!("Invalid float for {flag}: '{s}'"))
        };
        let next_usize = |i: &mut usize, flag: &str| -> Result<usize, String> {
            let s = next(i, flag)?;
            s.parse::<usize>().map_err(|_| format!("Invalid integer for {flag}: '{s}'"))
        };
        match a {
            "-h" | "--help" => { print_help(); return Ok(None); }
            "-o" => o.out_path = Some(next(&mut i, a)?),
            "-A" => o.ali_out_path = Some(next(&mut i, a)?),
            "--tblout" => o.tblout_path = Some(next(&mut i, a)?),
            "--dfamtblout" => o.dfamtblout_path = Some(next(&mut i, a)?),
            "--aliscoresout" => o.aliscores_path = Some(next(&mut i, a)?),
            "--hmmout" => o.hmmout_path = Some(next(&mut i, a)?),
            "--acc" => o.acc = true,
            "--noali" => o.noali = true,
            "--notextw" => o.textw = usize::MAX,
            "--textw" => o.textw = next_usize(&mut i, a)?.max(120),
            "--singlemx" => o.singlemx = true,
            "--popen" => o.popen = next_f64(&mut i, a)?,
            "--pextend" => o.pextend = next_f64(&mut i, a)?,
            "--mxfile" => o.mxfile = Some(next(&mut i, a)?),
            "-E" => o.rep_e = next_f64(&mut i, a)?,
            "-T" => o.rep_t = Some(next_f64(&mut i, a)?),
            "--incE" => o.inc_e = next_f64(&mut i, a)?,
            "--incT" => o.inc_t = Some(next_f64(&mut i, a)?),
            "--cut_ga" => o.cut_ga = true,
            "--cut_nc" => o.cut_nc = true,
            "--cut_tc" => o.cut_tc = true,
            "--max" => o.max_mode = true,
            "--F1" => o.f1 = next_f64(&mut i, a)?,
            "--F2" => o.f2 = next_f64(&mut i, a)?,
            "--F3" => o.f3 = next_f64(&mut i, a)?,
            "--nobias" => o.nobias = true,
            "--nonull2" => o.nonull2 = true,
            "--dna" => o.alph_override = Some(Alphabet::Dna),
            "--rna" => o.alph_override = Some(Alphabet::Rna),
            "--qsingle_seqs" => o.qsingle_seqs = true,
            "--qformat" | "--tformat" => {
                let fmt = next(&mut i, a)?;
                if !matches!(fmt.to_ascii_lowercase().as_str(), "fasta" | "stockholm" | "pfam" | "afa" | "hmmer") {
                    return Err(format!("Unsupported format '{fmt}' for {a}"));
                }
            }
            "-Z" => o.z_mb = Some(next_f64(&mut i, a)?),
            "--seed" => o.seed = next_usize(&mut i, a)? as u32,
            "--w_beta" => o.w_beta = next_f64(&mut i, a)?,
            "--w_length" => o.w_length = Some(next_usize(&mut i, a)? as i32),
            "--block_length" => o.block_length = next_usize(&mut i, a)?.max(50_000),
            "--watson" | "--toponly" => only_w = true,
            "--crick" | "--bottomonly" => only_c = true,
            "--cpu" => o.cpu = next_usize(&mut i, a)?.max(1),
            "--device" => o.device = DeviceMode::parse(&next(&mut i, a)?)?,
            "--gpu" => {
                let s = next(&mut i, a)?;
                match s.as_str() {
                    "0" => o.device = DeviceMode::Cpu,
                    "1" => o.device = DeviceMode::Gpu,
                    _ => return Err(format!("Invalid --gpu '{s}': expected 0 or 1")),
                }
            }
            "--gpu-device" => {
                let s = next(&mut i, a)?;
                o.gpu_dev = s.parse::<i32>().map_err(|_| format!("Invalid --gpu-device '{s}'"))?;
            }
            // Seed-heuristic flags accepted for CLI compatibility with HMMER 3.4 scripts
            "--seed_max_depth" | "--seed_sc_thresh" | "--seed_sc_density" | "--seed_drop_max_len"
            | "--seed_drop_lim" | "--seed_req_pos" | "--seed_consens_match" | "--seed_ssv_length" => {
                let _ = next(&mut i, a)?;
            }
            s if s.starts_with('-') && s != "-" => {
                return Err(format!("Unknown nhmmer option: {s}"));
            }
            _ => pos.push(args[i].clone()),
        }
        i += 1;
    }

    if pos.len() != 2 {
        return Err("Usage: nhmmer [options] <query hmmfile|alignfile|seqfile> <target seqfile>".into());
    }
    if only_w && only_c {
        return Err("Cannot specify both --watson/--toponly and --crick/--bottomonly".into());
    }
    if only_w { o.watson = true; o.crick = false; }
    if only_c { o.watson = false; o.crick = true; }
    if o.rep_e <= 0.0 || o.inc_e <= 0.0 {
        return Err("-E and --incE must be > 0".into());
    }
    if let Some(z) = o.z_mb {
        if z <= 0.0 { return Err("-Z must be > 0".into()); }
    }
    o.query_path = pos[0].clone();
    o.target_path = pos[1].clone();
    Ok(Some(o))
}

fn load_query_hmms(opts: &NhmmerOpts, isa: Isa) -> Result<Vec<Hmm>, String> {
    let kind = sniff_file_kind(&opts.query_path)?;
    let mut hmms = match kind {
        FileKind::Hmm => {
            let hs = read_all_hmms(&opts.query_path, true).map_err(|e| e.to_string())?;
            for h in &hs {
                if !h.alph.is_nucleotide() {
                    return Err(format!(
                        "Query HMM '{}' has alphabet '{}' (nhmmer requires DNA or RNA)",
                        h.name, h.alph.hmm_label()
                    ));
                }
            }
            hs
        }
        FileKind::Stockholm => {
            let msas = read_msas(&opts.query_path, MsaFormat::Stockholm)?;
            let mut bcfg = BuildConfig::default();
            bcfg.singlemx = opts.singlemx;
            bcfg.popen = Some(opts.popen);
            bcfg.pextend = Some(opts.pextend);
            bcfg.mx_file = opts.mxfile.clone();
            bcfg.w_beta = opts.w_beta;
            bcfg.w_length = opts.w_length;
            bcfg.calib.seed = opts.seed;
            let mut out = Vec::with_capacity(msas.len());
            for msa in &msas {
                let alph = opts.alph_override.unwrap_or_else(|| {
                    let a = msa.detect_alphabet();
                    if a.is_nucleotide() { a } else { Alphabet::Dna }
                });
                out.push(build_hmm_from_msa(msa, alph, None, &bcfg, isa, opts.cpu)?);
            }
            out
        }
        FileKind::Fasta => {
            let alph = opts.alph_override.unwrap_or(Alphabet::Dna);
            // Check if aligned FASTA MSA (multiple equal-length sequences with gaps) vs individual seqs
            let treat_as_msa = if opts.qsingle_seqs {
                false
            } else if let Ok(msas) = read_msas(&opts.query_path, MsaFormat::Afa) {
                msas.len() == 1
                    && msas[0].seqs.len() > 1
                    && msas[0].seqs.iter().any(|s| s.aseq.iter().any(|&c| c == b'-' || c == b'.'))
            } else {
                false
            };

            if treat_as_msa {
                let msas = read_msas(&opts.query_path, MsaFormat::Afa)?;
                let mut bcfg = BuildConfig::default();
                bcfg.w_beta = opts.w_beta;
                bcfg.w_length = opts.w_length;
                bcfg.calib.seed = opts.seed;
                vec![build_hmm_from_msa(&msas[0], alph, None, &bcfg, isa, opts.cpu)?]
            } else {
                let qbatch = read_all(&opts.query_path, alph).map_err(|e| e.to_string())?;
                let bg = Bg::new(alph);
                let mx = match &opts.mxfile {
                    Some(p) => ScoreMatrix::from_file(p, alph)?,
                    None => ScoreMatrix::dna1(alph),
                };
                let ccfg = CalibConfig { seed: opts.seed, ..Default::default() };
                let mut out = Vec::with_capacity(qbatch.n());
                for qi in 0..qbatch.n() {
                    let mut h = build_single_seq_hmm(
                        &qbatch.names[qi],
                        Some(&qbatch.descs[qi]),
                        qbatch.dsq(qi),
                        qbatch.len[qi],
                        alph,
                        &bg,
                        &mx,
                        opts.popen,
                        opts.pextend,
                        opts.w_beta,
                    );
                    if let Some(wl) = opts.w_length { h.max_length = wl; }
                    calibrate_hmm_threads(&mut h, &bg, isa, &ccfg, opts.cpu);
                    out.push(h);
                }
                out
            }
        }
        FileKind::Unknown => {
            return Err(format!(
                "Unrecognized query file format in '{}' (expected HMMER3 HMM, Stockholm, or DNA/RNA FASTA)",
                opts.query_path
            ));
        }
    };

    for h in &mut hmms {
        if let Some(wl) = opts.w_length {
            h.max_length = wl;
        } else if h.max_length <= 0 {
            h.max_length = crate::scoremat::compute_maxl(h, opts.w_beta);
        }
    }

    if let Some(ref hp) = opts.hmmout_path {
        let f = File::create(hp).map_err(|e| format!("Failed to create --hmmout {hp}: {e}"))?;
        let mut bw = BufWriter::new(f);
        for h in &hmms {
            write_hmm_ascii(&mut bw, h).map_err(|e| format!("Failed writing {hp}: {e}"))?;
        }
    }

    Ok(hmms)
}

#[derive(Clone, Copy, Debug)]
struct SegMeta {
    seq_idx: usize,
    strand_idx: u8, // 0 = '+', 1 = '-'
    /// 1-based start position in the strand buffer
    start_1b: usize,
    seg_len: usize,
    sub_step: usize,
    n_sub: usize,
    out_off: usize,
}

#[derive(Clone, Copy, Debug)]
struct CandWin {
    seq_idx: usize,
    strand_idx: u8,
    /// 1-based inclusive window bounds in strand buffer
    w_start: usize,
    w_end: usize,
    /// Best SSV unsigned `xe` byte observed inside this candidate window
    _max_xe: u8,
}

/// Build deterministic scanning segments covering all sequences & active strands.
fn build_segments(
    batch: &SeqBatch,
    strand_offsets: &[[usize; 2]],
    active_strands: &[u8],
    sub_step: usize,
    seg_step: usize,
    seg_ov: usize,
) -> (Vec<SegMeta>, Vec<SsvSegJob>, usize) {
    let mut metas = Vec::new();
    let mut jobs = Vec::new();
    let mut out_off = 0usize;

    for si in 0..batch.n() {
        let l = batch.len[si];
        if l == 0 { continue; }
        for &st in active_strands {
            let base_off = strand_offsets[si][st as usize];
            let mut pos = 0usize; // 0-based within sequence residues
            while pos < l {
                let seg_len = (seg_step + seg_ov).min(l - pos);
                let n_sub = seg_len.div_ceil(sub_step);
                metas.push(SegMeta {
                    seq_idx: si,
                    strand_idx: st,
                    start_1b: pos + 1,
                    seg_len,
                    sub_step,
                    n_sub,
                    out_off,
                });
                jobs.push(SsvSegJob {
                    seq_off: (base_off + 1 + pos) as i64, // points directly to first residue (past sentinel)
                    seg_len: seg_len as i32,
                    sub_step: sub_step as i32,
                    out_off: out_off as i64,
                    n_sub: n_sub as i32,
                    pad: 0,
                });
                out_off += n_sub;
                if pos + seg_len >= l {
                    break;
                }
                pos += seg_step;
            }
        }
    }
    (metas, jobs, out_off)
}

/// Extract and merge candidate windows from sub-window SSV scores for one model.
fn collect_candidate_windows(
    batch: &SeqBatch,
    metas: &[SegMeta],
    sub_xe: &[u8],
    min_xe: u8,
    w_len: usize,
    max_mode: bool,
) -> (Vec<CandWin>, u64) {
    let nseq = batch.n();
    let mut per_ss: Vec<[Vec<(usize, usize, u8)>; 2]> = vec![[Vec::new(), Vec::new()]; nseq];

    for m in metas {
        let l = batch.len[m.seq_idx];
        let v = &mut per_ss[m.seq_idx][m.strand_idx as usize];
        for u in 0..m.n_sub {
            let xe = sub_xe[m.out_off + u];
            if max_mode || xe >= min_xe {
                let s0 = m.start_1b + u * m.sub_step;
                let e0 = (s0 + m.sub_step - 1).min(m.start_1b + m.seg_len - 1).min(l);
                // A hit peaking in [s0..e0] started >= s0 - W and ends <= e0 + 24
                let ps = s0.saturating_sub(w_len).max(1);
                let pe = (e0 + 24).min(l);
                v.push((ps, pe, xe));
            }
        }
    }

    let max_win = (w_len * 6).max(4096);
    let tile_ov = w_len.max(128);
    let mut cands = Vec::new();
    let mut pos_past_ssv = 0u64;

    for si in 0..nseq {
        for st in 0..2u8 {
            let ivs = &mut per_ss[si][st as usize];
            if ivs.is_empty() { continue; }
            ivs.sort_unstable_by_key(|&(s, e, _)| (s, e));
            let mut merged: Vec<(usize, usize, u8)> = Vec::with_capacity(ivs.len());
            for &(s, e, xe) in ivs.iter() {
                if let Some(last) = merged.last_mut() {
                    if s <= last.1 + 32 {
                        if e > last.1 { last.1 = e; }
                        if xe > last.2 { last.2 = xe; }
                        continue;
                    }
                }
                merged.push((s, e, xe));
            }
            for (ms, me, mxe) in merged {
                pos_past_ssv += (me - ms + 1) as u64;
                if me - ms + 1 <= max_win {
                    cands.push(CandWin { seq_idx: si, strand_idx: st, w_start: ms, w_end: me, _max_xe: mxe });
                } else {
                    let mut p = ms;
                    let step = max_win - tile_ov;
                    while p <= me {
                        let q = (p + max_win - 1).min(me);
                        cands.push(CandWin { seq_idx: si, strand_idx: st, w_start: p, w_end: q, _max_xe: mxe });
                        if q >= me { break; }
                        p += step;
                    }
                }
            }
        }
    }

    (cands, pos_past_ssv)
}

struct WorkerScratch {
    env_dsq: Vec<u8>,
    bias_scs: Vec<f32>,
    wls: Vec<usize>,
    valid_indices: Vec<usize>,
    fwd_indices: Vec<usize>,
    vraw_buf: Vec<f32>,
    fwd_pass: Vec<(usize, f32)>,
    envelopes: Vec<(usize, usize)>,
    om_m: Option<FbProfile>,
    om_u: Option<FbProfile>,
    om_sub: Option<FbProfile>,
    vws: VitWorkspace,
    oxf: Omx,
    oxf1: Omx,
    oxb: Omx,
    oxa: Omx,
    dpf2: Vec<[f32; 8]>,
    dd: DomainDef,
    tr: Trace,
    null2: [f32; MAX_KP],
}

impl WorkerScratch {
    fn new(seed: u32) -> Self {
        WorkerScratch {
            env_dsq: Vec::new(),
            bias_scs: Vec::new(),
            wls: Vec::new(),
            valid_indices: Vec::new(),
            fwd_indices: Vec::new(),
            vraw_buf: Vec::new(),
            fwd_pass: Vec::new(),
            envelopes: Vec::new(),
            om_m: None,
            om_u: None,
            om_sub: None,
            vws: VitWorkspace::default(),
            oxf: Omx::default(),
            oxf1: Omx::default(),
            oxb: Omx::default(),
            oxa: Omx::default(),
            dpf2: Vec::new(),
            dd: DomainDef::new(seed),
            tr: Trace::default(),
            null2: [0.0; MAX_KP],
        }
    }

    #[inline]
    fn ensure_profiles(&mut self, om_multi_tpl: &FbProfile, om_uni_tpl: &FbProfile) {
        if self.om_m.is_none() {
            self.om_m = Some(om_multi_tpl.clone());
        }
        if self.om_u.is_none() {
            self.om_u = Some(om_uni_tpl.clone());
        }
    }
}

/// Process a chunk of candidate windows (up to 128 at once!) with ZERO-COPY slicing straight
/// out of `strand_buf`, FULL 16-lane AVX2/AVX-512 `vit_batch` saturation, hoisted scratch buffers,
/// zero mutex overhead, and 2-way AVX2 `forward_parser_pair`.
#[allow(clippy::too_many_arguments)]
fn score_candidate_batch(
    cws: &[CandWin],
    precomp_vraw: Option<&[f32]>,
    batch: &SeqBatch,
    strand_buf: &[u8],
    strand_offsets: &[[usize; 2]],
    hmm: &Hmm,
    msv_prof: &MsvProfile,
    gm_multi: &Profile,
    gm_uni: &Profile,
    om_multi_tpl: &FbProfile,
    om_uni_tpl: &FbProfile,
    vit_prof: &VitProfile,
    bg_tpl: &Bg,
    isa: Isa,
    opts: &NhmmerOpts,
    z_windows: f64,
    w_len: usize,
    ws: &mut WorkerScratch,
    st_out: &mut PipelineStats,
    hits_out: &mut Vec<NhmmerHit>,
) {
    let n = cws.len();
    ws.bias_scs.clear();
    ws.bias_scs.resize(n, 0.0f32);
    ws.wls.clear();
    ws.wls.resize(n, 0usize);
    ws.valid_indices.clear();
    ws.valid_indices.reserve(n);

    // Zero-copy 1-indexed window slice directly into `strand_buf`.
    // Safe because `cw.w_start >= 1` and `cw.w_end <= seq_len` and `strand_buf` holds `SENTINEL`
    // at `base_off` and `base_off + seq_len + 1`. None of vit/bias/fwd/bck/dec inspect index 0 or L+1.
    let win_slice = |cw: &CandWin| -> &'static [u8] {
        let _ = 0; // lifetime tied to `strand_buf` within this function call
        let base_off = strand_offsets[cw.seq_idx][cw.strand_idx as usize];
        let s = &strand_buf[base_off + cw.w_start - 1..base_off + cw.w_end + 2];
        unsafe { std::slice::from_raw_parts(s.as_ptr(), s.len()) }
    };

    for idx in 0..n {
        let cw = &cws[idx];
        let wl = cw.w_end - cw.w_start + 1;
        ws.wls[idx] = wl;
        if wl == 0 { continue; }
        ws.valid_indices.push(idx);
    }

    if ws.valid_indices.is_empty() {
        return;
    }

    let mut bg = bg_tpl.clone();
    let _ = msv_prof;

    // Stage 2+3: Run 16-lane AVX2/AVX-512 batched Viterbi FIRST against fast null1!
    ws.fwd_indices.clear();
    if opts.max_mode {
        for &idx in &ws.valid_indices {
            let wl = ws.wls[idx];
            bg.set_length(wl);
            ws.bias_scs[idx] = bg.null_one(wl);
            st_out.pos_past_bias += wl as u64;
            st_out.pos_past_vit += wl as u64;
            ws.fwd_indices.push(idx);
        }
    } else {
        if precomp_vraw.is_none() {
            let wls_ref = &ws.wls;
            ws.valid_indices.sort_by(|&a, &b| wls_ref[b].cmp(&wls_ref[a]).then_with(|| a.cmp(&b)));
            let targets: Vec<Target> = ws.valid_indices.iter().map(|&idx| {
                let d = win_slice(&cws[idx]);
                Target { dsq: d, l: ws.wls[idx] }
            }).collect();
            ws.vraw_buf.clear();
            ws.vraw_buf.resize(targets.len(), 0.0f32);
            vit_batch(vit_prof, isa, &targets, &mut ws.vraw_buf, &mut ws.vws);
        }
        let vraw_slice: &[f32] = precomp_vraw.unwrap_or(&ws.vraw_buf);
        for (vi, &idx) in ws.valid_indices.iter().enumerate() {
            let wl = ws.wls[idx];
            st_out.pos_past_bias += wl as u64;
            bg.set_length(wl);
            let nullsc = bg.null_one(wl);
            let len_comp = if wl > w_len { ((wl as f64) / (w_len as f64)).ln() } else { 0.0 };
            let vsc_val = if precomp_vraw.is_some() { vraw_slice[idx] } else { vraw_slice[vi] };
            let vbits_raw = ((vsc_val - nullsc) as f64 + 0.005 + len_comp) / CONST_LOG2;
            if gumbel_surv(vbits_raw, hmm.evparam[VMU] as f64, hmm.evparam[VLAMBDA] as f64) > opts.f2 {
                continue;
            }
            let d = win_slice(&cws[idx]);
            let bsc = if opts.nobias {
                nullsc
            } else {
                let f = bg.filter_score_fast(d, wl);
                if f.is_finite() { f } else { bg.filter_score(d, wl) }
            };
            ws.bias_scs[idx] = bsc;
            let vbits = ((vsc_val - bsc) as f64 + len_comp) / CONST_LOG2;
            if gumbel_surv(vbits, hmm.evparam[VMU] as f64, hmm.evparam[VLAMBDA] as f64) <= opts.f2 {
                st_out.pos_past_vit += wl as u64;
                ws.fwd_indices.push(idx);
            }
        }
    }

    if ws.fwd_indices.is_empty() {
        return;
    }

    ws.ensure_profiles(om_multi_tpl, om_uni_tpl);

    // Stage 4: 2-way AVX2 Forward parser on Viterbi survivors (sorted descending by length!)
    {
        let wls_ref = &ws.wls;
        ws.fwd_indices.sort_by(|&a, &b| wls_ref[b].cmp(&wls_ref[a]).then_with(|| a.cmp(&b)));
    }

    ws.fwd_pass.clear();
    let om_m = ws.om_m.as_mut().unwrap();
    let mut fi = 0usize;
    while fi + 1 < ws.fwd_indices.len() {
        let i0 = ws.fwd_indices[fi];
        let i1 = ws.fwd_indices[fi + 1];
        let d0 = win_slice(&cws[i0]);
        let d1 = win_slice(&cws[i1]);
        let (s0, s1) = forward_parser_pair(
            d0, ws.wls[i0],
            d1, ws.wls[i1],
            om_m, &mut ws.oxf, &mut ws.oxf1, &mut ws.dpf2,
        );
        for (idx, fsc) in [(i0, s0), (i1, s1)] {
            let wl = ws.wls[idx];
            if opts.max_mode {
                ws.fwd_pass.push((idx, fsc));
            } else {
                let len_comp = if wl > w_len { ((wl as f64) / (w_len as f64)).ln() } else { 0.0 };
                let fbits = ((fsc - ws.bias_scs[idx]) as f64 + len_comp) / CONST_LOG2;
                let fp = exp_surv(fbits, hmm.evparam[FTAU] as f64, hmm.evparam[FLAMBDA] as f64);
                if fp <= opts.f3 {
                    ws.fwd_pass.push((idx, fsc));
                }
            }
        }
        fi += 2;
    }
    if fi < ws.fwd_indices.len() {
        let idx = ws.fwd_indices[fi];
        let wl = ws.wls[idx];
        om_m.reconfig_length(wl);
        let d = win_slice(&cws[idx]);
        let fsc = forward(false, d, wl, om_m, &mut ws.oxf);
        if opts.max_mode {
            ws.fwd_pass.push((idx, fsc));
        } else {
            let len_comp = if wl > w_len { ((wl as f64) / (w_len as f64)).ln() } else { 0.0 };
            let fbits = ((fsc - ws.bias_scs[idx]) as f64 + len_comp) / CONST_LOG2;
            let fp = exp_surv(fbits, hmm.evparam[FTAU] as f64, hmm.evparam[FLAMBDA] as f64);
            if fp <= opts.f3 {
                ws.fwd_pass.push((idx, fsc));
            }
        }
    }

    // Restore original deterministic candidate order before envelope extraction
    ws.fwd_pass.sort_by_key(|&(idx, _)| idx);

    // Stage 5: Envelope Extraction & Unihit Local Envelope Scoring (configured at L_cfg = W!)
    for fpi in 0..ws.fwd_pass.len() {
        let (idx, _fsc_pair) = ws.fwd_pass[fpi];
        let cw = &cws[idx];
        let wl = ws.wls[idx];
        let d_win = win_slice(cw);
        st_out.pos_past_fwd += wl as u64;

        let om_m = ws.om_m.as_mut().unwrap();
        om_m.reconfig_length(wl);
        let fsc = forward(false, d_win, wl, om_m, &mut ws.oxf);
        let _bsc = backward(false, d_win, wl, om_m, &ws.oxf, &mut ws.oxb);
        ws.dd.grow_to(wl);
        if domain_decoding(om_m, &ws.oxf, &ws.oxb, &mut ws.dd.btot, &mut ws.dd.etot, &mut ws.dd.mocc).is_err() {
            continue;
        }

        let rt1 = 0.25f32;
        let rt2 = 0.50f32;
        ws.envelopes.clear();
        let mut i = 1usize;
        while i <= wl {
            if ws.dd.mocc[i] >= rt1 {
                let s = i;
                let mut mx = ws.dd.mocc[i];
                while i <= wl && ws.dd.mocc[i] >= rt1 {
                    if ws.dd.mocc[i] > mx { mx = ws.dd.mocc[i]; }
                    i += 1;
                }
                let e = i - 1;
                if mx >= rt2 {
                    let nexp = (ws.dd.btot[e] - ws.dd.btot[s - 1]).max(ws.dd.etot[e] - ws.dd.etot[s - 1]);
                    if nexp >= 1.5 {
                        let sq_info = SeqInfo {
                            name: &batch.names[cw.seq_idx],
                            acc: None,
                            desc: Some(&batch.descs[cw.seq_idx]),
                            dsq: d_win,
                            l: wl,
                        };
                        let om_sub = ws.om_sub.get_or_insert_with(|| om_multi_tpl.clone());
                        om_sub.reconfig_length(wl);
                        ws.dd.by_posterior_heuristics(&sq_info, om_sub, gm_multi, &ws.oxf, &ws.oxb);
                        if !ws.dd.dcl.is_empty() {
                            for d in &ws.dd.dcl {
                                let es = (d.ienv as usize).clamp(1, wl);
                                let ee = (d.jenv as usize).clamp(es, wl);
                                ws.envelopes.push((es, ee));
                            }
                            continue;
                        }
                    }
                    ws.envelopes.push((s, e));
                }
            } else {
                i += 1;
            }
        }

        if ws.envelopes.is_empty() {
            bg.set_length(wl);
            let fbits = (fsc - bg.null_one(wl)) as f64 / CONST_LOG2;
            if fbits >= 5.0 {
                ws.envelopes.push((1, wl));
            }
        }

        let l_orig = batch.len[cw.seq_idx] as i64;
        let is_minus = cw.strand_idx == 1;
        let strand_ch = if is_minus { '-' } else { '+' };

        for ei in 0..ws.envelopes.len() {
            let (env_s, env_e) = ws.envelopes[ei];
            let len_e = env_e - env_s + 1;
            if len_e == 0 { continue; }
            ws.env_dsq.clear();
            ws.env_dsq.reserve(len_e + 2);
            ws.env_dsq.push(SENTINEL);
            ws.env_dsq.extend_from_slice(&d_win[env_s..=env_e]);
            ws.env_dsq.push(SENTINEL);

            // Configure unihit profile & null1 at window length L_cfg = max(W, len_e)
            // (Wheeler & Eddy 2013 nhmmer exact scoring!)
            let l_cfg = w_len.max(len_e);
            let om_u = ws.om_u.as_mut().unwrap();
            om_u.reconfig_length(l_cfg);
            let mut bg_e = bg_tpl.clone();
            bg_e.set_length(l_cfg);
            let null_e = bg_e.null_one(len_e);

            let env_fsc = forward(true, &ws.env_dsq, len_e, om_u, &mut ws.oxf);
            let _env_bsc = backward(true, &ws.env_dsq, len_e, om_u, &ws.oxf, &mut ws.oxb);
            if decoding(&*om_u, &ws.oxf, &mut ws.oxb).is_err() {
                continue;
            }

            let _oasc = optimal_accuracy(&*om_u, &ws.oxb, &mut ws.oxa);
            ws.tr.reuse();
            oa_trace(&*om_u, &ws.oxb, &ws.oxa, &mut ws.tr);

            let mut has_m = false;
            let mut pp_sum = 0.0f64;
            let mut pp_cnt = 0usize;
            for z in 0..ws.tr.n() {
                if ws.tr.st[z] == T_M {
                    has_m = true;
                    pp_sum += ws.tr.pp[z] as f64;
                    pp_cnt += 1;
                } else if ws.tr.st[z] == T_I {
                    pp_sum += ws.tr.pp[z] as f64;
                    pp_cnt += 1;
                }
            }
            if !has_m { continue; }
            let acc = if pp_cnt > 0 { (pp_sum / pp_cnt as f64) as f32 } else { 0.0 };

            let dombias_nats = if opts.nonull2 || opts.nobias {
                0.0f32
            } else {
                null2_by_expectation(&*om_u, &mut ws.oxb, &mut ws.null2);
                let mut n2sum = 0.0f64;
                for pos in 1..=len_e {
                    let v = ws.null2[ws.env_dsq[pos] as usize];
                    if v > 0.0 { n2sum += (v as f64).ln(); }
                }
                let domcorr = n2sum as f32;
                // Nucleotide nhmmer composition bias (Wheeler & Eddy 2013): no -8 bit protein omega offset
                flogsum(0.0, domcorr)
            };

            let bitscore = ((env_fsc - null_e - dombias_nats) as f64 / CONST_LOG2) as f32;
            let bias_bits = (dombias_nats as f64 / CONST_LOG2).max(0.0) as f32;
            let pval = exp_surv(bitscore as f64, hmm.evparam[FTAU] as f64, hmm.evparam[FLAMBDA] as f64);
            let eval = z_windows * pval;

            let sq_info = SeqInfo {
                name: &batch.names[cw.seq_idx],
                acc: None,
                desc: Some(&batch.descs[cw.seq_idx]),
                dsq: &ws.env_dsq,
                l: len_e,
            };
            let mut ad = alidisplay_create(&ws.tr, &*om_u, gm_uni, &sq_info);

            let r_env_s = (cw.w_start - 1 + env_s) as i64;
            let r_env_e = (cw.w_start - 1 + env_e) as i64;
            let r_ali_s = (cw.w_start - 1 + env_s - 1) as i64 + ad.sqfrom;
            let r_ali_e = (cw.w_start - 1 + env_s - 1) as i64 + ad.sqto;

            let (envfrom, envto, alifrom, alito) = if is_minus {
                (l_orig - r_env_s + 1, l_orig - r_env_e + 1, l_orig - r_ali_s + 1, l_orig - r_ali_e + 1)
            } else {
                (r_env_s, r_env_e, r_ali_s, r_ali_e)
            };
            ad.sqfrom = alifrom;
            ad.sqto = alito;
            ad.l = l_orig;

            hits_out.push(NhmmerHit {
                seq_idx: cw.seq_idx,
                target_name: batch.names[cw.seq_idx].clone(),
                target_acc: None,
                target_desc: if batch.descs[cw.seq_idx].is_empty() { None } else { Some(batch.descs[cw.seq_idx].clone()) },
                query_name: hmm.name.clone(),
                query_acc: hmm.acc.clone(),
                hmmfrom: ad.hmmfrom,
                hmmto: ad.hmmto,
                m: hmm.m as i32,
                alifrom,
                alito,
                envfrom,
                envto,
                sqlen: l_orig,
                strand: strand_ch,
                score: bitscore,
                bias: bias_bits,
                evalue: eval,
                pvalue: pval,
                acc,
                is_reported: false,
                is_included: false,
                ad: Some(ad),
            });
        }
    }
}

/// Deduplicate overlapping hits on the same `(seq_idx, strand)` (from tiled overlapping windows)
/// keeping the highest-scoring non-overlapping hit deterministically.
fn deduplicate_hits(mut hits: Vec<NhmmerHit>) -> Vec<NhmmerHit> {
    hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.seq_idx.cmp(&b.seq_idx))
            .then_with(|| a.strand.cmp(&b.strand))
            .then_with(|| a.alifrom.cmp(&b.alifrom))
            .then_with(|| a.alito.cmp(&b.alito))
    });
    let mut kept: Vec<NhmmerHit> = Vec::with_capacity(hits.len());
    for h in hits {
        let (a_lo, a_hi) = (h.alifrom.min(h.alito), h.alifrom.max(h.alito));
        let a_len = (a_hi - a_lo + 1).max(1);
        let mut dup = false;
        for k in &kept {
            if k.seq_idx != h.seq_idx || k.strand != h.strand {
                continue;
            }
            let (b_lo, b_hi) = (k.alifrom.min(k.alito), k.alifrom.max(k.alito));
            let ov = a_hi.min(b_hi) - a_lo.max(b_lo) + 1;
            if ov > 0 {
                let min_len = a_len.min((b_hi - b_lo + 1).max(1));
                if ov * 2 >= min_len {
                    dup = true;
                    break;
                }
            }
        }
        if !dup {
            kept.push(h);
        }
    }
    // Final deterministic sort: best E-value / bitscore first
    kept.sort_by(|a, b| {
        a.evalue
            .total_cmp(&b.evalue)
            .then_with(|| b.score.total_cmp(&a.score))
            .then_with(|| a.seq_idx.cmp(&b.seq_idx))
            .then_with(|| a.strand.cmp(&b.strand))
            .then_with(|| a.alifrom.cmp(&b.alifrom))
    });
    kept
}

fn apply_thresholds(hits: &mut Vec<NhmmerHit>, hmm: &Hmm, opts: &NhmmerOpts) {
    let (rep_t, inc_t) = if opts.cut_ga && hmm.has_ga {
        (Some(hmm.cutoff[GA1] as f64), Some(hmm.cutoff[GA1] as f64))
    } else if opts.cut_tc && hmm.has_tc {
        (Some(hmm.cutoff[TC1] as f64), Some(hmm.cutoff[TC1] as f64))
    } else if opts.cut_nc && hmm.has_nc {
        (Some(hmm.cutoff[NC1] as f64), Some(hmm.cutoff[NC1] as f64))
    } else {
        (opts.rep_t, opts.inc_t)
    };

    for h in hits.iter_mut() {
        h.is_reported = match rep_t {
            Some(t) => (h.score as f64) >= t,
            None => h.evalue <= opts.rep_e,
        };
        h.is_included = match inc_t {
            Some(t) => (h.score as f64) >= t,
            None => h.evalue <= opts.inc_e,
        };
    }
    hits.retain(|h| h.is_reported);
}

/// Format an E-value cleanly like HMMER3 (`%9.2g` style: e.g. `1.6e-27`, `0.0012`, `4.2`).
fn fmt_eval_hmmer(e: f64) -> String {
    if e == 0.0 {
        return "0".to_string();
    }
    if e >= 0.01 && e < 100.0 {
        let s = format!("{:.2}", e);
        let t = s.trim_end_matches('0').trim_end_matches('.');
        if t.is_empty() { "0".to_string() } else { t.to_string() }
    } else {
        // 2 significant digits in scientific notation: e.g. 1.6e-27
        let exp = e.abs().log10().floor() as i32;
        let mant = e / 10.0f64.powi(exp);
        let m_round = (mant * 10.0).round() / 10.0;
        let (m_fin, e_fin) = if m_round >= 10.0 { (m_round / 10.0, exp + 1) } else { (m_round, exp) };
        let ms = if (m_fin - m_fin.round()).abs() < 1e-6 {
            format!("{}", m_fin.round() as i64)
        } else {
            format!("{:.1}", m_fin)
        };
        if e_fin < 0 {
            format!("{}e-{:02}", ms, -e_fin)
        } else {
            format!("{}e+{:02}", ms, e_fin)
        }
    }
}

fn write_nhmmer_main_header<W: Write + ?Sized>(w: &mut W, opts: &NhmmerOpts, gpu_info: Option<&str>) -> io::Result<()> {
    writeln!(w, "# nhmmer :: search a DNA model, alignment, or sequence against a DNA database")?;
    writeln!(w, "# HMMER 3.4 (Aug 2023) [nhmmer-fast v0.2.0]; http://hmmer.org/")?;
    writeln!(w, "# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -")?;
    writeln!(w, "# query file:                      {}", opts.query_path)?;
    writeln!(w, "# target sequence database:        {}", opts.target_path)?;
    if let Some(ref p) = opts.ali_out_path {
        writeln!(w, "# MSA of all hits saved to file:   {p}")?;
    }
    if let Some(ref p) = opts.tblout_path {
        writeln!(w, "# hits tabular output:             {p}")?;
    }
    if let Some(ref p) = opts.dfamtblout_path {
        writeln!(w, "# hits output in Dfam format:      {p}")?;
    }
    writeln!(w, "# number of worker threads:        {}", opts.cpu)?;
    if let Some(g) = gpu_info {
        writeln!(w, "# acceleration device:             {g}")?;
    }
    writeln!(w, "# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -")?;
    Ok(())
}

fn write_nhmmer_query_report<W: Write + ?Sized>(
    w: &mut W,
    hmm: &Hmm,
    hits: &[NhmmerHit],
    stats: &PipelineStats,
    opts: &NhmmerOpts,
    elapsed_s: f64,
) -> io::Result<()> {
    let qlabel = if opts.acc { hmm.acc.as_deref().unwrap_or(&hmm.name) } else { &hmm.name };
    writeln!(w)?;
    writeln!(w, "Query:       {}  [M={}]", qlabel, hmm.m)?;
    if let Some(ref a) = hmm.acc { writeln!(w, "Accession:   {a}")?; }
    if let Some(ref d) = hmm.desc { writeln!(w, "Description: {d}")?; }

    writeln!(w, "Scores for complete hits:")?;
    writeln!(w, "    E-value  score  bias  Sequence              start        end  Description")?;
    writeln!(w, "    ------- ------ -----  -------------------- ------ ----------  -----------")?;
    let mut crossed_inc = false;
    for h in hits {
        if !h.is_included && !crossed_inc {
            writeln!(w, "  ------ inclusion threshold ------")?;
            crossed_inc = true;
        }
        let desc = h.target_desc.as_deref().unwrap_or("");
        writeln!(
            w,
            "  {:>9} {:6.1} {:5.1}  {:<20} {:>6} {:>10}  {}",
            fmt_eval_hmmer(h.evalue), h.score, h.bias, h.target_name, h.alifrom, h.alito, desc
        )?;
    }
    if hits.is_empty() {
        writeln!(w)?;
        writeln!(w, "   [No hits detected that satisfy reporting thresholds]")?;
    }

    if !opts.noali && !hits.is_empty() {
        writeln!(w)?;
        writeln!(w, "Annotation for each hit  (and alignments):")?;
        let line_w = if opts.textw == usize::MAX { usize::MAX } else { opts.textw.saturating_sub(30).max(50) };
        for h in hits {
            let desc = h.target_desc.as_deref().unwrap_or("");
            writeln!(w, ">> {}  {}", h.target_name, desc)?;
            writeln!(
                w,
                "    score  bias    Evalue   hmmfrom    hmm to     alifrom    ali to      envfrom    env to       sq len      acc"
            )?;
            writeln!(
                w,
                "   ------ ----- ---------   -------   -------    --------- ---------    --------- ---------    ---------    ----"
            )?;
            let mark = if h.is_included { '!' } else { '?' };
            let h_b = if h.hmmfrom == 1 { '[' } else { '.' };
            let h_e = if h.hmmto == h.m { ']' } else { '.' };
            writeln!(
                w,
                " {} {:6.1} {:5.1} {:>9}   {:>7}   {:>7} {}{} {:>9} {:>9} .. {:>9} {:>9} .. {:>9}    {:.2}",
                mark, h.score, h.bias, fmt_eval_hmmer(h.evalue),
                h.hmmfrom, h.hmmto, h_b, h_e,
                h.alifrom, h.alito, h.envfrom, h.envto, h.sqlen, h.acc
            )?;
            if let Some(ref ad) = h.ad {
                writeln!(w)?;
                writeln!(w, "  Alignment:")?;
                writeln!(w, "  score: {:.1} bits", h.score)?;
                let name_w = ad.hmmname.len().max(ad.sqname.len()).max(6);
                let step = line_w.min(ad.n.max(1));
                let mut pos = 0usize;
                let mut hpos = ad.hmmfrom;
                let mut spos = h.alifrom;
                let sdir: i64 = if h.strand == '-' { -1 } else { 1 };
                let mb = ad.model.as_bytes();
                let mlb = ad.mline.as_bytes();
                let ab = ad.aseq.as_bytes();
                let ppb = ad.ppline.as_deref().map(|s| s.as_bytes());
                while pos < ad.n {
                    let end = (pos + step).min(ad.n);
                    let mut h_res = 0i32;
                    let mut s_res = 0i64;
                    for p in pos..end {
                        if mb[p] != b'.' { h_res += 1; }
                        if ab[p] != b'-' { s_res += 1; }
                    }
                    let h_end = if h_res > 0 { hpos + h_res - 1 } else { hpos };
                    let s_end = if s_res > 0 { spos + sdir * (s_res - 1) } else { spos };
                    writeln!(w, "  {:>name_w$} {:>7} {} {}", ad.hmmname, hpos, &ad.model[pos..end], h_end)?;
                    writeln!(w, "  {:>name_w$} {:>7} {}", "", "", std::str::from_utf8(&mlb[pos..end]).unwrap_or(""))?;
                    writeln!(w, "  {:>name_w$} {:>7} {} {}", ad.sqname, spos, &ad.aseq[pos..end], s_end)?;
                    if let Some(pp) = ppb {
                        writeln!(w, "  {:>name_w$} {:>7} {} PP", "", "", std::str::from_utf8(&pp[pos..end]).unwrap_or(""))?;
                    }
                    writeln!(w)?;
                    hpos += h_res;
                    spos += sdir * s_res;
                    pos = end;
                }
            }
        }
    }

    writeln!(w)?;
    writeln!(w, "Internal pipeline statistics summary:")?;
    writeln!(w, "-------------------------------------")?;
    writeln!(w, "Query model(s):                            1  ({} nodes)", hmm.m)?;
    writeln!(w, "Target sequences:                     {:>6}  ({} residues searched)", stats.nseqs, stats.nres)?;
    let nres_f = stats.nres.max(1) as f64;
    writeln!(w, "Residues passing SSV filter:     {:>11}  ({:.4}); expected ({:.4})", stats.pos_past_ssv, stats.pos_past_ssv as f64 / nres_f, opts.f1)?;
    writeln!(w, "Residues passing bias filter:    {:>11}  ({:.4}); expected ({:.4})", stats.pos_past_bias, stats.pos_past_bias as f64 / nres_f, opts.f1)?;
    writeln!(w, "Residues passing Vit filter:     {:>11}  ({:.4}); expected ({:.4})", stats.pos_past_vit, stats.pos_past_vit as f64 / nres_f, opts.f2)?;
    writeln!(w, "Residues passing Fwd filter:     {:>11}  ({:.4}); expected ({:.5})", stats.pos_past_fwd, stats.pos_past_fwd as f64 / nres_f, opts.f3)?;
    writeln!(w, "Total number of hits:            {:>11}", hits.len())?;
    let mcps = if elapsed_s > 0.0 { (stats.nres as f64 * hmm.m as f64) / (elapsed_s * 1e6) } else { 0.0 };
    writeln!(w, "# Elapsed: {:.3}s  Mc/sec: {:.2}", elapsed_s, mcps)?;
    writeln!(w, "//")?;
    Ok(())
}

fn write_tblout_header<W: Write>(w: &mut W) -> io::Result<()> {
    writeln!(w, "# target name        accession  query name           accession  hmmfrom hmm to alifrom  ali to envfrom  env to  sq len strand   E-value  score  bias  description of target")?;
    writeln!(w, "#------------------- ---------- -------------------- ---------- ------- ------- ------- ------- ------- ------- ------- ------ --------- ------ ----- ---------------------")
}

fn write_tblout_hits<W: Write>(w: &mut W, hits: &[NhmmerHit]) -> io::Result<()> {
    for h in hits {
        let tacc = h.target_acc.as_deref().unwrap_or("-");
        let qacc = h.query_acc.as_deref().unwrap_or("-");
        let desc = h.target_desc.as_deref().unwrap_or("-");
        writeln!(
            w,
            "{:<20} {:<10} {:<20} {:<10} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}    {}   {:>9} {:6.1} {:5.1}  {}",
            h.target_name, tacc, h.query_name, qacc,
            h.hmmfrom, h.hmmto, h.alifrom, h.alito, h.envfrom, h.envto, h.sqlen,
            h.strand, fmt_eval_hmmer(h.evalue), h.score, h.bias, desc
        )?;
    }
    Ok(())
}

fn write_dfamtblout_header<W: Write>(w: &mut W) -> io::Result<()> {
    writeln!(w, "# hit scores")?;
    writeln!(w, "# ----------")?;
    writeln!(w, "#")?;
    writeln!(w, "# target name         acc                  query name             bits   e-value  bias  hmm-st  hmm-en strand  ali-st  ali-en  env-st  env-en  sq-len   description of target")?;
    writeln!(w, "# ------------------- -------------------  -------------------  ------ --------- ----- ------- ------- ------ ------- ------- ------- ------- -------   ---------------------")
}

fn write_dfamtblout_hits<W: Write>(w: &mut W, hits: &[NhmmerHit]) -> io::Result<()> {
    for h in hits {
        let tacc = h.target_acc.as_deref().unwrap_or("-");
        let desc = h.target_desc.as_deref().unwrap_or("-");
        writeln!(
            w,
            "{:<21} {:<20} {:<20} {:6.1} {:>9} {:5.1} {:>7} {:>7}    {}   {:>7} {:>7} {:>7} {:>7} {:>7}   {}",
            h.target_name, tacc, h.query_name, h.score, fmt_eval_hmmer(h.evalue), h.bias,
            h.hmmfrom, h.hmmto, h.strand, h.alifrom, h.alito, h.envfrom, h.envto, h.sqlen, desc
        )?;
    }
    Ok(())
}

fn build_hits_msa(hmm: &Hmm, hits: &[NhmmerHit]) -> Option<Msa> {
    let inc: Vec<&NhmmerHit> = hits.iter().filter(|h| h.is_included && h.ad.is_some()).collect();
    if inc.is_empty() { return None; }
    let m = hmm.m;
    struct HTrace {
        name: String,
        desc: Option<String>,
        mat: Vec<u8>,
        mat_pp: Vec<u8>,
        ins: Vec<Vec<u8>>,
        ins_pp: Vec<Vec<u8>>,
    }
    let mut traces = Vec::with_capacity(inc.len());
    for h in inc {
        let ad = h.ad.as_ref().unwrap();
        let mut mat = vec![b'-'; m + 1];
        let mut mat_pp = vec![b'.'; m + 1];
        let mut ins = vec![Vec::new(); m + 1];
        let mut ins_pp = vec![Vec::new(); m + 1];
        let mb = ad.model.as_bytes();
        let ab = ad.aseq.as_bytes();
        let ppb = ad.ppline.as_deref().map(|s| s.as_bytes());
        let mut k = ad.hmmfrom as usize;
        for idx in 0..ad.n {
            if mb[idx] == b'.' {
                let node = k.saturating_sub(1).min(m);
                ins[node].push(ab[idx].to_ascii_lowercase());
                ins_pp[node].push(ppb.map(|p| p[idx]).unwrap_or(b'.'));
            } else {
                if k >= 1 && k <= m {
                    mat[k] = if ab[idx] == b'-' { b'-' } else { ab[idx].to_ascii_uppercase() };
                    mat_pp[k] = if ab[idx] == b'-' { b'.' } else { ppb.map(|p| p[idx]).unwrap_or(b'.') };
                }
                k += 1;
            }
        }
        traces.push(HTrace {
            name: format!("{}/{}-{}", h.target_name, h.alifrom, h.alito),
            desc: h.target_desc.as_ref().map(|d| format!("[subseq from] {d}")),
            mat,
            mat_pp,
            ins,
            ins_pp,
        });
    }
    let mut max_ins = vec![0usize; m + 1];
    for tr in &traces {
        for k in 0..=m {
            if tr.ins[k].len() > max_ins[k] { max_ins[k] = tr.ins[k].len(); }
        }
    }
    let alen: usize = m + max_ins.iter().sum::<usize>();
    let mut rf = Vec::with_capacity(alen);
    for _ in 0..max_ins[0] { rf.push(b'.'); }
    for k in 1..=m {
        rf.push(b'x');
        for _ in 0..max_ins[k] { rf.push(b'.'); }
    }
    let mut seqs = Vec::with_capacity(traces.len());
    let mut pp_sum = vec![0.0f64; alen];
    let mut pp_cnt = vec![0usize; alen];
    for tr in &traces {
        let mut aseq = Vec::with_capacity(alen);
        let mut pp = Vec::with_capacity(alen);
        let emit_ins = |node: usize, aseq: &mut Vec<u8>, pp: &mut Vec<u8>| {
            let cap = max_ins[node];
            let l = tr.ins[node].len();
            let left = (l + 1) / 2;
            let right = l - left;
            let pad = cap - l;
            aseq.extend_from_slice(&tr.ins[node][..left]);
            for _ in 0..pad { aseq.push(b'.'); }
            aseq.extend_from_slice(&tr.ins[node][left..left + right]);
            pp.extend_from_slice(&tr.ins_pp[node][..left]);
            for _ in 0..pad { pp.push(b'.'); }
            pp.extend_from_slice(&tr.ins_pp[node][left..left + right]);
        };
        emit_ins(0, &mut aseq, &mut pp);
        for k in 1..=m {
            aseq.push(tr.mat[k]);
            pp.push(tr.mat_pp[k]);
            emit_ins(k, &mut aseq, &mut pp);
        }
        for (col, &ch) in pp.iter().enumerate() {
            let v = match ch { b'0'..=b'9' => Some((ch - b'0') as f64 * 0.1), b'*' => Some(0.975), _ => None };
            if let Some(x) = v { pp_sum[col] += x; pp_cnt[col] += 1; }
        }
        seqs.push(MsaSeq { name: tr.name.clone(), acc: None, desc: tr.desc.clone(), weight: 1.0, aseq, pp: Some(pp) });
    }
    let mut pp_cons = vec![b'.'; alen];
    for col in 0..alen {
        if pp_cnt[col] > 0 {
            let v = pp_sum[col] / pp_cnt[col] as f64 + 0.05;
            pp_cons[col] = if v >= 1.0 { b'*' } else { ((v * 10.0).floor() as u8).min(9) + b'0' };
        }
    }
    Some(Msa {
        name: hmm.name.clone(),
        acc: hmm.acc.clone(),
        desc: hmm.desc.clone(),
        alen,
        seqs,
        rf: Some(rf),
        cs: None,
        mm: None,
        pp_cons: Some(pp_cons),
    })
}

pub fn run_nhmmer(args: &[String]) -> Result<(), String> {
    let t_total = Instant::now();
    let Some(opts) = parse_opts(args)? else { return Ok(()); };
    let isa = detect();
    let hmms = load_query_hmms(&opts, isa)?;
    let alph = opts.alph_override.unwrap_or(hmms[0].alph);

    // Optional GPU initialization: NEVER loaded in default --device cpu!
    let gpu: Option<Gpu> = match opts.device {
        DeviceMode::Cpu => None,
        DeviceMode::Gpu => Some(Gpu::load(opts.gpu_dev)?),
        DeviceMode::Auto => Gpu::load(opts.gpu_dev).ok(),
    };
    let gpu_label = gpu.as_ref().map(|g| format!("CUDA {} ({})", g.name, g.lib));

    // Fast parallel FASTA load for uncompressed regular files (falls back to streaming for .gz/stdin)
    let mut all_batches: Vec<SeqBatch> = Vec::new();
    let mut total_nseqs = 0u64;
    let mut total_res_one_strand = 0u64;
    if opts.block_length >= 64 * 1024 * 1024 && opts.target_path != "-" && !opts.target_path.ends_with(".gz") {
        let b = read_all_fast(&opts.target_path, alph, opts.cpu).map_err(|e| e.to_string())?;
        total_nseqs = b.n() as u64;
        total_res_one_strand = b.residues() as u64;
        all_batches.push(b);
    } else {
        let mut reader = FastaReader::open(&opts.target_path, alph).map_err(|e| e.to_string())?;
        let mut batch = SeqBatch::default();
        while reader.read_batch(&mut batch, opts.block_length, usize::MAX).map_err(|e| e.to_string())? {
            total_nseqs += batch.n() as u64;
            total_res_one_strand += batch.residues() as u64;
            all_batches.push(std::mem::take(&mut batch));
        }
    }
    if all_batches.is_empty() {
        return Err(format!("Target sequence database '{}' is empty", opts.target_path));
    }

    let mut active_strands = Vec::new();
    if opts.watson { active_strands.push(0u8); }
    if opts.crick { active_strands.push(1u8); }
    let total_searched_res = total_res_one_strand * active_strands.len() as u64;
    let z_res_total = match opts.z_mb {
        Some(z) => z * 1_000_000.0,
        None => total_searched_res as f64,
    };

    // Prepare per-model profiles (Msv, Vit, Fb multi & uni, Bg)
    let bg_base = Bg::new(alph);
    let mut msv_profs = Vec::with_capacity(hmms.len());
    let mut vit_profs = Vec::with_capacity(hmms.len());
    let mut gm_multis = Vec::with_capacity(hmms.len());
    let mut gm_unis = Vec::with_capacity(hmms.len());
    let mut om_multis = Vec::with_capacity(hmms.len());
    let mut om_unis = Vec::with_capacity(hmms.len());
    let mut bgs = Vec::with_capacity(hmms.len());

    let mut gpu_tables: Vec<u8> = Vec::new();
    let mut gpu_moff: Vec<i64> = Vec::new();
    let mut gpu_mp: Vec<i32> = Vec::new();
    let mut all_fit_gpu = gpu.is_some();

    for h in &hmms {
        let w = h.max_length.max(h.m as i32) as usize;
        let mut bg = bg_base.clone();
        bg.set_filter(h.m, &h.compo);
        let gm_m = Profile::config_mode(h, &bg, w, Mode::MultiLocal);
        let gm_u = Profile::config_mode(h, &bg, w, Mode::UniLocal);
        let mut msv = MsvProfile::new(&gm_m);
        msv.build_tables(isa_width(isa));
        let vit = VitProfile::new(&gm_m);
        let om_m = FbProfile::new(&gm_m);
        let om_u = FbProfile::new(&gm_u);

        if all_fit_gpu {
            let (tab, p) = gpu_ssv_table(&msv);
            if p <= GPU_MAX_P {
                gpu_moff.push(gpu_tables.len() as i64);
                gpu_mp.push(p);
                gpu_tables.extend_from_slice(&tab);
            } else {
                all_fit_gpu = false;
            }
        }
        msv_profs.push(msv);
        vit_profs.push(vit);
        gm_multis.push(gm_m);
        gm_unis.push(gm_u);
        om_multis.push(om_m);
        om_unis.push(om_u);
        bgs.push(bg);
    }

    let use_gpu_ssv = if let Some(ref g) = gpu {
        if all_fit_gpu && !opts.max_mode {
            g.upload_ssv_models(&gpu_tables, &gpu_moff, &gpu_mp, alph.kp())?;
            true
        } else {
            false
        }
    } else {
        false
    };

    // Per-query accumulated hits & stats across all DB blocks
    let mut all_hits: Vec<Vec<NhmmerHit>> = (0..hmms.len()).map(|_| Vec::new()).collect();
    let mut all_stats: Vec<PipelineStats> = (0..hmms.len()).map(|_| PipelineStats {
        nmodels: 1,
        nseqs: total_nseqs,
        nres: total_searched_res,
        ..Default::default()
    }).collect();

    // Process each target block (uploads strand_buf to GPU ONCE across all query HMMs!)
    for blk in &all_batches {
        // Pre-size unified contiguous `strand_buf` and fill Watson + parallel Crick revcomp!
        let mut strand_offsets = vec![[0usize; 2]; blk.n()];
        let mut total_bytes = 0usize;
        for si in 0..blk.n() {
            let sl = blk.len[si] + 2;
            if opts.watson {
                strand_offsets[si][0] = total_bytes;
                total_bytes += sl;
            }
            if opts.crick {
                strand_offsets[si][1] = total_bytes;
                total_bytes += sl;
            }
        }
        // Allocate uninitialized `strand_buf` and populate Watson + Crick in parallel (parallel page faults!)
        let mut strand_buf: Vec<u8> = Vec::with_capacity(total_bytes);
        unsafe { strand_buf.set_len(total_bytes); }
        let sbuf_ptr = strand_buf.as_mut_ptr() as usize;
        let workers_rc = opts.cpu.min(16).max(1);
        std::thread::scope(|sc| {
            for si in 0..blk.n() {
                let src = blk.dsq(si);
                let l = blk.len[si];
                if opts.watson {
                    let dst_off = strand_offsets[si][0];
                    let chunk = (l + 2).div_ceil(workers_rc).max(131072);
                    for c0 in (0..(l + 2)).step_by(chunk) {
                        let c1 = (c0 + chunk).min(l + 2);
                        sc.spawn(move || unsafe {
                            std::ptr::copy_nonoverlapping(src.as_ptr().add(c0), (sbuf_ptr as *mut u8).add(dst_off + c0), c1 - c0);
                        });
                    }
                }
                if opts.crick {
                    let dst_off = strand_offsets[si][1];
                    unsafe {
                        *(sbuf_ptr as *mut u8).add(dst_off) = SENTINEL;
                        *(sbuf_ptr as *mut u8).add(dst_off + l + 1) = SENTINEL;
                    }
                    if l > 0 {
                        let chunk = l.div_ceil(workers_rc).max(131072);
                        for c0 in (0..l).step_by(chunk) {
                            let c1 = (c0 + chunk).min(l);
                            sc.spawn(move || {
                                let dst = sbuf_ptr as *mut u8;
                                unsafe {
                                    for r in c0..c1 {
                                        let b = *src.get_unchecked(l - r);
                                        *dst.add(dst_off + 1 + r) = if (b as usize) < NT_KP { *NT_COMP.get_unchecked(b as usize) } else { 15 };
                                    }
                                }
                            });
                        }
                    }
                }
            }
        });

        if use_gpu_ssv {
            if let Some(ref g) = gpu {
                g.set_seqs(&strand_buf)?;
            }
        }

        // Search every query HMM against this target block.
        // On pure CPU with many query models (e.g. >= 2x cpu), run outer model-parallel so
        // `strand_buf` stays hot in L3 cache and eliminates per-model barrier/spawn overhead!
        let prof_on = std::env::var_os("NHMMER_FAST_PROFILE").is_some();
        let outer_model_par = !use_gpu_ssv && opts.cpu > 1 && hmms.len() >= opts.cpu;
        let run_one_model = |mi: usize, inner_cpu: usize| -> Result<(Vec<NhmmerHit>, PipelineStats), String> {
            let hmm = &hmms[mi];
            let t_m0 = Instant::now();
            let w_len = hmm.max_length.max(hmm.m as i32) as usize;
            let z_windows = (z_res_total / w_len as f64).max(1.0);
            let sub_step = (w_len / 5).clamp(48, 96);
            let seg_step = 16384usize.max(sub_step * 16);
            let seg_ov = w_len.max(hmm.m + 32);

            let (metas, jobs, total_sub) = build_segments(blk, &strand_offsets, &active_strands, sub_step, seg_step, seg_ov);
            let mut sub_xe = vec![128u8; total_sub];

            let f1 = opts.f1.clamp(1e-12, 1.0);
            let min_xe = if opts.max_mode || f1 >= 1.0 {
                128u8
            } else {
                let mmu = hmm.evparam[MMU] as f64;
                let mlam = hmm.evparam[MLAMBDA] as f64;
                let gumbel_q = if f1 < 1e-6 {
                    mmu - f1.ln() / mlam
                } else {
                    mmu - (-((1.0 - f1).ln())).ln() / mlam
                };
                let mut bg_w = bgs[mi].clone();
                bg_w.set_length(w_len);
                let null_bits = bg_w.null_one(w_len) as f64 / CONST_LOG2;
                let raw_thresh_bits = gumbel_q + null_bits;
                msv_profs[mi].ssv_min_xe_u8(raw_thresh_bits, w_len)
            };

            if !opts.max_mode && !jobs.is_empty() {
                if use_gpu_ssv {
                    gpu.as_ref().unwrap().ssv_segments(mi, &jobs, &mut sub_xe)?;
                } else if inner_cpu <= 1 {
                    let msv_r = &msv_profs[mi];
                    for jb in &jobs {
                        let seg_s = jb.seq_off as usize;
                        let seg_slice = &strand_buf[seg_s..seg_s + jb.seg_len as usize];
                        let o0 = jb.out_off as usize;
                        ssv_scan_subwindows(msv_r, isa, seg_slice, jb.sub_step as usize, &mut sub_xe[o0..o0 + jb.n_sub as usize]);
                    }
                } else {
                    let workers = inner_cpu.min(jobs.len()).max(1);
                    let next_j = &AtomicUsize::new(0);
                    let msv_r = &msv_profs[mi];
                    let sbuf_r = &strand_buf;
                    let jobs_r = &jobs;
                    let sub_xe_ptr = sub_xe.as_mut_ptr() as usize;
                    std::thread::scope(|sc| {
                        for _ in 0..workers {
                            sc.spawn(move || {
                                hmmer_fp_init();
                                loop {
                                    let ji = next_j.fetch_add(1, Ordering::Relaxed);
                                    if ji >= jobs_r.len() { break; }
                                    let jb = &jobs_r[ji];
                                    let seg_s = jb.seq_off as usize;
                                    let seg_slice = &sbuf_r[seg_s..seg_s + jb.seg_len as usize];
                                    let out_slice = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (sub_xe_ptr as *mut u8).add(jb.out_off as usize),
                                            jb.n_sub as usize,
                                        )
                                    };
                                    ssv_scan_subwindows(msv_r, isa, seg_slice, jb.sub_step as usize, out_slice);
                                }
                            });
                        }
                    });
                }
            }
            let t_ssv = t_m0.elapsed().as_secs_f64();

            let (mut cands, pos_ssv) = collect_candidate_windows(blk, &metas, &sub_xe, min_xe, w_len, opts.max_mode);
            let mut mstats = PipelineStats::default();
            mstats.pos_past_ssv += pos_ssv;

            // Optional GPU exact int16 warp-cooperative Viterbi pre-filter (bit-exact with CPU!)
            let mut gpu_vraw: Option<Vec<f32>> = None;
            if use_gpu_ssv && !opts.max_mode && !cands.is_empty() {
                let g = gpu.as_ref().unwrap();
                let vp = &vit_profs[mi];
                let kp = alph.kp();
                let mut tr8 = Vec::with_capacity((vp.m + 1) * 8);
                for t in &vp.trans {
                    tr8.extend_from_slice(&[t.bm, t.mm, t.im, t.dm, t.md, t.mi, t.ii, t.dd]);
                }
                let mut em_flat = Vec::with_capacity((vp.m + 1) * kp);
                for row in &vp.em {
                    em_flat.extend_from_slice(&row[..kp]);
                }
                g.upload_vit(vp.m, kp, &tr8, &em_flat, vp.e_loop, vp.e_move)?;

                let mut order: Vec<usize> = (0..cands.len()).collect();
                order.sort_by(|&a, &b| {
                    let la = cands[a].w_end - cands[a].w_start + 1;
                    let lb = cands[b].w_end - cands[b].w_start + 1;
                    lb.cmp(&la).then_with(|| a.cmp(&b))
                });
                let mut vjobs = Vec::with_capacity(order.len());
                let mut mvs = Vec::with_capacity(order.len());
                for &ci in &order {
                    let cw = &cands[ci];
                    let wl = cw.w_end - cw.w_start + 1;
                    let mv = vp.move_w(wl);
                    let seq_off = strand_offsets[cw.seq_idx][cw.strand_idx as usize] + cw.w_start;
                    vjobs.push(VitJob { seq_off: seq_off as i64, len: wl as i32, move_w: mv as i32 });
                    mvs.push(mv);
                }
                let mut xc_out = vec![0i32; vjobs.len()];
                g.run_vit(&vjobs, &mut xc_out)?;

                let mut vraw_orig = vec![f32::NEG_INFINITY; cands.len()];
                for (pos_i, &ci) in order.iter().enumerate() {
                    let xc = xc_out[pos_i];
                    vraw_orig[ci] = if xc == VIT_OVERFLOW {
                        f32::INFINITY
                    } else {
                        vp.finish(xc as i16, mvs[pos_i])
                    };
                }

                let mut bg_chk = bgs[mi].clone();
                let mut surv_cands = Vec::new();
                let mut surv_vraw = Vec::new();
                for (ci, cw) in cands.iter().enumerate() {
                    let wl = cw.w_end - cw.w_start + 1;
                    mstats.pos_past_bias += wl as u64;
                    bg_chk.set_length(wl);
                    let nullsc = bg_chk.null_one(wl);
                    let len_comp = if wl > w_len { ((wl as f64) / (w_len as f64)).ln() } else { 0.0 };
                    let vbits_raw = ((vraw_orig[ci] - nullsc) as f64 + 0.005 + len_comp) / CONST_LOG2;
                    if gumbel_surv(vbits_raw, hmm.evparam[VMU] as f64, hmm.evparam[VLAMBDA] as f64) <= opts.f2 {
                        surv_cands.push(*cw);
                        surv_vraw.push(vraw_orig[ci]);
                    }
                }
                cands = surv_cands;
                gpu_vraw = Some(surv_vraw);
            }

            let mut mhits = Vec::new();
            if !cands.is_empty() {
                const CHUNK_SZ: usize = 128;
                let nbatches = cands.len().div_ceil(CHUNK_SZ);
                if inner_cpu <= 1 || nbatches <= 1 {
                    let mut ws = WorkerScratch::new(opts.seed);
                    for bi in 0..nbatches {
                        let s = bi * CHUNK_SZ;
                        let e = (s + CHUNK_SZ).min(cands.len());
                        let mut lst = PipelineStats::default();
                        score_candidate_batch(
                            &cands[s..e],
                            gpu_vraw.as_deref().map(|v| &v[s..e]),
                            blk,
                            &strand_buf,
                            &strand_offsets,
                            hmm,
                            &msv_profs[mi],
                            &gm_multis[mi],
                            &gm_unis[mi],
                            &om_multis[mi],
                            &om_unis[mi],
                            &vit_profs[mi],
                            &bgs[mi],
                            isa,
                            &opts,
                            z_windows,
                            w_len,
                            &mut ws,
                            &mut lst,
                            &mut mhits,
                        );
                        if gpu_vraw.is_none() { mstats.pos_past_bias += lst.pos_past_bias; }
                        mstats.pos_past_vit += lst.pos_past_vit;
                        mstats.pos_past_fwd += lst.pos_past_fwd;
                    }
                } else {
                    let workers = inner_cpu.min(nbatches).max(1);
                    let next_b = AtomicUsize::new(0);
                    let mut per_batch_hits: Vec<Vec<NhmmerHit>> = (0..nbatches).map(|_| Vec::new()).collect();
                    let mut per_batch_stats: Vec<PipelineStats> = vec![PipelineStats::default(); nbatches];
                    let res_mu = Mutex::new((&mut per_batch_hits, &mut per_batch_stats));
                    let msv_r = &msv_profs[mi];
                    let gm_m_r = &gm_multis[mi];
                    let gm_u_r = &gm_unis[mi];
                    let om_m_r = &om_multis[mi];
                    let om_u_r = &om_unis[mi];
                    let vit_r = &vit_profs[mi];
                    let bg_r = &bgs[mi];
                    let cands_r = &cands;
                    let gpu_vraw_r = gpu_vraw.as_deref();
                    let sbuf_r = &strand_buf;
                    let soff_r = &strand_offsets;
                    std::thread::scope(|sc| {
                        for _ in 0..workers {
                            sc.spawn(|| {
                                hmmer_fp_init();
                                let mut ws = WorkerScratch::new(opts.seed);
                                let mut local_hits = Vec::new();
                                loop {
                                    let bi = next_b.fetch_add(1, Ordering::Relaxed);
                                    if bi >= nbatches { break; }
                                    let s = bi * CHUNK_SZ;
                                    let e = (s + CHUNK_SZ).min(cands_r.len());
                                    local_hits.clear();
                                    let mut lst = PipelineStats::default();
                                    score_candidate_batch(
                                        &cands_r[s..e],
                                        gpu_vraw_r.map(|v| &v[s..e]),
                                        blk,
                                        sbuf_r,
                                        soff_r,
                                        hmm,
                                        msv_r,
                                        gm_m_r,
                                        gm_u_r,
                                        om_m_r,
                                        om_u_r,
                                        vit_r,
                                        bg_r,
                                        isa,
                                        &opts,
                                        z_windows,
                                        w_len,
                                        &mut ws,
                                        &mut lst,
                                        &mut local_hits,
                                    );
                                    let mut g = res_mu.lock().unwrap();
                                    g.0[bi] = std::mem::take(&mut local_hits);
                                    g.1[bi] = lst;
                                }
                            });
                        }
                    });
                    for mut hv in per_batch_hits { mhits.append(&mut hv); }
                    for st in per_batch_stats {
                        if gpu_vraw.is_none() { mstats.pos_past_bias += st.pos_past_bias; }
                        mstats.pos_past_vit += st.pos_past_vit;
                        mstats.pos_past_fwd += st.pos_past_fwd;
                    }
                }
            }
            if prof_on {
                let t_post = t_m0.elapsed().as_secs_f64() - t_ssv;
                eprintln!(
                    "[profile] model={} M={} W={} min_xe={} cands={} ssv={:.3}s post={:.3}s",
                    hmm.name, hmm.m, w_len, min_xe, cands.len(), t_ssv, t_post
                );
            }
            Ok((mhits, mstats))
        };

        if outer_model_par {
            let nmod = hmms.len();
            let next_m = AtomicUsize::new(0);
            let mut per_mod: Vec<Option<Result<(Vec<NhmmerHit>, PipelineStats), String>>> = (0..nmod).map(|_| None).collect();
            let out_mu = Mutex::new(&mut per_mod);
            let workers = opts.cpu.min(nmod).max(1);
            std::thread::scope(|sc| {
                for _ in 0..workers {
                    sc.spawn(|| {
                        hmmer_fp_init();
                        loop {
                            let mi = next_m.fetch_add(1, Ordering::Relaxed);
                            if mi >= nmod { break; }
                            let r = run_one_model(mi, 1);
                            out_mu.lock().unwrap()[mi] = Some(r);
                        }
                    });
                }
            });
            for (mi, item) in per_mod.into_iter().enumerate() {
                let (mut mh, ms) = item.unwrap()?;
                all_hits[mi].append(&mut mh);
                all_stats[mi].pos_past_ssv += ms.pos_past_ssv;
                all_stats[mi].pos_past_bias += ms.pos_past_bias;
                all_stats[mi].pos_past_vit += ms.pos_past_vit;
                all_stats[mi].pos_past_fwd += ms.pos_past_fwd;
            }
        } else {
            for mi in 0..hmms.len() {
                let (mut mh, ms) = run_one_model(mi, opts.cpu)?;
                all_hits[mi].append(&mut mh);
                all_stats[mi].pos_past_ssv += ms.pos_past_ssv;
                all_stats[mi].pos_past_bias += ms.pos_past_bias;
                all_stats[mi].pos_past_vit += ms.pos_past_vit;
                all_stats[mi].pos_past_fwd += ms.pos_past_fwd;
            }
        }
    }

    // Deduplicate, threshold, and write outputs
    let mut main_out: Box<dyn Write> = match opts.out_path {
        Some(ref p) => Box::new(BufWriter::with_capacity(1 << 20, File::create(p).map_err(|e| format!("Failed to create {p}: {e}"))?)),
        None => Box::new(BufWriter::with_capacity(1 << 20, io::stdout())),
    };
    write_nhmmer_main_header(&mut *main_out, &opts, gpu_label.as_deref()).map_err(|e| e.to_string())?;

    let mut tbl_out = match opts.tblout_path {
        Some(ref p) => {
            let mut w = BufWriter::new(File::create(p).map_err(|e| format!("Failed to create {p}: {e}"))?);
            write_tblout_header(&mut w).map_err(|e| e.to_string())?;
            Some(w)
        }
        None => None,
    };
    let mut dfam_out = match opts.dfamtblout_path {
        Some(ref p) => {
            let mut w = BufWriter::new(File::create(p).map_err(|e| format!("Failed to create {p}: {e}"))?);
            write_dfamtblout_header(&mut w).map_err(|e| e.to_string())?;
            Some(w)
        }
        None => None,
    };
    let mut ali_out = match opts.ali_out_path {
        Some(ref p) => Some(BufWriter::new(File::create(p).map_err(|e| format!("Failed to create {p}: {e}"))?)),
        None => None,
    };
    let mut alisc_out = match opts.aliscores_path {
        Some(ref p) => Some(BufWriter::new(File::create(p).map_err(|e| format!("Failed to create {p}: {e}"))?)),
        None => None,
    };

    let elapsed = t_total.elapsed().as_secs_f64();
    for (mi, hmm) in hmms.iter().enumerate() {
        let mut hits = deduplicate_hits(std::mem::take(&mut all_hits[mi]));
        apply_thresholds(&mut hits, hmm, &opts);
        write_nhmmer_query_report(&mut *main_out, hmm, &hits, &all_stats[mi], &opts, elapsed).map_err(|e| e.to_string())?;
        if let Some(ref mut tw) = tbl_out {
            write_tblout_hits(tw, &hits).map_err(|e| e.to_string())?;
        }
        if let Some(ref mut dw) = dfam_out {
            write_dfamtblout_hits(dw, &hits).map_err(|e| e.to_string())?;
        }
        if let Some(ref mut aw) = ali_out {
            if let Some(msa) = build_hits_msa(hmm, &hits) {
                write_stockholm(aw, &msa, Some("nhmmer")).map_err(|e| e.to_string())?;
            }
        }
        if let Some(ref mut sw) = alisc_out {
            for h in &hits {
                if let Some(ref ad) = h.ad {
                    writeln!(sw, "{} {} {}..{} ({}) score={:.1}", h.query_name, h.target_name, h.alifrom, h.alito, h.strand, h.score).ok();
                    if let Some(ref pp) = ad.ppline {
                        writeln!(sw, "{pp}").ok();
                    }
                }
            }
        }
    }

    writeln!(main_out, "[ok]").ok();
    main_out.flush().ok();
    if let Some(mut tw) = tbl_out {
        writeln!(tw, "#\n# Program:         nhmmer\n# Version:         3.4 (nhmmer-fast v0.2.0)\n# [ok]").ok();
        tw.flush().ok();
    }
    if let Some(mut dw) = dfam_out { dw.flush().ok(); }
    if let Some(mut aw) = ali_out { aw.flush().ok(); }
    if let Some(mut sw) = alisc_out { sw.flush().ok(); }
    Ok(())
}
