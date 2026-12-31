//! Clean-room HMMER 3.4 `hmmalign`: align unaligned Protein, DNA, or RNA sequences to a profile HMM
//! using Unihit Local Forward + Backward + Posterior Decoding + Optimal Accuracy (OA) traceback.
//!
//! Pure-CPU multi-threaded SIMD by default (`--device cpu`, 0 MiB VRAM), with optional GPU
//! Forward+Backward offload (`--device gpu` / `--gpu 1` / `--device auto`) guaranteed 100% byte-identical.

use crate::alidisplay::encode_post_prob;
use crate::alphabet::Alphabet;
use crate::bg::Bg;
use crate::cuda::{AlignOaJob, DeviceMode, Gpu};
use crate::decoding::decoding;
use crate::fwdback::{backward, forward, FbProfile, Omx};
use crate::hmm::read_all_hmms;
use crate::msa_io::{read_msas, write_msa, Msa, MsaFormat, MsaSeq};
use crate::optacc::{oa_trace, optimal_accuracy};
use crate::profile::Profile;
use crate::seqio::read_all_fast;
use crate::simd::hmmer_fp_init;
use crate::trace::{Trace, T_C, T_D, T_I, T_M, T_N};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

#[derive(Clone, Debug)]
struct AlignedSeq {
    name: String,
    desc: Option<String>,
    /// N-terminal unaligned flanking residues (lowercase) + pp
    nterm: Vec<u8>,
    nterm_pp: Vec<u8>,
    /// Match column residues/deletes for k = 1..=M
    mat: Vec<u8>,
    mat_pp: Vec<u8>,
    /// Sparse internal insert spans `(node_k, start, len)` sorted strictly ascending by `node_k`
    /// into flat `ins_data` / `ins_pp_data` (eliminates `2 * (M + 1)` Vec allocations per sequence).
    ins_spans: Vec<(u32, u32, u32)>,
    ins_data: Vec<u8>,
    ins_pp_data: Vec<u8>,
    /// C-terminal unaligned flanking residues (lowercase) + pp
    cterm: Vec<u8>,
    cterm_pp: Vec<u8>,
    has_pp: bool,
}

fn trace_to_aligned(
    name: &str,
    desc: &str,
    dsq: &[u8],
    alph: Alphabet,
    m: usize,
    tr: &Trace,
) -> AlignedSeq {
    let mut nterm = Vec::new();
    let mut nterm_pp = Vec::new();
    let mut mat = vec![b'-'; m + 1];
    let mut mat_pp = vec![b'.'; m + 1];
    let mut ins_spans: Vec<(u32, u32, u32)> = Vec::new();
    let mut ins_data: Vec<u8> = Vec::new();
    let mut ins_pp_data: Vec<u8> = Vec::new();
    let mut cterm = Vec::new();
    let mut cterm_pp = Vec::new();

    for z in 0..tr.n() {
        let st = tr.st[z];
        let i = tr.i[z] as usize;
        let k = tr.k[z] as usize;
        match st {
            T_N if i > 0 => {
                nterm.push(alph.sym(dsq[i]).to_ascii_lowercase());
                nterm_pp.push(encode_post_prob(tr.pp[z]));
            }
            T_C if i > 0 => {
                cterm.push(alph.sym(dsq[i]).to_ascii_lowercase());
                cterm_pp.push(encode_post_prob(tr.pp[z]));
            }
            T_M if k >= 1 && k <= m && i > 0 => {
                mat[k] = alph.sym(dsq[i]).to_ascii_uppercase();
                mat_pp[k] = encode_post_prob(tr.pp[z]);
            }
            T_D if k >= 1 && k <= m => {
                mat[k] = b'-';
                mat_pp[k] = b'.';
            }
            T_I if k >= 1 && k < m && i > 0 => {
                let ku = k as u32;
                let off = ins_data.len() as u32;
                ins_data.push(alph.sym(dsq[i]).to_ascii_lowercase());
                ins_pp_data.push(encode_post_prob(tr.pp[z]));
                if let Some(last) = ins_spans.last_mut() {
                    if last.0 == ku {
                        last.2 += 1;
                    } else {
                        ins_spans.push((ku, off, 1));
                    }
                } else {
                    ins_spans.push((ku, off, 1));
                }
            }
            _ => {}
        }
    }

    AlignedSeq {
        name: name.to_string(),
        desc: if desc.is_empty() { None } else { Some(desc.to_string()) },
        nterm,
        nterm_pp,
        mat,
        mat_pp,
        ins_spans,
        ins_data,
        ins_pp_data,
        cterm,
        cterm_pp,
        has_pp: true,
    }
}

fn align_one_cpu(
    name: &str,
    desc: &str,
    dsq: &[u8],
    l: usize,
    alph: Alphabet,
    om: &mut FbProfile,
    oxf: &mut Omx,
    oxb: &mut Omx,
    tr: &mut Trace,
) -> AlignedSeq {
    if l == 0 {
        return AlignedSeq {
            name: name.to_string(),
            desc: if desc.is_empty() { None } else { Some(desc.to_string()) },
            nterm: Vec::new(),
            nterm_pp: Vec::new(),
            mat: vec![b'-'; om.m + 1],
            mat_pp: vec![b'.'; om.m + 1],
            ins_spans: Vec::new(),
            ins_data: Vec::new(),
            ins_pp_data: Vec::new(),
            cterm: Vec::new(),
            cterm_pp: Vec::new(),
            has_pp: true,
        };
    }
    om.reconfig_length(l);
    let _fsc = forward(true, dsq, l, om, oxf);
    let _bsc = backward(true, dsq, l, om, oxf, oxb);
    let _ = decoding(om, oxf, oxb);
    // Reuse `oxf` in-place for OA matrix (dead after `decoding`), saving 33% Omx RAM.
    let _oasc = optimal_accuracy(om, oxb, oxf);
    tr.reuse();
    oa_trace(om, oxb, oxf, tr);
    trace_to_aligned(name, desc, dsq, alph, om.m, tr)
}

#[inline]
fn decode_pp_char(c: u8) -> Option<f64> {
    match c {
        b'0'..=b'9' => Some((c - b'0') as f64 * 0.1),
        b'*' => Some(0.975),
        _ => None,
    }
}

fn mapali_to_aligned(msa: &Msa, alph: Alphabet, m: usize, map: Option<&[i32]>) -> Result<Vec<AlignedSeq>, String> {
    // Map alignment columns to model nodes 1..=m using HMM MAP annotation (or RF / 1..m)
    let mut is_mat = vec![false; msa.alen];
    let mut col_node = vec![0usize; msa.alen];
    if let Some(mp) = map {
        for k in 1..=m {
            let c = mp[k];
            if c >= 1 && (c as usize) <= msa.alen {
                is_mat[c as usize - 1] = true;
                col_node[c as usize - 1] = k;
            }
        }
    } else if let Some(ref rf) = msa.rf {
        let mut node = 0usize;
        for c in 0..msa.alen {
            if rf[c] != b'.' && rf[c] != b'-' && rf[c] != b'_' && rf[c] != b'~' {
                node += 1;
                if node <= m {
                    is_mat[c] = true;
                    col_node[c] = node;
                }
            }
        }
    } else {
        for c in 0..msa.alen.min(m) {
            is_mat[c] = true;
            col_node[c] = c + 1;
        }
    }

    let mut out = Vec::with_capacity(msa.seqs.len());
    for s in &msa.seqs {
        let mut nterm = Vec::new();
        let mut mat = vec![b'-'; m + 1];
        let mut ins_spans: Vec<(u32, u32, u32)> = Vec::new();
        let mut ins_data: Vec<u8> = Vec::new();
        let mut cterm = Vec::new();
        let mut cur_node = 0usize;
        for c in 0..msa.alen {
            let ch = s.aseq[c];
            let is_res = alph.msa_is_residue(ch);
            if is_mat[c] {
                let k = col_node[c];
                cur_node = k;
                mat[k] = if is_res { ch.to_ascii_uppercase() } else { b'-' };
            } else if is_res {
                if cur_node == 0 {
                    nterm.push(ch.to_ascii_lowercase());
                } else if cur_node >= m {
                    cterm.push(ch.to_ascii_lowercase());
                } else {
                    let ku = cur_node as u32;
                    let off = ins_data.len() as u32;
                    ins_data.push(ch.to_ascii_lowercase());
                    if let Some(last) = ins_spans.last_mut() {
                        if last.0 == ku {
                            last.2 += 1;
                        } else {
                            ins_spans.push((ku, off, 1));
                        }
                    } else {
                        ins_spans.push((ku, off, 1));
                    }
                }
            }
        }
        let ins_pp_data = vec![b'.'; ins_data.len()];
        out.push(AlignedSeq {
            name: s.name.clone(),
            desc: s.desc.clone(),
            nterm_pp: vec![b'.'; nterm.len()],
            nterm,
            mat_pp: vec![b'.'; m + 1],
            mat,
            ins_spans,
            ins_data,
            ins_pp_data,
            cterm_pp: vec![b'.'; cterm.len()],
            cterm,
            has_pp: false,
        });
    }
    Ok(out)
}

fn assemble_msa(aligned: &[AlignedSeq], m: usize, trim: bool) -> Msa {
    let max_n = if trim { 0 } else { aligned.iter().map(|a| a.nterm.len()).max().unwrap_or(0) };
    let max_c = if trim { 0 } else { aligned.iter().map(|a| a.cterm.len()).max().unwrap_or(0) };
    let mut max_ins = vec![0usize; m + 1];
    for a in aligned {
        for &(k, _, l) in &a.ins_spans {
            let ku = k as usize;
            let lu = l as usize;
            if lu > max_ins[ku] {
                max_ins[ku] = lu;
            }
        }
    }

    let mut alen = max_n + m + max_c;
    for k in 1..m { alen += max_ins[k]; }

    let mut rf = Vec::with_capacity(alen);
    for _ in 0..max_n { rf.push(b'.'); }
    for k in 1..=m {
        rf.push(b'x');
        if k < m {
            for _ in 0..max_ins[k] { rf.push(b'.'); }
        }
    }
    for _ in 0..max_c { rf.push(b'.'); }

    let mut seqs = Vec::with_capacity(aligned.len());
    let mut pp_sum = vec![0.0f64; alen];
    let mut pp_cnt = vec![0usize; alen];
    let mut any_pp = false;

    for a in aligned {
        let mut aseq = Vec::with_capacity(alen);
        let mut pp = if a.has_pp { Some(Vec::with_capacity(alen)) } else { None };
        if a.has_pp { any_pp = true; }

        // N-terminal: right-justified immediately before node 1
        if max_n > 0 {
            let pad = max_n - a.nterm.len();
            aseq.resize(aseq.len() + pad, b'.');
            aseq.extend_from_slice(&a.nterm);
            if let Some(pv) = pp.as_mut() {
                pv.resize(pv.len() + pad, b'.');
                pv.extend_from_slice(&a.nterm_pp);
            }
        }

        // Match & internal insert columns (linear scan over sorted sparse `ins_spans`)
        let mut sp_i = 0usize;
        let n_sp = a.ins_spans.len();
        for k in 1..=m {
            aseq.push(a.mat[k]);
            if let Some(pv) = pp.as_mut() { pv.push(a.mat_pp[k]); }
            if k < m {
                let cap = max_ins[k];
                let (ins_b, p_b): (&[u8], &[u8]) = if sp_i < n_sp && a.ins_spans[sp_i].0 as usize == k {
                    let (_, off, l) = a.ins_spans[sp_i];
                    sp_i += 1;
                    let s = off as usize;
                    let e = s + l as usize;
                    (&a.ins_data[s..e], &a.ins_pp_data[s..e])
                } else {
                    (&[], &[])
                };
                let l = ins_b.len();
                if l == 0 {
                    if cap > 0 {
                        aseq.resize(aseq.len() + cap, b'.');
                        if let Some(pv) = pp.as_mut() {
                            pv.resize(pv.len() + cap, b'.');
                        }
                    }
                } else {
                    let left = (l + 1) / 2;
                    let right = l - left;
                    let pad = cap - l;
                    aseq.extend_from_slice(&ins_b[..left]);
                    aseq.resize(aseq.len() + pad, b'.');
                    aseq.extend_from_slice(&ins_b[left..left + right]);
                    if let Some(pv) = pp.as_mut() {
                        pv.extend_from_slice(&p_b[..left]);
                        pv.resize(pv.len() + pad, b'.');
                        pv.extend_from_slice(&p_b[left..left + right]);
                    }
                }
            }
        }

        // C-terminal: left-justified immediately after node M
        if max_c > 0 {
            let pad = max_c - a.cterm.len();
            aseq.extend_from_slice(&a.cterm);
            aseq.resize(aseq.len() + pad, b'.');
            if let Some(pv) = pp.as_mut() {
                pv.extend_from_slice(&a.cterm_pp);
                pv.resize(pv.len() + pad, b'.');
            }
        }

        if let Some(pv) = &pp {
            for (col, &ch) in pv.iter().enumerate() {
                if let Some(v) = decode_pp_char(ch) {
                    pp_sum[col] += v;
                    pp_cnt[col] += 1;
                }
            }
        }
        seqs.push(MsaSeq {
            name: a.name.clone(),
            acc: None,
            desc: a.desc.clone(),
            weight: 1.0,
            aseq,
            pp,
        });
    }

    let pp_cons = if any_pp {
        let mut pc = vec![b'.'; alen];
        for col in 0..alen {
            if pp_cnt[col] > 0 {
                let avg = pp_sum[col] / pp_cnt[col] as f64;
                let v = avg + 0.05;
                pc[col] = if v >= 1.0 { b'*' } else { ((v * 10.0).floor() as u8).min(9) + b'0' };
            }
        }
        Some(pc)
    } else {
        None
    };

    Msa {
        name: String::new(),
        acc: None,
        desc: None,
        alen,
        seqs,
        rf: Some(rf),
        cs: None,
        mm: None,
        pp_cons,
    }
}

fn print_help() {
    println!(
"# hmmalign :: align sequences to a profile HMM (nhmmer-fast v0.2.0)
# Clean-room pure-Rust AVX-512/AVX2 SIMD + optional CUDA 13/12 drop-in for HMMER 3.4
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
Usage: hmmalign [-options] <hmmfile> <seqfile>

Basic options:
  -h              : show brief help on version and usage
  -o <f>          : output alignment to file <f>, not stdout
  --mapali <f>    : include alignment in file <f> (same ali that HMM came from)
  --trim          : trim terminal tails of nonaligned residues from alignment
  --amino         : assert <seqfile>, <hmmfile> both protein
  --dna           : assert <seqfile>, <hmmfile> both DNA
  --rna           : assert <seqfile>, <hmmfile> both RNA
  --informat <s>  : assert <seqfile> format (fasta)
  --outformat <s> : output format (Stockholm, Pfam, AFA, A2M, PSIBLAST)  [Stockholm]
  --cpu <n>       : number of parallel CPU workers  [2]
  --device <s>    : cpu|gpu|auto  [cpu]
  --gpu <0|1>     : shortcut for --device cpu|gpu  [0]"
    );
}

pub fn run_hmmalign(args: &[String]) -> Result<(), String> {
    let mut out_path: Option<String> = None;
    let mut mapali_path: Option<String> = None;
    let mut trim = false;
    let mut alph_override: Option<Alphabet> = None;
    let mut outfmt = MsaFormat::Stockholm;
    let mut cpu: usize = 2;
    let mut dev = DeviceMode::Cpu;
    let mut gpu_dev: i32 = 0;
    let mut pos: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |i: &mut usize, flag: &str| -> Result<String, String> {
            *i += 1;
            args.get(*i).cloned().ok_or_else(|| format!("Option {flag} requires an argument"))
        };
        match a {
            "-h" | "--help" => { print_help(); return Ok(()); }
            "-o" => out_path = Some(next(&mut i, a)?),
            "--mapali" => mapali_path = Some(next(&mut i, a)?),
            "--trim" => trim = true,
            "--amino" => alph_override = Some(Alphabet::Amino),
            "--dna" => alph_override = Some(Alphabet::Dna),
            "--rna" => alph_override = Some(Alphabet::Rna),
            "--informat" => {
                let fmt = next(&mut i, a)?;
                if !fmt.eq_ignore_ascii_case("fasta") {
                    return Err(format!("Unsupported --informat '{fmt}' (supported: fasta)"));
                }
            }
            "--outformat" => outfmt = MsaFormat::parse_out(&next(&mut i, a)?)?,
            "--cpu" => {
                let s = next(&mut i, a)?;
                cpu = s.parse::<usize>().map_err(|_| format!("Invalid --cpu '{s}'"))?.max(1);
            }
            "--device" => dev = DeviceMode::parse(&next(&mut i, a)?)?,
            "--gpu" => {
                let s = next(&mut i, a)?;
                match s.as_str() {
                    "0" => dev = DeviceMode::Cpu,
                    "1" => dev = DeviceMode::Gpu,
                    _ => return Err(format!("Invalid --gpu '{s}': expected 0 or 1")),
                }
            }
            "--gpu-device" => {
                let s = next(&mut i, a)?;
                gpu_dev = s.parse::<i32>().map_err(|_| format!("Invalid --gpu-device '{s}'"))?;
            }
            s if s.starts_with('-') && s != "-" => {
                return Err(format!("Unknown hmmalign option: {s}"));
            }
            _ => pos.push(args[i].clone()),
        }
        i += 1;
    }

    if pos.len() != 2 {
        return Err("Usage: hmmalign [-options] <hmmfile> <seqfile>".into());
    }
    let hmm_path = &pos[0];
    let seq_path = &pos[1];

    let hmms = read_all_hmms(hmm_path, false).map_err(|e| e.to_string())?;
    if hmms.len() != 1 {
        return Err(format!("{hmm_path}: hmmalign expects 1 HMM, found {}", hmms.len()));
    }
    let hmm = &hmms[0];
    if let Some(a) = alph_override {
        if a != hmm.alph {
            return Err(format!(
                "Alphabet mismatch: requested {} but HMM '{}' is {}",
                a.hmm_label(), hmm.name, hmm.alph.hmm_label()
            ));
        }
    }
    let alph = hmm.alph;
    let bg = Bg::new(alph);
    let gm = Profile::config_unilocal(hmm, &bg, 400);
    let om = FbProfile::new(&gm);

    let batch = read_all_fast(seq_path, alph, cpu).map_err(|e| e.to_string())?;
    let nseq = batch.n();

    // Optional GPU load (NEVER in default --device cpu!)
    let gpu: Option<Gpu> = match dev {
        DeviceMode::Cpu => None,
        DeviceMode::Gpu => Some(Gpu::load(gpu_dev)?),
        DeviceMode::Auto => Gpu::load(gpu_dev).ok(),
    };

    let mut aligned: Vec<Option<AlignedSeq>> = (0..nseq).map(|_| None).collect();

    // Optional GPU fused Forward+Backward+Posterior+OA+Trace (100% GPU-resident DP, compact trace D2H!)
    if let Some(ref g) = gpu {
        let kp = alph.kp();
        let qn = om.q;
        let rfv_flat: Vec<f32> = om.rfv[..kp * qn].iter().flat_map(|v| v.0).collect();
        let tfv_flat: Vec<f32> = om.tfv.iter().flat_map(|v| v.0).collect();
        let nt8_flat: Vec<f32> = om.post().nt.iter().flat_map(|v| *v).collect();
        let gpu_ok = g.upload_align(om.m, qn, kp, &rfv_flat, &tfv_flat, &nt8_flat, om.xf[0][1], om.xf[0][0]).is_ok()
            && g.set_seqs(&batch.dsq).is_ok();

        if gpu_ok {
            // Sort sequence indices by descending length for zero warp divergence & tight coalesced rows
            let mut order: Vec<usize> = (0..nseq).filter(|&i| batch.len[i] > 0).collect();
            order.sort_by(|&a, &b| batch.len[b].cmp(&batch.len[a]).then_with(|| a.cmp(&b)));

            // Cap per-chunk GPU DP VRAM (~512 MiB or 1/8 of GPU VRAM)
            let vram_budget = (g.total_mem / 8).clamp(256 << 20, 1024 << 20);
            let bytes_per_row_warp = (2 * 3 * qn * 4 + 2 * 6) * 4 * 32; // d_pp + d_oa + d_xpp + d_xoa
            let mut oi = 0usize;
            while oi < order.len() {
                let mut jobs = Vec::new();
                let mut job_ids = Vec::new();
                let mut tr_off = 0usize;
                let mut est_vram = 0usize;
                while oi < order.len() {
                    let si = order[oi];
                    let l = batch.len[si];
                    let tr_cap = l + om.m + 32;
                    let is_warp_start = (jobs.len() & 31) == 0;
                    let add_vram = if is_warp_start { (l + 1) * bytes_per_row_warp } else { 0 };
                    if !jobs.is_empty() && (est_vram + add_vram > vram_budget || jobs.len() >= 2048) {
                        break;
                    }
                    if add_vram > vram_budget {
                        oi += 1;
                        continue; // leave gigantic sequence for CPU
                    }
                    est_vram += add_vram;
                    jobs.push(AlignOaJob {
                        seq_off: batch.off[si] as i64,
                        len: l as i32,
                        tr_cap: tr_cap as i32,
                        tr_off: tr_off as i64,
                    });
                    job_ids.push(si);
                    tr_off += tr_cap;
                    oi += 1;
                }
                if jobs.is_empty() { continue; }
                let mut out_st = vec![0u8; tr_off];
                let mut out_k = vec![0i32; tr_off];
                let mut out_i = vec![0i32; tr_off];
                let mut out_pp = vec![0.0f32; tr_off];
                let mut out_len = vec![0i32; jobs.len()];
                let mut flags = vec![0i32; jobs.len()];
                if g.align_oa(&jobs, &mut out_st, &mut out_k, &mut out_i, &mut out_pp, &mut out_len, &mut flags).is_err() {
                    break;
                }
                for (ji, &si) in job_ids.iter().enumerate() {
                    if flags[ji] != 0 { continue; }
                    let n_tr = out_len[ji] as usize;
                    let t0 = jobs[ji].tr_off as usize;
                    let mut tr = Trace {
                        st: out_st[t0..t0 + n_tr].to_vec(),
                        k: out_k[t0..t0 + n_tr].to_vec(),
                        i: out_i[t0..t0 + n_tr].to_vec(),
                        pp: out_pp[t0..t0 + n_tr].to_vec(),
                        m: om.m,
                        l: batch.len[si],
                        ..Default::default()
                    };
                    tr.reverse();
                    aligned[si] = Some(trace_to_aligned(&batch.names[si], &batch.descs[si], batch.dsq(si), alph, om.m, &tr));
                }
            }
        }
    }

    // Fill all remaining sequences on CPU (100% of sequences in default --device cpu mode!)
    let todo: Vec<usize> = (0..nseq).filter(|&idx| aligned[idx].is_none()).collect();
    if !todo.is_empty() {
        const BATCH: usize = 16;
        let workers = cpu.min(todo.len()).max(1);
        let next_idx = AtomicUsize::new(0);
        let out_mu = Mutex::new(&mut aligned);
        std::thread::scope(|sc| {
            for _ in 0..workers {
                sc.spawn(|| {
                    hmmer_fp_init();
                    let mut om_w = om.clone();
                    let mut oxf = Omx::default();
                    let mut oxb = Omx::default();
                    let mut tr = Trace::default();
                    let mut local: Vec<(usize, AlignedSeq)> = Vec::with_capacity(BATCH);
                    loop {
                        let start = next_idx.fetch_add(BATCH, Ordering::Relaxed);
                        if start >= todo.len() { break; }
                        let end = (start + BATCH).min(todo.len());
                        local.clear();
                        for &si in &todo[start..end] {
                            let al = align_one_cpu(
                                &batch.names[si],
                                &batch.descs[si],
                                batch.dsq(si),
                                batch.len[si],
                                alph,
                                &mut om_w,
                                &mut oxf,
                                &mut oxb,
                                &mut tr,
                            );
                            local.push((si, al));
                        }
                        let mut guard = out_mu.lock().unwrap();
                        for (si, al) in local.drain(..) {
                            guard[si] = Some(al);
                        }
                    }
                });
            }
        });
    }

    let mut all_aligned: Vec<AlignedSeq> = Vec::new();
    if let Some(ref mp) = mapali_path {
        let map_msas = read_msas(mp, MsaFormat::Auto)?;
        if let Some(m0) = map_msas.first() {
            let mut mapped = mapali_to_aligned(m0, alph, hmm.m, hmm.map.as_deref())?;
            all_aligned.append(&mut mapped);
        }
    }
    for item in aligned {
        if let Some(a) = item {
            all_aligned.push(a);
        }
    }

    let msa = assemble_msa(&all_aligned, hmm.m, trim);

    let mut out: Box<dyn Write> = match out_path {
        Some(ref p) => Box::new(BufWriter::with_capacity(1 << 20, File::create(p).map_err(|e| format!("Failed to create {p}: {e}"))?)),
        None => Box::new(BufWriter::with_capacity(1 << 20, io::stdout())),
    };
    write_msa(&mut *out, &msa, outfmt, None).map_err(|e| format!("Failed writing alignment: {e}"))?;
    out.flush().map_err(|e| format!("Failed flushing output: {e}"))?;
    Ok(())
}
