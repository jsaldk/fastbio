//! Multi-threaded CPU SIMD + opt-in dual CUDA 13/12 execution engine for `fimo` and `mast`.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::cli::{DeviceMode, FimoConfig, MastConfig, ToolConfig, MEME_COMPAT_VERSION, VERSION};
use crate::cuda::{CudaBackend, CudaMotifMeta, CudaTile};
use crate::fasta::{parse_fasta_file, Sequence};
use crate::meme::{
    normalize_bg, parse_background_file, parse_meme_file, Alphabet, MemeFile, Motif,
};
use crate::pssm::{
    benjamini_hochberg, combined_pvalue_product, motif_correlation, seq_pvalue_from_pos, Pssm,
};
use crate::simd::{scan_dna_motif_range, scan_prot_motif_range, RawHit};

const CPU_CHUNK_POS: usize = 65_536;
const GPU_TILE_POS: u32 = 512;
const GPU_BATCH_MAX_BYTES: usize = 64 * 1024 * 1024;
const OUT_BUF_CAP: usize = 256 * 1024;

pub fn run(cfg: &ToolConfig) -> Result<(), String> {
    match cfg {
        ToolConfig::Fimo(f) => run_fimo(f),
        ToolConfig::Mast(m) => run_mast(m),
    }
}

fn resolve_background(
    bg_arg: Option<&str>,
    alpha: Alphabet,
    meme: &MemeFile,
) -> Result<Vec<f64>, String> {
    match bg_arg {
        None | Some("--nrdb--") | Some("nrdb") | Some("NRDB") => Ok(alpha.nrdb_background()),
        Some("--uniform--") | Some("uniform") | Some("UNIFORM") => Ok(alpha.uniform_background()),
        Some("motif-file") | Some("--motif--") => {
            if let Some(bg) = &meme.motif_bg {
                Ok(bg.clone())
            } else {
                Ok(alpha.uniform_background())
            }
        }
        Some(path) => parse_background_file(path, alpha),
    }
}

fn maybe_init_cuda(mode: DeviceMode, verbose: bool) -> Result<Option<CudaBackend>, String> {
    match mode {
        DeviceMode::Cpu => Ok(None),
        DeviceMode::Gpu(dev) => {
            let b = CudaBackend::try_load(dev)
                .map_err(|e| format!("GPU requested (--device gpu:{dev}) but failed: {e}"))?;
            if verbose {
                eprintln!(
                    "[fimo-fast] GPU active: {} (CC {}.{}, CU{}, {})",
                    b.device_name, b.cc_major, b.cc_minor, b.toolkit_major, b.lib_path
                );
            }
            Ok(Some(b))
        }
        DeviceMode::Auto => match CudaBackend::try_load(0) {
            Ok(b) => {
                if verbose {
                    eprintln!(
                        "[fimo-fast] --device auto selected GPU: {} (CU{})",
                        b.device_name, b.toolkit_major
                    );
                }
                Ok(Some(b))
            }
            Err(_) => {
                if verbose {
                    eprintln!("[fimo-fast] --device auto falling back to CPU SIMD");
                }
                Ok(None)
            }
        },
    }
}

struct ScanResult {
    hits: Vec<RawHit>,
    best_fwd: Vec<i32>, // [n_seqs * n_motifs] if track_best
    best_rev: Vec<i32>, // [n_seqs * n_motifs] if track_best && scan_rc && sep_strands
}

#[allow(clippy::too_many_arguments)]
fn scan_all_cpu(
    seqs: &[Sequence],
    pssms: &[Pssm],
    alpha: Alphabet,
    scan_rc: bool,
    allow_ambig: bool,
    track_best: bool,
    sep_strands: bool,
    threads: usize,
) -> ScanResult {
    let n_seqs = seqs.len();
    let n_motifs = pssms.len();
    let min_w = pssms.iter().map(|p| p.width).min().unwrap_or(1);

    // Build flat work items: either a single short sequence batch or a position chunk of a long sequence
    #[derive(Clone, Copy)]
    enum WorkItem {
        LongChunk {
            seq_idx: usize,
            pos_begin: usize,
            pos_end: usize,
        },
        SeqRange {
            seq_begin: usize,
            seq_end: usize,
        },
    }

    let mut work: Vec<WorkItem> = Vec::new();
    let mut has_long_chunks = false;
    let mut seq_i = 0usize;
    while seq_i < n_seqs {
        let len = seqs[seq_i].len;
        if len >= CPU_CHUNK_POS {
            has_long_chunks = true;
            let mut pb = 0usize;
            while pb < len {
                let pe = (pb + CPU_CHUNK_POS).min(len);
                work.push(WorkItem::LongChunk {
                    seq_idx: seq_i,
                    pos_begin: pb,
                    pos_end: pe,
                });
                pb = pe;
            }
            seq_i += 1;
        } else {
            let start = seq_i;
            let mut acc_len = 0usize;
            while seq_i < n_seqs && seqs[seq_i].len < CPU_CHUNK_POS {
                acc_len += seqs[seq_i].len;
                seq_i += 1;
                if acc_len >= CPU_CHUNK_POS || (seq_i - start) >= 256 {
                    break;
                }
            }
            work.push(WorkItem::SeqRange {
                seq_begin: start,
                seq_end: seq_i,
            });
        }
    }

    let n_workers = threads.max(1).min(work.len().max(1));
    let next_item = AtomicUsize::new(0);

    let mut worker_hits: Vec<Vec<RawHit>> = (0..n_workers).map(|_| Vec::new()).collect();
    let best_len = if track_best { n_seqs * n_motifs } else { 0 };
    let rev_len = if track_best && scan_rc && sep_strands {
        n_seqs * n_motifs
    } else {
        0
    };
    let worker_best_len = if track_best && has_long_chunks {
        best_len
    } else {
        0
    };
    let worker_rev_len = if rev_len > 0 && has_long_chunks {
        rev_len
    } else {
        0
    };
    let mut worker_bf: Vec<Vec<i32>> = (0..n_workers)
        .map(|_| vec![i32::MIN; worker_best_len])
        .collect();
    let mut worker_br: Vec<Vec<i32>> = (0..n_workers)
        .map(|_| vec![i32::MIN; worker_rev_len])
        .collect();
    let mut worker_seq_bf: Vec<Vec<(usize, Vec<i32>)>> =
        (0..n_workers).map(|_| Vec::new()).collect();
    let mut worker_seq_br: Vec<Vec<(usize, Vec<i32>)>> =
        (0..n_workers).map(|_| Vec::new()).collect();

    std::thread::scope(|s| {
        for (((wh, (wbf, wbr)), wsbf), wsbr) in worker_hits
            .iter_mut()
            .zip(worker_bf.iter_mut().zip(worker_br.iter_mut()))
            .zip(worker_seq_bf.iter_mut())
            .zip(worker_seq_br.iter_mut())
        {
            let work_ref = &work;
            let next_ref = &next_item;
            s.spawn(move || {
                let mut prot_lo: Vec<u8> = Vec::new();
                let mut prot_hi: Vec<u8> = Vec::new();
                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= work_ref.len() {
                        break;
                    }
                    match work_ref[idx] {
                        WorkItem::LongChunk {
                            seq_idx,
                            pos_begin,
                            pos_end,
                        } => {
                            let seq = &seqs[seq_idx];
                            if seq.len < min_w {
                                continue;
                            }
                            if alpha == Alphabet::Dna {
                                for (m, pssm) in pssms.iter().enumerate() {
                                    if seq.len < pssm.width {
                                        continue;
                                    }
                                    let max_p = seq.len - pssm.width + 1;
                                    let pe = pos_end.min(max_p);
                                    if pos_begin >= pe {
                                        continue;
                                    }
                                    let mut bf = if track_best {
                                        wbf[seq_idx * n_motifs + m]
                                    } else {
                                        i32::MIN
                                    };
                                    let mut br = if rev_len > 0 {
                                        wbr[seq_idx * n_motifs + m]
                                    } else {
                                        i32::MIN
                                    };
                                    scan_dna_motif_range(
                                        &seq.encoded,
                                        pos_begin as u32,
                                        pe as u32,
                                        seq_idx as u32,
                                        pssm,
                                        scan_rc,
                                        allow_ambig,
                                        track_best,
                                        sep_strands,
                                        &mut bf,
                                        &mut br,
                                        wh,
                                    );
                                    if track_best {
                                        wbf[seq_idx * n_motifs + m] = bf;
                                    }
                                    if rev_len > 0 {
                                        wbr[seq_idx * n_motifs + m] = br;
                                    }
                                }
                            } else {
                                // Slice local protein split for this chunk + max_w + 64
                                let max_w = pssms.iter().map(|p| p.width).max().unwrap_or(1);
                                let slice_end = (pos_end + max_w + 64).min(seq.encoded.len());
                                let enc_slice = &seq.encoded[pos_begin..slice_end];
                                prot_lo.clear();
                                prot_hi.clear();
                                prot_lo.reserve(enc_slice.len());
                                prot_hi.reserve(enc_slice.len());
                                for &c in enc_slice {
                                    if c < 16 {
                                        prot_lo.push(c);
                                        prot_hi.push(0x80);
                                    } else if c <= 20 {
                                        prot_lo.push(0x80);
                                        prot_hi.push(c - 16);
                                    } else {
                                        prot_lo.push(0x80);
                                        prot_hi.push(0x80);
                                    }
                                }
                                for (m, pssm) in pssms.iter().enumerate() {
                                    if seq.len < pssm.width {
                                        continue;
                                    }
                                    let max_p = seq.len - pssm.width + 1;
                                    let pe = pos_end.min(max_p);
                                    if pos_begin >= pe {
                                        continue;
                                    }
                                    let local_len = (pe - pos_begin) as u32;
                                    let mut bf = if track_best {
                                        wbf[seq_idx * n_motifs + m]
                                    } else {
                                        i32::MIN
                                    };
                                    let before = wh.len();
                                    scan_prot_motif_range(
                                        enc_slice,
                                        &prot_lo,
                                        &prot_hi,
                                        0,
                                        local_len,
                                        seq_idx as u32,
                                        pssm,
                                        allow_ambig,
                                        track_best,
                                        &mut bf,
                                        wh,
                                    );
                                    for h in &mut wh[before..] {
                                        h.pos += pos_begin as u32;
                                    }
                                    if track_best {
                                        wbf[seq_idx * n_motifs + m] = bf;
                                    }
                                }
                            }
                        }
                        WorkItem::SeqRange { seq_begin, seq_end } => {
                            let n_local = seq_end - seq_begin;
                            let mut local_bf = if track_best {
                                vec![i32::MIN; n_local * n_motifs]
                            } else {
                                Vec::new()
                            };
                            let mut local_br = if rev_len > 0 {
                                vec![i32::MIN; n_local * n_motifs]
                            } else {
                                Vec::new()
                            };
                            for seq_idx in seq_begin..seq_end {
                                let seq = &seqs[seq_idx];
                                if seq.len < min_w {
                                    continue;
                                }
                                let lbase = (seq_idx - seq_begin) * n_motifs;
                                if alpha == Alphabet::Dna {
                                    for (m, pssm) in pssms.iter().enumerate() {
                                        if seq.len < pssm.width {
                                            continue;
                                        }
                                        let max_p = (seq.len - pssm.width + 1) as u32;
                                        let mut bf = i32::MIN;
                                        let mut br = i32::MIN;
                                        scan_dna_motif_range(
                                            &seq.encoded,
                                            0,
                                            max_p,
                                            seq_idx as u32,
                                            pssm,
                                            scan_rc,
                                            allow_ambig,
                                            track_best,
                                            sep_strands,
                                            &mut bf,
                                            &mut br,
                                            wh,
                                        );
                                        if track_best {
                                            local_bf[lbase + m] = bf;
                                        }
                                        if rev_len > 0 {
                                            local_br[lbase + m] = br;
                                        }
                                    }
                                } else {
                                    prot_lo.clear();
                                    prot_hi.clear();
                                    prot_lo.reserve(seq.encoded.len());
                                    prot_hi.reserve(seq.encoded.len());
                                    for &c in &seq.encoded {
                                        if c < 16 {
                                            prot_lo.push(c);
                                            prot_hi.push(0x80);
                                        } else if c <= 20 {
                                            prot_lo.push(0x80);
                                            prot_hi.push(c - 16);
                                        } else {
                                            prot_lo.push(0x80);
                                            prot_hi.push(0x80);
                                        }
                                    }
                                    for (m, pssm) in pssms.iter().enumerate() {
                                        if seq.len < pssm.width {
                                            continue;
                                        }
                                        let max_p = (seq.len - pssm.width + 1) as u32;
                                        let mut bf = i32::MIN;
                                        scan_prot_motif_range(
                                            &seq.encoded,
                                            &prot_lo,
                                            &prot_hi,
                                            0,
                                            max_p,
                                            seq_idx as u32,
                                            pssm,
                                            allow_ambig,
                                            track_best,
                                            &mut bf,
                                            wh,
                                        );
                                        if track_best {
                                            local_bf[lbase + m] = bf;
                                        }
                                    }
                                }
                            }
                            if track_best {
                                wsbf.push((seq_begin, local_bf));
                            }
                            if rev_len > 0 {
                                wsbr.push((seq_begin, local_br));
                            }
                        }
                    }
                }
            });
        }
    });

    let total_hits: usize = worker_hits.iter().map(|v| v.len()).sum();
    let mut hits = Vec::with_capacity(total_hits);
    for wh in worker_hits {
        hits.extend(wh);
    }

    let mut best_fwd = vec![i32::MIN; best_len];
    if track_best {
        for wbf in &worker_bf {
            for (dst, &src) in best_fwd.iter_mut().zip(wbf.iter()) {
                if src > *dst {
                    *dst = src;
                }
            }
        }
        for wsbf in worker_seq_bf {
            for (seq_begin, local) in wsbf {
                let off = seq_begin * n_motifs;
                best_fwd[off..off + local.len()].copy_from_slice(&local);
            }
        }
    }
    let mut best_rev = vec![i32::MIN; rev_len];
    if rev_len > 0 {
        for wbr in &worker_br {
            for (dst, &src) in best_rev.iter_mut().zip(wbr.iter()) {
                if src > *dst {
                    *dst = src;
                }
            }
        }
        for wsbr in worker_seq_br {
            for (seq_begin, local) in wsbr {
                let off = seq_begin * n_motifs;
                best_rev[off..off + local.len()].copy_from_slice(&local);
            }
        }
    }

    ScanResult {
        hits,
        best_fwd,
        best_rev,
    }
}

#[allow(clippy::too_many_arguments)]
fn scan_all_gpu(
    cuda: &mut CudaBackend,
    seqs: &[Sequence],
    pssms: &[Pssm],
    alpha: Alphabet,
    scan_rc: bool,
    allow_ambig: bool,
    track_best: bool,
    sep_strands: bool,
) -> Result<ScanResult, String> {
    let n_seqs = seqs.len();
    let n_motifs = pssms.len();
    let alen = alpha.len() as u32;
    let min_w = pssms.iter().map(|p| p.width).min().unwrap_or(1);

    // Pack motif tables
    let mut metas = Vec::with_capacity(n_motifs);
    let mut pssm_fwd = Vec::new();
    let mut pssm_rev = Vec::new();
    for p in pssms {
        let off = pssm_fwd.len() as u32;
        pssm_fwd.extend_from_slice(&p.q_fwd);
        if scan_rc {
            pssm_rev.extend_from_slice(&p.q_rev);
        }
        metas.push(CudaMotifMeta {
            pssm_off: off,
            width: p.width as u32,
            min_score: p.min_scaled_score,
            _pad: 0,
        });
    }
    cuda.upload_motifs(
        alen,
        &metas,
        &pssm_fwd,
        if scan_rc { Some(&pssm_rev) } else { None },
    )?;

    let mut all_hits: Vec<RawHit> = Vec::new();
    let mut best_fwd = if track_best {
        vec![i32::MIN; n_seqs * n_motifs]
    } else {
        Vec::new()
    };
    let mut best_rev = if track_best && scan_rc && sep_strands {
        vec![i32::MIN; n_seqs * n_motifs]
    } else {
        Vec::new()
    };

    // Process sequences in <= 64 MB VRAM batches
    let mut s_start = 0usize;
    let mut seq_concat: Vec<u8> = Vec::new();
    let mut tiles: Vec<CudaTile> = Vec::new();
    let mut batch_hits: Vec<RawHit> = Vec::new();
    let mut batch_bf: Vec<i32> = Vec::new();
    let mut batch_br: Vec<i32> = Vec::new();

    while s_start < n_seqs {
        seq_concat.clear();
        tiles.clear();
        let mut s_end = s_start;
        while s_end < n_seqs {
            let slen = seqs[s_end].len;
            if s_end > s_start && seq_concat.len() + slen + 64 > GPU_BATCH_MAX_BYTES {
                break;
            }
            let local_seq_idx = (s_end - s_start) as u32;
            let seq_off = seq_concat.len() as u32;
            seq_concat.extend_from_slice(&seqs[s_end].encoded[..slen]);
            if slen >= min_w {
                let n_pos = (slen - min_w + 1) as u32;
                let mut t = 0u32;
                while t < n_pos {
                    let tlen = (n_pos - t).min(GPU_TILE_POS);
                    tiles.push(CudaTile {
                        seq_idx: local_seq_idx,
                        seq_off,
                        seq_len: slen as u32,
                        tile_start: t,
                        tile_len: tlen,
                    });
                    t += tlen;
                }
            }
            s_end += 1;
        }
        // Tail padding
        seq_concat.resize(seq_concat.len() + 64, alen as u8);

        let n_batch = s_end - s_start;
        batch_hits.clear();
        if track_best {
            batch_bf.clear();
            batch_bf.resize(n_batch * n_motifs, i32::MIN);
            if scan_rc && sep_strands {
                batch_br.clear();
                batch_br.resize(n_batch * n_motifs, i32::MIN);
            }
        }

        cuda.scan_batch(
            &seq_concat,
            n_batch as u32,
            &tiles,
            scan_rc,
            allow_ambig,
            track_best,
            sep_strands,
            if track_best {
                Some(&mut batch_bf)
            } else {
                None
            },
            if track_best && scan_rc && sep_strands {
                Some(&mut batch_br)
            } else {
                None
            },
            &mut batch_hits,
        )?;

        all_hits.reserve(batch_hits.len());
        for mut h in batch_hits.drain(..) {
            h.seq_idx += s_start as u32;
            all_hits.push(h);
        }
        if track_best {
            let base = s_start * n_motifs;
            best_fwd[base..base + n_batch * n_motifs].copy_from_slice(&batch_bf);
            if scan_rc && sep_strands {
                best_rev[base..base + n_batch * n_motifs].copy_from_slice(&batch_br);
            }
        }
        s_start = s_end;
    }

    Ok(ScanResult {
        hits: all_hits,
        best_fwd,
        best_rev,
    })
}

// ============================ FIMO ============================

#[derive(Clone, Debug)]
struct FimoHit {
    motif_idx: usize,
    seq_idx: usize,
    pos: usize,
    strand: u8,
    score: f64,
    pvalue: f64,
    qvalue: Option<f64>,
}

fn write_fimo_num<W: Write>(w: &mut W, x: f64, sig: usize) -> io::Result<()> {
    if x == 0.0 {
        return w.write_all(b"0");
    }
    let mut buf = [0u8; 64];
    let ax = x.abs();
    if ax < 1e-4 || ax >= 1e6 {
        let prec = sig.saturating_sub(1);
        let mut cur = io::Cursor::new(&mut buf[..]);
        write!(cur, "{x:.prec$e}")?;
        let n = cur.position() as usize;
        let s = &buf[..n];
        if let Some(e_pos) = s.iter().position(|&b| b == b'e') {
            let mut m_end = e_pos;
            while m_end > 0 && s[m_end - 1] == b'0' {
                m_end -= 1;
            }
            if m_end > 0 && s[m_end - 1] == b'.' {
                m_end -= 1;
            }
            w.write_all(&s[..m_end])?;
            let exp_bytes = &s[e_pos + 1..];
            let (neg, digits) = if exp_bytes.first() == Some(&b'-') {
                (true, &exp_bytes[1..])
            } else if exp_bytes.first() == Some(&b'+') {
                (false, &exp_bytes[1..])
            } else {
                (false, exp_bytes)
            };
            let sign = if neg { b'-' } else { b'+' };
            if digits.len() == 1 {
                w.write_all(&[b'e', sign, b'0', digits[0]])
            } else {
                w.write_all(&[b'e', sign])?;
                w.write_all(digits)
            }
        } else {
            w.write_all(s)
        }
    } else {
        let mag = ax.log10().floor() as i32;
        let dec = ((sig as i32) - 1 - mag).max(0) as usize;
        let mut cur = io::Cursor::new(&mut buf[..]);
        write!(cur, "{x:.dec$}")?;
        let n = cur.position() as usize;
        let s = &buf[..n];
        if s.contains(&b'.') {
            let mut end = n;
            while end > 0 && s[end - 1] == b'0' {
                end -= 1;
            }
            if end > 0 && s[end - 1] == b'.' {
                end -= 1;
            }
            w.write_all(&s[..end])
        } else {
            w.write_all(s)
        }
    }
}

fn fill_matched_subseq(sub_buf: &mut Vec<u8>, seq: &Sequence, pos: usize, width: usize, strand: u8) {
    sub_buf.clear();
    let slice = &seq.raw_ascii[pos..pos + width];
    if strand == 0 {
        sub_buf.extend_from_slice(slice);
    } else {
        sub_buf.reserve(width);
        for &b in slice.iter().rev() {
            let c = match b {
                b'A' => b'T',
                b'C' => b'G',
                b'G' => b'C',
                b'T' | b'U' => b'A',
                b'R' => b'Y',
                b'Y' => b'R',
                b'S' => b'S',
                b'W' => b'W',
                b'K' => b'M',
                b'M' => b'K',
                b'B' => b'V',
                b'D' => b'H',
                b'H' => b'D',
                b'V' => b'B',
                _ => b,
            };
            sub_buf.push(c);
        }
    }
}

fn run_fimo(cfg: &FimoConfig) -> Result<(), String> {
    let t0 = Instant::now();
    let verbose = std::env::var("FIMO_FAST_VERBOSE").ok().as_deref() == Some("1");

    // Fail-closed check for --o existing directory BEFORE expensive work
    if !cfg.text && !cfg.clobber && Path::new(&cfg.out_dir).exists() {
        return Err(format!(
            "output directory '{}' already exists (use --oc to overwrite)",
            cfg.out_dir
        ));
    }

    let meme = parse_meme_file(&cfg.motif_file)?;
    let alpha = meme.alphabet;
    let bg = resolve_background(cfg.bgfile.as_deref(), alpha, &meme)?;

    // Filter motifs if --motif specified
    let selected_motifs: Vec<&Motif> = if cfg.motif_ids.is_empty() {
        meme.motifs.iter().collect()
    } else {
        let want: HashSet<&str> = cfg.motif_ids.iter().map(|s| s.as_str()).collect();
        let v: Vec<&Motif> = meme
            .motifs
            .iter()
            .filter(|m| want.contains(m.id.as_str()) || want.contains(m.alt_id.as_str()))
            .collect();
        if v.is_empty() {
            return Err("no motifs matched the requested --motif ID(s)".into());
        }
        v
    };

    let scan_rc = alpha == Alphabet::Dna && !cfg.norc;

    // Build PSSMs with exact DP CDFs
    let pssms: Vec<Pssm> = selected_motifs
        .iter()
        .enumerate()
        .map(|(idx, m)| {
            Pssm::build(
                idx,
                m,
                alpha,
                &bg,
                &bg,
                cfg.motif_pseudo,
                false,
                cfg.thresh,
            )
        })
        .collect();

    let seqs = parse_fasta_file(&cfg.seq_file, alpha, cfg.parse_genomic_coord)?;
    let t_parse = t0.elapsed();

    let mut cuda_opt = maybe_init_cuda(cfg.device, verbose)?;
    let t_scan_start = Instant::now();
    let scan = if let Some(ref mut cuda) = cuda_opt {
        scan_all_gpu(cuda, &seqs, &pssms, alpha, scan_rc, false, false, false)?
    } else {
        scan_all_cpu(
            &seqs,
            &pssms,
            alpha,
            scan_rc,
            false,
            false,
            false,
            cfg.threads,
        )
    };
    let t_scan = t_scan_start.elapsed();

    // Convert raw hits and optionally apply --max-strand
    let mut raw_hits = scan.hits;
    // Canonical sort first so --max-strand tie-breaking and streaming order are 100% deterministic
    raw_hits.sort_unstable_by(|a, b| {
        a.motif_idx
            .cmp(&b.motif_idx)
            .then_with(|| a.seq_idx.cmp(&b.seq_idx))
            .then_with(|| a.pos.cmp(&b.pos))
            .then_with(|| a.strand.cmp(&b.strand))
    });

    if cfg.max_strand && scan_rc {
        let mut dedup: Vec<RawHit> = Vec::with_capacity(raw_hits.len());
        for h in raw_hits {
            if let Some(prev) = dedup.last_mut() {
                if prev.motif_idx == h.motif_idx
                    && prev.seq_idx == h.seq_idx
                    && prev.pos == h.pos
                {
                    // Keep higher score; on exact tie keep '-' (strand 1) to match stock FIMO
                    if h.score >= prev.score {
                        *prev = h;
                    }
                    continue;
                }
            }
            dedup.push(h);
        }
        raw_hits = dedup;
    }

    let compute_qvalues = if cfg.no_qvalue {
        false
    } else if cfg.text {
        cfg.qv_thresh
    } else {
        true
    };

    if cfg.text && !cfg.qv_thresh && !cfg.no_qvalue && cfg.verbosity >= 2 {
        eprintln!("Warning: text mode turns off computation of q-values");
    }

    let mut hits: Vec<FimoHit> = Vec::with_capacity(raw_hits.len());
    for h in raw_hits {
        let m = h.motif_idx as usize;
        let pssm = &pssms[m];
        let pvalue = pssm.pvalue(h.score);
        if !cfg.qv_thresh && pvalue > cfg.thresh {
            continue;
        }
        hits.push(FimoHit {
            motif_idx: m,
            seq_idx: h.seq_idx as usize,
            pos: h.pos as usize,
            strand: h.strand,
            score: pssm.unscaled_score(h.score),
            pvalue,
            qvalue: None,
        });
    }

    if compute_qvalues && !hits.is_empty() {
        let strand_mult: u64 = if scan_rc && !cfg.max_strand { 2 } else { 1 };
        let mut motif_tests = vec![0u64; pssms.len()];
        for (m, pssm) in pssms.iter().enumerate() {
            let mut total = 0u64;
            for seq in &seqs {
                total += seq.count_valid_windows(pssm.width);
            }
            motif_tests[m] = total * strand_mult;
        }

        // Compute per-motif BH q-values
        let mut by_motif: Vec<Vec<usize>> = vec![Vec::new(); pssms.len()];
        for (idx, h) in hits.iter().enumerate() {
            by_motif[h.motif_idx].push(idx);
        }
        for (m, idxs) in by_motif.iter_mut().enumerate() {
            if idxs.is_empty() {
                continue;
            }
            idxs.sort_unstable_by(|&a, &b| {
                hits[a]
                    .pvalue
                    .total_cmp(&hits[b].pvalue)
                    .then_with(|| hits[b].score.total_cmp(&hits[a].score))
                    .then_with(|| hits[a].seq_idx.cmp(&hits[b].seq_idx))
                    .then_with(|| hits[a].pos.cmp(&hits[b].pos))
                    .then_with(|| hits[a].strand.cmp(&hits[b].strand))
            });
            let pvals: Vec<f64> = idxs.iter().map(|&idx| hits[idx].pvalue).collect();
            let qvals = benjamini_hochberg(&pvals, motif_tests[m]);
            for (&idx, q) in idxs.iter().zip(qvals) {
                hits[idx].qvalue = Some(q);
            }
        }
        if cfg.qv_thresh {
            hits.retain(|h| h.qvalue.unwrap_or(1.0) <= cfg.thresh);
        }
    }

    if cfg.text {
        // Already sorted in (motif_idx, seq_idx, pos, strand)
        let stdout = io::stdout();
        let mut w = BufWriter::with_capacity(OUT_BUF_CAP, stdout.lock());
        write_fimo_txt(&mut w, &hits, &pssms, &seqs, cfg.skip_matched_sequence)?;
        w.flush().map_err(|e| format!("stdout flush failed: {e}"))?;
    } else {
        // Sort by p-value asc, score desc, motif_id, seq_name, start, strand; cap at max_stored_scores
        hits.sort_unstable_by(|a, b| {
            a.pvalue
                .total_cmp(&b.pvalue)
                .then_with(|| b.score.total_cmp(&a.score))
                .then_with(|| pssms[a.motif_idx].id.cmp(&pssms[b.motif_idx].id))
                .then_with(|| seqs[a.seq_idx].display_name.cmp(&seqs[b.seq_idx].display_name))
                .then_with(|| a.pos.cmp(&b.pos))
                .then_with(|| a.strand.cmp(&b.strand))
        });
        if hits.len() > cfg.max_stored_scores {
            hits.truncate(cfg.max_stored_scores);
        }

        fs::create_dir_all(&cfg.out_dir)
            .map_err(|e| format!("failed to create output dir '{}': {e}", cfg.out_dir))?;

        let out_path = Path::new(&cfg.out_dir);
        {
            let f = File::create(out_path.join("fimo.txt"))
                .map_err(|e| format!("failed to create fimo.txt: {e}"))?;
            let mut w = BufWriter::with_capacity(OUT_BUF_CAP, f);
            write_fimo_txt(&mut w, &hits, &pssms, &seqs, cfg.skip_matched_sequence)?;
            w.flush().map_err(|e| format!("failed writing fimo.txt: {e}"))?;
        }
        {
            let f = File::create(out_path.join("fimo.tsv"))
                .map_err(|e| format!("failed to create fimo.tsv: {e}"))?;
            let mut w = BufWriter::with_capacity(OUT_BUF_CAP, f);
            write_fimo_tsv(&mut w, &hits, &pssms, &seqs, cfg.skip_matched_sequence)?;
            w.flush().map_err(|e| format!("failed writing fimo.tsv: {e}"))?;
        }
        {
            let f = File::create(out_path.join("fimo.gff"))
                .map_err(|e| format!("failed to create fimo.gff: {e}"))?;
            let mut w = BufWriter::with_capacity(OUT_BUF_CAP, f);
            write_fimo_gff(&mut w, &hits, &pssms, &seqs, alpha, cfg.skip_matched_sequence)?;
            w.flush().map_err(|e| format!("failed writing fimo.gff: {e}"))?;
        }
    }

    if verbose {
        eprintln!(
            "[fimo-fast] fimo done: seqs={} motifs={} hits={} parse={:.3}s scan={:.3}s total={:.3}s",
            seqs.len(),
            pssms.len(),
            hits.len(),
            t_parse.as_secs_f64(),
            t_scan.as_secs_f64(),
            t0.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

fn fmt_fimo_num(x: f64, sig: usize) -> String {
    let mut out = Vec::with_capacity(24);
    let _ = write_fimo_num(&mut out, x, sig);
    String::from_utf8(out).unwrap_or_default()
}

fn write_fimo_txt<W: Write>(
    w: &mut W,
    hits: &[FimoHit],
    pssms: &[Pssm],
    seqs: &[Sequence],
    skip_seq: bool,
) -> Result<(), String> {
    w.write_all(
        b"#pattern name\tsequence name\tstart\tstop\tstrand\tscore\tp-value\tq-value\tmatched sequence\n",
    )
    .map_err(|e| format!("write error: {e}"))?;

    let mut sub_buf: Vec<u8> = Vec::with_capacity(64);
    let map_e = |e: io::Error| format!("write error: {e}");
    for h in hits {
        let pssm = &pssms[h.motif_idx];
        let seq = &seqs[h.seq_idx];
        let start = seq.coord_offset + h.pos + 1;
        let stop = start + pssm.width - 1;
        let strand = if h.strand == 0 { b'+' } else { b'-' };
        w.write_all(pssm.id.as_bytes()).map_err(map_e)?;
        w.write_all(b"\t").map_err(map_e)?;
        w.write_all(seq.display_name.as_bytes()).map_err(map_e)?;
        write!(w, "\t{start}\t{stop}\t{}\t", strand as char).map_err(map_e)?;
        write_fimo_num(w, h.score, 6).map_err(map_e)?;
        w.write_all(b"\t").map_err(map_e)?;
        write_fimo_num(w, h.pvalue, 3).map_err(map_e)?;
        w.write_all(b"\t").map_err(map_e)?;
        if let Some(q) = h.qvalue {
            write_fimo_num(w, q, 3).map_err(map_e)?;
        }
        w.write_all(b"\t").map_err(map_e)?;
        if !skip_seq {
            fill_matched_subseq(&mut sub_buf, seq, h.pos, pssm.width, h.strand);
            w.write_all(&sub_buf).map_err(map_e)?;
        }
        w.write_all(b"\n").map_err(map_e)?;
    }
    Ok(())
}

fn write_fimo_tsv<W: Write>(
    w: &mut W,
    hits: &[FimoHit],
    pssms: &[Pssm],
    seqs: &[Sequence],
    skip_seq: bool,
) -> Result<(), String> {
    w.write_all(
        b"motif_id\tmotif_alt_id\tsequence_name\tstart\tstop\tstrand\tscore\tp-value\tq-value\tmatched_sequence\n",
    )
    .map_err(|e| format!("write error: {e}"))?;

    let mut sub_buf: Vec<u8> = Vec::with_capacity(64);
    let map_e = |e: io::Error| format!("write error: {e}");
    for h in hits {
        let pssm = &pssms[h.motif_idx];
        let seq = &seqs[h.seq_idx];
        let start = seq.coord_offset + h.pos + 1;
        let stop = start + pssm.width - 1;
        let strand = if h.strand == 0 { b'+' } else { b'-' };
        w.write_all(pssm.id.as_bytes()).map_err(map_e)?;
        w.write_all(b"\t").map_err(map_e)?;
        w.write_all(pssm.alt_id.as_bytes()).map_err(map_e)?;
        w.write_all(b"\t").map_err(map_e)?;
        w.write_all(seq.display_name.as_bytes()).map_err(map_e)?;
        write!(w, "\t{start}\t{stop}\t{}\t", strand as char).map_err(map_e)?;
        write_fimo_num(w, h.score, 6).map_err(map_e)?;
        w.write_all(b"\t").map_err(map_e)?;
        write_fimo_num(w, h.pvalue, 3).map_err(map_e)?;
        w.write_all(b"\t").map_err(map_e)?;
        if let Some(q) = h.qvalue {
            write_fimo_num(w, q, 3).map_err(map_e)?;
        }
        w.write_all(b"\t").map_err(map_e)?;
        if !skip_seq {
            fill_matched_subseq(&mut sub_buf, seq, h.pos, pssm.width, h.strand);
            w.write_all(&sub_buf).map_err(map_e)?;
        }
        w.write_all(b"\n").map_err(map_e)?;
    }
    Ok(())
}

fn write_fimo_gff<W: Write>(
    w: &mut W,
    hits: &[FimoHit],
    pssms: &[Pssm],
    seqs: &[Sequence],
    alpha: Alphabet,
    skip_seq: bool,
) -> Result<(), String> {
    writeln!(w, "##gff-version 3").map_err(|e| format!("write error: {e}"))?;
    let mut order: Vec<usize> = (0..hits.len()).collect();
    order.sort_unstable_by(|&a, &b| {
        hits[a]
            .motif_idx
            .cmp(&hits[b].motif_idx)
            .then_with(|| hits[a].seq_idx.cmp(&hits[b].seq_idx))
            .then_with(|| hits[a].pos.cmp(&hits[b].pos))
            .then_with(|| hits[a].strand.cmp(&hits[b].strand))
    });
    let ftype = match alpha {
        Alphabet::Dna => "nucleotide_motif",
        Alphabet::Protein => "protein_motif",
    };
    let mut counter: std::collections::HashMap<(usize, usize), usize> =
        std::collections::HashMap::new();
    for idx in order {
        let h = &hits[idx];
        let pssm = &pssms[h.motif_idx];
        let seq = &seqs[h.seq_idx];
        let start = seq.coord_offset + h.pos + 1;
        let stop = start + pssm.width - 1;
        let strand = if h.strand == 0 { '+' } else { '-' };
        let gff_score = (-10.0 * h.pvalue.max(1e-300).log10()).min(1000.0);
        let cnt = counter.entry((h.motif_idx, h.seq_idx)).or_insert(0);
        *cnt += 1;
        let id = format!("{}-{}-{}", pssm.id, *cnt, seq.display_name);
        let qattr = match h.qvalue {
            Some(q) => format!(";qvalue={}", fmt_fimo_num(q, 3)),
            None => String::new(),
        };
        let sattr = if skip_seq {
            String::new()
        } else {
            format!(
                ";sequence={}",
                seq.matched_subseq(h.pos, pssm.width, h.strand)
            )
        };
        writeln!(
            w,
            "{}\tfimo\t{}\t{}\t{}\t{:.1}\t{}\t.\tName={};ID={};pvalue={}{}{};",
            seq.display_name,
            ftype,
            start,
            stop,
            gff_score,
            strand,
            pssm.id,
            id,
            fmt_fimo_num(h.pvalue, 3),
            qattr,
            sattr
        )
        .map_err(|e| format!("write error: {e}"))?;
    }
    Ok(())
}

// ============================ MAST ============================

#[derive(Clone, Debug)]
struct MastHit {
    motif_idx: usize,
    motif_num_1based: usize,
    pos: usize,
    width: usize,
    strand: u8,
    score_x100: f64,
    pvalue: f64,
    is_weak: bool,
}

#[derive(Clone, Debug)]
struct MastSeqResult {
    seq_idx: usize,
    strand_label: Option<u8>, // Some(0) or Some(1) if -sep on DNA, else None
    evalue: f64,
    combined_p: f64,
    hits: Vec<MastHit>,
}

/// Remove overlapping MAST motif occurrences using Bailey & Gribskov product-of-p-values rule.
/// Uses a BTreeMap keyed by start position (valid because accepted hits are mutually non-overlapping)
/// for O(H log H) worst-case runtime while matching the exact pairwise overlap rule.
fn remove_overlapping_mast_hits(mut cand: Vec<MastHit>, best_only: bool) -> Vec<MastHit> {
    if cand.is_empty() {
        return cand;
    }
    if best_only {
        cand.sort_unstable_by(|a, b| {
            a.pvalue
                .total_cmp(&b.pvalue)
                .then_with(|| b.score_x100.total_cmp(&a.score_x100))
                .then_with(|| a.pos.cmp(&b.pos))
                .then_with(|| a.motif_idx.cmp(&b.motif_idx))
        });
        cand.truncate(1);
        return cand;
    }
    let max_w = cand.iter().map(|h| h.width).max().unwrap_or(1);
    // Sort by motif number ascending, then position ascending, then strand ascending
    cand.sort_unstable_by(|a, b| {
        a.motif_idx
            .cmp(&b.motif_idx)
            .then_with(|| a.pos.cmp(&b.pos))
            .then_with(|| a.strand.cmp(&b.strand))
    });
    let mut accepted: std::collections::BTreeMap<usize, MastHit> =
        std::collections::BTreeMap::new();
    let mut to_remove: Vec<usize> = Vec::with_capacity(8);

    for h in cand {
        let h_start = h.pos;
        let h_end = h.pos + h.width;
        let lo = h_start.saturating_sub(max_w);
        let mut ov_prod = 1.0f64;
        to_remove.clear();
        for (&a_start, a) in accepted.range(lo..h_end) {
            let a_end = a_start + a.width;
            if h_start < a_end && a_start < h_end {
                ov_prod *= a.pvalue;
                to_remove.push(a_start);
            }
        }
        if to_remove.is_empty() {
            accepted.insert(h_start, h);
        } else if h.pvalue < ov_prod {
            for k in &to_remove {
                accepted.remove(k);
            }
            accepted.insert(h_start, h);
        }
    }
    accepted.into_values().collect()
}

fn format_mast_diagram(seq_len: usize, hits: &[MastHit], show_strand: bool) -> String {
    if hits.is_empty() {
        return format!("{seq_len}");
    }
    let mut parts: Vec<String> = Vec::new();
    let mut cur = 0usize;
    for h in hits {
        if h.pos > cur {
            parts.push(format!("{}", h.pos - cur));
        }
        let sgn = if show_strand {
            if h.strand == 0 { "+" } else { "-" }
        } else {
            ""
        };
        if h.is_weak {
            parts.push(format!("<{sgn}{}>", h.motif_num_1based));
        } else {
            parts.push(format!("[{sgn}{}]", h.motif_num_1based));
        }
        cur = h.pos + h.width;
    }
    if seq_len > cur {
        parts.push(format!("{}", seq_len - cur));
    }
    parts.join("-")
}

fn seq_composition_bg(seq: &Sequence, alpha: Alphabet) -> Vec<f64> {
    let alen = alpha.len();
    let mut counts = vec![0.5f64; alen];
    for &c in &seq.encoded[..seq.len] {
        if (c as usize) < alen {
            counts[c as usize] += 1.0;
        }
    }
    normalize_bg(&counts)
}

fn run_mast(cfg: &MastConfig) -> Result<(), String> {
    let t0 = Instant::now();
    let verbose = std::env::var("FIMO_FAST_VERBOSE").ok().as_deref() == Some("1");

    if !cfg.hit_list && !cfg.text && !cfg.notext && !cfg.clobber && Path::new(&cfg.out_dir).exists()
    {
        return Err(format!(
            "output directory '{}' already exists (use -oc to overwrite)",
            cfg.out_dir
        ));
    }

    let meme = parse_meme_file(&cfg.motif_file)?;
    let alpha = meme.alphabet;
    let dp_bg = resolve_background(cfg.bfile.as_deref(), alpha, &meme)?;
    let lo_bg = if cfg.bfile.is_some() {
        dp_bg.clone()
    } else {
        meme.motif_bg.clone().unwrap_or_else(|| dp_bg.clone())
    };

    // Motif filtering (-m, -mi, -mev, -c, -remcorr)
    let mut selected: Vec<&Motif> = if !cfg.motif_ids.is_empty() || !cfg.motif_indices.is_empty() {
        let want_id: HashSet<&str> = cfg.motif_ids.iter().map(|s| s.as_str()).collect();
        let want_idx: HashSet<usize> = cfg.motif_indices.iter().copied().collect();
        meme.motifs
            .iter()
            .filter(|m| {
                want_id.contains(m.id.as_str())
                    || want_id.contains(m.alt_id.as_str())
                    || want_idx.contains(&m.index_1based)
            })
            .collect()
    } else {
        let mut v: Vec<&Motif> = meme.motifs.iter().collect();
        if let Some(mev) = cfg.mev {
            v.retain(|m| m.evalue < mev);
        }
        v
    };
    if let Some(c) = cfg.count {
        selected.truncate(c);
    }
    if cfg.remcorr && selected.len() > 1 {
        let mut kept: Vec<&Motif> = Vec::with_capacity(selected.len());
        for m in selected {
            let corr_high = kept
                .iter()
                .any(|k| motif_correlation(k, m, alpha.len()) > 0.60);
            if !corr_high {
                kept.push(m);
            }
        }
        selected = kept;
    }
    if selected.is_empty() {
        return Err("no motifs remain after filtering".into());
    }

    let scan_rc = alpha == Alphabet::Dna && !cfg.norc;
    let sep_strands = scan_rc && cfg.sep;
    let hit_p_cutoff = if cfg.weak {
        (cfg.mt_thresh * 10.0).min(1.0)
    } else {
        cfg.mt_thresh
    };

    // Build PSSMs for MAST (allow_ambig = true, pseudo = 0.01)
    let pssms: Vec<Pssm> = selected
        .iter()
        .enumerate()
        .map(|(idx, m)| Pssm::build(idx, m, alpha, &lo_bg, &dp_bg, 0.01, true, hit_p_cutoff))
        .collect();

    let seqs = parse_fasta_file(&cfg.seq_file, alpha, false)?;
    let n_seqs = seqs.len();
    let n_motifs = pssms.len();
    let max_motif_w = pssms.iter().map(|p| p.width).max().unwrap_or(1);

    let mut cuda_opt = maybe_init_cuda(cfg.device, verbose)?;
    let t_scan_start = Instant::now();
    let scan = if let Some(ref mut cuda) = cuda_opt {
        scan_all_gpu(
            cuda,
            &seqs,
            &pssms,
            alpha,
            scan_rc,
            true,
            true,
            sep_strands,
        )?
    } else {
        scan_all_cpu(
            &seqs,
            &pssms,
            alpha,
            scan_rc,
            true,
            true,
            sep_strands,
            cfg.threads,
        )
    };
    let t_scan = t_scan_start.elapsed();

    // Group raw hits by seq_idx using flat CSR layout (zero per-sequence Vec allocations)
    let mut seq_counts = vec![0usize; n_seqs + 1];
    for h in &scan.hits {
        seq_counts[h.seq_idx as usize + 1] += 1;
    }
    for i in 0..n_seqs {
        seq_counts[i + 1] += seq_counts[i];
    }
    let mut write_pos = seq_counts[..n_seqs].to_vec();
    let mut grouped_hits: Vec<RawHit> = Vec::with_capacity(scan.hits.len());
    let default_hit = RawHit {
        seq_idx: 0,
        pos: 0,
        motif_idx: 0,
        strand: 0,
        _pad: 0,
        score: 0,
    };
    grouped_hits.resize(scan.hits.len(), default_hit);
    for h in scan.hits {
        let s = h.seq_idx as usize;
        let dst = write_pos[s];
        grouped_hits[dst] = h;
        write_pos[s] = dst + 1;
    }
    drop(write_pos);

    let n_db_seqs = n_seqs.max(cfg.minseqs.unwrap_or(0)) * if sep_strands { 2 } else { 1 };
    let n_db_f = n_db_seqs as f64;

    let mut results: Vec<MastSeqResult> = Vec::new();
    let mut seq_pvals: Vec<f64> = Vec::with_capacity(n_motifs);
    let strand_variants: &[Option<u8>] = if sep_strands {
        &[Some(0), Some(1)]
    } else {
        &[None]
    };

    for s_idx in 0..n_seqs {
        let seq = &seqs[s_idx];
        // MAST skips sequences shorter than any motif
        if seq.len < max_motif_w {
            continue;
        }

        // Optional -comp per-sequence composition CDFs
        let comp_cdfs: Option<Vec<Vec<f64>>> = if cfg.comp {
            let sbg = seq_composition_bg(seq, alpha);
            Some(pssms.iter().map(|p| p.cdf_for_background(&sbg)).collect())
        } else {
            None
        };

        let eval_p = |m: usize, scaled: i32| -> f64 {
            if let Some(ref cdfs) = comp_cdfs {
                let cdf = &cdfs[m];
                if scaled <= 0 {
                    1.0
                } else if (scaled as usize) >= cdf.len() {
                    *cdf.last().unwrap_or(&1e-300)
                } else {
                    cdf[scaled as usize]
                }
            } else {
                pssms[m].pvalue(scaled)
            }
        };

        let seq_hits = &grouped_hits[seq_counts[s_idx]..seq_counts[s_idx + 1]];

        for &sv in strand_variants {
            seq_pvals.clear();
            let strand_mult: u64 = if scan_rc && !sep_strands { 2 } else { 1 };
            for (m, pssm) in pssms.iter().enumerate() {
                let best_sc = match sv {
                    Some(1) => scan.best_rev[s_idx * n_motifs + m],
                    _ => scan.best_fwd[s_idx * n_motifs + m],
                };
                let p_pos = if best_sc == i32::MIN {
                    1.0
                } else {
                    eval_p(m, best_sc)
                };
                let n_pos = ((seq.len - pssm.width + 1) as u64) * strand_mult;
                seq_pvals.push(seq_pvalue_from_pos(p_pos, n_pos));
            }
            let combined_p = combined_pvalue_product(&seq_pvals);
            let evalue = n_db_f * combined_p;
            if !cfg.hit_list && evalue >= cfg.ev_thresh {
                continue;
            }

            // Collect hits for this sequence (and strand variant if -sep)
            let mut cand: Vec<MastHit> = Vec::with_capacity(seq_hits.len().min(64));
            for rh in seq_hits {
                if let Some(want_s) = sv {
                    if rh.strand != want_s {
                        continue;
                    }
                }
                let m = rh.motif_idx as usize;
                let pssm = &pssms[m];
                let p_pos = eval_p(m, rh.score);
                let p_check = if cfg.seqp {
                    let n_pos = ((seq.len - pssm.width + 1) as u64) * strand_mult;
                    seq_pvalue_from_pos(p_pos, n_pos)
                } else {
                    p_pos
                };
                if p_check >= hit_p_cutoff {
                    continue;
                }
                let is_weak = p_check >= cfg.mt_thresh;
                cand.push(MastHit {
                    motif_idx: m,
                    motif_num_1based: pssm.index_1based,
                    pos: rh.pos as usize,
                    width: pssm.width,
                    strand: rh.strand,
                    score_x100: 100.0 * pssm.unscaled_score(rh.score),
                    pvalue: p_pos,
                    is_weak,
                });
            }
            let filtered = remove_overlapping_mast_hits(cand, cfg.best_only);
            results.push(MastSeqResult {
                seq_idx: s_idx,
                strand_label: sv,
                evalue,
                combined_p,
                hits: filtered,
            });
        }
    }

    if cfg.hit_list {
        // MAST -hit_list preserves sequence order (and within sequence, position order)
        let stdout = io::stdout();
        let mut w = BufWriter::with_capacity(OUT_BUF_CAP, stdout.lock());
        let db_disp = cfg.df_name.as_deref().unwrap_or(&cfg.seq_file);
        writeln!(w, "# All non-overlapping hits in all sequences from \"{db_disp}\".")
            .map_err(|e| format!("write error: {e}"))?;
        writeln!(
            w,
            "# sequence_name motif hit_start hit_end score hit_p-value"
        )
        .map_err(|e| format!("write error: {e}"))?;
        let map_e = |e: io::Error| format!("write error: {e}");
        for r in &results {
            let seq = &seqs[r.seq_idx];
            for h in &r.hits {
                if h.is_weak {
                    continue;
                }
                if alpha == Alphabet::Dna {
                    let sgn = if h.strand == 0 { '+' } else { '-' };
                    writeln!(
                        w,
                        "{} {}{} {} {} {:8.2} {:.2e}",
                        seq.name,
                        sgn,
                        h.motif_num_1based,
                        h.pos + 1,
                        h.pos + h.width,
                        h.score_x100,
                        h.pvalue
                    )
                    .map_err(map_e)?;
                } else {
                    writeln!(
                        w,
                        "{} {} {} {} {:8.2} {:.2e}",
                        seq.name,
                        h.motif_num_1based,
                        h.pos + 1,
                        h.pos + h.width,
                        h.score_x100,
                        h.pvalue
                    )
                    .map_err(map_e)?;
                }
            }
        }
        writeln!(w, "# {}", cfg.raw_cmdline).map_err(|e| format!("write error: {e}"))?;
        w.flush().map_err(|e| format!("stdout flush failed: {e}"))?;
    } else if !cfg.notext {
        // Sort results by E-value ascending, then deterministic tie-breakers
        results.sort_unstable_by(|a, b| {
            a.evalue
                .total_cmp(&b.evalue)
                .then_with(|| a.combined_p.total_cmp(&b.combined_p))
                .then_with(|| seqs[a.seq_idx].name.cmp(&seqs[b.seq_idx].name))
                .then_with(|| a.strand_label.cmp(&b.strand_label))
        });

        if cfg.text {
            let stdout = io::stdout();
            let mut w = BufWriter::with_capacity(OUT_BUF_CAP, stdout.lock());
            write_mast_txt(
                &mut w,
                cfg,
                alpha,
                &dp_bg,
                &selected,
                &pssms,
                &seqs,
                &results,
                scan_rc,
                sep_strands,
            )?;
            w.flush().map_err(|e| format!("stdout flush failed: {e}"))?;
        } else {
            fs::create_dir_all(&cfg.out_dir)
                .map_err(|e| format!("failed to create output dir '{}': {e}", cfg.out_dir))?;
            let f = File::create(Path::new(&cfg.out_dir).join("mast.txt"))
                .map_err(|e| format!("failed to create mast.txt: {e}"))?;
            let mut w = BufWriter::with_capacity(OUT_BUF_CAP, f);
            write_mast_txt(
                &mut w,
                cfg,
                alpha,
                &dp_bg,
                &selected,
                &pssms,
                &seqs,
                &results,
                scan_rc,
                sep_strands,
            )?;
            w.flush()
                .map_err(|e| format!("failed writing mast.txt: {e}"))?;
        }
    }

    if verbose {
        eprintln!(
            "[fimo-fast] mast done: seqs={} motifs={} matched_seqs={} scan={:.3}s total={:.3}s",
            seqs.len(),
            pssms.len(),
            results.len(),
            t_scan.as_secs_f64(),
            t0.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_mast_txt<W: Write>(
    w: &mut W,
    cfg: &MastConfig,
    alpha: Alphabet,
    dp_bg: &[f64],
    motifs: &[&Motif],
    pssms: &[Pssm],
    seqs: &[Sequence],
    results: &[MastSeqResult],
    scan_rc: bool,
    sep_strands: bool,
) -> Result<(), String> {
    let stars = "*".repeat(80);
    let total_res: usize = seqs.iter().map(|s| s.len).sum();
    let db_name = cfg
        .df_name
        .as_deref()
        .or_else(|| Path::new(&cfg.seq_file).file_name().and_then(|s| s.to_str()))
        .unwrap_or(&cfg.seq_file);
    let mv_name = cfg
        .mv_name
        .as_deref()
        .or_else(|| {
            Path::new(&cfg.motif_file)
                .file_name()
                .and_then(|s| s.to_str())
        })
        .unwrap_or(&cfg.motif_file);

    writeln!(w, "{stars}").map_err(|e| format!("write error: {e}"))?;
    writeln!(w, "MAST - Motif Alignment and Search Tool (fimo-fast {VERSION})").map_err(|e| format!("write error: {e}"))?;
    writeln!(w, "{stars}").map_err(|e| format!("write error: {e}"))?;
    writeln!(w, "\tMAST version {MEME_COMPAT_VERSION} compatible (fimo-fast {VERSION})").map_err(|e| format!("write error: {e}"))?;
    writeln!(w, "{stars}\n").map_err(|e| format!("write error: {e}"))?;

    writeln!(w, "{stars}").map_err(|e| format!("write error: {e}"))?;
    writeln!(w, "DATABASE AND MOTIFS").map_err(|e| format!("write error: {e}"))?;
    writeln!(w, "{stars}").map_err(|e| format!("write error: {e}"))?;
    writeln!(w, "\tDATABASE {db_name} ({})", alpha.name()).map_err(|e| format!("write error: {e}"))?;
    writeln!(
        w,
        "\tDatabase contains {} sequences, {} residues\n",
        seqs.len(),
        total_res
    )
    .map_err(|e| format!("write error: {e}"))?;
    if alpha == Alphabet::Dna {
        if !scan_rc {
            writeln!(w, "\tScores for positive strand only.\n")
                .map_err(|e| format!("write error: {e}"))?;
        } else if sep_strands {
            writeln!(w, "\tScores for positive and reverse complement strands are separate.\n")
                .map_err(|e| format!("write error: {e}"))?;
        } else {
            writeln!(w, "\tScores for positive and reverse complement strands are combined.\n")
                .map_err(|e| format!("write error: {e}"))?;
        }
    }
    writeln!(w, "\tMOTIFS {mv_name} ({})", alpha.name()).map_err(|e| format!("write error: {e}"))?;
    writeln!(w, "\tMOTIF WIDTH BEST POSSIBLE MATCH").map_err(|e| format!("write error: {e}"))?;
    writeln!(w, "\t----- ----- -------------------").map_err(|e| format!("write error: {e}"))?;
    for p in pssms {
        writeln!(w, "\t{:>3}   {:>3}   {}", p.index_1based, p.width, p.consensus)
            .map_err(|e| format!("write error: {e}"))?;
    }

    if motifs.len() > 1 {
        writeln!(w, "\n\tPAIRWISE MOTIF CORRELATIONS:").map_err(|e| format!("write error: {e}"))?;
        let mut any_high = false;
        for i in 1..motifs.len() {
            for j in 0..i {
                let r = motif_correlation(motifs[i], motifs[j], alpha.len());
                if r > 0.60 {
                    any_high = true;
                }
            }
        }
        if !any_high {
            writeln!(w, "\tNo overly similar pairs (correlation > 0.60) found.")
                .map_err(|e| format!("write error: {e}"))?;
        } else {
            writeln!(w, "\tOne or more motif pairs have correlation > 0.60.")
                .map_err(|e| format!("write error: {e}"))?;
        }
    }

    writeln!(w, "\n\tRandom model letter frequencies:").map_err(|e| format!("write error: {e}"))?;
    write!(w, "\t").map_err(|e| format!("write error: {e}"))?;
    for (idx, (&ch, &f)) in alpha.letters().iter().zip(dp_bg.iter()).enumerate() {
        write!(w, "{} {:.3} ", ch as char, f).map_err(|e| format!("write error: {e}"))?;
        if (idx + 1) % 10 == 0 && idx + 1 < dp_bg.len() {
            write!(w, "\n\t").map_err(|e| format!("write error: {e}"))?;
        }
    }
    writeln!(w, "\n{stars}\n").map_err(|e| format!("write error: {e}"))?;

    // SECTION I
    writeln!(w, "{stars}").map_err(|e| format!("write error: {e}"))?;
    writeln!(w, "SECTION I: HIGH-SCORING SEQUENCES").map_err(|e| format!("write error: {e}"))?;
    writeln!(w, "{stars}").map_err(|e| format!("write error: {e}"))?;
    writeln!(
        w,
        "\t- Each of the following {} sequences has E-value less than {}.\n{stars}\n",
        results.len(),
        fmt_fimo_num(cfg.ev_thresh, 4)
    )
    .map_err(|e| format!("write error: {e}"))?;

    writeln!(
        w,
        "{:<34} {:<29} {:>8} {:>6}",
        "SEQUENCE NAME", "DESCRIPTION", "E-VALUE", "LENGTH"
    )
    .map_err(|e| format!("write error: {e}"))?;
    writeln!(
        w,
        "{:<34} {:<29} {:>8} {:>6}",
        "-------------", "-----------", "--------", "------"
    )
    .map_err(|e| format!("write error: {e}"))?;

    for r in results {
        let seq = &seqs[r.seq_idx];
        let sname = match r.strand_label {
            Some(0) => format!("{} (+)", seq.name),
            Some(1) => format!("{} (-)", seq.name),
            _ => seq.name.clone(),
        };
        let desc: String = seq.desc.chars().take(29).collect();
        writeln!(
            w,
            "{:<34} {:<29} {:>8} {:>6}",
            sname,
            desc,
            fmt_fimo_num(r.evalue, 2),
            seq.len
        )
        .map_err(|e| format!("write error: {e}"))?;
    }
    writeln!(w, "\n{stars}\n").map_err(|e| format!("write error: {e}"))?;

    // SECTION II
    writeln!(w, "{stars}").map_err(|e| format!("write error: {e}"))?;
    writeln!(w, "SECTION II: MOTIF DIAGRAMS").map_err(|e| format!("write error: {e}"))?;
    writeln!(w, "{stars}\n").map_err(|e| format!("write error: {e}"))?;
    writeln!(
        w,
        "{:<34} {:>8}  {}",
        "SEQUENCE NAME", "E-VALUE", "MOTIF DIAGRAM"
    )
    .map_err(|e| format!("write error: {e}"))?;
    writeln!(
        w,
        "{:<34} {:>8}  {}",
        "-------------", "--------", "-------------"
    )
    .map_err(|e| format!("write error: {e}"))?;

    for r in results {
        let seq = &seqs[r.seq_idx];
        let sname = match r.strand_label {
            Some(0) => format!("{} (+)", seq.name),
            Some(1) => format!("{} (-)", seq.name),
            _ => seq.name.clone(),
        };
        let diag = format_mast_diagram(seq.len, &r.hits, alpha == Alphabet::Dna);
        writeln!(
            w,
            "{:<34} {:>8}  {}",
            sname,
            fmt_fimo_num(r.evalue, 2),
            diag
        )
        .map_err(|e| format!("write error: {e}"))?;
    }
    writeln!(w, "\n{stars}").map_err(|e| format!("write error: {e}"))?;
    Ok(())
}
