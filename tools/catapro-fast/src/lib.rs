pub mod cpu_engine;
pub mod cuda_engine;
pub mod io;
pub mod maccs;
pub mod tokenizer;
pub mod weights;

use anyhow::{bail, Result};
use cpu_engine::{eval_catapro_heads, CpuT5Engine};
use cuda_engine::{probe_cuda, CudaT5Engine, PREC_BF16, PREC_FP16, PREC_FP32, PREC_TF32};
use io::PairRecord;
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;
use tokenizer::{tokenize_prott5, UnigramTokenizer};
use weights::{discover_asset, CataproHeads, SubstrateCache, T5Weights};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DevicePref {
    Auto,
    Cuda,
    Cpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrecisionPref {
    Auto,
    Fp16,
    Bf16,
    Tf32,
    Fp32,
}

#[allow(clippy::large_enum_variant)]
pub enum T5Backend {
    Cuda(CudaT5Engine),
    Cpu(CpuT5Engine),
}

impl T5Backend {
    pub fn new(
        weights: &T5Weights,
        device: DevicePref,
        precision: PrecisionPref,
        gpu_id: i32,
        max_tokens: usize,
        no_openblas: bool,
    ) -> Result<Self> {
        let cuda_prec = match precision {
            PrecisionPref::Auto | PrecisionPref::Fp16 => PREC_FP16,
            PrecisionPref::Bf16 => PREC_BF16,
            PrecisionPref::Tf32 => PREC_TF32,
            PrecisionPref::Fp32 => PREC_FP32,
        };
        match device {
            DevicePref::Cuda => {
                let eng = CudaT5Engine::new(weights, gpu_id, cuda_prec, max_tokens)?;
                Ok(T5Backend::Cuda(eng))
            }
            DevicePref::Auto => {
                if probe_cuda(gpu_id).is_some() {
                    if let Ok(eng) = CudaT5Engine::new(weights, gpu_id, cuda_prec, max_tokens) {
                        return Ok(T5Backend::Cuda(eng));
                    }
                }
                let force_fp32 = matches!(precision, PrecisionPref::Fp32 | PrecisionPref::Tf32);
                let eng = CpuT5Engine::new(weights, force_fp32, no_openblas)?;
                Ok(T5Backend::Cpu(eng))
            }
            DevicePref::Cpu => {
                let force_fp32 = matches!(precision, PrecisionPref::Fp32 | PrecisionPref::Tf32);
                let eng = CpuT5Engine::new(weights, force_fp32, no_openblas)?;
                Ok(T5Backend::Cpu(eng))
            }
        }
    }

    pub fn label(&self) -> String {
        match self {
            T5Backend::Cuda(c) => format!("cuda_{} ({})", cuda_engine::prec_name(c.precision), c.device_name),
            T5Backend::Cpu(c) => c.backend.label().to_string(),
        }
    }

    pub fn vram_bytes(&self) -> usize {
        match self {
            T5Backend::Cuda(c) => c.vram_bytes,
            T5Backend::Cpu(_) => 0,
        }
    }

    /// Encode tokenized sequences. Automatically falls back to BF16/FP32 on CUDA if FP16 ever overflows.
    #[allow(clippy::type_complexity)]
    pub fn encode_batch(
        &mut self,
        weights: &T5Weights,
        seqs: &[Vec<i32>],
        want_per_tok: bool,
    ) -> Result<(Vec<f32>, Option<Vec<Vec<f32>>>)> {
        match self {
            T5Backend::Cuda(c) => {
                let (mean, per_tok) = c.encode_batch(seqs, want_per_tok)?;
                if c.precision == PREC_FP16 && mean.iter().any(|v| !v.is_finite()) {
                    eprintln!("[catapro-fast] FP16 overflow detected; retrying micro-batch in FP32");
                    let mut safe = CudaT5Engine::new(weights, c.device_id, PREC_FP32, c.max_tokens)?;
                    return safe.encode_batch(seqs, want_per_tok);
                }
                Ok((mean, per_tok))
            }
            T5Backend::Cpu(c) => {
                let (mean, flat_pt) = c.encode_batch(seqs, want_per_tok)?;
                let per_tok = flat_pt.map(|flat| {
                    let d = c.d_model;
                    let mut out = Vec::with_capacity(seqs.len());
                    let mut off = 0usize;
                    for s in seqs {
                        let real_len = s.len().saturating_sub(1);
                        out.push(flat[off * d..(off + real_len) * d].to_vec());
                        off += s.len();
                    }
                    out
                });
                Ok((mean, per_tok))
            }
        }
    }
}

/// High-level CataPro pipeline owning ProtT5-XL, optional lazy MolT5-base, 10-fold heads, and substrate cache.
pub struct CataproPipeline {
    pub prott5_weights: T5Weights,
    pub prott5: T5Backend,
    pub heads: CataproHeads,
    pub sub_cache: Option<SubstrateCache>,
    molt5_path: Option<std::path::PathBuf>,
    molt5_weights: Option<T5Weights>,
    molt5_tok: Option<UnigramTokenizer>,
    molt5: Option<T5Backend>,
    device: DevicePref,
    precision: PrecisionPref,
    gpu_id: i32,
    no_openblas: bool,
}

#[derive(Debug, Clone)]
pub struct PredictStats {
    pub n_pairs: usize,
    pub n_unique_prots: usize,
    pub n_unique_substrates: usize,
    pub n_cache_hits: usize,
    pub n_cache_misses: usize,
    pub prott5_secs: f64,
    pub substrate_secs: f64,
    pub heads_secs: f64,
}

impl CataproPipeline {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        weights_dir: Option<&Path>,
        prott5_path: Option<&Path>,
        molt5_path: Option<&Path>,
        heads_path: Option<&Path>,
        sub_cache_path: Option<&Path>,
        use_substrate_cache: bool,
        device: DevicePref,
        precision: PrecisionPref,
        gpu_id: i32,
        max_tokens: usize,
        no_openblas: bool,
    ) -> Result<Self> {
        let p5_p = discover_asset(prott5_path, weights_dir, "prot_t5_xl_u50.t5enc")?;
        let hd_p = discover_asset(heads_path, weights_dir, "catapro_heads.cphd")?;
        let m5_p = discover_asset(molt5_path, weights_dir, "molt5_base.t5enc").ok();
        let sc_p = if use_substrate_cache {
            discover_asset(sub_cache_path, weights_dir, "substrates_default.catasub").ok()
        } else {
            None
        };

        let prott5_weights = T5Weights::load(&p5_p)?;
        let prott5 = T5Backend::new(&prott5_weights, device, precision, gpu_id, max_tokens, no_openblas)?;
        let heads = CataproHeads::load(&hd_p)?;
        let sub_cache = match sc_p {
            Some(p) => Some(SubstrateCache::load(&p)?),
            None => None,
        };

        Ok(Self {
            prott5_weights,
            prott5,
            heads,
            sub_cache,
            molt5_path: m5_p,
            molt5_weights: None,
            molt5_tok: None,
            molt5: None,
            device,
            precision,
            gpu_id,
            no_openblas,
        })
    }

    fn ensure_molt5(&mut self) -> Result<()> {
        if self.molt5.is_some() {
            return Ok(());
        }
        let path = self
            .molt5_path
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("molt5_base.t5enc not found for uncached SMILES"))?;
        let w = T5Weights::load(path)?;
        if w.vocab.is_empty() {
            bail!("molt5_base.t5enc does not contain embedded Unigram vocab");
        }
        let tok = UnigramTokenizer::from_pieces(&w.vocab);
        // MolT5-base is T5 v1.1 (Gated-GELU) whose FFN overflows FP16; default to TF32 (sm_80+) / FP32 (sm_75)
        // for both Tensor Core speed and <3e-4 exact accuracy.
        let m5_prec = match self.precision {
            PrecisionPref::Auto | PrecisionPref::Fp16 => PrecisionPref::Tf32,
            other => other,
        };
        let eng = T5Backend::new(&w, self.device, m5_prec, self.gpu_id, 4096, self.no_openblas)?;
        self.molt5_weights = Some(w);
        self.molt5_tok = Some(tok);
        self.molt5 = Some(eng);
        Ok(())
    }

    /// Predict [log10(kcat), log10(Km), log10(kcat/Km)] for all pairs with deduplicated ProtT5 + substrate encoding.
    pub fn predict_pairs(&mut self, pairs: &[PairRecord]) -> Result<(Vec<[f32; 3]>, PredictStats)> {
        let n_pairs = pairs.len();
        if n_pairs == 0 {
            return Ok((
                Vec::new(),
                PredictStats {
                    n_pairs: 0,
                    n_unique_prots: 0,
                    n_unique_substrates: 0,
                    n_cache_hits: 0,
                    n_cache_misses: 0,
                    prott5_secs: 0.0,
                    substrate_secs: 0.0,
                    heads_secs: 0.0,
                },
            ));
        }

        // 1. Deduplicate unique protein sequences and unique SMILES
        let mut prot_map: HashMap<&str, usize> = HashMap::new();
        let mut uniq_prots: Vec<&str> = Vec::new();
        let mut pair_prot_idx = Vec::with_capacity(n_pairs);

        let mut smi_map: HashMap<&str, usize> = HashMap::new();
        let mut uniq_smis: Vec<&str> = Vec::new();
        let mut pair_sbt_idx = Vec::with_capacity(n_pairs);

        for rec in pairs {
            let pid = *prot_map.entry(rec.sequence.as_str()).or_insert_with(|| {
                let id = uniq_prots.len();
                uniq_prots.push(rec.sequence.as_str());
                id
            });
            pair_prot_idx.push(pid);

            let sid = *smi_map.entry(rec.smiles.as_str()).or_insert_with(|| {
                let id = uniq_smis.len();
                uniq_smis.push(rec.smiles.as_str());
                id
            });
            pair_sbt_idx.push(sid);
        }

        // 2. Encode unique proteins via ProtT5-XL (exact CataPro truncation >1000 -> [:500]+[-500:])
        let t0 = std::time::Instant::now();
        let prot_tokens: Vec<Vec<i32>> = uniq_prots
            .par_iter()
            .map(|s| tokenize_prott5(s, true, None))
            .collect();
        let (prot_embs, _) = self.prott5.encode_batch(&self.prott5_weights, &prot_tokens, false)?;
        let prott5_secs = t0.elapsed().as_secs_f64();

        // 3. Resolve unique substrate features (935 = 768 MolT5 + 167 MACCS): cache hit -> O(log N), miss -> native MolT5 + Rust MACCS
        let t1 = std::time::Instant::now();
        let mut sbt_feats = vec![0.0f32; uniq_smis.len() * 935];
        let mut miss_indices: Vec<usize> = Vec::new();
        let mut n_cache_hits = 0usize;

        for (si, &smi) in uniq_smis.iter().enumerate() {
            if let Some(ref cache) = self.sub_cache {
                if let Some(feat) = cache.get(smi) {
                    sbt_feats[si * 935..(si + 1) * 935].copy_from_slice(feat);
                    n_cache_hits += 1;
                    continue;
                }
            }
            miss_indices.push(si);
        }
        let n_cache_misses = miss_indices.len();

        if !miss_indices.is_empty() {
            self.ensure_molt5()?;
            let miss_smis: Vec<&str> = miss_indices.iter().map(|&i| uniq_smis[i]).collect();
            let maccs_vec: Vec<[f32; 167]> = miss_smis
                .par_iter()
                .map(|s| maccs::compute_maccs_167(s))
                .collect();
            let tok = self.molt5_tok.as_ref().unwrap();
            let smi_tokens: Vec<Vec<i32>> = miss_smis.par_iter().map(|s| tok.encode(s)).collect();
            let m5_w = self.molt5_weights.as_ref().unwrap();
            let m5_eng = self.molt5.as_mut().unwrap();
            let (mol_embs, _) = m5_eng.encode_batch(m5_w, &smi_tokens, false)?;

            for (mi, &si) in miss_indices.iter().enumerate() {
                sbt_feats[si * 935..si * 935 + 768].copy_from_slice(&mol_embs[mi * 768..(mi + 1) * 768]);
                sbt_feats[si * 935 + 768..(si + 1) * 935].copy_from_slice(&maccs_vec[mi]);
            }
        }
        let substrate_secs = t1.elapsed().as_secs_f64();

        // 4. Batched 10-fold CataPro heads
        let t2 = std::time::Instant::now();
        let preds = eval_catapro_heads(
            &self.heads,
            &prot_embs,
            uniq_prots.len(),
            &sbt_feats,
            uniq_smis.len(),
            &pair_prot_idx,
            &pair_sbt_idx,
        );
        let heads_secs = t2.elapsed().as_secs_f64();

        Ok((
            preds,
            PredictStats {
                n_pairs,
                n_unique_prots: uniq_prots.len(),
                n_unique_substrates: uniq_smis.len(),
                n_cache_hits,
                n_cache_misses,
                prott5_secs,
                substrate_secs,
                heads_secs,
            },
        ))
    }
}

/* -------------------------------------------------------------------------- */
/* Stable C ABI for libcatapro_fast.so                                        */
/* -------------------------------------------------------------------------- */

use std::ffi::{c_char, c_int, CStr};

pub struct CataproHandle {
    pipe: CataproPipeline,
}

/// # Safety
/// `weights_dir` must be either null or a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn catapro_fast_create(
    weights_dir: *const c_char,
    device_mode: c_int,    // 0=auto, 1=cuda, 2=cpu
    precision_mode: c_int, // 0=auto/fp16, 1=bf16, 2=tf32, 3=fp32
    gpu_id: c_int,
) -> *mut CataproHandle {
    let wdir = if weights_dir.is_null() {
        None
    } else {
        CStr::from_ptr(weights_dir).to_str().ok().map(std::path::PathBuf::from)
    };
    let dev = match device_mode {
        1 => DevicePref::Cuda,
        2 => DevicePref::Cpu,
        _ => DevicePref::Auto,
    };
    let prec = match precision_mode {
        1 => PrecisionPref::Bf16,
        2 => PrecisionPref::Tf32,
        3 => PrecisionPref::Fp32,
        _ => PrecisionPref::Auto,
    };
    match CataproPipeline::load(
        wdir.as_deref(),
        None,
        None,
        None,
        None,
        true,
        dev,
        prec,
        gpu_id,
        8192,
        false,
    ) {
        Ok(pipe) => Box::into_raw(Box::new(CataproHandle { pipe })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `handle` must be either null or a pointer previously returned by `catapro_fast_create`
/// that has not yet been destroyed.
#[no_mangle]
pub unsafe extern "C" fn catapro_fast_destroy(handle: *mut CataproHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

/// # Safety
/// `handle` must be valid, `sequences`/`smiles` must point to `n_pairs` valid NUL-terminated
/// UTF-8 C strings, and non-null output pointers must have room for `n_pairs` `f32` values.
#[no_mangle]
pub unsafe extern "C" fn catapro_fast_predict_pairs(
    handle: *mut CataproHandle,
    n_pairs: c_int,
    sequences: *const *const c_char,
    smiles: *const *const c_char,
    out_kcat: *mut f32,
    out_km: *mut f32,
    out_act: *mut f32,
) -> c_int {
    if handle.is_null() || n_pairs <= 0 || sequences.is_null() || smiles.is_null() {
        return -1;
    }
    let h = &mut *handle;
    let n = n_pairs as usize;
    let mut pairs = Vec::with_capacity(n);
    for i in 0..n {
        let s_ptr = *sequences.add(i);
        let m_ptr = *smiles.add(i);
        if s_ptr.is_null() || m_ptr.is_null() {
            return -2;
        }
        let seq = match CStr::from_ptr(s_ptr).to_str() {
            Ok(s) => s.to_string(),
            Err(_) => return -3,
        };
        let smi = match CStr::from_ptr(m_ptr).to_str() {
            Ok(s) => s.to_string(),
            Err(_) => return -4,
        };
        pairs.push(PairRecord {
            fasta_id: format!("pair_{i}"),
            sequence: seq,
            smiles: smi,
        });
    }
    match h.pipe.predict_pairs(&pairs) {
        Ok((preds, _)) => {
            for (i, pr) in preds.iter().enumerate() {
                if !out_kcat.is_null() { *out_kcat.add(i) = pr[0]; }
                if !out_km.is_null() { *out_km.add(i) = pr[1]; }
                if !out_act.is_null() { *out_act.add(i) = pr[2]; }
            }
            0
        }
        Err(_) => -5,
    }
}
