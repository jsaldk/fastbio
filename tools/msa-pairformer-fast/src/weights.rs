use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

pub const MAGIC: &[u8; 8] = b"MPFW0001";
pub const HEADER_BYTES: usize = 80;

#[derive(Debug, Clone)]
pub struct ModelMeta {
    pub depth: usize,
    pub dim_msa: usize,
    pub dim_pair: usize,
    pub dim_logits: usize,
    pub dim_msa_in: usize,
    pub dim_opm: usize,
    pub dim_qk: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub contact_layer: usize,
    pub confind_layer: usize,
}

#[derive(Debug, Deserialize, Clone)]
pub struct TensorEntry {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub nbytes: usize,
}

pub struct PwaRefs {
    pub msa_ln_w: usize,
    pub msa_ln_b: usize,
    pub msa_vg_w: usize,
    pub pair_ln_w: usize,
    pub pair_ln_b: usize,
    pub pair_attn_w: usize,
    pub to_out_w: usize,
}

pub struct TransRefs {
    pub norm_w: usize,
    pub norm_b: usize,
    pub w0: usize,
    pub w2: usize,
}

pub struct OpmRefs {
    pub norm_w: usize,
    pub norm_b: usize,
    pub left_w: usize,
    pub right_w: usize,
    pub to_pair_w: usize,
    pub to_pair_b: usize,
    pub q_proj_w: usize,
    pub k_proj_w: usize,
    pub q_norm_w: usize,
    pub q_norm_b: usize,
    pub k_norm_w: usize,
    pub k_norm_b: usize,
    pub lambda_q1: usize,
    pub lambda_k1: usize,
    pub lambda_q2: usize,
    pub lambda_k2: usize,
    pub lambda_init_bf16: f32,
}

pub struct TriMultRefs {
    pub norm_w: usize,
    pub norm_b: usize,
    pub lr_proj_w: usize,
    pub out_gate_w: usize,
    pub out_norm_w: usize,
    pub out_norm_b: usize,
    pub to_out_w: usize,
}

pub struct LayerRefs {
    pub pwa: PwaRefs,
    pub msa_trans: TransRefs,
    pub opm: OpmRefs,
    pub tri_out: TriMultRefs,
    pub tri_in: TriMultRefs,
    pub pair_trans: TransRefs,
}

pub struct ContactRefs {
    pub norm_w: usize,
    pub norm_b: usize,
    pub weight: usize,
    pub bias: usize,
}

pub struct MpfWeights {
    mmap: Mmap,
    pub data_offset: usize,
    pub meta: ModelMeta,
    pub rpe_w: usize,
    pub token_bond_w: usize,
    pub msa_init_w: usize,
    pub layers: Vec<LayerRefs>,
    pub final_pwa: PwaRefs,
    pub final_trans: TransRefs,
    pub lm_init_ln_w: usize,
    pub lm_init_ln_b: usize,
    pub lm_dense_w: usize,
    pub lm_dense_b: usize,
    pub lm_pre_ln_w: usize,
    pub lm_pre_ln_b: usize,
    pub lm_w: usize,
    pub lm_b: usize,
    pub cb_head: ContactRefs,
    pub confind_head: ContactRefs,
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f32_to_bf16(val: f32) -> u16 {
    let u = val.to_bits();
    let lsb = (u >> 16) & 1;
    let bias = 0x7fff + lsb;
    ((u.wrapping_add(bias)) >> 16) as u16
}

fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

impl MpfWeights {
    pub fn load(path: &Path) -> Result<Self> {
        let f = File::open(path).with_context(|| format!("open weights {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&f).context("mmap weights")? };
        if mmap.len() < HEADER_BYTES {
            bail!("weights file too small: {} bytes", mmap.len());
        }
        if &mmap[0..8] != MAGIC {
            bail!("invalid MPF magic (expected MPFW0001)");
        }
        let version = read_u32_le(&mmap, 8);
        if version != 1 {
            bail!("unsupported MPF version {version}");
        }
        let n_tensors = read_u32_le(&mmap, 12) as usize;
        let header_size = read_u64_le(&mmap, 16) as usize;
        let data_offset = read_u64_le(&mmap, 24) as usize;
        if HEADER_BYTES + header_size > mmap.len() || data_offset > mmap.len() {
            bail!("corrupt MPF header offsets");
        }
        let meta = ModelMeta {
            depth: read_u32_le(&mmap, 32) as usize,
            dim_msa: read_u32_le(&mmap, 36) as usize,
            dim_pair: read_u32_le(&mmap, 40) as usize,
            dim_logits: read_u32_le(&mmap, 44) as usize,
            dim_msa_in: read_u32_le(&mmap, 48) as usize,
            dim_opm: read_u32_le(&mmap, 52) as usize,
            dim_qk: read_u32_le(&mmap, 56) as usize,
            heads: read_u32_le(&mmap, 60) as usize,
            head_dim: read_u32_le(&mmap, 64) as usize,
            contact_layer: read_u32_le(&mmap, 68) as usize,
            confind_layer: read_u32_le(&mmap, 72) as usize,
        };
        let entries: Vec<TensorEntry> =
            serde_json::from_slice(&mmap[HEADER_BYTES..HEADER_BYTES + header_size])
                .context("parse MPF tensor table")?;
        if entries.len() != n_tensors {
            bail!("MPF tensor count mismatch: {} vs {n_tensors}", entries.len());
        }

        let mut map: HashMap<&str, &TensorEntry> = HashMap::with_capacity(n_tensors);
        for e in &entries {
            if data_offset + e.offset + e.nbytes > mmap.len() {
                bail!("tensor {} exceeds file bounds", e.name);
            }
            map.insert(e.name.as_str(), e);
        }

        let req = |name: &str, expect_dtype: &str, expect_shape: &[usize]| -> Result<usize> {
            let e = map
                .get(name)
                .with_context(|| format!("missing tensor {name}"))?;
            if e.dtype != expect_dtype {
                bail!("tensor {name} dtype {} != {expect_dtype}", e.dtype);
            }
            if e.shape != expect_shape {
                bail!("tensor {name} shape {:?} != {expect_shape:?}", e.shape);
            }
            Ok(data_offset + e.offset)
        };

        let dm = meta.dim_msa;
        let dp = meta.dim_pair;
        let di = meta.heads * meta.head_dim;
        let d_qk = meta.dim_qk;
        let d_opm = meta.dim_opm;
        let mti = dm * 4;
        let pti = dp * 4;

        let parse_pwa = |pfx: &str| -> Result<PwaRefs> {
            Ok(PwaRefs {
                msa_ln_w: req(&format!("{pfx}.msa_to_values_and_gates.0.weight"), "bf16", &[dm])?,
                msa_ln_b: req(&format!("{pfx}.msa_to_values_and_gates.0.bias"), "bf16", &[dm])?,
                msa_vg_w: req(&format!("{pfx}.msa_to_values_and_gates.1.weight"), "bf16", &[di * 2, dm])?,
                pair_ln_w: req(&format!("{pfx}.pairwise_repr_to_attn.0.weight"), "bf16", &[dp])?,
                pair_ln_b: req(&format!("{pfx}.pairwise_repr_to_attn.0.bias"), "bf16", &[dp])?,
                pair_attn_w: req(&format!("{pfx}.pairwise_repr_to_attn.1.weight"), "bf16", &[meta.heads, dp])?,
                to_out_w: req(&format!("{pfx}.to_out.1.weight"), "bf16", &[dm, di])?,
            })
        };

        let parse_trans = |pfx: &str, d: usize, d_in: usize| -> Result<TransRefs> {
            Ok(TransRefs {
                norm_w: req(&format!("{pfx}.norm.weight"), "bf16", &[d])?,
                norm_b: req(&format!("{pfx}.norm.bias"), "bf16", &[d])?,
                w0: req(&format!("{pfx}.fn.ff.0.weight"), "bf16", &[d_in * 2, d])?,
                w2: req(&format!("{pfx}.fn.ff.2.weight"), "bf16", &[d, d_in])?,
            })
        };

        let parse_tri = |pfx: &str| -> Result<TriMultRefs> {
            Ok(TriMultRefs {
                norm_w: req(&format!("{pfx}.norm.weight"), "bf16", &[dp])?,
                norm_b: req(&format!("{pfx}.norm.bias"), "bf16", &[dp])?,
                lr_proj_w: req(&format!("{pfx}.fn.left_right_proj.0.weight"), "bf16", &[dp * 4, dp])?,
                out_gate_w: req(&format!("{pfx}.fn.out_gate.weight"), "bf16", &[dp, dp])?,
                out_norm_w: req(&format!("{pfx}.fn.to_out_norm.weight"), "bf16", &[dp])?,
                out_norm_b: req(&format!("{pfx}.fn.to_out_norm.bias"), "bf16", &[dp])?,
                to_out_w: req(&format!("{pfx}.fn.to_out.0.weight"), "bf16", &[dp, dp])?,
            })
        };

        let mut layers = Vec::with_capacity(meta.depth);
        for l in 0..meta.depth {
            let pfx = format!("core_stack.layers.{l}");
            let opfx = format!("{pfx}.2.opm");
            let lam_init_f64 = 0.8 - 0.6 * (-0.3 * l as f64).exp();
            let lam_init_bf16 = bf16_to_f32(f32_to_bf16(lam_init_f64 as f32));
            layers.push(LayerRefs {
                pwa: parse_pwa(&format!("{pfx}.0"))?,
                msa_trans: parse_trans(&format!("{pfx}.1"), dm, mti)?,
                opm: OpmRefs {
                    norm_w: req(&format!("{opfx}.norm.weight"), "bf16", &[dm])?,
                    norm_b: req(&format!("{opfx}.norm.bias"), "bf16", &[dm])?,
                    left_w: req(&format!("{opfx}.to_left_hidden.weight"), "bf16", &[d_opm, dm])?,
                    right_w: req(&format!("{opfx}.to_right_hidden.weight"), "bf16", &[d_opm, dm])?,
                    to_pair_w: req(&format!("{opfx}.to_pairwise_repr.weight"), "bf16", &[dp * 2, d_opm * d_opm])?,
                    to_pair_b: req(&format!("{opfx}.to_pairwise_repr.bias"), "bf16", &[dp * 2])?,
                    q_proj_w: req(&format!("{opfx}.q_proj.weight"), "bf16", &[d_qk * 2, dm])?,
                    k_proj_w: req(&format!("{opfx}.k_proj.weight"), "bf16", &[d_qk * 2, dm])?,
                    q_norm_w: req(&format!("{opfx}.q_norm.weight"), "bf16", &[d_qk])?,
                    q_norm_b: req(&format!("{opfx}.q_norm.bias"), "bf16", &[d_qk])?,
                    k_norm_w: req(&format!("{opfx}.k_norm.weight"), "bf16", &[d_qk])?,
                    k_norm_b: req(&format!("{opfx}.k_norm.bias"), "bf16", &[d_qk])?,
                    lambda_q1: req(&format!("{opfx}.lambda_q1"), "bf16", &[d_qk])?,
                    lambda_k1: req(&format!("{opfx}.lambda_k1"), "bf16", &[d_qk])?,
                    lambda_q2: req(&format!("{opfx}.lambda_q2"), "bf16", &[d_qk])?,
                    lambda_k2: req(&format!("{opfx}.lambda_k2"), "bf16", &[d_qk])?,
                    lambda_init_bf16: lam_init_bf16,
                },
                tri_out: parse_tri(&format!("{pfx}.3.tri_mult_outgoing"))?,
                tri_in: parse_tri(&format!("{pfx}.3.tri_mult_incoming"))?,
                pair_trans: parse_trans(&format!("{pfx}.3.pairwise_transition"), dp, pti)?,
            });
        }

        let parse_contact = |pfx: &str| -> Result<ContactRefs> {
            Ok(ContactRefs {
                norm_w: req(&format!("{pfx}.init_ln.weight"), "f32", &[dp])?,
                norm_b: req(&format!("{pfx}.init_ln.bias"), "f32", &[dp])?,
                weight: req(&format!("{pfx}.weight"), "f32", &[1, dp])?,
                bias: req(&format!("{pfx}.bias"), "f32", &[1])?,
            })
        };

        Ok(Self {
            rpe_w: req("relative_position_encoding.out_embedder.weight", "bf16", &[dp, 139])?,
            token_bond_w: req("token_bond_to_pairwise_feat.1.weight", "bf16", &[dp, 1])?,
            msa_init_w: req("msa_init_proj.weight", "bf16", &[dm, meta.dim_msa_in])?,
            layers,
            final_pwa: parse_pwa("core_stack.final_msa_pwa")?,
            final_trans: parse_trans("core_stack.final_msa_transition", dm, mti)?,
            lm_init_ln_w: req("lm_head.init_ln.weight", "bf16", &[dm])?,
            lm_init_ln_b: req("lm_head.init_ln.bias", "bf16", &[dm])?,
            lm_dense_w: req("lm_head.dense.weight", "bf16", &[dm * 2, dm])?,
            lm_dense_b: req("lm_head.dense.bias", "bf16", &[dm * 2])?,
            lm_pre_ln_w: req("lm_head.pre_logit_norm.weight", "bf16", &[dm])?,
            lm_pre_ln_b: req("lm_head.pre_logit_norm.bias", "bf16", &[dm])?,
            lm_w: req("lm_head.weight", "bf16", &[meta.dim_logits, dm])?,
            lm_b: req("lm_head.bias", "bf16", &[meta.dim_logits])?,
            cb_head: parse_contact("contact_head")?,
            confind_head: parse_contact("confind_contact_head")?,
            mmap,
            data_offset,
            meta,
        })
    }

    #[inline]
    pub fn ptr_u16(&self, byte_off: usize) -> *const u16 {
        unsafe { self.mmap.as_ptr().add(byte_off) as *const u16 }
    }

    #[inline]
    pub fn ptr_f32(&self, byte_off: usize) -> *const f32 {
        unsafe { self.mmap.as_ptr().add(byte_off) as *const f32 }
    }

    #[inline]
    pub fn scalar_f32(&self, byte_off: usize) -> f32 {
        f32::from_le_bytes(self.mmap[byte_off..byte_off + 4].try_into().unwrap())
    }

    pub fn bf16_slice_as_f32(&self, byte_off: usize, n: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(n);
        let bytes = &self.mmap[byte_off..byte_off + n * 2];
        for chunk in bytes.chunks_exact(2) {
            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            out.push(bf16_to_f32(bits));
        }
        out
    }

    pub fn f32_slice(&self, byte_off: usize, n: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(n);
        let bytes = &self.mmap[byte_off..byte_off + n * 4];
        for chunk in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        out
    }
}
