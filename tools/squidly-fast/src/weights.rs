use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Esm2Config {
    pub vocab_size: usize,
    pub d_model: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub d_ff: usize,
    pub num_layers: usize,
    pub weight_dtype: u32, // 1 = FP16, 0 = FP32
    pub token_dropout: bool,
    pub ln_eps: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Esm2LayerOffsets {
    pub attn_ln_w: usize,
    pub attn_ln_b: usize,
    pub qkv_w: usize,
    pub qkv_b: usize,
    pub o_w: usize,
    pub o_b: usize,
    pub ffn_ln_w: usize,
    pub ffn_ln_b: usize,
    pub fc1_w: usize,
    pub fc1_b: usize,
    pub fc2_w: usize,
    pub fc2_b: usize,
}

pub struct Esm2Weights {
    mmap: Mmap,
    pub cfg: Esm2Config,
    pub embed_off: usize,
    pub final_ln_w_off: usize,
    pub final_ln_b_off: usize,
    pub layers: Vec<Esm2LayerOffsets>,
    pub layer_byte_ranges: Vec<(usize, usize)>,
}

fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

fn read_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

fn read_f32(buf: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

fn parse_tensor_table(buf: &[u8], num_tensors: usize) -> Result<HashMap<String, (usize, usize)>> {
    let table_end = 64 + num_tensors * 64;
    if buf.len() < table_end {
        bail!("Pack file truncated in tensor table");
    }
    let mut map = HashMap::with_capacity(num_tensors);
    for i in 0..num_tensors {
        let base = 64 + i * 64;
        let name_raw = &buf[base..base + 48];
        let end = name_raw.iter().position(|&b| b == 0).unwrap_or(48);
        let name = std::str::from_utf8(&name_raw[..end])
            .context("Invalid UTF-8 tensor name")?
            .to_string();
        let off = read_u64(buf, base + 48) as usize;
        let len = read_u64(buf, base + 56) as usize;
        if off + len > buf.len() {
            bail!("Tensor {name} out of bounds ({off} + {len} > {})", buf.len());
        }
        map.insert(name, (off, len));
    }
    Ok(map)
}

impl Esm2Weights {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        #[cfg(unix)]
        unsafe {
            libc::madvise(
                mmap.as_ptr() as *mut libc::c_void,
                mmap.len(),
                libc::MADV_SEQUENTIAL,
            );
        }
        if mmap.len() < 64 || &mmap[0..8] != b"ESM2PACK" {
            bail!("{} is not a valid ESM2PACK file", path.display());
        }
        let version = read_u32(&mmap, 8);
        if version != 1 {
            bail!("Unsupported ESM2PACK version {version}");
        }
        let cfg = Esm2Config {
            vocab_size: read_u32(&mmap, 12) as usize,
            d_model: read_u32(&mmap, 16) as usize,
            num_heads: read_u32(&mmap, 20) as usize,
            head_dim: read_u32(&mmap, 24) as usize,
            d_ff: read_u32(&mmap, 28) as usize,
            num_layers: read_u32(&mmap, 32) as usize,
            weight_dtype: read_u32(&mmap, 36),
            token_dropout: read_u32(&mmap, 40) != 0,
            ln_eps: read_f32(&mmap, 44),
        };
        let num_tensors = read_u32(&mmap, 48) as usize;
        let table = parse_tensor_table(&mmap, num_tensors)?;

        let get_span = |name: &str| -> Result<(usize, usize)> {
            table
                .get(name)
                .copied()
                .ok_or_else(|| anyhow!("Missing ESM2 tensor '{name}'"))
        };
        let get = |name: &str| -> Result<usize> { Ok(get_span(name)?.0) };

        let embed_off = get("embed_tokens.weight")?;
        let final_ln_w_off = get("emb_layer_norm_after.weight")?;
        let final_ln_b_off = get("emb_layer_norm_after.bias")?;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        let mut layer_byte_ranges = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let names = [
                format!("layers.{l}.attn_ln.weight"),
                format!("layers.{l}.attn_ln.bias"),
                format!("layers.{l}.qkv.weight"),
                format!("layers.{l}.qkv.bias"),
                format!("layers.{l}.o_proj.weight"),
                format!("layers.{l}.o_proj.bias"),
                format!("layers.{l}.ffn_ln.weight"),
                format!("layers.{l}.ffn_ln.bias"),
                format!("layers.{l}.fc1.weight"),
                format!("layers.{l}.fc1.bias"),
                format!("layers.{l}.fc2.weight"),
                format!("layers.{l}.fc2.bias"),
            ];
            let mut spans = [(0usize, 0usize); 12];
            let mut lo = usize::MAX;
            let mut hi = 0usize;
            for (idx, nm) in names.iter().enumerate() {
                let (off, len) = get_span(nm)?;
                spans[idx] = (off, len);
                lo = lo.min(off);
                hi = hi.max(off + len);
            }
            layer_byte_ranges.push((lo, hi));
            layers.push(Esm2LayerOffsets {
                attn_ln_w: spans[0].0,
                attn_ln_b: spans[1].0,
                qkv_w: spans[2].0,
                qkv_b: spans[3].0,
                o_w: spans[4].0,
                o_b: spans[5].0,
                ffn_ln_w: spans[6].0,
                ffn_ln_b: spans[7].0,
                fc1_w: spans[8].0,
                fc1_b: spans[9].0,
                fc2_w: spans[10].0,
                fc2_b: spans[11].0,
            });
        }

        Ok(Self {
            mmap,
            cfg,
            embed_off,
            final_ln_w_off,
            final_ln_b_off,
            layers,
            layer_byte_ranges,
        })
    }

    #[inline]
    pub fn ptr_at(&self, byte_off: usize) -> *const u8 {
        unsafe { self.mmap.as_ptr().add(byte_off) }
    }

    #[inline]
    pub fn f32_slice(&self, byte_off: usize, len: usize) -> &[f32] {
        bytemuck::cast_slice(&self.mmap[byte_off..byte_off + len * 4])
    }

    #[inline]
    pub fn u16_slice(&self, byte_off: usize, len: usize) -> &[u16] {
        bytemuck::cast_slice(&self.mmap[byte_off..byte_off + len * 2])
    }

    /// Release resident page-cache pages for a finished layer range to keep CPU RSS bounded.
    pub fn release_range(&self, start_off: usize, end_off: usize) {
        #[cfg(unix)]
        {
            let page_mask = !4095usize;
            let start = (start_off + 4095) & page_mask;
            let end = end_off.min(self.mmap.len()) & page_mask;
            if end > start {
                unsafe {
                    libc::madvise(
                        self.mmap.as_ptr().add(start) as *mut libc::c_void,
                        end - start,
                        libc::MADV_DONTNEED,
                    );
                }
            }
        }
        #[cfg(not(unix))]
        let _ = (start_off, end_off);
    }
}

#[derive(Debug, Clone)]
pub struct SquidlyConfig {
    pub num_models: usize,
    pub embed_dim: usize,
    pub cr_h1: usize,
    pub cr_h2: usize,
    pub cr_out: usize,
    pub lstm_hidden: usize,
    pub lstm_layers: usize,
    pub lstm_pad_len: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct SquidlyMemberOffsets {
    pub fc1_w: usize,
    pub fc1_b: usize,
    pub fc2_w: usize,
    pub fc2_b: usize,
    pub fc3_w: usize,
    pub fc3_b: usize,
    pub w_ih_l0: usize,
    pub w_hh_l0: usize,
    pub b_l0: usize,
    pub w_ih_l0_rev: usize,
    pub w_hh_l0_rev: usize,
    pub b_l0_rev: usize,
    pub w_ih_l1: usize,
    pub w_hh_l1: usize,
    pub b_l1: usize,
    pub w_ih_l1_rev: usize,
    pub w_hh_l1_rev: usize,
    pub b_l1_rev: usize,
    pub out_w: usize,
    pub out_b: usize,
}

pub struct SquidlyWeights {
    mmap: Mmap,
    pub cfg: SquidlyConfig,
    pub members: Vec<SquidlyMemberOffsets>,
}

impl SquidlyWeights {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 64 || &mmap[0..8] != b"SQDYPACK" {
            bail!("{} is not a valid SQDYPACK file", path.display());
        }
        let version = read_u32(&mmap, 8);
        if version != 1 {
            bail!("Unsupported SQDYPACK version {version}");
        }
        let cfg = SquidlyConfig {
            num_models: read_u32(&mmap, 12) as usize,
            embed_dim: read_u32(&mmap, 16) as usize,
            cr_h1: read_u32(&mmap, 20) as usize,
            cr_h2: read_u32(&mmap, 24) as usize,
            cr_out: read_u32(&mmap, 28) as usize,
            lstm_hidden: read_u32(&mmap, 32) as usize,
            lstm_layers: read_u32(&mmap, 36) as usize,
            lstm_pad_len: read_u32(&mmap, 40) as usize,
        };
        let num_tensors = read_u32(&mmap, 44) as usize;
        let table = parse_tensor_table(&mmap, num_tensors)?;

        let get = |name: &str| -> Result<usize> {
            table
                .get(name)
                .map(|&(off, _)| off)
                .ok_or_else(|| anyhow!("Missing Squidly tensor '{name}'"))
        };

        let mut members = Vec::with_capacity(cfg.num_models);
        for m in 0..cfg.num_models {
            members.push(SquidlyMemberOffsets {
                fc1_w: get(&format!("m{m}.cr.fc1.weight"))?,
                fc1_b: get(&format!("m{m}.cr.fc1.bias"))?,
                fc2_w: get(&format!("m{m}.cr.fc2.weight"))?,
                fc2_b: get(&format!("m{m}.cr.fc2.bias"))?,
                fc3_w: get(&format!("m{m}.cr.fc3.weight"))?,
                fc3_b: get(&format!("m{m}.cr.fc3.bias"))?,
                w_ih_l0: get(&format!("m{m}.lstm.w_ih_l0"))?,
                w_hh_l0: get(&format!("m{m}.lstm.w_hh_l0"))?,
                b_l0: get(&format!("m{m}.lstm.b_l0"))?,
                w_ih_l0_rev: get(&format!("m{m}.lstm.w_ih_l0_rev"))?,
                w_hh_l0_rev: get(&format!("m{m}.lstm.w_hh_l0_rev"))?,
                b_l0_rev: get(&format!("m{m}.lstm.b_l0_rev"))?,
                w_ih_l1: get(&format!("m{m}.lstm.w_ih_l1"))?,
                w_hh_l1: get(&format!("m{m}.lstm.w_hh_l1"))?,
                b_l1: get(&format!("m{m}.lstm.b_l1"))?,
                w_ih_l1_rev: get(&format!("m{m}.lstm.w_ih_l1_rev"))?,
                w_hh_l1_rev: get(&format!("m{m}.lstm.w_hh_l1_rev"))?,
                b_l1_rev: get(&format!("m{m}.lstm.b_l1_rev"))?,
                out_w: get(&format!("m{m}.lstm.out.weight"))?,
                out_b: get(&format!("m{m}.lstm.out.bias"))?,
            });
        }

        Ok(Self { mmap, cfg, members })
    }

    #[inline]
    pub fn f32_slice(&self, byte_off: usize, len: usize) -> &[f32] {
        bytemuck::cast_slice(&self.mmap[byte_off..byte_off + len * 4])
    }
}
