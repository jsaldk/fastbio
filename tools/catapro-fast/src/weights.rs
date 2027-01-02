use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct UnigramPiece {
    pub piece: String,
    pub score: f32,
    pub flags: u16,
}

#[derive(Debug, Clone)]
pub struct T5Config {
    pub vocab_size: usize,
    pub d_model: usize,
    pub d_kv: usize,
    pub num_heads: usize,
    pub d_ff: usize,
    pub num_layers: usize,
    pub num_buckets: usize,
    pub max_distance: usize,
    pub ffn_type: u32,     // 0 = ReLU (ProtT5), 1 = Gated-GELU (MolT5)
    pub weight_dtype: u32, // 0 = FP32, 1 = FP16
    pub rms_eps: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct T5LayerOffsets {
    pub attn_ln: usize,
    pub qkv: usize,
    pub o_proj: usize,
    pub ffn_ln: usize,
    pub wi: usize,
    pub wo: usize,
}

pub struct T5Weights {
    pub path: PathBuf,
    mmap: Arc<Mmap>,
    pub cfg: T5Config,
    pub embed_off: usize,
    pub rel_bias_off: usize,
    pub layers: Vec<T5LayerOffsets>,
    pub final_ln_off: usize,
    pub vocab: Vec<UnigramPiece>,
}

fn align64(pos: usize) -> usize {
    (pos + 63) & !63
}

fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

fn read_f32_le(buf: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

impl T5Weights {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file) }.with_context(|| format!("mmapping {}", path.display()))?;
        if mmap.len() < 64 {
            bail!("{} is too small to be a T5EN file", path.display());
        }
        if &mmap[0..4] != b"T5EN" {
            bail!("{} invalid magic (expected T5EN)", path.display());
        }
        let version = read_u32_le(&mmap, 4);
        if version != 1 {
            bail!("unsupported T5EN version {version}");
        }
        let cfg = T5Config {
            vocab_size: read_u32_le(&mmap, 8) as usize,
            d_model: read_u32_le(&mmap, 12) as usize,
            d_kv: read_u32_le(&mmap, 16) as usize,
            num_heads: read_u32_le(&mmap, 20) as usize,
            d_ff: read_u32_le(&mmap, 24) as usize,
            num_layers: read_u32_le(&mmap, 28) as usize,
            num_buckets: read_u32_le(&mmap, 32) as usize,
            max_distance: read_u32_le(&mmap, 36) as usize,
            ffn_type: read_u32_le(&mmap, 40),
            weight_dtype: read_u32_le(&mmap, 44),
            rms_eps: read_f32_le(&mmap, 48),
        };
        let n_vocab_pieces = read_u32_le(&mmap, 52) as usize;
        let vocab_offset = read_u64_le(&mmap, 56) as usize;

        let elem_bytes = if cfg.weight_dtype == 1 { 2 } else { 4 };
        let hd = cfg.num_heads * cfg.d_kv;
        let wi_rows = if cfg.ffn_type == 1 { 2 * cfg.d_ff } else { cfg.d_ff };

        let mut pos = 64usize;
        let mut take = |bytes: usize| -> Result<usize> {
            pos = align64(pos);
            let start = pos;
            pos += bytes;
            if pos > mmap.len() {
                bail!("unexpected EOF in {} at offset {start} (+{bytes})", path.display());
            }
            Ok(start)
        };

        let embed_off = take(cfg.vocab_size * cfg.d_model * elem_bytes)?;
        let rel_bias_off = take(cfg.num_heads * cfg.num_buckets * 4)?;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            let attn_ln = take(cfg.d_model * 4)?;
            let qkv = take(3 * hd * cfg.d_model * elem_bytes)?;
            let o_proj = take(cfg.d_model * hd * elem_bytes)?;
            let ffn_ln = take(cfg.d_model * 4)?;
            let wi = take(wi_rows * cfg.d_model * elem_bytes)?;
            let wo = take(cfg.d_model * cfg.d_ff * elem_bytes)?;
            layers.push(T5LayerOffsets {
                attn_ln,
                qkv,
                o_proj,
                ffn_ln,
                wi,
                wo,
            });
        }
        let final_ln_off = take(cfg.d_model * 4)?;

        let mut vocab = Vec::with_capacity(n_vocab_pieces);
        if n_vocab_pieces > 0 && vocab_offset > 0 {
            let mut cur = vocab_offset;
            for _ in 0..n_vocab_pieces {
                if cur + 8 > mmap.len() {
                    bail!("truncated vocab table in {}", path.display());
                }
                let score = read_f32_le(&mmap, cur);
                let blen = u16::from_le_bytes(mmap[cur + 4..cur + 6].try_into().unwrap()) as usize;
                let flags = u16::from_le_bytes(mmap[cur + 6..cur + 8].try_into().unwrap());
                cur += 8;
                if cur + blen > mmap.len() {
                    bail!("truncated vocab piece in {}", path.display());
                }
                let piece = std::str::from_utf8(&mmap[cur..cur + blen])
                    .context("invalid UTF-8 in vocab piece")?
                    .to_string();
                cur += blen;
                vocab.push(UnigramPiece { piece, score, flags });
            }
        }

        Ok(Self {
            path,
            mmap: Arc::new(mmap),
            cfg,
            embed_off,
            rel_bias_off,
            layers,
            final_ln_off,
            vocab,
        })
    }

    #[inline]
    pub fn mmap_arc(&self) -> Arc<Mmap> {
        Arc::clone(&self.mmap)
    }

    #[inline]
    pub fn ptr_at(&self, off: usize) -> *const u8 {
        unsafe { self.mmap.as_ptr().add(off) }
    }

    #[inline]
    pub fn slice_f32(&self, off: usize, len: usize) -> &[f32] {
        let bytes = &self.mmap[off..off + len * 4];
        bytemuck::cast_slice(bytes)
    }

    #[inline]
    pub fn slice_u16(&self, off: usize, len: usize) -> &[u16] {
        let bytes = &self.mmap[off..off + len * 2];
        bytemuck::cast_slice(bytes)
    }

    #[inline]
    pub fn rel_bias(&self) -> &[f32] {
        self.slice_f32(self.rel_bias_off, self.cfg.num_heads * self.cfg.num_buckets)
    }

    #[inline]
    pub fn final_ln(&self) -> &[f32] {
        self.slice_f32(self.final_ln_off, self.cfg.d_model)
    }

    /// Release resident page-cache pages for a byte range once copied into owned buffers.
    /// File-backed read-only pages will transparently re-fault from disk if accessed again.
    pub fn release_range(&self, start_off: usize, end_off: usize) {
        let page_mask = !4095usize;
        let start = (start_off + 4095) & page_mask;
        let end = end_off & page_mask;
        if end > start {
            unsafe {
                let ptr = self.mmap.as_ptr().add(start) as *mut libc::c_void;
                let _ = libc::madvise(ptr, end - start, libc::MADV_DONTNEED);
            }
        }
    }
}

pub struct CataproHeads {
    pub path: PathBuf,
    words: Vec<u32>,
    pub n_folds: usize,
    pub prot_dim: usize,
    pub molt5_dim: usize,
    pub maccs_dim: usize,
    pub hidden_dim: usize,
    pub alpha: f32,
    w_prot_off: usize,
    w_sbt_off: usize,
    b_dec_off: usize,
    w_out_off: usize,
    b_out_off: usize,
    w_attn_off: usize,
    b_attn_off: usize,
}

impl CataproHeads {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        use std::io::Read;
        let path = path.as_ref().to_path_buf();
        let mut file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
        let file_len = file.metadata()?.len() as usize;
        if file_len < 64 {
            bail!("{} is too small to be a CPHD file", path.display());
        }
        let mut words = vec![0u32; file_len.div_ceil(4)];
        let byte_slice: &mut [u8] = bytemuck::cast_slice_mut(&mut words);
        file.read_exact(&mut byte_slice[..file_len])?;
        let buf = &byte_slice[..file_len];
        if &buf[0..4] != b"CPHD" {
            bail!("{} is not a valid CPHD file", path.display());
        }
        let version = read_u32_le(buf, 4);
        if version != 1 {
            bail!("unsupported CPHD version {version}");
        }
        let n_folds = read_u32_le(buf, 8) as usize;
        let prot_dim = read_u32_le(buf, 12) as usize;
        let molt5_dim = read_u32_le(buf, 16) as usize;
        let maccs_dim = read_u32_le(buf, 20) as usize;
        let hidden_dim = read_u32_le(buf, 24) as usize;
        let alpha = read_f32_le(buf, 28);
        let sbt_dim = molt5_dim + maccs_dim;
        let n_branches = 5 * n_folds;

        let mut pos = 64usize;
        let mut take = |elems: usize| -> Result<usize> {
            pos = align64(pos);
            let start = pos;
            pos += elems * 4;
            if pos > file_len {
                bail!("unexpected EOF in {}", path.display());
            }
            Ok(start / 4)
        };

        let w_prot_off = take(n_branches * hidden_dim * prot_dim)?;
        let w_sbt_off = take(n_branches * hidden_dim * sbt_dim)?;
        let b_dec_off = take(n_branches * hidden_dim)?;
        let w_out_off = take(n_branches * hidden_dim)?;
        let b_out_off = take(n_branches)?;
        let w_attn_off = take(n_folds * hidden_dim * hidden_dim)?;
        let b_attn_off = take(n_folds * hidden_dim)?;

        Ok(Self {
            path,
            words,
            n_folds,
            prot_dim,
            molt5_dim,
            maccs_dim,
            hidden_dim,
            alpha,
            w_prot_off,
            w_sbt_off,
            b_dec_off,
            w_out_off,
            b_out_off,
            w_attn_off,
            b_attn_off,
        })
    }

    #[inline]
    pub fn sbt_dim(&self) -> usize {
        self.molt5_dim + self.maccs_dim
    }
    #[inline]
    pub fn n_branches(&self) -> usize {
        5 * self.n_folds
    }
    #[inline]
    pub fn w_prot_all(&self) -> &[f32] {
        let n = self.n_branches() * self.hidden_dim * self.prot_dim;
        bytemuck::cast_slice(&self.words[self.w_prot_off..self.w_prot_off + n])
    }
    #[inline]
    pub fn w_sbt_all(&self) -> &[f32] {
        let n = self.n_branches() * self.hidden_dim * self.sbt_dim();
        bytemuck::cast_slice(&self.words[self.w_sbt_off..self.w_sbt_off + n])
    }
    #[inline]
    pub fn b_dec_all(&self) -> &[f32] {
        let n = self.n_branches() * self.hidden_dim;
        bytemuck::cast_slice(&self.words[self.b_dec_off..self.b_dec_off + n])
    }
    #[inline]
    pub fn w_out_all(&self) -> &[f32] {
        let n = self.n_branches() * self.hidden_dim;
        bytemuck::cast_slice(&self.words[self.w_out_off..self.w_out_off + n])
    }
    #[inline]
    pub fn b_out_all(&self) -> &[f32] {
        let n = self.n_branches();
        bytemuck::cast_slice(&self.words[self.b_out_off..self.b_out_off + n])
    }
    #[inline]
    pub fn w_attn_act(&self) -> &[f32] {
        let n = self.n_folds * self.hidden_dim * self.hidden_dim;
        bytemuck::cast_slice(&self.words[self.w_attn_off..self.w_attn_off + n])
    }
    #[inline]
    pub fn b_attn_act(&self) -> &[f32] {
        let n = self.n_folds * self.hidden_dim;
        bytemuck::cast_slice(&self.words[self.b_attn_off..self.b_attn_off + n])
    }
}

pub struct SubstrateCache {
    pub path: PathBuf,
    mmap: Mmap,
    pub n_entries: usize,
    pub molt5_dim: usize,
    pub maccs_dim: usize,
    strings_offset: usize,
    feats_offset: usize,
}

impl SubstrateCache {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file) }.with_context(|| format!("mmapping {}", path.display()))?;
        if mmap.len() < 64 || &mmap[0..4] != b"CSUB" {
            bail!("{} is not a valid CSUB file", path.display());
        }
        let version = read_u32_le(&mmap, 4);
        if version != 1 {
            bail!("unsupported CSUB version {version}");
        }
        let n_entries = read_u32_le(&mmap, 8) as usize;
        let molt5_dim = read_u32_le(&mmap, 12) as usize;
        let maccs_dim = read_u32_le(&mmap, 16) as usize;
        let strings_offset = read_u64_le(&mmap, 20) as usize;
        let feats_offset = read_u64_le(&mmap, 28) as usize;

        let feat_dim = molt5_dim + maccs_dim;
        if feats_offset + n_entries * feat_dim * 4 > mmap.len() {
            bail!("truncated CSUB feature table in {}", path.display());
        }
        Ok(Self {
            path,
            mmap,
            n_entries,
            molt5_dim,
            maccs_dim,
            strings_offset,
            feats_offset,
        })
    }

    #[inline]
    pub fn feat_dim(&self) -> usize {
        self.molt5_dim + self.maccs_dim
    }

    #[inline]
    fn key_bytes(&self, idx: usize) -> &[u8] {
        let rec = 64 + idx * 8;
        let off = read_u32_le(&self.mmap, rec) as usize;
        let len = read_u32_le(&self.mmap, rec + 4) as usize;
        &self.mmap[self.strings_offset + off..self.strings_offset + off + len]
    }

    #[inline]
    pub fn key_str(&self, idx: usize) -> &str {
        std::str::from_utf8(self.key_bytes(idx)).unwrap_or("")
    }

    #[inline]
    pub fn feat_at(&self, idx: usize) -> &[f32] {
        let fd = self.feat_dim();
        let byte_off = self.feats_offset + idx * fd * 4;
        bytemuck::cast_slice(&self.mmap[byte_off..byte_off + fd * 4])
    }

    pub fn get(&self, smiles: &str) -> Option<&[f32]> {
        let target = smiles.trim().as_bytes();
        let mut lo = 0usize;
        let mut hi = self.n_entries;
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            let kb = self.key_bytes(mid);
            match kb.cmp(target) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => {
                    let fd = self.feat_dim();
                    let byte_off = self.feats_offset + mid * fd * 4;
                    return Some(bytemuck::cast_slice(&self.mmap[byte_off..byte_off + fd * 4]));
                }
            }
        }
        None
    }

    pub fn save<P: AsRef<Path>>(path: P, mut entries: Vec<(String, Vec<f32>)>) -> Result<()> {
        use std::io::Write;
        entries.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
        entries.dedup_by(|a, b| a.0 == b.0);
        let n = entries.len();
        let mut file = File::create(path.as_ref())?;
        file.write_all(&[0u8; 64])?;
        let mut str_off = 0u32;
        for (s, _) in &entries {
            let b = s.as_bytes();
            file.write_all(&str_off.to_le_bytes())?;
            file.write_all(&(b.len() as u32).to_le_bytes())?;
            str_off += b.len() as u32;
        }
        let mut pos = 64 + n * 8;
        let pad1 = align64(pos) - pos;
        if pad1 > 0 {
            file.write_all(&vec![0u8; pad1])?;
            pos += pad1;
        }
        let strings_offset = pos as u64;
        for (s, _) in &entries {
            file.write_all(s.as_bytes())?;
            pos += s.len();
        }
        let pad2 = align64(pos) - pos;
        if pad2 > 0 {
            file.write_all(&vec![0u8; pad2])?;
            pos += pad2;
        }
        let feats_offset = pos as u64;
        for (_, feat) in &entries {
            if feat.len() != 935 {
                bail!("expected 935 features per substrate, got {}", feat.len());
            }
            file.write_all(bytemuck::cast_slice(feat))?;
        }
        use std::io::{Seek, SeekFrom};
        file.seek(SeekFrom::Start(0))?;
        let mut hdr = [0u8; 64];
        hdr[0..4].copy_from_slice(b"CSUB");
        hdr[4..8].copy_from_slice(&1u32.to_le_bytes());
        hdr[8..12].copy_from_slice(&(n as u32).to_le_bytes());
        hdr[12..16].copy_from_slice(&768u32.to_le_bytes());
        hdr[16..20].copy_from_slice(&167u32.to_le_bytes());
        hdr[20..28].copy_from_slice(&strings_offset.to_le_bytes());
        hdr[28..36].copy_from_slice(&feats_offset.to_le_bytes());
        file.write_all(&hdr)?;
        Ok(())
    }
}

/// Auto-discover a weight/cache file across explicit path, env var, executable sibling, biotools, and cluster cache.
pub fn discover_asset(explicit: Option<&Path>, weights_dir: Option<&Path>, filename: &str) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if p.exists() {
            return Ok(p.to_path_buf());
        }
        bail!("specified file does not exist: {}", p.display());
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(dir) = weights_dir {
        candidates.push(dir.join(filename));
    }
    if let Ok(dir) = std::env::var("CATAPRO_WEIGHTS_DIR") {
        candidates.push(PathBuf::from(dir).join(filename));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            candidates.push(parent.join(filename));
            candidates.push(parent.join("weights").join(filename));
            if let Some(gp) = parent.parent() {
                candidates.push(gp.join("weights").join(filename));
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        candidates.push(
            PathBuf::from(&home)
                .join(".cache/fastbio/catapro-fast")
                .join(filename),
        );
        candidates.push(
            PathBuf::from(&home)
                .join(".local/share/fastbio/catapro-fast/weights")
                .join(filename),
        );
    }

    for c in &candidates {
        if c.exists() {
            return Ok(c.clone());
        }
    }
    Err(anyhow!(
        "could not locate {filename}; pass --weights-dir or set CATAPRO_WEIGHTS_DIR (searched: {:?})",
        candidates
    ))
}
