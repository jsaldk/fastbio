use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Result as IoResult};
use std::path::Path;

pub const MAGIC: &[u8; 8] = b"GRSP0001";
pub const HEADER_SIZE: usize = 64;
pub const ENTRY_SIZE: usize = 96;

pub const INPUT_DIM: usize = 60;
pub const HIDDEN_DIM: usize = 64;
pub const OUTPUT_DIM: usize = 2;
pub const NUM_LAYERS: usize = 12;
pub const NUM_HEADS: usize = 4;
pub const HEAD_DIM: usize = 16;
pub const EDGE_DIM: usize = 7;

#[derive(Clone, Debug)]
pub struct GatLayerWeights {
    pub att: [f32; HIDDEN_DIM],                  // [4, 16] flattened
    pub aggr_w: Vec<f32>,                        // [16, 32]
    pub aggr_b: [f32; HEAD_DIM],                 // [16]
    pub lin_l_w: Vec<f32>,                       // [64, 64]
    pub lin_r_w: Vec<f32>,                       // [64, 64]
    pub lin_edge_w: Vec<f32>,                    // [64, 7]
    pub norm_w: [f32; HIDDEN_DIM],               // [64]
    pub norm_b: [f32; HIDDEN_DIM],               // [64]
}

#[derive(Clone, Debug)]
pub struct LinearLayer {
    pub out_dim: usize,
    pub in_dim: usize,
    pub weight: Vec<f32>, // [out_dim, in_dim]
    pub bias: Vec<f32>,   // [out_dim]
}

#[derive(Clone, Debug)]
pub struct GraspWeights {
    pub pre_norm_w: [f32; INPUT_DIM],
    pub pre_norm_b: [f32; INPUT_DIM],
    pub enc0_w: Vec<f32>, // [64, 60]
    pub enc1_w: [f32; HIDDEN_DIM],
    pub enc1_b: [f32; HIDDEN_DIM],
    pub enc3_w: Vec<f32>, // [64, 64]
    pub enc4_w: [f32; HIDDEN_DIM],
    pub enc4_b: [f32; HIDDEN_DIM],
    pub layers: Vec<GatLayerWeights>, // 12 layers
    pub decoder: Vec<LinearLayer>,    // 6 linear layers: 832->256->128->64->32->16->2
}

fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

impl GraspWeights {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let mut f = File::open(path.as_ref())
            .map_err(|e| format!("Failed to open weights {}: {e}", path.as_ref().display()))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)
            .map_err(|e| format!("Failed to read weights: {e}"))?;

        if buf.len() < HEADER_SIZE {
            return Err("Weight file too small".to_string());
        }
        if &buf[0..8] != MAGIC {
            return Err("Invalid .grsp magic header".to_string());
        }
        let version = read_u32_le(&buf, 8);
        if version != 1 {
            return Err(format!("Unsupported .grsp version {version}"));
        }
        let num_tensors = read_u32_le(&buf, 12) as usize;
        let input_dim = read_u32_le(&buf, 16) as usize;
        let hidden_dim = read_u32_le(&buf, 20) as usize;
        let output_dim = read_u32_le(&buf, 24) as usize;
        let num_layers = read_u32_le(&buf, 28) as usize;
        let num_heads = read_u32_le(&buf, 32) as usize;
        let edge_dim = read_u32_le(&buf, 36) as usize;

        if (input_dim, hidden_dim, output_dim, num_layers, num_heads, edge_dim)
            != (INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM, NUM_LAYERS, NUM_HEADS, EDGE_DIM)
        {
            return Err(format!(
                "Unexpected model dims: ({input_dim},{hidden_dim},{output_dim},{num_layers},{num_heads},{edge_dim})"
            ));
        }

        let mut map: HashMap<String, Vec<f32>> = HashMap::with_capacity(num_tensors);
        for i in 0..num_tensors {
            let off = HEADER_SIZE + i * ENTRY_SIZE;
            if off + ENTRY_SIZE > buf.len() {
                return Err("Truncated tensor table".to_string());
            }
            let name_raw = &buf[off..off + 64];
            let end = name_raw.iter().position(|&b| b == 0).unwrap_or(64);
            let name = std::str::from_utf8(&name_raw[..end])
                .map_err(|e| format!("Invalid UTF-8 tensor name: {e}"))?
                .to_string();
            let data_off = read_u64_le(&buf, off + 84) as usize;
            let num_elem = read_u32_le(&buf, off + 92) as usize;
            let byte_len = num_elem * 4;
            if data_off + byte_len > buf.len() {
                return Err(format!("Truncated tensor payload for {name}"));
            }
            let mut vals = Vec::with_capacity(num_elem);
            let slice = &buf[data_off..data_off + byte_len];
            for chunk in slice.chunks_exact(4) {
                vals.push(f32::from_le_bytes(chunk.try_into().unwrap()));
            }
            map.insert(name, vals);
        }

        let take = |map: &mut HashMap<String, Vec<f32>>, k: &str, expected: usize| -> Result<Vec<f32>, String> {
            let v = map.remove(k).ok_or_else(|| format!("Missing tensor {k}"))?;
            if v.len() != expected {
                return Err(format!("Tensor {k} has {} elements, expected {expected}", v.len()));
            }
            Ok(v)
        };
        let take_arr60 = |map: &mut HashMap<String, Vec<f32>>, k: &str| -> Result<[f32; 60], String> {
            let v = take(map, k, 60)?;
            Ok(v.try_into().unwrap())
        };
        let take_arr64 = |map: &mut HashMap<String, Vec<f32>>, k: &str| -> Result<[f32; 64], String> {
            let v = take(map, k, 64)?;
            Ok(v.try_into().unwrap())
        };
        let take_arr16 = |map: &mut HashMap<String, Vec<f32>>, k: &str| -> Result<[f32; 16], String> {
            let v = take(map, k, 16)?;
            Ok(v.try_into().unwrap())
        };

        let pre_norm_w = take_arr60(&mut map, "pre_norm.weight")?;
        let pre_norm_b = take_arr60(&mut map, "pre_norm.bias")?;
        let enc0_w = take(&mut map, "encoder.0.weight", 64 * 60)?;
        let enc1_w = take_arr64(&mut map, "encoder.1.weight")?;
        let enc1_b = take_arr64(&mut map, "encoder.1.bias")?;
        let enc3_w = take(&mut map, "encoder.3.weight", 64 * 64)?;
        let enc4_w = take_arr64(&mut map, "encoder.4.weight")?;
        let enc4_b = take_arr64(&mut map, "encoder.4.bias")?;

        let mut layers = Vec::with_capacity(NUM_LAYERS);
        for l in 0..NUM_LAYERS {
            let p = format!("message_layers.{l}");
            layers.push(GatLayerWeights {
                att: take_arr64(&mut map, &format!("{p}.GAT.att"))?,
                aggr_w: take(&mut map, &format!("{p}.GAT.aggr_module.lin.weight"), 16 * 32)?,
                aggr_b: take_arr16(&mut map, &format!("{p}.GAT.aggr_module.lin.bias"))?,
                lin_l_w: take(&mut map, &format!("{p}.GAT.lin_l.weight"), 64 * 64)?,
                lin_r_w: take(&mut map, &format!("{p}.GAT.lin_r.weight"), 64 * 64)?,
                lin_edge_w: take(&mut map, &format!("{p}.GAT.lin_edge.weight"), 64 * 7)?,
                norm_w: take_arr64(&mut map, &format!("{p}.norm.weight"))?,
                norm_b: take_arr64(&mut map, &format!("{p}.norm.bias"))?,
            });
        }

        let dec_specs: [(usize, usize, usize); 6] = [
            (0, 256, 832),
            (2, 128, 256),
            (4, 64, 128),
            (6, 32, 64),
            (8, 16, 32),
            (10, 2, 16),
        ];
        let mut decoder = Vec::with_capacity(6);
        for (idx, out_d, in_d) in dec_specs {
            decoder.push(LinearLayer {
                out_dim: out_d,
                in_dim: in_d,
                weight: take(&mut map, &format!("decoder.{idx}.weight"), out_d * in_d)?,
                bias: take(&mut map, &format!("decoder.{idx}.bias"), out_d)?,
            });
        }

        Ok(GraspWeights {
            pre_norm_w,
            pre_norm_b,
            enc0_w,
            enc1_w,
            enc1_b,
            enc3_w,
            enc4_w,
            enc4_b,
            layers,
            decoder,
        })
    }
}

pub fn default_weights_path() -> IoResult<std::path::PathBuf> {
    if let Ok(p) = std::env::var("GRASP_FAST_WEIGHTS") {
        let pb = std::path::PathBuf::from(p);
        if pb.is_file() {
            return Ok(pb);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let c1 = dir.join("../weights/grasp_full_cv0.grsp");
            if c1.is_file() {
                return Ok(c1);
            }
            let c2 = dir.join("grasp_full_cv0.grsp");
            if c2.is_file() {
                return Ok(c2);
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        return Ok(std::path::PathBuf::from(home)
            .join(".cache/fastbio/grasp-fast/grasp_full_cv0.grsp"));
    }
    Ok(std::path::PathBuf::from("grasp_full_cv0.grsp"))
}
