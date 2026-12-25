use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

pub struct WeightPack {
    #[allow(dead_code)]
    pub model_type: u32,
    pub tensors: HashMap<String, (Vec<u32>, Vec<f32>)>,
}

fn read_u32_le<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}

impl WeightPack {
    pub fn load(path: &Path) -> Result<Self, String> {
        let f = File::open(path)
            .map_err(|e| format!("failed to open weight pack {}: {e}", path.display()))?;
        let mut r = BufReader::new(f);

        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)
            .map_err(|e| format!("failed reading header of {}: {e}", path.display()))?;
        if &magic != b"AM3D" {
            return Err(format!("invalid magic in {}", path.display()));
        }
        let version = read_u32_le(&mut r)?;
        if version != 1 {
            return Err(format!("unsupported .am3d version {version}"));
        }
        let model_type = read_u32_le(&mut r)?;
        let num_tensors = read_u32_le(&mut r)? as usize;

        let mut tensors = HashMap::with_capacity(num_tensors);
        for _ in 0..num_tensors {
            let name_len = read_u32_le(&mut r)? as usize;
            let mut name_buf = vec![0u8; name_len];
            r.read_exact(&mut name_buf).map_err(|e| e.to_string())?;
            let name = String::from_utf8(name_buf).map_err(|e| e.to_string())?;

            let ndim = read_u32_le(&mut r)? as usize;
            let mut dims = Vec::with_capacity(ndim);
            for _ in 0..ndim {
                dims.push(read_u32_le(&mut r)?);
            }
            let nbytes = read_u64_le(&mut r)? as usize;
            if !nbytes.is_multiple_of(4) {
                return Err(format!("tensor {name} byte size {nbytes} not multiple of 4"));
            }
            let nfloats = nbytes / 4;
            let mut data = vec![0.0f32; nfloats];
            let byte_slice = unsafe {
                std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut u8, nbytes)
            };
            r.read_exact(byte_slice).map_err(|e| e.to_string())?;
            tensors.insert(name, (dims, data));
        }

        Ok(Self {
            model_type,
            tensors,
        })
    }

    pub fn get(&self, name: &str) -> Result<&[f32], String> {
        self.tensors
            .get(name)
            .map(|(_, d)| d.as_slice())
            .ok_or_else(|| format!("missing tensor '{name}' in .am3d pack"))
    }
}
