use std::fs::File;
use std::io::Read;
use std::path::Path;

pub const GBIN_MAGIC: &[u8; 8] = b"GGRP0001";

#[derive(Clone, Debug)]
pub struct AtomMeta {
    pub chain: char,
    pub resseq: i32,
    pub icode: char,
    pub resname: [u8; 3],
    pub atom_name: String,
    pub element: u8,
}

#[derive(Clone, Debug)]
pub struct GraspGraph {
    pub n_nodes: usize,
    pub n_edges: usize,
    pub x: Vec<f32>,           // [n_nodes * 60]
    pub src: Vec<u32>,         // [n_edges]
    pub dst: Vec<u32>,         // [n_edges]
    pub edge_attr: Vec<f32>,   // [n_edges * 7]
    pub surf_mask: Vec<bool>,  // [n_nodes]
    pub atom_index: Vec<u32>,  // [n_nodes]
    pub coords: Vec<[f32; 3]>, // [n_nodes]
    pub meta: Vec<AtomMeta>,   // optional, empty when loaded from .gbin
}

/// Incoming-edge CSR representation with self-loops already normalized/appended
/// exactly matching PyG `GATv2Conv` (`remove_self_loops` + `add_self_loops(fill_value=[0,0,0,0,0,0,1])`).
#[derive(Clone, Debug)]
pub struct IncomingCsrGraph {
    pub n_nodes: usize,
    pub n_edges: usize,
    pub row_ptr: Vec<u32>,    // [n_nodes + 1]
    pub src: Vec<u32>,        // [n_edges]
    pub edge_attr: Vec<f32>,  // [n_edges * 7]
}

impl GraspGraph {
    /// Build incoming-edge CSR with self-loops normalized identically to PyG `GATv2Conv`.
    pub fn to_incoming_csr(&self) -> IncomingCsrGraph {
        let n = self.n_nodes;
        let mut counts = vec![1u32; n]; // +1 for self-loop on every node
        for e in 0..self.n_edges {
            let s = self.src[e] as usize;
            let d = self.dst[e] as usize;
            if s != d && d < n && s < n {
                counts[d] += 1;
            }
        }
        let mut row_ptr = vec![0u32; n + 1];
        for i in 0..n {
            row_ptr[i + 1] = row_ptr[i] + counts[i];
        }
        let total_edges = row_ptr[n] as usize;
        let mut src_out = vec![0u32; total_edges];
        let mut attr_out = vec![0.0f32; total_edges * 7];
        let mut cursor = row_ptr[..n].to_vec();

        // Insert non-self-loop edges
        for e in 0..self.n_edges {
            let s = self.src[e] as usize;
            let d = self.dst[e] as usize;
            if s != d && d < n && s < n {
                let pos = cursor[d] as usize;
                cursor[d] += 1;
                src_out[pos] = s as u32;
                let src_slice = &self.edge_attr[e * 7..(e + 1) * 7];
                attr_out[pos * 7..(pos + 1) * 7].copy_from_slice(src_slice);
            }
        }
        // Append self-loop (i -> i) with fill_value = [0, 0, 0, 0, 0, 0, 1]
        for (i, &c_pos) in cursor.iter().enumerate().take(n) {
            let pos = c_pos as usize;
            src_out[pos] = i as u32;
            attr_out[pos * 7 + 6] = 1.0;
        }

        IncomingCsrGraph {
            n_nodes: n,
            n_edges: total_edges,
            row_ptr,
            src: src_out,
            edge_attr: attr_out,
        }
    }

    /// Load an isolated PyG graph exported in `.gbin` binary format for exact parity testing.
    /// Format:
    ///   [0..8]   magic "GGRP0001"
    ///   [8..12]  u32 n_nodes
    ///   [12..16] u32 n_edges
    ///   x: f32[n_nodes * 60]
    ///   src: u32[n_edges]
    ///   dst: u32[n_edges]
    ///   edge_attr: f32[n_edges * 7]
    ///   surf_mask: u8[n_nodes]
    ///   atom_index: u32[n_nodes]
    ///   coords: f32[n_nodes * 3]
    pub fn from_gbin<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let mut f = File::open(path.as_ref())
            .map_err(|e| format!("Failed to open {}: {e}", path.as_ref().display()))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)
            .map_err(|e| format!("Failed to read {}: {e}", path.as_ref().display()))?;

        if buf.len() < 16 || &buf[0..8] != GBIN_MAGIC {
            return Err("Invalid .gbin magic".to_string());
        }
        let n_nodes = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
        let n_edges = u32::from_le_bytes(buf[12..16].try_into().unwrap()) as usize;

        let mut off = 16usize;
        let read_f32s = |buf: &[u8], off: &mut usize, count: usize| -> Result<Vec<f32>, String> {
            let bytes = count * 4;
            if *off + bytes > buf.len() {
                return Err("Truncated .gbin f32 array".to_string());
            }
            let mut v = Vec::with_capacity(count);
            for c in buf[*off..*off + bytes].chunks_exact(4) {
                v.push(f32::from_le_bytes(c.try_into().unwrap()));
            }
            *off += bytes;
            Ok(v)
        };
        let read_u32s = |buf: &[u8], off: &mut usize, count: usize| -> Result<Vec<u32>, String> {
            let bytes = count * 4;
            if *off + bytes > buf.len() {
                return Err("Truncated .gbin u32 array".to_string());
            }
            let mut v = Vec::with_capacity(count);
            for c in buf[*off..*off + bytes].chunks_exact(4) {
                v.push(u32::from_le_bytes(c.try_into().unwrap()));
            }
            *off += bytes;
            Ok(v)
        };

        let x = read_f32s(&buf, &mut off, n_nodes * 60)?;
        let src = read_u32s(&buf, &mut off, n_edges)?;
        let dst = read_u32s(&buf, &mut off, n_edges)?;
        let edge_attr = read_f32s(&buf, &mut off, n_edges * 7)?;
        if off + n_nodes > buf.len() {
            return Err("Truncated .gbin surf_mask".to_string());
        }
        let surf_mask: Vec<bool> = buf[off..off + n_nodes].iter().map(|&b| b != 0).collect();
        off += n_nodes;
        let atom_index = read_u32s(&buf, &mut off, n_nodes)?;
        let coords_flat = read_f32s(&buf, &mut off, n_nodes * 3)?;
        let mut coords = Vec::with_capacity(n_nodes);
        for c in coords_flat.chunks_exact(3) {
            coords.push([c[0], c[1], c[2]]);
        }

        Ok(GraspGraph {
            n_nodes,
            n_edges,
            x,
            src,
            dst,
            edge_attr,
            surf_mask,
            atom_index,
            coords,
            meta: Vec::new(),
        })
    }
}
