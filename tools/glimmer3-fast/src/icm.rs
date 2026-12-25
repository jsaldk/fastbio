//! 100% binary-compatible Glimmer 3.02 Interpolated Context Model (`.icm`) reader,
//! writer, text dumper, and L1-cache-resident SoA evaluator.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

pub const ICM_VERSION: i32 = 200;
pub const ICM_HEADER_BYTES: usize = 150;
pub const MISSING_NODE: i8 = -2;
pub const LEAF_NODE: i8 = -1;

/// Single sparse node record matching Glimmer 3.02's 22-byte binary layout.
#[derive(Clone, Copy, Debug)]
pub struct SparseIcmNode {
    pub id: i32,
    pub log_probs: [f32; 4],
    pub mut_info_pos: i16,
    /// Optional mutual information (used only for `-t` text output).
    pub mut_info_val: f64,
}

/// Dense SoA tree for cache-friendly O(depth) evaluation.
/// `mut_pos` is 1 byte/node (~21.8 KB for depth=7 -> fits in L1 cache).
#[derive(Clone, Debug)]
pub struct IcmTree {
    pub mut_pos: Vec<i8>,
    pub log_probs: Vec<[f32; 4]>,
}

impl IcmTree {
    pub fn from_sparse(num_nodes: usize, sparse: &[SparseIcmNode]) -> io::Result<Self> {
        let mut mut_pos = vec![MISSING_NODE; num_nodes];
        let mut log_probs = vec![[0.0f32; 4]; num_nodes];
        for n in sparse {
            if n.id < 0 || (n.id as usize) >= num_nodes {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("ICM node id {} out of range 0..{}", n.id, num_nodes),
                ));
            }
            let idx = n.id as usize;
            mut_pos[idx] = if n.mut_info_pos < 0 {
                LEAF_NODE
            } else {
                n.mut_info_pos as i8
            };
            log_probs[idx] = n.log_probs;
        }
        if num_nodes == 0 || mut_pos[0] == MISSING_NODE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "ICM tree missing root node 0",
            ));
        }
        Ok(Self { mut_pos, log_probs })
    }

    /// Evaluate a full context window `ctx` (length >= `model_len - 1`) for `target` in `0..4`.
    #[inline(always)]
    pub fn score_full(&self, ctx: &[u8], target: u8) -> f64 {
        let mut nid = 0usize;
        let mp_slice = self.mut_pos.as_slice();
        let num_nodes = mp_slice.len();
        loop {
            // SAFETY: nid < num_nodes maintained by check below.
            let mp = unsafe { *mp_slice.get_unchecked(nid) };
            if mp < 0 {
                break;
            }
            let b = unsafe { *ctx.get_unchecked(mp as usize) } as usize;
            let child = (nid << 2) + 1 + b;
            if child >= num_nodes {
                break;
            }
            let cmp = unsafe { *mp_slice.get_unchecked(child) };
            if cmp == MISSING_NODE {
                break;
            }
            nid = child;
        }
        unsafe { (*self.log_probs.get_unchecked(nid))[target as usize] as f64 }
    }

    /// Evaluate a full context window directly from `bases` on the forward strand
    /// without copying into a temporary buffer.
    ///
    /// # Safety
    /// Caller must ensure `base_top >= ctx_len`, `base_top < bases.len()`,
    /// `target < 4`, and every non-negative `mut_pos[nid] < ctx_len`.
    #[inline(always)]
    pub unsafe fn score_full_fwd_unchecked(&self, bases: &[u8], base_top: usize, target: u8) -> f64 {
        let mut nid = 0usize;
        let mp_ptr = self.mut_pos.as_ptr();
        let num_nodes = self.mut_pos.len();
        let b_ptr = bases.as_ptr();
        loop {
            let mp = *mp_ptr.add(nid);
            if mp < 0 {
                break;
            }
            let b = *b_ptr.add(base_top - mp as usize) as usize;
            let child = (nid << 2) + 1 + b;
            if child >= num_nodes || *mp_ptr.add(child) == MISSING_NODE {
                break;
            }
            nid = child;
        }
        (*self.log_probs.get_unchecked(nid))[target as usize] as f64
    }

    /// Evaluate a full context window directly from `bases` on the reverse strand
    /// without copying into a temporary buffer.
    ///
    /// # Safety
    /// Caller must ensure `base_lo + ctx_len <= bases.len()`,
    /// `target < 4`, and every non-negative `mut_pos[nid] < ctx_len`.
    #[inline(always)]
    pub unsafe fn score_full_rev_unchecked(&self, bases: &[u8], base_lo: usize, target: u8) -> f64 {
        let mut nid = 0usize;
        let mp_ptr = self.mut_pos.as_ptr();
        let num_nodes = self.mut_pos.len();
        let b_ptr = bases.as_ptr();
        loop {
            let mp = *mp_ptr.add(nid);
            if mp < 0 {
                break;
            }
            let b = 3usize - (*b_ptr.add(base_lo + mp as usize) as usize);
            let child = (nid << 2) + 1 + b;
            if child >= num_nodes || *mp_ptr.add(child) == MISSING_NODE {
                break;
            }
            nid = child;
        }
        (*self.log_probs.get_unchecked(nid))[target as usize] as f64
    }

    /// Evaluate a partial context where only the last `avail` bases of the `model_len - 1`
    /// context exist (`ctx_tail` has length `avail`; position `mp` in the full window maps
    /// to `mp - (ctx_len - avail)` if `mp >= ctx_len - avail`).
    #[allow(dead_code)]
    #[inline]
    pub fn score_partial(&self, ctx_tail: &[u8], ctx_len: usize, target: u8) -> f64 {
        let avail = ctx_tail.len();
        if avail >= ctx_len {
            return self.score_full(&ctx_tail[avail - ctx_len..], target);
        }
        let min_pos = ctx_len - avail;
        let mut nid = 0usize;
        let num_nodes = self.mut_pos.len();
        loop {
            let mp = self.mut_pos[nid];
            if mp < 0 || (mp as usize) < min_pos {
                break;
            }
            let b = ctx_tail[(mp as usize) - min_pos] as usize;
            let child = (nid << 2) + 1 + b;
            if child >= num_nodes || self.mut_pos[child] == MISSING_NODE {
                break;
            }
            nid = child;
        }
        self.log_probs[nid][target as usize] as f64
    }
}

#[derive(Clone, Debug)]
pub struct IcmModel {
    pub model_len: usize,
    #[allow(dead_code)]
    pub model_depth: usize,
    pub periodicity: usize,
    #[allow(dead_code)]
    pub num_nodes: usize,
    pub trees: Vec<IcmTree>,
}

/// Number of nodes in a complete 4-ary tree of depth `d`: `(4^(d+1) - 1) / 3`.
pub fn max_nodes_for_depth(depth: usize) -> Option<usize> {
    if depth > 14 {
        return None;
    }
    let p = 1usize.checked_shl(((depth + 1) * 2) as u32)?;
    Some((p - 1) / 3)
}

impl IcmModel {
    pub fn read_file<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let f = File::open(path)?;
        let mut reader = BufReader::new(f);
        let mut data = Vec::new();
        reader.read_to_end(&mut data)?;
        Self::from_bytes(&data)
    }

    pub fn from_bytes(data: &[u8]) -> io::Result<Self> {
        if data.len() < ICM_HEADER_BYTES + 24 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "ICM file too short for header",
            ));
        }
        let read_i32 = |off: usize| -> i32 {
            i32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
        };
        let version = read_i32(ICM_HEADER_BYTES);
        let hdr_len = read_i32(ICM_HEADER_BYTES + 4);
        let model_len = read_i32(ICM_HEADER_BYTES + 8);
        let model_depth = read_i32(ICM_HEADER_BYTES + 12);
        let periodicity = read_i32(ICM_HEADER_BYTES + 16);
        let num_nodes = read_i32(ICM_HEADER_BYTES + 20);

        if version != ICM_VERSION || hdr_len != ICM_HEADER_BYTES as i32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Unsupported ICM binary header (version={}, hdr_len={})",
                    version, hdr_len
                ),
            ));
        }
        if model_len < 2 || model_depth < 1 || periodicity < 1 || num_nodes < 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Invalid ICM parameters: len={} depth={} period={} nodes={}",
                    model_len, model_depth, periodicity, num_nodes
                ),
            ));
        }
        let num_nodes_u = num_nodes as usize;
        let periodicity_u = periodicity as usize;

        let model_len_u = model_len as usize;
        let ctx_len = model_len_u - 1;
        let mut sparse_trees: Vec<Vec<SparseIcmNode>> = Vec::with_capacity(periodicity_u);
        let mut cur: Vec<SparseIcmNode> = Vec::new();
        let mut off = ICM_HEADER_BYTES + 24;
        let mut saw_eof = false;

        while off + 4 <= data.len() {
            let nid = read_i32(off);
            if nid == -1 {
                saw_eof = true;
                break;
            }
            if off + 22 > data.len() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "Truncated ICM node record",
                ));
            }
            if nid == 0 && !cur.is_empty() {
                sparse_trees.push(cur);
                cur = Vec::new();
            }
            let p0 = f32::from_le_bytes([data[off + 4], data[off + 5], data[off + 6], data[off + 7]]);
            let p1 = f32::from_le_bytes([data[off + 8], data[off + 9], data[off + 10], data[off + 11]]);
            let p2 = f32::from_le_bytes([data[off + 12], data[off + 13], data[off + 14], data[off + 15]]);
            let p3 = f32::from_le_bytes([data[off + 16], data[off + 17], data[off + 18], data[off + 19]]);
            let mut_pos = i16::from_le_bytes([data[off + 20], data[off + 21]]);
            if mut_pos >= 0 && (mut_pos as usize) >= ctx_len {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "ICM mut_info_pos {} out of range 0..{}",
                        mut_pos, ctx_len
                    ),
                ));
            }
            cur.push(SparseIcmNode {
                id: nid,
                log_probs: [p0, p1, p2, p3],
                mut_info_pos: mut_pos,
                mut_info_val: 0.0,
            });
            off += 22;
        }
        if !cur.is_empty() {
            sparse_trees.push(cur);
        }
        if !saw_eof && sparse_trees.len() != periodicity_u {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "ICM file missing EOF sentinel or incomplete trees",
            ));
        }
        if sparse_trees.len() != periodicity_u {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Expected {} ICM trees, found {}",
                    periodicity_u,
                    sparse_trees.len()
                ),
            ));
        }

        let mut trees = Vec::with_capacity(periodicity_u);
        for st in &sparse_trees {
            trees.push(IcmTree::from_sparse(num_nodes_u, st)?);
        }

        Ok(Self {
            model_len: model_len as usize,
            model_depth: model_depth as usize,
            periodicity: periodicity_u,
            num_nodes: num_nodes_u,
            trees,
        })
    }
}

/// Write sparse ICM trees in exact Glimmer 3.02 binary format.
pub fn write_icm_binary<W: Write>(
    writer: W,
    model_len: usize,
    model_depth: usize,
    periodicity: usize,
    num_nodes: usize,
    sparse_trees: &[Vec<SparseIcmNode>],
) -> io::Result<()> {
    let mut w = BufWriter::with_capacity(256 * 1024, writer);
    let mut hdr = [0u8; ICM_HEADER_BYTES];
    let hdr_str = format!(
        ">ver = 2.00  len = {}  depth = {}  periodicity = {}  nodes = {}\n",
        model_len, model_depth, periodicity, num_nodes
    );
    let copy_len = hdr_str.len().min(ICM_HEADER_BYTES - 1);
    hdr[..copy_len].copy_from_slice(&hdr_str.as_bytes()[..copy_len]);
    w.write_all(&hdr)?;

    w.write_all(&ICM_VERSION.to_le_bytes())?;
    w.write_all(&(ICM_HEADER_BYTES as i32).to_le_bytes())?;
    w.write_all(&(model_len as i32).to_le_bytes())?;
    w.write_all(&(model_depth as i32).to_le_bytes())?;
    w.write_all(&(periodicity as i32).to_le_bytes())?;
    w.write_all(&(num_nodes as i32).to_le_bytes())?;

    for tree in sparse_trees {
        for n in tree {
            w.write_all(&n.id.to_le_bytes())?;
            for &lp in &n.log_probs {
                w.write_all(&lp.to_le_bytes())?;
            }
            w.write_all(&n.mut_info_pos.to_le_bytes())?;
        }
    }
    w.write_all(&(-1i32).to_le_bytes())?;
    w.flush()
}

/// Write sparse ICM trees in Glimmer 3.02 `-t` text debugging format.
pub fn write_icm_text<W: Write>(
    writer: W,
    model_len: usize,
    model_depth: usize,
    periodicity: usize,
    num_nodes: usize,
    sparse_trees: &[Vec<SparseIcmNode>],
) -> io::Result<()> {
    let mut w = BufWriter::with_capacity(256 * 1024, writer);
    writeln!(
        w,
        "ver = 2.00  len = {}  depth = {}  periodicity = {}  nodes = {}",
        model_len, model_depth, periodicity, num_nodes
    )?;
    const BASES: [char; 4] = ['a', 'c', 'g', 't'];
    let ctx_len = model_len - 1;

    for (t_idx, tree) in sparse_trees.iter().enumerate() {
        // Build lookup from id -> mut_info_pos to reconstruct pattern string.
        let mut pos_by_id = vec![-2i16; num_nodes];
        for n in tree {
            if n.id >= 0 && (n.id as usize) < num_nodes {
                pos_by_id[n.id as usize] = n.mut_info_pos;
            }
        }
        for n in tree {
            let mut pat = vec!['-'; ctx_len];
            // Walk up to root to fill fixed context bases.
            let mut cur = n.id as usize;
            while cur > 0 {
                let parent = (cur - 1) / 4;
                let base_idx = (cur - 1) % 4;
                let p_mp = pos_by_id[parent];
                if p_mp >= 0 && (p_mp as usize) < ctx_len {
                    pat[p_mp as usize] = BASES[base_idx];
                }
                cur = parent;
            }
            if n.mut_info_pos >= 0 && (n.mut_info_pos as usize) < ctx_len {
                pat[n.mut_info_pos as usize] = '*';
            }
            let mut s = String::with_capacity(model_len + model_len / 3 + 2);
            for (i, &ch) in pat.iter().enumerate() {
                if periodicity == 3 && i > 0 {
                    // Codon boundary marker matching Glimmer 3.02 text output.
                    let dist_from_target = ctx_len - i;
                    let target_codon_pos = (t_idx + 2) % 3; // 0->2(3rd), 1->0(1st), 2->1(2nd)
                    if (target_codon_pos + 3 - (dist_from_target % 3)) % 3 == 2 {
                        s.push('|');
                    }
                }
                s.push(ch);
            }
            if periodicity == 3 && t_idx == 1 {
                s.push('|');
            }
            s.push('?');
            let p0 = n.log_probs[0].exp();
            let p1 = n.log_probs[1].exp();
            let p2 = n.log_probs[2].exp();
            let p3 = n.log_probs[3].exp();
            writeln!(
                w,
                "{:6}  {}  {:6.4}  {:5.3}  {:5.3}  {:5.3}  {:5.3}",
                n.id, s, n.mut_info_val, p0, p1, p2, p3
            )?;
        }
    }
    w.flush()
}
