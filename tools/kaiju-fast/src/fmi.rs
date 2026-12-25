// Copyright (c) 2026 jsaldk
// Licensed under GPL-3.0-or-later

use rayon::prelude::*;
use std::ffi::CStr;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::os::raw::c_char;
use std::path::Path;
use std::ptr;

pub const MAX_FAST_ALEN: usize = 24;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct KaijuBlock128 {
    pub bwt_lo: [u8; 64],
    pub occ_mid: [u16; MAX_FAST_ALEN],
    pub _pad: [u8; 16],
    pub bwt_hi: [u8; 64],
}

impl Default for KaijuBlock128 {
    fn default() -> Self {
        Self {
            bwt_lo: [0xFFu8; 64],
            occ_mid: [0u16; MAX_FAST_ALEN],
            _pad: [0u8; 16],
            bwt_hi: [0xFFu8; 64],
        }
    }
}

#[repr(C)]
pub struct KaijuFastFmi {
    pub blocks: *const KaijuBlock128,
    pub super_occ: *const u64,
    pub c_starts: *const u64,
    pub lut32: *const u32,
    pub lut64: *const u64,
    pub bitset6: *const u8,
    pub sym2lut: *const u8,
    pub bwtlen: u64,
    pub alen: u32,
    pub lut_k: u32,
    pub lut_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct KaijuMatch {
    pub start: u64,
    pub len: u32,
    pub qi: i32,
    pub ql: i32,
}

extern "C" {
    pub fn kaiju_simd_backend_name() -> *const c_char;
    pub fn kaiju_fmi_bwt_at(f: *const KaijuFastFmi, k: u64) -> u8;
    pub fn kaiju_fmi_occ(f: *const KaijuFastFmi, c: u8, k: u64) -> u64;
    pub fn kaiju_fmi_lf_current(f: *const KaijuFastFmi, k: u64, out_c: *mut u8) -> u64;
    pub fn kaiju_fmi_occ_all(f: *const KaijuFastFmi, k: u64, out_occ: *mut u64);
    pub fn kaiju_fmi_update_si(
        f: *const KaijuFastFmi,
        c: u8,
        si0: u64,
        si1: u64,
        out0: *mut u64,
        out1: *mut u64,
    ) -> u64;
    pub fn kaiju_fmi_bwt_mask_small(f: *const KaijuFastFmi, si0: u64, si1: u64) -> u32;
    pub fn kaiju_fmi_get_suffix_batch(
        f: *const KaijuFastFmi,
        sa: *const u8,
        chpt_exp: u32,
        nbytes: u32,
        pbits: u32,
        check_mask: u64,
        nseq_bias: u64,
        ks: *const u64,
        out_iseq: *mut u32,
        count: usize,
    );
    pub fn kaiju_fmi_build_bitset6_branch(
        f: *const KaijuFastFmi,
        lut2sym: *const u8,
        lut4_32: *const u32,
        lut4_64: *const u64,
        a0: u32,
        out_branch_400k: *mut u8,
        out_lut5_32: *mut u32,
        out_lut5_64: *mut u64,
    );
    pub fn kaiju_fmi_greedy_exact(
        f: *const KaijuFastFmi,
        seq: *const u8,
        len: i32,
        min_l: i32,
        out: *mut KaijuMatch,
        max_out: usize,
    ) -> usize;
    pub fn kaiju_fmi_max_matches(
        f: *const KaijuFastFmi,
        seq: *const u8,
        len: i32,
        min_l: i32,
        max_matches: i32,
        stop_j_if_empty: i32,
        out: *mut KaijuMatch,
        max_out: usize,
    ) -> usize;
    pub fn kaiju_fmi_extend_with_start(
        f: *const KaijuFastFmi,
        seq: *const u8,
        len: i32,
        min_l: i32,
        si0: u64,
        si1: u64,
        offset: i32,
        out: *mut KaijuMatch,
    ) -> i32;
    pub fn kaiju_dna_to_2bit_pair(dna: *const u8, len: usize, fwd: *mut u8, rc: *mut u8);
}

pub fn simd_backend_name() -> &'static str {
    unsafe {
        CStr::from_ptr(kaiju_simd_backend_name())
            .to_str()
            .unwrap_or("scalar")
    }
}

struct GenericFmi {
    bwt: Vec<u8>,
    c_starts: Vec<u64>,
    super_occ: Vec<u64>,
    block_occ: Vec<u16>,
    alen: usize,
}

impl GenericFmi {
    fn occ(&self, c: u8, k: u64) -> u64 {
        let cu = c as usize;
        let ku = k as usize;
        let blk = ku >> 8;
        let sup = ku >> 16;
        let mut val =
            self.super_occ[sup * self.alen + cu] + self.block_occ[blk * self.alen + cu] as u64;
        let start = blk << 8;
        for &sym in &self.bwt[start..ku] {
            if sym == c {
                val += 1;
            }
        }
        val
    }

    fn lf_current(&self, k: u64) -> (u8, u64) {
        let c = self.bwt[k as usize];
        (c, self.occ(c, k))
    }
}

pub struct KaijuIndex {
    pub bwtlen: u64,
    pub nseq: usize,
    pub alen: usize,
    pub trans: [u8; 128],
    pub sym_to_aa: [u8; 32], // maps BWT symbol index -> uppercase ASCII AA or 0

    // Suffix array checkpoints
    pub chpt_exp: u32,
    pub nbytes: usize,
    pub pbits: u32,
    pub check: u64,
    pub sa: Vec<u8>,
    pub ids: Vec<String>,
    pub seq_taxon_ids: Vec<u64>,

    // Fast cache-line-aligned FMI (when alen <= MAX_FAST_ALEN)
    blocks: Vec<KaijuBlock128>,
    super_occ: Vec<u64>,
    c_starts: Vec<u64>,
    lut32: Vec<u32>,
    lut64: Vec<u64>,
    bitset6: Vec<u8>,
    sym2lut: [u8; 256],
    lut_k: u32,
    lut_stride: u32,

    // Generic fallback for alen > MAX_FAST_ALEN
    generic: Option<GenericFmi>,
}

unsafe impl Sync for KaijuIndex {}
unsafe impl Send for KaijuIndex {}

fn read_exact_i32<R: Read>(r: &mut R, ctx: &str) -> Result<i32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)
        .map_err(|e| format!("Corrupt or truncated FMI while reading {}: {}", ctx, e))?;
    Ok(i32::from_ne_bytes(b))
}

fn read_exact_i64<R: Read>(r: &mut R, ctx: &str) -> Result<i64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)
        .map_err(|e| format!("Corrupt or truncated FMI while reading {}: {}", ctx, e))?;
    Ok(i64::from_ne_bytes(b))
}

fn read_exact_u8<R: Read>(r: &mut R, ctx: &str) -> Result<u8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)
        .map_err(|e| format!("Corrupt or truncated FMI while reading {}: {}", ctx, e))?;
    Ok(b[0])
}

pub fn build_translation_table(alphabet: &[u8], case_sens: bool) -> [u8; 128] {
    let dummy = if alphabet.is_empty() {
        0u8
    } else {
        (alphabet.len() - 1) as u8
    };
    let mut tab = [0xFFu8; 128];
    tab[0] = 0;
    for i in 1..128usize {
        if (i as u8).is_ascii_alphabetic() {
            tab[i] = dummy;
        }
    }
    if !case_sens {
        for (idx, &ch) in alphabet.iter().enumerate() {
            let up = ch.to_ascii_uppercase() as usize;
            let lo = ch.to_ascii_lowercase() as usize;
            if up < 128 {
                tab[up] = idx as u8;
            }
            if lo < 128 {
                tab[lo] = idx as u8;
            }
        }
    } else {
        for (idx, &ch) in alphabet.iter().enumerate() {
            if (ch as usize) < 128 {
                tab[ch as usize] = idx as u8;
            }
        }
    }
    tab
}

pub fn parse_seq_taxon_id(id: &str) -> Option<u64> {
    let s = match id.find('_') {
        Some(pos) => &id[pos + 1..],
        None => id,
    };
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    let start = i;
    let mut val: u64 = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        val = val.checked_mul(10)?.checked_add((bytes[i] - b'0') as u64)?;
        i += 1;
    }
    if i == start {
        return Some(0);
    }
    Some(val)
}

impl KaijuIndex {
    pub fn load(path: &Path, parse_taxon_ids: bool, num_threads: usize) -> Result<Self, String> {
        let file = File::open(path)
            .map_err(|e| format!("Could not open file {}: {}", path.display(), e))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("Failed to stat {}: {}", path.display(), e))?
            .len();
        let mut r = BufReader::with_capacity(4 * 1024 * 1024, file);

        // 1. BWT header
        let bwt_len_i = read_exact_i64(&mut r, "BWT len")?;
        let nseq_i = read_exact_i32(&mut r, "BWT nseq")?;
        let alen_i = read_exact_i32(&mut r, "BWT alen")?;
        if bwt_len_i <= 0 || nseq_i <= 0 || alen_i <= 1 || alen_i > 128 {
            return Err(format!(
                "Invalid FMI header in {}: len={}, nseq={}, alen={}",
                path.display(),
                bwt_len_i,
                nseq_i,
                alen_i
            ));
        }
        let bwtlen = bwt_len_i as u64;
        let nseq = nseq_i as usize;
        let alen = alen_i as usize;
        if bwtlen > file_len.saturating_mul(2) + 1024 {
            return Err(format!(
                "Corrupt FMI {}: declared bwtlen={} exceeds file size {}",
                path.display(),
                bwtlen,
                file_len
            ));
        }

        let mut alphabet = vec![0u8; alen];
        r.read_exact(&mut alphabet)
            .map_err(|e| format!("Corrupt FMI {}: alphabet: {}", path.display(), e))?;

        let mut sym_to_aa = [0u8; 32];
        for (idx, &ch) in alphabet.iter().enumerate() {
            if idx < 32 {
                sym_to_aa[idx] = ch.to_ascii_uppercase();
            }
        }

        // 2. SA header
        let sa_len = read_exact_i64(&mut r, "SA len")?;
        let ncheck_i = read_exact_i64(&mut r, "SA ncheck")?;
        let chpt_exp_i = read_exact_i32(&mut r, "SA chpt_exp")?;
        let nbytes_i = read_exact_i32(&mut r, "SA nbytes")?;
        let _sbits = read_exact_i32(&mut r, "SA sbits")?;
        let pbits_i = read_exact_i32(&mut r, "SA pbits")?;
        let _mask_i = read_exact_i64(&mut r, "SA mask")?;
        let check_i = read_exact_i64(&mut r, "SA check")?;
        let sa_nseq_i = read_exact_i32(&mut r, "SA nseq")?;

        if sa_len != bwt_len_i
            || sa_nseq_i != nseq_i
            || ncheck_i < 0
            || chpt_exp_i < 0
            || chpt_exp_i > 30
            || nbytes_i <= 0
            || nbytes_i > 8
            || pbits_i < 0
            || pbits_i > 62
        {
            return Err(format!(
                "Invalid SA header in {}: sa_len={}, ncheck={}, chpt_exp={}, nbytes={}, pbits={}",
                path.display(),
                sa_len,
                ncheck_i,
                chpt_exp_i,
                nbytes_i,
                pbits_i
            ));
        }
        let ncheck = ncheck_i as usize;
        let nbytes = nbytes_i as usize;
        let sa_body_bytes = ncheck
            .checked_mul(nbytes)
            .ok_or_else(|| format!("SA size overflow in {}", path.display()))?;
        if (sa_body_bytes as u64) > file_len {
            return Err(format!(
                "Corrupt FMI {}: SA body ({} bytes) exceeds file size {}",
                path.display(),
                sa_body_bytes,
                file_len
            ));
        }

        // Sequence IDs
        let mut ids = Vec::with_capacity(if parse_taxon_ids { 0 } else { nseq });
        let mut seq_taxon_ids = Vec::with_capacity(if parse_taxon_ids { nseq } else { 0 });
        let mut id_buf = [0u8; 256];
        for _ in 0..nseq {
            let slen = read_exact_u8(&mut r, "SA id len")? as usize;
            r.read_exact(&mut id_buf[..slen])
                .map_err(|e| format!("Corrupt FMI {}: SA id: {}", path.display(), e))?;
            let s = String::from_utf8_lossy(&id_buf[..slen]);
            if parse_taxon_ids {
                seq_taxon_ids.push(parse_seq_taxon_id(&s).unwrap_or(u64::MAX));
            } else {
                ids.push(s.into_owned());
            }
        }

        // Skip seqTermOrder ([i32; nseq]) and seqlengths ([i64; nseq]) via seek_relative
        let skip_bytes = nseq
            .checked_mul(4 + 8)
            .ok_or_else(|| format!("Metadata size overflow in {}", path.display()))?;
        r.seek(SeekFrom::Current(skip_bytes as i64))
            .map_err(|e| format!("Corrupt FMI {}: SA seek failed: {}", path.display(), e))?;

        // SA checkpoint body
        let mut sa = vec![0u8; sa_body_bytes];
        r.read_exact(&mut sa)
            .map_err(|e| format!("Corrupt FMI {}: SA body: {}", path.display(), e))?;

        // 3. FMI block
        let fmi_alen_i = read_exact_i32(&mut r, "FMI alen")?;
        let fmi_bwtlen_i = read_exact_i64(&mut r, "FMI bwtlen")?;
        let n1_i = read_exact_i32(&mut r, "FMI N1")?;
        let n2_i = read_exact_i32(&mut r, "FMI N2")?;
        if fmi_alen_i != alen_i || fmi_bwtlen_i != bwt_len_i || n1_i <= 0 || n2_i <= 0 {
            return Err(format!(
                "Invalid FMI metadata in {}: fmi_alen={}, fmi_bwtlen={}, N1={}, N2={}",
                path.display(),
                fmi_alen_i,
                fmi_bwtlen_i,
                n1_i,
                n2_i
            ));
        }
        let n1 = n1_i as usize;
        let n2 = n2_i as usize;

        let idx1_bytes = n1
            .checked_mul(alen)
            .and_then(|v| v.checked_mul(8))
            .ok_or_else(|| format!("index1 size overflow in {}", path.display()))?;
        let idx2_bytes = n2
            .checked_mul(alen)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| format!("index2 size overflow in {}", path.display()))?;
        let start_lcode_bytes = (alen + 1) * 4;
        let cur_pos = r.stream_position().map_err(|e| e.to_string())?;
        let needed_tail = bwtlen
            .saturating_add(idx1_bytes as u64)
            .saturating_add(idx2_bytes as u64)
            .saturating_add(start_lcode_bytes as u64);
        if cur_pos.saturating_add(needed_tail) > file_len {
            return Err(format!(
                "Corrupt or truncated FMI {}: expected at least {} bytes, file has {}",
                path.display(),
                cur_pos.saturating_add(needed_tail),
                file_len
            ));
        }

        // Read compact-recoded BWT bytes
        let mut raw_bwt = vec![0u8; bwtlen as usize];
        r.read_exact(&mut raw_bwt)
            .map_err(|e| format!("Corrupt FMI {}: BWT array: {}", path.display(), e))?;

        // Fast O(1) seek past index1 and index2 (validated against file_len above)
        r.seek(SeekFrom::Current((idx1_bytes + idx2_bytes) as i64))
            .map_err(|e| format!("Corrupt FMI {}: seek past index1/2: {}", path.display(), e))?;

        // Read startLcode ([alen + 1] i32)
        let mut start_lcode = vec![0i32; alen + 1];
        for slot in &mut start_lcode {
            *slot = read_exact_i32(&mut r, "startLcode")?;
        }
        if start_lcode[0] != 0 || start_lcode[alen] != 256 {
            return Err(format!(
                "Corrupt FMI {}: invalid startLcode bounds ({}..{})",
                path.display(),
                start_lcode[0],
                start_lcode[alen]
            ));
        }
        let mut lcode = [0u8; 256];
        for a in 0..alen {
            let lo = start_lcode[a];
            let hi = start_lcode[a + 1];
            if lo < 0 || hi > 256 || lo >= hi {
                return Err(format!(
                    "Corrupt FMI {}: invalid startLcode range [{}..{}) for symbol {}",
                    path.display(),
                    lo,
                    hi,
                    a
                ));
            }
            for k in (lo as usize)..(hi as usize) {
                lcode[k] = a as u8;
            }
        }

        let trans = build_translation_table(&alphabet, false);

        if alen <= MAX_FAST_ALEN {
            // Use up to 8 threads for index prep (avoids Rayon pool startup overhead for -z 1)
            let build_threads = num_threads.clamp(1, 16);
            let (blocks, super_occ, c_starts, lut32, lut64, bitset6, sym2lut, lut_k, lut_stride) =
                if build_threads == 1 {
                    build_fast_fmi_serial(&raw_bwt, &lcode, alen, &alphabet, &trans)
                } else {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(build_threads)
                        .build()
                        .map_err(|e| format!("Failed to create thread pool: {}", e))?;
                    pool.install(|| build_fast_fmi_parallel(&raw_bwt, &lcode, alen, &alphabet, &trans))
                };
            drop(raw_bwt);

            Ok(Self {
                bwtlen,
                nseq,
                alen,
                trans,
                sym_to_aa,
                chpt_exp: chpt_exp_i as u32,
                nbytes,
                pbits: pbits_i as u32,
                check: check_i as u64,
                sa,
                ids,
                seq_taxon_ids,
                blocks,
                super_occ,
                c_starts,
                lut32,
                lut64,
                bitset6,
                sym2lut,
                lut_k,
                lut_stride,
                generic: None,
            })
        } else {
            for b in &mut raw_bwt {
                *b = lcode[*b as usize];
            }
            let generic = build_generic_fmi(raw_bwt, alen);
            let c_starts = generic.c_starts.clone();
            Ok(Self {
                bwtlen,
                nseq,
                alen,
                trans,
                sym_to_aa,
                chpt_exp: chpt_exp_i as u32,
                nbytes,
                pbits: pbits_i as u32,
                check: check_i as u64,
                sa,
                ids,
                seq_taxon_ids,
                blocks: Vec::new(),
                super_occ: Vec::new(),
                c_starts,
                lut32: Vec::new(),
                lut64: Vec::new(),
                bitset6: Vec::new(),
                sym2lut: [255u8; 256],
                lut_k: 0,
                lut_stride: 0,
                generic: Some(generic),
            })
        }
    }

    #[inline]
    pub fn as_c_fmi(&self) -> KaijuFastFmi {
        KaijuFastFmi {
            blocks: self.blocks.as_ptr(),
            super_occ: self.super_occ.as_ptr(),
            c_starts: self.c_starts.as_ptr(),
            lut32: if self.lut32.is_empty() {
                ptr::null()
            } else {
                self.lut32.as_ptr()
            },
            lut64: if self.lut64.is_empty() {
                ptr::null()
            } else {
                self.lut64.as_ptr()
            },
            bitset6: if self.bitset6.is_empty() {
                ptr::null()
            } else {
                self.bitset6.as_ptr()
            },
            sym2lut: self.sym2lut.as_ptr(),
            bwtlen: self.bwtlen,
            alen: self.alen as u32,
            lut_k: self.lut_k,
            lut_stride: self.lut_stride,
        }
    }

    #[inline]
    pub fn is_fast(&self) -> bool {
        self.generic.is_none()
    }

    #[inline]
    pub fn bwt_at(&self, k: u64) -> u8 {
        if let Some(ref g) = self.generic {
            g.bwt[k as usize]
        } else {
            let cf = self.as_c_fmi();
            unsafe { kaiju_fmi_bwt_at(&cf, k) }
        }
    }

    #[inline]
    pub fn occ_single(&self, c: u8, k: u64) -> u64 {
        if let Some(ref g) = self.generic {
            g.occ(c, k)
        } else {
            let cf = self.as_c_fmi();
            unsafe { kaiju_fmi_occ(&cf, c, k) }
        }
    }

    #[inline]
    pub fn update_si(&self, c: u8, si0: u64, si1: u64) -> Option<(u64, u64)> {
        if let Some(ref g) = self.generic {
            let n0 = g.occ(c, si0);
            let n1 = g.occ(c, si1);
            if n0 < n1 {
                Some((n0, n1))
            } else {
                None
            }
        } else {
            let cf = self.as_c_fmi();
            let mut n0 = 0u64;
            let mut n1 = 0u64;
            let len = unsafe { kaiju_fmi_update_si(&cf, c, si0, si1, &mut n0, &mut n1) };
            if len > 0 {
                Some((n0, n1))
            } else {
                None
            }
        }
    }

    #[inline]
    pub fn bwt_mask_small(&self, si0: u64, si1: u64) -> u32 {
        if self.generic.is_some() {
            u32::MAX
        } else {
            let cf = self.as_c_fmi();
            unsafe { kaiju_fmi_bwt_mask_small(&cf, si0, si1) }
        }
    }

    #[inline]
    pub fn greedy_exact(&self, seq: &[u8], min_l: i32, out: &mut Vec<KaijuMatch>) -> usize {
        if seq.len() < (min_l as usize) {
            return 0;
        }
        let max_out = seq.len().max(64);
        if out.len() < max_out {
            out.resize(max_out, KaijuMatch::default());
        }
        if let Some(ref g) = self.generic {
            generic_greedy_exact(g, seq, min_l, out)
        } else {
            let cf = self.as_c_fmi();
            unsafe {
                kaiju_fmi_greedy_exact(
                    &cf,
                    seq.as_ptr(),
                    seq.len() as i32,
                    min_l,
                    out.as_mut_ptr(),
                    max_out,
                )
            }
        }
    }

    #[inline]
    pub fn max_matches(
        &self,
        seq: &[u8],
        min_l: i32,
        max_matches: i32,
        stop_j_if_empty: i32,
        out: &mut Vec<KaijuMatch>,
    ) -> usize {
        if seq.len() < (min_l as usize) {
            return 0;
        }
        let max_out = seq.len().max(64);
        if out.len() < max_out {
            out.resize(max_out, KaijuMatch::default());
        }
        if let Some(ref g) = self.generic {
            if max_matches == 1 {
                generic_greedy_exact(g, seq, min_l, out)
            } else {
                generic_max_matches(g, seq, min_l, out)
            }
        } else {
            let cf = self.as_c_fmi();
            unsafe {
                kaiju_fmi_max_matches(
                    &cf,
                    seq.as_ptr(),
                    seq.len() as i32,
                    min_l,
                    max_matches,
                    stop_j_if_empty,
                    out.as_mut_ptr(),
                    max_out,
                )
            }
        }
    }

    #[inline]
    pub fn extend_with_start(
        &self,
        seq: &[u8],
        min_l: i32,
        si0: u64,
        si1: u64,
        offset: i32,
    ) -> Option<KaijuMatch> {
        if let Some(ref g) = self.generic {
            let j = seq.len() as i32 - 1;
            let mut i = j - offset + 1;
            let mut s0 = si0;
            let mut s1 = si1;
            while i > 0 {
                let c = seq[(i - 1) as usize];
                let n0 = g.occ(c, s0);
                let n1 = g.occ(c, s1);
                if n0 >= n1 {
                    break;
                }
                s0 = n0;
                s1 = n1;
                i -= 1;
            }
            let l = j - i + 1;
            if l >= min_l {
                Some(KaijuMatch {
                    start: s0,
                    len: (s1 - s0) as u32,
                    qi: i,
                    ql: l,
                })
            } else {
                None
            }
        } else {
            let cf = self.as_c_fmi();
            let mut m = KaijuMatch::default();
            let ok = unsafe {
                kaiju_fmi_extend_with_start(
                    &cf,
                    seq.as_ptr(),
                    seq.len() as i32,
                    min_l,
                    si0,
                    si1,
                    offset,
                    &mut m,
                )
            };
            if ok != 0 {
                Some(m)
            } else {
                None
            }
        }
    }

    #[inline]
    pub fn get_suffix_iseq_batch(&self, ks: &[u64], out_iseq: &mut Vec<u32>) {
        out_iseq.resize(ks.len(), 0);
        if ks.is_empty() {
            return;
        }
        if self.generic.is_some() {
            for (i, &k) in ks.iter().enumerate() {
                out_iseq[i] = self.get_suffix_iseq(k) as u32;
            }
        } else {
            let cf = self.as_c_fmi();
            let nseq_bias = ((self.nseq - 1) as u64) >> self.chpt_exp;
            unsafe {
                kaiju_fmi_get_suffix_batch(
                    &cf,
                    self.sa.as_ptr(),
                    self.chpt_exp,
                    self.nbytes as u32,
                    self.pbits,
                    self.check,
                    nseq_bias,
                    ks.as_ptr(),
                    out_iseq.as_mut_ptr(),
                    ks.len(),
                );
            }
        }
    }

    #[inline]
    pub fn get_suffix_iseq(&self, mut i: u64) -> usize {
        let mut c: u8 = 1;
        if let Some(ref g) = self.generic {
            while c != 0 && (i & self.check) != 0 {
                let (nc, ni) = g.lf_current(i);
                c = nc;
                i = ni;
            }
        } else {
            let cf = self.as_c_fmi();
            while c != 0 && (i & self.check) != 0 {
                i = unsafe { kaiju_fmi_lf_current(&cf, i, &mut c) };
            }
        }
        if c != 0 {
            let chpt_idx = ((i >> self.chpt_exp) as isize
                - (((self.nseq - 1) as u64) >> self.chpt_exp) as isize
                - 1) as usize;
            let off = chpt_idx * self.nbytes;
            let mut val: u64 = 0;
            for &b in &self.sa[off..off + self.nbytes] {
                val = (val << 8) | (b as u64);
            }
            (val >> self.pbits) as usize
        } else {
            i as usize
        }
    }
}

fn fill_superblock(
    s_idx: usize,
    blk_slice: &mut [KaijuBlock128],
    sup_tot: &mut [u64; MAX_FAST_ALEN],
    raw_bwt: &[u8],
    lcode: &[u8; 256],
    alen: usize,
) {
    let bwtlen = raw_bwt.len();
    let s_base = s_idx << 16;
    let mut acc = [0u32; MAX_FAST_ALEN];
    for (b_local, blk) in blk_slice.iter_mut().enumerate() {
        blk._pad = [0u8; 16];
        let base = s_base + (b_local << 7);
        if base + 128 <= bwtlen {
            let src = &raw_bwt[base..base + 128];
            for j in 0..64usize {
                let sym = lcode[src[j] as usize];
                blk.bwt_lo[j] = sym;
                acc[sym as usize] += 1;
            }
            for c in 0..alen {
                blk.occ_mid[c] = acc[c] as u16;
            }
            for c in alen..MAX_FAST_ALEN {
                blk.occ_mid[c] = 0;
            }
            for j in 0..64usize {
                let sym = lcode[src[64 + j] as usize];
                blk.bwt_hi[j] = sym;
                acc[sym as usize] += 1;
            }
        } else {
            for j in 0..64usize {
                let pos = base + j;
                if pos < bwtlen {
                    let sym = lcode[raw_bwt[pos] as usize];
                    blk.bwt_lo[j] = sym;
                    acc[sym as usize] += 1;
                } else {
                    blk.bwt_lo[j] = 0xFF;
                }
            }
            for c in 0..alen {
                blk.occ_mid[c] = acc[c] as u16;
            }
            for c in alen..MAX_FAST_ALEN {
                blk.occ_mid[c] = 0;
            }
            for j in 0..64usize {
                let pos = base + 64 + j;
                if pos < bwtlen {
                    let sym = lcode[raw_bwt[pos] as usize];
                    blk.bwt_hi[j] = sym;
                    acc[sym as usize] += 1;
                } else {
                    blk.bwt_hi[j] = 0xFF;
                }
            }
        }
    }
    for c in 0..alen {
        sup_tot[c] = acc[c] as u64;
    }
}

fn finalize_fast_fmi(
    blocks: Vec<KaijuBlock128>,
    super_counts: Vec<[u64; MAX_FAST_ALEN]>,
    bwtlen: usize,
    alen: usize,
    alphabet: &[u8],
    trans: &[u8; 128],
    parallel: bool,
) -> (
    Vec<KaijuBlock128>,
    Vec<u64>,
    Vec<u64>,
    Vec<u32>,
    Vec<u64>,
    Vec<u8>,
    [u8; 256],
    u32,
    u32,
) {
    let n_super = super_counts.len();
    let mut total = [0u64; MAX_FAST_ALEN];
    for s in 0..n_super {
        for c in 0..alen {
            total[c] += super_counts[s][c];
        }
    }
    let mut c_starts = vec![0u64; alen + 1];
    for c in 1..=alen {
        c_starts[c] = c_starts[c - 1] + total[c - 1];
    }

    let mut super_occ = vec![0u64; n_super * MAX_FAST_ALEN];
    let mut running = [0u64; MAX_FAST_ALEN];
    for c in 0..alen {
        running[c] = c_starts[c];
    }
    for s in 0..n_super {
        let row = &mut super_occ[s * MAX_FAST_ALEN..(s + 1) * MAX_FAST_ALEN];
        for c in 0..alen {
            row[c] = running[c];
            running[c] += super_counts[s][c];
        }
    }

    let mut sym2lut = [255u8; 256];
    let mut lut2sym = [0u8; 20];
    const STD_AA: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";
    let mut all_present = true;
    for (i, &aa) in STD_AA.iter().enumerate() {
        let sym = trans[aa as usize];
        if (sym as usize) < alen && alphabet[sym as usize].to_ascii_uppercase() == aa {
            sym2lut[sym as usize] = i as u8;
            lut2sym[i] = sym;
        } else {
            all_present = false;
            break;
        }
    }

    if !all_present || bwtlen < 4096 {
        return (
            blocks,
            super_occ,
            c_starts,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            sym2lut,
            0,
            0,
        );
    }

    // Sweet spot:
    //  - bwtlen in [500_000, 60_000_000]: 4-mer LUT (1.28 MB) + 6-mer existence bitset (8 MB)!
    //    Total aux RAM = 9.3 MB (less than half of 5-mer LUT!) and enables Boyer-Moore j -= (L-5) skipping!
    //  - bwtlen > 60_000_000: 5-mer LUT (6-mer density > 60%, so 5-mer direct LUT wins).
    //  - bwtlen < 500_000: 3-mer LUT (64 KB) + no bitset (tiny DB, fast startup).
    let build_bitset6 = (500_000..=60_000_000).contains(&bwtlen);
    let k: u32 = if build_bitset6 {
        4
    } else if bwtlen > 60_000_000 {
        5
    } else {
        3
    };
    let stride: u32 = 20u32.pow(k - 1);
    let n_entries: usize = 20usize.pow(k);
    let use_u32 = (bwtlen as u64) <= (u32::MAX as u64);

    let tmp_fmi = KaijuFastFmi {
        blocks: blocks.as_ptr(),
        super_occ: super_occ.as_ptr(),
        c_starts: c_starts.as_ptr(),
        lut32: ptr::null(),
        lut64: ptr::null(),
        bitset6: ptr::null(),
        sym2lut: sym2lut.as_ptr(),
        bwtlen: bwtlen as u64,
        alen: alen as u32,
        lut_k: 0,
        lut_stride: 0,
    };
    let fmi_addr = &tmp_fmi as *const KaijuFastFmi as usize;
    let branch_size = stride as usize;

    let (lut32, lut64) = if use_u32 {
        let mut lut32 = vec![0u32; n_entries * 2];
        if parallel {
            lut32
                .par_chunks_mut(branch_size * 2)
                .enumerate()
                .for_each(|(a0, slice)| {
                    let cf = unsafe { &*(fmi_addr as *const KaijuFastFmi) };
                    let sym0 = lut2sym[a0];
                    fill_lut32_rec(
                        cf,
                        &lut2sym,
                        k - 1,
                        c_starts[sym0 as usize],
                        c_starts[sym0 as usize + 1],
                        slice,
                    );
                });
        } else {
            for (a0, slice) in lut32.chunks_mut(branch_size * 2).enumerate() {
                let sym0 = lut2sym[a0];
                fill_lut32_rec(
                    &tmp_fmi,
                    &lut2sym,
                    k - 1,
                    c_starts[sym0 as usize],
                    c_starts[sym0 as usize + 1],
                    slice,
                );
            }
        }
        (lut32, Vec::new())
    } else {
        let mut lut64 = vec![0u64; n_entries * 2];
        if parallel {
            lut64
                .par_chunks_mut(branch_size * 2)
                .enumerate()
                .for_each(|(a0, slice)| {
                    let cf = unsafe { &*(fmi_addr as *const KaijuFastFmi) };
                    let sym0 = lut2sym[a0];
                    fill_lut64_rec(
                        cf,
                        &lut2sym,
                        k - 1,
                        c_starts[sym0 as usize],
                        c_starts[sym0 as usize + 1],
                        slice,
                    );
                });
        } else {
            for (a0, slice) in lut64.chunks_mut(branch_size * 2).enumerate() {
                let sym0 = lut2sym[a0];
                fill_lut64_rec(
                    &tmp_fmi,
                    &lut2sym,
                    k - 1,
                    c_starts[sym0 as usize],
                    c_starts[sym0 as usize + 1],
                    slice,
                );
            }
        }
        (Vec::new(), lut64)
    };

    let (lut32, lut64, bitset6, final_k, final_stride) = if build_bitset6 {
        let mut bs = vec![0u8; 8_000_000];
        let l32_ptr = if lut32.is_empty() {
            0usize
        } else {
            lut32.as_ptr() as usize
        };
        let l64_ptr = if lut64.is_empty() {
            0usize
        } else {
            lut64.as_ptr() as usize
        };
        // For medium/large DBs (>= 2M residues), also populate 5-mer LUT (25.6 MB for u32)
        // in the SAME pass at near-zero extra startup cost! Eliminates ~70% of Phase-1 LF steps!
        let upgrade_lut5 = bwtlen >= 2_000_000 && use_u32;
        if upgrade_lut5 {
            let mut lut5_32 = vec![0u32; 3_200_000 * 2];
            if parallel {
                bs.par_chunks_mut(400_000)
                    .zip(lut5_32.par_chunks_mut(160_000 * 2))
                    .enumerate()
                    .for_each(|(a0, (bs_slice, l5_slice))| unsafe {
                        kaiju_fmi_build_bitset6_branch(
                            fmi_addr as *const KaijuFastFmi,
                            lut2sym.as_ptr(),
                            l32_ptr as *const u32,
                            l64_ptr as *const u64,
                            a0 as u32,
                            bs_slice.as_mut_ptr(),
                            l5_slice.as_mut_ptr(),
                            ptr::null_mut(),
                        );
                    });
            } else {
                for (a0, (bs_slice, l5_slice)) in bs
                    .chunks_mut(400_000)
                    .zip(lut5_32.chunks_mut(160_000 * 2))
                    .enumerate()
                {
                    unsafe {
                        kaiju_fmi_build_bitset6_branch(
                            &tmp_fmi,
                            lut2sym.as_ptr(),
                            l32_ptr as *const u32,
                            l64_ptr as *const u64,
                            a0 as u32,
                            bs_slice.as_mut_ptr(),
                            l5_slice.as_mut_ptr(),
                            ptr::null_mut(),
                        );
                    }
                }
            }
            (lut5_32, Vec::new(), bs, 5u32, 160_000u32)
        } else {
            if parallel {
                bs.par_chunks_mut(400_000)
                    .enumerate()
                    .for_each(|(a0, slice)| unsafe {
                        kaiju_fmi_build_bitset6_branch(
                            fmi_addr as *const KaijuFastFmi,
                            lut2sym.as_ptr(),
                            l32_ptr as *const u32,
                            l64_ptr as *const u64,
                            a0 as u32,
                            slice.as_mut_ptr(),
                            ptr::null_mut(),
                            ptr::null_mut(),
                        );
                    });
            } else {
                for (a0, slice) in bs.chunks_mut(400_000).enumerate() {
                    unsafe {
                        kaiju_fmi_build_bitset6_branch(
                            &tmp_fmi,
                            lut2sym.as_ptr(),
                            l32_ptr as *const u32,
                            l64_ptr as *const u64,
                            a0 as u32,
                            slice.as_mut_ptr(),
                            ptr::null_mut(),
                            ptr::null_mut(),
                        );
                    }
                }
            }
            (lut32, lut64, bs, k, stride)
        }
    } else {
        (lut32, lut64, Vec::new(), k, stride)
    };

    (
        blocks,
        super_occ,
        c_starts,
        lut32,
        lut64,
        bitset6,
        sym2lut,
        final_k,
        final_stride,
    )
}

fn build_fast_fmi_serial(
    raw_bwt: &[u8],
    lcode: &[u8; 256],
    alen: usize,
    alphabet: &[u8],
    trans: &[u8; 128],
) -> (
    Vec<KaijuBlock128>,
    Vec<u64>,
    Vec<u64>,
    Vec<u32>,
    Vec<u64>,
    Vec<u8>,
    [u8; 256],
    u32,
    u32,
) {
    let bwtlen = raw_bwt.len();
    let n_blocks = (bwtlen >> 7) + 1;
    let n_super = (bwtlen >> 16) + 1;
    let mut blocks = vec![KaijuBlock128::default(); n_blocks];
    let mut super_counts = vec![[0u64; MAX_FAST_ALEN]; n_super];
    for (s_idx, (blk_slice, sup_tot)) in blocks
        .chunks_mut(512)
        .zip(super_counts.iter_mut())
        .enumerate()
    {
        fill_superblock(s_idx, blk_slice, sup_tot, raw_bwt, lcode, alen);
    }
    finalize_fast_fmi(blocks, super_counts, bwtlen, alen, alphabet, trans, false)
}

fn build_fast_fmi_parallel(
    raw_bwt: &[u8],
    lcode: &[u8; 256],
    alen: usize,
    alphabet: &[u8],
    trans: &[u8; 128],
) -> (
    Vec<KaijuBlock128>,
    Vec<u64>,
    Vec<u64>,
    Vec<u32>,
    Vec<u64>,
    Vec<u8>,
    [u8; 256],
    u32,
    u32,
) {
    let bwtlen = raw_bwt.len();
    let n_blocks = (bwtlen >> 7) + 1;
    let n_super = (bwtlen >> 16) + 1;
    // Every field of every KaijuBlock128 is written in parallel inside fill_superblock.
    let mut blocks: Vec<KaijuBlock128> = Vec::with_capacity(n_blocks);
    #[allow(clippy::uninit_vec)]
    unsafe {
        blocks.set_len(n_blocks);
    }
    let mut super_counts = vec![[0u64; MAX_FAST_ALEN]; n_super];
    blocks
        .par_chunks_mut(512)
        .zip(super_counts.par_iter_mut())
        .enumerate()
        .for_each(|(s_idx, (blk_slice, sup_tot))| {
            fill_superblock(s_idx, blk_slice, sup_tot, raw_bwt, lcode, alen);
        });
    finalize_fast_fmi(blocks, super_counts, bwtlen, alen, alphabet, trans, true)
}

fn fill_lut32_rec(
    cf: &KaijuFastFmi,
    lut2sym: &[u8; 20],
    depth_rem: u32,
    si0: u64,
    si1: u64,
    out: &mut [u32],
) {
    if si0 >= si1 {
        return;
    }
    let mut occ0 = [0u64; MAX_FAST_ALEN];
    let mut occ1 = [0u64; MAX_FAST_ALEN];
    unsafe {
        kaiju_fmi_occ_all(cf, si0, occ0.as_mut_ptr());
        kaiju_fmi_occ_all(cf, si1, occ1.as_mut_ptr());
    }
    if depth_rem == 1 {
        for a in 0..20usize {
            let sym = lut2sym[a] as usize;
            let n0 = occ0[sym];
            let n1 = occ1[sym];
            if n0 < n1 {
                out[a * 2] = n0 as u32;
                out[a * 2 + 1] = n1 as u32;
            }
        }
    } else {
        let sub_stride = out.len() / 20;
        for a in 0..20usize {
            let sym = lut2sym[a] as usize;
            let n0 = occ0[sym];
            let n1 = occ1[sym];
            if n0 < n1 {
                fill_lut32_rec(
                    cf,
                    lut2sym,
                    depth_rem - 1,
                    n0,
                    n1,
                    &mut out[a * sub_stride..(a + 1) * sub_stride],
                );
            }
        }
    }
}

fn fill_lut64_rec(
    cf: &KaijuFastFmi,
    lut2sym: &[u8; 20],
    depth_rem: u32,
    si0: u64,
    si1: u64,
    out: &mut [u64],
) {
    if si0 >= si1 {
        return;
    }
    let mut occ0 = [0u64; MAX_FAST_ALEN];
    let mut occ1 = [0u64; MAX_FAST_ALEN];
    unsafe {
        kaiju_fmi_occ_all(cf, si0, occ0.as_mut_ptr());
        kaiju_fmi_occ_all(cf, si1, occ1.as_mut_ptr());
    }
    if depth_rem == 1 {
        for a in 0..20usize {
            let sym = lut2sym[a] as usize;
            let n0 = occ0[sym];
            let n1 = occ1[sym];
            if n0 < n1 {
                out[a * 2] = n0;
                out[a * 2 + 1] = n1;
            }
        }
    } else {
        let sub_stride = out.len() / 20;
        for a in 0..20usize {
            let sym = lut2sym[a] as usize;
            let n0 = occ0[sym];
            let n1 = occ1[sym];
            if n0 < n1 {
                fill_lut64_rec(
                    cf,
                    lut2sym,
                    depth_rem - 1,
                    n0,
                    n1,
                    &mut out[a * sub_stride..(a + 1) * sub_stride],
                );
            }
        }
    }
}

fn build_generic_fmi(bwt: Vec<u8>, alen: usize) -> GenericFmi {
    let bwtlen = bwt.len();
    let n_super = (bwtlen >> 16) + 1;
    let n_blocks = (bwtlen >> 8) + 1;
    let mut total = vec![0u64; alen];
    let mut super_occ = vec![0u64; n_super * alen];
    let mut block_occ = vec![0u16; n_blocks * alen];

    for (i, &sym) in bwt.iter().enumerate() {
        if (i & 0xFFFF) == 0 {
            let s = i >> 16;
            super_occ[s * alen..(s + 1) * alen].copy_from_slice(&total);
        }
        if (i & 0xFF) == 0 {
            let b = i >> 8;
            let s = i >> 16;
            for c in 0..alen {
                block_occ[b * alen + c] = (total[c] - super_occ[s * alen + c]) as u16;
            }
        }
        total[sym as usize] += 1;
    }
    let last_s = bwtlen >> 16;
    if (bwtlen & 0xFFFF) == 0 {
        super_occ[last_s * alen..(last_s + 1) * alen].copy_from_slice(&total);
    }
    let last_b = bwtlen >> 8;
    if (bwtlen & 0xFF) == 0 {
        for c in 0..alen {
            block_occ[last_b * alen + c] = (total[c] - super_occ[last_s * alen + c]) as u16;
        }
    }

    let mut c_starts = vec![0u64; alen + 1];
    for c in 1..=alen {
        c_starts[c] = c_starts[c - 1] + total[c - 1];
    }
    for s in 0..n_super {
        for c in 0..alen {
            super_occ[s * alen + c] += c_starts[c];
        }
    }
    GenericFmi {
        bwt,
        c_starts,
        super_occ,
        block_occ,
        alen,
    }
}

fn generic_greedy_exact(g: &GenericFmi, seq: &[u8], min_l: i32, out: &mut [KaijuMatch]) -> usize {
    let mut l_best = min_l;
    let mut count = 0usize;
    let mut j = seq.len() as i32 - 1;
    while j >= l_best - 1 {
        let c0 = seq[j as usize] as usize;
        let mut s0 = g.c_starts[c0];
        let mut s1 = g.c_starts[c0 + 1];
        let mut i = j;
        if s0 < s1 {
            while i > 0 {
                let c = seq[(i - 1) as usize];
                let n0 = g.occ(c, s0);
                let n1 = g.occ(c, s1);
                if n0 >= n1 {
                    break;
                }
                s0 = n0;
                s1 = n1;
                i -= 1;
            }
            let l = j - i + 1;
            if l >= l_best {
                if l > l_best {
                    count = 0;
                    l_best = l;
                }
                if count < out.len() {
                    out[count] = KaijuMatch {
                        start: s0,
                        len: (s1 - s0) as u32,
                        qi: i,
                        ql: l,
                    };
                    count += 1;
                }
            }
        }
        if i <= 1 {
            break;
        }
        j -= 1;
    }
    count
}

fn generic_max_matches(g: &GenericFmi, seq: &[u8], min_l: i32, out: &mut [KaijuMatch]) -> usize {
    let mut cur_qi = seq.len() as i32 + 1;
    let mut count = 0usize;
    let mut j = seq.len() as i32 - 1;
    while j >= min_l - 1 {
        let c0 = seq[j as usize] as usize;
        let mut s0 = g.c_starts[c0];
        let mut s1 = g.c_starts[c0 + 1];
        let mut i = j;
        if s0 < s1 {
            while i > 0 {
                let c = seq[(i - 1) as usize];
                let n0 = g.occ(c, s0);
                let n1 = g.occ(c, s1);
                if n0 >= n1 {
                    break;
                }
                s0 = n0;
                s1 = n1;
                i -= 1;
            }
            let l = j - i + 1;
            if l >= min_l && i < cur_qi {
                cur_qi = i;
                if count < out.len() {
                    out[count] = KaijuMatch {
                        start: s0,
                        len: (s1 - s0) as u32,
                        qi: i,
                        ql: l,
                    };
                    count += 1;
                }
            }
        }
        if i <= 1 {
            break;
        }
        j -= 1;
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scalar_and_dispatched_occ_match_exact() {
        let alen = 22usize;
        let bwtlen = 500usize;
        let mut raw_bwt = vec![0u8; bwtlen];
        let mut lcode = [0u8; 256];
        for a in 0..alen {
            lcode[a] = a as u8;
        }
        for i in 0..bwtlen {
            raw_bwt[i] = ((i * 7 + 3) % alen) as u8;
        }
        let alphabet = b"*ACDEFGHIKLMNPQRSTVWYX";
        let trans = build_translation_table(alphabet, false);
        let (blocks, super_occ, c_starts, _l32, _l64, _bs6, sym2lut, _lk, _ls) =
            build_fast_fmi_serial(&raw_bwt, &lcode, alen, alphabet, &trans);
        let cf = KaijuFastFmi {
            blocks: blocks.as_ptr(),
            super_occ: super_occ.as_ptr(),
            c_starts: c_starts.as_ptr(),
            lut32: ptr::null(),
            lut64: ptr::null(),
            bitset6: ptr::null(),
            sym2lut: sym2lut.as_ptr(),
            bwtlen: bwtlen as u64,
            alen: alen as u32,
            lut_k: 0,
            lut_stride: 0,
        };

        let mut naive = vec![0u64; alen];
        for c in 0..alen {
            naive[c] = c_starts[c];
        }
        for k in 0..=bwtlen {
            for c in 0..alen {
                let got = unsafe { kaiju_fmi_occ(&cf, c as u8, k as u64) };
                assert_eq!(got, naive[c], "mismatch at k={}, c={}", k, c);
            }
            if k < bwtlen {
                naive[raw_bwt[k] as usize] += 1;
            }
        }
    }
}
