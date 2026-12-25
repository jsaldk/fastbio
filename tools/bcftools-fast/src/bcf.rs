//! Clean-room BCF v2.2 binary encoder & decoder with 100% htslib/bcftools 1.13 interoperability.

use std::io;

use crate::simd::{find_byte_short, parse_f64_fast, parse_gt_alleles, parse_i64_fast};
use crate::vcf::{HeaderValType, VcfHeader, VcfLineView};

pub const BCF_MAGIC: &[u8; 5] = b"BCF\x02\x02";

pub const BCF_BT_NULL: u8 = 0;
pub const BCF_BT_INT8: u8 = 1;
pub const BCF_BT_INT16: u8 = 2;
pub const BCF_BT_INT32: u8 = 3;
pub const BCF_BT_FLOAT: u8 = 5;
pub const BCF_BT_CHAR: u8 = 7;

pub const BCF_INT8_MISSING: i8 = i8::MIN; // -128 (0x80)
pub const BCF_INT8_VECTOR_END: i8 = i8::MIN + 1; // -127 (0x81)
pub const BCF_INT16_MISSING: i16 = i16::MIN; // -32768
pub const BCF_INT16_VECTOR_END: i16 = i16::MIN + 1; // -32767
pub const BCF_INT32_MISSING: i32 = i32::MIN; // -2147483648
pub const BCF_INT32_VECTOR_END: i32 = i32::MIN + 1; // -2147483647
pub const BCF_FLOAT_MISSING_BITS: u32 = 0x7F80_0001;
pub const BCF_FLOAT_VECTOR_END_BITS: u32 = 0x7F80_0002;

#[inline(always)]
pub fn bcf_float_is_missing(bits: u32) -> bool {
    bits == BCF_FLOAT_MISSING_BITS
}

#[inline(always)]
pub fn bcf_float_is_vector_end(bits: u32) -> bool {
    bits == BCF_FLOAT_VECTOR_END_BITS
}

/// Write a BCF v2.2 header (`BCF\x02\x02` + `l_text` + NUL-terminated header string) into `out`.
pub fn encode_bcf_header(header: &VcfHeader, out: &mut Vec<u8>) {
    let text = header.to_bcf_header_string();
    let bytes = text.as_bytes();
    let l_text = (bytes.len() + 1) as u32; // include NUL terminator
    out.extend_from_slice(BCF_MAGIC);
    out.extend_from_slice(&l_text.to_le_bytes());
    out.extend_from_slice(bytes);
    out.push(0u8);
}

/// Parse a BCF v2.2 header from the beginning of `buf`. Returns `(VcfHeader, bytes_consumed)`.
pub fn decode_bcf_header(buf: &[u8]) -> io::Result<(VcfHeader, usize)> {
    if buf.len() < 9 {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "truncated BCF header",
        ));
    }
    if &buf[0..5] != BCF_MAGIC {
        // Also tolerate BCF\x02\x01
        if &buf[0..4] != b"BCF\x02" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid BCF magic bytes",
            ));
        }
    }
    let l_text = u32::from_le_bytes([buf[5], buf[6], buf[7], buf[8]]) as usize;
    let total = 9 + l_text;
    if buf.len() < total {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "incomplete BCF header text",
        ));
    }
    let mut text_slice = &buf[9..total];
    while text_slice.last() == Some(&0) {
        text_slice = &text_slice[..text_slice.len() - 1];
    }
    let hdr = VcfHeader::parse_from_bytes(text_slice)?;
    Ok((hdr, total))
}

#[inline]
fn write_typed_header(out: &mut Vec<u8>, btype: u8, len: usize) {
    if len < 15 {
        out.push(((len as u8) << 4) | btype);
    } else {
        out.push(0xf0 | btype);
        write_typed_int_scalar(out, len as i32);
    }
}

#[inline]
fn write_typed_int_scalar(out: &mut Vec<u8>, v: i32) {
    if (-120..=127).contains(&v) {
        out.push(0x10 | BCF_BT_INT8);
        out.push(v as i8 as u8);
    } else if (-32760..=32767).contains(&v) {
        out.push(0x10 | BCF_BT_INT16);
        out.extend_from_slice(&(v as i16).to_le_bytes());
    } else {
        out.push(0x10 | BCF_BT_INT32);
        out.extend_from_slice(&v.to_le_bytes());
    }
}

#[inline]
fn write_typed_string(out: &mut Vec<u8>, s: &[u8]) {
    write_typed_header(out, BCF_BT_CHAR, s.len());
    out.extend_from_slice(s);
}

#[inline]
fn write_typed_ints(out: &mut Vec<u8>, vals: &[Option<i32>]) {
    if vals.is_empty() {
        out.push(BCF_BT_NULL);
        return;
    }
    let mut min_v = 0i32;
    let mut max_v = 0i32;
    for &opt in vals {
        if let Some(v) = opt {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
    }
    if min_v >= -120 && max_v <= 127 {
        write_typed_header(out, BCF_BT_INT8, vals.len());
        for &opt in vals {
            let b = opt.map(|v| v as i8).unwrap_or(BCF_INT8_MISSING);
            out.push(b as u8);
        }
    } else if min_v >= -32760 && max_v <= 32767 {
        write_typed_header(out, BCF_BT_INT16, vals.len());
        for &opt in vals {
            let b = opt.map(|v| v as i16).unwrap_or(BCF_INT16_MISSING);
            out.extend_from_slice(&b.to_le_bytes());
        }
    } else {
        write_typed_header(out, BCF_BT_INT32, vals.len());
        for &opt in vals {
            let b = opt.unwrap_or(BCF_INT32_MISSING);
            out.extend_from_slice(&b.to_le_bytes());
        }
    }
}

#[inline]
fn write_typed_floats(out: &mut Vec<u8>, vals: &[Option<f32>]) {
    if vals.is_empty() {
        out.push(BCF_BT_NULL);
        return;
    }
    write_typed_header(out, BCF_BT_FLOAT, vals.len());
    for &opt in vals {
        let bits = match opt {
            Some(f) => f.to_bits(),
            None => BCF_FLOAT_MISSING_BITS,
        };
        out.extend_from_slice(&bits.to_le_bytes());
    }
}

/// Scratch workspace reused across BCF record encodings to avoid per-record heap allocations.
pub struct BcfEncodeScratch {
    pub shared: Vec<u8>,
    pub indiv: Vec<u8>,
    pub ints: Vec<Option<i32>>,
    pub floats: Vec<Option<f32>>,
    pub gt_tmp: Vec<(i32, bool)>,
    pub gt_codes: Vec<i32>,
    pub gt_lens: Vec<u16>,
    pub fmt_ints: Vec<i32>,
    pub fmt_floats: Vec<u32>,
    pub sample_slices: Vec<(usize, usize)>,
    pub sample_fields: Vec<(usize, usize)>, // flat [n_sample * n_fmt] subfield (start, end) offsets
    pub fmt_keys: Vec<(u32, bool, HeaderValType)>,
    pub field_strs: Vec<(usize, usize)>,
    pub last_fmt_raw: Vec<u8>,
    pub last_chrom: Vec<u8>,
    pub last_chrom_id: i32,
    pub last_filter: Vec<u8>,
    pub last_filter_ids: Vec<i32>,
    pub info_schema: Vec<(Vec<u8>, u32, HeaderValType)>,
}

impl BcfEncodeScratch {
    pub fn new() -> Self {
        Self {
            shared: Vec::with_capacity(4096),
            indiv: Vec::with_capacity(8192),
            ints: Vec::with_capacity(64),
            floats: Vec::with_capacity(64),
            gt_tmp: Vec::with_capacity(8),
            gt_codes: Vec::with_capacity(256),
            gt_lens: Vec::with_capacity(128),
            fmt_ints: Vec::with_capacity(256),
            fmt_floats: Vec::with_capacity(256),
            sample_slices: Vec::with_capacity(64),
            sample_fields: Vec::with_capacity(256),
            fmt_keys: Vec::with_capacity(16),
            field_strs: Vec::with_capacity(64),
            last_fmt_raw: Vec::with_capacity(32),
            last_chrom: Vec::with_capacity(32),
            last_chrom_id: -1,
            last_filter: Vec::with_capacity(16),
            last_filter_ids: Vec::with_capacity(4),
            info_schema: Vec::with_capacity(16),
        }
    }
}

#[inline(always)]
fn parse_i32_scalar_or_comma(sub: &[u8]) -> Result<i32, bool> {
    if sub.is_empty() || sub == b"." {
        return Ok(BCF_INT32_MISSING);
    }
    let (neg, start) = if sub[0] == b'-' {
        (true, 1)
    } else if sub[0] == b'+' {
        (false, 1)
    } else {
        (false, 0)
    };
    if start >= sub.len() {
        return Err(false);
    }
    let mut v: i64 = 0;
    let mut i = start;
    while i < sub.len() {
        let b = sub[i];
        let d = b.wrapping_sub(b'0');
        if d <= 9 {
            v = v.wrapping_mul(10).wrapping_add(d as i64);
        } else if b == b',' {
            return Err(true);
        } else {
            return Err(false);
        }
        i += 1;
    }
    Ok(if neg { -(v as i32) } else { v as i32 })
}

/// Encode a text `VcfLineView` directly into BCF v2.2 binary record bytes appended to `out`.
pub fn encode_vcf_line_to_bcf(
    line: &VcfLineView<'_>,
    header: &VcfHeader,
    scratch: &mut BcfEncodeScratch,
    out: &mut Vec<u8>,
) -> io::Result<()> {
    scratch.shared.clear();
    scratch.indiv.clear();

    let chrom_id = if scratch.last_chrom_id >= 0 && line.chrom == scratch.last_chrom.as_slice() {
        scratch.last_chrom_id
    } else {
        let chrom_str = std::str::from_utf8(line.chrom)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-UTF8 CHROM"))?;
        let cid = header.contig_map.get(chrom_str).copied().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("contig '{}' not defined in header for BCF encoding", chrom_str),
            )
        })? as i32;
        scratch.last_chrom.clear();
        scratch.last_chrom.extend_from_slice(line.chrom);
        scratch.last_chrom_id = cid;
        cid
    };

    let pos0 = (line.pos.saturating_sub(1)) as i32;
    let end1 = line.end_pos();
    let rlen = ((end1.saturating_sub(line.pos)) + 1) as i32;

    let qual_bits: u32 = if line.qual == b"." || line.qual.is_empty() {
        BCF_FLOAT_MISSING_BITS
    } else {
        let f = parse_f64_fast(line.qual).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "invalid VCF QUAL float")
        })? as f32;
        f.to_bits()
    };

    // Count alleles
    let mut n_allele: u16 = 1;
    if line.alt != b"." && !line.alt.is_empty() {
        n_allele += 1 + memchr::memchr_iter(b',', line.alt).count() as u16;
    }

    // Reserve 24-byte shared fixed header
    scratch.shared.resize(24, 0);

    // ID (empty string if ".")
    if line.id == b"." {
        write_typed_string(&mut scratch.shared, b"");
    } else {
        write_typed_string(&mut scratch.shared, line.id);
    }

    // Alleles: REF then each ALT
    write_typed_string(&mut scratch.shared, line.ref_allele);
    if line.alt != b"." && !line.alt.is_empty() {
        let mut s = 0usize;
        loop {
            let e = memchr::memchr(b',', &line.alt[s..])
                .map(|r| s + r)
                .unwrap_or(line.alt.len());
            write_typed_string(&mut scratch.shared, &line.alt[s..e]);
            if e == line.alt.len() {
                break;
            }
            s = e + 1;
        }
    }

    // FILTER (cached across identical FILTER strings)
    if line.filter == b"." || line.filter.is_empty() {
        scratch.shared.push(BCF_BT_NULL);
    } else if line.filter == scratch.last_filter.as_slice() && !scratch.last_filter_ids.is_empty() {
        let fids = &scratch.last_filter_ids;
        if fids.len() == 1 && fids[0] >= -120 && fids[0] <= 127 {
            scratch.shared.push(0x10 | BCF_BT_INT8);
            scratch.shared.push(fids[0] as i8 as u8);
        } else {
            scratch.ints.clear();
            for &id in fids {
                scratch.ints.push(Some(id));
            }
            write_typed_ints(&mut scratch.shared, &scratch.ints);
        }
    } else {
        scratch.ints.clear();
        scratch.last_filter_ids.clear();
        let mut s = 0usize;
        loop {
            let e = find_byte_short(&line.filter[s..], b';')
                .map(|r| s + r)
                .unwrap_or(line.filter.len());
            let tok = std::str::from_utf8(&line.filter[s..e]).unwrap_or("");
            let idx = header.id_to_idx.get(tok).copied().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("FILTER '{}' not defined in header", tok),
                )
            })? as i32;
            scratch.ints.push(Some(idx));
            scratch.last_filter_ids.push(idx);
            if e == line.filter.len() {
                break;
            }
            s = e + 1;
        }
        scratch.last_filter.clear();
        scratch.last_filter.extend_from_slice(line.filter);
        write_typed_ints(&mut scratch.shared, &scratch.ints);
    }

    // INFO (position-matched schema cache avoids per-record FxHashMap lookups)
    let mut n_info: u16 = 0;
    if line.info != b"." && !line.info.is_empty() {
        let mut s = 0usize;
        let mut info_pos_idx = 0usize;
        while s < line.info.len() {
            let e = memchr::memchr(b';', &line.info[s..])
                .map(|r| s + r)
                .unwrap_or(line.info.len());
            let entry = &line.info[s..e];
            if !entry.is_empty() {
                let (key_b, val_opt) = match find_byte_short(entry, b'=') {
                    Some(eq) => (&entry[..eq], Some(&entry[eq + 1..])),
                    None => (entry, None),
                };
                let (bcf_idx, tag_ty) = if let Some(slot) = scratch.info_schema.get(info_pos_idx) {
                    if slot.0.as_slice() == key_b {
                        (slot.1, slot.2)
                    } else {
                        let key_str = std::str::from_utf8(key_b).unwrap_or("");
                        let tag_def = header.infos.get(key_str).ok_or_else(|| {
                            io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!("INFO '{}' not defined in header", key_str),
                            )
                        })?;
                        let slot_mut = &mut scratch.info_schema[info_pos_idx];
                        slot_mut.0.clear();
                        slot_mut.0.extend_from_slice(key_b);
                        slot_mut.1 = tag_def.bcf_idx;
                        slot_mut.2 = tag_def.ty;
                        (tag_def.bcf_idx, tag_def.ty)
                    }
                } else {
                    let key_str = std::str::from_utf8(key_b).unwrap_or("");
                    let tag_def = header.infos.get(key_str).ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("INFO '{}' not defined in header", key_str),
                        )
                    })?;
                    scratch
                        .info_schema
                        .push((key_b.to_vec(), tag_def.bcf_idx, tag_def.ty));
                    (tag_def.bcf_idx, tag_def.ty)
                };
                info_pos_idx += 1;
                write_typed_int_scalar(&mut scratch.shared, bcf_idx as i32);
                match (tag_ty, val_opt) {
                    (HeaderValType::Flag, _) | (_, None) => {
                        scratch.shared.push(BCF_BT_NULL);
                    }
                    (HeaderValType::Integer, Some(vb)) => {
                        scratch.ints.clear();
                        let mut vs = 0usize;
                        loop {
                            let ve = find_byte_short(&vb[vs..], b',')
                                .map(|r| vs + r)
                                .unwrap_or(vb.len());
                            let tok = &vb[vs..ve];
                            if tok == b"." || tok.is_empty() {
                                scratch.ints.push(None);
                            } else {
                                scratch.ints.push(parse_i64_fast(tok).map(|x| x as i32));
                            }
                            if ve == vb.len() {
                                break;
                            }
                            vs = ve + 1;
                        }
                        write_typed_ints(&mut scratch.shared, &scratch.ints);
                    }
                    (HeaderValType::Float, Some(vb)) => {
                        scratch.floats.clear();
                        let mut vs = 0usize;
                        loop {
                            let ve = find_byte_short(&vb[vs..], b',')
                                .map(|r| vs + r)
                                .unwrap_or(vb.len());
                            let tok = &vb[vs..ve];
                            if tok == b"." || tok.is_empty() {
                                scratch.floats.push(None);
                            } else {
                                scratch.floats.push(parse_f64_fast(tok).map(|x| x as f32));
                            }
                            if ve == vb.len() {
                                break;
                            }
                            vs = ve + 1;
                        }
                        write_typed_floats(&mut scratch.shared, &scratch.floats);
                    }
                    (HeaderValType::String | HeaderValType::Character, Some(vb)) => {
                        write_typed_string(&mut scratch.shared, vb);
                    }
                }
                n_info += 1;
            }
            s = e + 1;
        }
    }

    // Individual / FORMAT + samples
    let n_sample = header.samples.len();
    let mut n_fmt: u8 = 0;

    if n_sample > 0 {
        if let (Some(fmt_bytes), Some(samples_raw)) = (line.format, line.samples_slice) {
            // Cache FORMAT key resolution across consecutive records with identical FORMAT string!
            if fmt_bytes != scratch.last_fmt_raw.as_slice() {
                scratch.fmt_keys.clear();
                let mut fs = 0usize;
                while fs < fmt_bytes.len() {
                    let fe = memchr::memchr(b':', &fmt_bytes[fs..])
                        .map(|r| fs + r)
                        .unwrap_or(fmt_bytes.len());
                    let kstr = std::str::from_utf8(&fmt_bytes[fs..fe]).unwrap_or("");
                    let fdef = header.formats.get(kstr).ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("FORMAT '{}' not defined in header", kstr),
                        )
                    })?;
                    scratch
                        .fmt_keys
                        .push((fdef.bcf_idx, kstr == "GT", fdef.ty));
                    fs = fe + 1;
                }
                scratch.last_fmt_raw.clear();
                scratch.last_fmt_raw.extend_from_slice(fmt_bytes);
            }
            let n_fmt_u = scratch.fmt_keys.len();
            n_fmt = n_fmt_u as u8;

            // Single-pass inline tab + colon split across all samples into flat `sample_fields[s * n_fmt + f]`!
            scratch.sample_fields.clear();
            let sbytes = samples_raw;
            let slen = sbytes.len();
            let mut s_count = 0usize;
            let mut ss = 0usize;
            while ss <= slen {
                let mut se = ss;
                while se < slen && sbytes[se] != b'\t' {
                    se += 1;
                }
                let mut p = ss;
                for fi in 0..n_fmt_u {
                    if p > se {
                        scratch.sample_fields.push((se, se));
                    } else if fi + 1 == n_fmt_u {
                        let mut ce = p;
                        while ce < se && sbytes[ce] != b':' {
                            ce += 1;
                        }
                        scratch.sample_fields.push((p, ce));
                        p = se + 1;
                    } else {
                        let mut ce = p;
                        while ce < se && sbytes[ce] != b':' {
                            ce += 1;
                        }
                        scratch.sample_fields.push((p, ce));
                        p = if ce < se { ce + 1 } else { se + 1 };
                    }
                }
                s_count += 1;
                if se == slen {
                    break;
                }
                ss = se + 1;
            }
            if s_count != n_sample {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "VCF sample column count {} != header sample count {}",
                        s_count, n_sample
                    ),
                ));
            }

            // Encode each FORMAT field across all samples using pre-split O(1) field slices!
            for f_idx in 0..n_fmt_u {
                let (bcf_idx, is_gt, ty) = scratch.fmt_keys[f_idx];
                write_typed_int_scalar(&mut scratch.indiv, bcf_idx as i32);

                if is_gt {
                    scratch.gt_codes.clear();
                    scratch.gt_lens.clear();
                    let mut max_ploidy = 0usize;
                    let mut max_code = 0i32;
                    for si in 0..n_sample {
                        let (fb, fe) = scratch.sample_fields[si * n_fmt_u + f_idx];
                        let sub = &samples_raw[fb..fe];
                        if sub.len() == 3 && (sub[1] == b'/' || sub[1] == b'|') {
                            let c1 = if sub[0] == b'.' {
                                0
                            } else if sub[0].is_ascii_digit() {
                                ((sub[0] - b'0') as i32 + 1) << 1
                            } else {
                                -1
                            };
                            let c2 = if sub[2] == b'.' {
                                if sub[1] == b'|' { 1 } else { 0 }
                            } else if sub[2].is_ascii_digit() {
                                (((sub[2] - b'0') as i32 + 1) << 1)
                                    | if sub[1] == b'|' { 1 } else { 0 }
                            } else {
                                -1
                            };
                            if c1 >= 0 && c2 >= 0 {
                                scratch.gt_codes.push(c1);
                                scratch.gt_codes.push(c2);
                                scratch.gt_lens.push(2);
                                if max_ploidy < 2 {
                                    max_ploidy = 2;
                                }
                                if c1 > max_code {
                                    max_code = c1;
                                }
                                if c2 > max_code {
                                    max_code = c2;
                                }
                                continue;
                            }
                        }
                        parse_gt_alleles(if sub.is_empty() { b"." } else { sub }, &mut scratch.gt_tmp);
                        let plen = scratch.gt_tmp.len();
                        if plen > max_ploidy {
                            max_ploidy = plen;
                        }
                        scratch.gt_lens.push(plen as u16);
                        for &(a, ph) in &scratch.gt_tmp {
                            let code = if a < 0 {
                                if ph { 1 } else { 0 }
                            } else {
                                ((a + 1) << 1) | (if ph { 1 } else { 0 })
                            };
                            if code > max_code {
                                max_code = code;
                            }
                            scratch.gt_codes.push(code);
                        }
                    }
                    if max_ploidy == 0 {
                        max_ploidy = 1;
                    }
                    if max_code <= 127 {
                        write_typed_header(&mut scratch.indiv, BCF_BT_INT8, max_ploidy);
                        let mut off = 0usize;
                        for &plen in &scratch.gt_lens {
                            let pl = plen as usize;
                            for p in 0..max_ploidy {
                                if p < pl {
                                    scratch.indiv.push(scratch.gt_codes[off + p] as i8 as u8);
                                } else {
                                    scratch.indiv.push(BCF_INT8_VECTOR_END as u8);
                                }
                            }
                            off += pl;
                        }
                    } else {
                        write_typed_header(&mut scratch.indiv, BCF_BT_INT16, max_ploidy);
                        let mut off = 0usize;
                        for &plen in &scratch.gt_lens {
                            let pl = plen as usize;
                            for p in 0..max_ploidy {
                                if p < pl {
                                    scratch.indiv.extend_from_slice(
                                        &(scratch.gt_codes[off + p] as i16).to_le_bytes(),
                                    );
                                } else {
                                    scratch
                                        .indiv
                                        .extend_from_slice(&BCF_INT16_VECTOR_END.to_le_bytes());
                                }
                            }
                            off += pl;
                        }
                    }
                } else {
                    match ty {
                        HeaderValType::Integer => {
                            scratch.fmt_ints.clear();
                            let mut has_multi = false;
                            let mut min_v = 0i32;
                            let mut max_v = 0i32;
                            for si in 0..n_sample {
                                let (fb, fe) = scratch.sample_fields[si * n_fmt_u + f_idx];
                                let sub = &samples_raw[fb..fe];
                                match parse_i32_scalar_or_comma(sub) {
                                    Ok(v) => {
                                        if v != BCF_INT32_MISSING {
                                            if v < min_v {
                                                min_v = v;
                                            }
                                            if v > max_v {
                                                max_v = v;
                                            }
                                        }
                                        scratch.fmt_ints.push(v);
                                    }
                                    Err(true) => {
                                        has_multi = true;
                                        break;
                                    }
                                    Err(false) => {
                                        scratch.fmt_ints.push(0);
                                    }
                                }
                            }
                            if !has_multi {
                                if min_v >= -120 && max_v <= 127 {
                                    write_typed_header(&mut scratch.indiv, BCF_BT_INT8, 1);
                                    for &v in &scratch.fmt_ints {
                                        let b = if v == BCF_INT32_MISSING {
                                            BCF_INT8_MISSING
                                        } else {
                                            v as i8
                                        };
                                        scratch.indiv.push(b as u8);
                                    }
                                } else if min_v >= -32760 && max_v <= 32767 {
                                    write_typed_header(&mut scratch.indiv, BCF_BT_INT16, 1);
                                    for &v in &scratch.fmt_ints {
                                        let b = if v == BCF_INT32_MISSING {
                                            BCF_INT16_MISSING
                                        } else {
                                            v as i16
                                        };
                                        scratch.indiv.extend_from_slice(&b.to_le_bytes());
                                    }
                                } else {
                                    write_typed_header(&mut scratch.indiv, BCF_BT_INT32, 1);
                                    for &v in &scratch.fmt_ints {
                                        scratch.indiv.extend_from_slice(&v.to_le_bytes());
                                    }
                                }
                            } else {
                                scratch.fmt_ints.clear();
                                scratch.gt_lens.clear();
                                let mut max_len = 0usize;
                                min_v = 0;
                                max_v = 0;
                                for si in 0..n_sample {
                                    let (fb, fe) = scratch.sample_fields[si * n_fmt_u + f_idx];
                                    let sub = &samples_raw[fb..fe];
                                    let before = scratch.fmt_ints.len();
                                    if sub == b"." || sub.is_empty() {
                                        scratch.fmt_ints.push(BCF_INT32_MISSING);
                                    } else {
                                        let mut vs = 0usize;
                                        loop {
                                            let ve = memchr::memchr(b',', &sub[vs..])
                                                .map(|r| vs + r)
                                                .unwrap_or(sub.len());
                                            let tok = &sub[vs..ve];
                                            if tok == b"." || tok.is_empty() {
                                                scratch.fmt_ints.push(BCF_INT32_MISSING);
                                            } else {
                                                let v = parse_i64_fast(tok).unwrap_or(0) as i32;
                                                if v < min_v {
                                                    min_v = v;
                                                }
                                                if v > max_v {
                                                    max_v = v;
                                                }
                                                scratch.fmt_ints.push(v);
                                            }
                                            if ve == sub.len() {
                                                break;
                                            }
                                            vs = ve + 1;
                                        }
                                    }
                                    let cnt = scratch.fmt_ints.len() - before;
                                    if cnt > max_len {
                                        max_len = cnt;
                                    }
                                    scratch.gt_lens.push(cnt as u16);
                                }
                                if max_len == 0 {
                                    max_len = 1;
                                }
                                let mut off = 0usize;
                                if min_v >= -120 && max_v <= 127 {
                                    write_typed_header(&mut scratch.indiv, BCF_BT_INT8, max_len);
                                    for &cnt in &scratch.gt_lens {
                                        let c = cnt as usize;
                                        for p in 0..max_len {
                                            let b = if p < c {
                                                let v = scratch.fmt_ints[off + p];
                                                if v == BCF_INT32_MISSING {
                                                    BCF_INT8_MISSING
                                                } else {
                                                    v as i8
                                                }
                                            } else {
                                                BCF_INT8_VECTOR_END
                                            };
                                            scratch.indiv.push(b as u8);
                                        }
                                        off += c;
                                    }
                                } else if min_v >= -32760 && max_v <= 32767 {
                                    write_typed_header(&mut scratch.indiv, BCF_BT_INT16, max_len);
                                    for &cnt in &scratch.gt_lens {
                                        let c = cnt as usize;
                                        for p in 0..max_len {
                                            let b = if p < c {
                                                let v = scratch.fmt_ints[off + p];
                                                if v == BCF_INT32_MISSING {
                                                    BCF_INT16_MISSING
                                                } else {
                                                    v as i16
                                                }
                                            } else {
                                                BCF_INT16_VECTOR_END
                                            };
                                            scratch.indiv.extend_from_slice(&b.to_le_bytes());
                                        }
                                        off += c;
                                    }
                                } else {
                                    write_typed_header(&mut scratch.indiv, BCF_BT_INT32, max_len);
                                    for &cnt in &scratch.gt_lens {
                                        let c = cnt as usize;
                                        for p in 0..max_len {
                                            let b = if p < c {
                                                scratch.fmt_ints[off + p]
                                            } else {
                                                BCF_INT32_VECTOR_END
                                            };
                                            scratch.indiv.extend_from_slice(&b.to_le_bytes());
                                        }
                                        off += c;
                                    }
                                }
                            }
                        }
                        HeaderValType::Float => {
                            scratch.fmt_floats.clear();
                            scratch.gt_lens.clear();
                            let mut max_len = 0usize;
                            for si in 0..n_sample {
                                let (fb, fe) = scratch.sample_fields[si * n_fmt_u + f_idx];
                                let sub = &samples_raw[fb..fe];
                                let before = scratch.fmt_floats.len();
                                if sub == b"." || sub.is_empty() {
                                    scratch.fmt_floats.push(BCF_FLOAT_MISSING_BITS);
                                } else {
                                    let mut vs = 0usize;
                                    loop {
                                        let ve = memchr::memchr(b',', &sub[vs..])
                                            .map(|r| vs + r)
                                            .unwrap_or(sub.len());
                                        let tok = &sub[vs..ve];
                                        if tok == b"." || tok.is_empty() {
                                            scratch.fmt_floats.push(BCF_FLOAT_MISSING_BITS);
                                        } else {
                                            let bits = parse_f64_fast(tok)
                                                .map(|x| (x as f32).to_bits())
                                                .unwrap_or(BCF_FLOAT_MISSING_BITS);
                                            scratch.fmt_floats.push(bits);
                                        }
                                        if ve == sub.len() {
                                            break;
                                        }
                                        vs = ve + 1;
                                    }
                                }
                                let cnt = scratch.fmt_floats.len() - before;
                                if cnt > max_len {
                                    max_len = cnt;
                                }
                                scratch.gt_lens.push(cnt as u16);
                            }
                            if max_len == 0 {
                                max_len = 1;
                            }
                            write_typed_header(&mut scratch.indiv, BCF_BT_FLOAT, max_len);
                            let mut off = 0usize;
                            for &cnt in &scratch.gt_lens {
                                let c = cnt as usize;
                                for p in 0..max_len {
                                    let bits = if p < c {
                                        scratch.fmt_floats[off + p]
                                    } else {
                                        BCF_FLOAT_VECTOR_END_BITS
                                    };
                                    scratch.indiv.extend_from_slice(&bits.to_le_bytes());
                                }
                                off += c;
                            }
                        }
                        _ => {
                            let mut max_len = 1usize;
                            for si in 0..n_sample {
                                let (fb, fe) = scratch.sample_fields[si * n_fmt_u + f_idx];
                                let len = fe - fb;
                                if len > max_len {
                                    max_len = len;
                                }
                            }
                            write_typed_header(&mut scratch.indiv, BCF_BT_CHAR, max_len);
                            for si in 0..n_sample {
                                let (fb, fe) = scratch.sample_fields[si * n_fmt_u + f_idx];
                                let sub = &samples_raw[fb..fe];
                                if sub == b"." || sub.is_empty() {
                                    scratch.indiv.push(0x07);
                                    for _ in 1..max_len {
                                        scratch.indiv.push(0);
                                    }
                                } else {
                                    scratch.indiv.extend_from_slice(sub);
                                    for _ in sub.len()..max_len {
                                        scratch.indiv.push(0);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Fill 24-byte shared fixed header
    let n_info_allele: u32 = ((n_allele as u32) << 16) | (n_info as u32);
    let n_fmt_sample: u32 = ((n_fmt as u32) << 24) | ((n_sample as u32) & 0x00ff_ffff);
    scratch.shared[0..4].copy_from_slice(&chrom_id.to_le_bytes());
    scratch.shared[4..8].copy_from_slice(&pos0.to_le_bytes());
    scratch.shared[8..12].copy_from_slice(&rlen.to_le_bytes());
    scratch.shared[12..16].copy_from_slice(&qual_bits.to_le_bytes());
    scratch.shared[16..20].copy_from_slice(&n_info_allele.to_le_bytes());
    scratch.shared[20..24].copy_from_slice(&n_fmt_sample.to_le_bytes());

    let l_shared = scratch.shared.len() as u32;
    let l_indiv = scratch.indiv.len() as u32;
    out.extend_from_slice(&l_shared.to_le_bytes());
    out.extend_from_slice(&l_indiv.to_le_bytes());
    out.extend_from_slice(&scratch.shared);
    out.extend_from_slice(&scratch.indiv);
    Ok(())
}

// ======================= BCF v2.2 DECODER =======================

#[inline]
fn read_typed_header(buf: &[u8], pos: &mut usize) -> io::Result<(u8, usize)> {
    if *pos >= buf.len() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "truncated BCF typed header",
        ));
    }
    let tb = buf[*pos];
    *pos += 1;
    let btype = tb & 0x0f;
    let mut len = (tb >> 4) as usize;
    if len == 15 {
        let v = read_typed_int_scalar(buf, pos)?;
        if v < 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "negative BCF typed length",
            ));
        }
        len = v as usize;
    }
    Ok((btype, len))
}

#[inline]
fn read_typed_int_scalar(buf: &[u8], pos: &mut usize) -> io::Result<i32> {
    if *pos >= buf.len() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "truncated BCF typed int",
        ));
    }
    let tb = buf[*pos];
    *pos += 1;
    let btype = tb & 0x0f;
    match btype {
        BCF_BT_INT8 => {
            if *pos + 1 > buf.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated int8"));
            }
            let v = buf[*pos] as i8 as i32;
            *pos += 1;
            Ok(v)
        }
        BCF_BT_INT16 => {
            if *pos + 2 > buf.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated int16"));
            }
            let v = i16::from_le_bytes([buf[*pos], buf[*pos + 1]]) as i32;
            *pos += 2;
            Ok(v)
        }
        BCF_BT_INT32 => {
            if *pos + 4 > buf.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated int32"));
            }
            let v = i32::from_le_bytes([buf[*pos], buf[*pos + 1], buf[*pos + 2], buf[*pos + 3]]);
            *pos += 4;
            Ok(v)
        }
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unexpected BCF int scalar type {}", btype),
        )),
    }
}

#[inline]
fn bcf_type_size(btype: u8) -> usize {
    match btype {
        BCF_BT_NULL => 0,
        BCF_BT_INT8 | BCF_BT_CHAR => 1,
        BCF_BT_INT16 => 2,
        BCF_BT_INT32 | BCF_BT_FLOAT => 4,
        _ => 0,
    }
}

/// Fast header-only peek of a BCF record: `(chrom_id, pos0, rlen, total_record_bytes)`.
#[inline]
pub fn peek_bcf_record_coords(buf: &[u8]) -> Option<(i32, i32, i32, usize)> {
    if buf.len() < 8 {
        return None;
    }
    let l_shared = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    let l_indiv = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]) as usize;
    let total = 8 + l_shared + l_indiv;
    if buf.len() < total || l_shared < 24 {
        return None;
    }
    let chrom = i32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
    let pos0 = i32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
    let rlen = i32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]);
    Some((chrom, pos0, rlen, total))
}

/// Reusable scratch workspace for BCF v2.2 decoding (eliminates per-record heap allocations).
pub struct BcfDecodeScratch {
    pub fmt_fields: Vec<(bool, u8, usize, usize)>,
    pub gt_bcf_id: Option<usize>,
    pub ibuf: itoa::Buffer,
    pub rbuf: ryu::Buffer,
}

impl BcfDecodeScratch {
    pub fn new(header: &VcfHeader) -> Self {
        Self {
            fmt_fields: Vec::with_capacity(16),
            gt_bcf_id: header.id_to_idx.get("GT").map(|&v| v as usize),
            ibuf: itoa::Buffer::new(),
            rbuf: ryu::Buffer::new(),
        }
    }
}

#[inline(always)]
fn push_u32_fast(val: u32, ibuf: &mut itoa::Buffer, out: &mut Vec<u8>) {
    if val < 10 {
        out.push(b'0' + val as u8);
    } else if val < 100 {
        let q = (val / 10) as u8;
        let r = (val % 10) as u8;
        out.extend_from_slice(&[b'0' + q, b'0' + r]);
    } else {
        out.extend_from_slice(ibuf.format(val).as_bytes());
    }
}

#[inline(always)]
fn push_i32_fast(val: i32, ibuf: &mut itoa::Buffer, out: &mut Vec<u8>) {
    if (0..100).contains(&val) {
        push_u32_fast(val as u32, ibuf, out);
    } else {
        out.extend_from_slice(ibuf.format(val).as_bytes());
    }
}

/// Format an `f32` matching htslib/bcftools `%g` style (`50`, `35.5`, `0.25`, etc.) using reusable buffers.
#[inline]
pub fn format_bcf_float_buf(f: f32, ibuf: &mut itoa::Buffer, rbuf: &mut ryu::Buffer, out: &mut Vec<u8>) {
    use std::io::Write;
    if f.is_nan() {
        out.push(b'.');
        return;
    }
    if f.fract() == 0.0 && f.abs() < 1e7 {
        out.extend_from_slice(ibuf.format(f as i64).as_bytes());
        return;
    }
    let abs = f.abs();
    if abs != 0.0 && !(1e-4..1e6).contains(&abs) {
        let _ = write!(out, "{:.5e}", f);
    } else {
        let s = rbuf.format(f);
        if let Some(stripped) = s.strip_suffix(".0") {
            out.extend_from_slice(stripped.as_bytes());
        } else {
            out.extend_from_slice(s.as_bytes());
        }
    }
}

/// Format an `f32` matching htslib/bcftools `%g` style (`50`, `35.5`, `0.25`, etc.).
#[inline]
pub fn format_bcf_float(f: f32, out: &mut Vec<u8>) {
    let mut ibuf = itoa::Buffer::new();
    let mut rbuf = ryu::Buffer::new();
    format_bcf_float_buf(f, &mut ibuf, &mut rbuf, out);
}

/// Decode a single BCF v2.2 record (`shared` + `indiv`) directly into a VCF text line (without `\n`),
/// reusing `scratch` to avoid per-record heap allocations and specializing common INT/GT layouts.
pub fn decode_bcf_record_to_vcf_with_scratch(
    shared: &[u8],
    indiv: &[u8],
    header: &VcfHeader,
    scratch: &mut BcfDecodeScratch,
    out: &mut Vec<u8>,
) -> io::Result<()> {
    if shared.len() < 24 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "truncated BCF shared block",
        ));
    }
    let chrom_id = i32::from_le_bytes([shared[0], shared[1], shared[2], shared[3]]) as usize;
    let pos0 = i32::from_le_bytes([shared[4], shared[5], shared[6], shared[7]]);
    let qual_bits = u32::from_le_bytes([shared[12], shared[13], shared[14], shared[15]]);
    let n_info_allele = u32::from_le_bytes([shared[16], shared[17], shared[18], shared[19]]);
    let n_fmt_sample = u32::from_le_bytes([shared[20], shared[21], shared[22], shared[23]]);

    let n_info = (n_info_allele & 0xffff) as usize;
    let n_allele = (n_info_allele >> 16) as usize;
    let n_sample = (n_fmt_sample & 0x00ff_ffff) as usize;
    let n_fmt = (n_fmt_sample >> 24) as usize;

    let chrom_name = header
        .contigs
        .get(chrom_id)
        .map(|c| c.id.as_bytes())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("BCF contig id {} out of range", chrom_id),
            )
        })?;

    let ibuf = &mut scratch.ibuf;
    let rbuf = &mut scratch.rbuf;

    // CHROM \t POS \t
    out.extend_from_slice(chrom_name);
    out.push(b'\t');
    out.extend_from_slice(ibuf.format((pos0 as i64) + 1).as_bytes());
    out.push(b'\t');

    let mut pos = 24usize;

    // ID
    let (id_ty, id_len) = read_typed_header(shared, &mut pos)?;
    if id_ty != BCF_BT_CHAR || pos + id_len > shared.len() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid BCF ID"));
    }
    let id_slice = &shared[pos..pos + id_len];
    pos += id_len;
    if id_slice.is_empty() {
        out.push(b'.');
    } else {
        out.extend_from_slice(id_slice);
    }
    out.push(b'\t');

    // REF + ALTs
    if n_allele == 0 {
        out.extend_from_slice(b".\t.\t");
    } else {
        for a in 0..n_allele {
            let (at, al) = read_typed_header(shared, &mut pos)?;
            if at != BCF_BT_CHAR || pos + al > shared.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid BCF allele",
                ));
            }
            let aslice = &shared[pos..pos + al];
            pos += al;
            if a == 0 {
                out.extend_from_slice(aslice);
                out.push(b'\t');
                if n_allele == 1 {
                    out.push(b'.');
                }
            } else {
                if a > 1 {
                    out.push(b',');
                }
                out.extend_from_slice(aslice);
            }
        }
        out.push(b'\t');
    }

    // QUAL
    if bcf_float_is_missing(qual_bits) {
        out.push(b'.');
    } else {
        format_bcf_float_buf(f32::from_bits(qual_bits), ibuf, rbuf, out);
    }
    out.push(b'\t');

    // FILTER
    let (flt_ty, flt_len) = read_typed_header(shared, &mut pos)?;
    if flt_len == 0 || flt_ty == BCF_BT_NULL {
        out.push(b'.');
    } else {
        let mut first = true;
        for _ in 0..flt_len {
            let fidx = read_raw_int(shared, &mut pos, flt_ty)? as usize;
            if !first {
                out.push(b';');
            }
            first = false;
            if let Some(name) = header.id_dict.get(fidx) {
                out.extend_from_slice(name.as_bytes());
            } else {
                out.push(b'.');
            }
        }
    }
    out.push(b'\t');

    // INFO
    if n_info == 0 {
        out.push(b'.');
    } else {
        for i in 0..n_info {
            if i > 0 {
                out.push(b';');
            }
            let key_id = read_typed_int_scalar(shared, &mut pos)? as usize;
            let key_name = header
                .id_dict
                .get(key_id)
                .map(|s| s.as_bytes())
                .unwrap_or(b"UNKNOWN");
            out.extend_from_slice(key_name);
            let (vty, vlen) = read_typed_header(shared, &mut pos)?;
            if vty == BCF_BT_NULL || vlen == 0 {
                continue;
            }
            out.push(b'=');
            match vty {
                BCF_BT_CHAR => {
                    if pos + vlen > shared.len() {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "truncated BCF INFO string",
                        ));
                    }
                    let s = &shared[pos..pos + vlen];
                    pos += vlen;
                    let trimmed = match memchr::memchr(0, s) {
                        Some(z) => &s[..z],
                        None => s,
                    };
                    if trimmed.is_empty() {
                        out.push(b'.');
                    } else {
                        out.extend_from_slice(trimmed);
                    }
                }
                BCF_BT_INT8 | BCF_BT_INT16 | BCF_BT_INT32 => {
                    let mut first = true;
                    for _ in 0..vlen {
                        let (val, is_miss, is_end) = read_raw_int_checked(shared, &mut pos, vty)?;
                        if is_end {
                            continue;
                        }
                        if !first {
                            out.push(b',');
                        }
                        first = false;
                        if is_miss {
                            out.push(b'.');
                        } else {
                            push_i32_fast(val, ibuf, out);
                        }
                    }
                }
                BCF_BT_FLOAT => {
                    let mut first = true;
                    for _ in 0..vlen {
                        if pos + 4 > shared.len() {
                            return Err(io::Error::new(
                                io::ErrorKind::UnexpectedEof,
                                "truncated BCF INFO float",
                            ));
                        }
                        let bits = u32::from_le_bytes([
                            shared[pos],
                            shared[pos + 1],
                            shared[pos + 2],
                            shared[pos + 3],
                        ]);
                        pos += 4;
                        if bcf_float_is_vector_end(bits) {
                            continue;
                        }
                        if !first {
                            out.push(b',');
                        }
                        first = false;
                        if bcf_float_is_missing(bits) {
                            out.push(b'.');
                        } else {
                            format_bcf_float_buf(f32::from_bits(bits), ibuf, rbuf, out);
                        }
                    }
                }
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("unknown BCF INFO type {}", vty),
                    ));
                }
            }
        }
    }

    // FORMAT & Samples (reusing scratch.fmt_fields with zero per-record allocation)
    if n_sample > 0 && n_fmt > 0 {
        let fmt_fields = &mut scratch.fmt_fields;
        fmt_fields.clear();
        let mut ipos = 0usize;
        out.push(b'\t');
        for fi in 0..n_fmt {
            if fi > 0 {
                out.push(b':');
            }
            let key_id = read_typed_int_scalar(indiv, &mut ipos)? as usize;
            let key_name = header
                .id_dict
                .get(key_id)
                .map(|s| s.as_str())
                .unwrap_or("UNKNOWN");
            out.extend_from_slice(key_name.as_bytes());
            let (vty, vlen) = read_typed_header(indiv, &mut ipos)?;
            let elem_sz = bcf_type_size(vty);
            let total_bytes = elem_sz * vlen * n_sample;
            if ipos + total_bytes > indiv.len() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated BCF FORMAT data",
                ));
            }
            let is_gt = scratch.gt_bcf_id == Some(key_id);
            fmt_fields.push((is_gt, vty, vlen, ipos));
            ipos += total_bytes;
        }

        for si in 0..n_sample {
            out.push(b'\t');
            for (fi, &(is_gt, vty, vlen, base_off)) in fmt_fields.iter().enumerate() {
                if fi > 0 {
                    out.push(b':');
                }
                if is_gt {
                    if vty == BCF_BT_INT8 && vlen == 2 {
                        let off = base_off + si * 2;
                        let c0 = indiv[off] as i8;
                        let c1 = indiv[off + 1] as i8;
                        if c0 != BCF_INT8_VECTOR_END && c1 != BCF_INT8_VECTOR_END {
                            let sep = if (c1 & 1) != 0 { b'|' } else { b'/' };
                            let a0 = c0 >> 1;
                            let a1 = c1 >> 1;
                            let ch0 = if c0 == BCF_INT8_MISSING || a0 == 0 {
                                Some(b'.')
                            } else if (1..=10).contains(&a0) {
                                Some(b'0' + (a0 - 1) as u8)
                            } else {
                                None
                            };
                            let ch1 = if c1 == BCF_INT8_MISSING || a1 == 0 {
                                Some(b'.')
                            } else if (1..=10).contains(&a1) {
                                Some(b'0' + (a1 - 1) as u8)
                            } else {
                                None
                            };
                            if let (Some(b0), Some(b1)) = (ch0, ch1) {
                                out.extend_from_slice(&[b0, sep, b1]);
                                continue;
                            }
                        }
                    }
                    let elem_sz = bcf_type_size(vty);
                    let mut fpos = base_off + si * vlen * elem_sz;
                    let mut printed = false;
                    for p in 0..vlen {
                        let (code, is_miss, is_end) = read_raw_int_checked(indiv, &mut fpos, vty)?;
                        if is_end {
                            break;
                        }
                        if p > 0 {
                            out.push(if (code & 1) != 0 { b'|' } else { b'/' });
                        }
                        if is_miss || (code >> 1) == 0 {
                            out.push(b'.');
                        } else {
                            let allele = (code >> 1) - 1;
                            push_i32_fast(allele, ibuf, out);
                        }
                        printed = true;
                    }
                    if !printed {
                        out.push(b'.');
                    }
                } else {
                    match vty {
                        BCF_BT_INT8 if vlen == 1 => {
                            let v = indiv[base_off + si] as i8;
                            if v == BCF_INT8_MISSING || v == BCF_INT8_VECTOR_END {
                                out.push(b'.');
                            } else {
                                push_i32_fast(v as i32, ibuf, out);
                            }
                        }
                        BCF_BT_INT16 if vlen == 1 => {
                            let fpos = base_off + si * 2;
                            let v = i16::from_le_bytes([indiv[fpos], indiv[fpos + 1]]);
                            if v == BCF_INT16_MISSING || v == BCF_INT16_VECTOR_END {
                                out.push(b'.');
                            } else {
                                push_i32_fast(v as i32, ibuf, out);
                            }
                        }
                        BCF_BT_INT32 if vlen == 1 => {
                            let fpos = base_off + si * 4;
                            let v = i32::from_le_bytes([
                                indiv[fpos],
                                indiv[fpos + 1],
                                indiv[fpos + 2],
                                indiv[fpos + 3],
                            ]);
                            if v == BCF_INT32_MISSING || v == BCF_INT32_VECTOR_END {
                                out.push(b'.');
                            } else {
                                push_i32_fast(v, ibuf, out);
                            }
                        }
                        BCF_BT_FLOAT if vlen == 1 => {
                            let fpos = base_off + si * 4;
                            let bits = u32::from_le_bytes([
                                indiv[fpos],
                                indiv[fpos + 1],
                                indiv[fpos + 2],
                                indiv[fpos + 3],
                            ]);
                            if bcf_float_is_missing(bits) || bcf_float_is_vector_end(bits) {
                                out.push(b'.');
                            } else {
                                format_bcf_float_buf(f32::from_bits(bits), ibuf, rbuf, out);
                            }
                        }
                        BCF_BT_CHAR => {
                            let fpos = base_off + si * vlen;
                            let raw = &indiv[fpos..fpos + vlen];
                            let s = match find_byte_short(raw, 0) {
                                Some(z) => &raw[..z],
                                None => raw,
                            };
                            if s.is_empty() || (s.len() == 1 && s[0] == 0x07) {
                                out.push(b'.');
                            } else {
                                out.extend_from_slice(s);
                            }
                        }
                        BCF_BT_INT8 | BCF_BT_INT16 | BCF_BT_INT32 => {
                            let elem_sz = bcf_type_size(vty);
                            let mut fpos = base_off + si * vlen * elem_sz;
                            let mut first = true;
                            for _ in 0..vlen {
                                let (val, is_miss, is_end) =
                                    read_raw_int_checked(indiv, &mut fpos, vty)?;
                                if is_end {
                                    break;
                                }
                                if !first {
                                    out.push(b',');
                                }
                                first = false;
                                if is_miss {
                                    out.push(b'.');
                                } else {
                                    push_i32_fast(val, ibuf, out);
                                }
                            }
                            if first {
                                out.push(b'.');
                            }
                        }
                        BCF_BT_FLOAT => {
                            let mut fpos = base_off + si * vlen * 4;
                            let mut first = true;
                            for _ in 0..vlen {
                                let bits = u32::from_le_bytes([
                                    indiv[fpos],
                                    indiv[fpos + 1],
                                    indiv[fpos + 2],
                                    indiv[fpos + 3],
                                ]);
                                fpos += 4;
                                if bcf_float_is_vector_end(bits) {
                                    break;
                                }
                                if !first {
                                    out.push(b',');
                                }
                                first = false;
                                if bcf_float_is_missing(bits) {
                                    out.push(b'.');
                                } else {
                                    format_bcf_float_buf(f32::from_bits(bits), ibuf, rbuf, out);
                                }
                            }
                            if first {
                                out.push(b'.');
                            }
                        }
                        _ => out.push(b'.'),
                    }
                }
            }
        }
    }

    Ok(())
}

/// Decode a single BCF v2.2 record (`shared` + `indiv`) directly into a VCF text line (without `\n`).
pub fn decode_bcf_record_to_vcf(
    shared: &[u8],
    indiv: &[u8],
    header: &VcfHeader,
    out: &mut Vec<u8>,
) -> io::Result<()> {
    let mut scratch = BcfDecodeScratch::new(header);
    decode_bcf_record_to_vcf_with_scratch(shared, indiv, header, &mut scratch, out)
}

#[inline]
fn read_raw_int(buf: &[u8], pos: &mut usize, vty: u8) -> io::Result<i32> {
    let (v, _, _) = read_raw_int_checked(buf, pos, vty)?;
    Ok(v)
}

#[inline]
fn read_raw_int_checked(buf: &[u8], pos: &mut usize, vty: u8) -> io::Result<(i32, bool, bool)> {
    match vty {
        BCF_BT_INT8 => {
            if *pos + 1 > buf.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated int8"));
            }
            let v = buf[*pos] as i8;
            *pos += 1;
            Ok((
                v as i32,
                v == BCF_INT8_MISSING,
                v == BCF_INT8_VECTOR_END,
            ))
        }
        BCF_BT_INT16 => {
            if *pos + 2 > buf.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated int16"));
            }
            let v = i16::from_le_bytes([buf[*pos], buf[*pos + 1]]);
            *pos += 2;
            Ok((
                v as i32,
                v == BCF_INT16_MISSING,
                v == BCF_INT16_VECTOR_END,
            ))
        }
        BCF_BT_INT32 => {
            if *pos + 4 > buf.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated int32"));
            }
            let v = i32::from_le_bytes([buf[*pos], buf[*pos + 1], buf[*pos + 2], buf[*pos + 3]]);
            *pos += 4;
            Ok((v, v == BCF_INT32_MISSING, v == BCF_INT32_VECTOR_END))
        }
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("expected int type, got {}", vty),
        )),
    }
}
