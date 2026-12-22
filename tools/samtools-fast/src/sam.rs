use std::io;

use crate::bam::{reg2bin, BamHeader, BamRecRef, BAM_FUNMAP, CIGAR_OPS};
use crate::simd;

/// Format a validated BAM record as a single SAM line (including trailing `\n`).
pub fn format_bam_to_sam(rec: BamRecRef<'_>, hdr: &BamHeader, out: &mut Vec<u8>) {
    let mut ibuf = itoa::Buffer::new();

    // 1. QNAME
    out.extend_from_slice(rec.qname());
    out.push(b'\t');

    // 2. FLAG
    out.extend_from_slice(ibuf.format(rec.flag()).as_bytes());
    out.push(b'\t');

    // 3. RNAME
    let tid = rec.tid();
    if tid >= 0 && (tid as usize) < hdr.refs.len() {
        out.extend_from_slice(hdr.refs[tid as usize].0.as_bytes());
    } else {
        out.push(b'*');
    }
    out.push(b'\t');

    // 4. POS (1-based)
    out.extend_from_slice(ibuf.format(rec.pos() + 1).as_bytes());
    out.push(b'\t');

    // 5. MAPQ
    out.extend_from_slice(ibuf.format(rec.mapq()).as_bytes());
    out.push(b'\t');

    // 6. CIGAR
    let n_cigar = rec.n_cigar_op();
    if n_cigar == 0 {
        out.push(b'*');
    } else {
        let base = rec.cigar_offset();
        for i in 0..n_cigar {
            let off = base + i * 4;
            let op_len = u32::from_le_bytes([
                rec.raw[off],
                rec.raw[off + 1],
                rec.raw[off + 2],
                rec.raw[off + 3],
            ]);
            let len = op_len >> 4;
            let op = (op_len & 0x0F) as usize;
            out.extend_from_slice(ibuf.format(len).as_bytes());
            out.push(if op < CIGAR_OPS.len() { CIGAR_OPS[op] } else { b'?' });
        }
    }
    out.push(b'\t');

    // 7. RNEXT
    let mtid = rec.mtid();
    if mtid < 0 || (mtid as usize) >= hdr.refs.len() {
        out.push(b'*');
    } else if mtid == tid {
        out.push(b'=');
    } else {
        out.extend_from_slice(hdr.refs[mtid as usize].0.as_bytes());
    }
    out.push(b'\t');

    // 8. PNEXT (1-based)
    out.extend_from_slice(ibuf.format(rec.mpos() + 1).as_bytes());
    out.push(b'\t');

    // 9. TLEN
    out.extend_from_slice(ibuf.format(rec.tlen()).as_bytes());
    out.push(b'\t');

    // 10. SEQ (SIMD 4-bit decode, no zero-fill!)
    let l_seq = rec.l_seq();
    if l_seq == 0 {
        out.push(b'*');
    } else {
        let start = out.len();
        out.reserve(l_seq);
        unsafe {
            out.set_len(start + l_seq);
        }
        simd::decode_seq(rec.seq_packed(), l_seq, &mut out[start..start + l_seq]);
    }
    out.push(b'\t');

    // 11. QUAL (SIMD +33, no zero-fill!)
    if l_seq == 0 {
        out.push(b'*');
    } else {
        let qual = rec.qual();
        if qual[0] == 0xFF {
            out.push(b'*');
        } else {
            let start = out.len();
            out.reserve(l_seq);
            unsafe {
                out.set_len(start + l_seq);
            }
            simd::qual_to_ascii(qual, &mut out[start..start + l_seq]);
        }
    }

    // 12+. AUX tags
    let aux = rec.aux();
    let mut p = 0;
    while p + 3 <= aux.len() {
        let t0 = aux[p];
        let t1 = aux[p + 1];
        let vtype = aux[p + 2];
        p += 3;
        out.push(b'\t');
        out.push(t0);
        out.push(t1);
        out.push(b':');
        match vtype {
            b'A' => {
                if p >= aux.len() {
                    break;
                }
                out.extend_from_slice(b"A:");
                out.push(aux[p]);
                p += 1;
            }
            b'c' => {
                if p >= aux.len() {
                    break;
                }
                out.extend_from_slice(b"i:");
                out.extend_from_slice(ibuf.format(aux[p] as i8).as_bytes());
                p += 1;
            }
            b'C' => {
                if p >= aux.len() {
                    break;
                }
                out.extend_from_slice(b"i:");
                out.extend_from_slice(ibuf.format(aux[p]).as_bytes());
                p += 1;
            }
            b's' => {
                if p + 2 > aux.len() {
                    break;
                }
                let v = i16::from_le_bytes([aux[p], aux[p + 1]]);
                out.extend_from_slice(b"i:");
                out.extend_from_slice(ibuf.format(v).as_bytes());
                p += 2;
            }
            b'S' => {
                if p + 2 > aux.len() {
                    break;
                }
                let v = u16::from_le_bytes([aux[p], aux[p + 1]]);
                out.extend_from_slice(b"i:");
                out.extend_from_slice(ibuf.format(v).as_bytes());
                p += 2;
            }
            b'i' => {
                if p + 4 > aux.len() {
                    break;
                }
                let v = i32::from_le_bytes([aux[p], aux[p + 1], aux[p + 2], aux[p + 3]]);
                out.extend_from_slice(b"i:");
                out.extend_from_slice(ibuf.format(v).as_bytes());
                p += 4;
            }
            b'I' => {
                if p + 4 > aux.len() {
                    break;
                }
                let v = u32::from_le_bytes([aux[p], aux[p + 1], aux[p + 2], aux[p + 3]]);
                out.extend_from_slice(b"i:");
                out.extend_from_slice(ibuf.format(v).as_bytes());
                p += 4;
            }
            b'f' => {
                if p + 4 > aux.len() {
                    break;
                }
                let v = f32::from_le_bytes([aux[p], aux[p + 1], aux[p + 2], aux[p + 3]]);
                out.extend_from_slice(b"f:");
                format_c_g_f32(v, out);
                p += 4;
            }
            b'Z' | b'H' => {
                out.push(vtype);
                out.push(b':');
                match memchr::memchr(0, &aux[p..]) {
                    Some(nul) => {
                        out.extend_from_slice(&aux[p..p + nul]);
                        p += nul + 1;
                    }
                    None => {
                        out.extend_from_slice(&aux[p..]);
                        p = aux.len();
                    }
                }
            }
            b'B' => {
                if p + 5 > aux.len() {
                    break;
                }
                let subtype = aux[p];
                let count =
                    u32::from_le_bytes([aux[p + 1], aux[p + 2], aux[p + 3], aux[p + 4]]) as usize;
                p += 5;
                out.extend_from_slice(b"B:");
                out.push(subtype);
                for _ in 0..count {
                    out.push(b',');
                    match subtype {
                        b'c' => {
                            if p >= aux.len() { break; }
                            out.extend_from_slice(ibuf.format(aux[p] as i8).as_bytes());
                            p += 1;
                        }
                        b'C' => {
                            if p >= aux.len() { break; }
                            out.extend_from_slice(ibuf.format(aux[p]).as_bytes());
                            p += 1;
                        }
                        b's' => {
                            if p + 2 > aux.len() { break; }
                            let v = i16::from_le_bytes([aux[p], aux[p + 1]]);
                            out.extend_from_slice(ibuf.format(v).as_bytes());
                            p += 2;
                        }
                        b'S' => {
                            if p + 2 > aux.len() { break; }
                            let v = u16::from_le_bytes([aux[p], aux[p + 1]]);
                            out.extend_from_slice(ibuf.format(v).as_bytes());
                            p += 2;
                        }
                        b'i' => {
                            if p + 4 > aux.len() { break; }
                            let v = i32::from_le_bytes([aux[p], aux[p + 1], aux[p + 2], aux[p + 3]]);
                            out.extend_from_slice(ibuf.format(v).as_bytes());
                            p += 4;
                        }
                        b'I' => {
                            if p + 4 > aux.len() { break; }
                            let v = u32::from_le_bytes([aux[p], aux[p + 1], aux[p + 2], aux[p + 3]]);
                            out.extend_from_slice(ibuf.format(v).as_bytes());
                            p += 4;
                        }
                        b'f' => {
                            if p + 4 > aux.len() { break; }
                            let v = f32::from_le_bytes([aux[p], aux[p + 1], aux[p + 2], aux[p + 3]]);
                            format_c_g_f32(v, out);
                            p += 4;
                        }
                        _ => break,
                    }
                }
            }
            _ => break,
        }
    }
    out.push(b'\n');
}

/// Format an f32 matching C `printf("%g", (double)v)` used by htslib.
fn format_c_g_f32(v: f32, out: &mut Vec<u8>) {
    use std::io::Write;
    let d = v as f64;
    if d == 0.0 {
        if d.is_sign_negative() {
            out.extend_from_slice(b"-0");
        } else {
            out.push(b'0');
        }
        return;
    }
    let abs = d.abs();
    if abs >= 1e-4 && abs < 1e6 {
        let mut tmp = Vec::with_capacity(24);
        // Compute 6 significant digits
        let exp = abs.log10().floor() as i32;
        let frac = (5 - exp).max(0) as usize;
        let _ = write!(&mut tmp, "{:.*}", frac, d);
        if tmp.contains(&b'.') {
            while tmp.last() == Some(&b'0') {
                tmp.pop();
            }
            if tmp.last() == Some(&b'.') {
                tmp.pop();
            }
        }
        out.extend_from_slice(&tmp);
    } else {
        let mut tmp = Vec::with_capacity(24);
        let _ = write!(&mut tmp, "{:.5e}", d);
        if let Some(epos) = tmp.iter().position(|&b| b == b'e') {
            let mut mant = tmp[..epos].to_vec();
            if mant.contains(&b'.') {
                while mant.last() == Some(&b'0') {
                    mant.pop();
                }
                if mant.last() == Some(&b'.') {
                    mant.pop();
                }
            }
            let exp_val: i32 = std::str::from_utf8(&tmp[epos + 1..])
                .unwrap_or("0")
                .parse()
                .unwrap_or(0);
            out.extend_from_slice(&mant);
            let _ = write!(out, "e{:+03}", exp_val);
        } else {
            out.extend_from_slice(&tmp);
        }
    }
}

/// Parse SAM header lines from the start of `data`.
/// Returns `(BamHeader, offset_of_first_alignment)`.
pub fn parse_sam_header(data: &[u8]) -> io::Result<(BamHeader, usize)> {
    let mut text = Vec::new();
    let mut refs: Vec<(String, u32)> = Vec::new();
    let mut pos = 0;

    while pos < data.len() {
        let line_end = match memchr::memchr(b'\n', &data[pos..]) {
            Some(off) => pos + off,
            None => data.len(),
        };
        let mut line = &data[pos..line_end];
        if line.last() == Some(&b'\r') {
            line = &line[..line.len() - 1];
        }
        if line.is_empty() {
            pos = (line_end + 1).min(data.len());
            continue;
        }
        if line[0] != b'@' {
            break;
        }
        text.extend_from_slice(line);
        text.push(b'\n');

        if line.starts_with(b"@SQ\t") {
            let mut sn: Option<String> = None;
            let mut ln: Option<u32> = None;
            for field in line[4..].split(|&b| b == b'\t') {
                if let Some(rest) = field.strip_prefix(b"SN:") {
                    sn = Some(
                        std::str::from_utf8(rest)
                            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-UTF8 @SQ SN"))?
                            .to_string(),
                    );
                } else if let Some(rest) = field.strip_prefix(b"LN:") {
                    let v: u32 = std::str::from_utf8(rest)
                        .ok()
                        .and_then(|s| s.parse().ok())
                        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid @SQ LN"))?;
                    ln = Some(v);
                }
            }
            if let (Some(name), Some(length)) = (sn, ln) {
                refs.push((name, length));
            } else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "malformed @SQ line missing SN or LN",
                ));
            }
        }
        pos = (line_end + 1).min(data.len());
    }

    Ok((BamHeader::new(text, refs), pos))
}

/// Parse a single SAM alignment line into binary BAM record bytes (WITHOUT 4-byte `block_size` prefix,
/// or WITH prefix when `with_block_size` is true).
pub fn parse_sam_line_to_bam(
    mut line: &[u8],
    hdr: &BamHeader,
    out: &mut Vec<u8>,
    with_block_size: bool,
) -> io::Result<()> {
    if line.last() == Some(&b'\r') {
        line = &line[..line.len() - 1];
    }
    let mut fields = line.split(|&b| b == b'\t');
    let qname = fields.next().ok_or_else(|| invalid_sam("missing QNAME"))?;
    let flag_b = fields.next().ok_or_else(|| invalid_sam("missing FLAG"))?;
    let rname_b = fields.next().ok_or_else(|| invalid_sam("missing RNAME"))?;
    let pos_b = fields.next().ok_or_else(|| invalid_sam("missing POS"))?;
    let mapq_b = fields.next().ok_or_else(|| invalid_sam("missing MAPQ"))?;
    let cigar_b = fields.next().ok_or_else(|| invalid_sam("missing CIGAR"))?;
    let rnext_b = fields.next().ok_or_else(|| invalid_sam("missing RNEXT"))?;
    let pnext_b = fields.next().ok_or_else(|| invalid_sam("missing PNEXT"))?;
    let tlen_b = fields.next().ok_or_else(|| invalid_sam("missing TLEN"))?;
    let seq_b = fields.next().ok_or_else(|| invalid_sam("missing SEQ"))?;
    let qual_b = fields.next().ok_or_else(|| invalid_sam("missing QUAL"))?;

    if qname.is_empty() || qname.len() > 254 {
        return Err(invalid_sam("invalid QNAME length"));
    }
    let flag = parse_u16(flag_b)?;
    let tid = if rname_b == b"*" {
        -1i32
    } else {
        let s = std::str::from_utf8(rname_b).map_err(|_| invalid_sam("non-UTF8 RNAME"))?;
        *hdr.ref_map
            .get(s)
            .ok_or_else(|| invalid_sam(&format!("unknown reference '{}'", s)))?
    };
    let pos_1 = parse_i32(pos_b)?;
    if pos_1 < 0 {
        return Err(invalid_sam("negative POS"));
    }
    let pos = pos_1 - 1;
    let mapq = parse_u8(mapq_b)?;

    // Parse CIGAR onto stack (zero heap alloc for <= 64 ops!)
    let mut cigar_stack = [0u32; 64];
    let mut cigar_len: usize = 0;
    let mut cigar_heap: Vec<u32> = Vec::new();
    let mut rlen = 0i32;
    if cigar_b != b"*" {
        let mut i = 0;
        while i < cigar_b.len() {
            let start = i;
            let mut val: u32 = 0;
            while i < cigar_b.len() && cigar_b[i].is_ascii_digit() {
                val = val
                    .checked_mul(10)
                    .and_then(|v| v.checked_add((cigar_b[i] - b'0') as u32))
                    .ok_or_else(|| invalid_sam("CIGAR length overflow"))?;
                i += 1;
            }
            if i == start || i >= cigar_b.len() || val == 0 {
                return Err(invalid_sam("malformed CIGAR string"));
            }
            let op_code: u32 = match cigar_b[i] {
                b'M' => 0,
                b'I' => 1,
                b'D' => 2,
                b'N' => 3,
                b'S' => 4,
                b'H' => 5,
                b'P' => 6,
                b'=' => 7,
                b'X' => 8,
                _ => return Err(invalid_sam("invalid CIGAR operation")),
            };
            if op_code == 0 || op_code == 2 || op_code == 3 || op_code == 7 || op_code == 8 {
                rlen += val as i32;
            }
            let encoded = (val << 4) | op_code;
            if cigar_heap.is_empty() && cigar_len < 64 {
                cigar_stack[cigar_len] = encoded;
                cigar_len += 1;
            } else {
                if cigar_heap.is_empty() {
                    cigar_heap.extend_from_slice(&cigar_stack[..cigar_len]);
                }
                cigar_heap.push(encoded);
            }
            i += 1;
        }
    }
    let cigar_ops: &[u32] = if cigar_heap.is_empty() {
        &cigar_stack[..cigar_len]
    } else {
        &cigar_heap
    };

    let mtid = if rnext_b == b"*" {
        -1i32
    } else if rnext_b == b"=" {
        tid
    } else {
        let s = std::str::from_utf8(rnext_b).map_err(|_| invalid_sam("non-UTF8 RNEXT"))?;
        *hdr.ref_map
            .get(s)
            .ok_or_else(|| invalid_sam(&format!("unknown RNEXT '{}'", s)))?
    };
    let pnext_1 = parse_i32(pnext_b)?;
    if pnext_1 < 0 {
        return Err(invalid_sam("negative PNEXT"));
    }
    let mpos = pnext_1 - 1;
    let tlen = parse_i32(tlen_b)?;

    let l_seq = if seq_b == b"*" { 0 } else { seq_b.len() };
    if qual_b != b"*" && qual_b.len() != l_seq {
        return Err(invalid_sam("SEQ and QUAL length mismatch"));
    }

    let bin = if (flag & BAM_FUNMAP) != 0 || tid < 0 {
        if pos >= 0 {
            reg2bin(pos, pos + 1)
        } else {
            reg2bin(-1, 0)
        }
    } else {
        let eff_rlen = if rlen > 0 { rlen } else { 1 };
        reg2bin(pos, pos + eff_rlen)
    };

    let size_pos = out.len();
    if with_block_size {
        out.extend_from_slice(&0u32.to_le_bytes());
    }
    let body_start = out.len();

    let l_read_name = (qname.len() + 1) as u8;
    let n_cigar_op = cigar_ops.len() as u16;
    out.extend_from_slice(&tid.to_le_bytes());
    out.extend_from_slice(&pos.to_le_bytes());
    out.push(l_read_name);
    out.push(mapq);
    out.extend_from_slice(&bin.to_le_bytes());
    out.extend_from_slice(&n_cigar_op.to_le_bytes());
    out.extend_from_slice(&flag.to_le_bytes());
    out.extend_from_slice(&(l_seq as i32).to_le_bytes());
    out.extend_from_slice(&mtid.to_le_bytes());
    out.extend_from_slice(&mpos.to_le_bytes());
    out.extend_from_slice(&tlen.to_le_bytes());
    out.extend_from_slice(qname);
    out.push(0);
    for &op in cigar_ops {
        out.extend_from_slice(&op.to_le_bytes());
    }

    // Packed SEQ (no zero-fill!)
    let seq_bytes = (l_seq + 1) >> 1;
    if seq_bytes > 0 {
        let s = out.len();
        out.reserve(seq_bytes);
        unsafe {
            out.set_len(s + seq_bytes);
        }
        simd::encode_seq(seq_b, &mut out[s..s + seq_bytes]);
    }

    // Raw QUAL (no zero-fill!)
    if l_seq > 0 {
        let s = out.len();
        if qual_b == b"*" {
            out.resize(s + l_seq, 0xFF);
        } else {
            out.reserve(l_seq);
            unsafe {
                out.set_len(s + l_seq);
            }
            simd::ascii_to_qual(qual_b, &mut out[s..s + l_seq]);
        }
    }

    // Aux tags
    for tag in fields {
        if tag.is_empty() {
            continue;
        }
        encode_sam_aux_tag(tag, out)?;
    }

    if with_block_size {
        let bsize = (out.len() - body_start) as u32;
        out[size_pos..size_pos + 4].copy_from_slice(&bsize.to_le_bytes());
    }
    Ok(())
}

fn encode_sam_aux_tag(tag: &[u8], out: &mut Vec<u8>) -> io::Result<()> {
    if tag.len() < 5 || tag[2] != b':' || tag[4] != b':' {
        return Err(invalid_sam("malformed aux tag"));
    }
    let val = &tag[5..];
    out.push(tag[0]);
    out.push(tag[1]);
    match tag[3] {
        b'A' => {
            if val.len() != 1 {
                return Err(invalid_sam("aux A tag must be 1 char"));
            }
            out.push(b'A');
            out.push(val[0]);
        }
        b'i' => {
            let v: i64 = parse_i64_fast(val)?;
            if v >= 0 {
                if v <= u8::MAX as i64 {
                    out.push(b'C');
                    out.push(v as u8);
                } else if v <= u16::MAX as i64 {
                    out.push(b'S');
                    out.extend_from_slice(&(v as u16).to_le_bytes());
                } else if v <= i32::MAX as i64 {
                    out.push(b'i');
                    out.extend_from_slice(&(v as i32).to_le_bytes());
                } else if v <= u32::MAX as i64 {
                    out.push(b'I');
                    out.extend_from_slice(&(v as u32).to_le_bytes());
                } else {
                    return Err(invalid_sam("aux integer out of 32-bit range"));
                }
            } else if v >= i8::MIN as i64 {
                out.push(b'c');
                out.push((v as i8) as u8);
            } else if v >= i16::MIN as i64 {
                out.push(b's');
                out.extend_from_slice(&(v as i16).to_le_bytes());
            } else if v >= i32::MIN as i64 {
                out.push(b'i');
                out.extend_from_slice(&(v as i32).to_le_bytes());
            } else {
                return Err(invalid_sam("aux negative integer out of 32-bit range"));
            }
        }
        b'f' => {
            let s = std::str::from_utf8(val).map_err(|_| invalid_sam("non-UTF8 aux float"))?;
            let v: f32 = s.parse().map_err(|_| invalid_sam("invalid aux float"))?;
            out.push(b'f');
            out.extend_from_slice(&v.to_le_bytes());
        }
        b'Z' | b'H' => {
            out.push(tag[3]);
            out.extend_from_slice(val);
            out.push(0);
        }
        b'B' => {
            if val.is_empty() {
                return Err(invalid_sam("empty aux B tag"));
            }
            let subtype = val[0];
            let items: Vec<&[u8]> = if val.len() > 2 && val[1] == b',' {
                val[2..].split(|&b| b == b',').collect()
            } else if val.len() == 1 {
                Vec::new()
            } else {
                return Err(invalid_sam("malformed aux B array"));
            };
            out.push(b'B');
            out.push(subtype);
            out.extend_from_slice(&(items.len() as u32).to_le_bytes());
            for it in items {
                let s = std::str::from_utf8(it).map_err(|_| invalid_sam("non-UTF8 aux B item"))?;
                match subtype {
                    b'c' => out.push((s.parse::<i8>().map_err(|_| invalid_sam("bad B:c"))?) as u8),
                    b'C' => out.push(s.parse::<u8>().map_err(|_| invalid_sam("bad B:C"))?),
                    b's' => out.extend_from_slice(
                        &(s.parse::<i16>().map_err(|_| invalid_sam("bad B:s"))?).to_le_bytes(),
                    ),
                    b'S' => out.extend_from_slice(
                        &(s.parse::<u16>().map_err(|_| invalid_sam("bad B:S"))?).to_le_bytes(),
                    ),
                    b'i' => out.extend_from_slice(
                        &(s.parse::<i32>().map_err(|_| invalid_sam("bad B:i"))?).to_le_bytes(),
                    ),
                    b'I' => out.extend_from_slice(
                        &(s.parse::<u32>().map_err(|_| invalid_sam("bad B:I"))?).to_le_bytes(),
                    ),
                    b'f' => out.extend_from_slice(
                        &(s.parse::<f32>().map_err(|_| invalid_sam("bad B:f"))?).to_le_bytes(),
                    ),
                    _ => return Err(invalid_sam("unknown aux B subtype")),
                }
            }
        }
        _ => return Err(invalid_sam("unknown aux tag type")),
    }
    Ok(())
}

#[inline]
fn invalid_sam(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("malformed SAM: {}", msg))
}

#[inline]
fn parse_u16(b: &[u8]) -> io::Result<u16> {
    if b.is_empty() {
        return Err(invalid_sam("empty integer"));
    }
    let mut v: u32 = 0;
    for &c in b {
        if !c.is_ascii_digit() {
            return Err(invalid_sam("non-digit in u16"));
        }
        v = v * 10 + (c - b'0') as u32;
        if v > u16::MAX as u32 {
            return Err(invalid_sam("u16 overflow"));
        }
    }
    Ok(v as u16)
}

#[inline]
fn parse_u8(b: &[u8]) -> io::Result<u8> {
    let v = parse_u16(b)?;
    if v > 255 {
        return Err(invalid_sam("u8 overflow"));
    }
    Ok(v as u8)
}

#[inline]
fn parse_i64_fast(b: &[u8]) -> io::Result<i64> {
    if b.is_empty() {
        return Err(invalid_sam("empty aux int"));
    }
    let (neg, digits) = if b[0] == b'-' {
        (true, &b[1..])
    } else {
        (false, b)
    };
    if digits.is_empty() {
        return Err(invalid_sam("empty aux int digits"));
    }
    let mut v: i64 = 0;
    for &c in digits {
        if !c.is_ascii_digit() {
            return Err(invalid_sam("non-digit in aux int"));
        }
        v = v
            .checked_mul(10)
            .and_then(|x| x.checked_add((c - b'0') as i64))
            .ok_or_else(|| invalid_sam("aux int overflow"))?;
    }
    Ok(if neg { -v } else { v })
}

#[inline]
fn parse_i32(b: &[u8]) -> io::Result<i32> {
    if b.is_empty() {
        return Err(invalid_sam("empty i32"));
    }
    let (neg, digits) = if b[0] == b'-' {
        (true, &b[1..])
    } else {
        (false, b)
    };
    if digits.is_empty() {
        return Err(invalid_sam("empty i32 digits"));
    }
    let mut v: i64 = 0;
    for &c in digits {
        if !c.is_ascii_digit() {
            return Err(invalid_sam("non-digit in i32"));
        }
        v = v * 10 + (c - b'0') as i64;
        if v > (i32::MAX as i64) + 1 {
            return Err(invalid_sam("i32 overflow"));
        }
    }
    let signed = if neg { -v } else { v };
    if signed < i32::MIN as i64 || signed > i32::MAX as i64 {
        return Err(invalid_sam("i32 range overflow"));
    }
    Ok(signed as i32)
}
