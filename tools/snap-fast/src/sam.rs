use crate::cli::VERSION;
use crate::index::GenomeIndex;
use crate::seqio::COMP_ASCII;
use crate::simd;
use std::cell::RefCell;

thread_local! {
    static CIGAR_SCRATCH: RefCell<(Vec<u16>, Vec<u8>, Vec<u8>, Vec<u8>)> =
        RefCell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new()));
}

#[cfg(not(feature = "blood-backport"))]
#[inline]
pub fn push_u64(buf: &mut Vec<u8>, mut v: u64) {
    if v == 0 {
        buf.push(b'0');
        return;
    }
    let mut tmp = [0u8; 20];
    let mut i = 20;
    while v > 0 {
        i -= 1;
        tmp[i] = b'0' + (v % 10) as u8;
        v /= 10;
    }
    buf.extend_from_slice(&tmp[i..]);
}

#[cfg(feature = "blood-backport")]
mod packed_decimal {
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../shared/packed_decimal.rs"));
}

#[cfg(feature = "blood-backport")]
#[inline]
pub fn push_u64(buf: &mut Vec<u8>, v: u64) {
    packed_decimal::push_u64(buf, v);
}

#[cfg(all(test, feature = "blood-backport"))]
#[test]
fn packed_output_matches_display() {
    let mut bytes = vec![b'#'];
    for n in [0, 9, 10, 99, 100, 99_999_999, 100_000_000, u64::MAX] {
        bytes.truncate(1);
        push_u64(&mut bytes, n);
        assert_eq!(bytes, format!("#{n}").as_bytes());
    }
}

#[inline]
pub fn push_i64(buf: &mut Vec<u8>, v: i64) {
    if v < 0 {
        buf.push(b'-');
        push_u64(buf, v.unsigned_abs());
    } else {
        push_u64(buf, v as u64);
    }
}

pub fn write_sam_header(out: &mut Vec<u8>, idx: &GenomeIndex, cmd_line: &str, rg: Option<&str>) {
    out.extend_from_slice(b"@HD\tVN:1.6\tSO:unsorted\n");
    for c in &idx.chroms {
        out.extend_from_slice(b"@SQ\tSN:");
        out.extend_from_slice(c.name.as_bytes());
        out.extend_from_slice(b"\tLN:");
        push_u64(out, c.len);
        out.push(b'\n');
    }
    if let Some(rg_str) = rg {
        if rg_str.starts_with("@RG") {
            out.extend_from_slice(rg_str.as_bytes());
            out.push(b'\n');
        } else {
            out.extend_from_slice(b"@RG\tID:");
            out.extend_from_slice(rg_str.as_bytes());
            out.push(b'\n');
        }
    }
    out.extend_from_slice(b"@PG\tID:snap-fast\tPN:snap-fast\tVN:");
    out.extend_from_slice(VERSION.as_bytes());
    out.extend_from_slice(b"\tCL:");
    out.extend_from_slice(cmd_line.as_bytes());
    out.push(b'\n');
}

/// Write exact CIGAR bytes into `cigar_out` and return `(start_off, nm)`.
pub fn build_cigar_into(
    ref_win: &[u8],
    read: &[u8],
    max_dist: u32,
    known_dist: Option<u32>,
    use_eq_x: bool,
    cigar_out: &mut Vec<u8>,
) -> (usize, u32) {
    cigar_out.clear();
    let rlen = read.len();
    if ref_win.len() >= rlen + max_dist as usize {
        let off = max_dist as usize;
        let sub = &ref_win[off..off + rlen];
        let limit = known_dist.unwrap_or(1);
        let nm = simd::hamming_capped(sub, read, limit);
        if nm <= 1 {
            if !use_eq_x {
                push_u64(cigar_out, rlen as u64);
                cigar_out.push(b'M');
            } else if nm == 0 {
                push_u64(cigar_out, rlen as u64);
                cigar_out.push(b'=');
            } else {
                write_eq_x_hamming(cigar_out, sub, read);
            }
            return (off, nm);
        }
        if let Some(kd) = known_dist {
            if nm == kd {
                if !use_eq_x {
                    push_u64(cigar_out, rlen as u64);
                    cigar_out.push(b'M');
                } else {
                    write_eq_x_hamming(cigar_out, sub, read);
                }
                return (off, nm);
            }
        }
    }

    CIGAR_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let (dp, bt, ops, _) = &mut *scratch;
        let w = ref_win.len();
        let eff_max = known_dist.unwrap_or(max_dist).min(max_dist) as usize;
        let center_off = if known_dist.is_some() && w >= rlen + max_dist as usize {
            (max_dist as usize).saturating_sub(eff_max)
        } else {
            0
        };
        let bref = &ref_win[center_off..];
        let bw = if center_off > 0 {
            (rlen + 2 * eff_max).min(bref.len())
        } else {
            w
        };
        let cols = bw + 1;
        let inf = (eff_max + 2) as u16;
        let free_start = (2 * eff_max).min(bw);
        let needed = (rlen + 1) * cols;
        if dp.len() < needed {
            dp.resize(needed, inf);
            bt.resize(needed, 0);
        }
        unsafe {
            let dpp = dp.as_mut_ptr();
            let btp = bt.as_mut_ptr();
            let rp = read.as_ptr();
            let gp = bref.as_ptr();

            for j in 0..=bw {
                *dpp.add(j) = if j <= free_start { 0 } else { inf };
            }

            let two_eff = 2 * eff_max;
            for i in 1..=rlen {
                let r = *rp.add(i - 1);
                let row_off = i * cols;
                let prev_off = (i - 1) * cols;
                *dpp.add(row_off) = (i as u16).min(inf);
                *btp.add(row_off) = 2;
                let j_lo = i;
                let j_hi = (i + two_eff).min(bw);
                if j_lo > 1 {
                    *dpp.add(row_off + j_lo - 1) = inf;
                }
                *dpp.add(prev_off + j_hi) = if i == 1 && j_hi <= free_start { 0 } else { inf };
                if j_hi < bw {
                    *dpp.add(prev_off + j_hi + 1) = inf;
                }
                let r_bad = r >= 4;
                for j in j_lo..=j_hi {
                    let g = *gp.add(j - 1);
                    let cost = if r != g || r_bad || g >= 4 { 1u16 } else { 0u16 };
                    let sub = *dpp.add(prev_off + j - 1) + cost;
                    let up = *dpp.add(prev_off + j) + 1;
                    let left = *dpp.add(row_off + j - 1) + 1;
                    let mut best = sub;
                    let mut op = 1u8;
                    if up < best { best = up; op = 2; }
                    if left < best { best = left; op = 3; }
                    *dpp.add(row_off + j) = best.min(inf);
                    *btp.add(row_off + j) = op;
                }
            }
        }

        let last = rlen * cols;
        let target = (rlen + eff_max) as isize;
        let mut best_d = inf;
        let mut best_j = rlen.min(bw);
        let mut best_off = isize::MAX;
        for j in rlen.min(bw)..=bw.min(rlen + 2 * eff_max) {
            let d = dp[last + j];
            let off = (j as isize - target).abs();
            if d < best_d || (d == best_d && off < best_off) {
                best_d = d;
                best_j = j;
                best_off = off;
            }
        }

        ops.clear();
        let mut i = rlen;
        let mut j = best_j;
        while i > 0 {
            let op = bt[i * cols + j];
            match op {
                1 => {
                    if use_eq_x {
                        let eq = read[i - 1] == bref[j - 1] && read[i - 1] < 4;
                        ops.push(if eq { b'=' } else { b'X' });
                    } else {
                        ops.push(b'M');
                    }
                    i -= 1;
                    j -= 1;
                }
                2 => { ops.push(b'I'); i -= 1; }
                3 => { ops.push(b'D'); j -= 1; }
                _ => { ops.push(b'I'); i -= 1; }
            }
        }
        ops.reverse();

        let mut idx = 0;
        while idx < ops.len() {
            let ch = ops[idx];
            let mut run = 1;
            while idx + run < ops.len() && ops[idx + run] == ch {
                run += 1;
            }
            push_u64(cigar_out, run as u64);
            cigar_out.push(ch);
            idx += run;
        }
        (j + center_off, best_d as u32)
    })
}

fn write_eq_x_hamming(out: &mut Vec<u8>, sub: &[u8], read: &[u8]) {
    let mut i = 0;
    while i < read.len() {
        let eq = sub[i] == read[i] && sub[i] < 4 && read[i] < 4;
        let ch = if eq { b'=' } else { b'X' };
        let mut run = 1;
        while i + run < read.len() {
            let eq2 = sub[i + run] == read[i + run] && sub[i + run] < 4 && read[i + run] < 4;
            if eq2 != eq { break; }
            run += 1;
        }
        push_u64(out, run as u64);
        out.push(ch);
        i += run;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn write_sam_line_bytes(
    out: &mut Vec<u8>,
    qname: &[u8],
    flag: u16,
    rname: &[u8],
    pos_1based: u64,
    mapq: u8,
    cigar: &[u8],
    rnext: &[u8],
    pnext_1based: u64,
    tlen: i64,
    seq: &[u8],
    qual: &[u8],
    is_rc: bool,
    nm: Option<u32>,
    rg_id: Option<&[u8]>,
) {
    out.extend_from_slice(qname);
    out.push(b'\t');
    push_u64(out, flag as u64);
    out.push(b'\t');
    out.extend_from_slice(rname);
    out.push(b'\t');
    push_u64(out, pos_1based);
    out.push(b'\t');
    push_u64(out, mapq as u64);
    out.push(b'\t');
    out.extend_from_slice(cigar);
    out.push(b'\t');
    out.extend_from_slice(rnext);
    out.push(b'\t');
    push_u64(out, pnext_1based);
    out.push(b'\t');
    push_i64(out, tlen);
    out.push(b'\t');
    if !is_rc {
        out.extend_from_slice(seq);
        out.push(b'\t');
        out.extend_from_slice(qual);
    } else if seq.len() <= 256 && qual.len() == seq.len() {
        let n = seq.len();
        let mut sbuf = [0u8; 256];
        let mut qbuf = [0u8; 256];
        unsafe {
            let lut = COMP_ASCII.as_ptr();
            let sp = seq.as_ptr();
            let qp = qual.as_ptr();
            let sb = sbuf.as_mut_ptr();
            let qb = qbuf.as_mut_ptr();
            for i in 0..n {
                let j = n - 1 - i;
                *sb.add(j) = *lut.add(*sp.add(i) as usize);
                *qb.add(j) = *qp.add(i);
            }
        }
        out.extend_from_slice(&sbuf[..n]);
        out.push(b'\t');
        out.extend_from_slice(&qbuf[..n]);
    } else {
        out.reserve(seq.len() + qual.len() + 1);
        for &b in seq.iter().rev() {
            out.push(COMP_ASCII[b as usize]);
        }
        out.push(b'\t');
        for &q in qual.iter().rev() {
            out.push(q);
        }
    }
    if let Some(d) = nm {
        out.extend_from_slice(b"\tNM:i:");
        push_u64(out, d as u64);
    }
    if let Some(rg) = rg_id {
        out.extend_from_slice(b"\tRG:Z:");
        out.extend_from_slice(rg);
    }
    out.push(b'\n');
}
