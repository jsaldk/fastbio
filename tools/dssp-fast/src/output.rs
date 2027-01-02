//! Classic DSSP output, byte-identical to DSSP 2.0.4's `WriteDSSP` (the
//! boost::format semantics were probed against Boost 1.83: integer
//! precision is ignored, doubles printed with "%N.Nd" use ostream general
//! format, floats round half-to-even on the exact binary value, "%|127t|"
//! pads to column 127).

use crate::dssp::*;
use crate::model::{Protein, CYS, RES_CODES};
use std::io::Write;

const FIRST_LINE: &str =
    "==== Secondary Structure Definition by the program DSSP, CMBI version by M.L. Hekkelman/2010-10-21 ==== ";

/// "%1% %|127t|%2%" with '.' as the second argument
fn header_line(o: &mut Vec<u8>, s: &[u8]) {
    let start = o.len();
    o.extend_from_slice(s);
    o.push(b' ');
    while o.len() - start < 127 {
        o.push(b' ');
    }
    o.extend_from_slice(b".\n");
}

/// printf("%W.Pf"), fast path. Exact: the scaled value x = |v| * 10^p is
/// within x * 2^-53 of the true decimal value, so whenever its fractional
/// part is farther than 1e-6 from one half (and x < 1e9) the rounded digit
/// string equals the correctly rounded one; everything else (ties, huge or
/// zero values, nan/inf) goes through the exact formatter.
#[inline]
pub fn fmt_f(o: &mut Vec<u8>, v: f64, w: usize, p: usize) {
    const SCALE: [f64; 4] = [1.0, 10.0, 100.0, 1000.0];
    if p < 4 && v != 0.0 && v.is_finite() {
        let x = v.abs() * SCALE[p];
        if x < 1e9 {
            let fl = x.floor();
            let f = x - fl;
            if (f - 0.5).abs() > 1e-6 {
                let n = fl as u64 + (f > 0.5) as u64;
                let mut b = [0u8; 24];
                let mut i = b.len();
                let mut m = n;
                for _ in 0..p {
                    i -= 1;
                    b[i] = b'0' + (m % 10) as u8;
                    m /= 10;
                }
                if p > 0 {
                    i -= 1;
                    b[i] = b'.';
                }
                loop {
                    i -= 1;
                    b[i] = b'0' + (m % 10) as u8;
                    m /= 10;
                    if m == 0 {
                        break;
                    }
                }
                if v < 0.0 {
                    i -= 1;
                    b[i] = b'-';
                }
                for _ in (b.len() - i)..w {
                    o.push(b' ');
                }
                o.extend_from_slice(&b[i..]);
                return;
            }
        }
    }
    fmt_f_exact(o, v, w, p)
}

/// printf("%W.Pf") for finite values, glibc spelling for nan/inf
pub fn fmt_f_exact(o: &mut Vec<u8>, v: f64, w: usize, p: usize) {
    if v.is_finite() {
        let _ = write!(o, "{:>w$.p$}", v, w = w, p = p);
    } else {
        let s = if v.is_nan() {
            if v.is_sign_negative() {
                "-nan"
            } else {
                "nan"
            }
        } else if v < 0.0 {
            "-inf"
        } else {
            "inf"
        };
        let _ = write!(o, "{:>w$}", s, w = w);
    }
}

#[inline]
fn fmt_i(o: &mut Vec<u8>, v: i64, w: usize) {
    let mut b = [0u8; 24];
    let mut i = b.len();
    let mut m = v.unsigned_abs();
    loop {
        i -= 1;
        b[i] = b'0' + (m % 10) as u8;
        m /= 10;
        if m == 0 {
            break;
        }
    }
    if v < 0 {
        i -= 1;
        b[i] = b'-';
    }
    for _ in (b.len() - i)..w {
        o.push(b' ');
    }
    o.extend_from_slice(&b[i..]);
}

extern "C" {
    fn snprintf(buf: *mut std::ffi::c_char, n: usize, fmt: *const std::ffi::c_char, ...) -> std::ffi::c_int;
}

/// boost::format("%4.4d") % (double): ostream general format, precision 4
fn fmt_g4(o: &mut Vec<u8>, v: f64) {
    if v.is_finite() && v.abs() < 10000.0 && v == v.trunc() {
        if v == 0.0 && v.is_sign_negative() {
            let _ = write!(o, "{:>4}", "-0");
        } else {
            fmt_i(o, v as i64, 4);
        }
        return;
    }
    let mut b = [0u8; 64];
    let n = unsafe { snprintf(b.as_mut_ptr() as *mut std::ffi::c_char, 64, c"%4.4g".as_ptr(), v) };
    o.extend_from_slice(&b[..(n.max(0) as usize).min(63)]);
}

fn hb_str(o: &mut Vec<u8>, p: &Protein, r: usize, hb: &HBond) {
    if hb.partner < 0 {
        o.extend_from_slice(b"     0, 0.0");
        return;
    }
    let start = o.len();
    let d = p.res[hb.partner as usize].num16() as i32 - p.res[r].num16() as i32;
    fmt_i(o, d as i64, 0);
    o.push(b',');
    fmt_f(o, hb.energy, 3, 1);
    let len = o.len() - start;
    if len < 11 {
        let pad = 11 - len;
        o.resize(start + 11, b' ');
        o.copy_within(start..start + len, start + pad);
        o[start..start + pad].fill(b' ');
    }
}

pub fn residue_line(o: &mut Vec<u8>, p: &Protein, a: &Assignment, r: usize) {
    let res = &p.res[r];
    let mut code = RES_CODES[res.rtype as usize];
    if res.rtype == CYS && res.ss_bridge != 0 {
        code = b'a' + ((res.ss_bridge - 1) % 26);
    }
    let ss = match a.ss[r] {
        SS_ALPHA => b'H',
        SS_BRIDGE => b'B',
        SS_STRAND => b'E',
        SS_310 => b'G',
        SS_PI => b'I',
        SS_TURN => b'T',
        SS_BEND => b'S',
        _ => b' ',
    };
    let mut helix = [b' '; 3];
    for (k, h) in helix.iter_mut().enumerate() {
        *h = match a.helix[r][k] {
            HX_START => b'>',
            HX_END => b'<',
            HX_STARTEND => b'X',
            HX_MIDDLE => b'3' + k as u8,
            _ => b' ',
        };
    }
    let bend = if a.bend[r] { b'S' } else { b' ' };
    let (alpha, chir) = alpha(p, r);
    let mut bp = [0u32; 2];
    let mut label = [b' '; 2];
    for k in 0..2 {
        let pt = a.partner[r][k];
        if pt.partner >= 0 {
            bp[k] = p.res[pt.partner as usize].num16() as u32 % 10000;
            label[k] = b'A' + (pt.ladder % 26) as u8;
            if pt.parallel {
                label[k] = label[k].to_ascii_lowercase();
            }
        }
    }
    let sheet = if a.sheet[r] != 0 { b'A' + ((a.sheet[r] - 1) % 26) as u8 } else { b' ' };

    fmt_i(o, res.num16() as i64, 5);
    fmt_i(o, res.seq as i64, 5);
    o.extend_from_slice(&[res.icode, res.chain, b' ', code, b' ', b' ', ss, b' ']);
    o.extend_from_slice(&helix);
    o.extend_from_slice(&[bend, chir, label[0], label[1]]);
    fmt_i(o, bp[0] as i64, 4);
    fmt_i(o, bp[1] as i64, 4);
    o.push(sheet);
    fmt_g4(o, crate::util::m::floor(a.acc[r] + 0.5));
    o.push(b' ');
    hb_str(o, p, r, &a.acceptor[r][0]);
    hb_str(o, p, r, &a.donor[r][0]);
    hb_str(o, p, r, &a.acceptor[r][1]);
    hb_str(o, p, r, &a.donor[r][1]);
    o.extend_from_slice(b"  ");
    fmt_f(o, tco(p, r), 6, 3);
    fmt_f(o, kappa(p, r), 6, 1);
    fmt_f(o, alpha, 6, 1);
    fmt_f(o, phi(p, r), 6, 1);
    fmt_f(o, psi(p, r), 6, 1);
    o.push(b' ');
    fmt_f(o, res.ca[0], 6, 1);
    o.push(b' ');
    fmt_f(o, res.ca[1], 6, 1);
    o.push(b' ');
    fmt_f(o, res.ca[2], 6, 1);
    o.push(b'\n');
}

/// MProtein::GetCompound/GetSource/GetAuthor (substr(10) throws on short lines)
fn first_record(v: &[Vec<u8>]) -> crate::util::Result<Vec<u8>> {
    if v.is_empty() {
        return Ok(Vec::new());
    }
    let r = &v[0];
    let tail = crate::util::substr(r, 10, usize::MAX)?;
    if tail.starts_with(b"MOL_ID: ") {
        return Ok(if v.len() > 1 { v[1].clone() } else { Vec::new() });
    }
    Ok(r.clone())
}

pub fn local_date() -> String {
    #[repr(C)]
    struct Tm {
        sec: i32,
        min: i32,
        hour: i32,
        mday: i32,
        mon: i32,
        year: i32,
        wday: i32,
        yday: i32,
        isdst: i32,
        gmtoff: i64,
        zone: *const i8,
    }
    extern "C" {
        fn time(t: *mut i64) -> i64;
        fn localtime_r(t: *const i64, tm: *mut Tm) -> *mut Tm;
    }
    unsafe {
        let t = time(std::ptr::null_mut());
        let mut tm: Tm = std::mem::zeroed();
        localtime_r(&t, &mut tm);
        format!("{:04}-{:02}-{:02}", tm.year + 1900, tm.mon + 1, tm.mday)
    }
}

pub fn write_dssp(p: &Protein, a: &Assignment, date: &str) -> crate::util::Result<Vec<u8>> {
    let n = p.res.len();
    let mut o: Vec<u8> = Vec::with_capacity(4096 + n * 140);

    // statistics (GetStatistics)
    let nres = p.residue_count;
    let nchains = p.chains.len() as u32 + p.chain_breaks;
    let nss = p.ss_bonds.len() as u32;
    let mut nintra = 0u32;
    for &(x, y) in &p.ss_bonds {
        if p.res[x].chain == p.res[y].chain && p.no_chain_break(x, y) {
            nintra += 1;
        }
    }
    let mut nhb = 0u32;
    let mut per_dist = [0u32; 11];
    for r in 0..n {
        for k in 0..2 {
            let d = a.donor[r][k];
            if d.partner >= 0 && d.energy < K_MAX_HB {
                nhb += 1;
                let kk = p.res[d.partner as usize].num16() as i32 - p.res[r].num16() as i32;
                if (-5..=5).contains(&kk) {
                    per_dist[(kk + 5) as usize] += 1;
                }
            }
        }
    }

    header_line(&mut o, format!("{}DATE={}", FIRST_LINE, date).as_bytes());
    header_line(&mut o, b"REFERENCE W. KABSCH AND C.SANDER, BIOPOLYMERS 22 (1983) 2577-2637");
    header_line(&mut o, &p.header);
    let compound = first_record(&p.compound)?;
    if !compound.is_empty() {
        header_line(&mut o, &compound);
    }
    let source = first_record(&p.source)?;
    if !source.is_empty() {
        header_line(&mut o, &source);
    }
    let author = first_record(&p.author)?;
    if !author.is_empty() {
        header_line(&mut o, &author);
    }

    let mut surface = 0.0f64;
    for r in 0..n {
        surface += a.acc[r];
    }

    let mut line: Vec<u8> = Vec::with_capacity(160);
    fmt_i(&mut line, nres as i64, 5);
    fmt_i(&mut line, nchains as i64, 3);
    fmt_i(&mut line, nss as i64, 3);
    fmt_i(&mut line, nintra as i64, 3);
    fmt_i(&mut line, nss.wrapping_sub(nintra) as i64, 3);
    line.extend_from_slice(b" TOTAL NUMBER OF RESIDUES, NUMBER OF CHAINS, NUMBER OF SS-BRIDGES(TOTAL,INTRACHAIN,INTERCHAIN) ");
    while line.len() < 127 {
        line.push(b' ');
    }
    line.extend_from_slice(b".\n");
    o.extend_from_slice(&line);

    line.clear();
    fmt_f(&mut line, surface, 8, 1);
    line.extend_from_slice(b"   ACCESSIBLE SURFACE OF PROTEIN (ANGSTROM**2)");
    header_line(&mut o, &line);

    let per100 = |x: u32| x as f64 * 100.0 / nres as f64;
    let hb_line = |o: &mut Vec<u8>, cnt: u32, text: &str| {
        let mut l: Vec<u8> = Vec::with_capacity(128);
        fmt_i(&mut l, cnt as i64, 5);
        fmt_f(&mut l, per100(cnt), 5, 1);
        l.extend_from_slice(text.as_bytes());
        header_line(o, &l);
    };
    hb_line(&mut o, nhb, "   TOTAL NUMBER OF HYDROGEN BONDS OF TYPE O(I)-->H-N(J)  , SAME NUMBER PER 100 RESIDUES");
    hb_line(
        &mut o,
        a.n_hb_parallel,
        "   TOTAL NUMBER OF HYDROGEN BONDS IN     PARALLEL BRIDGES, SAME NUMBER PER 100 RESIDUES",
    );
    hb_line(
        &mut o,
        a.n_hb_antiparallel,
        "   TOTAL NUMBER OF HYDROGEN BONDS IN ANTIPARALLEL BRIDGES, SAME NUMBER PER 100 RESIDUES",
    );
    for k in 0..11i32 {
        let txt = format!(
            "   TOTAL NUMBER OF HYDROGEN BONDS OF TYPE O(I)-->H-N(I{}{}), SAME NUMBER PER 100 RESIDUES",
            if k - 5 < 0 { '-' } else { '+' },
            (k - 5).abs()
        );
        hb_line(&mut o, per_dist[k as usize], &txt);
    }

    o.extend_from_slice(b"  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30     *** HISTOGRAMS OF ***           .\n");
    // residues per alpha helix (helix running to the chain end is not counted)
    let mut hist = [0u32; HIST];
    for &(cs, ce) in &p.chains {
        let mut len = 0usize;
        for r in cs..ce {
            if a.ss[r] == SS_ALPHA {
                len += 1;
            } else if len > 0 {
                hist[len.min(HIST) - 1] += 1;
                len = 0;
            }
        }
    }
    let hists: [(&[u32; HIST], &str); 4] = [
        (&hist, "    RESIDUES PER ALPHA HELIX         .\n"),
        (&a.hist_parallel, "    PARALLEL BRIDGES PER LADDER      .\n"),
        (&a.hist_antiparallel, "    ANTIPARALLEL BRIDGES PER LADDER  .\n"),
        (&a.hist_ladders, "    LADDERS PER SHEET                .\n"),
    ];
    for (h, txt) in hists {
        for v in h.iter() {
            fmt_i(&mut o, *v as i64, 3);
        }
        o.extend_from_slice(txt.as_bytes());
    }

    o.extend_from_slice(b"  #  RESIDUE AA STRUCTURE BP1 BP2  ACC     N-H-->O    O-->H-N    N-H-->O    O-->H-N    TCO  KAPPA ALPHA  PHI   PSI    X-CA   Y-CA   Z-CA \n");

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&r| p.res[r].num16());
    let mut last: Option<usize> = None;
    for &r in &order {
        if let Some(l) = last {
            let ln = p.res[l].num16() as i32;
            if ln + 1 != p.res[r].num16() as i32 {
                let bt = if p.res[l].chain != p.res[r].chain { b'*' } else { b' ' };
                fmt_i(&mut o, (ln + 1) as i64, 5);
                o.extend_from_slice(b"        !");
                o.push(bt);
                o.extend_from_slice(b"             0   0    0      0, 0.0     0, 0.0     0, 0.0     0, 0.0   0.000 360.0 360.0 360.0 360.0    0.0    0.0    0.0\n");
            }
        }
        residue_line(&mut o, p, a, r);
        last = Some(r);
    }
    Ok(o)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_fixed_matches_exact() {
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut a = Vec::new();
        let mut b = Vec::new();
        let mut check = |v: f64| {
            for (w, p) in [(3, 1), (5, 1), (6, 1), (6, 3), (8, 1), (4, 0)] {
                a.clear();
                b.clear();
                fmt_f(&mut a, v, w, p);
                fmt_f_exact(&mut b, v, w, p);
                assert_eq!(a, b, "v={v:e} w={w} p={p}");
            }
        };
        for k in -20000..20000 {
            // decimal ties and near-ties
            let v = k as f64 / 200.0;
            check(v);
            check(v + 1e-12);
            check(v - 1e-12);
            check(k as f64 * 0.0005);
        }
        for _ in 0..2_000_000 {
            let r = next();
            let mag = 10f64.powi((r % 12) as i32 - 4);
            let v = ((next() >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * mag;
            check(v);
        }
        for v in [0.0, -0.0, f64::NAN, -f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e300, -1e-300, 9.9e8, 0.05, 0.15, 0.25, -0.05] {
            check(v);
        }
    }

    #[test]
    fn ints() {
        let mut o = Vec::new();
        for (v, w) in [(0i64, 5), (-1, 5), (12345, 3), (-99999, 5), (7, 0), (i64::MIN + 1, 4)] {
            o.clear();
            fmt_i(&mut o, v, w);
            assert_eq!(String::from_utf8(o.clone()).unwrap(), format!("{:>w$}", v, w = w));
        }
    }
}
