//! Report writers: reference (Fortran) screen format, C++-style -outfmt 1/2,
//! and the -m rotation matrix file.

use crate::align::{d0_out_len, seq_id, PairResult};
use crate::ffi::{cfmt, cfmt_w};
use crate::fortfmt as ff;
use crate::structure::Chain;
use std::fmt::Write;

pub const HEADER: &str = include_str!("text/header.txt");
pub const HELP: &str = include_str!("text/help.txt");
pub const VERSION_LINE: &str = " TM-align Version 20190822\n";

#[derive(Clone, Default)]
pub struct ReportOpts {
    pub ave: bool,
    pub fix: Option<i32>,
    pub d0_fix: Option<f32>,
    pub user_aln: bool,
    pub need_rot: bool,
}

/// The three alignment rows (chain 1, marks, chain 2).
pub fn alignment_rows(a: &Chain, b: &Chain, r: &PairResult, d0_out: f32) -> (String, String, String) {
    let mut s1 = String::with_capacity(a.n + b.n);
    let mut s3 = String::with_capacity(a.n + b.n);
    let mut s2 = String::with_capacity(a.n + b.n);
    let (mut i1_old, mut i2_old) = (1usize, 1usize);
    for k in 1..=r.n8_al {
        let m1 = r.m1[k] as usize;
        let m2 = r.m2[k] as usize;
        for j in i1_old..m1 {
            s1.push(a.seq[j] as char);
            s2.push('-');
            s3.push(' ');
        }
        for j in i2_old..m2 {
            s1.push('-');
            s2.push(b.seq[j] as char);
            s3.push(' ');
        }
        s1.push(a.seq[m1] as char);
        s2.push(b.seq[m2] as char);
        s3.push(if r.dpair[k] <= d0_out { ':' } else { '.' });
        i1_old = m1 + 1;
        i2_old = m2 + 1;
    }
    for j in i1_old..=a.n {
        s1.push(a.seq[j] as char);
        s2.push('-');
        s3.push(' ');
    }
    for j in i2_old..=b.n {
        s1.push('-');
        s2.push(b.seq[j] as char);
        s3.push(' ');
    }
    (s1, s3, s2)
}

/// Reference screen output (-outfmt 0).
pub fn report_fortran(out: &mut String, name1: &str, name2: &str, a: &Chain, b: &Chain, r: &PairResult, o: &ReportOpts) {
    out.push_str(HEADER);
    let _ = writeln!(out, "Name of Chain_1: {}", ff::a(name1, 50));
    let _ = writeln!(out, "Name of Chain_2: {}", ff::a(name2, 50));
    let _ = writeln!(out, "Length of Chain_1: {} residues", ff::i(a.n as i64, 4));
    let _ = writeln!(out, "Length of Chain_2: {} residues", ff::i(b.n as i64, 4));
    if o.user_aln {
        let _ = writeln!(
            out,
            "User-specified initial alignment: TM/Lali/rmsd= {}, {}, {}",
            ff::f(r.tm_ali as f64, 7, 5),
            ff::i(r.l_ali as i64, 4),
            ff::f(r.rmsd_ali as f64, 6, 3)
        );
    }
    out.push('\n');
    let _ = writeln!(
        out,
        "Aligned length= {}, RMSD= {}, Seq_ID=n_identical/n_aligned= {}",
        ff::i(r.n8_al as i64, 4),
        ff::f(r.rmsd as f64, 6, 2),
        ff::f(seq_id(r) as f64, 5, 3)
    );
    let _ = writeln!(out, "TM-score= {} (if normalized by length of Chain_1)", ff::f(r.tm1 as f64, 7, 5));
    let _ = writeln!(out, "TM-score= {} (if normalized by length of Chain_2)", ff::f(r.tm2 as f64, 7, 5));
    if o.ave {
        let avg = (a.n + b.n) as f32 / 2.0f32;
        let _ = writeln!(
            out,
            "TM-score= {} (if normalized by average length of chains ={})",
            ff::f(r.tm_ave as f64, 7, 5),
            ff::f(avg as f64, 6, 1)
        );
    }
    if let Some(l) = o.fix {
        let _ = writeln!(out, "TM-score= {} (if scaled by user-specified L={})", ff::f(r.tm_fix as f64, 7, 5), ff::i(l as i64, 4));
    }
    if let Some(d) = o.d0_fix {
        let _ = writeln!(out, "TM-score= {} (if scaled by user-specified d0={})", ff::f(r.tm_d0 as f64, 7, 5), ff::f(d as f64, 4, 1));
    }
    out.push_str("(You should use TM-score normalized by length of the reference protein)\n");
    out.push('\n');
    if o.need_rot && r.n8_al <= 3 {
        out.push_str(" Aligned length is too short, no matrix outout\n");
    }
    let d0_out = o.d0_fix.unwrap_or(5.0);
    let _ = writeln!(
        out,
        "(\":\" denotes aligned residue pairs of d < {} A, \".\" denotes other aligned residues)",
        ff::f(d0_out as f64, 3, 1)
    );
    let (s1, s3, s2) = alignment_rows(a, b, r, d0_out);
    out.push_str(&s1);
    out.push('\n');
    out.push_str(&s3);
    out.push('\n');
    out.push_str(&s2);
    out.push('\n');
    out.push('\n');
}

/// -m rotation matrix file.
pub fn matrix_text(r: &PairResult) -> String {
    let mut s = String::new();
    s.push_str(" -------- Rotation matrix to rotate Chain_1 to Chain_2 ------\n");
    s.push_str(" m          t(m)         u(m,1)         u(m,2)         u(m,3)\n");
    for i in 0..3 {
        let _ = writeln!(
            s,
            "{}{}{}{}{}",
            ff::i(i as i64 + 1, 2),
            ff::f(r.t[i], 18, 10),
            ff::f(r.u[i][0], 15, 10),
            ff::f(r.u[i][1], 15, 10),
            ff::f(r.u[i][2], 15, 10)
        );
    }
    s.push_str(" Code for rotating Chain_1 from (x,y,z) to (X,Y,Z):\n");
    s.push_str("    do i=1,L\n");
    s.push_str("      X(i)=t(1)+u(1,1)*x(i)+u(1,2)*y(i)+u(1,3)*z(i)\n");
    s.push_str("      Y(i)=t(2)+u(2,1)*x(i)+u(2,2)*y(i)+u(2,3)*z(i)\n");
    s.push_str("      Z(i)=t(3)+u(3,1)*x(i)+u(3,2)*y(i)+u(3,3)*z(i)\n");
    s.push_str("    enddo\n");
    s.push('\n');
    s
}

pub const OUTFMT2_HEADER: &str = "#PDBchain1\tPDBchain2\tTM1\tTM2\tRMSD\tID1\tID2\tIDali\tL1\tL2\tLali\n";

fn label(c: &Chain) -> String {
    format!(":{}", c.chain_label)
}

/// TM-align C++ "-outfmt 1" (FASTA-like) record.
pub fn report_outfmt1(out: &mut String, name1: &str, name2: &str, a: &Chain, b: &Chain, r: &PairResult, o: &ReportOpts) {
    let liden = r.n_eq as f64;
    let d0a = d0_out_len(a.n as f32) as f64;
    let d0b = d0_out_len(b.n as f32) as f64;
    let d0_out = o.d0_fix.unwrap_or(5.0);
    let (s1, _s3, s2) = alignment_rows(a, b, r, d0_out);
    let _ = writeln!(
        out,
        ">{}{}\tL={}\td0={}\tseqID={}\tTM-score={}",
        name1, label(a), a.n, cfmt(2, d0a), cfmt(3, liden / a.n as f64), cfmt(5, r.tm1 as f64)
    );
    out.push_str(&s1);
    out.push('\n');
    let _ = writeln!(
        out,
        ">{}{}\tL={}\td0={}\tseqID={}\tTM-score={}",
        name2, label(b), b.n, cfmt(2, d0b), cfmt(3, liden / b.n as f64), cfmt(5, r.tm2 as f64)
    );
    out.push_str(&s2);
    out.push('\n');
    let idali = if r.n8_al > 0 { liden / r.n8_al as f64 } else { 0.0 };
    let _ = writeln!(out, "# Lali={}\tRMSD={}\tseqID_ali={}", r.n8_al, cfmt(2, r.rmsd as f64), cfmt(3, idali));
    if o.user_aln {
        let _ = writeln!(
            out,
            "# User-specified initial alignment: TM={}\tLali={:>4}\trmsd={}",
            cfmt(5, r.tm_ali as f64),
            r.l_ali,
            cfmt(3, r.rmsd_ali as f64)
        );
    }
    if o.ave {
        let avg = (a.n + b.n) as f64 * 0.5;
        let d0a = d0_out_len(((a.n + b.n) as f32) / 2.0) as f64;
        let _ = writeln!(
            out,
            "# TM-score={} (normalized by average length of two structures: L={}\td0={})",
            cfmt(5, r.tm_ave as f64),
            cfmt(1, avg),
            cfmt(2, d0a)
        );
    }
    if let Some(l) = o.fix {
        let d0u = d0_out_len(l as f32) as f64;
        let _ = writeln!(
            out,
            "# TM-score={} (normalized by user-specified L={}\td0={})",
            cfmt(5, r.tm_fix as f64),
            cfmt(2, l as f64),
            cfmt(2, d0u)
        );
    }
    if let Some(d) = o.d0_fix {
        let _ = writeln!(out, "# TM-score={} (scaled by user-specified d0={}\tL={})", cfmt(5, r.tm_d0 as f64), cfmt(2, d as f64), b.n);
    }
    out.push_str("$$$$\n\n");
}

/// TM-align C++ "-outfmt 2" (tabular) row.
pub fn report_outfmt2(out: &mut String, name1: &str, name2: &str, a: &Chain, b: &Chain, r: &PairResult) {
    let liden = r.n_eq as f64;
    let idali = if r.n8_al > 0 { liden / r.n8_al as f64 } else { 0.0 };
    let _ = writeln!(
        out,
        "{}{}\t{}{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        name1,
        label(a),
        name2,
        label(b),
        cfmt(4, r.tm1 as f64),
        cfmt(4, r.tm2 as f64),
        cfmt(2, r.rmsd as f64),
        cfmt_w(4, 3, liden / a.n as f64),
        cfmt_w(4, 3, liden / b.n as f64),
        cfmt_w(4, 3, idali),
        a.n,
        b.n,
        r.n8_al
    );
}
