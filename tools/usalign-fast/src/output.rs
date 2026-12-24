//! Exact US-align output formatting (`-outfmt 0|-1|1|2`, `-m <matrix.txt>`,
//! and `-o <sup_prefix>` PDB + PyMOL scripts).

use crate::ffi::UsaOpts;
use crate::gzip::read_maybe_gz;
use crate::multimer::PairReport;
use std::fs::File;
use std::io::{BufWriter, Write};

pub const VERSION_BANNER: &str = "\n\
 ********************************************************************\n\
 * US-align (usalign-fast v0.1.0, compatible with 20220511)         *\n\
 * Universal Structure Alignment of Proteins and Nucleic Acids      *\n\
 * Reference: C Zhang, M Shine, AM Pyle, Y Zhang. (2022) Nat Methods*\n\
 ********************************************************************\n";

pub fn format_outfmt2_header() -> &'static str {
    "#PDBchain1\tPDBchain2\tTM1\tTM2\tRMSD\tID1\tID2\tIDali\tL1\tL2\tLali\n"
}

pub fn write_report<W: Write>(
    out: &mut W,
    rep: &PairReport,
    outfmt: i32,
    opts: &UsaOpts,
    first_in_stream: bool,
) -> std::io::Result<()> {
    let r = &rep.res;
    let id1 = if rep.len1 > 0 { r.n_eq as f64 / rep.len1 as f64 } else { 0.0 };
    let id2 = if rep.len2 > 0 { r.n_eq as f64 / rep.len2 as f64 } else { 0.0 };
    let idali = if r.l_ali > 0 { r.n_eq as f64 / r.l_ali as f64 } else { 0.0 };

    match outfmt {
        2 => {
            if first_in_stream {
                out.write_all(format_outfmt2_header().as_bytes())?;
            }
            if let Some(is_cp) = rep.is_cp {
                writeln!(
                    out,
                    "@{}\t{}\t{}",
                    rep.raw_name1,
                    rep.raw_name2,
                    if is_cp { "CP" } else { "No CP" }
                )?;
            }
            writeln!(
                out,
                "{}\t{}\t{:.4}\t{:.4}\t{:.2}\t{:.3}\t{:.3}\t{:.3}\t{}\t{}\t{}",
                rep.name1,
                rep.name2,
                r.tm1,
                r.tm2,
                r.rmsd,
                id1,
                id2,
                idali,
                rep.len1,
                rep.len2,
                r.l_ali
            )?;
        }
        1 => {
            writeln!(
                out,
                ">{}\tL={}\td0={:.2}\tseqID={:.3}\tTM-score={:.5}",
                rep.name1, rep.len1, r.d0_1, id1, r.tm1
            )?;
            writeln!(out, "{}", rep.aln1)?;
            writeln!(
                out,
                ">{}\tL={}\td0={:.2}\tseqID={:.3}\tTM-score={:.5}",
                rep.name2, rep.len2, r.d0_2, id2, r.tm2
            )?;
            writeln!(out, "{}", rep.aln2)?;
            writeln!(
                out,
                "# Lali={}\tRMSD={:.2}\tseqID_ali={:.3}",
                r.l_ali, r.rmsd, idali
            )?;
            writeln!(out, "$$$$")?;
        }
        _ => {
            if outfmt == 0 && first_in_stream {
                out.write_all(VERSION_BANNER.as_bytes())?;
            }
            writeln!(out)?;
            writeln!(
                out,
                "Name of Structure_1: {} (to be superimposed onto Structure_2)",
                rep.name1
            )?;
            writeln!(out, "Name of Structure_2: {}", rep.name2)?;
            writeln!(out, "Length of Structure_1: {} residues", rep.len1)?;
            writeln!(out, "Length of Structure_2: {} residues", rep.len2)?;
            writeln!(out)?;
            writeln!(
                out,
                "Aligned length= {}, RMSD={:7.2}, Seq_ID=n_identical/n_aligned={:6.3}",
                r.l_ali, r.rmsd, idali
            )?;
            writeln!(
                out,
                "TM-score={:8.5} (normalized by length of Structure_1: L={}, d0={:.2})",
                r.tm1, rep.len1, r.d0_1
            )?;
            writeln!(
                out,
                "TM-score={:8.5} (normalized by length of Structure_2: L={}, d0={:.2})",
                r.tm2, rep.len2, r.d0_2
            )?;
            if opts.ave != 0 {
                let ave_l = 0.5 * (rep.len1 as f64 + rep.len2 as f64);
                writeln!(
                    out,
                    "TM-score={:8.5} (normalized by average length of two structures: L={:.1}, d0={:.2})",
                    r.tm_ave, ave_l, r.d0_ave
                )?;
            }
            if opts.fix != 0 {
                writeln!(
                    out,
                    "TM-score={:8.5} (normalized by user-specified L={:.2} and d0={:.2})",
                    r.tm_fix, opts.l_fix, r.d0_fix_out
                )?;
            }
            if opts.dfix != 0 {
                let len_u = if opts.fix != 0 && opts.l_fix > 0.0 {
                    opts.l_fix as usize
                } else {
                    rep.len2
                };
                writeln!(
                    out,
                    "TM-score={:8.5} (scaled by user-specified d0={:.2}, and L={})",
                    r.tm_d0, opts.d0_fix, len_u
                )?;
            }
            writeln!(
                out,
                "(You should use TM-score normalized by length of the reference structure)"
            )?;
            writeln!(out)?;
            writeln!(
                out,
                "(\":\" denotes residue pairs of d < {:.1} Angstrom, \".\" denotes other aligned residues)",
                rep.d_cut_display
            )?;
            writeln!(out, "{}", rep.aln1)?;
            writeln!(out, "{}", rep.aln_mid)?;
            writeln!(out, "{}", rep.aln2)?;
        }
    }
    Ok(())
}

/// Write rotation matrix file (`-m <matrix.txt>`) in exact US-align format.
pub fn write_matrix_file(path: &str, u: &[[f64; 3]; 3], t: &[f64; 3]) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("Cannot create matrix file '{}': {}", path, e))?;
    let mut w = BufWriter::new(f);
    writeln!(w, "------ The rotation matrix to rotate Structure_1 to Structure_2 ------")
        .and_then(|_| writeln!(w, "m               t[m]        u[m][0]        u[m][1]        u[m][2]"))
        .and_then(|_| {
            for m in 0..3 {
                writeln!(
                    w,
                    "{} {:17.10} {:14.10} {:14.10} {:14.10}",
                    m, t[m], u[m][0], u[m][1], u[m][2]
                )?;
            }
            writeln!(w)?;
            writeln!(w, "Code for rotating Structure 1 from (x,y,z) to (X,Y,Z):")?;
            writeln!(w, "for(i=0; i<L; i++)")?;
            writeln!(w, "{{")?;
            writeln!(w, "   X[i] = t[0] + u[0][0]*x[i] + u[0][1]*y[i] + u[0][2]*z[i];")?;
            writeln!(w, "   Y[i] = t[1] + u[1][0]*x[i] + u[1][1]*y[i] + u[1][2]*z[i];")?;
            writeln!(w, "   Z[i] = t[2] + u[2][0]*x[i] + u[2][1]*y[i] + u[2][2]*z[i];")?;
            writeln!(w, "}}")
        })
        .map_err(|e| format!("Failed writing matrix file '{}': {}", path, e))
}

/// Write superposed PDB (`<prefix>.pdb`) and PyMOL helper script (`<prefix>.pml`) for `-o <prefix>`.
pub fn write_superposition(
    prefix: &str,
    src_path: &str,
    u: &[[f64; 3]; 3],
    t: &[f64; 3],
    rep: &PairReport,
) -> Result<(), String> {
    let raw = read_maybe_gz(src_path)?;
    let pdb_path = format!("{}.pdb", prefix);
    let f = File::create(&pdb_path)
        .map_err(|e| format!("Cannot create superposed PDB '{}': {}", pdb_path, e))?;
    let mut w = BufWriter::new(f);
    let _ = writeln!(w, "REMARK usalign-fast superposed Structure_1 onto Structure_2");
    let _ = writeln!(
        w,
        "REMARK Aligned length= {}, RMSD= {:.2}, TM1= {:.5}, TM2= {:.5}",
        rep.res.l_ali, rep.res.rmsd, rep.res.tm1, rep.res.tm2
    );

    for line in raw.split(|&b| b == b'\n') {
        let line = if line.last() == Some(&b'\r') { &line[..line.len() - 1] } else { line };
        if line.len() >= 54 && (&line[..6] == b"ATOM  " || &line[..6] == b"HETATM") {
            let xs = std::str::from_utf8(&line[30..38]).ok().and_then(|s| s.trim().parse::<f64>().ok());
            let ys = std::str::from_utf8(&line[38..46]).ok().and_then(|s| s.trim().parse::<f64>().ok());
            let zs = std::str::from_utf8(&line[46..54]).ok().and_then(|s| s.trim().parse::<f64>().ok());
            if let (Some(x), Some(y), Some(z)) = (xs, ys, zs) {
                let nx = t[0] + u[0][0] * x + u[0][1] * y + u[0][2] * z;
                let ny = t[1] + u[1][0] * x + u[1][1] * y + u[1][2] * z;
                let nz = t[2] + u[2][0] * x + u[2][1] * y + u[2][2] * z;
                let _ = w.write_all(&line[..30]);
                let _ = write!(w, "{:8.3}{:8.3}{:8.3}", nx, ny, nz);
                let _ = w.write_all(&line[54..]);
                let _ = w.write_all(b"\n");
                continue;
            }
        }
        let _ = w.write_all(line);
        let _ = w.write_all(b"\n");
    }

    let pml_path = format!("{}.pml", prefix);
    let mut pf = File::create(&pml_path)
        .map_err(|e| format!("Cannot create PyMOL script '{}': {}", pml_path, e))?;
    let _ = writeln!(pf, "load {}.pdb, sup", prefix);
    let _ = writeln!(pf, "load {}, ref", rep.raw_name2);
    let _ = writeln!(pf, "hide everything");
    let _ = writeln!(pf, "show cartoon, sup or ref");
    let _ = writeln!(pf, "color red, sup");
    let _ = writeln!(pf, "color blue, ref");
    Ok(())
}
