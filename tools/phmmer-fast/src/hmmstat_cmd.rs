/// Summary statistics for profile HMM files (`hmmstat`).
use std::io::{self, BufWriter, Write};

use crate::hmm::read_hmm_file;

pub fn print_help() {
    println!(
        "# hmmstat :: display summary statistics for a profile file\n\
         # phmmer-fast 0.3.0 (clean-room HMMER 3.4 compatible)\n\
         Usage: hmmstat [-options] <hmmfile>\n\n\
         Options:\n\
         \x20 -h : show brief help on version and usage"
    );
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut pos = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            "--device" | "--simd" | "--cpu" => {
                i += 1;
            }
            s if s.starts_with("--device=") || s.starts_with("--simd=") || s.starts_with("--cpu=") => {}
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(format!("unknown option '{s}'"));
            }
            _ => pos.push(a.clone()),
        }
        i += 1;
    }

    if pos.len() != 1 {
        return Err("Usage: hmmstat [-options] <hmmfile>".to_string());
    }

    let hmm_path = &pos[0];
    let models = read_hmm_file(hmm_path).map_err(|e| format!("failed to read {hmm_path}: {e}"))?;
    let mut out = BufWriter::with_capacity(1 << 16, io::stdout().lock());

    writeln!(out, "# hmmstat :: display summary statistics for a profile file")
        .map_err(|e| e.to_string())?;
    writeln!(out, "# phmmer-fast 0.3.0 (clean-room HMMER 3.4 compatible)")
        .map_err(|e| e.to_string())?;
    writeln!(out, "#")
        .map_err(|e| e.to_string())?;
    writeln!(out, "# idx  name                 accession        nseq eff_nseq      M relent   compKL")
        .map_err(|e| e.to_string())?;
    writeln!(out, "# ---- -------------------- ------------ -------- -------- ------ ------ --------")
        .map_err(|e| e.to_string())?;

    for (idx, m) in models.iter().enumerate() {
        let relent = m.relent();
        let comp_kl = m.comp_kl();
        let acc = if m.acc.is_empty() { "-" } else { m.acc.as_str() };
        writeln!(
            out,
            "{:<6} {:<20} {:<12} {:>8} {:>8.2} {:>6} {:>6.2} {:>8.2}",
            idx + 1,
            m.name,
            acc,
            m.nseq,
            m.eff_nseq,
            m.m_len,
            relent,
            comp_kl
        )
        .map_err(|e| e.to_string())?;
    }
    out.flush().map_err(|e| e.to_string())?;
    Ok(())
}
