use crate::grm::{grm_to_dense, GrmData};
use crate::linalg::syev_top_k_desc;
use std::fs::File;
use std::io::{BufWriter, Write};

pub fn run_pca(
    grm: &GrmData,
    k_req: usize,
    out_prefix: &str,
    n_threads: usize,
    simd_level: i32,
) -> Result<(), String> {
    if grm.n == 0 {
        return Err("cannot run PCA on empty GRM".to_string());
    }
    let k = k_req.min(grm.n).max(1);
    let dense = grm_to_dense(grm);
    let (evals, evecs) = syev_top_k_desc(&dense, grm.n, k, n_threads, simd_level);

    let eval_path = format!("{}.eigenval", out_prefix);
    let evec_path = format!("{}.eigenvec", out_prefix);

    {
        let f = File::create(&eval_path).map_err(|e| format!("cannot create [{}]: {}", eval_path, e))?;
        let mut w = BufWriter::new(f);
        for &val in evals.iter().take(k) {
            writeln!(w, "{:.6}", val).map_err(|e| format!("write error [{}]: {}", eval_path, e))?;
        }
    }

    {
        let f = File::create(&evec_path).map_err(|e| format!("cannot create [{}]: {}", evec_path, e))?;
        let mut w = BufWriter::new(f);
        for (i, (fid, iid)) in grm.ids.iter().enumerate() {
            write!(w, "{} {}", fid, iid).map_err(|e| format!("write error [{}]: {}", evec_path, e))?;
            for c in 0..k {
                write!(w, " {:.8}", evecs[c * grm.n + i])
                    .map_err(|e| format!("write error [{}]: {}", evec_path, e))?;
            }
            writeln!(w).map_err(|e| format!("write error [{}]: {}", evec_path, e))?;
        }
    }

    Ok(())
}
