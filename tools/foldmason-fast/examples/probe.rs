// Build as an example beside the baseline, PR or patched crate.
#![allow(unexpected_cfgs)]
use foldmason_fast::{fsdb::read_foldseek_db, msa::MsaOpts};
#[cfg(not(feature = "experimental-stock-guide"))]
use foldmason_fast::{matrix::SubMatrix, msa::pairwise_sw_scores_cpu};
fn main() {
    let db = read_foldseek_db(&std::env::args().nth(1).unwrap()).unwrap();
    let o = MsaOpts::default();
    #[cfg(not(feature = "experimental-stock-guide"))]
    let (a, t, s) = {
        let a = SubMatrix::blosum62(o.bitfactor_aa);
        let t = SubMatrix::mat3di(o.bitfactor_3di);
        let mut b = vec![];
        for i in 0..db.n() {
            let (mut aa, mut ss) = (vec![], vec![]);
            a.local_bias_correction(db.aa(i), &mut aa, 1.);
            t.local_bias_correction(db.ss(i), &mut ss, 1.);
            b.extend(aa.iter().zip(ss).map(|(x, y)| (x + y).round() as i16));
        }
        let s = pairwise_sw_scores_cpu(&db, Some(&b), &a.flat_i16(), &t.flat_i16(), 9, 8, 1);
        (a.sub, t.sub, s)
    };
    #[cfg(feature = "experimental-stock-guide")]
    let (a, t, s) = foldmason_fast::msa::stock_guide::scores(&db, &o).unwrap();
    for x in 0..21 {
        for y in 0..21 {
            println!("SUB {x} {y} {} {}", a[x][y], t[x][y]);
        }
    }
    for (i, row) in s.iter().enumerate() {
        for (j, v) in row.iter().enumerate().skip(1) {
            println!("SW {i} {} {v}", i + j);
        }
    }
}
