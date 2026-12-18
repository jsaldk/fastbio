pub mod engine;
pub mod io;
pub mod tables;

#[cfg(test)]
mod tests {
    use super::engine::run_gemme;
    use super::io::{extract_prot_name, Alignment, MutationSpec};
    use super::tables::{aa_to_idx, blosum62_sorted, ReducedAlphabet, GAP_IDX};

    #[test]
    fn test_prot_name_extraction() {
        assert_eq!(extract_prot_name(">BLAT_ECOLX/24-286 "), "BLAT");
        assert_eq!(extract_prot_name(">DYR123|desc"), "DYR123");
    }

    #[test]
    fn test_blosum62_sums_to_one() {
        let (_bgp, bg) = blosum62_sorted();
        let total: f64 = bg.iter().sum();
        assert!((total - 0.9987).abs() < 1e-6, "bg sum = {}", total);
    }

    #[test]
    fn test_small_alignment_single_and_multi_thread_parity() {
        let seqs = ["ACDEF", "ACDEF", "ACDEG", "ACDEW", "GCDEF", "GCDEG", "AC--F"];
        let npos = 5;
        let mut data = Vec::with_capacity(seqs.len() * npos);
        for s in seqs {
            for b in s.bytes() {
                data.push(aa_to_idx(b));
            }
        }
        let wt = data[..npos].to_vec();
        let ali = Alignment {
            prot: "TEST".to_string(),
            n_seqs: seqs.len(),
            npos,
            data,
            wt,
        };
        let trace = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let alph = ReducedAlphabet::lz_bl_7();

        let r1 = run_gemme(&ali, &trace, None, 0.6, &alph, 5.0, 1).unwrap();
        let r4 = run_gemme(&ali, &trace, None, 0.6, &alph, 5.0, 4).unwrap();

        let m1 = r1.norm_pred_combi_mat.as_ref().unwrap();
        let m4 = r4.norm_pred_combi_mat.as_ref().unwrap();
        for (a, b) in m1.iter().zip(m4.iter()) {
            if a.is_nan() {
                assert!(b.is_nan());
            } else {
                assert!((a - b).abs() < 1e-15, "1t={} vs 4t={}", a, b);
            }
        }

        // Check mutations mode consistency with single-mutant matrix
        let muts = vec![
            MutationSpec {
                raw: "F5G".to_string(),
                positions: vec![4],
                target_aas: vec![aa_to_idx(b'G')],
            },
            MutationSpec {
                raw: "A1G,F5G".to_string(),
                positions: vec![0, 4],
                target_aas: vec![aa_to_idx(b'G'), aa_to_idx(b'G')],
            },
        ];
        let rm = run_gemme(&ali, &trace, Some(&muts), 0.6, &alph, 5.0, 2).unwrap();
        let v_combi = rm.norm_pred_combi_vec.as_ref().unwrap();
        let g = aa_to_idx(b'G') as usize;
        assert!((v_combi[0] - m1[g * npos + 4]).abs() < 1e-12);
        assert!((v_combi[1] - (m1[g * npos + 0] + m1[g * npos + 4])).abs() < 1e-12);
        assert_eq!(aa_to_idx(b'-'), GAP_IDX);
    }
}
