pub mod cuda_loader;
pub mod fasta;
pub mod ffi;
pub mod hmm;
pub mod mpc;
pub mod pool;
pub mod tree;
pub mod upgma;

#[cfg(test)]
mod tests {
    use crate::fasta::{derep, SeqRecord};
    use crate::ffi::{mf_cpu_isa, mf_force_isa};
    use crate::hmm::{HmmParams, MuscleRng};
    use crate::mpc::{run_mpc_align, AlignConfig};
    use crate::tree::TreePerm;

    fn sample_seqs() -> Vec<SeqRecord> {
        vec![
            SeqRecord { label: "s1".into(), seq: b"MKTLLLTLVVVTIVCLDLGYT".to_vec() },
            SeqRecord { label: "s2".into(), seq: b"MKTLLLAVVVVTIVCLDLGYT".to_vec() },
            SeqRecord { label: "s3".into(), seq: b"MKTFLLLVVVTTIVCLELGYT".to_vec() },
            SeqRecord { label: "s4".into(), seq: b"MKTLLLTLVVVTIVCLDLGYT".to_vec() },
            SeqRecord { label: "s5".into(), seq: b"MKKLLLTLVVIVCLDLGYA".to_vec() },
        ]
    }

    #[test]
    fn test_hmm_defaults_and_perturb() {
        let hp0 = HmmParams::from_defaults(false);
        let h0 = hp0.to_pair_hmm();
        assert!(h0.start[0] < 0.0 && h0.start[0] > -1.0);
        let mut hp1 = HmmParams::from_defaults(false);
        let mut rng = MuscleRng::new();
        hp1.perturb(7, &mut rng);
        let h1 = hp1.to_pair_hmm();
        assert_ne!(h0.start[0].to_bits(), h1.start[0].to_bits());
        let mut hp2 = HmmParams::from_defaults(false);
        hp2.perturb(7, &mut rng);
        let h2 = hp2.to_pair_hmm();
        assert_eq!(h1.start[0].to_bits(), h2.start[0].to_bits());
    }

    #[test]
    fn test_derep_preserves_order() {
        let seqs = sample_seqs();
        let dr = derep(&seqs);
        assert_eq!(dr.unique.len(), 4);
        assert_eq!(dr.rep_to_dupes.get("s1").unwrap(), &vec!["s4".to_string()]);
    }

    #[test]
    fn test_mpc_align_1t_vs_4t_and_isa_parity() {
        let seqs = sample_seqs();
        let hmm = HmmParams::from_defaults(false).to_pair_hmm();
        let cfg1 = AlignConfig {
            cons_iters: 2,
            refine_iters: 0,
            tree_perm: TreePerm::None,
            input_order: false,
            threads: 1,
            verbose: false,
        };
        let cfg4 = AlignConfig { threads: 4, ..cfg1.clone() };

        unsafe { mf_force_isa(0) };
        let (msa_base, _) = run_mpc_align(&seqs, &hmm, &cfg1, None).unwrap();
        unsafe { mf_force_isa(-1) };
        let _isa = unsafe { mf_cpu_isa() };
        let (msa_1t, _) = run_mpc_align(&seqs, &hmm, &cfg1, None).unwrap();
        let (msa_4t, _) = run_mpc_align(&seqs, &hmm, &cfg4, None).unwrap();

        assert_eq!(msa_base.len(), 5);
        for i in 0..5 {
            assert_eq!(msa_base[i].label, msa_1t[i].label);
            assert_eq!(msa_base[i].seq, msa_1t[i].seq);
            assert_eq!(msa_1t[i].label, msa_4t[i].label);
            assert_eq!(msa_1t[i].seq, msa_4t[i].seq);
        }
    }
}
