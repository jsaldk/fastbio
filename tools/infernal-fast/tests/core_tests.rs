use infernal_fast::alphabet::{encode_rna, gc_fraction, reverse_complement};
use infernal_fast::cm_model::{ExpTailStats, Plan7Hmm};
use infernal_fast::cm_parser::parse_cm_ascii;
use infernal_fast::fasta::parse_fasta_bytes;
use infernal_fast::ffi::{
    ifast_cm_cyk_relax, ifast_cm_inside_relax, ifast_p7_backward_posterior, ifast_p7_forward,
    ifast_p7_viterbi, ifast_p7_viterbi_i16, ifast_ssv_scan, ComputeDevice, SsvHitRaw, ISA_AVX2,
    ISA_SCALAR,
};
use infernal_fast::hmm_filter::{gumbel_inv_pvalue, FilterThresholds};
use infernal_fast::hmm_profile::{P7F32Profile, P7I16Profile, SsvProfile};

fn make_synthetic_hmm(m: usize) -> Plan7Hmm {
    let mut mat = vec![[0.25f32; 4]; m + 1];
    let ins = vec![[0.25f32; 4]; m + 1];
    let mut t = vec![[0.95, 0.025, 0.025, 0.7, 0.3, 0.7, 0.3]; m + 1];
    t[0] = [0.97, 0.015, 0.015, 0.7, 0.3, 1.0, 0.0];
    t[m] = [0.97, 0.03, 0.0, 0.7, 0.3, 1.0, 0.0];
    for (k, row) in mat.iter_mut().enumerate().skip(1) {
        let dom = (k - 1) % 4;
        for (a, val) in row.iter_mut().enumerate() {
            *val = if a == dom { 0.85 } else { 0.05 };
        }
    }
    Plan7Hmm {
        name: "synth".to_string(),
        acc: None,
        desc: None,
        m,
        mat,
        ins,
        t,
        compo: [0.25; 4],
        evparam: [-8.0, 0.7, -6.0, 0.7, -4.0, 0.7],
        cons: None,
        cs: None,
    }
}

#[test]
fn test_alphabet_and_fasta() {
    let fasta = b">seq1 test desc\nACGTU\nNNacgu\n>seq2\nGGGGCCCC\n";
    let seqs = parse_fasta_bytes(fasta).unwrap();
    assert_eq!(seqs.len(), 2);
    assert_eq!(seqs[0].name, "seq1");
    assert_eq!(seqs[0].desc, "test desc");
    assert_eq!(seqs[0].seq, vec![0, 1, 2, 3, 3, 4, 4, 0, 1, 2, 3]);
    assert!((gc_fraction(&seqs[1].seq) - 1.0).abs() < 1e-6);
    let rc = reverse_complement(&[0, 1, 2, 3, 4]);
    assert_eq!(rc, vec![4, 0, 1, 2, 3]);
    assert_eq!(encode_rna(b't'), Some(3));
}

#[test]
fn test_evalue_formula() {
    let st = ExpTailStats {
        lambda: 0.73047,
        mu_extrap: -3.70982,
        mu_orig: 3.57712,
        dbsize: 1_600_000,
        nrandhits: 245_977,
        tailp: 0.004879,
    };
    let ev = st.evalue(71.5, 5_874_406.0);
    assert!((ev - 1.25e-18).abs() / 1.25e-18 < 0.05, "ev={:e}", ev);
}

#[test]
fn test_ssv_simd_vs_scalar_parity() {
    let dev = ComputeDevice::detect_cpu();
    let hmm = make_synthetic_hmm(72);
    let null = [0.25; 4];
    let prof_scalar = SsvProfile::build(&hmm, null, ComputeDevice::Cpu(ISA_SCALAR));
    let prof_active = SsvProfile::build(&hmm, null, dev);

    // Build a 1000-bp sequence with an embedded consensus hit at 400..472
    let mut seq = vec![0u8; 1000];
    for (i, b) in seq.iter_mut().enumerate() {
        *b = ((i * 7 + 3) % 4) as u8;
    }
    for k in 0..72 {
        seq[400 + k] = (k % 4) as u8;
    }

    let mut hits_s = vec![SsvHitRaw::default(); 256];
    let mut hits_a = vec![SsvHitRaw::default(); 256];

    let ns = unsafe {
        ifast_ssv_scan(
            ISA_SCALAR,
            seq.as_ptr(),
            seq.len(),
            prof_scalar.rbv.as_ptr(),
            72,
            prof_scalar.q_vecs as i32,
            prof_scalar.bias_b,
            30,
            80,
            30,
            hits_s.as_mut_ptr(),
            hits_s.len(),
        )
    };
    let na = unsafe {
        ifast_ssv_scan(
            dev.isa(),
            seq.as_ptr(),
            seq.len(),
            prof_active.rbv.as_ptr(),
            72,
            prof_active.q_vecs as i32,
            prof_active.bias_b,
            30,
            80,
            30,
            hits_a.as_mut_ptr(),
            hits_a.len(),
        )
    };
    assert!(ns >= 1, "expected at least 1 SSV hit");
    assert_eq!(ns, na, "SIMD vs scalar hit count mismatch");
    for i in 0..ns {
        assert_eq!(hits_s[i].start, hits_a[i].start);
        assert_eq!(hits_s[i].end, hits_a[i].end);
        assert_eq!(hits_s[i].max_u8, hits_a[i].max_u8);
    }
}

#[test]
fn test_p7_forward_backward_viterbi_simd_vs_scalar() {
    let dev = ComputeDevice::detect_cpu();
    let hmm = make_synthetic_hmm(72);
    let null = [0.25; 4];

    let mut seq = [0u8; 140];
    for (i, b) in seq.iter_mut().enumerate() {
        *b = ((i * 5 + 1) % 4) as u8;
    }
    for k in 0..72 {
        seq[30 + k] = (k % 4) as u8;
    }

    for &glocal in &[false, true] {
        let ps = P7F32Profile::build(&hmm, null, ComputeDevice::Cpu(ISA_SCALAR), glocal);
        let pa = P7F32Profile::build(&hmm, null, dev, glocal);
        let rs = ps.as_raw(seq.len(), !glocal);
        let ra = pa.as_raw(seq.len(), !glocal);

        let rows = seq.len() + 1;
        let row_s = ps.q_vecs * ps.width;
        let row_a = pa.q_vecs * pa.width;

        let mut fm_s = vec![0.0f32; rows * row_s];
        let mut fi_s = vec![0.0f32; rows * row_s];
        let mut fd_s = vec![0.0f32; rows * row_s];
        let mut sc_s = vec![1.0f32; rows];
        let mut fx_s = vec![0.0f32; rows * 5];

        let mut fm_a = vec![0.0f32; rows * row_a];
        let mut fi_a = vec![0.0f32; rows * row_a];
        let mut fd_a = vec![0.0f32; rows * row_a];
        let mut sc_a = vec![1.0f32; rows];
        let mut fx_a = vec![0.0f32; rows * 5];

        let f_s = unsafe {
            ifast_p7_forward(
                ISA_SCALAR,
                &rs,
                seq.as_ptr(),
                seq.len(),
                fm_s.as_mut_ptr(),
                fi_s.as_mut_ptr(),
                fd_s.as_mut_ptr(),
                sc_s.as_mut_ptr(),
                fx_s.as_mut_ptr(),
            )
        };
        let f_a = unsafe {
            ifast_p7_forward(
                dev.isa(),
                &ra,
                seq.as_ptr(),
                seq.len(),
                fm_a.as_mut_ptr(),
                fi_a.as_mut_ptr(),
                fd_a.as_mut_ptr(),
                sc_a.as_mut_ptr(),
                fx_a.as_mut_ptr(),
            )
        };
        assert!(
            (f_s - f_a).abs() < 1e-2,
            "Forward mismatch glocal={}: scalar={} active={}",
            glocal,
            f_s,
            f_a
        );

        let mut pm_s = vec![0.0f32; rows * (hmm.m + 1)];
        let mut pm_a = vec![0.0f32; rows * (hmm.m + 1)];
        let mut c_s = [0.0f32; 4];
        let mut c_a = [0.0f32; 4];

        unsafe {
            ifast_p7_backward_posterior(
                ISA_SCALAR,
                &rs,
                seq.as_ptr(),
                seq.len(),
                fm_s.as_ptr(),
                fi_s.as_ptr(),
                fd_s.as_ptr(),
                sc_s.as_ptr(),
                fx_s.as_ptr(),
                pm_s.as_mut_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                c_s.as_mut_ptr(),
            );
            ifast_p7_backward_posterior(
                dev.isa(),
                &ra,
                seq.as_ptr(),
                seq.len(),
                fm_a.as_ptr(),
                fi_a.as_ptr(),
                fd_a.as_ptr(),
                sc_a.as_ptr(),
                fx_a.as_ptr(),
                pm_a.as_mut_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                c_a.as_mut_ptr(),
            );
        }

        let max_pdiff = pm_s
            .iter()
            .zip(pm_a.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_pdiff < 1e-3,
            "Backward posterior mismatch glocal={}: max_diff={}",
            glocal,
            max_pdiff
        );

        let v_s = unsafe { ifast_p7_viterbi(ISA_SCALAR, &rs, seq.as_ptr(), seq.len()) };
        let v_a = unsafe { ifast_p7_viterbi(dev.isa(), &ra, seq.as_ptr(), seq.len()) };
        assert!(
            (v_s - v_a).abs() < 1e-2,
            "Viterbi mismatch glocal={}: scalar={} active={}",
            glocal,
            v_s,
            v_a
        );

        if !glocal {
            let p16_s = P7I16Profile::build(&hmm, null, ComputeDevice::Cpu(ISA_SCALAR));
            let p16_a = P7I16Profile::build(&hmm, null, dev);
            let r16_s = p16_s.as_raw(seq.len(), true);
            let r16_a = p16_a.as_raw(seq.len(), true);
            let v16_s = unsafe { ifast_p7_viterbi_i16(ISA_SCALAR, &r16_s, seq.as_ptr(), seq.len()) };
            let v16_a = unsafe { ifast_p7_viterbi_i16(dev.isa(), &r16_a, seq.as_ptr(), seq.len()) };
            assert!(
                (v16_s - v16_a).abs() < 1e-2,
                "Viterbi i16 SIMD vs scalar mismatch: scalar={} active={}",
                v16_s,
                v16_a
            );
            assert!(
                (v16_a - v_s).abs() < 0.25,
                "Viterbi i16 vs f32 mismatch: i16={} f32={}",
                v16_a,
                v_s
            );
        }
    }
}

#[test]
fn test_cm_relax_simd_vs_scalar() {
    let dev = ComputeDevice::detect_cpu();
    if dev.isa() == ISA_SCALAR {
        return;
    }
    let src: Vec<f32> = (0..67).map(|i| -10.0 + 0.37 * (i as f32)).collect();
    let mut dst_s: Vec<f32> = (0..67).map(|i| -8.0 + 0.29 * (i as f32)).collect();
    let mut dst_a = dst_s.clone();

    unsafe {
        ifast_cm_cyk_relax(ISA_SCALAR, dst_s.as_mut_ptr(), src.as_ptr(), 1.25, src.len());
        ifast_cm_cyk_relax(dev.isa(), dst_a.as_mut_ptr(), src.as_ptr(), 1.25, src.len());
    }
    for (x, y) in dst_s.iter().zip(dst_a.iter()) {
        assert!((x - y).abs() < 1e-6);
    }

    let mut ins_s: Vec<f32> = (0..67).map(|i| -8.0 + 0.29 * (i as f32)).collect();
    let mut ins_a = ins_s.clone();
    unsafe {
        ifast_cm_inside_relax(ISA_SCALAR, ins_s.as_mut_ptr(), src.as_ptr(), 1.25, src.len());
        ifast_cm_inside_relax(dev.isa(), ins_a.as_mut_ptr(), src.as_ptr(), 1.25, src.len());
    }
    let max_diff = ins_s
        .iter()
        .zip(ins_a.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 5e-4,
        "Inside SIMD vs scalar max_diff={}",
        max_diff
    );
    let _ = ISA_AVX2;
}

#[test]
fn test_parse_empty_ascii() {
    assert!(parse_cm_ascii("").unwrap().is_empty());
}

#[test]
fn test_rfam_and_z_tier_filter_thresholds_match_infernal_112() {
    // Regression: stock Infernal 1.1.2 uses F1=0.06 (not 0.02) in --rfam and Z>=20000,
    // and F1=0.15 / F2=0.15 for 2000 <= Z < 20000. Using F1=0.02 dropped authentic
    // 40-bit tRNA hits whose SSV score fell between P=0.06 and P=0.02.
    let rfam = FilterThresholds::for_search_space(5.87, true, false, false, 0.02);
    assert!((rfam.f1_ssv - 0.06).abs() < 1e-12, "rfam f1_ssv={}", rfam.f1_ssv);
    assert!((rfam.f2_vit - 0.02).abs() < 1e-12, "rfam f2_vit={}", rfam.f2_vit);
    assert!((rfam.f3_lfwd - 0.0002).abs() < 1e-12, "rfam f3_lfwd={}", rfam.f3_lfwd);

    let z1 = FilterThresholds::for_search_space(1.0, false, false, false, 0.02);
    assert!((z1.f1_ssv - 0.35).abs() < 1e-12 && z1.f2_vit >= 1.0 && (z1.f3_lfwd - 0.02).abs() < 1e-12);

    let z5 = FilterThresholds::for_search_space(5.0, false, false, false, 0.02);
    assert!((z5.f1_ssv - 0.35).abs() < 1e-12 && z5.f2_vit >= 1.0 && (z5.f3_lfwd - 0.005).abs() < 1e-12);

    let z50 = FilterThresholds::for_search_space(50.0, false, false, false, 0.02);
    assert!((z50.f1_ssv - 0.35).abs() < 1e-12 && (z50.f2_vit - 0.15).abs() < 1e-12 && (z50.f3_lfwd - 0.003).abs() < 1e-12);

    let z500 = FilterThresholds::for_search_space(500.0, false, false, false, 0.02);
    assert!((z500.f1_ssv - 0.15).abs() < 1e-12 && (z500.f2_vit - 0.15).abs() < 1e-12 && (z500.f3_lfwd - 0.0008).abs() < 1e-12);

    let z5000 = FilterThresholds::for_search_space(5000.0, false, false, false, 0.02);
    assert!((z5000.f1_ssv - 0.15).abs() < 1e-12 && (z5000.f2_vit - 0.15).abs() < 1e-12 && (z5000.f3_lfwd - 0.0002).abs() < 1e-12);

    let z20000 = FilterThresholds::for_search_space(20000.0, false, false, false, 0.02);
    assert!((z20000.f1_ssv - 0.06).abs() < 1e-12 && (z20000.f2_vit - 0.02).abs() < 1e-12 && (z20000.f3_lfwd - 0.0002).abs() < 1e-12);

    // Confirm --rfam SSV u8 cutoff stays strictly below the P=0.02 cutoff on a 72-state model.
    let hmm = make_synthetic_hmm(72);
    let ssv = SsvProfile::build(&hmm, [0.25; 4], ComputeDevice::detect_cpu());
    let thr_rfam = ssv.threshold_u8(gumbel_inv_pvalue(-8.3361, 0.72958, rfam.f1_ssv), 89);
    let thr_002 = ssv.threshold_u8(gumbel_inv_pvalue(-8.3361, 0.72958, 0.02), 89);
    assert!(
        thr_rfam < thr_002,
        "expected rfam SSV u8 cutoff ({}) < P=0.02 cutoff ({})",
        thr_rfam,
        thr_002
    );
}
