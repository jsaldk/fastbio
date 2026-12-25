use half::f16;
use squidly_fast::esm2::{
    squidly_cpu_axpy_f32, squidly_cpu_dot_f32, squidly_cpu_f16_to_f32,
    squidly_cpu_gemm_f16_nt_rows, squidly_cpu_init, squidly_cpu_isa_level,
    squidly_cpu_matvec_add, squidly_cpu_set_isa_override, squidly_cpu_sgemm_nt,
};

fn lcg_vec(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((s >> 33) as u32) as f32 / (u32::MAX as f32 / 2.0);
        out.push(u * 2.0 - 1.0);
    }
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn test_concurrent_init() {
    let handles: Vec<_> = (0..16)
        .map(|_| {
            std::thread::spawn(|| {
                let _ = unsafe { squidly_cpu_init() };
                unsafe { squidly_cpu_isa_level() }
            })
        })
        .collect();
    let levels: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert!(levels.windows(2).all(|w| w[0] == w[1]));
}

#[test]
fn test_cpu_kernels_isa_parity() {
    let _ = unsafe { squidly_cpu_init() };
    let native_lvl = unsafe { squidly_cpu_isa_level() };
    let levels: Vec<i32> = (0..=native_lvl).collect();

    let m = 9;
    let n = 35;
    let k = 71;
    let a = lcg_vec(1, m * k);
    let b_f32 = lcg_vec(2, n * k);
    let b_f16: Vec<u16> = b_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
    let bias = lcg_vec(3, n);

    let r = 35;
    let kh = 71;
    let w = lcg_vec(4, r * kh);
    let h = lcg_vec(5, kh);
    let xg = lcg_vec(6, r);
    let bh = lcg_vec(7, r);

    let mut ref_f16 = vec![0.0f32; n * k];
    let mut ref_gemm_f16 = vec![0.0f32; m * n];
    let mut ref_sgemm = vec![0.0f32; m * n];
    let mut ref_matvec = vec![0.0f32; r];
    let mut ref_axpy = lcg_vec(8, k);
    let mut ref_dot = 0.0f32;

    for (idx, &lvl) in levels.iter().enumerate() {
        unsafe { squidly_cpu_set_isa_override(lvl) };
        let active = unsafe { squidly_cpu_isa_level() };
        assert_eq!(active, lvl);

        let mut out_f16 = vec![0.0f32; n * k];
        unsafe { squidly_cpu_f16_to_f32(b_f16.as_ptr(), out_f16.as_mut_ptr(), n * k) };

        let mut out_gemm_f16 = vec![0.0f32; m * n];
        unsafe {
            squidly_cpu_gemm_f16_nt_rows(
                m as i32,
                0,
                n as i32,
                k as i32,
                a.as_ptr(),
                k as i32,
                b_f16.as_ptr(),
                k as i32,
                out_gemm_f16.as_mut_ptr(),
                n as i32,
                bias.as_ptr(),
            );
        }

        let mut out_sgemm = vec![0.0f32; m * n];
        unsafe {
            squidly_cpu_sgemm_nt(
                m as i32,
                n as i32,
                k as i32,
                a.as_ptr(),
                k as i32,
                b_f32.as_ptr(),
                k as i32,
                out_sgemm.as_mut_ptr(),
                n as i32,
            );
        }

        let mut out_matvec = vec![0.0f32; r];
        unsafe {
            squidly_cpu_matvec_add(
                r as i32,
                kh as i32,
                w.as_ptr(),
                h.as_ptr(),
                xg.as_ptr(),
                bh.as_ptr(),
                out_matvec.as_mut_ptr(),
            );
        }

        let mut out_axpy = lcg_vec(8, k);
        unsafe { squidly_cpu_axpy_f32(k as i32, 0.375, a.as_ptr(), out_axpy.as_mut_ptr()) };
        let out_dot = unsafe { squidly_cpu_dot_f32(k as i32, a.as_ptr(), b_f32.as_ptr()) };

        if idx == 0 {
            ref_f16 = out_f16;
            ref_gemm_f16 = out_gemm_f16;
            ref_sgemm = out_sgemm;
            ref_matvec = out_matvec;
            ref_axpy = out_axpy;
            ref_dot = out_dot;
        } else {
            assert_eq!(ref_f16, out_f16, "f16_to_f32 mismatch for isa={lvl}");
            assert!(
                max_abs_diff(&ref_gemm_f16, &out_gemm_f16) < 1e-4,
                "gemm_f16 mismatch for isa={lvl}: {}",
                max_abs_diff(&ref_gemm_f16, &out_gemm_f16)
            );
            assert!(
                max_abs_diff(&ref_sgemm, &out_sgemm) < 1e-4,
                "sgemm mismatch for isa={lvl}: {}",
                max_abs_diff(&ref_sgemm, &out_sgemm)
            );
            assert!(
                max_abs_diff(&ref_matvec, &out_matvec) < 1e-4,
                "matvec mismatch for isa={lvl}: {}",
                max_abs_diff(&ref_matvec, &out_matvec)
            );
            assert!(
                max_abs_diff(&ref_axpy, &out_axpy) < 1e-5,
                "axpy mismatch for isa={lvl}: {}",
                max_abs_diff(&ref_axpy, &out_axpy)
            );
            assert!(
                (ref_dot - out_dot).abs() < 1e-4,
                "dot mismatch for isa={lvl}: {} vs {}",
                ref_dot,
                out_dot
            );
        }
    }
    unsafe { squidly_cpu_set_isa_override(-1) };
}
