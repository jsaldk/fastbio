//! The exact integer kernels (scalar and every SIMD ISA the host supports)
//! must reproduce the literal float port of embaln.c bit for bit: score,
//! start positions and every alignment operation.

use emboss_align_fast::align::{aj_round_float, Aln};
use emboss_align_fast::engine::{AlignParams, Device, Engine};
use emboss_align_fast::matrix::Matrix;
use emboss_align_fast::reference::{fpeq_f32, U_FEPS};
use emboss_align_fast::report::Program;
use emboss_align_fast::simd::Isa;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

const PROT: &[u8] = b"ACDEFGHIKLMNPQRSTVWYBZX*";
const DNA: &[u8] = b"ACGTN";

/// Random sequence; with `related` it mutates `base` (substitutions + indels)
/// so alignments have long gaps and ties, not just noise.
fn seq(r: &mut Lcg, alpha: &[u8], len: usize, base: Option<&[u8]>) -> Vec<u8> {
    match base {
        None => (0..len).map(|_| alpha[r.below(alpha.len())]).collect(),
        Some(b) => {
            let mut out = Vec::new();
            let mut i = 0;
            while i < b.len() {
                match r.below(20) {
                    0 => i += 1 + r.below(6),
                    1 => out.extend((0..1 + r.below(6)).map(|_| alpha[r.below(alpha.len())])),
                    2 | 3 => {
                        out.push(alpha[r.below(alpha.len())]);
                        i += 1;
                    }
                    _ => {
                        out.push(b[i]);
                        i += 1;
                    }
                }
            }
            if out.is_empty() {
                out.push(alpha[0]);
            }
            out
        }
    }
}

fn isas() -> Vec<Isa> {
    let mut v = vec![Isa::Scalar];
    let best = Isa::detect();
    if best == Isa::Avx512 {
        v.push(Isa::Avx2);
    }
    if best != Isa::Scalar {
        v.push(best);
    }
    v
}

#[allow(clippy::too_many_arguments)]
fn check(program: Program, mname: &str, alpha: &[u8], go: f32, ge: f32, endweight: bool, eo: f32, ee: f32, seed: u64, expect_exact: bool) {
    let mat = Matrix::load(mname).unwrap();
    let params = AlignParams {
        program,
        gapopen: aj_round_float(go, 8),
        gapextend: aj_round_float(ge, 8),
        endopen: eo,
        endextend: ee,
        endweight,
    };
    let mut r = Lcg(seed);
    let la = 1 + r.below(180);
    let a_raw = seq(&mut r, alpha, la, None);
    let mut bs_raw: Vec<Vec<u8>> = Vec::new();
    for k in 0..45 {
        let len = match k {
            0 => 1,
            1 => 2,
            2 => a_raw.len(),
            _ => 1 + r.below(220),
        };
        let related = k % 2 == 0 && k > 2;
        bs_raw.push(if related { seq(&mut r, alpha, len, Some(&a_raw)) } else { seq(&mut r, alpha, len, None) });
    }
    let codes = |s: &[u8]| -> Vec<u8> { s.iter().map(|&c| mat.code(c)).collect() };
    let a = codes(&a_raw);
    let bs: Vec<Vec<u8>> = bs_raw.iter().map(|b| codes(b)).collect();
    let refs: Vec<&[u8]> = bs.iter().map(|v| v.as_slice()).collect();

    run_all(&mat, params, &a, &refs, expect_exact, mname);
}

fn run_all(mat: &Matrix, params: AlignParams, a: &[u8], refs: &[&[u8]], expect_exact: bool, mname: &str) {
    let program = params.program;
    let (go, ge, endweight) = (params.gapopen, params.gapextend, params.endweight);
    for isa in isas() {
        for (threads, i16_on) in [(1usize, false), (1, true), (3, true)] {
            let mut eng = Engine::new(mat, params, threads, Device::Cpu).unwrap();
            assert_eq!(eng.int.is_some(), expect_exact, "{} exact-path expectation", mname);
            eng.isa = isa;
            eng.allow_i16 = i16_on;
            let got = eng.align_many(a, refs);
            for (i, b) in refs.iter().enumerate() {
                let want: Aln = eng.reference_one(a, b);
                assert_eq!(
                    got[i], want,
                    "{:?} {} isa={:?} threads={} i16={} go={} ge={} endweight={} pair {} (lena {}, lenb {})",
                    program, mname, isa, threads, i16_on, go, ge, endweight, i, a.len(), b.len()
                );
            }
        }
    }
}

#[test]
fn needle_protein_default_and_green() {
    for seed in 1..6 {
        check(Program::Needle, "EBLOSUM62", PROT, 10.0, 0.5, false, 10.0, 0.5, seed, true);
        check(Program::Needle, "EBLOSUM62", PROT, 9.0, 2.0, false, 10.0, 0.5, seed + 100, true);
    }
}

#[test]
fn needle_endweight_and_extremes() {
    for seed in 1..4 {
        check(Program::Needle, "EBLOSUM62", PROT, 10.0, 0.5, true, 10.0, 0.5, seed, true);
        check(Program::Needle, "EBLOSUM62", PROT, 5.0, 1.25, true, 3.0, 0.25, seed + 7, true);
        check(Program::Needle, "EPAM250", PROT, 0.0, 0.0, false, 10.0, 0.5, seed + 20, true);
        check(Program::Needle, "EBLOSUM45", PROT, 100.0, 10.0, true, 100.0, 10.0, seed + 30, true);
    }
}

#[test]
fn water_protein() {
    for seed in 1..6 {
        check(Program::Water, "EBLOSUM62", PROT, 10.0, 0.5, false, 10.0, 0.5, seed, true);
        check(Program::Water, "EBLOSUM62", PROT, 9.0, 2.0, false, 10.0, 0.5, seed + 100, true);
        check(Program::Water, "EBLOSUM30", PROT, 1.0, 0.125, false, 10.0, 0.5, seed + 200, true);
    }
}

#[test]
fn dna() {
    for seed in 1..4 {
        check(Program::Needle, "EDNAFULL", DNA, 10.0, 0.5, false, 10.0, 0.5, seed, true);
        check(Program::Needle, "EDNAFULL", DNA, 10.0, 0.5, true, 10.0, 0.5, seed + 9, true);
        check(Program::Water, "EDNAFULL", DNA, 10.0, 0.5, false, 10.0, 0.5, seed + 50, true);
    }
}

#[test]
fn non_dyadic_penalties_use_float_port() {
    // 10.3 / 0.3 are not multiples of any 1/2^k: everything takes the literal port.
    check(Program::Needle, "EBLOSUM62", PROT, 10.3, 0.3, false, 10.0, 0.5, 3, false);
    check(Program::Water, "EBLOSUM62", PROT, 10.3, 0.3, false, 10.0, 0.5, 4, false);
}

/// The integer kernels encode E_FPEQ(x, x) as |x| < 32: in f32, b ± 1.192e-6
/// rounds back to b once |b| >= 32, so the strict comparisons fail.
#[test]
fn fpeq_threshold_is_32() {
    for k in -64 * 64..=64 * 64 {
        let v = k as f32 / 64.0;
        assert_eq!(fpeq_f32(v, v), v.abs() < 32.0, "value {}", v);
    }
    const { assert!(U_FEPS > 0.0); }
}

/// Long, high-scoring pairs exceed the 16-bit range proof and must fall back
/// to the 32-bit kernels inside the same call as short pairs that fit.
#[test]
fn i16_range_fallback() {
    for (program, mname) in [(Program::Needle, "EPAM250"), (Program::Water, "EPAM250")] {
        let mat = Matrix::load(mname).unwrap();
        let params = AlignParams { program, gapopen: 10.0, gapextend: 0.5, endopen: 10.0, endextend: 0.5, endweight: false };
        let mut r = Lcg(77);
        let mut a_raw: Vec<u8> = vec![b'W'; 1100];
        a_raw.extend(seq(&mut r, PROT, 60, None));
        let mut bs_raw: Vec<Vec<u8>> = Vec::new();
        for k in 0..40 {
            if k % 3 == 0 {
                let n = 900 + r.below(300);
                bs_raw.push(seq(&mut r, b"WWWWWWWWWWWWWWWWWWWWCA", n, None));
            } else {
                let n = 1 + r.below(120);
                bs_raw.push(seq(&mut r, PROT, n, None));
            }
        }
        let codes = |s: &[u8]| -> Vec<u8> { s.iter().map(|&c| mat.code(c)).collect() };
        let a = codes(&a_raw);
        let bs: Vec<Vec<u8>> = bs_raw.iter().map(|b| codes(b)).collect();
        let refs: Vec<&[u8]> = bs.iter().map(|v| v.as_slice()).collect();
        run_all(&mat, params, &a, &refs, true, mname);
    }
}
