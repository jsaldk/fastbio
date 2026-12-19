//! Property tests for the clean-room SIMD filter kernels: every available ISA tier must give
//! exactly the scalar reference result (SSV xE, full MSV decision score, Viterbi filter score)
//! on random profiles and random sequences, including long models (several SIMD blocks) and
//! low-complexity sequences that overflow the 8-bit SSV range.

use hmmer_fast::hmm::HmmReader;
use hmmer_fast::model::ModelCtx;
use hmmer_fast::msv;
use hmmer_fast::simd::Isa;
use hmmer_fast::vit::{self, Target, VitWorkspace};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Random normalized distribution of n items; `peak` > 0 concentrates mass on one item.
fn dist(r: &mut Rng, n: usize, peak: f64) -> Vec<f64> {
    let mut v: Vec<f64> = (0..n).map(|_| 0.05 + r.unit()).collect();
    if peak > 0.0 {
        let j = r.below(n);
        v[j] += peak * n as f64;
    }
    let s: f64 = v.iter().sum();
    v.iter().map(|x| x / s).collect()
}

fn neglog(p: f64) -> String {
    format!("{:.5}", -p.ln())
}

/// A syntactically valid HMMER3/f amino-acid model with random parameters.
fn random_hmm(r: &mut Rng, m: usize) -> String {
    let mut s = String::new();
    s.push_str("HMMER3/f [3.4 | Aug 2023]\n");
    s.push_str(&format!("NAME  rand{m}\nLENG  {m}\nALPH  amino\nRF    no\nMM    no\nCONS  yes\nCS    no\nMAP   no\n"));
    s.push_str("NSEQ  10\nEFFN  3.0\n");
    s.push_str("STATS LOCAL MSV       -9.9014  0.70957\nSTATS LOCAL VITERBI  -10.7224  0.70957\nSTATS LOCAL FORWARD   -4.1637  0.70957\n");
    s.push_str("HMM          A        C        D        E        F        G        H        I        K        L        M        N        P        Q        R        S        T        V        W        Y\n");
    s.push_str("            m->m     m->i     m->d     i->m     i->i     d->m     d->d\n");
    let line = |v: &[f64]| v.iter().map(|&p| format!(" {:>8}", neglog(p))).collect::<String>();
    let compo = dist(r, 20, 0.0);
    s.push_str(&format!("  COMPO {}\n", line(&compo)));
    s.push_str(&format!("       {}\n", line(&dist(r, 20, 0.0))));
    let t0 = dist(r, 3, 4.0);
    let i0 = dist(r, 2, 0.0);
    s.push_str(&format!("       {} {} {} {} {} 0.00000        *\n", neglog(t0[0]), neglog(t0[1]), neglog(t0[2]), neglog(i0[0]), neglog(i0[1])));
    for k in 1..=m {
        let pk = 1.0 + 4.0 * r.unit();
        let mat = dist(r, 20, pk);
        s.push_str(&format!("  {:>5} {}      - x - - -\n", k, line(&mat)));
        s.push_str(&format!("       {}\n", line(&dist(r, 20, 0.0))));
        let tm = dist(r, 3, 6.0);
        let ti = dist(r, 2, 0.0);
        let td = dist(r, 2, 1.0);
        if k < m {
            s.push_str(&format!(
                "       {} {} {} {} {} {} {}\n",
                neglog(tm[0]), neglog(tm[1]), neglog(tm[2]), neglog(ti[0]), neglog(ti[1]), neglog(td[0]), neglog(td[1])
            ));
        } else {
            s.push_str(&format!("       {} {}        * {} {} 0.00000        *\n", neglog(tm[0] + tm[2]), neglog(tm[1]), neglog(ti[0]), neglog(ti[1])));
        }
    }
    s.push_str("//\n");
    s
}

/// Digital sequence with sentinels; `lowc` makes a low-complexity repeat (drives SSV overflow).
fn random_seq(r: &mut Rng, l: usize, lowc: bool) -> Vec<u8> {
    let mut d = Vec::with_capacity(l + 2);
    d.push(255);
    let nu = 1 + r.below(3);
    let unit: Vec<u8> = (0..nu).map(|_| r.below(20) as u8).collect();
    for i in 0..l {
        let x = if lowc { unit[i % unit.len()] } else if r.below(50) == 0 { 20 + r.below(9) as u8 } else { r.below(20) as u8 };
        // codes 20..28: gap/degenerate/special codes; keep only residue codes the readers emit
        d.push(match x {
            20 => 21,
            27 | 28 => 26,
            v => v,
        });
    }
    d.push(255);
    d
}

fn isas() -> Vec<Isa> {
    let mut v = vec![Isa::Portable];
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            v.push(Isa::Avx2);
        }
        if is_x86_feature_detected!("avx512bw") {
            v.push(Isa::Avx512);
        }
    }
    v
}

#[test]
fn simd_kernels_match_scalar_references() {
    let mut r = Rng(0x9e3779b97f4a7c15);
    let lens = [1usize, 2, 7, 31, 32, 33, 64, 100, 257, 511, 900, 1700];
    let mut ncmp = 0usize;
    for (mi, &m) in lens.iter().enumerate() {
        let text = random_hmm(&mut r, m);
        let mut rdr = HmmReader::new(std::io::Cursor::new(text.into_bytes()), "rand.hmm");
        let hmm = rdr.read().unwrap_or_else(|e| panic!("parse random model M={m}: {}", e.0)).expect("one model");
        let seqs: Vec<Vec<u8>> = (0..24)
            .map(|j| {
                let l = 1 + r.below(if j % 5 == 0 { 3000 } else { 400 });
                random_seq(&mut r, l, j % 4 == 3)
            })
            .collect();
        let base = ModelCtx::new(mi, &hmm, Isa::Portable);
        let ref_xe: Vec<u8> = seqs.iter().map(|d| msv::ssv_xe_reference(&base.msv, d, d.len() - 2)).collect();
        let ref_vit: Vec<f32> = seqs.iter().map(|d| vit::vit_reference(&base.vit, d, d.len() - 2)).collect();
        let ref_score: Vec<f32> = seqs.iter().map(|d| base.msv.score(Isa::Portable, d, d.len() - 2)).collect();
        for isa in isas() {
            let ctx = ModelCtx::new(mi, &hmm, isa);
            for (j, d) in seqs.iter().enumerate() {
                let l = d.len() - 2;
                assert_eq!(msv::ssv_xe(&ctx.msv, isa, d, l), ref_xe[j], "SSV xE: {} M={m} L={l} seq {j}", isa.name());
                let sc = ctx.msv.score(isa, d, l);
                assert_eq!(sc.to_bits(), ref_score[j].to_bits(), "MSV score: {} M={m} L={l} seq {j}", isa.name());
                ncmp += 1;
            }
            let targets: Vec<Target> = seqs.iter().map(|d| Target { dsq: d, l: d.len() - 2 }).collect();
            let mut out = vec![0f32; targets.len()];
            vit::vit_batch(&ctx.vit, isa, &targets, &mut out, &mut VitWorkspace::default());
            for j in 0..seqs.len() {
                assert_eq!(out[j].to_bits(), ref_vit[j].to_bits(), "Viterbi: {} M={m} seq {j}", isa.name());
            }
        }
    }
    assert!(ncmp > 0);
}
