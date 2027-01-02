/// Sequence emission from an HMMER3/f profile (`hmmemit`).
use crate::hmm::{HmmProfile, T_DD, T_DM, T_II, T_IM, T_MD, T_MI, T_MM};

#[derive(Clone, Debug)]
pub struct EmitOpts {
    pub count: usize,
    pub alignment: bool,
    pub consensus: bool,
    pub fancy_consensus: bool,
    pub profile_mode: bool,
    pub length: usize,
    pub minl: f64,
    pub minu: f64,
    pub seed: u64,
}

impl Default for EmitOpts {
    fn default() -> Self {
        Self {
            count: 1,
            alignment: false,
            consensus: false,
            fancy_consensus: false,
            profile_mode: false,
            length: 400,
            minl: 0.0,
            minu: 0.0,
            seed: 42,
        }
    }
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        let s = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
        Self(s)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut z = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        self.0 = z;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }
}

#[inline]
fn nlp_to_p(v: f64) -> f64 {
    if v.is_finite() {
        (-v).exp()
    } else {
        0.0
    }
}

fn build_cdf(nlp_row: &[f64]) -> Vec<f32> {
    let k = nlp_row.len();
    let mut cdf = vec![0.0f32; k];
    let mut sum = 0.0f64;
    for &v in nlp_row {
        sum += nlp_to_p(v);
    }
    if sum <= 0.0 {
        for i in 0..k {
            cdf[i] = ((i + 1) as f32) / (k as f32);
        }
        return cdf;
    }
    let inv = 1.0 / sum;
    let mut acc = 0.0f64;
    for (i, &v) in nlp_row.iter().enumerate() {
        acc += nlp_to_p(v) * inv;
        cdf[i] = acc as f32;
    }
    cdf[k - 1] = 1.0;
    cdf
}

#[inline]
fn sample_cdf(rng: &mut Rng, cdf: &[f32]) -> usize {
    let u = rng.next_f32();
    let last = cdf.len() - 1;
    // Branchless lower-bound count: since `cdf` is monotonically non-decreasing with
    // `cdf[last] == 1.0`, the smallest index `i` with `u <= cdf[i]` equals the number of
    // entries in `cdf[..last]` strictly less than `u`.
    let mut idx = 0usize;
    for &c in &cdf[..last] {
        idx += usize::from(u > c);
    }
    idx
}

pub fn emit(hmm: &HmmProfile, opts: &EmitOpts) -> String {
    let mut out = String::with_capacity(opts.count * (hmm.length + 24));
    let k_alpha = hmm.alphabet.k();
    let chars = hmm.alphabet.chars();
    let any = hmm.alphabet.any_char();

    if opts.consensus || opts.fancy_consensus {
        out.push('>');
        out.push_str(&hmm.name);
        out.push_str("-consensus\n");
        let mut seq = Vec::with_capacity(hmm.length);
        for k in 1..=hmm.length {
            let mut best_a = 0usize;
            let mut best_p = -1.0f64;
            for a in 0..k_alpha {
                let p = nlp_to_p(hmm.mat_nlp(k, a));
                if p > best_p {
                    best_p = p;
                    best_a = a;
                }
            }
            if opts.fancy_consensus {
                if best_p >= opts.minu {
                    seq.push(chars[best_a].to_ascii_uppercase());
                } else if best_p >= opts.minl {
                    seq.push(chars[best_a].to_ascii_lowercase());
                } else {
                    seq.push(any);
                }
            } else {
                seq.push(chars[best_a]);
            }
        }
        write_wrapped(&mut out, &seq, 60);
        return out;
    }

    // Precompute normalized emission CDFs and transition CDFs once (zero exp() in hot loop)
    let m = hmm.length;
    let mut mat_cdf = vec![0.0f32; (m + 1) * k_alpha];
    let mut ins_cdf = vec![0.0f32; (m + 1) * k_alpha];
    let mut tr_m = vec![[1.0f32, 1.0f32]; m + 1]; // [p(MM), p(MM+MI)]
    let mut tr_i = vec![1.0f32; m + 1]; // p(IM)
    let mut tr_d = vec![1.0f32; m + 1]; // p(DM)

    for k in 0..=m {
        if k >= 1 {
            let row = build_cdf(&hmm.mat[k * k_alpha..(k + 1) * k_alpha]);
            mat_cdf[k * k_alpha..(k + 1) * k_alpha].copy_from_slice(&row);
        }
        let irow = build_cdf(&hmm.ins[k * k_alpha..(k + 1) * k_alpha]);
        ins_cdf[k * k_alpha..(k + 1) * k_alpha].copy_from_slice(&irow);

        let pmm = nlp_to_p(hmm.tr_nlp(k, T_MM));
        let pmi = nlp_to_p(hmm.tr_nlp(k, T_MI));
        let pmd = if k < m { nlp_to_p(hmm.tr_nlp(k, T_MD)) } else { 0.0 };
        let sm = (pmm + pmi + pmd).max(1e-30);
        tr_m[k] = [(pmm / sm) as f32, ((pmm + pmi) / sm) as f32];

        let pim = nlp_to_p(hmm.tr_nlp(k, T_IM));
        let pii = nlp_to_p(hmm.tr_nlp(k, T_II));
        let si = (pim + pii).max(1e-30);
        tr_i[k] = (pim / si) as f32;

        let pdm = nlp_to_p(hmm.tr_nlp(k, T_DM));
        let pdd = nlp_to_p(hmm.tr_nlp(k, T_DD));
        let sd = (pdm + pdd).max(1e-30);
        tr_d[k] = (pdm / sd) as f32;
    }

    let mut rng = Rng::new(opts.seed);
    let max_len = if opts.profile_mode {
        opts.length.max(1)
    } else {
        usize::MAX
    };

    if !opts.alignment {
        // Stream FASTA records directly into `out` with a single reusable sequence buffer.
        let mut seq = Vec::with_capacity(m + 16);
        let mut hdr_prefix = String::with_capacity(hmm.name.len() + 8);
        hdr_prefix.push('>');
        hdr_prefix.push_str(&hmm.name);
        hdr_prefix.push_str("-sample");
        let mut num_buf = [0u8; 24];
        for idx in 1..=opts.count {
            seq.clear();
            sample_one_seq(
                &mut rng,
                &mut seq,
                m,
                k_alpha,
                chars,
                &mat_cdf,
                &ins_cdf,
                &tr_m,
                &tr_i,
                &tr_d,
                max_len,
                false,
            );
            out.push_str(&hdr_prefix);
            let mut n = idx;
            let mut p = num_buf.len();
            while n > 0 {
                p -= 1;
                num_buf[p] = b'0' + (n % 10) as u8;
                n /= 10;
            }
            out.push_str(unsafe { std::str::from_utf8_unchecked(&num_buf[p..]) });
            out.push('\n');
            write_wrapped(&mut out, &seq, 60);
        }
        return out;
    }

    let mut samples: Vec<(String, Vec<u8>)> = Vec::with_capacity(opts.count);
    for idx in 1..=opts.count {
        let mut seq = Vec::with_capacity(m + 16);
        sample_one_seq(
            &mut rng,
            &mut seq,
            m,
            k_alpha,
            chars,
            &mat_cdf,
            &ins_cdf,
            &tr_m,
            &tr_i,
            &tr_d,
            max_len,
            true,
        );
        samples.push((format!("{}-sample{idx}", hmm.name), seq));
    }

    out.push_str("# STOCKHOLM 1.0\n");
    let w = samples.iter().map(|(n, _)| n.len()).max().unwrap_or(10);
    for (nm, sq) in &samples {
        out.push_str(nm);
        for _ in nm.len()..w + 2 {
            out.push(' ');
        }
        out.push_str(std::str::from_utf8(sq).unwrap_or(""));
        out.push('\n');
    }
    out.push_str("//\n");
    out
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn sample_one_seq(
    rng: &mut Rng,
    seq: &mut Vec<u8>,
    m: usize,
    k_alpha: usize,
    chars: &[u8],
    mat_cdf: &[f32],
    ins_cdf: &[f32],
    tr_m: &[[f32; 2]],
    tr_i: &[f32],
    tr_d: &[f32],
    max_len: usize,
    alignment: bool,
) {
    let mut k = 0usize;
    let mut state = 0usize;
    while k < m && seq.len() < max_len {
        match state {
            0 => {
                let u = rng.next_f32();
                let [c0, c1] = tr_m[k];
                if u <= c0 {
                    k += 1;
                    let a = sample_cdf(rng, &mat_cdf[k * k_alpha..(k + 1) * k_alpha]);
                    seq.push(chars[a]);
                    state = 0;
                } else if u <= c1 {
                    let a = sample_cdf(rng, &ins_cdf[k * k_alpha..(k + 1) * k_alpha]);
                    let ch = chars[a];
                    seq.push(if alignment {
                        ch.to_ascii_lowercase()
                    } else {
                        ch
                    });
                    state = 1;
                } else {
                    k += 1;
                    if alignment {
                        seq.push(b'-');
                    }
                    state = 2;
                }
            }
            1 => {
                let u = rng.next_f32();
                if u <= tr_i[k] {
                    k += 1;
                    let a = sample_cdf(rng, &mat_cdf[k * k_alpha..(k + 1) * k_alpha]);
                    seq.push(chars[a]);
                    state = 0;
                } else {
                    let a = sample_cdf(rng, &ins_cdf[k * k_alpha..(k + 1) * k_alpha]);
                    let ch = chars[a];
                    seq.push(if alignment {
                        ch.to_ascii_lowercase()
                    } else {
                        ch
                    });
                    state = 1;
                }
            }
            _ => {
                let u = rng.next_f32();
                if u <= tr_d[k] {
                    k += 1;
                    let a = sample_cdf(rng, &mat_cdf[k * k_alpha..(k + 1) * k_alpha]);
                    seq.push(chars[a]);
                    state = 0;
                } else {
                    k += 1;
                    if alignment {
                        seq.push(b'-');
                    }
                    state = 2;
                }
            }
        }
    }
}

fn write_wrapped(out: &mut String, seq: &[u8], width: usize) {
    for chunk in seq.chunks(width) {
        out.push_str(std::str::from_utf8(chunk).unwrap_or(""));
        out.push('\n');
    }
}
