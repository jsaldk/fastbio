//! Context-specific pseudocounts with a CRF (port of the CS-BLAST library in `src/cs/*`:
//! `cs::Crf`, `cs::CrfState`, `cs::CrfPseudocounts`, `cs::Pseudocounts::AddTo`, the
//! `cs::Admix` family).
//!
//! The CS library computes in `double` throughout; this port keeps every operation in `f64`
//! in the upstream order. Two upstream details need special care:
//! - `UpdatePseudocounts` (run once per state at load time) accumulates a `long double`
//!   sum and calls `logl`; we reproduce the x87 80-bit arithmetic and glibc's `logl`
//!   (`fyl2x` / `fyl2xp1` split at |x-1| = 0.29) with inline x87 assembly.
//! - `pow(2, x)` must not be rewritten to `exp2(x)` by LLVM; the base goes through
//!   `black_box`.
//!
//! Layout: context weights are stored transposed as `ctx[(j*20 + a) * size + k]` so the
//! per-column score loop runs over contiguous states `k` (each state keeps the upstream
//! summation order j asc, a asc), which LLVM vectorises without reordering any sum.

use crate::params::{AdmixMode, PcParams, NAA};
use std::hint::black_box;
use std::sync::OnceLock;

/// `cs::kNormalize`
const K_NORMALIZE: f64 = 1e-6;
/// `cs::kScale`
const K_SCALE: f64 = 1000.0;
const K_TARGET_NEFF_PARAM_MIN: f64 = 0.0;
const K_TARGET_NEFF_PARAM_MAX: f64 = 1.0;
const K_TARGET_NEFF_PARAM_INIT: f64 = 0.5;
const K_TARGET_NEFF_EPS: f64 = 0.01;
/// `Pseudocounts::target_neff_delta_` default
const TARGET_NEFF_DELTA: f64 = 0.025;

/// The embedded default CRF (`context_data.crf`, as compiled into upstream hhsuite).
static DEFAULT_CRF: &[u8] = include_bytes!("../data/context_data.crf");

/// A parsed CRF (port of `cs::Crf<cs::AA>` + its `cs::CrfState`s).
#[derive(Clone, Debug)]
pub struct CrfEngine {
    /// number of states
    pub size: usize,
    /// context window length
    pub wlen: usize,
    /// `bias_weight` per state
    pub bias: Vec<f64>,
    /// context weights, transposed: `ctx[(j * NAA + a) * size + k]`
    pub ctx: Vec<f64>,
    /// predicted central-column pseudocounts `pc[k * NAA + a]`
    pub pc: Vec<f64>,
}

/// Pseudocount admixture (port of `cs::ConstantAdmix`, `cs::CSBlastAdmix`, `cs::HHsearchAdmix`).
#[derive(Clone, Copy, Debug)]
pub enum Admix {
    Constant { pca: f64 },
    CsBlast { pca: f64, pcb: f64 },
    HHsearch { pca: f64, pcb: f64, pcc: f64 },
}

/// `cs::MIN(a, b)` = `b < a ? b : a`
#[inline(always)]
fn cs_min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

impl Admix {
    /// port of `Pseudocounts::Params::CreateAdmix`
    pub fn from_params(pc: &PcParams) -> Admix {
        match pc.admix {
            AdmixMode::Constant => Admix::Constant { pca: pc.pca },
            AdmixMode::HHsearch => Admix::HHsearch {
                pca: pc.pca,
                pcb: pc.pcb,
                pcc: pc.pcc,
            },
            AdmixMode::CSBlast => Admix::CsBlast {
                pca: pc.pca,
                pcb: pc.pcb,
            },
        }
    }

    /// `operator()(neff)`: admixture fraction tau.
    #[inline]
    pub fn tau(&self, neff: f64) -> f64 {
        match *self {
            Admix::Constant { pca } => pca,
            Admix::CsBlast { pca, pcb } => cs_min(1.0, pca * (pcb + 1.0) / (pcb + neff)),
            Admix::HHsearch { pca, pcb, pcc } => {
                if pcc == 1.0 {
                    cs_min(1.0, pca / (1.0 + neff / pcb))
                } else {
                    cs_min(1.0, pca / (1.0 + (neff / pcb).powf(pcc)))
                }
            }
        }
    }

    fn param(&self) -> f64 {
        match *self {
            Admix::Constant { pca } | Admix::CsBlast { pca, .. } | Admix::HHsearch { pca, .. } => pca,
        }
    }

    fn set_param(&mut self, p: f64) {
        match self {
            Admix::Constant { pca } | Admix::CsBlast { pca, .. } | Admix::HHsearch { pca, .. } => *pca = p,
        }
    }
}

/// `max + logl(sum_k terms[k])` with the sum accumulated in x87 extended precision, the
/// glibc x86_64 `__ieee754_logl` algorithm, and the result rounded to double
/// (port of the tail of `cs::UpdatePseudocounts`). Requires every term > 0 and finite.
#[cfg(target_arch = "x86_64")]
fn x87_max_plus_logl_sum(max: f64, terms: &[f64]) -> f64 {
    assert!(!terms.is_empty());
    let one: f64 = 1.0;
    let limit: f64 = 0.29; // glibc e_logl.S `limit`
    let mut out: f64 = 0.0;
    // SAFETY: pure x87 arithmetic on the given memory operands; the x87 stack is empty on
    // entry and exit, and every x87 register plus ax is declared clobbered.
    unsafe {
        std::arch::asm!(
            "fldz",
            "2:",
            "fadd qword ptr [{p}]",
            "add {p}, 8",
            "dec {n}",
            "jnz 2b",
            // st0 = sum (long double)
            "fldln2",                     // ln2 : x
            "fxch st(1)",                 // x : ln2
            "fld st(0)",                  // x : x : ln2
            "fsub qword ptr [{one}]",     // x-1 : x : ln2
            "fld st(0)",                  // x-1 : x-1 : x : ln2
            "fabs",                       // |x-1| : x-1 : x : ln2
            "fcomp qword ptr [{lim}]",    // x-1 : x : ln2
            "fnstsw ax",
            "and ah, 0x45",
            "jz 3f",
            "fstp st(1)",                 // x-1 : ln2   (x > 0 so x-1 is never -0)
            "fyl2xp1",                    // ln(x)
            "jmp 4f",
            "3:",
            "fstp st(0)",                 // x : ln2
            "fyl2x",                      // ln(x)
            "4:",
            "fadd qword ptr [{max}]",     // max + ln(x) in long double
            "fstp qword ptr [{out}]",     // round to double
            p = inout(reg) terms.as_ptr() => _,
            n = inout(reg) terms.len() => _,
            one = in(reg) &one as *const f64,
            lim = in(reg) &limit as *const f64,
            max = in(reg) &max as *const f64,
            out = in(reg) &mut out as *mut f64,
            out("ax") _,
            out("st(0)") _, out("st(1)") _, out("st(2)") _, out("st(3)") _,
            out("st(4)") _, out("st(5)") _, out("st(6)") _, out("st(7)") _,
            options(nostack),
        );
    }
    out
}

#[cfg(not(target_arch = "x86_64"))]
fn x87_max_plus_logl_sum(_max: f64, _terms: &[f64]) -> f64 {
    panic!("CRF loading needs x86_64 x87 long double arithmetic for upstream parity");
}

/// port of `cs::UpdatePseudocounts`: pc[a] = DBL_MIN + exp(w[a] - (max + log(sum exp(w - max)))).
fn update_pseudocounts(pc_weights: &[f64; NAA]) -> [f64; NAA] {
    let mut max = -f64::MAX;
    for &w in pc_weights {
        if w > max {
            max = w;
        }
    }
    let mut terms = [0f64; NAA];
    for a in 0..NAA {
        terms[a] = (pc_weights[a] - max).exp();
    }
    let tmp = x87_max_plus_logl_sum(max, &terms);
    let mut pc = [0f64; NAA];
    for a in 0..NAA {
        pc[a] = f64::MIN_POSITIVE + (pc_weights[a] - tmp).exp();
    }
    pc
}

/// `cs::strtoi`: skip to the first digit, negate if preceded by '-'.
fn strtoi(s: &[u8], pos: &mut usize) -> i32 {
    strastoi_impl(s, pos, false)
}

/// `cs::strastoi`: like strtoi but '*' yields INT_MAX.
fn strastoi(s: &[u8], pos: &mut usize) -> i32 {
    strastoi_impl(s, pos, true)
}

fn strastoi_impl(s: &[u8], pos: &mut usize, star: bool) -> i32 {
    let start = *pos;
    while *pos < s.len() && !s[*pos].is_ascii_digit() && !(star && s[*pos] == b'*') {
        *pos += 1;
    }
    if *pos >= s.len() {
        panic!(
            "CRF parse error: missing integer in line '{}'",
            String::from_utf8_lossy(s)
        );
    }
    if s[*pos] == b'*' {
        *pos += 1;
        return i32::MAX;
    }
    let neg = *pos > start && s[*pos - 1] == b'-';
    let mut v: i64 = 0;
    while *pos < s.len() && s[*pos].is_ascii_digit() {
        v = v * 10 + (s[*pos] - b'0') as i64;
        assert!(v <= i32::MAX as i64, "CRF parse error: integer overflow");
        *pos += 1;
    }
    if neg {
        -(v as i32)
    } else {
        v as i32
    }
}

/// `cs::ReadInt(line, label)`
fn read_int(line: &str, label: &str) -> i32 {
    let at = line
        .find(label)
        .unwrap_or_else(|| panic!("CRF parse error: expected '{label}' in line '{line}'"));
    let rest = &line.as_bytes()[at + label.len()..];
    let mut p = 0;
    strtoi(rest, &mut p)
}

/// Line reader mirroring `cs::fgetline` + `StreamStartsWith` (skip blank lines).
struct Lines<'a> {
    it: std::str::Lines<'a>,
}

impl<'a> Lines<'a> {
    fn next_line(&mut self) -> &'a str {
        self.it.next().expect("CRF parse error: unexpected end of file")
    }
    fn starts_with(&mut self, id: &str) {
        loop {
            let l = self.next_line();
            if l.trim().is_empty() {
                continue;
            }
            assert!(
                l.starts_with(id),
                "CRF parse error: stream does not start with class id '{id}'"
            );
            return;
        }
    }
}

impl CrfEngine {
    /// The default engine built from the embedded `context_data.crf`, parsed once.
    pub fn default_engine() -> &'static CrfEngine {
        static E: OnceLock<CrfEngine> = OnceLock::new();
        E.get_or_init(|| CrfEngine::parse(std::str::from_utf8(DEFAULT_CRF).expect("embedded CRF is not UTF-8")))
    }

    /// Load a `-contxt` file (port of the `.crf` branch of `InitializePseudocountsEngine`).
    /// The generative `.lib` context-library path is not ported.
    pub fn from_file(path: &str) -> CrfEngine {
        let ext = path.rsplit_once('.').map(|(_, e)| e).unwrap_or("");
        if ext != "crf" {
            panic!(
                "context file '{path}': only CRF (.crf) context data is supported; the \
                 generative context-library (.lib) pseudocount engine is not ported"
            );
        }
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        CrfEngine::parse(&text)
    }

    /// Parse a serialized CRF (port of `Crf::Read` / `CrfState::Read`).
    /// Parses the `size` independent `CrfState` blocks in parallel across `util::workers()`.
    pub fn parse(text: &str) -> CrfEngine {
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        let mut lines = Lines { it: text.lines() };
        lines.starts_with("CRF");
        let size = read_int(lines.next_line(), "SIZE");
        let wlen = read_int(lines.next_line(), "LENG");
        assert!(size > 0 && wlen > 0 && wlen % 2 == 1, "CRF parse error: bad SIZE/LENG");
        let (size, wlen) = (size as usize, wlen as usize);

        // Find exact byte start of each of the `size` CrfState blocks.
        let mut starts = Vec::with_capacity(size + 1);
        while pos < bytes.len() {
            let line_start = pos;
            let mut line_end = pos;
            while line_end < bytes.len() && bytes[line_end] != b'\n' {
                line_end += 1;
            }
            if line_end - line_start >= 8 && &bytes[line_start..line_start + 8] == b"CrfState" {
                starts.push(line_start);
            }
            pos = if line_end < bytes.len() { line_end + 1 } else { line_end };
        }
        assert_eq!(starts.len(), size, "CRF parse error: expected {size} CrfState blocks, found {}", starts.len());
        starts.push(bytes.len());

        let parse_state = |k: usize, slice: &str| -> (f64, Vec<f64>, [f64; NAA]) {
            let mut st_lines = Lines { it: slice.lines() };
            st_lines.starts_with("CrfState");
            let mut line = st_lines.next_line();
            if line.contains("NAME") {
                line = st_lines.next_line();
            }
            let at = line.find("BIAS").expect("CRF parse error: missing BIAS");
            let b: f64 = line[at + 4..]
                .trim()
                .parse()
                .unwrap_or_else(|_| panic!("CRF parse error: bad BIAS line '{line}'"));
            let len = read_int(st_lines.next_line(), "LENG") as usize;
            assert_eq!(len, wlen, "CRF parse error: state {k} has LENG {len} != {wlen}");
            let nalph = read_int(st_lines.next_line(), "ALPH");
            assert_eq!(nalph as usize, NAA, "CRF parse error: alphabet size {nalph}");
            st_lines.next_line(); // alphabet description line
            let mut local_ctx = vec![0f64; wlen * NAA];
            let mut pc_weights = [0f64; NAA];
            let mut last_i: Option<usize> = None;
            loop {
                let l = st_lines.next_line().as_bytes();
                if l.first() == Some(&b'/') || l.get(1) == Some(&b'/') {
                    break;
                }
                let mut p = 0;
                if l.first() != Some(&b'P') && l.get(1) != Some(&b'C') {
                    let i = strtoi(l, &mut p) - 1;
                    assert!(i >= 0 && (i as usize) < len, "CRF parse error: column index {i}");
                    let i = i as usize;
                    for a in 0..NAA {
                        local_ctx[i * NAA + a] = strastoi(l, &mut p) as f64 / K_SCALE;
                    }
                    last_i = Some(i);
                } else {
                    for w in pc_weights.iter_mut() {
                        *w = strastoi(l, &mut p) as f64 / K_SCALE;
                    }
                }
            }
            assert_eq!(last_i, Some(len - 1), "CRF parse error: state {k} column count");
            (b, local_ctx, update_pseudocounts(&pc_weights))
        };

        let mut bias = vec![0f64; size];
        let mut ctx = vec![0f64; wlen * NAA * size];
        let mut pc = vec![0f64; size * NAA];
        let nw = crate::util::workers().min(size).max(1);
        if nw <= 1 || size < 64 {
            for k in 0..size {
                let (b, lctx, lpc) = parse_state(k, &text[starts[k]..starts[k + 1]]);
                bias[k] = b;
                for ia in 0..wlen * NAA {
                    ctx[ia * size + k] = lctx[ia];
                }
                pc[k * NAA..(k + 1) * NAA].copy_from_slice(&lpc);
            }
        } else {
            let chunk = size.div_ceil(nw);
            let ctx_ptr = ctx.as_mut_ptr() as usize;
            let bias_ptr = bias.as_mut_ptr() as usize;
            let pc_ptr = pc.as_mut_ptr() as usize;
            let starts_ref = &starts;
            std::thread::scope(|sc| {
                for t in 0..nw {
                    let lo = t * chunk;
                    let hi = ((t + 1) * chunk).min(size);
                    if lo >= hi {
                        continue;
                    }
                    sc.spawn(move || {
                        let cptr = ctx_ptr as *mut f64;
                        let bptr = bias_ptr as *mut f64;
                        let pptr = pc_ptr as *mut f64;
                        for k in lo..hi {
                            let (b, lctx, lpc) = parse_state(k, &text[starts_ref[k]..starts_ref[k + 1]]);
                            unsafe {
                                *bptr.add(k) = b;
                                for (ia, &v) in lctx.iter().enumerate() {
                                    *cptr.add(ia * size + k) = v;
                                }
                                std::ptr::copy_nonoverlapping(lpc.as_ptr(), pptr.add(k * NAA), NAA);
                            }
                        }
                    });
                }
            });
        }
        CrfEngine {
            size,
            wlen,
            bias,
            ctx,
            pc,
        }
    }

    /// `Crf::center()`
    #[inline]
    pub fn center(&self) -> usize {
        (self.wlen - 1) / 2
    }

    /// port of `CrfPseudocounts::AddToProfile`: CRF-predicted pseudocount distribution for
    /// every column of the count profile (`counts[i][a]` absolute counts). `scores` is a
    /// scratch buffer resized to `size`.
    pub fn add_to_profile(&self, counts: &[[f64; NAA]], out: &mut [[f64; NAA]], _scores: &mut Vec<f64>) {
        assert_eq!(counts.len(), out.len());
        let len = counts.len();
        let size = self.size;
        let center = self.center();
        const B: usize = 8;
        const K_TILE: usize = 256;
        // Columns are independent; batch up to B=8 columns per tile so each ctx row is loaded
        // once and reused across B columns while keeping the exact (j asc, a asc) sum order.
        crate::util::par_chunks_mut(out, 16, |first, chunk| {
            let mut full_scores = vec![0f64; B * size];
            let mut tile_scores = vec![0f64; B * K_TILE];
            let mut offset = 0usize;
            while offset < chunk.len() {
                let b_len = (chunk.len() - offset).min(B);
                let i0 = first + offset;
                let mut maxs = [-f64::MAX; B];
                let mut k0 = 0usize;
                while k0 < size {
                    let k_len = (size - k0).min(K_TILE);
                    for ts in tile_scores[..b_len * k_len].iter_mut() {
                        *ts = 0.0;
                    }
                    for j in 0..self.wlen {
                        // For column b at i = i0 + b, the source column is ii = i + j - center.
                        let mut active_mask = 0u8;
                        let mut ii_arr = [0usize; B];
                        for (b, slot) in ii_arr.iter_mut().enumerate().take(b_len) {
                            let i = i0 + b;
                            if i + j >= center {
                                let ii = i + j - center;
                                if ii < len {
                                    *slot = ii;
                                    active_mask |= 1u8 << b;
                                }
                            }
                        }
                        if active_mask == 0 {
                            continue;
                        }
                        let row_base = j * NAA * size + k0;
                        #[allow(clippy::needless_range_loop)]
                        for a in 0..NAA {
                            let mut cs = [0f64; B];
                            let mut any = false;
                            for b in 0..b_len {
                                if (active_mask & (1u8 << b)) != 0 {
                                    let c = counts[ii_arr[b]][a];
                                    if c != 0.0 {
                                        cs[b] = c;
                                        any = true;
                                    }
                                }
                            }
                            if !any {
                                continue;
                            }
                            let w = &self.ctx[row_base + a * size..row_base + a * size + k_len];
                            for (b, &c) in cs.iter().enumerate().take(b_len) {
                                if c != 0.0 {
                                    let dst = &mut tile_scores[b * k_len..(b + 1) * k_len];
                                    for (s, &wk) in dst.iter_mut().zip(w) {
                                        *s += wk * c;
                                    }
                                }
                            }
                        }
                    }
                    let bias_tile = &self.bias[k0..k0 + k_len];
                    for b in 0..b_len {
                        let src = &tile_scores[b * k_len..(b + 1) * k_len];
                        let dst = &mut full_scores[b * size + k0..b * size + k0 + k_len];
                        let mut m = maxs[b];
                        for ((d, &s), &bi) in dst.iter_mut().zip(src).zip(bias_tile) {
                            let v = s + bi;
                            *d = v;
                            if v > m {
                                m = v;
                            }
                        }
                        maxs[b] = m;
                    }
                    k0 += k_len;
                }
                for b in 0..b_len {
                    let scores = &full_scores[b * size..(b + 1) * size];
                    let max = maxs[b];
                    let mut sum = 0.0f64;
                    for &s in scores {
                        let d = s - max;
                        // In IEEE-754 f64, exp(x) underflows to +0.0 exactly for x <= -745.1332...
                        if d > -746.0 {
                            sum += d.exp();
                        }
                    }
                    let tmp = max + sum.ln();
                    let pc = &mut chunk[offset + b];
                    *pc = [0.0; NAA];
                    for (k, &s) in scores.iter().enumerate() {
                        let d = s - tmp;
                        if d <= -746.0 {
                            continue;
                        }
                        let e = d.exp();
                        if e == 0.0 {
                            continue;
                        }
                        let pk = &self.pc[k * NAA..(k + 1) * NAA];
                        #[allow(clippy::needless_range_loop)]
                        for a in 0..NAA {
                            pc[a] += e * pk[a];
                        }
                    }
                    normalize_array(pc);
                }
                offset += b_len;
            }
        });
    }

    /// Finish admixture and final normalization from a precomputed `add_to_profile` output `p`.
    pub fn finish_admix(&self, counts: &[[f64; NAA]], neff: &[f64], mut p: Vec<[f64; NAA]>, pc: &PcParams) -> Vec<[f64; NAA]> {
        assert_eq!(counts.len(), neff.len());
        assert_eq!(counts.len(), p.len());
        let mut admix = Admix::from_params(pc);
        if pc.target_neff >= 1.0 {
            admix_to_target_neff(counts, neff, &mut p, &mut admix, pc.target_neff);
        } else {
            admix_to(counts, neff, &mut p, &admix);
        }
        for col in p.iter_mut() {
            let mut sum = 0.0f64;
            for &v in col.iter() {
                sum += v;
            }
            if (1.0 - sum).abs() > K_NORMALIZE && sum != 0.0 {
                let fac = 1.0 / sum;
                for v in col.iter_mut() {
                    *v *= fac;
                }
            }
        }
        p
    }

    /// port of `Pseudocounts::AddTo(const CountProfile&, Admix&)`: CRF pseudocounts, admixture
    /// (or target-Neff search when `pc.target_neff >= 1`) and final normalisation.
    /// `counts[i][a]` are absolute counts, `neff[i]` the column Neff.
    pub fn add_to(&self, counts: &[[f64; NAA]], neff: &[f64], pc: &PcParams, scores: &mut Vec<f64>) -> Vec<[f64; NAA]> {
        assert_eq!(counts.len(), neff.len());
        let mut p = vec![[0f64; NAA]; counts.len()];
        self.add_to_profile(counts, &mut p, scores);
        self.finish_admix(counts, neff, p, pc)
    }
}

/// `cs::Normalize(double*, len)`
#[inline]
fn normalize_array(a: &mut [f64; NAA]) {
    let mut sum = 0.0f64;
    for &v in a.iter() {
        sum += v;
    }
    if (1.0 - sum).abs() > K_NORMALIZE {
        let fac = 1.0 / sum;
        for v in a.iter_mut() {
            *v *= fac;
        }
    }
}

/// port of `Pseudocounts::AdmixTo(const CountProfile&, Profile&, const Admix&)`
fn admix_to(counts: &[[f64; NAA]], neff: &[f64], p: &mut [[f64; NAA]], admix: &Admix) {
    for i in 0..p.len() {
        let tau = admix.tau(neff[i]);
        let t = 1.0 - tau;
        for a in 0..NAA {
            p[i][a] = tau * p[i][a] + t * counts[i][a] / neff[i];
        }
    }
}

/// port of `cs::Neff(const Profile&)`: 2^(entropy / length)
fn profile_neff(p: &[[f64; NAA]]) -> f64 {
    if p.is_empty() {
        return 0.0;
    }
    let mut rv = 0.0f64;
    for col in p {
        for &v in col {
            if v > f32::MIN_POSITIVE as f64 {
                rv -= v * v.log2();
            }
        }
    }
    black_box(2.0f64).powf(rv / p.len() as f64)
}

/// port of `Pseudocounts::AdmixToTargetNeff`: bisection on the admix parameter.
fn admix_to_target_neff(counts: &[[f64; NAA]], neff: &[f64], p: &mut Vec<[f64; NAA]>, admix: &mut Admix, target: f64) {
    let mut l = K_TARGET_NEFF_PARAM_MIN;
    let mut r = K_TARGET_NEFF_PARAM_MAX;
    admix.set_param(K_TARGET_NEFF_PARAM_INIT);
    let mut pp: Vec<[f64; NAA]> = Vec::new();
    while l < K_TARGET_NEFF_PARAM_MAX - K_TARGET_NEFF_EPS && r > K_TARGET_NEFF_PARAM_MIN + K_TARGET_NEFF_EPS {
        pp.clone_from(p);
        admix_to(counts, neff, &mut pp, admix);
        let ne = profile_neff(&pp);
        if (ne - target).abs() <= TARGET_NEFF_DELTA {
            break;
        } else if ne < target {
            l = admix.param();
        } else {
            r = admix.param();
        }
        admix.set_param(0.5 * (l + r));
    }
    if l > K_TARGET_NEFF_PARAM_MAX - K_TARGET_NEFF_EPS {
        admix.set_param(K_TARGET_NEFF_PARAM_MAX);
        admix_to(counts, neff, p, admix);
    } else if r < K_TARGET_NEFF_PARAM_MIN + K_TARGET_NEFF_EPS {
        admix.set_param(K_TARGET_NEFF_PARAM_MIN);
        admix_to(counts, neff, p, admix);
    } else {
        *p = pp;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_engine_parses() {
        let e = CrfEngine::default_engine();
        assert_eq!(e.size, 4000);
        assert_eq!(e.wlen, 13);
        assert_eq!(e.bias[0], -10.777338);
        assert_eq!(e.ctx[0], -1.873);
        for k in 0..e.size {
            let s: f64 = e.pc[k * NAA..(k + 1) * NAA].iter().sum();
            assert!((s - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn x87_log_matches_ln_closely() {
        for (m, t) in &[(0.0, vec![1.0, 0.5]), (-3.0, vec![1.0, 1e-9]), (2.5, vec![1.0; 20])] {
            let (m, s): (f64, f64) = (*m, t.iter().sum());
            let v = x87_max_plus_logl_sum(m, t);
            assert!((v - (m + s.ln())).abs() < 1e-12, "{v}");
        }
    }

    #[test]
    #[should_panic(expected = "not ported")]
    fn lib_context_file_panics() {
        CrfEngine::from_file("/nonexistent/context_data.lib");
    }
}
