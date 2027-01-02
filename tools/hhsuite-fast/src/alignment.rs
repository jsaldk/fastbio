#![allow(clippy::needless_range_loop, clippy::same_item_push)]
//! A3M / A2M / FASTA multiple-sequence-alignment handling (port of `class Alignment`,
//! hhalignment.cpp, HH-suite 3.3.0).
//!
//! Covers the default code paths of hhsearch / hhblits / hhmake:
//! `Read`, `GetSeqsFromHMM`, `Compress` (match-state assignment `-M a3m`, and `-M first`
//! which upstream switches to for short single sequences), `Shrink`, `FilterForDisplay`,
//! `Filter` / `Filter2` (coverage, qid, qsc and the Ndiff diversity filter),
//! `FrequenciesAndTransitions` (global and position-specific sequence weights, Neff,
//! consensus and display sequences), `MergeMasterSlave` and `WriteToFile` (a3m).
//! `-M <gap%>` (`Compress` case 2) and `FilterNeff` (`-neff`) are not ported and panic.
//!
//! Storage mirrors upstream: `seq[k]` holds the ASCII residues with a placeholder byte at
//! index 0; `X` (residue codes, 0..19 amino acids, 20 ANY, 21 GAP, 22 ENDGAP) and `I`
//! (insert counts after match state i) are per-sequence rows padded with GAP to the
//! upstream `initX` length, stored in one flat buffer.
//!
//! Bit-parity notes:
//! - `Filter2` compares sequences in 32-byte blocks (upstream AVX2 build, `VECSIZE_INT*4`);
//!   the block emulation below reproduces its coverage / difference counts exactly.
//! - Position-specific weights use the hardware approximate reciprocal (`_mm256_rcp_ps`
//!   upstream, `rcpss` here; both use the same table on a given CPU). Its result is
//!   vendor specific, so parity holds against an upstream run on the same CPU family.

use crate::hmm::Hmm;
use crate::params::{
    Parameters, ANY, D2D, D2M, ENDGAP, GAP, I2I, I2M, M2D, M2I, M2M, NAA, NCOLMIN,
};
use crate::util::{fast_log2_at, flog2, fpow2, normalize_to_1, Log2Site};

/// `NAMELEN` (PATH_MAX on Linux), `DESCLEN`, `IDLEN`, `LINELEN` from hhdecl.h.
pub const NAMELEN: usize = 4096;
pub const DESCLEN: usize = 32765;
pub const IDLEN: usize = 255;
pub const LINELEN: usize = 524288;
const MAXENDGAPFRAC: f32 = 0.1;
const PLTY_GAPOPEN: f32 = 6.0;
const PLTY_GAPEXTD: f32 = 1.0;
/// Bytes per SIMD block in `Filter2` (AVX2 build: VECSIZE_INT * 4).
const FILTER_BLOCK: i32 = 32;
/// Columns of the per-position count / frequency rows (amino acids + ANY, GAP, ENDGAP).
const NAA3: usize = NAA + 3;

// ---------------------------------------------------------------------------------------
// Character codecs (hhutil-inl.h)
// ---------------------------------------------------------------------------------------

/// `aa2i`: amino-acid letter -> internal code; -1 for white space / control, -2 invalid.
pub fn aa2i(c: u8) -> i32 {
    let c = if c.is_ascii_lowercase() { c - 32 } else { c };
    match c {
        b'A' => 0,
        b'R' => 1,
        b'N' => 2,
        b'D' => 3,
        b'C' => 4,
        b'Q' => 5,
        b'E' => 6,
        b'G' => 7,
        b'H' => 8,
        b'I' => 9,
        b'L' => 10,
        b'K' => 11,
        b'M' => 12,
        b'F' => 13,
        b'P' => 14,
        b'S' => 15,
        b'T' => 16,
        b'W' => 17,
        b'Y' => 18,
        b'V' => 19,
        b'X' | b'J' | b'O' => ANY as i32,
        b'U' => 4,
        b'B' => 3,
        b'Z' => 6,
        b'-' | b'.' | b'_' => GAP as i32,
        0..=32 => -1,
        _ => -2,
    }
}

/// `i2aa`: internal code -> amino-acid letter.
pub fn i2aa(c: u8) -> u8 {
    const AA: &[u8; 20] = b"ARNDCQEGHILKMFPSTWYV";
    match c {
        0..=19 => AA[c as usize],
        20 => b'X',
        21 | 22 => b'-',
        _ => b'?',
    }
}

/// `ss2i`: secondary-structure letter -> code (0 none, 1 H, 2 E, 3 C, 4 S, 5 T, 6 G, 7 B).
pub fn ss2i(c: u8) -> i32 {
    let c = if c.is_ascii_lowercase() { c - 32 } else { c };
    match c {
        b'.' | b'-' | b'X' => 0,
        b'H' => 1,
        b'E' => 2,
        b'C' | b'~' | b'I' => 3,
        b'S' => 4,
        b'T' => 5,
        b'G' => 6,
        b'B' => 7,
        b' ' | b'\t' | b'\n' => -1,
        _ => -2,
    }
}

/// `ss2ss`: normalise a secondary-structure letter.
pub fn ss2ss(c: u8) -> u8 {
    match c {
        b'~' | b'I' => b'C',
        b'i' => b'c',
        b'H' | b'E' | b'C' | b'S' | b'T' | b'G' | b'B' | b'h' | b'e' | b'c' | b's' | b't'
        | b'g' | b'b' | b'.' => c,
        _ => b'-',
    }
}

/// `sa2i`: solvent-accessibility letter -> code.
pub fn sa2i(c: u8) -> i32 {
    let c = if c.is_ascii_lowercase() { c - 32 } else { c };
    match c {
        b'.' | b'-' => 0,
        b'A' => 1,
        b'B' => 2,
        b'C' => 3,
        b'D' => 4,
        b'E' => 5,
        b'F' => 6,
        b' ' | b'\t' | b'\n' => -1,
        _ => -2,
    }
}

/// `cf2i`: confidence digit -> code (0 none, 1..10 for '0'..'9').
pub fn cf2i(c: u8) -> i32 {
    match c {
        b'0'..=b'9' => (c - b'0') as i32 + 1,
        _ => 0,
    }
}

/// `MatchChr`: upper-case a residue, '.' -> '-'.
pub fn match_chr(c: u8) -> u8 {
    if c.is_ascii_lowercase() {
        c - 32
    } else if c == b'.' {
        b'-'
    } else {
        c
    }
}

/// `InsertChr`: lower-case a residue, digits and '-' -> '.'.
pub fn insert_chr(c: u8) -> u8 {
    if c.is_ascii_uppercase() {
        c + 32
    } else if c.is_ascii_digit() || c == b'-' {
        b'.'
    } else {
        c
    }
}

// ---------------------------------------------------------------------------------------
// C string helpers (util-inl.h). Upstream compares `char` (signed) with `<= 32`, so bytes
// >= 128 count as white space.
// ---------------------------------------------------------------------------------------

#[inline]
pub(crate) fn is_cws(b: u8) -> bool {
    (b as i8) <= 32
}

/// `strscn`: index of the first non-white-space byte, `None` if there is none.
pub(crate) fn strscn(s: &[u8]) -> Option<usize> {
    s.iter().position(|&b| !is_cws(b))
}

/// First word (up to the first white space) of `s`.
pub(crate) fn first_word(s: &[u8]) -> &[u8] {
    let e = s.iter().position(|&b| is_cws(b)).unwrap_or(s.len());
    &s[..e]
}

pub(crate) fn to_string(b: &[u8], what: &str) -> String {
    String::from_utf8(b.to_vec())
        .unwrap_or_else(|_| panic!("{what} is not valid UTF-8: {:?}", String::from_utf8_lossy(b)))
}

/// `strmcpy`-style truncation to at most `max` bytes.
pub(crate) fn trunc(b: &[u8], max: usize) -> &[u8] {
    &b[..b.len().min(max)]
}

/// `RemoveExtension`: cut at the last '.' of the whole path.
pub fn remove_extension(path: &str) -> String {
    match path.rfind('.') {
        Some(p) => path[..p].to_string(),
        None => path.to_string(),
    }
}

/// `Pathname`: directory part including the trailing '/'.
pub fn pathname(path: &str) -> String {
    match path.rfind('/') {
        Some(p) => path[..=p].to_string(),
        None => String::new(),
    }
}

/// `ScopID`: derive class, fold and superfamily ids from a SCOP family id `a.1.2.3`.
pub(crate) fn scop_id(fam: &str) -> (String, String, String) {
    let cut = |n: usize| -> String {
        let mut cnt = 0;
        for (p, c) in fam.char_indices() {
            if c == '.' {
                cnt += 1;
                if cnt == n {
                    return fam[..p].to_string();
                }
            }
        }
        fam.to_string()
    };
    (cut(1), cut(2), cut(3))
}

/// Line iterator with `fgetline` semantics: lines end at '\n', trailing control bytes
/// (and bytes >= 128, signed `char < 32`) are chomped, content after a NUL is ignored.
pub struct Lines<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Iterator for Lines<'a> {
    type Item = &'a [u8];
    fn next(&mut self) -> Option<&'a [u8]> {
        if self.pos >= self.data.len() {
            return None;
        }
        let rest = &self.data[self.pos..];
        let first = find_nl_or_nul(rest);
        let nl = if first < rest.len() && rest[first] == 0 { first + find_byte(&rest[first..], b'\n') } else { first };
        let (raw, adv) = if nl < rest.len() { (&rest[..nl], nl + 1) } else { (rest, rest.len()) };
        self.pos += adv;
        assert!(raw.len() < LINELEN - 2, "input line longer than LINELEN ({LINELEN})");
        let raw = &raw[..first.min(raw.len())];
        let mut n = raw.len();
        while n > 0 && (raw[n - 1] as i8) < 32 {
            n -= 1;
        }
        Some(&raw[..n])
    }
}

/// Index of the first '\n' or NUL byte in `s` (`s.len()` if none), 16 bytes per step.
#[inline]
fn find_nl_or_nul(s: &[u8]) -> usize {
    use std::arch::x86_64::*;
    let mut k = 0;
    // SAFETY: SSE2 is part of the x86_64 baseline; loads stay inside `s`.
    unsafe {
        let nl = _mm_set1_epi8(b'\n' as i8);
        let z = _mm_setzero_si128();
        while k + 16 <= s.len() {
            let v = _mm_loadu_si128(s.as_ptr().add(k) as *const __m128i);
            let m = _mm_movemask_epi8(_mm_or_si128(_mm_cmpeq_epi8(v, nl), _mm_cmpeq_epi8(v, z)));
            if m != 0 {
                return k + m.trailing_zeros() as usize;
            }
            k += 16;
        }
    }
    while k < s.len() && s[k] != b'\n' && s[k] != 0 {
        k += 1;
    }
    k
}

/// Index of the first `b` in `s` (`s.len()` if none).
#[inline]
fn find_byte(s: &[u8], b: u8) -> usize {
    s.iter().position(|&c| c == b).unwrap_or(s.len())
}

pub fn lines(data: &[u8]) -> Lines<'_> {
    Lines { data, pos: 0 }
}

/// Approximate reciprocal as computed by `_mm256_rcp_ps` in the upstream AVX2 build.
#[cfg(target_arch = "x86_64")]
#[inline]
#[allow(unused_unsafe)]
fn rcp_ps(x: f32) -> f32 {
    use std::arch::x86_64::{_mm_cvtss_f32, _mm_rcp_ss, _mm_set_ss};
    // SAFETY: SSE is part of the x86_64 baseline.
    unsafe { _mm_cvtss_f32(_mm_rcp_ss(_mm_set_ss(x))) }
}

/// One 32-column block of the Filter2 pairwise comparison: (columns where either residue
/// is a gap/ANY, i.e. code > 19; columns where both are residues and differ). Counts are
/// exact, so the order of evaluation does not matter.
#[inline]
fn block_gaps_mismatches(a: &[u8], b: &[u8]) -> (i32, i32) {
    use std::arch::x86_64::*;
    const _: () = assert!(FILTER_BLOCK == 32);
    assert!(a.len() == 32 && b.len() == 32);
    // SAFETY: SSE2 is part of the x86_64 baseline; both slices hold 32 bytes.
    unsafe {
        let lim = _mm_set1_epi8((NAA - 1) as i8);
        let z = _mm_setzero_si128();
        let (mut gaps, mut mism) = (0u32, 0u32);
        for h in 0..2 {
            let va = _mm_loadu_si128(a.as_ptr().add(16 * h) as *const __m128i);
            let vb = _mm_loadu_si128(b.as_ptr().add(16 * h) as *const __m128i);
            // a > 19 (unsigned) <=> saturating a - 19 != 0
            let ok = _mm_cmpeq_epi8(_mm_or_si128(_mm_subs_epu8(va, lim), _mm_subs_epu8(vb, lim)), z);
            let eq = _mm_cmpeq_epi8(va, vb);
            let okm = _mm_movemask_epi8(ok) as u32;
            gaps += 16 - okm.count_ones();
            mism += (okm & !(_mm_movemask_epi8(eq) as u32)).count_ones();
        }
        (gaps as i32, mism as i32)
    }
}

/// `initX` row length: `(len / (VECSIZE_INT*4) + 2) * (VECSIZE_INT*4)`.
fn init_x_len(len: usize) -> usize {
    (len / FILTER_BLOCK as usize + 2) * FILTER_BLOCK as usize
}

/// The part of a hit that `MergeMasterSlave` reads: aligned ranges and the alignment
/// path. `path` lists (i, j) from the first aligned pair to the last, i.e. upstream
/// `hit.i[step], hit.j[step]` for `step = nsteps .. 1`.
#[derive(Clone, Copy, Debug)]
pub struct MergeHit<'a> {
    pub i1: i32,
    pub i2: i32,
    pub j1: i32,
    pub j2: i32,
    pub path: &'a [(i32, i32)],
}

#[derive(Clone, Debug)]
pub struct Alignment {
    /// number of match states
    pub l: usize,
    pub n_in: usize,
    pub n_filtered: i32,
    pub n_ss: i32,
    pub kss_dssp: i32,
    pub ksa_dssp: i32,
    pub kss_pred: i32,
    pub kss_conf: i32,
    pub kfirst: i32,
    pub longname: String,
    pub name: String,
    pub fam: String,
    pub file: String,
    pub n_display: i32,
    /// full header lines (without '>')
    pub sname: Vec<String>,
    /// residues, `seq[k][0]` is a placeholder byte
    pub seq: Vec<Vec<u8>>,
    /// lpos[i]: column of match state i in the input alignment
    pub lpos: Vec<i32>,
    /// keep[k]: 0 not in profile, 1 in profile unless filtered, 2 always
    pub keep: Vec<u8>,
    /// display[k]: 0 hidden, 1 shown unless filtered, 2 always
    pub display: Vec<u8>,
    pub read_comment_line: bool,
    x: Vec<u8>,
    ins: Vec<u16>,
    row_off: Vec<usize>,
    wg: Vec<f32>,
    nres: Option<Vec<i32>>,
    first: Option<Vec<i32>>,
    last: Option<Vec<i32>>,
    ksort: Option<Vec<i32>>,
    maxseq: usize,
    maxres: usize,
}

impl Alignment {
    pub fn empty(par: &Parameters) -> Self {
        Alignment {
            l: 0,
            n_in: 0,
            n_filtered: 0,
            n_ss: 0,
            kss_dssp: -1,
            ksa_dssp: -1,
            kss_pred: -1,
            kss_conf: -1,
            kfirst: -1,
            longname: String::new(),
            name: String::new(),
            fam: String::new(),
            file: String::new(),
            n_display: 0,
            sname: Vec::new(),
            seq: Vec::new(),
            lpos: Vec::new(),
            keep: Vec::new(),
            display: Vec::new(),
            read_comment_line: false,
            x: Vec::new(),
            ins: Vec::new(),
            row_off: Vec::new(),
            wg: Vec::new(),
            nres: None,
            first: None,
            last: None,
            ksort: None,
            maxseq: par.maxseq as usize,
            maxres: par.maxres as usize,
        }
    }

    /// Append storage for one X / I row of `initX(len)` bytes (X filled with GAP).
    fn push_row(&mut self, len: usize) {
        let n = init_x_len(len);
        self.row_off.push(self.x.len());
        self.x.resize(self.x.len() + n, GAP);
        self.ins.resize(self.ins.len() + n, 0);
    }

    #[inline]
    fn xr(&self, k: usize) -> &[u8] {
        let o = self.row_off[k];
        let e = if k + 1 < self.row_off.len() { self.row_off[k + 1] } else { self.x.len() };
        &self.x[o..e]
    }

    /// Residue code of sequence k at match state i.
    #[inline]
    pub fn x_at(&self, k: usize, i: usize) -> u8 {
        self.x[self.row_off[k] + i]
    }

    #[inline]
    fn set_x(&mut self, k: usize, i: usize, v: u8) {
        let o = self.row_off[k];
        self.x[o + i] = v;
    }

    /// Number of inserted residues after match state i in sequence k.
    #[inline]
    pub fn ins_at(&self, k: usize, i: usize) -> u16 {
        self.ins[self.row_off[k] + i]
    }

    #[inline]
    fn set_ins(&mut self, k: usize, i: usize, v: u16) {
        let o = self.row_off[k];
        self.ins[o + i] = v;
    }

    /// Port of `Alignment::Read`: parse an A3M/A2M/FASTA alignment (leading blank lines
    /// skipped like `ReadQueryFile` / `getTemplateHMM` do). `infile` sets `file`
    /// (`RemoveExtension`) and appears in messages.
    pub fn read(text: &[u8], infile: &str, par: &Parameters) -> Alignment {
        let mut a = Alignment::empty(par);
        let maxcol = par.maxcol as usize;
        let nseqdis = par.nseqdis;
        a.file = remove_extension(infile);
        let mut name_b: Vec<u8> = Vec::new();
        let mut longname_b: Vec<u8> = Vec::new();
        let mut cur: Vec<u8> = vec![b' '];
        let mut l: usize = 1;
        let mut k: i32 = -1;
        let mut skip = false;
        let mut it = lines(text).skip_while(|ln| strscn(ln).is_none()).peekable();
        assert!(it.peek().is_some(), "{infile}: no sequences found");

        for line in it {
            if line.first() == Some(&b'>') {
                if k >= a.maxseq as i32 - 1 {
                    eprintln!("WARNING: maximum number {} of sequences exceeded in file {infile}", a.maxseq);
                    break;
                }
                if k >= 0 {
                    assert!(cur.len() > 1, "{infile}: sequence {} contains no residues", a.sname[k as usize]);
                    assert_eq!(a.seq.len(), k as usize);
                    a.push_row(cur.len() + 2);
                    a.seq.push(cur.clone());
                }
                skip = false;
                k += 1;
                let ku = k as usize;
                let cur_name: Vec<u8> = match strscn(&line[1..]) {
                    None => format!("no_name_{k}").into_bytes(),
                    Some(p) => {
                        let s = &line[1 + p..];
                        if s[0] == b'@' {
                            let q = strscn(&s[1..])
                                .unwrap_or_else(|| panic!("{infile}: empty sequence name after '@'"));
                            s[1 + q..].to_vec()
                        } else {
                            s.to_vec()
                        }
                    }
                };
                l = 1;
                cur.truncate(1);
                // (display, keep) of the new sequence; None = skip it
                let class: Option<(u8, u8)> = if line.starts_with(b">ss_dssp") {
                    if a.kss_dssp < 0 {
                        a.kss_dssp = k;
                        a.n_ss += 1;
                        Some((2, 0))
                    } else {
                        None
                    }
                } else if line.starts_with(b">sa_dssp") {
                    if a.ksa_dssp < 0 {
                        a.ksa_dssp = k;
                        a.n_ss += 1;
                        Some((2, 0))
                    } else {
                        None
                    }
                } else if line.starts_with(b">ss_pred") {
                    if a.kss_pred < 0 {
                        a.kss_pred = k;
                        a.n_ss += 1;
                        Some((2, 0))
                    } else {
                        None
                    }
                } else if line.starts_with(b">ss_conf") {
                    if a.kss_conf < 0 {
                        a.kss_conf = k;
                        a.n_ss += 1;
                        Some((2, 0))
                    } else {
                        None
                    }
                } else if line.starts_with(b">ss_") || line.starts_with(b">sa_") {
                    a.n_ss += 1;
                    Some((2, 0))
                } else if line.starts_with(b">aa_") {
                    None
                } else if a.kfirst < 0 {
                    let word = trunc(first_word(line), NAMELEN);
                    a.kfirst = k;
                    if word.windows(10).any(|w| w == b"_consensus") {
                        Some((2, 0))
                    } else {
                        Some((2, 2))
                    }
                } else if !par.mark {
                    Some((1, 1))
                } else if line.get(1) == Some(&b'@') && a.n_display - a.n_ss < nseqdis {
                    Some((2, 2))
                } else {
                    Some((1, 1))
                };
                match class {
                    None => {
                        skip = true;
                        k -= 1;
                        continue;
                    }
                    Some((d, kp)) => {
                        a.display.resize(ku + 1, 0);
                        a.keep.resize(ku + 1, 0);
                        a.display[ku] = d;
                        a.keep[ku] = kp;
                        if d != 0 {
                            a.n_display += 1;
                        }
                        a.sname.truncate(ku);
                        a.sname.push(to_string(&cur_name, "sequence name"));
                    }
                }
            } else if line.first() == Some(&b'#') {
                if !name_b.is_empty() {
                    continue;
                }
                let p = strscn(&line[1..]).map(|p| p + 1).unwrap_or(line.len());
                longname_b = trunc(&line[p..], DESCLEN - 1).to_vec();
                name_b = trunc(first_word(&line[p..]), NAMELEN - 1).to_vec();
                a.read_comment_line = true;
            } else if !skip {
                if k == -1 {
                    eprintln!("WARNING: no sequence name preceding line in {infile}");
                    continue;
                }
                let ku = k as usize;
                let accept = |c: u8, cur: &mut Vec<u8>, l: &mut usize| {
                    cur.push(c);
                    *l += 1;
                };
                for &c in line {
                    if l >= maxcol - 1 {
                        break;
                    }
                    if a.keep[ku] != 0 || k == a.kfirst {
                        if aa2i(c) >= 0 {
                            accept(c, &mut cur, &mut l);
                        }
                    } else if k == a.kss_dssp {
                        if (0..=7).contains(&ss2i(c)) {
                            accept(ss2ss(c), &mut cur, &mut l);
                        }
                    } else if k == a.ksa_dssp {
                        if sa2i(c) >= 0 {
                            accept(c, &mut cur, &mut l);
                        }
                    } else if k == a.kss_pred {
                        if (0..=3).contains(&ss2i(c)) {
                            accept(ss2ss(c), &mut cur, &mut l);
                        }
                    } else if k == a.kss_conf {
                        if c == b'-' || c == b'.' || c.is_ascii_digit() {
                            accept(c, &mut cur, &mut l);
                        }
                    } else if a.display[ku] != 0
                        && (c == b'-' || c == b'.' || c.is_ascii_digit() || c == b'A' || c == b'B')
                    {
                        accept(c, &mut cur, &mut l);
                    }
                }
                if l >= maxcol - 1 {
                    eprintln!("WARNING: maximum number of residues {} exceeded in sequence {}", maxcol - 2, a.sname[ku]);
                    l = maxcol - 1;
                    cur.truncate(l);
                    skip = true;
                }
            }
        }
        assert!(k >= 0, "{infile}: no sequences found");
        a.push_row(cur.len() + 2);
        a.seq.truncate(k as usize);
        a.seq.push(cur);
        a.n_in = (k + 1) as usize;
        a.wg = vec![0.0; a.n_in];
        let kf = a.kfirst;
        assert!(
            kf >= 0 && (a.n_in as i32 - a.n_ss - (a.keep[kf as usize] == 0) as i32) != 0,
            "MSA file {infile} contains no master sequence"
        );

        if name_b.is_empty() {
            let s0 = a.sname[kf as usize].as_bytes();
            longname_b = trunc(s0, DESCLEN - 1).to_vec();
            let nm = trunc(s0, NAMELEN - 1);
            let w = first_word(nm);
            name_b = w.to_vec();
            // strcut: pointer to the next word, NULL if none
            let rest = &nm[w.len()..];
            let second = strscn(rest).map(|p| &rest[p..]);
            match second {
                Some(p)
                    if p[0].is_ascii_lowercase()
                        && p.get(1) == Some(&b'.')
                        && p.get(2).is_some_and(|c| c.is_ascii_digit()) =>
                {
                    name_b.make_ascii_lowercase();
                    a.fam = to_string(first_word(p), "family id");
                }
                _ => {
                    if name_b.len() >= 4
                        && name_b[0] == b'P'
                        && name_b[1] == b'F'
                        && name_b[2].is_ascii_digit()
                        && name_b[3].is_ascii_digit()
                    {
                        a.fam = to_string(&name_b, "family id");
                    }
                }
            }
        }
        a.name = to_string(&name_b, "alignment name");
        a.longname = to_string(&longname_b, "alignment name");
        a
    }

    /// Port of `Alignment::GetSeqsFromHMM`: display sequences of an HHM as an alignment.
    pub fn from_hmm(q: &Hmm, par: &Parameters) -> Alignment {
        let mut a = Alignment::empty(par);
        for qk in 0..q.n_seqs as usize {
            if qk as i32 == q.ncons {
                continue;
            }
            let k = a.seq.len() as i32;
            a.push_row(q.seq[qk].len() + 1);
            a.seq.push(q.seq[qk].clone());
            let qk = qk as i32;
            let (d, kp) = if qk == q.nss_dssp {
                a.kss_dssp = k;
                a.n_ss += 1;
                (2, 0)
            } else if qk == q.nsa_dssp {
                a.ksa_dssp = k;
                a.n_ss += 1;
                (2, 0)
            } else if qk == q.nss_pred {
                a.kss_pred = k;
                a.n_ss += 1;
                (2, 0)
            } else if qk == q.nss_conf {
                a.kss_conf = k;
                a.n_ss += 1;
                (2, 0)
            } else if a.kfirst < 0 {
                a.kfirst = k;
                (2, 2)
            } else {
                (1, 1)
            };
            a.display.push(d);
            a.keep.push(kp);
            a.n_display += 1;
            a.sname.push(q.sname[qk as usize].clone());
        }
        a.n_in = a.seq.len();
        a.wg = vec![0.0; a.n_in];
        a.longname = q.longname.clone();
        a.name = trunc(q.name.as_bytes(), NAMELEN - 1).iter().map(|&b| b as char).collect();
        a.fam = q.fam.clone();
        a
    }

    /// Port of `Alignment::Compress`: assign match states (`m` = par.M / par.M_template),
    /// fill X and I, strip insert columns from `seq` where upstream does.
    pub fn compress(&mut self, infile: &str, m: i32) {
        for k in 0..self.n_in {
            self.set_x(k, 0, ANY);
            self.set_ins(k, 0, 0);
        }
        let kf = self.kfirst as usize;
        let mut m = m;
        if m == 1 {
            let s = &self.seq[kf];
            let match_states = s[1..].iter().filter(|&&c| c.is_ascii_uppercase() || c == b'-').count();
            if match_states < 6 && self.n_in as i32 - self.n_ss <= 1 {
                m = 3;
            }
        }
        match m {
            2 => panic!("{infile}: match-state assignment '-M <gap%>' is not supported"),
            3 => self.compress_first(infile),
            _ => self.compress_a3m(infile),
        }
        assert!(self.l != 0, "no match states found in {infile}");
    }

    fn endgaps(&mut self) {
        let l = self.l;
        for k in 0..self.n_in {
            if self.keep[k] == 0 {
                continue;
            }
            let mut i = 1;
            while i <= l && self.x_at(k, i) == GAP {
                self.set_x(k, i, ENDGAP);
                i += 1;
            }
            let mut i = l;
            while i >= 1 && self.x_at(k, i) == GAP {
                self.set_x(k, i, ENDGAP);
                i -= 1;
            }
        }
    }

    /// `Compress` case 1: A2M/A3M (upper case = match, lower case = insert).
    fn compress_a3m(&mut self, infile: &str) {
        for s in self.seq.iter_mut() {
            s.retain(|&c| c != b'.');
        }
        let maxl = self.maxres - 2;
        let mut big_l = maxl;
        let mut unequal: usize = 0;
        for k in 0..self.n_in {
            let ki = k as i32;
            let o = self.row_off[k];
            let s = &self.seq[k];
            let mut i = 1usize;
            if self.keep[k] != 0 {
                for &c in &s[1..] {
                    if c.is_ascii_lowercase() {
                        self.ins[o + i - 1] = self.ins[o + i - 1].wrapping_add(1);
                    } else if c != b'.' {
                        self.x[o + i] = aa2i(c) as u8;
                        self.ins[o + i] = 0;
                        i += 1;
                    }
                }
            } else if ki == self.kss_dssp || ki == self.kss_pred {
                for &c in &s[1..] {
                    if c != b'.' && !c.is_ascii_lowercase() {
                        self.x[o + i] = ss2i(c) as u8;
                        i += 1;
                    }
                }
            } else if ki == self.ksa_dssp {
                for &c in &s[1..] {
                    if c != b'.' && !c.is_ascii_lowercase() {
                        self.x[o + i] = sa2i(c) as u8;
                        i += 1;
                    }
                }
            } else if ki == self.kss_conf {
                for &c in &s[1..] {
                    if c != b'.' {
                        self.x[o + i] = cf2i(c) as u8;
                        i += 1;
                    }
                }
            } else if ki == self.kfirst {
                for &c in &s[1..] {
                    if c != b'.' {
                        self.x[o + i] = aa2i(c) as u8;
                        self.ins[o + i] = 0;
                        i += 1;
                    }
                }
            } else {
                continue;
            }
            i -= 1;
            if big_l != i && big_l != maxl && unequal == 0 {
                unequal = k;
            }
            big_l = big_l.min(i);
        }
        assert!(
            unequal == 0,
            "sequences in {infile} do not all have the same number of columns, e.g. first sequence and sequence {}",
            self.sname[unequal]
        );
        self.l = big_l;
        self.endgaps();
        self.lpos = (0..=big_l as i32).collect();
        assert!(big_l > 0, "alignment in {infile} contains no match states");
        if big_l == maxl {
            eprintln!("WARNING: number of match columns too large. Only first {big_l} match columns will be kept!");
        }
    }

    /// `Compress` case 3: match states = residues of the first sequence.
    fn compress_first(&mut self, infile: &str) {
        let len = self.seq[0].len() - 1;
        for k in 1..self.n_in {
            assert!(
                self.seq[k].len() - 1 == len,
                "sequences in {infile} do not all have the same number of columns, e.g. first sequence and sequence {}",
                self.sname[k]
            );
        }
        let kf = self.kfirst as usize;
        let match_state: Vec<bool> = (0..=len).map(|l| l > 0 && self.seq[kf][l].is_ascii_alphabetic()).collect();
        let old: Vec<Vec<u8>> = self.seq.iter_mut().map(|s| std::mem::replace(s, vec![b'-'])).collect();
        self.lpos = vec![0];
        let mut i = 0usize;
        for l in 1..=len {
            if match_state[l] {
                if i >= self.maxres - 2 {
                    eprintln!("WARNING: number of match columns too large. Only first {i} match columns will be kept!");
                    break;
                }
                i += 1;
                self.lpos.push(l as i32);
                for k in 0..self.n_in {
                    let c = old[k][l];
                    let ki = k as i32;
                    if self.keep[k] != 0 {
                        self.seq[k].push(match_chr(c));
                        self.set_x(k, i, aa2i(c) as u8);
                        self.set_ins(k, i, 0);
                    } else if ki == self.kss_dssp || ki == self.kss_pred {
                        self.seq[k].push(match_chr(c));
                        self.set_x(k, i, ss2i(c) as u8);
                    } else if ki == self.ksa_dssp {
                        self.seq[k].push(match_chr(c));
                        self.set_x(k, i, sa2i(c) as u8);
                    } else if ki == self.kss_conf {
                        self.seq[k].push(c);
                        self.set_x(k, i, cf2i(c) as u8);
                    }
                }
            } else {
                for k in 0..self.n_in {
                    let c = old[k][l];
                    if self.keep[k] != 0 && aa2i(c) < GAP as i32 {
                        let v = self.ins_at(k, i).wrapping_add(1);
                        self.set_ins(k, i, v);
                        self.seq[k].push(insert_chr(c));
                    }
                }
            }
        }
        self.l = i;
        self.endgaps();
    }

    /// Port of `Alignment::Shrink`: drop sequences that are neither kept nor special.
    pub fn shrink(&mut self) {
        let mut nx = Vec::new();
        let mut ni = Vec::new();
        let mut noff = Vec::new();
        let (mut sname, mut seq, mut keep, mut display, mut wg) = (vec![], vec![], vec![], vec![], vec![]);
        let (mut kd, mut ka, mut kp, mut kc, mut kf) = (-1, -1, -1, -1, -1);
        for k in 0..self.n_in {
            let ki = k as i32;
            let special = ki == self.kss_dssp
                || ki == self.ksa_dssp
                || ki == self.kss_pred
                || ki == self.kss_conf
                || ki == self.kfirst;
            if self.keep[k] == 0 && !special {
                continue;
            }
            let nk = seq.len() as i32;
            if ki == self.kss_dssp {
                kd = nk;
            } else if ki == self.ksa_dssp {
                ka = nk;
            } else if ki == self.kss_pred {
                kp = nk;
            } else if ki == self.kss_conf {
                kc = nk;
            } else if ki == self.kfirst {
                kf = nk;
            }
            let row = self.xr(k);
            let o = self.row_off[k];
            noff.push(nx.len());
            nx.extend_from_slice(row);
            ni.extend_from_slice(&self.ins[o..o + row.len()]);
            sname.push(std::mem::take(&mut self.sname[k]));
            seq.push(std::mem::take(&mut self.seq[k]));
            keep.push(self.keep[k]);
            display.push(self.display[k]);
            wg.push(self.wg[k]);
        }
        self.x = nx;
        self.ins = ni;
        self.row_off = noff;
        self.n_in = seq.len();
        self.sname = sname;
        self.seq = seq;
        self.keep = keep;
        self.display = display;
        self.wg = wg;
        self.kss_dssp = kd;
        self.ksa_dssp = ka;
        self.kss_pred = kp;
        self.kss_conf = kc;
        self.kfirst = kf;
        self.ksort = None;
        self.first = None;
        self.last = None;
        self.nres = None;
    }

    /// Port of `Alignment::FilterForDisplay`: choose the `n` most diverse sequences
    /// for display. Returns the new `n_display`.
    #[allow(clippy::too_many_arguments)]
    pub fn filter_for_display(
        &mut self,
        max_seqid: i32,
        mark: bool,
        s: &[[f32; 20]; 20],
        coverage: i32,
        qid: i32,
        qsc: f32,
        n: i32,
    ) -> i32 {
        if mark {
            return self.n_display;
        }
        self.n_display = 0;
        for kss in [self.kss_dssp, self.ksa_dssp, self.kss_pred, self.kss_conf] {
            if kss >= 0 {
                self.display[kss as usize] = 0;
            }
        }
        let mut dummy = self.display.clone();
        let mut seqid = 10.min(max_seqid);
        while self.n_display < n && seqid <= max_seqid {
            dummy.copy_from_slice(&self.display);
            self.n_display = self.filter2(&mut dummy, coverage, qid, qsc, 20, seqid, 0, s);
            seqid += 1;
        }
        if self.n_display > n {
            dummy.copy_from_slice(&self.display);
            seqid -= 2;
            self.n_display = self.filter2(&mut dummy, coverage, qid, qsc, 20, seqid, 0, s);
        }
        self.display.copy_from_slice(&dummy);
        for kss in [self.kss_dssp, self.ksa_dssp, self.kss_pred, self.kss_conf] {
            if kss >= 0 {
                self.display[kss as usize] = 1;
                self.n_display += 1;
            }
        }
        self.n_display
    }

    /// Port of `Alignment::Filter` (`Filter2` on `keep`). Returns the number of kept sequences.
    #[allow(clippy::too_many_arguments)]
    pub fn filter(
        &mut self,
        max_seqid: i32,
        s: &[[f32; 20]; 20],
        coverage: i32,
        qid: i32,
        qsc: f32,
        ndiff: i32,
    ) -> i32 {
        let mut keep = std::mem::take(&mut self.keep);
        let n = self.filter2(&mut keep, coverage, qid, qsc, 20, max_seqid, ndiff, s);
        self.keep = keep;
        n
    }

    /// Port of `Alignment::Filter2`: coverage / qid / qsc criteria plus the
    /// position-dependent maximum-pairwise-identity filter (Ndiff).
    #[allow(clippy::too_many_arguments)]
    fn filter2(
        &mut self,
        keep: &mut [u8],
        coverage: i32,
        qid: i32,
        qsc: f32,
        mut seqid1: i32,
        seqid2: i32,
        mut ndiff: i32,
        s: &[[f32; 20]; 20],
    ) -> i32 {
        const WFIL: i32 = 25;
        let n_in = self.n_in;
        let big_l = self.l as i32;
        let lu = self.l;
        let kf = self.kfirst as usize;
        let mut inn = vec![0u8; n_in];
        let mut inkk = vec![0u8; n_in];
        let mut nmax = vec![0i32; lu + 2];
        let mut idmaxwin = vec![0i32; lu + 2];
        let mut seqid_prev = vec![-1i32; n_in];
        let mut ncnt = vec![0i32; lu + 2];
        let mut diff_nmax = ndiff;
        let mut seqid_step = 0i32;
        let qdiff_max_frac = (0.9999f64 - 0.01 * qid as f64) as f32;

        let mut n = 0i32;
        for k in 0..n_in {
            if keep[k] == 2 {
                inn[k] = 2;
                n += 1;
            }
        }
        if self.first.is_none() {
            let mut first = vec![0i32; n_in];
            let mut last = vec![0i32; n_in];
            for k in 0..n_in {
                let x = self.xr(k);
                let mut i = 1;
                while i <= lu && x[i] >= NAA as u8 {
                    i += 1;
                }
                first[k] = i as i32;
                let mut i = lu;
                while i >= 1 && x[i] >= NAA as u8 {
                    i -= 1;
                }
                last[k] = i as i32;
            }
            self.first = Some(first);
            self.last = Some(last);
        }
        // upstream tests `sizeof(nres) < N_in*sizeof(int)` (pointer size 8): recompute for N_in > 2
        if self.nres.is_none() || n_in > 2 {
            let first = self.first.as_ref().unwrap();
            let last = self.last.as_ref().unwrap();
            let mut nres = vec![0i32; n_in];
            for k in 0..n_in {
                let x = self.xr(k);
                let mut nr = 0;
                let mut i = first[k];
                while i <= last[k] {
                    if x[i as usize] < NAA as u8 {
                        nr += 1;
                    }
                    i += 1;
                }
                nres[k] = nr;
                if nr == 0 {
                    keep[k] = 0;
                }
            }
            self.nres = Some(nres);
        }
        if self.ksort.is_none() {
            let mut ks: Vec<i32> = (0..n_in as i32).collect();
            qsort_int(self.nres.as_ref().unwrap(), &mut ks, kf as i32 + 1, n_in as i32 - 1, -1);
            self.ksort = Some(ks);
        }
        let first = self.first.as_ref().unwrap();
        let last = self.last.as_ref().unwrap();
        let nres = self.nres.as_ref().unwrap();
        let ksort = self.ksort.as_ref().unwrap();
        for kk in 0..n_in {
            inkk[kk] = inn[ksort[kk] as usize];
        }
        for i in 1..=big_l {
            ncnt[i as usize] = if i >= first[kf] && i <= last[kf] { 1 } else { 0 };
            nmax[i as usize] = 0;
            idmaxwin[i as usize] = -1;
        }
        if ndiff <= 0 || ndiff >= n_in as i32 {
            seqid1 = seqid2;
            ndiff = n_in as i32;
            diff_nmax = ndiff;
        }

        // coverage, score-per-column and identity with the query
        for k in 0..n_in {
            if keep[k] == 0 || keep[k] == 2 {
                continue;
            }
            if 100 * nres[k] < coverage * big_l {
                keep[k] = 0;
                continue;
            }
            let x = self.xr(k);
            let xq = self.xr(kf);
            if qsc > -10.0 {
                let mut qsc_sum = 0.0f32;
                let qsc_min = qsc * nres[k] as f32;
                let (mut gapq, mut gapk) = (0, 0);
                for i in first[k]..=last[k] {
                    let i = i as usize;
                    if x[i] < 20 {
                        gapk = 0;
                        if xq[i] < 20 {
                            gapq = 0;
                            qsc_sum += s[xq[i] as usize][x[i] as usize];
                        } else if xq[i] == ANY {
                            continue;
                        } else {
                            gapq += 1;
                            qsc_sum -= if gapq > 1 { PLTY_GAPEXTD } else { PLTY_GAPOPEN };
                        }
                    } else if x[i] == ANY {
                        continue;
                    } else if xq[i] < 20 {
                        gapq = 0;
                        gapk += 1;
                        qsc_sum -= if gapk > 1 { PLTY_GAPEXTD } else { PLTY_GAPOPEN };
                    }
                }
                if qsc_sum < qsc_min {
                    keep[k] = 0;
                    continue;
                }
            }
            if (qdiff_max_frac as f64) < 0.999 {
                let qdiff_max = ((qdiff_max_frac * nres[k] as f32) as f64 + 0.9999) as i32;
                let mut diff = 0;
                for i in first[k]..=last[k] {
                    let i = i as usize;
                    if x[i] < 20 && x[i] != xq[i] {
                        diff += 1;
                        if diff >= qdiff_max {
                            break;
                        }
                    }
                }
                if diff >= qdiff_max {
                    keep[k] = 0;
                    continue;
                }
            }
        }

        let nn = keep.iter().filter(|&&v| v > 0).count() as i32;
        if nn == 0 {
            match (0..n_in).find(|&k| self.display[k] != 2) {
                Some(k) => {
                    keep[k] = 1;
                    eprintln!("WARNING: filtering removed all sequences in alignment {}. Inserting back first sequence.", self.name);
                }
                None => {
                    assert!(self.display[kf] == 2, "the alignment {} does not contain any sequences", self.name);
                    eprintln!("WARNING: alignment {} contains no sequence except consensus sequence.", self.name);
                }
            }
        }
        if seqid1 > seqid2 {
            return nn;
        }

        let mut seqid = seqid1;
        while seqid <= seqid2 {
            let mut stop = true;
            let diff_nmax_prev = diff_nmax;
            diff_nmax = 0;
            for i in 1..=big_l {
                let mut max = 0;
                let jlo = 1.max((big_l - 2 * WFIL + 1).min(i - WFIL));
                let jhi = big_l.min((2 * WFIL).max(i + WFIL));
                for j in jlo..=jhi {
                    if ncnt[j as usize] > max {
                        max = ncnt[j as usize];
                    }
                }
                let iu = i as usize;
                if nmax[iu] < max {
                    nmax[iu] = max;
                }
                if nmax[iu] < ndiff {
                    stop = false;
                    idmaxwin[iu] = seqid;
                    if diff_nmax < ndiff - nmax[iu] {
                        diff_nmax = ndiff - nmax[iu];
                    }
                }
            }
            if stop {
                break;
            }

            for kk in 0..n_in {
                if inkk[kk] != 0 {
                    continue;
                }
                let k = ksort[kk] as usize;
                if keep[k] == 0 {
                    continue;
                }
                if keep[k] == 2 {
                    inkk[kk] = 2;
                    continue;
                }
                if seqid >= 100 {
                    inn[k] = 1;
                    inkk[kk] = 1;
                    n += 1;
                    continue;
                }
                let mut seqidk = seqid1 as f32;
                for i in first[k]..=last[k] {
                    if idmaxwin[i as usize] as f32 > seqidk {
                        seqidk = idmaxwin[i as usize] as f32;
                    }
                }
                if seqid == seqid_prev[k] {
                    continue;
                }
                seqid_prev[k] = seqid;
                let diff_min_frac = (0.9999f64 - 0.01f64 * seqidk as f64) as f32;
                let xk = self.xr(k);
                let mut rejected = false;
                for jj in 0..kk {
                    if inkk[jj] == 0 {
                        continue;
                    }
                    let j = ksort[jj] as usize;
                    let xj = self.xr(j);
                    let first_kj = first[k].max(first[j]);
                    let last_kj = last[k].min(last[j]);
                    let mut cov_kj = last_kj - first_kj + 1;
                    let diff_suff =
                        ((diff_min_frac * nres[k].min(cov_kj) as f32) as f64 + 0.999) as i32;
                    let mut diff = 0i32;
                    let fs = first_kj / FILTER_BLOCK;
                    let ls = last_kj / FILTER_BLOCK + 1;
                    cov_kj += (fs * FILTER_BLOCK - first_kj).abs()
                        + (ls * FILTER_BLOCK - (last_kj + 1)).abs();
                    let mut blk = fs;
                    while blk < ls && diff < diff_suff {
                        let p0 = (blk * FILTER_BLOCK) as usize;
                        let (gaps, mism) = block_gaps_mismatches(&xk[p0..p0 + 32], &xj[p0..p0 + 32]);
                        cov_kj -= gaps;
                        diff += mism;
                        blk += 1;
                    }
                    if diff < diff_suff && (diff as f32) < diff_min_frac * cov_kj as f32 {
                        rejected = true;
                        break;
                    }
                }
                if !rejected {
                    inn[k] = 1;
                    inkk[kk] = 1;
                    n += 1;
                    for i in first[k]..=last[k] {
                        ncnt[i as usize] += 1;
                    }
                }
            }
            seqid_step = 1.max(5.min(diff_nmax / (diff_nmax_prev - diff_nmax + 1) * seqid_step / 2));
            seqid += seqid_step;
        }
        keep.copy_from_slice(&inn);
        n
    }

    /// Port of `Alignment::FrequenciesAndTransitions`: sequence weights, amino-acid
    /// frequencies `f`, log2 transition probabilities `tr`, Neff, consensus and display
    /// sequences of `q`. `maxseqdis` is the capacity of `q`'s display arrays
    /// (MAXSEQDIS for hhsearch/hhblits, `-seq` for hhmake).
    pub fn frequencies_and_transitions(
        &mut self,
        q: &mut Hmm,
        use_global_weights: bool,
        par: &Parameters,
        maxseqdis: usize,
        pb: &[f32; 20],
        sim: &[[f32; 20]; 20],
    ) {
        self.frequencies_and_transitions_impl(q, use_global_weights, par, maxseqdis, false, pb, sim);
    }

    /// Template variant: caps stored display sequences at `maxseqdis` while still populating
    /// `kfirst` and all secondary-structure tracks regardless of their position.
    pub(crate) fn frequencies_and_transitions_template(
        &mut self,
        q: &mut Hmm,
        use_global_weights: bool,
        par: &Parameters,
        maxseqdis: usize,
        pb: &[f32; 20],
        sim: &[[f32; 20]; 20],
    ) {
        self.frequencies_and_transitions_impl(q, use_global_weights, par, maxseqdis, true, pb, sim);
    }

    fn frequencies_and_transitions_impl(
        &mut self,
        q: &mut Hmm,
        use_global_weights: bool,
        par: &Parameters,
        maxseqdis: usize,
        template_cap: bool,
        pb: &[f32; 20],
        sim: &[[f32; 20]; 20],
    ) {
        let big_l = self.l;
        let n_in = self.n_in;
        q.resize(big_l);
        let keep = std::mem::take(&mut self.keep);
        if self.n_filtered > 1 {
            let nres = self.nres.as_ref().expect("FrequenciesAndTransitions before Filter (nres missing)");
            self.wg.resize(n_in, 0.0);
            for w in self.wg.iter_mut() {
                *w = 1e-6;
            }
            let mut ni = [0i32; NAA3];
            for i in 1..=big_l {
                ni[..20].fill(0);
                for k in 0..n_in {
                    if keep[k] != 0 {
                        ni[self.x_at(k, i) as usize] += 1;
                    }
                }
                let mut naa = ni[..20].iter().filter(|&&v| v != 0).count() as i32;
                if naa == 0 {
                    naa = 1;
                }
                for k in 0..n_in {
                    let a = self.x_at(k, i);
                    if keep[k] != 0 && a < 20 {
                        let den = ((ni[a as usize] * naa) as f64 * (nres[k] as f64 + 30.0)) as f32;
                        self.wg[k] = (self.wg[k] as f64 + 1.0 / den as f64) as f32;
                    }
                }
            }
            normalize_to_1(&mut self.wg[..n_in], None);
            for k in 0..n_in {
                self.set_x(k, 0, ENDGAP);
                self.set_x(k, big_l + 1, ENDGAP);
            }
            self.m_state(q, use_global_weights, &keep, pb);
            self.i_state(q, &keep);
            self.d_state(q, &keep);
        } else {
            let k = (0..n_in).find(|&k| keep[k] != 0).expect("no sequence left in alignment");
            self.set_x(k, 0, ANY);
            self.set_x(k, big_l + 1, ANY);
            q.neff_hmm = 1.0;
            for i in 0..=big_l + 1 {
                q.neff_m[i] = 1.0;
                q.neff_i[i] = 0.0;
                q.neff_d[i] = 0.0;
                let a = self.x_at(k, i);
                if a < ANY {
                    q.f[i] = [0.0; 20];
                    q.f[i][a as usize] = 1.0;
                } else {
                    q.f[i] = *pb;
                }
                q.tr[i] = [0.0, -100000.0, -100000.0, -100000.0, -100000.0, -100000.0, -100000.0];
            }
            q.tr[0][I2M] = 0.0;
            q.tr[big_l][I2M] = 0.0;
            q.tr[0][D2M] = 0.0;
            q.neff_m[0] = 99.999;
            q.neff_i[0] = 99.999;
            q.neff_d[0] = 99.999;
        }
        self.keep = keep;

        q.n_in = n_in as i32;
        q.n_filtered = self.n_filtered;
        for i in 1..=big_l {
            q.lpos[i] = self.lpos[i];
        }
        if q.name.is_empty() {
            q.name = self.name.clone();
        }
        if q.longname.is_empty() {
            q.longname = self.longname.clone();
        }
        if q.fam.is_empty() {
            q.fam = self.fam.clone();
        }
        let (cl, fold, sfam) = scop_id(&q.fam);
        q.cl = cl;
        q.fold = fold;
        q.sfam = sfam;
        q.file = self.file.clone();

        // display sequences: reserved slots first
        q.nss_dssp = -1;
        q.nsa_dssp = -1;
        q.nss_pred = -1;
        q.nss_conf = -1;
        q.nfirst = -1;
        let mut n = 0i32;
        let mut reserve = |kss: i32, slot: &mut i32| {
            if kss >= 0 {
                *slot = n;
                n += 1;
            }
        };
        reserve(self.kss_dssp, &mut q.nss_dssp);
        reserve(self.ksa_dssp, &mut q.nsa_dssp);
        reserve(self.kss_pred, &mut q.nss_pred);
        reserve(self.kss_conf, &mut q.nss_conf);
        q.sname = vec![String::new(); n as usize];
        q.seq = vec![Vec::new(); n as usize];
        if par.showcons || par.cons {
            let mut cons_seq = vec![b'-'; big_l + 1];
            let mut first_seq = vec![b'-'; big_l + 1];
            for i in 1..=big_l {
                let mut maxw = 0.0f32;
                let mut maxa = ANY as usize;
                for a in 0..20 {
                    if q.f[i][a] - pb[a] > maxw {
                        maxw = q.f[i][a] - pb[a];
                        maxa = a;
                    }
                }
                if par.showcons {
                    maxw = 0.0;
                    if maxa < NAA {
                        for b in 0..20 {
                            maxw += q.f[i][b] * sim[maxa][b] * sim[maxa][b];
                        }
                        maxw *= q.neff_m[i] / (q.neff_hmm + 1.0);
                    }
                    let c = i2aa(maxa as u8);
                    cons_seq[i] = if maxw as f64 > 0.6 {
                        c.to_ascii_uppercase()
                    } else if maxw as f64 > 0.4 {
                        c.to_ascii_lowercase()
                    } else {
                        b'x'
                    };
                }
                first_seq[i] = i2aa(maxa as u8).to_ascii_uppercase();
            }
            if par.showcons {
                q.ncons = n;
                n += 1;
                q.sname.push("Consensus".to_string());
                q.seq.push(cons_seq);
            }
            if par.cons {
                q.nfirst = n;
                n += 1;
                self.kfirst = -1;
                q.sname.push(format!("{}_consensus", self.name));
                q.seq.push(first_seq);
            }
        }
        let mut ss_rem = (self.kss_dssp >= 0) as u8
            + (self.ksa_dssp >= 0) as u8
            + (self.kss_pred >= 0) as u8
            + (self.kss_conf >= 0) as u8;
        for k in 0..n_in {
            if self.display[k] == 0 {
                continue;
            }
            let ki = k as i32;
            let is_ss = ki == self.kss_dssp
                || ki == self.ksa_dssp
                || ki == self.kss_pred
                || ki == self.kss_conf;
            if !template_cap {
                if n as usize >= maxseqdis {
                    if par.mark {
                        eprintln!("WARNING: maximum number {maxseqdis} of sequences for display of alignment exceeded");
                    }
                    break;
                }
            } else if !is_ss && n as usize >= maxseqdis && (ki != self.kfirst || q.nfirst >= 0) {
                if ss_rem == 0 && (self.kfirst < 0 || q.nfirst >= 0) {
                    break;
                }
                continue;
            }
            let nn = if ki == self.kss_dssp {
                ss_rem -= 1;
                q.nss_dssp
            } else if ki == self.ksa_dssp {
                ss_rem -= 1;
                q.nsa_dssp
            } else if ki == self.kss_pred {
                ss_rem -= 1;
                q.nss_pred
            } else if ki == self.kss_conf {
                ss_rem -= 1;
                q.nss_conf
            } else {
                if ki == self.kfirst {
                    q.nfirst = n;
                }
                n += 1;
                q.sname.push(String::new());
                q.seq.push(Vec::new());
                n - 1
            } as usize;
            q.sname[nn] = self.sname[k].clone();
            q.seq[nn] = self.seq[k].clone();
        }
        q.n_display = n;
        q.n_seqs = n;

        if self.kss_dssp >= 0 {
            for i in 1..=big_l {
                q.ss_dssp[i] = self.x_at(self.kss_dssp as usize, i);
            }
        }
        if self.ksa_dssp >= 0 {
            for i in 1..=big_l {
                q.sa_dssp[i] = self.x_at(self.ksa_dssp as usize, i);
            }
        }
        if self.kss_pred >= 0 {
            for i in 1..=big_l {
                q.ss_pred[i] = self.x_at(self.kss_pred as usize, i);
            }
            for i in 1..=big_l {
                q.ss_conf[i] = if self.kss_conf >= 0 { self.x_at(self.kss_conf as usize, i) } else { 5 };
            }
        }
        q.lamda = 0.0;
        q.mu = 0.0;
        q.trans_lin = false;
        q.has_pseudocounts = false;
        q.divided_by_local_bg_freqs = false;
    }

    /// Port of `Amino_acid_frequencies_and_transitions_from_M_state`.
    fn m_state(&mut self, q: &mut Hmm, global: bool, inn: &[u8], pb: &[f32; 20]) {
        const WC: usize = 24;
        let big_l = self.l;
        let n_in = self.n_in;
        let mut wi = vec![0f32; n_in];
        let mut neff = vec![0f32; big_l + 1];
        let mut ncount = if global { Vec::new() } else { vec![0i32; (big_l + 1) * NAA3] };
        let mut wcontrib = if global { Vec::new() } else { vec![0f32; (big_l + 1) * WC] };
        let mut fl = vec![0f32; (big_l + 1) * NAA3];
        let mut naa = vec![0i32; big_l + 1];
        let mut nseqi = 0i32;
        if global {
            wi.copy_from_slice(&self.wg[..n_in]);
        }
        q.neff_hmm = 0.0;
        neff[0] = 0.0;

        for i in 1..=big_l {
            if !global {
                let mut change = false;
                for k in 0..n_in {
                    if inn[k] == 0 {
                        continue;
                    }
                    let x = self.xr(k);
                    if x[i - 1] >= ANY && x[i] < ANY {
                        change = true;
                        nseqi += 1;
                        for j in 1..=big_l {
                            ncount[j * NAA3 + x[j] as usize] += 1;
                        }
                    } else if x[i - 1] < ANY && x[i] >= ANY {
                        change = true;
                        nseqi -= 1;
                        for j in 1..=big_l {
                            ncount[j * NAA3 + x[j] as usize] -= 1;
                        }
                    }
                }
                if change {
                    for w in wi.iter_mut() {
                        *w = 1e-8;
                    }
                    let lim = MAXENDGAPFRAC * nseqi as f32;
                    let mut jmin = 1usize;
                    while jmin <= big_l && ncount[jmin * NAA3 + ENDGAP as usize] as f32 > lim {
                        jmin += 1;
                    }
                    let mut jmax = big_l as i64;
                    while jmax >= 1 && ncount[jmax as usize * NAA3 + ENDGAP as usize] as f32 > lim {
                        jmax -= 1;
                    }
                    let ncol = jmax - jmin as i64 + 1;
                    let jmax = jmax.max(0) as usize;
                    if ncol < NCOLMIN as i64 {
                        for k in 0..n_in {
                            wi[k] = if inn[k] != 0 && self.x_at(k, i) < ANY { self.wg[k] } else { 0.0 };
                        }
                    } else {
                        for j in jmin..=jmax {
                            naa[j] = ncount[j * NAA3..j * NAA3 + ANY as usize].iter().filter(|&&v| v != 0).count() as i32;
                        }
                        for j in jmin..=jmax {
                            let nj = naa[j] as f32;
                            for a in 0..ANY as usize {
                                wcontrib[j * WC + a] = rcp_ps(ncount[j * NAA3 + a] as f32 * nj);
                            }
                            for a in ANY as usize..WC {
                                wcontrib[j * WC + a] = 0.0;
                            }
                        }
                        for k in 0..n_in {
                            let x = self.xr(k);
                            if inn[k] == 0 || x[i] >= ANY {
                                continue;
                            }
                            let mut w = wi[k];
                            for j in jmin..=jmax {
                                w += wcontrib[j * WC + x[j] as usize];
                            }
                            wi[k] = w;
                        }
                    }
                    neff[i] = 0.0;
                    for j in jmin..=jmax {
                        fl[j * NAA3..j * NAA3 + ANY as usize].fill(0.0);
                    }
                    for k in 0..n_in {
                        let x = self.xr(k);
                        if inn[k] == 0 || x[i] >= ANY {
                            continue;
                        }
                        for j in jmin..=jmax {
                            fl[j * NAA3 + x[j] as usize] += wi[k];
                        }
                    }
                    for j in jmin..=jmax {
                        let row = &mut fl[j * NAA3..j * NAA3 + NAA];
                        normalize_to_1(row, None);
                        for &f in row.iter() {
                            if f as f64 > 1e-10 {
                                neff[i] -= f * fast_log2_at(Log2Site::Alignment, f);
                            }
                        }
                    }
                    neff[i] = if ncol > 0 { fpow2(neff[i] / ncol as f32) } else { 1.0 };
                } else {
                    neff[i] = neff[i - 1];
                }
            }

            let mut f = [0f32; 20];
            for k in 0..n_in {
                if inn[k] != 0 {
                    let a = self.x_at(k, i);
                    if a < 20 {
                        f[a as usize] += wi[k];
                    }
                }
            }
            normalize_to_1(&mut f, Some(pb));
            q.f[i] = f;

            let (mut mm, mut mi, mut md) = (0f32, 0f32, 0f32);
            for k in 0..n_in {
                if inn[k] == 0 {
                    continue;
                }
                let x = self.xr(k);
                if x[i] < ANY {
                    if self.ins_at(k, i) != 0 {
                        mi += wi[k];
                    } else if x[i + 1] <= ANY {
                        mm += wi[k];
                    } else if x[i + 1] == GAP {
                        md += wi[k];
                    }
                }
            }
            let sum = mm + mi + md + f32::MIN_POSITIVE;
            q.tr[i][M2M] = flog2(mm / sum);
            q.tr[i][M2I] = flog2(mi / sum);
            q.tr[i][M2D] = flog2(md / sum);
        }

        for r in [0, big_l] {
            q.tr[r][M2M] = 0.0;
            q.tr[r][M2I] = -100000.0;
            q.tr[r][M2D] = -100000.0;
        }
        q.neff_m[0] = 99.999;
        q.f[0] = *pb;
        q.f[big_l + 1] = *pb;

        if global {
            for i in 1..=big_l {
                let mut sum = 0.0f32;
                for &f in q.f[i].iter() {
                    if f as f64 > 1e-10 {
                        sum -= f * fast_log2_at(Log2Site::Alignment, f);
                    }
                }
                q.neff_hmm += fpow2(sum);
            }
            q.neff_hmm /= big_l as f32;
            let (nlim, scale) = nlim_scale(q.neff_hmm);
            for i in 1..=big_l {
                let mut w_m = (-1.0f64 / self.n_filtered as f64) as f32;
                for k in 0..n_in {
                    if inn[k] != 0 && self.x_at(k, i) <= ANY {
                        w_m += self.wg[k];
                    }
                }
                q.neff_m[i] = neff_from_weight(w_m, nlim, scale);
            }
        } else {
            for i in 1..=big_l {
                q.neff_hmm += neff[i];
                q.neff_m[i] = if neff[i] == 0.0 { 1.0 } else { neff[i] };
            }
            q.neff_hmm /= big_l as f32;
        }
    }

    /// Port of `Transitions_from_I_state` (upstream always takes the global-weight path).
    fn i_state(&mut self, q: &mut Hmm, inn: &[u8]) {
        let big_l = self.l;
        let (nlim, scale) = nlim_scale(q.neff_hmm);
        for i in 1..=big_l {
            let mut w_i = (-1.0f64 / self.n_filtered as f64) as f32;
            let mut ncol = 0;
            let (mut i2m, mut i2i) = (0f32, 0f32);
            for k in 0..self.n_in {
                let ik = self.ins_at(k, i);
                if inn[k] != 0 && ik > 0 {
                    ncol += 1;
                    w_i += self.wg[k];
                    i2m += self.wg[k];
                    i2i += self.wg[k] * (ik as i32 - 1) as f32;
                }
            }
            if ncol > 0 {
                q.neff_i[i] = neff_from_weight(w_i, nlim, scale);
            } else {
                q.neff_i[i] = 0.0;
                q.tr[i][I2M] = -100000.0;
                q.tr[i][I2I] = -100000.0;
                continue;
            }
            let sum = i2m + i2i;
            q.tr[i][I2M] = flog2(i2m / sum);
            q.tr[i][I2I] = flog2(i2i / sum);
        }
        q.tr[0][I2M] = 0.0;
        q.tr[0][I2I] = -100000.0;
        q.tr[big_l][I2M] = 0.0;
        q.tr[big_l][I2I] = -100000.0;
        q.neff_i[0] = 99.999;
    }

    /// Port of `Transitions_from_D_state` (upstream always takes the global-weight path).
    fn d_state(&mut self, q: &mut Hmm, inn: &[u8]) {
        let big_l = self.l;
        let (nlim, scale) = nlim_scale(q.neff_hmm);
        for i in 1..=big_l {
            let mut w_d = (-1.0f64 / self.n_filtered as f64) as f32;
            let mut ncol = 0;
            let (mut d2m, mut d2d) = (0f32, 0f32);
            for k in 0..self.n_in {
                let x = self.xr(k);
                if inn[k] != 0 && x[i] == GAP {
                    ncol += 1;
                    w_d += self.wg[k];
                    if x[i + 1] == GAP {
                        d2d += self.wg[k];
                    } else if x[i + 1] <= ANY {
                        d2m += self.wg[k];
                    }
                }
            }
            if ncol > 0 {
                q.neff_d[i] = neff_from_weight(w_d, nlim, scale);
            } else {
                q.neff_d[i] = 0.0;
                q.tr[i][D2M] = -100000.0;
                q.tr[i][D2D] = -100000.0;
                continue;
            }
            let sum = d2m + d2d;
            q.tr[i][D2M] = flog2(d2m / sum);
            q.tr[i][D2D] = flog2(d2d / sum);
        }
        q.tr[0][D2M] = 0.0;
        q.tr[0][D2D] = -100000.0;
        q.neff_d[0] = 99.999;
    }

    /// Port of `Alignment::MergeMasterSlave`: align every kept sequence of the template
    /// alignment `tali` to this (query) alignment along the hit path and append it
    /// (uncompressed; call `compress` afterwards like upstream).
    pub fn merge_master_slave(&mut self, hit: &MergeHit, tali: &Alignment) {
        let (i1, i2, j1, j2) = (hit.i1, hit.i2, hit.j1, hit.j2);
        let mut imatch = vec![0i32; j2 as usize + 1];
        let mut p = 0usize;
        for j in j1..=j2 {
            while hit.path[p].1 < j {
                p += 1;
            }
            imatch[j as usize] = hit.path[p].0;
        }
        let kf = self.kfirst as usize;
        let big_l = self.seq[kf][1..].iter().filter(|&&c| c.is_ascii_uppercase() || c == b'-').count() as i32;
        self.l = big_l as usize;

        for k in 0..tali.n_in {
            if tali.keep[k] == 0 {
                continue;
            }
            if self.n_in >= self.maxseq {
                eprintln!("WARNING: maximum number of {} sequences exceeded. Skipping all following sequences of this MSA", self.maxseq);
                break;
            }
            let ts = &tali.seq[k];
            let tc = |l: usize| -> u8 { ts.get(l).copied().unwrap_or(0) };
            let mut cur: Vec<u8> = vec![b' '];
            for _ in 1..i1 {
                cur.push(b'-');
            }
            let mut j = 0;
            let mut l = 1usize;
            while tc(l) > 0 {
                let c = tc(l);
                if c.is_ascii_uppercase() || c == b'-' {
                    j += 1;
                    if j == j1 {
                        break;
                    }
                }
                l += 1;
            }
            assert!(j >= j1, "did not find {j1} match states in sequence {k} of {}", tali.name);
            let mut iprev = i1;
            let mut lprev = l;
            cur.push(ts[l]);
            let is_gap = |c: u8| c == b'-' || c == b'.';
            for j in j1 + 1..=j2 {
                let i = imatch[j as usize];
                loop {
                    l += 1;
                    let c = tc(l);
                    if !(c > 0 && (c.is_ascii_lowercase() || c == b'.')) {
                        break;
                    }
                }
                let di = i - iprev;
                let dl = (l - lprev) as i32;
                if di == 1 {
                    for ll in lprev + 1..l {
                        if !is_gap(ts[ll]) {
                            cur.push(ts[ll].to_ascii_lowercase());
                        }
                    }
                    cur.push(ts[l]);
                } else if di == 0 {
                    for ll in lprev + 1..=l {
                        if !is_gap(ts[ll]) {
                            cur.push(ts[ll].to_ascii_lowercase());
                        }
                    }
                } else if di >= dl {
                    let mut ll = lprev + 1;
                    while ll <= lprev + (dl / 2) as usize {
                        cur.push(ts[ll].to_ascii_uppercase());
                        ll += 1;
                    }
                    for _ in 1..=di - dl {
                        cur.push(b'-');
                    }
                    while ll <= l {
                        cur.push(ts[ll].to_ascii_uppercase());
                        ll += 1;
                    }
                } else {
                    let mut ll = lprev + 1;
                    while ll <= lprev + (di / 2) as usize {
                        cur.push(ts[ll].to_ascii_uppercase());
                        ll += 1;
                    }
                    for _ in 1..=dl - di {
                        if !is_gap(ts[ll]) {
                            cur.push(ts[ll].to_ascii_lowercase());
                        }
                        ll += 1;
                    }
                    while ll <= l {
                        cur.push(ts[ll].to_ascii_uppercase());
                        ll += 1;
                    }
                }
                iprev = i;
                lprev = l;
            }
            for _ in i2 + 1..=big_l {
                cur.push(b'-');
            }
            self.keep.push(1);
            self.display.push(1);
            self.wg.push(0.0);
            self.push_row(cur.len() + 1);
            self.seq.push(cur);
            self.sname.push(tali.sname[k].clone());
            self.n_in += 1;
        }
        self.ksort = None;
        self.first = None;
        self.last = None;
        self.nres = None;
    }

    /// Port of `Alignment::WriteToFile(out, "a3m")`.
    pub fn write_a3m(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let kf = self.kfirst;
        assert!(kf >= 0, "write_a3m: alignment has no master sequence");
        let s0 = self.sname[kf as usize].as_bytes();
        if self.longname.as_bytes() != trunc(s0, DESCLEN - 1) || self.read_comment_line {
            out.push(b'#');
            out.extend_from_slice(self.longname.as_bytes());
            out.push(b'\n');
        }
        let special = |k: usize| {
            let k = k as i32;
            k == self.kss_pred || k == self.kss_conf || k == self.kss_dssp || k == self.ksa_dssp
        };
        let put = |k: usize, out: &mut Vec<u8>| {
            out.push(b'>');
            out.extend_from_slice(self.sname[k].as_bytes());
            out.push(b'\n');
            out.extend_from_slice(&self.seq[k][1..]);
            out.push(b'\n');
        };
        for k in 0..self.n_in {
            if special(k) {
                put(k, &mut out);
            }
        }
        for k in 0..self.n_in {
            if !special(k) && (self.keep[k] != 0 || self.display[k] == 2) {
                put(k, &mut out);
            }
        }
        out
    }

    /// Effect of upstream `Alignment::operator=` as used when `ReadQueryFile` copies its
    /// temporary alignment into the caller's: drops the cached `first`/`last`/`ksort`
    /// (`nres` is copied), clears `readCommentLine` (not copied) and resets X beyond L.
    pub(crate) fn assign_copy(&mut self) {
        self.first = None;
        self.last = None;
        self.ksort = None;
        self.read_comment_line = false;
        let l = self.l;
        for k in 0..self.n_in {
            let o = self.row_off[k];
            let e = if k + 1 < self.n_in { self.row_off[k + 1] } else { self.x.len() };
            self.x[o + l + 1..e].fill(GAP);
        }
    }
}

/// Limiting Neff and scale used for global-weight Neff estimates (M, I and D states).
fn nlim_scale(neff_hmm: f32) -> (f32, f32) {
    let nlim = f64::max(10.0, neff_hmm as f64 + 1.0) as f32;
    let scale = flog2(((nlim - neff_hmm) as f64 / (nlim as f64 - 1.0)) as f32);
    (nlim, scale)
}

#[inline]
fn neff_from_weight(w: f32, nlim: f32, scale: f32) -> f32 {
    if w < 0.0 {
        1.0
    } else {
        (nlim as f64 - (nlim as f64 - 1.0) * fpow2(scale * w) as f64) as f32
    }
}

/// Port of `QSortInt` (util.cpp): sorts the index array `k[left..=right]` by `v[k[i]]`,
/// up = +1 ascending, -1 descending. Unstable; the exact algorithm fixes tie order.
fn qsort_int(v: &[i32], k: &mut [i32], mut left: i32, right: i32, up: i32) {
    while left < right {
        k.swap(left as usize, ((left + right) / 2) as usize);
        let mut last = left;
        for i in left + 1..=right {
            let vi = v[k[i as usize] as usize];
            let vl = v[k[left as usize] as usize];
            if (up == 1 && vi < vl) || (up != 1 && vi > vl) {
                last += 1;
                k.swap(last as usize, i as usize);
            }
        }
        k.swap(left as usize, last as usize);
        qsort_int(v, k, left, last - 1, up);
        left = last + 1;
    }
}

