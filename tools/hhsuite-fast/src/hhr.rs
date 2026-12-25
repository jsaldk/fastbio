//! `.hhr` result writer plus the `-blasttab` and `-scores` tables.
//!
//! Ports of `HitList::PrintHHR` / `PrintHitList` / `PrintAlignments` / `PrintM8File` /
//! `PrintScoreFile` (hhhitlist.cpp), `FullAlignment` (hhfullalignment.cpp) and the parts of
//! `HalfAlignment` (hhhalfalignment.cpp) they use. Output is produced byte for byte like
//! upstream: C `printf` conversions are reproduced by [`cfmt`], strings are handled as bytes
//! (upstream `char` is signed, which matters for `strcut`), and the Date line is supplied by the
//! caller ([`ctime_now`] gives upstream's `ctime(time(NULL))`).
//!
//! The writer reads only the self-contained [`HhrQuery`] / [`HhrHit`] records, which list
//! exactly the fields upstream reads, so the search driver can fill them from its own types.

use crate::params::{Parameters, NAA};

/// Pair states of the alignment path (`enum pair_states`, hhdecl.h).
pub const STATE_MM: u8 = 2;
pub const STATE_GD: u8 = 3;
pub const STATE_IM: u8 = 4;
pub const STATE_DG: u8 = 5;
pub const STATE_MI: u8 = 6;

/// `NAMELEN - 1`: `strmcpy` bound for sequence names.
const NAME_MAX: usize = 4095;
/// Width of the name field in front of the alignment rows.
const NLEN: usize = 14;

/// Sequences stored for display (`HMM` / `Hit` fields `sname`, `seq`, `n_display` and the
/// annotation indices). `seq[k]` is the C string as upstream stores it: `seq[k][0]` is a
/// placeholder, residues start at index 1, no terminating NUL.
#[derive(Clone, Debug, Default)]
pub struct DisplaySeqs {
    pub sname: Vec<String>,
    pub seq: Vec<Vec<u8>>,
    pub n_display: i32,
    pub nfirst: i32,
    pub nss_dssp: i32,
    pub nsa_dssp: i32,
    pub nss_pred: i32,
    pub nss_conf: i32,
    pub ncons: i32,
}

/// Query fields read by the writers (`HMM* q`; hhblits passes `q_tmp` to [`write_hhr`] and
/// `q` to [`write_blasttab`] / [`write_scores`]).
#[derive(Clone, Debug, Default)]
pub struct HhrQuery {
    pub name: String,
    pub longname: String,
    pub file: String,
    pub fam: String,
    pub sfam: String,
    pub fold: String,
    pub cl: String,
    pub l: i32,
    pub n_in: i32,
    pub n_filtered: i32,
    pub neff_hmm: f32,
    pub seqs: DisplaySeqs,
}

/// Hit fields read by the writers (`class Hit`). Path arrays are indexed `1..=nsteps` like
/// upstream (index 0 unused); step `nsteps` is the first aligned pair.
#[derive(Clone, Debug, Default)]
pub struct HhrHit {
    pub name: String,
    pub longname: String,
    pub file: String,
    pub fam: String,
    pub sfam: String,
    pub fold: String,
    pub cl: String,
    /// number of match states of the template
    pub l: i32,
    pub score: f32,
    pub score_ss: f32,
    pub score_aass: f32,
    pub pval: f64,
    pub log_pval: f64,
    pub eval: f64,
    pub log_eval: f64,
    pub probab: f32,
    pub i1: i32,
    pub i2: i32,
    pub j1: i32,
    pub j2: i32,
    pub matched_cols: i32,
    pub sum_of_probs: f32,
    pub neff_hmm: f32,
    pub nsteps: i32,
    pub i: Vec<i32>,
    pub j: Vec<i32>,
    pub states: Vec<u8>,
    /// `S[step]`: match-match score contribution per step
    pub s: Vec<f32>,
    /// `P_posterior[step]`, `None` when upstream's pointer is NULL (no MAC realignment)
    pub p_posterior: Option<Vec<f32>>,
    pub seqs: DisplaySeqs,
}

/// `ctime(time(NULL))` of the C library: `"Www Mmm dd hh:mm:ss yyyy\n"` in local time.
pub fn ctime_now() -> String {
    extern "C" {
        fn ctime_r(t: *const i64, buf: *mut u8) -> *mut u8;
    }
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock before 1970")
        .as_secs() as i64;
    let mut buf = [0u8; 64];
    // SAFETY: ctime_r writes at most 26 bytes including the NUL into a 64-byte buffer.
    let p = unsafe { ctime_r(&t, buf.as_mut_ptr()) };
    if p.is_null() {
        panic!("ctime_r failed for time {t}");
    }
    let n = buf.iter().position(|&c| c == 0).expect("ctime_r result not terminated");
    String::from_utf8(buf[..n].to_vec()).expect("ctime_r returned non-ASCII")
}

/// `HitList::PrintHHR`: summary hit list followed by the pairwise alignments.
/// `date` is the full Date value including its trailing newline (see [`ctime_now`]);
/// `n_searched` is `HitList::N_searched`; `s` the substitution matrix `S[20][20]`.
pub fn write_hhr(
    out: &mut Vec<u8>,
    q: &HhrQuery,
    hits: &[HhrHit],
    par: &Parameters,
    s: &[[f32; NAA]; NAA],
    n_searched: i32,
    date: &str,
) {
    write_hit_list(out, q, hits, par, n_searched, date);
    write_alignments(out, q, hits, par, s);
}

/// `HitList::PrintHitList`
pub fn write_hit_list(out: &mut Vec<u8>, q: &HhrQuery, hits: &[HhrHit], par: &Parameters, n_searched: i32, date: &str) {
    put(out, b"Query         ");
    put(out, q.longname.as_bytes());
    put(out, format!("\nMatch_columns {}\nNo_of_seqs    {} out of {}\nNeff          ", q.l, q.n_filtered, q.n_in).as_bytes());
    put(out, cfmt::g(q.neff_hmm as f64, 6, false).as_bytes());
    put(out, format!("\nSearched_HMMs {n_searched}\nDate          {date}Command       ").as_bytes());
    for a in &par.argv {
        if a.len() <= par.maxdbstrlen as usize {
            put(out, a.as_bytes());
            put(out, b" ");
        } else {
            put(out, format!("<{}characters> ", a.len()).as_bytes());
        }
    }
    put(out, b"\n\n No Hit                             Prob E-value P-value  Score    SS Cols Query HMM  Template HMM\n");

    let mut nhits = 0;
    for hit in hits {
        if nhits >= par.big_z {
            break;
        }
        if nhits >= par.z && hit.probab < par.p {
            break;
        }
        if nhits >= par.z && hit.eval > par.big_e {
            continue;
        }
        nhits += 1;
        // sprintf(str, "%3i %-30.30s    ", nhits, longname); "%-34.34s %5.1f %7s %7s "
        let mut s = format!("{nhits:3} ").into_bytes();
        s.extend(cfmt::s(hit.longname.as_bytes(), 30, 30, true));
        s.extend(b"    ");
        put(out, &cfmt::s(&s, 34, 34, true));
        let e_str = if hit.eval >= 1e-99 { cfmt::g(hit.eval, 2, true) } else { cfmt::e(hit.eval, 0, true) };
        let p_str = if hit.pval >= 1e-99 { cfmt::g(hit.pval, 2, true) } else { cfmt::e(hit.pval, 0, true) };
        put(out, format!(" {:>5} {:>7} {:>7} ", cfmt::f(hit.probab as f64, 1), e_str, p_str).as_bytes());
        // sprintf(str, "%6.1f", score); "%-6.6s %5.1f %4i %4i-%-4i %4i-%-4i(%i)\n"
        let score = format!("{:>6}", cfmt::f(hit.score as f64, 1));
        put(out, &cfmt::s(score.as_bytes(), 6, 6, true));
        put(
            out,
            format!(
                " {:>5} {:4} {:4}-{:<4} {:4}-{:<4}({})\n",
                cfmt::f(hit.score_ss as f64, 1),
                hit.matched_cols,
                hit.i1,
                hit.i2,
                hit.j1,
                hit.j2,
                hit.l
            )
            .as_bytes(),
        );
    }
    put(out, b"\n");
}

/// `HitList::PrintAlignments` in HHR format (`outformat == 0`).
fn write_alignments(out: &mut Vec<u8>, q: &HhrQuery, hits: &[HhrHit], par: &Parameters, s: &[[f32; NAA]; NAA]) {
    let mut nhits = 0;
    for hit in hits {
        if nhits >= par.big_b {
            break;
        }
        if nhits >= par.b && hit.probab < par.p {
            break;
        }
        if nhits >= par.b && hit.eval > par.big_e {
            continue;
        }
        nhits += 1;
        let ali = FullAlignment::build(q, hit, par.nseqdis, s);
        put(out, format!("No {nhits}\n").as_bytes());
        ali.print_header(out, hit);
        ali.print_hhr(out, hit, par);
    }
}

/// `HitList::PrintM8File` (`-blasttab`). Upstream passes `par.nseqdis` as `nhits`, so the
/// `nhits >= b` guards compare that constant; reproduced as is.
pub fn write_blasttab(out: &mut Vec<u8>, q: &HhrQuery, hits: &[HhrHit], nhits: i32, p: f32, b: i32, e: f64) {
    for hit in hits {
        if nhits >= b && hit.probab < p {
            break;
        }
        if nhits >= b && hit.eval > e {
            continue;
        }
        let (mut gap_open, mut mismatch, mut matches) = (0, 0, 0);
        let mut is_gap_open = false;
        let tseq = &hit.seqs.seq[hit.seqs.nfirst as usize];
        let qseq = &q.seqs.seq[q.seqs.nfirst as usize];
        for step in (1..=hit.nsteps as usize).rev() {
            let st = hit.states[step];
            if st == STATE_GD || st == STATE_DG {
                if !is_gap_open {
                    gap_open += 1;
                }
                is_gap_open = true;
            } else if st == STATE_MM {
                // upstream indexes the raw strings with match-state numbers
                if cchar(tseq, hit.j[step]) == cchar(qseq, hit.i[step]) {
                    matches += 1;
                } else {
                    mismatch += 1;
                }
                is_gap_open = false;
            } else {
                is_gap_open = false;
            }
        }
        put(out, q.name.as_bytes());
        put(out, b"\t");
        put(out, hit.file.as_bytes());
        put(
            out,
            format!(
                "\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                cfmt::f((matches as f32 / hit.l as f32) as f64, 3),
                hit.l,
                mismatch,
                gap_open,
                hit.i1,
                hit.i2,
                hit.j1,
                hit.j2,
                cfmt::e(hit.eval, 2, true),
                cfmt::f(-hit.score_aass as f64, 1)
            )
            .as_bytes(),
        );
    }
}

/// `HitList::PrintScoreFile` (`-scores`): one line per template name (first occurrence).
pub fn write_scores(out: &mut Vec<u8>, q: &HhrQuery, hits: &[HhrHit]) {
    for (key, v) in [("NAME  ", &q.longname), ("FAM   ", &q.fam), ("FILE  ", &q.file)] {
        put(out, key.as_bytes());
        put(out, v.as_bytes());
        put(out, b"\n");
    }
    put(out, format!("LENG  {}\n", q.l).as_bytes());
    put(out, b"TARGET                FAMILY   REL  LEN  COL  LOG-PVA  S-AASS PROBAB  SCORE  LOG-EVAL\n");
    let mut twice = std::collections::HashSet::new();
    for hit in hits {
        if !twice.insert(hit.name.as_str()) {
            continue;
        }
        let n = if hit.name == q.name {
            5
        } else if hit.fam == q.fam {
            4
        } else if hit.sfam == q.sfam {
            3
        } else if hit.fold == q.fold {
            2
        } else if hit.cl == q.cl {
            1
        } else {
            0
        };
        let mut line = cfmt::s(hit.name.as_bytes(), 20, usize::MAX, true);
        line.push(b' ');
        line.extend(cfmt::s(hit.fam.as_bytes(), 10, usize::MAX, true));
        put(out, &line);
        put(
            out,
            format!(
                " {n:1} {:5} {:3} {:>8} {:>7} {:>6} {:>7} {:>8}\n",
                hit.l,
                hit.matched_cols,
                cfmt::f(-1.443 * hit.log_pval, 3),
                cfmt::f(-hit.score_aass as f64, 2),
                cfmt::f(hit.probab as f64, 2),
                cfmt::f(hit.score as f64, 2),
                cfmt::f(-1.443 * hit.log_eval, 3)
            )
            .as_bytes(),
        );
    }
}

#[inline]
fn put(out: &mut Vec<u8>, b: &[u8]) {
    out.extend_from_slice(b);
}

/// Character `idx` of a C string stored without its NUL: the NUL itself at `len`.
#[inline]
fn cchar(s: &[u8], idx: i32) -> u8 {
    let i = usize::try_from(idx).unwrap_or_else(|_| panic!("negative sequence index {idx}"));
    match i.cmp(&s.len()) {
        std::cmp::Ordering::Less => s[i],
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => panic!("sequence index {i} beyond string of length {}", s.len()),
    }
}

/// `MatchChr(c) == c`: upper case letters, digits, '-' and other non-insert characters.
#[inline]
fn is_match_chr(c: u8) -> bool {
    !c.is_ascii_lowercase() && c != b'.'
}

/// `WordChr`
#[inline]
fn word_chr(c: u8) -> bool {
    c.is_ascii_alphabetic()
}

/// `aa2i`: amino-acid index, `ANY` (20), `GAP` (21), -1 for white space, -2 otherwise.
fn aa2i(c: u8) -> i32 {
    match c.to_ascii_uppercase() {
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
        b'X' | b'J' | b'O' => 20,
        b'U' => 4,
        b'B' => 3,
        b'Z' => 6,
        b'-' | b'.' | b'_' => 21,
        _ if (c as i8) >= 0 && c <= 32 => -1,
        _ => -2,
    }
}

/// `strmcpy(namestr, sname, NAMELEN - 1); strcut(namestr)`: the name up to the first byte
/// that is `<= 32` as a signed char (white space, control and all non-ASCII bytes).
fn display_name(sname: &str) -> &[u8] {
    let b = &sname.as_bytes()[..sname.len().min(NAME_MAX)];
    let end = b.iter().position(|&c| (c as i8) <= 32).unwrap_or(b.len());
    &b[..end]
}

/// `HalfAlignment`: one side (query or template) of a formatted pairwise alignment.
struct HalfAlignment<'a> {
    seq: &'a [Vec<u8>],
    sname: &'a [String],
    n: usize,
    l: usize,
    nss_dssp: i32,
    nsa_dssp: i32,
    nss_pred: i32,
    nss_conf: i32,
    ncons: i32,
    /// `s[k]`: output characters of sequence k (`h[k] == s[k].len()`)
    s: Vec<Vec<u8>>,
    /// `l[k][i]`: index of the last residue at or before match state i
    lres: Vec<Vec<i32>>,
    /// `m[k][i]`: position of match state i in `seq[k]`
    m: Vec<Vec<i32>>,
    pos: usize,
}

impl<'a> HalfAlignment<'a> {
    /// `HalfAlignment::Set`
    fn set(seqs: &'a DisplaySeqs, n: usize, l: usize) -> HalfAlignment<'a> {
        if n > seqs.seq.len() || n > seqs.sname.len() {
            panic!("display set has {} sequences, {n} requested", seqs.seq.len().min(seqs.sname.len()));
        }
        let mut lres = vec![vec![0i32; l + 2]; n];
        let mut m = vec![vec![0i32; l + 2]; n];
        for k in 0..n {
            if k as i32 == seqs.ncons {
                for i in 1..=l {
                    m[k][i] = i as i32;
                    lres[k][i] = i as i32;
                }
                m[k][l + 1] = l as i32;
                lres[k][l + 1] = l as i32;
                continue;
            }
            let sq = &seqs.seq[k];
            let (mut i, mut ll) = (1usize, 1i32);
            let mut mm = 1usize;
            while mm < sq.len() {
                let c = sq[mm];
                if c == 0 {
                    break;
                }
                if is_match_chr(c) && i <= l {
                    lres[k][i] = ll;
                    m[k][i] = mm as i32;
                    i += 1;
                }
                if word_chr(c) {
                    ll += 1;
                }
                mm += 1;
            }
            lres[k][i] = ll - 1;
            m[k][i] = mm as i32;
        }
        HalfAlignment {
            seq: &seqs.seq,
            sname: &seqs.sname,
            n,
            l,
            nss_dssp: seqs.nss_dssp,
            nsa_dssp: seqs.nsa_dssp,
            nss_pred: seqs.nss_pred,
            nss_conf: seqs.nss_conf,
            ncons: seqs.ncons,
            s: vec![Vec::new(); n],
            lres,
            m,
            pos: 0,
        }
    }

    fn add_inserts(&mut self, i: usize) {
        for k in 0..self.n {
            for mm in self.m[k][i] + 1..self.m[k][i + 1] {
                let c = cchar(&self.seq[k], mm);
                self.s[k].push(c);
            }
        }
    }

    fn fill_up_gaps(&mut self) {
        self.pos = self.s.iter().map(Vec::len).max().unwrap_or(0);
        for s in self.s.iter_mut() {
            s.resize(self.pos, b'.');
        }
    }

    fn add_inserts_and_fill_up_gaps(&mut self, i: usize) {
        self.add_inserts(i);
        self.fill_up_gaps();
    }

    fn add_char(&mut self, c: u8) {
        for s in self.s.iter_mut() {
            s.push(c);
        }
        self.pos += 1;
    }

    fn add_column(&mut self, i: usize) {
        for k in 0..self.n {
            let c = cchar(&self.seq[k], self.m[k][i]);
            self.s[k].push(c);
        }
        self.pos += 1;
    }

    #[inline]
    fn is(&self, k: usize, idx: i32) -> bool {
        k as i32 == idx
    }
}

/// `FullAlignment`: query and template halves plus the score / confidence rows.
struct FullAlignment<'a> {
    qa: HalfAlignment<'a>,
    ta: HalfAlignment<'a>,
    symbol: Vec<u8>,
    posterior: Vec<u8>,
    identities: i32,
    score_sim: f32,
}

impl<'a> FullAlignment<'a> {
    /// `FullAlignment::Build`
    fn build(q: &'a HhrQuery, hit: &'a HhrHit, nseqdis: i32, s: &[[f32; NAA]; NAA]) -> FullAlignment<'a> {
        let annot = |d: &DisplaySeqs| {
            (d.nss_dssp >= 0) as i32
                + (d.nsa_dssp >= 0) as i32
                + (d.nss_pred >= 0) as i32
                + (d.nss_conf >= 0) as i32
                + (d.ncons >= 0) as i32
        };
        let nq = q.seqs.n_display.min(nseqdis + annot(&q.seqs));
        let nt = (hit.seqs.nfirst + 1).max(hit.seqs.n_display.min(nseqdis + annot(&hit.seqs)));
        let mut fa = FullAlignment {
            qa: HalfAlignment::set(&q.seqs, nq as usize, q.l as usize),
            ta: HalfAlignment::set(&hit.seqs, nt as usize, hit.l as usize),
            symbol: Vec::new(),
            posterior: Vec::new(),
            identities: 0,
            score_sim: 0.0,
        };
        let (qf, tf) = (q.seqs.nfirst as usize, hit.seqs.nfirst as usize);
        let mut state = STATE_MM;
        for step in (1..=hit.nsteps as usize).rev() {
            let prev = state;
            state = hit.states[step];
            let pp = hit.p_posterior.as_ref().map_or(0.0, |p| p[step]);
            let (i, j) = (hit.i[step] as usize, hit.j[step] as usize);
            fa.add_columns(i, j, prev, state, hit.s[step], pp);
            if state == STATE_MM {
                let qc = cchar(&fa.qa.seq[qf], fa.qa.m[qf][i]);
                let tc = cchar(&fa.ta.seq[tf], fa.ta.m[tf][j]);
                if qc == tc && qc != b'-' {
                    fa.identities += 1;
                }
                let (a, b) = (aa2i(qc), aa2i(tc));
                if a < 0 || b < 0 {
                    panic!("{}: residue {:?} / {:?} has no amino-acid index", hit.name, qc as char, tc as char);
                }
                fa.score_sim += if (a as usize) < NAA && (b as usize) < NAA { s[a as usize][b as usize] } else { 0.0 };
            }
        }
        fa.add_gaps();
        fa.qa.add_char(0);
        fa.ta.add_char(0);
        let len = fa.qa.pos.max(fa.ta.pos);
        fa.symbol.resize(len.max(fa.symbol.len()), b' ');
        fa.posterior.resize(len.max(fa.posterior.len()), b' ');
        for hh in 1..fa.qa.pos {
            if fa.symbol[hh] == b'Q' {
                fa.symbol[hh] = b' ';
                for s in fa.qa.s.iter_mut() {
                    if s[hh] == b'.' {
                        s[hh] = b'-';
                    }
                }
            } else if fa.symbol[hh] == b'T' {
                fa.symbol[hh] = b' ';
                for s in fa.ta.s.iter_mut() {
                    if s[hh] == b'.' {
                        s[hh] = b'-';
                    }
                }
            }
        }
        if hit.p_posterior.is_none() {
            fa.posterior[0] = 0;
        }
        fa
    }

    fn mark(&mut self, h: usize, sym: u8, post: u8) {
        if self.symbol.len() <= h {
            self.symbol.resize(h + 1, b' ');
            self.posterior.resize(h + 1, b' ');
        }
        self.symbol[h] = sym;
        self.posterior[h] = post;
    }

    /// `FullAlignment::AddColumns`
    fn add_columns(&mut self, i: usize, j: usize, prev: u8, state: u8, s: f32, pp: f32) {
        match state {
            STATE_MM => {
                self.add_gaps();
                self.mark(self.qa.pos, score_chr(s), posterior_chr(pp));
                self.qa.add_column(i);
                self.ta.add_column(j);
                self.qa.add_inserts_and_fill_up_gaps(i);
                self.ta.add_inserts_and_fill_up_gaps(j);
            }
            STATE_GD | STATE_IM => {
                if (state == STATE_GD && prev == STATE_DG) || (state == STATE_IM && prev == STATE_MI) {
                    self.add_gaps();
                }
                self.mark(self.ta.pos, b'Q', b' ');
                self.ta.add_column(j);
                self.ta.add_inserts_and_fill_up_gaps(j);
            }
            STATE_DG | STATE_MI => {
                if (state == STATE_DG && prev == STATE_GD) || (state == STATE_MI && prev == STATE_IM) {
                    self.add_gaps();
                }
                self.mark(self.qa.pos, b'T', b' ');
                self.qa.add_column(i);
                self.qa.add_inserts_and_fill_up_gaps(i);
            }
            _ => panic!("invalid pair state {state} in alignment path"),
        }
    }

    /// `FullAlignment::AddGaps`
    fn add_gaps(&mut self) {
        while self.qa.pos < self.ta.pos {
            self.qa.add_char(b'.');
        }
        while self.ta.pos < self.qa.pos {
            self.ta.add_char(b'.');
        }
    }

    /// `FullAlignment::PrintHeader`
    fn print_header(&self, out: &mut Vec<u8>, hit: &HhrHit) {
        put(out, b">");
        put(out, hit.longname.as_bytes());
        put(
            out,
            format!(
                "\nProbab={}  E-value={}  Score={}  Aligned_cols={}  Identities={}%  Similarity={}  Sum_probs={}  Template_Neff={}\n\n",
                cfmt::f(hit.probab as f64, 2),
                cfmt::g(hit.eval, 2, false),
                cfmt::f(hit.score as f64, 2),
                hit.matched_cols,
                crate::util::iround(100.0 * self.identities as f64 / hit.matched_cols as f64),
                cfmt::f((self.score_sim / hit.matched_cols as f32) as f64, 3),
                cfmt::f(hit.sum_of_probs as f64, 1),
                cfmt::f(hit.neff_hmm as f64, 3)
            )
            .as_bytes(),
        );
    }

    /// `FullAlignment::PrintHHR`
    fn print_hhr(mut self, out: &mut Vec<u8>, hit: &HhrHit, par: &Parameters) {
        let aliwidth = par.aliwidth.max(0) as usize;
        let (qa, ta) = (&mut self.qa, &mut self.ta);
        let end = qa.pos - 1; // == ta.pos - 1
        // lq/lt are unsigned short upstream
        let mut lq: Vec<u16> = (0..qa.n).map(|k| qa.lres[k][hit.i1 as usize] as u16).collect();
        let mut lt: Vec<u16> = (0..ta.n).map(|k| ta.lres[k][hit.j1 as usize] as u16).collect();
        let mut iq = hit.i1;
        let mut jt = hit.j1;
        let mut hh = 0usize;
        let name_field = |out: &mut Vec<u8>, side: &[u8], sname: &str| {
            put(out, side);
            put(out, &cfmt::s(display_name(sname), NLEN, NLEN, true));
        };
        while hh < end {
            let he = (hh + aliwidth).min(end);
            // query secondary structure rows
            for k in 0..qa.n {
                if !(qa.is(k, qa.nss_dssp) || qa.is(k, qa.nsa_dssp) || qa.is(k, qa.nss_pred) || qa.is(k, qa.nss_conf)) {
                    continue;
                }
                if qa.is(k, qa.nsa_dssp)
                    || (qa.is(k, qa.nss_dssp) && !par.showdssp)
                    || ((qa.is(k, qa.nss_pred) || qa.is(k, qa.nss_conf)) && !par.showpred)
                    || (qa.is(k, qa.nss_conf) && !par.showconf)
                {
                    continue;
                }
                name_field(out, b"Q ", &qa.sname[k]);
                put(out, b"      ");
                ss_row(out, qa, k, hh, he);
                put(out, b"\n");
            }
            // query sequences
            for (k, lq_k) in lq.iter_mut().enumerate().take(qa.n) {
                if qa.is(k, qa.nss_dssp)
                    || qa.is(k, qa.nsa_dssp)
                    || qa.is(k, qa.nss_pred)
                    || qa.is(k, qa.nss_conf)
                    || qa.is(k, qa.ncons)
                {
                    continue;
                }
                name_field(out, b"Q ", &qa.sname[k]);
                put(out, format!(" {:4} ", *lq_k).as_bytes());
                for h in hh..he {
                    let c = qa.s[k][h];
                    out.push(c);
                    *lq_k = lq_k.wrapping_add(word_chr(c) as u16);
                }
                put(out, format!(" {:4} ({})\n", *lq_k as i32 - 1, qa.lres[k][qa.l + 1]).as_bytes());
            }
            // query consensus
            if par.showcons && qa.ncons >= 0 {
                let k = qa.ncons as usize;
                name_field(out, b"Q ", &qa.sname[k]);
                put(out, format!(" {iq:4} ").as_bytes());
                for h in hh..he {
                    if qa.s[k][h] == b'x' {
                        qa.s[k][h] = b'~';
                    }
                    let c = qa.s[k][h];
                    if c != b'-' && c != b'.' {
                        iq += 1;
                    }
                    out.push(c);
                }
                put(out, format!(" {:4} ({})\n", iq - 1, qa.l).as_bytes());
            }
            // score symbols
            put(out, &[b' '; 2 + NLEN + 6]);
            put(out, &self.symbol[hh..he]);
            put(out, b"\n");
            // template consensus
            if par.showcons && ta.ncons >= 0 {
                let k = ta.ncons as usize;
                name_field(out, b"T ", &ta.sname[k]);
                put(out, format!(" {jt:4} ").as_bytes());
                for h in hh..he {
                    if ta.s[k][h] == b'x' {
                        ta.s[k][h] = b'~';
                    }
                    let c = ta.s[k][h];
                    if c != b'-' && c != b'.' {
                        jt += 1;
                    }
                    out.push(c);
                }
                put(out, format!(" {:4} ({})\n", jt - 1, ta.l).as_bytes());
            }
            // template sequences
            for (k, lt_k) in lt.iter_mut().enumerate().take(ta.n) {
                if ta.is(k, ta.nss_dssp)
                    || ta.is(k, ta.nsa_dssp)
                    || ta.is(k, ta.nss_pred)
                    || ta.is(k, ta.nss_conf)
                    || ta.is(k, ta.ncons)
                {
                    continue;
                }
                name_field(out, b"T ", &ta.sname[k]);
                put(out, format!(" {:4} ", *lt_k).as_bytes());
                for h in hh..he {
                    let c = ta.s[k][h];
                    out.push(c);
                    *lt_k = lt_k.wrapping_add(word_chr(c) as u16);
                }
                put(out, format!(" {:4} ({})\n", *lt_k as i32 - 1, ta.lres[k][ta.l + 1]).as_bytes());
            }
            // template secondary structure rows
            for k in 0..ta.n {
                if !(ta.is(k, ta.nss_dssp) || ta.is(k, ta.nss_pred) || ta.is(k, ta.nss_conf)) {
                    continue;
                }
                if ta.is(k, ta.nsa_dssp)
                    || (ta.is(k, ta.nss_dssp) && !par.showdssp)
                    || ((ta.is(k, ta.nss_pred) || ta.is(k, ta.nss_conf)) && !par.showpred)
                    || (ta.is(k, ta.nss_conf) && !par.showconf)
                {
                    continue;
                }
                name_field(out, b"T ", &ta.sname[k]);
                put(out, b"      ");
                ss_row(out, ta, k, hh, he);
                put(out, b"\n");
            }
            // confidence values
            if self.posterior[0] != 0 {
                put(out, b"Confidence            ");
                put(out, &self.posterior[hh..he]);
                put(out, b"\n");
            }
            hh = he;
            put(out, b"\n\n");
        }
    }
}

/// One secondary-structure row; `ss_pred` is lower-cased where the confidence digit is 0-6.
fn ss_row(out: &mut Vec<u8>, ha: &HalfAlignment, k: usize, hh: usize, he: usize) {
    for h in hh..he {
        let c = ha.s[k][h];
        let lower = ha.is(k, ha.nss_pred) && ha.nss_conf >= 0 && {
            let conf = ha.s[ha.nss_conf as usize][h];
            (b'0'..=b'6').contains(&conf)
        };
        out.push(if lower { c.wrapping_add(32) } else { c });
    }
}

/// `ScoreChr`
fn score_chr(s: f32) -> u8 {
    if s < -1.5 {
        b'='
    } else if s < -0.5 {
        b'-'
    } else if s < 0.5 {
        b'.'
    } else if s < 1.5 {
        b'+'
    } else {
        b'|'
    }
}

/// `PosteriorChr`: `'0' + clamp((int)(10.0 * PP), 0, 9)`
fn posterior_chr(pp: f32) -> u8 {
    let v = (10.0 * pp as f64) as i32;
    b'0' + v.clamp(0, 9) as u8
}

/// C `printf` conversions with glibc output (exact decimal rounding, round-half-even on ties,
/// at least two exponent digits).
pub mod cfmt {
    fn special(x: f64, upper: bool) -> Option<String> {
        let s = if x.is_nan() {
            if x.is_sign_negative() { "-nan" } else { "nan" }
        } else if x.is_infinite() {
            if x < 0.0 { "-inf" } else { "inf" }
        } else {
            return None;
        };
        Some(if upper { s.to_ascii_uppercase() } else { s.to_string() })
    }

    /// `%.{prec}f`
    pub fn f(x: f64, prec: usize) -> String {
        special(x, false).unwrap_or_else(|| format!("{x:.prec$}"))
    }

    /// `%.{prec}e` / `%.{prec}E`
    pub fn e(x: f64, prec: usize, upper: bool) -> String {
        if let Some(s) = special(x, upper) {
            return s;
        }
        let r = format!("{x:.prec$e}");
        let (mant, exp) = r.split_once('e').unwrap();
        let exp: i32 = exp.parse().unwrap();
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{mant}{}{sign}{:02}", if upper { 'E' } else { 'e' }, exp.abs())
    }

    /// `%.{prec}g` / `%.{prec}G` (no `#` flag)
    pub fn g(x: f64, prec: usize, upper: bool) -> String {
        if let Some(s) = special(x, upper) {
            return s;
        }
        let p = if prec == 0 { 1 } else { prec };
        let r = format!("{x:.prec$e}", prec = p - 1);
        let exp: i32 = r.split_once('e').unwrap().1.parse().unwrap();
        let s = if (exp as i64) < p as i64 && exp >= -4 {
            format!("{x:.prec$}", prec = (p as i32 - 1 - exp) as usize)
        } else {
            e(x, p - 1, upper)
        };
        strip_zeros(s)
    }

    /// Remove trailing zeros of the fraction (and a bare '.') as `%g` does.
    fn strip_zeros(s: String) -> String {
        let (num, exp) = match s.find(['e', 'E']) {
            Some(p) => (&s[..p], &s[p..]),
            None => (&s[..], ""),
        };
        if !num.contains('.') {
            return s;
        }
        let num = num.trim_end_matches('0').trim_end_matches('.');
        format!("{num}{exp}")
    }

    /// `%{-}{width}.{prec}s` on bytes (`usize::MAX` precision = no truncation).
    pub fn s(b: &[u8], width: usize, prec: usize, left: bool) -> Vec<u8> {
        let b = &b[..b.len().min(prec)];
        let pad = width.saturating_sub(b.len());
        let mut v = Vec::with_capacity(b.len() + pad);
        if !left {
            v.resize(pad, b' ');
        }
        v.extend_from_slice(b);
        if left {
            v.resize(v.len() + pad, b' ');
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::cfmt;

    #[test]
    fn printf_conversions_match_glibc() {
        // reference values printed by glibc printf
        assert_eq!(cfmt::g(6.31e-66, 2, true), "6.3E-66");
        assert_eq!(cfmt::g(0.00083, 2, true), "0.00083");
        assert_eq!(cfmt::g(2e-10, 2, true), "2E-10");
        assert_eq!(cfmt::g(18.0, 2, true), "18");
        assert_eq!(cfmt::g(0.33, 2, true), "0.33");
        assert_eq!(cfmt::g(123456.0, 2, true), "1.2E+05");
        assert_eq!(cfmt::g(5.24657, 6, false), "5.24657");
        assert_eq!(cfmt::g(100.0, 6, false), "100");
        assert_eq!(cfmt::g(0.0001, 2, false), "0.0001");
        assert_eq!(cfmt::g(0.0, 2, false), "0");
        assert_eq!(cfmt::g(9.96, 2, false), "10");
        assert_eq!(cfmt::e(1e-100, 0, true), "1E-100");
        assert_eq!(cfmt::e(6.31e-66, 2, true), "6.31E-66");
        assert_eq!(cfmt::f(0.125, 2), "0.12");
        assert_eq!(cfmt::s(b"abcdef", 4, 3, true), b"abc ".to_vec());
        assert_eq!(cfmt::s(b"ab", 4, 3, false), b"  ab".to_vec());
    }
}
