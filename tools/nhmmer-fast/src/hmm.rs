//! Core profile HMM (P7_HMM) and HMMER3 ASCII reader/writer (formats 3/a..3/f)
//! supporting Amino, DNA, and RNA alphabets.

use crate::alphabet::{Alphabet, MAX_K};
use std::io::{self, BufRead, Write};

pub const NTRANS: usize = 7;
pub const H_MM: usize = 0;
pub const H_MI: usize = 1;
pub const H_MD: usize = 2;
pub const H_IM: usize = 3;
pub const H_II: usize = 4;
pub const H_DM: usize = 5;
pub const H_DD: usize = 6;

pub const MMU: usize = 0;
pub const MLAMBDA: usize = 1;
pub const VMU: usize = 2;
pub const VLAMBDA: usize = 3;
pub const FTAU: usize = 4;
pub const FLAMBDA: usize = 5;

pub const GA1: usize = 0;
pub const GA2: usize = 1;
pub const TC1: usize = 2;
pub const TC2: usize = 3;
pub const NC1: usize = 4;
pub const NC2: usize = 5;

pub const UNSET: f32 = -99999.0;

#[derive(Clone, Debug)]
pub struct Hmm {
    pub alph: Alphabet,
    pub name: String,
    pub acc: Option<String>,
    pub desc: Option<String>,
    pub m: usize,
    pub max_length: i32,
    pub t: Vec<[f32; NTRANS]>,
    pub mat: Vec<[f32; MAX_K]>,
    pub ins: Vec<[f32; MAX_K]>,
    pub evparam: [f32; 6],
    pub has_stats: bool,
    pub cutoff: [f32; 6],
    pub has_ga: bool,
    pub has_tc: bool,
    pub has_nc: bool,
    pub compo: [f32; MAX_K],
    pub has_compo: bool,
    pub consensus: Vec<u8>,
    pub rf: Option<Vec<u8>>,
    pub mm: Option<Vec<u8>>,
    pub cs: Option<Vec<u8>>,
    pub map: Option<Vec<i32>>,
    pub nseq: i32,
    pub eff_nseq: f32,
    pub cksum: u32,
}

impl Default for Hmm {
    fn default() -> Self {
        Hmm {
            alph: Alphabet::Dna,
            name: String::new(),
            acc: None,
            desc: None,
            m: 0,
            max_length: -1,
            t: Vec::new(),
            mat: Vec::new(),
            ins: Vec::new(),
            evparam: [UNSET; 6],
            has_stats: false,
            cutoff: [UNSET; 6],
            has_ga: false,
            has_tc: false,
            has_nc: false,
            compo: [0.0; MAX_K],
            has_compo: false,
            consensus: Vec::new(),
            rf: None,
            mm: None,
            cs: None,
            map: None,
            nseq: -1,
            eff_nseq: -1.0,
            cksum: 0,
        }
    }
}

#[inline]
fn prob_of(tok: &str) -> f32 {
    if tok.starts_with('*') {
        0.0
    } else {
        let v: f64 = atof(tok);
        ((-1.0f64 * v) as f32).exp()
    }
}

pub fn atof(s: &str) -> f64 {
    if let Ok(v) = s.parse::<f64>() {
        return v;
    }
    let b = s.as_bytes();
    let mut end = 0;
    let mut seen_digit = false;
    let mut i = 0;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
        seen_digit = true;
        end = i;
    }
    if i < b.len() && b[i] == b'.' {
        i += 1;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
            seen_digit = true;
            end = i;
        }
    }
    if seen_digit && i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        let mut j = i + 1;
        if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
            j += 1;
        }
        let st = j;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        if j > st {
            end = j;
        }
    }
    if !seen_digit {
        return 0.0;
    }
    s[..end].parse::<f64>().unwrap_or(0.0)
}

pub fn atoi(s: &str) -> i64 {
    let b = s.as_bytes();
    let mut i = 0;
    let mut neg = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        neg = b[i] == b'-';
        i += 1;
    }
    let mut v: i64 = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        v = v * 10 + (b[i] - b'0') as i64;
        i += 1;
    }
    if neg { -v } else { v }
}

#[derive(Debug)]
pub struct ParseError(pub String);

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

macro_rules! perr {
    ($($t:tt)*) => { return Err(ParseError(format!($($t)*))) };
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Format {
    F3a,
    F3b,
    F3c,
    F3d,
    F3e,
    F3f,
}

pub struct HmmReader<R: BufRead> {
    rdr: R,
    line: String,
    lineno: usize,
    pub path: String,
    pub require_stats: bool,
}

impl<R: BufRead> HmmReader<R> {
    pub fn new(rdr: R, path: &str, require_stats: bool) -> Self {
        HmmReader { rdr, line: String::new(), lineno: 0, path: path.to_string(), require_stats }
    }

    fn next_line(&mut self) -> Result<bool, ParseError> {
        self.line.clear();
        match self.rdr.read_line(&mut self.line) {
            Ok(0) => Ok(false),
            Ok(_) => {
                self.lineno += 1;
                Ok(true)
            }
            Err(e) => perr!("{}: read error: {}", self.path, e),
        }
    }

    fn next_data_line(&mut self) -> Result<bool, ParseError> {
        loop {
            if !self.next_line()? {
                return Ok(false);
            }
            if !self.line.trim().is_empty() {
                return Ok(true);
            }
        }
    }

    pub fn read(&mut self) -> Result<Option<Hmm>, ParseError> {
        if !self.next_data_line()? {
            return Ok(None);
        }
        let first = self.line.split_whitespace().next().unwrap_or("").to_string();
        let format = match first.as_str() {
            "HMMER3/f" => Format::F3f,
            "HMMER3/e" => Format::F3e,
            "HMMER3/d" => Format::F3d,
            "HMMER3/c" => Format::F3c,
            "HMMER3/b" => Format::F3b,
            "HMMER3/a" => Format::F3a,
            _ => perr!(
                "{} line {}: format tag is '{}': unrecognized (expected HMMER3/a..f)",
                self.path, self.lineno, first
            ),
        };
        let mut h = Hmm::default();
        let mut has_rf = false;
        let mut has_mm = false;
        let mut has_cons = false;
        let mut has_cs = false;
        let mut has_map = false;
        let mut stats = 0u32;
        let mut alph_opt: Option<Alphabet> = None;

        loop {
            if !self.next_data_line()? {
                perr!("{}: premature EOF in header", self.path);
            }
            let line = self.line.trim_end_matches(['\n', '\r']).to_string();
            let mut it = line.split_whitespace();
            let tag = it.next().unwrap_or("");
            match tag {
                "HMM" => break,
                "NAME" => h.name = it.next().unwrap_or("").to_string(),
                "ACC" => h.acc = it.next().map(|s| s.to_string()),
                "DESC" => {
                    let rest = line.trim_start();
                    let rest = rest[4..].trim_start().trim_end();
                    if !rest.is_empty() {
                        h.desc = Some(rest.to_string());
                    }
                }
                "LENG" => h.m = atoi(it.next().unwrap_or("0")) as usize,
                "MAXL" if format >= Format::F3c => h.max_length = atoi(it.next().unwrap_or("0")) as i32,
                "ALPH" => {
                    let a = it.next().unwrap_or("");
                    if a.eq_ignore_ascii_case("amino") {
                        alph_opt = Some(Alphabet::Amino);
                    } else if a.eq_ignore_ascii_case("DNA") {
                        alph_opt = Some(Alphabet::Dna);
                    } else if a.eq_ignore_ascii_case("RNA") {
                        alph_opt = Some(Alphabet::Rna);
                    } else {
                        perr!("{}: unsupported alphabet '{}'", self.path, a);
                    }
                }
                "RF" => has_rf = it.next().map(|s| s.eq_ignore_ascii_case("yes")).unwrap_or(false),
                "MM" => has_mm = it.next().map(|s| s.eq_ignore_ascii_case("yes")).unwrap_or(false),
                "CONS" => has_cons = it.next().map(|s| s.eq_ignore_ascii_case("yes")).unwrap_or(false),
                "CS" => has_cs = it.next().map(|s| s.eq_ignore_ascii_case("yes")).unwrap_or(false),
                "MAP" => has_map = it.next().map(|s| s.eq_ignore_ascii_case("yes")).unwrap_or(false),
                "NSEQ" => h.nseq = atoi(it.next().unwrap_or("0")) as i32,
                "EFFN" => h.eff_nseq = atof(it.next().unwrap_or("0")) as f32,
                "CKSUM" => h.cksum = atoi(it.next().unwrap_or("0")) as u32,
                "GA" | "TC" | "NC" => {
                    let a = it.next().map(|s| s.trim_end_matches(';')).unwrap_or("");
                    let b = it.next().map(|s| s.trim_end_matches(';'));
                    let (i1, i2) = match tag {
                        "GA" => (GA1, GA2),
                        "TC" => (TC1, TC2),
                        _ => (NC1, NC2),
                    };
                    h.cutoff[i1] = atof(a) as f32;
                    match b {
                        Some(b) if !b.is_empty() => h.cutoff[i2] = atof(b) as f32,
                        _ => perr!("{} line {}: {} line needs two cutoff values", self.path, self.lineno, tag),
                    }
                    match tag {
                        "GA" => h.has_ga = true,
                        "TC" => h.has_tc = true,
                        _ => h.has_nc = true,
                    }
                }
                "STATS" => {
                    let t1 = it.next().unwrap_or("");
                    let t2 = it.next().unwrap_or("");
                    let t3 = it.next().unwrap_or("");
                    if !t1.eq_ignore_ascii_case("LOCAL") {
                        perr!("{}: failed to parse STATS, {} unrecognized", self.path, t1);
                    }
                    if format >= Format::F3b {
                        let t4 = it.next().unwrap_or("");
                        if t2.eq_ignore_ascii_case("MSV") {
                            h.evparam[MMU] = atof(t3) as f32;
                            h.evparam[MLAMBDA] = atof(t4) as f32;
                            stats |= 1;
                        } else if t2.eq_ignore_ascii_case("VITERBI") {
                            h.evparam[VMU] = atof(t3) as f32;
                            h.evparam[VLAMBDA] = atof(t4) as f32;
                            stats |= 2;
                        } else if t2.eq_ignore_ascii_case("FORWARD") {
                            h.evparam[FTAU] = atof(t3) as f32;
                            h.evparam[FLAMBDA] = atof(t4) as f32;
                            stats |= 4;
                        } else {
                            perr!("{}: failed to parse STATS, {} unrecognized", self.path, t2);
                        }
                    } else if t2.eq_ignore_ascii_case("VLAMBDA") {
                        let v = atof(t3) as f32;
                        h.evparam[MLAMBDA] = v;
                        h.evparam[VLAMBDA] = v;
                        h.evparam[FLAMBDA] = v;
                        stats |= 1;
                    } else if t2.eq_ignore_ascii_case("VMU") {
                        let v = atof(t3) as f32;
                        h.evparam[MMU] = v;
                        h.evparam[VMU] = v;
                        stats |= 2;
                    } else if t2.eq_ignore_ascii_case("FTAU") {
                        h.evparam[FTAU] = atof(t3) as f32;
                        stats |= 4;
                    } else {
                        perr!("{}: failed to parse STATS, {} unrecognized", self.path, t2);
                    }
                }
                _ => {}
            }
        }
        if stats == 7 {
            h.has_stats = true;
        } else if stats != 0 {
            perr!("{}: incomplete STATS lines in {}", self.path, h.name);
        }
        if self.require_stats && !h.has_stats {
            perr!("{}: model {} has no STATS lines (not calibrated)", self.path, h.name);
        }
        if h.name.is_empty() {
            perr!("{}: no NAME found for HMM", self.path);
        }
        if h.m == 0 {
            perr!("{}: no LENG found for HMM {}", self.path, h.name);
        }
        let alph = match alph_opt {
            Some(a) => a,
            None => perr!("{}: no ALPH found for HMM {}", self.path, h.name),
        };
        h.alph = alph;
        let k_alph = alph.k();
        let m = h.m;

        if !self.next_line()? {
            perr!("{}: premature EOF before model body", self.path);
        }
        h.t = vec![[0.0; NTRANS]; m + 1];
        h.mat = vec![[0.0; MAX_K]; m + 1];
        h.ins = vec![[0.0; MAX_K]; m + 1];
        let mut cons = vec![b' '; m + 2];
        let mut rf = vec![b' '; m + 2];
        let mut mmv = vec![b' '; m + 2];
        let mut cs = vec![b' '; m + 2];
        let mut mapv = vec![0i32; m + 1];

        if !self.next_data_line()? {
            perr!("{}: premature EOF in model {}", self.path, h.name);
        }
        let mut toks: Vec<String> = self.line.split_whitespace().map(|s| s.to_string()).collect();
        if toks.first().map(|s| s == "COMPO").unwrap_or(false) {
            if toks.len() < k_alph + 1 {
                perr!("{}: too few fields on COMPO line", self.path);
            }
            for x in 0..k_alph {
                h.compo[x] = prob_of(&toks[x + 1]);
            }
            h.has_compo = true;
            if !self.next_data_line()? {
                perr!("{}: premature EOF after COMPO", self.path);
            }
            toks = self.line.split_whitespace().map(|s| s.to_string()).collect();
        }
        if toks.len() < k_alph {
            perr!("{} line {}: too few fields on insert line, node 0", self.path, self.lineno);
        }
        for x in 0..k_alph {
            h.ins[0][x] = prob_of(&toks[x]);
        }
        if !self.next_data_line()? {
            perr!("{}: no node 0 transition line", self.path);
        }
        let ttoks: Vec<&str> = self.line.split_whitespace().collect();
        if ttoks.len() < NTRANS {
            perr!("{}: too few fields on node 0 transition line", self.path);
        }
        for x in 0..NTRANS {
            h.t[0][x] = prob_of(ttoks[x]);
        }

        for k in 1..=m {
            if !self.next_data_line()? {
                perr!("{}: premature end of data at node {} of {}", self.path, k, m);
            }
            let toks: Vec<String> = self.line.split_whitespace().map(|s| s.to_string()).collect();
            if toks.is_empty() || atoi(&toks[0]) != k as i64 {
                perr!("{} line {}: expected match line {}", self.path, self.lineno, k);
            }
            if toks.len() < 1 + k_alph + 1 {
                perr!("{} line {}: too few fields on match line {}", self.path, self.lineno, k);
            }
            for x in 0..k_alph {
                h.mat[k][x] = prob_of(&toks[1 + x]);
            }
            let mut p = 1 + k_alph;
            if has_map {
                mapv[k] = atoi(toks.get(p).map(|s| s.as_str()).unwrap_or("0")) as i32;
            }
            p += 1; // MAP
            if format >= Format::F3e {
                cons[k] = toks.get(p).and_then(|s| s.as_bytes().first().copied()).unwrap_or(b'-');
                p += 1;
            }
            rf[k] = toks.get(p).and_then(|s| s.as_bytes().first().copied()).unwrap_or(b'-');
            p += 1;
            if format >= Format::F3f {
                mmv[k] = toks.get(p).and_then(|s| s.as_bytes().first().copied()).unwrap_or(b'-');
                p += 1;
            }
            cs[k] = toks.get(p).and_then(|s| s.as_bytes().first().copied()).unwrap_or(b'-');

            if !self.next_data_line()? {
                perr!("{}: no insert emission line, node {}", self.path, k);
            }
            let itoks: Vec<&str> = self.line.split_whitespace().collect();
            if itoks.len() < k_alph {
                perr!("{}: too few fields on insert line, node {}", self.path, k);
            }
            for x in 0..k_alph {
                h.ins[k][x] = prob_of(itoks[x]);
            }
            if !self.next_data_line()? {
                perr!("{}: no transition line, node {}", self.path, k);
            }
            let ttoks: Vec<&str> = self.line.split_whitespace().collect();
            if ttoks.len() < NTRANS {
                perr!("{}: too few fields on transition line, node {}", self.path, k);
            }
            for x in 0..NTRANS {
                h.t[k][x] = prob_of(ttoks[x]);
            }
        }
        if !self.next_data_line()? || self.line.split_whitespace().next() != Some("//") {
            perr!("{}: expected closing // for model {}", self.path, h.name);
        }
        cons.truncate(m + 1);
        if !has_cons || format < Format::F3e {
            set_consensus(&mut h, &mut cons);
        }
        cons[0] = b' ';
        h.consensus = cons;
        if has_rf {
            rf.truncate(m + 1);
            rf[0] = b' ';
            h.rf = Some(rf);
        }
        if has_mm {
            mmv.truncate(m + 1);
            mmv[0] = b' ';
            h.mm = Some(mmv);
        }
        if has_cs {
            cs.truncate(m + 1);
            cs[0] = b' ';
            h.cs = Some(cs);
        }
        if has_map {
            h.map = Some(mapv);
        }
        Ok(Some(h))
    }
}

pub fn set_consensus(h: &mut Hmm, cons: &mut [u8]) {
    let k_alph = h.alph.k();
    let mthresh = if h.alph.is_nucleotide() { 0.9f32 } else { 0.5f32 };
    for k in 1..=h.m {
        let mut x = 0;
        for y in 1..k_alph {
            if h.mat[k][y] > h.mat[k][x] {
                x = y;
            }
        }
        let c = h.alph.sym(x as u8);
        cons[k] = if h.mat[k][x] >= mthresh { c } else { c.to_ascii_lowercase() };
    }
}

pub fn read_all_hmms(path: &str, require_stats: bool) -> Result<Vec<Hmm>, ParseError> {
    let f = std::fs::File::open(path).map_err(|e| ParseError(format!("{}: {}", path, e)))?;
    let mut rdr = HmmReader::new(std::io::BufReader::with_capacity(1 << 20, f), path, require_stats);
    let mut v = Vec::new();
    while let Some(h) = rdr.read()? {
        v.push(h);
    }
    if v.is_empty() {
        return Err(ParseError(format!("{}: no HMMs found", path)));
    }
    Ok(v)
}

#[inline]
fn write_nlog<W: Write>(w: &mut W, p: f32) -> io::Result<()> {
    if p <= 0.0 {
        w.write_all(b"        *")
    } else {
        write!(w, "  {:7.5}", -(p as f64).ln())
    }
}

/// Write an HMM in standard HMMER3/f ASCII save format (100% readable by stock HMMER 3.4).
pub fn write_hmm_ascii<W: Write>(w: &mut W, hmm: &Hmm) -> io::Result<()> {
    let k_alph = hmm.alph.k();
    writeln!(w, "HMMER3/f [3.4 | Aug 2023]")?;
    writeln!(w, "NAME  {}", hmm.name)?;
    if let Some(a) = &hmm.acc {
        writeln!(w, "ACC   {a}")?;
    }
    if let Some(d) = &hmm.desc {
        writeln!(w, "DESC  {d}")?;
    }
    writeln!(w, "LENG  {}", hmm.m)?;
    if hmm.max_length > 0 {
        writeln!(w, "MAXL  {}", hmm.max_length)?;
    }
    writeln!(w, "ALPH  {}", hmm.alph.hmm_label())?;
    writeln!(w, "RF    {}", if hmm.rf.is_some() { "yes" } else { "no" })?;
    writeln!(w, "MM    {}", if hmm.mm.is_some() { "yes" } else { "no" })?;
    writeln!(w, "CONS  yes")?;
    writeln!(w, "CS    {}", if hmm.cs.is_some() { "yes" } else { "no" })?;
    writeln!(w, "MAP   {}", if hmm.map.is_some() { "yes" } else { "no" })?;
    if hmm.nseq > 0 {
        writeln!(w, "NSEQ  {}", hmm.nseq)?;
    }
    if hmm.eff_nseq > 0.0 {
        writeln!(w, "EFFN  {:.6}", hmm.eff_nseq)?;
    }
    if hmm.cksum > 0 {
        writeln!(w, "CKSUM {}", hmm.cksum)?;
    }
    if hmm.has_ga {
        writeln!(w, "GA    {:.2} {:.2};", hmm.cutoff[GA1], hmm.cutoff[GA2])?;
    }
    if hmm.has_tc {
        writeln!(w, "TC    {:.2} {:.2};", hmm.cutoff[TC1], hmm.cutoff[TC2])?;
    }
    if hmm.has_nc {
        writeln!(w, "NC    {:.2} {:.2};", hmm.cutoff[NC1], hmm.cutoff[NC2])?;
    }
    if hmm.has_stats {
        writeln!(w, "STATS LOCAL MSV      {:8.4}  {:.5}", hmm.evparam[MMU], hmm.evparam[MLAMBDA])?;
        writeln!(w, "STATS LOCAL VITERBI  {:8.4}  {:.5}", hmm.evparam[VMU], hmm.evparam[VLAMBDA])?;
        writeln!(w, "STATS LOCAL FORWARD  {:8.4}  {:.5}", hmm.evparam[FTAU], hmm.evparam[FLAMBDA])?;
    }
    write!(w, "HMM        ")?;
    for x in 0..k_alph {
        write!(w, "  {}      ", hmm.alph.sym(x as u8) as char)?;
    }
    writeln!(w)?;
    writeln!(w, "            m->m     m->i     m->d     i->m     i->i     d->m     d->d")?;
    if hmm.has_compo {
        write!(w, "  COMPO  ")?;
        for x in 0..k_alph {
            write_nlog(w, hmm.compo[x])?;
        }
        writeln!(w)?;
    }
    write!(w, "         ")?;
    for x in 0..k_alph {
        write_nlog(w, hmm.ins[0][x])?;
    }
    writeln!(w)?;
    write!(w, "         ")?;
    for s in 0..NTRANS {
        write_nlog(w, hmm.t[0][s])?;
    }
    writeln!(w)?;

    for k in 1..=hmm.m {
        write!(w, "{:7}  ", k)?;
        for x in 0..k_alph {
            write_nlog(w, hmm.mat[k][x])?;
        }
        let map_s = match &hmm.map {
            Some(mp) => format!("{:6}", mp[k]),
            None => "     -".to_string(),
        };
        let cons_c = hmm.consensus[k] as char;
        let rf_c = hmm.rf.as_ref().map(|r| r[k] as char).unwrap_or('-');
        let mm_c = hmm.mm.as_ref().map(|m| m[k] as char).unwrap_or('-');
        let cs_c = hmm.cs.as_ref().map(|c| c[k] as char).unwrap_or('-');
        writeln!(w, " {} {} {} {} {}", map_s, cons_c, rf_c, mm_c, cs_c)?;
        write!(w, "         ")?;
        for x in 0..k_alph {
            write_nlog(w, hmm.ins[k][x])?;
        }
        writeln!(w)?;
        write!(w, "         ")?;
        for s in 0..NTRANS {
            write_nlog(w, hmm.t[k][s])?;
        }
        writeln!(w)?;
    }
    writeln!(w, "//")?;
    Ok(())
}
