//! `.hhm` reader / writer and HMM construction entry points.
//!
//! - `read_hhm`: port of `HMM::Read` (HH-suite 3 format: NAME/FAM/FILE/LENG/FILT/NEFF/EVD/
//!   PCT, SEQ display sequences incl. ss_dssp/sa_dssp/ss_pred/ss_conf, NULL, HMM columns).
//!   Like upstream it overwrites the caller's background frequencies `pb` from the NULL line.
//! - `write_hhm`: port of `HMM::WriteToFile(stringstream&)`.
//! - `read_query`: port of `ReadQueryFile` (hhm or A3M/A2M/FASTA query).
//! - `template_from_entry`: port of `HHEntry::getTemplateHMM` (hhm or a3m database entry).
//! - `hhmake`: the `hhmake` program with its default options.
//!
//! Malformed input panics with a message (upstream prints a warning and returns a
//! half-read HMM).

use crate::alignment::{
    aa2i, cf2i, lines, pathname, remove_extension, sa2i, scop_id, ss2i, ss2ss, strscn, to_string,
    trunc, Alignment, DESCLEN, IDLEN, NAMELEN,
};
use crate::hmm::Hmm;
use crate::matrices::SubstMatrices;
use crate::params::{Mode, Parameters, D2D, HMMSCALE, MAXSEQDIS};
use crate::util::{fast_log2_at, fpow2, iround, Log2Site};

/// `s2a[a]`: alphabetical amino-acid order (ACDEFGHIKLMNPQRSTVWY) -> internal order.
pub const S2A: [usize; 20] = [0, 4, 3, 6, 13, 7, 8, 9, 11, 10, 12, 2, 14, 5, 1, 15, 16, 19, 17, 18];

/// Integer cursor over one input line, porting `strint` / `strinta` (util.cpp).
/// `p == usize::MAX` marks the invalidated cursor (upstream's NULL `ptr`).
struct Cur<'a> {
    s: &'a [u8],
    p: usize,
}

impl<'a> Cur<'a> {
    fn new(s: &'a [u8], start: usize) -> Self {
        Cur { s, p: start.min(s.len()) }
    }

    #[inline(always)]
    fn atoi(&self, mut p: usize) -> (i32, usize) {
        let mut v: i64 = 0;
        while let Some(&b) = self.s.get(p) {
            let d = b.wrapping_sub(b'0');
            if d > 9 {
                break;
            }
            v = v * 10 + d as i64;
            if v > i32::MAX as i64 {
                v = i32::MAX as i64;
            }
            p += 1;
        }
        (v as i32, p)
    }

    /// `strint`: next integer, `i32::MIN` and cursor invalidated if none.
    #[inline(always)]
    fn strint(&mut self) -> i32 {
        self.next(false)
    }

    /// `strinta`: like `strint` but '*' yields 99999.
    #[inline(always)]
    fn strinta(&mut self) -> i32 {
        self.next(true)
    }

    #[inline(always)]
    fn next(&mut self, star: bool) -> i32 {
        let p0 = self.p;
        if p0 == usize::MAX {
            return i32::MIN;
        }
        let mut p = p0;
        loop {
            match self.s.get(p) {
                None => {
                    self.p = usize::MAX;
                    return i32::MIN;
                }
                Some(&b) if b.is_ascii_digit() => break,
                Some(&b'*') if star => {
                    self.p = p + 1;
                    return 99999;
                }
                _ => p += 1,
            }
        }
        // strint only looks back for '-' past the start; strinta at any p > 0
        let neg = if star { p > 0 } else { p > p0 } && self.s[p - 1] == b'-';
        let (v, e) = self.atoi(p);
        self.p = e;
        if neg {
            -v
        } else {
            v
        }
    }

    fn ok(&self) -> bool {
        self.p != usize::MAX
    }
}

/// `sscanf("%f")` on the text after `start`: leading white space, then the longest
/// prefix that parses as a float.
fn scan_f32s(line: &[u8], start: usize, n: usize) -> Vec<f32> {
    let mut out = Vec::new();
    let mut p = start.min(line.len());
    for _ in 0..n {
        while p < line.len() && line[p].is_ascii_whitespace() {
            p += 1;
        }
        let s = p;
        let mut e = p;
        while e < line.len() && (line[e].is_ascii_digit() || b"+-.eE".contains(&line[e])) {
            e += 1;
        }
        let mut val = None;
        while e > s {
            if let Some(v) = std::str::from_utf8(&line[s..e]).ok().and_then(|t| t.parse::<f32>().ok()) {
                val = Some(v);
                break;
            }
            e -= 1;
        }
        match val {
            Some(v) => {
                out.push(v);
                p = e;
            }
            None => break,
        }
    }
    out
}

fn set_grow(v: &mut Vec<u8>, i: usize, val: u8) {
    if v.len() <= i {
        v.resize(i + 1, 0);
    }
    v[i] = val;
}

#[inline]
fn log_entry(x: i32) -> f32 {
    (x.wrapping_neg()) as f32 / HMMSCALE as f32
}

/// `fpow2(log_entry(x))`; '*' (99999, probability 0) is by far the most common entry.
#[inline]
fn prob_entry(x: i32) -> f32 {
    if x == 99999 {
        fpow2(log_entry(99999)) // constant-folded
    } else {
        fpow2(log_entry(x))
    }
}

/// Port of `HMM::Read`. `path` is prepended to the FILE record (upstream `Pathname` of
/// the input file). Overwrites `pb` from the NULL record like upstream.
pub fn read_hhm(text: &[u8], par: &Parameters, pb: &mut [f32; 20], path: &str) -> Hmm {
    read_hhm_impl(text, par, pb, path, true)
}

fn read_hhm_impl(text: &[u8], par: &Parameters, pb: &mut [f32; 20], path: &str, keep_all_seqs: bool) -> Hmm {
    let maxcol = par.maxcol as usize;
    let maxres = par.maxres as usize;
    let nseqdis = par.nseqdis;
    let mut q = Hmm::with_len(0);
    let mut big_l: usize = 0;
    let mut i: usize = 0;
    let mut it = lines(text);
    let mut name_b: Vec<u8> = Vec::new();

    while let Some(line) = it.next() {
        if line.len() >= 2 && line[0] == b'/' && line[1] == b'/' {
            break;
        }
        if strscn(line).is_none() {
            continue;
        }
        let str3 = &line[..line.len().min(3)];
        let str4 = &line[..line.len().min(4)];
        if line.starts_with(b"HH") {
            continue;
        }
        if str4 == b"NAME" {
            match strscn(&line[4..]) {
                Some(p) => {
                    let s = &line[4 + p..];
                    q.longname = to_string(trunc(s, DESCLEN - 1), "HMM NAME");
                    name_b = crate::alignment::first_word(trunc(s, NAMELEN - 1)).to_vec();
                }
                None => {
                    q.longname = "undefined".into();
                    name_b = b"undefined".to_vec();
                }
            }
            q.name = to_string(&name_b, "HMM name");
        } else if str3 == b"FAM" {
            q.fam = match strscn(&line[3..]) {
                Some(p) => to_string(trunc(&line[3 + p..], IDLEN - 1), "FAM"),
                None => String::new(),
            };
            let (cl, fold, sfam) = scop_id(&q.fam);
            q.cl = cl;
            q.fold = fold;
            q.sfam = sfam;
        } else if str4 == b"FILE" {
            let mut f = trunc(path.as_bytes(), NAMELEN - 1).to_vec();
            match strscn(&line[4..]) {
                Some(p) => {
                    let room = (NAMELEN - 1).saturating_sub(f.len());
                    f.extend_from_slice(trunc(&line[4 + p..], room));
                }
                None => f.push(b'*'),
            }
            q.file = to_string(&f, "FILE");
        } else if str4 == b"LENG" {
            big_l = Cur::new(line, 4).strint().max(0) as usize;
            q.resize(big_l);
        } else if str4 == b"FILT" || str4 == b"NSEQ" {
            let mut c = Cur::new(line, 4);
            q.n_filtered = c.strint();
            q.n_in = c.strint();
        } else if str4 == b"NEFF" || str3 == b"NAA" {
            if let Some(&v) = scan_f32s(line, 6, 1).first() {
                q.neff_hmm = v;
            }
        } else if str3 == b"EVD" {
            let v = scan_f32s(line, 6, 2);
            if let Some(&a) = v.first() {
                q.lamda = a;
            }
            if let Some(&b) = v.get(1) {
                q.mu = b;
            }
        } else if str3 == b"PCT" {
            q.has_pseudocounts = true;
        } else if str4 == b"DESC" || str3 == b"COM" || str4 == b"DATE" {
            continue;
        } else if str3 == b"SEQ" {
            read_seq_block(&mut q, &mut it, &name_b, maxcol, nseqdis, keep_all_seqs);
        } else if str4 == b"FREQ" {
            panic!("{}: obsolete HHM format (FREQ record)", q.name);
        } else if str4 == b"AVER" {
        } else if str4 == b"NULL" {
            let mut c = Cur::new(line, 4);
            for &a in S2A.iter() {
                if !c.ok() {
                    break;
                }
                pb[a] = prob_entry(c.strinta());
            }
            assert!(c.ok(), "HMM {}: could not read NULL line", q.name);
        } else if str3 == b"HMM" {
            it.next(); // transition labels
            let tl = it.next().unwrap_or_else(|| panic!("HMM {}: truncated", q.name));
            let mut c = Cur::new(tl, 0);
            for a in 0..=D2D {
                if !c.ok() {
                    break;
                }
                q.tr[0][a] = log_entry(c.strinta());
            }
            q.neff_m[0] = c.strinta() as f32 / HMMSCALE as f32;
            q.neff_i[0] = c.strinta() as f32 / HMMSCALE as f32;
            q.neff_d[0] = c.strinta() as f32 / HMMSCALE as f32;
            assert!(c.ok(), "HMM {}: could not read begin-state transitions", q.name);

            let mut next_i = 0;
            let mut ended = false;
            while let Some(line) = it.next() {
                if line.len() >= 2 && line[0] == b'/' && line[1] == b'/' {
                    ended = true;
                    break;
                }
                if line.first() == Some(&b'#') {
                    break;
                }
                if strscn(line).is_none() {
                    continue;
                }
                let mut c = Cur::new(line, 1);
                let prev_i = next_i;
                next_i = c.strint();
                i += 1;
                if next_i != prev_i + 1 {
                    eprintln!("WARNING: in HMM {} state {prev_i} is followed by state {next_i}", q.name);
                }
                assert!(i <= big_l, "HMM {}: more columns than the stated length {big_l}", q.name);
                if i > maxres - 2 {
                    it.next();
                    continue;
                }
                for &a in S2A.iter() {
                    if !c.ok() {
                        break;
                    }
                    q.f[i][a] = prob_entry(c.strinta());
                }
                q.lpos[i] = c.strint();
                assert!(c.ok(), "HMM {}: could not read emission line of column {i}", q.name);
                let tl = it.next().unwrap_or_else(|| panic!("HMM {}: truncated at column {i}", q.name));
                assert!(
                    matches!(tl.first(), Some(b' ') | Some(b'\t')),
                    "HMM {}: bad transition line at column {i}",
                    q.name
                );
                let mut c = Cur::new(tl, 0);
                for a in 0..=D2D {
                    if !c.ok() {
                        break;
                    }
                    q.tr[i][a] = log_entry(c.strinta());
                }
                q.neff_m[i] = c.strinta() as f32 / HMMSCALE as f32;
                if q.neff_m[i] == 0.0 {
                    q.neff_m[i] = 1.0;
                }
                q.neff_i[i] = c.strinta() as f32 / HMMSCALE as f32;
                q.neff_d[i] = c.strinta() as f32 / HMMSCALE as f32;
                assert!(c.ok(), "HMM {}: could not read transitions of column {i}", q.name);
            }
            if ended {
                break;
            }
        } else {
            eprintln!("WARNING: ignoring line '{}' in HMM {}", String::from_utf8_lossy(line), q.name);
        }
    }
    assert!(big_l != 0, "no HMM found (LENG missing or 0)");
    if i != big_l {
        eprintln!("WARNING: in HMM {} there are only {i} columns while the stated length is {big_l}", q.name);
    }
    if i > maxres - 2 {
        i = maxres - 2;
        eprintln!("WARNING: maximum number {} of residues exceeded while reading HMM {}", maxres - 2, q.name);
    }
    assert!(i > 0, "HMM {} contains no match states", q.name);
    let ss = [
        std::mem::take(&mut q.ss_dssp),
        std::mem::take(&mut q.sa_dssp),
        std::mem::take(&mut q.ss_pred),
        std::mem::take(&mut q.ss_conf),
    ];
    q.resize(i);
    let [mut a, mut b, mut c, mut d] = ss;
    for v in [&mut a, &mut b, &mut c, &mut d] {
        v.resize(i + 2, 0);
    }
    q.ss_dssp = a;
    q.sa_dssp = b;
    q.ss_pred = c;
    q.ss_conf = d;
    q.f[0] = *pb;
    q.f[i + 1] = *pb;
    q.neff_m[i + 1] = 1.0;
    q.neff_i[i + 1] = 0.0;
    q.neff_d[i + 1] = 0.0;
    q
}

/// The SEQ block of `HMM::Read`: display sequences up to the '#' line.
fn read_seq_block(q: &mut Hmm, it: &mut crate::alignment::Lines, name: &[u8], maxcol: usize, nseqdis: i32, keep_all_seqs: bool) {
    let mut cur: Vec<u8> = vec![b'-'];
    let mut total_k: i32 = -1;
    let mut k: i32 = -1;
    let mut i: usize = 1;
    let mut n_seq = 0;
    let mut skip_cur = false;
    let seq_cap = nseqdis.max(1);
    q.sname.clear();
    q.seq.clear();
    while let Some(line) = it.next() {
        if line.first() == Some(&b'#') {
            break;
        }
        if line.first() == Some(&b'>') {
            if total_k >= MAXSEQDIS as i32 - 1 {
                eprintln!("WARNING: number of sequences in HMM {} exceeds {MAXSEQDIS}. Skipping sequences.", String::from_utf8_lossy(name));
                for l in it.by_ref() {
                    if l.first() == Some(&b'#') {
                        break;
                    }
                }
                break;
            }
            if k >= 0 && !skip_cur {
                q.seq.push(cur.clone());
            }
            total_k += 1;
            let is_ss_dssp = line.starts_with(b">ss_dssp");
            let is_sa_dssp = line.starts_with(b">sa_dssp");
            let is_ss_pred = line.starts_with(b">ss_pred");
            let is_ss_conf = line.starts_with(b">ss_conf");
            let is_cons = line.starts_with(b">Cons-") || line.starts_with(b">Consensus");
            let is_special = is_ss_dssp || is_sa_dssp || is_ss_pred || is_ss_conf || is_cons;
            if !is_special {
                n_seq += 1;
                if !keep_all_seqs && n_seq > seq_cap && q.nfirst >= 0 {
                    skip_cur = true;
                    continue;
                }
            }
            skip_cur = false;
            k += 1;
            if is_ss_dssp {
                q.nss_dssp = k;
            } else if is_sa_dssp {
                q.nsa_dssp = k;
            } else if is_ss_pred {
                q.nss_pred = k;
            } else if is_ss_conf {
                q.nss_conf = k;
            } else if is_cons {
                q.ncons = k;
            } else if q.nfirst == -1 {
                q.nfirst = k;
            }
            q.sname.push(to_string(crate::alignment::first_word(&line[1..]), "sequence name"));
            cur.truncate(1);
            i = 1;
        } else {
            if skip_cur {
                continue;
            }
            if k == -1 {
                eprintln!("WARNING: ignoring line while reading HMM {}", String::from_utf8_lossy(name));
                continue;
            }
            for &ch in line {
                if cur.len() >= maxcol - 1 {
                    break;
                }
                if k == q.nss_dssp {
                    if ss2i(ch) >= 0 && ch != b'.' {
                        let c = ss2ss(ch);
                        cur.push(c);
                        if c != b'.' && !c.is_ascii_lowercase() {
                            set_grow(&mut q.ss_dssp, i, ss2i(c) as u8);
                            i += 1;
                        }
                    }
                } else if k == q.nsa_dssp {
                    if sa2i(ch) >= 0 {
                        cur.push(ch);
                        if ch != b'.' && !ch.is_ascii_lowercase() {
                            set_grow(&mut q.sa_dssp, i, sa2i(ch) as u8);
                            i += 1;
                        }
                    }
                } else if k == q.nss_pred {
                    let s = ss2i(ch);
                    if (0..=3).contains(&s) && ch != b'.' {
                        let c = ss2ss(ch);
                        cur.push(c);
                        if c != b'.' && !c.is_ascii_lowercase() {
                            set_grow(&mut q.ss_pred, i, ss2i(c) as u8);
                            i += 1;
                        }
                    }
                } else if k == q.nss_conf {
                    if ch == b'-' || ch.is_ascii_digit() {
                        let l = cur.len();
                        cur.push(ch);
                        set_grow(&mut q.ss_conf, l, cf2i(ch) as u8);
                    }
                } else if aa2i(ch) >= 0 && ch != b'.' {
                    cur.push(ch);
                }
            }
        }
        if n_seq <= nseqdis {
            q.n_display = k + 1;
        }
    }
    if k >= 0 && !skip_cur {
        q.seq.push(cur);
    }
    q.n_seqs = k + 1;
}

/// C `%g` (precision 6) as used by `ostream << float`.
fn fmt_g(x: f64) -> String {
    if x == 0.0 {
        return "0".into();
    }
    let e = format!("{:.5e}", x);
    let (mant, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let trim = |s: String| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s
        }
    };
    if !(-4..6).contains(&exp) {
        format!("{}e{}{:02}", trim(mant.to_string()), if exp < 0 { '-' } else { '+' }, exp.abs())
    } else {
        trim(format!("{:.*}", (5 - exp) as usize, x))
    }
}

fn sout(out: &mut Vec<u8>, d: i32) {
    if d >= 99999 {
        out.extend_from_slice(b"*\t");
    } else {
        out.extend_from_slice(format!("{d}\t").as_bytes());
    }
}

/// `ctime()`-formatted current time (UTC), without the trailing newline.
pub fn ctime_now() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock before 1970")
        .as_secs() as i64;
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    // civil_from_days (H. Hinnant)
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + (m <= 2) as i64;
    const WD: [&str; 7] = ["Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed"];
    const MO: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    format!(
        "{} {} {:2} {:02}:{:02}:{:02} {}",
        WD[days.rem_euclid(7) as usize],
        MO[(m - 1) as usize],
        d,
        rem / 3600,
        rem % 3600 / 60,
        rem % 60,
        y
    )
}

/// Port of `HMM::WriteToFile(std::stringstream&, ...)`. Filter settings, `argv` (COM
/// record) and `date` (DATE record, ctime format without newline) are passed in.
pub fn write_hhm(q: &Hmm, par: &Parameters, argv: &[String], pb: &[f32; 20], date: &str) -> Vec<u8> {
    const SEQLEN: usize = 100;
    assert!(!q.trans_lin, "tried to write HMM file with transition pseudocounts in linear representation");
    assert!(
        !q.divided_by_local_bg_freqs,
        "tried to write HMM file with amino acid probabilities divided by sqrt of local background frequencies"
    );
    let big_l = q.l;
    let mut out: Vec<u8> = Vec::new();
    let w = |s: &str, out: &mut Vec<u8>| out.extend_from_slice(s.as_bytes());
    w("HHsearch 1.5\n", &mut out);
    w(&format!("NAME  {}\n", q.longname), &mut out);
    w(&format!("FAM   {}\n", q.fam), &mut out);
    w("COM   ", &mut out);
    for a in argv {
        if a.len() <= 100 {
            w(&format!("{a} "), &mut out);
        } else {
            w(&format!("<{} characters> ", a.len()), &mut out);
        }
    }
    w("\n", &mut out);
    w(&format!("DATE  {date}\n"), &mut out);
    w(
        &format!("LENG  {} match states, {} columns in multiple alignment\n\n", big_l, q.lpos[big_l]),
        &mut out,
    );
    w(
        &format!(
            "FILT  {} out of {} sequences passed filter (-id {} -cov {} -qid {} -qsc {} -diff {})\n",
            q.n_filtered,
            q.n_in,
            par.max_seqid,
            par.coverage,
            par.qid,
            fmt_g(par.qsc as f64),
            par.ndiff
        ),
        &mut out,
    );
    w(&format!("NEFF  {:<4.1}\n", q.neff_hmm as f64), &mut out);
    if q.has_pseudocounts {
        w("PCT   true\n", &mut out);
    }
    w("SEQ\n", &mut out);
    for n in 0..q.n_display as usize {
        w(&format!(">{}\n", q.sname[n]), &mut out);
        let s = &q.seq[n][1.min(q.seq[n].len())..];
        for chunk in s.chunks(SEQLEN) {
            out.extend_from_slice(chunk);
            out.push(b'\n');
        }
    }
    w("#\n", &mut out);
    w("NULL   ", &mut out);
    for &a in S2A.iter() {
        sout(&mut out, -iround((fast_log2_at(Log2Site::Hhm, pb[a]) * HMMSCALE as f32) as f64));
    }
    w("\n", &mut out);
    w("HMM    ", &mut out);
    for &a in S2A.iter() {
        out.push(crate::alignment::i2aa(a as u8));
        out.push(b'\t');
    }
    w("\n", &mut out);
    w("       M->M\tM->I\tM->D\tI->M\tI->I\tD->M\tD->D\tNeff\tNeff_I\tNeff_D\n", &mut out);
    let trans = |out: &mut Vec<u8>, i: usize| {
        out.extend_from_slice(b"       ");
        for a in 0..=D2D {
            sout(out, -iround((q.tr[i][a] * HMMSCALE as f32) as f64));
        }
        sout(out, iround((q.neff_m[i] * HMMSCALE as f32) as f64));
        sout(out, iround((q.neff_i[i] * HMMSCALE as f32) as f64));
        sout(out, iround((q.neff_d[i] * HMMSCALE as f32) as f64));
    };
    trans(&mut out, 0);
    w("\n", &mut out);
    assert!(q.nfirst >= 0, "write_hhm: HMM {} has no master sequence", q.name);
    let first = &q.seq[q.nfirst as usize];
    let at = |h: usize| first.get(h).copied().unwrap_or(0);
    let mut h = 1usize;
    for i in 1..=big_l {
        while at(h).is_ascii_lowercase() {
            h += 1;
        }
        let c = at(h);
        h += 1;
        // sprintf("%1c %-4i ") of a NUL character yields an empty C string
        if c != 0 {
            out.push(c);
            w(&format!(" {:<4} ", i), &mut out);
        }
        for &a in S2A.iter() {
            sout(&mut out, -iround((fast_log2_at(Log2Site::Hhm, q.p[i][a]) * HMMSCALE as f32) as f64));
        }
        w(&format!("{}\n", q.lpos[i]), &mut out);
        trans(&mut out, i);
        w("\n\n", &mut out);
    }
    w("//\n", &mut out);
    out
}

/// Extract just the `NULL` background frequencies from an `.hhm` entry (mirrors `read_hhm`).
pub fn read_hhm_null_pb(data: &[u8], pb: &mut [f32; 20]) {
    let mut end = data.len();
    while end > 0 && data[end - 1] == 0 {
        end -= 1;
    }
    for line in lines(&data[..end]) {
        if line.len() >= 4 && &line[..4] == b"NULL" {
            let mut c = Cur::new(line, 4);
            for &a in S2A.iter() {
                if !c.ok() {
                    break;
                }
                pb[a] = prob_entry(c.strinta());
            }
            return;
        }
        if line.len() >= 3 && &line[..3] == b"HMM" {
            return;
        }
    }
}

/// Port of `ReadQueryFile`: read an HHM or A3M/A2M/FASTA query from `infile`.
/// `maxseqdis` is the display capacity of the query HMM (MAXSEQDIS for hhsearch /
/// hhblits, `-seq` for hhmake). `pb` is overwritten if the query is an HHM.
pub fn read_query(
    par: &Parameters,
    infile: &str,
    maxseqdis: usize,
    pb: &mut [f32; 20],
    m: &SubstMatrices,
) -> (Hmm, Alignment) {
    let text = std::fs::read(infile).unwrap_or_else(|e| panic!("{infile}: {e}"));
    read_query_text(par, &text, infile, maxseqdis, pb, m)
}

/// `read_query` on in-memory text (`infile` names the source).
pub fn read_query_text(
    par: &Parameters,
    text: &[u8],
    infile: &str,
    maxseqdis: usize,
    pb: &mut [f32; 20],
    m: &SubstMatrices,
) -> (Hmm, Alignment) {
    let line = lines(text)
        .find(|l| strscn(l).is_some())
        .unwrap_or_else(|| panic!("{infile} is empty"));
    let mut q = Hmm::with_len(0);
    let mut ali;
    if line.starts_with(b"HMMER") {
        panic!("{infile}: HMMER format queries are not supported");
    } else if line.starts_with(b"NAME") || line.starts_with(b"HH") {
        q = read_hhm(text, par, pb, &pathname(infile));
        ali = Alignment::from_hmm(&q, par);
        ali.compress(infile, par.m);
    } else if line[0] == b'#' || line[0] == b'>' {
        ali = Alignment::read(text, infile, par);
        ali.compress(infile, par.m);
        ali.shrink();
        ali.filter_for_display(par.max_seqid, par.mark, &m.s, par.coverage, par.qid, par.qsc, par.nseqdis);
        ali.n_filtered = ali.filter(par.max_seqid, &m.s, par.coverage, par.qid, par.qsc, par.ndiff);
        assert!(par.neff < 0.999, "FilterNeff (-neff) is not supported");
        ali.frequencies_and_transitions(&mut q, par.wg, par, maxseqdis, pb, &m.sim);
    } else {
        panic!("unrecognized input file format in '{infile}'");
    }
    ali.assign_copy();
    if q.neff_hmm > 11.0 {
        eprintln!("WARNING: MSA {} looks too diverse (Neff={}>11).", q.name, q.neff_hmm);
    }
    (q, ali)
}

/// Port of `HHEntry::getTemplateHMM` for an ffindex entry `data` named `name`.
/// Returns the template HMM and its `format` (always 0 = HHM/A3M; HMMER entries panic).
///
/// - HHM entries are read directly (overwriting `pb` from NULL, like upstream).
/// - A3M entries are compressed (`M_template`), filtered with the `*_db` settings and
///   `qsc_db` (both upstream callers pass `par.qsc_db`), then turned into an HMM.
///
/// `use_global_weights`: the Viterbi runner (hhviterbirunner.cpp:143-144) passes its
/// local `char wg = 1` ("performance reason"), i.e. `true`; MAC realignment
/// (hhposteriordecoderrunner.cpp:92) passes `par.wg` (default `false`).
pub fn template_from_entry(
    par: &Parameters,
    data: &[u8],
    name: &str,
    use_global_weights: bool,
    pb: &mut [f32; 20],
    m: &SubstMatrices,
) -> (Hmm, i32) {
    let mut end = data.len();
    while end > 0 && data[end - 1] == 0 {
        end -= 1;
    }
    let data = &data[..end];
    let line = lines(data)
        .find(|l| strscn(l).is_some())
        .unwrap_or_else(|| panic!("unrecognized HMM file format in '{name}' (empty)"));
    if line.starts_with(b"HMMER") {
        panic!("{name}: HMMER templates are not supported");
    } else if line.starts_with(b"HH") {
        let mut t = read_hhm_impl(data, par, pb, &pathname(name), false);
        t.file = remove_extension(name);
        (t, 0)
    } else if line[0] == b'#' || line[0] == b'>' {
        let mut tali = Alignment::read(data, name, par);
        tali.compress(name, par.m_template);
        tali.n_filtered = tali.filter(par.max_seqid_db, &m.s, par.coverage_db, par.qid_db, par.qsc_db, par.ndiff_db);
        let mut t = Hmm::with_len(0);
        let n_annot = (tali.kss_dssp >= 0) as usize
            + (tali.ksa_dssp >= 0) as usize
            + (tali.kss_pred >= 0) as usize
            + (tali.kss_conf >= 0) as usize
            + par.showcons as usize
            + par.cons as usize;
        let maxdis = (par.nseqdis.max(1) as usize + n_annot).min(MAXSEQDIS);
        tali.frequencies_and_transitions_template(&mut t, use_global_weights, par, maxdis, pb, &m.sim);
        (t, 0)
    } else {
        panic!("unrecognized HMM file format in '{name}'");
    }
}

/// `Parameters` as set by hhmake's `main()` before argument parsing.
pub fn hhmake_params() -> Parameters {
    Parameters {
        mode: Mode::HHmake,
        showcons: true,
        nseqdis: 10,
        mark: false,
        max_seqid: 90,
        qid: 0,
        qsc: -20.0,
        coverage: 0,
        ndiff: 100,
        m: 1,
        mgaps: 50,
        matrix: 0,
        gapb: 0.0,
        wg: false,
        ..Parameters::default()
    }
}

/// The `hhmake` program with default options (`hhmake -i infile`): returns the .hhm
/// text. `argv` fills the COM record, `date` the DATE record.
///
/// hhmake disables pseudocounts (admix 0, gapb 0), so `PrepareQueryHMM` reduces to
/// p[i] = f[i]; transitions are left unchanged.
pub fn hhmake(par: &Parameters, infile: &str, argv: &[String], date: &str) -> Vec<u8> {
    assert!(par.gapb <= 0.0, "hhmake with transition pseudocounts is not supported");
    let mut par = par.clone();
    par.nseqdis = par.nseqdis.min(MAXSEQDIS as i32 - 3);
    let m = SubstMatrices::new(par.matrix);
    let mut pb = m.pb;
    let (mut q, _ali) = read_query(&par, infile, par.nseqdis as usize, &mut pb, &m);
    for i in 1..=q.l {
        q.p[i] = q.f[i];
    }
    write_hhm(&q, &par, argv, &pb, date)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g_format() {
        assert_eq!(fmt_g(-20.0), "-20");
        assert_eq!(fmt_g(0.5), "0.5");
        assert_eq!(fmt_g(1234567.0), "1.23457e+06");
        assert_eq!(fmt_g(0.0001), "0.0001");
        assert_eq!(fmt_g(0.00001), "1e-05");
    }

    #[test]
    fn fixed_rounding_matches_printf() {
        // printf("%-4.1f") gives "0.2 ", "0.3 ", "2.5 ", "5.2 "
        assert_eq!(format!("{:<4.1}", 0.25f64), "0.2 ");
        assert_eq!(format!("{:<4.1}", 0.35f64), "0.3 ");
        assert_eq!(format!("{:<4.1}", 2.45f64), "2.5 ");
        assert_eq!(format!("{:<4.1}", 5.25f64), "5.2 ");
    }

    #[test]
    fn strinta_star_and_sign() {
        let line = b"       *\t-12\t0";
        let mut c = Cur::new(line, 0);
        assert_eq!(c.strinta(), 99999);
        assert_eq!(c.strinta(), -12);
        assert_eq!(c.strinta(), 0);
        assert_eq!(c.strinta(), i32::MIN);
        assert!(!c.ok());
    }
}
