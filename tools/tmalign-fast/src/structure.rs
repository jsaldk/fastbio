//! Structure readers reproducing the reference program's PDB / mmCIF parsing
//! (first chain of the first model, one CA per residue, altLoc de-duplication
//! by residue number + insertion code, at most 5000 residues).

use std::collections::HashSet;
use std::fs;

pub const NMAX: usize = 5000;

/// One chain as the alignment engine sees it. Per-residue arrays are 1-based
/// (index 0 is a dummy) to match the engine's conventions.
#[derive(Clone, Default)]
pub struct Chain {
    pub n: usize,
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub z: Vec<f32>,
    pub resi: Vec<i32>,
    pub ins: Vec<u8>,
    pub chid: Vec<[u8; 2]>,
    pub resn: Vec<[u8; 3]>,
    pub seq: Vec<u8>,
    /// 1 = PDB, 2 = mmCIF
    pub iform: u8,
    /// chain identifier of the first residue (for -outfmt 1/2 labels)
    pub chain_label: String,
}

impl Chain {
    fn new() -> Self {
        Chain {
            x: vec![0.0],
            y: vec![0.0],
            z: vec![0.0],
            resi: vec![0],
            ins: vec![b' '],
            chid: vec![[b' ', b' ']],
            resn: vec![[b' '; 3]],
            seq: vec![b' '],
            ..Default::default()
        }
    }
}

const AA3: [&[u8; 3]; 22] = [
    b"BCK", b"GLY", b"ALA", b"SER", b"CYS", b"VAL", b"THR", b"ILE", b"PRO", b"MET", b"ASP",
    b"ASN", b"LEU", b"LYS", b"GLU", b"GLN", b"ARG", b"HIS", b"PHE", b"TYR", b"TRP", b"CYX",
];
const AA1: &[u8; 22] = b"XGASCVTIPMDNLKEQRHFYWC";

pub fn one_letter(r: &[u8; 3]) -> u8 {
    for (k, a) in AA3.iter().enumerate() {
        if *a == r {
            return AA1[k];
        }
    }
    b'X'
}

/// Fortran fixed-width view of a record: bytes beyond the line read as blanks.
#[inline]
fn col(s: &[u8], i: usize) -> u8 {
    if i < s.len() {
        s[i]
    } else {
        b' '
    }
}

#[inline]
fn starts(s: &[u8], p: &[u8]) -> bool {
    s.len() >= p.len() && &s[..p.len()] == p
}

/// Tokens of a Fortran list-directed read: blank/comma separated, quoted
/// strings, '/' terminates the record.
pub fn ld_tokens(s: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut i = 0;
    let n = s.len();
    while i < n {
        let c = s[i];
        if c == b' ' || c == b'\t' || c == b',' || c == b'\r' || c == b'\n' {
            i += 1;
            continue;
        }
        if c == b'/' {
            break;
        }
        if c == b'\'' || c == b'"' {
            let q = c;
            let mut tok = Vec::new();
            i += 1;
            while i < n {
                if s[i] == q {
                    if i + 1 < n && s[i + 1] == q {
                        tok.push(q);
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                tok.push(s[i]);
                i += 1;
            }
            out.push(tok);
            continue;
        }
        let st = i;
        while i < n && !matches!(s[i], b' ' | b'\t' | b',' | b'/' | b'\r' | b'\n') {
            i += 1;
        }
        out.push(s[st..i].to_vec());
    }
    out
}

fn first_token(s: &[u8]) -> Option<Vec<u8>> {
    ld_tokens(s).into_iter().next()
}

/// List-directed integer.
pub fn ld_int(tok: &[u8]) -> i32 {
    let t = String::from_utf8_lossy(tok);
    t.trim().parse::<i32>().unwrap_or(0)
}

/// List-directed real (single precision, correctly rounded like strtof).
pub fn ld_real(tok: &[u8]) -> f32 {
    let t: String = String::from_utf8_lossy(tok).trim().replace(['d', 'D'], "e");
    t.parse::<f32>().unwrap_or(0.0)
}

/// Formatted Iw read (blanks ignored).
fn fmt_int(f: &[u8]) -> i32 {
    let t: String = f.iter().filter(|&&c| c != b' ').map(|&c| c as char).collect();
    if t.is_empty() {
        0
    } else {
        t.parse::<i32>().unwrap_or(0)
    }
}

/// Formatted Fw.3 read (blanks ignored, implied decimal point).
fn fmt_f3(f: &[u8]) -> f32 {
    let mut t: String = f.iter().filter(|&&c| c != b' ').map(|&c| c as char).collect();
    if t.is_empty() {
        return 0.0;
    }
    t = t.replace(['d', 'D'], "e");
    if !t.contains('.') {
        // implied decimal point three digits from the right of the mantissa
        let (mant, exp) = match t.find(['e', 'E']) {
            Some(p) => (t[..p].to_string(), t[p..].to_string()),
            None => (t.clone(), String::new()),
        };
        let (sign, digits) = if mant.starts_with('-') || mant.starts_with('+') {
            (mant[..1].to_string(), mant[1..].to_string())
        } else {
            (String::new(), mant)
        };
        let digits = format!("{:0>4}", digits);
        let k = digits.len() - 3;
        t = format!("{}{}.{}{}", sign, &digits[..k], &digits[k..], exp);
    }
    t.parse::<f32>().unwrap_or(0.0)
}

/// Read a text file as lines (raw bytes, '\n' separated).
pub fn read_lines(path: &str) -> Result<Vec<Vec<u8>>, String> {
    read_lines_max(path, 500)
}

pub fn read_lines_max(path: &str, maxlen: usize) -> Result<Vec<Vec<u8>>, String> {
    let data = fs::read(path).map_err(|e| format!("Cannot open file: {} ({})", path, e))?;
    Ok(split_lines(&data, maxlen))
}

pub fn split_lines(data: &[u8], maxlen: usize) -> Vec<Vec<u8>> {
    let mut v: Vec<Vec<u8>> = data.split(|&c| c == b'\n').map(|l| l.to_vec()).collect();
    if let Some(last) = v.last() {
        if last.is_empty() {
            v.pop();
        }
    }
    for l in v.iter_mut() {
        if l.len() > maxlen {
            l.truncate(maxlen);
        }
    }
    v
}

#[inline]
fn field_slice(s: &[u8], a: usize, b: usize) -> &[u8] {
    if a >= s.len() {
        &[]
    } else if b >= s.len() {
        &s[a..]
    } else {
        &s[a..b]
    }
}

/// Fast zero-alloc first whitespace/comma token inside a byte slice.
#[inline]
fn first_token_slice(s: &[u8]) -> Option<&[u8]> {
    let n = s.len();
    let mut i = 0;
    while i < n && matches!(s[i], b' ' | b'\t' | b',' | b'\r' | b'\n') {
        i += 1;
    }
    if i >= n || s[i] == b'/' {
        return None;
    }
    if s[i] == b'\'' || s[i] == b'"' {
        let q = s[i];
        i += 1;
        let st = i;
        while i < n && s[i] != q {
            i += 1;
        }
        return Some(&s[st..i]);
    }
    let st = i;
    while i < n && !matches!(s[i], b' ' | b'\t' | b',' | b'/' | b'\r' | b'\n') {
        i += 1;
    }
    Some(&s[st..i])
}

/// Fast zero-alloc Fortran Iw integer read (blanks ignored).
#[inline]
fn fmt_int_fast(f: &[u8]) -> i32 {
    let mut neg = false;
    let mut val: i32 = 0;
    let mut seen_digit = false;
    for &c in f {
        if c == b' ' {
            continue;
        }
        if !seen_digit && c == b'-' {
            neg = true;
        } else if !seen_digit && c == b'+' {
            neg = false;
        } else if c.is_ascii_digit() {
            seen_digit = true;
            val = val.wrapping_mul(10).wrapping_add((c - b'0') as i32);
        } else {
            return fmt_int(f);
        }
    }
    if neg { -val } else { val }
}

/// Fast zero-alloc Fortran Fw.3 read for standard PDB decimal coordinates.
/// Falls back to exact str::parse::<f32>() for exponents or non-standard text.
#[inline]
fn fmt_f3_fast(f: &[u8]) -> f32 {
    let mut neg = false;
    let mut seen_sign = false;
    let mut seen_dot = false;
    let mut seen_digit = false;
    let mut frac_digits = 0u32;
    let mut mant: u64 = 0;
    let mut ndigits = 0u32;
    for &c in f {
        if c == b' ' {
            continue;
        }
        if !seen_digit && !seen_dot && !seen_sign && (c == b'-' || c == b'+') {
            neg = c == b'-';
            seen_sign = true;
        } else if c == b'.' && !seen_dot {
            seen_dot = true;
        } else if c.is_ascii_digit() {
            seen_digit = true;
            ndigits += 1;
            if ndigits > 15 {
                return fmt_f3(f);
            }
            mant = mant * 10 + (c - b'0') as u64;
            if seen_dot {
                frac_digits += 1;
            }
        } else {
            return fmt_f3(f);
        }
    }
    if !seen_digit {
        return 0.0;
    }
    if !seen_dot {
        frac_digits = 3;
    }
    // Parse exact decimal string via stack buffer for guaranteed IEEE rounding
    // identical to strtof (zero heap allocation).
    if frac_digits == 3 && mant <= 999_999_999 {
        let mut buf = [0u8; 20];
        let mut pos = 0usize;
        if neg {
            buf[pos] = b'-';
            pos += 1;
        }
        let ip = mant / 1000;
        let fp = mant % 1000;
        let mut tmp = [0u8; 10];
        let mut tlen = 0usize;
        let mut v = ip;
        if v == 0 {
            tmp[0] = b'0';
            tlen = 1;
        } else {
            while v > 0 {
                tmp[tlen] = b'0' + (v % 10) as u8;
                v /= 10;
                tlen += 1;
            }
        }
        for k in (0..tlen).rev() {
            buf[pos] = tmp[k];
            pos += 1;
        }
        buf[pos] = b'.';
        buf[pos + 1] = b'0' + ((fp / 100) % 10) as u8;
        buf[pos + 2] = b'0' + ((fp / 10) % 10) as u8;
        buf[pos + 3] = b'0' + (fp % 10) as u8;
        pos += 4;
        if let Ok(s) = std::str::from_utf8(&buf[..pos]) {
            if let Ok(x) = s.parse::<f32>() {
                return x;
            }
        }
    }
    fmt_f3(f)
}

/// Fast zero-alloc token splitter into byte spans (start, end).
#[inline]
fn ld_token_spans(s: &[u8], out: &mut Vec<(usize, usize)>) {
    out.clear();
    let mut i = 0;
    let n = s.len();
    while i < n {
        let c = s[i];
        if c == b' ' || c == b'\t' || c == b',' || c == b'\r' || c == b'\n' {
            i += 1;
            continue;
        }
        if c == b'/' {
            break;
        }
        if c == b'\'' || c == b'"' {
            let q = c;
            i += 1;
            let st = i;
            while i < n {
                if s[i] == q {
                    if i + 1 < n && s[i + 1] == q {
                        // Doubled quote escape: fall back to owning parser if encountered
                        out.clear();
                        return;
                    }
                    break;
                }
                i += 1;
            }
            out.push((st, i));
            if i < n {
                i += 1;
            }
            continue;
        }
        let st = i;
        while i < n && !matches!(s[i], b' ' | b'\t' | b',' | b'/' | b'\r' | b'\n') {
            i += 1;
        }
        out.push((st, i));
    }
}

/// Read the CA trace of `path`. `chain_sel` restricts reading to one chain ID
/// (extension; the reference always takes the first chain).
pub fn read_chain(path: &str, chain_sel: Option<&str>) -> Result<Chain, String> {
    let data = fs::read(path).map_err(|e| format!("Cannot open file: {} ({})", path, e))?;
    let iform = detect_format_bytes(&data);
    let mut c = match iform {
        1 => read_ca_pdb_bytes(&data, chain_sel),
        2 => read_ca_cif_bytes(&data, chain_sel),
        _ => return Err(format!("error: file must in PDB or mmCIF format! {}", path)),
    };
    c.iform = iform;
    c.seq.reserve(c.n);
    for i in 1..=c.n {
        let s = one_letter(&c.resn[i]);
        c.seq.push(s);
    }
    Ok(c)
}

#[inline]
fn line_iter(data: &[u8]) -> impl Iterator<Item = &[u8]> {
    let trimmed = data.strip_suffix(b"\n").unwrap_or(data);
    trimmed.split(|&c| c == b'\n').map(|l| if l.len() > 500 { &l[..500] } else { l })
}

fn detect_format_bytes(data: &[u8]) -> u8 {
    for l in line_iter(data) {
        let tok = match first_token_slice(l) {
            Some(t) => t,
            None => continue,
        };
        if starts(tok, b"HEADER") || starts(tok, b"ATOM") || starts(tok, b"REMARK") {
            return 1;
        }
        if starts(tok, b"data") || starts(tok, b"#") || starts(tok, b"loop_") {
            return 2;
        }
    }
    0
}

fn read_ca_pdb_bytes(data: &[u8], chain_sel: Option<&str>) -> Chain {
    let mut c = Chain::new();
    let mut seen: HashSet<(i32, u8)> = HashSet::new();
    let sel: Option<u8> = chain_sel.and_then(|s| s.bytes().next());
    let mut i = 0usize;
    for s in line_iter(data) {
        if i > 0 && (starts(s, b"TER") || starts(s, b"MOD") || starts(s, b"END")) {
            break;
        }
        if !starts(s, b"ATOM") {
            continue;
        }
        let du4 = match first_token_slice(field_slice(s, 12, 16)) {
            Some(t) => t,
            None => continue,
        };
        if du4.len() < 2 || du4[0] != b'C' || du4[1] != b'A' {
            continue;
        }
        if let Some(cs) = sel {
            if col(s, 21) != cs {
                continue;
            }
        }
        let du1 = col(s, 26);
        if col(s, 16) != b' ' {
            let i8 = first_token_slice(field_slice(s, 22, 26)).map(ld_int).unwrap_or(0);
            if seen.contains(&(i8, du1)) {
                continue;
            }
        }
        i += 1;
        let resn = [col(s, 17), col(s, 18), col(s, 19)];
        let mm = fmt_int_fast(field_slice(s, 22, 26));
        c.x.push(fmt_f3_fast(field_slice(s, 30, 38)));
        c.y.push(fmt_f3_fast(field_slice(s, 38, 46)));
        c.z.push(fmt_f3_fast(field_slice(s, 46, 54)));
        c.resi.push(mm);
        c.ins.push(du1);
        c.chid.push([col(s, 21), b' ']);
        c.resn.push(resn);
        if i == 1 {
            let ch = col(s, 21);
            c.chain_label = if ch == b' ' { String::new() } else { (ch as char).to_string() };
        }
        seen.insert((mm, du1));
        if i >= NMAX {
            break;
        }
    }
    c.n = i;
    c
}

#[inline]
fn get_span<'a>(s: &'a [u8], spans: &[(usize, usize)], k: usize) -> &'a [u8] {
    if k >= 1 && k <= spans.len() {
        let (a, b) = spans[k - 1];
        &s[a..b]
    } else {
        b""
    }
}

fn read_ca_cif_bytes(data: &[u8], chain_sel: Option<&str>) -> Chain {
    let mut c = Chain::new();
    let mut cc = CifCols::default();
    let mut n_in = 0usize;
    let mut seen: HashSet<(i32, u8)> = HashSet::new();
    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(32);
    let mut i = 0usize;
    let (mut last_ch, mut last_ent, mut last_mn) = (Vec::new(), Vec::new(), Vec::new());
    for s in line_iter(data) {
        if i > 0 && (starts(s, b"#") || starts(s, b"loop_") || starts(s, b"HETATM")) {
            break;
        }
        if starts(s, b"_atom_site.") {
            n_in += 1;
            cif_header(s, n_in, &mut cc);
        }
        if !starts(s, b"ATOM") {
            continue;
        }
        ld_token_spans(s, &mut spans);
        let owned_toks;
        let (atom, ch, ent, mn, alt, resi_b, ins_b, x_b, y_b, z_b, res_b) = if !spans.is_empty() {
            (
                get_span(s, &spans, cc.atom),
                get_span(s, &spans, cc.ch),
                get_span(s, &spans, cc.ent),
                get_span(s, &spans, cc.mn),
                get_span(s, &spans, cc.alt),
                get_span(s, &spans, cc.resi),
                get_span(s, &spans, cc.ins),
                get_span(s, &spans, cc.x),
                get_span(s, &spans, cc.y),
                get_span(s, &spans, cc.z),
                get_span(s, &spans, cc.res),
            )
        } else {
            owned_toks = ld_tokens(s);
            (
                get_tok(&owned_toks, cc.atom),
                get_tok(&owned_toks, cc.ch),
                get_tok(&owned_toks, cc.ent),
                get_tok(&owned_toks, cc.mn),
                get_tok(&owned_toks, cc.alt),
                get_tok(&owned_toks, cc.resi),
                get_tok(&owned_toks, cc.ins),
                get_tok(&owned_toks, cc.x),
                get_tok(&owned_toks, cc.y),
                get_tok(&owned_toks, cc.z),
                get_tok(&owned_toks, cc.res),
            )
        };
        if !tok_eq(atom, b"CA") {
            continue;
        }
        if let Some(cs) = chain_sel {
            if !tok_eq(ch, cs.as_bytes()) {
                continue;
            }
        }
        if i > 0 {
            if cc.mn > 1 && !tok_eq(mn, &last_mn) {
                break;
            }
            if !tok_eq(ch, &last_ch) {
                break;
            }
            if !tok_eq(ent, &last_ent) {
                break;
            }
        }
        let du1 = first_char(ins_b);
        if !tok_eq(alt, b".") {
            let i8 = ld_int(resi_b);
            if seen.contains(&(i8, du1)) {
                continue;
            }
        }
        i += 1;
        last_ch.clear(); last_ch.extend_from_slice(ch);
        last_ent.clear(); last_ent.extend_from_slice(ent);
        last_mn.clear(); last_mn.extend_from_slice(mn);
        c.x.push(ld_real(x_b));
        c.y.push(ld_real(y_b));
        c.z.push(ld_real(z_b));
        let mm = ld_int(resi_b);
        c.resi.push(mm);
        let mut ins = du1;
        if ins == b'?' {
            ins = b' ';
        }
        c.ins.push(ins);
        c.resn.push([col(res_b, 0), col(res_b, 1), col(res_b, 2)]);
        c.chid.push([col(&last_ch, 0), col(&last_ch, 1)]);
        if i == 1 {
            c.chain_label = String::from_utf8_lossy(&last_ch).into_owned();
        }
        seen.insert((mm, du1));
        if i >= NMAX {
            break;
        }
    }
    c.n = i;
    c
}


fn tok_eq(a: &[u8], b: &[u8]) -> bool {
    // Fortran character comparison: trailing blanks are insignificant
    let ta = trim_end(a);
    let tb = trim_end(b);
    ta == tb
}

fn trim_end(a: &[u8]) -> &[u8] {
    let mut e = a.len();
    while e > 0 && a[e - 1] == b' ' {
        e -= 1;
    }
    &a[..e]
}

#[derive(Default, Clone, Copy)]
struct CifCols {
    atom: usize,
    alt: usize,
    res: usize,
    ch: usize,
    ent: usize,
    resi: usize,
    ins: usize,
    x: usize,
    y: usize,
    z: usize,
    mn: usize,
}

fn cif_header(s: &[u8], n_in: usize, cc: &mut CifCols) {
    let du = first_token(s).unwrap_or_default();
    let d: &[u8] = &du;
    match d {
        b"_atom_site.label_atom_id" => cc.atom = n_in,
        b"_atom_site.label_alt_id" => cc.alt = n_in,
        b"_atom_site.label_comp_id" => cc.res = n_in,
        b"_atom_site.label_asym_id" | b"_atom_site.auth_asym_id" => cc.ch = n_in,
        b"_atom_site.label_entity_id" => cc.ent = n_in,
        b"_atom_site.label_seq_id" | b"_atom_site.auth_seq_id" => cc.resi = n_in,
        b"_atom_site.pdbx_PDB_ins_code" => cc.ins = n_in,
        b"_atom_site.Cartn_x" => cc.x = n_in,
        b"_atom_site.Cartn_y" => cc.y = n_in,
        b"_atom_site.Cartn_z" => cc.z = n_in,
        b"_atom_site.pdbx_PDB_model_num" => cc.mn = n_in,
        _ => {}
    }
}

fn get_tok(t: &[Vec<u8>], k: usize) -> &[u8] {
    if k >= 1 && k <= t.len() {
        &t[k - 1]
    } else {
        b""
    }
}

fn first_char(t: &[u8]) -> u8 {
    if t.is_empty() {
        b' '
    } else {
        t[0]
    }
}


/// Read a -i / -I alignment file (FASTA-like, two records).
pub fn read_user_alignment(path: &str) -> Result<(Vec<u8>, Vec<u8>), String> {
    let lines = read_lines_max(path, 5000)?;
    let mut seqs: Vec<Vec<u8>> = Vec::new();
    for l in lines {
        let l: Vec<u8> = l.into_iter().filter(|&c| c != b'\r').collect();
        if l.first() == Some(&b'>') {
            seqs.push(Vec::new());
            if seqs.len() > 2 {
                break;
            }
        } else if let Some(cur) = seqs.last_mut() {
            let t = trim_end(&l);
            let keep = trim_end(cur).len();
            cur.truncate(keep);
            cur.extend_from_slice(t);
        }
    }
    if seqs.len() < 2 {
        return Err(" ERROR: FASTA format is wrong, two proteins should be included".to_string());
    }
    let a = trim_end(&seqs[0]).to_vec();
    let b = trim_end(&seqs[1]).to_vec();
    Ok((a, b))
}

pub fn first_char_pub(t: &[u8]) -> u8 {
    first_char(t)
}
