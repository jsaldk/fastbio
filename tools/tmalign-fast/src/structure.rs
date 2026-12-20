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

fn field(s: &[u8], a: usize, b: usize) -> Vec<u8> {
    (a..b).map(|i| col(s, i)).collect()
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

/// Reference format detection: first list-directed token of each record.
pub fn detect_format(lines: &[Vec<u8>]) -> u8 {
    for l in lines {
        let tok = match first_token(l) {
            Some(t) => t,
            None => continue,
        };
        if starts(&tok, b"HEADER") || starts(&tok, b"ATOM") || starts(&tok, b"REMARK") {
            return 1;
        }
        if starts(&tok, b"data") || starts(&tok, b"#") || starts(&tok, b"loop_") {
            return 2;
        }
    }
    0
}

/// Read the CA trace of `path`. `chain_sel` restricts reading to one chain ID
/// (extension; the reference always takes the first chain).
pub fn read_chain(path: &str, chain_sel: Option<&str>) -> Result<Chain, String> {
    let lines = read_lines(path)?;
    let iform = detect_format(&lines);
    let mut c = match iform {
        1 => read_ca_pdb(&lines, chain_sel),
        2 => read_ca_cif(&lines, chain_sel),
        _ => return Err(format!("error: file must in PDB or mmCIF format! {}", path)),
    };
    c.iform = iform;
    for i in 1..=c.n {
        let s = one_letter(&c.resn[i]);
        c.seq.push(s);
    }
    Ok(c)
}

fn read_ca_pdb(lines: &[Vec<u8>], chain_sel: Option<&str>) -> Chain {
    let mut c = Chain::new();
    let mut seen: HashSet<(i32, u8)> = HashSet::new();
    let sel: Option<u8> = chain_sel.and_then(|s| s.bytes().next());
    let mut i = 0usize;
    for s in lines {
        if i > 0 && (starts(s, b"TER") || starts(s, b"MOD") || starts(s, b"END")) {
            break;
        }
        if !starts(s, b"ATOM") {
            continue;
        }
        let du4 = match first_token(&field(s, 12, 16)) {
            Some(t) => t,
            None => continue,
        };
        let du4: Vec<u8> = du4.into_iter().take(2).collect();
        if du4 != b"CA" {
            continue;
        }
        if let Some(cs) = sel {
            if col(s, 21) != cs {
                continue;
            }
        }
        let du1 = col(s, 26);
        if col(s, 16) != b' ' {
            let i8 = first_token(&field(s, 22, 26)).map(|t| ld_int(&t)).unwrap_or(0);
            if seen.contains(&(i8, du1)) {
                continue;
            }
        }
        i += 1;
        let resn = [col(s, 17), col(s, 18), col(s, 19)];
        let mm = fmt_int(&field(s, 22, 26));
        c.x.push(fmt_f3(&field(s, 30, 38)));
        c.y.push(fmt_f3(&field(s, 38, 46)));
        c.z.push(fmt_f3(&field(s, 46, 54)));
        c.resi.push(mm);
        c.ins.push(col(s, 26));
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

fn read_ca_cif(lines: &[Vec<u8>], chain_sel: Option<&str>) -> Chain {
    let mut c = Chain::new();
    let mut cc = CifCols::default();
    let mut n_in = 0usize;
    let mut seen: HashSet<(i32, u8)> = HashSet::new();
    let mut i = 0usize;
    let (mut last_ch, mut last_ent, mut last_mn) = (Vec::new(), Vec::new(), Vec::new());
    for s in lines {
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
        let t = ld_tokens(s);
        if !tok_eq(get_tok(&t, cc.atom), b"CA") {
            continue;
        }
        if let Some(cs) = chain_sel {
            if !tok_eq(get_tok(&t, cc.ch), cs.as_bytes()) {
                continue;
            }
        }
        if i > 0 {
            if cc.mn > 1 && !tok_eq(get_tok(&t, cc.mn), &last_mn) {
                break;
            }
            if !tok_eq(get_tok(&t, cc.ch), &last_ch) {
                break;
            }
            if !tok_eq(get_tok(&t, cc.ent), &last_ent) {
                break;
            }
        }
        let du1 = first_char(get_tok(&t, cc.ins));
        if !tok_eq(get_tok(&t, cc.alt), b".") {
            let i8 = ld_int(get_tok(&t, cc.resi));
            if seen.contains(&(i8, du1)) {
                continue;
            }
        }
        i += 1;
        last_ch = get_tok(&t, cc.ch).to_vec();
        last_ent = get_tok(&t, cc.ent).to_vec();
        last_mn = get_tok(&t, cc.mn).to_vec();
        c.x.push(ld_real(get_tok(&t, cc.x)));
        c.y.push(ld_real(get_tok(&t, cc.y)));
        c.z.push(ld_real(get_tok(&t, cc.z)));
        let mm = ld_int(get_tok(&t, cc.resi));
        c.resi.push(mm);
        let mut ins = first_char(get_tok(&t, cc.ins));
        if ins == b'?' {
            ins = b' ';
        }
        c.ins.push(ins);
        let r = get_tok(&t, cc.res);
        c.resn.push([col(r, 0), col(r, 1), col(r, 2)]);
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
