//! mmCIF reader. Atom records are fed to the same [`Builder`] as the PDB
//! reader, presented exactly as a standard mmCIF -> PDB conversion would
//! present them (auth chain / residue numbers, 4-column atom names, a TER
//! after the polymer part of each chain, disulfide `_struct_conn` rows as
//! SSBOND records, first model only, coordinates at PDB precision), so
//! mmCIF input gives the same DSSP result as the converted PDB file.

use crate::model::{AtomRec, Builder, Protein};
use crate::util::{err, parse_float, Result};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Tok<'a> {
    Tag(&'a [u8]),
    Val(&'a [u8], bool), // value, was quoted
    Loop,
    Data,
    Other,
}

struct Lexer<'a> {
    d: &'a [u8],
    p: usize,
}

#[inline]
fn ws(c: u8) -> bool {
    c == b' ' || c == b'\t' || c == b'\n' || c == b'\r'
}

impl<'a> Lexer<'a> {
    fn next(&mut self) -> Option<Tok<'a>> {
        let d = self.d;
        loop {
            while self.p < d.len() && ws(d[self.p]) {
                self.p += 1;
            }
            if self.p >= d.len() {
                return None;
            }
            let c = d[self.p];
            if c == b'#' {
                while self.p < d.len() && d[self.p] != b'\n' {
                    self.p += 1;
                }
                continue;
            }
            // text field: ';' at the start of a line
            if c == b';' && (self.p == 0 || d[self.p - 1] == b'\n') {
                let s = self.p + 1;
                let mut q = s;
                loop {
                    match memchr(b'\n', &d[q..]) {
                        None => {
                            self.p = d.len();
                            return Some(Tok::Val(&d[s..], true));
                        }
                        Some(k) => {
                            q += k + 1;
                            if q < d.len() && d[q] == b';' {
                                let mut e = q - 1;
                                if e > s && d[e - 1] == b'\r' {
                                    e -= 1;
                                }
                                self.p = q + 1;
                                return Some(Tok::Val(&d[s..e], true));
                            }
                        }
                    }
                }
            }
            if c == b'\'' || c == b'"' {
                let s = self.p + 1;
                let mut q = s;
                while q < d.len() {
                    if d[q] == c && (q + 1 >= d.len() || ws(d[q + 1])) {
                        self.p = q + 1;
                        return Some(Tok::Val(&d[s..q], true));
                    }
                    if d[q] == b'\n' {
                        break;
                    }
                    q += 1;
                }
                self.p = q;
                return Some(Tok::Val(&d[s..q], true));
            }
            let s = self.p;
            while self.p < d.len() && !ws(d[self.p]) {
                self.p += 1;
            }
            let t = &d[s..self.p];
            if t[0] == b'_' {
                return Some(Tok::Tag(t));
            }
            if t.len() >= 5 {
                let lower = |x: &[u8]| x.iter().map(|c| c.to_ascii_lowercase()).collect::<Vec<u8>>();
                let l = lower(&t[..5]);
                if &l == b"loop_" && t.len() == 5 {
                    return Some(Tok::Loop);
                }
                if &l == b"data_" {
                    return Some(Tok::Data);
                }
                if &l == b"save_" || (t.len() >= 7 && &lower(&t[..7]) == b"global_") || (t.len() == 5 && &l == b"stop_") {
                    return Some(Tok::Other);
                }
            }
            return Some(Tok::Val(t, false));
        }
    }
}

#[inline]
fn memchr(c: u8, h: &[u8]) -> Option<usize> {
    h.iter().position(|&x| x == c)
}

#[inline]
fn is_null(v: &[u8], quoted: bool) -> bool {
    !quoted && (v == b"." || v == b"?")
}

/// Coordinate as a PDB writer would carry it in its "%8.3f" column, parsed
/// with DSSP's own float parser. Values with more than three decimals are
/// rounded on their decimal text, ties toward +infinity, as PDB converters
/// do (58.41450 -> 58.415, -3.84750 -> -3.847).
fn coord(v: &[u8]) -> Result<f64> {
    let bad = || crate::util::DsspError(format!("invalid coordinate '{}'", String::from_utf8_lossy(v)));
    let (neg, body) = match v.first() {
        Some(b'-') => (true, &v[1..]),
        Some(b'+') => (false, &v[1..]),
        _ => (false, v),
    };
    let dot = body.iter().position(|&c| c == b'.');
    let (ip, fp) = match dot {
        Some(d) => (&body[..d], &body[d + 1..]),
        None => (body, &body[body.len()..]),
    };
    let plain = !(ip.is_empty() && fp.is_empty()) && ip.iter().chain(fp.iter()).all(|c| c.is_ascii_digit());
    if !plain {
        // exponents and other spellings: correctly rounded binary value
        let s = std::str::from_utf8(v).map_err(|_| bad())?;
        let x: f64 = s.trim().parse().map_err(|_| bad())?;
        return parse_float(format!("{:.3}", x).as_bytes());
    }
    if fp.len() <= 3 && v[0] != b'+' {
        // PDB writers print zero without a sign ("-0.000" -> "0.000")
        return parse_float(v).map(|r| if r == 0.0 { 0.0 } else { r });
    }
    // decimal rounding to 3 places
    let mut digits: Vec<u8> = ip.to_vec();
    digits.extend_from_slice(&fp[..fp.len().min(3)]);
    while digits.len() < ip.len() + 3 {
        digits.push(b'0');
    }
    let tie = fp.len() > 3 && fp[3] == b'5' && fp[4..].iter().all(|&c| c == b'0');
    if fp.len() > 3 && fp[3] >= b'5' && !(neg && tie) {
        let mut k = digits.len();
        loop {
            if k == 0 {
                digits.insert(0, b'1');
                break;
            }
            k -= 1;
            if digits[k] == b'9' {
                digits[k] = b'0';
            } else {
                digits[k] += 1;
                break;
            }
        }
    }
    let n = digits.len();
    let mut t = Vec::with_capacity(n + 2);
    // a value that rounds to zero is written without a sign
    if neg && digits.iter().any(|&c| c != b'0') {
        t.push(b'-');
    }
    if n == 3 {
        t.push(b'0');
    }
    t.extend_from_slice(&digits[..n - 3]);
    t.push(b'.');
    t.extend_from_slice(&digits[n - 3..]);
    parse_float(&t)
}

const MONTHS: [&str; 12] = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"];

#[derive(Default)]
struct Meta {
    id: Vec<u8>,
    keywords: Vec<u8>,
    date: Vec<u8>,
    polymer_entities: Vec<Vec<u8>>,
    have_entity: bool,
    ssbonds: Vec<[Vec<u8>; 6]>,
}

fn pdb_date(d: &[u8]) -> String {
    // 2023-01-12 -> 12-JAN-23
    let s = String::from_utf8_lossy(d);
    let parts: Vec<&str> = s.split('-').collect();
    if parts.len() == 3 && parts[0].len() == 4 {
        if let Ok(mo) = parts[1].parse::<usize>() {
            if (1..=12).contains(&mo) {
                return format!("{}-{}-{}", parts[2], MONTHS[mo - 1], &parts[0][2..]);
            }
        }
    }
    String::new()
}

struct AtomCols {
    group: Option<usize>,
    type_symbol: Option<usize>,
    atom_id: Option<usize>,
    alt: Option<usize>,
    comp: Option<usize>,
    asym: Option<usize>,
    entity: Option<usize>,
    label_seq: Option<usize>,
    seq: Option<usize>,
    icode: Option<usize>,
    x: Option<usize>,
    y: Option<usize>,
    z: Option<usize>,
    model: Option<usize>,
}

fn col(tags: &[&[u8]], name: &[u8]) -> Option<usize> {
    tags.iter().position(|t| t.eq_ignore_ascii_case(name))
}

/// short chain ids: single-character auth_asym_id values are used as is,
/// longer ones are mapped to free single characters in order of appearance
struct ChainMap {
    map: Vec<(Vec<u8>, u8)>,
    used: [bool; 256],
}

impl ChainMap {
    fn get(&mut self, name: &[u8]) -> u8 {
        if name.len() == 1 {
            return name[0];
        }
        if let Some(e) = self.map.iter().find(|e| e.0 == name) {
            return e.1;
        }
        const POOL: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
        let c = POOL.iter().copied().find(|&c| !self.used[c as usize]).unwrap_or(b'?');
        self.used[c as usize] = true;
        self.map.push((name.to_vec(), c));
        c
    }
}

pub fn read_cif(data: &[u8]) -> Result<Protein> {
    let mut lx = Lexer { d: data, p: 0 };
    let mut meta = Meta::default();
    let mut b = Builder::new();
    let mut atoms_done = false;
    let mut chains = ChainMap { map: Vec::new(), used: [false; 256] };
    // pre-scan single-char chain names so mapped long names never collide
    let mut pending: Option<Tok> = None;
    let mut blocks = 0;
    let mut atom_flat: Vec<(&[u8], bool)> = Vec::new();
    let mut atom_tags: Vec<&[u8]> = Vec::new();
    // key-value (non-loop) _struct_conn / _entity blocks form a single row
    type KvBlock<'a> = (Vec<&'a [u8]>, Vec<(&'a [u8], bool)>);
    let mut kv_conn: KvBlock<'_> = (Vec::new(), Vec::new());
    let mut kv_entity: KvBlock<'_> = (Vec::new(), Vec::new());

    loop {
        let t = match pending.take().or_else(|| lx.next()) {
            None => break,
            Some(t) => t,
        };
        match t {
            Tok::Data => {
                blocks += 1;
                if blocks > 1 {
                    break; // first data block only
                }
            }
            Tok::Tag(tag) => {
                let v = match lx.next() {
                    Some(Tok::Val(v, q)) => (v, q),
                    other => {
                        pending = other;
                        continue;
                    }
                };
                let cat = category(tag);
                if cat.eq_ignore_ascii_case(b"_struct_conn") {
                    kv_conn.0.push(tag);
                    kv_conn.1.push(v);
                    continue;
                }
                if cat.eq_ignore_ascii_case(b"_entity") {
                    kv_entity.0.push(tag);
                    kv_entity.1.push(v);
                }
                single_item(&mut meta, tag, v.0, v.1);
            }
            Tok::Loop => {
                let mut tags: Vec<&[u8]> = Vec::new();
                let mut nt = lx.next();
                while let Some(Tok::Tag(tg)) = nt {
                    tags.push(tg);
                    nt = lx.next();
                }
                let ncol = tags.len();
                let mut flat: Vec<(&[u8], bool)> = Vec::new();
                let cat = tags.first().map(|t| category(t)).unwrap_or(b"");
                let keep = cat.eq_ignore_ascii_case(b"_atom_site")
                    || cat.eq_ignore_ascii_case(b"_struct_conn")
                    || cat.eq_ignore_ascii_case(b"_entity")
                    || cat.eq_ignore_ascii_case(b"_struct_keywords")
                    || cat.eq_ignore_ascii_case(b"_pdbx_database_status")
                    || cat.eq_ignore_ascii_case(b"_entry");
                while let Some(Tok::Val(v, q)) = nt {
                    if keep && ncol > 0 {
                        flat.push((v, q));
                    }
                    nt = lx.next();
                }
                pending = nt;
                if !keep || ncol == 0 {
                    continue;
                }
                flat.truncate(flat.len() / ncol * ncol);
                let rows: Vec<&[(&[u8], bool)]> = flat.chunks(ncol).collect();
                if cat.eq_ignore_ascii_case(b"_atom_site") {
                    if !atoms_done {
                        atom_tags = tags;
                        drop(rows);
                        atom_flat = flat;
                        atoms_done = true;
                    }
                } else {
                    for r in &rows {
                        for (k, tg) in tags.iter().enumerate() {
                            if cat.eq_ignore_ascii_case(b"_struct_conn") {
                                continue;
                            }
                            single_item(&mut meta, tg, r[k].0, r[k].1);
                            if !cat.eq_ignore_ascii_case(b"_entity") {
                                // only the first row of other categories matters
                            }
                        }
                        if cat.eq_ignore_ascii_case(b"_entity") {
                            entity_row(&mut meta, &tags, r);
                        }
                    }
                    if cat.eq_ignore_ascii_case(b"_struct_conn") {
                        struct_conn_rows(&mut meta, &tags, &rows);
                    }
                }
            }
            _ => {}
        }
    }
    if !atoms_done {
        return err("mmCIF: no _atom_site loop");
    }
    if !kv_conn.0.is_empty() {
        struct_conn_rows(&mut meta, &kv_conn.0, &[&kv_conn.1[..]]);
    }
    if !kv_entity.0.is_empty() {
        entity_row(&mut meta, &kv_entity.0, &kv_entity.1);
    }
    let atom_rows: Vec<&[(&[u8], bool)]> = atom_flat.chunks(atom_tags.len()).collect();

    // HEADER as written by a PDB converter, then trimmed by DSSP
    if !meta.id.is_empty() || !meta.keywords.is_empty() {
        let kw = String::from_utf8_lossy(&meta.keywords).to_ascii_uppercase();
        let kw: String = kw.chars().take(40).collect();
        let line = format!(
            "HEADER    {:<40}{:<9}   {:<4}",
            kw,
            pdb_date(&meta.date),
            String::from_utf8_lossy(&meta.id).chars().take(4).collect::<String>()
        );
        b.header(crate::util::trim(line.as_bytes()));
    }

    let c = AtomCols {
        group: col(&atom_tags, b"_atom_site.group_PDB"),
        type_symbol: col(&atom_tags, b"_atom_site.type_symbol"),
        atom_id: col(&atom_tags, b"_atom_site.auth_atom_id").or(col(&atom_tags, b"_atom_site.label_atom_id")),
        alt: col(&atom_tags, b"_atom_site.label_alt_id"),
        comp: col(&atom_tags, b"_atom_site.auth_comp_id").or(col(&atom_tags, b"_atom_site.label_comp_id")),
        asym: col(&atom_tags, b"_atom_site.auth_asym_id").or(col(&atom_tags, b"_atom_site.label_asym_id")),
        entity: col(&atom_tags, b"_atom_site.label_entity_id"),
        label_seq: col(&atom_tags, b"_atom_site.label_seq_id"),
        seq: col(&atom_tags, b"_atom_site.auth_seq_id").or(col(&atom_tags, b"_atom_site.label_seq_id")),
        icode: col(&atom_tags, b"_atom_site.pdbx_PDB_ins_code"),
        x: col(&atom_tags, b"_atom_site.Cartn_x"),
        y: col(&atom_tags, b"_atom_site.Cartn_y"),
        z: col(&atom_tags, b"_atom_site.Cartn_z"),
        model: col(&atom_tags, b"_atom_site.pdbx_PDB_model_num"),
    };
    let (Some(ci_atom), Some(ci_comp), Some(ci_asym), Some(ci_seq), Some(ci_x), Some(ci_y), Some(ci_z)) =
        (c.atom_id, c.comp, c.asym, c.seq, c.x, c.y, c.z)
    else {
        return err("mmCIF: _atom_site lacks required columns");
    };

    for r in &atom_rows {
        let a = r[ci_asym].0;
        if a.len() == 1 {
            chains.used[a[0] as usize] = true;
        }
    }

    // disulfides as SSBOND records (in _struct_conn order)
    for s in &meta.ssbonds {
        let ch1 = chains.get(&s[0]);
        let ch2 = chains.get(&s[3]);
        let seq = |v: &[u8]| -> Result<u16> { crate::util::lex_u16(v) };
        let ic = |v: &[u8]| if v.is_empty() || v == b"?" || v == b"." { b' ' } else { v[0] };
        b.ssbond(ch1, seq(&s[1])?, ic(&s[2]), ch2, seq(&s[4])?, ic(&s[5]));
    }

    let first_model = c.model.and_then(|m| atom_rows.first().map(|r| r[m].0));
    let mut open_polymer: Option<u8> = None;
    for r in &atom_rows {
        if let (Some(m), Some(fm)) = (c.model, first_model) {
            if r[m].0 != fm {
                break;
            }
        }
        let chain = chains.get(r[ci_asym].0);
        let polymer = match (c.entity, meta.have_entity) {
            (Some(e), true) => meta.polymer_entities.iter().any(|p| p.as_slice() == r[e].0),
            _ => c.label_seq.map(|k| !is_null(r[k].0, r[k].1)).unwrap_or_else(|| {
                c.group.map(|g| r[g].0 == b"ATOM").unwrap_or(true)
            }),
        };
        if let Some(pc) = open_polymer {
            if pc != chain || !polymer {
                if !b.is_terminated(pc) {
                    b.ter(pc)?;
                }
                open_polymer = None;
            }
        }
        if polymer {
            open_polymer = Some(chain);
        }
        if b.is_terminated(chain) {
            continue;
        }
        let element = c.type_symbol.map(|k| r[k].0).unwrap_or(b"");
        let name_raw = r[ci_atom].0;
        let mut name = [b' '; 4];
        if name_raw.len() >= 4 {
            name.copy_from_slice(&name_raw[..4]);
        } else if element.len() == 1 || element.is_empty() {
            name[1..1 + name_raw.len()].copy_from_slice(name_raw);
        } else {
            name[..name_raw.len()].copy_from_slice(name_raw);
        }
        let comp = r[ci_comp].0;
        let mut resname = [b' '; 4];
        // PDB columns 18-21: 3-letter names right-justified in 18-20
        if comp.len() >= 3 {
            let n = comp.len().min(4);
            resname[..n].copy_from_slice(&comp[..n]);
        } else {
            resname[3 - comp.len()..3].copy_from_slice(comp);
        }
        let alt = c.alt.map(|k| if is_null(r[k].0, r[k].1) || r[k].0.is_empty() { b' ' } else { r[k].0[0] }).unwrap_or(b' ');
        let seq = crate::util::lex_i16(r[ci_seq].0)?;
        let icode = c.icode.map(|k| if is_null(r[k].0, r[k].1) || r[k].0.is_empty() { b' ' } else { r[k].0[0] }).unwrap_or(b' ');
        let hydrogen = element.len() == 1 && (element[0] == b'H' || element[0] == b'h');
        b.atom(AtomRec {
            name,
            alt,
            resname,
            chain,
            seq,
            icode,
            loc: [coord(r[ci_x].0)?, coord(r[ci_y].0)?, coord(r[ci_z].0)?],
            hydrogen,
        })?;
    }
    if let Some(pc) = open_polymer {
        if !b.is_terminated(pc) {
            b.ter(pc)?;
        }
    }
    b.finish()
}

fn category(tag: &[u8]) -> &[u8] {
    match tag.iter().position(|&c| c == b'.') {
        Some(k) => &tag[..k],
        None => tag,
    }
}

fn single_item(meta: &mut Meta, tag: &[u8], v: &[u8], q: bool) {
    if is_null(v, q) {
        return;
    }
    if tag.eq_ignore_ascii_case(b"_entry.id") && meta.id.is_empty() {
        meta.id = v.to_vec();
    } else if tag.eq_ignore_ascii_case(b"_struct_keywords.pdbx_keywords") && meta.keywords.is_empty() {
        meta.keywords = v.to_vec();
    } else if tag.eq_ignore_ascii_case(b"_pdbx_database_status.recvd_initial_deposition_date") && meta.date.is_empty() {
        meta.date = v.to_vec();
    } else if tag.eq_ignore_ascii_case(b"_entity.type") {
        meta.have_entity = true;
    }
}

fn entity_row(meta: &mut Meta, tags: &[&[u8]], r: &[(&[u8], bool)]) {
    if let (Some(i), Some(t)) = (col(tags, b"_entity.id"), col(tags, b"_entity.type")) {
        meta.have_entity = true;
        if r[t].0.eq_ignore_ascii_case(b"polymer") {
            meta.polymer_entities.push(r[i].0.to_vec());
        }
    }
}

fn struct_conn_rows(meta: &mut Meta, tags: &[&[u8]], rows: &[&[(&[u8], bool)]]) {
    let g = |n: &[u8]| col(tags, n);
    let (Some(ty), Some(a1), Some(s1), Some(a2), Some(s2)) = (
        g(b"_struct_conn.conn_type_id"),
        g(b"_struct_conn.ptnr1_auth_asym_id"),
        g(b"_struct_conn.ptnr1_auth_seq_id"),
        g(b"_struct_conn.ptnr2_auth_asym_id"),
        g(b"_struct_conn.ptnr2_auth_seq_id"),
    ) else {
        return;
    };
    let i1 = g(b"_struct_conn.pdbx_ptnr1_PDB_ins_code");
    let i2 = g(b"_struct_conn.pdbx_ptnr2_PDB_ins_code");
    for r in rows {
        if !r[ty].0.eq_ignore_ascii_case(b"disulf") {
            continue;
        }
        let o = |k: Option<usize>| k.map(|k| r[k].0.to_vec()).unwrap_or_default();
        meta.ssbonds.push([r[a1].0.to_vec(), r[s1].0.to_vec(), o(i1), r[a2].0.to_vec(), r[s2].0.to_vec(), o(i2)]);
    }
}

/// true if the bytes look like mmCIF rather than PDB
pub fn looks_like_cif(d: &[u8]) -> bool {
    let mut p = 0;
    while p < d.len() && (ws(d[p]) || d[p] == b'#') {
        if d[p] == b'#' {
            while p < d.len() && d[p] != b'\n' {
                p += 1;
            }
        } else {
            p += 1;
        }
    }
    d.len() >= p + 5 && d[p..p + 5].eq_ignore_ascii_case(b"data_")
}
