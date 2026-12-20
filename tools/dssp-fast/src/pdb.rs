//! PDB-format reader: line dispatch in exactly the order of DSSP 2.0.4's
//! `MProtein::MProtein(istream&)`, feeding the shared [`Builder`].

use crate::model::{AtomRec, Builder, Protein};
use crate::util::{at, lex_i16, lex_u16, lex_u32, parse_float, substr, trim, Result};

#[inline]
fn starts(line: &[u8], p: &[u8]) -> bool {
    line.len() >= p.len() && &line[..p.len()] == p
}

/// MapElement(line.substr(76, 2)) == kHydrogen (any failure means "unknown")
#[inline]
fn is_hydrogen(line: &[u8]) -> bool {
    match substr(line, 76, 2) {
        Ok(e) => {
            let t = trim(e);
            t.len() == 1 && (t[0] == b'H' || t[0] == b'h')
        }
        Err(_) => false,
    }
}

fn parse_atom(line: &[u8]) -> Result<AtomRec> {
    lex_u32(trim(substr(line, 6, 5)?))?;
    let mut name = [0u8; 4];
    let src = substr(line, 12, 4)?;
    name[..src.len()].copy_from_slice(src);
    let alt = at(line, 16);
    let mut resname = [0u8; 4];
    let src = substr(line, 17, 4)?;
    resname[..src.len()].copy_from_slice(src);
    let chain = at(line, 21);
    let seq = lex_i16(trim(substr(line, 22, 4)?))?;
    let icode = at(line, 26);
    let x = parse_float(substr(line, 30, 8)?)?;
    let y = parse_float(substr(line, 38, 8)?)?;
    let z = parse_float(substr(line, 46, 8)?)?;
    parse_float(substr(line, 54, 6)?)?;
    parse_float(substr(line, 60, 6)?)?;
    Ok(AtomRec { name, alt, resname, chain, seq, icode, loc: [x, y, z], hydrogen: is_hydrogen(line) })
}

extern "C" {
    fn memchr(s: *const std::ffi::c_void, c: std::ffi::c_int, n: usize) -> *const std::ffi::c_void;
}

/// Lines split at '\n' (same pieces as `split`), using libc's vectorised memchr.
struct Lines<'a> {
    d: &'a [u8],
    pos: usize,
    done: bool,
}

impl<'a> Iterator for Lines<'a> {
    type Item = &'a [u8];
    #[inline]
    fn next(&mut self) -> Option<&'a [u8]> {
        if self.done {
            return None;
        }
        let d = self.d;
        let s = self.pos;
        let rest = &d[s..];
        let p = unsafe { memchr(rest.as_ptr() as *const _, b'\n' as _, rest.len()) };
        if p.is_null() {
            self.done = true;
            return Some(rest);
        }
        let e = s + (p as usize - rest.as_ptr() as usize);
        self.pos = e + 1;
        Some(&d[s..e])
    }
}

pub fn read_pdb(data: &[u8]) -> Result<Protein> {
    let mut b = Builder::new();
    for line in (Lines { d: data, pos: 0, done: false }) {
        if line.is_empty() {
            continue;
        }
        match line[0] {
            b'A' => {
                if starts(line, b"ATOM  ") {
                    if b.is_terminated(at(line, 21)) {
                        continue;
                    }
                    b.atom(parse_atom(line)?)?;
                } else if starts(line, b"AUTHOR") {
                    b.author(trim(line));
                }
            }
            b'H' => {
                if starts(line, b"HETATM") {
                    if b.is_terminated(at(line, 21)) {
                        continue;
                    }
                    b.atom(parse_atom(line)?)?;
                } else if starts(line, b"HEADER") {
                    b.header(trim(line));
                }
            }
            b'T' => {
                if starts(line, b"TER   ") {
                    let ch = at(line, 21);
                    if b.is_terminated(ch) {
                        continue;
                    }
                    b.ter(ch)?;
                }
            }
            b'C' => {
                if starts(line, b"COMPND") {
                    b.compound(trim(line));
                }
            }
            b'S' => {
                if starts(line, b"SOURCE") {
                    b.source(trim(line));
                } else if starts(line, b"SSBOND") {
                    let c1 = at(line, 15);
                    let s1 = lex_u16(trim(substr(line, 16, 5)?))?;
                    let i1 = at(line, 21);
                    let c2 = at(line, 29);
                    let s2 = lex_u16(trim(substr(line, 30, 5)?))?;
                    let i2 = at(line, 35);
                    b.ssbond(c1, s1, i1, c2, s2, i2);
                }
            }
            b'M' => {
                if starts(line, b"MODEL") {
                    b.model();
                }
            }
            b'E' => {
                if starts(line, b"ENDMDL") && b.endmdl() {
                    break;
                }
            }
            _ => {}
        }
    }
    b.finish()
}
