use std::borrow::Cow;
use std::io::{self, Read, Write};
use std::time::Instant;

#[inline]
fn space(b: u8) -> bool {
    b == b' ' || (9..=13).contains(&b)
}

// Check ASCII edges directly. A non-ASCII edge may be a Unicode space,
// so ask str to handle it before ever slicing within a code point.
#[inline]
fn trim<const OP: u8>(s: &str) -> &str {
    let a = s.as_bytes();
    let (mut i, mut j) = (0, a.len());
    if OP != 2 {
        while i < j && space(a[i]) { i += 1; }
    }
    if OP != 1 {
        while i < j && space(a[j-1]) { j -= 1; }
    }
    if i < j && ((OP != 2 && !a[i].is_ascii()) || (OP != 1 && !a[j-1].is_ascii())) {
        return stock::<OP>(&s[i..j]);
    }
    &s[i..j]
}

#[inline]
fn stock<const OP: u8>(s: &str) -> &str {
    match OP {
        0 => s.trim(),
        1 => s.trim_start(),
        _ => s.trim_end(),
    }
}

fn emit(dst: &mut Vec<u8>, bytes: &[u8]) {
    dst.extend_from_slice(&u16::try_from(bytes.len()).unwrap().to_le_bytes());
    dst.extend_from_slice(bytes);
}

fn process<const OP: u8, const VAR: u8>(fields: &[&str], out: &mut Vec<u8>) {
    for &s in fields {
        if OP == 3 {
            match VAR {
                0 => emit(out, s.to_ascii_lowercase().as_bytes()),
                1 => {
                    let mut data = s.to_owned();
                    data.make_ascii_lowercase();
                    emit(out, data.as_bytes());
                }
                _ => {
                    out.extend_from_slice(&(s.len() as u16).to_le_bytes());
                    out.extend(s.bytes().map(|b| b.to_ascii_lowercase()));
                }
            }
        } else {
            let t = match VAR {
                0 => stock::<OP>(s),
                1 => {
                    let b = s.as_bytes();
                    if !b.is_empty() && b[0] > 32 && b[0] < 128 &&
                        b[b.len()-1] > 32 && b[b.len()-1] < 128 { s }
                    else { stock::<OP>(s) }
                }
                _ => trim::<OP>(s),
            };
            emit(out, t.as_bytes());
        }
    }
}

fn run<const VAR: u8>(src: &[u8], dst: &mut Vec<u8>) -> u128 {
    let mut fields = Vec::new();
    let mut rest = &src[1..];
    while let Some((&n, tail)) = rest.split_first() {
        let (field, end) = tail.split_at(n as usize);
        fields.push(field);
        rest = end;
    }
    if src[0] == 4 {
        let start = Instant::now();
        for field in fields.iter().copied() {
            let value = match VAR {
                0 => String::from_utf8_lossy(field),
                1 if field.is_ascii() => Cow::Borrowed(std::str::from_utf8(field).unwrap()),
                1 => String::from_utf8_lossy(field),
                _ => std::str::from_utf8(field).map(Cow::Borrowed)
                    .unwrap_or_else(|_| String::from_utf8_lossy(field)),
            };
            emit(dst, value.as_bytes());
        }
        return start.elapsed().as_nanos();
    }
    let text = fields.iter().map(|s| std::str::from_utf8(s).unwrap()).collect::<Vec<_>>();
    let start = Instant::now();
    match src[0] {
        0 => process::<0, VAR>(&text, dst),
        1 => process::<1, VAR>(&text, dst),
        2 => process::<2, VAR>(&text, dst),
        3 => process::<3, VAR>(&text, dst),
        _ => unreachable!(),
    }
    start.elapsed().as_nanos()
}

fn main() {
    let mut data = Vec::new();
    io::stdin().read_to_end(&mut data).unwrap();
    let mut out = Vec::with_capacity(data.len() * 4);
    let elapsed = match std::env::args().nth(1).as_deref() {
        Some("original") => run::<0>(&data, &mut out),
        Some("direct") => run::<1>(&data, &mut out),
        Some("backport") => run::<2>(&data, &mut out),
        _ => panic!("expected original, direct or backport"),
    };
    eprintln!("{elapsed}");
    io::stdout().write_all(&out).unwrap();
}

#[test]
fn every_unicode_scalar_at_either_edge() {
    for c in (0..=0x10ffff).filter_map(char::from_u32) {
        for s in [format!(" {c}a{c}\t"), format!("{c}"), format!("\t{c}  {c}")] {
            assert_eq!(trim::<0>(&s), s.trim());
            assert_eq!(trim::<1>(&s), s.trim_start());
            assert_eq!(trim::<2>(&s), s.trim_end());
        }
    }
}
