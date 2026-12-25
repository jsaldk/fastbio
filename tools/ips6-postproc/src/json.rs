//! Minimal RFC 8259 JSON parser and string serializer using only `std`.

use std::fmt::Write as _;

pub type Result<T> = std::result::Result<T, String>;

/// Streaming cursor over a UTF-8 JSON byte slice.
pub struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    #[inline]
    pub fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    #[inline]
    pub fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    pub fn expect_byte(&mut self, expected: u8) -> Result<()> {
        self.skip_ws();
        match self.bytes.get(self.pos).copied() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(b) => Err(format!(
                "expected '{}' at byte {}, found '{}'",
                expected as char, self.pos, b as char
            )),
            None => Err(format!(
                "expected '{}' at byte {}, found EOF",
                expected as char, self.pos
            )),
        }
    }

    pub fn eat_byte(&mut self, expected: u8) -> bool {
        self.skip_ws();
        if self.bytes.get(self.pos).copied() == Some(expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    pub fn parse_null(&mut self) -> Result<()> {
        self.skip_ws();
        if self.bytes[self.pos..].starts_with(b"null") {
            self.pos += 4;
            Ok(())
        } else {
            Err(format!("expected null at byte {}", self.pos))
        }
    }

    /// Parses a JSON string into a caller-supplied buffer (reusing capacity).
    pub fn parse_string_into(&mut self, out: &mut String) -> Result<()> {
        self.skip_ws();
        self.expect_byte(b'"')?;
        out.clear();
        let mut start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                if start < self.pos {
                    let s = std::str::from_utf8(&self.bytes[start..self.pos])
                        .map_err(|e| format!("invalid utf-8 at byte {}: {}", start, e))?;
                    out.push_str(s);
                }
                self.pos += 1;
                return Ok(());
            } else if b == b'\\' {
                if start < self.pos {
                    let s = std::str::from_utf8(&self.bytes[start..self.pos])
                        .map_err(|e| format!("invalid utf-8 at byte {}: {}", start, e))?;
                    out.push_str(s);
                }
                self.pos += 1;
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| format!("unterminated escape at byte {}", self.pos))?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if !self.bytes[self.pos..].starts_with(b"\\u") {
                                return Err(format!(
                                    "missing low surrogate after \\u{:04X} at byte {}",
                                    code, self.pos
                                ));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(format!(
                                    "invalid low surrogate \\u{:04X} at byte {}",
                                    low, self.pos
                                ));
                            }
                            let combined = 0x10000
                                + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            let ch = char::from_u32(combined)
                                .ok_or_else(|| format!("invalid code point U+{:X}", combined))?;
                            out.push(ch);
                        } else {
                            let ch = char::from_u32(code as u32).ok_or_else(|| {
                                format!("invalid unicode scalar \\u{:04X}", code)
                            })?;
                            out.push(ch);
                        }
                    }
                    other => {
                        return Err(format!(
                            "invalid escape '\\{}' at byte {}",
                            other as char, self.pos
                        ))
                    }
                }
                start = self.pos;
            } else if b < 0x20 {
                return Err(format!(
                    "unescaped control byte 0x{:02X} at byte {}",
                    b, self.pos
                ));
            } else {
                self.pos += 1;
            }
        }
        Err(format!("unterminated string starting at byte {}", start))
    }

    pub fn parse_opt_string_into(&mut self, out: &mut String) -> Result<bool> {
        self.skip_ws();
        match self.peek() {
            Some(b'n') => {
                self.parse_null()?;
                out.clear();
                Ok(false)
            }
            Some(b'"') => {
                self.parse_string_into(out)?;
                Ok(true)
            }
            Some(b) => Err(format!(
                "expected string or null at byte {}, found '{}'",
                self.pos, b as char
            )),
            None => Err(format!("expected string or null at byte {}, found EOF", self.pos)),
        }
    }

    fn parse_hex4(&mut self) -> Result<u16> {
        if self.pos + 4 > self.bytes.len() {
            return Err(format!("truncated \\u escape at byte {}", self.pos));
        }
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| format!("non-utf8 \\u escape at byte {}", self.pos))?;
        let val = u16::from_str_radix(s, 16)
            .map_err(|_| format!("invalid hex '{}' in \\u escape at byte {}", s, self.pos))?;
        self.pos += 4;
        Ok(val)
    }

    pub fn parse_u32(&mut self) -> Result<u32> {
        self.skip_ws();
        let start = self.pos;
        if let Some(b'-') = self.peek() {
            return Err(format!("unexpected negative integer at byte {}", self.pos));
        }
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(format!("expected unsigned integer at byte {}", self.pos));
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).unwrap();
        s.parse::<u32>()
            .map_err(|e| format!("invalid u32 '{}' at byte {}: {}", s, start, e))
    }

    /// Skips any valid JSON value (used for forward-compatibility with extra fields).
    pub fn skip_value(&mut self) -> Result<()> {
        self.skip_ws();
        match self.peek() {
            Some(b'"') => {
                let mut scratch = String::new();
                self.parse_string_into(&mut scratch)
            }
            Some(b'{') => {
                self.pos += 1;
                self.skip_ws();
                if self.eat_byte(b'}') {
                    return Ok(());
                }
                let mut scratch = String::new();
                loop {
                    self.parse_string_into(&mut scratch)?;
                    self.expect_byte(b':')?;
                    self.skip_value()?;
                    if self.eat_byte(b',') {
                        continue;
                    }
                    self.expect_byte(b'}')?;
                    return Ok(());
                }
            }
            Some(b'[') => {
                self.pos += 1;
                self.skip_ws();
                if self.eat_byte(b']') {
                    return Ok(());
                }
                loop {
                    self.skip_value()?;
                    if self.eat_byte(b',') {
                        continue;
                    }
                    self.expect_byte(b']')?;
                    return Ok(());
                }
            }
            Some(b't') => {
                if self.bytes[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(())
                } else {
                    Err(format!("invalid literal at byte {}", self.pos))
                }
            }
            Some(b'f') => {
                if self.bytes[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(())
                } else {
                    Err(format!("invalid literal at byte {}", self.pos))
                }
            }
            Some(b'n') => self.parse_null(),
            Some(b'-') | Some(b'0'..=b'9') => {
                while let Some(b) = self.peek() {
                    if matches!(b, b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                Ok(())
            }
            Some(b) => Err(format!("unexpected byte '{}' at {}", b as char, self.pos)),
            None => Err(format!("unexpected EOF at {}", self.pos)),
        }
    }
}

/// Appends a JSON-quoted and escaped string to `out`.
pub fn write_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Appends either a JSON-quoted string or `null`.
pub fn write_opt_json_string(out: &mut String, s: Option<&str>) {
    match s {
        Some(val) => write_json_string(out, val),
        None => out.push_str("null"),
    }
}
