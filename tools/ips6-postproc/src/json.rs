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

/// Ordered RFC 8259 JSON value that preserves raw number lexemes for exact round-tripping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    pub fn opt_string(s: Option<&str>) -> Self {
        match s {
            Some(val) => Self::String(val.to_string()),
            None => Self::Null,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&[(String, JsonValue)]> {
        match self {
            Self::Object(entries) => Some(entries.as_slice()),
            _ => None,
        }
    }

    pub fn as_object_mut(&mut self) -> Option<&mut Vec<(String, JsonValue)>> {
        match self {
            Self::Object(entries) => Some(entries),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    pub fn as_array_mut(&mut self) -> Option<&mut Vec<JsonValue>> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        self.as_object()?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    pub fn get_mut(&mut self, key: &str) -> Option<&mut JsonValue> {
        self.as_object_mut()?
            .iter_mut()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    pub fn set(&mut self, key: &str, value: JsonValue) {
        if let Some(entries) = self.as_object_mut() {
            if let Some((_, slot)) = entries.iter_mut().find(|(k, _)| k == key) {
                *slot = value;
            } else {
                entries.push((key.to_string(), value));
            }
        }
    }
}

/// Parses a single RFC 8259 JSON value and rejects trailing non-whitespace bytes.
pub fn parse_json(bytes: &[u8]) -> Result<JsonValue> {
    let mut cur = Cursor::new(bytes);
    let value = cur.parse_value()?;
    cur.skip_ws();
    if let Some(b) = cur.peek() {
        return Err(format!(
            "trailing byte '{}' after JSON value at byte {}",
            b as char, cur.pos
        ));
    }
    Ok(value)
}

impl<'a> Cursor<'a> {
    pub fn parse_value(&mut self) -> Result<JsonValue> {
        self.skip_ws();
        match self.peek() {
            Some(b'n') => {
                self.parse_null()?;
                Ok(JsonValue::Null)
            }
            Some(b't') => {
                if self.bytes[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(JsonValue::Bool(true))
                } else {
                    Err(format!("invalid literal at byte {}", self.pos))
                }
            }
            Some(b'f') => {
                if self.bytes[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(JsonValue::Bool(false))
                } else {
                    Err(format!("invalid literal at byte {}", self.pos))
                }
            }
            Some(b'"') => {
                let mut s = String::new();
                self.parse_string_into(&mut s)?;
                Ok(JsonValue::String(s))
            }
            Some(b'[') => {
                self.pos += 1;
                let mut items = Vec::new();
                if self.eat_byte(b']') {
                    return Ok(JsonValue::Array(items));
                }
                loop {
                    items.push(self.parse_value()?);
                    if self.eat_byte(b',') {
                        continue;
                    }
                    self.expect_byte(b']')?;
                    return Ok(JsonValue::Array(items));
                }
            }
            Some(b'{') => {
                self.pos += 1;
                let mut entries = Vec::new();
                if self.eat_byte(b'}') {
                    return Ok(JsonValue::Object(entries));
                }
                let mut key = String::new();
                loop {
                    self.parse_string_into(&mut key)?;
                    self.expect_byte(b':')?;
                    let val = self.parse_value()?;
                    entries.push((key.clone(), val));
                    if self.eat_byte(b',') {
                        continue;
                    }
                    self.expect_byte(b'}')?;
                    return Ok(JsonValue::Object(entries));
                }
            }
            Some(b'-') | Some(b'0'..=b'9') => {
                let start = self.pos;
                while let Some(b) = self.peek() {
                    if matches!(b, b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                let raw = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| format!("invalid number bytes at {}", start))?;
                Ok(JsonValue::Number(raw.to_string()))
            }
            Some(b) => Err(format!("unexpected byte '{}' at {}", b as char, self.pos)),
            None => Err(format!("unexpected EOF at {}", self.pos)),
        }
    }
}

/// Serializes a [`JsonValue`] in compact RFC 8259 form.
pub fn write_json(out: &mut String, value: &JsonValue) {
    match value {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(true) => out.push_str("true"),
        JsonValue::Bool(false) => out.push_str("false"),
        JsonValue::Number(raw) => out.push_str(raw),
        JsonValue::String(s) => write_json_string(out, s),
        JsonValue::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json(out, item);
            }
            out.push(']');
        }
        JsonValue::Object(entries) => {
            out.push('{');
            for (i, (k, v)) in entries.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json_string(out, k);
                out.push(':');
                write_json(out, v);
            }
            out.push('}');
        }
    }
}

/// Streams a JSON-quoted and escaped string directly to a writer.
pub fn write_json_string_to<W: std::io::Write>(out: &mut W, s: &str) -> std::io::Result<()> {
    out.write_all(b"\"")?;
    let bytes = s.as_bytes();
    let mut start = 0;
    for (i, &b) in bytes.iter().enumerate() {
        let esc: &[u8] = match b {
            b'"' => b"\\\"",
            b'\\' => b"\\\\",
            0x08 => b"\\b",
            0x0C => b"\\f",
            b'\n' => b"\\n",
            b'\r' => b"\\r",
            b'\t' => b"\\t",
            c if c < 0x20 => {
                if start < i {
                    out.write_all(&bytes[start..i])?;
                }
                let hex = b"0123456789abcdef";
                let esc = [
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    hex[(c >> 4) as usize],
                    hex[(c & 0x0f) as usize],
                ];
                out.write_all(&esc)?;
                start = i + 1;
                continue;
            }
            _ => continue,
        };
        if start < i {
            out.write_all(&bytes[start..i])?;
        }
        out.write_all(esc)?;
        start = i + 1;
    }
    if start < bytes.len() {
        out.write_all(&bytes[start..])?;
    }
    out.write_all(b"\"")
}

/// Streams a [`JsonValue`] in compact RFC 8259 form directly to a writer.
pub fn write_json_to<W: std::io::Write>(out: &mut W, value: &JsonValue) -> std::io::Result<()> {
    match value {
        JsonValue::Null => out.write_all(b"null"),
        JsonValue::Bool(true) => out.write_all(b"true"),
        JsonValue::Bool(false) => out.write_all(b"false"),
        JsonValue::Number(raw) => out.write_all(raw.as_bytes()),
        JsonValue::String(s) => write_json_string_to(out, s),
        JsonValue::Array(items) => {
            out.write_all(b"[")?;
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.write_all(b",")?;
                }
                write_json_to(out, item)?;
            }
            out.write_all(b"]")
        }
        JsonValue::Object(entries) => {
            out.write_all(b"{")?;
            for (i, (k, v)) in entries.iter().enumerate() {
                if i > 0 {
                    out.write_all(b",")?;
                }
                write_json_string_to(out, k)?;
                out.write_all(b":")?;
                write_json_to(out, v)?;
            }
            out.write_all(b"}")
        }
    }
}
