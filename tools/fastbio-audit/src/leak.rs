const MIN_STR_LEN: usize = 4;
const MAX_SAMPLES: usize = 5;
const MAX_SAMPLE_LEN: usize = 120;
const XOR_KEY: u8 = 0x5A;

// XOR-encoded so this binary does not match its own default leak pattern list.
const DEFAULT_PATTERNS_XOR: &[&[u8]] = &[
    &[0x30, 0x28, 0x29, 0x22],
    &[0x34, 0x20, 0x39, 0x35, 0x28, 0x2a],
    &[0x75, 0x20, 0x75, 0x32, 0x35, 0x37, 0x3f],
    &[0x75, 0x20, 0x75, 0x38, 0x33, 0x35],
    &[0x3d, 0x28, 0x3f, 0x3f, 0x34, 0x77, 0x39, 0x36, 0x2f, 0x29, 0x2e, 0x3f, 0x28, 0x33, 0x34, 0x3d],
    &[0x2a, 0x2f, 0x37, 0x3b],
    &[0x31, 0x35, 0x3b, 0x36, 0x3b],
    &[0x2a, 0x33, 0x31, 0x3b],
    &[0x29, 0x36, 0x2f, 0x28, 0x37, 0x77, 0x3d, 0x2a, 0x2f],
];

pub struct PatternMatcher {
    needles: Vec<Vec<u8>>,
    first_byte: [bool; 256],
}

impl PatternMatcher {
    pub fn default_patterns() -> Self {
        let mut needles = Vec::with_capacity(DEFAULT_PATTERNS_XOR.len());
        for enc in DEFAULT_PATTERNS_XOR {
            let dec: Vec<u8> = enc.iter().map(|b| b ^ XOR_KEY).collect();
            needles.push(dec);
        }
        Self::from_needles(needles)
    }

    pub fn from_spec(spec: &str) -> Self {
        let sep = if spec.contains('|') { '|' } else { ',' };
        let needles: Vec<Vec<u8>> = spec
            .split(sep)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.bytes().map(|b| b.to_ascii_lowercase()).collect())
            .collect();
        Self::from_needles(needles)
    }

    fn from_needles(needles: Vec<Vec<u8>>) -> Self {
        let mut first_byte = [false; 256];
        for n in &needles {
            if let Some(&b) = n.first() {
                first_byte[b as usize] = true;
                first_byte[b.to_ascii_uppercase() as usize] = true;
            }
        }
        Self { needles, first_byte }
    }

    #[inline]
    pub fn matches_ascii_ci(&self, hay: &[u8]) -> bool {
        if self.needles.is_empty() || hay.len() < MIN_STR_LEN {
            return false;
        }
        let mut i = 0;
        let len = hay.len();
        while i < len {
            if self.first_byte[hay[i] as usize] {
                for n in &self.needles {
                    let nlen = n.len();
                    if i + nlen <= len && eq_ascii_ci(&hay[i..i + nlen], n) {
                        return true;
                    }
                }
            }
            i += 1;
        }
        false
    }
}

#[inline]
fn eq_ascii_ci(a: &[u8], lower_needle: &[u8]) -> bool {
    a.iter()
        .zip(lower_needle.iter())
        .all(|(&x, &y)| x.to_ascii_lowercase() == y)
}

#[inline]
fn is_gnu_strings_printable(b: u8) -> bool {
    (0x20..=0x7e).contains(&b) || b == 0x09
}

pub struct LeakScanner<'a> {
    matcher: &'a PatternMatcher,
    cur: Vec<u8>,
    pub count: usize,
    pub samples: Vec<String>,
}

impl<'a> LeakScanner<'a> {
    pub fn new(matcher: &'a PatternMatcher) -> Self {
        Self {
            matcher,
            cur: Vec::new(),
            count: 0,
            samples: Vec::new(),
        }
    }

    #[inline]
    fn check_current(&mut self) {
        if self.cur.len() >= MIN_STR_LEN && self.matcher.matches_ascii_ci(&self.cur) {
            self.count += 1;
            if self.samples.len() < MAX_SAMPLES {
                let take = self.cur.len().min(MAX_SAMPLE_LEN);
                let mut s = String::from_utf8_lossy(&self.cur[..take]).into_owned();
                if self.cur.len() > MAX_SAMPLE_LEN {
                    s.push_str("...");
                }
                self.samples.push(s);
            }
        }
        self.cur.clear();
    }

    pub fn update(&mut self, chunk: &[u8]) {
        if !self.cur.is_empty() {
            let mut pos = 0;
            while pos < chunk.len() && is_gnu_strings_printable(chunk[pos]) {
                self.cur.push(chunk[pos]);
                pos += 1;
            }
            if pos < chunk.len() {
                self.check_current();
            } else {
                return;
            }
            self.scan_slice(&chunk[pos + 1..]);
        } else {
            self.scan_slice(chunk);
        }
    }

    fn scan_slice(&mut self, slice: &[u8]) {
        let len = slice.len();
        let mut i = 0;
        while i < len {
            if !is_gnu_strings_printable(slice[i]) {
                i += 1;
                continue;
            }
            let start = i;
            i += 1;
            while i < len && is_gnu_strings_printable(slice[i]) {
                i += 1;
            }
            let run = &slice[start..i];
            if i == len {
                self.cur.extend_from_slice(run);
                break;
            }
            if run.len() >= MIN_STR_LEN && self.matcher.matches_ascii_ci(run) {
                self.count += 1;
                if self.samples.len() < MAX_SAMPLES {
                    let take = run.len().min(MAX_SAMPLE_LEN);
                    let mut s = String::from_utf8_lossy(&run[..take]).into_owned();
                    if run.len() > MAX_SAMPLE_LEN {
                        s.push_str("...");
                    }
                    self.samples.push(s);
                }
            }
            i += 1;
        }
    }

    pub fn finish(&mut self) {
        if !self.cur.is_empty() {
            self.check_current();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{LeakScanner, PatternMatcher};

    #[test]
    fn default_pattern_matches_ci_and_counts_per_string() {
        let m = PatternMatcher::default_patterns();
        let mut s = LeakScanner::new(&m);
        let p_a = String::from_utf8(
            super::DEFAULT_PATTERNS_XOR[5].iter().map(|b| (b ^ super::XOR_KEY).to_ascii_uppercase()).collect(),
        ).unwrap();
        let p_b = String::from_utf8(
            super::DEFAULT_PATTERNS_XOR[3].iter().map(|b| (b ^ super::XOR_KEY).to_ascii_uppercase()).collect(),
        ).unwrap();
        let sample1 = format!("{p_a} {}", p_a.to_ascii_lowercase());
        let sample2 = format!("{p_b}/x");
        let data = format!("\x00foo\x00{sample1}\x00ab\x00{sample2}\x00clean_string\x00");
        s.update(data.as_bytes());
        s.finish();
        assert_eq!(s.count, 2);
        assert_eq!(s.samples, vec![sample1, sample2]);
    }

    #[test]
    fn handles_chunk_boundaries() {
        let m = PatternMatcher::from_spec("alpha|beta");
        let mut s = LeakScanner::new(&m);
        s.update(b"\x00pre_al");
        s.update(b"pha_post\x00ok\x00be");
        s.update(b"ta123");
        s.finish();
        assert_eq!(s.count, 2);
        assert_eq!(s.samples, vec!["pre_alpha_post", "beta123"]);
    }
}
