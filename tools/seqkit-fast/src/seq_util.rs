use crate::cli::GlobalOpts;
use regex::bytes::Regex;
use std::cmp::Ordering;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeqType {
    Dna,
    Rna,
    Protein,
    Unlimit,
}

impl SeqType {
    pub fn as_str(self) -> &'static str {
        match self {
            SeqType::Dna => "DNA",
            SeqType::Rna => "RNA",
            SeqType::Protein => "Protein",
            SeqType::Unlimit => "Unlimit",
        }
    }

    pub fn from_opt(s: &str) -> Result<Option<Self>, String> {
        match s.to_lowercase().as_str() {
            "auto" => Ok(None),
            "dna" => Ok(Some(SeqType::Dna)),
            "rna" => Ok(Some(SeqType::Rna)),
            "protein" => Ok(Some(SeqType::Protein)),
            "unlimit" => Ok(Some(SeqType::Unlimit)),
            other => Err(format!("invalid seq-type: {}", other)),
        }
    }
}

/// Guess sequence type from sequence prefix (matching SeqKit's DNA -> RNA -> Protein -> Unlimit order).
pub fn guess_seq_type(seq: &[u8], max_len: usize) -> SeqType {
    let slice = if max_len > 0 && seq.len() > max_len {
        &seq[..max_len]
    } else {
        seq
    };
    let mut is_dna = true;
    let mut is_rna = true;
    let mut is_prot = true;
    for &b in slice {
        let up = b.to_ascii_uppercase();
        if matches!(up, b'-' | b'.' | b' ' | b'\t' | b'\r' | b'\n') {
            continue;
        }
        if !matches!(
            up,
            b'A' | b'C' | b'G' | b'T' | b'N' | b'R' | b'Y' | b'M' | b'K' | b'W' | b'S' | b'B' | b'D' | b'H' | b'V'
        ) {
            is_dna = false;
        }
        if !matches!(
            up,
            b'A' | b'C' | b'G' | b'U' | b'N' | b'R' | b'Y' | b'M' | b'K' | b'W' | b'S' | b'B' | b'D' | b'H' | b'V'
        ) {
            is_rna = false;
        }
        if !matches!(up, b'A'..=b'Z' | b'*') {
            is_prot = false;
        }
        if !is_dna && !is_rna && !is_prot {
            return SeqType::Unlimit;
        }
    }
    if is_dna {
        SeqType::Dna
    } else if is_rna {
        SeqType::Rna
    } else if is_prot {
        SeqType::Protein
    } else {
        SeqType::Unlimit
    }
}

pub fn validate_seq(seq: &[u8], seq_type: SeqType) -> Result<(), String> {
    match seq_type {
        SeqType::Unlimit => Ok(()),
        SeqType::Dna => {
            for &b in seq {
                let up = b.to_ascii_uppercase();
                if !matches!(
                    up,
                    b'A' | b'C' | b'G' | b'T' | b'N' | b'R' | b'Y' | b'M' | b'K' | b'W' | b'S' | b'B' | b'D' | b'H' | b'V' | b'-' | b'.' | b' ' | b'\t'
                ) {
                    return Err(format!("seq: invalid DNA letter: {}", b as char));
                }
            }
            Ok(())
        }
        SeqType::Rna => {
            for &b in seq {
                let up = b.to_ascii_uppercase();
                if !matches!(
                    up,
                    b'A' | b'C' | b'G' | b'U' | b'N' | b'R' | b'Y' | b'M' | b'K' | b'W' | b'S' | b'B' | b'D' | b'H' | b'V' | b'-' | b'.' | b' ' | b'\t'
                ) {
                    return Err(format!("seq: invalid RNA letter: {}", b as char));
                }
            }
            Ok(())
        }
        SeqType::Protein => {
            for &b in seq {
                let up = b.to_ascii_uppercase();
                if !matches!(up, b'A'..=b'Z' | b'*' | b'-' | b'.' | b' ' | b'\t') {
                    return Err(format!("seq: invalid Protein letter: {}", b as char));
                }
            }
            Ok(())
        }
    }
}

pub enum IdParser {
    DefaultWhitespace,
    Ncbi,
    Custom(Regex),
}

impl IdParser {
    pub fn from_global(g: &GlobalOpts) -> Result<Self, String> {
        if g.id_ncbi {
            return Ok(IdParser::Ncbi);
        }
        if g.id_regexp == r"^(\S+)\s?" || g.id_regexp == r"^([^\s]+)\s?" {
            return Ok(IdParser::DefaultWhitespace);
        }
        let re = Regex::new(&g.id_regexp)
            .map_err(|e| format!("invalid --id-regexp '{}': {}", g.id_regexp, e))?;
        Ok(IdParser::Custom(re))
    }

    #[inline]
    pub fn parse_id<'a>(&self, name: &'a [u8]) -> &'a [u8] {
        match self {
            IdParser::DefaultWhitespace => {
                // Fast path: bytes up to first ASCII whitespace
                for (i, &b) in name.iter().enumerate() {
                    if b == b' ' || b == b'\t' || b == b'\r' || b == b'\n' {
                        return &name[..i];
                    }
                }
                name
            }
            IdParser::Ncbi => {
                // NCBI pattern: \|([^\|]+)\| (matches seqkit's --id-ncbi regexp `\|([^\|]+)\|`)
                // Actually seqkit's --id-ncbi uses `^gi\|[^\|]+\|[^\|]+\|([^\|]+)\|` or `\|([^\|]+)\|`?
                // Tested black-box: `gi|110645304|ref|NC_002516.2| Pseudomonas` -> `NC_002516.2`,
                // `sp|P12345|PROT_HUMAN desc` -> full header (only 2 pipes, < 4 pipes!).
                let mut pipe_positions = [0usize; 4];
                let mut count = 0;
                for (i, &b) in name.iter().enumerate() {
                    if b == b'|' {
                        pipe_positions[count] = i;
                        count += 1;
                        if count == 4 {
                            return &name[pipe_positions[2] + 1..pipe_positions[3]];
                        }
                    }
                }
                name
            }
            IdParser::Custom(re) => {
                if let Some(caps) = re.captures(name) {
                    if let Some(m) = caps.get(1) {
                        return m.as_bytes();
                    }
                    if let Some(m) = caps.get(0) {
                        return m.as_bytes();
                    }
                }
                name
            }
        }
    }

    /// Split header into (id, desc_without_leading_space) for headers that append suffix to ID.
    #[inline]
    pub fn split_id_desc<'a>(&self, name: &'a [u8]) -> (&'a [u8], &'a [u8]) {
        let id = self.parse_id(name);
        if let IdParser::DefaultWhitespace = self {
            if id.len() < name.len() {
                let rest = &name[id.len()..];
                let trimmed = rest.strip_prefix(b" ").unwrap_or(rest);
                return (id, trimmed);
            }
            return (id, b"");
        }
        (id, b"")
    }
}

/// Precomputed 10^(-q/10) table for Phred error-probability average quality.
pub fn phred_err_table() -> &'static [f64; 256] {
    static TBL: OnceLock<[f64; 256]> = OnceLock::new();
    TBL.get_or_init(|| {
        let mut t = [0.0f64; 256];
        for (q, slot) in t.iter_mut().enumerate() {
            *slot = 10.0f64.powf(-(q as f64) / 10.0);
        }
        t
    })
}

/// Error-probability-space average quality (matching SeqKit's AvgQual formula).
#[inline]
pub fn avg_qual_from_slice(qual: &[u8], ascii_base: u8) -> f64 {
    if qual.is_empty() {
        return 0.0;
    }
    let tbl = phred_err_table();
    let mut sum0 = 0.0f64;
    let mut sum1 = 0.0f64;
    let mut sum2 = 0.0f64;
    let mut sum3 = 0.0f64;
    let mut i = 0;
    let len = qual.len();
    while i + 4 <= len {
        sum0 += tbl[qual[i].saturating_sub(ascii_base) as usize];
        sum1 += tbl[qual[i + 1].saturating_sub(ascii_base) as usize];
        sum2 += tbl[qual[i + 2].saturating_sub(ascii_base) as usize];
        sum3 += tbl[qual[i + 3].saturating_sub(ascii_base) as usize];
        i += 4;
    }
    while i < len {
        sum0 += tbl[qual[i].saturating_sub(ascii_base) as usize];
        i += 1;
    }
    let mean = (sum0 + sum1 + sum2 + sum3) / (len as f64);
    if mean <= 0.0 {
        0.0
    } else {
        -10.0 * mean.log10()
    }
}

pub fn avg_qual_from_hist(hist: &[u64; 256], ascii_base: u8) -> f64 {
    let tbl = phred_err_table();
    let mut total_bases = 0u64;
    let mut sum = 0.0f64;
    for (byte_val, &cnt) in hist.iter().enumerate() {
        if cnt > 0 {
            total_bases += cnt;
            let q = (byte_val as u8).saturating_sub(ascii_base) as usize;
            sum += (cnt as f64) * tbl[q];
        }
    }
    if total_bases == 0 || sum <= 0.0 {
        return 0.0;
    }
    -10.0 * (sum / (total_bases as f64)).log10()
}

pub fn fq_encoding_offset(enc: &str) -> Result<u8, String> {
    match enc.to_lowercase().as_str() {
        "sanger" | "illumina-1.8+" => Ok(33),
        "solexa" | "illumina-1.3+" | "illumina-1.5+" => Ok(64),
        other => Err(format!("invalid fastq quality encoding: {}", other)),
    }
}

/// Parse SeqKit 1-based / negative region string "start:end" into 0-based [lo, hi) slice bounds.
pub fn parse_region_str(region: &str) -> Result<(i64, i64), String> {
    let parts: Vec<&str> = region.split(':').collect();
    if parts.len() != 2 {
        return Err(format!("invalid region '{}': expected start:end", region));
    }
    let s = parts[0]
        .parse::<i64>()
        .map_err(|_| format!("invalid region start in '{}'", region))?;
    let e = parts[1]
        .parse::<i64>()
        .map_err(|_| format!("invalid region end in '{}'", region))?;
    if s == 0 || e == 0 {
        return Err(format!("region coordinates are 1-based (cannot be 0): '{}'", region));
    }
    Ok((s, e))
}

/// Resolve 1-based / negative (s, e) against sequence length `len` into 0-based [start, end).
/// Matches SeqKit v2.8.0: negative coordinates that underflow below 1 yield None (never clamped to 1);
/// positive end coordinates exceeding `len` clamp to `len`.
pub fn resolve_region(len: usize, s: i64, e: i64) -> Option<(usize, usize)> {
    let l = len as i64;
    if l == 0 {
        return None;
    }
    let start_1 = if s > 0 { s } else { l + s + 1 };
    let end_1 = if e > 0 { e } else { l + e + 1 };
    if start_1 < 1 || end_1 < 1 || start_1 > l || start_1 > end_1 {
        return None;
    }
    let end_clamped = end_1.min(l);
    Some(((start_1 - 1) as usize, end_clamped as usize))
}

#[cfg(not(feature = "blood-backport"))]
/// Natural order comparison (e.g. seq1 < seq2 < seq10).
pub fn natural_cmp(a: &[u8], b: &[u8]) -> Ordering {
    let mut ia = 0;
    let mut ib = 0;
    while ia < a.len() && ib < b.len() {
        let ca = a[ia];
        let cb = b[ib];
        if ca.is_ascii_digit() && cb.is_ascii_digit() {
            let sa = ia;
            while ia < a.len() && a[ia].is_ascii_digit() {
                ia += 1;
            }
            let sb = ib;
            while ib < b.len() && b[ib].is_ascii_digit() {
                ib += 1;
            }
            let da = &a[sa..ia];
            let db = &b[sb..ib];
            // Strip leading zeros for numeric comparison
            let ta = da.iter().position(|&c| c != b'0').map(|p| &da[p..]).unwrap_or(b"");
            let tb = db.iter().position(|&c| c != b'0').map(|p| &db[p..]).unwrap_or(b"");
            match ta.len().cmp(&tb.len()).then_with(|| ta.cmp(tb)) {
                Ordering::Equal => {
                    // Tie-break by number of leading zeros if needed
                    if da.len() != db.len() {
                        return da.len().cmp(&db.len());
                    }
                }
                ord => return ord,
            }
        } else {
            if ca != cb {
                return ca.cmp(&cb);
            }
            ia += 1;
            ib += 1;
        }
    }
    a.len().cmp(&b.len())
}

#[cfg(feature = "blood-backport")]
/// Natural order comparison (e.g. seq1 < seq2 < seq10).
pub fn natural_cmp(a: &[u8], b: &[u8]) -> Ordering {
    // Equal digit runs always consume the same number of bytes, even with
    // zero padding. Only the run touching the first difference can matter.
    let n = a.len().min(b.len());
    let mut i = 0;
    while n - i >= 8 {
        let x = u64::from_le_bytes(a[i..i + 8].try_into().unwrap());
        let y = u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        if x != y {
            i += ((x ^ y).trailing_zeros() / 8) as usize;
            break;
        }
        i += 8;
    }
    while i < n && a[i] == b[i] {
        i += 1;
    }
    if i == n {
        return a.len().cmp(&b.len());
    }
    let (x, y) = (a[i], b[i]);
    if !x.is_ascii_digit() || !y.is_ascii_digit() {
        // Extending a shared number wins even against a larger non-digit.
        if i > 0 && a[i - 1].is_ascii_digit() && x.is_ascii_digit() != y.is_ascii_digit() {
            return x.is_ascii_digit().cmp(&y.is_ascii_digit());
        }
        return x.cmp(&y);
    }

    fn end(s: &[u8], mut p: usize) -> usize {
        while p < s.len() && s[p].is_ascii_digit() {
            p += 1;
        }
        p
    }
    let ea = end(a, i + 1);
    let eb = end(b, i + 1);
    if ea == eb {
        return x.cmp(&y);
    }
    let by_width = ea.cmp(&eb);
    let longer_first = if ea > eb { x } else { y };
    if longer_first != b'0' {
        return by_width;
    }
    // A longer suffix beginning with zero may still be a smaller number.
    // Check whether a nonzero digit has already appeared in this run.
    let mut p = i;
    while p > 0 && a[p - 1] == b'0' {
        p -= 1;
    }
    if p > 0 && a[p - 1].is_ascii_digit() {
        return by_width;
    }
    fn significant(digits: &[u8]) -> &[u8] {
        let zeros = digits.iter().take_while(|&&d| d == b'0').count();
        &digits[zeros..]
    }
    let sa = significant(&a[i..ea]);
    let sb = significant(&b[i..eb]);
    sa.len()
        .cmp(&sb.len())
        .then_with(|| sa.cmp(sb))
        .then(by_width)
}

/// Convert an IUPAC degenerate nucleotide pattern to a regex pattern string.
pub fn degenerate_to_regex(pat: &str, ignore_case: bool) -> String {
    let mut out = String::with_capacity(pat.len() * 4);
    if ignore_case {
        out.push_str("(?i)");
    }
    for ch in pat.chars() {
        let up = ch.to_ascii_uppercase();
        let is_lower = ch.is_ascii_lowercase();
        let class: Option<&str> = match up {
            'A' => Some("A"),
            'C' => Some("C"),
            'G' => Some("G"),
            'T' | 'U' => Some("[TU]"),
            'R' => Some("[AG]"),
            'Y' => Some("[CTU]"),
            'S' => Some("[CG]"),
            'W' => Some("[ATU]"),
            'K' => Some("[GTU]"),
            'M' => Some("[AC]"),
            'B' => Some("[CGTU]"),
            'D' => Some("[AGTU]"),
            'H' => Some("[ACTU]"),
            'V' => Some("[ACG]"),
            'N' => Some("[ACGTU]"),
            _ => None,
        };
        match class {
            Some(c) => {
                if ignore_case || !is_lower {
                    out.push_str(c);
                } else {
                    out.push_str(&c.to_ascii_lowercase());
                }
            }
            None => {
                out.push_str(&regex::escape(&ch.to_string()));
            }
        }
    }
    out
}

const IUPAC_MASK_LUT: [u8; 256] = {
    let mut t = [0u8; 256];
    t[b'A' as usize] = 0b0001; t[b'a' as usize] = 0b0001;
    t[b'C' as usize] = 0b0010; t[b'c' as usize] = 0b0010;
    t[b'G' as usize] = 0b0100; t[b'g' as usize] = 0b0100;
    t[b'T' as usize] = 0b1000; t[b't' as usize] = 0b1000;
    t[b'U' as usize] = 0b1000; t[b'u' as usize] = 0b1000;
    t[b'R' as usize] = 0b0101; t[b'r' as usize] = 0b0101;
    t[b'Y' as usize] = 0b1010; t[b'y' as usize] = 0b1010;
    t[b'S' as usize] = 0b0110; t[b's' as usize] = 0b0110;
    t[b'W' as usize] = 0b1001; t[b'w' as usize] = 0b1001;
    t[b'K' as usize] = 0b1100; t[b'k' as usize] = 0b1100;
    t[b'M' as usize] = 0b0011; t[b'm' as usize] = 0b0011;
    t[b'B' as usize] = 0b1110; t[b'b' as usize] = 0b1110;
    t[b'D' as usize] = 0b1101; t[b'd' as usize] = 0b1101;
    t[b'H' as usize] = 0b1011; t[b'h' as usize] = 0b1011;
    t[b'V' as usize] = 0b0111; t[b'v' as usize] = 0b0111;
    t[b'N' as usize] = 0b1111; t[b'n' as usize] = 0b1111;
    t
};

/// Check if IUPAC base `pat_b` matches concrete/IUPAC base `seq_b`.
#[inline(always)]
pub fn iupac_mask(b: u8) -> u8 {
    IUPAC_MASK_LUT[b as usize]
}

/// Build 4096-entry L1-resident IUPAC codon translation table for NCBI genetic code `transl_table`.
/// Index = (m0 << 8) | (m1 << 4) | m2 where m_i in 0..16 is the 4-bit IUPAC mask.
pub struct GeneticCode {
    pub table: Box<[u8; 4096]>,
    pub init_codons: [bool; 64],
}

fn ncbi_code_strings(id: i32) -> Result<(&'static [u8; 64], &'static [u8; 64]), String> {
    // Standard NCBI order: Base1 = T*16 C*16 A*16 G*16, Base2 = (T*4 C*4 A*4 G*4)*4, Base3 = (TCAG)*16
    match id {
        1 => Ok((
            b"FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
            b"---M------**--*----M---------------M----------------------------",
        )),
        2 => Ok((
            b"FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIMMTTTTNNKKSS**VVVVAAAADDEEGGGG",
            b"----------**--------------------MMMM----------**---M------------",
        )),
        3 => Ok((
            b"FFLLSSSSYY**CCWWTTTTPPPPHHQQRRRRIIMMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
            b"----------**----------------------MM---------------M------------",
        )),
        4 => Ok((
            b"FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
            b"--MM------**-------M------------MMMM---------------M------------",
        )),
        5 => Ok((
            b"FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIMMTTTTNNKKSSSSVVVVAAAADDEEGGGG",
            b"---M------**--------------------MMMM---------------M------------",
        )),
        6 => Ok((
            b"FFLLSSSSYYQQCC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
            b"--------------*--------------------M----------------------------",
        )),
        9 => Ok((
            b"FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIIMTTTTNNNKSSSSVVVVAAAADDEEGGGG",
            b"----------**-----------------------M---------------M------------",
        )),
        10 => Ok((
            b"FFLLSSSSYY**CCCWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
            b"----------**-----------------------M----------------------------",
        )),
        11 => Ok((
            b"FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
            b"---M------**--*----M------------MMMM---------------M------------",
        )),
        12 => Ok((
            b"FFLLSSSSYY**CC*WLLLSPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
            b"----------**--*----M---------------M----------------------------",
        )),
        13 => Ok((
            b"FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIMMTTTTNNKKSSGGVVVVAAAADDEEGGGG",
            b"---M------**----------------------MM---------------M------------",
        )),
        14 => Ok((
            b"FFLLSSSSYYY*CCWWLLLLPPPPHHQQRRRRIIIMTTTTNNNKSSSSVVVVAAAADDEEGGGG",
            b"-----------*-----------------------M----------------------------",
        )),
        16 => Ok((
            b"FFLLSSSSYY*LCC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
            b"----------*---*--------------------M----------------------------",
        )),
        21 => Ok((
            b"FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIMMTTTTNNNKSSSSVVVVAAAADDEEGGGG",
            b"----------**-----------------------M---------------M------------",
        )),
        22 => Ok((
            b"FFLLSS*SYY*LCC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
            b"------*---*---*--------------------M----------------------------",
        )),
        23 => Ok((
            b"FF*LSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
            b"--*-------**--*-----------------M--M---------------M------------",
        )),
        24 => Ok((
            b"FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSSKVVVVAAAADDEEGGGG",
            b"---M------**-------M---------------M---------------M------------",
        )),
        25 => Ok((
            b"FFLLSSSSYY**CCGWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
            b"---M------**-----------------------M---------------M------------",
        )),
        26 => Ok((
            b"FFLLSSSSYY**CC*WLLLAPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
            b"----------**--*----M---------------M----------------------------",
        )),
        27 => Ok((
            b"FFLLSSSSYYQQCCWWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
            b"--------------*--------------------M----------------------------",
        )),
        28 => Ok((
            b"FFLLSSSSYYQQCCWWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
            b"----------**--*--------------------M----------------------------",
        )),
        29 => Ok((
            b"FFLLSSSSYYYYCC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
            b"--------------*--------------------M----------------------------",
        )),
        30 => Ok((
            b"FFLLSSSSYYEECC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
            b"--------------*--------------------M----------------------------",
        )),
        31 => Ok((
            b"FFLLSSSSYYEECCWWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
            b"----------**-----------------------M----------------------------",
        )),
        _ => Err(format!("unsupported translation table: {}", id)),
    }
}

impl GeneticCode {
    pub fn from_id(id: i32) -> Result<Self, String> {
        let (aas, starts) = ncbi_code_strings(id)?;
        // Bit order in iupac_mask: bit 0=A, bit 1=C, bit 2=G, bit 3=T
        // NCBI index order: 0=T, 1=C, 2=A, 3=G
        const BIT_TO_NCBI: [(u8, usize); 4] = [(0b1000, 0), (0b0010, 1), (0b0001, 2), (0b0100, 3)];
        let mut table = Box::new([0u8; 4096]);
        for m0 in 1u8..16 {
            for m1 in 1u8..16 {
                for m2 in 1u8..16 {
                    let mut common: u8 = 0;
                    let mut consistent = true;
                    'outer: for &(b0, n0) in &BIT_TO_NCBI {
                        if (m0 & b0) == 0 {
                            continue;
                        }
                        for &(b1, n1) in &BIT_TO_NCBI {
                            if (m1 & b1) == 0 {
                                continue;
                            }
                            for &(b2, n2) in &BIT_TO_NCBI {
                                if (m2 & b2) == 0 {
                                    continue;
                                }
                                let aa = aas[n0 * 16 + n1 * 4 + n2];
                                if common == 0 {
                                    common = aa;
                                } else if common != aa {
                                    consistent = false;
                                    break 'outer;
                                }
                            }
                        }
                    }
                    let idx = ((m0 as usize) << 8) | ((m1 as usize) << 4) | (m2 as usize);
                    table[idx] = if consistent && common != 0 { common } else { b'X' };
                }
            }
        }
        let mut init_codons = [false; 64];
        for i in 0..64 {
            if starts[i] == b'M' {
                init_codons[i] = true;
            }
        }
        Ok(Self { table, init_codons })
    }

    #[inline]
    pub fn is_init_codon(&self, b0: u8, b1: u8, b2: u8) -> bool {
        #[inline]
        fn ncbi_idx(b: u8) -> Option<usize> {
            match b.to_ascii_uppercase() {
                b'T' | b'U' => Some(0),
                b'C' => Some(1),
                b'A' => Some(2),
                b'G' => Some(3),
                _ => None,
            }
        }
        if let (Some(n0), Some(n1), Some(n2)) = (ncbi_idx(b0), ncbi_idx(b1), ncbi_idx(b2)) {
            self.init_codons[n0 * 16 + n1 * 4 + n2]
        } else {
            false
        }
    }

    #[inline(always)]
    pub fn translate_codon(&self, b0: u8, b1: u8, b2: u8) -> Result<u8, ()> {
        let idx = ((IUPAC_MASK_LUT[b0 as usize] as usize) << 8)
            | ((IUPAC_MASK_LUT[b1 as usize] as usize) << 4)
            | (IUPAC_MASK_LUT[b2 as usize] as usize);
        let aa = self.table[idx];
        if aa != 0 {
            return Ok(aa);
        }
        if b0 == b'-' && b1 == b'-' && b2 == b'-' {
            return Ok(b'-');
        }
        Err(())
    }
}
