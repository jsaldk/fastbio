/// HMMER3/f profile HMM representation, exact serializer, and parser.
use crate::alphabet::Alphabet;
use std::fmt::Write as FmtWrite;
use std::fs;
use std::path::Path;

/// Transition indices matching HMMER3/f format.
pub const T_MM: usize = 0;
pub const T_MI: usize = 1;
pub const T_MD: usize = 2;
pub const T_IM: usize = 3;
pub const T_II: usize = 4;
pub const T_DM: usize = 5;
pub const T_DD: usize = 6;

#[derive(Clone, Debug)]
pub struct HmmProfile {
    pub name: String,
    pub length: usize,
    pub alphabet: Alphabet,
    pub has_rf: bool,
    pub has_mm: bool,
    pub has_cons: bool,
    pub has_cs: bool,
    pub has_map: bool,
    pub nseq: usize,
    pub effn: f64,
    pub cksum: u32,
    pub msv_mu: f64,
    pub msv_lambda: f64,
    pub vit_mu: f64,
    pub vit_lambda: f64,
    pub fwd_tau: f64,
    pub fwd_lambda: f64,
    /// Negative natural log of background/compo emission probs (len = K).
    pub compo: Vec<f64>,
    /// Match emission negative log probs: index `k * K + a` for `k = 1..=M` (row 0 unused).
    pub mat: Vec<f64>,
    /// Insert emission negative log probs: index `k * K + a` for `k = 0..=M`.
    pub ins: Vec<f64>,
    /// Transitions negative log probs: index `k * 7 + t` for `k = 0..=M`.
    /// `f64::INFINITY` denotes `*` (impossible transition).
    pub trans: Vec<f64>,
    /// Optional 1-based MSA map column index for node `k = 1..=M`.
    pub map_idx: Vec<usize>,
    /// Consensus character for node `k = 1..=M`.
    pub cons: Vec<u8>,
}

impl HmmProfile {
    #[inline]
    pub fn mat_nlp(&self, k: usize, a: usize) -> f64 {
        self.mat[k * self.alphabet.k() + a]
    }

    #[inline]
    pub fn ins_nlp(&self, k: usize, a: usize) -> f64 {
        self.ins[k * self.alphabet.k() + a]
    }

    #[inline]
    pub fn tr_nlp(&self, k: usize, t: usize) -> f64 {
        self.trans[k * 7 + t]
    }

    pub fn to_hmmer3_string(&self) -> String {
        let k_alpha = self.alphabet.k();
        let chars = self.alphabet.chars();
        let mut out = String::with_capacity(self.length * 420 + 1024);

        writeln!(out, "HMMER3/f [3.4 | Aug 2023]").unwrap();
        writeln!(out, "NAME  {}", self.name).unwrap();
        writeln!(out, "LENG  {}", self.length).unwrap();
        writeln!(out, "ALPH  {}", self.alphabet.name()).unwrap();
        writeln!(out, "RF    {}", if self.has_rf { "yes" } else { "no" }).unwrap();
        writeln!(out, "MM    {}", if self.has_mm { "yes" } else { "no" }).unwrap();
        writeln!(out, "CONS  {}", if self.has_cons { "yes" } else { "no" }).unwrap();
        writeln!(out, "CS    {}", if self.has_cs { "yes" } else { "no" }).unwrap();
        writeln!(out, "MAP   {}", if self.has_map { "yes" } else { "no" }).unwrap();
        writeln!(out, "NSEQ  {}", self.nseq).unwrap();
        writeln!(out, "EFFN  {:.6}", self.effn).unwrap();
        writeln!(out, "CKSUM {}", self.cksum).unwrap();
        writeln!(
            out,
            "STATS LOCAL MSV      {:8.4} {:8.5}",
            self.msv_mu, self.msv_lambda
        )
        .unwrap();
        writeln!(
            out,
            "STATS LOCAL VITERBI  {:8.4} {:8.5}",
            self.vit_mu, self.vit_lambda
        )
        .unwrap();
        writeln!(
            out,
            "STATS LOCAL FORWARD  {:8.4} {:8.5}",
            self.fwd_tau, self.fwd_lambda
        )
        .unwrap();

        // Alphabet header row
        write!(out, "HMM    ").unwrap();
        for &ch in chars {
            write!(out, "      {}  ", ch as char).unwrap();
        }
        writeln!(out).unwrap();
        writeln!(
            out,
            "            m->m     m->i     m->d     i->m     i->i     d->m     d->d"
        )
        .unwrap();

        // COMPO line
        write!(out, "  COMPO").unwrap();
        for &v in &self.compo {
            fmt_prob(&mut out, v);
        }
        writeln!(out).unwrap();

        // Node 0 insert emissions and transitions
        write!(out, "       ").unwrap();
        for a in 0..k_alpha {
            fmt_prob(&mut out, self.ins[a]);
        }
        writeln!(out).unwrap();
        write!(out, "       ").unwrap();
        for t in 0..7 {
            fmt_prob(&mut out, self.trans[t]);
        }
        writeln!(out).unwrap();

        // Nodes 1..=M
        for k in 1..=self.length {
            write!(out, "{:7}", k).unwrap();
            let base = k * k_alpha;
            for a in 0..k_alpha {
                fmt_prob(&mut out, self.mat[base + a]);
            }
            let m_idx = if self.has_map && k < self.map_idx.len() {
                self.map_idx[k]
            } else {
                k
            };
            let cons_ch = if self.has_cons && k < self.cons.len() {
                self.cons[k] as char
            } else {
                '-'
            };
            if self.has_map {
                writeln!(out, " {:6} {} - - -", m_idx, cons_ch).unwrap();
            } else {
                writeln!(out, "      - {} - - -", cons_ch).unwrap();
            }

            write!(out, "       ").unwrap();
            for a in 0..k_alpha {
                fmt_prob(&mut out, self.ins[base + a]);
            }
            writeln!(out).unwrap();

            write!(out, "       ").unwrap();
            let tbase = k * 7;
            for t in 0..7 {
                fmt_prob(&mut out, self.trans[tbase + t]);
            }
            writeln!(out).unwrap();
        }
        writeln!(out, "//").unwrap();
        out
    }

    pub fn read_file(path: &Path) -> Result<Vec<Self>, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("failed to read HMM '{}': {e}", path.display()))?;
        parse_hmmer3(&text)
    }
}

#[inline]
fn fmt_prob(out: &mut String, nlp: f64) {
    if !nlp.is_finite() {
        out.push_str("        *");
    } else {
        let v = if nlp < 0.0 { 0.0 } else { nlp };
        write!(out, " {:8.5}", v).unwrap();
    }
}

#[inline]
fn parse_nlp(tok: &str) -> Result<f64, String> {
    if tok == "*" {
        Ok(f64::INFINITY)
    } else {
        tok.parse::<f64>()
            .map_err(|e| format!("invalid HMM probability token '{tok}': {e}"))
    }
}

pub fn parse_hmmer3(text: &str) -> Result<Vec<HmmProfile>, String> {
    let mut models = Vec::new();
    let mut lines = text.lines().peekable();

    while let Some(first) = lines.next() {
        if first.trim().is_empty() {
            continue;
        }
        if !first.starts_with("HMMER3/") {
            return Err(format!("unsupported HMM header: {first}"));
        }

        let mut name = String::from("unnamed");
        let mut length = 0usize;
        let mut alphabet = Alphabet::Amino;
        let mut has_rf = false;
        let mut has_mm = false;
        let mut has_cons = false;
        let mut has_cs = false;
        let mut has_map = false;
        let mut nseq = 0usize;
        let mut effn = 0.0f64;
        let mut cksum = 0u32;
        let mut msv_mu = -9.0;
        let mut msv_lambda = 0.7;
        let mut vit_mu = -10.0;
        let mut vit_lambda = 0.7;
        let mut fwd_tau = -4.0;
        let mut fwd_lambda = 0.7;

        for line in lines.by_ref() {
            let t = line.trim();
            if t.starts_with("HMM ") {
                break;
            }
            let mut parts = t.split_whitespace();
            let Some(key) = parts.next() else { continue };
            match key {
                "NAME" => {
                    if let Some(v) = parts.next() {
                        name = v.to_string();
                    }
                }
                "LENG" => {
                    if let Some(v) = parts.next() {
                        length = v.parse().map_err(|e| format!("bad LENG '{v}': {e}"))?;
                    }
                }
                "ALPH" => {
                    if let Some(v) = parts.next() {
                        alphabet = Alphabet::from_name(v)
                            .ok_or_else(|| format!("unsupported ALPH '{v}'"))?;
                    }
                }
                "RF" => has_rf = parts.next() == Some("yes"),
                "MM" => has_mm = parts.next() == Some("yes"),
                "CONS" => has_cons = parts.next() == Some("yes"),
                "CS" => has_cs = parts.next() == Some("yes"),
                "MAP" => has_map = parts.next() == Some("yes"),
                "NSEQ" => {
                    if let Some(v) = parts.next() {
                        nseq = v.parse().unwrap_or(0);
                    }
                }
                "EFFN" => {
                    if let Some(v) = parts.next() {
                        effn = v.parse().unwrap_or(0.0);
                    }
                }
                "CKSUM" => {
                    if let Some(v) = parts.next() {
                        cksum = v.parse().unwrap_or(0);
                    }
                }
                "STATS" => {
                    let _mode = parts.next();
                    let kind = parts.next();
                    let a = parts.next().and_then(|v| v.parse::<f64>().ok());
                    let b = parts.next().and_then(|v| v.parse::<f64>().ok());
                    if let (Some(k), Some(av), Some(bv)) = (kind, a, b) {
                        match k {
                            "MSV" => {
                                msv_mu = av;
                                msv_lambda = bv;
                            }
                            "VITERBI" => {
                                vit_mu = av;
                                vit_lambda = bv;
                            }
                            "FORWARD" => {
                                fwd_tau = av;
                                fwd_lambda = bv;
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }

        // Skip transition header line ("m->m m->i ...")
        let _trans_hdr = lines.next();

        let k_alpha = alphabet.k();
        let mut compo = vec![0.0f64; k_alpha];
        let mut mat = vec![0.0f64; (length + 1) * k_alpha];
        let mut ins = vec![0.0f64; (length + 1) * k_alpha];
        let mut trans = vec![f64::INFINITY; (length + 1) * 7];
        let mut map_idx = vec![0usize; length + 1];
        let mut cons = vec![b'-'; length + 1];

        // Optional COMPO line
        if let Some(peek) = lines.peek() {
            if peek.trim_start().starts_with("COMPO") {
                let line = lines.next().unwrap();
                let toks: Vec<&str> = line.split_whitespace().collect();
                for a in 0..k_alpha {
                    if a + 1 < toks.len() {
                        compo[a] = parse_nlp(toks[a + 1])?;
                    }
                }
            }
        } else {
            return Err("truncated HMM before node 0".to_string());
        }

        // Node 0 insert emissions & transitions
        if let Some(ins0) = lines.next() {
            let toks: Vec<&str> = ins0.split_whitespace().collect();
            for a in 0..k_alpha {
                if a < toks.len() {
                    ins[a] = parse_nlp(toks[a])?;
                }
            }
        }
        if let Some(tr0) = lines.next() {
            let toks: Vec<&str> = tr0.split_whitespace().collect();
            for t in 0..7 {
                if t < toks.len() {
                    trans[t] = parse_nlp(toks[t])?;
                }
            }
        }

        // Nodes 1..=M
        for k in 1..=length {
            let mline = lines
                .next()
                .ok_or_else(|| format!("truncated HMM at node {k} match line"))?;
            let toks: Vec<&str> = mline.split_whitespace().collect();
            if toks.len() < k_alpha + 1 {
                return Err(format!("short match line at node {k}"));
            }
            let base = k * k_alpha;
            for a in 0..k_alpha {
                mat[base + a] = parse_nlp(toks[1 + a])?;
            }
            if toks.len() > k_alpha + 1 && toks[k_alpha + 1] != "-" {
                map_idx[k] = toks[k_alpha + 1].parse().unwrap_or(k);
            } else {
                map_idx[k] = k;
            }
            if toks.len() > k_alpha + 2 {
                cons[k] = toks[k_alpha + 2].as_bytes().first().copied().unwrap_or(b'-');
            }

            let iline = lines
                .next()
                .ok_or_else(|| format!("truncated HMM at node {k} insert line"))?;
            let itoks: Vec<&str> = iline.split_whitespace().collect();
            for a in 0..k_alpha {
                if a < itoks.len() {
                    ins[base + a] = parse_nlp(itoks[a])?;
                }
            }

            let tline = lines
                .next()
                .ok_or_else(|| format!("truncated HMM at node {k} transition line"))?;
            let ttoks: Vec<&str> = tline.split_whitespace().collect();
            let tbase = k * 7;
            for t in 0..7 {
                if t < ttoks.len() {
                    trans[tbase + t] = parse_nlp(ttoks[t])?;
                }
            }
        }

        // Consume trailing "//"
        for line in lines.by_ref() {
            if line.trim() == "//" {
                break;
            }
        }

        models.push(HmmProfile {
            name,
            length,
            alphabet,
            has_rf,
            has_mm,
            has_cons,
            has_cs,
            has_map,
            nseq,
            effn,
            cksum,
            msv_mu,
            msv_lambda,
            vit_mu,
            vit_lambda,
            fwd_tau,
            fwd_lambda,
            compo,
            mat,
            ins,
            trans,
            map_idx,
            cons,
        });
    }

    if models.is_empty() {
        return Err("no HMM profiles found".to_string());
    }
    Ok(models)
}

const fn build_crc32_tables() -> [[u32; 256]; 8] {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut b = 0;
        while b < 8 {
            c = if (c & 1) != 0 {
                (c >> 1) ^ 0xEDB8_8320
            } else {
                c >> 1
            };
            b += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut k = 1usize;
    while k < 8 {
        let mut j = 0usize;
        while j < 256 {
            let prev = t[k - 1][j];
            t[k][j] = t[0][(prev & 0xFF) as usize] ^ (prev >> 8);
            j += 1;
        }
        k += 1;
    }
    t
}

static CRC32_T: [[u32; 256]; 8] = build_crc32_tables();

#[inline]
pub fn crc32_update(mut crc: u32, mut bytes: &[u8]) -> u32 {
    crc = !crc;
    let t = &CRC32_T;
    while bytes.len() >= 8 {
        let lo = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) ^ crc;
        let hi = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        crc = t[7][(lo & 0xFF) as usize]
            ^ t[6][((lo >> 8) & 0xFF) as usize]
            ^ t[5][((lo >> 16) & 0xFF) as usize]
            ^ t[4][(lo >> 24) as usize]
            ^ t[3][(hi & 0xFF) as usize]
            ^ t[2][((hi >> 8) & 0xFF) as usize]
            ^ t[1][((hi >> 16) & 0xFF) as usize]
            ^ t[0][(hi >> 24) as usize];
        bytes = &bytes[8..];
    }
    for &b in bytes {
        crc = t[0][((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

#[inline]
pub fn crc32_slice(bytes: &[u8]) -> u32 {
    crc32_update(0, bytes)
}

#[inline]
fn gf2_matrix_times(mat: &[u32; 32], mut vec: u32) -> u32 {
    let mut sum = 0u32;
    let mut idx = 0usize;
    while vec != 0 {
        if (vec & 1) != 0 {
            sum ^= mat[idx];
        }
        vec >>= 1;
        idx += 1;
    }
    sum
}

#[inline]
fn gf2_matrix_square(square: &mut [u32; 32], mat: &[u32; 32]) {
    for n in 0..32 {
        square[n] = gf2_matrix_times(mat, mat[n]);
    }
}

/// Exact GF(2) CRC-32 combine: returns `crc32(A || B)` given `crc1 = crc32(A)`, `crc2 = crc32(B)`,
/// and `len2 = B.len()`, matching sequential byte-by-byte CRC-32 bit for bit.
pub fn crc32_combine(mut crc1: u32, crc2: u32, mut len2: usize) -> u32 {
    if len2 == 0 {
        return crc1;
    }
    let mut odd = [0u32; 32];
    let mut even = [0u32; 32];
    odd[0] = 0xEDB8_8320;
    let mut row = 1u32;
    for slot in &mut odd[1..32] {
        *slot = row;
        row <<= 1;
    }
    gf2_matrix_square(&mut even, &odd);
    gf2_matrix_square(&mut odd, &even);

    while len2 > 0 {
        gf2_matrix_square(&mut even, &odd);
        if (len2 & 1) != 0 {
            crc1 = gf2_matrix_times(&even, crc1);
        }
        len2 >>= 1;
        if len2 == 0 {
            break;
        }
        gf2_matrix_square(&mut odd, &even);
        if (len2 & 1) != 0 {
            crc1 = gf2_matrix_times(&odd, crc1);
        }
        len2 >>= 1;
    }
    crc1 ^ crc2
}

/// Deterministic CRC32 checksum over sequence bytes (compatible format for CKSUM).
pub fn crc32_seqs(seqs: &[Vec<u8>]) -> u32 {
    let mut crc = 0u32;
    for s in seqs {
        crc = crc32_update(crc, s);
    }
    crc
}
