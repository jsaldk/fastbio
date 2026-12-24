//! Digital alphabets compatible with Easel's eslAMINO, eslDNA, and eslRNA.
//!
//! - Amino (K=20, KP=29): `ACDEFGHIKLMNPQRSTVWY-BJZOUX*~`
//! - DNA   (K=4,  KP=18): `ACGT-RYMKSWHBVDN*~` (U maps to T)
//! - RNA   (K=4,  KP=18): `ACGU-RYMKSWHBVDN*~` (T maps to U)

pub const MAX_K: usize = 20;
pub const MAX_KP: usize = 29;

pub const AMINO_K: usize = 20;
pub const AMINO_KP: usize = 29;
pub const AMINO_SYM: &[u8; AMINO_KP] = b"ACDEFGHIKLMNPQRSTVWY-BJZOUX*~";

pub const NT_K: usize = 4;
pub const NT_KP: usize = 18;
pub const DNA_SYM: &[u8; NT_KP] = b"ACGT-RYMKSWHBVDN*~";
pub const RNA_SYM: &[u8; NT_KP] = b"ACGU-RYMKSWHBVDN*~";

/// Sentinel used in digitized sequences at position 0 and L+1.
pub const SENTINEL: u8 = 255;
pub const ILLEGAL: u8 = 253;
pub const IGNORED: u8 = 252;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Alphabet {
    Amino,
    Dna,
    Rna,
}

impl Default for Alphabet {
    fn default() -> Self {
        Alphabet::Dna
    }
}

impl Alphabet {
    #[inline]
    pub const fn k(self) -> usize {
        match self {
            Alphabet::Amino => AMINO_K,
            Alphabet::Dna | Alphabet::Rna => NT_K,
        }
    }

    #[inline]
    pub const fn kp(self) -> usize {
        match self {
            Alphabet::Amino => AMINO_KP,
            Alphabet::Dna | Alphabet::Rna => NT_KP,
        }
    }

    #[inline]
    pub const fn gap(self) -> u8 {
        self.k() as u8
    }

    #[inline]
    pub const fn xcode(self) -> u8 {
        match self {
            Alphabet::Amino => 26, // X
            Alphabet::Dna | Alphabet::Rna => 15, // N
        }
    }

    #[inline]
    pub const fn nonres(self) -> u8 {
        (self.kp() - 2) as u8
    }

    #[inline]
    pub const fn missing(self) -> u8 {
        (self.kp() - 1) as u8
    }

    #[inline]
    pub const fn is_nucleotide(self) -> bool {
        !matches!(self, Alphabet::Amino)
    }

    #[inline]
    pub const fn hmm_label(self) -> &'static str {
        match self {
            Alphabet::Amino => "amino",
            Alphabet::Dna => "DNA",
            Alphabet::Rna => "RNA",
        }
    }

    #[inline]
    pub fn sym_table(self) -> &'static [u8] {
        match self {
            Alphabet::Amino => AMINO_SYM,
            Alphabet::Dna => DNA_SYM,
            Alphabet::Rna => RNA_SYM,
        }
    }

    #[inline]
    pub fn sym(self, x: u8) -> u8 {
        let t = self.sym_table();
        if (x as usize) < t.len() {
            t[x as usize]
        } else {
            self.sym_table()[self.xcode() as usize]
        }
    }

    #[inline]
    pub fn seq_inmap(self) -> &'static [u8; 256] {
        match self {
            Alphabet::Amino => &AMINO_INMAP,
            Alphabet::Dna => &DNA_INMAP,
            Alphabet::Rna => &RNA_INMAP,
        }
    }

    #[inline]
    pub fn msa_inmap(self) -> &'static [u8; 256] {
        match self {
            Alphabet::Amino => &AMINO_MSA_INMAP,
            Alphabet::Dna => &DNA_MSA_INMAP,
            Alphabet::Rna => &RNA_MSA_INMAP,
        }
    }

    #[inline]
    pub fn degen(self) -> &'static Degen {
        match self {
            Alphabet::Amino => &AMINO_DEGEN,
            Alphabet::Dna | Alphabet::Rna => &NT_DEGEN,
        }
    }

    #[inline]
    pub fn is_canonical(self, x: u8) -> bool {
        (x as usize) < self.k()
    }

    #[inline]
    pub fn is_residue(self, x: u8) -> bool {
        let xu = x as usize;
        let k = self.k();
        let kp = self.kp();
        xu < k || (xu > k && xu <= kp - 3)
    }

    /// Expected score of a degenerate symbol weighted by background `p[0..K]`.
    pub fn fexpect_score(self, x: usize, sc: &[f32], p: &[f32]) -> f32 {
        if !self.is_residue(x as u8) {
            return 0.0;
        }
        let k = self.k();
        let deg = self.degen();
        let mut result = 0.0f32;
        let mut denom = 0.0f32;
        for i in 0..k {
            if deg.degen[x][i] {
                result += sc[i] * p[i];
                denom += p[i];
            }
        }
        if denom > 0.0 { result / denom } else { 0.0 }
    }

    /// Fill degenerate-symbol scores in place (indices K+1 ..= KP-3).
    pub fn fexpect_sc_vec(self, sc: &mut [f32], p: &[f32]) {
        let k = self.k();
        let kp = self.kp();
        for x in (k + 1)..=(kp - 3) {
            sc[x] = self.fexpect_score(x, sc, p);
        }
    }

    /// Unweighted mean over degenerate symbols (esl_abc_FAvgScVec).
    pub fn favg_sc_vec(self, sc: &mut [f32]) {
        let k = self.k();
        let kp = self.kp();
        let deg = self.degen();
        for x in (k + 1)..=(kp - 3) {
            let mut result = 0.0f32;
            for i in 0..k {
                if deg.degen[x][i] {
                    result += sc[i];
                }
            }
            let nd = deg.ndegen[x] as f32;
            sc[x] = if nd > 0.0 { result / nd } else { 0.0 };
        }
    }

    /// Digitize an aligned character: returns Some(0..K) for canonical residue, None for gap/ambig.
    #[inline]
    pub fn msa_canonical(self, c: u8) -> Option<u8> {
        let d = self.msa_inmap()[c as usize];
        if (d as usize) < self.k() {
            Some(d)
        } else {
            None
        }
    }

    /// True if aligned character is any residue (canonical or degenerate), false for gap/missing.
    #[inline]
    pub fn msa_is_residue(self, c: u8) -> bool {
        let d = self.msa_inmap()[c as usize];
        self.is_residue(d)
    }
}

/// Degeneracy table: `degen[x][y]` is true if code `x` includes canonical residue `y`.
pub struct Degen {
    pub degen: [[bool; MAX_K]; MAX_KP],
    pub ndegen: [u8; MAX_KP],
}

const fn build_amino_degen() -> Degen {
    let mut degen = [[false; MAX_K]; MAX_KP];
    let mut ndegen = [0u8; MAX_KP];
    let mut x = 0;
    while x < AMINO_K {
        degen[x][x] = true;
        ndegen[x] = 1;
        x += 1;
    }
    // X = all 20
    let mut y = 0;
    while y < AMINO_K {
        degen[26][y] = true;
        y += 1;
    }
    ndegen[26] = AMINO_K as u8;
    // B=N|D (11,2), J=I|L (7,9), Z=Q|E (13,3), O=K (8), U=C (1)
    degen[21][11] = true;
    degen[21][2] = true;
    ndegen[21] = 2;
    degen[22][7] = true;
    degen[22][9] = true;
    ndegen[22] = 2;
    degen[23][13] = true;
    degen[23][3] = true;
    ndegen[23] = 2;
    degen[24][8] = true;
    ndegen[24] = 1;
    degen[25][1] = true;
    ndegen[25] = 1;
    Degen { degen, ndegen }
}

const fn build_nt_degen() -> Degen {
    // ACGT-RYMKSWHBVDN*~
    // 0:A 1:C 2:G 3:T/U 4:-
    // 5:R(A|G) 6:Y(C|T) 7:M(A|C) 8:K(G|T) 9:S(C|G) 10:W(A|T)
    // 11:H(A|C|T) 12:B(C|G|T) 13:V(A|C|G) 14:D(A|G|T) 15:N(A|C|G|T)
    let mut degen = [[false; MAX_K]; MAX_KP];
    let mut ndegen = [0u8; MAX_KP];
    let mut x = 0;
    while x < 4 {
        degen[x][x] = true;
        ndegen[x] = 1;
        x += 1;
    }
    // R = A|G
    degen[5][0] = true; degen[5][2] = true; ndegen[5] = 2;
    // Y = C|T
    degen[6][1] = true; degen[6][3] = true; ndegen[6] = 2;
    // M = A|C
    degen[7][0] = true; degen[7][1] = true; ndegen[7] = 2;
    // K = G|T
    degen[8][2] = true; degen[8][3] = true; ndegen[8] = 2;
    // S = C|G
    degen[9][1] = true; degen[9][2] = true; ndegen[9] = 2;
    // W = A|T
    degen[10][0] = true; degen[10][3] = true; ndegen[10] = 2;
    // H = A|C|T
    degen[11][0] = true; degen[11][1] = true; degen[11][3] = true; ndegen[11] = 3;
    // B = C|G|T
    degen[12][1] = true; degen[12][2] = true; degen[12][3] = true; ndegen[12] = 3;
    // V = A|C|G
    degen[13][0] = true; degen[13][1] = true; degen[13][2] = true; ndegen[13] = 3;
    // D = A|G|T
    degen[14][0] = true; degen[14][2] = true; degen[14][3] = true; ndegen[14] = 3;
    // N = A|C|G|T
    degen[15][0] = true; degen[15][1] = true; degen[15][2] = true; degen[15][3] = true; ndegen[15] = 4;
    Degen { degen, ndegen }
}

pub static AMINO_DEGEN: Degen = build_amino_degen();
pub static NT_DEGEN: Degen = build_nt_degen();

const fn build_inmap(sym: &[u8], kp: usize, gap: u8, nonres: u8, allow_dash_gap: bool, is_nt: bool) -> [u8; 256] {
    let mut m = [ILLEGAL; 256];
    let mut x = 0;
    while x < kp {
        let c = sym[x];
        m[c as usize] = x as u8;
        if c >= b'A' && c <= b'Z' {
            m[(c + 32) as usize] = x as u8;
        }
        x += 1;
    }
    if is_nt {
        // Accept both T and U seamlessly in DNA and RNA modes
        m[b'T' as usize] = 3;
        m[b't' as usize] = 3;
        m[b'U' as usize] = 3;
        m[b'u' as usize] = 3;
        // X is treated as N in nucleotide files (Easel convention)
        m[b'X' as usize] = 15;
        m[b'x' as usize] = 15;
    }
    m[b'_' as usize] = gap;
    m[b'.' as usize] = gap;
    m[b'-' as usize] = if allow_dash_gap { gap } else { ILLEGAL };
    m[b'*' as usize] = nonres;
    m[b' ' as usize] = IGNORED;
    m[b'\t' as usize] = IGNORED;
    m[b'\n' as usize] = IGNORED;
    m[b'\r' as usize] = IGNORED;
    m
}

pub static AMINO_INMAP: [u8; 256] = build_inmap(AMINO_SYM, AMINO_KP, 20, 27, false, false);
pub static DNA_INMAP: [u8; 256] = build_inmap(DNA_SYM, NT_KP, 4, 16, false, true);
pub static RNA_INMAP: [u8; 256] = build_inmap(RNA_SYM, NT_KP, 4, 16, false, true);

pub static AMINO_MSA_INMAP: [u8; 256] = build_inmap(AMINO_SYM, AMINO_KP, 20, 27, true, false);
pub static DNA_MSA_INMAP: [u8; 256] = build_inmap(DNA_SYM, NT_KP, 4, 16, true, true);
pub static RNA_MSA_INMAP: [u8; 256] = build_inmap(RNA_SYM, NT_KP, 4, 16, true, true);

/// Reverse-complement lookup table for digital DNA/RNA codes (0..18).
/// 0:A<->3:T, 1:C<->2:G, 4:-<->4:-,
/// 5:R<->6:Y, 7:M<->8:K, 9:S<->9:S, 10:W<->10:W,
/// 11:H<->14:D, 12:B<->13:V, 15:N<->15:N, 16:*<->16:*, 17:~<->17:~.
pub const NT_COMP: [u8; NT_KP] = [
    3, 2, 1, 0, 4,
    6, 5, 8, 7, 9, 10,
    14, 13, 12, 11, 15, 16, 17,
];

#[inline]
pub fn nt_comp(x: u8) -> u8 {
    if (x as usize) < NT_KP {
        NT_COMP[x as usize]
    } else {
        15
    }
}

/// Build a 1-indexed reverse-complement digital sequence (with sentinels at 0 and L+1).
/// Position `r` (`1..=L`) in the returned buffer corresponds to original 1-based position `L - r + 1`.
pub fn revcomp_dsq(dsq: &[u8], l: usize) -> Vec<u8> {
    let mut rc = Vec::with_capacity(l + 2);
    rc.push(SENTINEL);
    for i in (1..=l).rev() {
        rc.push(nt_comp(dsq[i]));
    }
    rc.push(SENTINEL);
    rc
}

/// Write reverse-complement of 1-indexed `dsq[1..=l]` into `dst` (with sentinels).
pub fn revcomp_dsq_into(dsq: &[u8], l: usize, dst: &mut Vec<u8>) {
    dst.clear();
    dst.reserve(l + 2);
    dst.push(SENTINEL);
    for i in (1..=l).rev() {
        dst.push(nt_comp(dsq[i]));
    }
    dst.push(SENTINEL);
}

/// Auto-detect alphabet (DNA / RNA / Amino) from raw ASCII sequence bytes.
pub fn detect_alphabet_from_bytes<'a, I: IntoIterator<Item = &'a [u8]>>(seqs: I) -> Alphabet {
    let mut total = 0u64;
    let mut nt_cnt = 0u64;
    let mut t_cnt = 0u64;
    let mut u_cnt = 0u64;
    for s in seqs {
        for &ch in s {
            let c = ch.to_ascii_uppercase();
            if c.is_ascii_alphabetic() {
                total += 1;
                match c {
                    b'A' | b'C' | b'G' | b'N' => nt_cnt += 1,
                    b'T' => {
                        nt_cnt += 1;
                        t_cnt += 1;
                    }
                    b'U' => {
                        nt_cnt += 1;
                        u_cnt += 1;
                    }
                    _ => {}
                }
            }
        }
    }
    if total == 0 {
        return Alphabet::Dna;
    }
    if (nt_cnt as f64) / (total as f64) >= 0.80 {
        if u_cnt > t_cnt {
            Alphabet::Rna
        } else {
            Alphabet::Dna
        }
    } else {
        Alphabet::Amino
    }
}
