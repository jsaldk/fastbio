//! Protein model and the record-level state machine that turns PDB / mmCIF
//! records into residues, replicating `MProtein::MProtein(istream&)` and
//! `MProtein::AddResidue` of DSSP 2.0.4 exactly (alt-loc handling, TER
//! semantics, chain breaks, residue numbering, SSBOND mapping).

use crate::util::{err, Result};

pub type P3 = [f64; 3];

#[inline]
pub fn dist(a: &P3, b: &P3) -> f64 {
    ((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2])).sqrt()
}

#[inline]
pub fn dist2(a: &P3, b: &P3) -> f64 {
    (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2])
}

pub const RES_NAMES: [&[u8]; 21] = [
    b"UNK", b"ALA", b"ARG", b"ASN", b"ASP", b"CYS", b"GLU", b"GLN", b"GLY", b"HIS", b"ILE", b"LEU", b"LYS", b"MET", b"PHE",
    b"PRO", b"SER", b"THR", b"TRP", b"TYR", b"VAL",
];
pub const RES_CODES: &[u8; 21] = b"XARNDCEQGHILKMFPSTWYV";
pub const CYS: u8 = 5;
pub const PRO: u8 = 15;

/// MapResidue(trim(name))
pub fn map_residue(name: &[u8]) -> u8 {
    let t = crate::util::trim(name);
    for (i, n) in RES_NAMES.iter().enumerate() {
        if t == *n {
            return i as u8;
        }
    }
    0
}

/// One atom as DSSP stores it (only the fields that influence results).
#[derive(Clone, Copy, Debug)]
pub struct AtomRec {
    /// atom name, 4 bytes from columns 13-16, NUL padded when the line is short
    pub name: [u8; 4],
    pub alt: u8,
    pub resname: [u8; 4],
    pub chain: u8,
    pub seq: i16,
    pub icode: u8,
    pub loc: P3,
    pub hydrogen: bool,
}

impl AtomRec {
    #[inline]
    fn name_is(&self, n: &[u8; 4]) -> bool {
        // std::string(mName) == " N  " : the C string stops at the first NUL
        &self.name == n
    }
}

#[derive(Clone, Debug)]
pub struct Residue {
    pub chain: u8,
    pub seq: i16,
    pub icode: u8,
    pub rtype: u8,
    /// mNumber (int32; SetNumber truncates through uint16)
    pub number: i32,
    pub n: P3,
    pub ca: P3,
    pub c: P3,
    pub o: P3,
    pub h: P3,
    pub side: Vec<P3>,
    pub ss_bridge: u8,
}

impl Residue {
    /// GetNumber() returns uint16
    #[inline]
    pub fn num16(&self) -> u16 {
        self.number as u16
    }
}

/// Fully read protein, residues in "concatenated" order (chain by chain, as
/// `CalculateSecondaryStructure` builds its residue vector).
#[derive(Default, Debug)]
pub struct Protein {
    pub header: Vec<u8>,
    pub compound: Vec<Vec<u8>>,
    pub source: Vec<Vec<u8>>,
    pub author: Vec<Vec<u8>>,
    pub res: Vec<Residue>,
    /// chain index of each residue
    pub chain_of: Vec<u32>,
    /// residue index range per chain
    pub chains: Vec<(usize, usize)>,
    pub residue_count: u32,
    pub chain_breaks: u32,
    pub ss_bonds: Vec<(usize, usize)>,
}

impl Protein {
    #[inline]
    pub fn prev(&self, i: usize) -> Option<usize> {
        let c = self.chains[self.chain_of[i] as usize];
        if i > c.0 {
            Some(i - 1)
        } else {
            None
        }
    }
    #[inline]
    pub fn next(&self, i: usize) -> Option<usize> {
        let c = self.chains[self.chain_of[i] as usize];
        if i + 1 < c.1 {
            Some(i + 1)
        } else {
            None
        }
    }
    /// MResidue::NoChainBreak(from, to): walk the chain-local `next` links
    /// from `from` until `to`, requiring consecutive numbers.
    #[inline]
    pub fn no_chain_break(&self, from: usize, to: usize) -> bool {
        let mut r = from;
        while r != to {
            match self.next(r) {
                None => return false,
                Some(nx) => {
                    if self.res[nx].number != self.res[r].number.wrapping_add(1) {
                        return false;
                    }
                    r = nx;
                }
            }
        }
        true
    }
}

struct PendingSs {
    c1: u8,
    s1: u16,
    i1: u8,
    c2: u8,
    s2: u16,
    i2: u8,
}

struct RawChain {
    id: u8,
    res: Vec<Residue>,
}

/// The reading state machine (`MProtein` constructor body).
pub struct Builder {
    header: Vec<u8>,
    compound: Vec<Vec<u8>>,
    source: Vec<Vec<u8>>,
    author: Vec<Vec<u8>>,
    model: bool,
    terminated: [bool; 256],
    atoms: Vec<AtomRec>,
    first_alt: u8,
    chains: Vec<RawChain>,
    residue_count: u32,
    chain_breaks: u32,
    ssbonds: Vec<PendingSs>,
}

impl Default for Builder {
    fn default() -> Self {
        Self::new()
    }
}

const N_: &[u8; 4] = b" N  ";
const CA_: &[u8; 4] = b" CA ";
const C_: &[u8; 4] = b" C  ";
const O_: &[u8; 4] = b" O  ";

impl Builder {
    pub fn new() -> Self {
        Builder {
            header: Vec::new(),
            compound: Vec::new(),
            source: Vec::new(),
            author: Vec::new(),
            model: false,
            terminated: [false; 256],
            atoms: Vec::with_capacity(64),
            first_alt: 0,
            chains: Vec::new(),
            residue_count: 0,
            chain_breaks: 0,
            ssbonds: Vec::new(),
        }
    }

    pub fn header(&mut self, trimmed: &[u8]) {
        self.header = trimmed.to_vec();
    }
    pub fn compound(&mut self, trimmed: &[u8]) {
        self.compound.push(trimmed.to_vec());
    }
    pub fn source(&mut self, trimmed: &[u8]) {
        self.source.push(trimmed.to_vec());
    }
    pub fn author(&mut self, trimmed: &[u8]) {
        self.author.push(trimmed.to_vec());
    }
    pub fn model(&mut self) {
        self.model = true;
    }
    /// returns true when reading must stop (ENDMDL after MODEL)
    pub fn endmdl(&mut self) -> bool {
        self.model
    }
    pub fn ssbond(&mut self, c1: u8, s1: u16, i1: u8, c2: u8, s2: u16, i2: u8) {
        self.ssbonds.push(PendingSs { c1, s1, i1, c2, s2, i2 });
    }
    #[inline]
    pub fn is_terminated(&self, chain: u8) -> bool {
        self.terminated[chain as usize]
    }
    pub fn ter(&mut self, chain: u8) -> Result<()> {
        if self.atoms.is_empty() {
            // upstream prints "no atoms read before TER record" and continues
            return Ok(());
        }
        let atoms = std::mem::take(&mut self.atoms);
        self.add_residue(&atoms)?;
        self.atoms = atoms;
        self.atoms.clear();
        self.first_alt = 0;
        self.terminated[chain as usize] = true;
        Ok(())
    }

    /// ATOM/HETATM record after the fields were parsed successfully.
    pub fn atom(&mut self, mut a: AtomRec) -> Result<()> {
        if let Some(b) = self.atoms.last() {
            if a.chain != b.chain || a.seq != b.seq || a.icode != b.icode {
                let atoms = std::mem::take(&mut self.atoms);
                self.add_residue(&atoms)?;
                self.atoms = atoms;
                self.atoms.clear();
                self.first_alt = 0;
            }
        }
        if a.hydrogen {
            return Ok(());
        }
        if a.alt != b' ' {
            if self.first_alt == 0 {
                self.first_alt = a.alt;
            }
            if a.alt == self.first_alt {
                a.alt = b'A';
            }
        }
        if self.first_alt != 0 && a.alt != b' ' && a.alt != self.first_alt {
            return Ok(());
        }
        self.atoms.push(a);
        Ok(())
    }

    fn chain_mut(&mut self, id: u8) -> usize {
        if let Some(i) = self.chains.iter().position(|c| c.id == id) {
            return i;
        }
        self.chains.push(RawChain { id, res: Vec::new() });
        self.chains.len() - 1
    }

    fn add_residue(&mut self, atoms: &[AtomRec]) -> Result<()> {
        let (mut has_n, mut has_ca, mut has_c, mut has_o) = (false, false, false, false);
        for a in atoms {
            has_n |= a.name_is(N_);
            has_ca |= a.name_is(CA_);
            has_c |= a.name_is(C_);
            has_o |= a.name_is(O_);
        }
        if !(has_n && has_ca && has_c && has_o) {
            return Ok(());
        }
        let ci = self.chain_mut(atoms[0].chain);
        let res_number = self.residue_count + self.chains.len() as u32 + self.chain_breaks;

        // MResidue constructor
        let rtype = map_residue(&atoms[0].resname);
        let seq = atoms[0].seq;
        let zero = [0.0; 3];
        let (mut n, mut ca, mut c, mut o) = (zero, zero, zero, zero);
        let mut side = Vec::with_capacity(atoms.len());
        let mut chain_id = 0u8;
        for a in atoms {
            if chain_id == 0 {
                chain_id = a.chain;
            }
            if a.resname != atoms[0].resname && map_residue(&a.resname) != rtype {
                return err(format!(
                    "inconsistent residue types in atom records for residue {} ({} != {})",
                    res_number,
                    String::from_utf8_lossy(cstr(&a.resname)),
                    String::from_utf8_lossy(cstr(&atoms[0].resname))
                ));
            }
            if a.seq != seq {
                return err(format!("inconsistent residue sequence numbers ({} != {})", a.seq, seq));
            }
            if a.name_is(N_) {
                n = a.loc;
            } else if a.name_is(CA_) {
                ca = a.loc;
            } else if a.name_is(C_) {
                c = a.loc;
            } else if a.name_is(O_) {
                o = a.loc;
            } else {
                side.push(a.loc);
            }
        }
        let mut h = n;
        let chain = &mut self.chains[ci];
        let prev = chain.res.last();
        if rtype != PRO {
            if let Some(p) = prev {
                let pc = p.c;
                let po = p.o;
                let cod = dist(&pc, &po);
                h[0] += (pc[0] - po[0]) / cod;
                h[1] += (pc[1] - po[1]) / cod;
                h[2] += (pc[2] - po[2]) / cod;
            }
        }
        let mut number = res_number as i32;
        if let Some(p) = prev {
            // ValidDistance: Distance(prev C, N) <= kMaxPeptideBondLength
            if matches!(dist(&p.c, &n).partial_cmp(&2.5), None | Some(std::cmp::Ordering::Greater)) {
                self.chain_breaks += 1;
                number = (res_number.wrapping_add(1) as u16) as i32;
            }
        }
        chain.res.push(Residue {
            chain: chain_id,
            seq,
            icode: atoms[0].icode,
            rtype,
            number,
            n,
            ca,
            c,
            o,
            h,
            side,
            ss_bridge: 0,
        });
        self.residue_count += 1;
        Ok(())
    }

    /// End of input: flush, map SSBONDs, drop empty chains, build the
    /// concatenated residue order.
    pub fn finish(mut self) -> Result<Protein> {
        if !self.atoms.is_empty() {
            let atoms = std::mem::take(&mut self.atoms);
            self.add_residue(&atoms)?;
        }
        // SSBOND mapping (on the raw chains; GetChain may append empty chains
        // which never hold residues and are dropped below)
        let mut nr: u32 = 1;
        let mut bonds: Vec<((usize, usize), (usize, usize))> = Vec::new();
        let ss = std::mem::take(&mut self.ssbonds);
        for b in &ss {
            let first = match self.find_residue(b.c1, b.s1, b.i1) {
                Some(x) => x,
                None => continue,
            };
            let second = match self.find_residue(b.c2, b.s2, b.i2) {
                Some(x) => x,
                None => continue,
            };
            if first == second {
                continue;
            }
            let r1 = &mut self.chains[first.0].res[first.1];
            if r1.rtype != CYS {
                continue;
            }
            r1.ss_bridge = nr as u8;
            let r2 = &mut self.chains[second.0].res[second.1];
            if r2.rtype != CYS {
                continue;
            }
            r2.ss_bridge = nr as u8;
            bonds.push((first, second));
            nr += 1;
        }
        let mut p = Protein {
            header: self.header,
            compound: self.compound,
            source: self.source,
            author: self.author,
            residue_count: self.residue_count,
            chain_breaks: self.chain_breaks,
            ..Default::default()
        };
        let mut base = Vec::with_capacity(self.chains.len());
        for (ci, ch) in self.chains.into_iter().enumerate() {
            base.push(p.res.len());
            if ch.res.is_empty() {
                continue;
            }
            let _ = ci;
            let start = p.res.len();
            let cidx = p.chains.len() as u32;
            for r in ch.res {
                p.res.push(r);
                p.chain_of.push(cidx);
            }
            p.chains.push((start, p.res.len()));
        }
        if p.chains.is_empty() {
            return err("empty protein, or no valid complete residues");
        }
        for (a, b) in bonds {
            p.ss_bonds.push((base[a.0] + a.1, base[b.0] + b.1));
        }
        Ok(p)
    }

    fn find_residue(&self, chain: u8, seq: u16, icode: u8) -> Option<(usize, usize)> {
        let ci = self.chains.iter().position(|c| c.id == chain)?;
        let ch = &self.chains[ci];
        ch.res
            .iter()
            .position(|r| (r.seq as u16) == seq && r.icode == icode)
            .map(|ri| (ci, ri))
    }
}

pub fn cstr(b: &[u8]) -> &[u8] {
    match b.iter().position(|&c| c == 0) {
        Some(i) => &b[..i],
        None => b,
    }
}
