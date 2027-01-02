//! Secondary structure assignment: H-bond energies, beta bridges / ladders /
//! sheets, helices, turns and bends -- a line-by-line faithful port of
//! DSSP 2.0.4 (`MProtein::CalculateSecondaryStructure`), with the O(N^2)
//! scans replaced by exact pruned searches.

use crate::model::{dist, Protein, P3, PRO};
use crate::util::{err, m, Result};

pub const K_MIN_HB: f64 = -9.9;
pub const K_MAX_HB: f64 = -0.5;
const K_COUPLING: f64 = -27.888;
const K_MIN_DIST: f64 = 0.5;
const K_MIN_CA: f64 = 9.0;
pub const HIST: usize = 30;

#[derive(Clone, Copy, Debug)]
pub struct HBond {
    pub partner: i32,
    pub energy: f64,
}

const NO_HB: HBond = HBond { partner: -1, energy: 0.0 };

#[derive(Clone, Copy, Debug)]
pub struct BridgePartner {
    pub partner: i32,
    pub ladder: u32,
    pub parallel: bool,
}

const NO_BP: BridgePartner = BridgePartner { partner: -1, ladder: 0, parallel: false };

pub const SS_LOOP: u8 = 0;
pub const SS_ALPHA: u8 = 1;
pub const SS_BRIDGE: u8 = 2;
pub const SS_STRAND: u8 = 3;
pub const SS_310: u8 = 4;
pub const SS_PI: u8 = 5;
pub const SS_TURN: u8 = 6;
pub const SS_BEND: u8 = 7;

pub const HX_NONE: u8 = 0;
pub const HX_START: u8 = 1;
pub const HX_END: u8 = 2;
pub const HX_STARTEND: u8 = 3;
pub const HX_MIDDLE: u8 = 4;

pub struct Assignment {
    /// mHBondAcceptor: for residue r (as N-H donor), the two best acceptors
    pub acceptor: Vec<[HBond; 2]>,
    /// mHBondDonor: for residue r (as C=O acceptor), the two best donors
    pub donor: Vec<[HBond; 2]>,
    pub partner: Vec<[BridgePartner; 2]>,
    pub sheet: Vec<u32>,
    pub helix: Vec<[u8; 3]>,
    pub bend: Vec<bool>,
    pub ss: Vec<u8>,
    pub acc: Vec<f64>,
    pub n_hb_parallel: u32,
    pub n_hb_antiparallel: u32,
    pub hist_parallel: [u32; HIST],
    pub hist_antiparallel: [u32; HIST],
    pub hist_ladders: [u32; HIST],
}

/// MResidue::CalculateHBondEnergy (energy part)
#[inline]
pub fn hbond_energy(p: &Protein, d: usize, a: usize) -> Result<f64> {
    let dn = &p.res[d];
    if dn.rtype == PRO {
        return Ok(0.0);
    }
    let ac = &p.res[a];
    let dho = dist(&dn.h, &ac.o);
    let dhc = dist(&dn.h, &ac.c);
    let dnc = dist(&dn.n, &ac.c);
    let dno = dist(&dn.n, &ac.o);
    let mut r = if dho < K_MIN_DIST || dhc < K_MIN_DIST || dnc < K_MIN_DIST || dno < K_MIN_DIST {
        K_MIN_HB
    } else {
        K_COUPLING / dho - K_COUPLING / dhc + K_COUPLING / dnc - K_COUPLING / dno
    };
    if r.is_nan() {
        return err("Error in function boost::math::round<d>(d): Value nan can not be represented in the target integer type.");
    }
    r = (r * 1000.0).round() / 1000.0;
    if r < K_MIN_HB {
        r = K_MIN_HB;
    }
    Ok(r)
}

#[inline]
fn push_best(slots: &mut [HBond; 2], partner: usize, e: f64) {
    if e < slots[0].energy {
        slots[1] = slots[0];
        slots[0] = HBond { partner: partner as i32, energy: e };
    } else if e < slots[1].energy {
        slots[1] = HBond { partner: partner as i32, energy: e };
    }
}

/// CSR list of residues whose C-alpha atoms are closer than 9 A, each list
/// sorted ascending (exactly the pairs upstream's double loop evaluates).
pub struct CaNeighbors {
    pub off: Vec<u32>,
    pub idx: Vec<u32>,
}

pub fn ca_neighbors(p: &Protein) -> CaNeighbors {
    let n = p.res.len();
    let pts: Vec<P3> = p.res.iter().map(|r| r.ca).collect();
    let grid = crate::grid::Grid::new(&pts, K_MIN_CA);
    let mut off = Vec::with_capacity(n + 1);
    let mut idx = Vec::with_capacity(n * 24);
    off.push(0u32);
    let mut tmp: Vec<u32> = Vec::with_capacity(64);
    let lim2 = K_MIN_CA * K_MIN_CA;
    for i in 0..n {
        tmp.clear();
        let pi = pts[i];
        grid.for_each_near(&pi, |j| {
            let ju = j as usize;
            if ju != i {
                let pj = pts[ju];
                let dx = pi[0] - pj[0];
                let dy = pi[1] - pj[1];
                let dz = pi[2] - pj[2];
                if dx * dx + dy * dy + dz * dz < lim2 {
                    tmp.push(j);
                }
            }
        });
        tmp.sort_unstable();
        idx.extend_from_slice(&tmp);
        off.push(idx.len() as u32);
    }
    CaNeighbors { off, idx }
}

/// CalculateHBondEnergies. For each donor the acceptors are visited in
/// ascending index order, which is the order upstream's i<j double loop
/// reaches them; with strict `<` updates the two kept bonds are identical.
pub fn hbonds(p: &Protein, nb: &CaNeighbors, acceptor: &mut [[HBond; 2]], donor: &mut [[HBond; 2]], lo: usize, hi: usize) -> Result<()> {
    if lo == 0 && hi == p.res.len() {
        acceptor[..hi].fill([NO_HB; 2]);
        donor[..hi].fill([NO_HB; 2]);
        // Evaluate each directed (donor r -> acceptor x) pair once in ascending r,
        // ascending x order: acceptor[r] sees x ascending, donor[x] sees r ascending.
        for r in 0..hi {
            if p.res[r].rtype == PRO {
                continue;
            }
            let list = &nb.idx[nb.off[r] as usize..nb.off[r + 1] as usize];
            let mut acc = [NO_HB; 2];
            for &x in list {
                let x = x as usize;
                if r != x + 1 {
                    let e = hbond_energy(p, r, x)?;
                    push_best(&mut acc, x, e);
                    push_best(&mut donor[x], r, e);
                }
            }
            acceptor[r] = acc;
        }
        return Ok(());
    }
    for r in lo..hi {
        let list = &nb.idx[nb.off[r] as usize..nb.off[r + 1] as usize];
        let mut acc = [NO_HB; 2];
        let mut don = [NO_HB; 2];
        for &x in list {
            let x = x as usize;
            // r as donor, x as acceptor; upstream skips donor == acceptor + 1
            if r != x + 1 {
                let e = hbond_energy(p, r, x)?;
                push_best(&mut acc, x, e);
            }
            // x as donor, r as acceptor
            if x != r + 1 {
                let e = hbond_energy(p, x, r)?;
                push_best(&mut don, x, e);
            }
        }
        acceptor[r - lo] = acc;
        donor[r - lo] = don;
    }
    Ok(())
}

#[inline]
fn test_bond(acceptor: &[[HBond; 2]], a: usize, b: usize) -> bool {
    let s = &acceptor[a];
    (s[0].partner == b as i32 && s[0].energy < K_MAX_HB) || (s[1].partner == b as i32 && s[1].energy < K_MAX_HB)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BType {
    Parallel,
    Anti,
}

#[derive(Clone, Debug)]
struct Bridge {
    btype: BType,
    sheet: u32,
    ladder: u32,
    i: Vec<u32>,
    j: Vec<u32>,
    chain_i: i8,
}

fn test_bridge(p: &Protein, acc: &[[HBond; 2]], i: usize, j: usize) -> Option<BType> {
    let a = p.prev(i)?;
    let c = p.next(i)?;
    let d = p.prev(j)?;
    let f = p.next(j)?;
    let (b, e) = (i, j);
    if !(p.no_chain_break(a, c) && p.no_chain_break(d, f)) {
        return None;
    }
    if (test_bond(acc, c, e) && test_bond(acc, e, a)) || (test_bond(acc, f, b) && test_bond(acc, b, d)) {
        Some(BType::Parallel)
    } else if (test_bond(acc, c, d) && test_bond(acc, f, a)) || (test_bond(acc, e, b) && test_bond(acc, b, e)) {
        Some(BType::Anti)
    } else {
        None
    }
}

fn linked(a: &Bridge, b: &Bridge) -> bool {
    let any = |x: &[u32], y: &[u32]| x.iter().any(|v| y.contains(v));
    any(&a.i, &b.i) || any(&a.i, &b.j) || any(&a.j, &b.i) || any(&a.j, &b.j)
}

/// CalculateBetaSheets
pub fn beta_sheets(p: &Protein, a: &mut Assignment) {
    let n = p.res.len();
    let acc = &a.acceptor;
    let mut bridges: Vec<Bridge> = Vec::new();
    if n > 4 {
        let mut cand: Vec<usize> = Vec::with_capacity(16);
        let mut i = 1usize;
        while i + 4 < n {
            // every bridge needs a bond whose acceptor is j or prev(j), donated by i or next(i)
            cand.clear();
            for &dn in &[i, i + 1] {
                for s in &acc[dn] {
                    if s.partner >= 0 && s.energy < K_MAX_HB {
                        let x = s.partner as usize;
                        cand.push(x);
                        cand.push(x + 1);
                    }
                }
            }
            cand.sort_unstable();
            cand.dedup();
            for &j in &cand {
                if j < i + 3 || j + 1 >= n {
                    continue;
                }
                let t = match test_bridge(p, acc, i, j) {
                    Some(t) => t,
                    None => continue,
                };
                let mut found = false;
                for br in bridges.iter_mut() {
                    if t != br.btype || i as u32 != br.i.last().unwrap().wrapping_add(1) {
                        continue;
                    }
                    if t == BType::Parallel && br.j.last().unwrap().wrapping_add(1) == j as u32 {
                        br.i.push(i as u32);
                        br.j.push(j as u32);
                        found = true;
                        break;
                    }
                    if t == BType::Anti && br.j[0].wrapping_sub(1) == j as u32 {
                        br.i.push(i as u32);
                        br.j.insert(0, j as u32);
                        found = true;
                        break;
                    }
                }
                if !found {
                    bridges.push(Bridge {
                        btype: t,
                        sheet: 0,
                        ladder: 0,
                        i: vec![i as u32],
                        j: vec![j as u32],
                        chain_i: p.res[i].chain as i8,
                    });
                }
            }
            i += 1;
        }
    }

    // extend ladders
    crate::cxxsort::sort(&mut bridges, &|x: &Bridge, y: &Bridge| {
        x.chain_i < y.chain_i || (x.chain_i == y.chain_i && x.i[0] < y.i[0])
    });

    let mut i = 0usize;
    while i < bridges.len() {
        let mut j = i + 1;
        while j < bridges.len() {
            let ibi = bridges[i].i[0];
            let iei = *bridges[i].i.last().unwrap();
            let jbi = bridges[i].j[0];
            let jei = *bridges[i].j.last().unwrap();
            let ibj = bridges[j].i[0];
            let iej = *bridges[j].i.last().unwrap();
            let jbj = bridges[j].j[0];
            let jej = *bridges[j].j.last().unwrap();

            if bridges[i].btype != bridges[j].btype
                || !p.no_chain_break(ibi.min(ibj) as usize, iei.max(iej) as usize)
                || !p.no_chain_break(jbi.min(jbj) as usize, jei.max(jej) as usize)
                || ibj.wrapping_sub(iei) >= 6
                || (iei >= ibj && ibi <= iej)
            {
                j += 1;
                continue;
            }
            let bulge = if bridges[i].btype == BType::Parallel {
                (jbj.wrapping_sub(jei) < 6 && ibj.wrapping_sub(iei) < 3) || jbj.wrapping_sub(jei) < 3
            } else {
                (jbi.wrapping_sub(jej) < 6 && ibj.wrapping_sub(iei) < 3) || jbi.wrapping_sub(jej) < 3
            };
            if bulge {
                let bj = bridges.remove(j);
                let bi = &mut bridges[i];
                bi.i.extend_from_slice(&bj.i);
                if bi.btype == BType::Parallel {
                    bi.j.extend_from_slice(&bj.j);
                } else {
                    let mut nj = bj.j.clone();
                    nj.extend_from_slice(&bi.j);
                    bi.j = nj;
                }
                // --j; ++j  => same j
                continue;
            }
            j += 1;
        }
        i += 1;
    }

    // Sheet
    for br in &bridges {
        let nn = br.i.len().min(HIST);
        if br.btype == BType::Parallel {
            a.hist_parallel[nn - 1] += 1;
        } else {
            a.hist_antiparallel[nn - 1] += 1;
        }
    }
    let mut ladderset: std::collections::BTreeSet<usize> = (0..bridges.len()).collect();
    let mut sheet = 1u32;
    let mut ladder = 0u32;
    while let Some(&first) = ladderset.iter().next() {
        ladderset.remove(&first);
        let mut sheetset: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
        sheetset.insert(first);
        loop {
            let mut add = None;
            'outer: for &x in &sheetset {
                for &y in &ladderset {
                    if linked(&bridges[x], &bridges[y]) {
                        add = Some(y);
                        break 'outer;
                    }
                }
            }
            match add {
                Some(y) => {
                    sheetset.insert(y);
                    ladderset.remove(&y);
                }
                None => break,
            }
        }
        for &x in &sheetset {
            bridges[x].ladder = ladder;
            bridges[x].sheet = sheet;
            ladder += 1;
        }
        let nl = sheetset.len().min(HIST);
        let firstb = *sheetset.iter().next().unwrap();
        if nl == 1 && bridges[firstb].i.len() > 1 {
            a.hist_ladders[0] += 1;
        } else if nl > 1 {
            a.hist_ladders[nl - 1] += 1;
        }
        sheet += 1;
    }

    for br in &bridges {
        let betai = br.i.iter().any(|&l| a.partner[l as usize][0].partner >= 0) as usize;
        let betaj = br.j.iter().any(|&l| a.partner[l as usize][0].partner >= 0) as usize;
        let ss = if br.i.len() > 1 { crate::dssp::SS_STRAND } else { SS_BRIDGE };
        let par = br.btype == BType::Parallel;
        let span = br.i.last().unwrap().wrapping_sub(br.i[0]).wrapping_add(2);
        if par {
            a.n_hb_parallel = a.n_hb_parallel.wrapping_add(span);
            for (k, &ii) in br.i.iter().enumerate() {
                a.partner[ii as usize][betai] = BridgePartner { partner: br.j[k] as i32, ladder: br.ladder, parallel: true };
            }
            for (k, &jj) in br.j.iter().enumerate() {
                a.partner[jj as usize][betaj] = BridgePartner { partner: br.i[k] as i32, ladder: br.ladder, parallel: true };
            }
        } else {
            a.n_hb_antiparallel = a.n_hb_antiparallel.wrapping_add(span);
            let nj = br.j.len();
            for (k, &ii) in br.i.iter().enumerate() {
                a.partner[ii as usize][betai] =
                    BridgePartner { partner: br.j[nj - 1 - k] as i32, ladder: br.ladder, parallel: false };
            }
            let ni = br.i.len();
            for (k, &jj) in br.j.iter().enumerate() {
                a.partner[jj as usize][betaj] =
                    BridgePartner { partner: br.i[ni - 1 - k] as i32, ladder: br.ladder, parallel: false };
            }
        }
        for r in br.i[0]..=*br.i.last().unwrap() {
            let r = r as usize;
            if a.ss[r] != SS_STRAND {
                a.ss[r] = ss;
            }
            a.sheet[r] = br.sheet;
        }
        for r in br.j[0]..=*br.j.last().unwrap() {
            let r = r as usize;
            if a.ss[r] != SS_STRAND {
                a.ss[r] = ss;
            }
            a.sheet[r] = br.sheet;
        }
    }
}

/// CalculateAlphaHelices (helices, turns, bends)
pub fn alpha_helices(p: &Protein, a: &mut Assignment) {
    let n = p.res.len();
    for &(cs, ce) in &p.chains {
        for stride in 3usize..=5 {
            let len = ce - cs;
            if len < stride {
                continue;
            }
            let k = stride - 3;
            let mut i = 0usize;
            while i + stride < len {
                let ri = cs + i;
                let rs = cs + i + stride;
                if test_bond(&a.acceptor, rs, ri) && p.no_chain_break(ri, rs) {
                    a.helix[rs][k] = HX_END;
                    for j in ri + 1..rs {
                        if a.helix[j][k] == HX_NONE {
                            a.helix[j][k] = HX_MIDDLE;
                        }
                    }
                    if a.helix[ri][k] == HX_END {
                        a.helix[ri][k] = HX_STARTEND;
                    } else {
                        a.helix[ri][k] = HX_START;
                    }
                }
                i += 1;
            }
        }
    }
    for r in 0..n {
        let kappa = kappa(p, r);
        a.bend[r] = kappa != 360.0 && kappa > 70.0;
    }
    let is_start = |a: &Assignment, r: usize, stride: usize| {
        let f = a.helix[r][stride - 3];
        f == HX_START || f == HX_STARTEND
    };
    let mut i = 1usize;
    while i + 4 < n {
        if is_start(a, i, 4) && is_start(a, i - 1, 4) {
            for j in i..=i + 3 {
                a.ss[j] = SS_ALPHA;
            }
        }
        i += 1;
    }
    let mut i = 1usize;
    while i + 3 < n {
        if is_start(a, i, 3) && is_start(a, i - 1, 3) {
            let empty = (i..=i + 2).all(|j| a.ss[j] == SS_LOOP || a.ss[j] == SS_310);
            if empty {
                for j in i..=i + 2 {
                    a.ss[j] = SS_310;
                }
            }
        }
        i += 1;
    }
    let mut i = 1usize;
    while i + 5 < n {
        if is_start(a, i, 5) && is_start(a, i - 1, 5) {
            let empty = (i..=i + 4).all(|j| a.ss[j] == SS_LOOP || a.ss[j] == SS_PI);
            if empty {
                for j in i..=i + 4 {
                    a.ss[j] = SS_PI;
                }
            }
        }
        i += 1;
    }
    let mut i = 1usize;
    while i + 1 < n {
        if a.ss[i] == SS_LOOP {
            let mut is_turn = false;
            'o: for stride in 3usize..=5 {
                for k in 1..stride {
                    if i >= k && is_start(a, i - k, stride) {
                        is_turn = true;
                        break 'o;
                    }
                }
            }
            if is_turn {
                a.ss[i] = SS_TURN;
            } else if a.bend[i] {
                a.ss[i] = SS_BEND;
            }
        }
        i += 1;
    }
}

// ---- geometry (primitives-3d.cpp) ----

#[inline]
fn sub(a: &P3, b: &P3) -> P3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn dot(a: &P3, b: &P3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn cross(a: &P3, b: &P3) -> P3 {
    [a[1] * b[2] - b[1] * a[2], a[2] * b[0] - b[2] * a[0], a[0] * b[1] - b[0] * a[1]]
}

pub fn dihedral(p1: &P3, p2: &P3, p3: &P3, p4: &P3) -> f64 {
    let v12 = sub(p1, p2);
    let v43 = sub(p4, p3);
    let z = sub(p2, p3);
    let p = cross(&z, &v12);
    let x = cross(&z, &v43);
    let y = cross(&z, &x);
    let mut u = dot(&x, &x);
    let mut v = dot(&y, &y);
    let mut result = 360.0;
    if u > 0.0 && v > 0.0 {
        u = dot(&p, &x) / u.sqrt();
        v = dot(&p, &y) / v.sqrt();
        if u != 0.0 || v != 0.0 {
            result = m::atan2(v, u) * 180.0 / crate::util::k_pi();
        }
    }
    result
}

pub fn cosinus_angle(p1: &P3, p2: &P3, p3: &P3, p4: &P3) -> f64 {
    let v12 = sub(p1, p2);
    let v34 = sub(p3, p4);
    let x = dot(&v12, &v12) * dot(&v34, &v34);
    if x > 0.0 {
        dot(&v12, &v34) / x.sqrt()
    } else {
        0.0
    }
}

pub fn phi(p: &Protein, r: usize) -> f64 {
    match p.prev(r) {
        Some(pr) if p.no_chain_break(pr, r) => dihedral(&p.res[pr].c, &p.res[r].n, &p.res[r].ca, &p.res[r].c),
        _ => 360.0,
    }
}

pub fn psi(p: &Protein, r: usize) -> f64 {
    match p.next(r) {
        Some(nx) if p.no_chain_break(r, nx) => dihedral(&p.res[r].n, &p.res[r].ca, &p.res[r].c, &p.res[nx].n),
        _ => 360.0,
    }
}

pub fn alpha(p: &Protein, r: usize) -> (f64, u8) {
    let nn = p.next(r).and_then(|x| p.next(x));
    if let (Some(pr), Some(nn)) = (p.prev(r), nn) {
        if p.no_chain_break(pr, nn) {
            let nx = r + 1;
            let a = dihedral(&p.res[pr].ca, &p.res[r].ca, &p.res[nx].ca, &p.res[nn].ca);
            return (a, if a < 0.0 { b'-' } else { b'+' });
        }
    }
    (360.0, b' ')
}

pub fn kappa(p: &Protein, r: usize) -> f64 {
    let pp = p.prev(r).and_then(|x| p.prev(x));
    let nn = p.next(r).and_then(|x| p.next(x));
    if let (Some(pp), Some(nn)) = (pp, nn) {
        if p.no_chain_break(pp, nn) {
            let ckap = cosinus_angle(&p.res[r].ca, &p.res[pp].ca, &p.res[nn].ca, &p.res[r].ca);
            let skap = (1.0 - ckap * ckap).sqrt();
            return m::atan2(skap, ckap) * 180.0 / crate::util::k_pi();
        }
    }
    360.0
}

pub fn tco(p: &Protein, r: usize) -> f64 {
    match p.prev(r) {
        Some(pr) if p.no_chain_break(pr, r) => cosinus_angle(&p.res[r].c, &p.res[r].o, &p.res[pr].c, &p.res[pr].o),
        _ => 0.0,
    }
}

impl Assignment {
    pub fn new(n: usize) -> Self {
        Assignment {
            acceptor: vec![[NO_HB; 2]; n],
            donor: vec![[NO_HB; 2]; n],
            partner: vec![[NO_BP; 2]; n],
            sheet: vec![0; n],
            helix: vec![[HX_NONE; 3]; n],
            bend: vec![false; n],
            ss: vec![SS_LOOP; n],
            acc: vec![0.0; n],
            n_hb_parallel: 0,
            n_hb_antiparallel: 0,
            hist_parallel: [0; HIST],
            hist_antiparallel: [0; HIST],
            hist_ladders: [0; HIST],
        }
    }
}

/// Everything except the accessibility (which is computed by `surface`,
/// possibly on the GPU, and stored into `acc` separately).
pub fn assign_structure(p: &Protein) -> Result<Assignment> {
    let n = p.res.len();
    let mut a = Assignment::new(n);
    let nb = ca_neighbors(p);
    hbonds(p, &nb, &mut a.acceptor, &mut a.donor, 0, n)?;
    beta_sheets(p, &mut a);
    alpha_helices(p, &mut a);
    Ok(a)
}
