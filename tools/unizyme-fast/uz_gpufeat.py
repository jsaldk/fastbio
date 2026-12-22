"""GPU-batched UniZyme structure features: a drop-in for the CPU stage of uz_run.py.

Produces, per protein, the same dict uz_run.collect_pack returns:
  seq, residue_id, coord [L,5,3] f32, dssp [L,9] f32, plddt, seq_match
without Biopython or the mkdssp subprocess:
- seq/coord = features/get_features.extract_seq_and_coord_features (standard ATOM residues with N/CA/C/O;
  coord = N, CA, C, O, side-chain mean in file order, CA if none; float32 sequential mean like numpy).
- dssp = get_features.parse_dssp_file over tools/mkdssp (DSSP 2.0.4, CMBI 2012): [min(1, ACC/rasa_std), one-hot of
  'HBEGITSC']. Ported from the 2.0.4 source (structure.cpp): Kabsch-Sander energies with 3-decimal rounding and the
  2-best acceptor slots, 2.0.4 helix order (H over E/B, then G, then I, no pi priority, no PPII), bridges/ladders/
  bulges with uint32 arithmetic, kappa bends, and the 401-dot Fibonacci-sphere ACC with DSSP radii.
  Source used for the port: snapshot.debian.org dssp_2.0.4.orig.tar.gz (sha1 af7e15f16a732bed4f6631557d6c84bffbb934bc),
  src/structure.cpp + src/dssp.cpp. DSSP >= 2.1 (pi-helix priority) and 4.x (PPII) assign differently by design.
O(L^2) energies, bridge masks and the ACC dot test run batched in float64 on the GPU; the ladder/bulge merge and the
helix/turn windows run per protein on the host (sparse, sub-ms).
Inputs: atom records from parse_pdb_text (PDB files) or from_atlas_blob (folds_1B structure blobs; coordinates are
quantised to the 3 decimals the PDB writer would print, so both routes give identical features).
"""
import hashlib, math
from collections import deque

import numpy as np
import torch

THREE_TO_ONE = {'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
                'LYS': 'K', 'LEU': 'L', 'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R', 'SER': 'S',
                'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y'}
ONE2THREE = {v: k for k, v in THREE_TO_ONE.items()}
ATOM37 = ['N', 'CA', 'C', 'CB', 'O', 'CG', 'CG1', 'CG2', 'OG', 'OG1', 'SG', 'CD', 'CD1', 'CD2', 'ND1', 'ND2',
          'OD1', 'OD2', 'SD', 'CE', 'CE1', 'CE2', 'CE3', 'NE', 'NE1', 'NE2', 'OE1', 'OE2', 'CH2', 'NH1', 'NH2',
          'OH', 'CZ', 'CZ2', 'CZ3', 'NZ', 'OXT']
BB = ('N', 'CA', 'C', 'O')
AA_TYPE = 'ACDEFGHIKLMNPQRSTVWY'
SS_TYPE = 'HBEGITSC'
RASA_STD = [115, 135, 150, 190, 210, 75, 195, 175, 200, 170, 185, 160, 145, 180, 225, 115, 140, 155, 255, 230]

# DSSP 2.0.4 constants (structure.cpp)
K_COUPLING = -27.888
K_MIN_HB, K_MAX_HB, K_MIN_DIST, K_MIN_CA, K_MAX_PEPTIDE = -9.9, -0.5, 0.5, 9.0, 2.5
R_BB = (1.65, 1.87, 1.76, 1.4)  # N CA C O
R_SIDE, R_WATER = 1.8, 1.4
LOOP, HELIX_A, BRIDGE, STRAND, HELIX_G, HELIX_I, TURN, BEND = range(8)
SS_CHAR = 'HBEGITS '  # index by the codes above: alphahelix, betabridge, strand, helix_3, helix_5, turn, bend, loop
_CODE2CHAR = {HELIX_A: 'H', BRIDGE: 'B', STRAND: 'E', HELIX_G: 'G', HELIX_I: 'I', TURN: 'T', BEND: 'S', LOOP: 'C'}


def _surface_dots(n=200):
    """MSurfaceDots(200): 401 Fibonacci points and the sequential weight sums (surface += weight per free dot)."""
    kpi = 4 * math.atan(1.0)
    p = 2 * n + 1
    gr = (1 + math.sqrt(5.0)) / 2
    w = (4 * kpi) / p
    pts = []
    for i in range(-n, n + 1):
        lat = math.asin((2.0 * i) / p)
        lon = math.fmod(i, gr) * 2 * kpi / gr
        pts.append((math.sin(lon) * math.cos(lat), math.cos(lon) * math.cos(lat), math.sin(lat)))
    cum = [0.0]
    for _ in range(p):
        cum.append(cum[-1] + w)
    return np.array(pts, np.float64), np.array(cum, np.float64)


DOTS, DOT_CUMW = _surface_dots()


# ----------------------------------------------------------------------------------------------- atom records
class Prot:
    """One structure as residues in file order (first model). bb [R,4,3] f64 and bbm [R,4] for N/CA/C/O;
    side-chain atoms flat: sc [M,3] f64, sc_res [M], sc_h [M] (hydrogen: kept for the coord mean, dropped by DSSP)."""
    __slots__ = ('key', 'resname', 'het', 'resseq', 'chain', 'bb', 'bbm', 'sc', 'sc_res', 'sc_h', 'ca_b')

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def from_atlas_blob(key, d):
    """folds_1B decoded blob (atlas_to_pdb.decode) -> Prot, exactly what atlas_to_pdb.to_pdb + a PDB parser would see."""
    seq = d['sequence']
    mask = np.asarray(d['atom37_mask'], bool)
    pos = np.asarray(d['atom37_positions'], np.float32)
    if pos.shape == mask.shape + (3,):
        full = pos
    else:
        full = np.zeros(mask.shape + (3,), np.float32); full[mask] = pos.reshape(-1, 3)
    conf = np.asarray(d.get('confidence', np.zeros(len(seq))), np.float32)
    if conf.size and conf.max() <= 1.0:
        conf = conf * 100.0
    R = len(seq)
    # '%8.3f' of a float32 then float(): float32*1000 is exact in float64, so rint == correct decimal rounding
    q = np.rint(full[:R].astype(np.float64) * 1000.0) / 1000.0
    m = mask[:R]
    bbi = [0, 1, 2, 4]
    bb = q[:, bbi]; bbm = m[:, bbi]
    scm = m.copy(); scm[:, bbi] = False
    rr, aa = np.nonzero(scm)  # row-major: residue order, then atom37 order = to_pdb file order
    b = np.zeros(R)  # to_pdb writes 0.00 past the end of confidence
    cb = conf[:R].astype(np.float64)
    b[:cb.size] = np.rint(cb * 100.0) / 100.0
    b[~m[:, 1]] = np.nan
    return Prot(key=key, resname=[ONE2THREE.get(a, 'UNK') for a in seq], het=np.zeros(R, bool),
                resseq=np.arange(1, R + 1), chain=np.zeros(R, np.int64), bb=bb, bbm=bbm, sc=q[rr, aa],
                sc_res=rr.astype(np.int64), sc_h=np.zeros(rr.size, bool), ca_b=b)


def parse_pdb_text(key, txt):
    """Fixed-column PDB reader -> Prot (ATOM/HETATM of the first MODEL; first altloc; DSSP 2.0.4 residue grouping)."""
    rows = []
    for l in txt.splitlines():
        if l.startswith('ENDMDL'):
            break
        if (l.startswith('ATOM  ') or l.startswith('HETATM')) and len(l) >= 54:
            rows.append(l.ljust(80)[:80])
    if not rows:
        raise ValueError(f'{key}: no ATOM records')
    a = np.frombuffer(''.join(rows).encode('latin-1'), np.uint8).reshape(len(rows), 80)

    def col(s, e):
        return np.ascontiguousarray(a[:, s:e]).view(f'S{e - s}').ravel()
    alt = col(16, 17)
    keep = np.ones(len(rows), bool)
    if (alt != b' ').any():  # first altloc only (DSSP and Biopython agree when altlocs are absent)
        first = alt[alt != b' '][0]
        keep = (alt == b' ') | (alt == first)
    a = a[keep]
    name = np.char.strip(col(12, 16).astype('U4'))
    resn = np.char.strip(col(17, 20).astype('U3'))
    chain = col(21, 22)
    rseq = col(22, 26).astype(np.int64)
    icode = col(26, 27)
    het = col(0, 6) == b'HETATM'
    xyz = np.stack([col(30, 38).astype(np.float64), col(38, 46).astype(np.float64), col(46, 54).astype(np.float64)], 1)
    elem = np.char.strip(col(76, 78).astype('U2'))
    isH = (elem == 'H') | (elem == 'D')
    bfac = np.array([float(x) if x.strip() else 0.0 for x in col(60, 66).astype('U6')]) if len(a) else np.zeros(0)
    n = len(a)
    new = np.ones(n, bool)
    new[1:] = (chain[1:] != chain[:-1]) | (rseq[1:] != rseq[:-1]) | (icode[1:] != icode[:-1])
    rid = np.cumsum(new) - 1
    R = int(rid[-1]) + 1
    first = np.nonzero(new)[0]
    _, chain_idx = np.unique(chain, return_inverse=True)
    bb = np.zeros((R, 4, 3)); bbm = np.zeros((R, 4), bool)
    scsel = np.ones(n, bool)
    for k, nm in enumerate(BB):
        s = np.nonzero(name == nm)[0]
        s = s[::-1]  # keep the first occurrence per residue
        bb[rid[s], k] = xyz[s]; bbm[rid[s], k] = True
        scsel &= name != nm
    ca_b = np.full(R, np.nan)
    s = np.nonzero(name == 'CA')[0][::-1]
    ca_b[rid[s]] = bfac[s]
    return Prot(key=key, resname=list(resn[first]), het=het[first], resseq=rseq[first], chain=chain_idx[first],
                bb=bb, bbm=bbm, sc=xyz[scsel], sc_res=rid[scsel], sc_h=isH[scsel], ca_b=ca_b)


# ------------------------------------------------------------------------------------- residue sets per path
def _residue_sets(p):
    full = p.bbm.all(1)
    dssp_idx = np.nonzero(full)[0]  # mkdssp keeps any residue with N/CA/C/O (UNK too; it is 'X' and dropped later)
    std = np.array([r in THREE_TO_ONE for r in p.resname])
    bio_idx = np.nonzero(full & std & ~p.het)[0]  # get_clean_residues + backbone check
    return dssp_idx, bio_idx


def seq_coord(p, bio_idx):
    """extract_seq_and_coord_features for one chain: seq, residue ids, coord [L,5,3] float32."""
    seq = ''.join(THREE_TO_ONE[p.resname[i]] for i in bio_idx)
    L = len(bio_idx)
    bb32 = p.bb[bio_idx].astype(np.float32)
    pos = {int(r): k for k, r in enumerate(bio_idx)}
    sel = np.array([r in pos for r in p.sc_res.tolist()], bool) if p.sc_res.size else np.zeros(0, bool)
    sres = np.array([pos[r] for r in p.sc_res[sel].tolist()], np.int64)
    sxyz = p.sc[sel].astype(np.float32)
    cnt = np.bincount(sres, minlength=L)
    slot = np.zeros(sres.size, np.int64)
    if sres.size:
        st = np.r_[0, np.cumsum(cnt)[:-1]]
        slot = np.arange(sres.size) - st[sres]  # p.sc is residue-ordered
    S = int(cnt.max()) if L and cnt.size else 0
    pad = np.zeros((L, max(S, 1), 3), np.float32)
    if sres.size:
        pad[sres, slot] = sxyz
    acc = pad[:, 0].copy()
    for k in range(1, S):  # numpy axis-0 mean of a (k,3) float32 array = sequential float32 sum, then divide
        acc = acc + pad[:, k]
    cen = acc / np.maximum(cnt, 1).astype(np.float32)[:, None]
    cen = np.where(cnt[:, None] > 0, cen, bb32[:, 1])
    coord = np.concatenate([bb32, cen[:, None]], 1).astype(np.float32)
    return seq, [int(x) for x in p.resseq[bio_idx]], coord


# --------------------------------------------------------------------------------------------- DSSP on GPU
def _boost_round(x):
    """boost::math::round (half away from zero, ceil/floor form) on a float64 tensor."""
    pos = torch.ceil(x)
    pos = torch.where(pos - x > 0.5, pos - 1, pos)
    neg = torch.floor(x)
    neg = torch.where(x - neg > 0.5, neg + 1, neg)
    out = torch.where(x > 0, pos, neg)
    return torch.where((x > -0.5) & (x < 0.5), torch.zeros_like(x), out)


def _dist(a, b):
    d = a - b
    return torch.sqrt(d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1] + d[..., 2] * d[..., 2])


@torch.no_grad()
def dssp_backbone(items, dev):
    """items: list of (bb [n,4,3] f64, chain_start [n] bool, is_pro [n] bool). Returns per item a dict of host arrays:
    start3/4/5 [n] bool (IsHelixStart), bend [n] bool, seg [n] int (NoChainBreak(a,b) <=> seg[a]==seg[b]),
    bridges [k,3] (i, j, parallel) in mkdssp's discovery order."""
    B = len(items); L = max(len(it[0]) for it in items)
    X = torch.zeros(B, L, 4, 3, dtype=torch.float64)
    cs = torch.ones(B, L, dtype=torch.bool); pro = torch.zeros(B, L, dtype=torch.bool)
    nres = torch.tensor([len(it[0]) for it in items])
    for b, (bb, c, pr) in enumerate(items):
        n = len(bb)
        X[b, :n] = torch.from_numpy(bb); cs[b, :n] = torch.from_numpy(c); pro[b, :n] = torch.from_numpy(pr)
    X, cs, pro, nres = X.to(dev), cs.to(dev), pro.to(dev), nres.to(dev)
    ar = torch.arange(L, device=dev)
    valid = ar[None] < nres[:, None]
    N, CA, C, O = X[:, :, 0], X[:, :, 1], X[:, :, 2], X[:, :, 3]
    has_prev = valid & ~cs
    has_prev[:, 0] = False
    Cp = torch.roll(C, 1, 1); Op = torch.roll(O, 1, 1)
    brk = has_prev & (_dist(Cp, N) > K_MAX_PEPTIDE)
    seg = torch.cumsum((~has_prev | brk).long(), 1)
    seg = torch.where(valid, seg, -1 - ar[None].expand(B, L))  # padding never matches anything
    co = Cp - Op
    cod = _dist(Cp, Op)
    Hs = N + co / cod[..., None]
    H = torch.where((has_prev & ~pro)[..., None], Hs, N)
    # H-bond energies E[b, donor, acceptor]
    caD = _dist(CA[:, :, None], CA[:, None, :])
    don = ar[None, :, None]; acc = ar[None, None, :]
    comp = valid[:, :, None] & valid[:, None, :] & (caD < K_MIN_CA) & (don != acc) & (acc != don - 1) & ~pro[:, :, None]
    dHO = _dist(H[:, :, None], O[:, None, :]); dHC = _dist(H[:, :, None], C[:, None, :])
    dNC = _dist(N[:, :, None], C[:, None, :]); dNO = _dist(N[:, :, None], O[:, None, :])
    E = K_COUPLING / dHO - K_COUPLING / dHC + K_COUPLING / dNC - K_COUPLING / dNO
    close = (dHO < K_MIN_DIST) | (dHC < K_MIN_DIST) | (dNC < K_MIN_DIST) | (dNO < K_MIN_DIST)
    E = torch.where(close, torch.full_like(E, K_MIN_HB), E)
    E = _boost_round(E * 1000) / 1000
    E = torch.clamp(E, min=K_MIN_HB)
    del dHO, dHC, dNC, dNO, caD
    Ec = torch.where(comp & (E < 0), E, torch.full_like(E, float('inf')))
    v, ix = torch.sort(Ec, dim=2, stable=True)  # ascending partner index among ties = mkdssp visit order
    Hb = torch.zeros(B, L, L, dtype=torch.bool, device=dev)
    for k in range(2):
        Hb.scatter_(2, ix[:, :, k:k + 1], (v[:, :, k:k + 1] < K_MAX_HB))
    del Ec, v, ix, E
    # helix starts: TestBond(i+n -> i) and NoChainBreak(i, i+n)
    starts = []
    for s in (3, 4, 5):
        st = torch.zeros(B, L, dtype=torch.bool, device=dev)
        if L > s:
            ii = ar[:L - s]
            st[:, :L - s] = Hb[:, ii + s, ii] & valid[:, s:] & (seg[:, :L - s] == seg[:, s:])
        starts.append(st)
    # bends: kappa(CA i-2, i, i+2) > 70 with NoChainBreak(i-2, i+2)
    bend = torch.zeros(B, L, dtype=torch.bool, device=dev)
    if L > 4:
        c0, c1, c2 = CA[:, :-4], CA[:, 2:-2], CA[:, 4:]
        v12 = c1 - c0; v34 = c2 - c1
        dot = lambda a, b: a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]  # noqa: E731
        x = dot(v12, v12) * dot(v34, v34)
        ck = torch.where(x > 0, dot(v12, v34) / torch.sqrt(torch.where(x > 0, x, torch.ones_like(x))), torch.zeros_like(x))
        kap = torch.atan2(torch.sqrt(1 - ck * ck), ck) * 180 / (4 * math.atan(1.0))
        ok = (seg[:, :-4] == seg[:, 4:]) & valid[:, 4:]
        bend[:, 2:-2] = ok & (kap > 70)
    # bridges (TestBridge): a=i-1 b=i c=i+1 d=j-1 e=j f=j+1; TestBond(x, y) = Hb[x, y]
    Hp = torch.zeros(B, L + 2, L + 2, dtype=torch.bool, device=dev); Hp[:, 1:L + 1, 1:L + 1] = Hb
    Tp = Hp.transpose(1, 2)
    I, J = slice(1, L + 1), slice(1, L + 1)
    Ip1 = Jp1 = slice(2, L + 2); Im1 = Jm1 = slice(0, L)
    par = (Hp[:, Ip1, J] & Tp[:, Im1, J]) | (Tp[:, I, Jp1] & Hp[:, I, Jm1])
    anti = (Hp[:, Ip1, Jm1] & Tp[:, Im1, Jp1]) | (Tp[:, I, J] & Hp[:, I, J])
    segp = torch.full((B, L + 2), -10**9, dtype=seg.dtype, device=dev); segp[:, 1:L + 1] = seg
    segp[:, 0] = -10**9 + 1; segp[:, L + 1] = -10**9 + 2
    okI = segp[:, 0:L] == segp[:, 2:L + 2]  # NoChainBreak(i-1, i+1), both exist
    n_ = nres[:, None, None]
    rng = (ar[None, :, None] >= 1) & (ar[None, :, None] + 4 < n_) & (ar[None, None, :] >= ar[None, :, None] + 3) & \
          (ar[None, None, :] + 1 < n_)
    ok = rng & okI[:, :, None] & okI[:, None, :]
    par = par & ok
    anti = anti & ok & ~par
    br = (par | anti).nonzero()  # row-major (b, i, j)
    brp = par[br[:, 0], br[:, 1], br[:, 2]]
    st = torch.stack(starts, 1).cpu().numpy(); bend = bend.cpu().numpy(); seg = seg.cpu().numpy()
    br = br.cpu().numpy(); brp = brp.cpu().numpy()
    cut = np.searchsorted(br[:, 0], np.arange(B + 1))
    out = []
    for b in range(B):
        n = len(items[b][0])
        s = slice(cut[b], cut[b + 1])
        out.append({'start3': st[b, 0, :n], 'start4': st[b, 1, :n], 'start5': st[b, 2, :n], 'bend': bend[b, :n],
                    'seg': seg[b, :n], 'bridges': np.c_[br[s, 1], br[s, 2], brp[s]]})
    return out


def _u32(x):
    return x if x >= 0 else x + (1 << 32)


def assign_ss(n, r):
    """CalculateBetaSheets (SS part) + CalculateAlphaHelices for one protein -> codes [n] (LOOP..BEND)."""
    seg = r['seg']
    ncb = lambda a, b: seg[a] == seg[b]  # noqa: E731
    ladders = []  # [parallel, i deque, j deque]
    for i, j, p in r['bridges'].tolist():
        for lad in ladders:
            if p != lad[0] or i != lad[1][-1] + 1:
                continue
            if p and lad[2][-1] + 1 == j:
                lad[1].append(i); lad[2].append(j); break
            if not p and lad[2][0] - 1 == j:
                lad[1].append(i); lad[2].appendleft(j); break
        else:
            ladders.append([p, deque([i]), deque([j])])
    ladders.sort(key=lambda x: x[1][0])  # std::sort by i.front() (insertion sort, i.e. stable, up to 16 ladders)
    a = 0
    while a < len(ladders):
        b = a + 1
        while b < len(ladders):
            A, Bl = ladders[a], ladders[b]
            ibi, iei, jbi, jei = A[1][0], A[1][-1], A[2][0], A[2][-1]
            ibj, iej, jbj, jej = Bl[1][0], Bl[1][-1], Bl[2][0], Bl[2][-1]
            if (A[0] != Bl[0] or not ncb(min(ibi, ibj), max(iei, iej)) or not ncb(min(jbi, jbj), max(jei, jej))
                    or _u32(ibj - iei) >= 6 or (iei >= ibj and ibi <= iej)):
                b += 1; continue
            if A[0]:
                bulge = (_u32(jbj - jei) < 6 and _u32(ibj - iei) < 3) or _u32(jbj - jei) < 3
            else:
                bulge = (_u32(jbi - jej) < 6 and _u32(ibj - iei) < 3) or _u32(jbi - jej) < 3
            if bulge:
                A[1].extend(Bl[1])
                if A[0]:
                    A[2].extend(Bl[2])
                else:
                    A[2] = deque(list(Bl[2]) + list(A[2]))
                del ladders[b]
            else:
                b += 1
        a += 1
    ss = np.full(n, LOOP, np.int8)
    for p, li, lj in ladders:
        s = STRAND if len(li) > 1 else BRIDGE
        for lo, hi in ((li[0], li[-1]), (lj[0], lj[-1])):
            seg_ = ss[lo:hi + 1]
            seg_[seg_ != STRAND] = s
    s3, s4, s5 = r['start3'], r['start4'], r['start5']
    if n > 5:  # H: i in [1, n-5], residues i..i+3
        hit = np.nonzero(s4[1:n - 4] & s4[0:n - 5])[0] + 1
        for d in range(4):
            ss[hit + d] = HELIX_A
    for stride, code, need in ((3, HELIX_G, 4), (5, HELIX_I, 6)):  # G: i+3<n, I: i+5<n; window i..i+stride-1
        if n > need - 1:
            m = n - need + 1  # i in [1, n-need]
            hit = np.nonzero(s3[1:m] & s3[0:m - 1] if stride == 3 else s5[1:m] & s5[0:m - 1])[0] + 1
            free = (ss == LOOP) | (ss == code)
            for i in hit.tolist():  # order-independent: writes of `code` keep later windows free
                if free[i:i + stride].all():
                    ss[i:i + stride] = code
    turn = np.zeros(n, bool)
    for stride, st in ((3, s3), (4, s4), (5, s5)):
        for k in range(1, stride):
            turn[k:] |= st[:n - k]
    idx = np.arange(n)
    inner = (idx >= 1) & (idx + 1 < n) & (ss == LOOP)
    ss[inner & turn] = TURN
    ss[inner & ~turn & r['bend']] = BEND
    return ss


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _free_dots_kernel(dots, rad, st, cn, rel, rr, out, ND: tl.constexpr, BLOCK: tl.constexpr):
        a = tl.program_id(0)
        o = tl.arange(0, BLOCK)
        m = o < ND
        r = tl.load(rad + a)
        x = tl.load(dots + o * 3, mask=m, other=0.0) * r
        y = tl.load(dots + o * 3 + 1, mask=m, other=0.0) * r
        z = tl.load(dots + o * 3 + 2, mask=m, other=0.0) * r
        s0 = tl.load(st + a)
        c = tl.load(cn + a)
        occ = tl.zeros([BLOCK], dtype=tl.int32)
        for k in range(0, c):
            e = s0 + k
            ex = x - tl.load(rel + e * 3)
            ey = y - tl.load(rel + e * 3 + 1)
            ez = z - tl.load(rel + e * 3 + 2)
            d2 = ex * ex + ey * ey + ez * ez
            occ = tl.maximum(occ, (d2 <= tl.load(rr + e)).to(tl.int32))
        tl.store(out + a, tl.sum(tl.where(m, 1 - occ, 0), axis=0))
except Exception:  # no triton: dssp_acc uses the eager path
    _free_dots_kernel = None


def _triton_ok():
    return _free_dots_kernel is not None


def _free_dots_triton(radius, start, cnt, rel, rr):
    """Free-dot count per atom: one program per atom, 401 dots as lanes, loop over its CSR neighbours.
    float64, no FMA contraction (enable_fp_fusion=False) so every comparison equals mkdssp's double arithmetic."""
    A = radius.numel()
    out = torch.empty(A, dtype=torch.int32, device=radius.device)
    if A:
        dots = torch.from_numpy(DOTS).to(radius.device).contiguous()
        _free_dots_kernel[(A,)](dots, radius.contiguous(), start.contiguous(), cnt.contiguous(), rel, rr, out,
                                ND=DOTS.shape[0], BLOCK=512, num_warps=4, enable_fp_fusion=False)
    return out.long()


def _free_dots_eager(radius, q, start, cnt, rel, rr, chunk, kchunk):
    """Same test with padded neighbour tensors (CPU / no-triton fallback)."""
    dev = radius.device
    A = radius.numel()
    K = int(cnt.max()) if A else 0
    kk = torch.arange(q.numel(), device=dev) - start[q]
    LOC = torch.zeros(A, max(K, 1), 3, dtype=torch.float64, device=dev)
    RR = torch.full((A, max(K, 1)), -1.0, dtype=torch.float64, device=dev)  # padding never occludes (d2 >= 0)
    LOC[q, kk] = rel
    RR[q, kk] = rr
    dots = torch.from_numpy(DOTS).to(dev)
    free = torch.empty(A, dtype=torch.long, device=dev)
    for s in range(0, A, chunk):
        xx = dots[None] * radius[s:s + chunk, None, None]  # [a,401,3]
        occ = torch.zeros(xx.shape[:2], dtype=torch.bool, device=dev)
        for k0 in range(0, K, kchunk):
            l = LOC[s:s + chunk, None, k0:k0 + kchunk]; r = RR[s:s + chunk, None, k0:k0 + kchunk]
            dx = xx[..., 0:1] - l[..., 0]; d2 = dx * dx
            dy = xx[..., 1:2] - l[..., 1]; d2 = d2 + dy * dy
            dz = xx[..., 2:3] - l[..., 2]; d2 = d2 + dz * dz
            occ |= (r >= d2).any(-1)
        free[s:s + chunk] = DOTS.shape[0] - occ.sum(1)
    return free


@torch.no_grad()
def dssp_acc(items, dev, chunk=1024, kchunk=32):
    """items: list of (bb [n,4,3] f64, sc [m,3] f64, sc_res [m]). Returns per item ACC [n] float64 (unrounded),
    = MResidue::CalculateSurface summed N, CA, C, O, side chain in order."""
    xs, rads, resi, slot, prot = [], [], [], [], []
    offs = []
    for b, (bb, sc, scr) in enumerate(items):
        n = len(bb)
        cnt = np.bincount(scr, minlength=n) if scr.size else np.zeros(n, np.int64)
        st = np.r_[0, np.cumsum(cnt)[:-1]]
        sl = np.arange(scr.size) - st[scr] + 4 if scr.size else np.zeros(0, np.int64)
        xs.append(np.concatenate([bb.reshape(-1, 3), sc])); rads.append(np.r_[np.tile(R_BB, n), np.full(scr.size, R_SIDE)])
        resi.append(np.r_[np.repeat(np.arange(n), 4), scr]); slot.append(np.r_[np.tile(np.arange(4), n), sl])
        prot.append(np.full(4 * n + scr.size, b)); offs.append(n)
    x = torch.from_numpy(np.concatenate(xs)).to(dev)
    rad = torch.from_numpy(np.concatenate(rads)).to(dev)
    pb = torch.from_numpy(np.concatenate(prot)).to(dev)
    resi = torch.from_numpy(np.concatenate(resi)).to(dev); slot = torch.from_numpy(np.concatenate(slot)).to(dev)
    A = x.shape[0]
    import torch_cluster
    cut = 2 * (max(R_BB) + R_WATER) + 0.05
    e = torch_cluster.radius(x.float(), x.float(), cut, pb, pb, max_num_neighbors=512)  # e[0] query, e[1] neighbour
    q, nb = e[0], e[1]
    rel = x[nb] - x[q]  # candidate location = b - a
    d2 = rel[:, 0] * rel[:, 0] + rel[:, 1] * rel[:, 1] + rel[:, 2] * rel[:, 2]
    tst = (rad[q] + R_WATER) + (rad[nb] + R_WATER)
    keep = (d2 < tst * tst) & (d2 > 0.0001)
    q, nb, rel = q[keep], nb[keep], rel[keep]
    order = torch.argsort(q, stable=True)
    q, nb, rel = q[order], nb[order], rel[order]
    rn = rad[nb] + R_WATER
    rr = rn * rn
    cnt = torch.bincount(q, minlength=A)
    start = torch.cumsum(cnt, 0) - cnt
    radius = rad + R_WATER
    global _free_dots_kernel
    free = None
    if dev.type == 'cuda' and _triton_ok():
        try:
            free = _free_dots_triton(radius, start, cnt, rel.contiguous(), rr.contiguous())
        except Exception as exc:  # e.g. a card Triton cannot compile for: use the eager path from now on
            print(f'uz_gpufeat: triton kernel unavailable ({type(exc).__name__}: {exc}); eager fallback', flush=True)
            _free_dots_kernel = None
    if free is None:
        free = _free_dots_eager(radius, q, start, cnt, rel, rr, chunk, kchunk)
    cumw = torch.from_numpy(DOT_CUMW).to(dev)
    area = cumw[free] * radius * radius
    nres = torch.tensor(offs)
    roff = torch.cumsum(nres, 0) - nres
    gres = roff.to(dev)[pb] + resi
    S = int(slot.max()) + 1
    T = torch.zeros(int(nres.sum()), S, dtype=torch.float64, device=dev)
    T[gres, slot] = area
    accv = T[:, 0].clone()
    for k in range(1, S):
        accv = accv + T[:, k]
    accv = accv.cpu().numpy()
    return [accv[o:o + n] for o, n in zip(roff.tolist(), nres.tolist())]


# --------------------------------------------------------------------------------------------- features
def prepare(p):
    """Host-side per-protein inputs for the GPU stage (cheap numpy)."""
    dssp_idx, bio_idx = _residue_sets(p)
    if len(bio_idx) == 0 or len(np.unique(p.chain[bio_idx])) != 1 or len(dssp_idx) == 0:
        return None  # collect_pack keeps single-chain proteins only
    pos = -np.ones(len(p.resname), np.int64); pos[dssp_idx] = np.arange(len(dssp_idx))
    keep = (pos[p.sc_res] >= 0) & ~p.sc_h
    sc, scr = p.sc[keep], pos[p.sc_res[keep]]
    ch = p.chain[dssp_idx]
    cs = np.ones(len(dssp_idx), bool); cs[1:] = ch[1:] != ch[:-1]
    pro = np.array([p.resname[i] == 'PRO' for i in dssp_idx])
    code = ''.join(THREE_TO_ONE.get(p.resname[i], 'X') for i in dssp_idx)
    seq, rid, coord = seq_coord(p, bio_idx)
    cab = p.ca_b[~np.isnan(p.ca_b)]
    plddt = float(np.mean(cab)) if cab.size else float('nan')
    return {'key': p.key, 'bb': p.bb[dssp_idx], 'cs': cs, 'pro': pro, 'sc': sc, 'scr': scr, 'dcode': code,
            'seq': seq, 'residue_id': rid, 'coord': coord, 'plddt': plddt}


_AA_LUT = np.full(256, -1, np.int64)
for _i, _c in enumerate(AA_TYPE):
    _AA_LUT[ord(_c)] = _i
_SS_COL = np.array([1 + SS_TYPE.find(_CODE2CHAR[c]) for c in range(8)])  # code -> column of the 9-vector
_RASA = np.array(RASA_STD, np.float64)


def _dssp_vectors(code, ss, acc):
    """parse_dssp_file: keep residues whose one-letter code is a standard aa; RSA from the integer ACC column."""
    ai = _AA_LUT[np.frombuffer(code.encode('latin-1'), np.uint8)]
    keep = ai >= 0
    k = ai[keep]
    v = np.zeros((k.size, 9), np.float32)
    v[:, 0] = np.minimum(1.0, np.floor(acc[keep] + 0.5) / _RASA[k])
    v[np.arange(k.size), _SS_COL[ss[keep]]] = 1.0
    return ''.join(AA_TYPE[i] for i in k.tolist()), v


@torch.no_grad()
def features(preps, dev, pair_budget=12_000_000):
    """preps: list of prepare() dicts (None entries skipped). Returns {key: feature dict} like collect_pack."""
    preps = [p for p in preps if p is not None]
    order = sorted(range(len(preps)), key=lambda i: len(preps[i]['bb']))
    out = {}
    k = 0
    while k < len(order):
        grp, tot = [], 0
        while k < len(order) and (not grp or (len(grp) + 1) * len(preps[order[k]]['bb']) ** 2 <= pair_budget):
            grp.append(preps[order[k]]); k += 1
        t0 = _tick(dev)
        bbr = dssp_backbone([(g['bb'], g['cs'], g['pro']) for g in grp], dev)
        t1 = _tick(dev)
        accs = dssp_acc([(g['bb'], g['sc'], g['scr']) for g in grp], dev)
        t2 = _tick(dev)
        PROFILE['backbone_s'] += t1 - t0; PROFILE['acc_s'] += t2 - t1; PROFILE['groups'] += 1
        for g, r, acc in zip(grp, bbr, accs):
            ss = assign_ss(len(g['bb']), r)
            dseq, vecs = _dssp_vectors(g['dcode'], ss, acc)
            if dseq != g['seq']:
                import sys
                import os as _os; _uz_f = _os.path.join(_os.environ.get('UNIZYME_HOME', ''), 'features')
                if _uz_f and _os.path.isdir(_uz_f):
                    sys.path.insert(0, _uz_f)
                import get_features as gf
                vecs = gf.align_dssp_to_reference(dseq, vecs, g['seq'])
            dssp = torch.from_numpy(np.ascontiguousarray(vecs, dtype=np.float32))
            out[g['key']] = {'seq': g['seq'], 'residue_id': g['residue_id'], 'coord': torch.from_numpy(g['coord']),
                             'dssp': dssp, 'plddt': g['plddt'],
                             'seq_match': hashlib.md5(g['seq'].encode()).hexdigest() == g['key']}
        PROFILE['host_assign_s'] += _tick(dev) - t2
    return out


PROFILE = {'backbone_s': 0.0, 'acc_s': 0.0, 'host_assign_s': 0.0, 'groups': 0}


def _tick(dev):
    import time
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)
    return time.time()
