use crate::simd;
use crate::tables::{BEM, BP, DFEM, VBP};
use crate::types::{
    Config, Gene, GeneType, TrnaDloop, TrnaLoop, ASTEM2_EXT, BASE_A, BASE_C, BASE_G, BASE_T,
    INACTIVE, MAXPPASDIST, MAXPPINTRONDIST, MAXTAGDIST, MAXTPDIST, MAXTPTSDIST, MAXTRNALEN,
    MAXTSTEM_DIST, MINPPASDIST, MINTAGDIST, MINTPDIST, MINTPTSDIST, MINTRNALEN, MINTSTEM_DIST, NA,
    NC, ND, NH, NTH, TERM_I8, TMPTRAILER, TPWINDOW, VARDIFF, VARMIN,
};

#[derive(Debug, Clone)]
pub struct WindowCandidate {
    pub gene: Gene,
    pub window_start: i64,
    pub comp: bool,
}

#[derive(Debug, Clone, Copy)]
struct TmPreCand {
    apos: usize,
    base_energy: f64,
    var: i32,
    dloop: i32,
}

pub struct ScanScratch {
    pub thit_pos: Vec<u32>,
    pub thit_stem: Vec<i32>,
    pub thit_loop: Vec<i32>,
    pub thit_energy: Vec<f64>,
    pub ahit_pos: Vec<u32>,
    pub ahit_energy: Vec<f64>,
    pub pp_pos: Vec<u32>,
    pub pp_energy: Vec<f64>,
    pub dhit: Vec<TrnaDloop>,
    pub chit_pos: Vec<u32>,
    pub chit_stem: Vec<i32>,
    pub chit_loop: Vec<i32>,
    pub chit_energy: Vec<f64>,
    pub r_cand_pos: Vec<u32>,
    pub r_cand_c: Vec<u8>,
    pub rhit: Vec<TrnaLoop>,
    tm_cands: Vec<TmPreCand>,
}

impl ScanScratch {
    pub fn new() -> Self {
        Self {
            thit_pos: vec![0u32; NTH],
            thit_stem: vec![0i32; NTH],
            thit_loop: vec![0i32; NTH],
            thit_energy: vec![0.0f64; NTH],
            ahit_pos: vec![0u32; NA],
            ahit_energy: vec![0.0f64; NA],
            pp_pos: vec![0u32; NA],
            pp_energy: vec![0.0f64; NA],
            dhit: Vec::with_capacity(ND),
            chit_pos: vec![0u32; NC],
            chit_stem: vec![0i32; NC],
            chit_loop: vec![0i32; NC],
            chit_energy: vec![0.0f64; NC],
            r_cand_pos: vec![0u32; 4096],
            r_cand_c: vec![0u8; 4096],
            rhit: Vec::with_capacity(NH),
            tm_cands: Vec::with_capacity(64),
        }
    }
}

#[inline]
pub fn aatail(seq: &[u8], pos: usize, cfg: &Config) -> (i32, usize) {
    let b0 = seq.get(pos).copied().unwrap_or(5);
    let b1 = seq.get(pos + 1).copied().unwrap_or(5);
    let b2 = seq.get(pos + 2).copied().unwrap_or(5);
    let b3 = seq.get(pos + 3).copied().unwrap_or(5);

    if cfg.aataildiv {
        let mut score = 0i32;
        let mut e = 0usize;
        if b3 == BASE_A {
            score += 1;
            e = 3;
        }
        if b2 == BASE_C {
            score += 1;
            if e == 0 {
                e = 2;
            }
        }
        if b1 == BASE_C {
            score += 1;
            if e == 0 {
                e = 1;
            }
        }
        if score < 2 && b0 == BASE_A {
            score += 1;
        }
        (score, e + 1)
    } else {
        let mut score = 1i32;
        let mut e = 1usize;
        if b1 == BASE_C {
            score += 1;
            e = 2;
            if b2 == BASE_C {
                score += 1;
                e = 3;
                if b3 == BASE_A {
                    score += 1;
                    e = 4;
                }
            }
        }
        (score, e)
    }
}

pub fn vloop_stability(seq: &[u8], sb: usize, var: usize) -> (f64, i32) {
    const A: [u32; 6] = [0, 0, 0x100, 0x400, 0, 0];
    const C: [u32; 6] = [0, 0, 0x400, 0, 0, 0];
    const G: [u32; 6] = [0x100, 0x400, 0, 0x200, 0, 0];
    const T: [u32; 6] = [0x400, 0, 0x200, 0, 0, 0];

    let mut te = [0u32; 6];
    let mut e = 0u32;
    let mut best_pos1 = sb;
    let mut best_pos2 = sb;
    let mut best_vstem = 0i32;

    if var < 5 {
        return (-12.0, 0);
    }
    let sc = sb + 3;
    let mut se = sb + var - 2;
    let sf = se - 2;

    let b = seq[se] as usize;
    te[0] = A[b];
    te[1] = C[b];
    te[2] = G[b];
    te[3] = T[b];
    while se - 1 > sf {
        se -= 1;
        let b = seq[se] as usize;
        te[0] = (te[0] >> 4) | A[b];
        te[1] = (te[1] >> 4) | C[b];
        te[2] = (te[2] >> 4) | G[b];
        te[3] = (te[3] >> 4) | T[b];
    }
    se -= 1;

    while se >= sc {
        let b = seq[se] as usize;
        te[0] = (te[0] >> 4) | A[b];
        te[1] = (te[1] >> 4) | C[b];
        te[2] = (te[2] >> 4) | G[b];
        te[3] = (te[3] >> 4) | T[b];

        if se >= sb + 7 {
            let mut s = se - 5;
            let sd = se - 7;
            let mut m = te[seq[s] as usize];
            while s - 1 > sd {
                s -= 1;
                m = (m >> 4) + te[seq[s] as usize];
            }
            s -= 1;
            loop {
                m = (m >> 4) + te[seq[s] as usize];
                let mut c = m & 0xf;
                if c >= 9 {
                    let mut stem = 3i32;
                    let mut loop_len = (se as isize - s as isize) - 3;
                    let mut sen = se;
                    let mut sn = s + 2;
                    while loop_len >= 6 {
                        let cn = VBP[seq[sen - 1] as usize][seq[sn + 1] as usize];
                        if cn == 0 {
                            break;
                        }
                        c += cn;
                        stem += 1;
                        loop_len -= 2;
                        sen -= 1;
                        sn += 1;
                    }
                    if c > e {
                        e = c;
                        best_pos1 = s;
                        best_pos2 = sen;
                        best_vstem = stem;
                    }
                }
                if s == sb {
                    break;
                }
                s -= 1;
            }
        } else if se >= sb + 5 {
            let mut s_i = se as isize - 5;
            let sd_i = se as isize - 7;
            let sb_i = sb as isize;
            let mut m = te[seq[s_i as usize] as usize];
            while s_i - 1 > sd_i {
                s_i -= 1;
                m = (m >> 4) + te[seq[s_i as usize] as usize];
            }
            s_i -= 1;
            while s_i >= sb_i {
                let s = s_i as usize;
                m = (m >> 4) + te[seq[s] as usize];
                let mut c = m & 0xf;
                if c >= 9 {
                    let mut stem = 3i32;
                    let mut loop_len = (se as isize - s as isize) - 3;
                    let mut sen = se;
                    let mut sn = s + 2;
                    while loop_len >= 6 {
                        let cn = VBP[seq[sen - 1] as usize][seq[sn + 1] as usize];
                        if cn == 0 {
                            break;
                        }
                        c += cn;
                        stem += 1;
                        loop_len -= 2;
                        sen -= 1;
                        sn += 1;
                    }
                    if c > e {
                        e = c;
                        best_pos1 = s;
                        best_pos2 = sen;
                        best_vstem = stem;
                    }
                }
                s_i -= 1;
            }
        }
        if se == sc {
            break;
        }
        se -= 1;
    }

    if e > 0 {
        let varbp = (((best_pos1 - sb) as i32) << 10) + (((best_pos2 - sb) as i32) << 5) + best_vstem;
        ((3 * (best_vstem - 4)) as f64, varbp)
    } else {
        (-12.0, 0)
    }
}

pub fn find_tag_upstream_hairpin(seq: &[u8], se_init: usize) -> f64 {
    const A: [u32; 6] = [0, 0, 0, 0x10000, 0, 0];
    const C: [u32; 6] = [0, 0, 0x10000, 0, 0, 0];
    const G: [u32; 6] = [0, 0x10000, 0, 0x10000, 0, 0];
    const T: [u32; 6] = [0x10000, 0, 0x10000, 0, 0, 0];

    if se_init < 55 {
        return 0.0;
    }
    let mut t = [0u32; 6];
    let mut mx = 0u32;
    let mut se = se_init;
    let sf = se - 4;
    let sb = se - 20;

    let b = seq[se] as usize;
    t[0] = A[b];
    t[1] = C[b];
    t[2] = G[b];
    t[3] = T[b];
    while se - 1 > sf {
        se -= 1;
        let b = seq[se] as usize;
        t[0] = (t[0] >> 4) | A[b];
        t[1] = (t[1] >> 4) | C[b];
        t[2] = (t[2] >> 4) | G[b];
        t[3] = (t[3] >> 4) | T[b];
    }
    se -= 1;

    let mut sh = se - 4;
    let mut sd = se - 30;
    while se > sb {
        let b = seq[se] as usize;
        t[0] = (t[0] >> 4) | A[b];
        t[1] = (t[1] >> 4) | C[b];
        t[2] = (t[2] >> 4) | G[b];
        t[3] = (t[3] >> 4) | T[b];
        let mut s = sh;
        let mut m = t[seq[s] as usize];
        while s - 1 > sd {
            s -= 1;
            m = (m >> 4) + t[seq[s] as usize];
            let c = m & 0xf;
            if c > mx {
                mx = c;
                if mx == 5 {
                    return 15.0;
                }
            }
        }
        sd -= 1;
        sh -= 1;
        se -= 1;
    }
    0.0
}

pub fn find_taghairpin(seq: &[u8], center: usize) -> f64 {
    const A: [u32; 6] = [0, 0, 0, 1, 0, 0];
    const C: [u32; 6] = [0, 0, 1, 0, 0, 0];
    const G: [u32; 6] = [0, 1, 0, 1, 0, 0];
    const T: [u32; 6] = [1, 0, 1, 0, 0, 0];

    if center < 20 || center + 20 >= seq.len() {
        return 0.0;
    }
    let mut t = [0u32; 6];
    let mut mx = 0u32;
    let mut sb = center - 20;
    let se_init = center - 13;
    let sf = center - 4;

    let b = seq[sb] as usize;
    t[0] = A[b];
    t[1] = C[b];
    t[2] = G[b];
    t[3] = T[b];
    sb += 1;
    while sb < se_init {
        let b = seq[sb] as usize;
        t[0] = (t[0] << 4) | A[b];
        t[1] = (t[1] << 4) | C[b];
        t[2] = (t[2] << 4) | G[b];
        t[3] = (t[3] << 4) | T[b];
        sb += 1;
    }
    while sb < sf {
        let b = seq[sb] as usize;
        t[0] = (t[0] << 4) | A[b];
        t[1] = (t[1] << 4) | C[b];
        t[2] = (t[2] << 4) | G[b];
        t[3] = (t[3] << 4) | T[b];
        sb += 1;

        let mut s = center + 20;
        let se = center + 2;
        let mut m = t[seq[s] as usize];
        s -= 1;
        while s > se {
            m = (m >> 4) + t[seq[s] as usize];
            s -= 1;
            let c = m & 0xf;
            if c > mx {
                mx = c;
            }
        }
        let mut i = 7i32 - mx as i32;
        while i > 0 {
            i -= 1;
            m >>= 4;
            let c = m & 0xf;
            if c > mx {
                mx = c;
            }
        }
    }
    (mx << 1) as f64
}

fn find_resume_seq(
    seq: &[u8],
    start: usize,
    ls: usize,
    cfg: &Config,
    scratch: &mut ScanScratch,
) {
    const NPS: [u8; 105] = [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1,
        1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1,
        1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ];
    const SCORE: [f64; 4] = [36.0, 66.0, 62.0, 72.0];
    const A_PEN: [u32; 6] = [0, 1, 1, 1, 1, 1];
    const V_PEN: [u32; 6] = [0, 0, 0, 1, 1, 1];
    const M_PEN: [u32; 6] = [0, 0, 1, 1, 1, 1];

    scratch.rhit.clear();
    let end_excl = start + ls;
    let thresh = cfg.tmrthresh as u32;

    if scratch.r_cand_pos.len() < ls {
        scratch.r_cand_pos.resize(ls, 0);
        scratch.r_cand_c.resize(ls, 0);
    }

    let ncand = simd::find_resume_candidates(
        seq,
        start,
        end_excl,
        thresh as u8,
        &mut scratch.r_cand_pos,
        &mut scratch.r_cand_c,
    );

    if cfg.tmstrict {
        for idx in 0..ncand {
            let p = scratch.r_cand_pos[idx] as usize;
            let s = p + 1;
            let mut c = scratch.r_cand_c[idx] as u32;
            let pen = V_PEN[seq[s + 1] as usize]
                + V_PEN[seq[s + 2] as usize]
                + M_PEN[seq[s + 5] as usize]
                + A_PEN[seq[s + 8] as usize];
            if c < pen || c - pen < thresh {
                continue;
            }
            c -= pen;
            if scratch.rhit.len() >= NH {
                eprintln!("Too many resume sequence hits");
                return;
            }
            let st = s - 2;
            let mut si = st;
            let sb = st + MINTAGDIST + 2;
            let sf = st + MAXTAGDIST;
            let mut found = false;
            while si < sf {
                let b0 = seq[si];
                si += 1;
                if b0 != BASE_T {
                    si += 1;
                } else {
                    let b1 = seq[si];
                    if b1 == BASE_A {
                        si += 1;
                        if (seq[si] & 5) == 0 {
                            found = true;
                            break;
                        }
                    } else if b1 == BASE_G {
                        si += 1;
                        if seq[si] == BASE_A {
                            found = true;
                            break;
                        }
                    } else {
                        si += 1;
                    }
                }
                si += 1;
            }
            if !found || si < sb {
                continue;
            }
            let mut al = 0.0f64;
            let mut aa = [0usize; 3];
            let mut j = -11isize;
            for k in 0..3 {
                let mut a = seq[(si as isize + j) as usize] as usize;
                j += 1;
                a = (a << 2) | (seq[(si as isize + j) as usize] as usize);
                j += 1;
                if a == 9 {
                    al = (11 + 2 * ((j + 9) / 3)) as f64;
                }
                a = (a << 2) | (seq[(si as isize + j) as usize] as usize);
                j += 1;
                aa[k] = a;
            }
            let e = ((NPS[aa[1]] as usize) << 1) | (NPS[aa[2]] as usize);
            let energy = ((c << 2) as f64)
                + SCORE[e]
                + al
                + find_taghairpin(seq, si)
                + find_tag_upstream_hairpin(seq, st - 10);
            scratch.rhit.push(TrnaLoop {
                pos: st,
                stem: (si - st) as i32,
                loop_len: 0,
                energy,
            });
        }
    } else {
        for idx in 0..ncand {
            let p = scratch.r_cand_pos[idx] as usize;
            let s = p + 1;
            let c = scratch.r_cand_c[idx] as u32;
            if scratch.rhit.len() >= NH {
                eprintln!("Too many resume sequence hits");
                return;
            }
            let st = s - 2;
            let mut si = st + MINTAGDIST;
            let sf = st + MAXTAGDIST;
            let mut found = false;
            while si < sf {
                let b0 = seq[si];
                si += 1;
                if b0 != BASE_T {
                    si += 1;
                } else {
                    let b1 = seq[si];
                    if b1 == BASE_A {
                        si += 1;
                        if (seq[si] & 5) == 0 {
                            found = true;
                            break;
                        }
                    } else if b1 == BASE_G {
                        si += 1;
                        if seq[si] == BASE_A {
                            found = true;
                            break;
                        }
                    } else {
                        si += 1;
                    }
                }
                si += 1;
            }
            if !found {
                continue;
            }
            let idx1 = ((seq[si - 8] as usize) << 4)
                | ((seq[si - 7] as usize) << 2)
                | (seq[si - 6] as usize);
            let idx2 = ((seq[si - 5] as usize) << 4)
                | ((seq[si - 4] as usize) << 2)
                | (seq[si - 3] as usize);
            let e = ((NPS[idx1] as usize) << 1) | (NPS[idx2] as usize);
            let energy = 46.0 + ((c << 2) as f64) + SCORE[e];
            scratch.rhit.push(TrnaLoop {
                pos: st,
                stem: (si - st) as i32,
                loop_len: 0,
                energy,
            });
        }
    }
}

fn copy_seq_bases(seq: &[u8], start: usize, n: usize) -> Vec<i8> {
    let mut out = Vec::with_capacity(n + 1);
    for i in 0..n {
        out.push(seq[start + i] as i8);
    }
    out.push(TERM_I8);
    out
}

fn remove_intron_bases(seq: &[u8], start: usize, nbase: usize, intron: usize, nintron: usize) -> Vec<i8> {
    let mut out = Vec::with_capacity(nbase + 1);
    for i in 0..intron {
        out.push(seq[start + i] as i8);
    }
    let rem = nbase - intron;
    for i in 0..rem {
        out.push(seq[start + intron + nintron + i] as i8);
    }
    out.push(TERM_I8);
    out
}

const MAX_TMRNA_RESUME_ENERGY: f64 = 167.0; // exact max is 166.0 (48+72+15+16+15)
const MAX_TMRNA_APOS_AND_RESUME: f64 = 240.0; // exact max is 239.0 (14+21+24+14+166)

#[inline]
fn compute_tmrna_tenergy(seq: &[u8], tpos: usize, tstem: i32, tarm: usize, the: f64) -> f64 {
    const A: [f64; 6] = [6.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    const AR: [f64; 6] = [10.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    const CR: [f64; 6] = [0.0, 10.0, 0.0, 0.0, 0.0, 0.0];
    const G: [f64; 6] = [0.0, 0.0, 6.0, 0.0, 0.0, 0.0];
    const K: [f64; 6] = [0.0, 0.0, 6.0, 6.0, 0.0, 0.0];
    const TR: [f64; 6] = [0.0, 0.0, 0.0, 10.0, 0.0, 0.0];
    let s = tpos + tarm + 4;
    let v = tpos + tstem as usize - 10;
    let mut energy = K[seq[v] as usize] + G[seq[v + 1] as usize] + A[seq[v + 2] as usize];
    let e2 = K[seq[v + 1] as usize] + G[seq[v + 2] as usize] + A[seq[v + 3] as usize];
    if e2 > energy {
        energy = e2;
    }
    if energy < 18.0 {
        energy = 0.0;
    }
    TR[seq[s] as usize]
        + CR[seq[s + 1] as usize]
        + CR[seq[s + 2] as usize]
        + AR[seq[s + 3] as usize]
        + energy
        + 1.59 * the
}

fn tmopt(
    seq: &[u8],
    th: TrnaLoop,
    tarm: usize,
    tenergy: f64,
    nah: usize,
    window_start: i64,
    comp: bool,
    cfg: &Config,
    scratch: &mut ScanScratch,
    out: &mut Vec<WindowCandidate>,
) {
    if tenergy + MAX_TMRNA_APOS_AND_RESUME <= cfg.tmrnathresh {
        return;
    }
    const GTEMPLATE: [u32; 6] = [0x00, 0x00, 0x11, 0x00, 0x00, 0x00];
    const GA: [f64; 6] = [0.0, 0.0, 7.0, 0.0, 0.0, 0.0];

    let tpos = th.pos;
    let athresh = cfg.tmathresh;
    let cthresh = cfg.tmcthresh;
    let cathresh = cfg.tmcathresh;
    let min_base_needed = cfg.tmrnathresh - tenergy - MAX_TMRNA_RESUME_ENERGY;

    let apos_min = tpos.saturating_sub(MAXTPTSDIST + MAXTPDIST);
    let apos_max = tpos.saturating_sub(MINTPTSDIST + MINTPDIST);

    scratch.tm_cands.clear();
    for na in 0..nah {
        let aenergy = scratch.ahit_energy[na];
        if aenergy < athresh {
            continue;
        }
        let apos = scratch.ahit_pos[na] as usize;
        if apos < apos_min {
            continue;
        }
        if apos > apos_max {
            break;
        }
        let ga_e = GA[seq[apos + 1] as usize] + GA[seq[apos + 2] as usize];
        // Max possible c_energy + edgg = 24.0 + 14.0 = 38.0
        if ga_e + aenergy + 38.0 <= min_base_needed {
            continue;
        }
        let sa = apos + 7;
        let min_c = cthresh.max(cathresh - aenergy).max(min_base_needed - ga_e - aenergy - 14.0) - 1e-9;
        let Some((c_energy, cur_var, cur_dloop)) = simd::eval_tmrna_cstem(seq, sa, tpos, min_c)
        else {
            continue;
        };
        if c_energy < cthresh {
            continue;
        }
        let mut tot_ca = c_energy + aenergy;
        if tot_ca < cathresh {
            continue;
        }
        let mut rbits = GTEMPLATE[seq[sa + 3] as usize];
        for sb in (sa + 4)..(sa + 7) {
            rbits = (rbits >> 4) + GTEMPLATE[seq[sb] as usize];
            if (rbits & 3) == 2 {
                tot_ca += 14.0;
                break;
            }
        }
        let base_energy = ga_e + tot_ca;
        if base_energy <= min_base_needed {
            continue;
        }
        scratch.tm_cands.push(TmPreCand {
            apos,
            base_energy,
            var: cur_var,
            dloop: cur_dloop,
        });
    }

    if scratch.tm_cands.is_empty() {
        return;
    }

    find_resume_seq(seq, tpos - MAXTPTSDIST, TPWINDOW, cfg, scratch);

    let mut flag = false;
    let mut best_energy = cfg.tmrnathresh;
    let mut best = Gene {
        astem1: 7,
        astem2: 7,
        aatail: 1,
        spacer1: 0,
        spacer2: 0,
        dstem: 0,
        dloop: 13,
        cstem: 8,
        cloop: 0,
        intron: 28,
        nintron: 0,
        anticodon: 0,
        var: 3,
        varbp: 0,
        tstem: 5,
        tloop: 7,
        genetype: GeneType::TmRna,
        energy: best_energy,
        ..Gene::default()
    };
    let mut best_ps = 0usize;

    for nr in 0..scratch.rhit.len() {
        let r = scratch.rhit[nr];
        let ps = r.pos;
        let mut penergy = tenergy + r.energy - 0.001 * ((tpos as isize - ps as isize) as f64);
        if r.stem < 24 {
            penergy -= 15.0;
        }
        for ci in 0..scratch.tm_cands.len() {
            let cand = scratch.tm_cands[ci];
            if cand.apos + MAXTPDIST < ps {
                continue;
            }
            if cand.apos + MINTPDIST > ps {
                break;
            }
            let total_e = penergy + cand.base_energy;
            if total_e > best_energy {
                flag = true;
                best_energy = total_e;
                best_ps = cand.apos;
                best.energy = total_e;
                best.tstem = th.stem;
                best.tloop = th.loop_len;
                best.var = cand.var;
                best.dloop = cand.dloop;
                best.tps = (ps as isize - cand.apos as isize) as i32;
                best.tpe = best.tps + r.stem;
                let ibase = (tpos as isize - cand.apos as isize) as i32;
                best.nintron = ibase - best.var - 2 * best.cstem - best.dloop - best.astem1;
                best.nbase = (ibase + tarm as i32 + best.astem2 - best.nintron) as usize;
            }
        }
    }

    if flag {
        best.start = best_ps as i64;
        let tail_pos = best_ps + best.nbase + best.nintron as usize;
        let (_as_score, aext) = aatail(seq, tail_pos, cfg);
        let nbasefext = best.nbase + ASTEM2_EXT;
        best.nbase += aext;
        best.intron = best.astem1 + best.dloop + best.cstem;
        best.asst = 0;
        best.eseq = copy_seq_bases(seq, best_ps, nbasefext + best.nintron as usize);
        let pseq = remove_intron_bases(
            seq,
            best_ps,
            nbasefext,
            best.intron as usize,
            best.nintron as usize,
        );
        let mut gseq = Vec::with_capacity(best.nbase + 1);
        gseq.extend_from_slice(&pseq[..best.nbase]);
        gseq.push(TERM_I8);
        best.seq = gseq;
        best.aatail = aext as i32;
        out.push(WindowCandidate {
            gene: best,
            window_start,
            comp,
        });
    }
}

fn tmopt_perm(
    seq: &[u8],
    th: TrnaLoop,
    _tarm: usize,
    tenergy: f64,
    nppah: usize,
    window_start: i64,
    comp: bool,
    cfg: &Config,
    scratch: &mut ScanScratch,
    out: &mut Vec<WindowCandidate>,
) {
    if nppah == 0 || tenergy + MAX_TMRNA_APOS_AND_RESUME <= cfg.tmrnathresh {
        return;
    }
    const GTEMPLATE: [u32; 6] = [0x00, 0x00, 0x11, 0x00, 0x00, 0x00];
    const GA: [f64; 6] = [0.0, 0.0, 7.0, 0.0, 0.0, 0.0];

    let tpos = th.pos;
    let mut flag = false;
    let mut best_energy = cfg.tmrnathresh;
    let athresh = cfg.tmathresh;
    let cthresh = cfg.tmcthresh;
    let cathresh = cfg.tmcathresh;

    let mut best = Gene {
        astem1: 7,
        astem2: 7,
        aatail: 1,
        spacer1: 0,
        spacer2: 0,
        dstem: 0,
        dloop: 13,
        cstem: 8,
        cloop: 0,
        intron: 28,
        nintron: 0,
        anticodon: 0,
        var: 3,
        varbp: 0,
        tstem: 5,
        tloop: 7,
        genetype: GeneType::TmRna,
        energy: best_energy,
        ..Gene::default()
    };
    let mut best_ps = 0usize;

    for na in 0..nppah {
        let aenergy = scratch.pp_energy[na];
        if aenergy < athresh {
            continue;
        }
        let apos = scratch.pp_pos[na] as usize;
        if apos < tpos + MINTSTEM_DIST {
            continue;
        }
        if apos > tpos + MAXTSTEM_DIST + MAXPPINTRONDIST {
            break;
        }
        let ga_e = GA[seq[apos + 1] as usize] + GA[seq[apos + 2] as usize];
        let min_penergy = best_energy - MAX_TMRNA_RESUME_ENERGY;
        if tenergy + ga_e + aenergy + 38.0 <= min_penergy {
            continue;
        }
        let sa = apos + 7;
        let min_c = cthresh
            .max(cathresh - aenergy)
            .max(min_penergy - tenergy - ga_e - aenergy - 14.0)
            - 1e-9;
        let Some((c_energy, cur_var, cur_dloop)) = simd::eval_tmrna_cstem(seq, sa, tpos, min_c)
        else {
            continue;
        };
        if c_energy < cthresh {
            continue;
        }
        let mut tot_ca = c_energy + aenergy;
        if tot_ca < cathresh {
            continue;
        }
        let mut rbits = GTEMPLATE[seq[sa + 3] as usize];
        for sb in (sa + 4)..(sa + 7) {
            rbits = (rbits >> 4) + GTEMPLATE[seq[sb] as usize];
            if (rbits & 3) == 2 {
                tot_ca += 14.0;
                break;
            }
        }
        let penergy = tenergy + ga_e + tot_ca;
        if penergy <= min_penergy {
            continue;
        }
        find_resume_seq(seq, apos + MINTPDIST, TPWINDOW, cfg, scratch);
        for nr in 0..scratch.rhit.len() {
            let r = scratch.rhit[nr];
            let ps = r.pos;
            let mut total_e = penergy + r.energy;
            if r.stem < 24 {
                total_e -= 15.0;
            }
            if total_e > best_energy {
                flag = true;
                best_energy = total_e;
                best.energy = total_e;
                best.tstem = th.stem;
                best.tloop = th.loop_len;
                best.var = cur_var;
                best.dloop = cur_dloop;
                let t_ps = tpos - (cur_var as usize) - (best.cstem as usize);
                best_ps = t_ps;
                best.asst = ((apos as isize - tpos as isize) + cur_var as isize + best.cstem as isize) as i32;
                best.tps = (ps as isize - t_ps as isize) as i32;
                best.tpe = best.tps + r.stem;
            }
        }
    }

    if flag {
        best.start = (best_ps as i64) - 54;
        best.intron = best.cstem + best.var + 2 * best.tstem + best.tloop + best.astem2;
        let (_as_score, aext) = aatail(seq, best_ps + best.intron as usize, cfg);
        best.aatail = aext as i32;
        best.eseq = copy_seq_bases(seq, best_ps - 54, (best.tpe as usize) + 1 + TMPTRAILER);
        let nbase_part = (best.astem1 + best.dloop + best.cstem) as usize;
        let second_len = best.intron as usize + ASTEM2_EXT;
        let mut gseq = Vec::with_capacity(nbase_part + second_len + 1);
        for i in 0..nbase_part {
            gseq.push(seq[best_ps + best.asst as usize + i] as i8);
        }
        for i in 0..second_len {
            gseq.push(seq[best_ps + i] as i8);
        }
        gseq.push(TERM_I8);
        best.seq = gseq;
        best.intron += aext as i32;
        best.nbase = nbase_part + best.intron as usize;
        best.nintron = best.tpe - (best.nbase as i32) + 1 + TMPTRAILER as i32;
        best.intron += 54;
        best.tps += 54;
        best.tpe += 54;
        best.asst += 54;
        out.push(WindowCandidate {
            gene: best,
            window_start,
            comp,
        });
    }
}

fn emit_trna_gene(
    seq: &[u8],
    mut te: Gene,
    mut te_ps: usize,
    window_start: i64,
    comp: bool,
    cfg: &Config,
    out: &mut Vec<WindowCandidate>,
) {
    te.nbase = (te.astem1
        + te.spacer1
        + te.spacer2
        + 2 * te.dstem
        + te.dloop
        + 2 * te.cstem
        + te.cloop
        + te.var
        + 2 * te.tstem
        + te.tloop
        + te.astem2) as usize;
    let s = te_ps + te.nbase + te.nintron as usize;
    let (as_score, mut aext) = aatail(seq, s, cfg);
    if cfg.extastem && te.astem1 == 7 && te_ps > 0 && BP[seq[te_ps - 1] as usize][seq[s] as usize] != 0 {
        let (as8, aext8) = aatail(seq, s + 1, cfg);
        if as8 >= as_score {
            te_ps -= 1;
            te.nbase += 2;
            te.anticodon += 1;
            if te.nintron > 0 {
                te.intron += 1;
            }
            te.astem1 = 8;
            te.astem2 = 8;
            aext = aext8;
        }
    }
    let nbasefext = te.nbase + ASTEM2_EXT;
    te.nbase += aext;
    te.start = te_ps as i64;
    if te.nintron == 0 {
        te.seq = copy_seq_bases(seq, te_ps, nbasefext);
        te.eseq.clear();
        te.eseq.push(TERM_I8);
    } else {
        te.eseq = copy_seq_bases(seq, te_ps, nbasefext + te.nintron as usize);
        te.seq = remove_intron_bases(
            seq,
            te_ps,
            nbasefext,
            te.intron as usize,
            te.nintron as usize,
        );
    }
    te.aatail = aext as i32;
    out.push(WindowCandidate {
        gene: te,
        window_start,
        comp,
    });
}

pub fn scan_window_strand(
    seq: &[u8],
    lseq: usize,
    loffset: usize,
    roffset: usize,
    window_start: i64,
    comp: bool,
    cfg: &Config,
    scratch: &mut ScanScratch,
    out: &mut Vec<WindowCandidate>,
) {
    if cfg.mtrna {
        crate::mt_scanner::find_mt_trna(seq, lseq, loffset, roffset, window_start, comp, cfg, out);
        if !cfg.tmrna {
            return;
        }
    }

    const TT: [u32; 6] = [0x00, 0x00, 0x00, 0x11, 0x00, 0x00];
    const GG: [u32; 6] = [0x00, 0x00, 0x11, 0x00, 0x00, 0x00];
    const YIC: [usize; 9] = [1, 0, 0, 0, 0, 0, 0, 0, 0];
    const TIC: [usize; 9] = [1, 1, 0, 0, 0, 0, 0, 0, 0];
    const A1IC: [usize; 9] = [1, 1, 1, 0, 0, 0, 0, 0, 0];
    const A2IC: [usize; 9] = [1, 1, 1, 1, 0, 0, 0, 0, 0];
    const A3IC: [usize; 9] = [1, 1, 1, 1, 1, 0, 0, 0, 0];
    const RIC: [usize; 9] = [1, 1, 1, 1, 1, 1, 0, 0, 0];
    const GOFFB: [usize; 13] = [0, 0, 0, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2];
    const GOFFE: [usize; 13] = [0, 0, 0, 0, 2, 3, 4, 4, 5, 6, 6, 6, 6];
    const ILW: f64 = 0.002;
    const G: [f64; 6] = [0.0, 0.0, 6.0, 0.0, 0.0, 0.0];
    const T: [f64; 6] = [0.0, 0.0, 0.0, 7.0, 0.0, 0.0];
    const Y: [f64; 6] = [0.0, 3.0, 0.0, 3.0, 0.0, 0.0];
    const R: [f64; 6] = [2.0, 0.0, 2.0, 0.0, 0.0, 0.0];
    const YP: [f64; 6] = [0.0, 3.0, 0.0, 3.0, 0.0, 0.0];
    const RP: [f64; 6] = [2.0, 0.0, 2.0, 0.0, 0.0, 0.0];
    const RI: [f64; 6] = [0.1, 0.0, 0.05, 0.0, 0.0, 0.0];
    const GI: [f64; 6] = [0.0, 0.0, 0.1, 0.0, 0.0, 0.0];
    const YI: [f64; 6] = [0.0, 0.1, 0.0, 0.1, 0.0, 0.0];
    const AI: [f64; 6] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    const GC: [f64; 6] = [0.0, 1.5, 6.0, 0.0, 0.0, 0.0];
    const G3: [f64; 6] = [0.0, 6.0, 12.0, 12.0, 0.0, 0.0];
    const DR: [f64; 6] = [6.0, 0.0, 6.0, 0.0, 0.0, 0.0];
    const RH: [f64; 6] = [3.0, 0.0, 3.0, 0.0, 0.0, 0.0];
    const AGT: [f64; 6] = [6.0, 0.0, 6.0, 6.0, 0.0, 0.0];
    const DT: [f64; 6] = [0.0, 0.0, 0.0, 6.0, 0.0, 0.0];

    let ethresh = cfg.trnathresh;
    let tmmindist = MINTPTSDIST + MINTPDIST;
    let tmmaxdist = MAXTPTSDIST + MAXTPDIST;
    let tmindist = MINTRNALEN + cfg.minintronlen as usize - MAXTSTEM_DIST;
    let tmaxdist = MAXTRNALEN + cfg.maxintronlen as usize - MINTSTEM_DIST;

    let (mindist, maxdist) = if cfg.trna {
        if cfg.tmrna {
            (tmindist.min(tmmindist), tmaxdist.max(tmmaxdist))
        } else {
            (tmindist, tmaxdist)
        }
    } else {
        (tmmindist, tmmaxdist)
    };

    let tarmthresh = cfg.ttarmthresh as i32 as f64;
    let tdarmthresh = cfg.tdarmthresh;
    let tmstrict = cfg.tmstrict;
    let sp2min = cfg.sp2min as usize;
    let sp2max = cfg.sp2max as usize;
    let sp1max = cfg.sp1max as usize;

    // Exact mathematical lower bound on 7-bp scan_sum for energy >= tmathresh:
    // max ABEM/PAIR_W ratio is 3.0 / 2 = 1.5.
    let tm_scan_thresh = (cfg.tascanthresh as u8)
        .max((((cfg.tmathresh - 1e-9) / 1.5).ceil() as i32).clamp(0, 14) as u8);

    let nth_raw = simd::find_tstems(
        seq,
        lseq,
        loffset,
        roffset,
        cfg.tmrna,
        cfg.ttscanthresh as u8,
        cfg.ttarmthresh,
        &mut scratch.thit_pos,
        &mut scratch.thit_stem,
        &mut scratch.thit_loop,
        &mut scratch.thit_energy,
    );
    let nth = if nth_raw > NTH {
        eprintln!("Too many tstem hits");
        NTH
    } else {
        nth_raw
    };

    let mut t = Gene::default();

    for nt in 0..nth {
        let tpos = scratch.thit_pos[nt] as usize;
        let tstem = scratch.thit_stem[nt];
        let tloop = scratch.thit_loop[nt];
        let mut the = scratch.thit_energy[nt];
        let th = TrnaLoop {
            pos: tpos,
            stem: tstem,
            loop_len: tloop,
            energy: the,
        };
        t.tloop = tloop;
        t.tstem = tstem;
        let tfold = seq[tpos - 1] as usize;
        let tloopfold = seq[tpos + tstem as usize + 1];
        let tarm = (2 * tstem + tloop) as usize;
        let tend = tpos + tarm;
        let tmv = tpos - VARMIN;
        let mut flag = false;
        let mut te = Gene::default();
        te.energy = ethresh;
        let mut te_ps = 0usize;

        let astem3 = &seq[tend..tend + 7];

        let (nah, trna_start_idx) = if cfg.tmrna {
            let thet = the
                - G[seq[tpos + tstem as usize] as usize]
                - G[seq[tpos + tstem as usize + 1] as usize];

            let tm_the_for_tmopt = if tmstrict { thet } else { the };
            let tenergy_tmopt = compute_tmrna_tenergy(seq, tpos, tstem, tarm, tm_the_for_tmopt);
            let tenergy_perm = if tmstrict && thet != the {
                compute_tmrna_tenergy(seq, tpos, tstem, tarm, the)
            } else {
                tenergy_tmopt
            };

            let need_tmopt = (!tmstrict || thet >= tarmthresh)
                && (tenergy_tmopt + MAX_TMRNA_APOS_AND_RESUME > cfg.tmrnathresh);
            let need_trna = cfg.trna && thet >= tarmthresh;
            let need_perm = tenergy_perm + MAX_TMRNA_APOS_AND_RESUME > cfg.tmrnathresh;

            let (nah, trna_idx) = if !need_tmopt && !need_trna {
                (0usize, 0usize)
            } else if need_tmopt && !need_trna {
                let raw = simd::find_astem5(
                    seq,
                    tpos - tmmaxdist,
                    tpos - tmmindist,
                    astem3,
                    tm_scan_thresh,
                    cfg.tmathresh,
                    &mut scratch.ahit_pos,
                    &mut scratch.ahit_energy,
                );
                let n = if raw > NA {
                    eprintln!("Too many astem5 hits");
                    NA
                } else {
                    raw
                };
                (n, n)
            } else if !need_tmopt && need_trna {
                let raw = simd::find_astem5(
                    seq,
                    tpos - tmaxdist,
                    tpos - tmindist,
                    astem3,
                    cfg.tascanthresh as u8,
                    cfg.tastemthresh,
                    &mut scratch.ahit_pos,
                    &mut scratch.ahit_energy,
                );
                let n = if raw > NA {
                    eprintln!("Too many astem5 hits");
                    NA
                } else {
                    raw
                };
                (n, 0)
            } else if tmmaxdist > tmaxdist {
                let raw1 = simd::find_astem5(
                    seq,
                    tpos - tmmaxdist,
                    tpos - tmaxdist - 1,
                    astem3,
                    tm_scan_thresh,
                    cfg.tmathresh,
                    &mut scratch.ahit_pos,
                    &mut scratch.ahit_energy,
                );
                let n1 = if raw1 > NA {
                    eprintln!("Too many astem5 hits");
                    NA
                } else {
                    raw1
                };
                let rem = NA - n1;
                let n2 = if rem > 0 {
                    let raw2 = simd::find_astem5(
                        seq,
                        tpos - tmaxdist,
                        tpos - tmindist,
                        astem3,
                        cfg.tascanthresh as u8,
                        cfg.tastemthresh,
                        &mut scratch.ahit_pos[n1..],
                        &mut scratch.ahit_energy[n1..],
                    );
                    if raw2 > rem {
                        eprintln!("Too many astem5 hits");
                        rem
                    } else {
                        raw2
                    }
                } else {
                    0
                };
                (n1 + n2, n1)
            } else {
                let raw = simd::find_astem5(
                    seq,
                    tpos - maxdist,
                    tpos - mindist,
                    astem3,
                    cfg.tascanthresh as u8,
                    cfg.tastemthresh,
                    &mut scratch.ahit_pos,
                    &mut scratch.ahit_energy,
                );
                let n = if raw > NA {
                    eprintln!("Too many astem5 hits");
                    NA
                } else {
                    raw
                };
                (n, 0)
            };

            if need_tmopt {
                tmopt(seq, th, tarm, tenergy_tmopt, nah, window_start, comp, cfg, scratch, out);
            }

            if need_perm {
                let pp_cap = NA.saturating_sub(nah);
                let nppah = if pp_cap > 0 {
                    let raw = simd::find_astem5(
                        seq,
                        tpos + MINPPASDIST,
                        tpos + MAXPPASDIST,
                        astem3,
                        tm_scan_thresh,
                        cfg.tmathresh,
                        &mut scratch.pp_pos[..pp_cap],
                        &mut scratch.pp_energy[..pp_cap],
                    );
                    if raw > pp_cap {
                        eprintln!("Too many astem5 hits");
                        pp_cap
                    } else {
                        raw
                    }
                } else {
                    0
                };
                tmopt_perm(seq, th, tarm, tenergy_perm, nppah, window_start, comp, cfg, scratch, out);
            }

            if thet < tarmthresh {
                continue;
            }
            the = thet;
            (nah, trna_idx)
        } else {
            let raw = simd::find_astem5(
                seq,
                tpos - tmaxdist,
                tpos - tmindist,
                astem3,
                cfg.tascanthresh as u8,
                cfg.tastemthresh,
                &mut scratch.ahit_pos,
                &mut scratch.ahit_energy,
            );
            let n = if raw > NA {
                eprintln!("Too many astem5 hits");
                NA
            } else {
                raw
            };
            (n, 0)
        };

        if !cfg.trna {
            continue;
        }

        let d_bonus_max = if tloopfold == BASE_G { 10.0 } else { 0.0 };
        let mut ige = [0u32; 7];

        for na in trna_start_idx..nah {
            let apos = scratch.ahit_pos[na] as usize;
            if apos + tmaxdist < tpos {
                continue;
            }
            if apos + tmindist > tpos {
                break;
            }
            let he = the + scratch.ahit_energy[na];
            // Exact lower bound: any dhit below min_d_thresh can never pass denergy >= te.energy - 49.0.
            let min_d_thresh = tdarmthresh.max(te.energy - 49.0 - he - d_bonus_max);

            // Find D-stems
            scratch.dhit.clear();
            let mut sc = apos + 8;
            let mut energyf = DFEM[seq[sc + 5] as usize][tfold];
            let sl_d = sc + sp1max;
            'dloop_outer: while sc < sl_d {
                let s_m2 = seq[sc - 2] as usize;
                let s_m1 = seq[sc - 1] as usize;
                let s_0 = seq[sc] as usize;
                let energy2 = DT[s_m2] + RH[s_m1] + GC[s_0] + DFEM[s_m2][seq[sc + 4] as usize];
                let energyf6 = DFEM[seq[sc + 6] as usize][tfold];

                // Max possible score for dstem=3/4 is energy2 + 12 (G3) + 6 (dR) + max(energyf, energyf6) + 12 (4*3.0)
                let max_ef = energyf.max(energyf6);
                if energy2 + 30.0 + max_ef >= min_d_thresh {
                    let s_1 = seq[sc + 1] as usize;
                    let s_2 = seq[sc + 2] as usize;
                    let s_3 = seq[sc + 3] as usize;
                    for dstem in 3usize..=4usize {
                        let sd = sc + dstem;
                        let dloop = 3usize;
                        let se_l = sd + dloop;
                        let mut energy = energy2 + 6.0 + DR[seq[se_l - 1] as usize] + energyf;
                        if dstem == 3 && energyf < 0.0 {
                            energyf = energyf6;
                        }
                        let se = se_l + dstem;
                        energy += BEM[s_0][seq[se - 1] as usize]
                            + BEM[s_1][seq[se - 2] as usize]
                            + BEM[s_2][seq[se - 3] as usize];
                        if dstem == 4 {
                            energy += BEM[s_3][seq[se - 4] as usize];
                        }
                        if energy >= min_d_thresh {
                            if scratch.dhit.len() >= ND {
                                eprintln!("Too many D-stem hits");
                                break 'dloop_outer;
                            }
                            scratch.dhit.push(TrnaDloop {
                                pos: sc,
                                end: Some(se),
                                loop_len: dloop as i32,
                                stem: dstem as i32,
                                energy,
                            });
                        }

                        let mut q = GG[seq[sd + 1] as usize];
                        ige[1] = q & 3;
                        for j in 2..=6usize {
                            q = (q >> 4) + GG[seq[sd + j] as usize];
                            ige[j] = q & 3;
                        }
                        let base_d = energy2 + energyf;
                        let max_stem_e = if dstem == 3 { 9.0 } else { 12.0 };
                        for dloop in 4usize..=11usize {
                            let jb = GOFFB[dloop];
                            let je = GOFFE[dloop];
                            let mut c = ige[jb];
                            for j in (jb + 1)..=je {
                                c |= ige[j];
                            }
                            let genergy = G3[c as usize];
                            let se_l = sd + dloop;
                            let pre = base_d + genergy + DR[seq[se_l - 1] as usize];
                            if pre + max_stem_e < min_d_thresh {
                                continue;
                            }
                            let se = se_l + dstem;
                            let mut energy = pre
                                + BEM[s_0][seq[se - 1] as usize]
                                + BEM[s_1][seq[se - 2] as usize]
                                + BEM[s_2][seq[se - 3] as usize];
                            if dstem == 4 {
                                energy += BEM[s_3][seq[se - 4] as usize];
                            }
                            if energy >= min_d_thresh {
                                if scratch.dhit.len() >= ND {
                                    eprintln!("Too many D-stem hits");
                                    break 'dloop_outer;
                                }
                                scratch.dhit.push(TrnaDloop {
                                    pos: sc,
                                    end: Some(se),
                                    loop_len: dloop as i32,
                                    stem: dstem as i32,
                                    energy,
                                });
                            }
                        }
                    }
                }

                // 6-bp D-stem (selenocysteine)
                let mut j6 = BP[s_0][seq[sc + 15] as usize];
                for k in 1..6usize {
                    j6 += BP[seq[sc + k] as usize][seq[sc + 15 - k] as usize];
                }
                if j6 >= 6 {
                    let mut energy = DT[s_m1]
                        + RH[s_0]
                        + GC[seq[sc + 1] as usize]
                        + energyf6
                        + G[seq[sc + 7] as usize]
                        + G[seq[sc + 8] as usize]
                        + AGT[seq[sc + 9] as usize]
                        + DFEM[s_m1][seq[sc + 4] as usize];
                    let sd = sc + 16;
                    for k in 0..6usize {
                        energy += BEM[seq[sc + k] as usize][seq[sd - 1 - k] as usize];
                    }
                    if energy >= min_d_thresh {
                        if scratch.dhit.len() >= ND {
                            eprintln!("Too many D-stem hits");
                            break 'dloop_outer;
                        }
                        scratch.dhit.push(TrnaDloop {
                            pos: sc,
                            end: Some(sd),
                            loop_len: 4,
                            stem: 6,
                            energy,
                        });
                    }
                }

                // 7-bp D-stem (selenocysteine)
                let mut j7 = BP[s_0][seq[sc + 17] as usize];
                for k in 1..7usize {
                    j7 += BP[seq[sc + k] as usize][seq[sc + 17 - k] as usize];
                }
                if j7 >= 7 {
                    let mut energy = energy2
                        + DFEM[seq[sc + 7] as usize][tfold]
                        + G[seq[sc + 8] as usize]
                        + G[seq[sc + 9] as usize]
                        + AGT[seq[sc + 10] as usize];
                    let sd = sc + 18;
                    for k in 0..7usize {
                        energy += BEM[seq[sc + k] as usize][seq[sd - 1 - k] as usize];
                    }
                    if energy >= min_d_thresh {
                        if scratch.dhit.len() >= ND {
                            eprintln!("Too many D-stem hits");
                            break 'dloop_outer;
                        }
                        scratch.dhit.push(TrnaDloop {
                            pos: sc,
                            end: Some(sd),
                            loop_len: 4,
                            stem: 7,
                            energy,
                        });
                    }
                }

                energyf = energyf6;
                sc += 1;
            }

            let ndh = scratch.dhit.len();
            if ndh == 0 {
                continue;
            }

            for nd1 in (0..ndh).rev() {
                let dstem = scratch.dhit[nd1].stem as usize;
                let dpos = scratch.dhit[nd1].pos;
                if dpos - apos < 9 {
                    scratch.dhit[nd1].energy -= 3.0;
                }
                if tloopfold == BASE_G {
                    let sb = dpos + dstem + 2;
                    let se = (sb as isize + t.dloop as isize - 3) as usize;
                    if sb < se {
                        let mut r = TT[seq[sb] as usize];
                        for p in (sb + 1)..se {
                            r = (r >> 4) + TT[seq[p] as usize];
                            if (r & 2) != 0 {
                                scratch.dhit[nd1].energy += 10.0;
                                break;
                            }
                        }
                        let mut r = GG[seq[sb] as usize];
                        for p in (sb + 1)..se {
                            r = (r >> 4) + GG[seq[p] as usize];
                            if (r & 2) != 0 {
                                scratch.dhit[nd1].energy -= 12.0;
                                break;
                            }
                        }
                    }
                }
            }

            for nd1 in (0..ndh).rev() {
                let Some(cpos_e) = scratch.dhit[nd1].end else {
                    continue;
                };
                let mut denergy = scratch.dhit[nd1].energy;
                let mut ndx = nd1;
                for nd2 in (0..nd1).rev() {
                    if scratch.dhit[nd2].end != Some(cpos_e) {
                        continue;
                    }
                    let e = scratch.dhit[nd2].energy;
                    if e > denergy {
                        denergy = e;
                        scratch.dhit[ndx].end = None;
                        ndx = nd2;
                    }
                }
            }

            let mut cposmin = usize::MAX;
            let mut cposmax = 0usize;
            for nd1 in (0..ndh).rev() {
                if let Some(cp) = scratch.dhit[nd1].end {
                    if cp < cposmin {
                        cposmin = cp;
                    }
                    if cp > cposmax {
                        cposmax = cp;
                    }
                }
            }
            if cposmin == usize::MAX {
                continue;
            }

            for cpos in (cposmin + sp2min)..=(cposmax + sp2max) {
                let mut denergy = -INACTIVE;
                let mut ndx_opt: Option<usize> = None;
                for nd1 in (0..ndh).rev() {
                    let Some(dend) = scratch.dhit[nd1].end else {
                        continue;
                    };
                    if dend + sp2max < cpos || dend + sp2min > cpos {
                        continue;
                    }
                    let e = scratch.dhit[nd1].energy;
                    if e > denergy {
                        denergy = e;
                        ndx_opt = Some(nd1);
                    }
                }
                let Some(ndx) = ndx_opt else {
                    continue;
                };
                denergy += he;
                if denergy < te.energy - 49.0 {
                    continue;
                }

                // Fused SIMD C-stem finder + CBEM energy pruning
                let sc_c = cpos + 5;
                let mut si_c = cpos + 11;
                if tmv > VARDIFF + 5 {
                    let se_min = tmv - VARDIFF - 5;
                    if si_c < se_min {
                        si_c = se_min;
                    }
                }
                let cpos_arr = [
                    seq[cpos],
                    seq[cpos + 1],
                    seq[cpos + 2],
                    seq[cpos + 3],
                    seq[cpos + 4],
                ];
                let min_ce = te.energy - 19.0 - denergy;
                let nc_raw = simd::find_cstem5_scored(
                    seq,
                    si_c,
                    tmv,
                    &cpos_arr,
                    sc_c,
                    min_ce,
                    &mut scratch.chit_pos,
                    &mut scratch.chit_stem,
                    &mut scratch.chit_loop,
                    &mut scratch.chit_energy,
                );
                let nc_hits = if nc_raw > NC {
                    eprintln!("Too many cstem hits");
                    NC
                } else {
                    nc_raw
                };

                for nc in 0..nc_hits {
                    let mut energy = denergy + scratch.chit_energy[nc];
                    if energy < te.energy - 19.0 {
                        continue;
                    }
                    let cend = scratch.chit_pos[nc] as usize;
                    t.var = (tpos - cend) as i32;
                    t.cloop = scratch.chit_loop[nc];
                    t.cstem = scratch.chit_stem[nc];
                    let mut intron = 0usize;
                    let sb = cpos + t.cstem as usize;

                    if t.cloop < 9 {
                        if cfg.minintronlen > 0 {
                            continue;
                        }
                        if cfg.cloop7 && t.cloop != 7 {
                            continue;
                        }
                        t.nintron = 0;
                        if t.var > 17 {
                            let (ve, vbp) = vloop_stability(seq, cend, t.var as usize);
                            energy += ve;
                            t.varbp = vbp;
                        }
                        energy += T[seq[sb + 1] as usize]
                            + Y[seq[sb] as usize]
                            + R[seq[sb + 5] as usize]
                            - 0.05 * (t.var as f64)
                            - if t.cloop == 7 { 0.0 } else { 6.0 };
                    } else {
                        t.nintron = t.cloop - 7;
                        if t.nintron > cfg.maxintronlen || t.nintron < cfg.minintronlen {
                            continue;
                        }
                        if t.var > 17 {
                            let (ve, vbp) = vloop_stability(seq, cend, t.var as usize);
                            energy += ve;
                            t.varbp = vbp;
                        }
                        if energy < te.energy - 9.0 {
                            continue;
                        }
                        t.cloop = 7;
                        let nint = t.nintron as usize;
                        let se = sb + nint;
                        let cenergy = if cfg.ifixedpos {
                            intron = 6;
                            YP[seq[sb] as usize] + T[seq[sb + 1] as usize] + RP[seq[sb + 5] as usize]
                        } else {
                            let mut ce0 = YP[seq[se] as usize]
                                + T[seq[se + 1] as usize]
                                + RP[seq[se + 5] as usize];
                            let mut ienergy = ce0
                                + RI[seq[sb] as usize]
                                + GI[seq[se - 1] as usize]
                                + AI[seq[se - 2] as usize] * YI[seq[se - 1] as usize];
                            for j in 1..=7usize {
                                let si_i = se + j - 1;
                                let ec = YP[seq[sb + YIC[j] * nint] as usize]
                                    + T[seq[sb + TIC[j] * nint + 1] as usize]
                                    + RP[seq[sb + RIC[j] * nint + 5] as usize];
                                let mut e = ec
                                    + RI[seq[sb + j] as usize]
                                    + GI[seq[si_i] as usize]
                                    + AI[seq[si_i - 1] as usize] * YI[seq[si_i] as usize];
                                if j == 6 {
                                    e += 0.01;
                                }
                                if e > ienergy {
                                    ienergy = e;
                                    ce0 = ec;
                                    intron = j;
                                }
                            }
                            ce0
                        };
                        energy += cenergy - 10.0 - ILW * (t.nintron as f64 + 1.1 * t.var as f64);
                        if t.nintron >= 130 {
                            let si_i = se + intron;
                            let j = seq[si_i - 1];
                            if j != BASE_G {
                                if seq[si_i - 2] != BASE_A {
                                    energy -= 4.0;
                                }
                                if j != BASE_C && j != BASE_T {
                                    energy -= 8.0;
                                }
                            }
                        }
                    }

                    let dstem = scratch.dhit[ndx].stem;
                    let dpos = scratch.dhit[ndx].pos;
                    let nint = t.nintron as usize;
                    if dstem >= 6 {
                        if seq[sb + 2 + A1IC[intron] * nint] != BASE_T {
                            continue;
                        }
                        if seq[sb + 3 + A2IC[intron] * nint] != BASE_C {
                            continue;
                        }
                        if seq[sb + 4 + A3IC[intron] * nint] != BASE_A {
                            continue;
                        }
                        energy += 3.0;
                    } else if (seq[dpos - 1] & 5) == 0 {
                        let mut run = 0;
                        for p in cend..(cend + 4) {
                            if (seq[p] & 5) == 0 {
                                run += 1;
                                if run >= 2 {
                                    energy += 3.0;
                                    break;
                                }
                            } else {
                                run = 0;
                            }
                        }
                    }

                    if t.cstem >= 6
                        && seq[sb + 2 + A1IC[intron] * nint] == BASE_C
                        && seq[sb + 3 + A2IC[intron] * nint] == BASE_T
                        && seq[sb + 4 + A3IC[intron] * nint] == BASE_A
                    {
                        energy += 4.0;
                    }

                    if energy < ethresh {
                        continue;
                    }

                    t.energy = energy;
                    t.astem1 = if t.dstem < 6 {
                        7
                    } else if t.tstem < 5 {
                        9
                    } else {
                        8
                    };
                    t.astem2 = t.astem1;
                    let t_ps = apos + 7 - t.astem1 as usize;
                    t.nbase = (tend - t_ps) + t.astem2 as usize;
                    t.dstem = dstem;
                    t.dloop = scratch.dhit[ndx].loop_len;
                    t.spacer1 = (dpos - apos) as i32 - 7;
                    t.spacer2 = (cpos - scratch.dhit[ndx].end.unwrap()) as i32;
                    let j_ac = (cpos - t_ps) as i32 + t.cstem;
                    t.anticodon = j_ac + 2;
                    if t.nintron > 0 {
                        t.intron = j_ac + intron as i32;
                        if t.nbase + t.nintron as usize > MAXTRNALEN {
                            emit_trna_gene(seq, t.clone(), t_ps, window_start, comp, cfg, out);
                            continue;
                        }
                    }
                    if energy < te.energy {
                        continue;
                    }
                    flag = true;
                    te = t.clone();
                    te_ps = t_ps;
                }
            }
        }
        if flag {
            emit_trna_gene(seq, te, te_ps, window_start, comp, cfg, out);
        }
    }
}
