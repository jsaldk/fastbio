//! Profile HMM construction from a gapped profile, replicating HHalign's ReadAndPrepare path as
//! driven by Clustal Omega (Alignment::Transfer, Compress(M=2), Filter2, FrequenciesAndTransitions,
//! AddTransitionPseudocounts, PreparePseudocounts, AddAminoAcidPseudocounts, Log2LinTransitionProbs).

use crate::ftw::{column_task, Profile, TaskOut, NCOLMIN};
use crate::hhmath::*;
use rayon::prelude::*;

pub const M2M: usize = 0;
pub const M2I: usize = 1;
pub const M2D: usize = 2;
pub const I2M: usize = 3;
pub const I2I: usize = 4;
pub const D2M: usize = 5;
pub const D2D: usize = 6;
pub const NTR: usize = 7;

const KEEP_ALWAYS: u8 = 2;

#[derive(Clone, Copy)]
pub struct HhParams {
    pub pca: f32,
    pub pcb: f32,
    pub pcc: f32,
    pub gapb: f32,
    pub gapd: f32,
    pub gape: f32,
    pub gapf: f32,
    pub gapg: f32,
    pub gaph: f32,
    pub gapi: f32,
}

pub const PROTEIN_PARAMS: HhParams = HhParams {
    pca: 1.712190,
    pcb: 1.039640,
    pcc: 0.878067,
    gapb: 1.405220,
    gapd: 1.316760,
    gape: 1.793780,
    gapf: 1.034710,
    gapg: 0.894772,
    gaph: 0.544072,
    gapi: 0.862559,
};

/// Compressed profile: per-sequence display strings (HMM.seq) and per-sequence match positions.
pub struct Hmm {
    pub l: usize,
    pub p: Vec<[f32; 20]>,
    pub tr: Vec<[f32; NTR]>,
    pub pav: [f32; 20],
    /// q.seq[k] after Compress: index 0 = '-', then match/insert characters.
    pub seq: Vec<Vec<u8>>,
    pub has_inserts: bool,
}

/// Build the HMM for a profile given as gapped, equal-length sequences.
pub fn build_hmm(prof: &[&[u8]], par: &HhParams) -> Hmm {
    let sm = submat();
    let n = prof.len();
    let l0 = prof[0].len();
    // ---- Transfer
    let mut seq: Vec<Vec<u8>> = prof
        .iter()
        .map(|s| {
            let mut v = Vec::with_capacity(s.len() + 2);
            v.push(b' ');
            v.extend_from_slice(s);
            v
        })
        .collect();
    let mut keep = vec![1u8; n];
    {
        let (mut head_len, mut head_id, mut tail_len, mut tail_id) = (0i64, -1i64, 0i64, -1i64);
        for k in 0..n {
            let s = &seq[k][1..];
            match s.iter().position(|&c| c == b'-') {
                None => {
                    head_id = k as i64;
                    tail_id = k as i64;
                    head_len = l0 as i64;
                    tail_len = l0 as i64;
                    let _ = (head_len, tail_len);
                    break;
                }
                Some(p) => {
                    let icont = p as i64;
                    if icont > head_len {
                        head_len = icont;
                        head_id = k as i64;
                    }
                    let last = seq[k].iter().rposition(|&c| c == b'-').unwrap() as i64;
                    let icont = l0 as i64 - last;
                    if icont > tail_len {
                        tail_len = icont;
                        tail_id = k as i64;
                    }
                }
            }
        }
        if head_id >= 0 && tail_id >= 0 {
            keep[head_id as usize] = KEEP_ALWAYS;
            keep[tail_id as usize] = KEEP_ALWAYS;
        }
    }
    // ---- Compress (par.M == 2)
    let lw = l0 + 2; // X row width: 0..=L+1
    let mut x = vec![0u8; n * lw];
    let mut nres = vec![0i32; n];
    for k in 0..n {
        let mut nr = 0;
        for l in 1..=l0 {
            let v = aa2i(seq[k][l]);
            x[k * lw + l] = v;
            if v < 20 {
                nr += 1;
            }
        }
        nres[k] = nr;
    }
    let mut wg = vec![0f32; n];
    for l in 1..=l0 {
        let mut nl = [0i32; 23];
        for k in 0..n {
            nl[x[k * lw + l] as usize] += 1;
        }
        let mut naa = 0;
        for a in 0..20 {
            if nl[a] != 0 {
                naa += 1;
            }
        }
        if naa == 0 {
            naa = 1;
        }
        for k in 0..n {
            let v = x[k * lw + l];
            if v < 20 {
                let den = ((nl[v as usize] * naa) as f64 * (nres[k] as f64 + 30.0)) as f32;
                wg[k] = (wg[k] as f64 + 1.0 / den as f64) as f32;
            }
        }
    }
    for k in 0..n {
        let row = &mut x[k * lw..(k + 1) * lw];
        let mut i = 1;
        while i <= l0 && row[i] == GAP {
            row[i] = ENDGAP;
            i += 1;
        }
        let mut i = l0;
        while i >= 1 && row[i] == GAP {
            row[i] = ENDGAP;
            i -= 1;
        }
    }
    // percent gaps -> match columns
    let mut is_match = vec![true; l0 + 1];
    let mut any_insert = false;
    for l in 1..=l0 {
        let mut res = 0f32;
        let mut gap = 0f32;
        for k in 0..n {
            let v = x[k * lw + l];
            if v < GAP {
                res += wg[k];
            } else if v != ENDGAP {
                gap += wg[k];
            }
        }
        let pg = (100.0f64 * gap as f64 / (res + gap) as f64) as f32;
        let telomere = l < 10 || l0 - l < 10;
        let thr: f64 = if telomere { 101.0 } else { 100.0 };
        if !((pg as f64) <= thr) {
            is_match[l] = false;
            any_insert = true;
        }
    }
    let mut ins = vec![0u16; if any_insert { n * lw } else { 0 }];
    let mut lm = l0;
    if any_insert {
        // general path with insert states
        let mut h = vec![1usize; n];
        for k in 0..n {
            seq[k][0] = b'-';
        }
        let mut i = 0usize;
        for l in 1..=l0 {
            if is_match[l] {
                i += 1;
                for k in 0..n {
                    let c = match_chr(seq[k][l]);
                    let hk = h[k];
                    seq[k][hk] = c;
                    h[k] += 1;
                    x[k * lw + i] = x[k * lw + l];
                    ins[k * lw + i] = 0;
                }
            } else {
                for k in 0..n {
                    if x[k * lw + l] < GAP {
                        ins[k * lw + i] += 1;
                        let c = insert_chr(seq[k][l]);
                        let hk = h[k];
                        seq[k][hk] = c;
                        h[k] += 1;
                    }
                }
            }
        }
        for k in 0..n {
            seq[k].truncate(h[k]);
        }
        lm = i;
    } else {
        for k in 0..n {
            let s = &mut seq[k];
            s[0] = b'-';
            for c in s[1..].iter_mut() {
                *c = match_chr(*c);
            }
        }
    }
    let l = lm;
    // ---- Filter2
    let t_f = crate::pacc::now();
    let keep = filter2(&x, lw, l, n, keep, &nres);
    crate::pacc::add(&crate::pacc::FILT, t_f);
    let nfilt = keep.iter().filter(|&&v| v > 0).count();
    // ---- FrequenciesAndTransitions
    let mut f = vec![[0f32; 23]; l + 2];
    let mut tr = vec![[0f32; NTR]; l + 1];
    let mut neff_m = vec![0f32; l + 2];
    let mut neff_i = vec![0f32; l + 2];
    let mut neff_d = vec![0f32; l + 2];
    let neff_hmm: f32;
    let inn = &keep;
    if nfilt > 1 {
        let mut wg = vec![0f32; n];
        for i in 1..=l {
            let mut ni = [0i32; 23];
            for k in 0..n {
                if inn[k] != 0 {
                    ni[x[k * lw + i] as usize] += 1;
                }
            }
            let mut naa = 0;
            for a in 0..20 {
                if ni[a] != 0 {
                    naa += 1;
                }
            }
            if naa == 0 {
                naa = 1;
            }
            for k in 0..n {
                let v = x[k * lw + i];
                if inn[k] != 0 && v < 20 {
                    let den = (ni[v as usize] * naa * (nres[k] + 30)) as f32;
                    wg[k] = (wg[k] as f64 + 1.0 / den as f64) as f32;
                }
            }
        }
        normalize_to1(&mut wg, n, None);
        for k in 0..n {
            x[k * lw] = ENDGAP;
            x[k * lw + l + 1] = ENDGAP;
        }
        let ctx = FtCtx {
            lw,
            l,
            n,
            inn,
            ins: if any_insert { Some(&ins) } else { None },
        };
        let xt = crate::ftw::transpose(&x, lw, n);
        let (first, last) = crate::ftw::row_spans(&x, lw, l, n);
        let prof = Profile {
            x: &x,
            xt: &xt,
            lw,
            l,
            n,
            wg: &wg,
            first: &first,
            last: &last,
        };
        let t_m = crate::pacc::now();
        neff_hmm = m_state(&ctx, &prof, &mut f, &mut tr, &mut neff_m, &sm.pb);
        crate::pacc::add(&crate::pacc::FTM, t_m);
        let t_id = crate::pacc::now();
        i_state(&ctx, &prof, &mut tr, &mut neff_i);
        d_state(&ctx, &prof, &mut tr, &mut neff_d);
        crate::pacc::add(&crate::pacc::FTID, t_id);
    } else {
        let kf = 0usize;
        x[kf * lw] = ANY;
        x[kf * lw + l + 1] = ANY;
        neff_hmm = 1.0;
        for i in 0..=l + 1 {
            neff_m[i] = 1.0;
            neff_i[i] = 0.0;
            neff_d[i] = 0.0;
            for a in 0..20 {
                f[i][a] = 0.0;
            }
            let v = x[kf * lw + i];
            if v < ANY {
                f[i][v as usize] = 1.0;
            } else {
                for a in 0..20 {
                    f[i][a] = sm.pb[a];
                }
            }
            if i <= l {
                tr[i][M2M] = 0.0;
                tr[i][M2I] = -100000.0;
                tr[i][M2D] = -100000.0;
                tr[i][I2M] = -100000.0;
                tr[i][I2I] = -100000.0;
                tr[i][D2M] = -100000.0;
                tr[i][D2D] = -100000.0;
            }
        }
        tr[0][I2M] = 0.0;
        tr[l][I2M] = 0.0;
        tr[0][D2M] = 0.0;
        neff_m[0] = 99.999;
        neff_i[0] = 99.999;
        neff_d[0] = 99.999;
    }
    // ---- AddTransitionPseudocounts
    {
        let (gapb, gapd, gape, gapf, gapg, gaph, gapi) = (
            par.gapb, par.gapd, par.gape, par.gapf, par.gapg, par.gaph, par.gapi,
        );
        if gapb > 0.0 {
            let p_m2d = (gapd as f64 * 0.0286) as f32;
            let p_m2i = p_m2d;
            let p_m2m = 1.0f32 - p_m2d - p_m2i;
            let p_i2i = (1.0 * gape as f64 / (gape as f64 - 1.0 + 1.0 / 0.75)) as f32;
            let p_i2m = 1.0f32 - p_i2i;
            let p_d2d = p_i2i;
            let p_d2m = 1.0f32 - p_d2d;
            for i in 0..=l {
                let t = &mut tr[i];
                let mut p0 = (neff_m[i] - 1.0) * fpow2(t[M2M]) + gapb * p_m2m;
                let mut p1 = (neff_m[i] - 1.0) * fpow2(t[M2D]) + gapb * p_m2d;
                let mut p2 = (neff_m[i] - 1.0) * fpow2(t[M2I]) + gapb * p_m2i;
                if i == 0 || i == l {
                    p1 = 0.0;
                    p2 = 0.0;
                }
                let sum = p0 + p1 + p2 + f32::MIN_POSITIVE;
                t[M2M] = fast_log2(p0 / sum);
                t[M2D] = fast_log2(p1 / sum) * gapf;
                t[M2I] = fast_log2(p2 / sum) * gapg;
                p0 = neff_i[i] * fpow2(t[I2M]) + gapb * p_i2m;
                p1 = neff_i[i] * fpow2(t[I2I]) + gapb * p_i2i;
                let sum = p0 + p1 + f32::MIN_POSITIVE;
                t[I2M] = fast_log2(p0 / sum);
                t[I2I] = fast_log2(p1 / sum) * gapi;
                p0 = neff_d[i] * fpow2(t[D2M]) + gapb * p_d2m;
                p1 = neff_d[i] * fpow2(t[D2D]) + gapb * p_d2d;
                if i == l {
                    p1 = 0.0;
                }
                let sum = p0 + p1 + f32::MIN_POSITIVE;
                t[D2M] = fast_log2(p0 / sum);
                t[D2D] = fast_log2(p1 / sum) * gaph;
            }
        }
    }
    // ---- PreparePseudocounts: g = R f
    let mut g = vec![[0f32; 20]; l + 2];
    for i in 0..=l + 1 {
        let fi = &f[i];
        for a in 0..20 {
            let r = &sm.r[a];
            let mut s = r[0] * fi[0];
            for b in 1..20 {
                s += r[b] * fi[b];
            }
            g[i][a] = s;
        }
    }
    // ---- AddAminoAcidPseudocounts (pcm = 2, pcc != 1)
    let mut p = vec![[0f32; 20]; l + 2];
    let mut pav = [0f32; 20];
    for a in 0..20 {
        pav[a] = sm.pb[a] * 100.0f32 / neff_hmm;
    }
    for i in 1..=l {
        let pw = (neff_m[i] / par.pcb).powf(par.pcc);
        let tau = f64::min(1.0, par.pca as f64 / (1.0 + pw as f64)) as f32;
        let omt = 1.0f64 - tau as f64;
        for a in 0..20 {
            let v = (omt * f[i][a] as f64 + (tau * g[i][a]) as f64) as f32;
            p[i][a] = v;
            pav[a] += v;
        }
    }
    normalize_to1(&mut pav, 20, None);
    for a in 0..20 {
        p[0][a] = pav[a];
        p[l + 1][a] = pav[a];
    }
    // ---- Log2LinTransitionProbs(1.0)
    for i in 0..=l {
        for a in 0..NTR {
            tr[i][a] = fpow2(1.0f32 * tr[i][a]);
        }
    }
    Hmm {
        l,
        p,
        tr,
        pav,
        seq,
        has_inserts: any_insert,
    }
}

struct FtCtx<'a> {
    lw: usize,
    l: usize,
    n: usize,
    inn: &'a [u8],
    ins: Option<&'a [u16]>,
}

impl<'a> FtCtx<'a> {
    #[inline]
    fn ik(&self, k: usize, i: usize) -> u16 {
        match self.ins {
            Some(v) => v[k * self.lw + i],
            None => 0,
        }
    }
}

/// Run the column tasks (local weights + Neff), deduplicating identical member sets (since
/// `column_task` is a pure function of `members` for a given `init` and `wg_rule`). Runs unique
/// tasks in parallel when the total work is large.
fn run_tasks(p: &Profile, tasks: &[(usize, Vec<usize>)], init: f32, rule_ge: bool) -> Vec<TaskOut> {
    if tasks.is_empty() {
        return Vec::new();
    }
    let mut map: std::collections::HashMap<&[usize], usize> =
        std::collections::HashMap::with_capacity(tasks.len());
    let mut unique: Vec<&[usize]> = Vec::with_capacity(tasks.len());
    let mut remap: Vec<usize> = Vec::with_capacity(tasks.len());
    for t in tasks {
        let key = t.1.as_slice();
        if let Some(&ui) = map.get(key) {
            remap.push(ui);
        } else {
            let ui = unique.len();
            map.insert(key, ui);
            unique.push(key);
            remap.push(ui);
        }
    }
    let work: usize = unique.iter().map(|m| m.len()).sum::<usize>() * p.l;
    let f = |members: &&[usize]| {
        column_task(p, members, init, |ncol| {
            if rule_ge {
                ncol >= NCOLMIN
            } else {
                ncol < NCOLMIN
            }
        })
    };
    let unique_outs: Vec<TaskOut> = if work > 1 << 18 && unique.len() > 1 {
        unique.par_iter().map(f).collect()
    } else {
        unique.iter().map(f).collect()
    };
    if unique_outs.len() == tasks.len() {
        return unique_outs;
    }
    let mut slots: Vec<Option<TaskOut>> = unique_outs.into_iter().map(Some).collect();
    let mut refcnt = vec![0usize; slots.len()];
    for &ui in &remap {
        refcnt[ui] += 1;
    }
    let mut out = Vec::with_capacity(remap.len());
    for ui in remap {
        refcnt[ui] -= 1;
        if refcnt[ui] == 0 {
            out.push(slots[ui].take().unwrap());
        } else {
            let o = slots[ui].as_ref().unwrap();
            out.push(TaskOut {
                w: o.w.clone(),
                neff: o.neff,
                used_wg: o.used_wg,
            });
        }
    }
    out
}

fn m_state(
    c: &FtCtx,
    p: &Profile,
    f: &mut [[f32; 23]],
    tr: &mut [[f32; NTR]],
    neff_m: &mut [f32],
    pb: &[f32; 20],
) -> f32 {
    let l = c.l;
    let n = c.n;
    let xt = p.xt;
    // columns where the set {k : X[k][i] < ANY} changes, with their member lists
    let mut tasks: Vec<(usize, Vec<usize>)> = Vec::new();
    for i in 1..=l {
        let (pc, cc) = (&xt[(i - 1) * n..i * n], &xt[i * n..(i + 1) * n]);
        let change = (0..n).any(|k| c.inn[k] != 0 && ((pc[k] >= ANY) != (cc[k] >= ANY)));
        if change {
            tasks.push((
                i,
                (0..n).filter(|&k| c.inn[k] != 0 && cc[k] < ANY).collect(),
            ));
        }
    }
    let outs = run_tasks(p, &tasks, 1E-8, false);
    let mut wi = vec![0f32; n];
    let mut neff = vec![0f32; l + 1];
    let mut neff_hmm = 0f32;
    let mut ti = 0;
    for i in 1..=l {
        if ti < tasks.len() && tasks[ti].0 == i {
            let o = &outs[ti];
            wi.fill(if o.used_wg { 0.0 } else { 1E-8 });
            for (r, &k) in tasks[ti].1.iter().enumerate() {
                wi[k] = o.w[r];
            }
            neff[i] = o.neff;
            ti += 1;
        } else {
            neff[i] = neff[i - 1];
        }
        let fi = &mut f[i];
        for a in 0..23 {
            fi[a] = 0.0;
        }
        let col = &xt[i * n..(i + 1) * n];
        for k in 0..n {
            if c.inn[k] != 0 {
                fi[col[k] as usize] += wi[k];
            }
        }
        normalize_to1(&mut fi[..], 20, Some(&pb[..]));
        let (mut mm, mut mi, mut md) = (0f32, 0f32, 0f32);
        let next = &xt[(i + 1) * n..(i + 2) * n];
        for k in 0..n {
            if c.inn[k] == 0 {
                continue;
            }
            if col[k] < ANY {
                if c.ik(k, i) != 0 {
                    mi += wi[k];
                } else if next[k] <= ANY {
                    mm += wi[k];
                } else if next[k] == GAP {
                    md += wi[k];
                }
            }
        }
        let sum = mm + mi + md + f32::MIN_POSITIVE;
        tr[i][M2M] = log2_hh(mm / sum);
        tr[i][M2I] = log2_hh(mi / sum);
        tr[i][M2D] = log2_hh(md / sum);
    }
    tr[0][M2M] = 0.0;
    tr[0][M2I] = -100000.0;
    tr[0][M2D] = -100000.0;
    tr[l][M2M] = 0.0;
    tr[l][M2I] = -100000.0;
    tr[l][M2D] = -100000.0;
    neff_m[0] = 99.999;
    for a in 0..20 {
        f[0][a] = pb[a];
        f[l + 1][a] = pb[a];
    }
    for i in 1..=l {
        neff_hmm += neff[i];
        neff_m[i] = neff[i];
        if neff_m[i] == 0.0 {
            neff_m[i] = 1.0;
        }
    }
    neff_hmm /= l as f32;
    neff_hmm
}

fn i_state(c: &FtCtx, p: &Profile, tr: &mut [[f32; NTR]], neff_i: &mut [f32]) {
    let l = c.l;
    let n = c.n;
    let mut neff = vec![0f32; l + 1];
    if c.ins.is_some() {
        let mut tasks: Vec<(usize, Vec<usize>)> = Vec::new();
        for i in 1..=l {
            let members: Vec<usize> = (0..n)
                .filter(|&k| c.inn[k] != 0 && c.ik(k, i) > 0)
                .collect();
            if !members.is_empty() {
                tasks.push((i, members));
            }
        }
        let outs = run_tasks(p, &tasks, 0.0, true);
        let mut ti = 0;
        for i in 1..=l {
            if ti < tasks.len() && tasks[ti].0 == i {
                let o = &outs[ti];
                neff[i] = o.neff;
                let (mut a, mut b) = (0f32, 0f32);
                for (r, &k) in tasks[ti].1.iter().enumerate() {
                    a += o.w[r];
                    b += o.w[r] * (c.ik(k, i) as i32 - 1) as f32;
                }
                let sum = a + b;
                tr[i][I2M] = log2_hh(a / sum);
                tr[i][I2I] = log2_hh(b / sum);
                ti += 1;
            } else {
                neff[i] = 0.0;
                tr[i][I2M] = -100000.0;
                tr[i][I2I] = -100000.0;
            }
        }
    } else {
        for i in 1..=l {
            neff[i] = 0.0;
            tr[i][I2M] = -100000.0;
            tr[i][I2I] = -100000.0;
        }
    }
    tr[0][I2M] = 0.0;
    tr[0][I2I] = -100000.0;
    tr[l][I2M] = 0.0;
    tr[l][I2I] = -100000.0;
    neff_i[0] = 99.999;
    for i in 1..=l {
        neff_i[i] = neff[i];
    }
}

fn d_state(c: &FtCtx, p: &Profile, tr: &mut [[f32; NTR]], neff_d: &mut [f32]) {
    let l = c.l;
    let n = c.n;
    let xt = p.xt;
    // columns where {k : X[k][i] == GAP} changes and is non-empty
    let mut tasks: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut present = vec![false; l + 1];
    for i in 1..=l {
        let (pc, cc) = (&xt[(i - 1) * n..i * n], &xt[i * n..(i + 1) * n]);
        let mut change = false;
        let mut any = false;
        for k in 0..n {
            if c.inn[k] == 0 {
                continue;
            }
            if (pc[k] == GAP) != (cc[k] == GAP) {
                change = true;
            }
            if cc[k] == GAP {
                any = true;
            }
        }
        present[i] = any;
        if any && change {
            tasks.push((
                i,
                (0..n).filter(|&k| c.inn[k] != 0 && cc[k] == GAP).collect(),
            ));
        }
    }
    let outs = run_tasks(p, &tasks, 0.0, false);
    let mut wi = vec![0f32; n];
    let mut neff = vec![0f32; l + 1];
    let mut ti = 0;
    for i in 1..=l {
        if !present[i] {
            neff[i] = 0.0;
            tr[i][D2M] = -100000.0;
            tr[i][D2D] = -100000.0;
            continue;
        }
        if ti < tasks.len() && tasks[ti].0 == i {
            let o = &outs[ti];
            wi.fill(0.0);
            for (r, &k) in tasks[ti].1.iter().enumerate() {
                wi[k] = o.w[r];
            }
            neff[i] = o.neff;
            ti += 1;
        } else {
            neff[i] = neff[i - 1];
        }
        let (cc, nx) = (&xt[i * n..(i + 1) * n], &xt[(i + 1) * n..(i + 2) * n]);
        let (mut dm, mut dd) = (0f32, 0f32);
        for k in 0..n {
            if c.inn[k] != 0 && cc[k] == GAP {
                if nx[k] == GAP {
                    dd += wi[k];
                } else if nx[k] <= ANY {
                    dm += wi[k];
                }
            }
        }
        let sum = dm + dd;
        tr[i][D2M] = log2_hh(dm / sum);
        tr[i][D2D] = log2_hh(dd / sum);
    }
    tr[0][D2M] = 0.0;
    tr[0][D2D] = -100000.0;
    neff_d[0] = 99.999;
    for i in 1..=l {
        neff_d[i] = neff[i];
    }
}

/// Soeding's QSortInt (pivot moved to the middle), descending when up == -1.
fn qsort_int(v: &[i32], k: &mut [usize], left: i64, right: i64, up: i32) {
    if left >= right {
        return;
    }
    let mid = ((left + right) / 2) as usize;
    k.swap(left as usize, mid);
    let mut last = left;
    let pivot = v[k[left as usize]];
    if up == 1 {
        for i in (left + 1)..=right {
            if v[k[i as usize]] < pivot {
                last += 1;
                k.swap(last as usize, i as usize);
            }
        }
    } else {
        for i in (left + 1)..=right {
            if v[k[i as usize]] > pivot {
                last += 1;
                k.swap(last as usize, i as usize);
            }
        }
    }
    k.swap(left as usize, last as usize);
    qsort_int(v, k, left, last - 1, up);
    qsort_int(v, k, last + 1, right, up);
}

struct SyncPtr<T>(*mut T);
unsafe impl<T> Sync for SyncPtr<T> {}
unsafe impl<T> Send for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    fn get(&self) -> *mut T {
        self.0
    }
}

struct PairCtx<'a> {
    x: &'a [u8],
    lw: usize,
    first: &'a [usize],
    last: &'a [usize],
    nres: &'a [i32],
    ksort: &'a [usize],
}

impl PairCtx<'_> {
    /// Full (diff, cov) of rows k and j over their common span: the reference loop without its
    /// early exit. The early exit only fires once diff >= diff_suff, where the test is false
    /// anyway, so the cached full counts reproduce the reference decision for any threshold.
    fn diff_cov(&self, k: usize, j: usize) -> (i32, i32) {
        let f = self.first[k].max(self.first[j]);
        let t = self.last[k].min(self.last[j]);
        let span = t as i64 - f as i64 + 1;
        if span <= 0 {
            return (0, span as i32);
        }
        let a = &self.x[k * self.lw + f..=k * self.lw + t];
        let b = &self.x[j * self.lw + f..=j * self.lw + t];
        let (mut gaps, mut diff) = (0u32, 0u32);
        for (ca, cb) in a.chunks(255).zip(b.chunks(255)) {
            let (mut g8, mut d8) = (0u8, 0u8);
            for (&p, &q) in ca.iter().zip(cb) {
                let g = (p >= 20) | (q >= 20);
                g8 += g as u8;
                d8 += ((p != q) & !g) as u8;
            }
            gaps += g8 as u32;
            diff += d8 as u32;
        }
        (diff as i32, span as i32 - gaps as i32)
    }

    #[inline]
    fn rejects_by(&self, k: usize, j: usize, frac: f32, diff: i32, cov: i32) -> bool {
        let span =
            self.last[k].min(self.last[j]) as i64 - self.first[k].max(self.first[j]) as i64 + 1;
        let lim = (self.nres[k] as i64).min(span);
        let diff_suff = ((frac * lim as f32) as f64 + 0.999) as i64;
        (diff as i64) < diff_suff && (diff as f32) <= frac * cov as f32
    }
}

/// (diff, cov) of one candidate against a prefix of the accepted list, in acceptance order.
#[derive(Default)]
struct PairCache {
    dc: Vec<(i32, i32)>,
}

const NOT_BEFORE: i32 = i32::MIN;

impl PairCache {
    /// Does any accepted sequence sorted before candidate kk make it redundant? Checks the
    /// cached pairs first, then extends the cache until the first rejection.
    fn rejects(&mut self, pc: &PairCtx, kk: usize, frac: f32, acc: &[usize]) -> bool {
        let k = pc.ksort[kk];
        let have = self.dc.len().min(acc.len());
        for (idx, &(d, c)) in self.dc[..have].iter().enumerate() {
            if d != NOT_BEFORE && pc.rejects_by(k, pc.ksort[acc[idx]], frac, d, c) {
                return true;
            }
        }
        for &jj in &acc[have..] {
            if jj >= kk {
                self.dc.push((NOT_BEFORE, 0));
                continue;
            }
            let j = pc.ksort[jj];
            let (d, c) = pc.diff_cov(k, j);
            self.dc.push((d, c));
            if pc.rejects_by(k, j, frac, d, c) {
                return true;
            }
        }
        false
    }
}

/// Filter2(keep, coverage=0, qid=0, qsc=-20, seqid1=20, seqid2=90, Ndiff=100), kfirst = 0.
fn filter2(x: &[u8], lw: usize, l: usize, n: usize, mut keep: Vec<u8>, nres: &[i32]) -> Vec<u8> {
    let mut seqid1 = 20i32;
    let seqid2 = 90i32;
    let mut ndiff = 100i32;
    let mut inn = vec![0u8; n];
    for k in 0..n {
        if keep[k] == KEEP_ALWAYS {
            inn[k] = 2;
        }
    }
    let mut first = vec![0usize; n];
    let mut last = vec![0usize; n];
    for k in 0..n {
        let row = &x[k * lw..k * lw + l + 2];
        let mut i = 1;
        while i <= l && row[i] >= 20 {
            i += 1;
        }
        first[k] = i;
        let mut i = l;
        while i >= 1 && row[i] >= 20 {
            i -= 1;
        }
        last[k] = i;
    }
    let mut ksort: Vec<usize> = (0..n).collect();
    qsort_int(nres, &mut ksort, 1, n as i64 - 1, -1);
    let mut inkk: Vec<u8> = (0..n).map(|kk| inn[ksort[kk]]).collect();
    let mut ncnt = vec![0i32; l + 2];
    for i in first[0]..=last[0] {
        if i >= 1 && i <= l {
            ncnt[i] = 1;
        }
    }
    let mut nmax = vec![0i32; l + 2];
    let mut idmaxwin = vec![-1i32; l + 2];
    let mut seqid_prev = vec![-1i32; n];
    let mut diffnmax = ndiff;
    if ndiff <= 0 || ndiff >= n as i32 {
        seqid1 = seqid2;
        ndiff = n as i32;
        diffnmax = ndiff;
    }
    // coverage / qsc / qid filters are inactive with Clustal Omega's settings
    if seqid1 > seqid2 {
        return keep;
    }
    const WFIL: i64 = 25;
    let pc = PairCtx {
        x,
        lw,
        first: &first,
        last: &last,
        nres,
        ksort: &ksort,
    };
    // accepted sorted indices (kk) in acceptance order, plus per-candidate (diff, cov) caches
    let mut acc: Vec<usize> = (0..n).filter(|&kk| inkk[kk] != 0).collect();
    let mut cache: Vec<PairCache> = (0..n).map(|_| PairCache::default()).collect();
    let mut rej_snap = vec![false; n];
    let mut seqid = seqid1;
    let mut seqid_step = 0i32;
    let li = l as i64;
    while seqid <= seqid2 {
        let mut stop = true;
        let diffnmax_prev = diffnmax;
        diffnmax = 0;
        for i in 1..=l {
            let ii = i as i64;
            let jlo = 1.max((li - 2 * WFIL + 1).min(ii - WFIL));
            let jhi = li.min((2 * WFIL).max(ii + WFIL));
            let mut mx = 0;
            let mut j = jlo;
            while j <= jhi {
                if ncnt[j as usize] > mx {
                    mx = ncnt[j as usize];
                }
                j += 1;
            }
            if nmax[i] < mx {
                nmax[i] = mx;
            }
            if nmax[i] < ndiff {
                stop = false;
                idmaxwin[i] = seqid;
                if diffnmax < ndiff - nmax[i] {
                    diffnmax = ndiff - nmax[i];
                }
            }
        }
        if stop {
            break;
        }
        // Threshold of candidate k for this pass (idmaxwin is fixed during the candidate sweep).
        let frac_of = |k: usize| -> f32 {
            let mut seqidk = seqid1 as f32;
            for i in first[k]..=last[k] {
                if (idmaxwin[i] as f32) > seqidk {
                    seqidk = idmaxwin[i] as f32;
                }
            }
            (0.9999f64 - 0.01f64 * seqidk as f64) as f32
        };
        // Parallel pre-pass: test every pending candidate against the sequences accepted before
        // this pass. The sweep below only has to add the acceptances made during the pass;
        // since rejection is an `any` over accepted sequences, the outcome is unchanged.
        let snap = acc.len();
        let pending: Vec<usize> = (0..n)
            .filter(|&kk| {
                let k = ksort[kk];
                inkk[kk] == 0
                    && keep[k] != 0
                    && keep[k] != KEEP_ALWAYS
                    && seqid < 100
                    && seqid != seqid_prev[k]
            })
            .collect();
        {
            let pre = |kk: usize, c: &mut PairCache| -> bool {
                let frac = frac_of(ksort[kk]);
                c.rejects(&pc, kk, frac, &acc[..snap])
            };
            let work = pending.len() * snap * l;
            let cache_ptr = SyncPtr(cache.as_mut_ptr());
            let rej_ptr = SyncPtr(rej_snap.as_mut_ptr());
            let f = |&kk: &usize| {
                // SAFETY: each pending kk is distinct, so every task touches its own slots.
                let (c, r) =
                    unsafe { (&mut *cache_ptr.get().add(kk), &mut *rej_ptr.get().add(kk)) };
                *r = pre(kk, c);
            };
            if work > 1 << 18 {
                pending.par_iter().for_each(f);
            } else {
                pending.iter().for_each(f);
            }
        }
        for kk in 0..n {
            if inkk[kk] != 0 {
                continue;
            }
            let k = ksort[kk];
            if keep[k] == 0 {
                continue;
            }
            if keep[k] == KEEP_ALWAYS {
                inkk[kk] = 2;
                acc.push(kk);
                continue;
            }
            if seqid >= 100 {
                inn[k] = 1;
                inkk[kk] = 1;
                acc.push(kk);
                continue;
            }
            if seqid == seqid_prev[k] {
                continue;
            }
            seqid_prev[k] = seqid;
            let reject = rej_snap[kk] || {
                let frac = frac_of(k);
                cache[kk].rejects(&pc, kk, frac, &acc)
            };
            if !reject {
                inn[k] = 1;
                inkk[kk] = 1;
                acc.push(kk);
                cache[kk] = PairCache::default();
                for i in first[k]..=last[k] {
                    ncnt[i] += 1;
                }
            }
        }
        let denom = diffnmax_prev - diffnmax + 1;
        let t = if denom != 0 {
            diffnmax / denom * seqid_step / 2
        } else {
            0
        };
        seqid_step = 1.max(5.min(t));
        seqid += seqid_step;
    }
    for k in 0..n {
        keep[k] = inn[k];
    }
    keep
}
