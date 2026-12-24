//! Alignment display construction from OA traces for Amino, DNA, and RNA.

use crate::fwdback::FbProfile;
use crate::profile::Profile;
use crate::trace::*;
use crate::types::AliDisplay;

pub struct SeqInfo<'a> {
    pub name: &'a str,
    pub acc: Option<&'a str>,
    pub desc: Option<&'a str>,
    pub dsq: &'a [u8],
    pub l: usize,
}

#[inline]
pub fn encode_post_prob(p: f32) -> u8 {
    let v = p as f64 + 0.05;
    if v >= 1.0 {
        b'*'
    } else {
        ((v * 10.0) as i32 as u8).wrapping_add(b'0')
    }
}

pub fn alidisplay_create(tr: &Trace, om: &FbProfile, gm: &Profile, sq: &SeqInfo) -> AliDisplay {
    let alph = gm.alph;
    let inmap = alph.seq_inmap();
    let n = tr.n();
    let mut z1 = 0usize;
    while z1 < n && tr.st[z1] != T_B {
        z1 += 1;
    }
    while z1 < n && tr.st[z1] != T_M {
        z1 += 1;
    }
    assert!(z1 < n, "alidisplay: no M state in trace");
    let mut z2 = z1;
    while z2 < n && tr.st[z2] != T_E {
        z2 += 1;
    }
    let mut z2i = z2 as isize;
    while z2i >= 0 && tr.st[z2i as usize] != T_M {
        z2i -= 1;
    }
    assert!(z2i >= 0, "alidisplay: no M state in trace");
    let z2 = z2i as usize;
    let len = z2 - z1 + 1;

    let line_from = |src: &Vec<u8>| -> String {
        let mut s = Vec::with_capacity(len);
        for z in z1..=z2 {
            s.push(if tr.st[z] == T_I { b'.' } else { src[tr.k[z] as usize] });
        }
        String::from_utf8(s).unwrap_or_default()
    };
    let rfline = gm.rf.as_ref().map(line_from);
    let csline = gm.cs.as_ref().map(line_from);

    let mut pp = Vec::with_capacity(len);
    for z in z1..=z2 {
        pp.push(if tr.st[z] == T_D { b'.' } else { encode_post_prob(tr.pp[z]) });
    }

    let mut model = Vec::with_capacity(len);
    let mut mline = Vec::with_capacity(len);
    let mut aseq = Vec::with_capacity(len);
    let is_nt = alph.is_nucleotide();
    for z in z1..=z2 {
        let k = tr.k[z] as usize;
        let i = tr.i[z] as usize;
        let x = sq.dsq[i];
        match tr.st[z] {
            T_M => {
                let c = gm.consensus[k];
                model.push(c);
                if x == inmap[c as usize] {
                    mline.push(c);
                } else if !is_nt && om.emission(k, x as usize) > 1.0 {
                    mline.push(b'+');
                } else {
                    mline.push(b' ');
                }
                aseq.push(alph.sym(x).to_ascii_uppercase());
            }
            T_I => {
                model.push(b'.');
                mline.push(b' ');
                aseq.push(alph.sym(x).to_ascii_lowercase());
            }
            T_D => {
                model.push(gm.consensus[k]);
                mline.push(b' ');
                aseq.push(b'-');
            }
            s => panic!("invalid state {s} in trace"),
        }
    }
    let tos = |mut v: Vec<u8>| {
        v.shrink_to_fit();
        String::from_utf8(v).unwrap_or_default()
    };
    AliDisplay {
        rfline,
        mmline: None,
        csline,
        model: tos(model),
        mline: tos(mline),
        aseq: tos(aseq),
        ppline: Some(tos(pp)),
        n: len,
        hmmname: gm.name.clone(),
        hmmacc: gm.acc.clone().unwrap_or_default(),
        hmmfrom: tr.k[z1],
        hmmto: tr.k[z2],
        m: gm.m as i32,
        sqname: sq.name.to_string(),
        sqacc: sq.acc.unwrap_or("").to_string(),
        sqfrom: tr.i[z1] as i64,
        sqto: tr.i[z2] as i64,
        l: sq.l as i64,
    }
}
