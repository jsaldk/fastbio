//! Stockholm 1.0 multiple sequence alignment construction and output
//! for `phmmer -A` and `jackhmmer -A` / `--chkali` / iterative rounds.

use crate::alphabet::{SYM, SEQ_INMAP};
use crate::tophits::TopHits;
use crate::types::{AliDisplay, IS_INCLUDED};
use std::io::{self, Write};

#[derive(Clone, Debug)]
pub struct MsaSeq {
    pub name: String,
    pub desc: Option<String>,
    /// Aligned ASCII sequence (length == alen): uppercase match, lowercase insert, '-' match-gap, '.' insert-gap.
    pub aseq: Vec<u8>,
    /// Optional per-column posterior probability character ('0'..'9', '*', '.'), length == alen.
    pub pp: Option<Vec<u8>>,
}

#[derive(Clone, Debug)]
pub struct Msa {
    pub name: String,
    pub desc: Option<String>,
    pub alen: usize,
    pub seqs: Vec<MsaSeq>,
    /// Reference annotation line ('x' for match columns, '.' for insert columns), length == alen.
    pub rf: Vec<u8>,
    /// Consensus posterior probability line (optional), length == alen.
    pub pp_cons: Option<Vec<u8>>,
}

/// Decoded alignment of one domain against an M-node model, reconstructed directly from `AliDisplay`.
struct DomainTrace {
    name: String,
    desc: Option<String>,
    /// Match column residues/deletes for k = 1..=m: 0 = unaligned (flanking), b'-' = delete, b'A'.. = match.
    mat: Vec<u8>,
    /// Match column posterior prob char for k = 1..=m (0 if none).
    mat_pp: Vec<u8>,
    /// Insert strings after node k (k = 0..=m), lowercase ASCII.
    ins: Vec<Vec<u8>>,
    /// Insert posterior prob chars after node k (k = 0..=m).
    ins_pp: Vec<Vec<u8>>,
    has_pp: bool,
}

impl DomainTrace {
    fn from_query(name: &str, desc: Option<&str>, dsq: &[u8], l: usize) -> Self {
        let mut mat = vec![0u8; l + 1];
        for k in 1..=l {
            let x = dsq[k] as usize;
            mat[k] = if x < SYM.len() { SYM[x].to_ascii_uppercase() } else { b'X' };
        }
        DomainTrace {
            name: name.to_string(),
            desc: desc.filter(|s| !s.is_empty()).map(|s| s.to_string()),
            mat,
            mat_pp: vec![0u8; l + 1],
            ins: vec![Vec::new(); l + 1],
            ins_pp: vec![Vec::new(); l + 1],
            has_pp: false,
        }
    }

    fn from_alidisplay(
        target_name: &str,
        target_desc: Option<&str>,
        ad: &AliDisplay,
        m: usize,
    ) -> Self {
        let mut mat = vec![0u8; m + 1];
        let mut mat_pp = vec![0u8; m + 1];
        let mut ins = vec![Vec::new(); m + 1];
        let mut ins_pp = vec![Vec::new(); m + 1];

        let mb = ad.model.as_bytes();
        let ab = ad.aseq.as_bytes();
        let ppb = ad.ppline.as_deref().map(|s| s.as_bytes());

        let mut k = ad.hmmfrom as usize;
        for idx in 0..ad.n {
            if mb[idx] == b'.' {
                // Insert after node k - 1
                let node = k.saturating_sub(1).min(m);
                ins[node].push(ab[idx].to_ascii_lowercase());
                if let Some(p) = ppb {
                    ins_pp[node].push(p[idx]);
                }
            } else {
                if k >= 1 && k <= m {
                    if ab[idx] == b'-' {
                        mat[k] = b'-';
                        mat_pp[k] = b'.';
                    } else {
                        mat[k] = ab[idx].to_ascii_uppercase();
                        mat_pp[k] = ppb.map(|p| p[idx]).unwrap_or(b'.');
                    }
                }
                k += 1;
            }
        }

        let seq_name = format!("{}/{}-{}", target_name, ad.sqfrom, ad.sqto);
        let desc = target_desc
            .filter(|s| !s.is_empty())
            .map(|s| format!("[subseq from] {s}"));
        DomainTrace {
            name: seq_name,
            desc,
            mat,
            mat_pp,
            ins,
            ins_pp,
            has_pp: ppb.is_some(),
        }
    }
}

/// Build a Stockholm MSA from included target domains in `th` (optionally prepending the original query sequence).
pub fn build_msa_from_hits(
    msa_name: &str,
    msa_desc: Option<&str>,
    m: usize,
    include_query: Option<(&str, Option<&str>, &[u8], usize)>,
    th: &TopHits,
) -> Msa {
    let mut traces: Vec<DomainTrace> = Vec::new();
    if let Some((qname, qdesc, qdsq, ql)) = include_query {
        assert_eq!(ql, m, "query length must equal model length M in RF-anchored jackhmmer");
        traces.push(DomainTrace::from_query(qname, qdesc, qdsq, ql));
    }
    for h in &th.hits {
        if h.flags & IS_INCLUDED == 0 {
            continue;
        }
        let nd = h.ndom as usize;
        for d in &h.dcl[..nd] {
            if !d.is_included {
                continue;
            }
            if let Some(ad) = &d.ad {
                traces.push(DomainTrace::from_alidisplay(&h.name, h.desc.as_deref(), ad, m));
            }
        }
    }

    // Maximum insert length after each node k = 0..=m
    let mut max_ins = vec![0usize; m + 1];
    for tr in &traces {
        for k in 0..=m {
            if tr.ins[k].len() > max_ins[k] {
                max_ins[k] = tr.ins[k].len();
            }
        }
    }

    // Compute total width and column map
    let mut alen = m;
    for &il in &max_ins {
        alen += il;
    }

    let mut rf = Vec::with_capacity(alen);
    for _ in 0..max_ins[0] {
        rf.push(b'.');
    }
    for k in 1..=m {
        rf.push(b'x');
        for _ in 0..max_ins[k] {
            rf.push(b'.');
        }
    }
    debug_assert_eq!(rf.len(), alen);

    let mut seqs = Vec::with_capacity(traces.len());
    let mut pp_sum = vec![0.0f64; alen];
    let mut pp_cnt = vec![0usize; alen];
    let mut any_pp = false;

    for tr in &traces {
        let mut aseq = Vec::with_capacity(alen);
        let mut pp = if tr.has_pp { Some(Vec::with_capacity(alen)) } else { None };
        if tr.has_pp {
            any_pp = true;
        }

        // Helper to emit insert block after node k (split left/right like HMMER)
        let emit_ins = |node: usize, aseq: &mut Vec<u8>, pp: &mut Option<Vec<u8>>| {
            let cap = max_ins[node];
            let ins_b = &tr.ins[node];
            let l = ins_b.len();
            let left = (l + 1) / 2;
            let right = l - left;
            let pad = cap - l;
            aseq.extend_from_slice(&ins_b[..left]);
            for _ in 0..pad {
                aseq.push(b'.');
            }
            aseq.extend_from_slice(&ins_b[left..left + right]);
            if let Some(pv) = pp.as_mut() {
                let p_b = &tr.ins_pp[node];
                if p_b.len() == l {
                    pv.extend_from_slice(&p_b[..left]);
                    for _ in 0..pad {
                        pv.push(b'.');
                    }
                    pv.extend_from_slice(&p_b[left..left + right]);
                } else {
                    for _ in 0..cap {
                        pv.push(b'.');
                    }
                }
            }
        };

        emit_ins(0, &mut aseq, &mut pp);
        for k in 1..=m {
            let c = tr.mat[k];
            aseq.push(if c == 0 { b'-' } else { c });
            if let Some(pv) = pp.as_mut() {
                let pc = tr.mat_pp[k];
                pv.push(if pc == 0 { b'.' } else { pc });
            }
            emit_ins(k, &mut aseq, &mut pp);
        }
        debug_assert_eq!(aseq.len(), alen);

        if let Some(pv) = &pp {
            for (col, &ch) in pv.iter().enumerate() {
                if let Some(v) = decode_pp_char(ch) {
                    pp_sum[col] += v;
                    pp_cnt[col] += 1;
                }
            }
        }
        seqs.push(MsaSeq { name: tr.name.clone(), desc: tr.desc.clone(), aseq, pp });
    }

    let pp_cons = if any_pp {
        let mut pc = vec![b'.'; alen];
        for col in 0..alen {
            if pp_cnt[col] > 0 {
                let avg = pp_sum[col] / pp_cnt[col] as f64;
                let v = avg + 0.05;
                pc[col] = if v >= 1.0 {
                    b'*'
                } else {
                    ((v * 10.0).floor() as u8).min(9) + b'0'
                };
            }
        }
        Some(pc)
    } else {
        None
    };

    Msa {
        name: msa_name.to_string(),
        desc: msa_desc.filter(|s| !s.is_empty()).map(|s| s.to_string()),
        alen,
        seqs,
        rf,
        pp_cons,
    }
}

#[inline]
fn decode_pp_char(c: u8) -> Option<f64> {
    match c {
        b'0'..=b'9' => Some((c - b'0') as f64 * 0.1),
        b'*' => Some(0.975),
        _ => None,
    }
}

/// Write an MSA in Stockholm 1.0 format (non-interleaved, matching HMMER 3.4 `-A` / `--chkali`).
pub fn write_stockholm<W: Write + ?Sized>(w: &mut W, msa: &Msa, prog: &str) -> io::Result<()> {
    writeln!(w, "# STOCKHOLM 1.0")?;
    writeln!(w, "#=GF ID {}", msa.name)?;
    if let Some(d) = &msa.desc {
        writeln!(w, "#=GF DE {d}")?;
    }
    writeln!(w, "#=GF AU {prog} (HMMER 3.4)")?;
    writeln!(w)?;

    let mut max_name = 12usize;
    for s in &msa.seqs {
        if s.name.len() > max_name {
            max_name = s.name.len();
        }
    }
    let gs_w = max_name;
    let mut wrote_gs = false;
    for s in &msa.seqs {
        if let Some(d) = &s.desc {
            writeln!(w, "#=GS {:<gs_w$} DE {d}", s.name)?;
            wrote_gs = true;
        }
    }
    if wrote_gs {
        writeln!(w)?;
    }

    // Column width for aligned block: max(name, "#=GR <name> PP", "#=GC PP_cons")
    let gr_w = max_name + 8; // "#=GR " (5) + name + " PP" (3)
    let col_w = gr_w.max(12);
    for s in &msa.seqs {
        writeln!(w, "{:<col_w$} {}", s.name, std::str::from_utf8(&s.aseq).unwrap_or(""))?;
        if let Some(pp) = &s.pp {
            let tag = format!("#=GR {} PP", s.name);
            writeln!(w, "{:<col_w$} {}", tag, std::str::from_utf8(pp).unwrap_or(""))?;
        }
    }
    if let Some(pc) = &msa.pp_cons {
        writeln!(w, "{:<col_w$} {}", "#=GC PP_cons", std::str::from_utf8(pc).unwrap_or(""))?;
    }
    writeln!(w, "{:<col_w$} {}", "#=GC RF", std::str::from_utf8(&msa.rf).unwrap_or(""))?;
    writeln!(w, "//")?;
    Ok(())
}

/// Digitize an aligned character: returns Some(0..20) for canonical amino acid, None for gap/ambig.
#[inline]
pub fn msa_digit(c: u8) -> Option<u8> {
    if c == b'-' || c == b'.' || c == b'~' || c == b'_' {
        return None;
    }
    let d = SEQ_INMAP[c as usize];
    if d < 20 {
        Some(d)
    } else {
        None
    }
}
