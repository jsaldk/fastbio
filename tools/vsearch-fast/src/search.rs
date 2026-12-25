//! Parallel global database searching (`--usearch_global`, `--search_exact`)
//! with `--blast6out`, `--userout`/`--userfields`, `--uc`, `--matched`, `--notmatched`,
//! `--dbmatched`, `--dbnotmatched`, and `--otutabout`.

use crate::align::{passes_align_filters, AlignParams, AlignResult, AlignWorkspace, CigarOp};
use crate::cli::{MaskMethod, Options, Strand};
use crate::dust::{apply_mask, DustWorkspace};
use crate::index::{CsrKmerIndex, KmerExtractor, VoteScratch};
use crate::io::{
    extract_sample_annotation, load_sequences, open_output, strip_size_from_label, write_fasta_seq,
    SeqDataset,
};
use crate::simd::{normalize_dna_into, revcomp_normalized_into};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as FmtWrite;
use std::io::Write;

#[derive(Clone)]
pub struct SearchHit {
    pub target_idx: usize,
    pub is_rev: bool,
    pub aln: AlignResult,
}

fn format_userfield(
    field: &str,
    q_label: &str,
    t_label: &str,
    hit: &SearchHit,
    opts: &Options,
    out: &mut String,
) {
    let aln = &hit.aln;
    let mut ibuf = itoa::Buffer::new();
    match field {
        "query" => out.push_str(q_label),
        "target" => out.push_str(t_label),
        "id" => {
            let _ = write!(out, "{:.1}", aln.identity_pct(opts.iddef));
        }
        "id0" => {
            let _ = write!(out, "{:.1}", aln.identity_pct(0));
        }
        "id1" => {
            let _ = write!(out, "{:.1}", aln.identity_pct(1));
        }
        "id2" => {
            let _ = write!(out, "{:.1}", aln.identity_pct(2));
        }
        "id3" => {
            let _ = write!(out, "{:.1}", aln.identity_pct(3));
        }
        "id4" => {
            let _ = write!(out, "{:.1}", aln.identity_pct(4));
        }
        "mid" => {
            let _ = write!(out, "{:.1}", aln.mid_pct());
        }
        "alnlen" => out.push_str(ibuf.format(aln.internal_cols())),
        "mism" => out.push_str(ibuf.format(aln.mismatches)),
        "gaps" => out.push_str(ibuf.format(aln.internal_gaps)),
        "opens" => out.push_str(ibuf.format(aln.internal_indels)),
        "exts" => out.push_str(ibuf.format(aln.internal_gaps.saturating_sub(aln.internal_indels))),
        "diffs" => out.push_str(ibuf.format(aln.mismatches + aln.internal_gaps)),
        "pairs" => out.push_str(ibuf.format(aln.matches + aln.mismatches)),
        "qlo" => out.push_str(if hit.is_rev {
            ibuf.format(aln.qlen)
        } else {
            "1"
        }),
        "qhi" => out.push_str(if hit.is_rev {
            "1"
        } else {
            ibuf.format(aln.qlen)
        }),
        "qilo" => out.push_str(ibuf.format(aln.left_term_q + 1)),
        "qihi" => out.push_str(ibuf.format(aln.qlen.saturating_sub(aln.right_term_q))),
        "tlo" => out.push('1'),
        "thi" => out.push_str(ibuf.format(aln.tlen)),
        "tilo" => out.push_str(ibuf.format(aln.left_term_t + 1)),
        "tihi" => out.push_str(ibuf.format(aln.tlen.saturating_sub(aln.right_term_t))),
        "ql" => out.push_str(ibuf.format(aln.qlen)),
        "tl" => out.push_str(ibuf.format(aln.tlen)),
        "qcov" => {
            let _ = write!(out, "{:.1}", aln.qcov_pct());
        }
        "tcov" => {
            let _ = write!(out, "{:.1}", aln.tcov_pct());
        }
        "evalue" => out.push_str("-1"),
        "bits" => out.push('0'),
        "raw" => out.push_str(ibuf.format(aln.score)),
        "caln" | "aln" => out.push_str(&aln.format_cigar(false)),
        "qstrand" => out.push(if hit.is_rev { '-' } else { '+' }),
        "tstrand" => out.push('+'),
        _ => out.push('*'),
    }
}

/// Write search results (`blast6out`, `userout`, `uc`, `matched`, `notmatched`, `dbmatched`, `dbnotmatched`, `otutabout`)
/// deterministically in exact query order.
pub fn emit_search_outputs(
    qds: &SeqDataset,
    db: &SeqDataset,
    results: &[Vec<SearchHit>],
    opts: &Options,
) -> Result<(), String> {
    let userfields_list: Vec<&str> = opts
        .userfields
        .as_deref()
        .map(|s| s.split('+').collect())
        .unwrap_or_default();

    // --blast6out
    if let Some(ref p) = opts.blast6out {
        let mut w = open_output(p)?;
        let mut buf = String::with_capacity(512 * 1024);
        let mut ibuf = itoa::Buffer::new();
        for (qidx, hits) in results.iter().enumerate() {
            let qlbl = String::from_utf8_lossy(qds.label(qidx, opts.notrunclabels));
            if hits.is_empty() {
                if opts.output_no_hits {
                    let _ = writeln!(buf, "{}\t*\t0.0\t0\t0\t0\t0\t0\t0\t0\t-1\t0", qlbl);
                    if buf.len() >= 512 * 1024 {
                        w.write_all(buf.as_bytes())
                            .map_err(|e| format!("Write error on '{}': {}", p, e))?;
                        buf.clear();
                    }
                }
                continue;
            }
            for hit in hits {
                let tlbl = String::from_utf8_lossy(db.label(hit.target_idx, opts.notrunclabels));
                let a = &hit.aln;
                let (qlo, qhi) = if hit.is_rev { (a.qlen, 1) } else { (1, a.qlen) };
                buf.push_str(&qlbl);
                buf.push('\t');
                buf.push_str(&tlbl);
                let _ = write!(buf, "\t{:.1}\t", a.identity_pct(opts.iddef));
                buf.push_str(ibuf.format(a.internal_cols()));
                buf.push('\t');
                buf.push_str(ibuf.format(a.mismatches));
                buf.push('\t');
                buf.push_str(ibuf.format(a.internal_indels));
                buf.push('\t');
                buf.push_str(ibuf.format(qlo));
                buf.push('\t');
                buf.push_str(ibuf.format(qhi));
                buf.push_str("\t1\t");
                buf.push_str(ibuf.format(a.tlen));
                buf.push_str("\t-1\t0\n");
                if buf.len() >= 512 * 1024 {
                    w.write_all(buf.as_bytes())
                        .map_err(|e| format!("Write error on '{}': {}", p, e))?;
                    buf.clear();
                }
            }
        }
        if !buf.is_empty() {
            w.write_all(buf.as_bytes())
                .map_err(|e| format!("Write error on '{}': {}", p, e))?;
        }
        w.flush()
            .map_err(|e| format!("Flush error on '{}': {}", p, e))?;
    }

    // --userout
    if let Some(ref p) = opts.userout {
        let mut w = open_output(p)?;
        let mut line = String::with_capacity(256);
        for (qidx, hits) in results.iter().enumerate() {
            let qlbl = String::from_utf8_lossy(qds.label(qidx, opts.notrunclabels));
            if hits.is_empty() {
                if opts.output_no_hits {
                    line.clear();
                    for (fi, &f) in userfields_list.iter().enumerate() {
                        if fi > 0 {
                            line.push('\t');
                        }
                        if f == "query" {
                            line.push_str(&qlbl);
                        } else {
                            line.push('*');
                        }
                    }
                    line.push('\n');
                    w.write_all(line.as_bytes())
                        .map_err(|e| format!("Write error on '{}': {}", p, e))?;
                }
                continue;
            }
            for hit in hits {
                let tlbl = String::from_utf8_lossy(db.label(hit.target_idx, opts.notrunclabels));
                line.clear();
                for (fi, &f) in userfields_list.iter().enumerate() {
                    if fi > 0 {
                        line.push('\t');
                    }
                    format_userfield(f, &qlbl, &tlbl, hit, opts, &mut line);
                }
                line.push('\n');
                w.write_all(line.as_bytes())
                    .map_err(|e| format!("Write error on '{}': {}", p, e))?;
            }
        }
        w.flush()
            .map_err(|e| format!("Flush error on '{}': {}", p, e))?;
    }

    // --uc
    if let Some(ref p) = opts.uc {
        let mut w = open_output(p)?;
        let mut line = String::with_capacity(256);
        for (qidx, hits) in results.iter().enumerate() {
            let qlbl = String::from_utf8_lossy(qds.label(qidx, opts.notrunclabels));
            if hits.is_empty() {
                line.clear();
                let _ = writeln!(line, "N\t*\t*\t*\t.\t*\t*\t*\t{}\t*", qlbl);
                w.write_all(line.as_bytes())
                    .map_err(|e| format!("Write error on '{}': {}", p, e))?;
            } else {
                let take_n = if opts.uc_allhits { hits.len() } else { 1 };
                for hit in hits.iter().take(take_n) {
                    let tlbl =
                        String::from_utf8_lossy(db.label(hit.target_idx, opts.notrunclabels));
                    let a = &hit.aln;
                    line.clear();
                    let _ = writeln!(
                        line,
                        "H\t{}\t{}\t{:.1}\t{}\t0\t0\t{}\t{}\t{}",
                        hit.target_idx,
                        a.qlen,
                        a.identity_pct(opts.iddef),
                        if hit.is_rev { '-' } else { '+' },
                        a.format_cigar(true),
                        qlbl,
                        tlbl
                    );
                    w.write_all(line.as_bytes())
                        .map_err(|e| format!("Write error on '{}': {}", p, e))?;
                }
            }
        }
        w.flush()
            .map_err(|e| format!("Flush error on '{}': {}", p, e))?;
    }

    // --matched / --notmatched
    if opts.matched.is_some() || opts.notmatched.is_some() {
        let mut w_m = match opts.matched.as_deref() {
            Some(p) => Some(open_output(p)?),
            None => None,
        };
        let mut w_nm = match opts.notmatched.as_deref() {
            Some(p) => Some(open_output(p)?),
            None => None,
        };
        let mut buf = Vec::with_capacity(1024);
        for (qidx, hits) in results.iter().enumerate() {
            let target_w = if !hits.is_empty() { &mut w_m } else { &mut w_nm };
            if let Some(ref mut w) = target_w {
                buf.clear();
                buf.push(b'>');
                buf.extend_from_slice(qds.label(qidx, opts.notrunclabels));
                buf.push(b'\n');
                let raw = qds.seq(qidx);
                if matches!(opts.qmask, crate::cli::MaskMethod::Dust) {
                    let mut masked: Vec<u8> = raw.iter().map(|&b| b.to_ascii_uppercase()).collect();
                    crate::dust::dust_mask_inplace(&mut masked, opts.hardmask);
                    write_fasta_seq(&mut buf, &masked, opts.fasta_width);
                } else {
                    write_fasta_seq(&mut buf, raw, opts.fasta_width);
                }
                w.write_all(&buf)
                    .map_err(|e| format!("Write error on matched/notmatched: {}", e))?;
            }
        }
        if let Some(ref mut w) = w_m {
            w.flush().map_err(|e| format!("Flush error: {}", e))?;
        }
        if let Some(ref mut w) = w_nm {
            w.flush().map_err(|e| format!("Flush error: {}", e))?;
        }
    }

    // --dbmatched / --dbnotmatched
    if opts.dbmatched.is_some() || opts.dbnotmatched.is_some() {
        let mut db_hits = vec![0u64; db.len()];
        for (qidx, hits) in results.iter().enumerate() {
            let qsz = qds.records[qidx].size;
            if let Some(first) = hits.first() {
                db_hits[first.target_idx] = db_hits[first.target_idx].saturating_add(qsz);
            }
        }
        let mut w_m = match opts.dbmatched.as_deref() {
            Some(p) => Some(open_output(p)?),
            None => None,
        };
        let mut w_nm = match opts.dbnotmatched.as_deref() {
            Some(p) => Some(open_output(p)?),
            None => None,
        };
        let mut buf = Vec::with_capacity(1024);
        let mut ibuf = itoa::Buffer::new();
        for (tid, &cnt) in db_hits.iter().enumerate().take(db.len()) {
            let target_w = if cnt > 0 { &mut w_m } else { &mut w_nm };
            if let Some(ref mut w) = target_w {
                buf.clear();
                buf.push(b'>');
                if opts.sizeout && cnt > 0 {
                    strip_size_from_label(db.label(tid, opts.notrunclabels), &mut buf);
                    buf.extend_from_slice(b";size=");
                    buf.extend_from_slice(ibuf.format(cnt).as_bytes());
                } else {
                    buf.extend_from_slice(db.label(tid, opts.notrunclabels));
                }
                buf.push(b'\n');
                write_fasta_seq(&mut buf, db.seq(tid), opts.fasta_width);
                w.write_all(&buf)
                    .map_err(|e| format!("Write error on dbmatched/dbnotmatched: {}", e))?;
            }
        }
        if let Some(ref mut w) = w_m {
            w.flush().map_err(|e| format!("Flush error: {}", e))?;
        }
        if let Some(ref mut w) = w_nm {
            w.flush().map_err(|e| format!("Flush error: {}", e))?;
        }
    }

    // --otutabout
    if let Some(ref p) = opts.otutabout {
        let mut samples: BTreeSet<String> = BTreeSet::new();
        // otu_name -> (sample -> count)
        let mut table: BTreeMap<String, BTreeMap<String, u64>> = BTreeMap::new();
        let mut stripped_buf = Vec::with_capacity(128);

        for (qidx, hits) in results.iter().enumerate() {
            if let Some(top) = hits.first() {
                let sample = extract_sample_annotation(qds.header_raw(qidx)).unwrap_or_else(|| {
                    stripped_buf.clear();
                    strip_size_from_label(qds.label(qidx, opts.notrunclabels), &mut stripped_buf);
                    String::from_utf8_lossy(&stripped_buf).into_owned()
                });
                samples.insert(sample.clone());

                stripped_buf.clear();
                strip_size_from_label(db.label(top.target_idx, opts.notrunclabels), &mut stripped_buf);
                let otu_id = String::from_utf8_lossy(&stripped_buf).into_owned();
                let qsz = qds.records[qidx].size;
                *table
                    .entry(otu_id)
                    .or_default()
                    .entry(sample)
                    .or_insert(0) += qsz;
            }
        }

        let sample_vec: Vec<String> = samples.into_iter().collect();
        let mut w = open_output(p)?;
        let mut line = String::with_capacity(256);
        line.push_str("#OTU ID");
        for s in &sample_vec {
            line.push('\t');
            line.push_str(s);
        }
        line.push('\n');
        w.write_all(line.as_bytes())
            .map_err(|e| format!("Write error on '{}': {}", p, e))?;

        let mut ibuf = itoa::Buffer::new();
        for (otu, row) in &table {
            line.clear();
            line.push_str(otu);
            for s in &sample_vec {
                line.push('\t');
                let cnt = row.get(s).copied().unwrap_or(0);
                line.push_str(ibuf.format(cnt));
            }
            line.push('\n');
            w.write_all(line.as_bytes())
                .map_err(|e| format!("Write error on '{}': {}", p, e))?;
        }
        w.flush()
            .map_err(|e| format!("Flush error on '{}': {}", p, e))?;
    }

    Ok(())
}

/// `--search_exact`: parallel hash-based exact database search (`--strand plus|both`).
pub fn run_search_exact(query_path: &str, opts: &Options) -> Result<(), String> {
    let db_path = opts
        .db
        .as_deref()
        .ok_or_else(|| "--search_exact requires --db FILENAME".to_string())?;
    let min_len = opts.effective_minseqlength();
    let parse_size = opts.sizein || opts.otutabout.is_some() || opts.dbmatched.is_some();

    let (res_q, res_db) = rayon::join(
        || load_sequences(query_path, opts.gzip_decompress, parse_size, true, true, min_len, opts.maxseqlength),
        || load_sequences(db_path, opts.gzip_decompress, parse_size, true, true, min_len, opts.maxseqlength),
    );
    let qds = res_q?;
    let db = res_db?;

    // Normalize DB sequences in parallel and build hash index
    let db_norm: Vec<Vec<u8>> = (0..db.len())
        .into_par_iter()
        .map(|i| {
            let mut v = Vec::with_capacity(db.seq(i).len());
            normalize_dna_into(db.seq(i), &mut v);
            v
        })
        .collect();

    let mut map: FxHashMap<&[u8], Vec<usize>> =
        FxHashMap::with_capacity_and_hasher(db.len(), Default::default());
    for (tid, seq) in db_norm.iter().enumerate() {
        map.entry(seq.as_slice()).or_default().push(tid);
    }

    let maxaccepts = if opts.maxaccepts == 0 {
        usize::MAX
    } else {
        opts.maxaccepts
    };
    let maxhits = if opts.maxhits == 0 {
        usize::MAX
    } else {
        opts.maxhits
    };
    let params = AlignParams::from_options(opts);

    let results: Vec<Vec<SearchHit>> = (0..qds.len())
        .into_par_iter()
        .map_init(
            || (Vec::with_capacity(512), Vec::with_capacity(512)),
            |(fwd, rc), qidx| {
                let mut hits = Vec::new();
                normalize_dna_into(qds.seq(qidx), fwd);
                let qlbl = qds.label(qidx, opts.notrunclabels);

                if let Some(tids) = map.get(fwd.as_slice()) {
                    for &tid in tids {
                        if opts.self_exclude && db.label(tid, opts.notrunclabels) == qlbl {
                            continue;
                        }
                        if opts.selfid {
                            continue;
                        }
                        let len = fwd.len();
                        hits.push(SearchHit {
                            target_idx: tid,
                            is_rev: false,
                            aln: AlignResult {
                                score: (len as i32) * params.match_score,
                                qlen: len,
                                tlen: len,
                                matches: len,
                                mismatches: 0,
                                internal_gaps: 0,
                                internal_indels: 0,
                                terminal_gaps: 0,
                                terminal_indels: 0,
                                left_term_q: 0,
                                right_term_q: 0,
                                left_term_t: 0,
                                right_term_t: 0,
                                cigar: vec![CigarOp::M(len as u32)],
                            },
                        });
                        if hits.len() >= maxaccepts {
                            break;
                        }
                    }
                }

                if opts.strand == Strand::Both {
                    revcomp_normalized_into(fwd, rc);
                    let mut rev_hits = 0usize;
                    if let Some(tids) = map.get(rc.as_slice()) {
                        for &tid in tids {
                            if opts.self_exclude && db.label(tid, opts.notrunclabels) == qlbl {
                                continue;
                            }
                            if opts.selfid {
                                continue;
                            }
                            let len = rc.len();
                            hits.push(SearchHit {
                                target_idx: tid,
                                is_rev: true,
                                aln: AlignResult {
                                    score: (len as i32) * params.match_score,
                                    qlen: len,
                                    tlen: len,
                                    matches: len,
                                    mismatches: 0,
                                    internal_gaps: 0,
                                    internal_indels: 0,
                                    terminal_gaps: 0,
                                    terminal_indels: 0,
                                    left_term_q: 0,
                                    right_term_q: 0,
                                    left_term_t: 0,
                                    right_term_t: 0,
                                    cigar: vec![CigarOp::M(len as u32)],
                                },
                            });
                            rev_hits += 1;
                            if rev_hits >= maxaccepts {
                                break;
                            }
                        }
                    }
                }

                if hits.len() > maxhits {
                    hits.truncate(maxhits);
                }
                hits
            },
        )
        .collect();

    emit_search_outputs(&qds, &db, &results, opts)
}

/// `--usearch_global`: parallel CSR k-mer indexed global alignment search.
pub fn run_usearch_global(query_path: &str, opts: &Options) -> Result<(), String> {
    let db_path = opts
        .db
        .as_deref()
        .ok_or_else(|| "--usearch_global requires --db FILENAME".to_string())?;
    let min_id = opts
        .id
        .ok_or_else(|| "--usearch_global requires --id REAL".to_string())?;
    let min_len = opts.effective_minseqlength();
    let parse_size = opts.sizein || opts.otutabout.is_some() || opts.dbmatched.is_some();

    let (res_q, res_db) = rayon::join(
        || load_sequences(query_path, opts.gzip_decompress, parse_size, true, true, min_len, opts.maxseqlength),
        || load_sequences(db_path, opts.gzip_decompress, parse_size, true, true, min_len, opts.maxseqlength),
    );
    let qds = res_q?;
    let db = res_db?;

    // Prepare normalized + masked DB sequences in parallel
    let db_norm: Vec<Vec<u8>> = (0..db.len())
        .into_par_iter()
        .map(|i| {
            let mut v = Vec::with_capacity(db.seq(i).len());
            normalize_dna_into(db.seq(i), &mut v);
            v
        })
        .collect();

    let db_masked_owned: Vec<Vec<u8>>;
    let db_masked: &[Vec<u8>] = if opts.dbmask == MaskMethod::None {
        &db_norm
    } else {
        db_masked_owned = (0..db.len())
            .into_par_iter()
            .map(|i| apply_mask(db.seq(i), opts.dbmask, opts.hardmask))
            .collect();
        &db_masked_owned
    };

    let index = CsrKmerIndex::build(db_masked, opts.wordlength);
    let params = AlignParams::from_options(opts);

    // Optional O(1) exact-match fast-path when maxaccepts == 1 and no self/maxid/top_hits_only restrictions
    let exact_fast_ok = opts.maxaccepts == 1
        && !opts.self_exclude
        && !opts.selfid
        && opts.maxid.is_none()
        && !opts.top_hits_only;
    let exact_db_map: FxHashMap<&[u8], usize> = if exact_fast_ok {
        let mut m = FxHashMap::with_capacity_and_hasher(db.len(), Default::default());
        for (tid, seq) in db_norm.iter().enumerate() {
            m.entry(seq.as_slice()).or_insert(tid);
        }
        m
    } else {
        FxHashMap::default()
    };

    let maxaccepts = if opts.maxaccepts == 0 {
        usize::MAX
    } else {
        opts.maxaccepts
    };
    let maxrejects = if opts.maxrejects == 0 {
        usize::MAX
    } else {
        opts.maxrejects
    };
    let maxhits = if opts.maxhits == 0 {
        usize::MAX
    } else {
        opts.maxhits
    };
    let cand_cap = if maxaccepts == usize::MAX || maxrejects == usize::MAX {
        0 // no truncation
    } else {
        (maxaccepts.saturating_add(maxrejects)).saturating_mul(2).max(64)
    };

    let results: Vec<Vec<SearchHit>> = (0..qds.len())
        .into_par_iter()
        .map_init(
            || {
                (
                    KmerExtractor::new(opts.wordlength),
                    VoteScratch::new(db.len()),
                    AlignWorkspace::new(),
                    DustWorkspace::new(),
                    Vec::<u32>::with_capacity(512),
                    Vec::<(u32, u16)>::with_capacity(256),
                    Vec::<u8>::with_capacity(512),
                    Vec::<u8>::with_capacity(512),
                    Vec::<u8>::with_capacity(512),
                    Vec::<u8>::with_capacity(512),
                )
            },
            |(ext, scratch, ws, dust_ws, q_kmers, cands, q_norm, q_rc, q_mask_buf, q_mask_rc_buf), qidx| {
                let raw_q = qds.seq(qidx);
                let qlbl = qds.label(qidx, opts.notrunclabels);
                normalize_dna_into(raw_q, q_norm);

                if exact_fast_ok {
                    if let Some(&tid) = exact_db_map.get(q_norm.as_slice()) {
                        let len = q_norm.len();
                        let aln = AlignResult {
                            score: (len as i32) * params.match_score,
                            qlen: len,
                            tlen: len,
                            matches: len,
                            mismatches: 0,
                            internal_gaps: 0,
                            internal_indels: 0,
                            terminal_gaps: 0,
                            terminal_indels: 0,
                            left_term_q: 0,
                            right_term_q: 0,
                            left_term_t: 0,
                            right_term_t: 0,
                            cigar: vec![CigarOp::M(len as u32)],
                        };
                        if passes_align_filters(&aln, q_norm, &db_norm[tid], opts) {
                            return vec![SearchHit {
                                target_idx: tid,
                                is_rev: false,
                                aln,
                            }];
                        }
                    }
                    if opts.strand == Strand::Both {
                        revcomp_normalized_into(q_norm, q_rc);
                        if let Some(&tid) = exact_db_map.get(q_rc.as_slice()) {
                            let len = q_rc.len();
                            let aln = AlignResult {
                                score: (len as i32) * params.match_score,
                                qlen: len,
                                tlen: len,
                                matches: len,
                                mismatches: 0,
                                internal_gaps: 0,
                                internal_indels: 0,
                                terminal_gaps: 0,
                                terminal_indels: 0,
                                left_term_q: 0,
                                right_term_q: 0,
                                left_term_t: 0,
                                right_term_t: 0,
                                cigar: vec![CigarOp::M(len as u32)],
                            };
                            if passes_align_filters(&aln, q_rc, &db_norm[tid], opts) {
                                return vec![SearchHit {
                                    target_idx: tid,
                                    is_rev: true,
                                    aln,
                                }];
                            }
                        }
                    }
                }

                let q_masked: &[u8] = if opts.qmask == MaskMethod::None {
                    q_norm.as_slice()
                } else {
                    dust_ws.apply_mask_into(raw_q, opts.qmask, opts.hardmask, q_mask_buf);
                    q_mask_buf.as_slice()
                };

                let mut all_hits: Vec<SearchHit> = Vec::new();
                let strands = if opts.strand == Strand::Both { 2 } else { 1 };

                for s_idx in 0..strands {
                    let is_rev = s_idx == 1;
                    let cur_norm: &[u8];
                    let cur_masked: &[u8] = if !is_rev {
                        cur_norm = q_norm.as_slice();
                        q_masked
                    } else {
                        revcomp_normalized_into(q_norm, q_rc);
                        cur_norm = q_rc.as_slice();
                        if opts.qmask == MaskMethod::None {
                            cur_norm
                        } else {
                            crate::simd::revcomp_into(q_masked, q_mask_rc_buf);
                            q_mask_rc_buf.as_slice()
                        }
                    };

                    ext.extract_unique(cur_masked, q_kmers);
                    if q_kmers.is_empty() {
                        continue;
                    }

                    scratch.query_csr(&index, q_kmers, opts.minwordmatches, cand_cap, cands);

                    let mut accepted = 0usize;
                    let mut rejected = 0usize;

                    for &(tid_u32, _shared) in cands.iter() {
                        let tid = tid_u32 as usize;
                        if opts.self_exclude && db.label(tid, opts.notrunclabels) == qlbl {
                            continue;
                        }
                        let t_seq = &db_norm[tid];
                        if opts.selfid && cur_norm == t_seq.as_slice() {
                            continue;
                        }
                        // Quick length-ratio filters before DP
                        let qlen = cur_norm.len();
                        let tlen = t_seq.len();
                        let qt = (qlen as f64) / (tlen.max(1) as f64);
                        if let Some(minqt) = opts.minqt {
                            if qt < minqt {
                                rejected += 1;
                                if rejected >= maxrejects {
                                    break;
                                }
                                continue;
                            }
                        }
                        if let Some(maxqt) = opts.maxqt {
                            if qt > maxqt {
                                rejected += 1;
                                if rejected >= maxrejects {
                                    break;
                                }
                                continue;
                            }
                        }
                        let sl = (qlen.min(tlen) as f64) / (qlen.max(tlen).max(1) as f64);
                        if let Some(minsl) = opts.minsl {
                            if sl < minsl {
                                rejected += 1;
                                if rejected >= maxrejects {
                                    break;
                                }
                                continue;
                            }
                        }
                        if let Some(maxsl) = opts.maxsl {
                            if sl > maxsl {
                                rejected += 1;
                                if rejected >= maxrejects {
                                    break;
                                }
                                continue;
                            }
                        }

                        // Exact length bound for iddef 1 / 4
                        if (opts.iddef == 1 || opts.iddef == 4) && sl + 1e-12 < min_id {
                            rejected += 1;
                            if rejected >= maxrejects {
                                break;
                            }
                            continue;
                        }

                        let aln = ws.align_global(cur_norm, t_seq, &params, min_id);
                        if passes_align_filters(&aln, cur_norm, t_seq, opts) {
                            all_hits.push(SearchHit {
                                target_idx: tid,
                                is_rev,
                                aln,
                            });
                            accepted += 1;
                            if accepted >= maxaccepts {
                                break;
                            }
                        } else {
                            rejected += 1;
                            if rejected >= maxrejects {
                                break;
                            }
                        }
                    }
                }

                // Sort accepted hits deterministically: descending identity, descending score, ascending target_idx
                all_hits.sort_by(|a, b| {
                    let ida = a.aln.identity_pct(opts.iddef);
                    let idb = b.aln.identity_pct(opts.iddef);
                    idb.total_cmp(&ida)
                        .then_with(|| b.aln.score.cmp(&a.aln.score))
                        .then_with(|| a.target_idx.cmp(&b.target_idx))
                });

                if opts.top_hits_only && !all_hits.is_empty() {
                    let best_id = all_hits[0].aln.identity_pct(opts.iddef);
                    all_hits.retain(|h| (h.aln.identity_pct(opts.iddef) - best_id).abs() < 1e-9);
                }

                if all_hits.len() > maxhits {
                    all_hits.truncate(maxhits);
                }

                all_hits
            },
        )
        .collect();

    emit_search_outputs(&qds, &db, &results, opts)
}
