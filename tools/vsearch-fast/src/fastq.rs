//! Parallel FASTQ/FASTA QC, filtering, paired-end merging, statistics,
//! reverse-complementation, and deterministic subsampling.

use crate::cli::Options;
use crate::io::{
    load_sequences, open_output, write_fasta_seq, write_formatted_header, SeqDataset, SeqFormat,
};
use crate::simd::{
    build_phred_ee_lut, count_mismatches_bounded, count_ns, revcomp_into, sum_expected_errors,
    MergeQualTables,
};
use rayon::prelude::*;
use std::fmt::Write as FmtWrite;
use std::io::Write;
use std::time::{SystemTime, UNIX_EPOCH};

/// Trim and evaluate a single read for `--fastq_filter` / `--fastx_filter`.
/// Returns `(passed, slice_start, slice_end, ee)` so discarded outputs also receive trimmed slices + EE.
fn eval_filter_read(
    seq: &[u8],
    qual: &[u8],
    is_fastq: bool,
    size: u64,
    opts: &Options,
    ee_lut: &[f64; 256],
) -> (bool, usize, usize, f64) {
    let len = seq.len();
    let start = opts.fastq_stripleft.min(len);
    let mut end = len.saturating_sub(opts.fastq_stripright);
    if end < start {
        end = start;
    }

    let mut passed = true;

    // Abundance filter
    if let Some(min_s) = opts.minsize {
        if size < min_s {
            passed = false;
        }
    }
    if let Some(max_s) = opts.maxsize {
        if size > max_s {
            passed = false;
        }
    }

    // --fastq_truncqual
    if is_fastq && end > start {
        if let Some(tq) = opts.fastq_truncqual {
            let min_ascii = (tq + opts.fastq_ascii).clamp(0, 255) as u8;
            if let Some(pos) = qual[start..end].iter().position(|&q| q <= min_ascii) {
                end = start + pos;
            }
        }
    }

    // --fastq_trunclen / --fastq_trunclen_keep
    if let Some(tl) = opts.fastq_trunclen {
        if end - start < tl {
            passed = false;
        } else {
            end = start + tl;
        }
    } else if let Some(tlk) = opts.fastq_trunclen_keep {
        if end - start > tlk {
            end = start + tlk;
        }
    }

    // --fastq_truncee
    if is_fastq && end > start {
        if let Some(max_trunc_ee) = opts.fastq_truncee {
            let mut acc = 0.0f64;
            for i in start..end {
                let p = ee_lut[qual[i] as usize];
                if acc + p > max_trunc_ee {
                    end = i;
                    break;
                }
                acc += p;
            }
        }
    }

    let eff_len = end - start;
    let min_len = opts.fastq_minlen.unwrap_or(1);
    if eff_len == 0 || eff_len < min_len {
        passed = false;
    }
    if let Some(max_len) = opts.fastq_maxlen {
        if eff_len > max_len {
            passed = false;
        }
    }

    let sub_seq = &seq[start..end];
    if let Some(max_ns) = opts.fastq_maxns {
        if count_ns(sub_seq) > max_ns {
            passed = false;
        }
    }

    let ee = if is_fastq && eff_len > 0 {
        sum_expected_errors(&qual[start..end], ee_lut)
    } else {
        0.0
    };

    if is_fastq && eff_len > 0 {
        if let Some(max_ee) = opts.fastq_maxee {
            if ee > max_ee {
                passed = false;
            }
        }
        if let Some(max_ee_rate) = opts.fastq_maxee_rate {
            if (ee / eff_len as f64) > max_ee_rate {
                passed = false;
            }
        }
    }

    (passed, start, end, ee)
}

#[derive(Default)]
struct FilterChunkOut {
    fa_pass: Vec<u8>,
    fq_pass: Vec<u8>,
    fa_disc: Vec<u8>,
    fq_disc: Vec<u8>,
    fa_pass_rev: Vec<u8>,
    fq_pass_rev: Vec<u8>,
    fa_disc_rev: Vec<u8>,
    fq_disc_rev: Vec<u8>,
}

pub fn run_fastq_filter(path: &str, allow_fasta: bool, opts: &Options) -> Result<(), String> {
    let parse_size =
        opts.sizein || opts.sizeout || opts.minsize.is_some() || opts.maxsize.is_some();
    let ds = load_sequences(
        path,
        opts.gzip_decompress,
        parse_size,
        allow_fasta,
        true,
        0,
        usize::MAX,
    )?;
    let rev_ds: Option<SeqDataset> = if let Some(ref rev_path) = opts.reverse {
        let r = load_sequences(
            rev_path,
            opts.gzip_decompress,
            parse_size,
            allow_fasta,
            true,
            0,
            usize::MAX,
        )?;
        if r.len() != ds.len() {
            return Err(format!(
                "Forward ({}) and reverse ({}) files have different record counts",
                ds.len(),
                r.len()
            ));
        }
        Some(r)
    } else {
        None
    };

    let is_fastq = ds.format == SeqFormat::Fastq;
    let ee_lut = build_phred_ee_lut(opts.fastq_ascii);
    let n = ds.len();

    let need_fa = opts.fastaout.is_some();
    let need_fq = opts.fastqout.is_some();
    let need_fa_d = opts.fastaout_discarded.is_some();
    let need_fq_d = opts.fastqout_discarded.is_some();
    let need_fa_r = opts.fastaout_rev.is_some();
    let need_fq_r = opts.fastqout_rev.is_some();
    let need_fa_dr = opts.fastaout_discarded_rev.is_some();
    let need_fq_dr = opts.fastqout_discarded_rev.is_some();

    if (need_fq || need_fq_d || need_fq_r || need_fq_dr) && !is_fastq {
        return Err("FASTQ output requested for FASTA input".to_string());
    }

    let relabeling =
        opts.relabel.is_some() || opts.relabel_self || opts.relabel_md5 || opts.relabel_sha1;

    let pass_ordinals: Option<Vec<usize>> = if relabeling {
        let flags: Vec<bool> = (0..n)
            .into_par_iter()
            .map(|idx| {
                let (f_ok, _, _, _) = eval_filter_read(
                    ds.seq(idx),
                    ds.qual(idx),
                    is_fastq,
                    ds.records[idx].size,
                    opts,
                    &ee_lut,
                );
                if !f_ok {
                    return false;
                }
                if let Some(ref rds) = rev_ds {
                    eval_filter_read(
                        rds.seq(idx),
                        rds.qual(idx),
                        rds.format == SeqFormat::Fastq,
                        rds.records[idx].size,
                        opts,
                        &ee_lut,
                    )
                    .0
                } else {
                    true
                }
            })
            .collect();
        let mut ords = vec![0usize; n];
        let mut c = 0usize;
        for i in 0..n {
            if flags[i] {
                c += 1;
                ords[i] = c;
            }
        }
        Some(ords)
    } else {
        None
    };

    let mut w_fa = opts.fastaout.as_deref().map(open_output).transpose()?;
    let mut w_fq = opts.fastqout.as_deref().map(open_output).transpose()?;
    let mut w_fa_d = opts.fastaout_discarded.as_deref().map(open_output).transpose()?;
    let mut w_fq_d = opts.fastqout_discarded.as_deref().map(open_output).transpose()?;
    let mut w_fa_r = opts.fastaout_rev.as_deref().map(open_output).transpose()?;
    let mut w_fq_r = opts.fastqout_rev.as_deref().map(open_output).transpose()?;
    let mut w_fa_dr = opts.fastaout_discarded_rev.as_deref().map(open_output).transpose()?;
    let mut w_fq_dr = opts.fastqout_discarded_rev.as_deref().map(open_output).transpose()?;

    let plain_header = !relabeling
        && !opts.xsize
        && !opts.xee
        && !opts.sizeout
        && !opts.eeout
        && !opts.fastq_eeout
        && opts.label_suffix.is_none();

    const MACRO_BATCH: usize = 8_192;
    let mut batch_base = 0usize;
    while batch_base < n {
        let batch_end = (batch_base + MACRO_BATCH).min(n);
        let batch_len = batch_end - batch_base;
        let sub_sz = (batch_len / (rayon::current_num_threads() * 2).max(1)).clamp(256, 4096);

        let chunks: Vec<FilterChunkOut> = (batch_base..batch_end)
            .into_par_iter()
            .step_by(sub_sz)
            .map(|start| {
                let end = (start + sub_sz).min(batch_end);
                let mut co = FilterChunkOut::default();
                let est = (end - start) * 200;
                if need_fa {
                    co.fa_pass.reserve(est);
                }
                if need_fq {
                    co.fq_pass.reserve(est * 2);
                }

                for idx in start..end {
                    let seq = ds.seq(idx);
                    let qual = ds.qual(idx);
                    let (f_ok, s, e, ee) = eval_filter_read(
                        seq,
                        qual,
                        is_fastq,
                        ds.records[idx].size,
                        opts,
                        &ee_lut,
                    );
                    let res_r = rev_ds.as_ref().map(|rds| {
                        eval_filter_read(
                            rds.seq(idx),
                            rds.qual(idx),
                            rds.format == SeqFormat::Fastq,
                            rds.records[idx].size,
                            opts,
                            &ee_lut,
                        )
                    });

                    let both_pass = f_ok && res_r.is_none_or(|x| x.0);
                    let ord = pass_ordinals.as_ref().map_or(idx + 1, |v| v[idx]);
                    let s_slice = &seq[s..e];
                    let q_slice = if is_fastq { &qual[s..e] } else { &[] };

                    if both_pass {
                        if need_fa {
                            co.fa_pass.push(b'>');
                            write_formatted_header(
                                &mut co.fa_pass,
                                ds.header_raw(idx),
                                s_slice,
                                ord,
                                ds.records[idx].size,
                                Some(ee),
                                opts,
                                false,
                                false,
                            );
                            co.fa_pass.push(b'\n');
                            write_fasta_seq(&mut co.fa_pass, s_slice, opts.fasta_width);
                        }
                        if need_fq {
                            co.fq_pass.push(b'@');
                            if plain_header {
                                co.fq_pass.extend_from_slice(ds.header_raw(idx));
                            } else {
                                write_formatted_header(
                                    &mut co.fq_pass,
                                    ds.header_raw(idx),
                                    s_slice,
                                    ord,
                                    ds.records[idx].size,
                                    Some(ee),
                                    opts,
                                    false,
                                    false,
                                );
                            }
                            co.fq_pass.push(b'\n');
                            co.fq_pass.extend_from_slice(s_slice);
                            co.fq_pass.extend_from_slice(b"\n+\n");
                            co.fq_pass.extend_from_slice(q_slice);
                            co.fq_pass.push(b'\n');
                        }
                        if let (Some(ref rds), Some((_, rs, re, ree))) = (&rev_ds, res_r) {
                            let rseq = &rds.seq(idx)[rs..re];
                            let rqual = if rds.format == SeqFormat::Fastq {
                                &rds.qual(idx)[rs..re]
                            } else {
                                &[]
                            };
                            if need_fa_r {
                                co.fa_pass_rev.push(b'>');
                                write_formatted_header(
                                    &mut co.fa_pass_rev,
                                    rds.header_raw(idx),
                                    rseq,
                                    ord,
                                    rds.records[idx].size,
                                    Some(ree),
                                    opts,
                                    false,
                                    false,
                                );
                                co.fa_pass_rev.push(b'\n');
                                write_fasta_seq(&mut co.fa_pass_rev, rseq, opts.fasta_width);
                            }
                            if need_fq_r {
                                co.fq_pass_rev.push(b'@');
                                write_formatted_header(
                                    &mut co.fq_pass_rev,
                                    rds.header_raw(idx),
                                    rseq,
                                    ord,
                                    rds.records[idx].size,
                                    Some(ree),
                                    opts,
                                    false,
                                    false,
                                );
                                co.fq_pass_rev.push(b'\n');
                                co.fq_pass_rev.extend_from_slice(rseq);
                                co.fq_pass_rev.extend_from_slice(b"\n+\n");
                                co.fq_pass_rev.extend_from_slice(rqual);
                                co.fq_pass_rev.push(b'\n');
                            }
                        }
                    } else {
                        if need_fa_d {
                            co.fa_disc.push(b'>');
                            write_formatted_header(
                                &mut co.fa_disc,
                                ds.header_raw(idx),
                                s_slice,
                                idx + 1,
                                ds.records[idx].size,
                                Some(ee),
                                opts,
                                false,
                                false,
                            );
                            co.fa_disc.push(b'\n');
                            write_fasta_seq(&mut co.fa_disc, s_slice, opts.fasta_width);
                        }
                        if need_fq_d {
                            co.fq_disc.push(b'@');
                            write_formatted_header(
                                &mut co.fq_disc,
                                ds.header_raw(idx),
                                s_slice,
                                idx + 1,
                                ds.records[idx].size,
                                Some(ee),
                                opts,
                                false,
                                false,
                            );
                            co.fq_disc.push(b'\n');
                            co.fq_disc.extend_from_slice(s_slice);
                            co.fq_disc.extend_from_slice(b"\n+\n");
                            co.fq_disc.extend_from_slice(q_slice);
                            co.fq_disc.push(b'\n');
                        }
                        if let (Some(ref rds), Some((_, rs, re, ree))) = (&rev_ds, res_r) {
                            let rseq = &rds.seq(idx)[rs..re];
                            let rqual = if rds.format == SeqFormat::Fastq {
                                &rds.qual(idx)[rs..re]
                            } else {
                                &[]
                            };
                            if need_fa_dr {
                                co.fa_disc_rev.push(b'>');
                                write_formatted_header(
                                    &mut co.fa_disc_rev,
                                    rds.header_raw(idx),
                                    rseq,
                                    idx + 1,
                                    rds.records[idx].size,
                                    Some(ree),
                                    opts,
                                    false,
                                    false,
                                );
                                co.fa_disc_rev.push(b'\n');
                                write_fasta_seq(&mut co.fa_disc_rev, rseq, opts.fasta_width);
                            }
                            if need_fq_dr {
                                co.fq_disc_rev.push(b'@');
                                write_formatted_header(
                                    &mut co.fq_disc_rev,
                                    rds.header_raw(idx),
                                    rseq,
                                    idx + 1,
                                    rds.records[idx].size,
                                    Some(ree),
                                    opts,
                                    false,
                                    false,
                                );
                                co.fq_disc_rev.push(b'\n');
                                co.fq_disc_rev.extend_from_slice(rseq);
                                co.fq_disc_rev.extend_from_slice(b"\n+\n");
                                co.fq_disc_rev.extend_from_slice(rqual);
                                co.fq_disc_rev.push(b'\n');
                            }
                        }
                    }
                }
                co
            })
            .collect();

        for ch in &chunks {
            if let Some(ref mut w) = w_fa {
                if !ch.fa_pass.is_empty() {
                    w.write_all(&ch.fa_pass).map_err(|e| format!("Write error: {}", e))?;
                }
            }
            if let Some(ref mut w) = w_fq {
                if !ch.fq_pass.is_empty() {
                    w.write_all(&ch.fq_pass).map_err(|e| format!("Write error: {}", e))?;
                }
            }
            if let Some(ref mut w) = w_fa_d {
                if !ch.fa_disc.is_empty() {
                    w.write_all(&ch.fa_disc).map_err(|e| format!("Write error: {}", e))?;
                }
            }
            if let Some(ref mut w) = w_fq_d {
                if !ch.fq_disc.is_empty() {
                    w.write_all(&ch.fq_disc).map_err(|e| format!("Write error: {}", e))?;
                }
            }
            if let Some(ref mut w) = w_fa_r {
                if !ch.fa_pass_rev.is_empty() {
                    w.write_all(&ch.fa_pass_rev).map_err(|e| format!("Write error: {}", e))?;
                }
            }
            if let Some(ref mut w) = w_fq_r {
                if !ch.fq_pass_rev.is_empty() {
                    w.write_all(&ch.fq_pass_rev).map_err(|e| format!("Write error: {}", e))?;
                }
            }
            if let Some(ref mut w) = w_fa_dr {
                if !ch.fa_disc_rev.is_empty() {
                    w.write_all(&ch.fa_disc_rev).map_err(|e| format!("Write error: {}", e))?;
                }
            }
            if let Some(ref mut w) = w_fq_dr {
                if !ch.fq_disc_rev.is_empty() {
                    w.write_all(&ch.fq_disc_rev).map_err(|e| format!("Write error: {}", e))?;
                }
            }
        }
        batch_base = batch_end;
    }

    for writer in [
        &mut w_fa,
        &mut w_fq,
        &mut w_fa_d,
        &mut w_fq_d,
        &mut w_fa_r,
        &mut w_fq_r,
        &mut w_fa_dr,
        &mut w_fq_dr,
    ]
    .into_iter()
    .flatten()
    {
        writer.flush().map_err(|e| format!("Flush error: {}", e))?;
    }

    Ok(())
}

/// Paired-end read merging (`--fastq_mergepairs` + `--reverse`) using AVX2/AVX-512
/// overlap mismatch counting + L1-resident Bayesian posterior quality LUTs.
pub fn run_fastq_mergepairs(fwd_path: &str, opts: &Options) -> Result<(), String> {
    let rev_path = opts
        .reverse
        .as_deref()
        .ok_or_else(|| "--fastq_mergepairs requires --reverse FILENAME".to_string())?;

    // Load forward and reverse files in parallel!
    let (res_f, res_r) = rayon::join(
        || load_sequences(fwd_path, opts.gzip_decompress, false, false, true, 0, usize::MAX),
        || load_sequences(rev_path, opts.gzip_decompress, false, false, true, 0, usize::MAX),
    );
    let fds = res_f?;
    let rds = res_r?;
    if fds.len() != rds.len() {
        return Err(format!(
            "Forward ({}) and reverse ({}) FASTQ files have different number of reads",
            fds.len(),
            rds.len()
        ));
    }

    let n = fds.len();
    let qtables = MergeQualTables::new(opts.fastq_qminout, opts.fastq_qmaxout, opts.fastq_asciiout);
    let ascii_in = opts.fastq_ascii;
    let ascii_out = opts.fastq_asciiout;
    let qmin_out = opts.fastq_qminout;
    let qmax_out = opts.fastq_qmaxout;
    let min_ovlen = opts.fastq_minovlen.max(1);
    let max_diffs = opts.fastq_maxdiffs;
    let max_diffpct = opts.fastq_maxdiffpct;
    let min_readlen = opts.fastq_minlen.unwrap_or(1);
    let allow_stagger = opts.fastq_allowmergestagger;

    #[derive(Default)]
    struct MergeChunkOut {
        fq: Vec<u8>,
        fa: Vec<u8>,
        ee_tab: Vec<u8>,
        nm_fq_f: Vec<u8>,
        nm_fq_r: Vec<u8>,
        nm_fa_f: Vec<u8>,
        nm_fa_r: Vec<u8>,
    }

    let need_fq = opts.fastqout.is_some();
    let need_fa = opts.fastaout.is_some();
    let need_ee = opts.eetabbedout.is_some();
    let need_nm_fq_f = opts.fastqout_notmerged_fwd.is_some();
    let need_nm_fq_r = opts.fastqout_notmerged_rev.is_some();
    let need_nm_fa_f = opts.fastaout_notmerged_fwd.is_some();
    let need_nm_fa_r = opts.fastaout_notmerged_rev.is_some();

    let mut w_fq = opts.fastqout.as_deref().map(open_output).transpose()?;
    let mut w_fa = opts.fastaout.as_deref().map(open_output).transpose()?;
    let mut w_ee = opts.eetabbedout.as_deref().map(open_output).transpose()?;
    let mut w_nm_fq_f = opts.fastqout_notmerged_fwd.as_deref().map(open_output).transpose()?;
    let mut w_nm_fq_r = opts.fastqout_notmerged_rev.as_deref().map(open_output).transpose()?;
    let mut w_nm_fa_f = opts.fastaout_notmerged_fwd.as_deref().map(open_output).transpose()?;
    let mut w_nm_fa_r = opts.fastaout_notmerged_rev.as_deref().map(open_output).transpose()?;

    let plain_header = opts.relabel.is_none()
        && !opts.relabel_self
        && !opts.relabel_md5
        && !opts.relabel_sha1
        && !opts.xsize
        && !opts.xee
        && !opts.sizeout
        && !opts.eeout
        && !opts.fastq_eeout
        && opts.label_suffix.is_none();

    const MACRO_BATCH: usize = 8_192;
    let mut batch_base = 0usize;
    while batch_base < n {
        let batch_end = (batch_base + MACRO_BATCH).min(n);
        let batch_len = batch_end - batch_base;
        let chunk_sz = (batch_len / (rayon::current_num_threads() * 2).max(1)).clamp(256, 2048);

        let chunks: Vec<MergeChunkOut> = (batch_base..batch_end)
            .into_par_iter()
            .step_by(chunk_sz)
            .map(|start| {
                let end = (start + chunk_sz).min(batch_end);
                let mut co = MergeChunkOut::default();
                let mut r2_rc_seq = Vec::with_capacity(512);
                let mut merged_seq = Vec::with_capacity(1024);
                let mut merged_qual = Vec::with_capacity(1024);
                let mut ee_line = String::with_capacity(64);

                for idx in start..end {
                    let raw_s1 = fds.seq(idx);
                    let raw_q1 = fds.qual(idx);
                    let raw_s2 = rds.seq(idx);
                    let raw_q2 = rds.qual(idx);

                    let mut len1 = raw_s1.len();
                    let mut len2 = raw_s2.len();

                    if let Some(tq) = opts.fastq_truncqual {
                        let min_a = (tq + ascii_in).clamp(0, 255) as u8;
                        if let Some(pos) = raw_q1[..len1].iter().position(|&q| q <= min_a) {
                            len1 = pos;
                        }
                        if let Some(pos) = raw_q2[..len2].iter().position(|&q| q <= min_a) {
                            len2 = pos;
                        }
                    }

                    let mut merged_ok = false;

                    if len1 >= min_readlen && len2 >= min_readlen && len1.min(len2) >= min_ovlen {
                        let s1 = &raw_s1[..len1];
                        let q1 = &raw_q1[..len1];
                        let s2 = &raw_s2[..len2];
                        let q2 = &raw_q2[..len2];

                        revcomp_into(s2, &mut r2_rc_seq);

                        let d_min: isize = if allow_stagger {
                            -((len2 - min_ovlen) as isize)
                        } else {
                            (len1 as isize - len2 as isize).max(0)
                        };
                        let d_max: isize = (len1 - min_ovlen) as isize;

                        let mut best_d: isize = 0;
                        let mut best_score: f64 = f64::NEG_INFINITY;
                        let mut second_best_score: f64 = f64::NEG_INFINITY;
                        let mut found = false;
                        let mut valid_hits = 0usize;

                        for d in d_min..=d_max {
                            let s1_start = d.max(0) as usize;
                            let s2_start = (-d).max(0) as usize;
                            let ov = (len1 - s1_start).min(len2 - s2_start);
                            if ov < min_ovlen {
                                continue;
                            }
                            if !allow_stagger && (s1_start + ov != len1 || s2_start != 0) {
                                continue;
                            }

                            // Tighten mismatch cap using score >= 5.0 <=> ov - 5*diffs >= 5 <=> diffs <= (ov - 5) / 5!
                            let pct_limit = ((ov as f64) * max_diffpct / 100.0).floor() as usize;
                            let score_limit = ov.saturating_sub(5) / 5;
                            let lim = max_diffs.min(pct_limit).min(score_limit);

                            let diffs = count_mismatches_bounded(
                                &s1[s1_start..s1_start + ov],
                                &r2_rc_seq[s2_start..s2_start + ov],
                                lim,
                            );
                            if diffs > lim {
                                continue;
                            }

                            let raw_score = (ov - diffs) as f64 - 4.0 * (diffs as f64);
                            // Only pay for per-base ee_ov if this candidate can contend for top-2!
                            if found && raw_score < second_best_score {
                                valid_hits += 1;
                                continue;
                            }

                            let mut ee_ov = 0.0f64;
                            for k in 0..ov {
                                let b1 = s1[s1_start + k] & !0x20;
                                let b2 = r2_rc_seq[s2_start + k] & !0x20;
                                let qi1 = (q1[s1_start + k] as i32 - ascii_in).clamp(0, 63) as usize;
                                let qi2 = (q2[len2 - 1 - (s2_start + k)] as i32 - ascii_in)
                                    .clamp(0, 63) as usize;
                                if b1 == b2 && b1 != b'N' {
                                    ee_ov += qtables.match_p[qi1][qi2];
                                } else {
                                    ee_ov += qtables.mismatch_p[qi1][qi2];
                                }
                            }
                            let score = raw_score - ee_ov;
                            if score < 5.0 {
                                continue;
                            }
                            valid_hits += 1;
                            if !found || score > best_score {
                                if found {
                                    second_best_score = best_score;
                                }
                                found = true;
                                best_score = score;
                                best_d = d;
                            } else if score > second_best_score {
                                second_best_score = score;
                            }
                        }

                        if valid_hits > 1 && (best_score - second_best_score) < 2.0 {
                            found = false;
                        }

                        if found {
                            let s1_start = best_d.max(0) as usize;
                            let s2_start = (-best_d).max(0) as usize;
                            let ov = (len1 - s1_start).min(len2 - s2_start);

                            merged_seq.clear();
                            merged_qual.clear();

                            let mut ee_fwd_tot = 0.0f64;
                            let mut ee_rev_tot = 0.0f64;
                            let mut obs_err_fwd = 0usize;
                            let mut obs_err_rev = 0usize;
                            let mut merged_ee = 0.0f64;

                            if s1_start > 0 {
                                for k in 0..s1_start {
                                    let b = s1[k];
                                    let qv = (q1[k] as i32 - ascii_in).clamp(0, 63);
                                    ee_fwd_tot += qtables.p_err[qv as usize];
                                    merged_seq.push(b);
                                    if (b & !0x20) == b'N' {
                                        merged_ee += qtables.p_err[0];
                                        merged_qual.push((qmin_out + ascii_out) as u8);
                                    } else {
                                        merged_ee += qtables.p_err[qv as usize];
                                        merged_qual.push((qv.clamp(qmin_out, qmax_out) + ascii_out) as u8);
                                    }
                                }
                            }

                            for k in 0..ov {
                                let b1 = s1[s1_start + k];
                                let b2 = r2_rc_seq[s2_start + k];
                                let qi1 = (q1[s1_start + k] as i32 - ascii_in).clamp(0, 63) as usize;
                                let qi2 = (q2[len2 - 1 - (s2_start + k)] as i32 - ascii_in)
                                    .clamp(0, 63) as usize;
                                ee_fwd_tot += qtables.p_err[qi1];
                                ee_rev_tot += qtables.p_err[qi2];

                                let u1 = b1 & !0x20;
                                let u2 = b2 & !0x20;
                                if u1 == u2 && u1 != b'N' {
                                    merged_seq.push(b1);
                                    merged_qual.push(qtables.match_q[qi1][qi2]);
                                    merged_ee += qtables.match_p[qi1][qi2];
                                } else if u1 == b'N' && u2 != b'N' {
                                    merged_seq.push(b2);
                                    merged_qual.push(
                                        (qi2 as i32).clamp(qmin_out, qmax_out) as u8 + ascii_out as u8,
                                    );
                                    merged_ee += qtables.p_err[qi2];
                                    obs_err_fwd += 1;
                                } else if u2 == b'N' && u1 != b'N' {
                                    merged_seq.push(b1);
                                    merged_qual.push(
                                        (qi1 as i32).clamp(qmin_out, qmax_out) as u8 + ascii_out as u8,
                                    );
                                    merged_ee += qtables.p_err[qi1];
                                    obs_err_rev += 1;
                                } else if qi1 > qi2 {
                                    merged_seq.push(b1);
                                    merged_qual.push(qtables.mismatch_q[qi1][qi2]);
                                    merged_ee += qtables.mismatch_p[qi1][qi2];
                                    obs_err_rev += 1;
                                } else {
                                    merged_seq.push(b2);
                                    merged_qual.push(qtables.mismatch_q[qi1][qi2]);
                                    merged_ee += qtables.mismatch_p[qi1][qi2];
                                    obs_err_fwd += 1;
                                }
                            }

                            if s2_start + ov < len2 && s1_start + ov == len1 {
                                let r_start = s2_start + ov;
                                for k in r_start..len2 {
                                    let b = r2_rc_seq[k];
                                    let qv = (q2[len2 - 1 - k] as i32 - ascii_in).clamp(0, 63);
                                    ee_rev_tot += qtables.p_err[qv as usize];
                                    merged_seq.push(b);
                                    if (b & !0x20) == b'N' {
                                        merged_ee += qtables.p_err[0];
                                        merged_qual.push((qmin_out + ascii_out) as u8);
                                    } else {
                                        merged_ee += qtables.p_err[qv as usize];
                                        merged_qual.push((qv.clamp(qmin_out, qmax_out) + ascii_out) as u8);
                                    }
                                }
                            }

                            let mlen = merged_seq.len();
                            let mut pass_post = true;
                            if let Some(min_ml) = opts.fastq_minmergelen {
                                if mlen < min_ml {
                                    pass_post = false;
                                }
                            }
                            if let Some(max_ml) = opts.fastq_maxmergelen {
                                if mlen > max_ml {
                                    pass_post = false;
                                }
                            }
                            if let Some(max_ns) = opts.fastq_maxns {
                                if count_ns(&merged_seq) > max_ns {
                                    pass_post = false;
                                }
                            }
                            if let Some(max_ee) = opts.fastq_maxee {
                                if merged_ee > max_ee {
                                    pass_post = false;
                                }
                            }

                            if pass_post {
                                merged_ok = true;
                                if need_fq {
                                    co.fq.push(b'@');
                                    if plain_header {
                                        co.fq.extend_from_slice(fds.header_raw(idx));
                                    } else {
                                        write_formatted_header(
                                            &mut co.fq,
                                            fds.header_raw(idx),
                                            &merged_seq,
                                            idx + 1,
                                            1,
                                            Some(merged_ee),
                                            opts,
                                            false,
                                            false,
                                        );
                                    }
                                    co.fq.push(b'\n');
                                    co.fq.extend_from_slice(&merged_seq);
                                    co.fq.extend_from_slice(b"\n+\n");
                                    co.fq.extend_from_slice(&merged_qual);
                                    co.fq.push(b'\n');
                                }
                                if need_fa {
                                    co.fa.push(b'>');
                                    write_formatted_header(
                                        &mut co.fa,
                                        fds.header_raw(idx),
                                        &merged_seq,
                                        idx + 1,
                                        1,
                                        Some(merged_ee),
                                        opts,
                                        false,
                                        false,
                                    );
                                    co.fa.push(b'\n');
                                    write_fasta_seq(&mut co.fa, &merged_seq, opts.fasta_width);
                                }
                                if need_ee {
                                    ee_line.clear();
                                    let _ = writeln!(
                                        &mut ee_line,
                                        "{:.2}\t{:.2}\t{}\t{}",
                                        ee_fwd_tot, ee_rev_tot, obs_err_fwd, obs_err_rev
                                    );
                                    co.ee_tab.extend_from_slice(ee_line.as_bytes());
                                }
                            }
                        }
                    }

                    if !merged_ok {
                        if need_nm_fq_f {
                            co.nm_fq_f.push(b'@');
                            co.nm_fq_f.extend_from_slice(fds.header_raw(idx));
                            co.nm_fq_f.push(b'\n');
                            co.nm_fq_f.extend_from_slice(raw_s1);
                            co.nm_fq_f.extend_from_slice(b"\n+\n");
                            co.nm_fq_f.extend_from_slice(raw_q1);
                            co.nm_fq_f.push(b'\n');
                        }
                        if need_nm_fq_r {
                            co.nm_fq_r.push(b'@');
                            co.nm_fq_r.extend_from_slice(rds.header_raw(idx));
                            co.nm_fq_r.push(b'\n');
                            co.nm_fq_r.extend_from_slice(raw_s2);
                            co.nm_fq_r.extend_from_slice(b"\n+\n");
                            co.nm_fq_r.extend_from_slice(raw_q2);
                            co.nm_fq_r.push(b'\n');
                        }
                        if need_nm_fa_f {
                            co.nm_fa_f.push(b'>');
                            co.nm_fa_f.extend_from_slice(fds.header_raw(idx));
                            co.nm_fa_f.push(b'\n');
                            write_fasta_seq(&mut co.nm_fa_f, raw_s1, opts.fasta_width);
                        }
                        if need_nm_fa_r {
                            co.nm_fa_r.push(b'>');
                            co.nm_fa_r.extend_from_slice(rds.header_raw(idx));
                            co.nm_fa_r.push(b'\n');
                            write_fasta_seq(&mut co.nm_fa_r, raw_s2, opts.fasta_width);
                        }
                    }
                }
                co
            })
            .collect();

        for ch in &chunks {
            if let Some(ref mut w) = w_fq {
                if !ch.fq.is_empty() {
                    w.write_all(&ch.fq).map_err(|e| format!("Write error: {}", e))?;
                }
            }
            if let Some(ref mut w) = w_fa {
                if !ch.fa.is_empty() {
                    w.write_all(&ch.fa).map_err(|e| format!("Write error: {}", e))?;
                }
            }
            if let Some(ref mut w) = w_ee {
                if !ch.ee_tab.is_empty() {
                    w.write_all(&ch.ee_tab).map_err(|e| format!("Write error: {}", e))?;
                }
            }
            if let Some(ref mut w) = w_nm_fq_f {
                if !ch.nm_fq_f.is_empty() {
                    w.write_all(&ch.nm_fq_f).map_err(|e| format!("Write error: {}", e))?;
                }
            }
            if let Some(ref mut w) = w_nm_fq_r {
                if !ch.nm_fq_r.is_empty() {
                    w.write_all(&ch.nm_fq_r).map_err(|e| format!("Write error: {}", e))?;
                }
            }
            if let Some(ref mut w) = w_nm_fa_f {
                if !ch.nm_fa_f.is_empty() {
                    w.write_all(&ch.nm_fa_f).map_err(|e| format!("Write error: {}", e))?;
                }
            }
            if let Some(ref mut w) = w_nm_fa_r {
                if !ch.nm_fa_r.is_empty() {
                    w.write_all(&ch.nm_fa_r).map_err(|e| format!("Write error: {}", e))?;
                }
            }
        }
        batch_base = batch_end;
    }

    for writer in [
        &mut w_fq,
        &mut w_fa,
        &mut w_ee,
        &mut w_nm_fq_f,
        &mut w_nm_fq_r,
        &mut w_nm_fa_f,
        &mut w_nm_fa_r,
    ]
    .into_iter()
    .flatten()
    {
        writer.flush().map_err(|e| format!("Flush error: {}", e))?;
    }

    Ok(())
}

/// `--fastq_stats`: parallel histogram accumulation + exact VSEARCH summary tables.
pub fn run_fastq_stats(path: &str, opts: &Options) -> Result<(), String> {
    let ds = load_sequences(
        path,
        opts.gzip_decompress,
        false,
        false,
        true,
        0,
        usize::MAX,
    )?;

    let n = ds.len();
    let max_len = (0..n)
        .into_par_iter()
        .map(|i| ds.records[i].seq_len as usize)
        .max()
        .unwrap_or(0);

    let ascii = opts.fastq_ascii;
    let ee_lut = build_phred_ee_lut(ascii);

    struct StatsAcc {
        len_hist: Vec<u64>,
        q_hist: [u64; 128],
        pos_count: Vec<u64>,
        pos_q_sum: Vec<u64>,
        pos_p_sum: Vec<f64>,
        pos_ee_sum: Vec<f64>,
        pos_ee_le: Vec<[u64; 4]>,  // cutoffs: 1.0, 0.5, 0.25, 0.10
        pos_q_ge: Vec<[u64; 4]>,   // trunc at first Q < 5, 10, 15, 20
        total_bases: u64,
    }

    impl StatsAcc {
        fn new(max_len: usize) -> Self {
            Self {
                len_hist: vec![0; max_len + 1],
                q_hist: [0; 128],
                pos_count: vec![0; max_len],
                pos_q_sum: vec![0; max_len],
                pos_p_sum: vec![0.0; max_len],
                pos_ee_sum: vec![0.0; max_len],
                pos_ee_le: vec![[0; 4]; max_len],
                pos_q_ge: vec![[0; 4]; max_len],
                total_bases: 0,
            }
        }

        fn merge(&mut self, other: Self) {
            for (a, b) in self.len_hist.iter_mut().zip(other.len_hist.iter()) {
                *a += *b;
            }
            for (a, b) in self.q_hist.iter_mut().zip(other.q_hist.iter()) {
                *a += *b;
            }
            for i in 0..self.pos_count.len() {
                self.pos_count[i] += other.pos_count[i];
                self.pos_q_sum[i] += other.pos_q_sum[i];
                self.pos_p_sum[i] += other.pos_p_sum[i];
                self.pos_ee_sum[i] += other.pos_ee_sum[i];
                for k in 0..4 {
                    self.pos_ee_le[i][k] += other.pos_ee_le[i][k];
                    self.pos_q_ge[i][k] += other.pos_q_ge[i][k];
                }
            }
            self.total_bases += other.total_bases;
        }
    }

    let chunk_sz = (n / (rayon::current_num_threads() * 4).max(1)).clamp(256, 8192);
    let acc = (0..n)
        .into_par_iter()
        .step_by(chunk_sz)
        .map(|start| {
            let end = (start + chunk_sz).min(n);
            let mut local = StatsAcc::new(max_len);
            for idx in start..end {
                let q = ds.qual(idx);
                let l = q.len();
                local.len_hist[l] += 1;
                local.total_bases += l as u64;
                let mut ee = 0.0f64;
                let mut alive_q = [true; 4];
                const Q_THRESH: [i32; 4] = [5, 10, 15, 20];
                const EE_CUTS: [f64; 4] = [1.0, 0.5, 0.25, 0.10];

                for (pos, &qb) in q.iter().enumerate() {
                    let qv = (qb as i32 - ascii).clamp(0, 127);
                    local.q_hist[qv as usize] += 1;
                    let p = ee_lut[qb as usize];
                    ee += p;
                    local.pos_count[pos] += 1;
                    local.pos_q_sum[pos] += qv as u64;
                    local.pos_p_sum[pos] += p;
                    local.pos_ee_sum[pos] += ee;
                    for k in 0..4 {
                        if ee <= EE_CUTS[k] {
                            local.pos_ee_le[pos][k] += 1;
                        }
                        if qv < Q_THRESH[k] {
                            alive_q[k] = false;
                        }
                        if alive_q[k] {
                            local.pos_q_ge[pos][k] += 1;
                        }
                    }
                }
            }
            local
        })
        .reduce(|| StatsAcc::new(max_len), |mut a, b| {
            a.merge(b);
            a
        });

    let mut report = String::with_capacity(16384);
    let _ = writeln!(report, "Read length distribution");
    let _ = writeln!(report, "      L           N      Pct   AccPct");
    let _ = writeln!(report, "-------  ----------  -------  -------");
    let n_f = (n.max(1)) as f64;
    let mut acc_n = 0u64;
    for l in (0..=max_len).rev() {
        let cnt = acc.len_hist[l];
        if cnt > 0 {
            acc_n += cnt;
            let pct = 100.0 * (cnt as f64) / n_f;
            let acc_pct = 100.0 * (acc_n as f64) / n_f;
            let _ = writeln!(
                report,
                "{:>7}  {:>10}  {:>6.1}%  {:>6.1}%",
                l, cnt, pct, acc_pct
            );
        }
    }

    let _ = writeln!(report);
    let _ = writeln!(report, "Q score distribution");
    let _ = writeln!(report, "ASCII    Q       Pe           N      Pct   AccPct");
    let _ = writeln!(report, "-----  ---  -------  ----------  -------  -------");
    let bases_f = (acc.total_bases.max(1)) as f64;
    let mut acc_q = 0u64;
    for qv in (0..128usize).rev() {
        let cnt = acc.q_hist[qv];
        if cnt > 0 {
            acc_q += cnt;
            let ch = ((qv as i32 + ascii).clamp(33, 126) as u8) as char;
            let pe = 10.0f64.powf(-(qv as f64) / 10.0);
            let pct = 100.0 * (cnt as f64) / bases_f;
            let acc_pct = 100.0 * (acc_q as f64) / bases_f;
            let _ = writeln!(
                report,
                "{:>5}  {:>3}  {:>7.5}  {:>10}  {:>6.1}%  {:>6.1}%",
                ch, qv, pe, cnt, pct, acc_pct
            );
        }
    }

    let _ = writeln!(report);
    let _ = writeln!(
        report,
        "    L  PctRecs  AvgQ  P(AvgQ)      AvgP  AvgEE       Rate   RatePct"
    );
    let _ = writeln!(
        report,
        "-----  -------  ----  -------  --------  -----  ---------  --------"
    );
    for pos in 1..max_len {
        let cnt = acc.pos_count[pos];
        if cnt == 0 {
            continue;
        }
        let c_f = cnt as f64;
        let pct_recs = 100.0 * c_f / n_f;
        let avg_q = (acc.pos_q_sum[pos] as f64) / c_f;
        let p_avg_q = 10.0f64.powf(-avg_q / 10.0);
        let avg_p = acc.pos_p_sum[pos] / c_f;
        let avg_ee = acc.pos_ee_sum[pos] / c_f;
        let rate = avg_ee / ((pos + 1) as f64);
        let _ = writeln!(
            report,
            "{:>5}  {:>6.1}%  {:>4.1}  {:>7.5}  {:>8.6}  {:>5.2}  {:>9.6}  {:>7.3}%",
            pos + 1,
            pct_recs,
            avg_q,
            p_avg_q,
            avg_p,
            avg_ee,
            rate,
            rate * 100.0
        );
    }

    let _ = writeln!(report);
    let _ = writeln!(
        report,
        "    L   1.0000   0.5000   0.2500   0.1000   1.0000   0.5000   0.2500   0.1000"
    );
    let _ = writeln!(
        report,
        "-----  -------  -------  -------  -------  -------  -------  -------  -------"
    );
    for pos in (0..max_len).rev() {
        let c = acc.pos_ee_le[pos];
        let _ = writeln!(
            report,
            "{:>5}  {:>7}  {:>7}  {:>7}  {:>7}  {:>6.2}%  {:>6.2}%  {:>6.2}%  {:>6.2}%",
            pos + 1,
            c[0],
            c[1],
            c[2],
            c[3],
            100.0 * (c[0] as f64) / n_f,
            100.0 * (c[1] as f64) / n_f,
            100.0 * (c[2] as f64) / n_f,
            100.0 * (c[3] as f64) / n_f,
        );
    }

    let _ = writeln!(report);
    let _ = writeln!(report, "Truncate at first Q");
    let _ = writeln!(report, "  Len     Q=5    Q=10    Q=15    Q=20");
    let _ = writeln!(report, "-----  ------  ------  ------  ------");
    for pos in (max_len / 2..max_len).rev() {
        let c = acc.pos_q_ge[pos];
        let _ = writeln!(
            report,
            "{:>5}  {:>5.1}%  {:>5.1}%  {:>5.1}%  {:>5.1}%",
            pos + 1,
            100.0 * (c[0] as f64) / n_f,
            100.0 * (c[1] as f64) / n_f,
            100.0 * (c[2] as f64) / n_f,
            100.0 * (c[3] as f64) / n_f,
        );
    }

    let avg_len = (acc.total_bases as f64) / n_f;
    let _ = writeln!(report);
    let _ = writeln!(report, "{:>10}  Recs ({:.1}M), 0 too long", n, (n as f64) / 1e6);
    let _ = writeln!(report, "{:>10.1}  Avg length", avg_len);
    let _ = writeln!(report, "{:>9.1}M  Bases", (acc.total_bases as f64) / 1e6);

    let out_target = opts.output.as_deref().or(opts.log_file.as_deref());
    if let Some(p) = out_target {
        let mut w = open_output(p)?;
        w.write_all(report.as_bytes())
            .map_err(|e| format!("Write error on '{}': {}", p, e))?;
        w.flush()
            .map_err(|e| format!("Flush error on '{}': {}", p, e))?;
    } else if !opts.quiet {
        eprint!("{}", report);
    }
    Ok(())
}

/// `--fastx_revcomp`: parallel SIMD reverse complement for FASTA & FASTQ.
pub fn run_fastx_revcomp(path: &str, opts: &Options) -> Result<(), String> {
    let min_len = opts.effective_minseqlength();
    let ds = load_sequences(
        path,
        opts.gzip_decompress,
        false,
        true,
        true,
        min_len,
        opts.maxseqlength,
    )?;

    let is_fastq = ds.format == SeqFormat::Fastq;
    if opts.fastqout.is_some() && !is_fastq {
        return Err("--fastqout requires FASTQ input".to_string());
    }

    let n = ds.len();
    let need_fa = opts.fastaout.is_some();
    let need_fq = opts.fastqout.is_some();
    let mut w_fa = opts.fastaout.as_deref().map(open_output).transpose()?;
    let mut w_fq = opts.fastqout.as_deref().map(open_output).transpose()?;

    const MACRO_BATCH: usize = 32_768;
    let mut batch_base = 0usize;
    while batch_base < n {
        let batch_end = (batch_base + MACRO_BATCH).min(n);
        let batch_len = batch_end - batch_base;
        let sub_sz = (batch_len / (rayon::current_num_threads() * 2).max(1)).clamp(256, 4096);

        let chunks: Vec<(Vec<u8>, Vec<u8>)> = (batch_base..batch_end)
            .into_par_iter()
            .step_by(sub_sz)
            .map(|start| {
                let end = (start + sub_sz).min(batch_end);
                let mut fa = Vec::new();
                let mut fq = Vec::new();
                if need_fa {
                    fa.reserve((end - start) * 200);
                }
                if need_fq {
                    fq.reserve((end - start) * 400);
                }
                let mut rc_seq = Vec::with_capacity(512);
                for idx in start..end {
                    let seq = ds.seq(idx);
                    revcomp_into(seq, &mut rc_seq);
                    if need_fa {
                        fa.push(b'>');
                        write_formatted_header(
                            &mut fa,
                            ds.header_raw(idx),
                            &rc_seq,
                            idx + 1,
                            1,
                            None,
                            opts,
                            false,
                            false,
                        );
                        fa.push(b'\n');
                        write_fasta_seq(&mut fa, &rc_seq, opts.fasta_width);
                    }
                    if need_fq {
                        fq.push(b'@');
                        write_formatted_header(
                            &mut fq,
                            ds.header_raw(idx),
                            &rc_seq,
                            idx + 1,
                            1,
                            None,
                            opts,
                            false,
                            false,
                        );
                        fq.push(b'\n');
                        fq.extend_from_slice(&rc_seq);
                        fq.extend_from_slice(b"\n+\n");
                        fq.extend(ds.qual(idx).iter().rev().copied());
                        fq.push(b'\n');
                    }
                }
                (fa, fq)
            })
            .collect();

        for (fa, fq) in &chunks {
            if let Some(ref mut w) = w_fa {
                if !fa.is_empty() {
                    w.write_all(fa).map_err(|e| format!("Write error: {}", e))?;
                }
            }
            if let Some(ref mut w) = w_fq {
                if !fq.is_empty() {
                    w.write_all(fq).map_err(|e| format!("Write error: {}", e))?;
                }
            }
        }
        batch_base = batch_end;
    }

    if let Some(ref mut w) = w_fa {
        w.flush().map_err(|e| format!("Flush error: {}", e))?;
    }
    if let Some(ref mut w) = w_fq {
        w.flush().map_err(|e| format!("Flush error: {}", e))?;
    }
    Ok(())
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        let s = if seed == 0 {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x9E3779B97F4A7C15)
        } else {
            seed
        };
        Self(s)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn gen_range(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

/// `--fastx_subsample`: deterministic without-replacement subsampling preserving input order.
pub fn run_fastx_subsample(path: &str, opts: &Options) -> Result<(), String> {
    if opts.sample_size.is_none() && opts.sample_pct.is_none() {
        return Err("--fastx_subsample requires --sample_size or --sample_pct".to_string());
    }
    let min_len = opts.effective_minseqlength();
    let ds = load_sequences(
        path,
        opts.gzip_decompress,
        opts.sizein,
        true,
        true,
        min_len,
        opts.maxseqlength,
    )?;

    let is_fastq = ds.format == SeqFormat::Fastq;
    if (opts.fastqout.is_some() || opts.fastqout_discarded.is_some()) && !is_fastq {
        return Err("--fastqout requires FASTQ input".to_string());
    }

    let n = ds.len();
    let total_mass: usize = if opts.sizein {
        ds.records.iter().map(|r| r.size as usize).sum()
    } else {
        n
    };

    let target_k: usize = if let Some(sz) = opts.sample_size {
        sz.min(total_mass)
    } else {
        let pct = opts.sample_pct.unwrap().clamp(0.0, 100.0);
        ((total_mass as f64) * pct / 100.0).round() as usize
    };

    let mut rng = SplitMix64::new(opts.randseed);
    let mut kept_counts = vec![0u64; n];

    if !opts.sizein {
        // Exact Floyd / partial Fisher-Yates without-replacement sampling of `target_k` from `0..n`
        let mut pool: Vec<usize> = (0..n).collect();
        for i in 0..target_k {
            let j = i + rng.gen_range(n - i);
            pool.swap(i, j);
            kept_counts[pool[i]] = 1;
        }
    } else {
        // Abundance-weighted without-replacement sampling via sequential hypergeometric/reservoir
        let mut remaining_mass = total_mass;
        let mut remaining_need = target_k;
        for (idx, slot) in kept_counts.iter_mut().enumerate().take(n) {
            let sz = ds.records[idx].size as usize;
            let mut take = 0u64;
            for _ in 0..sz {
                if remaining_need == 0 || remaining_mass == 0 {
                    break;
                }
                if rng.gen_range(remaining_mass) < remaining_need {
                    take += 1;
                    remaining_need -= 1;
                }
                remaining_mass -= 1;
            }
            *slot = take;
        }
    }

    let mut fa = Vec::new();
    let mut fq = Vec::new();
    let mut fa_d = Vec::new();
    let mut fq_d = Vec::new();
    let mut kept_ord = 0usize;
    let mut disc_ord = 0usize;

    for (idx, &k) in kept_counts.iter().enumerate().take(n) {
        let seq = ds.seq(idx);
        let qual = ds.qual(idx);
        let orig = ds.records[idx].size;

        if k > 0 {
            kept_ord += 1;
            if opts.fastaout.is_some() {
                fa.push(b'>');
                write_formatted_header(
                    &mut fa,
                    ds.header_raw(idx),
                    seq,
                    kept_ord,
                    k,
                    None,
                    opts,
                    true,
                    false,
                );
                fa.push(b'\n');
                write_fasta_seq(&mut fa, seq, opts.fasta_width);
            }
            if opts.fastqout.is_some() {
                fq.push(b'@');
                write_formatted_header(
                    &mut fq,
                    ds.header_raw(idx),
                    seq,
                    kept_ord,
                    k,
                    None,
                    opts,
                    true,
                    false,
                );
                fq.push(b'\n');
                fq.extend_from_slice(seq);
                fq.extend_from_slice(b"\n+\n");
                fq.extend_from_slice(qual);
                fq.push(b'\n');
            }
        }
        if orig > k {
            disc_ord += 1;
            let rem = orig - k;
            if opts.fastaout_discarded.is_some() {
                fa_d.push(b'>');
                write_formatted_header(
                    &mut fa_d,
                    ds.header_raw(idx),
                    seq,
                    disc_ord,
                    rem,
                    None,
                    opts,
                    true,
                    false,
                );
                fa_d.push(b'\n');
                write_fasta_seq(&mut fa_d, seq, opts.fasta_width);
            }
            if opts.fastqout_discarded.is_some() {
                fq_d.push(b'@');
                write_formatted_header(
                    &mut fq_d,
                    ds.header_raw(idx),
                    seq,
                    disc_ord,
                    rem,
                    None,
                    opts,
                    true,
                    false,
                );
                fq_d.push(b'\n');
                fq_d.extend_from_slice(seq);
                fq_d.extend_from_slice(b"\n+\n");
                fq_d.extend_from_slice(qual);
                fq_d.push(b'\n');
            }
        }
    }

    if let Some(ref p) = opts.fastaout {
        let mut w = open_output(p)?;
        w.write_all(&fa)
            .and_then(|_| w.flush())
            .map_err(|e| format!("Write error on '{}': {}", p, e))?;
    }
    if let Some(ref p) = opts.fastqout {
        let mut w = open_output(p)?;
        w.write_all(&fq)
            .and_then(|_| w.flush())
            .map_err(|e| format!("Write error on '{}': {}", p, e))?;
    }
    if let Some(ref p) = opts.fastaout_discarded {
        let mut w = open_output(p)?;
        w.write_all(&fa_d)
            .and_then(|_| w.flush())
            .map_err(|e| format!("Write error on '{}': {}", p, e))?;
    }
    if let Some(ref p) = opts.fastqout_discarded {
        let mut w = open_output(p)?;
        w.write_all(&fq_d)
            .and_then(|_| w.flush())
            .map_err(|e| format!("Write error on '{}': {}", p, e))?;
    }

    Ok(())
}
