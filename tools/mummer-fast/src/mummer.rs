use crate::fasta::{read_fasta, FastaRecord, SeqCase};
use crate::sais::SuffixIndex;
use crate::simd::revcomp;
use rayon::prelude::*;
use std::io::{self, BufWriter, Write};
use std::path::Path;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MatchMode {
    Mum,
    MumReference,
    MaxMatch,
}

#[derive(Clone, Debug)]
pub struct MummerOpts {
    pub mode: MatchMode,
    pub min_len: usize,
    pub both: bool,
    pub reverse_only: bool,
    pub rev_coords_forward: bool,
    pub force_4col: bool,
    pub acgt_only: bool,
    pub show_len: bool,
    pub show_seq: bool,
    pub threads: Option<usize>,
    pub ref_path: String,
    pub qry_paths: Vec<String>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RawMatch {
    /// Global 0-based position in concatenated reference text.
    pub ref_global_pos: u32,
    /// 0-based position in query (forward or revcomp strand being searched).
    pub qry_pos: u32,
    /// Match length in bases.
    pub len: u32,
}

pub struct RefIndex {
    pub index: SuffixIndex,
    pub contig_ids: Vec<String>,
    pub contig_starts: Vec<usize>,
    pub max_id_len: usize,
}

impl RefIndex {
    pub fn build(records: &[FastaRecord], acgt_only: bool) -> Self {
        let total_len: usize = records.iter().map(|r| r.seq.len() + 1).sum::<usize>() + 1;
        let mut text = Vec::with_capacity(total_len);
        let mut contig_ids = Vec::with_capacity(records.len());
        let mut contig_starts = Vec::with_capacity(records.len());
        let mut max_id_len = 0usize;

        for rec in records {
            contig_starts.push(text.len());
            max_id_len = max_id_len.max(rec.id.len());
            contig_ids.push(rec.id.clone());
            if acgt_only {
                for &b in &rec.seq {
                    if matches!(b, b'a' | b'c' | b'g' | b't') {
                        text.push(b);
                    } else {
                        text.push(0x02);
                    }
                }
            } else {
                text.extend_from_slice(&rec.seq);
            }
            text.push(0x01);
        }
        text.push(0x00);

        let index = SuffixIndex::build(text);
        Self {
            index,
            contig_ids,
            contig_starts,
            max_id_len,
        }
    }

    #[inline]
    pub fn locate(&self, global_pos: usize) -> (usize, usize) {
        let idx = match self.contig_starts.binary_search(&global_pos) {
            Ok(i) => i,
            Err(i) => i - 1,
        };
        (idx, global_pos - self.contig_starts[idx])
    }
}

/// Sanitize a query sequence for matching when `acgt_only` is enabled.
/// Non-ACGT bytes become `0x03`, which differs from reference's `0x02` and `0x01`.
pub fn sanitize_query(seq: &[u8], acgt_only: bool) -> Vec<u8> {
    if !acgt_only {
        return seq.to_vec();
    }
    seq.iter()
        .map(|&b| if matches!(b, b'a' | b'c' | b'g' | b't') { b } else { 0x03 })
        .collect()
}

/// Find all maximal matches for a single query sequence against `ref_idx`,
/// parallelized deterministically across chunks of the query.
pub fn find_matches(
    ref_idx: &RefIndex,
    query: &[u8],
    mode: MatchMode,
    min_len: usize,
) -> Vec<RawMatch> {
    let qlen = query.len();
    if qlen < min_len || min_len == 0 {
        return Vec::new();
    }

    let search_mode = match mode {
        MatchMode::Mum => MatchMode::MumReference,
        other => other,
    };

    let n_pos = qlen - min_len + 1;
    let num_threads = rayon::current_num_threads().max(1);
    let chunk_size = if n_pos < 32_768 || num_threads == 1 {
        n_pos
    } else {
        n_pos.div_ceil(num_threads * 4).max(16_384)
    };

    let chunks: Vec<Vec<RawMatch>> = (0..n_pos)
        .into_par_iter()
        .step_by(chunk_size)
        .map(|start| {
            let end = (start + chunk_size).min(n_pos);
            find_matches_range(&ref_idx.index, query, start, end, search_mode, min_len)
        })
        .collect();

    let total: usize = chunks.iter().map(|c| c.len()).sum();
    let mut matches = Vec::with_capacity(total);
    for c in chunks {
        matches.extend(c);
    }

    if mode == MatchMode::Mum {
        filter_mum_unique_in_query(&mut matches);
    }
    matches
}

fn find_matches_range(
    idx: &SuffixIndex,
    query: &[u8],
    q_start: usize,
    q_end: usize,
    mode: MatchMode,
    min_len: usize,
) -> Vec<RawMatch> {
    let n = idx.sa.len();
    let mut out: Vec<RawMatch> = Vec::new();
    let mut prev_p: usize = 0;
    let mut prev_l: usize = 0;

    // 1-cycle rolling 16-mer for L3-resident Bloom prefilter when min_len >= 16.
    // Note: if query[q..q+16] is pure ACGT, any exact match >= 16 MUST match that 16-mer in text.
    let use_bloom = idx.has_bloom16 && min_len >= 16 && q_start + 16 <= query.len();
    let mut roll_w: u32 = 0;
    let mut roll_valid: usize = 0;
    if use_bloom {
        for &b in &query[q_start..q_start + 15] {
            let c = crate::sais::acgt_code(b);
            if c < 4 {
                roll_w = (roll_w << 2) | (c as u32);
                roll_valid += 1;
            } else {
                roll_valid = 0;
            }
        }
    }

    for q in q_start..q_end {
        let mut bloom_miss = false;
        if use_bloom {
            let b_end = query[q + 15];
            let c = crate::sais::acgt_code(b_end);
            if c < 4 {
                roll_w = (roll_w << 2) | (c as u32);
                roll_valid += 1;
                if roll_valid >= 16 && !idx.bloom16_may_contain(roll_w) {
                    bloom_miss = true;
                }
            } else {
                roll_valid = 0;
            }
        }

        // Fast O(1) suffix-link path when previous match was > min_len
        if prev_l > min_len {
            let shifted_pos = idx.sa[prev_p] as usize + 1;
            let cur_p = idx.isa[shifted_pos] as usize;
            let cur_l = prev_l - 1;
            let lcp_lo = idx.lcp[cur_p] as usize;
            let lcp_hi = idx.lcp[cur_p + 1] as usize;
            let max_neighbor = lcp_lo.max(lcp_hi);

            match mode {
                MatchMode::MumReference | MatchMode::Mum => {
                    if max_neighbor < cur_l {
                        prev_p = cur_p;
                        prev_l = cur_l;
                        continue;
                    }
                }
                MatchMode::MaxMatch => {
                    if max_neighbor < min_len {
                        prev_p = cur_p;
                        prev_l = cur_l;
                        continue;
                    }
                }
            }
        }

        if bloom_miss {
            prev_l = 0;
            continue;
        }

        // General path: find exact SA index with maximum LCP against query[q..]
        let (best_p, best_l) = idx.find_longest_match(&query[q..]);
        prev_p = best_p;
        prev_l = best_l;

        if best_l < min_len {
            continue;
        }

        let prev_q = if q == 0 { 0xFF } else { query[q - 1] };

        match mode {
            MatchMode::MumReference | MatchMode::Mum => {
                let lcp_lo = idx.lcp[best_p] as usize;
                let lcp_hi = idx.lcp[best_p + 1] as usize;
                if lcp_lo < best_l
                    && lcp_hi < best_l
                    && (q == 0 || idx.bwt[best_p] != prev_q)
                {
                    out.push(RawMatch {
                        ref_global_pos: idx.sa[best_p],
                        qry_pos: q as u32,
                        len: best_l as u32,
                    });
                }
            }
            MatchMode::MaxMatch => {
                // Collect SA interval [mlo..=mhi] around best_p with match length >= min_len
                // and emit in ascending SA order (matching MUMmer 3 exact ordering).
                let mut left_hits: Vec<(usize, usize)> = Vec::new();
                let mut cur_min = best_l;
                let mut j = best_p;
                while j > 0 {
                    let l = idx.lcp[j] as usize;
                    if l < min_len {
                        break;
                    }
                    cur_min = cur_min.min(l);
                    j -= 1;
                    if q == 0 || idx.bwt[j] != prev_q {
                        left_hits.push((j, cur_min));
                    }
                }
                for &(sa_i, mlen) in left_hits.iter().rev() {
                    out.push(RawMatch {
                        ref_global_pos: idx.sa[sa_i],
                        qry_pos: q as u32,
                        len: mlen as u32,
                    });
                }
                if q == 0 || idx.bwt[best_p] != prev_q {
                    out.push(RawMatch {
                        ref_global_pos: idx.sa[best_p],
                        qry_pos: q as u32,
                        len: best_l as u32,
                    });
                }
                let mut cur_min_r = best_l;
                let mut j = best_p;
                while j + 1 < n {
                    let l = idx.lcp[j + 1] as usize;
                    if l < min_len {
                        break;
                    }
                    cur_min_r = cur_min_r.min(l);
                    j += 1;
                    if q == 0 || idx.bwt[j] != prev_q {
                        out.push(RawMatch {
                            ref_global_pos: idx.sa[j],
                            qry_pos: q as u32,
                            len: cur_min_r as u32,
                        });
                    }
                }
            }
        }
    }

    out
}

/// Filter `-mumreference` matches to keep only those unique in the query as well (`-mum`).
/// A match `[r_start, r_end)` unique in the reference occurs more than once in the query
/// iff another match covers `[r_start, r_end)` (same or strictly larger interval in ref).
fn filter_mum_unique_in_query(matches: &mut Vec<RawMatch>) {
    let m = matches.len();
    if m <= 1 {
        return;
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_unstable_by(|&a, &b| {
        let ma = matches[a];
        let mb = matches[b];
        ma.ref_global_pos
            .cmp(&mb.ref_global_pos)
            .then_with(|| (mb.ref_global_pos + mb.len).cmp(&(ma.ref_global_pos + ma.len)))
    });

    let mut keep = vec![true; m];
    let mut max_end: u64 = 0;
    let mut i = 0;
    while i < m {
        let idx = order[i];
        let start = matches[idx].ref_global_pos as u64;
        let end = start + matches[idx].len as u64;

        // Check exact duplicate intervals (same start and end)
        let mut j = i + 1;
        while j < m {
            let idx2 = order[j];
            let s2 = matches[idx2].ref_global_pos as u64;
            let e2 = s2 + matches[idx2].len as u64;
            if s2 == start && e2 == end {
                j += 1;
            } else {
                break;
            }
        }
        if j - i > 1 {
            // Multiple occurrences of the exact same reference interval -> none is unique in query.
            for k in i..j {
                keep[order[k]] = false;
            }
            if end > max_end {
                max_end = end;
            }
            i = j;
            continue;
        }

        if end <= max_end {
            keep[idx] = false;
        } else {
            max_end = end;
        }
        i += 1;
    }

    // MUMmer 3 `-mum` emits surviving matches in ascending reference coordinate order.
    let mut kept: Vec<RawMatch> = Vec::with_capacity(m);
    for &idx in &order {
        if keep[idx] {
            kept.push(matches[idx]);
        }
    }
    *matches = kept;
}

pub fn print_help() {
    println!(
        "mummer (mummer-fast v0.2.0)\n\
         Find maximal exact matches (MEMs/MUMs) between reference and query FASTA files.\n\n\
         Usage: mummer [options] <reference-file> <query-file> [query-file ...]\n\n\
         Options:\n\
         \x20 -mum           maximal matches unique in both reference and query\n\
         \x20 -mumcand       same as -mumreference\n\
         \x20 -mumreference  maximal matches unique in reference (default)\n\
         \x20 -maxmatch      all maximal matches regardless of uniqueness\n\
         \x20 -l <int>       minimum match length (default 20)\n\
         \x20 -b             compute forward and reverse complement matches\n\
         \x20 -r             compute reverse complement matches only\n\
         \x20 -c             report reverse match query positions relative to forward strand\n\
         \x20 -F             force 4-column output format\n\
         \x20 -n             match only a, c, g, t characters\n\
         \x20 -L             show query sequence length on header lines\n\
         \x20 -s             show matching substrings\n\
         \x20 -t <int>       worker threads (default: available cores, capped at 16)\n\
         \x20 -h, -help      show this help"
    );
}

pub fn parse_args(args: &[String]) -> Result<Option<MummerOpts>, String> {
    let mut opts = MummerOpts {
        mode: MatchMode::MumReference,
        min_len: 20,
        both: false,
        reverse_only: false,
        rev_coords_forward: false,
        force_4col: false,
        acgt_only: false,
        show_len: false,
        show_seq: false,
        threads: None,
        ref_path: String::new(),
        qry_paths: Vec::new(),
    };

    let mut pos: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "-help" | "--help" => {
                print_help();
                return Ok(None);
            }
            "-mum" => opts.mode = MatchMode::Mum,
            "-mumcand" | "-mumreference" => opts.mode = MatchMode::MumReference,
            "-maxmatch" => opts.mode = MatchMode::MaxMatch,
            "-b" => opts.both = true,
            "-r" => opts.reverse_only = true,
            "-c" => opts.rev_coords_forward = true,
            "-F" => opts.force_4col = true,
            "-n" => opts.acgt_only = true,
            "-L" => opts.show_len = true,
            "-s" => opts.show_seq = true,
            "-l" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| "missing value for -l".to_string())?;
                opts.min_len = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid -l value '{}'", v))?;
                if opts.min_len == 0 {
                    return Err("-l must be >= 1".to_string());
                }
            }
            "-t" | "--threads" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| "missing value for -t".to_string())?;
                let t = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid -t value '{}'", v))?;
                if t == 0 {
                    return Err("-t must be >= 1".to_string());
                }
                opts.threads = Some(t);
            }
            _ if a.starts_with('-') => {
                return Err(format!("unknown mummer option '{}'", a));
            }
            _ => pos.push(args[i].clone()),
        }
        i += 1;
    }

    if pos.len() < 2 {
        return Err("mummer requires <reference-file> and at least one <query-file>".to_string());
    }
    opts.ref_path = pos[0].clone();
    opts.qry_paths = pos[1..].to_vec();
    Ok(Some(opts))
}

pub fn run(args: &[String]) -> Result<(), String> {
    let opts = match parse_args(args)? {
        Some(o) => o,
        None => return Ok(()),
    };

    if let Some(t) = opts.threads {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build_global();
    }

    let ref_recs = read_fasta(Path::new(&opts.ref_path), SeqCase::Lower)?;
    let use_4col = opts.force_4col || ref_recs.len() > 1;
    let ref_idx = RefIndex::build(&ref_recs, opts.acgt_only);

    let do_fwd = !opts.reverse_only || opts.both;
    let do_rev = opts.reverse_only || opts.both;

    let stdout = io::stdout();
    let mut out = BufWriter::with_capacity(1 << 20, stdout.lock());

    for qpath in &opts.qry_paths {
        let qry_recs = read_fasta(Path::new(qpath), SeqCase::Lower)?;

        for qrec in &qry_recs {
            let qlen = qrec.seq.len();

            if do_fwd {
                if opts.show_len {
                    writeln!(out, "> {}  Len = {}", qrec.id, qlen)
                        .map_err(|e| e.to_string())?;
                } else {
                    writeln!(out, "> {}", qrec.id).map_err(|e| e.to_string())?;
                }
                let q_san = sanitize_query(&qrec.seq, opts.acgt_only);
                let matches = find_matches(&ref_idx, &q_san, opts.mode, opts.min_len);
                write_matches(
                    &mut out,
                    &ref_idx,
                    &matches,
                    &qrec.seq,
                    qlen,
                    false,
                    opts.rev_coords_forward,
                    use_4col,
                    opts.show_seq,
                )?;
            }

            if do_rev {
                if opts.show_len {
                    writeln!(out, "> {} Reverse  Len = {}", qrec.id, qlen)
                        .map_err(|e| e.to_string())?;
                } else {
                    writeln!(out, "> {} Reverse", qrec.id).map_err(|e| e.to_string())?;
                }
                let q_rc = revcomp(&qrec.seq);
                let q_san = sanitize_query(&q_rc, opts.acgt_only);
                let matches = find_matches(&ref_idx, &q_san, opts.mode, opts.min_len);
                write_matches(
                    &mut out,
                    &ref_idx,
                    &matches,
                    &q_rc,
                    qlen,
                    true,
                    opts.rev_coords_forward,
                    use_4col,
                    opts.show_seq,
                )?;
            }
        }
    }

    out.flush().map_err(|e| e.to_string())
}

#[inline]
fn push_u64_right(buf: &mut Vec<u8>, v: u64, width: usize) {
    let mut tmp = [b' '; 20];
    let mut i = 20;
    let mut x = v;
    if x == 0 {
        i -= 1;
        tmp[i] = b'0';
    } else {
        while x > 0 {
            i -= 1;
            tmp[i] = b'0' + (x % 10) as u8;
            x /= 10;
        }
    }
    let digits = 20 - i;
    if digits < width {
        let pad = width - digits;
        buf.resize(buf.len() + pad, b' ');
    }
    buf.extend_from_slice(&tmp[i..]);
}

#[allow(clippy::too_many_arguments)]
fn write_matches<W: Write>(
    out: &mut W,
    ref_idx: &RefIndex,
    matches: &[RawMatch],
    q_seq_oriented: &[u8],
    qlen: usize,
    is_rev: bool,
    rev_coords_forward: bool,
    use_4col: bool,
    show_seq: bool,
) -> Result<(), String> {
    let id_w = ref_idx.max_id_len;
    let mut buf: Vec<u8> = Vec::with_capacity(64 * 1024);
    for m in matches {
        let (cid, local_r0) = ref_idx.locate(m.ref_global_pos as usize);
        let rpos = (local_r0 + 1) as u64;
        let qpos = if is_rev && rev_coords_forward {
            (qlen - m.qry_pos as usize) as u64
        } else {
            (m.qry_pos as usize + 1) as u64
        };
        if use_4col {
            let id_bytes = ref_idx.contig_ids[cid].as_bytes();
            buf.extend_from_slice(b"  ");
            buf.extend_from_slice(id_bytes);
            if id_bytes.len() < id_w {
                buf.resize(buf.len() + (id_w - id_bytes.len()), b' ');
            }
            push_u64_right(&mut buf, rpos, 10);
            push_u64_right(&mut buf, qpos, 10);
            push_u64_right(&mut buf, m.len as u64, 10);
            buf.push(b'\n');
        } else {
            push_u64_right(&mut buf, rpos, 8);
            push_u64_right(&mut buf, qpos, 10);
            push_u64_right(&mut buf, m.len as u64, 10);
            buf.push(b'\n');
        }
        if show_seq {
            let qs = m.qry_pos as usize;
            let qe = qs + m.len as usize;
            buf.extend_from_slice(&q_seq_oriented[qs..qe]);
            buf.push(b'\n');
        }
        if buf.len() >= 60 * 1024 {
            out.write_all(&buf).map_err(|e| e.to_string())?;
            buf.clear();
        }
    }
    if !buf.is_empty() {
        out.write_all(&buf).map_err(|e| e.to_string())?;
    }
    Ok(())
}
