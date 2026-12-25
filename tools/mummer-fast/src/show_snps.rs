use crate::delta::{push_i64, push_u64, read_delta, DeltaAlignment, DeltaFile};
use crate::fasta::{read_fasta, SeqCase};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::io::{self, BufRead, BufWriter, Write};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct ShowSnpsOpts {
    pub no_ambig: bool,   // -C
    pub no_header: bool,  // -H
    pub no_indels: bool,  // -I
    pub show_len: bool,   // -l
    pub sort_qry: bool,   // -q
    pub sort_ref: bool,   // -r (default)
    pub from_stdin: bool, // -S
    pub tab_delim: bool,  // -T
    pub context: usize,   // -x <int>
    pub threads: Option<usize>,
    pub delta_path: String,
}

impl Default for ShowSnpsOpts {
    fn default() -> Self {
        Self {
            no_ambig: false,
            no_header: false,
            no_indels: false,
            show_len: false,
            sort_qry: false,
            sort_ref: true,
            from_stdin: false,
            tab_delim: false,
            context: 0,
            threads: None,
            delta_path: String::new(),
        }
    }
}

pub fn print_help() {
    println!(
        "show-snps (mummer-fast v0.2.0)\n\
         Report SNPs and indels from a MUMmer .delta file and original FASTA sequences.\n\n\
         Usage: show-snps [options] <deltafile>\n\n\
         Options:\n\
         \x20 -C          do not report SNPs from alignments with ambiguous overlaps\n\
         \x20 -H          omit header lines\n\
         \x20 -I          do not report indels\n\
         \x20 -l          include sequence length columns\n\
         \x20 -q          sort output by query ID and SNP position\n\
         \x20 -r          sort output by reference ID and SNP position (default)\n\
         \x20 -S          filter alignments using show-coords lines from stdin\n\
         \x20 -T          tab-delimited output\n\
         \x20 -x <int>    include <int> surrounding context bases on each side (default 0)\n\
         \x20 -t <int>    worker threads (default: available cores, capped at 16)\n\
         \x20 -h          show this help"
    );
}

pub fn parse_args(args: &[String]) -> Result<Option<ShowSnpsOpts>, String> {
    let mut opts = ShowSnpsOpts::default();
    let mut pos: Vec<String> = Vec::new();
    let mut i = 0;

    while i < args.len() {
        let a = args[i].as_str();
        if a == "-h" || a == "--help" {
            print_help();
            return Ok(None);
        } else if a == "-x" || a == "-t" || a == "--threads" {
            i += 1;
            let v = args
                .get(i)
                .ok_or_else(|| format!("missing argument for {}", a))?;
            if a == "-x" {
                opts.context = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid -x value '{}'", v))?;
            } else {
                let t = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid -t value '{}'", v))?;
                if t == 0 {
                    return Err("-t must be >= 1".to_string());
                }
                opts.threads = Some(t);
            }
        } else if a.starts_with('-') && a.len() > 1 && !a.starts_with("--") {
            let bytes = a.as_bytes();
            let mut j = 1;
            while j < bytes.len() {
                match bytes[j] {
                    b'C' => opts.no_ambig = true,
                    b'H' => opts.no_header = true,
                    b'I' => opts.no_indels = true,
                    b'l' => opts.show_len = true,
                    b'q' => {
                        opts.sort_qry = true;
                        opts.sort_ref = false;
                    }
                    b'r' => {
                        opts.sort_ref = true;
                        opts.sort_qry = false;
                    }
                    b'S' => opts.from_stdin = true,
                    b'T' => opts.tab_delim = true,
                    b'h' => {
                        print_help();
                        return Ok(None);
                    }
                    b'x' => {
                        let rest = &a[j + 1..];
                        let val_str = if !rest.is_empty() {
                            rest
                        } else {
                            i += 1;
                            args.get(i)
                                .ok_or_else(|| "missing argument for -x".to_string())?
                                .as_str()
                        };
                        opts.context = val_str
                            .parse::<usize>()
                            .map_err(|_| format!("invalid -x value '{}'", val_str))?;
                        break;
                    }
                    c => return Err(format!("unknown show-snps option '-{}'", c as char)),
                }
                j += 1;
            }
        } else if a.starts_with('-') {
            return Err(format!("unknown show-snps option '{}'", a));
        } else {
            pos.push(args[i].clone());
        }
        i += 1;
    }

    if pos.len() != 1 {
        return Err("show-snps requires exactly one <deltafile> argument".to_string());
    }
    opts.delta_path = pos.into_iter().next().unwrap();
    Ok(Some(opts))
}

static IUPAC_MASK: [u8; 256] = {
    let mut t = [0u8; 256];
    t[b'A' as usize] = 0b0001;
    t[b'C' as usize] = 0b0010;
    t[b'G' as usize] = 0b0100;
    t[b'T' as usize] = 0b1000;
    t[b'U' as usize] = 0b1000;
    t[b'M' as usize] = 0b0011;
    t[b'R' as usize] = 0b0101;
    t[b'W' as usize] = 0b1001;
    t[b'S' as usize] = 0b0110;
    t[b'Y' as usize] = 0b1010;
    t[b'K' as usize] = 0b1100;
    t[b'V' as usize] = 0b0111;
    t[b'H' as usize] = 0b1011;
    t[b'D' as usize] = 0b1101;
    t[b'B' as usize] = 0b1110;
    t[b'N' as usize] = 0b1111;
    t
};

#[inline(always)]
fn bases_match(a: u8, b: u8) -> bool {
    if a == b {
        return true;
    }
    (IUPAC_MASK[a as usize] & IUPAC_MASK[b as usize]) != 0
}

#[inline(always)]
fn comp_upper(b: u8) -> u8 {
    match b {
        b'A' => b'T',
        b'C' => b'G',
        b'G' => b'C',
        b'T' | b'U' => b'A',
        b'M' => b'K',
        b'R' => b'Y',
        b'W' => b'W',
        b'S' => b'S',
        b'Y' => b'R',
        b'K' => b'M',
        b'V' => b'B',
        b'H' => b'D',
        b'D' => b'H',
        b'B' => b'V',
        other => other,
    }
}

#[derive(Clone, Debug)]
struct SnpItem {
    p1: i64,
    p2: i64,
    r_base: u8,
    q_base: u8,
    buff: i64,
    dist: i64,
    ov_r: u32,
    ov_q: u32,
    len_r: i64,
    len_q: i64,
    frm_r: i32,
    frm_q: i32,
    ctx_r: Vec<u8>,
    ctx_q: Vec<u8>,
    ref_idx: usize,
    qry_idx: usize,
    aln_order: usize,
}

#[derive(Hash, Eq, PartialEq)]
struct CoordsFilterKey {
    s1: i64,
    e1: i64,
    s2: i64,
    e2: i64,
    ref_id: String,
    qry_id: String,
}

fn read_coords_filter_stdin() -> Result<FxHashSet<CoordsFilterKey>, String> {
    let stdin = io::stdin();
    let mut keys = FxHashSet::default();
    for line_res in stdin.lock().lines() {
        let line = line_res.map_err(|e| format!("failed reading stdin for -S: {}", e))?;
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with('[')
            || trimmed.starts_with('=')
            || trimmed == "NUCMER"
            || trimmed == "PROMER"
        {
            continue;
        }
        // Parse either fixed-width (contains '|') or tab-delimited show-coords line
        let toks: Vec<&str> = trimmed
            .split(|c: char| c.is_whitespace() || c == '|')
            .filter(|s| !s.is_empty())
            .collect();
        if toks.len() < 6 {
            continue;
        }
        let Ok(s1) = toks[0].parse::<i64>() else {
            continue;
        };
        let Ok(e1) = toks[1].parse::<i64>() else {
            continue;
        };
        let Ok(s2) = toks[2].parse::<i64>() else {
            continue;
        };
        let Ok(e2) = toks[3].parse::<i64>() else {
            continue;
        };
        // Last two non-tag tokens are ref_id, qry_id (handle optional -o annotation `[...]`)
        let end = if toks.last().is_some_and(|t| t.starts_with('[') && t.ends_with(']')) {
            toks.len() - 1
        } else {
            toks.len()
        };
        if end < 6 {
            continue;
        }
        let ref_id = toks[end - 2].to_string();
        let qry_id = toks[end - 1].to_string();
        keys.insert(CoordsFilterKey {
            s1,
            e1,
            s2,
            e2,
            ref_id,
            qry_id,
        });
    }
    Ok(keys)
}

struct AlnTask<'a> {
    ref_idx: usize,
    qry_idx: usize,
    ref_len: i64,
    qry_len: i64,
    aln: &'a DeltaAlignment,
    aln_order: usize,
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

    let delta = read_delta(Path::new(&opts.delta_path))?;
    let stdin_filter = if opts.from_stdin {
        Some(read_coords_filter_stdin()?)
    } else {
        None
    };

    // Load original reference & query FASTAs (uppercased)
    let ref_recs = read_fasta(Path::new(&delta.ref_path), SeqCase::Upper)?;
    let qry_recs = read_fasta(Path::new(&delta.qry_path), SeqCase::Upper)?;

    let mut ref_by_id: FxHashMap<String, usize> = FxHashMap::default();
    for (i, r) in ref_recs.iter().enumerate() {
        ref_by_id.insert(r.id.clone(), i);
    }
    let mut qry_by_id: FxHashMap<String, usize> = FxHashMap::default();
    for (i, q) in qry_recs.iter().enumerate() {
        qry_by_id.insert(q.id.clone(), i);
    }

    // Build alignment tasks and compact per-sequence coverage arrays for [R] and [Q] overlap counts.
    // Note: [R] and [Q] count ALL alignments in the delta file (even when -S filters output!).
    // Use i16 when total alignment count <= 32,767 (halves RSS & doubles prefix-sum throughput).
    let total_alns: usize = delta.records.iter().map(|r| r.aligns.len()).sum();
    let use_i16 = total_alns <= (i16::MAX as usize);
    enum CovVec {
        I16(Vec<i16>),
        I32(Vec<i32>),
    }
    impl CovVec {
        fn empty() -> Self {
            CovVec::I16(Vec::new())
        }
        fn is_empty(&self) -> bool {
            match self {
                CovVec::I16(v) => v.is_empty(),
                CovVec::I32(v) => v.is_empty(),
            }
        }
        fn len(&self) -> usize {
            match self {
                CovVec::I16(v) => v.len(),
                CovVec::I32(v) => v.len(),
            }
        }
        fn init_zeros(&mut self, len: usize, use_i16: bool) {
            *self = if use_i16 {
                CovVec::I16(vec![0i16; len])
            } else {
                CovVec::I32(vec![0i32; len])
            };
        }
        #[inline]
        fn add_range(&mut self, lo: usize, hi: usize) {
            match self {
                CovVec::I16(v) => {
                    v[lo] += 1;
                    v[hi + 1] -= 1;
                }
                CovVec::I32(v) => {
                    v[lo] += 1;
                    v[hi + 1] -= 1;
                }
            }
        }
        fn prefix_sum(&mut self) {
            match self {
                CovVec::I16(v) => {
                    let mut acc = 0i16;
                    for x in v.iter_mut().skip(1) {
                        acc += *x;
                        *x = acc.max(0);
                    }
                }
                CovVec::I32(v) => {
                    let mut acc = 0i32;
                    for x in v.iter_mut().skip(1) {
                        acc += *x;
                        *x = acc.max(0);
                    }
                }
            }
        }
        #[inline]
        fn get_u32(&self, idx: usize) -> u32 {
            match self {
                CovVec::I16(v) => v[idx] as u32,
                CovVec::I32(v) => v[idx] as u32,
            }
        }
    }

    let mut ref_diff: Vec<CovVec> = (0..ref_recs.len()).map(|_| CovVec::empty()).collect();
    let mut qry_diff: Vec<CovVec> = (0..qry_recs.len()).map(|_| CovVec::empty()).collect();
    let mut tasks: Vec<AlnTask> = Vec::new();
    let mut aln_order = 0usize;

    for rec in &delta.records {
        let &r_idx = ref_by_id.get(&rec.ref_id).ok_or_else(|| {
            format!("reference sequence '{}' not found in '{}'", rec.ref_id, delta.ref_path)
        })?;
        let &q_idx = qry_by_id.get(&rec.qry_id).ok_or_else(|| {
            format!("query sequence '{}' not found in '{}'", rec.qry_id, delta.qry_path)
        })?;

        if ref_diff[r_idx].is_empty() {
            ref_diff[r_idx].init_zeros(ref_recs[r_idx].seq.len() + 2, use_i16);
        }
        if qry_diff[q_idx].is_empty() {
            qry_diff[q_idx].init_zeros(qry_recs[q_idx].seq.len() + 2, use_i16);
        }

        for aln in &rec.aligns {
            let lo_r = aln.lo_r() as usize;
            let hi_r = aln.hi_r() as usize;
            let lo_q = aln.lo_q() as usize;
            let hi_q = aln.hi_q() as usize;
            if hi_r < ref_diff[r_idx].len() - 1 {
                ref_diff[r_idx].add_range(lo_r, hi_r);
            }
            if hi_q < qry_diff[q_idx].len() - 1 {
                qry_diff[q_idx].add_range(lo_q, hi_q);
            }

            let included = match &stdin_filter {
                Some(set) => set.contains(&CoordsFilterKey {
                    s1: aln.s_r,
                    e1: aln.e_r,
                    s2: aln.s_q,
                    e2: aln.e_q,
                    ref_id: rec.ref_id.clone(),
                    qry_id: rec.qry_id.clone(),
                }),
                None => true,
            };
            if included {
                tasks.push(AlnTask {
                    ref_idx: r_idx,
                    qry_idx: q_idx,
                    ref_len: rec.ref_len,
                    qry_len: rec.qry_len,
                    aln,
                    aln_order,
                });
            }
            aln_order += 1;
        }
    }

    // In-place prefix-sum coverage arrays in parallel (halves peak RSS)
    ref_diff.par_iter_mut().for_each(|d| d.prefix_sum());
    qry_diff.par_iter_mut().for_each(|d| d.prefix_sum());
    let ref_cov = ref_diff;
    let qry_cov = qry_diff;

    // Extract SNPs per alignment in parallel
    let per_task: Vec<Vec<SnpItem>> = tasks
        .par_iter()
        .map(|task| {
            let rc = &ref_cov[task.ref_idx];
            let qc = &qry_cov[task.qry_idx];
            extract_snps_for_aln(
                task,
                &ref_recs[task.ref_idx].seq,
                &qry_recs[task.qry_idx].seq,
                &|idx| rc.get_u32(idx),
                &|idx| qc.get_u32(idx),
                &opts,
            )
        })
        .collect();

    let total_snps: usize = per_task.iter().map(|v| v.len()).sum();
    let mut snps: Vec<SnpItem> = Vec::with_capacity(total_snps);
    for v in per_task {
        snps.extend(v);
    }

    // Sort by -r (default) or -q
    if opts.sort_qry {
        snps.sort_by(|a, b| {
            qry_recs[a.qry_idx]
                .id
                .cmp(&qry_recs[b.qry_idx].id)
                .then_with(|| a.p2.cmp(&b.p2))
                .then_with(|| ref_recs[a.ref_idx].id.cmp(&ref_recs[b.ref_idx].id))
                .then_with(|| a.p1.cmp(&b.p1))
                .then_with(|| a.aln_order.cmp(&b.aln_order))
        });
    } else {
        snps.sort_by(|a, b| {
            ref_recs[a.ref_idx]
                .id
                .cmp(&ref_recs[b.ref_idx].id)
                .then_with(|| a.p1.cmp(&b.p1))
                .then_with(|| a.p2.cmp(&b.p2))
                .then_with(|| qry_recs[a.qry_idx].id.cmp(&qry_recs[b.qry_idx].id))
                .then_with(|| a.aln_order.cmp(&b.aln_order))
        });
    }

    let stdout = io::stdout();
    let mut out = BufWriter::with_capacity(1 << 20, stdout.lock());
    write_snps(&delta, &snps, &ref_recs, &qry_recs, &opts, &mut out)?;
    out.flush().map_err(|e| e.to_string())
}

fn extract_snps_for_aln<FR, FQ>(
    task: &AlnTask,
    rseq: &[u8],
    qseq: &[u8],
    rcov: &FR,
    qcov: &FQ,
    opts: &ShowSnpsOpts,
) -> Vec<SnpItem>
where
    FR: Fn(usize) -> u32,
    FQ: Fn(usize) -> u32,
{
    let aln = task.aln;
    let q_rev = aln.s_q > aln.e_q;
    let q_step: i64 = if q_rev { -1 } else { 1 };
    let frm_r = aln.frame_r();
    let frm_q = aln.frame_q();

    let mut raw: Vec<(i64, i64, u8, u8)> = Vec::new();

    let mut r_pos = aln.s_r; // 1-based
    let mut q_pos = aln.s_q; // 1-based

    for &d in &aln.deltas {
        let steps = d.abs() - 1;
        for _ in 0..steps {
            let rb = rseq[(r_pos - 1) as usize];
            let qb_raw = qseq[(q_pos - 1) as usize];
            let qb = if q_rev { comp_upper(qb_raw) } else { qb_raw };
            if !bases_match(rb, qb) {
                raw.push((r_pos, q_pos, rb, qb));
            }
            r_pos += 1;
            q_pos += q_step;
        }
        if d < 0 {
            // Insertion in query (gap in reference)
            let qb_raw = qseq[(q_pos - 1) as usize];
            let qb = if q_rev { comp_upper(qb_raw) } else { qb_raw };
            let r_anchor = r_pos - 1;
            raw.push((r_anchor, q_pos, b'.', qb));
            q_pos += q_step;
        } else {
            // Deletion in query (gap in query)
            let rb = rseq[(r_pos - 1) as usize];
            let q_anchor = if q_rev { q_pos } else { q_pos - 1 };
            raw.push((r_pos, q_anchor, rb, b'.'));
            r_pos += 1;
        }
    }

    // Finish remaining aligned pairs up to e_r / e_q
    while r_pos <= aln.e_r {
        let rb = rseq[(r_pos - 1) as usize];
        let qb_raw = qseq[(q_pos - 1) as usize];
        let qb = if q_rev { comp_upper(qb_raw) } else { qb_raw };
        if !bases_match(rb, qb) {
            raw.push((r_pos, q_pos, rb, qb));
        }
        r_pos += 1;
        q_pos += q_step;
    }

    if raw.is_empty() {
        return Vec::new();
    }

    // Compute [BUFF] for each event in this alignment (including indels before -I filtering,
    // wait: check step 11 `-x 5 -q -I`! For `341 C G 341`, BUFF was `210` with `-I` vs `209` without `-I`!
    // Look at `chr1_long_name_here ctg1`: SNP at 341, insertion at 550 -> 550 - 341 = 209 without -I;
    // with -I, indel at 550 is skipped... wait: 551 - 341 = 210! Why 210?!
    // Because in `show-snps -q`, qpos of insertion was `551` (`551 - 341 = 210`), whereas in `-r`, rpos of insertion was `550` (`550 - 341 = 209`)!!
    // So BUFF ALWAYS includes indels (nearest mismatch/indel or alignment end in the sorted-axis coordinate)!).
    let n = raw.len();
    let lo_r = aln.lo_r();
    let hi_r = aln.hi_r();
    let lo_q = aln.lo_q();
    let hi_q = aln.hi_q();

    let mut out: Vec<SnpItem> = Vec::new();

    for i in 0..n {
        let (p1, p2, rb, qb) = raw[i];
        let is_indel = rb == b'.' || qb == b'.';
        if opts.no_indels && is_indel {
            continue;
        }

        let ov_r = rcov(p1 as usize).saturating_sub(1);
        let ov_q = qcov(p2 as usize).saturating_sub(1);
        if opts.no_ambig && (ov_r > 0 || ov_q > 0) {
            continue;
        }

        let buff = if opts.sort_qry {
            let mut b = (p2 - lo_q + 1).min(hi_q - p2 + 1);
            if i > 0 {
                b = b.min((p2 - raw[i - 1].1).abs());
            }
            if i + 1 < n {
                b = b.min((raw[i + 1].1 - p2).abs());
            }
            b
        } else {
            let mut b = (p1 - lo_r + 1).min(hi_r - p1 + 1);
            if i > 0 {
                b = b.min((p1 - raw[i - 1].0).abs());
            }
            if i + 1 < n {
                b = b.min((raw[i + 1].0 - p1).abs());
            }
            b
        };

        let dist = p1
            .min(task.ref_len - p1 + 1)
            .min(p2)
            .min(task.qry_len - p2 + 1);

        let (ctx_r, ctx_q) = if opts.context > 0 {
            build_context(rseq, qseq, p1, p2, rb, qb, q_rev, opts.context)
        } else {
            (Vec::new(), Vec::new())
        };

        out.push(SnpItem {
            p1,
            p2,
            r_base: rb,
            q_base: qb,
            buff,
            dist,
            ov_r,
            ov_q,
            len_r: task.ref_len,
            len_q: task.qry_len,
            frm_r,
            frm_q,
            ctx_r,
            ctx_q,
            ref_idx: task.ref_idx,
            qry_idx: task.qry_idx,
            aln_order: task.aln_order,
        });
    }

    out
}

#[allow(clippy::too_many_arguments)]
fn build_context(
    rseq: &[u8],
    qseq: &[u8],
    p1: i64,
    p2: i64,
    rb: u8,
    qb: u8,
    q_rev: bool,
    ctx: usize,
) -> (Vec<u8>, Vec<u8>) {
    let w = 2 * ctx + 1;
    let mut cr = Vec::with_capacity(w);
    let mut cq = Vec::with_capacity(w);
    let rlen = rseq.len() as i64;
    let qlen = qseq.len() as i64;
    let ctx_i = ctx as i64;

    // Reference context (always forward orientation)
    if rb == b'.' {
        // Insertion in query: p1 is base immediately before the gap.
        // Emit ctx bases ending at p1, then '.', then ctx bases starting at p1 + 1.
        for off in (0..ctx_i).rev() {
            let pos = p1 - off;
            if pos >= 1 && pos <= rlen {
                cr.push(rseq[(pos - 1) as usize]);
            } else {
                cr.push(b'-');
            }
        }
        cr.push(b'.');
        for off in 1..=ctx_i {
            let pos = p1 + off;
            if pos >= 1 && pos <= rlen {
                cr.push(rseq[(pos - 1) as usize]);
            } else {
                cr.push(b'-');
            }
        }
    } else {
        for off in -ctx_i..=ctx_i {
            let pos = p1 + off;
            if pos >= 1 && pos <= rlen {
                cr.push(rseq[(pos - 1) as usize]);
            } else {
                cr.push(b'-');
            }
        }
    }

    // Query context (oriented to match reference strand: if q_rev, step is -1 and complement bases!)
    let q_base_at = |pos: i64| -> u8 {
        if pos >= 1 && pos <= qlen {
            let b = qseq[(pos - 1) as usize];
            if q_rev { comp_upper(b) } else { b }
        } else {
            b'-'
        }
    };

    if qb == b'.' {
        // Deletion in query:
        // Forward: p2 is base immediately before gap -> ctx bases ending at p2, '.', ctx bases starting at p2+1.
        // Reverse: p2 is base immediately after gap in ref-walk (smaller coord) ->
        //   before gap in ref-walk are p2+ctx ..= p2+1, then '.', then after gap are p2 ..= p2-(ctx-1).
        if !q_rev {
            for off in (0..ctx_i).rev() {
                cq.push(q_base_at(p2 - off));
            }
            cq.push(b'.');
            for off in 1..=ctx_i {
                cq.push(q_base_at(p2 + off));
            }
        } else {
            for off in (1..=ctx_i).rev() {
                cq.push(q_base_at(p2 + off));
            }
            cq.push(b'.');
            for off in 0..ctx_i {
                cq.push(q_base_at(p2 - off));
            }
        }
    } else if !q_rev {
        for off in -ctx_i..=ctx_i {
            cq.push(q_base_at(p2 + off));
        }
    } else {
        for off in -ctx_i..=ctx_i {
            cq.push(q_base_at(p2 - off));
        }
    }

    (cr, cq)
}

fn write_snps<W: Write>(
    delta: &DeltaFile,
    snps: &[SnpItem],
    ref_recs: &[crate::fasta::FastaRecord],
    qry_recs: &[crate::fasta::FastaRecord],
    opts: &ShowSnpsOpts,
    out: &mut W,
) -> Result<(), String> {
    let ctx_w = if opts.context > 0 {
        (2 * opts.context + 1).max(7)
    } else {
        0
    };

    if !opts.no_header {
        writeln!(out, "{} {}", delta.ref_path, delta.qry_path).map_err(|e| e.to_string())?;
        writeln!(out, "{}\n", delta.data_type).map_err(|e| e.to_string())?;

        if opts.tab_delim {
            let mut hdr = String::from("[P1]\t[SUB]\t[SUB]\t[P2]\t[BUFF]\t[DIST]");
            if !opts.no_ambig {
                hdr.push_str("\t[R]\t[Q]");
            }
            if opts.show_len {
                hdr.push_str("\t[LEN R]\t[LEN Q]");
            }
            if opts.context > 0 {
                hdr.push_str("\t[CTX R]\t[CTX Q]");
            }
            hdr.push_str("\t[FRM]\t[TAGS]");
            writeln!(out, "{}", hdr).map_err(|e| e.to_string())?;
        } else {
            let mut hdr = String::from("    [P1]  [SUB]  [P2]      |   [BUFF]   [DIST]  |");
            let mut bar_len: usize = 49;
            if !opts.no_ambig {
                hdr.push_str("  [R]  [Q]  |");
                bar_len += 13;
            }
            if opts.show_len {
                hdr.push_str("  [LEN R]  [LEN Q]  |");
                bar_len += 21;
            }
            if opts.context > 0 {
                hdr.push_str(&format!(
                    "  {:>w$}  {:>w$}  |",
                    "[CTX R]",
                    "[CTX Q]",
                    w = ctx_w
                ));
                bar_len += 2 + ctx_w + 2 + ctx_w + 3;
            }
            hdr.push_str(" [FRM]  [TAGS]");
            bar_len += 18;
            writeln!(out, "{}", hdr).map_err(|e| e.to_string())?;
            writeln!(out, "{}", "=".repeat(bar_len)).map_err(|e| e.to_string())?;
        }
    }

    let mut buf: Vec<u8> = Vec::with_capacity(64 * 1024);
    for s in snps {
        let rid = ref_recs[s.ref_idx].id.as_bytes();
        let qid = qry_recs[s.qry_idx].id.as_bytes();

        if opts.tab_delim {
            push_i64(&mut buf, s.p1);
            buf.push(b'\t');
            buf.push(s.r_base);
            buf.push(b'\t');
            buf.push(s.q_base);
            buf.push(b'\t');
            push_i64(&mut buf, s.p2);
            buf.push(b'\t');
            push_i64(&mut buf, s.buff);
            buf.push(b'\t');
            push_i64(&mut buf, s.dist);
            if !opts.no_ambig {
                buf.push(b'\t');
                push_u64(&mut buf, s.ov_r as u64);
                buf.push(b'\t');
                push_u64(&mut buf, s.ov_q as u64);
            }
            if opts.show_len {
                buf.push(b'\t');
                push_i64(&mut buf, s.len_r);
                buf.push(b'\t');
                push_i64(&mut buf, s.len_q);
            }
            if opts.context > 0 {
                buf.push(b'\t');
                buf.extend_from_slice(&s.ctx_r);
                buf.push(b'\t');
                buf.extend_from_slice(&s.ctx_q);
            }
            buf.push(b'\t');
            push_i64(&mut buf, s.frm_r as i64);
            buf.push(b'\t');
            push_i64(&mut buf, s.frm_q as i64);
            buf.push(b'\t');
            buf.extend_from_slice(rid);
            buf.push(b'\t');
            buf.extend_from_slice(qid);
            buf.push(b'\n');
            if buf.len() >= 60 * 1024 {
                out.write_all(&buf).map_err(|e| e.to_string())?;
                buf.clear();
            }
        } else {
            let rc = s.r_base as char;
            let qc = s.q_base as char;
            let rid_s = &ref_recs[s.ref_idx].id;
            let qid_s = &qry_recs[s.qry_idx].id;
            write!(
                out,
                "{:>8}   {} {}   {:<8}  | {:>8} {:>8}  |",
                s.p1, rc, qc, s.p2, s.buff, s.dist
            )
            .map_err(|e| e.to_string())?;
            if !opts.no_ambig {
                write!(out, " {:>4} {:>4}  |", s.ov_r, s.ov_q).map_err(|e| e.to_string())?;
            }
            if opts.show_len {
                write!(out, " {:>8} {:>8}  |", s.len_r, s.len_q).map_err(|e| e.to_string())?;
            }
            if opts.context > 0 {
                let cr = std::str::from_utf8(&s.ctx_r).unwrap_or("");
                let cq = std::str::from_utf8(&s.ctx_q).unwrap_or("");
                write!(out, "  {:>w$}  {:>w$}  |", cr, cq, w = ctx_w)
                    .map_err(|e| e.to_string())?;
            }
            writeln!(out, " {:>2} {:>2}  {}\t{}", s.frm_r, s.frm_q, rid_s, qid_s)
                .map_err(|e| e.to_string())?;
        }
    }
    if !buf.is_empty() {
        out.write_all(&buf).map_err(|e| e.to_string())?;
    }

    Ok(())
}
