use crate::bed::{
    get_col, ChromTable, ParsedFile, Record, STRAND_MINUS, STRAND_PLUS,
};
use crate::io::{push_u64, FastWriter};
use crate::simd;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::io;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MergeOp {
    Sum,
    Min,
    Max,
    AbsMin,
    AbsMax,
    Mean,
    Median,
    Mode,
    AntiMode,
    Stdev,
    Sstdev,
    Count,
    CountDistinct,
    Distinct,
    DistinctSortNum,
    DistinctSortNumDesc,
    DistinctOnly,
    Collapse,
    First,
    Last,
}

impl MergeOp {
    fn parse(s: &str) -> io::Result<Self> {
        match s {
            "sum" => Ok(Self::Sum),
            "min" => Ok(Self::Min),
            "max" => Ok(Self::Max),
            "absmin" => Ok(Self::AbsMin),
            "absmax" => Ok(Self::AbsMax),
            "mean" => Ok(Self::Mean),
            "median" => Ok(Self::Median),
            "mode" => Ok(Self::Mode),
            "antimode" => Ok(Self::AntiMode),
            "stdev" => Ok(Self::Stdev),
            "sstdev" => Ok(Self::Sstdev),
            "count" => Ok(Self::Count),
            "count_distinct" => Ok(Self::CountDistinct),
            "distinct" => Ok(Self::Distinct),
            "distinct_sort_num" => Ok(Self::DistinctSortNum),
            "distinct_sort_num_desc" => Ok(Self::DistinctSortNumDesc),
            "distinct_only" => Ok(Self::DistinctOnly),
            "collapse" => Ok(Self::Collapse),
            "first" => Ok(Self::First),
            "last" => Ok(Self::Last),
            other => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Unknown merge operation: {}", other),
            )),
        }
    }
}

pub struct MergeArgs {
    pub input: String,
    pub max_dist: i64,
    pub strand_specific: bool,
    pub specific_strand: Option<u8>,
    pub col_ops: Vec<(usize, MergeOp)>,
    pub delim: Vec<u8>,
    pub prec: i32,
    pub header: bool,
}

pub fn parse_merge_args(args: &[String]) -> io::Result<MergeArgs> {
    let mut input = String::from("stdin");
    let mut max_dist: i64 = 0;
    let mut strand_specific = false;
    let mut specific_strand = None;
    let mut cols_str: Option<String> = None;
    let mut ops_str: Option<String> = None;
    let mut delim = b",".to_vec();
    let mut prec: i32 = 10;
    let mut header = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-i" => {
                i += 1;
                input = args
                    .get(i)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Missing -i"))?
                    .clone();
            }
            "-d" => {
                i += 1;
                max_dist = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Invalid -d"))?;
            }
            "-s" => strand_specific = true,
            "-S" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Missing -S"))?;
                specific_strand = match s.as_str() {
                    "+" => Some(STRAND_PLUS),
                    "-" => Some(STRAND_MINUS),
                    _ => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "Invalid -S (expected + or -)",
                        ))
                    }
                };
            }
            "-c" => {
                i += 1;
                cols_str = Some(
                    args.get(i)
                        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Missing -c"))?
                        .clone(),
                );
            }
            "-o" => {
                i += 1;
                ops_str = Some(
                    args.get(i)
                        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Missing -o"))?
                        .clone(),
                );
            }
            "-delim" => {
                i += 1;
                delim = args
                    .get(i)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Missing -delim"))?
                    .as_bytes()
                    .to_vec();
            }
            "-prec" => {
                i += 1;
                prec = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Invalid -prec"))?;
            }
            "-header" => header = true,
            "-bed" | "-nobuf" => {}
            "-iobuf" => {
                i += 1;
            }
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("Unknown merge option: {}", other),
                ));
            }
        }
        i += 1;
    }

    let mut col_ops = Vec::new();
    if cols_str.is_some() || ops_str.is_some() {
        let cols: Vec<usize> = cols_str
            .as_deref()
            .unwrap_or("5")
            .split(',')
            .map(|s| {
                s.trim()
                    .parse::<usize>()
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "Invalid -c column"))
            })
            .collect::<io::Result<_>>()?;
        let ops: Vec<MergeOp> = ops_str
            .as_deref()
            .unwrap_or("sum")
            .split(',')
            .map(|s| MergeOp::parse(s.trim()))
            .collect::<io::Result<_>>()?;

        if cols.len() == ops.len() {
            for (c, o) in cols.into_iter().zip(ops) {
                col_ops.push((c, o));
            }
        } else if cols.len() == 1 {
            for o in ops {
                col_ops.push((cols[0], o));
            }
        } else if ops.len() == 1 {
            for c in cols {
                col_ops.push((c, ops[0]));
            }
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Number of columns in -c must match number of operations in -o (or one must be 1)",
            ));
        }
    }

    Ok(MergeArgs {
        input,
        max_dist,
        strand_specific,
        specific_strand,
        col_ops,
        delim,
        prec,
        header,
    })
}

#[inline]
fn can_merge(cur_eff_end: u64, next_eff_start: u64, max_dist: i64) -> bool {
    (next_eff_start as i64) <= (cur_eff_end as i64) + max_dist
}

fn parse_f64_fast(b: &[u8]) -> f64 {
    if b.is_empty() {
        return 0.0;
    }
    let (neg, digits) = if b[0] == b'-' {
        (true, &b[1..])
    } else if b[0] == b'+' {
        (false, &b[1..])
    } else {
        (false, b)
    };
    if !digits.is_empty() && digits.len() <= 18 {
        let mut v: u64 = 0;
        let mut ok = true;
        for &c in digits {
            let d = c.wrapping_sub(b'0');
            if d > 9 {
                ok = false;
                break;
            }
            v = v * 10 + d as u64;
        }
        if ok {
            return if neg { -(v as f64) } else { v as f64 };
        }
    }
    std::str::from_utf8(b)
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(0.0)
}

#[inline]
fn push_fmt_g_fast(out: &mut Vec<u8>, val: f64, prec: i32) {
    if val == 0.0 && !val.is_sign_negative() {
        out.push(b'0');
        return;
    }
    if val.is_finite() && (1..=15).contains(&prec) && val.fract() == 0.0 {
        let abs = val.abs();
        let limit = match prec {
            1 => 1e1,
            2 => 1e2,
            3 => 1e3,
            4 => 1e4,
            5 => 1e5,
            6 => 1e6,
            7 => 1e7,
            8 => 1e8,
            9 => 1e9,
            10 => 1e10,
            11 => 1e11,
            12 => 1e12,
            13 => 1e13,
            14 => 1e14,
            _ => 1e15,
        };
        if abs < limit {
            if val < 0.0 {
                out.push(b'-');
            }
            push_u64(out, abs as u64);
            return;
        }
    }
    simd::push_fmt_g(out, val, prec);
}

struct MergeEmitCtx<'a> {
    records: &'a [Record],
    buf: &'a [u8],
    cfg: &'a MergeArgs,
}

fn eval_op(
    out: &mut Vec<u8>,
    ctx: &MergeEmitCtx<'_>,
    group_indices: &[usize],
    col: usize,
    op: MergeOp,
    nums_buf: &mut Vec<f64>,
) {
    let records = ctx.records;
    let buf = ctx.buf;
    let delim = &ctx.cfg.delim;
    let prec = ctx.cfg.prec;
    match op {
        MergeOp::Count => {
            push_u64(out, group_indices.len() as u64);
        }
        MergeOp::First => {
            let line = records[group_indices[0]].line_bytes(buf);
            if let Some(v) = get_col(line, col) {
                out.extend_from_slice(v);
            }
        }
        MergeOp::Last => {
            let line = records[*group_indices.last().unwrap()].line_bytes(buf);
            if let Some(v) = get_col(line, col) {
                out.extend_from_slice(v);
            }
        }
        MergeOp::Collapse => {
            for (k, &ri) in group_indices.iter().enumerate() {
                if k > 0 {
                    out.extend_from_slice(delim);
                }
                if let Some(v) = get_col(records[ri].line_bytes(buf), col) {
                    out.extend_from_slice(v);
                }
            }
        }
        MergeOp::Distinct | MergeOp::CountDistinct => {
            let mut vals: Vec<&[u8]> = group_indices
                .iter()
                .filter_map(|&ri| get_col(records[ri].line_bytes(buf), col))
                .collect();
            vals.sort_unstable();
            vals.dedup();
            if op == MergeOp::CountDistinct {
                push_u64(out, vals.len() as u64);
            } else {
                for (k, v) in vals.iter().enumerate() {
                    if k > 0 {
                        out.extend_from_slice(delim);
                    }
                    out.extend_from_slice(v);
                }
            }
        }
        MergeOp::DistinctOnly => {
            let mut counts: FxHashMap<&[u8], usize> = FxHashMap::default();
            for &ri in group_indices {
                if let Some(v) = get_col(records[ri].line_bytes(buf), col) {
                    *counts.entry(v).or_insert(0) += 1;
                }
            }
            let mut vals: Vec<&[u8]> = counts
                .into_iter()
                .filter_map(|(k, c)| if c == 1 { Some(k) } else { None })
                .collect();
            vals.sort_unstable();
            for (k, v) in vals.iter().enumerate() {
                if k > 0 {
                    out.extend_from_slice(delim);
                }
                out.extend_from_slice(v);
            }
        }
        MergeOp::DistinctSortNum | MergeOp::DistinctSortNumDesc => {
            let mut vals: Vec<(f64, &[u8])> = group_indices
                .iter()
                .filter_map(|&ri| get_col(records[ri].line_bytes(buf), col))
                .map(|b| (parse_f64_fast(b), b))
                .collect();
            if op == MergeOp::DistinctSortNum {
                vals.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(b.1)));
            } else {
                vals.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(b.1)));
            }
            vals.dedup_by(|a, b| a.1 == b.1);
            for (k, (_, v)) in vals.iter().enumerate() {
                if k > 0 {
                    out.extend_from_slice(delim);
                }
                out.extend_from_slice(v);
            }
        }
        MergeOp::Mode | MergeOp::AntiMode => {
            let mut counts: FxHashMap<&[u8], usize> = FxHashMap::default();
            for &ri in group_indices {
                if let Some(v) = get_col(records[ri].line_bytes(buf), col) {
                    *counts.entry(v).or_insert(0) += 1;
                }
            }
            let mut items: Vec<(&[u8], usize)> = counts.into_iter().collect();
            items.sort_unstable_by(|a, b| a.0.cmp(b.0));
            if let Some(&(best_v, _)) = if op == MergeOp::Mode {
                items.iter().max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(a.0)))
            } else {
                items.iter().min_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(b.0)))
            } {
                out.extend_from_slice(best_v);
            }
        }
        MergeOp::Sum => {
            let mut sum = 0.0f64;
            let mut any = false;
            for &ri in group_indices {
                if let Some(v) = get_col(records[ri].line_bytes(buf), col) {
                    sum += parse_f64_fast(v);
                    any = true;
                }
            }
            if !any {
                out.push(b'0');
            } else {
                push_fmt_g_fast(out, sum, prec);
            }
        }
        MergeOp::Mean => {
            let mut sum = 0.0f64;
            let mut cnt = 0usize;
            for &ri in group_indices {
                if let Some(v) = get_col(records[ri].line_bytes(buf), col) {
                    sum += parse_f64_fast(v);
                    cnt += 1;
                }
            }
            if cnt == 0 {
                out.push(b'0');
            } else {
                push_fmt_g_fast(out, sum / cnt as f64, prec);
            }
        }
        MergeOp::Min => {
            let mut best = f64::INFINITY;
            let mut any = false;
            for &ri in group_indices {
                if let Some(v) = get_col(records[ri].line_bytes(buf), col) {
                    let x = parse_f64_fast(v);
                    if x < best {
                        best = x;
                    }
                    any = true;
                }
            }
            if !any {
                out.push(b'0');
            } else {
                push_fmt_g_fast(out, best, prec);
            }
        }
        MergeOp::Max => {
            let mut best = f64::NEG_INFINITY;
            let mut any = false;
            for &ri in group_indices {
                if let Some(v) = get_col(records[ri].line_bytes(buf), col) {
                    let x = parse_f64_fast(v);
                    if x > best {
                        best = x;
                    }
                    any = true;
                }
            }
            if !any {
                out.push(b'0');
            } else {
                push_fmt_g_fast(out, best, prec);
            }
        }
        MergeOp::AbsMin => {
            let mut best: Option<f64> = None;
            for &ri in group_indices {
                if let Some(v) = get_col(records[ri].line_bytes(buf), col) {
                    let x = parse_f64_fast(v);
                    best = Some(match best {
                        None => x,
                        Some(cur) if x.abs() < cur.abs() => x,
                        Some(cur) => cur,
                    });
                }
            }
            push_fmt_g_fast(out, best.unwrap_or(0.0), prec);
        }
        MergeOp::AbsMax => {
            let mut best: Option<f64> = None;
            for &ri in group_indices {
                if let Some(v) = get_col(records[ri].line_bytes(buf), col) {
                    let x = parse_f64_fast(v);
                    best = Some(match best {
                        None => x,
                        Some(cur) if x.abs() > cur.abs() => x,
                        Some(cur) => cur,
                    });
                }
            }
            push_fmt_g_fast(out, best.unwrap_or(0.0), prec);
        }
        MergeOp::Median | MergeOp::Stdev | MergeOp::Sstdev => {
            nums_buf.clear();
            for &ri in group_indices {
                if let Some(v) = get_col(records[ri].line_bytes(buf), col) {
                    nums_buf.push(parse_f64_fast(v));
                }
            }
            if nums_buf.is_empty() {
                out.push(b'0');
                return;
            }
            let res = match op {
                MergeOp::Median => {
                    nums_buf.sort_by(|a, b| a.total_cmp(b));
                    let m = nums_buf.len();
                    if m % 2 == 1 {
                        nums_buf[m / 2]
                    } else {
                        0.5 * (nums_buf[m / 2 - 1] + nums_buf[m / 2])
                    }
                }
                MergeOp::Stdev | MergeOp::Sstdev => {
                    let n = nums_buf.len();
                    if op == MergeOp::Sstdev && n <= 1 {
                        0.0
                    } else {
                        let mean = nums_buf.iter().sum::<f64>() / n as f64;
                        let ss: f64 = nums_buf.iter().map(|x| (x - mean) * (x - mean)).sum();
                        let denom = if op == MergeOp::Stdev { n as f64 } else { (n - 1) as f64 };
                        (ss / denom).sqrt()
                    }
                }
                _ => 0.0,
            };
            push_fmt_g_fast(out, res, prec);
        }
    }
}

fn emit_cluster(
    out: &mut Vec<u8>,
    chrom_name: &[u8],
    start: u64,
    end: u64,
    ctx: &MergeEmitCtx<'_>,
    group_indices: &[usize],
    nums_buf: &mut Vec<f64>,
) {
    out.extend_from_slice(chrom_name);
    out.push(b'\t');
    push_u64(out, start);
    out.push(b'\t');
    push_u64(out, end);
    for &(col, op) in &ctx.cfg.col_ops {
        out.push(b'\t');
        eval_op(out, ctx, group_indices, col, op, nums_buf);
    }
    out.push(b'\n');
}

#[derive(Clone, Copy)]
struct FusedStats {
    sum: f64,
    min: f64,
    max: f64,
    cnt: usize,
    any: bool,
}

impl FusedStats {
    #[inline]
    fn new() -> Self {
        Self {
            sum: 0.0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            cnt: 0,
            any: false,
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.sum = 0.0;
        self.min = f64::INFINITY;
        self.max = f64::NEG_INFINITY;
        self.cnt = 0;
        self.any = false;
    }

    #[inline]
    fn add_line(&mut self, line: &[u8], col: usize) {
        if let Some(v) = get_col(line, col) {
            let x = parse_f64_fast(v);
            self.sum += x;
            if x < self.min {
                self.min = x;
            }
            if x > self.max {
                self.max = x;
            }
            self.cnt += 1;
            self.any = true;
        }
    }

    #[inline]
    fn emit(&self, out: &mut Vec<u8>, ops: &[(usize, MergeOp)], prec: i32) {
        for &(_, op) in ops {
            out.push(b'\t');
            match op {
                MergeOp::Count => push_u64(out, self.cnt as u64),
                MergeOp::Sum => {
                    if !self.any {
                        out.push(b'0');
                    } else {
                        push_fmt_g_fast(out, self.sum, prec);
                    }
                }
                MergeOp::Mean => {
                    if self.cnt == 0 {
                        out.push(b'0');
                    } else {
                        push_fmt_g_fast(out, self.sum / self.cnt as f64, prec);
                    }
                }
                MergeOp::Min => {
                    if !self.any {
                        out.push(b'0');
                    } else {
                        push_fmt_g_fast(out, self.min, prec);
                    }
                }
                MergeOp::Max => {
                    if !self.any {
                        out.push(b'0');
                    } else {
                        push_fmt_g_fast(out, self.max, prec);
                    }
                }
                _ => unreachable!(),
            }
        }
    }
}

fn fused_single_col(col_ops: &[(usize, MergeOp)]) -> Option<usize> {
    if col_ops.is_empty() {
        return None;
    }
    let col = col_ops[0].0;
    let ok = col_ops.iter().all(|&(c, op)| {
        c == col
            && matches!(
                op,
                MergeOp::Sum | MergeOp::Mean | MergeOp::Min | MergeOp::Max | MergeOp::Count
            )
    });
    if ok { Some(col) } else { None }
}

fn merge_chrom_run(
    records: &[Record],
    chrom_name: &[u8],
    buf: &[u8],
    cfg: &MergeArgs,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(records.len() * 16);
    if !cfg.strand_specific {
        if let Some(fcol) = fused_single_col(&cfg.col_ops) {
            let mut cur_s = 0u64;
            let mut cur_e = 0u64;
            let mut cur_eff_s = 0u64;
            let mut cur_eff_e = 0u64;
            let mut cur_cnt = 0usize;
            let mut stats = FusedStats::new();
            for r in records {
                if let Some(req_st) = cfg.specific_strand {
                    if r.strand() != req_st {
                        continue;
                    }
                }
                let (es, ee) = r.eff_bounds();
                if cur_cnt == 0 {
                    cur_s = r.start;
                    cur_e = r.end;
                    cur_eff_s = es;
                    cur_eff_e = ee;
                    cur_cnt = 1;
                    stats.reset();
                    stats.add_line(r.line_bytes(buf), fcol);
                } else if can_merge(cur_eff_e, es, cfg.max_dist) {
                    if ee > cur_eff_e {
                        cur_eff_e = ee;
                    }
                    if r.end > cur_e {
                        cur_e = r.end;
                    }
                    cur_cnt += 1;
                    stats.add_line(r.line_bytes(buf), fcol);
                } else {
                    let (emit_s, emit_e) = if cur_cnt == 1 { (cur_s, cur_e) } else { (cur_eff_s, cur_eff_e) };
                    out.extend_from_slice(chrom_name);
                    out.push(b'\t');
                    push_u64(&mut out, emit_s);
                    out.push(b'\t');
                    push_u64(&mut out, emit_e);
                    stats.emit(&mut out, &cfg.col_ops, cfg.prec);
                    out.push(b'\n');
                    cur_s = r.start;
                    cur_e = r.end;
                    cur_eff_s = es;
                    cur_eff_e = ee;
                    cur_cnt = 1;
                    stats.reset();
                    stats.add_line(r.line_bytes(buf), fcol);
                }
            }
            if cur_cnt > 0 {
                let (emit_s, emit_e) = if cur_cnt == 1 { (cur_s, cur_e) } else { (cur_eff_s, cur_eff_e) };
                out.extend_from_slice(chrom_name);
                out.push(b'\t');
                push_u64(&mut out, emit_s);
                out.push(b'\t');
                push_u64(&mut out, emit_e);
                stats.emit(&mut out, &cfg.col_ops, cfg.prec);
                out.push(b'\n');
            }
            return out;
        }
    }

    let need_indices = !cfg.col_ops.is_empty();
    let ctx = MergeEmitCtx { records, buf, cfg };
    let mut nums_buf: Vec<f64> = Vec::new();

    if !cfg.strand_specific {
        let mut cur_s = 0u64;
        let mut cur_e = 0u64;
        let mut cur_eff_s = 0u64;
        let mut cur_eff_e = 0u64;
        let mut cur_cnt = 0usize;
        let mut grp: Vec<usize> = Vec::new();

        for (i, r) in records.iter().enumerate() {
            if let Some(req_st) = cfg.specific_strand {
                if r.strand() != req_st {
                    continue;
                }
            }
            let (es, ee) = r.eff_bounds();
            if cur_cnt == 0 {
                cur_s = r.start;
                cur_e = r.end;
                cur_eff_s = es;
                cur_eff_e = ee;
                cur_cnt = 1;
                if need_indices {
                    grp.clear();
                    grp.push(i);
                }
            } else if can_merge(cur_eff_e, es, cfg.max_dist) {
                if ee > cur_eff_e {
                    cur_eff_e = ee;
                }
                if r.end > cur_e {
                    cur_e = r.end;
                }
                cur_cnt += 1;
                if need_indices {
                    grp.push(i);
                }
            } else {
                let (emit_s, emit_e) = if cur_cnt == 1 { (cur_s, cur_e) } else { (cur_eff_s, cur_eff_e) };
                emit_cluster(&mut out, chrom_name, emit_s, emit_e, &ctx, &grp, &mut nums_buf);
                cur_s = r.start;
                cur_e = r.end;
                cur_eff_s = es;
                cur_eff_e = ee;
                cur_cnt = 1;
                if need_indices {
                    grp.clear();
                    grp.push(i);
                }
            }
        }
        if cur_cnt > 0 {
            let (emit_s, emit_e) = if cur_cnt == 1 { (cur_s, cur_e) } else { (cur_eff_s, cur_eff_e) };
            emit_cluster(&mut out, chrom_name, emit_s, emit_e, &ctx, &grp, &mut nums_buf);
        }
        return out;
    }

    // Strand-specific merge (-s): exact BEDTools streaming deferred-queue algorithm (O(N), zero full sort).
    // Uses a small `deferred` buffer of opposite-strand records read while extending the current cluster.
    let mut deferred: Vec<usize> = Vec::with_capacity(8);
    let mut cursor = 0usize;
    let n = records.len();
    let mut grp: Vec<usize> = Vec::new();

    // Advance cursor past any filtered-out strand
    let skip_filtered = |cur: &mut usize| {
        if let Some(req_st) = cfg.specific_strand {
            while *cur < n && records[*cur].strand() != req_st {
                *cur += 1;
            }
        }
    };
    skip_filtered(&mut cursor);

    while !deferred.is_empty() || cursor < n {
        // Pick next seed: smallest (eff_s, eff_e) among deferred[0] and records[cursor]
        // (matching BEDTools's RecordMgr deferred queue vs current lookahead record).
        let (seed_idx, from_deferred) = if deferred.is_empty() {
            let idx = cursor;
            cursor += 1;
            skip_filtered(&mut cursor);
            (idx, false)
        } else if cursor >= n {
            (deferred.remove(0), true)
        } else {
            let di = deferred[0];
            let (ds, de) = records[di].eff_bounds();
            let (cs, ce) = records[cursor].eff_bounds();
            if (cs, ce) < (ds, de) {
                let idx = cursor;
                cursor += 1;
                skip_filtered(&mut cursor);
                (idx, false)
            } else {
                (deferred.remove(0), true)
            }
        };

        let seed = &records[seed_idx];
        let st = seed.strand();
        let (eff_s, mut eff_e) = seed.eff_bounds();
        let raw_s = seed.start;
        let mut raw_e = seed.end;
        let mut cnt = 1usize;
        if need_indices {
            grp.clear();
            grp.push(seed_idx);
        }

        let mut keep = 0usize;
        for di_pos in 0..deferred.len() {
            let idx = deferred[di_pos];
            let r = &records[idx];
            let (es, ee) = r.eff_bounds();
            if r.strand() == st && can_merge(eff_e, es, cfg.max_dist) {
                if ee > eff_e {
                    eff_e = ee;
                }
                if r.end > raw_e {
                    raw_e = r.end;
                }
                cnt += 1;
                if need_indices {
                    grp.push(idx);
                }
            } else {
                deferred[keep] = idx;
                keep += 1;
            }
        }
        deferred.truncate(keep);

        while cursor < n {
            let r = &records[cursor];
            let (es, _ee) = r.eff_bounds();
            if r.strand() == st {
                if can_merge(eff_e, es, cfg.max_dist) {
                    if _ee > eff_e {
                        eff_e = _ee;
                    }
                    if r.end > raw_e {
                        raw_e = r.end;
                    }
                    cnt += 1;
                    if need_indices {
                        grp.push(cursor);
                    }
                    cursor += 1;
                    skip_filtered(&mut cursor);
                } else {
                    break;
                }
            } else {
                if !can_merge(eff_e, es, cfg.max_dist) && !from_deferred {
                    break;
                }
                deferred.push(cursor);
                cursor += 1;
                skip_filtered(&mut cursor);
            }
        }

        let (emit_s, emit_e) = if cnt == 1 { (raw_s, raw_e) } else { (eff_s, eff_e) };
        emit_cluster(&mut out, chrom_name, emit_s, emit_e, &ctx, &grp, &mut nums_buf);
    }
    out
}

pub fn run(cfg: &MergeArgs) -> io::Result<()> {
    let mut chroms = ChromTable::new();
    let file = ParsedFile::load(&cfg.input, &mut chroms)?;
    let stdout = io::stdout();
    let mut writer = FastWriter::new(stdout.lock());

    if cfg.header && !file.headers.is_empty() {
        let mut hbuf = Vec::new();
        file.write_headers(&mut hbuf);
        writer.write_all(&hbuf)?;
    }

    if file.records.is_empty() {
        return writer.flush();
    }

    // Split into contiguous chromosome runs and process in parallel with Rayon!
    let mut runs: Vec<(u32, usize, usize)> = Vec::new();
    let mut i = 0;
    while i < file.records.len() {
        let c = file.records[i].chrom;
        let s = i;
        i += 1;
        while i < file.records.len() && file.records[i].chrom == c {
            i += 1;
        }
        runs.push((c, s, i));
    }

    let bytes = file.buf.as_bytes();
    let wave_size = rayon::current_num_threads().max(1);
    for wave in runs.chunks(wave_size) {
        let chunks: Vec<Vec<u8>> = wave
            .par_iter()
            .map(|&(c, s, e)| merge_chrom_run(&file.records[s..e], chroms.name(c), bytes, cfg))
            .collect();

        for ch in chunks {
            if !ch.is_empty() {
                writer.write_all(&ch)?;
            }
        }
    }
    writer.flush()
}
