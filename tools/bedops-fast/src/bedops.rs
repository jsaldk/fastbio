use std::io::{self, Write};
use std::path::Path;

use rayon::prelude::*;

use crate::io::{
    default_threads, index_chroms, lookup_chrom_slice, union_chrom_names, BedError, BedRec,
    BedStream, InputData, OutBuf,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Op {
    Everything,
    Merge,
    Intersect,
    Difference,
    SymmDiff,
    Partition,
    Complement { left_zero: bool },
    ElementOf(OverlapThresh),
    NotElementOf(OverlapThresh),
    Chop { size: u64, stagger: Option<u64> },
}

#[derive(Clone, Copy, PartialEq)]
enum OverlapThresh {
    Bp(u64),
    Percent(f64),
}

impl Eq for OverlapThresh {}

fn print_help() {
    println!(
        "bedops (bedops-fast {})\n\
         \n\
         Usage:\n\
         \x20 bedops [process-flags] <operation> <file1.bed> [file2.bed ...]\n\
         \n\
         Process Flags:\n\
         \x20 --chrom <chr>        Process only the specified chromosome\n\
         \x20 --range L:R          Pad starts by L and ends by R (signed integers)\n\
         \x20 --range S            Symmetric padding (shorthand for -S:S)\n\
         \x20 --ec                 Strictly validate input sorting and coordinates\n\
         \x20 --header             Skip header lines\n\
         \x20 --help               Show this help message\n\
         \x20 --version            Show version information\n\
         \n\
         Operations:\n\
         \x20 -u, --everything     Sorted union preserving all columns (1+ files)\n\
         \x20 -m, --merge          Merge overlapping and adjacent intervals (1+ files)\n\
         \x20 -i, --intersect      Regions present in all input files (2+ files)\n\
         \x20 -d, --difference     Regions in file 1 absent from files 2..N (2+ files)\n\
         \x20 -s, --symmdiff       Regions present in exactly 1 input file (2+ files)\n\
         \x20 -p, --partition      Disjoint elementary intervals across all files (1+ files)\n\
         \x20 -c, --complement [-L] Intervening gaps (with -L, include [0, first_start))\n\
         \x20 -e, --element-of [T] Rows in file 1 overlapping merged files 2..N by T (default -100%)\n\
         \x20 -n, --not-element-of [T] Complement of -e\n\
         \x20 --chop <N> [--stagger <S>] Split merged intervals into chunks of size N",
        crate::VERSION
    );
}

fn parse_range(s: &str) -> Result<(i64, i64), BedError> {
    if let Some((l, r)) = s.split_once(':') {
        let lv: i64 = l
            .parse()
            .map_err(|_| BedError::Usage(format!("invalid --range '{s}'")))?;
        let rv: i64 = r
            .parse()
            .map_err(|_| BedError::Usage(format!("invalid --range '{s}'")))?;
        Ok((lv, rv))
    } else {
        let v: i64 = s
            .parse()
            .map_err(|_| BedError::Usage(format!("invalid --range '{s}'")))?;
        Ok((-v, v))
    }
}

fn try_parse_thresh(arg: &str) -> Option<OverlapThresh> {
    if arg == "-" || arg.starts_with("--") {
        return None;
    }
    let has_minus = arg.starts_with('-');
    let core = if has_minus { &arg[1..] } else { arg };
    if core.is_empty() {
        return None;
    }
    // If no leading '-', only treat as threshold when it does not exist as a file on disk.
    if !has_minus && Path::new(arg).exists() {
        return None;
    }
    if let Some(pct_s) = core.strip_suffix('%') {
        let p: f64 = pct_s.parse().ok()?;
        if p.is_finite() && (0.0..=100.0).contains(&p) {
            return Some(OverlapThresh::Percent(p));
        }
        None
    } else {
        let bp: u64 = core.parse().ok()?;
        Some(OverlapThresh::Bp(bp))
    }
}

#[inline]
fn apply_range(start: u64, end: u64, range: Option<(i64, i64)>) -> Option<(u64, u64)> {
    match range {
        None => Some((start, end)),
        Some((l, r)) => {
            let ns = (start as i64).saturating_add(l).max(0) as u64;
            let ne = (end as i64).saturating_add(r).max(0) as u64;
            if ns < ne {
                Some((ns, ne))
            } else {
                None
            }
        }
    }
}

/// Read all intervals for `target_chrom` from `stream`, applying `range`, and collapse into disjoint sorted `(s, e)`.
fn read_merged_chrom<'a>(
    stream: &mut BedStream<'a>,
    target_chrom: &[u8],
    range: Option<(i64, i64)>,
    out: &mut Vec<(u64, u64)>,
) -> Result<(), BedError> {
    out.clear();
    let needs_sort = matches!(range, Some((l, _)) if l < 0);
    if !needs_sort {
        let mut cur: Option<(u64, u64)> = None;
        while let Some(rec) = stream.peek()? {
            if rec.chrom != target_chrom {
                break;
            }
            let _ = stream.next_rec()?;
            if let Some((s, e)) = apply_range(rec.start, rec.end, range) {
                match cur {
                    None => cur = Some((s, e)),
                    Some((cs, ce)) => {
                        if s <= ce {
                            if e > ce {
                                cur = Some((cs, e));
                            }
                        } else {
                            out.push((cs, ce));
                            cur = Some((s, e));
                        }
                    }
                }
            }
        }
        if let Some(iv) = cur {
            out.push(iv);
        }
    } else {
        let mut tmp: Vec<(u64, u64)> = Vec::new();
        while let Some(rec) = stream.peek()? {
            if rec.chrom != target_chrom {
                break;
            }
            let _ = stream.next_rec()?;
            if let Some((s, e)) = apply_range(rec.start, rec.end, range) {
                tmp.push((s, e));
            }
        }
        tmp.sort_unstable();
        for (s, e) in tmp {
            if let Some(last) = out.last_mut() {
                if s <= last.1 {
                    if e > last.1 {
                        last.1 = e;
                    }
                    continue;
                }
            }
            out.push((s, e));
        }
    }
    Ok(())
}

/// Merge two sorted disjoint interval slices into `dst`.
fn union_two(a: &[(u64, u64)], b: &[(u64, u64)], dst: &mut Vec<(u64, u64)>) {
    dst.clear();
    let (mut i, mut j) = (0, 0);
    let push_iv = |s: u64, e: u64, dst: &mut Vec<(u64, u64)>| {
        if let Some(last) = dst.last_mut() {
            if s <= last.1 {
                if e > last.1 {
                    last.1 = e;
                }
                return;
            }
        }
        dst.push((s, e));
    };
    while i < a.len() && j < b.len() {
        if a[i].0 <= b[j].0 {
            push_iv(a[i].0, a[i].1, dst);
            i += 1;
        } else {
            push_iv(b[j].0, b[j].1, dst);
            j += 1;
        }
    }
    while i < a.len() {
        push_iv(a[i].0, a[i].1, dst);
        i += 1;
    }
    while j < b.len() {
        push_iv(b[j].0, b[j].1, dst);
        j += 1;
    }
}

/// Intersect two sorted disjoint interval slices into `dst`.
fn intersect_two(a: &[(u64, u64)], b: &[(u64, u64)], dst: &mut Vec<(u64, u64)>) {
    dst.clear();
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        let s = a[i].0.max(b[j].0);
        let e = a[i].1.min(b[j].1);
        if s < e {
            dst.push((s, e));
        }
        if a[i].1 <= b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
}

fn next_min_chrom<'a>(streams: &mut [BedStream<'a>]) -> Result<Option<&'a [u8]>, BedError> {
    let mut min_c: Option<&'a [u8]> = None;
    for s in streams.iter_mut() {
        if let Some(rec) = s.peek()? {
            min_c = match min_c {
                None => Some(rec.chrom),
                Some(mc) if rec.chrom < mc => Some(rec.chrom),
                Some(mc) => Some(mc),
            };
        }
    }
    Ok(min_c)
}

fn run_everything_fast_2<'a>(
    s0: &mut BedStream<'a>,
    s1: &mut BedStream<'a>,
    out: &mut OutBuf<'_>,
) -> Result<(), BedError> {
    let mut r0 = s0.next_rec()?;
    let mut r1 = s1.next_rec()?;

    loop {
        let next = match (r0, r1) {
            (Some(a), Some(b)) => {
                if (a.chrom, a.start, a.end) <= (b.chrom, b.start, b.end) {
                    r0 = s0.next_rec()?;
                    a
                } else {
                    r1 = s1.next_rec()?;
                    b
                }
            }
            (Some(a), None) => {
                r0 = s0.next_rec()?;
                a
            }
            (None, Some(b)) => {
                r1 = s1.next_rec()?;
                b
            }
            (None, None) => break,
        };
        out.write_line(next.line)?;
    }
    Ok(())
}

fn run_everything<'a>(
    streams: &mut [BedStream<'a>],
    range: Option<(i64, i64)>,
    out: &mut OutBuf<'_>,
) -> Result<(), BedError> {
    if range.is_none() && streams.len() == 2 {
        let (left, right) = streams.split_at_mut(1);
        return run_everything_fast_2(&mut left[0], &mut right[0], out);
    }
    let needs_sort = matches!(range, Some((l, _)) if l < 0);
    if !needs_sort {
        // Streaming k-way merge with stable file-order tie-breaking.
        loop {
            let mut best_idx: Option<usize> = None;
            let mut best_key: Option<(&[u8], u64, u64)> = None;
            for (fi, s) in streams.iter_mut().enumerate() {
                // Skip records dropped by shrinking range.
                while let Some(rec) = s.peek()? {
                    if let Some((ns, ne)) = apply_range(rec.start, rec.end, range) {
                        let key = (rec.chrom, ns, ne);
                        let is_better = match best_key {
                            None => true,
                            Some(bk) => key < bk,
                        };
                        if is_better {
                            best_key = Some(key);
                            best_idx = Some(fi);
                        }
                        break;
                    } else {
                        let _ = s.next_rec()?;
                    }
                }
            }
            let Some(fi) = best_idx else { break };
            let rec = streams[fi].next_rec()?.unwrap();
            if range.is_none() {
                out.write_line(rec.line)?;
            } else {
                let (ns, ne) = apply_range(rec.start, rec.end, range).unwrap();
                write_padded_rec(out, &rec, ns, ne)?;
            }
        }
    } else {
        // Negative left-range padding can clamp starts to 0; sort per chrom.
        let mut recs: Vec<(u64, u64, usize, usize, BedRec<'a>)> = Vec::new();
        while let Some(chrom) = next_min_chrom(streams)? {
            recs.clear();
            for (fi, s) in streams.iter_mut().enumerate() {
                let mut seq = 0usize;
                while let Some(rec) = s.peek()? {
                    if rec.chrom != chrom {
                        break;
                    }
                    let _ = s.next_rec()?;
                    if let Some((ns, ne)) = apply_range(rec.start, rec.end, range) {
                        recs.push((ns, ne, fi, seq, rec));
                        seq += 1;
                    }
                }
            }
            recs.sort_unstable_by_key(|&(ns, ne, fi, seq, _)| (ns, ne, fi, seq));
            for &(ns, ne, _, _, rec) in &recs {
                write_padded_rec(out, &rec, ns, ne)?;
            }
        }
    }
    Ok(())
}

#[inline]
fn write_padded_rec(
    out: &mut OutBuf<'_>,
    rec: &BedRec<'_>,
    ns: u64,
    ne: u64,
) -> Result<(), BedError> {
    out.push_bytes(rec.chrom);
    out.push_byte(b'\t');
    out.push_u64(ns);
    out.push_byte(b'\t');
    out.push_u64(ne);
    if rec.rest_start < rec.line.len() {
        out.push_bytes(&rec.line[rec.rest_start..]);
    }
    out.push_byte(b'\n');
    out.maybe_flush()
}

fn run_merge_fast_2<'a>(
    s0: &mut BedStream<'a>,
    s1: &mut BedStream<'a>,
    out: &mut OutBuf<'_>,
) -> Result<(), BedError> {
    let mut r0 = s0.next_rec()?;
    let mut r1 = s1.next_rec()?;
    let mut cur_chrom: Option<&[u8]> = None;
    let mut cur_s: u64 = 0;
    let mut cur_e: u64 = 0;

    loop {
        let next = match (r0, r1) {
            (Some(a), Some(b)) => {
                if (a.chrom, a.start, a.end) <= (b.chrom, b.start, b.end) {
                    r0 = s0.next_rec()?;
                    a
                } else {
                    r1 = s1.next_rec()?;
                    b
                }
            }
            (Some(a), None) => {
                r0 = s0.next_rec()?;
                a
            }
            (None, Some(b)) => {
                r1 = s1.next_rec()?;
                b
            }
            (None, None) => break,
        };

        match cur_chrom {
            None => {
                cur_chrom = Some(next.chrom);
                cur_s = next.start;
                cur_e = next.end;
            }
            Some(cc) if cc == next.chrom && next.start <= cur_e => {
                if next.end > cur_e {
                    cur_e = next.end;
                }
            }
            Some(cc) => {
                out.write_bed3(cc, cur_s, cur_e)?;
                cur_chrom = Some(next.chrom);
                cur_s = next.start;
                cur_e = next.end;
            }
        }
    }
    if let Some(cc) = cur_chrom {
        out.write_bed3(cc, cur_s, cur_e)?;
    }
    Ok(())
}

fn run_merge_like<'a>(
    streams: &mut [BedStream<'a>],
    range: Option<(i64, i64)>,
    op: Op,
    out: &mut OutBuf<'_>,
) -> Result<(), BedError> {
    // Ultra-fast zero-buffer streaming path for 1 or 2 files without negative range.
    if op == Op::Merge && range.is_none() && streams.len() == 2 {
        let (left, right) = streams.split_at_mut(1);
        return run_merge_fast_2(&mut left[0], &mut right[0], out);
    }

    let mut per_file: Vec<(u64, u64)> = Vec::new();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    let mut tmp: Vec<(u64, u64)> = Vec::new();

    while let Some(chrom) = next_min_chrom(streams)? {
        merged.clear();
        for s in streams.iter_mut() {
            read_merged_chrom(s, chrom, range, &mut per_file)?;
            if merged.is_empty() {
                std::mem::swap(&mut merged, &mut per_file);
            } else if !per_file.is_empty() {
                union_two(&merged, &per_file, &mut tmp);
                std::mem::swap(&mut merged, &mut tmp);
            }
        }
        if merged.is_empty() {
            continue;
        }
        match op {
            Op::Merge => {
                for &(s, e) in &merged {
                    out.write_bed3(chrom, s, e)?;
                }
            }
            Op::Complement { left_zero } => {
                if left_zero && merged[0].0 > 0 {
                    out.write_bed3(chrom, 0, merged[0].0)?;
                }
                for w in merged.windows(2) {
                    if w[0].1 < w[1].0 {
                        out.write_bed3(chrom, w[0].1, w[1].0)?;
                    }
                }
            }
            Op::Chop { size, stagger } => {
                let step = stagger.unwrap_or(size);
                for &(s, e) in &merged {
                    let mut pos = s;
                    while pos < e {
                        let ce = (pos + size).min(e);
                        out.write_bed3(chrom, pos, ce)?;
                        if stagger.is_some() && ce == e {
                            break;
                        }
                        pos = pos.saturating_add(step);
                    }
                }
            }
            _ => unreachable!(),
        }
    }
    Ok(())
}

fn run_intersect<'a>(
    streams: &mut [BedStream<'a>],
    range: Option<(i64, i64)>,
    out: &mut OutBuf<'_>,
) -> Result<(), BedError> {
    let mut acc: Vec<(u64, u64)> = Vec::new();
    let mut cur: Vec<(u64, u64)> = Vec::new();
    let mut next_acc: Vec<(u64, u64)> = Vec::new();

    while let Some(chrom) = next_min_chrom(streams)? {
        // Check if every stream has this chromosome; if any doesn't, drain those that do and skip!
        let mut all_have = true;
        for s in streams.iter_mut() {
            match s.peek()? {
                Some(r) if r.chrom == chrom => {}
                _ => {
                    all_have = false;
                }
            }
        }
        if !all_have {
            for s in streams.iter_mut() {
                while let Some(r) = s.peek()? {
                    if r.chrom == chrom {
                        let _ = s.next_rec()?;
                    } else {
                        break;
                    }
                }
            }
            continue;
        }

        read_merged_chrom(&mut streams[0], chrom, range, &mut acc)?;
        for s in streams[1..].iter_mut() {
            read_merged_chrom(s, chrom, range, &mut cur)?;
            if !acc.is_empty() {
                intersect_two(&acc, &cur, &mut next_acc);
                std::mem::swap(&mut acc, &mut next_acc);
            }
        }
        for &(s, e) in &acc {
            out.write_bed3(chrom, s, e)?;
        }
    }
    Ok(())
}

fn run_difference<'a>(
    streams: &mut [BedStream<'a>],
    range: Option<(i64, i64)>,
    out: &mut OutBuf<'_>,
) -> Result<(), BedError> {
    let mut a: Vec<(u64, u64)> = Vec::new();
    let mut b: Vec<(u64, u64)> = Vec::new();
    let mut per: Vec<(u64, u64)> = Vec::new();
    let mut tmp: Vec<(u64, u64)> = Vec::new();

    while let Some(chrom) = next_min_chrom(streams)? {
        read_merged_chrom(&mut streams[0], chrom, range, &mut a)?;
        b.clear();
        for s in streams[1..].iter_mut() {
            read_merged_chrom(s, chrom, range, &mut per)?;
            if b.is_empty() {
                std::mem::swap(&mut b, &mut per);
            } else if !per.is_empty() {
                union_two(&b, &per, &mut tmp);
                std::mem::swap(&mut b, &mut tmp);
            }
        }
        if a.is_empty() {
            continue;
        }
        let mut j = 0usize;
        for &(as_, ae) in &a {
            while j < b.len() && b[j].1 <= as_ {
                j += 1;
            }
            let mut cur = as_;
            let mut k = j;
            while k < b.len() && b[k].0 < ae {
                if b[k].0 > cur {
                    out.write_bed3(chrom, cur, b[k].0)?;
                }
                if b[k].1 > cur {
                    cur = b[k].1;
                }
                if cur >= ae {
                    break;
                }
                k += 1;
            }
            if cur < ae {
                out.write_bed3(chrom, cur, ae)?;
            }
        }
    }
    Ok(())
}

fn run_symmdiff<'a>(
    streams: &mut [BedStream<'a>],
    range: Option<(i64, i64)>,
    out: &mut OutBuf<'_>,
) -> Result<(), BedError> {
    const PACK_LIMIT: u64 = 1u64 << 63;
    let mut per: Vec<(u64, u64)> = Vec::new();
    let mut packed: Vec<u64> = Vec::new();
    let mut fallback: Vec<(u64, i32)> = Vec::new();

    while let Some(chrom) = next_min_chrom(streams)? {
        packed.clear();
        fallback.clear();
        let mut use_fallback = false;
        for s in streams.iter_mut() {
            read_merged_chrom(s, chrom, range, &mut per)?;
            for &(iv_s, iv_e) in &per {
                if !use_fallback && iv_e < PACK_LIMIT {
                    packed.push((iv_s << 1) | 1);
                    packed.push(iv_e << 1);
                } else {
                    if !use_fallback {
                        use_fallback = true;
                        for &ev in &packed {
                            fallback.push((ev >> 1, if ev & 1 == 1 { 1 } else { -1 }));
                        }
                        packed.clear();
                    }
                    fallback.push((iv_s, 1));
                    fallback.push((iv_e, -1));
                }
            }
        }
        if !use_fallback {
            if packed.is_empty() {
                continue;
            }
            packed.sort_unstable();
            let mut depth: i32 = 0;
            let mut cur_out: Option<(u64, u64)> = None;
            let mut i = 0;
            while i < packed.len() {
                let pos = packed[i] >> 1;
                let mut j = i;
                while j < packed.len() && (packed[j] >> 1) == pos {
                    depth += if packed[j] & 1 == 1 { 1 } else { -1 };
                    j += 1;
                }
                if j < packed.len() {
                    let next_pos = packed[j] >> 1;
                    if depth == 1 && next_pos > pos {
                        match cur_out {
                            None => cur_out = Some((pos, next_pos)),
                            Some((os, oe)) if pos <= oe => cur_out = Some((os, next_pos)),
                            Some((os, oe)) => {
                                out.write_bed3(chrom, os, oe)?;
                                cur_out = Some((pos, next_pos));
                            }
                        }
                    }
                }
                i = j;
            }
            if let Some((os, oe)) = cur_out {
                out.write_bed3(chrom, os, oe)?;
            }
        } else {
            if fallback.is_empty() {
                continue;
            }
            fallback.sort_unstable_by_key(|&(pos, _)| pos);
            let mut depth: i32 = 0;
            let mut cur_out: Option<(u64, u64)> = None;
            let mut i = 0;
            while i < fallback.len() {
                let pos = fallback[i].0;
                let mut j = i;
                while j < fallback.len() && fallback[j].0 == pos {
                    depth += fallback[j].1;
                    j += 1;
                }
                if j < fallback.len() {
                    let next_pos = fallback[j].0;
                    if depth == 1 && next_pos > pos {
                        match cur_out {
                            None => cur_out = Some((pos, next_pos)),
                            Some((os, oe)) if pos <= oe => cur_out = Some((os, next_pos)),
                            Some((os, oe)) => {
                                out.write_bed3(chrom, os, oe)?;
                                cur_out = Some((pos, next_pos));
                            }
                        }
                    }
                }
                i = j;
            }
            if let Some((os, oe)) = cur_out {
                out.write_bed3(chrom, os, oe)?;
            }
        }
    }
    Ok(())
}

fn run_partition<'a>(
    streams: &mut [BedStream<'a>],
    range: Option<(i64, i64)>,
    out: &mut OutBuf<'_>,
) -> Result<(), BedError> {
    const PACK_LIMIT: u64 = 1u64 << 63;
    let mut packed: Vec<u64> = Vec::new();
    let mut fallback: Vec<(u64, i32)> = Vec::new();

    while let Some(chrom) = next_min_chrom(streams)? {
        packed.clear();
        fallback.clear();
        let mut use_fallback = false;
        for s in streams.iter_mut() {
            while let Some(rec) = s.peek()? {
                if rec.chrom != chrom {
                    break;
                }
                let _ = s.next_rec()?;
                if let Some((iv_s, iv_e)) = apply_range(rec.start, rec.end, range) {
                    if !use_fallback && iv_e < PACK_LIMIT {
                        packed.push((iv_s << 1) | 1);
                        packed.push(iv_e << 1);
                    } else {
                        if !use_fallback {
                            use_fallback = true;
                            for &ev in &packed {
                                fallback.push((ev >> 1, if ev & 1 == 1 { 1 } else { -1 }));
                            }
                            packed.clear();
                        }
                        fallback.push((iv_s, 1));
                        fallback.push((iv_e, -1));
                    }
                }
            }
        }
        if !use_fallback {
            if packed.is_empty() {
                continue;
            }
            packed.sort_unstable();
            let mut depth: i32 = 0;
            let mut i = 0;
            while i < packed.len() {
                let pos = packed[i] >> 1;
                let mut j = i;
                while j < packed.len() && (packed[j] >> 1) == pos {
                    depth += if packed[j] & 1 == 1 { 1 } else { -1 };
                    j += 1;
                }
                if j < packed.len() && depth > 0 {
                    let next_pos = packed[j] >> 1;
                    if next_pos > pos {
                        out.write_bed3(chrom, pos, next_pos)?;
                    }
                }
                i = j;
            }
        } else {
            if fallback.is_empty() {
                continue;
            }
            fallback.sort_unstable_by_key(|&(pos, _)| pos);
            let mut depth: i32 = 0;
            let mut i = 0;
            while i < fallback.len() {
                let pos = fallback[i].0;
                let mut j = i;
                while j < fallback.len() && fallback[j].0 == pos {
                    depth += fallback[j].1;
                    j += 1;
                }
                if j < fallback.len() && depth > 0 {
                    let next_pos = fallback[j].0;
                    if next_pos > pos {
                        out.write_bed3(chrom, pos, next_pos)?;
                    }
                }
                i = j;
            }
        }
    }
    Ok(())
}

fn run_element_of<'a>(
    streams: &mut [BedStream<'a>],
    range: Option<(i64, i64)>,
    thresh: OverlapThresh,
    keep_matching: bool,
    out: &mut OutBuf<'_>,
) -> Result<(), BedError> {
    let mut b: Vec<(u64, u64)> = Vec::new();
    let mut per: Vec<(u64, u64)> = Vec::new();
    let mut tmp: Vec<(u64, u64)> = Vec::new();

    while let Some(chrom) = next_min_chrom(streams)? {
        // Build merged intervals for files 2..N (with --range applied to files 2..N ONLY!).
        b.clear();
        for s in streams[1..].iter_mut() {
            read_merged_chrom(s, chrom, range, &mut per)?;
            if b.is_empty() {
                std::mem::swap(&mut b, &mut per);
            } else if !per.is_empty() {
                union_two(&b, &per, &mut tmp);
                std::mem::swap(&mut b, &mut tmp);
            }
        }

        // Stream file 0 (unpadded!) against disjoint sorted `b`.
        let mut j = 0usize;
        while let Some(rec) = streams[0].peek()? {
            if rec.chrom != chrom {
                break;
            }
            let _ = streams[0].next_rec()?;

            while j < b.len() && b[j].1 <= rec.start {
                j += 1;
            }
            let mut ov: u64 = 0;
            let mut k = j;
            while k < b.len() && b[k].0 < rec.end {
                let s = rec.start.max(b[k].0);
                let e = rec.end.min(b[k].1);
                if e > s {
                    ov += e - s;
                }
                k += 1;
            }

            let len = rec.end - rec.start;
            let qualifies = match thresh {
                OverlapThresh::Bp(bp) => {
                    if bp == 0 {
                        true
                    } else {
                        ov >= bp
                    }
                }
                OverlapThresh::Percent(pct) => {
                    if pct >= 100.0 {
                        ov >= len
                    } else if pct <= 0.0 {
                        ov >= 1
                    } else {
                        (ov as f64) >= (len as f64) * (pct / 100.0)
                    }
                }
            };

            if qualifies == keep_matching {
                out.write_line(rec.line)?;
            }
        }
    }
    Ok(())
}

pub fn run(args: &[String]) -> Result<(), BedError> {
    let mut op: Option<Op> = None;
    let mut chrom: Option<Vec<u8>> = None;
    let mut range: Option<(i64, i64)> = None;
    let mut ec = false;
    let mut header = false;
    let mut files: Vec<String> = Vec::new();
    let mut stagger_opt: Option<u64> = None;
    let mut left_zero_opt = false;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--help" || a == "-h" || a.starts_with("--help-") {
            print_help();
            return Ok(());
        }
        if a == "--version" || a == "-V" {
            println!("bedops (bedops-fast {})", crate::VERSION);
            return Ok(());
        }
        match a {
            "--chrom" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| BedError::Usage("--chrom requires a chromosome name".into()))?;
                chrom = Some(v.as_bytes().to_vec());
            }
            "--range" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| BedError::Usage("--range requires L:R or S".into()))?;
                range = Some(parse_range(v)?);
            }
            "--ec" => ec = true,
            "--header" => header = true,
            "-u" | "--everything" => set_op(&mut op, Op::Everything)?,
            "-m" | "--merge" => set_op(&mut op, Op::Merge)?,
            "-i" | "--intersect" => set_op(&mut op, Op::Intersect)?,
            "-d" | "--difference" => set_op(&mut op, Op::Difference)?,
            "-s" | "--symmdiff" => set_op(&mut op, Op::SymmDiff)?,
            "-p" | "--partition" => set_op(&mut op, Op::Partition)?,
            "-c" | "--complement" => {
                if args.get(i + 1).map(|s| s.as_str()) == Some("-L") {
                    i += 1;
                    left_zero_opt = true;
                }
                set_op(&mut op, Op::Complement { left_zero: left_zero_opt })?;
            }
            "-L" => {
                left_zero_opt = true;
                if let Some(Op::Complement { ref mut left_zero }) = op {
                    *left_zero = true;
                }
            }
            "-e" | "--element-of" => {
                let mut thresh = OverlapThresh::Percent(100.0);
                if let Some(next) = args.get(i + 1) {
                    if let Some(t) = try_parse_thresh(next) {
                        thresh = t;
                        i += 1;
                    }
                }
                set_op(&mut op, Op::ElementOf(thresh))?;
            }
            "-n" | "--not-element-of" => {
                let mut thresh = OverlapThresh::Percent(100.0);
                if let Some(next) = args.get(i + 1) {
                    if let Some(t) = try_parse_thresh(next) {
                        thresh = t;
                        i += 1;
                    }
                }
                set_op(&mut op, Op::NotElementOf(thresh))?;
            }
            "--chop" => {
                let mut size = 1u64;
                if let Some(next) = args.get(i + 1) {
                    if let Ok(n) = next.parse::<u64>() {
                        if n == 0 {
                            return Err(BedError::Usage("--chop size must be >= 1".into()));
                        }
                        size = n;
                        i += 1;
                    }
                }
                set_op(
                    &mut op,
                    Op::Chop {
                        size,
                        stagger: stagger_opt,
                    },
                )?;
            }
            "--stagger" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| BedError::Usage("--stagger requires a positive integer".into()))?;
                let n: u64 = v
                    .parse()
                    .map_err(|_| BedError::Usage(format!("invalid --stagger '{v}'")))?;
                if n == 0 {
                    return Err(BedError::Usage("--stagger must be >= 1".into()));
                }
                stagger_opt = Some(n);
                if let Some(Op::Chop { ref mut stagger, .. }) = op {
                    *stagger = Some(n);
                }
            }
            "-" => files.push("-".into()),
            s if s.starts_with('-') => {
                return Err(BedError::Usage(format!("unknown option '{s}' for bedops")));
            }
            _ => files.push(args[i].clone()),
        }
        i += 1;
    }

    let op = op.ok_or_else(|| BedError::Usage("no bedops operation specified".into()))?;
    let min_files = match op {
        Op::Everything | Op::Merge | Op::Partition | Op::Complement { .. } | Op::Chop { .. } => 1,
        Op::Intersect
        | Op::Difference
        | Op::SymmDiff
        | Op::ElementOf(_)
        | Op::NotElementOf(_) => 2,
    };
    if files.len() < min_files {
        return Err(BedError::Usage(format!(
            "operation requires at least {min_files} input file(s), got {}",
            files.len()
        )));
    }

    let mut datas: Vec<InputData> = Vec::with_capacity(files.len());
    let mut total_bytes = 0usize;
    for f in &files {
        let d = InputData::open(f)?;
        total_bytes += d.as_bytes().len();
        datas.push(d);
    }

    let threads = default_threads();
    let can_parallel = !ec && chrom.is_none() && threads > 1 && total_bytes >= 512 * 1024;
    if can_parallel {
        let indices: Vec<Vec<(&[u8], usize, usize)>> = datas
            .iter()
            .map(|d| index_chroms(d.as_bytes(), header))
            .collect();
        let all_chroms = union_chrom_names(&indices);
        if all_chroms.len() >= 2 {
            let n_threads = threads.min(all_chroms.len());
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n_threads)
                .build()
                .map_err(|e| BedError::Io(format!("failed to create thread pool: {e}")))?;
            let stdout = io::stdout();
            let mut lock = stdout.lock();

            let bufs: Vec<Vec<u8>> = pool.install(|| {
                all_chroms
                    .par_iter()
                    .map(|&ch| {
                        let mut est_in = 0usize;
                        let mut streams: Vec<BedStream<'_>> = Vec::with_capacity(datas.len());
                        for ((d, p), idx) in datas.iter().zip(files.iter()).zip(indices.iter()) {
                            let (s, e) = lookup_chrom_slice(idx, ch);
                            est_in = est_in.saturating_add(e - s);
                            streams.push(BedStream::from_range(d.as_bytes(), s, e, p, header));
                        }
                        let cap = match op {
                            Op::Everything => est_in.saturating_add(est_in / 16),
                            Op::Partition => est_in.saturating_mul(2),
                            _ => est_in,
                        }
                        .max(64 * 1024);
                        let mut out_vec = Vec::with_capacity(cap);
                        let mut out = OutBuf::from_vec(&mut out_vec);
                        execute_op(op, &mut streams, range, &mut out)?;
                        drop(out);
                        Ok(out_vec)
                    })
                    .collect::<Result<Vec<_>, BedError>>()
            })?;
            for b in bufs {
                if !b.is_empty() {
                    lock.write_all(&b)?;
                }
            }
            lock.flush()?;
            return Ok(());
        }
    }

    let mut streams: Vec<BedStream<'_>> = datas
        .iter()
        .zip(files.iter())
        .map(|(d, p)| BedStream::new(d.as_bytes(), p, header, ec, chrom.as_deref()))
        .collect();

    let stdout = io::stdout();
    let mut out = OutBuf::new(stdout.lock());
    execute_op(op, &mut streams, range, &mut out)?;
    out.flush()
}

fn execute_op<'a>(
    op: Op,
    streams: &mut [BedStream<'a>],
    range: Option<(i64, i64)>,
    out: &mut OutBuf<'_>,
) -> Result<(), BedError> {
    match op {
        Op::Everything => run_everything(streams, range, out),
        Op::Merge | Op::Complement { .. } | Op::Chop { .. } => {
            run_merge_like(streams, range, op, out)
        }
        Op::Intersect => run_intersect(streams, range, out),
        Op::Difference => run_difference(streams, range, out),
        Op::SymmDiff => run_symmdiff(streams, range, out),
        Op::Partition => run_partition(streams, range, out),
        Op::ElementOf(t) => run_element_of(streams, range, t, true, out),
        Op::NotElementOf(t) => run_element_of(streams, range, t, false, out),
    }
}

fn set_op(slot: &mut Option<Op>, new_op: Op) -> Result<(), BedError> {
    if slot.is_some() {
        return Err(BedError::Usage(
            "multiple bedops operations specified; choose exactly one".into(),
        ));
    }
    *slot = Some(new_op);
    Ok(())
}
