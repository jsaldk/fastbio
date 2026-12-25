use crate::fastx::{
    push_fastx_record, push_fastx_renamed, push_i64, push_u64, push_wrapped, ChunkedStreamReader,
    FastxRec, PlainFile, RawInput, SliceScanner, StdoutWriter, StreamReader,
};
use crate::parallel::{
    resolve_threads, run_parallel_plain_ordered, run_parallel_stream_ordered, split_plain_fastx,
};
use crate::simd;
use crate::tables::{FxHashMap, BITCNT_TABLE, SEQ_NT16_REV_TABLE, SEQ_NT16_TABLE, SEQ_NT6_TABLE};
use crate::OptParser;
use memchr::memchr;
use std::io::{self, IsTerminal, Read};

#[derive(Default)]
struct OwnedSeq {
    name: Vec<u8>,
    comment: Vec<u8>,
    seq: Vec<u8>,
    qual: Vec<u8>,
}

impl OwnedSeq {
    #[inline]
    fn copy_kseq(&mut self, src: FastxRec<'_>) {
        if !src.name.is_empty() {
            self.name.clear();
            self.name.extend_from_slice(src.name);
        }
        if !src.comment.is_empty() {
            self.comment.clear();
            self.comment.extend_from_slice(src.comment);
        }
        if !src.seq.is_empty() {
            self.seq.clear();
            self.seq.extend_from_slice(src.seq);
        }
        if !src.qual.is_empty() {
            self.qual.clear();
            self.qual.extend_from_slice(src.qual);
        }
    }
}

#[inline]
fn same_pair_name(p: &[u8], q: &[u8]) -> bool {
    if p.len() != q.len() {
        return false;
    }
    let len = p.len();
    let cmp_len = if len > 2
        && p[len - 2] == b'/'
        && q[len - 2] == b'/'
        && p[len - 1].is_ascii_digit()
        && q[len - 1].is_ascii_digit()
    {
        len - 2
    } else {
        len
    };
    p[..cmp_len] == q[..cmp_len]
}

/* ==================== mergepe ==================== */
pub fn run_mergepe(args: &[String]) -> i32 {
    if args.len() < 2 {
        eprintln!("Usage: seqtk mergepe <in1.fq> <in2.fq>");
        return 1;
    }
    let stdout = io::stdout();
    let mut writer = StdoutWriter::new(stdout.lock());
    let mut out = Vec::with_capacity(2 * 1024 * 1024);

    let res: io::Result<()> = (|| {
        let mut r1 = StreamReader::open(&args[0])?;
        let mut r2 = StreamReader::open(&args[1])?;
        let mut warned2 = false;
        while let Some(rec1) = r1.next_record()? {
            if let Some(rec2) = r2.next_record()? {
                push_fastx_record(&mut out, rec1.name, rec1.comment, rec1.seq, rec1.qual, 0);
                push_fastx_record(&mut out, rec2.name, rec2.comment, rec2.seq, rec2.qual, 0);
                if out.len() >= 1024 * 1024 {
                    writer.write_all(&out)?;
                    out.clear();
                }
            } else {
                eprintln!("[W::stk_mergepe] the 2nd file has fewer records.");
                warned2 = true;
                break;
            }
        }
        if !warned2 && r2.next_record()?.is_some() {
            eprintln!("[W::stk_mergepe] the 1st file has fewer records.");
        }
        if !out.is_empty() {
            writer.write_all(&out)?;
        }
        writer.flush()
    })();

    finish_io("mergepe", res)
}

/* ==================== dropse ==================== */
pub fn run_dropse(args: &[String]) -> i32 {
    if args.is_empty() && io::stdin().is_terminal() {
        eprintln!("Usage: seqtk dropse <in.fq>");
        return 1;
    }
    let path = if args.is_empty() { "-" } else { args[0].as_str() };
    let stdout = io::stdout();
    let mut writer = StdoutWriter::new(stdout.lock());
    let mut out = Vec::with_capacity(2 * 1024 * 1024);
    let mut last = OwnedSeq::default();

    let res: io::Result<()> = (|| {
        let mut handle = |rec: FastxRec<'_>, out: &mut Vec<u8>, writer: &mut StdoutWriter<'_>| -> io::Result<()> {
            if !last.name.is_empty() {
                if same_pair_name(&last.name, rec.name) {
                    push_fastx_record(out, &last.name, &last.comment, &last.seq, &last.qual, 0);
                    push_fastx_record(out, rec.name, rec.comment, rec.seq, rec.qual, 0);
                    last.name.clear();
                    if out.len() >= 1024 * 1024 {
                        writer.write_all(out)?;
                        out.clear();
                    }
                } else {
                    last.copy_kseq(rec);
                }
            } else {
                last.copy_kseq(rec);
            }
            Ok(())
        };

        let mut r = StreamReader::open(path)?;
        while let Some(rec) = r.next_record()? {
            handle(rec, &mut out, &mut writer)?;
        }
        if !out.is_empty() {
            writer.write_all(&out)?;
        }
        writer.flush()
    })();

    finish_io("dropse", res)
}

/* ==================== rename ==================== */
pub fn run_rename(args: &[String]) -> i32 {
    if args.is_empty() && io::stdin().is_terminal() {
        eprintln!("Usage: seqtk rename <in.fq> [prefix]");
        return 1;
    }
    let path = if args.is_empty() { "-" } else { args[0].as_str() };
    let prefix: Option<&[u8]> = if args.len() > 1 {
        Some(args[1].as_bytes())
    } else {
        None
    };

    let stdout = io::stdout();
    let mut writer = StdoutWriter::new(stdout.lock());
    let mut out = Vec::with_capacity(2 * 1024 * 1024);
    let mut last = OwnedSeq::default();
    let mut n: u64 = 1;

    let res: io::Result<()> = (|| {
        let mut handle = |rec: FastxRec<'_>, out: &mut Vec<u8>, writer: &mut StdoutWriter<'_>| -> io::Result<()> {
            if !last.name.is_empty() {
                if same_pair_name(&last.name, rec.name) {
                    push_fastx_renamed(out, prefix, n, &last.comment, &last.seq, &last.qual);
                    push_fastx_renamed(out, prefix, n, rec.comment, rec.seq, rec.qual);
                    last.name.clear();
                    n += 1;
                } else {
                    push_fastx_renamed(out, prefix, n, &last.comment, &last.seq, &last.qual);
                    n += 1;
                    last.copy_kseq(rec);
                }
                if out.len() >= 1024 * 1024 {
                    writer.write_all(out)?;
                    out.clear();
                }
            } else {
                last.copy_kseq(rec);
            }
            Ok(())
        };

        let mut r = StreamReader::open(path)?;
        while let Some(rec) = r.next_record()? {
            handle(rec, &mut out, &mut writer)?;
        }
        if !last.name.is_empty() {
            push_fastx_renamed(&mut out, prefix, n, &last.comment, &last.seq, &last.qual);
        }
        if !out.is_empty() {
            writer.write_all(&out)?;
        }
        writer.flush()
    })();

    finish_io("rename", res)
}

/* ==================== cutN ==================== */
#[inline]
fn find_next_cut(seq: &[u8], mut k: usize, min_n: i32, penalty: i32) -> Option<(usize, usize)> {
    let len = seq.len();
    while k < len {
        k = simd::find_next_n15(seq, k);
        if k >= len {
            return None;
        }
        let mut score: i32 = 0;
        let mut max: i32 = -1;
        let mut e: isize = -1;
        let mut i = k;
        while i < len && score >= 0 {
            if SEQ_NT16_TABLE[seq[i] as usize] == 15 {
                score += 1;
            } else {
                score -= penalty;
            }
            if score > max {
                max = score;
                e = i as isize;
            }
            i += 1;
        }
        score = 0;
        max = -1;
        let mut b: isize = -1;
        let mut j = e;
        while j >= 0 && score >= 0 {
            if SEQ_NT16_TABLE[seq[j as usize] as usize] == 15 {
                score += 1;
            } else {
                score -= penalty;
            }
            if score > max {
                max = score;
                b = j;
            }
            j -= 1;
        }
        if (e + 1 - b) >= (min_n as isize) {
            return Some((b as usize, (e + 1) as usize));
        }
        k = (e + 1) as usize;
    }
    None
}

#[inline]
fn push_cutn_seq(out: &mut Vec<u8>, rec: FastxRec<'_>, begin: usize, end: usize) {
    if begin >= end {
        return;
    }
    let has_qual = !rec.qual.is_empty();
    out.push(if has_qual { b'@' } else { b'>' });
    out.extend_from_slice(rec.name);
    out.push(b':');
    push_u64(out, (begin + 1) as u64);
    out.push(b'-');
    push_u64(out, end as u64);
    let seq_end = end.min(rec.seq.len());
    push_wrapped(out, &rec.seq[begin..seq_end], 60);
    if !has_qual {
        return;
    }
    out.extend_from_slice(b"+\n");
    let q_end = end.min(rec.qual.len());
    push_wrapped(out, &rec.qual[begin..q_end], 60);
}

fn process_cutn_record(
    rec: FastxRec<'_>,
    min_n: i32,
    penalty: i32,
    gap_only: bool,
    out: &mut Vec<u8>,
) {
    let mut k = 0usize;
    while let Some((begin, end)) = find_next_cut(rec.seq, k, min_n, penalty) {
        if begin != 0 {
            if gap_only {
                out.extend_from_slice(rec.name);
                out.push(b'\t');
                push_u64(out, begin as u64);
                out.push(b'\t');
                push_u64(out, end as u64);
                out.push(b'\n');
            } else {
                push_cutn_seq(out, rec, k, begin);
            }
        }
        k = end;
    }
    if !gap_only {
        push_cutn_seq(out, rec, k, rec.seq.len());
    }
}

pub fn run_cutn(args: &[String], global_threads: usize) -> i32 {
    let mut min_n = 1000i32;
    let mut penalty = 10i32;
    let mut gap_only = false;
    let mut threads = global_threads;

    let mut parser = OptParser::new(args, "n:p:g@:");
    while let Some((c, val)) = parser.next_opt() {
        match c {
            'n' => min_n = val.unwrap().parse().unwrap_or(1000),
            'p' => penalty = val.unwrap().parse().unwrap_or(10),
            'g' => gap_only = true,
            '@' => threads = val.unwrap().parse().unwrap_or(0),
            _ => return 1,
        }
    }

    let pos_args = parser.rest();
    if pos_args.is_empty() {
        eprintln!();
        eprintln!("Usage:   seqtk cutN [options] <in.fa>\n");
        eprintln!("Options: -n INT    min size of N tract [{}]", min_n);
        eprintln!("         -p INT    penalty for a non-N [{}]", penalty);
        eprintln!("         -g        print gaps only, no sequence\n");
        return 1;
    }

    let path = pos_args[0].as_str();
    let stdout = io::stdout();
    let mut writer = StdoutWriter::new(stdout.lock());

    let res: io::Result<()> = (|| {
        if let Some(pf) = PlainFile::open_if_plain(path)? {
            let eff_t = resolve_threads(threads, Some(pf.len()));
            if eff_t > 1 {
                if let Some(slices) = split_plain_fastx(&pf, 2 * 1024 * 1024)? {
                    if slices.len() >= 2 {
                        run_parallel_plain_ordered(
                            &pf,
                            &slices,
                            eff_t,
                            |s| {
                                let mut out = Vec::with_capacity(if gap_only { 4096 } else { s.len() });
                                let mut sc = SliceScanner::new(s);
                                while let Ok(Some(rec)) = sc.next_record() {
                                    process_cutn_record(rec, min_n, penalty, gap_only, &mut out);
                                }
                                Ok(out)
                            },
                            |buf| writer.write_all(buf),
                        )?;
                        return writer.flush();
                    }
                }
            }
        } else {
            let eff_t = resolve_threads(threads, None);
            if eff_t > 1 {
                let raw = RawInput::open(path)?;
                let chunked = ChunkedStreamReader::from_raw(raw);
                run_parallel_stream_ordered(
                    chunked,
                    eff_t,
                    4 * 1024 * 1024,
                    |s| {
                        let mut out = Vec::with_capacity(if gap_only { 4096 } else { s.len() });
                        let mut sc = SliceScanner::new(s);
                        while let Ok(Some(rec)) = sc.next_record() {
                            process_cutn_record(rec, min_n, penalty, gap_only, &mut out);
                        }
                        Ok(out)
                    },
                    |buf| writer.write_all(buf),
                )?;
                return writer.flush();
            }
        }

        let mut out = Vec::with_capacity(1024 * 1024);
        let mut reader = StreamReader::open(path)?;
        while let Some(rec) = reader.next_record()? {
            process_cutn_record(rec, min_n, penalty, gap_only, &mut out);
            if out.len() >= 1024 * 1024 {
                writer.write_all(&out)?;
                out.clear();
            }
        }
        if !out.is_empty() {
            writer.write_all(&out)?;
        }
        writer.flush()
    })();

    finish_io("cutN", res)
}

/* ==================== gc ==================== */
fn process_gc_record(
    rec: FastxRec<'_>,
    is_at: bool,
    q: f64,
    min_l: usize,
    xdropoff: f64,
    regs: &mut Vec<simd::GcReg>,
    out: &mut Vec<u8>,
) {
    simd::gc_scan(rec.seq, is_at, q, min_l as i32, xdropoff, regs);
    for r in regs.iter() {
        out.extend_from_slice(rec.name);
        out.push(b'\t');
        push_i64(out, r.start as i64);
        out.push(b'\t');
        push_i64(out, r.end as i64);
        out.push(b'\t');
        push_i64(out, r.hits as i64);
        out.push(b'\n');
    }
}

pub fn run_gc(args: &[String], global_threads: usize) -> i32 {
    let mut is_at = false;
    let mut min_l = 20usize;
    let mut frac: f64 = 0.6f32 as f64;
    let mut xdropoff: f64 = 10.0f32 as f64;
    let mut threads = global_threads;

    let mut parser = OptParser::new(args, "wx:f:l:@:");
    while let Some((c, val)) = parser.next_opt() {
        match c {
            'x' => xdropoff = val.unwrap().parse().unwrap_or(10.0),
            'w' => is_at = true,
            'f' => frac = val.unwrap().parse().unwrap_or(0.6),
            'l' => min_l = val.unwrap().parse::<i32>().unwrap_or(20).max(0) as usize,
            '@' => threads = val.unwrap().parse().unwrap_or(0),
            _ => {}
        }
    }

    let pos_args = parser.rest();
    if pos_args.is_empty() {
        eprintln!("Usage: seqtk gc [options] <in.fa>");
        eprintln!("Options:");
        eprintln!("  -w         identify high-AT regions");
        eprintln!("  -f FLOAT   min GC fraction (or AT fraction for -w) [{:.2}]", frac);
        eprintln!("  -l INT     min region length to output [{}]", min_l);
        eprintln!("  -x FLOAT   X-dropoff [{:.1}]", xdropoff);
        return 1;
    }

    let q = (1.0f32 as f64 - frac) / frac;
    let path = pos_args[0].as_str();
    let stdout = io::stdout();
    let mut writer = StdoutWriter::new(stdout.lock());

    let res: io::Result<()> = (|| {
        if let Some(pf) = PlainFile::open_if_plain(path)? {
            let eff_t = resolve_threads(threads, Some(pf.len()));
            if eff_t > 1 {
                if let Some(slices) = split_plain_fastx(&pf, 2 * 1024 * 1024)? {
                    if slices.len() >= 2 {
                        run_parallel_plain_ordered(
                            &pf,
                            &slices,
                            eff_t,
                            |s| {
                                let mut out = Vec::with_capacity(8192);
                                let mut regs = Vec::new();
                                let mut sc = SliceScanner::new(s);
                                while let Ok(Some(rec)) = sc.next_record() {
                                    process_gc_record(rec, is_at, q, min_l, xdropoff, &mut regs, &mut out);
                                }
                                Ok(out)
                            },
                            |buf| writer.write_all(buf),
                        )?;
                        return writer.flush();
                    }
                }
            }
        } else {
            let eff_t = resolve_threads(threads, None);
            if eff_t > 1 {
                let raw = RawInput::open(path)?;
                let chunked = ChunkedStreamReader::from_raw(raw);
                run_parallel_stream_ordered(
                    chunked,
                    eff_t,
                    4 * 1024 * 1024,
                    |s| {
                        let mut out = Vec::with_capacity(8192);
                        let mut regs = Vec::new();
                        let mut sc = SliceScanner::new(s);
                        while let Ok(Some(rec)) = sc.next_record() {
                            process_gc_record(rec, is_at, q, min_l, xdropoff, &mut regs, &mut out);
                        }
                        Ok(out)
                    },
                    |buf| writer.write_all(buf),
                )?;
                return writer.flush();
            }
        }

        let mut out = Vec::with_capacity(1024 * 1024);
        let mut regs = Vec::new();
        let mut reader = StreamReader::open(path)?;
        while let Some(rec) = reader.next_record()? {
            process_gc_record(rec, is_at, q, min_l, xdropoff, &mut regs, &mut out);
            if out.len() >= 1024 * 1024 {
                writer.write_all(&out)?;
                out.clear();
            }
        }
        if !out.is_empty() {
            writer.write_all(&out)?;
        }
        writer.flush()
    })();

    finish_io("gc", res)
}

/* ==================== hety ==================== */
pub fn run_hety(args: &[String]) -> i32 {
    let mut win_size = 50000usize;
    let mut n_start = 5usize;
    let mut is_lower_mask = false;

    if args.is_empty() {
        eprintln!();
        eprintln!("Usage:   seqtk hety [options] <in.fa>\n");
        eprintln!("Options: -w INT   window size [{}]", win_size);
        eprintln!("         -t INT   # start positions in a window [{}]", n_start);
        eprintln!("         -m       treat lowercases as masked\n");
        return 1;
    }

    let mut parser = OptParser::new(args, "w:t:m@:");
    while let Some((c, val)) = parser.next_opt() {
        match c {
            'w' => win_size = val.unwrap().parse::<i32>().unwrap_or(50000).max(1) as usize,
            't' => n_start = val.unwrap().parse::<i32>().unwrap_or(5).max(1) as usize,
            'm' => is_lower_mask = true,
            '@' => {}
            _ => {}
        }
    }

    let pos_args = parser.rest();
    if pos_args.is_empty() {
        return 1;
    }

    let win_step = (win_size / n_start).max(1);
    let mut buf = vec![0u8; win_size];
    let stdout = io::stdout();
    let mut writer = StdoutWriter::new(stdout.lock());
    let mut out = Vec::with_capacity(1024 * 1024);

    let res: io::Result<()> = (|| {
        let proc_rec = |rec: FastxRec<'_>, buf: &mut [u8], out: &mut Vec<u8>| {
            let l = rec.seq.len();
            let mut cnt = [0u32; 3];
            let mut next = 0usize;
            for i in 0..=l {
                if (i >= win_size && i % win_step == 0) || i == l {
                    if i == l && l >= win_size {
                        for y in (l - win_size)..next {
                            cnt[buf[y % win_size] as usize] -= 1;
                        }
                    }
                    let tot = cnt[1] + cnt[2];
                    if tot > 0 {
                        let rate = (cnt[2] as f64) / (tot as f64) * (win_size as f64);
                        simd::fmt_hety_row(
                            rec.name,
                            next as i32,
                            i as i32,
                            rate,
                            tot as i32,
                            cnt[2] as i32,
                            out,
                        );
                    }
                    next = i;
                }
                if i < l {
                    let y = i % win_size;
                    let mut c = rec.seq[i];
                    if is_lower_mask && c.is_ascii_lowercase() {
                        c = b'N';
                    }
                    let x = BITCNT_TABLE[SEQ_NT16_TABLE[c as usize] as usize];
                    if i >= win_size {
                        cnt[buf[y] as usize] -= 1;
                    }
                    let z: u8 = if x > 2 {
                        0
                    } else if x == 2 {
                        2
                    } else {
                        1
                    };
                    buf[y] = z;
                    cnt[z as usize] += 1;
                }
            }
        };

        let mut r = StreamReader::open(&pos_args[0])?;
        while let Some(rec) = r.next_record()? {
            proc_rec(rec, &mut buf, &mut out);
            if out.len() >= 1024 * 1024 {
                writer.write_all(&out)?;
                out.clear();
            }
        }
        if !out.is_empty() {
            writer.write_all(&out)?;
        }
        writer.flush()
    })();

    finish_io("hety", res)
}

/* ==================== listhet ==================== */
pub fn run_listhet(args: &[String]) -> i32 {
    if args.is_empty() {
        eprintln!("Usage: seqtk listhet <in.fa>");
        return 1;
    }
    let stdout = io::stdout();
    let mut writer = StdoutWriter::new(stdout.lock());
    let mut out = Vec::with_capacity(1024 * 1024);

    let res: io::Result<()> = (|| {
        let proc_rec = |rec: FastxRec<'_>, out: &mut Vec<u8>, writer: &mut StdoutWriter<'_>| -> io::Result<()> {
            let mut i = 0usize;
            while i < rec.seq.len() {
                let idx = simd::find_next_het(rec.seq, i);
                if idx >= rec.seq.len() {
                    break;
                }
                out.extend_from_slice(rec.name);
                out.push(b'\t');
                push_u64(out, (idx + 1) as u64);
                out.push(b'\t');
                out.push(rec.seq[idx]);
                out.push(b'\n');
                if out.len() >= 1024 * 1024 {
                    writer.write_all(out)?;
                    out.clear();
                }
                i = idx + 1;
            }
            Ok(())
        };

        let mut r = StreamReader::open(&args[0])?;
        while let Some(rec) = r.next_record()? {
            proc_rec(rec, &mut out, &mut writer)?;
        }
        if !out.is_empty() {
            writer.write_all(&out)?;
        }
        writer.flush()
    })();

    finish_io("listhet", res)
}

/* ==================== randbase ==================== */
pub fn run_randbase(args: &[String]) -> i32 {
    if args.is_empty() {
        eprintln!("Usage: seqtk randbase <in.fa>");
        return 1;
    }
    let stdout = io::stdout();
    let mut writer = StdoutWriter::new(stdout.lock());
    let mut out = Vec::with_capacity(2 * 1024 * 1024);
    let mut tmp = Vec::new();

    let res: io::Result<()> = (|| {
        let proc_rec = |rec: FastxRec<'_>, tmp: &mut Vec<u8>, out: &mut Vec<u8>, writer: &mut StdoutWriter<'_>| -> io::Result<()> {
            tmp.clear();
            tmp.extend_from_slice(rec.seq);
            let mut i = 0usize;
            while i < tmp.len() {
                let idx = simd::find_next_het(tmp, i);
                if idx >= tmp.len() {
                    break;
                }
                let b = tmp[idx];
                let c = SEQ_NT16_TABLE[b as usize];
                let m = if unsafe { simd::drand48() } < 0.5 { 1 } else { 0 };
                let mut k = 0;
                let mut chosen = 0usize;
                for j in 0..4 {
                    if ((1u8 << j) & c) == 0 {
                        continue;
                    }
                    if k == m {
                        chosen = j;
                        break;
                    }
                    k += 1;
                }
                tmp[idx] = if b.is_ascii_lowercase() {
                    b"acgt"[chosen]
                } else {
                    b"ACGT"[chosen]
                };
                i = idx + 1;
            }
            out.push(b'>');
            out.extend_from_slice(rec.name);
            push_wrapped(out, tmp, 60);
            if out.len() >= 1024 * 1024 {
                writer.write_all(out)?;
                out.clear();
            }
            Ok(())
        };

        let mut r = StreamReader::open(&args[0])?;
        while let Some(rec) = r.next_record()? {
            proc_rec(rec, &mut tmp, &mut out, &mut writer)?;
        }
        if !out.is_empty() {
            writer.write_all(&out)?;
        }
        writer.flush()
    })();

    finish_io("randbase", res)
}

/* ==================== famask ==================== */
pub fn run_famask(args: &[String]) -> i32 {
    let mut parser = OptParser::new(args, "@:");
    while parser.next_opt().is_some() {}
    let pos_args = parser.rest();
    if pos_args.len() < 2 {
        eprintln!("Usage: seqtk famask <src.fa> <mask.fa>");
        return 1;
    }

    let stdout = io::stdout();
    let mut writer = StdoutWriter::new(stdout.lock());
    let mut out = Vec::with_capacity(2 * 1024 * 1024);
    let mut tmp = Vec::new();

    let res: io::Result<()> = (|| {
        let mut r0 = StreamReader::open(&pos_args[0])?;
        let mut r1 = StreamReader::open(&pos_args[1])?;
        while let Some(s0) = r0.next_record()? {
            let s1_opt = r1.next_record()?;
            let (n1, seq1) = match &s1_opt {
                Some(s) => (s.name, s.seq),
                None => (&b""[..], &b""[..]),
            };
            if s0.name != n1 {
                eprintln!(
                    "[stk_famask] Different sequence names: {} != {}",
                    String::from_utf8_lossy(s0.name),
                    String::from_utf8_lossy(n1)
                );
            }
            if s0.seq.len() != seq1.len() {
                eprintln!(
                    "[stk_famask] Unequal sequence length: {} != {}",
                    s0.seq.len(),
                    seq1.len()
                );
            }
            let min_l = s0.seq.len().min(seq1.len());
            tmp.clear();
            tmp.reserve(min_l);
            for (&s_byte, &c1) in s0.seq.iter().zip(seq1.iter()).take(min_l) {
                let mut c0 = s_byte;
                if c1 == b'x' {
                    c0 = c0.to_ascii_lowercase();
                } else if c1 != b'X' {
                    c0 = c1;
                }
                tmp.push(c0);
            }
            out.push(b'>');
            out.extend_from_slice(s0.name);
            push_wrapped(&mut out, &tmp, 60);
            if out.len() >= 1024 * 1024 {
                writer.write_all(&out)?;
                out.clear();
            }
        }
        if !out.is_empty() {
            writer.write_all(&out)?;
        }
        writer.flush()
    })();

    finish_io("famask", res)
}

/* ==================== mergefa ==================== */
pub fn run_mergefa(args: &[String]) -> i32 {
    let mut is_intersect = false;
    let mut is_haploid = false;
    let mut is_mask = false;
    let mut is_randhet = false;
    let mut qual: i32 = 0;

    let mut parser = OptParser::new(args, "himrq:@:");
    while let Some((c, val)) = parser.next_opt() {
        match c {
            'i' => is_intersect = true,
            'h' => is_haploid = true,
            'm' => is_mask = true,
            'r' => is_randhet = true,
            'q' => qual = val.unwrap().parse().unwrap_or(0),
            '@' => {}
            _ => {}
        }
    }

    if is_mask && is_intersect {
        eprintln!("[stk_mergefa] `-i' and `-h' cannot be applied at the same time.");
        return 1;
    }
    let pos_args = parser.rest();
    if pos_args.len() < 2 {
        eprintln!("\nUsage: seqtk mergefa [options] <in1.fa> <in2.fa>\n");
        eprintln!("Options: -q INT   quality threshold [0]");
        eprintln!("         -i       take intersection");
        eprintln!("         -m       convert to lowercase when one of the input base is N");
        eprintln!("         -r       pick a random allele from het");
        eprintln!("         -h       suppress hets in the input\n");
        return 1;
    }

    unsafe { simd::srand48(11) };
    let mut cnt = [0u64; 5];
    let stdout = io::stdout();
    let mut writer = StdoutWriter::new(stdout.lock());
    let mut out = Vec::with_capacity(2 * 1024 * 1024);
    let mut tmp = Vec::new();

    let res: io::Result<()> = (|| {
        let mut r0 = StreamReader::open(&pos_args[0])?;
        let mut r1 = StreamReader::open(&pos_args[1])?;
        while let Some(s0) = r0.next_record()? {
            let s1_opt = r1.next_record()?;
            let (n1, seq1, qual1) = match &s1_opt {
                Some(s) => (s.name, s.seq, s.qual),
                None => (&b""[..], &b""[..], &b""[..]),
            };
            if s0.name != n1 {
                eprintln!(
                    "[stk_mergefa] Different sequence names: {} != {}",
                    String::from_utf8_lossy(s0.name),
                    String::from_utf8_lossy(n1)
                );
            }
            if s0.seq.len() != seq1.len() {
                eprintln!(
                    "[stk_mergefa] Unequal sequence length: {} != {}",
                    s0.seq.len(),
                    seq1.len()
                );
            }
            let min_l = s0.seq.len().min(seq1.len());
            tmp.clear();
            tmp.reserve(min_l);
            for l in 0..min_l {
                let mut c0 = s0.seq[l];
                let mut c1 = seq1[l];
                if !s0.qual.is_empty() && (s0.qual[l] as i8 as i32) - 33 < qual {
                    c0 = c0.to_ascii_lowercase();
                }
                if !qual1.is_empty() && (qual1[l] as i8 as i32) - 33 < qual {
                    c1 = c1.to_ascii_lowercase();
                }
                let mut is_upper = if is_intersect || is_mask {
                    c0.is_ascii_uppercase() || c1.is_ascii_uppercase()
                } else {
                    c0.is_ascii_uppercase() && c1.is_ascii_uppercase()
                };
                let mut n0 = SEQ_NT16_TABLE[c0 as usize];
                let mut n1 = SEQ_NT16_TABLE[c1 as usize];
                if n0 == 0 {
                    n0 = 15;
                }
                if n1 == 0 {
                    n1 = 15;
                }
                let b0 = BITCNT_TABLE[n0 as usize];
                let b1 = BITCNT_TABLE[n1 as usize];
                if is_upper {
                    if b0 == 1 && b1 == 1 {
                        if n0 == n1 {
                            cnt[0] += 1;
                        } else {
                            cnt[1] += 1;
                        }
                    } else if b0 == 1 && b1 == 2 {
                        cnt[2] += 1;
                    } else if b0 == 2 && b1 == 1 {
                        cnt[3] += 1;
                    } else if b0 == 2 && b1 == 2 {
                        cnt[4] += 1;
                    }
                }
                if is_haploid && (b0 > 1 || b1 > 1) {
                    is_upper = false;
                }
                if is_intersect {
                    n0 &= n1;
                    if n0 == 0 {
                        is_upper = false;
                    }
                } else if is_mask {
                    if n0 == 15 || n1 == 15 {
                        is_upper = false;
                    }
                    n0 &= n1;
                    if n0 == 0 {
                        is_upper = false;
                    }
                } else if is_randhet {
                    if b0 == 1 && b1 == 1 {
                        n0 |= n1;
                    } else if ((b0 == 1 && b1 == 2) || (b0 == 2 && b1 == 1)) && (n0 & n1) != 0 {
                        n0 = if (unsafe { simd::lrand48() } & 1) != 0 {
                            n0 & n1
                        } else {
                            n0 | n1
                        };
                    } else if b0 == 2 && b1 == 2 && n0 == n1 {
                        if (unsafe { simd::lrand48() } & 1) != 0 {
                            if (unsafe { simd::lrand48() } & 1) != 0 {
                                let mut bit = 8u8;
                                while bit >= 1 {
                                    if (n0 & bit) != 0 {
                                        n0 &= bit;
                                    }
                                    bit >>= 1;
                                }
                            } else {
                                let mut bit = 1u8;
                                while bit <= 8 {
                                    if (n0 & bit) != 0 {
                                        n0 &= bit;
                                    }
                                    bit <<= 1;
                                }
                            }
                        }
                    } else {
                        is_upper = false;
                    }
                } else {
                    n0 |= n1;
                }
                let mut out_c = SEQ_NT16_REV_TABLE[n0 as usize];
                if !is_upper {
                    out_c = out_c.to_ascii_lowercase();
                }
                tmp.push(out_c);
            }
            out.push(b'>');
            out.extend_from_slice(s0.name);
            push_wrapped(&mut out, &tmp, 60);
            if out.len() >= 1024 * 1024 {
                writer.write_all(&out)?;
                out.clear();
            }
        }
        if !out.is_empty() {
            writer.write_all(&out)?;
        }
        writer.flush()
    })();

    eprintln!(
        "[stk_mergefa] (same,diff,hom-het,het-hom,het-het)=({},{},{},{},{})",
        cnt[0], cnt[1], cnt[2], cnt[3], cnt[4]
    );
    finish_io("mergefa", res)
}

/* ==================== mutfa ==================== */
pub fn run_mutfa(args: &[String]) -> i32 {
    if args.len() < 2 {
        eprintln!("Usage: seqtk mutfa <in.fa> <in.snp>\n");
        eprintln!("Note: <in.snp> contains at least four columns per line which are:");
        eprintln!("      'chr  1-based-pos  any  base-changed-to'.");
        return 1;
    }

    let mut mut_map: FxHashMap<Box<[u8]>, Vec<(isize, u8)>> = FxHashMap::default();
    let res_snp: io::Result<()> = (|| {
        let mut raw = RawInput::open(&args[1])?;
        let mut data = Vec::new();
        raw.read_to_end(&mut data)?;

        let is_sp = |b: u8| matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c);
        let mut pos = 0usize;
        let len = data.len();
        let next_tok = |pos: &mut usize| -> Option<(&[u8], u8)> {
            if *pos >= len {
                return None;
            }
            let s = *pos;
            while *pos < len && !is_sp(data[*pos]) {
                *pos += 1;
            }
            let tok = &data[s..*pos];
            let d = if *pos < len {
                let c = data[*pos];
                *pos += 1;
                c
            } else {
                0
            };
            Some((tok, d))
        };

        while let Some((chr, _)) = next_tok(&mut pos) {
            let beg: isize = match next_tok(&mut pos) {
                Some((t, _)) if !t.is_empty() => {
                    std::str::from_utf8(t)
                        .ok()
                        .and_then(|s| s.parse::<isize>().ok())
                        .unwrap_or(0)
                        - 1
                }
                _ => 0,
            };
            let _col3 = next_tok(&mut pos);
            let (col4, dret) = next_tok(&mut pos).unwrap_or((&b""[..], 0));
            if dret != b'\n' && dret != 0 {
                match memchr(b'\n', &data[pos..]) {
                    Some(off) => pos += off + 1,
                    None => pos = len,
                }
            }
            if col4.len() == 1 && col4[0].is_ascii_alphabetic() {
                if let Some(list) = mut_map.get_mut(chr) {
                    list.push((beg, col4[0]));
                } else {
                    mut_map.insert(chr.to_vec().into_boxed_slice(), vec![(beg, col4[0])]);
                }
            }
        }
        Ok(())
    })();

    if let Err(e) = res_snp {
        eprintln!("[mutfa] failed to read {}: {}", args[1], e);
        return 1;
    }

    let stdout = io::stdout();
    let mut writer = StdoutWriter::new(stdout.lock());
    let mut out = Vec::with_capacity(2 * 1024 * 1024);
    let mut tmp = Vec::new();

    let res: io::Result<()> = (|| {
        let proc_rec = |rec: FastxRec<'_>, tmp: &mut Vec<u8>, out: &mut Vec<u8>, writer: &mut StdoutWriter<'_>| -> io::Result<()> {
            let seq_slice: &[u8] = if let Some(list) = mut_map.get(rec.name) {
                tmp.clear();
                tmp.extend_from_slice(rec.seq);
                for &(beg, base) in list {
                    if beg >= 0 && (beg as usize) < tmp.len() {
                        tmp[beg as usize] = base;
                    }
                }
                tmp.as_slice()
            } else {
                rec.seq
            };
            out.push(b'>');
            out.extend_from_slice(rec.name);
            push_wrapped(out, seq_slice, 60);
            if out.len() >= 1024 * 1024 {
                writer.write_all(out)?;
                out.clear();
            }
            Ok(())
        };

        let mut r = StreamReader::open(&args[0])?;
        while let Some(rec) = r.next_record()? {
            proc_rec(rec, &mut tmp, &mut out, &mut writer)?;
        }
        if !out.is_empty() {
            writer.write_all(&out)?;
        }
        writer.flush()
    })();

    finish_io("mutfa", res)
}

/* ==================== hrun (bonus undocumented in seqtk 1.1) ==================== */
pub fn run_hrun(args: &[String]) -> i32 {
    let mut min_len = 7usize;
    if args.is_empty() {
        eprintln!("Usage: seqtk hrun <in.fa> [minLen={}]", min_len);
        return 1;
    }
    if args.len() >= 2 {
        min_len = args[1].parse::<i32>().unwrap_or(7).max(1) as usize;
    }
    let stdout = io::stdout();
    let mut writer = StdoutWriter::new(stdout.lock());
    let mut out = Vec::with_capacity(1024 * 1024);

    let res: io::Result<()> = (|| {
        let mut r = StreamReader::open(&args[0])?;
        let mut last_name: Vec<u8> = Vec::new();
        let mut c: u8 = 0;
        let mut l: usize = 0;
        let mut beg: usize = 0;
        while let Some(rec) = r.next_record()? {
            last_name.clear();
            last_name.extend_from_slice(rec.name);
            if rec.seq.is_empty() {
                continue;
            }
            c = rec.seq[0];
            l = 1;
            beg = 0;
            for i in 1..rec.seq.len() {
                if rec.seq[i] != c {
                    if l >= min_len {
                        out.extend_from_slice(rec.name);
                        out.push(b'\t');
                        push_u64(&mut out, beg as u64);
                        out.push(b'\t');
                        push_u64(&mut out, (beg + l) as u64);
                        out.push(b'\t');
                        out.push(c);
                        out.push(b'\n');
                    }
                    c = rec.seq[i];
                    l = 1;
                    beg = i;
                } else {
                    l += 1;
                }
            }
            if out.len() >= 1024 * 1024 {
                writer.write_all(&out)?;
                out.clear();
            }
        }
        if l >= min_len && !last_name.is_empty() {
            out.extend_from_slice(&last_name);
            out.push(b'\t');
            push_u64(&mut out, beg as u64);
            out.push(b'\t');
            push_u64(&mut out, (beg + l) as u64);
            out.push(b'\t');
            out.push(c);
            out.push(b'\n');
        }
        if !out.is_empty() {
            writer.write_all(&out)?;
        }
        writer.flush()
    })();

    finish_io("hrun", res)
}

/* ==================== kfreq (bonus undocumented in seqtk 1.1) ==================== */
pub fn run_kfreq(args: &[String]) -> i32 {
    if args.is_empty() {
        eprintln!("Usage: seqtk kfreq <kmer> <in.fa>");
        return 1;
    }
    let kmer_bytes = args[0].as_bytes();
    let l = kmer_bytes.len();
    let mut kmer: usize = 0;
    for &b in kmer_bytes {
        let c = SEQ_NT6_TABLE[b as usize] as usize;
        if !(1..=4).contains(&c) {
            eprintln!("[kfreq] invalid k-mer base");
            return 1;
        }
        kmer = (kmer << 2) | (c - 1);
    }
    let mask = (1usize << (2 * l)) - 1;
    let mut nei = vec![0u8; 1usize << (2 * l)];
    for i in 0..l {
        let x = kmer & !(3usize << (2 * i));
        for j in 0..4usize {
            nei[x | (j << (2 * i))] = 1;
        }
    }
    let path = if args.len() < 2 { "-" } else { args[1].as_str() };
    let stdout = io::stdout();
    let mut writer = StdoutWriter::new(stdout.lock());
    let mut out = Vec::with_capacity(1024 * 1024);

    let res: io::Result<()> = (|| {
        let mut r = StreamReader::open(path)?;
        while let Some(rec) = r.next_record()? {
            let mut x0 = 0usize;
            let mut x1 = 0usize;
            let mut k = 0usize;
            let mut cnt = [0i32; 2];
            let mut cnt_nei = [0i32; 2];
            for &b in rec.seq {
                let c = SEQ_NT6_TABLE[b as usize] as usize;
                if (1..=4).contains(&c) {
                    x0 = ((x0 << 2) | (c - 1)) & mask;
                    x1 = (x1 >> 2) | ((4 - c) << (2 * (l - 1)));
                    if k < l {
                        k += 1;
                    }
                    if k == l {
                        if x0 == kmer {
                            cnt[0] += 1;
                        } else if x1 == kmer {
                            cnt[1] += 1;
                        }
                        if nei[x0] != 0 {
                            cnt_nei[0] += 1;
                        } else if nei[x1] != 0 {
                            cnt_nei[1] += 1;
                        }
                    }
                } else {
                    k = 0;
                }
            }
            let which = if cnt_nei[0] > cnt_nei[1] { 0 } else { 1 };
            out.extend_from_slice(rec.name);
            out.push(b'\t');
            push_u64(&mut out, rec.seq.len() as u64);
            out.push(b'\t');
            out.push(if which == 0 { b'+' } else { b'-' });
            out.push(b'\t');
            push_i64(&mut out, cnt_nei[which] as i64);
            out.push(b'\t');
            push_i64(&mut out, cnt[which] as i64);
            out.push(b'\n');
            if out.len() >= 1024 * 1024 {
                writer.write_all(&out)?;
                out.clear();
            }
        }
        if !out.is_empty() {
            writer.write_all(&out)?;
        }
        writer.flush()
    })();

    finish_io("kfreq", res)
}

#[inline]
fn finish_io(name: &str, res: io::Result<()>) -> i32 {
    match res {
        Ok(()) => 0,
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => 0,
        Err(e) => {
            eprintln!("[{}] I/O error: {}", name, e);
            1
        }
    }
}
