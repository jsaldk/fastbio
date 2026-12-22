use std::fs::File;
use std::io::{self, BufWriter, Write};

use rayon::prelude::*;

use crate::bam::{
    BamRecRef, BAM_FREAD1, BAM_FREAD2, BAM_FREVERSE, BAM_FSECONDARY, BAM_FSUPPLEMENTARY,
};
use crate::io_util::{init_thread_pool, AlignmentInput};
use crate::simd;

fn parse_flag_int(s: &str) -> io::Result<u16> {
    let v = if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u16::from_str_radix(hex, 16)
    } else {
        s.parse::<u16>()
    };
    v.map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, format!("invalid flag '{}'", s)))
}

#[derive(Clone, Copy)]
struct FastxOpts {
    is_fastq: bool,
    req_flags: u16,
    excl_flags: u16,
    excl_all_flags: u16,
    append_pair_num: bool,
    default_qual: u8,
}

#[inline]
fn format_fastx_record(rec: BamRecRef<'_>, opts: FastxOpts, out: &mut Vec<u8>) {
    let flag = rec.flag();
    out.push(if opts.is_fastq { b'@' } else { b'>' });
    out.extend_from_slice(rec.qname());
    if opts.append_pair_num {
        let r1 = (flag & BAM_FREAD1) != 0;
        let r2 = (flag & BAM_FREAD2) != 0;
        if r1 && !r2 {
            out.extend_from_slice(b"/1");
        } else if r2 && !r1 {
            out.extend_from_slice(b"/2");
        }
    }
    out.push(b'\n');

    let l_seq = rec.l_seq();
    let is_rev = (flag & BAM_FREVERSE) != 0;
    if l_seq > 0 {
        let s = out.len();
        out.reserve(l_seq);
        unsafe {
            out.set_len(s + l_seq);
        }
        if is_rev {
            simd::decode_seq_revcomp(rec.seq_packed(), l_seq, &mut out[s..s + l_seq]);
        } else {
            simd::decode_seq(rec.seq_packed(), l_seq, &mut out[s..s + l_seq]);
        }
    }
    out.push(b'\n');

    if opts.is_fastq {
        out.extend_from_slice(b"+\n");
        if l_seq > 0 {
            let qual = rec.qual();
            let s = out.len();
            if qual[0] == 0xFF {
                out.resize(s + l_seq, opts.default_qual.saturating_add(33));
            } else {
                out.reserve(l_seq);
                unsafe {
                    out.set_len(s + l_seq);
                }
                if is_rev {
                    simd::qual_to_ascii_rev(qual, &mut out[s..s + l_seq]);
                } else {
                    simd::qual_to_ascii(qual, &mut out[s..s + l_seq]);
                }
            }
        }
        out.push(b'\n');
    }
}

/// Classify read destination: 1 = READ1, 2 = READ2, 0 = other (neither or both).
#[inline(always)]
fn read_class(flag: u16) -> u8 {
    let r1 = (flag & BAM_FREAD1) != 0;
    let r2 = (flag & BAM_FREAD2) != 0;
    match (r1, r2) {
        (true, false) => 1,
        (false, true) => 2,
        _ => 0,
    }
}

pub fn run(args: &[String], is_fastq: bool) -> io::Result<()> {
    let mut out1_path: Option<String> = None;
    let mut out2_path: Option<String> = None;
    let mut out0_path: Option<String> = None;
    let mut outs_path: Option<String> = None;
    let mut force_n = false;
    let mut force_cap_n = false;
    let mut req_flags: u16 = 0;
    let mut excl_flags: u16 = BAM_FSECONDARY | BAM_FSUPPLEMENTARY;
    let mut excl_all_flags: u16 = 0;
    let mut default_qual: u8 = 1;
    let mut threads: usize = 1;
    let mut input_path: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-1" {
            i += 1;
            out1_path = Some(args.get(i).ok_or_else(|| missing_arg("-1"))?.clone());
        } else if a == "-2" {
            i += 1;
            out2_path = Some(args.get(i).ok_or_else(|| missing_arg("-2"))?.clone());
        } else if a == "-0" {
            i += 1;
            out0_path = Some(args.get(i).ok_or_else(|| missing_arg("-0"))?.clone());
        } else if a == "-s" {
            i += 1;
            outs_path = Some(args.get(i).ok_or_else(|| missing_arg("-s"))?.clone());
        } else if a == "-n" {
            force_n = true;
            force_cap_n = false;
        } else if a == "-N" {
            force_cap_n = true;
            force_n = false;
        } else if a == "-f" {
            i += 1;
            req_flags |= parse_flag_int(args.get(i).ok_or_else(|| missing_arg("-f"))?)?;
        } else if a == "-F" {
            i += 1;
            excl_flags |= parse_flag_int(args.get(i).ok_or_else(|| missing_arg("-F"))?)?;
        } else if a == "-G" {
            i += 1;
            excl_all_flags |= parse_flag_int(args.get(i).ok_or_else(|| missing_arg("-G"))?)?;
        } else if a == "-v" {
            i += 1;
            let v = args.get(i).ok_or_else(|| missing_arg("-v"))?;
            default_qual = v.parse().map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidInput, format!("invalid -v '{}'", v))
            })?;
        } else if a == "-@" || a == "--threads" {
            i += 1;
            let v = args.get(i).ok_or_else(|| missing_arg("-@"))?;
            threads = v.parse::<usize>().map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidInput, format!("invalid -@ '{}'", v))
            })? + 1;
        } else if let Some(rest) = a.strip_prefix("-@") {
            threads = rest.parse::<usize>().map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidInput, format!("invalid -@ '{}'", rest))
            })? + 1;
        } else if a == "--input-fmt-option" || a == "--reference" || a == "-T" || a == "-c" {
            i += 1;
        } else if a == "-O" || a == "-t" || a == "-i" {
            // accepted flags
        } else if a == "-h" || a == "--help" {
            eprintln!(
                "Usage: samtools {} [options...] <in.bam>",
                if is_fastq { "fastq" } else { "fasta" }
            );
            return Ok(());
        } else if a.starts_with('-') && a != "-" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("unrecognized option '{}'", a),
            ));
        } else {
            input_path = Some(a.to_string());
        }
        i += 1;
    }

    let in_path = input_path.ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidInput, "No input file specified.")
    })?;

    let append_pair_num = if force_cap_n {
        true
    } else if force_n {
        false
    } else {
        out1_path.is_none() && out2_path.is_none()
    };

    let opts = FastxOpts {
        is_fastq,
        req_flags,
        excl_flags,
        excl_all_flags,
        append_pair_num,
        default_qual,
    };

    init_thread_pool(threads);
    let mut input = AlignmentInput::open(&in_path, threads)?;

    let mut w1 = out1_path
        .as_ref()
        .map(|p| File::create(p).map(|f| BufWriter::with_capacity(1024 * 1024, f)))
        .transpose()?;
    let mut w2 = out2_path
        .as_ref()
        .map(|p| File::create(p).map(|f| BufWriter::with_capacity(1024 * 1024, f)))
        .transpose()?;
    let mut w0 = out0_path
        .as_ref()
        .map(|p| File::create(p).map(|f| BufWriter::with_capacity(1024 * 1024, f)))
        .transpose()?;
    let mut ws = outs_path
        .as_ref()
        .map(|p| File::create(p).map(|f| BufWriter::with_capacity(1024 * 1024, f)))
        .transpose()?;
    let mut w_stdout = BufWriter::with_capacity(2 * 1024 * 1024, io::stdout().lock());

    let mut slab = Vec::with_capacity(8 * 1024 * 1024);
    let mut spans = Vec::with_capacity(65536);

    if ws.is_some() {
        // Singleton-aware streaming mode (pairs consecutive matching mates -> -1/-2, unmated -> -s)
        let mut pending: Option<(Vec<u8>, u8, Vec<u8>)> = None;
        let mut cur_fmt = Vec::with_capacity(512);

        while input.next_record_batch(8 * 1024 * 1024, &mut slab, &mut spans)? {
            for &(s, e) in &spans {
                let rec = BamRecRef::from_validated(&slab[s..e]);
                if !passes_fastx_filter(rec, opts) {
                    continue;
                }
                let cls = read_class(rec.flag());
                cur_fmt.clear();
                format_fastx_record(rec, opts, &mut cur_fmt);
                if cls == 0 {
                    if let Some(ref mut f0) = w0 {
                        f0.write_all(&cur_fmt)?;
                    } else {
                        w_stdout.write_all(&cur_fmt)?;
                    }
                    continue;
                }
                let qn = rec.qname();
                if let Some((ref pqn, pcls, ref pdata)) = pending {
                    if pqn.as_slice() == qn && pcls != cls {
                        // Matched pair!
                        if pcls == 1 {
                            write_or_stdout(&mut w1, &mut w_stdout, pdata)?;
                            write_or_stdout(&mut w2, &mut w_stdout, &cur_fmt)?;
                        } else {
                            write_or_stdout(&mut w1, &mut w_stdout, &cur_fmt)?;
                            write_or_stdout(&mut w2, &mut w_stdout, pdata)?;
                        }
                        pending = None;
                        continue;
                    } else {
                        // Previous pending read was a singleton
                        if let Some(ref mut fs) = ws {
                            fs.write_all(pdata)?;
                        }
                    }
                }
                pending = Some((qn.to_vec(), cls, cur_fmt.clone()));
            }
        }
        if let Some((_, _, pdata)) = pending {
            if let Some(ref mut fs) = ws {
                fs.write_all(&pdata)?;
            }
        }
    } else {
        // Zero-copy BAM batch + pre-sized parallel SIMD formatting fast path!
        let has_w1 = w1.is_some();
        let has_w2 = w2.is_some();
        let has_w0 = w0.is_some();
        let per_rec_est = if opts.is_fastq { 340 } else { 180 };

        let mut b1_reuse = if has_w1 {
            Vec::with_capacity(4 * 1024 * 1024)
        } else {
            Vec::new()
        };
        let mut b2_reuse = if has_w2 {
            Vec::with_capacity(4 * 1024 * 1024)
        } else {
            Vec::new()
        };
        let mut b0_reuse = Vec::new();
        let mut bs_reuse = if !has_w1 && !has_w2 {
            Vec::with_capacity(4 * 1024 * 1024)
        } else {
            Vec::new()
        };

        let mut dispatch_batch = |slab_ref: &[u8], rec_spans: &[(usize, usize)]| -> io::Result<()> {
            if threads > 1 && rec_spans.len() >= 1024 {
                let chunk_sz = (rec_spans.len() + threads * 2 - 1) / (threads * 2);
                let parts: Vec<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)> = rec_spans
                    .par_chunks(chunk_sz)
                    .map(|ch| {
                        let half = (ch.len() / 2 + 64) * per_rec_est;
                        let mut b1 = if has_w1 { Vec::with_capacity(half) } else { Vec::new() };
                        let mut b2 = if has_w2 { Vec::with_capacity(half) } else { Vec::new() };
                        let mut b0 = Vec::new();
                        let mut bs = if !has_w1 && !has_w2 {
                            Vec::with_capacity(ch.len() * per_rec_est)
                        } else {
                            Vec::new()
                        };
                        for &(s, e) in ch {
                            let rec = BamRecRef::from_validated(&slab_ref[s..e]);
                            if !passes_fastx_filter(rec, opts) {
                                continue;
                            }
                            match read_class(rec.flag()) {
                                1 if has_w1 => format_fastx_record(rec, opts, &mut b1),
                                2 if has_w2 => format_fastx_record(rec, opts, &mut b2),
                                0 if has_w0 => format_fastx_record(rec, opts, &mut b0),
                                _ => format_fastx_record(rec, opts, &mut bs),
                            }
                        }
                        (b1, b2, b0, bs)
                    })
                    .collect();

                for (b1, b2, b0, bs) in parts {
                    if !b1.is_empty() {
                        if let Some(ref mut f) = w1 {
                            f.write_all(&b1)?;
                        }
                    }
                    if !b2.is_empty() {
                        if let Some(ref mut f) = w2 {
                            f.write_all(&b2)?;
                        }
                    }
                    if !b0.is_empty() {
                        if let Some(ref mut f) = w0 {
                            f.write_all(&b0)?;
                        }
                    }
                    if !bs.is_empty() {
                        w_stdout.write_all(&bs)?;
                    }
                }
            } else {
                b1_reuse.clear();
                b2_reuse.clear();
                b0_reuse.clear();
                bs_reuse.clear();
                for &(s, e) in rec_spans {
                    let rec = BamRecRef::from_validated(&slab_ref[s..e]);
                    if !passes_fastx_filter(rec, opts) {
                        continue;
                    }
                    match read_class(rec.flag()) {
                        1 if has_w1 => format_fastx_record(rec, opts, &mut b1_reuse),
                        2 if has_w2 => format_fastx_record(rec, opts, &mut b2_reuse),
                        0 if has_w0 => format_fastx_record(rec, opts, &mut b0_reuse),
                        _ => format_fastx_record(rec, opts, &mut bs_reuse),
                    }
                }
                if !b1_reuse.is_empty() {
                    if let Some(ref mut f) = w1 {
                        f.write_all(&b1_reuse)?;
                    }
                }
                if !b2_reuse.is_empty() {
                    if let Some(ref mut f) = w2 {
                        f.write_all(&b2_reuse)?;
                    }
                }
                if !b0_reuse.is_empty() {
                    if let Some(ref mut f) = w0 {
                        f.write_all(&b0_reuse)?;
                    }
                }
                if !bs_reuse.is_empty() {
                    w_stdout.write_all(&bs_reuse)?;
                }
            }
            Ok(())
        };

        match &mut input {
            AlignmentInput::Bam(bam) => {
                while let Some((slab_ref, rec_spans)) = bam.next_zero_copy_batch(&mut spans)? {
                    dispatch_batch(slab_ref, rec_spans)?;
                }
            }
            AlignmentInput::Sam { .. } => {
                while input.next_record_batch(8 * 1024 * 1024, &mut slab, &mut spans)? {
                    dispatch_batch(&slab, &spans)?;
                }
            }
        }
    }

    if let Some(ref mut f) = w1 {
        f.flush()?;
    }
    if let Some(ref mut f) = w2 {
        f.flush()?;
    }
    if let Some(ref mut f) = w0 {
        f.flush()?;
    }
    if let Some(ref mut f) = ws {
        f.flush()?;
    }
    w_stdout.flush()
}

#[inline(always)]
fn passes_fastx_filter(rec: BamRecRef<'_>, opts: FastxOpts) -> bool {
    let f = rec.flag();
    if (f & opts.req_flags) != opts.req_flags {
        return false;
    }
    if (f & opts.excl_flags) != 0 {
        return false;
    }
    if opts.excl_all_flags != 0 && (f & opts.excl_all_flags) == opts.excl_all_flags {
        return false;
    }
    true
}

fn write_or_stdout(
    opt_w: &mut Option<BufWriter<File>>,
    stdout: &mut BufWriter<io::StdoutLock<'_>>,
    data: &[u8],
) -> io::Result<()> {
    if let Some(ref mut w) = opt_w {
        w.write_all(data)
    } else {
        stdout.write_all(data)
    }
}

fn missing_arg(flag: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!("option '{}' requires an argument", flag),
    )
}
