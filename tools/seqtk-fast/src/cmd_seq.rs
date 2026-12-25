use crate::fastx::{
    push_fastx_record, push_wrapped, read_reg_map, ChunkedStreamReader, FastxRec, PlainFile,
    RawInput, RegMap, SliceScanner, StdoutWriter, StreamReader,
};
use crate::parallel::{
    resolve_threads, run_parallel_plain_ordered, run_parallel_stream_ordered, split_plain_fastx,
};
use crate::simd;
use crate::tables::KRand;
use crate::OptParser;
use std::io::{self, IsTerminal};

struct SeqOpts {
    flag_fa: bool,         // -A / -a (1)
    flag_drop_cmt: bool,   // -C (2)
    flag_revcomp: bool,    // -r (4)
    flag_mask_comp: bool,  // -c (8)
    flag_odd: bool,        // -1 (16)
    flag_even: bool,       // -2 (32)
    flag_shift_qual: bool, // -V (64)
    flag_drop_ambig: bool, // -N (128)
    flag_upper: bool,      // -U (256)
    qual_thres_raw: i32,   // -q
    qual_shift: i32,       // -Q
    max_q: i32,            // -X
    mask_chr: u8,          // -n
    line_len: usize,       // -l
    min_len: usize,        // -L
    seed: u64,             // -s
    frac: f64,             // -f
    mask_map: Option<RegMap>,
}

fn print_usage() {
    eprintln!();
    eprintln!("Usage:   seqtk seq [options] <in.fq>|<in.fa>\n");
    eprintln!("Options: -q INT    mask bases with quality lower than INT [0]");
    eprintln!("         -X INT    mask bases with quality higher than INT [255]");
    eprintln!("         -n CHAR   masked bases converted to CHAR; 0 for lowercase [0]");
    eprintln!("         -l INT    number of residues per line; 0 for 2^32-1 [0]");
    eprintln!("         -Q INT    quality shift: ASCII-INT gives base quality [33]");
    eprintln!("         -s INT    random seed (effective with -f) [11]");
    eprintln!("         -f FLOAT  sample FLOAT fraction of sequences [1]");
    eprintln!("         -M FILE   mask regions in BED or name list FILE [null]");
    eprintln!("         -L INT    drop sequences with length shorter than INT [0]");
    eprintln!("         -c        mask complement region (effective with -M)");
    eprintln!("         -r        reverse complement");
    eprintln!("         -A        force FASTA output (discard quality)");
    eprintln!("         -C        drop comments at the header lines");
    eprintln!("         -N        drop sequences containing ambiguous bases");
    eprintln!("         -1        output the 2n-1 reads only");
    eprintln!("         -2        output the 2n reads only");
    eprintln!("         -V        shift quality by '(-Q) - 33'");
    eprintln!("         -U        convert all bases to uppercases");
    eprintln!("         -@ INT    number of threads (0 = auto) [0]");
    eprintln!();
}

fn apply_bed_mask(seq: &mut [u8], name: &[u8], map: &RegMap, is_complement: bool, mask_chr: u8) {
    let len = seq.len();
    match map.get_iter(name) {
        None => {
            if is_complement {
                if mask_chr != 0 {
                    seq.fill(mask_chr);
                } else {
                    for b in seq.iter_mut() {
                        if b.is_ascii_uppercase() {
                            *b |= 0x20;
                        }
                    }
                }
            }
        }
        Some(iter) => {
            if !is_complement {
                for (beg, end) in iter {
                    let b = beg as usize;
                    if b >= len {
                        continue;
                    }
                    let e = (end as usize).min(len);
                    if mask_chr != 0 {
                        seq[b..e].fill(mask_chr);
                    } else {
                        for c in &mut seq[b..e] {
                            if c.is_ascii_uppercase() {
                                *c |= 0x20;
                            }
                        }
                    }
                }
            } else {
                let mut mask = vec![0u8; len];
                for (beg, end) in iter {
                    let b = beg as usize;
                    let e = (end as usize).min(len);
                    if b < e {
                        mask[b..e].fill(1);
                    }
                }
                if mask_chr != 0 {
                    for j in 0..len {
                        if mask[j] == 0 {
                            seq[j] = mask_chr;
                        }
                    }
                } else {
                    for j in 0..len {
                        if mask[j] == 0 && seq[j].is_ascii_uppercase() {
                            seq[j] |= 0x20;
                        }
                    }
                }
            }
        }
    }
}

#[inline]
fn process_record_into(
    rec: FastxRec<'_>,
    opts: &SeqOpts,
    seq_scratch: &mut Vec<u8>,
    qual_scratch: &mut Vec<u8>,
    out: &mut Vec<u8>,
) {
    if rec.seq.len() < opts.min_len {
        return;
    }

    let comment = if opts.flag_drop_cmt {
        &b""[..]
    } else {
        rec.comment
    };
    let has_qual = !rec.qual.is_empty();
    let keep_qual = has_qual && !opts.flag_fa;
    let do_qual_mask = has_qual && opts.qual_thres_raw > 0;
    let do_bed_mask = opts.mask_map.is_some();
    let do_shift = opts.flag_shift_qual && keep_qual && opts.qual_shift != 33;
    let line_len = opts.line_len;
    let unwrapped = line_len == 0 || line_len == u32::MAX as usize;

    // Zero-scratch ultra-fast path 1: pure revcomp (-r, optional -A/-C/-N) unwrapped
    if opts.flag_revcomp
        && !do_qual_mask
        && !opts.flag_upper
        && !do_bed_mask
        && !do_shift
        && unwrapped
    {
        if opts.flag_drop_ambig && simd::has_ambig(rec.seq) {
            return;
        }
        let hdr_extra = if !comment.is_empty() { 1 + comment.len() } else { 0 };
        let qual_extra = if keep_qual { 3 + rec.qual.len() } else { 0 };
        out.reserve(1 + rec.name.len() + hdr_extra + 1 + rec.seq.len() + 1 + qual_extra);
        out.push(if keep_qual { b'@' } else { b'>' });
        out.extend_from_slice(rec.name);
        if !comment.is_empty() {
            out.push(b' ');
            out.extend_from_slice(comment);
        }
        out.push(b'\n');
        let s_off = out.len();
        out.resize(s_off + rec.seq.len(), 0);
        simd::revcomp_copy(rec.seq, &mut out[s_off..]);
        out.push(b'\n');
        if keep_qual {
            out.extend_from_slice(b"+\n");
            let q_off = out.len();
            out.resize(q_off + rec.qual.len(), 0);
            simd::reverse_copy(rec.qual, &mut out[q_off..]);
            out.push(b'\n');
        }
        return;
    }

    // Zero-scratch ultra-fast path 2: qual-mask + optional -A/-U/-C unwrapped (no -r/-M/-V/-N)
    if !opts.flag_revcomp
        && !do_bed_mask
        && !do_shift
        && !opts.flag_drop_ambig
        && unwrapped
    {
        let hdr_extra = if !comment.is_empty() { 1 + comment.len() } else { 0 };
        let qual_extra = if keep_qual { 3 + rec.qual.len() } else { 0 };
        out.reserve(1 + rec.name.len() + hdr_extra + 1 + rec.seq.len() + 1 + qual_extra);
        out.push(if keep_qual { b'@' } else { b'>' });
        out.extend_from_slice(rec.name);
        if !comment.is_empty() {
            out.push(b' ');
            out.extend_from_slice(comment);
        }
        out.push(b'\n');
        let s_off = out.len();
        if !do_qual_mask && opts.flag_upper {
            out.resize(s_off + rec.seq.len(), 0);
            simd::to_upper_copy(rec.seq, &mut out[s_off..]);
        } else {
            out.extend_from_slice(rec.seq);
            if do_qual_mask {
                let qual_thres = opts.qual_thres_raw + opts.qual_shift;
                simd::qual_mask(
                    &mut out[s_off..],
                    rec.qual,
                    qual_thres,
                    opts.max_q,
                    opts.mask_chr,
                );
            }
            if opts.flag_upper {
                simd::to_upper(&mut out[s_off..]);
            }
        }
        out.push(b'\n');
        if keep_qual {
            out.extend_from_slice(b"+\n");
            out.extend_from_slice(rec.qual);
            out.push(b'\n');
        }
        return;
    }

    // General path (supports every combination of flags identically to seqtk 1.1)
    let mut seq_modified = false;
    if do_qual_mask || opts.flag_upper || do_bed_mask || opts.flag_revcomp {
        seq_scratch.clear();
        seq_scratch.extend_from_slice(rec.seq);
        if do_qual_mask {
            let qual_thres = opts.qual_thres_raw + opts.qual_shift;
            simd::qual_mask(
                seq_scratch,
                rec.qual,
                qual_thres,
                opts.max_q,
                opts.mask_chr,
            );
        }
        if opts.flag_upper {
            simd::to_upper(seq_scratch);
        }
        if let Some(ref map) = opts.mask_map {
            apply_bed_mask(
                seq_scratch,
                rec.name,
                map,
                opts.flag_mask_comp,
                opts.mask_chr,
            );
        }
        if opts.flag_revcomp {
            simd::revcomp_inplace(seq_scratch);
        }
        seq_modified = true;
    }

    let final_seq: &[u8] = if seq_modified {
        seq_scratch.as_slice()
    } else {
        rec.seq
    };

    if opts.flag_drop_ambig && simd::has_ambig(final_seq) {
        return;
    }

    let final_qual: &[u8] = if !keep_qual {
        &b""[..]
    } else if opts.flag_revcomp || do_shift {
        qual_scratch.clear();
        if opts.flag_revcomp {
            qual_scratch.resize(rec.qual.len(), 0);
            simd::reverse_copy(rec.qual, qual_scratch);
        } else {
            qual_scratch.extend_from_slice(rec.qual);
        }
        if do_shift {
            simd::shift_qual(qual_scratch, (opts.qual_shift - 33) as i8);
        }
        qual_scratch.as_slice()
    } else {
        rec.qual
    };

    if unwrapped {
        push_fastx_record(out, rec.name, comment, final_seq, final_qual, 0);
    } else {
        out.push(if !final_qual.is_empty() { b'@' } else { b'>' });
        out.extend_from_slice(rec.name);
        if !comment.is_empty() {
            out.push(b' ');
            out.extend_from_slice(comment);
        }
        push_wrapped(out, final_seq, line_len);
        if !final_qual.is_empty() {
            out.push(b'+');
            push_wrapped(out, final_qual, line_len);
        }
    }
}

fn process_chunk(chunk: &[u8], opts: &SeqOpts) -> io::Result<Vec<u8>> {
    let cap = if opts.flag_fa {
        chunk.len() / 2 + chunk.len() / 16
    } else {
        chunk.len() + chunk.len() / 16
    };
    let mut out = Vec::with_capacity(cap);
    let mut seq_scratch = Vec::new();
    let mut qual_scratch = Vec::new();
    let mut scanner = SliceScanner::new(chunk);
    while let Ok(Some(rec)) = scanner.next_record() {
        process_record_into(rec, opts, &mut seq_scratch, &mut qual_scratch, &mut out);
    }
    Ok(out)
}

pub fn run(args: &[String], global_threads: usize) -> i32 {
    let mut opts = SeqOpts {
        flag_fa: false,
        flag_drop_cmt: false,
        flag_revcomp: false,
        flag_mask_comp: false,
        flag_odd: false,
        flag_even: false,
        flag_shift_qual: false,
        flag_drop_ambig: false,
        flag_upper: false,
        qual_thres_raw: 0,
        qual_shift: 33,
        max_q: 255,
        mask_chr: 0,
        line_len: 0,
        min_len: 0,
        seed: 11,
        frac: 1.0,
        mask_map: None,
    };
    let mut threads = global_threads;
    let mut mask_file: Option<String> = None;

    let mut parser = OptParser::new(args, "N12q:l:Q:aACrn:s:f:M:L:cVUX:@:");
    while let Some((c, val)) = parser.next_opt() {
        match c {
            'a' | 'A' => opts.flag_fa = true,
            'C' => opts.flag_drop_cmt = true,
            'r' => opts.flag_revcomp = true,
            'c' => opts.flag_mask_comp = true,
            '1' => opts.flag_odd = true,
            '2' => opts.flag_even = true,
            'V' => opts.flag_shift_qual = true,
            'N' => opts.flag_drop_ambig = true,
            'U' => opts.flag_upper = true,
            'M' => mask_file = Some(val.unwrap().to_string()),
            'n' => {
                let s = val.unwrap().as_bytes();
                opts.mask_chr = if s.is_empty() { 0 } else { s[0] };
            }
            'Q' => opts.qual_shift = val.unwrap().parse().unwrap_or(33),
            'q' => opts.qual_thres_raw = val.unwrap().parse().unwrap_or(0),
            'X' => opts.max_q = val.unwrap().parse().unwrap_or(255),
            'l' => opts.line_len = val.unwrap().parse::<u32>().unwrap_or(0) as usize,
            'L' => opts.min_len = val.unwrap().parse::<i32>().unwrap_or(0).max(0) as usize,
            's' => opts.seed = val.unwrap().parse::<i64>().unwrap_or(11) as u64,
            'f' => opts.frac = val.unwrap().parse().unwrap_or(1.0),
            '@' => threads = val.unwrap().parse().unwrap_or(0),
            _ => {}
        }
    }

    let pos_args = parser.rest();
    if pos_args.is_empty() && io::stdin().is_terminal() {
        print_usage();
        return 1;
    }

    if let Some(mf) = mask_file {
        match read_reg_map(&mf) {
            Ok(m) => opts.mask_map = Some(m),
            Err(e) => {
                eprintln!("[seq] failed to read {}: {}", mf, e);
                return 1;
            }
        }
    }

    let path = if pos_args.is_empty() {
        "-"
    } else {
        pos_args[0].as_str()
    };

    let can_parallel = opts.frac >= 1.0 && !opts.flag_odd && !opts.flag_even;

    let stdout = io::stdout();
    let mut writer = StdoutWriter::new(stdout.lock());

    let res: io::Result<()> = (|| {
        if can_parallel {
            if let Some(pf) = PlainFile::open_if_plain(path)? {
                let eff_t = resolve_threads(threads, Some(pf.len()));
                if eff_t > 1 {
                    if let Some(slices) = split_plain_fastx(&pf, 2 * 1024 * 1024)? {
                        run_parallel_plain_ordered(
                            &pf,
                            &slices,
                            eff_t,
                            |s| process_chunk(s, &opts),
                            |buf| writer.write_all(buf),
                        )?;
                        return writer.flush();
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
                        2 * 1024 * 1024,
                        |c| process_chunk(c, &opts),
                        |buf| writer.write_all(buf),
                    )?;
                    return writer.flush();
                }
            }
        }

        // Low-RSS streaming 1t path (~4 MB RSS, zero mmap faults!)
        let mut kr = KRand::new(opts.seed);
        let mut n_seqs: u64 = 0;
        let mut out = Vec::with_capacity(1024 * 1024);
        let mut seq_scratch = Vec::new();
        let mut qual_scratch = Vec::new();
        let mut reader = StreamReader::open(path)?;
        while let Some(rec) = reader.next_record()? {
            n_seqs += 1;
            if rec.seq.len() < opts.min_len {
                continue;
            }
            if opts.frac < 1.0 && kr.drand() >= opts.frac {
                continue;
            }
            if opts.flag_odd && (n_seqs & 1) == 0 {
                continue;
            }
            if opts.flag_even && (n_seqs & 1) == 1 {
                continue;
            }
            process_record_into(rec, &opts, &mut seq_scratch, &mut qual_scratch, &mut out);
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

    match res {
        Ok(()) => 0,
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => 0,
        Err(e) => {
            eprintln!("[seq] I/O error: {}", e);
            1
        }
    }
}
