use crate::fastx::{
    push_i64, push_wrapped, read_reg_map, FastxRec, RegMap, StdoutWriter, StreamReader,
};
use crate::OptParser;
use std::io;

#[inline]
fn emit_subseq_record(
    rec: FastxRec<'_>,
    map: &RegMap,
    is_tab: bool,
    line: usize,
    out: &mut Vec<u8>,
) {
    let iter = match map.get_iter(rec.name) {
        Some(l) => l,
        None => return,
    };
    let seq_len = rec.seq.len();
    let has_matching_qual = rec.qual.len() == seq_len;

    for (beg_raw, end_raw) in iter {
        let beg = beg_raw as usize;
        if beg_raw < 0 || beg >= seq_len {
            eprintln!(
                "[subseq] {}: {} >= {}",
                String::from_utf8_lossy(rec.name),
                beg_raw,
                seq_len
            );
            continue;
        }
        let end = if end_raw < 0 || (end_raw as usize) > seq_len {
            seq_len
        } else {
            end_raw as usize
        };

        if !is_tab {
            out.push(if has_matching_qual { b'@' } else { b'>' });
            out.extend_from_slice(rec.name);
            if beg_raw > 0 || end_raw != i32::MAX {
                if end == i32::MAX as usize {
                    if beg_raw != 0 {
                        out.push(b':');
                        push_i64(out, (beg_raw as i64) + 1);
                    }
                } else {
                    out.push(b':');
                    push_i64(out, (beg_raw as i64) + 1);
                    out.push(b'-');
                    push_i64(out, end as i64);
                }
            }
            if !rec.comment.is_empty() {
                out.push(b' ');
                out.extend_from_slice(rec.comment);
            }
            if beg < end {
                push_wrapped(out, &rec.seq[beg..end], line);
            } else {
                out.push(b'\n');
            }
            if !has_matching_qual {
                continue;
            }
            out.push(b'+');
            if beg < end {
                push_wrapped(out, &rec.qual[beg..end], line);
            } else {
                out.push(b'\n');
            }
        } else {
            out.extend_from_slice(rec.name);
            out.push(b'\t');
            push_i64(out, (beg_raw as i64) + 1);
            out.push(b'\t');
            if beg < end {
                out.extend_from_slice(&rec.seq[beg..end]);
            }
            out.push(b'\n');
        }
    }
}

pub fn run(args: &[String], _global_threads: usize) -> i32 {
    let mut is_tab = false;
    let mut line = 0usize;

    let mut parser = OptParser::new(args, "tl:@:");
    while let Some((c, val)) = parser.next_opt() {
        match c {
            't' => is_tab = true,
            'l' => line = val.unwrap().parse::<i32>().unwrap_or(0).max(0) as usize,
            '@' => {}
            _ => {}
        }
    }

    let pos_args = parser.rest();
    if pos_args.len() < 2 {
        eprintln!();
        eprintln!("Usage:   seqtk subseq [options] <in.fa> <in.bed>|<name.list>\n");
        eprintln!("Options: -t       TAB delimited output");
        eprintln!("         -l INT   sequence line length [{}]\n", line);
        eprintln!("Note: Use 'samtools faidx' if only a few regions are intended.\n");
        return 1;
    }

    let reg_map = match read_reg_map(&pos_args[1]) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("[subseq] failed to read {}: {}", pos_args[1], e);
            return 1;
        }
    };

    let stdout = io::stdout();
    let mut writer = StdoutWriter::new(stdout.lock());
    let mut out = Vec::with_capacity(1024 * 1024);

    let res: io::Result<()> = (|| {
        let mut reader = StreamReader::open(&pos_args[0])?;
        while let Some(rec) = reader.next_record()? {
            emit_subseq_record(rec, &reg_map, is_tab, line, &mut out);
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
            eprintln!("[subseq] I/O error: {}", e);
            1
        }
    }
}
