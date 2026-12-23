use crate::cli::{parse_args, ArgKind, FlagSpec};
use crate::fastx::{for_each_record, write_record, Record};
use crate::io::{is_gzip_path, open_input, OutputWriter};
use crate::seq_util::{natural_cmp, IdParser};
use crate::simd::to_lower_inplace;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};

pub fn help_text() -> &'static str {
    "Sort FASTA/FASTQ records by ID, full header, sequence, or length.\n\n\
Usage:\n  seqkit-fast sort [flags] [files...]\n\n\
Flags:\n\
  -l, --by-length             sort by sequence length\n\
  -b, --by-bases              sort by non-gap sequence length\n\
  -n, --by-name               sort by full header instead of ID\n\
  -s, --by-seq                sort by sequence\n\
  -r, --reverse               reverse sort order\n\
  -i, --ignore-case           case-insensitive sort\n\
  -N, --natural-order         natural sort order for ID/name\n\
  -2, --two-pass              low-memory two-pass mode for plain FASTA files\n\
  -L, --seq-prefix-length int prefix length for -s sorting (default 10000; 0 = full)\n\
  -G, --gap-letters string    gap characters for -b (default \"- \\t.\")\n\
  -h, --help                  show help\n"
}

#[derive(Clone, Copy)]
enum SortMode {
    Id,
    Name,
    Length,
    Bases,
    Seq,
}

fn run_two_pass_fasta(
    path: &str,
    mode: SortMode,
    reverse: bool,
    ignore_case: bool,
    natural: bool,
    prefix_len: usize,
    gap_lut: &[u8; 256],
    id_parser: &IdParser,
    _line_width: usize,
    out_file: &str,
    compress_level: i32,
    threads: usize,
) -> Result<(), String> {
    struct Entry {
        offset: u64,
        byte_len: usize,
        num_key: usize,
        str_key: Vec<u8>,
    }

    let mut f = File::open(path).map_err(|e| format!("open {}: {}", path, e))?;
    let mut br = BufReader::with_capacity(256 * 1024, &mut f);
    let mut entries: Vec<Entry> = Vec::new();
    let mut line = Vec::new();
    let mut pos: u64 = 0;

    let mut cur_offset: Option<u64> = None;
    let mut cur_name = Vec::new();
    let mut cur_len: usize = 0;
    let mut cur_bases: usize = 0;
    let mut cur_seq_prefix = Vec::new();

    let finalize = |entries: &mut Vec<Entry>,
                    off: u64,
                    end_pos: u64,
                    name: &[u8],
                    len: usize,
                    bases: usize,
                    seq_pref: &[u8]| {
        let mut str_key = match mode {
            SortMode::Id => id_parser.parse_id(name).to_vec(),
            SortMode::Name => name.to_vec(),
            SortMode::Seq => seq_pref.to_vec(),
            SortMode::Length | SortMode::Bases => Vec::new(),
        };
        if ignore_case && !str_key.is_empty() {
            to_lower_inplace(&mut str_key);
        }
        let num_key = match mode {
            SortMode::Length => len,
            SortMode::Bases => bases,
            _ => 0,
        };
        entries.push(Entry {
            offset: off,
            byte_len: (end_pos - off) as usize,
            num_key,
            str_key,
        });
    };

    loop {
        line.clear();
        let n = br
            .read_until(b'\n', &mut line)
            .map_err(|e| format!("read error: {}", e))?;
        if n == 0 {
            break;
        }
        if line.starts_with(b">") {
            if let Some(off) = cur_offset {
                finalize(&mut entries, off, pos, &cur_name, cur_len, cur_bases, &cur_seq_prefix);
            }
            cur_offset = Some(pos);
            cur_name.clear();
            let mut end = line.len();
            while end > 1 && matches!(line[end - 1], b'\n' | b'\r') {
                end -= 1;
            }
            cur_name.extend_from_slice(&line[1..end]);
            cur_len = 0;
            cur_bases = 0;
            cur_seq_prefix.clear();
        } else if cur_offset.is_some() {
            let mut end = line.len();
            while end > 0 && matches!(line[end - 1], b'\n' | b'\r') {
                end -= 1;
            }
            let s = &line[..end];
            cur_len += s.len();
            if matches!(mode, SortMode::Bases) {
                for &b in s {
                    if gap_lut[b as usize] == 0 {
                        cur_bases += 1;
                    }
                }
            }
            if matches!(mode, SortMode::Seq) {
                if prefix_len == 0 {
                    cur_seq_prefix.extend_from_slice(s);
                } else if cur_seq_prefix.len() < prefix_len {
                    let take = (prefix_len - cur_seq_prefix.len()).min(s.len());
                    cur_seq_prefix.extend_from_slice(&s[..take]);
                }
            }
        }
        pos += n as u64;
    }
    if let Some(off) = cur_offset {
        finalize(&mut entries, off, pos, &cur_name, cur_len, cur_bases, &cur_seq_prefix);
    }

    let cmp = |a: &Entry, b: &Entry| -> Ordering {
        let ord = match mode {
            SortMode::Length | SortMode::Bases => a.num_key.cmp(&b.num_key),
            SortMode::Id | SortMode::Name if natural => natural_cmp(&a.str_key, &b.str_key),
            _ => a.str_key.cmp(&b.str_key),
        };
        if reverse { ord.reverse() } else { ord }
    };

    if threads > 1 && entries.len() > 2048 {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| format!("thread pool: {}", e))?;
        pool.install(|| entries.par_sort_by(cmp));
    } else {
        entries.sort_by(cmp);
    }

    drop(br);
    let mut out = OutputWriter::create(out_file, compress_level)?;
    let mut raw_buf = Vec::new();
    let mut out_buf = Vec::with_capacity(256 * 1024);

    for e in entries {
        f.seek(SeekFrom::Start(e.offset))
            .map_err(|err| format!("seek error: {}", err))?;
        raw_buf.resize(e.byte_len, 0);
        f.read_exact(&mut raw_buf)
            .map_err(|err| format!("read error: {}", err))?;
        out_buf.extend_from_slice(&raw_buf);
        if !raw_buf.ends_with(b"\n") {
            out_buf.push(b'\n');
        }
        if out_buf.len() >= 256 * 1024 {
            out.write_all(&out_buf)?;
            out_buf.clear();
        }
    }
    if !out_buf.is_empty() {
        out.write_all(&out_buf)?;
    }
    out.finish()?;
    Ok(())
}

pub fn run(args: &[String]) -> Result<(), String> {
    let specs = vec![
        FlagSpec { short: Some('l'), long: "by-length", kind: ArgKind::Bool },
        FlagSpec { short: Some('b'), long: "by-bases", kind: ArgKind::Bool },
        FlagSpec { short: Some('n'), long: "by-name", kind: ArgKind::Bool },
        FlagSpec { short: Some('s'), long: "by-seq", kind: ArgKind::Bool },
        FlagSpec { short: Some('r'), long: "reverse", kind: ArgKind::Bool },
        FlagSpec { short: Some('i'), long: "ignore-case", kind: ArgKind::Bool },
        FlagSpec { short: Some('N'), long: "natural-order", kind: ArgKind::Bool },
        FlagSpec { short: Some('2'), long: "two-pass", kind: ArgKind::Bool },
        FlagSpec { short: Some('L'), long: "seq-prefix-length", kind: ArgKind::Value },
        FlagSpec { short: Some('G'), long: "gap-letters", kind: ArgKind::Value },
        FlagSpec { short: Some('k'), long: "keep-temp", kind: ArgKind::Bool },
        FlagSpec { short: Some('U'), long: "update-faidx", kind: ArgKind::Bool },
    ];
    let parsed = parse_args(args, &specs)?;
    if parsed.help {
        print!("{}", help_text());
        return Ok(());
    }

    let mode = if parsed.flag("by-length") {
        SortMode::Length
    } else if parsed.flag("by-bases") {
        SortMode::Bases
    } else if parsed.flag("by-seq") {
        SortMode::Seq
    } else if parsed.flag("by-name") {
        SortMode::Name
    } else {
        SortMode::Id
    };
    let reverse = parsed.flag("reverse");
    let ignore_case = parsed.flag("ignore-case");
    let natural = parsed.flag("natural-order");
    let two_pass = parsed.flag("two-pass");
    let prefix_len = parsed.val_usize("seq-prefix-length", 10000)?;
    let gap_str = parsed.val("gap-letters").unwrap_or("- \t.");
    let mut gap_lut = [0u8; 256];
    for b in gap_str.bytes() {
        gap_lut[b as usize] = 1;
    }

    let id_parser = IdParser::from_global(&parsed.global)?;
    let files = parsed.input_files()?;
    let line_width = parsed.global.line_width;
    let threads = parsed.global.threads.max(1);

    if two_pass && files.len() == 1 && files[0] != "-" && !is_gzip_path(&files[0]) {
        // Peek first byte to ensure FASTA
        if let Ok(mut f) = File::open(&files[0]) {
            let mut b = [0u8; 1];
            if f.read(&mut b).unwrap_or(0) == 1 && b[0] == b'>' {
                return run_two_pass_fasta(
                    &files[0],
                    mode,
                    reverse,
                    ignore_case,
                    natural,
                    prefix_len,
                    &gap_lut,
                    &id_parser,
                    line_width,
                    &parsed.global.out_file,
                    parsed.global.compress_level,
                    threads,
                );
            }
        }
    }

    struct SortItem {
        rec: Record,
        num_key: usize,
        str_key: Vec<u8>,
    }

    let mut items: Vec<SortItem> = Vec::new();
    for path in &files {
        let reader = open_input(path)?;
        for_each_record(reader, |rec| {
            let num_key = match mode {
                SortMode::Length => rec.seq.len(),
                SortMode::Bases => rec.seq.iter().filter(|&&b| gap_lut[b as usize] == 0).count(),
                _ => 0,
            };
            let mut str_key = match mode {
                SortMode::Id => id_parser.parse_id(rec.name).to_vec(),
                SortMode::Name => rec.name.to_vec(),
                SortMode::Seq => {
                    if prefix_len > 0 && rec.seq.len() > prefix_len {
                        rec.seq[..prefix_len].to_vec()
                    } else {
                        rec.seq.to_vec()
                    }
                }
                SortMode::Length | SortMode::Bases => Vec::new(),
            };
            if ignore_case && !str_key.is_empty() {
                to_lower_inplace(&mut str_key);
            }
            items.push(SortItem {
                rec: Record {
                    name: rec.name.to_vec(),
                    seq: rec.seq.to_vec(),
                    qual: rec.qual.map(|q| q.to_vec()),
                },
                num_key,
                str_key,
            });
            Ok(())
        })?;
    }

    let cmp = |a: &SortItem, b: &SortItem| -> Ordering {
        let ord = match mode {
            SortMode::Length | SortMode::Bases => a.num_key.cmp(&b.num_key),
            SortMode::Id | SortMode::Name if natural => natural_cmp(&a.str_key, &b.str_key),
            _ => a.str_key.cmp(&b.str_key),
        };
        if reverse { ord.reverse() } else { ord }
    };

    if threads > 1 && items.len() > 2048 {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| format!("thread pool: {}", e))?;
        pool.install(|| items.par_sort_by(cmp));
    } else {
        items.sort_by(cmp);
    }

    let mut out = OutputWriter::create(&parsed.global.out_file, parsed.global.compress_level)?;
    let mut out_buf = Vec::with_capacity(256 * 1024);
    for it in items {
        write_record(
            &mut out_buf,
            &it.rec.name,
            &it.rec.seq,
            it.rec.qual.as_deref(),
            line_width,
        );
        if out_buf.len() >= 256 * 1024 {
            out.write_all(&out_buf)?;
            out_buf.clear();
        }
    }
    if !out_buf.is_empty() {
        out.write_all(&out_buf)?;
    }
    out.finish()?;
    Ok(())
}
