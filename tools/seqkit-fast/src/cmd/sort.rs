use crate::cli::{parse_args, ArgKind, FlagSpec};
use crate::fastx::{for_each_record, open_mmap_chunks, write_record, Format, Record, DEFAULT_CHUNK_BYTES};
use crate::io::{is_gzip_path, open_input_with_threads, OutputWriter};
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

#[allow(clippy::too_many_arguments)]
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

    if two_pass
        && files.len() == 1
        && files[0] != "-"
        && !is_gzip_path(&files[0])
        && std::fs::metadata(&files[0]).map(|m| m.is_file()).unwrap_or(false)
    {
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

    if files.len() == 1 && files[0] != "-" && !is_gzip_path(&files[0]) && !ignore_case {
        if let Some((map, format, _ranges)) = open_mmap_chunks(&files[0], DEFAULT_CHUNK_BYTES)? {
            let buf: &[u8] = &map;
            let can_fast = match format {
                Format::Fastq => true,
                Format::Fasta => true,
                Format::Unknown => false,
            };
            if can_fast {
                struct SpanItem {
                    name_off: u64,
                    name_len: u32,
                    seq_off: u64,
                    seq_len: u32,
                    qual_off: u64,
                    qual_len: u32,
                    key_off: u64,
                    key_len: u32,
                    num_key: usize,
                }
                let mut items: Vec<SpanItem> = Vec::new();
                let mut ok = true;
                let mut pos = 0usize;
                match format {
                    Format::Fastq => {
                        while pos < buf.len() {
                            while pos < buf.len() && (buf[pos] == b'\n' || buf[pos] == b'\r') {
                                pos += 1;
                            }
                            if pos >= buf.len() {
                                break;
                            }
                            if buf[pos] != b'@' {
                                ok = false;
                                break;
                            }
                            let Some(nl1) = memchr::memchr(b'\n', &buf[pos..]) else {
                                ok = false;
                                break;
                            };
                            let mut n_end = pos + nl1;
                            if n_end > pos + 1 && buf[n_end - 1] == b'\r' {
                                n_end -= 1;
                            }
                            let name_off = pos + 1;
                            let name_len = n_end - name_off;
                            let l2 = pos + nl1 + 1;
                            let Some(nl2) = memchr::memchr(b'\n', &buf[l2..]) else {
                                ok = false;
                                break;
                            };
                            let mut s_end = l2 + nl2;
                            if s_end > l2 && buf[s_end - 1] == b'\r' {
                                s_end -= 1;
                            }
                            let seq_len = s_end - l2;
                            let l3 = l2 + nl2 + 1;
                            if l3 >= buf.len() || buf[l3] != b'+' {
                                ok = false;
                                break;
                            }
                            let Some(nl3) = memchr::memchr(b'\n', &buf[l3..]) else {
                                ok = false;
                                break;
                            };
                            let l4 = l3 + nl3 + 1;
                            let (q_end, next_pos) = match memchr::memchr(b'\n', &buf[l4..]) {
                                Some(nl4) => (l4 + nl4, l4 + nl4 + 1),
                                None => (buf.len(), buf.len()),
                            };
                            let mut qe = q_end;
                            if qe > l4 && buf[qe - 1] == b'\r' {
                                qe -= 1;
                            }
                            if qe - l4 != seq_len {
                                ok = false;
                                break;
                            }
                            let name_slice = &buf[name_off..n_end];
                            let seq_slice = &buf[l2..s_end];
                            let (num_key, key_off, key_len) = match mode {
                                SortMode::Length => (seq_len, 0, 0),
                                SortMode::Bases => {
                                    (seq_slice.iter().filter(|&&b| gap_lut[b as usize] == 0).count(), 0, 0)
                                }
                                SortMode::Id => {
                                    let id = id_parser.parse_id(name_slice);
                                    let off = (id.as_ptr() as usize) - (buf.as_ptr() as usize);
                                    (0, off, id.len())
                                }
                                SortMode::Name => (0, name_off, name_len),
                                SortMode::Seq => {
                                    let kl = if prefix_len > 0 && seq_len > prefix_len {
                                        prefix_len
                                    } else {
                                        seq_len
                                    };
                                    (0, l2, kl)
                                }
                            };
                            items.push(SpanItem {
                                name_off: name_off as u64,
                                name_len: name_len as u32,
                                seq_off: l2 as u64,
                                seq_len: seq_len as u32,
                                qual_off: l4 as u64,
                                qual_len: (qe - l4) as u32,
                                key_off: key_off as u64,
                                key_len: key_len as u32,
                                num_key,
                            });
                            pos = next_pos;
                        }
                    }
                    Format::Fasta => {
                        while pos < buf.len() {
                            while pos < buf.len() && (buf[pos] == b'\n' || buf[pos] == b'\r') {
                                pos += 1;
                            }
                            if pos >= buf.len() {
                                break;
                            }
                            if buf[pos] != b'>' {
                                ok = false;
                                break;
                            }
                            let (n_end, cur) = match memchr::memchr(b'\n', &buf[pos..]) {
                                Some(nl) => (pos + nl, pos + nl + 1),
                                None => (buf.len(), buf.len()),
                            };
                            let mut ne = n_end;
                            if ne > pos + 1 && buf[ne - 1] == b'\r' {
                                ne -= 1;
                            }
                            let name_off = pos + 1;
                            let name_len = ne - name_off;
                            if cur < buf.len() && buf[cur] != b'>' {
                                let (s_end, next_pos) = match memchr::memchr(b'\n', &buf[cur..]) {
                                    Some(nl) => (cur + nl, cur + nl + 1),
                                    None => (buf.len(), buf.len()),
                                };
                                // If multi-line FASTA, fall back to general path
                                if next_pos < buf.len() && buf[next_pos] != b'>' {
                                    ok = false;
                                    break;
                                }
                                let mut se = s_end;
                                if se > cur && buf[se - 1] == b'\r' {
                                    se -= 1;
                                }
                                let seq_len = se - cur;
                                let name_slice = &buf[name_off..ne];
                                let seq_slice = &buf[cur..se];
                                let (num_key, key_off, key_len) = match mode {
                                    SortMode::Length => (seq_len, 0, 0),
                                    SortMode::Bases => {
                                        (seq_slice.iter().filter(|&&b| gap_lut[b as usize] == 0).count(), 0, 0)
                                    }
                                    SortMode::Id => {
                                        let id = id_parser.parse_id(name_slice);
                                        let off = (id.as_ptr() as usize) - (buf.as_ptr() as usize);
                                        (0, off, id.len())
                                    }
                                    SortMode::Name => (0, name_off, name_len),
                                    SortMode::Seq => {
                                        let kl = if prefix_len > 0 && seq_len > prefix_len {
                                            prefix_len
                                        } else {
                                            seq_len
                                        };
                                        (0, cur, kl)
                                    }
                                };
                                items.push(SpanItem {
                                    name_off: name_off as u64,
                                    name_len: name_len as u32,
                                    seq_off: cur as u64,
                                    seq_len: seq_len as u32,
                                    qual_off: 0,
                                    qual_len: 0,
                                    key_off: key_off as u64,
                                    key_len: key_len as u32,
                                    num_key,
                                });
                                pos = next_pos;
                            } else {
                                let name_slice = &buf[name_off..ne];
                                let (num_key, key_off, key_len) = match mode {
                                    SortMode::Length | SortMode::Bases | SortMode::Seq => (0, 0, 0),
                                    SortMode::Id => {
                                        let id = id_parser.parse_id(name_slice);
                                        let off = (id.as_ptr() as usize) - (buf.as_ptr() as usize);
                                        (0, off, id.len())
                                    }
                                    SortMode::Name => (0, name_off, name_len),
                                };
                                items.push(SpanItem {
                                    name_off: name_off as u64,
                                    name_len: name_len as u32,
                                    seq_off: cur as u64,
                                    seq_len: 0,
                                    qual_off: 0,
                                    qual_len: 0,
                                    key_off: key_off as u64,
                                    key_len: key_len as u32,
                                    num_key,
                                });
                                pos = cur;
                            }
                        }
                    }
                    Format::Unknown => ok = false,
                }

                if ok {
                    #[cfg(feature = "blood-backport")]
                    let (key, skip) = {
                        let key = |it: &SpanItem| {
                            let start = it.key_off as usize;
                            &buf[start..start + it.key_len as usize]
                        };
                        // Skip common bytes only at a token boundary. In particular,
                        // skipping the "1" in "10"/"100" would change numeric order
                        // for some suffixes with different leading-zero counts.
                        // A monotonic sample makes a full key pass unlikely to pay.
                        // Always sort. Sampling only decides whether to cache ranks.
                        let ranked = natural && matches!(mode, SortMode::Id | SortMode::Name)
                            && usize::BITS == 64 && items.len() >= 2048 && {
                                let (mut up, mut down) = (false, false);
                                items.windows(2).take(64).any(|pair| {
                                    match natural_cmp(key(&pair[0]), key(&pair[1])) {
                                        Ordering::Less => up = true,
                                        Ordering::Greater => down = true,
                                        Ordering::Equal => {}
                                    }
                                    up && down
                                })
                            };
                        let mut skip = 0;
                        if ranked {
                            let first = key(&items[0]);
                            skip = first.len();
                            for it in &items[1..] {
                                let other = key(it);
                                skip = skip.min(other.len());
                                let mut i = 0;
                                while i < skip && first[i] == other[i] {
                                    i += 1;
                                }
                                skip = i;
                                if skip == 0 {
                                    break;
                                }
                            }
                            while skip > 0 && first[skip - 1].is_ascii_digit() {
                                skip -= 1;
                            }
                            for item in &mut items {
                                item.num_key = natural_rank(&key(item)[skip..]) as usize;
                            }
                        }
                        (key, skip)
                    };
                    let cmp = |a: &SpanItem, b: &SpanItem| -> Ordering {
                        let ord = match mode {
                            SortMode::Length | SortMode::Bases => a.num_key.cmp(&b.num_key),
                            #[cfg(not(feature = "blood-backport"))]
                            SortMode::Id | SortMode::Name if natural => natural_cmp(
                                &buf[a.key_off as usize..a.key_off as usize + a.key_len as usize],
                                &buf[b.key_off as usize..b.key_off as usize + b.key_len as usize],
                            ),
                            #[cfg(feature = "blood-backport")]
                            SortMode::Id | SortMode::Name if natural => a.num_key.cmp(&b.num_key)
                                .then_with(|| natural_cmp(&key(a)[skip..], &key(b)[skip..])),
                            _ => buf[a.key_off as usize..a.key_off as usize + a.key_len as usize]
                                .cmp(&buf[b.key_off as usize..b.key_off as usize + b.key_len as usize]),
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
                    let mut out_buf = Vec::with_capacity(1024 * 1024);
                    let is_fastq = format == Format::Fastq;
                    for it in items {
                        let name = &buf[it.name_off as usize..it.name_off as usize + it.name_len as usize];
                        let seq = &buf[it.seq_off as usize..it.seq_off as usize + it.seq_len as usize];
                        let qual = if is_fastq {
                            Some(&buf[it.qual_off as usize..it.qual_off as usize + it.qual_len as usize])
                        } else {
                            None
                        };
                        write_record(&mut out_buf, name, seq, qual, line_width);
                        if out_buf.len() >= 1024 * 1024 {
                            out.write_all(&out_buf)?;
                            out_buf.clear();
                        }
                    }
                    if !out_buf.is_empty() {
                        out.write_all(&out_buf)?;
                    }
                    out.finish()?;
                    return Ok(());
                }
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
        let reader = open_input_with_threads(path, threads)?;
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

#[cfg(feature = "blood-backport")]
/// First eight bytes of a key ordered like natural_cmp. Non-digits map
/// to themselves. A digit run maps to a marker in '0'..='9' encoding
/// significant length, the significant digits and the zero-padding count.
/// Large counts saturate and end the key. Always resolve ties with natural_cmp.
fn natural_rank(a: &[u8]) -> u64 {
    let (mut p, mut bits, mut key) = (0usize, 64u32, 0u64);
    while p < a.len() && bits > 0 {
        bits -= 8;
        if !a[p].is_ascii_digit() {
            key |= (a[p] as u64) << bits;
            p += 1;
            continue;
        }
        let start = p;
        while p < a.len() && a[p] == b'0' {
            p += 1;
        }
        let zeros = p - start;
        let first = p;
        while p < a.len() && a[p].is_ascii_digit() {
            p += 1;
        }
        let n = p - first;
        if n < 9 {
            key |= (48 + n as u64) << bits;
        } else {
            key |= 57 << bits;
            if bits == 0 {
                break;
            }
            bits -= 8;
            if n >= 264 {
                return key | (255 << bits);
            }
            key |= ((n - 9) as u64) << bits;
        }
        for &c in &a[first..p] {
            if bits == 0 {
                return key;
            }
            bits -= 8;
            key |= (c as u64) << bits;
        }
        if bits == 0 {
            break;
        }
        bits -= 8;
        if zeros >= 255 {
            return key | (255 << bits);
        }
        key |= (zeros as u64) << bits;
    }
    key
}

#[cfg(all(test, feature = "blood-backport"))]
mod natural_order_tests {
    use super::{natural_cmp, natural_rank};
    use std::cmp::Ordering;

    #[test]
    fn decimal_ties_and_runs() {
        let cases: &[(&[u8], &[u8])] = &[
            (b"0", b"00"), (b"x9", b"x10"), (b"A02", b"A010"),
            (b"x1b", b"x10"), (b"009", b"10"), (b"x109", b"x1000"),
            (b"x1z", b"x01a"), (b"z", b"z\x00"), (b"/", b"0"), (b"9", b":"),
            (b"abcdefgh999", b"abcdefgh1000"), (b"\x80", b"\xff"),
        ];
        for &(a, b) in cases {
            assert_eq!(natural_cmp(a, b), Ordering::Less);
            assert_eq!(natural_cmp(b, a), Ordering::Greater);
            assert!(natural_rank(a) <= natural_rank(b));
        }
    }

    #[test]
    fn truncated_ranks_never_reverse_numeric_order() {
        let mut keys = Vec::new();
        for n in [7, 8, 9, 10, 254, 255, 256, 263, 264, 265, 1000] {
            for digit in [b'0', b'9'] {
                let mut key = vec![digit; n];
                key.extend_from_slice(b"1z");
                keys.push(key);
            }
        }
        for a in &keys {
            for b in &keys {
                let order = natural_cmp(a, b);
                assert_eq!(natural_rank(a).cmp(&natural_rank(b)).then(order), order);
            }
        }
    }
}
