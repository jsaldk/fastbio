use crate::cli::{parse_args, ArgKind, FlagSpec};
use crate::fastx::{for_each_record, write_record};
use crate::io::{open_input_with_threads, OutputWriter};
use crate::seq_util::IdParser;
use crate::simd::{revcomp_inplace, to_lower_inplace};
use rustc_hash::FxHashSet;
use xxhash_rust::xxh3::xxh3_128;

pub fn help_text() -> &'static str {
    "Find records shared across two or more FASTA/FASTQ files by ID, header, or sequence.\n\n\
Usage:\n  seqkit-fast common [flags] <file1> <file2> [files...]\n\n\
Flags:\n\
  -s, --by-seq                 compare by sequence\n\
  -n, --by-name                compare by full header instead of ID\n\
  -i, --ignore-case            case-insensitive comparison\n\
  -P, --only-positive-strand   consider positive strand only (with -s)\n\
  -h, --help                   show help\n"
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn record_key(
    by_seq: bool,
    by_name: bool,
    ignore_case: bool,
    only_pos: bool,
    id_parser: &IdParser,
    name: &[u8],
    seq: &[u8],
    tmp: &mut Vec<u8>,
) -> u128 {
    if by_seq {
        let s: &[u8] = if ignore_case {
            tmp.clear();
            tmp.extend_from_slice(seq);
            to_lower_inplace(tmp);
            tmp.as_slice()
        } else {
            seq
        };
        let hf = xxh3_128(s);
        if only_pos {
            hf
        } else {
            let is_rna = s.iter().any(|&b| b == b'U' || b == b'u');
            let mut rc = s.to_vec();
            revcomp_inplace(&mut rc, is_rna);
            hf.min(xxh3_128(&rc))
        }
    } else {
        let t = if by_name {
            name
        } else {
            id_parser.parse_id(name)
        };
        if ignore_case {
            tmp.clear();
            tmp.extend_from_slice(t);
            to_lower_inplace(tmp);
            xxh3_128(tmp.as_slice())
        } else {
            xxh3_128(t)
        }
    }
}

pub fn run(args: &[String]) -> Result<(), String> {
    let specs = vec![
        FlagSpec { short: Some('s'), long: "by-seq", kind: ArgKind::Bool },
        FlagSpec { short: Some('n'), long: "by-name", kind: ArgKind::Bool },
        FlagSpec { short: Some('i'), long: "ignore-case", kind: ArgKind::Bool },
        FlagSpec { short: Some('P'), long: "only-positive-strand", kind: ArgKind::Bool },
        FlagSpec { short: Some('e'), long: "check-embedded-seqs", kind: ArgKind::Bool },
    ];
    let parsed = parse_args(args, &specs)?;
    if parsed.help {
        print!("{}", help_text());
        return Ok(());
    }

    let files = parsed.input_files()?;
    if files.len() < 2 {
        return Err("common requires at least 2 input files".into());
    }

    let by_seq = parsed.flag("by-seq");
    let by_name = parsed.flag("by-name");
    let ignore_case = parsed.flag("ignore-case");
    let only_pos = parsed.flag("only-positive-strand");
    let id_parser = IdParser::from_global(&parsed.global)?;
    let line_width = parsed.global.line_width;

    // Build intersection of keys across files[1..]
    let mut common_keys: FxHashSet<u128> = FxHashSet::default();
    let mut tmp = Vec::new();
    {
        let reader = open_input_with_threads(&files[1], parsed.global.threads)?;
        for_each_record(reader, |rec| {
            let k = record_key(
                by_seq, by_name, ignore_case, only_pos, &id_parser, rec.name, rec.seq, &mut tmp,
            );
            common_keys.insert(k);
            Ok(())
        })?;
    }

    for path in &files[2..] {
        if common_keys.is_empty() {
            break;
        }
        let mut next_set: FxHashSet<u128> = FxHashSet::default();
        let reader = open_input_with_threads(path, parsed.global.threads)?;
        for_each_record(reader, |rec| {
            let k = record_key(
                by_seq, by_name, ignore_case, only_pos, &id_parser, rec.name, rec.seq, &mut tmp,
            );
            if common_keys.contains(&k) {
                next_set.insert(k);
            }
            Ok(())
        })?;
        common_keys = next_set;
    }

    // Stream files[0] and emit every record present in common_keys
    let mut out = OutputWriter::create(&parsed.global.out_file, parsed.global.compress_level)?;
    let mut out_buf = Vec::with_capacity(256 * 1024);

    if !common_keys.is_empty() {
        let reader = open_input_with_threads(&files[0], parsed.global.threads)?;
        for_each_record(reader, |rec| {
            let k = record_key(
                by_seq, by_name, ignore_case, only_pos, &id_parser, rec.name, rec.seq, &mut tmp,
            );
            if common_keys.contains(&k) {
                write_record(&mut out_buf, rec.name, rec.seq, rec.qual, line_width);
                if out_buf.len() >= 256 * 1024 {
                    out.write_all(&out_buf)?;
                    out_buf.clear();
                }
            }
            Ok(())
        })?;
    }
    if !out_buf.is_empty() {
        out.write_all(&out_buf)?;
    }
    out.finish()?;
    Ok(())
}
