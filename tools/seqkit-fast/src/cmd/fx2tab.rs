use crate::cli::{parse_args, ArgKind, FlagSpec};
use crate::fastx::{for_each_record_in_chunk, Format};
use crate::hot_kernel::{try_fast_fasta_fx2tab_chunk, try_fast_fasta_fx2tab_stream_threads};
use crate::pipeline::run_parallel_files_with_header;
use crate::seq_util::{avg_qual_from_slice, IdParser};
use crate::simd::{count_g_c, to_lower_inplace};
use md5::{Digest, Md5};

pub fn help_text() -> &'static str {
    "Convert FASTA/FASTQ records to tab-delimited format with optional sequence metrics.\n\n\
Usage:\n  seqkit-fast fx2tab [flags] [files...]\n\n\
Flags:\n\
  -l, --length                append sequence length\n\
  -g, --gc                    append GC content (%)\n\
  -G, --gc-skew               append GC-Skew (%)\n\
  -C, --base-count strings    append count of specified bases\n\
  -B, --base-content strings  append percentage of specified bases\n\
  -a, --alphabet              append sorted unique alphabet characters\n\
  -q, --avg-qual              append average read quality\n\
  -s, --seq-hash              append MD5 hash of sequence\n\
  -n, --name                  print names only (omit seq and qual)\n\
  -i, --only-id               print ID instead of full header\n\
  -H, --header-line           print header line\n\
  -Q, --no-qual               omit quality column\n\
  -I, --case-sensitive        case-sensitive base counts and MD5 hash\n\
  -b, --qual-ascii-base int   Phred ASCII base (default 33)\n\
  -h, --help                  show help\n"
}

struct Fx2TabState {
    print_len: bool,
    print_gc: bool,
    print_gc_skew: bool,
    base_counts: Vec<[u8; 256]>,
    base_contents: Vec<[u8; 256]>,
    print_alphabet: bool,
    print_avg_qual: bool,
    print_seq_hash: bool,
    only_name: bool,
    only_id: bool,
    no_qual: bool,
    case_sensitive: bool,
    qual_base: u8,
    id_parser: IdParser,
}

fn build_base_lut(spec: &str, case_sensitive: bool) -> [u8; 256] {
    let mut lut = [0u8; 256];
    for b in spec.bytes() {
        if case_sensitive {
            lut[b as usize] = 1;
        } else {
            lut[b.to_ascii_lowercase() as usize] = 1;
            lut[b.to_ascii_uppercase() as usize] = 1;
        }
    }
    lut
}

#[inline]
fn write_f64_2dp(out: &mut Vec<u8>, v: f64, itoa_buf: &mut itoa::Buffer) {
    let scaled = (v * 100.0).round() as i64;
    let abs = if scaled < 0 {
        out.push(b'-');
        scaled.unsigned_abs()
    } else {
        scaled as u64
    };
    let int_part = abs / 100;
    let frac = (abs % 100) as u8;
    out.extend_from_slice(itoa_buf.format(int_part).as_bytes());
    out.push(b'.');
    out.push(b'0' + (frac / 10));
    out.push(b'0' + (frac % 10));
}

fn is_simple_fasta_fx2tab(st: &Fx2TabState) -> bool {
    !st.only_name
        && !st.only_id
        && !st.print_len
        && !st.print_gc
        && !st.print_gc_skew
        && st.base_counts.is_empty()
        && st.base_contents.is_empty()
        && !st.print_alphabet
        && !st.print_avg_qual
        && !st.print_seq_hash
}

fn format_chunk(st: &Fx2TabState, chunk: &crate::fastx::RawChunk, out: &mut Vec<u8>) -> Result<(), String> {
    if chunk.format == Format::Fasta && is_simple_fasta_fx2tab(st) {
        if try_fast_fasta_fx2tab_chunk(chunk.data.as_slice(), st.no_qual, out)? {
            return Ok(());
        }
    }
    let mut scratch = Vec::new();
    let mut lower_buf = Vec::new();
    let mut itoa_buf = itoa::Buffer::new();

    for_each_record_in_chunk(chunk, &mut scratch, |rec| {
        let header = if st.only_id {
            st.id_parser.parse_id(rec.name)
        } else {
            rec.name
        };
        out.extend_from_slice(header);

        if !st.only_name {
            out.push(b'\t');
            out.extend_from_slice(rec.seq);
            if !st.no_qual {
                out.push(b'\t');
                if let Some(q) = rec.qual {
                    out.extend_from_slice(q);
                }
            }
        }

        let seq_len = rec.seq.len();

        if st.print_len {
            out.push(b'\t');
            out.extend_from_slice(itoa_buf.format(seq_len).as_bytes());
        }

        if st.print_gc || st.print_gc_skew {
            let (g, c) = count_g_c(rec.seq);
            if st.print_gc {
                out.push(b'\t');
                let pct = if seq_len > 0 {
                    ((g + c) as f64) * 100.0 / (seq_len as f64)
                } else {
                    0.0
                };
                write_f64_2dp(out, pct, &mut itoa_buf);
            }
            if st.print_gc_skew {
                out.push(b'\t');
                let skew = if g + c > 0 {
                    ((g as f64 - c as f64) / ((g + c) as f64)) * 100.0
                } else {
                    0.0
                };
                write_f64_2dp(out, skew, &mut itoa_buf);
            }
        }

        for lut in &st.base_counts {
            let mut cnt = 0u64;
            for &b in rec.seq {
                cnt += lut[b as usize] as u64;
            }
            out.push(b'\t');
            out.extend_from_slice(itoa_buf.format(cnt).as_bytes());
        }

        for lut in &st.base_contents {
            let mut cnt = 0u64;
            for &b in rec.seq {
                cnt += lut[b as usize] as u64;
            }
            out.push(b'\t');
            let pct = if seq_len > 0 {
                (cnt as f64) * 100.0 / (seq_len as f64)
            } else {
                0.0
            };
            write_f64_2dp(out, pct, &mut itoa_buf);
        }

        if st.print_alphabet {
            let mut seen = [false; 256];
            for &b in rec.seq {
                seen[b as usize] = true;
            }
            out.push(b'\t');
            for (b, &present) in seen.iter().enumerate() {
                if present {
                    out.push(b as u8);
                }
            }
        }

        if st.print_avg_qual {
            out.push(b'\t');
            let aq = match rec.qual {
                Some(q) => avg_qual_from_slice(q, st.qual_base),
                None => 0.0,
            };
            write_f64_2dp(out, aq, &mut itoa_buf);
        }

        if st.print_seq_hash {
            out.push(b'\t');
            let digest = if st.case_sensitive {
                Md5::digest(rec.seq)
            } else {
                lower_buf.clear();
                lower_buf.extend_from_slice(rec.seq);
                to_lower_inplace(&mut lower_buf);
                Md5::digest(&lower_buf)
            };
            const HEX: &[u8; 16] = b"0123456789abcdef";
            for &byte in digest.as_slice() {
                out.push(HEX[(byte >> 4) as usize]);
                out.push(HEX[(byte & 0x0f) as usize]);
            }
        }

        out.push(b'\n');
        Ok(())
    })
}

pub fn run(args: &[String]) -> Result<(), String> {
    let specs = vec![
        FlagSpec { short: Some('l'), long: "length", kind: ArgKind::Bool },
        FlagSpec { short: Some('g'), long: "gc", kind: ArgKind::Bool },
        FlagSpec { short: Some('G'), long: "gc-skew", kind: ArgKind::Bool },
        FlagSpec { short: Some('B'), long: "base-content", kind: ArgKind::MultiCsv },
        FlagSpec { short: Some('C'), long: "base-count", kind: ArgKind::MultiCsv },
        FlagSpec { short: Some('a'), long: "alphabet", kind: ArgKind::Bool },
        FlagSpec { short: Some('q'), long: "avg-qual", kind: ArgKind::Bool },
        FlagSpec { short: Some('s'), long: "seq-hash", kind: ArgKind::Bool },
        FlagSpec { short: Some('n'), long: "name", kind: ArgKind::Bool },
        FlagSpec { short: Some('i'), long: "only-id", kind: ArgKind::Bool },
        FlagSpec { short: Some('H'), long: "header-line", kind: ArgKind::Bool },
        FlagSpec { short: Some('Q'), long: "no-qual", kind: ArgKind::Bool },
        FlagSpec { short: Some('I'), long: "case-sensitive", kind: ArgKind::Bool },
        FlagSpec { short: Some('b'), long: "qual-ascii-base", kind: ArgKind::Value },
    ];
    let parsed = parse_args(args, &specs)?;
    if parsed.help {
        print!("{}", help_text());
        return Ok(());
    }

    let case_sensitive = parsed.flag("case-sensitive");
    let bc_names = parsed.multi("base-count");
    let bcont_names = parsed.multi("base-content");

    let state = Fx2TabState {
        print_len: parsed.flag("length"),
        print_gc: parsed.flag("gc"),
        print_gc_skew: parsed.flag("gc-skew"),
        base_counts: bc_names.iter().map(|s| build_base_lut(s, case_sensitive)).collect(),
        base_contents: bcont_names.iter().map(|s| build_base_lut(s, case_sensitive)).collect(),
        print_alphabet: parsed.flag("alphabet"),
        print_avg_qual: parsed.flag("avg-qual"),
        print_seq_hash: parsed.flag("seq-hash"),
        only_name: parsed.flag("name"),
        only_id: parsed.flag("only-id"),
        no_qual: parsed.flag("no-qual"),
        case_sensitive,
        qual_base: parsed.val_usize("qual-ascii-base", 33)? as u8,
        id_parser: IdParser::from_global(&parsed.global)?,
    };

    let header_bytes: Option<Vec<u8>> = if parsed.flag("header-line") {
        let mut cols: Vec<String> = Vec::new();
        cols.push(if state.only_id { "#id" } else { "#name" }.to_string());
        if !state.only_name {
            cols.push("seq".to_string());
            if !state.no_qual {
                cols.push("qual".to_string());
            }
        }
        if state.print_len {
            cols.push("length".to_string());
        }
        if state.print_gc {
            cols.push("GC".to_string());
        }
        if state.print_gc_skew {
            cols.push("GC-Skew".to_string());
        }
        for s in &bc_names {
            cols.push(s.clone());
        }
        for s in &bcont_names {
            cols.push(s.clone());
        }
        if state.print_alphabet {
            cols.push("alphabet".to_string());
        }
        if state.print_avg_qual {
            cols.push("avg.qual".to_string());
        }
        if state.print_seq_hash {
            cols.push("seq.hash".to_string());
        }
        let mut h = cols.join("\t").into_bytes();
        h.push(b'\n');
        Some(h)
    } else {
        None
    };

    let files = parsed.input_files()?;
    if header_bytes.is_none() && is_simple_fasta_fx2tab(&state) {
        if try_fast_fasta_fx2tab_stream_threads(
            &files,
            &parsed.global.out_file,
            state.no_qual,
            parsed.global.threads,
        )? {
            return Ok(());
        }
    }
    run_parallel_files_with_header(
        &files,
        parsed.global.threads,
        &parsed.global.out_file,
        parsed.global.compress_level,
        header_bytes.as_deref(),
        &state,
        format_chunk,
    )
}
