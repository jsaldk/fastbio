use crate::cli::{parse_args, ArgKind, FlagSpec};
use crate::fastx::{for_each_record_in_chunk, write_record};
use crate::pipeline::run_parallel_files;
use crate::seq_util::IdParser;

pub fn help_text() -> &'static str {
    "Extract subsequences in sliding windows.\n\n\
Usage:\n  seqkit-fast sliding [flags] [files...]\n\n\
Flags:\n\
  -W, --window int          window size\n\
  -s, --step int            step size\n\
  -C, --circular-genome     treat sequences as circular\n\
  -c, --circular            alias for --circular-genome\n\
  -g, --greedy              emit final window even if shorter than window size\n\
  -S, --suffix string       suffix appended to sequence ID (default \"_sliding\")\n\
  -h, --help                show help\n"
}

struct SlidingState {
    window: usize,
    step: usize,
    circular: bool,
    greedy: bool,
    suffix: Vec<u8>,
    line_width: usize,
    id_parser: IdParser,
}

pub fn run(args: &[String]) -> Result<(), String> {
    let specs = vec![
        FlagSpec { short: Some('W'), long: "window", kind: ArgKind::Value },
        FlagSpec { short: Some('s'), long: "step", kind: ArgKind::Value },
        FlagSpec { short: Some('C'), long: "circular-genome", kind: ArgKind::Bool },
        FlagSpec { short: Some('c'), long: "circular", kind: ArgKind::Bool },
        FlagSpec { short: Some('g'), long: "greedy", kind: ArgKind::Bool },
        FlagSpec { short: Some('S'), long: "suffix", kind: ArgKind::Value },
    ];
    let parsed = parse_args(args, &specs)?;
    if parsed.help {
        print!("{}", help_text());
        return Ok(());
    }

    let window = parsed.val_usize("window", 0)?;
    let step = parsed.val_usize("step", 0)?;
    if window == 0 {
        return Err("sliding requires -W/--window > 0".into());
    }
    if step == 0 {
        return Err("sliding requires -s/--step > 0".into());
    }

    let state = SlidingState {
        window,
        step,
        circular: parsed.flag("circular-genome") || parsed.flag("circular"),
        greedy: parsed.flag("greedy"),
        suffix: parsed.val("suffix").unwrap_or("_sliding").as_bytes().to_vec(),
        line_width: parsed.global.line_width,
        id_parser: IdParser::from_global(&parsed.global)?,
    };

    let files = parsed.input_files()?;
    run_parallel_files(
        &files,
        parsed.global.threads,
        &parsed.global.out_file,
        parsed.global.compress_level,
        &state,
        |st, chunk, out| {
            let mut scratch = Vec::new();
            let mut hdr_buf = Vec::new();
            let mut circ_seq = Vec::new();
            let mut circ_qual = Vec::new();
            let mut itoa_a = itoa::Buffer::new();
            let mut itoa_b = itoa::Buffer::new();

            for_each_record_in_chunk(chunk, &mut scratch, |rec| {
                let len = rec.seq.len();
                if len == 0 {
                    return Ok(());
                }
                let id = st.id_parser.parse_id(rec.name);

                if st.circular {
                    let ext = st.window.min(len);
                    circ_seq.clear();
                    circ_seq.extend_from_slice(rec.seq);
                    circ_seq.extend_from_slice(&rec.seq[..ext]);
                    if let Some(q) = rec.qual {
                        circ_qual.clear();
                        circ_qual.extend_from_slice(q);
                        circ_qual.extend_from_slice(&q[..ext]);
                    }
                    let mut i = 0usize;
                    while i < len {
                        let end_idx = (i + st.window).min(circ_seq.len());
                        let end_1 = ((i + (end_idx - i) - 1) % len) + 1;
                        hdr_buf.clear();
                        hdr_buf.extend_from_slice(id);
                        hdr_buf.extend_from_slice(&st.suffix);
                        hdr_buf.push(b':');
                        hdr_buf.extend_from_slice(itoa_a.format(i + 1).as_bytes());
                        hdr_buf.push(b'-');
                        hdr_buf.extend_from_slice(itoa_b.format(end_1).as_bytes());
                        let q_slice = rec.qual.map(|_| &circ_qual[i..end_idx]);
                        write_record(out, &hdr_buf, &circ_seq[i..end_idx], q_slice, st.line_width);
                        i += st.step;
                    }
                } else {
                    let mut i = 0usize;
                    while i < len {
                        let end = (i + st.window).min(len);
                        if end - i < st.window && !st.greedy {
                            break;
                        }
                        hdr_buf.clear();
                        hdr_buf.extend_from_slice(id);
                        hdr_buf.extend_from_slice(&st.suffix);
                        hdr_buf.push(b':');
                        hdr_buf.extend_from_slice(itoa_a.format(i + 1).as_bytes());
                        hdr_buf.push(b'-');
                        hdr_buf.extend_from_slice(itoa_b.format(end).as_bytes());
                        let q_slice = rec.qual.map(|q| &q[i..end]);
                        write_record(out, &hdr_buf, &rec.seq[i..end], q_slice, st.line_width);
                        if end == len && !st.greedy {
                            break;
                        }
                        i += st.step;
                    }
                }
                Ok(())
            })
        },
    )
}
