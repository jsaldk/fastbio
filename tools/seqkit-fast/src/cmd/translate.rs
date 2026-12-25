use crate::cli::{parse_args, ArgKind, FlagSpec};
use crate::fastx::{for_each_record_in_chunk, write_fasta_record};
use crate::pipeline::run_parallel_files;
use crate::seq_util::{guess_seq_type, GeneticCode, IdParser, SeqType};
use crate::simd::revcomp_inplace;

pub fn help_text() -> &'static str {
    "Translate DNA/RNA sequences to protein sequences (with full IUPAC codon support).\n\n\
Usage:\n  seqkit-fast translate [flags] [files...]\n\n\
Flags:\n\
  -T, --transl-table int      NCBI genetic code table ID (default 1)\n\
  -f, --frame strings         reading frame(s): 1,2,3,-1,-2,-3,6 (default [1])\n\
  -F, --append-frame          append _frame=N to sequence ID\n\
  -M, --init-codon-as-M       translate initial start codon to M\n\
  -x, --allow-unknown-codon   translate unknown codons to X\n\
      --clean                 replace stop codons '*' with 'X'\n\
      --trim                  remove trailing 'X' and '*' characters\n\
  -s, --out-subseqs           split on '*' and output individual ORFs/subsequences\n\
  -m, --min-len int           minimum amino acid length (with -s)\n\
  -h, --help                  show help\n"
}

struct TranslateState {
    code: GeneticCode,
    frames: Vec<i32>,
    append_frame: bool,
    init_as_m: bool,
    allow_unknown: bool,
    clean: bool,
    trim: bool,
    out_subseqs: bool,
    min_len: usize,
    line_width: usize,
    id_parser: IdParser,
    guess_len: usize,
}

#[allow(clippy::too_many_arguments)]
fn translate_slice(
    code: &GeneticCode,
    seq: &[u8],
    offset: usize,
    init_as_m: bool,
    allow_unknown: bool,
    clean: bool,
    trim: bool,
    out_aa: &mut Vec<u8>,
) -> Result<(), String> {
    out_aa.clear();
    if offset >= seq.len() {
        return Ok(());
    }
    let s = &seq[offset..];
    let n_codons = s.len() / 3;
    let mut at_orf_start = true;
    if !init_as_m && !clean && !trim {
        out_aa.resize(n_codons, 0);
        let dst = out_aa.as_mut_slice();
        if allow_unknown {
            let mut i = 0usize;
            for slot in dst.iter_mut() {
                *slot = code.translate_codon(s[i], s[i + 1], s[i + 2]).unwrap_or(b'X');
                i += 3;
            }
        } else {
            let mut i = 0usize;
            for slot in dst.iter_mut() {
                let b0 = s[i];
                let b1 = s[i + 1];
                let b2 = s[i + 2];
                *slot = match code.translate_codon(b0, b1, b2) {
                    Ok(a) => a,
                    Err(()) => {
                        return Err(format!(
                            "unknown codon: {}{}{}",
                            b0 as char, b1 as char, b2 as char
                        ));
                    }
                };
                i += 3;
            }
        }
        return Ok(());
    }
    out_aa.reserve(n_codons);
    for c in 0..n_codons {
        let i = c * 3;
        let b0 = s[i];
        let b1 = s[i + 1];
        let b2 = s[i + 2];
        let mut aa = match code.translate_codon(b0, b1, b2) {
            Ok(a) => a,
            Err(()) => {
                if allow_unknown {
                    b'X'
                } else {
                    return Err(format!(
                        "unknown codon: {}{}{}",
                        b0 as char, b1 as char, b2 as char
                    ));
                }
            }
        };
        if at_orf_start && init_as_m && code.is_init_codon(b0, b1, b2) {
            aa = b'M';
        }
        let is_stop = aa == b'*';
        if is_stop {
            at_orf_start = !at_orf_start;
        } else {
            at_orf_start = false;
        }
        if clean && is_stop {
            aa = b'X';
        }
        if trim && (aa == b'*' || aa == b'X') {
            break;
        }
        out_aa.push(aa);
    }
    Ok(())
}

pub fn run(args: &[String]) -> Result<(), String> {
    let specs = vec![
        FlagSpec { short: Some('T'), long: "transl-table", kind: ArgKind::Value },
        FlagSpec { short: Some('f'), long: "frame", kind: ArgKind::MultiCsv },
        FlagSpec { short: Some('F'), long: "append-frame", kind: ArgKind::Bool },
        FlagSpec { short: Some('M'), long: "init-codon-as-M", kind: ArgKind::Bool },
        FlagSpec { short: Some('x'), long: "allow-unknown-codon", kind: ArgKind::Bool },
        FlagSpec { short: None, long: "clean", kind: ArgKind::Bool },
        FlagSpec { short: None, long: "trim", kind: ArgKind::Bool },
        FlagSpec { short: Some('s'), long: "out-subseqs", kind: ArgKind::Bool },
        FlagSpec { short: Some('m'), long: "min-len", kind: ArgKind::Value },
    ];
    let parsed = parse_args(args, &specs)?;
    if parsed.help {
        print!("{}", help_text());
        return Ok(());
    }

    let table_id = parsed.val_i64("transl-table", 1)? as i32;
    let code = GeneticCode::from_id(table_id)?;

    let raw_frames = parsed.multi("frame");
    let mut frames = Vec::new();
    if raw_frames.is_empty() {
        frames.push(1);
    } else {
        for f in raw_frames {
            let v: i32 = f
                .parse()
                .map_err(|_| format!("invalid frame '{}'", f))?;
            if v == 6 {
                frames.extend_from_slice(&[1, 2, 3, -1, -2, -3]);
            } else if matches!(v, 1 | 2 | 3 | -1 | -2 | -3) {
                frames.push(v);
            } else {
                return Err(format!("invalid frame '{}': expected 1,2,3,-1,-2,-3,6", v));
            }
        }
    }

    let state = TranslateState {
        code,
        frames,
        append_frame: parsed.flag("append-frame"),
        init_as_m: parsed.flag("init-codon-as-M"),
        allow_unknown: parsed.flag("allow-unknown-codon"),
        clean: parsed.flag("clean"),
        trim: parsed.flag("trim"),
        out_subseqs: parsed.flag("out-subseqs"),
        min_len: parsed.val_usize("min-len", 0)?,
        line_width: parsed.global.line_width,
        id_parser: IdParser::from_global(&parsed.global)?,
        guess_len: parsed.global.alphabet_guess_seq_length,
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
            let mut rc_buf = Vec::new();
            let mut aa_buf = Vec::new();
            let mut hdr_buf = Vec::new();
            let mut checked_type = false;

            let need_rc = st.frames.iter().any(|&f| f < 0);

            for_each_record_in_chunk(chunk, &mut scratch, |rec| {
                if !checked_type && !rec.seq.is_empty() {
                    let t = guess_seq_type(rec.seq, st.guess_len);
                    if !matches!(t, SeqType::Dna | SeqType::Rna) {
                        return Err("command 'translate' only applies to DNA/RNA sequences".into());
                    }
                    checked_type = true;
                }

                if need_rc {
                    rc_buf.clear();
                    rc_buf.extend_from_slice(rec.seq);
                    revcomp_inplace(&mut rc_buf, false);
                }

                let (id, desc) = st.id_parser.split_id_desc(rec.name);

                for &fr in &st.frames {
                    let (src, offset) = if fr > 0 {
                        (rec.seq, (fr - 1) as usize)
                    } else {
                        (rc_buf.as_slice(), (-fr - 1) as usize)
                    };

                    translate_slice(
                        &st.code,
                        src,
                        offset,
                        st.init_as_m,
                        st.allow_unknown,
                        st.clean,
                        st.trim,
                        &mut aa_buf,
                    )?;

                    if st.out_subseqs {
                        let mut seg_start = 0usize;
                        let n = aa_buf.len();
                        let mut i = 0;
                        while i <= n {
                            if i == n || aa_buf[i] == b'*' {
                                let seg_len = i - seg_start;
                                if seg_len > 0 && seg_len >= st.min_len {
                                    let begin_nt = offset + seg_start * 3 + 1;
                                    let end_nt = offset + i * 3;
                                    hdr_buf.clear();
                                    hdr_buf.extend_from_slice(id);
                                    hdr_buf.extend_from_slice(
                                        format!("_frame={}_begin={}_end={} ", fr, begin_nt, end_nt)
                                            .as_bytes(),
                                    );
                                    hdr_buf.extend_from_slice(desc);
                                    write_fasta_record(out, &hdr_buf, &aa_buf[seg_start..i], st.line_width);
                                }
                                seg_start = i + 1;
                            }
                            i += 1;
                        }
                    } else {
                        let hdr: &[u8] = if st.append_frame {
                            hdr_buf.clear();
                            hdr_buf.extend_from_slice(id);
                            hdr_buf.extend_from_slice(format!("_frame={} ", fr).as_bytes());
                            hdr_buf.extend_from_slice(desc);
                            &hdr_buf
                        } else {
                            rec.name
                        };
                        write_fasta_record(out, hdr, &aa_buf, st.line_width);
                    }
                }
                Ok(())
            })
        },
    )
}
