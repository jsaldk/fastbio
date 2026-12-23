use crate::cli::{parse_args, ArgKind, FlagSpec};
use crate::fastx::{for_each_record_in_chunk, write_fasta_seq, write_record};
use crate::pipeline::run_parallel_files;
use crate::seq_util::{avg_qual_from_slice, guess_seq_type, validate_seq, IdParser, SeqType};
use crate::simd::{
    complement_inplace, dna_to_rna_inplace, revcomp_inplace, reverse_inplace, rna_to_dna_inplace,
    to_lower_inplace, to_upper_inplace,
};

pub fn help_text() -> &'static str {
    "Transform and filter FASTA/FASTQ sequences.\n\n\
Usage:\n  seqkit-fast seq [flags] [files...]\n\n\
Flags:\n\
  -r, --reverse               reverse sequence (and quality for FASTQ)\n\
  -p, --complement            complement sequence\n\
  -v, --validate-seq          validate sequence characters against alphabet\n\
  -u, --upper-case            convert sequences to upper case\n\
  -l, --lower-case            convert sequences to lower case\n\
  -g, --remove-gaps           remove gap characters\n\
  -G, --gap-letters string    gap characters to strip (default \"- \\t.\")\n\
  -m, --min-len int           minimum sequence length (-1 for unlimited)\n\
  -M, --max-len int           maximum sequence length (-1 for unlimited)\n\
  -Q, --min-qual float        minimum average read quality (-1 for unlimited)\n\
  -R, --max-qual float        maximum average read quality (-1 for unlimited)\n\
  -b, --qual-ascii-base int   Phred ASCII base (default 33)\n\
  -n, --name                  print headers only\n\
  -i, --only-id               print IDs instead of full headers\n\
  -s, --seq                   print sequences only\n\
  -q, --qual                  print quality strings only\n\
      --dna2rna               convert T/t to U/u\n\
      --rna2dna               convert U/u to T/t\n\
  -h, --help                  show help\n"
}

struct SeqState {
    reverse: bool,
    complement: bool,
    validate: bool,
    upper: bool,
    lower: bool,
    remove_gaps: bool,
    gap_lut: [u8; 256],
    min_len: i64,
    max_len: i64,
    min_qual: f64,
    max_qual: f64,
    qual_base: u8,
    only_name: bool,
    only_id: bool,
    only_seq: bool,
    only_qual: bool,
    dna2rna: bool,
    rna2dna: bool,
    line_width: usize,
    forced_type: Option<SeqType>,
    guess_len: usize,
    id_parser: IdParser,
}

pub fn run(args: &[String]) -> Result<(), String> {
    let specs = vec![
        FlagSpec { short: Some('r'), long: "reverse", kind: ArgKind::Bool },
        FlagSpec { short: Some('p'), long: "complement", kind: ArgKind::Bool },
        FlagSpec { short: Some('v'), long: "validate-seq", kind: ArgKind::Bool },
        FlagSpec { short: Some('u'), long: "upper-case", kind: ArgKind::Bool },
        FlagSpec { short: Some('l'), long: "lower-case", kind: ArgKind::Bool },
        FlagSpec { short: Some('g'), long: "remove-gaps", kind: ArgKind::Bool },
        FlagSpec { short: Some('G'), long: "gap-letters", kind: ArgKind::Value },
        FlagSpec { short: Some('m'), long: "min-len", kind: ArgKind::Value },
        FlagSpec { short: Some('M'), long: "max-len", kind: ArgKind::Value },
        FlagSpec { short: Some('Q'), long: "min-qual", kind: ArgKind::Value },
        FlagSpec { short: Some('R'), long: "max-qual", kind: ArgKind::Value },
        FlagSpec { short: Some('b'), long: "qual-ascii-base", kind: ArgKind::Value },
        FlagSpec { short: Some('n'), long: "name", kind: ArgKind::Bool },
        FlagSpec { short: Some('i'), long: "only-id", kind: ArgKind::Bool },
        FlagSpec { short: Some('s'), long: "seq", kind: ArgKind::Bool },
        FlagSpec { short: Some('q'), long: "qual", kind: ArgKind::Bool },
        FlagSpec { short: None, long: "dna2rna", kind: ArgKind::Bool },
        FlagSpec { short: None, long: "rna2dna", kind: ArgKind::Bool },
    ];
    let parsed = parse_args(args, &specs)?;
    if parsed.help {
        print!("{}", help_text());
        return Ok(());
    }

    let gap_str = parsed.val("gap-letters").unwrap_or("- \t.");
    let mut gap_lut = [0u8; 256];
    for b in gap_str.bytes() {
        gap_lut[b as usize] = 1;
    }

    let forced_type = SeqType::from_opt(&parsed.global.seq_type)?;
    let validate = parsed.flag("validate-seq") || parsed.global.seq_type_explicit;
    let id_parser = IdParser::from_global(&parsed.global)?;

    let state = SeqState {
        reverse: parsed.flag("reverse"),
        complement: parsed.flag("complement"),
        validate,
        upper: parsed.flag("upper-case"),
        lower: parsed.flag("lower-case"),
        remove_gaps: parsed.flag("remove-gaps"),
        gap_lut,
        min_len: parsed.val_i64("min-len", -1)?,
        max_len: parsed.val_i64("max-len", -1)?,
        min_qual: parsed.val_f64("min-qual", -1.0)?,
        max_qual: parsed.val_f64("max-qual", -1.0)?,
        qual_base: parsed.val_usize("qual-ascii-base", 33)? as u8,
        only_name: parsed.flag("name"),
        only_id: parsed.flag("only-id"),
        only_seq: parsed.flag("seq"),
        only_qual: parsed.flag("qual"),
        dna2rna: parsed.flag("dna2rna"),
        rna2dna: parsed.flag("rna2dna"),
        line_width: parsed.global.line_width,
        forced_type,
        guess_len: parsed.global.alphabet_guess_seq_length,
        id_parser,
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
            let mut seq_buf = Vec::new();
            let mut qual_buf = Vec::new();
            let mut guessed: Option<SeqType> = st.forced_type;

            for_each_record_in_chunk(chunk, &mut scratch, |rec| {
                let mut seq_owned = false;
                let mut qual_owned = false;

                // Filter on raw or gap-removed length? SeqKit removes gaps before length check when -g is set.
                let cur_seq: &[u8] = if st.remove_gaps {
                    seq_buf.clear();
                    for &b in rec.seq {
                        if st.gap_lut[b as usize] == 0 {
                            seq_buf.push(b);
                        }
                    }
                    seq_owned = true;
                    &seq_buf
                } else {
                    rec.seq
                };

                if st.validate {
                    let stype = *guessed.get_or_insert_with(|| guess_seq_type(cur_seq, st.guess_len));
                    validate_seq(cur_seq, stype)?;
                }

                let len = cur_seq.len() as i64;
                if st.min_len >= 0 && len < st.min_len {
                    return Ok(());
                }
                if st.max_len >= 0 && len > st.max_len {
                    return Ok(());
                }

                if st.min_qual >= 0.0 || st.max_qual >= 0.0 {
                    if let Some(q) = rec.qual {
                        let aq = avg_qual_from_slice(q, st.qual_base);
                        if st.min_qual >= 0.0 && aq + 1e-12 < st.min_qual {
                            return Ok(());
                        }
                        if st.max_qual >= 0.0 && aq + 1e-12 >= st.max_qual {
                            return Ok(());
                        }
                    } else if st.min_qual >= 0.0 {
                        return Ok(());
                    }
                }

                if st.only_name {
                    let h = if st.only_id {
                        st.id_parser.parse_id(rec.name)
                    } else {
                        rec.name
                    };
                    out.extend_from_slice(h);
                    out.push(b'\n');
                    return Ok(());
                }

                let need_seq_mut = st.reverse || st.complement || st.upper || st.lower || st.dna2rna || st.rna2dna;
                if need_seq_mut && !seq_owned {
                    seq_buf.clear();
                    seq_buf.extend_from_slice(rec.seq);
                    seq_owned = true;
                }

                if seq_owned {
                    if st.dna2rna {
                        dna_to_rna_inplace(&mut seq_buf);
                    }
                    if st.rna2dna {
                        rna_to_dna_inplace(&mut seq_buf);
                    }
                    let is_rna = if st.complement {
                        let stype = *guessed.get_or_insert_with(|| guess_seq_type(&seq_buf, st.guess_len));
                        matches!(stype, SeqType::Rna)
                    } else {
                        false
                    };
                    if st.reverse && st.complement {
                        revcomp_inplace(&mut seq_buf, is_rna);
                    } else if st.reverse {
                        reverse_inplace(&mut seq_buf);
                    } else if st.complement {
                        complement_inplace(&mut seq_buf, is_rna);
                    }
                    if st.upper {
                        to_upper_inplace(&mut seq_buf);
                    } else if st.lower {
                        to_lower_inplace(&mut seq_buf);
                    }
                }

                let final_seq: &[u8] = if seq_owned { &seq_buf } else { rec.seq };

                if st.only_seq {
                    write_fasta_seq(out, final_seq, 0);
                    return Ok(());
                }

                let final_qual: Option<&[u8]> = if let Some(q) = rec.qual {
                    if st.remove_gaps {
                        qual_buf.clear();
                        for (&sb, &qb) in rec.seq.iter().zip(q.iter()) {
                            if st.gap_lut[sb as usize] == 0 {
                                qual_buf.push(qb);
                            }
                        }
                        if st.reverse {
                            reverse_inplace(&mut qual_buf);
                        }
                        qual_owned = true;
                    } else if st.reverse {
                        qual_buf.clear();
                        qual_buf.extend_from_slice(q);
                        reverse_inplace(&mut qual_buf);
                        qual_owned = true;
                    }
                    Some(if qual_owned { qual_buf.as_slice() } else { q })
                } else {
                    None
                };

                if st.only_qual {
                    if let Some(q) = final_qual {
                        out.extend_from_slice(q);
                        out.push(b'\n');
                    }
                    return Ok(());
                }

                let header = if st.only_id {
                    st.id_parser.parse_id(rec.name)
                } else {
                    rec.name
                };
                write_record(out, header, final_seq, final_qual, st.line_width);
                Ok(())
            })
        },
    )
}
