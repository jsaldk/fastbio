use crate::cli::{parse_args, ArgKind, FlagSpec};
use crate::fastx::{for_each_record, for_each_record_in_chunk, write_record};
use crate::io::{open_input, open_input_with_threads, OutputWriter};
use crate::pipeline::run_parallel_files;
use regex::bytes::Regex;
use rustc_hash::FxHashMap;
use std::io::{BufRead, BufReader};

pub fn help_text() -> &'static str {
    "Replace sequence headers or sequences using regular expressions.\n\n\
Usage:\n  seqkit-fast replace [flags] [files...]\n\n\
Flags:\n\
  -p, --pattern string         regular expression pattern\n\
  -r, --replacement string     replacement string (supports $1, {nr}, {kv})\n\
  -s, --by-seq                 replace sequence instead of header (FASTA only)\n\
  -i, --ignore-case            case-insensitive regex matching\n\
      --nr-width int           minimum zero-padded width for {nr} (default 1)\n\
  -k, --kv-file string         tab-delimited key-value file for {kv}\n\
  -I, --key-capt-idx int       1-based capture group index for {kv} key (default 1)\n\
  -K, --keep-key               keep original key when missing from kv-file\n\
  -U, --keep-untouch           leave record unchanged when key is missing from kv-file\n\
  -m, --key-miss-repl string   replacement when key is missing from kv-file\n\
  -h, --help                   show help\n"
}

pub fn run(args: &[String]) -> Result<(), String> {
    let specs = vec![
        FlagSpec { short: Some('p'), long: "pattern", kind: ArgKind::Value },
        FlagSpec { short: Some('r'), long: "replacement", kind: ArgKind::Value },
        FlagSpec { short: Some('s'), long: "by-seq", kind: ArgKind::Bool },
        FlagSpec { short: Some('i'), long: "ignore-case", kind: ArgKind::Bool },
        FlagSpec { short: None, long: "nr-width", kind: ArgKind::Value },
        FlagSpec { short: Some('k'), long: "kv-file", kind: ArgKind::Value },
        FlagSpec { short: Some('I'), long: "key-capt-idx", kind: ArgKind::Value },
        FlagSpec { short: Some('K'), long: "keep-key", kind: ArgKind::Bool },
        FlagSpec { short: Some('U'), long: "keep-untouch", kind: ArgKind::Bool },
        FlagSpec { short: Some('m'), long: "key-miss-repl", kind: ArgKind::Value },
    ];
    let parsed = parse_args(args, &specs)?;
    if parsed.help {
        print!("{}", help_text());
        return Ok(());
    }

    let pat_str = parsed
        .val("pattern")
        .ok_or_else(|| "replace requires -p/--pattern".to_string())?;
    let repl_str = parsed.val("replacement").unwrap_or("").to_string();
    let by_seq = parsed.flag("by-seq");
    let ignore_case = parsed.flag("ignore-case");
    let nr_width = parsed.val_usize("nr-width", 1)?;
    let key_capt_idx = parsed.val_usize("key-capt-idx", 1)?;
    let keep_key = parsed.flag("keep-key");
    let keep_untouch = parsed.flag("keep-untouch");
    let key_miss_repl = parsed.val("key-miss-repl").unwrap_or("").to_string();

    let rx_str = if ignore_case {
        format!("(?i){}", pat_str)
    } else {
        pat_str.to_string()
    };
    let re = Regex::new(&rx_str).map_err(|e| format!("invalid regex '{}': {}", pat_str, e))?;

    let mut kv_map: Option<FxHashMap<Vec<u8>, Vec<u8>>> = None;
    if let Some(kvp) = parsed.val("kv-file") {
        let mut map = FxHashMap::default();
        let reader = open_input(kvp)?;
        for line in BufReader::new(reader).lines() {
            let line = line.map_err(|e| format!("reading kv-file {}: {}", kvp, e))?;
            let t = line.trim_end_matches(&['\r', '\n'][..]);
            if t.is_empty() {
                continue;
            }
            if let Some((k, v)) = t.split_once('\t') {
                let key = if ignore_case {
                    k.to_lowercase().into_bytes()
                } else {
                    k.as_bytes().to_vec()
                };
                map.insert(key, v.as_bytes().to_vec());
            }
        }
        kv_map = Some(map);
    }

    let has_nr = !by_seq && repl_str.contains("{nr}");
    let has_kv = !by_seq && repl_str.contains("{kv}");
    let files = parsed.input_files()?;
    let line_width = parsed.global.line_width;

    // Fast parallel path when {nr} is not needed!
    if !has_nr && !has_kv {
        struct SimpleReplaceState {
            re: Regex,
            repl: Vec<u8>,
            by_seq: bool,
            line_width: usize,
        }
        let st = SimpleReplaceState {
            re,
            repl: repl_str.into_bytes(),
            by_seq,
            line_width,
        };
        return run_parallel_files(
            &files,
            parsed.global.threads,
            &parsed.global.out_file,
            parsed.global.compress_level,
            &st,
            |st, chunk, out| {
                let mut scratch = Vec::new();
                for_each_record_in_chunk(chunk, &mut scratch, |rec| {
                    if st.by_seq {
                        let new_seq = st.re.replace_all(rec.seq, st.repl.as_slice());
                        write_record(out, rec.name, &new_seq, rec.qual, st.line_width);
                    } else {
                        let new_name = st.re.replace_all(rec.name, st.repl.as_slice());
                        write_record(out, &new_name, rec.seq, rec.qual, st.line_width);
                    }
                    Ok(())
                })
            },
        );
    }

    // Sequential path for {nr} and/or {kv}
    let mut out = OutputWriter::create(&parsed.global.out_file, parsed.global.compress_level)?;
    let mut out_buf = Vec::with_capacity(256 * 1024);
    let mut nr: u64 = 0;

    for path in &files {
        let reader = open_input_with_threads(path, parsed.global.threads)?;
        for_each_record(reader, |rec| {
            nr += 1;
            let mut cur_repl = if has_nr {
                let nr_str = format!("{:0width$}", nr, width = nr_width);
                repl_str.replace("{nr}", &nr_str)
            } else {
                repl_str.clone()
            };

            let new_name: Vec<u8> = if has_kv {
                if let Some(ref map) = kv_map {
                    if let Some(caps) = re.captures(rec.name) {
                        if let Some(m) = caps.get(key_capt_idx) {
                            let lookup_key = if ignore_case {
                                m.as_bytes().to_ascii_lowercase()
                            } else {
                                m.as_bytes().to_vec()
                            };
                            if let Some(val) = map.get(&lookup_key) {
                                let val_s = String::from_utf8_lossy(val);
                                cur_repl = cur_repl.replace("{kv}", &val_s);
                                re.replace_all(rec.name, cur_repl.as_bytes()).into_owned()
                            } else if keep_untouch {
                                rec.name.to_vec()
                            } else if keep_key {
                                let ks = String::from_utf8_lossy(m.as_bytes());
                                cur_repl = cur_repl.replace("{kv}", &ks);
                                re.replace_all(rec.name, cur_repl.as_bytes()).into_owned()
                            } else {
                                cur_repl = cur_repl.replace("{kv}", &key_miss_repl);
                                re.replace_all(rec.name, cur_repl.as_bytes()).into_owned()
                            }
                        } else {
                            rec.name.to_vec()
                        }
                    } else {
                        rec.name.to_vec()
                    }
                } else {
                    re.replace_all(rec.name, cur_repl.as_bytes()).into_owned()
                }
            } else {
                re.replace_all(rec.name, cur_repl.as_bytes()).into_owned()
            };

            write_record(&mut out_buf, &new_name, rec.seq, rec.qual, line_width);
            if out_buf.len() >= 256 * 1024 {
                out.write_all(&out_buf)?;
                out_buf.clear();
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
