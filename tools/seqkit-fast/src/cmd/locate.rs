use crate::cli::{parse_args, ArgKind, FlagSpec};
use crate::fastx::{for_each_record, for_each_record_in_chunk, FastxChunkReader};
use crate::io::{compress_gzip_member, is_gzip_path, open_input, open_input_with_threads, OutputWriter};
use crate::seq_util::{degenerate_to_regex, iupac_mask, IdParser};
use crate::simd::{revcomp_inplace, to_lower_inplace};
use crossbeam_channel::bounded;
use memchr::memmem;
use regex::bytes::Regex;
use std::collections::BTreeMap;
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

pub fn help_text() -> &'static str {
    "Locate subsequences or motifs in FASTA/FASTQ files.\n\n\
Usage:\n  seqkit-fast locate [flags] [files...]\n\n\
Flags:\n\
  -p, --pattern strings        motif pattern(s)\n\
  -f, --pattern-file string    FASTA file of motif patterns\n\
  -i, --ignore-case            case-insensitive search\n\
  -d, --degenerate             patterns contain IUPAC degenerate bases\n\
  -P, --only-positive-strand   search positive strand only\n\
  -r, --use-regexp             treat patterns as regular expressions\n\
      --bed                    output hits in BED6 format\n\
  -G, --non-greedy             non-greedy search\n\
  -m, --max-mismatch int       maximum allowed mismatches\n\
  -c, --circular               circular sequence search\n\
  -M, --hide-matched           omit matched sequence column\n\
  -h, --help                   show help\n"
}

struct PatternItem {
    name: Vec<u8>,
    raw: Vec<u8>,
    lower: Vec<u8>,
    re: Option<Regex>,
}

struct LocateState {
    patterns: Vec<PatternItem>,
    ignore_case: bool,
    degenerate: bool,
    only_pos: bool,
    use_regexp: bool,
    bed: bool,
    non_greedy: bool,
    max_mm: usize,
    circular: bool,
    hide_matched: bool,
    id_parser: IdParser,
}

fn find_hits_on_strand(
    st: &LocateState,
    pat: &PatternItem,
    hay_orig: &[u8],
    hay_cmp: &[u8],
    orig_len: usize,
    hits: &mut Vec<(usize, usize)>,
) {
    hits.clear();
    let n = hay_orig.len();
    if let Some(ref re) = pat.re {
        let mut pos = 0usize;
        while pos <= n {
            if let Some(m) = re.find_at(hay_orig, pos) {
                if m.start() >= orig_len {
                    break;
                }
                hits.push((m.start(), m.end()));
                if st.non_greedy {
                    pos = m.end() + 1;
                } else {
                    pos = m.start() + 1;
                }
                if m.start() == m.end() {
                    pos = m.end() + 1;
                }
            } else {
                break;
            }
        }
        return;
    }

    let p = if st.ignore_case {
        pat.lower.as_slice()
    } else {
        pat.raw.as_slice()
    };
    let m = p.len();
    if m == 0 || n < m {
        return;
    }

    if st.max_mm == 0 && !st.degenerate {
        let finder = memmem::Finder::new(p);
        let mut pos = 0usize;
        while pos + m <= n {
            if let Some(rel) = finder.find(&hay_cmp[pos..]) {
                let start = pos + rel;
                if start >= orig_len {
                    break;
                }
                let end = start + m;
                hits.push((start, end));
                pos = if st.non_greedy { end + 1 } else { start + 1 };
            } else {
                break;
            }
        }
        return;
    }

    // Mismatch and/or degenerate sliding scan
    let mut pos = 0usize;
    while pos + m <= n && pos < orig_len {
        let win = &hay_cmp[pos..pos + m];
        let mut mm = 0usize;
        if st.degenerate {
            for j in 0..m {
                let pm = iupac_mask(pat.raw[j]);
                let sm = iupac_mask(hay_orig[pos + j]);
                let ok = if pm != 0 && sm != 0 {
                    (pm & sm) != 0
                } else if st.ignore_case {
                    p[j] == win[j]
                } else {
                    pat.raw[j] == hay_orig[pos + j]
                };
                if !ok {
                    mm += 1;
                    if mm > st.max_mm {
                        break;
                    }
                }
            }
        } else {
            for j in 0..m {
                if p[j] != win[j] {
                    mm += 1;
                    if mm > st.max_mm {
                        break;
                    }
                }
            }
        }
        if mm <= st.max_mm {
            let end = pos + m;
            hits.push((pos, end));
            pos = if st.non_greedy { end + 1 } else { pos + 1 };
        } else {
            pos += 1;
        }
    }
}

fn process_locate_chunk(
    st: &LocateState,
    chunk: &crate::fastx::RawChunk,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let mut scratch = Vec::new();
    let mut hay_buf = Vec::new();
    let mut lower_buf = Vec::new();
    let mut rc_buf = Vec::new();
    let mut rc_lower = Vec::new();
    let mut hits = Vec::new();
    let mut itoa_a = itoa::Buffer::new();
    let mut itoa_b = itoa::Buffer::new();

    for_each_record_in_chunk(chunk, &mut scratch, |rec| {
        let orig_len = rec.seq.len();
        if orig_len == 0 {
            return Ok(());
        }
        let seq_id = st.id_parser.parse_id(rec.name);

        let hay_pos: &[u8] = if st.circular {
            hay_buf.clear();
            hay_buf.extend_from_slice(rec.seq);
            hay_buf.extend_from_slice(rec.seq);
            &hay_buf
        } else {
            rec.seq
        };

        let hay_pos_cmp: &[u8] = if st.ignore_case && !st.use_regexp {
            lower_buf.clear();
            lower_buf.extend_from_slice(hay_pos);
            to_lower_inplace(&mut lower_buf);
            &lower_buf
        } else {
            hay_pos
        };

        if !st.only_pos {
            rc_buf.clear();
            rc_buf.extend_from_slice(rec.seq);
            revcomp_inplace(&mut rc_buf, false);
            if st.circular {
                let first_len = rc_buf.len();
                rc_buf.extend_from_within(..first_len);
            }
            if st.ignore_case && !st.use_regexp {
                rc_lower.clear();
                rc_lower.extend_from_slice(&rc_buf);
                to_lower_inplace(&mut rc_lower);
            }
        }

        for pat in &st.patterns {
            // Positive strand
            find_hits_on_strand(st, pat, hay_pos, hay_pos_cmp, orig_len, &mut hits);
            for &(s0, e0) in &hits {
                if st.bed {
                    out.extend_from_slice(seq_id);
                    out.push(b'\t');
                    out.extend_from_slice(itoa_a.format(s0).as_bytes());
                    out.push(b'\t');
                    out.extend_from_slice(itoa_b.format(e0).as_bytes());
                    out.push(b'\t');
                    out.extend_from_slice(&pat.name);
                    out.extend_from_slice(b"\t0\t+\n");
                } else {
                    out.extend_from_slice(seq_id);
                    out.push(b'\t');
                    out.extend_from_slice(&pat.name);
                    out.push(b'\t');
                    out.extend_from_slice(&pat.raw);
                    out.extend_from_slice(b"\t+\t");
                    out.extend_from_slice(itoa_a.format(s0 + 1).as_bytes());
                    out.push(b'\t');
                    out.extend_from_slice(itoa_b.format(e0).as_bytes());
                    if !st.hide_matched {
                        out.push(b'\t');
                        out.extend_from_slice(&hay_pos[s0..e0]);
                    }
                    out.push(b'\n');
                }
            }

            // Negative strand (search revcomp left-to-right, map coords back to + strand)
            if !st.only_pos {
                let rc_cmp: &[u8] = if st.ignore_case && !st.use_regexp {
                    &rc_lower
                } else {
                    &rc_buf
                };
                find_hits_on_strand(st, pat, &rc_buf, rc_cmp, orig_len, &mut hits);
                for &(rs0, re0) in &hits {
                    let mlen = re0 - rs0;
                    // On revcomp of length L, [rs0, re0) corresponds to [L - re0, L - rs0) on + strand.
                    let (orig_s0, orig_e0) = if re0 <= orig_len {
                        (orig_len - re0, orig_len - rs0)
                    } else {
                        // Circular wrap on - strand
                        let start0 = orig_len - (re0 - orig_len);
                        (start0, start0 + mlen)
                    };
                    if st.bed {
                        out.extend_from_slice(seq_id);
                        out.push(b'\t');
                        out.extend_from_slice(itoa_a.format(orig_s0).as_bytes());
                        out.push(b'\t');
                        out.extend_from_slice(itoa_b.format(orig_e0).as_bytes());
                        out.push(b'\t');
                        out.extend_from_slice(&pat.name);
                        out.extend_from_slice(b"\t0\t-\n");
                    } else {
                        out.extend_from_slice(seq_id);
                        out.push(b'\t');
                        out.extend_from_slice(&pat.name);
                        out.push(b'\t');
                        out.extend_from_slice(&pat.raw);
                        out.extend_from_slice(b"\t-\t");
                        out.extend_from_slice(itoa_a.format(orig_s0 + 1).as_bytes());
                        out.push(b'\t');
                        out.extend_from_slice(itoa_b.format(orig_e0).as_bytes());
                        if !st.hide_matched {
                            out.push(b'\t');
                            out.extend_from_slice(&rc_buf[rs0..re0]);
                        }
                        out.push(b'\n');
                    }
                }
            }
        }
        Ok(())
    })
}

pub fn run(args: &[String]) -> Result<(), String> {
    let specs = vec![
        FlagSpec { short: Some('p'), long: "pattern", kind: ArgKind::MultiCsv },
        FlagSpec { short: Some('f'), long: "pattern-file", kind: ArgKind::Value },
        FlagSpec { short: Some('i'), long: "ignore-case", kind: ArgKind::Bool },
        FlagSpec { short: Some('d'), long: "degenerate", kind: ArgKind::Bool },
        FlagSpec { short: Some('P'), long: "only-positive-strand", kind: ArgKind::Bool },
        FlagSpec { short: Some('r'), long: "use-regexp", kind: ArgKind::Bool },
        FlagSpec { short: None, long: "bed", kind: ArgKind::Bool },
        FlagSpec { short: Some('G'), long: "non-greedy", kind: ArgKind::Bool },
        FlagSpec { short: Some('m'), long: "max-mismatch", kind: ArgKind::Value },
        FlagSpec { short: Some('c'), long: "circular", kind: ArgKind::Bool },
        FlagSpec { short: Some('M'), long: "hide-matched", kind: ArgKind::Bool },
        FlagSpec { short: Some('I'), long: "immediate-output", kind: ArgKind::Bool },
        FlagSpec { short: Some('F'), long: "use-fmi", kind: ArgKind::Bool },
    ];
    let parsed = parse_args(args, &specs)?;
    if parsed.help {
        print!("{}", help_text());
        return Ok(());
    }

    let ignore_case = parsed.flag("ignore-case");
    let degenerate = parsed.flag("degenerate");
    let only_pos = parsed.flag("only-positive-strand");
    let use_regexp = parsed.flag("use-regexp");
    let bed = parsed.flag("bed");
    let non_greedy = parsed.flag("non-greedy");
    let max_mm = parsed.val_usize("max-mismatch", 0)?;
    let circular = parsed.flag("circular");
    let hide_matched = parsed.flag("hide-matched");

    let mut raw_pats: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    for p in parsed.multi("pattern") {
        let b = p.into_bytes();
        raw_pats.push((b.clone(), b));
    }
    if let Some(pf) = parsed.val("pattern-file") {
        let reader = open_input(pf)?;
        for_each_record(reader, |rec| {
            raw_pats.push((rec.name.to_vec(), rec.seq.to_vec()));
            Ok(())
        })?;
    }
    if raw_pats.is_empty() {
        return Err("locate requires patterns via -p or -f".into());
    }

    let mut patterns = Vec::with_capacity(raw_pats.len());
    for (name, raw) in raw_pats {
        let mut lower = raw.clone();
        to_lower_inplace(&mut lower);
        let re = if use_regexp {
            let s = String::from_utf8_lossy(&raw);
            let rx = if ignore_case {
                format!("(?i){}", s)
            } else {
                s.into_owned()
            };
            Some(Regex::new(&rx).map_err(|e| format!("invalid regex '{}': {}", rx, e))?)
        } else if degenerate && max_mm == 0 {
            let s = String::from_utf8_lossy(&raw);
            let rx = degenerate_to_regex(&s, ignore_case);
            Some(Regex::new(&rx).map_err(|e| format!("invalid degenerate pattern: {}", e))?)
        } else {
            None
        };
        patterns.push(PatternItem { name, raw, lower, re });
    }

    let state = LocateState {
        patterns,
        ignore_case,
        degenerate,
        only_pos,
        use_regexp,
        bed,
        non_greedy,
        max_mm,
        circular,
        hide_matched,
        id_parser: IdParser::from_global(&parsed.global)?,
    };

    let files = parsed.input_files()?;
    let out_path = &parsed.global.out_file;
    let compress_level = parsed.global.compress_level;
    let gz_out = out_path != "-" && is_gzip_path(out_path);
    let mut raw_out = OutputWriter::create_raw(out_path)?;
    let mut wrote_any = false;

    if !bed {
        let hdr: &[u8] = if hide_matched {
            b"seqID\tpatternName\tpattern\tstrand\tstart\tend\n"
        } else {
            b"seqID\tpatternName\tpattern\tstrand\tstart\tend\tmatched\n"
        };
        if gz_out {
            let gz = compress_gzip_member(hdr, compress_level)?;
            raw_out.write_all(&gz).map_err(|e| format!("write error: {}", e))?;
        } else {
            raw_out.write_all(hdr).map_err(|e| format!("write error: {}", e))?;
        }
        wrote_any = true;
    }

    let threads = parsed.global.threads.max(1);
    if threads <= 1 {
        let mut out_buf = Vec::with_capacity(512 * 1024);
        for path in &files {
            let reader = open_input(path)?;
            let mut cr = FastxChunkReader::new(reader);
            while let Some(chunk) = cr.next_chunk()? {
                out_buf.clear();
                process_locate_chunk(&state, &chunk, &mut out_buf)?;
                if !out_buf.is_empty() {
                    if gz_out {
                        let gz = compress_gzip_member(&out_buf, compress_level)?;
                        raw_out.write_all(&gz).map_err(|e| format!("write error: {}", e))?;
                    } else {
                        raw_out.write_all(&out_buf).map_err(|e| format!("write error: {}", e))?;
                    }
                    wrote_any = true;
                }
            }
        }
        if gz_out && !wrote_any {
            let gz = compress_gzip_member(&[], compress_level)?;
            raw_out.write_all(&gz).map_err(|e| format!("write error: {}", e))?;
        }
        raw_out.flush().map_err(|e| format!("flush error: {}", e))?;
        return Ok(());
    }

    let cap = (threads * 2).max(4);
    let cancel = AtomicBool::new(false);
    let first_err: Mutex<Option<String>> = Mutex::new(None);
    let (tx_work, rx_work) = bounded::<crate::fastx::RawChunk>(cap);
    let (tx_out, rx_out) = bounded::<(u64, Vec<u8>)>(cap);
    let set_err = |msg: String| {
        let mut g = first_err.lock().unwrap();
        if g.is_none() {
            *g = Some(msg);
        }
        cancel.store(true, Ordering::SeqCst);
    };

    std::thread::scope(|s| {
        let cancel_r = &cancel;
        let set_err_r = &set_err;
        let files_ref = &files;
        s.spawn(move || {
            let _tx = tx_work;
            let mut gid = 0u64;
            'files: for path in files_ref {
                if cancel_r.load(Ordering::Relaxed) {
                    break;
                }
                let reader = match open_input_with_threads(path, threads) {
                    Ok(r) => r,
                    Err(e) => {
                        set_err_r(e);
                        break;
                    }
                };
                let mut cr = FastxChunkReader::new(reader);
                loop {
                    if cancel_r.load(Ordering::Relaxed) {
                        break 'files;
                    }
                    match cr.next_chunk() {
                        Ok(Some(mut chunk)) => {
                            chunk.id = gid;
                            gid += 1;
                            if _tx.send(chunk).is_err() {
                                break 'files;
                            }
                        }
                        Ok(None) => break,
                        Err(e) => {
                            set_err_r(e);
                            break 'files;
                        }
                    }
                }
            }
        });

        for _ in 0..threads {
            let rx_w = rx_work.clone();
            let tx_o = tx_out.clone();
            let cancel_w = &cancel;
            let set_err_w = &set_err;
            let st_ref = &state;
            s.spawn(move || {
                let mut out_buf = Vec::with_capacity(512 * 1024);
                while let Ok(chunk) = rx_w.recv() {
                    if cancel_w.load(Ordering::Relaxed) {
                        break;
                    }
                    out_buf.clear();
                    if let Err(e) = process_locate_chunk(st_ref, &chunk, &mut out_buf) {
                        set_err_w(e);
                        break;
                    }
                    let payload = if gz_out && !out_buf.is_empty() {
                        match compress_gzip_member(&out_buf, compress_level) {
                            Ok(gz) => gz,
                            Err(e) => {
                                set_err_w(e);
                                break;
                            }
                        }
                    } else {
                        out_buf.clone()
                    };
                    if tx_o.send((chunk.id, payload)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(rx_work);
        drop(tx_out);

        let mut next_id = 0u64;
        let mut pending: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
        while let Ok((id, payload)) = rx_out.recv() {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            if id == next_id {
                if !payload.is_empty() {
                    if let Err(e) = raw_out.write_all(&payload) {
                        set_err(format!("write error: {}", e));
                        break;
                    }
                    wrote_any = true;
                }
                next_id += 1;
                while let Some(buf) = pending.remove(&next_id) {
                    if !buf.is_empty() {
                        if let Err(e) = raw_out.write_all(&buf) {
                            set_err(format!("write error: {}", e));
                            break;
                        }
                        wrote_any = true;
                    }
                    next_id += 1;
                }
            } else {
                pending.insert(id, payload);
            }
        }
        drop(rx_out);
    });

    if let Some(e) = first_err.into_inner().unwrap() {
        return Err(e);
    }
    if gz_out && !wrote_any {
        let gz = compress_gzip_member(&[], compress_level)?;
        raw_out.write_all(&gz).map_err(|e| format!("write error: {}", e))?;
    }
    raw_out.flush().map_err(|e| format!("flush error: {}", e))?;
    Ok(())
}
