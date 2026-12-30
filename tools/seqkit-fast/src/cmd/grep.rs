use crate::cli::{parse_args, ArgKind, FlagSpec};
use crate::fastx::{for_each_record_in_chunk, open_mmap_chunks, write_record, ChunkData, FastxChunkReader, RawChunk, DEFAULT_CHUNK_BYTES};
use crate::io::{open_input, open_input_with_threads, OutputWriter};
use crate::pipeline::run_parallel_files;
use crate::seq_util::{degenerate_to_regex, iupac_mask, parse_region_str, resolve_region, IdParser};
use crate::simd::{revcomp_inplace, to_lower_inplace};
use aho_corasick::{AhoCorasick, AhoCorasickBuilder};
use crossbeam_channel::bounded;
use memchr::memmem;
use regex::bytes::Regex;
use rustc_hash::FxHashSet;
use std::io::{BufRead, BufReader};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

pub fn help_text() -> &'static str {
    "Search FASTA/FASTQ records by ID, full header, or sequence motif.\n\n\
Usage:\n  seqkit-fast grep [flags] [files...]\n\n\
Flags:\n\
  -p, --pattern strings        search pattern(s)\n\
  -f, --pattern-file string    file containing one pattern per line\n\
  -r, --use-regexp             treat patterns as regular expressions\n\
  -s, --by-seq                 search inside sequence (default: search ID)\n\
  -n, --by-name                match full header instead of ID\n\
  -i, --ignore-case            case-insensitive matching\n\
  -v, --invert-match           output non-matching records\n\
  -C, --count                  print count of matching records only\n\
  -m, --max-mismatch int       maximum allowed mismatches (with -s)\n\
  -d, --degenerate             patterns contain IUPAC degenerate bases (with -s)\n\
  -P, --only-positive-strand   search positive strand only (with -s)\n\
  -R, --region string          restrict sequence search to 1-based start:end\n\
  -c, --circular               circular sequence search (with -s)\n\
  -h, --help                   show help\n"
}

enum Matcher {
    ExactSet(FxHashSet<Vec<u8>>),
    SeqSingle {
        fwd: Box<memmem::Finder<'static>>,
        rc: Option<Box<memmem::Finder<'static>>>,
    },
    SeqAc(AhoCorasick),
    SeqMismatch {
        patterns: Vec<Vec<u8>>,
        max_mm: usize,
        degenerate: bool,
    },
    Regexes(Vec<Regex>),
}

struct GrepState {
    matcher: Matcher,
    by_seq: bool,
    by_name: bool,
    ignore_case: bool,
    invert: bool,
    only_pos: bool,
    circular: bool,
    region: Option<(i64, i64)>,
    line_width: usize,
    id_parser: IdParser,
}

fn load_patterns(parsed: &crate::cli::ParsedArgs) -> Result<Vec<String>, String> {
    let mut pats = parsed.multi("pattern");
    if let Some(pf) = parsed.val("pattern-file") {
        let reader = open_input(pf)?;
        for line in BufReader::new(reader).lines() {
            let line = line.map_err(|e| format!("reading pattern file {}: {}", pf, e))?;
            let t = line.trim_end_matches(&['\r', '\n'][..]);
            if !t.is_empty() {
                pats.push(t.to_string());
            }
        }
    }
    if pats.is_empty() {
        return Err("grep requires at least one pattern via -p or -f".into());
    }
    Ok(pats)
}

#[inline]
fn mismatch_contains(hay: &[u8], pat: &[u8], max_mm: usize, degenerate: bool, ignore_case: bool) -> bool {
    let m = pat.len();
    if m == 0 {
        return true;
    }
    if hay.len() < m {
        return false;
    }
    for i in 0..=hay.len() - m {
        let mut mm = 0usize;
        let win = &hay[i..i + m];
        if degenerate {
            for j in 0..m {
                let pm = iupac_mask(pat[j]);
                let sm = iupac_mask(win[j]);
                let ok = if pm != 0 && sm != 0 {
                    (pm & sm) != 0
                } else if ignore_case {
                    pat[j].eq_ignore_ascii_case(&win[j])
                } else {
                    pat[j] == win[j]
                };
                if !ok {
                    mm += 1;
                    if mm > max_mm {
                        break;
                    }
                }
            }
        } else if ignore_case {
            for j in 0..m {
                if !pat[j].eq_ignore_ascii_case(&win[j]) {
                    mm += 1;
                    if mm > max_mm {
                        break;
                    }
                }
            }
        } else {
            for j in 0..m {
                if pat[j] != win[j] {
                    mm += 1;
                    if mm > max_mm {
                        break;
                    }
                }
            }
        }
        if mm <= max_mm {
            return true;
        }
    }
    false
}

fn record_matches(st: &GrepState, name: &[u8], seq: &[u8], tmp: &mut Vec<u8>) -> bool {
    if !st.by_seq {
        let target = if st.by_name {
            name
        } else {
            st.id_parser.parse_id(name)
        };
        return match &st.matcher {
            Matcher::ExactSet(set) => {
                if st.ignore_case {
                    tmp.clear();
                    tmp.extend_from_slice(target);
                    to_lower_inplace(tmp);
                    set.contains(tmp.as_slice())
                } else {
                    set.contains(target)
                }
            }
            Matcher::Regexes(res) => res.iter().any(|re| re.is_match(target)),
            _ => false,
        };
    }

    let region_slice = if let Some((s, e)) = st.region {
        match resolve_region(seq.len(), s, e) {
            Some((lo, hi)) => &seq[lo..hi],
            None => &[],
        }
    } else {
        seq
    };

    // Prepare haystack if circular or ignore_case for exact search
    let hay: &[u8] = if st.circular {
        tmp.clear();
        tmp.extend_from_slice(region_slice);
        tmp.extend_from_slice(region_slice);
        if st.ignore_case && matches!(st.matcher, Matcher::SeqSingle { .. } | Matcher::SeqAc(_)) {
            to_lower_inplace(tmp);
        }
        tmp.as_slice()
    } else if st.ignore_case && matches!(st.matcher, Matcher::SeqSingle { .. } | Matcher::SeqAc(_)) {
        tmp.clear();
        tmp.extend_from_slice(region_slice);
        to_lower_inplace(tmp);
        tmp.as_slice()
    } else {
        region_slice
    };

    match &st.matcher {
        Matcher::SeqSingle { fwd, rc } => {
            if fwd.find(hay).is_some() {
                return true;
            }
            if let Some(ref r) = rc {
                if r.find(hay).is_some() {
                    return true;
                }
            }
            false
        }
        Matcher::SeqAc(ac) => ac.is_match(hay),
        Matcher::SeqMismatch {
            patterns,
            max_mm,
            degenerate,
        } => {
            for p in patterns {
                if mismatch_contains(hay, p, *max_mm, *degenerate, st.ignore_case) {
                    return true;
                }
            }
            false
        }
        Matcher::Regexes(res) => {
            if res.iter().any(|re| re.is_match(hay)) {
                return true;
            }
            if !st.only_pos {
                let mut rc_buf = hay.to_vec();
                revcomp_inplace(&mut rc_buf, false);
                if res.iter().any(|re| re.is_match(&rc_buf)) {
                    return true;
                }
            }
            false
        }
        Matcher::ExactSet(_) => false,
    }
}

pub fn run(args: &[String]) -> Result<(), String> {
    let specs = vec![
        FlagSpec { short: Some('p'), long: "pattern", kind: ArgKind::MultiCsv },
        FlagSpec { short: Some('f'), long: "pattern-file", kind: ArgKind::Value },
        FlagSpec { short: Some('r'), long: "use-regexp", kind: ArgKind::Bool },
        FlagSpec { short: Some('s'), long: "by-seq", kind: ArgKind::Bool },
        FlagSpec { short: Some('n'), long: "by-name", kind: ArgKind::Bool },
        FlagSpec { short: Some('i'), long: "ignore-case", kind: ArgKind::Bool },
        FlagSpec { short: Some('v'), long: "invert-match", kind: ArgKind::Bool },
        FlagSpec { short: Some('C'), long: "count", kind: ArgKind::Bool },
        FlagSpec { short: Some('c'), long: "circular", kind: ArgKind::Bool },
        FlagSpec { short: Some('m'), long: "max-mismatch", kind: ArgKind::Value },
        FlagSpec { short: Some('d'), long: "degenerate", kind: ArgKind::Bool },
        FlagSpec { short: Some('P'), long: "only-positive-strand", kind: ArgKind::Bool },
        FlagSpec { short: Some('R'), long: "region", kind: ArgKind::Value },
        FlagSpec { short: Some('D'), long: "allow-duplicated-patterns", kind: ArgKind::Bool },
        FlagSpec { short: None, long: "delete-matched", kind: ArgKind::Bool },
        FlagSpec { short: Some('I'), long: "immediate-output", kind: ArgKind::Bool },
    ];
    let parsed = parse_args(args, &specs)?;
    if parsed.help {
        print!("{}", help_text());
        return Ok(());
    }

    let pats = load_patterns(&parsed)?;
    let by_seq = parsed.flag("by-seq");
    let by_name = parsed.flag("by-name");
    let use_regexp = parsed.flag("use-regexp");
    let ignore_case = parsed.flag("ignore-case");
    let invert = parsed.flag("invert-match");
    let count_only = parsed.flag("count");
    let max_mm = parsed.val_usize("max-mismatch", 0)?;
    let degenerate = parsed.flag("degenerate");
    let only_pos = parsed.flag("only-positive-strand");
    let circular = parsed.flag("circular");
    let region = match parsed.val("region") {
        Some(r) => Some(parse_region_str(r)?),
        None => None,
    };

    let matcher = if !by_seq {
        if use_regexp {
            let mut res = Vec::with_capacity(pats.len());
            for p in &pats {
                let pat_str = if ignore_case {
                    format!("(?i){}", p)
                } else {
                    p.clone()
                };
                res.push(Regex::new(&pat_str).map_err(|e| format!("invalid regex '{}': {}", p, e))?);
            }
            Matcher::Regexes(res)
        } else {
            let mut set = FxHashSet::with_capacity_and_hasher(pats.len(), Default::default());
            for p in &pats {
                let mut b = p.as_bytes().to_vec();
                if ignore_case {
                    to_lower_inplace(&mut b);
                }
                set.insert(b);
            }
            Matcher::ExactSet(set)
        }
    } else if use_regexp {
        let mut res = Vec::with_capacity(pats.len());
        for p in &pats {
            let pat_str = if ignore_case {
                format!("(?i){}", p)
            } else {
                p.clone()
            };
            res.push(Regex::new(&pat_str).map_err(|e| format!("invalid regex '{}': {}", p, e))?);
        }
        Matcher::Regexes(res)
    } else if max_mm > 0 {
        let mut all_pats = Vec::with_capacity(pats.len() * 2);
        for p in &pats {
            let b = p.as_bytes().to_vec();
            if !only_pos {
                let mut rc = b.clone();
                revcomp_inplace(&mut rc, false);
                if rc != b {
                    all_pats.push(rc);
                }
            }
            all_pats.push(b);
        }
        Matcher::SeqMismatch {
            patterns: all_pats,
            max_mm,
            degenerate,
        }
    } else if degenerate {
        let mut res = Vec::with_capacity(pats.len());
        for p in &pats {
            let rx = degenerate_to_regex(p, ignore_case);
            res.push(Regex::new(&rx).map_err(|e| format!("invalid degenerate pattern '{}': {}", p, e))?);
        }
        Matcher::Regexes(res)
    } else {
        // Exact sequence substring matching: precompute revcomp of patterns ONCE!
        let mut exact_pats: Vec<Vec<u8>> = Vec::with_capacity(pats.len() * 2);
        for p in &pats {
            let mut b = p.as_bytes().to_vec();
            if ignore_case {
                to_lower_inplace(&mut b);
            }
            if !only_pos {
                let mut rc = b.clone();
                revcomp_inplace(&mut rc, false);
                if rc != b {
                    exact_pats.push(rc);
                }
            }
            exact_pats.push(b);
        }
        if exact_pats.len() <= 2 && pats.len() == 1 {
            let mut fwd = pats[0].as_bytes().to_vec();
            if ignore_case {
                to_lower_inplace(&mut fwd);
            }
            let rc = if !only_pos {
                let mut r = fwd.clone();
                revcomp_inplace(&mut r, false);
                if r != fwd { Some(r) } else { None }
            } else {
                None
            };
            Matcher::SeqSingle {
                fwd: Box::new(memmem::Finder::new(&fwd).into_owned()),
                rc: rc.map(|r| Box::new(memmem::Finder::new(&r).into_owned())),
            }
        } else {
            let ac = AhoCorasickBuilder::new()
                .build(&exact_pats)
                .map_err(|e| format!("aho-corasick build error: {}", e))?;
            Matcher::SeqAc(ac)
        }
    };

    let state = GrepState {
        matcher,
        by_seq,
        by_name,
        ignore_case,
        invert,
        only_pos,
        circular,
        region,
        line_width: parsed.global.line_width,
        id_parser: IdParser::from_global(&parsed.global)?,
    };

    let files = parsed.input_files()?;

    if count_only {
        let total = AtomicU64::new(0);
        let threads = parsed.global.threads.max(1);
        if threads <= 1 {
            let mut scratch = Vec::new();
            let mut tmp = Vec::new();
            let mut cnt = 0u64;
            for path in &files {
                if let Some((map, format, ranges)) = open_mmap_chunks(path, DEFAULT_CHUNK_BYTES)? {
                    for (id, (st, en)) in ranges.into_iter().enumerate() {
                        let chunk = RawChunk {
                            id: id as u64,
                            format,
                            data: ChunkData::Mmap {
                                map: map.clone(),
                                start: st,
                                end: en,
                            },
                        };
                        for_each_record_in_chunk(&chunk, &mut scratch, |rec| {
                            let m = record_matches(&state, rec.name, rec.seq, &mut tmp);
                            if m ^ state.invert {
                                cnt += 1;
                            }
                            Ok(())
                        })?;
                    }
                    continue;
                }
                let reader = open_input(path)?;
                let mut cr = FastxChunkReader::new(reader);
                let mut raw_buf = Vec::with_capacity(1024 * 1024);
                while let Some(chunk) = cr.next_chunk_reuse(raw_buf)? {
                    for_each_record_in_chunk(&chunk, &mut scratch, |rec| {
                        let m = record_matches(&state, rec.name, rec.seq, &mut tmp);
                        if m ^ state.invert {
                            cnt += 1;
                        }
                        Ok(())
                    })?;
                    raw_buf = chunk.data.into_owned_vec().unwrap_or_else(|| Vec::with_capacity(1024 * 1024));
                }
            }
            total.store(cnt, Ordering::Relaxed);
        } else {
            let cap = (threads * 2).max(4);
            let (tx, rx) = bounded::<RawChunk>(cap);
            let (tx_free, rx_free) = bounded::<Vec<u8>>(cap + threads + 2);
            let cancel = AtomicBool::new(false);
            let first_err: Mutex<Option<String>> = Mutex::new(None);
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
                    let _tx = tx;
                    let mut gid = 0u64;
                    'outer: for path in files_ref {
                        if cancel_r.load(Ordering::Relaxed) {
                            break;
                        }
                        match open_mmap_chunks(path, DEFAULT_CHUNK_BYTES) {
                            Ok(Some((map, format, ranges))) => {
                                for (st, en) in ranges {
                                    if cancel_r.load(Ordering::Relaxed) {
                                        break 'outer;
                                    }
                                    let chunk = RawChunk {
                                        id: gid,
                                        format,
                                        data: ChunkData::Mmap {
                                            map: map.clone(),
                                            start: st,
                                            end: en,
                                        },
                                    };
                                    gid += 1;
                                    if _tx.send(chunk).is_err() {
                                        break 'outer;
                                    }
                                }
                                continue;
                            }
                            Ok(None) => {}
                            Err(e) => {
                                set_err_r(e);
                                break;
                            }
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
                                break 'outer;
                            }
                            let reuse = rx_free.try_recv().unwrap_or_else(|_| Vec::with_capacity(1024 * 1024));
                            match cr.next_chunk_reuse(reuse) {
                                Ok(Some(mut chunk)) => {
                                    chunk.id = gid;
                                    gid += 1;
                                    if _tx.send(chunk).is_err() {
                                        break 'outer;
                                    }
                                }
                                Ok(None) => break,
                                Err(e) => {
                                    set_err_r(e);
                                    break 'outer;
                                }
                            }
                        }
                    }
                });

                for _ in 0..threads {
                    let rx_w = rx.clone();
                    let tx_f = tx_free.clone();
                    let cancel_w = &cancel;
                    let set_err_w = &set_err;
                    let st_ref = &state;
                    let tot_ref = &total;
                    s.spawn(move || {
                        let mut scratch = Vec::new();
                        let mut tmp = Vec::new();
                        let mut local = 0u64;
                        while let Ok(chunk) = rx_w.recv() {
                            if cancel_w.load(Ordering::Relaxed) {
                                if let Some(v) = chunk.data.into_owned_vec() {
                                    let _ = tx_f.try_send(v);
                                }
                                break;
                            }
                            let res = for_each_record_in_chunk(&chunk, &mut scratch, |rec| {
                                let m = record_matches(st_ref, rec.name, rec.seq, &mut tmp);
                                if m ^ st_ref.invert {
                                    local += 1;
                                }
                                Ok(())
                            });
                            if let Some(v) = chunk.data.into_owned_vec() {
                                let _ = tx_f.try_send(v);
                            }
                            if let Err(e) = res {
                                set_err_w(e);
                                break;
                            }
                        }
                        tot_ref.fetch_add(local, Ordering::Relaxed);
                    });
                }
                drop(rx);
                drop(tx_free);
            });
            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(e);
            }
        }
        let mut out = OutputWriter::create(&parsed.global.out_file, parsed.global.compress_level)?;
        let line = format!("{}\n", total.load(Ordering::Relaxed));
        out.write_all(line.as_bytes())?;
        out.finish()?;
        return Ok(());
    }

    run_parallel_files(
        &files,
        parsed.global.threads,
        &parsed.global.out_file,
        parsed.global.compress_level,
        &state,
        |st, chunk, out| {
            let mut scratch = Vec::new();
            let mut tmp = Vec::new();
            for_each_record_in_chunk(chunk, &mut scratch, |rec| {
                let m = record_matches(st, rec.name, rec.seq, &mut tmp);
                if m ^ st.invert {
                    write_record(out, rec.name, rec.seq, rec.qual, st.line_width);
                }
                Ok(())
            })
        },
    )
}
