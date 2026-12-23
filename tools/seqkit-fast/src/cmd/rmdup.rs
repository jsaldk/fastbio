use crate::cli::{parse_args, ArgKind, FlagSpec};
use crate::fastx::{for_each_record_in_chunk, write_record, FastxChunkReader};
use crate::io::{open_input, OutputWriter};
use crate::seq_util::IdParser;
use crate::simd::{revcomp_inplace, to_lower_inplace};
use crossbeam_channel::bounded;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use xxhash_rust::xxh3::xxh3_128;

pub fn help_text() -> &'static str {
    "Remove duplicate FASTA/FASTQ records by ID, full header, or sequence.\n\n\
Usage:\n  seqkit-fast rmdup [flags] [files...]\n\n\
Flags:\n\
  -s, --by-seq                 deduplicate by sequence\n\
  -n, --by-name                deduplicate by full header instead of ID\n\
  -i, --ignore-case            case-insensitive comparison\n\
  -P, --only-positive-strand   consider positive strand only (with -s)\n\
  -D, --dup-num-file string    file to write duplicate counts and ID lists\n\
  -d, --dup-seqs-file string   file to write removed duplicate records\n\
  -h, --help                   show help\n"
}

struct RmdupCfg {
    by_seq: bool,
    by_name: bool,
    ignore_case: bool,
    only_pos: bool,
    id_parser: IdParser,
}

#[inline]
fn compute_key(cfg: &RmdupCfg, name: &[u8], seq: &[u8], tmp: &mut Vec<u8>, rc_buf: &mut Vec<u8>) -> u128 {
    if cfg.by_seq {
        let base_slice: &[u8] = if cfg.ignore_case {
            tmp.clear();
            tmp.extend_from_slice(seq);
            to_lower_inplace(tmp);
            tmp.as_slice()
        } else {
            seq
        };
        let h_fwd = xxh3_128(base_slice);
        if cfg.only_pos {
            h_fwd
        } else {
            let is_rna = base_slice.iter().any(|&b| b == b'U' || b == b'u');
            rc_buf.clear();
            rc_buf.extend_from_slice(base_slice);
            revcomp_inplace(rc_buf, is_rna);
            let h_rc = xxh3_128(rc_buf.as_slice());
            h_fwd.min(h_rc)
        }
    } else {
        let target = if cfg.by_name {
            name
        } else {
            cfg.id_parser.parse_id(name)
        };
        if cfg.ignore_case {
            tmp.clear();
            tmp.extend_from_slice(target);
            to_lower_inplace(tmp);
            xxh3_128(tmp.as_slice())
        } else {
            xxh3_128(target)
        }
    }
}

struct HashedChunk {
    id: u64,
    chunk: crate::fastx::RawChunk,
    hashes: Vec<u128>,
}

fn hash_chunk(cfg: &RmdupCfg, chunk: crate::fastx::RawChunk) -> Result<HashedChunk, String> {
    let mut hashes = Vec::with_capacity(4096);
    let mut scratch = Vec::new();
    let mut tmp = Vec::new();
    let mut rc_buf = Vec::new();
    for_each_record_in_chunk(&chunk, &mut scratch, |rec| {
        hashes.push(compute_key(cfg, rec.name, rec.seq, &mut tmp, &mut rc_buf));
        Ok(())
    })?;
    Ok(HashedChunk {
        id: chunk.id,
        chunk,
        hashes,
    })
}

pub fn run(args: &[String]) -> Result<(), String> {
    let specs = vec![
        FlagSpec { short: Some('s'), long: "by-seq", kind: ArgKind::Bool },
        FlagSpec { short: Some('n'), long: "by-name", kind: ArgKind::Bool },
        FlagSpec { short: Some('i'), long: "ignore-case", kind: ArgKind::Bool },
        FlagSpec { short: Some('P'), long: "only-positive-strand", kind: ArgKind::Bool },
        FlagSpec { short: Some('D'), long: "dup-num-file", kind: ArgKind::Value },
        FlagSpec { short: Some('d'), long: "dup-seqs-file", kind: ArgKind::Value },
    ];
    let parsed = parse_args(args, &specs)?;
    if parsed.help {
        print!("{}", help_text());
        return Ok(());
    }

    let cfg = RmdupCfg {
        by_seq: parsed.flag("by-seq"),
        by_name: parsed.flag("by-name"),
        ignore_case: parsed.flag("ignore-case"),
        only_pos: parsed.flag("only-positive-strand"),
        id_parser: IdParser::from_global(&parsed.global)?,
    };

    let dup_num_path = parsed.val("dup-num-file").map(String::from);
    let dup_seqs_path = parsed.val("dup-seqs-file").map(String::from);
    let track_dup_ids = dup_num_path.is_some();

    let files = parsed.input_files()?;
    let line_width = parsed.global.line_width;
    let threads = parsed.global.threads.max(1);

    let mut out = OutputWriter::create(&parsed.global.out_file, parsed.global.compress_level)?;
    let mut dup_out = match dup_seqs_path {
        Some(ref p) => Some(OutputWriter::create(p, parsed.global.compress_level)?),
        None => None,
    };

    let mut seen: FxHashSet<u128> = FxHashSet::default();
    let mut dup_groups: FxHashMap<u128, Vec<Vec<u8>>> = FxHashMap::default();
    let mut dup_count: u64 = 0;

    let mut out_buf = Vec::with_capacity(512 * 1024);
    let mut dup_buf = Vec::with_capacity(128 * 1024);
    let mut scratch = Vec::new();

    let mut emit_hashed = |hc: HashedChunk| -> Result<(), String> {
        out_buf.clear();
        dup_buf.clear();
        let mut idx = 0usize;
        for_each_record_in_chunk(&hc.chunk, &mut scratch, |rec| {
            let key = hc.hashes[idx];
            idx += 1;
            if seen.insert(key) {
                write_record(&mut out_buf, rec.name, rec.seq, rec.qual, line_width);
                if track_dup_ids {
                    let id = cfg.id_parser.parse_id(rec.name).to_vec();
                    dup_groups.insert(key, vec![id]);
                }
            } else {
                dup_count += 1;
                if dup_out.is_some() {
                    write_record(&mut dup_buf, rec.name, rec.seq, rec.qual, line_width);
                }
                if track_dup_ids {
                    let id = cfg.id_parser.parse_id(rec.name).to_vec();
                    if let Some(v) = dup_groups.get_mut(&key) {
                        v.push(id);
                    }
                }
            }
            Ok(())
        })?;
        if !out_buf.is_empty() {
            out.write_all(&out_buf)?;
        }
        if let Some(ref mut dout) = dup_out {
            if !dup_buf.is_empty() {
                dout.write_all(&dup_buf)?;
            }
        }
        Ok(())
    };

    if threads <= 1 {
        for path in &files {
            let reader = open_input(path)?;
            let mut cr = FastxChunkReader::new(reader);
            while let Some(chunk) = cr.next_chunk()? {
                let hc = hash_chunk(&cfg, chunk)?;
                emit_hashed(hc)?;
            }
        }
    } else {
        let cap = (threads + 2).max(4);
        let (tx_work, rx_work) = bounded::<crate::fastx::RawChunk>(cap);
        let (tx_out, rx_out) = bounded::<HashedChunk>(cap);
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
                let _tx = tx_work;
                let mut gid = 0u64;
                'files: for path in files_ref {
                    if cancel_r.load(Ordering::Relaxed) {
                        break;
                    }
                    let reader = match open_input(path) {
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
                let cfg_ref = &cfg;
                s.spawn(move || {
                    while let Ok(chunk) = rx_w.recv() {
                        if cancel_w.load(Ordering::Relaxed) {
                            break;
                        }
                        match hash_chunk(cfg_ref, chunk) {
                            Ok(hc) => {
                                if tx_o.send(hc).is_err() {
                                    break;
                                }
                            }
                            Err(e) => {
                                set_err_w(e);
                                break;
                            }
                        }
                    }
                });
            }
            drop(rx_work);
            drop(tx_out);

            let mut next_id = 0u64;
            let mut pending: BTreeMap<u64, HashedChunk> = BTreeMap::new();
            while let Ok(hc) = rx_out.recv() {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                if hc.id == next_id {
                    if let Err(e) = emit_hashed(hc) {
                        set_err(e);
                        break;
                    }
                    next_id += 1;
                    while let Some(item) = pending.remove(&next_id) {
                        if let Err(e) = emit_hashed(item) {
                            set_err(e);
                            break;
                        }
                        next_id += 1;
                    }
                } else {
                    pending.insert(hc.id, hc);
                }
            }
            drop(rx_out);
        });

        if let Some(e) = first_err.into_inner().unwrap() {
            return Err(e);
        }
    }

    out.finish()?;
    if let Some(dout) = dup_out {
        dout.finish()?;
    }

    if let Some(ref dpath) = dup_num_path {
        let mut entries: Vec<(usize, Vec<Vec<u8>>)> = dup_groups
            .into_values()
            .filter(|v| v.len() > 1)
            .map(|v| (v.len(), v))
            .collect();
        entries.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1[0].cmp(&b.1[0])));
        let mut dnw = OutputWriter::create(dpath, parsed.global.compress_level)?;
        let mut line = Vec::new();
        for (cnt, ids) in entries {
            line.clear();
            line.extend_from_slice(cnt.to_string().as_bytes());
            line.push(b'\t');
            for (i, id) in ids.iter().enumerate() {
                if i > 0 {
                    line.extend_from_slice(b", ");
                }
                line.extend_from_slice(id);
            }
            line.push(b'\n');
            dnw.write_all(&line)?;
        }
        dnw.finish()?;
    }

    if !parsed.global.quiet {
        eprintln!("[INFO] {} duplicated records removed", dup_count);
    }

    Ok(())
}
