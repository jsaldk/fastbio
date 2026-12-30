use crate::cli::{parse_args, ArgKind, FlagSpec};
use crate::fastx::{for_each_record_in_chunk, for_each_record_span_in_chunk, open_mmap_chunks, write_record, ChunkData, FastxChunkReader, Format, RawChunk, DEFAULT_CHUNK_BYTES};
use crate::io::{open_input, open_input_with_threads, OutputWriter};
use crate::seq_util::IdParser;
use crate::simd::{revcomp_inplace, to_lower_inplace};
use crossbeam_channel::bounded;
use memchr::memchr2;
use rustc_hash::FxHashMap;
use std::collections::{BTreeMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use xxhash_rust::xxh3::xxh3_128;

/// Identity hasher for already-avalanched 128-bit XXH3 digests.
#[derive(Default)]
struct PreHashedU128(u64);

impl Hasher for PreHashedU128 {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        if bytes.len() >= 8 {
            self.0 = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
        }
    }
    #[inline]
    fn write_u128(&mut self, i: u128) {
        self.0 = (i as u64) ^ ((i >> 64) as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

type U128Set = HashSet<u128, BuildHasherDefault<PreHashedU128>>;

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
            let is_rna = memchr2(b'U', b'u', base_slice).is_some();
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
    spans: Vec<(u32, u32)>,
}

struct HashScratch {
    rec: Vec<u8>,
    tmp: Vec<u8>,
    rc: Vec<u8>,
}

impl HashScratch {
    fn new() -> Self {
        Self {
            rec: Vec::new(),
            tmp: Vec::new(),
            rc: Vec::new(),
        }
    }
}

fn hash_chunk(
    cfg: &RmdupCfg,
    chunk: RawChunk,
    mut hashes: Vec<u128>,
    mut spans: Vec<(u32, u32)>,
    sc: &mut HashScratch,
    track_spans: bool,
) -> Result<HashedChunk, String> {
    hashes.clear();
    spans.clear();
    if track_spans && chunk.format == Format::Fastq {
        for_each_record_span_in_chunk(&chunk, &mut sc.rec, |s, e, rec| {
            hashes.push(compute_key(cfg, rec.name, rec.seq, &mut sc.tmp, &mut sc.rc));
            spans.push((s as u32, e as u32));
            Ok(())
        })?;
    } else {
        for_each_record_in_chunk(&chunk, &mut sc.rec, |rec| {
            hashes.push(compute_key(cfg, rec.name, rec.seq, &mut sc.tmp, &mut sc.rc));
            Ok(())
        })?;
    }
    Ok(HashedChunk {
        id: chunk.id,
        chunk,
        hashes,
        spans,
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

    let mut seen: U128Set = U128Set::default();
    let mut dup_groups: FxHashMap<u128, Vec<Vec<u8>>> = FxHashMap::default();
    let mut dup_count: u64 = 0;

    let mut out_buf = Vec::with_capacity(1024 * 1024);
    let mut dup_buf = Vec::with_capacity(128 * 1024);
    let mut scratch = Vec::new();
    let fast_emit_fastq = !track_dup_ids;

    let mut emit_hashed = |hc: &HashedChunk| -> Result<(), String> {
        out_buf.clear();
        dup_buf.clear();
        if fast_emit_fastq && hc.chunk.format == Format::Fastq && !hc.spans.is_empty() {
            let data = hc.chunk.data.as_slice();
            for (&key, &(s, e)) in hc.hashes.iter().zip(hc.spans.iter()) {
                let slice = &data[s as usize..e as usize];
                if seen.insert(key) {
                    out_buf.extend_from_slice(slice);
                } else {
                    dup_count += 1;
                    if dup_out.is_some() {
                        dup_buf.extend_from_slice(slice);
                    }
                }
            }
        } else {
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
        }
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
        let mut hashes = Vec::with_capacity(8192);
        let mut spans = Vec::with_capacity(8192);
        let mut h_sc = HashScratch::new();
        for path in &files {
            if let Some((map, format, ranges)) = open_mmap_chunks(path, DEFAULT_CHUNK_BYTES)? {
                for (id, (s, e)) in ranges.into_iter().enumerate() {
                    let chunk = RawChunk {
                        id: id as u64,
                        format,
                        data: ChunkData::Mmap {
                            map: map.clone(),
                            start: s,
                            end: e,
                        },
                    };
                    let hc = hash_chunk(&cfg, chunk, hashes, spans, &mut h_sc, fast_emit_fastq)?;
                    emit_hashed(&hc)?;
                    hashes = hc.hashes;
                    spans = hc.spans;
                }
                continue;
            }
            let reader = open_input(path)?;
            let mut cr = FastxChunkReader::new(reader);
            let mut raw_buf = Vec::with_capacity(1024 * 1024);
            while let Some(chunk) = cr.next_chunk_reuse(raw_buf)? {
                let hc = hash_chunk(&cfg, chunk, hashes, spans, &mut h_sc, fast_emit_fastq)?;
                emit_hashed(&hc)?;
                raw_buf = hc.chunk.data.into_owned_vec().unwrap_or_else(|| Vec::with_capacity(1024 * 1024));
                hashes = hc.hashes;
                spans = hc.spans;
            }
        }
    } else {
        let cap = (threads + 2).max(4);
        let (tx_work, rx_work) = bounded::<crate::fastx::RawChunk>(cap);
        let (tx_out, rx_out) = bounded::<HashedChunk>(cap);
        let (tx_raw_free, rx_raw_free) = bounded::<Vec<u8>>(cap + threads + 2);
        let (tx_meta_free, rx_meta_free) = bounded::<(Vec<u128>, Vec<(u32, u32)>)>(cap + threads + 2);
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
                    match open_mmap_chunks(path, DEFAULT_CHUNK_BYTES) {
                        Ok(Some((map, format, ranges))) => {
                            for (st, en) in ranges {
                                if cancel_r.load(Ordering::Relaxed) {
                                    break 'files;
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
                                    break 'files;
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
                            break 'files;
                        }
                        let raw_reuse = rx_raw_free
                            .try_recv()
                            .unwrap_or_else(|_| Vec::with_capacity(1024 * 1024));
                        match cr.next_chunk_reuse(raw_reuse) {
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
                let rx_mf = rx_meta_free.clone();
                let cancel_w = &cancel;
                let set_err_w = &set_err;
                let cfg_ref = &cfg;
                s.spawn(move || {
                    let mut h_sc = HashScratch::new();
                    while let Ok(chunk) = rx_w.recv() {
                        if cancel_w.load(Ordering::Relaxed) {
                            break;
                        }
                        let (h_reuse, s_reuse) = rx_mf
                            .try_recv()
                            .unwrap_or_else(|_| (Vec::with_capacity(8192), Vec::with_capacity(8192)));
                        match hash_chunk(cfg_ref, chunk, h_reuse, s_reuse, &mut h_sc, fast_emit_fastq) {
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
            drop(rx_meta_free);

            let mut next_id = 0u64;
            let mut pending: BTreeMap<u64, HashedChunk> = BTreeMap::new();
            while let Ok(hc) = rx_out.recv() {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                if hc.id == next_id {
                    if let Err(e) = emit_hashed(&hc) {
                        set_err(e);
                        break;
                    }
                    if let Some(v) = hc.chunk.data.into_owned_vec() {
                        let _ = tx_raw_free.try_send(v);
                    }
                    let _ = tx_meta_free.try_send((hc.hashes, hc.spans));
                    next_id += 1;
                    while let Some(item) = pending.remove(&next_id) {
                        if let Err(e) = emit_hashed(&item) {
                            set_err(e);
                            break;
                        }
                        if let Some(v) = item.chunk.data.into_owned_vec() {
                            let _ = tx_raw_free.try_send(v);
                        }
                        let _ = tx_meta_free.try_send((item.hashes, item.spans));
                        next_id += 1;
                    }
                } else {
                    pending.insert(hc.id, hc);
                }
            }
            drop(rx_out);
            drop(tx_raw_free);
            drop(tx_meta_free);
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
