use crate::fastx::{open_mmap_chunks, ChunkData, FastxChunkReader, RawChunk, DEFAULT_CHUNK_BYTES};
use crate::io::{compress_gzip_member, is_gzip_path, open_input_with_threads, OutputWriter};
use crossbeam_channel::bounded;
use std::collections::BTreeMap;
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

fn set_err(cancel: &AtomicBool, first_err: &Mutex<Option<String>>, msg: String) {
    {
        let mut guard = first_err.lock().unwrap();
        if guard.is_none() {
            *guard = Some(msg);
        }
    }
    cancel.store(true, Ordering::SeqCst);
}

/// Deadlock-free deterministic parallel chunk pipeline across one or more input files.
/// Guarantees unconditional channel closure on any error and deterministic ordered output
/// (-j 1 == -j N, including parallel multi-member .gz output).
pub fn run_parallel_files<S, F>(
    files: &[String],
    threads: usize,
    out_path: &str,
    compress_level: i32,
    state: &S,
    process_chunk: F,
) -> Result<(), String>
where
    S: Sync,
    F: Fn(&S, &RawChunk, &mut Vec<u8>) -> Result<(), String> + Sync,
{
    run_parallel_files_with_header(files, threads, out_path, compress_level, None, state, process_chunk)
}

pub fn run_parallel_files_with_header<S, F>(
    files: &[String],
    threads: usize,
    out_path: &str,
    compress_level: i32,
    header: Option<&[u8]>,
    state: &S,
    process_chunk: F,
) -> Result<(), String>
where
    S: Sync,
    F: Fn(&S, &RawChunk, &mut Vec<u8>) -> Result<(), String> + Sync,
{
    let gz_out = out_path != "-" && is_gzip_path(out_path);
    let mut raw_out: Box<dyn Write + Send> = if gz_out {
        Box::new(OutputWriter::create_raw(out_path)?)
    } else {
        OutputWriter::create_direct(out_path)?
    };
    let mut wrote_any = false;

    if let Some(hdr) = header {
        if gz_out {
            let gz = compress_gzip_member(hdr, compress_level)?;
            raw_out.write_all(&gz).map_err(|e| format!("write error: {}", e))?;
        } else {
            raw_out.write_all(hdr).map_err(|e| format!("write error: {}", e))?;
        }
        wrote_any = true;
    }

    if threads <= 1 {
        let mut out_buf = Vec::with_capacity(1024 * 1024);
        let mut raw_buf = Vec::with_capacity(1024 * 1024);
        for path in files {
            if let Some((map, format, ranges)) = open_mmap_chunks(path, DEFAULT_CHUNK_BYTES)? {
                for (id, (start, end)) in ranges.into_iter().enumerate() {
                    let chunk = RawChunk {
                        id: id as u64,
                        format,
                        data: ChunkData::Mmap {
                            map: map.clone(),
                            start,
                            end,
                        },
                    };
                    out_buf.clear();
                    process_chunk(state, &chunk, &mut out_buf)?;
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
                continue;
            }
            let reader = open_input_with_threads(path, 1)?;
            let mut cr = FastxChunkReader::new(reader);
            while let Some(chunk) = cr.next_chunk_reuse(raw_buf)? {
                out_buf.clear();
                process_chunk(state, &chunk, &mut out_buf)?;
                raw_buf = chunk.data.into_owned_vec().unwrap_or_else(|| Vec::with_capacity(1024 * 1024));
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
            raw_buf = Vec::with_capacity(1024 * 1024);
        }
        if gz_out && !wrote_any {
            let gz = compress_gzip_member(&[], compress_level)?;
            raw_out.write_all(&gz).map_err(|e| format!("write error: {}", e))?;
        }
        raw_out.flush().map_err(|e| format!("flush error: {}", e))?;
        return Ok(());
    }

    let cap = threads.clamp(4, 6);
    let free_cap = cap + 2;
    let max_ahead = (threads * 2).clamp(4, 16) as u64;
    let cancel = AtomicBool::new(false);
    let first_err: Mutex<Option<String>> = Mutex::new(None);
    let win_gate = (Mutex::new(0u64), std::sync::Condvar::new());
    let (tx_work, rx_work) = bounded::<RawChunk>(cap);
    let (tx_raw_free, rx_raw_free) = bounded::<Vec<u8>>(free_cap);
    let (tx_out, rx_out) = bounded::<(u64, Vec<u8>)>(cap);
    let (tx_out_free, rx_out_free) = bounded::<Vec<u8>>(free_cap);

    std::thread::scope(|s| {
        // Reader thread owns tx_work; dropping tx_work on return/error unconditionally closes it.
        // Bounded end-to-end by win_gate so worker skew can never grow the writer's pending map.
        let cancel_r = &cancel;
        let err_r = &first_err;
        let wg_r = &win_gate;
        s.spawn(move || {
            let _tx = tx_work;
            let mut global_id: u64 = 0;
            let wait_window = |gid: u64| -> bool {
                let mut g = wg_r.0.lock().unwrap();
                while gid >= (*g).saturating_add(max_ahead) && !cancel_r.load(Ordering::Acquire) {
                    g = wg_r.1.wait(g).unwrap();
                }
                !cancel_r.load(Ordering::Acquire)
            };
            'files: for path in files {
                if cancel_r.load(Ordering::Acquire) {
                    break;
                }
                match open_mmap_chunks(path, DEFAULT_CHUNK_BYTES) {
                    Ok(Some((map, format, ranges))) => {
                        for (start, end) in ranges {
                            if !wait_window(global_id) {
                                break 'files;
                            }
                            let chunk = RawChunk {
                                id: global_id,
                                format,
                                data: ChunkData::Mmap {
                                    map: map.clone(),
                                    start,
                                    end,
                                },
                            };
                            global_id += 1;
                            if _tx.send(chunk).is_err() {
                                break 'files;
                            }
                        }
                        continue;
                    }
                    Ok(None) => {}
                    Err(e) => {
                        set_err(cancel_r, err_r, e);
                        let _g = wg_r.0.lock().unwrap();
                        wg_r.1.notify_all();
                        break;
                    }
                }
                let reader = match open_input_with_threads(path, threads) {
                    Ok(r) => r,
                    Err(e) => {
                        set_err(cancel_r, err_r, e);
                        let _g = wg_r.0.lock().unwrap();
                        wg_r.1.notify_all();
                        break;
                    }
                };
                let mut cr = FastxChunkReader::new(reader);
                loop {
                    if !wait_window(global_id) {
                        break 'files;
                    }
                    let reuse = rx_raw_free.try_recv().unwrap_or_else(|_| Vec::with_capacity(1024 * 1024));
                    match cr.next_chunk_reuse(reuse) {
                        Ok(Some(mut chunk)) => {
                            chunk.id = global_id;
                            global_id += 1;
                            if _tx.send(chunk).is_err() {
                                break 'files;
                            }
                        }
                        Ok(None) => break,
                        Err(e) => {
                            set_err(cancel_r, err_r, e);
                            let _g = wg_r.0.lock().unwrap();
                            wg_r.1.notify_all();
                            break 'files;
                        }
                    }
                }
            }
            // _tx dropped here unconditionally
        });

        // Worker threads own clones of rx_work, tx_out, tx_raw_free, rx_out_free.
        for _ in 0..threads {
            let rx_w = rx_work.clone();
            let tx_o = tx_out.clone();
            let tx_rf = tx_raw_free.clone();
            let rx_of = rx_out_free.clone();
            let cancel_w = &cancel;
            let err_w = &first_err;
            let wg_w = &win_gate;
            let proc_ref = &process_chunk;
            s.spawn(move || {
                let mut scratch_out = Vec::with_capacity(256 * 1024);
                while let Ok(chunk) = rx_w.recv() {
                    if cancel_w.load(Ordering::Acquire) {
                        if let Some(v) = chunk.data.into_owned_vec() {
                            let _ = tx_rf.try_send(v);
                        }
                        break;
                    }
                    scratch_out.clear();
                    let res = proc_ref(state, &chunk, &mut scratch_out);
                    if let Some(v) = chunk.data.into_owned_vec() {
                        let _ = tx_rf.try_send(v);
                    }
                    if let Err(e) = res {
                        set_err(cancel_w, err_w, e);
                        let _g = wg_w.0.lock().unwrap();
                        wg_w.1.notify_all();
                        break;
                    }
                    let payload = if gz_out && !scratch_out.is_empty() {
                        match compress_gzip_member(&scratch_out, compress_level) {
                            Ok(gz) => gz,
                            Err(e) => {
                                set_err(cancel_w, err_w, e);
                                let _g = wg_w.0.lock().unwrap();
                                wg_w.1.notify_all();
                                break;
                            }
                        }
                    } else {
                        let next_buf = rx_of.try_recv().unwrap_or_else(|_| Vec::with_capacity(1024 * 1024));
                        std::mem::replace(&mut scratch_out, next_buf)
                    };
                    if tx_o.send((chunk.id, payload)).is_err() {
                        break;
                    }
                }
                // rx_w and tx_o dropped here unconditionally
            });
        }
        drop(rx_work);
        drop(tx_out);
        drop(tx_raw_free);

        // Writer runs on caller thread inside scope, owns rx_out.
        let mut next_id: u64 = 0;
        let mut pending: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
        while let Ok((id, payload)) = rx_out.recv() {
            if cancel.load(Ordering::Acquire) {
                break;
            }
            if id == next_id {
                if !payload.is_empty() {
                    if let Err(e) = raw_out.write_all(&payload) {
                        set_err(&cancel, &first_err, format!("write error: {}", e));
                        let _g = win_gate.0.lock().unwrap();
                        win_gate.1.notify_all();
                        break;
                    }
                    wrote_any = true;
                }
                if !gz_out {
                    let _ = tx_out_free.try_send(payload);
                }
                next_id += 1;
                while let Some(buf) = pending.remove(&next_id) {
                    if !buf.is_empty() {
                        if let Err(e) = raw_out.write_all(&buf) {
                            set_err(&cancel, &first_err, format!("write error: {}", e));
                            let _g = win_gate.0.lock().unwrap();
                            win_gate.1.notify_all();
                            break;
                        }
                        wrote_any = true;
                    }
                    if !gz_out {
                        let _ = tx_out_free.try_send(buf);
                    }
                    next_id += 1;
                }
                {
                    let mut g = win_gate.0.lock().unwrap();
                    *g = next_id;
                    win_gate.1.notify_all();
                }
            } else {
                pending.insert(id, payload);
            }
        }
        // Drop rx_out explicitly BEFORE scope joins workers, unblocking any blocked tx_out.send()
        drop(rx_out);
        drop(tx_out_free);
        cancel.store(true, Ordering::Release);
        {
            let _g = win_gate.0.lock().unwrap();
            win_gate.1.notify_all();
        }
    });

    if let Some(err) = first_err.into_inner().unwrap() {
        return Err(err);
    }
    if gz_out && !wrote_any {
        let gz = compress_gzip_member(&[], compress_level)?;
        raw_out.write_all(&gz).map_err(|e| format!("write error: {}", e))?;
    }
    raw_out.flush().map_err(|e| format!("flush error: {}", e))?;
    Ok(())
}
