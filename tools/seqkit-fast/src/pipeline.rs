use crate::fastx::{FastxChunkReader, RawChunk};
use crate::io::{compress_gzip_member, is_gzip_path, open_input, OutputWriter};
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
    let gz_out = out_path != "-" && is_gzip_path(out_path);
    let mut raw_out = OutputWriter::create_raw(out_path)?;

    if threads <= 1 {
        let mut out_buf = Vec::with_capacity(512 * 1024);
        let mut wrote_any = false;
        for path in files {
            let reader = open_input(path)?;
            let mut cr = FastxChunkReader::new(reader);
            while let Some(chunk) = cr.next_chunk()? {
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
        }
        if gz_out && !wrote_any {
            let gz = compress_gzip_member(&[], compress_level)?;
            raw_out.write_all(&gz).map_err(|e| format!("write error: {}", e))?;
        }
        raw_out.flush().map_err(|e| format!("flush error: {}", e))?;
        return Ok(());
    }

    let cap = (threads + 2).max(4);
    let cancel = AtomicBool::new(false);
    let first_err: Mutex<Option<String>> = Mutex::new(None);
    let (tx_work, rx_work) = bounded::<RawChunk>(cap);
    let (tx_out, rx_out) = bounded::<(u64, Vec<u8>)>(cap);
    let mut wrote_any = false;

    std::thread::scope(|s| {
        // Reader thread owns tx_work; dropping tx_work on return/error unconditionally closes it.
        let cancel_r = &cancel;
        let err_r = &first_err;
        s.spawn(move || {
            let _tx = tx_work;
            let mut global_id: u64 = 0;
            'files: for path in files {
                if cancel_r.load(Ordering::Relaxed) {
                    break;
                }
                let reader = match open_input(path) {
                    Ok(r) => r,
                    Err(e) => {
                        set_err(cancel_r, err_r, e);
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
                            chunk.id = global_id;
                            global_id += 1;
                            if _tx.send(chunk).is_err() {
                                break 'files;
                            }
                        }
                        Ok(None) => break,
                        Err(e) => {
                            set_err(cancel_r, err_r, e);
                            break 'files;
                        }
                    }
                }
            }
            // _tx dropped here unconditionally
        });

        // Worker threads own clones of rx_work and tx_out; originals dropped immediately after spawn.
        for _ in 0..threads {
            let rx_w = rx_work.clone();
            let tx_o = tx_out.clone();
            let cancel_w = &cancel;
            let err_w = &first_err;
            let proc_ref = &process_chunk;
            s.spawn(move || {
                let mut scratch_out = Vec::with_capacity(512 * 1024);
                while let Ok(chunk) = rx_w.recv() {
                    if cancel_w.load(Ordering::Relaxed) {
                        break;
                    }
                    scratch_out.clear();
                    if let Err(e) = proc_ref(state, &chunk, &mut scratch_out) {
                        set_err(cancel_w, err_w, e);
                        break;
                    }
                    let payload = if gz_out && !scratch_out.is_empty() {
                        match compress_gzip_member(&scratch_out, compress_level) {
                            Ok(gz) => gz,
                            Err(e) => {
                                set_err(cancel_w, err_w, e);
                                break;
                            }
                        }
                    } else {
                        std::mem::replace(&mut scratch_out, Vec::with_capacity(512 * 1024))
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

        // Writer runs on caller thread inside scope, owns rx_out.
        let mut next_id: u64 = 0;
        let mut pending: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
        while let Ok((id, payload)) = rx_out.recv() {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            if id == next_id {
                if !payload.is_empty() {
                    if let Err(e) = raw_out.write_all(&payload) {
                        set_err(&cancel, &first_err, format!("write error: {}", e));
                        break;
                    }
                    wrote_any = true;
                }
                next_id += 1;
                while let Some(buf) = pending.remove(&next_id) {
                    if !buf.is_empty() {
                        if let Err(e) = raw_out.write_all(&buf) {
                            set_err(&cancel, &first_err, format!("write error: {}", e));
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
        // Drop rx_out explicitly BEFORE scope joins workers, unblocking any blocked tx_out.send()
        drop(rx_out);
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
