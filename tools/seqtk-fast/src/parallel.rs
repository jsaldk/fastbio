#![allow(dead_code)]

use crate::fastx::{verify_fastq_boundary, ChunkedStreamReader, PlainFile};
use memchr::memchr;
use std::collections::{BTreeMap, VecDeque};
use std::io;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/* Deadlock-free bounded MPMC queue with unconditional close() support */
struct QueueState<T> {
    buf: VecDeque<T>,
    closed: bool,
}

pub struct BoundedQueue<T> {
    cap: usize,
    state: Mutex<QueueState<T>>,
    not_empty: Condvar,
    not_full: Condvar,
}

impl<T> BoundedQueue<T> {
    pub fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            state: Mutex::new(QueueState {
                buf: VecDeque::with_capacity(cap.max(1)),
                closed: false,
            }),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
        }
    }

    pub fn push(&self, item: T) -> Result<(), T> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while st.buf.len() >= self.cap && !st.closed {
            st = self.not_full.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        if st.closed {
            return Err(item);
        }
        st.buf.push_back(item);
        self.not_empty.notify_one();
        Ok(())
    }

    pub fn pop(&self) -> Option<T> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while st.buf.is_empty() && !st.closed {
            st = self.not_empty.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        let item = st.buf.pop_front();
        if item.is_some() {
            self.not_full.notify_one();
        }
        item
    }

    pub fn close(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.closed = true;
        self.not_empty.notify_all();
        self.not_full.notify_all();
    }
}

pub struct CloseGuard<'a, T>(&'a BoundedQueue<T>);

impl<'a, T> CloseGuard<'a, T> {
    pub fn new(q: &'a BoundedQueue<T>) -> Self {
        Self(q)
    }
}

impl<'a, T> Drop for CloseGuard<'a, T> {
    fn drop(&mut self) {
        self.0.close();
    }
}

pub fn resolve_threads(requested: usize, data_len_hint: Option<u64>) -> usize {
    if requested == 1 {
        return 1;
    }
    let max_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let target = if requested == 0 {
        if let Some(len) = data_len_hint {
            if len < 2 * 1024 * 1024 {
                return 1;
            }
        }
        max_cores.min(16)
    } else {
        requested
    };
    // Keep room for the ordering thread and, on streams, the input reader.
    // Bound a user request before it sizes work queues or thread vectors.
    let target = target.min(if data_len_hint.is_some() { 23 } else { 22 });
    if let Some(len) = data_len_hint {
        let max_useful = ((len / (256 * 1024)) as usize).max(1);
        target.min(max_useful).max(1)
    } else {
        target.max(1)
    }
}

/* Split an uncompressed regular file into record-aligned byte ranges using tiny 32 KB pread probes.
 * Zero mmap page faults and ~32 KB RAM overhead regardless of file size! */
pub fn split_plain_fastx(pf: &PlainFile, target_chunk: u64) -> io::Result<Option<Vec<(u64, u64)>>> {
    let file_len = pf.len();
    if file_len == 0 {
        return Ok(Some(Vec::new()));
    }

    let mut head = [0u8; 4096];
    let n = pf.read_at(&mut head, 0)?;
    let first = match head[..n].iter().copied().find(|&b| b == b'>' || b == b'@') {
        Some(c) => c,
        None => return Ok(None),
    };
    let is_fastq = first == b'@';

    let chunk = target_chunk.max(512 * 1024);
    let mut ranges = Vec::new();
    let mut start = 0u64;
    let mut probe = vec![0u8; 64 * 1024];

    while start < file_len {
        let cut = start.saturating_add(chunk);
        if cut >= file_len {
            ranges.push((start, file_len));
            break;
        }

        if !is_fastq {
            // FASTA: scan forward in 64 KB pread windows for '\n>'
            let mut search = cut;
            let mut found = None;
            while search < file_len {
                let rstart = search.saturating_sub(1);
                let to_read = (probe.len() as u64).min(file_len - rstart) as usize;
                let got = pf.read_at(&mut probe[..to_read], rstart)?;
                if got == 0 {
                    break;
                }
                let slice = &probe[..got];
                let mut p = if search > rstart { 1 } else { 0 };
                while p < slice.len() {
                    if let Some(rel) = memchr(b'>', &slice[p..]) {
                        let idx = p + rel;
                        if idx > 0 && slice[idx - 1] == b'\n' {
                            found = Some(rstart + idx as u64);
                            break;
                        }
                        p = idx + 1;
                    } else {
                        break;
                    }
                }
                if found.is_some() {
                    break;
                }
                search = rstart + got as u64;
            }
            match found {
                Some(idx) => {
                    ranges.push((start, idx));
                    start = idx;
                }
                None => {
                    ranges.push((start, file_len));
                    break;
                }
            }
        } else {
            // FASTQ: probe up to 64 KB window at cut for '\n@' starting 2 valid 4-line records
            let rstart = cut.saturating_sub(1);
            let to_read = (probe.len() as u64).min(file_len - rstart) as usize;
            let got = pf.read_at(&mut probe[..to_read], rstart)?;
            let slice = &probe[..got];
            let mut p = if cut > rstart { 1 } else { 0 };
            let mut found = None;
            while p < slice.len() {
                if let Some(rel) = memchr(b'@', &slice[p..]) {
                    let idx = p + rel;
                    if idx > 0 && slice[idx - 1] == b'\n' && verify_fastq_boundary(slice, idx) {
                        found = Some(rstart + idx as u64);
                        break;
                    }
                    p = idx + 1;
                } else {
                    break;
                }
            }
            match found {
                Some(idx) => {
                    ranges.push((start, idx));
                    start = idx;
                }
                None => {
                    if file_len - cut <= probe.len() as u64 {
                        ranges.push((start, file_len));
                        break;
                    }
                    return Ok(None);
                }
            }
        }
    }
    Ok(Some(ranges))
}

/* Parallel ordered execution over plain file slices via thread-safe pread().
 * Each worker holds one reusable Vec<u8> input buffer (low RSS, zero mmap faults!). */
pub fn run_parallel_plain_ordered<F, W>(
    pf: &PlainFile,
    slices: &[(u64, u64)],
    threads: usize,
    process: F,
    mut write_out: W,
) -> io::Result<()>
where
    F: Fn(&[u8]) -> io::Result<Vec<u8>> + Sync,
    W: FnMut(&[u8]) -> io::Result<()>,
{
    if slices.is_empty() {
        return Ok(());
    }
    let n_workers = threads.min(slices.len()).max(1);
    if n_workers == 1 {
        let mut buf = Vec::new();
        for &(s, e) in slices {
            pf.read_exact_at_vec(s, (e - s) as usize, &mut buf)?;
            let out = process(&buf)?;
            if !out.is_empty() {
                write_out(&out)?;
            }
        }
        return Ok(());
    }

    let next_slice = AtomicUsize::new(0);
    let active_workers = AtomicUsize::new(n_workers);
    let abort = Arc::new(AtomicBool::new(false));
    let res_q: BoundedQueue<(usize, io::Result<Vec<u8>>)> = BoundedQueue::new(n_workers + 4);

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let next_slice_ref = &next_slice;
            let active_ref = &active_workers;
            let abort_ref = Arc::clone(&abort);
            let res_q_ref = &res_q;
            let proc_ref = &process;
            handles.push(scope.spawn(move || {
                struct WorkerDrop<'a, T> {
                    active: &'a AtomicUsize,
                    q: &'a BoundedQueue<T>,
                }
                impl<'a, T> Drop for WorkerDrop<'a, T> {
                    fn drop(&mut self) {
                        if self.active.fetch_sub(1, Ordering::AcqRel) == 1 {
                            self.q.close();
                        }
                    }
                }
                let _guard = WorkerDrop {
                    active: active_ref,
                    q: res_q_ref,
                };

                let mut in_buf = Vec::new();
                loop {
                    if abort_ref.load(Ordering::Acquire) {
                        break;
                    }
                    let idx = next_slice_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= slices.len() {
                        break;
                    }
                    let (s, e) = slices[idx];
                    let r = match pf.read_exact_at_vec(s, (e - s) as usize, &mut in_buf) {
                        Ok(()) => proc_ref(&in_buf),
                        Err(err) => Err(err),
                    };
                    let is_err = r.is_err();
                    if res_q_ref.push((idx, r)).is_err() {
                        break;
                    }
                    if is_err {
                        abort_ref.store(true, Ordering::Release);
                        break;
                    }
                }
            }));
        }

        let mut pending: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
        let mut expected = 0usize;
        let mut first_err: Option<io::Error> = None;

        while let Some((idx, res)) = res_q.pop() {
            match res {
                Ok(buf) => {
                    pending.insert(idx, buf);
                    while let Some(buf) = pending.remove(&expected) {
                        if !buf.is_empty() {
                            if let Err(e) = write_out(&buf) {
                                first_err = Some(e);
                                abort.store(true, Ordering::Release);
                                res_q.close();
                                break;
                            }
                        }
                        expected += 1;
                    }
                    if first_err.is_some() {
                        break;
                    }
                }
                Err(e) => {
                    first_err = Some(e);
                    abort.store(true, Ordering::Release);
                    res_q.close();
                    break;
                }
            }
        }

        res_q.close();
        for h in handles {
            let _ = h.join();
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    })
}

/* Parallel ordered execution over streaming (.gz / stdin) chunks. */
pub fn run_parallel_stream_ordered<F, W>(
    mut reader: ChunkedStreamReader,
    threads: usize,
    chunk_bytes: usize,
    process: F,
    mut write_out: W,
) -> io::Result<()>
where
    F: Fn(&[u8]) -> io::Result<Vec<u8>> + Sync,
    W: FnMut(&[u8]) -> io::Result<()>,
{
    let n_workers = threads.max(1);
    if n_workers == 1 {
        while let Some(chunk) = reader.next_chunk(chunk_bytes)? {
            let out = process(&chunk)?;
            if !out.is_empty() {
                write_out(&out)?;
            }
        }
        return Ok(());
    }

    let work_q: BoundedQueue<(usize, Vec<u8>)> = BoundedQueue::new(n_workers + 4);
    let res_q: BoundedQueue<(usize, io::Result<Vec<u8>>)> = BoundedQueue::new(n_workers + 4);
    let abort = Arc::new(AtomicBool::new(false));
    let active_workers = AtomicUsize::new(n_workers);
    let reader_err: Mutex<Option<io::Error>> = Mutex::new(None);

    std::thread::scope(|scope| {
        let work_q_prod = &work_q;
        let abort_prod = Arc::clone(&abort);
        let reader_err_ref = &reader_err;
        let prod_handle = scope.spawn(move || {
            let _close_work = CloseGuard::new(work_q_prod);
            let mut id = 0usize;
            loop {
                if abort_prod.load(Ordering::Acquire) {
                    break;
                }
                match reader.next_chunk(chunk_bytes) {
                    Ok(Some(chunk)) => {
                        if work_q_prod.push((id, chunk)).is_err() {
                            break;
                        }
                        id += 1;
                    }
                    Ok(None) => break,
                    Err(e) => {
                        *reader_err_ref.lock().unwrap_or_else(|x| x.into_inner()) = Some(e);
                        abort_prod.store(true, Ordering::Release);
                        break;
                    }
                }
            }
        });

        let mut worker_handles = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let work_q_w = &work_q;
            let res_q_w = &res_q;
            let abort_w = Arc::clone(&abort);
            let active_w = &active_workers;
            let proc_w = &process;
            worker_handles.push(scope.spawn(move || {
                struct WorkerDrop<'a, T> {
                    active: &'a AtomicUsize,
                    q: &'a BoundedQueue<T>,
                }
                impl<'a, T> Drop for WorkerDrop<'a, T> {
                    fn drop(&mut self) {
                        if self.active.fetch_sub(1, Ordering::AcqRel) == 1 {
                            self.q.close();
                        }
                    }
                }
                let _guard = WorkerDrop {
                    active: active_w,
                    q: res_q_w,
                };

                while let Some((id, chunk)) = work_q_w.pop() {
                    if abort_w.load(Ordering::Acquire) {
                        break;
                    }
                    let res = proc_w(&chunk);
                    let is_err = res.is_err();
                    if res_q_w.push((id, res)).is_err() {
                        break;
                    }
                    if is_err {
                        abort_w.store(true, Ordering::Release);
                        work_q_w.close();
                        break;
                    }
                }
            }));
        }

        let mut pending: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
        let mut expected = 0usize;
        let mut first_err: Option<io::Error> = None;

        while let Some((id, res)) = res_q.pop() {
            match res {
                Ok(buf) => {
                    pending.insert(id, buf);
                    while let Some(buf) = pending.remove(&expected) {
                        if !buf.is_empty() {
                            if let Err(e) = write_out(&buf) {
                                first_err = Some(e);
                                abort.store(true, Ordering::Release);
                                work_q.close();
                                res_q.close();
                                break;
                            }
                        }
                        expected += 1;
                    }
                    if first_err.is_some() {
                        break;
                    }
                }
                Err(e) => {
                    first_err = Some(e);
                    abort.store(true, Ordering::Release);
                    work_q.close();
                    res_q.close();
                    break;
                }
            }
        }

        work_q.close();
        res_q.close();
        let _ = prod_handle.join();
        for h in worker_handles {
            let _ = h.join();
        }

        if let Some(e) = first_err {
            return Err(e);
        }
        if let Some(e) = reader_err.lock().unwrap_or_else(|x| x.into_inner()).take() {
            return Err(e);
        }
        Ok(())
    })
}

#[cfg(test)]
mod worker_tests {
    use super::resolve_threads;

    #[test]
    fn oversized_requests_cannot_size_unbounded_queues() {
        assert_eq!(resolve_threads(usize::MAX, None), 22);
        assert_eq!(resolve_threads(usize::MAX, Some(1 << 30)), 23);
        assert_eq!(resolve_threads(usize::MAX, Some(12)), 1);
        assert_eq!(resolve_threads(1, None), 1);
    }
}
