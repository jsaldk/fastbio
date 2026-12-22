//! Persistent thread pool (no external crates). Idle workers block on a condition variable
//! (only a short bounded spin), so oversubscribed runs (e.g. `taskset -c 0 ... -T 8`) never
//! livelock.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

type Job = *const (dyn Fn(usize) + Sync);

struct Shared {
    state: Mutex<State>,
    start: Condvar,
    done: Condvar,
}

struct State {
    job: Option<SendJob>,
    gen: u64,
    pending: usize,
    nthreads: usize,
}

#[derive(Clone, Copy)]
struct SendJob(Job);
unsafe impl Send for SendJob {}

pub struct Pool {
    shared: Arc<Shared>,
    nthreads: usize,
    lock: Mutex<()>,
}

static POOL: OnceLock<Pool> = OnceLock::new();

/// Initialise the global pool with `n` threads in total (including the caller).
pub fn init(n: usize) {
    let _ = POOL.get_or_init(|| Pool::new(n.max(1)));
}

pub fn pool() -> &'static Pool {
    POOL.get_or_init(|| Pool::new(1))
}

impl Pool {
    fn new(n: usize) -> Pool {
        let shared = Arc::new(Shared {
            state: Mutex::new(State { job: None, gen: 0, pending: 0, nthreads: n }),
            start: Condvar::new(),
            done: Condvar::new(),
        });
        for tid in 1..n {
            let sh = shared.clone();
            std::thread::Builder::new()
                .name(format!("cdhit-fast-{}", tid))
                .stack_size(16 << 20)
                .spawn(move || worker(sh, tid))
                .expect("spawn worker");
        }
        Pool { shared, nthreads: n, lock: Mutex::new(()) }
    }

    pub fn threads(&self) -> usize {
        self.nthreads
    }

    /// Run `f(tid)` once on every pool thread (tid 0 = caller) and wait for all.
    pub fn broadcast(&self, use_threads: usize, f: &(dyn Fn(usize) + Sync)) {
        let nt = use_threads.clamp(1, self.nthreads);
        if nt == 1 {
            f(0);
            return;
        }
        let _g = self.lock.lock().unwrap();
        let job: Job = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(f) };
        {
            let mut st = self.shared.state.lock().unwrap();
            st.job = Some(SendJob(job));
            st.gen += 1;
            st.pending = nt - 1;
            st.nthreads = nt;
            self.shared.start.notify_all();
        }
        f(0);
        let mut st = self.shared.state.lock().unwrap();
        while st.pending > 0 {
            st = self.shared.done.wait(st).unwrap();
        }
        st.job = None;
    }
}

fn worker(sh: Arc<Shared>, tid: usize) {
    let mut seen = 0u64;
    loop {
        let job = {
            let mut st = sh.state.lock().unwrap();
            loop {
                if st.gen != seen {
                    seen = st.gen;
                    if tid < st.nthreads {
                        break st.job;
                    }
                    continue;
                }
                st = sh.start.wait(st).unwrap();
            }
        };
        if let Some(j) = job {
            let f: &(dyn Fn(usize) + Sync) = unsafe { &*j.0 };
            f(tid);
        }
        let mut st = sh.state.lock().unwrap();
        st.pending -= 1;
        if st.pending == 0 {
            sh.done.notify_one();
        }
    }
}

struct SendPtr<T>(*mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    #[inline(always)]
    fn get(&self) -> *mut T {
        self.0
    }
}

/// Run `f(worker, item_index)` for all `n` items with dynamic chunked scheduling on the
/// global pool; `workers[tid]` is the per-thread scratch. Returns results in item order.
pub fn par_map<W: Send, T: Send, F>(workers: &mut [W], n: usize, chunk: usize, f: F) -> Vec<T>
where
    F: Fn(&mut W, usize) -> T + Sync,
{
    let nt = workers.len().max(1).min(n.max(1)).min(pool().threads());
    if nt <= 1 || n <= 1 {
        let w = &mut workers[0];
        return (0..n).map(|i| f(w, i)).collect();
    }
    let mut out: Vec<Option<T>> = (0..n).map(|_| None).collect();
    let outp = SendPtr(out.as_mut_ptr());
    let wp = SendPtr(workers.as_mut_ptr());
    let next = AtomicUsize::new(0);
    let chunk = chunk.max(1);
    let body = |tid: usize| {
        let w = unsafe { &mut *wp.get().add(tid) };
        loop {
            let a = next.fetch_add(chunk, Ordering::Relaxed);
            if a >= n {
                break;
            }
            let b = (a + chunk).min(n);
            for i in a..b {
                let r = f(w, i);
                unsafe { *outp.get().add(i) = Some(r) };
            }
        }
    };
    pool().broadcast(nt, &body);
    out.into_iter().map(|x| x.unwrap()).collect()
}

/// Run `f(tid)` on `nt` threads of the global pool.
pub fn par_threads(nt: usize, f: &(dyn Fn(usize) + Sync)) {
    pool().broadcast(nt, f);
}
