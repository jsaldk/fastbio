extern "C" {
    fn signal(signum: i32, handler: usize) -> usize;
    fn mallopt(param: i32, value: i32) -> i32;
}

fn main() {
    /* Like the C program: a closed stdout/stderr pipe ends the process with SIGPIPE
       (Rust ignores SIGPIPE by default, which turns the write error into a panic). */
    const SIGPIPE: i32 = 13;
    const SIG_DFL: usize = 0;
    // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
    unsafe { signal(SIGPIPE, SIG_DFL) };
    /* One malloc arena: profiles are allocated on worker threads and freed on others,
       and per-thread arenas then hold ~40% extra peak memory (same speed measured). */
    const M_ARENA_MAX: i32 = -8;
    if std::env::var_os("MALLOC_ARENA_MAX").is_none() {
        // SAFETY: FFI/SIMD/slice invariant upheld by validated caller dimensions and alignment.
        unsafe { mallopt(M_ARENA_MAX, 1) };
    }
    let args: Vec<String> = std::env::args().collect();
    fasttree_fast::prof::start_if_requested();
    let rc = fasttree_fast::cli::main_entry(args);
    fasttree_fast::prof::finish();
    std::process::exit(rc);
}
