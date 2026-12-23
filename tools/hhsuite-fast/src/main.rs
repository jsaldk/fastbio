extern "C" {
    fn _exit(status: i32) -> !;
}

fn main() {
    let rc = hhsuite_fast::search::cli_main();
    // All outputs are written and closed by now. Leave without libc exit handlers: they would
    // tear down the CUDA context and unmap the database (100-200 ms of pure overhead).
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    unsafe { _exit(rc) }
}
