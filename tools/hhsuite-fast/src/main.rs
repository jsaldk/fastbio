extern "C" {
    fn _exit(status: i32) -> !;
}

fn main() {
    std::panic::set_hook(Box::new(|info| {
        use std::io::Write;
        let msg = if let Some(s) = info.payload().downcast_ref::<&str>() {
            *s
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.as_str()
        } else {
            "internal error"
        };
        let _ = writeln!(std::io::stderr(), "Error: {msg}");
        let _ = std::io::stderr().flush();
        unsafe { _exit(1) }
    }));
    let rc = hhsuite_fast::search::cli_main();
    // All outputs are written and closed by now. Leave without libc exit handlers: they would
    // tear down the CUDA context and unmap the database (100-200 ms of pure overhead).
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    unsafe { _exit(rc) }
}
