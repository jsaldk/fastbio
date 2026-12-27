#[link(name = "launch")]
extern "C" {
    fn blood_last_trap_code() -> i32;
    fn fb_inventory(rows: *const u8, nr: usize, exe: *const u8, ne: usize,
        root: *const u8, nd: usize, paths: *const u8, np: usize,
        out: *mut u8, n: usize) -> u64;
}

// Benchmark bridge only. Fixtures use UTF-8 paths, a nonempty PATH.
fn blood_listing(show_all: bool) -> Vec<u8> {
    use std::fmt::Write;
    let mut rows = String::new();
    for t in catalog(show_all) {
        writeln!(rows, "{}\t{}\t{}", t.bin, t.dir, t.cuda_so).unwrap();
    }
    let exe = env::current_exe().unwrap();
    let dir = exe.parent().unwrap().to_str().unwrap();
    let root = find_repo_root().unwrap_or_default();
    let repo = root.to_str().unwrap();
    let paths = env::var("PATH").unwrap();
    let mut out = vec![255; catalog(show_all).count()];
    // Immutable inputs and disjoint writable output remain live during the call.
    unsafe {
        let n = fb_inventory(rows.as_ptr(), rows.len(), dir.as_ptr(), dir.len(),
            repo.as_ptr(), repo.len(), paths.as_ptr(), paths.len(),
            out.as_mut_ptr(), out.len());
        assert_eq!(blood_last_trap_code(), 0);
        assert_eq!(n as usize, out.len());
    }
    assert!(out.iter().all(|&s| s <= 2));
    out
}
