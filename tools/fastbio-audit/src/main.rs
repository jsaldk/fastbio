mod elf;
mod leak;
mod sha256;

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::Read;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use elf::parse_elf64;
use leak::{LeakScanner, PatternMatcher};
use sha256::Sha256;

const VERSION: &str = "0.1.0";
const READ_BUF_SIZE: usize = 1024 * 1024;
const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;

extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}

struct MmapGuard {
    ptr: *mut c_void,
    len: usize,
}

impl MmapGuard {
    fn new(file: &File, len: usize) -> Option<Self> {
        if len == 0 {
            return None;
        }
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == usize::MAX as *mut c_void || ptr.is_null() {
            None
        } else {
            Some(Self { ptr, len })
        }
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }
}

impl Drop for MmapGuard {
    fn drop(&mut self) {
        unsafe {
            let _ = munmap(self.ptr, self.len);
        }
    }
}

struct Cli {
    json: bool,
    verify_sha256sums: bool,
    allow_cuda: bool,
    pattern: Option<String>,
    targets: Vec<PathBuf>,
}

struct FileReport {
    path: String,
    rel_path: String,
    root_dir: Option<PathBuf>,
    size_bytes: u64,
    sha256: String,
    is_elf64: bool,
    dt_needed: Vec<String>,
    extra_needed: Vec<String>,
    leak_count: usize,
    leak_samples: Vec<String>,
}

struct ShaCheck {
    dir: String,
    sums_file_exists: bool,
    ok: bool,
    mismatched: Vec<String>,
    missing: Vec<String>,
    untracked: Vec<String>,
}

fn print_help() {
    println!(
        "fastbio-audit {VERSION}\n\
         Single-pass SHA-256, ELF64 DT_NEEDED, and ASCII leak auditor.\n\n\
         USAGE:\n\
           fastbio-audit [OPTIONS] <dir_or_file>...\n\n\
         OPTIONS:\n\
           --json                Emit machine-readable JSON report\n\
           --verify-sha256sums   Validate <dir>/SHA256SUMS against computed hashes\n\
           --allow-cuda          Allow CUDA runtime/toolkit DT_NEEDED libraries\n\
           --pattern SPEC        Case-insensitive '|' or ','-separated leak patterns\n\
           -V, --version         Print version and exit\n\
           -h, --help            Print help and exit"
    );
}

fn parse_args() -> Result<Option<Cli>, String> {
    let mut json = false;
    let mut verify_sha256sums = false;
    let mut allow_cuda = false;
    let mut pattern = None;
    let mut targets = Vec::new();

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_help();
                return Ok(None);
            }
            "-V" | "--version" => {
                println!("fastbio-audit {VERSION}");
                return Ok(None);
            }
            "--json" => json = true,
            "--verify-sha256sums" => verify_sha256sums = true,
            "--allow-cuda" => allow_cuda = true,
            "--pattern" => {
                let val = args
                    .next()
                    .ok_or_else(|| "missing value for --pattern".to_string())?;
                pattern = Some(val);
            }
            s if s.starts_with("--pattern=") => {
                pattern = Some(s["--pattern=".len()..].to_string());
            }
            s if s.starts_with('-') && s != "-" => {
                return Err(format!("unknown option: {s}"));
            }
            other => targets.push(PathBuf::from(other)),
        }
    }

    if targets.is_empty() {
        return Err("missing <dir_or_file> target".to_string());
    }

    Ok(Some(Cli {
        json,
        verify_sha256sums,
        allow_cuda,
        pattern,
        targets,
    }))
}

fn collect_files(
    dir: &Path,
    root: &Path,
    out: &mut Vec<(PathBuf, String, PathBuf)>,
    skipped_symlinks: &mut usize,
) -> Result<(), String> {
    let mut entries: Vec<_> = fs::read_dir(dir)
        .map_err(|e| format!("read_dir {}: {e}", dir.display()))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("read_dir entry {}: {e}", dir.display()))?;
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)
            .map_err(|e| format!("stat {}: {e}", path.display()))?;
        let ft = meta.file_type();
        if ft.is_symlink() {
            *skipped_symlinks += 1;
            continue;
        }
        if ft.is_dir() {
            collect_files(&path, root, out, skipped_symlinks)?;
        } else if ft.is_file() {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            out.push((path, rel, root.to_path_buf()));
        }
    }
    Ok(())
}

fn audit_file(
    path: &Path,
    rel_path: String,
    root_dir: Option<PathBuf>,
    matcher: &PatternMatcher,
    allow_cuda: bool,
) -> Result<FileReport, String> {
    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("metadata {}: {e}", path.display()))?;
    let size_bytes = meta.len();

    let mut hasher = Sha256::new();
    let mut scanner = LeakScanner::new(matcher);
    let elf_info;

    if size_bytes == 0 {
        elf_info = parse_elf64(&[], allow_cuda);
    } else if let Ok(map_len) = usize::try_from(size_bytes) {
        if let Some(guard) = MmapGuard::new(&file, map_len) {
            let bytes = guard.as_slice();
            hasher.update(bytes);
            scanner.update(bytes);
            scanner.finish();
            elf_info = parse_elf64(bytes, allow_cuda);
        } else {
            elf_info = audit_file_streaming(file, &mut hasher, &mut scanner, allow_cuda)?;
        }
    } else {
        elf_info = audit_file_streaming(file, &mut hasher, &mut scanner, allow_cuda)?;
    }

    Ok(FileReport {
        path: path.to_string_lossy().into_owned(),
        rel_path,
        root_dir,
        size_bytes,
        sha256: hasher.finalize_hex(),
        is_elf64: elf_info.is_elf64,
        dt_needed: elf_info.dt_needed,
        extra_needed: elf_info.extra_needed,
        leak_count: scanner.count,
        leak_samples: scanner.samples,
    })
}

fn audit_file_streaming(
    mut file: File,
    hasher: &mut Sha256,
    scanner: &mut LeakScanner<'_>,
    allow_cuda: bool,
) -> Result<elf::ElfInfo, String> {
    let mut buf = vec![0u8; READ_BUF_SIZE];
    let mut header = Vec::new();
    let mut first = true;
    loop {
        let n = file.read(&mut buf).map_err(|e| format!("read error: {e}"))?;
        if n == 0 {
            break;
        }
        let chunk = &buf[..n];
        if first {
            let cap = chunk.len().min(65536);
            header.extend_from_slice(&chunk[..cap]);
            first = false;
        }
        hasher.update(chunk);
        scanner.update(chunk);
    }
    scanner.finish();
    Ok(parse_elf64(&header, allow_cuda))
}

fn parse_sha256sums(path: &Path) -> Result<BTreeMap<String, String>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut map = BTreeMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.splitn(2, |c: char| c.is_ascii_whitespace());
        if let (Some(hash), Some(rest)) = (parts.next(), parts.next()) {
            let mut file = rest.trim_start().trim_start_matches('*');
            while let Some(stripped) = file.strip_prefix("./") {
                file = stripped;
            }
            if hash.len() == 64 && !file.is_empty() {
                map.insert(file.to_string(), hash.to_ascii_lowercase());
            }
        }
    }
    Ok(map)
}

fn verify_dir_sums(dir: &Path, reports: &[FileReport]) -> Result<ShaCheck, String> {
    let sums_path = dir.join("SHA256SUMS");
    if !sums_path.is_file() {
        return Ok(ShaCheck {
            dir: dir.to_string_lossy().into_owned(),
            sums_file_exists: false,
            ok: false,
            mismatched: Vec::new(),
            missing: Vec::new(),
            untracked: Vec::new(),
        });
    }

    let expected = parse_sha256sums(&sums_path)?;
    let mut actual = BTreeMap::new();
    for r in reports {
        if r.root_dir.as_deref() == Some(dir) && r.rel_path != "SHA256SUMS" {
            actual.insert(r.rel_path.clone(), r.sha256.clone());
        }
    }

    let mut mismatched = Vec::new();
    let mut missing = Vec::new();
    let mut seen = BTreeSet::new();

    for (rel, exp_hash) in &expected {
        seen.insert(rel.as_str());
        match actual.get(rel) {
            Some(act_hash) if act_hash == exp_hash => {}
            Some(_) => mismatched.push(rel.clone()),
            None => missing.push(rel.clone()),
        }
    }

    let mut untracked = Vec::new();
    for rel in actual.keys() {
        if !seen.contains(rel.as_str()) {
            untracked.push(rel.clone());
        }
    }

    let ok = mismatched.is_empty() && missing.is_empty() && untracked.is_empty();
    Ok(ShaCheck {
        dir: dir.to_string_lossy().into_owned(),
        sums_file_exists: true,
        ok,
        mismatched,
        missing,
        untracked,
    })
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn json_str_list(items: &[String]) -> String {
    let mut out = String::from("[");
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(&json_escape(item));
        out.push('"');
    }
    out.push(']');
    out
}

fn print_json(
    reports: &[FileReport],
    sha_checks: &[ShaCheck],
    skipped_symlinks: usize,
    clean: bool,
) {
    println!("{{");
    println!("  \"version\": \"{VERSION}\",");
    println!("  \"clean\": {clean},");
    println!("  \"skipped_symlinks\": {skipped_symlinks},");
    println!("  \"files\": [");
    for (i, r) in reports.iter().enumerate() {
        let comma = if i + 1 < reports.len() { "," } else { "" };
        println!(
            "    {{\"path\":\"{}\",\"rel_path\":\"{}\",\"size_bytes\":{},\"sha256\":\"{}\",\"is_elf64\":{},\"dt_needed\":{},\"extra_needed\":{},\"leak_count\":{},\"leak_samples\":{}}}{}",
            json_escape(&r.path),
            json_escape(&r.rel_path),
            r.size_bytes,
            r.sha256,
            r.is_elf64,
            json_str_list(&r.dt_needed),
            json_str_list(&r.extra_needed),
            r.leak_count,
            json_str_list(&r.leak_samples),
            comma
        );
    }
    println!("  ],");
    println!("  \"sha256sums\": [");
    for (i, sc) in sha_checks.iter().enumerate() {
        let comma = if i + 1 < sha_checks.len() { "," } else { "" };
        println!(
            "    {{\"dir\":\"{}\",\"exists\":{},\"ok\":{},\"mismatched\":{},\"missing\":{},\"untracked\":{}}}{}",
            json_escape(&sc.dir),
            sc.sums_file_exists,
            sc.ok,
            json_str_list(&sc.mismatched),
            json_str_list(&sc.missing),
            json_str_list(&sc.untracked),
            comma
        );
    }
    println!("  ]");
    println!("}}");
}

fn print_table(
    reports: &[FileReport],
    sha_checks: &[ShaCheck],
    skipped_symlinks: usize,
    clean: bool,
) {
    let total_leaks: usize = reports.iter().map(|r| r.leak_count).sum();
    let total_extra: usize = reports.iter().map(|r| r.extra_needed.len()).sum();

    println!(
        "{:<14} {:<6} {:<6} {:<6} PATH",
        "SHA256", "ELF64", "EXTRA", "LEAKS"
    );
    println!("{}", "-".repeat(78));
    for r in reports {
        let elf_col = if r.is_elf64 { "yes" } else { "no" };
        println!(
            "{:<14} {:<6} {:<6} {:<6} {}",
            &r.sha256[..12],
            elf_col,
            r.extra_needed.len(),
            r.leak_count,
            r.path
        );
        if !r.extra_needed.is_empty() {
            println!("  extra_ldd: {}", r.extra_needed.join(", "));
        }
        if !r.leak_samples.is_empty() {
            for s in &r.leak_samples {
                println!("  leak: {s}");
            }
        }
    }

    if !sha_checks.is_empty() {
        println!();
        for sc in sha_checks {
            if !sc.sums_file_exists {
                println!("SHA256SUMS MISSING  {}", sc.dir);
            } else if sc.ok {
                println!("SHA256SUMS OK       {}", sc.dir);
            } else {
                println!("SHA256SUMS FAIL     {}", sc.dir);
                if !sc.mismatched.is_empty() {
                    println!("  mismatched: {}", sc.mismatched.join(", "));
                }
                if !sc.missing.is_empty() {
                    println!("  missing: {}", sc.missing.join(", "));
                }
                if !sc.untracked.is_empty() {
                    println!("  untracked: {}", sc.untracked.join(", "));
                }
            }
        }
    }

    println!(
        "\nsummary: files={} symlinks_skipped={} extra_ldd={} leaks={} status={}",
        reports.len(),
        skipped_symlinks,
        total_extra,
        total_leaks,
        if clean { "PASS" } else { "FAIL" }
    );
}

fn run() -> Result<ExitCode, String> {
    let cli = match parse_args()? {
        Some(c) => c,
        None => return Ok(ExitCode::SUCCESS),
    };

    let matcher = match &cli.pattern {
        Some(spec) => PatternMatcher::from_spec(spec),
        None => PatternMatcher::default_patterns(),
    };

    let mut files = Vec::new();
    let mut target_dirs = Vec::new();
    let mut skipped_symlinks = 0usize;

    for target in &cli.targets {
        let meta = fs::symlink_metadata(target)
            .map_err(|e| format!("stat {}: {e}", target.display()))?;
        let ft = meta.file_type();
        if ft.is_symlink() {
            skipped_symlinks += 1;
            continue;
        }
        if ft.is_dir() {
            target_dirs.push(target.clone());
            collect_files(target, target, &mut files, &mut skipped_symlinks)?;
        } else if ft.is_file() {
            let rel = target
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| target.to_string_lossy().into_owned());
            files.push((target.clone(), rel, PathBuf::new()));
        }
    }

    let mut reports = Vec::with_capacity(files.len());
    for (path, rel, root) in files {
        let root_opt = if root.as_os_str().is_empty() {
            None
        } else {
            Some(root)
        };
        reports.push(audit_file(&path, rel, root_opt, &matcher, cli.allow_cuda)?);
    }

    let mut sha_checks = Vec::new();
    if cli.verify_sha256sums {
        for dir in &target_dirs {
            sha_checks.push(verify_dir_sums(dir, &reports)?);
        }
    }

    let leaks_ok = reports.iter().all(|r| r.leak_count == 0);
    let ldd_ok = reports.iter().all(|r| r.extra_needed.is_empty());
    let sums_ok = sha_checks.iter().all(|s| s.ok);
    let clean = leaks_ok && ldd_ok && sums_ok;

    if cli.json {
        print_json(&reports, &sha_checks, skipped_symlinks, clean);
    } else {
        print_table(&reports, &sha_checks, skipped_symlinks, clean);
    }

    Ok(if clean {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("fastbio-audit: error: {msg}");
            ExitCode::from(2)
        }
    }
}
