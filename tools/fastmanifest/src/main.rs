mod sha256;

use std::collections::{BTreeMap, HashSet};
use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::UNIX_EPOCH;

use sha256::Sha256;

const VERSION: &str = "0.1.0";
const MAX_THREADS: usize = 32;
const DEFAULT_THREAD_CAP: usize = 8;
const READ_BUF_BYTES: usize = 64 * 1024;
const TSV_HEADER: &str = "size\tmtime_ns\tsha256\trelpath";

#[derive(Clone, Debug, PartialEq, Eq)]
struct Entry {
    relpath: String,
    size: u64,
    mtime_ns: i128,
    sha256: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputFormat {
    Tsv,
    Json,
}

struct DiffReport {
    added: Vec<String>,
    removed: Vec<String>,
    size_changed: Vec<(String, u64, u64)>,
    hash_changed: Vec<(String, String, String)>,
    unchanged: usize,
}

impl DiffReport {
    fn is_clean(&self) -> bool {
        self.added.is_empty()
            && self.removed.is_empty()
            && self.size_changed.is_empty()
            && self.hash_changed.is_empty()
    }
}

fn default_threads() -> usize {
    thread::available_parallelism()
        .map(|n| n.get().min(DEFAULT_THREAD_CAP))
        .unwrap_or(1)
        .clamp(1, MAX_THREADS)
}

fn parse_threads(raw: &str) -> Result<usize, String> {
    let n: usize = raw
        .parse()
        .map_err(|_| format!("invalid --threads value: {raw}"))?;
    if n == 0 || n > MAX_THREADS {
        return Err(format!("--threads must be in 1..={MAX_THREADS}, got {n}"));
    }
    Ok(n)
}

fn print_help() {
    println!(
        "fastmanifest {VERSION}
Deterministic, bounded-concurrency SHA-256 directory manifest tool.

USAGE:
  fastmanifest hash [OPTIONS] <dir>
  fastmanifest diff [OPTIONS] <manifest_or_dir_a> <manifest_or_dir_b>
  fastmanifest verify [OPTIONS] <manifest> <dir>

COMMANDS:
  hash      Walk <dir> and emit sorted size, mtime_ns, sha256, relpath records
  diff      Compare two manifests or directories (added/removed/size/hash)
  verify    Verify <dir> matches all size and SHA-256 entries in <manifest>

OPTIONS:
  --threads N          Worker threads (default min(ncpus, {DEFAULT_THREAD_CAP}), max {MAX_THREADS})
  --format tsv|json    Output format for hash (default: tsv)
  --out FILE           Write hash output to FILE instead of stdout
  --follow-symlinks    Follow symbolic links when walking directories
  -V, --version        Print version and exit
  -h, --help           Print help and exit

EXIT STATUS:
  0  Success (diff identical / verify clean)
  1  Differences found (diff) or mismatch/missing/extra (verify)
  2  CLI or I/O error"
    );
}

fn normalize_relpath(rel: &Path) -> Result<String, String> {
    let mut parts = Vec::new();
    for comp in rel.components() {
        let s = comp
            .as_os_str()
            .to_str()
            .ok_or_else(|| format!("non-UTF-8 path: {}", rel.display()))?;
        parts.push(s);
    }
    Ok(parts.join("/"))
}

fn collect_files(root: &Path, follow_symlinks: bool) -> Result<Vec<(String, PathBuf)>, String> {
    let root_meta = if follow_symlinks {
        fs::metadata(root)
    } else {
        fs::symlink_metadata(root)
    }
    .map_err(|e| format!("cannot stat {}: {e}", root.display()))?;

    if !root_meta.is_dir() {
        return Err(format!("not a directory: {}", root.display()));
    }

    let mut visited_dirs: HashSet<(u64, u64)> = HashSet::new();
    if follow_symlinks {
        visited_dirs.insert((root_meta.dev(), root_meta.ino()));
    }

    let mut stack: Vec<(PathBuf, PathBuf)> = vec![(root.to_path_buf(), PathBuf::new())];
    let mut files: Vec<(String, PathBuf)> = Vec::new();

    while let Some((abs_dir, rel_dir)) = stack.pop() {
        let read_dir = fs::read_dir(&abs_dir)
            .map_err(|e| format!("cannot read directory {}: {e}", abs_dir.display()))?;
        for item in read_dir {
            let entry = item.map_err(|e| format!("dir entry error in {}: {e}", abs_dir.display()))?;
            let name = entry.file_name();
            let abs_path = abs_dir.join(&name);
            let rel_path = rel_dir.join(&name);

            let ft = entry
                .file_type()
                .map_err(|e| format!("cannot inspect {}: {e}", abs_path.display()))?;

            if ft.is_symlink() {
                if !follow_symlinks {
                    continue;
                }
                let meta = match fs::metadata(&abs_path) {
                    Ok(m) => m,
                    Err(e) => {
                        return Err(format!("broken symlink {}: {e}", abs_path.display()));
                    }
                };
                if meta.is_dir() {
                    if visited_dirs.insert((meta.dev(), meta.ino())) {
                        stack.push((abs_path, rel_path));
                    }
                } else if meta.is_file() {
                    files.push((normalize_relpath(&rel_path)?, abs_path));
                }
            } else if ft.is_dir() {
                if follow_symlinks {
                    let meta = fs::metadata(&abs_path)
                        .map_err(|e| format!("cannot stat {}: {e}", abs_path.display()))?;
                    if visited_dirs.insert((meta.dev(), meta.ino())) {
                        stack.push((abs_path, rel_path));
                    }
                } else {
                    stack.push((abs_path, rel_path));
                }
            } else if ft.is_file() {
                files.push((normalize_relpath(&rel_path)?, abs_path));
            }
        }
    }

    files.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    Ok(files)
}

fn mtime_to_ns(meta: &fs::Metadata) -> i128 {
    match meta.modified() {
        Ok(t) => match t.duration_since(UNIX_EPOCH) {
            Ok(d) => d.as_nanos() as i128,
            Err(e) => -(e.duration().as_nanos() as i128),
        },
        Err(_) => 0,
    }
}

fn hash_single_file(relpath: &str, abs_path: &Path, buf: &mut [u8]) -> Result<Entry, String> {
    let mut file = File::open(abs_path)
        .map_err(|e| format!("cannot open {}: {e}", abs_path.display()))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("cannot fstat {}: {e}", abs_path.display()))?;
    let size = meta.len();
    let mtime_ns = mtime_to_ns(&meta);

    let mut hasher = Sha256::new();
    loop {
        let n = file
            .read(buf)
            .map_err(|e| format!("read error on {}: {e}", abs_path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }

    Ok(Entry {
        relpath: relpath.to_string(),
        size,
        mtime_ns,
        sha256: hasher.finalize_hex(),
    })
}

fn scan_and_hash(root: &Path, threads: usize, follow_symlinks: bool) -> Result<Vec<Entry>, String> {
    let files = collect_files(root, follow_symlinks)?;
    let total = files.len();
    if total == 0 {
        return Ok(Vec::new());
    }

    let worker_count = threads.clamp(1, MAX_THREADS).min(total);
    if worker_count == 1 {
        let mut buf = vec![0u8; READ_BUF_BYTES];
        let mut out = Vec::with_capacity(total);
        for (rel, abs) in &files {
            out.push(hash_single_file(rel, abs, &mut buf)?);
        }
        return Ok(out);
    }

    let next_idx = AtomicUsize::new(0);
    let results: Vec<Result<Vec<(usize, Entry)>, String>> = thread::scope(|scope| {
        let handles: Vec<_> = (0..worker_count)
            .map(|_| {
                let files_ref = &files;
                let idx_ref = &next_idx;
                scope.spawn(move || -> Result<Vec<(usize, Entry)>, String> {
                    let mut buf = vec![0u8; READ_BUF_BYTES];
                    let mut local = Vec::new();
                    loop {
                        let i = idx_ref.fetch_add(1, Ordering::Relaxed);
                        if i >= total {
                            break;
                        }
                        let (rel, abs) = &files_ref[i];
                        local.push((i, hash_single_file(rel, abs, &mut buf)?));
                    }
                    Ok(local)
                })
            })
            .collect();

        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_else(|_| Err("worker thread panicked".to_string())))
            .collect()
    });

    let mut slots: Vec<Option<Entry>> = vec![None; total];
    for res in results {
        let items = res?;
        for (i, entry) in items {
            slots[i] = Some(entry);
        }
    }

    Ok(slots.into_iter().map(|e| e.expect("missing hashed slot")).collect())
}

fn escape_tsv(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(c),
        }
    }
    out
}

fn unescape_tsv(s: &str) -> Result<String, String> {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('\\') => out.push('\\'),
                Some('t') => out.push('\t'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some(other) => return Err(format!("invalid TSV escape \\{other}")),
                None => return Err("trailing backslash in TSV path".to_string()),
            }
        } else {
            out.push(c);
        }
    }
    Ok(out)
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

fn write_manifest(
    entries: &[Entry],
    root: &Path,
    format: OutputFormat,
    out_path: Option<&Path>,
) -> Result<(), String> {
    let stdout;
    let mut writer: Box<dyn Write> = match out_path {
        Some(path) => {
            let f = File::create(path)
                .map_err(|e| format!("cannot create {}: {e}", path.display()))?;
            Box::new(BufWriter::new(f))
        }
        None => {
            stdout = io::stdout();
            Box::new(BufWriter::new(stdout.lock()))
        }
    };

    match format {
        OutputFormat::Tsv => {
            writeln!(writer, "{TSV_HEADER}").map_err(|e| format!("write error: {e}"))?;
            for e in entries {
                writeln!(
                    writer,
                    "{}\t{}\t{}\t{}",
                    e.size,
                    e.mtime_ns,
                    e.sha256,
                    escape_tsv(&e.relpath)
                )
                .map_err(|e| format!("write error: {e}"))?;
            }
        }
        OutputFormat::Json => {
            writeln!(writer, "{{").map_err(|e| format!("write error: {e}"))?;
            writeln!(writer, "  \"version\": {},", json_escape(VERSION))
                .map_err(|e| format!("write error: {e}"))?;
            writeln!(
                writer,
                "  \"root\": {},",
                json_escape(&root.to_string_lossy())
            )
            .map_err(|e| format!("write error: {e}"))?;
            writeln!(writer, "  \"files\": [").map_err(|e| format!("write error: {e}"))?;
            for (idx, e) in entries.iter().enumerate() {
                let comma = if idx + 1 == entries.len() { "" } else { "," };
                writeln!(
                    writer,
                    "    {{\"size\":{},\"mtime_ns\":{},\"sha256\":{},\"relpath\":{}}}{}",
                    e.size,
                    e.mtime_ns,
                    json_escape(&e.sha256),
                    json_escape(&e.relpath),
                    comma
                )
                .map_err(|e| format!("write error: {e}"))?;
            }
            writeln!(writer, "  ]").map_err(|e| format!("write error: {e}"))?;
            writeln!(writer, "}}").map_err(|e| format!("write error: {e}"))?;
        }
    }

    writer.flush().map_err(|e| format!("flush error: {e}"))
}

fn unicode_unit(bytes: &[u8], pos: &mut usize) -> Result<u16, String> {
    let end = *pos + 4;
    let digits = bytes.get(*pos..end).ok_or("short Unicode escape")?;
    if !digits.iter().all(u8::is_ascii_hexdigit) {
        return Err("invalid Unicode escape".into());
    }
    let hex = std::str::from_utf8(digits).map_err(|_| "invalid Unicode escape")?;
    *pos = end;
    u16::from_str_radix(hex, 16).map_err(|_| "invalid Unicode escape".into())
}

fn parse_json_str(bytes: &[u8], pos: &mut usize) -> Result<String, String> {
    if bytes.get(*pos) != Some(&b'"') {
        return Err(format!("expected '\"' at byte {pos}"));
    }
    *pos += 1;
    let mut out = String::new();
    while *pos < bytes.len() {
        let b = bytes[*pos];
        *pos += 1;
        if b == b'"' {
            return Ok(out);
        }
        if b == b'\\' {
            let esc = *bytes.get(*pos).ok_or("unterminated JSON escape")?;
            *pos += 1;
            match esc {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\x08'),
                b'f' => out.push('\x0c'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    let high = unicode_unit(bytes, pos)?;
                    let code = if (0xd800..=0xdbff).contains(&high) {
                        if !bytes[*pos..].starts_with(b"\\u") {
                            return Err("missing low surrogate".into());
                        }
                        *pos += 2;
                        let low = unicode_unit(bytes, pos)?;
                        if !(0xdc00..=0xdfff).contains(&low) {
                            return Err("invalid low surrogate".into());
                        }
                        0x10000 + ((u32::from(high) - 0xd800) << 10) + u32::from(low) - 0xdc00
                    } else {
                        u32::from(high)
                    };
                    out.push(char::from_u32(code).ok_or("invalid Unicode scalar")?);
                }
                _ => return Err(format!("invalid JSON escape \\{}", esc as char)),
            }
        } else {
            let start = *pos - 1;
            if b < 0x20 {
                return Err("unescaped control character in JSON string".into());
            }
            if b < 0x80 {
                out.push(b as char);
            } else {
                let s = std::str::from_utf8(&bytes[start..])
                    .map_err(|_| "invalid UTF-8 in JSON string")?;
                let ch = s.chars().next().ok_or("truncated UTF-8")?;
                out.push(ch);
                *pos = start + ch.len_utf8();
            }
        }
    }
    Err("unterminated JSON string".to_string())
}

fn skip_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && matches!(bytes[*pos], b' ' | b'\t' | b'\r' | b'\n') {
        *pos += 1;
    }
}

fn parse_json_int(bytes: &[u8], pos: &mut usize) -> Result<i128, String> {
    let start = *pos;
    if bytes.get(*pos) == Some(&b'-') {
        *pos += 1;
    }
    while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
        *pos += 1;
    }
    let s = std::str::from_utf8(&bytes[start..*pos]).map_err(|_| "invalid integer")?;
    s.parse::<i128>()
        .map_err(|_| format!("invalid JSON integer: {s}"))
}

fn parse_json_manifest(content: &str) -> Result<BTreeMap<String, Entry>, String> {
    let bytes = content.as_bytes();
    let mut pos = 0usize;
    let mut entries = BTreeMap::new();
    let mut fields = HashSet::new();

    skip_ws(bytes, &mut pos);
    if bytes.get(pos) != Some(&b'{') {
        return Err("JSON manifest must start with '{'".to_string());
    }
    pos += 1;

    loop {
        skip_ws(bytes, &mut pos);
        match bytes.get(pos) {
            Some(&b'}') => {
                pos += 1;
                break;
            },
            Some(&b',') => {
                pos += 1;
                continue;
            }
            Some(&b'"') => {}
            _ => return Err(format!("unexpected token in JSON manifest at byte {pos}")),
        }
        let key = parse_json_str(bytes, &mut pos)?;
        if !fields.insert(key.clone()) {
            return Err(format!("duplicate JSON field: {key}"));
        }
        skip_ws(bytes, &mut pos);
        if bytes.get(pos) != Some(&b':') {
            return Err("expected ':' after JSON key".to_string());
        }
        pos += 1;
        skip_ws(bytes, &mut pos);
        if key == "files" {
            if bytes.get(pos) != Some(&b'[') {
                return Err("expected '[' for files array".to_string());
            }
            pos += 1;
            loop {
                skip_ws(bytes, &mut pos);
                match bytes.get(pos) {
                    Some(&b']') => {
                        pos += 1;
                        break;
                    }
                    Some(&b',') => {
                        pos += 1;
                        continue;
                    }
                    Some(&b'{') => {
                        pos += 1;
                        let mut relpath = None;
                        let mut size = None;
                        let mut mtime_ns = 0i128;
                        let mut sha256 = None;
                        let mut seen = 0u8;
                        loop {
                            skip_ws(bytes, &mut pos);
                            match bytes.get(pos) {
                                Some(&b'}') => {
                                    pos += 1;
                                    break;
                                }
                                Some(&b',') => {
                                    pos += 1;
                                    continue;
                                }
                                Some(&b'"') => {}
                                _ => return Err("unexpected token in file object".to_string()),
                            }
                            let fk = parse_json_str(bytes, &mut pos)?;
                            let bit = match fk.as_str() {
                                "relpath" => 1,
                                "sha256" => 2,
                                "size" => 4,
                                "mtime_ns" => 8,
                                _ => return Err(format!("unknown JSON field: {fk}")),
                            };
                            if seen & bit != 0 {
                                return Err(format!("duplicate JSON field: {fk}"));
                            }
                            seen |= bit;
                            skip_ws(bytes, &mut pos);
                            if bytes.get(pos) != Some(&b':') {
                                return Err("expected ':' in file object".to_string());
                            }
                            pos += 1;
                            skip_ws(bytes, &mut pos);
                            match fk.as_str() {
                                "relpath" => relpath = Some(parse_json_str(bytes, &mut pos)?),
                                "sha256" => sha256 = Some(parse_json_str(bytes, &mut pos)?),
                                "size" => {
                                    let v = parse_json_int(bytes, &mut pos)?;
                                    size = Some(u64::try_from(v)
                                        .map_err(|_| "size outside u64 range in manifest")?);
                                }
                                "mtime_ns" => mtime_ns = parse_json_int(bytes, &mut pos)?,
                                _ => return Err(format!("unknown JSON field: {fk}")),
                            }
                        }
                        let entry = Entry {
                            relpath: relpath.ok_or("missing relpath in JSON entry")?,
                            size: size.ok_or("missing size in JSON entry")?,
                            mtime_ns,
                            sha256: sha256.ok_or("missing sha256 in JSON entry")?,
                        };
                        if entries.insert(entry.relpath.clone(), entry).is_some() {
                            return Err("duplicate path in JSON manifest".into());
                        }
                    }
                    _ => return Err("unexpected token in files array".to_string()),
                }
            }
        } else if bytes.get(pos) == Some(&b'"') {
            let _ = parse_json_str(bytes, &mut pos)?;
        } else {
            while pos < bytes.len() && !matches!(bytes[pos], b',' | b'}') {
                pos += 1;
            }
        }
    }

    skip_ws(bytes, &mut pos);
    if pos != bytes.len() || !fields.contains("files") {
        return Err("trailing data or missing files array in JSON manifest".into());
    }
    Ok(entries)
}

fn load_manifest(path: &Path) -> Result<BTreeMap<String, Entry>, String> {
    let file = File::open(path)
        .map_err(|e| format!("cannot open manifest {}: {e}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut first = String::new();
    let n = reader
        .read_line(&mut first)
        .map_err(|e| format!("cannot read manifest {}: {e}", path.display()))?;
    if n == 0 {
        return Ok(BTreeMap::new());
    }

    if first.trim_start().starts_with('{') {
        let mut rest = first;
        reader
            .read_to_string(&mut rest)
            .map_err(|e| format!("cannot read JSON manifest {}: {e}", path.display()))?;
        return parse_json_manifest(&rest);
    }

    let mut entries = BTreeMap::new();
    let mut line_no = 1usize;
    let mut line = first;
    loop {
        let trimmed = line.trim_end_matches(&['\n', '\r'][..]);
        if !trimmed.is_empty() && !trimmed.starts_with('#') && trimmed != TSV_HEADER {
            let mut cols = trimmed.splitn(4, '\t');
            let size_s = cols
                .next()
                .ok_or_else(|| format!("{}:{line_no}: missing size column", path.display()))?;
            let mtime_s = cols
                .next()
                .ok_or_else(|| format!("{}:{line_no}: missing mtime_ns column", path.display()))?;
            let sha_s = cols
                .next()
                .ok_or_else(|| format!("{}:{line_no}: missing sha256 column", path.display()))?;
            let rel_raw = cols
                .next()
                .ok_or_else(|| format!("{}:{line_no}: missing relpath column", path.display()))?;

            let size = size_s
                .parse::<u64>()
                .map_err(|_| format!("{}:{line_no}: invalid size '{size_s}'", path.display()))?;
            let mtime_ns = mtime_s.parse::<i128>().map_err(|_| {
                format!("{}:{line_no}: invalid mtime_ns '{mtime_s}'", path.display())
            })?;
            let sha256 = sha_s.to_ascii_lowercase();
            if sha256.len() != 64 || !sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(format!("{}:{line_no}: invalid sha256 '{sha_s}'", path.display()));
            }
            let relpath = unescape_tsv(rel_raw)
                .map_err(|e| format!("{}:{line_no}: {e}", path.display()))?;

            if entries.insert(
                relpath.clone(),
                Entry {
                    relpath,
                    size,
                    mtime_ns,
                    sha256,
                },
            ).is_some() {
                return Err(format!("{}:{line_no}: duplicate path", path.display()));
            }
        }

        line.clear();
        line_no += 1;
        if reader
            .read_line(&mut line)
            .map_err(|e| format!("read error in {}: {e}", path.display()))?
            == 0
        {
            break;
        }
    }

    Ok(entries)
}

fn load_source(path: &Path, threads: usize, follow_symlinks: bool) -> Result<BTreeMap<String, Entry>, String> {
    let meta = fs::metadata(path)
        .map_err(|e| format!("cannot stat {}: {e}", path.display()))?;
    if meta.is_dir() {
        let vec = scan_and_hash(path, threads, follow_symlinks)?;
        Ok(vec.into_iter().map(|e| (e.relpath.clone(), e)).collect())
    } else {
        load_manifest(path)
    }
}

fn diff_maps(a: &BTreeMap<String, Entry>, b: &BTreeMap<String, Entry>) -> DiffReport {
    let mut added = Vec::new();
    let mut removed = Vec::new();
    let mut size_changed = Vec::new();
    let mut hash_changed = Vec::new();
    let mut unchanged = 0usize;

    for (k, ea) in a {
        match b.get(k) {
            None => removed.push(k.clone()),
            Some(eb) => {
                if ea.size != eb.size {
                    size_changed.push((k.clone(), ea.size, eb.size));
                } else if ea.sha256 != eb.sha256 {
                    hash_changed.push((k.clone(), ea.sha256.clone(), eb.sha256.clone()));
                } else {
                    unchanged += 1;
                }
            }
        }
    }

    for k in b.keys() {
        if !a.contains_key(k) {
            added.push(k.clone());
        }
    }

    DiffReport {
        added,
        removed,
        size_changed,
        hash_changed,
        unchanged,
    }
}

fn run_hash(args: &[String]) -> i32 {
    let mut threads = default_threads();
    let mut format = OutputFormat::Tsv;
    let mut out_path: Option<PathBuf> = None;
    let mut follow_symlinks = false;
    let mut dir: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--threads" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --threads requires a value");
                    return 2;
                };
                match parse_threads(val) {
                    Ok(n) => threads = n,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return 2;
                    }
                }
            }
            "--format" => {
                i += 1;
                match args.get(i).map(String::as_str) {
                    Some("tsv") => format = OutputFormat::Tsv,
                    Some("json") => format = OutputFormat::Json,
                    Some(other) => {
                        eprintln!("error: invalid --format '{other}' (expected tsv or json)");
                        return 2;
                    }
                    None => {
                        eprintln!("error: --format requires a value");
                        return 2;
                    }
                }
            }
            "--out" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --out requires a file path");
                    return 2;
                };
                out_path = Some(PathBuf::from(val));
            }
            "--follow-symlinks" => follow_symlinks = true,
            "-h" | "--help" => {
                print_help();
                return 0;
            }
            s if s.starts_with('-') => {
                eprintln!("error: unknown option '{s}'");
                return 2;
            }
            s => {
                if dir.is_some() {
                    eprintln!("error: unexpected extra argument '{s}'");
                    return 2;
                }
                dir = Some(PathBuf::from(s));
            }
        }
        i += 1;
    }

    let Some(dir) = dir else {
        eprintln!("error: hash requires a <dir> argument");
        return 2;
    };

    let entries = match scan_and_hash(&dir, threads, follow_symlinks) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("error: {e}");
            return 2;
        }
    };

    if let Err(e) = write_manifest(&entries, &dir, format, out_path.as_deref()) {
        eprintln!("error: {e}");
        return 2;
    }
    0
}

fn run_diff(args: &[String]) -> i32 {
    let mut threads = default_threads();
    let mut follow_symlinks = false;
    let mut positional: Vec<PathBuf> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--threads" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --threads requires a value");
                    return 2;
                };
                match parse_threads(val) {
                    Ok(n) => threads = n,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return 2;
                    }
                }
            }
            "--follow-symlinks" => follow_symlinks = true,
            "-h" | "--help" => {
                print_help();
                return 0;
            }
            s if s.starts_with('-') => {
                eprintln!("error: unknown option '{s}'");
                return 2;
            }
            s => positional.push(PathBuf::from(s)),
        }
        i += 1;
    }

    if positional.len() != 2 {
        eprintln!("error: diff requires exactly two arguments <a_manifest_or_dir> <b_manifest_or_dir>");
        return 2;
    }

    let map_a = match load_source(&positional[0], threads, follow_symlinks) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: {e}");
            return 2;
        }
    };
    let map_b = match load_source(&positional[1], threads, follow_symlinks) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: {e}");
            return 2;
        }
    };

    let report = diff_maps(&map_a, &map_b);
    for p in &report.added {
        println!("A\t{}", escape_tsv(p));
    }
    for p in &report.removed {
        println!("D\t{}", escape_tsv(p));
    }
    for (p, sa, sb) in &report.size_changed {
        println!("S\t{}\t{sa} -> {sb}", escape_tsv(p));
    }
    for (p, ha, hb) in &report.hash_changed {
        println!("H\t{}\t{ha} -> {hb}", escape_tsv(p));
    }
    println!(
        "summary: added={} removed={} size_changed={} hash_changed={} unchanged={}",
        report.added.len(),
        report.removed.len(),
        report.size_changed.len(),
        report.hash_changed.len(),
        report.unchanged
    );

    if report.is_clean() { 0 } else { 1 }
}

fn run_verify(args: &[String]) -> i32 {
    let mut threads = default_threads();
    let mut follow_symlinks = false;
    let mut positional: Vec<PathBuf> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--threads" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --threads requires a value");
                    return 2;
                };
                match parse_threads(val) {
                    Ok(n) => threads = n,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return 2;
                    }
                }
            }
            "--follow-symlinks" => follow_symlinks = true,
            "-h" | "--help" => {
                print_help();
                return 0;
            }
            s if s.starts_with('-') => {
                eprintln!("error: unknown option '{s}'");
                return 2;
            }
            s => positional.push(PathBuf::from(s)),
        }
        i += 1;
    }

    if positional.len() != 2 {
        eprintln!("error: verify requires exactly two arguments <manifest> <dir>");
        return 2;
    }

    let expected = match load_manifest(&positional[0]) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: {e}");
            return 2;
        }
    };

    let actual_vec = match scan_and_hash(&positional[1], threads, follow_symlinks) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: {e}");
            return 2;
        }
    };
    let actual: BTreeMap<String, Entry> = actual_vec
        .into_iter()
        .map(|e| (e.relpath.clone(), e))
        .collect();

    let report = diff_maps(&expected, &actual);
    for p in &report.removed {
        println!("MISSING\t{}", escape_tsv(p));
    }
    for p in &report.added {
        println!("EXTRA\t{}", escape_tsv(p));
    }
    for (p, se, sa) in &report.size_changed {
        println!("SIZE_MISMATCH\t{}\texpected={se} actual={sa}", escape_tsv(p));
    }
    for (p, he, ha) in &report.hash_changed {
        println!("HASH_MISMATCH\t{}\texpected={he} actual={ha}", escape_tsv(p));
    }
    println!(
        "summary: ok={} missing={} extra={} size_mismatch={} hash_mismatch={}",
        report.unchanged,
        report.removed.len(),
        report.added.len(),
        report.size_changed.len(),
        report.hash_changed.len()
    );

    if report.is_clean() { 0 } else { 1 }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first() else {
        print_help();
        std::process::exit(2);
    };

    let code = match cmd.as_str() {
        "hash" => run_hash(&args[1..]),
        "diff" => run_diff(&args[1..]),
        "verify" => run_verify(&args[1..]),
        "-V" | "--version" => {
            println!("fastmanifest {VERSION}");
            0
        }
        "-h" | "--help" => {
            print_help();
            0
        }
        other => {
            eprintln!("error: unknown command '{other}' (expected hash, diff, or verify)");
            2
        }
    };

    std::process::exit(code);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = PathBuf::from(format!(
            "/var/tmp/fastmanifest_unit_{label}_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn tsv_roundtrip_and_escapes() {
        let raw = "sub/a\tb\\c\nd.txt";
        let esc = escape_tsv(raw);
        assert_eq!(unescape_tsv(&esc).unwrap(), raw);
    }

    #[test]
    fn hash_diff_verify_and_symlinks() {
        let a = make_temp_dir("a");
        let b = make_temp_dir("b");

        fs::create_dir_all(a.join("d2")).unwrap();
        fs::create_dir_all(a.join("d1")).unwrap();
        fs::write(a.join("d2/z.txt"), b"hello").unwrap();
        fs::write(a.join("d1/a.txt"), b"world").unwrap();
        fs::write(a.join("same.txt"), b"same-bytes").unwrap();
        symlink(a.join("same.txt"), a.join("link.txt")).unwrap();

        let entries_a = scan_and_hash(&a, 2, false).unwrap();
        let names: Vec<&str> = entries_a.iter().map(|e| e.relpath.as_str()).collect();
        assert_eq!(names, vec!["d1/a.txt", "d2/z.txt", "same.txt"]);

        let entries_follow = scan_and_hash(&a, 2, true).unwrap();
        assert_eq!(entries_follow.len(), 4);

        let tsv_path = a.join("m.tsv");
        let json_path = a.join("m.json");
        write_manifest(&entries_a, &a, OutputFormat::Tsv, Some(&tsv_path)).unwrap();
        write_manifest(&entries_a, &a, OutputFormat::Json, Some(&json_path)).unwrap();

        let loaded_tsv = load_manifest(&tsv_path).unwrap();
        let loaded_json = load_manifest(&json_path).unwrap();
        assert_eq!(loaded_tsv, loaded_json);
        assert_eq!(loaded_tsv.len(), 3);

        fs::create_dir_all(b.join("d1")).unwrap();
        fs::write(b.join("d1/a.txt"), b"w0rld").unwrap();
        fs::write(b.join("same.txt"), b"same-bytes").unwrap();
        fs::write(b.join("added.txt"), b"new!").unwrap();

        let map_b: BTreeMap<String, Entry> = scan_and_hash(&b, 2, false)
            .unwrap()
            .into_iter()
            .map(|e| (e.relpath.clone(), e))
            .collect();
        let report = diff_maps(&loaded_tsv, &map_b);
        assert_eq!(report.added, vec!["added.txt"]);
        assert_eq!(report.removed, vec!["d2/z.txt"]);
        assert_eq!(report.hash_changed.len(), 1);
        assert_eq!(report.hash_changed[0].0, "d1/a.txt");
        assert!(report.size_changed.is_empty());
        assert_eq!(report.unchanged, 1);
        assert!(!report.is_clean());

        fs::remove_dir_all(&a).unwrap();
        fs::remove_dir_all(&b).unwrap();
    }

    #[test]
    fn json_parser_handles_escaped_paths() {
        let entries = vec![Entry {
            relpath: "dir/\"quoted\"\\file.txt".to_string(),
            size: 42,
            mtime_ns: 1234567890,
            sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
                .to_string(),
        }];
        let p = make_temp_dir("json_esc").join("manifest.json");
        write_manifest(&entries, Path::new("/data"), OutputFormat::Json, Some(&p)).unwrap();
        let loaded = load_manifest(&p).unwrap();
        assert_eq!(loaded.get(&entries[0].relpath), Some(&entries[0]));
        fs::remove_dir_all(p.parent().unwrap()).unwrap();
    }
}
