/// Fast indexed profile retrieval (`hmmfetch`) — 100% byte-exact slice extraction.
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

const FSSI_MAGIC: &[u8; 8] = b"PFSSI001";

#[derive(Clone, Debug)]
struct IndexEntry {
    offset: u64,
    len: u64,
}

fn ssi_path(hmm_path: &str) -> String {
    format!("{hmm_path}.ssi")
}

/// Scan an ASCII `.hmm` file in bounded streaming chunks into exact byte ranges `(offset, len)` keyed by NAME and ACC.
fn scan_hmm_records(hmm_path: &str) -> io::Result<Vec<(String, String, u64, u64)>> {
    let file = File::open(hmm_path)?;
    let mut reader = BufReader::with_capacity(1 << 18, file);
    let mut records = Vec::new();
    let mut line_buf = Vec::with_capacity(1024);
    let mut rec_start: u64 = 0;
    let mut pos: u64 = 0;
    let mut in_body = false;
    let mut name = String::new();
    let mut acc = String::new();

    loop {
        line_buf.clear();
        let nread = reader.read_until(b'\n', &mut line_buf)?;
        if nread == 0 {
            break;
        }
        let next_pos = pos + nread as u64;
        let t = trim_ascii(&line_buf);
        if t == b"//" {
            if !name.is_empty() || !acc.is_empty() {
                records.push((
                    std::mem::take(&mut name),
                    std::mem::take(&mut acc),
                    rec_start,
                    next_pos - rec_start,
                ));
            } else {
                name.clear();
                acc.clear();
            }
            rec_start = next_pos;
            in_body = false;
        } else if !in_body {
            if t.starts_with(b"HMM ") || t == b"HMM" {
                in_body = true;
            } else if let Some(rest) = t.strip_prefix(b"NAME") {
                let v = trim_ascii(rest);
                if !v.is_empty() {
                    name = String::from_utf8_lossy(v).into_owned();
                }
            } else if let Some(rest) = t.strip_prefix(b"ACC") {
                let v = trim_ascii(rest);
                if !v.is_empty() {
                    acc = String::from_utf8_lossy(v).into_owned();
                }
            }
        }
        pos = next_pos;
    }
    Ok(records)
}

fn trim_ascii(mut s: &[u8]) -> &[u8] {
    while let Some(&b) = s.first() {
        if b.is_ascii_whitespace() {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&b) = s.last() {
        if b.is_ascii_whitespace() {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

fn write_index(hmm_path: &str) -> io::Result<usize> {
    let records = scan_hmm_records(hmm_path)?;
    let out_path = ssi_path(hmm_path);
    let file = File::create(&out_path)?;
    let mut w = BufWriter::with_capacity(1 << 18, file);
    w.write_all(FSSI_MAGIC)?;
    w.write_all(&(records.len() as u64).to_le_bytes())?;
    for (name, acc, off, len) in &records {
        let nb = name.as_bytes();
        let ab = acc.as_bytes();
        w.write_all(&(nb.len() as u32).to_le_bytes())?;
        w.write_all(nb)?;
        w.write_all(&(ab.len() as u32).to_le_bytes())?;
        w.write_all(ab)?;
        w.write_all(&off.to_le_bytes())?;
        w.write_all(&len.to_le_bytes())?;
    }
    w.flush()?;
    Ok(records.len())
}

fn load_index_map(hmm_path: &str) -> io::Result<HashMap<String, IndexEntry>> {
    let sp = ssi_path(hmm_path);
    if Path::new(&sp).is_file() {
        let mut data = Vec::new();
        File::open(&sp)?.read_to_end(&mut data)?;
        if data.len() >= 16 && &data[..8] == FSSI_MAGIC {
            let count = u64::from_le_bytes(data[8..16].try_into().unwrap()) as usize;
            let mut map = HashMap::with_capacity(count * 2);
            let mut p = 16usize;
            for _ in 0..count {
                if p + 4 > data.len() { break; }
                let nlen = u32::from_le_bytes(data[p..p + 4].try_into().unwrap()) as usize;
                p += 4;
                if p + nlen > data.len() { break; }
                let name = String::from_utf8_lossy(&data[p..p + nlen]).into_owned();
                p += nlen;
                if p + 4 > data.len() { break; }
                let alen = u32::from_le_bytes(data[p..p + 4].try_into().unwrap()) as usize;
                p += 4;
                if p + alen + 16 > data.len() { break; }
                let acc = String::from_utf8_lossy(&data[p..p + alen]).into_owned();
                p += alen;
                let off = u64::from_le_bytes(data[p..p + 8].try_into().unwrap());
                let len = u64::from_le_bytes(data[p + 8..p + 16].try_into().unwrap());
                p += 16;
                let entry = IndexEntry { offset: off, len };
                if !name.is_empty() {
                    map.entry(name).or_insert_with(|| entry.clone());
                }
                if !acc.is_empty() && acc != "-" {
                    map.entry(acc).or_insert(entry);
                }
            }
            return Ok(map);
        }
    }
    let records = scan_hmm_records(hmm_path)?;
    let mut map = HashMap::with_capacity(records.len() * 2);
    for (name, acc, off, len) in records {
        let entry = IndexEntry { offset: off, len };
        if !name.is_empty() {
            map.entry(name).or_insert_with(|| entry.clone());
        }
        if !acc.is_empty() && acc != "-" {
            map.entry(acc).or_insert(entry);
        }
    }
    Ok(map)
}

pub fn print_help() {
    println!(
        "# hmmfetch :: retrieve profile HMM(s) from a file\n\
         # phmmer-fast 0.3.0 (clean-room HMMER 3.4 compatible)\n\
         Usage: hmmfetch [options] <hmmfile> <key>\n\
         Usage: hmmfetch [options] -f <hmmfile> <keyfile>\n\
         Usage: hmmfetch [options] --index <hmmfile>\n\n\
         Options:\n\
         \x20 -h      : show brief help on version and usage\n\
         \x20 -f      : second cmdline arg is a file of names to retrieve\n\
         \x20 -o <f>  : output HMM to file <f> instead of stdout\n\
         \x20 -O      : output HMM to file named <key>\n\
         \x20 --index : index the <hmmfile>, creating <hmmfile>.ssi"
    );
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut do_index = false;
    let mut from_file = false;
    let mut out_to_key = false;
    let mut out_path: Option<String> = None;
    let mut pos: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            "--index" => do_index = true,
            "-f" => from_file = true,
            "-O" => out_to_key = true,
            "-o" => {
                i += 1;
                if i >= args.len() {
                    return Err("-o requires a filename".to_string());
                }
                out_path = Some(args[i].clone());
            }
            "--device" | "--simd" => {
                i += 1;
            }
            s if s.starts_with("--device=") || s.starts_with("--simd=") => {}
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(format!("unknown option '{s}'"));
            }
            _ => pos.push(a.clone()),
        }
        i += 1;
    }

    if do_index {
        if pos.len() != 1 {
            return Err("Usage: hmmfetch --index <hmmfile>".to_string());
        }
        let n = write_index(&pos[0]).map_err(|e| format!("failed to index {}: {e}", pos[0]))?;
        println!("Working...    done.");
        println!("Indexed {n} keys.");
        return Ok(());
    }

    if pos.len() != 2 {
        return Err("Usage: hmmfetch [options] <hmmfile> <key|keyfile>".to_string());
    }
    let hmm_path = &pos[0];
    let key_arg = &pos[1];

    let keys: Vec<String> = if from_file {
        let f = File::open(key_arg).map_err(|e| format!("cannot open keyfile {key_arg}: {e}"))?;
        let mut ks = Vec::new();
        for line in BufReader::new(f).lines() {
            let l = line.map_err(|e| format!("read error on {key_arg}: {e}"))?;
            let t = l.split_whitespace().next().unwrap_or("");
            if !t.is_empty() && !t.starts_with('#') {
                ks.push(t.to_string());
            }
        }
        ks
    } else {
        vec![key_arg.clone()]
    };

    let map = load_index_map(hmm_path).map_err(|e| format!("failed to load index for {hmm_path}: {e}"))?;
    let mut hmm_file = File::open(hmm_path).map_err(|e| format!("cannot open {hmm_path}: {e}"))?;

    if out_to_key {
        let mut buf = Vec::new();
        for k in &keys {
            let entry = map.get(k).ok_or_else(|| format!("key '{k}' not found in {hmm_path}"))?;
            hmm_file
                .seek(SeekFrom::Start(entry.offset))
                .map_err(|e| format!("seek error: {e}"))?;
            buf.resize(entry.len as usize, 0u8);
            hmm_file
                .read_exact(&mut buf)
                .map_err(|e| format!("read error: {e}"))?;
            fs::write(k, &buf).map_err(|e| format!("write error for {k}: {e}"))?;
        }
        return Ok(());
    }

    let mut writer: Box<dyn Write> = if let Some(ref op) = out_path {
        Box::new(BufWriter::with_capacity(
            1 << 18,
            File::create(op).map_err(|e| format!("cannot create {op}: {e}"))?,
        ))
    } else {
        Box::new(BufWriter::with_capacity(1 << 18, io::stdout().lock()))
    };

    let mut buf = Vec::new();
    for k in &keys {
        let entry = map.get(k).ok_or_else(|| format!("key '{k}' not found in {hmm_path}"))?;
        hmm_file
            .seek(SeekFrom::Start(entry.offset))
            .map_err(|e| format!("seek error: {e}"))?;
        buf.resize(entry.len as usize, 0u8);
        hmm_file
            .read_exact(&mut buf)
            .map_err(|e| format!("read error: {e}"))?;
        writer.write_all(&buf).map_err(|e| format!("write error: {e}"))?;
    }
    writer.flush().map_err(|e| format!("flush error: {e}"))?;
    Ok(())
}
