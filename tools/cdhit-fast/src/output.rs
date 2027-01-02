//! Representative FASTA and `.clstr` writers (WriteClusters / WriteExtra1D / WriteExtra2D).

use crate::cfmt::{push_f2, push_int};
use crate::cluster::SeqState;
use crate::fasta::Db;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};

pub struct Fmt {
    pub est: bool,
    pub print: bool,
}

pub fn print_info(out: &mut Vec<u8>, f: &Fmt, id: i64, len: usize, ident: &[u8], st: &SeqState) {
    push_int(out, id);
    out.push(b'\t');
    push_int(out, len as i64);
    out.extend_from_slice(if f.est { b"nt, >" } else { b"aa, >" });
    if !ident.is_empty() {
        out.extend_from_slice(&ident[1..]);
    }
    out.extend_from_slice(b"...");
    if st.identity != 0.0 {
        out.extend_from_slice(b" at ");
        if f.print {
            for (k, c) in st.cov.iter().enumerate() {
                push_int(out, *c as i64);
                out.push(if k < 3 { b':' } else { b'/' });
            }
        }
        if f.est {
            out.extend_from_slice(if st.minus { b"-/" } else { b"+/" });
        }
        push_f2(out, (st.identity * 100.0f32) as f64);
        out.extend_from_slice(b"%\n");
    } else {
        out.extend_from_slice(b" *\n");
    }
}

/// Representatives' raw records in input order. `reps`: db indices.
pub fn write_reps(db: &Db, reps: &mut [usize], path: &str) -> Result<(), String> {
    reps.sort_unstable();
    let f = File::create(path).map_err(|_| "file opening failed".to_string())?;
    let mut out = BufWriter::with_capacity(1 << 20, f);
    if let Some(ref input) = db.input {
        for &i in reps.iter() {
            let r = &db.recs[i];
            let a = r.raw_off as usize;
            out.write_all(&input[a..a + r.raw_len as usize])
                .map_err(|e| format!("write {}: {}", path, e))?;
        }
    } else if !reps.is_empty() {
        let src_path = db.source_path.as_deref().ok_or_else(|| "missing source path".to_string())?;
        let sf = File::open(src_path).map_err(|_| "Failed to open the database file".to_string())?;
        let mut src = BufReader::with_capacity(1 << 20, sf);
        let mut cur_pos = 0u64;
        let mut buf = vec![0u8; 64 * 1024];
        for &i in reps.iter() {
            let r = &db.recs[i];
            let off = r.raw_off;
            let mut rem = r.raw_len as u64;
            if off != cur_pos {
                if off > cur_pos && off - cur_pos <= i64::MAX as u64 {
                    src.seek_relative((off - cur_pos) as i64)
                        .map_err(|e| format!("read {}: {}", src_path, e))?;
                } else {
                    src.seek(SeekFrom::Start(off))
                        .map_err(|e| format!("read {}: {}", src_path, e))?;
                }
                cur_pos = off;
            }
            while rem > 0 {
                let take = (rem as usize).min(buf.len());
                src.read_exact(&mut buf[..take])
                    .map_err(|e| format!("read {}: {}", src_path, e))?;
                out.write_all(&buf[..take])
                    .map_err(|e| format!("write {}: {}", path, e))?;
                rem -= take as u64;
                cur_pos += take as u64;
            }
        }
    }
    out.flush().map_err(|e| format!("write {}: {}", path, e))
}

/// quick_sort_idxr from CD-HIT (unstable, decreasing) — replicated for identical tie order.
pub fn quick_sort_idxr(a: &mut [i32], idx: &mut [i32], lo0: i64, hi0: i64) {
    let mut lo = lo0;
    let mut hi = hi0;
    if hi0 > lo0 {
        let mid = a[((lo0 + hi0) / 2) as usize];
        while lo <= hi {
            while lo < hi0 && a[lo as usize] > mid {
                lo += 1;
            }
            while hi > lo0 && a[hi as usize] < mid {
                hi -= 1;
            }
            if lo <= hi {
                a.swap(lo as usize, hi as usize);
                idx.swap(lo as usize, hi as usize);
                lo += 1;
                hi -= 1;
            }
        }
        if lo0 < hi {
            quick_sort_idxr(a, idx, lo0, hi);
        }
        if lo < hi0 {
            quick_sort_idxr(a, idx, lo, hi0);
        }
    }
}

/// `.clstr` for 1D clustering. `st` indexed by db index.
pub fn write_clstr_1d(db: &Db, st: &[SeqState], nclusters: usize, f: &Fmt, out_path: &str, sort_output: bool, backup: bool) -> Result<(), String> {
    let n = st.len();
    let mut line = Vec::with_capacity(256);
    if backup {
        let p = format!("{}.bak.clstr", out_path);
        let mut out = BufWriter::with_capacity(256 << 10, File::create(&p).map_err(|_| "file opening failed".to_string())?);
        for (i, s) in st.iter().enumerate().take(n) {
            line.clear();
            print_info(&mut line, f, s.cid as i64, db.len(i), db.ident(i), s);
            out.write_all(&line).map_err(|e| format!("write {}: {}", p, e))?;
        }
        out.flush().map_err(|e| format!("write {}: {}", p, e))?;
    }
    let mut sizes = vec![0i32; nclusters];
    for s in st.iter().take(n) {
        sizes[s.cid as usize] += 1;
    }
    let mut offs = Vec::with_capacity(nclusters + 1);
    let mut sum = 0u32;
    for &sz in &sizes {
        offs.push(sum);
        sum += sz as u32;
    }
    offs.push(sum);
    let mut fill = offs[..nclusters].to_vec();
    let mut members = vec![0u32; n];
    for (i, s) in st.iter().enumerate().take(n) {
        let c = s.cid as usize;
        members[fill[c] as usize] = i as u32;
        fill[c] += 1;
    }
    drop(fill);
    let mut order: Vec<i32> = (0..nclusters as i32).collect();
    if sort_output && nclusters > 0 {
        quick_sort_idxr(&mut sizes, &mut order, 0, nclusters as i64 - 1);
    }
    drop(sizes);
    let p = format!("{}.clstr", out_path);
    let mut out = BufWriter::with_capacity(256 << 10, File::create(&p).map_err(|_| "file opening failed".to_string())?);
    for (i, &ci) in order.iter().enumerate() {
        line.clear();
        line.extend_from_slice(b">Cluster ");
        push_int(&mut line, i as i64);
        line.push(b'\n');
        out.write_all(&line).map_err(|e| format!("write {}: {}", p, e))?;
        let s = offs[ci as usize] as usize;
        let e = offs[ci as usize + 1] as usize;
        for (k, &m) in members[s..e].iter().enumerate() {
            let m = m as usize;
            line.clear();
            print_info(&mut line, f, k as i64, db.len(m), db.ident(m), &st[m]);
            out.write_all(&line).map_err(|e| format!("write {}: {}", p, e))?;
        }
    }
    out.flush().map_err(|e| format!("write {}: {}", p, e))
}

/// `.clstr` for 2D clustering. `db1_sorted`: db1 indices in sorted order; `st2` by db2 index.
pub fn write_clstr_2d(db1: &Db, db1_sorted: &[u32], db2: &Db, st2: &[SeqState], f: &Fmt, out_path: &str, backup: bool) -> Result<(), String> {
    let n1 = db1_sorted.len();
    let zero = SeqState::default();
    let mut line = Vec::with_capacity(256);
    if backup {
        let p = format!("{}.bak.clstr", out_path);
        let mut out = BufWriter::with_capacity(256 << 10, File::create(&p).map_err(|_| "file opening failed".to_string())?);
        let mut srt: Vec<usize> = (0..n1).collect();
        srt.sort_by_key(|&k| db1_sorted[k]);
        for &k in &srt {
            let i = db1_sorted[k] as usize;
            line.clear();
            print_info(&mut line, f, k as i64, db1.len(i), db1.ident(i), &zero);
            out.write_all(&line).map_err(|e| format!("write {}: {}", p, e))?;
        }
        for (i, s) in st2.iter().enumerate() {
            if s.redundant {
                line.clear();
                print_info(&mut line, f, s.cid as i64, db2.len(i), db2.ident(i), s);
                out.write_all(&line).map_err(|e| format!("write {}: {}", p, e))?;
            }
        }
        out.flush().map_err(|e| format!("write {}: {}", p, e))?;
    }
    let mut sizes = vec![0u32; n1];
    let mut nred = 0usize;
    for s in st2.iter() {
        if s.redundant {
            sizes[s.cid as usize] += 1;
            nred += 1;
        }
    }
    let mut offs = Vec::with_capacity(n1 + 1);
    let mut sum = 0u32;
    for &sz in &sizes {
        offs.push(sum);
        sum += sz;
    }
    offs.push(sum);
    drop(sizes);
    let mut fill = offs[..n1].to_vec();
    let mut members = vec![0u32; nred];
    for (i, s) in st2.iter().enumerate() {
        if s.redundant {
            let c = s.cid as usize;
            members[fill[c] as usize] = i as u32;
            fill[c] += 1;
        }
    }
    drop(fill);
    let p = format!("{}.clstr", out_path);
    let mut out = BufWriter::with_capacity(256 << 10, File::create(&p).map_err(|_| "file opening failed".to_string())?);
    for (k, &i) in db1_sorted.iter().enumerate() {
        let i = i as usize;
        line.clear();
        line.extend_from_slice(b">Cluster ");
        push_int(&mut line, k as i64);
        line.push(b'\n');
        print_info(&mut line, f, 0, db1.len(i), db1.ident(i), &zero);
        out.write_all(&line).map_err(|e| format!("write {}: {}", p, e))?;
        let s = offs[k] as usize;
        let e = offs[k + 1] as usize;
        for (j, &m) in members[s..e].iter().enumerate() {
            let m = m as usize;
            line.clear();
            print_info(&mut line, f, j as i64 + 1, db2.len(m), db2.ident(m), &st2[m]);
            out.write_all(&line).map_err(|e| format!("write {}: {}", p, e))?;
        }
    }
    out.flush().map_err(|e| format!("write {}: {}", p, e))
}
