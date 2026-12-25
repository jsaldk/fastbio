//! Representative FASTA and `.clstr` writers (WriteClusters / WriteExtra1D / WriteExtra2D).

use crate::cfmt::{push_f2, push_int};
use crate::cluster::SeqState;
use crate::fasta::Db;
use std::io::Write;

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

fn write_file(path: &str, data: &[u8]) -> Result<(), String> {
    let mut f = std::fs::File::create(path).map_err(|_| "file opening failed".to_string())?;
    f.write_all(data).map_err(|e| format!("write {}: {}", path, e))
}

/// Representatives' raw records in input order. `reps`: db indices.
pub fn write_reps(db: &Db, reps: &mut [usize], path: &str) -> Result<(), String> {
    reps.sort_unstable();
    let mut out = Vec::with_capacity(reps.iter().map(|&i| db.recs[i].raw.1 as usize).sum());
    for &i in reps.iter() {
        out.extend_from_slice(db.raw(i));
    }
    write_file(path, &out)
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
    if backup {
        let mut out = Vec::new();
        for (i, s) in st.iter().enumerate().take(n) {
            print_info(&mut out, f, s.cid as i64, db.len(i), db.ident(i), s);
        }
        write_file(&format!("{}.bak.clstr", out_path), &out)?;
    }
    let mut clusters: Vec<Vec<u32>> = vec![Vec::new(); nclusters];
    for i in 0..n {
        clusters[st[i].cid as usize].push(i as u32);
    }
    let mut order: Vec<i32> = (0..nclusters as i32).collect();
    if sort_output && nclusters > 0 {
        let mut sizes: Vec<i32> = clusters.iter().map(|c| c.len() as i32).collect();
        quick_sort_idxr(&mut sizes, &mut order, 0, nclusters as i64 - 1);
    }
    let mut out = Vec::with_capacity(n * 48);
    for (i, &ci) in order.iter().enumerate() {
        out.extend_from_slice(b">Cluster ");
        push_int(&mut out, i as i64);
        out.push(b'\n');
        for (k, &m) in clusters[ci as usize].iter().enumerate() {
            let m = m as usize;
            print_info(&mut out, f, k as i64, db.len(m), db.ident(m), &st[m]);
        }
    }
    write_file(&format!("{}.clstr", out_path), &out)
}

/// `.clstr` for 2D clustering. `db1_sorted`: db1 indices in sorted order; `st2` by db2 index.
pub fn write_clstr_2d(db1: &Db, db1_sorted: &[usize], db2: &Db, st2: &[SeqState], f: &Fmt, out_path: &str, backup: bool) -> Result<(), String> {
    let n1 = db1_sorted.len();
    let zero = SeqState::default();
    if backup {
        let mut out = Vec::new();
        let mut srt: Vec<usize> = (0..n1).collect();
        srt.sort_by_key(|&k| db1_sorted[k]);
        for &k in &srt {
            let i = db1_sorted[k];
            print_info(&mut out, f, k as i64, db1.len(i), db1.ident(i), &zero);
        }
        for (i, s) in st2.iter().enumerate() {
            if s.redundant {
                print_info(&mut out, f, s.cid as i64, db2.len(i), db2.ident(i), s);
            }
        }
        write_file(&format!("{}.bak.clstr", out_path), &out)?;
    }
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); n1];
    for (i, s) in st2.iter().enumerate() {
        if s.redundant {
            members[s.cid as usize].push(i as u32);
        }
    }
    let mut out = Vec::new();
    for (k, &i) in db1_sorted.iter().enumerate() {
        out.extend_from_slice(b">Cluster ");
        push_int(&mut out, k as i64);
        out.push(b'\n');
        print_info(&mut out, f, 0, db1.len(i), db1.ident(i), &zero);
        for (j, &m) in members[k].iter().enumerate() {
            let m = m as usize;
            print_info(&mut out, f, j as i64 + 1, db2.len(m), db2.ident(m), &st2[m]);
        }
    }
    write_file(&format!("{}.clstr", out_path), &out)
}
