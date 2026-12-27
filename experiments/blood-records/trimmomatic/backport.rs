// SPDX-License-Identifier: GPL-3.0-only
use std::{env, fs, io::Write};

fn main() {
    let a: Vec<_> = env::args().skip(1).collect();
    assert_eq!(a.len(), 9);
    assert_eq!(a[..3], ["SE", "-threads", "1"]);
    assert!(matches!(a[3].as_str(), "-phred33" | "-phred64"));
    assert_eq!(a[4], "-trimlog");
    assert!(a[5] != a[6] && a[5] != a[7] && a[6] != a[7]);
    assert!(a[5..8].iter().all(|s| !s.ends_with(".gz")));
    let threshold: usize = a[8].strip_prefix("MINLEN:").unwrap().parse().unwrap();
    eprintln!("TrimmomaticSE: Started with arguments: {}", a[1..].join(" "));
    let data = fs::read(&a[6]).unwrap();
    let mut out = Vec::with_capacity(data.len());
    let mut log = Vec::with_capacity(data.len()/4);
    let mut lines = data.split_inclusive(|&c| c == b'\n').map(|s| {
        let s = s.strip_suffix(b"\n").unwrap_or(s);
        s.strip_suffix(b"\r").unwrap_or(s)
    });
    let (mut n, mut kept) = (0usize, 0usize);
    while let Some(header) = lines.next() {
        let seq = lines.next().unwrap();
        let sep = lines.next().unwrap();
        let qual = lines.next().unwrap();
        assert!(header.starts_with(b"@") && sep.starts_with(b"+"));
        assert_eq!(seq.len(), qual.len());
        n += 1;
        log.extend_from_slice(&header[1..]);
        let len = seq.len();
        if len < threshold {
            log.extend_from_slice(b" 0 0 0 0\n");
            continue;
        }
        kept += 1;
        for l in [header, seq, sep, qual] {
            out.extend_from_slice(l);
            out.push(b'\n');
        }
        writeln!(log, " {len} 0 {len} 0").unwrap();
    }
    fs::write(&a[7], out).unwrap();
    fs::write(&a[5], log).unwrap();
    let lost = n - kept;
    let pct = |k: usize| 100.0*k as f64 / n.max(1) as f64;
    eprintln!("Input Reads: {n} Surviving: {kept} ({:.2}%) Dropped: {lost} ({:.2}%)",pct(kept),pct(lost));
    eprintln!("TrimmomaticSE: Completed successfully");
}
