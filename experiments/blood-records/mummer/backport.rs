// SPDX-License-Identifier: MIT
use std::{env, fs, io::{self,Write}};

fn main() {
    let mut args = env::args().skip(1);
    assert_eq!(args.next().as_deref(), Some("delta-filter"));
    let (mut min_len, mut min_id) = (0i64, 0i64);
    let path = loop {
        let s = args.next().unwrap();
        match s.as_str() {
            "-i" => min_id = args.next().unwrap().parse().unwrap(),
            "-l" => min_len = args.next().unwrap().parse().unwrap(),
            _ => { assert!(!s.starts_with('-')); break s; }
        }
    };
    assert!(args.next().is_none());
    let data = fs::read_to_string(path).unwrap();
    let mut out = Vec::with_capacity(data.len());
    let mut lines = data.lines();
    let h: Vec<_> = lines.next().unwrap().split_ascii_whitespace().collect();
    let mode = lines.next().unwrap().trim();
    assert!(h.len() == 2 && matches!(mode, "NUCMER" | "PROMER"));
    writeln!(out,"{} {}\n{}",h[0],h[1],mode).unwrap();
    let mut header = String::new();
    let mut pending = false;
    let mut block = Vec::new();
    let (mut lr, mut lq, mut errors, mut gaps) = (0i64,0i64,0i64,0i64);
    for line in lines.filter(|s| !s.is_empty()) {
        if let Some(fields) = line.strip_prefix('>') {
            assert!(block.is_empty());
            let h: Vec<_> = fields.split_ascii_whitespace().collect();
            assert_eq!(h.len(),4);
            let x = h[2].parse::<i64>().unwrap();
            let y = h[3].parse::<i64>().unwrap();
            assert!(x > 0 && y > 0);
            header = format!(">{} {} {x} {y}\n",h[0],h[1]);
            pending = true;
        } else if block.is_empty() {
            assert!(!header.is_empty());
            let mut row = [0i64;7];
            let mut fields = line.split_ascii_whitespace();
            for (j, v) in row.iter_mut().enumerate() {
                *v = fields.next().unwrap().parse().unwrap();
                if j != 0 { block.push(b' '); }
                write!(block, "{v}").unwrap();
            }
            assert!(fields.next().is_none());
            block.push(b'\n');
            lr = (row[0]-row[1]).abs()+1;
            lq = (row[2]-row[3]).abs()+1;
            errors = row[4];
            gaps = 0;
        } else {
            let d: i64 = line.trim().parse().unwrap();
            writeln!(block, "{d}").unwrap();
            gaps += i64::from(d < 0);
            if d == 0 {
                let score = (lr+gaps-errors) as f32 / (lr+gaps) as f32 * 100.;
                if lr >= min_len && lq >= min_len && score >= min_id as f32 {
                    if pending {
                        out.extend_from_slice(header.as_bytes());
                        pending = false;
                    }
                    out.extend_from_slice(&block);
                }
                block.clear();
            }
        }
    }
    assert!(block.is_empty());
    io::stdout().write_all(&out).unwrap();
}
