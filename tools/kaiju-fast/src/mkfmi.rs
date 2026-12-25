// Copyright (c) 2026 jsaldk
// Licensed under GPL-3.0-or-later
//
// Parallel FM-index builder producing 100% stock-Kaiju-compatible .fmi files.

use rayon::prelude::*;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

const EX1: usize = 16;
const EX2: usize = 8;
const SIZE1: usize = 1 << EX1;
const SIZE2: usize = 1 << EX2;

pub struct MkfmiArgs {
    pub prefix: String,
    pub remove_cmd: Option<String>,
    pub n_threads: usize,
}

fn read_i32<R: Read>(r: &mut R) -> Result<i32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(i32::from_ne_bytes(b))
}

fn read_i64<R: Read>(r: &mut R) -> Result<i64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(i64::from_ne_bytes(b))
}

fn find_start_lcode(alen: usize, total: &[u64]) -> Vec<i32> {
    let tot: u64 = total.iter().sum();
    let mut max_ncode = vec![0i32; alen];
    let mut sum = 0i32;
    let mut max_idx = 0usize;

    for a in 0..alen {
        let mut v = if tot > 0 {
            (256.0 * (total[a] as f64 / tot as f64)) as i32
        } else {
            2
        };
        if v < 2 {
            v = 2;
        }
        max_ncode[a] = v;
        if max_ncode[a] > max_ncode[max_idx] {
            max_idx = a;
        }
        sum += v;
    }
    if sum < 256 {
        max_ncode[max_idx] += 256 - sum;
    }
    while sum > 256 {
        let mut min_idx = 0usize;
        for a in 1..alen {
            if max_ncode[min_idx] <= 2 {
                min_idx = a;
            }
            if max_ncode[a] > 2 && max_ncode[a] < max_ncode[min_idx] {
                min_idx = a;
            }
        }
        max_ncode[min_idx] -= 1;
        sum -= 1;
    }

    let mut start_lcode = vec![0i32; alen + 1];
    start_lcode[0] = 0;
    for a in 0..alen {
        start_lcode[a + 1] = start_lcode[a] + max_ncode[a];
    }
    start_lcode[alen] = 256;
    start_lcode
}

#[inline]
fn encode_letter_number(c: usize, n: i32, start_lcode: &[i32]) -> u8 {
    let max_n = start_lcode[c + 1] - start_lcode[c] - 1;
    let clamped = if n > max_n { max_n } else { n };
    (start_lcode[c] + clamped) as u8
}

pub fn run_mkfmi(args: &MkfmiArgs) -> Result<(), String> {
    let bwt_path = format!("{}.bwt", args.prefix);
    let sa_path = format!("{}.sa", args.prefix);
    let fmi_path = format!("{}.fmi", args.prefix);

    // 1. Read .bwt file
    let (bwtlen, nseq, alen, alphabet, mut bwt) = {
        let f = File::open(Path::new(&bwt_path))
            .map_err(|e| format!("ERROR: File {} could not be opened for reading: {}", bwt_path, e))?;
        let mut r = BufReader::with_capacity(4 * 1024 * 1024, f);
        let len = read_i64(&mut r)? as usize;
        let nseq = read_i32(&mut r)? as usize;
        let alen = read_i32(&mut r)? as usize;
        if len == 0 || alen == 0 || alen > 128 {
            return Err(format!("ERROR: Invalid BWT header in {}", bwt_path));
        }
        let mut alphabet = vec![0u8; alen];
        r.read_exact(&mut alphabet).map_err(|e| e.to_string())?;
        let mut bwt = vec![0u8; len];
        r.read_exact(&mut bwt).map_err(|e| e.to_string())?;
        (len, nseq, alen, alphabet, bwt)
    };

    // 2. Read entire .sa file raw (it is embedded verbatim into .fmi right after BWT header!)
    let sa_raw = fs::read(Path::new(&sa_path))
        .map_err(|e| format!("ERROR: File {} could not be opened for reading: {}", sa_path, e))?;

    // Compute stock N1, N2 exact formulas from fmicommon.h
    let mut n1 = ((bwtlen - 1) >> EX1) + 2;
    if (n1 << EX1) == bwtlen {
        n1 -= 1;
    }
    let mut n2 = ((bwtlen - 1) >> EX2) + 2;
    if (n1 << EX2) == bwtlen {
        n2 -= 1;
    }

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(args.n_threads.max(1))
        .build()
        .map_err(|e| format!("mkfmi: thread pool error: {}", e))?;

    // 3. Parallel pass over superblocks (size 65536 = 256 blocks of 256) to compute index1, index2, and totals
    let n_super_chunks = bwtlen.div_ceil(SIZE1);
    let mut index2 = vec![0u16; n2 * alen];
    let mut super_totals = vec![vec![0u64; alen]; n_super_chunks];

    pool.install(|| {
        // Each superblock owns up to 256 index2 rows (except the very last superblock which also writes final N2-1 row).
        // Compute local block counts inside each superblock in parallel!
        let idx2_ptr = index2.as_mut_ptr() as usize;
        super_totals
            .par_iter_mut()
            .enumerate()
            .for_each(|(s_idx, sup_tot)| {
                let s_start = s_idx * SIZE1;
                let s_end = (s_start + SIZE1).min(bwtlen);
                let mut rel = vec![0u32; alen];
                let ptr = idx2_ptr as *mut u16;
                let mut pos = s_start;
                while pos < s_end {
                    let b_end = (pos + SIZE2).min(s_end);
                    for &sym in &bwt[pos..b_end] {
                        rel[sym as usize] += 1;
                    }
                    pos = b_end;
                    if (pos & (SIZE2 - 1)) == 0 && pos < bwtlen {
                        let r2 = pos >> EX2;
                        if r2 < n2 {
                            // If pos is also a superblock boundary, stock sets index1[R1] BEFORE index2[R2],
                            // so index2[R2] at a superblock boundary is 0!
                            if (pos & (SIZE1 - 1)) == 0 {
                                for a in 0..alen {
                                    unsafe { *ptr.add(r2 * alen + a) = 0; }
                                }
                            } else {
                                for (a, &val) in rel.iter().enumerate().take(alen) {
                                    unsafe { *ptr.add(r2 * alen + a) = val as u16; }
                                }
                            }
                        }
                    }
                }
                for a in 0..alen {
                    sup_tot[a] = rel[a] as u64;
                }
            });
    });

    // Prefix-sum super_totals into index1 and total counts
    let mut total = vec![0u64; alen];
    let mut index1 = vec![0i64; n1 * alen];
    for s in 0..n_super_chunks {
        if s < n1 {
            for a in 0..alen {
                index1[s * alen + a] = total[a] as i64;
            }
        }
        for a in 0..alen {
            total[a] += super_totals[s][a];
        }
    }
    // Last index2 row (N2 - 1): total - index1[last_R1]
    let last_r1 = (bwtlen - 1) >> EX1;
    let last_r2 = n2 - 1;
    for a in 0..alen {
        index2[last_r2 * alen + a] = (total[a] as i64 - index1[last_r1 * alen + a]) as u16;
    }

    // Store C[a] in index1[N1 - 1] and add C[a] to index1[0..N1-1] (exact match to fmicommon.h)
    index1[(n1 - 1) * alen] = 0;
    for a in 1..alen {
        index1[(n1 - 1) * alen + a] = index1[(n1 - 1) * alen + a - 1] + total[a - 1] as i64;
    }
    for r1 in 0..(n1 - 1) {
        for a in 1..alen {
            index1[r1 * alen + a] += index1[(n1 - 1) * alen + a];
        }
    }

    // 4. Compute startLcode and recode BWT in parallel per 256-byte block (exact match to compactfmi.c FMIrecode)
    let start_lcode = find_start_lcode(alen, &total);
    pool.install(|| {
        bwt.par_chunks_mut(SIZE2).for_each(|blk| {
            let blen = blk.len();
            let mut current = vec![0i32; alen];
            let mut delta = [0i32; SIZE2];
            for i in 0..blen {
                let a = blk[i] as usize;
                delta[i] = current[a];
                current[a] += 1;
            }
            let half = SIZE2 >> 1;
            let mid = half.min(blen);
            for j in 0..mid {
                let a = blk[j] as usize;
                blk[j] = encode_letter_number(a, delta[j], &start_lcode);
            }
            for j in mid..blen {
                let a = blk[j] as usize;
                blk[j] = encode_letter_number(a, (current[a] - delta[j]) - 1, &start_lcode);
            }
        });
    });

    // 5. Write .fmi file
    {
        let f = File::create(Path::new(&fmi_path))
            .map_err(|e| format!("ERROR: File {} could not be created: {}", fmi_path, e))?;
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, f);
        // BWT header
        w.write_all(&(bwtlen as i64).to_ne_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(nseq as i32).to_ne_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(alen as i32).to_ne_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&alphabet).map_err(|e| e.to_string())?;
        // Verbatim SA header + body
        w.write_all(&sa_raw).map_err(|e| e.to_string())?;
        // FMI header + recoded BWT + index1 + index2 + startLcode
        w.write_all(&(alen as i32).to_ne_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(bwtlen as i64).to_ne_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(n1 as i32).to_ne_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(n2 as i32).to_ne_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&bwt).map_err(|e| e.to_string())?;
        for &v in &index1 {
            w.write_all(&v.to_ne_bytes()).map_err(|e| e.to_string())?;
        }
        for &v in &index2 {
            w.write_all(&v.to_ne_bytes()).map_err(|e| e.to_string())?;
        }
        for &v in &start_lcode {
            w.write_all(&v.to_ne_bytes()).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    if let Some(ref cmd) = args.remove_cmd {
        if cmd == "rm" || cmd == "rm -f" {
            let _ = fs::remove_file(&bwt_path);
            let _ = fs::remove_file(&sa_path);
        } else {
            let _ = std::process::Command::new("sh")
                .arg("-c")
                .arg(format!("{} {} {}", cmd, sa_path, bwt_path))
                .status();
        }
    }

    Ok(())
}
