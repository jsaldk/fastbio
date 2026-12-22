use crate::fastx::{push_fastx_record, FastxRec, StdoutWriter, StreamReader};
use crate::tables::KRand;
use crate::OptParser;
use std::io;

#[derive(Default)]
struct OwnedRec {
    name: Vec<u8>,
    comment: Vec<u8>,
    seq: Vec<u8>,
    qual: Vec<u8>,
}

impl OwnedRec {
    /* Exact cpy_kseq semantics: only overwrites non-empty fields */
    #[inline]
    fn copy_from(&mut self, src: FastxRec<'_>) {
        if !src.name.is_empty() {
            self.name.clear();
            self.name.extend_from_slice(src.name);
        }
        if !src.comment.is_empty() {
            self.comment.clear();
            self.comment.extend_from_slice(src.comment);
        }
        if !src.seq.is_empty() {
            self.seq.clear();
            self.seq.extend_from_slice(src.seq);
        }
        if !src.qual.is_empty() {
            self.qual.clear();
            self.qual.extend_from_slice(src.qual);
        }
    }
}

pub fn run(args: &[String], _global_threads: usize) -> i32 {
    let mut twopass = false;
    let mut seed: u64 = 11;

    let mut parser = OptParser::new(args, "2s:@:");
    while let Some((c, val)) = parser.next_opt() {
        match c {
            '2' => twopass = true,
            's' => seed = val.unwrap().parse::<i64>().unwrap_or(11) as u64,
            '@' => {}
            _ => {}
        }
    }

    let pos_args = parser.rest();
    if pos_args.len() < 2 {
        eprintln!();
        eprintln!("Usage:   seqtk sample [-2] [-s seed=11] <in.fa> <frac>|<number>\n");
        eprintln!("Options: -s INT       RNG seed [11]");
        eprintln!("         -2           2-pass mode: twice as slow but with much reduced memory\n");
        return 1;
    }

    let mut frac: f64 = pos_args[1].parse().unwrap_or(0.0);
    let mut num: u64 = 0;
    if frac > 1.0 {
        num = (frac + 0.499) as u64;
        frac = 0.0;
    } else if twopass {
        eprint!("[W::stk_sample] when sampling a fraction, option -2 is ignored.");
        twopass = false;
    }

    let mut kr = KRand::new(seed);
    let path = pos_args[0].as_str();

    let stdout = io::stdout();
    let mut writer = StdoutWriter::new(stdout.lock());
    let mut out = Vec::with_capacity(1024 * 1024);

    if !twopass {
        let mut buf: Vec<OwnedRec> = if num > 0 {
            (0..num).map(|_| OwnedRec::default()).collect()
        } else {
            Vec::new()
        };

        let res: io::Result<()> = (|| {
            let mut n_seqs: u64 = 0;
            let mut reader = StreamReader::open(path)?;
            while let Some(rec) = reader.next_record()? {
                let r = kr.drand();
                n_seqs += 1;
                if num > 0 {
                    let y = if n_seqs - 1 < num {
                        n_seqs - 1
                    } else {
                        (r * (n_seqs as f64)) as u64
                    };
                    if y < num {
                        buf[y as usize].copy_from(rec);
                    }
                } else if r < frac {
                    push_fastx_record(&mut out, rec.name, rec.comment, rec.seq, rec.qual, 0);
                    if out.len() >= 1024 * 1024 {
                        writer.write_all(&out)?;
                        out.clear();
                    }
                }
            }

            if num > 0 {
                for p in &buf {
                    if !p.seq.is_empty() {
                        push_fastx_record(&mut out, &p.name, &p.comment, &p.seq, &p.qual, 0);
                        if out.len() >= 1024 * 1024 {
                            writer.write_all(&out)?;
                            out.clear();
                        }
                    }
                }
            }
            if !out.is_empty() {
                writer.write_all(&out)?;
            }
            writer.flush()
        })();

        return match res {
            Ok(()) => 0,
            Err(e) if e.kind() == io::ErrorKind::BrokenPipe => 0,
            Err(e) => {
                eprintln!("[sample] I/O error: {}", e);
                1
            }
        };
    }

    // 2-pass mode
    if path == "-" {
        eprintln!("[E::stk_sample] in the 2-pass mode, the input cannot be STDIN.");
        return 1;
    }

    let res: io::Result<()> = (|| {
        let mut chosen = vec![u64::MAX; num as usize];
        let mut n_seqs: u64 = 0;

        // Pass 1
        {
            let mut reader = StreamReader::open(path)?;
            while let Some(_) = reader.next_seq_qual()? {
                let r = kr.drand();
                n_seqs += 1;
                let y = if n_seqs - 1 < num {
                    n_seqs - 1
                } else {
                    (r * (n_seqs as f64)) as u64
                };
                if y < num {
                    chosen[y as usize] = n_seqs;
                }
            }
        }

        // Sort chosen 1-based record indices for O(1) cursor matching in pass 2
        chosen.retain(|&v| v != u64::MAX);
        chosen.sort_unstable();
        chosen.dedup();

        // Pass 2
        let mut cursor = 0usize;
        let mut idx: u64 = 0;
        let mut reader = StreamReader::open(path)?;
        while cursor < chosen.len() {
            match reader.next_record()? {
                Some(rec) => {
                    idx += 1;
                    if idx == chosen[cursor] {
                        push_fastx_record(
                            &mut out,
                            rec.name,
                            rec.comment,
                            rec.seq,
                            rec.qual,
                            0,
                        );
                        cursor += 1;
                        if out.len() >= 1024 * 1024 {
                            writer.write_all(&out)?;
                            out.clear();
                        }
                    }
                }
                None => break,
            }
        }
        if !out.is_empty() {
            writer.write_all(&out)?;
        }
        writer.flush()
    })();

    match res {
        Ok(()) => 0,
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => 0,
        Err(e) => {
            eprintln!("[sample] I/O error: {}", e);
            1
        }
    }
}
