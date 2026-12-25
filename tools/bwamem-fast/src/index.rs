//! `bwa index`: writes .pac/.ann/.amb/.bwt/.sa byte-identical to BWA 0.7.17.
//! The BWT and the sampled suffix array are unique for a given text, so they
//! are computed here with SA-IS instead of BWA's is/bwtsw builders.

use crate::bntseq::NST_NT4;
use crate::sais::{self, Idx};
use crate::seqio::{KSeq, KStream};
use crate::util::{realtime, Lrand48};
use std::fs::File;
use std::io::{BufWriter, Write};

const OCC_INTERVAL: usize = 128;
const SA_INTV: usize = 32;

struct Ann {
    name: Vec<u8>,
    anno: Vec<u8>,
    offset: i64,
    len: i32,
    n_ambs: i32,
}
struct Hole {
    offset: i64,
    len: i32,
    amb: u8,
}

/// bns_fasta2bntseq (forward strand): 2-bit codes with N replaced by
/// lrand48() & 3 (seed 11), plus the .ann/.amb records.
fn read_fasta(path: &str) -> std::io::Result<(Vec<u8>, Vec<Ann>, Vec<Hole>)> {
    let mut ks = KSeq::new(KStream::open(path)?);
    let mut rng = Lrand48::new(11);
    let mut codes = Vec::new();
    let mut anns: Vec<Ann> = Vec::new();
    let mut holes: Vec<Hole> = Vec::new();
    while ks.read() >= 0 {
        let offset = anns.last().map(|p| p.offset + p.len as i64).unwrap_or(0);
        let mut ann = Ann {
            name: ks.name.clone(),
            anno: if ks.comment.is_empty() { b"(null)".to_vec() } else { ks.comment.clone() },
            offset,
            len: ks.seq.len() as i32,
            n_ambs: 0,
        };
        let mut lasts = 0u8;
        for (i, &ch) in ks.seq.iter().enumerate() {
            let mut c = NST_NT4[ch as usize];
            if c >= 4 {
                if lasts == ch {
                    holes.last_mut().unwrap().len += 1;
                } else {
                    holes.push(Hole { offset: offset + i as i64, len: 1, amb: ch });
                    ann.n_ambs += 1;
                }
            }
            lasts = ch;
            if c >= 4 {
                c = (rng.next() & 3) as u8;
            }
            codes.push(c);
        }
        anns.push(ann);
    }
    Ok((codes, anns, holes))
}

fn write_pac(path: &str, fwd: &[u8]) -> std::io::Result<()> {
    let l = fwd.len();
    let mut pac = vec![0u8; l / 4 + (!l.is_multiple_of(4)) as usize];
    for (i, &c) in fwd.iter().enumerate() {
        pac[i >> 2] |= c << ((!i & 3) << 1);
    }
    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(&pac)?;
    if l.is_multiple_of(4) {
        f.write_all(&[0])?;
    }
    f.write_all(&[(l % 4) as u8])?;
    f.flush()
}

fn write_ann_amb(prefix: &str, l_pac: usize, anns: &[Ann], holes: &[Hole]) -> std::io::Result<()> {
    let mut f = BufWriter::new(File::create(format!("{}.ann", prefix))?);
    writeln!(f, "{} {} {}", l_pac, anns.len(), 11)?;
    for p in anns {
        f.write_all(b"0 ")?;
        f.write_all(&p.name)?;
        if !p.anno.is_empty() {
            f.write_all(b" ")?;
            f.write_all(&p.anno)?;
        }
        f.write_all(b"\n")?;
        writeln!(f, "{} {} {}", p.offset, p.len, p.n_ambs)?;
    }
    f.flush()?;
    let mut f = BufWriter::new(File::create(format!("{}.amb", prefix))?);
    writeln!(f, "{} {} {}", l_pac, anns.len(), holes.len())?;
    for h in holes {
        f.write_all(format!("{} {} ", h.offset, h.len).as_bytes())?;
        f.write_all(&[h.amb, b'\n'])?;
    }
    f.flush()
}

fn put_u64(f: &mut impl Write, v: u64) -> std::io::Result<()> {
    f.write_all(&v.to_le_bytes())
}

/// BWT with interleaved occurrence counts (bwt_pac2bwt + bwt_bwtupdate) and the
/// sampled suffix array (bwt_cal_sa, interval 32), from the full SA of `text`.
fn write_bwt_sa<I: Idx>(prefix: &str, text: &[u8]) -> std::io::Result<()> {
    let n = text.len();
    let t0 = realtime();
    let mut sa = vec![I::EMPTY; n + 1];
    sais::suffix_array(text, &mut sa);
    eprintln!("[bwa_index] Construct SA (SA-IS)... {:.2} sec", realtime() - t0);
    let t0 = realtime();
    let mut l2 = [0u64; 5];
    for &c in text {
        l2[c as usize + 1] += 1;
    }
    for i in 2..5 {
        l2[i] += l2[i - 1];
    }
    let n_occ = n.div_ceil(OCC_INTERVAL) + 1;
    let bwt_size = n.div_ceil(16) + n_occ * 8;
    let mut buf = vec![0u32; bwt_size];
    let mut cnt = [0u64; 4];
    let mut k = 0usize;
    let mut primary = 0u64;
    let mut word = 0usize;
    let mut i = 0usize; // index into the BWT without the '$' row
    for (r, &sar) in sa.iter().enumerate() {
        let s = sar.to_usize();
        if s == 0 {
            primary = r as u64;
            continue;
        }
        if i.is_multiple_of(OCC_INTERVAL) {
            for c in 0..4 {
                buf[k + 2 * c] = cnt[c] as u32;
                buf[k + 2 * c + 1] = (cnt[c] >> 32) as u32;
            }
            k += 8;
        }
        if i.is_multiple_of(16) {
            word = k;
            k += 1;
        }
        let c = text[s - 1];
        buf[word] |= (c as u32) << ((15 - (i & 15)) << 1);
        cnt[c as usize] += 1;
        i += 1;
    }
    for c in 0..4 {
        buf[k + 2 * c] = cnt[c] as u32;
        buf[k + 2 * c + 1] = (cnt[c] >> 32) as u32;
    }
    assert_eq!(k + 8, bwt_size, "inconsistent bwt_size");
    {
        let mut f = BufWriter::new(File::create(format!("{}.bwt", prefix))?);
        put_u64(&mut f, primary)?;
        for &lc in &l2[1..5] {
            put_u64(&mut f, lc)?;
        }
        for w in &buf {
            f.write_all(&w.to_le_bytes())?;
        }
        f.flush()?;
    }
    drop(buf);
    eprintln!("[bwa_index] Write BWT with occurrence counts... {:.2} sec", realtime() - t0);
    let t0 = realtime();
    let n_sa = (n + SA_INTV) / SA_INTV;
    let mut f = BufWriter::new(File::create(format!("{}.sa", prefix))?);
    put_u64(&mut f, primary)?;
    for &lc in &l2[1..5] {
        put_u64(&mut f, lc)?;
    }
    put_u64(&mut f, SA_INTV as u64)?;
    put_u64(&mut f, n as u64)?;
    for j in 1..n_sa {
        put_u64(&mut f, sa[j * SA_INTV].to_usize() as u64)?;
    }
    f.flush()?;
    eprintln!("[bwa_index] Write sampled SA... {:.2} sec", realtime() - t0);
    Ok(())
}

fn usage() -> i32 {
    eprintln!();
    eprintln!("Usage:   bwa index [options] <in.fasta>");
    eprintln!();
    eprintln!("Options: -a STR    BWT construction algorithm: bwtsw, is or rb2 [auto; all give identical output]");
    eprintln!("         -p STR    prefix of the index [same as fasta name]");
    eprintln!("         -b INT    block size for the bwtsw algorithm (accepted, unused)");
    eprintln!("         -6        index files named as <in.fasta>.64.* instead of <in.fasta>.*");
    eprintln!();
    1
}

pub fn main_index(args: &[String]) -> i32 {
    let mut prefix: Option<String> = None;
    let mut is_64 = false;
    let mut pos: Vec<&String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-a" | "-b" => i += 1,
            "-p" => {
                i += 1;
                prefix = args.get(i).cloned();
            }
            "-6" => is_64 = true,
            s if s.starts_with("-p") && s.len() > 2 => prefix = Some(s[2..].to_string()),
            s if (s.starts_with("-a") || s.starts_with("-b")) && s.len() > 2 => {}
            s if s.starts_with('-') && s.len() > 1 => {
                eprintln!("[bwa_index] unknown option {}", s);
                return usage();
            }
            _ => pos.push(&args[i]),
        }
        i += 1;
    }
    if pos.len() != 1 {
        return usage();
    }
    let fa = pos[0].as_str();
    let prefix = prefix.unwrap_or_else(|| if is_64 { format!("{}.64", fa) } else { fa.to_string() });
    let run = || -> std::io::Result<()> {
        let t0 = realtime();
        let (mut text, anns, holes) = read_fasta(fa)?;
        let l_pac = text.len();
        if l_pac == 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "empty reference"));
        }
        write_pac(&format!("{}.pac", prefix), &text)?;
        write_ann_amb(&prefix, l_pac, &anns, &holes)?;
        eprintln!("[bwa_index] Pack FASTA... {:.2} sec", realtime() - t0);
        // forward strand followed by its reverse complement
        text.reserve_exact(l_pac);
        for j in (0..l_pac).rev() {
            let c = text[j];
            text.push(3 - c);
        }
        if text.len() + 1 < u32::MAX as usize {
            write_bwt_sa::<u32>(&prefix, &text)
        } else {
            write_bwt_sa::<u64>(&prefix, &text)
        }
    };
    match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("[bwa_index] failed: {}", e);
            1
        }
    }
}
