use std::io::{self, Write};

use crate::bam::{
    BamRecRef, BAM_FDUP, BAM_FMUNMAP, BAM_FPAIRED, BAM_FPROPER_PAIR, BAM_FQCFAIL, BAM_FREAD1,
    BAM_FREAD2, BAM_FSECONDARY, BAM_FSUPPLEMENTARY, BAM_FUNMAP,
};
use crate::io_util::{init_thread_pool, AlignmentInput};

#[derive(Default, Clone, Copy)]
struct FlagstatCounts {
    n_reads: u64,
    n_mapped: u64,
    n_pair_all: u64,
    n_pair_map: u64,
    n_pair_good: u64,
    n_sgltn: u64,
    n_read1: u64,
    n_read2: u64,
    n_dup: u64,
    n_diffchr: u64,
    n_diffhigh: u64,
    n_secondary: u64,
    n_supp: u64,
}

impl FlagstatCounts {
    #[inline(always)]
    fn add_rec(&mut self, flag: u16, tid: i32, mtid: i32, mapq: u8) {
        self.n_reads += 1;
        if (flag & BAM_FSECONDARY) != 0 {
            self.n_secondary += 1;
        } else if (flag & BAM_FSUPPLEMENTARY) != 0 {
            self.n_supp += 1;
        } else if (flag & BAM_FPAIRED) != 0 {
            self.n_pair_all += 1;
            if (flag & BAM_FPROPER_PAIR) != 0 && (flag & BAM_FUNMAP) == 0 {
                self.n_pair_good += 1;
            }
            if (flag & BAM_FREAD1) != 0 {
                self.n_read1 += 1;
            }
            if (flag & BAM_FREAD2) != 0 {
                self.n_read2 += 1;
            }
            if (flag & BAM_FUNMAP) == 0 {
                if (flag & BAM_FMUNMAP) != 0 {
                    self.n_sgltn += 1;
                } else {
                    self.n_pair_map += 1;
                    if mtid != tid {
                        self.n_diffchr += 1;
                        if mapq >= 5 {
                            self.n_diffhigh += 1;
                        }
                    }
                }
            }
        }
        if (flag & BAM_FUNMAP) == 0 {
            self.n_mapped += 1;
        }
        if (flag & BAM_FDUP) != 0 {
            self.n_dup += 1;
        }
    }
}

fn pct_str(num: u64, den: u64) -> String {
    if den == 0 {
        "N/A".to_string()
    } else {
        format!("{:.2}%", (num as f64) * 100.0 / (den as f64))
    }
}

pub fn run(args: &[String]) -> io::Result<()> {
    let mut threads: usize = 1;
    let mut input_path: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-@" || a == "--threads" {
            i += 1;
            let v = args.get(i).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "missing argument for -@")
            })?;
            let extra: usize = v.parse().map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidInput, format!("invalid thread count '{}'", v))
            })?;
            threads = extra + 1;
        } else if let Some(rest) = a.strip_prefix("-@") {
            let extra: usize = rest.parse().map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidInput, format!("invalid thread count '{}'", rest))
            })?;
            threads = extra + 1;
        } else if a == "--input-fmt-option" {
            i += 1;
        } else if a == "-h" || a == "--help" {
            eprintln!("Usage: samtools flagstat [options] <in.bam>");
            eprintln!("  -@, --threads INT   Number of additional threads to use [0]");
            return Ok(());
        } else if a.starts_with('-') && a != "-" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("flagstat: unrecognized option '{}'", a),
            ));
        } else {
            input_path = Some(a.to_string());
        }
        i += 1;
    }

    let path = input_path.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "Usage: samtools flagstat [options] <in.bam>",
        )
    })?;

    init_thread_pool(threads);
    let mut input = AlignmentInput::open(&path, threads)?;

    let mut pass = FlagstatCounts::default();
    let mut fail = FlagstatCounts::default();

    match &mut input {
        AlignmentInput::Bam(bam) => {
            bam.for_each_record_pipelined(|rec| {
                let flag = rec.flag();
                if (flag & BAM_FQCFAIL) == 0 {
                    pass.add_rec(flag, rec.tid(), rec.mtid(), rec.mapq());
                } else {
                    fail.add_rec(flag, rec.tid(), rec.mtid(), rec.mapq());
                }
                Ok(())
            })?;
        }
        AlignmentInput::Sam { .. } => {
            let mut slab = Vec::with_capacity(4 * 1024 * 1024);
            let mut spans = Vec::with_capacity(32768);
            while input.next_record_batch(4 * 1024 * 1024, &mut slab, &mut spans)? {
                for &(s, e) in &spans {
                    let rec = BamRecRef::from_validated(&slab[s..e]);
                    let flag = rec.flag();
                    if (flag & BAM_FQCFAIL) == 0 {
                        pass.add_rec(flag, rec.tid(), rec.mtid(), rec.mapq());
                    } else {
                        fail.add_rec(flag, rec.tid(), rec.mtid(), rec.mapq());
                    }
                }
            }
        }
    }

    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "{} + {} in total (QC-passed reads + QC-failed reads)",
        pass.n_reads, fail.n_reads
    )?;
    writeln!(out, "{} + {} secondary", pass.n_secondary, fail.n_secondary)?;
    writeln!(out, "{} + {} supplementary", pass.n_supp, fail.n_supp)?;
    writeln!(out, "{} + {} duplicates", pass.n_dup, fail.n_dup)?;
    writeln!(
        out,
        "{} + {} mapped ({} : {})",
        pass.n_mapped,
        fail.n_mapped,
        pct_str(pass.n_mapped, pass.n_reads),
        pct_str(fail.n_mapped, fail.n_reads)
    )?;
    writeln!(
        out,
        "{} + {} paired in sequencing",
        pass.n_pair_all, fail.n_pair_all
    )?;
    writeln!(out, "{} + {} read1", pass.n_read1, fail.n_read1)?;
    writeln!(out, "{} + {} read2", pass.n_read2, fail.n_read2)?;
    writeln!(
        out,
        "{} + {} properly paired ({} : {})",
        pass.n_pair_good,
        fail.n_pair_good,
        pct_str(pass.n_pair_good, pass.n_pair_all),
        pct_str(fail.n_pair_good, fail.n_pair_all)
    )?;
    writeln!(
        out,
        "{} + {} with itself and mate mapped",
        pass.n_pair_map, fail.n_pair_map
    )?;
    writeln!(
        out,
        "{} + {} singletons ({} : {})",
        pass.n_sgltn,
        fail.n_sgltn,
        pct_str(pass.n_sgltn, pass.n_pair_all),
        pct_str(fail.n_sgltn, fail.n_pair_all)
    )?;
    writeln!(
        out,
        "{} + {} with mate mapped to a different chr",
        pass.n_diffchr, fail.n_diffchr
    )?;
    writeln!(
        out,
        "{} + {} with mate mapped to a different chr (mapQ>=5)",
        pass.n_diffhigh, fail.n_diffhigh
    )?;
    out.flush()
}
