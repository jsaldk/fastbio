use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufWriter, Write};

use rayon::prelude::*;

use crate::bam::{
    BamRecRef, BAM_FMREVERSE, BAM_FMUNMAP, BAM_FPAIRED, BAM_FPROPER_PAIR, BAM_FQCFAIL, BAM_FREAD1,
    BAM_FREAD2, BAM_FREVERSE, BAM_FSECONDARY, BAM_FSUPPLEMENTARY, BAM_FUNMAP,
};
use crate::cli::PicardArgs;
use crate::io_util::{init_thread_pool, AlignmentInput};
use crate::metrics::{format_picard_float, write_picard_metrics_header};

#[derive(Default, Clone)]
struct CatStats {
    total_reads: u64,
    pf_reads: u64,
    pf_noise_reads: u64,
    pf_reads_aligned: u64,
    pf_aligned_bases: u64,
    pf_hq_aligned_reads: u64,
    pf_hq_aligned_bases: u64,
    pf_hq_aligned_q20_bases: u64,
    pf_indels: u64,
    pf_read_length_sum: u64,
    reads_aligned_in_pairs: u64,
    pf_reads_improper_pairs: u64,
    reads_plus_strand: u64,
    chimeric_reads: u64,
    soft_clip_bases: u64,
    hard_clip_bases: u64,
}

impl CatStats {
    fn merge(&mut self, o: &CatStats) {
        self.total_reads += o.total_reads;
        self.pf_reads += o.pf_reads;
        self.pf_noise_reads += o.pf_noise_reads;
        self.pf_reads_aligned += o.pf_reads_aligned;
        self.pf_aligned_bases += o.pf_aligned_bases;
        self.pf_hq_aligned_reads += o.pf_hq_aligned_reads;
        self.pf_hq_aligned_bases += o.pf_hq_aligned_bases;
        self.pf_hq_aligned_q20_bases += o.pf_hq_aligned_q20_bases;
        self.pf_indels += o.pf_indels;
        self.pf_read_length_sum += o.pf_read_length_sum;
        self.reads_aligned_in_pairs += o.reads_aligned_in_pairs;
        self.pf_reads_improper_pairs += o.pf_reads_improper_pairs;
        self.reads_plus_strand += o.reads_plus_strand;
        self.chimeric_reads += o.chimeric_reads;
        self.soft_clip_bases += o.soft_clip_bases;
        self.hard_clip_bases += o.hard_clip_bases;
    }
}

#[derive(Default)]
struct AlnAccum {
    first: CatStats,
    second: CatStats,
    unpaired: CatStats,
    paired_total_len: BTreeMap<usize, u64>,
    paired_aligned_len: BTreeMap<usize, u64>,
    unpaired_total_len: BTreeMap<usize, u64>,
    unpaired_aligned_len: BTreeMap<usize, u64>,
}

impl AlnAccum {
    fn merge(&mut self, other: AlnAccum) {
        self.first.merge(&other.first);
        self.second.merge(&other.second);
        self.unpaired.merge(&other.unpaired);
        for (k, v) in other.paired_total_len {
            *self.paired_total_len.entry(k).or_insert(0) += v;
        }
        for (k, v) in other.paired_aligned_len {
            *self.paired_aligned_len.entry(k).or_insert(0) += v;
        }
        for (k, v) in other.unpaired_total_len {
            *self.unpaired_total_len.entry(k).or_insert(0) += v;
        }
        for (k, v) in other.unpaired_aligned_len {
            *self.unpaired_aligned_len.entry(k).or_insert(0) += v;
        }
    }
}

#[derive(Clone, Copy)]
struct ExpectedOrients {
    fr: bool,
    rf: bool,
    tandem: bool,
}

pub fn run(raw_args: &[String]) -> io::Result<()> {
    let args = PicardArgs::parse(
        raw_args,
        &[
            ("LEVEL", "METRIC_ACCUMULATION_LEVEL"),
            ("BS", "IS_BISULFITE_SEQUENCED"),
        ],
    )?;
    if args.help {
        println!(
            "USAGE: CollectAlignmentSummaryMetrics INPUT=<in.bam> OUTPUT=<metrics.txt> [MAX_INSERT_SIZE=100000] [EXPECTED_PAIR_ORIENTATIONS=FR]"
        );
        return Ok(());
    }
    let global = args.global_opts()?;
    init_thread_pool(global.threads);

    let input_path = args.require_str("INPUT")?;
    let output_path = args.require_str("OUTPUT")?;
    let max_insert_size = args.get_i32("MAX_INSERT_SIZE", 100_000)?;
    let stop_after = args.get_usize("STOP_AFTER", 0)?;

    let exp_raw = args.get_all("EXPECTED_PAIR_ORIENTATIONS");
    let exp_orients = if exp_raw.is_empty() {
        ExpectedOrients {
            fr: true,
            rf: false,
            tandem: false,
        }
    } else {
        ExpectedOrients {
            fr: exp_raw.iter().any(|s| s.eq_ignore_ascii_case("FR")),
            rf: exp_raw.iter().any(|s| s.eq_ignore_ascii_case("RF")),
            tandem: exp_raw.iter().any(|s| s.eq_ignore_ascii_case("TANDEM")),
        }
    };

    let mut input = AlignmentInput::open(&input_path, global.threads)?;
    let mut accum = AlnAccum::default();
    let mut seen: usize = 0;

    if global.threads > 1 && stop_after == 0 {
        input.for_each_batch(|slab, spans| {
            let chunk_sz = (spans.len() / (global.threads * 2)).max(1024);
            let local = spans
                .par_chunks(chunk_sz)
                .map(|chunk| {
                    let mut a = AlnAccum::default();
                    for &(s, e) in chunk {
                        let rec = BamRecRef::from_validated(&slab[s..e]);
                        observe_aln_record(rec, max_insert_size, exp_orients, &mut a);
                    }
                    a
                })
                .reduce(AlnAccum::default, |mut a, b| {
                    a.merge(b);
                    a
                });
            accum.merge(local);
            Ok(())
        })?;
    } else {
        input.for_each_record(|rec| {
            if stop_after > 0 && seen >= stop_after {
                return Ok(());
            }
            seen += 1;
            observe_aln_record(rec, max_insert_size, exp_orients, &mut accum);
            Ok(())
        })?;
    }

    let mut pair = accum.first.clone();
    pair.merge(&accum.second);

    let cmd_str = crate::cli::format_deterministic_cmd("CollectAlignmentSummaryMetrics", raw_args);
    let f = File::create(&output_path)?;
    let mut w = BufWriter::new(f);
    write_picard_metrics_header(&mut w, &cmd_str, "picard.analysis.AlignmentSummaryMetrics")?;
    writeln!(
        w,
        "CATEGORY\tTOTAL_READS\tPF_READS\tPCT_PF_READS\tPF_NOISE_READS\tPF_READS_ALIGNED\tPCT_PF_READS_ALIGNED\tPF_ALIGNED_BASES\tPF_HQ_ALIGNED_READS\tPF_HQ_ALIGNED_BASES\tPF_HQ_ALIGNED_Q20_BASES\tPF_HQ_MEDIAN_MISMATCHES\tPF_MISMATCH_RATE\tPF_HQ_ERROR_RATE\tPF_INDEL_RATE\tMEAN_READ_LENGTH\tREADS_ALIGNED_IN_PAIRS\tPCT_READS_ALIGNED_IN_PAIRS\tPF_READS_IMPROPER_PAIRS\tPCT_PF_READS_IMPROPER_PAIRS\tBAD_CYCLES\tSTRAND_BALANCE\tPCT_CHIMERAS\tPCT_ADAPTER\tPCT_SOFTCLIP\tPCT_HARDCLIP\tSAMPLE\tLIBRARY\tREAD_GROUP"
    )?;

    if pair.total_reads > 0 {
        write_cat_row(&mut w, "FIRST_OF_PAIR", &accum.first)?;
        write_cat_row(&mut w, "SECOND_OF_PAIR", &accum.second)?;
        write_cat_row(&mut w, "PAIR", &pair)?;
    }
    if accum.unpaired.total_reads > 0 || pair.total_reads == 0 {
        write_cat_row(&mut w, "UNPAIRED", &accum.unpaired)?;
    }

    let has_paired_hist = !accum.paired_total_len.is_empty() || !accum.paired_aligned_len.is_empty();
    let has_unpaired_hist =
        !accum.unpaired_total_len.is_empty() || !accum.unpaired_aligned_len.is_empty();

    if has_paired_hist || has_unpaired_hist {
        writeln!(w)?;
        writeln!(w, "## HISTOGRAM\tjava.lang.Integer")?;
        write!(w, "READ_LENGTH")?;
        if has_paired_hist {
            write!(w, "\tPAIRED_TOTAL_LENGTH_COUNT\tPAIRED_ALIGNED_LENGTH_COUNT")?;
        }
        if has_unpaired_hist {
            write!(w, "\tUNPAIRED_TOTAL_LENGTH_COUNT\tUNPAIRED_ALIGNED_LENGTH_COUNT")?;
        }
        writeln!(w)?;

        let mut keys: Vec<usize> = accum
            .paired_total_len
            .keys()
            .chain(accum.paired_aligned_len.keys())
            .chain(accum.unpaired_total_len.keys())
            .chain(accum.unpaired_aligned_len.keys())
            .copied()
            .collect();
        keys.sort_unstable();
        keys.dedup();
        for k in keys {
            write!(w, "{}", k)?;
            if has_paired_hist {
                write!(
                    w,
                    "\t{}\t{}",
                    accum.paired_total_len.get(&k).copied().unwrap_or(0),
                    accum.paired_aligned_len.get(&k).copied().unwrap_or(0)
                )?;
            }
            if has_unpaired_hist {
                write!(
                    w,
                    "\t{}\t{}",
                    accum.unpaired_total_len.get(&k).copied().unwrap_or(0),
                    accum.unpaired_aligned_len.get(&k).copied().unwrap_or(0)
                )?;
            }
            writeln!(w)?;
        }
    }

    w.flush()
}

fn observe_aln_record(
    rec: BamRecRef<'_>,
    max_insert_size: i32,
    exp: ExpectedOrients,
    accum: &mut AlnAccum,
) {
    let flag = rec.flag();
    if (flag & (BAM_FSECONDARY | BAM_FSUPPLEMENTARY)) != 0 {
        return;
    }

    let is_paired = (flag & BAM_FPAIRED) != 0;
    let is_pf = (flag & BAM_FQCFAIL) == 0;
    let is_unmapped = (flag & BAM_FUNMAP) != 0;
    let l_seq = rec.l_seq();

    let (cat, total_hist, aligned_hist) = if !is_paired {
        (
            &mut accum.unpaired,
            &mut accum.unpaired_total_len,
            &mut accum.unpaired_aligned_len,
        )
    } else if (flag & BAM_FREAD1) != 0 {
        (
            &mut accum.first,
            &mut accum.paired_total_len,
            &mut accum.paired_aligned_len,
        )
    } else if (flag & BAM_FREAD2) != 0 {
        (
            &mut accum.second,
            &mut accum.paired_total_len,
            &mut accum.paired_aligned_len,
        )
    } else {
        (
            &mut accum.unpaired,
            &mut accum.unpaired_total_len,
            &mut accum.unpaired_aligned_len,
        )
    };

    cat.total_reads += 1;
    if !is_pf {
        return;
    }

    cat.pf_reads += 1;
    cat.pf_read_length_sum += l_seq as u64;
    *total_hist.entry(l_seq).or_insert(0) += 1;

    if is_unmapped {
        if is_noise_read(rec) {
            cat.pf_noise_reads += 1;
        }
        *aligned_hist.entry(0).or_insert(0) += 1;
        return;
    }

    cat.pf_reads_aligned += 1;
    if (flag & BAM_FREVERSE) == 0 {
        cat.reads_plus_strand += 1;
    }

    let is_hq = rec.mapq() >= 20;
    let qual = rec.qual();
    let has_qual = !qual.is_empty() && qual[0] != 0xFF;

    let n_cigar = rec.n_cigar_op();
    let base = rec.cigar_offset();
    let mut aligned_bases = 0u64;
    let mut aligned_read_len = 0usize;
    let mut soft_clip = 0u64;
    let mut hard_clip = 0u64;
    let mut indels = 0u64;
    let mut q20_bases = 0u64;
    let mut read_pos = 0usize;

    for i in 0..n_cigar {
        let off = base + i * 4;
        let op_len = u32::from_le_bytes([
            rec.raw[off],
            rec.raw[off + 1],
            rec.raw[off + 2],
            rec.raw[off + 3],
        ]);
        let len = (op_len >> 4) as usize;
        let op = op_len & 0x0F;
        match op {
            0 | 7 | 8 => {
                // M, =, X
                aligned_bases += len as u64;
                aligned_read_len += len;
                if is_hq && has_qual {
                    let end = (read_pos + len).min(qual.len());
                    for &q in &qual[read_pos..end] {
                        if q >= 20 {
                            q20_bases += 1;
                        }
                    }
                }
                read_pos += len;
            }
            1 => {
                // I
                aligned_read_len += len;
                indels += 1;
                read_pos += len;
            }
            2 => {
                // D
                indels += 1;
            }
            4 => {
                // S
                soft_clip += len as u64;
                read_pos += len;
            }
            5 => {
                // H
                hard_clip += len as u64;
            }
            _ => {}
        }
    }

    *aligned_hist.entry(aligned_read_len).or_insert(0) += 1;
    cat.pf_aligned_bases += aligned_bases;
    cat.soft_clip_bases += soft_clip;
    cat.hard_clip_bases += hard_clip;
    cat.pf_indels += indels;

    if is_hq {
        cat.pf_hq_aligned_reads += 1;
        cat.pf_hq_aligned_bases += aligned_bases;
        cat.pf_hq_aligned_q20_bases += q20_bases;
    }

    if is_paired {
        if (flag & BAM_FMUNMAP) == 0 {
            cat.reads_aligned_in_pairs += 1;
            if is_chimeric(rec, max_insert_size, exp) {
                cat.chimeric_reads += 1;
            }
        }
        if (flag & BAM_FPROPER_PAIR) == 0 {
            cat.pf_reads_improper_pairs += 1;
        }
    }
}

/// Picard noise read heuristic for unmapped reads: >=80% A/N bases (or all identical A/N).
fn is_noise_read(rec: BamRecRef<'_>) -> bool {
    let l_seq = rec.l_seq();
    if l_seq == 0 {
        return false;
    }
    let packed = rec.seq_packed();
    let mut a_or_n = 0usize;
    let pairs = l_seq >> 1;
    for i in 0..pairs {
        let b = packed[i];
        let hi = b >> 4;
        let lo = b & 0x0F;
        if hi == 1 || hi == 15 {
            a_or_n += 1;
        }
        if lo == 1 || lo == 15 {
            a_or_n += 1;
        }
    }
    if (l_seq & 1) != 0 {
        let hi = packed[pairs] >> 4;
        if hi == 1 || hi == 15 {
            a_or_n += 1;
        }
    }
    (a_or_n as f64) / (l_seq as f64) >= 0.8
}

#[inline]
fn is_chimeric(rec: BamRecRef<'_>, max_insert_size: i32, exp: ExpectedOrients) -> bool {
    let tid = rec.tid();
    let mtid = rec.mtid();
    if tid != mtid {
        return true;
    }
    let tlen = rec.tlen();
    if tlen.abs() > max_insert_size {
        return true;
    }
    let flag = rec.flag();
    let is_rev = (flag & BAM_FREVERSE) != 0;
    let mate_rev = (flag & BAM_FMREVERSE) != 0;
    if is_rev == mate_rev {
        !exp.tandem
    } else if (tlen > 0) == !is_rev {
        !exp.fr
    } else {
        !exp.rf
    }
}

fn write_cat_row<W: Write>(w: &mut W, name: &str, c: &CatStats) -> io::Result<()> {
    let pct_pf = if c.total_reads > 0 {
        c.pf_reads as f64 / c.total_reads as f64
    } else {
        0.0
    };
    let pct_aligned = if c.pf_reads > 0 {
        c.pf_reads_aligned as f64 / c.pf_reads as f64
    } else {
        0.0
    };
    let indel_rate = if c.pf_aligned_bases > 0 {
        c.pf_indels as f64 / c.pf_aligned_bases as f64
    } else {
        0.0
    };
    let mean_len = if c.pf_reads > 0 {
        c.pf_read_length_sum as f64 / c.pf_reads as f64
    } else {
        f64::NAN
    };
    let pct_in_pairs = if c.pf_reads_aligned > 0 {
        c.reads_aligned_in_pairs as f64 / c.pf_reads_aligned as f64
    } else {
        0.0
    };
    let pct_improper = if c.pf_reads_aligned > 0 {
        c.pf_reads_improper_pairs as f64 / c.pf_reads_aligned as f64
    } else {
        0.0
    };
    let strand_bal = if c.pf_reads_aligned > 0 {
        c.reads_plus_strand as f64 / c.pf_reads_aligned as f64
    } else {
        0.0
    };
    let pct_chimeras = if c.pf_reads_aligned > 0 {
        c.chimeric_reads as f64 / c.pf_reads_aligned as f64
    } else {
        0.0
    };
    let pct_adapter = if c.pf_reads > 0 { 0.0 } else { f64::NAN };
    let pct_softclip = if c.pf_reads > 0 {
        if c.pf_aligned_bases > 0 {
            c.soft_clip_bases as f64 / c.pf_aligned_bases as f64
        } else {
            0.0
        }
    } else {
        f64::NAN
    };
    let pct_hardclip = if c.pf_reads > 0 {
        if c.pf_aligned_bases > 0 {
            c.hard_clip_bases as f64 / c.pf_aligned_bases as f64
        } else {
            0.0
        }
    } else {
        f64::NAN
    };

    writeln!(
        w,
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t0\t0\t0\t{}\t{}\t{}\t{}\t{}\t{}\t0\t{}\t{}\t{}\t{}\t{}\t\t\t",
        name,
        c.total_reads,
        c.pf_reads,
        format_picard_float(pct_pf),
        c.pf_noise_reads,
        c.pf_reads_aligned,
        format_picard_float(pct_aligned),
        c.pf_aligned_bases,
        c.pf_hq_aligned_reads,
        c.pf_hq_aligned_bases,
        c.pf_hq_aligned_q20_bases,
        format_picard_float(indel_rate),
        format_picard_float(mean_len),
        c.reads_aligned_in_pairs,
        format_picard_float(pct_in_pairs),
        c.pf_reads_improper_pairs,
        format_picard_float(pct_improper),
        format_picard_float(strand_bal),
        format_picard_float(pct_chimeras),
        format_picard_float(pct_adapter),
        format_picard_float(pct_softclip),
        format_picard_float(pct_hardclip),
    )
}
