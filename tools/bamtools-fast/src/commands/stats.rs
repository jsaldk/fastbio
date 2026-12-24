use crate::bam::{stream_bam_inputs, BamRecordIter};
use crate::commands::{Device, GlobalOpts};
use crate::cuda::CudaCtx;
use crate::simd;
use std::io::{self, Write};

pub fn run(args: &[String], g: &GlobalOpts) -> Result<(), String> {
    let mut in_files = Vec::new();
    let mut list_file = None;
    let mut show_insert = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-in" => {
                i += 1;
                in_files.push(args.get(i).ok_or("missing value for -in")?.clone());
            }
            "-list" => {
                i += 1;
                list_file = Some(args.get(i).ok_or("missing value for -list")?.as_str());
            }
            "-insert" => show_insert = true,
            other => return Err(format!("unknown stats option: {}", other)),
        }
        i += 1;
    }

    let cuda_ctx = if g.device == Device::Gpu {
        match CudaCtx::try_load() {
            Ok(c) => Some(c),
            Err(e) => {
                eprintln!("[bamtools-fast] warning: {}; falling back to CPU", e);
                None
            }
        }
    } else {
        None
    };

    let mut flags = Vec::with_capacity(65536);
    let mut mapqs = Vec::with_capacity(65536);
    let mut counts = [0u64; 16];
    let mut inserts: Vec<i32> = Vec::new();

    stream_bam_inputs(
        &in_files,
        list_file,
        g.threads,
        |_bi, _hdr| Ok(()),
        |_bi, _hdr, data| {
            for rec in BamRecordIter::new(data, 0) {
                flags.push(rec.flag);
                mapqs.push(rec.mapq);
                if show_insert
                    && rec.is_paired()
                    && rec.tlen > 0
                    && rec.is_mapped()
                    && rec.is_mate_mapped()
                    && rec.ref_id == rec.next_ref_id
                {
                    inserts.push(rec.tlen);
                }
                if flags.len() >= 131072 {
                    flush_stats(&flags, &mapqs, &mut counts, g.simd, cuda_ctx.as_ref());
                    flags.clear();
                    mapqs.clear();
                }
            }
            Ok(())
        },
    )?;

    if !flags.is_empty() {
        flush_stats(&flags, &mapqs, &mut counts, g.simd, cuda_ctx.as_ref());
    }

    let total = counts[0];
    let mapped = counts[1];
    let fwd = counts[2];
    let rev = counts[3];
    let qcfail = counts[4];
    let dup = counts[5];
    let paired = counts[6];
    let proper = counts[7];
    let both_mapped = counts[8];
    let first = counts[9];
    let second = counts[10];
    let singletons = counts[11];

    let fmt_pct = |num: u64, den: u64| -> String {
        if den == 0 {
            return "0%".to_string();
        }
        let p = (num as f64) * 100.0 / (den as f64);
        let s = format!("{:.4}", p);
        let s = s.trim_end_matches('0').trim_end_matches('.');
        format!("{}%", s)
    };

    let mut out = String::with_capacity(1024);
    out.push_str("\n**********************************************\n");
    out.push_str("Stats for BAM file(s): \n");
    out.push_str("**********************************************\n\n");
    out.push_str(&format!("Total reads:       {}\n", total));
    out.push_str(&format!("Mapped reads:      {}\t({})\n", mapped, fmt_pct(mapped, total)));
    out.push_str(&format!("Forward strand:    {}\t({})\n", fwd, fmt_pct(fwd, total)));
    out.push_str(&format!("Reverse strand:    {}\t({})\n", rev, fmt_pct(rev, total)));
    out.push_str(&format!("Failed QC:         {}\t({})\n", qcfail, fmt_pct(qcfail, total)));
    out.push_str(&format!("Duplicates:        {}\t({})\n", dup, fmt_pct(dup, total)));
    out.push_str(&format!("Paired-end reads:  {}\t({})\n", paired, fmt_pct(paired, total)));
    if paired > 0 {
        out.push_str(&format!("'Proper-pairs':    {}\t({})\n", proper, fmt_pct(proper, paired)));
        out.push_str(&format!("Both pairs mapped: {}\t({})\n", both_mapped, fmt_pct(both_mapped, paired)));
        out.push_str(&format!("Read 1:            {}\n", first));
        out.push_str(&format!("Read 2:            {}\n", second));
        out.push_str(&format!("Singletons:        {}\t({})\n", singletons, fmt_pct(singletons, paired)));
    }
    if show_insert && !inserts.is_empty() {
        inserts.sort_unstable();
        let median = inserts[inserts.len() / 2] as f64;
        let mean = inserts.iter().map(|&v| v as f64).sum::<f64>() / (inserts.len() as f64);
        out.push_str(&format!("Average insert size (absolute value): {:.2}\n", mean));
        out.push_str(&format!("Median insert size (absolute value):  {:.2}\n", median));
    }
    out.push('\n');

    let mut stdout = io::stdout().lock();
    stdout.write_all(out.as_bytes()).map_err(|e| e.to_string())?;
    Ok(())
}

fn flush_stats(
    flags: &[u16],
    mapqs: &[u8],
    counts: &mut [u64; 16],
    simd_level: crate::simd::SimdLevel,
    cuda_ctx: Option<&CudaCtx>,
) {
    if let Some(ctx) = cuda_ctx {
        if ctx.stats_batch(flags, mapqs, counts).is_ok() {
            return;
        }
    }
    simd::stats_batch(flags, mapqs, counts, simd_level);
}
