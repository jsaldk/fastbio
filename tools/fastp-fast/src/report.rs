use std::fs::File;
use std::io::{self, BufWriter, Write};

use crate::cli::{Options, FASTP_COMPAT_VERSION};
use crate::pipeline::ResolvedConfig;
use crate::stats::{decode_5mer, ReadStats, WorkerStats, INSERT_SIZE_MAX};

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            c => out.push(c),
        }
    }
    out
}

fn rate(num: u64, den: u64) -> f64 {
    if den == 0 {
        0.0
    } else {
        (num as f64) / (den as f64)
    }
}

fn write_f64_vec<W: Write>(w: &mut W, vals: &[f64]) -> io::Result<()> {
    w.write_all(b"[")?;
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 {
            w.write_all(b",")?;
        }
        write!(w, "{:.6}", v)?;
    }
    w.write_all(b"]")
}

fn write_read_stats_json<W: Write>(w: &mut W, rs: &ReadStats) -> io::Result<()> {
    let ncyc = rs.cycles.len();
    writeln!(w, "{{")?;
    writeln!(w, "\t\t\"total_reads\":{},", rs.total_reads)?;
    writeln!(w, "\t\t\"total_bases\":{},", rs.total_bases)?;
    writeln!(w, "\t\t\"q20_bases\":{},", rs.q20_bases)?;
    writeln!(w, "\t\t\"q30_bases\":{},", rs.q30_bases)?;
    writeln!(w, "\t\t\"total_cycles\":{},", ncyc)?;

    let mut q_a = Vec::with_capacity(ncyc);
    let mut q_t = Vec::with_capacity(ncyc);
    let mut q_c = Vec::with_capacity(ncyc);
    let mut q_g = Vec::with_capacity(ncyc);
    let mut q_mean = Vec::with_capacity(ncyc);

    let mut c_a = Vec::with_capacity(ncyc);
    let mut c_t = Vec::with_capacity(ncyc);
    let mut c_c = Vec::with_capacity(ncyc);
    let mut c_g = Vec::with_capacity(ncyc);
    let mut c_n = Vec::with_capacity(ncyc);
    let mut c_gc = Vec::with_capacity(ncyc);

    for slot in &rs.cycles {
        let tot = slot.base_cnt[0]
            + slot.base_cnt[1]
            + slot.base_cnt[2]
            + slot.base_cnt[3]
            + slot.base_cnt[4];
        q_a.push(rate(slot.qual_sum[0], slot.base_cnt[0]));
        q_t.push(rate(slot.qual_sum[1], slot.base_cnt[1]));
        q_c.push(rate(slot.qual_sum[2], slot.base_cnt[2]));
        q_g.push(rate(slot.qual_sum[3], slot.base_cnt[3]));
        q_mean.push(rate(slot.qual_sum[4], tot));

        c_a.push(rate(slot.base_cnt[0], tot));
        c_t.push(rate(slot.base_cnt[1], tot));
        c_c.push(rate(slot.base_cnt[2], tot));
        c_g.push(rate(slot.base_cnt[3], tot));
        c_n.push(rate(slot.base_cnt[4], tot));
        c_gc.push(rate(slot.base_cnt[2] + slot.base_cnt[3], tot));
    }

    writeln!(w, "\t\t\"quality_curves\":{{")?;
    w.write_all(b"\t\t\t\"A\":")?;
    write_f64_vec(w, &q_a)?;
    writeln!(w, ",")?;
    w.write_all(b"\t\t\t\"T\":")?;
    write_f64_vec(w, &q_t)?;
    writeln!(w, ",")?;
    w.write_all(b"\t\t\t\"C\":")?;
    write_f64_vec(w, &q_c)?;
    writeln!(w, ",")?;
    w.write_all(b"\t\t\t\"G\":")?;
    write_f64_vec(w, &q_g)?;
    writeln!(w, ",")?;
    w.write_all(b"\t\t\t\"mean\":")?;
    write_f64_vec(w, &q_mean)?;
    writeln!(w, "\n\t\t}},")?;

    writeln!(w, "\t\t\"content_curves\":{{")?;
    w.write_all(b"\t\t\t\"A\":")?;
    write_f64_vec(w, &c_a)?;
    writeln!(w, ",")?;
    w.write_all(b"\t\t\t\"T\":")?;
    write_f64_vec(w, &c_t)?;
    writeln!(w, ",")?;
    w.write_all(b"\t\t\t\"C\":")?;
    write_f64_vec(w, &c_c)?;
    writeln!(w, ",")?;
    w.write_all(b"\t\t\t\"G\":")?;
    write_f64_vec(w, &c_g)?;
    writeln!(w, ",")?;
    w.write_all(b"\t\t\t\"N\":")?;
    write_f64_vec(w, &c_n)?;
    writeln!(w, ",")?;
    w.write_all(b"\t\t\t\"GC\":")?;
    write_f64_vec(w, &c_gc)?;
    writeln!(w, "\n\t\t}},")?;

    writeln!(w, "\t\t\"kmer_count\":{{")?;
    for code in 0..1024usize {
        let km = decode_5mer(code);
        let km_str = std::str::from_utf8(&km).unwrap();
        let comma = if code + 1 < 1024 { "," } else { "" };
        writeln!(w, "\t\t\t\"{}\":{}{}", km_str, rs.kmer_count[code], comma)?;
    }
    writeln!(w, "\t\t}},")?;
    writeln!(w, "\t\t\"overrepresented_sequences\":{{}}")?;
    w.write_all(b"\t}")
}

pub fn write_json_report(
    opt: &Options,
    cfg: &ResolvedConfig,
    stats: &WorkerStats,
) -> io::Result<()> {
    if opt.json_file.is_empty() || opt.json_file == "/dev/null" {
        return Ok(());
    }
    let f = File::create(&opt.json_file)?;
    let mut w = BufWriter::with_capacity(256 * 1024, f);

    let paired = cfg.is_paired;
    let before_reads = stats.r1_before.total_reads + if paired { stats.r2_before.total_reads } else { 0 };
    let before_bases = stats.r1_before.total_bases + if paired { stats.r2_before.total_bases } else { 0 };
    let before_q20 = stats.r1_before.q20_bases + if paired { stats.r2_before.q20_bases } else { 0 };
    let before_q30 = stats.r1_before.q30_bases + if paired { stats.r2_before.q30_bases } else { 0 };
    let before_gc = stats.r1_before.gc_bases + if paired { stats.r2_before.gc_bases } else { 0 };

    let (after_reads, after_bases, after_q20, after_q30, after_gc, after_r1_mean, after_r2_mean) =
        if paired && opt.merge {
            (
                stats.merged_after.total_reads,
                stats.merged_after.total_bases,
                stats.merged_after.q20_bases,
                stats.merged_after.q30_bases,
                stats.merged_after.gc_bases,
                stats.merged_after.mean_length(),
                0u64,
            )
        } else {
            (
                stats.r1_after.total_reads + if paired { stats.r2_after.total_reads } else { 0 },
                stats.r1_after.total_bases + if paired { stats.r2_after.total_bases } else { 0 },
                stats.r1_after.q20_bases + if paired { stats.r2_after.q20_bases } else { 0 },
                stats.r1_after.q30_bases + if paired { stats.r2_after.q30_bases } else { 0 },
                stats.r1_after.gc_bases + if paired { stats.r2_after.gc_bases } else { 0 },
                stats.r1_after.mean_length(),
                stats.r2_after.mean_length(),
            )
        };

    let sequencing_desc = if paired {
        format!(
            "paired end ({} cycles + {} cycles)",
            stats.r1_before.total_cycles(),
            stats.r2_before.total_cycles()
        )
    } else {
        format!("single end ({} cycles)", stats.r1_before.total_cycles())
    };

    writeln!(w, "{{")?;
    writeln!(w, "\t\"summary\": {{")?;
    writeln!(w, "\t\t\"fastp_version\": \"{}\",", FASTP_COMPAT_VERSION)?;
    writeln!(w, "\t\t\"sequencing\": \"{}\",", sequencing_desc)?;
    writeln!(w, "\t\t\"before_filtering\": {{")?;
    writeln!(w, "\t\t\t\"total_reads\":{},", before_reads)?;
    writeln!(w, "\t\t\t\"total_bases\":{},", before_bases)?;
    writeln!(w, "\t\t\t\"q20_bases\":{},", before_q20)?;
    writeln!(w, "\t\t\t\"q30_bases\":{},", before_q30)?;
    writeln!(w, "\t\t\t\"q20_rate\":{:.6},", rate(before_q20, before_bases))?;
    writeln!(w, "\t\t\t\"q30_rate\":{:.6},", rate(before_q30, before_bases))?;
    writeln!(w, "\t\t\t\"read1_mean_length\":{},", stats.r1_before.mean_length())?;
    if paired {
        writeln!(w, "\t\t\t\"read2_mean_length\":{},", stats.r2_before.mean_length())?;
    }
    writeln!(w, "\t\t\t\"gc_content\":{:.6}", rate(before_gc, before_bases))?;
    writeln!(w, "\t\t}},")?;

    writeln!(w, "\t\t\"after_filtering\": {{")?;
    writeln!(w, "\t\t\t\"total_reads\":{},", after_reads)?;
    writeln!(w, "\t\t\t\"total_bases\":{},", after_bases)?;
    writeln!(w, "\t\t\t\"q20_bases\":{},", after_q20)?;
    writeln!(w, "\t\t\t\"q30_bases\":{},", after_q30)?;
    writeln!(w, "\t\t\t\"q20_rate\":{:.6},", rate(after_q20, after_bases))?;
    writeln!(w, "\t\t\t\"q30_rate\":{:.6},", rate(after_q30, after_bases))?;
    writeln!(w, "\t\t\t\"read1_mean_length\":{},", after_r1_mean)?;
    if paired && !opt.merge {
        writeln!(w, "\t\t\t\"read2_mean_length\":{},", after_r2_mean)?;
    }
    writeln!(w, "\t\t\t\"gc_content\":{:.6}", rate(after_gc, after_bases))?;
    writeln!(w, "\t\t}}")?;
    writeln!(w, "\t}},")?;

    // filtering_result
    writeln!(w, "\t\"filtering_result\": {{")?;
    writeln!(w, "\t\t\"passed_filter_reads\": {},", stats.filtering.passed_filter_reads)?;
    writeln!(w, "\t\t\"low_quality_reads\": {},", stats.filtering.low_quality_reads)?;
    writeln!(w, "\t\t\"too_many_N_reads\": {},", stats.filtering.too_many_n_reads)?;
    if opt.low_complexity_filter {
        writeln!(w, "\t\t\"low_complexity_reads\": {},", stats.filtering.low_complexity_reads)?;
    }
    writeln!(w, "\t\t\"too_short_reads\": {},", stats.filtering.too_short_reads)?;
    writeln!(w, "\t\t\"too_long_reads\": {}", stats.filtering.too_long_reads)?;
    writeln!(w, "\t}},")?;

    // duplication
    if !opt.dont_eval_duplication {
        writeln!(w, "\t\"duplication\": {{")?;
        writeln!(w, "\t\t\"rate\": {:.6}", stats.dup.rate())?;
        writeln!(w, "\t}},")?;
    }

    // insert_size (PE)
    if paired {
        writeln!(w, "\t\"insert_size\": {{")?;
        writeln!(w, "\t\t\"peak\":{},", stats.insert_size.peak())?;
        writeln!(w, "\t\t\"unknown\":{},", stats.insert_size.unknown)?;
        w.write_all(b"\t\t\"histogram\":[")?;
        for i in 0..INSERT_SIZE_MAX {
            if i > 0 {
                w.write_all(b",")?;
            }
            write!(w, "{}", stats.insert_size.histogram[i])?;
        }
        writeln!(w, "]")?;
        writeln!(w, "\t}},")?;
    }

    // adapter_cutting (emitted when adapter trimming ran and trimmed > 0 or adapter specified/PE)
    if !opt.disable_adapter_trimming
        && (stats.adapter.adapter_trimmed_reads > 0
            || cfg.adapter_r1.is_some()
            || cfg.adapter_r2.is_some()
            || paired)
    {
        writeln!(w, "\t\"adapter_cutting\": {{")?;
        writeln!(w, "\t\t\"adapter_trimmed_reads\": {},", stats.adapter.adapter_trimmed_reads)?;
        writeln!(w, "\t\t\"adapter_trimmed_bases\": {},", stats.adapter.adapter_trimmed_bases)?;
        writeln!(w, "\t\t\"read1_adapter_sequence\": \"{}\",", json_escape(&cfg.adapter_r1_label))?;
        if paired {
            writeln!(w, "\t\t\"read2_adapter_sequence\": \"{}\",", json_escape(&cfg.adapter_r2_label))?;
        }
        writeln!(w, "\t\t\"read1_adapter_counts\": {{")?;
        let r1_sorted = stats.adapter.r1_sorted();
        let r1_len = r1_sorted.len();
        for (idx, (k, v)) in r1_sorted.iter().enumerate() {
            let comma = if idx + 1 < r1_len { "," } else { "" };
            writeln!(w, "\t\t\t\"{}\": {}{}", json_escape(k), v, comma)?;
        }
        if paired {
            writeln!(w, "\t\t}},")?;
            writeln!(w, "\t\t\"read2_adapter_counts\": {{")?;
            let r2_sorted = stats.adapter.r2_sorted();
            let r2_len = r2_sorted.len();
            for (idx, (k, v)) in r2_sorted.iter().enumerate() {
                let comma = if idx + 1 < r2_len { "," } else { "" };
                writeln!(w, "\t\t\t\"{}\": {}{}", json_escape(k), v, comma)?;
            }
            writeln!(w, "\t\t}}")?;
        } else {
            writeln!(w, "\t\t}}")?;
        }
        writeln!(w, "\t}},")?;
    }

    // Per-read statistics blocks
    w.write_all(b"\t\"read1_before_filtering\": ")?;
    write_read_stats_json(&mut w, &stats.r1_before)?;
    writeln!(w, ",")?;
    if paired {
        w.write_all(b"\t\"read2_before_filtering\": ")?;
        write_read_stats_json(&mut w, &stats.r2_before)?;
        writeln!(w, ",")?;
    }
    if paired && opt.merge {
        w.write_all(b"\t\"merged_and_filtered\": ")?;
        write_read_stats_json(&mut w, &stats.merged_after)?;
        writeln!(w, ",")?;
    } else {
        w.write_all(b"\t\"read1_after_filtering\": ")?;
        write_read_stats_json(&mut w, &stats.r1_after)?;
        writeln!(w, ",")?;
        if paired {
            w.write_all(b"\t\"read2_after_filtering\": ")?;
            write_read_stats_json(&mut w, &stats.r2_after)?;
            writeln!(w, ",")?;
        }
    }

    writeln!(w, "\t\"command\": \"{}\"", json_escape(&opt.command_line))?;
    writeln!(w, "}}")?;
    w.flush()
}

pub fn write_html_report(
    opt: &Options,
    cfg: &ResolvedConfig,
    stats: &WorkerStats,
) -> io::Result<()> {
    if opt.html_file.is_empty() || opt.html_file == "/dev/null" {
        return Ok(());
    }
    let f = File::create(&opt.html_file)?;
    let mut w = BufWriter::new(f);

    let paired = cfg.is_paired;
    let before_reads = stats.r1_before.total_reads + if paired { stats.r2_before.total_reads } else { 0 };
    let before_bases = stats.r1_before.total_bases + if paired { stats.r2_before.total_bases } else { 0 };
    let before_q20 = stats.r1_before.q20_bases + if paired { stats.r2_before.q20_bases } else { 0 };
    let before_q30 = stats.r1_before.q30_bases + if paired { stats.r2_before.q30_bases } else { 0 };
    let before_gc = stats.r1_before.gc_bases + if paired { stats.r2_before.gc_bases } else { 0 };

    let (after_reads, after_bases, after_q20, after_q30, after_gc) = if paired && opt.merge {
        (
            stats.merged_after.total_reads,
            stats.merged_after.total_bases,
            stats.merged_after.q20_bases,
            stats.merged_after.q30_bases,
            stats.merged_after.gc_bases,
        )
    } else {
        (
            stats.r1_after.total_reads + if paired { stats.r2_after.total_reads } else { 0 },
            stats.r1_after.total_bases + if paired { stats.r2_after.total_bases } else { 0 },
            stats.r1_after.q20_bases + if paired { stats.r2_after.q20_bases } else { 0 },
            stats.r1_after.q30_bases + if paired { stats.r2_after.q30_bases } else { 0 },
            stats.r1_after.gc_bases + if paired { stats.r2_after.gc_bases } else { 0 },
        )
    };

    let title = html_escape(&opt.report_title);
    let cmd = html_escape(&opt.command_line);

    write!(
        w,
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<title>{title}</title>\n\
<style>\n\
body{{font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#1f2937;background:#fff;}}\n\
h1{{font-size:1.5rem;border-bottom:2px solid #0f766e;padding-bottom:.4rem;}}\n\
h2{{font-size:1.15rem;margin-top:1.6rem;color:#0f766e;}}\n\
table{{border-collapse:collapse;width:100%;margin:.6rem 0 1.2rem;font-size:.92rem;}}\n\
th,td{{border:1px solid #e5e7eb;padding:.45rem .7rem;text-align:left;}}\n\
th{{background:#f3f4f6;}}\n\
code{{background:#f3f4f6;padding:.15rem .35rem;border-radius:3px;font-size:.85rem;word-break:break-all;}}\n\
</style>\n</head>\n<body>\n\
<h1>{title}</h1>\n\
<p>Generated by <strong>fastp-fast</strong> (fastp {ver} compatible)</p>\n\
<h2>Summary</h2>\n\
<table>\n\
<tr><th>Metric</th><th>Before Filtering</th><th>After Filtering</th></tr>\n\
<tr><td>Total reads</td><td>{br}</td><td>{ar}</td></tr>\n\
<tr><td>Total bases</td><td>{bb}</td><td>{ab}</td></tr>\n\
<tr><td>Q20 bases</td><td>{bq20} ({bq20p:.4}%)</td><td>{aq20} ({aq20p:.4}%)</td></tr>\n\
<tr><td>Q30 bases</td><td>{bq30} ({bq30p:.4}%)</td><td>{aq30} ({aq30p:.4}%)</td></tr>\n\
<tr><td>GC content</td><td>{bgcp:.4}%</td><td>{agcp:.4}%</td></tr>\n\
</table>\n\
<h2>Filtering Result</h2>\n\
<table>\n\
<tr><th>Category</th><th>Reads</th></tr>\n\
<tr><td>Passed filter</td><td>{pass}</td></tr>\n\
<tr><td>Low quality</td><td>{lowq}</td></tr>\n\
<tr><td>Too many N</td><td>{manyn}</td></tr>\n\
<tr><td>Too short</td><td>{short}</td></tr>\n\
<tr><td>Too long</td><td>{long}</td></tr>\n\
<tr><td>Low complexity</td><td>{lowc}</td></tr>\n\
<tr><td>Adapter trimmed reads</td><td>{atr}</td></tr>\n\
<tr><td>Adapter trimmed bases</td><td>{atb}</td></tr>\n\
</table>\n\
<h2>Command</h2>\n\
<p><code>{cmd}</code></p>\n\
</body>\n</html>\n",
        title = title,
        ver = FASTP_COMPAT_VERSION,
        br = before_reads,
        ar = after_reads,
        bb = before_bases,
        ab = after_bases,
        bq20 = before_q20,
        bq20p = rate(before_q20, before_bases) * 100.0,
        aq20 = after_q20,
        aq20p = rate(after_q20, after_bases) * 100.0,
        bq30 = before_q30,
        bq30p = rate(before_q30, before_bases) * 100.0,
        aq30 = after_q30,
        aq30p = rate(after_q30, after_bases) * 100.0,
        bgcp = rate(before_gc, before_bases) * 100.0,
        agcp = rate(after_gc, after_bases) * 100.0,
        pass = stats.filtering.passed_filter_reads,
        lowq = stats.filtering.low_quality_reads,
        manyn = stats.filtering.too_many_n_reads,
        short = stats.filtering.too_short_reads,
        long = stats.filtering.too_long_reads,
        lowc = stats.filtering.low_complexity_reads,
        atr = stats.adapter.adapter_trimmed_reads,
        atb = stats.adapter.adapter_trimmed_bases,
        cmd = cmd,
    )?;
    w.flush()
}

pub fn print_stderr_summary(
    opt: &Options,
    cfg: &ResolvedConfig,
    stats: &WorkerStats,
    elapsed_secs: f64,
) {
    let paired = cfg.is_paired;

    eprintln!("Read1 before filtering:");
    eprintln!("total reads: {}", stats.r1_before.total_reads);
    eprintln!("total bases: {}", stats.r1_before.total_bases);
    eprintln!(
        "Q20 bases: {}({:.4}%)",
        stats.r1_before.q20_bases,
        rate(stats.r1_before.q20_bases, stats.r1_before.total_bases) * 100.0
    );
    eprintln!(
        "Q30 bases: {}({:.4}%)",
        stats.r1_before.q30_bases,
        rate(stats.r1_before.q30_bases, stats.r1_before.total_bases) * 100.0
    );

    if paired {
        eprintln!("\nRead2 before filtering:");
        eprintln!("total reads: {}", stats.r2_before.total_reads);
        eprintln!("total bases: {}", stats.r2_before.total_bases);
        eprintln!(
            "Q20 bases: {}({:.4}%)",
            stats.r2_before.q20_bases,
            rate(stats.r2_before.q20_bases, stats.r2_before.total_bases) * 100.0
        );
        eprintln!(
            "Q30 bases: {}({:.4}%)",
            stats.r2_before.q30_bases,
            rate(stats.r2_before.q30_bases, stats.r2_before.total_bases) * 100.0
        );
    }

    if paired && opt.merge {
        eprintln!("\nMerged and filtered:");
        eprintln!("total reads: {}", stats.merged_after.total_reads);
        eprintln!("total bases: {}", stats.merged_after.total_bases);
        eprintln!(
            "Q20 bases: {}({:.4}%)",
            stats.merged_after.q20_bases,
            rate(stats.merged_after.q20_bases, stats.merged_after.total_bases) * 100.0
        );
        eprintln!(
            "Q30 bases: {}({:.4}%)",
            stats.merged_after.q30_bases,
            rate(stats.merged_after.q30_bases, stats.merged_after.total_bases) * 100.0
        );
    } else {
        eprintln!("\nRead1 after filtering:");
        eprintln!("total reads: {}", stats.r1_after.total_reads);
        eprintln!("total bases: {}", stats.r1_after.total_bases);
        eprintln!(
            "Q20 bases: {}({:.4}%)",
            stats.r1_after.q20_bases,
            rate(stats.r1_after.q20_bases, stats.r1_after.total_bases) * 100.0
        );
        eprintln!(
            "Q30 bases: {}({:.4}%)",
            stats.r1_after.q30_bases,
            rate(stats.r1_after.q30_bases, stats.r1_after.total_bases) * 100.0
        );

        if paired {
            eprintln!("\nRead2 after filtering:");
            eprintln!("total reads: {}", stats.r2_after.total_reads);
            eprintln!("total bases: {}", stats.r2_after.total_bases);
            eprintln!(
                "Q20 bases: {}({:.4}%)",
                stats.r2_after.q20_bases,
                rate(stats.r2_after.q20_bases, stats.r2_after.total_bases) * 100.0
            );
            eprintln!(
                "Q30 bases: {}({:.4}%)",
                stats.r2_after.q30_bases,
                rate(stats.r2_after.q30_bases, stats.r2_after.total_bases) * 100.0
            );
        }
    }

    eprintln!("\nFiltering result:");
    eprintln!("reads passed filter: {}", stats.filtering.passed_filter_reads);
    eprintln!("reads failed due to low quality: {}", stats.filtering.low_quality_reads);
    eprintln!("reads failed due to too many N: {}", stats.filtering.too_many_n_reads);
    if opt.low_complexity_filter {
        eprintln!("reads failed due to low complexity: {}", stats.filtering.low_complexity_reads);
    }
    eprintln!("reads failed due to too short: {}", stats.filtering.too_short_reads);
    if opt.length_limit > 0 {
        eprintln!("reads failed due to too long: {}", stats.filtering.too_long_reads);
    }
    eprintln!("reads with adapter trimmed: {}", stats.adapter.adapter_trimmed_reads);
    eprintln!("bases trimmed due to adapters: {}", stats.adapter.adapter_trimmed_bases);
    if opt.correction {
        eprintln!("reads corrected by overlap analysis: {}", stats.filtering.corrected_reads);
        eprintln!("bases corrected by overlap analysis: {}", stats.filtering.corrected_bases);
    }

    if !opt.dont_eval_duplication {
        if paired {
            eprintln!("\nDuplication rate: {:.4}%", stats.dup.rate() * 100.0);
        } else {
            eprintln!(
                "\nDuplication rate (may be overestimated since this is SE data): {:.4}%",
                stats.dup.rate() * 100.0
            );
        }
    }
    if paired {
        eprintln!("\nInsert size peak (evaluated by paired-end reads): {}", stats.insert_size.peak());
    }

    if !opt.json_file.is_empty() && opt.json_file != "/dev/null" {
        eprintln!("\nJSON report: {}", opt.json_file);
    }
    if !opt.html_file.is_empty() && opt.html_file != "/dev/null" {
        eprintln!("HTML report: {}", opt.html_file);
    }
    eprintln!("\n{}", opt.command_line);
    eprintln!(
        "fastp v{} (fastp-fast SIMD={}), time used: {:.3} seconds",
        FASTP_COMPAT_VERSION,
        crate::simd::simd_name(),
        elapsed_secs
    );
}
